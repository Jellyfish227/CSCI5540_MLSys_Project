"""Stage 4A Micro-Probe: Calibrate Qwen/Qwen3.5-9B dual-pool memory, split cliff, and L1/L2/recompute curves.

Empirically verifies on real hardware before launching Stage 4B sweeps:
1. Multi-turn L1 MambaRadixCache hit rate and TTFT speedup.
2. Split-node checkpoint cliff (`no_buffer` vs `extra_buffer` on shared prefix divergence).
3. `T_recompute(L)` vs `T_L1_hit(L)` vs `T_L2_hicache_reload(L)` across L in {4096, 16384, 32768, 65536}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage4.common import (
    DEFAULT_MODEL_PATH,
    DEFAULT_QWEN35_SHA,
    ModernSGLangServer,
    ServerConfig,
    get_sglang_version,
    probe_gpu_info,
    stream_generate_ids,
)

OUT_JSONL = ROOT / "results" / "raw" / "stage4_probe.jsonl"
LOG_DIR = ROOT / "results" / "logs" / "stage4"


def _make_ids(seed_offset: int, length: int) -> list[int]:
    # Deterministic safe token IDs inside Qwen3.5 vocab (avoid special tokens near 0 or >150000).
    return [1000 + ((seed_offset * 997 + i * 31) % 60000) for i in range(length)]


def _send(base_url: str, ids: list[int], max_new: int = 16) -> dict:
    t0 = time.perf_counter()
    res = stream_generate_ids(base_url=base_url, input_ids=ids, max_new_tokens=max_new, timeout_s=240.0)
    ttft_ms = (res["t_first_token"] - t0) * 1000.0
    e2e_ms = (res["t_done"] - t0) * 1000.0
    return {
        "ttft_ms": round(ttft_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "prompt_tokens": res["prompt_tokens"],
        "cached_tokens": res["cached_tokens"],
        "completion_tokens": res["completion_tokens"],
        "hit_rate": round((res["cached_tokens"] or 0) / max(1, res["prompt_tokens"] or len(ids)), 4),
    }


def _append_row(row: dict) -> None:
    row.update(
        model_revision=DEFAULT_QWEN35_SHA, tokenizer_revision=DEFAULT_QWEN35_SHA,
        precision="bfloat16", faithful=False, adaptation_reasons=["Hybrid-model extension with Qwen3.5-9B"],
    )
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=True) + "\n")


def run_probe() -> None:
    if OUT_JSONL.exists():
        raise FileExistsError(f"Move {OUT_JSONL} aside before starting a new probe.")
    gpu = probe_gpu_info()
    sg_ver = get_sglang_version()
    print(f"Stage 4A Probe | sglang={sg_ver} | gpu={gpu}")

    # ------------------------------------------------------------------
    # Probe 1: HiMambaRadixCache (L1 + L2 Host DRAM, direct IO, tight L1 Mamba pool=12)
    # Measures T_cold (recompute), T_L1_hit, and T_L2_reload across L = 4K, 16K, 32K, 64K!
    # ------------------------------------------------------------------
    cfg_hi = ServerConfig(
        model_path=DEFAULT_MODEL_PATH,
        port=31000,
        page_size=64,
        context_length=66560,
        mem_fraction_static=0.55,
        max_total_tokens=196608,       # 6.0 GB GPU KV (enough for 64K + evictors)
        max_mamba_cache_size=16,       # 16 Mamba slots (~0.77 GB GPU) -> easy deterministic L1 eviction!
        mamba_scheduler_strategy="extra_buffer",
        schedule_policy="lpm",
        enable_hierarchical_cache=True,
        hicache_io_backend="direct",
        hicache_write_policy="write_through",
        hicache_ratio=3.0,             # 18 GB Host KV + 36 Host Mamba slots (~20 GB Host DRAM)
    )
    srv_hi = ModernSGLangServer(cfg_hi, LOG_DIR / "probe_hicache.log")
    info_hi = srv_hi.start()
    print(f"\n[Probe 1: HiCache] startup={info_hi}")
    try:
        # 1A: Split-node test under extra_buffer (4096 shared prefix + 256 unique suffix x 3 siblings)
        srv_hi.flush_cache()
        shared_4k = _make_ids(1, 4096)
        split_results = []
        for sib in range(3):
            sib_ids = shared_4k + _make_ids(100 + sib, 256)
            r = _send(srv_hi.base_url, sib_ids, max_new=16)
            split_results.append({"sibling": sib, **r})
            print(f"  [Split extra_buffer] sib={sib}: ttft={r['ttft_ms']}ms cached={r['cached_tokens']}/{r['prompt_tokens']} hit={r['hit_rate']*100:.1f}%")
        _append_row({
            "probe": "split_cliff",
            "strategy": "extra_buffer",
            "page_size": 64,
            "sglang_version": sg_ver,
            "gpu": gpu,
            "startup": info_hi, "server_command": " ".join(cfg_hi.build_argv()),
            "siblings": split_results,
        })

        # 1B: L1 vs L2 HiCache vs Recompute across L = 4K, 16K, 32K, 64K
        for idx, L in enumerate((4096, 16384, 32768, 65536)):
            srv_hi.flush_cache()
            # Base prefix of length L (page-aligned to 64) + 128-token turn-0 suffix -> caches checkpoint at L+128
            # Actually: send Turn 0 of length L (exact multiple of 64) with max_new=16 -> caches L tokens!
            # Then Turn 1 = base_L + 128 tokens -> hits L tokens in L1!
            # Then evict L1 Mamba pool (12 slots) with 16 unique 256-token cold dummy requests -> base_L stays in L2 Host DRAM!
            # Then Turn 2 = base_L + 128 different tokens -> loads L tokens from L2 HiCache!
            base_ids = _make_ids(500 + idx, L)
            r_cold = _send(srv_hi.base_url, base_ids, max_new=16)
            turn1_ids = base_ids + _make_ids(600 + idx, 128)
            r_l1 = _send(srv_hi.base_url, turn1_ids, max_new=16)

            # Evict L1 Mamba pool (max_mamba_cache_size=16) with 24 distinct 256-token dummy prompts
            for d in range(24):
                _ = _send(srv_hi.base_url, _make_ids(2000 + idx * 100 + d, 256), max_new=4)

            # Re-request base_ids + different 128-token suffix (must reload from L2 Host DRAM if backed up!)
            turn2_ids = base_ids + _make_ids(700 + idx, 128)
            r_l2 = _send(srv_hi.base_url, turn2_ids, max_new=16)

            # Also measure pure cold recompute of length L+128 after /flush_cache for exact apples-to-apples comparison
            srv_hi.flush_cache()
            r_recompute = _send(srv_hi.base_url, turn2_ids, max_new=16)

            print(
                f"  [Curve L={L:5d}] recompute={r_recompute['ttft_ms']:7.1f}ms | "
                f"L1_hit={r_l1['ttft_ms']:6.1f}ms (hit={r_l1['hit_rate']*100:5.1f}%) | "
                f"L2_reload={r_l2['ttft_ms']:7.1f}ms (hit={r_l2['hit_rate']*100:5.1f}%)"
            )
            _append_row({
                "probe": "l1_l2_recompute_curve",
                "prefix_len": L,
                "prompt_len_eval": L + 128,
                "sglang_version": sg_ver,
                "gpu": gpu,
                "startup": info_hi, "server_command": " ".join(cfg_hi.build_argv()),
                "turn0_cold": r_cold,
                "l1_hit": r_l1,
                "l2_reload": r_l2,
                "recompute_cold": r_recompute,
                "l1_speedup": round(r_recompute["ttft_ms"] / max(0.1, r_l1["ttft_ms"]), 2),
                "l2_speedup": round(r_recompute["ttft_ms"] / max(0.1, r_l2["ttft_ms"]), 2),
            })
    finally:
        srv_hi.stop()

    # ------------------------------------------------------------------
    # Probe 2: Split-node test under no_buffer (V1, requires page_size=1)
    # ------------------------------------------------------------------
    cfg_v1 = ServerConfig(
        model_path=DEFAULT_MODEL_PATH,
        port=31000,
        page_size=1,
        context_length=66560,
        mem_fraction_static=0.50,
        max_total_tokens=131072,
        max_mamba_cache_size=32,
        mamba_scheduler_strategy="no_buffer",
        schedule_policy="lpm",
        enable_hierarchical_cache=False,
    )
    srv_v1 = ModernSGLangServer(cfg_v1, LOG_DIR / "probe_no_buffer.log")
    info_v1 = srv_v1.start()
    print(f"\n[Probe 2: no_buffer V1] startup={info_v1}")
    try:
        shared_4k = _make_ids(1, 4096)
        split_v1 = []
        for sib in range(3):
            sib_ids = shared_4k + _make_ids(100 + sib, 256)
            r = _send(srv_v1.base_url, sib_ids, max_new=16)
            split_v1.append({"sibling": sib, **r})
            print(f"  [Split no_buffer] sib={sib}: ttft={r['ttft_ms']}ms cached={r['cached_tokens']}/{r['prompt_tokens']} hit={r['hit_rate']*100:.1f}%")
        # Also test multi-turn continuation (non-splitting!) under no_buffer
        srv_v1.flush_cache()
        r_mt0 = _send(srv_v1.base_url, shared_4k, max_new=16)
        r_mt1 = _send(srv_v1.base_url, shared_4k + _make_ids(200, 128), max_new=16)
        print(f"  [Multi-turn no_buffer] t0={r_mt0['ttft_ms']}ms -> t1={r_mt1['ttft_ms']}ms cached={r_mt1['cached_tokens']}/{r_mt1['prompt_tokens']}")
        _append_row({
            "probe": "split_cliff",
            "strategy": "no_buffer",
            "page_size": 1,
            "sglang_version": sg_ver,
            "gpu": gpu,
            "startup": info_v1, "server_command": " ".join(cfg_v1.build_argv()),
            "siblings": split_v1,
            "multiturn_t0": r_mt0,
            "multiturn_t1": r_mt1,
        })
    finally:
        srv_v1.stop()

    print(f"\nStage 4A micro-probe complete! Wrote {OUT_JSONL}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run_probe()
