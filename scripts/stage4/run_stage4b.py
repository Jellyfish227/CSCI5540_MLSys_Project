"""Stage 4B Controlled Diagnosis Runner on Qwen/Qwen3.5-9B + Modern SGLang.

Executes Axis 1 (Dual-Pool Imbalance, Mamba Slot Thrashing, Split Cliff, Mixed-Depth Eviction)
and Axis 2 (L1 vs L2 HiCache vs O(N) Recompute 2D Phase Grid & Unique-Prefix Tool-Delay Tiers).

Reuses a live SGLang server across consecutive trials that share the exact same ServerConfig,
resetting L1/L2 cache cleanly via POST /flush_cache before every trial to eliminate 19 GB
weight reload overhead while preserving strict empty-cache isolation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage4.common import (
    DEFAULT_MODEL_PATH,
    snapshot_revision,
    ModernSGLangServer,
    ServerConfig,
    get_sglang_version,
    parse_log_window,
    probe_gpu_info,
)
from scripts.stage4.replay import replay_stage4_trace
from scripts.stage4.traces import (
    HybridAgentTrace,
    generate_branch_split_trace,
    generate_homogeneous_trace,
    generate_mixed_depth_trace,
    load_safe_vocab_ids,
)

OUT_JSONL = ROOT / "results" / "raw" / "stage4b_diagnosis.jsonl"
LOG_DIR = ROOT / "results" / "logs" / "stage4"
REQ_DIR = ROOT / "results" / "raw" / "stage4b_requests"


@dataclass(frozen=True)
class TrialJob:
    run_id: str
    axis: str
    sweep: str
    experiment_name: str
    condition: str
    repeat: int
    seed: int
    server_cfg: ServerConfig
    policy_mode: str
    admission_limit: int
    trace_kind: str
    trace_kwargs: dict[str, Any]


def build_stage4b_jobs(
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    port: int = 31000,
    sweeps: set[str] | None = None,
) -> list[TrialJob]:
    jobs: list[TrialJob] = []

    def want(sw: str) -> bool:
        return sweeps is None or sw in sweeps

    # =========================================================================
    # AXIS 1: Dual-Pool Imbalance, Mamba-Slot Thrashing, Split Cliff, Mixed-Depth
    # =========================================================================

    # 1. s4b_mamba_ratio: fixed GPU mem_fraction_static=0.28 (~5 GB cache budget after 17.6 GB weights),
    # sweep --mamba-full-memory-ratio in {0.08, 0.20, 0.40, 0.70, 0.90} (n=2)
    if want("s4b_mamba_ratio"):
        for ratio in (0.08, 0.20, 0.40, 0.70, 0.90):
            cfg = ServerConfig(
                model_path=model_path,
                port=port,
                page_size=64,
                context_length=32768,
                mem_fraction_static=0.28,
                mamba_full_memory_ratio=ratio,
                mamba_scheduler_strategy="extra_buffer",
                schedule_policy="lpm",
                enable_hierarchical_cache=False,
            )
            rtag = f"r{int(round(ratio * 100)):02d}"
            for rep in (1, 2):
                jobs.append(
                    TrialJob(
                        run_id=f"s4b-mamba_ratio-{rtag}-l1-rep{rep}",
                        axis="axis1",
                        sweep="s4b_mamba_ratio",
                        experiment_name=f"ratio_{ratio:.2f}",
                        condition="l1_mamba_radix",
                        repeat=rep,
                        seed=40 + rep,
                        server_cfg=cfg,
                        policy_mode="fcfs",
                        admission_limit=6,
                        trace_kind="homogeneous",
                        trace_kwargs=dict(
                            prefix_tokens=8192,
                            turns=4,
                            num_sessions=24,
                            num_prefix_groups=12,
                            turn_increment_tokens=256,
                            output_tokens=32,
                            tool_delay_s=0.5,
                            context_len=32768,
                        ),
                    )
                )

    # 2. s4b_slot_thrashing: Abundant KV tokens (262K = 8 GB, never fills!) + tight Mamba pool (36 slots)
    # Sweep distinct prefix groups g in {4, 12, 24, 32} x {reuse_off, l1_mamba_radix} x n=3
    if want("s4b_slot_thrashing"):
        for cond, disable_rc in (("reuse_off", True), ("l1_mamba_radix", False)):
            cfg = ServerConfig(
                model_path=model_path,
                port=port,
                page_size=64,
                context_length=32768,
                mem_fraction_static=0.50,
                max_total_tokens=262144,
                max_mamba_cache_size=36,
                mamba_scheduler_strategy="extra_buffer",
                schedule_policy="lpm",
                disable_radix_cache=disable_rc,
                enable_hierarchical_cache=False,
            )
            for g in (4, 12, 24, 32):
                for rep in (1, 2, 3):
                    jobs.append(
                        TrialJob(
                            run_id=f"s4b-slot_thrash-g{g:02d}-{cond}-rep{rep}",
                            axis="axis1",
                            sweep="s4b_slot_thrashing",
                            experiment_name=f"g{g:02d}_m36_kv262k",
                            condition=cond,
                            repeat=rep,
                            seed=100 + rep,
                            server_cfg=cfg,
                            policy_mode="fcfs",
                            admission_limit=6,
                            trace_kind="homogeneous",
                            trace_kwargs=dict(
                                prefix_tokens=8192,
                                turns=4,
                                num_sessions=32,
                                num_prefix_groups=g,
                                turn_increment_tokens=256,
                                output_tokens=32,
                                tool_delay_s=0.5,
                                context_len=32768,
                            ),
                        )
                    )

    # 3. s4b_split_strategy: 2x2 factorial {no_buffer, extra_buffer} x {aligned, mid_split} at L=16K, B=8 (n=2)
    if want("s4b_split_strategy"):
        for strat, psize in (("no_buffer", 1), ("extra_buffer", 64)):
            cfg = ServerConfig(
                model_path=model_path,
                port=port,
                page_size=psize,
                context_length=32768,
                mem_fraction_static=0.50,
                max_total_tokens=262144,
                max_mamba_cache_size=48,
                mamba_scheduler_strategy=strat,
                schedule_policy="lpm",
                enable_hierarchical_cache=False,
            )
            for aligned in (True, False):
                bmode = "aligned" if aligned else "mid_split"
                for rep in (1, 2):
                    jobs.append(
                        TrialJob(
                            run_id=f"s4b-split-{strat}-{bmode}-rep{rep}",
                            axis="axis1",
                            sweep="s4b_split_strategy",
                            experiment_name=bmode,
                            condition=strat,
                            repeat=rep,
                            seed=200 + rep,
                            server_cfg=cfg,
                            policy_mode="fcfs",
                            admission_limit=4,
                            trace_kind="branch_split",
                            trace_kwargs=dict(
                                root_prefix_tokens=16384,
                                num_branches=8,
                                aligned=aligned,
                                branch_suffix_tokens=512,
                                output_tokens=32,
                                context_len=32768,
                            ),
                        )
                    )

    # 4. s4b_mixed_depth: 8 deep agents (16K, 4 turns, unique) + K shallow 1K noise sessions (K in 0, 16, 48, 96)
    # Fixed tight Mamba pool (36 slots) + abundant KV pool (262K tokens = 8 GB) (n=3)
    if want("s4b_mixed_depth"):
        cfg_mix = ServerConfig(
            model_path=model_path,
            port=port,
            page_size=64,
            context_length=32768,
            mem_fraction_static=0.50,
            max_total_tokens=262144,
            max_mamba_cache_size=36,
            mamba_scheduler_strategy="extra_buffer",
            schedule_policy="lpm",
            enable_hierarchical_cache=False,
        )
        for k_sh in (0, 16, 48, 96):
            for rep in (1, 2, 3):
                jobs.append(
                    TrialJob(
                        run_id=f"s4b-mixed_depth-k{k_sh:02d}-l1-rep{rep}",
                        axis="axis1",
                        sweep="s4b_mixed_depth",
                        experiment_name=f"deep8_16k_shallow{k_sh:02d}_1k",
                        condition="l1_mamba_radix",
                        repeat=rep,
                        seed=300 + rep,
                        server_cfg=cfg_mix,
                        policy_mode="fcfs",
                        admission_limit=6,
                        trace_kind="mixed_depth",
                        trace_kwargs=dict(
                            num_deep_sessions=8,
                            deep_prefix_tokens=16384,
                            deep_turns=4,
                            deep_groups=8,
                            deep_tool_delay_s=0.8,
                            num_shallow_sessions=k_sh,
                            shallow_prefix_tokens=1024,
                            shallow_turns=1,
                            shallow_arrival_span_s=5.0,
                            turn_increment_tokens=256,
                            output_tokens=32,
                            context_len=32768,
                        ),
                    )
                )

    # =========================================================================
    # AXIS 2: L1 vs L2 HiCache vs Linear Recompute Phase Diagram & Tool Delays
    # =========================================================================

    # Shared tier server configs (tight L1 Mamba=40 -> 24 unique sessions overflow L1 into L2!)
    tier_cfgs = [
        (
            "reuse_off",
            ServerConfig(
                model_path=model_path,
                port=port,
                page_size=64,
                context_length=66560,
                mem_fraction_static=0.55,
                max_total_tokens=327680,   # 10 GB GPU KV (fits 4x64K or 12x16K comfortably)
                max_mamba_cache_size=40,   # 40 GPU Mamba slots (overflows cleanly at 24 unique sessions)
                mamba_scheduler_strategy="extra_buffer",
                schedule_policy="lpm",
                disable_radix_cache=True,
                enable_hierarchical_cache=False,
            ),
        ),
        (
            "l1_only",
            ServerConfig(
                model_path=model_path,
                port=port,
                page_size=64,
                context_length=66560,
                mem_fraction_static=0.55,
                max_total_tokens=327680,
                max_mamba_cache_size=40,
                mamba_scheduler_strategy="extra_buffer",
                schedule_policy="lpm",
                disable_radix_cache=False,
                enable_hierarchical_cache=False,
            ),
        ),
        (
            "l1_l2_hicache",
            ServerConfig(
                model_path=model_path,
                port=port,
                page_size=64,
                context_length=66560,
                mem_fraction_static=0.55,
                max_total_tokens=327680,
                max_mamba_cache_size=40,
                mamba_scheduler_strategy="extra_buffer",
                schedule_policy="lpm",
                disable_radix_cache=False,
                enable_hierarchical_cache=True,
                hicache_io_backend="direct",
                hicache_write_policy="write_through",
                hicache_ratio=2.5,         # ~25 GB Host KV + ~100 Host Mamba slots
            ),
        ),
    ]

    # 5. s4b_hicache_phase: 2D grid (L in 4K, 16K, 32K) x (c in 4, 12) + (L=64K, c=4)
    # 24 unique sessions (16 at 64K), 3 turns, tool_delay=1.5s -> directly maps L1 vs L2 vs recompute!
    if want("s4b_hicache_phase") or want("s4b_tool_delay_tiers"):
        for cond, cfg in tier_cfgs:
            if want("s4b_hicache_phase"):
                grid = [
                    (4096, 4, 24, 3),
                    (4096, 12, 24, 3),
                    (16384, 4, 24, 3),
                    (16384, 12, 24, 3),
                    (32768, 4, 24, 3),
                    (32768, 12, 24, 3),
                    (65536, 4, 16, 2),
                ]
                for L, conc, nsess, nturns in grid:
                    # Keep concurrency <= max_running_requests (~8 under mamba=40) via admission_limit=conc
                    # (extra_buffer handles queued >8 inside SGLang cleanly with preemption/FCFS!)
                    jobs.append(
                        TrialJob(
                            run_id=f"s4b-phase-L{L//1024}k-c{conc:02d}-{cond}-rep1",
                            axis="axis2",
                            sweep="s4b_hicache_phase",
                            experiment_name=f"L{L//1024}k_c{conc:02d}_g{nsess}",
                            condition=cond,
                            repeat=1,
                            seed=401,
                            server_cfg=cfg,
                            policy_mode="fcfs",
                            admission_limit=conc,
                            trace_kind="homogeneous",
                            trace_kwargs=dict(
                                prefix_tokens=L,
                                turns=nturns,
                                num_sessions=nsess,
                                num_prefix_groups=nsess,
                                turn_increment_tokens=256,
                                output_tokens=32,
                                tool_delay_s=1.5,
                                context_len=66560,
                            ),
                        )
                    )

            # 6. s4b_tool_delay_tiers: Directly revisits Track A's negative g=24 unique-prefix boundary!
            # L=16K, 24 unique sessions, 4 turns, c=8, tool_delay in {0.5s, 2.0s, 6.0s} x n=3
            if want("s4b_tool_delay_tiers"):
                for delay in (0.5, 2.0, 6.0):
                    dtag = str(delay).replace(".", "p")
                    for rep in (1, 2, 3):
                        jobs.append(
                            TrialJob(
                                run_id=f"s4b-tool_tiers-d{dtag}-{cond}-rep{rep}",
                                axis="axis2",
                                sweep="s4b_tool_delay_tiers",
                                experiment_name=f"g24_16k_d{dtag}",
                                condition=cond,
                                repeat=rep,
                                seed=500 + rep,
                                server_cfg=cfg,
                                policy_mode="fcfs",
                                admission_limit=8,
                                trace_kind="homogeneous",
                                trace_kwargs=dict(
                                    prefix_tokens=16384,
                                    turns=4,
                                    num_sessions=24,
                                    num_prefix_groups=24,
                                    turn_increment_tokens=256,
                                    output_tokens=32,
                                    tool_delay_s=delay,
                                    context_len=66560,
                                ),
                            )
                        )

    return jobs


def _build_trace(job: TrialJob, vocab: tuple[int, ...]) -> HybridAgentTrace:
    kw = dict(job.trace_kwargs)
    kw["seed"] = job.seed
    if job.trace_kind == "homogeneous":
        return generate_homogeneous_trace(vocab=vocab, **kw)
    if job.trace_kind == "mixed_depth":
        return generate_mixed_depth_trace(vocab=vocab, **kw)
    if job.trace_kind == "branch_split":
        return generate_branch_split_trace(vocab=vocab, **kw)
    raise ValueError(f"Unknown trace_kind: {job.trace_kind}")


def _load_existing_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["run_id"])
    return ids


def _append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--sweeps", nargs="*", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sweep_set = set(args.sweeps) if args.sweeps else None
    jobs = build_stage4b_jobs(model_path=args.model_path, port=args.port, sweeps=sweep_set)
    existing = _load_existing_ids(OUT_JSONL) if args.skip_existing else set()
    pending = [j for j in jobs if j.run_id not in existing]
    print(f"Stage 4B: total={len(jobs)} jobs, skipping={len(jobs) - len(pending)}, pending={len(pending)}")
    if args.dry_run:
        unique_cfgs = len({j.server_cfg.config_key() for j in pending})
        print(f"Unique server boots needed: {unique_cfgs}")
        for j in pending[:20]:
            print(f"  {j.run_id} | {j.sweep} | {j.experiment_name} | {j.condition}")
        return 0

    vocab = load_safe_vocab_ids(args.model_path)
    gpu = probe_gpu_info()
    sg_ver = get_sglang_version()

    active_srv: ModernSGLangServer | None = None
    active_key: tuple | None = None
    boot_idx = 0

    try:
        for i, job in enumerate(pending, 1):
            ckey = job.server_cfg.config_key()
            if active_srv is None or ckey != active_key:
                if active_srv is not None:
                    active_srv.stop()
                    active_srv = None
                boot_idx += 1
                log_p = LOG_DIR / f"s4b_boot{boot_idx:02d}_{job.sweep}_{job.condition}.log"
                print(f"\n[Boot #{boot_idx}] {job.sweep}/{job.condition} -> {log_p.name}", flush=True)
                active_srv = ModernSGLangServer(job.server_cfg, log_p)
                startup = active_srv.start()
                active_key = ckey
                print(f"  Ready: mamba_slots={startup['max_mamba_cache_size']}, kv_tokens={startup['max_total_num_tokens']}, max_running={startup['max_running_requests']}", flush=True)
            else:
                active_srv.flush_cache()

            trace = _build_trace(job, vocab)
            log_off = active_srv.log_offset()
            t0 = time.perf_counter()
            metrics, _ = replay_stage4_trace(
                trace,
                base_url=active_srv.base_url,
                policy_mode=job.policy_mode,
                admission_limit=job.admission_limit,
                request_timeout_s=180.0,
                save_records_path=REQ_DIR / f"{job.run_id}.jsonl",
            )
            elapsed = time.perf_counter() - t0
            log_slice = active_srv.read_log_since(log_off)
            log_stats = parse_log_window(log_slice)
            prom = active_srv.get_metrics()

            row = {
                "run_id": job.run_id,
                "stage": "4B",
                "axis": job.axis,
                "sweep": job.sweep,
                "experiment_name": job.experiment_name,
                "condition": job.condition,
                "repeat": job.repeat,
                "seed": job.seed,
                "sglang_version": sg_ver,
                "model_path": args.model_path,
                "model_revision": snapshot_revision(args.model_path),
                "tokenizer_revision": snapshot_revision(args.model_path),
                "faithful": False,
                "adaptation_reasons": ["Hybrid-model extension with Qwen3.5-9B"],
                "precision": "bfloat16",
                **gpu,
                "server_command": " ".join(job.server_cfg.build_argv()),
                "mamba_scheduler_strategy": job.server_cfg.mamba_scheduler_strategy,
                "mamba_full_memory_ratio": job.server_cfg.mamba_full_memory_ratio,
                "enable_hierarchical_cache": job.server_cfg.enable_hierarchical_cache,
                "disable_radix_cache": job.server_cfg.disable_radix_cache,
                "policy_mode": job.policy_mode,
                "admission_limit": job.admission_limit,
                "trace_kind": job.trace_kind,
                "trace_params": job.trace_kwargs,
                "prefix_match_verified": trace.prefix_match_verified,
                "theoretical_hit_rate": trace.theoretical_hit_rate,
                **active_srv.startup_info,
                **metrics,
                **log_stats,
                "prom_snapshot": prom,
                "trial_wall_s": round(elapsed, 2),
            }
            _append_row(OUT_JSONL, row)
            t50_ms = (metrics["ttft_p50_s"] or 0) * 1000
            t95_ms = (metrics["ttft_p95_s"] or 0) * 1000
            hit_pct = (metrics["hit_rate"] or 0) * 100
            extra = ""
            if "deep_ttft_p50_s" in metrics and metrics["deep_ttft_p50_s"] is not None:
                extra = f" | deep_p50={metrics['deep_ttft_p50_s']*1000:.0f}ms deep_hit={(metrics['deep_hit_rate'] or 0)*100:.1f}%"
            print(
                f"  [{i:3d}/{len(pending)}] {job.run_id:42s} "
                f"hit={hit_pct:5.1f}% (theo={trace.theoretical_hit_rate*100:4.1f}%) "
                f"p50={t50_ms:6.1f}ms p95={t95_ms:6.1f}ms rps={metrics['requests_per_s'] or 0:5.2f} "
                f"err={metrics['error_count']} mamba_max={log_stats['mamba_usage_max']} kv_max={log_stats['full_token_usage_max']}"
                f"{extra}",
                flush=True,
            )
    finally:
        if active_srv is not None:
            active_srv.stop()

    print(f"\nStage 4B complete! Rows in {OUT_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
