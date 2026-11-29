"""Build a self-contained, interactive Two-Era HTML final project report from real JSONL data.

Reads ONLY measured rows from:
- Track A (2024 Pure-Transformer, SGLang v0.1.5 + FP16 Llama-2-7B-Chat):
    - results/raw/stage1.jsonl (48 rows)
    - results/raw/stage2.jsonl (100 rows)
    - results/raw/stage3.jsonl (63 rows)
- Track B (2026 Hybrid-Attention, SGLang 0.5.10.post1 + BF16 Qwen/Qwen3.5-9B):
    - results/raw/stage4_probe.jsonl (6 probe records)
    - results/raw/stage4b_diagnosis.jsonl (102 rows)
    - results/raw/stage4c_evaluation.jsonl (102 rows)

Total: 421 real hardware measurements on NVIDIA A100 80GB PCIe.
Outputs report/final_report.html with zero external CDN dependencies (offline-ready).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
OUT_HTML = ROOT / "report" / "final_report.html"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required measured data file missing: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _mean_sd(vals: list[float | None], scale: float = 1.0) -> dict:
    clean = [float(v) * scale for v in vals if v is not None]
    if not clean:
        return {"mean": None, "sd": None, "n": 0}
    return {
        "mean": statistics.mean(clean),
        "sd": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "n": len(clean),
    }


def _r(val: float | None, ndigits: int = 1) -> float | None:
    return round(val, ndigits) if val is not None else None


# ---------------------------------------------------------------------------
# Track A Aggregators (Stages 1-3, 211 rows)
# ---------------------------------------------------------------------------

def aggregate_stage1(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["workload"], int(r["parallel"]), r["condition"])].append(r)

    labels = {
        "mmlu": "5-Shot MMLU (--nsub 10)",
        "hellaswag": "20-Shot HellaSwag (200q, sgl.select)",
        "mt_short": "Multi-Turn Chat Short (4t, 4–8 tok)",
        "mt_long": "Multi-Turn Chat Long (4t, 256–512 tok)",
    }
    short_labels = {
        "mmlu": "MMLU",
        "hellaswag": "HellaSwag",
        "mt_short": "MT-Short",
        "mt_long": "MT-Long",
    }
    summary = []
    for w in ("mmlu", "hellaswag", "mt_short", "mt_long"):
        for p in (64, 1):
            on = groups[(w, p, "reuse_on_lpm")]
            off = groups[(w, p, "reuse_off")]
            on_lat = _mean_sd([r["latency_s"] for r in on])
            off_lat = _mean_sd([r["latency_s"] for r in off])
            on_pps = _mean_sd([r["programs_per_s"] for r in on])
            off_pps = _mean_sd([r["programs_per_s"] for r in off])
            on_hit = _mean_sd([r["hit_rate"] for r in on], 100.0)
            off_hit = _mean_sd([r["hit_rate"] for r in off], 100.0)
            on_acc = _mean_sd([r["accuracy"] for r in on])
            off_acc = _mean_sd([r["accuracy"] for r in off])
            speedup = (
                on_pps["mean"] / off_pps["mean"]
                if p == 64
                else off_lat["mean"] / on_lat["mean"]
            )
            on_tok = int(statistics.mean([r["cached_tokens"] + r["new_tokens"] for r in on]))
            off_tok = int(statistics.mean([r["cached_tokens"] + r["new_tokens"] for r in off]))
            summary.append(
                {
                    "workload": w,
                    "label": labels[w],
                    "short_label": short_labels[w],
                    "parallel": p,
                    "n": len(on),
                    "num_requests": on[0]["num_requests"],
                    "on_lat_mean": round(on_lat["mean"], 3),
                    "on_lat_sd": round(on_lat["sd"], 3),
                    "off_lat_mean": round(off_lat["mean"], 3),
                    "off_lat_sd": round(off_lat["sd"], 3),
                    "on_pps_mean": round(on_pps["mean"], 2),
                    "off_pps_mean": round(off_pps["mean"], 2),
                    "speedup": round(speedup, 2),
                    "on_hit_pct": round(on_hit["mean"], 2),
                    "off_hit_pct": round(off_hit["mean"], 2),
                    "on_acc": _r(on_acc["mean"], 3),
                    "off_acc": _r(off_acc["mean"], 3),
                    "on_total_tokens": on_tok,
                    "off_total_tokens": off_tok,
                }
            )
    return summary


def aggregate_stage2(rows: list[dict]) -> dict[str, list[dict]]:
    order: dict[str, list[str]] = defaultdict(list)
    by_key: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        sw, exp, cond = r["sweep"], r["experiment_name"], r["condition"]
        if exp not in order[sw]:
            order[sw].append(exp)
        by_key[(sw, exp, cond)].append(r)

    def _short_tag(sweep: str, r: dict) -> str:
        if sweep == "prefix_length":
            return f"prefix={r['prefix_tokens_target']}"
        if sweep == "trajectory_turns":
            return f"turns={r['turns']}"
        if sweep == "concurrency":
            return f"c={r['concurrency']}"
        if sweep == "tool_delay":
            return f"delay={r['tool_delay_s']}s"
        if sweep == "cache_pressure_workset":
            return f"groups={r['num_prefix_groups']}"
        if sweep == "cache_pressure_capacity":
            return f"mem={r['mem_fraction_static']:.2f} ({r['max_total_num_token']/1000:.1f}K)"
        if sweep == "arrival_rate":
            return f"rate={r['arrival_rate_rps']}/s"
        return r["experiment_name"]

    out: dict[str, list[dict]] = {}
    for sw, exps in order.items():
        items = []
        for exp in exps:
            on = by_key[(sw, exp, "reuse_on_lpm")]
            off = by_key[(sw, exp, "reuse_off")]
            on_t50 = _mean_sd([r["ttft_p50_s"] for r in on], 1000.0)
            off_t50 = _mean_sd([r["ttft_p50_s"] for r in off], 1000.0)
            on_t95 = _mean_sd([r["ttft_p95_s"] for r in on], 1000.0)
            off_t95 = _mean_sd([r["ttft_p95_s"] for r in off], 1000.0)
            on_hit = _mean_sd([r["hit_rate"] for r in on], 100.0)
            on_rps = _mean_sd([r["requests_per_s"] for r in on])
            off_rps = _mean_sd([r["requests_per_s"] for r in off])
            on_s50 = _mean_sd([r["session_completion_p50_s"] for r in on])
            off_s50 = _mean_sd([r["session_completion_p50_s"] for r in off])
            spd = off_t50["mean"] / on_t50["mean"] if (on_t50["mean"] and off_t50["mean"]) else None
            items.append(
                {
                    "experiment_name": exp,
                    "short": _short_tag(sw, on[0]),
                    "n": len(on),
                    "kv_tokens": on[0]["max_total_num_token"],
                    "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
                    "on_hit_mean": round(on_hit["mean"], 1),
                    "on_hit_sd": round(on_hit["sd"], 1),
                    "on_t50_mean": round(on_t50["mean"], 1),
                    "on_t50_sd": round(on_t50["sd"], 1),
                    "off_t50_mean": round(off_t50["mean"], 1),
                    "off_t50_sd": round(off_t50["sd"], 1),
                    "on_t95_mean": round(on_t95["mean"], 1),
                    "off_t95_mean": round(off_t95["mean"], 1),
                    "speedup": _r(spd, 2),
                    "on_rps": round(on_rps["mean"], 2),
                    "off_rps": round(off_rps["mean"], 2),
                    "on_s50": _r(on_s50["mean"], 2),
                    "off_s50": _r(off_s50["mean"], 2),
                    "on_errors": sum(r["error_count"] for r in on),
                    "off_errors": sum(r["error_count"] for r in off),
                }
            )
        out[sw] = items
    return out


def aggregate_stage3(rows: list[dict]) -> dict:
    cond_order = ("reuse_off", "reuse_on_stock_lpm", "reuse_on_fcfs_proxy", "reuse_on_prefix_age")
    scenarios = ("workset_g12_m024", "a10g_g12_m026", "tool_delay_g8_m024", "workset_g24_m024")
    comp_rows = [r for r in rows if r["sweep"] == "comparison"]
    abl_rows = [r for r in rows if r["sweep"] == "age_ablation"]

    comp: dict[str, list[dict]] = {}
    for sc in scenarios:
        entries = []
        for cond in cond_order:
            grp = [r for r in comp_rows if r["experiment_name"] == sc and r["condition"] == cond]
            t50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
            t95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
            hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
            rps = _mean_sd([r["requests_per_s"] for r in grp])
            s50 = _mean_sd([r["session_completion_p50_s"] for r in grp])
            qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
            age_adm = _mean_sd([r["age_cap_admissions"] for r in grp])
            entries.append(
                {
                    "condition": cond,
                    "n": len(grp),
                    "kv_tokens": grp[0]["max_total_num_token"],
                    "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                    "hit_mean": round(hit["mean"], 1),
                    "hit_sd": round(hit["sd"], 1),
                    "t50_mean": round(t50["mean"], 1),
                    "t50_sd": round(t50["sd"], 1),
                    "t95_mean": round(t95["mean"], 1),
                    "t95_sd": round(t95["sd"], 1),
                    "rps_mean": round(rps["mean"], 2),
                    "rps_sd": round(rps["sd"], 2),
                    "s50_mean": _r(s50["mean"], 2),
                    "s50_sd": _r(s50["sd"], 2),
                    "qmax_mean": round(qmax["mean"], 2),
                    "qmax_sd": round(qmax["sd"], 2),
                    "age_adm_mean": round(age_adm["mean"], 1),
                    "oom_runs": sum(1 for r in grp if r["error_count"] > 0),
                    "total_errors": sum(r["error_count"] for r in grp),
                }
            )
        comp[sc] = entries

    ablation = []
    fcfs_ref = next(e for e in comp["workset_g12_m024"] if e["condition"] == "reuse_on_fcfs_proxy")
    ablation.append(
        {
            "label": "FCFS Proxy",
            "age_cap_s": -1,
            "hit_mean": fcfs_ref["hit_mean"],
            "hit_sd": fcfs_ref["hit_sd"],
            "t50_mean": fcfs_ref["t50_mean"],
            "t50_sd": fcfs_ref["t50_sd"],
            "t95_mean": fcfs_ref["t95_mean"],
            "t95_sd": fcfs_ref["t95_sd"],
            "rps_mean": fcfs_ref["rps_mean"],
            "s50_mean": fcfs_ref["s50_mean"],
            "qmax_mean": fcfs_ref["qmax_mean"],
            "qmax_sd": fcfs_ref["qmax_sd"],
            "age_adm_mean": 0.0,
            "is_baseline": True,
        }
    )
    for cap in (2.0, 5.0, 8.0, 15.0, None):
        grp = [r for r in abl_rows if r["age_cap_s"] == cap]
        t50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
        t95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        rps = _mean_sd([r["requests_per_s"] for r in grp])
        s50 = _mean_sd([r["session_completion_p50_s"] for r in grp])
        qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
        age_adm = _mean_sd([r["age_cap_admissions"] for r in grp])
        ablation.append(
            {
                "label": "No Cap" if cap is None else f"{cap:.0f}s Cap",
                "age_cap_s": cap,
                "hit_mean": round(hit["mean"], 1),
                "hit_sd": round(hit["sd"], 1),
                "t50_mean": round(t50["mean"], 1),
                "t50_sd": round(t50["sd"], 1),
                "t95_mean": round(t95["mean"], 1),
                "t95_sd": round(t95["sd"], 1),
                "rps_mean": round(rps["mean"], 2),
                "s50_mean": _r(s50["mean"], 2),
                "qmax_mean": round(qmax["mean"], 2),
                "qmax_sd": round(qmax["sd"], 2),
                "age_adm_mean": round(age_adm["mean"], 1),
                "is_baseline": False,
            }
        )

    return {"comparison": comp, "ablation": ablation}


# ---------------------------------------------------------------------------
# Track B Aggregators (Stages 4A, 4B, 4C — 210 rows)
# ---------------------------------------------------------------------------

def aggregate_stage4a(rows: list[dict]) -> dict:
    split_cliff = []
    curve = []
    for r in rows:
        if r["probe"] == "split_cliff":
            split_cliff.append(
                {
                    "strategy": r["strategy"],
                    "page_size": r["page_size"],
                    "mamba_slots": r["startup"]["max_mamba_cache_size"],
                    "max_running": r["startup"]["max_running_requests"],
                    "siblings": [
                        {
                            "sibling": s["sibling"],
                            "hit_pct": round(s["hit_rate"] * 100.0, 2),
                            "ttft_ms": round(s["ttft_ms"], 1),
                            "cached_tokens": s["cached_tokens"],
                        }
                        for s in r["siblings"]
                    ],
                }
            )
        elif r["probe"] == "l1_l2_recompute_curve":
            curve.append(
                {
                    "prefix_len": r["prefix_len"],
                    "label": f"{r['prefix_len'] // 1024}K",
                    "recompute_ms": round(r["recompute_cold"]["ttft_ms"], 1),
                    "l1_ms": round(r["l1_hit"]["ttft_ms"], 1),
                    "l2_ms": round(r["l2_reload"]["ttft_ms"], 1),
                    "l1_speedup": round(r["l1_speedup"], 2),
                    "l2_speedup": round(r["l2_speedup"], 2),
                    "l2_hit_pct": round(r["l2_reload"]["hit_rate"] * 100.0, 1),
                }
            )
    curve.sort(key=lambda x: x["prefix_len"])
    split_cliff.sort(key=lambda x: 0 if x["strategy"] == "no_buffer" else 1)
    return {"split_cliff": split_cliff, "curve": curve}


def aggregate_stage4b(rows: list[dict]) -> dict:
    # 1. Dual-pool ratio sweep
    ratio_order = ["ratio_0.08", "ratio_0.20", "ratio_0.40", "ratio_0.70", "ratio_0.90"]
    ratio_data = []
    for rk in ratio_order:
        grp = [r for r in rows if r["sweep"] == "s4b_mamba_ratio" and r["experiment_name"] == rk]
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        p50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
        p95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
        rps = _mean_sd([r["requests_per_s"] for r in grp])
        kv = _mean_sd([r["full_token_usage_max"] for r in grp], 100.0)
        mb = _mean_sd([r["mamba_usage_max"] for r in grp], 100.0)
        ratio_data.append(
            {
                "ratio": grp[0]["mamba_full_memory_ratio"],
                "label": f"r={grp[0]['mamba_full_memory_ratio']:.2f} ({grp[0]['max_mamba_cache_size']} sl)",
                "mamba_slots": grp[0]["max_mamba_cache_size"],
                "kv_tokens": grp[0]["max_total_num_tokens"],
                "max_running": grp[0]["max_running_requests"],
                "n": len(grp),
                "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                "hit_mean": round(hit["mean"], 1),
                "p50_ms": round(p50["mean"], 1),
                "p95_ms": round(p95["mean"], 1),
                "rps": round(rps["mean"], 2),
                "kv_max_pct": round(kv["mean"], 1),
                "mamba_max_pct": round(mb["mean"], 1),
            }
        )

    # 2. Slot-bound thrashing cliff
    slot_order = [("g04_m36_kv262k", "g=4"), ("g12_m36_kv262k", "g=12"), ("g24_m36_kv262k", "g=24"), ("g32_m36_kv262k", "g=32")]
    slot_data = []
    for ek, glbl in slot_order:
        on = [r for r in rows if r["sweep"] == "s4b_slot_thrashing" and r["experiment_name"] == ek and r["condition"] == "l1_mamba_radix"]
        off = [r for r in rows if r["sweep"] == "s4b_slot_thrashing" and r["experiment_name"] == ek and r["condition"] == "reuse_off"]
        on_hit = _mean_sd([r["hit_rate"] for r in on], 100.0)
        on_p50 = _mean_sd([r["ttft_p50_s"] for r in on], 1000.0)
        off_p50 = _mean_sd([r["ttft_p50_s"] for r in off], 1000.0)
        on_rps = _mean_sd([r["requests_per_s"] for r in on])
        off_rps = _mean_sd([r["requests_per_s"] for r in off])
        kv = _mean_sd([r["full_token_usage_max"] for r in on], 100.0)
        mb = _mean_sd([r["mamba_usage_max"] for r in on], 100.0)
        slot_data.append(
            {
                "label": glbl,
                "experiment_name": ek,
                "n": len(on),
                "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
                "on_hit_mean": round(on_hit["mean"], 1),
                "on_hit_sd": round(on_hit["sd"], 1),
                "on_p50_ms": round(on_p50["mean"], 1),
                "off_p50_ms": round(off_p50["mean"], 1),
                "speedup": round(off_p50["mean"] / on_p50["mean"], 2),
                "on_rps": round(on_rps["mean"], 2),
                "off_rps": round(off_rps["mean"], 2),
                "kv_max_pct": round(kv["mean"], 1),
                "mamba_max_pct": round(mb["mean"], 1),
            }
        )

    # 3. Mixed-depth 1K + 16K LRU eviction
    md_order = [
        ("deep8_16k_shallow00_1k", "K=0 (Clean)"),
        ("deep8_16k_shallow16_1k", "K=16 (1K Noise)"),
        ("deep8_16k_shallow48_1k", "K=48 (1K Noise)"),
        ("deep8_16k_shallow96_1k", "K=96 (1K Noise)"),
    ]
    mixed_data = []
    base_deep_p50 = None
    for ek, lbl in md_order:
        grp = [r for r in rows if r["sweep"] == "s4b_mixed_depth" and r["experiment_name"] == ek]
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        dhit = _mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)
        dp50 = _mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)
        sp50 = _mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)
        rps = _mean_sd([r["requests_per_s"] for r in grp])
        kv = _mean_sd([r["full_token_usage_max"] for r in grp], 100.0)
        mb = _mean_sd([r["mamba_usage_max"] for r in grp], 100.0)
        if base_deep_p50 is None:
            base_deep_p50 = dp50["mean"]
        mixed_data.append(
            {
                "label": lbl,
                "experiment_name": ek,
                "n": len(grp),
                "overall_hit_pct": round(hit["mean"], 1),
                "deep_hit_pct": round(dhit["mean"], 1),
                "deep_p50_ms": round(dp50["mean"], 1),
                "deep_slowdown": round(dp50["mean"] / base_deep_p50, 2),
                "shallow_p50_ms": _r(sp50["mean"], 1),
                "rps": round(rps["mean"], 2),
                "kv_max_pct": round(kv["mean"], 1),
                "mamba_max_pct": round(mb["mean"], 1),
            }
        )

    # 4. Split strategy at L=16384 (2x chunked_prefill_size=8192)
    split_data = []
    for ek, elbl in (("aligned", "Aligned (16K Root+8 Branches)"), ("mid_split", "Mid-Split (16K Shared Prefix)")):
        for cond in ("no_buffer", "extra_buffer"):
            grp = [r for r in rows if r["sweep"] == "s4b_split_strategy" and r["experiment_name"] == ek and r["condition"] == cond]
            hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
            p50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
            p95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
            mb = _mean_sd([r["mamba_usage_max"] for r in grp], 100.0)
            split_data.append(
                {
                    "label": f"{cond} · {ek}",
                    "experiment_label": elbl,
                    "condition": cond,
                    "n": len(grp),
                    "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                    "hit_pct": round(hit["mean"], 1),
                    "p50_ms": round(p50["mean"], 1),
                    "p95_ms": round(p95["mean"], 1),
                    "mamba_max_pct": round(mb["mean"], 1),
                }
            )

    # 5. HiCache 2D (L, c) Phase Grid
    phase_order = [
        ("L4k_c04_g24", "4K, c=4"),
        ("L4k_c12_g24", "4K, c=12"),
        ("L16k_c04_g24", "16K, c=4"),
        ("L16k_c12_g24", "16K, c=12"),
        ("L32k_c04_g24", "32K, c=4"),
        ("L32k_c12_g24", "32K, c=12"),
        ("L64k_c04_g16", "64K, c=4 (g=16)"),
    ]
    phase_data = []
    for ek, lbl in phase_order:
        off = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "reuse_off")
        l1 = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "l1_only")
        hi = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "l1_l2_hicache")
        phase_data.append(
            {
                "experiment_name": ek,
                "label": lbl,
                "theo_hit_pct": round(hi["theoretical_hit_rate"] * 100.0, 1),
                "off_p50_ms": round(off["ttft_p50_s"] * 1000.0, 1),
                "off_rps": round(off["requests_per_s"], 2),
                "l1_hit_pct": round(l1["hit_rate"] * 100.0, 1),
                "l1_p50_ms": round(l1["ttft_p50_s"] * 1000.0, 1),
                "l1_rps": round(l1["requests_per_s"], 2),
                "hi_hit_pct": round(hi["hit_rate"] * 100.0, 1),
                "hi_p50_ms": round(hi["ttft_p50_s"] * 1000.0, 1),
                "hi_rps": round(hi["requests_per_s"], 2),
                "speedup_vs_l1": round(l1["ttft_p50_s"] / max(1e-6, hi["ttft_p50_s"]), 2),
                "speedup_vs_off": round(off["ttft_p50_s"] / max(1e-6, hi["ttft_p50_s"]), 2),
            }
        )

    # 6. Zero-Sharing g=24 Tool-Delay Rescue (n=3)
    td_order = [("g24_16k_d0p5", "d = 0.5s"), ("g24_16k_d2p0", "d = 2.0s"), ("g24_16k_d6p0", "d = 6.0s")]
    td_data = []
    for ek, lbl in td_order:
        off = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers" and r["experiment_name"] == ek and r["condition"] == "reuse_off"]
        l1 = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers" and r["experiment_name"] == ek and r["condition"] == "l1_only"]
        hi = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers" and r["experiment_name"] == ek and r["condition"] == "l1_l2_hicache"]
        off_p50 = _mean_sd([r["ttft_p50_s"] for r in off], 1000.0)
        l1_p50 = _mean_sd([r["ttft_p50_s"] for r in l1], 1000.0)
        hi_p50 = _mean_sd([r["ttft_p50_s"] for r in hi], 1000.0)
        l1_hit = _mean_sd([r["hit_rate"] for r in l1], 100.0)
        hi_hit = _mean_sd([r["hit_rate"] for r in hi], 100.0)
        off_rps = _mean_sd([r["requests_per_s"] for r in off])
        l1_rps = _mean_sd([r["requests_per_s"] for r in l1])
        hi_rps = _mean_sd([r["requests_per_s"] for r in hi])
        td_data.append(
            {
                "label": lbl,
                "experiment_name": ek,
                "n": len(hi),
                "theo_hit_pct": round(hi[0]["theoretical_hit_rate"] * 100.0, 1),
                "off_p50_ms": round(off_p50["mean"], 1),
                "off_rps": round(off_rps["mean"], 2),
                "l1_hit_pct": round(l1_hit["mean"], 1),
                "l1_p50_ms": round(l1_p50["mean"], 1),
                "l1_rps": round(l1_rps["mean"], 2),
                "hi_hit_pct": round(hi_hit["mean"], 1),
                "hi_p50_ms": round(hi_p50["mean"], 1),
                "hi_p50_sd": round(hi_p50["sd"], 1),
                "hi_rps": round(hi_rps["mean"], 2),
                "speedup_vs_l1": round(l1_p50["mean"] / hi_p50["mean"], 1),
                "rps_gain_vs_l1": round(hi_rps["mean"] / l1_rps["mean"], 2),
            }
        )

    return {
        "mamba_ratio": ratio_data,
        "slot_thrashing": slot_data,
        "mixed_depth": mixed_data,
        "split_strategy": split_data,
        "hicache_phase": phase_data,
        "tool_delay_tiers": td_data,
    }


def aggregate_stage4c(rows: list[dict]) -> dict:
    comp_rows = [r for r in rows if r["sweep"] == "comparison"]
    abl_rows = [r for r in rows if r["sweep"] == "ablation"]

    scenarios = ("slot_thrash_g12", "mixed_depth_1k_16k", "hicache_unique_g24", "boundary_short_unique")
    cond_order = (
        "reuse_off",
        "fcfs_proxy_l1",
        "prefix_age_l1",
        "hybrid_value_age_l1",
        "stock_l1_direct",
        "stock_hicache_direct",
        "hybrid_value_age_hicache",
    )

    comp: dict[str, list[dict]] = {}
    for sc in scenarios:
        entries = []
        for cid in cond_order:
            grp = [r for r in comp_rows if r["scenario"] == sc and r["condition"] == cid]
            hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
            p50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
            p95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
            rps = _mean_sd([r["requests_per_s"] for r in grp])
            qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
            dhit = _mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)
            dp50 = _mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)
            sp50 = _mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)
            entries.append(
                {
                    "condition": cid,
                    "n": len(grp),
                    "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                    "hit_mean": round(hit["mean"], 1),
                    "hit_sd": round(hit["sd"], 1),
                    "p50_mean": round(p50["mean"], 1),
                    "p50_sd": round(p50["sd"], 1),
                    "p95_mean": round(p95["mean"], 1),
                    "p95_sd": round(p95["sd"], 1),
                    "rps_mean": round(rps["mean"], 2),
                    "rps_sd": round(rps["sd"], 2),
                    "qmax_mean": round(qmax["mean"], 2),
                    "deep_hit_mean": _r(dhit["mean"], 1),
                    "deep_p50_mean": _r(dp50["mean"], 1),
                    "shallow_p50_mean": _r(sp50["mean"], 1),
                    "errors": sum(r["error_count"] for r in grp),
                }
            )
        comp[sc] = entries

    # Ablation on mixed_depth_1k_16k (L1-only)
    abl_specs = [
        ("fcfs_proxy_l1", "FCFS Proxy (L1)", True, True),
        ("hybrid_value_age_cap2p0", "Cap 2s (DW=On)", False, False),
        ("hybrid_value_age_cap5p0", "Cap 5s (DW=On)", False, False),
        ("hybrid_value_age_cap8p0", "Cap 8s (DW=On)", False, False),
        ("hybrid_value_age_cap8p0_dw0", "Cap 8s (DW=Off)", False, False),
        ("hybrid_value_age_cap15p0", "Cap 15s (DW=On)", False, False),
        ("hybrid_value_age_capinf", "No Cap (DW=On)", False, False),
    ]
    ablation = []
    for cid, lbl, from_comp, is_base in abl_specs:
        grp = (
            [r for r in comp_rows if r["scenario"] == "mixed_depth_1k_16k" and r["condition"] == cid]
            if from_comp
            else [r for r in abl_rows if r["condition"] == cid]
        )
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        dhit = _mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)
        dp50 = _mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)
        sp50 = _mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)
        p95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
        qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
        rps = _mean_sd([r["requests_per_s"] for r in grp])
        ablation.append(
            {
                "condition": cid,
                "label": lbl,
                "is_baseline": is_base,
                "hit_mean": round(hit["mean"], 1),
                "deep_hit_mean": round(dhit["mean"], 1),
                "deep_p50_mean": round(dp50["mean"], 1),
                "shallow_p50_mean": round(sp50["mean"], 1),
                "p95_mean": round(p95["mean"], 1),
                "qmax_mean": round(qmax["mean"], 2),
                "rps_mean": round(rps["mean"], 2),
            }
        )

    return {"comparison": comp, "ablation": ablation}


def compact_raw_rows(
    s1: list[dict],
    s2: list[dict],
    s3: list[dict],
    s4a: list[dict],
    s4b: list[dict],
    s4c: list[dict],
) -> list[dict]:
    compact = []
    for r in s1:
        compact.append(
            {
                "stage": "1",
                "track": "A (2024)",
                "run_id": r["run_id"],
                "group": f"{r['workload']} (p={r['parallel']})",
                "condition": r["condition"],
                "pool": "119,411 KV",
                "metric_main": f"lat={r['latency_s']:.2f}s | {r['programs_per_s']:.2f} prog/s",
                "hit_pct": round(r["hit_rate"] * 100, 2) if r["hit_rate"] is not None else None,
                "errors": 0,
                "status": "adapted",
            }
        )
    for r in s2:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        compact.append(
            {
                "stage": "2",
                "track": "A (2024)",
                "run_id": r["run_id"],
                "group": f"{r['sweep']} / {r['experiment_name']}",
                "condition": r["condition"],
                "pool": f"{r['max_total_num_token']:,} KV",
                "metric_main": f"TTFT p50={t50:.1f}ms | p95={t95:.1f}ms | {r['requests_per_s']:.2f} req/s",
                "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
                "errors": r["error_count"],
                "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
            }
        )
    for r in s3:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        qmax = r["queue_wait_max_s"] or 0
        compact.append(
            {
                "stage": "3",
                "track": "A (2024)",
                "run_id": r["run_id"],
                "group": f"{r['sweep']} / {r['experiment_name']}",
                "condition": r["condition"] + (
                    "" if r["sweep"] != "age_ablation"
                    else (" (no_cap)" if r["age_cap_s"] is None else f" (cap={r['age_cap_s']}s)")
                ),
                "pool": f"{r['max_total_num_token']:,} KV",
                "metric_main": f"TTFT p50={t50:.1f}ms | p95={t95:.1f}ms | qmax={qmax:.2f}s | {r['requests_per_s']:.2f} req/s",
                "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
                "errors": r["error_count"],
                "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
            }
        )
    for idx, r in enumerate(s4a, start=1):
        st = r["startup"]
        pool = f"{st['max_mamba_cache_size']} Mamba / {st['max_total_num_tokens']//1000}K KV"
        if r["probe"] == "split_cliff":
            sib_hits = "/".join(f"{s['hit_rate']*100:.0f}%" for s in r["siblings"])
            compact.append(
                {
                    "stage": "4A",
                    "track": "B (2026)",
                    "run_id": f"s4a-probe-{idx}-split-{r['strategy']}",
                    "group": "split_cliff (L=4096, 3 siblings)",
                    "condition": r["strategy"],
                    "pool": pool,
                    "metric_main": f"sib hits={sib_hits} | max_run={st['max_running_requests']}",
                    "hit_pct": round(r["siblings"][-1]["hit_rate"] * 100.0, 1),
                    "errors": 0,
                    "status": "probe",
                }
            )
        else:
            compact.append(
                {
                    "stage": "4A",
                    "track": "B (2026)",
                    "run_id": f"s4a-probe-{idx}-curve-L{r['prefix_len']//1024}k",
                    "group": f"l1_l2_recompute_curve (L={r['prefix_len']//1024}K)",
                    "condition": "hicache_direct",
                    "pool": pool,
                    "metric_main": f"recomp={r['recompute_cold']['ttft_ms']:.0f}ms | L1={r['l1_hit']['ttft_ms']:.0f}ms ({r['l1_speedup']:.1f}×) | L2={r['l2_reload']['ttft_ms']:.0f}ms ({r['l2_speedup']:.1f}×)",
                    "hit_pct": round(r["l2_reload"]["hit_rate"] * 100.0, 1),
                    "errors": 0,
                    "status": "probe",
                }
            )
    for r in s4b:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        kv_u = int(round((r.get("full_token_usage_max") or 0) * 100))
        mb_u = int(round((r.get("mamba_usage_max") or 0) * 100))
        compact.append(
            {
                "stage": "4B",
                "track": "B (2026)",
                "run_id": r["run_id"],
                "group": f"{r['sweep']} / {r['experiment_name']}",
                "condition": r["condition"],
                "pool": f"{r['max_mamba_cache_size']} sl / {r['max_total_num_tokens']//1000}K KV",
                "metric_main": f"p50={t50:.0f}ms | p95={t95:.0f}ms | {r['requests_per_s']:.2f} req/s | u(M/K)={mb_u}%/{kv_u}%",
                "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
                "errors": r["error_count"],
                "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
            }
        )
    for r in s4c:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        extra = ""
        if r.get("deep_ttft_p50_s") is not None and r["scenario"] == "mixed_depth_1k_16k":
            extra = f" | deep={r['deep_ttft_p50_s']*1000:.0f}ms"
        compact.append(
            {
                "stage": "4C",
                "track": "B (2026)",
                "run_id": r["run_id"],
                "group": f"{r['sweep']} / {r['scenario']}",
                "condition": r["condition"],
                "pool": f"{r['max_mamba_cache_size']} sl / {r['max_total_num_tokens']//1000}K KV" + (" +Hi" if r.get("enable_hierarchical_cache") else ""),
                "metric_main": f"p50={t50:.0f}ms | p95={t95:.0f}ms{extra} | {r['requests_per_s']:.2f} req/s",
                "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
                "errors": r["error_count"],
                "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
            }
        )
    return compact


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CSCI5540 Final Report — Two-Era Prefix Caching: 2024 Pure-Transformer vs. 2026 Hybrid-Attention</title>
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-alt: #f1f5f9;
    --border: #e2e8f0;
    --ink: #0f172a;
    --muted: #475569;
    --accent: #1d4ed8;
    --accent-soft: #dbeafe;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --green: #15803d;
    --green-soft: #dcfce7;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --red: #b91c1c;
    --red-soft: #fee2e2;
    --slate: #64748b;
    --purple: #6d28d9;
    --purple-soft: #ede9fe;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.08), 0 4px 16px rgba(15, 23, 42, 0.04);
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans SC", "PingFang SC", sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.62;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.87em;
    background: var(--surface-alt);
    padding: 0.12em 0.36em;
    border-radius: 5px;
    border: 1px solid var(--border);
  }
  pre {
    background: #0f172a;
    color: #e2e8f0;
    padding: 16px 18px;
    border-radius: 10px;
    overflow-x: auto;
    font-size: 0.84rem;
    line-height: 1.5;
  }
  pre code { background: none; border: none; color: inherit; padding: 0; }

  .topnav {
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
  }
  .topnav-inner {
    max-width: 1260px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    min-height: 56px;
    flex-wrap: wrap;
  }
  .brand { font-weight: 700; font-size: 0.94rem; color: var(--ink); letter-spacing: -0.01em; }
  .brand span { color: var(--accent); }
  .navlinks { display: flex; gap: 4px; flex-wrap: wrap; }
  .navlinks a {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--muted);
    padding: 6px 9px;
    border-radius: 7px;
  }
  .navlinks a:hover { background: var(--surface-alt); color: var(--ink); text-decoration: none; }
  .navlinks a.track-b-link { color: var(--teal); }
  .navlinks a.track-b-link:hover { background: var(--teal-soft); }

  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #163a5f 48%, #0f766e 100%);
    color: #f8fafc;
    padding: 50px 24px 44px;
  }
  .hero-inner { max-width: 1260px; margin: 0 auto; }
  .eyebrow {
    display: inline-flex;
    gap: 8px;
    align-items: center;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    letter-spacing: 0.02em;
    margin-bottom: 14px;
  }
  .hero h1 {
    margin: 0 0 12px;
    font-size: clamp(1.65rem, 3.0vw, 2.45rem);
    line-height: 1.2;
    letter-spacing: -0.02em;
    max-width: 1020px;
  }
  .hero-sub {
    margin: 0 0 20px;
    font-size: 1.0rem;
    color: #dbeafe;
    max-width: 960px;
  }
  .team-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 18px;
    font-size: 0.84rem;
    color: #e2e8f0;
    margin-bottom: 24px;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
  }
  .kpi-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 12px;
    padding: 15px 17px;
  }
  .kpi-val { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; color: #fff; }
  .kpi-lbl { font-size: 0.8rem; color: #cbd5e1; margin-top: 3px; }

  main { max-width: 1260px; margin: 0 auto; padding: 28px 24px 80px; }
  section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 26px 28px;
    margin-bottom: 24px;
  }
  section.track-b { border-top: 4px solid var(--teal); }
  section.track-a { border-top: 4px solid var(--accent); }
  section h2 {
    margin: 0 0 6px;
    font-size: 1.38rem;
    letter-spacing: -0.015em;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .sec-tag {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 3px 9px;
    border-radius: 6px;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .sec-tag.teal { background: var(--teal-soft); color: var(--teal); }
  .sec-tag.purple { background: var(--purple-soft); color: var(--purple); }
  .sec-desc { color: var(--muted); margin: 0 0 18px; font-size: 0.94rem; }
  h3 { margin: 22px 0 10px; font-size: 1.06rem; color: var(--ink); }

  .callout {
    border-radius: 10px;
    padding: 14px 18px;
    margin: 14px 0;
    border-left: 4px solid var(--accent);
    background: var(--surface-alt);
    font-size: 0.91rem;
  }
  .callout.green { border-left-color: var(--green); background: #f0fdf4; }
  .callout.teal { border-left-color: var(--teal); background: #f0fdfa; }
  .callout.amber { border-left-color: var(--amber); background: #fffbeb; }
  .callout.red { border-left-color: var(--red); background: #fef2f2; }
  .callout strong { color: var(--ink); }

  .badge {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
  }
  .badge.green { background: var(--green-soft); color: var(--green); }
  .badge.teal { background: var(--teal-soft); color: var(--teal); }
  .badge.amber { background: var(--amber-soft); color: var(--amber); }
  .badge.red { background: var(--red-soft); color: var(--red); }
  .badge.blue { background: var(--accent-soft); color: var(--accent); }
  .badge.purple { background: var(--purple-soft); color: var(--purple); }
  .badge.gray { background: var(--surface-alt); color: var(--muted); }

  .tabs { display: flex; flex-wrap: wrap; gap: 7px; margin: 12px 0 16px; }
  .tab-btn {
    border: 1px solid var(--border);
    background: var(--surface-alt);
    color: var(--muted);
    padding: 7px 13px;
    border-radius: 8px;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { background: #e2e8f0; color: var(--ink); }
  .tab-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .track-b .tab-btn.active { background: var(--teal); border-color: var(--teal); color: #fff; }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px;
    margin: 14px 0;
  }
  .chart-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 17px;
    background: #fff;
  }
  .chart-title { font-weight: 700; font-size: 0.94rem; margin: 0 0 4px; }
  .chart-sub { font-size: 0.8rem; color: var(--muted); margin: 0 0 11px; }
  .chart-card svg { width: 100%; height: auto; display: block; }

  .table-wrap { overflow-x: auto; margin: 14px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th {
    background: var(--surface-alt);
    font-weight: 700;
    color: var(--muted);
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr:hover td { background: #f8fafc; }
  tr.highlight td { background: #f0fdf4; font-weight: 600; }
  tr.warn-row td { background: #fef2f2; }

  .filter-bar { display: flex; gap: 10px; flex-wrap: wrap; margin: 12px 0; align-items: center; }
  .filter-bar input, .filter-bar select {
    padding: 7px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.85rem;
    background: #fff;
    color: var(--ink);
  }
  .filter-bar input { min-width: 260px; flex: 1; }
  .scroll-table { max-height: 460px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }
  .scroll-table th { position: sticky; top: 0; z-index: 2; }

  .insight-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 14px;
    margin: 16px 0;
  }
  .insight-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 17px;
    background: var(--surface-alt);
  }
  .insight-card.teal { background: #f0fdfa; border-color: #99f6e4; }
  .insight-card h4 { margin: 0 0 6px; font-size: 0.94rem; }
  .insight-card p { margin: 0; font-size: 0.85rem; color: var(--muted); }

  /* 2D Phase Grid */
  .phase-grid {
    display: grid;
    grid-template-columns: 78px 1fr 1fr;
    gap: 8px;
    align-items: stretch;
    margin-top: 8px;
  }
  .phase-hdr { text-align: center; font-size: 0.78rem; font-weight: 700; color: var(--muted); padding: 4px; }
  .phase-row-lbl { display: flex; align-items: center; justify-content: flex-end; padding-right: 6px; font-weight: 700; font-size: 0.84rem; color: var(--ink); }
  .phase-cell {
    border-radius: 8px;
    padding: 10px 10px;
    text-align: center;
    border: 1.5px solid var(--border);
  }
  .phase-cell.win { background: #dcfce7; border-color: #15803d; color: #14532d; }
  .phase-cell.mid { background: #fef3c7; border-color: #b45309; color: #78350f; }
  .phase-cell.cliff { background: #fee2e2; border-color: #b91c1c; color: #7f1d1d; }
  .phase-cell.na { background: #f1f5f9; border-color: #cbd5e1; color: #64748b; display: flex; align-items: center; justify-content: center; font-size: 0.8rem; }
  .phase-big { font-size: 0.95rem; font-weight: 800; }
  .phase-sub { font-size: 0.77rem; margin-top: 2px; opacity: 0.9; }

  footer { text-align: center; color: var(--muted); font-size: 0.82rem; padding: 20px 24px 40px; }
  @media (max-width: 720px) {
    .grid-2 { grid-template-columns: 1fr; }
    section { padding: 20px 16px; }
  }
</style>
</head>
<body>

<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">CSCI5540 · <span>Two-Era Prefix Caching (2024 → 2026)</span></div>
    <div class="navlinks">
      <a href="#overview">Overview</a>
      <a href="#stage1">Track A: S1</a>
      <a href="#stage2">S2</a>
      <a href="#stage3">S3</a>
      <a href="#stage4b" class="track-b-link">Track B: 4A–4B (Qwen3.5)</a>
      <a href="#stage4c" class="track-b-link">4C Policies</a>
      <a href="#synthesis">RQ1–RQ4 Synthesis</a>
      <a href="#explorer">Raw Data (421)</a>
      <a href="#repro">Repro</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">CSCI5540 Machine Learning Systems · CUHK Fall 2026 · Final Project Report (Proposal v2.0)</div>
    <h1>From Pure-Transformer KV Reuse to Hybrid-Attention Hierarchical Prefix Caching in Agentic LLM Serving</h1>
    <p class="hero-sub">
      A two-era empirical systems study spanning <strong>421 real NVIDIA A100 80GB measurements</strong>:
      <strong>Track A (2024 Baseline)</strong> on pinned <code>SGLang v0.1.5</code> + FP16 <code>Llama-2-7B-Chat</code> (211 runs),
      and <strong>Track B (2026 Extension)</strong> on modern <code>SGLang 0.5.10.post1</code> + BF16 <code>Qwen/Qwen3.5-9B</code> (3:1 Gated DeltaNet + Full Attention, <code>MambaRadixCache</code> + <code>HiCache</code>, 210 runs).
    </p>
    <div class="team-bar">
      <span><strong>Group 7:</strong> Ge Ziang (1155250515)</span>
      <span>Xiong Xinzhuang (1155214758)</span>
      <span>Ye Sing Sen (1155193967)</span>
      <span>Yu Ching Hei (1155193237)</span>
      <span>Zhou Zebang (1155273140)</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-val">421 Real Runs</div>
        <div class="kpi-lbl">211 Track A (2024) + 210 Track B (2026) · 0 fabricated numbers · 0 Track B errors</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">16× Smaller KV</div>
        <div class="kpi-lbl">Qwen3.5-9B Full-KV is 32 KiB/tok vs Llama-2's 512 KiB/tok; 1 Mamba slot = 48.1 MiB (= 1,539 KV tok)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">89.2% → 0.0%</div>
        <div class="kpi-lbl">Stage 4B Mamba slot-bound LRU cliff with 79% of Full-KV pool idle; 1K noise spikes 16K agents 3.84×</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">45.2× · -27% p95</div>
        <div class="kpi-lbl">HiCache rescues g=24 unique sessions (0%→74.4% hit, 45.2× p50); HybridVal+Hi cuts p95 up to -40.8%</div>
      </div>
    </div>
  </div>
</header>

<main>

<!-- 01 OVERVIEW -->
<section id="overview">
  <h2><span class="sec-tag">01</span> Two-Era Research Overview &amp; Architectural Shift</h2>
  <p class="sec-desc">
    Why extend our 2024 SGLang v0.1.5 + Llama-2-7B reproduction into 2026? Between 2024 and 2026, production LLM serving underwent a dual paradigm shift: dense pure-Transformer architectures gave way to <strong>hybrid linear/full attention</strong> (such as <code>Qwen/Qwen3.5-9B</code>'s 3:1 Gated DeltaNet + Full Attention), while single-tier GPU radix trees evolved into <strong>dual-pool <code>MambaRadixCache</code> + tiered L2 Host DRAM <code>HiCache</code></strong>. Studying both eras on the same A100 hardware reveals which bottlenecks persist, which invert, and where new architectural cliffs emerge.
  </p>

  <div class="chart-card" style="margin-bottom:18px;">
    <div class="chart-title">Two-Era Six-Stage Pipeline &amp; Gate-Verified Progression (421 Real Runs)</div>
    <div class="chart-sub">Track A remains strictly frozen at commit <code>501f9444</code> (211 runs); Track B runs in an isolated repo-local modern stack (<code>sglang==0.5.10.post1</code>, 210 runs).</div>
    <svg viewBox="0 0 1120 218" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
      </defs>
      <!-- Track A Row -->
      <text x="12" y="18" font-size="11.5" font-weight="800" fill="#1d4ed8">TRACK A · 2024 PURE-TRANSFORMER BASELINE (SGLang v0.1.5 · FP16 Llama-2-7B-Chat · 211 Runs · Frozen)</text>
      <rect x="12" y="26" width="240" height="72" rx="9" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/>
      <text x="24" y="46" font-size="11.5" font-weight="700" fill="#1d4ed8">STAGE 1 · RQ1 REPRO (48)</text>
      <text x="24" y="64" font-size="11" fill="#0f172a">4 workloads · Hit 60.4%–98.1%</text>
      <text x="24" y="82" font-size="10.5" font-weight="700" fill="#15803d">✓ Done · Adapted (A100)</text>
      <line x1="252" y1="62" x2="290" y2="62" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

      <rect x="294" y="26" width="260" height="72" rx="9" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/>
      <text x="306" y="46" font-size="11.5" font-weight="700" fill="#1d4ed8">STAGE 2 · SINGLE-POOL CLIFF (100)</text>
      <text x="306" y="64" font-size="11" fill="#0f172a">7 sweeps · LRU cliff 91.0% → 0.7%</text>
      <text x="306" y="82" font-size="10.5" font-weight="700" fill="#15803d">✓ Gate Passed · KV Thrashing</text>
      <line x1="554" y1="62" x2="592" y2="62" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

      <rect x="596" y="26" width="290" height="72" rx="9" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/>
      <text x="608" y="46" font-size="11.5" font-weight="700" fill="#1d4ed8">STAGE 3 · PREFIX-AGE POLICY (63)</text>
      <text x="608" y="64" font-size="11" fill="#0f172a">84.6% hit · 13× p50 · 0 OOM (stock 8/12)</text>
      <text x="608" y="82" font-size="10.5" font-weight="700" fill="#b45309">Open Limit: g=24 unique = 8.8% hit</text>

      <!-- Track B Row -->
      <text x="12" y="124" font-size="11.5" font-weight="800" fill="#0f766e">TRACK B · 2026 HYBRID-ATTENTION EXTENSION (SGLang 0.5.10.post1 · BF16 Qwen/Qwen3.5-9B · 210 Runs · 0 Errors)</text>
      <rect x="12" y="132" width="240" height="76" rx="9" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/>
      <text x="24" y="152" font-size="11.5" font-weight="700" fill="#0f766e">STAGE 4A · PROBE (6)</text>
      <text x="24" y="170" font-size="11" fill="#0f172a">32 KiB/tok KV · 48.1 MiB Mamba</text>
      <text x="24" y="188" font-size="10.5" font-weight="700" fill="#15803d">✓ Split Cliff &amp; 39.8× HiCache Curve</text>
      <line x1="252" y1="170" x2="290" y2="170" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

      <rect x="294" y="132" width="292" height="76" rx="9" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/>
      <text x="306" y="152" font-size="11.5" font-weight="700" fill="#0f766e">STAGE 4B · RQ2 &amp; RQ3 DIAGNOSIS (102)</text>
      <text x="306" y="170" font-size="11" fill="#0f172a">Axis 1: Dual-Pool / 1K+16K / Split</text>
      <text x="306" y="188" font-size="10.5" font-weight="700" fill="#15803d">Axis 2: HiCache 45.2× g=24 + L2 Cliff</text>
      <line x1="586" y1="170" x2="624" y2="170" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

      <rect x="628" y="132" width="478" height="76" rx="9" fill="#f0fdf4" stroke="#15803d" stroke-width="2"/>
      <text x="640" y="152" font-size="11.5" font-weight="700" fill="#15803d">STAGE 4C · RQ4 7-BASELINE EVAL &amp; ABLATION (102)</text>
      <text x="640" y="170" font-size="11" fill="#0f172a">2024→2026 Inversion: Stock L1 0 OOM but 49s p95 tail starvation</text>
      <text x="640" y="188" font-size="10.5" font-weight="700" fill="#15803d">✓ HybridVal+HiCache wins p95 across all 3 stressed workloads (-11% to -41%)</text>
    </svg>
  </div>

  <h3>Two-Era Platform Comparison &amp; Honest Provenance Disclosure</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Dimension</th>
          <th>Track A — 2024 Baseline (211 Runs)</th>
          <th>Track B — 2026 Extension (210 Runs)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Model &amp; Architecture</strong></td>
          <td><code>Llama-2-7b-chat-hf</code> (FP16, 32 pure MHA layers, 4K context; local NousResearch mirror <code>351844e7</code>) <span class="badge amber">Adapted</span></td>
          <td><code>Qwen/Qwen3.5-9B</code> (BF16, 32 layers = <strong>24 Gated DeltaNet + 8 Full-Attn</strong>, 262K ctx; <code>c2022362</code>) <span class="badge teal">2026 Frontier</span></td>
        </tr>
        <tr>
          <td><strong>Serving Engine &amp; Cache</strong></td>
          <td>Pinned <code>sglang==0.1.5</code> (<code>501f9444</code>) · Single-pool GPU <code>RadixCache</code> (<code>torch 2.1.2+cu121</code>)</td>
          <td>Modern <code>sglang==0.5.10.post1</code> · Dual-pool <code>MambaRadixCache</code> + L2 <code>HiMambaRadixCache</code> (<code>direct</code> IO, <code>torch 2.9.1+cu128</code>)</td>
        </tr>
        <tr>
          <td><strong>Measured State Footprint</strong></td>
          <td><strong>512.0 KiB / token</strong> pure KV (O(N) GPU memory, 16K ctx ≈ 8 GB)</td>
          <td><strong>32.0 KiB / token</strong> Full-KV (<strong>16× smaller!</strong>) + <strong>48.1 MiB / Mamba slot</strong> (FP32 SSM + conv1d = 1,539 KV tok)</td>
        </tr>
        <tr>
          <td><strong>Hardware &amp; Isolation</strong></td>
          <td>1× NVIDIA A100 80GB PCIe (TP=1); A10G KV emulated via <code>mem=0.24/0.26</code>; fresh process per run</td>
          <td>1× NVIDIA A100 80GB PCIe Gen4 ×16 (GPU 1), 503 GB Host DRAM; exact <code>/flush_cache</code> reset between trials, 0 OOMs</td>
        </tr>
      </tbody>
    </table>
  </div>
</section>

<!-- 02 TRACK A: STAGE 1 -->
<section id="stage1" class="track-a">
  <h2><span class="sec-tag">Track A · 02</span> Stage 1: Adapted Reproduction of SGLang RadixAttention (RQ1)</h2>
  <p class="sec-desc">
    48 measured runs on pinned <code>SGLang v0.1.5</code> + FP16 <code>Llama-2-7B-Chat</code> (4 upstream workloads × <code>reuse_on_lpm</code> vs. <code>--model-mode no-cache</code> × <code>--parallel 64 / 1</code> × 3 independent repeats). All bars are honestly labeled <strong>adapted</strong>; paper cross-system ratios are displayed separately as <strong>adapted context</strong>.
  </p>

  <div class="tabs" id="s1-tabs">
    <button class="tab-btn active" data-par="64">Throughput Mode (--parallel 64 · Fig. 5 / 8c / 13 / Blog 1)</button>
    <button class="tab-btn" data-par="1">Latency Mode (--parallel 1 · Fig. 6)</button>
  </div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Measured Speedup (Reuse On vs. Off) &amp; Paper Whole-System Context</div>
      <div class="chart-sub">Orange bars = single-engine adapted on/off measurements; gray bars = published cross-system context.</div>
      <div id="s1-speedup-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Achieved RadixCache Hit Rate vs. Paper Fig. 13 Band (50%–99%)</div>
      <div class="chart-sub">Summed from pinned server log <code>#cached_token</code> and <code>#new_token</code> across each trial. All 24 <code>reuse_off</code> runs = 0.00%.</div>
      <div id="s1-hit-chart"></div>
    </div>
  </div>

  <div class="table-wrap">
    <table id="s1-table">
      <thead>
        <tr>
          <th>Workload</th>
          <th class="num">Par</th>
          <th class="num">On Latency (s)</th>
          <th class="num">Off Latency (s)</th>
          <th class="num">On / Off (prog/s)</th>
          <th class="num">Speedup</th>
          <th class="num">Hit Rate (On)</th>
          <th class="num">Accuracy (On / Off)</th>
          <th class="num">Prompt Tokens</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="callout green">
    <strong>Stage 1 Summary:</strong> Recovers the exact qualitative hierarchy of SGLang NeurIPS '24: prefill-heavy few-shot workloads yield strong gains (<strong>MMLU 4.59×</strong>, <strong>HellaSwag 21.94×</strong> at <code>p=64</code>), short multi-turn chat gains <strong>1.83×</strong>, while decode-bound long multi-turn chat stays near 1× (<strong>1.16×</strong>) despite a <strong>74.35%</strong> cache hit rate. All hit rates (<strong>60.4%–98.1%</strong>) land inside Fig. 13's 50%–99% band with accuracy agreement within <code>0.001–0.005</code>.
  </div>
</section>

<!-- 03 TRACK A: STAGE 2 -->
<section id="stage2" class="track-a">
  <h2><span class="sec-tag">Track A · 03</span> Stage 2: Pure-Transformer Agent Diagnosis (Single-Pool KV Cliff)</h2>
  <p class="sec-desc">
    100 real measured runs across 7 controlled sweeps using our verified multi-turn agent replay harness (<code>prefix_match_verified=True</code> on the Llama-2 tokenizer, <code>output_check_failures=0</code>).
  </p>

  <div class="tabs" id="s2-tabs">
    <button class="tab-btn active" data-sweep="cache_pressure_workset">Working-Set Cliff (n=3)</button>
    <button class="tab-btn" data-sweep="cache_pressure_capacity">KV Capacity Cliff (n=3)</button>
    <button class="tab-btn" data-sweep="tool_delay">Tool Delay (n=3)</button>
    <button class="tab-btn" data-sweep="trajectory_turns">Trajectory Turns</button>
    <button class="tab-btn" data-sweep="prefix_length">Prefix Length (Cold Burst)</button>
    <button class="tab-btn" data-sweep="concurrency">Concurrency &amp; OOM</button>
    <button class="tab-btn" data-sweep="arrival_rate">Fixed Arrival Rate</button>
  </div>

  <div class="callout" id="s2-sweep-note"></div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">TTFT p50 Comparison (ms, Lower is Better)</div>
      <div class="chart-sub">Measured from request eligibility (<code>t_eligible</code>), including client queue wait.</div>
      <div id="s2-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Achieved Cache Hit Rate vs. Infinite-Cache Theoretical Ceiling</div>
      <div class="chart-sub">Gap between dashed theoretical bound and achieved bar quantifies LRU eviction or cold-burst miss loss.</div>
      <div id="s2-hit-chart"></div>
    </div>
  </div>

  <div class="table-wrap">
    <table id="s2-table">
      <thead>
        <tr>
          <th>Configuration</th>
          <th class="num">n</th>
          <th class="num">KV Tokens</th>
          <th class="num">TTFT p50 On (ms)</th>
          <th class="num">TTFT p50 Off (ms)</th>
          <th class="num">Speedup</th>
          <th class="num">TTFT p95 On / Off</th>
          <th class="num">Hit On / Theo</th>
          <th class="num">RPS On / Off</th>
          <th class="num">Session p50</th>
          <th class="num">Err</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<!-- 04 TRACK A: STAGE 3 -->
<section id="stage3" class="track-a">
  <h2><span class="sec-tag">Track A · 04</span> Stage 3: Age-Capped Prefix-Aware Admission on SGLang v0.1.5</h2>
  <p class="sec-desc">
    63 real measured runs (4 scenarios × 4 baselines × 3 repeats = 48, plus a 5-point <code>age_cap_s</code> fairness ablation × 3 repeats = 15). Eliminates v0.1.5's radix-pinning OOMs while exposing Track A's open boundary on unique-prefix <code>g=24</code> sessions.
  </p>

  <div class="tabs" id="s3-tabs">
    <button class="tab-btn active" data-sc="a10g_g12_m026">A10G Budget (g=12, 16.1K KV)</button>
    <button class="tab-btn" data-sc="workset_g12_m024">Tight KV Thrashing (g=12, 12.8K KV)</button>
    <button class="tab-btn" data-sc="tool_delay_g8_m024">Staggered Arrival + Delay (g=8)</button>
    <button class="tab-btn" data-sc="workset_g24_m024">Boundary Case (g=24 Unique)</button>
  </div>

  <div class="callout" id="s3-sc-note"></div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Four-Way Comparison: TTFT p50 &amp; p95 (ms, Includes Proxy Wait)</div>
      <div class="chart-sub">Solid bar = TTFT p50; gray extension = TTFT p95. OOM-crashing runs highlighted in red.</div>
      <div id="s3-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Four-Way Comparison: Cache Hit Rate (%) &amp; Throughput (req/s)</div>
      <div class="chart-sub"><code>prefix_age</code> recovers shared-prefix locality with 0 OOMs (stock LPM OOM'd 8/12 runs).</div>
      <div id="s3-hit-chart"></div>
    </div>
  </div>

  <div class="table-wrap">
    <table id="s3-table">
      <thead>
        <tr>
          <th>Condition</th>
          <th class="num">KV Tokens</th>
          <th class="num">Hit Rate (%)</th>
          <th class="num">TTFT p50 (ms)</th>
          <th class="num">TTFT p95 (ms)</th>
          <th class="num">RPS</th>
          <th class="num">Session p50 (s)</th>
          <th class="num">Max Wait (s)</th>
          <th class="num">Age-Cap Fires</th>
          <th class="num">OOM Runs</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <h3>Stage 3 Age-Cap Fairness Ablation on <code>workset_g12_m024</code> (n=3)</h3>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Pareto Trade-Off: Cache Hit Rate vs. Max Queue Wait</div>
      <div class="chart-sub"><code>2s Cap</code> dominates FCFS on every metric; <code>8s Cap</code> keeps 97.6% of uncapped hit rate while cutting max wait 32%.</div>
      <div id="s3-pareto-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Age-Cap Sweep: TTFT p50 vs. TTFT p95 (ms)</div>
      <div class="chart-sub">Illustrates how bounding wait time trades median prefill reuse for tail fairness.</div>
      <div id="s3-age-ttft-chart"></div>
    </div>
  </div>
</section>

<!-- 05 TRACK B: STAGES 4A & 4B -->
<section id="stage4b" class="track-b">
  <h2><span class="sec-tag teal">Track B · 05</span> Stages 4A–4B: Hybrid-Attention Dual-Pool &amp; HiCache Diagnosis (RQ2 &amp; RQ3)</h2>
  <p class="sec-desc">
    <strong>108 real hardware runs</strong> on BF16 <code>Qwen/Qwen3.5-9B</code> + modern <code>SGLang 0.5.10.post1</code> (6 Stage 4A micro-probes + 102 Stage 4B sweeps, <strong>0 errors, 0 OOMs</strong>).
    Explores Axis 1 (dual-pool memory ratio, Mamba slot-bound LRU thrashing, 1K+16K depth-blind eviction, split-node cliff) and Axis 2 (L1 vs. L2 Host DRAM <code>HiCache</code> vs. $O(N)$ linear recompute phase diagram + 45.2× rescue of Track A's <code>g=24</code> boundary).
  </p>

  <div class="tabs" id="s4b-tabs">
    <button class="tab-btn active" data-tab="slot_thrashing">Axis 1: Slot-Bound Cliff (79% KV Free)</button>
    <button class="tab-btn" data-tab="mamba_ratio">Axis 1: Dual-Pool Ratio U-Curve</button>
    <button class="tab-btn" data-tab="mixed_depth">Axis 1: Mixed-Depth 1K+16K (3.84× Spike)</button>
    <button class="tab-btn" data-tab="split_cliff">Axis 1: Split Cliff (4K vs 16K Chunk)</button>
    <button class="tab-btn" data-tab="hicache_phase">Axis 2: HiCache 2D (L, c) Phase Map &amp; Probe</button>
    <button class="tab-btn" data-tab="tool_delay">Axis 2: g=24 Tool-Delay Rescue (45.2×!)</button>
  </div>

  <div class="callout teal" id="s4b-note"></div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title" id="s4b-c1-title">Chart 1</div>
      <div class="chart-sub" id="s4b-c1-sub"></div>
      <div id="s4b-chart1"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title" id="s4b-c2-title">Chart 2</div>
      <div class="chart-sub" id="s4b-c2-sub"></div>
      <div id="s4b-chart2"></div>
    </div>
  </div>

  <div class="table-wrap">
    <table id="s4b-table">
      <thead></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="callout amber">
    <strong>Source-Verified Mechanism (<code>mamba_radix_cache.py:738–808, 1086</code>):</strong>
    On <code>Qwen/Qwen3.5-9B</code>, 1 Mamba checkpoint slot costs <code>48.1 MiB</code> (<code>1,539</code> Full-Attention KV tokens).
    When the Mamba slot pool fills, <code>evict_mamba()</code> calls <code>_evict_leaf_node()</code>, freeing <strong>both</strong> the Mamba slot <em>and</em> all Full-Attention KV tokens of that branch—even when <strong>79% of the Full-KV pool sits completely idle</strong> (<code>kv_max=0.21</code>)!
    Simultaneously, because hybrid attention cuts per-token KV by <strong>16×</strong> (<code>32 KiB/tok</code>), transferring a 16K–64K prefix across PCIe Gen4 ×16 via L2 <code>HiMambaRadixCache</code> takes only <code>100–171 ms</code> (<strong>14×–39.8× faster than recompute</strong>), completely reversing Track A's <code>g=24</code> unique-session cliff until the working set crosses L2 Host-KV capacity at <code>L=32K–64K</code>.
  </div>
</section>

<!-- 06 TRACK B: STAGE 4C -->
<section id="stage4c" class="track-b">
  <h2><span class="sec-tag teal">Track B · 06</span> Stage 4C: Seven-Baseline Tiered Evaluation &amp; Ablation (RQ4)</h2>
  <p class="sec-desc">
    <strong>102 real measured runs</strong> (<code>n=3</code> seeded repeats per cell, 0 errors, 0 OOMs) comparing 7 policies across 4 scenarios—including our depth/FLOP-weighted age-capped admission policy (<code>hybrid_value_age</code>) both L1-only and paired with L2 <code>HiCache</code>, alongside engine-internal <code>stock_l1_direct</code> / <code>stock_hicache_direct</code> and an honest negative boundary (<code>boundary_short_unique</code>).
  </p>

  <div class="tabs" id="s4c-tabs">
    <button class="tab-btn active" data-sc="slot_thrash_g12">Slot Thrashing (g=12, 8K)</button>
    <button class="tab-btn" data-sc="mixed_depth_1k_16k">Mixed Depth (8×16K + 48×1K)</button>
    <button class="tab-btn" data-sc="hicache_unique_g24">Unique g=24 + Delay (16K)</button>
    <button class="tab-btn" data-sc="boundary_short_unique">Negative Boundary (Short 2K Unique)</button>
  </div>

  <div class="callout teal" id="s4c-note"></div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title" id="s4c-c1-title">Seven-Baseline TTFT p50 &amp; p95 (ms, Lower Better · Includes Proxy Wait)</div>
      <div class="chart-sub">Solid bar = p50 TTFT; light extension = p95 TTFT. Notice how <code>stock_l1_direct</code> suffers severe p95 starvation while <code>hybrid_value_age_hicache</code> achieves the lowest p95 across all 3 stressed workloads.</div>
      <div id="s4c-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title" id="s4c-c2-title">Cache Hit Rate (%) &amp; Throughput (req/s, Higher Better)</div>
      <div class="chart-sub">Dashed vertical line marks the infinite-cache theoretical hit ceiling.</div>
      <div id="s4c-hit-chart"></div>
    </div>
  </div>

  <div class="table-wrap">
    <table id="s4c-table">
      <thead></thead>
      <tbody></tbody>
    </table>
  </div>

  <h3>Stage 4C L1-Only Fairness &amp; Depth-Weighting Ablation on <code>mixed_depth_1k_16k</code> (Honest Negative Result)</h3>
  <p class="sec-desc" style="margin-bottom:12px;">
    Sweeping <code>age_cap_s</code> (<code>2s, 5s, 8s, 15s, no_cap</code>) and toggling <code>depth_weighting</code> on L1-only <code>MambaRadixCache</code> exposes a fundamental architectural limit of work-conserving front-end admission without L2 tiering.
  </p>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Deep-16K Hit Rate vs. Max Queue Wait (L1-Only Ablation)</div>
      <div class="chart-sub">Removing <code>age_cap_s</code> (<code>No Cap</code>) degrades deep hit (<code>37.6% → 18.6%</code>) AND explodes wait to <code>43.3s</code>—proving L2 <code>HiCache</code> (<code>74.4%</code> hit) or TTL pinning is structurally required.</div>
      <div id="s4c-pareto-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Ablation Table: Deep-16K vs. Shallow-1K Latency &amp; Hit Rate (n=3)</div>
      <div class="chart-sub">Real measurements from <code>results/raw/stage4c_evaluation.jsonl</code>.</div>
      <div class="table-wrap" style="margin:4px 0 0;">
        <table id="s4c-abl-table">
          <thead>
            <tr>
              <th>Config (L1-Only)</th>
              <th class="num">Deep Hit</th>
              <th class="num">Deep p50</th>
              <th class="num">Shal p50</th>
              <th class="num">p95</th>
              <th class="num">qmax</th>
              <th class="num">RPS</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>
</section>

<!-- 07 EXECUTIVE RQ1-RQ4 SYNTHESIS -->
<section id="synthesis">
  <h2><span class="sec-tag purple">07</span> Executive Synthesis: Direct Answers to RQ1–RQ4 &amp; Two-Era Inversions</h2>
  <p class="sec-desc">
    Combining 211 Track A runs (2024) and 210 Track B runs (2026) directly answers all four research questions in Proposal v2.0 and distills the exact paradigm shifts between the two LLM serving eras.
  </p>

  <div class="insight-grid">
    <div class="insight-card">
      <h4>RQ1 · 2024 Pure-Transformer Baseline (Track A, 211 Runs)</h4>
      <p>Pinned <code>SGLang v0.1.5</code> + <code>Llama-2-7B</code> faithfully reproduces RadixAttention's hierarchy (<code>60.4%–98.1%</code> hit; <code>4.59×</code> MMLU / <code>21.94×</code> HellaSwag vs <code>1.16×</code> decode-bound MT-Long), isolates single-pool KV LRU thrashing (<code>91.0% → 0.7%</code>) + radix-pinning OOMs (8/12 runs), and shows front-end <code>prefix_age</code> fixes shared-prefix thrashing (<code>84.6%</code> hit, <code>13×</code> p50, 0 OOM) but stalls on unique <code>g=24</code>.</p>
    </div>
    <div class="insight-card teal">
      <h4>RQ2 · 2026 Hybrid Dual-Pool Diagnosis (Stage 4A–4B Axis 1, 60 Runs)</h4>
      <p>On <code>Qwen/Qwen3.5-9B</code> (<code>32 KiB/tok</code> KV, <code>48.1 MiB</code> Mamba slot), bottlenecks shift from KV tokens to <strong>Mamba slot capacity</strong>: exhausting 36 slots crashes reuse <code>89.2% → 0.0%</code> while <strong>79% of KV is free</strong>; 1K bursts spike 16K deep-agent TTFT <strong>3.84×</strong> via depth-blind LRU; and sub-chunk splits (<code>4K &lt; 8K chunk</code>) hit a permanent <code>0%</code> cliff under <code>no_buffer</code> (rescued at <code>16K = 2× chunk</code> by chunked prefill).</p>
    </div>
    <div class="insight-card teal">
      <h4>RQ3 · L1 vs. L2 HiCache vs. Recompute Phase Map (Axis 2, 48 Runs)</h4>
      <p>Because 3:1 hybrid attention shrinks state transfer 16×, L2 <code>HiCache</code> reloads 16K–64K prefixes over PCIe Gen4 ×16 in <code>100–171ms</code> (<strong>14×–39.8× faster than recompute</strong>) and <strong>solves Track A's <code>g=24</code> unique tool-delay boundary</strong> (<code>0.0% → 74.4%</code> hit, <strong>13.1×–45.2× lower p50</strong>, 2.66×–3.26× RPS)—until hitting a <strong>second-tier L2 Host-KV cliff</strong> at <code>L=32K c=4</code> (<code>1.4%</code>) and <code>64K</code> (<code>0.0%</code>).</p>
    </div>
    <div class="insight-card teal">
      <h4>RQ4 · 2024→2026 Inversion &amp; Tier Coordination (Stage 4C, 102 Runs)</h4>
      <p>Modern <code>SGLang 0.5.10.post1</code> eliminates v0.1.5's OOMs, letting internal <code>lpm</code> beat L1-only front-end proxies on p50/RPS—<strong>at brutal tail starvation</strong> (<code>p95=49.1s</code> on <code>g=24</code>, <code>sh_p50=19.9s</code> on mixed depth). Pairing <code>hybrid_value_age</code> with <code>HiCache</code> delivers the <strong>lowest p95 across all 3 stressed workloads (-11% to -41%)</strong> + top RPS on <code>g=12</code>/<code>g=24</code>, while honestly yielding to <code>stock_hicache</code> on short 2K prompts.</p>
    </div>
  </div>

  <h3>Two-Era Paradigm Comparison Matrix (2024 vs. 2026 Measured Evidence)</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>System Property</th>
          <th>2024 Era (Track A · Llama-2-7B + SGLang v0.1.5)</th>
          <th>2026 Era (Track B · Qwen3.5-9B + SGLang 0.5.10.post1)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Primary Cache Bottleneck</strong></td>
          <td>Single-pool GPU KV-token exhaustion (<code>512 KiB/tok</code>)</td>
          <td><strong>Dual-pool Mamba state-slot exhaustion</strong> (<code>48.1 MiB/slot</code>, thrashing with 79% KV free!)</td>
        </tr>
        <tr>
          <td><strong>Unthrottled Stock <code>lpm</code></strong></td>
          <td>Crashes with <code>Decode out of memory</code> (<strong>8/12</strong> Stage 3 runs)</td>
          <td><strong>0 OOMs</strong>; beats L1-only proxies on p50/RPS, but induces <strong>49.1s p95 starvation</strong></td>
        </tr>
        <tr>
          <td><strong>Unique-Prefix <code>g=24</code> + Tool Delay</strong></td>
          <td>Unsolvable by L1 work-conserving proxy (<code>0.7% → 8.8%</code> hit)</td>
          <td><strong>100% solved by L2 HiCache</strong> (<code>0.0% → 74.4%</code> hit, up to <strong>45.2×</strong> p50 speedup)</td>
        </tr>
        <tr>
          <td><strong>Best Serving Architecture</strong></td>
          <td>Bounded age-capped <code>prefix_age</code> front-end proxy</td>
          <td><strong><code>HiCache</code> + age-capped front-end pacing</strong> for long/stressed workloads; direct <code>HiCache</code> for short 2K prompts</td>
        </tr>
      </tbody>
    </table>
  </div>
</section>

<!-- 08 RAW DATA EXPLORER -->
<section id="explorer">
  <h2><span class="sec-tag">08</span> Interactive Raw Measurement Explorer (All 421 Measured Runs)</h2>
  <p class="sec-desc">
    Every single measured record loaded directly from all six JSONL files: <code>stage1.jsonl</code> (48), <code>stage2.jsonl</code> (100), <code>stage3.jsonl</code> (63), <code>stage4_probe.jsonl</code> (6), <code>stage4b_diagnosis.jsonl</code> (102), and <code>stage4c_evaluation.jsonl</code> (102).
  </p>
  <div class="filter-bar">
    <select id="raw-stage">
      <option value="all">All Stages — Track A + Track B (421 rows)</option>
      <option value="1">Track A · Stage 1 — Reproduction (48 rows)</option>
      <option value="2">Track A · Stage 2 — Agent Diagnosis (100 rows)</option>
      <option value="3">Track A · Stage 3 — Admission Policy (63 rows)</option>
      <option value="4A">Track B · Stage 4A — Qwen3.5 Micro-Probe (6 rows)</option>
      <option value="4B">Track B · Stage 4B — Dual-Pool &amp; HiCache (102 rows)</option>
      <option value="4C">Track B · Stage 4C — 7-Baseline Eval &amp; Ablation (102 rows)</option>
    </select>
    <input id="raw-search" type="text" placeholder="Search run_id, sweep, scenario, condition (e.g. hicache, mixed_depth, ratio, mmlu, oom)..." />
    <span id="raw-count" style="font-size:0.84rem;color:var(--muted);font-weight:600;"></span>
  </div>
  <div class="scroll-table">
    <table id="raw-table">
      <thead>
        <tr>
          <th>Stage</th>
          <th>Run ID</th>
          <th>Workload / Scenario</th>
          <th>Condition</th>
          <th>Cache Pool</th>
          <th>Key Measured Metrics</th>
          <th class="num">Hit %</th>
          <th class="num">Err</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<!-- 09 REPRODUCIBILITY -->
<section id="repro">
  <h2><span class="sec-tag">09</span> Reproducibility &amp; Isolated Artifact Guide</h2>
  <p class="sec-desc">
    Both Track A (2024) and Track B (2026) maintain completely separate repo-local Conda/venv environments, caches, and model directories (zero writes under <code>~/</code>).
  </p>
<pre><code># ==================== TRACK A (2024 · SGLang v0.1.5 + Llama-2-7B-Chat) ====================
source scripts/gpu/env.sh
export HOME="$PROJECT_ROOT/.cache/home"
export CUDA_VISIBLE_DEVICES=1
MODEL_A="$PROJECT_ROOT/models/Llama-2-7b-chat-hf/351844e75ed0bcbbe3f10671b3c808d2b83894ee"

python3 -m unittest tests/test_stage1.py tests/test_stage2.py tests/test_stage3.py -v
bash scripts/gpu/run_stage1.sh --model-path "$MODEL_A"
bash scripts/gpu/run_stage2.sh --model-path "$MODEL_A" --suite full --repeats 1 --skip-existing
bash scripts/gpu/run_stage3.sh --model-path "$MODEL_A" --suite full --repeats 3 --skip-existing
python3 scripts/analysis/plot_stage1.py &amp;&amp; python3 scripts/analysis/plot_stage2.py &amp;&amp; python3 scripts/analysis/plot_stage3.py

# ==================== TRACK B (2026 · SGLang 0.5.10.post1 + Qwen/Qwen3.5-9B) ====================
source scripts/gpu/env_modern.sh
python3 -m unittest tests/test_stage4.py -v
bash scripts/gpu/run_stage4.sh probe
bash scripts/gpu/run_stage4.sh stage4b --skip-existing
bash scripts/gpu/run_stage4.sh stage4c --repeats 3 --skip-existing
python3 scripts/analysis/plot_stage4.py
python3 scripts/analysis/build_final_html_report.py</code></pre>
</section>

</main>

<footer>
  CSCI5540 Machine Learning Systems (CUHK Fall 2026) · Group 7 · Generated directly from 421 real measured JSONL records (<code>stage1</code>, <code>stage2</code>, <code>stage3</code>, <code>stage4_probe</code>, <code>stage4b_diagnosis</code>, <code>stage4c_evaluation</code>) · Zero fabricated numbers.
</footer>

<script>
const DATA = __REPORT_DATA_JSON__;

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function fmtNum(v, d = 1, suffix = "") {
  return v == null ? "n/a" : Number(v).toFixed(d) + suffix;
}

function renderHBarSVG(items, opts = {}) {
  const width = opts.width || 560;
  const labelW = opts.labelW || 168;
  const rightPad = opts.rightPad || 138;
  const barH = opts.barH || 18;
  const rowGap = opts.rowGap || 30;
  const maxVal = opts.maxVal || Math.max(...items.map(d => Math.max(d.value || 0, d.marker || 0, d.refLine || 0)), 1);
  const axisW = width - labelW - rightPad;
  let y = 14;
  let body = "";
  if (opts.band) {
    const x1 = labelW + axisW * (opts.band[0] / maxVal);
    const x2 = labelW + axisW * (opts.band[1] / maxVal);
    const totalH = items.length * rowGap + 12;
    body += `<rect x="${x1.toFixed(1)}" y="6" width="${(x2 - x1).toFixed(1)}" height="${totalH}" fill="#dcfce7" opacity="0.55"/>`;
    body += `<text x="${((x1+x2)/2).toFixed(1)}" y="18" text-anchor="middle" font-size="10" font-weight="600" fill="#15803d">${esc(opts.bandLabel || "")}</text>`;
    y += 14;
  }
  for (const it of items) {
    if (it.divider) {
      y += 6;
      body += `<line x1="8" y1="${y}" x2="${width-8}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="4 3"/>`;
      body += `<text x="10" y="${y+14}" font-size="10.5" font-weight="700" fill="#64748b">${esc(it.divider)}</text>`;
      y += 22;
      continue;
    }
    const val = Math.max(0, it.value || 0);
    const len = axisW * (Math.min(maxVal, val) / maxVal);
    body += `<text x="6" y="${y + barH - 4}" font-size="11.2" fill="#1e293b" font-weight="${it.bold ? 700 : 500}">${esc(it.label)}</text>`;
    body += `<rect x="${labelW}" y="${y}" width="${axisW}" height="${barH}" rx="4" fill="#f1f5f9"/>`;
    if (it.marker != null) {
      const mlen = axisW * (Math.min(maxVal, it.marker) / maxVal);
      body += `<rect x="${labelW}" y="${y + 4}" width="${mlen.toFixed(1)}" height="${barH - 8}" rx="3" fill="${it.markerColor || '#cbd5e1'}" opacity="0.72"/>`;
    }
    body += `<rect x="${labelW}" y="${y}" width="${Math.max(val > 0 ? 2 : 0, len).toFixed(1)}" height="${barH}" rx="4" fill="${it.color || '#1d4ed8'}"/>`;
    if (it.refLine != null) {
      const rx = labelW + axisW * (Math.min(maxVal, it.refLine) / maxVal);
      body += `<line x1="${rx.toFixed(1)}" y1="${y - 2}" x2="${rx.toFixed(1)}" y2="${y + barH + 2}" stroke="#0f172a" stroke-width="2" stroke-dasharray="3 2"/>`;
    }
    const textX = labelW + Math.max(len, it.marker ? axisW * (Math.min(maxVal, it.marker) / maxVal) : 0) + 7;
    body += `<text x="${Math.min(textX, labelW + axisW + 8).toFixed(1)}" y="${y + barH - 4}" font-size="10.8" font-weight="600" fill="#334155">${esc(it.anno || "")}</text>`;
    y += rowGap;
  }
  return `<svg viewBox="0 0 ${width} ${y + 10}" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
}

// ---------------- TRACK A: STAGE 1 ----------------
function renderStage1(par) {
  const subset = DATA.stage1.filter(d => d.parallel === par);
  const paperCtx = par === 64
    ? [{ label: "Paper Fig. 5 (vs vLLM/etc.)", value: 6.4, color: "#94a3b8", anno: "up to 6.4× (adapted ctx)" },
       { label: "Blog Fig. 1 (vs TGI/etc.)", value: 5.0, color: "#94a3b8", anno: "up to 5.0× (adapted ctx)" }]
    : [{ label: "Paper Fig. 6 (vs vLLM/etc.)", value: 3.7, color: "#94a3b8", anno: "up to 3.7× (adapted ctx)" }];

  const spItems = subset.map(d => ({
    label: `${d.short_label} (p=${d.parallel})`,
    value: d.speedup,
    color: "#d97706",
    bold: true,
    anno: `${d.speedup.toFixed(2)}× adapted`,
  }));
  spItems.push({ divider: "Published Cross-System Context (Separate Axis)" });
  spItems.push(...paperCtx);
  document.getElementById("s1-speedup-chart").innerHTML = renderHBarSVG(spItems, { labelW: 165, rightPad: 155 });

  const hitItems = subset.map(d => ({
    label: `${d.short_label} (p=${d.parallel})`,
    value: d.on_hit_pct,
    color: "#15803d",
    bold: true,
    anno: `${d.on_hit_pct.toFixed(1)}% (off: 0.0%)`,
  }));
  document.getElementById("s1-hit-chart").innerHTML = renderHBarSVG(hitItems, {
    maxVal: 100, labelW: 145, rightPad: 145,
    band: [50, 99], bandLabel: "Paper Fig. 13 Range (50%–99%)",
  });
}

function populateStage1Table() {
  document.querySelector("#s1-table tbody").innerHTML = DATA.stage1.map(d => `
    <tr>
      <td><strong>${esc(d.label)}</strong> <span class="badge amber">adapted</span></td>
      <td class="num">${d.parallel}</td>
      <td class="num">${d.on_lat_mean.toFixed(2)} ± ${d.on_lat_sd.toFixed(2)}</td>
      <td class="num">${d.off_lat_mean.toFixed(2)} ± ${d.off_lat_sd.toFixed(2)}</td>
      <td class="num">${d.on_pps_mean.toFixed(2)} / ${d.off_pps_mean.toFixed(2)}</td>
      <td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td>
      <td class="num"><span class="badge green">${d.on_hit_pct.toFixed(2)}%</span></td>
      <td class="num">${d.on_acc != null ? `${d.on_acc.toFixed(3)} / ${d.off_acc.toFixed(3)}` : "n/a"}</td>
      <td class="num">${d.on_total_tokens.toLocaleString()}</td>
    </tr>
  `).join("");
}

document.querySelectorAll("#s1-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s1-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderStage1(Number(btn.dataset.par));
  });
});

// ---------------- TRACK A: STAGE 2 ----------------
const S2_NOTES = {
  cache_pressure_workset: "<strong>Working-Set Cliff (n=3, 12,846 KV tokens):</strong> Scaling distinct prefixes <code>g=1 → 24</code> collapses achieved hit rate from <strong>91.0% → 0.7%</strong>, erasing RadixAttention's TTFT speedup (<strong>2.02× → 0.99×</strong>).",
  cache_pressure_capacity: "<strong>KV Capacity Cliff (n=3, g=12):</strong> Expanding KV capacity from <code>12.8K</code> → <code>16.1K</code> (A10G) → <code>30.6K</code> restores hit rate from <strong>18.9% → 35.0% → 84.6%</strong> and TTFT speedup from <strong>1.16× → 2.30×</strong>.",
  tool_delay: "<strong>Intervening Tool Delay (n=3, g=8, r=4/s, 12.8K KV):</strong> LRU eviction caps hit rate at <strong>36.7%–46.5%</strong> across <code>0.0s–5.0s</code> pauses (vs. 87.6% theoretical).",
  trajectory_turns: "<strong>Trajectory Growth (1 → 4 → 8 turns, 46.8K KV):</strong> Multi-turn growth turns a cold single-turn stampede (<strong>0.0%</strong> hit) into <strong>72.9%–85.6%</strong> reuse and <strong>6.83×–7.00×</strong> lower TTFT.",
  prefix_length: "<strong>Cold-Burst Stampede (turns=1, s=16, c=16):</strong> SGLang v0.1.5 inserts prefixes only at request finish, yielding <strong>0.0%–12.3%</strong> reuse despite 88.6%–92.0% overlap.",
  concurrency: "<strong>Concurrency &amp; Radix-Pinning OOM (A10G-like 16.1K KV):</strong> At <code>c=32</code>, pinned radix leaves reach <code>token usage=1.00</code>, crashing v0.1.5 with <code>Decode out of memory</code> (<strong>32 failed requests</strong>).",
  arrival_rate: "<strong>Fixed Arrival Rate (r=2, 4, 8 sess/s, d=1.5s, 12.8K KV):</strong> Continuous staggered arrivals plateau at <strong>50.8%–54.4%</strong> hit rate (<strong>1.26×–2.10×</strong> TTFT speedup).",
};

function renderStage2(sweep) {
  const items = DATA.stage2[sweep] || [];
  document.getElementById("s2-sweep-note").innerHTML = S2_NOTES[sweep] || "";
  const ttftItems = [];
  for (const d of items) {
    ttftItems.push({ label: `${d.short} · off`, value: d.off_t50_mean, color: "#94a3b8", anno: `${d.off_t50_mean.toFixed(0)} ms` });
    ttftItems.push({
      label: `${d.short} · on`, value: d.on_t50_mean,
      color: d.on_errors > 0 ? "#dc2626" : "#d97706", bold: true,
      anno: `${d.on_t50_mean.toFixed(0)} ms (${d.speedup ? d.speedup.toFixed(2)+'×' : 'n/a'}${d.on_errors ? ', OOM!' : ''})`,
    });
  }
  document.getElementById("s2-ttft-chart").innerHTML = renderHBarSVG(ttftItems, { width: 585, labelW: 165, rightPad: 170, barH: 15, rowGap: 24 });

  const hitItems = items.map(d => ({
    label: d.short, value: d.on_hit_mean, refLine: d.theo_hit_pct,
    color: d.on_hit_mean < 45 ? "#dc2626" : "#15803d", bold: true,
    anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct.toFixed(1)}%)`,
  }));
  document.getElementById("s2-hit-chart").innerHTML = renderHBarSVG(hitItems, { maxVal: 100, labelW: 145, rightPad: 155, barH: 20, rowGap: 34 });

  document.querySelector("#s2-table tbody").innerHTML = items.map(d => `
    <tr>
      <td><strong>${esc(d.short)}</strong><br><span style="font-size:0.74rem;color:#64748b">${esc(d.experiment_name)}</span></td>
      <td class="num">${d.n}</td>
      <td class="num">${d.kv_tokens.toLocaleString()}</td>
      <td class="num">${d.n > 1 ? `${d.on_t50_mean.toFixed(1)} ± ${d.on_t50_sd.toFixed(1)}` : d.on_t50_mean.toFixed(1)}</td>
      <td class="num">${d.n > 1 ? `${d.off_t50_mean.toFixed(1)} ± ${d.off_t50_sd.toFixed(1)}` : d.off_t50_mean.toFixed(1)}</td>
      <td class="num"><strong>${d.speedup ? d.speedup.toFixed(2) + "×" : "n/a"}</strong></td>
      <td class="num">${d.on_t95_mean.toFixed(0)} / ${d.off_t95_mean.toFixed(0)}</td>
      <td class="num"><span class="badge ${d.on_hit_mean < 45 ? 'red' : 'green'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct.toFixed(1)}%</td>
      <td class="num">${d.on_rps.toFixed(2)} / ${d.off_rps.toFixed(2)}</td>
      <td class="num">${d.on_s50 != null ? `${d.on_s50.toFixed(2)} / ${d.off_s50.toFixed(2)}s` : "n/a"}</td>
      <td class="num">${d.on_errors > 0 ? `<span class="badge red">${d.on_errors} OOM</span>` : '<span class="badge green">0</span>'}</td>
    </tr>
  `).join("");
}

document.querySelectorAll("#s2-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s2-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderStage2(btn.dataset.sweep);
  });
});

// ---------------- TRACK A: STAGE 3 ----------------
const S3_NOTES = {
  a10g_g12_m026: "<strong>A10G Budget (16.1K KV, g=12):</strong> Stock <code>lpm</code> OOM'd in <strong>3/3 runs</strong>. <code>prefix_age</code> recovers <strong>84.6%</strong> hit (100% ceiling), cuts TTFT p50 <strong>13.0×</strong> vs FCFS (<code>4604 → 354 ms</code>), +37.8% RPS, <strong>0 OOM</strong>.",
  workset_g12_m024: "<strong>Tight KV Thrashing (12.8K KV, g=12):</strong> Stock <code>lpm</code> OOM'd 2/3 runs. <code>prefix_age</code> lifts hit <strong>16.5% → 81.3%</strong>, cuts p50 TTFT <strong>11.2×</strong>, +30.7% RPS, 0 OOM.",
  tool_delay_g8_m024: "<strong>Staggered + Tool Delay (12.8K KV, g=8):</strong> Stock <code>lpm</code> OOM'd 1/3 runs. Under matched <code>c=5</code>, <code>prefix_age</code> beats FCFS by +37.4 pp hit and <strong>6.8×</strong> lower p50 TTFT with 0 OOM.",
  workset_g24_m024: "<strong>Track A Open Boundary (g=24 Unique Prefixes):</strong> Zero cross-session sharing leaves work-conserving L1 admission at <strong>8.8% hit</strong> (flat RPS, worse p95)—directly motivating Track B's L2 <code>HiCache</code> study!",
};

const COND_META_S3 = {
  reuse_off: { label: "Reuse Off (FCFS)", color: "#94a3b8" },
  reuse_on_stock_lpm: { label: "Stock LPM (Direct)", color: "#3b82f6" },
  reuse_on_fcfs_proxy: { label: "FCFS Proxy (Matched)", color: "#d97706" },
  reuse_on_prefix_age: { label: "Prefix-Age (Proposed)", color: "#15803d" },
};

function renderStage3(sc) {
  const rows = DATA.stage3.comparison[sc] || [];
  const noteEl = document.getElementById("s3-sc-note");
  noteEl.innerHTML = S3_NOTES[sc] || "";
  noteEl.className = sc === "workset_g24_m024" ? "callout red" : "callout green";

  document.getElementById("s3-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_META_S3[d.condition].label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1",
    color: d.oom_runs > 0 ? "#dc2626" : COND_META_S3[d.condition].color,
    bold: d.condition === "reuse_on_prefix_age",
    anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms${d.oom_runs ? ` (${d.oom_runs}/3 OOM)` : ''}`,
  })), { width: 605, labelW: 155, rightPad: 225, barH: 20, rowGap: 36 });

  document.getElementById("s3-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_META_S3[d.condition].label, value: d.hit_mean, refLine: d.theo_hit_pct,
    color: d.oom_runs > 0 ? "#dc2626" : COND_META_S3[d.condition].color,
    bold: d.condition === "reuse_on_prefix_age",
    anno: `${d.hit_mean.toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s`,
  })), { maxVal: 100, labelW: 155, rightPad: 150, barH: 20, rowGap: 36 });

  document.querySelector("#s3-table tbody").innerHTML = rows.map(d => `
    <tr class="${d.condition === 'reuse_on_prefix_age' && sc !== 'workset_g24_m024' ? 'highlight' : ''}">
      <td><strong>${esc(COND_META_S3[d.condition].label)}</strong><br><code>${esc(d.condition)}</code></td>
      <td class="num">${d.kv_tokens.toLocaleString()}</td>
      <td class="num"><span class="badge ${d.hit_mean > 70 ? 'green' : d.hit_mean < 20 ? 'red' : 'amber'}">${d.hit_mean.toFixed(1)} ± ${d.hit_sd.toFixed(1)}%</span></td>
      <td class="num"><strong>${d.t50_mean.toFixed(1)}</strong></td>
      <td class="num">${d.t95_mean.toFixed(1)}</td>
      <td class="num">${d.rps_mean.toFixed(2)}</td>
      <td class="num">${fmtNum(d.s50_mean, 2)}</td>
      <td class="num">${d.qmax_mean.toFixed(2)}</td>
      <td class="num">${d.age_adm_mean.toFixed(1)}</td>
      <td class="num">${d.oom_runs > 0 ? `<span class="badge red">${d.oom_runs}/3 (${d.total_errors})</span>` : '<span class="badge green">0/3</span>'}</td>
    </tr>
  `).join("");
}

function renderStage3Ablation() {
  const abl = DATA.stage3.ablation;
  const W = 540, H = 250, padL = 54, padR = 24, padT = 20, padB = 40;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxX = 17.5, maxY = 100;
  const sx = x => padL + (x / maxX) * plotW;
  const sy = y => padT + plotH - (y / maxY) * plotH;
  let svg = "";
  for (let y = 0; y <= 100; y += 20) {
    svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  }
  for (let x = 0; x <= 16; x += 4) {
    svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/>`;
    svg += `<text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  }
  svg += `<text x="${padL + plotW/2}" y="${H-6}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Max Queue Wait (s — lower is fairer)</text>`;
  svg += `<text x="15" y="${padT + plotH/2}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 15 ${padT + plotH/2})">Cache Hit Rate (%)</text>`;

  const pts = abl.filter(d => !d.is_baseline);
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.5" points="${pts.map(d => `${sx(d.qmax_mean).toFixed(1)},${sy(d.hit_mean).toFixed(1)}`).join(" ")}"/>`;
  for (const d of abl) {
    const cx = sx(d.qmax_mean), cy = sy(d.hit_mean);
    const fill = d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d");
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${d.label === '8s Cap' ? 6.5 : 5}" fill="${fill}" stroke="#fff" stroke-width="2"/>`;
    const isRight = d.label === "15s Cap" || d.label === "No Cap";
    const dx = isRight ? -8 : 8, anchor = isRight ? "end" : "start";
    const dy = d.label === "15s Cap" ? 15 : -8;
    svg += `<text x="${(cx+dx).toFixed(1)}" y="${(cy+dy).toFixed(1)}" text-anchor="${anchor}" font-size="10" font-weight="700" fill="${fill}">${esc(d.label)} (${d.hit_mean.toFixed(1)}%)</text>`;
  }
  document.getElementById("s3-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;

  document.getElementById("s3-age-ttft-chart").innerHTML = renderHBarSVG(abl.map(d => ({
    label: d.label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1",
    color: d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"),
    bold: d.label === "8s Cap" || d.label === "2s Cap",
    anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms`,
  })), { labelW: 95, rightPad: 175, barH: 18, rowGap: 32 });
}

document.querySelectorAll("#s3-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s3-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderStage3(btn.dataset.sc);
  });
});

// ---------------- TRACK B: STAGES 4A & 4B ----------------
function renderStage4B(tab) {
  const s4a = DATA.stage4a;
  const s4b = DATA.stage4b;
  const noteEl = document.getElementById("s4b-note");
  const c1t = document.getElementById("s4b-c1-title");
  const c1s = document.getElementById("s4b-c1-sub");
  const c2t = document.getElementById("s4b-c2-title");
  const c2s = document.getElementById("s4b-c2-sub");
  const c1 = document.getElementById("s4b-chart1");
  const c2 = document.getElementById("s4b-chart2");
  const thead = document.querySelector("#s4b-table thead");
  const tbody = document.querySelector("#s4b-table tbody");

  if (tab === "slot_thrashing") {
    const rows = s4b.slot_thrashing;
    noteEl.innerHTML = "<strong>Named Bottleneck #1 — Mamba Slot-Bound Thrashing (36 Slots, 262K KV = 8 GB, n=3):</strong> Even with <strong>79% of the Full-Attention KV pool completely empty (<code>kv_max=21%</code>)</strong>, scaling distinct prefix groups <code>g=4 → 32</code> collapses hit rate from <strong>89.2% → 0.0%</strong> and p50 speedup from <strong>5.01× → 0.97×</strong>.";
    c1t.textContent = "Achieved Cache Hit Rate vs. Infinite-Cache Ceiling (79% KV Idle!)";
    c1s.textContent = "Dashed line = theoretical infinite-cache bound; bars = achieved L1 MambaRadixCache hit rate.";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({
      label: `${d.label} (KV ${d.kv_max_pct}%)`, value: d.on_hit_mean, refLine: d.theo_hit_pct,
      color: d.on_hit_mean > 50 ? "#15803d" : (d.on_hit_mean > 15 ? "#d97706" : "#dc2626"), bold: true,
      anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct}%)`,
    })), { maxVal: 100, labelW: 135, rightPad: 155, barH: 22, rowGap: 36 });

    c2t.textContent = "p50 TTFT: Reuse Off vs. L1 MambaRadixCache (ms, Lower Better)";
    c2s.textContent = "At g=32, L1 MambaRadixCache (22.2s) is slightly slower than reuse_off (21.6s) due to eviction overhead.";
    const tItems = [];
    for (const d of rows) {
      tItems.push({ label: `${d.label} · off`, value: d.off_p50_ms, color: "#94a3b8", anno: `${d.off_p50_ms.toFixed(0)} ms` });
      tItems.push({ label: `${d.label} · L1`, value: d.on_p50_ms, color: d.speedup > 2 ? "#0f766e" : "#dc2626", bold: true, anno: `${d.on_p50_ms.toFixed(0)} ms (${d.speedup.toFixed(2)}×)` });
    }
    c2.innerHTML = renderHBarSVG(tItems, { width: 585, labelW: 115, rightPad: 165, barH: 15, rowGap: 24 });

    thead.innerHTML = `<tr><th>Prefix Groups</th><th class="num">n</th><th class="num">Hit % (Theo)</th><th class="num">L1 p50 (ms)</th><th class="num">Off p50 (ms)</th><th class="num">Speedup</th><th class="num">RPS (L1 / Off)</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `
      <tr class="${d.on_hit_mean === 0 ? 'warn-row' : ''}">
        <td><strong>${esc(d.label)}</strong> (<code>${esc(d.experiment_name)}</code>)</td>
        <td class="num">${d.n}</td>
        <td class="num"><span class="badge ${d.on_hit_mean > 50 ? 'green' : 'red'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td>
        <td class="num"><strong>${d.on_p50_ms.toFixed(0)}</strong></td>
        <td class="num">${d.off_p50_ms.toFixed(0)}</td>
        <td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td>
        <td class="num">${d.on_rps.toFixed(2)} / ${d.off_rps.toFixed(2)}</td>
        <td class="num">${d.mamba_max_pct.toFixed(0)}% / <strong>${d.kv_max_pct.toFixed(0)}%</strong></td>
      </tr>`).join("");

  } else if (tab === "mamba_ratio") {
    const rows = s4b.mamba_ratio;
    noteEl.innerHTML = "<strong>Dual-Pool Static Partitioning U-Curve (<code>mem=0.28</code>, L=8K, g=12, n=2):</strong> Below <code>ratio=0.40</code>, 58%–93% of KV sits idle while Mamba starvation crushes reuse to <code>0.0%–2.4%</code>. Peak balance occurs at <strong><code>ratio=0.70</code></strong> (<code>15.2%</code> hit, balanced <code>65% / 65%</code> usage); overshooting to <code>0.90</code> starves KV and drops back to <code>13.0%</code>.";
    c1t.textContent = "Achieved Hit Rate Across --mamba-full-memory-ratio (Peak at 0.70)";
    c1s.textContent = "Fixed total GPU static memory (mem=0.28), shifting split between Mamba slots and Full-Attn KV.";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({
      label: d.label, value: d.hit_mean,
      color: d.ratio === 0.7 ? "#15803d" : (d.hit_mean === 0 ? "#dc2626" : "#0f766e"), bold: d.ratio === 0.7,
      anno: `${d.hit_mean.toFixed(1)}% · p50 ${(d.p50_ms/1000).toFixed(1)}s`,
    })), { maxVal: 25, labelW: 135, rightPad: 155, barH: 20, rowGap: 34 });

    c2t.textContent = "Dual-Pool Imbalance: Peak Mamba Slot Usage vs. Full-Attn KV Usage (%)";
    c2s.textContent = "Solid = Peak Full-Attn KV usage; light extension = Peak Mamba slot usage.";
    c2.innerHTML = renderHBarSVG(rows.map(d => ({
      label: d.label, value: d.kv_max_pct, marker: d.mamba_max_pct, markerColor: "#fca5a5",
      color: d.ratio === 0.7 ? "#15803d" : "#2563eb", bold: d.ratio === 0.7,
      anno: `KV ${d.kv_max_pct.toFixed(0)}% · Mamba ${d.mamba_max_pct.toFixed(0)}%`,
    })), { maxVal: 100, labelW: 135, rightPad: 155, barH: 20, rowGap: 34 });

    thead.innerHTML = `<tr><th>Ratio</th><th class="num">Mamba Slots</th><th class="num">KV Pool Tokens</th><th class="num">max_run</th><th class="num">Hit % (Theo 85.5%)</th><th class="num">p50 TTFT (ms)</th><th class="num">RPS</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `
      <tr class="${d.ratio === 0.7 ? 'highlight' : ''}">
        <td><strong>${d.ratio.toFixed(2)}</strong> ${d.ratio === 0.7 ? '<span class="badge green">Balanced Peak</span>' : ''}</td>
        <td class="num">${d.mamba_slots}</td>
        <td class="num">${d.kv_tokens.toLocaleString()}</td>
        <td class="num">${d.max_running}</td>
        <td class="num"><strong>${d.hit_mean.toFixed(1)}%</strong></td>
        <td class="num">${d.p50_ms.toFixed(0)}</td>
        <td class="num">${d.rps.toFixed(2)}</td>
        <td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td>
      </tr>`).join("");

  } else if (tab === "mixed_depth") {
    const rows = s4b.mixed_depth;
    noteEl.innerHTML = "<strong>Named Bottleneck #2 — Depth-Blind LRU Eviction (8 Deep 16K Agents + K Shallow 1K Noise, 36 Slots, n=3):</strong> Because a 1K request consumes the same <code>48.1 MiB</code> Mamba slot as a 16K agent, shallow bursts evict expensive deep checkpoints (with 60% KV free), spiking deep-agent median TTFT <strong>3.84× (<code>1,380 → 5,298 ms</code>)</strong>.";
    c1t.textContent = "Deep-16K Agent p50 TTFT vs. Shallow 1K Noise Volume K (ms, Lower Better)";
    c1s.textContent = "Even K=16 shallow 1K requests triple deep-agent median TTFT (3.50×).";
    c1.innerHTML = renderHBarSVG(rows.map((d, i) => ({
      label: d.label, value: d.deep_p50_ms, color: i === 0 ? "#15803d" : "#dc2626", bold: true,
      anno: `${d.deep_p50_ms.toFixed(0)} ms (${d.deep_slowdown.toFixed(2)}×)`,
    })), { labelW: 135, rightPad: 155, barH: 22, rowGap: 36 });

    c2t.textContent = "Deep-16K Agent Cache Hit Rate (%)";
    c2s.textContent = "Deep-agent reuse drops from 55.9% down to 36.5%–38.6% while 60% of the KV pool stays unused.";
    c2.innerHTML = renderHBarSVG(rows.map((d, i) => ({
      label: d.label, value: d.deep_hit_pct, refLine: 74.4, color: i === 0 ? "#15803d" : "#d97706", bold: true,
      anno: `${d.deep_hit_pct.toFixed(1)}% (overall ${d.overall_hit_pct.toFixed(1)}%)`,
    })), { maxVal: 100, labelW: 135, rightPad: 165, barH: 22, rowGap: 36 });

    thead.innerHTML = `<tr><th>Shallow Noise K</th><th class="num">n</th><th class="num">Overall Hit %</th><th class="num">Deep-16K Hit %</th><th class="num">Deep p50 (ms)</th><th class="num">Slowdown</th><th class="num">Shallow p50 (ms)</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map((d, i) => `
      <tr class="${i === 0 ? 'highlight' : ''}">
        <td><strong>${esc(d.label)}</strong></td>
        <td class="num">${d.n}</td>
        <td class="num">${d.overall_hit_pct.toFixed(1)}%</td>
        <td class="num"><strong>${d.deep_hit_pct.toFixed(1)}%</strong></td>
        <td class="num"><strong>${d.deep_p50_ms.toFixed(0)}</strong></td>
        <td class="num"><span class="badge ${i === 0 ? 'green' : 'red'}">${d.deep_slowdown.toFixed(2)}×</span></td>
        <td class="num">${fmtNum(d.shallow_p50_ms, 0)}</td>
        <td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td>
      </tr>`).join("");

  } else if (tab === "split_cliff") {
    const pRows = s4a.split_cliff;
    const bRows = s4b.split_strategy;
    noteEl.innerHTML = "<strong>Checkpoint Split Cliff &amp; Surprising Chunked-Prefill Interaction:</strong> At sub-chunk <code>L=4096 &lt; 8192</code> (Stage 4A), <code>no_buffer</code> suffers permanent <strong>0% hit</strong> across all 3 siblings while <code>extra_buffer</code> recovers <strong>94.1%</strong>. At <code>L=16384 = 2 × chunked_prefill_size(8192)</code> (Stage 4B), <code>cache_unfinished_req()</code> implicitly checkpoints chunk boundaries, rescuing <code>no_buffer</code> to <strong>84.8% hit</strong> at half the Mamba slot usage!";
    const pItems = [];
    for (const p of pRows) {
      for (const s of p.siblings) {
        pItems.push({
          label: `${p.strategy} · sib #${s.sibling}`, value: s.hit_pct,
          color: s.hit_pct > 50 ? "#15803d" : "#dc2626", bold: s.hit_pct > 50,
          anno: `${s.hit_pct.toFixed(1)}% (${s.ttft_ms.toFixed(0)}ms)`,
        });
      }
    }
    c1t.textContent = "Stage 4A Probe: Sub-Chunk Split Cliff at L=4096 (< 8192 Chunk)";
    c1s.textContent = "3 sibling prompts sharing a 4096-token root prefix (+256 unique suffix).";
    c1.innerHTML = renderHBarSVG(pItems, { maxVal: 100, labelW: 155, rightPad: 140, barH: 16, rowGap: 26 });

    c2t.textContent = "Stage 4B: Chunk-Aligned Branching at L=16384 (= 2 × 8192 Chunk)";
    c2s.textContent = "Chunked prefill implicitly inserts checkpoints at 8K/16K, letting no_buffer match/beat extra_buffer.";
    c2.innerHTML = renderHBarSVG(bRows.map(d => ({
      label: d.label, value: d.hit_pct, refLine: d.theo_hit_pct,
      color: d.condition === "no_buffer" ? "#0f766e" : "#2563eb", bold: true,
      anno: `${d.hit_pct.toFixed(1)}% · p50 ${d.p50_ms.toFixed(0)}ms (M:${d.mamba_max_pct.toFixed(0)}%)`,
    })), { maxVal: 100, labelW: 155, rightPad: 190, barH: 20, rowGap: 36 });

    thead.innerHTML = `<tr><th>Experiment (L=16384, B=8)</th><th>Strategy</th><th class="num">n</th><th class="num">Hit % (Theo)</th><th class="num">p50 TTFT (ms)</th><th class="num">p95 TTFT (ms)</th><th class="num">Peak Mamba Usage</th></tr>`;
    tbody.innerHTML = bRows.map(d => `
      <tr>
        <td><strong>${esc(d.experiment_label)}</strong></td>
        <td><code>${esc(d.condition)}</code></td>
        <td class="num">${d.n}</td>
        <td class="num"><span class="badge green">${d.hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td>
        <td class="num"><strong>${d.p50_ms.toFixed(0)}</strong></td>
        <td class="num">${d.p95_ms.toFixed(0)}</td>
        <td class="num">${d.mamba_max_pct.toFixed(0)}%</td>
      </tr>`).join("");

  } else if (tab === "hicache_phase") {
    const rows = s4b.hicache_phase;
    const curve = s4a.curve;
    noteEl.innerHTML = "<strong>Axis 2 — L1 vs. L2 HiCache (Host DRAM) vs. Linear Recompute Phase Map:</strong> On <code>g=24</code> unique sessions (<code>40</code> L1 Mamba slots, <code>819K</code> L2 Host KV), <code>l1_only</code> collapses to <code>0%–5.4%</code> everywhere, whereas <code>l1_l2_hicache</code> hits <strong>100% ceiling</strong> at 4K (<code>2.69×</code>) and 16K (<code>4.28×</code>) before encountering a <strong>second-tier L2 Host-KV cliff</strong> at <code>32K c=4</code> (<code>1.4%</code>) and <code>64K</code> (<code>0.0%</code>).";
    c1t.textContent = "2D (L, c) Phase Map: L2 HiCache Speedup & Hit Rate vs. L1-Only";
    c1s.textContent = "Green = L2 HiCache dominates (100% ceiling); Amber = partial win; Red = L2 Host-KV overflow cliff.";
    const byKey = Object.fromEntries(rows.map(r => [r.experiment_name, r]));
    const cellHtml = (key) => {
      if (!key) return `<div class="phase-cell na">Exceeds 327K L1 KV @ c=12</div>`;
      const d = byKey[key];
      const cls = d.hi_hit_pct >= 60 ? "win" : (d.hi_hit_pct >= 30 ? "mid" : "cliff");
      const tag = d.hi_hit_pct >= 60 ? "HiCache Wins" : (d.hi_hit_pct >= 30 ? "Partial L2 Win" : "L2 Host-KV Cliff");
      return `<div class="phase-cell ${cls}">
        <div class="phase-big">${d.speedup_vs_l1.toFixed(2)}× p50 · ${d.hi_hit_pct.toFixed(1)}% Hit</div>
        <div class="phase-sub">Hi ${(d.hi_p50_ms/1000).toFixed(1)}s vs L1 ${(d.l1_p50_ms/1000).toFixed(1)}s · <strong>${tag}</strong></div>
      </div>`;
    };
    c1.innerHTML = `<div class="phase-grid">
      <div></div><div class="phase-hdr">c = 4</div><div class="phase-hdr">c = 12</div>
      <div class="phase-row-lbl">4K</div>${cellHtml("L4k_c04_g24")}${cellHtml("L4k_c12_g24")}
      <div class="phase-row-lbl">16K</div>${cellHtml("L16k_c04_g24")}${cellHtml("L16k_c12_g24")}
      <div class="phase-row-lbl">32K</div>${cellHtml("L32k_c04_g24")}${cellHtml("L32k_c12_g24")}
      <div class="phase-row-lbl">64K*</div>${cellHtml("L64k_c04_g16")}${cellHtml(null)}
    </div>`;

    c2t.textContent = "Stage 4A Micro-Probe: Single-Request L1 vs. L2 Reload vs. Recompute (ms)";
    c2s.textContent = "PCIe Gen4 ×16 reloads 16K–64K Qwen3.5-9B state in 100–171ms (14×–39.8× faster than recompute!).";
    const pItems = [];
    for (const d of curve) {
      pItems.push({ label: `${d.label} · Recompute`, value: d.recompute_ms, color: "#94a3b8", anno: `${d.recompute_ms.toFixed(0)} ms` });
      pItems.push({ label: `${d.label} · L2 HiCache`, value: d.l2_ms, color: "#0f766e", bold: true, anno: `${d.l2_ms.toFixed(0)} ms (${d.l2_speedup.toFixed(1)}×)` });
    }
    c2.innerHTML = renderHBarSVG(pItems, { width: 580, labelW: 135, rightPad: 155, barH: 15, rowGap: 24 });

    thead.innerHTML = `<tr><th>(L, c) Cell</th><th class="num">Off p50 / RPS</th><th class="num">L1 Hit %</th><th class="num">L1 p50 / RPS</th><th class="num">HiCache Hit % (Theo)</th><th class="num">HiCache p50 / RPS</th><th class="num">Gain vs L1</th></tr>`;
    tbody.innerHTML = rows.map(d => `
      <tr class="${d.hi_hit_pct >= 60 ? 'highlight' : (d.hi_hit_pct < 10 ? 'warn-row' : '')}">
        <td><strong>${esc(d.label)}</strong></td>
        <td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td>
        <td class="num">${d.l1_hit_pct.toFixed(1)}%</td>
        <td class="num">${(d.l1_p50_ms/1000).toFixed(1)}s / ${d.l1_rps.toFixed(2)}</td>
        <td class="num"><span class="badge ${d.hi_hit_pct >= 60 ? 'green' : (d.hi_hit_pct < 10 ? 'red' : 'amber')}">${d.hi_hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td>
        <td class="num"><strong>${(d.hi_p50_ms/1000).toFixed(1)}s / ${d.hi_rps.toFixed(2)}</strong></td>
        <td class="num"><strong>${d.speedup_vs_l1.toFixed(2)}×</strong></td>
      </tr>`).join("");

  } else if (tab === "tool_delay") {
    const rows = s4b.tool_delay_tiers;
    noteEl.innerHTML = "<strong>Direct Rescue of Track A's Open Problem (<code>g=24</code> Unique Sessions, L=16K, 4t, c=8, n=3):</strong> While L1-only hits <strong>0.0%</strong> across every delay (<code>25.5–29.8s</code> p50), L2 <code>HiCache</code> hits <strong>74.4% (100% theoretical ceiling)</strong> at all delays, slashing p50 TTFT to <strong>2.27s → 0.78s → 0.56s (13.1× → 36.0× → 45.2× faster!)</strong> and boosting RPS <strong>2.66×–3.26×</strong>.";
    c1t.textContent = "p50 TTFT Across Tool Delays (ms, Lower Better · n=3)";
    c1s.textContent = "L2 HiCache eliminates recompute completely even across 6-second external tool pauses.";
    const tItems = [];
    for (const d of rows) {
      tItems.push({ label: `${d.label} · L1 Only`, value: d.l1_p50_ms, color: "#d97706", anno: `${(d.l1_p50_ms/1000).toFixed(1)}s (0% hit)` });
      tItems.push({ label: `${d.label} · HiCache`, value: d.hi_p50_ms, color: "#15803d", bold: true, anno: `${(d.hi_p50_ms/1000).toFixed(2)}s (${d.speedup_vs_l1.toFixed(1)}× faster!)` });
    }
    c1.innerHTML = renderHBarSVG(tItems, { width: 585, labelW: 135, rightPad: 175, barH: 18, rowGap: 29 });

    c2t.textContent = "Throughput (req/s) & Cache Hit Rate Recovery";
    c2s.textContent = "HiCache lifts throughput 2.66×–3.26× while maintaining 74.4% (100% ceiling) reuse.";
    const rItems = [];
    for (const d of rows) {
      rItems.push({ label: `${d.label} · L1 Only`, value: d.l1_rps, color: "#d97706", anno: `${d.l1_rps.toFixed(2)} req/s (0.0% hit)` });
      rItems.push({ label: `${d.label} · HiCache`, value: d.hi_rps, color: "#0f766e", bold: true, anno: `${d.hi_rps.toFixed(2)} req/s (${d.rps_gain_vs_l1.toFixed(2)}× · 74.4%)` });
    }
    c2.innerHTML = renderHBarSVG(rItems, { width: 585, labelW: 135, rightPad: 185, barH: 18, rowGap: 29 });

    thead.innerHTML = `<tr><th>Tool Delay</th><th class="num">n</th><th class="num">Off p50 / RPS</th><th class="num">L1 Hit %</th><th class="num">L1 p50 / RPS</th><th class="num">HiCache Hit %</th><th class="num">HiCache p50 / RPS</th><th class="num">Speedup (p50 / RPS)</th></tr>`;
    tbody.innerHTML = rows.map(d => `
      <tr class="highlight">
        <td><strong>${esc(d.label)}</strong></td>
        <td class="num">${d.n}</td>
        <td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td>
        <td class="num"><span class="badge red">${d.l1_hit_pct.toFixed(1)}%</span></td>
        <td class="num">${(d.l1_p50_ms/1000).toFixed(1)}s / ${d.l1_rps.toFixed(2)}</td>
        <td class="num"><span class="badge green">${d.hi_hit_pct.toFixed(1)}%</span></td>
        <td class="num"><strong>${d.hi_p50_ms.toFixed(0)} ms / ${d.hi_rps.toFixed(2)}</strong></td>
        <td class="num"><strong>${d.speedup_vs_l1.toFixed(1)}× / ${d.rps_gain_vs_l1.toFixed(2)}×</strong></td>
      </tr>`).join("");
  }
}

document.querySelectorAll("#s4b-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s4b-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderStage4B(btn.dataset.tab);
  });
});

// ---------------- TRACK B: STAGE 4C ----------------
const S4C_NOTES = {
  slot_thrash_g12: "<strong>Slot Thrashing (g=12, L=8K, 36 Mamba Slots, n=3):</strong> <code>hybrid_value_age_hicache</code> wins <strong>all three headline metrics</strong>: highest hit rate (<strong>87.0%</strong>, 98.4% of ceiling), highest throughput (<strong>4.60 req/s</strong>, 3.59× vs off), and lowest p95 tail latency (<strong>14.12s</strong>, <strong>-27.1%</strong> vs <code>stock_hicache</code>, <strong>-29.5%</strong> vs <code>stock_l1</code>).",
  mixed_depth_1k_16k: "<strong>Mixed Depth (8×16K Deep + 48×1K Shallow, n=3):</strong> <code>stock_l1_direct</code> protects deep agents by starving shallow 1K requests (<code>19.87s</code> p50, <code>21.01s</code> p95). <code>hybrid_value_age_hicache</code> preserves <strong>100% deep hit (74.4%)</strong> and <code>1.15s</code> deep p50 while cutting <strong>overall p95 -13.1% (15.15s, lowest of all 7)</strong> and shallow p50 (<code>15.39s → 13.60s</code>).",
  hicache_unique_g24: "<strong>Unique g=24 + 2s Tool Delay (L=16K, n=3):</strong> <code>stock_l1_direct</code> gets <code>61.2%</code> hit at a brutal <strong>49.09s p95 starvation cost</strong>. <code>hybrid_value_age_hicache</code> hits <strong>74.4% (100% ceiling)</strong>, top RPS (<strong>1.94 req/s</strong>), and lowest p95 (<strong>29.08s</strong>, <strong>-11.3%</strong> vs <code>stock_hicache</code>, <strong>-40.8%</strong> vs <code>stock_l1</code>).",
  boundary_short_unique: "<strong>Honest Negative Boundary (Short L=2K, 2t, g=24 Unique):</strong> When prompts are short and HiCache reload is tiny, <code>stock_hicache_direct</code> wins outright (<strong>48.6% hit, 1.50s p50, 5.49s p95, 5.22 req/s</strong>). Front-end admission adds pure waiting overhead (<code>2.57s</code> p50, <code>6.54s</code> p95) and should be bypassed.",
};

const COND_META_4C = {
  reuse_off: { label: "Reuse Off", color: "#94a3b8" },
  fcfs_proxy_l1: { label: "FCFS Proxy (L1)", color: "#d97706" },
  prefix_age_l1: { label: "Prefix-Age (L1)", color: "#8b5cf6" },
  hybrid_value_age_l1: { label: "HybridVal (L1)", color: "#15803d" },
  stock_l1_direct: { label: "Stock L1 (Direct)", color: "#3b82f6" },
  stock_hicache_direct: { label: "Stock HiCache", color: "#0284c7" },
  hybrid_value_age_hicache: { label: "HybridVal + HiCache", color: "#0f766e" },
};

function renderStage4C(sc) {
  const rows = DATA.stage4c.comparison[sc] || [];
  const noteEl = document.getElementById("s4c-note");
  noteEl.innerHTML = S4C_NOTES[sc] || "";
  noteEl.className = sc === "boundary_short_unique" ? "callout red" : "callout teal";

  document.getElementById("s4c-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_META_4C[d.condition].label,
    value: d.p50_mean,
    marker: d.p95_mean,
    markerColor: d.condition === "stock_l1_direct" && sc !== "boundary_short_unique" ? "#fca5a5" : "#cbd5e1",
    color: COND_META_4C[d.condition].color,
    bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"),
    anno: `p50 ${(d.p50_mean/1000).toFixed(2)}s · p95 ${(d.p95_mean/1000).toFixed(2)}s`,
  })), { width: 615, labelW: 145, rightPad: 195, barH: 18, rowGap: 32 });

  document.getElementById("s4c-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_META_4C[d.condition].label,
    value: sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean,
    refLine: sc === "mixed_depth_1k_16k" ? 74.4 : d.theo_hit_pct,
    color: COND_META_4C[d.condition].color,
    bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"),
    anno: `${(sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean).toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s`,
  })), { maxVal: 100, labelW: 145, rightPad: 155, barH: 18, rowGap: 32 });

  const thead = document.querySelector("#s4c-table thead");
  const tbody = document.querySelector("#s4c-table tbody");
  const winCond = sc === "boundary_short_unique" ? "stock_hicache_direct" : "hybrid_value_age_hicache";
  if (sc === "mixed_depth_1k_16k") {
    thead.innerHTML = `<tr><th>Condition</th><th class="num">Overall Hit</th><th class="num">Deep-16K Hit</th><th class="num">Deep p50 (ms)</th><th class="num">Shallow p50 (ms)</th><th class="num">Overall p50 / p95</th><th class="num">RPS</th><th class="num">Err</th></tr>`;
    tbody.innerHTML = rows.map(d => `
      <tr class="${d.condition === winCond ? 'highlight' : ''}">
        <td><strong>${esc(COND_META_4C[d.condition].label)}</strong><br><code>${esc(d.condition)}</code></td>
        <td class="num">${d.hit_mean.toFixed(1)}%</td>
        <td class="num"><span class="badge ${d.deep_hit_mean > 70 ? 'green' : (d.deep_hit_mean < 40 ? 'amber' : 'blue')}">${d.deep_hit_mean.toFixed(1)}%</span></td>
        <td class="num"><strong>${d.deep_p50_mean.toFixed(0)}</strong></td>
        <td class="num">${d.shallow_p50_mean.toFixed(0)}</td>
        <td class="num">${d.p50_mean.toFixed(0)} / <strong>${d.p95_mean.toFixed(0)}</strong></td>
        <td class="num">${d.rps_mean.toFixed(2)}</td>
        <td class="num"><span class="badge green">${d.errors}</span></td>
      </tr>`).join("");
  } else {
    thead.innerHTML = `<tr><th>Condition</th><th class="num">Hit % (Theo ${rows[0].theo_hit_pct}%)</th><th class="num">p50 TTFT (ms)</th><th class="num">p95 TTFT (ms)</th><th class="num">Max Wait (s)</th><th class="num">RPS</th><th class="num">Err</th></tr>`;
    tbody.innerHTML = rows.map(d => `
      <tr class="${d.condition === winCond ? 'highlight' : ''}">
        <td><strong>${esc(COND_META_4C[d.condition].label)}</strong><br><code>${esc(d.condition)}</code></td>
        <td class="num"><span class="badge ${d.hit_mean >= rows[0].theo_hit_pct * 0.9 ? 'green' : (d.hit_mean < 25 ? 'red' : 'amber')}">${d.hit_mean.toFixed(1)} ± ${d.hit_sd.toFixed(1)}%</span></td>
        <td class="num"><strong>${d.p50_mean.toFixed(0)}</strong></td>
        <td class="num"><strong>${d.p95_mean.toFixed(0)}</strong></td>
        <td class="num">${d.qmax_mean.toFixed(2)}</td>
        <td class="num"><strong>${d.rps_mean.toFixed(2)}</strong></td>
        <td class="num"><span class="badge green">${d.errors}</span></td>
      </tr>`).join("");
  }
}

function renderStage4CAblation() {
  const abl = DATA.stage4c.ablation;
  const W = 540, H = 250, padL = 52, padR = 24, padT = 22, padB = 40;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxX = 48.0, maxY = 85.0;
  const sx = x => padL + (x / maxX) * plotW;
  const sy = y => padT + plotH - (y / maxY) * plotH;
  let svg = "";
  for (let y = 0; y <= 80; y += 20) {
    svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  }
  for (let x = 0; x <= 45; x += 10) {
    svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/>`;
    svg += `<text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  }
  // Reference dashed line for L2 HiCache (74.4%)
  svg += `<line x1="${padL}" y1="${sy(74.4).toFixed(1)}" x2="${W-padR}" y2="${sy(74.4).toFixed(1)}" stroke="#0f766e" stroke-width="1.8" stroke-dasharray="5 3"/>`;
  svg += `<text x="${W-padR-4}" y="${sy(74.4)-6}" text-anchor="end" font-size="10" font-weight="700" fill="#0f766e">L2 HiCache Reference (74.4% Deep Hit, 15.1s p95)</text>`;
  svg += `<text x="${padL + plotW/2}" y="${H-6}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Max Queue Wait (seconds — lower is fairer)</text>`;
  svg += `<text x="15" y="${padT + plotH/2}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 15 ${padT + plotH/2})">Deep-16K Hit Rate (%)</text>`;

  for (const d of abl) {
    const cx = sx(d.qmax_mean), cy = sy(d.deep_hit_mean);
    const col = d.condition === "hybrid_value_age_capinf" ? "#dc2626" : (d.is_baseline ? "#d97706" : (d.condition === "hybrid_value_age_cap8p0" ? "#1d4ed8" : "#15803d"));
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="2"/>`;
    if (d.condition === "hybrid_value_age_capinf" || d.condition === "hybrid_value_age_cap8p0" || d.condition === "hybrid_value_age_cap15p0") {
      const right = d.condition === "hybrid_value_age_capinf";
      svg += `<text x="${(cx + (right ? -8 : 8)).toFixed(1)}" y="${(cy + (d.condition === 'hybrid_value_age_cap15p0' ? 14 : -7)).toFixed(1)}" text-anchor="${right ? 'end' : 'start'}" font-size="10" font-weight="700" fill="${col}">${esc(d.label)} (${d.deep_hit_mean.toFixed(1)}%)</text>`;
    }
  }
  svg += `<text x="${sx(18.2)+8}" y="${sy(37.6)+14}" font-size="9.5" fill="#475569">Cluster: FCFS / 2s / 5s / 8s (36.5–37.6%)</text>`;
  document.getElementById("s4c-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;

  document.querySelector("#s4c-abl-table tbody").innerHTML = abl.map(d => `
    <tr class="${d.condition === 'hybrid_value_age_capinf' ? 'warn-row' : ''}">
      <td><strong>${esc(d.label)}</strong></td>
      <td class="num">${d.deep_hit_mean.toFixed(1)}%</td>
      <td class="num">${d.deep_p50_mean.toFixed(0)}ms</td>
      <td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td>
      <td class="num">${(d.p95_mean/1000).toFixed(1)}s</td>
      <td class="num">${d.qmax_mean.toFixed(1)}s</td>
      <td class="num">${d.rps_mean.toFixed(2)}</td>
    </tr>`).join("");
}

document.querySelectorAll("#s4c-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s4c-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderStage4C(btn.dataset.sc);
  });
});

// ---------------- RAW EXPLORER (421 ROWS) ----------------
function renderRawTable() {
  const st = document.getElementById("raw-stage").value;
  const q = document.getElementById("raw-search").value.trim().toLowerCase();
  const filtered = DATA.raw.filter(r => {
    if (st !== "all" && String(r.stage) !== st) return false;
    if (!q) return true;
    return (
      r.run_id.toLowerCase().includes(q) ||
      r.group.toLowerCase().includes(q) ||
      r.condition.toLowerCase().includes(q) ||
      r.pool.toLowerCase().includes(q) ||
      r.status.toLowerCase().includes(q)
    );
  });
  document.getElementById("raw-count").textContent = `Showing ${filtered.length} / ${DATA.raw.length} rows`;
  document.querySelector("#raw-table tbody").innerHTML = filtered.map(r => `
    <tr>
      <td><span class="badge ${String(r.stage).startsWith('4') ? 'teal' : 'blue'}">S${esc(r.stage)}</span></td>
      <td><code>${esc(r.run_id)}</code></td>
      <td>${esc(r.group)}</td>
      <td><code>${esc(r.condition)}</code></td>
      <td style="font-size:0.79rem;white-space:nowrap">${esc(r.pool)}</td>
      <td style="font-size:0.80rem">${esc(r.metric_main)}</td>
      <td class="num">${r.hit_pct != null ? r.hit_pct.toFixed(1) + "%" : "n/a"}</td>
      <td class="num">${r.errors > 0 ? `<span class="badge red">${r.errors}</span>` : "0"}</td>
      <td><span class="badge ${r.status.startsWith('warn') ? 'red' : (r.status === 'adapted' ? 'amber' : (r.status === 'probe' ? 'purple' : 'green'))}">${esc(r.status)}</span></td>
    </tr>
  `).join("");
}
document.getElementById("raw-stage").addEventListener("change", renderRawTable);
document.getElementById("raw-search").addEventListener("input", renderRawTable);

// Init all views
populateStage1Table();
renderStage1(64);
renderStage2("cache_pressure_workset");
renderStage3("a10g_g12_m026");
renderStage3Ablation();
renderStage4B("slot_thrashing");
renderStage4C("slot_thrash_g12");
renderStage4CAblation();
renderRawTable();
</script>
</body>
</html>
"""


def main() -> int:
    s1 = _load_jsonl(RAW / "stage1.jsonl")
    s2 = _load_jsonl(RAW / "stage2.jsonl")
    s3 = _load_jsonl(RAW / "stage3.jsonl")
    s4a = _load_jsonl(RAW / "stage4_probe.jsonl")
    s4b = _load_jsonl(RAW / "stage4b_diagnosis.jsonl")
    s4c = _load_jsonl(RAW / "stage4c_evaluation.jsonl")

    assert len(s1) == 48, f"Expected 48 Stage 1 rows, got {len(s1)}"
    assert len(s2) == 100, f"Expected 100 Stage 2 rows, got {len(s2)}"
    assert len(s3) == 63, f"Expected 63 Stage 3 rows, got {len(s3)}"
    assert len(s4a) == 6, f"Expected 6 Stage 4A probe rows, got {len(s4a)}"
    assert len(s4b) == 102, f"Expected 102 Stage 4B rows, got {len(s4b)}"
    assert len(s4c) == 102, f"Expected 102 Stage 4C rows, got {len(s4c)}"

    payload = {
        "stage1": aggregate_stage1(s1),
        "stage2": aggregate_stage2(s2),
        "stage3": aggregate_stage3(s3),
        "stage4a": aggregate_stage4a(s4a),
        "stage4b": aggregate_stage4b(s4b),
        "stage4c": aggregate_stage4c(s4c),
        "raw": compact_raw_rows(s1, s2, s3, s4a, s4b, s4c),
    }
    json_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", json_str)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(
        f"Wrote Two-Era self-contained interactive report: {OUT_HTML} "
        f"({len(html):,} bytes, {len(payload['raw'])} real rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
