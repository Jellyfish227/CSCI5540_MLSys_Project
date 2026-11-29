"""Build both English (report/final_report.html) and Chinese (report/final_report_cn.html)
story-driven Two-Era interactive HTML reports directly from all 421 real measured JSONL rows.

Reads ONLY measured rows from:
- Track A (2024 Pure-Transformer, SGLang v0.1.5 + FP16 Llama-2-7B-Chat):
    - results/raw/stage1.jsonl (48 rows)
    - results/raw/stage2.jsonl (100 rows)
    - results/raw/stage3.jsonl (63 rows)
- Track B (2026 Hybrid-Attention, SGLang 0.5.10.post1 + BF16 Qwen/Qwen3.5-9B):
    - results/raw/stage4_probe.jsonl (6 probe records)
    - results/raw/stage4b_diagnosis.jsonl (102 rows)
    - results/raw/stage4c_evaluation.jsonl (102 rows)

Zero external CDN dependencies (100% offline-ready).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
OUT_HTML_EN = ROOT / "report" / "final_report.html"
OUT_HTML_CN = ROOT / "report" / "final_report_cn.html"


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
# Data Aggregators (Real Measured JSONL Only)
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
    short_labels = {"mmlu": "MMLU", "hellaswag": "HellaSwag", "mt_short": "MT-Short", "mt_long": "MT-Long"}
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
            speedup = on_pps["mean"] / off_pps["mean"] if p == 64 else off_lat["mean"] / on_lat["mean"]
            on_tok = int(statistics.mean([r["cached_tokens"] + r["new_tokens"] for r in on]))
            summary.append(
                {
                    "workload": w, "label": labels[w], "short_label": short_labels[w],
                    "parallel": p, "n": len(on),
                    "on_lat_mean": round(on_lat["mean"], 3), "on_lat_sd": round(on_lat["sd"], 3),
                    "off_lat_mean": round(off_lat["mean"], 3), "off_lat_sd": round(off_lat["sd"], 3),
                    "on_pps_mean": round(on_pps["mean"], 2), "off_pps_mean": round(off_pps["mean"], 2),
                    "speedup": round(speedup, 2),
                    "on_hit_pct": round(on_hit["mean"], 2), "off_hit_pct": round(off_hit["mean"], 2),
                    "on_acc": _r(on_acc["mean"], 3), "off_acc": _r(off_acc["mean"], 3),
                    "on_total_tokens": on_tok,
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
            return f"g={r['num_prefix_groups']}"
        if sweep == "cache_pressure_capacity":
            return f"m={r['mem_fraction_static']:.2f} ({r['max_total_num_token']/1000:.1f}K)"
        if sweep == "arrival_rate":
            return f"r={r['arrival_rate_rps']}/s"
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
            spd = off_t50["mean"] / on_t50["mean"] if (on_t50["mean"] and off_t50["mean"]) else None
            items.append(
                {
                    "experiment_name": exp, "short": _short_tag(sw, on[0]), "n": len(on),
                    "kv_tokens": on[0]["max_total_num_token"],
                    "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
                    "on_hit_mean": round(on_hit["mean"], 1), "on_hit_sd": round(on_hit["sd"], 1),
                    "on_t50_mean": round(on_t50["mean"], 1), "on_t50_sd": round(on_t50["sd"], 1),
                    "off_t50_mean": round(off_t50["mean"], 1), "off_t50_sd": round(off_t50["sd"], 1),
                    "on_t95_mean": round(on_t95["mean"], 1), "off_t95_mean": round(off_t95["mean"], 1),
                    "speedup": _r(spd, 2),
                    "on_rps": round(on_rps["mean"], 2), "off_rps": round(off_rps["mean"], 2),
                    "on_errors": sum(r["error_count"] for r in on),
                }
            )
        out[sw] = items
    return out


def aggregate_stage3(rows: list[dict]) -> dict:
    cond_order = ("reuse_off", "reuse_on_stock_lpm", "reuse_on_fcfs_proxy", "reuse_on_prefix_age")
    scenarios = ("a10g_g12_m026", "workset_g12_m024", "tool_delay_g8_m024", "workset_g24_m024")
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
            qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
            age_adm = _mean_sd([r["age_cap_admissions"] for r in grp])
            entries.append(
                {
                    "condition": cond, "n": len(grp),
                    "kv_tokens": grp[0]["max_total_num_token"],
                    "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                    "hit_mean": round(hit["mean"], 1), "hit_sd": round(hit["sd"], 1),
                    "t50_mean": round(t50["mean"], 1), "t50_sd": round(t50["sd"], 1),
                    "t95_mean": round(t95["mean"], 1), "t95_sd": round(t95["sd"], 1),
                    "rps_mean": round(rps["mean"], 2), "qmax_mean": round(qmax["mean"], 2),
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
            "label": "FCFS Proxy", "hit_mean": fcfs_ref["hit_mean"],
            "t50_mean": fcfs_ref["t50_mean"], "t95_mean": fcfs_ref["t95_mean"],
            "rps_mean": fcfs_ref["rps_mean"], "qmax_mean": fcfs_ref["qmax_mean"],
            "is_baseline": True,
        }
    )
    for cap in (2.0, 5.0, 8.0, 15.0, None):
        grp = [r for r in abl_rows if r["age_cap_s"] == cap]
        t50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
        t95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        rps = _mean_sd([r["requests_per_s"] for r in grp])
        qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
        ablation.append(
            {
                "label": "No Cap" if cap is None else f"{cap:.0f}s Cap",
                "hit_mean": round(hit["mean"], 1), "t50_mean": round(t50["mean"], 1),
                "t95_mean": round(t95["mean"], 1), "rps_mean": round(rps["mean"], 2),
                "qmax_mean": round(qmax["mean"], 2), "is_baseline": False,
            }
        )
    return {"comparison": comp, "ablation": ablation}


def aggregate_stage4a(rows: list[dict]) -> dict:
    split_cliff, curve = [], []
    for r in rows:
        if r["probe"] == "split_cliff":
            split_cliff.append(
                {
                    "strategy": r["strategy"],
                    "mamba_slots": r["startup"]["max_mamba_cache_size"],
                    "max_running": r["startup"]["max_running_requests"],
                    "siblings": [
                        {"sibling": s["sibling"], "hit_pct": round(s["hit_rate"] * 100.0, 2), "ttft_ms": round(s["ttft_ms"], 1)}
                        for s in r["siblings"]
                    ],
                }
            )
        elif r["probe"] == "l1_l2_recompute_curve":
            curve.append(
                {
                    "prefix_len": r["prefix_len"], "label": f"{r['prefix_len'] // 1024}K",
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


def aggregate_stage4b(rows: list[dict], lang: str = "en") -> dict:
    ratio_order = ["ratio_0.08", "ratio_0.20", "ratio_0.40", "ratio_0.70", "ratio_0.90"]
    ratio_data = []
    for rk in ratio_order:
        grp = [r for r in rows if r["sweep"] == "s4b_mamba_ratio" and r["experiment_name"] == rk]
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        p50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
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
                "hit_mean": round(hit["mean"], 1), "p50_ms": round(p50["mean"], 1),
                "rps": round(rps["mean"], 2),
                "kv_max_pct": round(kv["mean"], 1), "mamba_max_pct": round(mb["mean"], 1),
            }
        )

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
                "label": glbl, "experiment_name": ek, "n": len(on),
                "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
                "on_hit_mean": round(on_hit["mean"], 1),
                "on_p50_ms": round(on_p50["mean"], 1), "off_p50_ms": round(off_p50["mean"], 1),
                "speedup": round(off_p50["mean"] / on_p50["mean"], 2),
                "on_rps": round(on_rps["mean"], 2), "off_rps": round(off_rps["mean"], 2),
                "kv_max_pct": round(kv["mean"], 1), "mamba_max_pct": round(mb["mean"], 1),
            }
        )

    md_order = (
        [("deep8_16k_shallow00_1k", "K=0 (纯深度)"), ("deep8_16k_shallow16_1k", "K=16 (1K噪声)"),
         ("deep8_16k_shallow48_1k", "K=48 (1K噪声)"), ("deep8_16k_shallow96_1k", "K=96 (1K噪声)")]
        if lang == "cn" else
        [("deep8_16k_shallow00_1k", "K=0 (Clean)"), ("deep8_16k_shallow16_1k", "K=16 (1K Noise)"),
         ("deep8_16k_shallow48_1k", "K=48 (1K Noise)"), ("deep8_16k_shallow96_1k", "K=96 (1K Noise)")]
    )
    mixed_data = []
    base_deep_p50 = None
    for ek, lbl in md_order:
        grp = [r for r in rows if r["sweep"] == "s4b_mixed_depth" and r["experiment_name"] == ek]
        hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
        dhit = _mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)
        dp50 = _mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)
        sp50 = _mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)
        kv = _mean_sd([r["full_token_usage_max"] for r in grp], 100.0)
        mb = _mean_sd([r["mamba_usage_max"] for r in grp], 100.0)
        if base_deep_p50 is None:
            base_deep_p50 = dp50["mean"]
        mixed_data.append(
            {
                "label": lbl, "n": len(grp),
                "overall_hit_pct": round(hit["mean"], 1), "deep_hit_pct": round(dhit["mean"], 1),
                "deep_p50_ms": round(dp50["mean"], 1), "deep_slowdown": round(dp50["mean"] / base_deep_p50, 2),
                "shallow_p50_ms": _r(sp50["mean"], 1),
                "kv_max_pct": round(kv["mean"], 1), "mamba_max_pct": round(mb["mean"], 1),
            }
        )

    split_labels = (
        (("aligned", "Aligned (16K 根+8分支)"), ("mid_split", "Mid-Split (16K 共享前缀)"))
        if lang == "cn" else
        (("aligned", "Aligned (16K Root + 8 Branches)"), ("mid_split", "Mid-Split (16K Shared Prefix)"))
    )
    split_data = []
    for ek, elbl in split_labels:
        for cond in ("no_buffer", "extra_buffer"):
            grp = [r for r in rows if r["sweep"] == "s4b_split_strategy" and r["experiment_name"] == ek and r["condition"] == cond]
            hit = _mean_sd([r["hit_rate"] for r in grp], 100.0)
            p50 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)
            p95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
            mb = _mean_sd([r["mamba_usage_max"] for r in grp], 100.0)
            split_data.append(
                {
                    "label": f"{cond} · {ek}", "experiment_label": elbl, "condition": cond, "n": len(grp),
                    "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                    "hit_pct": round(hit["mean"], 1), "p50_ms": round(p50["mean"], 1),
                    "p95_ms": round(p95["mean"], 1), "mamba_max_pct": round(mb["mean"], 1),
                }
            )

    phase_order = [
        ("L4k_c04_g24", "4K, c=4"), ("L4k_c12_g24", "4K, c=12"),
        ("L16k_c04_g24", "16K, c=4"), ("L16k_c12_g24", "16K, c=12"),
        ("L32k_c04_g24", "32K, c=4"), ("L32k_c12_g24", "32K, c=12"),
        ("L64k_c04_g16", "64K, c=4 (g=16)"),
    ]
    phase_data = []
    for ek, lbl in phase_order:
        off = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "reuse_off")
        l1 = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "l1_only")
        hi = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "l1_l2_hicache")
        phase_data.append(
            {
                "experiment_name": ek, "label": lbl,
                "theo_hit_pct": round(hi["theoretical_hit_rate"] * 100.0, 1),
                "off_p50_ms": round(off["ttft_p50_s"] * 1000.0, 1), "off_rps": round(off["requests_per_s"], 2),
                "l1_hit_pct": round(l1["hit_rate"] * 100.0, 1),
                "l1_p50_ms": round(l1["ttft_p50_s"] * 1000.0, 1), "l1_rps": round(l1["requests_per_s"], 2),
                "hi_hit_pct": round(hi["hit_rate"] * 100.0, 1),
                "hi_p50_ms": round(hi["ttft_p50_s"] * 1000.0, 1), "hi_rps": round(hi["requests_per_s"], 2),
                "speedup_vs_l1": round(l1["ttft_p50_s"] / max(1e-6, hi["ttft_p50_s"]), 2),
            }
        )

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
                "label": lbl, "n": len(hi),
                "off_p50_ms": round(off_p50["mean"], 1), "off_rps": round(off_rps["mean"], 2),
                "l1_hit_pct": round(l1_hit["mean"], 1), "l1_p50_ms": round(l1_p50["mean"], 1), "l1_rps": round(l1_rps["mean"], 2),
                "hi_hit_pct": round(hi_hit["mean"], 1), "hi_p50_ms": round(hi_p50["mean"], 1), "hi_rps": round(hi_rps["mean"], 2),
                "speedup_vs_l1": round(l1_p50["mean"] / hi_p50["mean"], 1),
                "rps_gain_vs_l1": round(hi_rps["mean"] / l1_rps["mean"], 2),
            }
        )

    return {
        "mamba_ratio": ratio_data, "slot_thrashing": slot_data, "mixed_depth": mixed_data,
        "split_strategy": split_data, "hicache_phase": phase_data, "tool_delay_tiers": td_data,
    }


def aggregate_stage4c(rows: list[dict]) -> dict:
    comp_rows = [r for r in rows if r["sweep"] == "comparison"]
    abl_rows = [r for r in rows if r["sweep"] == "ablation"]

    scenarios = ("slot_thrash_g12", "mixed_depth_1k_16k", "hicache_unique_g24", "boundary_short_unique")
    cond_order = (
        "reuse_off", "fcfs_proxy_l1", "prefix_age_l1", "hybrid_value_age_l1",
        "stock_l1_direct", "stock_hicache_direct", "hybrid_value_age_hicache",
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
                    "condition": cid, "n": len(grp),
                    "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                    "hit_mean": round(hit["mean"], 1), "hit_sd": round(hit["sd"], 1),
                    "p50_mean": round(p50["mean"], 1), "p95_mean": round(p95["mean"], 1),
                    "rps_mean": round(rps["mean"], 2), "qmax_mean": round(qmax["mean"], 2),
                    "deep_hit_mean": _r(dhit["mean"], 1), "deep_p50_mean": _r(dp50["mean"], 1),
                    "shallow_p50_mean": _r(sp50["mean"], 1),
                    "errors": sum(r["error_count"] for r in grp),
                }
            )
        comp[sc] = entries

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
            if from_comp else [r for r in abl_rows if r["condition"] == cid]
        )
        dhit = _mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)
        dp50 = _mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)
        sp50 = _mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)
        p95 = _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
        qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
        rps = _mean_sd([r["requests_per_s"] for r in grp])
        ablation.append(
            {
                "condition": cid, "label": lbl, "is_baseline": is_base,
                "deep_hit_mean": round(dhit["mean"], 1), "deep_p50_mean": round(dp50["mean"], 1),
                "shallow_p50_mean": round(sp50["mean"], 1), "p95_mean": round(p95["mean"], 1),
                "qmax_mean": round(qmax["mean"], 2), "rps_mean": round(rps["mean"], 2),
            }
        )
    return {"comparison": comp, "ablation": ablation}


def compact_raw_rows(
    s1: list[dict], s2: list[dict], s3: list[dict],
    s4a: list[dict], s4b: list[dict], s4c: list[dict],
) -> list[dict]:
    compact = []
    for r in s1:
        compact.append({
            "stage": "1", "run_id": r["run_id"], "group": f"{r['workload']} (p={r['parallel']})",
            "condition": r["condition"], "pool": "119,411 KV",
            "metric_main": f"lat={r['latency_s']:.2f}s | {r['programs_per_s']:.2f} prog/s",
            "hit_pct": round(r["hit_rate"] * 100, 2) if r["hit_rate"] is not None else None,
            "errors": 0, "status": "adapted",
        })
    for r in s2:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        compact.append({
            "stage": "2", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['experiment_name']}",
            "condition": r["condition"], "pool": f"{r['max_total_num_token']:,} KV",
            "metric_main": f"p50={t50:.1f}ms | p95={t95:.1f}ms | {r['requests_per_s']:.2f} req/s",
            "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
            "errors": r["error_count"],
            "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
        })
    for r in s3:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        qmax = r["queue_wait_max_s"] or 0
        compact.append({
            "stage": "3", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['experiment_name']}",
            "condition": r["condition"] + (
                "" if r["sweep"] != "age_ablation"
                else (" (no_cap)" if r["age_cap_s"] is None else f" (cap={r['age_cap_s']}s)")
            ),
            "pool": f"{r['max_total_num_token']:,} KV",
            "metric_main": f"p50={t50:.1f}ms | p95={t95:.1f}ms | qmax={qmax:.2f}s | {r['requests_per_s']:.2f} req/s",
            "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
            "errors": r["error_count"],
            "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
        })
    for idx, r in enumerate(s4a, start=1):
        st = r["startup"]
        pool = f"{st['max_mamba_cache_size']} Mamba / {st['max_total_num_tokens']//1000}K KV"
        if r["probe"] == "split_cliff":
            sib_hits = "/".join(f"{s['hit_rate']*100:.0f}%" for s in r["siblings"])
            compact.append({
                "stage": "4A", "run_id": f"s4a-probe-{idx}-split-{r['strategy']}",
                "group": "split_cliff (L=4096, 3 siblings)", "condition": r["strategy"], "pool": pool,
                "metric_main": f"sib hits={sib_hits} | max_run={st['max_running_requests']}",
                "hit_pct": round(r["siblings"][-1]["hit_rate"] * 100.0, 1), "errors": 0, "status": "probe",
            })
        else:
            compact.append({
                "stage": "4A", "run_id": f"s4a-probe-{idx}-curve-L{r['prefix_len']//1024}k",
                "group": f"l1_l2_recompute_curve (L={r['prefix_len']//1024}K)",
                "condition": "hicache_direct", "pool": pool,
                "metric_main": f"recomp={r['recompute_cold']['ttft_ms']:.0f}ms | L1={r['l1_hit']['ttft_ms']:.0f}ms | L2={r['l2_reload']['ttft_ms']:.0f}ms ({r['l2_speedup']:.1f}×)",
                "hit_pct": round(r["l2_reload"]["hit_rate"] * 100.0, 1), "errors": 0, "status": "probe",
            })
    for r in s4b:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        kv_u = int(round((r.get("full_token_usage_max") or 0) * 100))
        mb_u = int(round((r.get("mamba_usage_max") or 0) * 100))
        compact.append({
            "stage": "4B", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['experiment_name']}",
            "condition": r["condition"], "pool": f"{r['max_mamba_cache_size']} sl / {r['max_total_num_tokens']//1000}K KV",
            "metric_main": f"p50={t50:.0f}ms | p95={t95:.0f}ms | {r['requests_per_s']:.2f} req/s | M/K={mb_u}%/{kv_u}%",
            "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
            "errors": r["error_count"],
            "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
        })
    for r in s4c:
        t50 = r["ttft_p50_s"] * 1000 if r["ttft_p50_s"] else 0
        t95 = r["ttft_p95_s"] * 1000 if r["ttft_p95_s"] else 0
        extra = f" | deep={r['deep_ttft_p50_s']*1000:.0f}ms" if (r.get("deep_ttft_p50_s") is not None and r["scenario"] == "mixed_depth_1k_16k") else ""
        compact.append({
            "stage": "4C", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['scenario']}",
            "condition": r["condition"],
            "pool": f"{r['max_mamba_cache_size']} sl / {r['max_total_num_tokens']//1000}K KV" + (" +Hi" if r.get("enable_hierarchical_cache") else ""),
            "metric_main": f"p50={t50:.0f}ms | p95={t95:.0f}ms{extra} | {r['requests_per_s']:.2f} req/s",
            "hit_pct": round(r["hit_rate"] * 100, 1) if r["hit_rate"] is not None else None,
            "errors": r["error_count"],
            "status": "warn:" + ",".join(r["server_warnings"]) if r["server_warnings"] else "ok",
        })
    return compact


# ---------------------------------------------------------------------------
# Shared CSS & Chart Helpers (Offline, Zero CDN)
# ---------------------------------------------------------------------------

SHARED_CSS = r"""
  :root {
    --bg: #f8fafc; --surface: #ffffff; --surface-alt: #f1f5f9; --border: #e2e8f0;
    --ink: #0f172a; --muted: #475569; --accent: #1d4ed8; --accent-soft: #dbeafe;
    --teal: #0f766e; --teal-soft: #ccfbf1; --green: #15803d; --green-soft: #dcfce7;
    --amber: #b45309; --amber-soft: #fef3c7; --red: #b91c1c; --red-soft: #fee2e2;
    --purple: #6d28d9; --purple-soft: #ede9fe;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.08), 0 4px 16px rgba(15, 23, 42, 0.04);
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Noto Sans SC", sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.65;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.86em; background: var(--surface-alt); padding: 0.12em 0.36em;
    border-radius: 5px; border: 1px solid var(--border);
  }
  pre { background: #0f172a; color: #e2e8f0; padding: 15px 18px; border-radius: 10px; overflow-x: auto; font-size: 0.83rem; line-height: 1.5; }
  pre code { background: none; border: none; color: inherit; padding: 0; }
  .topnav { position: sticky; top: 0; z-index: 50; background: rgba(255,255,255,0.94); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); padding: 0 22px; }
  .topnav-inner { max-width: 1260px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 10px; min-height: 54px; flex-wrap: wrap; }
  .brand { font-weight: 800; font-size: 0.93rem; color: var(--ink); }
  .brand span { color: var(--teal); }
  .navlinks { display: flex; gap: 4px; flex-wrap: wrap; align-items: center; }
  .navlinks a { font-size: 0.82rem; font-weight: 600; color: var(--muted); padding: 5px 9px; border-radius: 7px; }
  .navlinks a:hover { background: var(--surface-alt); color: var(--ink); text-decoration: none; }
  .navlinks a.hi { color: var(--teal); }
  .navlinks a.hi:hover { background: var(--teal-soft); }
  .navlinks a.lang-btn { border: 1px solid var(--border); background: var(--surface-alt); color: var(--ink); font-weight: 700; margin-left: 4px; }
  .navlinks a.lang-btn:hover { background: var(--accent-soft); color: var(--accent); }
  .hero { background: linear-gradient(135deg, #0f172a 0%, #17375e 50%, #0f766e 100%); color: #f8fafc; padding: 46px 24px 40px; }
  .hero-inner { max-width: 1260px; margin: 0 auto; }
  .eyebrow { display: inline-flex; gap: 8px; align-items: center; background: rgba(255,255,255,0.13); border: 1px solid rgba(255,255,255,0.24); padding: 4px 12px; border-radius: 999px; font-size: 0.79rem; margin-bottom: 13px; }
  .hero h1 { margin: 0 0 10px; font-size: clamp(1.58rem, 2.9vw, 2.38rem); line-height: 1.24; letter-spacing: -0.015em; max-width: 1040px; }
  .hero-sub { margin: 0 0 18px; font-size: 0.98rem; color: #dbeafe; max-width: 980px; }
  .team-bar { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.83rem; color: #e2e8f0; margin-bottom: 22px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 13px; }
  .kpi-card { background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2); border-radius: 12px; padding: 14px 16px; }
  .kpi-val { font-size: 1.5rem; font-weight: 800; color: #fff; }
  .kpi-lbl { font-size: 0.8rem; color: #cbd5e1; margin-top: 3px; }
  main { max-width: 1260px; margin: 0 auto; padding: 26px 22px 80px; }
  section { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); box-shadow: var(--shadow); padding: 26px 28px; margin-bottom: 24px; }
  section.act-a { border-top: 4px solid var(--accent); }
  section.act-b { border-top: 4px solid var(--teal); }
  section.act-s { border-top: 4px solid var(--purple); }
  section h2 { margin: 0 0 6px; font-size: 1.36rem; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .sec-tag { font-size: 0.74rem; font-weight: 800; letter-spacing: 0.04em; padding: 3px 9px; border-radius: 6px; background: var(--accent-soft); color: var(--accent); }
  .sec-tag.teal { background: var(--teal-soft); color: var(--teal); }
  .sec-tag.purple { background: var(--purple-soft); color: var(--purple); }
  .sec-desc { color: var(--muted); margin: 0 0 18px; font-size: 0.94rem; }
  h3 { margin: 22px 0 10px; font-size: 1.06rem; color: var(--ink); }
  .brief-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; margin: 14px 0 20px; }
  .brief-card { border: 1px solid var(--border); border-radius: 11px; padding: 16px 18px; background: #fff; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }
  .brief-card.blue { border-top: 3px solid var(--accent); background: #f8fbff; }
  .brief-card.teal { border-top: 3px solid var(--teal); background: #f3fdfb; }
  .brief-card.amber { border-top: 3px solid var(--amber); background: #fffdf5; }
  .brief-card h4 { margin: 0 0 8px; font-size: 0.98rem; color: var(--ink); }
  .brief-card p, .brief-card li { font-size: 0.87rem; color: #334155; margin: 0 0 6px; }
  .brief-card ul { margin: 6px 0 0; padding-left: 18px; }
  .rq-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 13px; margin: 14px 0; }
  .rq-card { border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: var(--surface-alt); }
  .rq-card.teal { background: #f0fdfa; border-color: #99f6e4; }
  .rq-card .rq-num { font-size: 0.74rem; font-weight: 800; color: var(--accent); text-transform: uppercase; }
  .rq-card.teal .rq-num { color: var(--teal); }
  .rq-card h4 { margin: 4px 0 6px; font-size: 0.95rem; }
  .rq-card p { margin: 0; font-size: 0.85rem; color: var(--muted); }
  .analysis-box { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; margin: 16px 0 6px; padding: 14px 16px; border-radius: 10px; background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid var(--teal); }
  .analysis-box.blue { border-left-color: var(--accent); }
  .analysis-box.red { border-left-color: var(--red); background: #fef2f2; }
  .analysis-col h5 { margin: 0 0 5px; font-size: 0.84rem; font-weight: 800; color: var(--ink); display: flex; align-items: center; gap: 6px; }
  .analysis-col p { margin: 0; font-size: 0.86rem; color: #334155; }
  .callout { border-radius: 10px; padding: 13px 17px; margin: 14px 0; border-left: 4px solid var(--accent); background: var(--surface-alt); font-size: 0.9rem; }
  .callout.amber { border-left-color: var(--amber); background: #fffbeb; }
  .callout.red { border-left-color: var(--red); background: #fef2f2; }
  .badge { display: inline-block; font-size: 0.73rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
  .badge.green { background: var(--green-soft); color: var(--green); }
  .badge.teal { background: var(--teal-soft); color: var(--teal); }
  .badge.amber { background: var(--amber-soft); color: var(--amber); }
  .badge.red { background: var(--red-soft); color: var(--red); }
  .badge.blue { background: var(--accent-soft); color: var(--accent); }
  .badge.purple { background: var(--purple-soft); color: var(--purple); }
  .tabs { display: flex; flex-wrap: wrap; gap: 7px; margin: 10px 0 15px; }
  .tab-btn { border: 1px solid var(--border); background: var(--surface-alt); color: var(--muted); padding: 7px 13px; border-radius: 8px; font-size: 0.84rem; font-weight: 600; cursor: pointer; transition: all 0.15s ease; }
  .tab-btn:hover { background: #e2e8f0; color: var(--ink); }
  .tab-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .act-b .tab-btn.active { background: var(--teal); border-color: var(--teal); color: #fff; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin: 12px 0; }
  .chart-card { border: 1px solid var(--border); border-radius: 10px; padding: 15px 17px; background: #fff; }
  .chart-title { font-weight: 700; font-size: 0.93rem; margin: 0 0 3px; }
  .chart-sub { font-size: 0.79rem; color: var(--muted); margin: 0 0 10px; }
  .chart-card svg { width: 100%; height: auto; display: block; }
  .table-wrap { overflow-x: auto; margin: 12px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th { background: var(--surface-alt); font-weight: 700; color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.03em; white-space: nowrap; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr:hover td { background: #f8fafc; }
  tr.highlight td { background: #f0fdf4; font-weight: 600; }
  tr.warn-row td { background: #fef2f2; }
  .phase-grid { display: grid; grid-template-columns: 74px 1fr 1fr; gap: 8px; align-items: stretch; margin-top: 8px; }
  .phase-hdr { text-align: center; font-size: 0.78rem; font-weight: 700; color: var(--muted); padding: 4px; }
  .phase-row-lbl { display: flex; align-items: center; justify-content: flex-end; padding-right: 6px; font-weight: 700; font-size: 0.83rem; }
  .phase-cell { border-radius: 8px; padding: 9px 10px; text-align: center; border: 1.5px solid var(--border); }
  .phase-cell.win { background: #dcfce7; border-color: #15803d; color: #14532d; }
  .phase-cell.mid { background: #fef3c7; border-color: #b45309; color: #78350f; }
  .phase-cell.cliff { background: #fee2e2; border-color: #b91c1c; color: #7f1d1d; }
  .phase-cell.na { background: #f1f5f9; border-color: #cbd5e1; color: #64748b; display: flex; align-items: center; justify-content: center; font-size: 0.78rem; }
  .phase-big { font-size: 0.93rem; font-weight: 800; }
  .phase-sub { font-size: 0.76rem; margin-top: 2px; }
  details.qa { border: 1px solid var(--border); border-radius: 9px; padding: 10px 14px; margin: 8px 0; background: #fff; }
  details.qa summary { font-weight: 700; font-size: 0.9rem; cursor: pointer; color: var(--ink); }
  details.qa p { margin: 8px 0 2px; font-size: 0.86rem; color: #334155; }
  .filter-bar { display: flex; gap: 10px; flex-wrap: wrap; margin: 12px 0; align-items: center; }
  .filter-bar input, .filter-bar select { padding: 7px 12px; border: 1px solid var(--border); border-radius: 8px; font-size: 0.84rem; background: #fff; }
  .filter-bar input { min-width: 260px; flex: 1; }
  .scroll-table { max-height: 440px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }
  .scroll-table th { position: sticky; top: 0; z-index: 2; }
  footer { text-align: center; color: var(--muted); font-size: 0.82rem; padding: 20px 24px 40px; }
  @media (max-width: 720px) { .grid-2 { grid-template-columns: 1fr; } section { padding: 18px 15px; } }
"""


# ---------------------------------------------------------------------------
# ENGLISH TEMPLATE -> report/final_report.html
# ---------------------------------------------------------------------------

HTML_TEMPLATE_EN = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CSCI5540 Project Story &amp; Final Report — Two-Era Prefix Caching: 2024 Pure-Transformer vs. 2026 Hybrid-Attention</title>
<style>__SHARED_CSS__</style>
</head>
<body>

<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">CSCI5540 Group 7 · <span>Two-Era Prefix Caching (2024 → 2026)</span></div>
    <div class="navlinks">
      <a href="#quickstart">3-Min Briefing</a>
      <a href="#act1">Act 1: 2024 Base</a>
      <a href="#act2">Act 2: Fix &amp; Wall</a>
      <a href="#act3" class="hi">Act 3: 2026 Traps</a>
      <a href="#act4" class="hi">Act 4: HiCache &amp; 4C</a>
      <a href="#act5">Act 5: Playbook &amp; Q&amp;A</a>
      <a href="#explorer">Raw Data (421)</a>
      <a href="final_report_cn.html" class="lang-btn">中文版</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">CSCI5540 Machine Learning Systems · CUHK Fall 2026 · Visual Storyline &amp; Interactive Final Report</div>
    <h1>From Pure-Transformer KV Reuse to Hybrid-Attention Hierarchical Prefix Caching in Agentic LLM Serving</h1>
    <p class="hero-sub">
      Designed for teammates, reviewers, and live demo: start with a <strong>3-minute project briefing</strong> (purpose, scope, and headline conclusions), then walk through our <strong>5-Act Two-Era Storyline</strong> backed by <strong>421 real NVIDIA A100 80GB measurements</strong>—charts first, followed by data analysis, source-verified root causes, and takeaways.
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
        <div class="kpi-val">421 Real GPU Runs</div>
        <div class="kpi-lbl">Track A (2024 Baseline: 211) + Track B (2026 Hybrid: 210 · 0 errors, 0 OOMs)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">16× Smaller KV · New Cliff</div>
        <div class="kpi-lbl">Qwen3.5 KV is 32 KiB/tok, yet exhausting Mamba slots still crashes hits to 0% with 79% KV free</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">45.2× Dead-End Rescue</div>
        <div class="kpi-lbl">L2 HiCache solves Track A's unsolvable g=24 unique-prefix boundary (0% → 74.4% full hit)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">Up to -40.8% Lower p95</div>
        <div class="kpi-lbl">HybridVal+HiCache wins lowest p95 across all 3 stressed workloads &amp; defines the 2K boundary</div>
      </div>
    </div>
  </div>
</header>

<main>

<!-- 01 3-MIN BRIEFING -->
<section id="quickstart" class="act-s">
  <h2><span class="sec-tag purple">3-Min Briefing</span> Project Purpose, What We Built, and Headline Conclusions</h2>
  <p class="sec-desc">
    Before diving into individual charts, these three cards establish the big picture: <strong>Why compare two eras (Track A + Track B)? What exactly did we measure? And what are the 4 take-home conclusions?</strong>
  </p>

  <div class="brief-grid">
    <div class="brief-card blue">
      <h4>1. Project Purpose (Why This Study?)</h4>
      <p>Multi-turn LLM agents resend long system prompts, tool schemas, and conversation histories on every turn—making <strong>Prefix Caching</strong> critical for Time-To-First-Token (TTFT).</p>
      <p>Between 2024 and 2026, LLM serving transformed twice: models shifted from <strong>pure Transformers</strong> (Llama-2) to <strong>hybrid linear/full attention</strong> (Qwen3.5-9B), while engines evolved from <strong>single-pool GPU RadixTrees</strong> to <strong>dual-pool MambaRadixCache + Host DRAM L2 HiCache</strong>.</p>
      <p><strong>Our Goal:</strong> Conduct a controlled two-era longitudinal study on the same A100 hardware to reveal which 2024 bottlenecks persist, which break, and which completely invert in 2026.</p>
    </div>
    <div class="brief-card teal">
      <h4>2. Core Mental Model (Key to Every Chart)</h4>
      <ul>
        <li><strong>2024 Pure Transformer (Llama-2-7B):</strong> KV cache is a <strong>"splittable loose-leaf book"</strong> (<code>512 KiB/tok</code>)—heavy on VRAM, but freely sliceable at any token position.</li>
        <li><strong>2026 Hybrid Model (Qwen3.5-9B, 3:1 DeltaNet+Full):</strong> Full-KV shrinks <strong>16×</strong> (<code>32 KiB/tok</code>), but recurrent linear layers require an <strong>indivisible "game save-point"</strong> (1 Mamba slot = <code>48.1 MiB</code> = 1,539 KV tokens).</li>
        <li><strong>Consequence:</strong> Save-points cannot be split and are scarce—even with <strong>79% of KV VRAM empty</strong>, full Mamba slots cascade-evict entire branches! Yet 16× smaller KV turns PCIe Host DRAM offloading into a breakthrough.</li>
      </ul>
    </div>
    <div class="brief-card amber">
      <h4>3. What We Built &amp; Measured (421 Real Runs)</h4>
      <ul>
        <li><strong>Track A (2024 Baseline · 211 Runs):</strong> Strictly pinned <code>SGLang v0.1.5</code> + FP16 <code>Llama-2-7B</code>: Stage 1 reproduction (48), Stage 2 7-sweep agent diagnosis (100), Stage 3 age-capped front-end admission &amp; ablation (63).</li>
        <li><strong>Track B (2026 Extension · 210 Runs):</strong> Isolated modern <code>SGLang 0.5.10.post1</code> + BF16 <code>Qwen/Qwen3.5-9B</code>: Stage 4A micro-probes (6), Stage 4B dual-pool/mixed-depth/split/HiCache sweeps (102), Stage 4C 7-baseline evaluation &amp; ablation (102).</li>
        <li><strong>Rigor:</strong> Verified tokenizer-exact prefixes, end-to-end TTFT including proxy wait, 28/28 unit tests, and honest negative-boundary reporting.</li>
      </ul>
    </div>
  </div>

  <!-- 5-Act Storyline Diagram -->
  <div class="chart-card" style="margin: 14px 0 18px;">
    <div class="chart-title">Five-Act Storyline Map (Track A's Dead End Naturally Motivates Track B's Breakthrough)</div>
    <div class="chart-sub">Matches our 10-minute CUHK Beamer slide deck (<code>report/main.tex</code> → <code>report/main.pdf</code>) one-to-one.</div>
    <svg viewBox="0 0 1120 190" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
      </defs>
      <rect x="8" y="18" width="202" height="148" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="20" y="39" font-size="11.5" font-weight="800" fill="#1d4ed8">Act 1 · 2024 Baseline</text>
      <text x="20" y="57" font-size="10.2" font-weight="700" fill="#334155">Track A Stage 1–2 (148)</text>
      <text x="20" y="78" font-size="10.2" fill="#1e293b">• Repro hits: 60.4–98.1%</text>
      <text x="20" y="96" font-size="10.2" fill="#1e293b">• KV cliff: 91% → 0.7%</text>
      <text x="20" y="114" font-size="10.2" fill="#b91c1c">• Unbounded c=32 OOM</text>
      <text x="20" y="150" font-size="9.8" font-weight="700" fill="#1d4ed8">→ Single-pool LRU cliff</text>
      <line x1="210" y1="92" x2="232" y2="92" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="236" y="18" width="202" height="148" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="248" y="39" font-size="11.5" font-weight="800" fill="#1d4ed8">Act 2 · Fix &amp; Dead End</text>
      <text x="248" y="57" font-size="10.2" font-weight="700" fill="#334155">Track A Stage 3 (63)</text>
      <text x="248" y="78" font-size="10.2" fill="#15803d">• Shared: 84.6% / 13× p50</text>
      <text x="248" y="96" font-size="10.2" fill="#15803d">• 0 OOM (stock 8/12)</text>
      <text x="248" y="114" font-size="10.2" font-weight="700" fill="#b91c1c">• Wall: g=24 only 8.8%</text>
      <text x="248" y="150" font-size="9.8" font-weight="700" fill="#b45309">→ Pivot to 2026 Track B</text>
      <line x1="438" y1="92" x2="460" y2="92" stroke="#b45309" stroke-width="2.2" marker-end="url(#arr)"/>

      <rect x="464" y="18" width="208" height="148" rx="10" fill="#f0fdfa" stroke="#0f766e" stroke-width="2"/>
      <text x="476" y="39" font-size="11.5" font-weight="800" fill="#0f766e">Act 3 · 2026 Three Traps</text>
      <text x="476" y="57" font-size="10.2" font-weight="700" fill="#334155">Stage 4A + 4B Axis 1 (60)</text>
      <text x="476" y="78" font-size="10.2" fill="#1e293b">• 16× KV vs 48.1M slot</text>
      <text x="476" y="96" font-size="10.2" fill="#b91c1c">• 79% KV free → 0% hit</text>
      <text x="476" y="114" font-size="10.2" fill="#b91c1c">• 1K slows 16K by 3.84×</text>
      <text x="476" y="132" font-size="10.2" fill="#1e293b">• 4K 0% vs 16K rescued</text>
      <text x="476" y="152" font-size="9.8" font-weight="700" fill="#0f766e">→ Mamba slots dominate</text>
      <line x1="672" y1="92" x2="694" y2="92" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="698" y="18" width="208" height="148" rx="10" fill="#f0fdf4" stroke="#15803d" stroke-width="2"/>
      <text x="710" y="39" font-size="11.5" font-weight="800" fill="#15803d">Act 4 · Rescue &amp; Inversion</text>
      <text x="710" y="57" font-size="10.2" font-weight="700" fill="#334155">Stage 4B Axis 2 + 4C (150)</text>
      <text x="710" y="78" font-size="10.2" font-weight="700" fill="#15803d">• HiCache: 45.2× g=24!</text>
      <text x="710" y="96" font-size="10.2" fill="#1e293b">• 32K/64K L2 Host cliff</text>
      <text x="710" y="114" font-size="10.2" fill="#b91c1c">• Stock L1: 0 OOM, 49s p95</text>
      <text x="710" y="132" font-size="10.2" font-weight="700" fill="#15803d">• Hybrid+Hi: -11~41% p95</text>
      <text x="710" y="152" font-size="9.8" font-weight="700" fill="#15803d">→ Role shifts to p95 tail</text>
      <line x1="906" y1="92" x2="928" y2="92" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="932" y="18" width="180" height="148" rx="10" fill="#faf5ff" stroke="#6d28d9" stroke-width="2"/>
      <text x="944" y="39" font-size="11.5" font-weight="800" fill="#6d28d9">Act 5 · Playbook</text>
      <text x="944" y="57" font-size="10.2" font-weight="700" fill="#334155">Two-Era Matrix &amp; Limits</text>
      <text x="944" y="78" font-size="10.2" fill="#1e293b">• Honest 2K short limit</text>
      <text x="944" y="96" font-size="10.2" fill="#1e293b">• Pure L1 no_cap fails</text>
      <text x="944" y="114" font-size="10.2" fill="#1e293b">• 421 rows searchable</text>
      <text x="944" y="150" font-size="9.8" font-weight="700" fill="#6d28d9">→ Production routing guide</text>
    </svg>
  </div>

  <h3>Four Headline Conclusions (Direct Answers to RQ1–RQ4)</h3>
  <div class="rq-grid">
    <div class="rq-card">
      <div class="rq-num">RQ1 · 2024 Pure-Transformer Baseline</div>
      <h4>Single-Pool KV Thrashing &amp; OOM Dominate</h4>
      <p>Reproduced RadixAttention (60.4%–98.1% hits); exposed tight-KV LRU collapse (<strong>91.0% → 0.7%</strong>) &amp; <code>stock_lpm</code> OOMs (<strong>8/12</strong>). Front-end <code>prefix_age</code> fixes shared regimes (84.6% / 13× / 0 OOM) but hits a wall on unique <code>g=24</code> (8.8%).</p>
    </div>
    <div class="rq-card teal">
      <div class="rq-num">RQ2 · 2026 Hybrid Dual-Pool Diagnosis</div>
      <h4>Bottleneck Shifts to Mamba Slots &amp; Depth</h4>
      <p>Qwen3.5 shrinks KV <strong>16×</strong>, yet exhausting 36 Mamba slots cascade-evicts full branches (<strong>0% hit with 79% KV free</strong>); 1K bursts slow 16K agents <strong>3.84×</strong>; sub-chunk 4K splits hit permanent 0% under <code>no_buffer</code>.</p>
    </div>
    <div class="rq-card teal">
      <div class="rq-num">RQ3 · L1 vs. L2 HiCache vs. Recompute</div>
      <h4>16× Compression Unlocks 45.2× PCIe Rescue</h4>
      <p>L2 Host DRAM <code>HiCache</code> reloads 16K–64K in <strong>100–171 ms</strong> (14×–39.8× faster than recompute) and solves Track A's <code>g=24</code> dead end (<strong>0% → 74.4%, 45.2× faster p50</strong>)—until hitting an L2 Host-KV cliff at 32K/64K.</p>
    </div>
    <div class="rq-card teal">
      <div class="rq-num">RQ4 · 2024→2026 Scheduling Inversion</div>
      <h4>Zero OOM, Brutal p95 — Tier Coordination Wins</h4>
      <p>Modern <code>stock_l1</code> has 0 OOM but induces <strong>49.1 s p95 starvation</strong>. Pairing <code>hybrid_value_age</code> with <code>HiCache</code> wins lowest p95 across all 3 stressed workloads (<strong>-11% to -41%</strong>), while honestly yielding on short 2K prompts.</p>
    </div>
  </div>
</section>

<!-- ACT 1 -->
<section id="act1" class="act-a">
  <h2><span class="sec-tag">Act 1 · 2024 Baseline</span> Track A Stages 1–2: Reproduction &amp; Single-Pool KV Cliff (148 Runs)</h2>
  <p class="sec-desc">
    Starting point on pinned <code>SGLang v0.1.5</code> (<code>501f9444</code>) + FP16 <code>Llama-2-7B-Chat</code>: reproduce RadixAttention's workload hierarchy (Stage 1, 48 runs), then subject multi-turn agents to tight KV budgets to isolate real bottlenecks (Stage 2, 100 runs).
  </p>

  <h3>1.1 Stage 1 Reproduction Charts (48 Runs · Honestly Labeled Adapted)</h3>
  <div class="tabs" id="s1-tabs">
    <button class="tab-btn active" data-par="64">Throughput Mode (--parallel 64)</button>
    <button class="tab-btn" data-par="1">Latency Mode (--parallel 1)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Measured Speedup (Reuse On vs. Off) &amp; Paper Cross-System Context</div>
      <div class="chart-sub">Orange = our single-engine adapted on/off measurements; gray = published whole-system reference.</div>
      <div id="s1-speedup-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Achieved RadixCache Hit Rate vs. Paper Fig. 13 Range (50%–99%)</div>
      <div class="chart-sub">All 24 <code>reuse_off</code> runs = 0.00% hit; accuracy matches within 0.001–0.005.</div>
      <div id="s1-hit-chart"></div>
    </div>
  </div>
  <div class="analysis-box blue">
    <div class="analysis-col">
      <h5>📊 Chart Analysis (What the Data Shows)</h5>
      <p>Prefill-heavy few-shot tasks gain strongly (<strong>MMLU 4.59×</strong>, <strong>HellaSwag 21.94×</strong>); long multi-turn chat (MT-Long) stays near <strong>1.16×</strong> despite a <strong>74.4%</strong> cache hit rate.</p>
    </div>
    <div class="analysis-col">
      <h5>💡 Conclusion (Why It Matters)</h5>
      <p>Amdahl's Law governs MT-Long (~30K decode tokens dominate wall time). Moreover, A100's 119K default KV pool incurs <strong>zero eviction</strong> in Stage 1—requiring Stage 2's explicit KV-capacity stress sweeps.</p>
    </div>
  </div>

  <h3>1.2 Stage 2 Multi-Turn Agent Diagnosis (100 Runs · 7 Controlled Sweeps)</h3>
  <div class="tabs" id="s2-tabs">
    <button class="tab-btn active" data-sweep="cache_pressure_workset">Working-Set Cliff g=1→24 (n=3)</button>
    <button class="tab-btn" data-sweep="cache_pressure_capacity">KV Capacity Recovery (n=3)</button>
    <button class="tab-btn" data-sweep="tool_delay">Tool-Call Delay (n=3)</button>
    <button class="tab-btn" data-sweep="concurrency">Concurrency &amp; OOM</button>
    <button class="tab-btn" data-sweep="trajectory_turns">Trajectory Turns</button>
    <button class="tab-btn" data-sweep="prefix_length">Cold-Burst Stampede</button>
    <button class="tab-btn" data-sweep="arrival_rate">Fixed Arrival Rate</button>
  </div>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">TTFT p50 Comparison (ms, Lower Better · Includes Queue Wait)</div>
      <div class="chart-sub">Gray = <code>reuse_off</code>; Orange = <code>reuse_on_lpm</code>; Red = OOM crash.</div>
      <div id="s2-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Achieved Cache Hit Rate vs. Infinite-Cache Theoretical Bound</div>
      <div class="chart-sub">The gap between the achieved bar and dashed vertical line directly measures LRU eviction loss.</div>
      <div id="s2-hit-chart"></div>
    </div>
  </div>
  <div id="s2-analysis" class="analysis-box blue"></div>
  <div class="table-wrap">
    <table id="s2-table">
      <thead><tr><th>Config</th><th class="num">n</th><th class="num">KV Pool</th><th class="num">On p50 (ms)</th><th class="num">Off p50 (ms)</th><th class="num">Speedup</th><th class="num">Hit / Theo</th><th class="num">RPS On/Off</th><th class="num">Err</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<!-- ACT 2 -->
<section id="act2" class="act-a">
  <h2><span class="sec-tag">Act 2 · Fix &amp; Turning Point</span> Track A Stage 3: Age-Capped Admission &amp; the <code>g=24</code> Wall (63 Runs)</h2>
  <p class="sec-desc">
    To fix Stage 2's single-pool LRU thrashing and OOM crashes without modifying SGLang, we built a lightweight <code>Prefix-Age</code> front-end proxy (bounded concurrency + warm-prefix affinity + <code>age_cap_s</code>). <strong>Click tab 4 to inspect the dead end that motivates Track B.</strong>
  </p>

  <div class="tabs" id="s3-tabs">
    <button class="tab-btn active" data-sc="a10g_g12_m026">A10G Budget (g=12, 16.1K KV)</button>
    <button class="tab-btn" data-sc="workset_g12_m024">Tight KV Thrashing (g=12, 12.8K)</button>
    <button class="tab-btn" data-sc="tool_delay_g8_m024">Staggered + Tool Delay (g=8)</button>
    <button class="tab-btn" data-sc="workset_g24_m024">🔥 Turning Point: g=24 Unique Dead End</button>
  </div>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Four-Way Comparison: TTFT p50 (Solid) &amp; p95 (Light Extension, ms)</div>
      <div class="chart-sub">All timings include proxy queue wait from <code>t_eligible</code>. Red marks <code>stock_lpm</code> OOM crash rates.</div>
      <div id="s3-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Four-Way Comparison: Cache Hit Rate (%) &amp; Throughput (req/s)</div>
      <div class="chart-sub">Dashed vertical line marks infinite-cache theoretical ceiling.</div>
      <div id="s3-hit-chart"></div>
    </div>
  </div>
  <div id="s3-analysis" class="analysis-box blue"></div>

  <h3>Fairness Trade-Off Ablation: <code>age_cap_s</code> Pareto Frontier (<code>workset_g12_m024</code>, n=3)</h3>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Cache Hit Rate vs. Max Queue Wait (Top-Left is Better)</div>
      <div class="chart-sub"><code>2s Cap</code> strictly Pareto-dominates FCFS; <code>8s Cap</code> keeps 97.6% of uncapped hit while cutting max wait 32%.</div>
      <div id="s3-pareto-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">TTFT p50 vs. p95 Across Age Caps (ms)</div>
      <div class="chart-sub">Tunable trade-off between median prefill locality and worst-case waiting time.</div>
      <div id="s3-age-ttft-chart"></div>
    </div>
  </div>

  <div class="callout red">
    <strong>🔥 Story Turning Point (Why Pivot to Track B?):</strong>
    When 24 sessions carry <strong>24 completely unique prefixes (<code>g=24</code>)</strong> separated by <code>0.5 s</code> tool delays, no sibling session exists to refresh a sleeping prefix. A work-conserving L1 proxy pulls cold sessions during the pause—yielding only <strong>8.8% hit rate</strong>, flat throughput, and +41% worse p95. <strong>Pure-GPU single-pool serving hits a hard wall here, leading directly to 2026 hybrid attention + tiered HiCache!</strong>
  </div>
</section>

<!-- ACT 3 -->
<section id="act3" class="act-b">
  <h2><span class="sec-tag teal">Act 3 · 2026 Three Traps</span> Track B Stages 4A–4B Axis 1: Hybrid Dual-Pool Diagnosis (60 Runs)</h2>
  <p class="sec-desc">
    Moving to modern <code>SGLang 0.5.10.post1</code> + BF16 <code>Qwen/Qwen3.5-9B</code> (24 Gated DeltaNet + 8 Full-Attention layers). Intuition suggests 16× smaller KV should eliminate cache pressure—yet our 60 real measurements expose <strong>three brand-new hybrid-attention traps</strong>.
  </p>

  <div class="chart-card" style="margin-bottom:16px;">
    <div class="chart-title">Stage 4A Hardware Probe: Dramatic State-Footprint Asymmetry Across Two Eras</div>
    <div class="chart-sub">Full-Attention KV shrinks <strong>16×</strong>, but every indivisible Mamba checkpoint slot costs <code>48.1 MiB</code> (= <strong>1,539 Full-KV tokens</strong>)!</div>
    <svg viewBox="0 0 1060 112" xmlns="http://www.w3.org/2000/svg">
      <text x="12" y="28" font-size="11.5" font-weight="700" fill="#1e293b">Llama-2-7B (2024 · Pure MHA)</text>
      <rect x="245" y="13" width="625" height="22" rx="4" fill="#94a3b8"/>
      <text x="880" y="29" font-size="11.5" font-weight="800" fill="#334155">512.0 KiB / token</text>

      <text x="12" y="62" font-size="11.5" font-weight="700" fill="#0f766e">Qwen3.5-9B Full-KV (2026 · 8L)</text>
      <rect x="245" y="47" width="39" height="22" rx="4" fill="#0f766e"/>
      <text x="294" y="63" font-size="11.5" font-weight="800" fill="#0f766e">32.0 KiB / token (16.0× smaller!)</text>

      <text x="12" y="96" font-size="11.5" font-weight="700" fill="#b91c1c">Qwen3.5-9B Mamba Slot (24L)</text>
      <rect x="245" y="81" width="490" height="22" rx="4" fill="#dc2626"/>
      <text x="745" y="97" font-size="11.5" font-weight="800" fill="#b91c1c">48.1 MiB / slot (= 1,539 KV tok · Indivisible)</text>
    </svg>
  </div>

  <div class="tabs" id="s4b-ax1-tabs">
    <button class="tab-btn active" data-tab="slot_thrashing">Trap #1: Slot Cliff with 79% KV Free</button>
    <button class="tab-btn" data-tab="mamba_ratio">Dual-Pool Split U-Curve (mamba_ratio)</button>
    <button class="tab-btn" data-tab="mixed_depth">Trap #2: 1K Noise Slows 16K Agents 3.84×</button>
    <button class="tab-btn" data-tab="split_cliff">Trap #3: Split Cliff (4K vs. 16K Chunk)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title" id="s4b1-c1-title">Chart 1</div>
      <div class="chart-sub" id="s4b1-c1-sub"></div>
      <div id="s4b1-chart1"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title" id="s4b1-c2-title">Chart 2</div>
      <div class="chart-sub" id="s4b1-c2-sub"></div>
      <div id="s4b1-chart2"></div>
    </div>
  </div>
  <div id="s4b1-analysis" class="analysis-box"></div>
  <div class="table-wrap">
    <table id="s4b1-table"><thead></thead><tbody></tbody></table>
  </div>
</section>

<!-- ACT 4 -->
<section id="act4" class="act-b">
  <h2><span class="sec-tag teal">Act 4 · Rescue &amp; Inversion</span> Track B Axis 2 HiCache + Stage 4C 7-Baseline Eval (150 Runs)</h2>
  <p class="sec-desc">
    With L1 Mamba slots scarce yet per-token KV shrunk 16×, how does L2 Host DRAM <code>HiMambaRadixCache</code> (PCIe Gen4 ×16, <code>--hicache-io-backend direct</code>) reshape agent serving? And how does modern engine maturation invert front-end scheduling in Stage 4C?
  </p>

  <h3>4.1 RQ3: L2 HiCache 45.2× Rescue of Track A's Dead End &amp; 2D (L, c) Phase Map (48 Runs)</h3>
  <div class="tabs" id="s4b-ax2-tabs">
    <button class="tab-btn active" data-tab="tool_delay">🚀 Climax: g=24 Unique 45.2× Rescue (n=3)</button>
    <button class="tab-btn" data-tab="hicache_phase">🗺️ 2D (L, c) Phase Map &amp; 32K/64K L2 Cliff</button>
  </div>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title" id="s4b2-c1-title">Chart 1</div>
      <div class="chart-sub" id="s4b2-c1-sub"></div>
      <div id="s4b2-chart1"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title" id="s4b2-c2-title">Chart 2</div>
      <div class="chart-sub" id="s4b2-c2-sub"></div>
      <div id="s4b2-chart2"></div>
    </div>
  </div>
  <div id="s4b2-analysis" class="analysis-box"></div>
  <div class="table-wrap">
    <table id="s4b2-table"><thead></thead><tbody></tbody></table>
  </div>

  <h3>4.2 RQ4: Stage 4C Seven-Baseline Evaluation &amp; 2024→2026 Engine Inversion (102 Runs, n=3, 0 Errors)</h3>
  <div class="tabs" id="s4c-tabs">
    <button class="tab-btn active" data-sc="slot_thrash_g12">Slot Thrash (g=12, 8K) · #1 All-Around</button>
    <button class="tab-btn" data-sc="mixed_depth_1k_16k">Mixed Depth (8×16K + 48×1K) · Min p95</button>
    <button class="tab-btn" data-sc="hicache_unique_g24">Unique g=24 (16K) · Cuts 49s Tail</button>
    <button class="tab-btn" data-sc="boundary_short_unique">⚠️ Honest Negative Boundary: Short 2K</button>
  </div>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Seven-Baseline TTFT p50 (Solid) &amp; p95 (Light Extension, ms · Lower Better)</div>
      <div class="chart-sub">Watch the red p95 extension: <code>stock_l1_direct</code> achieves 0 OOM and fast p50 but causes severe tail starvation!</div>
      <div id="s4c-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Cache Hit Rate (%) &amp; Throughput (req/s · Higher Better)</div>
      <div class="chart-sub">Dashed line = infinite-cache ceiling; 0 errors and 0 OOMs across all 102 measured trials.</div>
      <div id="s4c-hit-chart"></div>
    </div>
  </div>
  <div id="s4c-analysis" class="analysis-box"></div>
  <div class="table-wrap">
    <table id="s4c-table"><thead></thead><tbody></tbody></table>
  </div>

  <h3>4.3 Depth-Weighting &amp; Fairness Ablation (Honest Pure-L1 Negative Proof)</h3>
  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Pure-L1 <code>mixed_depth</code> Ablation: Deep-16K Hit vs. Max Wait</div>
      <div class="chart-sub">Removing <code>age_cap_s</code> (red <code>No Cap</code>) drops deep hit to <strong>18.6%</strong> and explodes wait to <strong>43.3 s</strong>!</div>
      <div id="s4c-pareto-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">📊 Ablation Breakdown &amp; Structural Implication</div>
      <div class="chart-sub">Pure-L1 tuning (max 37.6% deep hit) vs. L2 HiCache (74.4% full theoretical ceiling).</div>
      <div class="table-wrap" style="margin:4px 0 10px;">
        <table id="s4c-abl-table">
          <thead><tr><th>Config (L1-Only)</th><th class="num">Deep Hit</th><th class="num">Deep p50</th><th class="num">Shal p50</th><th class="num">p95</th><th class="num">qmax</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
      <div class="callout amber" style="margin:0;padding:10px 13px;font-size:0.84rem;">
        <strong>Why does <code>no_cap</code> fail?</strong> During 0.8 s tool pauses among 8 unique deep agents, a work-conserving L1 proxy still admits cold 1K requests that evict Mamba slots; starving remaining 1K requests for 43.3 s only worsens throughput. <strong>Proof: L2 HiCache or TTL pinning is structurally required.</strong>
      </div>
    </div>
  </div>
</section>

<!-- ACT 5 -->
<section id="act5" class="act-s">
  <h2><span class="sec-tag purple">Act 5 · Playbook &amp; Q&amp;A</span> Two-Era Paradigm Matrix &amp; Defense Cheatsheet</h2>
  <p class="sec-desc">
    Synthesizing all 421 measured GPU runs into an actionable 2024 vs. 2026 engineering playbook, plus expandable Q&amp;A cards for live course defense.
  </p>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>System Dimension</th>
          <th>2024 Era (Track A · Llama-2-7B + SGLang v0.1.5)</th>
          <th>2026 Era (Track B · Qwen3.5-9B + SGLang 0.5.10.post1)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Primary Bottleneck</strong></td>
          <td>Single-pool GPU KV tokens (<code>512 KiB/tok</code>)</td>
          <td><strong>Mamba state slots</strong> (<code>48.1 MiB/slot</code>; thrashing with <strong>79% KV free</strong>)</td>
        </tr>
        <tr>
          <td><strong>Direct Stock <code>lpm</code></strong></td>
          <td>Crashes with Decode OOM (<strong>8/12</strong> Stage 3 runs)</td>
          <td><strong>0 OOM</strong>; fast p50, but <strong>49.1 s p95 starvation</strong> / 19.9 s shallow starve</td>
        </tr>
        <tr>
          <td><strong>Unique <code>g=24</code> + Tool Delay</strong></td>
          <td>Unsolvable by L1 work-conserving proxy (<strong>8.8%</strong> hit)</td>
          <td><strong>Solved by L2 HiCache</strong> (<strong>74.4% hit, 45.2× p50</strong>) until 32K L2 cliff</td>
        </tr>
        <tr>
          <td><strong>Recommended Stack</strong></td>
          <td>Bounded concurrency + <code>prefix_age</code> front-end proxy</td>
          <td><strong>Long/stressed:</strong> <code>HybridVal+HiCache</code> (min p95);<br/><strong>Short 2K prompts:</strong> direct <code>stock_hicache</code> (bypass queue)</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3>🎤 Defense Q&amp;A Cheatsheet (Click to Expand)</h3>
  <details class="qa">
    <summary>Q1: Why does hit rate collapse to 0% when 79% of Qwen3.5's KV pool is completely empty?</summary>
    <p>Verified directly in SGLang source (<code>mamba_radix_cache.py:738-808</code>): once the 36 Mamba slots (<code>48.1 MiB</code> each) saturate, <code>evict_mamba()</code> invokes <code>_evict_leaf_node()</code>, which frees <strong>both</strong> the Mamba slot and all Full-Attention KV tokens of that branch. Dual-pool eviction is strictly coupled to the tighter resource.</p>
  </details>
  <details class="qa">
    <summary>Q2: How did Track B turn Track A's unsolvable <code>g=24</code> unique-prefix boundary into a 45.2× speedup?</summary>
    <p>Track A only had GPU L1 memory, so tool pauses always caused eviction under work-conserving admission. In Track B, Qwen3.5's 3:1 hybrid attention shrinks per-token KV 16× (<code>32 KiB/tok</code>), so reloading a full 16K state (~560 MiB) from 503 GB Host DRAM via PCIe Gen4 ×16 (<code>HiMambaRadixCache</code>) takes only ~100 ms—14× faster than recompute.</p>
  </details>
  <details class="qa">
    <summary>Q3: If modern SGLang 0.5.10 no longer OOMs, why keep front-end admission at all?</summary>
    <p>This is our key 2024→2026 inversion: modern engine-internal <code>lpm</code> avoids OOMs and achieves high p50 throughput, <strong>at the expense of brutal tail starvation</strong> (<code>49.1 s</code> p95 on <code>g=24</code>; <code>19.9 s</code> shallow p50 on mixed depth). Pairing age-capped admission with <code>HiCache</code> delivers the <strong>lowest p95 across all 3 stressed scenarios (-11% to -41%)</strong> and top RPS on <code>g=12</code>/<code>g=24</code>, while our gateway rule honestly bypasses it for short 2K prompts.</p>
  </details>
  <details class="qa">
    <summary>Q4: Why did <code>no_buffer</code> get 0% hit at 4K splits yet 84.8% (beating <code>extra_buffer</code>) at 16K splits?</summary>
    <p>SGLang defaults to <code>--chunked-prefill-size 8192</code>. At <code>4K &lt; 8192</code>, a prompt finishes in one chunk and only saves Mamba state at the leaf (4352), leaving no checkpoint at the 4096 fork. At <code>16K = 2 × 8192</code>, <code>cache_unfinished_req()</code> implicitly checkpoints the 8K/16K chunk boundaries, rescuing <code>no_buffer</code> with half the slot usage.</p>
  </details>
</section>

<!-- RAW DATA EXPLORER -->
<section id="explorer">
  <h2><span class="sec-tag">Evidence Appendix</span> Interactive Raw Data Explorer (All 421 Measured Runs) &amp; Reproducibility</h2>
  <p class="sec-desc">
    Every chart above is aggregated live from these 6 raw JSONL files: <code>stage1</code> (48), <code>stage2</code> (100), <code>stage3</code> (63), <code>stage4_probe</code> (6), <code>stage4b_diagnosis</code> (102), and <code>stage4c_evaluation</code> (102).
  </p>
  <div class="filter-bar">
    <select id="raw-stage">
      <option value="all">All Stages — Track A + Track B (421 rows)</option>
      <option value="1">Track A · Stage 1 Reproduction (48 rows)</option>
      <option value="2">Track A · Stage 2 Diagnosis (100 rows)</option>
      <option value="3">Track A · Stage 3 Admission (63 rows)</option>
      <option value="4A">Track B · Stage 4A Probe (6 rows)</option>
      <option value="4B">Track B · Stage 4B Diagnosis (102 rows)</option>
      <option value="4C">Track B · Stage 4C Evaluation (102 rows)</option>
    </select>
    <input id="raw-search" type="text" placeholder="Filter by run_id, scenario, or policy (e.g. hicache, mixed_depth, ratio, mmlu, oom)..." />
    <span id="raw-count" style="font-size:0.84rem;color:var(--muted);font-weight:700;"></span>
  </div>
  <div class="scroll-table">
    <table id="raw-table">
      <thead><tr><th>Stage</th><th>Run ID</th><th>Workload / Scenario</th><th>Condition</th><th>Cache Pool</th><th>Key Measured Metrics</th><th class="num">Hit %</th><th class="num">Err</th><th>Status</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <h3>Reproducibility Commands (Strictly Isolated Repo-Local Environments, Zero Writes to <code>~/</code>)</h3>
<pre><code># Track A (2024 · SGLang v0.1.5 + Llama-2-7B-Chat, 211 runs)
source scripts/gpu/env.sh &amp;&amp; export HOME="$PROJECT_ROOT/.cache/home" CUDA_VISIBLE_DEVICES=1
python3 -m unittest tests/test_stage1.py tests/test_stage2.py tests/test_stage3.py -v

# Track B (2026 · SGLang 0.5.10.post1 + Qwen/Qwen3.5-9B, 210 runs)
source scripts/gpu/env_modern.sh
python3 -m unittest tests/test_stage4.py -v
bash scripts/gpu/run_stage4.sh probe &amp;&amp; bash scripts/gpu/run_stage4.sh stage4b --skip-existing &amp;&amp; bash scripts/gpu/run_stage4.sh stage4c --repeats 3 --skip-existing
python3 scripts/analysis/plot_stage4.py &amp;&amp; python3 scripts/analysis/build_final_html_report.py</code></pre>
</section>

</main>

<footer>
  CSCI5540 Machine Learning Systems (CUHK Fall 2026) · Group 7 · Self-Contained Offline Report · Built Directly from 421 Real A100 80GB Measurements
</footer>

<script>
const DATA = __REPORT_DATA_JSON__;

function esc(s) { return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
function fmtNum(v, d = 1, suf = "") { return v == null ? "n/a" : Number(v).toFixed(d) + suf; }

function setAnalysis(id, readTxt, whyTxt, conclTxt, cls = "") {
  const el = document.getElementById(id);
  el.className = "analysis-box" + (cls ? " " + cls : "");
  el.innerHTML = `
    <div class="analysis-col"><h5>📊 Chart Analysis (What We See)</h5><p>${readTxt}</p></div>
    <div class="analysis-col"><h5>🔬 Root Cause (Why It Happens)</h5><p>${whyTxt}</p></div>
    <div class="analysis-col"><h5>💡 Conclusion (Takeaway)</h5><p>${conclTxt}</p></div>
  `;
}

function renderHBarSVG(items, opts = {}) {
  const width = opts.width || 560, labelW = opts.labelW || 162, rightPad = opts.rightPad || 145;
  const barH = opts.barH || 18, rowGap = opts.rowGap || 30;
  const maxVal = opts.maxVal || Math.max(...items.map(d => Math.max(d.value || 0, d.marker || 0, d.refLine || 0)), 1);
  const axisW = width - labelW - rightPad;
  let y = 14, body = "";
  if (opts.band) {
    const x1 = labelW + axisW * (opts.band[0] / maxVal), x2 = labelW + axisW * (opts.band[1] / maxVal);
    body += `<rect x="${x1.toFixed(1)}" y="6" width="${(x2 - x1).toFixed(1)}" height="${items.length * rowGap + 12}" fill="#dcfce7" opacity="0.55"/>`;
    body += `<text x="${((x1+x2)/2).toFixed(1)}" y="18" text-anchor="middle" font-size="10" font-weight="700" fill="#15803d">${esc(opts.bandLabel || "")}</text>`;
    y += 14;
  }
  for (const it of items) {
    if (it.divider) {
      y += 6;
      body += `<line x1="8" y1="${y}" x2="${width-8}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="4 3"/>`;
      body += `<text x="10" y="${y+14}" font-size="10.2" font-weight="700" fill="#64748b">${esc(it.divider)}</text>`;
      y += 22; continue;
    }
    const val = Math.max(0, it.value || 0), len = axisW * (Math.min(maxVal, val) / maxVal);
    body += `<text x="6" y="${y + barH - 4}" font-size="11.2" fill="#1e293b" font-weight="${it.bold ? 700 : 500}">${esc(it.label)}</text>`;
    body += `<rect x="${labelW}" y="${y}" width="${axisW}" height="${barH}" rx="4" fill="#f1f5f9"/>`;
    if (it.marker != null) {
      const mlen = axisW * (Math.min(maxVal, it.marker) / maxVal);
      body += `<rect x="${labelW}" y="${y + 4}" width="${mlen.toFixed(1)}" height="${barH - 8}" rx="3" fill="${it.markerColor || '#cbd5e1'}" opacity="0.75"/>`;
    }
    body += `<rect x="${labelW}" y="${y}" width="${Math.max(val > 0 ? 2 : 0, len).toFixed(1)}" height="${barH}" rx="4" fill="${it.color || '#1d4ed8'}"/>`;
    if (it.refLine != null) {
      const rx = labelW + axisW * (Math.min(maxVal, it.refLine) / maxVal);
      body += `<line x1="${rx.toFixed(1)}" y1="${y - 2}" x2="${rx.toFixed(1)}" y2="${y + barH + 2}" stroke="#0f172a" stroke-width="2" stroke-dasharray="3 2"/>`;
    }
    const textX = labelW + Math.max(len, it.marker ? axisW * (Math.min(maxVal, it.marker) / maxVal) : 0) + 7;
    body += `<text x="${Math.min(textX, labelW + axisW + 8).toFixed(1)}" y="${y + barH - 4}" font-size="10.6" font-weight="600" fill="#334155">${esc(it.anno || "")}</text>`;
    y += rowGap;
  }
  return `<svg viewBox="0 0 ${width} ${y + 10}" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
}

// ---------------- ACT 1 ----------------
function renderStage1(par) {
  const subset = DATA.stage1.filter(d => d.parallel === par);
  const paperCtx = par === 64
    ? [{ label: "Paper Fig. 5 (cross-sys)", value: 6.4, color: "#94a3b8", anno: "up to 6.4× (ctx)" },
       { label: "Blog Fig. 1 (cross-sys)", value: 5.0, color: "#94a3b8", anno: "up to 5.0× (ctx)" }]
    : [{ label: "Paper Fig. 6 (cross-sys)", value: 3.7, color: "#94a3b8", anno: "up to 3.7× (ctx)" }];
  const spItems = subset.map(d => ({
    label: `${d.short_label} (p=${d.parallel})`, value: d.speedup,
    color: "#d97706", bold: true, anno: `${d.speedup.toFixed(2)}× adapted`,
  }));
  spItems.push({ divider: "Published Cross-System Context (Separate Axis)" }, ...paperCtx);
  document.getElementById("s1-speedup-chart").innerHTML = renderHBarSVG(spItems, { labelW: 155, rightPad: 145 });
  document.getElementById("s1-hit-chart").innerHTML = renderHBarSVG(subset.map(d => ({
    label: `${d.short_label} (p=${d.parallel})`, value: d.on_hit_pct,
    color: "#15803d", bold: true, anno: `${d.on_hit_pct.toFixed(1)}% (off: 0%)`,
  })), { maxVal: 100, labelW: 140, rightPad: 135, band: [50, 99], bandLabel: "Paper Fig. 13 Range (50%–99%)" });
}
document.querySelectorAll("#s1-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s1-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); renderStage1(Number(btn.dataset.par));
  });
});

const S2_META = {
  cache_pressure_workset: [
    "Holding KV fixed at 12.8K tokens while growing distinct prefix groups <code>g=1 → 24</code> collapses hit rate from <strong>91.0% → 0.7%</strong> and p50 speedup from <strong>2.02× → 0.99×</strong>.",
    "Round-robin FCFS interleaving continuously inserts newer groups and LRU-evicts active prefixes before their next turn arrives.",
    "Isolates the primary 2024 bottleneck: <strong>capacity-induced single-pool LRU thrashing</strong> (passing the Stage 2 → 3 gate)."
  ],
  cache_pressure_capacity: [
    "At fixed <code>g=12</code>, expanding KV capacity from 12.8K → 16.1K (A10G equiv.) → 30.6K restores hit rate from <strong>18.9% → 35.0% → 84.6%</strong> (100% ceiling).",
    "Once 30.6K holds all 12 active prefix working sets simultaneously, LRU thrashing disappears completely.",
    "Confirms capacity eviction—not tokenizer mismatch—is the sole driver of the <code>g=12</code> cliff."
  ],
  tool_delay: [
    "Across <code>0s → 5s</code> tool pauses on 12.8K KV, hit rate stays capped at <strong>36.7%–46.5%</strong> (losing >40 pp vs. 87.6% theoretical).",
    "Idle sessions waiting on external tools are evicted by competing concurrent prefix groups.",
    "Realistic agent tool latency magnifies cache pressure and demands admission or tiered offloading."
  ],
  concurrency: [
    "On A10G-like 16.1K KV, scaling <code>c=1→16</code> lifts speedup to <strong>3.98×</strong>, but <strong><code>c=32</code> crashes with 32 failed requests</strong> while <code>reuse_off</code> completes cleanly.",
    "Unbounded concurrent admissions pin 16,042/16,075 KV slots (<code>ref_counter≥1, token usage=1.00</code>), leaving zero evictable leaves (<code>Decode OOM</code>).",
    "Exposes a critical v0.1.5 reliability hazard: <strong>unthrottled radix-pinning OOM</strong>."
  ],
  trajectory_turns: [
    "With ample 46.8K KV, single-turn bursts hit <strong>0%</strong>, whereas 4–8 turns achieve <strong>72.9%–85.6%</strong> reuse and <strong>6.83×–7.00×</strong> lower TTFT.",
    "Later turns reuse accumulated history already inserted into the radix tree.",
    "Long multi-turn trajectories maximize RadixAttention whenever working set fits in memory."
  ],
  prefix_length: [
    "16 simultaneous 1-turn arrivals sharing a 1K–3K prefix achieve only <strong>0.0%–12.3%</strong> hit despite 88.6%–92.0% theoretical overlap.",
    "Verified in <code>model_rpc.py:426</code>: SGLang v0.1.5 inserts prefixes only on <strong>request completion</strong>, so co-batched cold bursts miss each other.",
    "Reveals v0.1.5's <strong>insert-on-finish cold-burst stampede</strong>."
  ],
  arrival_rate: [
    "Under steady staggered arrivals (<code>2–8 sess/s</code>, 1.5 s delay) on 12.8K KV, hit rate plateaus at <strong>50.8%–54.4%</strong> (1.26×–2.10× speedup).",
    "Staggering eases bursts, but 12.8K still cannot house all concurrent active prefix groups.",
    "Even smooth production traffic loses ~35 pp of potential reuse under tight single-pool KV."
  ],
};
function renderStage2(sweep) {
  const items = DATA.stage2[sweep] || [], meta = S2_META[sweep] || ["","",""];
  setAnalysis("s2-analysis", meta[0], meta[1], meta[2], sweep === "concurrency" ? "red" : "blue");
  const ttftItems = [];
  for (const d of items) {
    ttftItems.push({ label: `${d.short} · off`, value: d.off_t50_mean, color: "#94a3b8", anno: `${d.off_t50_mean.toFixed(0)} ms` });
    ttftItems.push({
      label: `${d.short} · on`, value: d.on_t50_mean, color: d.on_errors > 0 ? "#dc2626" : "#d97706", bold: true,
      anno: `${d.on_t50_mean.toFixed(0)} ms (${d.speedup ? d.speedup.toFixed(2)+'×' : 'n/a'}${d.on_errors ? ', OOM!' : ''})`,
    });
  }
  document.getElementById("s2-ttft-chart").innerHTML = renderHBarSVG(ttftItems, { width: 585, labelW: 150, rightPad: 170, barH: 15, rowGap: 24 });
  document.getElementById("s2-hit-chart").innerHTML = renderHBarSVG(items.map(d => ({
    label: d.short, value: d.on_hit_mean, refLine: d.theo_hit_pct,
    color: d.on_hit_mean < 45 ? "#dc2626" : "#15803d", bold: true,
    anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct}%)`,
  })), { maxVal: 100, labelW: 135, rightPad: 150, barH: 20, rowGap: 34 });
  document.querySelector("#s2-table tbody").innerHTML = items.map(d => `
    <tr class="${d.on_errors > 0 ? 'warn-row' : ''}">
      <td><strong>${esc(d.short)}</strong></td><td class="num">${d.n}</td><td class="num">${d.kv_tokens.toLocaleString()}</td>
      <td class="num"><strong>${d.on_t50_mean.toFixed(0)}</strong></td><td class="num">${d.off_t50_mean.toFixed(0)}</td>
      <td class="num"><strong>${d.speedup ? d.speedup.toFixed(2) + "×" : "n/a"}</strong></td>
      <td class="num"><span class="badge ${d.on_hit_mean < 45 ? 'red' : 'green'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td>
      <td class="num">${d.on_rps.toFixed(2)} / ${d.off_rps.toFixed(2)}</td>
      <td class="num">${d.on_errors > 0 ? `<span class="badge red">${d.on_errors} OOM</span>` : '<span class="badge green">0</span>'}</td>
    </tr>`).join("");
}
document.querySelectorAll("#s2-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s2-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); renderStage2(btn.dataset.sweep);
  });
});

// ---------------- ACT 2 ----------------
const S3_META = {
  a10g_g12_m026: [
    "On A10G-budget 16.1K KV, direct <code>stock_lpm</code> crashes <strong>3/3 with OOM</strong>; <code>prefix_age</code> hits <strong>84.6% (100% ceiling)</strong>, slashes p50 <strong>13.0×</strong> vs. FCFS (4604→354 ms), and lifts RPS +37.8%.",
    "Capping in-flight admissions (c=5) prevents radix pinning, while warm-prefix grouping lets sibling turns finish before eviction.",
    "Zero-invasive front-end admission fully resolves 2024 thrashing and OOMs when sessions share prefixes.", "blue"
  ],
  workset_g12_m024: [
    "Under tight 12.8K KV, <code>stock_lpm</code> OOMs 2/3 runs; <code>prefix_age</code> lifts hit <strong>16.5% → 81.3%</strong>, cuts p50 <strong>11.2×</strong>, with 0 OOM (honest cost: p95 rises 5.79 s → 9.60 s).",
    "Deferring cold prefix groups preserves active groups in 12.8K KV at the cost of bounded tail waiting.",
    "Demonstrates the exact locality-vs.-fairness trade-off controlled by <code>age_cap_s</code>.", "blue"
  ],
  tool_delay_g8_m024: [
    "With staggered arrivals + 0.5 s delay, <code>stock_lpm</code> OOMs 1/3 runs; matched <code>prefix_age</code> beats FCFS by <strong>+37.4 pp hit</strong> (39.3%→76.7%), <strong>6.8× lower p50</strong>, and +23.9% RPS.",
    "While session A waits on a tool, sibling session B runs and refreshes the shared radix node at zero extra KV cost.",
    "Cross-session prefix sharing enables work-conserving admission to survive tool delays.", "blue"
  ],
  workset_g24_m024: [
    "With <strong>24 completely unique prefixes</strong>, <code>prefix_age</code> raises hit only <strong>0.7% → 8.8%</strong> (vs. 73.1% theo), leaves RPS flat (3.34 vs. 3.31), and degrades p95 +41% (9.47 s).",
    "Without sibling sessions, a work-conserving L1 proxy pulls cold sessions into open slots during the 0.5 s pause, evicting sleeping histories.",
    "<strong>Track A's hard boundary:</strong> pure-L1 reordering cannot rescue unique-prefix pauses—directly motivating Track B's L2 <code>HiCache</code>!", "red"
  ],
};
const COND_S3 = {
  reuse_off: { label: "Reuse Off (FCFS)", color: "#94a3b8" },
  reuse_on_stock_lpm: { label: "Stock LPM (Direct)", color: "#3b82f6" },
  reuse_on_fcfs_proxy: { label: "FCFS Proxy (Matched)", color: "#d97706" },
  reuse_on_prefix_age: { label: "Prefix-Age (Proposed)", color: "#15803d" },
};
function renderStage3(sc) {
  const rows = DATA.stage3.comparison[sc] || [], m = S3_META[sc];
  setAnalysis("s3-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s3-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_S3[d.condition].label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1",
    color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age",
    anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms${d.oom_runs ? ` (${d.oom_runs}/3 OOM)` : ''}`,
  })), { width: 605, labelW: 155, rightPad: 225, barH: 20, rowGap: 36 });
  document.getElementById("s3-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_S3[d.condition].label, value: d.hit_mean, refLine: d.theo_hit_pct,
    color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age",
    anno: `${d.hit_mean.toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s`,
  })), { maxVal: 100, labelW: 155, rightPad: 150, barH: 20, rowGap: 36 });
}
function renderStage3Ablation() {
  const abl = DATA.stage3.ablation;
  const W = 540, H = 240, padL = 52, padR = 24, padT = 20, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 17.5) * plotW, sy = y => padT + plotH - (y / 100) * plotH;
  let svg = "";
  for (let y = 0; y <= 100; y += 20) {
    svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  }
  for (let x = 0; x <= 16; x += 4) {
    svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/>`;
    svg += `<text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  }
  svg += `<text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">Max Queue Wait qmax (seconds — lower is fairer)</text>`;
  svg += `<text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">Cache Hit Rate (%)</text>`;
  const pts = abl.filter(d => !d.is_baseline);
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.4" points="${pts.map(d => `${sx(d.qmax_mean).toFixed(1)},${sy(d.hit_mean).toFixed(1)}`).join(" ")}"/>`;
  for (const d of abl) {
    const cx = sx(d.qmax_mean), cy = sy(d.hit_mean);
    const col = d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d");
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${d.label==='8s Cap'?6.5:5}" fill="${col}" stroke="#fff" stroke-width="2"/>`;
    const right = d.label === "15s Cap" || d.label === "No Cap";
    svg += `<text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.label==='15s Cap'?15:-8)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.hit_mean}%)</text>`;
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
    btn.classList.add("active"); renderStage3(btn.dataset.sc);
  });
});

// ---------------- ACT 3: TRACK B AXIS 1 ----------------
function renderStage4BAx1(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b;
  const c1t = document.getElementById("s4b1-c1-title"), c1s = document.getElementById("s4b1-c1-sub");
  const c2t = document.getElementById("s4b1-c2-title"), c2s = document.getElementById("s4b1-c2-sub");
  const c1 = document.getElementById("s4b1-chart1"), c2 = document.getElementById("s4b1-chart2");
  const thead = document.querySelector("#s4b1-table thead"), tbody = document.querySelector("#s4b1-table tbody");

  if (tab === "slot_thrashing") {
    const rows = s4b.slot_thrashing;
    c1t.textContent = "Achieved Hit Cliff vs. Theoretical Bound (With 79% KV Empty!)";
    c1s.textContent = "36 Mamba slots + 262K KV (8 GB), n=3 repeats.";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({
      label: `${d.label} (KV ${d.kv_max_pct}%)`, value: d.on_hit_mean, refLine: d.theo_hit_pct,
      color: d.on_hit_mean > 50 ? "#15803d" : (d.on_hit_mean > 15 ? "#d97706" : "#dc2626"), bold: true,
      anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct}%)`,
    })), { maxVal: 100, labelW: 135, rightPad: 150, barH: 22, rowGap: 36 });
    c2t.textContent = "p50 TTFT: Reuse Off vs. L1 MambaRadixCache (ms)";
    c2s.textContent = "At g=32, L1 cache (22.2 s) is slower than reuse_off (21.6 s) due to pure eviction overhead.";
    const tItems = [];
    for (const d of rows) {
      tItems.push({ label: `${d.label} · off`, value: d.off_p50_ms, color: "#94a3b8", anno: `${d.off_p50_ms.toFixed(0)} ms` });
      tItems.push({ label: `${d.label} · L1`, value: d.on_p50_ms, color: d.speedup > 2 ? "#0f766e" : "#dc2626", bold: true, anno: `${d.on_p50_ms.toFixed(0)} ms (${d.speedup.toFixed(2)}×)` });
    }
    c2.innerHTML = renderHBarSVG(tItems, { width: 585, labelW: 110, rightPad: 165, barH: 15, rowGap: 24 });
    setAnalysis("s4b1-analysis",
      "Even while Full-Attention KV usage peaks at only <strong>21% (79% empty!)</strong>, growing distinct prefix groups <code>g=4→32</code> collapses hit rate <strong>89.2% → 0.0%</strong> and speedup <strong>5.01× → 0.97×</strong>.",
      "Verified in <code>mamba_radix_cache.py:738-808</code>: exhausting the 36 Mamba slots calls <code>evict_mamba() → _evict_leaf_node()</code>, <strong>cascading eviction to all Full-Attention KV tokens</strong> on that branch.",
      "<strong>First 2026 hybrid-attention law:</strong> Bottlenecks shift from KV tokens to <strong>Mamba checkpoint slots</strong>—abundant free KV memory does not prevent thrashing!"
    );
    thead.innerHTML = `<tr><th>Prefix Groups</th><th class="num">n</th><th class="num">Hit / Theo</th><th class="num">L1 p50 (ms)</th><th class="num">Off p50 (ms)</th><th class="num">Speedup</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.on_hit_mean===0?'warn-row':''}"><td><strong>${d.label}</strong></td><td class="num">${d.n}</td><td class="num"><span class="badge ${d.on_hit_mean>50?'green':'red'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.on_p50_ms.toFixed(0)}</strong></td><td class="num">${d.off_p50_ms.toFixed(0)}</td><td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td><td class="num">${d.mamba_max_pct.toFixed(0)}% / <strong>${d.kv_max_pct.toFixed(0)}%</strong></td></tr>`).join("");

  } else if (tab === "mamba_ratio") {
    const rows = s4b.mamba_ratio;
    c1t.textContent = "Static Partitioning U-Curve (--mamba-full-memory-ratio)";
    c1s.textContent = "Fixed total GPU static memory mem=0.28 (L=8K, g=12, n=2); balanced peak at ratio=0.70.";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({
      label: d.label, value: d.hit_mean,
      color: d.ratio === 0.7 ? "#15803d" : (d.hit_mean === 0 ? "#dc2626" : "#0f766e"), bold: d.ratio === 0.7,
      anno: `${d.hit_mean.toFixed(1)}% · p50 ${(d.p50_ms/1000).toFixed(1)}s`,
    })), { maxVal: 25, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    c2t.textContent = "Dual-Pool Utilization: Peak KV (Blue) vs. Peak Mamba (Pink Extension)";
    c2s.textContent = "Only ratio=0.70 balances both pools at 65% / 65%; at ratio=0.08, 93% of KV sits idle!";
    c2.innerHTML = renderHBarSVG(rows.map(d => ({
      label: d.label, value: d.kv_max_pct, marker: d.mamba_max_pct, markerColor: "#fca5a5",
      color: d.ratio === 0.7 ? "#15803d" : "#2563eb", bold: d.ratio === 0.7,
      anno: `KV ${d.kv_max_pct.toFixed(0)}% · Mamba ${d.mamba_max_pct.toFixed(0)}%`,
    })), { maxVal: 100, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    setAnalysis("s4b1-analysis",
      "Hit rate follows a clean inverted-U: <code>0.08/0.20</code> starve at <strong>0.0%</strong> (29.1 s p50), <code>0.70</code> peaks at <strong>15.2%</strong> (14.8 s), and overshooting to <code>0.90</code> drops back to <strong>13.0%</strong>.",
      "Low ratios give only 6–15 Mamba slots (leaving 93% KV idle); high ratios starve Full-Attention KV tokens.",
      "Static partitioning cannot adapt to varying prompt depths—highlighting why hybrid serving needs workload-aware memory allocation."
    );
    thead.innerHTML = `<tr><th>Ratio</th><th class="num">Mamba Slots</th><th class="num">KV Pool</th><th class="num">max_run</th><th class="num">Hit %</th><th class="num">p50 (ms)</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.ratio===0.7?'highlight':''}"><td><strong>${d.ratio.toFixed(2)}</strong></td><td class="num">${d.mamba_slots}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num">${d.max_running}</td><td class="num"><strong>${d.hit_mean.toFixed(1)}%</strong></td><td class="num">${d.p50_ms.toFixed(0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");

  } else if (tab === "mixed_depth") {
    const rows = s4b.mixed_depth;
    c1t.textContent = "Deep-16K Agent p50 TTFT Spikes 3.84× Under 1K Noise (ms)";
    c1s.textContent = "8 deep 16K agents (4 turns) mixed with K=0, 16, 48, 96 shallow 1K one-shots (36 slots, n=3).";
    c1.innerHTML = renderHBarSVG(rows.map((d, i) => ({
      label: d.label, value: d.deep_p50_ms, color: i === 0 ? "#15803d" : "#dc2626", bold: true,
      anno: `${d.deep_p50_ms.toFixed(0)} ms (${d.deep_slowdown.toFixed(2)}×)`,
    })), { labelW: 140, rightPad: 155, barH: 22, rowGap: 36 });
    c2t.textContent = "Deep-16K Agent Cache Hit Rate Drop (%)";
    c2s.textContent = "Deep hit drops from 55.9% → 36.5% even though 60% of the KV pool stays unused.";
    c2.innerHTML = renderHBarSVG(rows.map((d, i) => ({
      label: d.label, value: d.deep_hit_pct, refLine: 74.4, color: i === 0 ? "#15803d" : "#d97706", bold: true,
      anno: `${d.deep_hit_pct.toFixed(1)}% (overall ${d.overall_hit_pct.toFixed(1)}%)`,
    })), { maxVal: 100, labelW: 140, rightPad: 165, barH: 22, rowGap: 36 });
    setAnalysis("s4b1-analysis",
      "Adding just <code>K=16</code> cheap 1K one-shots inflates deep-16K p50 TTFT from <strong>1,380 ms → 4,830 ms (3.50×)</strong>, reaching <strong>5,298 ms (3.84×)</strong> at <code>K=48</code>.",
      "Both a 1K one-shot and a 16K deep agent occupy the exact same <strong>48.1 MiB Mamba slot</strong>. Depth-blind LRU evicts 16× more prefill FLOPs per slot.",
      "<strong>Second 2026 hazard (Heterogeneous-Depth Unfairness):</strong> Standard LRU lets cheap shallow bursts thrash expensive deep-agent checkpoints."
    );
    thead.innerHTML = `<tr><th>1K Noise K</th><th class="num">n</th><th class="num">Deep Hit</th><th class="num">Deep p50 (ms)</th><th class="num">Slowdown</th><th class="num">Shallow p50</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map((d, i) => `<tr class="${i===0?'highlight':''}"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num"><strong>${d.deep_hit_pct.toFixed(1)}%</strong></td><td class="num"><strong>${d.deep_p50_ms.toFixed(0)}</strong></td><td class="num"><span class="badge ${i===0?'green':'red'}">${d.deep_slowdown.toFixed(2)}×</span></td><td class="num">${fmtNum(d.shallow_p50_ms, 0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");

  } else {
    const pRows = s4a.split_cliff, bRows = s4b.split_strategy;
    const pItems = [];
    for (const p of pRows) for (const s of p.siblings) pItems.push({
      label: `${p.strategy} · sib #${s.sibling}`, value: s.hit_pct,
      color: s.hit_pct > 50 ? "#15803d" : "#dc2626", bold: s.hit_pct > 50,
      anno: `${s.hit_pct.toFixed(1)}% (${s.ttft_ms.toFixed(0)}ms)`,
    });
    c1t.textContent = "Stage 4A: Sub-Chunk Split Cliff (L=4096 < 8192 Chunk)";
    c1s.textContent = "3 siblings sharing a 4096 prefix: no_buffer gets 0% forever; extra_buffer recovers 94.1%.";
    c1.innerHTML = renderHBarSVG(pItems, { maxVal: 100, labelW: 165, rightPad: 135, barH: 16, rowGap: 26 });
    c2t.textContent = "Stage 4B: Chunk-Aligned Branching (L=16384 = 2 × 8192 Chunk)";
    c2s.textContent = "Surprising rescue: chunked_prefill implicitly checkpoints 8K/16K, letting no_buffer beat extra_buffer!";
    c2.innerHTML = renderHBarSVG(bRows.map(d => ({
      label: d.label, value: d.hit_pct, refLine: d.theo_hit_pct,
      color: d.condition === "no_buffer" ? "#0f766e" : "#2563eb", bold: true,
      anno: `${d.hit_pct.toFixed(1)}% · p50 ${d.p50_ms.toFixed(0)}ms (M:${d.mamba_max_pct.toFixed(0)}%)`,
    })), { maxVal: 100, labelW: 155, rightPad: 190, barH: 20, rowGap: 36 });
    setAnalysis("s4b1-analysis",
      "At <code>L=4096</code>, <code>no_buffer</code> scores <strong>0% / 0% / 0%</strong> while <code>extra_buffer</code> recovers <strong>94.1%</strong>. Yet at <code>L=16384</code>, <code>no_buffer</code> hits <strong>84.8% (352 ms)</strong>—faster than <code>extra_buffer</code> (608 ms) at half the slot usage!",
      "<code>_split_node()</code> sets <code>mamba_value=None</code> because Mamba states cannot split; however, at chunk multiples (<code>2×8192</code>), <code>cache_unfinished_req()</code> implicitly checkpoints chunk boundaries.",
      "<strong>Source-level insight:</strong> <code>extra_buffer</code> is essential specifically for <strong>unaligned / sub-chunk</strong> tree forks, whereas chunk-aligned forks run leaner on <code>no_buffer</code>."
    );
    thead.innerHTML = `<tr><th>Branch Pattern (L=16384, B=8)</th><th>Strategy</th><th class="num">n</th><th class="num">Hit / Theo</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th class="num">Peak Mamba</th></tr>`;
    tbody.innerHTML = bRows.map(d => `<tr><td><strong>${esc(d.experiment_label)}</strong></td><td><code>${esc(d.condition)}</code></td><td class="num">${d.n}</td><td class="num"><span class="badge green">${d.hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.p50_ms.toFixed(0)}</strong></td><td class="num">${d.p95_ms.toFixed(0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}%</td></tr>`).join("");
  }
}
document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); renderStage4BAx1(btn.dataset.tab);
  });
});

// ---------------- ACT 4A: HICACHE ----------------
function renderStage4BAx2(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b;
  const c1t = document.getElementById("s4b2-c1-title"), c1s = document.getElementById("s4b2-c1-sub");
  const c2t = document.getElementById("s4b2-c2-title"), c2s = document.getElementById("s4b2-c2-sub");
  const c1 = document.getElementById("s4b2-chart1"), c2 = document.getElementById("s4b2-chart2");
  const thead = document.querySelector("#s4b2-table thead"), tbody = document.querySelector("#s4b2-table tbody");

  if (tab === "tool_delay") {
    const rows = s4b.tool_delay_tiers;
    c1t.textContent = "p50 TTFT Rescue: L1 Only (0% Hit) vs. L1+L2 HiCache (74.4% Full Ceiling)";
    c1s.textContent = "24 fully unique 16K sessions (zero sharing) × 4 turns across d=0.5s, 2.0s, 6.0s (n=3).";
    const tItems = [];
    for (const d of rows) {
      tItems.push({ label: `${d.label} · L1 Only`, value: d.l1_p50_ms, color: "#d97706", anno: `${(d.l1_p50_ms/1000).toFixed(1)}s (0% hit)` });
      tItems.push({ label: `${d.label} · HiCache`, value: d.hi_p50_ms, color: "#15803d", bold: true, anno: `${(d.hi_p50_ms/1000).toFixed(2)}s (${d.speedup_vs_l1.toFixed(1)}× faster!)` });
    }
    c1.innerHTML = renderHBarSVG(tItems, { width: 585, labelW: 135, rightPad: 175, barH: 18, rowGap: 29 });
    c2t.textContent = "End-to-End Throughput Surge (req/s)";
    c2s.textContent = "Throughput jumps 2.66×–3.26× across all three external tool-delay tiers.";
    const rItems = [];
    for (const d of rows) {
      rItems.push({ label: `${d.label} · L1 Only`, value: d.l1_rps, color: "#d97706", anno: `${d.l1_rps.toFixed(2)} req/s` });
      rItems.push({ label: `${d.label} · HiCache`, value: d.hi_rps, color: "#0f766e", bold: true, anno: `${d.hi_rps.toFixed(2)} req/s (${d.rps_gain_vs_l1.toFixed(2)}×)` });
    }
    c2.innerHTML = renderHBarSVG(rItems, { width: 585, labelW: 135, rightPad: 155, barH: 18, rowGap: 29 });
    setAnalysis("s4b2-analysis",
      "L1-only scores <strong>0.0% hit (25.5–29.8 s p50)</strong> across every delay; L2 HiCache hits <strong>74.4% (100% ceiling)</strong> everywhere, cutting p50 TTFT to <strong>2.27 s → 0.78 s → 0.56 s (13.1× → 36.0× → 45.2× faster!)</strong>.",
      "16× smaller Full-KV makes a complete 16K state (~560 MiB) reload over PCIe Gen4 ×16 from 503 GB Host DRAM in ~100 ms—14× faster than recompute (1,404 ms).",
      "<strong>Closes Track A's open problem:</strong> Hybrid compression + L2 Host DRAM offloading completely solves zero-sharing tool-delay thrashing!"
    );
    thead.innerHTML = `<tr><th>Tool Delay</th><th class="num">n</th><th class="num">Off p50 / RPS</th><th class="num">L1 Hit / p50</th><th class="num">HiCache Hit / p50 / RPS</th><th class="num">Gain (p50 / RPS)</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="highlight"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td><td class="num"><span class="badge red">0.0%</span> / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge green">${d.hi_hit_pct.toFixed(1)}%</span> / <strong>${d.hi_p50_ms.toFixed(0)}ms</strong> / <strong>${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(1)}× / ${d.rps_gain_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");

  } else {
    const rows = s4b.hicache_phase, curve = s4a.curve;
    const byKey = Object.fromEntries(rows.map(r => [r.experiment_name, r]));
    const cellHtml = (key) => {
      if (!key) return `<div class="phase-cell na">Exceeds 327K L1 KV @ c=12</div>`;
      const d = byKey[key];
      const cls = d.hi_hit_pct >= 60 ? "win" : (d.hi_hit_pct >= 30 ? "mid" : "cliff");
      const tag = d.hi_hit_pct >= 60 ? "HiCache Wins" : (d.hi_hit_pct >= 30 ? "Partial L2 Win" : "L2 Host-KV Cliff");
      return `<div class="phase-cell ${cls}"><div class="phase-big">${d.speedup_vs_l1.toFixed(2)}× p50 · ${d.hi_hit_pct.toFixed(1)}% Hit</div><div class="phase-sub">Hi ${(d.hi_p50_ms/1000).toFixed(1)}s vs L1 ${(d.l1_p50_ms/1000).toFixed(1)}s · <strong>${tag}</strong></div></div>`;
    };
    c1t.textContent = "2D (L, c) Phase Map: Green L2 Dominance → Red L2 Host-KV Cliff";
    c1s.textContent = "24 unique sessions (16 at 64K), 40 L1 Mamba slots + 819K L2 Host KV.";
    c1.innerHTML = `<div class="phase-grid"><div></div><div class="phase-hdr">c = 4</div><div class="phase-hdr">c = 12</div><div class="phase-row-lbl">4K</div>${cellHtml("L4k_c04_g24")}${cellHtml("L4k_c12_g24")}<div class="phase-row-lbl">16K</div>${cellHtml("L16k_c04_g24")}${cellHtml("L16k_c12_g24")}<div class="phase-row-lbl">32K</div>${cellHtml("L32k_c04_g24")}${cellHtml("L32k_c12_g24")}<div class="phase-row-lbl">64K*</div>${cellHtml("L64k_c04_g16")}${cellHtml(null)}</div>`;
    c2t.textContent = "Stage 4A Probe: Single-Request Recompute vs. L2 PCIe Reload (ms)";
    c2s.textContent = "From 4K to 64K, L2 reload scales from 8.0× up to 39.8× faster than recompute!";
    const pItems = [];
    for (const d of curve) {
      pItems.push({ label: `${d.label} · Recompute`, value: d.recompute_ms, color: "#94a3b8", anno: `${d.recompute_ms.toFixed(0)} ms` });
      pItems.push({ label: `${d.label} · L2 Reload`, value: d.l2_ms, color: "#0f766e", bold: true, anno: `${d.l2_ms.toFixed(0)} ms (${d.l2_speedup.toFixed(1)}×)` });
    }
    c2.innerHTML = renderHBarSVG(pItems, { width: 580, labelW: 130, rightPad: 155, barH: 15, rowGap: 24 });
    setAnalysis("s4b2-analysis",
      "At <code>4K/16K</code>, HiCache achieves <strong>100% ceiling (2.52×–4.28× p50)</strong>; at <strong><code>32K c=4</code> (1.4% hit)</strong> and <strong><code>64K</code> (0.0% hit)</strong>, gains vanish abruptly.",
      "24×32K active context (~792K tok) approaches the <code>819K</code> L2 Host-KV pool (64K = 1.05M > 819K), recreating LRU thrashing in Tier 2!",
      "<strong>HiCache has a second-tier capacity boundary:</strong> single-request reloads always beat recompute (39.8×), so operators must size Host DRAM for multi-tenant working sets."
    );
    thead.innerHTML = `<tr><th>(L, c) Cell</th><th class="num">Off p50 / RPS</th><th class="num">L1 Hit / p50</th><th class="num">HiCache Hit / Theo</th><th class="num">HiCache p50 / RPS</th><th class="num">Gain vs L1</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.hi_hit_pct>=60?'highlight':(d.hi_hit_pct<10?'warn-row':'')}"><td><strong>${esc(d.label)}</strong></td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td><td class="num">${d.l1_hit_pct.toFixed(1)}% / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge ${d.hi_hit_pct>=60?'green':(d.hi_hit_pct<10?'red':'amber')}">${d.hi_hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${(d.hi_p50_ms/1000).toFixed(1)}s / ${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  }
}
document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); renderStage4BAx2(btn.dataset.tab);
  });
});

// ---------------- ACT 4B: STAGE 4C ----------------
const S4C_META = {
  slot_thrash_g12: [
    "<code>hybrid_value_age_hicache</code> sweeps <strong>all three headline metrics</strong>: highest hit (<strong>87.0%</strong>), highest RPS (<strong>4.60 req/s</strong>), and lowest p95 (<strong>14.12 s</strong>, <strong>-27.1%</strong> vs. <code>stock_hicache</code>, <strong>-29.5%</strong> vs. <code>stock_l1</code>).",
    "Front-end pacing limits Mamba slot contention, L2 HiCache absorbs overflow, and <code>age_cap</code> prevents cold-session starvation.",
    "Under slot thrashing, <strong>age-capped front-end pacing + L2 HiCache</strong> uniquely wins both peak throughput and lowest tail latency.", ""
  ],
  mixed_depth_1k_16k: [
    "<code>stock_l1_direct</code> protects deep 16K by starving shallow 1K to <strong>19.87 s p50 (p95=21.01 s)</strong>. <code>hybrid_value_age_hicache</code> keeps <strong>74.4% full deep hit</strong> (1.15 s) while achieving the <strong>lowest overall p95 (15.15 s, -13.1%)</strong> and cutting shallow p50 to 13.60 s.",
    "Greedy engine <code>lpm</code> continuously prioritizes long 16K prefix matches, starving 1K requests; age-capping guarantees bounded shallow wait.",
    "Resolves heterogeneous mixed-depth unfairness without sacrificing deep-agent prefix reuse.", ""
  ],
  hicache_unique_g24: [
    "<code>stock_l1_direct</code> achieves 1.47 s p50 at a brutal <strong>49.09 s p95 starvation penalty</strong>. <code>hybrid_value_age_hicache</code> hits <strong>74.4% ceiling</strong>, top RPS (<strong>1.94 req/s</strong>), and lowest <strong>p95 (29.08 s, -40.8% vs. stock_l1, -11.3% vs. stock_hicache)</strong>.",
    "Modern SGLang eliminates OOMs, but internal <code>lpm</code> still drains hot cohorts first; HiCache removes recompute while age-capping removes tail starvation.",
    "Crystallizes the <strong>2024→2026 role inversion</strong>: front-end admission shifts from OOM prevention to <strong>p95 tail-fairness pacing</strong>.", ""
  ],
  boundary_short_unique: [
    "On short <code>2K</code> unique prompts, <strong><code>stock_hicache_direct</code> wins cleanly</strong> (48.6% hit, 1.50 s p50, 5.49 s p95, 5.22 req/s); front-end queueing degrades p50 (2.57 s) and p95 (6.54 s).",
    "Short prompts compute and reload quickly (~64 MiB), causing minimal engine starvation, so front-end queueing adds pure wait overhead.",
    "<strong>Honest negative boundary:</strong> production gateways should route by prompt depth—gate long/stressed workloads, bypass short 2K prompts!", "red"
  ],
};
const COND_4C = {
  reuse_off: { label: "Reuse Off", color: "#94a3b8" },
  fcfs_proxy_l1: { label: "FCFS Proxy (L1)", color: "#d97706" },
  prefix_age_l1: { label: "Prefix-Age (L1)", color: "#8b5cf6" },
  hybrid_value_age_l1: { label: "HybridVal (L1)", color: "#15803d" },
  stock_l1_direct: { label: "Stock L1 (Direct)", color: "#3b82f6" },
  stock_hicache_direct: { label: "Stock HiCache", color: "#0284c7" },
  hybrid_value_age_hicache: { label: "HybridVal+HiCache", color: "#0f766e" },
};
function renderStage4C(sc) {
  const rows = DATA.stage4c.comparison[sc] || [], m = S4C_META[sc];
  setAnalysis("s4c-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s4c-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_4C[d.condition].label, value: d.p50_mean, marker: d.p95_mean,
    markerColor: d.condition === "stock_l1_direct" && sc !== "boundary_short_unique" ? "#fca5a5" : "#cbd5e1",
    color: COND_4C[d.condition].color,
    bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"),
    anno: `p50 ${(d.p50_mean/1000).toFixed(2)}s · p95 ${(d.p95_mean/1000).toFixed(2)}s`,
  })), { width: 615, labelW: 145, rightPad: 195, barH: 18, rowGap: 32 });
  document.getElementById("s4c-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({
    label: COND_4C[d.condition].label, value: sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean,
    refLine: sc === "mixed_depth_1k_16k" ? 74.4 : d.theo_hit_pct, color: COND_4C[d.condition].color,
    bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"),
    anno: `${(sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean).toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s`,
  })), { maxVal: 100, labelW: 145, rightPad: 155, barH: 18, rowGap: 32 });
  const thead = document.querySelector("#s4c-table thead"), tbody = document.querySelector("#s4c-table tbody");
  const win = sc === "boundary_short_unique" ? "stock_hicache_direct" : "hybrid_value_age_hicache";
  if (sc === "mixed_depth_1k_16k") {
    thead.innerHTML = `<tr><th>Policy</th><th class="num">Overall Hit</th><th class="num">Deep-16K Hit</th><th class="num">Deep p50</th><th class="num">Shal p50</th><th class="num">Overall p50 / p95</th><th class="num">RPS</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num">${d.hit_mean.toFixed(1)}%</td><td class="num"><span class="badge ${d.deep_hit_mean>70?'green':'amber'}">${d.deep_hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.deep_p50_mean.toFixed(0)}ms</strong></td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td><td class="num">${d.p50_mean.toFixed(0)} / <strong>${d.p95_mean.toFixed(0)}ms</strong></td><td class="num">${d.rps_mean.toFixed(2)}</td></tr>`).join("");
  } else {
    thead.innerHTML = `<tr><th>Policy</th><th class="num">Hit % (Theo ${rows[0].theo_hit_pct}%)</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th class="num">Max Wait</th><th class="num">RPS</th><th class="num">Err</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num"><span class="badge ${d.hit_mean>=rows[0].theo_hit_pct*0.9?'green':(d.hit_mean<25?'red':'amber')}">${d.hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.p50_mean.toFixed(0)}</strong></td><td class="num"><strong>${d.p95_mean.toFixed(0)}</strong></td><td class="num">${d.qmax_mean.toFixed(2)}s</td><td class="num"><strong>${d.rps_mean.toFixed(2)}</strong></td><td class="num"><span class="badge green">${d.errors}</span></td></tr>`).join("");
  }
}
function renderStage4CAblation() {
  const abl = DATA.stage4c.ablation;
  const W = 540, H = 240, padL = 52, padR = 24, padT = 22, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 48.0) * plotW, sy = y => padT + plotH - (y / 85.0) * plotH;
  let svg = "";
  for (let y = 0; y <= 80; y += 20) {
    svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  }
  for (let x = 0; x <= 45; x += 10) {
    svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/>`;
    svg += `<text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  }
  svg += `<line x1="${padL}" y1="${sy(74.4).toFixed(1)}" x2="${W-padR}" y2="${sy(74.4).toFixed(1)}" stroke="#0f766e" stroke-width="1.8" stroke-dasharray="5 3"/>`;
  svg += `<text x="${W-padR-4}" y="${sy(74.4)-6}" text-anchor="end" font-size="10" font-weight="700" fill="#0f766e">L2 HiCache Reference (74.4% Deep Hit, 15.1s p95)</text>`;
  svg += `<text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">Max Queue Wait qmax (seconds — lower is fairer)</text>`;
  svg += `<text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">Deep-16K Hit Rate (%)</text>`;
  for (const d of abl) {
    const cx = sx(d.qmax_mean), cy = sy(d.deep_hit_mean);
    const col = d.condition === "hybrid_value_age_capinf" ? "#dc2626" : (d.is_baseline ? "#d97706" : (d.condition === "hybrid_value_age_cap8p0" ? "#1d4ed8" : "#15803d"));
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="2"/>`;
    if (d.condition === "hybrid_value_age_capinf" || d.condition === "hybrid_value_age_cap8p0" || d.condition === "hybrid_value_age_cap15p0") {
      const right = d.condition === "hybrid_value_age_capinf";
      svg += `<text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.condition==='hybrid_value_age_cap15p0'?14:-7)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.deep_hit_mean}%)</text>`;
    }
  }
  svg += `<text x="${sx(18.2)+8}" y="${sy(37.6)+14}" font-size="9.5" fill="#475569">Cluster: FCFS / 2s / 5s / 8s (36.5–37.6%)</text>`;
  document.getElementById("s4c-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
  document.querySelector("#s4c-abl-table tbody").innerHTML = abl.map(d => `
    <tr class="${d.condition==='hybrid_value_age_capinf'?'warn-row':''}">
      <td><strong>${esc(d.label)}</strong></td><td class="num">${d.deep_hit_mean.toFixed(1)}%</td>
      <td class="num">${d.deep_p50_mean.toFixed(0)}ms</td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td>
      <td class="num">${(d.p95_mean/1000).toFixed(1)}s</td><td class="num">${d.qmax_mean.toFixed(1)}s</td>
    </tr>`).join("");
}
document.querySelectorAll("#s4c-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s4c-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); renderStage4C(btn.dataset.sc);
  });
});

// ---------------- RAW EXPLORER ----------------
function renderRawTable() {
  const st = document.getElementById("raw-stage").value;
  const q = document.getElementById("raw-search").value.trim().toLowerCase();
  const filtered = DATA.raw.filter(r => {
    if (st !== "all" && String(r.stage) !== st) return false;
    if (!q) return true;
    return r.run_id.toLowerCase().includes(q) || r.group.toLowerCase().includes(q) ||
           r.condition.toLowerCase().includes(q) || r.pool.toLowerCase().includes(q) ||
           r.status.toLowerCase().includes(q);
  });
  document.getElementById("raw-count").textContent = `Showing ${filtered.length} / ${DATA.raw.length} real rows`;
  document.querySelector("#raw-table tbody").innerHTML = filtered.map(r => `
    <tr>
      <td><span class="badge ${String(r.stage).startsWith('4')?'teal':'blue'}">S${esc(r.stage)}</span></td>
      <td><code>${esc(r.run_id)}</code></td><td>${esc(r.group)}</td><td><code>${esc(r.condition)}</code></td>
      <td style="font-size:0.79rem;white-space:nowrap">${esc(r.pool)}</td>
      <td style="font-size:0.79rem">${esc(r.metric_main)}</td>
      <td class="num">${r.hit_pct != null ? r.hit_pct.toFixed(1) + "%" : "n/a"}</td>
      <td class="num">${r.errors > 0 ? `<span class="badge red">${r.errors}</span>` : "0"}</td>
      <td><span class="badge ${r.status.startsWith('warn')?'red':(r.status==='adapted'?'amber':(r.status==='probe'?'purple':'green'))}">${esc(r.status)}</span></td>
    </tr>`).join("");
}
document.getElementById("raw-stage").addEventListener("change", renderRawTable);
document.getElementById("raw-search").addEventListener("input", renderRawTable);

renderStage1(64);
renderStage2("cache_pressure_workset");
renderStage3("a10g_g12_m026");
renderStage3Ablation();
renderStage4BAx1("slot_thrashing");
renderStage4BAx2("tool_delay");
renderStage4C("slot_thrash_g12");
renderStage4CAblation();
renderRawTable();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CHINESE TEMPLATE -> report/final_report_cn.html
# ---------------------------------------------------------------------------

HTML_TEMPLATE_CN = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CSCI5540 项目全景与双时代实验故事线 — 2024 纯 Transformer vs. 2026 混合注意力前缀缓存</title>
<style>__SHARED_CSS__</style>
</head>
<body>

<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">CSCI5540 Group 7 · <span>双时代前缀缓存实证研究 (2024 → 2026)</span></div>
    <div class="navlinks">
      <a href="#quickstart">3分钟速览</a>
      <a href="#act1">第1幕·2024基线</a>
      <a href="#act2">第2幕·解法与死局</a>
      <a href="#act3" class="hi">第3幕·2026三大陷阱</a>
      <a href="#act4" class="hi">第4幕·HiCache破局与反转</a>
      <a href="#act5">第5幕·边界与答辩速查</a>
      <a href="#explorer">原始数据 (421)</a>
      <a href="final_report.html" class="lang-btn">English</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">CSCI5540 Machine Learning Systems · CUHK Fall 2026 · 团队对齐与实验成果展示页</div>
    <h1>从纯 Transformer KV 复用到混合注意力分层前缀缓存：<br/>两代 Agentic LLM Serving 的实证对比与调度优化</h1>
    <p class="hero-sub">
      本页面面向团队成员与课程评审设计：<strong>先用 3 分钟讲清课题目的、工作全景与核心结论</strong>，再沿着 <strong>5 幕故事线</strong>，用全部 <strong>421 次真实 NVIDIA A100 80GB 实测图表</strong>（零插值、零伪造）逐层解析数据、还原源码根因、导出结论。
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
        <div class="kpi-val">421 次真实 GPU 实测</div>
        <div class="kpi-lbl">Track A (2024 基线 211 次) + Track B (2026 混合架构 210 次 · 0 报错)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">16× KV 缩小 · 新瓶颈</div>
        <div class="kpi-lbl">Qwen3.5 KV 仅 32 KiB/tok，但 79% KV 空闲时 Mamba 槽位仍可致命中归 0%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">45.2× 攻克旧死局</div>
        <div class="kpi-lbl">L2 HiCache 将 Track A 无解的 g=24 唯一前缀提速 45.2×（0% → 74.4% 满额命中）</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">p95 尾延迟最高降 40.8%</div>
        <div class="kpi-lbl">HybridVal+HiCache 在全部 3 个高压场景拿全场最低 p95，并明确短 2K 负向边界</div>
      </div>
    </div>
  </div>
</header>

<main>

<!-- 01 QUICK START FOR TEAMMATES -->
<section id="quickstart" class="act-s">
  <h2><span class="sec-tag purple">3 分钟队友速览</span> 这个 Project 的目的、做了什么、核心结论是什么？</h2>
  <p class="sec-desc">
    在看具体图表之前，请先用下面三张卡片建立全局直觉：<strong>我们为什么要做两代对比（Track A + Track B）？每一步解决了什么？最终得出哪 4 条结论？</strong>
  </p>

  <div class="brief-grid">
    <div class="brief-card blue">
      <h4>1. 课题目的（Why Do We Do This?）</h4>
      <p>多轮 LLM Agent 每轮都要重复发送超长系统提示词、工具定义与历史对话，<strong>前缀缓存（Prefix Caching）</strong>是降低首字延迟（TTFT）的生命线。</p>
      <p>但 2024→2026 间发生了架构巨变：模型从<strong>纯 Transformer</strong>（如 Llama-2）转向<strong>混合线性/全注意力</strong>（如 Qwen3.5-9B），引擎从<strong>单层 GPU RadixTree</strong> 演化为<strong>双池 MambaRadixCache + 主机内存 L2 HiCache</strong>。</p>
      <p><strong>我们的目标：</strong>在同一张 A100 上开展两代架构纵向实证——检验 2024 年的瓶颈认知与调度方案在 2026 架构下<strong>哪些依然成立、哪些失效、哪些彻底反转</strong>。</p>
    </div>
    <div class="brief-card teal">
      <h4>2. 一句话直觉比喻（读懂后续所有实验的钥匙）</h4>
      <ul>
        <li><strong>2024 纯 Transformer（Llama-2-7B）：</strong>KV Cache 像<strong>“活页书”</strong>（<code>512 KiB/tok</code>），显存吃紧，但任意 token 位置都可自由拆页复用。</li>
        <li><strong>2026 混合架构（Qwen3.5-9B, 3:1 DeltaNet+Full）：</strong>Full-KV 缩小 <strong>16 倍</strong>（<code>32 KiB/tok</code>），但线性注意力必须保存固定大小的<strong>“游戏存档球”</strong>（1 个 Mamba Slot = <code>48.1 MiB</code> = 1,539 个 KV token）。</li>
        <li><strong>结果：</strong>存档球<strong>不可切分</strong>、<strong>槽位有限</strong>，哪怕书架（KV 池）还空着 79%，存档槽满了照样删档归零！而变小 16 倍的状态让走 PCIe 存到主机内存（L2 HiCache）成了降维打击。</li>
      </ul>
    </div>
    <div class="brief-card amber">
      <h4>3. 我们做了什么（What We Built &amp; Measured）</h4>
      <ul>
        <li><strong>Track A（2024 基线 · 211 次实测）：</strong>严格固定 <code>SGLang v0.1.5</code> + <code>Llama-2-7B</code>，完成 Stage 1 复现（48）、Stage 2 7-维度 Agent 诊断（100）、Stage 3 年龄封顶前端调度与消融（63）。</li>
        <li><strong>Track B（2026 扩展 · 210 次实测）：</strong>完全隔离的现代 <code>SGLang 0.5.10.post1</code> + <code>Qwen3.5-9B</code>，完成 Stage 4A 硬件微探针（6）、Stage 4B 双池/混合深度/分叉/HiCache 相图诊断（102）、Stage 4C 7-基线协同评测与消融（102）。</li>
        <li><strong>工程严谨性：</strong>真实 tokenizer 精确前缀校验、端到端计入代理排队、28/28 单元测试通过、所有负向边界诚实公开。</li>
      </ul>
    </div>
  </div>

  <div class="chart-card" style="margin: 14px 0 18px;">
    <div class="chart-title">五幕实验故事线全景图（从 Track A 的“未解死局”自然引出 Track B 的“范式反转”）</div>
    <div class="chart-sub">汇报 PPT（<code>report/main.tex</code>）与本页面采用完全一致的 5 幕推进逻辑。</div>
    <svg viewBox="0 0 1120 190" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
      </defs>
      <rect x="8" y="18" width="202" height="148" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="20" y="39" font-size="11.5" font-weight="800" fill="#1d4ed8">第 1 幕 · 2024 基线</text>
      <text x="20" y="57" font-size="10.5" font-weight="700" fill="#334155">Track A Stage 1–2 (148)</text>
      <text x="20" y="78" font-size="10.5" fill="#1e293b">• 复现命中 60–98%</text>
      <text x="20" y="96" font-size="10.5" fill="#1e293b">• 单池 KV 断崖 91→0.7%</text>
      <text x="20" y="114" font-size="10.5" fill="#b91c1c">• 未限流 OOM 崩溃</text>
      <text x="20" y="150" font-size="10" font-weight="700" fill="#1d4ed8">→ 定位单池 LRU 抖动</text>
      <line x1="210" y1="92" x2="232" y2="92" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="236" y="18" width="202" height="148" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="248" y="39" font-size="11.5" font-weight="800" fill="#1d4ed8">第 2 幕 · 解法与死局</text>
      <text x="248" y="57" font-size="10.5" font-weight="700" fill="#334155">Track A Stage 3 (63)</text>
      <text x="248" y="78" font-size="10.5" fill="#15803d">• 共享前缀 84.6% / 13×</text>
      <text x="248" y="96" font-size="10.5" fill="#15803d">• 0 OOM (stock 8/12)</text>
      <text x="248" y="114" font-size="10.5" font-weight="700" fill="#b91c1c">• 死局: g=24 仅 8.8%</text>
      <text x="248" y="150" font-size="10" font-weight="700" fill="#b45309">→ 转折：进入 2026 架构</text>
      <line x1="438" y1="92" x2="460" y2="92" stroke="#b45309" stroke-width="2.2" marker-end="url(#arr)"/>

      <rect x="464" y="18" width="208" height="148" rx="10" fill="#f0fdfa" stroke="#0f766e" stroke-width="2"/>
      <text x="476" y="39" font-size="11.5" font-weight="800" fill="#0f766e">第 3 幕 · 2026 三陷阱</text>
      <text x="476" y="57" font-size="10.5" font-weight="700" fill="#334155">Stage 4A + 4B 轴1 (60)</text>
      <text x="476" y="78" font-size="10.5" fill="#1e293b">• KV省16× 但槽位48.1M</text>
      <text x="476" y="96" font-size="10.5" fill="#b91c1c">• 79% KV空仍崩至 0%</text>
      <text x="476" y="114" font-size="10.5" fill="#b91c1c">• 1K噪声拖慢16K 3.84×</text>
      <text x="476" y="132" font-size="10.5" fill="#1e293b">• 4K分叉0% vs 16K救活</text>
      <text x="476" y="152" font-size="10" font-weight="700" fill="#0f766e">→ 瓶颈迁至 Mamba 槽位</text>
      <line x1="672" y1="92" x2="694" y2="92" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="698" y="18" width="208" height="148" rx="10" fill="#f0fdf4" stroke="#15803d" stroke-width="2"/>
      <text x="710" y="39" font-size="11.5" font-weight="800" fill="#15803d">第 4 幕 · 破局与反转</text>
      <text x="710" y="57" font-size="10.5" font-weight="700" fill="#334155">Stage 4B 轴2 + 4C (150)</text>
      <text x="710" y="78" font-size="10.5" font-weight="700" fill="#15803d">• HiCache 45.2× 破 g=24</text>
      <text x="710" y="96" font-size="10.5" fill="#1e293b">• 32K/64K 现 L2 悬崖</text>
      <text x="710" y="114" font-size="10.5" fill="#b91c1c">• Stock L1 0 OOM但49s p95</text>
      <text x="710" y="132" font-size="10.5" font-weight="700" fill="#15803d">• 协同调度降 p95 11–41%</text>
      <text x="710" y="152" font-size="10" font-weight="700" fill="#15803d">→ 调度从防OOM转向保p95</text>
      <line x1="906" y1="92" x2="928" y2="92" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="932" y="18" width="180" height="148" rx="10" fill="#faf5ff" stroke="#6d28d9" stroke-width="2"/>
      <text x="944" y="39" font-size="11.5" font-weight="800" fill="#6d28d9">第 5 幕 · 边界与启示</text>
      <text x="944" y="57" font-size="10.5" font-weight="700" fill="#334155">两代范式对照矩阵</text>
      <text x="944" y="78" font-size="10.5" fill="#1e293b">• 诚实边界: 2K 短文本</text>
      <text x="944" y="96" font-size="10.5" fill="#1e293b">• 纯 L1 no_cap 失效</text>
      <text x="944" y="114" font-size="10.5" fill="#1e293b">• 421 行原始数据可查</text>
      <text x="944" y="150" font-size="10" font-weight="700" fill="#6d28d9">→ 生产级系统选型指南</text>
    </svg>
  </div>

  <h3>四个核心结论速览（对应 Proposal v2.0 的 RQ1–RQ4）</h3>
  <div class="rq-grid">
    <div class="rq-card">
      <div class="rq-num">RQ1 · 2024 纯 Transformer 基线</div>
      <h4>单池 KV 抖动与 OOM 是主矛盾</h4>
      <p>复现 RadixAttention 60.4%–98.1% 命中率；发现紧缩 KV 下命中率 <strong>91.0%→0.7%</strong> 且 <code>stock_lpm</code> 崩溃 <strong>8/12</strong>；前端 <code>prefix_age</code> 救活共享前缀（84.6% / 13×），但在无共享 <code>g=24</code> 撞墙（8.8%）。</p>
    </div>
    <div class="rq-card teal">
      <div class="rq-num">RQ2 · 2026 混合架构双池诊断</div>
      <h4>瓶颈迁至 Mamba 槽位与深度盲区</h4>
      <p>Qwen3.5 KV 缩小 <strong>16×</strong>，但 36 个 Mamba 槽位满载会级联驱逐整条分支（<strong>79% KV 空闲照样 0% 命中</strong>）；1K 噪声拖慢 16K 深度 Agent <strong>3.84×</strong>；小于 chunk 的 4K 分叉在 <code>no_buffer</code> 下永久 0% 命中。</p>
    </div>
    <div class="rq-card teal">
      <div class="rq-num">RQ3 · L1 vs L2 HiCache vs 重算</div>
      <h4>16× 压缩让 PCIe 卸载逆袭 45.2×</h4>
      <p>主机内存 <code>HiCache</code> 重载 16K–64K 仅需 <strong>100–171ms</strong>（快 14×–39.8×），一举打穿 Track A 无解的 <code>g=24</code> 死局（<strong>0% → 74.4%，p50 快 45.2×</strong>），但在 <code>32K/64K</code> 撑爆 L2 主机池后重现二阶断崖。</p>
    </div>
    <div class="rq-card teal">
      <div class="rq-num">RQ4 · 2024→2026 调度器反转</div>
      <h4>引擎 0 OOM 但饿死 p95；分层协同取胜</h4>
      <p>现代 <code>stock_l1</code> 不再 OOM，但会造成 <strong>49.1s 极端 p95 饥饿</strong>。<code>hybrid_value_age + HiCache</code> 在全部 3 个高压场景拿全场最低 p95（<strong>-11% 到 -41%</strong>），而在短 2K 场景诚实让位于直连 <code>stock_hicache</code>。</p>
    </div>
  </div>
</section>

<!-- ACT 1 CN -->
<section id="act1" class="act-a">
  <h2><span class="sec-tag">第 1 幕 · 2024 基线</span> Track A Stage 1–2：纯 Transformer 复现与单池 KV 瓶颈（148 Runs）</h2>
  <p class="sec-desc">起点：在严格固定的 <code>SGLang v0.1.5</code>（<code>501f9444</code>）+ FP16 <code>Llama-2-7B-Chat</code> 上，先验证 RadixAttention 论文规律（Stage 1, 48 runs），再施加多轮 Agent 与紧缩 KV 预算压力定位真实瓶颈（Stage 2, 100 runs）。</p>
  <h3>1.1 Stage 1 复现数据图表（48 Runs · 诚实标注 Adapted）</h3>
  <div class="tabs" id="s1-tabs">
    <button class="tab-btn active" data-par="64">高并发吞吐模式 (--parallel 64)</button>
    <button class="tab-btn" data-par="1">单并发延迟模式 (--parallel 1)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">实测加速比（Reuse On vs. Off）与论文跨系统参考线</div><div class="chart-sub">橙色 = 本机单引擎 on/off 实测（adapted）；灰色 = 论文跨系统参考（独立口径）。</div><div id="s1-speedup-chart"></div></div>
    <div class="chart-card"><div class="chart-title">实测 RadixCache 命中率 vs. 论文 Fig. 13 区间（50%–99%）</div><div class="chart-sub">所有 24 组 <code>reuse_off</code> 命中率均为 0.00%，Accuracy 误差 ≤ 0.005。</div><div id="s1-hit-chart"></div></div>
  </div>
  <div class="analysis-box blue">
    <div class="analysis-col"><h5>📊 数据解析（图里看什么）</h5><p>Prefill 占比高的 Few-Shot 任务获得巨大加速（<strong>MMLU 4.59×</strong>、<strong>HellaSwag 21.94×</strong>）；而多轮长对话（MT-Long）尽管缓存命中高达 <strong>74.4%</strong>，端到端加速仅 <strong>1.16×</strong>。</p></div>
    <div class="analysis-col"><h5>💡 导出结论（说明了什么）</h5><p>严格遵循 Amdahl 定律：长生成阶段（~30K decode tokens）主导耗时。且 A100 默认 119K KV 池在 Stage 1 中<strong>零淘汰</strong>，因此必须进入 Stage 2 模拟真实紧缩 KV 压力。</p></div>
  </div>
  <h3>1.2 Stage 2 多轮 Agent 诊断图表（100 Runs · 7 组控制变量扫描）</h3>
  <div class="tabs" id="s2-tabs">
    <button class="tab-btn active" data-sweep="cache_pressure_workset">工作集断崖 g=1→24 (n=3)</button>
    <button class="tab-btn" data-sweep="cache_pressure_capacity">KV 容量恢复断崖 (n=3)</button>
    <button class="tab-btn" data-sweep="tool_delay">工具调用延迟 (n=3)</button>
    <button class="tab-btn" data-sweep="concurrency">并发扩展与 OOM</button>
    <button class="tab-btn" data-sweep="trajectory_turns">对话轮数增长</button>
    <button class="tab-btn" data-sweep="prefix_length">冷突发惊群效应</button>
    <button class="tab-btn" data-sweep="arrival_rate">固定到达率</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">TTFT p50 首字延迟对比（ms，越低越好 · 含队列等待）</div><div class="chart-sub">灰条 = <code>reuse_off</code>；橙条 = <code>reuse_on_lpm</code>；红条 = 触发 OOM 崩溃。</div><div id="s2-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">实测命中率 vs. 无限缓存理论上限（黑色虚线）</div><div class="chart-sub">实测柱与虚线之间的落差，直接量化了 LRU 驱逐造成的复用损失。</div><div id="s2-hit-chart"></div></div>
  </div>
  <div id="s2-analysis" class="analysis-box blue"></div>
  <div class="table-wrap"><table id="s2-table"><thead><tr><th>配置</th><th class="num">n</th><th class="num">KV Pool</th><th class="num">On p50 (ms)</th><th class="num">Off p50 (ms)</th><th class="num">加速比</th><th class="num">命中 / 理论</th><th class="num">RPS On/Off</th><th class="num">错误</th></tr></thead><tbody></tbody></table></div>
</section>

<!-- ACT 2 CN -->
<section id="act2" class="act-a">
  <h2><span class="sec-tag">第 2 幕 · 2024 解法与转折死局</span> Track A Stage 3：年龄封顶前端调度与 <code>g=24</code> 边界（63 Runs）</h2>
  <p class="sec-desc">针对 Stage 2 确诊的“单池 LRU 抖动 + 未限流 OOM”，我们在引擎外设计了零侵入的 <code>Prefix-Age</code> 前端准入代理（限制并发防 OOM + 热前缀聚合保命中 + <code>age_cap_s</code> 防饥饿）。<strong>点击第四个标签页可看到推动我们进入 Track B 的关键转折点。</strong></p>
  <div class="tabs" id="s3-tabs">
    <button class="tab-btn active" data-sc="a10g_g12_m026">A10G 预算 (g=12, 16.1K KV)</button>
    <button class="tab-btn" data-sc="workset_g12_m024">极端紧缩抖动 (g=12, 12.8K KV)</button>
    <button class="tab-btn" data-sc="tool_delay_g8_m024">交错到达 + 工具延迟 (g=8)</button>
    <button class="tab-btn" data-sc="workset_g24_m024">🔥 转折死局：g=24 唯一前缀</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">四基线对比：TTFT p50（深色）与 p95（浅灰延伸，ms）</div><div class="chart-sub">全部计入代理排队等待；红色标出 <code>stock_lpm</code> 的实际 OOM 崩溃比例。</div><div id="s3-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">四基线对比：缓存命中率（%）与吞吐量（req/s）</div><div class="chart-sub">虚线 = 理论无限缓存上限；对比 <code>prefix_age</code> 与匹配并发的 <code>fcfs_proxy</code>。</div><div id="s3-hit-chart"></div></div>
  </div>
  <div id="s3-analysis" class="analysis-box blue"></div>
  <h3>公平性权衡消融：<code>age_cap_s</code> Pareto 前沿（<code>workset_g12_m024</code>, n=3）</h3>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">命中率 vs. 最大排队等待时间（越靠左上角越优）</div><div class="chart-sub"><code>2s Cap</code> 全面支配 FCFS；<code>8s Cap</code> 保留 97.6% 满额命中同时削减 32% 最大等待。</div><div id="s3-pareto-chart"></div></div>
    <div class="chart-card"><div class="chart-title">不同年龄上限下的 p50 / p95 TTFT 变化（ms）</div><div class="chart-sub">直观展示局部性收益与长尾等待之间的可调权衡。</div><div id="s3-age-ttft-chart"></div></div>
  </div>
  <div class="callout red"><strong>🔥 故事转折点（为什么必须做 Track B？）：</strong>当 24 个会话拥有 <strong>24 个互不共享的唯一前缀（<code>g=24</code>）</strong>且每轮之间有 <code>0.5s</code> 工具调用暂停时，没有“兄弟会话”可以帮它刷新缓存热度——work-conserving 前端代理在暂停期间放入冷会话，照样把睡眠会话踢出 GPU，命中率仅 <strong>8.8%</strong>、吞吐零提升、p95 反而恶化 +41%。<strong>2024 纯 GPU 单池时代在此撞墙，我们将目光投向 2026 的混合注意力与分层缓存架构！</strong></div>
</section>

<!-- ACT 3 CN -->
<section id="act3" class="act-b">
  <h2><span class="sec-tag teal">第 3 幕 · 2026 三大反直觉陷阱</span> Track B Stage 4A–4B 轴1：混合注意力双池诊断（60 Runs）</h2>
  <p class="sec-desc">切换到现代 <code>SGLang 0.5.10.post1</code> + BF16 <code>Qwen/Qwen3.5-9B</code>（24 层 Gated DeltaNet + 8 层 Full Attention）。直觉以为 KV 缩小 16 倍后缓存无忧——但我们的 60 次硬件探针与控制实验揭露了 <strong>3 个只有混合架构才有的全新陷阱</strong>。</p>
  <div class="chart-card" style="margin-bottom:16px;">
    <div class="chart-title">硬件微探针标定（Stage 4A）：两代架构每单位状态显存的戏剧性不对称</div>
    <div class="chart-sub">虽然每 token KV 压缩了 16×，但每个 Mamba 循环状态槽位高达 <code>48.1 MiB</code>，等价于 <strong>1,539 个 Full-KV tokens</strong>！</div>
    <svg viewBox="0 0 1060 112" xmlns="http://www.w3.org/2000/svg">
      <text x="12" y="28" font-size="11.5" font-weight="700" fill="#1e293b">Llama-2-7B (2024 · 纯 MHA)</text>
      <rect x="235" y="13" width="640" height="22" rx="4" fill="#94a3b8"/>
      <text x="885" y="29" font-size="11.5" font-weight="800" fill="#334155">512.0 KiB / token</text>
      <text x="12" y="62" font-size="11.5" font-weight="700" fill="#0f766e">Qwen3.5-9B Full-KV (2026 · 8层)</text>
      <rect x="235" y="47" width="40" height="22" rx="4" fill="#0f766e"/>
      <text x="285" y="63" font-size="11.5" font-weight="800" fill="#0f766e">32.0 KiB / token（缩小 16.0×！）</text>
      <text x="12" y="96" font-size="11.5" font-weight="700" fill="#b91c1c">Qwen3.5-9B 单 Mamba 槽位 (24层)</text>
      <rect x="235" y="81" width="520" height="22" rx="4" fill="#dc2626"/>
      <text x="765" y="97" font-size="11.5" font-weight="800" fill="#b91c1c">48.1 MiB / slot (= 1,539 KV tok · 不可切分)</text>
    </svg>
  </div>
  <div class="tabs" id="s4b-ax1-tabs">
    <button class="tab-btn active" data-tab="slot_thrashing">陷阱 #1：79% KV 空闲却 0% 命中的槽位断崖</button>
    <button class="tab-btn" data-tab="mamba_ratio">双池静态分配 U 型曲线 (mamba_ratio)</button>
    <button class="tab-btn" data-tab="mixed_depth">陷阱 #2：1K 噪声拖慢 16K Agent 3.84×</button>
    <button class="tab-btn" data-tab="split_cliff">陷阱 #3：不可切分状态断崖 (4K vs 16K)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title" id="s4b1-c1-title">Chart 1</div><div class="chart-sub" id="s4b1-c1-sub"></div><div id="s4b1-chart1"></div></div>
    <div class="chart-card"><div class="chart-title" id="s4b1-c2-title">Chart 2</div><div class="chart-sub" id="s4b1-c2-sub"></div><div id="s4b1-chart2"></div></div>
  </div>
  <div id="s4b1-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4b1-table"><thead></thead><tbody></tbody></table></div>
</section>

<!-- ACT 4 CN -->
<section id="act4" class="act-b">
  <h2><span class="sec-tag teal">第 4 幕 · 破局与范式反转</span> Track B 轴2 HiCache 逆袭 + Stage 4C 7-基线对决（150 Runs）</h2>
  <p class="sec-desc">既然 L1 GPU 槽位稀缺、而 Qwen3.5 状态体积缩小了 16 倍，开启 L2 主机内存 <code>HiMambaRadixCache</code>（PCIe Gen4 ×16, <code>--hicache-io-backend direct</code>）会发生什么？而当它与前端调度结合，又如何揭示 2024→2026 的调度器角色反转？</p>
  <h3>4.1 RQ3：L2 HiCache 45.2× 攻克 Track A 死局 &amp; 2D (L, c) 相图（48 Runs）</h3>
  <div class="tabs" id="s4b-ax2-tabs">
    <button class="tab-btn active" data-tab="tool_delay">🚀 高潮：g=24 唯一前缀 45.2× 逆袭 (n=3)</button>
    <button class="tab-btn" data-tab="hicache_phase">🗺️ 2D (L, c) 相图与 32K/64K 二阶 L2 悬崖</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title" id="s4b2-c1-title">Chart 1</div><div class="chart-sub" id="s4b2-c1-sub"></div><div id="s4b2-chart1"></div></div>
    <div class="chart-card"><div class="chart-title" id="s4b2-c2-title">Chart 2</div><div class="chart-sub" id="s4b2-c2-sub"></div><div id="s4b2-chart2"></div></div>
  </div>
  <div id="s4b2-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4b2-table"><thead></thead><tbody></tbody></table></div>

  <h3>4.2 RQ4：Stage 4C 七基线对决与 2024→2026 引擎反转（102 Runs, n=3, 0 Errors）</h3>
  <div class="tabs" id="s4c-tabs">
    <button class="tab-btn active" data-sc="slot_thrash_g12">槽位抖动 (g=12, 8K) · 全面第一</button>
    <button class="tab-btn" data-sc="mixed_depth_1k_16k">混合深度 (8×16K + 48×1K) · 护浅降尾</button>
    <button class="tab-btn" data-sc="hicache_unique_g24">唯一前缀 g=24 (16K) · 消除 49s 饥饿</button>
    <button class="tab-btn" data-sc="boundary_short_unique">⚠️ 诚实负向边界：短 2K 唯一前缀</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">七基线 TTFT p50（深色）与 p95（浅色延伸，ms · 越低越好）</div><div class="chart-sub">重点观察红色延伸条：<code>stock_l1_direct</code> 虽然 0 OOM 且 p50 很低，却产生极端 p95 尾部饥饿！</div><div id="s4c-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">缓存命中率（%）与吞吐量（req/s · 越高越好）</div><div class="chart-sub">黑色虚线 = 理论无限缓存上限；全部 102 组实测均 0 错误、0 OOM。</div><div id="s4c-hit-chart"></div></div>
  </div>
  <div id="s4c-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4c-table"><thead></thead><tbody></tbody></table></div>

  <h3>4.3 深度加权与公平性消融（纯 L1 下的诚实负向证明）</h3>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">纯 L1 <code>mixed_depth</code> 消融：深度命中率 vs. 最大等待</div><div class="chart-sub">取消 <code>age_cap_s</code>（红点 <code>No Cap</code>）反而使深度命中跌至 <strong>18.6%</strong>、等待飙升至 <strong>43.3s</strong>！</div><div id="s4c-pareto-chart"></div></div>
    <div class="chart-card">
      <div class="chart-title">📊 消融数据解析与架构启示</div><div class="chart-sub">直接对比纯 L1 调参（最高 37.6%）与 L2 HiCache（74.4% 满额）。</div>
      <div class="table-wrap" style="margin:4px 0 10px;"><table id="s4c-abl-table"><thead><tr><th>配置 (纯 L1)</th><th class="num">深度命中</th><th class="num">深度 p50</th><th class="num">浅层 p50</th><th class="num">p95</th><th class="num">qmax</th></tr></thead><tbody></tbody></table></div>
      <div class="callout amber" style="margin:0;padding:10px 13px;font-size:0.84rem;"><strong>为什么 <code>no_cap</code> 失效？</strong> 8 个唯一深度会话在 0.8s 工具停顿期间，work-conserving 代理仍会放进冷 1K 请求挤掉 Mamba 槽位；无限期推迟剩余 1K 只会引发 43.3s 饿死。<strong>铁证说明：跨停顿保唯一深状态，L2 HiCache 或 TTL Pinning 不可替代！</strong></div>
    </div>
  </div>
</section>

<!-- ACT 5 CN -->
<section id="act5" class="act-s">
  <h2><span class="sec-tag purple">第 5 幕 · 总结、诚实边界与答辩速查</span> 两代架构演进规律对照表</h2>
  <p class="sec-desc">将 421 次实验凝练为一张“2024 vs 2026 系统决策矩阵”，并附上汇报 Q&amp;A 高频问题速查卡，帮助团队每位成员从容应对教授追问。</p>
  <div class="table-wrap">
    <table>
      <thead><tr><th>系统维度</th><th>2024 时代（Track A · Llama-2-7B + SGLang v0.1.5）</th><th>2026 时代（Track B · Qwen3.5-9B + SGLang 0.5.10.post1）</th></tr></thead>
      <tbody>
        <tr><td><strong>核心缓存瓶颈</strong></td><td>单池 GPU KV 显存不足（<code>512 KiB/tok</code>）</td><td><strong>双池 Mamba 槽位耗尽</strong>（<code>48.1 MiB/slot</code>，<strong>79% KV 空闲照样归 0%</strong>）</td></tr>
        <tr><td><strong>引擎直连 <code>stock_lpm</code></strong></td><td>紧缩预算下触发 Radix-Pinning OOM（<strong>8/12 崩溃</strong>）</td><td><strong>0 OOM</strong>、p50 极快，但产生 <strong>49.1s 极端 p95 饥饿</strong></td></tr>
        <tr><td><strong>无共享 <code>g=24</code> + 工具延迟</strong></td><td>纯 L1 work-conserving 代理无解（仅 <strong>8.8%</strong> 命中）</td><td><strong>L2 HiCache 彻底攻克</strong>（<strong>74.4% 满额命中，p50 快 45.2×</strong>，直至 32K L2 悬崖）</td></tr>
        <tr><td><strong>生产级最优部署策略</strong></td><td>有界并发 + 年龄封顶前端准入（防 OOM + 救局部性）</td><td><strong>长上下文/高压混部：HiCache + 年龄封顶前端（最低 p95）</strong>；<br/><strong>短 2K 无饥饿负载：直连 <code>stock_hicache</code>（省去排队）</strong></td></tr>
      </tbody>
    </table>
  </div>
  <h3>🎤 团队答辩 Q&amp;A 速查卡（点击展开）</h3>
  <details class="qa"><summary>Q1：为什么 Qwen3.5 的 KV 显存缩小了 16 倍，在 79% KV 空闲时缓存命中率还是掉到了 0%？</summary><p>我们在 SGLang 源码 <code>mamba_radix_cache.py:738-808</code> 定位到了精确根因：当 36 个 Mamba 槽位（每个 <code>48.1 MiB</code>）耗尽时，<code>evict_mamba()</code> 驱逐叶子节点会调用 <code>_evict_leaf_node()</code>，<strong>连带释放该分支的所有 Full-Attention KV tokens</strong>。双池在淘汰时强耦合，短板（Mamba 槽位）决定整体命中率。</p></details>
  <details class="qa"><summary>Q2：为什么 Track A 中无解的 <code>g=24</code> 唯一前缀场景，到了 Track B 突然提速 45.2×？</summary><p>Track A 只有纯 GPU L1，工具暂停期间新请求进来必然把睡眠会话踢出显存；而 Track B 的 Qwen3.5 将单 token KV 压缩了 16 倍（32 KiB/tok），使得 16K 完整状态（仅 ~560 MiB）可以通过 PCIe Gen4 ×16 在 ~100ms 内从 503 GB 主机内存（L2 <code>HiCache</code>）重载，耗时不到重算的 1/14。</p></details>
  <details class="qa"><summary>Q3：既然 2026 年的 SGLang 已经不会 OOM 了，你们提出的前端调度策略还有什么意义？</summary><p>这正是我们发现的“2024→2026 角色反转”：2026 引擎内部 <code>lpm</code> 虽然不再 OOM，但为了贪心刷命中率会把冷请求压在队尾导致极端长尾（<code>g=24</code> 上 p95 高达 <strong>49.1s</strong>，混合深度下浅层 1K 延迟飙到 <strong>19.9s</strong>）。我们的 <code>hybrid_value_age + HiCache</code> 在全部 3 个高压场景实现了<strong>全场最低 p95（降 11%–41%）</strong>，并在 <code>g=12</code> / <code>g=24</code> 同时拿到最高吞吐；同时我们诚实指出在短 2K 无饥饿场景应绕过前端直连 <code>stock_hicache</code>。</p></details>
  <details class="qa"><summary>Q4：4K 和 16K 分叉测试为什么给出相反的 <code>no_buffer</code> 结果？</summary><p>因为 SGLang 默认 <code>--chunked-prefill-size 8192</code>。在 4K（小于 chunk）时请求一次算完，只在末尾 4352 存 Mamba 状态，4096 分叉点没有状态导致 <code>no_buffer</code> 永久 0% 命中；而 16K 恰好等于 <code>2 × 8192</code>，<code>cache_unfinished_req()</code> 在 8192/16384 边界隐式存了检查点，意外救活了 <code>no_buffer</code>。这说明 <code>extra_buffer</code> 专门对非对齐/子 chunk 分叉至关重要。</p></details>
</section>

<!-- RAW EXPLORER CN -->
<section id="explorer">
  <h2><span class="sec-tag">实证附录</span> 全部 421 次原始实测数据浏览器 &amp; 复现命令</h2>
  <p class="sec-desc">所有图表均直接由以下 6 份原始 JSONL 实时聚合生成：<code>stage1</code> (48), <code>stage2</code> (100), <code>stage3</code> (63), <code>stage4_probe</code> (6), <code>stage4b_diagnosis</code> (102), <code>stage4c_evaluation</code> (102)。</p>
  <div class="filter-bar">
    <select id="raw-stage">
      <option value="all">全部阶段 — Track A + Track B (421 行)</option>
      <option value="1">Track A · Stage 1 复现 (48 行)</option>
      <option value="2">Track A · Stage 2 诊断 (100 行)</option>
      <option value="3">Track A · Stage 3 调度 (63 行)</option>
      <option value="4A">Track B · Stage 4A 探针 (6 行)</option>
      <option value="4B">Track B · Stage 4B 诊断 (102 行)</option>
      <option value="4C">Track B · Stage 4C 评测 (102 行)</option>
    </select>
    <input id="raw-search" type="text" placeholder="按 run_id、场景、策略搜索（如 hicache, mixed_depth, ratio, mmlu, oom）..." />
    <span id="raw-count" style="font-size:0.84rem;color:var(--muted);font-weight:700;"></span>
  </div>
  <div class="scroll-table">
    <table id="raw-table"><thead><tr><th>阶段</th><th>Run ID</th><th>场景 / 实验</th><th>条件 / 策略</th><th>缓存池</th><th>关键实测指标</th><th class="num">命中率</th><th class="num">错误</th><th>状态</th></tr></thead><tbody></tbody></table>
  </div>
  <h3>一键复现指南（双环境完全隔离，零写入 <code>~/</code>）</h3>
<pre><code># Track A (2024 · SGLang v0.1.5 + Llama-2-7B-Chat, 211 runs)
source scripts/gpu/env.sh &amp;&amp; export HOME="$PROJECT_ROOT/.cache/home" CUDA_VISIBLE_DEVICES=1
python3 -m unittest tests/test_stage1.py tests/test_stage2.py tests/test_stage3.py -v

# Track B (2026 · SGLang 0.5.10.post1 + Qwen/Qwen3.5-9B, 210 runs)
source scripts/gpu/env_modern.sh
python3 -m unittest tests/test_stage4.py -v
bash scripts/gpu/run_stage4.sh probe &amp;&amp; bash scripts/gpu/run_stage4.sh stage4b --skip-existing &amp;&amp; bash scripts/gpu/run_stage4.sh stage4c --repeats 3 --skip-existing
python3 scripts/analysis/plot_stage4.py &amp;&amp; python3 scripts/analysis/build_final_html_report.py</code></pre>
</section>

</main>
<footer>CSCI5540 Machine Learning Systems (CUHK Fall 2026) · Group 7 · 离线零 CDN 交互式报告 · 全部数据来自 421 次真实 A100 80GB 实测记录</footer>

<script>
const DATA = __REPORT_DATA_JSON__;
function esc(s) { return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
function fmtNum(v, d = 1, suf = "") { return v == null ? "n/a" : Number(v).toFixed(d) + suf; }
function setAnalysis(id, readTxt, whyTxt, conclTxt, cls = "") {
  const el = document.getElementById(id);
  el.className = "analysis-box" + (cls ? " " + cls : "");
  el.innerHTML = `<div class="analysis-col"><h5>📊 数据解析（图里看什么）</h5><p>${readTxt}</p></div><div class="analysis-col"><h5>🔬 机制归因（为什么这样）</h5><p>${whyTxt}</p></div><div class="analysis-col"><h5>💡 核心结论（说明了什么）</h5><p>${conclTxt}</p></div>`;
}
function renderHBarSVG(items, opts = {}) {
  const width = opts.width || 560, labelW = opts.labelW || 162, rightPad = opts.rightPad || 145, barH = opts.barH || 18, rowGap = opts.rowGap || 30;
  const maxVal = opts.maxVal || Math.max(...items.map(d => Math.max(d.value || 0, d.marker || 0, d.refLine || 0)), 1), axisW = width - labelW - rightPad;
  let y = 14, body = "";
  if (opts.band) {
    const x1 = labelW + axisW * (opts.band[0] / maxVal), x2 = labelW + axisW * (opts.band[1] / maxVal);
    body += `<rect x="${x1.toFixed(1)}" y="6" width="${(x2 - x1).toFixed(1)}" height="${items.length * rowGap + 12}" fill="#dcfce7" opacity="0.55"/>`;
    body += `<text x="${((x1+x2)/2).toFixed(1)}" y="18" text-anchor="middle" font-size="10" font-weight="700" fill="#15803d">${esc(opts.bandLabel || "")}</text>`;
    y += 14;
  }
  for (const it of items) {
    if (it.divider) { y += 6; body += `<line x1="8" y1="${y}" x2="${width-8}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="4 3"/>`; body += `<text x="10" y="${y+14}" font-size="10.2" font-weight="700" fill="#64748b">${esc(it.divider)}</text>`; y += 22; continue; }
    const val = Math.max(0, it.value || 0), len = axisW * (Math.min(maxVal, val) / maxVal);
    body += `<text x="6" y="${y + barH - 4}" font-size="11.2" fill="#1e293b" font-weight="${it.bold ? 700 : 500}">${esc(it.label)}</text>`;
    body += `<rect x="${labelW}" y="${y}" width="${axisW}" height="${barH}" rx="4" fill="#f1f5f9"/>`;
    if (it.marker != null) { const mlen = axisW * (Math.min(maxVal, it.marker) / maxVal); body += `<rect x="${labelW}" y="${y + 4}" width="${mlen.toFixed(1)}" height="${barH - 8}" rx="3" fill="${it.markerColor || '#cbd5e1'}" opacity="0.75"/>`; }
    body += `<rect x="${labelW}" y="${y}" width="${Math.max(val > 0 ? 2 : 0, len).toFixed(1)}" height="${barH}" rx="4" fill="${it.color || '#1d4ed8'}"/>`;
    if (it.refLine != null) { const rx = labelW + axisW * (Math.min(maxVal, it.refLine) / maxVal); body += `<line x1="${rx.toFixed(1)}" y1="${y - 2}" x2="${rx.toFixed(1)}" y2="${y + barH + 2}" stroke="#0f172a" stroke-width="2" stroke-dasharray="3 2"/>`; }
    const textX = labelW + Math.max(len, it.marker ? axisW * (Math.min(maxVal, it.marker) / maxVal) : 0) + 7;
    body += `<text x="${Math.min(textX, labelW + axisW + 8).toFixed(1)}" y="${y + barH - 4}" font-size="10.6" font-weight="600" fill="#334155">${esc(it.anno || "")}</text>`;
    y += rowGap;
  }
  return `<svg viewBox="0 0 ${width} ${y + 10}" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
}
function renderStage1(par) {
  const subset = DATA.stage1.filter(d => d.parallel === par);
  const paperCtx = par === 64 ? [{ label: "论文 Fig.5 (跨系统)", value: 6.4, color: "#94a3b8", anno: "最高 6.4× (参考)" }, { label: "博客 Fig.1 (跨系统)", value: 5.0, color: "#94a3b8", anno: "最高 5.0× (参考)" }] : [{ label: "论文 Fig.6 (跨系统)", value: 3.7, color: "#94a3b8", anno: "最高 3.7× (参考)" }];
  const spItems = subset.map(d => ({ label: `${d.short_label} (p=${d.parallel})`, value: d.speedup, color: "#d97706", bold: true, anno: `${d.speedup.toFixed(2)}× adapted` }));
  spItems.push({ divider: "论文跨系统对比参考（独立口径）" }, ...paperCtx);
  document.getElementById("s1-speedup-chart").innerHTML = renderHBarSVG(spItems, { labelW: 150, rightPad: 145 });
  document.getElementById("s1-hit-chart").innerHTML = renderHBarSVG(subset.map(d => ({ label: `${d.short_label} (p=${d.parallel})`, value: d.on_hit_pct, color: "#15803d", bold: true, anno: `${d.on_hit_pct.toFixed(1)}% (off: 0%)` })), { maxVal: 100, labelW: 140, rightPad: 135, band: [50, 99], bandLabel: "论文 Fig.13 范围 (50%–99%)" });
}
document.querySelectorAll("#s1-tabs .tab-btn").forEach(btn => { btn.addEventListener("click", () => { document.querySelectorAll("#s1-tabs .tab-btn").forEach(b => b.classList.remove("active")); btn.classList.add("active"); renderStage1(Number(btn.dataset.par)); }); });
const S2_META = {
  cache_pressure_workset: ["固定 12.8K KV 池，当独立前缀组 <code>g=1 → 24</code> 增加时，命中率从 <strong>91.0% 断崖跌至 0.7%</strong>，p50 加速比从 <strong>2.02× 归零到 0.99×</strong>。","所有会话按 FCFS 轮转进入 GPU，新会话持续把尚未跑完下一轮的老前缀按 LRU 淘汰出树。","确诊 2024 单池核心瓶颈：<strong>容量诱发的 LRU 前缀抖动</strong>，正式通过 Stage 2 → Stage 3 门禁。"],
  cache_pressure_capacity: ["固定 <code>g=12</code>，把 KV 池从 12.8K 扩到 16.1K（A10G 等效）再到 30.6K，命中率从 <strong>18.9% → 35.0% → 84.6%</strong>，完全贴合理论上限。","30.6K 足以同时容纳 12 组完整前缀工作集，LRU 淘汰完全消失。","反向验证了 <code>g=12</code> 低命中确实由 KV 容量不足触发，而非代码或 tokenizer 匹配问题。"],
  tool_delay: ["在 <code>0s → 5s</code> 工具延迟下，12.8K KV 池中的命中率被压制在 <strong>36.7%–46.5%</strong>（距理论 87.6% 流失超 40 个百分点）。","工具调用期间会话挂起，其他并发组趁机占用 KV 池并淘汰睡眠节点。","说明真实 Agent 的外部工具等待会放大缓存驱逐，必须靠调度或分层卸载应对。"],
  concurrency: ["在 A10G 等效 16.1K KV 上，并发 <code>c=1→16</code> 让加速比升至 <strong>3.98×</strong>；但 <strong><code>c=32</code> 直接崩溃（32 个请求失败）</strong>，而 <code>reuse_off</code> 完好。","<code>v0.1.5</code> 下高并发把 16,042/16,075 KV 全部钉死（<code>ref_counter≥1, token usage=1.00</code>），无叶可删触发 <code>Decode OOM</code>。","发现 2024 引擎的严重稳定性缺陷：<strong>未限流并发 + Radix-Pinning 会引发 OOM</strong>。"],
  trajectory_turns: ["当容量充裕（46.8K KV）时，单轮冷突发命中 <strong>0%</strong>，扩展到 4–8 轮后命中恢复至 <strong>72.9%–85.6%</strong>，TTFT 降 <strong>6.83×–7.00×</strong>。","多轮对话中后续轮次复用了前面已写回 RadixTree 的完整历史。","证明只要工作集装得下，长程多轮 Agent 是 RadixAttention 的天然受益者。"],
  prefix_length: ["16 个共享前缀请求同时到达（1 轮），理论重叠 88.6%–92.0%，但实测命中仅 <strong>0.0%–12.3%</strong>。","源码 <code>model_rpc.py:426</code> 证实 SGLang v0.1.5 仅在<strong>请求完成时</strong>插入前缀树，同批次冷请求互相看不到彼此。","揭示 <code>v0.1.5</code> 的 <strong>Insert-on-Finish 冷突发惊群效应</strong>。"],
  arrival_rate: ["按固定速率 <code>2 / 4 / 8 sess/s</code> 到达并伴随 1.5s 延迟时，命中率稳定在 <strong>50.8%–54.4%</strong>（加速 1.26×–2.10×）。","连续错峰到达减轻了瞬时突发，但 12.8K KV 依然容不下全部活跃组。","表明即便在平稳流量下，紧缩 KV 仍会持续损失 ~35% 潜在前缀复用。"],
};
function renderStage2(sweep) {
  const items = DATA.stage2[sweep] || [], meta = S2_META[sweep] || ["","",""];
  setAnalysis("s2-analysis", meta[0], meta[1], meta[2], sweep === "concurrency" ? "red" : "blue");
  const ttftItems = [];
  for (const d of items) { ttftItems.push({ label: `${d.short} · off`, value: d.off_t50_mean, color: "#94a3b8", anno: `${d.off_t50_mean.toFixed(0)} ms` }); ttftItems.push({ label: `${d.short} · on`, value: d.on_t50_mean, color: d.on_errors > 0 ? "#dc2626" : "#d97706", bold: true, anno: `${d.on_t50_mean.toFixed(0)} ms (${d.speedup ? d.speedup.toFixed(2)+'×' : 'n/a'}${d.on_errors ? ', OOM!' : ''})` }); }
  document.getElementById("s2-ttft-chart").innerHTML = renderHBarSVG(ttftItems, { width: 585, labelW: 150, rightPad: 170, barH: 15, rowGap: 24 });
  document.getElementById("s2-hit-chart").innerHTML = renderHBarSVG(items.map(d => ({ label: d.short, value: d.on_hit_mean, refLine: d.theo_hit_pct, color: d.on_hit_mean < 45 ? "#dc2626" : "#15803d", bold: true, anno: `${d.on_hit_mean.toFixed(1)}% (理论 ${d.theo_hit_pct}%)` })), { maxVal: 100, labelW: 135, rightPad: 150, barH: 20, rowGap: 34 });
  document.querySelector("#s2-table tbody").innerHTML = items.map(d => `<tr class="${d.on_errors > 0 ? 'warn-row' : ''}"><td><strong>${esc(d.short)}</strong></td><td class="num">${d.n}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num"><strong>${d.on_t50_mean.toFixed(0)}</strong></td><td class="num">${d.off_t50_mean.toFixed(0)}</td><td class="num"><strong>${d.speedup ? d.speedup.toFixed(2) + "×" : "n/a"}</strong></td><td class="num"><span class="badge ${d.on_hit_mean < 45 ? 'red' : 'green'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num">${d.on_rps.toFixed(2)} / ${d.off_rps.toFixed(2)}</td><td class="num">${d.on_errors > 0 ? `<span class="badge red">${d.on_errors} OOM</span>` : '<span class="badge green">0</span>'}</td></tr>`).join("");
}
document.querySelectorAll("#s2-tabs .tab-btn").forEach(btn => { btn.addEventListener("click", () => { document.querySelectorAll("#s2-tabs .tab-btn").forEach(b => b.classList.remove("active")); btn.classList.add("active"); renderStage2(btn.dataset.sweep); }); });
const S3_META = {
  a10g_g12_m026: ["A10G 等效 16.1K KV 下，直连 <code>stock_lpm</code> <strong>3/3 全部 OOM 崩溃</strong>；<code>prefix_age</code> 命中达 <strong>84.6%（100% 理论上限）</strong>，p50 较 FCFS 降 <strong>13.0×</strong>（4604→354ms），吞吐 +37.8%。","前端限制并发（c=5）彻底消除了 Radix-Pinning OOM；热前缀聚合使同组会话集中跑完，不再互相淘汰。","在有跨会话共享的场景，零侵入前端准入策略就能彻底解决 2024 单池抖动与 OOM。","blue"],
  workset_g12_m024: ["极端紧缩 12.8K KV 下，<code>stock_lpm</code> 2/3 OOM；<code>prefix_age</code> 把命中率从 FCFS 的 <strong>16.5% 推升至 81.3%</strong>，p50 降 <strong>11.2×</strong>，0 OOM（诚实代价：p95 从 5.79s 升至 9.60s）。","延迟放行冷组让热组持续留在 12.8K 显存中，代价是冷组排队时间变长。","证实了局部性收益与尾部等待间的核心权衡，需靠 <code>age_cap_s</code> 控制。","blue"],
  tool_delay_g8_m024: ["交错到达 + 0.5s 延迟下，<code>stock_lpm</code> 1/3 OOM；匹配并发下 <code>prefix_age</code> 较 FCFS 命中率高 <strong>+37.4 pp</strong>（39.3%→76.7%），p50 快 <strong>6.8×</strong>，吞吐 +23.9%。","会话 A 进入工具暂停时，同组兄弟会话 B 立刻接棒，零新增显存刷新共享前缀的 LRU 时间戳。","跨会话共享是前端 work-conserving 调度抵抗工具暂停的关键前提。","blue"],
  workset_g24_m024: ["24 个会话拥有 <strong>24 个完全不同的前缀</strong>：<code>prefix_age</code> 命中率仅从 <strong>0.7% 升到 8.8%</strong>（远低于理论 73.1%），吞吐原地踏步（3.34 vs 3.31），p95 反恶化 +41%（9.47s）。","没有共享同前缀的兄弟会话！当会话 A 暂停 0.5s 调工具，work-conserving 代理放进冷会话立刻把 A 挤出 GPU。","<strong>Track A 的硬边界：纯 L1 前端重排救不了无共享独立会话</strong>——直接引出 Track B 的 L2 <code>HiCache</code>！","red"],
};
const COND_S3 = { reuse_off: { label: "Reuse Off (FCFS)", color: "#94a3b8" }, reuse_on_stock_lpm: { label: "Stock LPM (直连)", color: "#3b82f6" }, reuse_on_fcfs_proxy: { label: "FCFS Proxy (同并发)", color: "#d97706" }, reuse_on_prefix_age: { label: "Prefix-Age (本方案)", color: "#15803d" } };
function renderStage3(sc) {
  const rows = DATA.stage3.comparison[sc] || [], m = S3_META[sc]; setAnalysis("s3-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s3-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_S3[d.condition].label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1", color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age", anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms${d.oom_runs ? ` (${d.oom_runs}/3 OOM)` : ''}` })), { width: 605, labelW: 150, rightPad: 225, barH: 20, rowGap: 36 });
  document.getElementById("s3-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_S3[d.condition].label, value: d.hit_mean, refLine: d.theo_hit_pct, color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age", anno: `${d.hit_mean.toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s` })), { maxVal: 100, labelW: 150, rightPad: 150, barH: 20, rowGap: 36 });
}
function renderStage3Ablation() {
  const abl = DATA.stage3.ablation, W = 540, H = 240, padL = 52, padR = 24, padT = 20, padB = 38, plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 17.5) * plotW, sy = y => padT + plotH - (y / 100) * plotH;
  let svg = "";
  for (let y = 0; y <= 100; y += 20) { svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/><text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`; }
  for (let x = 0; x <= 16; x += 4) { svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/><text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`; }
  svg += `<text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">最大排队等待时间 qmax（秒，越低越公平）</text><text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">缓存命中率 (%)</text>`;
  const pts = abl.filter(d => !d.is_baseline);
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.4" points="${pts.map(d => `${sx(d.qmax_mean).toFixed(1)},${sy(d.hit_mean).toFixed(1)}`).join(" ")}"/>`;
  for (const d of abl) { const cx = sx(d.qmax_mean), cy = sy(d.hit_mean), col = d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"), right = d.label === "15s Cap" || d.label === "No Cap"; svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${d.label==='8s Cap'?6.5:5}" fill="${col}" stroke="#fff" stroke-width="2"/><text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.label==='15s Cap'?15:-8)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.hit_mean}%)</text>`; }
  document.getElementById("s3-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
  document.getElementById("s3-age-ttft-chart").innerHTML = renderHBarSVG(abl.map(d => ({ label: d.label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1", color: d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"), bold: d.label === "8s Cap" || d.label === "2s Cap", anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms` })), { labelW: 95, rightPad: 175, barH: 18, rowGap: 32 });
}
document.querySelectorAll("#s3-tabs .tab-btn").forEach(btn => { btn.addEventListener("click", () => { document.querySelectorAll("#s3-tabs .tab-btn").forEach(b => b.classList.remove("active")); btn.classList.add("active"); renderStage3(btn.dataset.sc); }); });
function renderStage4BAx1(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b, c1t = document.getElementById("s4b1-c1-title"), c1s = document.getElementById("s4b1-c1-sub"), c2t = document.getElementById("s4b1-c2-title"), c2s = document.getElementById("s4b1-c2-sub"), c1 = document.getElementById("s4b1-chart1"), c2 = document.getElementById("s4b1-chart2"), thead = document.querySelector("#s4b1-table thead"), tbody = document.querySelector("#s4b1-table tbody");
  if (tab === "slot_thrashing") {
    const rows = s4b.slot_thrashing;
    c1t.textContent = "实测命中率断崖 vs. 理论上限（注意标签：KV 池 79% 空闲！）"; c1s.textContent = "36 个 Mamba 槽位 + 262K KV（8 GB），n=3 重复均值。";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({ label: `${d.label} (KV仅用${d.kv_max_pct}%)`, value: d.on_hit_mean, refLine: d.theo_hit_pct, color: d.on_hit_mean > 50 ? "#15803d" : (d.on_hit_mean > 15 ? "#d97706" : "#dc2626"), bold: true, anno: `${d.on_hit_mean.toFixed(1)}% (理论 ${d.theo_hit_pct}%)` })), { maxVal: 100, labelW: 155, rightPad: 150, barH: 22, rowGap: 36 });
    c2t.textContent = "p50 TTFT：Reuse Off vs. L1 MambaRadixCache（ms）"; c2s.textContent = "在 g=32 时 L1 缓存（22.2s）因纯淘汰开销甚至略慢于关闭缓存（21.6s）。";
    const tItems = []; for (const d of rows) { tItems.push({ label: `${d.label} · off`, value: d.off_p50_ms, color: "#94a3b8", anno: `${d.off_p50_ms.toFixed(0)} ms` }); tItems.push({ label: `${d.label} · L1`, value: d.on_p50_ms, color: d.speedup > 2 ? "#0f766e" : "#dc2626", bold: true, anno: `${d.on_p50_ms.toFixed(0)} ms (${d.speedup.toFixed(2)}×)` }); }
    c2.innerHTML = renderHBarSVG(tItems, { width: 585, labelW: 110, rightPad: 165, barH: 15, rowGap: 24 });
    setAnalysis("s4b1-analysis", "在 KV 显存峰值占用仅 <strong>21%（79% 完全空着！）</strong>的情况下，随着前缀组 <code>g=4→32</code> 增加，命中率从 <strong>89.2% 直接跌至 0.0%</strong>，p50 加速比从 <strong>5.01× 崩塌为 0.97×</strong>。", "源码 <code>mamba_radix_cache.py:738-808</code> 证实：36 个 Mamba 槽位满后，<code>evict_mamba()</code> 调用 <code>_evict_leaf_node()</code>，<strong>连带回收该叶子的全部 Full-Attn KV</strong>。", "<strong>2026 混合架构第一大规律：</strong>瓶颈已从 KV token 容量迁移为 <strong>Mamba 循环状态槽位容量</strong>，显存富余不代表不发生缓存抖动！");
    thead.innerHTML = `<tr><th>前缀组 g</th><th class="num">n</th><th class="num">命中 / 理论</th><th class="num">L1 p50 (ms)</th><th class="num">Off p50 (ms)</th><th class="num">加速比</th><th class="num">峰值 Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.on_hit_mean===0?'warn-row':''}"><td><strong>${d.label}</strong></td><td class="num">${d.n}</td><td class="num"><span class="badge ${d.on_hit_mean>50?'green':'red'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.on_p50_ms.toFixed(0)}</strong></td><td class="num">${d.off_p50_ms.toFixed(0)}</td><td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td><td class="num">${d.mamba_max_pct.toFixed(0)}% / <strong>${d.kv_max_pct.toFixed(0)}%</strong></td></tr>`).join("");
  } else if (tab === "mamba_ratio") {
    const rows = s4b.mamba_ratio;
    c1t.textContent = "静态内存切分 (--mamba-full-memory-ratio) 命中率 U 型曲线"; c1s.textContent = "固定总静态显存 mem=0.28（L=8K, g=12, n=2），最高点落在 ratio=0.70。";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({ label: d.label, value: d.hit_mean, color: d.ratio === 0.7 ? "#15803d" : (d.hit_mean === 0 ? "#dc2626" : "#0f766e"), bold: d.ratio === 0.7, anno: `${d.hit_mean.toFixed(1)}% · p50 ${(d.p50_ms/1000).toFixed(1)}s` })), { maxVal: 25, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    c2t.textContent = "双池利用率失衡：Peak Full-KV（深蓝）vs. Peak Mamba（浅红延伸）"; c2s.textContent = "只有 ratio=0.70 实现 65% / 65% 双池均衡；ratio=0.08 时 93% KV 闲置！";
    c2.innerHTML = renderHBarSVG(rows.map(d => ({ label: d.label, value: d.kv_max_pct, marker: d.mamba_max_pct, markerColor: "#fca5a5", color: d.ratio === 0.7 ? "#15803d" : "#2563eb", bold: d.ratio === 0.7, anno: `KV ${d.kv_max_pct.toFixed(0)}% · Mamba ${d.mamba_max_pct.toFixed(0)}%` })), { maxVal: 100, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    setAnalysis("s4b1-analysis", "命中率呈清晰倒 U 型：<code>ratio=0.08/0.20</code> 为 <strong>0.0%</strong>（p50 高达 29.1s），<code>0.70</code> 达到峰值 <strong>15.2%</strong>（14.8s），过度切到 <code>0.90</code> 回落至 <strong>13.0%</strong>。", "比例过低时 Mamba 槽位仅 6–15 个（93% KV 空转）；比例过高时反过来挤占了 Full-KV token 空间。", "静态人工配置无法适配不同上下文长度的混合负载，双池显存需要随负载深度动态权衡。");
    thead.innerHTML = `<tr><th>Ratio</th><th class="num">Mamba 槽位</th><th class="num">KV Pool</th><th class="num">max_run</th><th class="num">命中率</th><th class="num">p50 (ms)</th><th class="num">峰值 Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.ratio===0.7?'highlight':''}"><td><strong>${d.ratio.toFixed(2)}</strong></td><td class="num">${d.mamba_slots}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num">${d.max_running}</td><td class="num"><strong>${d.hit_mean.toFixed(1)}%</strong></td><td class="num">${d.p50_ms.toFixed(0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");
  } else if (tab === "mixed_depth") {
    const rows = s4b.mixed_depth;
    c1t.textContent = "深度 16K Agent 的 p50 首字延迟随 1K 浅层噪声激增 3.84×（ms）"; c1s.textContent = "8 个 16K 深度 Agent（4 轮）混入 K=0 / 16 / 48 / 96 个 1K 一次性请求（36 槽位，n=3）。";
    c1.innerHTML = renderHBarSVG(rows.map((d, i) => ({ label: d.label, value: d.deep_p50_ms, color: i === 0 ? "#15803d" : "#dc2626", bold: true, anno: `${d.deep_p50_ms.toFixed(0)} ms (${d.deep_slowdown.toFixed(2)}×)` })), { labelW: 140, rightPad: 155, barH: 22, rowGap: 36 });
    c2t.textContent = "深度 16K Agent 命中率下跌（%）"; c2s.textContent = "KV 池始终有 60% 空闲，但深度 Agent 命中率从 55.9% 跌至 36.5%。";
    c2.innerHTML = renderHBarSVG(rows.map((d, i) => ({ label: d.label, value: d.deep_hit_pct, refLine: 74.4, color: i === 0 ? "#15803d" : "#d97706", bold: true, anno: `${d.deep_hit_pct.toFixed(1)}% (总命中 ${d.overall_hit_pct.toFixed(1)}%)` })), { maxVal: 100, labelW: 140, rightPad: 165, barH: 22, rowGap: 36 });
    setAnalysis("s4b1-analysis", "仅加入 <code>K=16</code> 个廉价 1K 短请求，16K 深度 Agent 的中位 TTFT 就从 <strong>1,380ms 飙升至 4,830ms（3.50×）</strong>，<code>K=48</code> 达 <strong>5,298ms（3.84×）</strong>。", "无论提示词 1K 还是 16K，都会占据完全相同的 <strong>1 个 48.1 MiB Mamba 槽位</strong>！深度盲目的 LRU 把 16 倍重算代价的深状态等价当成 1K 状态淘汰。", "<strong>混合架构第二大陷阱（异构深度不公平）：</strong>传统 LRU 缺乏 FLOPs/深度感知，短噪声极易污染昂贵的深层 Agent 状态。");
    thead.innerHTML = `<tr><th>浅层 1K 噪声 K</th><th class="num">n</th><th class="num">深度命中</th><th class="num">深度 p50 (ms)</th><th class="num">变慢倍数</th><th class="num">浅层 p50 (ms)</th><th class="num">峰值 Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map((d, i) => `<tr class="${i===0?'highlight':''}"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num"><strong>${d.deep_hit_pct.toFixed(1)}%</strong></td><td class="num"><strong>${d.deep_p50_ms.toFixed(0)}</strong></td><td class="num"><span class="badge ${i===0?'green':'red'}">${d.deep_slowdown.toFixed(2)}×</span></td><td class="num">${fmtNum(d.shallow_p50_ms, 0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");
  } else {
    const pRows = s4a.split_cliff, bRows = s4b.split_strategy, pItems = [];
    for (const p of pRows) for (const s of p.siblings) pItems.push({ label: `${p.strategy} · 分支#${s.sibling}`, value: s.hit_pct, color: s.hit_pct > 50 ? "#15803d" : "#dc2626", bold: s.hit_pct > 50, anno: `${s.hit_pct.toFixed(1)}% (${s.ttft_ms.toFixed(0)}ms)` });
    c1t.textContent = "Stage 4A：子 Chunk 分叉断崖（L=4096 < 8192 chunk）"; c1s.textContent = "3 个共享 4096 前缀的兄弟分支：no_buffer 永久 0%，extra_buffer 第 3 条恢复 94.1%。";
    c1.innerHTML = renderHBarSVG(pItems, { maxVal: 100, labelW: 165, rightPad: 135, barH: 16, rowGap: 26 });
    c2t.textContent = "Stage 4B：Chunk 对齐分叉（L=16384 = 2 × 8192 chunk）"; c2s.textContent = "反直觉发现：chunked_prefill 隐式插入检查点，使 no_buffer 反超 extra_buffer！";
    c2.innerHTML = renderHBarSVG(bRows.map(d => ({ label: d.label, value: d.hit_pct, refLine: d.theo_hit_pct, color: d.condition === "no_buffer" ? "#0f766e" : "#2563eb", bold: true, anno: `${d.hit_pct.toFixed(1)}% · p50 ${d.p50_ms.toFixed(0)}ms (M:${d.mamba_max_pct.toFixed(0)}%)` })), { maxVal: 100, labelW: 155, rightPad: 190, barH: 20, rowGap: 36 });
    setAnalysis("s4b1-analysis", "在 <code>L=4096</code>，<code>no_buffer</code> 三条兄弟分支命中 <strong>0% / 0% / 0%</strong>，<code>extra_buffer</code> 恢复 <strong>94.1%</strong>；但在 <code>L=16384</code>，<code>no_buffer</code> 却拿到 <strong>84.8% 命中、352ms p50</strong>（快过 extra_buffer 的 608ms 且槽位减半！）。", "Mamba 状态不能在节点中间切分（<code>_split_node()</code> 置 <code>mamba_value=None</code>）；但 16384 恰好是默认 <code>chunked_prefill_size=8192</code> 的整数倍，<code>cache_unfinished_req()</code> 顺手在 8K/16K 留了检查点。", "<strong>源码级工程洞察：</strong><code>extra_buffer</code> 专门对<strong>非对齐/短于 chunk 的树状分叉</strong>不可或缺；对齐 chunk 时 <code>no_buffer</code> 反而更省槽位。");
    thead.innerHTML = `<tr><th>分叉模式 (L=16384, B=8)</th><th>策略</th><th class="num">n</th><th class="num">命中 / 理论</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th class="num">峰值 Mamba</th></tr>`;
    tbody.innerHTML = bRows.map(d => `<tr><td><strong>${esc(d.experiment_label)}</strong></td><td><code>${esc(d.condition)}</code></td><td class="num">${d.n}</td><td class="num"><span class="badge green">${d.hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.p50_ms.toFixed(0)}</strong></td><td class="num">${d.p95_ms.toFixed(0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}%</td></tr>`).join("");
  }
}
document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(btn => { btn.addEventListener("click", () => { document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(b => b.classList.remove("active")); btn.classList.add("active"); renderStage4BAx1(btn.dataset.tab); }); });
function renderStage4BAx2(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b, c1t = document.getElementById("s4b2-c1-title"), c1s = document.getElementById("s4b2-c1-sub"), c2t = document.getElementById("s4b2-c2-title"), c2s = document.getElementById("s4b2-c2-sub"), c1 = document.getElementById("s4b2-chart1"), c2 = document.getElementById("s4b2-chart2"), thead = document.querySelector("#s4b2-table thead"), tbody = document.querySelector("#s4b2-table tbody");
  if (tab === "tool_delay") {
    const rows = s4b.tool_delay_tiers, tItems = [], rItems = [];
    c1t.textContent = "p50 TTFT 逆袭：L1 Only (0% 命中) vs. L1+L2 HiCache (74.4% 满额命中)"; c1s.textContent = "24 个完全独立 16K 会话（零共享）× 4 轮，d=0.5s / 2.0s / 6.0s 工具延迟，n=3。";
    for (const d of rows) { tItems.push({ label: `${d.label} · L1 Only`, value: d.l1_p50_ms, color: "#d97706", anno: `${(d.l1_p50_ms/1000).toFixed(1)}s (0% 命中)` }); tItems.push({ label: `${d.label} · HiCache`, value: d.hi_p50_ms, color: "#15803d", bold: true, anno: `${(d.hi_p50_ms/1000).toFixed(2)}s (快 ${d.speedup_vs_l1.toFixed(1)}×!)` }); rItems.push({ label: `${d.label} · L1 Only`, value: d.l1_rps, color: "#d97706", anno: `${d.l1_rps.toFixed(2)} req/s` }); rItems.push({ label: `${d.label} · HiCache`, value: d.hi_rps, color: "#0f766e", bold: true, anno: `${d.hi_rps.toFixed(2)} req/s (${d.rps_gain_vs_l1.toFixed(2)}×)` }); }
    c1.innerHTML = renderHBarSVG(tItems, { width: 585, labelW: 135, rightPad: 175, barH: 18, rowGap: 29 });
    c2t.textContent = "端到端吞吐量提升（req/s）"; c2s.textContent = "在 0.5s / 2.0s / 6.0s 三档延迟下吞吐全线暴涨 2.66×–3.26×。";
    c2.innerHTML = renderHBarSVG(rItems, { width: 585, labelW: 135, rightPad: 155, barH: 18, rowGap: 29 });
    setAnalysis("s4b2-analysis", "纯 L1 在三档工具延迟下全线 <strong>0.0% 命中（25.5–29.8s）</strong>；开启 L2 HiCache 后全线达到 <strong>74.4%（100% 理论上限）</strong>，p50 骤降至 <strong>2.27s / 0.78s / 0.56s（快 13.1× / 36.0× / 45.2×）</strong>。", "因 Qwen3.5 的 3:1 架构把 KV 压缩 16×，16K 完整状态（KV+Mamba 仅 ~560 MiB）通过 PCIe Gen4×16 从 503 GB 主机内存读回只需 ~100ms，远快于重算（1,404ms）。", "<strong>完美闭环 Track A 的未解难题：</strong>混合注意力 + L2 主机卸载彻底化解了“唯一前缀 + 长工具停顿”的死局！");
    thead.innerHTML = `<tr><th>工具延迟</th><th class="num">n</th><th class="num">Off p50 / RPS</th><th class="num">L1 命中 / p50</th><th class="num">HiCache 命中 / p50 / RPS</th><th class="num">提速 (p50 / RPS)</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="highlight"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td><td class="num"><span class="badge red">0.0%</span> / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge green">${d.hi_hit_pct.toFixed(1)}%</span> / <strong>${d.hi_p50_ms.toFixed(0)}ms</strong> / <strong>${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(1)}× / ${d.rps_gain_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  } else {
    const rows = s4b.hicache_phase, curve = s4a.curve, byKey = Object.fromEntries(rows.map(r => [r.experiment_name, r]));
    const cellHtml = (key) => { if (!key) return `<div class="phase-cell na">超 327K L1 KV 上限</div>`; const d = byKey[key], cls = d.hi_hit_pct >= 60 ? "win" : (d.hi_hit_pct >= 30 ? "mid" : "cliff"), tag = d.hi_hit_pct >= 60 ? "L2 完胜" : (d.hi_hit_pct >= 30 ? "L2 部分胜" : "L2 主机池断崖"); return `<div class="phase-cell ${cls}"><div class="phase-big">${d.speedup_vs_l1.toFixed(2)}× p50 · ${d.hi_hit_pct.toFixed(1)}% 命中</div><div class="phase-sub">Hi ${(d.hi_p50_ms/1000).toFixed(1)}s vs L1 ${(d.l1_p50_ms/1000).toFixed(1)}s · <strong>${tag}</strong></div></div>`; };
    c1t.textContent = "2D (L, c) 相图：绿区 L2 完胜 → 红区二阶 Host-KV 断崖"; c1s.textContent = "24 个独立会话（64K 为 16 个），40 L1 Mamba 槽 + 819K L2 Host KV。";
    c1.innerHTML = `<div class="phase-grid"><div></div><div class="phase-hdr">c = 4</div><div class="phase-hdr">c = 12</div><div class="phase-row-lbl">4K</div>${cellHtml("L4k_c04_g24")}${cellHtml("L4k_c12_g24")}<div class="phase-row-lbl">16K</div>${cellHtml("L16k_c04_g24")}${cellHtml("L16k_c12_g24")}<div class="phase-row-lbl">32K</div>${cellHtml("L32k_c04_g24")}${cellHtml("L32k_c12_g24")}<div class="phase-row-lbl">64K*</div>${cellHtml("L64k_c04_g16")}${cellHtml(null)}</div>`;
    c2t.textContent = "Stage 4A 微探针：单请求重算 vs. L2 PCIe 重载耗时（ms）"; c2s.textContent = "4K→64K 上下文越长，L2 重载相对线性重算的优势从 8.0× 一路扩大到 39.8×！";
    const pItems = []; for (const d of curve) { pItems.push({ label: `${d.label} · 重算`, value: d.recompute_ms, color: "#94a3b8", anno: `${d.recompute_ms.toFixed(0)} ms` }); pItems.push({ label: `${d.label} · L2 重载`, value: d.l2_ms, color: "#0f766e", bold: true, anno: `${d.l2_ms.toFixed(0)} ms (快 ${d.l2_speedup.toFixed(1)}×)` }); }
    c2.innerHTML = renderHBarSVG(pItems, { width: 580, labelW: 120, rightPad: 165, barH: 15, rowGap: 24 });
    setAnalysis("s4b2-analysis", "左图清晰划出两区：<code>4K/16K</code> 全线 <strong>100% 理论命中（2.52×–4.28× p50）</strong>；但到 <strong><code>32K c=4</code>（1.4% 命中）</strong> 和 <strong><code>64K</code>（0.0% 命中）</strong> 时优势瞬间消失。", "24×32K 活跃工作集约 792K tokens，已贴近 <code>819K</code> L2 Host-KV 上限（64K 更达 1.05M > 819K），LRU 抖动在 L2 主机内存层再次爆发！", "<strong>HiCache 并非无限免费：</strong>单请求重载永远远快于重算（右图 39.8×），但多租户并发下必须保证活跃工作集不撑爆 L2 Host DRAM 池。");
    thead.innerHTML = `<tr><th>(L, c) 网格点</th><th class="num">Off p50 / RPS</th><th class="num">L1 命中 / p50</th><th class="num">HiCache 命中 / 理论</th><th class="num">HiCache p50 / RPS</th><th class="num">相对 L1 提速</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.hi_hit_pct>=60?'highlight':(d.hi_hit_pct<10?'warn-row':'')}"><td><strong>${esc(d.label)}</strong></td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td><td class="num">${d.l1_hit_pct.toFixed(1)}% / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge ${d.hi_hit_pct>=60?'green':(d.hi_hit_pct<10?'red':'amber')}">${d.hi_hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${(d.hi_p50_ms/1000).toFixed(1)}s / ${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  }
}
document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(btn => { btn.addEventListener("click", () => { document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(b => b.classList.remove("active")); btn.classList.add("active"); renderStage4BAx2(btn.dataset.tab); }); });
const S4C_META = {
  slot_thrash_g12: ["<code>hybrid_value_age_hicache</code> 在全部 7 组中拿下<strong>三冠王</strong>：最高命中 <strong>87.0%</strong>、最高吞吐 <strong>4.60 req/s</strong>、最低 p95 <strong>14.12s</strong>（较 <code>stock_hicache</code> 降 <strong>27.1%</strong>，较 <code>stock_l1</code> 降 <strong>29.5%</strong>）。","前端准入控制并发波峰减少槽位争抢，L2 HiCache 接住溢出状态，<code>age_cap</code> 及时释放队尾冷请求。","在槽位抖动场景，<strong>前端年龄封顶 + L2 HiCache 是唯一兼顾最高吞吐与最低尾延迟的方案</strong>。",""],
  mixed_depth_1k_16k: ["<code>stock_l1_direct</code> 为保深度命中（65.1%）把浅层 1K 饿到 <strong>19.87s p50（p95=21.01s）</strong>；<code>hybrid_value_age_hicache</code> 保持 <strong>74.4% 满额深度命中</strong>（1.15s），同时将<strong>整体 p95 压至全场最低 15.15s（-13.1%）</strong>、浅层 p50 降至 13.60s。","引擎内贪心 <code>lpm</code> 总是先跑 16K 长前缀，把 1K 短请求晾在队尾；年龄封顶强制给浅层请求兜底公平性。","完美平衡异构深度混部：<strong>深度满额复用不丢，浅层不再被长尾饿死</strong>。",""],
  hicache_unique_g24: ["<code>stock_l1_direct</code> 虽然 p50 仅 1.47s，却造成灾难性 <strong>p95 = 49.09s 饥饿</strong>！<code>hybrid_value_age_hicache</code> 拿下 <strong>74.4% 满额命中</strong>、最高吞吐 <strong>1.94 req/s</strong> 与最低 <strong>p95 = 29.08s（较 stock_l1 降 40.8%，较 stock_hicache 降 11.3%）</strong>。","2026 引擎已无 OOM，但其内部 <code>lpm</code> 仍会反复服务热会话把冷会话拖到最后；HiCache 消除重算 + 年龄封顶消除饥饿。","集中体现了 <strong>2024→2026 的角色反转</strong>：前端调度从防 OOM 变为 <strong>消除现代引擎长尾饥饿的关键拼图</strong>。",""],
  boundary_short_unique: ["短 <code>2K</code> 唯一前缀场景下，<strong><code>stock_hicache_direct</code> 全面胜出</strong>（48.6% 命中、1.50s p50、5.49s p95、5.22 req/s）；叠加前端排队反使 p50 升至 2.57s、p95 升至 6.54s。","短提示词计算和 PCIe 重载都极快（~64 MiB），引擎内部本就不存在严重饥饿，前端限流只增加了纯排队等待。","<strong>诚实负向边界：</strong>生产网关应按前缀长度路由——长/重上下文走 <code>HybridVal+HiCache</code>，短上下文直接透传 <code>stock_hicache</code>！","red"],
};
const COND_4C = { reuse_off: { label: "Reuse Off", color: "#94a3b8" }, fcfs_proxy_l1: { label: "FCFS Proxy (L1)", color: "#d97706" }, prefix_age_l1: { label: "Prefix-Age (L1)", color: "#8b5cf6" }, hybrid_value_age_l1: { label: "HybridVal (L1)", color: "#15803d" }, stock_l1_direct: { label: "Stock L1 (直连)", color: "#3b82f6" }, stock_hicache_direct: { label: "Stock HiCache", color: "#0284c7" }, hybrid_value_age_hicache: { label: "HybridVal+HiCache", color: "#0f766e" } };
function renderStage4C(sc) {
  const rows = DATA.stage4c.comparison[sc] || [], m = S4C_META[sc]; setAnalysis("s4c-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s4c-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_4C[d.condition].label, value: d.p50_mean, marker: d.p95_mean, markerColor: d.condition === "stock_l1_direct" && sc !== "boundary_short_unique" ? "#fca5a5" : "#cbd5e1", color: COND_4C[d.condition].color, bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"), anno: `p50 ${(d.p50_mean/1000).toFixed(2)}s · p95 ${(d.p95_mean/1000).toFixed(2)}s` })), { width: 615, labelW: 145, rightPad: 195, barH: 18, rowGap: 32 });
  document.getElementById("s4c-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_4C[d.condition].label, value: sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean, refLine: sc === "mixed_depth_1k_16k" ? 74.4 : d.theo_hit_pct, color: COND_4C[d.condition].color, bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"), anno: `${(sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean).toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s` })), { maxVal: 100, labelW: 145, rightPad: 155, barH: 18, rowGap: 32 });
  const thead = document.querySelector("#s4c-table thead"), tbody = document.querySelector("#s4c-table tbody"), win = sc === "boundary_short_unique" ? "stock_hicache_direct" : "hybrid_value_age_hicache";
  if (sc === "mixed_depth_1k_16k") {
    thead.innerHTML = `<tr><th>策略</th><th class="num">总命中</th><th class="num">深度16K命中</th><th class="num">深度 p50</th><th class="num">浅层 p50</th><th class="num">整体 p50 / p95</th><th class="num">RPS</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num">${d.hit_mean.toFixed(1)}%</td><td class="num"><span class="badge ${d.deep_hit_mean>70?'green':'amber'}">${d.deep_hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.deep_p50_mean.toFixed(0)}ms</strong></td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td><td class="num">${d.p50_mean.toFixed(0)} / <strong>${d.p95_mean.toFixed(0)}ms</strong></td><td class="num">${d.rps_mean.toFixed(2)}</td></tr>`).join("");
  } else {
    thead.innerHTML = `<tr><th>策略</th><th class="num">命中率 (理论 ${rows[0].theo_hit_pct}%)</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th class="num">最大等待</th><th class="num">RPS</th><th class="num">错误</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num"><span class="badge ${d.hit_mean>=rows[0].theo_hit_pct*0.9?'green':(d.hit_mean<25?'red':'amber')}">${d.hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.p50_mean.toFixed(0)}</strong></td><td class="num"><strong>${d.p95_mean.toFixed(0)}</strong></td><td class="num">${d.qmax_mean.toFixed(2)}s</td><td class="num"><strong>${d.rps_mean.toFixed(2)}</strong></td><td class="num"><span class="badge green">${d.errors}</span></td></tr>`).join("");
  }
}
function renderStage4CAblation() {
  const abl = DATA.stage4c.ablation, W = 540, H = 240, padL = 52, padR = 24, padT = 22, padB = 38, plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 48.0) * plotW, sy = y => padT + plotH - (y / 85.0) * plotH;
  let svg = "";
  for (let y = 0; y <= 80; y += 20) svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/><text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  for (let x = 0; x <= 45; x += 10) svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/><text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  svg += `<line x1="${padL}" y1="${sy(74.4).toFixed(1)}" x2="${W-padR}" y2="${sy(74.4).toFixed(1)}" stroke="#0f766e" stroke-width="1.8" stroke-dasharray="5 3"/><text x="${W-padR-4}" y="${sy(74.4)-6}" text-anchor="end" font-size="10" font-weight="700" fill="#0f766e">L2 HiCache 参考线（74.4% 深度命中, 15.1s p95）</text><text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">最大排队等待 qmax（秒，越低越公平）</text><text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">深度 16K 命中率 (%)</text>`;
  for (const d of abl) { const cx = sx(d.qmax_mean), cy = sy(d.deep_hit_mean), col = d.condition === "hybrid_value_age_capinf" ? "#dc2626" : (d.is_baseline ? "#d97706" : (d.condition === "hybrid_value_age_cap8p0" ? "#1d4ed8" : "#15803d")); svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="2"/>`; if (d.condition === "hybrid_value_age_capinf" || d.condition === "hybrid_value_age_cap8p0" || d.condition === "hybrid_value_age_cap15p0") { const right = d.condition === "hybrid_value_age_capinf"; svg += `<text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.condition==='hybrid_value_age_cap15p0'?14:-7)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.deep_hit_mean}%)</text>`; } }
  svg += `<text x="${sx(18.2)+8}" y="${sy(37.6)+14}" font-size="9.5" fill="#475569">聚团: FCFS / 2s / 5s / 8s (36.5–37.6%)</text>`;
  document.getElementById("s4c-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
  document.querySelector("#s4c-abl-table tbody").innerHTML = abl.map(d => `<tr class="${d.condition==='hybrid_value_age_capinf'?'warn-row':''}"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.deep_hit_mean.toFixed(1)}%</td><td class="num">${d.deep_p50_mean.toFixed(0)}ms</td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td><td class="num">${(d.p95_mean/1000).toFixed(1)}s</td><td class="num">${d.qmax_mean.toFixed(1)}s</td></tr>`).join("");
}
document.querySelectorAll("#s4c-tabs .tab-btn").forEach(btn => { btn.addEventListener("click", () => { document.querySelectorAll("#s4c-tabs .tab-btn").forEach(b => b.classList.remove("active")); btn.classList.add("active"); renderStage4C(btn.dataset.sc); }); });
function renderRawTable() {
  const st = document.getElementById("raw-stage").value, q = document.getElementById("raw-search").value.trim().toLowerCase();
  const filtered = DATA.raw.filter(r => (st === "all" || String(r.stage) === st) && (!q || r.run_id.toLowerCase().includes(q) || r.group.toLowerCase().includes(q) || r.condition.toLowerCase().includes(q) || r.pool.toLowerCase().includes(q) || r.status.toLowerCase().includes(q)));
  document.getElementById("raw-count").textContent = `显示 ${filtered.length} / ${DATA.raw.length} 条真实记录`;
  document.querySelector("#raw-table tbody").innerHTML = filtered.map(r => `<tr><td><span class="badge ${String(r.stage).startsWith('4')?'teal':'blue'}">S${esc(r.stage)}</span></td><td><code>${esc(r.run_id)}</code></td><td>${esc(r.group)}</td><td><code>${esc(r.condition)}</code></td><td style="font-size:0.79rem;white-space:nowrap">${esc(r.pool)}</td><td style="font-size:0.79rem">${esc(r.metric_main)}</td><td class="num">${r.hit_pct != null ? r.hit_pct.toFixed(1) + "%" : "n/a"}</td><td class="num">${r.errors > 0 ? `<span class="badge red">${r.errors}</span>` : "0"}</td><td><span class="badge ${r.status.startsWith('warn')?'red':(r.status==='adapted'?'amber':(r.status==='probe'?'purple':'green'))}">${esc(r.status)}</span></td></tr>`).join("");
}
document.getElementById("raw-stage").addEventListener("change", renderRawTable);
document.getElementById("raw-search").addEventListener("input", renderRawTable);
renderStage1(64); renderStage2("cache_pressure_workset"); renderStage3("a10g_g12_m026"); renderStage3Ablation();
renderStage4BAx1("slot_thrashing"); renderStage4BAx2("tool_delay"); renderStage4C("slot_thrash_g12"); renderStage4CAblation(); renderRawTable();
</script>
</body>
</html>
"""


def _write_report(template: str, payload: dict, out_path: Path) -> None:
    json_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = template.replace("__SHARED_CSS__", SHARED_CSS).replace("__REPORT_DATA_JSON__", json_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html):,} bytes, {len(payload['raw'])} real rows)")


def main() -> int:
    s1 = _load_jsonl(RAW / "stage1.jsonl")
    s2 = _load_jsonl(RAW / "stage2.jsonl")
    s3 = _load_jsonl(RAW / "stage3.jsonl")
    s4a = _load_jsonl(RAW / "stage4_probe.jsonl")
    s4b = _load_jsonl(RAW / "stage4b_diagnosis.jsonl")
    s4c = _load_jsonl(RAW / "stage4c_evaluation.jsonl")

    assert len(s1) == 48 and len(s2) == 100 and len(s3) == 63
    assert len(s4a) == 6 and len(s4b) == 102 and len(s4c) == 102

    base = {
        "stage1": aggregate_stage1(s1),
        "stage2": aggregate_stage2(s2),
        "stage3": aggregate_stage3(s3),
        "stage4a": aggregate_stage4a(s4a),
        "stage4c": aggregate_stage4c(s4c),
        "raw": compact_raw_rows(s1, s2, s3, s4a, s4b, s4c),
    }
    _write_report(HTML_TEMPLATE_EN, {**base, "stage4b": aggregate_stage4b(s4b, lang="en")}, OUT_HTML_EN)
    _write_report(HTML_TEMPLATE_CN, {**base, "stage4b": aggregate_stage4b(s4b, lang="cn")}, OUT_HTML_CN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
