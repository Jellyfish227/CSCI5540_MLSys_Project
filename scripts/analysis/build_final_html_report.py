"""Build teammate-oriented English (report/final_report.html) and Chinese (report/final_report_cn.html)
interactive HTML reports structured strictly around:
  1. What Problem We Focus On (Why 2024 -> 2026 Prefix Caching Changed)
  2. What We Implemented (Two Built System Components + Honest Scope)
  3. Experimental Results, Charts, Root-Cause Analysis & Conclusions (421 Real A100 Runs)

Reads ONLY measured rows from:
- Track A (2024, SGLang v0.1.5 + FP16 Llama-2-7B-Chat): stage1 (48), stage2 (100), stage3 (63)
- Track B (2026, SGLang 0.5.10.post1 + BF16 Qwen/Qwen3.5-9B): stage4_probe (6), stage4b (102), stage4c (102)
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
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
# Aggregators (100% Real Measured JSONL)
# ---------------------------------------------------------------------------

def aggregate_stage1(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["workload"], int(r["parallel"]), r["condition"])].append(r)
    short_labels = {"mmlu": "MMLU", "hellaswag": "HellaSwag", "mt_short": "MT-Short", "mt_long": "MT-Long"}
    summary = []
    for w in ("mmlu", "hellaswag", "mt_short", "mt_long"):
        for p in (64, 1):
            on, off = groups[(w, p, "reuse_on_lpm")], groups[(w, p, "reuse_off")]
            on_lat, off_lat = _mean_sd([r["latency_s"] for r in on]), _mean_sd([r["latency_s"] for r in off])
            on_pps, off_pps = _mean_sd([r["programs_per_s"] for r in on]), _mean_sd([r["programs_per_s"] for r in off])
            on_hit = _mean_sd([r["hit_rate"] for r in on], 100.0)
            speedup = on_pps["mean"] / off_pps["mean"] if p == 64 else off_lat["mean"] / on_lat["mean"]
            summary.append({
                "workload": w, "short_label": short_labels[w], "parallel": p, "n": len(on),
                "speedup": round(speedup, 2), "on_hit_pct": round(on_hit["mean"], 2),
                "on_pps_mean": round(on_pps["mean"], 2), "off_pps_mean": round(off_pps["mean"], 2),
            })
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
            on, off = by_key[(sw, exp, "reuse_on_lpm")], by_key[(sw, exp, "reuse_off")]
            on_t50, off_t50 = _mean_sd([r["ttft_p50_s"] for r in on], 1000.0), _mean_sd([r["ttft_p50_s"] for r in off], 1000.0)
            on_hit = _mean_sd([r["hit_rate"] for r in on], 100.0)
            on_rps, off_rps = _mean_sd([r["requests_per_s"] for r in on]), _mean_sd([r["requests_per_s"] for r in off])
            spd = off_t50["mean"] / on_t50["mean"] if (on_t50["mean"] and off_t50["mean"]) else None
            items.append({
                "experiment_name": exp, "short": _short_tag(sw, on[0]), "n": len(on),
                "kv_tokens": on[0]["max_total_num_token"],
                "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
                "on_hit_mean": round(on_hit["mean"], 1),
                "on_t50_mean": round(on_t50["mean"], 1), "off_t50_mean": round(off_t50["mean"], 1),
                "speedup": _r(spd, 2), "on_rps": round(on_rps["mean"], 2), "off_rps": round(off_rps["mean"], 2),
                "on_errors": sum(r["error_count"] for r in on),
            })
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
            t50, t95 = _mean_sd([r["ttft_p50_s"] for r in grp], 1000.0), _mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)
            hit, rps = _mean_sd([r["hit_rate"] for r in grp], 100.0), _mean_sd([r["requests_per_s"] for r in grp])
            qmax = _mean_sd([r["queue_wait_max_s"] for r in grp])
            entries.append({
                "condition": cond, "n": len(grp), "kv_tokens": grp[0]["max_total_num_token"],
                "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                "hit_mean": round(hit["mean"], 1), "t50_mean": round(t50["mean"], 1), "t95_mean": round(t95["mean"], 1),
                "rps_mean": round(rps["mean"], 2), "qmax_mean": round(qmax["mean"], 2),
                "oom_runs": sum(1 for r in grp if r["error_count"] > 0),
            })
        comp[sc] = entries

    fcfs_ref = next(e for e in comp["workset_g12_m024"] if e["condition"] == "reuse_on_fcfs_proxy")
    ablation = [{
        "label": "FCFS Proxy", "hit_mean": fcfs_ref["hit_mean"], "t50_mean": fcfs_ref["t50_mean"],
        "t95_mean": fcfs_ref["t95_mean"], "qmax_mean": fcfs_ref["qmax_mean"], "is_baseline": True,
    }]
    for cap in (2.0, 5.0, 8.0, 15.0, None):
        grp = [r for r in abl_rows if r["age_cap_s"] == cap]
        ablation.append({
            "label": "No Cap" if cap is None else f"{cap:.0f}s Cap",
            "hit_mean": round(_mean_sd([r["hit_rate"] for r in grp], 100.0)["mean"], 1),
            "t50_mean": round(_mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)["mean"], 1),
            "t95_mean": round(_mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)["mean"], 1),
            "qmax_mean": round(_mean_sd([r["queue_wait_max_s"] for r in grp])["mean"], 2),
            "is_baseline": False,
        })
    return {"comparison": comp, "ablation": ablation}


def aggregate_stage4a(rows: list[dict]) -> dict:
    split_cliff, curve = [], []
    for r in rows:
        if r["probe"] == "split_cliff":
            split_cliff.append({
                "strategy": r["strategy"],
                "siblings": [{"sibling": s["sibling"], "hit_pct": round(s["hit_rate"] * 100.0, 2), "ttft_ms": round(s["ttft_ms"], 1)} for s in r["siblings"]],
            })
        elif r["probe"] == "l1_l2_recompute_curve":
            curve.append({
                "prefix_len": r["prefix_len"], "label": f"{r['prefix_len']//1024}K",
                "recompute_ms": round(r["recompute_cold"]["ttft_ms"], 1),
                "l2_ms": round(r["l2_reload"]["ttft_ms"], 1),
                "l2_speedup": round(r["l2_speedup"], 2),
            })
    curve.sort(key=lambda x: x["prefix_len"])
    split_cliff.sort(key=lambda x: 0 if x["strategy"] == "no_buffer" else 1)
    return {"split_cliff": split_cliff, "curve": curve}


def aggregate_stage4b(rows: list[dict], lang: str = "en") -> dict:
    ratio_data = []
    for rk in ("ratio_0.08", "ratio_0.20", "ratio_0.40", "ratio_0.70", "ratio_0.90"):
        grp = [r for r in rows if r["sweep"] == "s4b_mamba_ratio" and r["experiment_name"] == rk]
        ratio_data.append({
            "ratio": grp[0]["mamba_full_memory_ratio"],
            "label": f"r={grp[0]['mamba_full_memory_ratio']:.2f} ({grp[0]['max_mamba_cache_size']} sl)",
            "mamba_slots": grp[0]["max_mamba_cache_size"], "kv_tokens": grp[0]["max_total_num_tokens"],
            "max_running": grp[0]["max_running_requests"],
            "hit_mean": round(_mean_sd([r["hit_rate"] for r in grp], 100.0)["mean"], 1),
            "p50_ms": round(_mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)["mean"], 1),
            "kv_max_pct": round(_mean_sd([r["full_token_usage_max"] for r in grp], 100.0)["mean"], 1),
            "mamba_max_pct": round(_mean_sd([r["mamba_usage_max"] for r in grp], 100.0)["mean"], 1),
        })

    slot_data = []
    for ek, glbl in (("g04_m36_kv262k", "g=4"), ("g12_m36_kv262k", "g=12"), ("g24_m36_kv262k", "g=24"), ("g32_m36_kv262k", "g=32")):
        on = [r for r in rows if r["sweep"] == "s4b_slot_thrashing" and r["experiment_name"] == ek and r["condition"] == "l1_mamba_radix"]
        off = [r for r in rows if r["sweep"] == "s4b_slot_thrashing" and r["experiment_name"] == ek and r["condition"] == "reuse_off"]
        on_p50, off_p50 = _mean_sd([r["ttft_p50_s"] for r in on], 1000.0)["mean"], _mean_sd([r["ttft_p50_s"] for r in off], 1000.0)["mean"]
        slot_data.append({
            "label": glbl, "n": len(on), "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
            "on_hit_mean": round(_mean_sd([r["hit_rate"] for r in on], 100.0)["mean"], 1),
            "on_p50_ms": round(on_p50, 1), "off_p50_ms": round(off_p50, 1), "speedup": round(off_p50 / on_p50, 2),
            "kv_max_pct": round(_mean_sd([r["full_token_usage_max"] for r in on], 100.0)["mean"], 1),
            "mamba_max_pct": round(_mean_sd([r["mamba_usage_max"] for r in on], 100.0)["mean"], 1),
        })

    md_order = (
        (("deep8_16k_shallow00_1k", "K=0 (纯深度)"), ("deep8_16k_shallow16_1k", "K=16 (1K噪声)"),
         ("deep8_16k_shallow48_1k", "K=48 (1K噪声)"), ("deep8_16k_shallow96_1k", "K=96 (1K噪声)"))
        if lang == "cn" else
        (("deep8_16k_shallow00_1k", "K=0 (Clean)"), ("deep8_16k_shallow16_1k", "K=16 (1K Noise)"),
         ("deep8_16k_shallow48_1k", "K=48 (1K Noise)"), ("deep8_16k_shallow96_1k", "K=96 (1K Noise)"))
    )
    mixed_data, base_p50 = [], None
    for ek, lbl in md_order:
        grp = [r for r in rows if r["sweep"] == "s4b_mixed_depth" and r["experiment_name"] == ek]
        dp50 = _mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)["mean"]
        if base_p50 is None:
            base_p50 = dp50
        mixed_data.append({
            "label": lbl, "n": len(grp),
            "overall_hit_pct": round(_mean_sd([r["hit_rate"] for r in grp], 100.0)["mean"], 1),
            "deep_hit_pct": round(_mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)["mean"], 1),
            "deep_p50_ms": round(dp50, 1), "deep_slowdown": round(dp50 / base_p50, 2),
            "shallow_p50_ms": _r(_mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)["mean"], 1),
            "kv_max_pct": round(_mean_sd([r["full_token_usage_max"] for r in grp], 100.0)["mean"], 1),
            "mamba_max_pct": round(_mean_sd([r["mamba_usage_max"] for r in grp], 100.0)["mean"], 1),
        })

    split_labels = (
        (("aligned", "Aligned (16K 根+8分支)"), ("mid_split", "Mid-Split (16K 共享前缀)"))
        if lang == "cn" else
        (("aligned", "Aligned (16K Root + 8 Branches)"), ("mid_split", "Mid-Split (16K Shared Prefix)"))
    )
    split_data = []
    for ek, elbl in split_labels:
        for cond in ("no_buffer", "extra_buffer"):
            grp = [r for r in rows if r["sweep"] == "s4b_split_strategy" and r["experiment_name"] == ek and r["condition"] == cond]
            split_data.append({
                "label": f"{cond} · {ek}", "experiment_label": elbl, "condition": cond, "n": len(grp),
                "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                "hit_pct": round(_mean_sd([r["hit_rate"] for r in grp], 100.0)["mean"], 1),
                "p50_ms": round(_mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)["mean"], 1),
                "p95_ms": round(_mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)["mean"], 1),
                "mamba_max_pct": round(_mean_sd([r["mamba_usage_max"] for r in grp], 100.0)["mean"], 1),
            })

    phase_data = []
    for ek, lbl in (("L4k_c04_g24", "4K, c=4"), ("L4k_c12_g24", "4K, c=12"), ("L16k_c04_g24", "16K, c=4"),
                    ("L16k_c12_g24", "16K, c=12"), ("L32k_c04_g24", "32K, c=4"), ("L32k_c12_g24", "32K, c=12"), ("L64k_c04_g16", "64K, c=4 (g=16)")):
        off = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "reuse_off")
        l1 = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "l1_only")
        hi = next(r for r in rows if r["sweep"] == "s4b_hicache_phase" and r["experiment_name"] == ek and r["condition"] == "l1_l2_hicache")
        phase_data.append({
            "experiment_name": ek, "label": lbl, "theo_hit_pct": round(hi["theoretical_hit_rate"] * 100.0, 1),
            "off_p50_ms": round(off["ttft_p50_s"] * 1000.0, 1), "off_rps": round(off["requests_per_s"], 2),
            "l1_hit_pct": round(l1["hit_rate"] * 100.0, 1), "l1_p50_ms": round(l1["ttft_p50_s"] * 1000.0, 1),
            "hi_hit_pct": round(hi["hit_rate"] * 100.0, 1), "hi_p50_ms": round(hi["ttft_p50_s"] * 1000.0, 1),
            "hi_rps": round(hi["requests_per_s"], 2), "speedup_vs_l1": round(l1["ttft_p50_s"] / max(1e-6, hi["ttft_p50_s"]), 2),
        })

    td_data = []
    for ek, lbl in (("g24_16k_d0p5", "d = 0.5s"), ("g24_16k_d2p0", "d = 2.0s"), ("g24_16k_d6p0", "d = 6.0s")):
        off = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers" and r["experiment_name"] == ek and r["condition"] == "reuse_off"]
        l1 = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers" and r["experiment_name"] == ek and r["condition"] == "l1_only"]
        hi = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers" and r["experiment_name"] == ek and r["condition"] == "l1_l2_hicache"]
        l1_p50, hi_p50 = _mean_sd([r["ttft_p50_s"] for r in l1], 1000.0)["mean"], _mean_sd([r["ttft_p50_s"] for r in hi], 1000.0)["mean"]
        l1_rps, hi_rps = _mean_sd([r["requests_per_s"] for r in l1])["mean"], _mean_sd([r["requests_per_s"] for r in hi])["mean"]
        td_data.append({
            "label": lbl, "n": len(hi),
            "off_p50_ms": round(_mean_sd([r["ttft_p50_s"] for r in off], 1000.0)["mean"], 1),
            "off_rps": round(_mean_sd([r["requests_per_s"] for r in off])["mean"], 2),
            "l1_hit_pct": round(_mean_sd([r["hit_rate"] for r in l1], 100.0)["mean"], 1),
            "l1_p50_ms": round(l1_p50, 1), "l1_rps": round(l1_rps, 2),
            "hi_hit_pct": round(_mean_sd([r["hit_rate"] for r in hi], 100.0)["mean"], 1),
            "hi_p50_ms": round(hi_p50, 1), "hi_rps": round(hi_rps, 2),
            "speedup_vs_l1": round(l1_p50 / hi_p50, 1), "rps_gain_vs_l1": round(hi_rps / l1_rps, 2),
        })

    return {
        "mamba_ratio": ratio_data, "slot_thrashing": slot_data, "mixed_depth": mixed_data,
        "split_strategy": split_data, "hicache_phase": phase_data, "tool_delay_tiers": td_data,
    }


def aggregate_stage4c(rows: list[dict]) -> dict:
    comp_rows = [r for r in rows if r["sweep"] == "comparison"]
    abl_rows = [r for r in rows if r["sweep"] == "ablation"]
    comp: dict[str, list[dict]] = {}
    for sc in ("slot_thrash_g12", "mixed_depth_1k_16k", "hicache_unique_g24", "boundary_short_unique"):
        entries = []
        for cid in ("reuse_off", "fcfs_proxy_l1", "prefix_age_l1", "hybrid_value_age_l1",
                    "stock_l1_direct", "stock_hicache_direct", "hybrid_value_age_hicache"):
            grp = [r for r in comp_rows if r["scenario"] == sc and r["condition"] == cid]
            entries.append({
                "condition": cid, "n": len(grp), "theo_hit_pct": round(grp[0]["theoretical_hit_rate"] * 100.0, 1),
                "hit_mean": round(_mean_sd([r["hit_rate"] for r in grp], 100.0)["mean"], 1),
                "p50_mean": round(_mean_sd([r["ttft_p50_s"] for r in grp], 1000.0)["mean"], 1),
                "p95_mean": round(_mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)["mean"], 1),
                "rps_mean": round(_mean_sd([r["requests_per_s"] for r in grp])["mean"], 2),
                "qmax_mean": round(_mean_sd([r["queue_wait_max_s"] for r in grp])["mean"], 2),
                "deep_hit_mean": _r(_mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)["mean"], 1),
                "deep_p50_mean": _r(_mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)["mean"], 1),
                "shallow_p50_mean": _r(_mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)["mean"], 1),
                "errors": sum(r["error_count"] for r in grp),
            })
        comp[sc] = entries

    ablation = []
    for cid, lbl, from_comp, is_base in (
        ("fcfs_proxy_l1", "FCFS Proxy (L1)", True, True),
        ("hybrid_value_age_cap2p0", "Cap 2s (DW=On)", False, False),
        ("hybrid_value_age_cap5p0", "Cap 5s (DW=On)", False, False),
        ("hybrid_value_age_cap8p0", "Cap 8s (DW=On)", False, False),
        ("hybrid_value_age_cap8p0_dw0", "Cap 8s (DW=Off)", False, False),
        ("hybrid_value_age_cap15p0", "Cap 15s (DW=On)", False, False),
        ("hybrid_value_age_capinf", "No Cap (DW=On)", False, False),
    ):
        grp = ([r for r in comp_rows if r["scenario"] == "mixed_depth_1k_16k" and r["condition"] == cid]
               if from_comp else [r for r in abl_rows if r["condition"] == cid])
        ablation.append({
            "condition": cid, "label": lbl, "is_baseline": is_base,
            "deep_hit_mean": round(_mean_sd([r.get("deep_hit_rate") for r in grp], 100.0)["mean"], 1),
            "deep_p50_mean": round(_mean_sd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)["mean"], 1),
            "shallow_p50_mean": round(_mean_sd([r.get("shallow_ttft_p50_s") for r in grp], 1000.0)["mean"], 1),
            "p95_mean": round(_mean_sd([r["ttft_p95_s"] for r in grp], 1000.0)["mean"], 1),
            "qmax_mean": round(_mean_sd([r["queue_wait_max_s"] for r in grp])["mean"], 2),
        })
    return {"comparison": comp, "ablation": ablation}


def compact_raw_rows(s1, s2, s3, s4a, s4b, s4c) -> list[dict]:
    compact = []
    for r in s1:
        compact.append({"stage": "1", "run_id": r["run_id"], "group": f"{r['workload']} (p={r['parallel']})", "condition": r["condition"], "pool": "119,411 KV", "metric_main": f"lat={r['latency_s']:.2f}s | {r['programs_per_s']:.2f} prog/s", "hit_pct": round(r["hit_rate"]*100, 2) if r["hit_rate"] is not None else None, "errors": 0, "status": "adapted"})
    for r in s2:
        t50, t95 = (r["ttft_p50_s"] or 0)*1000, (r["ttft_p95_s"] or 0)*1000
        compact.append({"stage": "2", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['experiment_name']}", "condition": r["condition"], "pool": f"{r['max_total_num_token']:,} KV", "metric_main": f"p50={t50:.1f}ms | p95={t95:.1f}ms | {r['requests_per_s']:.2f} req/s", "hit_pct": round(r["hit_rate"]*100, 1) if r["hit_rate"] is not None else None, "errors": r["error_count"], "status": "warn:"+",".join(r["server_warnings"]) if r["server_warnings"] else "ok"})
    for r in s3:
        t50, t95, qmax = (r["ttft_p50_s"] or 0)*1000, (r["ttft_p95_s"] or 0)*1000, r["queue_wait_max_s"] or 0
        cond = r["condition"] + ("" if r["sweep"] != "age_ablation" else (" (no_cap)" if r["age_cap_s"] is None else f" (cap={r['age_cap_s']}s)"))
        compact.append({"stage": "3", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['experiment_name']}", "condition": cond, "pool": f"{r['max_total_num_token']:,} KV", "metric_main": f"p50={t50:.1f}ms | p95={t95:.1f}ms | qmax={qmax:.2f}s | {r['requests_per_s']:.2f} req/s", "hit_pct": round(r["hit_rate"]*100, 1) if r["hit_rate"] is not None else None, "errors": r["error_count"], "status": "warn:"+",".join(r["server_warnings"]) if r["server_warnings"] else "ok"})
    for idx, r in enumerate(s4a, start=1):
        st = r["startup"]
        pool = f"{st['max_mamba_cache_size']} Mamba / {st['max_total_num_tokens']//1000}K KV"
        if r["probe"] == "split_cliff":
            sib_hits = "/".join(f"{s['hit_rate']*100:.0f}%" for s in r["siblings"])
            compact.append({"stage": "4A", "run_id": f"s4a-probe-{idx}-split-{r['strategy']}", "group": "split_cliff (L=4096, 3 siblings)", "condition": r["strategy"], "pool": pool, "metric_main": f"sib hits={sib_hits} | max_run={st['max_running_requests']}", "hit_pct": round(r["siblings"][-1]["hit_rate"]*100.0, 1), "errors": 0, "status": "probe"})
        else:
            compact.append({"stage": "4A", "run_id": f"s4a-probe-{idx}-curve-L{r['prefix_len']//1024}k", "group": f"l1_l2_recompute_curve (L={r['prefix_len']//1024}K)", "condition": "hicache_direct", "pool": pool, "metric_main": f"recomp={r['recompute_cold']['ttft_ms']:.0f}ms | L1={r['l1_hit']['ttft_ms']:.0f}ms | L2={r['l2_reload']['ttft_ms']:.0f}ms ({r['l2_speedup']:.1f}×)", "hit_pct": round(r["l2_reload"]["hit_rate"]*100.0, 1), "errors": 0, "status": "probe"})
    for r in s4b:
        t50, t95 = (r["ttft_p50_s"] or 0)*1000, (r["ttft_p95_s"] or 0)*1000
        compact.append({"stage": "4B", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['experiment_name']}", "condition": r["condition"], "pool": f"{r['max_mamba_cache_size']} sl / {r['max_total_num_tokens']//1000}K KV", "metric_main": f"p50={t50:.0f}ms | p95={t95:.0f}ms | {r['requests_per_s']:.2f} req/s | M/K={int(round((r.get('mamba_usage_max') or 0)*100))}%/{int(round((r.get('full_token_usage_max') or 0)*100))}%", "hit_pct": round(r["hit_rate"]*100, 1) if r["hit_rate"] is not None else None, "errors": r["error_count"], "status": "warn:"+",".join(r["server_warnings"]) if r["server_warnings"] else "ok"})
    for r in s4c:
        t50, t95 = (r["ttft_p50_s"] or 0)*1000, (r["ttft_p95_s"] or 0)*1000
        extra = f" | deep={r['deep_ttft_p50_s']*1000:.0f}ms" if (r.get("deep_ttft_p50_s") is not None and r["scenario"] == "mixed_depth_1k_16k") else ""
        compact.append({"stage": "4C", "run_id": r["run_id"], "group": f"{r['sweep']} / {r['scenario']}", "condition": r["condition"], "pool": f"{r['max_mamba_cache_size']} sl / {r['max_total_num_tokens']//1000}K KV" + (" +Hi" if r.get("enable_hierarchical_cache") else ""), "metric_main": f"p50={t50:.0f}ms | p95={t95:.0f}ms{extra} | {r['requests_per_s']:.2f} req/s", "hit_pct": round(r["hit_rate"]*100, 1) if r["hit_rate"] is not None else None, "errors": r["error_count"], "status": "warn:"+",".join(r["server_warnings"]) if r["server_warnings"] else "ok"})
    return compact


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
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Noto Sans SC", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.66; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.86em; background: var(--surface-alt); padding: 0.12em 0.36em; border-radius: 5px; border: 1px solid var(--border); }
  pre { background: #0f172a; color: #e2e8f0; padding: 15px 18px; border-radius: 10px; overflow-x: auto; font-size: 0.83rem; line-height: 1.5; }
  pre code { background: none; border: none; color: inherit; padding: 0; }
  .topnav { position: sticky; top: 0; z-index: 50; background: rgba(255,255,255,0.95); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); padding: 0 22px; }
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
  .hero h1 { margin: 0 0 10px; font-size: clamp(1.58rem, 2.9vw, 2.35rem); line-height: 1.24; letter-spacing: -0.015em; max-width: 1050px; }
  .hero-sub { margin: 0 0 18px; font-size: 0.97rem; color: #dbeafe; max-width: 980px; }
  .team-bar { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.83rem; color: #e2e8f0; margin-bottom: 22px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 13px; }
  .kpi-card { background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2); border-radius: 12px; padding: 14px 16px; }
  .kpi-val { font-size: 1.48rem; font-weight: 800; color: #fff; }
  .kpi-lbl { font-size: 0.8rem; color: #cbd5e1; margin-top: 3px; }
  main { max-width: 1260px; margin: 0 auto; padding: 26px 22px 80px; }
  section { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); box-shadow: var(--shadow); padding: 26px 28px; margin-bottom: 24px; }
  section.part-1 { border-top: 4px solid var(--purple); }
  section.part-2 { border-top: 4px solid var(--accent); }
  section.part-3 { border-top: 4px solid var(--teal); }
  section h2 { margin: 0 0 6px; font-size: 1.38rem; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .sec-tag { font-size: 0.74rem; font-weight: 800; letter-spacing: 0.04em; padding: 3px 10px; border-radius: 6px; background: var(--accent-soft); color: var(--accent); }
  .sec-tag.teal { background: var(--teal-soft); color: var(--teal); }
  .sec-tag.purple { background: var(--purple-soft); color: var(--purple); }
  .sec-desc { color: var(--muted); margin: 0 0 18px; font-size: 0.94rem; }
  h3 { margin: 24px 0 10px; font-size: 1.07rem; color: var(--ink); border-bottom: 1px solid var(--border); padding-bottom: 5px; }
  .card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; margin: 14px 0 18px; }
  .info-card { border: 1px solid var(--border); border-radius: 11px; padding: 16px 18px; background: #fff; }
  .info-card.blue { border-top: 3px solid var(--accent); background: #f8fbff; }
  .info-card.teal { border-top: 3px solid var(--teal); background: #f3fdfb; }
  .info-card.amber { border-top: 3px solid var(--amber); background: #fffdf5; }
  .info-card.purple { border-top: 3px solid var(--purple); background: #faf7ff; }
  .info-card h4 { margin: 0 0 8px; font-size: 0.98rem; color: var(--ink); }
  .info-card p, .info-card li { font-size: 0.87rem; color: #334155; margin: 0 0 6px; }
  .info-card ul { margin: 6px 0 0; padding-left: 18px; }
  .step-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 12px 0; }
  .step-card { border: 1px solid var(--border); border-radius: 9px; padding: 12px 14px; background: var(--surface-alt); }
  .step-card .sn { font-size: 0.74rem; font-weight: 800; color: var(--accent); text-transform: uppercase; }
  .step-card h5 { margin: 3px 0 5px; font-size: 0.91rem; }
  .step-card p { margin: 0; font-size: 0.83rem; color: var(--muted); }
  .analysis-box { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin: 14px 0 6px; padding: 14px 16px; border-radius: 10px; background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid var(--teal); }
  .analysis-box.blue { border-left-color: var(--accent); }
  .analysis-box.red { border-left-color: var(--red); background: #fef2f2; }
  .analysis-col h5 { margin: 0 0 5px; font-size: 0.84rem; font-weight: 800; color: var(--ink); }
  .analysis-col p { margin: 0; font-size: 0.86rem; color: #334155; }
  .callout { border-radius: 10px; padding: 13px 17px; margin: 14px 0; border-left: 4px solid var(--accent); background: var(--surface-alt); font-size: 0.9rem; }
  .callout.amber { border-left-color: var(--amber); background: #fffbeb; }
  .callout.red { border-left-color: var(--red); background: #fef2f2; }
  .callout.teal { border-left-color: var(--teal); background: #f0fdfa; }
  .badge { display: inline-block; font-size: 0.73rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
  .badge.green { background: var(--green-soft); color: var(--green); }
  .badge.teal { background: var(--teal-soft); color: var(--teal); }
  .badge.amber { background: var(--amber-soft); color: var(--amber); }
  .badge.red { background: var(--red-soft); color: var(--red); }
  .badge.blue { background: var(--accent-soft); color: var(--accent); }
  .badge.purple { background: var(--purple-soft); color: var(--purple); }
  .tabs { display: flex; flex-wrap: wrap; gap: 7px; margin: 10px 0 14px; }
  .tab-btn { border: 1px solid var(--border); background: var(--surface-alt); color: var(--muted); padding: 7px 13px; border-radius: 8px; font-size: 0.84rem; font-weight: 600; cursor: pointer; transition: all 0.15s ease; }
  .tab-btn:hover { background: #e2e8f0; color: var(--ink); }
  .tab-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .part-3 .tab-btn.active { background: var(--teal); border-color: var(--teal); color: #fff; }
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
# ENGLISH TEAMMATE EXPLAINER -> report/final_report.html
# Storyline: 1. Problem -> 2. What We Implemented -> 3. Results & Analysis
# ---------------------------------------------------------------------------

HTML_TEMPLATE_EN = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CSCI5540 Teammate Guide &amp; Empirical Report — Problem, System Built, and 421-Run Evidence</title>
<style>__SHARED_CSS__</style>
</head>
<body>

<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">CSCI5540 Group 7 · <span>Agentic Prefix Caching (2024 → 2026)</span></div>
    <div class="navlinks">
      <a href="#problem">1. The Problem</a>
      <a href="#built">2. What We Built</a>
      <a href="#results-a" class="hi">3A. 2024 Evidence</a>
      <a href="#results-b" class="hi">3B. 2026 Dual-Pool</a>
      <a href="#results-hi" class="hi">3C. HiCache &amp; 4C</a>
      <a href="#synthesis">4. Playbook &amp; Q&amp;A</a>
      <a href="#explorer">Raw Data (421)</a>
      <a href="final_report_cn.html" class="lang-btn">中文版</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">CSCI5540 Machine Learning Systems · CUHK Fall 2026 · Teammate Explainer &amp; Interactive Evidence Guide</div>
    <h1>Agentic Prefix Caching Across Two Serving Eras:<br/>Problem, Gateway Admission System, and 421 Real A100 Experiments</h1>
    <p class="hero-sub">
      Built specifically so every teammate can understand the entire project cleanly from first principles:
      <strong>(1) What exact problem we focus on</strong> →
      <strong>(2) What real systems and tools we built for it</strong> →
      <strong>(3) What all 421 real GPU measurements prove</strong> (charts first, followed by data interpretation, source-verified root causes, and honest limits).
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
        <div class="kpi-val">2 Built Systems</div>
        <div class="kpi-lbl">Multi-turn Agentic Replay/Diagnostic Harness + Zero-Invasive Gateway Admission Controller</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">421 Real A100 Runs</div>
        <div class="kpi-lbl">Track A (2024 Llama-2 + v0.1.5: 211) + Track B (2026 Qwen3.5 + 0.5.10: 210 · 0 errors)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">89.2% → 0.0% Cliff</div>
        <div class="kpi-lbl">Mamba slot thrashing collapses reuse even while 79% of Full-KV VRAM sits empty; 1K slows 16K 3.84×</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">45.2× · -40.8% p95</div>
        <div class="kpi-lbl">L2 HiCache rescues g=24 unique sessions (45.2×); HybridVal+HiCache cuts p95 tail up to 40.8%</div>
      </div>
    </div>
  </div>
</header>

<main>

<!-- ====================================================================== -->
<!-- PART 1: WHAT PROBLEM DO WE FOCUS ON? -->
<!-- ====================================================================== -->
<section id="problem" class="part-1">
  <h2><span class="sec-tag purple">Part 1 · The Problem</span> What Exact MLSys Problem Are We Studying?</h2>
  <p class="sec-desc">
    Start here to build crystal-clear intuition. Our project does <em>not</em> merely compare two SGLang versions—it asks a fundamental systems question: <strong>how do multi-turn LLM agent workloads break prefix caching, and how do those failures change when models evolve from 2024 pure Transformers to 2026 hybrid linear/full-attention architectures?</strong>
  </p>

  <div class="card-grid">
    <div class="info-card purple">
      <h4>1. Why Multi-Turn Agents Stress Prefix Caching</h4>
      <p>Unlike single-turn chatbots, real LLM agents execute multi-turn loops: <code>System Prompt + Tool Schemas + Growing History → LLM Prefill → External Tool Pause (0.5–6s) → Next Turn</code>.</p>
      <p>Every turn resends 80%–98% identical prefix tokens. Recomputing them wastes massive GPU FLOPs and spikes Time-To-First-Token (TTFT)—yet during tool pauses, competing sessions fight over finite GPU cache slots.</p>
    </div>
    <div class="info-card blue">
      <h4>2. The 2024 Era Mental Model (Pure Transformer)</h4>
      <p>In 2024 (<code>Llama-2-7B + SGLang v0.1.5</code>), KV cache is a <strong>"splittable loose-leaf book"</strong> costing <code>512 KiB/tok</code>.</p>
      <ul>
        <li><strong>Good:</strong> Any shared prefix position can be sliced and reused freely.</li>
        <li><strong>Bad:</strong> Tight single-pool GPU VRAM causes severe LRU thrashing and decode OOMs under high concurrency—and unique-prefix tool pauses hit a hard wall.</li>
      </ul>
    </div>
    <div class="info-card teal">
      <h4>3. The 2026 Era Shift (Hybrid Attention + Tiered Cache)</h4>
      <p>In 2026 (<code>Qwen/Qwen3.5-9B</code>, 3:1 Gated DeltaNet + Full Attention + <code>SGLang 0.5.10.post1</code>), Full-KV shrinks <strong>16×</strong> (<code>32 KiB/tok</code>), while linear layers store an <strong>indivisible "game save-point"</strong> (1 Mamba slot = <code>48.1 MiB</code> = 1,539 KV tokens).</p>
      <ul>
        <li><strong>New Question:</strong> Does 16× smaller KV solve caching? Or do scarce, indivisible Mamba slots + L2 Host DRAM (<code>HiCache</code>) create brand-new failure modes and invert scheduling design?</li>
      </ul>
    </div>
  </div>

  <!-- Visual State Asymmetry Diagram -->
  <div class="chart-card">
    <div class="chart-title">Visualizing the Architectural Shift: Measured Per-Unit Cache State Cost (Stage 4A Hardware Probe)</div>
    <div class="chart-sub">Real hardware measurements on NVIDIA A100 80GB: 16× smaller per-token KV comes paired with heavyweight, indivisible 48.1 MiB recurrent state slots.</div>
    <svg viewBox="0 0 1060 112" xmlns="http://www.w3.org/2000/svg">
      <text x="12" y="28" font-size="11.5" font-weight="700" fill="#1e293b">Llama-2-7B (2024 · 32L Pure MHA)</text>
      <rect x="255" y="13" width="610" height="22" rx="4" fill="#94a3b8"/>
      <text x="875" y="29" font-size="11.5" font-weight="800" fill="#334155">512.0 KiB / token</text>

      <text x="12" y="62" font-size="11.5" font-weight="700" fill="#0f766e">Qwen3.5-9B Full-KV (2026 · 8L)</text>
      <rect x="255" y="47" width="38" height="22" rx="4" fill="#0f766e"/>
      <text x="303" y="63" font-size="11.5" font-weight="800" fill="#0f766e">32.0 KiB / token (16.0× smaller!)</text>

      <text x="12" y="96" font-size="11.5" font-weight="700" fill="#b91c1c">Qwen3.5-9B Mamba Slot (24L)</text>
      <rect x="255" y="81" width="480" height="22" rx="4" fill="#dc2626"/>
      <text x="745" y="97" font-size="11.5" font-weight="800" fill="#b91c1c">48.1 MiB / slot (= 1,539 KV tok · Indivisible)</text>
    </svg>
  </div>

  <h3>Our Four Concrete Research Questions (RQ1–RQ4)</h3>
  <div class="step-grid">
    <div class="step-card"><div class="sn">RQ1 · 2024 Baseline</div><h5>Reproduce &amp; Isolate Single-Pool Limits</h5><p>Verify RadixAttention on pinned v0.1.5, diagnose single-pool KV LRU thrashing &amp; OOMs, and map the boundary of L1 front-end admission.</p></div>
    <div class="step-card"><div class="sn">RQ2 · 2026 Dual-Pool</div><h5>Uncover Hybrid-Attention Traps</h5><p>Measure dual-pool memory partitioning, Mamba slot-bound thrashing, 1K+16K mixed-depth eviction, and non-splittable fork cliffs.</p></div>
    <div class="step-card"><div class="sn">RQ3 · Tiered HiCache</div><h5>Map L1 vs. L2 vs. Linear Recompute</h5><p>Test whether 16× smaller KV lets PCIe Gen4×16 Host DRAM (<code>HiCache</code>) solve 2024's <code>g=24</code> dead end, and locate the L2 capacity cliff.</p></div>
    <div class="step-card"><div class="sn">RQ4 · Scheduling Shift</div><h5>Coordinate Gateway &amp; Tiered Engine</h5><p>Evaluate 7 baselines under modern zero-OOM SGLang: measure p50/p95 trade-offs, ablations, and honest negative boundaries.</p></div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- PART 2: WHAT DID WE IMPLEMENT? -->
<!-- ====================================================================== -->
<section id="built" class="part-2">
  <h2><span class="sec-tag">Part 2 · What We Implemented</span> Two Built System Components &amp; Controlled Two-Era Platform</h2>
  <p class="sec-desc">
    To answer RQ1–RQ4 rigorously without breaking upstream engine fairness, we deliberately avoided rewriting CUDA kernels or hacking SGLang's internal cache manager. Instead, we designed, implemented, and unit-tested <strong>two reusable system components</strong> sitting cleanly outside unmodified upstream SGLang.
  </p>

  <!-- System Architecture SVG -->
  <div class="chart-card" style="margin-bottom:16px;">
    <div class="chart-title">End-to-End Architecture of What We Built (Deployed Unmodified Over Both 2024 &amp; 2026 SGLang Backends)</div>
    <div class="chart-sub">All TTFT measurements start at request eligibility (<code>t_eligible</code>), strictly including every millisecond of gateway queue wait.</div>
    <svg viewBox="0 0 1120 205" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
      </defs>
      <!-- Component 1 -->
      <rect x="10" y="18" width="305" height="168" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="24" y="40" font-size="11.5" font-weight="800" fill="#1d4ed8">BUILT COMPONENT 1 · BENCHMARK HARNESS</text>
      <text x="24" y="58" font-size="10.2" font-weight="700" fill="#334155">scripts/stage2/ &amp; scripts/stage4/ (28 Unit Tests)</text>
      <text x="24" y="80" font-size="10.5" fill="#0f172a">• Tokenizer-verified exact prefix traces</text>
      <text x="24" y="99" font-size="10.5" fill="#0f172a">• Multi-turn tool-delay &amp; arrival injection</text>
      <text x="24" y="118" font-size="10.5" fill="#0f172a">• Mixed-depth (1K+16K) &amp; branch-split traces</text>
      <text x="24" y="137" font-size="10.5" fill="#0f172a">• Streaming TTFT from t_eligible (no hidden wait)</text>
      <text x="24" y="156" font-size="10.5" fill="#0f172a">• Live Prometheus dual-pool Mamba/KV telemetry</text>

      <line x1="315" y1="102" x2="352" y2="102" stroke="#334155" stroke-width="2.2" marker-end="url(#arr2)"/>

      <!-- Component 2 -->
      <rect x="356" y="18" width="355" height="168" rx="10" fill="#f0fdf4" stroke="#15803d" stroke-width="2.2"/>
      <text x="370" y="40" font-size="11.5" font-weight="800" fill="#15803d">BUILT COMPONENT 2 · GATEWAY CONTROLLER</text>
      <text x="370" y="58" font-size="10.2" font-weight="700" fill="#334155">PrefixAge (S3) → HybridValueAgeAdmission (S4C)</text>
      <text x="370" y="81" font-size="10.5" fill="#0f172a">1. Concurrency Cap (c): bounds active GPU slots</text>
      <text x="370" y="101" font-size="10.5" fill="#0f172a">2. Age-Cap Guard (age_cap_s): promotes waiting</text>
      <text x="382" y="117" font-size="10.2" fill="#475569">cold/shallow turns before p95 starvation spikes</text>
      <text x="370" y="137" font-size="10.5" fill="#0f172a">3. Warm + Depth-FLOP Priority: favors resident</text>
      <text x="382" y="153" font-size="10.2" fill="#475569">sessions &amp; deep 16K states over cheap 1K bursts</text>
      <text x="370" y="173" font-size="10.2" font-weight="700" fill="#15803d">Zero engine edits · Coordinates cleanly with L2 HiCache</text>

      <line x1="711" y1="68" x2="752" y2="68" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arr2)"/>
      <line x1="711" y1="138" x2="752" y2="138" stroke="#0f766e" stroke-width="2" marker-end="url(#arr2)"/>

      <!-- Track A Backend -->
      <rect x="756" y="18" width="352" height="78" rx="9" fill="#f8fafc" stroke="#1d4ed8" stroke-width="1.8"/>
      <text x="770" y="39" font-size="11" font-weight="800" fill="#1d4ed8">UNMODIFIED TRACK A (2024 · 211 Runs)</text>
      <text x="770" y="58" font-size="10.2" fill="#1e293b">SGLang v0.1.5 (501f9444) + FP16 Llama-2-7B</text>
      <text x="770" y="76" font-size="10" fill="#475569">Single-pool GPU RadixCache · 1× A100 80GB</text>

      <!-- Track B Backend -->
      <rect x="756" y="108" width="352" height="78" rx="9" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/>
      <text x="770" y="129" font-size="11" font-weight="800" fill="#0f766e">UNMODIFIED TRACK B (2026 · 210 Runs)</text>
      <text x="770" y="148" font-size="10.2" fill="#1e293b">SGLang 0.5.10.post1 + BF16 Qwen/Qwen3.5-9B</text>
      <text x="770" y="166" font-size="10" fill="#475569">Dual-pool MambaRadixCache + L2 Host HiCache (direct IO)</text>
    </svg>
  </div>

  <div class="card-grid">
    <div class="info-card blue">
      <h4>How Our Gateway Decides Which Request Runs Next</h4>
      <p>Whenever a GPU dispatch slot opens (<code>in_flight &lt; c</code>), our controller picks from ready queued turns in strict 4-tier priority order:</p>
      <ul>
        <li><strong>Tier 1 (Starvation Guard):</strong> Any turn waiting ≥ <code>age_cap_s</code> goes immediately (oldest first) — directly bounding p95 tail latency.</li>
        <li><strong>Tier 2 (Warm Active Session):</strong> A returning turn whose session is already hot in the recent LRU window (weighted by prompt depth/FLOPs in Stage 4C).</li>
        <li><strong>Tier 3 (Warm Shared Prefix Group):</strong> A sibling session sharing a hot system/tool prefix.</li>
        <li><strong>Tier 4 (Cold Admission):</strong> Deep high-value prefixes first (when depth-weighted), else FCFS.</li>
      </ul>
    </div>
    <div class="info-card amber">
      <h4>Why We Kept SGLang Unmodified (Scope Honesty)</h4>
      <p>A common question from teammates: <em>"Did we build a new serving engine?"</em> <strong>No—and that is an intentional strength, not a weakness:</strong></p>
      <ul>
        <li>Upstream SGLang serves as an unmodified, production-grade ground truth so every single comparison against <code>stock_l1</code> and <code>stock_hicache</code> is 100% apples-to-apples.</li>
        <li>Gateway-level admission can be deployed immediately in front of existing vLLM/SGLang clusters with zero kernel maintenance risk.</li>
        <li>Our built diagnostic harness + telemetry pipeline uncovered source-level cache mechanics that black-box benchmarks miss completely.</li>
      </ul>
    </div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- PART 3A: EXPERIMENTAL RESULTS — TRACK A (2024) -->
<!-- ====================================================================== -->
<section id="results-a" class="part-3">
  <h2><span class="sec-tag">Part 3A · Evidence (2024)</span> Track A Results: Baseline, Single-Pool Cliff, Gateway Fix &amp; <code>g=24</code> Wall (211 Runs)</h2>
  <p class="sec-desc">
    Every result below follows the same logic: <strong>look at the interactive chart first → read the 3-column data analysis &amp; root cause → see what it proves</strong>.
  </p>

  <h3>3.1 Stage 1 Reproduction (48 Runs · Adapted A100 Baseline)</h3>
  <div class="tabs" id="s1-tabs">
    <button class="tab-btn active" data-par="64">Throughput Mode (--parallel 64)</button>
    <button class="tab-btn" data-par="1">Latency Mode (--parallel 1)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">Measured Speedup (On vs. Off) &amp; Published Cross-System Context</div><div class="chart-sub">Orange = our single-engine adapted on/off measurements; gray = paper cross-system reference.</div><div id="s1-speedup-chart"></div></div>
    <div class="chart-card"><div class="chart-title">RadixCache Hit Rate vs. Paper Fig. 13 Range (50%–99%)</div><div class="chart-sub">All 24 <code>reuse_off</code> runs = 0.00% hit; accuracy matches within 0.001–0.005.</div><div id="s1-hit-chart"></div></div>
  </div>
  <div class="analysis-box blue">
    <div class="analysis-col"><h5>📊 What the Chart Shows</h5><p>Prefill-heavy tasks gain strongly (<strong>MMLU 4.59×</strong>, <strong>HellaSwag 21.94×</strong>); long multi-turn chat (MT-Long) stays at <strong>1.16×</strong> despite <strong>74.4%</strong> hit rate.</p></div>
    <div class="analysis-col"><h5>🔬 Why It Happens</h5><p>Amdahl's Law: ~30K decode tokens dominate MT-Long wall time. Moreover, A100's 119K default KV pool incurs <strong>zero eviction</strong> in Stage 1.</p></div>
    <div class="analysis-col"><h5>💡 Proof &amp; Next Step</h5><p>Confirms our pinned v0.1.5 baseline matches NeurIPS '24 qualitatively, and proves we must apply explicit KV-capacity stress in Stage 2.</p></div>
  </div>

  <h3>3.2 Stage 2 Agent Diagnosis (100 Runs · 7 Controlled Sweeps)</h3>
  <div class="tabs" id="s2-tabs">
    <button class="tab-btn active" data-sweep="cache_pressure_workset">Working-Set Cliff g=1→24 (n=3)</button>
    <button class="tab-btn" data-sweep="cache_pressure_capacity">KV Capacity Recovery (n=3)</button>
    <button class="tab-btn" data-sweep="tool_delay">Tool Delay (n=3)</button>
    <button class="tab-btn" data-sweep="concurrency">Concurrency &amp; OOM</button>
    <button class="tab-btn" data-sweep="trajectory_turns">Trajectory Turns</button>
    <button class="tab-btn" data-sweep="prefix_length">Cold-Burst Stampede</button>
    <button class="tab-btn" data-sweep="arrival_rate">Fixed Arrival Rate</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">TTFT p50 Comparison (ms, Lower Better · Includes Queue Wait)</div><div class="chart-sub">Gray = <code>reuse_off</code>; Orange = <code>reuse_on_lpm</code>; Red = OOM crash.</div><div id="s2-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">Achieved Cache Hit Rate vs. Infinite-Cache Theoretical Bound</div><div class="chart-sub">Gap to dashed vertical line quantifies LRU eviction loss.</div><div id="s2-hit-chart"></div></div>
  </div>
  <div id="s2-analysis" class="analysis-box blue"></div>
  <div class="table-wrap"><table id="s2-table"><thead><tr><th>Config</th><th class="num">n</th><th class="num">KV Pool</th><th class="num">On p50</th><th class="num">Off p50</th><th class="num">Speedup</th><th class="num">Hit / Theo</th><th class="num">RPS On/Off</th><th class="num">Err</th></tr></thead><tbody></tbody></table></div>

  <h3>3.3 Stage 3 Gateway Controller Evaluation &amp; <code>g=24</code> Wall (63 Runs)</h3>
  <div class="tabs" id="s3-tabs">
    <button class="tab-btn active" data-sc="a10g_g12_m026">A10G Budget (g=12, 16.1K)</button>
    <button class="tab-btn" data-sc="workset_g12_m024">Tight KV (g=12, 12.8K)</button>
    <button class="tab-btn" data-sc="tool_delay_g8_m024">Staggered + Delay (g=8)</button>
    <button class="tab-btn" data-sc="workset_g24_m024">🔥 Dead End: g=24 Unique</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">Four-Way TTFT p50 (Solid) &amp; p95 (Extension, ms)</div><div class="chart-sub">Red marks <code>stock_lpm</code> OOM crashes (8/12 runs failed).</div><div id="s3-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">Cache Hit Rate (%) &amp; Throughput (req/s)</div><div class="chart-sub"><code>Prefix-Age</code> hits 84.6% with 0 OOM on shared workloads, but stalls at 8.8% on unique <code>g=24</code>.</div><div id="s3-hit-chart"></div></div>
  </div>
  <div id="s3-analysis" class="analysis-box blue"></div>
  <div class="grid-2" style="margin-top:14px;">
    <div class="chart-card"><div class="chart-title">Age-Cap Fairness Pareto Frontier (<code>workset_g12_m024</code>, n=3)</div><div class="chart-sub"><code>2s Cap</code> strictly dominates FCFS; <code>8s Cap</code> keeps 97.6% of max hit with 32% lower max wait.</div><div id="s3-pareto-chart"></div></div>
    <div class="chart-card"><div class="chart-title">TTFT p50 vs. p95 Across Age Caps (ms)</div><div class="chart-sub">Shows smooth, predictable locality-vs.-fairness control.</div><div id="s3-age-ttft-chart"></div></div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- PART 3B: EXPERIMENTAL RESULTS — TRACK B DUAL-POOL TRAPS (60 RUNS) -->
<!-- ====================================================================== -->
<section id="results-b" class="part-3">
  <h2><span class="sec-tag teal">Part 3B · Evidence (2026 Axis 1)</span> Track B Results: Three Hybrid-Attention Dual-Pool Traps (60 Runs)</h2>
  <p class="sec-desc">
    Moving our harness to <code>Qwen/Qwen3.5-9B + SGLang 0.5.10.post1</code> disproves the intuition that 16× smaller KV eliminates caching pressure. Explore all four controlled sweeps below.
  </p>

  <div class="tabs" id="s4b-ax1-tabs">
    <button class="tab-btn active" data-tab="slot_thrashing">Trap #1: 0% Hit with 79% KV Free</button>
    <button class="tab-btn" data-tab="mamba_ratio">Dual-Pool Ratio U-Curve</button>
    <button class="tab-btn" data-tab="mixed_depth">Trap #2: 1K Noise Slows 16K 3.84×</button>
    <button class="tab-btn" data-tab="split_cliff">Trap #3: Split Cliff (4K vs 16K)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title" id="s4b1-c1-title">Chart 1</div><div class="chart-sub" id="s4b1-c1-sub"></div><div id="s4b1-chart1"></div></div>
    <div class="chart-card"><div class="chart-title" id="s4b1-c2-title">Chart 2</div><div class="chart-sub" id="s4b1-c2-sub"></div><div id="s4b1-chart2"></div></div>
  </div>
  <div id="s4b1-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4b1-table"><thead></thead><tbody></tbody></table></div>
</section>

<!-- ====================================================================== -->
<!-- PART 3C: EXPERIMENTAL RESULTS — HICACHE & STAGE 4C (150 RUNS) -->
<!-- ====================================================================== -->
<section id="results-hi" class="part-3">
  <h2><span class="sec-tag teal">Part 3C · Evidence (2026 Axis 2 + 4C)</span> HiCache 45.2× Rescue, 7-Baseline Inversion &amp; Honest Limits (150 Runs)</h2>
  <p class="sec-desc">
    First we evaluate L2 Host DRAM <code>HiMambaRadixCache</code> on the exact unique-prefix boundary that defeated Track A (48 runs), then pit all 7 baselines against each other in Stage 4C (102 runs, 0 errors, 0 OOMs).
  </p>

  <h3>3.4 Axis 2: L2 HiCache 45.2× Rescue &amp; 2D (L, c) Phase Diagram (48 Runs)</h3>
  <div class="tabs" id="s4b-ax2-tabs">
    <button class="tab-btn active" data-tab="tool_delay">🚀 g=24 Unique 45.2× Rescue (n=3)</button>
    <button class="tab-btn" data-tab="hicache_phase">🗺️ 2D (L, c) Phase Map &amp; L2 Cliff</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title" id="s4b2-c1-title">Chart 1</div><div class="chart-sub" id="s4b2-c1-sub"></div><div id="s4b2-chart1"></div></div>
    <div class="chart-card"><div class="chart-title" id="s4b2-c2-title">Chart 2</div><div class="chart-sub" id="s4b2-c2-sub"></div><div id="s4b2-chart2"></div></div>
  </div>
  <div id="s4b2-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4b2-table"><thead></thead><tbody></tbody></table></div>

  <h3>3.5 Stage 4C: Seven-Baseline Showdown &amp; 2024→2026 Scheduling Inversion (102 Runs, n=3)</h3>
  <div class="tabs" id="s4c-tabs">
    <button class="tab-btn active" data-sc="slot_thrash_g12">Slot Thrash (g=12, 8K) · #1 All-3</button>
    <button class="tab-btn" data-sc="mixed_depth_1k_16k">Mixed Depth (1K+16K) · Min p95</button>
    <button class="tab-btn" data-sc="hicache_unique_g24">Unique g=24 (16K) · Cuts 49s Tail</button>
    <button class="tab-btn" data-sc="boundary_short_unique">⚠️ Honest Boundary: Short 2K</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">Seven-Baseline TTFT p50 (Solid) &amp; p95 (Extension, ms · Lower Better)</div><div class="chart-sub">Red extension highlights <code>stock_l1_direct</code>'s severe tail starvation despite 0 OOMs.</div><div id="s4c-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">Cache Hit Rate (%) &amp; Throughput (req/s · Higher Better)</div><div class="chart-sub">Dashed vertical line = theoretical infinite-cache ceiling (0 errors across all 102 runs).</div><div id="s4c-hit-chart"></div></div>
  </div>
  <div id="s4c-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4c-table"><thead></thead><tbody></tbody></table></div>

  <h3>3.6 Pure-L1 Fairness Ablation (Honest Negative Proof for L2 Tiering)</h3>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">Pure-L1 <code>mixed_depth</code> Ablation: Deep-16K Hit vs. Max Wait</div><div class="chart-sub">Removing <code>age_cap_s</code> (<code>No Cap</code>) degrades deep hit to <strong>18.6%</strong> and explodes wait to <strong>43.3 s</strong>!</div><div id="s4c-pareto-chart"></div></div>
    <div class="chart-card">
      <div class="chart-title">📊 Why Pure-L1 Reordering Cannot Replace L2 HiCache</div><div class="chart-sub">Real measurements from <code>stage4c_evaluation.jsonl</code> (n=3).</div>
      <div class="table-wrap" style="margin:4px 0 10px;"><table id="s4c-abl-table"><thead><tr><th>Config (L1-Only)</th><th class="num">Deep Hit</th><th class="num">Deep p50</th><th class="num">Shal p50</th><th class="num">p95</th><th class="num">qmax</th></tr></thead><tbody></tbody></table></div>
      <div class="callout amber" style="margin:0;padding:10px 13px;font-size:0.84rem;"><strong>Structural proof:</strong> Under a work-conserving L1 proxy, 0.8 s tool pauses among 8 unique deep agents still admit cold 1K bursts that evict Mamba slots. Protecting unique deep states across tool pauses structurally requires <strong>L2 HiCache</strong> (74.4% hit) or TTL slot pinning.</div>
    </div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- PART 4: SYNTHESIS PLAYBOOK & Q&A -->
<!-- ====================================================================== -->
<section id="synthesis" class="part-1">
  <h2><span class="sec-tag purple">Part 4 · Takeaways &amp; Q&amp;A</span> Two-Era Comparison Matrix &amp; Teammate Defense Cheatsheet</h2>
  <p class="sec-desc">Everything synthesized onto one comparison table plus expandable Q&amp;A cards covering the top questions professors ask.</p>

  <div class="table-wrap">
    <table>
      <thead><tr><th>Dimension</th><th>2024 Era (Track A · Llama-2-7B + SGLang v0.1.5)</th><th>2026 Era (Track B · Qwen3.5-9B + SGLang 0.5.10.post1)</th></tr></thead>
      <tbody>
        <tr><td><strong>Primary Bottleneck</strong></td><td>Single-pool GPU KV tokens (<code>512 KiB/tok</code>)</td><td><strong>Mamba state slots</strong> (<code>48.1 MiB/slot</code>; 0% hit with <strong>79% KV free</strong>)</td></tr>
        <tr><td><strong>Direct Stock <code>lpm</code></strong></td><td>Crashes with Decode OOM (<strong>8/12</strong> Stage 3 runs)</td><td><strong>0 OOM</strong>; fast p50, but <strong>49.1 s p95 starvation</strong> / 19.9 s shallow starve</td></tr>
        <tr><td><strong>Unique <code>g=24</code> + Delay</strong></td><td>Unsolvable by L1 work-conserving proxy (8.8% hit)</td><td><strong>Solved by L2 HiCache</strong> (<strong>74.4% hit, 45.2× p50</strong>) until 32K L2 cliff</td></tr>
        <tr><td><strong>Gateway Role &amp; Stack</strong></td><td>Prevents OOM + recovers locality (<code>Prefix-Age</code>)</td><td><strong>Long/stressed:</strong> <code>HybridVal+HiCache</code> (min p95); <strong>Short 2K:</strong> direct <code>HiCache</code></td></tr>
      </tbody>
    </table>
  </div>

  <h3>🎤 Teammate Defense Q&amp;A Cheatsheet (Click to Expand)</h3>
  <details class="qa"><summary>Q1: Did we actually build anything new, or only benchmark two SGLang versions?</summary><p>We built two unit-tested systems outside unmodified SGLang: (1) a <strong>multi-turn agentic replay &amp; dual-pool telemetry harness</strong> (not available upstream), and (2) a <strong>zero-invasive gateway admission controller</strong> (<code>Prefix-Age</code> → <code>HybridValueAgeAdmission</code>) that eliminates v0.1.5 OOMs and cuts 2026 p95 tail latency by 11%–41% when paired with <code>HiCache</code>—while deliberately keeping SGLang internals untouched for strict apples-to-apples fairness.</p></details>
  <details class="qa"><summary>Q2: How can cache hit rate collapse to 0% when 79% of Qwen3.5's KV memory is empty?</summary><p>Verified in <code>mamba_radix_cache.py:738-808</code>: when the 36 Mamba slots (<code>48.1 MiB</code> each) saturate, <code>evict_mamba()</code> invokes <code>_evict_leaf_node()</code>, which frees <strong>both</strong> the Mamba slot and all Full-Attention KV tokens on that branch. Dual-pool eviction is governed by the tighter resource.</p></details>
  <details class="qa"><summary>Q3: Why did Track B achieve 45.2× speedup on the exact <code>g=24</code> workload where Track A failed?</summary><p>Qwen3.5's 3:1 hybrid attention shrinks per-token KV 16× (<code>32 KiB/tok</code>), so reloading a full 16K state (~560 MiB) from 503 GB Host DRAM over PCIe Gen4 ×16 via <code>HiMambaRadixCache</code> takes only ~100 ms—14× faster than recompute.</p></details>
  <details class="qa"><summary>Q4: Why did <code>no_buffer</code> fail completely at 4K forks (0%) yet beat <code>extra_buffer</code> at 16K forks (84.8%)?</summary><p>SGLang defaults to <code>--chunked-prefill-size 8192</code>. At <code>4K &lt; 8192</code>, no intermediate checkpoint exists at the fork point; at <code>16K = 2 × 8192</code>, <code>cache_unfinished_req()</code> implicitly saves chunk-boundary checkpoints at 8K/16K, rescuing <code>no_buffer</code> at half the slot usage.</p></details>
</section>

<!-- RAW DATA EXPLORER -->
<section id="explorer">
  <h2><span class="sec-tag">Evidence Appendix</span> Interactive Raw Data Explorer (All 421 Measured Runs) &amp; Reproducibility</h2>
  <p class="sec-desc">Every single measured trial loaded directly from all 6 JSONL files: <code>stage1</code> (48), <code>stage2</code> (100), <code>stage3</code> (63), <code>stage4_probe</code> (6), <code>stage4b_diagnosis</code> (102), and <code>stage4c_evaluation</code> (102).</p>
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
    <input id="raw-search" type="text" placeholder="Search run_id, scenario, condition (e.g. hicache, mixed_depth, ratio, mmlu, oom)..." />
    <span id="raw-count" style="font-size:0.84rem;color:var(--muted);font-weight:700;"></span>
  </div>
  <div class="scroll-table"><table id="raw-table"><thead><tr><th>Stage</th><th>Run ID</th><th>Workload / Scenario</th><th>Condition</th><th>Cache Pool</th><th>Key Measured Metrics</th><th class="num">Hit %</th><th class="num">Err</th><th>Status</th></tr></thead><tbody></tbody></table></div>
  <h3>Reproducibility Commands (Isolated Repo-Local Environments, Zero Writes to <code>~/</code>)</h3>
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
<footer>CSCI5540 Machine Learning Systems (CUHK Fall 2026) · Group 7 · Self-Contained Offline Guide · Built Directly from 421 Real A100 Measurements</footer>
<script>__JS_EN__</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# CHINESE TEAMMATE EXPLAINER -> report/final_report_cn.html
# Storyline: 1. 关注的问题 -> 2. 我们实现了什么 -> 3. 实验结果与论证
# ---------------------------------------------------------------------------

HTML_TEMPLATE_CN = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CSCI5540 团队理清思路指南 — 核心问题、系统实现与 421 次实测论证</title>
<style>__SHARED_CSS__</style>
</head>
<body>

<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">CSCI5540 Group 7 · <span>Agentic 前缀缓存研究 (2024 → 2026)</span></div>
    <div class="navlinks">
      <a href="#problem">1. 关注的问题</a>
      <a href="#built">2. 我们实现了什么</a>
      <a href="#results-a" class="hi">3A. 2024 实证</a>
      <a href="#results-b" class="hi">3B. 2026 双池陷阱</a>
      <a href="#results-hi" class="hi">3C. HiCache与反转</a>
      <a href="#synthesis">4. 总结与答辩Q&amp;A</a>
      <a href="#explorer">原始数据 (421)</a>
      <a href="final_report.html" class="lang-btn">English</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">CSCI5540 Machine Learning Systems · CUHK Fall 2026 · 团队理解与思路对齐指南</div>
    <h1>两代 Agentic LLM Serving 的前缀缓存研究：<br/>核心问题、零侵入网关调度系统与 421 次 A100 实测论证</h1>
    <p class="hero-sub">
      本页面专为团队成员理清思路编写，严格按照 <strong>“1. 我们关注什么问题 → 2. 为此我们实现了什么 → 3. 实验图表、数据解析与论证”</strong> 展开，帮你彻底吃透每张图的来龙去脉与源码根因。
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
        <div class="kpi-val">2 套自研系统组件</div>
        <div class="kpi-lbl">多轮 Agentic 压测与双池诊断框架 + 零侵入网关层前端准入控制器</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">421 次真实 A100 实测</div>
        <div class="kpi-lbl">Track A (2024 基线 211 次) + Track B (2026 混合架构 210 次 · 0 报错)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">89.2% → 0.0% 新断崖</div>
        <div class="kpi-lbl">79% KV 空闲时 Mamba 槽位仍可致命中归零；1K 噪声拖慢 16K Agent 3.84×</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">45.2× · p95 降 40.8%</div>
        <div class="kpi-lbl">L2 HiCache 攻克 g=24 死局（45.2×）；协同调度在高压场景全场最低 p95</div>
      </div>
    </div>
  </div>
</header>

<main>

<!-- ====================================================================== -->
<!-- 第一部分：我们关注的核心问题是什么？ -->
<!-- ====================================================================== -->
<section id="problem" class="part-1">
  <h2><span class="sec-tag purple">第 1 部分 · 关注的问题</span> 我们到底在研究什么问题？为什么这件事在 2026 变了？</h2>
  <p class="sec-desc">
    请先建立最核心的认知：我们<strong>不是</strong>简单对比两个版本的 SGLang 谁跑得快，而是聚焦一个本质的 MLSys 问题——<strong>多轮 LLM Agent 的前缀缓存瓶颈是什么？当模型从 2024 纯 Transformer 演进到 2026 混合线性注意力后，旧瓶颈与旧解法发生了哪些彻底反转？</strong>
  </p>

  <div class="card-grid">
    <div class="info-card purple">
      <h4>1. 多轮 Agent 为什么极其考验前缀缓存？</h4>
      <p>与普通单轮问答不同，Agent 的运行形态是：<code>超长系统提示 + 工具定义 + 累积历史 → Prefill → 外部工具停顿 (0.5–6s) → 下一轮</code>。</p>
      <p>每轮 80%–98% 的输入都是重复前缀，重算极耗算力并拉爆首字延迟（TTFT）；但在工具调用停顿的几秒里，其他并发会话会疯狂争抢有限的 GPU 缓存槽位。</p>
    </div>
    <div class="info-card blue">
      <h4>2. 2024 时代直觉（纯 Transformer · “活页书”模型）</h4>
      <p>在 2024 年（<code>Llama-2-7B + SGLang v0.1.5</code>），KV Cache 就像一本<strong>“可任意拆页的活页书”</strong>，但极占显存（<code>512 KiB/tok</code>）。</p>
      <ul>
        <li><strong>痛点：</strong>紧缩显存下发生单池 LRU 抖动（91%→0.7%）与高并发 OOM，且“互不共享前缀 + 工具延迟（<code>g=24</code>）”几乎无解。</li>
      </ul>
    </div>
    <div class="info-card teal">
      <h4>3. 2026 时代巨变（混合注意力 · “游戏存档球”模型）</h4>
      <p>在 2026 年（<code>Qwen3.5-9B</code> 3:1 Gated DeltaNet + Full Attention + <code>SGLang 0.5.10.post1</code>），Full-KV 暴降 <strong>16 倍</strong>（<code>32 KiB/tok</code>），但线性注意力层必须保存固定大小的<strong>“不可切分游戏存档球”</strong>（1 Mamba Slot = <code>48.1 MiB</code> = 1,539 个 KV token）。</p>
      <ul>
        <li><strong>核心发问：</strong>KV 省了 16 倍就高枕无忧了吗？稀缺的 Mamba 槽位、L2 主机内存 <code>HiCache</code> 和更成熟的现代引擎，如何重塑瓶颈与调度？</li>
      </ul>
    </div>
  </div>

  <div class="chart-card">
    <div class="chart-title">直观看懂两代架构的显存不对称（Stage 4A 硬件微探针实测）</div>
    <div class="chart-sub">同一张 A100 80GB 实测：每 token KV 缩小 16 倍的同时，出现了重量级且不可切分的 48.1 MiB 循环状态槽位。</div>
    <svg viewBox="0 0 1060 112" xmlns="http://www.w3.org/2000/svg">
      <text x="12" y="28" font-size="11.5" font-weight="700" fill="#1e293b">Llama-2-7B (2024 · 32层纯 MHA)</text>
      <rect x="255" y="13" width="610" height="22" rx="4" fill="#94a3b8"/>
      <text x="875" y="29" font-size="11.5" font-weight="800" fill="#334155">512.0 KiB / token</text>
      <text x="12" y="62" font-size="11.5" font-weight="700" fill="#0f766e">Qwen3.5-9B Full-KV (2026 · 8层)</text>
      <rect x="255" y="47" width="38" height="22" rx="4" fill="#0f766e"/>
      <text x="303" y="63" font-size="11.5" font-weight="800" fill="#0f766e">32.0 KiB / token（缩小 16.0×！）</text>
      <text x="12" y="96" font-size="11.5" font-weight="700" fill="#b91c1c">Qwen3.5-9B 单 Mamba 槽位 (24层)</text>
      <rect x="255" y="81" width="480" height="22" rx="4" fill="#dc2626"/>
      <text x="745" y="97" font-size="11.5" font-weight="800" fill="#b91c1c">48.1 MiB / slot (= 1,539 KV tok · 不可切分)</text>
    </svg>
  </div>

  <h3>围绕上述问题拆解出的 4 个研究问题（RQ1–RQ4）</h3>
  <div class="step-grid">
    <div class="step-card"><div class="sn">RQ1 · 2024 基线</div><h5>复现与定位单池极限</h5><p>复现 RadixAttention，隔离紧缩 KV 下的 LRU 抖动与 OOM，标定纯 L1 前端调度的能力边界。</p></div>
    <div class="step-card"><div class="sn">RQ2 · 2026 双池</div><h5>揭示混合架构新陷阱</h5><p>实测双池静态切分、Mamba 槽位受限断崖、1K+16K 混合深度驱逐与不可切分分叉断崖。</p></div>
    <div class="step-card"><div class="sn">RQ3 · 分层 HiCache</div><h5>绘制 L1/L2/重算相图</h5><p>检验 16× 压缩能否让 PCIe 主机卸载（<code>HiCache</code>）攻克 2024 的 <code>g=24</code> 死局，并定位 L2 容限断崖。</p></div>
    <div class="step-card"><div class="sn">RQ4 · 调度演进</div><h5>网关协同与负向边界</h5><p>在零 OOM 现代引擎下做 7-基线评测与消融，揭示 2024→2026 调度器角色反转与适用边界。</p></div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- 第二部分：为此，我们实现了什么？ -->
<!-- ====================================================================== -->
<section id="built" class="part-2">
  <h2><span class="sec-tag">第 2 部分 · 我们实现了什么</span> 两套落地系统组件 + 严格受控的双时代实证平台</h2>
  <p class="sec-desc">
    为了诚实、可复现地回答 RQ1–RQ4，我们刻意<strong>没有</strong>魔改 SGLang 内部内核（确保与官方基线绝对公平对比），而是在未修改的 SGLang 之上从零实现了<strong>两套有代码、有 28 项单元测试、真正运行在 GPU 前端的系统组件</strong>。
  </p>

  <div class="chart-card" style="margin-bottom:16px;">
    <div class="chart-title">系统架构图：我们实际实现的两个核心组件及其与两代 SGLang 的协作关系</div>
    <div class="chart-sub">所有 TTFT 均从请求就绪时刻（<code>t_eligible</code>）起算，严格计入每一毫秒前端代理排队等待。</div>
    <svg viewBox="0 0 1120 205" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
      </defs>
      <rect x="10" y="18" width="305" height="168" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="24" y="40" font-size="11.5" font-weight="800" fill="#1d4ed8">自研组件 1 · Agentic 压测与诊断工具</text>
      <text x="24" y="58" font-size="10.2" font-weight="700" fill="#334155">scripts/stage2/ &amp; scripts/stage4/ (28 单测)</text>
      <text x="24" y="80" font-size="10.5" fill="#0f172a">• 真实 Tokenizer 精确前缀构造与校验</text>
      <text x="24" y="99" font-size="10.5" fill="#0f172a">• 多轮外部工具停顿与到达率注入</text>
      <text x="24" y="118" font-size="10.5" fill="#0f172a">• 异构深度 (1K+16K) 与树状分叉压测</text>
      <text x="24" y="137" font-size="10.5" fill="#0f172a">• 端到端流式 TTFT 计时（含队列等待）</text>
      <text x="24" y="156" font-size="10.5" fill="#0f172a">• Prometheus 双池 Mamba/KV 实时遥测</text>

      <line x1="315" y1="102" x2="352" y2="102" stroke="#334155" stroke-width="2.2" marker-end="url(#arr2)"/>

      <rect x="356" y="18" width="355" height="168" rx="10" fill="#f0fdf4" stroke="#15803d" stroke-width="2.2"/>
      <text x="370" y="40" font-size="11.5" font-weight="800" fill="#15803d">自研组件 2 · 零侵入网关层准入控制器</text>
      <text x="370" y="58" font-size="10.2" font-weight="700" fill="#334155">PrefixAge (S3) → HybridValueAge (S4C)</text>
      <text x="370" y="81" font-size="10.5" fill="#0f172a">1. 并发上限 (c)：控制 GPU 在途请求防 OOM</text>
      <text x="370" y="101" font-size="10.5" fill="#0f172a">2. 年龄封顶 (age_cap_s)：超龄冷请求强制优先，</text>
      <text x="382" y="117" font-size="10.2" fill="#475569">直接消除现代引擎的 p95 尾部饥饿</text>
      <text x="370" y="137" font-size="10.5" fill="#0f172a">3. 热度 + 深度/FLOP 优先：聚合热前缀，保护</text>
      <text x="382" y="153" font-size="10.2" fill="#475569">昂贵的 16K 深度 Agent 免受 1K 噪声冲刷</text>
      <text x="370" y="173" font-size="10.2" font-weight="700" fill="#15803d">零引擎改动 · 可直接部署于网关并协同 L2 HiCache</text>

      <line x1="711" y1="68" x2="752" y2="68" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arr2)"/>
      <line x1="711" y1="138" x2="752" y2="138" stroke="#0f766e" stroke-width="2" marker-end="url(#arr2)"/>

      <rect x="756" y="18" width="352" height="78" rx="9" fill="#f8fafc" stroke="#1d4ed8" stroke-width="1.8"/>
      <text x="770" y="39" font-size="11" font-weight="800" fill="#1d4ed8">未修改后端 Track A (2024 · 211 次实测)</text>
      <text x="770" y="58" font-size="10.2" fill="#1e293b">SGLang v0.1.5 (501f9444) + FP16 Llama-2-7B</text>
      <text x="770" y="76" font-size="10" fill="#475569">单池 GPU RadixCache · 1× A100 80GB</text>

      <rect x="756" y="108" width="352" height="78" rx="9" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/>
      <text x="770" y="129" font-size="11" font-weight="800" fill="#0f766e">未修改后端 Track B (2026 · 210 次实测)</text>
      <text x="770" y="148" font-size="10.2" fill="#1e293b">SGLang 0.5.10.post1 + BF16 Qwen/Qwen3.5-9B</text>
      <text x="770" y="166" font-size="10" fill="#475569">双池 MambaRadixCache + L2 主机内存 HiCache</text>
    </svg>
  </div>

  <div class="card-grid">
    <div class="info-card blue">
      <h4>一步步看懂：网关控制器如何调度每一条请求？</h4>
      <p>每当 GPU 腾出一个在途名额（<code>in_flight &lt; c</code>），我们的控制器严格按 4 级优先级从就绪队列挑请求：</p>
      <ul>
        <li><strong>第 1 级（防饿死兜底）：</strong>排队时长达到 <code>age_cap_s</code> 的冷请求立刻放行（最早的先走）——直接锁死 p95 尾部上限。</li>
        <li><strong>第 2 级（热会话续跑）：</strong>刚刚跑过上一轮、仍在近期 LRU 窗口的活跃会话（Stage 4C 加入提示词深度/FLOP 权重）。</li>
        <li><strong>第 3 级（同前缀兄弟组）：</strong>共享热门系统提示/工具定义的兄弟会话，顺带刷新共享前缀热度。</li>
        <li><strong>第 4 级（冷启动准入）：</strong>深度加权模式下优先高价值深会话，否则按 FCFS。</li>
      </ul>
    </div>
    <div class="info-card amber">
      <h4>帮队友解惑：为什么“没重写推理引擎”反而是加分项？</h4>
      <p>队友常会问：<em>“我们是不是没造新引擎会吃亏？”</em> <strong>恰恰相反，这是 MLSys 顶会经典的实证 + 轻量精准优化范式：</strong></p>
      <ul>
        <li>保持 SGLang 官方代码原封不动，才能保证和 <code>stock_l1</code> / <code>stock_hicache</code> 对比绝对公平、可复现；</li>
        <li>网关层代理零内核风险，现实生产中可直接挂在任何 SGLang/vLLM 集群前端；</li>
        <li>自研压测与双池诊断工具本身就填补了上游空白，并帮我们挖出了多个源码级底层根因。</li>
      </ul>
    </div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- 第三部分 A：实验结果 — Track A (2024) -->
<!-- ====================================================================== -->
<section id="results-a" class="part-3">
  <h2><span class="sec-tag">第 3A 部分 · 2024 实证</span> Track A 实验结果：基线复现、单池断崖、网关救活与 <code>g=24</code> 死局（211 Runs）</h2>
  <p class="sec-desc">以下所有实验都按统一阅读路径编排：<strong>先看交互图表 → 再读“数据解析 / 机制归因 / 核心结论”三栏解读</strong>。</p>

  <h3>3.1 Stage 1 复现（48 Runs · Adapted A100 基线）</h3>
  <div class="tabs" id="s1-tabs">
    <button class="tab-btn active" data-par="64">高并发吞吐模式 (--parallel 64)</button>
    <button class="tab-btn" data-par="1">单并发延迟模式 (--parallel 1)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">实测加速比（Reuse On vs. Off）与论文跨系统参考</div><div class="chart-sub">橙色 = 单引擎实测（adapted）；灰色 = 论文跨系统参考（独立口径）。</div><div id="s1-speedup-chart"></div></div>
    <div class="chart-card"><div class="chart-title">RadixCache 命中率 vs. 论文 Fig. 13 区间（50%–99%）</div><div class="chart-sub">所有 24 组 <code>reuse_off</code> 命中 0.00%；精度误差 ≤ 0.005。</div><div id="s1-hit-chart"></div></div>
  </div>
  <div class="analysis-box blue">
    <div class="analysis-col"><h5>📊 图表解读</h5><p>Prefill 主导任务获大幅加速（<strong>MMLU 4.59×</strong>、<strong>HellaSwag 21.94×</strong>）；长多轮对话（MT-Long）虽命中 <strong>74.4%</strong>，端到端仅 <strong>1.16×</strong>。</p></div>
    <div class="analysis-col"><h5>🔬 底层原因</h5><p>遵循 Amdahl 定律：~30K decode 生成主导耗时；且 A100 默认 119K KV 池在 Stage 1 中<strong>零淘汰</strong>。</p></div>
    <div class="analysis-col"><h5>💡 论证结论</h5><p>验证了基线环境严格对齐 NeurIPS '24，同时说明必须通过 Stage 2 的紧缩 KV 压测才能暴露真实 Agent 瓶颈。</p></div>
  </div>

  <h3>3.2 Stage 2 多轮 Agent 压测诊断（100 Runs · 7 组控制变量）</h3>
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
    <div class="chart-card"><div class="chart-title">TTFT p50 首字延迟对比（ms，越低越好 · 含排队）</div><div class="chart-sub">灰条 = <code>reuse_off</code>；橙条 = <code>reuse_on_lpm</code>；红条 = OOM 崩溃。</div><div id="s2-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">实测命中率 vs. 理论无限缓存上限（黑色虚线）</div><div class="chart-sub">实测柱与虚线的落差直接量化 LRU 驱逐损失。</div><div id="s2-hit-chart"></div></div>
  </div>
  <div id="s2-analysis" class="analysis-box blue"></div>
  <div class="table-wrap"><table id="s2-table"><thead><tr><th>配置</th><th class="num">n</th><th class="num">KV Pool</th><th class="num">On p50</th><th class="num">Off p50</th><th class="num">加速比</th><th class="num">命中 / 理论</th><th class="num">RPS On/Off</th><th class="num">错误</th></tr></thead><tbody></tbody></table></div>

  <h3>3.3 Stage 3 网关控制器评测与 <code>g=24</code> 死局（63 Runs）</h3>
  <div class="tabs" id="s3-tabs">
    <button class="tab-btn active" data-sc="a10g_g12_m026">A10G 预算 (g=12, 16.1K)</button>
    <button class="tab-btn" data-sc="workset_g12_m024">紧缩抖动 (g=12, 12.8K)</button>
    <button class="tab-btn" data-sc="tool_delay_g8_m024">交错 + 延迟 (g=8)</button>
    <button class="tab-btn" data-sc="workset_g24_m024">🔥 死局：g=24 唯一前缀</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">四基线 TTFT p50（深色）与 p95（浅灰延伸，ms）</div><div class="chart-sub">红色标出直连 <code>stock_lpm</code> 的实际 OOM 崩溃（8/12 崩溃）。</div><div id="s3-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">缓存命中率（%）与吞吐量（req/s）</div><div class="chart-sub"><code>Prefix-Age</code> 在共享场景达 84.6% 且 0 OOM，但在唯一前缀 <code>g=24</code> 仅 8.8%。</div><div id="s3-hit-chart"></div></div>
  </div>
  <div id="s3-analysis" class="analysis-box blue"></div>
  <div class="grid-2" style="margin-top:14px;">
    <div class="chart-card"><div class="chart-title">公平性 Pareto 前沿（<code>workset_g12_m024</code>, n=3）</div><div class="chart-sub"><code>2s Cap</code> 全面支配 FCFS；<code>8s Cap</code> 保留 97.6% 命中同时降 32% 最大等待。</div><div id="s3-pareto-chart"></div></div>
    <div class="chart-card"><div class="chart-title">不同年龄上限下的 p50 / p95 TTFT（ms）</div><div class="chart-sub">展示局部性与长尾公平性的可调平衡。</div><div id="s3-age-ttft-chart"></div></div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- 第三部分 B：实验结果 — Track B 双池陷阱 (60 Runs) -->
<!-- ====================================================================== -->
<section id="results-b" class="part-3">
  <h2><span class="sec-tag teal">第 3B 部分 · 2026 双池诊断</span> Track B 轴1：混合注意力三大反直觉陷阱（60 Runs）</h2>
  <p class="sec-desc">把同一套诊断框架迁移到 <code>Qwen/Qwen3.5-9B + SGLang 0.5.10.post1</code>，实测打破“KV 省了 16 倍就无忧”的误区，挖出 3 个全新瓶颈。</p>

  <div class="tabs" id="s4b-ax1-tabs">
    <button class="tab-btn active" data-tab="slot_thrashing">陷阱 #1：79% KV 空闲却 0% 命中</button>
    <button class="tab-btn" data-tab="mamba_ratio">双池静态分配 U 型曲线</button>
    <button class="tab-btn" data-tab="mixed_depth">陷阱 #2：1K 噪声拖慢 16K 3.84×</button>
    <button class="tab-btn" data-tab="split_cliff">陷阱 #3：分叉断崖 (4K vs 16K)</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title" id="s4b1-c1-title">Chart 1</div><div class="chart-sub" id="s4b1-c1-sub"></div><div id="s4b1-chart1"></div></div>
    <div class="chart-card"><div class="chart-title" id="s4b1-c2-title">Chart 2</div><div class="chart-sub" id="s4b1-c2-sub"></div><div id="s4b1-chart2"></div></div>
  </div>
  <div id="s4b1-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4b1-table"><thead></thead><tbody></tbody></table></div>
</section>

<!-- ====================================================================== -->
<!-- 第三部分 C：实验结果 — HiCache 与 Stage 4C (150 Runs) -->
<!-- ====================================================================== -->
<section id="results-hi" class="part-3">
  <h2><span class="sec-tag teal">第 3C 部分 · HiCache 破局与 4C 评测</span> 45.2× 攻克死局、7-基线调度反转与负向边界（150 Runs）</h2>
  <p class="sec-desc">先测 L2 主机内存 <code>HiCache</code> 如何破解 Track A 的 <code>g=24</code> 死局（48 runs），再在 Stage 4C 开展 7-基线评测与消融（102 runs, 0 错误, 0 OOM）。</p>

  <h3>3.4 轴2：L2 HiCache 45.2× 逆袭与 2D (L, c) 相图（48 Runs）</h3>
  <div class="tabs" id="s4b-ax2-tabs">
    <button class="tab-btn active" data-tab="tool_delay">🚀 g=24 唯一前缀 45.2× 逆袭 (n=3)</button>
    <button class="tab-btn" data-tab="hicache_phase">🗺️ 2D (L, c) 相图与 32K/64K 二阶悬崖</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title" id="s4b2-c1-title">Chart 1</div><div class="chart-sub" id="s4b2-c1-sub"></div><div id="s4b2-chart1"></div></div>
    <div class="chart-card"><div class="chart-title" id="s4b2-c2-title">Chart 2</div><div class="chart-sub" id="s4b2-c2-sub"></div><div id="s4b2-chart2"></div></div>
  </div>
  <div id="s4b2-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4b2-table"><thead></thead><tbody></tbody></table></div>

  <h3>3.5 Stage 4C：七基线对决与 2024→2026 引擎角色反转（102 Runs, n=3）</h3>
  <div class="tabs" id="s4c-tabs">
    <button class="tab-btn active" data-sc="slot_thrash_g12">槽位抖动 (g=12, 8K) · 三冠王</button>
    <button class="tab-btn" data-sc="mixed_depth_1k_16k">混合深度 (1K+16K) · 最低 p95</button>
    <button class="tab-btn" data-sc="hicache_unique_g24">唯一前缀 g=24 (16K) · 消 49s 饥饿</button>
    <button class="tab-btn" data-sc="boundary_short_unique">⚠️ 诚实边界：短 2K 唯一前缀</button>
  </div>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">七基线 TTFT p50（深色）与 p95（延伸，ms · 越低越好）</div><div class="chart-sub">注意红色延伸条：<code>stock_l1_direct</code> 虽 0 OOM，却导致极端 p95 尾部饥饿！</div><div id="s4c-ttft-chart"></div></div>
    <div class="chart-card"><div class="chart-title">缓存命中率（%）与吞吐量（req/s · 越高越好）</div><div class="chart-sub">虚线 = 理论上限；全部 102 组实测均 0 错误、0 OOM。</div><div id="s4c-hit-chart"></div></div>
  </div>
  <div id="s4c-analysis" class="analysis-box"></div>
  <div class="table-wrap"><table id="s4c-table"><thead></thead><tbody></tbody></table></div>

  <h3>3.6 纯 L1 公平性消融（诚实负向证明：为何必须靠 L2 HiCache）</h3>
  <div class="grid-2">
    <div class="chart-card"><div class="chart-title">纯 L1 <code>mixed_depth</code> 消融：深度命中率 vs. 最大等待</div><div class="chart-sub">取消 <code>age_cap_s</code>（红点 <code>No Cap</code>）反使深度命中跌至 <strong>18.6%</strong>、等待飙至 <strong>43.3s</strong>！</div><div id="s4c-pareto-chart"></div></div>
    <div class="chart-card">
      <div class="chart-title">📊 为什么纯 L1 重排替代不了 L2 HiCache？</div><div class="chart-sub">实测数据来自 <code>stage4c_evaluation.jsonl</code> (n=3)。</div>
      <div class="table-wrap" style="margin:4px 0 10px;"><table id="s4c-abl-table"><thead><tr><th>配置 (纯 L1)</th><th class="num">深度命中</th><th class="num">深度 p50</th><th class="num">浅层 p50</th><th class="num">p95</th><th class="num">qmax</th></tr></thead><tbody></tbody></table></div>
      <div class="callout amber" style="margin:0;padding:10px 13px;font-size:0.84rem;"><strong>结构性证明：</strong>work-conserving 纯 L1 代理在 8 个唯一深会话 0.8s 停顿期间仍会放进 1K 噪声挤掉槽位；取消上限只会饿死 1K 到 41.6s。<strong>保护跨停顿唯一深状态必须靠 L2 HiCache（74.4%）或 TTL Pinning。</strong></div>
    </div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- 第四部分：总结与答辩速查 -->
<!-- ====================================================================== -->
<section id="synthesis" class="part-1">
  <h2><span class="sec-tag purple">第 4 部分 · 总结与答辩速查</span> 两代范式对比矩阵 &amp; 高频 Q&amp;A</h2>
  <p class="sec-desc">用一张表把 421 次实验凝练成生产选型准则，并附上团队答辩最可能被教授追问的 4 个高频问题。</p>
  <div class="table-wrap">
    <table>
      <thead><tr><th>系统维度</th><th>2024 时代（Track A · Llama-2-7B + SGLang v0.1.5）</th><th>2026 时代（Track B · Qwen3.5-9B + SGLang 0.5.10.post1）</th></tr></thead>
      <tbody>
        <tr><td><strong>核心缓存瓶颈</strong></td><td>单池 GPU KV 显存不足（<code>512 KiB/tok</code>）</td><td><strong>双池 Mamba 槽位耗尽</strong>（<code>48.1 MiB/slot</code>，<strong>79% KV 空闲照样归 0%</strong>）</td></tr>
        <tr><td><strong>引擎直连 <code>stock_lpm</code></strong></td><td>紧缩预算下 Radix-Pinning OOM（<strong>8/12 崩溃</strong>）</td><td><strong>0 OOM</strong>、p50 极快，但产生 <strong>49.1s 极端 p95 饥饿</strong></td></tr>
        <tr><td><strong>无共享 <code>g=24</code> + 延迟</strong></td><td>纯 L1 work-conserving 代理无解（仅 8.8% 命中）</td><td><strong>L2 HiCache 彻底攻克</strong>（<strong>74.4% 命中，45.2× p50</strong>）直至 32K L2 断崖</td></tr>
        <tr><td><strong>网关定位与最优部署</strong></td><td>防 OOM + 救局部性（<code>Prefix-Age</code>）</td><td><strong>长文本/高压混部：</strong><code>HybridVal+HiCache</code>（最低 p95）；<strong>短 2K：</strong>直连 <code>HiCache</code></td></tr>
      </tbody>
    </table>
  </div>

  <h3>🎤 团队答辩 Q&amp;A 速查卡（点击展开）</h3>
  <details class="qa"><summary>Q1：我们到底实现了什么新东西？是不是只是跑了两个版本的 SGLang 对比？</summary><p>不是！我们独立开发了两套有 28 项单测的真实组件：(1) <strong>多轮 Agentic 压测与双池遥测诊断框架</strong>（上游没有）；(2) <strong>零侵入网关层前端准入控制器</strong>（<code>Prefix-Age</code> → <code>HybridValueAge</code>），2024 治 OOM（8/12→0），2026 联手 <code>HiCache</code> 降 p95 高达 41%。我们刻意不魔改 SGLang 内部内核，以保证与官方基线绝对公平。</p></details>
  <details class="qa"><summary>Q2：为什么 79% 的 KV 显存都空着，命中率还会掉到 0%？</summary><p>源码 <code>mamba_radix_cache.py:738-808</code> 证实：36 个 Mamba 槽位（每个 <code>48.1 MiB</code>）满后，<code>evict_mamba()</code> 调 <code>_evict_leaf_node()</code>，<strong>连带回收该叶子的所有 Full-Attn KV</strong>。双池淘汰强耦合，短板决定上限。</p></details>
  <details class="qa"><summary>Q3：为什么 Track A 无解的 <code>g=24</code> 到了 Track B 能快 45.2×？</summary><p>Qwen3.5 的 3:1 混合架构让每 token KV 缩小 16 倍（32 KiB/tok），16K 完整状态仅 ~560 MiB，通过 PCIe Gen4×16 从 503 GB 主机内存（L2 <code>HiCache</code>）重载只需 ~100ms，比重算快 14 倍以上。</p></details>
  <details class="qa"><summary>Q4：4K 和 16K 分叉为什么给出相反的 <code>no_buffer</code> 结论？</summary><p>SGLang 默认 <code>--chunked-prefill-size 8192</code>。4K 小于 chunk 时分叉点无 Mamba 检查点导致 <code>no_buffer</code> 永久 0%；16K 恰好等于 <code>2×8192</code>，<code>cache_unfinished_req()</code> 在 8K/16K 边界隐式留了检查点，意外救活 <code>no_buffer</code> 且省一半槽位。</p></details>
</section>

<!-- RAW EXPLORER -->
<section id="explorer">
  <h2><span class="sec-tag">实证附录</span> 全部 421 次原始实测数据浏览器 &amp; 复现命令</h2>
  <p class="sec-desc">所有图表直接聚合自 6 份原始 JSONL：<code>stage1</code> (48), <code>stage2</code> (100), <code>stage3</code> (63), <code>stage4_probe</code> (6), <code>stage4b_diagnosis</code> (102), <code>stage4c_evaluation</code> (102)。</p>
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
  <div class="scroll-table"><table id="raw-table"><thead><tr><th>阶段</th><th>Run ID</th><th>场景 / 实验</th><th>条件 / 策略</th><th>缓存池</th><th>关键实测指标</th><th class="num">命中率</th><th class="num">错误</th><th>状态</th></tr></thead><tbody></tbody></table></div>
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
<footer>CSCI5540 Machine Learning Systems (CUHK Fall 2026) · Group 7 · 离线零 CDN 团队思路指南 · 全部数据来自 421 次真实 A100 实测记录</footer>
<script>__JS_CN__</script>
</body>
</html>
"""

# Shared JS core parameterized cleanly via JS_EN / JS_CN
JS_CORE = r"""
const DATA = __REPORT_DATA_JSON__;
function esc(s) { return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
function fmtNum(v, d = 1, suf = "") { return v == null ? "n/a" : Number(v).toFixed(d) + suf; }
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
"""

JS_EN = JS_CORE + r"""
function setAnalysis(id, a, b, c, cls = "") {
  const el = document.getElementById(id); el.className = "analysis-box" + (cls ? " " + cls : "");
  el.innerHTML = `<div class="analysis-col"><h5>📊 What the Chart Shows</h5><p>${a}</p></div><div class="analysis-col"><h5>🔬 Root Cause (Why)</h5><p>${b}</p></div><div class="analysis-col"><h5>💡 Conclusion</h5><p>${c}</p></div>`;
}
function renderStage1(par) {
  const subset = DATA.stage1.filter(d => d.parallel === par);
  const ctx = par === 64 ? [{ label: "Paper Fig. 5 (cross-sys)", value: 6.4, color: "#94a3b8", anno: "up to 6.4× (ctx)" }, { label: "Blog Fig. 1 (cross-sys)", value: 5.0, color: "#94a3b8", anno: "up to 5.0× (ctx)" }] : [{ label: "Paper Fig. 6 (cross-sys)", value: 3.7, color: "#94a3b8", anno: "up to 3.7× (ctx)" }];
  document.getElementById("s1-speedup-chart").innerHTML = renderHBarSVG([...subset.map(d => ({ label: `${d.short_label} (p=${d.parallel})`, value: d.speedup, color: "#d97706", bold: true, anno: `${d.speedup.toFixed(2)}× adapted` })), { divider: "Published Cross-System Reference (Separate Axis)" }, ...ctx], { labelW: 155, rightPad: 145 });
  document.getElementById("s1-hit-chart").innerHTML = renderHBarSVG(subset.map(d => ({ label: `${d.short_label} (p=${d.parallel})`, value: d.on_hit_pct, color: "#15803d", bold: true, anno: `${d.on_hit_pct.toFixed(1)}% (off: 0%)` })), { maxVal: 100, labelW: 140, rightPad: 135, band: [50, 99], bandLabel: "Paper Fig. 13 Range (50%–99%)" });
}
const S2_META = {
  cache_pressure_workset: ["On 12.8K KV, scaling distinct prefix groups <code>g=1→24</code> crashes hit rate <strong>91.0% → 0.7%</strong> and speedup <strong>2.02× → 0.99×</strong>.", "FCFS interleaving inserts newer groups and LRU-evicts active prefixes before their next turn arrives.", "Proves <strong>single-pool LRU thrashing</strong> is the core 2024 agent bottleneck."],
  cache_pressure_capacity: ["At fixed <code>g=12</code>, expanding KV 12.8K → 16.1K → 30.6K restores hits <strong>18.9% → 35.0% → 84.6%</strong> (100% ceiling).", "30.6K fits all 12 prefix working sets simultaneously, ending LRU eviction.", "Confirms KV capacity—not prefix mismatch—causes the <code>g=12</code> collapse."],
  tool_delay: ["Across <code>0s→5s</code> tool pauses on 12.8K KV, hits stay capped at <strong>36.7%–46.5%</strong> (losing >40 pp vs. 87.6% theo).", "Sleeping sessions waiting on tools are evicted by active concurrent groups.", "Agent tool pauses magnify cache pressure and demand admission or L2 offloading."],
  concurrency: ["On A10G-like 16.1K KV, <code>c=1→16</code> scales speedup to <strong>3.98×</strong>, but <strong><code>c=32</code> crashes (32 failed reqs)</strong>.", "Unbounded concurrency pins 16,042/16,075 KV leaves (<code>token usage=1.00</code>), triggering <code>Decode OOM</code>.", "Reveals v0.1.5's <strong>unthrottled radix-pinning OOM</strong> reliability defect."],
  trajectory_turns: ["On ample 46.8K KV, 1-turn bursts hit <strong>0%</strong> while 4–8 turns recover <strong>72.9%–85.6%</strong> (<strong>6.83×–7.00×</strong> lower TTFT).", "Later turns reuse accumulated history already written to the radix tree.", "Long multi-turn agents maximize RadixAttention whenever working set fits."],
  prefix_length: ["16 simultaneous cold 1-turn arrivals hit only <strong>0.0%–12.3%</strong> despite 88.6%–92.0% overlap.", "<code>model_rpc.py:426</code> inserts prefixes only at request finish, so co-batched cold arrivals miss each other.", "Exposes v0.1.5's <strong>insert-on-finish cold-burst stampede</strong>."],
  arrival_rate: ["Steady staggered arrivals (<code>2–8 sess/s</code>, 1.5 s delay) plateau at <strong>50.8%–54.4%</strong> hit (1.26×–2.10× speedup).", "Staggering eases bursts, yet 12.8K still cannot house all concurrent active groups.", "Even smooth traffic loses ~35 pp reuse under tight single-pool KV."],
};
function renderStage2(sweep) {
  const items = DATA.stage2[sweep] || [], meta = S2_META[sweep] || ["","",""]; setAnalysis("s2-analysis", meta[0], meta[1], meta[2], sweep === "concurrency" ? "red" : "blue");
  const t = []; for (const d of items) { t.push({ label: `${d.short} · off`, value: d.off_t50_mean, color: "#94a3b8", anno: `${d.off_t50_mean.toFixed(0)} ms` }, { label: `${d.short} · on`, value: d.on_t50_mean, color: d.on_errors > 0 ? "#dc2626" : "#d97706", bold: true, anno: `${d.on_t50_mean.toFixed(0)} ms (${d.speedup ? d.speedup.toFixed(2)+'×' : 'n/a'}${d.on_errors ? ', OOM!' : ''})` }); }
  document.getElementById("s2-ttft-chart").innerHTML = renderHBarSVG(t, { width: 585, labelW: 150, rightPad: 170, barH: 15, rowGap: 24 });
  document.getElementById("s2-hit-chart").innerHTML = renderHBarSVG(items.map(d => ({ label: d.short, value: d.on_hit_mean, refLine: d.theo_hit_pct, color: d.on_hit_mean < 45 ? "#dc2626" : "#15803d", bold: true, anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct}%)` })), { maxVal: 100, labelW: 135, rightPad: 150, barH: 20, rowGap: 34 });
  document.querySelector("#s2-table tbody").innerHTML = items.map(d => `<tr class="${d.on_errors>0?'warn-row':''}"><td><strong>${esc(d.short)}</strong></td><td class="num">${d.n}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num"><strong>${d.on_t50_mean.toFixed(0)}</strong></td><td class="num">${d.off_t50_mean.toFixed(0)}</td><td class="num"><strong>${d.speedup?d.speedup.toFixed(2)+'×':'n/a'}</strong></td><td class="num"><span class="badge ${d.on_hit_mean<45?'red':'green'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num">${d.on_rps.toFixed(2)} / ${d.off_rps.toFixed(2)}</td><td class="num">${d.on_errors>0?`<span class="badge red">${d.on_errors} OOM</span>`:'<span class="badge green">0</span>'}</td></tr>`).join("");
}
const S3_META = {
  a10g_g12_m026: ["On A10G-budget 16.1K KV, direct <code>stock_lpm</code> crashes <strong>3/3 OOM</strong>; our <code>Prefix-Age</code> gateway hits <strong>84.6% (100% ceiling)</strong>, <strong>13.0× lower p50</strong> (354 ms), +37.8% RPS, 0 OOM.", "Capping in-flight admissions prevents pinning OOM; warm-prefix affinity drains active groups before eviction.", "Gateway admission solves 2024 thrashing &amp; OOMs cleanly whenever sessions share prefixes.", "blue"],
  workset_g12_m024: ["On tight 12.8K KV, <code>stock_lpm</code> OOMs 2/3; <code>Prefix-Age</code> lifts hit <strong>16.5% → 81.3%</strong>, cuts p50 <strong>11.2×</strong>, 0 OOM (honest cost: p95 5.79 → 9.60 s).", "Deferring cold groups keeps active groups warm at the cost of bounded tail waiting.", "Quantifies the exact locality-vs.-fairness frontier governed by <code>age_cap_s</code>.", "blue"],
  tool_delay_g8_m024: ["With staggered arrivals + 0.5 s delay, <code>stock_lpm</code> OOMs 1/3; matched <code>Prefix-Age</code> beats FCFS by <strong>+37.4 pp hit</strong> (76.7%) and <strong>6.8× lower p50</strong>.", "Sibling sessions sharing the same prefix run during tool pauses, refreshing LRU timestamps for free.", "Cross-session sharing lets work-conserving admission survive tool pauses.", "blue"],
  workset_g24_m024: ["On <strong>24 unique prefixes</strong>, <code>Prefix-Age</code> reaches only <strong>8.8% hit</strong> (vs. 73.1% theo), flat RPS (3.34 vs. 3.31), and +41% worse p95 (9.47 s).", "Without sibling sessions, work-conserving L1 admission pulls cold sessions during the 0.5 s pause, evicting sleeping histories.", "<strong>Hard Track A boundary:</strong> pure-L1 reordering cannot rescue unique-prefix pauses—driving our shift to Track B!", "red"],
};
const COND_S3 = { reuse_off: { label: "Reuse Off (FCFS)", color: "#94a3b8" }, reuse_on_stock_lpm: { label: "Stock LPM (Direct)", color: "#3b82f6" }, reuse_on_fcfs_proxy: { label: "FCFS Proxy (Matched)", color: "#d97706" }, reuse_on_prefix_age: { label: "Prefix-Age (Built)", color: "#15803d" } };
function renderStage3(sc) {
  const rows = DATA.stage3.comparison[sc] || [], m = S3_META[sc]; setAnalysis("s3-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s3-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_S3[d.condition].label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1", color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age", anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms${d.oom_runs ? ` (${d.oom_runs}/3 OOM)` : ''}` })), { width: 605, labelW: 155, rightPad: 225, barH: 20, rowGap: 36 });
  document.getElementById("s3-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_S3[d.condition].label, value: d.hit_mean, refLine: d.theo_hit_pct, color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age", anno: `${d.hit_mean.toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s` })), { maxVal: 100, labelW: 155, rightPad: 150, barH: 20, rowGap: 36 });
}
function renderStage3Ablation() {
  const abl = DATA.stage3.ablation, W = 540, H = 240, padL = 52, padR = 24, padT = 20, padB = 38, plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 17.5) * plotW, sy = y => padT + plotH - (y / 100) * plotH;
  let svg = "";
  for (let y = 0; y <= 100; y += 20) svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/><text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  for (let x = 0; x <= 16; x += 4) svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/><text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  svg += `<text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">Max Queue Wait qmax (s — lower fairer)</text><text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">Cache Hit Rate (%)</text>`;
  const pts = abl.filter(d => !d.is_baseline);
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.4" points="${pts.map(d => `${sx(d.qmax_mean).toFixed(1)},${sy(d.hit_mean).toFixed(1)}`).join(" ")}"/>`;
  for (const d of abl) { const cx = sx(d.qmax_mean), cy = sy(d.hit_mean), col = d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"), right = d.label === "15s Cap" || d.label === "No Cap"; svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${d.label==='8s Cap'?6.5:5}" fill="${col}" stroke="#fff" stroke-width="2"/><text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.label==='15s Cap'?15:-8)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.hit_mean}%)</text>`; }
  document.getElementById("s3-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
  document.getElementById("s3-age-ttft-chart").innerHTML = renderHBarSVG(abl.map(d => ({ label: d.label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1", color: d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"), bold: d.label === "8s Cap" || d.label === "2s Cap", anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms` })), { labelW: 95, rightPad: 175, barH: 18, rowGap: 32 });
}
function renderStage4BAx1(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b, c1t = document.getElementById("s4b1-c1-title"), c1s = document.getElementById("s4b1-c1-sub"), c2t = document.getElementById("s4b1-c2-title"), c2s = document.getElementById("s4b1-c2-sub"), c1 = document.getElementById("s4b1-chart1"), c2 = document.getElementById("s4b1-chart2"), thead = document.querySelector("#s4b1-table thead"), tbody = document.querySelector("#s4b1-table tbody");
  if (tab === "slot_thrashing") {
    const rows = s4b.slot_thrashing, t = [];
    c1t.textContent = "Achieved Hit Cliff vs. Ceiling (With 79% KV Pool Empty!)"; c1s.textContent = "36 Mamba slots + 262K KV (8 GB), n=3 repeats.";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({ label: `${d.label} (KV ${d.kv_max_pct}%)`, value: d.on_hit_mean, refLine: d.theo_hit_pct, color: d.on_hit_mean > 50 ? "#15803d" : (d.on_hit_mean > 15 ? "#d97706" : "#dc2626"), bold: true, anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct}%)` })), { maxVal: 100, labelW: 135, rightPad: 150, barH: 22, rowGap: 36 });
    c2t.textContent = "p50 TTFT: Reuse Off vs. L1 MambaRadixCache (ms)"; c2s.textContent = "At g=32, L1 (22.2 s) is slightly slower than reuse_off (21.6 s) due to eviction overhead.";
    for (const d of rows) { t.push({ label: `${d.label} · off`, value: d.off_p50_ms, color: "#94a3b8", anno: `${d.off_p50_ms.toFixed(0)} ms` }, { label: `${d.label} · L1`, value: d.on_p50_ms, color: d.speedup > 2 ? "#0f766e" : "#dc2626", bold: true, anno: `${d.on_p50_ms.toFixed(0)} ms (${d.speedup.toFixed(2)}×)` }); }
    c2.innerHTML = renderHBarSVG(t, { width: 585, labelW: 110, rightPad: 165, barH: 15, rowGap: 24 });
    setAnalysis("s4b1-analysis", "Even with <strong>79% of KV memory idle (<code>kv_max=21%</code>)</strong>, scaling <code>g=4→32</code> collapses hit rate <strong>89.2% → 0.0%</strong> and p50 speedup <strong>5.01× → 0.97×</strong>.", "Verified in <code>mamba_radix_cache.py:738-808</code>: exhausting 36 Mamba slots calls <code>evict_mamba() → _evict_leaf_node()</code>, <strong>cascading eviction to all Full-KV tokens</strong>.", "<strong>2026 Bottleneck Shift:</strong> Mamba checkpoint slots—not KV tokens—become the binding thrashing bottleneck.");
    thead.innerHTML = `<tr><th>Groups</th><th class="num">n</th><th class="num">Hit / Theo</th><th class="num">L1 p50</th><th class="num">Off p50</th><th class="num">Speedup</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.on_hit_mean===0?'warn-row':''}"><td><strong>${d.label}</strong></td><td class="num">${d.n}</td><td class="num"><span class="badge ${d.on_hit_mean>50?'green':'red'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.on_p50_ms.toFixed(0)}ms</strong></td><td class="num">${d.off_p50_ms.toFixed(0)}ms</td><td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td><td class="num">${d.mamba_max_pct.toFixed(0)}% / <strong>${d.kv_max_pct.toFixed(0)}%</strong></td></tr>`).join("");
  } else if (tab === "mamba_ratio") {
    const rows = s4b.mamba_ratio;
    c1t.textContent = "Static Partitioning U-Curve (--mamba-full-memory-ratio)"; c1s.textContent = "Fixed mem=0.28 (L=8K, g=12, n=2); balanced peak at ratio=0.70.";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({ label: d.label, value: d.hit_mean, color: d.ratio === 0.7 ? "#15803d" : (d.hit_mean === 0 ? "#dc2626" : "#0f766e"), bold: d.ratio === 0.7, anno: `${d.hit_mean.toFixed(1)}% · p50 ${(d.p50_ms/1000).toFixed(1)}s` })), { maxVal: 25, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    c2t.textContent = "Dual-Pool Utilization: Peak KV (Blue) vs. Peak Mamba (Pink)"; c2s.textContent = "Only ratio=0.70 balances both at 65%/65%; at 0.08, 93% of KV sits idle.";
    c2.innerHTML = renderHBarSVG(rows.map(d => ({ label: d.label, value: d.kv_max_pct, marker: d.mamba_max_pct, markerColor: "#fca5a5", color: d.ratio === 0.7 ? "#15803d" : "#2563eb", bold: d.ratio === 0.7, anno: `KV ${d.kv_max_pct.toFixed(0)}% · Mamba ${d.mamba_max_pct.toFixed(0)}%` })), { maxVal: 100, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    setAnalysis("s4b1-analysis", "Inverted-U curve: <code>0.08/0.20</code> starve at <strong>0.0%</strong> (29.1 s), <code>0.70</code> peaks at <strong>15.2%</strong> (14.8 s), and <code>0.90</code> overshoots down to <strong>13.0%</strong>.", "Low ratios allocate only 6–15 Mamba slots (leaving 93% KV idle); high ratios starve KV tokens.", "Static memory ratios fail across diverse prompt depths.");
    thead.innerHTML = `<tr><th>Ratio</th><th class="num">Slots</th><th class="num">KV Pool</th><th class="num">max_run</th><th class="num">Hit %</th><th class="num">p50</th><th class="num">Peak Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.ratio===0.7?'highlight':''}"><td><strong>${d.ratio.toFixed(2)}</strong></td><td class="num">${d.mamba_slots}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num">${d.max_running}</td><td class="num"><strong>${d.hit_mean.toFixed(1)}%</strong></td><td class="num">${d.p50_ms.toFixed(0)}ms</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");
  } else if (tab === "mixed_depth") {
    const rows = s4b.mixed_depth;
    c1t.textContent = "Deep-16K Agent p50 TTFT Spikes 3.84× Under 1K Noise (ms)"; c1s.textContent = "8 deep 16K agents (4t) + K shallow 1K one-shots (36 slots, n=3).";
    c1.innerHTML = renderHBarSVG(rows.map((d, i) => ({ label: d.label, value: d.deep_p50_ms, color: i === 0 ? "#15803d" : "#dc2626", bold: true, anno: `${d.deep_p50_ms.toFixed(0)} ms (${d.deep_slowdown.toFixed(2)}×)` })), { labelW: 140, rightPad: 155, barH: 22, rowGap: 36 });
    c2t.textContent = "Deep-16K Agent Cache Hit Rate Drop (%)"; c2s.textContent = "Deep hit drops 55.9% → 36.5% even with 60% KV free.";
    c2.innerHTML = renderHBarSVG(rows.map((d, i) => ({ label: d.label, value: d.deep_hit_pct, refLine: 74.4, color: i === 0 ? "#15803d" : "#d97706", bold: true, anno: `${d.deep_hit_pct.toFixed(1)}% (all ${d.overall_hit_pct.toFixed(1)}%)` })), { maxVal: 100, labelW: 140, rightPad: 165, barH: 22, rowGap: 36 });
    setAnalysis("s4b1-analysis", "Just <code>K=16</code> cheap 1K bursts spike deep-16K p50 <strong>1,380 → 4,830 ms (3.50×)</strong>, reaching <strong>5,298 ms (3.84×)</strong> at <code>K=48</code>.", "A 1K one-shot consumes the exact same <strong>48.1 MiB Mamba slot</strong> as a 16K agent; depth-blind LRU discards 16× more prefill FLOPs per slot.", "<strong>Heterogeneous-Depth Hazard:</strong> standard LRU fails mixed-depth multi-agent pools.");
    thead.innerHTML = `<tr><th>1K Noise K</th><th class="num">n</th><th class="num">Deep Hit</th><th class="num">Deep p50</th><th class="num">Slowdown</th><th class="num">Shal p50</th><th class="num">Peak M/K</th></tr>`;
    tbody.innerHTML = rows.map((d, i) => `<tr class="${i===0?'highlight':''}"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num"><strong>${d.deep_hit_pct.toFixed(1)}%</strong></td><td class="num"><strong>${d.deep_p50_ms.toFixed(0)}ms</strong></td><td class="num"><span class="badge ${i===0?'green':'red'}">${d.deep_slowdown.toFixed(2)}×</span></td><td class="num">${fmtNum(d.shallow_p50_ms, 0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");
  } else {
    const pRows = s4a.split_cliff, bRows = s4b.split_strategy, pItems = [];
    for (const p of pRows) for (const s of p.siblings) pItems.push({ label: `${p.strategy} · sib #${s.sibling}`, value: s.hit_pct, color: s.hit_pct > 50 ? "#15803d" : "#dc2626", bold: s.hit_pct > 50, anno: `${s.hit_pct.toFixed(1)}% (${s.ttft_ms.toFixed(0)}ms)` });
    c1t.textContent = "Stage 4A: Sub-Chunk Split Cliff (L=4096 < 8192 Chunk)"; c1s.textContent = "no_buffer scores 0% forever; extra_buffer recovers 94.1%.";
    c1.innerHTML = renderHBarSVG(pItems, { maxVal: 100, labelW: 165, rightPad: 135, barH: 16, rowGap: 26 });
    c2t.textContent = "Stage 4B: Chunk-Aligned Branching (L=16384 = 2 × 8192 Chunk)"; c2s.textContent = "chunked_prefill implicitly saves 8K/16K checkpoints, letting no_buffer beat extra_buffer!";
    c2.innerHTML = renderHBarSVG(bRows.map(d => ({ label: d.label, value: d.hit_pct, refLine: d.theo_hit_pct, color: d.condition === "no_buffer" ? "#0f766e" : "#2563eb", bold: true, anno: `${d.hit_pct.toFixed(1)}% · p50 ${d.p50_ms.toFixed(0)}ms (M:${d.mamba_max_pct.toFixed(0)}%)` })), { maxVal: 100, labelW: 155, rightPad: 190, barH: 20, rowGap: 36 });
    setAnalysis("s4b1-analysis", "At <code>4K</code>, <code>no_buffer</code> gets <strong>0%/0%/0%</strong> vs. <code>extra_buffer</code> <strong>94.1%</strong>; yet at <code>16K</code>, <code>no_buffer</code> hits <strong>84.8% (352 ms)</strong> with half the slots!", "<code>_split_node()</code> nulls Mamba state, but chunk multiples trigger <code>cache_unfinished_req()</code> to save implicit 8K/16K checkpoints.", "<code>extra_buffer</code> is vital specifically for <strong>unaligned / sub-chunk</strong> forks.");
    thead.innerHTML = `<tr><th>Pattern (16K, B=8)</th><th>Strategy</th><th class="num">n</th><th class="num">Hit / Theo</th><th class="num">p50</th><th class="num">p95</th><th class="num">Peak Mamba</th></tr>`;
    tbody.innerHTML = bRows.map(d => `<tr><td><strong>${esc(d.experiment_label)}</strong></td><td><code>${esc(d.condition)}</code></td><td class="num">${d.n}</td><td class="num"><span class="badge green">${d.hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.p50_ms.toFixed(0)}ms</strong></td><td class="num">${d.p95_ms.toFixed(0)}ms</td><td class="num">${d.mamba_max_pct.toFixed(0)}%</td></tr>`).join("");
  }
}
function renderStage4BAx2(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b, c1t = document.getElementById("s4b2-c1-title"), c1s = document.getElementById("s4b2-c1-sub"), c2t = document.getElementById("s4b2-c2-title"), c2s = document.getElementById("s4b2-c2-sub"), c1 = document.getElementById("s4b2-chart1"), c2 = document.getElementById("s4b2-chart2"), thead = document.querySelector("#s4b2-table thead"), tbody = document.querySelector("#s4b2-table tbody");
  if (tab === "tool_delay") {
    const rows = s4b.tool_delay_tiers, t = [], r = [];
    c1t.textContent = "p50 TTFT Rescue: L1 Only (0% Hit) vs. L2 HiCache (74.4% Full Ceiling)"; c1s.textContent = "24 unique 16K sessions × 4 turns across d=0.5s, 2.0s, 6.0s (n=3).";
    for (const d of rows) { t.push({ label: `${d.label} · L1 Only`, value: d.l1_p50_ms, color: "#d97706", anno: `${(d.l1_p50_ms/1000).toFixed(1)}s (0% hit)` }, { label: `${d.label} · HiCache`, value: d.hi_p50_ms, color: "#15803d", bold: true, anno: `${(d.hi_p50_ms/1000).toFixed(2)}s (${d.speedup_vs_l1.toFixed(1)}× faster!)` }); r.push({ label: `${d.label} · L1 Only`, value: d.l1_rps, color: "#d97706", anno: `${d.l1_rps.toFixed(2)} req/s` }, { label: `${d.label} · HiCache`, value: d.hi_rps, color: "#0f766e", bold: true, anno: `${d.hi_rps.toFixed(2)} req/s (${d.rps_gain_vs_l1.toFixed(2)}×)` }); }
    c1.innerHTML = renderHBarSVG(t, { width: 585, labelW: 135, rightPad: 175, barH: 18, rowGap: 29 });
    c2t.textContent = "End-to-End Throughput Surge (req/s)"; c2s.textContent = "Throughput jumps 2.66×–3.26× across all external tool delays.";
    c2.innerHTML = renderHBarSVG(r, { width: 585, labelW: 135, rightPad: 155, barH: 18, rowGap: 29 });
    setAnalysis("s4b2-analysis", "L1-only hits <strong>0.0% (25.5–29.8 s)</strong>; L2 HiCache hits <strong>74.4% (100% ceiling)</strong> everywhere, cutting p50 to <strong>2.27 → 0.78 → 0.56 s (13.1× → 36.0× → 45.2×!)</strong>.", "16× smaller KV lets a full 16K state (~560 MiB) reload from 503 GB Host DRAM over PCIe Gen4×16 in ~100 ms.", "<strong>Closes Track A's open boundary:</strong> hybrid compression + L2 offloading solves zero-sharing tool pauses!");
    thead.innerHTML = `<tr><th>Tool Delay</th><th class="num">n</th><th class="num">Off p50 / RPS</th><th class="num">L1 Hit / p50</th><th class="num">HiCache Hit / p50 / RPS</th><th class="num">Gain</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="highlight"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td><td class="num"><span class="badge red">0.0%</span> / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge green">${d.hi_hit_pct.toFixed(1)}%</span> / <strong>${d.hi_p50_ms.toFixed(0)}ms</strong> / <strong>${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(1)}× / ${d.rps_gain_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  } else {
    const rows = s4b.hicache_phase, curve = s4a.curve, byKey = Object.fromEntries(rows.map(r => [r.experiment_name, r]));
    const cellHtml = (key) => { if (!key) return `<div class="phase-cell na">Exceeds 327K L1 @ c=12</div>`; const d = byKey[key], cls = d.hi_hit_pct >= 60 ? "win" : (d.hi_hit_pct >= 30 ? "mid" : "cliff"), tag = d.hi_hit_pct >= 60 ? "HiCache Wins" : (d.hi_hit_pct >= 30 ? "Partial L2 Win" : "L2 Host-KV Cliff"); return `<div class="phase-cell ${cls}"><div class="phase-big">${d.speedup_vs_l1.toFixed(2)}× p50 · ${d.hi_hit_pct.toFixed(1)}% Hit</div><div class="phase-sub">Hi ${(d.hi_p50_ms/1000).toFixed(1)}s vs L1 ${(d.l1_p50_ms/1000).toFixed(1)}s · <strong>${tag}</strong></div></div>`; };
    c1t.textContent = "2D (L, c) Phase Map: Green L2 Win → Red L2 Host-KV Cliff"; c1s.textContent = "24 unique sessions (16 at 64K), 40 L1 Mamba slots + 819K L2 Host KV.";
    c1.innerHTML = `<div class="phase-grid"><div></div><div class="phase-hdr">c = 4</div><div class="phase-hdr">c = 12</div><div class="phase-row-lbl">4K</div>${cellHtml("L4k_c04_g24")}${cellHtml("L4k_c12_g24")}<div class="phase-row-lbl">16K</div>${cellHtml("L16k_c04_g24")}${cellHtml("L16k_c12_g24")}<div class="phase-row-lbl">32K</div>${cellHtml("L32k_c04_g24")}${cellHtml("L32k_c12_g24")}<div class="phase-row-lbl">64K*</div>${cellHtml("L64k_c04_g16")}${cellHtml(null)}</div>`;
    c2t.textContent = "Stage 4A Probe: Recompute vs. L2 PCIe Reload (ms)"; c2s.textContent = "Single-request L2 reload scales 8.0× → 39.8× faster than recompute.";
    const p = []; for (const d of curve) { p.push({ label: `${d.label} · Recompute`, value: d.recompute_ms, color: "#94a3b8", anno: `${d.recompute_ms.toFixed(0)} ms` }, { label: `${d.label} · L2 Reload`, value: d.l2_ms, color: "#0f766e", bold: true, anno: `${d.l2_ms.toFixed(0)} ms (${d.l2_speedup.toFixed(1)}×)` }); }
    c2.innerHTML = renderHBarSVG(p, { width: 580, labelW: 130, rightPad: 155, barH: 15, rowGap: 24 });
    setAnalysis("s4b2-analysis", "4K/16K reach <strong>100% ceiling (2.52×–4.28×)</strong>; <code>32K c=4</code> (<strong>1.4%</strong>) and <code>64K</code> (<strong>0.0%</strong>) collapse.", "24×32K (~792K tok) saturates the 819K L2 Host-KV pool, reproducing LRU thrashing in Tier 2.", "Operators must size Host DRAM for concurrent deep working sets.");
    thead.innerHTML = `<tr><th>(L, c) Cell</th><th class="num">Off p50</th><th class="num">L1 Hit / p50</th><th class="num">HiCache Hit / Theo</th><th class="num">HiCache p50 / RPS</th><th class="num">vs L1</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.hi_hit_pct>=60?'highlight':(d.hi_hit_pct<10?'warn-row':'')}"><td><strong>${esc(d.label)}</strong></td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s</td><td class="num">${d.l1_hit_pct.toFixed(1)}% / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge ${d.hi_hit_pct>=60?'green':(d.hi_hit_pct<10?'red':'amber')}">${d.hi_hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${(d.hi_p50_ms/1000).toFixed(1)}s / ${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  }
}
const S4C_META = {
  slot_thrash_g12: ["<code>HybridVal+HiCache</code> sweeps <strong>all 3 metrics</strong>: #1 hit (<strong>87.0%</strong>), #1 RPS (<strong>4.60 req/s</strong>), and #1 p95 (<strong>14.12 s, -27.1%</strong> vs. <code>stock_hicache</code>, <strong>-29.5%</strong> vs. <code>stock_l1</code>).", "Gateway pacing cuts slot contention, HiCache absorbs overflow, and <code>age_cap</code> prevents cold starvation.", "Uniquely wins peak throughput and lowest tail latency under slot thrashing.", ""],
  mixed_depth_1k_16k: ["<code>stock_l1_direct</code> starves shallow 1K to <strong>19.87 s p50</strong>; <code>HybridVal+HiCache</code> keeps <strong>74.4% deep hit</strong> (1.15 s) while winning <strong>lowest overall p95 (15.15 s, -13.1%)</strong> and 13.60 s shallow p50.", "Greedy engine <code>lpm</code> favors 16K prefix matches over 1K bursts; age-capping guarantees shallow fairness.", "Protects deep-agent reuse without starving shallow interactive turns.", ""],
  hicache_unique_g24: ["<code>stock_l1_direct</code> suffers <strong>49.09 s p95 starvation</strong>; <code>HybridVal+HiCache</code> hits <strong>74.4%</strong>, top RPS (<strong>1.94 req/s</strong>), and lowest <strong>p95 (29.08 s, -40.8% vs. stock_l1, -11.3% vs. stock_hicache)</strong>.", "Modern SGLang eliminates OOMs, yet internal <code>lpm</code> still drains hot cohorts first.", "<strong>2024→2026 Role Inversion:</strong> gateway admission shifts from OOM prevention to <strong>p95 tail-fairness pacing</strong>.", ""],
  boundary_short_unique: ["On short <code>2K</code> unique prompts, <strong><code>stock_hicache_direct</code> wins cleanly</strong> (48.6% hit, 1.50 s p50, 5.49 s p95, 5.22 req/s); gateway queueing degrades p50 (2.57 s) &amp; p95 (6.54 s).", "Tiny reloads (~64 MiB) cause minimal starvation, so front-end queueing adds pure wait.", "<strong>Honest negative boundary:</strong> production gateways should bypass queueing for short prompts!", "red"],
};
const COND_4C = { reuse_off: { label: "Reuse Off", color: "#94a3b8" }, fcfs_proxy_l1: { label: "FCFS Proxy (L1)", color: "#d97706" }, prefix_age_l1: { label: "Prefix-Age (L1)", color: "#8b5cf6" }, hybrid_value_age_l1: { label: "HybridVal (L1)", color: "#15803d" }, stock_l1_direct: { label: "Stock L1 (Direct)", color: "#3b82f6" }, stock_hicache_direct: { label: "Stock HiCache", color: "#0284c7" }, hybrid_value_age_hicache: { label: "HybridVal+HiCache", color: "#0f766e" } };
function renderStage4C(sc) {
  const rows = DATA.stage4c.comparison[sc] || [], m = S4C_META[sc]; setAnalysis("s4c-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s4c-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_4C[d.condition].label, value: d.p50_mean, marker: d.p95_mean, markerColor: d.condition === "stock_l1_direct" && sc !== "boundary_short_unique" ? "#fca5a5" : "#cbd5e1", color: COND_4C[d.condition].color, bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"), anno: `p50 ${(d.p50_mean/1000).toFixed(2)}s · p95 ${(d.p95_mean/1000).toFixed(2)}s` })), { width: 615, labelW: 145, rightPad: 195, barH: 18, rowGap: 32 });
  document.getElementById("s4c-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_4C[d.condition].label, value: sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean, refLine: sc === "mixed_depth_1k_16k" ? 74.4 : d.theo_hit_pct, color: COND_4C[d.condition].color, bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"), anno: `${(sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean).toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s` })), { maxVal: 100, labelW: 145, rightPad: 155, barH: 18, rowGap: 32 });
  const thead = document.querySelector("#s4c-table thead"), tbody = document.querySelector("#s4c-table tbody"), win = sc === "boundary_short_unique" ? "stock_hicache_direct" : "hybrid_value_age_hicache";
  if (sc === "mixed_depth_1k_16k") {
    thead.innerHTML = `<tr><th>Policy</th><th class="num">Hit</th><th class="num">Deep Hit</th><th class="num">Deep p50</th><th class="num">Shal p50</th><th class="num">p50 / p95</th><th class="num">RPS</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num">${d.hit_mean.toFixed(1)}%</td><td class="num"><span class="badge ${d.deep_hit_mean>70?'green':'amber'}">${d.deep_hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.deep_p50_mean.toFixed(0)}ms</strong></td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td><td class="num">${d.p50_mean.toFixed(0)} / <strong>${d.p95_mean.toFixed(0)}ms</strong></td><td class="num">${d.rps_mean.toFixed(2)}</td></tr>`).join("");
  } else {
    thead.innerHTML = `<tr><th>Policy</th><th class="num">Hit % (Theo ${rows[0].theo_hit_pct}%)</th><th class="num">p50</th><th class="num">p95</th><th class="num">Max Wait</th><th class="num">RPS</th><th class="num">Err</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num"><span class="badge ${d.hit_mean>=rows[0].theo_hit_pct*0.9?'green':(d.hit_mean<25?'red':'amber')}">${d.hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.p50_mean.toFixed(0)}ms</strong></td><td class="num"><strong>${d.p95_mean.toFixed(0)}ms</strong></td><td class="num">${d.qmax_mean.toFixed(2)}s</td><td class="num"><strong>${d.rps_mean.toFixed(2)}</strong></td><td class="num"><span class="badge green">${d.errors}</span></td></tr>`).join("");
  }
}
function renderStage4CAblation() {
  const abl = DATA.stage4c.ablation, W = 540, H = 240, padL = 52, padR = 24, padT = 22, padB = 38, plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 48.0) * plotW, sy = y => padT + plotH - (y / 85.0) * plotH;
  let svg = "";
  for (let y = 0; y <= 80; y += 20) svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/><text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  for (let x = 0; x <= 45; x += 10) svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/><text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  svg += `<line x1="${padL}" y1="${sy(74.4).toFixed(1)}" x2="${W-padR}" y2="${sy(74.4).toFixed(1)}" stroke="#0f766e" stroke-width="1.8" stroke-dasharray="5 3"/><text x="${W-padR-4}" y="${sy(74.4)-6}" text-anchor="end" font-size="10" font-weight="700" fill="#0f766e">L2 HiCache Reference (74.4% Deep Hit, 15.1s p95)</text><text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">Max Queue Wait qmax (s — lower fairer)</text><text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">Deep-16K Hit Rate (%)</text>`;
  for (const d of abl) { const cx = sx(d.qmax_mean), cy = sy(d.deep_hit_mean), col = d.condition === "hybrid_value_age_capinf" ? "#dc2626" : (d.is_baseline ? "#d97706" : (d.condition === "hybrid_value_age_cap8p0" ? "#1d4ed8" : "#15803d")); svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="2"/>`; if (d.condition === "hybrid_value_age_capinf" || d.condition === "hybrid_value_age_cap8p0" || d.condition === "hybrid_value_age_cap15p0") { const right = d.condition === "hybrid_value_age_capinf"; svg += `<text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.condition==='hybrid_value_age_cap15p0'?14:-7)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.deep_hit_mean}%)</text>`; } }
  svg += `<text x="${sx(18.2)+8}" y="${sy(37.6)+14}" font-size="9.5" fill="#475569">Cluster: FCFS / 2s / 5s / 8s (36.5–37.6%)</text>`;
  document.getElementById("s4c-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
  document.querySelector("#s4c-abl-table tbody").innerHTML = abl.map(d => `<tr class="${d.condition==='hybrid_value_age_capinf'?'warn-row':''}"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.deep_hit_mean.toFixed(1)}%</td><td class="num">${d.deep_p50_mean.toFixed(0)}ms</td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td><td class="num">${(d.p95_mean/1000).toFixed(1)}s</td><td class="num">${d.qmax_mean.toFixed(1)}s</td></tr>`).join("");
}
function renderRawTable() {
  const st = document.getElementById("raw-stage").value, q = document.getElementById("raw-search").value.trim().toLowerCase();
  const filtered = DATA.raw.filter(r => (st === "all" || String(r.stage) === st) && (!q || r.run_id.toLowerCase().includes(q) || r.group.toLowerCase().includes(q) || r.condition.toLowerCase().includes(q) || r.pool.toLowerCase().includes(q) || r.status.toLowerCase().includes(q)));
  document.getElementById("raw-count").textContent = `Showing ${filtered.length} / ${DATA.raw.length} real rows`;
  document.querySelector("#raw-table tbody").innerHTML = filtered.map(r => `<tr><td><span class="badge ${String(r.stage).startsWith('4')?'teal':'blue'}">S${esc(r.stage)}</span></td><td><code>${esc(r.run_id)}</code></td><td>${esc(r.group)}</td><td><code>${esc(r.condition)}</code></td><td style="font-size:0.79rem;white-space:nowrap">${esc(r.pool)}</td><td style="font-size:0.79rem">${esc(r.metric_main)}</td><td class="num">${r.hit_pct!=null?r.hit_pct.toFixed(1)+'%':'n/a'}</td><td class="num">${r.errors>0?`<span class="badge red">${r.errors}</span>`:'0'}</td><td><span class="badge ${r.status.startsWith('warn')?'red':(r.status==='adapted'?'amber':(r.status==='probe'?'purple':'green'))}">${esc(r.status)}</span></td></tr>`).join("");
}
document.querySelectorAll("#s1-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s1-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage1(Number(b.dataset.par));}));
document.querySelectorAll("#s2-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s2-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage2(b.dataset.sweep);}));
document.querySelectorAll("#s3-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s3-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage3(b.dataset.sc);}));
document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage4BAx1(b.dataset.tab);}));
document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage4BAx2(b.dataset.tab);}));
document.querySelectorAll("#s4c-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s4c-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage4C(b.dataset.sc);}));
document.getElementById("raw-stage").addEventListener("change", renderRawTable);
document.getElementById("raw-search").addEventListener("input", renderRawTable);
renderStage1(64); renderStage2("cache_pressure_workset"); renderStage3("a10g_g12_m026"); renderStage3Ablation();
renderStage4BAx1("slot_thrashing"); renderStage4BAx2("tool_delay"); renderStage4C("slot_thrash_g12"); renderStage4CAblation(); renderRawTable();
"""

JS_CN = JS_CORE + r"""
function setAnalysis(id, a, b, c, cls = "") {
  const el = document.getElementById(id); el.className = "analysis-box" + (cls ? " " + cls : "");
  el.innerHTML = `<div class="analysis-col"><h5>📊 图表解读（看什么）</h5><p>${a}</p></div><div class="analysis-col"><h5>🔬 机制归因（为什么）</h5><p>${b}</p></div><div class="analysis-col"><h5>💡 论证结论（说明什么）</h5><p>${c}</p></div>`;
}
function renderStage1(par) {
  const subset = DATA.stage1.filter(d => d.parallel === par);
  const ctx = par === 64 ? [{ label: "论文 Fig.5 (跨系统)", value: 6.4, color: "#94a3b8", anno: "最高 6.4× (参考)" }, { label: "博客 Fig.1 (跨系统)", value: 5.0, color: "#94a3b8", anno: "最高 5.0× (参考)" }] : [{ label: "论文 Fig.6 (跨系统)", value: 3.7, color: "#94a3b8", anno: "最高 3.7× (参考)" }];
  document.getElementById("s1-speedup-chart").innerHTML = renderHBarSVG([...subset.map(d => ({ label: `${d.short_label} (p=${d.parallel})`, value: d.speedup, color: "#d97706", bold: true, anno: `${d.speedup.toFixed(2)}× adapted` })), { divider: "论文跨系统对比参考（独立口径）" }, ...ctx], { labelW: 150, rightPad: 145 });
  document.getElementById("s1-hit-chart").innerHTML = renderHBarSVG(subset.map(d => ({ label: `${d.short_label} (p=${d.parallel})`, value: d.on_hit_pct, color: "#15803d", bold: true, anno: `${d.on_hit_pct.toFixed(1)}% (off: 0%)` })), { maxVal: 100, labelW: 140, rightPad: 135, band: [50, 99], bandLabel: "论文 Fig.13 范围 (50%–99%)" });
}
const S2_META = {
  cache_pressure_workset: ["固定 12.8K KV，前缀组 <code>g=1→24</code> 使命中率从 <strong>91.0% 跌至 0.7%</strong>，p50 加速比 <strong>2.02× → 0.99×</strong>。", "FCFS 轮转不断插入新组并按 LRU 淘汰尚未跑完的老前缀。", "确诊 2024 单池核心瓶颈：<strong>容量诱发的 LRU 前缀抖动</strong>。"],
  cache_pressure_capacity: ["固定 <code>g=12</code>，KV 扩至 16.1K → 30.6K，命中率从 <strong>18.9% → 35.0% → 84.6%</strong>（满额上限）。", "30.6K 足以同时装下 12 组完整工作集，LRU 淘汰消失。", "反向证实瓶颈纯粹来自 KV 容量而非前缀匹配失误。"],
  tool_delay: ["在 <code>0s→5s</code> 工具延迟下，12.8K KV 命中被压制在 <strong>36.7%–46.5%</strong>（流失 >40 pp）。", "工具调用停顿期间，并发组趁机占用并淘汰睡眠会话。", "外部工具停顿会显著放大单池缓存驱逐。"],
  concurrency: ["A10G 等效 16.1K KV 上，<code>c=1→16</code> 达 <strong>3.98×</strong>，但 <strong><code>c=32</code> 崩溃（32 请求失败）</strong>。", "未限流高并发钉死 16,042/16,075 KV（<code>token usage=1.00</code>），触发 <code>Decode OOM</code>。", "暴露 2024 引擎的 <strong>Radix-Pinning OOM</strong> 稳定性隐患。"],
  trajectory_turns: ["容量充裕（46.8K）时，单轮突发 <strong>0%</strong>，扩展到 4–8 轮恢复 <strong>72.9%–85.6%</strong>（<strong>6.83×–7.00×</strong>）。", "多轮后续请求复用了已写回前缀树的完整对话历史。", "装得下工作集时，长多轮 Agent 是前缀缓存的天然受益者。"],
  prefix_length: ["16 个共享前缀请求同时到达仅命中 <strong>0.0%–12.3%</strong>（理论 88.6%–92.0%）。", "<code>model_rpc.py:426</code> 仅在请求完成时写回前缀树，同批次冷请求互相不可见。", "揭示 <code>v0.1.5</code> 的冷突发惊群效应。"],
  arrival_rate: ["固定速率到达（<code>2–8 sess/s</code>, 1.5s 延迟）命中稳定在 <strong>50.8%–54.4%</strong>（1.26×–2.10×）。", "错峰减轻了瞬时突发，但 12.8K 仍装不下全部活跃组。", "平稳流量下紧缩单池 KV 仍损失约 35 pp 潜在复用。"],
};
function renderStage2(sweep) {
  const items = DATA.stage2[sweep] || [], meta = S2_META[sweep] || ["","",""]; setAnalysis("s2-analysis", meta[0], meta[1], meta[2], sweep === "concurrency" ? "red" : "blue");
  const t = []; for (const d of items) { t.push({ label: `${d.short} · off`, value: d.off_t50_mean, color: "#94a3b8", anno: `${d.off_t50_mean.toFixed(0)} ms` }, { label: `${d.short} · on`, value: d.on_t50_mean, color: d.on_errors > 0 ? "#dc2626" : "#d97706", bold: true, anno: `${d.on_t50_mean.toFixed(0)} ms (${d.speedup ? d.speedup.toFixed(2)+'×' : 'n/a'}${d.on_errors ? ', OOM!' : ''})` }); }
  document.getElementById("s2-ttft-chart").innerHTML = renderHBarSVG(t, { width: 585, labelW: 150, rightPad: 170, barH: 15, rowGap: 24 });
  document.getElementById("s2-hit-chart").innerHTML = renderHBarSVG(items.map(d => ({ label: d.short, value: d.on_hit_mean, refLine: d.theo_hit_pct, color: d.on_hit_mean < 45 ? "#dc2626" : "#15803d", bold: true, anno: `${d.on_hit_mean.toFixed(1)}% (理论 ${d.theo_hit_pct}%)` })), { maxVal: 100, labelW: 135, rightPad: 150, barH: 20, rowGap: 34 });
  document.querySelector("#s2-table tbody").innerHTML = items.map(d => `<tr class="${d.on_errors>0?'warn-row':''}"><td><strong>${esc(d.short)}</strong></td><td class="num">${d.n}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num"><strong>${d.on_t50_mean.toFixed(0)}</strong></td><td class="num">${d.off_t50_mean.toFixed(0)}</td><td class="num"><strong>${d.speedup?d.speedup.toFixed(2)+'×':'n/a'}</strong></td><td class="num"><span class="badge ${d.on_hit_mean<45?'red':'green'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num">${d.on_rps.toFixed(2)} / ${d.off_rps.toFixed(2)}</td><td class="num">${d.on_errors>0?`<span class="badge red">${d.on_errors} OOM</span>`:'<span class="badge green">0</span>'}</td></tr>`).join("");
}
const S3_META = {
  a10g_g12_m026: ["A10G 16.1K KV 下，<code>stock_lpm</code> <strong>3/3 OOM</strong>；自研 <code>Prefix-Age</code> 网关命中 <strong>84.6%（满额）</strong>、p50 快 <strong>13.0×</strong>（354ms）、吞吐 +37.8%、0 OOM。", "限制并发消除 Pinning OOM，热前缀聚合让同组会话集中完成。", "共享前缀场景下，零侵入网关准入彻底解决 2024 抖动与 OOM。", "blue"],
  workset_g12_m024: ["紧缩 12.8K 下，<code>stock_lpm</code> 2/3 OOM；<code>Prefix-Age</code> 命中 <strong>16.5%→81.3%</strong>、p50 快 <strong>11.2×</strong>、0 OOM（代价：p95 5.79→9.60s）。", "推迟冷组换取热组驻留，产生可控的尾部排队。", "印证了局部性与公平性权衡，可通过 <code>age_cap_s</code> 精确调节。", "blue"],
  tool_delay_g8_m024: ["交错到达 + 0.5s 延迟下，<code>stock_lpm</code> 1/3 OOM；同并发下 <code>Prefix-Age</code> 命中高 <strong>+37.4 pp</strong>（76.7%）、p50 快 <strong>6.8×</strong>。", "工具停顿期间同组兄弟会话接棒，零显存刷新共享前缀热度。", "跨会话共享是纯 L1 前端调度抵御工具停顿的前提。", "blue"],
  workset_g24_m024: ["<strong>24 个唯一前缀</strong>下，<code>Prefix-Age</code> 仅命中 <strong>8.8%</strong>（理论 73.1%），吞吐零提升，p95 反恶化 +41%（9.47s）。", "没有共享兄弟会话，work-conserving 代理在 0.5s 停顿期间放进冷会话直接把睡眠会话踢出 GPU。", "<strong>Track A 硬边界：</strong>纯 L1 前端救不了唯一前缀停顿——直接引出 Track B！", "red"],
};
const COND_S3 = { reuse_off: { label: "Reuse Off (FCFS)", color: "#94a3b8" }, reuse_on_stock_lpm: { label: "Stock LPM (直连)", color: "#3b82f6" }, reuse_on_fcfs_proxy: { label: "FCFS Proxy (同并发)", color: "#d97706" }, reuse_on_prefix_age: { label: "Prefix-Age (自研)", color: "#15803d" } };
function renderStage3(sc) {
  const rows = DATA.stage3.comparison[sc] || [], m = S3_META[sc]; setAnalysis("s3-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s3-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_S3[d.condition].label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1", color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age", anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms${d.oom_runs ? ` (${d.oom_runs}/3 OOM)` : ''}` })), { width: 605, labelW: 150, rightPad: 225, barH: 20, rowGap: 36 });
  document.getElementById("s3-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_S3[d.condition].label, value: d.hit_mean, refLine: d.theo_hit_pct, color: d.oom_runs > 0 ? "#dc2626" : COND_S3[d.condition].color, bold: d.condition === "reuse_on_prefix_age", anno: `${d.hit_mean.toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s` })), { maxVal: 100, labelW: 150, rightPad: 150, barH: 20, rowGap: 36 });
}
function renderStage3Ablation() {
  const abl = DATA.stage3.ablation, W = 540, H = 240, padL = 52, padR = 24, padT = 20, padB = 38, plotW = W - padL - padR, plotH = H - padT - padB;
  const sx = x => padL + (x / 17.5) * plotW, sy = y => padT + plotH - (y / 100) * plotH;
  let svg = "";
  for (let y = 0; y <= 100; y += 20) svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/><text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10" fill="#64748b">${y}%</text>`;
  for (let x = 0; x <= 16; x += 4) svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/><text x="${sx(x)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#64748b">${x}s</text>`;
  svg += `<text x="${padL+plotW/2}" y="${H-5}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">最大排队等待 qmax（秒，越低越公平）</text><text x="14" y="${padT+plotH/2}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155" transform="rotate(-90 14 ${padT+plotH/2})">缓存命中率 (%)</text>`;
  const pts = abl.filter(d => !d.is_baseline);
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.4" points="${pts.map(d => `${sx(d.qmax_mean).toFixed(1)},${sy(d.hit_mean).toFixed(1)}`).join(" ")}"/>`;
  for (const d of abl) { const cx = sx(d.qmax_mean), cy = sy(d.hit_mean), col = d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"), right = d.label === "15s Cap" || d.label === "No Cap"; svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${d.label==='8s Cap'?6.5:5}" fill="${col}" stroke="#fff" stroke-width="2"/><text x="${(cx+(right?-8:8)).toFixed(1)}" y="${(cy+(d.label==='15s Cap'?15:-8)).toFixed(1)}" text-anchor="${right?'end':'start'}" font-size="9.8" font-weight="700" fill="${col}">${esc(d.label)} (${d.hit_mean}%)</text>`; }
  document.getElementById("s3-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
  document.getElementById("s3-age-ttft-chart").innerHTML = renderHBarSVG(abl.map(d => ({ label: d.label, value: d.t50_mean, marker: d.t95_mean, markerColor: "#cbd5e1", color: d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"), bold: d.label === "8s Cap" || d.label === "2s Cap", anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms` })), { labelW: 95, rightPad: 175, barH: 18, rowGap: 32 });
}
function renderStage4BAx1(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b, c1t = document.getElementById("s4b1-c1-title"), c1s = document.getElementById("s4b1-c1-sub"), c2t = document.getElementById("s4b1-c2-title"), c2s = document.getElementById("s4b1-c2-sub"), c1 = document.getElementById("s4b1-chart1"), c2 = document.getElementById("s4b1-chart2"), thead = document.querySelector("#s4b1-table thead"), tbody = document.querySelector("#s4b1-table tbody");
  if (tab === "slot_thrashing") {
    const rows = s4b.slot_thrashing, t = [];
    c1t.textContent = "实测命中断崖 vs. 理论上限（注意：KV 池 79% 空闲！）"; c1s.textContent = "36 Mamba 槽位 + 262K KV（8 GB），n=3。";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({ label: `${d.label} (KV仅用${d.kv_max_pct}%)`, value: d.on_hit_mean, refLine: d.theo_hit_pct, color: d.on_hit_mean > 50 ? "#15803d" : (d.on_hit_mean > 15 ? "#d97706" : "#dc2626"), bold: true, anno: `${d.on_hit_mean.toFixed(1)}% (理论 ${d.theo_hit_pct}%)` })), { maxVal: 100, labelW: 155, rightPad: 150, barH: 22, rowGap: 36 });
    c2t.textContent = "p50 TTFT：Reuse Off vs. L1 MambaRadixCache（ms）"; c2s.textContent = "g=32 时 L1（22.2s）因纯淘汰开销反而略慢于 off（21.6s）。";
    for (const d of rows) { t.push({ label: `${d.label} · off`, value: d.off_p50_ms, color: "#94a3b8", anno: `${d.off_p50_ms.toFixed(0)} ms` }, { label: `${d.label} · L1`, value: d.on_p50_ms, color: d.speedup > 2 ? "#0f766e" : "#dc2626", bold: true, anno: `${d.on_p50_ms.toFixed(0)} ms (${d.speedup.toFixed(2)}×)` }); }
    c2.innerHTML = renderHBarSVG(t, { width: 585, labelW: 110, rightPad: 165, barH: 15, rowGap: 24 });
    setAnalysis("s4b1-analysis", "即使 <strong>79% KV 显存完全空着（<code>kv_max=21%</code>）</strong>，<code>g=4→32</code> 命中率仍从 <strong>89.2% 暴跌至 0.0%</strong>，加速比 <strong>5.01× → 0.97×</strong>。", "源码 <code>mamba_radix_cache.py:738-808</code> 证实：Mamba 槽满后 <code>evict_mamba() → _evict_leaf_node()</code> 会<strong>级联释放整条分支的 Full-KV</strong>。", "<strong>2026 核心规律：</strong>瓶颈从 KV token 迁至 <strong>Mamba 循环状态槽位</strong>！");
    thead.innerHTML = `<tr><th>前缀组</th><th class="num">n</th><th class="num">命中 / 理论</th><th class="num">L1 p50</th><th class="num">Off p50</th><th class="num">加速比</th><th class="num">峰值 Mamba / KV</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.on_hit_mean===0?'warn-row':''}"><td><strong>${d.label}</strong></td><td class="num">${d.n}</td><td class="num"><span class="badge ${d.on_hit_mean>50?'green':'red'}">${d.on_hit_mean.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.on_p50_ms.toFixed(0)}ms</strong></td><td class="num">${d.off_p50_ms.toFixed(0)}ms</td><td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td><td class="num">${d.mamba_max_pct.toFixed(0)}% / <strong>${d.kv_max_pct.toFixed(0)}%</strong></td></tr>`).join("");
  } else if (tab === "mamba_ratio") {
    const rows = s4b.mamba_ratio;
    c1t.textContent = "静态内存切分 U 型曲线 (--mamba-full-memory-ratio)"; c1s.textContent = "固定 mem=0.28（L=8K, g=12, n=2），峰值在 ratio=0.70。";
    c1.innerHTML = renderHBarSVG(rows.map(d => ({ label: d.label, value: d.hit_mean, color: d.ratio === 0.7 ? "#15803d" : (d.hit_mean === 0 ? "#dc2626" : "#0f766e"), bold: d.ratio === 0.7, anno: `${d.hit_mean.toFixed(1)}% · p50 ${(d.p50_ms/1000).toFixed(1)}s` })), { maxVal: 25, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    c2t.textContent = "双池利用率失衡：Peak KV（深蓝）vs. Peak Mamba（浅红）"; c2s.textContent = "ratio=0.70 实现 65%/65% 均衡；ratio=0.08 时 93% KV 闲置。";
    c2.innerHTML = renderHBarSVG(rows.map(d => ({ label: d.label, value: d.kv_max_pct, marker: d.mamba_max_pct, markerColor: "#fca5a5", color: d.ratio === 0.7 ? "#15803d" : "#2563eb", bold: d.ratio === 0.7, anno: `KV ${d.kv_max_pct.toFixed(0)}% · Mamba ${d.mamba_max_pct.toFixed(0)}%` })), { maxVal: 100, labelW: 140, rightPad: 155, barH: 20, rowGap: 34 });
    setAnalysis("s4b1-analysis", "倒 U 曲线：<code>0.08/0.20</code> 为 <strong>0.0%</strong>（29.1s），<code>0.70</code> 峰值 <strong>15.2%</strong>（14.8s），<code>0.90</code> 回落至 <strong>13.0%</strong>。", "过低饿死 Mamba 槽位（93% KV 空转），过高反过来饿死 KV。", "静态比例难以适配多变深度的 Agent 负载。");
    thead.innerHTML = `<tr><th>Ratio</th><th class="num">槽位</th><th class="num">KV Pool</th><th class="num">max_run</th><th class="num">命中率</th><th class="num">p50</th><th class="num">峰值 M/K</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.ratio===0.7?'highlight':''}"><td><strong>${d.ratio.toFixed(2)}</strong></td><td class="num">${d.mamba_slots}</td><td class="num">${d.kv_tokens.toLocaleString()}</td><td class="num">${d.max_running}</td><td class="num"><strong>${d.hit_mean.toFixed(1)}%</strong></td><td class="num">${d.p50_ms.toFixed(0)}ms</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");
  } else if (tab === "mixed_depth") {
    const rows = s4b.mixed_depth;
    c1t.textContent = "深度 16K Agent 中位延迟随 1K 噪声激增 3.84×（ms）"; c1s.textContent = "8×16K 深度 Agent 混入 K=0/16/48/96 个 1K 一次性请求（36 槽，n=3）。";
    c1.innerHTML = renderHBarSVG(rows.map((d, i) => ({ label: d.label, value: d.deep_p50_ms, color: i === 0 ? "#15803d" : "#dc2626", bold: true, anno: `${d.deep_p50_ms.toFixed(0)} ms (${d.deep_slowdown.toFixed(2)}×)` })), { labelW: 140, rightPad: 155, barH: 22, rowGap: 36 });
    c2t.textContent = "深度 16K Agent 命中率下跌（%）"; c2s.textContent = "60% KV 空闲，但深度命中从 55.9% 跌至 36.5%。";
    c2.innerHTML = renderHBarSVG(rows.map((d, i) => ({ label: d.label, value: d.deep_hit_pct, refLine: 74.4, color: i === 0 ? "#15803d" : "#d97706", bold: true, anno: `${d.deep_hit_pct.toFixed(1)}% (总 ${d.overall_hit_pct.toFixed(1)}%)` })), { maxVal: 100, labelW: 140, rightPad: 165, barH: 22, rowGap: 36 });
    setAnalysis("s4b1-analysis", "仅加入 <code>K=16</code> 个 1K 请求就使深度 p50 暴涨 <strong>3.50×（1,380→4,830ms）</strong>，<code>K=48</code> 达 <strong>3.84×（5,298ms）</strong>。", "1K 与 16K 占同等 <strong>48.1 MiB Mamba 槽位</strong>，深度盲目 LRU 丢弃了 16 倍重算 FLOPs。", "<strong>混合深度不公平陷阱：</strong>传统 LRU 极易被短突发冲垮深层 Agent。");
    thead.innerHTML = `<tr><th>1K 噪声 K</th><th class="num">n</th><th class="num">深度命中</th><th class="num">深度 p50</th><th class="num">变慢</th><th class="num">浅层 p50</th><th class="num">峰值 M/K</th></tr>`;
    tbody.innerHTML = rows.map((d, i) => `<tr class="${i===0?'highlight':''}"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num"><strong>${d.deep_hit_pct.toFixed(1)}%</strong></td><td class="num"><strong>${d.deep_p50_ms.toFixed(0)}ms</strong></td><td class="num"><span class="badge ${i===0?'green':'red'}">${d.deep_slowdown.toFixed(2)}×</span></td><td class="num">${fmtNum(d.shallow_p50_ms, 0)}</td><td class="num">${d.mamba_max_pct.toFixed(0)}% / ${d.kv_max_pct.toFixed(0)}%</td></tr>`).join("");
  } else {
    const pRows = s4a.split_cliff, bRows = s4b.split_strategy, pItems = [];
    for (const p of pRows) for (const s of p.siblings) pItems.push({ label: `${p.strategy} · 分支#${s.sibling}`, value: s.hit_pct, color: s.hit_pct > 50 ? "#15803d" : "#dc2626", bold: s.hit_pct > 50, anno: `${s.hit_pct.toFixed(1)}% (${s.ttft_ms.toFixed(0)}ms)` });
    c1t.textContent = "Stage 4A：子 Chunk 分叉断崖（L=4096 < 8192）"; c1s.textContent = "no_buffer 永久 0%；extra_buffer 恢复 94.1%。";
    c1.innerHTML = renderHBarSVG(pItems, { maxVal: 100, labelW: 165, rightPad: 135, barH: 16, rowGap: 26 });
    c2t.textContent = "Stage 4B：Chunk 对齐分叉（L=16384 = 2 × 8192）"; c2s.textContent = "chunked_prefill 隐式存 8K/16K 检查点，反使 no_buffer 胜出！";
    c2.innerHTML = renderHBarSVG(bRows.map(d => ({ label: d.label, value: d.hit_pct, refLine: d.theo_hit_pct, color: d.condition === "no_buffer" ? "#0f766e" : "#2563eb", bold: true, anno: `${d.hit_pct.toFixed(1)}% · p50 ${d.p50_ms.toFixed(0)}ms (M:${d.mamba_max_pct.toFixed(0)}%)` })), { maxVal: 100, labelW: 155, rightPad: 190, barH: 20, rowGap: 36 });
    setAnalysis("s4b1-analysis", "<code>4K</code> 下 <code>no_buffer</code> 永久 <strong>0%</strong>（<code>extra_buffer</code> 94.1%）；但 <code>16K</code> 下 <code>no_buffer</code> 反拿 <strong>84.8%（352ms）</strong>且槽位减半！", "<code>_split_node()</code> 不切分 Mamba 状态，但 chunk 整数倍时 <code>cache_unfinished_req()</code> 顺手存了检查点。", "<code>extra_buffer</code> 专门对<strong>非对齐/子 chunk</strong> 分叉不可或缺。");
    thead.innerHTML = `<tr><th>分叉模式 (16K, B=8)</th><th>策略</th><th class="num">n</th><th class="num">命中 / 理论</th><th class="num">p50</th><th class="num">p95</th><th class="num">峰值 Mamba</th></tr>`;
    tbody.innerHTML = bRows.map(d => `<tr><td><strong>${esc(d.experiment_label)}</strong></td><td><code>${esc(d.condition)}</code></td><td class="num">${d.n}</td><td class="num"><span class="badge green">${d.hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${d.p50_ms.toFixed(0)}ms</strong></td><td class="num">${d.p95_ms.toFixed(0)}ms</td><td class="num">${d.mamba_max_pct.toFixed(0)}%</td></tr>`).join("");
  }
}
function renderStage4BAx2(tab) {
  const s4a = DATA.stage4a, s4b = DATA.stage4b, c1t = document.getElementById("s4b2-c1-title"), c1s = document.getElementById("s4b2-c1-sub"), c2t = document.getElementById("s4b2-c2-title"), c2s = document.getElementById("s4b2-c2-sub"), c1 = document.getElementById("s4b2-chart1"), c2 = document.getElementById("s4b2-chart2"), thead = document.querySelector("#s4b2-table thead"), tbody = document.querySelector("#s4b2-table tbody");
  if (tab === "tool_delay") {
    const rows = s4b.tool_delay_tiers, t = [], r = [];
    c1t.textContent = "p50 逆袭：L1 Only (0%) vs. L2 HiCache (74.4% 满额)"; c1s.textContent = "24 个完全独立 16K 会话 × 4 轮，d=0.5s / 2.0s / 6.0s（n=3）。";
    for (const d of rows) { t.push({ label: `${d.label} · L1 Only`, value: d.l1_p50_ms, color: "#d97706", anno: `${(d.l1_p50_ms/1000).toFixed(1)}s (0% 命中)` }, { label: `${d.label} · HiCache`, value: d.hi_p50_ms, color: "#15803d", bold: true, anno: `${(d.hi_p50_ms/1000).toFixed(2)}s (快 ${d.speedup_vs_l1.toFixed(1)}×!)` }); r.push({ label: `${d.label} · L1 Only`, value: d.l1_rps, color: "#d97706", anno: `${d.l1_rps.toFixed(2)} req/s` }, { label: `${d.label} · HiCache`, value: d.hi_rps, color: "#0f766e", bold: true, anno: `${d.hi_rps.toFixed(2)} req/s (${d.rps_gain_vs_l1.toFixed(2)}×)` }); }
    c1.innerHTML = renderHBarSVG(t, { width: 585, labelW: 135, rightPad: 175, barH: 18, rowGap: 29 });
    c2t.textContent = "端到端吞吐暴涨（req/s）"; c2s.textContent = "三档工具延迟下吞吐全线提升 2.66×–3.26×。";
    c2.innerHTML = renderHBarSVG(r, { width: 585, labelW: 135, rightPad: 155, barH: 18, rowGap: 29 });
    setAnalysis("s4b2-analysis", "纯 L1 全线 <strong>0.0%（25.5–29.8s）</strong>；L2 HiCache 全线 <strong>74.4%（满额）</strong>，p50 降至 <strong>2.27 → 0.78 → 0.56s（快 13.1× → 36.0× → 45.2×！）</strong>。", "KV 缩小 16× 让 16K 状态仅 ~560 MiB，PCIe Gen4×16 从 503 GB 主机内存重载只需 ~100ms。", "<strong>完美攻克 Track A 死局：</strong>混合压缩 + L2 卸载化解唯一前缀工具停顿！");
    thead.innerHTML = `<tr><th>工具延迟</th><th class="num">n</th><th class="num">Off p50 / RPS</th><th class="num">L1 命中 / p50</th><th class="num">HiCache 命中 / p50 / RPS</th><th class="num">提速</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="highlight"><td><strong>${esc(d.label)}</strong></td><td class="num">${d.n}</td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s / ${d.off_rps.toFixed(2)}</td><td class="num"><span class="badge red">0.0%</span> / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge green">${d.hi_hit_pct.toFixed(1)}%</span> / <strong>${d.hi_p50_ms.toFixed(0)}ms</strong> / <strong>${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(1)}× / ${d.rps_gain_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  } else {
    const rows = s4b.hicache_phase, curve = s4a.curve, byKey = Object.fromEntries(rows.map(r => [r.experiment_name, r]));
    const cellHtml = (key) => { if (!key) return `<div class="phase-cell na">超 327K L1 上限</div>`; const d = byKey[key], cls = d.hi_hit_pct >= 60 ? "win" : (d.hi_hit_pct >= 30 ? "mid" : "cliff"), tag = d.hi_hit_pct >= 60 ? "L2 完胜" : (d.hi_hit_pct >= 30 ? "L2 部分胜" : "L2 主机断崖"); return `<div class="phase-cell ${cls}"><div class="phase-big">${d.speedup_vs_l1.toFixed(2)}× p50 · ${d.hi_hit_pct.toFixed(1)}% 命中</div><div class="phase-sub">Hi ${(d.hi_p50_ms/1000).toFixed(1)}s vs L1 ${(d.l1_p50_ms/1000).toFixed(1)}s · <strong>${tag}</strong></div></div>`; };
    c1t.textContent = "2D (L, c) 相图：绿区 L2 完胜 → 红区二阶 Host-KV 断崖"; c1s.textContent = "24 独立会话（64K 为 16 个），40 L1 槽 + 819K L2 Host KV。";
    c1.innerHTML = `<div class="phase-grid"><div></div><div class="phase-hdr">c = 4</div><div class="phase-hdr">c = 12</div><div class="phase-row-lbl">4K</div>${cellHtml("L4k_c04_g24")}${cellHtml("L4k_c12_g24")}<div class="phase-row-lbl">16K</div>${cellHtml("L16k_c04_g24")}${cellHtml("L16k_c12_g24")}<div class="phase-row-lbl">32K</div>${cellHtml("L32k_c04_g24")}${cellHtml("L32k_c12_g24")}<div class="phase-row-lbl">64K*</div>${cellHtml("L64k_c04_g16")}${cellHtml(null)}</div>`;
    c2t.textContent = "Stage 4A 微探针：重算 vs. L2 PCIe 重载（ms）"; c2s.textContent = "单请求 L2 重载相对重算从 8.0× 一路扩大到 39.8×。";
    const p = []; for (const d of curve) { p.push({ label: `${d.label} · 重算`, value: d.recompute_ms, color: "#94a3b8", anno: `${d.recompute_ms.toFixed(0)} ms` }, { label: `${d.label} · L2 重载`, value: d.l2_ms, color: "#0f766e", bold: true, anno: `${d.l2_ms.toFixed(0)} ms (快 ${d.l2_speedup.toFixed(1)}×)` }); }
    c2.innerHTML = renderHBarSVG(p, { width: 580, labelW: 120, rightPad: 165, barH: 15, rowGap: 24 });
    setAnalysis("s4b2-analysis", "4K/16K 全线 <strong>100% 满额（2.52×–4.28×）</strong>；到 <code>32K c=4</code>（<strong>1.4%</strong>）与 <code>64K</code>（<strong>0.0%</strong>）断崖失效。", "24×32K（~792K）逼近 819K L2 Host-KV 上限，LRU 抖动在 L2 层重演。", "并发长上下文部署必须为 L2 Host DRAM 留足工作集容量。");
    thead.innerHTML = `<tr><th>(L, c)</th><th class="num">Off p50</th><th class="num">L1 命中 / p50</th><th class="num">HiCache 命中 / 理论</th><th class="num">HiCache p50 / RPS</th><th class="num">相对 L1</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.hi_hit_pct>=60?'highlight':(d.hi_hit_pct<10?'warn-row':'')}"><td><strong>${esc(d.label)}</strong></td><td class="num">${(d.off_p50_ms/1000).toFixed(1)}s</td><td class="num">${d.l1_hit_pct.toFixed(1)}% / ${(d.l1_p50_ms/1000).toFixed(1)}s</td><td class="num"><span class="badge ${d.hi_hit_pct>=60?'green':(d.hi_hit_pct<10?'red':'amber')}">${d.hi_hit_pct.toFixed(1)}%</span> / ${d.theo_hit_pct}%</td><td class="num"><strong>${(d.hi_p50_ms/1000).toFixed(1)}s / ${d.hi_rps.toFixed(2)}</strong></td><td class="num"><strong>${d.speedup_vs_l1.toFixed(2)}×</strong></td></tr>`).join("");
  }
}
const S4C_META = {
  slot_thrash_g12: ["<code>HybridVal+HiCache</code> 拿下<strong>三冠王</strong>：最高命中 <strong>87.0%</strong>、最高吞吐 <strong>4.60 req/s</strong>、最低 p95 <strong>14.12s（较 stock_hicache -27.1%，较 stock_l1 -29.5%）</strong>。", "网关控并发减槽位争抢，HiCache 兜住溢出，<code>age_cap</code> 消除长尾。", "槽位抖动下唯一兼得最高吞吐与最低尾延迟的方案。", ""],
  mixed_depth_1k_16k: ["<code>stock_l1_direct</code> 把浅层 1K 饿到 <strong>19.87s p50</strong>；<code>HybridVal+HiCache</code> 保住 <strong>74.4% 深度命中</strong>（1.15s）同时拿<strong>全场最低整体 p95（15.15s, -13.1%）</strong>与 13.60s 浅层 p50。", "引擎内贪心 <code>lpm</code> 总是先跑 16K 饿死 1K，年龄封顶强制给浅层兜底。", "实现深度满额复用且不饿死浅层交互。", ""],
  hicache_unique_g24: ["<code>stock_l1_direct</code> 产生 <strong>49.09s 灾难性 p95 饥饿</strong>；<code>HybridVal+HiCache</code> 达 <strong>74.4% 满额</strong>、最高吞吐 <strong>1.94 req/s</strong> 与最低 <strong>p95（29.08s, 较 stock_l1 -40.8%）</strong>。", "现代 SGLang 虽 0 OOM，但内部 <code>lpm</code> 仍反复优先热组把冷组压队尾。", "<strong>2024→2026 角色反转：</strong>网关准入从防 OOM 转向<strong>消除长尾饥饿</strong>。", ""],
  boundary_short_unique: ["短 <code>2K</code> 唯一前缀下，<strong><code>stock_hicache_direct</code> 全面胜出</strong>（48.6% 命中、1.50s p50、5.49s p95、5.22 req/s）；网关排队反使 p50 升至 2.57s、p95 升至 6.54s。", "短提示重载极快（~64 MiB）几乎无饥饿，前端限流只增加纯等待。", "<strong>诚实边界：</strong>生产网关应按长度路由——短文本直接透传 <code>stock_hicache</code>！", "red"],
};
const COND_4C = { reuse_off: { label: "Reuse Off", color: "#94a3b8" }, fcfs_proxy_l1: { label: "FCFS Proxy (L1)", color: "#d97706" }, prefix_age_l1: { label: "Prefix-Age (L1)", color: "#8b5cf6" }, hybrid_value_age_l1: { label: "HybridVal (L1)", color: "#15803d" }, stock_l1_direct: { label: "Stock L1 (直连)", color: "#3b82f6" }, stock_hicache_direct: { label: "Stock HiCache", color: "#0284c7" }, hybrid_value_age_hicache: { label: "HybridVal+HiCache", color: "#0f766e" } };
function renderStage4C(sc) {
  const rows = DATA.stage4c.comparison[sc] || [], m = S4C_META[sc]; setAnalysis("s4c-analysis", m[0], m[1], m[2], m[3]);
  document.getElementById("s4c-ttft-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_4C[d.condition].label, value: d.p50_mean, marker: d.p95_mean, markerColor: d.condition === "stock_l1_direct" && sc !== "boundary_short_unique" ? "#fca5a5" : "#cbd5e1", color: COND_4C[d.condition].color, bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"), anno: `p50 ${(d.p50_mean/1000).toFixed(2)}s · p95 ${(d.p95_mean/1000).toFixed(2)}s` })), { width: 615, labelW: 145, rightPad: 195, barH: 18, rowGap: 32 });
  document.getElementById("s4c-hit-chart").innerHTML = renderHBarSVG(rows.map(d => ({ label: COND_4C[d.condition].label, value: sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean, refLine: sc === "mixed_depth_1k_16k" ? 74.4 : d.theo_hit_pct, color: COND_4C[d.condition].color, bold: d.condition === "hybrid_value_age_hicache" || (sc === "boundary_short_unique" && d.condition === "stock_hicache_direct"), anno: `${(sc === "mixed_depth_1k_16k" ? d.deep_hit_mean : d.hit_mean).toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s` })), { maxVal: 100, labelW: 145, rightPad: 155, barH: 18, rowGap: 32 });
  const thead = document.querySelector("#s4c-table thead"), tbody = document.querySelector("#s4c-table tbody"), win = sc === "boundary_short_unique" ? "stock_hicache_direct" : "hybrid_value_age_hicache";
  if (sc === "mixed_depth_1k_16k") {
    thead.innerHTML = `<tr><th>策略</th><th class="num">总命中</th><th class="num">深度命中</th><th class="num">深度 p50</th><th class="num">浅层 p50</th><th class="num">整体 p50 / p95</th><th class="num">RPS</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num">${d.hit_mean.toFixed(1)}%</td><td class="num"><span class="badge ${d.deep_hit_mean>70?'green':'amber'}">${d.deep_hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.deep_p50_mean.toFixed(0)}ms</strong></td><td class="num">${d.shallow_p50_mean.toFixed(0)}ms</td><td class="num">${d.p50_mean.toFixed(0)} / <strong>${d.p95_mean.toFixed(0)}ms</strong></td><td class="num">${d.rps_mean.toFixed(2)}</td></tr>`).join("");
  } else {
    thead.innerHTML = `<tr><th>策略</th><th class="num">命中率 (理论 ${rows[0].theo_hit_pct}%)</th><th class="num">p50</th><th class="num">p95</th><th class="num">最大等待</th><th class="num">RPS</th><th class="num">错误</th></tr>`;
    tbody.innerHTML = rows.map(d => `<tr class="${d.condition===win?'highlight':''}"><td><strong>${esc(COND_4C[d.condition].label)}</strong></td><td class="num"><span class="badge ${d.hit_mean>=rows[0].theo_hit_pct*0.9?'green':(d.hit_mean<25?'red':'amber')}">${d.hit_mean.toFixed(1)}%</span></td><td class="num"><strong>${d.p50_mean.toFixed(0)}ms</strong></td><td class="num"><strong>${d.p95_mean.toFixed(0)}ms</strong></td><td class="num">${d.qmax_mean.toFixed(2)}s</td><td class="num"><strong>${d.rps_mean.toFixed(2)}</strong></td><td class="num"><span class="badge green">${d.errors}</span></td></tr>`).join("");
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
function renderRawTable() {
  const st = document.getElementById("raw-stage").value, q = document.getElementById("raw-search").value.trim().toLowerCase();
  const filtered = DATA.raw.filter(r => (st === "all" || String(r.stage) === st) && (!q || r.run_id.toLowerCase().includes(q) || r.group.toLowerCase().includes(q) || r.condition.toLowerCase().includes(q) || r.pool.toLowerCase().includes(q) || r.status.toLowerCase().includes(q)));
  document.getElementById("raw-count").textContent = `显示 ${filtered.length} / ${DATA.raw.length} 条真实记录`;
  document.querySelector("#raw-table tbody").innerHTML = filtered.map(r => `<tr><td><span class="badge ${String(r.stage).startsWith('4')?'teal':'blue'}">S${esc(r.stage)}</span></td><td><code>${esc(r.run_id)}</code></td><td>${esc(r.group)}</td><td><code>${esc(r.condition)}</code></td><td style="font-size:0.79rem;white-space:nowrap">${esc(r.pool)}</td><td style="font-size:0.79rem">${esc(r.metric_main)}</td><td class="num">${r.hit_pct!=null?r.hit_pct.toFixed(1)+'%':'n/a'}</td><td class="num">${r.errors>0?`<span class="badge red">${r.errors}</span>`:'0'}</td><td><span class="badge ${r.status.startsWith('warn')?'red':(r.status==='adapted'?'amber':(r.status==='probe'?'purple':'green'))}">${esc(r.status)}</span></td></tr>`).join("");
}
document.querySelectorAll("#s1-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s1-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage1(Number(b.dataset.par));}));
document.querySelectorAll("#s2-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s2-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage2(b.dataset.sweep);}));
document.querySelectorAll("#s3-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s3-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage3(b.dataset.sc);}));
document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s4b-ax1-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage4BAx1(b.dataset.tab);}));
document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s4b-ax2-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage4BAx2(b.dataset.tab);}));
document.querySelectorAll("#s4c-tabs .tab-btn").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("#s4c-tabs .tab-btn").forEach(x=>x.classList.remove("active"));b.classList.add("active");renderStage4C(b.dataset.sc);}));
document.getElementById("raw-stage").addEventListener("change", renderRawTable);
document.getElementById("raw-search").addEventListener("input", renderRawTable);
renderStage1(64); renderStage2("cache_pressure_workset"); renderStage3("a10g_g12_m026"); renderStage3Ablation();
renderStage4BAx1("slot_thrashing"); renderStage4BAx2("tool_delay"); renderStage4C("slot_thrash_g12"); renderStage4CAblation(); renderRawTable();
"""


def _write_report(template: str, js_body: str, payload: dict, out_path: Path) -> None:
    json_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    js = js_body.replace("__REPORT_DATA_JSON__", json_str)
    html = template.replace("__SHARED_CSS__", SHARED_CSS).replace("__JS_EN__", js).replace("__JS_CN__", js)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html):,} bytes, {len(payload['raw'])} real rows)")


def main() -> int:
    s1, s2, s3 = _load_jsonl(RAW / "stage1.jsonl"), _load_jsonl(RAW / "stage2.jsonl"), _load_jsonl(RAW / "stage3.jsonl")
    s4a, s4b, s4c = _load_jsonl(RAW / "stage4_probe.jsonl"), _load_jsonl(RAW / "stage4b_diagnosis.jsonl"), _load_jsonl(RAW / "stage4c_evaluation.jsonl")
    assert len(s1) == 48 and len(s2) == 100 and len(s3) == 63
    assert len(s4a) == 6 and len(s4b) == 102 and len(s4c) == 102

    base = {
        "stage1": aggregate_stage1(s1), "stage2": aggregate_stage2(s2), "stage3": aggregate_stage3(s3),
        "stage4a": aggregate_stage4a(s4a), "stage4c": aggregate_stage4c(s4c),
        "raw": compact_raw_rows(s1, s2, s3, s4a, s4b, s4c),
    }
    _write_report(HTML_TEMPLATE_EN, JS_EN, {**base, "stage4b": aggregate_stage4b(s4b, lang="en")}, OUT_HTML_EN)
    _write_report(HTML_TEMPLATE_CN, JS_CN, {**base, "stage4b": aggregate_stage4b(s4b, lang="cn")}, OUT_HTML_CN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
