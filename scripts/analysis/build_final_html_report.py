"""Build the offline results explorer or summarize a complete independent rerun."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
OUT_HTML = ROOT / "report/experimental_results.html"
TEMPLATE = Path(__file__).with_name("results_template.html")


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
            spd = off_t50["mean"] / on_t50["mean"] if (on_t50["mean"] and off_t50["mean"] and not any(r["error_count"] for r in on + off)) else None
            items.append({
                "experiment_name": exp, "short": _short_tag(sw, on[0]), "n": len(on),
                "kv_tokens": on[0]["max_total_num_token"],
                "theo_hit_pct": round(on[0]["theoretical_hit_rate"] * 100.0, 1),
                "on_hit_mean": round(on_hit["mean"], 1),
                "on_t50_mean": round(on_t50["mean"], 1), "off_t50_mean": round(off_t50["mean"], 1),
                "speedup": _r(spd, 2), "on_rps": round(on_rps["mean"], 2), "off_rps": round(off_rps["mean"], 2),
                "on_errors": sum(r["error_count"] for r in on),
                "off_errors": sum(r["error_count"] for r in off),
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
                "oom_runs": sum("cuda_oom" in r.get("server_warnings", []) for r in grp),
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


def aggregate_stage4b(rows: list[dict]) -> dict:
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

    md_order = [(f"deep8_16k_shallow{k:02}_1k", f"K={k}") for k in (0, 16, 48, 96)]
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

    split_labels = (("aligned", "Aligned (16K root + 8 branches)"),
                    ("mid_split", "Mid-split (16K shared prefix)"))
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
        compact.append({"stage": "1", "run_id": r["run_id"], "group": f"{r['workload']} (p={r['parallel']})", "condition": r["condition"], "pool": f"{r['max_total_num_token']:,} KV" if r.get("max_total_num_token") is not None else "unknown", "metric_main": f"lat={r['latency_s']:.2f}s | {r['programs_per_s']:.2f} prog/s", "hit_pct": round(r["hit_rate"]*100, 2) if r["hit_rate"] is not None else None, "errors": 0, "status": "adapted"})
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


def render_html(data: dict) -> str:
    """Embed the archive as data, escaping markup even inside a script element."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return TEMPLATE.read_text(encoding="utf-8").replace("__ARCHIVE__", payload.replace("<", "\\u003c"))


def main() -> int:
    import argparse
    if __package__:
        from .archive import load_archive
    else:
        from archive import load_archive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-rerun", action="store_true",
                        help="Write statistics for a separate complete GPU rerun under results/plots/")
    args = parser.parse_args()
    if not args.aggregate_rerun:
        data = load_archive()
        OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
        OUT_HTML.write_text(render_html(data), encoding="utf-8")
        print(f"Wrote {OUT_HTML} with {len(data['raw'])} trial summaries.")
        return 0

    s1, s2, s3 = _load_jsonl(RAW / "stage1.jsonl"), _load_jsonl(RAW / "stage2.jsonl"), _load_jsonl(RAW / "stage3.jsonl")
    s4a, s4b, s4c = _load_jsonl(RAW / "stage4_probe.jsonl"), _load_jsonl(RAW / "stage4b_diagnosis.jsonl"), _load_jsonl(RAW / "stage4c_evaluation.jsonl")
    if list(map(len, (s1, s2, s3, s4a, s4b, s4c))) != [48, 100, 63, 6, 102, 102]:
        raise ValueError("The full six-stage matrix is required to aggregate a rerun.")

    compact = compact_raw_rows(s1, s2, s3, s4a, s4b, s4c)
    if {row["run_id"] for row in compact} != {row["run_id"] for row in load_archive()["raw"]}:
        raise ValueError("Rerun IDs differ from the six-stage matrix. Check for missing or duplicate runs.")

    base = {
        "stage1": aggregate_stage1(s1), "stage2": aggregate_stage2(s2), "stage3": aggregate_stage3(s3),
        "stage4a": aggregate_stage4a(s4a), "stage4c": aggregate_stage4c(s4c),
        "raw": compact,
    }
    base["stage4b"] = aggregate_stage4b(s4b)
    out = ROOT / "results/plots/rerun.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
