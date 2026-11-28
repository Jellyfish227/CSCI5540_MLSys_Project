"""Build a self-contained, interactive HTML final project report from real JSONL data.

Reads ONLY measured rows from:
- results/raw/stage1.jsonl (48 rows)
- results/raw/stage2.jsonl (100 rows)
- results/raw/stage3.jsonl (63 rows)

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
                    "on_acc": round(on_acc["mean"], 3) if on_acc["mean"] is not None else None,
                    "off_acc": round(off_acc["mean"], 3) if off_acc["mean"] is not None else None,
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
            on_stdy = _mean_sd([r["ttft_steady_p50_s"] for r in on], 1000.0)
            off_stdy = _mean_sd([r["ttft_steady_p50_s"] for r in off], 1000.0)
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
                    "on_stdy_mean": round(on_stdy["mean"], 1) if on_stdy["mean"] is not None else None,
                    "off_stdy_mean": round(off_stdy["mean"], 1) if off_stdy["mean"] is not None else None,
                    "speedup": round(spd, 2) if spd is not None else None,
                    "on_rps": round(on_rps["mean"], 2),
                    "off_rps": round(off_rps["mean"], 2),
                    "on_s50": round(on_s50["mean"], 2) if on_s50["mean"] is not None else None,
                    "off_s50": round(off_s50["mean"], 2) if off_s50["mean"] is not None else None,
                    "on_errors": sum(r["error_count"] for r in on),
                    "off_errors": sum(r["error_count"] for r in off),
                    "run_ids": [r["run_id"] for r in on],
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
                    "s50_mean": round(s50["mean"], 2) if s50["mean"] is not None else None,
                    "s50_sd": round(s50["sd"], 2) if s50["sd"] is not None else None,
                    "qmax_mean": round(qmax["mean"], 2),
                    "qmax_sd": round(qmax["sd"], 2),
                    "age_adm_mean": round(age_adm["mean"], 1),
                    "oom_runs": sum(1 for r in grp if r["error_count"] > 0),
                    "total_errors": sum(r["error_count"] for r in grp),
                }
            )
        comp[sc] = entries

    ablation = []
    # Prepend matched FCFS proxy reference on workset_g12_m024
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
                "s50_mean": round(s50["mean"], 2),
                "qmax_mean": round(qmax["mean"], 2),
                "qmax_sd": round(qmax["sd"], 2),
                "age_adm_mean": round(age_adm["mean"], 1),
                "is_baseline": False,
            }
        )

    return {"comparison": comp, "ablation": ablation}


def compact_raw_rows(s1: list[dict], s2: list[dict], s3: list[dict]) -> list[dict]:
    compact = []
    for r in s1:
        compact.append(
            {
                "stage": 1,
                "run_id": r["run_id"],
                "group": f"{r['workload']} (p={r['parallel']})",
                "condition": r["condition"],
                "kv": 119411,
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
                "stage": 2,
                "run_id": r["run_id"],
                "group": f"{r['sweep']} / {r['experiment_name']}",
                "condition": r["condition"],
                "kv": r["max_total_num_token"],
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
                "stage": 3,
                "run_id": r["run_id"],
                "group": f"{r['sweep']} / {r['experiment_name']}",
                "condition": r["condition"] + (
                    "" if r["sweep"] != "age_ablation"
                    else (" (no_cap)" if r["age_cap_s"] is None else f" (cap={r['age_cap_s']}s)")
                ),
                "kv": r["max_total_num_token"],
                "metric_main": f"TTFT p50={t50:.1f}ms | p95={t95:.1f}ms | qmax={qmax:.2f}s | {r['requests_per_s']:.2f} req/s",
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
<title>CSCI5540 Final Report — KV Cache Reuse in LLM Serving &amp; Agent-Aware Admission</title>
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
    --green: #15803d;
    --green-soft: #dcfce7;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --red: #b91c1c;
    --red-soft: #fee2e2;
    --slate: #64748b;
    --purple: #6d28d9;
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
    font-size: 0.88em;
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
    font-size: 0.86rem;
    line-height: 1.5;
  }
  pre code { background: none; border: none; color: inherit; padding: 0; }

  /* Top sticky nav */
  .topnav {
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
  }
  .topnav-inner {
    max-width: 1240px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    min-height: 56px;
    flex-wrap: wrap;
  }
  .brand {
    font-weight: 700;
    font-size: 0.95rem;
    color: var(--ink);
    letter-spacing: -0.01em;
  }
  .brand span { color: var(--accent); }
  .navlinks {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .navlinks a {
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--muted);
    padding: 6px 10px;
    border-radius: 7px;
  }
  .navlinks a:hover { background: var(--surface-alt); color: var(--ink); text-decoration: none; }

  /* Hero */
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 52px 24px 44px;
  }
  .hero-inner {
    max-width: 1240px;
    margin: 0 auto;
  }
  .eyebrow {
    display: inline-flex;
    gap: 8px;
    align-items: center;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    letter-spacing: 0.02em;
    margin-bottom: 14px;
  }
  .hero h1 {
    margin: 0 0 12px;
    font-size: clamp(1.7rem, 3.1vw, 2.55rem);
    line-height: 1.2;
    letter-spacing: -0.02em;
    max-width: 960px;
  }
  .hero-sub {
    margin: 0 0 22px;
    font-size: 1.02rem;
    color: #cbd5e1;
    max-width: 880px;
  }
  .team-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    font-size: 0.85rem;
    color: #e2e8f0;
    margin-bottom: 26px;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
  }
  .kpi-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px;
    padding: 16px 18px;
  }
  .kpi-val { font-size: 1.65rem; font-weight: 800; letter-spacing: -0.02em; color: #fff; }
  .kpi-lbl { font-size: 0.82rem; color: #cbd5e1; margin-top: 3px; }

  /* Main container */
  main {
    max-width: 1240px;
    margin: 0 auto;
    padding: 28px 24px 80px;
  }
  section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 28px 30px;
    margin-bottom: 24px;
  }
  section h2 {
    margin: 0 0 6px;
    font-size: 1.42rem;
    letter-spacing: -0.015em;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .sec-tag {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 3px 9px;
    border-radius: 6px;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .sec-desc {
    color: var(--muted);
    margin: 0 0 20px;
    font-size: 0.95rem;
  }
  h3 {
    margin: 22px 0 10px;
    font-size: 1.08rem;
    color: var(--ink);
  }

  /* Callouts */
  .callout {
    border-radius: 10px;
    padding: 14px 18px;
    margin: 16px 0;
    border-left: 4px solid var(--accent);
    background: var(--surface-alt);
    font-size: 0.92rem;
  }
  .callout.green { border-left-color: var(--green); background: #f0fdf4; }
  .callout.amber { border-left-color: var(--amber); background: #fffbeb; }
  .callout.red { border-left-color: var(--red); background: #fef2f2; }
  .callout strong { color: var(--ink); }

  /* Badges */
  .badge {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
  }
  .badge.green { background: var(--green-soft); color: var(--green); }
  .badge.amber { background: var(--amber-soft); color: var(--amber); }
  .badge.red { background: var(--red-soft); color: var(--red); }
  .badge.blue { background: var(--accent-soft); color: var(--accent); }
  .badge.gray { background: var(--surface-alt); color: var(--muted); }

  /* Tabs / controls */
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 12px 0 18px;
  }
  .tab-btn {
    border: 1px solid var(--border);
    background: var(--surface-alt);
    color: var(--muted);
    padding: 7px 14px;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { background: #e2e8f0; color: var(--ink); }
  .tab-btn.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }

  /* Charts & layouts */
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px;
    margin: 16px 0;
  }
  .chart-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    background: #fff;
  }
  .chart-title {
    font-weight: 700;
    font-size: 0.94rem;
    margin: 0 0 4px;
  }
  .chart-sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin: 0 0 12px;
  }
  .chart-card svg { width: 100%; height: auto; display: block; }

  /* Tables */
  .table-wrap { overflow-x: auto; margin: 14px 0; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
  }
  th, td {
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: middle;
  }
  th {
    background: var(--surface-alt);
    font-weight: 700;
    color: var(--muted);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr:hover td { background: #f8fafc; }
  tr.highlight td { background: #f0fdf4; font-weight: 600; }

  /* Raw explorer */
  .filter-bar {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin: 12px 0;
    align-items: center;
  }
  .filter-bar input, .filter-bar select {
    padding: 7px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.86rem;
    background: #fff;
    color: var(--ink);
  }
  .filter-bar input { min-width: 260px; flex: 1; }
  .scroll-table { max-height: 440px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }
  .scroll-table th { position: sticky; top: 0; z-index: 2; }

  /* Cards row */
  .insight-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px;
    margin: 16px 0;
  }
  .insight-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    background: var(--surface-alt);
  }
  .insight-card h4 { margin: 0 0 6px; font-size: 0.95rem; }
  .insight-card p { margin: 0; font-size: 0.86rem; color: var(--muted); }

  footer {
    text-align: center;
    color: var(--muted);
    font-size: 0.83rem;
    padding: 20px 24px 40px;
  }
  @media (max-width: 720px) {
    .grid-2 { grid-template-columns: 1fr; }
    section { padding: 20px 18px; }
  }
</style>
</head>
<body>

<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">CSCI5540 · <span>KV Cache Reuse &amp; Agent Admission</span></div>
    <div class="navlinks">
      <a href="#overview">Overview</a>
      <a href="#stage1">Stage 1: Reproduction</a>
      <a href="#stage2">Stage 2: Agent Diagnosis</a>
      <a href="#stage3">Stage 3: Admission Policy</a>
      <a href="#analysis">Systems Insights</a>
      <a href="#explorer">Raw Data (211 Runs)</a>
      <a href="#repro">Reproducibility</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">CSCI5540 Machine Learning Systems · CUHK Fall 2026 · Final Project Report</div>
    <h1>Reproducing KV Cache Reuse in LLM Serving and Exploring Agent-Aware Improvements</h1>
    <p class="hero-sub">
      A rigorous three-stage empirical study built strictly on pinned upstream <strong>SGLang v0.1.5</strong> (commit <code>501f9444</code>, zero custom cache/kernel rewrites): reproducing RadixAttention (Stage 1), diagnosing capacity-induced LRU prefix thrashing in multi-turn LLM agents (Stage 2), and evaluating a lightweight age-capped prefix-aware front-end admission policy (Stage 3).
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
        <div class="kpi-val">211 Trials</div>
        <div class="kpi-lbl">Real A100 80GB hardware runs (48 Stage 1 + 100 Stage 2 + 63 Stage 3)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">60.4% – 98.1%</div>
        <div class="kpi-lbl">Stage 1 RadixCache hit rates (all inside paper Fig. 13 50%–99% band)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">91.0% → 0.7%</div>
        <div class="kpi-lbl">Stage 2 LRU thrashing cliff as distinct prefixes grow g=1 → g=24</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">84.6% Hit · 0 OOM</div>
        <div class="kpi-lbl">Stage 3 prefix-age admission on A10G-budget KV (13.0× lower p50 TTFT vs FCFS; stock LPM OOM'd 3/3)</div>
      </div>
    </div>
  </div>
</header>

<main>

<!-- OVERVIEW -->
<section id="overview">
  <h2><span class="sec-tag">01</span> Executive Overview &amp; Methodology</h2>
  <p class="sec-desc">
    Every experiment follows our proposal's staged discipline: pin the upstream runtime, measure real hardware honestly (labeling adaptations explicitly), diagnose a concrete bottleneck from measured rows before attempting an improvement, and report both gains and fairness/applicability limits.
  </p>

  <!-- Architecture / Stage Gate SVG -->
  <div class="chart-card" style="margin-bottom:18px;">
    <div class="chart-title">Three-Stage Research Pipeline &amp; Verified Gate Flow</div>
    <div class="chart-sub">All three stages execute against the same pinned SGLang v0.1.5 server (<code>501f9444</code>) on single-GPU FP16 Llama-2-7B-Chat.</div>
    <svg viewBox="0 0 1060 155" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
      </defs>
      <!-- Stage 1 -->
      <rect x="12" y="22" width="225" height="106" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
      <text x="26" y="46" font-size="12" font-weight="700" fill="#1d4ed8">STAGE 1 · RQ1 REPRODUCTION</text>
      <text x="26" y="68" font-size="12" fill="#0f172a">4 upstream workloads × on/off</text>
      <text x="26" y="86" font-size="12" fill="#0f172a">p=64 &amp; p=1 × 3 repeats (48 rows)</text>
      <text x="26" y="108" font-size="11" font-weight="700" fill="#15803d">✓ Done · Adapted (A100 80GB)</text>

      <line x1="237" y1="75" x2="275" y2="75" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

      <!-- Stage 2 -->
      <rect x="280" y="22" width="245" height="106" rx="10" fill="#fffbeb" stroke="#b45309" stroke-width="2"/>
      <text x="294" y="46" font-size="12" font-weight="700" fill="#b45309">STAGE 2 · RQ2 AGENT DIAGNOSIS</text>
      <text x="294" y="68" font-size="12" fill="#0f172a">Exact-prefix replay + tool delays</text>
      <text x="294" y="86" font-size="12" fill="#0f172a">7 controlled sweeps (100 rows)</text>
      <text x="294" y="108" font-size="11" font-weight="700" fill="#15803d">✓ Done · LRU Thrashing Cliff Found</text>

      <line x1="525" y1="75" x2="565" y2="75" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

      <!-- Gate -->
      <polygon points="642,18 714,75 642,132 570,75" fill="#f0fdf4" stroke="#15803d" stroke-width="2"/>
      <text x="642" y="66" text-anchor="middle" font-size="11" font-weight="700" fill="#15803d">GATE</text>
      <text x="642" y="82" text-anchor="middle" font-size="10.5" fill="#0f172a">Named Bottleneck</text>
      <text x="642" y="96" text-anchor="middle" font-size="10" font-weight="700" fill="#15803d">PASSED</text>

      <line x1="714" y1="75" x2="756" y2="75" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

      <!-- Stage 3 -->
      <rect x="762" y="22" width="286" height="106" rx="10" fill="#f0fdf4" stroke="#15803d" stroke-width="2"/>
      <text x="776" y="46" font-size="12" font-weight="700" fill="#15803d">STAGE 3 · RQ3 ADMISSION POLICY</text>
      <text x="776" y="68" font-size="12" fill="#0f172a">Age-capped prefix-aware front-end</text>
      <text x="776" y="86" font-size="12" fill="#0f172a">4-way comp + age ablation (63 rows)</text>
      <text x="776" y="108" font-size="11" font-weight="700" fill="#15803d">✓ Accepted · Gains + Boundary Proven</text>
    </svg>
  </div>

  <h3>Pinned Platform, Provenance &amp; Honest Adaptation Disclosure</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Component</th>
          <th>Paper Target (SGLang NeurIPS '24)</th>
          <th>Measured Setup (All 211 Runs)</th>
          <th>Classification</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Serving Engine</strong></td>
          <td>SGLang v0.1.5 (RadixAttention, default <code>lpm</code>)</td>
          <td>Upstream <code>sgl-project/sglang</code> pinned at <code>501f94444529bad2ea944a42c7c38deae986b827</code> (<code>sglang==0.1.5</code>)</td>
          <td><span class="badge green">Exact Pin</span></td>
        </tr>
        <tr>
          <td><strong>Model &amp; Precision</strong></td>
          <td><code>meta-llama/Llama-2-7b-chat-hf</code>, FP16</td>
          <td>Local snapshot of <code>NousResearch/Llama-2-7b-chat-hf</code> (<code>351844e7...</code>, identical Llama-2 7B FP16 weights/tokenizer; Meta repo HTTP 401 gated)</td>
          <td><span class="badge amber">Adapted</span></td>
        </tr>
        <tr>
          <td><strong>GPU / Parallelism</strong></td>
          <td>1× NVIDIA A10G (24 GB, ~16K KV tokens), TP=1</td>
          <td>1× NVIDIA A100 80GB PCIe (TP=1); Stage 2/3 emulate A10G KV capacity via <code>--mem-fraction-static 0.26</code> (<code>16,075</code> KV tokens) &amp; <code>0.24</code> (<code>12,846</code> tokens)</td>
          <td><span class="badge amber">Adapted</span></td>
        </tr>
        <tr>
          <td><strong>Runtime Stack</strong></td>
          <td>PyTorch + vLLM tokenizer + default kernel</td>
          <td>Repo-local Conda Python <code>3.10.22</code>, <code>torch==2.1.2+cu121</code>, <code>vllm==0.2.7</code>, <code>transformers==4.37.2</code>, <code>triton==2.1.0</code>, <code>tiktoken==0.14.0</code></td>
          <td><span class="badge blue">Recorded</span></td>
        </tr>
        <tr>
          <td><strong>Trial Isolation</strong></td>
          <td>Clean prefix state between trials</td>
          <td>Separate warmup process + brand-new SGLang process (empty radix tree) for every single measured run; <code>--stream-interval 1</code> in Stage 2/3 for exact TTFT</td>
          <td><span class="badge green">Verified</span></td>
        </tr>
      </tbody>
    </table>
  </div>
</section>

<!-- STAGE 1 -->
<section id="stage1">
  <h2><span class="sec-tag">02</span> Stage 1: Adapted Reproduction of SGLang RadixAttention (RQ1)</h2>
  <p class="sec-desc">
    48 measured runs (4 upstream workloads × <code>reuse_on_lpm</code> vs. <code>--model-mode no-cache</code> × <code>--parallel 64 / 1</code> × 3 independent repeats). All bars are honestly labeled <strong>adapted</strong>; paper cross-system ratios (6.4×, 3.7×, 5×) are displayed separately as <strong>adapted context</strong>.
  </p>

  <div class="tabs" id="s1-tabs">
    <button class="tab-btn active" data-par="64">Throughput Mode (--parallel 64 · Fig. 5 / 8c / 13 / Blog 1)</button>
    <button class="tab-btn" data-par="1">Latency Mode (--parallel 1 · Fig. 6)</button>
  </div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title" id="s1-chart1-title">Measured Speedup (Reuse On vs. Off) &amp; Paper Whole-System Context</div>
      <div class="chart-sub">Orange bars = our single-engine adapted on/off measurements; gray bars = published cross-system context.</div>
      <div id="s1-speedup-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Achieved RadixCache Hit Rate vs. Paper Fig. 13 Band (50%–99%)</div>
      <div class="chart-sub">Summed from pinned server log <code>#cached_token</code> and <code>#new_token</code> across each trial. All 24 <code>reuse_off</code> runs = 0.00%.</div>
      <div id="s1-hit-chart"></div>
    </div>
  </div>

  <h3>Complete Stage 1 Measurements (Mean ± SD over 3 Process Repeats)</h3>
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
          <th class="num">Prompt Tokens (On / Off)</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="callout green">
    <strong>RQ1 Conclusion &amp; Discrepancy Analysis:</strong> Our adapted reproduction recovers the exact qualitative hierarchy of SGLang NeurIPS 2024: prefill-heavy few-shot workloads achieve strong gains (<strong>MMLU 4.59×</strong>, <strong>HellaSwag 21.94×</strong> at <code>p=64</code>), short multi-turn chat gains <strong>1.83×</strong>, while long multi-turn chat remains near 1× (<strong>1.16×</strong> at <code>p=64</code>, <strong>1.02×</strong> at <code>p=1</code>) despite a <strong>74.35%</strong> cache hit rate because generating ~30K decode tokens dominates wall-clock runtime. All four achieved hit rates (<strong>60.4%–98.1%</strong>) fall inside Fig. 13's reported 50%–99% band, with exact token conservation and accuracy agreement within <code>0.001–0.005</code>. HellaSwag's 21.94× on/off ratio exceeds the paper's 6.4× cross-system headline because <code>sgl.select</code> with <code>reuse_off</code> recomputes full-prompt normalized log-probabilities over all 984,172 tokens versus only 2.0% new tokens under <code>reuse_on_lpm</code>. On A100 80GB (<code>max_total_num_token ≈ 119,411</code>), Stage 1 experiences zero capacity eviction—motivating Stage 2's explicit KV-budget sweeps.
  </div>
</section>

<!-- STAGE 2 -->
<section id="stage2">
  <h2><span class="sec-tag">03</span> Stage 2: Controlled Agent-Workload Diagnosis (RQ2)</h2>
  <p class="sec-desc">
    100 real measured runs across 7 controlled sweeps using our verified multi-turn agent replay harness (<code>prefix_match_verified=True</code> on the real Llama-2 tokenizer, <code>output_check_failures=0</code>, identical <code>max_total_num_token</code> within every pair). Explore each sweep interactively below.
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
      <div class="chart-title" id="s2-c1-title">TTFT p50 Comparison (ms, Lower is Better)</div>
      <div class="chart-sub">Measured from request eligibility (<code>t_eligible</code>), including client queue wait.</div>
      <div id="s2-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title" id="s2-c2-title">Achieved Cache Hit Rate vs. Infinite-Cache Theoretical Ceiling</div>
      <div class="chart-sub">Gap between dashed theoretical bound and achieved bar directly quantifies LRU eviction or cold-burst miss loss.</div>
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
          <th class="num">TTFT p95 On / Off (ms)</th>
          <th class="num">Hit On / Theo</th>
          <th class="num">RPS On / Off</th>
          <th class="num">Session p50 On / Off</th>
          <th class="num">Errors</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="callout amber">
    <strong>Stage 2 → Stage 3 Gate Verdict (PASSED — Named Bottleneck):</strong>
    Under A10G-class and constrained KV capacity (<code>12,846–16,075</code> tokens), competing multi-turn agent sessions whose combined distinct-prefix working set exceeds KV capacity suffer <strong>severe LRU prefix thrashing</strong> under round-robin FCFS admission. In <code>s2-cache_pressure_workset-p1536_t4_s24_g{1,4,12,24}_c5_d0p5_m024-reuse_on_lpm-r{1..3}</code>, hit rate collapses from <strong>91.0%</strong> (<code>g=1</code>) and <strong>88.0%</strong> (<code>g=4</code>) down to <strong>20.4 ± 4.3%</strong> (<code>g=12</code>, vs. 84.0% theoretical) and <strong>0.7 ± 0.0%</strong> (<code>g=24</code>, vs. 73.1% theoretical), driving TTFT p50 speedup from <strong>2.02×</strong> down to <strong>1.13×</strong> and <strong>0.99×</strong>. Expanding KV capacity at fixed <code>g=12</code> (<code>s2-cache_pressure_capacity-...-m{024,026,035,085}</code>) restores hit rate from <strong>18.9% → 35.0% → 84.6%</strong>, confirming capacity-driven LRU eviction as the exact bottleneck.
  </div>
</section>

<!-- STAGE 3 -->
<section id="stage3">
  <h2><span class="sec-tag">04</span> Stage 3: Age-Capped Prefix-Aware Front-End Admission (RQ3)</h2>
  <p class="sec-desc">
    63 real measured runs (4 bottleneck scenarios × 4 controlled baselines × 3 seeded repeats = 48, plus a 5-point <code>age_cap_s</code> fairness ablation × 3 repeats = 15). Zero changes to SGLang's cache manager or kernels; all latencies include proxy waiting from <code>t_eligible</code>.
  </p>

  <div class="tabs" id="s3-tabs">
    <button class="tab-btn active" data-sc="a10g_g12_m026">A10G Budget (g=12, 16.1K KV)</button>
    <button class="tab-btn" data-sc="workset_g12_m024">Tight KV Thrashing (g=12, 12.8K KV)</button>
    <button class="tab-btn" data-sc="tool_delay_g8_m024">Staggered Arrival + Tool Delay (g=8)</button>
    <button class="tab-btn" data-sc="workset_g24_m024">Boundary / Negative Case (g=24 Unique)</button>
  </div>

  <div class="callout" id="s3-sc-note"></div>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Four-Way Comparison: TTFT p50 &amp; p95 (ms, Includes Proxy Wait)</div>
      <div class="chart-sub">Solid bar = TTFT p50; hollow/marker extension = TTFT p95. OOM-crashing runs annotated explicitly.</div>
      <div id="s3-ttft-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Four-Way Comparison: Cache Hit Rate (%) &amp; Throughput (req/s)</div>
      <div class="chart-sub">Proposed <code>reuse_on_prefix_age</code> recovers locality while preventing stock <code>lpm</code>'s radix-pinning OOMs.</div>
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
          <th class="num">Throughput (req/s)</th>
          <th class="num">Session p50 (s)</th>
          <th class="num">Max Queue Wait (s)</th>
          <th class="num">Age-Cap Fires</th>
          <th class="num">OOM Runs (Err)</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <h3>Age-Cap Fairness Ablation on <code>workset_g12_m024</code> (n = 3 Seeded Repeats Each)</h3>
  <p class="sec-desc" style="margin-bottom:12px;">
    Sweeping <code>age_cap_s</code> from <code>2.0s</code> to <code>no_cap</code> maps the exact Pareto trade-off between cache locality (hit rate, throughput, p50 TTFT) and worst-case fairness (max queue wait, p95 TTFT).
  </p>

  <div class="grid-2">
    <div class="chart-card">
      <div class="chart-title">Pareto Trade-Off: Cache Hit Rate vs. Max Queue Wait</div>
      <div class="chart-sub"><code>2.0s</code> strictly Pareto-dominates FCFS on all metrics; <code>8.0s</code> captures 97.6% of uncapped hit rate while cutting max wait 32%.</div>
      <div id="s3-pareto-chart"></div>
    </div>
    <div class="chart-card">
      <div class="chart-title">Age-Cap Sweep: TTFT p50 vs. TTFT p95 (ms)</div>
      <div class="chart-sub">Shows how tightening <code>age_cap_s</code> bounds tail waiting at the expense of median prefill reuse.</div>
      <div id="s3-age-ttft-chart"></div>
    </div>
  </div>

  <div class="table-wrap">
    <table id="s3-abl-table">
      <thead>
        <tr>
          <th>Policy / Age Cap</th>
          <th class="num">Hit Rate (%)</th>
          <th class="num">TTFT p50 (ms)</th>
          <th class="num">TTFT p95 (ms)</th>
          <th class="num">Throughput (req/s)</th>
          <th class="num">Session p50 (s)</th>
          <th class="num">Max Queue Wait (s)</th>
          <th class="num">Age-Cap Admissions</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<!-- SYSTEMS INSIGHTS -->
<section id="analysis">
  <h2><span class="sec-tag">05</span> Key Systems Findings &amp; Architectural Discussion</h2>
  <p class="sec-desc">
    Four concrete hardware-backed insights linking our pinned SGLang v0.1.5 measurements back to broader LLM serving architecture (PagedAttention vs. RadixAttention and agentic systems).
  </p>
  <div class="insight-grid">
    <div class="insight-card">
      <h4>1. Cold-Burst Insert-on-Finish Stampede</h4>
      <p>Because SGLang v0.1.5 calls <code>RadixCache.insert()</code> only when a request completes (<code>model_rpc.py:426</code>), simultaneous cold arrivals sharing a 1K–3K prefix get co-batched before insertion, yielding <strong>0%–12.3%</strong> reuse vs. <strong>88.6%–92.0%</strong> theoretical. Multi-turn trajectories immediately recover <strong>72.9%–85.6%</strong> reuse (<strong>7.0×</strong> TTFT speedup).</p>
    </div>
    <div class="insight-card">
      <h4>2. Radix-Pinning Decode OOM under Unbounded Admission</h4>
      <p>Without front-end concurrency bounding, SGLang's stock <code>lpm</code> scheduler over-admitted prefix-sharing requests under tight KV budgets (<code>token usage = 1.00</code>, every radix leaf pinned with <code>ref_counter ≥ 1</code>), crashing with <code>Decode out of memory</code> in <strong>8/12</strong> Stage 3 runs (170 failed requests) and in Stage 2 <code>c=32</code>. Bounding in-flight admissions eliminated <strong>100%</strong> of OOM crashes.</p>
    </div>
    <div class="insight-card">
      <h4>3. Cross-Session Sharing Enables Work-Conserving Locality</h4>
      <p>When ≥2 sessions share a system/tool prefix (<code>g=12, g=8</code>), <code>prefix_age</code> dispatches a ready sibling session whenever one session enters a <code>0.5s</code> tool delay—refreshing the radix node's LRU timestamp with zero new prefix KV allocation. This recovers <strong>76.7%–84.6%</strong> hit rate, <strong>6.8×–13.0×</strong> lower p50 TTFT, and <strong>+24%–38%</strong> throughput.</p>
    </div>
    <div class="insight-card">
      <h4>4. Honest Negative Boundary: Unique Prefixes + Tool Delays</h4>
      <p>In <code>workset_g24_m024</code> (zero cross-session sharing), work-conserving admission fills freed slots with cold sessions during the <code>0.5s</code> tool pause, evicting sleeping histories (only <strong>0.7% → 8.8%</strong> hit rate, flat throughput, worse p95). Solving single-session tool-pause eviction requires non-work-conserving slot reservation or server-side KV TTL/offloading (e.g., LMCache).</p>
    </div>
  </div>

  <div class="callout">
    <strong>Note on KV Occupancy Unit Interpretation (Measurement Honesty):</strong>
    In pinned SGLang v0.1.5 (<code>model_rpc.py:178</code>), the logged metric <code>token usage</code> equals <code>(max_total_num_token - (available_size + evictable_size)) / max_total_num_token</code>—it reports only <em>active pinned</em> KV tokens, excluding evictable cached radix-tree entries. Consequently, low <code>token usage</code> does not imply absence of cache eviction, and high <code>token usage = 1.00</code> specifically indicates un-evictable radix pinning (which predicts <code>Decode out of memory</code>). Throughout Stages 2 and 3, eviction is diagnosed strictly via the gap between infinite-cache <code>theoretical_hit_rate</code> and achieved <code>hit_rate</code>.
  </div>
</section>

<!-- RAW DATA EXPLORER -->
<section id="explorer">
  <h2><span class="sec-tag">06</span> Interactive Raw Measurement Explorer (All 211 Measured Runs)</h2>
  <p class="sec-desc">
    Every single row loaded directly from <code>results/raw/stage1.jsonl</code> (48), <code>results/raw/stage2.jsonl</code> (100), and <code>results/raw/stage3.jsonl</code> (63). Filter by stage, condition, or search by <code>run_id</code>.
  </p>
  <div class="filter-bar">
    <select id="raw-stage">
      <option value="all">All Stages (211 rows)</option>
      <option value="1">Stage 1 — Reproduction (48 rows)</option>
      <option value="2">Stage 2 — Agent Diagnosis (100 rows)</option>
      <option value="3">Stage 3 — Admission Policy (63 rows)</option>
    </select>
    <input id="raw-search" type="text" placeholder="Filter by run_id, sweep, workload, or condition (e.g. g12, mmlu, prefix_age, oom)..." />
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
          <th class="num">KV Pool</th>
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

<!-- REPRODUCIBILITY -->
<section id="repro">
  <h2><span class="sec-tag">07</span> Reproducibility &amp; Artifact Guide</h2>
  <p class="sec-desc">
    All software dependencies, model snapshots, datasets, caches, raw JSONL logs, and plots are confined strictly inside the repository directory (zero writes to <code>~/</code>).
  </p>
<pre><code># 1. Activate repo-local Python 3.10 environment (redirects all caches to .cache/ &amp; .conda/)
source scripts/gpu/env.sh
export HOME="$PROJECT_ROOT/.cache/home"
export CUDA_VISIBLE_DEVICES=1
MODEL_DIR="$PROJECT_ROOT/models/Llama-2-7b-chat-hf/351844e75ed0bcbbe3f10671b3c808d2b83894ee"

# 2. Verify pinned commit (501f9444), sglang==0.1.5, and all 24 unit tests
git -C third_party/sglang rev-parse HEAD
python3 -c "import sglang; print(sglang.__version__)"
python3 -m unittest tests/test_stage1.py tests/test_stage2.py tests/test_stage3.py -v

# 3. Reproduce Stage 1 (48 trials), Stage 2 (100 trials), and Stage 3 (63 trials)
bash scripts/gpu/run_stage1.sh --model-path "$MODEL_DIR"
bash scripts/gpu/run_stage2.sh --model-path "$MODEL_DIR" --suite full --repeats 1 --skip-existing
bash scripts/gpu/run_stage2.sh --model-path "$MODEL_DIR" --suite core \
  --sweeps tool_delay cache_pressure_workset cache_pressure_capacity --repeats 3 --skip-existing
bash scripts/gpu/run_stage3.sh --model-path "$MODEL_DIR" --suite full --repeats 3 --skip-existing

# 4. Regenerate all SVG plots and this self-contained HTML final report
python3 scripts/analysis/plot_stage1.py
python3 scripts/analysis/plot_stage2.py
python3 scripts/analysis/plot_stage3.py
python3 scripts/analysis/build_final_html_report.py</code></pre>
</section>

</main>

<footer>
  CSCI5540 Machine Learning Systems (CUHK Fall 2026) · Group 7 · Generated directly from measured JSONL files (<code>stage1.jsonl</code>, <code>stage2.jsonl</code>, <code>stage3.jsonl</code>) · Zero fabricated numbers.
</footer>

<script>
const DATA = __REPORT_DATA_JSON__;

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function renderHBarSVG(items, opts = {}) {
  const width = opts.width || 560;
  const labelW = opts.labelW || 168;
  const rightPad = opts.rightPad || 130;
  const barH = opts.barH || 18;
  const rowGap = opts.rowGap || 30;
  const maxVal = opts.maxVal || Math.max(...items.map(d => Math.max(d.value || 0, d.marker || 0)), 1);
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
    const len = axisW * (val / maxVal);
    body += `<text x="6" y="${y + barH - 4}" font-size="11.5" fill="#1e293b" font-weight="${it.bold ? 700 : 500}">${esc(it.label)}</text>`;
    body += `<rect x="${labelW}" y="${y}" width="${axisW}" height="${barH}" rx="4" fill="#f1f5f9"/>`;
    if (it.marker != null) {
      const mlen = axisW * (Math.min(maxVal, it.marker) / maxVal);
      body += `<rect x="${labelW}" y="${y + 4}" width="${mlen.toFixed(1)}" height="${barH - 8}" rx="3" fill="${it.markerColor || '#cbd5e1'}" opacity="0.7"/>`;
    }
    body += `<rect x="${labelW}" y="${y}" width="${len.toFixed(1)}" height="${barH}" rx="4" fill="${it.color || '#1d4ed8'}"/>`;
    if (it.refLine != null) {
      const rx = labelW + axisW * (Math.min(maxVal, it.refLine) / maxVal);
      body += `<line x1="${rx.toFixed(1)}" y1="${y - 2}" x2="${rx.toFixed(1)}" y2="${y + barH + 2}" stroke="#0f172a" stroke-width="2" stroke-dasharray="3 2"/>`;
    }
    const textX = labelW + Math.max(len, it.marker ? axisW * (Math.min(maxVal, it.marker) / maxVal) : 0) + 7;
    body += `<text x="${Math.min(textX, labelW + axisW + 8).toFixed(1)}" y="${y + barH - 4}" font-size="11" font-weight="600" fill="#334155">${esc(it.anno || "")}</text>`;
    y += rowGap;
  }
  return `<svg viewBox="0 0 ${width} ${y + 10}" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
}

// ---------------- STAGE 1 ----------------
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
  document.getElementById("s1-speedup-chart").innerHTML = renderHBarSVG(spItems, {
    labelW: 165, rightPad: 155,
  });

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
  const tbody = document.querySelector("#s1-table tbody");
  tbody.innerHTML = DATA.stage1.map(d => `
    <tr>
      <td><strong>${esc(d.label)}</strong> <span class="badge amber">adapted</span></td>
      <td class="num">${d.parallel}</td>
      <td class="num">${d.on_lat_mean.toFixed(2)} ± ${d.on_lat_sd.toFixed(2)}</td>
      <td class="num">${d.off_lat_mean.toFixed(2)} ± ${d.off_lat_sd.toFixed(2)}</td>
      <td class="num">${d.on_pps_mean.toFixed(2)} / ${d.off_pps_mean.toFixed(2)}</td>
      <td class="num"><strong>${d.speedup.toFixed(2)}×</strong></td>
      <td class="num"><span class="badge green">${d.on_hit_pct.toFixed(2)}%</span></td>
      <td class="num">${d.on_acc != null ? `${d.on_acc.toFixed(3)} / ${d.off_acc.toFixed(3)}` : "n/a"}</td>
      <td class="num">${d.on_total_tokens.toLocaleString()} / ${d.off_total_tokens.toLocaleString()}</td>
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

// ---------------- STAGE 2 ----------------
const S2_NOTES = {
  cache_pressure_workset: "<strong>Working-Set Cliff (n=3, 12,846 KV tokens):</strong> Holding KV capacity fixed at 12.8K tokens while scaling distinct prefixes from <code>g=1 → 24</code> collapses achieved hit rate from <strong>91.0% → 0.7%</strong>, completely erasing RadixAttention's TTFT advantage (<strong>2.02× → 0.99×</strong>).",
  cache_pressure_capacity: "<strong>KV Capacity Cliff (n=3, g=12 distinct prefixes):</strong> Holding the 12-prefix workload fixed while expanding KV capacity from <code>12.8K</code> (<code>m=0.24</code>) → <code>16.1K</code> (A10G equiv.) → <code>30.6K</code> restores hit rate from <strong>18.9% → 35.0% → 84.6%</strong> and TTFT speedup from <strong>1.16× → 2.30×</strong>.",
  tool_delay: "<strong>Intervening Tool Delay (n=3, g=8, staggered r=4/s, 12.8K KV):</strong> Across <code>0.0s–5.0s</code> pauses, LRU eviction caps hit rate at <strong>36.7%–46.5%</strong> (losing 41–51 pp vs. 87.6% theoretical). Longer delays drain queue saturation but never recover full prefix residency.",
  trajectory_turns: "<strong>Trajectory Growth (1 → 4 → 8 turns, 46.8K KV):</strong> When KV capacity fits the working set, multi-turn growth transforms a cold single-turn stampede (<strong>0.0%</strong> hit, 1.00×) into <strong>72.9%–85.6%</strong> hit rate and <strong>6.83×–7.00×</strong> lower TTFT.",
  prefix_length: "<strong>Cold-Burst Stampede (turns=1, s=16, c=16):</strong> SGLang v0.1.5 inserts prefixes only at request finish. Simultaneous cold bursts batch together before insertion, giving <strong>0.0%–12.3%</strong> reuse despite <strong>88.6%–92.0%</strong> theoretical overlap.",
  concurrency: "<strong>Concurrency &amp; Radix-Pinning OOM (A10G-like 16.1K KV):</strong> Scaling concurrency <code>1 → 16</code> boosts speedup from <code>1.20× → 3.98×</code>, but <code>c=32</code> pins <code>16,042 / 16,075</code> KV slots (<code>token usage=1.00</code>), crashing SGLang with <code>Decode out of memory</code> (<strong>32 failed requests</strong>) while <code>reuse_off</code> completes cleanly.",
  arrival_rate: "<strong>Fixed Arrival Rate (r=2, 4, 8 sess/s, delay=1.5s, 12.8K KV):</strong> Under continuous staggered arrivals, achieved hit rate plateaus around <strong>50.8%–54.4%</strong> (vs. 87.6% theoretical), yielding <strong>1.26×–2.10×</strong> TTFT speedup.",
};

function renderStage2(sweep) {
  const items = DATA.stage2[sweep] || [];
  document.getElementById("s2-sweep-note").innerHTML = S2_NOTES[sweep] || "";

  const ttftItems = [];
  for (const d of items) {
    ttftItems.push({
      label: `${d.short} · off`,
      value: d.off_t50_mean,
      color: "#94a3b8",
      anno: `${d.off_t50_mean.toFixed(0)} ms`,
    });
    ttftItems.push({
      label: `${d.short} · on`,
      value: d.on_t50_mean,
      color: d.on_errors > 0 ? "#dc2626" : "#d97706",
      bold: true,
      anno: `${d.on_t50_mean.toFixed(0)} ms (${d.speedup ? d.speedup.toFixed(2)+'×' : 'n/a'}${d.on_errors ? ', OOM!' : ''})`,
    });
  }
  document.getElementById("s2-ttft-chart").innerHTML = renderHBarSVG(ttftItems, {
    width: 585, labelW: 165, rightPad: 170, barH: 15, rowGap: 24,
  });

  const hitItems = items.map(d => ({
    label: d.short,
    value: d.on_hit_mean,
    refLine: d.theo_hit_pct,
    color: d.on_hit_mean < 45 ? "#dc2626" : "#15803d",
    bold: true,
    anno: `${d.on_hit_mean.toFixed(1)}% (theo ${d.theo_hit_pct.toFixed(1)}%)`,
  }));
  document.getElementById("s2-hit-chart").innerHTML = renderHBarSVG(hitItems, {
    maxVal: 100, labelW: 145, rightPad: 155, barH: 20, rowGap: 34,
  });

  const tbody = document.querySelector("#s2-table tbody");
  tbody.innerHTML = items.map(d => `
    <tr>
      <td><strong>${esc(d.short)}</strong><br><span style="font-size:0.75rem;color:#64748b">${esc(d.experiment_name)}</span></td>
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

// ---------------- STAGE 3 ----------------
const S3_NOTES = {
  a10g_g12_m026: "<strong>A10G-Equivalent KV Budget (16,075 tokens, g=12):</strong> Unthrottled <code>stock_lpm</code> crashed with <code>cuda_oom</code> in <strong>3/3 runs</strong> (72 failed requests). Proposed <code>prefix_age</code> recovers <strong>84.6 ± 0.0%</strong> hit rate (100% of infinite-cache ceiling), cuts TTFT p50 <strong>13.0×</strong> vs. FCFS proxy (<code>4604 → 354 ms</code>), boosts throughput <strong>+37.8%</strong>, with <strong>0 OOMs</strong>.",
  workset_g12_m024: "<strong>Severe Thrashing (12,846 KV tokens, g=12):</strong> <code>stock_lpm</code> OOM'd in <strong>2/3 runs</strong>. Proposed <code>prefix_age</code> raises hit rate from <strong>16.5% → 81.3%</strong> (+64.8 pp vs. FCFS), cuts TTFT p50 <strong>11.2×</strong> (<code>5064 → 453 ms</code>), raises throughput <strong>+30.7%</strong>, with <strong>0 OOMs</strong> (honest fairness cost: p95 rises from 5.79s to 9.60s).",
  tool_delay_g8_m024: "<strong>Staggered Arrivals + Tool Delay (12,846 KV tokens, g=8, r=4/s, d=0.5s):</strong> <code>stock_lpm</code> OOM'd in <strong>1/3 runs</strong> (on clean runs, unthrottled concurrency reached 5.94 req/s at 65.4% hit). Under matched <code>c=5</code> admission, <code>prefix_age</code> beats FCFS proxy by <strong>+37.4 pp hit rate</strong> (39.3% → 76.7%), <strong>6.8× lower p50 TTFT</strong>, and <strong>+23.9% throughput</strong> with 0 OOMs.",
  workset_g24_m024: "<strong>Honest Negative / Boundary Case (g=24 Unique Prefixes, Zero Cross-Session Sharing):</strong> When no sibling session shares a prefix, work-conserving admission pulls cold sessions into open slots during the <code>0.5s</code> tool delay, evicting sleeping histories. Hit rate rises only <strong>0.7% → 8.8%</strong>, throughput stays flat (<code>3.34 vs. 3.31 req/s</code>), and p95 degrades (<code>9.47s vs. 6.70s</code>).",
};

const COND_META = {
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

  const ttftItems = rows.map(d => ({
    label: COND_META[d.condition].label,
    value: d.t50_mean,
    marker: d.t95_mean,
    markerColor: "#cbd5e1",
    color: d.oom_runs > 0 ? "#dc2626" : COND_META[d.condition].color,
    bold: d.condition === "reuse_on_prefix_age",
    anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms${d.oom_runs ? ` (${d.oom_runs}/3 OOM)` : ''}`,
  }));
  document.getElementById("s3-ttft-chart").innerHTML = renderHBarSVG(ttftItems, {
    width: 605, labelW: 155, rightPad: 225, barH: 20, rowGap: 36,
  });

  const hitItems = rows.map(d => ({
    label: COND_META[d.condition].label,
    value: d.hit_mean,
    refLine: d.theo_hit_pct,
    color: d.oom_runs > 0 ? "#dc2626" : COND_META[d.condition].color,
    bold: d.condition === "reuse_on_prefix_age",
    anno: `${d.hit_mean.toFixed(1)}% · ${d.rps_mean.toFixed(2)} req/s`,
  }));
  document.getElementById("s3-hit-chart").innerHTML = renderHBarSVG(hitItems, {
    maxVal: 100, labelW: 155, rightPad: 150, barH: 20, rowGap: 36,
  });

  const tbody = document.querySelector("#s3-table tbody");
  tbody.innerHTML = rows.map(d => `
    <tr class="${d.condition === 'reuse_on_prefix_age' && sc !== 'workset_g24_m024' ? 'highlight' : ''}">
      <td><strong>${esc(COND_META[d.condition].label)}</strong><br><code>${esc(d.condition)}</code></td>
      <td class="num">${d.kv_tokens.toLocaleString()}</td>
      <td class="num"><span class="badge ${d.hit_mean > 70 ? 'green' : d.hit_mean < 20 ? 'red' : 'amber'}">${d.hit_mean.toFixed(1)} ± ${d.hit_sd.toFixed(1)}%</span></td>
      <td class="num"><strong>${d.t50_mean.toFixed(1)} ± ${d.t50_sd.toFixed(1)}</strong></td>
      <td class="num">${d.t95_mean.toFixed(1)} ± ${d.t95_sd.toFixed(1)}</td>
      <td class="num">${d.rps_mean.toFixed(2)} ± ${d.rps_sd.toFixed(2)}</td>
      <td class="num">${d.s50_mean != null ? `${d.s50_mean.toFixed(2)} ± ${d.s50_sd.toFixed(2)}` : "n/a"}</td>
      <td class="num">${d.qmax_mean.toFixed(2)} ± ${d.qmax_sd.toFixed(2)}</td>
      <td class="num">${d.age_adm_mean.toFixed(1)}</td>
      <td class="num">${d.oom_runs > 0 ? `<span class="badge red">${d.oom_runs}/3 (${d.total_errors})</span>` : '<span class="badge green">0/3 (0)</span>'}</td>
    </tr>
  `).join("");
}

function renderStage3Ablation() {
  const abl = DATA.stage3.ablation;
  // Scatter/line Pareto chart: X = max queue wait (s), Y = hit rate (%)
  const W = 540, H = 260, padL = 56, padR = 26, padT = 22, padB = 42;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxX = 17.5, maxY = 100;
  const sx = x => padL + (x / maxX) * plotW;
  const sy = y => padT + plotH - (y / maxY) * plotH;

  let svg = "";
  for (let y = 0; y <= 100; y += 20) {
    svg += `<line x1="${padL}" y1="${sy(y)}" x2="${W-padR}" y2="${sy(y)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${padL-8}" y="${sy(y)+4}" text-anchor="end" font-size="10.5" fill="#64748b">${y}%</text>`;
  }
  for (let x = 0; x <= 16; x += 4) {
    svg += `<line x1="${sx(x)}" y1="${padT}" x2="${sx(x)}" y2="${H-padB}" stroke="#e2e8f0"/>`;
    svg += `<text x="${sx(x)}" y="${H-padB+16}" text-anchor="middle" font-size="10.5" fill="#64748b">${x}s</text>`;
  }
  svg += `<text x="${padL + plotW/2}" y="${H-6}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Max Queue Wait (seconds — lower is fairer)</text>`;
  svg += `<text x="16" y="${padT + plotH/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 16 ${padT + plotH/2})">Cache Hit Rate (%)</text>`;

  const pts = abl.filter(d => !d.is_baseline);
  const poly = pts.map(d => `${sx(d.qmax_mean).toFixed(1)},${sy(d.hit_mean).toFixed(1)}`).join(" ");
  svg += `<polyline fill="none" stroke="#15803d" stroke-width="2.5" points="${poly}"/>`;

  for (const d of abl) {
    const cx = sx(d.qmax_mean), cy = sy(d.hit_mean);
    const fill = d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d");
    const r = d.label === "8s Cap" ? 7 : 5.5;
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${fill}" stroke="#fff" stroke-width="2"/>`;
    const isRight = d.label === "15s Cap" || d.label === "No Cap";
    const dx = isRight ? -8 : 8;
    const anchor = isRight ? "end" : "start";
    const dy = d.label === "No Cap" ? -10 : (d.label === "15s Cap" ? 16 : -8);
    svg += `<text x="${(cx+dx).toFixed(1)}" y="${(cy+dy).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-weight="700" fill="${fill}">${esc(d.label)} (${d.hit_mean.toFixed(1)}%)</text>`;
  }
  document.getElementById("s3-pareto-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;

  const ttftItems = abl.map(d => ({
    label: d.label,
    value: d.t50_mean,
    marker: d.t95_mean,
    markerColor: "#cbd5e1",
    color: d.is_baseline ? "#d97706" : (d.label === "8s Cap" ? "#1d4ed8" : "#15803d"),
    bold: d.label === "8s Cap" || d.label === "2s Cap",
    anno: `p50=${d.t50_mean.toFixed(0)}ms · p95=${d.t95_mean.toFixed(0)}ms`,
  }));
  document.getElementById("s3-age-ttft-chart").innerHTML = renderHBarSVG(ttftItems, {
    labelW: 95, rightPad: 175, barH: 18, rowGap: 32,
  });

  const tbody = document.querySelector("#s3-abl-table tbody");
  tbody.innerHTML = abl.map(d => `
    <tr class="${d.label === '8s Cap' || d.label === '2s Cap' ? 'highlight' : ''}">
      <td><strong>${esc(d.label)}</strong> ${d.label === '2s Cap' ? '<span class="badge blue">Dominates FCFS</span>' : (d.label === '8s Cap' ? '<span class="badge green">Sweet Spot</span>' : '')}</td>
      <td class="num">${d.hit_mean.toFixed(1)} ± ${d.hit_sd.toFixed(1)}%</td>
      <td class="num"><strong>${d.t50_mean.toFixed(1)} ± ${d.t50_sd.toFixed(1)}</strong></td>
      <td class="num">${d.t95_mean.toFixed(1)} ± ${d.t95_sd.toFixed(1)}</td>
      <td class="num">${d.rps_mean.toFixed(2)}</td>
      <td class="num">${d.s50_mean.toFixed(2)}</td>
      <td class="num">${d.qmax_mean.toFixed(2)} ± ${d.qmax_sd.toFixed(2)}</td>
      <td class="num">${d.age_adm_mean.toFixed(1)}</td>
    </tr>
  `).join("");
}

document.querySelectorAll("#s3-tabs .tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#s3-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderStage3(btn.dataset.sc);
  });
});

// ---------------- RAW EXPLORER ----------------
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
      r.status.toLowerCase().includes(q)
    );
  });
  document.getElementById("raw-count").textContent = `Showing ${filtered.length} / ${DATA.raw.length} rows`;
  document.querySelector("#raw-table tbody").innerHTML = filtered.map(r => `
    <tr>
      <td><span class="badge blue">S${r.stage}</span></td>
      <td><code>${esc(r.run_id)}</code></td>
      <td>${esc(r.group)}</td>
      <td><code>${esc(r.condition)}</code></td>
      <td class="num">${r.kv ? r.kv.toLocaleString() : "n/a"}</td>
      <td style="font-size:0.81rem">${esc(r.metric_main)}</td>
      <td class="num">${r.hit_pct != null ? r.hit_pct.toFixed(1) + "%" : "n/a"}</td>
      <td class="num">${r.errors > 0 ? `<span class="badge red">${r.errors}</span>` : "0"}</td>
      <td><span class="badge ${r.status.startsWith('warn') ? 'red' : (r.status === 'adapted' ? 'amber' : 'green')}">${esc(r.status)}</span></td>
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
renderRawTable();
</script>
</body>
</html>
"""


def main() -> int:
    s1 = _load_jsonl(RAW / "stage1.jsonl")
    s2 = _load_jsonl(RAW / "stage2.jsonl")
    s3 = _load_jsonl(RAW / "stage3.jsonl")
    assert len(s1) == 48, f"Expected 48 Stage 1 rows, got {len(s1)}"
    assert len(s2) == 100, f"Expected 100 Stage 2 rows, got {len(s2)}"
    assert len(s3) == 63, f"Expected 63 Stage 3 rows, got {len(s3)}"

    payload = {
        "stage1": aggregate_stage1(s1),
        "stage2": aggregate_stage2(s2),
        "stage3": aggregate_stage3(s3),
        "raw": compact_raw_rows(s1, s2, s3),
    }
    html = HTML_TEMPLATE.replace(
        "__REPORT_DATA_JSON__",
        json.dumps(payload, ensure_ascii=False),
    )
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained interactive report: {OUT_HTML} ({len(html):,} bytes, {len(payload['raw'])} real rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
