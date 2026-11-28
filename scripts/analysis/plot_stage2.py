"""Plot Stage 2 controlled agent-workload sweeps from results/raw/stage2.jsonl.

Reads only real measured rows. Produces one SVG summary figure per sweep
comparing `reuse_off` versus `reuse_on_lpm` on TTFT (p50/p95), cache hit rate
(against theoretical maximum), and throughput, and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_JSONL = ROOT / "results" / "raw" / "stage2.jsonl"
DEFAULT_OUT = ROOT / "results" / "plots"


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def usable(row: dict) -> bool:
    if row.get("stage") not in (2, "2"):
        return False
    if row.get("completed_requests") in (None, 0):
        return False
    return row.get("ttft_p50_s") is not None


def _mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _bars(title: str, items: list[dict], y: int, width: int) -> tuple[str, int]:
    label_w = 340
    axis_w = width - label_w - 190
    peak = max([item["value"] for item in items if item["value"] is not None] + [1e-6])
    parts = [
        f'<text x="20" y="{y}" font-size="15" font-weight="bold" font-family="sans-serif">{_escape(title)}</text>'
    ]
    y += 14
    for item in items:
        y += 26
        val = item["value"] or 0.0
        length = axis_w * (val / peak) if peak > 0 else 0.0
        color = item.get("color", "#3d6f99")
        parts.append(
            f'<text x="20" y="{y + 12}" font-size="12" font-family="sans-serif">'
            f'{_escape(item["label"])}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{length:.1f}" height="15" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{label_w + length + 8:.1f}" y="{y + 12}" font-size="12" '
            f'font-family="sans-serif">{_escape(item["annotation"])}</text>'
        )
    return "\n".join(parts), y + 24


def group_by_sweep(rows: list[dict]) -> dict[str, list[dict]]:
    by_key: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    order: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if not usable(row):
            continue
        sweep = str(row.get("sweep") or "unknown")
        exp = str(row.get("experiment_name") or "unknown")
        cond = str(row.get("condition") or "")
        if exp not in order[sweep]:
            order[sweep].append(exp)
        by_key[(sweep, exp)][cond].append(row)

    grouped: dict[str, list[dict]] = {}
    for sweep, exp_names in order.items():
        entries = []
        for exp in exp_names:
            conds = by_key[(sweep, exp)]
            on_rows = conds.get("reuse_on_lpm") or []
            off_rows = conds.get("reuse_off") or []
            if not on_rows or not off_rows:
                continue
            on_ttft50 = _mean([r.get("ttft_p50_s") for r in on_rows])
            off_ttft50 = _mean([r.get("ttft_p50_s") for r in off_rows])
            on_ttft95 = _mean([r.get("ttft_p95_s") for r in on_rows])
            off_ttft95 = _mean([r.get("ttft_p95_s") for r in off_rows])
            on_hit = _mean([r.get("hit_rate") for r in on_rows])
            off_hit = _mean([r.get("hit_rate") for r in off_rows])
            theo_hit = _mean([r.get("theoretical_hit_rate") for r in on_rows])
            on_rps = _mean([r.get("requests_per_s") for r in on_rows])
            off_rps = _mean([r.get("requests_per_s") for r in off_rows])
            on_sess50 = _mean([r.get("session_completion_p50_s") for r in on_rows])
            off_sess50 = _mean([r.get("session_completion_p50_s") for r in off_rows])
            kv_tokens = _mean([r.get("max_total_num_token") for r in on_rows])
            entries.append(
                {
                    "sweep": sweep,
                    "experiment_name": exp,
                    "n": min(len(on_rows), len(off_rows)),
                    "on_ttft50": on_ttft50,
                    "off_ttft50": off_ttft50,
                    "on_ttft95": on_ttft95,
                    "off_ttft95": off_ttft95,
                    "ttft50_speedup": (
                        off_ttft50 / on_ttft50
                        if (on_ttft50 and off_ttft50 and on_ttft50 > 0)
                        else None
                    ),
                    "on_hit": on_hit,
                    "off_hit": off_hit,
                    "theo_hit": theo_hit,
                    "on_rps": on_rps,
                    "off_rps": off_rps,
                    "on_sess50": on_sess50,
                    "off_sess50": off_sess50,
                    "kv_tokens": kv_tokens,
                    "run_ids": [r["run_id"] for r in on_rows + off_rows],
                }
            )
        if entries:
            grouped[sweep] = entries
    return grouped


def render_sweep_svg(sweep: str, entries: list[dict]) -> str:
    ttft_items = []
    hit_items = []
    for entry in entries:
        exp = entry["experiment_name"]
        ttft_items.append(
            {
                "label": f"{exp} off (p50)",
                "value": entry["off_ttft50"] or 0.0,
                "annotation": f"{(entry['off_ttft50'] or 0.0) * 1000:.1f} ms  (p95={(entry['off_ttft95'] or 0.0) * 1000:.1f} ms)",
                "color": "#8aa0b4",
            }
        )
        sp = entry["ttft50_speedup"]
        sp_txt = f"  {sp:.2f}x" if sp else ""
        ttft_items.append(
            {
                "label": f"{exp} on  (p50)",
                "value": entry["on_ttft50"] or 0.0,
                "annotation": f"{(entry['on_ttft50'] or 0.0) * 1000:.1f} ms  (p95={(entry['on_ttft95'] or 0.0) * 1000:.1f} ms){sp_txt}",
                "color": "#b86e00",
            }
        )
        if entry["on_hit"] is not None:
            theo_txt = (
                f"  (theo {entry['theo_hit'] * 100:.1f}%)"
                if entry["theo_hit"] is not None
                else ""
            )
            hit_items.append(
                {
                    "label": f"{exp} on hit_rate",
                    "value": entry["on_hit"],
                    "annotation": f"{entry['on_hit'] * 100:.1f}%{theo_txt}  n={entry['n']}",
                    "color": "#2f6f4e",
                }
            )

    body1, y = _bars(
        f"Stage 2 [{sweep}] — TTFT p50 (lower is better; from eligibility)",
        ttft_items,
        34,
        1040,
    )
    if hit_items:
        body2, bottom = _bars(
            f"Stage 2 [{sweep}] — Achieved RadixCache Hit Rate (reuse_on_lpm)",
            hit_items,
            y + 20,
            1040,
        )
    else:
        body2, bottom = "", y
    height = max(bottom + 36, 140)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f"{body1}{body2}</svg>"
    )


def plot_stage2(jsonl_path: Path, out_dir: Path) -> list[Path]:
    if not jsonl_path.is_file():
        print(f"no {jsonl_path}; nothing plotted")
        return []
    rows = load_rows(jsonl_path)
    grouped = group_by_sweep(rows)
    if not grouped:
        print("no paired Stage 2 rows found; nothing plotted")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sweep, entries in grouped.items():
        svg_path = out_dir / f"stage2_{sweep}.svg"
        svg_path.write_text(render_sweep_svg(sweep, entries), encoding="utf-8")
        written.append(svg_path)
        print(f"\n=== Sweep: {sweep} ===")
        for e in entries:
            hit_str = f"{e['on_hit'] * 100:.1f}%" if e["on_hit"] is not None else "n/a"
            theo_str = f"{e['theo_hit'] * 100:.1f}%" if e["theo_hit"] is not None else "n/a"
            sp_str = f"{e['ttft50_speedup']:.2f}x" if e["ttft50_speedup"] is not None else "n/a"
            print(
                f"  {e['experiment_name']:36s} n={e['n']} "
                f"ttft50_off={(e['off_ttft50'] or 0)*1000:6.1f}ms "
                f"ttft50_on={(e['on_ttft50'] or 0)*1000:6.1f}ms ({sp_str}) "
                f"hit={hit_str} (theo={theo_str})"
            )
        print(f"wrote {svg_path}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Stage 2 agent-workload rows.")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    jsonl = args.jsonl if args.jsonl.is_absolute() else ROOT / args.jsonl
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    plot_stage2(jsonl, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
