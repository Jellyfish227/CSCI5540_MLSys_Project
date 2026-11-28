"""Plot Stage 3 four-way admission comparison and age-cap fairness ablation.

Reads only real measured rows from results/raw/stage3.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_JSONL = ROOT / "results" / "raw" / "stage3.jsonl"
DEFAULT_OUT = ROOT / "results" / "plots"

COND_ORDER = (
    "reuse_off",
    "reuse_on_stock_lpm",
    "reuse_on_fcfs_proxy",
    "reuse_on_prefix_age",
)
COND_COLORS = {
    "reuse_off": "#8aa0b4",
    "reuse_on_stock_lpm": "#4f7cac",
    "reuse_on_fcfs_proxy": "#d08c2e",
    "reuse_on_prefix_age": "#2f6f4e",
}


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
    axis_w = width - label_w - 230
    peak = max([item["value"] for item in items if item["value"] is not None] + [1e-6])
    parts = [
        f'<text x="20" y="{y}" font-size="15" font-weight="bold" font-family="sans-serif">{_escape(title)}</text>'
    ]
    y += 14
    for item in items:
        y += 24
        val = item["value"] or 0.0
        length = axis_w * (val / peak) if peak > 0 else 0.0
        color = item.get("color", "#3d6f99")
        parts.append(
            f'<text x="20" y="{y + 12}" font-size="12" font-family="sans-serif">{_escape(item["label"])}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{length:.1f}" height="14" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{label_w + length + 8:.1f}" y="{y + 12}" font-size="12" font-family="sans-serif">{_escape(item["annotation"])}</text>'
        )
    return "\n".join(parts), y + 22


def _mean(vals):
    clean = [float(v) for v in vals if v is not None]
    return statistics.mean(clean) if clean else None


def plot_stage3(jsonl_path: Path, out_dir: Path) -> list[Path]:
    if not jsonl_path.is_file():
        print(f"no {jsonl_path}; nothing plotted")
        return []
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    comp_rows = [r for r in rows if r.get("stage") == 3 and r.get("sweep") == "comparison"]
    abl_rows = [r for r in rows if r.get("stage") == 3 and r.get("sweep") == "age_ablation"]
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if comp_rows:
        scenarios = []
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in comp_rows:
            sc = r["experiment_name"]
            if sc not in scenarios:
                scenarios.append(sc)
            grouped[(sc, r["condition"])].append(r)

        ttft_items, hit_items = [], []
        print("\n=== Stage 3 Four-Way Comparison ===")
        for sc in scenarios:
            for cond in COND_ORDER:
                grp = grouped.get((sc, cond), [])
                if not grp:
                    continue
                t50 = _mean([r.get("ttft_p50_s") for r in grp])
                t95 = _mean([r.get("ttft_p95_s") for r in grp])
                hit = _mean([r.get("hit_rate") for r in grp])
                rps = _mean([r.get("requests_per_s") for r in grp])
                qmax = _mean([r.get("queue_wait_max_s") for r in grp])
                errs = sum(int(r.get("error_count") or 0) for r in grp)
                print(
                    f"  {sc:20s} {cond:20s} n={len(grp)} "
                    f"ttft50={(t50 or 0)*1000:6.1f}ms ttft95={(t95 or 0)*1000:6.1f}ms "
                    f"hit={(hit or 0)*100:5.1f}% rps={(rps or 0):5.2f} qmax={(qmax or 0):5.2f}s err={errs}"
                )
                ttft_items.append(
                    {
                        "label": f"{sc} / {cond}",
                        "value": (t50 or 0.0) * 1000.0,
                        "annotation": f"{(t50 or 0)*1000:.1f} ms  (p95={(t95 or 0)*1000:.1f} ms, err={errs})",
                        "color": COND_COLORS.get(cond, "#3d6f99"),
                    }
                )
                hit_items.append(
                    {
                        "label": f"{sc} / {cond}",
                        "value": (hit or 0.0) * 100.0,
                        "annotation": f"{(hit or 0)*100:.1f}%  rps={(rps or 0):.2f}  qmax={(qmax or 0):.2f}s",
                        "color": COND_COLORS.get(cond, "#3d6f99"),
                    }
                )

        b1, y = _bars("Stage 3 — TTFT p50 (ms, lower is better; includes proxy wait)", ttft_items, 34, 1080)
        b2, bottom = _bars("Stage 3 — Achieved RadixCache Hit Rate (%)", hit_items, y + 18, 1080)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{bottom + 36}">'
            f'<rect width="100%" height="100%" fill="white"/>{b1}{b2}</svg>'
        )
        comp_path = out_dir / "stage3_comparison.svg"
        comp_path.write_text(svg, encoding="utf-8")
        written.append(comp_path)
        print(f"wrote {comp_path}")

    if abl_rows:
        caps = []
        grouped_abl: dict[str, list[dict]] = defaultdict(list)
        for r in abl_rows:
            cap_label = "no_cap" if r.get("age_cap_s") is None else f"{float(r['age_cap_s']):.1f}s"
            if cap_label not in caps:
                caps.append(cap_label)
            grouped_abl[cap_label].append(r)

        hit_items, wait_items = [], []
        print("\n=== Stage 3 Age-Cap Fairness Ablation ===")
        for cap_label in caps:
            grp = grouped_abl[cap_label]
            t50 = _mean([r.get("ttft_p50_s") for r in grp])
            t95 = _mean([r.get("ttft_p95_s") for r in grp])
            hit = _mean([r.get("hit_rate") for r in grp])
            qmax = _mean([r.get("queue_wait_max_s") for r in grp])
            age_adm = _mean([r.get("age_cap_admissions") for r in grp])
            print(
                f"  age_cap={cap_label:8s} n={len(grp)} "
                f"hit={(hit or 0)*100:5.1f}% ttft50={(t50 or 0)*1000:6.1f}ms "
                f"ttft95={(t95 or 0)*1000:6.1f}ms qmax={(qmax or 0):5.2f}s age_adm={age_adm or 0:.1f}"
            )
            hit_items.append(
                {
                    "label": f"age_cap={cap_label}",
                    "value": (hit or 0.0) * 100.0,
                    "annotation": f"hit={(hit or 0)*100:.1f}%  ttft50={(t50 or 0)*1000:.1f} ms  age_adm={age_adm or 0:.1f}",
                    "color": "#2f6f4e",
                }
            )
            wait_items.append(
                {
                    "label": f"age_cap={cap_label}",
                    "value": qmax or 0.0,
                    "annotation": f"max_wait={(qmax or 0):.2f} s  ttft95={(t95 or 0)*1000:.1f} ms",
                    "color": "#b86e00",
                }
            )

        b1, y = _bars("Stage 3 Age-Cap Ablation — Achieved Hit Rate (%)", hit_items, 34, 1080)
        b2, bottom = _bars("Stage 3 Age-Cap Ablation — Max Queue Wait (s, fairness cost)", wait_items, y + 18, 1080)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{bottom + 36}">'
            f'<rect width="100%" height="100%" fill="white"/>{b1}{b2}</svg>'
        )
        abl_path = out_dir / "stage3_age_ablation.svg"
        abl_path.write_text(svg, encoding="utf-8")
        written.append(abl_path)
        print(f"wrote {abl_path}")

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Stage 3 results.")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    jsonl = args.jsonl if args.jsonl.is_absolute() else ROOT / args.jsonl
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    plot_stage3(jsonl, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
