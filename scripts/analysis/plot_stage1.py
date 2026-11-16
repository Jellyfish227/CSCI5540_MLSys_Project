"""Plot Stage 1 prefix-reuse on versus off from results/raw/stage1.jsonl.

Published 6.4×, 3.7×, and 5× values are whole-system context. They are drawn
in a separate panel and labeled adapted context. They are not read from the
JSONL and they are not measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage1.common import MODEL_PATH, is_a10g_24gb
DEFAULT_JSONL = ROOT / "results" / "raw" / "stage1.jsonl"
DEFAULT_OUT = ROOT / "results" / "plots"

# Whole-system ratios from the paper and the blog. They compare SGLang with
# other serving stacks. They are context for the figure, not on/off rows.
PAPER_CONTEXT = (
    ("Fig. 5 throughput", 6.4, "up to 6.4×"),
    ("Fig. 6 latency", 3.7, "up to 3.7×"),
    ("Blog Fig. 1 throughput", 5.0, "up to 5×"),
)

WORKLOAD_ORDER = ("mmlu", "hellaswag", "mt_short", "mt_long")
WORKLOAD_LABEL = {
    "mmlu": "MMLU",
    "hellaswag": "HellaSwag",
    "mt_short": "Multi-turn short",
    "mt_long": "Multi-turn long",
}


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def usable(row: dict) -> bool:
    if row.get("stage") not in (1, "1"):
        return False
    if row.get("latency_s") is None or row.get("num_requests") is None:
        return False
    try:
        latency = float(row["latency_s"])
        requests = float(row["num_requests"])
    except (TypeError, ValueError):
        return False
    return latency > 0 and requests >= 0


def programs_per_s(row: dict) -> float:
    return float(row["num_requests"]) / float(row["latency_s"])


def bar_status(rows: list[dict]) -> str:
    for row in rows:
        model_differs = row.get("model_path") != MODEL_PATH
        gpu_differs = not is_a10g_24gb(row.get("gpu_name"), row.get("gpu_memory_gb"))
        if model_differs or gpu_differs or row.get("faithful") is not True:
            return "adapted"
    return "faithful"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _pair_key(row: dict):
    return (
        row.get("workload"),
        row.get("parallel"),
        row.get("trace_id"),
        row.get("model_path"),
        row.get("output_length_cap"),
        row.get("output_length_mode"),
    )


def collect_pairs(rows: list[dict]) -> list[dict]:
    grouped: dict = {}
    for row in rows:
        if not usable(row):
            continue
        slot = grouped.setdefault(_pair_key(row), {})
        slot.setdefault(row.get("condition"), []).append(row)
    pairs = []
    for key, conditions in grouped.items():
        on_rows = conditions.get("reuse_on_lpm") or []
        off_rows = conditions.get("reuse_off") or []
        if not on_rows or not off_rows:
            workload, parallel, trace_id, model, cap, mode = key
            print(
                "skipped unpaired rows: "
                f"workload={workload} parallel={parallel} trace_id={trace_id} "
                f"model={model} output_length_cap={cap} output_length_mode={mode}"
            )
            continue
        both = on_rows + off_rows
        on_programs = _mean([programs_per_s(row) for row in on_rows])
        off_programs = _mean([programs_per_s(row) for row in off_rows])
        on_latency = _mean([float(row["latency_s"]) for row in on_rows])
        off_latency = _mean([float(row["latency_s"]) for row in off_rows])
        throughput_speedup = on_programs / off_programs if off_programs else None
        latency_speedup = off_latency / on_latency if on_latency else None
        pairs.append(
            {
                "workload": key[0],
                "parallel": key[1],
                "on_programs": on_programs,
                "off_programs": off_programs,
                "throughput_speedup": throughput_speedup,
                "latency_speedup": latency_speedup,
                "status": bar_status(both),
                "n": min(len(on_rows), len(off_rows)),
            }
        )
    pairs.sort(
        key=lambda item: (
            WORKLOAD_ORDER.index(item["workload"])
            if item["workload"] in WORKLOAD_ORDER
            else 99,
            -(item["parallel"] or 0),
        )
    )
    return pairs


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _bars(title: str, items: list[dict], y: int, width: int) -> tuple[str, int]:
    label_w = 250
    axis_w = width - label_w - 160
    peak = max([item["value"] for item in items] + [1.0])
    parts = [
        f'<text x="20" y="{y}" font-size="16" font-family="sans-serif">{_escape(title)}</text>'
    ]
    y += 16
    for item in items:
        y += 28
        length = 0 if peak <= 0 else axis_w * (item["value"] / peak)
        color = item.get("color", "#3d6f99")
        parts.append(
            f'<text x="20" y="{y + 12}" font-size="12" font-family="sans-serif">'
            f'{_escape(item["label"])}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{length:.1f}" height="16" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{label_w + length + 8:.1f}" y="{y + 12}" font-size="12" '
            f'font-family="sans-serif">{_escape(item["annotation"])}</text>'
        )
    return "\n".join(parts), y + 24


def render_on_off(pairs: list[dict]) -> str:
    items = []
    for pair in pairs:
        name = WORKLOAD_LABEL.get(pair["workload"], pair["workload"])
        tag = f"{name} p{pair['parallel']}"
        items.append(
            {
                "label": f"{tag} off",
                "value": pair["off_programs"],
                "annotation": f"{pair['off_programs']:.2f}  {pair['status']}",
                "color": "#8aa0b4",
            }
        )
        items.append(
            {
                "label": f"{tag} on",
                "value": pair["on_programs"],
                "annotation": f"{pair['on_programs']:.2f}  {pair['status']}",
                "color": "#2f6f4e" if pair["status"] == "faithful" else "#b86e00",
            }
        )
    body, bottom = _bars("Programs per second, reuse off and reuse on", items, 36, 980)
    height = max(bottom + 30, 120)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}">'
        f'<rect width="100%" height="100%" fill="white"/>{body}</svg>'
    )


def render_speedup(pairs: list[dict]) -> str:
    measured = []
    for pair in pairs:
        name = WORKLOAD_LABEL.get(pair["workload"], pair["workload"])
        if pair["parallel"] == 64 and pair["throughput_speedup"] is not None:
            value = pair["throughput_speedup"]
            kind = "throughput"
        elif pair["parallel"] == 1 and pair["latency_speedup"] is not None:
            value = pair["latency_speedup"]
            kind = "latency"
        else:
            continue
        measured.append(
            {
                "label": f"{name} p{pair['parallel']} {kind}",
                "value": value,
                "annotation": f"{value:.2f}×  n={pair['n']}  {pair['status']}",
                "color": "#2f6f4e" if pair["status"] == "faithful" else "#b86e00",
            }
        )
    paper = [
        {
            "label": label,
            "value": value,
            "annotation": f"{value:.2f}×  adapted context  {note}",
            "color": "#6e6e6e",
        }
        for label, value, note in PAPER_CONTEXT
    ]
    measured_body, y = _bars(
        "Measured speedup. Parallel 64 is programs/s on divided by off. "
        "Parallel 1 is latency off divided by on.",
        measured,
        36,
        980,
    )
    paper_body, bottom = _bars(
        "Paper and blog whole-system context. Separate from the measured on/off ratio.",
        paper,
        y + 20,
        980,
    )
    height = bottom + 40
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f"{measured_body}{paper_body}</svg>"
    )


def plot(jsonl_path: Path, out_dir: Path) -> list[Path]:
    if not jsonl_path.is_file():
        print(f"no {jsonl_path}; nothing plotted")
        return []
    rows = load_rows(jsonl_path)
    pairs = collect_pairs(rows)
    if not pairs:
        print("no measured on/off pairs with latency_s and num_requests; nothing plotted")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    on_off = out_dir / "stage1_on_off.svg"
    speedup = out_dir / "stage1_normalized_speedup.svg"
    on_off.write_text(render_on_off(pairs), encoding="utf-8")
    speedup.write_text(render_speedup(pairs), encoding="utf-8")
    for pair in pairs:
        name = WORKLOAD_LABEL.get(pair["workload"], pair["workload"])
        print(
            f"{name} p{pair['parallel']}: "
            f"throughput_speedup={pair['throughput_speedup']:.3f} "
            f"latency_speedup={pair['latency_speedup']:.3f} "
            f"{pair['status']}"
        )
    print(f"wrote {on_off}")
    print(f"wrote {speedup}")
    return [on_off, speedup]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Stage 1 on/off rows.")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    jsonl = args.jsonl if args.jsonl.is_absolute() else ROOT / args.jsonl
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    plot(jsonl, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
