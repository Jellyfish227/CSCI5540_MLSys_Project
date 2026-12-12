"""Read or independently verify the surviving November measurements, using stdlib."""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/archive"
HISTORY = "870d23c8efa16e90065e3336f46e4b078cd3860a"
GUIDE = "a4fec8a966109558d0567a8e021d9ed6b5f45043"
FILES = {
    "1": ("stage1", 48), "2": ("stage2", 100), "3": ("stage3", 63),
    "4A": ("stage4_probe", 6), "4B": ("stage4b_diagnosis", 102),
    "4C": ("stage4c_evaluation", 102),
}


def load_archive(directory: Path = ARCHIVE) -> dict:
    data = json.loads((directory / "extended.json").read_text(encoding="utf-8"))
    ids = set()
    rows = []
    for stage, (name, count) in FILES.items():
        lines = (directory / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != count:
            raise ValueError(f"{name}: expected {count} records, got {len(lines)}")
        for line in lines:
            row = json.loads(line)
            uid = row["run_id"]
            if row["stage"] != stage or uid in ids or not row["metric_main"]:
                raise ValueError(f"Invalid or duplicate run: {uid}")
            ids.add(uid)
            rows.append(row)
    data["raw"] = rows  # the existing web explorer calls the compact view "raw"
    return data


def historical_payload(revision: str, name="final_report") -> dict:
    body = subprocess.check_output(
        ["git", "show", f"{revision}:report/{name}.html"], cwd=ROOT
    ).decode("utf-8")
    return json.JSONDecoder().raw_decode(body.split("const DATA = ", 1)[1])[0]


def verify_git(data: dict) -> None:
    old = historical_payload(HISTORY)
    new = historical_payload(GUIDE)
    rows = old.pop("raw")
    if new["raw"] != data["raw"] or new["raw"] != historical_payload(GUIDE, "final_report_cn")["raw"]:
        raise ValueError("Compact records differ from the November guides")
    if old != {k: v for k, v in data.items() if k != "raw"}:
        raise ValueError("Archived aggregates differ from the November report")
    for early, late in zip(rows, new["raw"], strict=True):
        # Earlier metric strings use other labels and include a few extra probe ratios.
        if any(early[k] != late[k] for k in late if k != "metric_main"):
            raise ValueError(f"Run metadata changed for {late['run_id']}")
    print("Both historical reports verified against Git.")


def export_csv(rows: list[dict], target: Path) -> None:
    # Parse only numbers printed in the explorer. Unavailable cells remain empty.
    fields = {
        "latency_s": r"lat=([\d.]+)s", "programs_s": r"([\d.]+) prog/s",
        "p50_ms": r"p50=([\d.]+)ms", "p95_ms": r"p95=([\d.]+)ms",
        "qmax_s": r"qmax=([\d.]+)s", "requests_s": r"([\d.]+) req/s",
        "cold_ms": r"recomp=([\d.]+)ms", "l1_ms": r"L1=([\d.]+)ms",
        "l2_ms": r"L2=([\d.]+)ms",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=[*rows[0], *fields], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            numeric = {k: match[1] for k, pattern in fields.items()
                       if (match := re.search(pattern, row["metric_main"]))}
            writer.writerow({**row, **numeric})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-git", action="store_true", help="Needs the original Git history")
    parser.add_argument("--csv", type=Path, help="Export the displayed numbers to CSV")
    args = parser.parse_args()
    payload = load_archive()
    if args.verify_git:
        verify_git(payload)
    if args.csv:
        export_csv(payload["raw"], args.csv)
    print(f"Loaded {len(payload['raw'])} distinct November trial summaries.")
