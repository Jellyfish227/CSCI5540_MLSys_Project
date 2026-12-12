"""Validate and export the archived experimental summaries using the Python standard library."""
from __future__ import annotations

import argparse
import csv
import json
import re
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/archive"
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
    data["raw"] = rows  # Compact trial summaries, separate from the aggregate arrays.
    return data


def verify_files(directory: Path = ROOT / "results") -> None:
    """Check all submitted trial data, independent of repository history."""
    manifest = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {str(p.relative_to(directory)) for group in ("archive", "verification")
                for p in (directory / group).rglob("*") if p.is_file()
                and p.suffix in {".jsonl", ".json", ".csv"}}
    recorded = set()
    for line in manifest:
        digest, name = line.split("  ", 1)
        if name not in expected or name in recorded:
            raise ValueError(f"Unexpected or missing data file: {name}")
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if digest != actual:
            raise ValueError(f"Checksum mismatch: {name}")
        recorded.add(name)
    if recorded != expected or not recorded:
        raise ValueError(f"Incomplete manifest: {sorted(expected - recorded)}")
    print(f"Verified {len(recorded)} data files.")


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
    parser.add_argument("--verify", action="store_true", help="Check the SHA-256 data manifest")
    parser.add_argument("--csv", type=Path, help="Export the displayed numbers to CSV")
    args = parser.parse_args()
    payload = load_archive()
    if args.verify:
        verify_files()
    if args.csv:
        export_csv(payload["raw"], args.csv)
    print(f"Loaded {len(payload['raw'])} distinct November trial summaries.")
