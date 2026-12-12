"""Prepare the MMLU and HellaSwag files used by the pinned upstream clients."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "third_party/sglang/benchmark"


def download(url: str, target: Path, sha: str) -> None:
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != sha:
        subprocess.run(["curl", "-q", "--retry", "3", "-fLsS", "-o", str(target), url], check=True)
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected digest for {target.name}")


def main():
    mmlu = BENCH / "mmlu/data.tar"
    download("https://people.eecs.berkeley.edu/~hendrycks/data.tar", mmlu,
             "bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b")
    with tarfile.open(mmlu) as archive:
        archive.extractall(mmlu.parent, filter="data")

    parquet = ROOT / ".cache/hellaswag-val.parquet"
    parquet.parent.mkdir(exist_ok=True)
    download("https://huggingface.co/datasets/Rowan/hellaswag/resolve/"
             "218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet",
             parquet, "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd")
    rows = pq.read_table(parquet).to_pylist()
    if len(rows) != 10042:
        raise ValueError("Unexpected HellaSwag validation set size")
    with (BENCH / "hellaswag/hellaswag_val.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            row["label"] = int(row["label"])  # the upstream client indexes endings directly
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
