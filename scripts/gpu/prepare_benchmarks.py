"""Prepare the MMLU and HellaSwag inputs used by the pinned upstream clients."""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "third_party/sglang/benchmark"


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, target: Path, sha: str) -> None:
    if target.is_file() and checksum(target) == sha:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    try:
        subprocess.run(
            ["curl", "-q", "--retry", "3", "--connect-timeout", "30",
             "--speed-time", "90", "--speed-limit", "1024", "-fLsS", "-o", str(tmp), url],
            check=True,
        )
        if checksum(tmp) != sha:
            raise ValueError(f"Checksum mismatch for {url}")
        tmp.replace(target)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Could not download {url} to {target}. Check network access.") from exc
    finally:
        tmp.unlink(missing_ok=True)


def prepare_tokenizer() -> None:
    import tiktoken

    cache = ROOT / ".cache/tiktoken"  # Same directory as scripts/gpu/env.sh.
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    # tiktoken 0.14.0 uses the URL's SHA-1 as its key and checks the data with SHA-256.
    download(url, cache / hashlib.sha1(url.encode()).hexdigest(),
             "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7")
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")  # Same call as the MMLU client.
    if encoding.name != "cl100k_base" or not encoding.encode("Answer:"):
        raise ValueError("Unexpected MMLU tokenizer. Check the pinned Track A environment.")


def prepare_mmlu(archive_path: Path) -> None:
    # Copy only the two CSV splits used by the client. This works even on
    # Python 3.11 builds without tarfile's extraction filter argument.
    with tarfile.open(archive_path) as archive:
        for member in archive:
            if not member.isfile() or not re.fullmatch(r"data/(dev|test)/\w+_\1\.csv", member.name):
                continue
            target = archive_path.parent / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)

    data = archive_path.parent / "data"
    tests = sorted((data / "test").glob("*_test.csv"))
    if len(tests) != 57:
        raise ValueError(f"Expected 57 MMLU test files in {data}, found {len(tests)}")
    # The upstream benchmark selects the first ten subjects alphabetically.
    questions = 0
    for path in tests[:10]:
        dev = data / "dev" / path.name.replace("_test.csv", "_dev.csv")
        with dev.open(encoding="utf-8", newline="") as file:
            if sum(1 for _ in csv.reader(file)) < 5:
                raise ValueError(f"Missing five-shot examples in {dev}")
        with path.open(encoding="utf-8", newline="") as file:
            questions += sum(1 for _ in csv.reader(file))
    if questions != 1369:
        raise ValueError(f"Expected 1,369 MMLU questions in the first ten subjects, found {questions}")


def prepare_hellaswag(parquet: Path, target: Path) -> None:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    if len(rows) != 10042:
        raise ValueError("Unexpected HellaSwag validation set size")
    tmp = target.with_suffix(".jsonl.part")
    try:
        with tmp.open("w", encoding="utf-8") as out:
            for row in rows:
                row["label"] = int(row["label"])  # The client indexes endings directly.
                if len(row["endings"]) != 4 or row["label"] not in range(4):
                    raise ValueError("Invalid HellaSwag choices or label")
                print(json.dumps(row), file=out)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    prepare_tokenizer()
    mmlu = BENCH / "mmlu/data.tar"
    download("https://people.eecs.berkeley.edu/~hendrycks/data.tar", mmlu,
             "bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b")
    prepare_mmlu(mmlu)

    parquet = ROOT / ".cache/hellaswag-val.parquet"
    download("https://huggingface.co/datasets/Rowan/hellaswag/resolve/"
             "218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet",
             parquet, "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd")
    prepare_hellaswag(parquet, BENCH / "hellaswag/hellaswag_val.jsonl")
    print("Verified cl100k_base, 1,369 MMLU questions and 10,042 HellaSwag validation examples.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
        raise SystemExit(f"Track A benchmark preparation failed. {exc}\n"
                         "Fix the issue above and rerun bash scripts/gpu/setup.sh A.") from exc
