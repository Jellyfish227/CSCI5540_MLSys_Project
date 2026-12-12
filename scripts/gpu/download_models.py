"""Fetch the two measured checkpoints into the repository, checking the pinned file hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "A": ("NousResearch/Llama-2-7b-chat-hf", "351844e75ed0bcbbe3f10671b3c808d2b83894ee"),
    "B": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}


def verify(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if "lfs" in entry:
        h = hashlib.sha256()
        expected = entry["lfs"]["sha256"]
    else:
        h = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def fetch(job: tuple) -> None:
    repo, sha, entry = job
    name = entry["rfilename"]
    dest = ROOT / "models" / repo.split("/")[1] / sha / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verify(dest, entry):
        print("Verified", dest.relative_to(ROOT), flush=True)
        return
    tmp = dest.with_name(name + ".part")
    for attempt in range(6):
        print("Fetching", repo, name, flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}?download=true"
        code = subprocess.call(["curl", "-q", "-fLsS", "--connect-timeout", "20",
                                "--speed-time", "90", "--speed-limit", "1024",
                                "-C", "-", "-o", str(tmp), url])
        if verify(tmp, entry):
            tmp.replace(dest)
            print("Verified", dest.relative_to(ROOT), flush=True)
            return
        if code == 33 or (tmp.exists() and tmp.stat().st_size >= entry["size"]):
            tmp.unlink(missing_ok=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Download or integrity check failed for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["A", "B", "both"], default="both")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    jobs = []
    for track, (repo, sha) in MODELS.items():
        if args.track not in (track, "both"):
            continue
        with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true", timeout=60) as res:
            info = json.load(res)
        if info["sha"] != sha:
            raise ValueError("Unexpected checkpoint revision")
        for entry in info["siblings"]:
            name = entry["rfilename"]
            if "/" not in name and not name.startswith((".git", "pytorch_model")):
                jobs.append((repo, sha, entry))
    jobs.sort(key=lambda item: item[2]["size"] > 100_000_000)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(fetch, jobs))


if __name__ == "__main__":
    main()
