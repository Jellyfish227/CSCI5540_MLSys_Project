"""Validate a single matched Stage 2 replay on a local Track A installation."""
import argparse
import json
import shutil
import socket
import tempfile
from pathlib import Path

from scripts.gpu.download_models import MODELS, ROOT
from scripts.stage2 import run_stage2


def check_pair(rows: list[dict]) -> None:
    if [row["condition"] for row in rows] != ["reuse_on_lpm", "reuse_off"]:
        raise ValueError("Expected one reuse-on / reuse-off pair.")
    on, off = rows
    if not on["trace_id"] or on["trace_id"] != off["trace_id"]:
        raise ValueError("The two runs used different traces.")
    expected = dict(total_requests=16, completed_requests=16, error_count=0, timeout_count=0,
                    output_check_failures=0, prefix_match_verified=True, server_warnings=[])
    for row in rows:
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f"{row['condition']} expected {key}={value}, got {row.get(key)}")
        if not row.get("new_tokens") or row.get("ttft_p50_s") is None:
            raise ValueError(f"Missing token or TTFT measurements for {row['condition']}.")
    if (on.get("cached_tokens") or 0) <= 0 or off.get("cached_tokens") != 0:
        raise ValueError("Expected positive cache hits with reuse and zero without it.")


def preflight(model: Path, port: int, fraction: float) -> None:
    index = model / "model.safetensors.index.json"
    if not all(p.is_file() for p in (model / "config.json", model / "tokenizer_config.json", index)):
        raise SystemExit("Incomplete Llama checkpoint. Run bash scripts/gpu/setup.sh A.")
    if not shutil.which("nvidia-smi"):
        raise SystemExit("nvidia-smi is missing. Check the NVIDIA driver on the GPU node.")
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SystemExit(f"Cannot bind port {port}. Choose another with --port. {exc}") from exc

    manifest = json.loads(index.read_text())
    if not all((model / shard).is_file() for shard in set(manifest["weight_map"].values())):
        raise SystemExit("Missing Llama weights. Run bash scripts/gpu/setup.sh A.")

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Select one available GPU with CUDA_VISIBLE_DEVICES.")
    free = torch.cuda.mem_get_info()[0] / 2**30
    print(f"{torch.cuda.get_device_name()} | free {free:.1f} GiB | static fraction {fraction:.2f}")
    # The pinned engine budgets a fraction of free memory for weights and KV state together.
    weights = manifest["metadata"]["total_size"]
    if free * fraction <= weights / 2**30:
        raise SystemExit("Static budget cannot fit the FP16 weights. Use an idle GPU or adjust "
                         "--mem-fraction-static for this smoke test.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--mem-fraction-static", type=float, default=0.50,
                        help="Share of free GPU memory for weights and KV state, e.g. 0.50 on an A100 80 GB.")
    parser.add_argument("--dry-run", action="store_true", help="Show both server commands without inference.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0.15 <= args.mem_fraction_static <= 0.95:
        parser.error("Use port 1–65535 and memory fraction 0.15–0.95.")
    repo, revision = MODELS["A"]
    model = ROOT / "models" / repo.split("/")[-1] / revision
    fraction = f"{args.mem_fraction_static:.2f}"
    argv = ["--suite", "smoke", "--repeats", "1", "--model-path", str(model),
            "--port", str(args.port), "--smoke-mem-fraction", fraction]
    if args.dry_run:
        return run_stage2.main([*argv, "--dry-run"])
    preflight(model, args.port, float(fraction))
    directory = Path(tempfile.mkdtemp(prefix="smoke-", dir=ROOT / ".cache"))
    results = directory / "stage2.jsonl"
    print(f"Smoke test output: {directory}", flush=True)
    try:
        status = run_stage2.main([*argv, "--results", str(results)])
    except RuntimeError as exc:
        if "negative dimension" in str(exc) or "out of memory" in str(exc).lower():
            raise SystemExit(f"Insufficient memory during replay. Check {directory}/logs and rerun on "
                             "an idle GPU. The pinned server sizes the KV pool at each startup.") from exc
        raise
    if status:
        return status
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    try:
        check_pair(rows)
    except ValueError as exc:
        raise SystemExit(f"GPU smoke test failed. {exc} Inspect {directory}") from exc
    for row in rows:
        print(f"{row['condition']} | 16/16 requests | cached tokens {row['cached_tokens']}")
    print("GPU smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
