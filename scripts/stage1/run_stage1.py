"""Run the Stage 1 prefix-reuse matrix against the pinned SGLang server.

Each measured trial is a new server process. A warmup generate runs in an
earlier process and is left out of results/raw/stage1.jsonl. FCFS, random,
and the agent harness are outside this stage.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage1.common import (
    MODEL_PATH,
    PARALLELS,
    PIN_COMMIT,
    SGLANG_VERSION,
    WARMUP_TEXT,
    WORKLOADS,
    MachineInfo,
    PairMismatch,
    TrialSpec,
    append_jsonl,
    build_row,
    execute_pair,
    format_gate,
    iter_pairs,
    parse_nvidia_smi,
    parse_server_log,
    parse_upstream_result,
    read_checkpoint,
    select_gpu,
)


LAUNCH_SCRIPT = ROOT / "scripts" / "gpu" / "launch_server.sh"


def _pythonpath(sglang_home: Path) -> dict:
    env = os.environ.copy()
    checkout = str(sglang_home / "python")
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = checkout if not previous else checkout + os.pathsep + previous
    return env


def read_git_revision(sglang_home: Path) -> str | None:
    if not (sglang_home / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(sglang_home), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def read_sglang_version(sglang_home: Path) -> str | None:
    if not (sglang_home / "python" / "sglang" / "__init__.py").exists():
        return None
    try:
        return subprocess.check_output(
            [sys.executable, "-c", "import sglang; print(sglang.__version__)"],
            text=True,
            env=_pythonpath(sglang_home),
        ).strip()
    except subprocess.CalledProcessError:
        return None


def read_nvidia_smi() -> str:
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )


def read_tiktoken_version() -> str | None:
    try:
        import tiktoken
    except ImportError:
        return None
    return getattr(tiktoken, "__version__", None)


class LiveRun:
    """One warmup process, then one measured process, for a single trial."""

    def __init__(self, sglang_home: Path, results: Path, ready_timeout: int):
        self.sglang_home = sglang_home
        self.results = results
        self.ready_timeout = ready_timeout
        self.logs = results.parent.parent / "logs"
        if results.parent.name != "raw":
            self.logs = results.parent / "logs"
        self.proc: subprocess.Popen | None = None
        self.phase = ""
        self._spec: TrialSpec | None = None

    def log_path(self, spec: TrialSpec) -> Path:
        suffix = "warmup" if self.phase == "warmup" else "server"
        return self.logs / f"{spec.run_id}.{suffix}.log"

    def upstream_path(self, spec: TrialSpec) -> Path:
        return self.results.parent / "upstream" / f"{spec.run_id}.jsonl"

    def run(self, spec: TrialSpec, machine: MachineInfo) -> dict:
        self._run_phase(spec, "warmup")
        self._wait_down(spec.port)
        info = self._run_phase(spec, "measure")
        self._wait_down(spec.port)
        reported = info.get("model_path")
        if reported != spec.model_path:
            raise PairMismatch(["model"])
        result_path = self.upstream_path(spec)
        upstream = parse_upstream_result(result_path.read_text(encoding="utf-8"))
        metrics = parse_server_log(self.log_path(spec).read_bytes())
        return build_row(
            spec,
            machine,
            upstream,
            metrics,
            result_file=str(result_path),
        )

    def _run_phase(self, spec: TrialSpec, phase: str) -> dict:
        self.phase = phase
        self._spec = spec
        self._start(spec)
        try:
            info = self._wait_ready(spec)
            if phase == "warmup":
                self._warmup_request(spec)
                return info
            if info.get("model_path") != spec.model_path:
                raise PairMismatch(["model"])
            self._run_client(spec)
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("measured server exited before the client finished")
            return info
        finally:
            self._stop()

    def _start(self, spec: TrialSpec) -> None:
        log_path = self.log_path(spec)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists():
            log_path.unlink()
        argv = [
            "bash",
            str(LAUNCH_SCRIPT),
            spec.condition,
            str(log_path),
            str(spec.port),
            spec.model_path,
            spec.server_argv[0],
        ]
        self.proc = subprocess.Popen(
            argv,
            env=_pythonpath(self.sglang_home),
            start_new_session=True,
        )

    def _stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        pgid = proc.pid
        if proc.poll() is None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    return
                proc.wait(timeout=10)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _wait_ready(self, spec: TrialSpec) -> dict:
        deadline = time.time() + self.ready_timeout
        last_error: Exception | None = None
        url = f"http://127.0.0.1:{spec.port}/get_model_info"
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    "server exited during startup\n" + self._log_tail(spec)
                )
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    return json.loads(response.read().decode())
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_error = exc
                time.sleep(2)
        raise RuntimeError(f"server did not become ready: {last_error}\n" + self._log_tail(spec))

    def _wait_down(self, port: int) -> None:
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    pass
            except OSError:
                return
            time.sleep(0.5)
        raise RuntimeError(f"port {port} is still open after the warmup server stopped")

    def _warmup_request(self, spec: TrialSpec) -> None:
        body = json.dumps(
            {
                "text": WARMUP_TEXT,
                "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            }
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{spec.port}/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            response.read()

    def _run_client(self, spec: TrialSpec) -> None:
        result_path = self.upstream_path(spec)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        if result_path.exists():
            result_path.unlink()
        client_log = self.logs / f"{spec.run_id}.client.log"
        command = [*spec.client_prefix, "--result-file", str(result_path)]
        with client_log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                command,
                cwd=str(self.sglang_home / spec.client_cwd),
                env=_pythonpath(self.sglang_home),
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            tail = client_log.read_text(encoding="utf-8")[-2000:]
            raise RuntimeError(f"client exited {completed.returncode}\n{tail}")
        if not result_path.is_file():
            raise RuntimeError("upstream script did not write a result file")

    def _log_tail(self, spec: TrialSpec) -> str:
        path = self.log_path(spec)
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")[-2000:]


def probe_machine(sglang_home: Path, model_path: str, *, dry_run: bool) -> MachineInfo:
    revision = read_git_revision(sglang_home)
    # A plan does not require the upstream serving dependencies.
    version = None if dry_run else read_sglang_version(sglang_home)
    model_revision, tokenizer_revision, precision = read_checkpoint(model_path)
    if dry_run:
        return MachineInfo(
            git_revision=revision,
            sglang_version=version,
            model_revision=model_revision,
            tokenizer_revision=tokenizer_revision,
            precision=precision,
            gpu_name=None,
            gpu_memory_gb=None,
            gpu_reasons=("dry-run does not record a GPU",),
            pin_reasons=(),
            tiktoken_version=read_tiktoken_version(),
        )
    if revision != PIN_COMMIT:
        raise SystemExit(
            f"checkout {revision} is not {PIN_COMMIT}. "
            "Stage 1 launches only the pinned server."
        )
    if version != SGLANG_VERSION:
        raise SystemExit(
            f"sglang.__version__ is {version}. The pin requires {SGLANG_VERSION}."
        )
    try:
        smi = read_nvidia_smi()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(
            "nvidia-smi did not record a GPU. Refusing to write result rows."
        ) from exc
    gpu, gpu_reasons = select_gpu(
        parse_nvidia_smi(smi), os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    if gpu is None or not gpu.get("name"):
        raise SystemExit(
            "nvidia-smi did not record a GPU. Refusing to write result rows."
        )
    return MachineInfo(
        git_revision=revision,
        sglang_version=version,
        model_revision=model_revision,
        tokenizer_revision=tokenizer_revision,
        precision=precision,
        gpu_name=gpu.get("name"),
        gpu_memory_gb=gpu.get("memory_gb"),
        gpu_reasons=tuple(gpu_reasons),
        pin_reasons=(),
        tiktoken_version=read_tiktoken_version(),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Stage 1 on/off matrix.")
    parser.add_argument("--sglang-home", type=Path, default=ROOT / "third_party" / "sglang")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--parallel", type=int, nargs="+", default=list(PARALLELS))
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOADS))
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results" / "raw" / "stage1.jsonl",
    )
    parser.add_argument("--ready-timeout", type=int, default=1800)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the gate and commands. Do not launch a server or write JSONL.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats < 3:
        print("Stage 1 repeats at least 3 seeded runs.", file=sys.stderr)
        return 2
    unknown = [item for item in args.workloads if item not in WORKLOADS]
    if unknown:
        print(f"unsupported workload: {', '.join(unknown)}", file=sys.stderr)
        return 2
    for condition in args.parallel:
        if condition not in PARALLELS:
            print("parallel must be 64 or 1.", file=sys.stderr)
            return 2
    home = args.sglang_home if args.sglang_home.is_absolute() else ROOT / args.sglang_home
    results = args.results if args.results.is_absolute() else ROOT / args.results
    try:
        machine = probe_machine(home, args.model_path, dry_run=args.dry_run)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1
    pairs = list(
        iter_pairs(
            python=sys.executable,
            model_path=args.model_path,
            port=args.port,
            repeats=args.repeats,
            parallels=tuple(args.parallel),
            workloads=tuple(args.workloads),
        )
    )
    print(
        f"stage 1 pairs: {len(pairs)} "
        f"(workloads={','.join(args.workloads)}, parallel={args.parallel}, repeats={args.repeats})"
    )
    runner = LiveRun(home, results, args.ready_timeout)

    def append(rows: list[dict]) -> None:
        append_jsonl(results, rows)

    for on, off in pairs:
        print(format_gate(on, machine))
        print(format_gate(off, machine))
        print()
        if args.dry_run:
            continue
        try:
            execute_pair(on, off, lambda spec: runner.run(spec, machine), append)
        except PairMismatch as exc:
            print(
                f"refusing to record {on.run_id} and {off.run_id}: {exc}",
                file=sys.stderr,
            )
            return 1
    if args.dry_run:
        print("dry-run: no server launched and no result row written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
