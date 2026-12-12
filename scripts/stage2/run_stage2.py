"""Run controlled workloads on pinned SGLang v0.1.5.

Each measurement starts a fresh server. Warmup runs in a separate process
once per invocation by default, or before every trial with --warmup-per-trial.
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
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage1.common import (
    MODEL_PATH,
    PIN_COMMIT,
    WARMUP_TEXT,
    MachineInfo,
    append_jsonl,
)
from scripts.stage1.run_stage1 import _pythonpath, probe_machine
from scripts.stage2.common import (
    Stage2Spec,
    assert_same_stage2_pair,
    build_stage2_matrix,
    build_stage2_row,
    parse_stage2_server_log,
)
from scripts.stage2.replay import replay_agent_trace
from scripts.stage2.traces import AgentTrace, generate_agent_trace, load_tokenizer_encode


class Stage2ServerRunner:
    """Manage warmup + measured pinned SGLang v0.1.5 server processes."""

    def __init__(
        self,
        sglang_home: Path,
        results: Path,
        *,
        ready_timeout: int = 600,
        request_timeout: float = 300.0,
        save_request_traces: bool = True,
        warmup_per_trial: bool = False,
    ):
        self.sglang_home = sglang_home
        self.results = results
        self.ready_timeout = ready_timeout
        self.request_timeout = request_timeout
        self.save_request_traces = save_request_traces
        self.warmup_per_trial = warmup_per_trial
        self._warmed_once = False
        self.logs = (
            results.parent.parent / "logs"
            if results.parent.name == "raw"
            else results.parent / "logs"
        )
        self.proc: subprocess.Popen | None = None
        self.phase = ""

    def log_path(self, spec: Stage2Spec) -> Path:
        suffix = "warmup" if self.phase == "warmup" else "server"
        return self.logs / f"{spec.run_id}.{suffix}.log"

    def request_trace_path(self, spec: Stage2Spec) -> Path:
        return self.results.parent / "stage2_requests" / f"{spec.run_id}.jsonl"

    def run_trial(
        self,
        spec: Stage2Spec,
        machine: MachineInfo,
        trace: AgentTrace,
    ) -> dict:
        if self.warmup_per_trial or not self._warmed_once:
            self._run_warmup(spec)
            self._wait_down(spec.port)
            self._warmed_once = True
        replay_metrics = self._run_measure(spec, trace)
        self._wait_down(spec.port)
        server_metrics = parse_stage2_server_log(self.log_path(spec).read_bytes())
        trace_summary = {
            "prefix_match_verified": trace.prefix_match_verified,
            "prefix_tokens_actual_mean": trace.prefix_tokens_actual_mean,
            "theoretical_shared_tokens": trace.theoretical_shared_tokens,
            "theoretical_prompt_tokens": trace.theoretical_prompt_tokens,
            "theoretical_hit_rate": trace.theoretical_hit_rate,
        }
        return build_stage2_row(spec, machine, trace_summary, replay_metrics, server_metrics)

    def _run_warmup(self, spec: Stage2Spec) -> None:
        self.phase = "warmup"
        self._start(spec)
        try:
            self._wait_ready(spec)
            self._warmup_request(spec)
        finally:
            self._stop()

    def _run_measure(self, spec: Stage2Spec, trace: AgentTrace) -> dict:
        self.phase = "measure"
        self._start(spec)
        try:
            info = self._wait_ready(spec)
            if info.get("model_path") != spec.model_path:
                raise RuntimeError(
                    f"server model_path mismatch: {info.get('model_path')} != {spec.model_path}"
                )
            save_path = self.request_trace_path(spec) if self.save_request_traces else None
            metrics, _ = replay_agent_trace(
                trace,
                base_url=f"http://127.0.0.1:{spec.port}",
                concurrency=spec.concurrency,
                tool_delay_s=spec.tool_delay_s,
                request_timeout_s=self.request_timeout,
                save_records_path=save_path,
            )
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("measured server exited before replay finished")
            return metrics
        finally:
            self._stop()

    def _start(self, spec: Stage2Spec) -> None:
        log_path = self.log_path(spec)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists():
            log_path.unlink()
        self._log_file = log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            list(spec.server_argv),
            env=_pythonpath(self.sglang_home),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def _stop(self) -> None:
        proc = self.proc
        self.proc = None
        try:
            if proc is not None:
                pgid = proc.pid
                if proc.poll() is None:
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=10)
                deadline = time.time() + 30
                while time.time() < deadline:
                    try:
                        os.killpg(pgid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.5)
                else:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        finally:
            log_file = getattr(self, "_log_file", None)
            if log_file is not None:
                log_file.close()
                self._log_file = None

    def _wait_ready(self, spec: Stage2Spec) -> dict:
        deadline = time.time() + self.ready_timeout
        last_error: Exception | None = None
        url = f"http://127.0.0.1:{spec.port}/get_model_info"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    "server exited during startup\n" + self._log_tail(spec)
                )
            try:
                with opener.open(url, timeout=5) as response:
                    return json.loads(response.read().decode())
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_error = exc
                time.sleep(2)
        raise RuntimeError(
            f"server did not become ready: {last_error}\n" + self._log_tail(spec)
        )

    def _wait_down(self, port: int) -> None:
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    pass
            except OSError:
                return
            time.sleep(0.5)
        raise RuntimeError(f"port {port} is still open after server stop")

    def _warmup_request(self, spec: Stage2Spec) -> None:
        body = json.dumps(
            {
                "text": WARMUP_TEXT,
                "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{spec.port}/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=180) as response:
            response.read()

    def _log_tail(self, spec: Stage2Spec) -> str:
        path = self.log_path(spec)
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")[-2000:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2 controlled agent-workload sweeps on pinned SGLang v0.1.5."
    )
    parser.add_argument("--sglang-home", type=Path, default=ROOT / "third_party" / "sglang")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--suite", choices=("smoke", "core", "full"), default="core")
    parser.add_argument("--smoke-mem-fraction", type=float,
                        help="Override the static memory fraction only for --suite smoke.")
    parser.add_argument("--sweeps", nargs="+", default=None, help="Filter to specific sweep names.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results" / "raw" / "stage2.jsonl",
    )
    parser.add_argument("--ready-timeout", type=int, default=600)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Optional filter to specific experiment_name values.",
    )
    parser.add_argument(
        "--warmup-per-trial",
        action="store_true",
        help="Run a separate warmup server before every trial (default: once per invocation, fresh measured server every trial).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip pairs whose on+off run_ids are already in --results.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned pairs and commands without launching any server.",
    )
    return parser


def _existing_run_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["run_id"])
    return ids


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    home = args.sglang_home if args.sglang_home.is_absolute() else ROOT / args.sglang_home
    results = args.results if args.results.is_absolute() else ROOT / args.results

    try:
        machine = probe_machine(home, args.model_path, dry_run=args.dry_run)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1

    pairs = build_stage2_matrix(
        model_path=args.model_path,
        port=args.port,
        repeats=args.repeats,
        suite=args.suite,
        python=sys.executable,
    )
    if args.smoke_mem_fraction is not None:
        if args.suite != "smoke" or not 0.15 <= args.smoke_mem_fraction <= 0.95:
            print("--smoke-mem-fraction requires --suite smoke and a value from 0.15 to 0.95.", file=sys.stderr)
            return 2
        fraction = round(args.smoke_mem_fraction, 2)
        pairs = [(replace(on, mem_fraction_static=fraction), replace(off, mem_fraction_static=fraction))
                 for on, off in pairs]
    if args.sweeps:
        allowed = set(args.sweeps)
        pairs = [(on, off) for on, off in pairs if on.sweep in allowed]
        if not pairs:
            print(f"no pairs matched --sweeps {sorted(allowed)}", file=sys.stderr)
            return 2
    if args.experiments:
        allowed_exp = set(args.experiments)
        pairs = [(on, off) for on, off in pairs if on.experiment_name in allowed_exp]
        if not pairs:
            print(f"no pairs matched --experiments {sorted(allowed_exp)}", file=sys.stderr)
            return 2

    existing = _existing_run_ids(results) if args.skip_existing else set()
    print(
        f"stage 2 pairs: {len(pairs)} "
        f"(suite={args.suite}, repeats={args.repeats}, commit={PIN_COMMIT[:8]})"
    )

    if args.dry_run:
        for on, off in pairs:
            print(
                f"pair: {on.sweep}/{on.experiment_name} r{on.repeat} "
                f"prefix={on.prefix_tokens} turns={on.turns} sessions={on.num_sessions} "
                f"groups={on.num_prefix_groups} conc={on.concurrency} "
                f"delay={on.tool_delay_s}s mem={on.mem_fraction_static:.2f} "
                f"trace_id={on.trace_id}"
            )
            print(f"  on : {on.server_command}")
            print(f"  off: {off.server_command}")
        print("dry-run: no server launched and no result row written.")
        return 0

    tokenizer_encode = load_tokenizer_encode(args.model_path)
    trace_cache: dict[str, AgentTrace] = {}
    runner = Stage2ServerRunner(
        home,
        results,
        ready_timeout=args.ready_timeout,
        request_timeout=args.request_timeout,
        warmup_per_trial=args.warmup_per_trial,
    )

    for on, off in pairs:
        assert_same_stage2_pair(on, off)
        if on.run_id in existing and off.run_id in existing:
            print(f"[skip] {on.run_id} / {off.run_id} already recorded", flush=True)
            continue

        trace = trace_cache.get(on.trace_id)
        if trace is None:
            trace = generate_agent_trace(
                tokenizer_encode=tokenizer_encode,
                prefix_tokens=on.prefix_tokens,
                turns=on.turns,
                num_sessions=on.num_sessions,
                num_prefix_groups=on.num_prefix_groups,
                turn_prompt_tokens=on.turn_prompt_tokens,
                turn_tool_tokens=on.turn_tool_tokens,
                output_tokens=on.output_tokens,
                arrival_rate_rps=on.arrival_rate_rps,
                seed=on.seed,
                context_len=args.context_len,
            )
            trace_cache[on.trace_id] = trace
            print(
                f"[trace] {on.trace_id}: verified={trace.prefix_match_verified} "
                f"actual_prefix_mean={trace.prefix_tokens_actual_mean:.1f} "
                f"theo_hit={trace.theoretical_hit_rate:.3f}",
                flush=True,
            )

        print(f"[run] {on.run_id}", flush=True)
        on_row = runner.run_trial(on, machine, trace)
        print(
            f"  -> ttft_p50={on_row['ttft_p50_s']} ttft_p95={on_row['ttft_p95_s']} "
            f"hit_rate={on_row['hit_rate']} err={on_row['error_count']}",
            flush=True,
        )

        print(f"[run] {off.run_id}", flush=True)
        off_row = runner.run_trial(off, machine, trace)
        print(
            f"  -> ttft_p50={off_row['ttft_p50_s']} ttft_p95={off_row['ttft_p95_s']} "
            f"hit_rate={off_row['hit_rate']} err={off_row['error_count']}",
            flush=True,
        )

        append_jsonl(results, [on_row, off_row])
        existing.add(on.run_id)
        existing.add(off.run_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())
