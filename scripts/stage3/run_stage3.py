"""Run Stage 3 four-way controlled evaluation and age-cap ablation on pinned SGLang v0.1.5.

Compares on identical traces, KV budgets, output caps, and seeds:
1. `reuse_off`           — `--model-mode no-cache` + matched FCFS client queue
2. `reuse_on_stock_lpm`  — stock SGLang `lpm` scheduler (direct unthrottled submit)
3. `reuse_on_fcfs_proxy` — stock SGLang `lpm` + matched FCFS front-end queue
4. `reuse_on_prefix_age` — stock SGLang `lpm` + proposed age-capped prefix-aware admission

Plus an age-cap ablation (`age_cap_s` in 2.0, 5.0, 8.0, 15.0, None) on the primary
LRU-thrashing scenario (`workset_g12_m024`) to quantify cache reuse vs fairness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage1.common import MODEL_PATH, PIN_COMMIT, MachineInfo, append_jsonl, pin_reasons
from scripts.stage1.run_stage1 import probe_machine
from scripts.stage2.common import (
    STAGE2_ROW_KEYS,
    Stage2Spec,
    parse_stage2_server_log,
    stage2_server_argv,
)
from scripts.stage2.run_stage2 import Stage2ServerRunner
from scripts.stage2.traces import AgentTrace, generate_agent_trace, load_tokenizer_encode
from scripts.stage3.admission import replay_stage3_trace

STAGE3_CONDITIONS = (
    "reuse_off",
    "reuse_on_stock_lpm",
    "reuse_on_fcfs_proxy",
    "reuse_on_prefix_age",
)

STAGE3_ROW_KEYS = STAGE2_ROW_KEYS + (
    "policy_mode",
    "admission_limit",
    "age_cap_s",
    "recent_window",
    "total_admissions",
    "age_cap_admissions",
    "session_hit_admissions",
    "group_hit_admissions",
    "cold_admissions",
)


@dataclass(frozen=True)
class Stage3Spec:
    suite_group: str  # "comparison" or "age_ablation"
    scenario: str
    condition: str
    policy_mode: str  # "direct", "fcfs", "prefix_age"
    server_condition: str  # "reuse_on_lpm" or "reuse_off"
    model_path: str
    port: int
    prefix_tokens: int
    turns: int
    num_sessions: int
    num_prefix_groups: int
    admission_limit: int
    tool_delay_s: float
    mem_fraction_static: float
    age_cap_s: float | None = 8.0
    recent_window: int = 6
    turn_prompt_tokens: int = 64
    turn_tool_tokens: int = 64
    output_tokens: int = 32
    arrival_rate_rps: float | None = None
    seed: int = 42
    repeat: int = 1
    stream_interval: int = 1
    python: str = "python3"

    @property
    def run_id(self) -> str:
        if self.suite_group == "age_ablation":
            cap_tag = "inf" if self.age_cap_s is None else str(self.age_cap_s).replace(".", "p")
            return f"s3-age-{self.scenario}-cap{cap_tag}-r{self.repeat}"
        return f"s3-{self.scenario}-{self.condition}-r{self.repeat}"

    @property
    def trace_id(self) -> str:
        payload = {
            "model_path": self.model_path,
            "prefix_tokens": self.prefix_tokens,
            "turns": self.turns,
            "num_sessions": self.num_sessions,
            "num_prefix_groups": self.num_prefix_groups,
            "turn_prompt_tokens": self.turn_prompt_tokens,
            "turn_tool_tokens": self.turn_tool_tokens,
            "output_tokens": self.output_tokens,
            "arrival_rate_rps": self.arrival_rate_rps,
            "seed": self.seed,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @property
    def server_argv(self) -> tuple[str, ...]:
        return stage2_server_argv(
            python=self.python,
            model_path=self.model_path,
            port=self.port,
            condition=self.server_condition,
            mem_fraction_static=self.mem_fraction_static,
            stream_interval=self.stream_interval,
        )

    @property
    def server_command(self) -> str:
        return " ".join(self.server_argv)

    def as_stage2_launch_spec(self) -> Stage2Spec:
        return Stage2Spec(
            sweep=self.suite_group,
            experiment_name=self.scenario,
            condition=self.server_condition,
            model_path=self.model_path,
            port=self.port,
            prefix_tokens=self.prefix_tokens,
            turns=self.turns,
            num_sessions=self.num_sessions,
            num_prefix_groups=self.num_prefix_groups,
            concurrency=self.admission_limit,
            tool_delay_s=self.tool_delay_s,
            mem_fraction_static=self.mem_fraction_static,
            turn_prompt_tokens=self.turn_prompt_tokens,
            turn_tool_tokens=self.turn_tool_tokens,
            output_tokens=self.output_tokens,
            arrival_rate_rps=self.arrival_rate_rps,
            seed=self.seed,
            repeat=self.repeat,
            stream_interval=self.stream_interval,
            python=self.python,
        )


def build_stage3_matrix(
    *,
    model_path: str = MODEL_PATH,
    port: int = 30000,
    repeats: int = 3,
    suite: str = "full",
    python: str = "python3",
) -> list[Stage3Spec]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    scenarios: list[tuple[str, dict]] = [
        (
            "workset_g12_m024",
            dict(
                prefix_tokens=1536,
                turns=4,
                num_sessions=24,
                num_prefix_groups=12,
                admission_limit=5,
                tool_delay_s=0.5,
                mem_fraction_static=0.24,
                output_tokens=32,
                recent_window=6,
            ),
        ),
        (
            "workset_g24_m024",
            dict(
                prefix_tokens=1536,
                turns=4,
                num_sessions=24,
                num_prefix_groups=24,
                admission_limit=5,
                tool_delay_s=0.5,
                mem_fraction_static=0.24,
                output_tokens=32,
                recent_window=6,
            ),
        ),
        (
            "a10g_g12_m026",
            dict(
                prefix_tokens=1536,
                turns=4,
                num_sessions=24,
                num_prefix_groups=12,
                admission_limit=5,
                tool_delay_s=0.5,
                mem_fraction_static=0.26,
                output_tokens=32,
                recent_window=7,
            ),
        ),
        (
            "tool_delay_g8_m024",
            dict(
                prefix_tokens=1536,
                turns=4,
                num_sessions=24,
                num_prefix_groups=8,
                admission_limit=5,
                tool_delay_s=0.5,
                arrival_rate_rps=4.0,
                mem_fraction_static=0.24,
                output_tokens=32,
                recent_window=6,
            ),
        ),
    ]

    if suite == "smoke":
        scenarios = scenarios[:1]

    specs: list[Stage3Spec] = []
    cond_map = (
        ("reuse_off", "fcfs", "reuse_off", None),
        ("reuse_on_stock_lpm", "direct", "reuse_on_lpm", None),
        ("reuse_on_fcfs_proxy", "fcfs", "reuse_on_lpm", None),
        ("reuse_on_prefix_age", "prefix_age", "reuse_on_lpm", 8.0),
    )
    for scenario_name, kwargs in scenarios:
        for rep in range(1, repeats + 1):
            seed = 42 + (rep - 1)
            for cond, pmode, scond, cap in cond_map:
                specs.append(
                    Stage3Spec(
                        suite_group="comparison",
                        scenario=scenario_name,
                        condition=cond,
                        policy_mode=pmode,
                        server_condition=scond,
                        model_path=model_path,
                        port=port,
                        age_cap_s=cap,
                        seed=seed,
                        repeat=rep,
                        python=python,
                        **kwargs,
                    )
                )

    if suite == "full":
        # Age-cap fairness ablation on primary LRU-thrashing bottleneck scenario.
        ablation_kwargs = scenarios[0][1]
        for cap in (2.0, 5.0, 8.0, 15.0, None):
            for rep in range(1, repeats + 1):
                seed = 42 + (rep - 1)
                specs.append(
                    Stage3Spec(
                        suite_group="age_ablation",
                        scenario="workset_g12_m024",
                        condition="reuse_on_prefix_age",
                        policy_mode="prefix_age",
                        server_condition="reuse_on_lpm",
                        model_path=model_path,
                        port=port,
                        age_cap_s=cap,
                        seed=seed,
                        repeat=rep,
                        python=python,
                        **ablation_kwargs,
                    )
                )
    return specs


def build_stage3_row(
    spec: Stage3Spec,
    machine: MachineInfo,
    trace_summary: dict,
    replay_metrics: dict,
    server_metrics: dict,
) -> dict:
    reasons = pin_reasons(machine, spec.model_path)
    reasons.append("Stage 3 front-end admission study on pinned SGLang v0.1.5")
    notes = (
        f"suite_group={spec.suite_group} scenario={spec.scenario} condition={spec.condition} "
        f"policy_mode={spec.policy_mode} admission_limit={spec.admission_limit} "
        f"age_cap_s={spec.age_cap_s} recent_window={spec.recent_window}. "
        "All latencies start at request eligibility and include proxy queue waiting. "
        "Recent completion tracking is a residency estimate only; no future requests used; "
        "no changes to SGLang cache manager or attention kernels."
    )
    if server_metrics.get("server_warnings"):
        notes += " Server warnings: " + ",".join(server_metrics["server_warnings"]) + "."

    row = {
        "run_id": spec.run_id,
        "stage": 3,
        "sweep": spec.suite_group,
        "experiment_name": spec.scenario,
        "condition": spec.condition,
        "faithful": False,
        "adaptation_reasons": reasons,
        "git_revision": machine.git_revision,
        "sglang_version": machine.sglang_version,
        "model_path": spec.model_path,
        "model_revision": machine.model_revision,
        "tokenizer_revision": machine.tokenizer_revision,
        "precision": machine.precision,
        "gpu_name": machine.gpu_name,
        "gpu_memory_gb": machine.gpu_memory_gb,
        "server_command": spec.server_command,
        "mem_fraction_static": spec.mem_fraction_static,
        "stream_interval": spec.stream_interval,
        "max_total_num_token": server_metrics.get("max_total_num_token"),
        "max_prefill_num_token": server_metrics.get("max_prefill_num_token"),
        "context_len": server_metrics.get("context_len"),
        "prefix_tokens_target": spec.prefix_tokens,
        "prefix_tokens_actual_mean": trace_summary.get("prefix_tokens_actual_mean"),
        "turns": spec.turns,
        "num_sessions": spec.num_sessions,
        "num_prefix_groups": spec.num_prefix_groups,
        "concurrency": spec.admission_limit,
        "tool_delay_s": spec.tool_delay_s,
        "arrival_rate_rps": spec.arrival_rate_rps,
        "turn_prompt_tokens": spec.turn_prompt_tokens,
        "turn_tool_tokens": spec.turn_tool_tokens,
        "output_tokens": spec.output_tokens,
        "seed": spec.seed,
        "repeat": spec.repeat,
        "trace_id": spec.trace_id,
        "prefix_match_verified": trace_summary.get("prefix_match_verified"),
        "theoretical_shared_tokens": trace_summary.get("theoretical_shared_tokens"),
        "theoretical_prompt_tokens": trace_summary.get("theoretical_prompt_tokens"),
        "theoretical_hit_rate": trace_summary.get("theoretical_hit_rate"),
        "total_requests": replay_metrics.get("total_requests"),
        "completed_requests": replay_metrics.get("completed_requests"),
        "error_count": replay_metrics.get("error_count"),
        "timeout_count": replay_metrics.get("timeout_count"),
        "output_check_failures": replay_metrics.get("output_check_failures"),
        "wall_time_s": replay_metrics.get("wall_time_s"),
        "requests_per_s": replay_metrics.get("requests_per_s"),
        "output_tokens_total": replay_metrics.get("output_tokens_total"),
        "output_tokens_per_s": replay_metrics.get("output_tokens_per_s"),
        "ttft_p50_s": replay_metrics.get("ttft_p50_s"),
        "ttft_p95_s": replay_metrics.get("ttft_p95_s"),
        "ttft_mean_s": replay_metrics.get("ttft_mean_s"),
        "ttft_cold_p50_s": replay_metrics.get("ttft_cold_p50_s"),
        "ttft_cold_p95_s": replay_metrics.get("ttft_cold_p95_s"),
        "ttft_steady_p50_s": replay_metrics.get("ttft_steady_p50_s"),
        "ttft_steady_p95_s": replay_metrics.get("ttft_steady_p95_s"),
        "latency_p50_s": replay_metrics.get("latency_p50_s"),
        "latency_p95_s": replay_metrics.get("latency_p95_s"),
        "latency_mean_s": replay_metrics.get("latency_mean_s"),
        "latency_cold_p50_s": replay_metrics.get("latency_cold_p50_s"),
        "latency_steady_p50_s": replay_metrics.get("latency_steady_p50_s"),
        "queue_wait_p50_s": replay_metrics.get("queue_wait_p50_s"),
        "queue_wait_p95_s": replay_metrics.get("queue_wait_p95_s"),
        "queue_wait_max_s": replay_metrics.get("queue_wait_max_s"),
        "session_completion_p50_s": replay_metrics.get("session_completion_p50_s"),
        "session_completion_p95_s": replay_metrics.get("session_completion_p95_s"),
        "session_completion_mean_s": replay_metrics.get("session_completion_mean_s"),
        "cached_tokens": server_metrics.get("cached_tokens"),
        "new_tokens": server_metrics.get("new_tokens"),
        "hit_rate": server_metrics.get("hit_rate"),
        "kv_occupancy_mean": server_metrics.get("kv_occupancy_mean"),
        "kv_occupancy_max": server_metrics.get("kv_occupancy_max"),
        "kv_used_tokens_max": server_metrics.get("kv_used_tokens_max"),
        "server_running_req_max": server_metrics.get("server_running_req_max"),
        "server_queue_req_max": server_metrics.get("server_queue_req_max"),
        "server_warnings": server_metrics.get("server_warnings"),
        "notes": notes,
        "policy_mode": spec.policy_mode,
        "admission_limit": spec.admission_limit,
        "age_cap_s": spec.age_cap_s,
        "recent_window": spec.recent_window,
        "total_admissions": replay_metrics.get("total_admissions"),
        "age_cap_admissions": replay_metrics.get("age_cap_admissions"),
        "session_hit_admissions": replay_metrics.get("session_hit_admissions"),
        "group_hit_admissions": replay_metrics.get("group_hit_admissions"),
        "cold_admissions": replay_metrics.get("cold_admissions"),
    }
    return {key: row[key] for key in STAGE3_ROW_KEYS}


class Stage3Runner(Stage2ServerRunner):
    """Reuses pinned SGLang v0.1.5 process isolation for Stage 3 admission policies."""

    def log_path_for(self, run_id: str, phase: str) -> Path:
        suffix = "warmup" if phase == "warmup" else "server"
        return self.logs / f"{run_id}.{suffix}.log"

    def run_stage3_trial(
        self,
        spec: Stage3Spec,
        machine: MachineInfo,
        trace: AgentTrace,
    ) -> dict:
        launch_spec = spec.as_stage2_launch_spec()
        # Override log naming cleanly by passing a thin proxy object with spec.run_id
        class _LogProxy:
            def __init__(self, inner: Stage2Spec, rid: str):
                self._inner = inner
                self.run_id = rid
            def __getattr__(self, item):
                return getattr(self._inner, item)

        proxy_spec = _LogProxy(launch_spec, spec.run_id)
        if self.warmup_per_trial or not self._warmed_once:
            self._run_warmup(proxy_spec)
            self._wait_down(spec.port)
            self._warmed_once = True

        self.phase = "measure"
        self._start(proxy_spec)
        try:
            info = self._wait_ready(proxy_spec)
            if info.get("model_path") != spec.model_path:
                raise RuntimeError(
                    f"server model_path mismatch: {info.get('model_path')} != {spec.model_path}"
                )
            save_path = (
                self.results.parent / "stage3_requests" / f"{spec.run_id}.jsonl"
                if self.save_request_traces
                else None
            )
            replay_metrics, _ = replay_stage3_trace(
                trace,
                base_url=f"http://127.0.0.1:{spec.port}",
                policy_mode=spec.policy_mode,
                admission_limit=spec.admission_limit,
                tool_delay_s=spec.tool_delay_s,
                age_cap_s=spec.age_cap_s,
                recent_window=spec.recent_window,
                request_timeout_s=self.request_timeout,
                save_records_path=save_path,
            )
        finally:
            self._stop()
            self._wait_down(spec.port)

        server_metrics = parse_stage2_server_log(self.log_path(proxy_spec).read_bytes())
        trace_summary = {
            "prefix_match_verified": trace.prefix_match_verified,
            "prefix_tokens_actual_mean": trace.prefix_tokens_actual_mean,
            "theoretical_shared_tokens": trace.theoretical_shared_tokens,
            "theoretical_prompt_tokens": trace.theoretical_prompt_tokens,
            "theoretical_hit_rate": trace.theoretical_hit_rate,
        }
        return build_stage3_row(spec, machine, trace_summary, replay_metrics, server_metrics)


def _existing_run_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["run_id"])
    return ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 3 four-way controlled evaluation and age-cap ablation."
    )
    parser.add_argument("--sglang-home", type=Path, default=ROOT / "third_party" / "sglang")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--suite", choices=("smoke", "full"), default="full")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "raw" / "stage3.jsonl")
    parser.add_argument("--ready-timeout", type=int, default=600)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    home = args.sglang_home if args.sglang_home.is_absolute() else ROOT / args.sglang_home
    results = args.results if args.results.is_absolute() else ROOT / args.results

    try:
        machine = probe_machine(home, args.model_path, dry_run=args.dry_run)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1

    specs = build_stage3_matrix(
        model_path=args.model_path,
        port=args.port,
        repeats=args.repeats,
        suite=args.suite,
        python=sys.executable,
    )
    print(f"stage 3 trials: {len(specs)} (suite={args.suite}, repeats={args.repeats}, commit={PIN_COMMIT[:8]})")

    if args.dry_run:
        for s in specs:
            print(
                f"trial: {s.run_id:48s} policy={s.policy_mode:10s} "
                f"cap={str(s.age_cap_s):4s} mem={s.mem_fraction_static:.2f} trace={s.trace_id}"
            )
        print("dry-run: no server launched and no result row written.")
        return 0

    existing = _existing_run_ids(results) if args.skip_existing else set()
    tokenizer_encode = load_tokenizer_encode(args.model_path)
    trace_cache: dict[str, AgentTrace] = {}
    runner = Stage3Runner(
        home,
        results,
        ready_timeout=args.ready_timeout,
        request_timeout=args.request_timeout,
        warmup_per_trial=False,
    )

    for spec in specs:
        if spec.run_id in existing:
            print(f"[skip] {spec.run_id} already recorded", flush=True)
            continue

        trace = trace_cache.get(spec.trace_id)
        if trace is None:
            trace = generate_agent_trace(
                tokenizer_encode=tokenizer_encode,
                prefix_tokens=spec.prefix_tokens,
                turns=spec.turns,
                num_sessions=spec.num_sessions,
                num_prefix_groups=spec.num_prefix_groups,
                turn_prompt_tokens=spec.turn_prompt_tokens,
                turn_tool_tokens=spec.turn_tool_tokens,
                output_tokens=spec.output_tokens,
                arrival_rate_rps=spec.arrival_rate_rps,
                seed=spec.seed,
                context_len=args.context_len,
            )
            trace_cache[spec.trace_id] = trace

        print(f"[run] {spec.run_id}", flush=True)
        row = runner.run_stage3_trial(spec, machine, trace)
        print(
            f"  -> kv={row['max_total_num_token']} ttft50={row['ttft_p50_s']} "
            f"ttft95={row['ttft_p95_s']} qmax={row['queue_wait_max_s']} "
            f"hit={row['hit_rate']} rps={row['requests_per_s']} "
            f"age_adm={row['age_cap_admissions']} err={row['error_count']}",
            flush=True,
        )
        append_jsonl(results, [row])
        existing.add(spec.run_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())
