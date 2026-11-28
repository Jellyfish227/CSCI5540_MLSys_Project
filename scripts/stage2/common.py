"""Stage 2 trial specifications, server log parsing, and JSONL recording.

Stage 2 speaks to the same pinned SGLang v0.1.5 server (commit 501f9444).
It compares prefix reuse off (`--model-mode no-cache`) against prefix reuse on
with the stock `lpm` scheduler, using identical predetermined agent traces,
KV memory budgets (`--mem-fraction-static`), output-length caps, and client
concurrency limits. No new cache manager, kernel, or Stage 3 admission policy
is implemented here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from scripts.stage1.common import (
    MODEL_PATH,
    PIN_COMMIT,
    SGLANG_VERSION,
    MachineInfo,
    pin_reasons,
)

STAGE2_CONDITIONS = ("reuse_on_lpm", "reuse_off")

STAGE2_ROW_KEYS = (
    "run_id",
    "stage",
    "sweep",
    "experiment_name",
    "condition",
    "faithful",
    "adaptation_reasons",
    "git_revision",
    "sglang_version",
    "model_path",
    "model_revision",
    "tokenizer_revision",
    "precision",
    "gpu_name",
    "gpu_memory_gb",
    "server_command",
    "mem_fraction_static",
    "stream_interval",
    "max_total_num_token",
    "max_prefill_num_token",
    "context_len",
    "prefix_tokens_target",
    "prefix_tokens_actual_mean",
    "turns",
    "num_sessions",
    "num_prefix_groups",
    "concurrency",
    "tool_delay_s",
    "arrival_rate_rps",
    "turn_prompt_tokens",
    "turn_tool_tokens",
    "output_tokens",
    "seed",
    "repeat",
    "trace_id",
    "prefix_match_verified",
    "theoretical_shared_tokens",
    "theoretical_prompt_tokens",
    "theoretical_hit_rate",
    "total_requests",
    "completed_requests",
    "error_count",
    "timeout_count",
    "output_check_failures",
    "wall_time_s",
    "requests_per_s",
    "output_tokens_total",
    "output_tokens_per_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "ttft_mean_s",
    "ttft_cold_p50_s",
    "ttft_cold_p95_s",
    "ttft_steady_p50_s",
    "ttft_steady_p95_s",
    "latency_p50_s",
    "latency_p95_s",
    "latency_mean_s",
    "latency_cold_p50_s",
    "latency_steady_p50_s",
    "queue_wait_p50_s",
    "queue_wait_p95_s",
    "queue_wait_max_s",
    "session_completion_p50_s",
    "session_completion_p95_s",
    "session_completion_mean_s",
    "cached_tokens",
    "new_tokens",
    "hit_rate",
    "kv_occupancy_mean",
    "kv_occupancy_max",
    "kv_used_tokens_max",
    "server_running_req_max",
    "server_queue_req_max",
    "server_warnings",
    "notes",
)

_CACHE_RE = re.compile(r"#cached_token:\s*(\d+)\.\s*#new_token:\s*(\d+)\.")
_RANK_CONFIG_RE = re.compile(
    r"Rank\s+\d+:\s*max_total_num_token=(\d+),\s*"
    r"max_prefill_num_token=(\d+),\s*"
    r"context_len=(\d+)"
)
_OCCUPANCY_RE = re.compile(
    r"#running-req:\s*(\d+),\s*#token:\s*(\d+),\s*"
    r"token usage:\s*([0-9]+(?:\.[0-9]+)?),\s*#queue-req:\s*(\d+)"
)


@dataclass(frozen=True)
class Stage2Spec:
    sweep: str
    experiment_name: str
    condition: str
    model_path: str
    port: int
    prefix_tokens: int
    turns: int
    num_sessions: int
    num_prefix_groups: int
    concurrency: int
    tool_delay_s: float
    mem_fraction_static: float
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
        return f"s2-{self.sweep}-{self.experiment_name}-{self.condition}-r{self.repeat}"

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
            condition=self.condition,
            mem_fraction_static=self.mem_fraction_static,
            stream_interval=self.stream_interval,
        )

    @property
    def server_command(self) -> str:
        return " ".join(self.server_argv)


def stage2_server_argv(
    *,
    python: str,
    model_path: str,
    port: int,
    condition: str,
    mem_fraction_static: float,
    stream_interval: int = 1,
) -> tuple[str, ...]:
    if condition not in STAGE2_CONDITIONS:
        raise ValueError(f"unsupported Stage 2 condition: {condition}")
    if not (0.15 <= mem_fraction_static <= 0.95):
        raise ValueError(f"mem_fraction_static out of safe range: {mem_fraction_static}")
    if stream_interval < 1:
        raise ValueError(f"stream_interval must be >= 1, got {stream_interval}")
    argv = [
        python,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--port",
        str(port),
        "--mem-fraction-static",
        f"{mem_fraction_static:.2f}",
        "--stream-interval",
        str(stream_interval),
    ]
    if condition == "reuse_off":
        argv.extend(["--model-mode", "no-cache"])
    return tuple(argv)


def percentile(values: Iterable[float], q: float) -> float | None:
    """Linear-interpolated percentile in [0, 100]; returns None if empty."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def mean(values: Iterable[float]) -> float | None:
    items = [float(v) for v in values]
    if not items:
        return None
    return sum(items) / len(items)


def parse_stage2_server_log(data: bytes) -> dict:
    """Parse cache hits, KV pool config, occupancy stats, and error warnings.

    Units on pinned SGLang v0.1.5 (`model_rpc.py`):
    - `#cached_token` / `#new_token`: prompt tokens per fill batch.
      `hit_rate = sum(cached) / (sum(cached) + sum(new))`.
    - `token usage`: `num_used / max_total_num_token` where
      `num_used = max_total_num_token - (available_size + evictable_size)`.
      This measures active (pinned/running) KV occupancy, NOT evictable cached
      prefix occupancy and NOT proof of eviction on its own.
    """
    text = data.decode("utf-8", errors="replace")

    cache_matches = _CACHE_RE.findall(text)
    if cache_matches:
        cached = sum(int(c) for c, _ in cache_matches)
        new = sum(int(n) for _, n in cache_matches)
        denom = cached + new
        hit_rate = (cached / denom) if denom > 0 else None
    else:
        cached = new = hit_rate = None

    rank_match = _RANK_CONFIG_RE.search(text)
    if rank_match:
        max_total_num_token = int(rank_match.group(1))
        max_prefill_num_token = int(rank_match.group(2))
        context_len = int(rank_match.group(3))
    else:
        max_total_num_token = max_prefill_num_token = context_len = None

    occ_matches = _OCCUPANCY_RE.findall(text)
    if occ_matches:
        running_reqs = [int(m[0]) for m in occ_matches]
        used_tokens = [int(m[1]) for m in occ_matches]
        usages = [float(m[2]) for m in occ_matches]
        queue_reqs = [int(m[3]) for m in occ_matches]
        kv_occ_mean = sum(usages) / len(usages)
        kv_occ_max = max(usages)
        kv_used_max = max(used_tokens)
        running_max = max(running_reqs)
        queue_max = max(queue_reqs)
    else:
        kv_occ_mean = kv_occ_max = kv_used_max = running_max = queue_max = None

    warnings: list[str] = []
    if "OutOfMemoryError" in text or "Prefill out of memory" in text or "Decode out of memory" in text:
        warnings.append("cuda_oom")
    if "KV cache pool leak detected" in text:
        warnings.append("kv_pool_leak")
    if "Exception in ModelRpcClient" in text:
        warnings.append("model_rpc_exception")

    return {
        "max_total_num_token": max_total_num_token,
        "max_prefill_num_token": max_prefill_num_token,
        "context_len": context_len,
        "cached_tokens": cached,
        "new_tokens": new,
        "hit_rate": hit_rate,
        "kv_occupancy_mean": kv_occ_mean,
        "kv_occupancy_max": kv_occ_max,
        "kv_used_tokens_max": kv_used_max,
        "server_running_req_max": running_max,
        "server_queue_req_max": queue_max,
        "server_warnings": warnings,
    }


def assert_same_stage2_pair(on: Stage2Spec, off: Stage2Spec) -> None:
    if on.condition != "reuse_on_lpm" or off.condition != "reuse_off":
        raise ValueError(f"invalid pair conditions: {on.condition}, {off.condition}")
    matched_fields = (
        "sweep",
        "experiment_name",
        "model_path",
        "port",
        "prefix_tokens",
        "turns",
        "num_sessions",
        "num_prefix_groups",
        "concurrency",
        "tool_delay_s",
        "mem_fraction_static",
        "turn_prompt_tokens",
        "turn_tool_tokens",
        "output_tokens",
        "arrival_rate_rps",
        "seed",
        "repeat",
        "stream_interval",
        "trace_id",
    )
    diffs = [f for f in matched_fields if getattr(on, f) != getattr(off, f)]
    if diffs:
        raise ValueError(f"Stage 2 on/off pair mismatch on fields: {', '.join(diffs)}")


def build_stage2_row(
    spec: Stage2Spec,
    machine: MachineInfo,
    trace_summary: dict,
    replay_metrics: dict,
    server_metrics: dict,
) -> dict:
    reasons = pin_reasons(machine, spec.model_path)
    reasons.append("Stage 2 controlled agent workload extension (not a paper Stage 1 row)")
    notes_parts = [
        f"condition={spec.condition}.",
        "Client TTFT and latency are measured from request eligibility and include client queue wait.",
        "cold_start = turn 0; steady_state = turns >= 1 (empty when turns == 1).",
        "Server `token usage` is active non-evictable KV fraction logged every 20 decode steps, not proof of eviction.",
        "Warmup ran in a separate server process; measured server started with an empty radix tree.",
    ]
    if server_metrics.get("server_warnings"):
        notes_parts.append(
            "Server warnings detected: " + ",".join(server_metrics["server_warnings"]) + "."
        )
    if spec.condition == "reuse_off":
        notes_parts.append("RadixCache disabled via --model-mode no-cache; decode KV remains enabled.")
    else:
        notes_parts.append("RadixCache enabled with stock schedule_heuristic=lpm.")

    row = {
        "run_id": spec.run_id,
        "stage": 2,
        "sweep": spec.sweep,
        "experiment_name": spec.experiment_name,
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
        "concurrency": spec.concurrency,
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
        "notes": " ".join(notes_parts),
    }
    return {key: row[key] for key in STAGE2_ROW_KEYS}


def build_stage2_matrix(
    *,
    model_path: str = MODEL_PATH,
    port: int = 30000,
    repeats: int = 3,
    suite: str = "core",
    python: str = "python3",
) -> list[tuple[Stage2Spec, Stage2Spec]]:
    """Build matched (reuse_on_lpm, reuse_off) pairs for Stage 2 sweeps.

    Llama-2-7b-chat-hf has context_len=4096. All configurations stay strictly
    within 4096 tokens (prompt + output); 8K and 16K prefixes are omitted with
    reason documented per Proposal & docs/plan.md.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    # (sweep, name, kwargs)
    configs: list[tuple[str, str, dict]] = []

    if suite == "smoke":
        configs = [
            (
                "smoke",
                "prefix1024_t4_s4_c4",
                dict(
                    prefix_tokens=1024,
                    turns=4,
                    num_sessions=4,
                    num_prefix_groups=1,
                    concurrency=4,
                    tool_delay_s=0.1,
                    mem_fraction_static=0.30,
                    output_tokens=16,
                ),
            ),
        ]
    elif suite in ("core", "full"):
        # Sweep 1: Shared prefix length (single-turn to isolate pure shared prefix)
        for prefix_len in (0, 1024, 2048, 3072):
            configs.append(
                (
                    "prefix_length",
                    f"p{prefix_len}_t1_s16_c16",
                    dict(
                        prefix_tokens=prefix_len,
                        turns=1,
                        num_sessions=16,
                        num_prefix_groups=1,
                        concurrency=16,
                        tool_delay_s=0.0,
                        mem_fraction_static=0.45,
                        output_tokens=32,
                    ),
                )
            )

        # Sweep 2: Agent trajectory growth (turns = 1, 4, 8)
        for turns in (1, 4, 8):
            configs.append(
                (
                    "trajectory_turns",
                    f"p1024_t{turns}_s16_c16",
                    dict(
                        prefix_tokens=1024,
                        turns=turns,
                        num_sessions=16,
                        num_prefix_groups=1,
                        concurrency=16,
                        tool_delay_s=0.2,
                        mem_fraction_static=0.45,
                        output_tokens=32,
                    ),
                )
            )

        # Sweep 3: Concurrency & temporal locality under A10G-like KV budget (~16K tokens)
        for conc in (1, 4, 16, 32):
            configs.append(
                (
                    "concurrency",
                    f"p1024_t4_s32_g8_c{conc}_m026",
                    dict(
                        prefix_tokens=1024,
                        turns=4,
                        num_sessions=32,
                        num_prefix_groups=8,
                        concurrency=conc,
                        tool_delay_s=0.2,
                        mem_fraction_static=0.26,
                        output_tokens=32,
                    ),
                )
            )

        # Sweep 4: Tool delay with staggered session arrivals under tight KV (~12.8K tokens)
        # concurrency=5 keeps active reuse_off footprint (<=9.5K) safely below 12.8K while
        # multi-session working set (~21K) exceeds KV capacity and forces LRU eviction.
        for delay in (0.0, 0.5, 2.0, 5.0):
            delay_tag = str(delay).replace(".", "p")
            configs.append(
                (
                    "tool_delay",
                    f"p1536_t4_s24_g8_c5_r4_d{delay_tag}_m024",
                    dict(
                        prefix_tokens=1536,
                        turns=4,
                        num_sessions=24,
                        num_prefix_groups=8,
                        concurrency=5,
                        tool_delay_s=delay,
                        arrival_rate_rps=4.0,
                        mem_fraction_static=0.24,
                        output_tokens=32,
                    ),
                )
            )

        # Sweep 5: Cache pressure — distinct-prefix working set under tight KV (~12.8K tokens)
        for groups in (1, 4, 12, 24):
            configs.append(
                (
                    "cache_pressure_workset",
                    f"p1536_t4_s24_g{groups}_c5_d0p5_m024",
                    dict(
                        prefix_tokens=1536,
                        turns=4,
                        num_sessions=24,
                        num_prefix_groups=groups,
                        concurrency=5,
                        tool_delay_s=0.5,
                        mem_fraction_static=0.24,
                        output_tokens=32,
                    ),
                )
            )

        # Sweep 6: Cache pressure — KV capacity sweep (~12.8K to ~112K tokens)
        for mem_frac in (0.24, 0.26, 0.35, 0.85):
            mem_tag = f"{int(round(mem_frac * 100)):03d}"
            configs.append(
                (
                    "cache_pressure_capacity",
                    f"p1536_t4_s24_g12_c5_d0p5_m{mem_tag}",
                    dict(
                        prefix_tokens=1536,
                        turns=4,
                        num_sessions=24,
                        num_prefix_groups=12,
                        concurrency=5,
                        tool_delay_s=0.5,
                        mem_fraction_static=mem_frac,
                        output_tokens=32,
                    ),
                )
            )

        if suite == "full":
            # Optional fixed-arrival-rate interaction near saturation
            for rate in (2.0, 4.0, 8.0):
                rate_tag = str(rate).replace(".", "p")
                configs.append(
                    (
                        "arrival_rate",
                        f"p1536_t4_s24_g8_c5_d1p5_r{rate_tag}_m024",
                        dict(
                            prefix_tokens=1536,
                            turns=4,
                            num_sessions=24,
                            num_prefix_groups=8,
                            concurrency=5,
                            tool_delay_s=1.5,
                            arrival_rate_rps=rate,
                            mem_fraction_static=0.24,
                            output_tokens=32,
                        ),
                    )
                )
    else:
        raise ValueError(f"unsupported suite: {suite}")

    pairs: list[tuple[Stage2Spec, Stage2Spec]] = []
    for sweep, name, kwargs in configs:
        for rep in range(1, repeats + 1):
            seed = 42 + (rep - 1)
            on = Stage2Spec(
                sweep=sweep,
                experiment_name=name,
                condition="reuse_on_lpm",
                model_path=model_path,
                port=port,
                seed=seed,
                repeat=rep,
                python=python,
                **kwargs,
            )
            off = Stage2Spec(
                sweep=sweep,
                experiment_name=name,
                condition="reuse_off",
                model_path=model_path,
                port=port,
                seed=seed,
                repeat=rep,
                python=python,
                **kwargs,
            )
            assert_same_stage2_pair(on, off)
            pairs.append((on, off))
    return pairs
