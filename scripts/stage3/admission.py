"""Front-end admission policies and async replay loop for Stage 3.

No changes are made to SGLang's radix cache, attention kernels, or serving
engine. All policies run purely in the Python client/front-end admission layer
against the same pinned SGLang v0.1.5 `/generate` streaming endpoint:

- `direct`: submits each eligible turn immediately to SGLang's stock `lpm`
  scheduler without front-end concurrency holding (stock baseline).
- `fcfs`: matched FIFO front-end admission queue up to `admission_limit`
  in-flight requests (isolates proxy/queueing effects).
- `prefix_age`: age-capped prefix-aware admission heuristic over ready requests
  using recent completions as a residency estimate (no future requests; strict
  per-session turn order; starvation bounded by `age_cap_s`).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import requests

from scripts.stage2.replay import (
    RequestRecord,
    _check_output_valid,
    stream_sglang_generate,
    summarize_replay,
)
from scripts.stage2.traces import AgentTrace, SessionTrace, TurnSpec


@dataclass
class PendingTurn:
    turn: TurnSpec
    t_eligible: float
    seq_no: int
    future: asyncio.Future


class AdmissionPolicy:
    """Base interface for front-end admission selection over ready turns."""

    name: str = "base"

    def __init__(self) -> None:
        self.total_admissions = 0
        self.age_cap_admissions = 0
        self.session_hit_admissions = 0
        self.group_hit_admissions = 0
        self.cold_admissions = 0

    def select_index(self, ready: list[PendingTurn], now: float) -> int:
        raise NotImplementedError

    def on_request_complete(self, turn: TurnSpec, now: float, ok: bool) -> None:
        return

    def stats(self) -> dict:
        return {
            "total_admissions": self.total_admissions,
            "age_cap_admissions": self.age_cap_admissions,
            "session_hit_admissions": self.session_hit_admissions,
            "group_hit_admissions": self.group_hit_admissions,
            "cold_admissions": self.cold_admissions,
        }


class FCFSAdmissionPolicy(AdmissionPolicy):
    """Strict first-come-first-served admission over ready turns."""

    name = "fcfs"

    def select_index(self, ready: list[PendingTurn], now: float) -> int:
        best_idx = min(
            range(len(ready)),
            key=lambda i: (ready[i].t_eligible, ready[i].seq_no),
        )
        self.total_admissions += 1
        self.cold_admissions += 1
        return best_idx


class PrefixAgeAdmissionPolicy(AdmissionPolicy):
    """Age-capped prefix-aware admission using recent completions as residency estimate.

    Design invariants:
    - Operates strictly over currently ready requests (uses no future requests).
    - Preserves per-session turn dependencies (managed by session coroutines).
    - Recent completions in bounded LRU windows (`recent_window`) act solely as
      a client-side residency estimate of what remains hot in SGLang's radix tree.
    - Any ready request waiting >= `age_cap_s` preempts locality preference so
      starvation is bounded.
    """

    name = "prefix_age"

    def __init__(self, *, age_cap_s: float | None = 8.0, recent_window: int = 6) -> None:
        super().__init__()
        if age_cap_s is not None and age_cap_s < 0:
            raise ValueError("age_cap_s must be >= 0 or None")
        if recent_window < 1:
            raise ValueError("recent_window must be >= 1")
        self.age_cap_s = age_cap_s
        self.recent_window = recent_window
        self._recent_sessions: OrderedDict[int, float] = OrderedDict()
        self._recent_groups: OrderedDict[int, float] = OrderedDict()

    def on_request_complete(self, turn: TurnSpec, now: float, ok: bool) -> None:
        if not ok:
            return
        self._recent_sessions[turn.session_id] = now
        self._recent_sessions.move_to_end(turn.session_id)
        while len(self._recent_sessions) > self.recent_window:
            self._recent_sessions.popitem(last=False)

        self._recent_groups[turn.prefix_group] = now
        self._recent_groups.move_to_end(turn.prefix_group)
        while len(self._recent_groups) > self.recent_window:
            self._recent_groups.popitem(last=False)

    def select_index(self, ready: list[PendingTurn], now: float) -> int:
        self.total_admissions += 1

        # 1. Starvation guard: admit the oldest overdue request first.
        if self.age_cap_s is not None:
            overdue = [
                i for i, item in enumerate(ready) if (now - item.t_eligible) >= self.age_cap_s
            ]
            if overdue:
                self.age_cap_admissions += 1
                return min(overdue, key=lambda i: (ready[i].t_eligible, ready[i].seq_no))

        # 2. Tier 2: session match (multi-turn history + shared prefix estimated hot).
        session_matches = [
            i for i, item in enumerate(ready) if item.turn.session_id in self._recent_sessions
        ]
        if session_matches:
            self.session_hit_admissions += 1
            return max(
                session_matches,
                key=lambda i: (
                    self._recent_sessions[ready[i].turn.session_id],
                    ready[i].turn.turn_index,
                    -ready[i].t_eligible,
                ),
            )

        # 3. Tier 1: prefix-group match (cross-session system/tool prefix estimated hot).
        group_matches = [
            i for i, item in enumerate(ready) if item.turn.prefix_group in self._recent_groups
        ]
        if group_matches:
            self.group_hit_admissions += 1
            return max(
                group_matches,
                key=lambda i: (
                    self._recent_groups[ready[i].turn.prefix_group],
                    -ready[i].t_eligible,
                ),
            )

        # 4. Tier 0: cold FCFS fallback.
        self.cold_admissions += 1
        return min(range(len(ready)), key=lambda i: (ready[i].t_eligible, ready[i].seq_no))


async def _replay_with_admission_async(
    trace: AgentTrace,
    *,
    base_url: str,
    policy_mode: str,
    admission_limit: int,
    tool_delay_s: float,
    age_cap_s: float | None,
    recent_window: int,
    request_timeout_s: float,
    request_fn: Callable[..., dict],
) -> tuple[list[RequestRecord], list[float], float, dict]:
    if policy_mode not in ("direct", "fcfs", "prefix_age"):
        raise ValueError(f"unsupported policy_mode: {policy_mode}")
    if admission_limit < 1:
        raise ValueError("admission_limit must be >= 1")

    loop = asyncio.get_running_loop()
    records: list[RequestRecord] = []
    session_completions: list[float] = []

    if policy_mode == "direct":
        effective_workers = max(1, len(trace.sessions))
        policy: AdmissionPolicy = FCFSAdmissionPolicy()
    elif policy_mode == "fcfs":
        effective_workers = admission_limit
        policy = FCFSAdmissionPolicy()
    else:
        effective_workers = admission_limit
        policy = PrefixAgeAdmissionPolicy(age_cap_s=age_cap_s, recent_window=recent_window)

    executor = ThreadPoolExecutor(max_workers=effective_workers)
    ready: list[PendingTurn] = []
    ready_cond = asyncio.Condition()
    all_sessions_done = False
    seq_counter = 0

    async def worker() -> None:
        while True:
            async with ready_cond:
                while not ready and not all_sessions_done:
                    await ready_cond.wait()
                if not ready and all_sessions_done:
                    return
                now = time.perf_counter()
                idx = policy.select_index(ready, now)
                item = ready.pop(idx)

            t_admit = time.perf_counter()
            queue_wait_s = max(0.0, t_admit - item.t_eligible)
            turn = item.turn
            try:
                res = await loop.run_in_executor(
                    executor,
                    lambda t=turn: request_fn(
                        base_url=base_url,
                        prompt=t.prompt,
                        max_new_tokens=t.max_new_tokens,
                        timeout_s=request_timeout_s,
                    ),
                )
                t_first = float(res["t_first_token"])
                t_done = float(res["t_done"])
                prompt_tok = res.get("prompt_tokens")
                comp_tok = res.get("completion_tokens")
                output_ok = _check_output_valid(
                    res.get("text", ""),
                    prompt_tok,
                    comp_tok,
                    turn.max_new_tokens,
                )
                rec = RequestRecord(
                    session_id=turn.session_id,
                    prefix_group=turn.prefix_group,
                    turn_index=turn.turn_index,
                    t_eligible=item.t_eligible,
                    t_admit=t_admit,
                    t_first_token=t_first,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=max(0.0, t_first - item.t_eligible),
                    latency_s=max(0.0, t_done - item.t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=prompt_tok,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=comp_tok,
                    output_ok=output_ok,
                    timed_out=False,
                    error=None,
                )
                async with ready_cond:
                    policy.on_request_complete(turn, t_done, True)
            except requests.Timeout as exc:
                t_done = time.perf_counter()
                rec = RequestRecord(
                    session_id=turn.session_id,
                    prefix_group=turn.prefix_group,
                    turn_index=turn.turn_index,
                    t_eligible=item.t_eligible,
                    t_admit=t_admit,
                    t_first_token=None,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=None,
                    latency_s=max(0.0, t_done - item.t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=None,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=None,
                    output_ok=False,
                    timed_out=True,
                    error=f"timeout: {exc}",
                )
                async with ready_cond:
                    policy.on_request_complete(turn, t_done, False)
            except Exception as exc:
                t_done = time.perf_counter()
                rec = RequestRecord(
                    session_id=turn.session_id,
                    prefix_group=turn.prefix_group,
                    turn_index=turn.turn_index,
                    t_eligible=item.t_eligible,
                    t_admit=t_admit,
                    t_first_token=None,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=None,
                    latency_s=max(0.0, t_done - item.t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=None,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=None,
                    output_ok=False,
                    timed_out=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
                async with ready_cond:
                    policy.on_request_complete(turn, t_done, False)

            records.append(rec)
            if not item.future.done():
                item.future.set_result(rec)

    async def run_session(session: SessionTrace) -> None:
        nonlocal seq_counter
        if session.start_offset_s > 0:
            await asyncio.sleep(session.start_offset_s)
        t_session_start = time.perf_counter()
        last_rec: RequestRecord | None = None
        for idx, turn in enumerate(session.turns):
            if idx > 0 and tool_delay_s > 0:
                await asyncio.sleep(tool_delay_s)
            t_eligible = time.perf_counter()
            fut: asyncio.Future = loop.create_future()
            async with ready_cond:
                seq_counter += 1
                ready.append(PendingTurn(turn=turn, t_eligible=t_eligible, seq_no=seq_counter, future=fut))
                ready_cond.notify(1)
            last_rec = await fut
            if last_rec.error is not None:
                return
        if last_rec is not None:
            session_completions.append(max(0.0, last_rec.t_done - t_session_start))

    workers = [asyncio.create_task(worker()) for _ in range(effective_workers)]
    t_wall_start = time.perf_counter()
    try:
        session_tasks = [asyncio.create_task(run_session(s)) for s in trace.sessions]
        await asyncio.gather(*session_tasks)
    finally:
        async with ready_cond:
            all_sessions_done = True
            ready_cond.notify_all()
        await asyncio.gather(*workers)
        executor.shutdown(wait=True)

    wall_time_s = max(1e-9, time.perf_counter() - t_wall_start)
    return records, session_completions, wall_time_s, policy.stats()


def replay_stage3_trace(
    trace: AgentTrace,
    *,
    base_url: str,
    policy_mode: str,
    admission_limit: int,
    tool_delay_s: float,
    age_cap_s: float | None = 8.0,
    recent_window: int = 6,
    request_timeout_s: float = 60.0,
    request_fn: Callable[..., dict] = stream_sglang_generate,
    save_records_path: Path | None = None,
) -> tuple[dict, list[RequestRecord]]:
    records, session_completions, wall_time_s, policy_stats = asyncio.run(
        _replay_with_admission_async(
            trace,
            base_url=base_url,
            policy_mode=policy_mode,
            admission_limit=admission_limit,
            tool_delay_s=tool_delay_s,
            age_cap_s=age_cap_s,
            recent_window=recent_window,
            request_timeout_s=request_timeout_s,
            request_fn=request_fn,
        )
    )
    total_expected = sum(len(s.turns) for s in trace.sessions)
    metrics = summarize_replay(records, session_completions, wall_time_s, total_expected)
    metrics.update(policy_stats)
    if save_records_path is not None:
        save_records_path.parent.mkdir(parents=True, exist_ok=True)
        with save_records_path.open("w", encoding="utf-8") as fout:
            for rec in records:
                fout.write(json.dumps(asdict(rec), ensure_ascii=True) + "\n")
    return metrics, records
