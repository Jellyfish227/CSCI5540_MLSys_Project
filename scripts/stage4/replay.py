"""Async agent replay engine and pluggable front-end admission policies for Stage 4 (Qwen3.5-9B).

Supports:
- `direct`: unthrottled submission directly to SGLang.
- `fcfs`: matched concurrency ceiling FIFO queue.
- `prefix_age`: Track A's depth-blind age-capped prefix-affinity admission.
- `hybrid_value_age`: Track B's Depth/FLOP-Weighted Age-Capped Hybrid Controller
  that accounts for MambaRadixCache's O(1) slot cost vs O(L) FLOP savings asymmetry.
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

from scripts.stage4.common import mean, percentile, stream_generate_ids
from scripts.stage4.traces import HybridAgentTrace, SessionTrace, TurnSpec


@dataclass(frozen=True)
class RequestRecord:
    session_id: int
    prefix_group: int
    session_class: str
    turn_index: int
    t_eligible: float
    t_admit: float
    t_first_token: float | None
    t_done: float
    queue_wait_s: float
    ttft_s: float | None
    latency_s: float
    prompt_tokens_expected: int
    prompt_tokens_reported: int | None
    cached_tokens_reported: int | None
    completion_tokens_expected: int
    completion_tokens_reported: int | None
    output_ok: bool
    timed_out: bool
    error: str | None


@dataclass
class PendingTurn:
    turn: TurnSpec
    t_eligible: float
    seq_no: int
    future: asyncio.Future


class AdmissionPolicy:
    name: str = "base"

    def __init__(self) -> None:
        self.total_admissions = 0
        self.age_cap_admissions = 0
        self.session_hit_admissions = 0
        self.group_hit_admissions = 0
        self.deep_priority_admissions = 0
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
            "deep_priority_admissions": self.deep_priority_admissions,
            "cold_admissions": self.cold_admissions,
        }


class FCFSAdmissionPolicy(AdmissionPolicy):
    name = "fcfs"

    def select_index(self, ready: list[PendingTurn], now: float) -> int:
        idx = min(range(len(ready)), key=lambda i: (ready[i].t_eligible, ready[i].seq_no))
        self.total_admissions += 1
        self.cold_admissions += 1
        return idx


class PrefixAgeAdmissionPolicy(AdmissionPolicy):
    """Track A's depth-blind age-capped prefix-affinity policy (baseline comparison)."""

    name = "prefix_age"

    def __init__(self, *, age_cap_s: float | None = 8.0, recent_window: int = 8) -> None:
        super().__init__()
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
        if self.age_cap_s is not None:
            overdue = [i for i, x in enumerate(ready) if (now - x.t_eligible) >= self.age_cap_s]
            if overdue:
                self.age_cap_admissions += 1
                return min(overdue, key=lambda i: (ready[i].t_eligible, ready[i].seq_no))

        s_hits = [i for i, x in enumerate(ready) if x.turn.session_id in self._recent_sessions]
        if s_hits:
            self.session_hit_admissions += 1
            return max(
                s_hits,
                key=lambda i: (
                    self._recent_sessions[ready[i].turn.session_id],
                    ready[i].turn.turn_index,
                    -ready[i].t_eligible,
                ),
            )
        g_hits = [i for i, x in enumerate(ready) if x.turn.prefix_group in self._recent_groups]
        if g_hits:
            self.group_hit_admissions += 1
            return max(
                g_hits,
                key=lambda i: (self._recent_groups[ready[i].turn.prefix_group], -ready[i].t_eligible),
            )
        self.cold_admissions += 1
        return min(range(len(ready)), key=lambda i: (ready[i].t_eligible, ready[i].seq_no))


class HybridValueAgeAdmissionPolicy(AdmissionPolicy):
    """Stage 4C Depth/FLOP-Weighted Age-Capped Hybrid Controller.

    Exploits MambaRadixCache's O(1) slot cost vs O(L) FLOP savings asymmetry:
    - Tier 0 (Starvation Guard): any turn waiting >= `age_cap_s` is admitted immediately (FIFO).
    - Tier 1 (Hot Mamba-Slot Locality, Value-Weighted): ready turns matching a recently
      completed session or prefix group are admitted first, ranked by estimated prefix
      compute savings (`len(prompt_token_ids)` when `depth_weighting=True`) so expensive
      16K–32K agent continuations renew their Mamba checkpoints ahead of 1K shallow requests.
    - Tier 2 (Depth-Gated Cold Batching): when no hot match is ready, if `depth_weighting`
      is enabled, admit deeper multi-turn sessions first (draining high-FLOP cohorts cleanly
      without interleaving shallow noise bursts that would evict their Mamba slots).
    """

    name = "hybrid_value_age"

    def __init__(
        self,
        *,
        age_cap_s: float | None = 8.0,
        recent_window: int = 8,
        depth_weighting: bool = True,
        min_deep_tokens: int = 4096,
    ) -> None:
        super().__init__()
        self.age_cap_s = age_cap_s
        self.recent_window = recent_window
        self.depth_weighting = depth_weighting
        self.min_deep_tokens = min_deep_tokens
        self._recent_sessions: OrderedDict[int, tuple[float, int]] = OrderedDict()
        self._recent_groups: OrderedDict[int, tuple[float, int]] = OrderedDict()

    def on_request_complete(self, turn: TurnSpec, now: float, ok: bool) -> None:
        if not ok:
            return
        plen = len(turn.prompt_token_ids)
        self._recent_sessions[turn.session_id] = (now, plen)
        self._recent_sessions.move_to_end(turn.session_id)
        while len(self._recent_sessions) > self.recent_window:
            self._recent_sessions.popitem(last=False)

        self._recent_groups[turn.prefix_group] = (now, plen)
        self._recent_groups.move_to_end(turn.prefix_group)
        while len(self._recent_groups) > self.recent_window:
            self._recent_groups.popitem(last=False)

    def select_index(self, ready: list[PendingTurn], now: float) -> int:
        self.total_admissions += 1

        # Tier 0: bounded starvation guard
        if self.age_cap_s is not None:
            overdue = [i for i, x in enumerate(ready) if (now - x.t_eligible) >= self.age_cap_s]
            if overdue:
                self.age_cap_admissions += 1
                return min(overdue, key=lambda i: (ready[i].t_eligible, ready[i].seq_no))

        # Tier 1A: Hot session match — prioritize highest FLOP-per-slot savings (prefix depth)
        s_hits = [i for i, x in enumerate(ready) if x.turn.session_id in self._recent_sessions]
        if s_hits:
            self.session_hit_admissions += 1
            if self.depth_weighting:
                return max(
                    s_hits,
                    key=lambda i: (
                        len(ready[i].turn.prompt_token_ids) // 1024,
                        self._recent_sessions[ready[i].turn.session_id][0],
                        ready[i].turn.turn_index,
                        -ready[i].t_eligible,
                    ),
                )
            return max(
                s_hits,
                key=lambda i: (
                    self._recent_sessions[ready[i].turn.session_id][0],
                    ready[i].turn.turn_index,
                    -ready[i].t_eligible,
                ),
            )

        # Tier 1B: Hot prefix-group match — value-weighted by shared prefix depth
        g_hits = [i for i, x in enumerate(ready) if x.turn.prefix_group in self._recent_groups]
        if g_hits:
            self.group_hit_admissions += 1
            if self.depth_weighting:
                return max(
                    g_hits,
                    key=lambda i: (
                        len(ready[i].turn.prompt_token_ids) // 1024,
                        self._recent_groups[ready[i].turn.prefix_group][0],
                        -ready[i].t_eligible,
                    ),
                )
            return max(
                g_hits,
                key=lambda i: (self._recent_groups[ready[i].turn.prefix_group][0], -ready[i].t_eligible),
            )

        # Tier 2: Cold admission — protect deep multi-turn agents from shallow noise bursts
        if self.depth_weighting:
            deep_ready = [
                i
                for i, x in enumerate(ready)
                if len(x.turn.prompt_token_ids) >= self.min_deep_tokens
            ]
            if deep_ready:
                self.deep_priority_admissions += 1
                # Prefer continuing deeper turns (already invested compute), then oldest deep arrival
                return max(
                    deep_ready,
                    key=lambda i: (
                        ready[i].turn.turn_index,
                        len(ready[i].turn.prompt_token_ids) // 1024,
                        -ready[i].t_eligible,
                    ),
                )

        self.cold_admissions += 1
        return min(range(len(ready)), key=lambda i: (ready[i].t_eligible, ready[i].seq_no))


def _check_output_ok(comp_reported: int | None, expected_new: int, prompt_reported: int | None) -> bool:
    if prompt_reported is not None and prompt_reported <= 0:
        return False
    if comp_reported is not None and expected_new > 0 and comp_reported != expected_new:
        return False
    return True


async def _replay_async(
    trace: HybridAgentTrace,
    *,
    base_url: str,
    policy_mode: str,
    admission_limit: int,
    age_cap_s: float | None,
    recent_window: int,
    depth_weighting: bool,
    request_timeout_s: float,
    request_fn: Callable[..., dict],
) -> tuple[list[RequestRecord], list[float], float, dict]:
    if policy_mode not in ("direct", "fcfs", "prefix_age", "hybrid_value_age"):
        raise ValueError(f"Unsupported policy_mode: {policy_mode}")

    loop = asyncio.get_running_loop()
    records: list[RequestRecord] = []
    session_completions: list[float] = []

    if policy_mode == "direct":
        effective_workers = max(1, len(trace.sessions))
        policy: AdmissionPolicy = FCFSAdmissionPolicy()
    elif policy_mode == "fcfs":
        effective_workers = admission_limit
        policy = FCFSAdmissionPolicy()
    elif policy_mode == "prefix_age":
        effective_workers = admission_limit
        policy = PrefixAgeAdmissionPolicy(age_cap_s=age_cap_s, recent_window=recent_window)
    else:
        effective_workers = admission_limit
        policy = HybridValueAgeAdmissionPolicy(
            age_cap_s=age_cap_s,
            recent_window=recent_window,
            depth_weighting=depth_weighting,
        )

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
                        input_ids=t.prompt_token_ids,
                        max_new_tokens=t.max_new_tokens,
                        timeout_s=request_timeout_s,
                    ),
                )
                t_first = float(res["t_first_token"])
                t_done = float(res["t_done"])
                ptok = res.get("prompt_tokens")
                ctok = res.get("cached_tokens")
                comp = res.get("completion_tokens")
                rec = RequestRecord(
                    session_id=turn.session_id,
                    prefix_group=turn.prefix_group,
                    session_class=turn.session_class,
                    turn_index=turn.turn_index,
                    t_eligible=item.t_eligible,
                    t_admit=t_admit,
                    t_first_token=t_first,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=max(0.0, t_first - item.t_eligible),
                    latency_s=max(0.0, t_done - item.t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=ptok,
                    cached_tokens_reported=ctok,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=comp,
                    output_ok=_check_output_ok(comp, turn.max_new_tokens, ptok),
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
                    session_class=turn.session_class,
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
                    cached_tokens_reported=None,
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
                    session_class=turn.session_class,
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
                    cached_tokens_reported=None,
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
            if idx > 0 and session.tool_delay_s > 0:
                await asyncio.sleep(session.tool_delay_s)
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


def _subset_metrics(recs: list[RequestRecord], prefix: str) -> dict:
    ok = [r for r in recs if r.error is None]
    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    qwaits = [r.queue_wait_s for r in recs]
    ptoks = sum((r.prompt_tokens_reported or r.prompt_tokens_expected) for r in ok)
    ctoks = sum((r.cached_tokens_reported or 0) for r in ok)
    return {
        f"{prefix}_count": len(ok),
        f"{prefix}_ttft_p50_s": percentile(ttfts, 50),
        f"{prefix}_ttft_p95_s": percentile(ttfts, 95),
        f"{prefix}_ttft_mean_s": mean(ttfts),
        f"{prefix}_queue_wait_max_s": max(qwaits) if qwaits else None,
        f"{prefix}_hit_rate": (ctoks / ptoks) if ptoks > 0 else None,
    }


def summarize_stage4_replay(
    records: list[RequestRecord],
    session_completions: list[float],
    wall_time_s: float,
    total_expected_requests: int,
) -> dict:
    ok = [r for r in records if r.error is None]
    cold = [r for r in ok if r.turn_index == 0]
    steady = [r for r in ok if r.turn_index > 0]

    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    cold_ttfts = [r.ttft_s for r in cold if r.ttft_s is not None]
    steady_ttfts = [r.ttft_s for r in steady if r.ttft_s is not None]
    lats = [r.latency_s for r in ok]
    qwaits = [r.queue_wait_s for r in records]

    prompt_total = sum((r.prompt_tokens_reported or r.prompt_tokens_expected) for r in ok)
    cached_total = sum((r.cached_tokens_reported or 0) for r in ok)
    out_total = sum(
        (r.completion_tokens_reported if r.completion_tokens_reported is not None else r.completion_tokens_expected)
        for r in ok
    )

    summary = {
        "total_requests": total_expected_requests,
        "completed_requests": len(ok),
        "error_count": sum(1 for r in records if r.error is not None),
        "timeout_count": sum(1 for r in records if r.timed_out),
        "output_check_failures": sum(1 for r in ok if not r.output_ok),
        "wall_time_s": wall_time_s,
        "requests_per_s": len(ok) / wall_time_s if wall_time_s > 0 else None,
        "output_tokens_total": out_total,
        "output_tokens_per_s": out_total / wall_time_s if wall_time_s > 0 else None,
        "prompt_tokens_total": prompt_total,
        "cached_tokens_total": cached_total,
        "hit_rate": (cached_total / prompt_total) if prompt_total > 0 else None,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_mean_s": mean(ttfts),
        "ttft_cold_p50_s": percentile(cold_ttfts, 50),
        "ttft_steady_p50_s": percentile(steady_ttfts, 50),
        "ttft_steady_p95_s": percentile(steady_ttfts, 95),
        "latency_p50_s": percentile(lats, 50),
        "latency_p95_s": percentile(lats, 95),
        "queue_wait_p50_s": percentile(qwaits, 50),
        "queue_wait_p95_s": percentile(qwaits, 95),
        "queue_wait_max_s": max(qwaits) if qwaits else None,
        "session_completion_p50_s": percentile(session_completions, 50),
        "session_completion_p95_s": percentile(session_completions, 95),
    }

    # Class-segmented stats for mixed-depth workloads (deep vs shallow)
    deep_recs = [r for r in records if r.session_class == "deep"]
    shallow_recs = [r for r in records if r.session_class == "shallow"]
    if deep_recs:
        summary.update(_subset_metrics(deep_recs, "deep"))
    if shallow_recs:
        summary.update(_subset_metrics(shallow_recs, "shallow"))
    return summary


def replay_stage4_trace(
    trace: HybridAgentTrace,
    *,
    base_url: str,
    policy_mode: str = "fcfs",
    admission_limit: int = 8,
    age_cap_s: float | None = 8.0,
    recent_window: int = 8,
    depth_weighting: bool = True,
    request_timeout_s: float = 180.0,
    request_fn: Callable[..., dict] = stream_generate_ids,
    save_records_path: Path | None = None,
) -> tuple[dict, list[RequestRecord]]:
    records, session_completions, wall_time_s, pstats = asyncio.run(
        _replay_async(
            trace,
            base_url=base_url,
            policy_mode=policy_mode,
            admission_limit=admission_limit,
            age_cap_s=age_cap_s,
            recent_window=recent_window,
            depth_weighting=depth_weighting,
            request_timeout_s=request_timeout_s,
            request_fn=request_fn,
        )
    )
    total_expected = sum(len(s.turns) for s in trace.sessions)
    metrics = summarize_stage4_replay(records, session_completions, wall_time_s, total_expected)
    metrics.update(pstats)
    if save_records_path is not None:
        save_records_path.parent.mkdir(parents=True, exist_ok=True)
        with save_records_path.open("w", encoding="utf-8") as fout:
            for rec in records:
                fout.write(json.dumps(asdict(rec), ensure_ascii=True) + "\n")
    return metrics, records
