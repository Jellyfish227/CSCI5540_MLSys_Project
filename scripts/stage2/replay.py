"""Async agent-workload replay harness for pinned SGLang v0.1.5.

Enforces per-session turn dependencies with simulated intervening tool delays,
dispatches ready turns through a matched FCFS client concurrency queue, and
streams NUL-delimited JSON responses from SGLang's `/generate` endpoint to
measure true TTFT and request latency from request eligibility.
"""

from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import requests

from scripts.stage2.common import mean, percentile
from scripts.stage2.traces import AgentTrace, SessionTrace, TurnSpec


@dataclass(frozen=True)
class RequestRecord:
    session_id: int
    prefix_group: int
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
    completion_tokens_expected: int
    completion_tokens_reported: int | None
    output_ok: bool
    timed_out: bool
    error: str | None


def stream_sglang_generate(
    *,
    base_url: str,
    prompt: str,
    max_new_tokens: int,
    timeout_s: float = 300.0,
) -> dict:
    """Call pinned SGLang v0.1.5 POST /generate with stream=True.

    SGLang v0.1.5 (`server.py`) streams chunks terminated by NUL (`\\0`):
    `json.dumps(out) + "\\0"`. With `--stream-interval 1`, the first chunk
    arrives immediately after prefill produces token 1.
    """
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t_first: float | None = None
    last_obj: dict | None = None
    buf = bytearray()

    # Bypass any HTTP(S) proxy for localhost traffic.
    with requests.post(
        f"{base_url.rstrip('/')}/generate",
        json=payload,
        stream=True,
        timeout=(30.0, timeout_s),
        proxies={"http": None, "https": None},
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=None):
            if not chunk:
                continue
            buf.extend(chunk)
            while True:
                nul_idx = buf.find(b"\x00")
                if nul_idx == -1:
                    break
                raw_msg = bytes(buf[:nul_idx])
                del buf[: nul_idx + 1]
                if not raw_msg.strip():
                    continue
                if t_first is None:
                    t_first = time.perf_counter()
                last_obj = json.loads(raw_msg.decode("utf-8"))

        # Fallback if a mock or non-NUL server returned a single JSON object.
        if last_obj is None and buf.strip():
            t_first = t_first or time.perf_counter()
            last_obj = json.loads(bytes(buf).decode("utf-8"))

    t_done = time.perf_counter()
    if last_obj is None:
        raise RuntimeError("empty response from /generate")

    meta = last_obj.get("meta_info") or {}
    return {
        "t_first_token": t_first if t_first is not None else t_done,
        "t_done": t_done,
        "text": last_obj.get("text", ""),
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
    }


def _check_output_valid(
    text: str,
    prompt_tokens_reported: int | None,
    completion_tokens_reported: int | None,
    expected_new_tokens: int,
) -> bool:
    if not isinstance(text, str) or len(text) == 0:
        return False
    if completion_tokens_reported is not None:
        if expected_new_tokens > 0 and completion_tokens_reported != expected_new_tokens:
            return False
    if prompt_tokens_reported is not None and prompt_tokens_reported <= 0:
        return False
    return True


async def _replay_async(
    trace: AgentTrace,
    *,
    base_url: str,
    concurrency: int,
    tool_delay_s: float,
    request_timeout_s: float,
    request_fn: Callable[..., dict],
) -> tuple[list[RequestRecord], list[float], float]:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if tool_delay_s < 0:
        raise ValueError("tool_delay_s must be >= 0")

    loop = asyncio.get_running_loop()
    ready_queue: asyncio.Queue[tuple[TurnSpec, float, asyncio.Future] | None] = asyncio.Queue()
    records: list[RequestRecord] = []
    session_completions: list[float] = []

    executor = ThreadPoolExecutor(max_workers=concurrency)

    async def worker() -> None:
        while True:
            item = await ready_queue.get()
            if item is None:
                ready_queue.task_done()
                return
            turn, t_eligible, fut = item
            t_admit = time.perf_counter()
            queue_wait_s = max(0.0, t_admit - t_eligible)
            try:
                res = await loop.run_in_executor(
                    executor,
                    lambda: request_fn(
                        base_url=base_url,
                        prompt=turn.prompt,
                        max_new_tokens=turn.max_new_tokens,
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
                    t_eligible=t_eligible,
                    t_admit=t_admit,
                    t_first_token=t_first,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=max(0.0, t_first - t_eligible),
                    latency_s=max(0.0, t_done - t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=prompt_tok,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=comp_tok,
                    output_ok=output_ok,
                    timed_out=False,
                    error=None,
                )
            except requests.Timeout as exc:
                t_done = time.perf_counter()
                rec = RequestRecord(
                    session_id=turn.session_id,
                    prefix_group=turn.prefix_group,
                    turn_index=turn.turn_index,
                    t_eligible=t_eligible,
                    t_admit=t_admit,
                    t_first_token=None,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=None,
                    latency_s=max(0.0, t_done - t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=None,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=None,
                    output_ok=False,
                    timed_out=True,
                    error=f"timeout: {exc}",
                )
            except Exception as exc:
                t_done = time.perf_counter()
                rec = RequestRecord(
                    session_id=turn.session_id,
                    prefix_group=turn.prefix_group,
                    turn_index=turn.turn_index,
                    t_eligible=t_eligible,
                    t_admit=t_admit,
                    t_first_token=None,
                    t_done=t_done,
                    queue_wait_s=queue_wait_s,
                    ttft_s=None,
                    latency_s=max(0.0, t_done - t_eligible),
                    prompt_tokens_expected=len(turn.prompt_token_ids),
                    prompt_tokens_reported=None,
                    completion_tokens_expected=turn.max_new_tokens,
                    completion_tokens_reported=None,
                    output_ok=False,
                    timed_out=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            records.append(rec)
            if not fut.done():
                fut.set_result(rec)
            ready_queue.task_done()

    async def run_session(session: SessionTrace, t_run_start: float) -> None:
        if session.start_offset_s > 0:
            await asyncio.sleep(session.start_offset_s)
        t_session_start = time.perf_counter()
        last_rec: RequestRecord | None = None
        for idx, turn in enumerate(session.turns):
            if idx > 0 and tool_delay_s > 0:
                await asyncio.sleep(tool_delay_s)
            t_eligible = time.perf_counter()
            fut: asyncio.Future = loop.create_future()
            await ready_queue.put((turn, t_eligible, fut))
            last_rec = await fut
            if last_rec.error is not None:
                # Stop this session if a turn errored so dependent turns do not fire.
                return
        if last_rec is not None:
            session_completions.append(max(0.0, last_rec.t_done - t_session_start))

    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    t_wall_start = time.perf_counter()
    try:
        session_tasks = [
            asyncio.create_task(run_session(session, t_wall_start))
            for session in trace.sessions
        ]
        await asyncio.gather(*session_tasks)
        await ready_queue.join()
    finally:
        for _ in range(concurrency):
            await ready_queue.put(None)
        await asyncio.gather(*workers)
        executor.shutdown(wait=True)

    wall_time_s = max(1e-9, time.perf_counter() - t_wall_start)
    return records, session_completions, wall_time_s


def summarize_replay(
    records: list[RequestRecord],
    session_completions: list[float],
    wall_time_s: float,
    total_expected_requests: int,
) -> dict:
    ok_recs = [r for r in records if r.error is None]
    cold_recs = [r for r in ok_recs if r.turn_index == 0]
    steady_recs = [r for r in ok_recs if r.turn_index > 0]

    ttfts = [r.ttft_s for r in ok_recs if r.ttft_s is not None]
    cold_ttfts = [r.ttft_s for r in cold_recs if r.ttft_s is not None]
    steady_ttfts = [r.ttft_s for r in steady_recs if r.ttft_s is not None]

    latencies = [r.latency_s for r in ok_recs]
    cold_latencies = [r.latency_s for r in cold_recs]
    steady_latencies = [r.latency_s for r in steady_recs]

    queue_waits = [r.queue_wait_s for r in records]
    output_tokens_total = sum(
        (
            r.completion_tokens_reported
            if r.completion_tokens_reported is not None
            else r.completion_tokens_expected
        )
        for r in ok_recs
    )
    error_count = sum(1 for r in records if r.error is not None)
    timeout_count = sum(1 for r in records if r.timed_out)
    output_check_failures = sum(1 for r in ok_recs if not r.output_ok)

    return {
        "total_requests": total_expected_requests,
        "completed_requests": len(ok_recs),
        "error_count": error_count,
        "timeout_count": timeout_count,
        "output_check_failures": output_check_failures,
        "wall_time_s": wall_time_s,
        "requests_per_s": len(ok_recs) / wall_time_s if wall_time_s > 0 else None,
        "output_tokens_total": output_tokens_total,
        "output_tokens_per_s": (
            output_tokens_total / wall_time_s if wall_time_s > 0 else None
        ),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_mean_s": mean(ttfts),
        "ttft_cold_p50_s": percentile(cold_ttfts, 50),
        "ttft_cold_p95_s": percentile(cold_ttfts, 95),
        "ttft_steady_p50_s": percentile(steady_ttfts, 50),
        "ttft_steady_p95_s": percentile(steady_ttfts, 95),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "latency_mean_s": mean(latencies),
        "latency_cold_p50_s": percentile(cold_latencies, 50),
        "latency_steady_p50_s": percentile(steady_latencies, 50),
        "queue_wait_p50_s": percentile(queue_waits, 50),
        "queue_wait_p95_s": percentile(queue_waits, 95),
        "queue_wait_max_s": max(queue_waits) if queue_waits else None,
        "session_completion_p50_s": percentile(session_completions, 50),
        "session_completion_p95_s": percentile(session_completions, 95),
        "session_completion_mean_s": mean(session_completions),
    }


def replay_agent_trace(
    trace: AgentTrace,
    *,
    base_url: str,
    concurrency: int,
    tool_delay_s: float,
    request_timeout_s: float = 300.0,
    request_fn: Callable[..., dict] = stream_sglang_generate,
    save_records_path: Path | None = None,
) -> tuple[dict, list[RequestRecord]]:
    """Run an agent trace synchronously (wrapping the asyncio replay loop)."""
    records, session_completions, wall_time_s = asyncio.run(
        _replay_async(
            trace,
            base_url=base_url,
            concurrency=concurrency,
            tool_delay_s=tool_delay_s,
            request_timeout_s=request_timeout_s,
            request_fn=request_fn,
        )
    )
    total_expected = sum(len(s.turns) for s in trace.sessions)
    metrics = summarize_replay(records, session_completions, wall_time_s, total_expected)
    if save_records_path is not None:
        save_records_path.parent.mkdir(parents=True, exist_ok=True)
        with save_records_path.open("w", encoding="utf-8") as fout:
            for rec in records:
                fout.write(json.dumps(asdict(rec), ensure_ascii=True) + "\n")
    return metrics, records
