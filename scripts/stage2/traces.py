"""Deterministic multi-turn agent trace generator and exact prefix verifier.

Each agent session belongs to a `prefix_group` that defines fixed system
instructions and JSON tool schemas. Subsequent turns append predetermined
assistant replies and tool observations so replay is bit-for-bit repeatable
across `reuse_off`, `reuse_on_lpm`, and future admission policies.

Every generated trace is verified with the target model's tokenizer to confirm:
1. Exact token-ID prefix match across turns within each session.
2. Exact token-ID prefix match across sessions sharing the same `prefix_group`.
3. Every turn fits strictly inside the model's `context_len`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

_TOOL_WORDS = (
    "query",
    "schema",
    "index",
    "record",
    "filter",
    "status",
    "result",
    "metric",
    "trace",
    "token",
    "cache",
    "route",
    "batch",
    "queue",
    "graph",
    "node",
    "edge",
    "table",
    "field",
    "value",
    "score",
    "limit",
    "retry",
    "check",
    "audit",
    "parse",
    "build",
    "fetch",
    "write",
    "merge",
    "split",
    "count",
    "delta",
    "state",
    "event",
    "timer",
    "epoch",
    "shard",
    "chunk",
    "frame",
)


@dataclass(frozen=True)
class TurnSpec:
    session_id: int
    prefix_group: int
    turn_index: int
    prompt: str
    prompt_token_ids: tuple[int, ...]
    expected_shared_prefix_len: int
    max_new_tokens: int


@dataclass(frozen=True)
class SessionTrace:
    session_id: int
    prefix_group: int
    start_offset_s: float
    turns: tuple[TurnSpec, ...]


@dataclass(frozen=True)
class AgentTrace:
    sessions: tuple[SessionTrace, ...]
    group_prefixes: dict[int, tuple[int, ...]]
    context_len: int
    prefix_match_verified: bool
    prefix_tokens_actual_mean: float
    theoretical_shared_tokens: int
    theoretical_prompt_tokens: int
    theoretical_hit_rate: float


def _encode(tokenizer_encode: Callable[[str], Sequence[int]], text: str) -> list[int]:
    return list(tokenizer_encode(text))


def _build_text_for_target_tokens(
    header: str,
    target_tokens: int,
    rng: random.Random,
    tokenizer_encode: Callable[[str], Sequence[int]],
    *,
    base_prefix_text: str = "",
) -> str:
    """Build deterministic structured text whose token increment matches target_tokens.

    When `base_prefix_text` is non-empty, token length is measured as the exact
    delta `len(encode(base + segment)) - len(encode(base))`, ensuring BPE /
    SentencePiece merges at the boundary are accounted for.
    """
    if target_tokens <= 0:
        return ""

    base_len = len(_encode(tokenizer_encode, base_prefix_text)) if base_prefix_text else 0
    chunks: list[str] = [header]

    def current_len() -> int:
        full = base_prefix_text + "".join(chunks)
        return len(_encode(tokenizer_encode, full)) - base_len

    step = 0
    while current_len() < target_tokens:
        # Add realistic key=value lines in moderate chunks to converge quickly.
        deficit = target_tokens - current_len()
        words_to_add = max(1, min(16, deficit // 2))
        tokens = [
            f"{rng.choice(_TOOL_WORDS)}_{step}_{k}" for k in range(words_to_add)
        ]
        chunks.append(" " + " ".join(tokens))
        step += 1

    # Trim trailing words if we overshot target_tokens.
    text = "".join(chunks)
    if current_len() > target_tokens:
        parts = text.split(" ")
        while len(parts) > 1 and (
            len(_encode(tokenizer_encode, base_prefix_text + " ".join(parts))) - base_len
            > target_tokens
        ):
            parts.pop()
        text = " ".join(parts)

    # End with a clear newline boundary so subsequent concatenation does not
    # merge the final token of this segment with the first token of the next.
    if not text.endswith("\n"):
        text += "\n"
    return text


def _build_shared_prefix(
    group_id: int,
    target_tokens: int,
    rng: random.Random,
    tokenizer_encode: Callable[[str], Sequence[int]],
) -> str:
    if target_tokens <= 0:
        return ""
    header = (
        f"[SYSTEM_AGENT_GROUP_{group_id:03d}]\n"
        f"You are an autonomous diagnostic agent in workflow group {group_id}.\n"
        f"TOOLS: [search_docs, run_sql, inspect_logs, fetch_metrics, verify_patch]\n"
        f"POLICY:"
    )
    return _build_text_for_target_tokens(header, target_tokens, rng, tokenizer_encode)


def _longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _verify_and_measure_trace(
    sessions: list[SessionTrace],
    group_prefixes: dict[int, tuple[int, ...]],
    prefix_tokens_target: int,
    context_len: int,
) -> tuple[bool, float, int, int, float]:
    """Verify exact token-ID prefix invariants and compute theoretical hit rate."""
    # 1. Context limit and within-session monotonic prefix preservation.
    for session in sessions:
        prev_ids: tuple[int, ...] | None = None
        for turn in session.turns:
            if len(turn.prompt_token_ids) + turn.max_new_tokens >= context_len:
                raise ValueError(
                    f"Session {session.session_id} turn {turn.turn_index} exceeds context_len={context_len}: "
                    f"prompt={len(turn.prompt_token_ids)}, max_new={turn.max_new_tokens}"
                )
            if prev_ids is not None:
                if turn.prompt_token_ids[: len(prev_ids)] != prev_ids:
                    lcp = _longest_common_prefix(turn.prompt_token_ids, prev_ids)
                    raise ValueError(
                        f"Exact within-session prefix mismatch for session {session.session_id} "
                        f"turn {turn.turn_index}: prev_len={len(prev_ids)}, lcp={lcp}"
                    )
            prev_ids = turn.prompt_token_ids

    # 2. Cross-session shared prefix preservation within each prefix group.
    actual_prefix_lens: list[int] = []
    for group_id, expected_prefix_ids in group_prefixes.items():
        group_sessions = [s for s in sessions if s.prefix_group == group_id]
        if not group_sessions:
            continue
        if prefix_tokens_target > 0:
            if not expected_prefix_ids:
                raise ValueError(f"Group {group_id} produced empty prefix for target={prefix_tokens_target}")
            for s in group_sessions:
                first_ids = s.turns[0].prompt_token_ids
                if first_ids[: len(expected_prefix_ids)] != expected_prefix_ids:
                    lcp = _longest_common_prefix(first_ids, expected_prefix_ids)
                    raise ValueError(
                        f"Exact cross-session prefix mismatch in group {group_id} "
                        f"session {s.session_id}: expected={len(expected_prefix_ids)}, lcp={lcp}"
                    )
            actual_prefix_lens.append(len(expected_prefix_ids))
        else:
            actual_prefix_lens.append(0)

    # 3. Theoretical optimal prefix reuse across all turns under infinite cache:
    # A prefix trie over all prompt token sequences inserted in turn-major order
    # (exact upper bound when every prompt's prefix is already cached once seen).
    # For clean reporting, compute the infinite-cache trie hit rate in session/turn order.
    seen_prefixes: list[tuple[int, ...]] = []
    total_prompt_tokens = 0
    total_shared_tokens = 0
    max_turns = max((len(s.turns) for s in sessions), default=0)
    for t in range(max_turns):
        for s in sessions:
            if t >= len(s.turns):
                continue
            ids = s.turns[t].prompt_token_ids
            best_match = 0
            for prev in seen_prefixes:
                m = _longest_common_prefix(ids, prev)
                if m > best_match:
                    best_match = m
            # SGLang always leaves at least 1 uncached token for logits
            effective_match = min(best_match, max(0, len(ids) - 1))
            total_shared_tokens += effective_match
            total_prompt_tokens += len(ids)
            seen_prefixes.append(ids)

    mean_prefix = (
        sum(actual_prefix_lens) / len(actual_prefix_lens) if actual_prefix_lens else 0.0
    )
    theo_hit = (
        (total_shared_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
    )
    return True, mean_prefix, total_shared_tokens, total_prompt_tokens, theo_hit


def generate_agent_trace(
    *,
    tokenizer_encode: Callable[[str], Sequence[int]],
    prefix_tokens: int,
    turns: int,
    num_sessions: int,
    num_prefix_groups: int,
    turn_prompt_tokens: int = 64,
    turn_tool_tokens: int = 64,
    output_tokens: int = 32,
    arrival_rate_rps: float | None = None,
    seed: int = 42,
    context_len: int = 4096,
) -> AgentTrace:
    """Generate a deterministic, tokenizer-verified multi-turn agent trace."""
    if turns < 1:
        raise ValueError("turns must be >= 1")
    if num_sessions < 1:
        raise ValueError("num_sessions must be >= 1")
    if num_prefix_groups < 1:
        raise ValueError("num_prefix_groups must be >= 1")
    if arrival_rate_rps is not None and arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be > 0 when set")

    rng = random.Random(seed)
    effective_groups = min(num_prefix_groups, num_sessions)

    # Build one shared prefix text per prefix group.
    group_prefix_texts: dict[int, str] = {}
    group_prefix_ids: dict[int, tuple[int, ...]] = {}
    for g in range(effective_groups):
        text = _build_shared_prefix(g, prefix_tokens, rng, tokenizer_encode)
        group_prefix_texts[g] = text
        group_prefix_ids[g] = tuple(_encode(tokenizer_encode, text))

    # Build predetermined growing trajectories for each session.
    sessions: list[SessionTrace] = []
    for s_idx in range(num_sessions):
        group_id = s_idx % effective_groups
        base_prefix_text = group_prefix_texts[group_id]
        base_prefix_ids = group_prefix_ids[group_id]

        if arrival_rate_rps is None:
            start_offset_s = 0.0
        else:
            start_offset_s = s_idx / arrival_rate_rps

        history_text = base_prefix_text
        turn_specs: list[TurnSpec] = []
        for t in range(turns):
            if t == 0:
                turn_header = f"\n[SESSION_{s_idx:04d}_TURN_0]\nUSER_TASK:"
                segment = _build_text_for_target_tokens(
                    turn_header,
                    turn_prompt_tokens,
                    rng,
                    tokenizer_encode,
                    base_prefix_text=history_text,
                )
                prompt = history_text + segment + "ASSISTANT:"
            else:
                assistant_header = f"\n[THOUGHT_CALL_{s_idx:04d}_T{t-1}]\nACTION:"
                assistant_seg = _build_text_for_target_tokens(
                    assistant_header,
                    max(16, output_tokens),
                    rng,
                    tokenizer_encode,
                    base_prefix_text=history_text,
                )
                after_assistant = history_text + assistant_seg
                tool_header = f"\n[TOOL_OBS_{s_idx:04d}_T{t}]\nRESULT:"
                tool_seg = _build_text_for_target_tokens(
                    tool_header,
                    turn_tool_tokens,
                    rng,
                    tokenizer_encode,
                    base_prefix_text=after_assistant,
                )
                prompt = after_assistant + tool_seg + "ASSISTANT:"

            prompt_ids = tuple(_encode(tokenizer_encode, prompt))

            # Guard against SentencePiece / BPE boundary token merging:
            # If the tokenizer merged the final token of `history_text` with
            # the appended suffix, insert an explicit delimiter block so the
            # previous turn's token IDs stay an exact prefix.
            if t == 0 and base_prefix_ids and prompt_ids[: len(base_prefix_ids)] != base_prefix_ids:
                # Re-encode with explicit newline separator and trim trailing
                # boundary token from group_prefix_ids only if needed? No —
                # keep group_prefix_ids exact by inserting a double newline.
                prompt = base_prefix_text + "\n\n" + prompt[len(base_prefix_text) :]
                prompt_ids = tuple(_encode(tokenizer_encode, prompt))
            elif t > 0:
                prev_ids = turn_specs[-1].prompt_token_ids
                if prompt_ids[: len(prev_ids)] != prev_ids:
                    prev_text = turn_specs[-1].prompt
                    suffix = prompt[len(prev_text) :]
                    prompt = prev_text + "\n\n" + suffix
                    prompt_ids = tuple(_encode(tokenizer_encode, prompt))

            expected_shared = (
                len(base_prefix_ids) if t == 0 else len(turn_specs[-1].prompt_token_ids)
            )
            turn_specs.append(
                TurnSpec(
                    session_id=s_idx,
                    prefix_group=group_id,
                    turn_index=t,
                    prompt=prompt,
                    prompt_token_ids=prompt_ids,
                    expected_shared_prefix_len=expected_shared,
                    max_new_tokens=output_tokens,
                )
            )
            history_text = prompt

        sessions.append(
            SessionTrace(
                session_id=s_idx,
                prefix_group=group_id,
                start_offset_s=start_offset_s,
                turns=tuple(turn_specs),
            )
        )

    verified, mean_prefix, theo_shared, theo_total, theo_hit = _verify_and_measure_trace(
        sessions, group_prefix_ids, prefix_tokens, context_len
    )
    return AgentTrace(
        sessions=tuple(sessions),
        group_prefixes=group_prefix_ids,
        context_len=context_len,
        prefix_match_verified=verified,
        prefix_tokens_actual_mean=mean_prefix,
        theoretical_shared_tokens=theo_shared,
        theoretical_prompt_tokens=theo_total,
        theoretical_hit_rate=theo_hit,
    )


def load_tokenizer_encode(model_path: str) -> Callable[[str], Sequence[int]]:
    """Load the exact same HuggingFace tokenizer SGLang TokenizerManager uses."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return lambda text: tokenizer.encode(text)
