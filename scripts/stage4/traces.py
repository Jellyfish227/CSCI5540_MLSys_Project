"""Deterministic long-context (4K–64K) hybrid-attention agent trace generators for Stage 4.

Builds exact Qwen3.5 token-ID traces directly from a real Qwen3.5 vocabulary subset
(excluding special/control/thinking tokens) so:
1. Within-session and cross-session prefix matches are 100% exact at token-ID level.
2. Shared prefixes and turn increments align cleanly to `--page-size 64` boundaries
   (or intentionally split mid-edge in `branch_split` workloads).
3. Generating 64K-token traces takes milliseconds instead of minutes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from scripts.stage4.common import DEFAULT_MODEL_PATH


@dataclass(frozen=True)
class TurnSpec:
    session_id: int
    prefix_group: int
    turn_index: int
    session_class: str  # "deep" | "shallow" | "default"
    prompt_token_ids: tuple[int, ...]
    expected_shared_prefix_len: int
    max_new_tokens: int


@dataclass(frozen=True)
class SessionTrace:
    session_id: int
    prefix_group: int
    session_class: str
    start_offset_s: float
    tool_delay_s: float
    turns: tuple[TurnSpec, ...]


@dataclass(frozen=True)
class HybridAgentTrace:
    workload_kind: str
    sessions: tuple[SessionTrace, ...]
    group_prefixes: dict[int, tuple[int, ...]]
    context_len: int
    prefix_match_verified: bool
    theoretical_shared_tokens: int
    theoretical_prompt_tokens: int
    theoretical_hit_rate: float


def load_safe_vocab_ids(model_path: str = DEFAULT_MODEL_PATH, count: int = 8192) -> tuple[int, ...]:
    """Load verified regular non-special token IDs from the Qwen3.5 tokenizer.

    Falls back to a deterministic safe integer range if tokenizer files are absent
    (e.g., offline unit tests without model weights).
    """
    tok_json = Path(model_path) / "tokenizer.json"
    if not tok_json.is_file():
        return tuple(range(1000, 1000 + count))
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        special = set(tok.all_special_ids or [])
        # Sample regular ASCII/word tokens cleanly below special token range (~151643)
        safe: list[int] = []
        # Tokenize realistic technical agent text to gather authentic token IDs
        sample_words = (
            "system agent tool schema query index metric trace cache state "
            "memory slot checkpoint prefix branch graph node edge table field "
            "value score limit retry verify audit parse build fetch write merge "
            "split count delta event timer epoch shard chunk frame function "
            "return result error status latency throughput batch queue worker "
            "context history observation action thought plan step search code "
            "repository file patch diff test pass fail server client request "
            "response stream token block layer head attention linear recurrent "
            "matrix vector tensor device host transfer bandwidth overlap "
        )
        ids = tok.encode(sample_words * 4, add_special_tokens=False)
        seen: set[int] = set()
        for tid in ids:
            if tid not in special and tid not in seen and 100 <= tid < 140000:
                seen.add(tid)
                safe.append(int(tid))
        # Top up with safe regular IDs in [1000, 50000)
        cand = 1000
        while len(safe) < count and cand < 100000:
            if cand not in special and cand not in seen:
                seen.add(cand)
                safe.append(cand)
            cand += 1
        return tuple(safe[:count])
    except Exception:
        return tuple(range(1000, 1000 + count))


def _sample_tokens(rng: random.Random, vocab: Sequence[int], length: int, tag_ids: Sequence[int] = ()) -> tuple[int, ...]:
    if length <= 0:
        return ()
    out = list(tag_ids[:length])
    vlen = len(vocab)
    while len(out) < length:
        out.append(vocab[rng.randrange(vlen)])
    return tuple(out)


def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def _verify_trace(
    sessions: list[SessionTrace],
    group_prefixes: dict[int, tuple[int, ...]],
    context_len: int,
    workload_kind: str,
) -> HybridAgentTrace:
    for s in sessions:
        prev: tuple[int, ...] | None = None
        for t in s.turns:
            if len(t.prompt_token_ids) + t.max_new_tokens >= context_len:
                raise ValueError(
                    f"Session {s.session_id} turn {t.turn_index} exceeds context_len={context_len}: "
                    f"prompt={len(t.prompt_token_ids)}, max_new={t.max_new_tokens}"
                )
            if prev is not None and t.prompt_token_ids[: len(prev)] != prev:
                raise ValueError(
                    f"Within-session prefix mismatch s={s.session_id} t={t.turn_index}"
                )
            prev = t.prompt_token_ids

    for gid, gpref in group_prefixes.items():
        if not gpref:
            continue
        for s in sessions:
            if s.prefix_group != gid:
                continue
            first = s.turns[0].prompt_token_ids
            if first[: len(gpref)] != gpref:
                raise ValueError(f"Cross-session prefix mismatch g={gid} s={s.session_id}")

    # Infinite-cache theoretical upper bound (ideal prefix trie over turn-major sequence).
    seen: list[tuple[int, ...]] = []
    total_prompt = 0
    total_shared = 0
    max_turns = max((len(s.turns) for s in sessions), default=0)
    for t_idx in range(max_turns):
        for s in sessions:
            if t_idx >= len(s.turns):
                continue
            ids = s.turns[t_idx].prompt_token_ids
            best = 0
            for p in seen:
                m = _lcp(ids, p)
                if m > best:
                    best = m
            eff = min(best, max(0, len(ids) - 1))
            total_shared += eff
            total_prompt += len(ids)
            seen.append(ids)

    theo_hit = (total_shared / total_prompt) if total_prompt > 0 else 0.0
    return HybridAgentTrace(
        workload_kind=workload_kind,
        sessions=tuple(sessions),
        group_prefixes=group_prefixes,
        context_len=context_len,
        prefix_match_verified=True,
        theoretical_shared_tokens=total_shared,
        theoretical_prompt_tokens=total_prompt,
        theoretical_hit_rate=theo_hit,
    )


def generate_homogeneous_trace(
    *,
    vocab: Sequence[int],
    prefix_tokens: int,
    turns: int,
    num_sessions: int,
    num_prefix_groups: int,
    turn_increment_tokens: int = 256,
    output_tokens: int = 32,
    tool_delay_s: float = 0.5,
    arrival_rate_rps: float | None = None,
    seed: int = 42,
    context_len: int = 66560,
) -> HybridAgentTrace:
    """Generate a homogeneous multi-turn agent trace with exact page-aligned shared prefixes."""
    rng = random.Random(seed)
    eff_groups = min(num_prefix_groups, num_sessions)
    group_prefixes: dict[int, tuple[int, ...]] = {}
    for g in range(eff_groups):
        # Unique leading tag ensures zero accidental overlap across groups
        tag = (vocab[g % len(vocab)], vocab[(g * 7 + 13) % len(vocab)])
        group_prefixes[g] = _sample_tokens(rng, vocab, prefix_tokens, tag_ids=tag)

    sessions: list[SessionTrace] = []
    for s_idx in range(num_sessions):
        gid = s_idx % eff_groups
        gpref = group_prefixes[gid]
        offset = 0.0 if arrival_rate_rps is None else (s_idx / arrival_rate_rps)
        cur = gpref
        turn_specs: list[TurnSpec] = []
        for t in range(turns):
            # Each turn adds a unique session+turn suffix aligned to 64 tokens
            tag = (vocab[(s_idx * 17 + t * 5 + 3) % len(vocab)], vocab[(s_idx * 29 + t * 11 + 19) % len(vocab)])
            inc = _sample_tokens(rng, vocab, turn_increment_tokens, tag_ids=tag)
            nxt = cur + inc
            expected_shared = len(gpref) if t == 0 else len(cur)
            turn_specs.append(
                TurnSpec(
                    session_id=s_idx,
                    prefix_group=gid,
                    turn_index=t,
                    session_class="default",
                    prompt_token_ids=nxt,
                    expected_shared_prefix_len=expected_shared,
                    max_new_tokens=output_tokens,
                )
            )
            cur = nxt
        sessions.append(
            SessionTrace(
                session_id=s_idx,
                prefix_group=gid,
                session_class="default",
                start_offset_s=offset,
                tool_delay_s=tool_delay_s,
                turns=tuple(turn_specs),
            )
        )
    return _verify_trace(sessions, group_prefixes, context_len, "homogeneous")


def generate_mixed_depth_trace(
    *,
    vocab: Sequence[int],
    num_deep_sessions: int = 8,
    deep_prefix_tokens: int = 16384,
    deep_turns: int = 4,
    deep_groups: int = 8,
    deep_tool_delay_s: float = 0.8,
    num_shallow_sessions: int = 48,
    shallow_prefix_tokens: int = 1024,
    shallow_turns: int = 1,
    shallow_arrival_span_s: float = 6.0,
    turn_increment_tokens: int = 256,
    output_tokens: int = 32,
    seed: int = 42,
    context_len: int = 66560,
) -> HybridAgentTrace:
    """Generate heterogeneous mixed-depth workload: deep 16K–32K agents + shallow 1K noise.

    Tests Marconi's core hybrid-attention insight: cheap 1K one-shot requests occupy the
    exact same 48 MiB Mamba state slot as 16K–32K deep multi-turn agents, evicting high-FLOP
    agent checkpoints under depth-blind LRU.
    """
    rng = random.Random(seed)
    group_prefixes: dict[int, tuple[int, ...]] = {}
    sessions: list[SessionTrace] = []

    eff_deep_groups = min(deep_groups, num_deep_sessions)
    for g in range(eff_deep_groups):
        tag = (vocab[(100 + g) % len(vocab)], vocab[(200 + g * 13) % len(vocab)])
        group_prefixes[g] = _sample_tokens(rng, vocab, deep_prefix_tokens, tag_ids=tag)

    # Deep multi-turn agents start near t=0 (staggered slightly so they populate Mamba slots)
    for s_idx in range(num_deep_sessions):
        gid = s_idx % eff_deep_groups
        gpref = group_prefixes[gid]
        cur = gpref
        turn_specs: list[TurnSpec] = []
        for t in range(deep_turns):
            tag = (vocab[(300 + s_idx * 19 + t * 7) % len(vocab)], vocab[(400 + s_idx * 31 + t * 11) % len(vocab)])
            nxt = cur + _sample_tokens(rng, vocab, turn_increment_tokens, tag_ids=tag)
            turn_specs.append(
                TurnSpec(
                    session_id=s_idx,
                    prefix_group=gid,
                    turn_index=t,
                    session_class="deep",
                    prompt_token_ids=nxt,
                    expected_shared_prefix_len=len(gpref) if t == 0 else len(cur),
                    max_new_tokens=output_tokens,
                )
            )
            cur = nxt
        sessions.append(
            SessionTrace(
                session_id=s_idx,
                prefix_group=gid,
                session_class="deep",
                start_offset_s=s_idx * 0.15,
                tool_delay_s=deep_tool_delay_s,
                turns=tuple(turn_specs),
            )
        )

    # Shallow noise sessions arrive across the deep agents' tool-delay windows
    base_gid = eff_deep_groups
    for k in range(num_shallow_sessions):
        s_idx = num_deep_sessions + k
        gid = base_gid + k
        tag = (vocab[(1000 + k * 23) % len(vocab)], vocab[(2000 + k * 37) % len(vocab)])
        gpref = _sample_tokens(rng, vocab, shallow_prefix_tokens, tag_ids=tag)
        group_prefixes[gid] = gpref
        # Start shallow wave after t=0.5s (while deep agents are in Turn 0->1 tool delay!)
        offset = 0.5 + (shallow_arrival_span_s * k / max(1, num_shallow_sessions))
        cur = gpref
        turn_specs = []
        for t in range(shallow_turns):
            stag = (vocab[(3000 + k * 13 + t * 5) % len(vocab)], vocab[(4000 + k * 17 + t * 3) % len(vocab)])
            nxt = cur + _sample_tokens(rng, vocab, 128, tag_ids=stag)
            turn_specs.append(
                TurnSpec(
                    session_id=s_idx,
                    prefix_group=gid,
                    turn_index=t,
                    session_class="shallow",
                    prompt_token_ids=nxt,
                    expected_shared_prefix_len=len(gpref) if t == 0 else len(cur),
                    max_new_tokens=output_tokens,
                )
            )
            cur = nxt
        sessions.append(
            SessionTrace(
                session_id=s_idx,
                prefix_group=gid,
                session_class="shallow",
                start_offset_s=offset,
                tool_delay_s=0.3,
                turns=tuple(turn_specs),
            )
        )

    return _verify_trace(sessions, group_prefixes, context_len, "mixed_depth")


def generate_branch_split_trace(
    *,
    vocab: Sequence[int],
    root_prefix_tokens: int = 16384,
    num_branches: int = 8,
    aligned: bool = True,
    branch_suffix_tokens: int = 512,
    output_tokens: int = 32,
    seed: int = 42,
    context_len: int = 66560,
) -> HybridAgentTrace:
    """Generate a shared-root branching trace comparing aligned vs mid-edge tree splits.

    - `aligned=True`: Session 0 warms exact root `root_prefix_tokens` (saving Mamba
      checkpoint at `root_prefix_tokens`), then `num_branches` siblings extend it.
    - `aligned=False` (mid-edge split): Session 0 runs `root_prefix_tokens + branch_suffix_tokens`
      (checkpoint only at the end!), then subsequent siblings diverge at `root_prefix_tokens`,
      forcing `MambaRadixCache._split_node` (`new_node.mamba_value = None`)!
    """
    rng = random.Random(seed)
    root_ids = _sample_tokens(rng, vocab, root_prefix_tokens, tag_ids=(vocab[5], vocab[9]))
    group_prefixes = {0: root_ids}
    sessions: list[SessionTrace] = []

    if aligned:
        # Session 0 warms exact root length (so checkpoint exists right at root_prefix_tokens)
        sessions.append(
            SessionTrace(
                session_id=0,
                prefix_group=0,
                session_class="deep",
                start_offset_s=0.0,
                tool_delay_s=0.0,
                turns=(
                    TurnSpec(
                        session_id=0,
                        prefix_group=0,
                        turn_index=0,
                        session_class="deep",
                        prompt_token_ids=root_ids,
                        expected_shared_prefix_len=0,
                        max_new_tokens=output_tokens,
                    ),
                ),
            )
        )
        start_id = 1
    else:
        start_id = 0

    for b in range(num_branches):
        s_idx = start_id + b
        tag = (vocab[(500 + b * 29) % len(vocab)], vocab[(600 + b * 41) % len(vocab)])
        suf = _sample_tokens(rng, vocab, branch_suffix_tokens, tag_ids=tag)
        # Stagger slightly (0.6s) so each sibling sees previous sibling's inserted tree state
        offset = 0.8 + b * 0.6 if aligned else b * 0.6
        sessions.append(
            SessionTrace(
                session_id=s_idx,
                prefix_group=0,
                session_class="deep",
                start_offset_s=offset,
                tool_delay_s=0.0,
                turns=(
                    TurnSpec(
                        session_id=s_idx,
                        prefix_group=0,
                        turn_index=0,
                        session_class="deep",
                        prompt_token_ids=root_ids + suf,
                        expected_shared_prefix_len=len(root_ids),
                        max_new_tokens=output_tokens,
                    ),
                ),
            )
        )

    return _verify_trace(sessions, group_prefixes, context_len, "branch_split")
