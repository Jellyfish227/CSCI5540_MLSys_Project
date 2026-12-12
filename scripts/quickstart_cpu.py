"""Compare the Stage 4 admission policies on one generated queue, without inference."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.stage4.replay import (
    FCFSAdmissionPolicy,
    HybridValueAgeAdmissionPolicy,
    PendingTurn,
    PrefixAgeAdmissionPolicy,
)
from scripts.stage4.traces import generate_mixed_depth_trace


async def main() -> None:
    trace = generate_mixed_depth_trace(
        vocab=range(1000, 9192), num_deep_sessions=1, deep_turns=2,
        num_shallow_sessions=2, shallow_turns=2, shallow_arrival_span_s=1.0,
    )
    deep, short, new = trace.sessions
    # Use a fixed clock. Two sessions have each finished one turn.
    completions = [(deep, 1.0), (short, 1.2)]
    arrivals = [(new.turns[0], new.start_offset_s)]
    arrivals.extend((s.turns[1], t + s.tool_delay_s) for s, t in completions)
    loop = asyncio.get_running_loop()
    ready = [PendingTurn(turn, t, i, loop.create_future())
             for i, (turn, t) in enumerate(sorted(arrivals, key=lambda pair: pair[1]))]

    print("CPU admission demo | synthetic trace, no inference or timing measurements")
    policies = [
        ("FIFO", FCFSAdmissionPolicy(), new, "oldest arrival"),
        ("Prefix-Age", PrefixAgeAdmissionPolicy(), short, "most recent completion"),
        ("Depth", HybridValueAgeAdmissionPolicy(), deep, "longer returning prompt"),
    ]
    for name, policy, expected, reason in policies:
        for session, t in completions:
            policy.on_request_complete(session.turns[0], now=t, ok=True)
        choice = ready[policy.select_index(ready, now=2.0)].turn
        # Compare a second scenario in which no slot opens until the age threshold.
        late = ready[policy.select_index(ready, now=9.0)].turn
        if choice.session_id != expected.session_id or late != new.turns[0]:
            raise RuntimeError(f"Unexpected {name} admission decision")
        print(f"{name:10} -> session {choice.session_id} ({len(choice.prompt_token_ids)} tokens, {reason})")
    print(f"After an 8 s wait, all policies choose session {new.session_id}.")
    print("CPU quickstart passed")


if __name__ == "__main__":
    asyncio.run(main())
