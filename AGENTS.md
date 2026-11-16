# CSCI5540

Reproduction of SGLang RadixAttention, then an agent-workload study. Read `CSCI5540_Project_Proposal.pdf` and follow it.

Guidance for the agent:

- `.cursor/rules/upstream-sglang.mdc` — pinned upstream SGLang; no new cache, kernel, or serving engine
- `.cursor/rules/measurement-honesty.mdc` — measured rows only; each run is faithful or adapted
- `.cursor/rules/stage-gates.mdc` — few-shot and multi-turn first; Stage 3 waits on a named bottleneck
- `.cursor/rules/ablation-hygiene.mdc` — prefix reuse on versus off, with scheduler coupling recorded
- `.cursor/skills/sglang-experiment/SKILL.md` — pre-run gate, JSONL recording, and plots from real rows
