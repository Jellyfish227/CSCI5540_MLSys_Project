# SGLang RadixAttention reproduction plan (Track A) & 2026 Hybrid Extension (Track B)

> **Scope update (2026-11-28):** Track A (Stages 1–3 on pinned `SGLang v0.1.5` + `Llama-2-7B-Chat`, 211 real A100 runs) is **100% complete** (see [stage1-report.md](stage1-report.md), [stage2-report.md](stage2-report.md), [stage3-report.md](stage3-report.md)). Per the revised proposal ([CSCI5540_Project_Proposal.pdf](CSCI5540_Project_Proposal.pdf), v2.0), the project now adds **Track B (Stages 4A–4C)** extending the study to **`Qwen/Qwen3.5-9B`** (3:1 Gated DeltaNet + Full Attention) and modern upstream SGLang (`MambaRadixCache` + `HiCache`), documented in [stage4-qwen35-plan.md](stage4-qwen35-plan.md). Track A remains frozen as our 2024 pure-Transformer baseline.

This file records the Track A reproduction plan. The figure-to-command table is [experiment-map.md](experiment-map.md).

The course proposal (`CSCI5540_Project_Proposal.pdf`) asks for a pinned-artifact reproduction of RadixAttention on few-shot prompting and multi-turn chat, then an agent replay, then an admission heuristic only if the replay names a bottleneck. `AGENTS.md` and the rules under `.cursor/rules/` keep that order and forbid a new cache manager, attention kernel, or serving engine.

Sources for the quoted metrics below: NeurIPS / arXiv 2312.07104, and the LMSYS blog of 17 Jan 2024, [Fast and Expressive LLM Inference with RadixAttention and SGLang](https://www.lmsys.org/blog/2024-01-17-sglang/). Bar heights that those texts never print stay unquoted. The full on/off commands are in the experiment map.

## Pin

Use upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) commit `501f94444529bad2ea944a42c7c38deae986b827` (`Bump version to 0.1.5`, 2024-01-18, parent `22ec7bc`, author Lianmin Zheng). `sglang.__version__` is `0.1.5`.

Why this commit:

- PyPI `0.1.5` was uploaded 2024-01-18, the day after the LMSYS blog (2024-01-17) and about five weeks after arXiv 2312.07104 (2023-12-12). The repo doc that sits next to the blog figures names SGLang v0.1.5 with vLLM 0.2.5, Guidance 0.1.8, and TGI 1.3.0.
- Parent `22ec7bc` (2024-01-17) adds `--schedule-heuristic {lpm, weight, random, fcfs}`. The git tag `v0.1.5` points at that parent, whose `pyproject.toml` still says `0.1.4`. Pinning the child keeps the same runtime and makes the version string `0.1.5`.
- At this revision the blog benchmark tree is present: `benchmark/mmlu`, `benchmark/hellaswag`, `benchmark/multi_turn_chat`. Default schedule is `lpm`. Reuse off is `--model-mode no-cache`, which constructs `RadixCache(disable=True)` in `python/sglang/srt/managers/router/model_rpc.py`.
- Current `main` is a later system. The off flag was renamed `--disable-radix-cache` in v0.1.13, the schedule flag was renamed, the default schedule later became `fcfs`, and chunked prefill plus hierarchical cache were added.

## What the paper and the blog isolate

**Isolated on few-shot and multi-turn**

- Paper Fig. 8(c), "RadixAttention ablation study." Appendix C: Llama-7B, one NVIDIA A10G (24GB). Section 6.1: open-weight models in float16. Conditions named in Sec. 6.3: No Cache, No Tree-Structure, FCFS Schedule, Random Schedule, No Frontend Parallelism, No Frontend Hint, Full optimizations. The panel's workload labels include MMLU and Multi-Turn Chat (short), plus LLM Judge and Tree-of-Thought. The prose gives no y-axis unit and no bar values; it says each component is required for the best performance. HellaSwag and multi-turn long are absent from this panel.
- Paper Fig. 13, achieved versus optimal cache hit rate on the Fig. 5 suite, which includes 5-shot MMLU, 20-shot HellaSwag, and both multi-turn chats. Hit rate is cached prompt tokens / prompt tokens. The text says the hit rate on these benchmarks ranges from 50% to 99%, and cache-aware scheduling reaches 96% of the optimal hit rate on average. Hardware is the Fig. 5 setup: Llama-7B, one A10G.

**Same workloads, whole-system comparison.** These bars include few-shot and multi-turn, and they compare SGLang with other systems. RadixAttention is one of several causes named in the text.

- Paper Fig. 5, normalized throughput, higher is better. Llama-7B, one A10G, float16. "SGLang improves throughput by up to 6.4×." Metric: program instances per second on a large batch. The text attributes the MMLU and HellaSwag speedups to prefix reuse, the multi-turn short speedup to chat-history reuse, and describes multi-turn long as almost no speedup because decoding dominates. The bars also compare SGLang with vLLM 0.2.5, Guidance, and LMQL.
- Paper Fig. 6, normalized latency, lower is better, same model and GPU, up to 3.7× lower. Protocol: one program at a time, average latency.
- Blog Fig. 1, throughput. "Llama-7B on one NVIDIA A10G GPU (24GB)", FP16, tensor parallelism 1. Up to 5× versus Guidance 0.1.8, vLLM 0.2.5, and TGI 1.3.0. The blog attributes the gain to RadixAttention, intra-program parallelism, and frontend/backend co-design together.

**Diagrams only:** blog Fig. 3 and paper Fig. 9 (sharing patterns); blog Fig. 4 and paper Fig. 3 (nine-step radix tree with chat and few-shot). No metric.

**Outside the one-GPU 7B/8B run list:** blog Fig. 2 and paper Fig. 7 (Mixtral-8x7B, 8× A10G); paper Fig. 12 (Llama-2-70B, 4× A100 80GB); Fig. 8(a)(b) (tree-of-thought, partial token disable, no CLI); Table 2 (LLaVA); the ShareGPT overhead sentence (100 requests, 74.3 s, 0.2 s of tree maintenance); the Chatbot Arena Vicuna-33B observation (74.1% hit rate, 1.7× first-token latency).

## What we can run, and which paper numbers are adapted

On one GPU, with `meta-llama/Llama-2-7b-chat-hf` in float16, the runnable comparisons are the four artifact workloads: 5-shot MMLU (`--nsub 10`), 20-shot HellaSwag (200 questions), multi-turn short, and multi-turn long. Each has a reuse-on server and a reuse-off server. FCFS and random are optional schedule rows. Commands, coupling, and the faithful/adapted rule are in [experiment-map.md](experiment-map.md).

A row is faithful only when all of these hold: commit `501f9444`, `meta-llama/Llama-2-7b-chat-hf` float16 (no `--dtype` flag exists; precision is the checkpoint dtype), that repo's tokenizer revision recorded, one NVIDIA A10G 24GB, tensor parallelism 1, and the README workload size. The lab GPU is unknown. Until the result file records an A10G, every measured number is adapted.

These published numbers stay adapted targets even on an A10G, because they are whole-system ratios: Fig. 5's 6.4×, Fig. 6's 3.7×, and blog Fig. 1's 5×. Fig. 8(c) has no printed bar heights to match. Fig. 13's 50–99% band and 96% of optimal are the only numeric cache targets, and they move with KV capacity, so a GPU other than the 24GB A10G makes them adapted too. A memory fallback to a 1B–3B model makes every row adapted. vLLM, Guidance, TGI, Mixtral, and Llama-70B are absent from the run list.

The scripts print wall-clock latency. Programs per second is `num_requests / latency`, derived in analysis from the upstream JSONL. That derived rate is the paper's throughput unit.

## Repo layout

GPU box only, after a later approval to clone:

- `third_party/sglang/` at commit `501f9444` (gitignored).
- `env/sglang-v0.1.5.txt`: Python `>=3.8`, the v0.1.5 `srt` extra (`fastapi`, `psutil`, `rpyc`, `torch`, `uvloop`, `uvicorn`, `zmq`, `vllm>=0.2.5`, `interegular`, `lark`, `numba`) plus `pandas`, `numpy`, `tqdm`, `tiktoken`. Torch comes from the GPU box's CUDA wheel. `vllm` is required because `bench_sglang.py` imports `vllm.transformers_utils.tokenizer`. It is the tokenizer dependency of this pin, and it is absent from the comparison.
- `scripts/gpu/launch_server.sh` and `scripts/gpu/run_stage1.sh`: call the upstream README commands, tee the server log, and pass `--result-file` into `results/raw/`. They do not reimplement the cache or the workloads.

Anywhere, with no GPU:

- `scripts/analysis/plot_stage1.py` reads only the JSONL schema below.
- `results/raw/stage1.jsonl` stays absent until a real run. No invented rows.
- `results/plots/` is produced by the analysis script.

The procedure the agent follows when a run is requested is `.cursor/skills/sglang-experiment/SKILL.md`. When this map and that skill disagree, stop and report the mismatch.

## Results schema

JSONL, one object per trial, in `results/raw/stage1.jsonl`:

| Field | Meaning |
| --- | --- |
| `run_id`, `stage`, `paper_figure`, `workload` | Identity. `stage` is `1` for this reproduction. |
| `condition` | `reuse_on_lpm`, `reuse_off`, `radix_on_fcfs`, or `radix_on_random`. |
| `faithful`, `adaptation_reasons` | Faithful only under the rule above. |
| `git_revision`, `sglang_version` | `501f94444529bad2ea944a42c7c38deae986b827` and `0.1.5`. |
| `model_path`, `model_revision`, `tokenizer_revision`, `precision` | Checkpoint and dtype actually loaded. |
| `gpu_name`, `gpu_memory_gb` | From the machine that ran the trial. |
| `server_command`, `client_command`, `parallel` | The commands that produced the row. |
| Workload knobs | `nsub`, `num_questions`, `num_qa`, `turns`, `long`, and `seed`. |
| `latency_s`, `num_requests`, `accuracy` | Copied from the upstream script. `accuracy` is empty for chat. |
| `programs_per_s` | `num_requests / latency_s`. |
| `cached_tokens`, `new_tokens`, `hit_rate` | Sums of `#cached_token` and `#new_token` from the server log. Empty when the log lines were not captured. `hit_rate = cached_tokens / (cached_tokens + new_tokens)`. |
| `notes` | Coupling, skipped schedule rows, or log gaps. |

## Done

```mermaid
flowchart LR
  stage1[Stage1 reproduction]
  stage2[Stage2 agent replay]
  gate{Bottleneck named from measurements}
  stage3[Stage3 admission heuristic]
  stage1 --> stage2 --> gate
  gate -->|yes| stage3
  gate -->|no finding| stopNode[Stop with the negative result]
```

Stage 1 is done when `results/raw/stage1.jsonl` has, from the upstream scripts on the pinned server, three process repeats of reuse-on and reuse-off for MMLU (`--nsub 10`), HellaSwag (200), multi-turn short, and multi-turn long, at `--parallel 64` and `--parallel 1`. Each row has GPU, model revision, tokenizer revision, precision, and server version. Each row is marked faithful or adapted. FCFS and random are either present as schedule rows or explicitly skipped. Hit rate is filled from server logs or left empty. `scripts/analysis/plot_stage1.py` draws on versus off from that file. A short note compares the shape with the paper: few-shot and short chat benefit from prefix reuse; long chat stays close because decode dominates. Matching 6.4× or 5× is outside the completion criterion. `data_gen.py` fixes seed 42, so the three repeats are timing repeats of the same prompts.

Stage 2 is done when a Python replay, speaking to the same pinned server, uses fixed instruction and tool text, checks that the tokenizer sees an exact shared prefix, and releases the next turn only after the previous reply plus a simulated tool delay. Sweeps follow the proposal where context and memory allow: prefix length 0, 1K, 4K, and 8K or 16K only inside the context limit; 1, 4, and 8 turns; concurrency 1, 4, 16, and 32; tool delay; distinct-prefix working set. Metrics: p50 and p95 time to first token, latency from eligibility, requests/s, output tokens/s, per-session completion, hit ratio, KV occupancy, queue wait, max wait, and errors. The written conclusion names the bottleneck, or states that the Stage 1 benefit does not show up, and cites the rows.

Stage 3 stays out of scope until that Stage 2 sentence exists. If it starts, it is a front-end admission rule on the same server: among ready requests, prefer a prefix that matches a recently served request, with an age cap so a session cannot wait forever, without using future requests and without reordering inside a session. The comparisons are reuse off, stock `lpm`, the heuristic, and a matched FCFS queue so the wait added by the proxy is visible. A negative result finishes the stage. It does not add a cache manager or a kernel.

## Two-week split

Five roles, one person each, from the proposal team (Ge Ziang, Xiong Xinzhuang, Ye Sing Sen, Yu Ching Hei, Zhou Zebang). Week of 9 Nov 2026 and week of 16 Nov 2026. The proposal's 2 Nov progress date is already past. This block is the reproduction setup that Stage 2 depends on.

- Artifact setup, week 1: write the pin, `env/sglang-v0.1.5.txt`, and the GPU launch scripts; confirm `sglang.__version__` on the GPU box. Week 2: keep the server commands stable and record the real GPU, driver, and checkpoint revisions into the JSONL header fields.
- Workload construction, week 1: download MMLU and HellaSwag with the README URLs and check the multi-turn generator's lengths against Sec. 6.1. Week 2: freeze the four client command lines; design the Stage 2 traces on paper, with no new server.
- Measurement, week 1: one smoke launch, reuse on and off, discarded and left unplotted. Week 2: the required matrix is the four workloads times on/off times two parallel settings times three repeats. FCFS and random are optional. Leave a cell empty if the GPU run does not happen.
- Analysis, week 1: the plot script against an empty or one-row fixture that is checked in only as a test fixture, never as a measurement. Week 2: plots and the discrepancy note from real JSONL only.
- Cross-review, both weeks: check each command against [experiment-map.md](experiment-map.md) before the GPU run, and reject any row whose log, revision, or faithful/adapted label is missing.
