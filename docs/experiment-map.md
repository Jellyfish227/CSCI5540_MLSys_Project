# Experiment map

Each row below is one paper or blog display, the artifact file at SGLang commit `501f94444529bad2ea944a42c7c38deae986b827` (`sglang` 0.1.5), the command, the metric, and whether a run on our machine is faithful or adapted. The plan is [plan.md](plan.md). The agent procedure is `.cursor/skills/sglang-experiment/SKILL.md`.

Checkout, when a later step clones, is `third_party/sglang` at that commit. Client commands run in the benchmark directory named in the table. Pass `--result-file` through to `results/raw/`. Do not fill `results/raw/stage1.jsonl` until the upstream script has printed the numbers.

## Pin and the two server commands

Reuse on. Default `schedule_heuristic=lpm`. Finished requests are inserted into the radix tree.

```bash
python -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf --port 30000
```

Reuse off. This is the paper's "No Cache" switch at this revision. `RadixCache(disable=True)`: `match_prefix` returns empty and `insert` is a no-op. The running request still allocates from `token_to_kv_pool`, so within-request decode KV remains.

```bash
python -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf --port 30000 --model-mode no-cache
```

There is no `--dtype` flag. Precision is the checkpoint dtype of `meta-llama/Llama-2-7b-chat-hf`, float16. Tensor parallelism is 1. The README launch does not pass `--model-mode flashinfer`. Keep that default. The paper text names FlashInfer and Triton; enabling FlashInfer would leave the published command. Record the kernel choice as an open difference in `notes`.

## Figure-to-command table

`programs_per_s` is `num_requests / latency_s` from the upstream script. The script itself prints wall-clock latency. Throughput rows use `--parallel 64` (the script default). Fig. 6 latency rows use the same client with `--parallel 1`. The READMEs omit `--parallel`, so the latency flag is the paper protocol applied to the artifact script.

| Figure | What it isolates | Reported metric, model, hardware, condition | Artifact file | Reuse on | Reuse off | Our label |
| --- | --- | --- | --- | --- | --- | --- |
| Paper Fig. 8(c) | RadixAttention components on MMLU and Multi-Turn Chat (short). Also plots LLM Judge and Tree-of-Thought, which are outside our run list. HellaSwag and multi-turn long are absent. | No printed y-axis or bar height. Sec. 6.3 says each component is required for best performance. Llama-7B, one A10G 24GB, float16 (Appendix C, Sec. 6.1). Conditions in the text: No Cache, No Tree-Structure, FCFS, Random, No Frontend Parallelism, No Frontend Hint, Full optimizations. | `benchmark/mmlu/bench_sglang.py`; `benchmark/multi_turn_chat/bench_sglang.py` | Default server above. Client MMLU: `python3 bench_sglang.py --nsub 10 --parallel 64`. Client chat short: `python3 bench_sglang.py --tokenizer meta-llama/Llama-2-7b-chat-hf --parallel 64`. | Same clients against the `--model-mode no-cache` server. | Adapted until the result file records one A10G 24GB. No numeric bar to match. |
| Paper Fig. 13 | Achieved versus optimal cache hit rate for the Fig. 5 suite, including 5-shot MMLU, 20-shot HellaSwag, and both multi-turn chats. | Hit rate = cached prompt tokens / prompt tokens. Text: 50% to 99% across these benchmarks; cache-aware scheduling reaches 96% of optimal on average. Hardware follows Fig. 5: Llama-7B, one A10G. | Same clients as Fig. 5, server log lines `#cached_token` and `#new_token`. Optimal hit rate is computed later from the tokenized prompts (Theorem 3.1). No engine patch. | Default server. MMLU `--nsub 10 --parallel 64`. HellaSwag `--num-questions 200 --parallel 64`. Chat short as above. Chat long: add `--long`. | `--model-mode no-cache`. Hit rate should fall to about zero because match returns empty. | Adapted on any GPU other than one A10G 24GB, because eviction depends on KV capacity. Leave `hit_rate` empty when the log lines were not captured. |
| Paper Fig. 5 | Whole-system throughput. Includes MMLU, HellaSwag, Multi-Turn Chat (short), Multi-Turn Chat (long), plus workloads we do not run. | Normalized throughput, higher is better. "Up to 6.4×." Unit: program instances per second. Llama-7B, one A10G, float16. Bars compare SGLang with vLLM 0.2.5, Guidance, and LMQL. | `benchmark/mmlu/README.md` command is `--nsub 10` (script default `nsub` is 60, `ntrain` is 5). `benchmark/hellaswag/bench_sglang.py --num-questions 200`. `benchmark/multi_turn_chat/bench_sglang.py` with and without `--long`. | Default server, `--parallel 64` on each client. | `--model-mode no-cache`, same clients. This pair is our measurement. The 6.4× is a cross-system ratio. | The 6.4× stays an adapted context number. Our on/off ratio is a separate measurement and is adapted until the GPU is one A10G 24GB. |
| Paper Fig. 6 | Whole-system latency on the same workloads as Fig. 5. | Normalized latency, lower is better. "Up to 3.7×." Protocol: one program at a time, average latency. Llama-7B, one A10G, float16. | Same clients as Fig. 5 with `--parallel 1`. | Default server. | `--model-mode no-cache`. | The 3.7× stays an adapted context number. Same GPU rule as Fig. 5. |
| Blog Fig. 1 | Whole-system throughput. Workloads include MMLU, HellaSwag, Chat (short), Chat (long). | Throughput. "Llama-7B on one NVIDIA A10G GPU (24GB)", FP16, tensor parallelism 1. "Up to 5×" versus Guidance 0.1.8, vLLM 0.2.5, and TGI 1.3.0. The blog attributes the gain to RadixAttention, interpreter parallelism, and frontend/backend co-design together. | Same four clients as Fig. 5. Blog benchmark tree is this commit's `benchmark/` directory. | Default server, `--parallel 64`. | `--model-mode no-cache`. | The 5× stays an adapted context number. We do not run Guidance, vLLM, or TGI. |

Data downloads, from the artifact READMEs:

```bash
# benchmark/mmlu
wget https://people.eecs.berkeley.edu/~hendrycks/data.tar
tar xf data.tar

# benchmark/hellaswag
wget https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl
```

MMLU decodes one new token. Its `tiktoken` `gpt-3.5-turbo` encoder only keeps the few-shot string under 1536 tokens. The model tokenizer is Llama-2. Record both revisions.

HellaSwag is 20-shot and uses `sgl.select` over the endings, which is the paper's two-level share (few-shot examples plus the shared question prefix). Fig. 8(c) does not plot HellaSwag. Fig. 5, Fig. 6, Fig. 13, and blog Fig. 1 do.

Multi-turn `data_gen.py` uses seed 42: 4 turns, prompt 256–512 tokens, short answer 4–8, long answer 256–512, `num_qa` 20. That matches paper Sec. 6.1. `num_requests` in the script JSONL is conversations, which is the paper's program count. Three Stage 1 repeats are timing repeats of these same prompts.

## Schedule comparisons

These reproduce the FCFS and Random bars of Fig. 8(c). The radix tree stays on. They change admission order and batch composition together with the hit rate. Record `condition` as `radix_on_fcfs` or `radix_on_random`. They are separate from `reuse_off`.

```bash
python -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf --port 30000 --schedule-heuristic fcfs
python -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf --port 30000 --schedule-heuristic random
```

Use the same MMLU and multi-turn-short clients as Fig. 8(c). Stage 1 may skip both rows; the JSONL `notes` field then says they were skipped.

## Coupling

| Knob | What stays the same | What else moves | How to record it |
| --- | --- | --- | --- |
| `--model-mode no-cache` | Within-request decode KV in `token_to_kv_pool` | Radix match and insert | `condition=reuse_off`. This is the on/off pair. |
| Default server | Radix insert on finish, within-request KV | Schedule is `lpm` | `condition=reuse_on_lpm` |
| `--schedule-heuristic fcfs` or `random` | Radix tree on | Admission order and which requests share a batch | `radix_on_fcfs` or `radix_on_random`. Coupled schedule comparison. |
| `--backend srt-no-parallel` | Server radix settings | Interpreter parallelism (`python/sglang/test/test_utils.py`) | Separate knob. It is the paper's "No Frontend Parallelism" bar. It is outside the on/off pair. |
| No Tree-Structure, No Frontend Hint | — | No CLI at this commit | Leave those Fig. 8(c) bars unclaimed. |
| `--model-mode flashinfer` | — | Attention kernel | Do not add it to match the paper's prose. |

## Faithful or adapted

Mark `faithful: true` only when every line below holds. Otherwise `faithful: false` and list the reasons.

- Git revision `501f94444529bad2ea944a42c7c38deae986b827`, server version `0.1.5`.
- Model `meta-llama/Llama-2-7b-chat-hf`, precision float16, tokenizer revision recorded.
- One NVIDIA A10G, 24GB, tensor parallelism 1.
- Workload size from this map: MMLU `--nsub 10`, HellaSwag `--num-questions 200`, multi-turn `num_qa` 20 and the short or long answer lengths above.

Until a row records an A10G, that row is adapted. A 1B–3B memory fallback makes every row adapted.

| Published number | Why it stays adapted as a target |
| --- | --- |
| Fig. 5, up to 6.4× throughput | Whole-system ratio against vLLM, Guidance, and LMQL. Our run is prefix reuse on versus off. |
| Fig. 6, up to 3.7× lower latency | Same whole-system comparison. Our latency pair is `--parallel 1` on versus off. |
| Blog Fig. 1, up to 5× | Same, plus TGI 1.3.0. Those baselines are absent from the run list. |
| Fig. 8(c) bar heights | The prose prints none. |
| Fig. 13, 50–99% and 96% of optimal | Comparable only on one A10G 24GB, because hit rate moves with KV capacity. |

## Displays we do not run

| Display | Reported setup | Why it is outside this map's run list |
| --- | --- | --- |
| Blog Fig. 2, paper Fig. 7 | Mixtral-8x7B, 8× A10G, tensor parallelism 8 | More than one GPU. |
| Paper Fig. 12 | Llama-2-70B, 4× A100 80GB | More than one GPU, and a 70B model. |
| Paper Fig. 8(a)(b) | Tree-of-thought, cache hit rate swept by partially disabling matched tokens | Third workload, and no CLI for the partial disable. |
| Paper Table 2 | LLaVA image and video throughput | A different model family. |
| ShareGPT overhead sentence | 100 requests, 74.3 s, of which 0.2 s is tree maintenance | The paper's no-reuse overhead check. The workload list for this project is few-shot and multi-turn. |
| Chatbot Arena note | Vicuna-33B, 74.1% hit rate, 1.7× first-token latency | An observational deployment, one month of traffic. |
| Blog Fig. 3, paper Fig. 9; blog Fig. 4, paper Fig. 3 | Sharing diagrams and the nine-step radix walk, including chat and few-shot | No metric. |

## Server log field for Fig. 13

On each fill batch the pinned server logs `#cached_token` and `#new_token`. Sum them across the trial. `hit_rate = cached_tokens / (cached_tokens + new_tokens)`. That is the paper's cached prompt tokens / prompt tokens. If the log was not captured, leave `cached_tokens`, `new_tokens`, and `hit_rate` empty.
