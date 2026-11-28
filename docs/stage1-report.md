# Stage 1 Report: Adapted Reproduction of SGLang RadixAttention (v0.1.5)

This note completes the Stage 1 deliverable specified in [plan.md](plan.md) and [experiment-map.md](experiment-map.md). All numbers below come strictly from the 48 real measured trials recorded in `results/raw/stage1.jsonl` and plotted by [plot_stage1.py](../scripts/analysis/plot_stage1.py) into `results/plots/stage1_on_off.svg` and `results/plots/stage1_normalized_speedup.svg`.

## Experimental Setup and Adaptation Label

| Dimension | Paper Setup (NeurIPS 2024 / LMSYS Blog) | Our Measured Setup | Status |
| --- | --- | --- | --- |
| Codebase / Server | SGLang v0.1.5 (`501f9444`) | `third_party/sglang` at `501f94444529bad2ea944a42c7c38deae986b827`, `sglang==0.1.5` | Exact pin |
| Model & Precision | `meta-llama/Llama-2-7b-chat-hf`, float16 | Local snapshot of `NousResearch/Llama-2-7b-chat-hf` (`351844e75ed0bcbbe3f10671b3c808d2b83894ee`, identical `LlamaForCausalLM` 7B architecture & float16 dtype; Meta repo gated HTTP 401) | **Adapted** |
| Tokenizer Revision | Llama-2 tokenizer (+ `tiktoken` `gpt-3.5-turbo` for MMLU 1536-tok cap) | `351844e75ed0bcbbe3f10671b3c808d2b83894ee`, `tiktoken==0.14.0` | Recorded |
| Hardware / TP | 1× NVIDIA A10G (24 GB), TP=1 | 1× NVIDIA A100 80GB PCIe (`CUDA_VISIBLE_DEVICES=0/1`), TP=1 | **Adapted** |
| Attention Kernel | Paper text mentions FlashInfer & Triton | Commit default (no `--model-mode flashinfer`, matching upstream README launch) | Documented |
| Conditions | Fig. 8(c) includes FCFS/Random/No-Tree/No-Hint; Fig. 5/6/Blog 1 compare against vLLM/Guidance/LMQL/TGI | Controlled single-engine ablation: `reuse_on_lpm` (default server) vs `reuse_off` (`--model-mode no-cache`); `radix_on_fcfs` & `radix_on_random` explicitly skipped in Stage 1 | Documented |
| Isolation & Repeats | — | Separate warmup server process + fresh measured server process (empty radix tree) per trial; 3 repeats × 2 conditions × 2 parallels × 4 workloads = **48 rows** | Verified |

Every row in `results/raw/stage1.jsonl` is honestly marked `faithful: false` (`adapted`) with explicit `adaptation_reasons` (`GPU is not one A10G 24GB` and `model is not meta-llama/Llama-2-7b-chat-hf`).

## Measured Results (Mean ± SD over 3 Process Repeats)

| Workload | Paper Mapping | Parallel | `reuse_on_lpm` Latency (s) | `reuse_off` Latency (s) | `reuse_on_lpm` Throughput (prog/s) | `reuse_off` Throughput (prog/s) | Measured Speedup (on vs off) | Achieved Hit Rate (on / off) | Accuracy (on / off) | Total Prompt Tokens (on / off) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5-shot MMLU** (`--nsub 10`, 1369 reqs) | Fig. 5, 8(c), 13, Blog 1 | 64 | `13.61 ± 0.21` | `62.50 ± 0.18` | `100.60` | `21.91` | **4.59×** | **85.01%** / 0.00% | `0.438` / `0.439` | `788,848` / `788,848` |
| **5-shot MMLU** (`--nsub 10`, 1369 reqs) | Fig. 6 | 1 | `72.83 ± 0.62` | `112.44 ± 0.22` | `18.80` | `12.18` | **1.54×** | **85.06%** / 0.00% | `0.437` / `0.438` | `788,848` / `788,848` |
| **20-shot HellaSwag** (200 reqs, `sgl.select`) | Fig. 5, 13, Blog 1 | 64 | `4.08 ± 0.18` | `89.49 ± 0.93` | `49.03` | `2.24` | **21.94×** | **98.02%** / 0.00% | `0.730` / `0.735` | `984,172` / `984,172` |
| **20-shot HellaSwag** (200 reqs, `sgl.select`) | Fig. 6 | 1 | `22.95 ± 0.31` | `95.27 ± 2.27` | `8.72` | `2.10` | **4.15×** | **98.12%** / 0.00% | `0.730` / `0.735` | `984,172` / `984,172` |
| **Multi-turn chat (short)** (20 convs, 4 turns, 4–8 tok) | Fig. 5, 8(c), 13, Blog 1 | 64 | `4.07 ± 0.53` | `7.36 ± 0.14` | `4.97` | `2.72` | **1.83×** | **60.43%** / 0.00% | n/a | `78,343` / `78,343` |
| **Multi-turn chat (short)** (20 convs, 4 turns, 4–8 tok) | Fig. 6 | 1 | `11.50 ± 0.21` | `15.13 ± 0.07` | `1.74` | `1.32` | **1.32×** | **60.46%** / 0.00% | n/a | `78,343` / `78,343` |
| **Multi-turn chat (long)** (20 convs, 4 turns, 256–512 tok) | Fig. 5, 13, Blog 1 | 64 | `47.42 ± 0.59` | `54.94 ± 0.59` | `0.42` | `0.36` | **1.16×** | **74.35%** / 0.00% | n/a | `124,057` / `124,057` |
| **Multi-turn chat (long)** (20 convs, 4 turns, 256–512 tok) | Fig. 6 | 1 | `430.14 ± 0.36` | `437.29 ± 0.16` | `0.05` | `0.05` | **1.02×** | **74.36%** / 0.00% | n/a | `124,058` / `124,057` |

**Correctness & token-conservation sanity checks:**
- Across every workload and parallelism setting, `cached_tokens + new_tokens` is conserved between `reuse_on_lpm` and `reuse_off` (identical down to the exact token on 7/8 cells, differing by 1 token out of 124,057 on `mt_long p1`).
- Every `reuse_off` trial reports `cached_tokens == 0` (`hit_rate == 0.00%`), confirming `--model-mode no-cache` cleanly disables cross-request prefix reuse while preserving within-request decode KV caching.
- MMLU and HellaSwag accuracies match within `0.001`–`0.005` between `reuse_on_lpm` and `reuse_off` (minor FP16 rounding differences in cached vs uncached attention).

## Comparison with the Paper and Discrepancy Analysis

1. **Qualitative shape matches SGLang NeurIPS 2024 (Sec. 6.2, Fig. 5, Fig. 6, Fig. 8(c)):**
   - **Few-shot workloads benefit strongly:** MMLU (`4.59×` throughput at `p64`, `1.54×` latency at `p1`) and HellaSwag (`21.94×` throughput at `p64`, `4.15×` latency at `p1`) decode 0–1 tokens per request, so skipping 85%–98% of prompt prefill translates directly into large end-to-end speedups.
   - **Short multi-turn chat sees clear gains (`1.83×` at `p64`, `1.32×` at `p1`):** Reusing growing 4-turn histories (`60.4%` hit rate) eliminates most prefill work while decode stays short (4–8 tokens/turn).
   - **Long multi-turn chat stays close to 1× (`1.16×` at `p64`, `1.02×` at `p1`):** Even though RadixAttention achieves a **74.35% cache hit rate**, generating 256–512 tokens per turn across 4 turns (~30K total decode tokens) makes end-to-end runtime overwhelmingly decode-bound—especially at `--parallel 1`, where saving ~7 s of prefill is only 1.6% of the 437 s total runtime. This matches the paper's explanation verbatim.
2. **Cache hit rates fall squarely inside the paper's Fig. 13 band (50%–99%):**
   - Our measured hit rates span **60.4% (multi-turn short) → 74.4% (multi-turn long) → 85.0% (MMLU) → 98.1% (HellaSwag)**.
3. **Why absolute ratios differ from the paper's 6.4× / 3.7× / 5× headlines:**
   - **Different comparison axis:** Paper Fig. 5 (`up to 6.4×`), Fig. 6 (`up to 3.7×`), and Blog Fig. 1 (`up to 5×`) are *cross-system* ratios comparing full SGLang against vLLM 0.2.5, Guidance 0.1.8, LMQL, and TGI 1.3.0, whereas Stage 1 isolates *within-SGLang* prefix reuse on vs off (`reuse_on_lpm` vs `--model-mode no-cache`).
   - **Why HellaSwag `p64` reaches `21.94×` in on/off ablation:** HellaSwag evaluates 200 questions × 4 endings (`800` `sgl.select` calls) with `98.02%` two-level prefix sharing (`964,698` cached vs `19,474` new tokens) and computes `return_normalized_logprob=True`. Under `reuse_off`, all `984,172` tokens undergo full prefill + log-probability scoring, whereas `reuse_on_lpm` computes only 2% of those tokens.
   - **Hardware & KV capacity (A100 80GB vs A10G 24GB):** On A100 80GB (`mem_fraction_static=0.90` default), SGLang allocates `max_total_num_token ≈ 119,411` (~60 GB KV pool) versus `~16,000` tokens on an A10G 24GB. None of the four Stage 1 workloads suffer capacity-induced eviction on A100 80GB, so Stage 1 measures the *unpressured upper bound* of prefix reuse. In addition, SGLang v0.1.5 sets `max_prefill_num_token = max_total_num_token // 6 ≈ 19,901` on A100 80GB, which caused a `2.32 GiB` logits activation OOM during `hellaswag reuse_off p64` when an external process temporarily occupied 3.11 GiB; running on an idle GPU with `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` resolved it with zero CLI changes.
   - **Transition to Stage 2:** Because Stage 1 on A100 80GB operates far below KV eviction pressure, **Stage 2** explicitly sweeps `--mem-fraction-static` (starting at `0.30` ≈ 17K KV tokens to emulate A10G-class capacity, and `0.24` ≈ 9K tokens) alongside competing agent sessions, distinct prefix working sets, and intervening tool delays.
