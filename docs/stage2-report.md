# Stage 2 Report: Controlled Agent-Workload Diagnosis & Stage 3 Gate

This report summarizes the 100 real measured trials recorded in `results/raw/stage2.jsonl` (plotted into `results/plots/stage2_*.svg` by [plot_stage2.py](../scripts/analysis/plot_stage2.py)) on the pinned SGLang v0.1.5 server (`501f94444529bad2ea944a42c7c38deae986b827`, `NousResearch/Llama-2-7b-chat-hf` FP16, single NVIDIA A100 80GB PCIe). Every trace passed exact Llama-2 tokenizer prefix verification (`prefix_match_verified: true`, `output_check_failures: 0`), and every on/off pair ran under identical `max_total_num_token` KV budgets and `--stream-interval 1`.

## Summary of Measured Sweeps

### 1. Shared Prefix Length (`prefix_length`, single-turn burst `s=16, c=16, kv=46,753`)
| Config | `reuse_on_lpm` TTFT p50 | `reuse_off` TTFT p50 | Speedup | Hit Rate (on / theo) |
| --- | ---: | ---: | ---: | ---: |
| `p0_t1_s16_c16` | `1320.4 ms` | `529.7 ms` | `0.40×` | `0.0%` / `12.4%` |
| `p1024_t1_s16_c16` | `1369.9 ms` | `1272.3 ms` | `0.93×` | `0.0%` / `88.6%` |
| `p2048_t1_s16_c16` | `2153.0 ms` | `2080.7 ms` | `0.97×` | `0.0%` / `91.1%` |
| `p3072_t1_s16_c16` | `2928.0 ms` | `2919.0 ms` | `1.00×` | `12.3%` / `92.0%` |

*Diagnosis (Cold-Burst Insert-on-Finish Stampede):* In pinned SGLang v0.1.5, `RadixCache.insert()` executes only when a request completes (`model_rpc.py:426`). When 16 single-turn sessions sharing a cold system prompt arrive simultaneously, they are batched together before any prefix is inserted, yielding `0.0%`–`12.3%` reuse despite `88.6%`–`92.0%` theoretical sharing.

### 2. Trajectory Growth (`trajectory_turns`, `prefix=1024, s=16, g=1, c=16, d=0.2s, kv=46,753`)
| Turns | `reuse_on_lpm` TTFT p50 | `reuse_off` TTFT p50 | Speedup | Hit Rate (on / theo) | Throughput (on / off req/s) | Session p50 (on / off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `1278.4 ms` | `1272.6 ms` | `1.00×` | `0.0%` / `88.6%` | `6.54` / `6.59` | `2.44` / `2.42 s` |
| `4` | `178.9 ms` | `1251.8 ms` | **7.00×** | **72.9%** / `91.5%` | `11.26` / `6.09` | `5.68` / `10.50 s` |
| `8` | `186.9 ms` | `1277.3 ms` | **6.83×** | **85.6%** / `92.9%` | `12.99` / `5.50` | `9.85` / `23.28 s` |

*Diagnosis:* Once KV capacity comfortably holds the working set (`46,753` KV tokens), multi-turn trajectory growth unlocks large steady-state reuse (`72.9%`–`85.6%` hit rate), slashing TTFT p50 by **6.83×–7.00×** and session completion time by up to **2.36×**.

### 3. Concurrency under A10G-Class KV Budget (`concurrency`, `prefix=1024, t=4, s=32, g=8, kv=16,075`)
| Concurrency | `reuse_on_lpm` TTFT p50 | `reuse_off` TTFT p50 | Speedup | Hit Rate | RPS (on / off) | Errors (on / off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `18652.7 ms` | `22313.9 ms` | `1.20×` | `81.6%` | `1.52` / `1.35` | `0` / `0` |
| `4` | `4385.3 ms` | `7230.5 ms` | `1.65×` | `82.1%` | `5.71` / `3.83` | `0` / `0` |
| `16` | `866.6 ms` | `3447.4 ms` | **3.98×** | `81.5%` | `13.69` / `5.90` | `0` / `0` |
| `32` | `317.6 ms`* | `3785.7 ms` | — | `81.8%` | `0.25` / `5.15` | **32 (`cuda_oom`)** / `0` |

*Diagnosis (Radix-Pinning Decode OOM under Uncontrolled Concurrency):* In `s2-concurrency-p1024_t4_s32_g8_c32_m026-reuse_on_lpm-r1`, prefix reuse allowed 24 active requests to pin `16,042 / 16,075` KV slots (`token usage = 1.00`, zero evictable leaves), triggering upstream SGLang's `Decode out of memory` (`infer_batch.py:219`) and failing 32 requests.

### 4. Tool Delay under Tight KV Capacity (`tool_delay`, `n=3` seeded repeats, `prefix=1536, t=4, s=24, g=8, c=5, r=4.0, kv=12,846`)
| Tool Delay | `reuse_on_lpm` TTFT p50 | `reuse_off` TTFT p50 | Speedup | Hit Rate (on / theo) | RPS (on / off) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0 s` | `4158.8 ± 247.4 ms` | `5171.8 ± 14.1 ms` | `1.24×` | **36.7 ± 3.9%** / `87.6%` | `3.74` / `3.14` |
| `0.5 s` | `3705.9 ± 308.4 ms` | `4793.8 ± 393.0 ms` | `1.29×` | **40.2 ± 2.7%** / `87.6%` | `3.73` / `3.18` |
| `2.0 s` | `2764.8 ± 406.2 ms` | `3645.5 ± 341.7 ms` | `1.32×` | **39.8 ± 11.8%** / `87.6%` | `3.61` / `3.20` |
| `5.0 s` | `447.6 ± 43.1 ms` | `1256.7 ± 46.4 ms` | `2.81×` | **46.5 ± 4.3%** / `87.6%` | `3.61` / `3.10` |

*Diagnosis:* Across all tool delays under `12,846` KV tokens, competing sessions from 8 distinct prefix groups cap achieved hit rate at **36.7%–46.5%** (losing **41–51 percentage points** relative to the `87.6%` theoretical ceiling). Shorter delays (`0.0–2.0 s`) keep the admission queue saturated so TTFT speedup shrinks to **1.24×–1.32×**; at `5.0 s`, lower arrival pressure drains client queueing (`p50 = 448 ms`), yet hit rate still stalls below half of theoretical capacity.

### 5. Cache Pressure: Distinct-Prefix Working Set (`cache_pressure_workset`, `n=3` seeded repeats, `prefix=1536, t=4, s=24, c=5, d=0.5s, kv=12,846`)
| Distinct Prefix Groups | `reuse_on_lpm` TTFT p50 | `reuse_off` TTFT p50 | Speedup | Hit Rate (on / theo) | RPS (on / off) | Session p50 (on / off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `g = 1` | `2732.9 ± 313.7 ms` | `5526.9 ± 42.2 ms` | **2.02×** | **91.0 ± 0.0%** / `94.0%` | `5.66` / `3.39` | `14.63` / `24.62 s` |
| `g = 4` | `2997.3 ± 45.6 ms` | `5571.2 ± 25.3 ms` | **1.86×** | **88.0 ± 0.1%** / `91.3%` | `5.30` / `3.38` | `15.75` / `24.66 s` |
| `g = 12` | `4905.4 ± 198.7 ms` | `5559.7 ± 17.5 ms` | **1.13×** | **20.4 ± 4.3%** / `84.0%` | `3.64` / `3.37` | `22.72` / `24.73 s` |
| `g = 24` | `5579.9 ± 32.4 ms` | `5551.4 ± 28.6 ms` | **0.99×** | **0.7 ± 0.0%** / `73.1%` | `3.33` / `3.38` | `25.02` / `24.64 s` |

### 6. Cache Pressure: Configured KV Capacity (`cache_pressure_capacity`, `n=3` seeded repeats, `prefix=1536, t=4, s=24, g=12, c=5, d=0.5s`)
| `mem_fraction_static` (`KV tokens`) | `reuse_on_lpm` TTFT p50 | `reuse_off` TTFT p50 | Speedup | Hit Rate (on / theo) | RPS (on / off) | Session p50 (on / off) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.24` (`12,846`) | `5058.7 ± 305.7 ms` | `5858.6 ± 361.5 ms` | `1.16×` | **18.9 ± 6.6%** / `84.0%` | `3.56` / `3.01` | `23.55` / `28.10 s` |
| `0.26` (`16,075`, A10G equiv.) | `4572.4 ± 111.3 ms` | `5584.7 ± 9.7 ms` | `1.22×` | **35.0 ± 0.5%** / `84.0%` | `3.95` / `3.36` | `20.98` / `24.80 s` |
| `0.35` (`30,607`) | `2394.7 ± 59.8 ms` | `5516.4 ± 148.8 ms` | **2.30×** | **84.6 ± 0.0%** / `84.0%` | `5.75` / `3.14` | `14.77` / `25.02 s` |
| `0.85` (`111,338`) | `2402.2 ± 25.9 ms` | `5609.6 ± 126.9 ms` | **2.34×** | **84.6 ± 0.0%** / `84.0%` | `5.86` / `3.49` | `14.39` / `23.85 s` |

### 7. Optional Fixed-Arrival-Rate Saturation (`arrival_rate`, `prefix=1536, t=4, s=24, g=8, c=5, d=1.5s, kv=12,846`)
Across arrival rates `2.0`, `4.0`, and `8.0` sessions/s, hit rate stays bounded at `50.8%`–`54.4%` (vs `87.6%` theoretical), yielding `1.26×`–`2.10×` TTFT speedup (`2201–3061 ms` on vs `3850–4629 ms` off).

---

## Stage 2 → Stage 3 Gate Diagnosis

> **Named Bottleneck (from measured rows):** Under finite A10G-class and constrained KV capacity (`12,846`–`16,075` tokens), competing multi-turn agent sessions whose combined distinct-prefix working set exceeds KV capacity suffer **severe LRU prefix thrashing** when admitted round-robin in FCFS order across turns. Specifically, in `s2-cache_pressure_workset-p1536_t4_s24_g12_c5_d0p5_m024-reuse_on_lpm-r{1,2,3}` and `s2-cache_pressure_workset-p1536_t4_s24_g24_c5_d0p5_m024-reuse_on_lpm-r{1,2,3}`, achieved cache hit rate plunges from **`91.0%`** (`g=1`) and **`88.0%`** (`g=4`) to **`20.4 ± 4.3%`** (`g=12`, vs `84.0%` theoretical) and **`0.7 ± 0.0%`** (`g=24`, vs `73.1%` theoretical), collapsing TTFT p50 speedup from **`2.02×`** to **`1.13×`** and **`0.99×`** (and degrading `g=24` p95 TTFT to `6385.7 ms` vs `6150.5 ms` with `reuse_off`). Expanding KV capacity from `12,846`/`16,075` tokens (`s2-cache_pressure_capacity-p1536_t4_s24_g12_c5_d0p5_m{024,026}-reuse_on_lpm-r{1,2,3}`, hit rates `18.9%` and `35.0%`) to `30,607` tokens (`m035`, hit rate `84.6%`) confirms that capacity-induced LRU eviction—not lack of prefix sharing—is the exact cause.

**Gate Verdict: PASSED.** Stage 3 is authorized to evaluate a lightweight front-end age-capped prefix-aware admission heuristic targeting this LRU prefix-thrashing bottleneck against `reuse_off`, stock SGLang `lpm`, and a matched FCFS admission queue.
