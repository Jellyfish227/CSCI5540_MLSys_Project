# Stage 3 Report: Age-Capped Prefix-Aware Front-End Admission

Following the bottleneck named in [stage2-report.md](stage2-report.md), Stage 3 evaluates a lightweight front-end admission heuristic ([scripts/stage3/admission.py](../scripts/stage3/admission.py)) on the exact same pinned SGLang v0.1.5 server (`501f94444529bad2ea944a42c7c38deae986b827`) with zero modifications to the cache manager, attention kernels, or serving engine. All 63 real measured trials are recorded in `results/raw/stage3.jsonl` and plotted into `results/plots/stage3_comparison.svg` and `results/plots/stage3_age_ablation.svg`.

## Heuristic Design

Operating solely over currently ready requests (no future lookahead) while preserving per-session turn dependencies and simulated tool delays, `PrefixAgeAdmissionPolicy` maintains bounded LRU recency maps (`recent_window`) of recently completed `session_id`s and `prefix_group`s as a **residency estimate**:
1. **Starvation guard (`age_cap_s`):** If any ready request has waited `>= age_cap_s`, admit the oldest overdue request first.
2. **Locality preference:** Otherwise, prefer ready turns matching a recently completed `session_id` (multi-turn history + shared prefix), then a recently completed `prefix_group` (cross-session shared system/tool prefix), falling back to FCFS for cold prefixes.

All TTFT and latency numbers start at **request eligibility** (`t_eligible`) and therefore fully include front-end proxy waiting costs.

## Four-Way Controlled Comparison (`n = 3` Seeded Repeats Each)

| Scenario (`KV tokens`) | Condition | Hit Rate (%) | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (req/s) | Session p50 (s) | Max Queue Wait (s) | OOM Runs (Errors) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`workset_g12_m024`** (`12,846`) | `reuse_off` (FCFS, c=5) | `0.0 ± 0.0` | `5538.3 ± 28.2` | `6153.1 ± 78.3` | `3.39 ± 0.02` | `24.57 ± 0.11` | `5.74 ± 0.05` | `0/3 (0)` |
| *(24 sess, 12 groups, 1536 tok)* | `reuse_on_stock_lpm` (direct) | `64.5 ± 1.1` | `685.4 ± 122.4` | `5049.5 ± 519.9` | `2.08 ± 2.37` | `9.49 ± 2.97` | `0.05 ± 0.00` | **2/3 (42)** |
| | `reuse_on_fcfs_proxy` (c=5) | `16.5 ± 4.5` | `5063.7 ± 162.4` | `5793.3 ± 282.1` | `3.62 ± 0.11` | `22.98 ± 0.78` | `5.70 ± 0.18` | `0/3 (0)` |
| | **`reuse_on_prefix_age`** (c=5, cap=8s) | **`81.3 ± 0.9`** | **`453.3 ± 12.8`** | `9598.4 ± 161.7` | **`4.73 ± 0.06`** | **`15.55 ± 0.23`** | `10.33 ± 0.17` | **`0/3 (0)`** |
| **`a10g_g12_m026`** (`16,075`, A10G equiv.) | `reuse_off` (FCFS, c=5) | `0.0 ± 0.0` | `5545.3 ± 46.3` | `6135.1 ± 25.9` | `3.38 ± 0.03` | `24.63 ± 0.19` | `5.75 ± 0.09` | `0/3 (0)` |
| *(24 sess, 12 groups, 1536 tok)* | `reuse_on_stock_lpm` (direct) | `45.6 ± 0.0` | `1080.5 ± 84.8` | `1667.1 ± 84.4` | `0.14 ± 0.00` | `n/a` | `0.09 ± 0.05` | **3/3 (72)** |
| | `reuse_on_fcfs_proxy` (c=5) | `33.2 ± 1.4` | `4603.6 ± 42.6` | `5698.1 ± 679.6` | `3.84 ± 0.16` | `21.67 ± 1.01` | `6.01 ± 1.06` | `0/3 (0)` |
| | **`reuse_on_prefix_age`** (c=5, cap=8s) | **`84.6 ± 0.0`** | **`354.2 ± 78.9`** | `8829.0 ± 385.7` | **`5.29 ± 0.28`** | **`14.05 ± 1.03`** | `9.48 ± 0.45` | **`0/3 (0)`** |
| **`tool_delay_g8_m024`** (`12,846`) | `reuse_off` (FCFS, c=5) | `0.0 ± 0.0` | `4477.4 ± 252.7` | `6585.5 ± 955.6` | `3.25 ± 0.16` | `22.69 ± 1.74` | `6.09 ± 1.14` | `0/3 (0)` |
| *(24 sess, 8 groups, r=4/s, d=0.5s)* | `reuse_on_stock_lpm` (direct) | `62.1 ± 5.9` | `409.0 ± 10.3` | `3187.7 ± 1486.5` | `4.10 ± 3.18` | `9.83 ± 0.78` | `0.01 ± 0.00` | **1/3 (24)** |
| | `reuse_on_fcfs_proxy` (c=5) | `39.3 ± 5.3` | `3687.3 ± 633.3` | `4876.9 ± 410.1` | `3.80 ± 0.35` | `18.90 ± 2.46` | `4.68 ± 0.46` | `0/3 (0)` |
| | **`reuse_on_prefix_age`** (c=5, cap=8s) | **`76.7 ± 2.7`** | **`542.4 ± 100.9`** | `8574.0 ± 198.6` | **`4.71 ± 0.17`** | **`13.45 ± 2.03`** | `8.62 ± 0.03` | **`0/3 (0)`** |
| **`workset_g24_m024`** (`12,846`) | `reuse_off` (FCFS, c=5) | `0.0 ± 0.0` | `5580.0 ± 44.2` | `6236.8 ± 142.1` | `3.37 ± 0.02` | `24.74 ± 0.20` | `5.76 ± 0.05` | `0/3 (0)` |
| *(24 unique prefixes — boundary case)* | `reuse_on_stock_lpm` (direct) | `20.3 ± 9.4` | `3121.4 ± 442.3` | `8584.2 ± 3594.2` | `1.89 ± 1.87` | `15.62 ± 4.16` | `0.05 ± 0.01` | **2/3 (32)** |
| | `reuse_on_fcfs_proxy` (c=5) | `0.7 ± 0.0` | `5612.1 ± 93.0` | `6701.6 ± 913.4` | `3.31 ± 0.11` | `25.25 ± 0.97` | `6.25 ± 0.75` | `0/3 (0)` |
| | `reuse_on_prefix_age` (c=5, cap=8s) | `8.8 ± 2.0` | `3616.3 ± 1832.5` | `9474.2 ± 615.5` | `3.34 ± 0.29` | `24.11 ± 0.99` | `9.99 ± 0.52` | `0/3 (0)` |

## Age-Cap Fairness Ablation (`workset_g12_m024`, `n = 3` Seeded Repeats)

| `age_cap_s` | Hit Rate (%) | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (req/s) | Session p50 (s) | Max Queue Wait (s) | Age-Cap Activations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Matched FCFS (`c=5`)* | `16.5 ± 4.5` | `5063.7 ± 162.4` | `5793.3 ± 282.1` | `3.62 ± 0.11` | `22.98 ± 0.78` | `5.70 ± 0.18` | `0.0` |
| **`2.0 s`** | `32.8 ± 2.1` | `4453.1 ± 149.6` | **`5402.8 ± 110.5`** | `3.96 ± 0.07` | `20.83 ± 0.28` | **`5.08 ± 0.13`** | `86.0` |
| **`5.0 s`** | `62.4 ± 1.9` | `1856.7 ± 33.4` | `7358.2 ± 530.1` | `4.33 ± 0.12` | `18.77 ± 0.18` | `7.82 ± 0.07` | `36.3` |
| **`8.0 s`** | **`80.7 ± 0.1`** | **`462.5 ± 3.8`** | `9685.2 ± 244.6` | **`4.69 ± 0.06`** | `15.70 ± 0.24` | `10.43 ± 0.25` | `10.0` |
| **`15.0 s`** | `81.8 ± 1.6` | `645.5 ± 39.0` | `10409.9 ± 540.2` | `4.58 ± 0.14` | `15.20 ± 0.37` | `15.73 ± 0.09` | `4.0` |
| **`no_cap`** | `82.7 ± 0.0` | `542.4 ± 120.4` | `9639.7 ± 551.2` | `4.73 ± 0.10` | `14.57 ± 0.52` | `15.38 ± 0.48` | `0.0` |

## Key Stage 3 Findings (Including Fairness Costs and Negative Boundary)

1. **Strong recovery of cache reuse and reliability under cross-session sharing:** Across `workset_g12_m024`, `a10g_g12_m026`, and `tool_delay_g8_m024`, `reuse_on_prefix_age` boosts cache hit rate from `16.5%–39.3%` (matched FCFS) to **`76.7%–84.6%`** (reaching 100% of the infinite-cache `84.6%` ceiling on the A10G-sized `16,075`-token pool), lowers median TTFT (including proxy wait) by **6.8×–13.0×**, increases throughput by **+24%–38%**, and achieves **0/27 OOM errors** whereas unthrottled `reuse_on_stock_lpm` suffers `Decode out of memory` in **8/12 runs (`170` failed requests)**.
2. **Smooth fairness–efficiency Pareto frontier via `age_cap_s`:** At `age_cap = 2.0 s`, the heuristic strictly dominates matched FCFS on every metric simultaneously—including lower `TTFT p95` (`5.40 s` vs `5.79 s`) and lower `max queue wait` (`5.08 s` vs `5.70 s`). At `age_cap = 8.0 s`, it captures **97.6%** of uncapped hit rate (`80.7%` vs `82.7%`) and **99.2%** of uncapped throughput (`4.69` vs `4.73 req/s`) while reducing worst-case queue waiting by **32%** (`10.43 s` vs `15.38 s`), at the honest cost of higher `TTFT p95` (`9.69 s` vs `5.79 s` FCFS).
3. **Honest negative/boundary finding (`workset_g24_m024`, zero cross-session sharing):** When all 24 sessions have unique prefixes (`g = 24`) and pause for `0.5 s` tool delays, work-conserving `prefix_age` raises hit rate only slightly (`0.7% → 8.8%`) with flat throughput (`3.34` vs `3.31 req/s`) and higher `TTFT p95` (`9.47 s` vs `6.70 s`), because open admission slots immediately pull in cold sessions during sleeping turns and evict paused histories. Solving pure single-session tool-pause eviction requires non-work-conserving slot reservation or server-side KV TTL/pinning.
