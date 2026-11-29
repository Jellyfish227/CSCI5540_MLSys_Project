# Stage 4C Evaluation & Two-Era RQ1–RQ4 Synthesis Report (`Qwen/Qwen3.5-9B` + SGLang `0.5.10.post1`)

> **Acceptance Verdict: PASSED.** All **102 / 102** Stage 4C measured runs (`results/raw/stage4c_evaluation.jsonl`, `n=3` seeded repeats on every cell) completed with **0 errors, 0 OOMs, 0 timeouts, and 0 output-check failures** on dedicated GPU 1 (`NVIDIA A100 80GB PCIe Gen4 ×16`). Combined with Track A (`211` runs) and Track B Stages 4A–4B (`6 + 102` runs), the project now rests on **421 real hardware measurements** spanning two LLM serving eras.

---

## 1. Stage 4C Seven-Baseline Comparison (`n=3` Mean, All Latencies Include Proxy Wait)

All four scenarios run on `Qwen/Qwen3.5-9B` (BF16, `sglang==0.5.10.post1`, `max_mamba_cache_size=36`, `max_total_tokens=262,144`, `page_size=64` for `extra_buffer`; `hicache_ratio=3.0`, `direct` IO, `write_through` for `HiCache`).

### 1.1 `slot_thrash_g12` (`L=8K, 4t, 32s, g=12`, Theo Hit `88.4%`)

| Condition | Hit % | p50 TTFT (ms) | p95 TTFT (ms) | Max Queue Wait (s) | Throughput (req/s) | Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reuse_off` | `0.0%` | `21,706` | `25,191` | `23.67` | `1.28` | `0` |
| `fcfs_proxy_l1` (`c=6`) | `30.9%` | `15,949` | `21,595` | `21.06` | `1.66` | `0` |
| `prefix_age_l1` (`cap=8s`) | `53.5%` | `11,694` | `15,263` | `13.96` | `2.33` | `0` |
| `hybrid_value_age_l1` (`cap=8s`) | `53.8%` | `11,865` | `16,236` | `15.42` | `2.34` | `0` |
| `stock_l1_direct` (`lpm`) | `80.4%` | **`1,460`** | `20,035` | `0.12` | `4.15` | `0` |
| `stock_hicache_direct` | `81.7%` | `1,764` | `19,378` | `0.16` | `4.35` | `0` |
| **`hybrid_value_age_hicache`** | **`87.0%`** | `2,588` | **`14,118`** | `14.63` | **`4.60`** | **`0`** |

- **Takeaway**: Pairing age-capped hybrid admission with L2 `HiCache` achieves the **highest hit rate (`87.0%`, 98.4% of theoretical bound)**, **highest throughput (`4.60 req/s`, +5.7% vs `stock_hicache`, +10.8% vs `stock_l1`, 3.59× vs `reuse_off`)**, and **lowest p95 tail latency (`14.12s`, -27.1% vs `stock_hicache`, -29.5% vs `stock_l1`)** across all 7 conditions.

### 1.2 `mixed_depth_1k_16k` (`8×16K` Deep Agents `4t` + `48×1K` Shallow Noise, `d=0.8s`)

| Condition | Overall Hit % | Deep-16K Hit % | Deep-16K p50 (ms) | Shallow-1K p50 (ms) | Overall p50 / p95 (ms) | RPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reuse_off` | `0.0%` | `0.0%` | `8,713` | `13,810` | `13,328` / `17,907` | `1.40` |
| `fcfs_proxy_l1` | `34.1%` | `37.6%` | `5,289` | `13,178` | `12,581` / `17,197` | `1.94` |
| `prefix_age_l1` (`cap=8s`) | `34.1%` | `37.6%` | `5,277` | `13,187` | `12,606` / `17,394` | `1.94` |
| `hybrid_value_age_l1` (`cap=8s`) | `33.2%` | `36.5%` | `5,299` | `13,169` | `12,569` / `17,162` | `1.93` |
| `stock_l1_direct` (`lpm`) | `59.1%` | `65.1%` | `1,426` | **`19,871`** *(starved)* | `18,381` / `21,011` | `2.62` |
| `stock_hicache_direct` | **`67.6%`** | **`74.4%`** | **`889`** | `15,385` | `13,720` / `17,437` | **`3.43`** |
| **`hybrid_value_age_hicache`** | **`67.6%`** | **`74.4%`** | `1,147` | **`13,603`** | **`12,510`** / **`15,149`** | `3.16` |

- **Takeaway**: `stock_l1_direct` protects deep agents by starving shallow 1K requests (`19.87s` p50, `21.01s` p95). `stock_hicache_direct` restores 100% theoretical deep reuse (`74.4%`, `889ms` deep p50, `3.43 req/s`), and adding `hybrid_value_age` on top keeps 100% deep hit while cutting **overall p95 by -13.1% (`17.44s → 15.15s`)**, overall p50 (`13.72s → 12.51s`), and shallow 1K p50 (`15.39s → 13.60s`) for a 7.9% RPS trade-off.

### 1.3 `hicache_unique_g24` (`24` Unique 16K Sessions, `4t`, `d=2.0s`, Theo Hit `74.4%`)

| Condition | Hit % | p50 TTFT (ms) | p95 TTFT (ms) | Throughput (req/s) | Key Behavior |
| --- | ---: | ---: | ---: | ---: | --- |
| `reuse_off` | `0.0%` | `29,031` | `33,080` | `0.68` | Pure recompute baseline |
| `fcfs_proxy_l1` / `prefix_age_l1` / `hybrid_value_age_l1` | `0.0%` | `30,109–30,537` | `34,391–35,308` | `0.65–0.66` | L1 front-end proxies cannot rescue unique `g=24` |
| `stock_l1_direct` (`lpm`) | `61.2%` | **`1,467`** | **`49,092`** *(severe starvation)* | `1.42` | Engine drains active cohorts while starving cold ones |
| `stock_hicache_direct` | **`74.4%`** | `2,145` | `32,772` | `1.92` | 100% ceiling, -33.2% p95 vs `stock_l1` |
| **`hybrid_value_age_hicache`** | **`74.4%`** | `2,308` | **`29,075`** | **`1.94`** | **Lowest p95 (-11.3% vs `stock_hicache`, -40.8% vs `stock_l1`) & highest RPS** |

### 1.4 `boundary_short_unique` (Honest Negative Boundary: `L=2K, 2t, g=24` Unique, `d=1.5s`, Theo Hit `48.6%`)

| Condition | Hit % | p50 TTFT (ms) | p95 TTFT (ms) | Throughput (req/s) |
| --- | ---: | ---: | ---: | ---: |
| `reuse_off` | `0.0%` | `3,946` | `5,552` | `3.81` |
| `fcfs_proxy_l1` | `0.0%` | `4,239` | `5,713` | `3.78` |
| `hybrid_value_age_l1` | `19.6%` | `3,436` | `6,479` | `4.25` |
| `stock_l1_direct` | `23.6%` | `2,280` | `5,873` | `4.60` |
| **`stock_hicache_direct` (Winner)** | **`48.6%`** | **`1,503`** | **`5,490`** | **`5.22`** |
| `hybrid_value_age_hicache` | `48.6%` | `2,572` | `6,538` | `5.14` |

- **Honest Boundary Verdict**: When prompts are short (`2K`) and `HiCache` reload is tiny (`~64 MiB` KV + `48 MiB` Mamba), `stock_hicache_direct` has minimal starvation (`5.49s` p95), so adding front-end admission queueing only adds wait overhead (`1.50s → 2.57s` p50, `5.49s → 6.54s` p95).

---

## 2. Fairness & Depth-Weighting Ablation on `mixed_depth_1k_16k` (L1-Only, `n=3`)

| Config (`mixed_depth_1k_16k`, L1-only) | Overall Hit % | Deep-16K Hit % | Deep-16K p50 (ms) | Shallow-1K p50 (ms) | Overall p95 (ms) | Max Wait (s) | RPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fcfs_proxy_l1` | `34.1%` | `37.6%` | `5,289` | `13,178` | `17,197` | `18.15` | `1.94` |
| `cap=2.0s` (`dw=1`) | `34.1%` | `37.6%` | `5,292` | `13,188` | `17,218` | `18.19` | `1.94` |
| `cap=5.0s` (`dw=1`) | `34.1%` | `37.6%` | `5,943` | `15,106` | `20,021` | `20.91` | `1.73` |
| `cap=8.0s` (`dw=1`) | `34.1%` | `37.6%` | `5,293` | `13,262` | `16,939` | `18.29` | `1.93` |
| `cap=8.0s` (`dw=0`) | `33.2%` | `36.5%` | `5,276` | `13,222` | `17,156` | `18.20` | `1.93` |
| `cap=15.0s` (`dw=1`) | `31.1%` | `34.3%` | `6,256` | `17,933` | `19,763` | `19.68` | `1.87` |
| **`no_cap` (`dw=1`)** *(negative finding)* | **`16.9%`** | **`18.6%`** | `6,513` | **`41,600`** | **`43,165`** | **`43.27`** | **`1.62`** |

- **Honest Mechanistic Explanation**: Under L1-only `MambaRadixCache` with 8 unique deep sessions separated by `0.8s` tool pauses, a **work-conserving** front-end admission proxy (`c=6`) still pulls cold 1K shallow requests into open slots during the `0.8s` pause; removing `age_cap_s` (`no_cap`) does not stop tool-pause eviction—it only starves the remaining shallow requests (`41.6s` p50) and worsens deep hit rate (`37.6% → 18.6%`). This proves rigorously that protecting unique-prefix deep Mamba states across tool pauses requires **L2 `HiCache` offloading** (which immediately lifts `deep_hit` from `37.6% → 74.4%`) or engine-internal non-work-conserving TTL pinning (Continuum [5]) / FLOP-aware eviction (Marconi [3]).

---

## 3. Direct Answers to All Four Research Questions (RQ1–RQ4)

- **RQ1 (2024 Pure-Transformer Baseline — Track A, 211 runs)**: Reproduced RadixAttention's exact hierarchy on `SGLang v0.1.5 + Llama-2-7B` (`60.4%–98.1%` hit inside Fig. 13's `50%–99%` band; `4.59×` MMLU / `21.94×` HellaSwag vs `1.16×` decode-bound MT-Long), diagnosed capacity-induced single-pool KV LRU thrashing (`91.0% → 0.7%`) and v0.1.5 radix-pinning OOM (8/12 runs), and proved front-end `prefix_age` rescues shared-prefix regimes (`84.6%` hit, `13.0×` p50, 0 OOM) while failing on unique-prefix `g=24`.
- **RQ2 (2026 Hybrid Dual-Pool & Checkpoint Diagnosis — Track B Axis 1, 54 runs)**: On `Qwen/Qwen3.5-9B` (3:1 Gated DeltaNet + Full Attention, `32 KiB/tok` KV = 16× smaller than Llama-2, `48.1 MiB` per Mamba slot = `1,539` KV tokens), bottlenecks shift from KV-token capacity to **Mamba state-slot thrashing** (`89.2% → 0.0%` hit cliff with 79% KV free), **depth-blind LRU eviction** (1K bursts spike 16K deep-agent TTFT `3.84×`), and **sub-chunk checkpoint split cliffs** (`no_buffer` `0%` hit at `4K < 8K chunk`, rescued at `16K = 2× chunk`).
- **RQ3 (L1 vs L2 `HiCache` vs $O(N)$ Linear Recompute Phase Diagram — Track B Axis 2, 48 runs)**: Because 3:1 hybrid attention shrinks state transfer volume by 16×, L2 `HiMambaRadixCache` over PCIe Gen4 ×16 reloads 16K–64K state in `100–171ms` (`14×–39.8×` faster than recompute) and **completely solves Track A's zero-sharing `g=24` tool-delay cliff** (`0.0% → 74.4%` hit, **`13.1×–45.2×` faster p50 TTFT**, `2.66×–3.26×` RPS). However, at `L=32K c=4` (`1.4%` hit) and `L=64K` (`0.0%` hit), thrashing re-emerges as an **L2 Host-KV capacity cliff**.
- **RQ4 (2024 → 2026 Inversion & Hybrid Tier Coordination — Track B Stage 4C, 102 runs)**: Modern `SGLang 0.5.10.post1` eliminates v0.1.5's OOM crashes, making its internal `lpm` scheduler outperform L1-only front-end proxies on throughput/p50—**but at severe tail starvation (`p95=49.1s` on `g=24`, `sh_p50=19.9s` on `mixed_depth`)**. Pairing age-capped hybrid front-end admission with L2 `HiCache` (`hybrid_value_age_hicache`) resolves this trade-off on stressed long-context workloads: achieving **lowest p95 tail latency across all 3 stressed scenarios (`-11.3%` to `-27.1%` vs `stock_hicache`, `-27.9%` to `-40.8%` vs `stock_l1`)** alongside top hit rate (`87.0%`) and throughput (`4.60 req/s`) on `slot_thrash_g12`, while honestly degrading short unique workloads (`L=2K`) where `stock_hicache_direct` wins outright.
