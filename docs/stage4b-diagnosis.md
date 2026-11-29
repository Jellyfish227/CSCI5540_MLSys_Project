# Stage 4B Diagnosis Report & Stage 4C Gate (`Qwen/Qwen3.5-9B` + SGLang `0.5.10.post1`)

> **Gate Verdict: PASSED.** Across **102 real measured GPU runs** (`results/raw/stage4b_diagnosis.jsonl`, `0/102` errors, `0` OOMs, `0` output-check failures, `prefix_match_verified=True`), Stage 4B isolates three concrete 2026 hybrid-attention caching bottlenecks and quantifies the exact L1/L2 `HiCache` phase boundary, directly authorizing **Stage 4C**.

---

## 1. Platform & Calibration Summary (Stage 4A + 4B)

- **Model**: `Qwen/Qwen3.5-9B` (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, 32 layers = 24 Gated DeltaNet + 8 Full-Attention layers, 262K native context).
- **Engine**: Upstream `sglang==0.5.10.post1` (`torch==2.9.1+cu128`, `transformers==5.3.0`), `MambaRadixCache` + `HiMambaRadixCache` (`--hicache-io-backend direct`, `--hicache-write-policy write_through`).
- **Hardware**: 1× NVIDIA A100 80GB PCIe Gen4 ×16 (GPU 1), dual Intel Xeon Platinum 8480+, 503 GB Host DRAM.
- **Measured Per-Unit State Cost**:
  - Full-Attention KV: **`32.0 KiB / token`** (exactly **16.0× smaller** than Llama-2-7B's `512 KiB / token`).
  - Gated DeltaNet Recurrent State: **`48.1 MiB / checkpoint slot`** (FP32 SSM + conv1d = **`1,539` KV tokens per slot**).
  - Active Concurrency Coupling: Under `extra_buffer`, `max_running_requests ≈ max_mamba_cache_size // 5` (vs. `// 3` under `no_buffer`).

---

## 2. Axis 1 Findings (RQ2: Dual-Pool Imbalance, Slot Thrashing, Split Cliff & Mixed-Depth Eviction)

### 2.1 Dual-Pool Memory Ratio U-Curve (`s4b_mamba_ratio`, `mem=0.28`, `L=8K`, `g=12`, `4t`, `n=2`)

| `--mamba-full-memory-ratio` | Mamba Slots | KV Pool Tokens | `max_running` | Achieved Hit % (Theo `85.5%`) | p50 TTFT (ms) | RPS | Peak `mamba` / `kv` Usage | Run IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0.08` | `6` | `134,592` | `1` | `0.0%` | `29,076` | `0.77` | `0.67` / `0.07` | `s4b-mamba_ratio-r08-l1-rep{1,2}` |
| `0.20` | `15` | `120,448` | `3` | `0.0%` | `19,649` | `1.14` | `0.80` / `0.23` | `s4b-mamba_ratio-r20-l1-rep{1,2}` |
| `0.40` | `33` | `131,136` | `6` | `2.4%` | `16,737` | `1.26` | `0.73` / `0.42` | `s4b-mamba_ratio-r40-l1-rep{1,2}` |
| **`0.70` (Peak)** | **`37`** | **`85,824`** | **`7`** | **`15.2%`** | **`14,816`** | **`1.31`** | **`0.65` / `0.65`** | `s4b-mamba_ratio-r70-l1-rep{1,2}` |
| `0.90` (KV-starved) | `43` | `76,416` | `8` | `13.0%` | `14,411` | `1.41` | `0.56` / `0.73` | `s4b-mamba_ratio-r90-l1-rep{1,2}` |

- **Finding**: Static memory partitioning exhibits a clear dual-pool balance point around `ratio=0.70` (`mamba=0.65, kv=0.65`). Below `0.40`, **58%–93% of the Full-Attention KV pool sits completely idle** while Mamba-slot starvation crushes hit rate to `0.0%–2.4%`. Above `0.70`, KV tokens shrink and hit rate drops back to `13.0%`.

### 2.2 Named Bottleneck #1 — Slot-Bound Dual-Pool LRU Thrashing (`s4b_slot_thrashing`, `36` Mamba Slots, `262K` KV = 8 GB, `n=3`)

| Prefix Groups `g` | `reuse_off` p50 (ms) / RPS | `l1_mamba_radix` Hit % (Theo) | `l1_mamba_radix` p50 (ms) / RPS | Speedup (p50 / RPS) | Peak `kv` / `mamba` | Run IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `g = 4` | `21,676` / `1.28` | **`89.2%`** (`94.2%`) | **`4,330`** / **`4.89`** | **5.01× / 3.82×** | `0.15` / `0.67` | `s4b-slot_thrash-g04-*-rep{1..3}` |
| `g = 12` | `21,771` / `1.26` | **`30.2%`** (`88.4%`) | `15,672` / `1.69` | `1.39×` / `1.34×` | `0.21` / `0.67` | `s4b-slot_thrash-g12-*-rep{1..3}` |
| `g = 24` | `21,761` / `1.28` | **`12.6%`** (`79.7%`) | `19,296` / `1.40` | `1.13×` / `1.09×` | `0.21` / `0.67` | `s4b-slot_thrash-g24-*-rep{1..3}` |
| `g = 32` | `21,627` / `1.27` | **`0.0%`** (`73.9%`) | `22,246` / `1.26` | `0.97×` / `0.99×` | `0.21` / `0.67` | `s4b-slot_thrash-g32-*-rep{1..3}` |

- **Root Cause Verified in Source (`mamba_radix_cache.py:738-808`)**: Even with **79% of Full-Attention KV memory completely free (`kv_max=0.21`)**, exhausting the `36` Mamba slots triggers `evict_mamba()` → `_evict_leaf_node()`, which **cascades and frees all Full-Attention KV tokens** of the evicted session leaf, collapsing reuse from `89.2% → 0.0%`.

### 2.3 Named Bottleneck #2 — Depth-Blind LRU Eviction in Heterogeneous Agents (`s4b_mixed_depth`, `8` Deep 16K Agents + `K` Shallow 1K Noise, `n=3`)

| Shallow 1K Noise `K` | Overall Hit % | **Deep-16K Hit %** | **Deep-16K p50 TTFT (ms)** | Deep Slowdown vs `K=0` | Shallow p50 (ms) | Peak `kv` / `mamba` | Run IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `K = 0` | `55.9%` | **`55.9%`** | **`1,380`** | `1.00×` | n/a | `0.40` / `0.67` | `s4b-mixed_depth-k00-l1-rep{1..3}` |
| `K = 16` | `37.3%` | **`38.6%`** | **`4,830`** | **3.50× slower** | `10,434` | `0.40` / `0.67` | `s4b-mixed_depth-k16-l1-rep{1..3}` |
| `K = 48` | `33.2%` | **`36.5%`** | **`5,298`** | **3.84× slower** | `13,287` | `0.40` / `0.67` | `s4b-mixed_depth-k48-l1-rep{1..3}` |
| `K = 96` | `31.2%` | **`37.6%`** | **`5,082`** | **3.68× slower** | `17,947` | `0.40` / `0.67` | `s4b-mixed_depth-k96-l1-rep{1..3}` |

- **Finding**: Because a 1K one-shot request occupies the exact same `48.1 MiB` Mamba slot as a 16K deep multi-turn agent, depth-blind LRU allows shallow bursts to evict expensive 16K checkpoints (destroying 16× more prefill FLOPs per slot) while **60% of the KV pool remains idle** — inflating deep-agent median TTFT by **3.5×–3.8×**.

### 2.4 Checkpoint Split Cliff & Chunked-Prefill Interaction (`s4b_split_strategy` + Stage 4A Probe)

- At sub-chunk prefix length `L = 4096 < chunked_prefill_size (8192)` (Stage 4A), `no_buffer (V1)` suffers a **permanent `0.0%` hit rate** on shared-prefix splits (`0% / 0% / 0%`), whereas `extra_buffer (V2)` recovers **`94.1%`** on sibling #2.
- Surprisingly, at `L = 16384 = 2 × chunked_prefill_size (8192)` (`s4b_split_strategy`), `cache_unfinished_req()` implicitly inserts chunk-boundary Mamba checkpoints at `8192` and `16384`, rescuing `no_buffer` to **`84.8%` hit (`352ms` p50, `mamba_max=0.17`)** — outperforming `extra_buffer` (`84.8%` hit, `608ms` p50, `mamba_max=0.33`)! Thus `extra_buffer` is essential specifically for **unaligned / sub-chunk** branching prefixes.

---

## 3. Axis 2 Findings (RQ3: L1 vs. L2 `HiCache` vs. Linear Recompute Phase Diagram)

### 3.1 2D `(L, c)` Phase Grid (`s4b_hicache_phase`, `24` Unique Sessions [`16` at 64K], `40` L1 Mamba Slots, `327K` L1 KV, `819K` L2 Host KV)

| `(L, c)` | `reuse_off` p50 (ms) / RPS | `l1_only` Hit % / p50 (ms) / RPS | **`l1_l2_hicache` Hit % / p50 (ms) / RPS** | Winner & Dominant Bottleneck |
| --- | ---: | ---: | ---: | --- |
| `4K, c=4` | `9,004` / `2.09` | `5.4%` / `9,382` / `1.70` | **`64.8%`** (100% theo) / **`3,721`** / **`3.40`** | **HiCache (2.52× p50 vs L1)** — L1 slot thrashing |
| `4K, c=12` | `5,736` / `2.48` | `4.0%` / `7,063` / `2.43` | **`64.8%`** (100% theo) / **`2,623`** / **`3.96`** | **HiCache (2.69× p50 vs L1)** — L1 slower than `off`! |
| `16K, c=4` | `31,686` / `0.67` | `0.0%` / `33,245` / `0.63` | **`66.2%`** (100% theo) / **`8,312`** / **`1.53`** | **HiCache (4.00× p50, 2.43× RPS)** |
| `16K, c=12` | `23,496` / `0.71` | `0.0%` / `27,160` / `0.68` | **`66.2%`** (100% theo) / **`6,347`** / **`1.69`** | **HiCache (4.28× p50, 2.49× RPS)** |
| `32K, c=4` | `67,601` / `0.31` | `0.0%` / `68,198` / `0.31` | **`1.4%`** / `65,609` / `0.32` | **L2 Host-KV Thrashing Cliff** (`792K` active ≈ `819K` L2!) |
| `32K, c=12` | `54,240` / `0.33` | `0.0%` / `57,844` / `0.33` | **`56.8%`** / **`30,945`** / **`0.56`** | **HiCache (1.87× p50)** — faster turn overlap stays inside L2 |
| `64K, c=4` | `98,423` / `0.14` | `0.0%` / `91,050` / `0.14` | **`0.0%`** / `92,327` / `0.14` | **L2 Host-KV Overflow** (`1.05M > 819K` L2) |

### 3.2 Revisiting Track A's Zero-Sharing Tool-Delay Boundary (`s4b_tool_delay_tiers`, `g=24` Unique, `L=16K`, `4t`, `c=8`, `n=3`)

| Tool Delay | `reuse_off` p50 (ms) / RPS | `l1_only` Hit % / p50 (ms) / RPS | **`l1_l2_hicache` Hit % / p50 (ms) / RPS** | HiCache Gain vs `l1_only` |
| ---: | ---: | ---: | ---: | --- |
| `0.5s` | `30,265` / `0.64` | `0.0%` / `29,788` / `0.66` | **`74.4%`** (100% theo) / **`2,266`** / **`2.15`** | **13.1× p50 · 3.26× RPS** |
| `2.0s` | `27,757` / `0.67` | `0.0%` / `28,041` / `0.67` | **`74.4%`** (100% theo) / **`780`** / **`2.12`** | **36.0× p50 · 3.16× RPS** |
| `6.0s` | `23,208` / `0.69` | `0.0%` / `25,455` / `0.64` | **`74.4%`** (100% theo) / **`563`** / **`1.70`** | **45.2× p50 · 2.66× RPS** |

- **Direct Answer to Track A's Open Problem**: Because `Qwen3.5-9B` shrinks per-token KV by 16× (`32 KiB/tok`), 16K tokens of Full-KV + Mamba state (`560 MiB`) reloads from Host DRAM over PCIe Gen4 ×16 in ~25ms, turning Track A's unsolvable zero-sharing `g=24` boundary into **100% theoretical reuse and up to 45.2× faster median TTFT**—so long as working set fits inside L2 Host DRAM (`L ≤ 16K–32K`).

---

## 4. Stage 4C Authorization

Stage 4B formally passes the gate and authorizes **Stage 4C (`scripts/stage4/run_stage4c.py`)** to evaluate **`HybridValueAgeAdmission`** (depth/FLOP-weighted age-capped admission, both L1-only and paired with `HiCache`) against `reuse_off`, `stock_l1_direct`, `fcfs_proxy_l1`, Track A's depth-blind `prefix_age_l1`, and `stock_hicache_direct` across `mixed_depth_1k_16k`, `slot_thrash_g12`, `hicache_unique_g24`, and the honest boundary scenario `boundary_short_unique`, plus `age_cap_s` and `depth_weighting` ablations (`n=3`).
