# Track B Implementation Plan: `Qwen/Qwen3.5-9B` Hybrid State Caching & HiCache Study (Combination 1)

This document defines the concrete, executable implementation plan for **Track B (Stages 4A–4C)** in the revised proposal ([CSCI5540_Project_Proposal.pdf](CSCI5540_Project_Proposal.pdf)), extending our completed Track A baseline (`SGLang v0.1.5 + Llama-2-7B`, 211 runs) to **2026 hybrid linear-attention agent serving** on **`Qwen/Qwen3.5-9B` + modern upstream SGLang**.

---

## 0. Hard Invariants & Isolation Rules

1. **Zero contamination of Track A**: Never touch `.conda/sglang-v0.1.5`, `third_party/sglang` (`501f9444`), or `results/raw/stage{1,2,3}.jsonl`.
2. **Zero writes under `~/` (`/home/zbzhou26/`)**: All new environments, pip wheels, HF checkpoints, Triton/FlashInfer/FLA caches, and tmp files live strictly inside the repo:
   - Conda env: `.conda/sglang-modern/` (Python 3.11 / 3.12 + CUDA 12.4/12.6 PyTorch)
   - Model snapshot: `models/Qwen3.5-9B/<commit_sha>/` (symlinked from `.cache/huggingface/hub/...`)
   - Modern env launcher: `scripts/gpu/env_modern.sh`
3. **Dedicated GPU hygiene**: Run on idle **GPU 1** (`CUDA_VISIBLE_DEVICES=1`) on this host (`NVIDIA A100 80GB PCIe Gen4 x16`, Driver `570.124.06`, `503 GB` Host RAM / `467 GB` available).
4. **Measurement honesty & controls**:
   - Explicitly disable Qwen3.5 thinking mode (`enable_thinking=False`) and fix `max_new_tokens` (e.g., `32` tokens, `ignore_eos=True` or exact controlled cap) across caching sweeps so variable `<think>` length does not confound Prefill/TTFT measurements.
   - Measure latency strictly from `t_eligible` (including proxy wait), verify exact Qwen3.5 token-ID prefix equality, warm up separately, restart the server cleanly between trials, and record exact SGLang version, model/tokenizer SHA, `kv_pool` token capacity, `mamba_pool` slot capacity, and `HiCache` settings in `results/raw/stage4_*.jsonl`.

---

## 1. Host Hardware & Why Combination 1 Fits This Machine

| Resource | Measured on This Host | Direct Relevance to Track B |
| --- | --- | --- |
| GPU | 1× NVIDIA A100 80GB PCIe (Driver `570.124.06`) | Fits `Qwen/Qwen3.5-9B` BF16 (~18 GB) with ~60 GB free for controlled `mamba_pool` / `kv_pool` sweeps |
| PCIe Interconnect | PCIe Gen4 ×16 (~24–28 GB/s H2D/D2H) | Realistically exposes L2 `HiCache` reload latency vs. $O(N)$ Gated DeltaNet recomputation |
| Host DRAM | 503 GB total (`467 GB` available), 224 CPU threads | Supports generous L2 `HiCache` pinned host DRAM (e.g., `--hicache-size 64` or `128` GB) without OS OOM |
| Disk Space | 53 TB free in repo filesystem | Ample room for `.conda/sglang-modern` + `Qwen/Qwen3.5-9B` (~18 GB weights) |

---

## 2. Target Architecture & New Directory Layout

```text
scripts/
├── gpu/
│   ├── env_modern.sh              # Isolated env activation for .conda/sglang-modern (zero ~/ writes)
│   └── run_stage4.sh              # CLI wrapper for Stage 4A probe, 4B sweeps, and 4C policy eval
├── stage4/
│   ├── __init__.py
│   ├── common.py                  # Modern SGLang launcher, dual-pool & HiCache log/metrics parser, JSONL schema
│   ├── traces.py                  # Long-context (4K–64K) agent traces: homogeneous, mixed-depth (1K+16K/32K), split-cliff
│   ├── replay.py                  # Async session DAG + tool delay + modern SGLang streaming /generate TTFT + admission hooks
│   ├── admission.py               # Stage 4C Hybrid Depth/FLOP-Weighted Age-Capped Controller & L1/L2 coordinator
│   ├── run_probe.py               # Stage 4A micro-probe (Prefill O(N) vs L2 H2D reload vs dual-pool sanity)
│   ├── run_stage4b.py             # Stage 4B Axis 1 (Dual-Pool/Split) + Axis 2 (HiCache 2D Phase Diagram)
│   └── run_stage4c.py             # Stage 4C 5-baseline comparison + age_cap & depth-weight ablations
├── analysis/
│   ├── plot_stage4.py             # Dual-pool cliff plots, L1/L2/recompute 2D phase heatmap, Stage 4C comparison & Pareto SVG
│   └── build_final_html_report.py # Upgraded to include Track A (2024) vs. Track B (2026) comparative tabs
tests/
└── test_stage4.py                 # Unit tests for Qwen3.5 trace verification, dual-pool parser, value-aware scheduler
results/raw/
├── stage4_probe.jsonl
├── stage4b_diagnosis.jsonl
└── stage4c_evaluation.jsonl
```

---

## 3. Step-by-Step Executable Phases

### Phase 0: Isolated Modern Environment & Model Setup (~30–45 min)
1. Write `scripts/gpu/env_modern.sh` redirecting `CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `FLASHINFER_WORKSPACE_DIR`, `CUDA_CACHE_PATH`, `XDG_CACHE_HOME`, `TMPDIR`, and `HOME="$PROJECT_ROOT/.cache/home_modern"`.
2. Create `.conda/sglang-modern` (Python 3.11) via `mamba`/`conda`, install latest compatible `sglang[all]` (or pinned latest 2026 PyPI/GitHub release supporting `Qwen3.5` + `MambaRadixCache` + `HiCache`), `transformers`, `flash-linear-attention` / FlashInfer as required by SGLang.
3. Download `Qwen/Qwen3.5-9B` into `.cache/huggingface/hub` and symlink snapshot directory under `models/Qwen3.5-9B/<sha>/`.
4. Verify:
   - `python3 -c "import sglang, transformers, torch; ..."`
   - Inspect exact CLI flags of installed SGLang (`python3 -m sglang.launch_server --help | grep -E "mamba|hicache|hierarchical|radix|page-size|metrics"`).
   - Confirm zero files created under `/home/zbzhou26/.cache/` or `/home/zbzhou26/.triton/`.

### Phase 1 (Stage 4A): Micro-Probe & Telemetry Calibration (~30 min, Go/No-Go Check)
Before committing hours of GPU sweeps, run `scripts/stage4/run_probe.py` (~10–15 min total) to empirically confirm **four concrete hardware signals** on `Qwen/Qwen3.5-9B`:
1. **Launch & Metrics Verification**: Boot SGLang with `--model-path models/Qwen3.5-9B/<sha> --tp 1 --page-size 64 --mamba-radix-cache-strategy extra_buffer --enable-metrics` and verify Prometheus `/metrics` + server logs expose exact:
   - `max_total_num_tokens` (Full-Attention KV pool),
   - `mamba_pool` capacity (number of recurrent state slots),
   - cached vs. new prompt tokens (L1 hit rate and L2 HiCache hit rate when `--enable-hierarchical-cache` is active).
2. **Baseline $O(N)$ Prefill vs. L1 Hit vs. L2 `HiCache` Reload Curve**:
   - Single-session probe at prompt lengths `L ∈ {4K, 16K, 32K, 64K}` measuring:
     - `T_recompute(L)` (`--disable-radix-cache`),
     - `T_L1_hit(L)` (resident in GPU `MambaRadixCache`),
     - `T_L2_reload(L)` (forced L1 eviction into Host DRAM `HiCache`, then reload).
   - **Why this probe is gold**: It immediately tells us the exact theoretical crossover length $L^*$ where PCIe reload beats or loses to Gated DeltaNet recomputation!
3. **Dual-Pool Saturation Calibration**:
   - Measure exact GPU memory per Mamba state slot (MiB/slot) vs. per Full-Attention KV token (KiB/token) from startup logs at `--mem-fraction-static` and `--mamba-full-memory-ratio ∈ {0.1, 0.25, 0.5, 0.9}`.
   - Calibrate the exact operating point where `mamba_pool` fills up cleanly without causing server crashes.

### Phase 2 (Stage 4B — Axis 1): Dual-Pool Imbalance & Checkpoint Split Diagnosis (~1.5–2 hrs)
Four tightly controlled sweeps (`scripts/stage4/run_stage4b.py --axis 1`):

| Sweep ID | Controlled Variables | Swept Variable | Research Hypothesis Tested |
| --- | --- | --- | --- |
| `s4b_mamba_ratio` | `L=8K`, `4 turns`, `g=24` prefix groups, `c=8`, `d=0.5s`, constrained `--mem-fraction-static` | `--mamba-full-memory-ratio ∈ {0.05, 0.15, 0.30, 0.60, 0.90}` | Reveals the **U-shaped or cliff trade-off**: too small starves Mamba slots (high KV free, yet cache misses!), too large starves Full-Attention KV tokens |
| `s4b_slot_thrashing` | Fixed calibrated pool (`ratio=0.15` or tight `max_mamba_slots`), `L=8K`, `4 turns` | Distinct sessions/groups `g ∈ {4, 12, 24, 48}` (`n=3`) | Direct 2026 analog of Track A's working-set cliff: proves **slot-bound LRU thrashing** even when KV tokens are well below capacity |
| `s4b_split_strategy` | Shared 16K root prefix + mid-edge divergence vs. aligned turn-boundary branching | `--mamba-radix-cache-strategy ∈ {no_buffer, extra_buffer}` × `{aligned, mid_split}` | Measures whether mid-edge tree splits lose Mamba checkpoints under `no_buffer` and quantifies the hit-rate/memory cost of `extra_buffer` |
| `s4b_mixed_depth` | **Heterogeneous workload**: 8 deep agents (`16K`–`32K` prefix, `4 turns`) + $K$ shallow background sessions (`1K` prefix, `1 turn`) | Shallow traffic share `K ∈ {0, 16, 48, 96}` (`n=3`) | Tests **compute-value blindness of LRU**: cheap `1K` sessions consume identical Mamba slots and evict expensive `16K–32K` deep agent checkpoints, spiking deep-agent TTFT |

### Phase 3 (Stage 4B — Axis 2): L1 vs. L2 `HiCache` vs. Linear Recompute Phase Diagram (~1.5–2 hrs)
Two controlled sweeps (`scripts/stage4/run_stage4b.py --axis 2`) across three engine modes (`reuse_off`, `l1_only`, `l1_l2_hicache` with `--enable-hierarchical-cache --hicache-size 64`):

| Sweep ID | Grid / Variables | Research Hypothesis Tested |
| --- | --- | --- |
| `s4b_hicache_phase` | **2D Phase Grid**: Context length `L ∈ {4K, 16K, 32K, 64K}` × Concurrency `c ∈ {4, 12, 24}` (unique sessions `g=24`, `4 turns`, `d=1.5s`, constrained L1 HBM) | Maps the exact `(L, c)` regions where **L1-only recompute** vs. **L2 HiCache reload** wins on p50/p95 TTFT and throughput under real PCIe Gen4 contention |
| `s4b_tool_delay_tiers` | Directly revisits Track A's negative `g=24` unique-prefix case (`L=16K`, `g=24`, `c=8`, tight L1) × `tool_delay ∈ {0.5s, 2.0s, 8.0s}` (`n=3`) | Tests whether L2 `HiCache` actually rescues zero-sharing tool-delay eviction, and measures PCIe H2D reload overhead vs. L1 miss recomputation |

### Stage 4B → Stage 4C Formal Gate
Before writing Stage 4C policy code, produce `docs/stage4b-diagnosis.md` citing exact `run_id` rows from `stage4b_diagnosis.jsonl`. Stage 4C proceeds **only** by targeting the exact bottleneck(s) measured in Stage 4B (e.g., (a) mixed-depth Mamba-slot eviction by shallow sessions, (b) slot-bound thrashing under `g=24/48`, and/or (c) PCIe thrashing when unguided concurrency overloads `HiCache`).

### Phase 4 (Stage 4C): Hybrid Value-Aware Admission & Tier Coordination (~1.5 hrs impl + 1.5 hrs GPU)
Implement `scripts/stage4/admission.py` with **zero CUDA kernel rewrites** and clean baseline isolation:

1. **Proposed Policy — `HybridValueAgeAdmission` (Front-End Admission & Tier Coordinator):**
   - Extends our Stage 3 age-capped queue with **hybrid-state compute-value awareness** grounded in Marconi's fixed-slot / variable-FLOP principle:
     - Tracks a bounded residency window of recently served prefixes/sessions (`hot_slots` sized to estimated L1 `mamba_pool` capacity).
     - Computes a priority score for each ready request $i$ with prefix length $L_i$ (tokens) and wait age $w_i = t_{\text{now}} - t_{\text{eligible}, i}$:
       - **Starvation Guard (Tier 0)**: If $w_i \ge \text{age\_cap\_s}$, force immediate FIFO admission (guaranteed worst-case wait bound).
       - **L1-Hot Deep-State Locality (Tier 1)**: Ready requests matching a recently active Mamba checkpoint are prioritized, ordered by **estimated compute saved per slot** ($L_i$, preferring deep 16K–32K agent continuations over 1K shallow requests).
       - **Depth-Gated Cold Admission (Tier 2)**: When admitting cold requests under tight L1 slots, batch/group deep multi-turn trajectories before admitting shallow one-shot bursts so shallow turns do not thrash warm deep-agent slots; when `HiCache` is enabled, cap concurrent L2-reload admissions (`max_inflight`) to prevent PCIe bandwidth saturation.
2. **Optional Engine-Side Comparison (Only if Front-End Control Alone Hits a Ceiling on Unique-Prefix `g=24`):**
   - A small, isolated, clearly-labeled comparison patch (e.g., toggling Marconi-style FLOP-weighted Mamba slot eviction or Continuum-style short tool-delay TTL in a separate branch/flag, strictly reported apart from unmodified upstream baselines).
3. **5-Baseline Controlled Evaluation (`scripts/stage4/run_stage4c.py`, `n=3` seeded repeats):**
   - Scenarios:
     1. `mixed_depth_1k_16k` (8 deep 16K agents + 48 shallow 1K noise sessions, tight Mamba pool);
     2. `slot_thrash_g24` (24 shared/competing 8K–16K multi-turn agents, tight Mamba pool);
     3. `hicache_unique_g24` (24 unique 16K–32K agents with `tool_delay=2.0s`, L1+L2 PCIe contention);
     4. `negative_boundary_short_unique` (honest boundary test where contexts are short `2K–4K` and unique, where $O(N)$ linear recompute is cheap and complex admission/HiCache should offer little or negative gain).
   - Baselines per scenario:
     1. `reuse_off` (`--disable-radix-cache`)
     2. `stock_l1` (unmodified SGLang `MambaRadixCache`)
     3. `stock_hicache` (unmodified SGLang `MambaRadixCache + HiCache L2`)
     4. `fcfs_proxy` (matched concurrency cap, FIFO)
     5. `hybrid_value_age` (proposed policy, tested both on L1-only and paired with `HiCache`)
   - Fairness Ablation: `age_cap_s ∈ {2.0, 5.0, 8.0, 15.0, no_cap}` + `depth_weighting ∈ {off, on}` on the primary bottleneck scenario (`n=3`).

### Phase 5: Cross-Era Synthesis, Plots & Final Report Integration (~1 day)
- Generate crisp vector SVG figures (`scripts/analysis/plot_stage4.py`):
  1. `stage4b_dual_pool_cliff.svg` (`mamba_pool` slot thrashing vs. `kv_pool` utilization);
  2. `stage4b_mixed_depth_eviction.svg` (deep-agent TTFT degradation as shallow 1K traffic grows);
  3. `stage4b_hicache_phase_diagram.svg` (2D `(L, c)` heatmap: L1 recompute vs. L2 HiCache speedup);
  4. `stage4c_comparison.svg` (5-baseline TTFT p50/p95, hit rate, throughput) & `stage4c_pareto.svg` (`age_cap` & depth-weight Pareto).
- Upgrade `scripts/analysis/build_final_html_report.py` to present a **unified Two-Era Interactive Report**:
  - Track A (2024): `Llama-2-7B + SGLang v0.1.5` (211 runs — pure-Transformer baseline)
  - Track B (2026): `Qwen/Qwen3.5-9B + Modern SGLang` (dual-pool MambaRadixCache + HiCache + value-aware admission)
  - Side-by-side **Architectural Evolution Table** contrasting how every bottleneck shifts from 2024 to 2026.

---

## 4. Key Risk Mitigations (Built In Up Front)

| Potential Engineering Risk | Concrete Mitigation |
| --- | --- |
| New SGLang + `Qwen3.5-9B` kernel/dependency version mismatch (FLA / FlashInfer / CUDA 12) | Isolate strictly in `.conda/sglang-modern`; verify exact supported `sglang` + `transformers` wheel versions during Phase 0 before downloading weights |
| `Qwen3.5-9B` default `<think>` mode causes variable decode length | Explicitly pass `enable_thinking=False` (or pre-formatted raw prompt IDs bypassing think tag) + fixed `max_new_tokens=32` |
| `HiCache` L2 requires specific `--page-size 64` and `MambaRadixCache` compatibility | Verify `HiCache` + `Qwen3.5-9B` support in Phase 1 micro-probe (`run_probe.py`); if `HiCache` on `Qwen3.5` requires a specific flag (e.g., `extra_buffer` or `hicache-storage-backend`), capture and pin it immediately |
| Host GPU 0 external user contention | Pin all Track B runs to idle **GPU 1** (`CUDA_VISIBLE_DEVICES=1`) and log GPU utilization/memory before and after every trial |
