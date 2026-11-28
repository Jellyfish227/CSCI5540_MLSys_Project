# Stage 2 Design: Controlled Agent-Workload Study

Stage 2 diagnoses how LLM agent trajectory growth, intervening tool delays, competing sessions, and finite KV cache capacity affect the RadixAttention prefix-reuse benefits measured in Stage 1. It runs against the same pinned SGLang v0.1.5 server (`501f94444529bad2ea944a42c7c38deae986b827`) with no engine, cache, or kernel modifications, and no Stage 3 admission policy.

## Architecture

- **Trace generator & exact prefix verifier** ([scripts/stage2/traces.py](../scripts/stage2/traces.py)):
  - Assigns each session to a `prefix_group` containing fixed system instructions and tool definitions sized to target `prefix_tokens`.
  - Appends predetermined assistant replies and tool observations per turn so `reuse_on_lpm` and `reuse_off` execute bit-for-bit identical prompts and token lengths.
  - Verifies with the model's exact tokenizer (`LlamaTokenizer` from the local snapshot) that:
    1. Every turn `t > 0` preserves `turn[t-1]`'s token IDs as an exact prefix.
    2. All sessions in the same `prefix_group` share identical group-prefix token IDs.
    3. Every turn fits strictly inside Llama-2's `context_len = 4096` (8K and 16K prefixes from the proposal fall outside Llama-2's 4096 context limit and are therefore omitted and documented).
  - Computes the infinite-cache theoretical prefix reuse (`theoretical_hit_rate`) for comparison against achieved `hit_rate`.

- **Async replay harness** ([scripts/stage2/replay.py](../scripts/stage2/replay.py)):
  - Enforces strict per-session turn dependencies: turn `t` becomes eligible only after turn `t - 1` completes plus a simulated `tool_delay_s`.
  - Routes eligible turns through a matched FCFS client concurrency queue (`concurrency` workers) so `queue_wait_s = t_admit - t_eligible` is explicitly measured.
  - Calls pinned SGLang v0.1.5 `POST /generate` with `stream: true` and server `--stream-interval 1`, parsing `\0`-delimited JSON chunks so the first chunk arrives immediately after prefill produces token 1.
  - Measures TTFT and end-to-end request latency from `t_eligible` (including client queue wait), reports cold-start (`turn 0`) and steady-state (`turns >= 1`) separately, and verifies output validity (`completion_tokens == max_new_tokens` under `ignore_eos=True`, non-empty text, error/timeout counts).

- **Runner, log parser, and plotting** ([scripts/stage2/run_stage2.py](../scripts/stage2/run_stage2.py), [scripts/stage2/common.py](../scripts/stage2/common.py), [scripts/analysis/plot_stage2.py](../scripts/analysis/plot_stage2.py)):
  - Every measured trial starts a fresh server process after an isolated warmup server process, guaranteeing an empty radix tree at trial start.
  - Parses exact pinned SGLang v0.1.5 server log counters:
    - `max_total_num_token`, `max_prefill_num_token`, `context_len` (`Rank 0:` line).
    - `cached_tokens`, `new_tokens`, `hit_rate = cached_tokens / (cached_tokens + new_tokens)` (`#cached_token` / `#new_token` per fill batch).
    - `kv_occupancy_mean`, `kv_occupancy_max` (`token usage` logged every 20 decode steps). **Unit note:** in `model_rpc.py`, `num_used = max_total_num_token - (available_size + evictable_size)`, so `token usage` measures active pinned/running KV occupancy only, not evictable radix-tree occupancy and not proof of eviction on its own. Eviction is diagnosed from the gap between `theoretical_hit_rate` and achieved `hit_rate` as working set or tool delay grows under constrained `--mem-fraction-static`.

## Planned Sweeps (`--suite core`)

On Llama-2-7B FP16 (`0.5 MiB` KV per token) on NVIDIA A100 80GB, `--mem-fraction-static 0.30` yields roughly `~17K` KV tokens (matching the `~16K` KV budget of an A10G 24GB at default `0.90`), while `0.24` (~9K), `0.45` (~41K), and `0.85` (~105K) sweep cache pressure cleanly on one GPU.

| Sweep | Varied factor | Fixed controls |
| --- | --- | --- |
| `prefix_length` | `prefix_tokens` in `{0, 1024, 2048, 3072}` | `turns=1, sessions=16, groups=1, conc=16, delay=0s, mem=0.45` |
| `trajectory_turns` | `turns` in `{1, 4, 8}` | `prefix=1024, sessions=16, groups=1, conc=16, delay=0.2s, mem=0.45` |
| `concurrency` | `concurrency` in `{1, 4, 16, 32}` | `prefix=1024, turns=4, sessions=32, groups=4, delay=0.2s, mem=0.45` |
| `tool_delay` | `tool_delay_s` in `{0.0, 0.5, 2.0, 5.0}` | `prefix=1024, turns=4, sessions=24, groups=12, conc=16, mem=0.30` |
| `cache_pressure_workset` | `num_prefix_groups` in `{1, 4, 12, 24}` | `prefix=1024, turns=4, sessions=24, conc=16, delay=0.5s, mem=0.30` |
| `cache_pressure_capacity` | `mem_fraction_static` in `{0.24, 0.30, 0.45, 0.85}` | `prefix=1024, turns=4, sessions=24, groups=16, conc=16, delay=1.0s` |
| `arrival_rate` (`--suite full`) | `arrival_rate_rps` in `{2.0, 4.0, 8.0}` | `prefix=1024, turns=4, sessions=24, groups=12, conc=16, delay=1.0s, mem=0.30` |

## Stage 2 -> Stage 3 Gate

Stage 3 (front-end age-capped prefix-aware admission heuristic) remains strictly out of scope until real GPU runs in `results/raw/stage2.jsonl` identify a concrete, measured bottleneck (citing specific `run_id` rows) or establish a negative result.
