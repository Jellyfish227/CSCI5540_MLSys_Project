# Supplementary results for Prefix Caching for Multi-Agent Workloads

The [trial summaries](../results/archive/runs.csv) cover 421 executions and probes on one A100 per run. The tables below use the [archived aggregates](../results/archive/extended.json) unless a calculation from individual runs is specified. See the [README](../README.md) for reproduction commands and the [paper tables](../report/paper/data.tex) for the main comparisons.

Times are in seconds. Time to first token (TTFT) starts when a turn becomes eligible and includes gateway waiting. Session time runs from the start of a session through its last response, including tool pauses. Throughput counts completed requests per second of replay. Each reported p50 or p95 averages the corresponding per-run percentiles. Rounding the trial summaries before aggregation can change the last digit.

## Track A · Llama-2-7B-Chat on SGLang v0.1.5

### When does a repeated prefix become useful?

In the [Stage 2 sweeps](../scripts/stage2/common.py), each row below represents one matched pair. Reuse on uses longest-prefix-match scheduling. The off condition disables cross-request reuse and removes the matches that inform that scheduler. The [trace calculation](../scripts/stage2/traces.py) credits prior matching input in turn order, assuming immediate availability and unlimited capacity. Actual requests can overlap.

| Sweep | Setting | Potential reuse (%) | Observed hit (%) | TTFT p50 off | TTFT p50 on | TTFT p95 on | Req/s on |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefix tokens | 0 | 12.4 | 0.0 | 0.53 | 1.32 | 1.32 | 8.33 |
| Prefix tokens | 1,024 | 88.6 | 0.0 | 1.27 | 1.37 | 1.80 | 6.10 |
| Prefix tokens | 2,048 | 91.1 | 0.0 | 2.08 | 2.15 | 3.25 | 3.86 |
| Prefix tokens | 3,072 | 92.0 | 12.3 | 2.92 | 2.93 | 5.53 | 2.60 |
| Turns per session | 1 | 88.6 | 0.0 | 1.27 | 1.28 | 1.62 | 6.54 |
| Turns per session | 4 | 91.5 | 72.9 | 1.25 | 0.18 | 1.67 | 11.26 |
| Turns per session | 8 | 92.9 | 85.6 | 1.28 | 0.19 | 1.54 | 12.99 |
| New sessions/s | 2 | 87.6 | 50.8 | 4.22 | 2.45 | 3.61 | 4.24 |
| New sessions/s | 4 | 87.6 | 53.5 | 3.85 | 3.06 | 4.69 | 3.79 |
| New sessions/s | 8 | 87.6 | 54.4 | 4.63 | 2.20 | 3.55 | 4.28 |

The first two sweeps start 16 sessions together with 16 in-flight requests allowed and 46,753 KV positions. The prefix sweep uses one turn. Zero prefix tokens removes the designated shared block, though the [prompt template](../scripts/stage2/traces.py) still contributes common tokens. The turn sweep fixes a 1,024-token shared block and a 0.2 s pause between turns. Its one-turn row is a separate execution. The first burst produces no hits at this length. Later turns can revisit completed histories, and the four-turn median falls to 0.18 s even as p95 remains above 1.6 s.

The arrival sweep uses 24 four-turn sessions, eight groups, 1,536-token prefixes, 1.5 s pauses, five in-flight requests and 12,846 KV positions. The [replay client](../scripts/stage2/replay.py) staggers session starts. Each later turn waits for its predecessor. Doubling the start rate from four to eight sessions/s lowered measured p95 in this single pair of settings. The sweep is too small to infer a general relationship between arrival rate and latency.

### What does ordering add at the same concurrency?

The [Stage 3 comparison](../scripts/stage3/run_stage3.py) uses 24 sessions, four turns, 1,536-token prefixes, 0.5 s pauses and seeds 42–44. Only the eight-group case staggers starts at four sessions/s. FIFO and [Prefix-Age](../scripts/stage3/admission.py) each allow five outstanding requests. Prefix-Age uses an 8 s threshold and remembers six recent sessions and groups at 12,846 KV positions, seven at 16,075.

Each pair of values reads **FIFO → Prefix-Age**. The final column counts separate, uncapped direct runs that encountered out-of-memory errors.

| Groups | KV positions | Hit (%) | TTFT p50 | TTFT p95 | Session p50 | Req/s | Direct OOM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 12,846 | 16.5 → 81.3 | 5.06 → 0.45 | 5.79 → 9.60 | 22.98 → 15.55 | 3.62 → 4.73 | 2/3 |
| 12 | 16,075 | 33.2 → 84.6 | 4.60 → 0.35 | 5.70 → 8.83 | 21.67 → 14.05 | 3.84 → 5.29 | 3/3 |
| 8 | 12,846 | 39.3 → 76.7 | 3.69 → 0.54 | 4.88 → 8.57 | 18.90 → 13.45 | 3.80 → 4.71 | 1/3 |
| 24 | 12,846 | 0.7 → 8.8 | 5.61 → 3.62 | 6.70 → 9.47 | 25.25 → 24.11 | 3.31 → 3.34 | 2/3 |

Prefix-Age shortened the median session and increased turn p95 in all four cases. With private prefixes the median session saved only 1.14 s, while p95 rose by 2.77 s. Both capped policies completed all 12 runs. These results support limiting outstanding requests under pressure. They do not establish that priority ordering prevented the failures. We exclude partial timings from the eight direct failures and the separate Stage 2 concurrency-32 failure.

## Track B · Qwen3.5-9B on SGLang 0.5.10.post1

### Adding host memory under fixed FIFO admission

The [Stage 4B delay sweep](../scripts/stage4/run_stage4b.py) holds FIFO at eight outstanding requests. Each of 24 sessions has a private 16K prefix and four turns. The GPU cache (L1) has 40 recurrent slots and 327,680 KV positions. HiCache adds a host tier at a ratio of 2.5. Both configurations use 64-token pages and `extra_buffer`. Each row covers seeds 501–503. The p95 columns average the three rounded `p95_ms` values in `s4b_tool_delay_tiers` for each condition.

| Pause | L1 p50 | HiCache p50 | L1 p95 | HiCache p95 | L1 req/s | HiCache req/s |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 29.79 | 2.27 | 35.46 | 28.45 | 0.66 | 2.14 |
| 2.0 | 28.04 | 0.78 | 33.55 | 28.96 | 0.67 | 2.11 |
| 6.0 | 25.45 | 0.56 | 33.33 | 28.50 | 0.64 | 1.70 |

At 6 s the archived median gain is 45.2×, while p95 falls by about 14.5%. The HiCache hit fraction stays at 74.4% across all pauses. Each session still needs its first prefill. The TTFT measurements include scheduling and computation, so they cannot tell us how long a host transfer took.

### Adding the gateway with HiCache already enabled

The [Stage 4C matrix](../scripts/stage4/run_stage4c.py) uses 36 recurrent slots, 262,144 KV positions and a host ratio of three. Each difference below subtracts the p95 of HybridValueAge plus HiCache from direct HiCache p95 at the same seed. Positive values favor the gateway. Differences use the rounded trial summaries. The last column averages each gateway run's maximum queue wait.

| Prefix workload | Hit (%) direct → gateway | Δp95 seed 601 | Seed 602 | Seed 603 | Mean max wait |
|---|---:|---:|---:|---:|---:|
| Shared 8K | 81.7 → 87.0 | +5.65 | +4.53 | +5.60 | 14.63 |
| Mixed 1K and 16K | 67.6 → 67.6 | +1.56 | +2.63 | +2.68 | 15.22 |
| Private 16K | 74.4 → 74.4 | +3.28 | +4.58 | +3.23 | 26.67 |
| Private 2K | 48.6 → 48.6 | −1.11 | −0.97 | −1.06 | 5.78 |

The two private workloads have opposite p95 outcomes despite unchanged hit rates within each pair. They also differ in turn count and pause length. The gateway changes both ordering and the number of outstanding requests, and Stage 4C lacks a matched FIFO control with HiCache. Its [age rule](../scripts/stage4/replay.py) promotes overdue work at the next free slot. The 26.67 s mean maximum wait on private 16K prefixes illustrates why the 8 s threshold cannot guarantee a waiting time.
