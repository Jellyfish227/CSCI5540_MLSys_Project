# Experiment data

## November 2026 study

The paper uses 421 distinct trial and probe summaries from the November experiment reports. We checked identifiers, configurations, hit percentages and error fields across both versions of those reports. The archived aggregates supply statistics such as standard deviations and pool sizes where recorded.

| File | Contents |
|---|---|
| [archive/](archive/) | Six JSONL files with one summary per run or probe, including failed runs |
| [archive/runs.csv](archive/runs.csv) | The same summaries with selected numeric fields extracted for analysis |
| [archive/extended.json](archive/extended.json) | Grouped statistics for the figures and tables |
| [SHA256SUMS](SHA256SUMS) | Checksums of the 24 study and verification data files |

Run `python3 scripts/analysis/archive.py --verify` from the project root to validate stage counts, unique IDs and data checksums. This works in the source ZIP as well as in a clone. For the experimental conditions and matched comparisons, see the [supplement](../docs/supplementary_results.md).

Each line is a trial summary or probe. `metric_main` is the original display string. The CSV repeats the original fields and parses numeric values where available. Times have units in their column names. `hit_pct` is in percentage points. A blank field means the displayed value was unavailable. For probes the hit field can refer to the final sibling or post-pressure continuation. Failed trials and zero throughput values are retained. See the paper for the denominators and treatment of failed runs.

The plots use the archived aggregates. Averaging rounded per-trial values may differ from these aggregates in the last digit. A probe can contain multiple timed requests. The archive provides run-level summaries. Per-request time series require a fresh replay. The paper reports adapted measurements on one A100. Policy labels in the data and scripts use `hybrid_value_age` for the depth-aware gateway called Depth in the paper.

## December 12, 2026

[verification/](verification/) contains full records from separate execution checks on a shared A100. Paths in commands use `$PROJECT_ROOT` in place of the machine-specific repository root. Original commands refer to their execution locations under `results/raw/`. The matching output files are stored here by run ID. Cache capacities were taken from each measured server's startup log.

- `stage1.jsonl` has three reuse-on/off pairs each for MMLU and short chat at parallelism 64. `upstream/` holds the 12 client outputs.
- `stage2.jsonl` has one completed pair with 24 sessions sharing a single 1,536-token prefix. `stage2_requests/` holds 96 requests for each condition. Available KV capacity differed between runs (12,846 and 12,533 tokens).

Only complete pairs are included. These checks establish that the clients run and the cache counters change. Varying GPU occupancy precludes a controlled timing comparison. None of these rows enter the November aggregates or plots. A full new GPU sweep was not performed.
