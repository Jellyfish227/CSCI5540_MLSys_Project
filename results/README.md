# Measurement provenance

## November 2026

The original run logs and per-request JSONL files were deleted. Two versions of the self-contained HTML reports preserved the data used in the paper.

- [870d23c8](https://github.com/Jellyfish227/CSCI5540_MLSys_Project/tree/870d23c8efa16e90065e3336f46e4b078cd3860a/report) supplied the aggregate arrays in `archive/extended.json`, including dispersion and allocation statistics where available.
- [a4fec8a9](https://github.com/Jellyfish227/CSCI5540_MLSys_Project/tree/a4fec8a966109558d0567a8e021d9ed6b5f45043/report) supplied the 421 compact records in the six `archive/*.jsonl` files. The English and Chinese guides contain identical records. The earlier version has different metric labels and some extra probe ratios. Its identifiers, scenarios, conditions, pools, hit percentages, error counts and status flags agree.

Run `python3 scripts/analysis/archive.py --verify-git` from the root of a full clone to compare the files against those sources. The checks use only the standard library and Git. The verification reads the historical commits directly.

Each line is a trial summary or probe. `metric_main` is the original display string. The CSV repeats the original fields and parses numeric values where available. Times have units in their column names. `hit_pct` is in percentage points. A blank field means the displayed value was unavailable. For probes the hit field can refer to the final sibling or L2 reload. Failed trials and zero throughput values are retained. See the paper for the denominators and treatment of failed runs.

The plots use the preserved aggregates. Averaging rounded per-trial values may differ from these aggregates in the last digit. A probe can contain multiple timed requests. Archive rows lack the full server logs, request sequences and precise timestamps needed to recompute distributions or reclassify individual requests. The paper reports adapted measurements on one A100. Policy labels in the guides and scripts use `hybrid_value_age` for the depth-aware gateway called Depth in the paper.

## December 12, 2026

[verification/](verification/) contains full records from separate execution checks on a shared A100. Paths in commands use `$PROJECT_ROOT` in place of the machine-specific repository root. Original commands refer to their execution locations under `results/raw/`. The matching output files are stored here by run ID. Cache capacities were taken from each measured server's startup log.

- `stage1.jsonl` has three reuse-on/off pairs each for MMLU and short chat at parallelism 64. `upstream/` holds the 12 client outputs.
- `stage2.jsonl` has one completed pair with 24 sessions sharing a single 1,536-token prefix. `stage2_requests/` holds 96 requests for each condition. Available KV capacity differed between runs (12,846 and 12,533 tokens).

Only complete pairs are included. These checks establish that the clients run and the cache counters change. Varying GPU occupancy precludes a controlled timing comparison. None of these rows enter the November aggregates or plots. A full new GPU sweep was not performed.
