# Prefix Caching for Multi-Agent Workloads

**CSCI5540 Machine Learning Systems · Group 7 · CUHK, Fall 2026**

[Final report (PDF)](report/CSCI5540_Group7_Final_Report.pdf) · [Trial summaries (CSV)](results/archive/runs.csv) · [Offline charts (English)](report/final_report.html) · [中文图表](report/final_report_cn.html)

We study how much work SGLang can reuse when an agent returns from a tool call. A replay client controls prefix sharing, concurrency, tool delays and memory pressure. Two admission policies use the recent prefix history and request age. Both operate outside the server. The serving engines, cache implementations and kernels are upstream releases.

For 24 agents with distinct 16K histories, adding our depth-aware gateway to direct HiCache lowered mean per-run p95 time to first token from 32.77 to 29.08 seconds. With 2K histories the direction reversed. Section 4.5 of the report gives the seven-policy comparison and the latency cost of waiting at the gateway.

## Inspect and rebuild the submitted results on CPU

Use the extracted source archive or a clone of [this repository](https://github.com/Jellyfish227/CSCI5540_MLSys_Project). Run commands from the project root in Bash. Open either downloaded HTML file locally to explore the trials. The PDF is the final analysis. The interactive guides preserve the original November discussion and policy names. The revised paper clarifies the baselines, the limits of the cache counters and the interpretation of the age threshold.

Python 3.11 or later with the standard library is sufficient for the following offline commands. They verify the six files, export the rounded measurements, regenerate the two HTML guides and build the paper's data tables and plot coordinates.

```bash
python3 scripts/analysis/archive.py --csv results/archive/runs.csv
python3 scripts/analysis/build_final_html_report.py
python3 scripts/analysis/paper_data.py
```

To compile the PDF, install a full TeX Live distribution with pdfLaTeX, BibTeX, acmart, ACM-Reference-Format and PGFPlots. We used TeX Live 2026. The main file is [CSCI5540_Group7_Final_Report.tex](report/CSCI5540_Group7_Final_Report.tex). Keep [paper/](report/paper/) beside it when importing it into a LaTeX editor. The build script generates the data, runs LaTeX and BibTeX in a temporary directory, and copies the final PDF into `report/`.

```bash
bash scripts/analysis/build_paper.sh
```

A clone with the complete Git history also supports `python3 scripts/analysis/archive.py --verify-git`. This compares the archived measurements with both committed versions of the November web report. The source ZIP has no Git history.

### What the data contain

| Study | Recorded trials or probes | Implementation |
|---|---:|---|
| 1. Few-shot and multi-turn reproduction | 48 | [Paired upstream clients](scripts/stage1/) |
| 2. Agent workload sweeps | 100 | [Trace generator and replay](scripts/stage2/) |
| 3. Admission policies and age ablation | 63 | [Gateway](scripts/stage3/) |
| 4A. Hybrid cache probes | 6 | [Microbenchmarks](scripts/stage4/run_probe.py) |
| 4B. Cache pressure, branching and host memory | 102 | [Diagnosis](scripts/stage4/run_stage4b.py) |
| 4C. Seven policies and ablations | 102 | [Evaluation](scripts/stage4/run_stage4c.py) |

The original November raw JSONL files were lost. [results/archive/](results/archive/) preserves all 421 distinct per-run summaries at their published precision, including failures. [extended.json](results/archive/extended.json) holds the surviving aggregate statistics used for the figures. Individual request timestamps and full-precision counters cannot be inferred from rounded values. [Data provenance](results/README.md) describes the extraction, limitations and 14 independent December checks. GPU reruns write a separate dataset.

## Test the harness without a GPU

The unit tests require `requests`. The one local tokenizer integration test also needs Track A and its Llama snapshot. It skips automatically in a clean source tree.

```bash
python3 -m venv .cache/tests
.cache/tests/bin/python -m pip install requests
CUDA_VISIBLE_DEVICES="" .cache/tests/bin/python -m unittest discover -s tests -v
```

## Run new measurements

### Install the upstream engines and inputs

Use Linux x86-64, Bash, Git, curl, a C/C++ compiler and [uv](https://docs.astral.sh/uv/). Install uv with `python3 -m pip install uv` in a writable Python environment if needed. Setup needs Internet access to GitHub, PyPI, Hugging Face and the benchmark hosts. The measured platform was one NVIDIA A100 PCIe 80 GB per trial, tensor parallelism 1, with about 503 GiB of system RAM. The December environment used driver 570.124.06 and CUDA 12.8-compatible hardware. Leave ample host memory available for HiCache. The two sets of model weights alone occupy about 30.5 GiB.

Run these from a fresh shell before sourcing either environment. Each track can be installed independently.

```bash
bash scripts/gpu/setup.sh A
bash scripts/gpu/setup.sh B
```

| Track | Python and engine | Checkpoint |
|---|---|---|
| A | Python 3.11, [SGLang v0.1.5 at 501f9444](https://github.com/sgl-project/sglang/tree/501f94444529bad2ea944a42c7c38deae986b827), [dependencies](env/track-a.lock) | [NousResearch/Llama-2-7b-chat-hf](https://huggingface.co/NousResearch/Llama-2-7b-chat-hf/tree/351844e75ed0bcbbe3f10671b3c808d2b83894ee), FP16 |
| B | Python 3.12, [SGLang 0.5.10.post1](env/track-b.lock) | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a), BF16 |

Setup installs the Python environments under `.conda/`, checks the model files against the pinned Hub revisions, and stores them in `models/<name>/<revision>/`. Track A also checks out the unmodified server in `third_party/sglang/` and prepares MMLU and HellaSwag. The original HellaSwag link is unavailable, so the setup converts the hash-checked Rowan validation split to the JSONL format used by the upstream client. To fetch just the model files, use `python3 scripts/gpu/download_models.py --track both`. Model weights and third-party datasets are excluded from Git and are subject to their respective licenses.

### Track A · reproduce, diagnose and evaluate admission

Use an idle GPU and change device 0 below if necessary. Sharing a GPU changes the measured KV budget. Start with an empty `results/raw/` directory and free ports 30000 and 31000. Stage 1 appends records. Preserve any earlier measurements separately before starting another run. The commands in parentheses use a subshell so that the two Python installations stay separate.

```bash
(
  set -e
  source scripts/gpu/env.sh
  export HOME="$PROJECT_ROOT/.cache/home" CUDA_VISIBLE_DEVICES=0
  model="$PROJECT_ROOT/models/Llama-2-7b-chat-hf/351844e75ed0bcbbe3f10671b3c808d2b83894ee"
  bash scripts/gpu/run_stage1.sh --model-path "$model"
  bash scripts/gpu/run_stage2.sh --model-path "$model" --suite full --repeats 1 --skip-existing
  bash scripts/gpu/run_stage2.sh --model-path "$model" --suite core --repeats 3 \
    --sweeps tool_delay cache_pressure_workset cache_pressure_capacity --skip-existing
  bash scripts/gpu/run_stage3.sh --model-path "$model" --suite full --repeats 3 --skip-existing
  python3 scripts/analysis/plot_stage1.py
  python3 scripts/analysis/plot_stage2.py
  python3 scripts/analysis/plot_stage3.py
)
```

Append `--dry-run` to each runner to inspect its plan without launching a server. For a smaller Stage 1 run in a separate checkout, append `--parallel 64 --workloads mmlu mt_short --repeats 3`. Stage 1 starts a warmup process and a fresh measured server per trial. Reuse on uses longest-prefix-match scheduling. Reuse off adds `--model-mode no-cache`, which also changes scheduling behavior. These A100 trials are adapted reproductions. The original target was a 24 GB A10G. Stage 2 repeats the three selected sweeps after the initial screening, skipping completed pairs. Stage 3 targets the observed loss of locality at a fixed KV budget.

### Track B · hybrid state and HiCache

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES=0
  bash scripts/gpu/run_stage4.sh probe
  bash scripts/gpu/run_stage4.sh 4b --skip-existing
  bash scripts/gpu/run_stage4.sh 4c --repeats 3 --skip-existing
  python3 scripts/analysis/plot_stage4.py
)
```

The probe starts real servers and refuses to overwrite an existing probe file. Use `probe --help` to inspect it. Both 4B and 4C accept `--dry-run`. For a focused 4C comparison, add `--scenarios hicache_unique_g24 --conditions stock_hicache_direct hybrid_value_age_hicache`.

New per-run files and request traces go to `results/raw/`, server logs to `results/logs/`, and plots to `results/plots/`. Check error counts, server warnings and allocated pool sizes before comparing runs. After the full six-stage run, use `python3 scripts/analysis/build_final_html_report.py --aggregate-rerun` to write `results/plots/rerun.json`. This checks the expected run IDs and leaves the archived report unchanged.
