# Prefix Caching for Multi-Agent Workloads

**CSCI5540 Machine Learning Systems · Group 7 · CUHK, Fall 2026**

[Final report (PDF)](report/CSCI5540_Group7_Final_Report.pdf) · [Trial summaries (CSV)](results/archive/runs.csv) · [Interactive results](report/experimental_results.html) · [Supplementary results](docs/supplementary_results.md)

We study how much work SGLang can reuse when an agent returns from a tool call. A replay client controls prefix sharing, concurrency, tool delays and memory pressure. Two admission policies use the recent prefix history and request age. Both operate outside the server. The serving engines, cache implementations and kernels are upstream releases.

For 24 agents with distinct 16K histories, adding our depth-aware gateway to direct HiCache lowered mean per-run p95 time to first token from 32.77 to 29.08 seconds. With 2K histories the direction reversed. Section 4.5 of the report gives the seven-policy comparison and the latency cost of waiting at the gateway.

## Quick start

### 1. Run the admission policies on CPU

Use Bash, Git and Python 3.11 or later. The CPU demo and result checks use only the Python standard library. You can also extract the source ZIP and start in its root directory, skipping the first two commands.

```bash
git clone https://github.com/Jellyfish227/CSCI5540_MLSys_Project.git
cd CSCI5540_MLSys_Project
python3 scripts/quickstart_cpu.py
python3 scripts/analysis/archive.py --verify
```

The demo passes a generated queue to the same three admission policies used by the Stage 4 replay. A fixed clock makes the choices reproducible. It performs no inference, downloads or timing measurements. Expect the following decisions and a final check of 24 data files and 421 trial summaries.

```text
FIFO       -> session 2 (1152 tokens, oldest arrival)
Prefix-Age -> session 1 (1280 tokens, most recent completion)
Depth      -> session 0 (16896 tokens, longer returning prompt)
After an 8 s wait, all policies choose session 2.
CPU quickstart passed
```

### 2. Run one real inference comparison on a GPU

Use a Linux GPU node with [the prerequisites below](#gpu-prerequisites). Only Track A is needed. Run setup once with Internet access. If Track A is already installed, start with the dry run. Use one allocated GPU. The examples respect an existing `CUDA_VISIBLE_DEVICES` selection and default to device 0 when unset.

```bash
bash scripts/gpu/setup.sh A
bash scripts/gpu/smoke.sh --dry-run
bash scripts/gpu/smoke.sh
```

The dry run prints both server commands. The last command starts a warmup server and two fresh measurement servers in sequence. Each condition replays four sessions with four turns each and a common prefix targeting 1,024 tokens. The reuse-on condition uses longest-prefix-match scheduling. The reuse-off condition also changes scheduling by using `--model-mode no-cache`.

Expect `16/16 requests` in each condition, a positive cached-token count with reuse, zero without reuse and the line `GPU smoke test passed`. The check rejects incomplete requests, output errors, unequal trace IDs and server warnings. It checks functionality without imposing a speedup threshold. The printed `.cache/smoke-*/` directory holds `stage2.jsonl`, `stage2_requests/` and `logs/`. Repeating this command creates a fresh directory and leaves the study results untouched.

- If port 30000 is busy, run `bash scripts/gpu/smoke.sh --port 31541` with a free port.
- The quick check uses a static memory fraction of 0.50 by default. The pinned server allocates FP16 weights and KV state from this fraction of **free** GPU memory. The weights alone need about 12.6 GiB. For a smaller idle card, `bash scripts/gpu/smoke.sh --mem-fraction-static 0.85` increases this budget for the smoke pair only. This setting is unverified on a 24 GB card. The full sweeps below use fixed A100 configurations.
- The server sizes its KV pool again at each launch. On a busy card, changes in free memory can cause a negative tensor dimension or an out-of-memory error. If startup fails, check free memory with `nvidia-smi` and read the server log in the printed directory. If files are missing or a download was interrupted, rerun `bash scripts/gpu/setup.sh A`.

## Inspect and rebuild the submitted results on CPU

Use the extracted source archive or a clone of [this repository](https://github.com/Jellyfish227/CSCI5540_MLSys_Project). Run commands from the project root in Bash. Download [experimental_results.html](report/experimental_results.html) and open it locally. It contains the comparison charts and a searchable table of all 421 trials and probes. The filters include failed runs. No network connection is required.

Python 3.11 or later with the standard library is sufficient for the following commands. They check the data manifest, export the recorded values, rebuild the interactive results and regenerate the paper's table rows and plot coordinates.

```bash
python3 scripts/analysis/archive.py --verify --csv results/archive/runs.csv
python3 scripts/analysis/build_final_html_report.py
python3 scripts/analysis/paper_data.py
```

To compile the PDF, install a full TeX Live distribution with pdfLaTeX, BibTeX, acmart, ACM-Reference-Format and PGFPlots. We used TeX Live 2026. The main file is [CSCI5540_Group7_Final_Report.tex](report/CSCI5540_Group7_Final_Report.tex). Keep [paper/](report/paper/) beside it when importing it into a LaTeX editor. The build script generates the data, runs LaTeX and BibTeX in a temporary directory, and copies the final PDF into `report/`.

```bash
bash scripts/analysis/build_paper.sh
```

### What the data contain

| Study | Recorded trials or probes | Implementation |
|---|---:|---|
| 1. Few-shot and multi-turn reproduction | 48 | [Paired upstream clients](scripts/stage1/) |
| 2. Agent workload sweeps | 100 | [Trace generator and replay](scripts/stage2/) |
| 3. Admission policies and age ablation | 63 | [Gateway](scripts/stage3/) |
| 4A. Hybrid cache probes | 6 | [Microbenchmarks](scripts/stage4/run_probe.py) |
| 4B. Cache pressure, branching and host memory | 102 | [Diagnosis](scripts/stage4/run_stage4b.py) |
| 4C. Seven policies and ablations | 102 | [Evaluation](scripts/stage4/run_stage4c.py) |

[results/archive/](results/archive/) contains the 421 November trial summaries, including failures. Each row retains the precision shown in the experiment reports. [extended.json](results/archive/extended.json) contains the aggregate statistics used for the figures. The [data guide](results/README.md) explains the metrics, rounding and 14 independent December checks. GPU reruns write to a separate directory.

## Test the harness without a GPU

The unit tests require `requests` and a Python installation with `venv` and `ensurepip`. On Ubuntu 24.04 these are available through `python3-venv`. The CPU demo above works without these packages. The one local tokenizer integration test also needs Track A and its Llama snapshot. It skips automatically in a clean source tree.

```bash
python3 -m venv .cache/tests
.cache/tests/bin/python -m pip install requests
CUDA_VISIBLE_DEVICES="" .cache/tests/bin/python -m unittest discover -s tests -v
```

## Run new measurements

### GPU prerequisites

1. Use Linux x86-64 with Bash, Git, curl, CA certificates, a C/C++ compiler and Python development headers. On Ubuntu 24.04, the following command installs the common tools if you have administrator access. On a cluster, use the equivalent software modules.

   ```bash
   sudo apt-get install -y git curl ca-certificates build-essential python3-dev python3-venv ninja-build
   ```

2. Check the NVIDIA driver with `nvidia-smi`. We used driver 570.124.06 and one A100 PCIe 80 GB per trial, with about 503 GiB of host RAM. Track B also needs ample host memory for HiCache. For runtime kernel compilation, load the CUDA Toolkit with `nvcc` and its headers. We used CUDA 12.8. If the toolkit is installed at `/usr/local/cuda-12.8`, use the following in the shell that runs the experiments.

   ```bash
   export CUDA_HOME=/usr/local/cuda-12.8
   export PATH="$CUDA_HOME/bin:$PATH"
   nvcc --version
   ```

3. Install [uv](https://docs.astral.sh/uv/) in a writable environment if `uv --version` is unavailable. Run this block from the project root. Repeat the `export PATH` line in a new shell if you used this local installation.

   ```bash
   python3 -m venv .cache/tools
   .cache/tools/bin/python -m pip install uv
   export PATH="$PWD/.cache/tools/bin:$PATH"
   uv --version
   ```

4. During setup allow access to GitHub, PyPI and Hugging Face including their download hosts. Track A additionally downloads MMLU from `people.eecs.berkeley.edu` and the `cl100k_base` encoding from `openaipublic.blob.core.windows.net`. Setup checks the encoding in `.cache/tiktoken/` using the same call as the MMLU client. Keep this cache with the checkout on the compute node. The two sets of model weights occupy about 30.5 GiB in total. Reserve additional disk space for the Python environments, CUDA wheels, caches and logs.

### Install the upstream engines and inputs

Run these from a fresh shell before sourcing either environment. Each track can be installed independently. Skip any track you already installed during the quick start. The project uses Python directly. Setup installs the serving software and dependencies, and the first server launch can take longer while kernels compile.

```bash
bash scripts/gpu/setup.sh A
bash scripts/gpu/setup.sh B
```

| Track | Python and engine | Checkpoint |
|---|---|---|
| A | Python 3.11, [SGLang v0.1.5 at 501f9444](https://github.com/sgl-project/sglang/tree/501f94444529bad2ea944a42c7c38deae986b827), [dependencies](env/track-a.lock) | [NousResearch/Llama-2-7b-chat-hf](https://huggingface.co/NousResearch/Llama-2-7b-chat-hf/tree/351844e75ed0bcbbe3f10671b3c808d2b83894ee), FP16 |
| B | Python 3.12, [SGLang 0.5.10.post1](env/track-b.lock) | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a), BF16 |

Setup installs the Python environments under `.conda/`, checks the model files against the pinned Hub revisions, and stores them in `models/<name>/<revision>/`. Track A also checks out the unmodified server in `third_party/sglang/` and prepares MMLU and HellaSwag. Look for `Verified cl100k_base, 1,369 MMLU questions and 10,042 HellaSwag validation examples.` before the model checks. The original HellaSwag link is unavailable, so the setup converts the hash-checked Rowan validation split to the JSONL format used by the upstream client. To fetch just the model files, use `python3 scripts/gpu/download_models.py --track both`. Model weights and third-party datasets are excluded from Git and are subject to their respective licenses.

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
