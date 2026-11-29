# CSCI5540

Reproduction of SGLang RadixAttention on the pinned v0.1.5 artifact. The figure map is [docs/experiment-map.md](docs/experiment-map.md). The plan is [docs/plan.md](docs/plan.md).

## Stage 1 on the GPU machine

Stage 1 runs the selected few-shot workloads and the selected multi-turn workload from the experiment map:

- 5-shot MMLU, `--nsub 10`
- 20-shot HellaSwag, `--num-questions 200`
- 4-turn chat, short answers (4–8 tokens) and long answers (256–512 tokens), `num_qa` 20

Each workload runs twice on the same trace: prefix reuse on, then prefix reuse off. The client settings are `--parallel 64` (throughput) and `--parallel 1` (one program at a time). Each cell is three timing repeats. Multi-turn prompts come from the artifact `data_gen.py`, which sets `random.seed(42)`.

Prefix reuse on is the default server (`schedule_heuristic=lpm`). Prefix reuse off adds `--model-mode no-cache`. The launch keeps the published command: tensor parallelism stays at the default 1, and the attention kernel stays at this commit's default. FCFS and random are schedule comparisons; Stage 1 leaves them skipped and says so in `notes`. This stage has no agent replay and no admission rule.

A row is written only after the upstream `bench_sglang.py` result file contains `latency` and `num_requests`. `programs_per_s` is `num_requests / latency_s`. That rate is the paper's throughput unit. The runner also keeps `ttft_s`, `request_latency_s`, and `output_tokens_per_s` when the server log prints those names, and it sums `#cached_token` and `#new_token` when those lines are present. `hit_rate` is `cached_tokens / (cached_tokens + new_tokens)`. On this pin the generate response carries `prompt_tokens` and `completion_tokens`, and the benchmark script prints one wall-clock latency, so TTFT, per-request latency, and output tokens/s stay empty until a log line names them.

Every row records the checkout commit, `sglang` version, model id, model and tokenizer revisions, precision, GPU name and memory, and the server command. `faithful` is true only for commit `501f94444529bad2ea944a42c7c38deae986b827`, `meta-llama/Llama-2-7b-chat-hf` float16, one A10G 24GB, tensor parallelism 1, and the workload sizes above. A different model or GPU is recorded and labeled `adapted`.

Before any row is appended, the on and off sides must share the model, the output-length cap, and the trace (workload knobs, seed, parallel, and the upstream `num_requests`). A mismatch stops the pair and leaves it out of `results/raw/stage1.jsonl`.

Each trial starts a warmup server, sends one short generate whose text is outside the benchmark traces, and stops that server. The measured server is a new process, so its radix tree starts empty. Warmup logs stay in `results/logs/` and are omitted from the JSONL.

### Setup

```bash
git clone https://github.com/sgl-project/sglang.git third_party/sglang
git -C third_party/sglang checkout 501f94444529bad2ea944a42c7c38deae986b827
```

Install a CUDA torch wheel for this machine, then install the pin and the benchmark packages. The list is [env/sglang-v0.1.5.txt](env/sglang-v0.1.5.txt).

```bash
pip install -e "third_party/sglang/python[srt]"
pip install pandas numpy tqdm tiktoken
```

`vllm` is installed because `bench_sglang.py` imports `vllm.transformers_utils.tokenizer`. This stage does not run vLLM as a comparison system.

Download the artifact datasets:

```bash
(
  cd third_party/sglang/benchmark/mmlu
  wget https://people.eecs.berkeley.edu/~hendrycks/data.tar
  tar xf data.tar
)
(
  cd third_party/sglang/benchmark/hellaswag
  wget https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl
)
```

Confirm the checkout before the matrix:

```bash
git -C third_party/sglang rev-parse HEAD
python -c "import sglang; print(sglang.__version__)"
```

The revision is `501f94444529bad2ea944a42c7c38deae986b827` and the version string is `0.1.5`.

### Run

From the repository root, with the environment activated:

```bash
bash scripts/gpu/run_stage1.sh
```

The runner refuses to start when the checkout is a different commit, and it refuses to write rows when `nvidia-smi` cannot see a GPU. A GPU other than one A10G 24GB still runs; those rows are `adapted`.

One server, if you want to launch it by hand:

```bash
bash scripts/gpu/launch_server.sh reuse_on_lpm results/logs/server.log 30000 meta-llama/Llama-2-7b-chat-hf
bash scripts/gpu/launch_server.sh reuse_off results/logs/server.log 30000 meta-llama/Llama-2-7b-chat-hf
```

`results/raw/stage1.jsonl` stays absent until a measured pair finishes. Upstream script output is kept under `results/raw/upstream/`.

To print the gate and the commands on a machine without a GPU:

```bash
python3 scripts/stage1/run_stage1.py --dry-run
```

### Plot paper-versus-ours normalized speedup

After the JSONL has measured rows:

```bash
python3 scripts/analysis/plot_stage1.py
```

The script reads `results/raw/stage1.jsonl` and skips a row that lacks `latency_s` or `num_requests`. It does not fill an empty `hit_rate`.

It writes:

- `results/plots/stage1_on_off.svg` — programs per second for reuse off and reuse on.
- `results/plots/stage1_normalized_speedup.svg` — measured speedup, plus the published context numbers.

Measured speedup at `--parallel 64` is the mean of `num_requests / latency_s` for reuse on, divided by the same mean for reuse off. Measured speedup at `--parallel 1` is the mean `latency_s` for reuse off, divided by the mean `latency_s` for reuse on. Reuse off is 1 on that axis.

The second panel shows Fig. 5 up to 6.4×, Fig. 6 up to 3.7×, and blog Fig. 1 up to 5×. Those ratios compare whole systems (SGLang against vLLM, Guidance, LMQL, or TGI). The panel labels each of them **adapted context**. They sit apart from the measured on/off bars.

A measured bar is labeled **adapted** when its model differs from `meta-llama/Llama-2-7b-chat-hf`, when its GPU differs from one A10G 24GB, or when `faithful` is false. A bar is labeled **faithful** when every row in that bar meets the rule in the experiment map.

---

## Local Environment, Stage 2, Stage 3, and Final HTML Report

To keep all Conda environments, pip wheels, Triton caches, and model weights strictly inside the repository directory (zero writes under `~/`):

```bash
source scripts/gpu/env.sh
export HOME="$PROJECT_ROOT/.cache/home"
export CUDA_VISIBLE_DEVICES=1
MODEL_DIR="$PROJECT_ROOT/models/Llama-2-7b-chat-hf/351844e75ed0bcbbe3f10671b3c808d2b83894ee"
```

### Stage 2: Controlled Agent-Workload Study (`results/raw/stage2.jsonl`)

Design and findings are documented in [docs/stage2-design.md](docs/stage2-design.md) and [docs/stage2-report.md](docs/stage2-report.md).

```bash
bash scripts/gpu/run_stage2.sh --model-path "$MODEL_DIR" --suite full --repeats 1 --skip-existing
bash scripts/gpu/run_stage2.sh --model-path "$MODEL_DIR" --suite core \
  --sweeps tool_delay cache_pressure_workset cache_pressure_capacity --repeats 3 --skip-existing
python3 scripts/analysis/plot_stage2.py
```

### Stage 3: Age-Capped Prefix-Aware Front-End Admission (`results/raw/stage3.jsonl`)

Authorized after Stage 2 measured severe LRU prefix thrashing under constrained KV budgets. Findings and fairness/boundary analysis are in [docs/stage3-report.md](docs/stage3-report.md).

```bash
bash scripts/gpu/run_stage3.sh --model-path "$MODEL_DIR" --suite full --repeats 3 --skip-existing
python3 scripts/analysis/plot_stage3.py
```

### Final Interactive HTML Report & Tests

```bash
python3 -m unittest tests/test_stage1.py tests/test_stage2.py tests/test_stage3.py -v
```

---

## Track B (2026 Extension): Hybrid-Attention `Qwen/Qwen3.5-9B` + Modern SGLang (`0.5.10.post1`)

Track B runs in a completely separate repo-local environment (`.conda/sglang-modern`, zero impact on Track A's frozen `v0.1.5` pin or `stage1..3.jsonl`) to study **dual-pool `MambaRadixCache`** (3:1 Gated DeltaNet + Full Attention) and **tiered L2 Host DRAM `HiCache`** across Stages 4A, 4B, and 4C (210 real GPU runs, 0 errors).

- Proposal v2.0: [docs/CSCI5540_Project_Proposal.pdf](docs/CSCI5540_Project_Proposal.pdf)
- Implementation blueprint: [docs/stage4-qwen35-plan.md](docs/stage4-qwen35-plan.md)
- Stage 4B diagnosis & gate: [docs/stage4b-diagnosis.md](docs/stage4b-diagnosis.md)
- Stage 4C evaluation & RQ1–RQ4 synthesis: [docs/stage4c-report.md](docs/stage4c-report.md)
- Live progress log: [docs/trackk_b_progress.md](docs/trackk_b_progress.md)

```bash
source scripts/gpu/env_modern.sh
python3 -m unittest tests/test_stage4.py -v

# Stage 4A (6 probes), Stage 4B (102 rows), Stage 4C (102 rows)
bash scripts/gpu/run_stage4.sh probe
bash scripts/gpu/run_stage4.sh stage4b --skip-existing
bash scripts/gpu/run_stage4.sh stage4c --repeats 3 --skip-existing

# Regenerate Track B SVG plots and the Two-Era 421-row interactive HTML report
python3 scripts/analysis/plot_stage4.py
python3 scripts/analysis/build_final_html_report.py
# Output: report/final_report.html (self-contained, offline interactive report built from all 421 real JSONL rows)
```
