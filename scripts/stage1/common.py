"""Stage 1 trial identity, recording, and log parsing.

The runner calls the pinned upstream benchmarks. It does not implement a cache,
a scheduler, or an agent harness. Numbers enter a result row only after the
upstream script has written them, or after the server log has printed them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


PIN_COMMIT = "501f94444529bad2ea944a42c7c38deae986b827"
SGLANG_VERSION = "0.1.5"
MODEL_PATH = "meta-llama/Llama-2-7b-chat-hf"
PRECISION = "float16"
CHAT_SEED = 42
WARMUP_TEXT = "STAGE1-WARMUP-NOT-A-BENCHMARK-PREFIX"
WORKLOADS = ("mmlu", "hellaswag", "mt_short", "mt_long")
CONDITIONS = ("reuse_on_lpm", "reuse_off")
PARALLELS = (64, 1)

# nvidia-smi reports the 24GB A10G near 23028 MiB.
A10G_MIB_MIN = 22000
A10G_MIB_MAX = 25000

ROW_KEYS = (
    "run_id",
    "stage",
    "paper_figure",
    "workload",
    "condition",
    "faithful",
    "adaptation_reasons",
    "git_revision",
    "sglang_version",
    "model_path",
    "model_revision",
    "tokenizer_revision",
    "precision",
    "gpu_name",
    "gpu_memory_gb",
    "server_command",
    "client_command",
    "parallel",
    "nsub",
    "num_questions",
    "num_qa",
    "turns",
    "long",
    "seed",
    "output_length_cap",
    "output_length_mode",
    "trace_id",
    "repeat",
    "tensor_parallelism",
    "max_total_num_token",
    "max_prefill_num_token",
    "latency_s",
    "num_requests",
    "programs_per_s",
    "accuracy",
    "ttft_s",
    "request_latency_s",
    "output_tokens_per_s",
    "cached_tokens",
    "new_tokens",
    "hit_rate",
    "notes",
)

_CAPACITY_RE = re.compile(
    r"Rank\s+\d+:\s*max_total_num_token=(\d+),\s*max_prefill_num_token=(\d+)"
)
_CACHE_RE = re.compile(r"#cached_token:\s*(\d+)\.\s*#new_token:\s*(\d+)\.")
_TTFT_RE = re.compile(
    r"(?i)\bttft(?:_s)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|seconds)\b"
)
_REQUEST_LATENCY_RE = re.compile(
    r"(?i)\brequest_latency_s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)"
)
_OUTPUT_TPS_RE = re.compile(
    r"(?i)\boutput_tokens_per_s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)"
)


class PairMismatch(Exception):
    def __init__(self, kinds: list[str]):
        self.kinds = kinds
        super().__init__("on/off mismatch: " + ", ".join(kinds))


@dataclass(frozen=True)
class TrialSpec:
    workload: str
    condition: str
    model_path: str
    port: int
    parallel: int
    repeat: int
    seed: int | None
    nsub: int | None
    ntrain: int | None
    num_questions: int | None
    num_shot: int | None
    num_qa: int | None
    turns: int | None
    long: bool | None
    min_len_q: int | None
    max_len_q: int | None
    min_new_tokens: int | None
    max_new_tokens: int | None
    output_length_cap: int | None
    output_length_mode: str
    trace_id: str
    paper_figure: str
    server_argv: tuple
    client_prefix: tuple
    client_cwd: str

    @property
    def run_id(self) -> str:
        return f"{self.workload}-{self.condition}-p{self.parallel}-r{self.repeat}"

    @property
    def server_command(self) -> str:
        return " ".join(self.server_argv)


@dataclass(frozen=True)
class MachineInfo:
    git_revision: str | None
    sglang_version: str | None
    model_revision: str | None
    tokenizer_revision: str | None
    precision: str | None
    gpu_name: str | None
    gpu_memory_gb: float | None
    gpu_reasons: tuple
    pin_reasons: tuple
    tiktoken_version: str | None


def server_argv(python: str, model_path: str, port: int, condition: str) -> tuple:
    if condition not in CONDITIONS:
        raise ValueError(f"unsupported condition: {condition}")
    argv = [
        python,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--port",
        str(port),
    ]
    if condition == "reuse_off":
        argv.extend(["--model-mode", "no-cache"])
    forbidden = ("--schedule-heuristic", "--model-mode", "flashinfer", "--tp-size", "--dtype")
    if condition == "reuse_on_lpm":
        for flag in forbidden:
            if flag in argv:
                raise ValueError(flag)
    else:
        for flag in ("--schedule-heuristic", "flashinfer", "--tp-size", "--dtype"):
            if flag in argv:
                raise ValueError(flag)
    return tuple(argv)


def paper_figure(workload: str, parallel: int) -> str:
    if parallel == 64:
        figures = ["fig5"]
        if workload in ("mmlu", "mt_short"):
            figures.append("fig8c")
        figures.extend(["fig13", "blog1"])
        return ",".join(figures)
    if parallel == 1:
        return "fig6"
    return ""


def _trace_id(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def make_spec(
    workload: str,
    condition: str,
    *,
    python: str,
    model_path: str = MODEL_PATH,
    port: int = 30000,
    parallel: int = 64,
    repeat: int = 1,
) -> TrialSpec:
    if workload not in WORKLOADS:
        raise ValueError(f"unsupported workload: {workload}")
    common = {
        "seed": None,
        "nsub": None,
        "ntrain": None,
        "num_questions": None,
        "num_shot": None,
        "num_qa": None,
        "turns": None,
        "long": None,
        "min_len_q": None,
        "max_len_q": None,
        "min_new_tokens": None,
        "max_new_tokens": None,
        "output_length_cap": None,
        "output_length_mode": "max_new_tokens",
        "client_cwd": "",
        "client_prefix": (),
    }
    host_args = (
        "--host",
        "http://127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        str(parallel),
    )
    if workload == "mmlu":
        common.update(
            nsub=10,
            ntrain=5,
            max_new_tokens=1,
            output_length_cap=1,
            output_length_mode="max_new_tokens",
            client_cwd="benchmark/mmlu",
            client_prefix=(
                python,
                "bench_sglang.py",
                "--nsub",
                "10",
                "--ntrain",
                "5",
                *host_args,
            ),
        )
    elif workload == "hellaswag":
        common.update(
            num_questions=200,
            num_shot=20,
            output_length_cap=None,
            output_length_mode="select",
            client_cwd="benchmark/hellaswag",
            client_prefix=(
                python,
                "bench_sglang.py",
                "--num-questions",
                "200",
                "--num-shot",
                "20",
                *host_args,
            ),
        )
    else:
        long = workload == "mt_long"
        min_new = 256 if long else 4
        max_new = 512 if long else 8
        prefix = [
            python,
            "bench_sglang.py",
            "--tokenizer",
            model_path,
            "--turns",
            "4",
            "--num-qa",
            "20",
            *host_args,
        ]
        if long:
            prefix.append("--long")
        common.update(
            seed=CHAT_SEED,
            num_qa=20,
            turns=4,
            long=long,
            min_len_q=256,
            max_len_q=512,
            min_new_tokens=min_new,
            max_new_tokens=max_new,
            output_length_cap=max_new,
            output_length_mode="max_new_tokens",
            client_cwd="benchmark/multi_turn_chat",
            client_prefix=tuple(prefix),
        )
    payload = {
        "workload": workload,
        "model_path": model_path,
        "parallel": parallel,
        "seed": common["seed"],
        "nsub": common["nsub"],
        "ntrain": common["ntrain"],
        "num_questions": common["num_questions"],
        "num_shot": common["num_shot"],
        "num_qa": common["num_qa"],
        "turns": common["turns"],
        "long": common["long"],
        "min_len_q": common["min_len_q"],
        "max_len_q": common["max_len_q"],
        "min_new_tokens": common["min_new_tokens"],
        "max_new_tokens": common["max_new_tokens"],
        "output_length_mode": common["output_length_mode"],
        "data_gen_seed": CHAT_SEED if workload.startswith("mt_") else None,
    }
    return TrialSpec(
        workload=workload,
        condition=condition,
        model_path=model_path,
        port=port,
        parallel=parallel,
        repeat=repeat,
        trace_id=_trace_id(payload),
        paper_figure=paper_figure(workload, parallel),
        server_argv=server_argv(python, model_path, port, condition),
        **common,
    )


def iter_pairs(
    *,
    python: str,
    model_path: str = MODEL_PATH,
    port: int = 30000,
    repeats: int = 3,
    parallels: tuple = PARALLELS,
    workloads: tuple = WORKLOADS,
):
    if repeats < 3:
        raise ValueError("Stage 1 repeats at least 3 seeded runs")
    for workload in workloads:
        for parallel in parallels:
            for repeat in range(1, repeats + 1):
                on = make_spec(
                    workload,
                    "reuse_on_lpm",
                    python=python,
                    model_path=model_path,
                    port=port,
                    parallel=parallel,
                    repeat=repeat,
                )
                off = make_spec(
                    workload,
                    "reuse_off",
                    python=python,
                    model_path=model_path,
                    port=port,
                    parallel=parallel,
                    repeat=repeat,
                )
                yield on, off


def mismatch_kinds(left: TrialSpec, right: TrialSpec) -> list[str]:
    kinds = []
    if left.model_path != right.model_path:
        kinds.append("model")
    cap_fields = (
        "output_length_cap",
        "output_length_mode",
        "min_new_tokens",
        "max_new_tokens",
    )
    if any(getattr(left, name) != getattr(right, name) for name in cap_fields):
        kinds.append("output-length cap")
    trace_fields = (
        "workload",
        "trace_id",
        "parallel",
        "seed",
        "nsub",
        "ntrain",
        "num_questions",
        "num_shot",
        "num_qa",
        "turns",
        "long",
        "min_len_q",
        "max_len_q",
        "repeat",
        "port",
        "client_cwd",
        "client_prefix",
    )
    if any(getattr(left, name) != getattr(right, name) for name in trace_fields):
        kinds.append("trace")
    return kinds


def assert_same_spec(left: TrialSpec, right: TrialSpec) -> None:
    kinds = mismatch_kinds(left, right)
    if kinds:
        raise PairMismatch(kinds)


def mismatch_rows(left: dict, right: dict) -> list[str]:
    kinds = []
    if left.get("model_path") != right.get("model_path"):
        kinds.append("model")
    if left.get("output_length_cap") != right.get("output_length_cap") or left.get(
        "output_length_mode"
    ) != right.get("output_length_mode"):
        kinds.append("output-length cap")
    trace_keys = (
        "workload",
        "trace_id",
        "parallel",
        "seed",
        "nsub",
        "ntrain",
        "num_questions",
        "num_shot",
        "num_qa",
        "turns",
        "long",
        "repeat",
        "num_requests",
        "model_revision",
        "tokenizer_revision",
    )
    if any(left.get(key) != right.get(key) for key in trace_keys):
        kinds.append("trace")
    return kinds


def assert_same_rows(left: dict, right: dict) -> None:
    kinds = mismatch_rows(left, right)
    if kinds:
        raise PairMismatch(kinds)


def client_command(spec: TrialSpec, result_file: str) -> str:
    return " ".join((*spec.client_prefix, "--result-file", result_file))


def parse_nvidia_smi(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        rows.append(
            {"index": parts[0], "name": parts[1], "memory_mib": float(parts[2])}
        )
    return rows


def select_gpu(rows: list[dict], visible: str | None) -> tuple[dict | None, list[str]]:
    if not rows:
        return None, ["GPU was not recorded"]
    if visible is None or visible.strip() == "":
        chosen = list(rows)
    else:
        ids = [item.strip() for item in visible.split(",") if item.strip()]
        if len(ids) != 1:
            names = "; ".join(row["name"] for row in rows)
            return {"name": names, "memory_gb": None}, ["GPU is not one A10G 24GB"]
        chosen = [row for row in rows if row["index"] == ids[0]]
        if not chosen and len(rows) == 1:
            chosen = list(rows)
    if len(chosen) != 1:
        names = "; ".join(row["name"] for row in rows)
        return {"name": names, "memory_gb": None}, ["GPU is not one A10G 24GB"]
    gpu = chosen[0]
    memory_gb = round(gpu["memory_mib"] / 1024, 2)
    info = {"name": gpu["name"], "memory_gb": memory_gb}
    name = gpu["name"]
    if "A10G" in name and A10G_MIB_MIN <= gpu["memory_mib"] <= A10G_MIB_MAX:
        return info, []
    return info, ["GPU is not one A10G 24GB"]


def is_a10g_24gb(name: str | None, memory_gb: float | None) -> bool:
    """True for one A10G in the 24GB class after nvidia-smi MiB is rounded to GB."""
    if not name or "A10G" not in name or memory_gb is None:
        return False
    return 21.0 <= float(memory_gb) <= 25.0


def normalize_precision(dtype) -> str | None:
    if dtype is None:
        return None
    text = str(dtype).lower()
    if text in ("float16", "fp16", "torch.float16"):
        return "float16"
    return str(dtype)


def workload_reasons(spec: TrialSpec) -> list[str]:
    reasons = []
    if spec.workload == "mmlu" and (spec.nsub != 10 or spec.ntrain != 5):
        reasons.append("workload size differs from MMLU --nsub 10")
    if spec.workload == "hellaswag" and (spec.num_questions != 200 or spec.num_shot != 20):
        reasons.append("workload size differs from HellaSwag --num-questions 200")
    if spec.workload in ("mt_short", "mt_long"):
        if spec.num_qa != 20 or spec.turns != 4 or spec.seed != CHAT_SEED:
            reasons.append("workload size differs from multi-turn num_qa 20")
        if spec.workload == "mt_short" and (spec.min_new_tokens != 4 or spec.max_new_tokens != 8):
            reasons.append("short-answer length differs from 4-8 tokens")
        if spec.workload == "mt_long" and (spec.min_new_tokens != 256 or spec.max_new_tokens != 512):
            reasons.append("long-answer length differs from 256-512 tokens")
    if spec.parallel not in PARALLELS:
        reasons.append("parallel is outside the paper settings 1 and 64")
    return reasons


def pin_reasons(machine: MachineInfo, model_path: str) -> list[str]:
    reasons = list(machine.pin_reasons) + list(machine.gpu_reasons)
    if not is_a10g_24gb(machine.gpu_name, machine.gpu_memory_gb):
        if not any("GPU" in reason for reason in reasons):
            reasons.append("GPU is not one A10G 24GB")
    if machine.git_revision != PIN_COMMIT:
        reasons.append(
            f"git revision {machine.git_revision} is not {PIN_COMMIT}"
        )
    if machine.sglang_version != SGLANG_VERSION:
        reasons.append(
            f"sglang version {machine.sglang_version} is not {SGLANG_VERSION}"
        )
    if model_path != MODEL_PATH:
        reasons.append("model is not meta-llama/Llama-2-7b-chat-hf")
    if machine.precision != PRECISION:
        if machine.precision:
            reasons.append(f"precision is {machine.precision}")
        else:
            reasons.append("precision was not read from the checkpoint")
    if not machine.model_revision:
        reasons.append("model revision was not recorded")
    if not machine.tokenizer_revision:
        reasons.append("tokenizer revision was not recorded")
    return reasons


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def parse_server_log(data: bytes) -> dict:
    """Parse counters the pinned server actually prints.

    Cache lines look like `#cached_token: N. #new_token: M.` This commit's
    generate meta_info has prompt_tokens and completion_tokens and does not
    print TTFT, per-request latency, or output tokens/s. Those three stay
    empty unless a log line names them.
    """
    text = data.decode("utf-8", errors="replace")
    capacity = _CAPACITY_RE.search(text)
    matches = _CACHE_RE.findall(text)
    if matches:
        cached = sum(int(item[0]) for item in matches)
        new = sum(int(item[1]) for item in matches)
        denom = cached + new
        hit = (cached / denom) if denom else None
    else:
        cached = new = hit = None
    return {
        "max_total_num_token": int(capacity[1]) if capacity else None,
        "max_prefill_num_token": int(capacity[2]) if capacity else None,
        "cached_tokens": cached,
        "new_tokens": new,
        "hit_rate": hit,
        "ttft_s": _mean([float(value) for value in _TTFT_RE.findall(text)]),
        "request_latency_s": _mean(
            [float(value) for value in _REQUEST_LATENCY_RE.findall(text)]
        ),
        "output_tokens_per_s": _mean(
            [float(value) for value in _OUTPUT_TPS_RE.findall(text)]
        ),
    }


def parse_upstream_result(data: str) -> dict:
    lines = [line for line in data.splitlines() if line.strip()]
    if not lines:
        raise ValueError("upstream result file is empty")
    obj = json.loads(lines[-1])
    if "latency" not in obj or "num_requests" not in obj:
        raise ValueError("upstream result is missing latency or num_requests")
    return obj


def programs_per_s(num_requests, latency_s):
    if num_requests is None or latency_s is None:
        return None
    if latency_s <= 0:
        return None
    return num_requests / latency_s


def notes_for(spec: TrialSpec, metrics: dict, tiktoken_version: str | None) -> str:
    if spec.condition == "reuse_on_lpm":
        coupling = (
            "condition=reuse_on_lpm. Default server, schedule_heuristic=lpm, "
            "radix insert on finish, within-request KV in token_to_kv_pool."
        )
    else:
        coupling = (
            "condition=reuse_off. --model-mode no-cache: radix match returns empty "
            "and insert is a no-op. Decode still allocates from token_to_kv_pool."
        )
    parts = [
        coupling,
        "radix_on_fcfs and radix_on_random were skipped.",
        "No --model-mode flashinfer. The kernel is this commit's default. "
        "The paper text names FlashInfer and Triton.",
        "Fig. 8(c) No Tree-Structure and No Frontend Hint have no flag at this commit and stay unclaimed.",
        "Warmup ran in a separate server process and is not a row. "
        "The measured process started with an empty radix tree.",
        "tensor parallelism 1 (flag omitted; server default).",
        "Repeats are timing repeats of the same prompts. Server random_seed stays at the default 42.",
    ]
    if spec.workload == "mmlu":
        tik = tiktoken_version or "not imported"
        parts.append(
            "MMLU decodes one new token. The few-shot string is capped with "
            f"tiktoken gpt-3.5-turbo (tiktoken {tik}). tokenizer_revision is the Llama-2 tokenizer."
        )
    if spec.workload == "hellaswag":
        parts.append(
            "HellaSwag is 20-shot and uses sgl.select. The artifact script has no max_new_tokens cap."
        )
    if spec.workload.startswith("mt_"):
        parts.append("data_gen.py sets random.seed(42).")
    if metrics.get("cached_tokens") is None:
        parts.append(
            "Server log did not contain #cached_token and #new_token, so cache counters are empty."
        )
    if metrics.get("ttft_s") is None:
        parts.append("TTFT was not printed; ttft_s is empty.")
    if metrics.get("request_latency_s") is None:
        parts.append(
            "Per-request latency was not printed. latency_s is the upstream script wall clock."
        )
    if metrics.get("output_tokens_per_s") is None:
        parts.append("Output tokens/s was not printed; output_tokens_per_s is empty.")
    return " ".join(parts)


def build_row(
    spec: TrialSpec,
    machine: MachineInfo,
    upstream: dict,
    metrics: dict,
    *,
    result_file: str,
) -> dict:
    latency_s = upstream["latency"]
    num_requests = upstream["num_requests"]
    accuracy = upstream["accuracy"] if "accuracy" in upstream else None
    reasons = pin_reasons(machine, spec.model_path) + workload_reasons(spec)
    # A wrong pin is recorded when the caller still builds a row. The launcher
    # refuses to start a checkout that is not the pin.
    row = {
        "run_id": spec.run_id,
        "stage": 1,
        "paper_figure": spec.paper_figure,
        "workload": spec.workload,
        "condition": spec.condition,
        "faithful": len(reasons) == 0,
        "adaptation_reasons": reasons,
        "git_revision": machine.git_revision,
        "sglang_version": machine.sglang_version,
        "model_path": spec.model_path,
        "model_revision": machine.model_revision,
        "tokenizer_revision": machine.tokenizer_revision,
        "precision": machine.precision,
        "gpu_name": machine.gpu_name,
        "gpu_memory_gb": machine.gpu_memory_gb,
        "server_command": spec.server_command,
        "client_command": client_command(spec, result_file),
        "parallel": spec.parallel,
        "nsub": spec.nsub,
        "num_questions": spec.num_questions,
        "num_qa": spec.num_qa,
        "turns": spec.turns,
        "long": spec.long,
        "seed": spec.seed,
        "output_length_cap": spec.output_length_cap,
        "output_length_mode": spec.output_length_mode,
        "trace_id": spec.trace_id,
        "repeat": spec.repeat,
        "tensor_parallelism": 1,
        "max_total_num_token": metrics.get("max_total_num_token"),
        "max_prefill_num_token": metrics.get("max_prefill_num_token"),
        "latency_s": latency_s,
        "num_requests": num_requests,
        "programs_per_s": programs_per_s(num_requests, latency_s),
        "accuracy": accuracy,
        "ttft_s": metrics.get("ttft_s"),
        "request_latency_s": metrics.get("request_latency_s"),
        "output_tokens_per_s": metrics.get("output_tokens_per_s"),
        "cached_tokens": metrics.get("cached_tokens"),
        "new_tokens": metrics.get("new_tokens"),
        "hit_rate": metrics.get("hit_rate"),
        "notes": notes_for(spec, metrics, machine.tiktoken_version),
    }
    return {key: row[key] for key in ROW_KEYS}


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def execute_pair(on: TrialSpec, off: TrialSpec, runner, append) -> None:
    assert_same_spec(on, off)
    on_row = runner(on)
    off_row = runner(off)
    assert_same_rows(on_row, off_row)
    append([on_row, off_row])


def format_gate(spec: TrialSpec, machine: MachineInfo) -> str:
    reasons = pin_reasons(machine, spec.model_path) + workload_reasons(spec)
    label = "faithful" if not reasons else "adapted"
    coupling = "none"
    lines = [
        f"figure: {spec.paper_figure}",
        f"workload: {spec.workload}",
        f"condition: {spec.condition}",
        f"commit: {PIN_COMMIT}",
        f"server_command: {spec.server_command}",
        "client_command: "
        + " ".join(spec.client_prefix)
        + f" --result-file results/raw/upstream/{spec.run_id}.jsonl",
        "metric: latency_s from the upstream script; programs_per_s = num_requests / latency_s",
        f"coupling: {coupling}",
        f"label: {label}",
        "adaptation_reasons: " + ("; ".join(reasons) if reasons else ""),
    ]
    return "\n".join(lines)


def hub_cache_dir(model_path: str) -> Path | None:
    if "/" not in model_path or model_path.startswith("/"):
        return None
    name = "models--" + model_path.replace("/", "--")
    roots = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for root in roots:
        path = root / name
        if path.is_dir():
            return path
    return None


def read_checkpoint(model_path: str) -> tuple[str | None, str | None, str | None]:
    """Return model revision, tokenizer revision, and precision when files exist."""
    revision = None
    local = Path(model_path)
    config_candidates = []
    tokenizer_present = False
    if local.is_dir():
        config_candidates.append(local / "config.json")
        tokenizer_present = (local / "tokenizer_config.json").is_file()
        if re.fullmatch(r"[0-9a-f]{40}", local.name):
            revision = local.name
    hub = hub_cache_dir(model_path)
    if hub is not None:
        ref = hub / "refs" / "main"
        if ref.is_file():
            text = ref.read_text(encoding="utf-8").strip()
            if text:
                revision = text
        snapshots = hub / "snapshots"
        if snapshots.is_dir():
            dirs = [path for path in snapshots.iterdir() if path.is_dir()]
            if revision is None and len(dirs) == 1:
                revision = dirs[0].name
            if revision:
                config_candidates.append(snapshots / revision / "config.json")
                tokenizer_present = tokenizer_present or (
                    snapshots / revision / "tokenizer_config.json"
                ).is_file()
            config_candidates.extend(snapshots.glob("*/config.json"))
    precision = None
    for candidate in config_candidates:
        if candidate.is_file():
            try:
                config = json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            precision = normalize_precision(config.get("torch_dtype") or config.get("dtype"))
            break
    model_revision = revision
    tokenizer_revision = revision if tokenizer_present and revision else None
    return model_revision, tokenizer_revision, precision
