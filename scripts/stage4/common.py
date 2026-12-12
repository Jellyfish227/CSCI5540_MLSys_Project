"""Common server lifecycle, telemetry parsing, SSE client, and stats for Stage 4 (Qwen3.5-9B)."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QWEN35_SHA = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DEFAULT_MODEL_PATH = str(ROOT / "models" / "Qwen3.5-9B" / DEFAULT_QWEN35_SHA)
NO_PROXIES = {"http": None, "https": None}

_RE_MAMBA_ALLOC = re.compile(
    r"Mamba Cache is allocated\.\s*max_mamba_cache_size:\s*(\d+),\s*"
    r"conv_state size:\s*([0-9.]+)\s*GB,\s*ssm_state size:\s*([0-9.]+)\s*GB",
    re.I,
)
_RE_KV_ALLOC = re.compile(
    r"KV Cache is allocated\.\s*#tokens:\s*(\d+),\s*K size:\s*([0-9.]+)\s*GB,\s*V size:\s*([0-9.]+)\s*GB",
    re.I,
)
_RE_MAX_TOTAL = re.compile(
    r"max_total_num_tokens=(\d+),\s*chunked_prefill_size=(\d+),\s*max_prefill_tokens=(\d+),\s*max_running_requests=(\d+)",
    re.I,
)
_RE_PREFILL_LINE = re.compile(
    r"Prefill batch,.*?#new-token:\s*(\d+),\s*#cached-token:\s*(\d+),"
    r".*?full token usage:\s*([0-9.]+),\s*mamba usage:\s*([0-9.]+)",
    re.I,
)
_RE_DECODE_LINE = re.compile(
    r"Decode batch,.*?#running-req:\s*(\d+),\s*#full token:\s*(\d+),\s*"
    r"full token usage:\s*([0-9.]+),\s*mamba num:\s*(\d+),\s*mamba usage:\s*([0-9.]+)",
    re.I,
)


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (rank - lo)


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(float(v) for v in values) / len(values)


def snapshot_revision(model_path: str) -> str | None:
    name = Path(model_path).name
    return name if re.fullmatch(r"[0-9a-f]{40}", name) else None


def probe_gpu_info() -> dict[str, Any]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                vis,
                "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_index": vis,
            "gpu_name": parts[0] if len(parts) > 0 else "unknown",
            "gpu_memory_mib": int(float(parts[1])) if len(parts) > 1 else None,
            "driver_version": parts[2] if len(parts) > 2 else "unknown",
            "pcie_gen": int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None,
            "pcie_width": int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None,
        }
    except Exception:
        return {"gpu_index": vis, "gpu_name": "unknown"}


def get_sglang_version() -> str:
    try:
        import sglang

        return str(getattr(sglang, "__version__", "unknown"))
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class ServerConfig:
    model_path: str = DEFAULT_MODEL_PATH
    port: int = 31000
    tp_size: int = 1
    page_size: int = 64
    context_length: int = 65536
    mem_fraction_static: float = 0.50
    max_total_tokens: int | None = None
    max_mamba_cache_size: int | None = None
    mamba_full_memory_ratio: float | None = None
    mamba_scheduler_strategy: str = "extra_buffer"  # no_buffer | extra_buffer | auto
    mamba_ssm_dtype: str | None = None
    schedule_policy: str = "lpm"  # lpm | fcfs
    disable_radix_cache: bool = False
    enable_hierarchical_cache: bool = False
    hicache_ratio: float = 2.5
    hicache_size: int | None = None
    hicache_io_backend: str = "direct"
    hicache_write_policy: str = "write_through"
    chunked_prefill_size: int = 8192
    max_prefill_tokens: int = 16384
    disable_cuda_graph: bool = True
    extra_args: tuple[str, ...] = ()

    def build_argv(self) -> list[str]:
        eff_strategy = "no_buffer" if self.disable_radix_cache else self.mamba_scheduler_strategy
        page_size = 1 if eff_strategy == "no_buffer" else self.page_size
        cmd = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model_path,
            "--tp",
            str(self.tp_size),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--page-size",
            str(page_size),
            "--context-length",
            str(self.context_length),
            "--mem-fraction-static",
            f"{self.mem_fraction_static:.3f}",
            "--schedule-policy",
            self.schedule_policy,
            "--chunked-prefill-size",
            str(self.chunked_prefill_size),
            "--max-prefill-tokens",
            str(self.max_prefill_tokens),
            "--stream-interval",
            "1",
            "--enable-metrics",
        ]
        if self.disable_cuda_graph:
            cmd.append("--disable-cuda-graph")
        if self.max_total_tokens is not None:
            cmd.extend(["--max-total-tokens", str(self.max_total_tokens)])
        if self.max_mamba_cache_size is not None:
            cmd.extend(["--max-mamba-cache-size", str(self.max_mamba_cache_size)])
        if self.mamba_full_memory_ratio is not None:
            cmd.extend(["--mamba-full-memory-ratio", f"{self.mamba_full_memory_ratio:.4f}"])
        if eff_strategy:
            cmd.extend(["--mamba-scheduler-strategy", eff_strategy])
        if self.mamba_ssm_dtype:
            cmd.extend(["--mamba-ssm-dtype", self.mamba_ssm_dtype])
        if self.disable_radix_cache:
            cmd.append("--disable-radix-cache")
        if self.enable_hierarchical_cache:
            cmd.append("--enable-hierarchical-cache")
            cmd.extend(["--hicache-io-backend", self.hicache_io_backend])
            cmd.extend(["--hicache-write-policy", self.hicache_write_policy])
            if self.hicache_size is not None:
                cmd.extend(["--hicache-size", str(self.hicache_size)])
            else:
                cmd.extend(["--hicache-ratio", f"{self.hicache_ratio:.2f}"])
        cmd.extend(self.extra_args)
        return cmd

    def config_key(self) -> tuple:
        return tuple(self.build_argv())


def parse_startup_log(log_text: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "max_mamba_cache_size": None,
        "mamba_conv_gb": None,
        "mamba_ssm_gb": None,
        "max_total_num_tokens": None,
        "kv_k_gb": None,
        "kv_v_gb": None,
        "max_running_requests": None,
    }
    m = _RE_MAMBA_ALLOC.search(log_text)
    if m:
        info["max_mamba_cache_size"] = int(m.group(1))
        info["mamba_conv_gb"] = float(m.group(2))
        info["mamba_ssm_gb"] = float(m.group(3))
    m = _RE_KV_ALLOC.search(log_text)
    if m:
        info["max_total_num_tokens"] = int(m.group(1))
        info["kv_k_gb"] = float(m.group(2))
        info["kv_v_gb"] = float(m.group(3))
    m = _RE_MAX_TOTAL.search(log_text)
    if m:
        info["max_total_num_tokens"] = int(m.group(1))
        info["max_running_requests"] = int(m.group(4))
    return info


def parse_log_window(log_text: str) -> dict[str, Any]:
    """Parse prefill/decode stats and warnings from a trial's slice of server log."""
    new_tokens = 0
    cached_tokens = 0
    full_usages: list[float] = []
    mamba_usages: list[float] = []
    warnings: list[str] = []
    for line in log_text.splitlines():
        mp = _RE_PREFILL_LINE.search(line)
        if mp:
            new_tokens += int(mp.group(1))
            cached_tokens += int(mp.group(2))
            full_usages.append(float(mp.group(3)))
            mamba_usages.append(float(mp.group(4)))
        md = _RE_DECODE_LINE.search(line)
        if md:
            full_usages.append(float(md.group(3)))
            mamba_usages.append(float(md.group(5)))
        low = line.lower()
        if "out of memory" in low and "cuda_oom" not in warnings:
            warnings.append("cuda_oom")
        if "retract" in low and "retract" not in warnings:
            warnings.append("retract")
    total_prompt = new_tokens + cached_tokens
    return {
        "log_new_tokens": new_tokens,
        "log_cached_tokens": cached_tokens,
        "log_hit_rate": (cached_tokens / total_prompt) if total_prompt > 0 else None,
        "full_token_usage_max": max(full_usages) if full_usages else None,
        "full_token_usage_mean": mean(full_usages),
        "mamba_usage_max": max(mamba_usages) if mamba_usages else None,
        "mamba_usage_mean": mean(mamba_usages),
        "server_warnings": warnings,
    }


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key_raw, val_s = parts[0], parts[-1]
        name = key_raw.split("{", 1)[0]
        try:
            val = float(val_s)
        except ValueError:
            continue
        if name in (
            "sglang:cache_hit_rate",
            "sglang:token_usage",
            "sglang:full_token_usage",
            "sglang:mamba_usage",
            "sglang:num_queue_reqs",
            "sglang:num_running_reqs",
        ) or "hicache" in name.lower() or "mamba" in name.lower():
            # Keep mode label if present for realtime_tokens_total
            m_mode = re.search(r'mode="([^"]+)"', key_raw)
            k = f"{name}[{m_mode.group(1)}]" if m_mode else name
            out[k] = val
    return out


def stream_generate_ids(
    *,
    base_url: str,
    input_ids: Sequence[int],
    max_new_tokens: int = 32,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Call modern SGLang 0.5.x POST /generate with exact input_ids and SSE streaming."""
    import requests

    payload = {
        "input_ids": list(input_ids),
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t_first: float | None = None
    last_obj: dict[str, Any] | None = None

    with requests.post(
        f"{base_url.rstrip('/')}/generate",
        json=payload,
        stream=True,
        timeout=(30.0, timeout_s),
        proxies=NO_PROXIES,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            if raw_line.startswith("data:"):
                body = raw_line[5:].strip()
                if body == "[DONE]":
                    break
                if t_first is None:
                    t_first = time.perf_counter()
                last_obj = json.loads(body)

    t_done = time.perf_counter()
    if last_obj is None:
        raise RuntimeError("empty SSE response from /generate")

    meta = last_obj.get("meta_info") or {}
    return {
        "t_first_token": t_first if t_first is not None else t_done,
        "t_done": t_done,
        "text": last_obj.get("text", ""),
        "prompt_tokens": meta.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "e2e_latency": meta.get("e2e_latency"),
        "finish_reason": meta.get("finish_reason"),
    }


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


@dataclass
class ModernSGLangServer:
    config: ServerConfig
    log_path: Path
    ready_timeout_s: float = 900.0
    proc: subprocess.Popen | None = field(default=None, init=False)
    startup_info: dict[str, Any] = field(default_factory=dict, init=False)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.port}"

    def start(self) -> dict[str, Any]:
        if _port_open(self.config.port):
            raise RuntimeError(f"Port {self.config.port} is already in use")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = self.config.build_argv()
        with self.log_path.open("w", encoding="utf-8") as fout:
            self.proc = subprocess.Popen(
                argv,
                stdout=fout,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            return self._wait_and_warm_up()
        except BaseException:
            self.stop()
            raise

    def _wait_and_warm_up(self) -> dict[str, Any]:
        import requests

        t0 = time.time()
        while time.time() - t0 < self.ready_timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(
                    f"Modern SGLang exited early (rc={self.proc.returncode}):\n{tail}"
                )
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2.0, proxies=NO_PROXIES)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1.5)
        else:
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise TimeoutError(f"Server did not become ready within {self.ready_timeout_s}s:\n{tail}")

        # Warm up Triton/GDN kernels with one short out-of-trace request, then flush cache.
        _ = stream_generate_ids(
            base_url=self.base_url,
            input_ids=[11, 22, 33, 44] * 32,
            max_new_tokens=4,
            timeout_s=180.0,
        )
        self.flush_cache()
        self.startup_info = parse_startup_log(
            self.log_path.read_text(encoding="utf-8", errors="replace")
        )
        return self.startup_info

    def log_offset(self) -> int:
        return self.log_path.stat().st_size if self.log_path.exists() else 0

    def read_log_since(self, offset: int) -> str:
        if not self.log_path.exists():
            return ""
        with self.log_path.open("rb") as fin:
            fin.seek(offset)
            return fin.read().decode("utf-8", errors="replace")

    def flush_cache(self) -> None:
        import requests

        r = requests.post(f"{self.base_url}/flush_cache", timeout=30.0, proxies=NO_PROXIES)
        if r.status_code != 200:
            raise RuntimeError(f"/flush_cache failed: {r.status_code} {r.text}")
        time.sleep(0.2)

    def get_metrics(self) -> dict[str, float]:
        import requests

        r = requests.get(f"{self.base_url}/metrics", timeout=10.0, proxies=NO_PROXIES)
        r.raise_for_status()
        return parse_prometheus_metrics(r.text)

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        pgid = proc.pid
        if proc.poll() is None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)
        deadline = time.time() + 30
        while time.time() < deadline:
            alive = True
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                alive = False
            if not alive and not _port_open(self.config.port):
                return
            time.sleep(0.5)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
