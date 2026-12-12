"""Stage 2 replay harness, trace verifier, log parser, and plotting unit tests.

Fixtures here are strictly for testing and are never written into results/raw/.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analysis.plot_stage2 import plot_stage2
from scripts.stage1.common import PIN_COMMIT, MachineInfo
from scripts.stage2.common import (
    STAGE2_ROW_KEYS,
    build_stage2_matrix,
    build_stage2_row,
    parse_stage2_server_log,
    percentile,
)
from scripts.stage2.replay import replay_agent_trace, stream_sglang_generate
from scripts.stage2.run_stage2 import main as stage2_main
from scripts.stage2.traces import generate_agent_trace, load_tokenizer_encode

LOCAL_LLAMA_DIR = ROOT / "models" / "Llama-2-7b-chat-hf" / "351844e75ed0bcbbe3f10671b3c808d2b83894ee"


def simple_word_encode(text: str) -> list[int]:
    """Deterministic whitespace/char tokenizer simulating token boundaries."""
    if not text:
        return []
    tokens = []
    for piece in text.replace("\n", " \n ").split(" "):
        if piece:
            tokens.append(abs(hash(piece)) % 31999 + 1)
    return tokens


def sample_machine() -> MachineInfo:
    return MachineInfo(
        git_revision=PIN_COMMIT,
        sglang_version="0.1.5",
        model_revision="351844e75ed0bcbbe3f10671b3c808d2b83894ee",
        tokenizer_revision="351844e75ed0bcbbe3f10671b3c808d2b83894ee",
        precision="float16",
        gpu_name="NVIDIA A100 80GB PCIe",
        gpu_memory_gb=80.0,
        gpu_reasons=("GPU is not one A10G 24GB",),
        pin_reasons=(),
        tiktoken_version="0.14.0",
    )


class _MockSGLangHandler(BaseHTTPRequestHandler):
    prefill_delay_s = 0.015
    decode_delay_s = 0.025

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        if self.path != "/generate":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["text"]
        max_new = int(body["sampling_params"]["max_new_tokens"])
        prompt_tok = len(simple_word_encode(prompt))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        time.sleep(self.prefill_delay_s)
        chunk1 = {
            "text": "tok1",
            "meta_info": {"prompt_tokens": prompt_tok, "completion_tokens": 1},
        }
        self.wfile.write((json.dumps(chunk1) + "\0").encode("utf-8"))
        self.wfile.flush()

        time.sleep(self.decode_delay_s)
        chunk2 = {
            "text": "tok1 " + "x" * max(1, max_new),
            "meta_info": {"prompt_tokens": prompt_tok, "completion_tokens": max_new},
        }
        self.wfile.write((json.dumps(chunk2) + "\0").encode("utf-8"))
        self.wfile.flush()


class Stage2Tests(unittest.TestCase):
    def test_matrix_pairs_and_server_commands(self):
        pairs = build_stage2_matrix(suite="core", repeats=3)
        self.assertGreaterEqual(len(pairs), 60)
        sweeps = {on.sweep for on, _ in pairs}
        self.assertEqual(
            sweeps,
            {
                "prefix_length",
                "trajectory_turns",
                "concurrency",
                "tool_delay",
                "cache_pressure_workset",
                "cache_pressure_capacity",
            },
        )
        for on, off in pairs:
            self.assertEqual(on.trace_id, off.trace_id)
            self.assertEqual(on.mem_fraction_static, off.mem_fraction_static)
            self.assertEqual(on.output_tokens, off.output_tokens)
            self.assertIn("--stream-interval", on.server_argv)
            self.assertNotIn("--model-mode", on.server_argv)
            self.assertEqual(off.server_argv[-2:], ("--model-mode", "no-cache"))

    def test_trace_exact_prefix_match_and_determinism(self):
        t1 = generate_agent_trace(
            tokenizer_encode=simple_word_encode,
            prefix_tokens=256,
            turns=4,
            num_sessions=6,
            num_prefix_groups=2,
            turn_prompt_tokens=32,
            turn_tool_tokens=32,
            output_tokens=16,
            seed=42,
            context_len=4096,
        )
        t2 = generate_agent_trace(
            tokenizer_encode=simple_word_encode,
            prefix_tokens=256,
            turns=4,
            num_sessions=6,
            num_prefix_groups=2,
            turn_prompt_tokens=32,
            turn_tool_tokens=32,
            output_tokens=16,
            seed=42,
            context_len=4096,
        )
        self.assertTrue(t1.prefix_match_verified)
        self.assertGreater(t1.theoretical_hit_rate, 0.5)
        self.assertEqual(
            [turn.prompt for s in t1.sessions for turn in s.turns],
            [turn.prompt for s in t2.sessions for turn in s.turns],
        )
        # Sessions in the same prefix group share identical group prefix token IDs
        for g, g_ids in t1.group_prefixes.items():
            for s in t1.sessions:
                if s.prefix_group == g:
                    self.assertEqual(s.turns[0].prompt_token_ids[: len(g_ids)], g_ids)
                for idx in range(1, len(s.turns)):
                    prev = s.turns[idx - 1].prompt_token_ids
                    curr = s.turns[idx].prompt_token_ids
                    self.assertEqual(curr[: len(prev)], prev)

    def test_real_llama_tokenizer_exact_prefix_for_all_core_shapes(self):
        from importlib.util import find_spec
        if find_spec("transformers") is None:
            self.skipTest("requires the Track A tokenizer environment")
        if not LOCAL_LLAMA_DIR.is_dir():
            self.skipTest("local Llama-2 snapshot not present")
        encode = load_tokenizer_encode(str(LOCAL_LLAMA_DIR))
        for prefix_len, turns in ((0, 1), (1024, 1), (2048, 1), (3072, 1), (1024, 4), (1024, 8)):
            trace = generate_agent_trace(
                tokenizer_encode=encode,
                prefix_tokens=prefix_len,
                turns=turns,
                num_sessions=4,
                num_prefix_groups=2,
                turn_prompt_tokens=64,
                turn_tool_tokens=64,
                output_tokens=32,
                seed=42,
                context_len=4096,
            )
            self.assertTrue(trace.prefix_match_verified)
            if prefix_len > 0:
                self.assertGreaterEqual(trace.prefix_tokens_actual_mean, prefix_len - 16)
                self.assertLessEqual(trace.prefix_tokens_actual_mean, prefix_len + 16)
            for s in trace.sessions:
                for turn in s.turns:
                    self.assertLess(len(turn.prompt_token_ids) + turn.max_new_tokens, 4096)

    def test_replay_against_mock_streaming_sglang_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSGLangHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            trace = generate_agent_trace(
                tokenizer_encode=simple_word_encode,
                prefix_tokens=128,
                turns=3,
                num_sessions=4,
                num_prefix_groups=2,
                turn_prompt_tokens=24,
                turn_tool_tokens=24,
                output_tokens=8,
                seed=42,
            )
            tool_delay = 0.04
            with tempfile.TemporaryDirectory() as tmp:
                rec_path = Path(tmp) / "reqs.jsonl"
                metrics, records = replay_agent_trace(
                    trace,
                    base_url=f"http://127.0.0.1:{port}",
                    concurrency=2,
                    tool_delay_s=tool_delay,
                    request_timeout_s=10.0,
                    request_fn=stream_sglang_generate,
                    save_records_path=rec_path,
                )
                self.assertEqual(len(rec_path.read_text(encoding="utf-8").splitlines()), 12)

            self.assertEqual(metrics["total_requests"], 12)
            self.assertEqual(metrics["completed_requests"], 12)
            self.assertEqual(metrics["error_count"], 0)
            self.assertEqual(metrics["timeout_count"], 0)
            self.assertEqual(metrics["output_check_failures"], 0)
            self.assertEqual(metrics["output_tokens_total"], 96)
            self.assertIsNotNone(metrics["ttft_cold_p50_s"])
            self.assertIsNotNone(metrics["ttft_steady_p50_s"])
            self.assertLess(metrics["ttft_mean_s"], metrics["latency_mean_s"])
            # Queue wait must occur because 4 sessions compete for concurrency=2.
            self.assertGreater(metrics["queue_wait_max_s"], 0.01)

            # Verify per-session sequential turn dependency + simulated tool delay.
            by_session: dict[int, list] = {}
            for r in records:
                by_session.setdefault(r.session_id, []).append(r)
            for s_id, s_recs in by_session.items():
                s_recs.sort(key=lambda x: x.turn_index)
                for idx in range(1, len(s_recs)):
                    gap = s_recs[idx].t_eligible - s_recs[idx - 1].t_done
                    self.assertGreaterEqual(
                        gap,
                        tool_delay * 0.85,
                        f"session {s_id} turn {idx} fired too early: gap={gap}",
                    )
        finally:
            server.shutdown()
            server.server_close()

    def test_parse_stage2_server_log_and_build_row(self):
        raw_log = (
            "Rank 0: max_total_num_token=17600, max_prefill_num_token=4096, "
            "context_len=4096, model_mode=[]\n"
            "new fill batch. #seq: 2. #cached_token: 1024. #new_token: 256. "
            "#remaining_req: 1. #running_req: 0\n"
            "new fill batch. #seq: 1. #cached_token: 512. #new_token: 128. "
            "#remaining_req: 0. #running_req: 2\n"
            "#running-req: 4, #token: 4400, token usage: 0.25, #queue-req: 2\n"
            "#running-req: 8, #token: 8800, token usage: 0.50, #queue-req: 6\n"
        ).encode("utf-8")
        parsed = parse_stage2_server_log(raw_log)
        self.assertEqual(parsed["max_total_num_token"], 17600)
        self.assertEqual(parsed["max_prefill_num_token"], 4096)
        self.assertEqual(parsed["context_len"], 4096)
        self.assertEqual(parsed["cached_tokens"], 1536)
        self.assertEqual(parsed["new_tokens"], 384)
        self.assertAlmostEqual(parsed["hit_rate"], 1536 / 1920)
        self.assertAlmostEqual(parsed["kv_occupancy_mean"], 0.375)
        self.assertAlmostEqual(parsed["kv_occupancy_max"], 0.50)
        self.assertEqual(parsed["kv_used_tokens_max"], 8800)
        self.assertEqual(parsed["server_running_req_max"], 8)
        self.assertEqual(parsed["server_queue_req_max"], 6)
        self.assertEqual(parsed["server_warnings"], [])

        oom_parsed = parse_stage2_server_log(
            b"torch.cuda.OutOfMemoryError: CUDA out of memory\nKV cache pool leak detected!\n"
        )
        self.assertEqual(oom_parsed["server_warnings"], ["cuda_oom", "kv_pool_leak"])

        on, _ = build_stage2_matrix(suite="smoke", repeats=1)[0]
        row = build_stage2_row(
            on,
            sample_machine(),
            {
                "prefix_match_verified": True,
                "prefix_tokens_actual_mean": 1024.0,
                "theoretical_shared_tokens": 12000,
                "theoretical_prompt_tokens": 15000,
                "theoretical_hit_rate": 0.8,
            },
            {
                "total_requests": 16,
                "completed_requests": 16,
                "error_count": 0,
                "timeout_count": 0,
                "output_check_failures": 0,
                "wall_time_s": 2.0,
                "requests_per_s": 8.0,
                "output_tokens_total": 256,
                "output_tokens_per_s": 128.0,
                "ttft_p50_s": 0.05,
                "ttft_p95_s": 0.09,
                "ttft_mean_s": 0.055,
                "ttft_cold_p50_s": 0.08,
                "ttft_cold_p95_s": 0.09,
                "ttft_steady_p50_s": 0.04,
                "ttft_steady_p95_s": 0.06,
                "latency_p50_s": 0.25,
                "latency_p95_s": 0.35,
                "latency_mean_s": 0.26,
                "latency_cold_p50_s": 0.30,
                "latency_steady_p50_s": 0.24,
                "queue_wait_p50_s": 0.001,
                "queue_wait_p95_s": 0.005,
                "queue_wait_max_s": 0.006,
                "session_completion_p50_s": 1.2,
                "session_completion_p95_s": 1.4,
                "session_completion_mean_s": 1.25,
            },
            parsed,
        )
        self.assertEqual(tuple(row.keys()), STAGE2_ROW_KEYS)
        self.assertFalse(row["faithful"])

    def test_dry_run_writes_nothing_and_plot_stage2(self):
        syntax = subprocess.run(
            ["bash", "-n", str(ROOT / "scripts" / "gpu" / "run_stage2.sh")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "stage2.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = stage2_main(
                    [
                        "--dry-run",
                        "--suite",
                        "core",
                        "--repeats",
                        "3",
                        "--results",
                        str(out_jsonl),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse(out_jsonl.exists())
            self.assertIn("dry-run: no server launched", buf.getvalue())

            # Test plotting against fixture rows
            fixture_rows = [
                {
                    "run_id": "s2-tool_delay-d0p0-reuse_on_lpm-r1",
                    "stage": 2,
                    "sweep": "tool_delay",
                    "experiment_name": "d0p0",
                    "condition": "reuse_on_lpm",
                    "completed_requests": 32,
                    "ttft_p50_s": 0.05,
                    "ttft_p95_s": 0.08,
                    "hit_rate": 0.85,
                    "theoretical_hit_rate": 0.90,
                    "requests_per_s": 20.0,
                    "session_completion_p50_s": 1.0,
                    "max_total_num_token": 17600,
                },
                {
                    "run_id": "s2-tool_delay-d0p0-reuse_off-r1",
                    "stage": 2,
                    "sweep": "tool_delay",
                    "experiment_name": "d0p0",
                    "condition": "reuse_off",
                    "completed_requests": 32,
                    "ttft_p50_s": 0.25,
                    "ttft_p95_s": 0.35,
                    "hit_rate": 0.0,
                    "theoretical_hit_rate": 0.90,
                    "requests_per_s": 8.0,
                    "session_completion_p50_s": 2.0,
                    "max_total_num_token": 17600,
                },
            ]
            out_jsonl.write_text(
                "\n".join(json.dumps(r) for r in fixture_rows) + "\n",
                encoding="utf-8",
            )
            written = plot_stage2(out_jsonl, Path(tmp) / "plots")
            self.assertEqual(len(written), 1)
            svg = written[0].read_text(encoding="utf-8")
            self.assertIn("5.00x", svg)
            self.assertIn("85.0%", svg)

    def test_percentile_helper(self):
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([3.0], 95), 3.0)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)


if __name__ == "__main__":
    unittest.main()
