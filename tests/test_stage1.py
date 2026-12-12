"""Stage 1 runner checks. Fixtures here are not measurements."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analysis.plot_stage1 import plot
from scripts.stage1.common import (
    MODEL_PATH,
    PIN_COMMIT,
    MachineInfo,
    PairMismatch,
    append_jsonl,
    build_row,
    execute_pair,
    iter_pairs,
    make_spec,
    mismatch_kinds,
    parse_nvidia_smi,
    parse_server_log,
    parse_upstream_result,
    select_gpu,
    server_argv,
)
from scripts.stage1.run_stage1 import main, probe_machine


def faithful_machine() -> MachineInfo:
    return MachineInfo(
        git_revision=PIN_COMMIT,
        sglang_version="0.1.5",
        model_revision="rev-model",
        tokenizer_revision="rev-tokenizer",
        precision="float16",
        gpu_name="NVIDIA A10G",
        gpu_memory_gb=22.49,
        gpu_reasons=(),
        pin_reasons=(),
        tiktoken_version="0.6.0",
    )


def sample_upstream(num_requests=20, latency=1.0, accuracy=None):
    payload = {"latency": latency, "num_requests": num_requests}
    if accuracy is not None:
        payload["accuracy"] = accuracy
    return payload


PINNED_LOG = (
    "Rank 0: max_total_num_token=12345, max_prefill_num_token=2057, context_len=4096\n"
    "new fill batch. #seq: 1. #cached_token: 10. #new_token: 30. "
    "#remaining_req: 0. #running_req: 0\n"
    "new fill batch. #seq: 2. #cached_token: 5. #new_token: 5. "
    "#remaining_req: 0. #running_req: 1\n"
)


class Stage1Tests(unittest.TestCase):
    def test_matrix_is_three_seeded_on_off_pairs(self):
        pairs = list(iter_pairs(python="python3"))
        self.assertEqual(len(pairs), 24)
        workloads = {pair[0].workload for pair in pairs}
        self.assertEqual(workloads, {"mmlu", "hellaswag", "mt_short", "mt_long"})
        repeats = {pair[0].repeat for pair in pairs}
        self.assertEqual(repeats, {1, 2, 3})
        for on, off in pairs:
            self.assertEqual(mismatch_kinds(on, off), [])
            self.assertEqual(on.trace_id, off.trace_id)
            self.assertEqual(on.model_path, off.model_path)
            self.assertEqual(on.output_length_cap, off.output_length_cap)
            self.assertEqual(on.client_prefix, off.client_prefix)
            self.assertNotIn("--model-mode", on.server_argv)
            self.assertNotIn("--schedule-heuristic", on.server_argv)
            self.assertNotIn("flashinfer", on.server_argv)
            self.assertEqual(off.server_argv[-2:], ("--model-mode", "no-cache"))
            self.assertNotIn("--schedule-heuristic", off.server_argv)
            joined = " ".join(on.server_command.split() + off.server_command.split())
            self.assertNotIn("fcfs", joined)
            self.assertNotIn("random", joined)

    def test_output_caps_and_seeds(self):
        mmlu = make_spec("mmlu", "reuse_on_lpm", python="python3", parallel=64, repeat=1)
        hellaswag = make_spec("hellaswag", "reuse_off", python="python3")
        short = make_spec("mt_short", "reuse_on_lpm", python="python3")
        long = make_spec("mt_long", "reuse_off", python="python3")
        self.assertEqual(mmlu.output_length_cap, 1)
        self.assertIsNone(mmlu.seed)
        self.assertEqual(mmlu.nsub, 10)
        self.assertIsNone(hellaswag.output_length_cap)
        self.assertEqual(hellaswag.output_length_mode, "select")
        self.assertEqual(hellaswag.num_questions, 200)
        self.assertEqual(short.output_length_cap, 8)
        self.assertEqual(short.seed, 42)
        self.assertEqual(short.turns, 4)
        self.assertFalse(short.long)
        self.assertEqual(long.output_length_cap, 512)
        self.assertTrue(long.long)
        self.assertIn("--long", long.client_prefix)
        self.assertNotIn("--long", short.client_prefix)
        self.assertIn("--nsub", mmlu.client_prefix)
        self.assertIn("10", mmlu.client_prefix)
        self.assertIn("200", hellaswag.client_prefix)

    def test_pair_fails_on_model_cap_or_trace(self):
        on = make_spec("mt_short", "reuse_on_lpm", python="python3")
        off = make_spec("mt_short", "reuse_off", python="python3")
        other_model = replace(off, model_path="tiny-1b")
        self.assertIn("model", mismatch_kinds(on, other_model))
        other_cap = replace(off, output_length_cap=512, max_new_tokens=512)
        self.assertIn("output-length cap", mismatch_kinds(on, other_cap))
        other_trace = replace(off, seed=1, trace_id="different-trace")
        self.assertIn("trace", mismatch_kinds(on, other_trace))

    def test_execute_pair_writes_only_matching_rows(self):
        on = make_spec("mmlu", "reuse_on_lpm", python="python3", repeat=1)
        off = make_spec("mmlu", "reuse_off", python="python3", repeat=1)
        machine = faithful_machine()
        metrics = parse_server_log(PINNED_LOG.encode())

        def runner(spec, num_requests=20):
            return build_row(
                spec,
                machine,
                sample_upstream(num_requests=num_requests, latency=1.25, accuracy=0.42),
                metrics,
                result_file=f"/tmp/{spec.run_id}.jsonl",
            )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage1.jsonl"
            execute_pair(on, off, runner, lambda rows: append_jsonl(path, rows))
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        saved = [json.loads(line) for line in lines]
        self.assertTrue(all(row["faithful"] for row in saved))
        self.assertEqual(saved[0]["git_revision"], PIN_COMMIT)
        self.assertEqual(saved[0]["model_path"], MODEL_PATH)
        self.assertEqual(saved[0]["gpu_name"], "NVIDIA A10G")
        self.assertIn("--model-mode no-cache", saved[1]["server_command"])
        self.assertNotIn("--model-mode", saved[0]["server_command"])
        self.assertEqual(saved[0]["cached_tokens"], 15)
        self.assertEqual(saved[0]["new_tokens"], 35)
        self.assertAlmostEqual(saved[0]["hit_rate"], 0.3)
        self.assertIsNone(saved[0]["ttft_s"])
        self.assertIsNone(saved[0]["request_latency_s"])
        self.assertIsNone(saved[0]["output_tokens_per_s"])
        self.assertAlmostEqual(saved[0]["programs_per_s"], 20 / 1.25)
        self.assertIn("radix_on_fcfs and radix_on_random were skipped", saved[0]["notes"])
        self.assertIn("empty radix tree", saved[0]["notes"])

        sink = []

        def mismatch_runner(spec):
            count = 20 if spec.condition == "reuse_on_lpm" else 21
            return runner(spec, num_requests=count)

        with self.assertRaises(PairMismatch) as caught:
            execute_pair(on, off, mismatch_runner, sink.append)
        self.assertIn("trace", caught.exception.kinds)
        self.assertEqual(sink, [])

    def test_adapted_model_and_empty_server_metrics(self):
        spec = make_spec(
            "mmlu",
            "reuse_on_lpm",
            python="python3",
            model_path="org/tiny-1b",
        )
        machine = replace(faithful_machine(), gpu_name="Tesla T4", gpu_memory_gb=15.0)
        row = build_row(
            spec,
            machine,
            sample_upstream(),
            parse_server_log(b"server started\n"),
            result_file="/tmp/upstream.jsonl",
        )
        self.assertFalse(row["faithful"])
        self.assertIn("model is not meta-llama/Llama-2-7b-chat-hf", row["adaptation_reasons"])
        self.assertIn("GPU is not one A10G 24GB", row["adaptation_reasons"])
        self.assertEqual(row["gpu_name"], "Tesla T4")
        self.assertIsNone(row["cached_tokens"])
        self.assertIsNone(row["hit_rate"])
        self.assertIn("--model-path org/tiny-1b", row["server_command"])

    def test_server_log_parser_keeps_unprinted_metrics_empty(self):
        parsed = parse_server_log(PINNED_LOG.encode())
        self.assertEqual(parsed["max_total_num_token"], 12345)
        self.assertEqual(parsed["max_prefill_num_token"], 2057)
        self.assertEqual(parsed["cached_tokens"], 15)
        self.assertEqual(parsed["new_tokens"], 35)
        self.assertIsNone(parsed["ttft_s"])
        exposed = parse_server_log(
            b"ttft_s: 0.20 s\nrequest_latency_s: 1.5\noutput_tokens_per_s: 32\n"
        )
        self.assertEqual(exposed["ttft_s"], 0.20)
        self.assertEqual(exposed["request_latency_s"], 1.5)
        self.assertEqual(exposed["output_tokens_per_s"], 32.0)
        self.assertIsNone(exposed["cached_tokens"])
        with self.assertRaises(ValueError):
            parse_upstream_result("")

    def test_gpu_selection(self):
        rows = parse_nvidia_smi("0, NVIDIA A10G, 23028\n")
        info, reasons = select_gpu(rows, None)
        self.assertEqual(reasons, [])
        self.assertEqual(info["name"], "NVIDIA A10G")
        self.assertEqual(info["memory_gb"], 22.49)
        t4, t4_reasons = select_gpu(parse_nvidia_smi("0, Tesla T4, 15109\n"), None)
        self.assertEqual(t4["name"], "Tesla T4")
        self.assertTrue(t4_reasons)
        two, two_reasons = select_gpu(
            parse_nvidia_smi("0, NVIDIA A10G, 23028\n1, NVIDIA A10G, 23028\n"),
            None,
        )
        self.assertIsNone(two["memory_gb"])
        self.assertTrue(two_reasons)
        one, one_reasons = select_gpu(
            parse_nvidia_smi("0, NVIDIA A10G, 23028\n1, NVIDIA A10G, 23028\n"),
            "0",
        )
        self.assertEqual(one_reasons, [])
        self.assertEqual(one["name"], "NVIDIA A10G")
        missing, missing_reasons = select_gpu([], None)
        self.assertIsNone(missing)
        self.assertIn("GPU was not recorded", missing_reasons)

    def test_launch_script_refuses_a_schedule_change(self):
        script = ROOT / "scripts" / "gpu" / "launch_server.sh"
        text = script.read_text(encoding="utf-8")
        self.assertNotIn("schedule-heuristic", text)
        self.assertNotIn("flashinfer", text)
        self.assertIn("--model-mode no-cache", text)
        syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        runner = subprocess.run(
            ["bash", "-n", str(ROOT / "scripts" / "gpu" / "run_stage1.sh")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(runner.returncode, 0, runner.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "server.log"
            refused = subprocess.run(
                ["bash", str(script), "radix_on_fcfs", str(log_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(refused.returncode, 2)
            self.assertIn("Refusing", refused.stderr)
            self.assertFalse(log_path.exists())

    def test_wrong_commit_writes_no_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "sglang"
            home.mkdir()
            subprocess.run(["git", "init"], cwd=home, check=True, capture_output=True)
            (home / "README").write_text("x\n", encoding="utf-8")
            subprocess.run(["git", "add", "README"], cwd=home, check=True, capture_output=True)
            committed = subprocess.run(
                [
                    "git",
                    "-c",
                    "user.email=dev@example.com",
                    "-c",
                    "user.name=Dev",
                    "commit",
                    "-m",
                    "init",
                ],
                cwd=home,
                capture_output=True,
                text=True,
            )
            self.assertEqual(committed.returncode, 0, committed.stderr)
            with self.assertRaises(SystemExit) as caught:
                probe_machine(home, MODEL_PATH, dry_run=False)
            self.assertIn(PIN_COMMIT, str(caught.exception))
            result = Path(tmp) / "stage1.jsonl"
            code = main(
                [
                    "--sglang-home",
                    str(home),
                    "--results",
                    str(result),
                ]
            )
            self.assertEqual(code, 1)
            self.assertFalse(result.exists())

    def test_dry_run_prints_commands_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "stage1.jsonl"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main(
                    [
                        "--dry-run",
                        "--sglang-home",
                        str(Path(tmp) / "missing"),
                        "--results",
                        str(result),
                    ]
                )
            text = buffer.getvalue()
            self.assertEqual(code, 0)
            self.assertFalse(result.exists())
            self.assertEqual(text.count("condition: reuse_on_lpm"), 24)
            self.assertEqual(text.count("condition: reuse_off"), 24)
            self.assertIn("--model-mode no-cache", text)
            self.assertIn("mmlu", text)
            self.assertIn("hellaswag", text)
            self.assertIn("mt_short", text)
            self.assertIn("mt_long", text)
            self.assertIn("--parallel 64", text)
            self.assertIn("--parallel 1", text)
            self.assertNotIn("--schedule-heuristic", text)
            self.assertIn("no result row written", text)

    def test_plot_labels_adapted_and_keeps_paper_context_separate(self):
        def row(workload, condition, parallel, latency, **extra):
            base = {
                "stage": 1,
                "workload": workload,
                "condition": condition,
                "parallel": parallel,
                "latency_s": latency,
                "num_requests": 20,
                "programs_per_s": 999,
                "trace_id": f"{workload}-p{parallel}",
                "model_path": MODEL_PATH,
                "output_length_cap": 1,
                "output_length_mode": "max_new_tokens",
                "gpu_name": "NVIDIA A10G",
                "gpu_memory_gb": 22.49,
                "faithful": True,
                "hit_rate": None,
                "cached_tokens": None,
                "new_tokens": None,
            }
            base.update(extra)
            return base

        rows = [
            row("mmlu", "reuse_on_lpm", 64, 1.0, gpu_name="Tesla T4", gpu_memory_gb=15.0, faithful=False),
            row("mmlu", "reuse_off", 64, 2.0, gpu_name="Tesla T4", gpu_memory_gb=15.0, faithful=False),
            row("hellaswag", "reuse_on_lpm", 64, 1.0, output_length_cap=None, output_length_mode="select"),
            row("hellaswag", "reuse_off", 64, 2.0, output_length_cap=None, output_length_mode="select"),
            row("ghost", "reuse_on_lpm", 64, None),
            row("ghost", "reuse_off", 64, None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            jsonl = folder / "stage1.jsonl"
            jsonl.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
            missing = plot(folder / "absent.jsonl", folder / "out-missing")
            self.assertEqual(missing, [])
            written = plot(jsonl, folder / "out")
            speedup = (folder / "out" / "stage1_normalized_speedup.svg").read_text(encoding="utf-8")
            on_off = (folder / "out" / "stage1_on_off.svg").read_text(encoding="utf-8")
        self.assertEqual(len(written), 2)
        head, tail = speedup.split("HellaSwag p64 throughput", 1)
        self.assertIn("adapted", head)
        self.assertIn("2.00×", head)
        hell, paper = tail.split("Fig. 5 throughput", 1)
        self.assertIn("faithful", hell)
        self.assertIn("adapted context", paper)
        self.assertIn("6.40×", paper)
        self.assertIn("3.70×", paper)
        self.assertIn("5.00×", paper)
        self.assertNotIn("ghost", speedup)
        self.assertNotIn("hit rate", speedup.lower())
        self.assertNotIn("999", on_off)
        self.assertIn("20.00", on_off)
        self.assertIn("10.00", on_off)

    def test_server_argv_matches_the_two_documented_launches(self):
        on = server_argv("python", MODEL_PATH, 30000, "reuse_on_lpm")
        off = server_argv("python", MODEL_PATH, 30000, "reuse_off")
        self.assertEqual(
            on,
            (
                "python",
                "-m",
                "sglang.launch_server",
                "--model-path",
                MODEL_PATH,
                "--port",
                "30000",
            ),
        )
        self.assertEqual(off, on + ("--model-mode", "no-cache"))
        with self.assertRaises(ValueError):
            server_argv("python", MODEL_PATH, 30000, "radix_on_fcfs")


if __name__ == "__main__":
    unittest.main()
