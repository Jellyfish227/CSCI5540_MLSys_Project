"""Smoke test validation and planning run on CPU without model files."""
import contextlib
import io
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.gpu.smoke import check_pair, preflight
from scripts.stage2.run_stage2 import main


class SmokeTests(unittest.TestCase):
    def setUp(self):
        base = dict(total_requests=16, completed_requests=16, trace_id="example",
                    error_count=0, timeout_count=0, output_check_failures=0,
                    prefix_match_verified=True, new_tokens=2048, server_warnings=[],
                    ttft_p50_s=0.1)
        self.on = dict(base, condition="reuse_on_lpm", cached_tokens=512)
        self.off = dict(base, condition="reuse_off", cached_tokens=0)

    def test_requires_matched_completed_requests_and_cache_counters(self):
        check_pair([self.on, self.off])
        for field, value in [
            ("trace_id", "other"), ("completed_requests", 15), ("error_count", 1),
            ("timeout_count", 1), ("output_check_failures", 1), ("server_warnings", ["cuda_oom"]),
            ("prefix_match_verified", False), ("cached_tokens", 0), ("new_tokens", None),
            ("ttft_p50_s", None),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_pair([{**self.on, field: value}, self.off])
        with self.assertRaises(ValueError):
            check_pair([self.on, {**self.off, "cached_tokens": 42}])
        with self.assertRaises(ValueError):
            check_pair([self.on])

    def test_port_must_be_available_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
            for name in ("config.json", "tokenizer_config.json", "model.safetensors.index.json"):
                (Path(tmp) / name).touch()
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with patch("scripts.gpu.smoke.shutil.which", return_value="nvidia-smi"):
                with self.assertRaisesRegex(SystemExit, "Cannot bind"):
                    preflight(Path(tmp), sock.getsockname()[1], 0.30)

    def test_only_smoke_pair_can_override_the_static_budget(self):
        args = ["--dry-run", "--repeats", "1", "--smoke-mem-fraction", "0.85"]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--suite", "smoke", *args]), 0)
        self.assertEqual(output.getvalue().count("--mem-fraction-static 0.85"), 2)
        for suite in ("core", "full"):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--suite", suite, *args]), 2)

    def test_preflight_rejects_missing_shards_and_insufficient_free_memory(self):
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.gpu.smoke.shutil.which", return_value="nvidia-smi"):
            model = Path(tmp)
            for name in ("config.json", "tokenizer_config.json"):
                (model / name).touch()
            index = {"weight_map": {"layer": "weights.safetensors"}, "metadata": {"total_size": 13 * 2**30}}
            (model / "model.safetensors.index.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(SystemExit, "Missing Llama weights"):
                preflight(model, 0, 0.50)
            (model / "weights.safetensors").touch()
            torch = Mock()
            torch.cuda.device_count.return_value = 1
            torch.cuda.mem_get_info.return_value = (20 * 2**30, 80 * 2**30)
            with patch.dict(sys.modules, torch=torch), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "cannot fit"):
                    preflight(model, 0, 0.50)
