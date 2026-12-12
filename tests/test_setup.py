"""Check Track A input setup without a GPU, network or the upstream packages."""
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.gpu import prepare_benchmarks as setup


class SetupTests(unittest.TestCase):
    def test_failed_download_can_be_retried_and_verified_cache_is_reused(self):
        digest = hashlib.sha256(b"complete").hexdigest()
        contents = iter([b"truncated", b"complete"])

        def fetch(args, check):
            Path(args[args.index("-o") + 1]).write_bytes(next(contents))

        with tempfile.TemporaryDirectory() as root, patch.object(setup.subprocess, "run", side_effect=fetch) as curl:
            target = Path(root) / "inputs" / "file"
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                setup.download("https://example.org/file", target, digest)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("file.part").exists())
            setup.download("https://example.org/file", target, digest)
            setup.download("https://example.org/file", target, digest)
            self.assertEqual(curl.call_count, 2)
            self.assertEqual(target.read_bytes(), b"complete")

    def test_mmlu_prepares_the_cache_used_by_the_client(self):
        tokenizer = Mock()
        tokenizer.encoding_for_model.return_value.name = "cl100k_base"
        with tempfile.TemporaryDirectory() as root, patch.object(setup, "ROOT", Path(root)), \
                patch.dict(sys.modules, tiktoken=tokenizer), patch.dict(os.environ), \
                patch.object(setup, "download") as fetch:
            setup.prepare_tokenizer()
            url, path, _ = fetch.call_args.args
            self.assertEqual(path.parent, Path(root) / ".cache/tiktoken")
            self.assertEqual(os.environ["TIKTOKEN_CACHE_DIR"], str(path.parent))
            self.assertEqual(path.name, hashlib.sha1(url.encode()).hexdigest())
            tokenizer.encoding_for_model.assert_called_once_with("gpt-3.5-turbo")
            tokenizer.encoding_for_model.return_value.name = "wrong"
            with self.assertRaisesRegex(ValueError, "Unexpected MMLU tokenizer"):
                setup.prepare_tokenizer()
