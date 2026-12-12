"""Exercise the standalone CPU example without any installed packages."""

import subprocess
import sys
import unittest
from pathlib import Path


class QuickstartTests(unittest.TestCase):
    def test_standard_library_only(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "quickstart_cpu.py"
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(script)],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [line.split()[:4] for line in result.stdout.splitlines() if "->" in line],
            [["FIFO", "->", "session", "2"], ["Prefix-Age", "->", "session", "1"],
             ["Depth", "->", "session", "0"]],
        )
        self.assertTrue(result.stdout.rstrip().endswith("CPU quickstart passed"))
