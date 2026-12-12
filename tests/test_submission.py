"""Cross-check the published results, experiment plans and execution checks."""
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.analysis.archive import ARCHIVE, ROOT, export_csv, load_archive, verify_files
from scripts.analysis.build_final_html_report import OUT_HTML, render_html
from scripts.analysis.paper_data import OUT, render
from scripts.stage1.common import iter_pairs
from scripts.stage2.common import build_stage2_matrix
from scripts.stage3.run_stage3 import build_stage3_matrix
from scripts.stage4.run_stage4b import build_stage4b_jobs
from scripts.stage4.run_stage4c import build_stage4c_jobs


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_archive()
        cls.rows = cls.data["raw"]

    def test_plan_matches_the_archive(self):
        full = build_stage2_matrix(repeats=1, suite="full")
        selected = [pair for pair in build_stage2_matrix(repeats=3, suite="core")
                    if pair[0].sweep in {"tool_delay", "cache_pressure_workset", "cache_pressure_capacity"}]
        jobs = {
            "1": [r for pair in iter_pairs(python="python") for r in pair],
            "2": [r for pair in full + selected for r in pair],
            "3": build_stage3_matrix(),
            "4B": build_stage4b_jobs(),
            "4C": build_stage4c_jobs(),
        }
        for stage, trials in jobs.items():
            with self.subTest(stage=stage):
                self.assertEqual({r.run_id for r in trials},
                                 {r["run_id"] for r in self.rows if r["stage"] == stage})
        probes = ["split-extra_buffer", "curve-L4k", "curve-L16k", "curve-L32k",
                  "curve-L64k", "split-no_buffer"]
        self.assertEqual([f"s4a-probe-{i}-{name}" for i, name in enumerate(probes, 1)],
                         [r["run_id"] for r in self.rows if r["stage"] == "4A"])
        self.assertEqual(Counter(r["stage"] for r in self.rows if r["status"] == "warn:cuda_oom"),
                         {"2": 1, "3": 8})

    def test_report_inputs_are_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "runs.csv"
            export_csv(self.rows, target)
            self.assertEqual(target.read_bytes(), (ARCHIVE / "runs.csv").read_bytes())
        self.assertEqual(render(self.data), OUT.read_text(encoding="utf-8"))
        body = OUT_HTML.read_text(encoding="utf-8")
        self.assertEqual(body, render_html(self.data))
        embedded, _ = json.JSONDecoder().raw_decode(body.split("const DATA = ", 1)[1])
        self.assertEqual(embedded, self.data)

    def test_manifest_covers_both_data_sets(self):
        verify_files()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "archive").mkdir()
            (root / "archive/test.json").write_text("{}")
            (root / "SHA256SUMS").write_text("0" * 64 + "  archive/test.json\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_files(root)

    def test_hybrid_policy_means_and_paired_tail_direction(self):
        with (ARCHIVE / "runs.csv").open(encoding="utf-8") as file:
            rows = {r["run_id"]: r for r in csv.DictReader(file)}
        for scenario, summaries in self.data["stage4c"]["comparison"].items():
            p95 = {}
            for summary in summaries:
                key = summary["condition"]
                trials = [rows[f"s4c-{scenario}-{key}-rep{i}"] for i in (1, 2, 3)]
                # The rendered per-run times are rounded to whole milliseconds.
                for percentile in ["p50", "p95"]:
                    values = [float(r[percentile + "_ms"]) for r in trials]
                    self.assertAlmostEqual(mean(values), summary[percentile + "_mean"], delta=0.55)
                p95[key] = [float(r["p95_ms"]) for r in trials]
            if scenario in ("hicache_unique_g24", "boundary_short_unique"):
                for direct, gated in zip(p95["stock_hicache_direct"], p95["hybrid_value_age_hicache"], strict=True):
                    if scenario == "hicache_unique_g24":
                        self.assertLess(gated, direct)
                    else:
                        self.assertGreater(gated, direct)

    def test_december_outputs_match_complete_pairs(self):
        root = ROOT / "results/verification"
        for stage, folder, pairs in [(1, "upstream", 6), (2, "stage2_requests", 1)]:
            trials = [json.loads(line) for line in (root / f"stage{stage}.jsonl").read_text().splitlines()]
            self.assertEqual(len(trials), 2 * pairs)
            self.assertEqual({p.stem for p in (root / folder).glob("*.jsonl")},
                             {r["run_id"] for r in trials})
            for on, off in zip(trials[::2], trials[1::2], strict=True):
                self.assertEqual(on["trace_id"], off["trace_id"])
                self.assertEqual((on["condition"], off["condition"]), ("reuse_on_lpm", "reuse_off"))
                self.assertGreater(on["hit_rate"], 0)
                self.assertEqual(off["hit_rate"], 0)
                for row in (on, off):
                    outputs = (root / folder / (row["run_id"] + ".jsonl")).read_text().splitlines()
                    if stage == 1:
                        record = json.loads(outputs[0])
                        self.assertEqual(record["latency"], row["latency_s"])
                        self.assertEqual(record["num_requests"], row["num_requests"])
                    else:
                        self.assertEqual(len(outputs), row["completed_requests"])
                        self.assertEqual(row["error_count"], 0)
