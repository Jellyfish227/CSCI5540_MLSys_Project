"""Stage 3 front-end age-capped prefix-aware admission unit tests."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analysis.plot_stage3 import plot_stage3
from scripts.stage2.replay import stream_sglang_generate
from scripts.stage2.traces import TurnSpec, generate_agent_trace
from scripts.stage3.admission import (
    FCFSAdmissionPolicy,
    PendingTurn,
    PrefixAgeAdmissionPolicy,
    replay_stage3_trace,
)
from scripts.stage3.run_stage3 import build_stage3_matrix, main as stage3_main
from tests.test_stage2 import _MockSGLangHandler, simple_word_encode


def _dummy_pending(session_id: int, group: int, turn_idx: int, t_elig: float, seq: int) -> PendingTurn:
    turn = TurnSpec(
        session_id=session_id,
        prefix_group=group,
        turn_index=turn_idx,
        prompt="p",
        prompt_token_ids=(1, 2),
        expected_shared_prefix_len=1,
        max_new_tokens=4,
    )
    return PendingTurn(turn=turn, t_eligible=t_elig, seq_no=seq, future=None)  # type: ignore[arg-type]


class Stage3Tests(unittest.TestCase):
    def test_prefix_age_policy_locality_and_starvation_guard(self):
        policy = PrefixAgeAdmissionPolicy(age_cap_s=5.0, recent_window=4)

        # Cold queue falls back to FCFS
        q_cold = [
            _dummy_pending(1, 1, 0, 10.5, 2),
            _dummy_pending(0, 0, 0, 10.0, 1),
        ]
        self.assertEqual(policy.select_index(q_cold, now=11.0), 1)
        self.assertEqual(policy.cold_admissions, 1)

        # Mark session 2 (group 2) and session 3 (group 3) as recently completed
        policy.on_request_complete(_dummy_pending(2, 2, 0, 0.0, 0).turn, now=12.0, ok=True)
        policy.on_request_complete(_dummy_pending(3, 3, 0, 0.0, 0).turn, now=13.0, ok=True)

        # Ready queue has: cold session 0 (waited 2s), group-2 match session 5 (waited 1s),
        # and session-2 match (waited 0.5s). Session match must win over group match & cold.
        q_hot = [
            _dummy_pending(0, 0, 0, 12.0, 1),
            _dummy_pending(5, 2, 0, 13.0, 2),
            _dummy_pending(2, 2, 1, 13.5, 3),
        ]
        self.assertEqual(policy.select_index(q_hot, now=14.0), 2)
        self.assertEqual(policy.session_hit_admissions, 1)

        # Without session match, group match must beat cold request
        q_group = [
            _dummy_pending(0, 0, 0, 12.0, 1),
            _dummy_pending(5, 2, 0, 13.0, 2),
        ]
        self.assertEqual(policy.select_index(q_group, now=14.0), 1)
        self.assertEqual(policy.group_hit_admissions, 1)

        # Starvation guard: once session 0 waits >= age_cap_s (5.0s), it preempts hot session 2!
        q_overdue = [
            _dummy_pending(0, 0, 0, 12.0, 1),
            _dummy_pending(2, 2, 1, 16.5, 2),
        ]
        self.assertEqual(policy.select_index(q_overdue, now=17.5), 0)
        self.assertEqual(policy.age_cap_admissions, 1)

    def test_fcfs_policy_strict_order(self):
        policy = FCFSAdmissionPolicy()
        q = [
            _dummy_pending(2, 2, 0, 5.0, 2),
            _dummy_pending(1, 1, 0, 3.0, 1),
            _dummy_pending(3, 3, 0, 4.0, 3),
        ]
        self.assertEqual(policy.select_index(q, now=6.0), 1)

    def test_stage3_matrix_structure_and_dry_run(self):
        specs = build_stage3_matrix(suite="full", repeats=3)
        comp = [s for s in specs if s.suite_group == "comparison"]
        abl = [s for s in specs if s.suite_group == "age_ablation"]
        self.assertEqual(len(comp), 4 * 4 * 3)
        self.assertEqual(len(abl), 5 * 3)
        # All 4 conditions in a scenario+repeat share identical trace_id
        for scenario in ("workset_g12_m024", "workset_g24_m024", "a10g_g12_m026", "tool_delay_g8_m024"):
            tids = {s.trace_id for s in comp if s.scenario == scenario and s.repeat == 1}
            self.assertEqual(len(tids), 1)

        syntax = subprocess.run(
            ["bash", "-n", str(ROOT / "scripts" / "gpu" / "run_stage3.sh")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stage3.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = stage3_main(["--dry-run", "--suite", "full", "--repeats", "3", "--results", str(out)])
            self.assertEqual(code, 0)
            self.assertFalse(out.exists())
            self.assertIn("dry-run: no server launched", buf.getvalue())

    def test_replay_all_three_policy_modes_against_mock_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSGLangHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            trace = generate_agent_trace(
                tokenizer_encode=simple_word_encode,
                prefix_tokens=128,
                turns=3,
                num_sessions=6,
                num_prefix_groups=3,
                turn_prompt_tokens=20,
                turn_tool_tokens=20,
                output_tokens=8,
                seed=42,
            )
            for mode in ("direct", "fcfs", "prefix_age"):
                metrics, recs = replay_stage3_trace(
                    trace,
                    base_url=f"http://127.0.0.1:{port}",
                    policy_mode=mode,
                    admission_limit=2,
                    tool_delay_s=0.02,
                    age_cap_s=0.10,
                    recent_window=4,
                    request_timeout_s=10.0,
                    request_fn=stream_sglang_generate,
                )
                self.assertEqual(metrics["completed_requests"], 18)
                self.assertEqual(metrics["error_count"], 0)
                self.assertEqual(metrics["output_check_failures"], 0)
                # Verify per-session turn order + tool delay preserved
                by_s: dict[int, list] = {}
                for r in recs:
                    by_s.setdefault(r.session_id, []).append(r)
                for s_recs in by_s.values():
                    s_recs.sort(key=lambda x: x.turn_index)
                    for i in range(1, len(s_recs)):
                        self.assertGreaterEqual(s_recs[i].t_eligible - s_recs[i - 1].t_done, 0.015)
        finally:
            server.shutdown()
            server.server_close()

    def test_plot_stage3_from_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stage3.jsonl"
            rows = [
                {
                    "run_id": "s3-workset_g12_m024-reuse_off-r1",
                    "stage": 3,
                    "sweep": "comparison",
                    "experiment_name": "workset_g12_m024",
                    "condition": "reuse_off",
                    "ttft_p50_s": 5.5,
                    "ttft_p95_s": 6.2,
                    "hit_rate": 0.0,
                    "requests_per_s": 3.3,
                    "queue_wait_max_s": 5.0,
                    "error_count": 0,
                },
                {
                    "run_id": "s3-workset_g12_m024-reuse_on_prefix_age-r1",
                    "stage": 3,
                    "sweep": "comparison",
                    "experiment_name": "workset_g12_m024",
                    "condition": "reuse_on_prefix_age",
                    "ttft_p50_s": 2.4,
                    "ttft_p95_s": 6.5,
                    "hit_rate": 0.75,
                    "requests_per_s": 5.2,
                    "queue_wait_max_s": 7.9,
                    "error_count": 0,
                },
                {
                    "run_id": "s3-age-workset_g12_m024-cap5p0-r1",
                    "stage": 3,
                    "sweep": "age_ablation",
                    "experiment_name": "workset_g12_m024",
                    "condition": "reuse_on_prefix_age",
                    "age_cap_s": 5.0,
                    "ttft_p50_s": 2.8,
                    "ttft_p95_s": 5.4,
                    "hit_rate": 0.68,
                    "queue_wait_max_s": 5.1,
                    "age_cap_admissions": 12,
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            written = plot_stage3(p, Path(tmp) / "plots")
            self.assertEqual(len(written), 2)


if __name__ == "__main__":
    unittest.main()
