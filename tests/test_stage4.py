"""Unit tests for Track B (Stage 4): Qwen3.5-9B hybrid traces, log parsers, and value-aware admission."""

from __future__ import annotations

import asyncio
import time
import unittest

from scripts.stage4.common import ServerConfig, parse_log_window, parse_startup_log
from scripts.stage4.replay import (
    FCFSAdmissionPolicy,
    HybridValueAgeAdmissionPolicy,
    PendingTurn,
    PrefixAgeAdmissionPolicy,
    replay_stage4_trace,
)
from scripts.stage4.traces import (
    TurnSpec,
    generate_branch_split_trace,
    generate_homogeneous_trace,
    generate_mixed_depth_trace,
)


class Stage4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = tuple(range(1000, 9000))

    def test_homogeneous_mixed_and_split_traces_verified(self) -> None:
        h = generate_homogeneous_trace(
            vocab=self.vocab,
            prefix_tokens=4096,
            turns=4,
            num_sessions=8,
            num_prefix_groups=4,
            turn_increment_tokens=256,
            seed=42,
        )
        self.assertTrue(h.prefix_match_verified)
        self.assertGreater(h.theoretical_hit_rate, 0.70)
        self.assertEqual(len(h.sessions), 8)

        m = generate_mixed_depth_trace(
            vocab=self.vocab,
            num_deep_sessions=4,
            deep_prefix_tokens=16384,
            deep_turns=3,
            num_shallow_sessions=12,
            shallow_prefix_tokens=1024,
            shallow_turns=1,
            seed=42,
        )
        self.assertTrue(m.prefix_match_verified)
        deep = [s for s in m.sessions if s.session_class == "deep"]
        shallow = [s for s in m.sessions if s.session_class == "shallow"]
        self.assertEqual(len(deep), 4)
        self.assertEqual(len(shallow), 12)

        b_aligned = generate_branch_split_trace(vocab=self.vocab, root_prefix_tokens=8192, num_branches=4, aligned=True)
        b_split = generate_branch_split_trace(vocab=self.vocab, root_prefix_tokens=8192, num_branches=4, aligned=False)
        self.assertTrue(b_aligned.prefix_match_verified)
        self.assertTrue(b_split.prefix_match_verified)
        self.assertEqual(len(b_aligned.sessions), 5)
        self.assertEqual(len(b_split.sessions), 4)

    def test_server_config_flags_and_log_parsers(self) -> None:
        cfg_v1 = ServerConfig(mamba_scheduler_strategy="no_buffer", page_size=64)
        argv_v1 = cfg_v1.build_argv()
        # no_buffer automatically enforces page_size=1
        self.assertEqual(argv_v1[argv_v1.index("--page-size") + 1], "1")

        cfg_off = ServerConfig(disable_radix_cache=True, mamba_scheduler_strategy="extra_buffer", page_size=64)
        argv_off = cfg_off.build_argv()
        self.assertEqual(argv_off[argv_off.index("--mamba-scheduler-strategy") + 1], "no_buffer")
        self.assertEqual(argv_off[argv_off.index("--page-size") + 1], "1")

        cfg_hi = ServerConfig(enable_hierarchical_cache=True, hicache_io_backend="direct", hicache_ratio=2.5)
        argv_hi = cfg_hi.build_argv()
        self.assertIn("--enable-hierarchical-cache", argv_hi)
        self.assertEqual(argv_hi[argv_hi.index("--hicache-io-backend") + 1], "direct")

        sample_start = (
            "[2026-11-28] Mamba Cache is allocated. max_mamba_cache_size: 214, conv_state size: 0.24GB, ssm_state size: 10.08GB\n"
            "[2026-11-28] KV Cache is allocated. #tokens: 375296, K size: 5.73 GB, V size: 5.73 GB\n"
            "[2026-11-28] max_total_num_tokens=375296, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=42\n"
        )
        parsed = parse_startup_log(sample_start)
        self.assertEqual(parsed["max_mamba_cache_size"], 214)
        self.assertEqual(parsed["max_total_num_tokens"], 375296)
        self.assertEqual(parsed["max_running_requests"], 42)

        sample_win = (
            "[2026-11-28] Prefill batch, #new-seq: 1, #new-token: 256, #cached-token: 4096, full token usage: 0.12, mamba usage: 0.75\n"
            "[2026-11-28] Decode batch, #running-req: 2, #full token: 4352, full token usage: 0.14, mamba num: 18, mamba usage: 0.90\n"
        )
        win = parse_log_window(sample_win)
        self.assertAlmostEqual(win["log_hit_rate"], 4096 / (4096 + 256), places=4)
        self.assertAlmostEqual(win["mamba_usage_max"], 0.90, places=4)

    def test_hybrid_value_age_prioritizes_deep_and_bounds_starvation(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            pol = HybridValueAgeAdmissionPolicy(age_cap_s=5.0, recent_window=4, depth_weighting=True)
            t_shallow_old = TurnSpec(10, 10, 0, "shallow", tuple(range(1024)), 0, 16)
            t_deep_hot = TurnSpec(1, 1, 1, "deep", tuple(range(16384)), 16000, 16)
            t_shallow_hot = TurnSpec(2, 2, 1, "shallow", tuple(range(1024)), 900, 16)

            pol.on_request_complete(t_deep_hot, now=1.0, ok=True)
            pol.on_request_complete(t_shallow_hot, now=1.5, ok=True)

            ready = [
                PendingTurn(t_shallow_old, t_eligible=0.5, seq_no=1, future=loop.create_future()),
                PendingTurn(t_shallow_hot, t_eligible=1.6, seq_no=2, future=loop.create_future()),
                PendingTurn(t_deep_hot, t_eligible=1.7, seq_no=3, future=loop.create_future()),
            ]
            # At now=2.0: neither overdue; both hot, deep 16K must beat shallow 1K despite slightly older timestamp!
            idx = pol.select_index(ready, now=2.0)
            self.assertEqual(idx, 2)

            # At now=6.0: t_shallow_old waited 5.5s >= 5.0s -> starvation guard MUST preempt!
            idx2 = pol.select_index(ready, now=6.0)
            self.assertEqual(idx2, 0)
            self.assertEqual(pol.age_cap_admissions, 1)
        finally:
            loop.close()

    def test_replay_mock_all_policy_modes(self) -> None:
        trace = generate_mixed_depth_trace(
            vocab=self.vocab,
            num_deep_sessions=2,
            deep_prefix_tokens=4096,
            deep_turns=2,
            deep_tool_delay_s=0.01,
            num_shallow_sessions=4,
            shallow_prefix_tokens=512,
            shallow_turns=1,
            shallow_arrival_span_s=0.02,
        )

        def mock_req(*, base_url, input_ids, max_new_tokens, timeout_s):
            t0 = time.perf_counter()
            time.sleep(0.003)
            t1 = time.perf_counter()
            return {
                "t_first_token": t1,
                "t_done": t1 + 0.001,
                "text": "ok",
                "prompt_tokens": len(input_ids),
                "cached_tokens": len(input_ids) // 2,
                "completion_tokens": max_new_tokens,
            }

        for mode in ("direct", "fcfs", "prefix_age", "hybrid_value_age"):
            metrics, recs = replay_stage4_trace(
                trace,
                base_url="http://127.0.0.1:1",
                policy_mode=mode,
                admission_limit=2,
                age_cap_s=2.0,
                request_fn=mock_req,
            )
            self.assertEqual(metrics["completed_requests"], 8)
            self.assertEqual(metrics["error_count"], 0)
            self.assertIn("deep_ttft_p50_s", metrics)
            self.assertIn("shallow_ttft_p50_s", metrics)
            self.assertAlmostEqual(metrics["hit_rate"], 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
