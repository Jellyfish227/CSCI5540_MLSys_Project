"""Stage 4C Evaluation & Ablation Runner: Hybrid Value-Aware Admission + HiCache Coordination.

Evaluates controlled baselines on the concrete bottlenecks diagnosed in Stage 4B:
1. `mixed_depth_1k_16k`: 8 deep 16K agents (4t) + 48 shallow 1K noise sessions on tight Mamba pool (36 slots).
2. `slot_thrash_g12`: 32 sessions, 12 prefix groups (8K, 4t) on tight Mamba pool (36 slots).
3. `hicache_unique_g24`: 24 unique 16K agents (4t, d=2.0s) revisiting Track A's zero-sharing boundary.
4. `boundary_short_unique`: 24 unique short 2K sessions (2t, d=1.5s) — honest boundary case.

Plus fairness & mechanism ablations on `mixed_depth_1k_16k`:
- `age_cap_s` Pareto sweep: {2.0, 5.0, 8.0, 15.0, None}
- `depth_weighting` ablation: False (Track A depth-blind `prefix_age`) vs True (`hybrid_value_age`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage4.common import (
    DEFAULT_MODEL_PATH,
    snapshot_revision,
    ModernSGLangServer,
    ServerConfig,
    get_sglang_version,
    parse_log_window,
    probe_gpu_info,
)
from scripts.stage4.replay import replay_stage4_trace
from scripts.stage4.traces import (
    HybridAgentTrace,
    generate_homogeneous_trace,
    generate_mixed_depth_trace,
    load_safe_vocab_ids,
)

OUT_JSONL = ROOT / "results" / "raw" / "stage4c_evaluation.jsonl"
LOG_DIR = ROOT / "results" / "logs" / "stage4"
REQ_DIR = ROOT / "results" / "raw" / "stage4c_requests"


@dataclass(frozen=True)
class Stage4CJob:
    run_id: str
    sweep: str  # "comparison" | "ablation"
    scenario: str
    condition: str
    repeat: int
    seed: int
    server_cfg: ServerConfig
    policy_mode: str
    admission_limit: int
    age_cap_s: float | None
    recent_window: int
    depth_weighting: bool
    trace_kind: str
    trace_kwargs: dict[str, Any]


def build_stage4c_jobs(
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    port: int = 31000,
    repeats: int = 3,
    sweeps: set[str] | None = None,
) -> list[Stage4CJob]:
    jobs: list[Stage4CJob] = []

    def want(sw: str) -> bool:
        return sweeps is None or sw in sweeps

    # Shared server configs (minimizes server boots via config grouping!)
    cfg_off_36 = ServerConfig(
        model_path=model_path,
        port=port,
        page_size=64,
        context_length=32768,
        mem_fraction_static=0.50,
        max_total_tokens=262144,
        max_mamba_cache_size=36,
        mamba_scheduler_strategy="no_buffer",
        schedule_policy="lpm",
        disable_radix_cache=True,
        enable_hierarchical_cache=False,
    )
    cfg_l1_36 = ServerConfig(
        model_path=model_path,
        port=port,
        page_size=64,
        context_length=32768,
        mem_fraction_static=0.50,
        max_total_tokens=262144,
        max_mamba_cache_size=36,
        mamba_scheduler_strategy="extra_buffer",
        schedule_policy="lpm",
        disable_radix_cache=False,
        enable_hierarchical_cache=False,
    )
    cfg_hi_36 = ServerConfig(
        model_path=model_path,
        port=port,
        page_size=64,
        context_length=32768,
        mem_fraction_static=0.50,
        max_total_tokens=262144,
        max_mamba_cache_size=36,
        mamba_scheduler_strategy="extra_buffer",
        schedule_policy="lpm",
        disable_radix_cache=False,
        enable_hierarchical_cache=True,
        hicache_io_backend="direct",
        hicache_write_policy="write_through",
        hicache_ratio=3.0,  # ~24 GB Host KV + ~108 Host Mamba slots
    )

    scenarios: dict[str, tuple[str, dict[str, Any], int, int]] = {
        # (trace_kind, trace_kwargs, admission_limit, recent_window)
        "mixed_depth_1k_16k": (
            "mixed_depth",
            dict(
                num_deep_sessions=8,
                deep_prefix_tokens=16384,
                deep_turns=4,
                deep_groups=8,
                deep_tool_delay_s=0.8,
                num_shallow_sessions=48,
                shallow_prefix_tokens=1024,
                shallow_turns=1,
                shallow_arrival_span_s=5.0,
                turn_increment_tokens=256,
                output_tokens=32,
                context_len=32768,
            ),
            6,
            8,
        ),
        "slot_thrash_g12": (
            "homogeneous",
            dict(
                prefix_tokens=8192,
                turns=4,
                num_sessions=32,
                num_prefix_groups=12,
                turn_increment_tokens=256,
                output_tokens=32,
                tool_delay_s=0.5,
                context_len=32768,
            ),
            6,
            8,
        ),
        "hicache_unique_g24": (
            "homogeneous",
            dict(
                prefix_tokens=16384,
                turns=4,
                num_sessions=24,
                num_prefix_groups=24,
                turn_increment_tokens=256,
                output_tokens=32,
                tool_delay_s=2.0,
                context_len=32768,
            ),
            6,
            8,
        ),
        "boundary_short_unique": (
            "homogeneous",
            dict(
                prefix_tokens=2048,
                turns=2,
                num_sessions=24,
                num_prefix_groups=24,
                turn_increment_tokens=128,
                output_tokens=32,
                tool_delay_s=1.5,
                context_len=32768,
            ),
            6,
            8,
        ),
    }

    # Group by server config so we need ONLY 3 server boots for ALL of Stage 4C!
    # Boot 1: cfg_off_36 (reuse_off across all 4 scenarios)
    if want("comparison"):
        for sc, (tkind, tkw, alim, rwin) in scenarios.items():
            for rep in range(1, repeats + 1):
                jobs.append(
                    Stage4CJob(
                        run_id=f"s4c-{sc}-reuse_off-rep{rep}",
                        sweep="comparison",
                        scenario=sc,
                        condition="reuse_off",
                        repeat=rep,
                        seed=600 + rep,
                        server_cfg=cfg_off_36,
                        policy_mode="fcfs",
                        admission_limit=alim,
                        age_cap_s=None,
                        recent_window=rwin,
                        depth_weighting=False,
                        trace_kind=tkind,
                        trace_kwargs=tkw,
                    )
                )

    # Boot 2: cfg_l1_36 (stock_l1_direct, fcfs_proxy, prefix_age_l1, hybrid_value_age_l1 + ablation!)
    if want("comparison"):
        for sc, (tkind, tkw, alim, rwin) in scenarios.items():
            l1_conds = [
                ("stock_l1_direct", "direct", None, False),
                ("fcfs_proxy_l1", "fcfs", None, False),
                ("prefix_age_l1", "prefix_age", 8.0, False),
                ("hybrid_value_age_l1", "hybrid_value_age", 8.0, True),
            ]
            for cond, pmode, cap, dw in l1_conds:
                for rep in range(1, repeats + 1):
                    jobs.append(
                        Stage4CJob(
                            run_id=f"s4c-{sc}-{cond}-rep{rep}",
                            sweep="comparison",
                            scenario=sc,
                            condition=cond,
                            repeat=rep,
                            seed=600 + rep,
                            server_cfg=cfg_l1_36,
                            policy_mode=pmode,
                            admission_limit=alim,
                            age_cap_s=cap,
                            recent_window=rwin,
                            depth_weighting=dw,
                            trace_kind=tkind,
                            trace_kwargs=tkw,
                        )
                    )

    if want("ablation"):
        tkind, tkw, alim, rwin = scenarios["mixed_depth_1k_16k"]
        for cap in (2.0, 5.0, 8.0, 15.0, None):
            ctag = "capinf" if cap is None else f"cap{str(cap).replace('.', 'p')}"
            for rep in range(1, repeats + 1):
                jobs.append(
                    Stage4CJob(
                        run_id=f"s4c-abl-mixed_depth-{ctag}-dw1-rep{rep}",
                        sweep="ablation",
                        scenario="mixed_depth_1k_16k",
                        condition=f"hybrid_value_age_{ctag}",
                        repeat=rep,
                        seed=700 + rep,
                        server_cfg=cfg_l1_36,
                        policy_mode="hybrid_value_age",
                        admission_limit=alim,
                        age_cap_s=cap,
                        recent_window=rwin,
                        depth_weighting=True,
                        trace_kind=tkind,
                        trace_kwargs=tkw,
                    )
                )
        # Depth-weighting off ablation at cap=8.0s (same seed 700+rep)
        for rep in range(1, repeats + 1):
            jobs.append(
                Stage4CJob(
                    run_id=f"s4c-abl-mixed_depth-cap8p0-dw0-rep{rep}",
                    sweep="ablation",
                    scenario="mixed_depth_1k_16k",
                    condition="hybrid_value_age_cap8p0_dw0",
                    repeat=rep,
                    seed=700 + rep,
                    server_cfg=cfg_l1_36,
                    policy_mode="hybrid_value_age",
                    admission_limit=alim,
                    age_cap_s=8.0,
                    recent_window=rwin,
                    depth_weighting=False,
                    trace_kind=tkind,
                    trace_kwargs=tkw,
                )
            )

    # Boot 3: cfg_hi_36 (stock_hicache_direct + hybrid_value_age_hicache across all 4 scenarios)
    if want("comparison"):
        for sc, (tkind, tkw, alim, rwin) in scenarios.items():
            for cond, pmode, cap, dw in (
                ("stock_hicache_direct", "direct", None, False),
                ("hybrid_value_age_hicache", "hybrid_value_age", 8.0, True),
            ):
                for rep in range(1, repeats + 1):
                    jobs.append(
                        Stage4CJob(
                            run_id=f"s4c-{sc}-{cond}-rep{rep}",
                            sweep="comparison",
                            scenario=sc,
                            condition=cond,
                            repeat=rep,
                            seed=600 + rep,
                            server_cfg=cfg_hi_36,
                            policy_mode=pmode,
                            admission_limit=alim,
                            age_cap_s=cap,
                            recent_window=rwin,
                            depth_weighting=dw,
                            trace_kind=tkind,
                            trace_kwargs=tkw,
                        )
                    )

    return jobs


def _build_trace(job: Stage4CJob, vocab: tuple[int, ...]) -> HybridAgentTrace:
    kw = dict(job.trace_kwargs)
    kw["seed"] = job.seed
    if job.trace_kind == "homogeneous":
        return generate_homogeneous_trace(vocab=vocab, **kw)
    if job.trace_kind == "mixed_depth":
        return generate_mixed_depth_trace(vocab=vocab, **kw)
    raise ValueError(f"Unknown trace_kind: {job.trace_kind}")


def _load_existing(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {json.loads(l)["run_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sweeps", nargs="*", default=None)
    ap.add_argument("--scenarios", nargs="+", help="Restrict comparison to these scenario names.")
    ap.add_argument("--conditions", nargs="+", help="Restrict comparison to these policies.")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sw = set(args.sweeps) if args.sweeps else None
    jobs = build_stage4c_jobs(model_path=args.model_path, port=args.port, repeats=args.repeats, sweeps=sw)
    for key, values in (("scenario", args.scenarios), ("condition", args.conditions)):
        if values:
            unknown = set(values) - {getattr(job, key) for job in jobs}
            if unknown:
                ap.error(f"Unknown {key} for selected runs: {sorted(unknown)}")
            jobs = [job for job in jobs if getattr(job, key) in values]
    existing = _load_existing(OUT_JSONL) if args.skip_existing else set()
    pending = [j for j in jobs if j.run_id not in existing]
    unique_boots = len({j.server_cfg.config_key() for j in pending})
    print(f"Stage 4C: total={len(jobs)}, skipping={len(jobs)-len(pending)}, pending={len(pending)}, boots={unique_boots}")
    if args.dry_run:
        for j in pending[:20]:
            print(f"  {j.run_id} | {j.scenario} | {j.condition} | mode={j.policy_mode} cap={j.age_cap_s} dw={j.depth_weighting}")
        return 0

    vocab = load_safe_vocab_ids(args.model_path)
    gpu = probe_gpu_info()
    sg_ver = get_sglang_version()

    active_srv: ModernSGLangServer | None = None
    active_key: tuple | None = None
    boot_idx = 0

    try:
        for i, job in enumerate(pending, 1):
            ckey = job.server_cfg.config_key()
            if active_srv is None or ckey != active_key:
                if active_srv is not None:
                    active_srv.stop()
                    active_srv = None
                boot_idx += 1
                tag = "off" if job.server_cfg.disable_radix_cache else ("hicache" if job.server_cfg.enable_hierarchical_cache else "l1")
                log_p = LOG_DIR / f"s4c_boot{boot_idx:02d}_{tag}.log"
                print(f"\n[Boot #{boot_idx}] {tag} -> {log_p.name}", flush=True)
                active_srv = ModernSGLangServer(job.server_cfg, log_p)
                startup = active_srv.start()
                active_key = ckey
                print(f"  Ready: mamba_slots={startup['max_mamba_cache_size']}, kv_tokens={startup['max_total_num_tokens']}, max_running={startup['max_running_requests']}", flush=True)
            else:
                active_srv.flush_cache()

            trace = _build_trace(job, vocab)
            log_off = active_srv.log_offset()
            t0 = time.perf_counter()
            metrics, _ = replay_stage4_trace(
                trace,
                base_url=active_srv.base_url,
                policy_mode=job.policy_mode,
                admission_limit=job.admission_limit,
                age_cap_s=job.age_cap_s,
                recent_window=job.recent_window,
                depth_weighting=job.depth_weighting,
                request_timeout_s=180.0,
                save_records_path=REQ_DIR / f"{job.run_id}.jsonl",
            )
            elapsed = time.perf_counter() - t0
            log_stats = parse_log_window(active_srv.read_log_since(log_off))
            prom = active_srv.get_metrics()

            row = {
                "run_id": job.run_id,
                "stage": "4C",
                "sweep": job.sweep,
                "scenario": job.scenario,
                "condition": job.condition,
                "repeat": job.repeat,
                "seed": job.seed,
                "sglang_version": sg_ver,
                "model_path": args.model_path,
                "model_revision": snapshot_revision(args.model_path),
                "tokenizer_revision": snapshot_revision(args.model_path),
                "faithful": False,
                "adaptation_reasons": ["Hybrid-model extension with Qwen3.5-9B"],
                "precision": "bfloat16",
                **gpu,
                "server_command": " ".join(job.server_cfg.build_argv()),
                "enable_hierarchical_cache": job.server_cfg.enable_hierarchical_cache,
                "disable_radix_cache": job.server_cfg.disable_radix_cache,
                "policy_mode": job.policy_mode,
                "admission_limit": job.admission_limit,
                "age_cap_s": job.age_cap_s,
                "recent_window": job.recent_window,
                "depth_weighting": job.depth_weighting,
                "prefix_match_verified": trace.prefix_match_verified,
                "theoretical_hit_rate": trace.theoretical_hit_rate,
                **active_srv.startup_info,
                **metrics,
                **log_stats,
                "prom_snapshot": prom,
                "trial_wall_s": round(elapsed, 2),
            }
            _append(OUT_JSONL, row)
            t50_ms = (metrics["ttft_p50_s"] or 0) * 1000
            t95_ms = (metrics["ttft_p95_s"] or 0) * 1000
            hit_pct = (metrics["hit_rate"] or 0) * 100
            qmax = metrics.get("queue_wait_max_s") or 0
            extra = ""
            if "deep_ttft_p50_s" in metrics and metrics["deep_ttft_p50_s"] is not None:
                extra = f" | deep_p50={metrics['deep_ttft_p50_s']*1000:.0f}ms deep_hit={(metrics['deep_hit_rate'] or 0)*100:.1f}%"
            print(
                f"  [{i:3d}/{len(pending)}] {job.run_id:48s} "
                f"hit={hit_pct:5.1f}% p50={t50_ms:6.1f}ms p95={t95_ms:6.1f}ms qmax={qmax:5.2f}s "
                f"rps={metrics['requests_per_s'] or 0:5.2f} err={metrics['error_count']}{extra}",
                flush=True,
            )
    finally:
        if active_srv is not None:
            active_srv.stop()

    print(f"\nStage 4C complete! Rows in {OUT_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
