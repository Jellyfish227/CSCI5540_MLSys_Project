"""Generate SVG figures from Stage 4B and 4C replay results.

The plots use per-run measurements from results/raw/. Latencies include
client admission time. Pool usage comes from the batch logs.
"""

from __future__ import annotations

import json
import statistics
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
PLOTS = ROOT / "results" / "plots"


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _msd(vals: list[float | None], scale: float = 1.0) -> tuple[float, float]:
    clean = [float(v) * scale for v in vals if v is not None]
    if not clean:
        return 0.0, 0.0
    m = statistics.mean(clean)
    s = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return m, s


def _svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff">\n'
        f"{body}\n</svg>\n"
    )


def plot_stage4b_dual_pool(rows: list[dict], out_path: Path) -> None:
    """Plot memory allocation and distinct-prefix sweeps side by side."""
    ratio_rows = [r for r in rows if r["sweep"] == "s4b_mamba_ratio"]
    slot_rows = [r for r in rows if r["sweep"] == "s4b_slot_thrashing"]
    if not ratio_rows or not slot_rows:
        return

    W, H = 980, 390
    b = []
    b.append('<rect x="0" y="0" width="980" height="390" fill="#ffffff"/>')
    b.append(
        '<text x="24" y="28" font-size="16" font-weight="700" fill="#0f172a">'
        'Stage 4B · Device cache usage and prefix reuse on Qwen3.5-9B</text>'
    )
    b.append(
        '<text x="24" y="46" font-size="11.5" fill="#475569">'
        'Usage is the mean per-run peak in batch logs. SGLang excludes both available and evictable entries from the used fraction.</text>'
    )

    # --- Left Panel: s4b_mamba_ratio ---
    px, py, pw, ph = 58, 86, 390, 230
    b.append(f'<text x="{px}" y="{py-14}" font-size="12.5" font-weight="700" fill="#1e293b">A. Recurrent-to-KV memory ratio (static fraction 0.28)</text>')
    ratios = ["ratio_0.08", "ratio_0.20", "ratio_0.40", "ratio_0.70", "ratio_0.90"]
    for yv in (0, 25, 50, 75, 100):
        yy = py + ph - ph * (yv / 100.0)
        b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}%</text>')

    grp_w = pw / len(ratios)
    pts_kv, pts_mb = [], []
    for i, rkey in enumerate(ratios):
        sub = [r for r in ratio_rows if r["experiment_name"] == rkey]
        if not sub:
            continue
        hit_m, _ = _msd([r["hit_rate"] for r in sub], 100.0)
        kv_m, _ = _msd([r["full_token_usage_max"] for r in sub], 100.0)
        mb_m, _ = _msd([r["mamba_usage_max"] for r in sub], 100.0)
        cx = px + (i + 0.5) * grp_w
        bar_w = 34
        bh = ph * (hit_m / 100.0)
        col = "#2563eb"
        b.append(f'<rect x="{cx - bar_w/2:.1f}" y="{py + ph - bh:.1f}" width="{bar_w}" height="{max(2.0, bh):.1f}" rx="3" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{cx:.1f}" y="{py + ph - bh - 6:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{col}">{hit_m:.1f}%</text>')
        pts_kv.append((cx, py + ph - ph * (kv_m / 100.0), kv_m))
        pts_mb.append((cx, py + ph - ph * (mb_m / 100.0), mb_m))
        l1 = rkey.removeprefix("ratio_")
        slots = sorted({r["max_mamba_cache_size"] for r in sub if r.get("max_mamba_cache_size") is not None})
        l2 = "slots unavailable"
        if slots:
            l2 = f"{slots[0]} slots" if len(slots) == 1 else f"{slots[0]}–{slots[-1]} slots"
        b.append(f'<text x="{cx:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{l1}</text>')
        b.append(f'<text x="{cx:.1f}" y="{py+ph+28}" text-anchor="middle" font-size="9.5" fill="#64748b">{l2}</text>')

    b.append(f'<polyline fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5 3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts_kv)}"/>')
    b.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts_mb)}"/>')
    for x, y, v in pts_kv:
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#d97706"/>')
    for x, y, v in pts_mb:
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#dc2626"/>')

    # Legend left
    b.append(f'<rect x="{px}" y="354" width="12" height="10" fill="#2563eb"/><text x="{px+16}" y="363" font-size="10" fill="#334155">Achieved Hit %</text>')
    b.append(f'<line x1="{px+110}" y1="359" x2="{px+128}" y2="359" stroke="#dc2626" stroke-width="2.2"/><text x="{px+133}" y="363" font-size="10" fill="#334155">Peak Mamba Usage</text>')
    b.append(f'<line x1="{px+245}" y1="359" x2="{px+263}" y2="359" stroke="#d97706" stroke-width="2.2" stroke-dasharray="4 2"/><text x="{px+268}" y="363" font-size="10" fill="#334155">Peak KV Usage</text>')

    # --- Right Panel: s4b_slot_thrashing ---
    rx, ry, rw, rh = 540, 86, 410, 230
    b.append(f'<text x="{rx}" y="{ry-14}" font-size="12.5" font-weight="700" fill="#1e293b">B. Prefix groups at fixed device limits (36 slots, 262K KV)</text>')
    for yv in (0, 25, 50, 75, 100):
        yy = ry + rh - rh * (yv / 100.0)
        b.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}%</text>')

    groups = [("g04_m36_kv262k", "g=4"), ("g12_m36_kv262k", "g=12"), ("g24_m36_kv262k", "g=24"), ("g32_m36_kv262k", "g=32")]
    gw = rw / len(groups)
    for i, (ekey, glbl) in enumerate(groups):
        on = [r for r in slot_rows if r["experiment_name"] == ekey and r["condition"] == "l1_mamba_radix"]
        off = [r for r in slot_rows if r["experiment_name"] == ekey and r["condition"] == "reuse_off"]
        if not on or not off:
            continue
        hit_m, _ = _msd([r["hit_rate"] for r in on], 100.0)
        theo = on[0]["theoretical_hit_rate"] * 100.0
        on_p50, _ = _msd([r["ttft_p50_s"] for r in on], 1000.0)
        off_p50, _ = _msd([r["ttft_p50_s"] for r in off], 1000.0)
        spd = off_p50 / max(1.0, on_p50)
        kv_m, _ = _msd([r["full_token_usage_max"] for r in on], 100.0)

        cx = rx + (i + 0.5) * gw
        # Theo bar (ghost)
        th = rh * (theo / 100.0)
        b.append(f'<rect x="{cx-26:.1f}" y="{ry+rh-th:.1f}" width="24" height="{th:.1f}" rx="3" fill="#cbd5e1"/>')
        b.append(f'<text x="{cx-14:.1f}" y="{ry+rh-th-5:.1f}" text-anchor="middle" font-size="9.5" fill="#64748b">{theo:.0f}%</text>')
        # Achieved hit bar
        ah = rh * (hit_m / 100.0)
        acol = "#15803d" if hit_m > 50 else ("#d97706" if hit_m > 15 else "#dc2626")
        b.append(f'<rect x="{cx+2:.1f}" y="{ry+rh-ah:.1f}" width="24" height="{max(2.0, ah):.1f}" rx="3" fill="{acol}"/>')
        b.append(f'<text x="{cx+14:.1f}" y="{ry+rh-ah-5:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{acol}">{hit_m:.1f}%</text>')
        b.append(f'<text x="{cx:.1f}" y="{ry+rh+15}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e293b">{glbl}</text>')
        b.append(f'<text x="{cx:.1f}" y="{ry+rh+28}" text-anchor="middle" font-size="9.5" fill="#475569">{spd:.2f}× | KV {kv_m:.0f}%</text>')

    b.append(f'<rect x="{rx}" y="354" width="12" height="10" fill="#cbd5e1"/><text x="{rx+16}" y="363" font-size="10" fill="#334155">Ideal trace overlap</text>')
    b.append(f'<rect x="{rx+145}" y="354" width="12" height="10" fill="#15803d"/><text x="{rx+161}" y="363" font-size="10" fill="#334155">Hits · p50 ratio (off/on) and peak KV usage below</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(b)), encoding="utf-8")
    print(f"wrote {out_path}")


def plot_stage4b_mixed_depth(rows: list[dict], out_path: Path) -> None:
    sub_all = [r for r in rows if r["sweep"] == "s4b_mixed_depth"]
    if not sub_all:
        return
    W, H = 820, 340
    b = ['<rect x="0" y="0" width="820" height="340" fill="#ffffff"/>']
    b.append(
        '<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
        'Stage 4B · Long-session latency and reuse as short requests arrive</text>'
    )
    b.append(
        '<text x="24" y="46" font-size="11.5" fill="#475569">'
        'Eight four-turn sessions with 16K prefixes compete with K one-turn sessions with 1K prefixes. Device limits are 36 slots and 262K KV positions.</text>'
    )
    exps = [
        ("deep8_16k_shallow00_1k", "K=0"),
        ("deep8_16k_shallow16_1k", "K=16"),
        ("deep8_16k_shallow48_1k", "K=48"),
        ("deep8_16k_shallow96_1k", "K=96"),
    ]
    max_ms = max((1000 * (r.get("deep_ttft_p50_s") or 0) for r in sub_all), default=0)
    ttft_limit = max(1000, (int(max_ms * 1.1 / 1000) + 1) * 1000)
    for panel, title, maxv, unit in (
        (0, "16K sessions · mean per-run median TTFT (ms)", ttft_limit, "ms"),
        (1, "16K sessions · mean hit rate (%)", 100.0, "%"),
    ):
        px = 68 + panel * 395
        py, pw, ph = 86, 330, 195
        b.append(f'<text x="{px}" y="{py-12}" font-size="12" font-weight="700" fill="#1e293b">{title}</text>')
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = py + ph - ph * frac
            b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            b.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">{maxv*frac:.0f}{unit}</text>')
        gw = pw / len(exps)
        for i, (ekey, lbl) in enumerate(exps):
            sub = [r for r in sub_all if r["experiment_name"] == ekey]
            if not sub:
                continue
            if panel == 0:
                val, sd = _msd([r.get("deep_ttft_p50_s") for r in sub], 1000.0)
                col = "#15803d" if i == 0 else "#dc2626"
                txt = f"{val:.0f}ms"
            else:
                val, sd = _msd([r.get("deep_hit_rate") for r in sub], 100.0)
                col = "#15803d" if i == 0 else "#d97706"
                txt = f"{val:.1f}%"
            cx = px + (i + 0.5) * gw
            bh = ph * min(1.0, val / maxv)
            b.append(f'<rect x="{cx-22:.1f}" y="{py+ph-bh:.1f}" width="44" height="{max(2.0, bh):.1f}" rx="4" fill="{col}"/>')
            b.append(f'<text x="{cx:.1f}" y="{py+ph-bh-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{col}">{txt}</text>')
            b.append(f'<text x="{cx:.1f}" y="{py+ph+16}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">{lbl}</text>')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(b)), encoding="utf-8")
    print(f"wrote {out_path}")


def plot_stage4b_hicache_phase(rows: list[dict], out_path: Path) -> None:
    phase = [r for r in rows if r["sweep"] == "s4b_hicache_phase"]
    tools = [r for r in rows if r["sweep"] == "s4b_tool_delay_tiers"]
    if not phase or not tools:
        return
    W, H = 980, 395
    b = ['<rect x="0" y="0" width="980" height="395" fill="#ffffff"/>']
    b.append(
        '<text x="24" y="28" font-size="16" font-weight="700" fill="#0f172a">'
        'Stage 4B · Device-only caching and HiCache under memory pressure</text>'
    )
    b.append(
        '<text x="24" y="46" font-size="11.5" fill="#475569">'
        'Private prefixes, 40 device slots, 327,680 device KV positions and a 2.5 host-to-device cache ratio when HiCache is enabled.</text>'
    )

    # Left: 2D Phase Table Heatmap
    px, py = 30, 84
    b.append(f'<text x="{px}" y="{py-12}" font-size="12.5" font-weight="700" fill="#1e293b">A. L1 / HiCache p50 TTFT ratio and HiCache hit rate</text>')
    grid_rows = [
        ("L4k", "4K", ["L4k_c04_g24", "L4k_c12_g24"]),
        ("L16k", "16K", ["L16k_c04_g24", "L16k_c12_g24"]),
        ("L32k", "32K", ["L32k_c04_g24", "L32k_c12_g24"]),
        ("L64k", "64K*", ["L64k_c04_g16", None]),
    ]
    cw, ch = 195, 56
    b.append(f'<text x="{px+62+cw/2:.1f}" y="{py+14}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">c = 4</text>')
    b.append(f'<text x="{px+62+cw*1.5+10:.1f}" y="{py+14}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">c = 12</text>')
    for ri, (_, rlbl, cols) in enumerate(grid_rows):
        yy = py + 24 + ri * (ch + 8)
        b.append(f'<text x="{px+52}" y="{yy+ch/2+4:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="#0f172a">{rlbl}</text>')
        for ci, ekey in enumerate(cols):
            xx = px + 62 + ci * (cw + 10)
            if ekey is None:
                b.append(f'<rect x="{xx}" y="{yy}" width="{cw}" height="{ch}" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>')
                b.append(f'<text x="{xx+cw/2:.1f}" y="{yy+ch/2+4:.1f}" text-anchor="middle" font-size="10.5" fill="#94a3b8">Not in the experiment grid</text>')
                continue
            hi_r = next((r for r in phase if r["experiment_name"] == ekey and r["condition"] == "l1_l2_hicache"), None)
            l1_r = next((r for r in phase if r["experiment_name"] == ekey and r["condition"] == "l1_only"), None)
            if not hi_r or not l1_r or hi_r["hit_rate"] is None:
                continue
            if not hi_r["ttft_p50_s"] or l1_r["ttft_p50_s"] is None:
                continue
            hit = hi_r["hit_rate"] * 100.0
            spd = l1_r["ttft_p50_s"] / hi_r["ttft_p50_s"]
            if hit >= 60:
                bg, fg = "#dcfce7", "#15803d"
            elif hit >= 30:
                bg, fg = "#fef3c7", "#b45309"
            else:
                bg, fg = "#fee2e2", "#b91c1c"
            b.append(f'<rect x="{xx}" y="{yy}" width="{cw}" height="{ch}" rx="6" fill="{bg}" stroke="{fg}" stroke-width="1.5"/>')
            b.append(f'<text x="{xx+cw/2:.1f}" y="{yy+23}" text-anchor="middle" font-size="11.5" font-weight="800" fill="{fg}">{spd:.2f}× p50 · {hit:.1f}% Hit</text>')
            b.append(f'<text x="{xx+cw/2:.1f}" y="{yy+40}" text-anchor="middle" font-size="9.5" fill="#334155">HiCache {hi_r["ttft_p50_s"]:.1f}s vs L1 {l1_r["ttft_p50_s"]:.1f}s</text>')
    b.append(f'<text x="{px}" y="{py+296}" font-size="9.5" fill="#64748b">*64K uses 16 sessions and 2 turns. Other cells use 24 sessions and 3 turns.</text>')

    # The delay sweep uses a fixed eight-request FIFO limit.
    rx, ry, rw, rh = 545, 96, 405, 225
    b.append(f'<text x="{rx}" y="{ry-24}" font-size="12.5" font-weight="700" fill="#1e293b">B. Tool delay in 24 private 16K sessions (FIFO, c = 8)</text>')
    b.append(f'<text x="{rx}" y="{ry-8}" font-size="10" fill="#64748b">Mean per-run median TTFT (s). Ratios compare device-only caching to HiCache.</text>')
    peak = max(r["ttft_p50_s"] or 0 for r in tools)
    step = max(1, int(peak * 1.1 / 4) + 1)
    max_s = 4 * step
    for yv in range(0, max_s + 1, step):
        yy = ry + rh - rh * (yv / max_s)
        b.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">{yv}s</text>')

    delays = [("g24_16k_d0p5", "d = 0.5s"), ("g24_16k_d2p0", "d = 2.0s"), ("g24_16k_d6p0", "d = 6.0s")]
    gw = rw / len(delays)
    for i, (ekey, dlbl) in enumerate(delays):
        cx = rx + (i + 0.5) * gw
        for ci, (cond, col) in enumerate((("reuse_off", "#94a3b8"), ("l1_only", "#d97706"), ("l1_l2_hicache", "#15803d"))):
            sub = [r for r in tools if r["experiment_name"] == ekey and r["condition"] == cond]
            if not sub:
                continue
            v, _ = _msd([r["ttft_p50_s"] for r in sub])
            bh = rh * min(1.0, v / max_s)
            bx = cx - 42 + ci * 28
            b.append(f'<rect x="{bx:.1f}" y="{ry+rh-bh:.1f}" width="24" height="{max(3.0, bh):.1f}" rx="3" fill="{col}"/>')
            if cond == "l1_l2_hicache":
                l1_vals = [r["ttft_p50_s"] for r in tools if r["experiment_name"] == ekey and r["condition"] == "l1_only" and r["ttft_p50_s"] is not None]
                b.append(f'<text x="{bx+12:.1f}" y="{ry+rh-bh-6:.1f}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#15803d">{v:.2f}s</text>')
                if not l1_vals or v <= 0:
                    continue
                spd = statistics.mean(l1_vals) / v
                b.append(f'<text x="{bx+12:.1f}" y="{ry+rh-bh-18:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#15803d">({spd:.1f}×)</text>')
            elif cond == "l1_only":
                b.append(f'<text x="{bx+12:.1f}" y="{ry+rh-bh-5:.1f}" text-anchor="middle" font-size="9" fill="#b45309">{v:.1f}s</text>')
        b.append(f'<text x="{cx:.1f}" y="{ry+rh+16}" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">{dlbl}</text>')

    b.append(f'<rect x="{rx}" y="356" width="12" height="10" fill="#94a3b8"/><text x="{rx+16}" y="365" font-size="10" fill="#334155">Reuse Off</text>')
    b.append(f'<rect x="{rx+90}" y="356" width="12" height="10" fill="#d97706"/><text x="{rx+106}" y="365" font-size="10" fill="#334155">Device only</text>')
    b.append(f'<rect x="{rx+245}" y="356" width="12" height="10" fill="#15803d"/><text x="{rx+261}" y="365" font-size="10" fill="#334155">Device + HiCache</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(b)), encoding="utf-8")
    print(f"wrote {out_path}")


def plot_stage4c(rows: list[dict], out_comp: Path, out_pareto: Path) -> None:
    comp = [r for r in rows if r["sweep"] == "comparison"]
    abl = [r for r in rows if r["sweep"] == "ablation"]
    if not comp:
        return

    # 1. Comparison SVG (4 scenarios x key conditions)
    scenarios = [
        ("mixed_depth_1k_16k", "Mixed depth (8×16K + 48×1K) · 16K sessions only"),
        ("slot_thrash_g12", "Shared prefixes (g=12, 8K)"),
        ("hicache_unique_g24", "Unique g=24 + Tool Delay (16K)"),
        ("boundary_short_unique", "Private prefixes (g=24, 2K)"),
    ]
    conds = [
        ("reuse_off", "Off", "#94a3b8"),
        ("stock_l1_direct", "Stock L1", "#3b82f6"),
        ("fcfs_proxy_l1", "FCFS L1", "#d97706"),
        ("prefix_age_l1", "PrefixAge L1", "#8b5cf6"),
        ("hybrid_value_age_l1", "HybridVal L1", "#15803d"),
        ("stock_hicache_direct", "Stock HiCache", "#0284c7"),
        ("hybrid_value_age_hicache", "HybridVal+Hi", "#047857"),
    ]
    W, H = 980, 560
    b = ['<rect x="0" y="0" width="980" height="560" fill="#ffffff"/>']
    b.append(
        '<text x="24" y="28" font-size="16" font-weight="700" fill="#0f172a">'
        'Stage 4C · Qwen3.5-9B admission and cache configurations</text>'
    )
    b.append(
        '<text x="24" y="46" font-size="11.5" fill="#475569">'
        'Bars show mean per-run median TTFT from eligibility (ms), including queue time. Parentheses give mean hit rates.</text>'
    )

    for si, (sc, title) in enumerate(scenarios):
        col_i = si % 2
        row_i = si // 2
        ox = 26 + col_i * 476
        oy = 78 + row_i * 238
        b.append(f'<rect x="{ox}" y="{oy}" width="456" height="220" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
        b.append(f'<text x="{ox+12}" y="{oy+22}" font-size="12" font-weight="700" fill="#0f172a">{escape(title)}</text>')
        vals = []
        for cid, clbl, col in conds:
            sub = [r for r in comp if r["scenario"] == sc and r["condition"] == cid]
            if not sub:
                continue
            metric_key = "deep_ttft_p50_s" if sc == "mixed_depth_1k_16k" else "ttft_p50_s"
            hit_key = "deep_hit_rate" if sc == "mixed_depth_1k_16k" else "hit_rate"
            v_ms, _ = _msd([r.get(metric_key) for r in sub], 1000.0)
            h_pct, _ = _msd([r.get(hit_key) for r in sub], 100.0)
            vals.append((cid, clbl, col, v_ms, h_pct))
        max_ms = max((v[3] for v in vals), default=1.0) * 1.05
        lbl_w, bar_max = 92, 225
        for idx, (cid, clbl, col, v_ms, h_pct) in enumerate(vals):
            yy = oy + 36 + idx * 24
            bw = bar_max * (v_ms / max(1.0, max_ms))
            b.append(f'<text x="{ox+10}" y="{yy+13}" font-size="10" font-weight="600" fill="#334155">{clbl}</text>')
            b.append(f'<rect x="{ox+lbl_w}" y="{yy+2}" width="{bar_max}" height="14" rx="3" fill="#e2e8f0"/>')
            b.append(f'<rect x="{ox+lbl_w}" y="{yy+2}" width="{max(2.0, bw):.1f}" height="14" rx="3" fill="{col}"/>')
            b.append(f'<text x="{ox+lbl_w+bar_max+6}" y="{yy+13}" font-size="9.5" font-weight="600" fill="#0f172a">{v_ms:.0f}ms ({h_pct:.1f}%)</text>')

    out_comp.parent.mkdir(parents=True, exist_ok=True)
    out_comp.write_text(_svg_wrap(W, H, "\n".join(b)), encoding="utf-8")
    print(f"wrote {out_comp}")

    if not abl:
        return

    # FCFS uses comparison seeds and is shown only as a reference.
    W2, H2 = 820, 340
    b2 = ['<rect x="0" y="0" width="820" height="340" fill="#ffffff"/>']
    b2.append(
        '<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
        'Stage 4C · Age threshold and depth weighting in the mixed workload (L1)</text>'
    )
    b2.append('<text x="24" y="48" font-size="11.5" fill="#475569">DW denotes depth weighting. The FCFS reference comes from the separate policy comparison.</text>')
    caps = [
        ("fcfs", "FCFS L1", [r for r in comp if r["scenario"] == "mixed_depth_1k_16k" and r["condition"] == "fcfs_proxy_l1"], "#d97706"),
        ("dw0", "8s (DW off)", [r for r in abl if r["condition"] == "hybrid_value_age_cap8p0_dw0"], "#8b5cf6"),
        ("2s", "2s", [r for r in abl if r["condition"] == "hybrid_value_age_cap2p0"], "#15803d"),
        ("5s", "5s", [r for r in abl if r["condition"] == "hybrid_value_age_cap5p0"], "#15803d"),
        ("8s", "8s (DW on)", [r for r in abl if r["condition"] == "hybrid_value_age_cap8p0"], "#1d4ed8"),
        ("15s", "15s", [r for r in abl if r["condition"] == "hybrid_value_age_cap15p0"], "#15803d"),
        ("inf", "None", [r for r in abl if r["condition"] == "hybrid_value_age_capinf"], "#0f766e"),
    ]
    px, py, pw, ph = 64, 76, 345, 208
    pts = []
    for k, lbl, grp, col in caps:
        if not grp:
            continue
        dh, _ = _msd([r.get("deep_hit_rate") for r in grp], 100.0)
        dp, _ = _msd([r.get("deep_ttft_p50_s") for r in grp], 1000.0)
        qm, _ = _msd([r.get("queue_wait_max_s") for r in grp])
        pts.append((k, lbl, col, qm, dh, dp))
    max_x = max(1.0, max((p[3] for p in pts), default=0.0) * 1.15)
    for yv in (0, 25, 50, 75, 100):
        yy = py + ph - ph * (yv / 100.0)
        b2.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b2.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}%</text>')
    # Several policies can have overlapping points. Print values alongside the plot.
    for i in range(5):
        x = px + pw * i / 4
        b2.append(f'<text x="{x:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="10" fill="#475569">{max_x*i/4:.1f}</text>')
    columns = [447, 605, 692, 790]
    for i, label in enumerate(("Threshold", "16K hits", "16K p50", "Max wait")):
        anchor = "start" if i == 0 else "end"
        b2.append(f'<text x="{columns[i]}" y="87" text-anchor="{anchor}" font-size="11" font-weight="700" fill="#334155">{label}</text>')
    for row, (k, lbl, col, qm, dh, dp) in enumerate(pts):
        cx = px + pw * (qm / max(1.0, max_x))
        cy = py + ph - ph * (dh / 100.0)
        b2.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}" stroke="#fff" stroke-width="2"/>')
        for i, label in enumerate((lbl, f"{dh:.1f}%", f"{dp:.0f} ms", f"{qm:.2f} s")):
            anchor = "start" if i == 0 else "end"
            b2.append(f'<text x="{columns[i]}" y="{112+row*26}" text-anchor="{anchor}" font-size="11" font-weight="600" fill="{col}">{label}</text>')
    b2.append(f'<text x="{px+pw/2:.1f}" y="320" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Mean per-run maximum queue wait (s)</text>')
    b2.append(f'<text x="18" y="{py+ph/2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 18 {py+ph/2:.1f})">Deep-16K Agent Hit Rate (%)</text>')
    out_pareto.parent.mkdir(parents=True, exist_ok=True)
    out_pareto.write_text(_svg_wrap(W2, H2, "\n".join(b2)), encoding="utf-8")
    print(f"wrote {out_pareto}")


def main() -> int:
    s4b = _load(RAW / "stage4b_diagnosis.jsonl")
    s4c = _load(RAW / "stage4c_evaluation.jsonl")
    if s4b:
        plot_stage4b_dual_pool(s4b, PLOTS / "stage4b_dual_pool_cliff.svg")
        plot_stage4b_mixed_depth(s4b, PLOTS / "stage4b_mixed_depth.svg")
        plot_stage4b_hicache_phase(s4b, PLOTS / "stage4b_hicache_phase.svg")
    if s4c:
        plot_stage4c(s4c, PLOTS / "stage4c_comparison.svg", PLOTS / "stage4c_pareto.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
