#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=1.26",
# ]
# ///
"""
Reproducible PNG chart generator for all inky-lambda benchmark, cost,
methodology, review, and cross-benchmark synthesis charts.

Reads canonical CSV datasets from ./data/ and writes 200-DPI PNG charts to ./charts/.

Usage:
    uv run tools/generate_charts.py
    # or:
    python3 tools/generate_charts.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "charts"

# Cohesive, colorblind-safe publication palette
C = {
    "navy": "#1B365D",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "emerald": "#16A34A",
    "orange": "#EA580C",
    "amber": "#D97706",
    "purple": "#7C3AED",
    "crimson": "#DC2626",
    "slate": "#64748B",
    "light_slate": "#94A3B8",
    "pale_slate": "#CBD5E1",
    "bg_tint": "#F8FAFC",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "subtext": "#475569",
}

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": C["text"],
    "axes.labelsize": 10,
    "axes.labelcolor": C["text"],
    "axes.labelweight": "normal",
    "text.parse_math": False,
    "xtick.color": C["subtext"],
    "ytick.color": C["subtext"],
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "legend.fontsize": 8.8,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "savefig.dpi": 200,
    "savefig.facecolor": "#FFFFFF",
})


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def flt(row: dict[str, str], key: str, default: float | None = None) -> float | None:
    val = row.get(key, "").strip()
    if val == "":
        return default
    return float(val)


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=C["grid"], linestyle="-", linewidth=0.75, alpha=0.9)


def set_header(fig: plt.Figure, title: str, subtitle: str, source: str) -> None:
    fig.suptitle(title, fontsize=13.5, fontweight="bold", color=C["text"], y=0.985)
    fig.text(0.5, 0.942, subtitle, ha="center", va="top", fontsize=9.5, color=C["subtext"])
    fig.text(0.99, 0.008, f"Source: {source}  |  Inkling 2 Mini Q4_K_M (26.4B / 3.4B active)",
             ha="right", va="bottom", fontsize=7.8, color="#94A3B8")


SUP_TRANS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_log_unicode(x: float, _pos: Any = None) -> str:
    if x <= 0:
        return ""
    exp = math.log10(x)
    if abs(exp - round(exp)) > 1e-6:
        return ""
    e = int(round(exp))
    if -2 <= e <= 3:
        return f"{x:g}"
    return f"10{str(e).translate(SUP_TRANS)}"


def save(fig: plt.Figure, filename: str) -> Path:
    for ax in fig.axes:
        if ax.get_xscale() == "log" and isinstance(ax.xaxis.get_major_formatter(), mticker.LogFormatterMathtext):
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_log_unicode))
        if ax.get_yscale() == "log" and isinstance(ax.yaxis.get_major_formatter(), mticker.LogFormatterMathtext):
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_log_unicode))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return path


def fmt_tok_m(x: float, _pos: Any = None) -> str:
    if x == 0:
        return "0"
    if x >= 1_000_000:
        v = x / 1_000_000
        return f"{v:.2g}M"
    return f"{int(round(x / 1000))}K"


# ---------------------------------------------------------------------------
# 01. Headline Gains (README / BENCHMARKS / PHASE6_OUTCOME Executive Summary)
# ---------------------------------------------------------------------------
def chart_01_headline_gains() -> Path:
    rows = load_csv("headline_gains.csv")
    rows.sort(key=lambda r: float(r["multiplier"]))

    cat_colors = {
        "Throughput": C["blue"],
        "Memory": C["emerald"],
        "Latency": C["purple"],
        "Startup": C["teal"],
        "Economics": C["orange"],
        "Packaging": C["navy"],
    }

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    y = np.arange(len(rows))
    mults = [float(r["multiplier"]) for r in rows]
    colors = [cat_colors.get(r["category"], C["navy"]) for r in rows]

    ax.hlines(y, 1.0, mults, color=colors, linewidth=2.8, alpha=0.85)
    ax.scatter(mults, y, color=colors, s=78, zorder=4, edgecolors="#FFFFFF", linewidths=1.0)
    ax.axvline(1.0, color=C["slate"], linestyle="--", linewidth=1.0, alpha=0.7)

    ax.set_xscale("log")
    ax.set_xlim(0.88, 42000)
    ax.set_yticks(y)
    ax.set_yticklabels([r["metric"] for r in rows], fontsize=9.3)
    ax.set_xlabel("Improvement Factor (Log Scale, Higher = Bigger Gain)")
    style_ax(ax, "x")

    for yi, r, m, col in zip(y, rows, mults, colors):
        label = f"{m:,.1f}×" if m >= 10 else f"{m:.2f}×"
        ax.text(m * 1.15, yi, f"{label}   ", va="center", ha="left",
                fontsize=9.2, fontweight="bold", color=col)
        # Measure clean offset factor based on formatted label width
        pad = 2.15 if len(label) <= 5 else (2.65 if len(label) <= 6 else 3.35)
        ax.text(m * 1.15 * pad, yi, f"({r['after_label']})", va="center", ha="left",
                fontsize=8.0, color=C["subtext"])

    handles = [Patch(facecolor=col, label=cat) for cat, col in cat_colors.items()]
    ax.legend(handles=handles, loc="lower right", ncol=2, title="Category", title_fontsize=8.8)

    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.28, right=0.97)
    set_header(
        fig,
        "inky-lambda Headline Gains Across Phases 2b -> 5 -> 6 -> 3.25M",
        "Measured speedup and resource reduction multipliers on NVIDIA L40S (Spot EC2 & AWS Lambda LMI-GPU)",
        "data/headline_gains.csv",
    )
    return save(fig, "01_headline_gains.png")


# ---------------------------------------------------------------------------
# 02. AWS GPU Targets (README.md)
# ---------------------------------------------------------------------------
def chart_02_aws_gpu_targets() -> Path:
    rows = load_csv("aws_gpu_targets.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Memory BW vs VRAM scatter
    colors = [C["orange"], C["teal"], C["blue"], C["slate"]]
    for r, col in zip(rows, colors):
        vram = float(r["vram_gb"])
        bw = float(r["mem_bw_gbs"])
        ctx = float(r["est_max_sparse_ctx_k"])
        size = 180 + ctx * 0.14
        ax1.scatter(vram, bw, s=size, color=col, alpha=0.85, edgecolors=C["text"], linewidths=1.0, zorder=4)
        dx, dy, ha = (0, 26, "center")
        if "L40S" in r["gpu"]:
            dx, dy, ha = (-3.6, -54, "right")
        elif "T4" in r["gpu"]:
            dx, dy, ha = (1.4, 34, "left")
        elif "L4" in r["gpu"] and "L40S" not in r["gpu"]:
            dx, dy, ha = (1.6, -34, "left")
        elif "A10G" in r["gpu"]:
            dx, dy, ha = (1.6, 28, "left")
        ax1.annotate(
            f"{r['gpu']} ({r['instance_family']})\n{int(vram)} GB | {int(bw)} GB/s | {r['arch']}",
            xy=(vram, bw), xytext=(vram + dx, bw + dy),
            fontsize=8.5, fontweight="bold", color=C["text"], ha=ha,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=col, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9),
        )

    ax1.axvline(16.28, color=C["crimson"], linestyle="--", linewidth=1.3)
    ax1.text(16.9, 800, "Q4_K_M Weights\n(16.28 GiB floor)", fontsize=8.3,
             color=C["crimson"], fontweight="bold", va="top")
    ax1.set_xlim(12, 54)
    ax1.set_ylim(200, 960)
    ax1.set_xlabel("Physical GPU VRAM (GB)")
    ax1.set_ylabel("Memory Bandwidth (GB/s)")
    ax1.set_title("GPU Hardware Envelope (Bubble = Sparse Context)")
    style_ax(ax1, "both")

    # Right: Stacked VRAM headroom per GPU
    labels = [f"{r['gpu']}\n({r['instance_family']})" for r in rows]
    y = np.arange(len(rows))
    weights = [min(float(r["model_weights_gb"]), float(r["vram_gb"])) for r in rows]
    free_kv = [float(r["free_vram_est_gb"]) for r in rows]
    sys_ovh = [max(0.0, float(r["vram_gb"]) - w - f) for r, w, f in zip(rows, weights, free_kv)]

    ax2.barh(y, weights, color=C["navy"], label="Q4_K_M Weights (~16.3 GiB)")
    ax2.barh(y, free_kv, left=weights, color=C["emerald"], label="Free VRAM for KV / Lanes")
    ax2.barh(y, sys_ovh, left=np.array(weights) + np.array(free_kv), color=C["pale_slate"], label="CUDA / Scratch Overhead")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(0, 66)
    ax2.set_xlabel("GPU VRAM Allocation (GB)")
    ax2.set_title("Usable KV Headroom per AWS GPU Target")
    style_ax(ax2, "x")

    for yi, r in zip(y, rows):
        vram = float(r["vram_gb"])
        ctx = float(r["est_max_sparse_ctx_k"])
        txt = f"3.25M verified!" if ctx >= 3000 else (f"~{int(ctx)}K sparse" if ctx > 0 else "Needs <Q4 quant")
        ax2.text(vram + 0.9, yi, txt, va="center", fontsize=8.6,
                 fontweight="bold", color=C["emerald"] if ctx >= 3000 else C["text"])
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, fontsize=7.9)

    fig.subplots_adjust(top=0.82, bottom=0.27, wspace=0.34)
    set_header(
        fig,
        "Supported AWS EC2 & Lambda Managed Instances GPU Targets",
        "Single multi-arch fatbin (sm_75, sm_86, sm_89 + compute_89 PTX) across AWS G-series GPUs",
        "data/aws_gpu_targets.csv",
    )
    return save(fig, "02_aws_gpu_targets.png")


# ---------------------------------------------------------------------------
# 03. Spot EC2 Single-Stream Decode Progression (BENCHMARKS.md §1.1)
# ---------------------------------------------------------------------------
def chart_03_ec2_single_decode() -> Path:
    rows = load_csv("ec2_single_decode.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]})

    x = np.arange(len(rows))
    w = 0.21
    fp16 = [flt(r, "short_fp16_toks", 0.0) for r in rows]
    kv8 = [flt(r, "short_kv8_toks", np.nan) for r in rows]
    kv4 = [flt(r, "short_kv4_toks", np.nan) for r in rows]
    loopcd = [flt(r, "short_loopcd_toks", np.nan) for r in rows]
    ctx37 = [flt(r, "decode_3700_fp16_toks", np.nan) for r in rows]

    b1 = ax1.bar(x - 1.5 * w, fp16, w, color=C["navy"], label="Short FP16 (CUDA Graph)")
    ax1.bar(x - 0.5 * w, [0 if np.isnan(v) else v for v in kv8], w, color=C["blue"], label="Short --kv8")
    ax1.bar(x + 0.5 * w, [0 if np.isnan(v) else v for v in kv4], w, color=C["emerald"], label="Short --kv4 (WHT-KV4)")
    ax1.bar(x + 1.5 * w, [0 if np.isnan(v) else v for v in loopcd], w, color=C["amber"], label="Short --loopcd 0.5")

    # Plot 3.7K ctx as overlaid line markers
    valid_ctx = [(xi, v) for xi, v in zip(x, ctx37) if not np.isnan(v)]
    ax1.plot([p[0] for p in valid_ctx], [p[1] for p in valid_ctx],
             color=C["crimson"], marker="D", markersize=6, linewidth=1.8, linestyle="--",
             label="Decode @ 3.7K ctx (FP16)", zorder=5)

    for rect, v in zip(b1, fp16):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C["navy"])

    ax1.annotate("1.45× llama.cpp\n119.0 tok/s WHT-KV4",
                 xy=(4 + 0.5 * w, 118.99), xytext=(2.85, 134),
                 fontsize=8.5, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.2))

    ax1.set_xticks(x)
    ax1.set_xticklabels([r["engine_phase"].replace(" (", "\n(") for r in rows], fontsize=8.7)
    ax1.set_ylim(0, 154)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("Single-Stream Decode Speed Progression (L40S Spot EC2)")
    ax1.legend(loc="upper left", fontsize=7.7, ncol=2)
    style_ax(ax1, "y")

    # Right: Warm VRAM load time & bandwidth
    load_rows = [r for r in rows if flt(r, "warm_vram_load_s") is not None]
    lx = np.arange(len(load_rows))
    times = [flt(r, "warm_vram_load_s") for r in load_rows]
    bws = [flt(r, "warm_vram_load_gibs") for r in load_rows]
    bars = ax2.bar(lx, times, width=0.48, color=[C["slate"], C["teal"]])
    for rect, t, bw in zip(bars, times, bws):
        ax2.text(rect.get_x() + rect.get_width() / 2, t + 0.12,
                 f"{t:.2f}s\n({bw:.1f} GiB/s)", ha="center", va="bottom",
                 fontsize=9.0, fontweight="bold", color=C["text"])
    ax2.annotate("2.10× faster\n4-thr pread + pinned H2D",
                 xy=(1.0, 2.35), xytext=(0.82, 3.65),
                 ha="center", fontsize=8.2, fontweight="bold", color=C["teal"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C["teal"]),
                 arrowprops=dict(arrowstyle="->", color=C["teal"], lw=1.2))
    ax2.set_xticks(lx)
    ax2.set_xticklabels(["Phase 2b\n(BEFORE)", "Phase 5/6\n(AFTER)"])
    ax2.set_ylim(0, 4.55)
    ax2.set_ylabel("Warm VRAM Load Time (seconds)")
    ax2.set_title("16.28 GiB Warm VRAM Load")
    style_ax(ax2, "y")

    fig.subplots_adjust(top=0.82, bottom=0.14, wspace=0.25)
    set_header(
        fig,
        "Spot EC2 Single-Stream Decode & Warm VRAM Load Progression",
        "Bare-metal NVIDIA L40S (g6e.xlarge, us-west-2) — Phase 1 -> 2 -> 2b -> 5/6 vs. llama.cpp CUDA",
        "data/ec2_single_decode.csv",
    )
    return save(fig, "03_ec2_single_decode.png")


# ---------------------------------------------------------------------------
# 04. Prefill Throughput & Short/Medium Context KV VRAM (BENCHMARKS.md §1.2)
# ---------------------------------------------------------------------------
def chart_04_ec2_prefill_kv_short() -> Path:
    rows = load_csv("ec2_prefill_kv_short.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(rows))
    w = 0.2
    llama = [flt(r, "llama_cpp_toks", 0.0) for r in rows]
    bef = [flt(r, "before_fp16_toks", 0.0) for r in rows]
    aft16 = [flt(r, "after_fp16_toks", 0.0) for r in rows]
    aft4 = [flt(r, "after_kv4_toks", 0.0) for r in rows]

    b_ll = ax1.bar(x - 1.5 * w, llama, w, color=C["pale_slate"], edgecolor=C["slate"], label="llama.cpp CUDA")
    b_bf = ax1.bar(x - 0.5 * w, bef, w, color=C["slate"], label="BEFORE FP16 (Phase 2b)")
    b_a16 = ax1.bar(x + 0.5 * w, aft16, w, color=C["blue"], label="AFTER FP16 (Phase 5 WMMA)")
    b_a4 = ax1.bar(x + 1.5 * w, aft4, w, color=C["emerald"], label="AFTER WHT-KV4 (Phase 5)")

    for bars, vals, col, dy in [
        (b_bf, bef, C["slate"], 65),
        (b_a16, aft16, C["blue"], 70),
        (b_a4, aft4, C["emerald"], 70),
        (b_ll, llama, C["subtext"], 70),
    ]:
        for rect, v in zip(bars, vals):
            if v > 0:
                ax1.text(rect.get_x() + rect.get_width() / 2, v + dy, f"{v:,.0f}",
                         ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    # Speedup badges
    for xi, r in enumerate(rows):
        sp = flt(r, "prefill_speedup")
        if sp:
            ax1.text(xi + 0.1, aft16[xi] + 350, f"{sp:.2f}×", ha="center", va="bottom",
                     fontsize=8.6, fontweight="bold", color=C["orange"],
                     bbox=dict(boxstyle="round,pad=0.18", fc="#FFF7ED", ec=C["orange"], lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels([r["prompt_tier"] for r in rows])
    ax1.set_xlabel("Prompt Length (tokens)")
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_ylim(0, 4950)
    ax1.set_title("WMMA FlashAttention + GM_BN=64 Prefill Speedup")
    ax1.legend(loc="upper right", fontsize=8.0)
    style_ax(ax1, "y")

    # Right: KV VRAM FP16 vs WHT-KV4 at 3.6K and 8K + decode parity annotation
    kv_rows = [r for r in rows if flt(r, "kv_vram_kv4_mib") is not None]
    kx = np.arange(len(kv_rows))
    kw = 0.34
    v16 = [flt(r, "kv_vram_fp16_mib") for r in kv_rows]
    v4 = [flt(r, "kv_vram_kv4_mib") for r in kv_rows]
    d16 = [flt(r, "decode_fp16_toks") for r in kv_rows]
    d4 = [flt(r, "decode_kv4_toks") for r in kv_rows]

    bars16 = ax2.bar(kx - kw / 2, v16, kw, color=C["navy"], label="FP16 KV VRAM (MiB)")
    bars4 = ax2.bar(kx + kw / 2, v4, kw, color=C["emerald"], label="WHT-KV4 KV VRAM (MiB)")
    for rect, v, d in zip(bars16, v16, d16):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 10, f"{int(v)} MiB\n({d:.1f} tok/s)",
                 ha="center", va="bottom", fontsize=7.9, color=C["navy"], fontweight="bold")
    for rect, v, d in zip(bars4, v4, d4):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 10, f"{int(v)} MiB\n({d:.1f} tok/s)",
                 ha="center", va="bottom", fontsize=7.9, color=C["emerald"], fontweight="bold")
    for xi in kx:
        ax2.annotate("3.76× smaller\n(<0.4% decode diff)", xy=(xi + kw / 2, v4[xi] + 68),
                     xytext=(xi + 0.25, v4[xi] + 155),
                     ha="center", fontsize=7.6, fontweight="bold", color=C["emerald"],
                     bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec=C["emerald"], lw=0.8),
                     arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.0))

    ax2.set_xticks(kx)
    ax2.set_xticklabels([r["prompt_tier"] + " tok" for r in kv_rows])
    ax2.set_xlim(-0.5, 1.65)
    ax2.set_ylim(0, 560)
    ax2.set_ylabel("KV Cache VRAM (MiB)")
    ax2.set_title("KV VRAM Footprint & Decode Speed Parity")
    ax2.legend(loc="upper left", fontsize=8.2)
    style_ax(ax2, "y")

    fig.subplots_adjust(top=0.82, bottom=0.14, wspace=0.26)
    set_header(
        fig,
        "Short & Medium Context Prefill Speedup and WHT-KV4 Compression",
        "Spot EC2 NVIDIA L40S — 2.02× to 2.26× faster prefill and 3.76× smaller KV cache with near-zero decode cost",
        "data/ec2_prefill_kv_short.csv",
    )
    return save(fig, "04_ec2_prefill_kv_short.png")


# ---------------------------------------------------------------------------
# 05. Phase 6 Dense vs Sparse KvPageWht2 32K -> 512K (BENCHMARKS.md §1.3 & PHASE6_OUTCOME §3A)
# ---------------------------------------------------------------------------
def chart_05_ec2_sparse_32k_512k() -> Path:
    rows = load_csv("ec2_sparse_32k_512k.csv")
    dense = [r for r in rows if "Dense" in r["mode"]]
    sparse = [r for r in rows if "Sparse" in r["mode"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.9))

    # (a) Prefill tok/s
    dx = [flt(r, "prompt_tokens") / 1000 for r in dense]
    sx = [flt(r, "prompt_tokens") / 1000 for r in sparse]
    ax1.plot(dx, [flt(r, "prefill_toks") for r in dense], "o--", color=C["slate"], lw=2.2, ms=7, label="Dense WHT-KV4")
    ax1.plot(sx, [flt(r, "prefill_toks") for r in sparse], "s-", color=C["emerald"], lw=2.5, ms=7, label="Sparse KvPageWht2")
    ax1.annotate("1.53× faster\n@ 128K", xy=(119.4, 1956.8), xytext=(155, 1450),
                 fontsize=8.3, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.2))
    ax1.annotate("512K PASS\n1,689 tok/s", xy=(476.4, 1689.0), xytext=(320, 2120),
                 fontsize=8.3, fontweight="bold", color=C["navy"],
                 bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec=C["navy"]),
                 arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.1))
    ax1.set_xlabel("Prompt Length (K tokens)")
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_ylim(1000, 2550)
    ax1.set_title("(a) Prefill: Quadratic Dense vs Linear Sparse")
    ax1.legend(loc="lower left", fontsize=8.2)
    style_ax(ax1, "both")

    # (b) Decode tok/s
    ax2.plot(dx, [flt(r, "decode_toks") for r in dense], "o--", color=C["slate"], lw=2.2, ms=7, label="Dense WHT-KV4")
    ax2.plot(sx, [flt(r, "decode_toks") for r in sparse], "s-", color=C["blue"], lw=2.5, ms=7, label="Sparse KvPageWht2 (Graph)")
    ax2.annotate("+7.4% faster\n@ 128K", xy=(119.4, 83.63), xytext=(175, 89),
                 fontsize=8.3, fontweight="bold", color=C["blue"],
                 bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec=C["blue"]),
                 arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.2))
    ax2.annotate("55.0 tok/s\n@ 476K tok", xy=(476.4, 55.04), xytext=(330, 72),
                 fontsize=8.3, fontweight="bold", color=C["navy"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C["navy"]),
                 arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.1))
    ax2.set_xlabel("Prompt Length (K tokens)")
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(45, 105)
    ax2.set_title("(b) Decode Speed (CUDA-Graphed Sparse)")
    ax2.legend(loc="lower left", fontsize=8.2)
    style_ax(ax2, "both")

    # (c) VRAM: FP16 equiv vs WHT-KV4 base + Sparse Index
    tiers = [r["context_tier"] for r in sparse]
    tx = np.arange(len(tiers))
    w = 0.36
    fp16_gib = [flt(r, "fp16_equiv_mib") / 1024 for r in sparse]
    kv_base_gib = [(flt(r, "kv_total_mib") - flt(r, "sparse_index_mib")) / 1024 for r in sparse]
    idx_gib = [flt(r, "sparse_index_mib") / 1024 for r in sparse]

    b1 = ax3.bar(tx - w / 2, fp16_gib, w, color=C["pale_slate"], edgecolor=C["slate"], label="FP16 KV Equiv.")
    b2 = ax3.bar(tx + w / 2, kv_base_gib, w, color=C["emerald"], label="WHT-KV4 Base")
    b3 = ax3.bar(tx + w / 2, idx_gib, w, bottom=kv_base_gib, color=C["orange"], label="KvPageWht2 Index")

    for xi, f, tot in zip(tx, fp16_gib, [a + b for a, b in zip(kv_base_gib, idx_gib)]):
        ax3.text(xi - w / 2, f + 0.25, f"{f:.1f}", ha="center", va="bottom", fontsize=7.8, color=C["subtext"], fontweight="bold")
        ax3.text(xi + w / 2, tot + 0.25, f"{tot:.2f}", ha="center", va="bottom", fontsize=7.8, color=C["emerald"], fontweight="bold")

    ax3.set_xticks(tx)
    ax3.set_xticklabels(tiers)
    ax3.set_xlabel("Context Tier (All 8/8 NIAH PASS @ 35% Depth)")
    ax3.set_ylabel("KV + Index VRAM (GiB)")
    ax3.set_ylim(0, 17.5)
    ax3.set_title("(c) VRAM: 4.25 GiB vs 14.69 GiB FP16")
    ax3.legend(loc="upper left", fontsize=8.0)
    style_ax(ax3, "y")

    fig.subplots_adjust(top=0.80, bottom=0.14, wspace=0.31)
    set_header(
        fig,
        "Phase 6 Sparse Paged KvPageWht2 vs. Dense WHT-KV4 (32K -> 512K NIAH)",
        "Spot EC2 NVIDIA L40S — Sparse crosses over Dense by 64K prefill / 128K decode and reaches 476K tokens in 4.25 GiB",
        "data/ec2_sparse_32k_512k.csv",
    )
    return save(fig, "05_ec2_sparse_32k_512k.png")


# ---------------------------------------------------------------------------
# 06. Phase 6 .ikv & SharedPrefix Cascade (BENCHMARKS.md §1.4)
# ---------------------------------------------------------------------------
def chart_06_ec2_ikv_shared_prefix() -> Path:
    rows = load_csv("ec2_multilane_ikv_prefix.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Log-scale horizontal TTFT
    y = np.arange(len(rows))
    tot = [flt(r, "total_ttft_ms") for r in rows]
    sp = [flt(r, "speedup_vs_raw") for r in rows]
    cols = [C["crimson"], C["emerald"], C["teal"], C["purple"], C["blue"], C["navy"]]

    ax1.barh(y, tot, color=cols, height=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(50, 48000)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["mode"] for r in rows], fontsize=8.9)
    ax1.set_xlabel("Total Time-to-First-Token (ms, Log Scale — Lower is Better)")
    ax1.set_title("25,234-Token Rust Codebase TTFT (Mount + Query)")
    style_ax(ax1, "x")

    for yi, t, s, r in zip(y, tot, sp, rows):
        tag = f"{t:,.1f} ms" if s == 1.0 else f"{t:,.1f} ms  ({s:.1f}× faster)"
        if flt(r, "mount_ms") > 0:
            tag += f"  [{flt(r, 'mount_ms'):.1f}ms mount]"
        ax1.text(t * 1.13, yi, tag, va="center", ha="left", fontsize=8.3, fontweight="bold",
                 color=C["crimson"] if s == 1.0 else C["text"])

    # Right: SharedPrefix scaling (1, 4, 8 lanes) — Throughput vs Prefix VRAM
    sp_rows = [r for r in rows if "SharedPrefix" in r["mode"]]
    lx = np.arange(len(sp_rows))
    agg = [flt(r, "agg_decode_toks") for r in sp_rows]
    v_shared = [flt(r, "prefix_vram_mib") / 1024 for r in sp_rows]
    v_naive = [flt(r, "naive_dup_vram_mib") / 1024 for r in sp_rows]

    bars = ax2.bar(lx, agg, width=0.45, color=C["purple"], alpha=0.88, label="Aggregate Decode (tok/s)")
    for rect, v, r in zip(bars, agg, sp_rows):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 4,
                 f"{v:.1f} tok/s\n({flt(r, 'per_lane_decode_toks'):.1f}/lane)",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C["purple"])

    ax2.set_xticks(lx)
    ax2.set_xticklabels(["1 Lane\n(25K eff.)", "4 Lanes\n(101K eff.)", "8 Lanes\n(202K eff.)"])
    ax2.set_ylabel("Aggregate Decode Throughput (tok/s)", color=C["purple"])
    ax2.set_ylim(0, 235)
    style_ax(ax2, "y")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(lx, v_naive, "o--", color=C["crimson"], lw=2.0, ms=6.5, label="Naive Duplicated KV (GiB)")
    ax2r.plot(lx, v_shared, "s-", color=C["emerald"], lw=2.4, ms=7, label="Zero-Copy SharedPrefix (GiB)")
    ax2r.set_ylabel("Prefix KV VRAM Footprint (GiB)", color=C["emerald"])
    ax2r.set_ylim(0, 2.55)
    ax2r.annotate("8× VRAM saved\n(0.25 vs 2.00 GiB)", xy=(2, 0.25), xytext=(0.72, 1.56),
                  fontsize=8.1, fontweight="bold", color=C["emerald"],
                  bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C["emerald"]),
                  arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.1))
    ax2.set_title("Zero-Copy SharedPrefix Throughput vs VRAM")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.28)
    set_header(
        fig,
        ".ikv Context Cartridges & Zero-Copy SharedPrefix Cascade (Spot EC2)",
        "25,234-token Rust codebase (255.7 MiB native WHT-KV4 cartridge) — up to 98× faster TTFT & byte-exact recall",
        "data/ec2_multilane_ikv_prefix.csv",
    )
    return save(fig, "06_ec2_ikv_shared_prefix.png")


# ---------------------------------------------------------------------------
# 07. Multi-Lane Concurrent Scaling 1-16L (BENCHMARKS.md §1.5)
# ---------------------------------------------------------------------------
def chart_07_ec2_multilane_scaling() -> Path:
    rows = load_csv("ec2_multilane_scaling.csv")
    lanes = [int(r["lanes"]) for r in rows]
    x = np.arange(len(lanes))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.9))

    # (a) Aggregate throughput
    bef = [flt(r, "before_fp16_toks") for r in rows]
    a16 = [flt(r, "after_fp16_toks") for r in rows]
    a4 = [flt(r, "after_kv4_toks") for r in rows]

    ax1.plot(x, bef, "o--", color=C["slate"], lw=2.0, ms=6.5, label="BEFORE Serial B=1 (~108 tok/s)")
    ax1.plot(x, a16, "s-", color=C["blue"], lw=2.4, ms=7, label="AFTER Batched FP16")
    ax1.plot(x, a4, "^-", color=C["emerald"], lw=2.2, ms=7, label="AFTER Batched WHT-KV4")
    for xi, v16, g in zip(x, a16, [flt(r, "throughput_gain") for r in rows]):
        ax1.text(xi, v16 + 9, f"{v16:.0f}\n({g:.2f}×)", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=C["blue"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{l}L" for l in lanes])
    ax1.set_xlabel("Concurrent Lanes")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax1.set_ylim(60, 325)
    ax1.set_title("(a) Aggregate Throughput (Up to 2.51×)")
    ax1.legend(loc="upper left", fontsize=7.9)
    style_ax(ax1, "both")

    # (b) p100 Wall Latency
    p_bef = [flt(r, "p100_before_ms") / 1000 for r in rows]
    p_aft = [flt(r, "p100_after_ms") / 1000 for r in rows]
    w = 0.36
    ax2.bar(x - w / 2, p_bef, w, color=C["pale_slate"], edgecolor=C["slate"], label="BEFORE Serial (16L est.)")
    ax2.bar(x + w / 2, p_aft, w, color=C["teal"], label="AFTER Batched CUDA Graph")
    for xi, pb, pa in zip(x, p_bef, p_aft):
        pct = (pa - pb) / pb * 100
        ax2.text(xi + w / 2, pa + 0.35, f"{pa:.1f}s\n({pct:.0f}%)", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=C["teal"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{l}L" for l in lanes])
    ax2.set_xlabel("Concurrent Lanes (128 gen tok/lane)")
    ax2.set_ylabel("p100 Completion Latency (seconds)")
    ax2.set_ylim(0, 22.0)
    ax2.set_title("(b) p100 Tail Latency (-49% @ 8L, -60% @ 16L)")
    ax2.legend(loc="upper left", fontsize=8.0)
    style_ax(ax2, "y")

    # (c) Avg TTFT
    t_bef = [flt(r, "ttft_before_ms") for r in rows]
    t_aft = [flt(r, "ttft_after_ms") for r in rows]
    valid_tb = [(xi, v) for xi, v in zip(x, t_bef) if v is not None]
    ax3.plot([p[0] for p in valid_tb], [p[1] for p in valid_tb], "o--", color=C["crimson"], lw=2.1, ms=6.5, label="BEFORE Avg TTFT")
    ax3.plot(x, t_aft, "s-", color=C["purple"], lw=2.4, ms=7, label="AFTER Avg TTFT")
    for xi, va in zip(x, t_aft):
        ax3.text(xi, va - 32 if xi == 0 else va - 52, f"{va:.0f}ms", ha="center",
                 va="top", fontsize=8.0, fontweight="bold", color=C["purple"])
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{l}L" for l in lanes])
    ax3.set_xlabel("Concurrent Lanes")
    ax3.set_ylabel("Average TTFT (ms)")
    ax3.set_ylim(0, 820)
    ax3.set_title("(c) Average Time-to-First-Token")
    ax3.legend(loc="upper left", fontsize=8.0)
    style_ax(ax3, "both")

    fig.subplots_adjust(top=0.80, bottom=0.14, wspace=0.31)
    set_header(
        fig,
        "Continuous-Batched Multi-Lane Scaling (1 -> 16 Concurrent Lanes)",
        "Spot EC2 NVIDIA L40S (bench-lanes, short prompts, 128 gen tok/lane, --effort low) — Serial B=1 vs Batched CUDA Graphs",
        "data/ec2_multilane_scaling.csv",
    )
    return save(fig, "07_ec2_multilane_scaling.png")


# ---------------------------------------------------------------------------
# 08. Live AWS Lambda Cold Start Progression (BENCHMARKS.md §2.1)
# ---------------------------------------------------------------------------
def chart_08_lambda_cold_start() -> Path:
    rows = load_csv("lambda_cold_start.csv")
    fig, ax = plt.subplots(figsize=(12.2, 5.6))

    y = np.arange(len(rows))
    s3_m = np.array([flt(r, "s3_model_s") for r in rows])
    s3_i = np.array([flt(r, "s3_ikv_s") + flt(r, "ikv_mount_s") for r in rows])
    vram = np.array([flt(r, "vram_load_s") for r in rows])
    flsh = np.array([flt(r, "flush_and_init_overhead_s") for r in rows])

    ax.barh(y, s3_m, color=C["navy"], height=0.58, label="S3 Model Pull (16.28 GiB via s5cmd)")
    ax.barh(y, vram, left=s3_m, color=C["teal"], height=0.58, label="VRAM Weight Load (4-thr pread -> H2D)")
    ax.barh(y, s3_i, left=s3_m + vram, color=C["purple"], height=0.58, label="S3 25K .ikv Pull + VRAM Mount (1.48s)")
    ax.barh(y, flsh, left=s3_m + vram + s3_i, color=C["crimson"], height=0.58, label="NVMe Flush Stall / Init Overhead")

    labels = [f"{int(r['memory_mb'])//1024} GiB RAM  |  {r['phase']}" for r in rows]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.invert_yaxis()
    ax.axhline(2.5, color=C["slate"], linestyle=":", linewidth=1.2)
    ax.set_xlim(0, 198)
    ax.set_xlabel("Cold Init Duration (seconds)")
    style_ax(ax, "x")

    for yi, r in zip(y, rows):
        tot = flt(r, "total_init_s")
        is_crash = "CRASH" in r["outcome"]
        col = C["crimson"] if is_crash else (C["emerald"] if "Phase 6" in r["phase"] else C["text"])
        txt = f"CRASH @ {tot:.1f}s (InitResourceExhausted)" if is_crash else f"{tot:.2f}s  —  {r['outcome']}"
        ax.text(tot + 1.8, yi, txt, va="center", ha="left", fontsize=8.3, fontweight="bold", color=col)

    ax.annotate("-22.76s saved via\nunlink-before-evict!",
                xy=(134.0, 5.0), xytext=(156, 5.0),
                va="center", fontsize=8.3, fontweight="bold", color=C["emerald"],
                bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=C["emerald"]),
                arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.3))

    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=2, fontsize=8.1)
    fig.subplots_adjust(top=0.77, bottom=0.13, left=0.28, right=0.98)
    set_header(
        fig,
        "AWS Lambda LMI-GPU Cold Start Progression (8 GiB vs. 24 GiB RAM Tiers)",
        "16.28 GiB model from S3 VPC Gateway Endpoint — streaming DONTNEED unlocks 8 GiB RAM; unlink-before-evict cuts 24 GiB by 22.8s",
        "data/lambda_cold_start.csv",
    )
    return save(fig, "08_lambda_cold_start.png")


# ---------------------------------------------------------------------------
# 09. Phase 5 Apples-to-Apples Lambda Suite (BENCHMARKS.md §2.2)
# ---------------------------------------------------------------------------
def chart_09_lambda_phase5_suite() -> Path:
    rows = load_csv("lambda_phase5_suite.csv")
    ttft_rows = [r for r in rows if flt(r, "before_24g_fp16_ttft_ms") is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: TTFT (log or broken scale -> log scale makes 72ms vs 1446ms crystal clear)
    x = np.arange(len(ttft_rows))
    w = 0.26
    tb = [flt(r, "before_24g_fp16_ttft_ms") for r in ttft_rows]
    ta24 = [flt(r, "after_24g_fp16_ttft_ms") for r in ttft_rows]
    ta8 = [flt(r, "after_8g_kv4_ttft_ms") for r in ttft_rows]

    b1 = ax1.bar(x - w, tb, w, color=C["slate"], label="BEFORE (24 GiB FP16)")
    b2 = ax1.bar(x, ta24, w, color=C["blue"], label="AFTER (24 GiB FP16)")
    b3 = ax1.bar(x + w, ta8, w, color=C["emerald"], label="AFTER (8 GiB WHT-KV4)")

    ax1.set_yscale("log")
    ax1.set_ylim(40, 3200)
    for xi, v1, v3 in zip(x, tb, ta8):
        pct = (v3 - v1) / v1 * 100
        ax1.text(xi, max(v1, v3) * 1.18, f"{pct:.0f}%", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=C["orange"])
    ax1.set_xticks(x)
    ttft_short = ["B\nWarm\nShort", "C\nWarm Long\n2.4K", "D1\nWarm\nSampled", "D2\nLoopCD\nAdaptive"]
    ax1.set_xticklabels(ttft_short, fontsize=8.3)
    ax1.set_ylabel("Server TTFT (ms, Log Scale — Lower is Better)")
    ax1.set_title("TTFT Improvement (-18% to -52%)")
    ax1.legend(loc="upper right", fontsize=8.0)
    style_ax(ax1, "y")

    # Right: Server throughput across all 6 tests (B, C dec, D1, D2, E1, E2)
    rx = np.arange(len(rows))
    rw = 0.22
    sb = [flt(r, "before_24g_fp16_srv_toks") for r in rows]
    s24 = [flt(r, "after_24g_fp16_srv_toks") for r in rows]
    s8 = [flt(r, "after_8g_kv4_srv_toks") for r in rows]

    ax2.bar(rx - rw, sb, rw, color=C["slate"], label="BEFORE (24 GiB FP16)")
    ax2.bar(rx, s24, rw, color=C["blue"], label="AFTER P5 (24 GiB FP16)")
    ax2.bar(rx + rw, s8, rw, color=C["emerald"], label="AFTER P5 (8 GiB WHT-KV4)")
    ax2.scatter([5 + rw], [253.82], color=C["orange"], s=95, marker="*", zorder=6,
                label="Phase 6 (24 GiB KV4: 253.8 tok/s)")

    for xi, v in enumerate(s8):
        dy = 13 if xi == 5 else 5
        ax2.text(xi + rw, v + dy, f"{v:.0f}", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=C["emerald"])
    ax2.annotate("8 GiB WHT-KV4 beats\n24 GiB FP16 (+6.3%)\nP6: 253.8 tok/s (2.13×)",
                 xy=(5 + rw, 253.82), xytext=(2.85, 224),
                 fontsize=8.1, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.2))

    ax2.set_xticks(rx)
    all_short = ["B\nWarm\nShort", "C\nLong\n2.4K", "D1\nWarm\nSampled", "D2\nLoopCD\nAdaptive", "E1\n4-Way\nBatch", "E2\n8-Way\nBatch"]
    ax2.set_xticklabels(all_short, fontsize=8.1)
    ax2.set_ylim(0, 295)
    ax2.set_ylabel("Server Decode Throughput (tok/s)")
    ax2.set_title("Single-Stream Parity & 4/8-Way Continuous Batching Gains")
    ax2.legend(loc="upper left", fontsize=7.9)
    style_ax(ax2, "y")

    fig.subplots_adjust(top=0.81, bottom=0.15, wspace=0.24)
    set_header(
        fig,
        "Live AWS Lambda Apples-to-Apples Inference Suite (BEFORE vs. AFTER)",
        "us-east-1 g6e.xlarge L40S — 8 GiB WHT-KV4 matches or outperforms 24 GiB FP16 at 1/3 the container RAM",
        "data/lambda_phase5_suite.csv",
    )
    return save(fig, "09_lambda_phase5_suite.png")


# ---------------------------------------------------------------------------
# 10. Phase 6 Live Lambda: Run A vs Run B + 25K .ikv SharedPrefix (BENCHMARKS.md §2.3 & PHASE6_OUTCOME §3C)
# ---------------------------------------------------------------------------
def chart_10_lambda_ikv_shared_prefix() -> Path:
    rows = load_csv("lambda_phase6_runs.csv")
    tp_rows = [r for r in rows if flt(r, "server_agg_toks") is not None]
    ikv_ttft = [r for r in rows if "25K" in r["workload"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Cumulative Server, Cumulative Client, Per-User Decode
    x = np.arange(len(tp_rows))
    w = 0.26
    srv = [flt(r, "server_agg_toks") for r in tp_rows]
    cli = [flt(r, "client_agg_toks", 0.0) for r in tp_rows]
    usr = [flt(r, "per_user_toks") for r in tp_rows]

    b1 = ax1.bar(x - w, srv, w, color=C["navy"], label="Server Aggregate (tok/s)")
    b2 = ax1.bar(x, cli, w, color=C["teal"], label="Client Wall Aggregate (tok/s)")
    b3 = ax1.bar(x + w, usr, w, color=C["orange"], label="Per-User Avg (tok/s)")

    for rect, v in zip(b1, srv):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 4, f"{v:.0f}", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=C["navy"])
    for rect, v in zip(b3, usr):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=C["orange"])

    ax1.axhline(5.0, color=C["slate"], linestyle=":", lw=1.0)
    ax1.axvline(1.5, color=C["pale_slate"], linestyle="--", lw=1.2)
    ax1.text(0.5, 298, "Run A: 24 GiB Short", ha="center", fontsize=8.6, fontweight="bold", color=C["slate"])
    ax1.text(3.0, 298, "Run B: 8 GiB + 25K .ikv (1× 255.6 MiB)", ha="center",
             fontsize=8.5, fontweight="bold", color=C["purple"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([r["workload"].replace("Warm ", "").replace("Concurrent ", "").replace(" 25K .ikv", "\n25K .ikv") for r in tp_rows], fontsize=8.4)
    ax1.set_ylim(0, 322)
    ax1.set_ylabel("Throughput (tok/s)")
    ax1.set_title("Cumulative vs. Per-User Decode Throughput")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.58, 0.90), fontsize=7.7)
    style_ax(ax1, "y")

    # Right: TTFT min-max dumbbell vs Raw 25K Prefill (~10,500 ms)
    y = np.arange(len(ikv_ttft))
    tmins = [flt(r, "ttft_min_ms") for r in ikv_ttft]
    tmaxs = [flt(r, "ttft_max_ms") for r in ikv_ttft]

    ax2.axvline(10500, color=C["crimson"], linestyle="--", lw=1.8, label="Raw 25K Prefill (~10,500 ms)")
    ax2.hlines(y, tmins, tmaxs, color=C["purple"], lw=3.2, alpha=0.85)
    ax2.scatter(tmins, y, color=C["emerald"], s=70, zorder=4, label="Min TTFT (1st lane)")
    ax2.scatter(tmaxs, y, color=C["purple"], s=70, zorder=4, label="Max TTFT (last lane)")

    for yi, lo, hi in zip(y, tmins, tmaxs):
        txt = f"{lo:.1f} ms (86.4× win!)" if lo == hi else f"{lo:.0f}–{hi:.0f} ms"
        ax2.text(hi * 1.15, yi, txt, va="center", ha="left", fontsize=8.4, fontweight="bold", color=C["text"])

    ax2.set_xscale("log")
    ax2.set_xlim(60, 26000)
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ttft_ylabels = [
        "1-Way 25K .ikv",
        "4-Way 25K .ikv",
        "8-Way 25K .ikv",
        "8-Way 25K .ikv\nRecall Suite",
    ]
    ax2.set_yticklabels(ttft_ylabels, fontsize=8.5)
    ax2.set_xlabel("Server TTFT (ms, Log Scale)")
    ax2.set_title("25K .ikv TTFT Range vs Raw 25K Prefill")
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), fontsize=7.8)
    style_ax(ax2, "x")

    fig.subplots_adjust(top=0.81, bottom=0.15, wspace=0.38)
    set_header(
        fig,
        "Live AWS Lambda Phase 6: Zero-Copy 25K .ikv SharedPrefix & 8-Way Batching",
        "us-east-1 g6e.xlarge L40S — 8 concurrent 25K queries (202K eff. tokens) in 8 GiB RAM, 255.6 MiB prefix VRAM, 8/8 PASS",
        "data/lambda_phase6_runs.csv",
    )
    return save(fig, "10_lambda_ikv_shared_prefix.png")


# ---------------------------------------------------------------------------
# 11. Numerical Parity Verification (BENCHMARKS.md §3)
# ---------------------------------------------------------------------------
def chart_11_numerical_parity() -> Path:
    rows = load_csv("numerical_parity.csv")
    kl_rows = [r for r in rows if flt(r, "worst_kl_div") is not None]
    niah_rows = [r for r in rows if r["niah_result"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})

    y = np.arange(len(kl_rows))
    kls = [flt(r, "worst_kl_div") for r in kl_rows]
    comps = [flt(r, "kv_compression_x") for r in kl_rows]
    cols = [C["slate"], C["light_slate"], C["blue"], C["teal"], C["emerald"]]

    ax1.barh(y, kls, color=cols, height=0.58)
    ax1.set_xscale("log")
    ax1.set_xlim(0.001, 25.0)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["mode"] for r in kl_rows], fontsize=9.0)
    ax1.set_xlabel("Worst-Position KL Divergence vs llama.cpp FP32 (Log Scale)")
    ax1.set_title("Logit Fidelity vs llama.cpp (INK_PF=24, Pos 23..63)")
    style_ax(ax1, "x")

    for yi, kl, cp in zip(y, kls, comps):
        ax1.text(kl * 1.18, yi, f"KL={kl:.5f} | {cp:.2f}× KV | 41/41",
                 va="center", ha="left", fontsize=8.0, fontweight="bold", color=C["text"])

    # Right: Verification Scorecard across KL + Long-Context NIAH + .ikv
    all_checks = [
        ("FP16 / KV8 / WHT-KV4\nGreedy Argmax Parity", 100.0, "41 / 41 (100%)", C["blue"]),
        ("Sparse KvPageWht2\nPhase 6 (32K–512K)", 100.0, "8 / 8 PASS", C["teal"]),
        (".ikv Zero-Prefill &\n8-Way Lambda SharedPrefix", 100.0, "8 / 8 PASS (Byte-Exact 1L)", C["purple"]),
        ("Spot EC2 Max-Context\nNIAH (64K -> 3.25M)", 100.0, "9 / 9 PASS", C["emerald"]),
        ("AWS Lambda Max-Context\nNIAH (64K -> 3.25M)", 100.0, "14 / 14 PASS (12 Rungs)", C["orange"]),
    ]
    cy = np.arange(len(all_checks))
    ax2.barh(cy, [c[1] for c in all_checks], color=[c[3] for c in all_checks], height=0.55, alpha=0.9)
    ax2.invert_yaxis()
    ax2.set_yticks(cy)
    ax2.set_yticklabels([c[0] for c in all_checks], fontsize=8.4)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Verification Pass Rate (%)")
    ax2.set_title("End-to-End Exactness & Recall Matrix")
    style_ax(ax2, "x")
    for yi, c in zip(cy, all_checks):
        ax2.text(50, yi, c[2], va="center", ha="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.45)
    set_header(
        fig,
        "Numerical Parity & Verbatim Recall Verification Across All KV Modes",
        "100% greedy argmax match against llama.cpp FP32 reference logits + 100% verbatim NIAH/codebase recall to 3.25M tokens",
        "data/numerical_parity.csv",
    )
    return save(fig, "11_numerical_parity.png")


# ---------------------------------------------------------------------------
# 12. AWS Lambda Timeout Tiers Bottleneck Flip (LAMBDA_MAX_CONTEXT.md §1)
# ---------------------------------------------------------------------------
def chart_12_lambda_timeout_tiers() -> Path:
    rows = load_csv("lambda_timeout_tiers.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(rows))
    w = 0.34
    t_pct = [flt(r, "timeout_used_pct", 0.0) for r in rows]
    v_pct = [flt(r, "vram_used_pct_peak", 0.0) for r in rows]

    b1 = ax1.bar(x - w / 2, t_pct, w, color=C["orange"], label="% of AWS Lambda Timeout Used")
    b2 = ax1.bar(x + w / 2, v_pct, w, color=C["teal"], label="% of Usable L40S VRAM Used (44.39 GiB)")

    ax1.axhline(100, color=C["crimson"], linestyle="--", lw=1.2, alpha=0.8)
    for rect, v in zip(b1, t_pct):
        lbl = f"{v:.1f}%" if v > 0 else "No Cap"
        x_off = -0.05 if v == 0 else 0.0
        ax1.text(rect.get_x() + rect.get_width() / 2 + x_off, max(v, 3) + 2, lbl,
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                 color=C["orange"] if v > 0 else C["slate"])
    for rect, v in zip(b2, v_pct):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 2, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C["teal"])

    ax1.annotate("Bottleneck flips from\nTimeout -> Physical VRAM!",
                 xy=(2 + w / 2, 99.4), xytext=(0.95, 108),
                 ha="center", fontsize=8.5, fontweight="bold", color=C["crimson"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C["crimson"]),
                 arrowprops=dict(arrowstyle="->", color=C["crimson"], lw=1.3))

    ax1.set_xticks(x)
    ax1.set_xticklabels([r["execution_mode"].replace(" ", "\n", 1) for r in rows], fontsize=8.6)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Resource Ceiling Utilized (%)")
    ax1.set_title("Timeout Budget vs. Physical L40S VRAM Utilization")
    ax1.legend(loc="upper right", fontsize=7.9)
    style_ax(ax1, "y")

    # Right: Max verified tokens + FP16 KV equiv vs 48G L40S / 80G H100
    ctx_m = [flt(r, "max_verified_tokens") / 1e6 for r in rows]
    fp16_g = [flt(r, "fp16_equiv_gib") for r in rows]
    cols = [C["slate"], C["blue"], C["orange"], C["teal"]]
    bars = ax2.bar(x, ctx_m, width=0.52, color=cols)
    for rect, m, g, r in zip(bars, ctx_m, fp16_g, rows):
        wall_m = flt(r, "wall_s") / 60
        ax2.text(rect.get_x() + rect.get_width() / 2, m + 0.08,
                 f"{m:.2f}M tok\n{wall_m:.1f} min\n({g:.0f}G FP16)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C["text"])
    ax2.axhline(3.33, color=C["crimson"], linestyle=":", lw=1.4, label="Physical L40S OOM Cliff (3.33M)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["execution_mode"].replace(" ", "\n", 1) for r in rows], fontsize=8.6)
    ax2.set_ylim(0, 4.35)
    ax2.set_ylabel("Max Verified Context (Millions of Tokens)")
    ax2.set_title("Max Context Unlocked Across Timeout Eras")
    ax2.legend(loc="upper left", fontsize=8.0)
    style_ax(ax2, "y")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.25)
    set_header(
        fig,
        "AWS Lambda Managed Instances GPU Timeout Evolution vs. Spot EC2",
        "15m Sync (1.15M) -> 30m Sync (1.92M, +67%) -> 90m Async Event+SQS (3.25M, matching Spot EC2 & 8.3m faster)",
        "data/lambda_timeout_tiers.csv",
    )
    return save(fig, "12_lambda_timeout_tiers.png")


# ---------------------------------------------------------------------------
# 13. Complete Live AWS Lambda NIAH Ladder 64K -> 3.25M (LAMBDA_MAX_CONTEXT.md §4 & BENCHMARKS.md §2.4)
# ---------------------------------------------------------------------------
def chart_13_lambda_niah_ladder() -> Path:
    rows = load_csv("lambda_niah_ladder.csv")
    canon = [r for r in rows if r["is_canonical_12"] == "true"]
    retained = [r for r in rows if r["is_retained_vram"] == "true"]

    toks = np.array([flt(r, "prompt_tokens") for r in canon])
    pf = np.array([flt(r, "prefill_toks") for r in canon])
    dec = np.array([flt(r, "decode_toks") for r in canon])
    wall_m = np.array([flt(r, "wall_s") / 60.0 for r in canon])
    kv_g = np.array([flt(r, "kv_idx_vram_gib") for r in canon])
    free_g = np.array([flt(r, "free_vram_gib") for r in canon])
    fp16_g = np.array([flt(r, "fp16_equiv_gib") for r in canon])
    s3_mask = np.array(["prompt_s3" in r["transport"] for r in canon])

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.6, 8.8))

    # (a) Prefill throughput
    ax1.plot(toks, pf, "-", color=C["orange"], lw=2.3, zorder=3)
    ax1.scatter(toks[~s3_mask], pf[~s3_mask], color=C["blue"], s=58, zorder=4, label="direct payload")
    ax1.scatter(toks[s3_mask], pf[s3_mask], color=C["purple"], marker="D", s=66, zorder=5, label="prompt_s3 (S3 GW)")
    for idx in [0, 6, 9, 11]:
        ax1.annotate(f"{pf[idx]:,.0f}", (toks[idx], pf[idx]), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8.1, fontweight="bold", color=C["text"])
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax1.set_ylim(600, 2450)
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_title("(a) Prefill Speed (2,139 -> 879 tok/s @ 3.25M)")
    ax1.legend(loc="upper right", fontsize=8.2)
    style_ax(ax1, "both")

    # (b) Decode throughput
    ax2.plot(toks, dec, "o-", color=C["teal"], lw=2.3, ms=6.2)
    ax2.axhspan(0, 6, color="#F1F5F9", alpha=0.9, label="Human reading speed (~5 tok/s)")
    for idx in [0, 6, 9, 11]:
        ax2.annotate(f"{dec[idx]:.1f}", (toks[idx], dec[idx]), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8.1, fontweight="bold", color=C["teal"])
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("(b) Decode Speed (99.0 -> 17.4 tok/s @ 3.25M)")
    ax2.legend(loc="upper right", fontsize=8.2)
    style_ax(ax2, "both")

    # (c) Wall Time vs 15m / 30m / 90m Timeouts
    ax3.plot(toks, wall_m, "s-", color=C["navy"], lw=2.4, ms=6.2, label="Measured CloudWatch Wall Time")
    ax3.axhline(15, color=C["slate"], linestyle="--", lw=1.3)
    ax3.text(3_200_000, 16.5, "15m Legacy Sync Cap (900s)", ha="right", fontsize=8.0, color=C["slate"], fontweight="bold")
    ax3.axhline(30, color=C["blue"], linestyle="--", lw=1.4)
    ax3.text(80_000, 32.0, "30m Sync Cap (1,800s) -> 1.92M PASS", ha="left", fontsize=8.0, color=C["blue"], fontweight="bold")
    ax3.axhline(90, color=C["crimson"], linestyle="--", lw=1.5)
    ax3.text(100_000, 85.5, "90m Async LMI Cap (5,400s) — 28.2m unused @ 3.25M!", ha="left", fontsize=8.1, color=C["crimson"], fontweight="bold")
    ax3.annotate("3.25M PASS\n61.8 min", xy=(toks[-1], wall_m[-1]), xytext=(2_400_000, 68),
                 fontsize=8.4, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.2))
    ax3.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax3.set_ylim(0, 98)
    ax3.set_xlabel("Prompt Length (Tokens — 14/14 Live Runs PASS)")
    ax3.set_ylabel("Execution Wall Time (minutes)")
    ax3.set_title("(c) Wall Time vs. AWS Lambda Timeout Ceilings")
    style_ax(ax3, "both")

    # (d) VRAM Conservation & FP16 Equiv
    ax4.stackplot(toks, kv_g, free_g, colors=[C["emerald"], "#DCFCE7"],
                  labels=["KV + Sparse Index (WHT-KV4)", "Free VRAM (Post-PF)"])
    ax4.plot(toks, kv_g + free_g, "--", color=C["navy"], lw=1.4, label="Invariant kv+free = 27.53 GiB (±0.7 MiB)")
    ax4.plot(toks, fp16_g, "o-", color=C["crimson"], lw=2.0, ms=4.5, label="FP16 KV Equivalent (up to 99.3 GiB!)")
    ax4.axhline(44.39, color=C["orange"], linestyle=":", lw=1.4)
    ax4.text(100_000, 46.2, "L40S Total Usable VRAM (44.39 GiB)", fontsize=7.9, color=C["orange"], fontweight="bold")
    ax4.axhline(80.0, color=C["purple"], linestyle=":", lw=1.3)
    ax4.text(3_250_000, 74.0, "80 GiB H100 / A100 Total VRAM", ha="right", fontsize=7.9, color=C["purple"], fontweight="bold")
    if retained:
        rx = flt(retained[0], "prompt_tokens")
        ry = flt(retained[0], "kv_idx_vram_gib")
        ax4.scatter([rx], [ry], color=C["amber"], marker="X", s=72, zorder=6, label="64K Async (retained 1.92M buf)")

    ax4.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax4.set_ylim(0, 118)
    ax4.set_xlabel("Prompt Length (Tokens)")
    ax4.set_ylabel("VRAM (GiB)")
    ax4.set_title("(d) Zero-Leak VRAM Conservation & 3.68× Compression")
    ax4.legend(loc="upper left", fontsize=7.3, ncol=1)
    style_ax(ax4, "both")

    fig.subplots_adjust(top=0.88, bottom=0.08, hspace=0.33, wspace=0.22)
    set_header(
        fig,
        "Live AWS Lambda LMI-GPU Incremental NIAH Context Ladder (64K -> 3.25M)",
        "us-east-1 g6e.xlarge L40S (2,520 MHz, Scale-to-Zero) — 14/14 verbatim PASS @ 35% depth across 12 unique tiers",
        "data/lambda_niah_ladder.csv",
    )
    return save(fig, "13_lambda_niah_ladder.png")


# ---------------------------------------------------------------------------
# 14. Spot EC2 Local NVMe SSD vs Lambda S3 Model Load (SPOT_MAX_CONTEXT.md §2)
# ---------------------------------------------------------------------------
def chart_14_spot_nvme_load() -> Path:
    rows = load_csv("spot_nvme_load.csv")
    load_16g = [r for r in rows if flt(r, "size_gib") > 10.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: 16.28 GiB model load time (seconds)
    y = np.arange(len(load_16g))
    ts = [flt(r, "measured_s") for r in load_16g]
    cols = [C["orange"], C["teal"], C["teal"], C["blue"], C["emerald"]]
    ax1.barh(y, ts, color=cols, height=0.58)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["scenario"] for r in load_16g], fontsize=8.8)
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("Model Load Time to VRAM (seconds — Lower is Better)")
    ax1.set_title("16.28 GiB GGUF Load Time: S3 vs Local NVMe vs RAM")
    style_ax(ax1, "x")

    for yi, t, r in zip(y, ts, load_16g):
        sp = flt(r, "speedup_vs_lambda")
        tag = f"{t:.2f}s" if sp == 1.0 else f"{t:.2f}s  ({sp:.1f}× faster)"
        ax1.text(t + 1.3, yi, tag, va="center", ha="left", fontsize=8.4, fontweight="bold",
                 color=C["emerald"] if t < 5 else C["text"])

    # Right: Effective Bandwidth (MB/s, log scale so 240 MB/s -> 449 MB/s -> 12,455 MB/s all readable)
    y2 = np.arange(len(rows))
    bws = [flt(r, "throughput_mbs") for r in rows]
    cols2 = [C["orange"], C["teal"], C["teal"], C["blue"], C["navy"], C["emerald"]]
    ax2.barh(y2, bws, color=cols2, height=0.58)
    ax2.set_xscale("log")
    ax2.set_xlim(100, 45000)
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["scenario"].replace(" (drop_caches=3)", "") for r in rows], fontsize=8.4)
    ax2.set_xlabel("Effective Read / Transfer Throughput (MB/s, Log Scale)")
    ax2.set_title("Storage & PCIe Gen4 Bandwidth Saturation")
    style_ax(ax2, "x")

    for yi, bw in zip(y2, bws):
        lbl = f"{bw/1073.74:.1f} GiB/s" if bw > 2000 else f"{bw:.0f} MB/s"
        ax2.text(bw * 1.15, yi, lbl, va="center", ha="left", fontsize=8.3, fontweight="bold", color=C["text"])

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.48)
    set_header(
        fig,
        "Local NVMe Instance Storage vs. AWS Lambda S3 Cold Model Load",
        "Spot EC2 g6e.xlarge (nvme1n1, 232.8 GiB) — 1.60× faster cold load, zero DROP_PAGE_CACHE penalty, 42.5× faster warm restart",
        "data/spot_nvme_load.csv",
    )
    return save(fig, "14_spot_nvme_load.png")


# ---------------------------------------------------------------------------
# 15. Spot EC2 64K -> 3.25M NIAH Ladder + 3.33M OOM Cliff (SPOT_MAX_CONTEXT.md §3 & §4A)
# ---------------------------------------------------------------------------
def chart_15_spot_niah_ladder() -> Path:
    rows = load_csv("spot_niah_ladder.csv")
    passed = [r for r in rows if r["status"] == "PASS"]
    toks = np.array([flt(r, "prompt_tokens") for r in passed])
    pf = np.array([flt(r, "prefill_toks") for r in passed])
    dec = np.array([flt(r, "decode_toks") for r in passed])
    wall_m = np.array([flt(r, "wall_s") / 60.0 for r in passed])

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.8, 8.8))

    # (a) Prefill tok/s
    ax1.plot(toks, pf, "o-", color=C["teal"], lw=2.4, ms=6.5, label="INK_CHUNK=512 (243.3 W)")
    ax1.axvspan(3_300_000, 3_420_000, color="#FEE2E2", alpha=0.85, label="3.33M Physical OOM Cliff")
    ax1.axvline(3_330_000, color=C["crimson"], linestyle="--", lw=1.4)
    for idx in [0, 3, 5, 8]:
        dx_pt = -12 if idx == 8 else 0
        ax1.annotate(f"{pf[idx]:,.0f}", (toks[idx], pf[idx]), xytext=(dx_pt, 8),
                     textcoords="offset points", ha="center", fontsize=8.1, fontweight="bold", color=C["teal"])
    ax1.annotate("chunk=128 @ 3.285M:\n4× MoE sweeps -> 176W\n(>120m timeout!)",
                 xy=(3_285_000, 774), xytext=(1_850_000, 1450),
                 fontsize=8.1, fontweight="bold", color=C["crimson"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C["crimson"]),
                 arrowprops=dict(arrowstyle="->", color=C["crimson"], lw=1.2))
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax1.set_xlim(0, 3_450_000)
    ax1.set_ylim(550, 2100)
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_title("(a) Prefill Speed & INK_CHUNK=512 vs 128 Discovery")
    ax1.legend(loc="lower left", fontsize=8.0)
    style_ax(ax1, "both")

    # (b) Decode tok/s
    ax2.plot(toks, dec, "s-", color=C["blue"], lw=2.4, ms=6.2)
    ax2.axvline(3_330_000, color=C["crimson"], linestyle="--", lw=1.4)
    ax2.axhspan(0, 6, color="#F1F5F9", alpha=0.9, label="Human reading speed (~5 tok/s)")
    for idx in [0, 3, 5, 8]:
        dx_pt = -12 if idx == 8 else 0
        ax2.annotate(f"{dec[idx]:.1f}", (toks[idx], dec[idx]), xytext=(dx_pt, 8),
                     textcoords="offset points", ha="center", fontsize=8.1, fontweight="bold", color=C["blue"])
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax2.set_xlim(0, 3_450_000)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("(b) Decode Speed (88.9 -> 14.7 tok/s @ 3.25M)")
    ax2.legend(loc="upper right", fontsize=8.1)
    style_ax(ax2, "both")

    # (c) Wall time
    ax3.plot(toks, wall_m, "D-", color=C["navy"], lw=2.3, ms=6.0, label="INK_CHUNK=512 (PASS)")
    ax3.scatter([3_285_000], [120.0], color=C["crimson"], marker="X", s=95, zorder=6, label="3.285M chunk=128 (120m timeout)")
    ax3.axvline(3_330_000, color=C["crimson"], linestyle="--", lw=1.4)
    ax3.annotate("3.25M PASS\n70.1 min", xy=(3_249_964, 70.1), xytext=(2_200_000, 86),
                 fontsize=8.3, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.2))
    ax3.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax3.set_xlim(0, 3_450_000)
    ax3.set_ylim(0, 132)
    ax3.set_xlabel("Prompt Length (Tokens — 9/9 PASS up to 3.25M)")
    ax3.set_ylabel("Total Wall Time (minutes)")
    ax3.set_title("(c) Wall Time Scaling & 3.285M Chunk=128 Penalty")
    ax3.legend(loc="upper left", fontsize=8.0)
    style_ax(ax3, "both")

    # (d) Physical 45,461 MiB L40S VRAM Anatomy at 3.25M vs 3.285M vs 3.33M OOM
    cats = ["3.25M PASS\n(chunk=512)", "3.285M Alloc OK\n(chunk=128)", "3.33M OOM Cliff\n(chunk=128)"]
    cx = np.arange(len(cats))
    # Derived directly from SPOT_MAX_CONTEXT.md §4A exact numbers (in GiB, usable = 44.395 GiB = 45,461 MiB)
    weights_eng = np.array([16.86, 16.86, 16.86])        # 45461 - 28196 = 17265 MiB = 16.86 GiB
    kv_full = np.array([26.39, 26.67, 27.00])             # 27671 - 650 = 27021 MiB = 26.39 GiB
    sparse_idx = np.array([0.635, 0.641, 0.651])          # 650 / 656 / 666.2 MiB (overflows!)
    batch_scr = np.array([0.253, 0.040, 0.068])           # ~259 MiB @ 512 vs ~41-70 MiB @ 128
    free_live = np.array([0.260, 0.182, 0.000])           # 266 MiB / 186 MiB / OOM

    w = 0.50
    ax4.bar(cx, weights_eng, w, color=C["navy"], label="Model + Engine (16.86 GiB)")
    ax4.bar(cx, kv_full, w, bottom=weights_eng, color=C["emerald"], label="kv_full WHT-KV4 (~26.4–27.0 GiB)")
    ax4.bar(cx, batch_scr, w, bottom=weights_eng + kv_full, color=C["blue"], label="Prefill Scratch (chunk=512 vs 128)")
    ax4.bar(cx[:2], sparse_idx[:2], w, bottom=weights_eng[:2] + kv_full[:2] + batch_scr[:2], color=C["orange"], label="KvPageWht2 Index (~650 MiB)")
    ax4.bar(cx[2:], sparse_idx[2:], w, bottom=weights_eng[2:] + kv_full[2:] + batch_scr[2:],
            color=C["crimson"], hatch="//", edgecolor="#FFFFFF", label="OOM Overflow (666.2 MiB idx)")
    ax4.bar(cx[:2], free_live[:2], w, bottom=weights_eng[:2] + kv_full[:2] + batch_scr[:2] + sparse_idx[:2],
            color="#DCFCE7", edgecolor=C["emerald"], label="Live Free VRAM (266 / 186 MiB)")

    ax4.axhline(44.395, color=C["crimson"], linestyle="--", lw=1.6)
    ax4.text(-0.42, 45.4, "45,461 MiB (44.395 GiB) L40S Usable Wall",
             ha="left", fontsize=7.9, fontweight="bold", color=C["crimson"])

    ax4.text(0, 42.8, "99.41%\n266 MiB free", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#FFFFFF")
    ax4.text(1, 42.8, "99.59%\n186 MiB free", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#FFFFFF")
    ax4.text(2, 46.2, "CUDA OOM!", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C["crimson"])

    ax4.set_xticks(cx)
    ax4.set_xticklabels(cats, fontsize=8.4)
    ax4.set_ylim(0, 51.5)
    ax4.set_ylabel("Physical L40S VRAM (GiB)")
    ax4.set_title("(d) Exact L40S Hardware VRAM Saturation Anatomy")
    ax4.legend(loc="lower left", fontsize=7.1, ncol=2)
    style_ax(ax4, "y")

    fig.subplots_adjust(top=0.88, bottom=0.08, hspace=0.33, wspace=0.22)
    set_header(
        fig,
        "Spot EC2 L40S Incremental NIAH Ladder (64K -> 3.25M PASS -> 3.33M OOM Cliff)",
        "us-west-2a g6e.xlarge (2,040 MHz, Local NVMe) — 9/9 verbatim PASS to 99.41% live VRAM (99.34 GiB FP16 KV equiv.)",
        "data/spot_niah_ladder.csv",
    )
    return save(fig, "15_spot_niah_ladder.png")


# ---------------------------------------------------------------------------
# 16. AWS Unit Pricing Baseline (COST_ANALYSIS.md §1)
# ---------------------------------------------------------------------------
def chart_16_aws_unit_pricing() -> Path:
    rows = load_csv("aws_unit_pricing.csv")
    fig, ax = plt.subplots(figsize=(11.5, 4.9))

    y = np.arange(len(rows))
    base = np.array([flt(r, "base_compute_usd_hr") for r in rows])
    mgmt = np.array([flt(r, "lmi_mgmt_fee_usd_hr") for r in rows])
    ebs = np.array([flt(r, "ebs_gp3_usd_hr") for r in rows])
    ipv4 = np.array([flt(r, "public_ipv4_usd_hr") for r in rows])
    eff = np.array([flt(r, "effective_usd_hr") for r in rows])

    ax.barh(y, base, color=C["navy"], height=0.56, label="Base EC2 / Spot Compute ($/hr)")
    ax.barh(y, mgmt, left=base, color=C["orange"], height=0.56, label="Lambda LMI 9.75% GPU Mgmt Fee")
    ax.barh(y, ebs + ipv4, left=base + mgmt, color=C["teal"], height=0.56, label="EC2 100G gp3 EBS + Public IPv4 (+$0.016/hr)")

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([r["tier"] for r in rows], fontsize=9.2)
    ax.set_xlim(0, 2.75)
    ax.set_xlabel("Effective Hourly Compute Cost (USD / hour)")
    style_ax(ax, "x")

    for yi, e, r in zip(y, eff, rows):
        ax.text(e + 0.03, yi, f"${e:.4f}/hr  (${flt(r, 'effective_usd_min'):.4f}/min)",
                va="center", ha="left", fontsize=8.6, fontweight="bold",
                color=C["emerald"] if yi == 0 else C["text"])

    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=3, fontsize=8.0)
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.25, right=0.97)
    set_header(
        fig,
        "Verified AWS g6e.xlarge (NVIDIA L40S) Effective Hourly Rate Breakdown",
        "November 2026 AWS Pricing API & live Spot history — Lambda has no GB-sec/EBS/IPv4 fees; 1-Yr CSP undercuts all Spot AZs",
        "data/aws_unit_pricing.csv",
    )
    return save(fig, "16_aws_unit_pricing.png")


# ---------------------------------------------------------------------------
# 17. AWS Lambda Per-Query Cost 64K -> 3.25M (COST_ANALYSIS.md §2.1)
# ---------------------------------------------------------------------------
def chart_17_cost_lambda_per_query() -> Path:
    rows = load_csv("cost_lambda_per_query.csv")
    toks = np.array([flt(r, "prompt_tokens") for r in rows])
    warm = np.array([flt(r, "warm_compute_usd") for r in rows])
    cold = np.array([flt(r, "cold_plus_5m_idle_usd") for r in rows])
    per_m = np.array([flt(r, "usd_per_1m_input") for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Per-query warm vs isolated cold + 5m idle
    ax1.plot(toks, warm, "o-", color=C["orange"], lw=2.5, ms=6.2, label="Warm Marginal Compute ($/query)")
    ax1.plot(toks, cold, "s--", color=C["navy"], lw=2.1, ms=5.8, label="Isolated Cold Boot + 5m Idle (+$0.2115)")
    ax1.fill_between(toks, warm, cold, color="#FFEDD5", alpha=0.55, label="Fixed Cold + Idle Overhead")

    ax1.annotate("64K: $0.017 warm\nvs $0.229 cold (13.3×)",
                 xy=(toks[0], cold[0]), xytext=(550_000, 0.14),
                 fontsize=8.2, fontweight="bold", color=C["navy"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=C["navy"]),
                 arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.1))
    ax1.annotate("3.25M: $2.10 warm\nvs $2.31 cold (+10%)",
                 xy=(toks[-1], warm[-1]), xytext=(1_700_000, 1.72),
                 fontsize=8.3, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.2))

    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax1.set_ylim(0, 2.78)
    ax1.set_xlabel("Prompt Length (Tokens)")
    ax1.set_ylabel("Cost per Query (USD)")
    ax1.set_title("Per-Query Cost: Warm Marginal vs. Isolated Cold Session")
    ax1.legend(loc="upper left", fontsize=8.0)
    style_ax(ax1, "both")

    # Right: Effective $/1M input tokens vs Commercial API band
    ax2.axhspan(2.0, 10.0, color="#FEE2E2", alpha=0.55, label="Commercial Frontier API Long-Context ($2–$10+/1M)")
    ax2.axhline(2.0, color=C["crimson"], linestyle="--", lw=1.2)
    ax2.plot(toks, per_m, "D-", color=C["emerald"], lw=2.6, ms=6.5, label="inky-lambda LMI-GPU ($/1M input tok)")

    for idx in [0, 6, 9, 11]:
        ax2.annotate(f"${per_m[idx]:.3f}", (toks[idx], per_m[idx]), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=C["emerald"])

    # Shade timeout modes subtly
    ax2.axvline(1_150_045, color=C["slate"], linestyle=":", lw=1.0)
    ax2.axvline(1_919_995, color=C["blue"], linestyle=":", lw=1.0)
    ax2.text(550_000, 1.55, "15m Sync", ha="center", fontsize=7.9, color=C["slate"], fontweight="bold")
    ax2.text(1_530_000, 1.55, "30m Sync", ha="center", fontsize=7.9, color=C["blue"], fontweight="bold")
    ax2.text(2_600_000, 1.55, "90m Async", ha="center", fontsize=7.9, color=C["purple"], fontweight="bold")

    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax2.set_ylim(0, 3.2)
    ax2.set_xlabel("Prompt Length (Tokens)")
    ax2.set_ylabel("Effective Cost per 1M Input Tokens (USD)")
    ax2.set_title("$/1M Input Tokens: 3×–15× Below Commercial Frontier APIs")
    ax2.legend(loc="upper left", fontsize=8.0)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.25)
    set_header(
        fig,
        "AWS Lambda Managed Instances GPU Per-Query Economics (64K -> 3.25M)",
        "g6e.xlarge L40S ($2.0424/hr = $0.000567/s) — S3 + SQS + VPC Gateway overhead < $0.00001 per job",
        "data/cost_lambda_per_query.csv",
    )
    return save(fig, "17_cost_lambda_per_query.png")


# ---------------------------------------------------------------------------
# 18. Spot EC2 vs AWS Lambda Marginal Cost (COST_ANALYSIS.md §2.2)
# ---------------------------------------------------------------------------
def chart_18_cost_spot_vs_lambda() -> Path:
    rows = load_csv("cost_spot_vs_lambda.csv")
    toks = np.array([flt(r, "prompt_tokens_spot") for r in rows])
    e1 = np.array([flt(r, "spot_e1_usd") for r in rows])
    e2 = np.array([flt(r, "spot_e2_usd") for r in rows])
    w2 = np.array([flt(r, "spot_w2_usd") for r in rows])

    lam_pts = [(flt(r, "prompt_tokens_spot"), flt(r, "lambda_usd"), flt(r, "lambda_per_1m"))
               for r in rows if flt(r, "lambda_usd") is not None]
    lt = [p[0] for p in lam_pts]
    lc = [p[1] for p in lam_pts]
    lm = [p[2] for p in lam_pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: $/query
    ax1.plot(toks, w2, "s--", color=C["crimson"], lw=2.0, ms=5.8, label="Spot us-west-2a ($1.877/hr @ 2040 MHz)")
    ax1.plot(lt, lc, "o-", color=C["orange"], lw=2.7, ms=6.8, label="AWS Lambda LMI ($2.042/hr @ 2520 MHz)")
    ax1.plot(toks, e2, "^:", color=C["blue"], lw=1.8, ms=5.5, label="Spot us-east-2 ($1.691/hr @ 2040 MHz)")
    ax1.plot(toks, e1, "v-", color=C["teal"], lw=2.2, ms=6.0, label="Spot us-east-1d Low ($1.581/hr @ 2040 MHz)")

    ax1.annotate("Clock-Speed Paradox @ 3.25M:\nLambda ($2.10) BEATS\nus-west-2a Spot ($2.19)!",
                 xy=(3_249_964, 2.1024), xytext=(1_050_000, 1.48),
                 fontsize=8.2, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.3))

    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax1.set_ylim(0, 2.68)
    ax1.set_xlabel("Prompt Length (Tokens)")
    ax1.set_ylabel("Warm Marginal Compute Cost ($/Query)")
    ax1.set_title("Per-Query Marginal Cost: Spot AZs vs. AWS Lambda")
    ax1.legend(loc="upper left", fontsize=7.9)
    style_ax(ax1, "both")

    # Right: $/1M input tokens
    ax2.plot(toks, [flt(r, "spot_w2_per_1m") for r in rows], "s--", color=C["crimson"], lw=2.0, ms=5.8, label="Spot us-west-2a ($/1M)")
    ax2.plot(lt, lm, "o-", color=C["orange"], lw=2.7, ms=6.8, label="AWS Lambda LMI ($/1M)")
    ax2.plot(toks, [flt(r, "spot_e1_per_1m") for r in rows], "v-", color=C["teal"], lw=2.2, ms=6.0, label="Spot us-east-1d Low ($/1M)")
    ax2.fill_between(lt, [flt(r, "spot_e1_per_1m") for r in rows if flt(r, "lambda_usd") is not None], lm,
                     color="#CCFBF1", alpha=0.45, label="Only 11%–13.5% gap to lowest Spot AZ")

    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax2.set_ylim(0.20, 0.76)
    ax2.set_xlabel("Prompt Length (Tokens)")
    ax2.set_ylabel("Marginal Cost per 1M Input Tokens (USD)")
    ax2.set_title("Effective $/1M Input Tokens Across All Context Tiers")
    ax2.legend(loc="upper left", fontsize=8.0)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.25)
    set_header(
        fig,
        "Spot EC2 vs. AWS Lambda LMI-GPU Marginal Cost Across Context Sizes",
        "Lambda's +13.5% higher sustained L40S clock (2,520 vs 2,040 MHz) offsets its 9.75% fee & beats us-west-2a Spot by 4.2%",
        "data/cost_spot_vs_lambda.csv",
    )
    return save(fig, "18_cost_spot_vs_lambda.png")


# ---------------------------------------------------------------------------
# 19. Short & .ikv SharedPrefix Batched Cost (COST_ANALYSIS.md §2.3)
# ---------------------------------------------------------------------------
def chart_19_cost_ikv_batched() -> Path:
    rows = load_csv("cost_ikv_batched.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    y = np.arange(len(rows))
    h = 0.36
    lam_req = [flt(r, "lambda_per_req_usd") * 1000 for r in rows]  # millidollars (0.1c)
    spt_req = [flt(r, "spot_e1_per_req_usd") * 1000 for r in rows]

    b1 = ax1.barh(y - h / 2, lam_req, h, color=C["orange"], label="AWS Lambda LMI ($2.042/hr)")
    b2 = ax1.barh(y + h / 2, spt_req, h, color=C["teal"], label="Spot us-east-1d ($1.581/hr)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.12, 35)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["workload"] for r in rows], fontsize=8.8)
    ax1.set_xlabel("Cost per Request (millidollars = $0.001, Log Scale)")
    ax1.set_title("Per-Request Cost: 20.3× Cheaper via 8-Way .ikv")
    style_ax(ax1, "x")

    for yi, lv in zip(y, lam_req):
        tag = f"${lv/1000:.5f}"
        if yi == 1:
            tag += "  (6.7× cheaper)"
        elif yi == 3:
            tag += "  (20.3× cheaper!)"
        ax1.text(lv * 1.15, yi - h / 2, tag, va="center", ha="left", fontsize=8.0, fontweight="bold", color=C["orange"])
    ax1.legend(loc="lower right", fontsize=8.0)

    # Right: $/1M output tokens
    lam_out = [flt(r, "lambda_usd_per_1m_out") for r in rows]
    spt_out = [flt(r, "spot_e1_usd_per_1m_out") for r in rows]
    ax2.barh(y - h / 2, lam_out, h, color=C["orange"], label="AWS Lambda LMI")
    ax2.barh(y + h / 2, spt_out, h, color=C["teal"], label="Spot us-east-1d")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 120)
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in rows])
    ax2.set_xlabel("Cost per 1M Output Tokens (USD, Log Scale)")
    ax2.set_title("$/1M Output Tokens ($38.96 Raw -> $2.73 Batched .ikv)")
    style_ax(ax2, "x")

    for yi, lo, so in zip(y, lam_out, spt_out):
        ax2.text(lo * 1.12, yi - h / 2, f"${lo:.2f}/M", va="center", ha="left", fontsize=8.1, fontweight="bold", color=C["orange"])
        ax2.text(so * 1.12, yi + h / 2, f"${so:.2f}/M", va="center", ha="left", fontsize=7.9, color=C["teal"])
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.19, wspace=0.10)
    set_header(
        fig,
        "Economic Impact of Zero-Prefill .ikv Cartridges & 8-Way Continuous Batching",
        "25K codebase query drops from $0.00709/req (Raw) to $0.00106 (1-Way .ikv) and $0.00035 (8-Way SharedPrefix)",
        "data/cost_ikv_batched.csv",
    )
    return save(fig, "19_cost_ikv_batched.png")


# ---------------------------------------------------------------------------
# 20. Fixed Idle Overhead & Avoided AWS Cost Traps (COST_ANALYSIS.md §3.1 & §3.2)
# ---------------------------------------------------------------------------
def chart_20_cost_infra_and_traps() -> Path:
    rows = load_csv("cost_infra_and_traps.csv")
    fixed = [r for r in rows if r["category"] == "Fixed Idle" and flt(r, "monthly_fixed_usd") > 0]
    var = [r for r in rows if r["category"] == "Variable Transfer"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Left: Monthly Fixed Overhead
    y1 = np.arange(len(fixed))
    v1 = [flt(r, "monthly_fixed_usd") for r in fixed]
    c1 = [C["crimson"] if r["status"] == "Avoided Trap" else (C["emerald"] if "Total" in r["item"] else C["teal"]) for r in fixed]
    ax1.barh(y1, v1, color=c1, height=0.58)
    ax1.set_xscale("log")
    ax1.set_xlim(0.002, 550)
    ax1.invert_yaxis()
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r["item"] for r in fixed], fontsize=8.4)
    ax1.set_xlabel("Monthly Fixed Cost (USD / month, Log Scale)")
    ax1.set_title("Idle Monthly Cost: $0.41/mo vs Avoided VPC Traps")
    style_ax(ax1, "x")
    for yi, v, col in zip(y1, v1, c1):
        ax1.text(v * 1.18, yi, f"${v:.3f}/mo" if v < 1 else f"${v:.2f}/mo",
                 va="center", ha="left", fontsize=8.1, fontweight="bold", color=col)

    # Right: Variable Transfer per Event
    y2 = np.arange(len(var))
    v2 = [flt(r, "per_event_usd") for r in var]
    c2 = [C["crimson"] if r["status"] == "Avoided Trap" else C["emerald"] for r in var]
    ax2.barh(y2, v2, color=c2, height=0.58)
    ax2.set_xscale("log")
    ax2.set_xlim(5e-7, 16.0)
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["item"].replace("Avoided: ", "Avoided:\n") for r in var], fontsize=8.2)
    ax2.set_xlabel("Cost per Event (USD, Log Scale)")
    ax2.set_title("Per-Event Transfer: 3,750× Cheaper via S3 Gateway")
    style_ax(ax2, "x")
    for yi, v, col in zip(y2, v2, c2):
        lbl = f"${v:.7f}" if v < 0.0001 else (f"${v:.5f}" if v < 0.01 else f"${v:.3f}")
        ax2.text(v * 1.28, yi, lbl, va="center", ha="left", fontsize=8.1, fontweight="bold", color=col)

    handles = [Patch(facecolor=C["emerald"], label="inky-lambda Zero-NAT Actual"),
               Patch(facecolor=C["crimson"], label="AWS Cost Trap Avoided")]
    ax2.legend(handles=handles, loc="upper right", fontsize=8.0)

    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.22, wspace=0.64)
    set_header(
        fig,
        "S3, SQS, ECR & Networking Overhead vs. AWS Cost Traps Avoided",
        "Same-region S3 VPC Gateway Endpoint keeps Scale-to-Zero idle at $0.41/mo and variable non-GPU costs under 0.01%",
        "data/cost_infra_and_traps.csv",
    )
    return save(fig, "20_cost_infra_and_traps.png")


# ---------------------------------------------------------------------------
# 21. Monthly TCO Comparison & Continuous Break-Even (COST_ANALYSIS.md §4)
# ---------------------------------------------------------------------------
def chart_21_cost_monthly_tco() -> Path:
    rows = load_csv("cost_monthly_tco.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left: Grouped bars across 5 production profiles
    x = np.arange(len(rows))
    w = 0.21
    lod = [flt(r, "lambda_od_usd_mo") for r in rows]
    lcsp = [flt(r, "lambda_csp_usd_mo") for r in rows]
    se1 = [flt(r, "spot_e1_247_usd_mo") for r in rows]
    sw2 = [flt(r, "spot_w2_247_usd_mo") for r in rows]

    ax1.bar(x - 1.5 * w, lod, w, color=C["orange"], label="Lambda LMI Scale-to-Zero (OD)")
    ax1.bar(x - 0.5 * w, lcsp, w, color=C["emerald"], label="Lambda LMI Scale-to-Zero (1-Yr CSP)")
    ax1.bar(x + 0.5 * w, se1, w, color=C["teal"], label="24/7 Always-On Spot (us-east-1d)")
    ax1.bar(x + 1.5 * w, sw2, w, color=C["slate"], label="24/7 Spot us-west-2a / OD EC2")

    for xi, v, s in zip(x, lod, [flt(r, "savings_od_vs_spot_e1_pct") for r in rows]):
        lbl = f"${v:,.0f}" if v >= 100 else f"${v:.2f}"
        ax1.text(xi - 1.5 * w, v + 24, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C["orange"])
        if s > 5:
            ax1.text(xi - 1.0 * w, max(v, 150) + 120, f"-{s:.0f}%", ha="center", va="bottom",
                     fontsize=8.0, fontweight="bold", color=C["emerald"],
                     bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec=C["emerald"], lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels([r["profile"].replace(" (", "\n(") for r in rows], fontsize=7.8)
    ax1.set_ylim(0, 1720)
    ax1.set_ylabel("Monthly Total Cost of Ownership (USD / 30 days)")
    ax1.set_title("Monthly TCO Across 5 Production Traffic Profiles")
    ax1.legend(loc="upper left", fontsize=7.7)
    style_ax(ax1, "y")

    # Right: Continuous Utilization Break-Even (0% -> 100%)
    u = np.linspace(0, 100, 201)
    hrs = u / 100.0 * 720.0
    y_lam_od = 0.412 + hrs * 2.0424475
    y_lam_csp = 0.412 + hrs * 1.4841475
    y_spot_e1 = np.full_like(u, 1138.98)
    y_spot_w2 = np.full_like(u, 1351.81)

    ax2.plot(u, y_lam_od, "-", color=C["orange"], lw=2.6, label="Lambda LMI Scale-to-Zero (OD)")
    ax2.plot(u, y_lam_csp, "-", color=C["emerald"], lw=2.5, label="Lambda LMI (1-Yr CSP ~30%)")
    ax2.plot(u, y_spot_e1, "--", color=C["teal"], lw=2.1, label="24/7 Best Spot us-east-1d ($1,139)")
    ax2.plot(u, y_spot_w2, ":", color=C["slate"], lw=2.0, label="24/7 Spot us-west-2a / OD ($1,352)")

    # Break-even markers
    ax2.scatter([77.4, 91.9], [1138.98, 1351.81], color=[C["teal"], C["slate"]], s=72, zorder=6, edgecolors="#FFFFFF")
    ax2.annotate("77.4% util\n(18.6 hr/day)", xy=(77.4, 1138.98), xytext=(44, 1210),
                 fontsize=8.2, fontweight="bold", color=C["teal"],
                 bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec=C["teal"]),
                 arrowprops=dict(arrowstyle="->", color=C["teal"], lw=1.2))
    ax2.annotate("91.9% util\n(22.1 hr/day)", xy=(91.9, 1351.81), xytext=(62, 1500),
                 fontsize=8.2, fontweight="bold", color=C["slate"],
                 bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec=C["slate"]),
                 arrowprops=dict(arrowstyle="->", color=C["slate"], lw=1.2))
    ax2.text(58, 430, "1-Yr CSP Lambda beats\n24/7 Spot at ALL 0–100%!",
             fontsize=8.1, fontweight="bold", color=C["emerald"], ha="center",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C["emerald"]))

    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 1680)
    ax2.set_xlabel("Monthly GPU Utilization (% of 720 hrs/mo)")
    ax2.set_ylabel("Monthly Cost (USD)")
    ax2.set_title("Exact Utilization Break-Even Thresholds")
    ax2.legend(loc="lower right", fontsize=7.6)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.15, wspace=0.24)
    set_header(
        fig,
        "Monthly TCO & Utilization Break-Even: Scale-to-Zero Lambda vs. 24/7 Spot EC2",
        "30-day model (720 hrs) — Lambda saves 67%–99.4% below 77% utilization; 1-Yr CSP beats Spot everywhere with 0 interruptions",
        "data/cost_monthly_tco.csv",
    )
    return save(fig, "21_cost_monthly_tco.png")


# ---------------------------------------------------------------------------
# 22. Deployment Decision Matrix (COST_ANALYSIS.md §5)
# ---------------------------------------------------------------------------
def chart_22_cost_decision_matrix() -> Path:
    rows = load_csv("cost_decision_matrix.csv")
    fig, ax = plt.subplots(figsize=(12.2, 5.8))

    # Draw clean 2D decision zones: X = Monthly Utilization (%), Y = Session Duration (s, log)
    # Background zones
    ax.axvspan(0, 77.4, ymin=0, ymax=1, color="#FFF7ED", alpha=0.45)
    ax.axvspan(77.4, 100, ymin=0, ymax=1, color="#F0FDFA", alpha=0.55)
    ax.axvline(77.4, color=C["teal"], linestyle="--", lw=1.6)
    ax.axhline(1800, color=C["blue"], linestyle=":", lw=1.3)
    ax.axhline(5400, color=C["crimson"], linestyle="--", lw=1.4)

    ax.text(38.7, 29500, "SCALE-TO-ZERO LAMBDA ZONE (<77.4% Util)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=C["orange"])
    ax.text(88.7, 29500, "24/7 ZONE\n(>77.4% Util)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=C["teal"])
    ax.text(1.5, 1380, "30m Sync Cap (1,800s -> 1.92M tok)", fontsize=7.9, color=C["blue"], fontweight="bold")
    ax.text(76.2, 6050, "90m Async Cap (5,400s -> 3.25M tok)", ha="right", fontsize=7.9, color=C["crimson"], fontweight="bold")

    box_specs = [
        (38, 130, 62, 1.0, C["orange"], "#FFFFFF", "1. Bursty / Business-Hours Sync (<=1.92M)\nAWS Lambda LMI (30m Sync)  |  Saves 67%–99.4%"),
        (38, 3100, 62, 1.0, C["purple"], "#FFFFFF", "2. Ultra-Long Batch (1.92M–3.25M)\nAWS Lambda LMI (90m Async + prompt_s3 + SQS)"),
        (38, 4.8, 70, 1.0, C["emerald"], "#ECFDF5", "3. Repeated Static Corpus (25K–2M): AWS Lambda LMI + .ikv (INKY_IKV_S3)\n123 ms TTFT  |  $0.00035/req (8-way)  |  20×–130× cheaper than raw prefill"),
        (89, 2700, 20, 1.0, C["teal"], "#FFFFFF", "4. 24/7 No-CSP\nSpot EC2 NVMe\n(-$200–$332/mo)"),
        (89, 130, 20, 1.0, C["navy"], "#EFF6FF", "5. 24/7 SLA\nLambda 1-Yr CSP\n($1,069/mo < Spot)"),
        (22, 12800, 26, 1.0, C["slate"], "#F8FAFC", "6. Offline .ikv Pack & SSH Profiling:\nEphemeral Spot EC2 (launch.sh)"),
    ]

    for cx, cy, _w, _h, ec, fc, txt in box_specs:
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=8.1, fontweight="bold", color=ec,
                bbox=dict(boxstyle="round,pad=0.42", fc=fc, ec=ec, lw=1.5, alpha=0.96), zorder=5)

    ax.set_xlim(0, 100)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 48000)
    ax.set_yticks([1, 10, 60, 600, 1800, 5400, 14400])
    ax.set_yticklabels(["1s", "10s", "1 min", "10 min", "30 min", "90 min", "4 hr"])
    ax.set_xlabel("Monthly GPU Utilization (% of 720 hrs/mo)")
    ax.set_ylabel("Single-Request / Session Duration (Log Scale)")
    style_ax(ax, "none")

    fig.subplots_adjust(top=0.84, bottom=0.12)
    set_header(
        fig,
        "Production Deployment Decision Map: AWS Lambda LMI-GPU vs. Spot EC2",
        "Choosing the optimal target by monthly utilization, request duration, and static-corpus reuse (.ikv)",
        "data/cost_decision_matrix.csv",
    )
    return save(fig, "22_cost_decision_matrix.png")


# ---------------------------------------------------------------------------
# 23. NIAH Real-World Workload Mapping (NIAH_METHODOLOGY.md §4)
# ---------------------------------------------------------------------------
def chart_23_niah_workload_mapping() -> Path:
    rows = load_csv("niah_workload_mapping.csv")
    fig, ax = plt.subplots(figsize=(12.6, 5.4))

    y = np.arange(len(rows))
    lo = [flt(r, "sharp_tok_min") for r in rows]
    hi = [flt(r, "sharp_tok_max") for r in rows]
    cols = [C["emerald"], C["teal"], C["blue"], C["amber"], C["crimson"]]

    # Shade fit regions
    ax.axvspan(60, 8192, color="#ECFDF5", alpha=0.55)
    ax.axvspan(8192, 16384, color="#FEF3C7", alpha=0.45)
    ax.axvspan(16384, 5_000_000, color="#FEF2F2", alpha=0.45)

    ax.axvline(8192, color=C["emerald"], linestyle="--", lw=2.0)
    ax.text(8192 * 0.90, -0.58, "Default top_k=64\n(8,192 sharp tok/step)", ha="right", va="bottom",
            fontsize=8.3, fontweight="bold", color=C["emerald"])
    ax.axvline(16384, color=C["amber"], linestyle=":", lw=1.8)
    ax.text(16384 * 1.12, -0.58, "Raised top_k=128\n(16,384 tok/step)", ha="left", va="bottom",
            fontsize=8.3, fontweight="bold", color=C["amber"])

    for yi, l, h, col, r in zip(y, lo, hi, cols, rows):
        ax.hlines(yi, l, h, color=col, lw=7.0, alpha=0.85, zorder=4)
        ax.scatter([l, h], [yi, yi], color=col, s=85, edgecolors="#FFFFFF", lw=1.0, zorder=5)
        lbl = f"{int(l):,}–{int(h):,} tok  ({r['fit_category']})"
        if h < 100000:
            ax.text(h * 1.25, yi, lbl, va="center", ha="left", fontsize=8.4, fontweight="bold", color=col)
        else:
            ax.text(l * 0.78, yi, lbl, va="center", ha="right", fontsize=8.4, fontweight="bold", color=col)

    ax.set_xscale("log")
    ax.set_xlim(60, 5_500_000)
    ax.set_ylim(-0.75, len(rows) - 0.35)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([r["workload"] for r in rows], fontsize=9.1)
    ax.set_xlabel("Distinct Sharp Far Tokens Needed per Generation Step (Log Scale)")
    style_ax(ax, "x")

    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.28, right=0.97)
    set_header(
        fig,
        "Real-World Long-Context Workload Demand vs. KvPageWht2 Attention Budget",
        "Each decode step dynamically re-routes top_k=64 pages (8,192 sharp tok/head) + 1,024 local window + background centroids",
        "data/niah_workload_mapping.csv",
    )
    return save(fig, "23_niah_workload_mapping.png")


# ---------------------------------------------------------------------------
# 24. Review Findings Audit Summary (REVIEW_FINDINGS.md)
# ---------------------------------------------------------------------------
def chart_24_review_findings() -> Path:
    rows = load_csv("review_findings.csv")
    areas = ["Sparse & CUDA Core", "Deploy & Ops Scripts", ".ikv & Cartridge Loader", "HTTP & JSON Security"]
    sevs = ["High", "Medium", "Low"]
    sev_cols = {"High": C["crimson"], "Medium": C["amber"], "Low": C["blue"]}

    counts = {s: [sum(1 for r in rows if r["area_group"] == a and r["severity"] == s) for a in areas] for s in sevs}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.5, 1.0]})

    y = np.arange(len(areas))
    left = np.zeros(len(areas))
    for s in sevs:
        vals = np.array(counts[s])
        ax1.barh(y, vals, left=left, color=sev_cols[s], height=0.55, label=f"{s} Severity ({int(vals.sum())})")
        for yi, v, l in zip(y, vals, left):
            if v > 0:
                ax1.text(l + v / 2, yi, str(int(v)), ha="center", va="center",
                         fontsize=9.2, fontweight="bold", color="#FFFFFF")
        left += vals

    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(areas, fontsize=9.1)
    ax1.set_xlim(0, 6.2)
    ax1.set_xlabel("Number of Findings (All 14/14 Resolved in ba6b101 + d67bac9)")
    ax1.set_title("Audit Findings by Subsystem & Severity")
    ax1.legend(loc="lower right", fontsize=8.3)
    style_ax(ax1, "x")

    # Right: Status breakdown (Reproduced / Traced / Plausible) -> Resolved
    tot_sevs = [sum(counts[s]) for s in sevs]
    sx = np.arange(len(sevs))
    bars = ax2.bar(sx, tot_sevs, width=0.52, color=[sev_cols[s] for s in sevs])
    for rect, v in zip(bars, tot_sevs):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.25, f"{v} / {v}\nFixed",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C["emerald"])
    ax2.set_xticks(sx)
    ax2.set_xticklabels(sevs)
    ax2.set_ylim(0, 10.2)
    ax2.set_ylabel("Finding Count")
    ax2.set_title("Resolution Status (14/14 Closed)")
    style_ax(ax2, "y")

    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.21, wspace=0.28)
    set_header(
        fig,
        "Independent Code Review Audit Summary (R2-01 through R2-14)",
        "Pre-3.25M audit at commit 22d717a — all 2 High, 4 Medium, and 8 Low findings resolved in ba6b101 & d67bac9",
        "data/review_findings.csv",
    )
    return save(fig, "24_review_findings.png")


# ===========================================================================
# CROSS-BENCHMARK SYNTHESIS CHARTS (Featured in EXECUTIVE_SUMMARY.md)
# ===========================================================================

# ---------------------------------------------------------------------------
# XREF 01. Lambda (2,520 MHz) vs Spot EC2 (2,040 MHz) — Unified 64K->3.25M + Clock-Speed Cost Paradox
# ---------------------------------------------------------------------------
def xref_01_lambda_vs_spot_clock_paradox() -> Path:
    lam_all = [r for r in load_csv("lambda_niah_ladder.csv") if r["is_canonical_12"] == "true"]
    spt_all = [r for r in load_csv("spot_niah_ladder.csv") if r["status"] == "PASS"]
    cost_rows = load_csv("cost_spot_vs_lambda.csv")

    lt = np.array([flt(r, "prompt_tokens") for r in lam_all])
    st = np.array([flt(r, "prompt_tokens") for r in spt_all])

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.8, 8.8))

    # (a) Prefill overlay
    ax1.plot(lt, [flt(r, "prefill_toks") for r in lam_all], "o-", color=C["orange"], lw=2.5, ms=6, label="AWS Lambda LMI (2,520 MHz)")
    ax1.plot(st, [flt(r, "prefill_toks") for r in spt_all], "s--", color=C["teal"], lw=2.3, ms=6, label="Spot EC2 L40S (2,040 MHz)")
    ax1.annotate("+13.5% faster\n(879 vs 774 tok/s)", xy=(3_249_964, 878.6), xytext=(1_900_000, 1450),
                 fontsize=8.3, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.2))
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax1.set_ylim(550, 2350)
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_title("(a) Prefill Throughput: +13.5% to +17.3% Lambda Advantage")
    ax1.legend(loc="upper right", fontsize=8.2)
    style_ax(ax1, "both")

    # (b) Decode overlay
    ax2.plot(lt, [flt(r, "decode_toks") for r in lam_all], "o-", color=C["orange"], lw=2.5, ms=6, label="AWS Lambda LMI (2,520 MHz)")
    ax2.plot(st, [flt(r, "decode_toks") for r in spt_all], "s--", color=C["teal"], lw=2.3, ms=6, label="Spot EC2 L40S (2,040 MHz)")
    ax2.annotate("+17.9% faster\n(17.4 vs 14.7 tok/s)", xy=(3_249_964, 17.37), xytext=(1_850_000, 52),
                 fontsize=8.3, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.2))
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("(b) Decode Throughput: Sustained Boost Across 3.25M")
    ax2.legend(loc="upper right", fontsize=8.2)
    style_ax(ax2, "both")

    # (c) Wall time comparison
    ax3.plot(lt, [flt(r, "wall_s") / 60 for r in lam_all], "o-", color=C["orange"], lw=2.5, ms=6, label="AWS Lambda LMI (61.8m @ 3.25M)")
    ax3.plot(st, [flt(r, "wall_s") / 60 for r in spt_all], "s--", color=C["teal"], lw=2.3, ms=6, label="Spot EC2 L40S (70.1m @ 3.25M)")
    ax3.annotate("-8.3 min faster\non Serverless Lambda!", xy=(3_249_964, 61.76), xytext=(1_450_000, 55),
                 fontsize=8.4, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.2))
    ax3.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax3.set_ylim(0, 80)
    ax3.set_xlabel("Prompt Length (Tokens)")
    ax3.set_ylabel("Total Execution Wall Time (minutes)")
    ax3.set_title("(c) End-to-End Job Wall Time (Both Hit Exact 3.25M Wall)")
    ax3.legend(loc="upper left", fontsize=8.1)
    style_ax(ax3, "both")

    # (d) Cost Paradox
    ct = np.array([flt(r, "prompt_tokens_spot") for r in cost_rows])
    ax4.plot(ct, [flt(r, "spot_w2_usd") for r in cost_rows], "s--", color=C["crimson"], lw=2.0, ms=5.8, label="Spot us-west-2a ($1.877/hr @ 2040 MHz)")
    lam_c = [(flt(r, "prompt_tokens_spot"), flt(r, "lambda_usd")) for r in cost_rows if flt(r, "lambda_usd") is not None]
    ax4.plot([p[0] for p in lam_c], [p[1] for p in lam_c], "o-", color=C["orange"], lw=2.6, ms=6.5, label="AWS Lambda LMI ($2.042/hr @ 2520 MHz)")
    ax4.plot(ct, [flt(r, "spot_e1_usd") for r in cost_rows], "v-", color=C["teal"], lw=2.1, ms=6.0, label="Spot us-east-1d ($1.581/hr @ 2040 MHz)")
    ax4.annotate("4.2% cheaper than us-west-2a Spot\n($2.10 vs $2.19) despite +9.75% fee!",
                 xy=(3_249_964, 2.1024), xytext=(750_000, 1.72),
                 fontsize=8.1, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.24", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.2))
    ax4.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax4.set_ylim(0, 2.45)
    ax4.set_xlabel("Prompt Length (Tokens)")
    ax4.set_ylabel("Warm Marginal Compute Cost ($/Query)")
    ax4.set_title("(d) The Clock-Speed Cost Paradox (Performance Erases Fee)")
    ax4.legend(loc="upper left", fontsize=7.8)
    style_ax(ax4, "both")

    fig.subplots_adjust(top=0.88, bottom=0.08, hspace=0.33, wspace=0.22)
    set_header(
        fig,
        "Cross-Ref #1: Lambda LMI (2,520 MHz) vs. Spot EC2 (2,040 MHz) & Cost Paradox",
        "Unified 64K -> 3.25M overlay across LAMBDA_MAX_CONTEXT.md, SPOT_MAX_CONTEXT.md & COST_ANALYSIS.md",
        "data/lambda_niah_ladder.csv + spot_niah_ladder.csv + cost_spot_vs_lambda.csv",
    )
    return save(fig, "xref_01_lambda_vs_spot_clock_paradox.png")


# ---------------------------------------------------------------------------
# XREF 02. Linear O(N/P) Scaling Laws: ms/tok for Prefill & Decode (Dense vs Sparse)
# ---------------------------------------------------------------------------
def xref_02_linear_scaling_laws() -> Path:
    lam = [r for r in load_csv("lambda_niah_ladder.csv") if r["is_canonical_12"] == "true"]
    spt = [r for r in load_csv("spot_niah_ladder.csv") if r["status"] == "PASS"]
    sp512 = load_csv("ec2_sparse_32k_512k.csv")
    dense = [r for r in sp512 if "Dense" in r["mode"]]

    lt = np.array([flt(r, "prompt_tokens") / 1e6 for r in lam])
    l_pf_ms = 1000.0 / np.array([flt(r, "prefill_toks") for r in lam])
    l_dc_ms = 1000.0 / np.array([flt(r, "decode_toks") for r in lam])

    st = np.array([flt(r, "prompt_tokens") / 1e6 for r in spt])
    s_pf_ms = 1000.0 / np.array([flt(r, "prefill_toks") for r in spt])
    s_dc_ms = 1000.0 / np.array([flt(r, "decode_toks") for r in spt])

    dt = np.array([flt(r, "prompt_tokens") / 1e6 for r in dense])
    d_pf_ms = 1000.0 / np.array([flt(r, "prefill_toks") for r in dense])
    d_dc_ms = 1000.0 / np.array([flt(r, "decode_toks") for r in dense])

    # Linear regression slopes
    m_lp, b_lp = np.polyfit(lt, l_pf_ms, 1)
    m_sp, b_sp = np.polyfit(st, s_pf_ms, 1)
    m_ld, b_ld = np.polyfit(lt, l_dc_ms, 1)
    m_sd, b_sd = np.polyfit(st, s_dc_ms, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4))

    # Left: Prefill ms/tok
    ax1.scatter(lt, l_pf_ms, color=C["orange"], s=56, zorder=4, label=f"Lambda Sparse (+{m_lp:.3f} ms/tok per 1M)")
    ax1.plot(lt, m_lp * lt + b_lp, "-", color=C["orange"], lw=2.0, alpha=0.85)
    ax1.scatter(st, s_pf_ms, color=C["teal"], marker="s", s=54, zorder=4, label=f"Spot Sparse (+{m_sp:.3f} ms/tok per 1M)")
    ax1.plot(st, m_sp * st + b_sp, "--", color=C["teal"], lw=2.0, alpha=0.85)
    ax1.plot(dt, d_pf_ms, "^-", color=C["crimson"], lw=2.4, ms=7.5, label="Spot Dense WHT-KV4 (Quadratic O(N²))")

    # Show 128K dense latency parity with ~1.4M sparse!
    ax1.axhline(d_pf_ms[-1], color=C["crimson"], linestyle=":", lw=1.2, alpha=0.75)
    ax1.annotate("128K Dense (0.783 ms/tok)\n= same latency as ~1.4M Sparse!\n(>10× context at equal speed)",
                 xy=(0.119, d_pf_ms[-1]), xytext=(0.55, 1.08),
                 fontsize=8.1, fontweight="bold", color=C["crimson"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C["crimson"]),
                 arrowprops=dict(arrowstyle="->", color=C["crimson"], lw=1.2))

    ax1.set_xlim(-0.05, 3.45)
    ax1.set_ylim(0.35, 1.45)
    ax1.set_xlabel("Context Length (Millions of Tokens)")
    ax1.set_ylabel("Prefill Latency per Token (ms / tok)")
    ax1.set_title("Prefill Scaling Law: Strictly Linear O(N/P) Page-Card Scan")
    ax1.legend(loc="lower right", fontsize=8.0)
    style_ax(ax1, "both")

    # Right: Decode ms/tok
    ax2.scatter(lt, l_dc_ms, color=C["orange"], s=56, zorder=4, label=f"Lambda Sparse (+{m_ld:.1f} ms/tok per 1M)")
    ax2.plot(lt, m_ld * lt + b_ld, "-", color=C["orange"], lw=2.0, alpha=0.85)
    ax2.scatter(st, s_dc_ms, color=C["teal"], marker="s", s=54, zorder=4, label=f"Spot Sparse (+{m_sd:.1f} ms/tok per 1M)")
    ax2.plot(st, m_sd * st + b_sd, "--", color=C["teal"], lw=2.0, alpha=0.85)
    ax2.plot(dt, d_dc_ms, "^-", color=C["crimson"], lw=2.2, ms=7, label="Spot Dense WHT-KV4 (32K–128K)")

    ax2.annotate(f"Exact straight lines!\nR² > 0.999 across 3.25M\n(416 B index card scan:\n676 MiB/tok vs 99.3 GiB FP16)",
                 xy=(2.01, 45.79), xytext=(0.45, 49.0),
                 fontsize=8.2, fontweight="bold", color=C["navy"],
                 bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec=C["navy"]),
                 arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.2))

    ax2.set_xlim(-0.05, 3.45)
    ax2.set_ylim(0, 76)
    ax2.set_xlabel("Context Length (Millions of Tokens)")
    ax2.set_ylabel("Decode Latency per Token (ms / tok)")
    ax2.set_title("Decode Scaling Law: Linear in nfar Sparse Pages")
    ax2.legend(loc="lower right", fontsize=8.0)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.22)
    set_header(
        fig,
        "Cross-Ref #2: Empirical O(N/P) Linear Latency Laws (32K -> 3.25M Tokens)",
        "Converting throughput to ms/tok proves both prefill and decode are textbook linear in context length — predicting 3.25M to 0.11%",
        "data/ec2_sparse_32k_512k.csv + lambda_niah_ladder.csv + spot_niah_ladder.csv",
    )
    return save(fig, "xref_02_linear_scaling_laws.png")


# ---------------------------------------------------------------------------
# XREF 03. Multi-GPU VRAM Capacity Envelope & Compression
# ---------------------------------------------------------------------------
def xref_03_vram_envelope_multi_gpu() -> Path:
    lam_p1 = [r for r in load_csv("lambda_niah_ladder.csv") if r["phase"] == "Phase 1"]
    spt = [r for r in load_csv("spot_niah_ladder.csv") if r["status"] == "PASS"]

    n = np.linspace(0, 3_400_000, 300)
    weights = 16.86  # 16.28 GiB weights + ~0.58 GiB CUDA/engine base
    # FP16 total = weights + 0.156 GiB SWA + 32 KiB/tok
    fp16_total = weights + 0.156 + n * 32.0 / (1024 * 1024)
    # WHT-KV4 + Sparse total = weights + 0.042 GiB SWA + 8.703 KiB/tok
    sparse_total = weights + 0.042 + n * 8.703 / (1024 * 1024)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax1.plot(n, fp16_total, "--", color=C["crimson"], lw=2.3, label="Total VRAM: Dense FP16 (Weights + 32 KiB/tok)")
    ax1.plot(n, sparse_total, "-", color=C["emerald"], lw=2.6, label="Total VRAM: WHT-KV4 + Sparse (Weights + 8.71 KiB/tok)")

    # Overlay measured Spot 3.25M points
    st = np.array([flt(r, "prompt_tokens") for r in spt])
    sv = weights + np.array([flt(r, "kv_idx_vram_gib") for r in spt])
    ax1.scatter(st, sv, color=C["navy"], s=42, zorder=5, label="Measured L40S Runs (max_ctx=3.25M)")

    # Horizontal GPU VRAM ceilings
    for lim, lbl, col, x_pos, ha_mode in [
        (23.5, "g5 A10G / g6 L4 (24 GB) — ~650K Sparse", C["blue"], 3_250_000, "right"),
        (44.39, "g6e L40S (48 GB / 44.39 GiB usable) — 3.25M Verified!", C["orange"], 3_250_000, "right"),
        (79.0, "H100 / A100 (80 GB) — FP16 OOMs @ ~2.0M!", C["purple"], 1_900_000, "right"),
    ]:
        ax1.axhline(lim, color=col, linestyle=":", lw=1.6)
        ax1.text(x_pos, lim + 1.8, lbl, ha=ha_mode, fontsize=8.0, fontweight="bold", color=col)

    ax1.axvline(3_330_000, color=C["crimson"], linestyle="-.", lw=1.3)
    ax1.text(3_300_000, 102, "3.33M\nOOM", ha="right", fontsize=8.0, fontweight="bold", color=C["crimson"])

    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax1.set_xlim(0, 3_450_000)
    ax1.set_ylim(0, 122)
    ax1.set_xlabel("Context Length (Tokens)")
    ax1.set_ylabel("Total Resident GPU VRAM (GiB: Weights + KV + Index)")
    ax1.set_title("Total VRAM Scaling Against AWS GPU Ceilings")
    ax1.legend(loc="upper left", fontsize=7.9)
    style_ax(ax1, "both")

    # Right: Zoom on the max_ctx fixed sparse-index reservation (+234 MiB offset)
    p1_t = np.array([flt(r, "prompt_tokens") for r in lam_p1])
    p1_v = np.array([flt(r, "kv_idx_vram_gib") for r in lam_p1])
    sp_sub = [r for r in spt if flt(r, "prompt_tokens") <= 1_600_000]
    p2_t = np.array([flt(r, "prompt_tokens") for r in sp_sub])
    p2_v = np.array([flt(r, "kv_idx_vram_gib") for r in sp_sub])

    ax2.plot(p1_t, p1_v, "o-", color=C["blue"], lw=2.3, ms=6, label="max_ctx = 2.0M (Index ~416 MiB)")
    ax2.plot(p2_t, p2_v, "s-", color=C["orange"], lw=2.3, ms=6, label="max_ctx = 3.25M (Index ~650 MiB)")
    ax2.annotate("Identical 8.500 KiB/tok slope!\nFixed +234 MiB offset from\npre-sizing sparse sum_buf",
                 xy=(61_338, 1.17), xytext=(320_000, 1.5),
                 fontsize=8.1, fontweight="bold", color=C["navy"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C["navy"]),
                 arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.2))
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax2.set_ylim(0, 14.5)
    ax2.set_xlabel("Prompt Length (Tokens)")
    ax2.set_ylabel("KV + Sparse Index VRAM (GiB)")
    ax2.set_title("Why 64K Uses 0.95 vs 1.17 GiB (max_ctx Index Step)")
    ax2.legend(loc="upper left", fontsize=8.0)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.24)
    set_header(
        fig,
        "Cross-Ref #3: Multi-GPU VRAM Capacity Envelope & Sparse-Index Offset",
        "WHT-KV4 + KvPageWht2 fits a 99.3 GiB FP16 KV cache onto one 48 GB L40S (>1.24× an 80 GB H100!) with exact 8.500 KiB/tok slope",
        "data/aws_gpu_targets.csv + lambda_niah_ladder.csv + spot_niah_ladder.csv",
    )
    return save(fig, "xref_03_vram_envelope_multi_gpu.png")


# ---------------------------------------------------------------------------
# XREF 04. 5-Order-of-Magnitude Startup/TTFT Spectrum + .ikv Cost Payback
# ---------------------------------------------------------------------------
def xref_04_latency_spectrum_and_ikv_payback() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: 5-order-of-magnitude latency timeline (seconds)
    items = [
        ("Lambda 8 GiB: 25K .ikv TTFT", 0.1234, C["purple"]),
        ("Spot EC2: 25K .ikv Mount TTFT", 0.1628, C["purple"]),
        ("Spot EC2: Warm Page-Cache Load", 1.71, C["emerald"]),
        ("Raw 25K Codebase Prefill (EC2)", 10.66, C["amber"]),
        ("Spot EC2: Cold Local NVMe Load", 45.44, C["teal"]),
        ("Lambda 24 GiB: Cold S3 Init (P6)", 72.00, C["orange"]),
        ("Lambda 8 GiB: Cold S3 + .ikv Init", 113.30, C["orange"]),
        ("Lambda 1M Raw NIAH Prefill", 693.3, C["blue"]),
        ("Lambda 1.92M (30m Sync Cap)", 1688.4, C["navy"]),
        ("Lambda 3.25M (90m Async)", 3705.7, C["crimson"]),
    ]
    y = np.arange(len(items))
    vals = [i[1] for i in items]
    cols = [i[2] for i in items]

    ax1.barh(y, vals, color=cols, height=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(0.06, 22000)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels([i[0] for i in items], fontsize=8.6)
    ax1.set_xlabel("Latency / Duration (seconds, Log Scale — 5 Orders of Magnitude)")
    ax1.set_title("End-to-End Startup & TTFT Latency Spectrum")
    style_ax(ax1, "x")

    for yi, v, col in zip(y, vals, cols):
        lbl = f"{v*1000:.1f} ms" if v < 1.0 else (f"{v:.2f} s" if v < 120 else f"{v/60:.1f} min ({v:,.0f}s)")
        ax1.text(v * 1.18, yi, lbl, va="center", ha="left", fontsize=8.1, fontweight="bold", color=col)

    # Right: .ikv Cartridge Payback Curve (Cumulative Cost vs Number of Queries over static corpus)
    q = np.arange(1, 51)
    # 25K codebase (from COST_ANALYSIS.md §2.3 & §5):
    # Raw 25K = $0.00709/query; .ikv pack (~11.2s on Spot = $0.0061, or Lambda $0.0064) + $0.00106/q (1-way) or $0.00035/q (8-way)
    raw_25k = q * 0.00709
    ikv_25k_1w = 0.0064 + q * 0.00106
    ikv_25k_8w = 0.0064 + q * 0.00035

    ax2.plot(q, raw_25k, "--", color=C["crimson"], lw=2.3, label="Raw 25K Prefill ($0.00709/query)")
    ax2.plot(q, ikv_25k_1w, "-", color=C["blue"], lw=2.3, label="1-Way .ikv ($0.0064 pack + $0.00106/q)")
    ax2.plot(q, ikv_25k_8w, "-", color=C["emerald"], lw=2.5, label="8-Way .ikv ($0.0064 pack + $0.00035/q)")

    ax2.scatter([2], [0.0064 + 2 * 0.00035], color=C["emerald"], s=80, zorder=5)
    ax2.annotate("Breaks even on\nQuery #2!\n(93% cheaper by Q50)",
                 xy=(2, 0.0071), xytext=(9, 0.21),
                 fontsize=8.3, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.2))
    ax2.text(31, 0.11, "At 1M tokens ($0.39 raw vs ~$0.003 .ikv):\nalso breaks even on Query #2 (~130× win)!",
             ha="center", fontsize=7.8, fontweight="bold", color=C["purple"],
             bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec=C["purple"]))

    ax2.set_xlim(1, 50)
    ax2.set_ylim(0, 0.38)
    ax2.set_xlabel("Queries Against Static 25K-Token Codebase")
    ax2.set_ylabel("Cumulative AWS Compute Cost (USD)")
    ax2.set_title(".ikv Cartridge Cost Amortization Curve")
    ax2.legend(loc="upper left", fontsize=7.8)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.24, wspace=0.28)
    set_header(
        fig,
        "Cross-Ref #4: 5-Order-of-Magnitude Latency Spectrum & .ikv Cost Payback",
        "From 123 ms zero-prefill .ikv mounts to 61.8-min 3.25M raw prefills — packing static corpora breaks even on Query #2",
        "data/lambda_cold_start.csv + spot_nvme_load.csv + ec2_multilane_ikv_prefix.csv + cost_ikv_batched.csv",
    )
    return save(fig, "xref_04_latency_spectrum_and_ikv_payback.png")


# ---------------------------------------------------------------------------
# XREF 05. Multi-Lane Concurrency Pareto Frontier (EC2 vs Lambda, Short vs 25K .ikv)
# ---------------------------------------------------------------------------
def xref_05_concurrency_pareto_frontier() -> Path:
    ec2_short = load_csv("ec2_multilane_scaling.csv")
    ec2_ikv = [r for r in load_csv("ec2_multilane_ikv_prefix.csv") if "SharedPrefix" in r["mode"]]
    lam_p6 = [r for r in load_csv("lambda_phase6_runs.csv") if flt(r, "server_agg_toks") is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Per-User tok/s (x) vs Aggregate Server tok/s (y) Pareto Frontier
    # Series 1: EC2 Short WHT-KV4 (1,2,4,8,16L)
    s1_x = [flt(r, "after_kv4_toks") / int(r["lanes"]) for r in ec2_short]
    s1_y = [flt(r, "after_kv4_toks") for r in ec2_short]
    ax1.plot(s1_x, s1_y, "o-", color=C["teal"], lw=2.3, ms=6.5, label="Spot EC2 Short WHT-KV4 (1–16L)")
    for r, px, py in zip(ec2_short, s1_x, s1_y):
        ax1.annotate(f"{r['lanes']}L", (px, py), xytext=(4, 5), textcoords="offset points", fontsize=7.8, color=C["teal"], fontweight="bold")

    # Series 2: EC2 25K .ikv SharedPrefix (1,4,8L)
    s2_x = [flt(r, "per_lane_decode_toks") for r in ec2_ikv]
    s2_y = [flt(r, "agg_decode_toks") for r in ec2_ikv]
    ax1.plot(s2_x, s2_y, "s--", color=C["blue"], lw=2.1, ms=6.5, label="Spot EC2 25K .ikv SharedPrefix (1–8L)")

    # Series 3: Lambda Short WHT-KV4 (1,8L)
    lam_sh = [r for r in lam_p6 if "Short" in r["workload"]]
    s3_x = [flt(r, "per_user_toks") for r in lam_sh]
    s3_y = [flt(r, "server_agg_toks") for r in lam_sh]
    ax1.plot(s3_x, s3_y, "*-", color=C["orange"], lw=2.4, ms=10, label="AWS Lambda Short KV4 (1L, 8L)")

    # Series 4: Lambda 8 GiB 25K .ikv SharedPrefix (1,4,8L)
    lam_ikv = [r for r in lam_p6 if "25K" in r["workload"]]
    s4_x = [flt(r, "per_user_toks") for r in lam_ikv]
    s4_y = [flt(r, "server_agg_toks") for r in lam_ikv]
    ax1.plot(s4_x, s4_y, "D-", color=C["purple"], lw=2.4, ms=7, label="AWS Lambda 8 GiB 25K .ikv (1–8L)")
    for r, px, py in zip(lam_ikv, s4_x, s4_y):
        ax1.annotate(f"{r['lanes']}L", (px, py), xytext=(-14, 6), textcoords="offset points", fontsize=8.0, color=C["purple"], fontweight="bold")

    ax1.axvspan(0, 15, color="#FEF2F2", alpha=0.45)
    ax1.axvline(5, color=C["crimson"], linestyle=":", lw=1.2)
    ax1.text(6.0, 212, "Human\nread\n~5 tok/s", fontsize=7.4, color=C["crimson"], fontweight="bold", va="center")

    ax1.annotate("8L Lambda Sweet Spot:\n208–254 tok/s agg\n26–32 tok/s/user (5–6× read)\n50% lower $/1M out!",
                 xy=(31.73, 253.82), xytext=(58, 222),
                 fontsize=8.0, fontweight="bold", color=C["orange"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C["orange"]),
                 arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.2))

    ax1.set_xlim(0, 142)
    ax1.set_ylim(75, 290)
    ax1.set_xlabel("Per-User Decode Speed (tok/s/lane — Higher = Snappier UX)")
    ax1.set_ylabel("Server Aggregate Throughput (tok/s — Higher = Lower Cost)")
    ax1.set_title("Throughput vs. Per-User Latency Pareto Frontier")
    ax1.legend(loc="lower left", fontsize=7.8)
    style_ax(ax1, "both")

    # Right: Lambda Server vs Client Wall Overhead (~1.3-1.6s API/TLS delta)
    ov_labels = ["4-Way Short\n(8 GiB P5)", "8-Way Short\n(24 GiB P6)", "1-Way 25K .ikv\n(8 GiB P6)", "4-Way 25K .ikv\n(8 GiB P6)", "8-Way 25K .ikv\n(8 GiB P6)"]
    srv_s = np.array([2.96, 4.03, 1.86, 3.31, 4.93])
    cli_s = np.array([4.39, 5.60, 3.02, 4.62, 6.50])
    ovh_s = cli_s - srv_s

    oy = np.arange(len(ov_labels))
    ax2.barh(oy, srv_s, color=C["navy"], height=0.55, label="GPU Server Execution (s)")
    ax2.barh(oy, ovh_s, left=srv_s, color=C["amber"], height=0.55, label="Lambda API / TLS / JSON Overhead (s)")
    ax2.invert_yaxis()
    ax2.set_yticks(oy)
    ax2.set_yticklabels(ov_labels, fontsize=8.4)
    ax2.set_xlim(0, 9.2)
    ax2.set_xlabel("End-to-End Wall Time (seconds)")
    ax2.set_title("Lambda Server vs. Client Wall Overhead (+1.2s–1.6s)", pad=34)
    style_ax(ax2, "x")
    for yi, sv, ov, cv in zip(oy, srv_s, ovh_s, cli_s):
        ax2.text(cv + 0.14, yi, f"{cv:.2f}s (+{ov:.2f}s)", va="center", ha="left",
                 fontsize=8.2, fontweight="bold", color=C["text"])
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=2, fontsize=7.6)

    fig.subplots_adjust(top=0.76, bottom=0.14, wspace=0.33)
    set_header(
        fig,
        "Cross-Ref #5: Multi-Lane Concurrency Pareto Frontier & Lambda API Overhead",
        "Unifying Spot EC2 (1–16L) and AWS Lambda (1–8L) across Short & 25K .ikv — batching halves output cost while keeping UX >25 tok/s",
        "data/ec2_multilane_scaling.csv + ec2_multilane_ikv_prefix.csv + lambda_phase6_runs.csv",
    )
    return save(fig, "xref_05_concurrency_pareto_frontier.png")


# ---------------------------------------------------------------------------
# XREF 06. Payload Density & AWS / HTTP Transport Walls
# ---------------------------------------------------------------------------
def xref_06_payload_density_transport_walls() -> Path:
    rows = load_csv("payload_density_limits.csv")
    tk = np.array([flt(r, "tokens_k") * 1000 for r in rows])
    tel = np.array([flt(r, "telemetry_mb_2p60") for r in rows])
    plo = np.array([flt(r, "prose_low_mb_4p00") for r in rows])
    phi = np.array([flt(r, "prose_high_mb_5p50") for r in rows])

    fig, ax = plt.subplots(figsize=(11.8, 5.5))

    ax.fill_between(tk, plo, phi, color="#DBEAFE", alpha=0.65, label="Real English Prose / Source Code (4.0–5.5 B/tok)")
    ax.plot(tk, phi, "-", color=C["blue"], lw=2.1)
    ax.plot(tk, plo, "--", color=C["blue"], lw=1.6)
    ax.plot(tk, tel, "o-", color=C["teal"], lw=2.4, ms=5.5, label="Measured NIAH Telemetry Haystack (2.60 B/tok)")

    # Horizontal limits
    ax.axhline(0.25, color=C["purple"], linestyle=":", lw=1.6)
    ax.text(3_230_000, 0.55, "AWS Lambda Async Payload Cap (256 KB) -> prompt_s3 ALWAYS needed >~50–98K",
            ha="right", fontsize=8.1, fontweight="bold", color=C["purple"])

    ax.axhline(6.0, color=C["orange"], linestyle="--", lw=1.8)
    ax.text(50_000, 6.35, "AWS Lambda Sync Invoke Cap (6 MB) — Prose crosses @ 1.1M–1.5M!",
            ha="left", fontsize=8.3, fontweight="bold", color=C["orange"])

    ax.axhline(16.0, color=C["crimson"], linestyle="-.", lw=1.8)
    ax.text(50_000, 16.45, "inky-lambda serve Default MAX_HTTP_BODY_BYTES (16 MiB) — Prose hits @ ~2.9M–3.25M!",
            ha="left", fontsize=8.3, fontweight="bold", color=C["crimson"])

    # Highlight crossing dots
    ax.scatter([1_090_000, 1_500_000], [6.0, 6.0], color=C["orange"], s=70, zorder=6)
    ax.scatter([2_909_000], [16.0], color=C["crimson"], s=75, zorder=6)
    ax.annotate("Telemetry stayed <6 MB\nup to 1.92M (4.76 MB),\nbut real prose needs\nprompt_s3 by ~1.1M!",
                xy=(1_090_000, 6.0), xytext=(1_700_000, 1.8),
                fontsize=8.2, fontweight="bold", color=C["navy"],
                bbox=dict(boxstyle="round,pad=0.26", fc="#FFF7ED", ec=C["orange"]),
                arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.3))

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_tok_m))
    ax.set_xlim(0, 3_350_000)
    ax.set_ylim(0, 19.5)
    ax.set_xlabel("Prompt Length (Tokens)")
    ax.set_ylabel("UTF-8 Prompt Payload Size (MB)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=8.4)
    style_ax(ax, "both")

    fig.subplots_adjust(top=0.83, bottom=0.13)
    set_header(
        fig,
        "Cross-Ref #6: Tokenization Payload Density vs. AWS Lambda & HTTP Caps",
        "Bridging NIAH_METHODOLOGY.md & LAMBDA_MAX_CONTEXT.md — why prompt_s3 is mandatory for real English/code past ~1.1M",
        "data/payload_density_limits.csv",
    )
    return save(fig, "xref_06_payload_density_transport_walls.png")


# ---------------------------------------------------------------------------
# XREF 07. Hardware Lineage: Apple M5 Pro (erisinky Metal 4) vs NVIDIA L40S (inky-lambda CUDA)
# ---------------------------------------------------------------------------
def xref_07_m5_metal_vs_l40s_cuda() -> Path:
    rows = load_csv("erisinky_m5_comparison.csv")
    tp = [r for r in rows if r["section"] == "Throughput"]
    kv = [r for r in rows if r["section"] == "KV Tradeoff"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.1]})

    # Left: Normalized & raw throughput across 3 workloads (2 twin-like subplots? Even cleaner: 2 grouped panels -> Decode + Prefill)
    # Wait: Decode is ~60-130 tok/s while Prefill is ~2200-3467 tok/s. Use a clean dual-subpanel or log scale!
    # Actually let's use log scale with explicit value labels so all 3 workloads compare cleanly side-by-side!
    workloads = ["Decode Short", "Decode @ 2.4K", "Prefill @ 2.4K"]
    platforms = ["Apple Silicon (Metal 4)", "Spot EC2 (CUDA)", "AWS Lambda (CUDA)"]
    p_labels = ["Apple M5 Pro 48 GB\n(erisinky Metal 4)", "NVIDIA L40S 48 GB\n(Spot EC2 2040 MHz)", "NVIDIA L40S 48 GB\n(Lambda 2520 MHz)"]
    p_cols = [C["slate"], C["teal"], C["orange"]]

    x = np.arange(len(workloads))
    w = 0.25
    for i, (plat, plbl, col) in enumerate(zip(platforms, p_labels, p_cols)):
        vals = []
        for wl in workloads:
            m = [r for r in tp if r["platform"] == plat and r["workload"] == wl]
            vals.append(flt(m[0], "metric_toks"))
        bars = ax1.bar(x + (i - 1) * w, vals, w, color=col, label=plbl)
        for rect, v in zip(bars, vals):
            lbl = f"{v:,.0f}" if v >= 500 else f"{v:.1f}"
            ax1.text(rect.get_x() + rect.get_width() / 2, v * 1.12, lbl,
                     ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col)

    ax1.set_yscale("log")
    ax1.set_ylim(25, 9500)
    ax1.set_xticks(x)
    ax1.set_xticklabels(workloads, fontsize=9.0)
    ax1.set_ylabel("Throughput (tok/s, Log Scale)")
    ax1.set_title("Same 48 GB Class & Model: Metal 4 vs. CUDA")
    ax1.legend(loc="upper left", fontsize=7.8)
    style_ax(ax1, "y")

    # Annotate M5 Pro prefill strength vs L40S decode lead
    ax1.text(0.5, 310, "L40S leads decode 1.9–2.1×\n(864 GB/s VRAM BW)", ha="center", fontsize=7.9,
             fontweight="bold", color=C["navy"], bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C["navy"]))
    ax1.text(2.0, 560, "M5 Pro neural accel hits\n71% of Spot L40S prefill!", ha="center", fontsize=7.9,
             fontweight="bold", color=C["slate"], bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=C["slate"]))

    # Right: KV Memory Saving Tradeoff — erisinky --kv-disk vs inky-lambda WHT-KV4
    m5_disk_ctx = ["2.5K", "5.5K", "15K"]
    m5_disk_mem = [48, 49, 49]
    m5_disk_spd = [36.3 / 58.7 * 100, 30.8 / 57.4 * 100, 17.8 / 53.2 * 100]  # 61.8%, 53.7%, 33.5%

    l40_kv4_mem = [26.6, 26.6]
    l40_kv4_spd = [102.90 / 103.25 * 100, 97.49 / 97.57 * 100]  # 99.7%, 99.9%

    ax2.scatter([100], [100], color=C["navy"], s=110, marker="s", zorder=5, label="FP16 Exact Baseline (100% RAM, 100% Speed)")
    ax2.scatter([50], [100], color=C["blue"], s=110, marker="^", zorder=5, label="--kv8 (50% RAM, ~100% Speed)")
    ax2.plot(m5_disk_mem, m5_disk_spd, "o--", color=C["crimson"], lw=2.0, ms=8, label="erisinky --kv-disk (SSD Offload: 2.5K->15K)")
    ax2.scatter(l40_kv4_mem, l40_kv4_spd, color=C["emerald"], s=150, marker="*", zorder=6, label="inky-lambda WHT-KV4 (26.6% VRAM, 99.8% Speed!)")

    for i, (c_lbl, mx, my) in enumerate(zip(m5_disk_ctx, m5_disk_mem, m5_disk_spd)):
        if i == 2:
            ax2.annotate(f"--kv-disk @ {c_lbl}\n({my:.0f}% speed)", (mx, my), xytext=(-108, -4),
                         textcoords="offset points", fontsize=8.0, color=C["crimson"], fontweight="bold")
        else:
            ax2.annotate(f"--kv-disk @ {c_lbl}\n({my:.0f}% speed)", (mx, my), xytext=(10, -4),
                         textcoords="offset points", fontsize=8.0, color=C["crimson"], fontweight="bold")
    ax2.annotate("WHT-KV4 (3.6K & 8K):\n3.76× less VRAM with\n99.7–99.9% decode speed!",
                 xy=(26.6, 99.8), xytext=(48, 77),
                 fontsize=8.1, fontweight="bold", color=C["emerald"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C["emerald"]),
                 arrowprops=dict(arrowstyle="->", color=C["emerald"], lw=1.3))

    ax2.set_xlim(15, 132)
    ax2.set_ylim(20, 114)
    ax2.set_xlabel("KV Cache Memory Footprint (% of FP16 — Lower is Better)")
    ax2.set_ylabel("Decode Speed Retained (% of FP16 — Higher is Better)")
    ax2.set_title("KV Memory Strategy: SSD Offload vs. WHT-KV4 Compression")
    ax2.legend(loc="lower right", fontsize=7.1)
    style_ax(ax2, "both")

    fig.subplots_adjust(top=0.81, bottom=0.14, wspace=0.24)
    set_header(
        fig,
        "Cross-Ref #7: Engine Lineage — Apple M5 Pro (Metal 4) vs. NVIDIA L40S (CUDA)",
        "Upstream erisinky (M5 Pro 48 GB) vs. inky-lambda (L40S 48 GB) on Inkling-2-Mini-Q4_K_M — throughput & KV compression tradeoffs",
        "data/erisinky_m5_comparison.csv",
    )
    return save(fig, "xref_07_m5_metal_vs_l40s_cuda.png")


def main() -> None:
    generators = [
        chart_01_headline_gains,
        chart_02_aws_gpu_targets,
        chart_03_ec2_single_decode,
        chart_04_ec2_prefill_kv_short,
        chart_05_ec2_sparse_32k_512k,
        chart_06_ec2_ikv_shared_prefix,
        chart_07_ec2_multilane_scaling,
        chart_08_lambda_cold_start,
        chart_09_lambda_phase5_suite,
        chart_10_lambda_ikv_shared_prefix,
        chart_11_numerical_parity,
        chart_12_lambda_timeout_tiers,
        chart_13_lambda_niah_ladder,
        chart_14_spot_nvme_load,
        chart_15_spot_niah_ladder,
        chart_16_aws_unit_pricing,
        chart_17_cost_lambda_per_query,
        chart_18_cost_spot_vs_lambda,
        chart_19_cost_ikv_batched,
        chart_20_cost_infra_and_traps,
        chart_21_cost_monthly_tco,
        chart_22_cost_decision_matrix,
        chart_23_niah_workload_mapping,
        chart_24_review_findings,
        xref_01_lambda_vs_spot_clock_paradox,
        xref_02_linear_scaling_laws,
        xref_03_vram_envelope_multi_gpu,
        xref_04_latency_spectrum_and_ikv_payback,
        xref_05_concurrency_pareto_frontier,
        xref_06_payload_density_transport_walls,
        xref_07_m5_metal_vs_l40s_cuda,
    ]
    generated: list[Path] = []
    for fn in generators:
        p = fn()
        generated.append(p)
        print(f"  [OK] {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")
    print(f"\nGenerated {len(generated)} charts in {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
