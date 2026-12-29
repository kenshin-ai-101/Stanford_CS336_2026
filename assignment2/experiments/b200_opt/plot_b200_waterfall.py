"""Generate publication-grade Dual-B200 8B optimization waterfall + peak memory chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
data = json.loads((RESULTS_DIR / "b200_8b_benchmark.json").read_text())
stages = data["stages"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
})

labels = [
    "Stage 0\nOrig FA-2\n+ Full Ckpt",
    "Stage 1\n+ Blackwell\nTriton FA-2",
    "Stage 2\n+ Chunked\nLM-Head CE",
    "Stage 3\n+ FSDP2 (10/34)\n+ Fused AdamW",
    "Stage 4b\n+ Compile\nDDP (14/34)",
    "Stage 4a (Best)\n+ Compile FSDP2\n(5/34) Triton",
    "Stage 4c (Ref)\n+ Compile FSDP2\ncuDNN SDPA",
]
times = [s["mean_ms"] for s in stages]
mems = [s["peak_mem_gib"] for s in stages]
tflops = [s["tflops_per_gpu"] for s in stages]

colors = [
    "#94a3b8",
    "#60a5fa",
    "#38bdf8",
    "#2563eb",
    "#4f46e5",
    "#059669",
    "#d97706",
]

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(12.5, 8.4), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
)
fig.patch.set_facecolor("white")

x = np.arange(len(labels))
bars = ax1.bar(x, times, width=0.56, color=colors, edgecolor="#1e293b", linewidth=0.7, zorder=3)

# Reference lines with clean upper-right legend (zero overlap with bar labels)
ax1.axhline(10000, color="#dc2626", linestyle="--", linewidth=1.4, zorder=2, label="Official Naive Baseline (10,000 ms)")
ax1.axhline(6970, color="#64748b", linestyle=":", linewidth=1.4, zorder=2, label="Stanford Spring 2026 Median (6,970 ms)")
ax1.axhline(3837, color="#047857", linestyle="-.", linewidth=1.4, zorder=2, label="Stanford Spring 2026 #1 (3,837 ms)")

for idx, (bar, t, tf) in enumerate(zip(bars, times, tflops)):
    speedup = 10000.0 / t
    y_pos = t + 380
    txt = f"{t:,.0f} ms\n({speedup:.2f}x | {tf:.0f} TF/s)"
    weight = "bold" if idx in (5, 6) else "normal"
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        y_pos,
        txt,
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight=weight,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
        zorder=4,
    )

ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
ax1.set_ylabel("Full Training Step Time (ms)", fontsize=11, fontweight="bold", color="#0f172a")
ax1.set_ylim(0, 22400)
ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.set_title(
    "CS336 Spring 2026 Assignment 2 — Dual-B200 8B (B=2, S=32,768, BF16) Full-Step Optimization",
    fontsize=13,
    fontweight="bold",
    pad=14,
    color="#0f172a",
)

# Bottom panel: Peak HBM3e Memory per GPU
mem_bars = ax2.bar(x, mems, width=0.56, color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.7, zorder=3)
ax2.axhline(178.36, color="#dc2626", linestyle="--", linewidth=1.3, zorder=2)
ax2.text(0.02, 183, "B200 HBM3e Capacity (178.4 GiB)", color="#dc2626", fontsize=9, fontweight="bold", ha="left")

for idx, (bar, m) in enumerate(zip(mem_bars, mems)):
    extra = " (-43.7 GiB)" if idx == 2 else ""
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        m + 4,
        f"{m:.1f} GiB{extra}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#0f172a",
        fontweight="bold" if idx == 2 else "normal",
    )

ax2.set_ylabel("Peak HBM / GPU (GiB)", fontsize=11, fontweight="bold", color="#0f172a")
ax2.set_ylim(0, 208)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9, color="#0f172a")
ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout()
out_png = RESULTS_DIR / "b200_8b_waterfall.png"
plt.savefig(out_png, dpi=200, bbox_inches="tight")
print(f"Saved clean chart to {out_png}")

