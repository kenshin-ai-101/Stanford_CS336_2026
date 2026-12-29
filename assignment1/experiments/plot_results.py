"""
Generate publication-quality English plots for CS336 Assignment 1 writeup.
Reads results/*.json and outputs:
  - results/lr_sweep.png
  - results/batch_size_sweep.png
  - results/ablations.png
  - results/owt_vs_tinystories.png
"""
from __future__ import annotations

import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(name: str) -> dict:
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def extract_curve(run: dict, key: str = "val_loss"):
    xs, ys = [], []
    for h in run.get("history", []):
        v = h.get(key)
        if v is not None and math.isfinite(v) and h["step"] > 0:
            xs.append(h["tokens"] / 1e6)
            ys.append(v)
    return np.array(xs), np.array(ys)


def plot_lr_sweep(lr_data: dict) -> None:
    sweep = lr_data["lr_sweep"]
    order = ["lr_1e-04", "lr_3e-04", "lr_1e-03", "lr_3e-03", "lr_1e-02", "lr_3e-02"]
    colors = ["#4c72b0", "#55a868", "#8172b3", "#d62728", "#dd8452", "#8c564b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    lrs_plot, finals_plot = [], []
    for key, color in zip(order, colors):
        if key not in sweep:
            continue
        run = sweep[key]
        lr = run["config"]["max_lr"]
        xs, ys = extract_curve(run, "val_loss")
        final_v = run.get("final_val_loss")
        lw = 2.6 if key == "lr_3e-03" else 1.7
        label = f"LR={lr:.0e} (final {final_v:.3f})" if final_v is not None else f"LR={lr:.0e} (diverged)"
        ax1.plot(xs, ys, label=label, color=color, linewidth=lw, marker="o", markersize=3.2)
        if final_v is not None and math.isfinite(final_v):
            lrs_plot.append(lr)
            finals_plot.append(final_v)

    ax1.axhline(2.00, color="gray", linestyle="--", linewidth=1.2, label="PDF low-resource target (2.00)")
    ax1.axhline(1.45, color="black", linestyle=":", linewidth=1.0, label="PDF 327M-tok target (1.45)")
    ax1.set_title("TinyStories 17M: Validation Loss vs. Tokens (LR Sweep)")
    ax1.set_xlabel("Tokens Processed (Millions)")
    ax1.set_ylabel("Validation Cross-Entropy Loss")
    ax1.set_ylim(1.4, 4.8)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax2.plot(lrs_plot, finals_plot, color="#1f77b4", linewidth=2.0, marker="s", markersize=6.5)
    best_idx = int(np.argmin(finals_plot))
    ax2.scatter([lrs_plot[best_idx]], [finals_plot[best_idx]], color="#d62728", s=95, zorder=5,
                label=f"Best: LR={lrs_plot[best_idx]:.0e} (val {finals_plot[best_idx]:.4f})")
    for x, y in zip(lrs_plot, finals_plot):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax2.axhline(2.00, color="gray", linestyle="--", linewidth=1.2)
    ax2.set_xscale("log")
    ax2.set_title("Final Validation Loss at 40.96M Tokens vs. Max LR")
    ax2.set_xlabel("Max Learning Rate (log scale)")
    ax2.set_ylabel("Final Validation Loss")
    ax2.set_ylim(1.4, max(finals_plot) * 1.12)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "lr_sweep.png"))
    plt.close(fig)


def plot_batch_size_sweep(bs_data: dict) -> None:
    keys = sorted(bs_data.keys(), key=lambda k: int(k.split("_")[1]))
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(keys)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    bs_list, val_list, tps_list, oom_bs = [], [], [], []
    for key, color in zip(keys, cmap):
        run = bs_data[key]
        bs = int(key.split("_")[1])
        if run.get("oom") or run.get("failed"):
            oom_bs.append(bs)
            continue
        xs, ys = extract_curve(run, "val_loss")
        final_v = run.get("final_val_loss")
        tps = run.get("tokens_per_sec", 0.0)
        lr = run["config"]["max_lr"]
        lbl = f"B={bs} (LR={lr:.1e}, val={final_v:.3f})"
        ax1.plot(xs, ys, label=lbl, color=color, linewidth=1.9, marker="o", markersize=3.2)
        bs_list.append(bs)
        val_list.append(final_v)
        tps_list.append(tps / 1e3)

    if oom_bs:
        ax1.text(
            0.03, 0.06,
            f"A10G 22 GiB VRAM limit: OOM at B={', '.join(map(str, oom_bs))}",
            transform=ax1.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff3cd", edgecolor="#d39e00")
        )

    ax1.set_title("TinyStories 17M: Validation Loss vs. Tokens (Batch Size Sweep)")
    ax1.set_xlabel("Tokens Processed (Millions)")
    ax1.set_ylabel("Validation Cross-Entropy Loss")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    x_pos = np.arange(len(bs_list))
    bars = ax2.bar(x_pos - 0.18, tps_list, width=0.36, color="#4c72b0", alpha=0.85, label="Throughput (k tok/s)")
    line = ax2_r.plot(x_pos + 0.18, val_list, color="#d62728", linewidth=2.2, marker="o", markersize=6, label="Final Val Loss")

    for i, (t, v) in enumerate(zip(tps_list, val_list)):
        ax2.text(i - 0.18, t + max(tps_list) * 0.02, f"{t:.1f}k", ha="center", va="bottom", fontsize=8, color="#2c4a7a")
        ax2_r.text(i + 0.18, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color="#a81d1d")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"B={b}" + ("*" if b == 1 else "") for b in bs_list])
    ax2.set_title("Throughput & Final Validation Loss by Batch Size")
    ax2.set_xlabel("Batch Size (*B=1 ran 4000 steps = 1.02M tokens)")
    ax2.set_ylabel("Throughput (k tokens / sec)", color="#2c4a7a")
    ax2_r.set_ylabel("Final Validation Loss", color="#a81d1d")
    ax2.set_ylim(0, max(tps_list) * 1.2)
    ax2_r.set_ylim(1.4, max(val_list) * 1.15)
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "batch_size_sweep.png"))
    plt.close(fig)


def plot_ablations(lr_data: dict, abl_data: dict) -> None:
    baseline = lr_data["lr_sweep"]["lr_3e-03"]
    entries = [
        ("Baseline (Pre-Norm + RoPE + SwiGLU)", baseline, "#1f77b4", "-"),
        ("Weight Tying (Bonus)", abl_data.get("weight_tying"), "#17becf", "--"),
        ("Post-Norm (RMSNorm)", abl_data.get("post_norm"), "#2ca02c", "-"),
        ("SiLU FFN (d_ff=2048, matched params)", abl_data.get("silu_ffn"), "#9467bd", "-"),
        ("NoPE (No Positional Embeddings)", abl_data.get("nope"), "#ff7f0e", "-"),
        ("No RMSNorm (Low LR=6e-4)", abl_data.get("no_rmsnorm_low_lr"), "#8c564b", "-."),
        ("No RMSNorm (Base LR=3e-3)", abl_data.get("no_rmsnorm_base_lr"), "#d62728", ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    bar_labels, bar_vals, bar_colors = [], [], []
    for label, run, color, ls in entries:
        if not run:
            continue
        xs, ys = extract_curve(run, "val_loss")
        final_v = run.get("final_val_loss")
        if run.get("diverged"):
            if len(xs) > 0:
                ax1.plot(xs, ys, label=f"{label} (diverged @ step {run['final_step']})",
                         color=color, linestyle=ls, linewidth=2.0, marker="x", markersize=5)
            else:
                ax1.plot([], [], label=f"{label} (diverged @ step {run['final_step']})",
                         color=color, linestyle=ls, linewidth=2.0)
        else:
            lw = 2.5 if label.startswith("Baseline") else 1.8
            ax1.plot(xs, ys, label=f"{label} ({final_v:.4f})",
                     color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.0)
            short = label.split(" (")[0]
            if "Low LR" in label:
                short = "No RMSNorm\n(LR=6e-4)"
            bar_labels.append(short)
            bar_vals.append(final_v)
            bar_colors.append(color)

    ax1.set_title("Architecture Ablations: Validation Loss vs. Tokens (40.96M)")
    ax1.set_xlabel("Tokens Processed (Millions)")
    ax1.set_ylabel("Validation Cross-Entropy Loss")
    ax1.set_ylim(1.5, 3.2)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8)

    y_pos = np.arange(len(bar_labels))
    ax2.barh(y_pos, bar_vals, color=bar_colors, alpha=0.88, height=0.58)
    ax2.axvline(baseline["final_val_loss"], color="#1f77b4", linestyle="--", linewidth=1.1, alpha=0.7)
    for i, v in enumerate(bar_vals):
        delta = v - baseline["final_val_loss"]
        sign = "+" if delta > 0 else ""
        tag = f"{v:.4f}" if i == 0 else f"{v:.4f} ({sign}{delta:.4f})"
        ax2.text(v + 0.015, i, tag, va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(bar_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(1.5, max(bar_vals) + 0.25)
    ax2.set_title("Final Validation Loss at 40.96M Tokens (Converged Runs)")
    ax2.set_xlabel("Final Validation Cross-Entropy Loss")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "ablations.png"))
    plt.close(fig)


def plot_owt_vs_ts(lr_data: dict, owt_data: dict) -> None:
    ts_run = lr_data["lr_sweep"]["lr_3e-03"]
    owt_run = owt_data["owt_run"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    for name, run, color in [
        ("TinyStories (10K vocab, 22.7M total / 12.5M non-emb)", ts_run, "#1f77b4"),
        ("OpenWebText (32K vocab, 45.2M total / 12.5M non-emb)", owt_run, "#d62728"),
    ]:
        xt, yt = extract_curve(run, "train_loss")
        xv, yv = extract_curve(run, "val_loss")
        ax1.plot(xv, yv, label=f"{name} — Val ({run['final_val_loss']:.3f})",
                 color=color, linewidth=2.2, marker="o", markersize=3.5)
        ax1.plot(xt, yt, label=f"{name.split(' (')[0]} — Train",
                 color=color, linewidth=1.4, linestyle="--", alpha=0.75)

    ax1.set_title("TinyStories vs. OpenWebText: Loss Curves (40.96M Tokens, LR=3e-3)")
    ax1.set_xlabel("Tokens Processed (Millions)")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    # Right panel: Perplexity trajectory on log scale
    for name, run, color in [
        ("TinyStories Val Perplexity", ts_run, "#1f77b4"),
        ("OpenWebText Val Perplexity", owt_run, "#d62728"),
    ]:
        xv, yv = extract_curve(run, "val_loss")
        ppls = np.exp(yv)
        ax2.plot(xv, ppls, label=f"{name} (final {ppls[-1]:.1f})",
                 color=color, linewidth=2.2, marker="s", markersize=3.8)
    ax2.set_yscale("log")
    ax2.set_title("Validation Perplexity vs. Tokens (Log Scale)")
    ax2.set_xlabel("Tokens Processed (Millions)")
    ax2.set_ylabel("Validation Perplexity (exp(loss))")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "owt_vs_tinystories.png"))
    plt.close(fig)


def main() -> None:
    lr_data = load_json("lr_sweep_results.json")
    bs_data = load_json("batch_size_results.json")
    abl_data = load_json("ablation_results.json")
    owt_data = load_json("owt_results.json")

    plot_lr_sweep(lr_data)
    plot_batch_size_sweep(bs_data)
    plot_ablations(lr_data, abl_data)
    plot_owt_vs_ts(lr_data, owt_data)
    print("Generated all 4 plots in results/:")
    for fn in ["lr_sweep.png", "batch_size_sweep.png", "ablations.png", "owt_vs_tinystories.png"]:
        p = os.path.join(RESULTS_DIR, fn)
        print(f"  {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
