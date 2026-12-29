from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
single = json.loads((RESULTS / "single_gpu_benchmarks.json").read_text())
multi = json.loads((RESULTS / "multi_gpu_benchmarks.json").read_text())

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, bbox_inches="tight")
    plt.close(fig)


def model_plot():
    e2e = single["e2e_benchmark"]
    models = list(e2e)
    x = np.arange(len(models))
    w = 0.36
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    colors = {"fp32": "#3569a8", "bf16": "#e07a2f"}
    for ax, mode, title in [
        (axes[0, 0], "fwd", "Forward Pass Latency"),
        (axes[0, 1], "fwd_bwd", "Forward + Backward Latency"),
        (axes[0, 2], "full", "Full Training Step Latency"),
    ]:
        for j, p in enumerate(["fp32", "bf16"]):
            vals = [e2e[m][p][mode] for m in models]
            ax.bar(x + (j - 0.5) * w, [v.get("mean_ms", np.nan) for v in vals], w,
                   yerr=[v.get("std_ms", 0) for v in vals], capsize=2, color=colors[p], label=p.upper())
        ax.set_xticks(x, models)
        ax.set_yscale("log")
        ax.set_xlabel("Model size")
        ax.set_ylabel("Latency (ms, log scale)")
        ax.set_title(title + " (context 512)")
        ax.legend()

    ax = axes[1, 0]
    for j, p in enumerate(["fp32", "bf16"]):
        ax.bar(x + (j - 0.5) * w, [e2e[m][p]["full"].get("peak_mem_gib", np.nan) for m in models], w,
               color=colors[p], label=p.upper())
    ax.set_xticks(x, models)
    ax.set_xlabel("Model size")
    ax.set_ylabel("Peak allocated memory (GiB)")
    ax.set_title("Full Training Step Peak Memory")
    ax.legend()

    gc = single["gradient_checkpointing"]
    series = [
        ("xl_bf16_512", "XL, BF16, context 512", "#3569a8"),
        ("xl_bf16_1024", "XL, BF16, context 1024", "#4c956c"),
        ("medium_fp32_1024", "Medium, FP32, context 1024", "#e07a2f"),
    ]
    keys = ["none", "1", "2", "4", "6", "8", "16"]
    for ax, field, ylabel, title in [
        (axes[1, 1], "peak_mem_gib", "Peak allocated memory (GiB)", "Gradient Checkpointing Memory"),
        (axes[1, 2], "mean_ms", "Training step latency (ms)", "Gradient Checkpointing Step Time"),
    ]:
        for label, name, color in series:
            ax.plot(range(len(keys)), [gc[label][k].get(field, np.nan) for k in keys], marker="o", color=color, label=name)
        if field == "peak_mem_gib":
            ax.axhline(79.3, color="gray", linestyle="--", linewidth=1, label="GPU capacity")
        ax.set_xticks(range(len(keys)), ["None" if k == "none" else k for k in keys])
        ax.set_xlabel("Checkpoint segment size (blocks); gaps are OOM")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Transformer Benchmarks on NVIDIA A100-SXM4-80GB", fontsize=15)
    save(fig, "model_benchmark_fp32_bf16.png")


def flash_plot():
    rows = single["flash_benchmarking"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for i, p in enumerate(["bfloat16", "float32"]):
        ds = [r for r in rows if r["precision"] == p and r["d_model"] == 64]
        seq = [r["seq_len"] for r in ds]
        for j, (phase, title) in enumerate([("fwd_ms", "Forward"), ("bwd_ms", "Backward"), ("e2e_ms", "Forward + Backward")]):
            ax = axes[i, j]
            for impl, label, marker in [
                ("pytorch_naive", "Naive PyTorch", "o"),
                ("flash_pytorch", "FlashAttention (PyTorch)", "s"),
                ("flash_triton", "FlashAttention (Triton)", "^"),
            ]:
                ys = [r[impl].get(phase, np.nan) for r in ds]
                ax.plot(seq, ys, marker=marker, label=label)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("Sequence length")
            ax.set_ylabel("Latency (ms)")
            ax.set_title(f"{title}, {('BF16' if p == 'bfloat16' else 'FP32')}, d=64")
            ax.legend(fontsize=8)
        ax = axes[i, 3]
        for d in [16, 32, 64, 128]:
            ds = [r for r in rows if r["precision"] == p and r["d_model"] == d]
            ys = []
            for r in ds:
                a = r["pytorch_naive"].get("e2e_ms")
                b = r["flash_triton"].get("e2e_ms")
                ys.append(a / b if a and b else np.nan)
            ax.plot([r["seq_len"] for r in ds], ys, marker="o", label=f"d={d}")
        ax.axhline(1, color="gray", linestyle="--", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Sequence length")
        ax.set_ylabel("Naive latency / Triton latency")
        ax.set_title(f"Triton End-to-End Speedup, {('BF16' if p == 'bfloat16' else 'FP32')}")
        ax.legend(fontsize=8)
    fig.suptitle("Causal FlashAttention Benchmarks on NVIDIA A100-SXM4-80GB (batch size 1)", fontsize=15)
    save(fig, "flash_attention_benchmark.png")


def allreduce_plot():
    series = []
    for n in [2, 4]:
        d = multi[f"allreduce_{n}gpu_t4"]
        series.append((f"{n}x T4 NCCL (GPU)", d["nccl"], "-", "o"))
        series.append((f"{n}x T4 Gloo (CPU)", d["gloo"], "--", "s"))
    series.append(("2x A100 NCCL (GPU)", multi["ddp_fsdp_2gpu_a100"]["results"]["allreduce_2xA100_nccl"], ":", "D"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for label, data, ls, marker in series:
        vals = list(data.values())
        sizes = [v["size_mb"] for v in vals]
        for ax, key in zip(axes, ["mean_ms", "algbw_gbs", "busbw_gbs"]):
            ax.plot(sizes, [v[key] for v in vals], linestyle=ls, marker=marker, label=label)
    for ax, title, ylabel in zip(
        axes,
        ["All-Reduce Latency", "Algorithm Bandwidth", "Bus Bandwidth"],
        ["Latency (ms)", "Bandwidth (GB/s)", "Bandwidth (GB/s)"],
    ):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([1, 10, 100, 1024], ["1", "10", "100", "1024"])
        ax.set_xlabel("FP32 payload size (MiB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Single-Node All-Reduce: Gloo vs. NCCL", fontsize=15)
    save(fig, "allreduce_bandwidth.png")


DIST_LABELS = {
    "naive_ddp_fp32": "Naive DDP",
    "flat_ddp_fp32": "Flat-gradient DDP",
    "overlap_ddp_fp32": "Overlap DDP",
    "bucketed_ddp_1MB_fp32": "Bucketed DDP (1 MB)",
    "bucketed_ddp_10MB_fp32": "Bucketed DDP (10 MB)",
    "bucketed_ddp_100MB_fp32": "Bucketed DDP (100 MB)",
    "bucketed_ddp_1000MB_fp32": "Bucketed DDP (1000 MB)",
    "ddp_sharded_opt_fp32": "DDP + sharded optimizer",
    "fsdp_fp32": "FSDP",
    "fsdp_bf16": "FSDP (BF16 compute)",
}


def distributed_plot():
    d = multi["ddp_fsdp_2gpu_a100"]["results"]
    keys = list(DIST_LABELS)
    y = np.arange(len(keys))
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), sharey=True)
    ax = axes[0]
    vals = [d[k].get("step_mean_ms", np.nan) for k in keys]
    ax.barh(y, vals, color="#3569a8", xerr=[d[k].get("step_std_ms", 0) for k in keys])
    for i, k in enumerate(keys):
        if d[k].get("oom"):
            ax.text(30, i, "OOM", va="center", color="#b22222", fontweight="bold")
    ax.set_yticks(y, [DIST_LABELS[k] for k in keys])
    ax.set_xlabel("Time (ms)")
    ax.set_title("Training Step Time")

    ax = axes[1]
    ax.barh(y, [d[k].get("comm_mean_ms", np.nan) for k in keys], color="#e07a2f")
    for i, k in enumerate(keys):
        if d[k].get("oom"):
            ax.text(2, i, "OOM", va="center", color="#b22222", fontweight="bold")
    ax.set_xlabel("Time (ms)")
    ax.set_title("Communication / Synchronization After Backward")

    ax = axes[2]
    ax.barh(y - 0.19, [d[k].get("peak_mem_gib", np.nan) for k in keys], height=0.38, color="#4c956c", label="Peak memory")
    ax.barh(y + 0.19, [d[k].get("mem_before_opt_gib", np.nan) for k in keys], height=0.38, color="#a3c4bc", label="Before optimizer step")
    for i, k in enumerate(keys):
        if d[k].get("oom"):
            ax.text(1, i, "OOM", va="center", color="#b22222", fontweight="bold")
    ax.axvline(79.3, color="gray", linestyle="--", linewidth=1, label="GPU capacity")
    ax.set_xlabel("Memory per GPU (GiB)")
    ax.set_title("GPU Memory")
    ax.legend(fontsize=8, loc="lower right")
    axes[0].invert_yaxis()
    fig.suptitle("Distributed Training of the XL Model on 2x NVIDIA A100-SXM4-80GB", fontsize=15)
    save(fig, "ddp_fsdp_comparison.png")


def timeline_plot():
    tl = single["memory_profiling"]["active_timeline_xl_bf16_512"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, mode, title in [(axes[0], "fwd", "Inference Forward Pass"), (axes[1], "full", "First Full Training Step")]:
        pts = tl[mode]
        ax.plot(range(len(pts)), [p["alloc_gib"] for p in pts], marker="o", color="#3569a8")
        ax.fill_between(range(len(pts)), [p["alloc_gib"] for p in pts], alpha=0.15, color="#3569a8")
        ax.set_xticks(range(len(pts)), [p["stage"].replace("fwd_L", "Forward L").replace("bwd_L", "Backward L").replace("_", " ").capitalize()
                                      if not p["stage"].startswith(("fwd_L", "bwd_L")) else p["stage"].replace("fwd_L", "Forward L").replace("bwd_L", "Backward L") for p in pts],
                      rotation=45, ha="right")
        ax.set_ylabel("Allocated memory (GiB)")
        ax.set_ylim(bottom=0)
        ax.set_title(title)
    fig.suptitle("Sampled Memory Timeline: XL Model, BF16, Context 512", fontsize=15)
    save(fig, "memory_timeline.png")


if __name__ == "__main__":
    model_plot()
    flash_plot()
    allreduce_plot()
    distributed_plot()
    timeline_plot()
    print("Saved plots to", RESULTS)
