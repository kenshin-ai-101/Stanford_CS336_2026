"""Generate English PNG plots for Assignment 4 from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def plot_funnel(p: dict) -> None:
    funnel = p["funnel"]
    labels = [
        "Raw CC WET documents",
        "Language ID (English, p>=0.65)",
        "Gopher quality rules",
        "NSFW / toxic filter",
        f"Quality classifier (wiki-prob >= {p['quality_threshold_chosen']})",
        "PII masking (rewrites only)",
        "Exact line deduplication",
        "MinHash + LSH deduplication",
    ]
    docs = [f["docs"] for f in funnel]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    bars = ax.barh(range(len(docs))[::-1], docs, color="#4c72b0")
    for b, f in zip(bars, funnel):
        ax.text(b.get_width() * 1.05, b.get_y() + b.get_height() / 2, f"{f['docs']:,} docs ({100 * f['retention_vs_raw_docs']:.1f}% of raw)", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 2e6)
    ax.set_yticks(range(len(docs))[::-1])
    ax.set_yticklabels(labels[: len(docs)], fontsize=9)
    ax.set_xlabel("Documents retained (log scale)")
    ax.set_title("Assignment 4 Filtering Funnel on 9 Common Crawl WET Files (CC-MAIN-2026-12)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "filtering_funnel.png", dpi=150)
    plt.close(fig)


def plot_quality(p: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ev = p["quality_eval"]
    bins = [i / 20 for i in range(21)]
    centers = [(bins[i] + bins[i + 1]) / 2 for i in range(20)]
    ax = axes[0]
    ax.bar(centers, ev["hist_neg"], width=0.045, alpha=0.7, label="Held-out random CC (negative)", color="#c44e52")
    ax.bar(centers, ev["hist_pos"], width=0.045, alpha=0.7, label="Held-out Wikipedia (positive)", color="#55a868")
    ax.set_yscale("log")
    ax.set_xlabel("Quality classifier score P(wiki)")
    ax.set_ylabel("Held-out documents (log scale)")
    ax.set_title(f"Held-out Score Distribution (ROC AUC = {ev['roc_auc']:.4f})")
    ax.legend(fontsize=8)

    ax = axes[1]
    sweep = ev["sweep"]
    ax.plot([s["threshold"] for s in sweep], [s["precision"] for s in sweep], "o-", label="Precision")
    ax.plot([s["threshold"] for s in sweep], [s["recall"] for s in sweep], "s-", label="Recall")
    ax.plot([s["threshold"] for s in sweep], [s["f1"] for s in sweep], "^-", label="F1")
    ax.set_ylim(0.9, 1.005)
    ax.set_xlabel("Decision threshold on P(wiki)")
    ax.set_ylabel("Score on held-out Wikipedia vs. CC")
    ax.set_title("Held-out Precision / Recall / F1 vs. Threshold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    sens = [s for s in p["quality_threshold_sensitivity_harmless"] if s["threshold"] > 0]
    ax.plot([s["threshold"] for s in sens], [100 * s["retention_of_harmless"] for s in sens], "o-", color="#4c72b0")
    ax.set_xscale("log")
    ax.axhspan(10, 25, color="green", alpha=0.1, label="Target band: 10-25% retained")
    chosen = p["quality_threshold_chosen"]
    ax.axvline(chosen, color="red", linestyle="--", label=f"Chosen threshold = {chosen}")
    ax.axvline(0.5, color="gray", linestyle=":", label="Default threshold = 0.5")
    ax.set_xlabel("Quality threshold on P(wiki) (log scale)")
    ax.set_ylabel("% of English docs surviving Gopher + harmful filters")
    ax.set_title("Threshold Sensitivity on Common Crawl")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "quality_classifier.png", dpi=150)
    plt.close(fig)


def plot_dedup(p: dict) -> None:
    e = p["exact_dedup"]
    m = p["minhash"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = ["Exact line dedup: lines", "Exact line dedup: bytes", "MinHash dedup: documents", "MinHash dedup: bytes"]
    vals = [100 * e["line_retention"], 100 * e["byte_retention_including_emptied"], 100 * m["doc_retention"], 100 * m["byte_retention"]]
    bars = ax.bar(names, vals, color=["#4c72b0", "#4c72b0", "#dd8452", "#dd8452"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Retention (%)")
    ax.set_title("Deduplication Impact on the Quality-Filtered Corpus")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "deduplication_impact.png", dpi=150)
    plt.close(fig)


def plot_lm(lm: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    names = {"unfiltered_english": "Unfiltered English CC baseline", "filtered_dedup": "Filtered + deduplicated pipeline output"}
    colors = {"unfiltered_english": "#c44e52", "filtered_dedup": "#4c72b0"}
    markers = {"unfiltered_english": "o", "filtered_dedup": "s"}
    for key, run in lm["runs"].items():
        c = run["curve"]
        xs = [pt["tokens"] / 1e6 for pt in c]
        axes[0].plot(xs, [pt["val_loss"] for pt in c], marker=markers[key], label=names[key], color=colors[key])
        axes[1].plot(xs[1:], [c2["val_loss"] for c2 in c[1:]], marker=markers[key], label=names[key], color=colors[key])
        axes[2].plot(xs[1:], [c2["val_ppl"] for c2 in c[1:]], marker=markers[key], label=names[key], color=colors[key])
    titles = ["Validation loss (all evaluations)", "Validation loss after initialization", "Validation perplexity after initialization"]
    ylabels = ["Validation cross-entropy loss (nats/token)", "Validation cross-entropy loss (nats/token)", "Validation perplexity"]
    for ax, title, ylab in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_xlabel("Training tokens seen (millions)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[2].set_yscale("log")
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[2].set_yticks([150, 200, 300, 400, 600, 800])
    fig.suptitle("Paloma C4 100 Domains Validation: Filtered vs. Unfiltered Training Data")
    fig.tight_layout()
    fig.savefig(RES / "lm_filtered_vs_unfiltered.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = json.loads((RES / "pipeline_results.json").read_text())
    plot_funnel(p)
    plot_quality(p)
    plot_dedup(p)
    lm_path = RES / "lm_training.json"
    if lm_path.exists():
        plot_lm(json.loads(lm_path.read_text()))
    print("plots written to", RES)


if __name__ == "__main__":
    main()
