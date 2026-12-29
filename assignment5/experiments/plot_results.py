"""Generate English plots for CS336 Assignment 5 (Alignment, main PDF)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def curve(run: dict, key: str, source: str = "val") -> tuple[list[int], list[float]]:
    rows = run["val_logs"] if source == "val" else run["step_logs"]
    return [r["step"] for r in rows], [r[key] for r in rows]


def save(fig, name: str) -> None:
    path = RESULTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print("wrote", path)


def plot_baselines() -> None:
    data = load("prompting_baselines_vllm.json")
    labels = ["question_only", "r1_zero", "r1_zero_three_shot"]
    pretty = ["question_only\n(zero-shot)", "r1_zero\n(zero-shot)", "r1_zero_three_shot\n(few-shot)"]
    cat1 = [data["prompts"][k]["cat1_correct"] for k in labels]
    cat2 = [data["prompts"][k]["cat2_fmt_only"] for k in labels]
    cat3 = [data["prompts"][k]["cat3_unformatted"] for k in labels]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = range(len(labels))
    ax.bar(x, cat1, label="Correct: format=1, answer=1", color="#2a9d8f")
    ax.bar(x, cat2, bottom=cat1, label="Format=1, answer=0", color="#e9c46a")
    bottoms = [a + b for a, b in zip(cat1, cat2)]
    ax.bar(x, cat3, bottom=bottoms, label="Format=0, answer=0", color="#e76f51")
    ax.set_xticks(list(x))
    ax.set_xticklabels(pretty)
    ax.set_ylabel("Number of GSM8K test generations")
    ax.set_title("OLMo-2-0425-1B prompting baselines on GSM8K (n=1319)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    for i, k in enumerate(labels):
        acc = data["prompts"][k]["accuracy"]
        ax.text(i, 1319 + 15, f"acc={acc*100:.2f}%", ha="center", fontsize=8)
    ax.set_ylim(0, 1550)
    save(fig, "prompting_baselines.png")


def plot_grpo_metrics() -> None:
    run = load("grpo_std_s42.json")
    specs = [
        ("loss", "train", "Loss", "grpo_loss.png"),
        ("grad_norm", "train", "Gradient norm", "grpo_grad_norm.png"),
        ("token_entropy", "train", "Token entropy", "grpo_entropy.png"),
        ("train_reward", "train", "Train reward", "grpo_train_reward.png"),
        ("train_format", "train", "Train format reward", "grpo_train_format.png"),
    ]
    for key, source, title, fname in specs:
        xs, ys = curve(run, key, source)
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(xs, ys, color="#1d3557", linewidth=1.8)
        ax.set_xlabel("Rollout step")
        ax.set_ylabel(title)
        ax.set_title(f"Standard on-policy GRPO: {title}")
        ax.grid(True, alpha=0.3)
        save(fig, fname)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs, ys = curve(run, "accuracy", "val")
    ax.plot(xs, [y * 100 for y in ys], marker="o", color="#1d3557", label="Validation accuracy")
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Standard on-policy GRPO: validation accuracy")
    ax.grid(True, alpha=0.3)
    save(fig, "grpo_val_accuracy.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs, ys = curve(run, "format_rate", "val")
    ax.plot(xs, [y * 100 for y in ys], marker="o", color="#457b9d")
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation format rate (%)")
    ax.set_title("Standard on-policy GRPO: validation format reward")
    ax.grid(True, alpha=0.3)
    save(fig, "grpo_val_format.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs, ys = curve(run, "avg_response_len", "val")
    ax.plot(xs, ys, marker="o", color="#6d597a")
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Average validation response length (tokens)")
    ax.set_title("Standard on-policy GRPO: validation response length")
    ax.grid(True, alpha=0.3)
    save(fig, "grpo_val_length.png")


def plot_lr() -> None:
    runs = [
        ("3e-6", load("lr_3e6_s42.json")),
        ("1e-5", load("grpo_std_s42.json")),
        ("3e-5", load("lr_3e5_s42.json")),
        ("1e-4", load("lr_1e4_s42.json")),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    xs = list(range(len(runs)))
    ys = [r["final_val_accuracy"] * 100 for _, r in runs]
    colors = ["#8ecae6", "#219ebc", "#023047", "#d62828"]
    ax.bar(xs, ys, color=colors)
    ax.set_xticks(xs)
    ax.set_xticklabels([name for name, _ in runs])
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Final validation accuracy (%)")
    ax.set_title("Learning-rate sweep for on-policy GRPO (r1_zero)")
    for i, y in enumerate(ys):
        ax.text(i, y + 0.15, f"{y:.2f}%", ha="center", fontsize=8)
    ax.set_ylim(0, max(ys + [1]) * 1.25)
    save(fig, "lr_sweep.png")

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for name, run in runs:
        xs, ys = curve(run, "accuracy", "val")
        ax.plot(xs, [y * 100 for y in ys], marker="o", label=f"lr={name}")
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Validation accuracy versus learning rate")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "lr_sweep_curves.png")


def plot_prompts() -> None:
    runs = [
        ("question_only", load("prompt_qonly_s42.json")),
        ("r1_zero", load("grpo_std_s42.json")),
        ("r1_zero_three_shot", None),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for name, run in runs[:2]:
        xs, ys = curve(run, "accuracy", "val")
        ax.plot(xs, [y * 100 for y in ys], marker="o", label=name)
    # Three-shot run hit the 3600s timeout; points recovered from Modal logs.
    ax.plot([0, 20, 40, 60], [19.14, 35.55, 39.65, 43.55], marker="o", label="r1_zero_three_shot (from logs; 60-step timeout)")
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("GRPO prompt ablation on GSM8K")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "prompt_ablation.png")


def plot_variants() -> None:
    runs = [
        ("GRPO (sequence)", load("grpo_std_s42.json")),
        ("GRPO_constant", load("grpo_const_s42.json")),
        ("Dr. GRPO", load("dr_grpo_s42.json")),
        ("RFT", load("rft_s42.json")),
        ("MaxRL", load("maxrl_s42.json")),
        ("Damped-Std GRPO", load("custom_damped_std_s42.json")),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, run in runs:
        xs, ys = curve(run, "accuracy", "val")
        ax.plot(xs, [y * 100 for y in ys], marker="o", label=name)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("On-policy RL variants on GSM8K (r1_zero)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "rl_variants.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, run in runs:
        xs, ys = curve(run, "avg_response_len", "val")
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Average validation response length (tokens)")
    ax.set_title("Response length across on-policy RL variants")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "rl_variants_length.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, run in runs:
        xs, ys = curve(run, "token_entropy", "train")
        ax.plot(xs, ys, label=name, linewidth=1.5)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Token entropy")
    ax.set_title("Token entropy across on-policy RL variants")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "rl_variants_entropy.png")


def plot_offpolicy() -> None:
    names = [
        ("On-policy GRPO", "grpo_std_s42.json"),
        ("Off-policy naive", "offpolicy_naive_s42.json"),
        ("Off-policy noclip", "offpolicy_noclip_s42.json"),
        ("Off-policy GRPO clip", "offpolicy_clip_s42.json"),
        ("Off-policy GSPO", "offpolicy_gspo_s42.json"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for label, fname in names:
        path = RESULTS / fname
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        xs, ys = curve(run, "accuracy", "val")
        ax.plot(xs, [y * 100 for y in ys], marker="o", label=label)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Off-policy GRPO and clipping variants")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "offpolicy_comparison.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for label, fname in names[1:]:
        path = RESULTS / fname
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        xs, ys = curve(run, "clip_fraction", "train")
        ax.plot(xs, ys, label=label, linewidth=1.5)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Clip fraction")
    ax.set_title("Clip fraction for off-policy runs")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "offpolicy_clip_fraction.png")


def plot_custom() -> None:
    runs = [
        ("GRPO_constant", load("grpo_const_s42.json")),
        ("Dr. GRPO", load("dr_grpo_s42.json")),
        ("Damped-Std GRPO (eps=0.25)", load("custom_damped_std_s42.json")),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for name, run in runs:
        xs, ys = curve(run, "accuracy", "val")
        ax.plot(xs, [y * 100 for y in ys], marker="o", label=name)
    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Custom damped-std estimator versus GRPO baselines")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "custom_estimator.png")


def main() -> None:
    plot_baselines()
    plot_grpo_metrics()
    plot_lr()
    plot_prompts()
    plot_variants()
    plot_offpolicy()
    plot_custom()


if __name__ == "__main__":
    main()
