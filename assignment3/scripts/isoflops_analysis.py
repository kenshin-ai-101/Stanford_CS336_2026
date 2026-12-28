"""Problem 1 (chinchilla_isoflops): Reproduce IsoFLOPs scaling laws on data/isoflops_curves.json.

Generates:
  - results/isoflops_model_size.png     (Deliverable 1a: N_opt(C) extrapolated to 10^24 FLOPs)
  - results/isoflops_dataset_size.png   (Deliverable 1b: D_opt(C) extrapolated to 10^24 FLOPs)
  - results/isoflops_profiles.png       (All 9 IsoFLOPs U-shaped loss profiles)
  - results/isoflops_summary.json       (Machine-readable summary of fits and extrapolations)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cs336_scaling.scaling_laws import (
    IsoFlopRun,
    IsoFlopsAnalysisResult,
    analyze_isoflops,
    load_isoflops_data,
)


def _format_sci(value: float) -> str:
    return f"{value:.3e}"


def _format_human(value: float) -> str:
    if value >= 1e12:
        return f"{value / 1e12:.2f}T"
    if value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    return f"{value:.3e}"


def plot_scaling_law(
    *,
    budgets: np.ndarray,
    values: np.ndarray,
    fit_coeff: float,
    fit_exp: float,
    r_squared: float,
    pred_1e23: float,
    pred_1e24: float,
    ylabel: str,
    title: str,
    output_path: Path,
    color: str,
) -> None:
    """Create a log-log scaling-law plot with data points, fitted curve, and extrapolations."""
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=160)

    c_grid = np.logspace(np.log10(budgets.min() * 0.7), 24.15, 300)
    y_grid = fit_coeff * np.power(c_grid, fit_exp)

    fit_label = (
        f"Power-law fit: {fit_coeff:.3e} * C^{fit_exp:.4f} (R^2={r_squared:.5f})"
    )
    ax.loglog(c_grid, y_grid, color=color, linewidth=2.2, label=fit_label)
    ax.scatter(
        budgets,
        values,
        color="#1f2937",
        s=55,
        zorder=5,
        label="Observed IsoFLOPs optima (argmin)",
    )

    extrap_c = np.array([1e23, 1e24])
    extrap_y = np.array([pred_1e23, pred_1e24])
    ax.scatter(
        extrap_c,
        extrap_y,
        color="#dc2626",
        marker="*",
        s=180,
        zorder=6,
        label=(
            f"Extrapolations: 10^23 ({_format_human(pred_1e23)}), "
            f"10^24 ({_format_human(pred_1e24)})"
        ),
    )

    for c_val, y_val, exp_label in (
        (1e23, pred_1e23, "10^23"),
        (1e24, pred_1e24, "10^24"),
    ):
        ax.annotate(
            f"C={exp_label}\n{_format_human(y_val)}",
            xy=(c_val, y_val),
            xytext=(-58, 12),
            textcoords="offset points",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#dc2626", "alpha": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
        )

    ax.set_xlabel("Compute Budget C (FLOPs)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9.2, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_isoflops_profiles(
    runs: list[IsoFlopRun],
    analysis: IsoFlopsAnalysisResult,
    output_path: Path,
) -> None:
    """Plot all IsoFLOPs U-shaped loss profiles with highlighted argmin optima."""
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=160)
    by_budget: dict[float, list[IsoFlopRun]] = {}
    for run in runs:
        by_budget.setdefault(run.compute_budget, []).append(run)

    budgets = sorted(by_budget)
    cmap = plt.get_cmap("viridis")
    for idx, budget in enumerate(budgets):
        group = sorted(by_budget[budget], key=lambda r: r.parameters)
        color = cmap(idx / max(1, len(budgets) - 1))
        xs = [r.parameters for r in group]
        ys = [r.final_loss for r in group]
        ax.plot(xs, ys, marker="o", linewidth=1.6, markersize=4.5, color=color, label=f"C={budget:.0e}")

    opt_x = [o.optimal_parameters for o in analysis.optima_argmin]
    opt_y = [o.min_loss for o in analysis.optima_argmin]
    ax.plot(
        opt_x,
        opt_y,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        marker="*",
        markersize=10,
        zorder=6,
        label="Compute-optimal frontier",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Model Size N (Parameters)", fontsize=11)
    ax.set_ylabel("Final Training Loss L", fontsize=11)
    ax.set_title("IsoFLOPs Loss Profiles Across Compute Budgets", fontsize=12.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Chinchilla IsoFLOPs scaling laws.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "isoflops_curves.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_isoflops_data(args.data)
    analysis = analyze_isoflops(runs)

    budgets = np.array([o.compute_budget for o in analysis.optima_argmin])
    n_opts = np.array([o.optimal_parameters for o in analysis.optima_argmin])
    d_opts = np.array([o.optimal_tokens for o in analysis.optima_argmin])

    n_1e23 = float(analysis.n_fit.predict(1e23))
    n_1e24 = float(analysis.n_fit.predict(1e24))
    d_1e23 = float(analysis.d_fit.predict(1e23))
    d_1e24 = float(analysis.d_fit.predict(1e24))
    l_1e23 = float(analysis.loss_fit.predict(1e23))
    l_1e24 = float(analysis.loss_fit.predict(1e24))

    n_q_1e23 = float(analysis.n_fit_quadratic.predict(1e23))
    n_q_1e24 = float(analysis.n_fit_quadratic.predict(1e24))
    d_q_1e23 = float(analysis.d_fit_quadratic.predict(1e23))
    d_q_1e24 = float(analysis.d_fit_quadratic.predict(1e24))

    p_n23, p_d23, p_l23 = analysis.parametric_fit.optimal_allocation(1e23)
    p_n24, p_d24, p_l24 = analysis.parametric_fit.optimal_allocation(1e24)

    plot_scaling_law(
        budgets=budgets,
        values=n_opts,
        fit_coeff=analysis.n_fit.coefficient,
        fit_exp=analysis.n_fit.exponent,
        r_squared=analysis.n_fit.r_squared,
        pred_1e23=n_1e23,
        pred_1e24=n_1e24,
        ylabel="Compute-Optimal Model Size N_opt (Parameters)",
        title="IsoFLOPs Scaling Law: Optimal Model Size vs. Compute Budget",
        output_path=args.out_dir / "isoflops_model_size.png",
        color="#2563eb",
    )
    plot_scaling_law(
        budgets=budgets,
        values=d_opts,
        fit_coeff=analysis.d_fit.coefficient,
        fit_exp=analysis.d_fit.exponent,
        r_squared=analysis.d_fit.r_squared,
        pred_1e23=d_1e23,
        pred_1e24=d_1e24,
        ylabel="Compute-Optimal Dataset Size D_opt (Tokens)",
        title="IsoFLOPs Scaling Law: Optimal Dataset Size vs. Compute Budget",
        output_path=args.out_dir / "isoflops_dataset_size.png",
        color="#059669",
    )
    plot_isoflops_profiles(runs, analysis, args.out_dir / "isoflops_profiles.png")

    summary = {
        "num_runs": len(runs),
        "num_budgets": len(analysis.optima_argmin),
        "optima_argmin": [asdict(o) for o in analysis.optima_argmin],
        "n_fit_argmin": asdict(analysis.n_fit),
        "d_fit_argmin": asdict(analysis.d_fit),
        "n_fit_quadratic": asdict(analysis.n_fit_quadratic),
        "d_fit_quadratic": asdict(analysis.d_fit_quadratic),
        "loss_fit": asdict(analysis.loss_fit),
        "parametric_fit": asdict(analysis.parametric_fit),
        "predictions": {
            "1e23": {
                "N_opt_argmin": n_1e23,
                "D_opt_argmin": d_1e23,
                "L_opt_powerlaw": l_1e23,
                "N_opt_quadratic": n_q_1e23,
                "D_opt_quadratic": d_q_1e23,
                "N_opt_parametric": p_n23,
                "D_opt_parametric": p_d23,
                "L_opt_parametric": p_l23,
            },
            "1e24": {
                "N_opt_argmin": n_1e24,
                "D_opt_argmin": d_1e24,
                "L_opt_powerlaw": l_1e24,
                "N_opt_quadratic": n_q_1e24,
                "D_opt_quadratic": d_q_1e24,
                "N_opt_parametric": p_n24,
                "D_opt_parametric": p_d24,
                "L_opt_parametric": p_l24,
            },
        },
    }
    summary_path = args.out_dir / "isoflops_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== IsoFLOPs Optima (argmin per compute budget) ===")
    for o in analysis.optima_argmin:
        print(
            f"  C={o.compute_budget:.1e} | N_opt={o.optimal_parameters:.3e} ({_format_human(o.optimal_parameters)})"
            f" | D_opt={o.optimal_tokens:.3e} ({_format_human(o.optimal_tokens)}) | L={o.min_loss:.4f}"
        )

    print("\n=== Power-Law Fits (argmin, recommended by handout) ===")
    print(
        f"  N_opt(C) = {analysis.n_fit.coefficient:.6e} * C^{analysis.n_fit.exponent:.6f}"
        f"  (R^2={analysis.n_fit.r_squared:.6f})"
    )
    print(
        f"  D_opt(C) = {analysis.d_fit.coefficient:.6e} * C^{analysis.d_fit.exponent:.6f}"
        f"  (R^2={analysis.d_fit.r_squared:.6f})"
    )
    print(f"  Exponent sum a + b = {analysis.n_fit.exponent + analysis.d_fit.exponent:.6f}")

    print("\n=== Extrapolated Predictions ===")
    print(
        f"  (a) Model size:   10^23 FLOPs -> {_format_sci(n_1e23)} ({_format_human(n_1e23)} params);"
        f" 10^24 FLOPs -> {_format_sci(n_1e24)} ({_format_human(n_1e24)} params)"
    )
    print(
        f"  (b) Dataset size: 10^23 FLOPs -> {_format_sci(d_1e23)} ({_format_human(d_1e23)} tokens);"
        f" 10^24 FLOPs -> {_format_sci(d_1e24)} ({_format_human(d_1e24)} tokens)"
    )
    print(
        f"  (c) Quadratic-fit check: N(10^23)={_format_human(n_q_1e23)}, N(10^24)={_format_human(n_q_1e24)};"
        f" D(10^23)={_format_human(d_q_1e23)}, D(10^24)={_format_human(d_q_1e24)}"
    )
    print(
        f"  (d) Parametric Chinchilla L(N,D) = {analysis.parametric_fit.e:.4f} + "
        f"{analysis.parametric_fit.a:.2f}/N^{analysis.parametric_fit.alpha:.4f} + "
        f"{analysis.parametric_fit.b:.2f}/D^{analysis.parametric_fit.beta:.4f} "
        f"(RMSE={analysis.parametric_fit.rmse:.5f})"
    )
    print(
        f"      Parametric optima: 10^23 -> N={_format_human(p_n23)}, D={_format_human(p_d23)}, L={p_l23:.4f};"
        f" 10^24 -> N={_format_human(p_n24)}, D={_format_human(p_d24)}, L={p_l24:.4f}"
    )
    print(f"\nSaved plots and summary JSON to {args.out_dir}")


if __name__ == "__main__":
    main()
