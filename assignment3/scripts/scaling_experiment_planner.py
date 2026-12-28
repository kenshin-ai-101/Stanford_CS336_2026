"""Problem 2 (scaling_laws): 12 B200-hour experimental design & 48 B200-hour prediction pipeline.

By default runs in offline surrogate mode (since http://hyperturing.stanford.edu:8000 requires
an 8-digit Stanford student ID and Stanford VPN). Pass --live with A3_API_KEY set to query the
hosted Stanford API directly.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from cs336_scaling.scaling_laws import (
    SCALING_BUDGET_SECONDS,
    TARGET_BUDGET_SECONDS,
    SurrogateTrainingAPI,
    build_final_submission_from_fit,
    estimate_non_embedding_params,
    fit_parametric_chinchilla_loss,
    plan_scaling_experiments,
    run_live_experiment_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan and run CS336 A3 scaling experiments.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Submit planned experiments to the live Stanford API (requires A3_API_KEY).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plan = plan_scaling_experiments(total_budget_seconds=SCALING_BUDGET_SECONDS)
    total_reserved = sum(p.training_config.max_runtime_seconds for p in plan)
    assert total_reserved <= SCALING_BUDGET_SECONDS, (
        f"Plan exceeds 12h budget: {total_reserved} > {SCALING_BUDGET_SECONDS}"
    )

    if args.live:
        runs = run_live_experiment_plan(
            plan,
            cache_path=args.out_dir / "live_experiment_runs.json",
        )
        mode = "live_stanford_api"
    else:
        surrogate = SurrogateTrainingAPI(seed=42)
        runs = [surrogate.evaluate(p.training_config) for p in plan]
        mode = "offline_surrogate"

    fit = fit_parametric_chinchilla_loss(runs)
    submission = build_final_submission_from_fit(
        fit,
        target_budget_seconds=TARGET_BUDGET_SECONDS,
    )
    sub_arch = submission.training_config.architecture_config
    sub_n = estimate_non_embedding_params(sub_arch.num_hidden_layers, sub_arch.hidden_size)

    output = {
        "mode": mode,
        "num_planned_experiments": len(plan),
        "total_reserved_seconds": total_reserved,
        "total_reserved_hours": total_reserved / 3600.0,
        "budget_cap_seconds": SCALING_BUDGET_SECONDS,
        "stage_counts": {
            stage: sum(1 for p in plan if p.stage == stage)
            for stage in sorted({p.stage for p in plan})
        },
        "fitted_parametric_law": asdict(fit),
        "target_48h_submission": {
            "non_embedding_params": sub_n,
            "total_train_tokens": submission.training_config.total_train_tokens,
            "tokens_per_param": submission.training_config.total_train_tokens / sub_n,
            "predicted_final_loss": submission.predicted_final_loss,
            "training_config": submission.training_config.model_dump(mode="json"),
        },
    }
    out_path = args.out_dir / "experiment_plan.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(f"=== Scaling Experiment Planner ({mode}) ===")
    print(
        f"Planned {len(plan)} experiments reserving {total_reserved:.0f}s "
        f"({total_reserved / 3600.0:.2f} / 12.00 B200-hours)"
    )
    print(f"Stage breakdown: {output['stage_counts']}")
    print(
        f"Fitted Chinchilla law: L(N,D) = {fit.e:.4f} + {fit.a:.2f}/N^{fit.alpha:.4f} "
        f"+ {fit.b:.2f}/D^{fit.beta:.4f} (RMSE={fit.rmse:.5f})"
    )
    print(
        f"48 B200-hour predicted optimal config: N_non_emb={sub_n / 1e9:.2f}B "
        f"(L={sub_arch.num_hidden_layers}, d={sub_arch.hidden_size}, "
        f"heads={sub_arch.num_attention_heads}, ff={sub_arch.intermediate_size}), "
        f"D={submission.training_config.total_train_tokens / 1e9:.2f}B tokens "
        f"({submission.training_config.total_train_tokens / sub_n:.1f} tok/param), "
        f"predicted_val_loss={submission.predicted_final_loss:.4f}"
    )
    print(f"Saved plan and validated FinalSubmissionRequest to {out_path}")


if __name__ == "__main__":
    main()
