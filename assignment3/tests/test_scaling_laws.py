"""Comprehensive unit and integration tests for CS336 Assignment 3 scaling laws."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cs336_scaling import client
from cs336_scaling.scaling_laws import (
    SCALING_BUDGET_SECONDS,
    TARGET_BUDGET_SECONDS,
    IsoFlopRun,
    SurrogateTrainingAPI,
    analyze_isoflops,
    build_final_submission_from_fit,
    build_training_config,
    choose_architecture_for_target_params,
    estimate_non_embedding_params,
    estimate_total_params,
    extract_isoflops_optima,
    fit_parametric_chinchilla_loss,
    fit_power_law,
    load_isoflops_data,
    plan_scaling_experiments,
    snap_total_train_tokens,
)
from cs336_scaling.schemas import FinalSubmissionRequest
from cs336_scaling.training.training_config import TrainingConfig

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "isoflops_curves.json"


def test_load_isoflops_data() -> None:
    runs = load_isoflops_data(DATA_PATH)
    assert len(runs) == 72
    budgets = {r.compute_budget for r in runs}
    assert len(budgets) == 9
    assert min(budgets) == pytest.approx(6e18)
    assert max(budgets) == pytest.approx(3e21)
    for run in runs:
        assert run.tokens == pytest.approx(run.compute_budget / (6.0 * run.parameters))


def test_extract_isoflops_optima_argmin_and_quadratic() -> None:
    runs = load_isoflops_data(DATA_PATH)
    opt_argmin = extract_isoflops_optima(runs, method="argmin")
    opt_quad = extract_isoflops_optima(runs, method="quadratic")

    assert len(opt_argmin) == 9
    assert len(opt_quad) == 9
    for i in range(1, len(opt_argmin)):
        assert opt_argmin[i].compute_budget > opt_argmin[i - 1].compute_budget
        assert opt_argmin[i].min_loss < opt_argmin[i - 1].min_loss
        assert opt_quad[i].optimal_parameters > opt_quad[i - 1].optimal_parameters
        assert opt_quad[i].optimal_tokens > opt_quad[i - 1].optimal_tokens
        assert opt_quad[i].min_loss < opt_quad[i - 1].min_loss
    assert opt_argmin[-1].optimal_parameters > opt_argmin[0].optimal_parameters
    assert opt_argmin[-1].optimal_tokens > opt_argmin[0].optimal_tokens


def test_fit_power_law_exact_recovery() -> None:
    xs = [1e18, 1e19, 1e20, 1e21, 1e22]
    ys = [0.25 * (x**0.52) for x in xs]
    fit = fit_power_law(xs, ys)
    assert fit.coefficient == pytest.approx(0.25, rel=1e-6)
    assert fit.exponent == pytest.approx(0.52, rel=1e-6)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)
    assert fit.predict(1e23) == pytest.approx(0.25 * (1e23**0.52), rel=1e-6)


def test_analyze_isoflops_on_official_dataset() -> None:
    runs = load_isoflops_data(DATA_PATH)
    res = analyze_isoflops(runs)

    assert res.n_fit.r_squared > 0.97
    assert res.d_fit.r_squared > 0.98
    assert res.n_fit_quadratic.r_squared > 0.999
    assert res.d_fit_quadratic.r_squared > 0.999
    assert res.n_fit.exponent + res.d_fit.exponent == pytest.approx(1.0, abs=1e-6)
    assert 0.35 < res.n_fit.exponent < 0.65
    assert 0.35 < res.d_fit.exponent < 0.65

    for target_c in (1e23, 1e24):
        n_pred = float(res.n_fit.predict(target_c))
        d_pred = float(res.d_fit.predict(target_c))
        assert 6.0 * n_pred * d_pred == pytest.approx(target_c, rel=1e-4)

    n23_arg = float(res.n_fit.predict(1e23))
    n23_quad = float(res.n_fit_quadratic.predict(1e23))
    p_n23, p_d23, p_l23 = res.parametric_fit.optimal_allocation(1e23)
    assert 0.5 < (n23_quad / n23_arg) < 2.0
    assert 0.5 < (p_n23 / n23_arg) < 2.0
    assert p_d23 > 0
    assert 0.0 < p_l23 < res.optima_argmin[-1].min_loss
    assert res.parametric_fit.rmse < 0.05


def test_architecture_and_training_config_validation() -> None:
    arch = choose_architecture_for_target_params(1e8)
    n_non_emb = estimate_non_embedding_params(arch.num_hidden_layers, arch.hidden_size)
    n_total = estimate_total_params(arch)
    assert n_total > n_non_emb > 0
    assert arch.hidden_size == arch.num_attention_heads * arch.head_dim
    assert arch.num_key_value_heads == arch.num_attention_heads
    assert arch.head_dim % 2 == 0
    assert arch.intermediate_size >= arch.hidden_size

    cfg = build_training_config(
        target_non_emb_params=1e8,
        target_tokens=2e9,
        max_runtime_seconds=180.0,
        train_batch_size=128,
        n_evals=16,
    )
    assert isinstance(cfg, TrainingConfig)
    assert cfg.total_train_tokens % (cfg.seq_len * cfg.train_batch_size) == 0
    assert cfg.total_optimizer_steps % cfg.n_evals == 0
    revalidated = TrainingConfig.model_validate(cfg.model_dump(mode="json"))
    assert revalidated.unique_id == cfg.unique_id


def test_snap_total_train_tokens_respects_bounds() -> None:
    snapped = snap_total_train_tokens(1e6, train_batch_size=128, n_evals=16)
    quantum = 512 * 128 * 16
    assert snapped >= quantum
    assert snapped % quantum == 0
    capped = snap_total_train_tokens(9e12, train_batch_size=128, n_evals=16)
    assert capped <= 500_000_000_000
    assert capped % quantum == 0


def test_plan_scaling_experiments_within_12h_budget() -> None:
    plan = plan_scaling_experiments(total_budget_seconds=SCALING_BUDGET_SECONDS)
    assert len(plan) >= 20
    total_reserved = sum(item.training_config.max_runtime_seconds for item in plan)
    assert total_reserved <= SCALING_BUDGET_SECONDS
    unique_ids = {item.training_config.unique_id for item in plan}
    assert len(unique_ids) == len(plan)
    stages = {item.stage for item in plan}
    assert {"stage1_lr_sweep", "stage2_isoflops", "stage3_confirmation"}.issubset(stages)


def test_surrogate_end_to_end_scaling_workflow() -> None:
    plan = plan_scaling_experiments(total_budget_seconds=SCALING_BUDGET_SECONDS)
    surrogate = SurrogateTrainingAPI(noise_std=0.002, seed=123)
    runs = [surrogate.evaluate(p.training_config) for p in plan]

    fit = fit_parametric_chinchilla_loss(runs)
    assert fit.rmse < 0.05

    submission = build_final_submission_from_fit(
        fit,
        target_budget_seconds=TARGET_BUDGET_SECONDS,
    )
    assert isinstance(submission, FinalSubmissionRequest)
    assert submission.training_config.max_runtime_seconds == TARGET_BUDGET_SECONDS
    assert 1.5 < submission.predicted_final_loss < 4.0

    payload = json.loads(submission.model_dump_json())
    assert FinalSubmissionRequest.model_validate(payload) == submission


def test_client_rejects_missing_or_invalid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "API_KEY", "")
    with pytest.raises(ValueError, match="8 characters"):
        client._api_headers()

    monkeypatch.setattr(client, "API_KEY", "notanid!")
    with pytest.raises(ValueError, match="8 characters"):
        client._api_headers()

    monkeypatch.setattr(client, "API_KEY", "06123456")
    assert client._api_headers() == {"X-API-Key": "06123456"}


def test_fit_power_law_rejects_nonpositive() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        fit_power_law([0.0, 1.0], [1.0, 2.0])


def test_isoflop_run_tokens_property() -> None:
    r = IsoFlopRun(parameters=1e8, compute_budget=6e18, final_loss=3.5)
    assert math.isclose(r.tokens, 1e10)
