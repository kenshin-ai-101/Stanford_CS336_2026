"""Scaling laws fitting, IsoFLOPs analysis, and experiment planning for CS336 Assignment 3."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import curve_fit, least_squares

from cs336_scaling.schemas import FinalSubmissionRequest
from cs336_scaling.training.model.config import BasicTransformerConfig
from cs336_scaling.training.optimizer import AdamWConfig, WarmupCosineDecay
from cs336_scaling.training.training_config import TrainingConfig

# Approximate effective BF16 throughput on a single NVIDIA B200 GPU (~500 TFLOP/s at ~22-25% MFU
# for small-to-medium dense Transformers with seq_len=512). Used only for offline planning/surrogate.
DEFAULT_B200_EFFECTIVE_FLOPS_PER_SEC = 5.0e14
SCALING_BUDGET_SECONDS = 12.0 * 3600.0  # 12 B200-hours = 43,200 s
TARGET_BUDGET_SECONDS = 48.0 * 3600.0  # 48 B200-hours = 172,800 s


@dataclass(frozen=True)
class IsoFlopRun:
    """Single training run record from an IsoFLOPs dataset."""

    parameters: float
    compute_budget: float
    final_loss: float

    @property
    def tokens(self) -> float:
        """Approximate dataset size D = C / (6 N)."""
        return self.compute_budget / (6.0 * self.parameters)


@dataclass(frozen=True)
class IsoFlopOptimum:
    """Compute-optimal (N_opt, D_opt, L_opt) point for one compute budget."""

    compute_budget: float
    optimal_parameters: float
    optimal_tokens: float
    min_loss: float
    method: Literal["argmin", "quadratic"]


@dataclass(frozen=True)
class PowerLawFit:
    """Power-law fit y = coefficient * x^exponent."""

    coefficient: float
    exponent: float
    r_squared: float
    log10_rmse: float

    def predict(self, x: float | np.ndarray) -> float | np.ndarray:
        result = self.coefficient * np.power(x, self.exponent)
        if np.ndim(x) == 0:
            return float(result)
        return result


@dataclass(frozen=True)
class LossScalingFit:
    """Irreducible-loss power law L_opt(C) = e + k * C^(-alpha)."""

    irreducible_loss: float
    coefficient: float
    exponent: float
    rmse: float

    def predict(self, compute_budget: float | np.ndarray) -> float | np.ndarray:
        result = self.irreducible_loss + self.coefficient * np.power(
            compute_budget, -self.exponent
        )
        if np.ndim(compute_budget) == 0:
            return float(result)
        return result


@dataclass(frozen=True)
class ParametricLossFit:
    """Chinchilla Approach 3 parametric loss L(N, D) = E + A / N^alpha + B / D^beta."""

    e: float
    a: float
    alpha: float
    b: float
    beta: float
    rmse: float

    def predict(
        self, n: float | np.ndarray, d: float | np.ndarray
    ) -> float | np.ndarray:
        result = self.e + self.a * np.power(n, -self.alpha) + self.b * np.power(
            d, -self.beta
        )
        if np.ndim(n) == 0 and np.ndim(d) == 0:
            return float(result)
        return result

    def optimal_allocation(self, compute_budget: float) -> tuple[float, float, float]:
        """Return closed-form (N_opt, D_opt, L_opt) minimizing L(N, D) s.t. 6 N D = C."""
        a_exp = self.beta / (self.alpha + self.beta)
        b_exp = self.alpha / (self.alpha + self.beta)
        g = ((self.alpha * self.a) / (self.beta * self.b)) ** (
            1.0 / (self.alpha + self.beta)
        )
        n_opt = g * ((compute_budget / 6.0) ** a_exp)
        d_opt = (1.0 / g) * ((compute_budget / 6.0) ** b_exp)
        l_opt = float(self.predict(n_opt, d_opt))
        return float(n_opt), float(d_opt), l_opt


@dataclass(frozen=True)
class IsoFlopsAnalysisResult:
    """Complete IsoFLOPs and parametric scaling-law analysis output."""

    optima_argmin: list[IsoFlopOptimum]
    optima_quadratic: list[IsoFlopOptimum]
    n_fit: PowerLawFit
    d_fit: PowerLawFit
    n_fit_quadratic: PowerLawFit
    d_fit_quadratic: PowerLawFit
    loss_fit: LossScalingFit
    parametric_fit: ParametricLossFit


def load_isoflops_data(path: str | Path) -> list[IsoFlopRun]:
    """Load IsoFLOPs training runs from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = [
        IsoFlopRun(
            parameters=float(item["parameters"]),
            compute_budget=float(item["compute_budget"]),
            final_loss=float(item["final_loss"]),
        )
        for item in raw
    ]
    if not runs:
        raise ValueError(f"No runs found in {path}")
    return runs


def extract_isoflops_optima(
    runs: list[IsoFlopRun],
    method: Literal["argmin", "quadratic"] = "argmin",
) -> list[IsoFlopOptimum]:
    """Extract the optimal (N_opt, D_opt, L_opt) for each distinct compute budget."""
    by_budget: dict[float, list[IsoFlopRun]] = {}
    for run in runs:
        by_budget.setdefault(run.compute_budget, []).append(run)

    optima: list[IsoFlopOptimum] = []
    for budget in sorted(by_budget):
        group = sorted(by_budget[budget], key=lambda r: r.parameters)
        if method == "argmin":
            best = min(group, key=lambda r: r.final_loss)
            optima.append(
                IsoFlopOptimum(
                    compute_budget=budget,
                    optimal_parameters=best.parameters,
                    optimal_tokens=best.tokens,
                    min_loss=best.final_loss,
                    method="argmin",
                )
            )
        elif method == "quadratic":
            if len(group) < 3:
                best = min(group, key=lambda r: r.final_loss)
                n_opt, l_opt = best.parameters, best.final_loss
            else:
                log_n = np.log10([r.parameters for r in group])
                losses = np.array([r.final_loss for r in group], dtype=float)
                c2, c1, c0 = np.polyfit(log_n, losses, deg=2)
                if c2 > 0:
                    log_n_opt = -c1 / (2.0 * c2)
                    # Clamp to observed range to avoid wild extrapolation on noisy curves
                    log_n_opt = float(np.clip(log_n_opt, log_n.min(), log_n.max()))
                    n_opt = float(10.0**log_n_opt)
                    l_opt = float(c2 * log_n_opt**2 + c1 * log_n_opt + c0)
                else:
                    best = min(group, key=lambda r: r.final_loss)
                    n_opt, l_opt = best.parameters, best.final_loss
            optima.append(
                IsoFlopOptimum(
                    compute_budget=budget,
                    optimal_parameters=n_opt,
                    optimal_tokens=budget / (6.0 * n_opt),
                    min_loss=l_opt,
                    method="quadratic",
                )
            )
        else:
            raise ValueError(f"Unsupported method: {method}")

    return optima


def fit_power_law(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> PowerLawFit:
    """Fit y = k * x^a via curve_fit in log10-log10 space (scale-invariant relative error)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if np.any(x_arr <= 0) or np.any(y_arr <= 0):
        raise ValueError("x and y must be strictly positive for power-law fitting")

    log_x = np.log10(x_arr)
    log_y = np.log10(y_arr)

    def _linear(lx: np.ndarray, log_k: float, exp: float) -> np.ndarray:
        return log_k + exp * lx

    popt, _ = curve_fit(_linear, log_x, log_y, p0=[0.0, 0.5])
    log_k, exp = float(popt[0]), float(popt[1])
    pred_log_y = _linear(log_x, log_k, exp)

    ss_res = float(np.sum((log_y - pred_log_y) ** 2))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    log10_rmse = float(np.sqrt(np.mean((log_y - pred_log_y) ** 2)))

    return PowerLawFit(
        coefficient=float(10.0**log_k),
        exponent=exp,
        r_squared=r_squared,
        log10_rmse=log10_rmse,
    )


def fit_loss_scaling(
    compute_budgets: np.ndarray | list[float],
    min_losses: np.ndarray | list[float],
) -> LossScalingFit:
    """Fit L_opt(C) = E + k * C^(-alpha) via nonlinear least squares."""
    c_arr = np.asarray(compute_budgets, dtype=float)
    l_arr = np.asarray(min_losses, dtype=float)
    c_scale = float(np.median(c_arr))
    c_norm = c_arr / c_scale

    def _residuals(params: np.ndarray) -> np.ndarray:
        e = np.exp(params[0])
        k_scaled = np.exp(params[1])
        alpha = np.exp(params[2])
        pred = e + k_scaled * np.power(c_norm, -alpha)
        return pred - l_arr

    init_e = max(0.5, float(l_arr.min()) * 0.5)
    init_k = max(0.5, float(l_arr.max()) - init_e)
    res = least_squares(
        _residuals,
        x0=np.log([init_e, init_k, 0.1]),
        method="trf",
        max_nfev=10_000,
    )
    e = float(np.exp(res.x[0]))
    k_scaled = float(np.exp(res.x[1]))
    alpha = float(np.exp(res.x[2]))
    k = float(k_scaled * (c_scale**alpha))
    preds = e + k * np.power(c_arr, -alpha)
    rmse = float(np.sqrt(np.mean((preds - l_arr) ** 2)))
    return LossScalingFit(
        irreducible_loss=e,
        coefficient=k,
        exponent=alpha,
        rmse=rmse,
    )


def fit_parametric_chinchilla_loss(runs: list[IsoFlopRun]) -> ParametricLossFit:
    """Fit L(N, D) = E + A / N^alpha + B / D^beta using multi-start Huber least squares."""
    n_arr = np.array([r.parameters for r in runs], dtype=float)
    d_arr = np.array([r.tokens for r in runs], dtype=float)
    l_arr = np.array([r.final_loss for r in runs], dtype=float)

    n_scale = float(np.median(n_arr))
    d_scale = float(np.median(d_arr))
    n_norm = n_arr / n_scale
    d_norm = d_arr / d_scale

    def _residuals(params: np.ndarray) -> np.ndarray:
        e, a_s, alpha, b_s, beta = np.exp(params)
        pred = e + a_s * np.power(n_norm, -alpha) + b_s * np.power(d_norm, -beta)
        return pred - l_arr

    best_res = None
    starts = [
        [1.5, 1.5, 0.34, 1.5, 0.28],
        [1.0, 2.0, 0.30, 2.0, 0.30],
        [2.0, 1.0, 0.40, 1.0, 0.35],
    ]
    for init in starts:
        res = least_squares(
            _residuals,
            x0=np.log(init),
            loss="soft_l1",
            f_scale=1e-2,
            max_nfev=20_000,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    e, a_s, alpha, b_s, beta = [float(v) for v in np.exp(best_res.x)]
    a = float(a_s * (n_scale**alpha))
    b = float(b_s * (d_scale**beta))
    preds = e + a * np.power(n_arr, -alpha) + b * np.power(d_arr, -beta)
    rmse = float(np.sqrt(np.mean((preds - l_arr) ** 2)))
    return ParametricLossFit(e=e, a=a, alpha=alpha, b=b, beta=beta, rmse=rmse)


def analyze_isoflops(runs: list[IsoFlopRun]) -> IsoFlopsAnalysisResult:
    """Run full IsoFLOPs (argmin & quadratic) and parametric Chinchilla analysis."""
    opt_argmin = extract_isoflops_optima(runs, method="argmin")
    opt_quad = extract_isoflops_optima(runs, method="quadratic")

    c_argmin = [o.compute_budget for o in opt_argmin]
    n_fit = fit_power_law(c_argmin, [o.optimal_parameters for o in opt_argmin])
    d_fit = fit_power_law(c_argmin, [o.optimal_tokens for o in opt_argmin])

    c_quad = [o.compute_budget for o in opt_quad]
    n_fit_quad = fit_power_law(c_quad, [o.optimal_parameters for o in opt_quad])
    d_fit_quad = fit_power_law(c_quad, [o.optimal_tokens for o in opt_quad])

    loss_fit = fit_loss_scaling(c_argmin, [o.min_loss for o in opt_argmin])
    parametric_fit = fit_parametric_chinchilla_loss(runs)

    return IsoFlopsAnalysisResult(
        optima_argmin=opt_argmin,
        optima_quadratic=opt_quad,
        n_fit=n_fit,
        d_fit=d_fit,
        n_fit_quadratic=n_fit_quad,
        d_fit_quadratic=d_fit_quad,
        loss_fit=loss_fit,
        parametric_fit=parametric_fit,
    )


# ---------------------------------------------------------------------------
# Problem 2: Architecture sizing, TrainingConfig builder, and Experiment Planner
# ---------------------------------------------------------------------------


def estimate_non_embedding_params(num_hidden_layers: int, hidden_size: int) -> int:
    """Handout formula: N_non_emb = 12 * n_layer * d_model^2."""
    return 12 * num_hidden_layers * (hidden_size**2)


def estimate_total_params(arch: BasicTransformerConfig) -> int:
    """Estimate exact total parameter count for BasicTransformerConfig."""
    d = arch.hidden_size
    ff = arch.intermediate_size
    n_l = arch.num_hidden_layers
    vocab = arch.vocab_size

    # Attention: Q, K, V, O projections (each d x d since num_kv_heads == num_heads)
    attn_params = 4 * d * d + (4 * d if arch.attention_bias else 0)
    # SwiGLU MLP: gate, up, down (3 * d * ff)
    mlp_params = 3 * d * ff
    # Two RMSNorms per layer
    norm_params = 2 * d
    per_layer = attn_params + mlp_params + norm_params

    emb_params = vocab * d
    lm_head_params = 0 if arch.tie_word_embeddings else vocab * d
    final_norm = d
    return emb_params + n_l * per_layer + final_norm + lm_head_params


def choose_architecture_for_target_params(
    target_non_emb_params: float,
    *,
    head_dim: int = 64,
    aspect_ratio: float = 64.0,
    vocab_size: int = 32_000,
    dtype: Literal["float32", "bfloat16"] = "bfloat16",
    tie_word_embeddings: bool = False,
) -> BasicTransformerConfig:
    """Construct a valid BasicTransformerConfig close to target_non_emb_params (12 * L * d^2).

    Uses aspect_ratio = d_model / n_layer (default 64, common for GPT/LLaMA-style scaling).
    """
    if target_non_emb_params <= 0:
        raise ValueError("target_non_emb_params must be positive")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")

    # 12 * L * (aspect_ratio * L)^2 = 12 * aspect_ratio^2 * L^3 = target_N
    raw_layers = (target_non_emb_params / (12.0 * aspect_ratio**2)) ** (1.0 / 3.0)
    num_layers = max(2, int(round(raw_layers)))

    raw_hidden = math.sqrt(target_non_emb_params / (12.0 * num_layers))
    num_heads = max(2, int(round(raw_hidden / head_dim)))
    hidden_size = num_heads * head_dim

    # SwiGLU standard intermediate size ~ 8/3 * hidden_size, rounded to multiple of 64
    intermediate_size = max(hidden_size, int(round((8.0 / 3.0) * hidden_size / 64.0)) * 64)

    return BasicTransformerConfig(
        attention_bias=False,
        head_dim=head_dim,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_hidden_layers=num_layers,
        num_key_value_heads=num_heads,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000,
        tie_word_embeddings=tie_word_embeddings,
        dtype=dtype,
        vocab_size=vocab_size,
    )


def snap_total_train_tokens(
    target_tokens: float,
    *,
    train_batch_size: int,
    n_evals: int = 16,
    seq_len: int = 512,
    max_tokens: int = 500_000_000_000,
) -> int:
    """Round target_tokens to a valid multiple of seq_len * train_batch_size * n_evals."""
    quantum = seq_len * train_batch_size * n_evals
    steps_multiples = max(1, int(round(target_tokens / quantum)))
    snapped = steps_multiples * quantum
    if snapped > max_tokens:
        snapped = (max_tokens // quantum) * quantum
    return snapped


def recommended_peak_lr(hidden_size: int, base_lr: float = 3e-4, base_width: int = 512) -> float:
    """Width-scaled peak learning rate heuristic (mild muP-like 1/sqrt(width) scaling)."""
    return float(base_lr * math.sqrt(base_width / hidden_size))


def build_training_config(
    *,
    target_non_emb_params: float,
    target_tokens: float,
    max_runtime_seconds: float,
    train_batch_size: int = 128,
    val_batch_size: int = 32,
    n_evals: int = 16,
    peak_lr: float | None = None,
    weight_decay: float = 1e-2,
    head_dim: int = 64,
    aspect_ratio: float = 64.0,
    model_seed: int = 0,
) -> TrainingConfig:
    """Build and validate a complete CS336 Assignment 3 TrainingConfig."""
    arch = choose_architecture_for_target_params(
        target_non_emb_params,
        head_dim=head_dim,
        aspect_ratio=aspect_ratio,
    )
    snapped_tokens = snap_total_train_tokens(
        target_tokens,
        train_batch_size=train_batch_size,
        n_evals=n_evals,
    )
    lr = peak_lr if peak_lr is not None else recommended_peak_lr(arch.hidden_size)
    opt = AdamWConfig(
        lr_scheduler=WarmupCosineDecay(
            peak_value=lr,
            final_lr_frac=0.1,
            warmup_frac=0.05,
            init_value=0.0,
        ),
        weight_decay=weight_decay,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        eps_root=1e-8,
        grad_clip_norm=1.0,
    )
    return TrainingConfig(
        architecture_config=arch,
        optimizer_config=opt,
        train_batch_size=train_batch_size,
        val_batch_size=val_batch_size,
        n_evals=n_evals,
        total_train_tokens=snapped_tokens,
        max_runtime_seconds=max_runtime_seconds,
        model_seed=model_seed,
    )


@dataclass(frozen=True)
class PlannedExperiment:
    """One planned experiment in a scaling-law sweep."""

    stage: str
    label: str
    estimated_compute_flops: float
    non_embedding_params: int
    training_config: TrainingConfig


def plan_scaling_experiments(
    *,
    total_budget_seconds: float = SCALING_BUDGET_SECONDS,
    effective_flops_per_sec: float = DEFAULT_B200_EFFECTIVE_FLOPS_PER_SEC,
) -> list[PlannedExperiment]:
    """Design a 3-stage scaling-law sweep within the 12 B200-hour (43,200 s) cap.

    Stage 1 (~12% budget): LR & batch-size calibration at a small reference tier (120 s/run).
    Stage 2 (~76% budget): 5 IsoFLOPs compute tiers (60s, 180s, 480s, 1200s, 2400s),
                           6 model sizes per tier around the Chinchilla 20 tokens/param ridge.
    Stage 3 (~10% budget): High-compute confirmation points near the extrapolated optimum.
    """
    planned: list[PlannedExperiment] = []
    reserved = 0.0

    # Stage 1: LR calibration at 120 s (~60M params, ~1.6B tokens)
    s1_runtime = 120.0
    s1_flops = s1_runtime * effective_flops_per_sec
    s1_n = math.sqrt(s1_flops / (6.0 * 20.0))
    s1_d = s1_flops / (6.0 * s1_n)
    for lr in (1.5e-4, 3e-4, 6e-4, 1.2e-3):
        if reserved + s1_runtime > total_budget_seconds:
            break
        cfg = build_training_config(
            target_non_emb_params=s1_n,
            target_tokens=s1_d,
            max_runtime_seconds=s1_runtime,
            train_batch_size=128,
            peak_lr=lr,
        )
        n_actual = estimate_non_embedding_params(
            cfg.architecture_config.num_hidden_layers,
            cfg.architecture_config.hidden_size,
        )
        planned.append(
            PlannedExperiment(
                stage="stage1_lr_sweep",
                label=f"lr_{lr:.1e}",
                estimated_compute_flops=6.0 * n_actual * cfg.total_train_tokens,
                non_embedding_params=n_actual,
                training_config=cfg,
            )
        )
        reserved += s1_runtime

    # Stage 2: IsoFLOPs tiers (tokens/param ratios spanning 5x to 80x)
    tiers_seconds = (60.0, 180.0, 480.0, 1200.0, 2400.0)
    token_param_ratios = (5.0, 10.0, 16.0, 25.0, 40.0, 70.0)
    for tier_s in tiers_seconds:
        tier_flops = tier_s * effective_flops_per_sec
        batch_size = 128 if tier_s < 480.0 else 256
        for ratio in token_param_ratios:
            if reserved + tier_s > total_budget_seconds * 0.90:
                break
            # 6 * N * (ratio * N) = C  =>  N = sqrt(C / (6 * ratio))
            target_n = math.sqrt(tier_flops / (6.0 * ratio))
            target_d = tier_flops / (6.0 * target_n)
            cfg = build_training_config(
                target_non_emb_params=target_n,
                target_tokens=target_d,
                max_runtime_seconds=tier_s,
                train_batch_size=batch_size,
            )
            n_actual = estimate_non_embedding_params(
                cfg.architecture_config.num_hidden_layers,
                cfg.architecture_config.hidden_size,
            )
            planned.append(
                PlannedExperiment(
                    stage="stage2_isoflops",
                    label=f"t{int(tier_s)}s_r{int(ratio)}",
                    estimated_compute_flops=6.0 * n_actual * cfg.total_train_tokens,
                    non_embedding_params=n_actual,
                    training_config=cfg,
                )
            )
            reserved += tier_s

    # Stage 3: High-compute confirmation (3600 s per run, 3 points around optimal ridge)
    s3_runtime = 3600.0
    s3_flops = s3_runtime * effective_flops_per_sec
    for ratio in (14.0, 22.0, 34.0):
        if reserved + s3_runtime > total_budget_seconds:
            break
        target_n = math.sqrt(s3_flops / (6.0 * ratio))
        target_d = s3_flops / (6.0 * target_n)
        cfg = build_training_config(
            target_non_emb_params=target_n,
            target_tokens=target_d,
            max_runtime_seconds=s3_runtime,
            train_batch_size=256,
        )
        n_actual = estimate_non_embedding_params(
            cfg.architecture_config.num_hidden_layers,
            cfg.architecture_config.hidden_size,
        )
        planned.append(
            PlannedExperiment(
                stage="stage3_confirmation",
                label=f"confirm_r{int(ratio)}",
                estimated_compute_flops=6.0 * n_actual * cfg.total_train_tokens,
                non_embedding_params=n_actual,
                training_config=cfg,
            )
        )
        reserved += s3_runtime

    return planned


class SurrogateTrainingAPI:
    """Offline Chinchilla-based surrogate simulator for testing the full scaling workflow.

    Uses Hoffmann et al. (2022) style constants (E=1.69, A=406.4, alpha=0.34, B=410.7, beta=0.28)
    plus a smooth learning-rate mismatch penalty so both LR sweeps and IsoFLOPs sweeps behave
    realistically without needing Stanford network / student ID access.
    """

    def __init__(
        self,
        *,
        e: float = 1.69,
        a: float = 406.4,
        alpha: float = 0.34,
        b: float = 410.7,
        beta: float = 0.28,
        noise_std: float = 0.003,
        seed: int = 42,
    ) -> None:
        self.e = e
        self.a = a
        self.alpha = alpha
        self.b = b
        self.beta = beta
        self.noise_std = noise_std
        self._rng = np.random.default_rng(seed)

    def evaluate(self, config: TrainingConfig) -> IsoFlopRun:
        n = float(
            estimate_non_embedding_params(
                config.architecture_config.num_hidden_layers,
                config.architecture_config.hidden_size,
            )
        )
        d = float(config.total_train_tokens)
        c = 6.0 * n * d

        base_loss = self.e + self.a * (n ** -self.alpha) + self.b * (d ** -self.beta)
        opt_lr = recommended_peak_lr(config.architecture_config.hidden_size)
        actual_lr = config.optimizer_config.lr_scheduler.peak_value
        lr_penalty = 0.08 * (math.log10(actual_lr / opt_lr) ** 2)
        noise = float(self._rng.normal(0.0, self.noise_std)) if self.noise_std > 0 else 0.0
        return IsoFlopRun(
            parameters=n,
            compute_budget=c,
            final_loss=float(base_loss + lr_penalty + noise),
        )


def build_final_submission_from_fit(
    fit: ParametricLossFit,
    *,
    target_budget_seconds: float = TARGET_BUDGET_SECONDS,
    effective_flops_per_sec: float = DEFAULT_B200_EFFECTIVE_FLOPS_PER_SEC,
    train_batch_size: int = 512,
) -> FinalSubmissionRequest:
    """Extrapolate a fitted ParametricLossFit to 48 B200-hours and build FinalSubmissionRequest."""
    target_flops = target_budget_seconds * effective_flops_per_sec
    n_opt, d_opt, _ = fit.optimal_allocation(target_flops)
    cfg = build_training_config(
        target_non_emb_params=n_opt,
        target_tokens=d_opt,
        max_runtime_seconds=target_budget_seconds,
        train_batch_size=train_batch_size,
    )
    n_actual = estimate_non_embedding_params(
        cfg.architecture_config.num_hidden_layers,
        cfg.architecture_config.hidden_size,
    )
    predicted_loss = float(fit.predict(n_actual, cfg.total_train_tokens))
    return FinalSubmissionRequest(
        training_config=cfg,
        predicted_final_loss=predicted_loss,
    )


def run_live_experiment_plan(
    experiments: list[PlannedExperiment],
    *,
    poll_interval_seconds: float = 30.0,
    cache_path: Path | None = None,
) -> list[IsoFlopRun]:
    """Submit a planned sweep to the Stanford training API and collect completed IsoFlopRuns.

    Requires A3_API_KEY to be set to a valid 8-digit Stanford student ID on the Stanford network.
    """
    from cs336_scaling import client

    existing = {exp.training_config.unique_id: exp for exp in client.list_experiments()}
    submitted_ids: list[int] = []
    for item in experiments:
        uid = item.training_config.unique_id
        if uid in existing:
            submitted_ids.append(existing[uid].experiment_id)
        else:
            resp = client.submit_experiment(item.training_config)
            submitted_ids.append(resp.experiment_id)

    results: list[IsoFlopRun] = []
    pending = set(submitted_ids)
    while pending:
        for exp_id in list(pending):
            exp = client.get_experiment(exp_id)
            st = exp.status
            if st.status_type == "completed":
                n_actual = estimate_non_embedding_params(
                    exp.training_config.architecture_config.num_hidden_layers,
                    exp.training_config.architecture_config.hidden_size,
                )
                d_actual = exp.training_config.total_train_tokens
                results.append(
                    IsoFlopRun(
                        parameters=float(n_actual),
                        compute_budget=float(6 * n_actual * d_actual),
                        final_loss=float(st.val_losses[-1]),
                    )
                )
                pending.remove(exp_id)
            elif st.status_type == "failed":
                pending.remove(exp_id)
        if pending:
            time.sleep(poll_interval_seconds)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps([asdict(r) for r in results], indent=2),
            encoding="utf-8",
        )
    return results
