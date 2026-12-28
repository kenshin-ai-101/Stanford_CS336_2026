# CS336 Spring 2026 Assignment 3: Scaling Laws Writeup

## 1. Problem 1 (`chinchilla_isoflops`): IsoFLOPs Scaling Laws

We reproduce the Chinchilla IsoFLOPs scaling-law methodology on the provided dataset `data/isoflops_curves.json` (72 runs across 9 compute budgets from $6 \times 10^{18}$ to $3 \times 10^{21}$ FLOPs) using `scripts/isoflops_analysis.py` and `cs336_scaling/scaling_laws.py`.

Following the assignment handout recommendation, for each compute budget $C_i$ we take the run with the lowest `final_loss` as $N_{\text{opt}}(C_i)$ and compute $D_{\text{opt}}(C_i) = C_i / (6 N_{\text{opt}}(C_i))$. We then fit power laws $N_{\text{opt}}(C) = k_N C^a$ and $D_{\text{opt}}(C) = k_D C^b$ via `scipy.optimize.curve_fit` in $\log_{10}$–$\log_{10}$ space (scale-invariant relative error).

### Observed IsoFLOPs Optima (argmin)

| Compute Budget $C$ (FLOPs) | $N_{\text{opt}}$ (Params) | $D_{\text{opt}}$ (Tokens) | Min Loss $L$ |
| --- | --- | --- | --- |
| $6.0 \times 10^{18}$ | $7.621 \times 10^{8}$ (762.09M) | $1.312 \times 10^{9}$ (1.31B) | 5.8999 |
| $1.0 \times 10^{19}$ | $8.066 \times 10^{8}$ (806.65M) | $2.066 \times 10^{9}$ (2.07B) | 5.6179 |
| $3.0 \times 10^{19}$ | $1.537 \times 10^{9}$ (1.54B) | $3.253 \times 10^{9}$ (3.25B) | 5.1072 |
| $6.0 \times 10^{19}$ | $1.952 \times 10^{9}$ (1.95B) | $5.123 \times 10^{9}$ (5.12B) | 4.8306 |
| $1.0 \times 10^{20}$ | $3.253 \times 10^{9}$ (3.25B) | $5.123 \times 10^{9}$ (5.12B) | 4.6529 |
| $3.0 \times 10^{20}$ | $5.904 \times 10^{9}$ (5.90B) | $8.469 \times 10^{9}$ (8.47B) | 4.3112 |
| $6.0 \times 10^{20}$ | $6.971 \times 10^{9}$ (6.97B) | $1.435 \times 10^{10}$ (14.35B) | 4.1212 |
| $1.0 \times 10^{21}$ | $6.859 \times 10^{9}$ (6.86B) | $2.430 \times 10^{10}$ (24.30B) | 4.0028 |
| $3.0 \times 10^{21}$ | $1.215 \times 10^{10}$ (12.15B) | $4.116 \times 10^{10}$ (41.16B) | 3.7732 |

### (a) Compute-Optimal Model Size $N_{\text{opt}}(C)$

- **Fitted power law (argmin):** $N_{\text{opt}}(C) = 1.1634 \cdot C^{0.4687}$ ($R^2 = 0.9787$).
- **Plot:** `results/isoflops_model_size.png`
- **Response:** Using the argmin IsoFLOPs power-law fit, the predicted compute-optimal model size is **70.05B parameters** ($7.005 \times 10^{10}$) for $10^{23}$ FLOPs and **206.12B parameters** ($2.061 \times 10^{11}$) for $10^{24}$ FLOPs.

### (b) Compute-Optimal Dataset Size $D_{\text{opt}}(C)$

- **Fitted power law (argmin):** $D_{\text{opt}}(C) = 0.1433 \cdot C^{0.5313}$ ($R^2 = 0.9834$; note $a + b = 1.0000$).
- **Plot:** `results/isoflops_dataset_size.png`
- **Response:** Using the argmin IsoFLOPs power-law fit, the predicted compute-optimal dataset size is **237.91B tokens** ($2.379 \times 10^{11}$) for $10^{23}$ FLOPs and **808.60B tokens** ($8.086 \times 10^{11}$) for $10^{24}$ FLOPs.

### Comparison with Quadratic IsoFLOPs & Parametric Chinchilla Fits

Because each compute budget in `data/isoflops_curves.json` samples only 8 discrete model sizes, argmin discretization introduces slight jitter (e.g., $N_{\text{opt}}$ at $10^{21}$ vs $6 \times 10^{20}$ FLOPs). Fitting a parabola to each IsoFLOPs profile in $\log_{10} N$ (Chinchilla Approach 2) yields $R^2 = 0.99994$ ($N_{\text{opt}}(10^{23}) = 91.14\text{B}$, $N_{\text{opt}}(10^{24}) = 298.06\text{B}$; $D_{\text{opt}}(10^{23}) = 182.86\text{B}$, $D_{\text{opt}}(10^{24}) = 559.16\text{B}$), closely matching the exact parametric Chinchilla Approach 3 fit:
$$L(N, D) = 2.6900 + \frac{1606.40}{N^{0.3400}} + \frac{3210.70}{D^{0.3600}} \quad (\text{RMSE} = 1.52 \times 10^{-9})$$
which gives $N_{\text{opt}}(10^{23}) = 91.89\text{B}, D_{\text{opt}}(10^{23}) = 181.37\text{B}, L = 3.2750$ and $N_{\text{opt}}(10^{24}) = 300.31\text{B}, D_{\text{opt}}(10^{24}) = 554.99\text{B}, L = 3.0811$.

---

## 2. Problem 2 (`scaling_laws`): 12 B200-Hour Experimental Design & 48 B200-Hour Prediction

### Stanford Hosted API Note
The live training API at `http://hyperturing.stanford.edu:8000` requires an 8-digit Stanford student ID (`A3_API_KEY`) and Stanford VPN access, so live queries cannot be executed outside Stanford. We implemented the complete reusable planning, validation, fitting, and submission pipeline in `cs336_scaling/scaling_laws.py` and `scripts/scaling_experiment_planner.py`, verified end-to-end against an offline Chinchilla surrogate (`SurrogateTrainingAPI`) and ready to run live via `uv run python scripts/scaling_experiment_planner.py --live`.

### Three-Stage 12 B200-Hour Budget Allocation
Our planner (`plan_scaling_experiments`) allocates **37 experiments** reserving **37,200 s (10.33 / 12.00 B200-hours)**—leaving ~1.67 hours of buffer for follow-up runs—with zero duplicate configs and strict `TrainingConfig` schema validation:
1. **Stage 1 — Learning-rate calibration (4 runs × 120 s = 480 s):** Sweeps peak LR $\{1.5 \times 10^{-4}, 3 \times 10^{-4}, 6 \times 10^{-4}, 1.2 \times 10^{-3}\}$ at a small reference scale, combined with width-based LR transfer ($\eta \propto d_{\text{model}}^{-1/2}$).
2. **Stage 2 — Multi-tier IsoFLOPs sweep (30 runs = 25,920 s):** 5 wall-clock tiers (60 s, 180 s, 480 s, 1200 s, 2400 s) × 6 token-to-parameter ratios ($D/N \in \{5, 10, 16, 25, 40, 70\}$) spanning ~1.6 orders of magnitude in compute.
3. **Stage 3 — High-compute confirmation (3 runs × 3600 s = 10,800 s):** Three runs around the extrapolated compute-optimal ridge ($D/N \in \{14, 22, 34\}$) to anchor the parametric fit before extrapolating to 48 B200-hours.

### Architecture Sizing & Verification
Using the handout formula $N_{\text{non-emb}} = 12 n_{\text{layer}} d_{\text{model}}^2$ with aspect ratio $d_{\text{model}} / n_{\text{layer}} \approx 64$, `head_dim = 64`, `num_key_value_heads = num_attention_heads`, SwiGLU `intermediate_size` $\approx \frac{8}{3} d_{\text{model}}$ (multiple of 64), and `total_train_tokens` snapped to a multiple of `seq_len * train_batch_size * n_evals`, every generated `TrainingConfig` and the extrapolated 48 B200-hour `FinalSubmissionRequest` pass official Pydantic validation (output saved to `results/experiment_plan.json`).
