# CS336 Assignment 5: Alignment

This writeup covers the main Assignment 5 PDF only. The optional Safety/RLHF supplement is skipped.

All experiments use OLMo-2-0425-1B on GSM8K. GPU jobs ran on Modal, with models, datasets, and checkpoints stored on the Modal volume \`cs336-a5-data\`. Experiment code is in \`experiments/modal_rl_suite.py\`; plotting code is in \`experiments/plot_results.py\`. Raw metrics are in \`results/\`.

## Experimental setup and scaled-down settings

The PDF suggests 6,400 training examples, 1,024 validation examples, 200 rollout steps, learning rate \`1e-5\`, rollout batch size 256, train batch size 256, group size 8, gradient accumulation 32, sampling temperature 1.0, maximum generation length 512, gradient clipping 1.0, AdamW with betas \`(0.9, 0.95)\`, and weight decay 0. It also asks for four random seeds.

To stay inside the monthly Modal free credit, the runs below are scaled down:

| Setting | PDF suggestion | Runs in this writeup |
| --- | --- | --- |
| Rollout batch size | 256 | 256 |
| Group size | 8 | 8 |
| Microbatch size | — | 4 |
| Validation examples | 1,024 | 512 |
| Evaluation interval | — | every 20 steps |
| Standard on-policy GRPO steps | 200 | 120 |
| Most ablations | 200 | 60 |
| Off-policy noclip / clip / GSPO reruns | 200 | 40 |
| Seeds | 4 | 1 (seed 42) |

Generation used vLLM 0.19.1 on two A10G GPUs: the policy on \`cuda:0\` and vLLM on GPU 1, with NCCL weight synchronization. vLLM \`gpu_memory_utilization\` was set to 0.65 after an out-of-memory failure at 0.85 during the weight update.

Because every ablation uses a single seed and fewer steps than the PDF, differences of one or two percentage points should not be treated as reliable rankings. The qualitative patterns below are clearer than the small accuracy gaps.

The three-shot prompt run, \`prompt_3shot_s42\`, hit the 3,600-second Modal function timeout after step 60 and did not write a result JSON. Its validation accuracies were recovered from the Modal logs: 19.14% at step 0, 35.55% at step 20, 39.65% at step 40, and 43.55% at step 60.

## Prompting baselines

### Category counts

vLLM evaluation on the full GSM8K test set (1,319 examples):

| Prompt | Correct: format=1, answer=1 | Format=1, answer=0 | Format=0, answer=0 | Accuracy | Format rate | Avg. response length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| \`question_only\` | 5 (0.38%) | 212 (16.07%) | 1,102 (83.55%) | 0.38% | 16.45% | 171.3 |
| \`r1_zero\` | 1 (0.08%) | 653 (49.51%) | 665 (50.42%) | 0.08% | 49.58% | 112.3 |
| \`r1_zero_three_shot\` | 243 (18.42%) | 1,031 (78.17%) | 45 (3.41%) | 18.42% | 96.59% | 115.0 |

![Prompting baselines](results/prompting_baselines.png)

An earlier Hugging Face \`generate\` evaluation gave slightly different counts: \`question_only\` 8/1,319 correct, \`r1_zero\` 2/1,319, and three-shot 251/1,319. The vLLM numbers above are the ones used for the plot and the discussion, because later RL rollouts also used vLLM.

### Manual audit of categories 2 and 3

The first 12 saved examples in each failure category were inspected by hand.

- \`question_only\`, category 2: 1 of 12 was actually correct but not parsed. For the ground truth 694, the model computed \`$204 + $160 + $330 = $694\` and then wrote \`\\boxed{}\` with an empty box, so the boxed-answer parser could not recover the number.
- \`question_only\`, category 3: 0 of 12 were correct. Outputs were empty, continued as unrelated web or forum text, restated the problem, or gave a wrong number without the required boxed format.
- \`r1_zero\`, category 2: 0 of 12 were correct. The responses used the \`</think> <answer>\` tags, but the reasoning and the answer text were wrong. One response even copied the placeholder phrase \`User's reasoning process here\`.
- \`r1_zero\`, category 3: about 2 of 12 were correct but failed the format check because the model wrote a newline between \`</think>\` and \`<answer>\` instead of the required space. Examples include the robe problem (ground truth 3) and the sprint problem (ground truth 540).
- \`r1_zero_three_shot\`, category 2: 0 of 12 were correct. The format was usually valid and the answer was a number, but the arithmetic was wrong.
- \`r1_zero_three_shot\`, category 3: at least 1 of 12 was correct but malformed. Ground truth 221 was produced with \`</ think>\`, which the strict format checker rejects. Most of the other inspected category-3 outputs were wrong or incomplete.

### Behavior by prompt

Giving only the question is not enough to make the base model answer in the expected form. \`question_only\` often continues the prompt as if it were a worksheet, a forum thread, or source code, and it rarely emits \`\\boxed{}\`. Its average response is the longest of the three prompts, and 83.55% of generations fail the format check.

The zero-shot \`r1_zero\` prompt asks for a reasoning trace followed by an answer, and it raises the format rate to about 50%. Accuracy stays near zero, however: the model imitates the tags without reliably solving the problem, and it sometimes repeats the prompt's placeholder wording.

The few-shot \`r1_zero_three_shot\` prompt changes the behavior much more strongly. Format compliance rises to 96.59%, and accuracy rises to 18.42%. The demonstrations teach both the tag format and a short worked solution, so the model usually produces a numeric answer inside \`<answer>\`. The remaining errors are mostly incorrect reasoning rather than missing format.

## Variance of the policy gradient estimator

Let \(\pi_\theta(A=1)=p=\sigma(\theta)\), and let \(r(A)=\mathbf{1}\{A=1\}\). The score is

\[
\nabla_\theta \log \pi_\theta(1) = 1-p, \qquad \nabla_\theta \log \pi_\theta(0) = -p.
\]

### (a) Unadjusted estimator

The sample contribution \(X = r(A)\nabla_\theta \log \pi_\theta(A)\) equals \(1-p\) when \(A=1\), and equals 0 when \(A=0\). Therefore

\[
\mathbb{E}[X] = p(1-p), \qquad \mathbb{E}[X^2] = p(1-p)^2,
\]

\[
\mathrm{Var}(X) = p(1-p)^2 - p^2(1-p)^2 = p(1-p)^3.
\]

For the average of \(n\) i.i.d. samples,

\[
\mathrm{Var}\left(\frac{1}{n}\sum_{i=1}^n r(A_i)\nabla_\theta \log \pi_\theta(A_i)\right) = \frac{p(1-p)^3}{n}.
\]

### (b) Baseline-adjusted estimator

The sample contribution \(Y=(r(A)-b)\nabla_\theta \log \pi_\theta(A)\) equals \((1-b)(1-p)\) when \(A=1\), and equals \(bp\) when \(A=0\). The expectation is unchanged:

\[
\mathbb{E}[Y] = p(1-b)(1-p) + (1-p)bp = p(1-p).
\]

The second moment is

\[
\mathbb{E}[Y^2] = p(1-b)^2(1-p)^2 + (1-p)b^2 p^2,
\]

so

\[
\mathrm{Var}(Y) = p(1-b)^2(1-p)^2 + (1-p)b^2 p^2 - p^2(1-p)^2.
\]

The \(n\)-sample estimator therefore has variance

\[
\frac{1}{n}\left[p(1-b)^2(1-p)^2 + (1-p)b^2 p^2 - p^2(1-p)^2\right].
\]

A baseline can reduce variance by shrinking the contribution of the more frequent action, but a poorly chosen \(b\) can also increase the magnitude of one of the two contributions. The baseline does not change the expectation, so it is a variance-control device rather than a change of objective.

### (c) Population-mean baseline \(b=p\)

Substituting \(b=p\) gives sample values \((1-p)^2\) when \(A=1\) and \(p^2\) when \(A=0\). Then

\[
\mathrm{Var}(Y) = p(1-p)^4 + (1-p)p^4 - p^2(1-p)^2,
\]

and the estimator variance is that quantity divided by \(n\).

The difference between the unadjusted variance and this baseline variance, before dividing by \(n\), simplifies to

\[
p(1-p)^3 - \left[p(1-p)^4 + (1-p)p^4 - p^2(1-p)^2\right] = p^2(1-p)(2-3p).
\]

The factor \(p^2(1-p)\) is nonnegative on \([0,1]\), so the sign is the sign of \(2-3p\). The population-mean baseline has **lower** variance when \(p<2/3\), the **same** variance when \(p=2/3\), and **higher** variance when \(p>2/3\). It is therefore not always better than the unadjusted estimator.

## Implementation

The following components are implemented in \`cs336_alignment/\` and covered by the official tests: prompt/output tokenization, response log-probabilities and entropy, rollout rewards, GRPO group normalization, the on-policy policy-gradient loss, sequence-length aggregation, the standard on-policy GRPO train step, Dr. GRPO group normalization and constant aggregation, MaxRL group normalization, off-policy token-level reweighting, and GSPO sequence-level reweighting. \`uv run pytest -v\` passes all 26 official tests, and the official files under \`tests/\` were not modified.

## Standard on-policy GRPO

The training script is \`experiments/modal_rl_suite.py\`. It loads the policy, serves rollouts with vLLM, synchronizes weights after each update, scores GSM8K rollouts, and periodically evaluates a fixed validation subset of 512 test examples.

The standard run uses the zero-shot \`r1_zero\` prompt, learning rate \`1e-5\`, sequence-length normalization, mean baseline, and standard-deviation advantage normalization, for 120 steps and seed 42.

| Step | Validation accuracy | Validation format rate |
| ---: | ---: | ---: |
| 0 | 0.20% | 48.8% |
| 20 | 0.00% | 45.1% |
| 40 | 0.20% | 50.8% |
| 60 | 5.08% | 100% |
| 80 | 6.25% | 100% |
| 100 | 5.86% | 100% |
| 120 | 6.05% | 100% |

![Standard GRPO validation accuracy](results/grpo_val_accuracy.png)
![Standard GRPO loss](results/grpo_loss.png)
![Standard GRPO gradient norm](results/grpo_grad_norm.png)
![Standard GRPO entropy](results/grpo_entropy.png)
![Standard GRPO train reward](results/grpo_train_reward.png)
![Standard GRPO train format reward](results/grpo_train_format.png)
![Standard GRPO validation format](results/grpo_val_format.png)
![Standard GRPO validation length](results/grpo_val_length.png)

Validation reward stays near zero through step 40, then rises once the model starts producing correctly formatted answers. Train format reward climbs from about 0.4 to 1.0 around steps 50–65. Token entropy falls from about 1.0 to about 0.15, and the average validation response length falls from about 110 tokens to about 14 tokens. The loss is noisy and often negative because it is the negative policy-gradient objective; it is not a supervised cross-entropy. The gradient norm is near zero while rewards are zero, then rises and occasionally exceeds the clipping threshold of 1.0.

Only one seed was run, so between-seed variance cannot be estimated. The curves are consistent with a format-learning phase followed by a short plateau, not with continued gains in mathematical reasoning.

### Rollouts before and after training

Before training, a correct rollout can still contain a short natural-language solution. After training, successful \`r1_zero\` responses collapse to a placeholder:

\`\`\`text
 reasoning process here </think> <answer> 2 </answer>
\`\`\`

The tags are correct and the number can be correct, but the reasoning trace is the literal placeholder \`reasoning process here\`. The model has learned a short format shortcut rather than a longer chain of thought. This matches the length drop from about 110 tokens to about 14 tokens.

### Reaching 25% validation accuracy

Zero-shot \`r1_zero\` GRPO did **not** reach 25%. It plateaued near 6%. The procedure that did exceed 25% is the same GRPO setup with the few-shot \`r1_zero_three_shot\` prompt. From the Modal logs of \`prompt_3shot_s42\`, validation accuracy was 43.55% at step 60, before the 3,600-second timeout cancelled the run. That number is a single seed and a single evaluation, not an average over four seeds.

## Learning-rate sweep

| Learning rate | Steps | Final validation accuracy | Final format rate | Final average length | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| \`3e-6\` | 60 | 0.20% | 47.9% | 106.9 | Too small: reward stayed near zero and format did not improve |
| \`1e-5\` | 120 | 6.05% | 100% | 14.1 | Best of the sweep |
| \`3e-5\` | 120 | 3.52% | 100% | 12.1 | Learned the format, but lower accuracy than \`1e-5\` |
| \`1e-4\` | 120 | 0.00% | 0% | 511.9 | Collapsed |

![Learning-rate sweep](results/lr_sweep.png)
![Learning-rate curves](results/lr_sweep_curves.png)

\`1e-5\` is the best learning rate in this sweep. \`3e-6\` is too small to move the policy within 60 steps. \`3e-5\` learns the answer format but finishes below \`1e-5\`. \`1e-4\` does not diverge to NaNs; it collapses. Validation format falls to 0, responses run to the 512-token limit, and the saved generations repeat the opening tag, for example \`</think> <think> <think> <think> ...\`. Later ablations therefore keep \`1e-5\`.

## Prompt ablation

| Prompt | Steps completed | Validation accuracy at step 60 | Notes |
| --- | ---: | ---: | --- |
| \`question_only\` | 60 | 0.00% | Final format rate 5.3%, average length 48.8 |
| \`r1_zero\` | 120 | 5.08% | Final accuracy 6.05% at step 120 |
| \`r1_zero_three_shot\` | 60, then timeout | 43.55% | Points recovered from logs; JSON was not written |

![Prompt ablation](results/prompt_ablation.png)

The three-shot prompt is far better than either zero-shot prompt. It starts near 19% and reaches 43.55% by step 60. Zero-shot \`r1_zero\` only reaches about 5–6%. \`question_only\` does not improve: the reward requires a boxed answer, the base model rarely produces that format, and GRPO does not discover it within 60 steps. Saved \`question_only\` generations after training still drift into unrelated text.

With one seed, the ranking is clear because the gap is large, but the variance across seeds is unknown. The three-shot result is also incomplete because of the timeout.

## Length normalization

Sequence normalization divides each response's token losses by that response's length. Every response then contributes on a per-token average, so a long response does not dominate merely because it has more tokens. The cost is that each token in a long response receives a smaller weight than each token in a short response. If incorrect responses tend to be long, this can reduce the penalty on those long mistakes. If correct responses tend to be long, it can also weaken the reinforcement of long correct solutions.

Constant normalization divides the summed token losses by one fixed constant, such as \(BGL\). Every token is weighted equally, regardless of response length. This preserves the original token-level policy-gradient weighting, which is the Dr. GRPO argument. The cost is that long sequences contribute more total gradient, so length itself can become a degree of freedom. In a setting where the model can increase reward by emitting very long or repetitive text, constant normalization can amplify that behavior. Sequence normalization is safer when response lengths vary widely and length should not change the scale of an update; constant normalization is preferable when the goal is an unbiased token-level gradient and length bias is the larger concern.

## RFT versus Dr. GRPO

For binary rewards, RFT keeps only the correct samples:

\[
\frac{1}{Z}\sum_x\sum_{j=1}^G \mathbf{1}\{r(y^{(j)}\mid x)=1\}\log \pi_\theta(y^{(j)}\mid x).
\]

Dr. GRPO subtracts the group mean, so a correct sample receives advantage \(1-\mu\) and an incorrect sample receives advantage \(-\mu\).

These estimators do not have exactly the same finite-sample expectation, but they are proportional. As shown in the PDF, the group-mean baseline preserves the policy gradient up to the factor \((G-1)/G\). RFT is the uncentered reward-weighted gradient, up to the same kind of scaling. Both therefore point, in expectation, in the direction of increasing expected reward, apart from that constant factor and apart from length normalization.

They differ in which samples are updated and in variance. RFT never pushes down incorrect samples; it only imitates the correct ones. Dr. GRPO uses incorrect samples as negative examples. When most samples are incorrect, RFT has many zero-advantage sequences and can have lower variance per included sample, but it also throws away information. Dr. GRPO can be preferable when negative examples are informative, for example when the model repeatedly emits a bad format. RFT can be preferable when incorrect rollouts are noisy or when one wants to avoid suppressing diverse incorrect attempts, and it is cheaper if zero-reward sequences are skipped.

In the experiments, RFT was the best completed on-policy \`r1_zero\` variant at step 60, with 9.18% validation accuracy, and its responses stayed longer (average length 41.1) and still contained arithmetic rather than the placeholder.

## Difficulty reweightings

Let \(\eta(x)=\mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]\). Set \(Z=G\) and take \(G\to\infty\), so the group mean converges to \(\eta(x)\) and the group standard deviation converges to \(\sqrt{\eta(x)(1-\eta(x))}\) for binary rewards. The group-mean correction contributes the factor \((G-1)/G\to 1\).

### (a) Dr. GRPO

The estimator averages \((r-\mu)\nabla\log\pi\). In the limit this is the ordinary policy gradient of expected reward. Therefore

\[
w(x)=1.
\]

Dr. GRPO does not reweight prompts by difficulty.

### (b) GRPO with standard-deviation normalization

Dividing by the group standard deviation multiplies the Dr. GRPO term by \(1/\sqrt{\eta(x)(1-\eta(x))}\). Therefore

\[
w(x)=\frac{1}{\sqrt{\eta(x)(1-\eta(x))}}.
\]

Prompts with \(\eta(x)\) near 0 or 1 have small standard deviation and are upweighted, while prompts near \(\eta(x)=1/2\) are downweighted relative to Dr. GRPO. The expression is undefined at \(\eta(x)\in\{0,1\}\), which is why implementations add a small epsilon.

### (c) MaxRL

Dividing by the group mean multiplies the Dr. GRPO term by \(1/\eta(x)\). Therefore

\[
w(x)=\frac{1}{\eta(x)}.
\]

Hard prompts, with small expected reward, receive the largest weight. The expression is undefined when \(\eta(x)=0\).

## Advantage normalization

Standard-deviation normalization makes groups contribute updates of more similar magnitude, which can stabilize training, but it changes the objective: easy and very hard prompts are upweighted relative to medium prompts, and the estimator is no longer an unbiased gradient of expected reward.

Mean normalization, as in MaxRL, upweights difficult prompts. That is useful when easy prompts already succeed and the remaining errors are on hard problems. It is unstable when the group mean is near zero, because the denominator becomes tiny.

No advantage normalization, as in Dr. GRPO, keeps the gradient aligned with expected reward, up to the \((G-1)/G\) factor. Its updates can be uneven across prompts, because groups with larger reward variance produce larger advantages.

No single choice is always best. Standard-deviation normalization is a stability heuristic. Mean normalization is a difficulty curriculum. No normalization is the choice that preserves the original objective.

## On-policy RL variants

All variants use \`r1_zero\`, learning rate \`1e-5\`, and seed 42. Standard GRPO uses sequence normalization. The other variants use constant normalization.

| Method | Steps | Final validation accuracy | Final format rate | Final average length |
| --- | ---: | ---: | ---: | ---: |
| Standard GRPO (sequence norm) | 120 | 6.05% | 100% | 14.1 |
| GRPO constant | 60 | 6.05% | 97.85% | 18.6 |
| Dr. GRPO | 60 | 4.88% | 100% | 14.3 |
| RFT | 60 | 9.18% | 95.31% | 41.1 |
| MaxRL | 60 | 5.86% | 100% | 14.1 |
| Damped-Std GRPO (custom) | 60 | 5.66% | 99.80% | 14.4 |

![On-policy variants](results/rl_variants.png)
![Variant response length](results/rl_variants_length.png)
![Variant entropy](results/rl_variants_entropy.png)

At step 60, RFT is ahead of the other \`r1_zero\` variants. GRPO constant matches the standard run's final accuracy, but the standard run was trained for 120 steps. Dr. GRPO is slightly worse. MaxRL and the custom estimator are close to standard GRPO.

Most variants except RFT shorten their responses to about 14 tokens and adopt the placeholder reasoning trace. RFT keeps longer solutions. That qualitative difference matters more than the small accuracy gaps.

These comparisons use one seed and 60 steps for the variants, versus 120 steps for standard GRPO. They are not strong evidence about which method would win under the PDF's four-seed, 200-step protocol. RFT, and especially the three-shot prompt, are the settings that look most worth additional tuning.

## Pairwise importance reweighting

The pairwise estimator is

\[
\sum_{t=1}^{L/2}
\frac{\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\pi_\theta(y_{2t}\mid x,y_{<2t})}
{\pi_0(y_{2t-1}\mid x,y_{<2t-1})\pi_0(y_{2t}\mid x,y_{<2t})}
r(y\mid x)
\nabla_\theta\log\bigl(\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\pi_\theta(y_{2t}\mid x,y_{<2t})\bigr),
\]

with \(y\sim\pi_0(\cdot\mid x)\), and with \(L\) even.

Define a surrogate policy \(\tilde\pi_t\) that samples every token from \(\pi_0\), except the pair \((2t-1,2t)\), which is sampled from the current policy \(\pi_\theta\) using the same autoregressive conditionals. The likelihood ratio between \(\tilde\pi_t\) and \(\pi_0\) is exactly the pairwise ratio above, because the factors for all other tokens cancel. Also, \(\nabla_\theta\log\tilde\pi_t(y\mid x)\) equals the gradient of the log probability of that pair, because the other tokens are drawn from \(\pi_0\) and do not depend on \(\theta\).

Therefore each term is the score-function gradient of expected reward under \(\tilde\pi_t\), and the estimator optimizes

\[
J(\theta)=\mathbb{E}_{x\sim\rho}\left[\sum_{t=1}^{L/2}\mathbb{E}_{y\sim\tilde\pi_t(\cdot\mid x)}\bigl[r(y\mid x)\bigr]\right].
\]

This is the pairwise analogue of the token-level surrogate, in which only one position is replaced by the current policy.

## Importance reweighting: bias and variance

No importance reweighting is the naive off-policy estimator. It is biased, because the samples come from the stale policy \(\pi_0\), but it has lower variance because it does not multiply by potentially large likelihood ratios.

Clipped token-level GRPO reweighting reduces that bias by correcting each token's probability ratio, and clipping limits the variance caused by extreme ratios. It is still a surrogate: token-level ratios do not exactly reproduce the sequence-level distribution of the current policy, and clipping adds bias in exchange for stability.

GSPO uses a sequence-level importance weight, the geometric mean of the token ratios, and clips that sequence weight. The geometric mean is less sensitive to one extreme token ratio, so sequence-level clipping can be more stable when token ratios are noisy. The tradeoff is that an entire sequence is clipped together, which can discard useful token-level updates. GSPO is preferable when token-level ratios are high-variance; token-level clipping is preferable when local corrections are reliable and one does not want a single bad token to clip the whole sequence. Naive off-policy updates are preferable only when the policy has barely moved, so the bias is small.

## Off-policy experiments

Off-policy runs keep rollout batch size 256 and set train batch size to 8, so each rollout batch is reused for 32 optimizer steps. GRPO clipping uses clip range 0.2. GSPO uses clip range \(3\times 10^{-4}\).

| Method | Steps | Final validation accuracy | Final format rate | Final average length | Clip fraction at last step |
| --- | ---: | ---: | ---: | ---: | ---: |
| On-policy GRPO | 120 | 6.05% | 100% | 14.1 | — |
| Off-policy naive | 60 | 5.66% | 99.80% | 14.1 | 0 |
| Off-policy noclip | 40 | 6.64% | 100% | 14.1 | 0 |
| Off-policy GRPO clip | 40 | 4.69% | 100% | 14.1 | 0.002 |
| Off-policy GSPO | 40 | 4.69% | 90.82% | 15.1 | 0.078 |

![Off-policy comparison](results/offpolicy_comparison.png)
![Off-policy clip fraction](results/offpolicy_clip_fraction.png)

The completed off-policy reruns end in the same range as on-policy \`r1_zero\` GRPO, about 5–7%. Naive off-policy training reached 6.45% at step 40 and 5.66% at step 60. Noclip reached 6.64% at step 40. Token-level clipping and GSPO both reached 4.69% at step 40. None of these runs escaped the short placeholder regime: average length stayed near 14–15 tokens.

GSPO clipped more often than token-level GRPO clipping. Its clip fraction peaked near 0.125 and was 0.078 at step 40, while token-level clipping stayed near or below 0.011. GSPO also finished with a lower format rate, 90.82%. Within this short, single-seed comparison, GSPO was not more stable in accuracy, and its higher clip fraction shows that the sequence-level threshold was active.

An earlier detached attempt at the noclip, clip, and GSPO runs was cancelled when the launching machine disconnected. That cancelled noclip attempt had logged 34.77% validation accuracy at step 40, with train reward 0.398 and average length 140.4. The completed rerun did not reproduce that jump: it finished at 6.64% with length 14.1. The cancelled log is reported for transparency, but the table uses the completed JSON files. The cancelled clip and GSPO attempts had logged 6.25% and 4.69% at step 40, close to the completed reruns.

Because the off-policy reruns are only 40 steps and one seed, they do not establish a stable ranking. They do show that, under this budget, going off-policy did not by itself solve the zero-shot \`r1_zero\` plateau.

## Custom estimator: Damped-Std GRPO

The custom estimator changes one thing relative to GRPO constant: it keeps the mean baseline, constant length normalization, and standard-deviation normalization, but replaces the denominator \(\mathrm{std}\) by \(\mathrm{std}+0.25\).

The motivation is the difficulty reweighting derived above. Plain standard-deviation normalization upweights groups whose reward standard deviation is tiny, including nearly deterministic groups. Adding 0.25 damps that amplification. When the group standard deviation is large, the extra constant has little effect and the update resembles GRPO. When the standard deviation is near zero, the update is shrunk toward a bounded multiple of the unnormalized advantage, closer to Dr. GRPO. In the large-group limit, the induced prompt weight is proportional to

\[
\frac{1}{\sqrt{\eta(x)(1-\eta(x))}+0.25},
\]

which interpolates between \(1/\sqrt{\eta(1-\eta)}\) and a constant.

![Custom estimator](results/custom_estimator.png)

At step 60, Damped-Std GRPO reached 5.66% validation accuracy, compared with 6.05% for GRPO constant and 4.88% for Dr. GRPO. It did not beat the constant-normalization GRPO baseline. The response length still fell to 14.4, so the damping did not prevent the placeholder shortcut. With one seed, this is not evidence that the estimator is worse in general, but it did not improve on the baseline under the scaled-down setting.

## Summary of results

| Run | Prompt | Steps | Final validation accuracy |
| --- | --- | ---: | ---: |
| Prompting, \`question_only\` | \`question_only\` | — | 0.38% |
| Prompting, \`r1_zero\` | \`r1_zero\` | — | 0.08% |
| Prompting, three-shot | \`r1_zero_three_shot\` | — | 18.42% |
| Standard GRPO | \`r1_zero\` | 120 | 6.05% |
| LR \`3e-6\` | \`r1_zero\` | 60 | 0.20% |
| LR \`3e-5\` | \`r1_zero\` | 120 | 3.52% |
| LR \`1e-4\` | \`r1_zero\` | 120 | 0.00% |
| Prompt \`question_only\` + GRPO | \`question_only\` | 60 | 0.00% |
| Prompt three-shot + GRPO | \`r1_zero_three_shot\` | 60, timeout | 43.55% (from logs) |
| GRPO constant | \`r1_zero\` | 60 | 6.05% |
| Dr. GRPO | \`r1_zero\` | 60 | 4.88% |
| RFT | \`r1_zero\` | 60 | 9.18% |
| MaxRL | \`r1_zero\` | 60 | 5.86% |
| Damped-Std GRPO | \`r1_zero\` | 60 | 5.66% |
| Off-policy naive | \`r1_zero\` | 60 | 5.66% |
| Off-policy noclip | \`r1_zero\` | 40 | 6.64% |
| Off-policy clip | \`r1_zero\` | 40 | 4.69% |
| Off-policy GSPO | \`r1_zero\` | 40 | 4.69% |

The 25% validation-accuracy target is met by three-shot GRPO at step 60 (43.55%), not by zero-shot \`r1_zero\` GRPO.

