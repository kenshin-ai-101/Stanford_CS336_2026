from __future__ import annotations

from typing import Callable, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize prompt and output strings separately, concatenate without adding
    special tokens, right-pad to max length, and return shifted input_ids,
    labels, and response_mask aligned with labels.
    """
    prompt_ids_list = [
        tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs
    ]
    output_ids_list = [
        tokenizer.encode(o, add_special_tokens=False) for o in output_strs
    ]

    concat_lens = [len(p) + len(o) for p, o in zip(prompt_ids_list, output_ids_list)]
    max_len = max(concat_lens)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    batch_size = len(prompt_strs)
    full_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    response_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)

    for i, (p_ids, o_ids) in enumerate(zip(prompt_ids_list, output_ids_list)):
        p_len = len(p_ids)
        o_len = len(o_ids)
        seq = p_ids + o_ids
        full_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        if o_len > 0:
            start = max(0, p_len - 1)
            end = p_len + o_len - 1
            response_mask[i, start:end] = True

    input_ids = full_ids[:, :-1]
    labels = full_ids[:, 1:]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }


def compute_entropy(logits: Tensor) -> Tensor:
    """Compute per-token entropy over the vocabulary dimension."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    return -(probs * log_probs).sum(dim=-1)


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: Tensor,
    labels: Tensor,
    return_token_entropy: bool = False,
) -> dict[str, Tensor]:
    """Compute per-token conditional log-probabilities and optional entropy."""
    logits = model(input_ids).logits
    log_probs_vocab = F.log_softmax(logits, dim=-1)
    log_probs = torch.gather(
        log_probs_vocab, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)

    result: dict[str, Tensor] = {"log_probs": log_probs}
    if return_token_entropy:
        result["token_entropy"] = compute_entropy(logits)
    return result


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[Tensor, dict[str, float]]:
    """Score rollout responses against repeated ground truths."""
    rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []

    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        scores = reward_fn(response, ground_truth)
        rewards.append(float(scores["reward"]))
        format_rewards.append(float(scores.get("format_reward", 0.0)))
        answer_rewards.append(float(scores.get("answer_reward", 0.0)))

    raw_rewards = torch.tensor(rewards, dtype=torch.float32)
    n = max(len(rewards), 1)
    metadata = {
        "mean_reward": sum(rewards) / n,
        "mean_format_reward": sum(format_rewards) / n,
        "mean_answer_reward": sum(answer_rewards) / n,
    }
    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[Tensor, dict[str, float]]:
    """Compute group-normalized advantages from raw rewards."""
    rewards_f = raw_rewards.to(dtype=torch.float32)
    grouped = rewards_f.view(-1, group_size)
    group_mean = grouped.mean(dim=-1, keepdim=True)
    group_std = grouped.std(dim=-1, keepdim=True)

    if baseline == "mean":
        advantages = grouped - group_mean
    elif baseline == "none":
        advantages = grouped
    else:
        raise ValueError(f"Unsupported baseline: {baseline}")

    if advantage_normalizer == "std":
        advantages = advantages / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = advantages / (group_mean + advantage_eps)
    elif advantage_normalizer == "none":
        pass
    else:
        raise ValueError(f"Unsupported advantage_normalizer: {advantage_normalizer}")

    advantages = advantages.view(-1)
    metadata = {
        "mean_reward": float(rewards_f.mean().item()),
        "std_reward": float(rewards_f.std().item()) if rewards_f.numel() > 1 else 0.0,
        "max_reward": float(rewards_f.max().item()),
        "min_reward": float(rewards_f.min().item()),
    }
    return advantages, metadata


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: Tensor,
    policy_log_probs: Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: Tensor | None = None,
    cliprange: float | None = None,
    response_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute per-token policy gradient loss for on-policy and off-policy variants."""
    adv = raw_rewards_or_advantages
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)
    adv = adv.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)

    if importance_reweighting_method == "none":
        loss = -adv * policy_log_probs
        return loss, {}

    if old_log_probs is None:
        raise ValueError(
            f"old_log_probs is required for importance_reweighting_method={importance_reweighting_method!r}"
        )

    old_lp = old_log_probs.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)

    if importance_reweighting_method == "noclip":
        ratio = torch.exp(policy_log_probs - old_lp)
        loss = -adv * ratio
        return loss, {"ratio": ratio.detach()}

    if cliprange is None:
        raise ValueError(
            f"cliprange is required for importance_reweighting_method={importance_reweighting_method!r}"
        )

    if importance_reweighting_method == "grpo":
        ratio = torch.exp(policy_log_probs - old_lp)
        clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_obj = ratio * adv
        clipped_obj = clipped_ratio * adv
        loss = -torch.minimum(unclipped_obj, clipped_obj)
        clipped_mask = (clipped_obj < unclipped_obj).to(policy_log_probs.dtype)
        return loss, {"clipped": clipped_mask.detach()}

    if importance_reweighting_method == "gspo":
        log_ratio = policy_log_probs - old_lp
        if response_mask is not None:
            mask_f = response_mask.to(
                device=policy_log_probs.device, dtype=policy_log_probs.dtype
            )
            seq_log_ratio = (log_ratio * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(
                dim=-1, keepdim=True
            ).clamp(min=1.0)
        else:
            seq_log_ratio = log_ratio.mean(dim=-1, keepdim=True)

        seq_ratio = torch.exp(seq_log_ratio)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_obj = seq_ratio * adv
        clipped_obj = clipped_seq_ratio * adv
        seq_loss = -torch.minimum(unclipped_obj, clipped_obj)
        per_token_loss = seq_loss.expand_as(policy_log_probs)
        clipped_mask = (clipped_obj < unclipped_obj).to(policy_log_probs.dtype)
        return per_token_loss, {"clipped": clipped_mask.detach()}

    raise ValueError(
        f"Unsupported importance_reweighting_method: {importance_reweighting_method}"
    )


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: Tensor,
    mask: Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> Tensor:
    """Aggregate per-token policy gradient loss over response mask and batch."""
    mask_f = mask.to(
        device=per_token_policy_gradient_loss.device,
        dtype=per_token_policy_gradient_loss.dtype,
    )
    masked_loss = per_token_policy_gradient_loss * mask_f

    if loss_normalization == "sequence":
        seq_lengths = mask_f.sum(dim=-1).clamp(min=1.0)
        per_seq_loss = masked_loss.sum(dim=-1) / seq_lengths
        return per_seq_loss.mean()

    if loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError(
                "normalization_constant is required when loss_normalization='constant'"
            )
        return masked_loss.sum() / float(normalization_constant)

    raise ValueError(f"Unsupported loss_normalization: {loss_normalization}")


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[Tensor, dict[str, Tensor | float]]:
    """Execute one GRPO optimization step with gradient accumulation."""
    raw_rewards, reward_meta = compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
    )
    advantages, adv_meta = compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
    )

    tokenized = tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer,
    )

    device = next(model.parameters()).device
    input_ids = tokenized["input_ids"].to(device)
    labels = tokenized["labels"].to(device)
    response_mask = tokenized["response_mask"].to(device)
    advantages = advantages.to(device)
    old_lp_all = old_log_probs.to(device) if old_log_probs is not None else None

    batch_size = input_ids.shape[0]
    if batch_size % gradient_accumulation_steps != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by gradient_accumulation_steps ({gradient_accumulation_steps})"
        )
    microbatch_size = batch_size // gradient_accumulation_steps

    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    last_loss_meta: dict[str, Tensor] = {}

    for step in range(gradient_accumulation_steps):
        start = step * microbatch_size
        end = start + microbatch_size

        mb_input_ids = input_ids[start:end]
        mb_labels = labels[start:end]
        mb_mask = response_mask[start:end]
        mb_advantages = advantages[start:end]
        mb_old_lp = old_lp_all[start:end] if old_lp_all is not None else None

        log_prob_out = get_response_log_probs(
            model=model,
            input_ids=mb_input_ids,
            labels=mb_labels,
            return_token_entropy=False,
        )
        per_token_loss, loss_meta = compute_policy_gradient_loss(
            raw_rewards_or_advantages=mb_advantages,
            policy_log_probs=log_prob_out["log_probs"],
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=mb_old_lp,
            cliprange=cliprange,
            response_mask=mb_mask,
        )
        mb_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=mb_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )
        if loss_normalization == "sequence":
            scaled_loss = mb_loss * (microbatch_size / batch_size)
        else:
            scaled_loss = mb_loss
        scaled_loss.backward()
        total_loss = total_loss + scaled_loss.detach().to(torch.float32)
        last_loss_meta = loss_meta

    grad_norm: Tensor | float = 0.0
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    metadata: dict[str, Tensor | float] = {
        **reward_meta,
        **adv_meta,
        **last_loss_meta,
        "grad_norm": grad_norm,
    }
    return total_loss, metadata
