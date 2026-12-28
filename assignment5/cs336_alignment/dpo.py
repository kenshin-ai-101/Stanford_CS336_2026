from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from .sft_data import ALPACA_SFT_TEMPLATE


def _sequence_log_prob(
    model: torch.nn.Module,
    token_ids: list[int],
) -> torch.Tensor:
    device = next(model.parameters()).device
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    input_ids = ids[:, :-1]
    labels = ids[:, 1:]
    logits = model(input_ids).logits
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(
        log_probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)
    return token_log_probs.sum()


def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """Compute per-instance DPO loss using the Alpaca template and appended EOS."""
    chosen_text = ALPACA_SFT_TEMPLATE.format(
        instruction=prompt, response=response_chosen
    )
    rejected_text = ALPACA_SFT_TEMPLATE.format(
        instruction=prompt, response=response_rejected
    )

    chosen_ids = tokenizer.encode(chosen_text, add_special_tokens=True)
    rejected_ids = tokenizer.encode(rejected_text, add_special_tokens=True)

    if tokenizer.eos_token_id is not None:
        chosen_ids = chosen_ids + [tokenizer.eos_token_id]
        rejected_ids = rejected_ids + [tokenizer.eos_token_id]

    lm_device = next(lm.parameters()).device

    pi_logp_chosen = _sequence_log_prob(lm, chosen_ids)
    pi_logp_rejected = _sequence_log_prob(lm, rejected_ids)

    with torch.no_grad():
        ref_logp_chosen = _sequence_log_prob(lm_ref, chosen_ids).to(lm_device)
        ref_logp_rejected = _sequence_log_prob(lm_ref, rejected_ids).to(lm_device)

    pi_logratios = pi_logp_chosen - pi_logp_rejected
    ref_logratios = ref_logp_chosen - ref_logp_rejected
    loss = -F.logsigmoid(beta * (pi_logratios - ref_logratios))
    return loss
