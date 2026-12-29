"""
Reusable Transformer LM training, evaluation, ablation variants, and decoding
built directly on cs336_basics.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from cs336_basics.data import get_batch
from cs336_basics.layers import (
    Linear,
    RMSNorm,
    TransformerBlock,
    TransformerLM,
    silu,
    softmax,
)
from cs336_basics.nn_utils import cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule
from cs336_basics.serialization import save_checkpoint


class SiLUFFN(nn.Module):
    """Non-gated SiLU FFN: W2(SiLU(W1(x))) with d_ff = 4 * d_model for parameter parity."""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)))


class PostNormTransformerBlock(TransformerBlock):
    """Post-norm Transformer block: z = RMSNorm(x + Attn(x)); y = RMSNorm(z + FFN(z))."""

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = self.ln1(x + self.attn(x, token_positions=token_positions))
        x = self.ln2(x + self.ffn(x))
        return x


def build_model(
    vocab_size: int,
    context_length: int,
    d_model: int = 512,
    num_layers: int = 4,
    num_heads: int = 16,
    d_ff: int = 1344,
    rope_theta: float = 10000.0,
    variant: str = "baseline",
    device: str = "cuda",
) -> TransformerLM:
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta,
        device=device,
    )

    if variant == "baseline":
        pass
    elif variant == "no_rmsnorm":
        for layer in model.layers:
            layer.ln1 = nn.Identity()
            layer.ln2 = nn.Identity()
        model.ln_final = nn.Identity()
    elif variant == "post_norm":
        model.layers = nn.ModuleList(
            [
                PostNormTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    device=device,
                )
                for _ in range(num_layers)
            ]
        )
        model.ln_final = nn.Identity()
    elif variant == "nope":
        for layer in model.layers:
            layer.attn.rope = None
    elif variant == "silu":
        silu_dff = 4 * d_model  # 2048 for d_model=512 (~matched params to SwiGLU d_ff=1344)
        for layer in model.layers:
            layer.ffn = SiLUFFN(d_model=d_model, d_ff=silu_dff, device=device)
    elif variant == "weight_tying":
        # Speedrun-inspired modification: tie input embedding and LM head weights
        # with smaller init std as noted in Section 7.5 of the PDF
        nn.init.normal_(model.token_embeddings.weight, mean=0.0, std=0.02)
        model.lm_head.weight = model.token_embeddings.weight
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return model


@dataclass
class TrainConfig:
    run_name: str
    train_npy: str
    val_npy: str
    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10000.0
    variant: str = "baseline"
    batch_size: int = 64
    total_steps: int = 2500
    max_lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 32
    seed: int = 42
    use_bf16: bool = True
    use_compile: bool = False
    save_ckpt_path: str | None = None


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    val_data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    num_batches: int = 32,
    use_bf16: bool = True,
) -> float:
    model.eval()
    losses = []
    # Deterministic validation sampling using fixed RNG state
    rng_state = np.random.get_state()
    np.random.seed(12345)
    try:
        for _ in range(num_batches):
            x, y = get_batch(val_data, batch_size, context_length, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.startswith("cuda")):
                logits = model(x)
                loss = cross_entropy(logits.float(), y)
            losses.append(float(loss.item()))
    finally:
        np.random.set_state(rng_state)
    model.train()
    return float(np.mean(losses))


def train_model(cfg: TrainConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(cfg.seed)

    train_data = np.load(cfg.train_npy, mmap_mode="r")
    val_data = np.load(cfg.val_npy, mmap_mode="r")

    model = build_model(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
        variant=cfg.variant,
        device=device,
    )
    total_params = sum(p.numel() for p in model.parameters())
    non_emb_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if "token_embeddings" not in n and "lm_head" not in n
    )

    run_model = torch.compile(model) if (cfg.use_compile and device == "cuda") else model

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.max_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    warmup_iters = max(1, int(cfg.warmup_ratio * cfg.total_steps))
    min_lr = cfg.max_lr * cfg.min_lr_ratio
    tokens_per_step = cfg.batch_size * cfg.context_length

    history: list[dict[str, Any]] = []
    diverged = False
    t_start = time.perf_counter()

    # Initial validation loss at step 0
    val_bs = min(64, max(cfg.batch_size, 16))
    init_val = evaluate_loss(run_model, val_data, val_bs, cfg.context_length, device, cfg.eval_batches, cfg.use_bf16)
    history.append({
        "step": 0,
        "tokens": 0,
        "wall_sec": 0.0,
        "lr": 0.0,
        "train_loss": init_val,
        "val_loss": init_val,
    })

    run_model.train()
    running_train_loss = 0.0
    running_count = 0

    for step in range(1, cfg.total_steps + 1):
        lr = get_lr_cosine_schedule(
            it=step,
            max_learning_rate=cfg.max_lr,
            min_learning_rate=min_lr,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=cfg.total_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, cfg.batch_size, cfg.context_length, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16 and device == "cuda"):
            logits = run_model(x)
            loss = cross_entropy(logits.float(), y)

        loss_val = float(loss.item())
        if not math.isfinite(loss_val) or loss_val > 25.0:
            diverged = True
            history.append({
                "step": step,
                "tokens": step * tokens_per_step,
                "wall_sec": round(time.perf_counter() - t_start, 2),
                "lr": lr,
                "train_loss": loss_val if math.isfinite(loss_val) else None,
                "val_loss": None,
                "diverged": True,
            })
            print(f"[{cfg.run_name}] DIVERGED at step {step} (loss={loss_val})")
            break

        loss.backward()
        if cfg.grad_clip > 0:
            gradient_clipping(model.parameters(), cfg.grad_clip)
        optimizer.step()

        running_train_loss += loss_val
        running_count += 1

        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            val_loss = evaluate_loss(run_model, val_data, val_bs, cfg.context_length, device, cfg.eval_batches, cfg.use_bf16)
            avg_train = running_train_loss / max(1, running_count)
            running_train_loss = 0.0
            running_count = 0
            elapsed = time.perf_counter() - t_start
            rec = {
                "step": step,
                "tokens": step * tokens_per_step,
                "wall_sec": round(elapsed, 2),
                "lr": lr,
                "train_loss": round(avg_train, 4),
                "val_loss": round(val_loss, 4),
            }
            history.append(rec)
            print(
                f"[{cfg.run_name}] step {step}/{cfg.total_steps} | "
                f"tokens {step*tokens_per_step/1e6:.2f}M | "
                f"train {avg_train:.4f} | val {val_loss:.4f} | "
                f"lr {lr:.2e} | {elapsed:.1f}s"
            )
            if not math.isfinite(val_loss) or val_loss > 25.0:
                diverged = True
                break

    total_sec = time.perf_counter() - t_start
    final_step = history[-1]["step"]
    total_tokens_done = final_step * tokens_per_step
    tokens_per_sec = total_tokens_done / max(1e-6, total_sec)

    if cfg.save_ckpt_path and not diverged:
        os.makedirs(os.path.dirname(cfg.save_ckpt_path), exist_ok=True)
        save_checkpoint(model, optimizer, final_step, cfg.save_ckpt_path)

    valid_vals = [h["val_loss"] for h in history if h.get("val_loss") is not None and math.isfinite(h["val_loss"])]
    return {
        "config": asdict(cfg),
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "diverged": diverged,
        "final_step": final_step,
        "total_tokens": total_tokens_done,
        "total_sec": round(total_sec, 2),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "final_val_loss": history[-1].get("val_loss"),
        "best_val_loss": min(valid_vals) if valid_vals else None,
        "history": history,
    }


@torch.no_grad()
def generate_text(
    model: TransformerLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_p: float = 0.9,
    eos_token: str = "<|endoftext|>",
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Autoregressive decoding with temperature scaling and top-p (nucleus) sampling."""
    torch.manual_seed(seed)
    model.eval()
    eos_id = tokenizer.bytes_to_id.get(eos_token.encode("utf-8"), None)
    prompt_ids = tokenizer.encode(prompt)
    ids = list(prompt_ids)
    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        ctx = ids[-model.context_length :]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        logits = model(x)[0, -1, :].float()

        if temperature <= 0.0:
            next_id = int(torch.argmax(logits).item())
        else:
            scaled = logits / temperature
            probs = softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                # Keep smallest set whose cumulative probability >= top_p
                mask = (cumsum - sorted_probs) > top_p
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum()
                sampled_idx = torch.multinomial(sorted_probs, num_samples=1)
                next_id = int(sorted_indices[sampled_idx].item())
            else:
                next_id = int(torch.multinomial(probs, num_samples=1).item())

        ids.append(next_id)
        generated_ids.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break

    return {
        "prompt": prompt,
        "temperature": temperature,
        "top_p": top_p,
        "num_generated_tokens": len(generated_ids),
        "hit_eos": eos_id is not None and len(generated_ids) > 0 and generated_ids[-1] == eos_id,
        "full_text": tokenizer.decode(ids),
        "generated_text": tokenizer.decode(generated_ids),
    }
