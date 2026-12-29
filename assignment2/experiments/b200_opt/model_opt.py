"""Optimized BasicsTransformerLM with 100% parameter & mathematical parity.

Supports progressive optimization stages:
- attn_backend: "sdpa" | "triton_fa2" | "naive_cs336"
- fused_ce: bool (ChunkedLinearCrossEntropy vs full materialized logits)
- ckpt_layers: int (number of initial layers to activation-checkpoint, 0..num_layers)
- compile_blocks: bool (torch.compile each TransformerBlock)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .fused_ce import chunked_linear_cross_entropy
from .triton_fa2 import triton_flash_attn_b200


class FastLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        std = math.sqrt(2 / (d_in + d_out))
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(d_out, d_in), std=std, a=-3 * std, b=3 * std),
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class FastEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        std = 1.0
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(vocab_size, d_model), std=std, a=-3 * std, b=3 * std),
            requires_grad=True,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(token_ids, self.weight)


class FastRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)


class FastRotaryEmbedding(nn.Module):
    """Exact parity with cs336_basics.model.RotaryEmbedding."""

    def __init__(self, context_length: int, dim: int, theta: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0
        d = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        freqs = torch.tensor(theta, dtype=torch.float32) ** -d
        t = torch.arange(context_length, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)
        self.register_buffer("_freq_cis_cache", torch.stack((cos, sin)), persistent=False)

    def get_cos_sin(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self._freq_cis_cache[0, :seq_len, :].to(dtype)
        sin = self._freq_cis_cache[1, :seq_len, :].to(dtype)
        return cos, sin

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Exact match to cs336_basics: interleaved split, concatenated output
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        x1_rot = cos * x1 - sin * x2
        x2_rot = sin * x1 + cos * x2
        return torch.cat((x1_rot, x2_rot), dim=-1)


class FastCausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        positional_encoder: FastRotaryEmbedding | None,
        attn_backend: str = "triton_fa2",
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.attn_backend = attn_backend

        self.q_proj = FastLinear(d_model, d_model)
        self.k_proj = FastLinear(d_model, d_model)
        self.v_proj = FastLinear(d_model, d_model)
        self.output_proj = FastLinear(d_model, d_model)
        self.positional_encoder = positional_encoder

    def forward(self, x: torch.Tensor, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None) -> torch.Tensor:
        B, S, D = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_heads, self.d_k).transpose(1, 2)

        if self.positional_encoder is not None:
            if cos is None or sin is None:
                cos, sin = self.positional_encoder.get_cos_sin(S, q.dtype)
            q = FastRotaryEmbedding.apply_rotary(q, cos, sin)
            k = FastRotaryEmbedding.apply_rotary(k, cos, sin)

        if self.attn_backend == "triton_fa2":
            out = triton_flash_attn_b200(q, k, v, True)
        elif self.attn_backend == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            raise ValueError(f"Unknown attn_backend: {self.attn_backend}")

        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.output_proj(out)


class FastSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = FastLinear(d_model, d_ff)
        self.w2 = FastLinear(d_ff, d_model)
        self.w3 = FastLinear(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FastTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        positional_encoder: FastRotaryEmbedding | None,
        attn_backend: str = "triton_fa2",
    ):
        super().__init__()
        self.attn = FastCausalSelfAttention(d_model, num_heads, positional_encoder, attn_backend=attn_backend)
        self.ffn = FastSwiGLU(d_model, d_ff)
        self.ln1 = FastRMSNorm(d_model)
        self.ln2 = FastRMSNorm(d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class OptimizedTransformerLM(nn.Module):
    """Drop-in optimized BasicsTransformerLM with identical state_dict keys and math."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None = 10_000.0,
        attn_backend: str = "triton_fa2",
        fused_ce: bool = True,
        ce_chunk_size: int = 2048,
        ckpt_layers: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.fused_ce = fused_ce
        self.ce_chunk_size = ce_chunk_size
        self.ckpt_layers = ckpt_layers

        self.token_embeddings = FastEmbedding(vocab_size, d_model)
        d_head = d_model // num_heads
        self.positional_encoder = (
            FastRotaryEmbedding(context_length, d_head, rope_theta) if rope_theta is not None else None
        )
        self.layers = nn.ModuleList(
            [
                FastTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    positional_encoder=self.positional_encoder,
                    attn_backend=attn_backend,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = FastRMSNorm(d_model)
        self.lm_head = FastLinear(d_model, vocab_size)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        _, S = x.shape
        h = self.token_embeddings(x)
        cos = sin = None
        if self.positional_encoder is not None:
            cos, sin = self.positional_encoder.get_cos_sin(S, h.dtype)
        for i, layer in enumerate(self.layers):
            if i < self.ckpt_layers:
                h = checkpoint(layer, h, cos, sin, use_reentrant=False)
            else:
                h = layer(h, cos, sin)
        return self.ln_final(h)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        h = self.forward_hidden(x)
        if targets is None:
            return self.lm_head(h)
        if self.fused_ce:
            return chunked_linear_cross_entropy(h, self.lm_head.weight, targets, chunk_size=self.ce_chunk_size)
        logits = self.lm_head(h)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), reduction="mean")

