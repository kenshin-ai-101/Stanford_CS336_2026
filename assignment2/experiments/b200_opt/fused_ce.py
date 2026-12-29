"""Memory-efficient Chunked / Fused LM-Head + Cross-Entropy.

Avoids materializing the full [B*S, V] logits tensor (e.g., [32768, 151936] = 10-20 GiB)
by computing F.linear + cross_entropy and their backward gradients in sequence chunks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        # x: (N, D), weight: (V, D), targets: (N,)
        N = x.shape[0]
        loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            x_c = x[start:end]
            t_c = targets[start:end]
            logits_c = F.linear(x_c, weight)
            loss_sum = loss_sum + F.cross_entropy(logits_c.float(), t_c, reduction="sum")

        ctx.save_for_backward(x, weight, targets)
        ctx.chunk_size = chunk_size
        return loss_sum / N

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        N = x.shape[0]

        dx = torch.empty_like(x)
        dw = torch.zeros_like(weight)
        scale = grad_output.float() / N

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            x_c = x[start:end]
            t_c = targets[start:end]

            logits_c = F.linear(x_c, weight)
            probs_c = torch.softmax(logits_c.float(), dim=-1)
            row_idx = torch.arange(end - start, device=x.device)
            probs_c[row_idx, t_c] -= 1.0
            probs_c.mul_(scale)
            dlogits_c = probs_c.to(x.dtype)

            dx[start:end] = torch.matmul(dlogits_c, weight)
            dw.addmm_(dlogits_c.t(), x_c)

        return dx, dw, None, None


def chunked_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Compute mean cross-entropy(F.linear(x, weight), targets) without full logits."""
    x_2d = x.reshape(-1, x.shape[-1])
    t_1d = targets.reshape(-1)
    return _ChunkedLinearCrossEntropyFn.apply(x_2d, weight, t_1d, chunk_size)

