"""Verify exact numerical parity of OptimizedTransformerLM + ChunkedLinearCrossEntropy + Triton FA-2
against unmodified cs336_basics (BasicsTransformerLM, cross_entropy, AdamW).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Ensure assignment2 root is on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cs336_basics.model import BasicsTransformerLM  # noqa: E402
from cs336_basics.nn_utils import cross_entropy as ref_cross_entropy  # noqa: E402
from cs336_basics.optimizer import AdamW as RefAdamW  # noqa: E402

from experiments.b200_opt.model_opt import OptimizedTransformerLM  # noqa: E402
from experiments.b200_opt.triton_fa2 import HAS_TRITON, triton_flash_attn_b200  # noqa: E402


def verify_model_parity(device: str = "cpu", attn_backend: str = "sdpa", dtype: torch.dtype = torch.bfloat16):
    torch.manual_seed(1234)
    cfg = dict(
        vocab_size=257,
        context_length=256,
        d_model=256,
        num_layers=2,
        num_heads=4,
        d_ff=512,
        rope_theta=10_000.0,
    )
    B, S = 2, 256
    x = torch.randint(0, cfg["vocab_size"], (B, S), device=device)
    y = torch.randint(0, cfg["vocab_size"], (B, S), device=device)

    ref_model = BasicsTransformerLM(**cfg).to(device=device, dtype=dtype)
    opt_model = OptimizedTransformerLM(
        **cfg, attn_backend=attn_backend, fused_ce=True, ce_chunk_size=64, ckpt_layers=1
    ).to(device=device, dtype=dtype)
    opt_model.load_state_dict(ref_model.state_dict())

    # Reference step
    ref_opt = RefAdamW(ref_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    ref_opt.zero_grad()
    ref_logits = ref_model(x)
    ref_loss = ref_cross_entropy(ref_logits.float(), y)
    ref_loss.backward()

    # Optimized step
    use_fused = device.startswith("cuda")
    opt_opt = torch.optim.AdamW(
        opt_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=use_fused
    )
    opt_opt.zero_grad()
    opt_loss = opt_model(x, targets=y)
    opt_loss.backward()

    loss_diff = abs(ref_loss.float().item() - opt_loss.float().item())

    max_grad_diff = 0.0
    max_grad_rel = 0.0
    for (n, rp), (_, op) in zip(ref_model.named_parameters(), opt_model.named_parameters()):
        g_diff = (rp.grad.float() - op.grad.float()).abs().max().item()
        g_norm = rp.grad.float().abs().max().item() + 1e-8
        max_grad_diff = max(max_grad_diff, g_diff)
        max_grad_rel = max(max_grad_rel, g_diff / g_norm)

    ref_opt.step()
    opt_opt.step()

    max_param_diff = 0.0
    for (n, rp), (_, op) in zip(ref_model.named_parameters(), opt_model.named_parameters()):
        p_diff = (rp.data.float() - op.data.float()).abs().max().item()
        max_param_diff = max(max_param_diff, p_diff)

    result = {
        "device": device,
        "attn_backend": attn_backend,
        "dtype": str(dtype),
        "ref_loss": ref_loss.float().item(),
        "opt_loss": opt_loss.float().item(),
        "loss_abs_diff": loss_diff,
        "max_grad_abs_diff": max_grad_diff,
        "max_grad_rel_diff": max_grad_rel,
        "max_param_step_abs_diff": max_param_diff,
    }
    print("Model parity:", result)
    assert loss_diff < 2e-2, f"Loss diff too large: {loss_diff}"
    assert max_grad_diff < 5e-2, f"Grad diff too large: {max_grad_diff}"
    assert max_param_diff < 2e-2, f"Param diff too large: {max_param_diff}"
    return result


def verify_triton_fa2_parity(device: str = "cuda"):
    assert HAS_TRITON and torch.cuda.is_available()
    torch.manual_seed(42)
    B, H, S, D = 2, 8, 512, 128
    q = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, S, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn_like(q)

    # Reference SDPA
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True)
    o_ref.backward(do)

    # Custom Triton FA-2
    o_tri = triton_flash_attn_b200(q, k, v, True)
    o_tri.backward(do)

    res = {
        "out_max_abs_diff": (o_ref.float() - o_tri.float()).abs().max().item(),
        "dq_max_abs_diff": (q_ref.grad.float() - q.grad.float()).abs().max().item(),
        "dk_max_abs_diff": (k_ref.grad.float() - k.grad.float()).abs().max().item(),
        "dv_max_abs_diff": (v_ref.grad.float() - v.grad.float()).abs().max().item(),
    }
    print("Triton FA-2 parity:", res)
    assert res["out_max_abs_diff"] < 2e-2
    assert res["dq_max_abs_diff"] < 5e-2
    assert res["dk_max_abs_diff"] < 5e-2
    assert res["dv_max_abs_diff"] < 5e-2
    return res


if __name__ == "__main__":
    verify_model_parity(device="cpu", attn_backend="sdpa", dtype=torch.bfloat16)
    print("CPU parity PASSED!")

