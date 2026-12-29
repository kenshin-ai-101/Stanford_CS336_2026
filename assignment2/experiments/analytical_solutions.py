from __future__ import annotations

import json
import math
from pathlib import Path

import torch


def run_mixed_precision_accumulation() -> dict:
    # Exact 4 snippets from Problem (mixed_precision_accumulation)
    s1 = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s1 += torch.tensor(0.01, dtype=torch.float32)

    s2 = torch.tensor(0, dtype=torch.float16)
    for _ in range(1000):
        s2 += torch.tensor(0.01, dtype=torch.float16)

    s3 = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s3 += torch.tensor(0.01, dtype=torch.float16)

    s4 = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        x = torch.tensor(0.01, dtype=torch.float16)
        s4 += x.type(torch.float32)

    fp16_001 = float(torch.tensor(0.01, dtype=torch.float16).item())
    return {
        "fp32_accum_fp32_addend": float(s1.item()),
        "fp16_accum_fp16_addend": float(s2.item()),
        "fp32_accum_fp16_addend": float(s3.item()),
        "fp32_accum_fp16_cast_fp32": float(s4.item()),
        "exact_expected": 10.0,
        "fp16_representation_of_0_01": fp16_001,
        "1000_times_fp16_0_01": 1000.0 * fp16_001,
    }


def compute_model_accounting() -> dict:
    # Table 1 model configs (vocab_size = 10000, context_length = 512 default)
    vocab_size = 10000
    configs = {
        "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
        "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
        "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
        "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
        "10B": {"d_model": 4608, "d_ff": 12288, "num_layers": 50, "num_heads": 36},
    }
    # BasicsTransformerLM exact parameter count:
    # token_embeddings: vocab_size * d_model
    # lm_head: vocab_size * d_model (untied in BasicsTransformerLM)
    # ln_final: d_model
    # per layer:
    #   ln1, ln2: 2 * d_model
    #   attn (q,k,v,o): 4 * d_model * d_model
    #   swiglu (w1,w2,w3): 3 * d_model * d_ff
    out = {}
    for name, c in configs.items():
        d, dff, L = c["d_model"], c["d_ff"], c["num_layers"]
        per_layer = 2 * d + 4 * d * d + 3 * d * dff
        total_params = 2 * vocab_size * d + d + L * per_layer
        # FP32 AdamW memory: params (4B) + grads (4B) + m (4B) + v (4B) = 16B/param
        out[name] = {
            **c,
            "total_params": total_params,
            "params_fp32_gib": total_params * 4 / (1024**3),
            "grads_fp32_gib": total_params * 4 / (1024**3),
            "opt_adamw_fp32_gib": total_params * 8 / (1024**3),
            "total_static_fp32_gib": total_params * 16 / (1024**3),
            "sharded_opt_2gpu_static_gib": (total_params * 4 + total_params * 4 + total_params * 8 / 2) / (1024**3),
            "fsdp_2gpu_static_gib": (total_params * 16 / 2) / (1024**3),
        }

    # Problem (memory_profiling)(d): XL residual stream tensor size in MiB (FP32)
    # batch_size = 4, d_model = 2560
    residual_mib = {}
    for seq_len in [128, 512, 2048]:
        bytes_sz = 4 * seq_len * 2560 * 4
        residual_mib[str(seq_len)] = bytes_sz / (1024**2)

    # Problem (pytorch_attention): attention score/prob memory for B=8, S=4096, 8192, 16384 in FP32
    attn_mem = {}
    for S in [256, 1024, 4096, 8192, 16384]:
        # S = QK^T (B, S, S), P = softmax(S) (B, S, S); during backward dP, dS also allocated
        one_ss_gib = 8 * S * S * 4 / (1024**3)
        attn_mem[str(S)] = {
            "single_BxSxS_fp32_gib": one_ss_gib,
            "fwd_saved_S_and_P_fp32_gib": 2 * one_ss_gib,
        }

    return {"models": out, "xl_residual_stream_fp32_mib": residual_mib, "pytorch_attention_ss_fp32_gib": attn_mem}


def verify_gradient_checkpointing() -> dict:
    # For N=32 blocks (XL model):
    # Single-level checkpointing every k blocks:
    # Stored checkpoints: ceil(N / k) boundary activations
    # Recomputed during backward of 1 chunk: k blocks' internal activations
    # If each block has C_int internal activation units and 1 boundary residual unit (approx ratio r = internal/boundary):
    N = 32
    grid = []
    for k in [1, 2, 4, 6, 8, 16, 32]:
        num_ckpts = math.ceil(N / k)
        grid.append({"chunk_size_k": k, "num_checkpoints": num_ckpts, "sum_ckpts_plus_k": num_ckpts + k})
    return {
        "N": N,
        "optimal_recursive_memory": "O(log N)",
        "optimal_recursive_compute": "O(N log N)",
        "single_recomp_optimal_k": "sqrt(N) (~5.66 for N=32, so k=4..8)",
        "single_recomp_compute_overhead": "1 extra forward pass (+33% total fwd+bwd FLOPs, from 3x to 4x fwd)",
        "chunk_grid": grid,
    }


def verify_parallelism_calcs() -> dict:
    # SwiGLU FFN: x (B, D), W1, W2 (D, D_FF), W3 (D_FF, D), FP16 (2 bytes/elem)
    # Forward matmuls: xW1, xW2, zW3 -> 3 * 2 * B * D * D_FF = 6 B D D_FF FLOPs
    # Backward matmuls: dy W3^T, dx1 W1^T, dx2 W2^T (3 d_act) + z^T dy, x^T dx2, x^T dx1 (3 d_weight)
    # -> 6 * 2 * B * D * D_FF = 12 B D D_FF FLOPs
    # Numerical sanity check with concrete values:
    # B = 65536 tokens, D = 4096, D_FF = 12288, C = 989e12 FLOP/s (H100 BF16), W = 450e9 B/s (NVLink)
    B, D, D_FF = 65536, 4096, 12288
    C = 989e12
    W = 450e9

    # 1. Alternate ring all-reduce:
    # N-1 steps, each step sends full tensor of size S bytes -> (N - 1) * S / W seconds
    # Standard ring all-reduce: 2 * ((N - 1) / N) * S / W seconds (factor of N/2 faster!)

    # 2. DP (N_DP devices, each has batch B / N_DP):
    # Backward FLOPs per device: 12 * (B / N_DP) * D * D_FF
    # Backward compute time: 12 * B * D * D_FF / (N_DP * C)
    # Weights to all-reduce: 3 * D * D_FF params * 2 bytes = 6 * D * D_FF bytes
    # Ring all-reduce time: 2 * ((N_DP - 1) / N_DP) * (6 * D * D_FF) / W = 12 * ((N_DP - 1) / N_DP) * D * D_FF / W
    # Overlap condition: T_comm <= T_comp
    # 12 * ((N_DP - 1) / N_DP) * D * D_FF / W <= 12 * B * D * D_FF / (N_DP * C)
    # => N_DP - 1 <= B * W / C  =>  N_DP <= 1 + B * W / C  (or with approx 2S/W: N_DP <= B * W / C)
    n_dp_max_exact = 1.0 + B * W / C
    n_dp_max_approx = B * W / C

    # 3. FSDP (N_FSDP devices):
    # Forward FLOPs per device: 6 * (B / N_FSDP) * D * D_FF
    # Backward FLOPs per device: 12 * (B / N_FSDP) * D * D_FF
    # Forward comm: all-gather W1, W2, W3 (total size S = 6 D D_FF bytes)
    # Ring all-gather time: ((N_FSDP - 1) / N_FSDP) * 6 * D * D_FF / W
    # Forward bound: ((N_FSDP - 1) / N_FSDP) * 6 D D_FF / W <= 6 B D D_FF / (N_FSDP * C)
    # => N_FSDP - 1 <= B * W / C  =>  N_FSDP <= 1 + B * W / C
    # Backward comm: all-gather W1,W2,W3 + reduce-scatter dW1,dW2,dW3 = 2 * ((N_FSDP - 1) / N_FSDP) * 6 D D_FF / W
    # Backward bound: 12 * ((N_FSDP - 1) / N_FSDP) * D D_FF / W <= 12 B D D_FF / (N_FSDP * C)
    # => N_FSDP - 1 <= B * W / C  =>  N_FSDP <= 1 + B * W / C (exact same bound!)
    n_fsdp_max_exact = 1.0 + B * W / C

    # 4. TP (N_TP devices):
    # Forward FLOPs per device: 6 * B * D * (D_FF / N_TP)
    # Backward FLOPs per device: 12 * B * D * (D_FF / N_TP)
    # Forward comm: 1 all-reduce of y of shape (B, D) -> S = 2 B D bytes
    # Ring all-reduce time: 2 * ((N_TP - 1) / N_TP) * 2 B D / W = 4 * ((N_TP - 1) / N_TP) * B D / W
    # Backward comm: 1 all-reduce of dx of shape (B, D) -> 4 * ((N_TP - 1) / N_TP) * B D / W
    # Backward bound: 4 * ((N_TP - 1) / N_TP) * B D / W <= 12 B D D_FF / (N_TP * C)
    # => N_TP - 1 <= 3 * D_FF * W / C  =>  N_TP <= 1 + 3 * D_FF * W / C
    # (Forward bound: 4 * ((N_TP - 1) / N_TP) * B D / W <= 6 B D D_FF / (N_TP * C) => N_TP <= 1 + 1.5 * D_FF * W / C)
    n_tp_max_bwd_exact = 1.0 + 3.0 * D_FF * W / C
    n_tp_max_fwd_exact = 1.0 + 1.5 * D_FF * W / C

    # 5. 2D Parallelism (N = N_FSDP * N_TP) — Forward pass:
    # Forward FLOPs per device: 6 * B * D * D_FF / (N_FSDP * N_TP)
    # T_comp = 6 * B * D * D_FF / (N * C)
    # FSDP-axis forward comm (all-gather of TP-sharded weights, size 6 D D_FF / N_TP):
    #   T_FSDP = ((N_FSDP - 1) / N_FSDP) * 6 D D_FF / (N_TP * W)  [approx: 6 D D_FF / (N_TP * W)]
    # TP-axis forward comm (all-reduce of FSDP-batch-sharded y, shape (B / N_FSDP, D), size 2 B D / N_FSDP):
    #   T_TP = 2 * ((N_TP - 1) / N_TP) * 2 B D / (N_FSDP * W) = 4 * ((N_TP - 1) / N_TP) * B D / (N_FSDP * W)
    #   [approx: 4 B D / (N_FSDP * W)]
    # (c) Overlapped axes: max(T_FSDP, T_TP) <= T_comp
    #   Using exact (N-1)/N factors:
    #     T_FSDP <= T_comp  =>  N_FSDP <= 1 + B * W / C
    #     T_TP   <= T_comp  =>  N_TP   <= 1 + (3/2) * D_FF * W / C
    #     Since both bounds are independent, max N = N_FSDP * N_TP <= (1 + B*W/C) * (1 + 1.5*D_FF*W/C)
    #     (Using large-N approx: N_FSDP <= B*W/C, N_TP <= 1.5*D_FF*W/C => N <= 1.5 * B * D_FF * (W/C)^2)
    # (d) Non-overlapped axes (shared network): T_FSDP + T_TP <= T_comp
    #   Using exact (N-1)/N:
    #     6 D D_FF (N_FSDP - 1)/(N W) + 4 B D (N_TP - 1)/(N W) <= 6 B D D_FF / (N C)
    #     Multiply by N*W / (2D): 3 D_FF (N_FSDP - 1) + 2 B (N_TP - 1) <= 3 B D_FF W / C
    #     Maximize N_FSDP * N_TP subject to 3 D_FF * N_FSDP + 2 B * N_TP <= 3 B D_FF W / C + 3 D_FF + 2 B =: K
    #     By AM-GM: (3 D_FF N_FSDP) * (2 B N_TP) <= (K / 2)^2
    #     => N = N_FSDP * N_TP <= K^2 / (24 B D_FF) = (1 / (24 B D_FF)) * (3 B D_FF W / C + 3 D_FF + 2 B)^2
    #     (Using large-N approx without -1 terms: 3 D_FF N_FSDP + 2 B N_TP <= 3 B D_FF W / C
    #      => by AM-GM: N <= (3/8) * B * D_FF * (W / C)^2 — exactly 1/4 of the overlapped large-N bound!)
    n_2d_overlap_approx = 1.5 * B * D_FF * (W / C) ** 2
    n_2d_shared_approx = 0.375 * B * D_FF * (W / C) ** 2
    n_2d_overlap_exact = n_fsdp_max_exact * n_tp_max_fwd_exact
    K = 3 * B * D_FF * W / C + 3 * D_FF + 2 * B
    n_2d_shared_exact = (K**2) / (24 * B * D_FF)

    return {
        "example_params": {"B": B, "D": D, "D_FF": D_FF, "C_flops_per_s": C, "W_bytes_per_s": W},
        "n_dp_max_exact": n_dp_max_exact,
        "n_dp_max_approx": n_dp_max_approx,
        "n_fsdp_max_exact": n_fsdp_max_exact,
        "n_tp_max_bwd_exact": n_tp_max_bwd_exact,
        "n_tp_max_fwd_exact": n_tp_max_fwd_exact,
        "n_2d_overlap_exact": n_2d_overlap_exact,
        "n_2d_overlap_approx": n_2d_overlap_approx,
        "n_2d_shared_exact": n_2d_shared_exact,
        "n_2d_shared_approx": n_2d_shared_approx,
        "ratio_overlap_to_shared_approx": n_2d_overlap_approx / n_2d_shared_approx,
    }



def verify_tensor_parallel_backward() -> dict:
    torch.manual_seed(0)
    B, D, F, n = 3, 4, 6, 2
    x = torch.randn(B, D, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(D, F, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(D, F, dtype=torch.float64, requires_grad=True)
    w3 = torch.randn(F, D, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(B, D, dtype=torch.float64)
    y = (torch.nn.functional.silu(x @ w1) * (x @ w2)) @ w3
    refs = torch.autograd.grad(y, (x, w1, w2, w3), dy)
    xd, a, b, c = (t.detach() for t in (x, w1, w2, w3))
    dx = torch.zeros_like(xd)
    grads = [[], [], []]
    for i in range(n):
        sl = slice(i * F // n, (i + 1) * F // n)
        w1i, w2i, w3i = a[:, sl], b[:, sl], c[sl, :]
        x1 = xd @ w1i
        x2 = xd @ w2i
        z = torch.nn.functional.silu(x1) * x2
        sig = torch.sigmoid(x1)
        dz = dy @ w3i.T
        dx2 = dz * torch.nn.functional.silu(x1)
        dx1 = dz * (sig * (1 + x1 * (1 - sig))) * x2
        dx += dx1 @ w1i.T + dx2 @ w2i.T
        grads[0].append(xd.T @ dx1)
        grads[1].append(xd.T @ dx2)
        grads[2].append(z.T @ dy)
    actual = (dx, torch.cat(grads[0], dim=1), torch.cat(grads[1], dim=1), torch.cat(grads[2], dim=0))
    errors = [float((u - v).abs().max()) for u, v in zip(refs, actual)]
    assert max(errors) < 1e-10, errors
    return {"max_abs_errors_dx_dw1_dw2_dw3": errors}


def main() -> None:
    results = {
        "mixed_precision_accumulation": run_mixed_precision_accumulation(),
        "model_accounting": compute_model_accounting(),
        "gradient_checkpointing": verify_gradient_checkpointing(),
        "parallelism_calcs": verify_parallelism_calcs(),
        "tensor_parallel_backward_verification": verify_tensor_parallel_backward(),
    }
    out_path = Path("results/analytical.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

