import json
import math
import torch

def main():
    out = {}

    # 1. unicode1 & unicode2 verification
    c0 = chr(0)
    out["unicode1"] = {
        "chr0_repr": repr(c0),
        "chr0_ord": ord(c0),
        "concat_repr": repr("this is a test" + c0 + "string"),
        "concat_len": len("this is a test" + c0 + "string"),
    }

    sample_ascii = "hello"
    sample_multi = "hello! こんにちは!"
    out["unicode2"] = {
        "ascii_lens": {
            "utf8": len(sample_ascii.encode("utf-8")),
            "utf16": len(sample_ascii.encode("utf-16")),
            "utf32": len(sample_ascii.encode("utf-32")),
        },
        "multi_lens": {
            "utf8": len(sample_multi.encode("utf-8")),
            "utf16": len(sample_multi.encode("utf-16")),
            "utf32": len(sample_multi.encode("utf-32")),
        },
        "failing_example_str": "牛",
        "failing_example_bytes_hex": "牛".encode("utf-8").hex(),
        "invalid_two_bytes_hex": b"\xc0\xaf".hex(),
    }
    try:
        b"\xc0\xaf".decode("utf-8")
    except UnicodeDecodeError as e:
        out["unicode2"]["invalid_two_bytes_err"] = str(e)

    # 2. transformer_accounting
    def analyze_model(name, V, S, L, D, H, d_ff):
        # Parameters (exact match to cs336_basics.layers.TransformerLM)
        p_emb = V * D
        p_ln_blocks = L * 2 * D
        p_attn = L * 4 * D * D
        p_ffn = L * 3 * D * d_ff
        p_ln_final = D
        p_lm_head = D * V
        p_total = p_emb + p_ln_blocks + p_attn + p_ffn + p_ln_final + p_lm_head
        p_non_emb = p_total - p_emb - p_lm_head
        mem_fp32_gb = (p_total * 4) / (1024 ** 3)
        mem_fp32_gib = mem_fp32_gb
        mem_fp32_decimal_gb = (p_total * 4) / 1e9

        # Forward pass matmul FLOPs (per 1 sequence of length S)
        flops_qkv = L * 3 * (2 * S * D * D)
        flops_qk = L * (2 * S * S * D)
        flops_av = L * (2 * S * S * D)
        flops_out = L * (2 * S * D * D)
        flops_attn_proj = flops_qkv + flops_out
        flops_attn_sdpa = flops_qk + flops_av
        flops_attn_total = flops_attn_proj + flops_attn_sdpa
        flops_ffn = L * 3 * (2 * S * D * d_ff)
        flops_lm_head = 2 * S * D * V
        flops_total = flops_attn_total + flops_ffn + flops_lm_head

        return {
            "name": name,
            "config": {"V": V, "S": S, "L": L, "D": D, "H": H, "d_ff": d_ff},
            "params_total": p_total,
            "params_non_emb": p_non_emb,
            "mem_fp32_bytes": p_total * 4,
            "mem_fp32_GiB": mem_fp32_gib,
            "mem_fp32_GB": mem_fp32_decimal_gb,
            "flops": {
                "qkv": flops_qkv,
                "qk_T": flops_qk,
                "attn_v": flops_av,
                "out_proj": flops_out,
                "attn_proj_total": flops_attn_proj,
                "attn_sdpa_total": flops_attn_sdpa,
                "attn_total": flops_attn_total,
                "ffn": flops_ffn,
                "lm_head": flops_lm_head,
                "total": flops_total,
            },
            "flops_pct": {
                "attn_proj": 100.0 * flops_attn_proj / flops_total,
                "attn_sdpa": 100.0 * flops_attn_sdpa / flops_total,
                "attn_total": 100.0 * flops_attn_total / flops_total,
                "ffn": 100.0 * flops_ffn / flops_total,
                "lm_head": 100.0 * flops_lm_head / flops_total,
            },
        }

    def nearest_mult64(x):
        return int(round(x / 64.0)) * 64

    models = [
        ("GPT-2 Small", 50257, 1024, 12, 768, 12, nearest_mult64(8/3 * 768)),
        ("GPT-2 Medium", 50257, 1024, 24, 1024, 16, nearest_mult64(8/3 * 1024)),
        ("GPT-2 Large", 50257, 1024, 36, 1280, 20, nearest_mult64(8/3 * 1280)),
        ("GPT-2 XL", 50257, 1024, 48, 1600, 25, 4288),
        ("GPT-2 XL (S=16384)", 50257, 16384, 48, 1600, 25, 4288),
        ("TinyStories 17M", 10000, 256, 4, 512, 16, 1344),
        ("OWT 17M", 32000, 256, 4, 512, 16, 1344),
    ]
    out["transformer_accounting"] = {m[0]: analyze_model(*m) for m in models}

    # 3. learning_rate_tuning (exact toy SGD from PDF)
    class ToySGD(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-3):
            super().__init__(params, {"lr": lr})
        def step(self, closure=None):
            loss = None if closure is None else closure()
            for group in self.param_groups:
                lr = group["lr"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    t = state.get("t", 0)
                    p.data -= lr / math.sqrt(t + 1) * p.grad.data
                    state["t"] = t + 1
            return loss

    sgd_results = {}
    for lr in [1.0, 1e1, 1e2, 1e3]:
        torch.manual_seed(42)
        weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
        opt = ToySGD([weights], lr=lr)
        losses = []
        for t in range(10):
            opt.zero_grad()
            loss = (weights ** 2).mean()
            losses.append(float(loss.item()))
            loss.backward()
            opt.step()
        sgd_results[str(lr)] = losses
    out["learning_rate_tuning"] = sgd_results

    # 4. adamw_accounting (GPT-2 XL, float32)
    V, S, L, D, H, d_ff = 50257, 1024, 48, 1600, 25, 4288
    P = out["transformer_accounting"]["GPT-2 XL"]["params_total"]
    # Static memory (params + grads + 2x optimizer state = 16 * P bytes)
    b_bytes = 16 * P
    b_GB = b_bytes / 1e9
    b_GiB = b_bytes / (1024 ** 3)

    # Activation elements per sequence (B=1):
    # Per block:
    #   2 RMSNorms: 2 * S * D
    #   MHSA: QKV (3*S*D) + QK^T (H*S^2) + softmax (H*S^2) + AV (S*D) + out_proj (S*D) = 5*S*D + 2*H*S^2
    #   SwiGLU: W1 (S*d_ff) + SiLU (S*d_ff) + W3 (S*d_ff) + mul (S*d_ff) + W2 (S*D) = 4*S*d_ff + S*D
    #   Block total: 8*S*D + 4*S*d_ff + 2*H*S^2
    # Final RMSNorm: S*D
    # Output logits: S*V
    # Cross-entropy: S
    act_elems_per_batch = L * (8 * S * D + 4 * S * d_ff + 2 * H * S * S) + S * D + S * V + S
    a_bytes = 4 * act_elems_per_batch
    a_GB = a_bytes / 1e9
    a_GiB = a_bytes / (1024 ** 3)

    max_bs_80GB_decimal = int((80e9 - b_bytes) // a_bytes)
    max_bs_80GiB = int((80 * (1024**3) - b_bytes) // a_bytes)

    # Training time for 400K steps, batch_size=1024 on 1x H100 (495 TF/s @ 50% MFU)
    fwd_flops_per_seq = out["transformer_accounting"]["GPT-2 XL"]["flops"]["total"]
    step_flops_per_seq = 3 * fwd_flops_per_seq  # forward + 2x backward
    total_steps = 400_000
    bs_train = 1024
    total_train_flops = total_steps * bs_train * step_flops_per_seq
    effective_flops_per_sec = 0.5 * 495e12
    train_seconds = total_train_flops / effective_flops_per_sec
    train_hours = train_seconds / 3600.0
    train_days = train_hours / 24.0

    out["adamw_accounting"] = {
        "P": P,
        "adamw_step_flops": 14 * P,
        "a_bytes": a_bytes,
        "b_bytes": b_bytes,
        "a_GB": a_GB,
        "b_GB": b_GB,
        "a_GiB": a_GiB,
        "b_GiB": b_GiB,
        "max_bs_80GB_decimal": max_bs_80GB_decimal,
        "max_bs_80GiB": max_bs_80GiB,
        "fwd_flops_per_seq": fwd_flops_per_seq,
        "total_train_flops": total_train_flops,
        "train_hours": train_hours,
        "train_days": train_days,
    }

    with open("results/analytical.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
