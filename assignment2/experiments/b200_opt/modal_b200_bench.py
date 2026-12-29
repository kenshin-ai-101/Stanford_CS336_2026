"""Modal runner for CS336 Spring 2026 Assignment 2 dual-B200 8B (B=2, S=32768) optimization.

Usage:
  1) Cheap T4 numerical parity + torch.compile verification (~$0.01):
     /tmp/modal-cli-venv/bin/modal run experiments/b200_opt/modal_b200_bench.py --mode parity

  2) Dual-B200 full 8B benchmark sweep (strict timeout=600s):
     /tmp/modal-cli-venv/bin/modal run experiments/b200_opt/modal_b200_bench.py --mode bench --stages all
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "cs336-a2-b200-opt"
app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "einops",
        "einx",
        "jaxtyping",
        "numpy",
    )
    .add_local_dir("cs336_systems", remote_path="/root/cs336_systems")
    .add_local_dir("cs336-basics/cs336_basics", remote_path="/root/cs336_basics")
    .add_local_dir("experiments/b200_opt", remote_path="/root/experiments/b200_opt")
)

# Exact Stanford CS336 Spring 2026 Assignment 2 Leaderboard Spec
CFG_8B = {
    "vocab_size": 151936,
    "context_length": 32768,
    "d_model": 4096,
    "d_ff": 11008,
    "num_layers": 34,
    "num_heads": 32,
    "rope_theta": 10_000.0,
}


@app.function(image=image, gpu="A10G", timeout=300)
def run_cuda_parity() -> dict:
    import sys

    sys.path.insert(0, "/root")
    import torch

    from experiments.b200_opt.verify_parity import verify_model_parity, verify_triton_fa2_parity

    dev_name = torch.cuda.get_device_name(0)
    print(f"Running CUDA parity on {dev_name}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}")

    fa2_res = verify_triton_fa2_parity("cuda")
    model_triton_res = verify_model_parity(device="cuda", attn_backend="triton_fa2", dtype=torch.bfloat16)
    model_sdpa_res = verify_model_parity(device="cuda", attn_backend="sdpa", dtype=torch.bfloat16)

    # Also test torch.compile on FastTransformerBlock with triton_fa2
    from experiments.b200_opt.model_opt import OptimizedTransformerLM

    m = OptimizedTransformerLM(
        vocab_size=257,
        context_length=256,
        d_model=256,
        num_layers=2,
        num_heads=4,
        d_ff=512,
        attn_backend="triton_fa2",
        fused_ce=True,
        ce_chunk_size=64,
        ckpt_layers=0,
    ).to(device="cuda", dtype=torch.bfloat16)
    for i in range(len(m.layers)):
        m.layers[i] = torch.compile(m.layers[i], mode="default")
    x = torch.randint(0, 257, (2, 256), device="cuda")
    y = torch.randint(0, 257, (2, 256), device="cuda")
    loss = m(x, targets=y)
    loss.backward()
    torch.cuda.synchronize()
    print(f"torch.compile + Triton FA-2 forward/backward PASSED! loss={loss.item():.4f}")

    return {
        "device": dev_name,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "fa2_parity": fa2_res,
        "model_triton_parity": model_triton_res,
        "model_sdpa_parity": model_sdpa_res,
        "compile_ok": True,
    }


def _bench_worker(rank: int, world_size: int, stage_spec: dict, port: int, ret_dict):
    import sys

    sys.path.insert(0, "/root")

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.checkpoint import checkpoint

    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.optimizer import AdamW as Cs336AdamW
    from cs336_systems.flash_attention import FlashAttentionTriton
    from experiments.b200_opt.model_opt import OptimizedTransformerLM

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42 + rank)

    name = stage_spec["name"]
    mode = stage_spec["mode"]  # "baseline_orig" or "opt"
    dist_mode = stage_spec["dist"]  # "ddp" or "fsdp2"
    attn_backend = stage_spec["attn"]  # "orig_triton" | "triton_fa2" | "sdpa"
    fused_ce = stage_spec["fused_ce"]
    ce_chunk = stage_spec.get("ce_chunk", 2048)
    ckpt_layers = stage_spec["ckpt_layers"]
    use_fused_adamw = stage_spec["fused_adamw"]
    use_compile = stage_spec["compile"]
    warmup = stage_spec.get("warmup", 2)
    iters = stage_spec.get("iters", 5)

    S = CFG_8B["context_length"]
    V = CFG_8B["vocab_size"]
    x = torch.randint(0, V, (1, S), device=device)
    y = torch.randint(0, V, (1, S), device=device)

    t_setup0 = time.perf_counter()

    if mode == "baseline_orig":
        # Unmodified BasicsTransformerLM structure with original A2 Triton FA-2 or SDPA + full ckpt
        model = BasicsTransformerLM(**CFG_8B).to(device=device, dtype=torch.bfloat16)

        # Monkey-patch attention to avoid 64GiB/layer naive O(S^2) matrix OOM at S=32768
        import cs336_basics.model as bmod

        if attn_backend == "orig_triton":
            def _orig_triton_sdpa(Q, K, V, mask=None):
                B, H, Sq, D = Q.shape
                q3 = Q.reshape(B * H, Sq, D)
                k3 = K.reshape(B * H, Sq, D)
                v3 = V.reshape(B * H, Sq, D)
                o3 = FlashAttentionTriton.apply(q3, k3, v3, True)
                return o3.reshape(B, H, Sq, D)
            bmod.scaled_dot_product_attention = _orig_triton_sdpa
        else:
            def _fast_sdpa(Q, K, V, mask=None):
                return F.scaled_dot_product_attention(Q, K, V, is_causal=True)
            bmod.scaled_dot_product_attention = _fast_sdpa

        # Wrap forward with full activation checkpointing
        orig_layers = model.layers

        def _ckpt_forward(inp):
            h = model.token_embeddings(inp)
            for layer in orig_layers:
                h = checkpoint(layer, h, use_reentrant=False)
            h = model.ln_final(h)
            return model.lm_head(h)

        model.forward = _ckpt_forward
    else:
        model = OptimizedTransformerLM(
            **CFG_8B,
            attn_backend=attn_backend,
            fused_ce=fused_ce,
            ce_chunk_size=ce_chunk,
            ckpt_layers=ckpt_layers,
        ).to(device=device, dtype=torch.bfloat16)

    if dist_mode == "fsdp2":
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
        for layer in model.layers:
            fully_shard(layer, mp_policy=mp)
        fully_shard(model, mp_policy=mp)
        if use_compile:
            for i in range(len(model.layers)):
                model.layers[i] = torch.compile(model.layers[i], mode="default")
        train_model = model
    else:
        if use_compile:
            for i in range(len(model.layers)):
                model.layers[i] = torch.compile(model.layers[i], mode="default")
        train_model = DDP(model, device_ids=[rank], bucket_cap_mb=64)

    if use_fused_adamw:
        optimizer = torch.optim.AdamW(
            train_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True
        )
    else:
        optimizer = Cs336AdamW(
            train_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        if mode == "baseline_orig":
            logits = train_model(x)
            loss = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1), reduction="mean")
        else:
            loss = train_model(x, targets=y)
        loss.backward()
        optimizer.step()
        return loss

    try:
        # Warmup
        for w in range(warmup):
            loss = one_step()
            torch.cuda.synchronize()
            dist.barrier()
            if rank == 0:
                print(f"  [{name}] warmup {w+1}/{warmup} done, loss={loss.float().item():.4f}", flush=True)

        torch.cuda.reset_peak_memory_stats(device)
        times_ms = []
        for it in range(iters):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            loss = one_step()
            torch.cuda.synchronize()
            dist.barrier()
            dt = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt)
            if rank == 0:
                print(f"  [{name}] iter {it+1}/{iters}: {dt:.1f} ms", flush=True)

        peak_mem_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        setup_s = time.perf_counter() - t_setup0

        # Compute achieved TFLOP/s per GPU:
        # Linear fwd+bwd = 6 * N_params * S_local; Causal attn fwd+bwd = 34 * (2 + 5) * H * S^2 * D
        n_params = 8.1257e9
        linear_flops = 6.0 * n_params * S
        attn_flops = 34.0 * 7.0 * 32.0 * (S**2) * 128.0
        total_flops_per_gpu = linear_flops + attn_flops  # ~2,645 TFLOPs

        mean_ms = sum(times_ms) / len(times_ms)
        min_ms = min(times_ms)
        tflops_per_gpu = (total_flops_per_gpu / 1e12) / (mean_ms / 1000.0)

        if rank == 0:
            ret_dict["result"] = {
                "name": name,
                "status": "ok",
                "mean_ms": round(mean_ms, 2),
                "min_ms": round(min_ms, 2),
                "times_ms": [round(t, 2) for t in times_ms],
                "peak_mem_gib": round(peak_mem_gib, 2),
                "tflops_per_gpu": round(tflops_per_gpu, 1),
                "speedup_vs_10s": round(10000.0 / mean_ms, 2),
                "setup_and_bench_s": round(setup_s, 1),
                "loss": round(loss.float().item(), 4),
                "spec": stage_spec,
            }
    except Exception as e:
        import traceback
        if rank == 0:
            ret_dict["result"] = {
                "name": name,
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-1000:],
                "spec": stage_spec,
            }
    finally:
        dist.destroy_process_group()


@app.function(image=image, gpu="B200:2", timeout=600)
def run_b200_stages(stage_specs: list[dict]) -> dict:
    import torch
    import torch.multiprocessing as mp

    dev_name = torch.cuda.get_device_name(0)
    n_gpu = torch.cuda.device_count()
    print(f"=== Dual-B200 Benchmark: {n_gpu}x {dev_name}, PyTorch {torch.__version__}, CUDA {torch.version.cuda} ===", flush=True)

    results = []
    base_port = 29510
    for idx, spec in enumerate(stage_specs):
        print(f"\n>>> Running {spec['name']} ...", flush=True)
        ctx = mp.get_context("spawn")
        mgr = ctx.Manager()
        ret_dict = mgr.dict()
        mp.spawn(_bench_worker, args=(2, spec, base_port + idx, ret_dict), nprocs=2, join=True)
        res = dict(ret_dict.get("result", {"name": spec["name"], "status": "no_result"}))
        print(f"<<< Finished {spec['name']}: {res.get('status')} mean={res.get('mean_ms')} ms peak={res.get('peak_mem_gib')} GiB", flush=True)
        results.append(res)

    return {
        "hardware": f"{n_gpu}x {dev_name}",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "config": CFG_8B,
        "stages": results,
    }


DEFAULT_STAGES = [
    {
        "name": "Stage 0: Baseline (DDP + Full Ckpt + Unfused CE + Py AdamW + Orig FA-2)",
        "mode": "baseline_orig",
        "dist": "ddp",
        "attn": "orig_triton",
        "fused_ce": False,
        "ckpt_layers": 34,
        "fused_adamw": False,
        "compile": False,
        "warmup": 1,
        "iters": 2,
    },
    {
        "name": "Stage 1: + Two-Pass Blackwell Triton FA-2 (128x64, exp2, causal skip)",
        "mode": "opt",
        "dist": "ddp",
        "attn": "triton_fa2",
        "fused_ce": False,
        "ckpt_layers": 34,
        "fused_adamw": False,
        "compile": False,
        "warmup": 2,
        "iters": 4,
    },
    {
        "name": "Stage 2: + Chunked/Fused LM-Head Cross-Entropy & Fast Ops",
        "mode": "opt",
        "dist": "ddp",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 2048,
        "ckpt_layers": 34,
        "fused_adamw": False,
        "compile": False,
        "warmup": 2,
        "iters": 4,
    },
    {
        "name": "Stage 3: + FSDP2 (Zero Checkpointing) + Fused AdamW",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 2048,
        "ckpt_layers": 0,
        "fused_adamw": True,
        "compile": False,
        "warmup": 2,
        "iters": 5,
    },
    {
        "name": "Stage 4a: + torch.compile (Custom Two-Pass Triton FA-2)",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 2048,
        "ckpt_layers": 0,
        "fused_adamw": True,
        "compile": True,
        "warmup": 2,
        "iters": 5,
    },
    {
        "name": "Stage 4b (Ref): + torch.compile (PyTorch cuDNN Blackwell SDPA)",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "sdpa",
        "fused_ce": True,
        "ce_chunk": 2048,
        "ckpt_layers": 0,
        "fused_adamw": True,
        "compile": True,
        "warmup": 2,
        "iters": 5,
    },
]



RUN2_STAGES = [
    {
        "name": "Stage 3: + FSDP2 (Selective Ckpt 6/34) + Fused AdamW",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 4096,
        "ckpt_layers": 6,
        "fused_adamw": True,
        "compile": False,
        "warmup": 2,
        "iters": 5,
    },
    {
        "name": "Stage 4a: + torch.compile + FSDP2 (Ckpt 5/34) [Custom Triton FA-2]",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 4096,
        "ckpt_layers": 5,
        "fused_adamw": True,
        "compile": True,
        "warmup": 2,
        "iters": 5,
    },
    {
        "name": "Stage 4b: + torch.compile + DDP (Ckpt 14/34) [Custom Triton FA-2]",
        "mode": "opt",
        "dist": "ddp",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 4096,
        "ckpt_layers": 14,
        "fused_adamw": True,
        "compile": True,
        "warmup": 2,
        "iters": 5,
    },
    {
        "name": "Stage 4c (Ref): + torch.compile + FSDP2 (Ckpt 5/34) [cuDNN SDPA]",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "sdpa",
        "fused_ce": True,
        "ce_chunk": 4096,
        "ckpt_layers": 5,
        "fused_adamw": True,
        "compile": True,
        "warmup": 2,
        "iters": 5,
    },
]


RUN3_STAGES = [
    {
        "name": "Stage 3: + FSDP2 (Selective Ckpt 10/34) + Fused AdamW (Eager)",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 2048,
        "ckpt_layers": 10,
        "fused_adamw": True,
        "compile": False,
        "warmup": 2,
        "iters": 5,
    },
    {
        "name": "Stage 4a-opt: + torch.compile + FSDP2 (Ckpt 2/34) [Custom Triton FA-2]",
        "mode": "opt",
        "dist": "fsdp2",
        "attn": "triton_fa2",
        "fused_ce": True,
        "ce_chunk": 2048,
        "ckpt_layers": 2,
        "fused_adamw": True,
        "compile": True,
        "warmup": 2,
        "iters": 5,
    },
]

@app.local_entrypoint()
def main(mode: str = "parity", out: str = "results/b200_8b_benchmark.json"):
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "parity":
        res = run_cuda_parity.remote()
        print(json.dumps(res, indent=2))
        parity_path = out_path.parent / "b200_parity.json"
        parity_path.write_text(json.dumps(res, indent=2))
        print(f"Saved parity results to {parity_path}")
    elif mode == "bench":
        res = run_b200_stages.remote(DEFAULT_STAGES)
        print(json.dumps(res, indent=2))
        out_path.write_text(json.dumps(res, indent=2))
        print(f"Saved B200 benchmark results to {out_path}")
    elif mode == "bench_run2":
        res = run_b200_stages.remote(RUN2_STAGES)
        print(json.dumps(res, indent=2))
        r2_path = out_path.parent / "b200_8b_run2.json"
        r2_path.write_text(json.dumps(res, indent=2))
        print(f"Saved Run 2 results to {r2_path}")
    elif mode == "bench_run3":
        res = run_b200_stages.remote(RUN3_STAGES)
        print(json.dumps(res, indent=2))
        r3_path = out_path.parent / "b200_8b_run3.json"
        r3_path.write_text(json.dumps(res, indent=2))
        print(f"Saved Run 3 results to {r3_path}")
    else:
        raise ValueError(f"Unknown mode: {mode}")

