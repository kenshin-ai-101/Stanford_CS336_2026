from __future__ import annotations

import gc
import json
import math
import time
import timeit
from pathlib import Path

import modal

APP_NAME = "cs336-a2-single-gpu"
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
)

MODEL_CONFIGS = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
}


@app.function(image=image, gpu="A100-80GB", timeout=900)
def bench_models_and_memory() -> dict:
    import sys
    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.utils.checkpoint as ckpt
    import triton
    from torch.profiler import ProfilerActivity, profile

    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    t_start = time.time()
    device = torch.device("cuda")
    torch.manual_seed(42)

    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_total_gib": torch.cuda.get_device_properties(0).total_memory / (1024**3),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
    }
    print(f"[Models] {meta['gpu_name']} ({meta['gpu_memory_total_gib']:.1f} GiB)", flush=True)

    def cleanup():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    results: dict = {"meta": meta}

    # 1. ToyModel autocast
    class ToyModel(nn.Module):
        def __init__(self, in_features: int, out_features: int):
            super().__init__()
            self.fc1 = nn.Linear(in_features, 10, bias=False)
            self.ln = nn.LayerNorm(10)
            self.fc2 = nn.Linear(10, out_features, bias=False)
            self.relu = nn.ReLU()

        def forward(self, x):
            x1 = self.relu(self.fc1(x))
            x2 = self.ln(x1)
            out = self.fc2(x2)
            return x1, x2, out

    toy_out = {}
    for dtype_name, amp_dtype in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
        tm = ToyModel(16, 8).to(device)
        x = torch.randn(4, 16, device=device, dtype=torch.float32)
        target = torch.randint(0, 8, (4,), device=device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            param_dtype = str(tm.fc1.weight.dtype)
            fc1_out, ln_out, logits = tm(x)
            loss = nn.functional.cross_entropy(logits, target)
        loss.backward()
        toy_out[dtype_name] = {
            "param_dtype_in_autocast": param_dtype,
            "fc1_out_dtype": str(fc1_out.dtype),
            "ln_out_dtype": str(ln_out.dtype),
            "logits_dtype": str(logits.dtype),
            "loss_dtype": str(loss.dtype),
            "grad_dtype": str(tm.fc1.weight.grad.dtype),
        }
        tm = x = target = fc1_out = ln_out = logits = loss = None
    cleanup()
    results["toy_model_autocast"] = toy_out

    # 2. End-to-End Model Benchmark + Warmup sensitivity
    vocab_size = 10000

    def bench_model(cfg: dict, precision: str, mode: str, warmup: int = 5, steps: int = 10, ctx_len: int = 512, bs: int = 4) -> dict:
        cleanup()
        model = opt = x = y = None
        try:
            model = BasicsTransformerLM(
                vocab_size=vocab_size, context_length=ctx_len,
                d_model=cfg["d_model"], num_layers=cfg["num_layers"],
                num_heads=cfg["num_heads"], d_ff=cfg["d_ff"], rope_theta=10000.0,
            ).to(device)
            opt = AdamW(model.parameters(), lr=1e-4) if mode == "full" else None
            x = torch.randint(0, vocab_size, (bs, ctx_len), device=device)
            y = torch.randint(0, vocab_size, (bs, ctx_len), device=device)
            use_amp = precision == "bf16"

            def run_one():
                if mode == "fwd":
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        _ = model(x)
                elif mode == "fwd_bwd":
                    model.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits = model(x)
                        loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                    loss.backward()
                else:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits = model(x)
                        loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()

            for _ in range(warmup):
                run_one()

            torch.cuda.reset_peak_memory_stats()
            times_ms = []
            for _ in range(steps):
                t0 = timeit.default_timer()
                run_one()
                times_ms.append((timeit.default_timer() - t0) * 1000.0)

            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            return {
                "mean_ms": round(float(np.mean(times_ms)), 3),
                "std_ms": round(float(np.std(times_ms)), 3),
                "peak_mem_gib": round(float(peak_gib), 3),
                "oom": False,
            }
        except torch.cuda.OutOfMemoryError:
            return {"oom": True}
        finally:
            model = opt = x = y = None
            cleanup()

    e2e = {}
    for mname, cfg in MODEL_CONFIGS.items():
        e2e[mname] = {}
        n_steps = 5 if mname == "xl" else 10
        w_steps = 3 if mname == "xl" else 5
        for prec in ["fp32", "bf16"]:
            e2e[mname][prec] = {}
            for mode in ["fwd", "fwd_bwd", "full"]:
                r = bench_model(cfg, prec, mode, warmup=w_steps, steps=n_steps, ctx_len=512, bs=4)
                e2e[mname][prec][mode] = r
        print(f"[Models] e2e {mname} done", flush=True)
    results["e2e_benchmark"] = e2e

    warmup_sens = {}
    for mname in ["small", "medium"]:
        warmup_sens[mname] = {}
        for w in [0, 1, 2, 5]:
            warmup_sens[mname][str(w)] = bench_model(MODEL_CONFIGS[mname], "fp32", "fwd_bwd", warmup=w, steps=10, ctx_len=512, bs=4)
    results["warmup_sensitivity"] = warmup_sens

    # 3. torch.profiler CUDA kernel breakdown
    def categorize_kernel(kname: str) -> str:
        kl = kname.lower()
        if any(t in kl for t in ["gemm", "matmul", "cutlass", "cublas", "sgemm", "hgemm", "ampere_bf16", "ampere_fp16", "ampere_sgemm", "wgrad", "dgrad", "fmma"]):
            return "matmul_gemm"
        if any(t in kl for t in ["softmax", "logsoftmax", "norm", "reduce", "sum", "mean", "var"]):
            return "softmax_norm_reduce"
        if any(t in kl for t in ["adam", "foreach", "multi_tensor"]):
            return "optimizer"
        if any(t in kl for t in ["memcpy", "memset", "cat", "copy", "transpose", "permute", "index"]):
            return "memory_data_movement"
        return "elementwise_other"

    def profile_model(mname: str, ctx_len: int, mode: str) -> dict:
        cleanup()
        cfg = MODEL_CONFIGS[mname]
        model = opt = x = y = None
        try:
            model = BasicsTransformerLM(
                vocab_size=vocab_size, context_length=ctx_len,
                d_model=cfg["d_model"], num_layers=cfg["num_layers"],
                num_heads=cfg["num_heads"], d_ff=cfg["d_ff"], rope_theta=10000.0,
            ).to(device)
            opt = AdamW(model.parameters(), lr=1e-4) if mode == "full" else None
            x = torch.randint(0, vocab_size, (4, ctx_len), device=device)
            y = torch.randint(0, vocab_size, (4, ctx_len), device=device)

            def step_fn():
                if mode == "fwd":
                    with torch.no_grad():
                        _ = model(x)
                else:
                    opt.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()

            for _ in range(2):
                step_fn()

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
                step_fn()

            cuda_events = []
            for e in prof.key_averages():
                dt = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
                if dt > 0 and e.device_type == torch.autograd.DeviceType.CUDA:
                    cuda_events.append((e.key, dt / 1000.0, e.count))
            cuda_events.sort(key=lambda t: t[1], reverse=True)
            total_cuda_ms = sum(t[1] for t in cuda_events)
            cat_ms: dict[str, float] = {}
            for kname, ms, _cnt in cuda_events:
                c = categorize_kernel(kname)
                cat_ms[c] = cat_ms.get(c, 0.0) + ms
            cat_pct = {k: round(v / total_cuda_ms * 100.0, 2) if total_cuda_ms > 0 else 0.0 for k, v in cat_ms.items()}
            top8 = [
                {"kernel": k[:90], "cuda_ms": round(ms, 3), "pct": round(ms / total_cuda_ms * 100.0, 2) if total_cuda_ms > 0 else 0.0, "calls": cnt, "category": categorize_kernel(k)}
                for k, ms, cnt in cuda_events[:8]
            ]
            return {"oom": False, "total_cuda_ms": round(total_cuda_ms, 3), "category_ms": {k: round(v, 3) for k, v in cat_ms.items()}, "category_pct": cat_pct, "top8_kernels": top8}
        except torch.cuda.OutOfMemoryError:
            return {"oom": True}
        finally:
            model = opt = x = y = None
            cleanup()

    prof_results = {}
    for mname in ["small", "xl"]:
        prof_results[mname] = {}
        for ctx in [128, 256, 512]:
            prof_results[mname][str(ctx)] = {
                "fwd_fp32": profile_model(mname, ctx, "fwd"),
                "full_fp32": profile_model(mname, ctx, "full"),
            }
    print("[Models] torch.profiler done", flush=True)
    results["cuda_profiler"] = prof_results

    # 4. Memory profiling on XL across context lengths + Active Memory Timeline
    mem_prof = {}
    for ctx in [128, 256, 512, 1024, 2048]:
        mem_prof[str(ctx)] = {}
        for prec in ["fp32", "bf16"]:
            mem_prof[str(ctx)][prec] = {}
            for mode in ["fwd", "full"]:
                mem_prof[str(ctx)][prec][mode] = bench_model(MODEL_CONFIGS["xl"], prec, mode, warmup=1, steps=2, ctx_len=ctx, bs=4)

    timeline = {}
    for mode in ["fwd", "full"]:
        cleanup()
        cfg = MODEL_CONFIGS["xl"]
        model = BasicsTransformerLM(
            vocab_size=vocab_size, context_length=512,
            d_model=cfg["d_model"], num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"], d_ff=cfg["d_ff"], rope_theta=10000.0,
        ).to(device)
        opt = AdamW(model.parameters(), lr=1e-4) if mode == "full" else None
        x = torch.randint(0, vocab_size, (4, 512), device=device)
        y = torch.randint(0, vocab_size, (4, 512), device=device)
        pts = []
        def rec(label: str):
            torch.cuda.synchronize()
            pts.append({"stage": label, "alloc_gib": round(torch.cuda.memory_allocated() / (1024**3), 4)})
        rec("init")
        hooks = []
        for idx, blk in enumerate(model.layers):
            def make_fh(i):
                def _h(_m, _inp, _out):
                    if i in (0, 7, 15, 23, 31):
                        rec(f"fwd_L{i+1}")
                return _h
            hooks.append(blk.register_forward_hook(make_fh(idx)))
            if mode == "full":
                def make_bh(i):
                    def _h(_m, _gi, _go):
                        if i in (31, 23, 15, 7, 0):
                            rec(f"bwd_L{i+1}")
                    return _h
                hooks.append(blk.register_full_backward_hook(make_bh(idx)))
        if mode == "fwd":
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model(x)
            rec("fwd_done")
        else:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                rec("fwd_done")
                loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                rec("loss_done")
            loss.backward()
            rec("bwd_done")
            opt.step()
            rec("opt_step_done")
            opt.zero_grad(set_to_none=True)
            rec("zero_grad_done")
        for h in hooks:
            h.remove()
        timeline[mode] = pts
        model = opt = x = y = None
        cleanup()
    print("[Models] memory profiling done", flush=True)
    results["memory_profiling"] = {"by_context_length": mem_prof, "active_timeline_xl_bf16_512": timeline}

    # 5. Gradient Checkpointing sweep (XL BF16 ctx=1024 & Medium FP32 ctx=1024)
    gc_results = {}
    for label, mname, prec, ctx_len in [("xl_bf16_1024", "xl", "bf16", 1024), ("medium_fp32_1024", "medium", "fp32", 1024)]:
        gc_results[label] = {}
        cfg = MODEL_CONFIGS[mname]
        for k_label, k_val in [("none", 0), ("1", 1), ("2", 2), ("4", 4), ("6", 6), ("8", 8), ("16", 16)]:
            cleanup()
            model = opt = x = y = None
            try:
                model = BasicsTransformerLM(
                    vocab_size=vocab_size, context_length=ctx_len,
                    d_model=cfg["d_model"], num_layers=cfg["num_layers"],
                    num_heads=cfg["num_heads"], d_ff=cfg["d_ff"], rope_theta=10000.0,
                ).to(device)
                opt = AdamW(model.parameters(), lr=1e-4)
                x = torch.randint(0, vocab_size, (4, ctx_len), device=device)
                y = torch.randint(0, vocab_size, (4, ctx_len), device=device)
                use_amp = prec == "bf16"

                def fwd_ckpt(inp):
                    h = model.token_embeddings(inp)
                    layers = list(model.layers)
                    if k_val == 0:
                        for ly in layers:
                            h = ly(h)
                    else:
                        for start in range(0, len(layers), k_val):
                            chunk = layers[start : start + k_val]
                            def run_chunk(t, _chunk=chunk):
                                for ly in _chunk:
                                    t = ly(t)
                                return t
                            h = ckpt.checkpoint(run_chunk, h, use_reentrant=False)
                    return model.lm_head(model.ln_final(h))

                def step():
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits = fwd_ckpt(x)
                        loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                    loss.backward()
                    opt.step()
                    torch.cuda.synchronize()

                step()
                torch.cuda.reset_peak_memory_stats()
                ts = []
                for _ in range(3):
                    t0 = timeit.default_timer()
                    step()
                    ts.append((timeit.default_timer() - t0) * 1000.0)
                gc_results[label][k_label] = {"oom": False, "mean_ms": round(float(np.mean(ts)), 2), "peak_mem_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3)}
            except torch.cuda.OutOfMemoryError:
                gc_results[label][k_label] = {"oom": True}
            finally:
                model = opt = x = y = None
                cleanup()
    print("[Models] gradient checkpointing done", flush=True)
    results["gradient_checkpointing"] = gc_results

    # 6. Full Transformer torch.compile vs eager (small & medium, BF16)
    compiled_model_bench = {}
    for mname in ["small", "medium"]:
        compiled_model_bench[mname] = {}
        cfg = MODEL_CONFIGS[mname]
        for variant in ["eager", "compiled"]:
            compiled_model_bench[mname][variant] = {}
            for mode in ["fwd", "full"]:
                cleanup()
                torch.compiler.reset()
                model = BasicsTransformerLM(
                    vocab_size=vocab_size, context_length=512,
                    d_model=cfg["d_model"], num_layers=cfg["num_layers"],
                    num_heads=cfg["num_heads"], d_ff=cfg["d_ff"], rope_theta=10000.0,
                ).to(device)
                if variant == "compiled":
                    model = torch.compile(model)
                opt = AdamW(model.parameters(), lr=1e-4) if mode == "full" else None
                x = torch.randint(0, vocab_size, (4, 512), device=device)
                y = torch.randint(0, vocab_size, (4, 512), device=device)

                def step():
                    if mode == "fwd":
                        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            _ = model(x)
                    else:
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            logits = model(x)
                            loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                        loss.backward()
                        opt.step()
                    torch.cuda.synchronize()

                for _ in range(3):
                    step()
                ts = []
                for _ in range(10):
                    t0 = timeit.default_timer()
                    step()
                    ts.append((timeit.default_timer() - t0) * 1000.0)
                compiled_model_bench[mname][variant][mode] = {"mean_ms": round(float(np.mean(ts)), 3), "std_ms": round(float(np.std(ts)), 3)}
                model = opt = x = y = None
                cleanup()
    results["compiled_full_model_bf16"] = compiled_model_bench
    results["meta"]["gpu_seconds"] = round(time.time() - t_start, 2)
    print(f"[Models] DONE in {results['meta']['gpu_seconds']}s", flush=True)
    return results


@app.function(image=image, gpu="A100-80GB", timeout=900)
def bench_attention_and_flash() -> dict:
    import sys
    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    import triton

    from cs336_systems.flash_attention import FlashAttentionPyTorch, FlashAttentionTriton

    t_start = time.time()
    device = torch.device("cuda")
    torch.manual_seed(42)

    def cleanup():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # A. PyTorch Attention & torch.compile (batch_size=8, FP32)
    def naive_attn(q, k, v):
        d = q.shape[-1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v)

    compiled_attn = torch.compile(naive_attn)

    attn_grid = []
    for d_model in [16, 32, 64, 128]:
        for s_len in [256, 1024, 4096, 8192, 16384]:
            row = {"d_model": d_model, "seq_len": s_len}
            for variant, fn in [("eager", naive_attn), ("compiled", compiled_attn)]:
                cleanup()
                q = k = v = do = out = None
                try:
                    q = torch.randn(8, s_len, d_model, device=device, dtype=torch.float32, requires_grad=True)
                    k = torch.randn(8, s_len, d_model, device=device, dtype=torch.float32, requires_grad=True)
                    v = torch.randn(8, s_len, d_model, device=device, dtype=torch.float32, requires_grad=True)
                    do = torch.randn(8, s_len, d_model, device=device, dtype=torch.float32)

                    for _ in range(3):
                        out = fn(q, k, v)
                        out.backward(do)
                        q.grad = k.grad = v.grad = None
                        out = None
                    torch.cuda.synchronize()

                    reps = 15 if s_len >= 8192 else 30
                    fwd_times, bwd_times = [], []
                    mem_before_bwd_gib = 0.0
                    for i in range(reps):
                        t0 = timeit.default_timer()
                        out = fn(q, k, v)
                        torch.cuda.synchronize()
                        fwd_times.append((timeit.default_timer() - t0) * 1000.0)
                        if i == 0:
                            mem_before_bwd_gib = torch.cuda.memory_allocated() / (1024**3)
                        t1 = timeit.default_timer()
                        out.backward(do)
                        torch.cuda.synchronize()
                        bwd_times.append((timeit.default_timer() - t1) * 1000.0)
                        q.grad = k.grad = v.grad = None
                        out = None

                    row[variant] = {
                        "oom": False,
                        "fwd_ms": round(float(np.mean(fwd_times)), 4),
                        "bwd_ms": round(float(np.mean(bwd_times)), 4),
                        "mem_before_bwd_gib": round(float(mem_before_bwd_gib), 4),
                    }
                except torch.cuda.OutOfMemoryError:
                    row[variant] = {"oom": True}
                finally:
                    q = k = v = do = out = None
                    cleanup()
            attn_grid.append(row)
        print(f"[Attn] finished d_model={d_model}", flush=True)

    # B. FlashAttention-2 Benchmarking via triton.testing.do_bench (B=1, causal=True)
    def naive_causal_attn(q, k, v):
        d = q.shape[-1]
        s = q.shape[1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
        mask = torch.triu(torch.ones((s, s), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v)

    flash_rows = []
    for prec_name, dtype in [("bfloat16", torch.bfloat16), ("float32", torch.float32)]:
        for d_model in [16, 32, 64, 128]:
            for s_len in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
                row = {"precision": prec_name, "d_model": d_model, "seq_len": s_len}
                for impl_name in ["pytorch_naive", "flash_pytorch", "flash_triton"]:
                    if impl_name == "flash_pytorch" and s_len > 1024:
                        row[impl_name] = {"skipped": True}
                        continue
                    cleanup()
                    q = k = v = do = out = None
                    try:
                        q = torch.randn(1, s_len, d_model, device=device, dtype=dtype, requires_grad=True)
                        k = torch.randn(1, s_len, d_model, device=device, dtype=dtype, requires_grad=True)
                        v = torch.randn(1, s_len, d_model, device=device, dtype=dtype, requires_grad=True)
                        do = torch.randn(1, s_len, d_model, device=device, dtype=dtype)

                        def run_fwd():
                            if impl_name == "pytorch_naive":
                                return naive_causal_attn(q, k, v)
                            elif impl_name == "flash_pytorch":
                                return FlashAttentionPyTorch.apply(q, k, v, True)
                            else:
                                return FlashAttentionTriton.apply(q, k, v, True)

                        fwd_ms = triton.testing.do_bench(run_fwd, warmup=5, rep=15)

                        out = run_fwd()
                        def run_bwd():
                            q.grad = k.grad = v.grad = None
                            out.backward(do, retain_graph=True)

                        bwd_ms = triton.testing.do_bench(run_bwd, warmup=5, rep=15)
                        out = None

                        def run_e2e():
                            q.grad = k.grad = v.grad = None
                            o = run_fwd()
                            o.backward(do)

                        e2e_ms = triton.testing.do_bench(run_e2e, warmup=5, rep=15)

                        row[impl_name] = {
                            "oom": False,
                            "fwd_ms": round(float(fwd_ms), 4),
                            "bwd_ms": round(float(bwd_ms), 4),
                            "e2e_ms": round(float(e2e_ms), 4),
                        }
                    except torch.cuda.OutOfMemoryError:
                        row[impl_name] = {"oom": True}
                    except Exception as ex:
                        row[impl_name] = {"error": str(ex)[:150]}
                    finally:
                        q = k = v = do = out = None
                        cleanup()
                flash_rows.append(row)
        print(f"[Flash] finished {prec_name}", flush=True)

    elapsed = round(time.time() - t_start, 2)
    print(f"[Attn+Flash] DONE in {elapsed}s", flush=True)
    return {
        "gpu_seconds": elapsed,
        "attention_grid": attn_grid,
        "flash_benchmarking": flash_rows,
    }


@app.local_entrypoint()
def main():
    h1 = bench_models_and_memory.spawn()
    h2 = bench_attention_and_flash.spawn()
    r1 = h1.get()
    r2 = h2.get()

    merged = {
        **r1,
        "pytorch_attention_and_compile": {
            "attention_grid": r2["attention_grid"],
            "full_model_bf16": r1.pop("compiled_full_model_bf16"),
        },
        "flash_benchmarking": r2["flash_benchmarking"],
    }
    merged["meta"]["models_gpu_seconds"] = r1["meta"].pop("gpu_seconds")
    merged["meta"]["attn_flash_gpu_seconds"] = r2["gpu_seconds"]
    merged["meta"]["total_gpu_seconds"] = round(merged["meta"]["models_gpu_seconds"] + merged["meta"]["attn_flash_gpu_seconds"], 2)

    out_path = Path("results/single_gpu_benchmarks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes), total GPU time={merged['meta']['total_gpu_seconds']}s")

