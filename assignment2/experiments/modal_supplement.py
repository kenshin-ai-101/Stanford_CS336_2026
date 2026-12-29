from __future__ import annotations

import gc
import json
import sys
import time
import timeit
from collections import defaultdict
from pathlib import Path

import modal

app = modal.App("cs336-a2-single-gpu-supplement")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "einops", "einx", "jaxtyping", "numpy")
    .add_local_dir("cs336_systems", remote_path="/root/cs336_systems")
    .add_local_dir("cs336-basics/cs336_basics", remote_path="/root/cs336_basics")
)

CONFIGS = {
    "small": (768, 3072, 12, 12),
    "medium": (1024, 4096, 24, 16),
    "xl": (2560, 10240, 32, 32),
}


@app.function(image=image, gpu="A100-80GB", timeout=720, scaledown_window=2)
def run_supplement() -> dict:
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile, record_function
    from torch.utils.checkpoint import checkpoint

    from cs336_basics.model import CausalMultiHeadSelfAttention, BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    start_all = time.time()
    torch.manual_seed(42)
    device = torch.device("cuda")
    V = 10000
    results: dict = {}

    def emit(key, value):
        results[key] = value
        print("RESULT_JSON " + json.dumps({"key": key, "value": value}), flush=True)

    def cleanup():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def build(size, ctx):
        d, ff, layers, heads = CONFIGS[size]
        return BasicsTransformerLM(vocab_size=V, context_length=ctx, d_model=d, num_layers=layers,
                                   num_heads=heads, d_ff=ff, rope_theta=10000.0).to(device)

    def batch(ctx, bs=4):
        return (torch.randint(0, V, (bs, ctx), device=device), torch.randint(0, V, (bs, ctx), device=device))

    def gib():
        return torch.cuda.memory_allocated() / 1024**3

    def stats(ts):
        return {"mean_ms": float(np.mean(ts)), "std_ms": float(np.std(ts)), "times_ms": [float(t) for t in ts]}

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 10, bias=False)
            self.ln = nn.LayerNorm(10)
            self.fc2 = nn.Linear(10, 8, bias=False)
            self.relu = nn.ReLU()

    toy = {}
    for name, dt in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
        m = ToyModel().to(device)
        x = torch.randn(4, 16, device=device)
        target = torch.randint(0, 8, (4,), device=device)
        with torch.autocast("cuda", dtype=dt):
            params = sorted({str(p.dtype) for p in m.parameters()})
            a = m.fc1(x)
            b = m.ln(m.relu(a))
            logits = m.fc2(b)
            loss = F.cross_entropy(logits, target)
        loss.backward()
        toy[name] = {"parameters": params, "fc1": str(a.dtype), "layernorm": str(b.dtype), "logits": str(logits.dtype),
                     "loss": str(loss.dtype), "gradients": sorted({str(p.grad.dtype) for p in m.parameters()})}
        # Numerical check of normalization on large inputs.
        z = torch.randn(4, 1024, device=device) * 1000
        ref = F.layer_norm(z.double(), (1024,))
        low = z.to(dt)
        naive = (low - low.mean(-1, keepdim=True))
        naive = naive / torch.sqrt((naive * naive).mean(-1, keepdim=True) + 1e-5)
        with torch.autocast("cuda", dtype=dt):
            safe = F.layer_norm(low, (1024,))
        def err(t):
            e = float((t.double() - ref).abs().max().item())
            return e if np.isfinite(e) else str(e)
        toy[name]["naive_layernorm_max_abs_error"] = err(naive)
        toy[name]["autocast_layernorm_max_abs_error"] = err(safe)
        m = x = target = a = b = logits = loss = z = ref = low = naive = safe = None
    emit("toy_model_autocast", toy)
    cleanup()

    # Warm-up sensitivity. Each configuration starts with a newly initialized model.
    warm = {}
    for size in ["small", "medium"]:
        warm[size] = {}
        for w in [0, 1, 2, 5]:
            ctx = {"model": build(size, 512)}
            x, y = batch(512)
            times = []
            for i in range(w + 10):
                torch.cuda.synchronize()
                t0 = timeit.default_timer()
                model = ctx["model"]
                model.zero_grad(set_to_none=True)
                loss = cross_entropy(model(x).view(-1, V), y.view(-1))
                loss.backward()
                torch.cuda.synchronize()
                if i >= w:
                    times.append((timeit.default_timer() - t0) * 1000)
                del model, loss
            warm[size][str(w)] = stats(times)
            ctx.clear()
            del x, y
            cleanup()
    emit("warmup_sensitivity", warm)

    def categorize(name):
        k = name.lower()
        if any(t in k for t in ["gemm", "matmul", "cutlass", "cublas", "sgemm", "hgemm", "xmma", "gemv", "wgrad"]):
            return "matmul_gemm"
        if any(t in k for t in ["softmax", "logsoftmax"]):
            return "softmax"
        if any(t in k for t in ["norm", "reduce", "sum", "mean", "var"]):
            return "norm_reduce"
        if any(t in k for t in ["memcpy", "memset", "catarray", "copy"]):
            return "memory_data_movement"
        return "elementwise_other"

    def prof_step(model, x, y, mode, opt):
        handles = []
        stacks = defaultdict(list)

        def pre(mod, inp):
            rf = record_function("self_attention")
            rf.__enter__()
            stacks[id(mod)].append(rf)

        def post(mod, inp, out):
            stacks[id(mod)].pop().__exit__(None, None, None)

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            handles = []
            for mod in model.modules():
                if isinstance(mod, CausalMultiHeadSelfAttention):
                    handles.extend([mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)])
            torch.cuda.synchronize()
            t0 = timeit.default_timer()
            if mode == "fwd":
                with record_function("forward"), torch.no_grad():
                    model(x)
            else:
                opt.zero_grad(set_to_none=True)
                with record_function("forward"):
                    logits = model(x)
                with record_function("loss"):
                    loss = cross_entropy(logits.view(-1, V), y.view(-1))
                with record_function("backward"):
                    loss.backward()
                with record_function("optimizer"):
                    opt.step()
                del logits, loss
            torch.cuda.synchronize()
            wall = (timeit.default_timer() - t0) * 1000
            for h in handles:
                h.remove()

        events = prof.events()
        kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA and e.name not in {"forward", "self_attention", "loss", "backward", "optimizer"}]
        agg = defaultdict(lambda: [0.0, 0])
        cats = defaultdict(float)
        for e in kernels:
            us = getattr(e, "self_device_time_total", 0)
            agg[e.name][0] += us / 1000
            agg[e.name][1] += 1
            cats[categorize(e.name)] += us / 1000
        total = sum(v[0] for v in agg.values())
        top = sorted(agg.items(), key=lambda kv: kv[1][0], reverse=True)[:10]

        def descendants_device_time(root):
            # Sum GPU-side time of kernels launched by CPU operators under this annotation.
            found = []
            stack = list(root.cpu_children)
            while stack:
                ev = stack.pop()
                found.append(ev)
                stack.extend(ev.cpu_children)
            return found

        attn_ops = defaultdict(float)
        phase_cpu = {}
        attn_ids = set()
        for e in events:
            if e.name == "self_attention":
                for ev in descendants_device_time(e):
                    attn_ids.add(id(ev))
            if e.name in ("forward", "loss", "backward", "optimizer"):
                phase_cpu[e.name] = float(e.time_range.elapsed_us() / 1000)

        if mode == "fwd":
            # Associate runtime CUDA launch events with GPU kernels using the correlation IDs
            # is not exposed directly; use operator-level self device time instead.
            for e in events:
                if id(e) in attn_ids:
                    attn_ops[e.name] += float(e.self_device_time_total) / 1000

        return {
            "wall_ms": wall,
            "total_cuda_ms": total,
            "category_ms": dict(cats),
            "category_pct": {k: (100 * v / total if total else 0.0) for k, v in cats.items()},
            "top_kernels": [{"kernel": k, "cuda_ms": v[0], "calls": v[1], "pct": 100 * v[0] / total if total else 0.0,
                             "category": categorize(k)} for k, v in top],
            "softmax_ms": cats.get("softmax", 0.0),
            "attention_operator_ms": dict(sorted(((k, v) for k, v in attn_ops.items() if v > 0), key=lambda kv: -kv[1])),
            "cpu_annotation_ms": phase_cpu,
        }

    profiles = {}
    for size, ctx in [("small", 256), ("small", 512), ("small", 2048), ("xl", 256), ("xl", 512)]:
        key = f"{size}_{ctx}"
        try:
            model = build(size, ctx)
            x, y = batch(ctx)
            opt = AdamW(model.parameters(), lr=1e-4)
            for _ in range(2):
                with torch.no_grad():
                    model(x)
                opt.zero_grad(set_to_none=True)
                loss = cross_entropy(model(x).view(-1, V), y.view(-1))
                loss.backward()
                opt.step()
                del loss
            torch.cuda.synchronize()
            profiles[key] = {"fwd": prof_step(model, x, y, "fwd", opt), "full": prof_step(model, x, y, "full", opt)}
        except torch.cuda.OutOfMemoryError:
            profiles[key] = {"oom": True}
        model = opt = x = y = None
        cleanup()
        emit("cuda_profiler", profiles)

    # Saved residuals and allocation summary for one XL block.
    model = build("xl", 512)
    x, y = batch(512)
    block = model.layers[0]
    with torch.no_grad():
        inp = model.token_embeddings(x)
    inp = inp.detach().requires_grad_(True)

    saved = defaultdict(int)
    unique = set()
    tensors_total = [0]

    def pack(t):
        if isinstance(t, nn.Parameter):
            return t
        import traceback
        frames = traceback.extract_stack(limit=12)
        # Determine the autograd function that saved the tensor indirectly from the Python call stack.
        key = "unknown"
        for fr in reversed(frames):
            if fr.filename.endswith("cs336_basics/model.py") or fr.filename.endswith("cs336_basics/nn_utils.py"):
                key = f"{Path(fr.filename).name}:{fr.name}:{fr.lineno}"
                break
        if key == "unknown":
            for fr in reversed(frames):
                if "einx" in fr.filename or "einops" in fr.filename:
                    key = fr.filename.split("/")[-1] + ":" + fr.name
                    break
        size = t.numel() * t.element_size()
        ptr = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if ptr not in unique:
            unique.add(ptr)
            tensors_total[0] += ptr[1]
            saved[key] += ptr[1]
        else:
            pass
        del size
        return t

    def unpack(t):
        return t

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.memory._record_memory_history(max_entries=100000, context="alloc", stacks="python")
    before = gib()
    out = block(inp)
    torch.cuda.synchronize()
    after_block = gib()
    snap = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)
    allocs = []
    for trace in snap.get("device_traces", []):
        for ev in trace:
            if ev.get("action") == "alloc":
                frames = ev.get("frames", [])
                loc = [f"{Path(f.get('filename', '')).name}:{f.get('name')}:{f.get('line')}" for f in frames
                       if "cs336_basics" in f.get("filename", "")]
                allocs.append({"bytes": ev.get("size", 0), "location": loc[:4]})
    allocs.sort(key=lambda a: -a["bytes"])
    out.float().sum().backward()
    torch.cuda.synchronize()
    grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in block.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    del out

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = block(inp)
    del out
    total_saved = tensors_total[0]
    residual = {
        "size": "xl", "context_length": 512, "batch_size": 4, "precision": "fp32",
        "block_memory_increase_mib": (after_block - before) * 1024,
        "saved_unique_storage_mib": total_saved / 1024**2,
        "top_saved_locations": [{"location": k, "mib": v / 1024**2, "pct": 100 * v / total_saved}
                                for k, v in sorted(saved.items(), key=lambda kv: -kv[1])[:8]],
        "gradient_mib": grad_bytes / 1024**2,
        "parameter_mib": sum(p.numel() * p.element_size() for p in block.parameters()) / 1024**2,
        "largest_allocations": [{"mib": a["bytes"] / 1024**2, "location": a["location"]} for a in allocs[:8]],
    }
    emit("block_memory", residual)
    del block, inp, snap, x, y

    timeline = {}
    x, y = batch(512)
    for mode in ["fwd", "full"]:
        pts = []

        def rec(label):
            torch.cuda.synchronize()
            pts.append({"stage": label, "alloc_gib": gib()})

        rec("init")
        hooks = []
        for idx, blk in enumerate(model.layers):
            if idx in (0, 7, 15, 23, 31):
                def fh(mod, inputs, output, i=idx):
                    rec(f"fwd_L{i + 1}")
                hooks.append(blk.register_forward_hook(fh))
                if mode == "full":
                    def bh(mod, gi, go, i=idx):
                        rec(f"bwd_L{i + 1}")
                    hooks.append(blk.register_full_backward_hook(bh))
        if mode == "fwd":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(x)
            rec("fwd_done")
        else:
            opt = AdamW(model.parameters(), lr=1e-4)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                rec("fwd_done")
                loss = cross_entropy(logits.view(-1, V), y.view(-1))
                rec("loss_done")
            loss.backward()
            rec("bwd_done")
            opt.step()
            rec("opt_step_done")
            opt.zero_grad(set_to_none=True)
            rec("zero_grad_done")
            del logits, loss
            opt = None
        for h in hooks:
            h.remove()
        timeline[mode] = pts
    emit("memory_timeline", timeline)
    model = x = y = None
    cleanup()

    # Checkpointing comparison where an uncheckpointed baseline fits.
    gcres = {}
    for size, ctx, amp in [("xl", 512, True), ("medium", 1024, False)]:
        label = f"{'xl_bf16' if amp else 'medium_fp32'}_{ctx}"
        gcres[label] = {}
        model = build(size, ctx)
        opt = AdamW(model.parameters(), lr=1e-4)
        x, y = batch(ctx)
        layers = list(model.layers)

        for k in [0, 1, 2, 4, 6, 8, 16]:
            def segment(h, chunks):
                for layer in chunks:
                    h = layer(h)
                return h

            def step(k=k):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    h = model.token_embeddings(x)
                    if k == 0:
                        h = segment(h, layers)
                    else:
                        for s in range(0, len(layers), k):
                            h = checkpoint(segment, h, layers[s:s + k], use_reentrant=False)
                    logits = model.lm_head(model.ln_final(h))
                    loss = cross_entropy(logits.view(-1, V), y.view(-1))
                loss.backward()
                opt.step()
                torch.cuda.synchronize()

            try:
                step()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(2 if size == "xl" else 3):
                    t0 = timeit.default_timer()
                    step()
                    times.append((timeit.default_timer() - t0) * 1000)
                gcres[label]["none" if k == 0 else str(k)] = {
                    "oom": False, "mean_ms": float(np.mean(times)),
                    "peak_mem_gib": torch.cuda.max_memory_allocated() / 1024**3}
            except torch.cuda.OutOfMemoryError:
                gcres[label]["none" if k == 0 else str(k)] = {"oom": True}
            opt.zero_grad(set_to_none=True)
        emit("gradient_checkpointing_extra", gcres)
        layers.clear()
        model = opt = x = y = None
        cleanup()

    compiled = {}
    for size in ["small", "medium"]:
        compiled[size] = {}
        for variant in ["eager", "compiled"]:
            compiled[size][variant] = {}
            for mode in ["fwd", "full"]:
                torch._dynamo.reset()
                base = build(size, 512)
                model = torch.compile(base) if variant == "compiled" else base
                opt = AdamW(base.parameters(), lr=1e-4) if mode == "full" else None
                x, y = batch(512)

                def run():
                    if mode == "fwd":
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            model(x)
                    else:
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(x)
                            loss = cross_entropy(logits.view(-1, V), y.view(-1))
                        loss.backward()
                        opt.step()
                    torch.cuda.synchronize()

                torch.cuda.synchronize()
                t0 = timeit.default_timer()
                run()
                first = (timeit.default_timer() - t0) * 1000
                run()
                run()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(10):
                    t0 = timeit.default_timer()
                    run()
                    times.append((timeit.default_timer() - t0) * 1000)
                compiled[size][variant][mode] = {
                    "mean_ms": float(np.mean(times)), "std_ms": float(np.std(times)),
                    "first_call_ms": first, "peak_mem_gib": torch.cuda.max_memory_allocated() / 1024**3}
                del run
                model = base = opt = x = y = None
                cleanup()
        emit("compiled_full_model_bf16", compiled)

    # Show where naive attention fails when more copies of the attention matrix are used.
    emit("meta_supplement", {"gpu_name": torch.cuda.get_device_name(0), "cuda_version": torch.version.cuda,
                             "torch_version": torch.__version__, "gpu_seconds": time.time() - start_all})
    return json.loads(json.dumps(results))


def flat_worker(rank, port, queue):
    import os
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=device)
    out = {"gpu_name": torch.cuda.get_device_name(rank)}
    for variant in ["naive", "flat"]:
        torch.manual_seed(42)
        d, ff, layers, heads = CONFIGS["medium"]
        model = BasicsTransformerLM(vocab_size=10000, context_length=512, d_model=d, num_layers=layers,
                                    num_heads=heads, d_ff=ff, rope_theta=10000.0).to(device)
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        opt = AdamW(model.parameters(), lr=1e-4)
        torch.manual_seed(42 + rank)
        x = torch.randint(0, 10000, (2, 512), device=device)
        y = torch.randint(0, 10000, (2, 512), device=device)
        ts, cs = [], []
        for i in range(8):
            if i == 3:
                torch.cuda.reset_peak_memory_stats(device)
            dist.barrier()
            torch.cuda.synchronize()
            t0 = timeit.default_timer()
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(model(x).view(-1, 10000), y.view(-1))
            loss.backward()
            torch.cuda.synchronize()
            tc = timeit.default_timer()
            params = [p for p in model.parameters() if p.grad is not None]
            if variant == "naive":
                for p in params:
                    dist.all_reduce(p.grad)
                    p.grad.div_(2)
            else:
                grads = [p.grad for p in params]
                flat = _flatten_dense_tensors(grads)
                dist.all_reduce(flat)
                flat.div_(2)
                for g, u in zip(grads, _unflatten_dense_tensors(flat, grads)):
                    g.copy_(u)
                del flat, grads
            torch.cuda.synchronize()
            comm = (timeit.default_timer() - tc) * 1000
            opt.step()
            torch.cuda.synchronize()
            if i >= 3:
                ts.append((timeit.default_timer() - t0) * 1000)
                cs.append(comm)
            del loss, params
        out[variant] = {"step_mean_ms": float(np.mean(ts)), "step_std_ms": float(np.std(ts)),
                        "comm_mean_ms": float(np.mean(cs)), "peak_mem_gib": torch.cuda.max_memory_allocated(device) / 1024**3}
        del model, opt, x, y
        gc.collect()
        torch.cuda.empty_cache()
    if rank == 0:
        queue.put(out)
    dist.destroy_process_group()


@app.function(image=image, gpu="A10G:2", timeout=300, scaledown_window=2)
def run_flat_medium() -> dict:
    import torch.multiprocessing as mp
    t0 = time.time()
    mgr = mp.Manager()
    q = mgr.Queue()
    ctx = mp.spawn(flat_worker, args=(29711, q), nprocs=2, join=False)
    result = q.get(timeout=240)
    ctx.join()
    result["gpu_seconds"] = time.time() - t0
    return result


@app.local_entrypoint()
def main(part: str = "all"):
    calls = {}
    if part in ("all", "single"):
        calls["single"] = run_supplement.spawn()
    if part in ("all", "flat"):
        calls["flat"] = run_flat_medium.spawn()
    for name, call in calls.items():
        path = Path("/tmp/a2_supplement.json" if name == "single" else "/tmp/a2_flat.json")
        try:
            res = call.get()
            path.write_text(json.dumps(res, indent=2))
            print(f"Saved {path}")
        except Exception as exc:
            print(f"{name} failed: {type(exc).__name__}: {exc}")
