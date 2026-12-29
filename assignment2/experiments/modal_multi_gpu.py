from __future__ import annotations

import gc
import json
import os
import time
import timeit
from pathlib import Path

import modal

APP_NAME = "cs336-a2-multi-gpu"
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

XL_CFG = {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32}


# =====================================================================
# Worker for All-Reduce Benchmark (Gloo CPU & NCCL GPU)
# =====================================================================
def _allreduce_worker(rank: int, world_size: int, backend: str, port: int, ret_dict):
    import numpy as np
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    use_gpu = backend == "nccl"
    if use_gpu:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    sizes_mb = [1, 10, 100, 1024]
    out = {}
    for mb in sizes_mb:
        num_elems = (mb * 1024 * 1024) // 4  # float32
        tensor = torch.ones(num_elems, dtype=torch.float32, device=device)

        # Warmup
        for _ in range(3):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            if use_gpu:
                torch.cuda.synchronize()

        reps = 15 if (use_gpu or mb <= 100) else 5
        times_ms = []
        for _ in range(reps):
            dist.barrier()
            if use_gpu:
                torch.cuda.synchronize()
            t0 = timeit.default_timer()
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            if use_gpu:
                torch.cuda.synchronize()
            t1 = timeit.default_timer()
            times_ms.append((t1 - t0) * 1000.0)

        mean_ms = float(np.mean(times_ms))
        std_ms = float(np.std(times_ms))
        size_gb = (mb * 1024 * 1024) / 1e9
        algbw_gbs = size_gb / (mean_ms / 1000.0)
        busbw_gbs = algbw_gbs * 2.0 * (world_size - 1) / world_size
        if rank == 0:
            out[f"{mb}MB"] = {
                "size_mb": mb,
                "mean_ms": round(mean_ms, 3),
                "std_ms": round(std_ms, 3),
                "algbw_gbs": round(algbw_gbs, 3),
                "busbw_gbs": round(busbw_gbs, 3),
            }
        del tensor
        if use_gpu:
            torch.cuda.empty_cache()

    if rank == 0:
        ret_dict[backend] = out
    dist.destroy_process_group()


def _run_allreduce_suite(world_size: int) -> dict:
    import torch
    import torch.multiprocessing as mp

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(_allreduce_worker, args=(world_size, "nccl", 29510 + world_size, ret), nprocs=world_size, join=True)
    mp.spawn(_allreduce_worker, args=(world_size, "gloo", 29520 + world_size, ret), nprocs=world_size, join=True)
    return {
        "world_size": world_size,
        "gpu_name": gpu_name,
        "gpu_seconds": round(time.time() - t0, 2),
        "nccl": dict(ret.get("nccl", {})),
        "gloo": dict(ret.get("gloo", {})),
    }


@app.function(image=image, gpu="T4:2", timeout=600)
def bench_allreduce_2gpu() -> dict:
    print("[AllReduce 2xT4] starting...", flush=True)
    res = _run_allreduce_suite(2)
    print(f"[AllReduce 2xT4] done in {res['gpu_seconds']}s", flush=True)
    return res


@app.function(image=image, gpu="T4:4", timeout=600)
def bench_allreduce_4gpu() -> dict:
    print("[AllReduce 4xT4] starting...", flush=True)
    res = _run_allreduce_suite(4)
    print(f"[AllReduce 4xT4] done in {res['gpu_seconds']}s", flush=True)
    return res


# =====================================================================
# Worker for DDP, Bucketed DDP, Sharded Optimizer, and FSDP on 2xA100-80GB
# =====================================================================
def _ddp_fsdp_worker(rank: int, world_size: int, ret_dict):
    import sys
    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW
    from cs336_systems.ddp import DDP
    from cs336_systems.fsdp import FSDP
    from cs336_systems.sharded_optimizer import ShardedOptimizer

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29555"
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(42 + rank)

    vocab_size = 10000
    local_bs = 2  # global bs = 4 across 2 GPUs
    ctx_len = 512

    def cleanup():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    def make_model():
        return BasicsTransformerLM(
            vocab_size=vocab_size,
            context_length=ctx_len,
            d_model=XL_CFG["d_model"],
            num_layers=XL_CFG["num_layers"],
            num_heads=XL_CFG["num_heads"],
            d_ff=XL_CFG["d_ff"],
            rope_theta=10000.0,
        ).to(device)

    def make_batch():
        x = torch.randint(0, vocab_size, (local_bs, ctx_len), device=device)
        y = torch.randint(0, vocab_size, (local_bs, ctx_len), device=device)
        return x, y

    out = {}

    # 0. Bonus: 2xA100-80GB NCCL all-reduce bandwidth
    ar_a100 = {}
    for mb in [1, 10, 100, 1024]:
        t = torch.ones((mb * 1024 * 1024) // 4, dtype=torch.float32, device=device)
        for _ in range(3):
            dist.all_reduce(t)
            torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            dist.barrier()
            torch.cuda.synchronize()
            t0 = timeit.default_timer()
            dist.all_reduce(t)
            torch.cuda.synchronize()
            ts.append((timeit.default_timer() - t0) * 1000.0)
        mean_ms = float(np.mean(ts))
        size_gb = (mb * 1024 * 1024) / 1e9
        algbw = size_gb / (mean_ms / 1000.0)
        ar_a100[f"{mb}MB"] = {"size_mb": mb, "mean_ms": round(mean_ms, 3), "algbw_gbs": round(algbw, 3), "busbw_gbs": round(algbw * 2 * (world_size - 1) / world_size, 3)}
        del t
    cleanup()
    if rank == 0:
        out["allreduce_2xA100_nccl"] = ar_a100
        print(f"  [2xA100] allreduce_nccl: {ar_a100}", flush=True)

    # Helper to run a DDP variant
    def run_variant(name: str, setup_fn, step_fn, warmup: int = 2, reps: int = 5):
        cleanup()
        try:
            state = setup_fn()
            torch.cuda.synchronize()
            mem_after_init = torch.cuda.memory_allocated(device) / (1024**3)
            x, y = make_batch()

            # Warmup (allocates AdamW states)
            for _ in range(warmup):
                step_fn(state, x, y, record_mem=False)

            torch.cuda.reset_peak_memory_stats(device)
            step_times, comm_times = [], []
            mem_before_opt = 0.0
            mem_after_opt = 0.0
            for i in range(reps):
                dist.barrier()
                torch.cuda.synchronize()
                t0 = timeit.default_timer()
                c_ms, m_pre, m_post = step_fn(state, x, y, record_mem=(i == 0))
                torch.cuda.synchronize()
                step_times.append((timeit.default_timer() - t0) * 1000.0)
                comm_times.append(c_ms)
                if i == 0:
                    mem_before_opt, mem_after_opt = m_pre, m_post

            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            res = {
                "oom": False,
                "step_mean_ms": round(float(np.mean(step_times)), 2),
                "step_std_ms": round(float(np.std(step_times)), 2),
                "comm_mean_ms": round(float(np.mean(comm_times)), 2),
                "comm_frac_pct": round(float(np.mean(comm_times) / np.mean(step_times) * 100.0), 2),
                "mem_after_init_gib": round(mem_after_init, 3),
                "mem_before_opt_gib": round(mem_before_opt, 3),
                "mem_after_opt_gib": round(mem_after_opt, 3),
                "peak_mem_gib": round(peak_gib, 3),
            }
            if rank == 0:
                out[name] = res
                print(f"  [2xA100] {name}: {res}", flush=True)
            del state, x, y
            cleanup()
        except torch.cuda.OutOfMemoryError:
            cleanup()
            if rank == 0:
                out[name] = {"oom": True}
                print(f"  [2xA100] {name}: OOM", flush=True)

    # 1. Naive per-parameter DDP (FP32)
    def setup_naive():
        m = make_model()
        for p in m.parameters():
            dist.broadcast(p.data, src=0)
        opt = AdamW(m.parameters(), lr=1e-4)
        return m, opt

    def step_naive(state, x, y, record_mem=False):
        m, opt = state
        opt.zero_grad(set_to_none=True)
        logits = m(x)
        loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        torch.cuda.synchronize()
        tc0 = timeit.default_timer()
        for p in m.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world_size)
        torch.cuda.synchronize()
        comm_ms = (timeit.default_timer() - tc0) * 1000.0
        m_pre = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        opt.step()
        m_post = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        return comm_ms, m_pre, m_post

    run_variant("naive_ddp_fp32", setup_naive, step_naive)

    # 2. Flattened-gradient DDP (FP32)
    def step_flat(state, x, y, record_mem=False):
        m, opt = state
        opt.zero_grad(set_to_none=True)
        logits = m(x)
        loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        torch.cuda.synchronize()
        tc0 = timeit.default_timer()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        for g, ug in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(ug)
        torch.cuda.synchronize()
        comm_ms = (timeit.default_timer() - tc0) * 1000.0
        m_pre = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        opt.step()
        m_post = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        return comm_ms, m_pre, m_post

    run_variant("flat_ddp_fp32", setup_naive, step_flat)

    # 3. Overlap Individual-Parameter DDP (our cs336_systems.ddp.DDP)
    def setup_overlap():
        m = DDP(make_model())
        opt = AdamW(m.parameters(), lr=1e-4)
        return m, opt

    def step_overlap(state, x, y, record_mem=False):
        m, opt = state
        opt.zero_grad(set_to_none=True)
        logits = m(x)
        loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        torch.cuda.synchronize()
        tc0 = timeit.default_timer()
        m.finish_gradient_synchronization()
        torch.cuda.synchronize()
        comm_ms = (timeit.default_timer() - tc0) * 1000.0
        m_pre = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        opt.step()
        m_post = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        return comm_ms, m_pre, m_post

    run_variant("overlap_ddp_fp32", setup_overlap, step_overlap)

    # 4. Bucketed Overlap DDP (bucket sizes: 1 MB, 10 MB, 100 MB, 1000 MB)
    class BucketedDDP(nn.Module):
        def __init__(self, module: nn.Module, bucket_size_mb: float):
            super().__init__()
            self.module = module
            for p in self.module.parameters():
                dist.broadcast(p.data, src=0)
            for b in self.module.buffers():
                dist.broadcast(b.data, src=0)

            bucket_bytes = int(bucket_size_mb * 1024 * 1024)
            params = [p for p in reversed(list(self.module.parameters())) if p.requires_grad]
            self.buckets: list[list[nn.Parameter]] = []
            cur: list[nn.Parameter] = []
            cur_bytes = 0
            for p in params:
                pb = p.numel() * p.element_size()
                if cur and cur_bytes + pb > bucket_bytes:
                    self.buckets.append(cur)
                    cur = []
                    cur_bytes = 0
                cur.append(p)
                cur_bytes += pb
            if cur:
                self.buckets.append(cur)

            self._ready_counts = [0] * len(self.buckets)
            self._handles: list[tuple[dist.Work, torch.Tensor, list[torch.Tensor]]] = []
            for bi, bparams in enumerate(self.buckets):
                for p in bparams:
                    p.register_post_accumulate_grad_hook(self._make_hook(bi))

        def _make_hook(self, bi: int):
            def _h(param):
                self._ready_counts[bi] += 1
                if self._ready_counts[bi] == len(self.buckets[bi]):
                    grads = [p.grad for p in self.buckets[bi] if p.grad is not None]
                    flat = _flatten_dense_tensors(grads)
                    handle = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
                    self._handles.append((handle, flat, grads))
            return _h

        def forward(self, *args, **kwargs):
            self._ready_counts = [0] * len(self.buckets)
            return self.module(*args, **kwargs)

        def finish_gradient_synchronization(self):
            for handle, flat, grads in self._handles:
                handle.wait()
                flat.div_(world_size)
                for g, ug in zip(grads, _unflatten_dense_tensors(flat, grads)):
                    g.copy_(ug)
            self._handles.clear()

    for bmb in [1, 10, 100, 1000]:
        def setup_bucket(_bmb=bmb):
            m = BucketedDDP(make_model(), bucket_size_mb=_bmb)
            opt = AdamW(m.parameters(), lr=1e-4)
            return m, opt
        run_variant(f"bucketed_ddp_{bmb}MB_fp32", setup_bucket, step_overlap)

    # 5. DDP + ShardedOptimizer (our cs336_systems.sharded_optimizer.ShardedOptimizer)
    def setup_sharded_opt():
        m = DDP(make_model())
        opt = ShardedOptimizer(m.parameters(), AdamW, lr=1e-4)
        return m, opt

    run_variant("ddp_sharded_opt_fp32", setup_sharded_opt, step_overlap)

    # 6. FSDP FP32 and FSDP BF16 compute_dtype (our cs336_systems.fsdp.FSDP)
    def setup_fsdp(compute_dtype=None):
        m = FSDP(make_model(), compute_dtype=compute_dtype)
        opt = AdamW(m.parameters(), lr=1e-4)
        return m, opt, compute_dtype

    def step_fsdp(state, x, y, record_mem=False):
        m, opt, c_dtype = state
        opt.zero_grad(set_to_none=True)
        use_amp = c_dtype is not None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = m(x)
            loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        torch.cuda.synchronize()
        tc0 = timeit.default_timer()
        m.finish_gradient_synchronization()
        torch.cuda.synchronize()
        comm_ms = (timeit.default_timer() - tc0) * 1000.0
        m_pre = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        opt.step()
        m_post = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
        return comm_ms, m_pre, m_post

    run_variant("fsdp_fp32", lambda: setup_fsdp(None), step_fsdp)
    run_variant("fsdp_bf16", lambda: setup_fsdp(torch.bfloat16), step_fsdp)

    if rank == 0:
        ret_dict["ddp_fsdp"] = out
    dist.destroy_process_group()


@app.function(image=image, gpu="A100-80GB:2", timeout=900)
def bench_ddp_fsdp_2xA100() -> dict:
    import torch
    import torch.multiprocessing as mp

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[DDP/FSDP 2x{gpu_name}] starting...", flush=True)
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(_ddp_fsdp_worker, args=(2, ret), nprocs=2, join=True)
    elapsed = round(time.time() - t0, 2)
    print(f"[DDP/FSDP 2x{gpu_name}] done in {elapsed}s", flush=True)
    return {
        "world_size": 2,
        "gpu_name": gpu_name,
        "gpu_seconds": elapsed,
        "results": dict(ret.get("ddp_fsdp", {})),
    }


@app.local_entrypoint()
def main():
    # Run 2xT4, 4xT4, and 2xA100-80GB in parallel via Modal .spawn()!
    h_ar2 = bench_allreduce_2gpu.spawn()
    h_ar4 = bench_allreduce_4gpu.spawn()
    h_ddp = bench_ddp_fsdp_2xA100.spawn()

    res = {
        "allreduce_2gpu_t4": h_ar2.get(),
        "allreduce_4gpu_t4": h_ar4.get(),
        "ddp_fsdp_2gpu_a100": h_ddp.get(),
    }
    out_path = Path("results/multi_gpu_benchmarks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")

