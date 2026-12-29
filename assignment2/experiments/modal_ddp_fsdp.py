from __future__ import annotations

import json
import os
import time
import timeit
from pathlib import Path

import modal

APP_NAME = "cs336-a2-ddp-fsdp"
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


def _single_variant_worker(rank: int, world_size: int, variant: str, port: int, ret_dict):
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
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(42 + rank)

    vocab_size = 10000
    local_bs = 2
    ctx_len = 512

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

    try:
        base_model = BasicsTransformerLM(
            vocab_size=vocab_size,
            context_length=ctx_len,
            d_model=XL_CFG["d_model"],
            num_layers=XL_CFG["num_layers"],
            num_heads=XL_CFG["num_heads"],
            d_ff=XL_CFG["d_ff"],
            rope_theta=10000.0,
        ).to(device)

        use_amp = variant == "fsdp_bf16"
        if variant in ("naive_ddp_fp32", "flat_ddp_fp32"):
            for p in base_model.parameters():
                dist.broadcast(p.data, src=0)
            model = base_model
            opt = AdamW(model.parameters(), lr=1e-4)
        elif variant == "overlap_ddp_fp32":
            model = DDP(base_model)
            opt = AdamW(model.parameters(), lr=1e-4)
        elif variant.startswith("bucketed_ddp_"):
            bmb = int(variant.split("_")[2].replace("MB", ""))
            model = BucketedDDP(base_model, bucket_size_mb=bmb)
            opt = AdamW(model.parameters(), lr=1e-4)
        elif variant == "ddp_sharded_opt_fp32":
            model = DDP(base_model)
            opt = ShardedOptimizer(model.parameters(), AdamW, lr=1e-4)
        elif variant == "fsdp_fp32":
            model = FSDP(base_model, compute_dtype=None)
            opt = AdamW(model.parameters(), lr=1e-4)
        elif variant == "fsdp_bf16":
            model = FSDP(base_model, compute_dtype=torch.bfloat16)
            opt = AdamW(model.parameters(), lr=1e-4)
        else:
            raise ValueError(variant)

        torch.cuda.synchronize()
        mem_after_init = torch.cuda.memory_allocated(device) / (1024**3)
        x = torch.randint(0, vocab_size, (local_bs, ctx_len), device=device)
        y = torch.randint(0, vocab_size, (local_bs, ctx_len), device=device)

        def run_step(record_mem: bool = False):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            torch.cuda.synchronize()
            tc0 = timeit.default_timer()
            if variant == "naive_ddp_fp32":
                for p in model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(world_size)
            elif variant == "flat_ddp_fp32":
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                flat = _flatten_dense_tensors(grads)
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                flat.div_(world_size)
                for g, ug in zip(grads, _unflatten_dense_tensors(flat, grads)):
                    g.copy_(ug)
                del flat
            else:
                model.finish_gradient_synchronization()
            torch.cuda.synchronize()
            comm_ms = (timeit.default_timer() - tc0) * 1000.0
            m_pre = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
            opt.step()
            m_post = torch.cuda.memory_allocated(device) / (1024**3) if record_mem else 0.0
            return comm_ms, m_pre, m_post

        # Warmup (2 steps so AdamW states are allocated)
        for _ in range(2):
            run_step(record_mem=False)

        torch.cuda.reset_peak_memory_stats(device)
        step_times, comm_times = [], []
        mem_before_opt, mem_after_opt = 0.0, 0.0
        for i in range(5):
            dist.barrier()
            torch.cuda.synchronize()
            t0 = timeit.default_timer()
            c_ms, m_pre, m_post = run_step(record_mem=(i == 0))
            torch.cuda.synchronize()
            step_times.append((timeit.default_timer() - t0) * 1000.0)
            comm_times.append(c_ms)
            if i == 0:
                mem_before_opt, mem_after_opt = m_pre, m_post

        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        if rank == 0:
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
            ret_dict[variant] = res
            print(f"  [2xA100] {variant}: {res}", flush=True)
    except torch.cuda.OutOfMemoryError:
        if rank == 0:
            ret_dict[variant] = {"oom": True}
            print(f"  [2xA100] {variant}: OOM", flush=True)
    finally:
        dist.destroy_process_group()


@app.function(image=image, gpu="A100-80GB:2", timeout=900)
def bench_ddp_fsdp_isolated() -> dict:
    import torch
    import torch.multiprocessing as mp

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    variants = [
        "flat_ddp_fp32",
        "bucketed_ddp_1MB_fp32",
        "bucketed_ddp_10MB_fp32",
        "bucketed_ddp_100MB_fp32",
        "bucketed_ddp_1000MB_fp32",
        "ddp_sharded_opt_fp32",
        "fsdp_fp32",
        "fsdp_bf16",
    ]
    mgr = mp.Manager()
    ret = mgr.dict()
    for idx, v in enumerate(variants):
        print(f"[2x{gpu_name}] Spawning isolated process for {v}...", flush=True)
        mp.spawn(_single_variant_worker, args=(2, v, 29600 + idx, ret), nprocs=2, join=True)
    elapsed = round(time.time() - t0, 2)
    print(f"[DONE] Isolated DDP/FSDP suite finished in {elapsed}s", flush=True)
    return {"gpu_name": gpu_name, "gpu_seconds": elapsed, "results": dict(ret)}


@app.local_entrypoint()
def main():
    res = bench_ddp_fsdp_isolated.remote()
    p = Path("results/multi_gpu_benchmarks.json")
    data = json.loads(p.read_text())
    data["ddp_fsdp_2gpu_a100"]["results"].update(res["results"])
    data["ddp_fsdp_2gpu_a100"]["isolated_rerun_gpu_seconds"] = res["gpu_seconds"]
    p.write_text(json.dumps(data, indent=2))
    print(f"Updated {p} with isolated DDP/FSDP results ({res['gpu_seconds']}s)")

