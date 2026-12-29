from __future__ import annotations

import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import modal

app = modal.App("cs336-a2-clean-profile")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "einops", "einx", "jaxtyping", "numpy")
    .add_local_dir("cs336-basics/cs336_basics", remote_path="/root/cs336_basics")
)


@app.function(image=image, gpu="A100-80GB", timeout=60, scaledown_window=2)
def clean_profile() -> dict:
    sys.path.insert(0, "/root")
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from cs336_basics.model import BasicsTransformerLM, CausalMultiHeadSelfAttention
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    t_start = time.time()
    torch.manual_seed(42)
    configs = {"small": (768, 3072, 12, 12), "xl": (2560, 10240, 32, 32)}
    results: dict = {"profiles": {}}

    def category(name: str) -> str:
        k = name.lower()
        if any(t in k for t in ["gemm", "matmul", "cutlass", "cublas", "xmma", "gemv"]):
            return "matmul_gemm"
        if "softmax" in k:
            return "softmax"
        if any(t in k for t in ["norm", "reduce", "mean", "var"]):
            return "norm_reduce"
        if any(t in k for t in ["memcpy", "memset", "copy", "index"]):
            return "memory_data_movement"
        return "elementwise_other"

    def run_profile(model, opt, x, y, mode):
        handles = []
        stacks = defaultdict(list)

        def pre(mod, inp):
            rf = record_function("self_attention")
            rf.__enter__()
            stacks[id(mod)].append(rf)

        def post(mod, inp, out):
            stacks[id(mod)].pop().__exit__(None, None, None)

        for mod in model.modules():
            if isinstance(mod, CausalMultiHeadSelfAttention):
                handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if mode == "fwd":
                    with torch.no_grad():
                        model(x)
                else:
                    opt.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = cross_entropy(logits.view(-1, 10000), y.view(-1))
                    loss.backward()
                    opt.step()
                    del logits, loss
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t0) * 1000
        finally:
            for h in handles:
                h.remove()

        # GPU annotations are projected ranges, not CUDA kernels. Exclude them.
        agg = defaultdict(lambda: [0.0, 0])
        excluded = defaultdict(float)
        for e in prof.events():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            name = e.name
            is_annotation = (
                name in {"self_attention", "forward", "backward", "loss", "optimizer"}
                or name.startswith(("Optimizer.", "autograd::", "aten::", "nn.Module:", "ProfilerStep"))
                or getattr(e, "is_user_annotation", False)
            )
            if is_annotation:
                excluded[name] += float(e.self_device_time_total) / 1000
                continue
            agg[name][0] += float(e.self_device_time_total) / 1000
            agg[name][1] += 1

        cats = defaultdict(float)
        for name, (ms, _) in agg.items():
            cats[category(name)] += ms
        total = sum(cats.values())

        attn = defaultdict(float)
        if mode == "fwd":
            for e in prof.events():
                if e.name == "self_attention" and e.device_type == torch.autograd.DeviceType.CPU:
                    stack = list(e.cpu_children)
                    while stack:
                        child = stack.pop()
                        attn[child.name] += float(child.self_device_time_total) / 1000
                        stack.extend(child.cpu_children)

        return {
            "wall_ms": wall,
            "total_cuda_ms": total,
            "category_ms": dict(cats),
            "category_pct": {k: 100 * v / total for k, v in cats.items()},
            "top_kernels": [
                {"kernel": k, "cuda_ms": v[0], "calls": v[1], "pct": 100 * v[0] / total, "category": category(k)}
                for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])[:10]
            ],
            "attention_operator_ms": dict(sorted(((k, v) for k, v in attn.items() if v > 0), key=lambda kv: -kv[1])),
            "excluded_gpu_annotations_ms": dict(excluded),
        }

    out = results["profiles"]
    for size, ctx in [("small", 256), ("small", 512), ("small", 2048), ("xl", 256), ("xl", 512)]:
        if time.time() - t_start > 42:
            print("Stopping early to remain within the time limit.", flush=True)
            break
        d, ff, layers, heads = configs[size]
        # Initialize directly on the GPU to reduce container time.
        with torch.device("cuda"):
            model = BasicsTransformerLM(vocab_size=10000, context_length=ctx, d_model=d, num_layers=layers,
                                        num_heads=heads, d_ff=ff, rope_theta=10000.0)
        opt = AdamW(model.parameters(), lr=1e-4)
        x = torch.randint(0, 10000, (4, ctx), device="cuda")
        y = torch.randint(0, 10000, (4, ctx), device="cuda")
        with torch.no_grad():
            model(x)
        loss = cross_entropy(model(x).view(-1, 10000), y.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss = None
        key = f"{size}_{ctx}"
        out[key] = {"fwd": run_profile(model, opt, x, y, "fwd"), "full": run_profile(model, opt, x, y, "full")}
        print("PROFILE_JSON " + json.dumps({"key": key, "value": out[key]}), flush=True)
        model = opt = x = y = None
        gc.collect()
        torch.cuda.empty_cache()

    results["meta"] = {"gpu_name": torch.cuda.get_device_name(0), "gpu_seconds": time.time() - t_start}
    return results


@app.local_entrypoint()
def main():
    res = clean_profile.remote()
    Path("/tmp/a2_clean_profile.json").write_text(json.dumps(res, indent=2))
    print("Saved clean profile", res["meta"])
