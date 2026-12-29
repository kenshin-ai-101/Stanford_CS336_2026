from __future__ import annotations

import argparse
import contextlib
import statistics
import timeit

import torch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

PRESETS = {
    "small": (768, 3072, 12, 12),
    "medium": (1024, 4096, 24, 16),
    "large": (1280, 5120, 36, 20),
    "xl": (2560, 10240, 32, 32),
    "10B": (4608, 12288, 50, 36),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a CS336 Transformer language model.")
    parser.add_argument("--size", choices=PRESETS, default="small")
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--num-heads", type=int)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--mode", choices=["fwd", "fwd_bwd", "full"], default="full")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Print a torch.profiler summary for one additional step.")
    parser.add_argument("--memory-snapshot", help="Save a CUDA memory snapshot for pytorch.org/memory_viz.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    d_model, d_ff, num_layers, num_heads = PRESETS[args.size]
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    torch.manual_seed(42)
    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model or d_model,
        num_layers=args.num_layers or num_layers,
        num_heads=args.num_heads or num_heads,
        d_ff=args.d_ff or d_ff,
        rope_theta=10000.0,
    ).to(device)
    opt = AdamW(model.parameters(), lr=1e-4) if args.mode == "full" else None
    net = torch.compile(model) if args.compile else model
    x = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=device)
    y = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=device)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    def step() -> None:
        amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if args.precision == "bf16" else contextlib.nullcontext()
        if args.mode == "fwd":
            with torch.no_grad(), amp:
                net(x)
        else:
            model.zero_grad(set_to_none=True)
            with amp:
                logits = net(x)
                loss = cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))
            loss.backward()
            if opt is not None:
                opt.step()
        sync()

    for _ in range(args.warmup):
        step()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.steps):
        start = timeit.default_timer()
        step()
        times.append((timeit.default_timer() - start) * 1000)
    print(f"mode={args.mode} mean={statistics.mean(times):.3f} ms std={statistics.pstdev(times):.3f} ms")
    if cuda:
        print(f"peak memory={torch.cuda.max_memory_allocated(device) / 1024**3:.3f} GiB")
    if args.profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities) as prof:
            step()
        print(prof.key_averages().table(sort_by="self_cuda_time_total" if cuda else "self_cpu_time_total", row_limit=20))
    if args.memory_snapshot:
        if not cuda:
            parser.error("--memory-snapshot requires CUDA")
        torch.cuda.memory._record_memory_history(max_entries=100000)
        step()
        torch.cuda.memory._dump_snapshot(args.memory_snapshot)
        torch.cuda.memory._record_memory_history(enabled=None)


if __name__ == "__main__":
    main()
