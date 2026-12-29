"""
Modal A10G GPU runner for Assignment 1 experiments:
  - Phase 1: TinyStories Learning Rate Sweep + Text Generation
  - Phase 2: Batch Size Sweep, 4 Architecture Ablations (+ Weight Tying), OpenWebText Main Experiment
    (parallelized per-run on Modal A10G, with per-run Volume persistence and graceful OOM capture)
"""
from __future__ import annotations

import json
import os
import sys
import modal

app = modal.App("cs336-a1-gpu")
vol = modal.Volume.from_name("cs336-a1-data", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "regex", "torch", "einops", "jaxtyping")
    .add_local_dir("cs336_basics", remote_path="/root/cs336_basics")
    .add_local_dir("experiments", remote_path="/root/experiments")
)


def _load_tok(prefix: str):
    sys.path.insert(0, "/root")
    from cs336_basics.bpe import Tokenizer
    with open(f"{prefix}_vocab.json") as f:
        vocab = {int(k): bytes.fromhex(v) for k, v in json.load(f).items()}
    with open(f"{prefix}_merges.json") as f:
        merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in json.load(f)]
    return Tokenizer(vocab=vocab, merges=merges, special_tokens=["<|endoftext|>"])


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/data": vol},
)
def run_lr_sweep_and_generate() -> dict:
    sys.path.insert(0, "/root")
    import torch
    from experiments.train_lm import TrainConfig, build_model, generate_text, train_model

    lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    results = {}
    best_lr = None
    best_val = float("inf")
    best_ckpt = None

    for lr in lrs:
        name = f"lr_{lr:.0e}"
        ckpt_path = f"/data/ckpts/ts_{name}.pt"
        cfg = TrainConfig(
            run_name=name,
            train_npy="/data/tokens/ts_train.npy",
            val_npy="/data/tokens/ts_valid.npy",
            vocab_size=10000,
            context_length=256,
            batch_size=64,
            total_steps=2500,  # 64 * 256 * 2500 = 40,960,000 tokens (PDF low-resource budget)
            max_lr=lr,
            eval_every=250,
            save_ckpt_path=ckpt_path,
        )
        res = train_model(cfg)
        results[name] = res
        if not res["diverged"] and res["final_val_loss"] is not None and res["final_val_loss"] < best_val:
            best_val = res["final_val_loss"]
            best_lr = lr
            best_ckpt = ckpt_path

    tok = _load_tok("/data/tokenizers/ts")
    model = build_model(vocab_size=10000, context_length=256, variant="baseline", device="cuda")
    ckpt = torch.load(best_ckpt, map_location="cuda")
    model.load_state_dict(ckpt["model_state_dict"])

    prompts = [
        ("Once upon a time, there was a little girl named Lily.", 0.8, 0.9, 101),
        ("One sunny morning, Tom and his dog Max went to the park.", 0.7, 0.9, 202),
        ("Once upon a time, a tiny bird wanted to fly high in the sky.", 1.0, 0.95, 303),
    ]
    generations = [
        generate_text(model, tok, prompt=p, max_new_tokens=300, temperature=t, top_p=tp, device="cuda", seed=s)
        for (p, t, tp, s) in prompts
    ]

    out = {
        "best_lr": best_lr,
        "best_val_loss": best_val,
        "lr_sweep": results,
        "tinystories_generations": generations,
    }
    with open("/data/lr_sweep_results.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    return out


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/data": vol},
)
def run_single_train(cfg_kwargs: dict) -> dict:
    sys.path.insert(0, "/root")
    import torch
    from experiments.train_lm import TrainConfig, train_model

    cfg = TrainConfig(**cfg_kwargs)
    try:
        res = train_model(cfg)
    except torch.cuda.OutOfMemoryError as e:
        print(f"[{cfg.run_name}] OOM on A10G: {e}")
        res = {
            "config": cfg_kwargs,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "oom": True,
            "diverged": False,
            "error": str(e),
            "final_val_loss": None,
            "best_val_loss": None,
            "total_sec": 0.0,
            "history": [],
        }
    os.makedirs("/data/runs", exist_ok=True)
    with open(f"/data/runs/{cfg.run_name}.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/data": vol},
)
def run_owt_experiment(base_lr: float) -> dict:
    sys.path.insert(0, "/root")
    import torch
    from experiments.train_lm import TrainConfig, build_model, generate_text, train_model

    ckpt_path = "/data/ckpts/owt_baseline.pt"
    cfg = TrainConfig(
        run_name="owt_17m",
        train_npy="/data/tokens/owt_train.npy",
        val_npy="/data/tokens/owt_valid.npy",
        vocab_size=32000,
        context_length=256,
        batch_size=64,
        total_steps=2500,  # Same 40.96M tokens & 2500 steps as TinyStories
        max_lr=base_lr,
        eval_every=250,
        save_ckpt_path=ckpt_path,
    )
    res = train_model(cfg)

    tok = _load_tok("/data/tokenizers/owt")
    model = build_model(vocab_size=32000, context_length=256, variant="baseline", device="cuda")
    ckpt = torch.load(ckpt_path, map_location="cuda")
    model.load_state_dict(ckpt["model_state_dict"])

    prompts = [
        ("The new study published in Nature found that", 0.8, 0.9, 101),
        ("In recent years, artificial intelligence has", 0.8, 0.9, 202),
    ]
    generations = [
        generate_text(model, tok, prompt=p, max_new_tokens=260, temperature=t, top_p=tp, device="cuda", seed=s)
        for (p, t, tp, s) in prompts
    ]

    out = {"owt_run": res, "owt_generations": generations}
    with open("/data/owt_results.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main(phase: str = "all", base_lr: float = 0.0):
    os.makedirs("results", exist_ok=True)
    if phase in ("lr", "all"):
        print("=== Phase 1: Running TinyStories LR Sweep + Generation ===")
        lr_res = run_lr_sweep_and_generate.remote()
        with open("results/lr_sweep_results.json", "w") as f:
            json.dump(lr_res, f, indent=2)
        base_lr = float(lr_res["best_lr"])
        print(f"Best LR: {base_lr} (val loss: {lr_res['best_val_loss']:.4f})")

    if phase in ("rest", "all"):
        if base_lr <= 0.0:
            with open("results/lr_sweep_results.json") as f:
                base_lr = float(json.load(f)["best_lr"])
        print(f"=== Phase 2: Spawning Batch Size Sweep, Ablations, and OWT in parallel (base_lr={base_lr}) ===")

        total_tokens = 40_960_000
        bs_specs = [
            (1, 4000, base_lr * 0.25),
            (16, total_tokens // (16 * 256), base_lr * (16 / 64) ** 0.5),
            (32, total_tokens // (32 * 256), base_lr * (32 / 64) ** 0.5),
            (64, total_tokens // (64 * 256), base_lr),
            (128, total_tokens // (128 * 256), min(base_lr * (128 / 64) ** 0.5, 6e-3)),
            (192, total_tokens // (192 * 256), min(base_lr * (192 / 64) ** 0.5, 7e-3)),
            (256, total_tokens // (256 * 256), min(base_lr * (256 / 64) ** 0.5, 8e-3)),
        ]
        abl_specs = [
            ("no_rmsnorm_base_lr", "no_rmsnorm", base_lr),
            ("no_rmsnorm_low_lr", "no_rmsnorm", base_lr * 0.2),
            ("post_norm", "post_norm", base_lr),
            ("nope", "nope", base_lr),
            ("silu_ffn", "silu", base_lr),
            ("weight_tying", "weight_tying", base_lr),
        ]

        bs_calls = {}
        for bs, steps, lr in bs_specs:
            name = f"bs_{bs}"
            bs_calls[name] = run_single_train.spawn(
                dict(
                    run_name=name,
                    train_npy="/data/tokens/ts_train.npy",
                    val_npy="/data/tokens/ts_valid.npy",
                    vocab_size=10000,
                    context_length=256,
                    batch_size=bs,
                    total_steps=steps,
                    max_lr=lr,
                    eval_every=max(1, steps // 10),
                )
            )

        abl_calls = {}
        for name, variant, lr in abl_specs:
            abl_calls[name] = run_single_train.spawn(
                dict(
                    run_name=name,
                    train_npy="/data/tokens/ts_train.npy",
                    val_npy="/data/tokens/ts_valid.npy",
                    vocab_size=10000,
                    context_length=256,
                    batch_size=64,
                    total_steps=2500,
                    max_lr=lr,
                    variant=variant,
                    eval_every=250,
                )
            )

        owt_call = run_owt_experiment.spawn(base_lr)

        bs_res = {}
        for name, call in bs_calls.items():
            try:
                bs_res[name] = call.get()
            except Exception as e:
                bs_res[name] = {"error": str(e), "failed": True}
        with open("results/batch_size_results.json", "w") as f:
            json.dump(bs_res, f, indent=2)
        print("Saved results/batch_size_results.json")

        abl_res = {}
        for name, call in abl_calls.items():
            try:
                abl_res[name] = call.get()
            except Exception as e:
                abl_res[name] = {"error": str(e), "failed": True}
        with open("results/ablation_results.json", "w") as f:
            json.dump(abl_res, f, indent=2)
        print("Saved results/ablation_results.json")

        try:
            owt_res = owt_call.get()
        except Exception as e:
            owt_res = {"error": str(e), "failed": True}
        with open("results/owt_results.json", "w") as f:
            json.dump(owt_res, f, indent=2)
        print("Saved results/owt_results.json")
        print("=== ALL GPU EXPERIMENTS COMPLETE ===")
