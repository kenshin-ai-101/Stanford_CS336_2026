from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

app = modal.App("cs336-a4-train")
vol = modal.Volume.from_name("cs336-a4-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "numpy<2", "einops", "einx", "jaxtyping", "regex")
    .add_local_dir("cs336_basics", remote_path="/root/cs336_basics")
)

MODEL = {
    "vocab_size": 50257,
    "context_length": 512,
    "d_model": 768,
    "num_layers": 12,
    "num_heads": 12,
    "d_ff": 2048,
    "rope_theta": 10000.0,
}
BATCH = 64
MICRO_BATCH = 16
STEPS = 1536
EVAL_EVERY = 128
LR = 6e-4
# Hard safety limit per run to keep the rerun within its budget.
MAX_SECONDS = 20 * 60
CORPORA = ["unfiltered_english", "filtered_dedup"]


@app.function(image=image, volumes={"/data": vol}, gpu="A100-40GB", timeout=3600, cpu=4, memory=16384)
def train_corpus(name: str) -> dict:
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.optimizer import get_cosine_lr

    assert name in CORPORA
    dev = "cuda"
    ctx = MODEL["context_length"]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    valid = np.fromfile("/data/corpora/paloma_c4_100_domains.bin", dtype=np.uint16)
    n_eval_windows = 512
    vrng = np.random.default_rng(1234)
    starts = vrng.integers(0, len(valid) - ctx - 1, size=n_eval_windows)
    eval_batches = []
    for i in range(0, n_eval_windows, MICRO_BATCH):
        bs = starts[i : i + MICRO_BATCH]
        block = torch.from_numpy(np.stack([valid[s : s + ctx + 1] for s in bs]).astype(np.int64)).to(dev)
        eval_batches.append((block[:, :-1].contiguous(), block[:, 1:].contiguous()))

    data = np.fromfile(f"/data/corpora/{name}.bin", dtype=np.uint16)
    data_len = int(data.size)
    data_gpu = torch.from_numpy(data.astype(np.int32)).to(dev)
    del data
    offsets = torch.arange(ctx + 1, device=dev)

    torch.manual_seed(0)
    np.random.seed(0)
    model = BasicsTransformerLM(**MODEL).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    rng = np.random.default_rng(0)

    def loss_fn(m, x, y):
        logits = m(x)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))

    def compile_loss(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return loss_fn(model, x, y)

    compiled = True
    try:
        fwd = torch.compile(compile_loss, dynamic=False)
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] torch.compile unavailable: {e!r}", flush=True)
        fwd = compile_loss
        compiled = False

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for x, y in eval_batches:
            losses.append(float(fwd(x, y).item()))
        model.train()
        return float(np.mean(losses))

    Path("/data/results").mkdir(exist_ok=True)
    out_path = Path(f"/data/results/lm_training_{name}.json")
    curve = []
    t0 = time.time()
    tokens_seen = 0
    last_loss = None
    status = "running"

    def save(step):
        elapsed = time.time() - t0
        best = min(curve, key=lambda c: c["val_loss"])
        run = {
            "corpus_tokens": data_len,
            "epochs": tokens_seen / data_len,
            "parameters": int(n_params),
            "curve": curve,
            "final_val_loss": curve[-1]["val_loss"],
            "final_val_ppl": curve[-1]["val_ppl"],
            "best_val_loss": best["val_loss"],
            "best_val_ppl": best["val_ppl"],
            "best_step": best["step"],
            "train_seconds": elapsed,
            "tokens_per_second": tokens_seen / elapsed if elapsed else 0.0,
            "final_train_loss": last_loss,
            "tokens_seen": tokens_seen,
            "last_step": step,
            "status": status,
            "compiled": compiled,
        }
        result = {
            "gpu": torch.cuda.get_device_name(0),
            "model_config": MODEL,
            "batch_size": BATCH,
            "micro_batch_size": MICRO_BATCH,
            "steps": STEPS,
            "tokens_per_step": BATCH * ctx,
            "tokens_seen_per_run": BATCH * ctx * STEPS,
            "learning_rate": LR,
            "seed": 0,
            "validation": "Paloma C4 100 domains validation (GPT-2 tokenized)",
            "validation_tokens": int(valid.size),
            "eval_windows": n_eval_windows,
            "runs": {name: run},
        }
        out_path.write_text(json.dumps(result, indent=1))
        vol.commit()
        return result

    model.train()
    accum = BATCH // MICRO_BATCH
    saved = None
    for step in range(STEPS + 1):
        timed_out = time.time() - t0 > MAX_SECONDS
        if step % EVAL_EVERY == 0 or step == STEPS or timed_out:
            vl = evaluate()
            curve.append(
                {
                    "step": step,
                    "tokens": tokens_seen,
                    "val_loss": vl,
                    "val_ppl": math.exp(vl),
                    "elapsed_s": time.time() - t0,
                }
            )
            if step == STEPS:
                status = "completed"
            elif timed_out:
                status = "stopped_time_limit"
            print(
                f"[{name}] step {step} tokens {tokens_seen} val_loss {vl:.4f} "
                f"ppl {math.exp(vl):.2f} t {time.time() - t0:.0f}s",
                flush=True,
            )
            saved = save(step)
        if step == STEPS or timed_out:
            break

        lr = get_cosine_lr(step, LR, LR * 0.1, int(0.03 * STEPS), STEPS)
        for g in opt.param_groups:
            g["lr"] = lr
        bs = torch.from_numpy(rng.integers(0, data_len - ctx - 1, size=BATCH)).to(dev)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for j in range(accum):
            idx = bs[j * MICRO_BATCH : (j + 1) * MICRO_BATCH]
            block = data_gpu[idx[:, None] + offsets[None, :]].long()
            x, y = block[:, :-1].contiguous(), block[:, 1:].contiguous()
            loss = fwd(x, y)
            (loss / accum).backward()
            step_loss = step_loss + loss.detach() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += BATCH * ctx
        if (step + 1) % EVAL_EVERY == 0:
            last_loss = float(step_loss)

    Path("/data/checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"/data/checkpoints/{name}_a100.pt")
    vol.commit()
    return {"name": name, "status": saved["runs"][name]["status"] if saved else status}


@app.local_entrypoint()
def main():
    calls = {name: train_corpus.spawn(name) for name in CORPORA}
    for name, call in calls.items():
        print(name, "call id", call.object_id, flush=True)
    for name, call in calls.items():
        print(json.dumps(call.get()), flush=True)

