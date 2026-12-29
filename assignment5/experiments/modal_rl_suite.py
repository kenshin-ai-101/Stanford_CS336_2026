"""Modal GPU experiment suite for Stanford CS336 Assignment 5 (Alignment — Main PDF).

Uses A10G:2 ($2.20/hr) with Stanford's official cs336_alignment.vllm_utils.VLLMServer
(GPU 1 for vLLM 0.19.1 rollouts, GPU 0 for PyTorch BF16 policy + NCCL weight sync)
and cs336_alignment.grpo / cs336_alignment.drgrpo_grader directly.

Experiments covered (Main PDF only; optional Safety/RLHF supplement skipped):
  1. Prompting baselines (question_only, r1_zero, r1_zero_three_shot) on full GSM8K test (1,319)
  2. Standard on-policy GRPO (r1_zero, lr=1e-5, multi-seed)
  3. Learning rate sweep (3e-6, 1e-5, 3e-5, 1e-4)
  4. Prompt ablation (question_only, r1_zero, r1_zero_three_shot)
  5. On-policy RL variants (GRPO_constant, Dr_GRPO, RFT, MaxRL)
  6. Off-policy GRPO & clipping (naive, noclip, grpo clip, gspo)
  7. Custom estimator: Damped-Std GRPO (advantage_eps=0.25 on GRPO_constant)

Caches HF models/datasets and writes JSON results to Modal Volume 'cs336-a5-data'.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "cs336-a5-rl"
VOL_NAME = "cs336-a5-data"
MODEL_ID = "allenai/OLMo-2-0425-1B"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm==0.19.1",
        "transformers>=4.50.0",
        "datasets>=3.0.0",
        "accelerate>=1.5.0",
        "math-verify[antlr4-13-2]>=0.7.0",
        "pylatexenc>=2.10",
        "sympy>=1.13",
        "xopen>=2.0.2",
        "numpy>=1.26.0",
    )
    .add_local_dir("cs336_alignment", "/root/cs336_alignment")
)


def _extract_gsm8k_answer(answer_str: str) -> str:
    if "####" in answer_str:
        return answer_str.split("####")[-1].strip().replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", answer_str)
    return nums[-1].replace(",", "") if nums else answer_str.strip()


def _load_prompt_template(prompt_name: str) -> str:
    pdir = Path("/root/cs336_alignment/prompts")
    mapping = {
        "question_only": pdir / "question_only.prompt",
        "r1_zero": pdir / "r1_zero.prompt",
        "r1_zero_three_shot": pdir / "r1_zero_three_shot_gsm8k.prompt",
    }
    return mapping[prompt_name].read_text(encoding="utf-8")


def _format_prompt(template: str, question: str) -> str:
    return template.format(question=question)


def _get_reward_fn(prompt_name: str):
    from cs336_alignment.drgrpo_grader import (
        question_only_reward_fn,
        r1_zero_reward_fn,
    )

    return question_only_reward_fn if prompt_name == "question_only" else r1_zero_reward_fn


def _ensure_data_and_model() -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    Path("/vol/hf_cache").mkdir(parents=True, exist_ok=True)
    Path("/vol/gsm8k").mkdir(parents=True, exist_ok=True)
    Path("/vol/results").mkdir(parents=True, exist_ok=True)

    train_path = Path("/vol/gsm8k/train.jsonl")
    test_path = Path("/vol/gsm8k/test.jsonl")

    if not train_path.exists() or not test_path.exists():
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main")
        for split, path in [("train", train_path), ("test", test_path)]:
            with path.open("w", encoding="utf-8") as f:
                for row in ds[split]:
                    f.write(
                        json.dumps(
                            {
                                "question": row["question"],
                                "answer": row["answer"],
                                "gt": _extract_gsm8k_answer(row["answer"]),
                            }
                        )
                        + "\n"
                    )
        vol.commit()

    train_data = [json.loads(line) for line in train_path.read_text().splitlines() if line]
    test_data = [json.loads(line) for line in test_path.read_text().splitlines() if line]
    return train_data, test_data, MODEL_ID


def _make_sampling_params(
    prompt_name: str,
    n: int,
    seed: int,
    max_tokens: int = 512,
    temperature: float = 1.0,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": n,
        "seed": seed,
    }
    if prompt_name != "question_only":
        params["stop"] = ["</answer>"]
        params["include_stop_str_in_output"] = True
    return params


def _evaluate_vllm(
    server,
    examples: list[dict[str, str]],
    prompt_name: str,
    seed: int,
    max_tokens: int = 512,
    save_examples_per_cat: int = 0,
) -> dict[str, Any]:
    template = _load_prompt_template(prompt_name)
    reward_fn = _get_reward_fn(prompt_name)
    prompts = [_format_prompt(template, ex["question"]) for ex in examples]
    sp = _make_sampling_params(prompt_name=prompt_name, n=1, seed=seed, max_tokens=max_tokens)

    t0 = time.time()
    completions = server.generate_completions(prompts=prompts, sampling_params=sp, batch_size=256)
    elapsed = time.time() - t0

    cat1 = cat2 = cat3 = 0
    lengths: list[int] = []
    samples: dict[str, list[dict[str, Any]]] = {"cat1": [], "cat2": [], "cat3": []}

    for ex, comp in zip(examples, completions):
        resp = comp.text
        rlen = len(comp.token_ids)
        lengths.append(rlen)
        scores = reward_fn(resp, ex["gt"])
        fr = float(scores["format_reward"])
        ar = float(scores["answer_reward"])
        if fr >= 0.5 and ar >= 0.5:
            cat1 += 1
            cat_key = "cat1"
        elif fr >= 0.5 and ar < 0.5:
            cat2 += 1
            cat_key = "cat2"
        else:
            cat3 += 1
            cat_key = "cat3"

        if save_examples_per_cat > 0 and len(samples[cat_key]) < save_examples_per_cat:
            samples[cat_key].append(
                {
                    "question": ex["question"],
                    "gt": ex["gt"],
                    "response": resp,
                    "length": rlen,
                    "format_reward": fr,
                    "answer_reward": ar,
                }
            )

    n = len(examples)
    return {
        "n": n,
        "cat1_correct": cat1,
        "cat2_fmt_only": cat2,
        "cat3_unformatted": cat3,
        "accuracy": cat1 / n,
        "format_rate": (cat1 + cat2) / n,
        "avg_response_len": sum(lengths) / max(1, n),
        "eval_seconds": round(elapsed, 2),
        "samples": samples if save_examples_per_cat > 0 else {},
    }


@app.function(
    image=image,
    gpu="A10G:1",
    timeout=1800,
    volumes={"/vol": vol},
)
def run_prompting_baselines(force: bool = True) -> dict[str, Any]:
    """Experiment 1: Zero-shot question_only, zero-shot r1_zero, few-shot r1_zero_three_shot via vLLM."""
    from cs336_alignment.vllm_utils import VLLMServer

    out_path = Path("/vol/results/prompting_baselines_vllm.json")
    if out_path.exists() and not force:
        print("vLLM prompting baselines already cached.", flush=True)
        return json.loads(out_path.read_text())

    _, test_data, model_id = _ensure_data_and_model()
    server = VLLMServer(
        model_id=model_id,
        port=8000,
        gpu=0,
        seed=42,
        gpu_memory_utilization=0.65,
        logging_level="ERROR",
    )
    server.start()
    try:
        results: dict[str, Any] = {"model": model_id, "engine": "vllm-0.19.1", "n_test": len(test_data), "prompts": {}}
        for pname in ["question_only", "r1_zero", "r1_zero_three_shot"]:
            print(f"[Baseline vLLM] Evaluating {pname} on {len(test_data)} examples...", flush=True)
            res = _evaluate_vllm(
                server,
                test_data,
                prompt_name=pname,
                seed=42,
                max_tokens=512,
                save_examples_per_cat=25,
            )
            results["prompts"][pname] = res
            print(
                f"[Baseline vLLM] {pname}: acc={res['accuracy']:.4f} ({res['cat1_correct']}/{res['n']}), "
                f"fmt={res['format_rate']:.4f}, cat2={res['cat2_fmt_only']}, cat3={res['cat3_unformatted']}, "
                f"avg_len={res['avg_response_len']:.1f}, time={res['eval_seconds']}s",
                flush=True,
            )
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        vol.commit()
        return results
    finally:
        server.stop()


@app.function(
    image=image,
    gpu="A10G:2",
    timeout=3600,
    max_containers=4,
    volumes={"/vol": vol},
)
def run_rl_experiment(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one RL experiment using A10G:2 (GPU 0 = policy, GPU 1 = vLLM + NCCL weight sync)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cs336_alignment.grpo import (
        aggregate_loss_across_microbatch,
        compute_group_normalized_rewards,
        compute_policy_gradient_loss,
        compute_rollout_rewards,
        get_response_log_probs,
        tokenize_prompt_and_output,
    )
    from cs336_alignment.vllm_utils import VLLMServer

    run_name = cfg["run_name"]
    out_path = Path(f"/vol/results/{run_name}.json")
    if out_path.exists() and not cfg.get("force", False):
        print(f"[{run_name}] Already completed, loading cached result.", flush=True)
        return json.loads(out_path.read_text())

    seed = int(cfg["seed"])
    prompt_name = cfg.get("prompt_name", "r1_zero")
    lr = float(cfg.get("lr", 1e-5))
    num_steps = int(cfg.get("num_steps", 120))
    rollout_batch_size = int(cfg.get("rollout_batch_size", 256))
    train_batch_size = int(cfg.get("train_batch_size", 256))
    group_size = int(cfg.get("group_size", 8))
    microbatch_size = int(cfg.get("microbatch_size", 4))
    max_tokens = int(cfg.get("max_tokens", 512))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    n_val = int(cfg.get("n_val", 512))
    eval_every = int(cfg.get("eval_every", 20))

    baseline = cfg.get("baseline", "mean")
    advantage_normalizer = cfg.get("advantage_normalizer", "std")
    advantage_eps = float(cfg.get("advantage_eps", 1e-6))
    loss_normalization = cfg.get("loss_normalization", "sequence")
    normalization_constant = cfg.get(
        "normalization_constant",
        train_batch_size * max_tokens if loss_normalization == "constant" else None,
    )
    importance_method = cfg.get("importance_reweighting_method", "none")
    cliprange = cfg.get("cliprange", 0.2 if importance_method in ("grpo", "gspo") else None)
    skip_zero_rft = bool(cfg.get("skip_zero_rft", False))

    assert rollout_batch_size % group_size == 0
    assert rollout_batch_size % train_batch_size == 0
    assert train_batch_size % microbatch_size == 0
    prompts_per_rollout = rollout_batch_size // group_size
    num_train_substeps = rollout_batch_size // train_batch_size
    grad_accum = train_batch_size // microbatch_size

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_data, test_data, model_id = _ensure_data_and_model()
    train_pool = train_data[:6400]
    val_subset = test_data[:n_val]
    template = _load_prompt_template(prompt_name)
    reward_fn = _get_reward_fn(prompt_name)

    policy_device = "cuda:0"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(policy_device)
    model.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
    )

    server = VLLMServer(
        model_id=model_id,
        port=8000,
        gpu=1,
        seed=seed,
        gpu_memory_utilization=0.65,
        logging_level="ERROR",
    )
    server.start()
    try:
        server.init_weight_sync(policy_device)
        t_start = time.time()
        step_logs: list[dict[str, Any]] = []
        val_logs: list[dict[str, Any]] = []
        qualitative_snapshots: list[dict[str, Any]] = []

        # Step 0 validation
        val0 = _evaluate_vllm(
            server,
            val_subset,
            prompt_name=prompt_name,
            seed=seed,
            max_tokens=max_tokens,
            save_examples_per_cat=3,
        )
        val_logs.append(
            {
                "step": 0,
                "accuracy": val0["accuracy"],
                "format_rate": val0["format_rate"],
                "avg_response_len": val0["avg_response_len"],
            }
        )
        qualitative_snapshots.append({"step": 0, "samples": val0["samples"]})
        print(
            f"[{run_name}] step=0 val_acc={val0['accuracy']:.4f} val_fmt={val0['format_rate']:.4f} "
            f"val_len={val0['avg_response_len']:.1f} ({val0['eval_seconds']}s)",
            flush=True,
        )

        diverged = False
        for step in range(1, num_steps + 1):
            step_t0 = time.time()
            batch_examples = random.sample(train_pool, prompts_per_rollout)
            unique_prompts = [_format_prompt(template, ex["question"]) for ex in batch_examples]

            sp = _make_sampling_params(
                prompt_name=prompt_name,
                n=group_size,
                seed=seed * 10000 + step,
                max_tokens=max_tokens,
            )
            completions = server.generate_completions(prompts=unique_prompts, sampling_params=sp)

            repeated_prompts: list[str] = []
            repeated_gts: list[str] = []
            for p, ex in zip(unique_prompts, batch_examples):
                repeated_prompts.extend([p] * group_size)
                repeated_gts.extend([ex["gt"]] * group_size)
            rollout_responses = [c.text for c in completions]
            rollout_lens = [len(c.token_ids) for c in completions]

            raw_rewards, reward_meta = compute_rollout_rewards(
                reward_fn=reward_fn,
                rollout_responses=rollout_responses,
                repeated_ground_truths=repeated_gts,
            )
            advantages, _ = compute_group_normalized_rewards(
                raw_rewards=raw_rewards,
                group_size=group_size,
                baseline=baseline,
                advantage_eps=advantage_eps,
                advantage_normalizer=advantage_normalizer,
            )

            tokenized = tokenize_prompt_and_output(
                prompt_strs=repeated_prompts,
                output_strs=rollout_responses,
                tokenizer=tokenizer,
            )
            all_input_ids = tokenized["input_ids"]
            all_labels = tokenized["labels"]
            all_mask = tokenized["response_mask"]

            # Compute old_log_probs (if off-policy) and token entropy (on first 32 samples for speed)
            model.eval()
            old_lp_chunks: list[torch.Tensor] = []
            ent_sum = 0.0
            ent_tok = 0.0
            with torch.no_grad():
                n_pass = rollout_batch_size if importance_method != "none" else min(32, rollout_batch_size)
                for mb_i in range(0, n_pass, microbatch_size):
                    mb_in = all_input_ids[mb_i : mb_i + microbatch_size].to(policy_device)
                    mb_lb = all_labels[mb_i : mb_i + microbatch_size].to(policy_device)
                    mb_mk = all_mask[mb_i : mb_i + microbatch_size].to(policy_device)
                    want_ent = mb_i < 32
                    out = get_response_log_probs(
                        model=model,
                        input_ids=mb_in,
                        labels=mb_lb,
                        return_token_entropy=want_ent,
                    )
                    if importance_method != "none":
                        old_lp_chunks.append(out["log_probs"].cpu())
                    if want_ent:
                        ent_sum += float((out["token_entropy"] * mb_mk).sum().item())
                        ent_tok += float(mb_mk.sum().item())
            all_old_lp = torch.cat(old_lp_chunks, dim=0) if old_lp_chunks else None
            mean_entropy = ent_sum / max(1.0, ent_tok)

            # Policy gradient updates
            model.train()
            sub_losses: list[float] = []
            sub_gnorms: list[float] = []
            sub_clip_fracs: list[float] = []
            any_update = False

            for sub in range(num_train_substeps):
                s0 = sub * train_batch_size
                s1 = s0 + train_batch_size
                sub_in = all_input_ids[s0:s1]
                sub_lb = all_labels[s0:s1]
                sub_mk = all_mask[s0:s1]
                sub_adv = advantages[s0:s1]
                sub_old = all_old_lp[s0:s1] if all_old_lp is not None else None

                # Fast skip if all advantages in sub-batch are 0 (common in early zero-reward steps)
                if torch.all(sub_adv == 0):
                    sub_losses.append(0.0)
                    sub_gnorms.append(0.0)
                    sub_clip_fracs.append(0.0)
                    continue

                optimizer.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=policy_device, dtype=torch.float32)
                clipped_num = 0.0
                clipped_den = 0.0
                did_backward = False

                for ga in range(grad_accum):
                    g0 = ga * microbatch_size
                    g1 = g0 + microbatch_size
                    mb_adv = sub_adv[g0:g1]

                    if skip_zero_rft:
                        pos_idx = torch.nonzero(mb_adv > 0, as_tuple=False).squeeze(-1)
                        if pos_idx.numel() == 0:
                            continue
                        mb_in = sub_in[g0:g1][pos_idx].to(policy_device)
                        mb_lb = sub_lb[g0:g1][pos_idx].to(policy_device)
                        mb_mk = sub_mk[g0:g1][pos_idx].to(policy_device)
                        mb_adv_gpu = mb_adv[pos_idx].to(policy_device)
                        mb_old_gpu = (
                            sub_old[g0:g1][pos_idx].to(policy_device) if sub_old is not None else None
                        )
                    else:
                        if torch.all(mb_adv == 0):
                            continue
                        mb_in = sub_in[g0:g1].to(policy_device)
                        mb_lb = sub_lb[g0:g1].to(policy_device)
                        mb_mk = sub_mk[g0:g1].to(policy_device)
                        mb_adv_gpu = mb_adv.to(policy_device)
                        mb_old_gpu = sub_old[g0:g1].to(policy_device) if sub_old is not None else None

                    lp_out = get_response_log_probs(
                        model=model,
                        input_ids=mb_in,
                        labels=mb_lb,
                        return_token_entropy=False,
                    )
                    per_tok_loss, loss_meta = compute_policy_gradient_loss(
                        raw_rewards_or_advantages=mb_adv_gpu,
                        policy_log_probs=lp_out["log_probs"],
                        importance_reweighting_method=importance_method,
                        old_log_probs=mb_old_gpu,
                        cliprange=cliprange,
                        response_mask=mb_mk,
                    )
                    if "clipped" in loss_meta:
                        cm = loss_meta["clipped"]
                        if cm.shape == mb_mk.shape:
                            clipped_num += float((cm * mb_mk).sum().item())
                            clipped_den += float(mb_mk.sum().item())
                        else:
                            clipped_num += float(cm.sum().item())
                            clipped_den += float(cm.numel())

                    mb_loss = aggregate_loss_across_microbatch(
                        per_token_policy_gradient_loss=per_tok_loss,
                        mask=mb_mk,
                        loss_normalization=loss_normalization,
                        normalization_constant=normalization_constant,
                    )
                    if loss_normalization == "sequence":
                        scaled_loss = mb_loss * (mb_in.shape[0] / train_batch_size)
                    else:
                        scaled_loss = mb_loss

                    scaled_loss.backward()
                    did_backward = True
                    total_loss = total_loss + scaled_loss.detach().to(torch.float32)

                if did_backward:
                    gnorm = float(
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
                    )
                    if math.isnan(gnorm) or math.isinf(gnorm):
                        diverged = True
                    else:
                        optimizer.step()
                        any_update = True
                    optimizer.zero_grad(set_to_none=True)
                else:
                    gnorm = 0.0

                sub_losses.append(float(total_loss.item()))
                sub_gnorms.append(gnorm)
                sub_clip_fracs.append(clipped_num / max(1.0, clipped_den) if clipped_den > 0 else 0.0)

            if any_update and not diverged:
                server.sync_policy_weights(model)

            step_sec = time.time() - step_t0
            log_entry = {
                "step": step,
                "loss": sum(sub_losses) / max(1, len(sub_losses)),
                "grad_norm": sum(sub_gnorms) / max(1, len(sub_gnorms)),
                "token_entropy": mean_entropy,
                "train_reward": float(reward_meta["mean_reward"]),
                "train_format": float(reward_meta["mean_format_reward"]),
                "train_avg_len": sum(rollout_lens) / max(1, len(rollout_lens)),
                "clip_fraction": sum(sub_clip_fracs) / max(1, len(sub_clip_fracs)),
                "step_seconds": round(step_sec, 2),
            }
            step_logs.append(log_entry)

            if step % eval_every == 0 or step == num_steps or diverged:
                save_n = 3 if step in (num_steps // 2, num_steps) else 0
                vres = _evaluate_vllm(
                    server,
                    val_subset,
                    prompt_name=prompt_name,
                    seed=seed,
                    max_tokens=max_tokens,
                    save_examples_per_cat=save_n,
                )
                val_logs.append(
                    {
                        "step": step,
                        "accuracy": vres["accuracy"],
                        "format_rate": vres["format_rate"],
                        "avg_response_len": vres["avg_response_len"],
                    }
                )
                if save_n > 0:
                    qualitative_snapshots.append({"step": step, "samples": vres["samples"]})
                print(
                    f"[{run_name}] step={step}/{num_steps} loss={log_entry['loss']:.4f} "
                    f"gnorm={log_entry['grad_norm']:.3f} ent={mean_entropy:.3f} "
                    f"tr_rew={log_entry['train_reward']:.3f} val_acc={vres['accuracy']:.4f} "
                    f"val_fmt={vres['format_rate']:.4f} val_len={vres['avg_response_len']:.1f} "
                    f"clip={log_entry['clip_fraction']:.3f} ({step_sec:.1f}s/step)",
                    flush=True,
                )
                if diverged:
                    print(f"[{run_name}] Diverged at step {step}; stopping early.", flush=True)
                    break

        total_sec = time.time() - t_start
        result = {
            "config": cfg,
            "diverged": diverged,
            "total_seconds": round(total_sec, 2),
            "final_val_accuracy": val_logs[-1]["accuracy"],
            "final_val_format_rate": val_logs[-1]["format_rate"],
            "final_val_avg_len": val_logs[-1]["avg_response_len"],
            "step_logs": step_logs,
            "val_logs": val_logs,
            "qualitative_snapshots": qualitative_snapshots,
        }
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        vol.commit()
        print(
            f"[{run_name}] DONE in {total_sec:.1f}s | final_val_acc={result['final_val_accuracy']:.4f}",
            flush=True,
        )
        return result
    finally:
        server.stop()


def build_full_experiment_configs(num_steps: int = 120, n_val: int = 512) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []

    def add(name: str, seed: int, **overrides: Any) -> None:
        base: dict[str, Any] = {
            "run_name": f"{name}_s{seed}",
            "group": name,
            "seed": seed,
            "prompt_name": "r1_zero",
            "lr": 1e-5,
            "num_steps": num_steps,
            "rollout_batch_size": 256,
            "train_batch_size": 256,
            "group_size": 8,
            "microbatch_size": 4,
            "max_tokens": 512,
            "max_grad_norm": 1.0,
            "n_val": n_val,
            "eval_every": 20,
            "baseline": "mean",
            "advantage_normalizer": "std",
            "advantage_eps": 1e-6,
            "loss_normalization": "sequence",
            "importance_reweighting_method": "none",
        }
        base.update(overrides)
        configs.append(base)

    # Exp 2: Standard on-policy GRPO (3 seeds)
    for s in [42, 43, 44]:
        add("grpo_std", s)

    # Exp 3: Learning rate sweep (3e-6, 3e-5, 1e-4; 1e-5 reused from grpo_std)
    for lr_val, tag in [(3e-6, "lr_3e6"), (3e-5, "lr_3e5"), (1e-4, "lr_1e4")]:
        for s in [42, 43]:
            add(tag, s, lr=lr_val)

    # Exp 4: Prompt ablation (question_only, r1_zero_three_shot; r1_zero reused from grpo_std)
    for pname, tag in [("question_only", "prompt_qonly"), ("r1_zero_three_shot", "prompt_3shot")]:
        for s in [42, 43]:
            add(tag, s, prompt_name=pname)

    # Exp 5: On-policy RL variants (GRPO_constant, Dr_GRPO, RFT, MaxRL)
    for s in [42, 43]:
        add("grpo_const", s, loss_normalization="constant")
        add("dr_grpo", s, loss_normalization="constant", advantage_normalizer="none")
        add(
            "rft",
            s,
            loss_normalization="constant",
            advantage_normalizer="none",
            baseline="none",
            skip_zero_rft=True,
        )
        add("maxrl", s, loss_normalization="constant", advantage_normalizer="mean")

    # Exp 6: Off-policy GRPO (train_batch_size=8 -> 32 off-policy updates per rollout batch of 256)
    for method, tag in [
        ("none", "offpolicy_naive"),
        ("noclip", "offpolicy_noclip"),
        ("grpo", "offpolicy_clip"),
        ("gspo", "offpolicy_gspo"),
    ]:
        for s in [42, 43]:
            add(
                tag,
                s,
                train_batch_size=8,
                microbatch_size=4,
                importance_reweighting_method=method,
                cliprange=(3e-4 if method == "gspo" else (0.2 if method == "grpo" else None)),
            )

    # Exp 7: Try your own estimator — Damped-Std GRPO (advantage_eps=0.25 on GRPO_constant)
    for s in [42, 43, 44]:
        add(
            "custom_damped_std",
            s,
            loss_normalization="constant",
            advantage_normalizer="std",
            advantage_eps=0.25,
        )

    return configs



@app.function(
    image=image,
    gpu="A10G:2",
    timeout=3 * 3600,
    volumes={"/vol": vol},
)
def run_rl_sequence(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run several RL configs sequentially in one container so a detached run survives client disconnects."""
    outputs = []
    for cfg in configs:
        print(f"[sequence] starting {cfg['run_name']}", flush=True)
        outputs.append(run_rl_experiment.local(cfg))
    return outputs


@app.local_entrypoint()
def main(stage: str = "pilot", num_steps: int = 120, n_val: int = 512, groups: str = "", seeds: str = "") -> None:
    if stage == "pilot":
        print("=== STAGE 1 (vLLM): Prompting Baselines + Pilot GRPO (seed 42, 120 steps) ===", flush=True)
        base_res = run_prompting_baselines.remote(force=False)
        print("vLLM Baselines summary:", {k: round(v["accuracy"], 4) for k, v in base_res["prompts"].items()})

        pilot_cfg = build_full_experiment_configs(num_steps=num_steps, n_val=n_val)[0]
        pilot_res = run_rl_experiment.remote(pilot_cfg)
        print(
            f"Pilot GRPO done: final_val_acc={pilot_res['final_val_accuracy']:.4f} "
            f"in {pilot_res['total_seconds']:.1f}s"
        )
    elif stage == "full":
        configs = build_full_experiment_configs(num_steps=num_steps, n_val=n_val)
        print(f"=== STAGE 2 (vLLM): Launching {len(configs)} RL runs in parallel (max_containers=4) ===", flush=True)
        results = list(run_rl_experiment.map(configs))
        for r in results:
            print(
                f"  {r['config']['run_name']:28s} | val_acc={r['final_val_accuracy']:.4f} "
                f"| fmt={r['final_val_format_rate']:.4f} | len={r['final_val_avg_len']:.1f} "
                f"| {r['total_seconds']:.1f}s | diverged={r['diverged']}"
            )
    elif stage == "subset":
        wanted = [x.strip() for x in groups.split(",") if x.strip()]
        configs = [c for c in build_full_experiment_configs(num_steps=num_steps, n_val=n_val) if c["group"] in wanted]
        if seeds.strip():
            seed_set = {int(x) for x in seeds.split(",") if x.strip()}
            configs = [c for c in configs if int(c["seed"]) in seed_set]
        print(f"=== SUBSET: {len(configs)} runs: {[c['run_name'] for c in configs]} ===", flush=True)
        results = list(run_rl_experiment.map(configs))
        for r in results:
            print(
                f"  {r['config']['run_name']:28s} | val_acc={r['final_val_accuracy']:.4f} "
                f"| fmt={r['final_val_format_rate']:.4f} | len={r['final_val_avg_len']:.1f} "
                f"| {r['total_seconds']:.1f}s | diverged={r['diverged']}"
            )
    elif stage == "sequence":
        wanted = [x.strip() for x in groups.split(",") if x.strip()]
        configs = [c for c in build_full_experiment_configs(num_steps=num_steps, n_val=n_val) if c["group"] in wanted]
        if seeds.strip():
            seed_set = {int(x) for x in seeds.split(",") if x.strip()}
            configs = [c for c in configs if int(c["seed"]) in seed_set]
        print(f"=== SEQUENCE: {len(configs)} runs: {[c['run_name'] for c in configs]} ===", flush=True)
        results = run_rl_sequence.remote(configs)
        for r in results:
            print(
                f"  {r['config']['run_name']:28s} | val_acc={r['final_val_accuracy']:.4f} "
                f"| fmt={r['final_val_format_rate']:.4f} | len={r['final_val_avg_len']:.1f} "
                f"| {r['total_seconds']:.1f}s | diverged={r['diverged']}"
            )
    else:
        raise ValueError(f"Unknown stage: {stage}")
