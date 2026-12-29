# Stanford CS336 (Spring 2026): Language Modeling from Scratch

Complete implementations, official unit-test verifications, cloud GPU experiments (Modal B200 / A100-80GB / A100-40GB / A10G / T4), and full English write-ups for all five mainline assignments of [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/).

> **Note on reproducibility & scope:** All official Stanford `pytest` suites were run unmodified and pass in full (118 tests total across the five assignments, including all 4 CUDA-only Triton FlashAttention-2 tests verified on GPU). Because this is an independent self-study repository, the large-scale GPU experiments were run at scaled-down compute budgets on Modal cloud GPUs (~$26.47 total metered compute, $0.00 billed within Modal Starter free credit) and are reported transparently in each assignment's `writeup.md`.

## Summary of Assignments

| Assignment | Topic | Official `pytest` | Key Implementations | Key Experimental Highlights | Write-up |
| --- | --- | --- | --- | --- | --- |
| [`assignment1/`](./assignment1/) | **Basics** | **46 passed** (2 skipped, 0 failed) | Byte-level BPE tokenizer, RoPE, SwiGLU, RMSNorm, Pre-Norm Transformer LM, AdamW, cosine LR schedule, gradient clipping, checkpointing | TinyStories 10K BPE & OpenWebText 32K BPE; A10G LR sweep (`lr=3e-3` val loss `1.6449`, weight tying `1.6130`); batch-size sweep & 4 architecture ablations; OpenWebText 17M run (`4.5411`) | [`assignment1/writeup.md`](./assignment1/writeup.md) |
| [`assignment2/`](./assignment2/) | **Systems** | **14/14 passed** (10 local + 4 CUDA Triton on Modal T4) | Triton FlashAttention-2 forward & backward, FP32/BF16 benchmarking, Naive/Bucketed DDP, ZeRO/FSDP optimizer-state sharding | A100-80GB BF16 sped up 3.4B `xl` full step **3.78×** (`2855.19 ms` → `755.77 ms`); Triton FA-2 BF16 **3.03×** faster than PyTorch naive at `S=16384, d=64`; 2×A100-80GB NVLink `177.2 GB/s`; BF16 FSDP **3.14×** faster than Naive FP32 DDP (`555.38 ms/step`, `34.15 GiB`); **Dual-B200 8B (`B=2, S=32,768`) full-step optimization: `3,449.86 ms`** (custom Two-Pass Triton FA-2 + Chunked CE + FSDP2 + `torch.compile`, **2.90×** vs. 10s baseline, `766.5 TFLOP/s/GPU`) | [`assignment2/writeup.md`](./assignment2/writeup.md) |
| [`assignment3/`](./assignment3/) | **Scaling** | **11 passed** | IsoFLOPs power-law fitting, compute-optimal model/dataset size scaling predictions, experiment planning | IsoFLOPs scaling curves and optimal parameter/token allocation analysis across compute budgets | [`assignment3/writeup.md`](./assignment3/writeup.md) |
| [`assignment4/`](./assignment4/) | **Data** | **21 passed** | Common Crawl WARC/WET extraction, fastText language/NSFW/toxic/quality filtering, Gopher heuristics, PII masking, exact line & MinHash LSH deduplication | Filtered 173,646 CC docs → 6,973 clean deduplicated docs (`16.55M` tokens vs `91.0M` unfiltered); parallel A100-40GB 162M LM on Paloma C4 100 domains (`50.33M` tokens): filtered led through `33.55M` tokens (`6.0498` vs `6.1793` at `8.39M`), then unfiltered finished ahead (`5.0257` vs `5.0703`) due to `3.04` vs `0.55` epochs | [`assignment4/writeup.md`](./assignment4/writeup.md) |
| [`assignment5/`](./assignment5/) | **Alignment** | **26 passed** | GSM8K prompting evaluation (`vLLM`), GRPO, Constant-norm GRPO, Dr. GRPO, RFT, MaxRL, Off-policy PPO-clip & GSPO, custom Damped-Std GRPO | `OLMo-2-0425-1B` GSM8K prompting (`n=1319`): `question_only` `0.38%`, `r1_zero` `0.08%`, `r1_zero_three_shot` `18.42%`; `r1_zero_three_shot` + GRPO jumped to **`43.55%`** by step 60; `rft` reached **`9.18%`** while preserving reasoning chains (`avg len 41.1`); documented `r1_zero` placeholder shortcutting and `lr=1e-4` `<think>` collapse | [`assignment5/writeup.md`](./assignment5/writeup.md) |

## Highlight Figures

### Assignment 1 — Learning Rate Sweep & Architecture Ablations
| Learning Rate Sweep | Architecture Ablations |
| :---: | :---: |
| ![A1 LR Sweep](./assignment1/results/lr_sweep.png) | ![A1 Ablations](./assignment1/results/ablations.png) |

### Assignment 2 — Triton FlashAttention-2 & Distributed Training (DDP vs. FSDP)
| Triton FlashAttention-2 Benchmark | DDP vs. FSDP Comparison |
| :---: | :---: |
| ![A2 FlashAttention-2](./assignment2/results/flash_attention_benchmark.png) | ![A2 DDP vs FSDP](./assignment2/results/ddp_fsdp_comparison.png) |

**Dual-B200 8B (`B=2, S=32,768`, BF16) Full-Step Optimization Waterfall:**

![A2 Dual-B200 8B Waterfall](./assignment2/results/b200_8b_waterfall.png)

### Assignment 3 — IsoFLOPs Scaling Laws
| IsoFLOPs Profiles | Compute-Optimal Model Size |
| :---: | :---: |
| ![A3 IsoFLOPs Profiles](./assignment3/results/isoflops_profiles.png) | ![A3 Model Size Scaling](./assignment3/results/isoflops_model_size.png) |

### Assignment 4 — Common Crawl Filtering Funnel & Paloma C4 LM Comparison
| Data Filtering Funnel | Filtered vs. Unfiltered LM (Paloma C4) |
| :---: | :---: |
| ![A4 Filtering Funnel](./assignment4/results/filtering_funnel.png) | ![A4 LM Comparison](./assignment4/results/lm_filtered_vs_unfiltered.png) |

### Assignment 5 — GSM8K Prompting Baselines, Prompt Ablation & RL Variants
| Prompt Ablation (`OLMo-2-0425-1B` GRPO) | On-Policy RL Variants |
| :---: | :---: |
| ![A5 Prompt Ablation](./assignment5/results/prompt_ablation.png) | ![A5 RL Variants](./assignment5/results/rl_variants.png) |

## Running the Official Tests

Each assignment is a standalone `uv` project with Stanford's official `tests/` suite:

```bash
cd assignment1 && uv run pytest -v   # 46 passed (2 skipped)
cd ../assignment2 && uv run pytest -v # 10 passed on CPU; 14/14 passed with CUDA GPU
cd ../assignment3 && uv run pytest -v # 11 passed
cd ../assignment4 && uv run pytest -v # 21 passed
cd ../assignment5 && uv run pytest -v # 26 passed
```

## Repository Structure

```text
.
├── assignment1/   # Basics: BPE, Transformer LM, AdamW, TinyStories & OpenWebText experiments
├── assignment2/   # Systems: Triton FlashAttention-2, BF16, DDP, ZeRO/FSDP benchmarks
├── assignment3/   # Scaling: IsoFLOPs power-law fits & compute-optimal scaling analysis
├── assignment4/   # Data: Common Crawl filtering, deduplication & Paloma C4 LM comparison
└── assignment5/   # Alignment: GSM8K prompting, GRPO/Dr. GRPO/RFT/MaxRL/GSPO on OLMo-2-1B
```
