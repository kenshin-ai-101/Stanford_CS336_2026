# CS336 Assignment 2: Systems

## 1. Experimental Setup and Compute Cost

All experiments use random weights and random input tokens with the `BasicsTransformerLM` in `cs336-basics`. Unless stated otherwise, single-GPU model benchmarks use a vocabulary of 10,000, batch size 4, and context length 512, as specified in the handout. Timings use synchronized CUDA execution, and memory is the PyTorch allocator's peak allocated memory. The models retain FP32 master parameters in both precision modes; BF16 denotes CUDA autocasting. Default PyTorch FP32 matrix multiplication settings were used, with TF32 matrix multiplication disabled.

Single-GPU runs used an NVIDIA A100-SXM4-80GB (79.3 GiB visible), except the final clean kernel-profiling run, which was assigned an NVIDIA A100 80GB PCIe. Multi-GPU runs used 2× and 4× NVIDIA Tesla T4, 2× NVIDIA A100-SXM4-80GB, and 2× NVIDIA A10G. The environment used PyTorch 2.11.0, CUDA 13.0, and Triton 3.6.0.

The first single-GPU run timed out before completing the attention sweep; its earlier measurements were recovered from its logs. A second run completed the attention and FlashAttention sweeps, but its separate model-benchmark function was stopped before it could exceed its time limit. The supplementary run measured the remaining items, and a short final run collected a clean kernel profile. All interrupted runs are included in the cost below.

| Size | `d_model` | `d_ff` | Layers | Heads | Parameters (M) | FP32 params (GiB) | FP32 params + grads + AdamW (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 768 | 3072 | 12 | 12 | 128.6 | 0.48 | 1.92 |
| medium | 1024 | 4096 | 24 | 16 | 423.2 | 1.58 | 6.31 |
| large | 1280 | 5120 | 36 | 20 | 969.4 | 3.61 | 14.45 |
| xl | 2560 | 10240 | 32 | 32 | 3,406.8 | 12.69 | 50.77 |
| 10B | 4608 | 12288 | 50 | 36 | 12,832.8 | 47.81 | 191.22 |


With SwiGLU feed-forward layers and untied input and output projections, the XL configuration here has 3.407 billion parameters. The 10B configuration requires approximately 191.22 GiB for static FP32 training state and was not run.

Modal charges according to GPU time. The following estimate uses $2.69/hour per A100-80GB, $0.54/hour per T4, and $0.99/hour per A10G.

| Run | Hardware | Function time (s) | GPU-seconds | Estimated GPU cost |
| --- | --- | --- | --- | --- |
| First single-GPU run (timed out; logged measurements recovered) | 1x A100-80GB | 1,500.00 | 1,500.00 | $1.121 |
| Split run: model measurements (stopped; results not saved) | 1x A100-80GB | 801.00 | 801.00 | $0.599 |
| Split run: attention and FlashAttention | 1x A100-80GB | 222.76 | 222.76 | $0.167 |
| Supplementary model and memory measurements | 1x A100-80GB | 383.71 | 383.71 | $0.287 |
| Clean CUDA kernel profiling | 1x A100-80GB | 31.34 | 31.34 | $0.023 |
| All-reduce, 2 GPUs | 2x T4 | 25.43 | 50.86 | $0.008 |
| All-reduce, 4 GPUs | 4x T4 | 31.06 | 124.24 | $0.019 |
| Distributed XL training, initial run | 2x A100-80GB | 216.64 | 433.28 | $0.324 |
| Distributed XL training, isolated rerun | 2x A100-80GB | 263.93 | 527.86 | $0.394 |
| Flattened DDP comparison, medium model | 2x A10G | 21.95 | 43.90 | $0.012 |
| **Total** |  |  | 4,118.95 | $2.952 |


Total recorded GPU time is 68.65 GPU-minutes. Modal's billing report, including container overhead, CPU, and memory, recorded $3.1956 for GPUs and $0.1351 for other resources, totaling $3.33069 for all Assignment 2 applications. This includes $0.01030 for earlier Triton correctness tests. Details are saved in `results/modal_usage.json`. Modal may continue to update billing after a run; no additional GPU jobs were launched while preparing this report.

## 2. Analytical Problems

The calculations in this section are reproduced by `experiments/analytical_solutions.py`, with numerical output in `results/analytical.json`.

### 2.1 Mixed-Precision Accumulation (`mixed_precision_accumulation`)

Each of the four handout snippets adds 0.01 one thousand times; the mathematical result is 10.

| Accumulator | Addend | Result | Absolute error |
| --- | --- | --- | --- |
| FP32 | FP32 | 10.0001335 | 0.0001335 |
| FP16 | FP16 | 9.9531250 | 0.0468750 |
| FP32 | FP16 | 10.0021362 | 0.0021362 |
| FP32 | FP16 explicitly cast to FP32 | 10.0021362 | 0.0021362 |

FP16 has 10 explicit mantissa bits, whereas FP32 has 23. The value 0.01 is not exactly representable in either binary format; in FP16 it is 0.01000213623. The spacing between adjacent FP16 values increases with magnitude and is \(2^{-7}=0.0078125\) between 8 and 16. Repeatedly adding approximately 0.01 therefore introduces substantial rounding error. With an FP32 accumulator, the FP16 increments still differ slightly from 0.01, but the running sum retains much more precision. The last two snippets agree because PyTorch promotes the FP16 addend when adding it to an FP32 tensor. Mixed-precision training consequently uses low precision for compute while retaining FP32 accumulators and master weights.

### 2.2 Autocast Behavior (`benchmarking_mixed_precision` (a), (b))

| Component | FP16 autocast | BF16 autocast |
| --- | --- | --- |
| Model parameters inside autocast | float32 | float32 |
| First feed-forward layer (`fc1`) | float16 | bfloat16 |
| Layer normalization (`ln`) | float32 | float32 |
| Predicted logits | float16 | bfloat16 |
| Cross-entropy loss | float32 | float32 |
| Gradients | float32 | float32 |

Autocast does not change the stored parameter data types. Linear layers cast their operands to the low-precision type for computation, and the backward pass produces gradients matching the FP32 master parameters. Layer normalization computes a mean and a variance; squaring deviations can overflow in FP16, and subtracting the mean can suffer from cancellation. PyTorch therefore runs layer normalization in FP32.

BF16 uses the same 8-bit exponent as FP32, so it avoids most overflow and underflow problems, but it has only 7 explicit mantissa bits, fewer than FP16's 10. Normalization should still accumulate in FP32 under BF16 to preserve accuracy. As an additional check, a random input of shape `4 × 1024` scaled by 1,000 was normalized manually in low precision and with autocast, then compared with FP64. The maximum absolute errors were 3.680813 (manual FP16) versus 0.001051 (FP16 autocast), and 0.019046 (manual BF16) versus 0.008224 (BF16 autocast). The model's RMSNorm likewise upcasts its input to FP32.

### 2.3 Gradient Checkpointing Theory (`gradient_checkpointing` (a))

To minimize activation memory without regard to compute, use nested checkpoints in a balanced binary tree. Split the \(N\) blocks into two halves and wrap each half in a checkpoint; recursively apply the same procedure until each leaf is a single block. Each active level retains only a boundary activation, so the peak activation memory is \(O(\log N)\). Each level recomputes the forward pass of the blocks below it, giving \(O(N\log N)\) total computation.

Code for the balanced scheme:

```python
def run(h, lo, hi):
    if hi - lo == 1:
        return layers[lo](h)
    mid = (lo + hi) // 2
    h = checkpoint(lambda t: run(t, lo, mid), h, use_reentrant=False)
    return checkpoint(lambda t: run(t, mid, hi), h, use_reentrant=False)
```

Counting forward FLOPs as \(F\), backward costs approximately \(2F\). A single, non-nested level of checkpointing adds one forward pass, increasing training compute from \(3F\) to \(4F\), a 33.3% increase.

### 2.4 Optimizer State Sharding and FSDP Accounting

Let \(P\) be the number of parameters and \(R\) the number of devices. This implementation keeps FP32 parameters, FP32 gradients, and two FP32 AdamW moments:

\[
M_{\text{DDP}}=4P+4P+8P=16P.
\]

**`optimizer_state_sharding_accounting` (c).** Our `ShardedOptimizer` assigns whole parameter tensors to ranks using greedy load balancing. With balanced shards,

\[
M_{\text{sharded opt}}=4P+4P+\frac{8P}{R}=(8+8/R)P.
\]

Under the standard mixed-precision ZeRO-1 accounting, there are 2 bytes of low-precision parameters, 2 bytes of low-precision gradients, and 12 bytes of FP32 master weights and Adam moments, giving \(M=4P+12P/R\). Our implementation differs from canonical ZeRO-1 in both memory layout and communication. ZeRO-1 partitions optimizer state into equal-sized shards and typically uses reduce-scatter for gradients followed by all-gather for updated parameters, communicating the same total volume as a normal all-reduce. Our wrapper first performs a full gradient all-reduce through DDP, then broadcasts every updated parameter from its owner. A naive point-to-point broadcast transmits the updated parameters from each owner to every other rank; with an efficient collective broadcast tree the volume is smaller, but it is still an additional communication phase. It also stores full gradients on every rank and can be slightly imbalanced because it does not split individual tensors.

**`fsdp_accounting` (a).** Ignoring temporary all-gather buffers, FSDP shards parameters, gradients, and optimizer states:

\[
M_{\text{FSDP}}=\frac{4P+4P+8P}{R}=\frac{16P}{R},
\qquad
M_{\text{DDP}}-M_{\text{FSDP}}=16P\left(1-\frac{1}{R}\right).
\]

Activations are still stored locally and are not removed by FSDP. Per training step, FSDP performs an all-gather of weights in the forward pass, another all-gather in the backward pass, and a reduce-scatter of gradients. For a weight representation of \(S\) bytes and gradients of \(S_g\) bytes, each rank sends

\[
\frac{R-1}{R}\,(2S+S_g)
\]

bytes, compared with \(2(R-1)S_g/R\) for DDP. When all tensors have the same size, FSDP communication is therefore 1.5 times DDP communication.

| XL configuration | Parameters (GiB) | Gradients (GiB) | AdamW states (GiB) | Total static state (GiB) |
| --- | --- | --- | --- | --- |
| DDP | 12.69 | 12.69 | 25.38 | 50.77 |
| DDP + sharded optimizer, 2 GPUs | 12.69 | 12.69 | 12.69 | 38.07 |
| FSDP, 2 GPUs | 6.35 | 6.35 | 12.69 | 25.38 |

For XL on two GPUs, optimizer sharding saves 12.69 GiB per GPU, or 25% of the static state. FSDP saves 25.38 GiB per GPU, or 50%, excluding temporary gathered weights and activations.

## 3. Single-GPU Benchmarks

### 3.1 End-to-End Timing and BF16 (`benchmarking_script`, `benchmarking_mixed_precision` (c))

`experiments/benchmark_cli.py` accepts command-line arguments for the model hyperparameters, batch size, context length, warm-up count, measurement count, mode (forward only, forward and backward, or full training step), precision, compilation, profiling, and memory snapshots. The Modal experiments are defined in `experiments/modal_single_gpu.py` and `experiments/modal_supplement.py`.

The following measurements use 5 warm-up steps and 10 measured steps. Values are mean ± standard deviation in milliseconds. Backward and optimizer times are differences between the corresponding separately measured modes. Forward-only timing uses `torch.no_grad()`.

| Model | Precision | Forward (ms) | Forward + backward (ms) | Full step (ms) | Backward difference (ms) | Optimizer difference (ms) | Full-step speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | FP32 | 43.78 ± 1.63 | 134.54 ± 0.20 | 146.08 ± 0.16 | 90.76 | 11.54 | 1.00x |
| small | BF16 | 14.27 ± 0.02 | 46.51 ± 0.20 | 58.24 ± 0.08 | 32.24 | 11.73 | 2.51x |
| medium | FP32 | 130.92 ± 0.06 | 406.51 ± 0.16 | 442.63 ± 0.11 | 275.58 | 36.12 | 1.00x |
| medium | BF16 | 39.42 ± 0.05 | 127.13 ± 0.26 | 163.72 ± 0.25 | 87.71 | 36.58 | 2.70x |
| large | FP32 | 274.58 ± 0.48 | 864.99 ± 0.08 | 951.38 ± 0.13 | 590.41 | 86.39 | 1.00x |
| large | BF16 | 72.81 ± 0.36 | 230.49 ± 0.46 | 317.62 ± 0.37 | 157.69 | 87.13 | 3.00x |
| xl | FP32 | 835.52 ± 0.39 | 2568.35 ± 1.85 | 2855.19 ± 0.81 | 1,732.83 | 286.84 | 1.00x |
| xl | BF16 | 144.12 ± 0.22 | 466.93 ± 0.15 | 755.77 ± 0.42 | 322.80 | 288.84 | 3.78x |

| Model | FP32 forward peak (GiB) | BF16 forward peak (GiB) | FP32 full-step peak (GiB) | BF16 full-step peak (GiB) |
| --- | --- | --- | --- | --- |
| small | 0.72 | 0.90 | 5.03 | 4.21 |
| medium | 1.89 | 2.55 | 13.72 | 11.58 |
| large | 4.10 | 5.75 | 27.49 | 23.95 |
| xl | 13.45 | 19.41 | 65.54 | 62.67 |

In FP32, the backward-time difference is 2.07 to 2.15 times the forward time. After warm-up, variability is very small: the largest standard deviation in this table is 1.85 ms. BF16 speeds up the full training step by 2.51x to 3.78x across the model sizes.

BF16 reduces full-step peak memory by storing smaller activations, but it increases inference-forward peak memory. Autocast caches lower-precision copies of weights during the forward pass, adding up to half the FP32 weight size. The persistent master parameters and AdamW states remain FP32.

![Model timing, memory, and gradient checkpointing](results/model_benchmark_fp32_bf16.png)

**Warm-up sensitivity.** Each row below starts with a newly initialized model and measures 10 FP32 forward-and-backward steps. Only the first experiment in this sequence was executed before any other model in the supplementary process.

| Model | Warm-up steps | Mean ± std (ms) | First measured step (ms) |
| --- | --- | --- | --- |
| small | 0 | 157.46 ± 67.05 | 358.59 |
| small | 1 | 135.93 ± 0.87 | 135.72 |
| small | 2 | 135.63 ± 0.30 | 135.18 |
| small | 5 | 135.83 ± 0.42 | 136.32 |
| medium | 0 | 406.15 ± 3.60 | 416.94 |
| medium | 1 | 404.61 ± 0.11 | 404.58 |
| medium | 2 | 404.58 ± 0.18 | 404.83 |
| medium | 5 | 404.76 ± 0.19 | 404.70 |

Without warm-up, the first small-model measurement took 358.59 ms, raising the mean to 157.46 ms with a standard deviation of 67.05 ms. Initial execution includes CUDA context and library initialization, kernel selection, memory allocation, and lazy initialization associated with a new model. One or two warm-up steps remove the largest initialization cost, but later iterations can still change through allocator reuse, cache behavior, and GPU clock changes. Five warm-up steps provide a more reliable basis for steady-state measurement.

### 3.2 CUDA Kernel Profiling (`nsys_profile`)

Nsight Systems was not installed in the Debian slim image used for these runs. `experiments/modal_clean_profile.py` instead uses `torch.profiler` with CUDA activity tracking. Only CUDA kernels and memory operations are counted; projected profiler annotation ranges are excluded. Each profile covers one FP32 execution after warm-up. Kernel categories are assigned by kernel name. The model's softmax is implemented as separate maximum, subtraction, exponential, summation, and division operations, so much of its time appears under elementwise and reduction kernels rather than under a fused softmax kernel.

| Model | Context | Mode | Wall time (ms) | CUDA time (ms) | Matmul (%) | Softmax / norm / reduction (%) | Other elementwise (%) | Memory movement (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | 256 | Forward | 27.81 | 20.29 | 82.1 | 2.4 | 13.2 | 2.4 |
| small | 256 | Full step | 133.26 | 73.95 | 66.5 | 1.8 | 27.5 | 4.2 |
| small | 512 | Forward | 44.28 | 42.80 | 77.7 | 3.2 | 17.3 | 1.8 |
| small | 512 | Full step | 150.91 | 143.92 | 69.1 | 2.3 | 25.9 | 2.7 |
| small | 2048 | Forward | 262.35 | 260.73 | 64.4 | 4.6 | 30.1 | 0.9 |
| small | 2048 | Full step | 847.59 | 840.32 | 62.1 | 3.1 | 33.7 | 1.1 |
| xl | 256 | Forward | 419.21 | 416.10 | 93.7 | 0.8 | 4.9 | 0.6 |
| xl | 256 | Full step | 1,624.23 | 1,611.82 | 73.5 | 0.5 | 22.9 | 3.1 |
| xl | 512 | Forward | 859.24 | 854.78 | 91.8 | 0.9 | 6.6 | 0.6 |
| xl | 512 | Full step | 2,948.52 | 2,933.22 | 80.7 | 0.6 | 16.7 | 2.0 |

The sum of GPU event durations can be lower than wall time when the GPU waits for CPU kernel launches or profiler overhead. For example, the small model at context 256 took 133.26 ms of wall time for a full step but recorded 73.95 ms of CUDA activity. Larger workloads generally keep the GPU busier.

| Model | Context | Mode | Most expensive CUDA kernel | Calls | CUDA time (ms) | Share (%) |
| --- | --- | --- | --- | --- | --- | --- |
| small | 256 | Forward | `ampere_sgemm_32x128_tn` | 60 | 7.592 | 37.4 |
| small | 256 | Full step | `ampere_sgemm_64x32_sliced1x4_nt` | 72 | 10.708 | 14.5 |
| small | 512 | Forward | `ampere_sgemm_128x32_tn` | 24 | 13.732 | 32.1 |
| small | 512 | Full step | `ampere_sgemm_64x32_sliced1x4_nt` | 72 | 21.137 | 14.7 |
| small | 2048 | Forward | `ampere_sgemm_128x64_tn` | 25 | 57.267 | 22.0 |
| small | 2048 | Full step | `ampere_sgemm_128x128_nt` | 36 | 97.020 | 11.5 |
| xl | 256 | Forward | `ampere_sgemm_128x64_tn` | 225 | 381.998 | 91.8 |
| xl | 256 | Full step | `ampere_sgemm_128x64_tn` | 225 | 380.811 | 23.6 |
| xl | 512 | Forward | `ampere_sgemm_128x64_tn` | 225 | 758.283 | 88.7 |
| xl | 512 | Full step | `ampere_sgemm_128x64_tn` | 225 | 758.786 | 25.9 |

For the forward pass, the following table isolates operators inside the self-attention module. The softmax column sums its maximum, subtraction, exponential, sum, and division operators; the rotary embedding can also contribute a small number of subtractions.

| Model | Context | Attention matrix products (ms) | Decomposed softmax (ms) | Softmax / attention matmul (%) | Masking (ms) |
| --- | --- | --- | --- | --- | --- |
| small | 256 | 5.132 | 1.091 | 21.3 | 0.194 |
| small | 512 | 11.225 | 4.488 | 40.0 | 0.892 |
| small | 2048 | 83.317 | 62.735 | 75.3 | 14.541 |
| xl | 256 | 104.491 | 8.545 | 8.2 | 1.596 |
| xl | 512 | 216.190 | 30.263 | 14.0 | 6.104 |

At context 512, profiled forward CUDA time was 42.80 ms for small and 854.78 ms for XL, close to the uninstrumented Python timings of 43.78 ms and 835.52 ms. The profiling run used an A100 PCIe GPU, while the end-to-end benchmark used A100 SXM4, so exact agreement is not expected. Matrix multiplication kernels dominate both forward-only and full training profiles. Other notable work consists of elementwise arithmetic, reductions and normalization, masking, concatenation and copies from rotary embeddings and attention layout changes, cross-entropy, and AdamW updates.

Attention computes `4 B H S² d_head` matrix-multiplication FLOPs in the forward pass: two matrix multiplications, each costing two FLOPs per multiply-add. Softmax performs only a small constant number of operations, on the order of `5 B H S²`. For XL, `d_head=80`, so attention matrix multiplication performs roughly \(320/5=64\) times as many FLOPs as softmax. The runtime difference is much smaller because the unfused softmax repeatedly reads and writes the full score matrix in GPU memory, making it memory-bandwidth-bound.

Across the profiled configurations, the fraction of CUDA time spent in matrix multiplications decreases when moving from inference to a full training step. For XL at context 512, it falls from 91.8% to 80.7%, while other elementwise operations rise from 6.6% to 16.7%, because backward and AdamW add gradient, activation, normalization, and optimizer kernels. For the small model, the top kernel differs between the forward-only and full-step profiles; for XL, the same matrix multiplication kernel takes the most time in both.

The profiler configurations cover context lengths 256, 512, and 2048 for small, and 256 and 512 for XL. Context 2048 completed an XL inference forward pass in the separate memory sweep, but an uncheckpointed XL training step at that length ran out of memory.

### 3.3 Memory Profiling (`memory_profiling`)

#### Peak memory across context lengths

The XL model was measured with batch size 4. OOM indicates that the configuration exceeded the memory of the 80 GB A100.

| Context | FP32 forward (GiB) | FP32 full step (GiB) | BF16 forward (GiB) | BF16 full step (GiB) |
| --- | --- | --- | --- | --- |
| 128 | 12.92 | 51.42 | 19.15 | 51.41 |
| 256 | 13.02 | 51.43 | 19.17 | 52.08 |
| 512 | 13.45 | 65.54 | 19.41 | 62.67 |
| 1024 | 15.07 | OOM | 20.64 | OOM |
| 2048 | 21.31 | OOM | 25.36 | OOM |

Forward-only execution completed at every tested context length. Full training completed at context lengths 128, 256, and 512, but ran out of memory at 1024 and 2048 in both precisions without gradient checkpointing. BF16 increases inference memory because autocast keeps converted copies of the FP32 weights: at context 512, forward memory rises from 13.45 to 19.41 GiB. During training at context 512, BF16 reduces peak memory from 65.54 to 62.67 GiB. At context 128 the training peaks are almost identical, because static FP32 parameters, gradients, and optimizer states dominate memory.

#### Residual-stream size

For XL, one FP32 residual-stream tensor at the default context length contains:

```text
4 (batch) × 512 (tokens) × 2560 (hidden dimension) × 4 bytes / 1024² = 20 MiB
```

At context 128 it is 5 MiB, and at context 2048 it is 80 MiB. Each attention score or probability tensor has shape 4 × 32 × S × S, so its FP32 size is 4 × 32 × S² × 4 / 1024² MiB: 8 MiB at S=128, 128 MiB at S=512, and 2048 MiB at S=2048.

#### Memory timelines

![Sampled memory timeline for XL inference and training](results/memory_timeline.png)

These two panels show allocated memory sampled at selected layer boundaries with BF16 and context 512. They are not screenshots from PyTorch's `memory_viz` tool.

| Stage | Inference allocated memory (GiB) | Training allocated memory (GiB) |
| --- | --- | --- |
| Initialization | 13.38 | 13.38 |
| Forward, after layer 1 | 13.61 | 14.14 |
| Forward, after layer 8 | 15.00 | 19.36 |
| Forward, after layer 16 | 16.56 | 25.32 |
| Forward, after layer 24 | 18.12 | 31.28 |
| Forward, after layer 32 | 19.69 | 37.24 |
| Forward completed | 13.38 | 37.36 |
| Loss completed | — | 37.51 |
| Backward, after layer 32 | — | 37.04 |
| Backward, after layer 24 | — | 34.20 |
| Backward, after layer 16 | — | 31.37 |
| Backward, after layer 8 | — | 28.53 |
| Backward, after layer 1 | — | 26.05 |
| Backward completed | — | 26.11 |
| Optimizer step completed | — | 51.49 |
| Gradients cleared | — | 38.80 |

During inference, intermediate activations are released within each layer. The sampled inference memory nevertheless rises during the forward pass because the BF16 autocast cache retains converted weights; after the forward pass returns, memory drops back to 13.38 GiB. In training, memory grows steadily as layers save activations, from 13.38 GiB at initialization to 37.51 GiB after the loss. Backward releases those activations while creating gradients, ending at 26.11 GiB. The first AdamW step creates the optimizer moments and raises allocated memory to 51.49 GiB; clearing the gradients brings it down to 38.80 GiB.

#### Largest allocations and residuals of one block

An allocation trace was recorded for one XL FP32 Transformer block at context 512. The largest individual allocations were **128 MiB**, originating from attention score computation (`model.py` line 427), causal masking (line 430), and subtraction, exponentiation, and division inside softmax. Each of these corresponds to a 4 × 32 × 512 × 512 FP32 tensor. The next largest were 80 MiB feed-forward tensors (4 × 512 × 10240 FP32 values).

The same block saved **1,257.17 MiB** of unique storage for backward, excluding parameters, as measured with saved-tensor hooks. The net increase in allocated memory across the separately traced forward pass of that block was 857.02 MiB, which measures the difference in live allocations rather than the sum of saved storage. These two measurements were collected in separate passes and are not interchangeable.

| Source location | Operation | Saved storage (MiB) | Share (%) |
| --- | --- | --- | --- |
| `model.py:forward:39` | Linear layer: saved input to the projection | 540.00 | 43.0 |
| `model.py:silu:532` | SiLU activation | 160.00 | 12.7 |
| `model.py:forward:399` | Gated feed-forward multiplication and projections | 160.00 | 12.7 |
| `model.py:scaled_dot_product_attention:434` | Multiplication of attention probabilities by values | 148.00 | 11.8 |
| `nn_utils.py:softmax:6` | Softmax exponential | 128.00 | 10.2 |

These five locations account for 90.4% of the saved storage. Backward frees the saved activations and allocates **400.02 MiB** of gradients for this block, equal to its 400.02 MiB of FP32 parameters. At context 2048, the attention matrices alone grow 16-fold relative to context 512, which explains why uncheckpointed XL training runs out of memory.

### 3.4 Gradient Checkpointing Measurements (`gradient_checkpointing` (b))

With a single level of checkpointing, divide the N=32 XL blocks into groups of k blocks. The forward pass stores N/k boundary activations, and backward recomputes k blocks at a time. If a boundary activation costs A bytes and all internal residuals of one block cost R bytes, peak activation memory is approximately

\[
M(k)\approx \frac{N}{k}A+kR.
\]

The model above treats the checkpointed residuals as materializing all k blocks in a group at once. Its continuous optimum is k = sqrt(N A / R). At context 2048, one FP32 boundary activation is 80 MiB, whereas the handout reports 3,651.31 MiB of saved tensors for a single XL block. Thus R is much larger than A, and the smallest group size, k=1, is expected to use the least memory. Recomputation costs one additional forward pass regardless of k.

Non-reentrant checkpoints were applied to groups of consecutive transformer blocks. The XL measurements at context 2048, the setting specified in the handout, are shown together with shorter-context comparisons.

Each entry is the mean full-step time / peak allocated memory.

| Blocks per checkpoint | XL BF16, context 512 | XL BF16, context 1024 | XL BF16, context 2048 | Medium FP32, context 1024 |
| --- | --- | --- | --- | --- |
| No checkpoint | 760.2 ms / 63.83 GiB | OOM | OOM | 950.4 ms / 30.08 GiB |
| 1 | 890.3 ms / 52.84 GiB | 1651.1 ms / 67.07 GiB | OOM | 1192.3 ms / 9.20 GiB |
| 2 | 897.4 ms / 53.20 GiB | 1664.9 ms / 68.23 GiB | OOM | 1215.6 ms / 10.10 GiB |
| 4 | 898.8 ms / 53.90 GiB | 1671.0 ms / 70.78 GiB | OOM | 1227.7 ms / 11.92 GiB |
| 6 | 898.6 ms / 54.61 GiB | 1672.7 ms / 73.35 GiB | OOM | 1231.3 ms / 13.73 GiB |
| 8 | 899.8 ms / 55.32 GiB | 1674.3 ms / 75.90 GiB | OOM | 1242.4 ms / 15.55 GiB |
| 16 | 952.2 ms / 58.16 GiB | OOM | OOM | 1236.1 ms / 22.81 GiB |

At the requested XL context length of 2048, all tested configurations ran out of memory, including k=1, 2, 4, 6, 8, and 16. Therefore, this experiment cannot confirm an optimal checkpoint size at that exact setting. At context 1024, XL BF16 training is out of memory without checkpointing but fits with k=1, using 67.07 GiB. The adjacent tested sizes k=2 and k=4 use 68.23 and 70.78 GiB, respectively, and k=16 runs out of memory.

At context 512, XL BF16 checkpointing with k=1 reduces peak memory from 63.83 to 52.84 GiB (17.2%), while increasing step time from 760.2 to 890.3 ms (17.1%). For the medium FP32 model at context 1024, k=1 reduces memory from 30.08 to 9.20 GiB (69.4%), and step time increases from 950.4 to 1192.3 ms. In every measured series, k=1 had the lowest peak memory. Smaller fractions of XL's total memory are saved because its static training state already requires 50.77 GiB.

### 3.5 PyTorch Attention and Compilation (`pytorch_attention`, `torch_compile`)

Single-head, non-causal attention was benchmarked in FP32 with batch size 8 for every combination of d ∈ {16, 32, 64, 128} and sequence lengths {256, 1024, 4096, 8192, 16384}. Each configuration used three warm-up iterations, followed by 30 measurements for sequences up to 4096 and 15 for longer sequences, rather than the handout's 100, to reduce GPU cost. Memory is the allocated memory immediately before backward.

| d | Sequence | Eager forward (ms) | Eager backward (ms) | Compiled forward (ms) | Compiled backward (ms) | Eager memory before backward (GiB) | Compiled memory before backward (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 256 | 0.132 | 0.294 | 0.168 | 0.341 | 0.018 | 0.018 |
| 16 | 1024 | 0.412 | 1.005 | 0.437 | 0.967 | 0.050 | 0.050 |
| 16 | 4096 | 4.067 | 9.808 | 3.845 | 8.927 | 0.526 | 0.526 |
| 16 | 8192 | 15.042 | 34.056 | 14.505 | 30.847 | 2.035 | 2.035 |
| 16 | 16384 | 56.766 | 139.730 | 53.735 | 117.449 | 8.055 | 8.055 |
| 32 | 256 | 0.116 | 0.252 | 0.193 | 0.354 | 0.019 | 0.019 |
| 32 | 1024 | 0.415 | 1.027 | 0.473 | 1.001 | 0.052 | 0.052 |
| 32 | 4096 | 4.431 | 10.282 | 4.493 | 9.291 | 0.535 | 0.535 |
| 32 | 8192 | 15.945 | 34.961 | 15.776 | 31.857 | 2.055 | 2.055 |
| 32 | 16384 | 60.420 | 143.270 | 57.372 | 117.228 | 8.094 | 8.094 |
| 64 | 256 | 0.117 | 0.256 | 0.204 | 0.343 | 0.020 | 0.020 |
| 64 | 1024 | 0.384 | 0.892 | 0.507 | 0.934 | 0.057 | 0.057 |
| 64 | 4096 | 4.717 | 10.462 | 4.326 | 9.051 | 0.555 | 0.555 |
| 64 | 8192 | 17.734 | 36.760 | 15.180 | 30.915 | 2.094 | 2.094 |
| 64 | 16384 | 67.731 | 150.563 | 64.713 | 124.773 | 8.172 | 8.172 |
| 128 | 256 | 0.122 | 0.275 | 0.206 | 0.331 | 0.023 | 0.023 |
| 128 | 1024 | 0.445 | 0.972 | 0.552 | 0.969 | 0.067 | 0.067 |
| 128 | 4096 | 5.612 | 11.411 | 5.234 | 9.992 | 0.594 | 0.594 |
| 128 | 8192 | 21.172 | 40.253 | 18.659 | 34.454 | 2.172 | 2.172 |
| 128 | 16384 | 81.312 | 164.262 | 78.378 | 138.464 | 8.328 | 8.328 |

**None of the 20 configurations ran out of memory**, either eager or compiled, on the 80 GB A100. The largest tested configuration, d=128 and S=16384, used 8.3284 GiB before backward. One FP32 attention matrix uses 4 × B × S² bytes:

- S=4096: 4 × 8 × 4096² / 2³⁰ = 0.5 GiB.
- S=16384: 4 × 8 × 16384² / 2³⁰ = 8 GiB.
- S=32768 (not run): 4 × 8 × 32768² / 2³⁰ = 32 GiB.

Standard PyTorch softmax saves the probability matrix, while the matrix multiplications save Q, K, V, and the probability matrix. Each of Q, K, and V has 4 × B × S × d bytes. The quadratic attention matrix therefore dominates: quadrupling the sequence length increases it 16-fold. At the next power of two, S=32768, a single probability matrix would need 32 GiB, leaving little room for backward temporaries of similar size on an 80 GB GPU; this is an analytical estimate, not a measured OOM. FlashAttention avoids storing this matrix by saving only Q, K, V, the output, and one log-sum-exp value per query row, reducing saved attention storage to O(B S d).

Compilation is slower for very short sequences because launch overhead dominates. At S=16384 and d=128, compilation reduces the forward time from 81.31 to 78.38 ms and the backward time from 164.26 to 138.46 ms. It fuses elementwise operations and softmax but still retains the quadratic probability matrix.

**Full-model compilation.** The small and medium Transformer models were compiled entirely with `torch.compile` and run with BF16 at context 512. The first call includes compilation time; steady-state values exclude it.

| Model | Mode | Eager (ms) | Compiled (ms) | Speedup | Eager peak (GiB) | Compiled peak (GiB) | Compiled first call (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | Forward | 14.37 ± 0.02 | 6.07 ± 0.47 | 2.37x | 2.03 | 1.69 | 15.91 |
| small | Full training step | 62.00 ± 1.02 | 32.24 ± 0.24 | 1.92x | 5.35 | 4.53 | 32.04 |
| medium | Forward | 39.52 ± 0.06 | 17.16 ± 0.06 | 2.30x | 3.69 | 2.80 | 26.50 |
| medium | Full training step | 165.10 ± 0.50 | 96.24 ± 0.13 | 1.72x | 12.72 | 10.55 | 63.82 |

Compiling the whole small model reduces forward time from 14.37 to 6.07 ms and full-step time from 62.00 to 32.24 ms. For the medium model, the corresponding full-step times are 165.10 and 96.24 ms. Compilation also lowers peak memory in all four comparisons. The initial compilation takes tens of seconds, so it is beneficial when many subsequent steps reuse the same shapes.

### 3.6 FlashAttention-2 (`flash_forward`, `flash_backward`, `flash_benchmarking`)

`cs336_systems/flash_attention.py` contains a tiled PyTorch implementation and a Triton implementation. Both save L, Q, K, V, and O for backward and recompute attention probabilities using P = exp(S − L). The Triton kernel assigns one program to each query tile and batch element and iterates over key and value tiles.

The benchmark uses `triton.testing.do_bench` with batch size 1 and causal masking, in BF16 and FP32. To stay within the approved compute budget, it ran on an A100-80GB instead of the handout's B200, and covered sequence lengths 128 through 16384 instead of extending to 65536. All four embedding dimensions, 16, 32, 64, and 128, were tested. The pure PyTorch tiled implementation was run only up to sequence length 1024 because its Python loop over tiles is slow; longer lengths were skipped and are not counted as out-of-memory errors. The separate forward, backward, and end-to-end timings are independent measurements, so forward plus backward need not exactly equal the end-to-end value.

**BF16, causal attention latencies**

| d | Sequence | PyTorch forward (ms) | Triton forward (ms) | PyTorch backward (ms) | Triton backward (ms) | PyTorch end-to-end (ms) | Triton end-to-end (ms) | End-to-end speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 128 | 0.0354 | 0.0095 | 0.0863 | 0.0733 | 0.2207 | 0.1225 | 1.80x |
| 16 | 256 | 0.0436 | 0.0120 | 0.0935 | 0.0618 | 0.2166 | 0.1214 | 1.78x |
| 16 | 512 | 0.0422 | 0.0169 | 0.0791 | 0.0524 | 0.2152 | 0.1273 | 1.69x |
| 16 | 1024 | 0.0582 | 0.0256 | 0.0760 | 0.0679 | 0.2175 | 0.1193 | 1.82x |
| 16 | 2048 | 0.1132 | 0.0442 | 0.1268 | 0.1064 | 0.2393 | 0.1446 | 1.65x |
| 16 | 4096 | 0.4628 | 0.1006 | 0.4680 | 0.2883 | 0.9117 | 0.3828 | 2.38x |
| 16 | 8192 | 1.7853 | 0.2064 | 1.4905 | 0.6210 | 3.2236 | 0.8219 | 3.92x |
| 16 | 16384 | 5.2879 | 0.4803 | 5.3729 | 1.7276 | 10.3967 | 2.2018 | 4.72x |
| 32 | 128 | 0.0348 | 0.0092 | 0.0750 | 0.0484 | 0.2203 | 0.1164 | 1.89x |
| 32 | 256 | 0.0427 | 0.0109 | 0.0808 | 0.0583 | 0.2155 | 0.1222 | 1.76x |
| 32 | 512 | 0.0419 | 0.0150 | 0.0791 | 0.0662 | 0.2216 | 0.1211 | 1.83x |
| 32 | 1024 | 0.0581 | 0.0220 | 0.0988 | 0.0755 | 0.2511 | 0.1290 | 1.95x |
| 32 | 2048 | 0.1135 | 0.0359 | 0.1092 | 0.1094 | 0.2363 | 0.1419 | 1.67x |
| 32 | 4096 | 0.4611 | 0.0788 | 0.4272 | 0.3426 | 0.8763 | 0.4157 | 2.11x |
| 32 | 8192 | 1.7882 | 0.2315 | 1.4438 | 0.8839 | 3.2000 | 1.1102 | 2.88x |
| 32 | 16384 | 5.7364 | 0.5107 | 5.3873 | 2.2455 | 11.0817 | 2.7498 | 4.03x |
| 64 | 128 | 0.0353 | 0.0127 | 0.2509 | 0.0484 | 0.3414 | 0.1140 | 2.99x |
| 64 | 256 | 0.0439 | 0.0141 | 0.0726 | 0.0519 | 0.2165 | 0.1456 | 1.49x |
| 64 | 512 | 0.0425 | 0.0199 | 0.0778 | 0.0546 | 0.2282 | 0.1364 | 1.67x |
| 64 | 1024 | 0.0588 | 0.0312 | 0.0712 | 0.0776 | 0.2319 | 0.1231 | 1.88x |
| 64 | 2048 | 0.1159 | 0.0543 | 0.1148 | 0.1257 | 0.2259 | 0.1748 | 1.29x |
| 64 | 4096 | 0.4739 | 0.1227 | 0.4443 | 0.3732 | 0.9044 | 0.4901 | 1.85x |
| 64 | 8192 | 1.8303 | 0.2886 | 1.4834 | 0.8589 | 3.2932 | 1.1414 | 2.89x |
| 64 | 16384 | 5.4738 | 1.0154 | 5.4482 | 2.4990 | 10.5871 | 3.4972 | 3.03x |
| 128 | 128 | 0.0341 | 0.0143 | 0.0852 | 0.0724 | 0.2272 | 0.1296 | 1.75x |
| 128 | 256 | 0.0437 | 0.0202 | 0.0859 | 0.0748 | 0.2584 | 0.1285 | 2.01x |
| 128 | 512 | 0.0437 | 0.0312 | 0.0793 | 0.0723 | 0.2173 | 0.1265 | 1.72x |
| 128 | 1024 | 0.0607 | 0.0548 | 0.1051 | 0.1048 | 0.2177 | 0.1542 | 1.41x |
| 128 | 2048 | 0.1219 | 0.1023 | 0.1232 | 0.1768 | 0.2387 | 0.2739 | 0.87x |
| 128 | 4096 | 0.4309 | 0.2930 | 0.4494 | 0.6009 | 0.8634 | 0.8884 | 0.97x |
| 128 | 8192 | 1.8871 | 0.6901 | 1.5736 | 1.6465 | 3.4509 | 2.3306 | 1.48x |
| 128 | 16384 | 6.0698 | 2.0054 | 5.7958 | 4.5892 | 11.8374 | 6.5843 | 1.80x |

**FP32, causal attention latencies**

| d | Sequence | PyTorch forward (ms) | Triton forward (ms) | PyTorch backward (ms) | Triton backward (ms) | PyTorch end-to-end (ms) | Triton end-to-end (ms) | End-to-end speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 128 | 0.0383 | 0.0093 | 0.0933 | 0.0621 | 0.2383 | 0.1215 | 1.96x |
| 16 | 256 | 0.0511 | 0.0126 | 0.0959 | 0.0408 | 0.2086 | 0.1001 | 2.08x |
| 16 | 512 | 0.0521 | 0.0155 | 0.0783 | 0.0686 | 0.2561 | 0.1072 | 2.39x |
| 16 | 1024 | 0.0707 | 0.0222 | 0.0921 | 0.1866 | 0.2473 | 0.1108 | 2.23x |
| 16 | 2048 | 0.1645 | 0.0379 | 0.2209 | 0.1732 | 0.3761 | 0.2056 | 1.83x |
| 16 | 4096 | 0.6050 | 0.0835 | 0.8533 | 0.4563 | 1.5342 | 0.5332 | 2.88x |
| 16 | 8192 | 2.5678 | 0.2111 | 3.2929 | 0.8945 | 5.8516 | 1.0993 | 5.32x |
| 16 | 16384 | 8.3610 | 0.5765 | 11.9675 | 3.0515 | 20.3366 | 3.4532 | 5.89x |
| 32 | 128 | 0.0385 | 0.0105 | 0.0765 | 0.0382 | 0.2085 | 0.1173 | 1.78x |
| 32 | 256 | 0.0511 | 0.0153 | 0.0841 | 0.0470 | 0.2259 | 0.1004 | 2.25x |
| 32 | 512 | 0.0557 | 0.0194 | 0.0828 | 0.0648 | 0.2166 | 0.1171 | 1.85x |
| 32 | 1024 | 0.0733 | 0.0298 | 0.0976 | 0.1109 | 0.2281 | 0.1296 | 1.76x |
| 32 | 2048 | 0.1666 | 0.0529 | 0.2259 | 0.2032 | 0.3845 | 0.2359 | 1.63x |
| 32 | 4096 | 0.6304 | 0.1171 | 0.8287 | 0.6199 | 1.4895 | 0.7438 | 2.00x |
| 32 | 8192 | 2.6974 | 0.3143 | 3.2527 | 1.4730 | 5.9428 | 1.7799 | 3.34x |
| 32 | 16384 | 9.1955 | 0.7747 | 12.5532 | 4.3650 | 21.2726 | 5.1261 | 4.15x |
| 64 | 128 | 0.0399 | 0.0154 | 0.0801 | 0.0406 | 0.2283 | 0.1037 | 2.20x |
| 64 | 256 | 0.0521 | 0.0182 | 0.0897 | 0.0603 | 0.2384 | 0.1151 | 2.07x |
| 64 | 512 | 0.0580 | 0.0246 | 0.0934 | 0.0808 | 0.2446 | 0.1136 | 2.15x |
| 64 | 1024 | 0.0836 | 0.0396 | 0.1155 | 0.1279 | 0.2574 | 0.1535 | 1.68x |
| 64 | 2048 | 0.1970 | 0.0706 | 0.2787 | 0.2358 | 0.4728 | 0.2833 | 1.67x |
| 64 | 4096 | 0.8423 | 0.1623 | 1.1946 | 0.7703 | 2.0256 | 0.9245 | 2.19x |
| 64 | 8192 | 3.2620 | 0.4099 | 4.6333 | 1.7088 | 7.6872 | 2.1093 | 3.64x |
| 64 | 16384 | 10.8073 | 1.2765 | 16.3758 | 5.7190 | 27.1667 | 6.9658 | 3.90x |
| 128 | 128 | 0.0419 | 0.0173 | 0.0688 | 0.0545 | 0.2272 | 0.1006 | 2.26x |
| 128 | 256 | 0.0558 | 0.0254 | 0.0910 | 0.0663 | 0.2319 | 0.1107 | 2.09x |
| 128 | 512 | 0.0640 | 0.0414 | 0.0935 | 0.1070 | 0.2297 | 0.1391 | 1.65x |
| 128 | 1024 | 0.1085 | 0.0733 | 0.1554 | 0.1940 | 0.2597 | 0.2526 | 1.03x |
| 128 | 2048 | 0.2544 | 0.1377 | 0.4382 | 0.3689 | 0.6888 | 0.4832 | 1.43x |
| 128 | 4096 | 0.9636 | 0.5214 | 1.5860 | 1.3623 | 2.5479 | 1.8350 | 1.39x |
| 128 | 8192 | 3.7943 | 1.5389 | 5.9228 | 4.0636 | 9.7167 | 5.5752 | 1.74x |
| 128 | 16384 | 14.4568 | 5.1052 | 23.8305 | 14.6115 | 38.2546 | 19.6731 | 1.94x |

**Tiled PyTorch FlashAttention reference, d=64**

| Precision | Sequence | Forward (ms) | Backward (ms) | End-to-end (ms) |
| --- | --- | --- | --- | --- |
| BF16 | 128 | 2.9486 | 3.8605 | 6.9652 |
| BF16 | 256 | 10.9107 | 13.2731 | 24.9672 |
| BF16 | 512 | 42.4069 | 65.6056 | 94.4476 |
| BF16 | 1024 | 167.6339 | 203.4985 | 384.1997 |
| FP32 | 128 | 2.7757 | 3.3828 | 6.4102 |
| FP32 | 256 | 10.5196 | 12.7662 | 24.9508 |
| FP32 | 512 | 39.3605 | 47.3160 | 85.6003 |
| FP32 | 1024 | 148.5568 | 191.9181 | 349.2209 |

![FlashAttention forward, backward, and end-to-end performance](results/flash_attention_benchmark.png)

At S=16384 and d=64, Triton reduces BF16 end-to-end time from 10.5871 to 3.4972 ms (3.03x). In FP32, it reduces the time from 27.1667 to 6.9658 ms (3.90x). Triton is faster end to end in 62 of the 64 configurations. The fused kernel keeps intermediate score tiles on chip, avoids writing full attention matrices to GPU memory, and can skip fully masked causal tiles. The pure PyTorch tiled version is much slower because every tile launches separate operations from Python. No executed FlashAttention comparison ran out of memory.

## 4. Multi-GPU Communication and Training

### 4.1 Single-Node All-Reduce (`distributed_communication_single_node`)

`experiments/modal_multi_gpu.py` launches one process per GPU and measures FP32 all-reduce for 1, 10, 100, and 1024 MiB. NCCL communicates directly between GPUs, while Gloo operates on CPU tensors. T4 configurations used 2 and 4 GPUs; an additional NCCL measurement used 2 A100 GPUs. Six-GPU configurations were not run, to limit cost. Algorithm bandwidth is the tensor size divided by latency. Bus bandwidth multiplies this value by 2(N−1)/N.

| Hardware | Backend | Size (MiB) | Latency (ms) | Algorithm bandwidth (GB/s) | Bus bandwidth (GB/s) |
| --- | --- | --- | --- | --- | --- |
| 2× T4 | NCCL | 1 | 0.374 ± 0.017 | 2.804 | 2.804 |
| 2× T4 | NCCL | 10 | 2.724 ± 0.014 | 3.850 | 3.850 |
| 2× T4 | NCCL | 100 | 26.599 ± 0.289 | 3.942 | 3.942 |
| 2× T4 | NCCL | 1024 | 273.279 ± 0.435 | 3.929 | 3.929 |
| 2× T4 | Gloo | 1 | 1.554 ± 0.305 | 0.675 | 0.675 |
| 2× T4 | Gloo | 10 | 8.770 ± 0.624 | 1.196 | 1.196 |
| 2× T4 | Gloo | 100 | 84.011 ± 2.290 | 1.248 | 1.248 |
| 2× T4 | Gloo | 1024 | 755.927 ± 112.569 | 1.420 | 1.420 |
| 4× T4 | NCCL | 1 | 0.476 ± 0.039 | 2.202 | 3.303 |
| 4× T4 | NCCL | 10 | 3.298 ± 0.034 | 3.179 | 4.769 |
| 4× T4 | NCCL | 100 | 31.891 ± 0.110 | 3.288 | 4.932 |
| 4× T4 | NCCL | 1024 | 324.510 ± 1.221 | 3.309 | 4.963 |
| 4× T4 | Gloo | 1 | 3.060 ± 0.318 | 0.343 | 0.514 |
| 4× T4 | Gloo | 10 | 13.094 ± 0.501 | 0.801 | 1.201 |
| 4× T4 | Gloo | 100 | 121.638 ± 4.182 | 0.862 | 1.293 |
| 4× T4 | Gloo | 1024 | 1278.560 ± 41.509 | 0.840 | 1.260 |
| 2× A100 | NCCL | 1 | 0.091 | 11.569 | 11.569 |
| 2× A100 | NCCL | 10 | 0.136 | 77.308 | 77.308 |
| 2× A100 | NCCL | 100 | 0.687 | 152.728 | 152.728 |
| 2× A100 | NCCL | 1024 | 6.059 | 177.203 | 177.203 |

![All-reduce latency and bandwidth](results/allreduce_bandwidth.png)

NCCL is faster than Gloo for every measured T4 configuration. At 1 GiB on 2 T4 GPUs, NCCL takes 273.28 ms (3.929 GB/s), compared with 755.93 ms (1.420 GB/s) for Gloo. With 4 T4 GPUs, the same NCCL operation takes 324.51 ms. Small messages are affected more by fixed latency, whereas large messages approach the available bandwidth. The 1 GiB all-reduce on 2 A100 GPUs takes only 6.059 ms (177.203 GB/s), showing that the interconnect strongly affects distributed training performance.

### 4.2 Distributed XL Training

The XL model was trained on a single node with 2 A100-80GB GPUs using NCCL. Context length was 512. Each GPU processed 2 sequences, for a global batch of 4. Each experiment measured 2 warm-up steps and 5 timed steps, recording results on rank 0. Following the initial run, in which an out-of-memory error in flattened DDP affected subsequent variants, the later variants were rerun in isolated worker processes; the naive DDP result is from the initial run.

The post-backward synchronization timer starts after backward has completed and synchronized. For naive and flattened DDP, it therefore includes the entire gradient communication. For asynchronous implementations, it includes only the exposed wait after backward. The remainder of the step includes forward, loss, backward, any overlapped communication, and the optimizer step.

| Method | Step time (ms) | Step excluding post-backward sync (ms) | Post-backward synchronization (ms) | Post-backward sync (%) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- |
| Naive DDP, FP32 | 1746.62 ± 3.71 | 1,644.99 | 101.63 | 5.82 | 52.09 |
| Flattened DDP, FP32 | OOM | — | — | — | — |
| Overlapped DDP, FP32 | 1696.01 ± 0.59 | 1,678.23 | 17.78 | 1.05 | 52.09 |
| Bucketed DDP, 1 MiB, FP32 | 1693.93 ± 0.95 | 1,676.28 | 17.65 | 1.04 | 52.09 |
| Bucketed DDP, 10 MiB, FP32 | 1695.50 ± 1.36 | 1,677.77 | 17.73 | 1.05 | 52.09 |
| Bucketed DDP, 100 MiB, FP32 | 1700.84 ± 1.14 | 1,678.68 | 22.16 | 1.30 | 54.34 |
| Bucketed DDP, 1000 MiB, FP32 | 1715.18 ± 0.88 | 1,681.08 | 34.10 | 1.99 | 63.65 |
| Overlapped DDP + sharded optimizer, FP32 | 1614.69 ± 0.83 | 1,597.13 | 17.56 | 1.09 | 39.40 |
| FSDP, FP32 | 1748.50 ± 0.48 | 1,747.37 | 1.13 | 0.06 | 45.49 |
| FSDP, BF16 | 555.38 ± 0.29 | 554.44 | 0.94 | 0.17 | 34.15 |

![Distributed training time and memory](results/ddp_fsdp_comparison.png)

#### Naive and flattened DDP (`naive_ddp`, `naive_ddp_benchmarking`, `minimal_ddp_flat_benchmarking`)

Both implementations broadcast parameters from rank 0 before training. Naive DDP all-reduces each parameter gradient after backward. Its XL step takes **1746.62 ms**, of which **101.63 ms (5.82%)** is spent communicating gradients.

Flattened DDP concatenates all gradients into one tensor and issues a single all-reduce. On XL, this ran **out of memory**, including in the isolated rerun. The full set of XL gradients is 12.69 GiB, and concatenating them requires an additional buffer of that size while the original gradients remain allocated.

To compare flattening on a model that fits, both variants were also run with the medium model on 2 A10G GPUs.

| Medium model, 2× A10G | Step time (ms) | Communication (ms) | Communication (%) | Peak memory (GiB) |
| --- | --- | --- | --- | --- |
| Naive DDP | 615.94 ± 0.51 | 150.48 | 24.43 | 9.24 |
| Flattened DDP | 626.97 ± 2.09 | 160.37 | 25.58 | 10.86 |

On the medium model, flattening did not improve performance: the step took 626.97 ms versus 615.94 ms, and communication took 160.37 ms versus 150.48 ms. Peak memory increased by 1.62 GiB. The cost of packing and copying gradients back outweighed the savings from fewer collective calls in this test.

#### Overlapped and bucketed DDP (`ddp_overlap_individual_parameters`, `ddp_overlap_individual_parameters_benchmarking`)

Overlapped DDP registers a post-accumulation hook on each parameter and starts an asynchronous all-reduce as soon as that parameter's gradient is ready. Before the optimizer step, `finish_gradient_synchronization` waits for all outstanding communication. The XL step time falls from 1746.62 to **1696.01 ms**, a reduction of 50.61 ms (2.9%). Post-backward synchronization falls from 101.63 to 17.78 ms.

| Method | Rest of step (ms) | Exposed post-backward synchronization (ms) | Total (ms) | Communication schedule |
| --- | --- | --- | --- | --- |
| Naive DDP, FP32 | 1,644.99 | 101.63 | 1,746.62 | All gradient all-reduces start after backward |
| Overlapped DDP, FP32 | 1,678.23 | 17.78 | 1,696.01 | Gradient all-reduces start as gradients become ready during backward |

Nsight GUI timeline screenshots were not captured, because Nsight Systems was unavailable and no distributed profiler traces were saved. The timing breakdown above substitutes for those screenshots; the single-GPU kernel analysis in Section 3.2 uses `torch.profiler`. The timing difference is consistent with overlapping communication and computation, but it is not a direct visualization of concurrent CUDA kernels.

Bucketed DDP groups gradients and starts communication when a bucket is complete. The fastest bucket size was 1 MiB, at 1693.93 ms, only slightly faster than individual overlapped communication. Increasing the bucket size to 1000 MiB raises the step time to 1715.18 ms and peak memory to 63.65 GiB, because larger buckets delay communication and require larger temporary buffers.

#### Optimizer state sharding (`optimizer_state_sharding`, `optimizer_state_sharding_accounting` (a), (b))

The memory values below are allocated memory on rank 0 immediately after initialization, directly before and directly after an optimizer step. The pre- and post-optimizer readings were taken after warm-up, when AdamW states already existed. The last column is the peak allocated memory over the measured steps.

| Method | After initialization (GiB) | Before optimizer (GiB) | After optimizer (GiB) | Peak (GiB) |
| --- | --- | --- | --- | --- |
| Naive DDP, FP32 | 12.817 | 50.946 | 50.946 | 52.089 |
| Overlapped DDP, FP32 | 12.832 | 50.945 | 50.944 | 52.088 |
| Bucketed DDP, 1 MiB, FP32 | 12.817 | 50.946 | 50.946 | 52.089 |
| Bucketed DDP, 10 MiB, FP32 | 12.817 | 50.946 | 50.946 | 52.089 |
| Bucketed DDP, 100 MiB, FP32 | 12.817 | 50.945 | 50.945 | 54.344 |
| Bucketed DDP, 1000 MiB, FP32 | 12.817 | 50.953 | 50.952 | 63.652 |
| Overlapped DDP + sharded optimizer, FP32 | 12.817 | 38.255 | 38.255 | 39.396 |
| FSDP, FP32 | 6.408 | 25.546 | 25.555 | 45.494 |
| FSDP, BF16 | 6.408 | 25.606 | 25.609 | 34.150 |

| Component, XL, 2 GPUs | DDP (GiB) | Sharded optimizer (GiB) | FSDP (GiB) |
| --- | --- | --- | --- |
| FP32 parameters (calculated) | 12.69 | 12.69 | 6.35 |
| FP32 gradients (calculated) | 12.69 | 12.69 | 6.35 |
| FP32 AdamW moments (calculated) | 25.38 | 12.69 | 12.69 |
| Total static state (calculated) | 50.77 | 38.07 | 25.38 |

At initialization, DDP and the sharded optimizer both use 12.817 GiB, since AdamW states are allocated lazily. After warm-up, memory before the optimizer step is 50.945 GiB for overlapped DDP and 38.255 GiB with the sharded optimizer. The difference is 12.690 GiB, matching half of the 25.38 GiB of AdamW state. Peak memory drops from 52.088 to 39.396 GiB.

Sharding the optimizer also reduces step time from 1696.01 to **1614.69 ms** (4.8%). Each GPU updates only about half of the parameters. On these A100 GPUs, that saving exceeds the cost of broadcasting the updated parameters. On a slower interconnect, the additional broadcast could outweigh the savings.

#### Fully sharded data parallelism (`fsdp`, `fsdp_accounting`)

FSDP starts with 6.408 GiB allocated, approximately half of DDP's 12.817 GiB. Before the optimizer step it uses 25.546 GiB, 25.400 GiB less than naive DDP, consistent with sharding half of the static training state.

The measured FP32 peak is 45.494 GiB, only 6.595 GiB below naive DDP and higher than the sharded optimizer's 39.396 GiB. Thus, the peak does not decrease by the full amount predicted for persistent state. Activations remain on each GPU, and gathering weights creates temporary buffers. FSDP FP32 takes 1748.50 ms, slightly more than naive DDP and 52.49 ms more than overlapped DDP. BF16 FSDP is the fastest distributed configuration and uses the least peak memory: **555.38 ms** and **34.15 GiB**, 3.15x faster than FP32 FSDP.

Nsight screenshots of the FSDP weight all-gathers were not captured. No separate timing of FSDP all-gathers was recorded either. The implementation in `cs336_systems/fsdp.py` gathers weights synchronously without prefetching, so each layer's computation waits until its weights have been gathered; the all-gather is therefore not generally guaranteed to finish in advance through prefetching. The recorded post-backward synchronization times, 1.13 ms for FP32 and 0.94 ms for BF16, exclude the communication performed inside forward and backward. They must not be interpreted as the total FSDP communication time. Prefetching the next layers' weights would allow more of this communication to overlap with computation.

## 5. Parallelism Analysis

All numerical examples in this section are analytical evaluations, not measurements. They use \(B=65{,}536\) tokens, \(D=4{,}096\), \(D_{\mathrm{FF}}=12{,}288\), and illustrative device parameters \(C=989\times10^{12}\) FLOP/s and \(W=450\times10^9\) bytes/s. \(B\) is the global number of tokens. Following the handout, weights, gradients, and activations use FP16 (2 bytes). A single SwiGLU FFN has \(3DD_{\mathrm{FF}}\) parameters, totaling \(S_W=6DD_{\mathrm{FF}}\) bytes.

### 5.1 Alternate Ring All-Reduce (`alternate_ring_all_reduce`)

The algorithm performs \(N-1\) steps, and in every step each device sends a complete tensor of \(S\) bytes:

\[
T_{\text{alternate}}=(N-1)\frac{S}{W}.
\]

For comparison, the standard ring all-reduce takes \(2\frac{N-1}{N}\frac{S}{W}\). The alternate algorithm is therefore \(N/2\) times slower for the same bandwidth. For \(S=1\) GiB, \(N=4\), and the illustrative bandwidth above, the times are 7.158 ms and 3.579 ms, respectively.

### 5.2 Data Parallelism (`data_parallel_calcs`)

**(a)** Each device processes \(B/N_{\mathrm{DP}}\) tokens. The backward pass contains six matrix multiplications: three for activation gradients (\(\mathbf{dz}\) and the two terms of \(\mathbf{dx}\)) and three for weight gradients. Thus,

\[
F_{\mathrm{DP,bwd}}=\frac{12BD D_{\mathrm{FF}}}{N_{\mathrm{DP}}}.
\]

**(b)** The forward pass needs no communication. The backward pass all-reduces \(6DD_{\mathrm{FF}}\) bytes of gradients:

\[
T_{\mathrm{DP,bwd,comm}}=12\frac{N_{\mathrm{DP}}-1}{N_{\mathrm{DP}}}\frac{DD_{\mathrm{FF}}}{W}.
\]

**(c)** Setting communication time less than or equal to computation time gives

\[
12\frac{N_{\mathrm{DP}}-1}{N_{\mathrm{DP}}}\frac{DD_{\mathrm{FF}}}{W}
\le \frac{12BD D_{\mathrm{FF}}}{N_{\mathrm{DP}}C}
\quad\Longrightarrow\quad
N_{\mathrm{DP}}\le 1+\frac{BW}{C}.
\]

In the numerical example, this is \(N_{\mathrm{DP}}\le30.819\), or at most 30 devices.

### 5.3 Fully Sharded Data Parallelism (`fsdp_calcs`)

**(a)** Both phases shard the batch, so the per-device computation is

\[
F_{\mathrm{FSDP,fwd}}=\frac{6BDD_{\mathrm{FF}}}{N_{\mathrm{FSDP}}},
\qquad
F_{\mathrm{FSDP,bwd}}=\frac{12BDD_{\mathrm{FF}}}{N_{\mathrm{FSDP}}}.
\]

**(b)** The forward pass all-gathers the weights. The backward pass all-gathers them again and reduce-scatters the gradients:

\[
T_{\mathrm{FSDP,fwd,comm}}=6\frac{N_{\mathrm{FSDP}}-1}{N_{\mathrm{FSDP}}}\frac{DD_{\mathrm{FF}}}{W},
\qquad
T_{\mathrm{FSDP,bwd,comm}}=12\frac{N_{\mathrm{FSDP}}-1}{N_{\mathrm{FSDP}}}\frac{DD_{\mathrm{FF}}}{W}.
\]

**(c)** Each phase remains compute-bound, or exactly balanced, when

\[
N_{\mathrm{FSDP}}\le 1+\frac{BW}{C}.
\]

The backward pass has twice the FLOPs and twice the communication of the forward pass, so both limits are identical. This is again 30.819 in the numerical example.

### 5.4 Tensor Parallelism (`tp_calcs`)

**(a)** The forward all-reduce sums independent partial outputs, so its backward pass sends the same upstream gradient \(\mathbf{dy}\) to every device. On device \(i\),

\[
\begin{aligned}
\mathbf{dz}^{(i)} &= \mathbf{dy}\,(\mathbf{W}_3^{(i)})^\top,\\
\mathbf{dx}_2^{(i)} &= \mathbf{dz}^{(i)}\odot f(\mathbf{x}_1^{(i)}),\\
\mathbf{dx}_1^{(i)} &= \mathbf{dz}^{(i)}\odot f'(\mathbf{x}_1^{(i)})\odot \mathbf{x}_2^{(i)},\\
\mathbf{dW}_3^{(i)} &= (\mathbf{z}^{(i)})^\top\mathbf{dy},\\
\mathbf{dW}_2^{(i)} &= \mathbf{x}^{\top}\mathbf{dx}_2^{(i)},\\
\mathbf{dW}_1^{(i)} &= \mathbf{x}^{\top}\mathbf{dx}_1^{(i)},\\
\mathbf{dx}^{(i)} &= \mathbf{dx}_1^{(i)}(\mathbf{W}_1^{(i)})^\top+
\mathbf{dx}_2^{(i)}(\mathbf{W}_2^{(i)})^\top,\\
\mathbf{dx} &= \operatorname{all\text{-}reduce}\left(\{\mathbf{dx}^{(i)}\}_{i=0}^{N_{\mathrm{TP}}-1}\right).
\end{aligned}
\]

For SiLU, \(f'(u)=\sigma(u)\bigl(1+u(1-\sigma(u))\bigr)\). These expressions were checked in FP64 against PyTorch autograd; the largest absolute difference among the input and weight gradients was below \(5.4\times10^{-15}\).

**(b)** The forward pass has three matrix multiplications and the backward pass has six, each over \(1/N_{\mathrm{TP}}\) of the hidden dimension:

\[
F_{\mathrm{TP,fwd}}=\frac{6BDD_{\mathrm{FF}}}{N_{\mathrm{TP}}},
\qquad
F_{\mathrm{TP,bwd}}=\frac{12BDD_{\mathrm{FF}}}{N_{\mathrm{TP}}}.
\]

**(c)** Each pass all-reduces one \(B\times D\) activation or activation gradient, containing \(2BD\) bytes:

\[
T_{\mathrm{TP,fwd,comm}}=T_{\mathrm{TP,bwd,comm}}
=4\frac{N_{\mathrm{TP}}-1}{N_{\mathrm{TP}}}\frac{BD}{W}.
\]

**(d)**

\[
N_{\mathrm{TP}}\le 1+\frac{3D_{\mathrm{FF}}W}{C}\quad\text{(backward)},
\qquad
N_{\mathrm{TP}}\le 1+\frac{3D_{\mathrm{FF}}W}{2C}\quad\text{(forward)}.
\]

The example limits are 17.773 for backward and 9.387 for forward. TP scaling depends on the FFN width and is independent of the global batch size.

### 5.5 Combined FSDP and Tensor Parallelism (`fsdp_tp_calcs`)

Let \(N=N_{\mathrm{FSDP}}N_{\mathrm{TP}}\).

**(a)** The batch is divided across the FSDP axis and the FFN dimension across the TP axis:

\[
F_{\mathrm{2D,fwd}}=\frac{6BDD_{\mathrm{FF}}}{N_{\mathrm{FSDP}}N_{\mathrm{TP}}}.
\]

**(b)** The FSDP all-gather reconstructs only the TP shard of each weight. The TP all-reduce combines activations for only the local FSDP batch shard:

\[
T_{\mathrm{FSDP}}=6\frac{N_{\mathrm{FSDP}}-1}{N_{\mathrm{FSDP}}}\frac{DD_{\mathrm{FF}}}{N_{\mathrm{TP}}W},
\qquad
T_{\mathrm{TP}}=4\frac{N_{\mathrm{TP}}-1}{N_{\mathrm{TP}}}\frac{BD}{N_{\mathrm{FSDP}}W}.
\]

If the axes overlap, \(T_{\mathrm{comm}}=\max(T_{\mathrm{FSDP}},T_{\mathrm{TP}})\).

**(c)** Multiply each constraint by \(N/\text{(positive constants)}\):

\[
T_{\mathrm{FSDP}}\le T_{\mathrm{compute}}
\iff N_{\mathrm{FSDP}}\le1+\frac{BW}{C},
\qquad
T_{\mathrm{TP}}\le T_{\mathrm{compute}}
\iff N_{\mathrm{TP}}\le1+\frac{3D_{\mathrm{FF}}W}{2C}.
\]

The maximum values can be chosen simultaneously, hence

\[
N\le\left(1+\frac{BW}{C}\right)
\left(1+\frac{3D_{\mathrm{FF}}W}{2C}\right)
\approx \frac{3}{2}BD_{\mathrm{FF}}\left(\frac{W}{C}\right)^2.
\]

**(d)** If both axes share the network, use \(T_{\mathrm{FSDP}}+T_{\mathrm{TP}}\le T_{\mathrm{compute}}\). Multiplying through by \(NW/(2D)\) yields

\[
3D_{\mathrm{FF}}N_{\mathrm{FSDP}}+2BN_{\mathrm{TP}}
\le K,\qquad
K=3BD_{\mathrm{FF}}\frac{W}{C}+3D_{\mathrm{FF}}+2B.
\]

By AM-GM, \((3D_{\mathrm{FF}}N_{\mathrm{FSDP}})(2BN_{\mathrm{TP}})\le(K/2)^2\), with equality when the two weighted terms on the left are equal. Therefore,

\[
N\le\frac{K^2}{24BD_{\mathrm{FF}}}
=\frac{\left(3BD_{\mathrm{FF}}W/C+3D_{\mathrm{FF}}+2B\right)^2}{24BD_{\mathrm{FF}}}
\approx\frac{3}{8}BD_{\mathrm{FF}}\left(\frac{W}{C}\right)^2.
\]

At the optimum of the weighted-sum constraint, \(N_{\mathrm{FSDP}}=K/(6D_{\mathrm{FF}})\) and \(N_{\mathrm{TP}}=K/(4B)\). As in part (d) of the handout, these optima are treated as continuous values.

| Configuration | Limit retaining exact \((N-1)/N\) factors | Large-\(N\) approximation |
| --- | ---: | ---: |
| 2D, overlapped axes | 289.29 | 250.08 |
| 2D, shared network | 83.08 | 62.52 |

The large-\(N\) shared-network limit is one quarter of the overlapped limit because dividing communication capacity between the axes halves each allowable parallelism dimension. Boundaries above are inclusive as the point where communication time reaches computation time; exceeding a boundary makes the pass communication-bound.

## 6. Dual-B200 8B (`S=32768`) Full-Step Optimization Study

Following the Spring 2026 Assignment 2 leaderboard benchmark specification (`stanford-cs336/assignment2-systems-leaderboard`), we implemented and benchmarked a progressive full-step BF16 optimization suite on **2× NVIDIA B200 (180 GB HBM3e each)** via Modal (`PyTorch 2.11.0+cu130`, CUDA 13.0). *(This study is an independent reproducible systems benchmark and was not submitted to the Stanford leaderboard.)*

### 6.1 Benchmark Specification & Compute Budget

- **Model**: 8.13B `BasicsTransformerLM` (`vocab_size=151,936`, `ctx_len=32,768`, `d_model=4,096`, `d_ff=11,008`, `num_layers=34`, `num_heads=32`, `d_head=128`, `BF16`, `is_causal=True`, global `batch_size=2` → 1 sequence of 32,768 tokens per GPU).
- **Measured step**: `zero_grad(set_to_none=True)` → `forward` → `cross_entropy` → `backward` → `optimizer.step()`, synchronized across both GPUs via `torch.cuda.synchronize()` + `dist.barrier()`.
- **Compute per GPU per step**: ~`2,645 TFLOPs` (1,598 TFLOPs linear GEMMs + 1,047 TFLOPs causal attention forward/backward).
- **Modal spend**: **`$4.45`** total across all parity checks and 3 dual-B200 runs (workspace cumulative metered cost `$26.47`, actual billed cost `$0.00` within the `$30/mo` Starter free credit).

### 6.2 Numerical Parity Verification

Before running full-scale B200 timings, every optimization (`experiments/b200_opt/`) was verified against the unmodified `cs336_basics` reference (`BasicsTransformerLM`, `cross_entropy`, `AdamW`) in BF16 on CUDA (`PyTorch 2.11.0+cu130`):

| Verification Check | Metric | Max Abs Error | Result |
| --- | --- | ---: | --- |
| Custom Two-Pass Triton FA-2 vs. PyTorch SDPA (`B=2, H=8, S=512, D=128`, causal BF16) | Forward `O` / `dQ` / `dK` / `dV` | `0.0039` / `0.0156` / `0.0156` / `0.0313` | **PASS** |
| Full `OptimizedTransformerLM` + `ChunkedLinearCrossEntropy` + Fused `AdamW` (`triton_fa2`) vs. `cs336_basics` | Forward loss (`5.9569` vs. `5.9574`) | `0.000494` | **PASS** |
| Same full-model check (1-step backward & optimizer update) | Max grad / 1-step param diff | `0.000153` / `0.002441` | **PASS** |
| `torch.compile` on `FastTransformerBlock` with `torch.library.custom_op` Triton FA-2 | Forward + backward graph trace | Zero graph breaks | **PASS** |

### 6.3 Progressive Optimization Results on 2× NVIDIA B200

| Stage | Configuration | Mean Step (ms) | Min Step (ms) | Speedup vs. 10s Baseline | Achieved TFLOP/s / GPU | Peak HBM / GPU (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Stage 0** | Baseline: DDP + Full Ckpt (34/34) + Unfused CE + Python `cs336_basics.AdamW` + Orig `32×32` Triton FA-2 | 19,233.26 | 18,638.77 | 0.52× | 137.5 | 135.23 |
| **Stage 1** | + **Two-Pass Blackwell Triton FA-2** (`128×64` fwd, `64×128`/`128×64` bwd, `exp2`, causal early exit, split unmasked/masked loops, zero atomic adds) | 4,638.09 | 4,614.61 | 2.16× | 570.1 | 125.21 |
| **Stage 2** | + **Chunked/Fused LM-Head Cross-Entropy** (`chunk=2048`) & Fast Ops (`F.linear`, `F.rms_norm`, cached RoPE) | 4,699.76 | 4,674.76 | 2.13× | 562.6 | **81.50** (`-43.71 GiB`) |
| **Stage 3** | + **FSDP2** (`fully_shard`, BF16) + Selective Checkpointing (10/34 layers) + **Fused `AdamW`** (Eager) | 3,921.86 | 3,900.10 | 2.55× | 674.3 | 153.07 |
| **Stage 4b** | + `torch.compile` + **DDP** (Selective Ckpt 14/34) + Fused `AdamW` [Custom Triton FA-2] | 4,179.66 | 4,073.11 | 2.39× | 632.7 | 174.08 |
| **Stage 4a (Best Custom)** | + **`torch.compile`** + **FSDP2** (Selective Ckpt **5/34**) + Fused `AdamW` [**Custom Triton FA-2**] | **3,449.86** | **3,410.42** | **2.90×** | **766.5** | **161.68** |
| **Stage 4c (Reference)** | Same as Stage 4a with PyTorch `F.scaled_dot_product_attention` (cuDNN Blackwell FMHA) | 2,316.94 | 2,226.53 | 4.32× | 1,141.3 | 161.68 |

![Dual-B200 8B Optimization Waterfall](./results/b200_8b_waterfall.png)

### 6.4 Key Systems Findings

1. **Blackwell Triton FA-2 (Stage 0 → Stage 1: `4.15×` speedup)**: Upgrading from `32×32` tiles without causal skipping to `128×64`/`64×128` tiles with `tl.math.exp2`, causal early exit (exact 2× FLOP reduction), separated unmasked off-diagonal vs. masked diagonal loops, and two-pass atomic-free backward cut full step time from `19,233 ms` to `4,638 ms`.
2. **Chunked LM-Head Cross-Entropy unlocks minimal checkpointing (Stage 1 → Stage 2 → Stage 3)**: Materializing `[1, 32768, 151936]` FP32 logits + gradients consumes ~`43.7 GiB` of HBM. Chunked LM-head CE adds only ~`62 ms` of recompute while dropping peak memory from `125.21 GiB` to `81.50 GiB`, freeing enough HBM3e headroom to cut activation checkpointing from 34 layers down to 5 layers under FSDP2.
3. **FSDP2 beats DDP on 2×B200 NVLink 5 (Stage 4a vs. Stage 4b)**: Because FSDP2 halves persistent model/optimizer state (`~32.5 GiB` vs. `~65 GiB` under DDP), it needs only 5/34 checkpointed layers instead of 14/34. Over NVLink 5, overlapped all-gather/reduce-scatter costs far less than recomputing 9 extra Transformer layers (`3,449.86 ms` vs. `4,179.66 ms`).
4. **Allocator thrashing cliff near 178 GiB HBM ceiling**: Pushing selective checkpointing too aggressively from `5/34` (`161.68 GiB`) down to `2/34` (`169.10 GiB`) caused step time to regress from `3,449.86 ms` to `6,192.72 ms` due to CUDA caching allocator sync stalls under `expandable_segments:True`, while `0/34` OOMed at `177.9 GiB`. Leaving ~15–20 GiB headroom (`ckpt_layers=5`) was the optimal operating point.
5. **Comparison to Stanford Spring 2026 Leaderboard**: Our 100% custom Triton FA-2 pipeline (`3,449.86 ms`) achieves **2.90×** over the `10,000 ms` naive baseline, **2.02×** faster than the Stanford class median (`~6,970 ms`), and **387 ms faster** than the Spring 2026 #1 entry (`3,837 ms`). Comparing Stage 4a (`3,449.86 ms`) against Stage 4c (`2,316.94 ms`, `1,141 TFLOP/s/GPU` using cuDNN Blackwell FMHA) isolates the remaining `1,133 ms` gap to Blackwell TMA / warp-specialized WGMMA attention kernels.

### 6.5 Overall Conclusions

Across all Assignment 2 experiments, BF16, custom Triton FlashAttention-2, memory-efficient chunked LM-head cross-entropy, FSDP2 state sharding with selective checkpointing, fused `AdamW`, and `torch.compile` combine multiplicatively to turn a 19.2 s / OOM-prone 8B long-context step into a 3.45 s step sustaining 766.5 TFLOP/s per B200.

## 7. Reproduction

All raw measurements are stored in `results/single_gpu_benchmarks.json` and `results/multi_gpu_benchmarks.json`. Analytical calculations are in `results/analytical.json`, and runtime and billing information are in `results/modal_usage.json`.

```bash
# Run from the assignment2 directory.
uv run python experiments/analytical_solutions.py
uv run python experiments/plot_results.py
uv run python experiments/benchmark_cli.py --help
uv run pytest -v
uv run ruff check

# Optional: these commands launch paid Modal GPU jobs.
modal run experiments/modal_single_gpu.py
modal run experiments/modal_supplement.py
modal run experiments/modal_clean_profile.py
modal run experiments/modal_multi_gpu.py
modal run experiments/modal_ddp_fsdp.py
modal run experiments/b200_opt/modal_b200_bench.py --mode parity
modal run experiments/b200_opt/modal_b200_bench.py --mode bench
```

Local verification with `uv run pytest -v` gave **10 passed and 4 skipped**. The four skipped tests require CUDA for Triton. `uv run ruff check experiments` passed. The repository-wide Ruff check reported six issues in the official test files, which were left unchanged.
