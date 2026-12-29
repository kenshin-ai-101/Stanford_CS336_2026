"""Optimized Triton FlashAttention-2 (Forward + Two-Pass Backward) for Blackwell B200.

Key optimizations over naive FlashAttention-2:
- Uses exp2 with scale * log2(e) for native SFU ex2.approx.f32 throughput.
- Causal early exit: skips all K/V blocks strictly above the diagonal (2x FLOP reduction).
- Split inner loops: unmasked off-diagonal loop + masked diagonal loop (zero branch/mask
  overhead on >98% of blocks at S=32768).
- Two-pass backward (Pass 1: dK/dV per K/V block; Pass 2: dQ per Q block) with zero atomic adds.
- Tuned tile sizes (BLOCK_M=128, BLOCK_N=64, D=128) for Blackwell B200 SRAM/Tensor Cores.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


LOG2E = 1.4426950408889634

def _bwd_tile_cfg(device: torch.device, n_ctx: int):
    smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    if smem >= 160_000 and n_ctx >= 128:
        # B200 / H100 / A100 (164-228 KiB SMEM): large high-throughput tiles
        return (64, 128, 2), (128, 64, 2)
    # A10G / T4 (~100 KiB SMEM): safe tiles
    return (32, 64, 1), (64, 32, 1)



if HAS_TRITON:

    @triton.jit
    def _fa2_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K_block_ptr,
        V_block_ptr,
        start_m,
        qk_scale,
        BLOCK_M: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STAGE: tl.constexpr,
        offs_m: tl.constexpr,
        offs_n: tl.constexpr,
        N_CTX: tl.constexpr,
    ):
        # STAGE == 1: strictly below diagonal (no causal mask)
        # STAGE == 2: diagonal block (causal mask)
        # STAGE == 3: non-causal (full range)
        if STAGE == 1:
            lo, hi = 0, start_m * BLOCK_M
        elif STAGE == 2:
            lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
            lo = tl.multiple_of(lo, BLOCK_M)
        else:
            lo, hi = 0, N_CTX

        K_block_ptr = tl.advance(K_block_ptr, (0, lo))
        V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

        for start_n in range(lo, hi, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            k = tl.load(K_block_ptr)
            qk = tl.dot(q, k)
            if STAGE == 2:
                mask = offs_m[:, None] >= (start_n + offs_n[None, :])
                qk = qk * qk_scale + tl.where(mask, 0.0, -1.0e6)
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                qk -= m_ij[:, None]
            else:
                m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
                qk = qk * qk_scale - m_ij[:, None]

            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]
            v = tl.load(V_block_ptr)
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

            V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
            K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

        return acc, l_i, m_i

    @triton.jit
    def _fa2_fwd_kernel(
        Q,
        K,
        V,
        sm_scale,
        M,
        Out,
        stride_qz,
        stride_qh,
        stride_qm,
        stride_qk,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_kk,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_vk,
        stride_oz,
        stride_oh,
        stride_om,
        stride_ok,
        Z,
        H,
        N_CTX,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H

        q_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
        k_offset = off_z.to(tl.int64) * stride_kz + off_h.to(tl.int64) * stride_kh
        v_offset = off_z.to(tl.int64) * stride_vz + off_h.to(tl.int64) * stride_vh
        o_offset = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

        Q_block_ptr = tl.make_block_ptr(
            base=Q + q_offset,
            shape=(N_CTX, HEAD_DIM),
            strides=(stride_qm, stride_qk),
            offsets=(start_m * BLOCK_M, 0),
            block_shape=(BLOCK_M, HEAD_DIM),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            base=V + v_offset,
            shape=(N_CTX, HEAD_DIM),
            strides=(stride_vn, stride_vk),
            offsets=(0, 0),
            block_shape=(BLOCK_N, HEAD_DIM),
            order=(1, 0),
        )
        K_block_ptr = tl.make_block_ptr(
            base=K + k_offset,
            shape=(HEAD_DIM, N_CTX),
            strides=(stride_kk, stride_kn),
            offsets=(0, 0),
            block_shape=(HEAD_DIM, BLOCK_N),
            order=(0, 1),
        )
        O_block_ptr = tl.make_block_ptr(
            base=Out + o_offset,
            shape=(N_CTX, HEAD_DIM),
            strides=(stride_om, stride_ok),
            offsets=(start_m * BLOCK_M, 0),
            block_shape=(BLOCK_M, HEAD_DIM),
            order=(1, 0),
        )

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        qk_scale = sm_scale * 1.4426950408889634
        q = tl.load(Q_block_ptr)

        if IS_CAUSAL:
            acc, l_i, m_i = _fa2_fwd_inner(
                acc, l_i, m_i, q, K_block_ptr, V_block_ptr, start_m, qk_scale,
                BLOCK_M, HEAD_DIM, BLOCK_N, 1, offs_m, offs_n, N_CTX,
            )
            acc, l_i, m_i = _fa2_fwd_inner(
                acc, l_i, m_i, q, K_block_ptr, V_block_ptr, start_m, qk_scale,
                BLOCK_M, HEAD_DIM, BLOCK_N, 2, offs_m, offs_n, N_CTX,
            )
        else:
            acc, l_i, m_i = _fa2_fwd_inner(
                acc, l_i, m_i, q, K_block_ptr, V_block_ptr, start_m, qk_scale,
                BLOCK_M, HEAD_DIM, BLOCK_N, 3, offs_m, offs_n, N_CTX,
            )

        # Store log2-space logsumexp M = m_i + log2(l_i)
        m_i += tl.math.log2(l_i)
        acc = acc / l_i[:, None]
        m_ptrs = M + off_hz * N_CTX + offs_m
        tl.store(m_ptrs, m_i)
        tl.store(O_block_ptr, acc.to(Out.type.element_ty))

    @triton.jit
    def _fa2_bwd_preprocess(
        Out,
        DO,
        Delta,
        stride_oz,
        stride_oh,
        stride_om,
        stride_ok,
        H,
        N_CTX,
        BLOCK_M: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, HEAD_DIM)
        base = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

        o = tl.load(Out + base + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok).to(tl.float32)
        do = tl.load(DO + base + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta + off_hz * N_CTX + offs_m, delta)

    @triton.jit
    def _fa2_bwd_dkdv_inner(
        dk,
        dv,
        Q,
        k,
        v,
        sm_scale,
        DO,
        M,
        D,
        stride_tok,
        stride_d,
        start_n,
        start_m,
        num_steps,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MASK: tl.constexpr,
    ):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, HEAD_DIM)
        qT_ptrs = Q + offs_m[None, :] * stride_tok + offs_k[:, None] * stride_d
        do_ptrs = DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d

        curr_m = start_m
        step_m = BLOCK_M
        for _ in range(num_steps):
            qT = tl.load(qT_ptrs)
            offs_m = curr_m + tl.arange(0, BLOCK_M)
            m = tl.load(M + offs_m)
            qkT = tl.dot(k, qT)
            pT = tl.math.exp2(qkT - m[None, :])
            if MASK:
                mask = offs_m[None, :] >= offs_n[:, None]
                pT = tl.where(mask, pT, 0.0)
            do = tl.load(do_ptrs)
            dv = tl.dot(pT.to(do.dtype), do, dv)
            Di = tl.load(D + offs_m)
            dpT = tl.dot(v, tl.trans(do)).to(tl.float32)
            dsT = pT * (dpT - Di[None, :])
            dk = tl.dot(dsT.to(qT.dtype), tl.trans(qT), dk)

            curr_m += step_m
            qT_ptrs += step_m * stride_tok
            do_ptrs += step_m * stride_tok

        return dk, dv

    @triton.jit
    def _fa2_bwd_dkdv_kernel(
        Q,
        K,
        V,
        sm_scale,
        DO,
        DK,
        DV,
        M,
        D,
        stride_z,
        stride_h,
        stride_tok,
        stride_d,
        H,
        N_CTX,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H

        adj = off_z.to(tl.int64) * stride_z + off_h.to(tl.int64) * stride_h
        Q += adj
        K += adj
        V += adj
        DO += adj
        DK += adj
        DV += adj
        M += off_hz * N_CTX
        D += off_hz * N_CTX

        start_n = pid * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, HEAD_DIM)

        # Pre-scale K by sm_scale * log2(e) for exp2 in inner loop
        k = tl.load(K + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
        v = tl.load(V + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
        k_scaled = (k * (sm_scale * 1.4426950408889634)).to(k.dtype)

        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        if IS_CAUSAL:
            # 1) Diagonal Q blocks: [start_n, start_n + BLOCK_N)
            num_diag = BLOCK_N // BLOCK_M
            dk, dv = _fa2_bwd_dkdv_inner(
                dk, dv, Q, k_scaled, v, sm_scale, DO, M, D,
                stride_tok, stride_d, start_n, start_n, num_diag,
                BLOCK_M, BLOCK_N, HEAD_DIM, True,
            )
            # 2) Strictly below diagonal Q blocks: [start_n + BLOCK_N, N_CTX)
            start_m_off = start_n + BLOCK_N
            num_off = (N_CTX - start_m_off) // BLOCK_M
            if num_off > 0:
                dk, dv = _fa2_bwd_dkdv_inner(
                    dk, dv, Q, k_scaled, v, sm_scale, DO, M, D,
                    stride_tok, stride_d, start_n, start_m_off, num_off,
                    BLOCK_M, BLOCK_N, HEAD_DIM, False,
                )
        else:
            num_all = N_CTX // BLOCK_M
            dk, dv = _fa2_bwd_dkdv_inner(
                dk, dv, Q, k_scaled, v, sm_scale, DO, M, D,
                stride_tok, stride_d, start_n, 0, num_all,
                BLOCK_M, BLOCK_N, HEAD_DIM, False,
            )

        dk *= sm_scale
        tl.store(DK + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d, dk.to(DK.type.element_ty))
        tl.store(DV + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d, dv.to(DV.type.element_ty))

    @triton.jit
    def _fa2_bwd_dq_inner(
        dq,
        q,
        K,
        V,
        do,
        m,
        Di,
        stride_tok,
        stride_d,
        start_m,
        start_n,
        num_steps,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MASK: tl.constexpr,
    ):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, HEAD_DIM)
        kT_ptrs = K + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
        vT_ptrs = V + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d

        curr_n = start_n
        step_n = BLOCK_N
        for _ in range(num_steps):
            kT = tl.load(kT_ptrs)
            vT = tl.load(vT_ptrs)
            qk = tl.dot(q, kT)
            p = tl.math.exp2(qk - m)
            if MASK:
                offs_n = curr_n + tl.arange(0, BLOCK_N)
                mask = offs_m[:, None] >= offs_n[None, :]
                p = tl.where(mask, p, 0.0)
            dp = tl.dot(do, vT).to(tl.float32)
            ds = p * (dp - Di)
            dq = tl.dot(ds.to(kT.dtype), tl.trans(kT), dq)

            curr_n += step_n
            kT_ptrs += step_n * stride_tok
            vT_ptrs += step_n * stride_tok

        return dq

    @triton.jit
    def _fa2_bwd_dq_kernel(
        Q,
        K,
        V,
        sm_scale,
        DO,
        DQ,
        M,
        D,
        stride_z,
        stride_h,
        stride_tok,
        stride_d,
        H,
        N_CTX,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H

        adj = off_z.to(tl.int64) * stride_z + off_h.to(tl.int64) * stride_h
        Q += adj
        K += adj
        V += adj
        DO += adj
        DQ += adj
        M += off_hz * N_CTX
        D += off_hz * N_CTX

        start_m = pid * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, HEAD_DIM)

        q = tl.load(Q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
        q_scaled = (q * (sm_scale * 1.4426950408889634)).to(q.dtype)
        do = tl.load(DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
        m = tl.load(M + offs_m)[:, None]
        Di = tl.load(D + offs_m)[:, None]

        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        if IS_CAUSAL:
            # 1) Strictly below diagonal K blocks: [0, start_m)
            num_off = start_m // BLOCK_N
            if num_off > 0:
                dq = _fa2_bwd_dq_inner(
                    dq, q_scaled, K, V, do, m, Di,
                    stride_tok, stride_d, start_m, 0, num_off,
                    BLOCK_M, BLOCK_N, HEAD_DIM, False,
                )
            # 2) Diagonal K blocks: [start_m, start_m + BLOCK_M)
            num_diag = BLOCK_M // BLOCK_N
            dq = _fa2_bwd_dq_inner(
                dq, q_scaled, K, V, do, m, Di,
                stride_tok, stride_d, start_m, start_m, num_diag,
                BLOCK_M, BLOCK_N, HEAD_DIM, True,
            )
        else:
            num_all = N_CTX // BLOCK_N
            dq = _fa2_bwd_dq_inner(
                dq, q_scaled, K, V, do, m, Di,
                stride_tok, stride_d, start_m, 0, num_all,
                BLOCK_M, BLOCK_N, HEAD_DIM, False,
            )

        dq *= sm_scale
        tl.store(DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d, dq.to(DQ.type.element_ty))


class TritonFlashAttention2B200(torch.autograd.Function):
    """Optimized Triton FlashAttention-2 for (B, H, S, D) tensors."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True):
        assert HAS_TRITON, "Triton is required"
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        B, H, N_CTX, HEAD_DIM = q.shape
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)

        o = torch.empty_like(q)
        M = torch.empty((B, H, N_CTX), device=q.device, dtype=torch.float32)

        BLOCK_M = 128 if N_CTX >= 128 else 64
        BLOCK_N = 64
        num_warps = 4 if HEAD_DIM <= 64 else 8
        num_stages = 3

        grid = (triton.cdiv(N_CTX, BLOCK_M), B * H)
        _fa2_fwd_kernel[grid](
            q, k, v, sm_scale, M, o,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            B, H, N_CTX,
            HEAD_DIM=HEAD_DIM,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            IS_CAUSAL=is_causal,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        ctx.save_for_backward(q, k, v, o, M)
        ctx.sm_scale = sm_scale
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, o, M = ctx.saved_tensors
        do = do.contiguous()
        B, H, N_CTX, HEAD_DIM = q.shape
        sm_scale = ctx.sm_scale
        is_causal = ctx.is_causal

        delta = torch.empty_like(M)
        PRE_BLOCK = 128 if N_CTX >= 128 else 64
        _fa2_bwd_preprocess[(triton.cdiv(N_CTX, PRE_BLOCK), B * H)](
            o, do, delta,
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            H, N_CTX,
            BLOCK_M=PRE_BLOCK,
            HEAD_DIM=HEAD_DIM,
            num_warps=4,
        )

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        # Pass 1: dK, dV (BLOCK_N >= BLOCK_M so diagonal range is exact integer multiple)
        BM_KV = 32 if N_CTX < 128 else 64
        BN_KV = 64 if N_CTX < 128 else 128
        _fa2_bwd_dkdv_kernel[(triton.cdiv(N_CTX, BN_KV), B * H)](
            q, k, v, sm_scale, do, dk, dv, M, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            H, N_CTX,
            BLOCK_M=BM_KV,
            BLOCK_N=BN_KV,
            HEAD_DIM=HEAD_DIM,
            IS_CAUSAL=is_causal,
            num_warps=8,
            num_stages=2,
        )

        # Pass 2: dQ (BLOCK_M >= BLOCK_N so diagonal range is exact integer multiple)
        BM_Q = 64 if N_CTX < 128 else 128
        BN_Q = 32 if N_CTX < 128 else 64
        _fa2_bwd_dq_kernel[(triton.cdiv(N_CTX, BM_Q), B * H)](
            q, k, v, sm_scale, do, dq, M, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            H, N_CTX,
            BLOCK_M=BM_Q,
            BLOCK_N=BN_Q,
            HEAD_DIM=HEAD_DIM,
            IS_CAUSAL=is_causal,
            num_warps=8,
            num_stages=2,
        )

        return dq, dk, dv, None




@torch.library.custom_op("b200_opt::triton_fa2_fwd", mutates_args=())
def _triton_fa2_fwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, H, N_CTX, HEAD_DIM = q.shape
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    o = torch.empty_like(q)
    M = torch.empty((B, H, N_CTX), device=q.device, dtype=torch.float32)

    BLOCK_M = 128 if N_CTX >= 128 else 64
    BLOCK_N = 64
    num_warps = 4 if HEAD_DIM <= 64 else 8
    num_stages = 3

    grid = (triton.cdiv(N_CTX, BLOCK_M), B * H)
    _fa2_fwd_kernel[grid](
        q, k, v, sm_scale, M, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        B, H, N_CTX,
        HEAD_DIM=HEAD_DIM,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_CAUSAL=is_causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o, M


@_triton_fa2_fwd_op.register_fake
def _triton_fa2_fwd_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool):
    B, H, N_CTX, _ = q.shape
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty((B, H, N_CTX), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("b200_opt::triton_fa2_bwd", mutates_args=())
def _triton_fa2_bwd_op(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    M: torch.Tensor,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    do = do.contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    o = o.contiguous()
    B, H, N_CTX, HEAD_DIM = q.shape
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    delta = torch.empty_like(M)
    PRE_BLOCK = 128 if N_CTX >= 128 else 64
    _fa2_bwd_preprocess[(triton.cdiv(N_CTX, PRE_BLOCK), B * H)](
        o, do, delta,
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, N_CTX,
        BLOCK_M=PRE_BLOCK,
        HEAD_DIM=HEAD_DIM,
        num_warps=4,
    )

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    (BM_KV, BN_KV, ST_KV), (BM_Q, BN_Q, ST_Q) = _bwd_tile_cfg(q.device, N_CTX)
    _fa2_bwd_dkdv_kernel[(triton.cdiv(N_CTX, BN_KV), B * H)](
        q, k, v, sm_scale, do, dk, dv, M, delta,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        H, N_CTX,
        BLOCK_M=BM_KV,
        BLOCK_N=BN_KV,
        HEAD_DIM=HEAD_DIM,
        IS_CAUSAL=is_causal,
        num_warps=4 if BN_KV <= 64 else 8,
        num_stages=ST_KV,
    )

    _fa2_bwd_dq_kernel[(triton.cdiv(N_CTX, BM_Q), B * H)](
        q, k, v, sm_scale, do, dq, M, delta,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        H, N_CTX,
        BLOCK_M=BM_Q,
        BLOCK_N=BN_Q,
        HEAD_DIM=HEAD_DIM,
        IS_CAUSAL=is_causal,
        num_warps=4 if BM_Q <= 64 else 8,
        num_stages=ST_Q,
    )
    return dq, dk, dv


@_triton_fa2_bwd_op.register_fake
def _triton_fa2_bwd_fake(do, q, k, v, o, M, is_causal):
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


def _setup_context(ctx, inputs, output):
    q, k, v, is_causal = inputs
    o, M = output
    ctx.save_for_backward(q, k, v, o, M)
    ctx.is_causal = is_causal


def _backward(ctx, grad_o, grad_M):
    q, k, v, o, M = ctx.saved_tensors
    dq, dk, dv = _triton_fa2_bwd_op(grad_o, q, k, v, o, M, ctx.is_causal)
    return dq, dk, dv, None


_triton_fa2_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def triton_flash_attn_b200_compiled(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True
) -> torch.Tensor:
    o, _ = _triton_fa2_fwd_op(q, k, v, is_causal)
    return o

def triton_flash_attn_b200(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True
) -> torch.Tensor:
    return triton_flash_attn_b200_compiled(q, k, v, is_causal)

