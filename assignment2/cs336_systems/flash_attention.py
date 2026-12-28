from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


class FlashAttentionPyTorch(torch.autograd.Function):
    """FlashAttention-2 implemented in pure PyTorch with tiled online softmax."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        batch_size, n_queries, d = q.shape
        n_keys = k.shape[1]
        scale = 1.0 / math.sqrt(d)

        b_q = min(32, n_queries)
        b_k = min(32, n_keys)

        o = torch.zeros_like(q)
        L = torch.empty((batch_size, n_queries), device=q.device, dtype=torch.float32)

        for q_start in range(0, n_queries, b_q):
            q_end = min(q_start + b_q, n_queries)
            q_tile = q[:, q_start:q_end, :]  # (B, B_q, D)
            q_len = q_end - q_start

            m_i = torch.full((batch_size, q_len, 1), float("-inf"), device=q.device, dtype=torch.float32)
            l_i = torch.zeros((batch_size, q_len, 1), device=q.device, dtype=torch.float32)
            o_i = torch.zeros((batch_size, q_len, d), device=q.device, dtype=torch.float32)

            q_idx = torch.arange(q_start, q_end, device=q.device)[None, :, None]

            for k_start in range(0, n_keys, b_k):
                k_end = min(k_start + b_k, n_keys)
                k_tile = k[:, k_start:k_end, :]  # (B, B_k, D)
                v_tile = v[:, k_start:k_end, :]  # (B, B_k, D)

                s_ij = torch.matmul(q_tile, k_tile.transpose(-2, -1)).to(torch.float32) * scale  # (B, B_q, B_k)

                if is_causal:
                    k_idx = torch.arange(k_start, k_end, device=q.device)[None, None, :]
                    s_ij = torch.where(q_idx >= k_idx, s_ij, -1e6)

                m_new = torch.maximum(m_i, s_ij.max(dim=-1, keepdim=True).values)
                p_tilde = torch.exp(s_ij - m_new)
                alpha = torch.exp(m_i - m_new)

                l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)
                o_i = alpha * o_i + torch.matmul(p_tilde, v_tile.to(torch.float32))
                m_i = m_new

            o[:, q_start:q_end, :] = (o_i / l_i).to(q.dtype)
            L[:, q_start:q_end] = (m_i + torch.log(l_i)).squeeze(-1)

        ctx.save_for_backward(q, k, v, o, L)
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, o, L = ctx.saved_tensors
        is_causal: bool = ctx.is_causal

        batch_size, n_queries, d = q.shape
        n_keys = k.shape[1]
        scale = 1.0 / math.sqrt(d)

        b_q = min(32, n_queries)
        b_k = min(32, n_keys)

        D = (o.to(torch.float32) * do.to(torch.float32)).sum(dim=-1, keepdim=True)  # (B, N_q, 1)

        dq = torch.zeros_like(q, dtype=torch.float32)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)

        for k_start in range(0, n_keys, b_k):
            k_end = min(k_start + b_k, n_keys)
            k_tile = k[:, k_start:k_end, :].to(torch.float32)
            v_tile = v[:, k_start:k_end, :].to(torch.float32)

            dk_tile = torch.zeros_like(k_tile)
            dv_tile = torch.zeros_like(v_tile)
            k_idx = torch.arange(k_start, k_end, device=q.device)[None, None, :]

            for q_start in range(0, n_queries, b_q):
                q_end = min(q_start + b_q, n_queries)
                q_tile = q[:, q_start:q_end, :].to(torch.float32)
                do_tile = do[:, q_start:q_end, :].to(torch.float32)
                l_tile = L[:, q_start:q_end].unsqueeze(-1)
                d_tile = D[:, q_start:q_end, :]

                s_ij = torch.matmul(q_tile, k_tile.transpose(-2, -1)) * scale
                if is_causal:
                    q_idx = torch.arange(q_start, q_end, device=q.device)[None, :, None]
                    s_ij = torch.where(q_idx >= k_idx, s_ij, -1e6)

                p_ij = torch.exp(s_ij - l_tile)
                dv_tile = dv_tile + torch.matmul(p_ij.transpose(-2, -1), do_tile)
                dp_ij = torch.matmul(do_tile, v_tile.transpose(-2, -1))
                ds_ij = p_ij * (dp_ij - d_tile) * scale

                dq[:, q_start:q_end, :] += torch.matmul(ds_ij, k_tile)
                dk_tile = dk_tile + torch.matmul(ds_ij.transpose(-2, -1), q_tile)

            dk[:, k_start:k_end, :] = dk_tile
            dv[:, k_start:k_end, :] = dv_tile

        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None


if _TRITON_AVAILABLE:

    @triton.jit
    def _flash_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        L_ptr,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kk,
        stride_kd,
        stride_vb,
        stride_vk,
        stride_vd,
        stride_ob,
        stride_oq,
        stride_od,
        stride_lb,
        stride_lq,
        N_QUERIES,
        N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        query_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D),
            strides=(stride_qq, stride_qd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0),
        )
        O_block_ptr = tl.make_block_ptr(
            O_ptr + batch_index * stride_ob,
            shape=(N_QUERIES, D),
            strides=(stride_oq, stride_od),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(query_tile_index * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )

        q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        o_acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
        l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
        m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

        q_offsets = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

        num_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
        for k_tile_idx in range(num_k_tiles):
            k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            s = tl.dot(q, tl.trans(k)) * scale
            k_offsets = k_tile_idx * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)

            if is_causal:
                causal_mask = q_offsets[:, None] >= k_offsets[None, :]
                s = tl.where(causal_mask, s, -1e6)

            valid_k = k_offsets[None, :] < N_KEYS
            s = tl.where(valid_k, s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=-1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)

            l_i = alpha * l_i + tl.sum(p, axis=-1)
            o_acc = alpha[:, None] * o_acc + tl.dot(p.to(v.dtype), v)
            m_i = m_new

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        o_out = o_acc / l_i[:, None]
        l_out = m_i + tl.log(l_i)

        tl.store(O_block_ptr, o_out.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
        tl.store(L_block_ptr, l_out, boundary_check=(0,))

    @triton.jit
    def _flash_bwd_dk_dv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        L_ptr,
        D_ptr,
        dO_ptr,
        dK_ptr,
        dV_ptr,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kk,
        stride_kd,
        stride_vb,
        stride_vk,
        stride_vd,
        stride_lb,
        stride_lq,
        stride_dob,
        stride_doq,
        stride_dod,
        stride_dkb,
        stride_dkk,
        stride_dkd,
        stride_dvb,
        stride_dvk,
        stride_dvd,
        N_QUERIES,
        N_KEYS,
        scale,
        D_HEAD: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        k_tile_idx = tl.program_id(0)
        batch_index = tl.program_id(1)

        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D_HEAD),
            strides=(stride_kk, stride_kd),
            offsets=(k_tile_idx * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D_HEAD),
            strides=(stride_vk, stride_vd),
            offsets=(k_tile_idx * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        dK_block_ptr = tl.make_block_ptr(
            dK_ptr + batch_index * stride_dkb,
            shape=(N_KEYS, D_HEAD),
            strides=(stride_dkk, stride_dkd),
            offsets=(k_tile_idx * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        dV_block_ptr = tl.make_block_ptr(
            dV_ptr + batch_index * stride_dvb,
            shape=(N_KEYS, D_HEAD),
            strides=(stride_dvk, stride_dvd),
            offsets=(k_tile_idx * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D_HEAD),
            strides=(stride_qq, stride_qd),
            offsets=(0, 0),
            block_shape=(Q_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        dO_block_ptr = tl.make_block_ptr(
            dO_ptr + batch_index * stride_dob,
            shape=(N_QUERIES, D_HEAD),
            strides=(stride_doq, stride_dod),
            offsets=(0, 0),
            block_shape=(Q_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(0,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
        D_block_ptr = tl.make_block_ptr(
            D_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(0,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )

        k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        dk_acc = tl.zeros((K_TILE_SIZE, D_HEAD), dtype=tl.float32)
        dv_acc = tl.zeros((K_TILE_SIZE, D_HEAD), dtype=tl.float32)
        k_offsets = k_tile_idx * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)

        num_q_tiles = tl.cdiv(N_QUERIES, Q_TILE_SIZE)
        for q_tile_idx in range(num_q_tiles):
            q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
            do = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
            l_i = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
            d_i = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")

            s = tl.dot(q, tl.trans(k)) * scale
            q_offsets = q_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            if is_causal:
                s = tl.where(q_offsets[:, None] >= k_offsets[None, :], s, -1e6)
            valid = (q_offsets[:, None] < N_QUERIES) & (k_offsets[None, :] < N_KEYS)
            p = tl.where(valid, tl.exp(s - l_i[:, None]), 0.0)

            dv_acc += tl.dot(tl.trans(p).to(do.dtype), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - d_i[:, None]) * scale
            dk_acc += tl.dot(tl.trans(ds).to(q.dtype), q)

            Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
            dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
            L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))
            D_block_ptr = D_block_ptr.advance((Q_TILE_SIZE,))

        tl.store(dK_block_ptr, dk_acc.to(dK_block_ptr.type.element_ty), boundary_check=(0, 1))
        tl.store(dV_block_ptr, dv_acc.to(dV_block_ptr.type.element_ty), boundary_check=(0, 1))

    @triton.jit
    def _flash_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        L_ptr,
        D_ptr,
        dO_ptr,
        dQ_ptr,
        stride_qb,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kk,
        stride_kd,
        stride_vb,
        stride_vk,
        stride_vd,
        stride_lb,
        stride_lq,
        stride_dob,
        stride_doq,
        stride_dod,
        stride_dqb,
        stride_dqq,
        stride_dqd,
        N_QUERIES,
        N_KEYS,
        scale,
        D_HEAD: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        q_tile_idx = tl.program_id(0)
        batch_index = tl.program_id(1)

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D_HEAD),
            strides=(stride_qq, stride_qd),
            offsets=(q_tile_idx * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        dO_block_ptr = tl.make_block_ptr(
            dO_ptr + batch_index * stride_dob,
            shape=(N_QUERIES, D_HEAD),
            strides=(stride_doq, stride_dod),
            offsets=(q_tile_idx * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        dQ_block_ptr = tl.make_block_ptr(
            dQ_ptr + batch_index * stride_dqb,
            shape=(N_QUERIES, D_HEAD),
            strides=(stride_dqq, stride_dqd),
            offsets=(q_tile_idx * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(q_tile_idx * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
        D_block_ptr = tl.make_block_ptr(
            D_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(q_tile_idx * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D_HEAD),
            strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D_HEAD),
            strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D_HEAD),
            order=(1, 0),
        )

        q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        do = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
        l_i = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
        d_i = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")
        dq_acc = tl.zeros((Q_TILE_SIZE, D_HEAD), dtype=tl.float32)
        q_offsets = q_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

        num_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
        for k_tile_idx in range(num_k_tiles):
            k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            s = tl.dot(q, tl.trans(k)) * scale
            k_offsets = k_tile_idx * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            if is_causal:
                s = tl.where(q_offsets[:, None] >= k_offsets[None, :], s, -1e6)
            valid = (q_offsets[:, None] < N_QUERIES) & (k_offsets[None, :] < N_KEYS)
            p = tl.where(valid, tl.exp(s - l_i[:, None]), 0.0)

            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - d_i[:, None]) * scale
            dq_acc += tl.dot(ds.to(k.dtype), k)

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        tl.store(dQ_block_ptr, dq_acc.to(dQ_block_ptr.type.element_ty), boundary_check=(0, 1))


class FlashAttentionTriton(torch.autograd.Function):
    """FlashAttention-2 implemented with Triton forward and backward kernels."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if not _TRITON_AVAILABLE:
            raise RuntimeError("Triton is not installed; CUDA + Triton are required for FlashAttentionTriton.")

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        batch_size, n_queries, d = q.shape
        n_keys = k.shape[1]
        scale = 1.0 / math.sqrt(d)

        q_tile_size = 32 if d >= 128 else 64
        k_tile_size = 32 if d >= 128 else 64

        o = torch.empty_like(q)
        L = torch.empty((batch_size, n_queries), device=q.device, dtype=torch.float32)

        grid = (triton.cdiv(n_queries, q_tile_size), batch_size)
        _flash_fwd_kernel[grid](
            q,
            k,
            v,
            o,
            L,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            L.stride(0),
            L.stride(1),
            n_queries,
            n_keys,
            scale,
            D=d,
            Q_TILE_SIZE=q_tile_size,
            K_TILE_SIZE=k_tile_size,
            is_causal=is_causal,
        )

        ctx.save_for_backward(q, k, v, o, L)
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        if not _TRITON_AVAILABLE:
            raise RuntimeError("Triton is not installed; CUDA + Triton are required for FlashAttentionTriton.")

        q, k, v, o, L = ctx.saved_tensors
        is_causal: bool = ctx.is_causal
        do = do.contiguous()

        batch_size, n_queries, d = q.shape
        n_keys = k.shape[1]
        scale = 1.0 / math.sqrt(d)

        D_vec = (o.to(torch.float32) * do.to(torch.float32)).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        q_tile_size = 32
        k_tile_size = 32

        grid_k = (triton.cdiv(n_keys, k_tile_size), batch_size)
        _flash_bwd_dk_dv_kernel[grid_k](
            q,
            k,
            v,
            L,
            D_vec,
            do,
            dk,
            dv,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            L.stride(0),
            L.stride(1),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            n_queries,
            n_keys,
            scale,
            D_HEAD=d,
            Q_TILE_SIZE=q_tile_size,
            K_TILE_SIZE=k_tile_size,
            is_causal=is_causal,
        )

        grid_q = (triton.cdiv(n_queries, q_tile_size), batch_size)
        _flash_bwd_dq_kernel[grid_q](
            q,
            k,
            v,
            L,
            D_vec,
            do,
            dq,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            L.stride(0),
            L.stride(1),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            n_queries,
            n_keys,
            scale,
            D_HEAD=d,
            Q_TILE_SIZE=q_tile_size,
            K_TILE_SIZE=k_tile_size,
            is_causal=is_causal,
        )

        return dq, dk, dv, None

