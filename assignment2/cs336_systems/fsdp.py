from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from cs336_basics.model import Embedding as BasicsEmbedding
from cs336_basics.model import Linear as BasicsLinear

_LINEAR_TYPES = (BasicsLinear, nn.Linear)
_EMBEDDING_TYPES = (BasicsEmbedding, nn.Embedding)
_SHARDED_MODULE_TYPES = _LINEAR_TYPES + _EMBEDDING_TYPES


@dataclass
class _ShardMeta:
    orig_shape: torch.Size
    orig_numel: int
    shard_size: int
    padded_size: int
    master_dtype: torch.dtype
    saved_shard: torch.Tensor | None = None


class FSDP(nn.Module):
    """Fully Sharded Data Parallel wrapper with optional mixed-precision compute_dtype."""

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self._rank = dist.get_rank()
        self._world_size = dist.get_world_size()
        self._shard_meta: dict[int, _ShardMeta] = {}
        self._replicated_handles: list[tuple[dist.Work, torch.nn.Parameter]] = []

        # Broadcast all parameters and buffers from rank 0 so all ranks start identically
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        for buf in self.module.buffers():
            dist.broadcast(buf.data, src=0)

        # Shard Linear and Embedding weights; replicate other parameters (e.g. RMSNorm)
        sharded_param_ids: set[int] = set()
        for mod in self.module.modules():
            if not isinstance(mod, _SHARDED_MODULE_TYPES):
                continue
            param = mod.weight
            if id(param) in sharded_param_ids:
                continue
            sharded_param_ids.add(id(param))

            orig_shape = param.data.shape
            orig_numel = param.data.numel()
            shard_size = math.ceil(orig_numel / self._world_size)
            padded_size = shard_size * self._world_size
            master_dtype = param.data.dtype

            flat = param.data.reshape(-1)
            if padded_size > orig_numel:
                flat = torch.cat([flat, torch.zeros(padded_size - orig_numel, dtype=master_dtype, device=flat.device)])
            start = self._rank * shard_size
            local_shard = flat[start : start + shard_size].clone()
            param.data = local_shard

            meta = _ShardMeta(
                orig_shape=orig_shape,
                orig_numel=orig_numel,
                shard_size=shard_size,
                padded_size=padded_size,
                master_dtype=master_dtype,
            )
            self._shard_meta[id(param)] = meta

            self._register_sharded_hooks(mod, param, meta)

        # Register gradient all-reduce hooks on replicated trainable parameters
        seen_replicated: set[int] = set()
        for param in self.module.parameters():
            if not param.requires_grad or id(param) in sharded_param_ids or id(param) in seen_replicated:
                continue
            seen_replicated.add(id(param))
            param.register_post_accumulate_grad_hook(self._make_replicated_grad_hook())

    def _all_gather_param(self, shard: torch.Tensor, meta: _ShardMeta, cast_to_compute: bool) -> torch.Tensor:
        comm_tensor = shard.to(self.compute_dtype) if (cast_to_compute and self.compute_dtype is not None) else shard
        gathered = [torch.empty_like(comm_tensor) for _ in range(self._world_size)]
        dist.all_gather(gathered, comm_tensor)
        full_flat = torch.cat(gathered, dim=0)
        return full_flat[: meta.orig_numel].view(meta.orig_shape)

    def _reduce_scatter_grad(self, full_grad: torch.Tensor, meta: _ShardMeta) -> torch.Tensor:
        flat = full_grad.reshape(-1)
        if meta.padded_size > meta.orig_numel:
            flat = torch.cat([flat, torch.zeros(meta.padded_size - meta.orig_numel, dtype=flat.dtype, device=flat.device)])

        if dist.get_backend() == "nccl":
            local_grad = torch.empty(meta.shard_size, dtype=flat.dtype, device=flat.device)
            dist.reduce_scatter_tensor(local_grad, flat.contiguous(), op=dist.ReduceOp.SUM)
        else:
            # Gloo does not support reduce_scatter; reduce each shard to its owning rank
            reduced = flat.clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            start = self._rank * meta.shard_size
            local_grad = reduced[start : start + meta.shard_size]

        return local_grad.to(meta.master_dtype).div_(self._world_size)

    def _register_sharded_hooks(self, mod: nn.Module, param: nn.Parameter, meta: _ShardMeta) -> None:
        is_linear = isinstance(mod, _LINEAR_TYPES)

        def fwd_pre_hook(m, inp):
            meta.saved_shard = param.data
            param.data = self._all_gather_param(meta.saved_shard, meta, cast_to_compute=True)

        def fwd_post_hook(m, inp, out):
            if meta.saved_shard is not None:
                param.data = meta.saved_shard
                meta.saved_shard = None
            if not is_linear and isinstance(out, torch.Tensor) and out.requires_grad:

                def _emb_bwd_hook(grad_out):
                    meta.saved_shard = param.data
                    target_dtype = self.compute_dtype if self.compute_dtype is not None else meta.master_dtype
                    param.data = torch.empty(meta.orig_shape, dtype=target_dtype, device=meta.saved_shard.device)
                    param.grad = None
                    return grad_out

                out.register_hook(_emb_bwd_hook)

        mod.register_forward_pre_hook(fwd_pre_hook)
        mod.register_forward_hook(fwd_post_hook)

        # Linear backward needs the full weight to compute grad_input;
        # Embedding backward only scatters grad_output and does not read weight.data.
        if is_linear:

            def bwd_pre_hook(m, grad_output):
                meta.saved_shard = param.data
                param.data = self._all_gather_param(meta.saved_shard, meta, cast_to_compute=True)
                param.grad = None

            mod.register_full_backward_pre_hook(bwd_pre_hook)

        def grad_hook(p: nn.Parameter):
            full_grad = p.grad
            if meta.saved_shard is not None:
                p.data = meta.saved_shard
                meta.saved_shard = None
            if full_grad is not None:
                p.grad = self._reduce_scatter_grad(full_grad, meta)

        if param.requires_grad:
            param.register_post_accumulate_grad_hook(grad_hook)

    def _make_replicated_grad_hook(self):
        def hook(param: torch.nn.Parameter) -> None:
            if param.grad is not None:
                handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
                self._replicated_handles.append((handle, param))

        return hook

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        for handle, param in self._replicated_handles:
            handle.wait()
            if param.grad is not None:
                param.grad.div_(self._world_size)
        self._replicated_handles.clear()

    def gather_full_params(self) -> dict[str, torch.Tensor]:
        full_params: dict[str, torch.Tensor] = {}
        for name, param in self.module.named_parameters():
            meta = self._shard_meta.get(id(param))
            if meta is not None:
                shard = meta.saved_shard if meta.saved_shard is not None else param.data
                full_params[name] = self._all_gather_param(shard, meta, cast_to_compute=False)
            else:
                full_params[name] = param.data.clone()
        return full_params

