from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn


class DDP(nn.Module):
    """Distributed Data Parallel container overlapping individual parameter gradient all-reduce with backward."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self._handles: list[tuple[dist.Work, torch.nn.Parameter]] = []

        # Broadcast initial parameters and buffers from rank 0
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        for buf in self.module.buffers():
            dist.broadcast(buf.data, src=0)

        # Register post-accumulate-grad hooks on unique trainable parameters
        seen: set[int] = set()
        for param in self.module.parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            param.register_post_accumulate_grad_hook(self._make_grad_hook())

    def _make_grad_hook(self):
        def hook(param: torch.nn.Parameter) -> None:
            if param.grad is not None:
                handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
                self._handles.append((handle, param))

        return hook

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        world_size = dist.get_world_size()
        for handle, param in self._handles:
            handle.wait()
            if param.grad is not None:
                param.grad.div_(world_size)
        self._handles.clear()

