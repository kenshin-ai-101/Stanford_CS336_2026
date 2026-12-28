from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist


class ShardedOptimizer(torch.optim.Optimizer):
    """Optimizer wrapper that shards optimizer state across ranks (ZeRO Stage 1)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        optimizer_cls: type[torch.optim.Optimizer],
        **kwargs: Any,
    ):
        self._optimizer_cls = optimizer_cls
        self._optimizer_kwargs = kwargs
        self._rank = dist.get_rank()
        self._world_size = dist.get_world_size()
        self._local_optimizer: torch.optim.Optimizer | None = None
        self._param_to_owner: dict[int, int] = {}
        self._all_params: list[torch.nn.Parameter] = []
        self._rank_loads: list[int] = [0] * self._world_size

        super().__init__(params, {})

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)

        local_params: list[torch.Tensor] = []
        for param in param_group["params"]:
            pid = id(param)
            if pid not in self._param_to_owner:
                # Assign parameter to the rank with the smallest current element load
                owner = min(range(self._world_size), key=lambda r: self._rank_loads[r])
                self._param_to_owner[pid] = owner
                self._rank_loads[owner] += param.numel()
                self._all_params.append(param)
            if self._param_to_owner[pid] == self._rank:
                local_params.append(param)

        if local_params:
            local_group = {k: v for k, v in param_group.items() if k != "params"}
            local_group["params"] = local_params
            if self._local_optimizer is None:
                self._local_optimizer = self._optimizer_cls([local_group], **self._optimizer_kwargs)
            else:
                self._local_optimizer.add_param_group(local_group)

    def step(self, closure=None, **kwargs: Any):
        loss = None
        if self._local_optimizer is not None:
            loss = self._local_optimizer.step(closure=closure, **kwargs)
        elif closure is not None:
            with torch.enable_grad():
                loss = closure()

        for param in self._all_params:
            owner = self._param_to_owner[id(param)]
            dist.broadcast(param.data, src=owner)

        return loss

