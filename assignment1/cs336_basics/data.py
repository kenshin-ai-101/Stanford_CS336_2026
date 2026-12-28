from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(dataset) - context_length
    starts = np.random.randint(0, max_start, size=batch_size)
    x_np = np.stack([dataset[s : s + context_length] for s in starts])
    y_np = np.stack([dataset[s + 1 : s + context_length + 1] for s in starts])
    x = torch.as_tensor(x_np, dtype=torch.long).to(device)
    y = torch.as_tensor(y_np, dtype=torch.long).to(device)
    return x, y
