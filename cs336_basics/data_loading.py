"""Sample next-token training windows from a NumPy array or memory map."""

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor


def get_batch(
    dataset: NDArray, batch_size: int, context_length: int, device: str | torch.device
) -> tuple[Tensor, Tensor]:
    """Sample start positions uniformly, then shift each window to make targets."""
    if dataset.ndim != 1 or not np.issubdtype(dataset.dtype, np.integer):
        raise ValueError("Expected a one-dimensional integer dataset")
    if batch_size < 1 or not 1 <= context_length < len(dataset):
        raise ValueError("Expected positive batch size and context length shorter than the dataset")

    starts = np.random.randint(0, len(dataset) - context_length, size=batch_size)
    positions = starts[:, None] + np.arange(context_length + 1)
    windows = torch.as_tensor(np.asarray(dataset[positions], dtype=np.int64), device=device)
    return windows[:, :-1], windows[:, 1:]
