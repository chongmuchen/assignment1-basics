"""Numerically stable cross-entropy over the final vocabulary axis."""

import torch
from torch import Tensor


def cross_entropy(inputs: Tensor, targets: Tensor) -> Tensor:
    """Compute mean negative log-likelihood across all batch dimensions."""
    if inputs.dtype in (torch.float16, torch.bfloat16):
        inputs = inputs.float()
    shifted = inputs - inputs.amax(dim=-1, keepdim=True)
    log_normalizer = shifted.exp().sum(dim=-1).log()
    correct_logits = shifted.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return (log_normalizer - correct_logits).mean()
