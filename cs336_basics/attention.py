import math

import torch
from torch import Tensor


def softmax(x: Tensor, dim: int) -> Tensor:
    """Normalize scores along one dimension using a stable maximum shift."""
    scores = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    maximum = scores.amax(dim=dim, keepdim=True)
    maximum = maximum.masked_fill(maximum == -torch.inf, 0)
    numerators = (scores - maximum).exp()
    # With a finite maximum at least one exp is 1. An all-masked row stays zero.
    denominator = numerators.sum(dim=dim, keepdim=True).clamp_min(1)
    return (numerators / denominator).to(x.dtype)


def scaled_dot_product_attention(queries: Tensor, keys: Tensor, values: Tensor, mask: Tensor | None = None) -> Tensor:
    """Attend over keys and mix values. True in the mask allows attention."""
    scores = queries @ keys.transpose(-1, -2) / math.sqrt(queries.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    return softmax(scores, dim=-1) @ values
