"""Global L2 gradient clipping."""

from collections.abc import Iterable

import torch


@torch.no_grad()
def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Scale the gradients in place if their combined norm reaches the limit."""
    if max_l2_norm < 0:
        raise ValueError("The norm limit must be nonnegative")
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return

    device = gradients[0].device
    norms = []
    for gradient in gradients:
        dtype = torch.float32 if gradient.dtype in (torch.float16, torch.bfloat16) else gradient.dtype
        norms.append(torch.linalg.vector_norm(gradient, dtype=dtype).to(device))
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    scale = torch.where(total_norm < max_l2_norm, 1.0, max_l2_norm / (total_norm + 1e-6))
    for gradient in gradients:
        gradient.mul_(scale.to(gradient.device))
