import torch
from torch import Tensor, nn


class LayerNorm(nn.Module):
    """Normalize each vector along its last dimension, then apply a learned scale and bias."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.size(-1) != self.weight.numel():
            raise ValueError(f"Expected last dimension {self.weight.numel()}, got shape {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError("LayerNorm expects floating-point inputs")

        # Compute low-precision statistics in float32 without downcasting float64 inputs.
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        centered = values - values.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        normalized = centered * (variance + self.eps).rsqrt()
        return (normalized * self.weight + self.bias).to(x.dtype)
