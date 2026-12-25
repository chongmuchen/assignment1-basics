import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Normalize the last dimension and apply a learned gain."""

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
        print(self.weight.shape)
        print(self.weight)
        print("d_model:", d_model)

    def forward(self, x: Tensor) -> Tensor:
        x_float = x.float()
        inverse_rms = (x_float.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (x_float * inverse_rms * self.weight).to(x.dtype)
