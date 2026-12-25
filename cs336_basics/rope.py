import torch
from torch import Tensor, nn


class RotaryPositionalEmbedding(nn.Module):
    """Rotate adjacent feature pairs by angles indexed by token position."""

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if d_k <= 0 or d_k % 2:
            raise ValueError("RoPE requires an even, positive feature dimension")
        if theta <= 0 or max_seq_len <= 0:
            raise ValueError("RoPE requires a positive theta and maximum sequence length")
        exponents = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = positions[:, None] * theta ** (-exponents)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        cosine = self.cosine[token_positions]
        sine = self.sine[token_positions]
        even, odd = x[..., ::2], x[..., 1::2]
        rotated_even = even * cosine - odd * sine
        rotated_odd = odd * cosine + even * sine
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(x.dtype)
