import torch
from torch import Tensor, nn

from .attention import scaled_dot_product_attention
from .linear import Linear
from .rope import RotaryPositionalEmbedding


class CausalMultiHeadSelfAttention(nn.Module):
    """Project all heads together and attend only to the current and earlier tokens."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or d_model <= 0 or d_model % num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def _split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        queries = self._split_heads(self.q_proj(x))
        keys = self._split_heads(self.k_proj(x))
        values = self._split_heads(self.v_proj(x))

        sequence_indices = torch.arange(x.size(-2), device=x.device)
        if self.rope is not None:
            positions = sequence_indices if token_positions is None else token_positions
            # Add a singleton head dimension so each head uses the same token positions.
            positions = positions.unsqueeze(-2)
            queries = self.rope(queries, positions)
            keys = self.rope(keys, positions)

        causal_mask = sequence_indices[None, :] <= sequence_indices[:, None]
        heads = scaled_dot_product_attention(queries, keys, values, causal_mask)
        return self.output_proj(heads.transpose(-3, -2).flatten(-2))
