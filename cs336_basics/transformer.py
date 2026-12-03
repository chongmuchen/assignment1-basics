from typing import Literal

import torch
from torch import Tensor, nn

from .embedding import Embedding
from .feed_forward import SiLUFeedForward, SwiGLU
from .linear import Linear
from .multihead_attention import CausalMultiHeadSelfAttention
from .rmsnorm import RMSNorm
from .rope import RotaryPositionalEmbedding

type Normalization = Literal["pre", "post", "none"]
type FeedForward = Literal["swiglu", "silu"]


def _identity(x: Tensor) -> Tensor:
    return x


class TransformerBlock(nn.Module):
    """A causal-attention residual block with configurable normalization and feed-forward layers."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        *,
        rope: RotaryPositionalEmbedding | None,
        normalization: Normalization = "pre",
        feed_forward: FeedForward = "swiglu",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if normalization not in ("pre", "post", "none"):
            raise ValueError(f"Unknown normalization: {normalization}")
        ffn_class = {"swiglu": SwiGLU, "silu": SiLUFeedForward}.get(feed_forward)
        if ffn_class is None:
            raise ValueError(f"Unknown feed-forward layer: {feed_forward}")
        self.normalization = normalization
        self.ln1 = _identity if normalization == "none" else RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, rope, device=device, dtype=dtype)
        self.ln2 = _identity if normalization == "none" else RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = ffn_class(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        if self.normalization == "post":
            x = self.ln1(x + self.attn(x))
            return self.ln2(x + self.ffn(x))
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class TransformerLM(nn.Module):
    """Decoder-only Transformer that predicts logits for the next token at every position."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int | None = None,
        rope_theta: float = 10000.0,
        *,
        normalization: Normalization = "pre",
        use_rope: bool = True,
        feed_forward: FeedForward = "swiglu",
        tie_embeddings: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or d_model <= 0 or d_model % num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        self.context_length = context_length
        rope = (
            RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
            if use_rope
            else None
        )
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            TransformerBlock(
                d_model, num_heads, d_ff, rope=rope, normalization=normalization,
                feed_forward=feed_forward, device=device, dtype=dtype,
            )
            for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype) if normalization == "pre" else _identity
        if tie_embeddings:
            # A unit-variance embedding row would give logits of scale sqrt(d_model).
            with torch.no_grad():
                self.token_embeddings.weight.mul_(d_model ** -0.5)
            self.lm_head = None
        else:
            self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: Tensor) -> Tensor:
        if not 1 <= token_ids.size(-1) <= self.context_length:
            raise ValueError(f"Token sequence length must be between 1 and {self.context_length}")
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        if self.lm_head is None:
            return x @ self.token_embeddings.weight.T
        return self.lm_head(x)
