"""Rotary position embedding, HF Llama ``rotate_half`` convention (NOT interleaved).

The head dimension is split into two halves; frequency ``i`` rotates the pair
``(x[i], x[i + head_dim/2])``. ``inv_freq``, ``cos`` and ``sin`` are computed exactly as HF's
default rope (int64 ``arange`` cast to float, outer product, ``cat(freqs, freqs)``) and stored as
non-persistent buffers, so they never appear in the state dict.
"""

from __future__ import annotations

import torch
from torch import nn


def rope_inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    exponent = torch.arange(0, head_dim, 2, dtype=torch.int64).to(torch.float32) / head_dim
    return 1.0 / (theta**exponent)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        inv_freq = rope_inv_freq(head_dim, theta)
        positions = torch.arange(max_seq_len, dtype=torch.int64).to(torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [T, head_dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(
        self, seq_len: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(cos, sin)`` for positions ``0..seq_len-1``, each ``[seq_len, head_dim]``."""
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        cos, sin = self.cos[:seq_len], self.sin[:seq_len]
        return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q``/``k`` shaped ``[B, H, T, head_dim]`` with ``cos``/``sin`` ``[T, head_dim]``."""
    cos = cos[None, None]
    sin = sin[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
