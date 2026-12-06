"""Positional encodings, written by hand.

- learned:    a trainable table of max_len vectors, added to token embeddings.
              Positions past max_len raise; positions never seen in training
              keep their random init (the point of the length-generalization study).
- sinusoidal: the fixed sin/cos table of Vaswani et al. (2017), added to token
              embeddings. Defined for any length.
- rope:       rotary embedding (Su et al., 2021), applied to queries and keys
              inside attention. Uses the rotate-half layout (first half of each
              head's dims pairs with the second half).
- none:       no positional signal (NoPE); the causal mask is the only source
              of order information.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

PosEncoding = Literal["learned", "sinusoidal", "rope", "none"]
POS_ENCODINGS: tuple[PosEncoding, ...] = ("learned", "sinusoidal", "rope", "none")


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.max_len = max_len
        self.weight = nn.Parameter(torch.empty(max_len, d_model))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.max_len:
            raise ValueError(f"sequence length {seq_len} exceeds learned max_len {self.max_len}")
        return self.weight[:seq_len]


def sinusoidal_table(seq_len: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """[seq_len, d_model] with PE[p, 2i] = sin(p / base^(2i/d)), PE[p, 2i+1] = cos(same)."""
    if d_model % 2:
        raise ValueError(f"sinusoidal encoding needs an even d_model, got {d_model}")
    pos = torch.arange(seq_len, dtype=torch.float32)[:, None]
    inv_freq = torch.exp(-math.log(base) * torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)
    angles = pos * inv_freq
    table = torch.empty(seq_len, d_model)
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles)
    return table


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.base = base

    def forward(self, seq_len: int) -> torch.Tensor:
        return sinusoidal_table(seq_len, self.d_model, self.base)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotates each (i, i + head_dim/2) pair of q and k by angle pos * base^(-2i/head_dim)."""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, self.inv_freq)  # [T, head_dim/2]
        angles = torch.cat((angles, angles), dim=-1)  # [T, head_dim]
        return angles.cos(), angles.sin()

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: [B, H, T, head_dim]. Rotation is done in float32, then cast back."""
        cos, sin = self.cos_sin(q.shape[-2], q.device)
        qf, kf = q.float(), k.float()
        q_rot = qf * cos + rotate_half(qf) * sin
        k_rot = kf * cos + rotate_half(kf) * sin
        return q_rot.to(q.dtype), k_rot.to(k.dtype)
