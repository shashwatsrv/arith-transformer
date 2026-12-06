"""Positional encodings, written by hand.

- learned:    a trainable table of max_len vectors, added to token embeddings.
              Positions past the table raise; positions never seen in training
              keep their random init (the point of the length-generalization study).
- sinusoidal: the fixed sin/cos encoding of Vaswani et al. (2017), added to token
              embeddings. Defined for any position.
- rope:       rotary embedding (Su et al., 2021), applied to queries and keys
              inside attention. Uses the rotate-half layout (first half of each
              head's dims pairs with the second half).
- none:       no positional signal (NoPE); the causal mask is the only source
              of order information.

Every encoding takes explicit positions: a [T] tensor (shared by the batch,
normally 0..T-1) or a [B, T] tensor (one set per sequence). The latter is what
randomized position ids (Ruoss et al., 2023) use: `random_position_ids` draws a
sorted random subset of [0, max_position) for each sequence.

`AbacusEmbedding` (McLeish et al., 2024) is separate from the encodings above:
it embeds each digit's index within its own number and is added on top.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

PosEncoding = Literal["learned", "sinusoidal", "rope", "none"]
POS_ENCODINGS: tuple[PosEncoding, ...] = ("learned", "sinusoidal", "rope", "none")


def random_position_ids(
    lengths: torch.Tensor,
    width: int,
    max_position: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """[B, width]: row i holds a sorted, uniformly random subset of size lengths[i] of [0, max_position).

    Each row is sampled for its own length, so a sequence gets the same distribution of
    positions whether it sits in a padded batch or alone. Columns past lengths[i] (padding)
    are filled with max_position - 1; causality keeps real tokens from seeing them.
    """
    if width > max_position:
        raise ValueError(f"sequence length {width} exceeds max_position {max_position}")
    device = lengths.device
    scores = torch.rand(lengths.shape[0], max_position, device=device, generator=generator)
    top = scores.topk(width, dim=1).indices  # in random order: any first-k columns are a uniform k-subset
    keep = torch.arange(width, device=device)[None, :] < lengths[:, None]
    return torch.where(keep, top, max_position).sort(dim=1).values.clamp_max(max_position - 1)


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.max_len = max_len
        self.weight = nn.Parameter(torch.empty(max_len, d_model))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """positions: [T] or [B, T] long -> [T, d] or [B, T, d]."""
        if positions.numel() and int(positions.max()) >= self.max_len:
            raise ValueError(f"position {int(positions.max())} exceeds learned table of size {self.max_len}")
        return self.weight[positions]


def sinusoidal_encoding(positions: torch.Tensor, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """[..., d_model] with PE[p, 2i] = sin(p / base^(2i/d)), PE[p, 2i+1] = cos(same)."""
    if d_model % 2:
        raise ValueError(f"sinusoidal encoding needs an even d_model, got {d_model}")
    inv_freq = torch.exp(-math.log(base) * torch.arange(0, d_model, 2, dtype=torch.float32, device=positions.device) / d_model)
    angles = positions.float()[..., None] * inv_freq
    out = torch.empty(*positions.shape, d_model, device=positions.device)
    out[..., 0::2] = torch.sin(angles)
    out[..., 1::2] = torch.cos(angles)
    return out


def sinusoidal_table(seq_len: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """[seq_len, d_model]: the encoding at positions 0..seq_len-1."""
    return sinusoidal_encoding(torch.arange(seq_len), d_model, base)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.base = base

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return sinusoidal_encoding(positions, self.d_model, self.base)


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

    def cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions [T] -> [T, head_dim]; positions [B, T] -> [B, 1, T, head_dim] (broadcasts over heads)."""
        angles = positions.float()[..., None] * self.inv_freq  # [..., T, head_dim/2]
        angles = torch.cat((angles, angles), dim=-1)
        if angles.dim() == 3:
            angles = angles.unsqueeze(1)
        return angles.cos(), angles.sin()

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: [B, H, T, head_dim]. positions default to 0..T-1. Rotation is done in float32."""
        if positions is None:
            positions = torch.arange(q.shape[-2], device=q.device)
        cos, sin = self.cos_sin(positions)
        qf, kf = q.float(), k.float()
        q_rot = qf * cos + rotate_half(qf) * sin
        k_rot = kf * cos + rotate_half(kf) * sin
        return q_rot.to(q.dtype), k_rot.to(k.dtype)


class AbacusEmbedding(nn.Module):
    """Embedding of each digit's index within its own number (McLeish et al., 2024).

    Index 1 is the first written digit of a number, 2 the next, and so on; non-digit
    tokens get index 0. In reversed order this aligns digits of equal significance
    across both operands and the answer. During training a random offset in
    [0, max_offset] (one per sequence) is added to every digit index, so indices
    beyond the training lengths get trained; at eval the offset is 0.
    """

    def __init__(self, size: int, d_model: int, digit_ids: Sequence[int], max_offset: int):
        super().__init__()
        self.size = size
        self.max_offset = max_offset
        self.emb = nn.Embedding(size, d_model)
        self.register_buffer("digit_ids", torch.tensor(list(digit_ids), dtype=torch.long), persistent=False)

    def indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[B, T] long: 1-based index within the current run of digits, 0 for non-digits."""
        is_digit = torch.isin(input_ids, self.digit_ids)
        count = is_digit.long().cumsum(dim=1)
        # the running count at the last non-digit token before (or at) each position
        reset = torch.where(is_digit, torch.zeros_like(count), count).cummax(dim=1).values
        return (count - reset) * is_digit

    def forward(self, input_ids: torch.Tensor, offset: torch.Tensor | None = None) -> torch.Tensor:
        idx = self.indices(input_ids)
        if offset is None:
            if self.training and self.max_offset > 0:
                offset = torch.randint(0, self.max_offset + 1, (input_ids.shape[0],), device=input_ids.device)
            else:
                offset = torch.zeros(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
        idx = torch.where(idx > 0, idx + offset[:, None], idx)
        if idx.numel() and int(idx.max()) >= self.size:
            raise ValueError(f"Abacus index {int(idx.max())} exceeds table of size {self.size}")
        return self.emb(idx)
