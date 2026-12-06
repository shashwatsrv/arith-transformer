"""Hand-written building blocks: LayerNorm, causal multi-head attention, MLP.

No nn.MultiheadAttention, no F.scaled_dot_product_attention. Softmax and
normalization statistics are computed in float32 so the blocks are safe under
fp16/bf16 autocast.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .positional import RotaryEmbedding


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        var = xf.var(dim=-1, keepdim=True, unbiased=False)
        y = (xf - mean) * torch.rsqrt(var + self.eps)
        return (y * self.weight.float() + self.bias.float()).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, rope: RotaryEmbedding | None = None):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} is not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rope = rope

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None, return_attn: bool = False):
        """x: [B, T, d_model]; positions ([T] or [B, T]) are used only by RoPE.

        Returns [B, T, d_model], plus [B, H, T, T] weights if return_attn.
        """
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        # [B, T, D] -> [B, H, T, head_dim]
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        if self.rope is not None:
            q, k = self.rope(q, k, positions)

        scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
        attn = F.softmax(scores, dim=-1).to(v.dtype)

        y = self.attn_drop(attn) @ v  # [B, H, T, head_dim]
        y = y.transpose(1, 2).reshape(B, T, D)
        y = self.resid_drop(self.out(y))
        return (y, attn) if return_attn else y


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, dropout: float = 0.0):
        super().__init__()
        self.fc_in = nn.Linear(d_model, d_mlp)
        self.fc_out = nn.Linear(d_mlp, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc_out(F.gelu(self.fc_in(x))))
