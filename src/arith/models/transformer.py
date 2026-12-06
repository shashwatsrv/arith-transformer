"""Decoder-only, pre-norm transformer built from the hand-written blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .attention import MLP, CausalSelfAttention, LayerNorm
from .positional import (
    POS_ENCODINGS,
    LearnedPositionalEmbedding,
    PosEncoding,
    RotaryEmbedding,
    SinusoidalPositionalEncoding,
)


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_mlp: int | None = None  # defaults to 4 * d_model
    pos_encoding: PosEncoding = "learned"
    max_len: int = 64  # only used by the learned table
    dropout: float = 0.0
    tie_embeddings: bool = False

    def __post_init__(self):
        if self.pos_encoding not in POS_ENCODINGS:
            raise ValueError(f"pos_encoding must be one of {POS_ENCODINGS}, got {self.pos_encoding!r}")
        if self.d_mlp is None:
            self.d_mlp = 4 * self.d_model


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig, rope: RotaryEmbedding | None):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout, rope)
        self.ln2 = LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_mlp, cfg.dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        a = self.attn(self.ln1(x), return_attn=return_attn)
        a, attn = a if return_attn else (a, None)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return (x, attn) if return_attn else x


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb: nn.Module | None = None
        rope = None
        if cfg.pos_encoding == "learned":
            self.pos_emb = LearnedPositionalEmbedding(cfg.max_len, cfg.d_model)
        elif cfg.pos_encoding == "sinusoidal":
            self.pos_emb = SinusoidalPositionalEncoding(cfg.d_model)
        elif cfg.pos_encoding == "rope":
            rope = RotaryEmbedding(cfg.d_model // cfg.n_heads)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, rope) for _ in range(cfg.n_layers))
        self.ln_f = LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        # GPT-2 style: N(0, 0.02), zero biases, residual output projections scaled by 1/sqrt(2 * n_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out.weight, std=resid_std)
            nn.init.normal_(block.mlp.fc_out.weight, std=resid_std)

    def forward(self, input_ids: torch.Tensor, return_attn: bool = False):
        """input_ids: [B, T] -> logits [B, T, vocab]; with return_attn also a list of [B, H, T, T] per layer."""
        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            x = x + self.pos_emb(input_ids.shape[1]).to(x.device, x.dtype)
        x = self.drop(x)
        attns = []
        for block in self.blocks:
            if return_attn:
                x, a = block(x, return_attn=True)
                attns.append(a)
            else:
                x = block(x)
        logits = self.head(self.ln_f(x))
        return (logits, attns) if return_attn else logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
