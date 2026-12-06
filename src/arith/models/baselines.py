"""Non-transformer baselines for Experiment 1 (modular addition).

Both take the same input as the transformer ([B, T] token ids) and return
[B, T, vocab] logits where position t depends only on tokens 0..t, so the same
loss, masking and training loop apply unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalMLP(nn.Module):
    """Position t sees the concatenated embeddings of tokens 0..t, zeros for t+1..max_len-1.

    For modular addition the prompt is fixed length, so this is an ordinary MLP
    on the concatenated (a, b) embeddings, with the extra positions masked to
    keep it causal.
    """

    def __init__(self, vocab_size: int, max_len: int, d_embed: int = 128, d_hidden: int = 512, n_hidden: int = 2):
        super().__init__()
        self.max_len = max_len
        self.d_embed = d_embed
        self.emb = nn.Embedding(vocab_size, d_embed)
        layers: list[nn.Module] = []
        d_in = max_len * d_embed
        for _ in range(n_hidden):
            layers += [nn.Linear(d_in, d_hidden), nn.GELU()]
            d_in = d_hidden
        layers.append(nn.Linear(d_in, vocab_size))
        self.net = nn.Sequential(*layers)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        e = F.pad(self.emb(input_ids), (0, 0, 0, self.max_len - T))  # [B, L, d]
        visible = torch.tril(torch.ones(T, self.max_len, dtype=e.dtype, device=e.device))  # [T, L]
        prefixes = visible[None, :, :, None] * e[:, None, :, :]  # [B, T, L, d]
        return self.net(prefixes.reshape(B, T, self.max_len * self.d_embed))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMBaseline(nn.Module):
    """Embedding -> multi-layer LSTM -> linear head. Uses nn.LSTM (the hand-written rule covers the main model only)."""

    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.emb(input_ids))
        return self.head(h)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
