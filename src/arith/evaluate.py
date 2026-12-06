"""Evaluation: loss and exact-match accuracy, plus greedy generation.

Exact match under greedy decoding equals teacher-forced exact match: if every
answer token (and <eos>) is the argmax given the correct prefix, greedy
decoding reproduces exactly that sequence, and vice versa. `evaluate` uses
this to score a set in one forward pass per batch. `greedy_generate` produces
the model's actual outputs, which error analysis needs (after the first wrong
token, teacher forcing no longer shows what the model would write).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .data.torch_data import IGNORE_INDEX


def autocast(device: torch.device, dtype: torch.dtype | None):
    return torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)


def exact_match(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """[B] bool: every supervised position predicted correctly."""
    ok = (logits.argmax(-1) == targets) | (targets == IGNORE_INDEX)
    return ok.all(dim=1)


def take(data: dict[str, torch.Tensor], idx: torch.Tensor | slice) -> tuple[torch.Tensor, torch.Tensor]:
    """Select rows and trim the shared padding columns to the longest selected sequence."""
    width = int(data["lengths"][idx].max())
    return data["input_ids"][idx, :width], data["targets"][idx, :width]


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: dict[str, torch.Tensor],
    batch_size: int = 2048,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Mean per-token loss over supervised tokens, and exact-match accuracy per example."""
    was_training = model.training
    model.eval()
    n = data["input_ids"].shape[0]
    loss_sum, n_tokens, n_correct = 0.0, 0, 0
    for start in range(0, n, batch_size):
        x, y = take(data, slice(start, start + batch_size))
        with autocast(x.device, amp_dtype):
            logits = model(x)
        logits = logits.float()
        loss_sum += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX, reduction="sum").item()
        n_tokens += int((y != IGNORE_INDEX).sum())
        n_correct += int(exact_match(logits, y).sum())
    model.train(was_training)
    return {"loss": loss_sum / n_tokens, "acc": n_correct / n}


@torch.no_grad()
def greedy_generate(
    model: nn.Module,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    eos_id: int,
    pad_id: int,
    device: torch.device | str = "cpu",
    batch_size: int = 1024,
    amp_dtype: torch.dtype | None = None,
) -> list[list[int]]:
    """Greedy continuation of each prompt, up to and including <eos> (or max_new_tokens).

    Prompts are grouped by length so no batch needs padding.
    """
    was_training = model.training
    model.eval()
    device = torch.device(device)
    out: list[list[int]] = [[] for _ in prompts]
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    for plen, idxs in by_len.items():
        for c in range(0, len(idxs), batch_size):
            chunk = idxs[c : c + batch_size]
            x = torch.tensor([list(prompts[i]) for i in chunk], dtype=torch.long, device=device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for _ in range(max_new_tokens):
                with autocast(device, amp_dtype):
                    nxt = model(x)[:, -1].argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
                x = torch.cat([x, nxt[:, None]], dim=1)
                done |= nxt == eos_id
                if bool(done.all()):
                    break
            for i, gen in zip(chunk, x[:, plen:].tolist()):
                out[i] = gen[: gen.index(eos_id) + 1] if eos_id in gen else gen
    model.train(was_training)
    return out
