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


def take(
    data: dict[str, torch.Tensor], idx: torch.Tensor | slice
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Select rows, trimmed to the longest selected sequence: inputs, targets, positions (None if contiguous)."""
    width = int(data["lengths"][idx].max())
    pos = data["position_ids"][idx, :width] if "position_ids" in data else None
    return data["input_ids"][idx, :width], data["targets"][idx, :width], pos


def run_model(model: nn.Module, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Forward pass; position_ids are passed only when given (the baselines do not take them)."""
    return model(x) if position_ids is None else model(x, position_ids=position_ids)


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
        x, y, pos = take(data, slice(start, start + batch_size))
        with autocast(x.device, amp_dtype):
            logits = run_model(model, x, pos)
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
    position_ids: Sequence[Sequence[int]] | None = None,
    force_length: bool = False,
) -> list[list[int]]:
    """Greedy continuation of each prompt, up to and including <eos> (or max_new_tokens).

    Prompts are grouped by length so no batch needs padding. With position_ids, each
    prompt has its own positions for the whole sequence (at least prompt length +
    max_new_tokens - 1); every step uses their prefix, exactly as a teacher-forced
    pass over the full sequence would.

    force_length (a diagnostic, not a decoding method): <eos> is masked out for the first
    max_new_tokens - 1 steps and forced at the last one, so every output is exactly
    max_new_tokens long. Every other token is still the model's own argmax.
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
            pos = None
            if position_ids is not None:
                need = plen + max_new_tokens - 1
                rows = [list(position_ids[i])[:need] for i in chunk]
                if any(len(r) < need for r in rows):
                    raise ValueError(f"position_ids must cover {need} positions per prompt")
                pos = torch.tensor(rows, dtype=torch.long, device=device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for step in range(max_new_tokens):
                with autocast(device, amp_dtype):
                    logits = run_model(model, x, None if pos is None else pos[:, : x.shape[1]])[:, -1].float()
                if force_length and step < max_new_tokens - 1:
                    logits[:, eos_id] = float("-inf")
                nxt = logits.argmax(-1)
                if force_length and step == max_new_tokens - 1:
                    nxt = torch.full_like(nxt, eos_id)
                nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
                x = torch.cat([x, nxt[:, None]], dim=1)
                done |= nxt == eos_id
                if bool(done.all()):
                    break
            for i, gen in zip(chunk, x[:, plen:].tolist()):
                out[i] = gen[: gen.index(eos_id) + 1] if eos_id in gen else gen
    model.train(was_training)
    return out


def greedy_answers(
    model: nn.Module,
    data: dict[str, torch.Tensor],
    eos_id: int,
    pad_id: int,
    batch_size: int = 1024,
    amp_dtype: torch.dtype | None = None,
    force_length: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Greedy-decode every example of a collated set: (generated answers, target answers).

    Both include <eos> when present. Each example is decoded for at most its own target
    length (longer output cannot be an exact match), which keeps it within its own
    sampled positions; an answer without <eos> therefore ran at least that long.
    With force_length, every answer is exactly its target length (see greedy_generate).
    """
    lengths = data["lengths"].tolist()
    starts = data["prompt_len"].tolist()
    inputs = data["input_ids"].tolist()
    targets = data["targets"].tolist()
    prompts = [row[:s] for row, s in zip(inputs, starts)]
    answers = [t[s - 1 : n] for t, s, n in zip(targets, starts, lengths)]
    positions = data["position_ids"].tolist() if "position_ids" in data else None
    gen: list[list[int]] = [[] for _ in prompts]
    by_alen: dict[int, list[int]] = defaultdict(list)
    for i, a in enumerate(answers):
        by_alen[len(a)].append(i)
    for alen, idxs in by_alen.items():
        out = greedy_generate(
            model,
            [prompts[i] for i in idxs],
            alen,
            eos_id,
            pad_id,
            data["input_ids"].device,
            batch_size,
            amp_dtype,
            None if positions is None else [positions[i] for i in idxs],
            force_length,
        )
        for i, g in zip(idxs, out):
            gen[i] = g
    return gen, answers


def answer_diagnostics(
    model: nn.Module,
    data: dict[str, torch.Tensor],
    eos_id: int,
    pad_id: int,
    batch_size: int = 1024,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float | list[float]]:
    """Greedy-decode a collated set and describe the answers (supporting metrics only).

    gen_len_mean / target_len_mean: answer length in tokens, including <eos>.
    pos_acc[j]: fraction of examples whose j-th answer token (in written order) is right,
    over the examples whose target has a j-th token.
    """
    gen, answers = greedy_answers(model, data, eos_id, pad_id, batch_size, amp_dtype)
    max_new = max(map(len, answers))
    pos_acc = []
    for j in range(max_new):
        pairs = [(g[j] if j < len(g) else None, a[j]) for g, a in zip(gen, answers) if j < len(a)]
        pos_acc.append(sum(p == t for p, t in pairs) / len(pairs))
    return {
        "exact": sum(g == a for g, a in zip(gen, answers)) / len(gen),
        "gen_len_mean": sum(map(len, gen)) / len(gen),
        "target_len_mean": sum(map(len, answers)) / len(answers),
        "pos_acc": pos_acc,
    }
