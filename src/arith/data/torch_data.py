"""PyTorch wrappers around the pure-Python generators.

Batches are right-padded. Because every model is causal, real tokens never
attend to the padding after them, so no separate padding mask is needed.

For a sequence s = [<bos>, A, +, B, =, C, <eos>] the model reads s[:-1] and
predicts s[1:]. Only the predictions of C and <eos> count toward the loss: all
other target positions (prompt and padding) are set to IGNORE_INDEX.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .modular import Example
from .tokenizer import Tokenizer

IGNORE_INDEX = -100


class ArithDataset(Dataset):
    """Encoded sequences plus the index where each answer starts."""

    def __init__(self, seqs: Sequence[Sequence[int]], answer_starts: Sequence[int]):
        if len(seqs) != len(answer_starts):
            raise ValueError("seqs and answer_starts differ in length")
        self.seqs = [list(s) for s in seqs]
        self.answer_starts = list(answer_starts)

    @classmethod
    def from_examples(
        cls,
        tokenizer: Tokenizer,
        examples: Sequence[Example],
        fmt: Callable[[Example], list[str]],
    ) -> ArithDataset:
        """fmt is format_modular or e.g. functools.partial(format_addition, order="reversed")."""
        seqs = [tokenizer.encode(fmt(ex)) for ex in examples]
        return cls(seqs, [tokenizer.answer_start(s) for s in seqs])

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int) -> tuple[list[int], int]:
        return self.seqs[i], self.answer_starts[i]


@dataclass(frozen=True)
class Collator:
    """Batch builder. A class rather than a closure so DataLoader workers can pickle it on Windows."""

    pad_id: int

    def __call__(self, batch: Sequence[tuple[list[int], int]]) -> dict[str, torch.Tensor]:
        width = max(len(seq) for seq, _ in batch) - 1
        inputs = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        targets = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
        prompt_len = torch.empty(len(batch), dtype=torch.long)
        lengths = torch.empty(len(batch), dtype=torch.long)
        for i, (seq, start) in enumerate(batch):
            n = len(seq) - 1
            inputs[i, :n] = torch.tensor(seq[:-1])
            # target position j predicts seq[j + 1]; the answer begins at seq[start]
            targets[i, start - 1 : n] = torch.tensor(seq[start:])
            prompt_len[i] = start
            lengths[i] = n
        return {"input_ids": inputs, "targets": targets, "prompt_len": prompt_len, "lengths": lengths}
