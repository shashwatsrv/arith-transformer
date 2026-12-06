"""Modular addition: c = (a + b) mod p, with each residue a single token.

Sequence: <bos> a + b = c <eos>  (always 7 tokens; the answer is at index 5).

The full table has p*p ordered pairs. `split_modular` shuffles it with a seeded
RNG and cuts it into disjoint train / val / test sets: `train_frac` of the table
goes to train and the rest is halved into val (used during training, e.g. for
the grokking curve) and test (touched only for final evals). (a, b) and (b, a)
are separate pairs and can land in different splits.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import NamedTuple

from .tokenizer import Tokenizer, build_sequence


class Example(NamedTuple):
    a: int
    b: int
    c: int


@dataclass(frozen=True)
class ModularSplits:
    p: int
    train: list[Example]
    val: list[Example]
    test: list[Example]


def all_pairs(p: int) -> list[Example]:
    if p < 2:
        raise ValueError(f"modulus must be >= 2, got {p}")
    return [Example(a, b, (a + b) % p) for a in range(p) for b in range(p)]


def split_modular(p: int, train_frac: float, seed: int) -> ModularSplits:
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    pairs = all_pairs(p)
    random.Random(seed).shuffle(pairs)
    n_train = round(train_frac * len(pairs))
    n_val = (len(pairs) - n_train) // 2
    if n_train == 0 or n_val == 0:
        raise ValueError(f"train_frac={train_frac} leaves an empty split for p={p}")
    return ModularSplits(
        p=p,
        train=pairs[:n_train],
        val=pairs[n_train : n_train + n_val],
        test=pairs[n_train + n_val :],
    )


def format_modular(ex: Example) -> list[str]:
    return build_sequence([str(ex.a)], [str(ex.b)], [str(ex.c)])


def encode_modular(tokenizer: Tokenizer, ex: Example) -> list[int]:
    return tokenizer.encode(format_modular(ex))
