"""Modular addition: c = (a + b) mod p, with each residue a single token.

Sequence: <bos> a + b = c <eos>  (always 7 tokens; the answer is at index 5).

The full table has p*p ordered pairs. `split_modular` shuffles it with a seeded
RNG and cuts it into disjoint train / val / test sets: `train_frac` of the table
goes to train and the rest is halved into val (used during training, e.g. for
the grokking curve) and test (touched only for final evals). (a, b) and (b, a)
are separate pairs and can land in different splits.

`split_modular_unordered` instead shuffles the p*(p+1)/2 unordered pairs {a, b}, so (a, b)
and (b, a) always land in the same split (Experiment 6b, commutativity augmentation).
`train_frac` is then a fraction of unordered pairs. Val and test hold both orders of their
pairs. Train holds one order per pair, picked by a seeded coin flip, or both orders with
`swap_train`. The train facts (which sums are seen) are the same with and without
`swap_train`; only the second order is added.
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
    pairs = all_pairs(p)
    random.Random(seed).shuffle(pairs)
    n_train, n_val = _cut(len(pairs), train_frac, p)
    return ModularSplits(
        p=p,
        train=pairs[:n_train],
        val=pairs[n_train : n_train + n_val],
        test=pairs[n_train + n_val :],
    )


def _cut(n: int, train_frac: float, p: int) -> tuple[int, int]:
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    n_train = round(train_frac * n)
    n_val = (n - n_train) // 2
    if n_train == 0 or n_val == 0:
        raise ValueError(f"train_frac={train_frac} leaves an empty split for p={p}")
    return n_train, n_val


def unordered_pairs(p: int) -> list[tuple[int, int]]:
    if p < 2:
        raise ValueError(f"modulus must be >= 2, got {p}")
    return [(a, b) for a in range(p) for b in range(a, p)]


def split_modular_unordered(p: int, train_frac: float, seed: int, swap_train: bool = False) -> ModularSplits:
    pairs = unordered_pairs(p)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    # orientation of each pair when train keeps one order; drawn for every pair so that
    # smaller train fractions stay subsets of larger ones, orders included
    flip = [rng.random() < 0.5 for _ in pairs]
    n_train, n_val = _cut(len(pairs), train_frac, p)

    def both(ab: list[tuple[int, int]]) -> list[Example]:
        return [Example(x, y, (a + b) % p) for a, b in ab for x, y in ((a, b), (b, a))[: 1 if a == b else 2]]

    if swap_train:
        train = both(pairs[:n_train])
    else:
        train = [Example(b, a, (a + b) % p) if f else Example(a, b, (a + b) % p) for (a, b), f in zip(pairs[:n_train], flip)]
    return ModularSplits(
        p=p,
        train=train,
        val=both(pairs[n_train : n_train + n_val]),
        test=both(pairs[n_train + n_val :]),
    )


def format_modular(ex: Example) -> list[str]:
    return build_sequence([str(ex.a)], [str(ex.b)], [str(ex.c)])


def encode_modular(tokenizer: Tokenizer, ex: Example) -> list[int]:
    return tokenizer.encode(format_modular(ex))
