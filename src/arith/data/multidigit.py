"""Multi-digit addition with one token per decimal digit.

    normal:   <bos> 1 2 3 + 4 5 = 1 6 8 <eos>
    reversed: <bos> 3 2 1 + 5 4 = 8 6 1 <eos>    (every number least-significant digit first)

Operands are not zero-padded, so sequence length grows with digit count.

Sampling: each operand's digit count is drawn uniformly from
[min_digits, max_digits], then the operand uniformly among numbers with exactly
that many digits (1-digit operands include 0). This keeps short numbers from
being swamped by long ones. Within a split, ordered pairs (a, b) are unique;
across splits they are disjoint.

Length-generalization sets fix both operands to exactly `n_digits` digits, so a
set with n_digits > max_digits cannot overlap training data.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .modular import Example
from .tokenizer import DIGITS, Tokenizer, build_sequence

DigitOrder = Literal["normal", "reversed"]
DIGIT_ORDERS: tuple[DigitOrder, ...] = ("normal", "reversed")


@dataclass(frozen=True)
class AdditionSplits:
    train: list[Example]
    val: list[Example]
    test: list[Example]


def sample_operand(rng: random.Random, n_digits: int) -> int:
    if n_digits < 1:
        raise ValueError(f"n_digits must be >= 1, got {n_digits}")
    if n_digits == 1:
        return rng.randrange(10)
    return rng.randrange(10 ** (n_digits - 1), 10**n_digits)


def _check_range(min_digits: int, max_digits: int) -> None:
    if not 1 <= min_digits <= max_digits:
        raise ValueError(f"need 1 <= min_digits <= max_digits, got {min_digits}, {max_digits}")


def sample_unique(
    rng: random.Random,
    n: int,
    min_digits: int,
    max_digits: int,
    exclude: Iterable[tuple[int, int]] = (),
    max_attempts: int | None = None,
) -> list[Example]:
    """Draw n distinct (a, b) pairs not in `exclude`, by rejection sampling.

    Raises RuntimeError if the digit range cannot supply n new pairs within
    `max_attempts` draws (default 50 * n + 1000).
    """
    _check_range(min_digits, max_digits)
    seen = set(exclude)
    out: list[Example] = []
    attempts = 0
    budget = 50 * n + 1000 if max_attempts is None else max_attempts
    while len(out) < n:
        if attempts >= budget:
            raise RuntimeError(
                f"only found {len(out)}/{n} new pairs with {min_digits}-{max_digits} digits "
                f"after {attempts} draws; the range is too small for the requested size"
            )
        attempts += 1
        la = rng.randint(min_digits, max_digits)
        lb = rng.randint(min_digits, max_digits)
        a, b = sample_operand(rng, la), sample_operand(rng, lb)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out.append(Example(a, b, a + b))
    return out


def make_splits(
    n_train: int,
    n_val: int,
    n_test: int,
    max_digits: int,
    seed: int,
    min_digits: int = 1,
) -> AdditionSplits:
    """In-distribution train / val / test sets, pairwise disjoint."""
    rng = random.Random(seed)
    train = sample_unique(rng, n_train, min_digits, max_digits)
    used = {(e.a, e.b) for e in train}
    val = sample_unique(rng, n_val, min_digits, max_digits, exclude=used)
    used.update((e.a, e.b) for e in val)
    test = sample_unique(rng, n_test, min_digits, max_digits, exclude=used)
    return AdditionSplits(train=train, val=val, test=test)


def make_length_eval(
    n: int,
    n_digits: int,
    seed: int,
    exclude: Iterable[tuple[int, int]] = (),
) -> list[Example]:
    """n distinct problems where both operands have exactly n_digits digits."""
    return sample_unique(random.Random(seed), n, n_digits, n_digits, exclude=exclude)


def to_digits(x: int, order: DigitOrder) -> list[str]:
    if x < 0:
        raise ValueError(f"operands must be non-negative, got {x}")
    if order not in DIGIT_ORDERS:
        raise ValueError(f"order must be one of {DIGIT_ORDERS}, got {order!r}")
    s = str(x)
    return list(s if order == "normal" else s[::-1])


def parse_number(tokens: Sequence[str], order: DigitOrder) -> int | None:
    """Inverse of to_digits; None if the tokens are empty or not all digits."""
    if order not in DIGIT_ORDERS:
        raise ValueError(f"order must be one of {DIGIT_ORDERS}, got {order!r}")
    if not tokens or any(t not in DIGITS for t in tokens):
        return None
    s = "".join(tokens)
    return int(s if order == "normal" else s[::-1])


def format_addition(ex: Example, order: DigitOrder) -> list[str]:
    return build_sequence(to_digits(ex.a, order), to_digits(ex.b, order), to_digits(ex.c, order))


def encode_addition(tokenizer: Tokenizer, ex: Example, order: DigitOrder) -> list[int]:
    return tokenizer.encode(format_addition(ex, order))
