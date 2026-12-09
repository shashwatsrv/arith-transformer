import random

import pytest

from arith.data.modular import (
    Example,
    all_pairs,
    encode_modular,
    format_modular,
    split_modular,
    split_modular_unordered,
    unordered_pairs,
)
from arith.data.multidigit import (
    encode_addition,
    format_addition,
    make_length_eval,
    make_splits,
    parse_number,
    sample_operand,
    sample_unique,
    to_digits,
)
from arith.data.tokenizer import BOS, EOS, EQUALS, PLUS, digit_tokenizer, modular_tokenizer


def pairs(examples):
    return {(e.a, e.b) for e in examples}


# --- modular addition -------------------------------------------------------


def test_all_pairs_is_full_table():
    p = 7
    table = all_pairs(p)
    assert len(table) == p * p
    assert len(pairs(table)) == p * p
    assert all(e.c == (e.a + e.b) % p and 0 <= e.c < p for e in table)


@pytest.mark.parametrize("train_frac", [0.1, 0.3, 0.5, 0.9])
def test_modular_splits_partition_the_table(train_frac):
    p = 23
    s = split_modular(p, train_frac, seed=0)
    tr, va, te = pairs(s.train), pairs(s.val), pairs(s.test)
    assert len(tr) == len(s.train) and len(va) == len(s.val) and len(te) == len(s.test)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == pairs(all_pairs(p))
    assert len(s.train) == round(train_frac * p * p)
    assert abs(len(s.val) - len(s.test)) <= 1


def test_modular_split_is_seeded():
    a = split_modular(31, 0.4, seed=1)
    b = split_modular(31, 0.4, seed=1)
    c = split_modular(31, 0.4, seed=2)
    assert a == b
    assert a.train != c.train


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_modular_split_rejects_bad_fraction(bad):
    with pytest.raises(ValueError):
        split_modular(11, bad, seed=0)


def test_modular_split_rejects_empty_heldout():
    with pytest.raises(ValueError):
        split_modular(3, 0.95, seed=0)  # 9 pairs -> 9 train, 0 held out


def unordered(examples):
    return {frozenset((e.a, e.b)) for e in examples}


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("train_frac", [0.1, 0.3, 0.5])
def test_unordered_split_keeps_both_orders_together(train_frac, swap):
    p = 23
    s = split_modular_unordered(p, train_frac, seed=0, swap_train=swap)
    tr, va, te = unordered(s.train), unordered(s.val), unordered(s.test)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == {frozenset(ab) for ab in unordered_pairs(p)}
    assert len(tr) == round(train_frac * p * (p + 1) / 2)
    assert all(e.c == (e.a + e.b) % p for e in s.train + s.val + s.test)
    # val and test hold both orders: every ordered pair of their {a, b}
    assert pairs(s.val) | pairs(s.test) == {(a, b) for a in range(p) for b in range(p) if frozenset((a, b)) not in tr}
    n_diag = sum(e.a == e.b for e in s.train)
    if swap:
        assert pairs(s.train) == {(e.b, e.a) for e in s.train}
        assert len(s.train) == 2 * len(tr) - n_diag
    else:
        assert len(s.train) == len(tr) == len(pairs(s.train))  # one order per pair
        assert any(e.a < e.b for e in s.train) and any(e.a > e.b for e in s.train)


def test_swap_adds_only_the_second_order():
    a = split_modular_unordered(31, 0.3, seed=1)
    b = split_modular_unordered(31, 0.3, seed=1, swap_train=True)
    assert set(a.train) <= set(b.train) and unordered(a.train) == unordered(b.train)
    assert a.val == b.val and a.test == b.test


def test_unordered_split_nests_across_fractions():
    small = split_modular_unordered(31, 0.2, seed=0)
    large = split_modular_unordered(31, 0.4, seed=0)
    assert set(small.train) <= set(large.train)


def test_unordered_split_is_seeded_and_validated():
    assert split_modular_unordered(31, 0.4, seed=1) == split_modular_unordered(31, 0.4, seed=1)
    assert split_modular_unordered(31, 0.4, seed=1).train != split_modular_unordered(31, 0.4, seed=2).train
    with pytest.raises(ValueError):
        split_modular_unordered(11, 1.0, seed=0)


def test_modular_encoding():
    p = 97
    tok = modular_tokenizer(p)
    ex = Example(95, 4, (95 + 4) % p)
    assert format_modular(ex) == [BOS, "95", PLUS, "4", EQUALS, "2", EOS]
    ids = encode_modular(tok, ex)
    assert len(ids) == 7
    assert tok.answer_start(ids) == 5
    assert tok.decode(ids) == format_modular(ex)


def test_every_modular_example_encodes():
    p = 13
    tok = modular_tokenizer(p)
    for ex in all_pairs(p):
        assert len(encode_modular(tok, ex)) == 7


# --- multi-digit addition ---------------------------------------------------


def n_digits(x):
    return len(str(x))


@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_sample_operand_has_exact_digit_count(n):
    rng = random.Random(0)
    assert all(n_digits(sample_operand(rng, n)) == n for _ in range(500))


def test_one_digit_operands_include_zero():
    rng = random.Random(0)
    assert {sample_operand(rng, 1) for _ in range(1000)} == set(range(10))


def test_sample_unique_respects_range_and_uniqueness():
    rng = random.Random(0)
    exs = sample_unique(rng, 3000, min_digits=1, max_digits=5)
    assert len(pairs(exs)) == 3000
    assert all(e.c == e.a + e.b for e in exs)
    lengths = {n_digits(e.a) for e in exs} | {n_digits(e.b) for e in exs}
    assert lengths == {1, 2, 3, 4, 5}


def test_digit_lengths_are_roughly_uniform():
    rng = random.Random(0)
    exs = sample_unique(rng, 5000, min_digits=1, max_digits=5)
    counts = [sum(n_digits(e.a) == k for e in exs) for k in range(1, 6)]
    # 1-digit operands are capped by uniqueness (only 10 values), others ~1000 each
    assert all(800 < c < 1200 for c in counts[1:])


def test_sample_unique_honours_exclude():
    rng = random.Random(0)
    excluded = {(a, b) for a in range(10) for b in range(10) if (a + b) % 2 == 0}
    exs = sample_unique(rng, 50, 1, 1, exclude=excluded)
    assert not pairs(exs) & excluded


def test_sample_unique_raises_when_range_exhausted():
    with pytest.raises(RuntimeError, match="too small"):
        sample_unique(random.Random(0), 101, 1, 1)  # only 100 one-digit pairs exist


def test_sample_unique_rejects_bad_range():
    with pytest.raises(ValueError):
        sample_unique(random.Random(0), 1, 3, 2)
    with pytest.raises(ValueError):
        sample_unique(random.Random(0), 1, 0, 2)


def test_addition_splits_are_disjoint():
    s = make_splits(2000, 500, 500, max_digits=5, seed=0)
    tr, va, te = pairs(s.train), pairs(s.val), pairs(s.test)
    assert (len(tr), len(va), len(te)) == (2000, 500, 500)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert all(max(n_digits(e.a), n_digits(e.b)) <= 5 for e in s.train + s.val + s.test)


def test_addition_splits_are_seeded():
    assert make_splits(200, 50, 50, 4, seed=3) == make_splits(200, 50, 50, 4, seed=3)
    assert make_splits(200, 50, 50, 4, seed=3).train != make_splits(200, 50, 50, 4, seed=4).train


@pytest.mark.parametrize("n", [6, 8])  # 1.5x and 2x the 4-digit training length
def test_length_eval_sets(n):
    train = make_splits(1000, 100, 100, max_digits=4, seed=0).train
    ev = make_length_eval(300, n_digits=n, seed=0)
    assert len(pairs(ev)) == 300
    assert all(n_digits(e.a) == n and n_digits(e.b) == n for e in ev)
    assert all(e.c == e.a + e.b for e in ev)
    assert not pairs(ev) & pairs(train)


def test_to_digits_and_parse_roundtrip():
    rng = random.Random(0)
    for _ in range(500):
        x = sample_operand(rng, rng.randint(1, 12))
        for order in ("normal", "reversed"):
            assert parse_number(to_digits(x, order), order) == x


def test_parse_number_rejects_garbage():
    assert parse_number([], "normal") is None
    assert parse_number(["1", PLUS], "normal") is None
    assert parse_number([EOS], "reversed") is None


def test_bad_digit_order_raises():
    with pytest.raises(ValueError):
        to_digits(5, "backwards")
    with pytest.raises(ValueError):
        parse_number(["5"], "backwards")


def test_negative_operand_raises():
    with pytest.raises(ValueError):
        to_digits(-1, "normal")


def test_addition_format_normal_and_reversed():
    ex = Example(123, 45, 168)
    assert format_addition(ex, "normal") == [
        BOS, "1", "2", "3", PLUS, "4", "5", EQUALS, "1", "6", "8", EOS,
    ]
    assert format_addition(ex, "reversed") == [
        BOS, "3", "2", "1", PLUS, "5", "4", EQUALS, "8", "6", "1", EOS,
    ]


def test_addition_format_with_final_carry():
    ex = Example(999, 1, 1000)
    assert format_addition(ex, "reversed")[-5:] == ["0", "0", "0", "1", EOS]


@pytest.mark.parametrize("order", ["normal", "reversed"])
def test_addition_encoding_roundtrip(order):
    tok = digit_tokenizer()
    for ex in make_length_eval(200, n_digits=7, seed=1):
        ids = encode_addition(tok, ex, order)
        start = tok.answer_start(ids)
        answer = tok.decode(ids[start:-1])
        assert ids[-1] == tok.eos_id
        assert parse_number(answer, order) == ex.a + ex.b
        assert len(ids) == 1 + 7 + 1 + 7 + 1 + len(str(ex.c)) + 1
