import pickle
from functools import partial

import pytest
import torch
from torch.utils.data import DataLoader

from arith.data.modular import Example
from arith.data.multidigit import format_addition, parse_number
from arith.data.tokenizer import EOS, digit_tokenizer
from arith.data.torch_data import IGNORE_INDEX, ArithDataset, Collator


@pytest.fixture
def setup():
    tok = digit_tokenizer()
    exs = [Example(7, 5, 12), Example(123, 4567, 4690), Example(0, 0, 0)]
    ds = ArithDataset.from_examples(tok, exs, partial(format_addition, order="reversed"))
    return tok, exs, ds


def test_dataset_items(setup):
    tok, exs, ds = setup
    assert len(ds) == 3
    seq, start = ds[1]
    assert tok.decode(seq[start:]) == ["0", "9", "6", "4", EOS]


def test_collate_shift_pad_and_mask(setup):
    tok, exs, ds = setup
    batch = Collator(tok.pad_id)([ds[i] for i in range(3)])
    x, y, plen = batch["input_ids"], batch["targets"], batch["prompt_len"]
    longest = max(len(s) for s, _ in (ds[i] for i in range(3)))
    assert x.shape == y.shape == (3, longest - 1)
    for i in range(3):
        seq, start = ds[i]
        n = len(seq) - 1
        assert x[i, :n].tolist() == seq[:-1]
        assert torch.all(x[i, n:] == tok.pad_id)
        # exactly the answer tokens and <eos> are supervised, at the position before each
        supervised = (y[i] != IGNORE_INDEX).nonzero().flatten().tolist()
        assert supervised == list(range(start - 1, n))
        assert y[i, start - 1 : n].tolist() == seq[start:]
        assert plen[i].item() == start
        assert batch["lengths"][i].item() == n


def test_supervised_targets_decode_to_answer(setup):
    tok, exs, ds = setup
    batch = Collator(tok.pad_id)([ds[i] for i in range(3)])
    for i, ex in enumerate(exs):
        ids = [t for t in batch["targets"][i].tolist() if t != IGNORE_INDEX]
        toks = tok.decode(ids)
        assert toks[-1] == EOS
        assert parse_number(toks[:-1], "reversed") == ex.a + ex.b


def test_collator_is_picklable_and_works_with_dataloader(setup):
    tok, _, ds = setup
    collate = pickle.loads(pickle.dumps(Collator(tok.pad_id)))
    batches = list(DataLoader(ds, batch_size=2, collate_fn=collate))
    assert [b["input_ids"].shape[0] for b in batches] == [2, 1]


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        ArithDataset([[1, 2, 3]], [1, 2])
