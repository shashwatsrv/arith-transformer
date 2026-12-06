"""Randomized position ids and Abacus embeddings (Experiment 3b)."""

import pytest
import torch

from arith.config import config_from_dict
from arith.data.tokenizer import BOS, DIGITS, EOS, EQUALS, PLUS, digit_tokenizer
from arith.evaluate import answer_diagnostics, exact_match, run_model, take
from arith.models.positional import (
    AbacusEmbedding,
    LearnedPositionalEmbedding,
    RotaryEmbedding,
    random_position_ids,
    sinusoidal_encoding,
    sinusoidal_table,
)
from arith.models.transformer import Transformer, TransformerConfig
from arith.train import build_datasets, build_model, eval_position_seed, to_tensors, train

TOK = digit_tokenizer()
DIGIT_IDS = tuple(TOK.token_to_id(d) for d in DIGITS)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# --- randomized position ids ------------------------------------------------


def test_random_positions_sorted_in_range_and_padded():
    lengths = torch.tensor([5, 3, 8, 1])
    pos = random_position_ids(lengths, width=8, max_position=20, generator=torch.Generator().manual_seed(0))
    assert pos.shape == (4, 8)
    for row, n in zip(pos, lengths.tolist()):
        real = row[:n]
        assert torch.all(real[1:] > real[:-1]), "strictly increasing"
        assert int(real.min()) >= 0 and int(real.max()) < 20
        assert torch.all(row[n:] == 19)


def test_random_positions_are_uniform_subsets():
    lengths = torch.full((20000,), 3)
    pos = random_position_ids(lengths, 3, 10, generator=torch.Generator().manual_seed(1))
    counts = torch.bincount(pos.flatten(), minlength=10).float()
    # each of 10 positions is in a random 3-subset with probability 0.3
    assert torch.allclose(counts / 20000, torch.full((10,), 0.3), atol=0.02)


def test_random_positions_reproducible_and_reject_long_sequences():
    lengths = torch.tensor([4, 6])
    a = random_position_ids(lengths, 6, 30, generator=torch.Generator().manual_seed(5))
    b = random_position_ids(lengths, 6, 30, generator=torch.Generator().manual_seed(5))
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="max_position"):
        random_position_ids(lengths, 31, 30)


def test_encodings_accept_per_sequence_positions():
    pos = torch.tensor([[0, 4, 9], [2, 3, 11]])
    learned = LearnedPositionalEmbedding(12, 8)
    torch.testing.assert_close(learned(pos)[1], learned.weight[[2, 3, 11]])
    torch.testing.assert_close(sinusoidal_encoding(pos, 8)[0], sinusoidal_table(12, 8)[[0, 4, 9]])


def test_rope_scores_invariant_to_shifting_all_positions():
    rope = RotaryEmbedding(16)
    q, k = torch.randn(2, 2, 5, 16), torch.randn(2, 2, 5, 16)
    pos = torch.tensor([[0, 2, 3, 7, 12], [1, 5, 6, 8, 9]])
    q1, k1 = rope(q, k, pos)
    q2, k2 = rope(q, k, pos + 17)
    torch.testing.assert_close(q1 @ k1.transpose(-2, -1), q2 @ k2.transpose(-2, -1), rtol=1e-4, atol=1e-4)
    # explicit 0..T-1 equals the default
    torch.testing.assert_close(rope(q, k, torch.arange(5))[0], rope(q, k)[0])


# --- Abacus -----------------------------------------------------------------


def ids(tokens):
    return torch.tensor([TOK.encode(tokens)])


def test_abacus_indices():
    ab = AbacusEmbedding(32, 8, DIGIT_IDS, max_offset=0)
    x = ids([BOS, "1", "2", "3", PLUS, "4", "5", EQUALS, "6", "8", "1", EOS])
    assert ab.indices(x).tolist() == [[0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 0]]


def test_abacus_offset_only_on_digits_and_only_in_training():
    ab = AbacusEmbedding(64, 8, DIGIT_IDS, max_offset=10)
    x = ids([BOS, "1", "2", PLUS, "3", EQUALS]).repeat(200, 1)
    ab.eval()
    torch.testing.assert_close(ab(x), ab.emb(ab.indices(x)))
    torch.testing.assert_close(ab(x, offset=torch.full((200,), 4)), ab.emb(torch.tensor([[0, 5, 6, 0, 5, 0]]).repeat(200, 1)))
    ab.train()
    offsets = set()
    for row in ab(x).detach():
        # recover the index used for the first digit (embedding rows are distinct)
        hit = [i for i in range(64) if torch.equal(row[1], ab.emb.weight[i].detach())]
        assert torch.equal(row[0], ab.emb.weight[0].detach()), "non-digits keep index 0"
        offsets.add(hit[0] - 1)
    assert offsets == set(range(11))


def test_abacus_raises_past_table():
    ab = AbacusEmbedding(4, 8, DIGIT_IDS, max_offset=0).eval()
    with pytest.raises(ValueError, match="Abacus index"):
        ab(ids([BOS] + ["1"] * 4))


# --- model ------------------------------------------------------------------


def aided_model(pos="learned", abacus=True):
    return Transformer(
        TransformerConfig(
            vocab_size=TOK.vocab_size, d_model=32, n_layers=2, n_heads=4, pos_encoding=pos, max_len=40,
            abacus=abacus, digit_ids=DIGIT_IDS, abacus_max_offset=8,
        )
    ).eval()


@pytest.mark.parametrize("pos", ["learned", "sinusoidal", "rope", "none"])
def test_aided_models_stay_causal(pos):
    model = aided_model(pos)
    x = torch.randint(3, TOK.vocab_size, (2, 14))
    positions = None if pos == "none" else random_position_ids(torch.tensor([14, 14]), 14, 40)
    j = 9
    x2 = x.clone()
    x2[:, j] = (x[:, j] - 3 + 1) % (TOK.vocab_size - 3) + 3
    with torch.no_grad():
        y, y2 = run_model(model, x, positions), run_model(model, x2, positions)
    torch.testing.assert_close(y[:, :j], y2[:, :j])


def test_explicit_contiguous_positions_match_default():
    model = aided_model("rope")
    x = torch.randint(0, TOK.vocab_size, (3, 10))
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x, position_ids=torch.arange(10).expand(3, 10)))


def addition_cfg(**model):
    return config_from_dict(
        {
            "task": "addition",
            "data": {"order": "reversed", "max_digits": 2, "n_train": 2000, "n_val": 200, "n_test": 200, "eval_lengths": [3], "n_length_eval": 100},
            "model": {"d_model": 32, "n_layers": 2, "n_heads": 4, "pos_encoding": "rope"} | model,
            "optim": {"lr": 3e-3, "weight_decay": 0.0, "warmup_steps": 20},
            "train": {"steps": 300, "batch_size": 64, "amp": "none", "device": "cpu", "log_every": 50, "eval_every": 100, "ckpt_every": 1000},
        }
    )


@pytest.mark.parametrize(
    "model, match",
    [
        ({"position_ids": "random", "pos_encoding": "none"}, "no effect"),
        ({"position_ids": "random", "arch": "lstm"}, "only supported"),
        ({"abacus": True, "arch": "mlp"}, "only supported"),
        ({"position_ids": "random", "max_position": 5}, "max_position"),
    ],
)
def test_build_model_rejects_bad_combinations(model, match):
    with pytest.raises(ValueError, match=match):
        build_model(addition_cfg(**model).model, TOK.vocab_size, max_len=10, digit_ids=DIGIT_IDS)


def test_abacus_needs_digits():
    with pytest.raises(ValueError, match="digit vocabulary"):
        build_model(addition_cfg(abacus=True).model, 20, max_len=10, digit_ids=None)


def test_learned_table_spans_max_position_with_random_ids():
    m = build_model(addition_cfg(position_ids="random", pos_encoding="learned", max_position=48).model, TOK.vocab_size, 10, DIGIT_IDS)
    assert m.pos_emb.max_len == 48


def test_eval_positions_fixed_per_set():
    cfg = addition_cfg()
    _, sets, _ = build_datasets(cfg)
    a = to_tensors(sets["len3"], TOK.pad_id, torch.device("cpu"), eval_position_seed("len3", 0), 64)
    b = to_tensors(sets["len3"], TOK.pad_id, torch.device("cpu"), eval_position_seed("len3", 0), 64)
    assert torch.equal(a["position_ids"], b["position_ids"])
    assert eval_position_seed("len3", 0) != eval_position_seed("test", 0)


# --- end to end -------------------------------------------------------------

AIDS = {
    "random-learned": {"position_ids": "random", "pos_encoding": "learned", "max_position": 32},
    "random-rope": {"position_ids": "random", "pos_encoding": "rope", "max_position": 32},
    "abacus-none": {"abacus": True, "pos_encoding": "none", "abacus_max_offset": 6},
}


@pytest.mark.parametrize("aid", list(AIDS))
def test_teacher_forced_equals_greedy_with_aids(tmp_path, aid):
    cfg = addition_cfg(**AIDS[aid])
    summary = train(cfg, seed=0, out_dir=tmp_path, verbose=False)
    assert set(summary["diagnostics"]) == {"len3"}
    d = summary["diagnostics"]["len3"]
    assert d["exact"] == pytest.approx(summary["final"]["len3"]["acc"])
    assert len(d["pos_acc"]) == 5 and d["target_len_mean"] == pytest.approx(5.0, abs=0.5)

    tok, sets, _ = build_datasets(cfg)
    seed_for = (lambda n: eval_position_seed(n, 0)) if cfg.model.position_ids == "random" else (lambda n: None)
    data = {n: to_tensors(ds, tok.pad_id, torch.device("cpu"), seed_for(n), cfg.model.max_position) for n, ds in sets.items()}
    max_len = max(int(v["lengths"].max()) for v in data.values())
    model = build_model(cfg.model, tok.vocab_size, max_len, DIGIT_IDS)
    model.load_state_dict(torch.load(tmp_path / "ckpt.pt", weights_only=False)["model"])
    model.eval()

    x, y, pos = take(data["test"], slice(None))
    with torch.no_grad():
        tf = exact_match(run_model(model, x, pos), y).float().mean().item()
    greedy = answer_diagnostics(model, data["test"], tok.eos_id, tok.pad_id)["exact"]
    assert tf == pytest.approx(greedy)
    assert 0.0 < greedy < 1.0, "want a mix of right and wrong answers for a meaningful check"


@pytest.mark.parametrize("aid", ["random-rope", "abacus-none"])
def test_resume_is_exact_with_aids(tmp_path, aid):
    cfg = addition_cfg(**AIDS[aid])
    cfg.train.steps = 40
    full = train(cfg, seed=2, out_dir=tmp_path / "full", verbose=False)
    train(cfg, seed=2, out_dir=tmp_path / "split", stop_at=20, verbose=False)
    resumed = train(cfg, seed=2, out_dir=tmp_path / "split", resume=True, verbose=False)
    a = torch.load(tmp_path / "full" / "ckpt.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert full["final"] == resumed["final"]
