import json
from pathlib import Path

import pytest
import torch
import yaml

from arith.config import config_from_dict, load_config, save_config
from arith.data.modular import split_modular_unordered
from arith.data.multidigit import parse_number
from arith.data.tokenizer import EOS
from arith.evaluate import evaluate, exact_match, greedy_generate, take
from arith.train import EpochSampler, build_datasets, build_model, lr_factor, make_optimizer, to_tensors, train

ROOT = Path(__file__).resolve().parents[1]


def tiny_modular(**train_overrides):
    return config_from_dict(
        {
            "task": "modular",
            "data": {"p": 13, "train_frac": 0.5, "data_seed": 0},
            "model": {"d_model": 32, "n_layers": 1, "n_heads": 4, "pos_encoding": "rope"},
            "optim": {"lr": 3e-3, "weight_decay": 0.1, "warmup_steps": 5},
            "train": {"steps": 40, "batch_size": 32, "amp": "none", "device": "cpu", "log_every": 10, "eval_every": 10, "ckpt_every": 100}
            | train_overrides,
        }
    )


def tiny_addition(steps=300):
    return config_from_dict(
        {
            "task": "addition",
            "data": {"order": "reversed", "max_digits": 2, "n_train": 2000, "n_val": 200, "n_test": 200, "eval_lengths": [3, 4], "n_length_eval": 100},
            "model": {"d_model": 32, "n_layers": 2, "n_heads": 4, "pos_encoding": "rope"},
            "optim": {"lr": 3e-3, "weight_decay": 0.0, "warmup_steps": 20},
            "train": {"steps": steps, "batch_size": 64, "amp": "none", "device": "cpu", "log_every": 50, "eval_every": 100, "ckpt_every": 1000},
        }
    )


# --- config -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["modular_add.yaml", "multidigit_add.yaml"])
def test_shipped_configs_load(name):
    cfg = load_config(ROOT / "configs" / name)
    assert cfg.optim.lr == pytest.approx(1e-3)
    if cfg.task == "addition":
        assert cfg.data.max_digits == 4 and cfg.data.eval_lengths == [6, 8]


def test_config_roundtrip(tmp_path):
    cfg = tiny_addition()
    save_config(cfg, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml") == cfg


def test_config_coerces_yaml_scientific_strings():
    raw = yaml.safe_load("task: modular\noptim:\n  lr: 1e-3\n")
    assert raw["optim"]["lr"] == "1e-3"  # the PyYAML quirk this guards against
    assert config_from_dict(raw).optim.lr == pytest.approx(1e-3)


@pytest.mark.parametrize(
    "raw, match",
    [
        ({"task": "modular", "optim": {"learning_rate": 1}}, "unknown keys"),
        ({"task": "modular", "data": {"order": "normal"}}, "unknown keys"),  # addition-only key
        ({"task": "modular", "extra": {}}, "unknown top-level"),
        ({"task": "subtraction"}, "task must be"),
        ({"task": "modular", "model": {"pos_encoding": "alibi"}}, "not one of"),
        ({"task": "modular", "train": {"steps": 1.5}}, "integer"),
        ({"task": "modular", "model": {"tie_embeddings": "yes"}}, "true/false"),
    ],
)
def test_config_rejects_bad_input(raw, match):
    with pytest.raises(ValueError, match=match):
        config_from_dict(raw)


# --- schedule, sampler, optimizer -------------------------------------------


def test_lr_schedule_shape():
    f = [lr_factor(s, warmup=10, total=100, min_ratio=0.1) for s in range(101)]
    assert f[0] == pytest.approx(0.1)
    assert f[9] == pytest.approx(1.0) and f[10] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(f[:10], f[1:10]))
    assert all(a >= b for a, b in zip(f[10:], f[11:]))
    assert f[100] == pytest.approx(0.1)
    assert lr_factor(500, 10, 100, 0.1) == pytest.approx(0.1)  # clamps past the end


def test_lr_schedule_constant_when_min_ratio_is_one():
    assert all(lr_factor(s, 5, 100, 1.0) == pytest.approx(1.0) for s in range(5, 100))


def test_epoch_sampler_covers_each_index_once_per_epoch():
    s = EpochSampler(10, 3, seed=0)
    epoch = torch.cat([s.next() for _ in range(3)])  # 9 of 10; last partial batch dropped
    assert len(set(epoch.tolist())) == 9


def test_epoch_sampler_resumes_exactly():
    a = EpochSampler(50, 8, seed=1)
    for _ in range(9):
        a.next()
    state = a.state_dict()
    b = EpochSampler(50, 8, seed=999)
    b.load_state_dict(state)
    for _ in range(20):
        assert torch.equal(a.next(), b.next())


def test_epoch_sampler_full_batch():
    s = EpochSampler(10, 512, seed=0)
    assert sorted(s.next().tolist()) == list(range(10))


def test_weight_decay_skips_biases_and_norms():
    model = build_model(tiny_modular().model, vocab_size=20, max_len=8)
    decay, no_decay = make_optimizer(model, tiny_modular().optim).param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay["params"]) and all(p.ndim == 1 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_build_model_rejects_short_max_len():
    m = tiny_modular().model
    m.max_len = 4
    with pytest.raises(ValueError, match="shorter"):
        build_model(m, vocab_size=20, max_len=6)


# --- data assembly ----------------------------------------------------------


def test_addition_datasets_include_length_sets():
    tok, sets, final = build_datasets(tiny_addition())
    assert set(sets) == {"train", "val", "test", "len3", "len4"}
    assert final == ["test", "len3", "len4"]
    for name, n in (("len3", 3), ("len4", 4)):
        for seq, start in (sets[name][i] for i in range(len(sets[name]))):
            a_digits = tok.decode(seq[1 : 1 + n])
            assert tok.decode([seq[1 + n]]) == ["+"] and len(a_digits) == n


# --- end-to-end -------------------------------------------------------------


def test_train_end_to_end(tmp_path):
    summary = train(tiny_modular(steps=60), seed=0, out_dir=tmp_path, verbose=False)
    for f in ("config.yaml", "ckpt.pt", "metrics.json", "metrics.jsonl"):
        assert (tmp_path / f).exists(), f
    assert list(tmp_path.glob("events.out.tfevents.*"))
    on_disk = json.loads((tmp_path / "metrics.json").read_text())
    assert on_disk == json.loads(json.dumps(summary))
    assert set(summary["final"]) == {"train", "val", "test"}
    assert summary["n_params"] > 0 and summary["steps"] == 60 and not summary["stopped_early"]
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    evals = [r for r in rows if "eval/train_loss" in r]
    assert [r["step"] for r in evals] == [0, 10, 20, 30, 40, 50, 60]
    assert evals[-1]["eval/train_loss"] < evals[0]["eval/train_loss"]
    assert load_config(tmp_path / "config.yaml") == tiny_modular(steps=60)


def test_resume_matches_uninterrupted_run(tmp_path):
    cfg = tiny_modular(steps=40)
    full = train(cfg, seed=3, out_dir=tmp_path / "full", verbose=False)
    assert train(cfg, seed=3, out_dir=tmp_path / "split", stop_at=20, verbose=False) is None
    resumed = train(cfg, seed=3, out_dir=tmp_path / "split", resume=True, verbose=False)

    a = torch.load(tmp_path / "full" / "ckpt.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)["model"]
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert full["final"] == resumed["final"]
    assert full["steps_to_target_val_acc"] == resumed["steps_to_target_val_acc"]


def test_early_stop_after_target(tmp_path):
    # target 0.0 is met at the step-0 eval, so the run must stop exactly 25 steps later
    cfg = tiny_modular(steps=100, target_val_acc=0.0, stop_after_target=25)
    summary = train(cfg, seed=0, out_dir=tmp_path, verbose=False)
    assert summary["steps_to_target_val_acc"] == 0
    assert summary["steps"] == 25 and summary["stopped_early"]
    assert torch.load(tmp_path / "ckpt.pt", weights_only=False)["step"] == 25
    assert set(summary["final"]) == {"train", "val", "test"}


def test_early_stop_never_triggers_before_target(tmp_path):
    cfg = tiny_modular(steps=30, target_val_acc=1.01, stop_after_target=5)  # unreachable target
    summary = train(cfg, seed=0, out_dir=tmp_path, verbose=False)
    assert summary["steps_to_target_val_acc"] is None
    assert summary["steps"] == 30 and not summary["stopped_early"]


def test_resume_with_early_stop_matches_uninterrupted_run(tmp_path):
    cfg = tiny_modular(steps=100, target_val_acc=0.0, stop_after_target=25)
    full = train(cfg, seed=1, out_dir=tmp_path / "full", verbose=False)
    train(cfg, seed=1, out_dir=tmp_path / "split", stop_at=12, verbose=False)
    resumed = train(cfg, seed=1, out_dir=tmp_path / "split", resume=True, verbose=False)
    assert resumed["steps"] == full["steps"] == 25
    a = torch.load(tmp_path / "full" / "ckpt.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert full["final"] == resumed["final"]


def test_teacher_forced_exact_match_equals_greedy_decoding(tmp_path):
    cfg = tiny_addition(steps=300)
    train(cfg, seed=0, out_dir=tmp_path, verbose=False)
    tok, sets, _ = build_datasets(cfg)
    data = to_tensors(sets["test"], tok.pad_id, torch.device("cpu"))
    max_len = max(int(to_tensors(ds, tok.pad_id, torch.device("cpu"))["lengths"].max()) for ds in sets.values())
    model = build_model(cfg.model, tok.vocab_size, max_len)
    model.load_state_dict(torch.load(tmp_path / "ckpt.pt", weights_only=False)["model"])
    model.eval()

    x, y, _ = take(data, slice(None))
    with torch.no_grad():
        tf = exact_match(model(x), y).tolist()

    prompts = [seq[:start] for seq, start in (sets["test"][i] for i in range(len(sets["test"])))]
    answers = [seq[start:] for seq, start in (sets["test"][i] for i in range(len(sets["test"])))]
    gen = greedy_generate(model, prompts, max_new_tokens=max(map(len, answers)), eos_id=tok.eos_id, pad_id=tok.pad_id)
    greedy = [g == a for g, a in zip(gen, answers)]

    assert tf == greedy
    assert 0 < sum(greedy) < len(greedy), "want a mix of right and wrong answers for a meaningful check"
    assert evaluate(model, data)["acc"] == pytest.approx(sum(greedy) / len(greedy))
    for g in gen:  # every generation that ended properly decodes to a number
        if g and g[-1] == tok.eos_id:
            toks = tok.decode(g[:-1])
            assert EOS not in toks
            parse_number(toks, "reversed")


class _ConstantModel(torch.nn.Module):
    """Always predicts `token`."""

    def __init__(self, vocab, token):
        super().__init__()
        self.vocab, self.token = vocab, token
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        out = torch.zeros(*x.shape, self.vocab)
        out[..., self.token] = 1.0
        return out


def test_greedy_generate_stops_at_eos_and_at_budget():
    prompts = [[1, 5], [1, 5, 6, 7], [1]]
    assert greedy_generate(_ConstantModel(10, 2), prompts, 5, eos_id=2, pad_id=0) == [[2], [2], [2]]
    assert greedy_generate(_ConstantModel(10, 7), prompts, 3, eos_id=2, pad_id=0) == [[7, 7, 7]] * 3


def test_swap_train_needs_unordered_pairs():
    with pytest.raises(ValueError, match="swap_train"):
        config_from_dict({"task": "modular", "data": {"swap_train": True}})


@pytest.mark.parametrize("swap", [False, True])
def test_build_datasets_unordered(swap):
    cfg = config_from_dict({"task": "modular", "data": {"p": 13, "train_frac": 0.4, "pairs": "unordered", "swap_train": swap}})
    _, sets, final = build_datasets(cfg)
    s = split_modular_unordered(13, 0.4, 0, swap)
    assert len(sets["train"]) == len(s.train) and len(sets["val"]) == len(s.val) and final == ["test"]


def test_greedy_generate_force_length():
    prompts = [[1, 5], [1, 5, 6, 7], [1]]
    # a model that always wants to stop: <eos> is blocked, so it falls back to its next-best token
    assert greedy_generate(_ConstantModel(10, 2), prompts, 4, eos_id=2, pad_id=0, force_length=True) == [[0, 0, 0, 2]] * 3
    # a model that never stops gets <eos> forced at the budget
    assert greedy_generate(_ConstantModel(10, 7), prompts, 3, eos_id=2, pad_id=0, force_length=True) == [[7, 7, 2]] * 3
