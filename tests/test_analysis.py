"""Error analysis (Experiment 5)."""

from functools import partial

import pytest
import torch

from arith.analysis import (
    analyze_run,
    carry_ins,
    digits_by_significance,
    example_record,
    main,
    probe_sets,
    report,
    run_examples,
    summarize_records,
)
from arith.config import config_from_dict
from arith.data.modular import Example
from arith.data.multidigit import format_addition
from arith.data.torch_data import ArithDataset
from arith.data.tokenizer import DIGITS, EOS, digit_tokenizer
from arith.evaluate import evaluate
from arith.train import build_datasets, build_model, eval_position_seed, to_tensors, train

TOK = digit_tokenizer()


def test_carry_ins():
    assert carry_ins(95, 7) == [0, 1, 1]  # 5+7 carries into tens, 9+1 into hundreds
    assert carry_ins(12, 34) == [0, 0]
    assert carry_ins(999, 1) == [0, 1, 1, 1]
    assert carry_ins(0, 0) == [0]


def test_digits_by_significance():
    assert digits_by_significance(["1", "0", "2", EOS], "normal") == ["2", "0", "1"]
    assert digits_by_significance(["2", "0", "1", EOS], "reversed") == ["2", "0", "1"]
    assert digits_by_significance(["2", "0"], "reversed") == ["2", "0"]


@pytest.mark.parametrize("order", ["normal", "reversed"])
def test_example_record_outcomes(order):
    ex = Example(95, 7, 102)
    target = format_addition(ex, order)[-4:]  # 3 digits + <eos>
    right = example_record(ex, target, target, order, low_digits=2)
    assert right["exact"] and right["outcome"] == "right" and right["digit_ok"] == [True] * 3 and right["low_ok"]
    assert right["carry_in"] == [0, 1, 1] and right["n_carries"] == 2

    short = example_record(ex, target[:1] + [EOS], target, order, low_digits=2)
    assert short["outcome"] == "short" and not short["exact"]
    long = example_record(ex, target[:3] + ["5"], target, order, low_digits=2)
    assert long["outcome"] == "long"
    # reversed order keeps the units digit first, so extra digits do not shift the right ones;
    # in normal order they do (digits are aligned from the last digit written)
    assert long["digit_ok"] == ([True] * 3 if order == "reversed" else [False, False, False])


def test_digit_ok_aligns_from_units_in_normal_order():
    # 102 written normally; the model drops the leading 1 and stops: "0 2 <eos>"
    r = example_record(Example(95, 7, 102), ["0", "2", EOS], ["1", "0", "2", EOS], "normal", 2)
    assert r["digit_ok"] == [True, True, False] and r["low_ok"] and r["outcome"] == "short"
    # in reversed order the same truncation keeps the units digit first
    r = example_record(Example(95, 7, 102), ["2", "0", EOS], ["2", "0", "1", EOS], "reversed", 2)
    assert r["digit_ok"] == [True, True, False]


def test_summarize_records():
    recs = [
        example_record(Example(95, 7, 102), ["2", "0", "1", EOS], ["2", "0", "1", EOS], "reversed", 2),
        example_record(Example(12, 34, 46), ["6", "5", EOS], ["6", "4", EOS], "reversed", 2),
    ]
    s = summarize_records(recs)
    assert s["n"] == 2 and s["exact"] == 0.5 and s["outcome"]["right"] == 1.0
    assert s["digit_acc"] == [1.0, 0.5, 1.0]
    # carry-in digits: 2 (both right); no-carry digits: 3 of which the 4 in 46 is wrong
    assert s["digit_acc_by_carry_in"] == {"0": pytest.approx(2 / 3), "1": 1.0}
    assert s["exact_by_n_carries"] == {"0": {"acc": 0.0, "n": 1}, "2": {"acc": 1.0, "n": 1}}


def small_cfg(**model):
    return config_from_dict(
        {
            "task": "addition",
            "data": {"order": "reversed", "max_digits": 2, "n_train": 2000, "n_val": 200, "n_test": 200, "eval_lengths": [3], "n_length_eval": 100},
            "model": {"d_model": 32, "n_layers": 2, "n_heads": 4, "pos_encoding": "learned"} | model,
            "optim": {"lr": 3e-3, "weight_decay": 0.0, "warmup_steps": 20},
            "train": {"steps": 300, "batch_size": 64, "amp": "none", "device": "cpu", "log_every": 50, "eval_every": 100, "ckpt_every": 1000},
        }
    )


def test_run_examples_mirror_build_datasets():
    cfg = small_cfg()
    _, sets, _ = build_datasets(cfg)
    fmt = partial(format_addition, order=cfg.data.order)
    for name, exs in run_examples(cfg.data).items():
        assert sets[name].seqs == [TOK.encode(fmt(e)) for e in exs]


def test_probes_are_fresh_and_reproducible():
    d = small_cfg().data
    probes, max_len = probe_sets(d, 50, (2, 3))
    again, _ = probe_sets(d, 50, (2, 3))
    assert probes == again
    used = {(e.a, e.b) for exs in run_examples(d).values() for e in exs}
    for k, exs in probes.items():
        assert len(exs) == 50 and all(len(str(e.a)) == len(str(e.b)) == k for e in exs)
        assert not {(e.a, e.b) for e in exs} & used
    assert max_len == len(format_addition(Example(999, 999, 1998), "reversed")) - 1  # the len3 set


def load_model(cfg, run):
    _, sets, _ = build_datasets(cfg)
    max_len = max(len(s) - 1 for ds in sets.values() for s in ds.seqs)
    m = build_model(cfg.model, TOK.vocab_size, max_len, tuple(TOK.token_to_id(c) for c in DIGITS))
    m.load_state_dict(torch.load(run / "ckpt.pt", weights_only=False)["model"])
    return m


@pytest.mark.parametrize("model", [{}, {"position_ids": "random", "pos_encoding": "rope", "max_position": 32}])
def test_analyze_run_matches_teacher_forced_accuracy(tmp_path, model):
    cfg = small_cfg(**model)
    run = tmp_path / "seed0"
    train(cfg, seed=0, out_dir=run, verbose=False)
    result = analyze_run(run, n_per_probe=100, device="cpu", digits=(2, 3))

    # greedy exact match equals teacher-forced exact match on the same probes and positions
    m = load_model(cfg, run)
    probes, _ = probe_sets(cfg.data, 100, (2, 3))
    for k in (2, 3):
        ds = ArithDataset.from_examples(TOK, probes[k], partial(format_addition, order="reversed"))
        seed = eval_position_seed(f"probe{k}", 0) if cfg.model.position_ids == "random" else None
        data = to_tensors(ds, TOK.pad_id, torch.device("cpu"), seed, cfg.model.max_position)
        p = result["probes"][str(k)]
        assert p["exact"] == pytest.approx(evaluate(m, data)["acc"])
        assert sum(p["outcome"].values()) == pytest.approx(1.0)
        assert len(p["digit_acc"]) == k + 1
    assert result["probes"]["2"]["exact"] > 0, "trained model should solve some in-distribution probes"


def test_learned_table_too_short_for_probes(tmp_path):
    cfg = small_cfg()
    cfg.train.steps = 10
    train(cfg, seed=0, out_dir=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="learned table"):
        analyze_run(tmp_path, n_per_probe=20, device="cpu", digits=(2, 5))


def test_main_writes_analysis_and_report(tmp_path):
    cfg = small_cfg()
    cfg.train.steps = 50
    for seed in (0, 1):
        train(cfg, seed=seed, out_dir=tmp_path / "sweep" / "pt" / f"seed{seed}", verbose=False)
    assert main([str(tmp_path / "sweep"), "--n", "30", "--digits", "2", "3", "--device", "cpu"]) == 0
    assert (tmp_path / "sweep" / "pt" / "seed1" / "analysis.json").exists()
    md = (tmp_path / "sweep" / "analysis.md").read_text(encoding="utf-8")
    assert "| pt | 2 |" in md and "Exact match % by operand digits" in md
    assert report(tmp_path / "nothing").startswith("no analysis.json")


def test_forced_length_never_lowers_exact_match(tmp_path):
    cfg = small_cfg()
    run = tmp_path / "seed0"
    train(cfg, seed=0, out_dir=run, verbose=False)
    free = analyze_run(run, n_per_probe=100, device="cpu", digits=(2, 3))
    forced = analyze_run(run, n_per_probe=100, device="cpu", digits=(2, 3), force_length=True)
    assert forced["force_length"] and not free["force_length"]
    for k in ("2", "3"):
        assert forced["probes"][k]["outcome"]["right"] == pytest.approx(1.0)
        # an answer that was exact already had the right length, so forcing cannot change it
        assert forced["probes"][k]["exact"] >= free["probes"][k]["exact"]


def test_main_forced_length_writes_separate_files(tmp_path):
    cfg = small_cfg()
    cfg.train.steps = 50
    train(cfg, seed=0, out_dir=tmp_path / "sweep" / "pt" / "seed0", verbose=False)
    assert main([str(tmp_path / "sweep"), "--n", "20", "--digits", "2", "3", "--device", "cpu", "--forced-length"]) == 0
    assert (tmp_path / "sweep" / "pt" / "seed0" / "analysis_forced.json").exists()
    assert not (tmp_path / "sweep" / "pt" / "seed0" / "analysis.json").exists()
    assert "forced answer length" in (tmp_path / "sweep" / "analysis_forced.md").read_text(encoding="utf-8")
