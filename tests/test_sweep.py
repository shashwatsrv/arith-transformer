import json
import math
import statistics
from pathlib import Path

import pytest
import yaml

from arith.aggregate import format_table, main as aggregate_main, mean_std, summarize
from arith.config import config_from_dict, load_config, save_config
from arith.sweep import Run, execute, expand, load_spec, plan_runs, point_name, run_subprocess, set_dotted, write_configs
from arith.train import train

TINY_BASE = {
    "task": "modular",
    "data": {"p": 11, "train_frac": 0.5},
    "model": {"d_model": 16, "n_layers": 1, "n_heads": 2, "pos_encoding": "rope"},
    "optim": {"lr": 3e-3, "weight_decay": 0.1, "warmup_steps": 2},
    "train": {"steps": 20, "batch_size": 16, "amp": "none", "device": "cpu", "log_every": 10, "eval_every": 10, "ckpt_every": 100},
}


def write_spec(tmp_path: Path, grid=None, seeds=(0, 1), name="tiny") -> Path:
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(TINY_BASE, sort_keys=False))
    spec = tmp_path / "sweeps" / f"{name}.yaml"
    spec.parent.mkdir(exist_ok=True)
    grid = grid if grid is not None else {"optim.weight_decay": [0.0, 1.0], "model.pos_encoding": ["rope", "learned"]}
    # sort_keys=False: grid order decides point names, as it does in hand-written spec files
    spec.write_text(yaml.safe_dump({"name": name, "base": str(base), "seeds": list(seeds), "grid": grid}, sort_keys=False))
    return spec


def in_process(run: Run) -> int:
    train(load_config(run.config_path), run.seed, run.out_dir, resume=run.status == "partial", verbose=False)
    return 0


# --- spec and grid ----------------------------------------------------------


@pytest.mark.parametrize(
    "raw, match",
    [
        ({"name": "x", "base": "b.yaml", "seeds": [0]}, "missing"),
        ({"name": "x", "base": "b.yaml", "seeds": [0], "grid": {}, "extra": 1}, "unknown"),
        ({"name": "x", "base": "b.yaml", "seeds": [0, 0], "grid": {}}, "repeats"),
        ({"name": "x", "base": "b.yaml", "seeds": [0], "grid": {"optim.lr": []}}, "non-empty"),
        ({"name": "x", "base": "b.yaml", "seeds": [0], "grid": {"optim.lr": 0.1}}, "non-empty"),
    ],
)
def test_bad_specs_rejected(tmp_path, raw, match):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=match):
        load_spec(p)


def test_point_names():
    assert point_name({}) == "base"
    assert point_name({"model.pos_encoding": "rope", "data.order": "normal"}) == "pos_encoding=rope__order=normal"
    assert point_name({"optim.lr": 1e-3, "optim.betas": [0.9, 0.98], "model.tie_embeddings": True}) == "lr=0.001__betas=0.9-0.98__tie_embeddings=true"
    # same leaf name under two sections -> fall back to full dotted keys
    assert point_name({"model.dropout": 0.1, "data.dropout": 0.2}) == "model.dropout=0.1__data.dropout=0.2"


def test_set_dotted_creates_sections():
    d = {"model": {"d_model": 8}}
    set_dotted(d, "model.n_layers", 3)
    set_dotted(d, "optim.lr", 0.1)
    assert d == {"model": {"d_model": 8, "n_layers": 3}, "optim": {"lr": 0.1}}


def test_expand_applies_overrides(tmp_path):
    points = expand(load_spec(write_spec(tmp_path)))
    assert [n for n, _ in points] == [
        "weight_decay=0__pos_encoding=rope",
        "weight_decay=0__pos_encoding=learned",
        "weight_decay=1__pos_encoding=rope",
        "weight_decay=1__pos_encoding=learned",
    ]
    cfg = config_from_dict(points[3][1])
    assert cfg.optim.weight_decay == 1.0 and cfg.model.pos_encoding == "learned"
    assert cfg.model.d_model == 16  # untouched base values survive


def test_fixed_overrides_apply_everywhere_but_stay_out_of_names(tmp_path):
    p = write_spec(tmp_path, grid={"optim.weight_decay": [0.0, 1.0]})
    raw = yaml.safe_load(p.read_text())
    raw["set"] = {"model.pos_encoding": "learned", "train.steps": 7}
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    points = expand(load_spec(p))
    assert [n for n, _ in points] == ["weight_decay=0", "weight_decay=1"]
    for _, cfg in points:
        c = config_from_dict(cfg)
        assert c.model.pos_encoding == "learned" and c.train.steps == 7

    raw["set"] = {"optim.weight_decay": 0.5}
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="both set and grid"):
        load_spec(p)


def test_expand_validates_every_point(tmp_path):
    spec = load_spec(write_spec(tmp_path, grid={"model.pos_encoding": ["rope", "alibi"]}))
    with pytest.raises(ValueError, match="pos_encoding=alibi"):
        expand(spec)
    spec = load_spec(write_spec(tmp_path, grid={"optim.learning_rate": [0.1]}))
    with pytest.raises(ValueError, match="unknown keys"):
        expand(spec)


def test_write_configs_and_freeze_guard(tmp_path):
    spec = load_spec(write_spec(tmp_path))
    cfg_dir, runs_dir = tmp_path / "cfgs", tmp_path / "runs"
    paths = write_configs(spec, cfg_dir, runs_dir)
    assert len(paths) == 4
    for name, path in paths.items():
        assert path.read_text().startswith("# Generated by arith.sweep")
        assert load_config(path) == config_from_dict(dict(expand(spec))[name])

    # rewriting the same configs is fine
    write_configs(spec, cfg_dir, runs_dir)
    # changing the base is fine while no runs exist ...
    TINY_BASE["train"]["steps"] = 21
    try:
        write_configs(spec, cfg_dir, runs_dir)
        # ... but refused once a point has runs
        (runs_dir / "weight_decay=0__pos_encoding=rope" / "seed0").mkdir(parents=True)
        TINY_BASE["train"]["steps"] = 22
        spec_path = write_spec(tmp_path)
        with pytest.raises(RuntimeError, match="runs already exist"):
            write_configs(load_spec(spec_path), cfg_dir, runs_dir)
    finally:
        TINY_BASE["train"]["steps"] = 20


def test_plan_is_seed_major(tmp_path):
    spec = load_spec(write_spec(tmp_path))
    runs = plan_runs(spec, write_configs(spec, tmp_path / "c", tmp_path / "r"), tmp_path / "r")
    assert [r.seed for r in runs] == [0] * 4 + [1] * 4
    assert runs[0].out_dir == tmp_path / "r" / "weight_decay=0__pos_encoding=rope" / "seed0"


# --- execution --------------------------------------------------------------


def test_execute_runs_then_skips_done(tmp_path):
    spec = load_spec(write_spec(tmp_path, grid={"optim.weight_decay": [0.0, 1.0]}))
    runs_dir = tmp_path / "runs"
    runs = plan_runs(spec, write_configs(spec, tmp_path / "c", runs_dir), runs_dir)
    assert execute(runs, runner=in_process, jobs=2) == []
    assert all(r.status == "done" for r in runs)

    calls = []
    assert execute(runs, runner=lambda r: calls.append(r) or 0) == []
    assert calls == []


def test_execute_reports_failures(tmp_path):
    spec = load_spec(write_spec(tmp_path, grid={"optim.weight_decay": [0.0]}, seeds=[0]))
    runs_dir = tmp_path / "runs"
    runs = plan_runs(spec, write_configs(spec, tmp_path / "c", runs_dir), runs_dir)
    assert execute(runs, runner=lambda r: 0) == runs  # exit 0 but no metrics.json is still a failure
    assert execute(runs, runner=lambda r: 1) == runs


def test_subprocess_runner_resumes_partial_run(tmp_path):
    spec = load_spec(write_spec(tmp_path, grid={"optim.weight_decay": [0.0]}, seeds=[0]))
    runs_dir = tmp_path / "runs"
    (run,) = plan_runs(spec, write_configs(spec, tmp_path / "c", runs_dir), runs_dir)
    train(load_config(run.config_path), run.seed, run.out_dir, stop_at=10, verbose=False)
    assert run.status == "partial"
    assert run_subprocess(run) == 0, (run.out_dir / "train.log").read_text()
    assert run.status == "done"
    assert "--resume" not in (run.out_dir / "train.log").read_text()  # log holds the training output
    assert json.loads((run.out_dir / "metrics.json").read_text())["steps"] == 20


# --- aggregation ------------------------------------------------------------


def fake_run(root: Path, group: str, seed: int, wd: float, steps_to_target, test_acc: float, train_curve=None):
    d = root / group / f"seed{seed}"
    d.mkdir(parents=True)
    cfg = dict(TINY_BASE, optim=dict(TINY_BASE["optim"], weight_decay=wd))
    save_config(config_from_dict(cfg), d / "config.yaml")
    metrics = {
        "seed": seed,
        "steps": 20,
        "target_val_acc": 0.95,
        "steps_to_target_val_acc": steps_to_target,
        "n_params": 1234,
        "train_time_s": 10.0 + seed,
        "final": {"val": {"acc": 1.0, "loss": 0.0}, "test": {"acc": test_acc, "loss": 0.1}},
    }
    (d / "metrics.json").write_text(json.dumps(metrics))
    if train_curve is not None:  # {step: train acc}, written as eval rows of metrics.jsonl
        rows = [{"step": 0, "train/loss": 1.0}] + [{"step": k, "eval/train_acc": v, "eval/val_acc": 0.0} for k, v in train_curve.items()]
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_mean_std():
    assert mean_std([1.0, 2.0, 3.0]) == (2.0, 1.0)
    m, s = mean_std([5.0])
    assert m == 5.0 and math.isnan(s)
    assert all(math.isnan(x) for x in mean_std([]))


def test_summarize_groups_and_stats(tmp_path):
    fake_run(tmp_path, "wd=0", 0, 0.0, 300, 0.90)
    fake_run(tmp_path, "wd=0", 1, 0.0, None, 0.80)
    fake_run(tmp_path, "wd=0", 2, 0.0, 500, 0.70)
    fake_run(tmp_path, "wd=1", 0, 1.0, 100, 1.00)
    summary, per_seed, vary = summarize(tmp_path)
    assert vary == ["optim.weight_decay"]
    assert len(per_seed) == 4
    a, b = sorted(summary, key=lambda r: r["group"])
    assert a["n_seeds"] == 3 and a["seeds"] == "0 1 2"
    assert a["n_reached"] == 2 and a["steps_to_target_mean"] == 400 and a["steps_to_target_std"] == pytest.approx(statistics.stdev([300, 500]))
    assert a["test_acc_mean"] == pytest.approx(0.8) and a["test_acc_std"] == pytest.approx(0.1)
    assert b["n_seeds"] == 1 and math.isnan(b["test_acc_std"])

    table = format_table(summary, vary)
    assert "| weight_decay |" in table
    assert "400 ± 141 (2/3)" in table
    assert "80.0 ± 10.0" in table and "(n=1)" in table


def test_memorization_step_and_grokking_delay(tmp_path):
    curve = {100: 0.5, 200: 0.995, 300: 0.98, 400: 1.0}  # first >= 0.99 at step 200
    fake_run(tmp_path, "g", 0, 0.0, 1200, 1.0, curve)
    fake_run(tmp_path, "g", 1, 0.0, 1600, 1.0, {100: 0.995})
    fake_run(tmp_path, "g", 2, 0.0, None, 0.1, {100: 1.0})  # memorized, never generalized
    summary, per_seed, _ = summarize(tmp_path)
    (row,) = summary
    assert [r["steps_to_memorize"] for r in sorted(per_seed, key=lambda r: r["seed"])] == [200, 100, 100]
    assert [r["grokking_delay"] for r in sorted(per_seed, key=lambda r: r["seed"])] == [1000, 1500, None]
    assert row["n_train_reached"] == 3 and row["steps_to_memorize_mean"] == pytest.approx(400 / 3)
    assert row["n_delay"] == 2 and row["grokking_delay_mean"] == 1250
    table = format_table(summary, [])
    assert "1250 ± 354 (2/3)" in table
    # only real eval sets become "<set> acc %" columns (regression: the memorization key once did too)
    assert [c for c in table.splitlines()[0].split(" | ") if c.endswith("acc %")] == ["val acc %", "test acc %"]
    # a stricter threshold moves the memorization step; no metrics.jsonl gives None
    summary, per_seed, _ = summarize(tmp_path, train_acc=0.999)
    assert [r["steps_to_memorize"] for r in sorted(per_seed, key=lambda r: r["seed"])] == [400, None, 100]
    fake_run(tmp_path, "h", 0, 0.0, 100, 1.0)
    summary, per_seed, _ = summarize(tmp_path)
    h = next(r for r in per_seed if r["group"] == "h")
    assert h["steps_to_memorize"] is None and h["grokking_delay"] is None


def test_summarize_refuses_mixed_configs(tmp_path):
    fake_run(tmp_path, "g", 0, 0.0, 100, 1.0)
    fake_run(tmp_path, "g", 1, 1.0, 100, 1.0)
    with pytest.raises(ValueError, match="mixes configs"):
        summarize(tmp_path)


def test_aggregate_main_writes_csvs(tmp_path, capsys):
    fake_run(tmp_path, "wd=0", 0, 0.0, 300, 0.9)
    fake_run(tmp_path, "wd=1", 0, 1.0, 100, 1.0)
    assert aggregate_main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "WARNING: fewer than 3 seeds" in out
    assert (tmp_path / "summary.csv").read_text().count("\n") == 3
    assert (tmp_path / "per_seed.csv").read_text().count("\n") == 3
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert md.startswith("| weight_decay |") and "WARNING" in md


def test_aggregate_real_sweep(tmp_path):
    spec = load_spec(write_spec(tmp_path, grid={"optim.weight_decay": [0.0, 1.0]}))
    runs_dir = tmp_path / "runs" / spec.name
    execute(plan_runs(spec, write_configs(spec, tmp_path / "c", runs_dir), runs_dir), runner=in_process)
    summary, per_seed, vary = summarize(runs_dir)
    assert vary == ["optim.weight_decay"]
    assert sorted(r["group"] for r in summary) == ["weight_decay=0", "weight_decay=1"]
    assert all(r["n_seeds"] == 2 for r in summary)
