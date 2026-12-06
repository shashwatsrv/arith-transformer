"""Aggregate finished runs into mean +/- std over seeds.

    python scripts/aggregate.py runs/exp3_length_gen

Finds every metrics.json under the given directory. Runs whose run directories
share a parent (runs/<sweep>/<point>/seed<k>) form one group. Within a group
the configs must be identical; otherwise it refuses rather than average
different settings.

std is the sample standard deviation (n-1). Steps to the target val accuracy is
averaged over the seeds that reached it, and the table shows how many did
(e.g. "2/3"), because dropping the seeds that never got there flatters the mean.

Two supporting metrics come from each run's metrics.jsonl (eval points only):
steps until train accuracy first reaches --train-acc (default 99%, "memorization"),
and the grokking delay = steps to the val target minus that step, over the seeds
that reached both.

Writes summary.csv (one row per group) and per_seed.csv (one row per run) next
to the runs, and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = tuple(v) if isinstance(v, list) else v
    return out


def mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return math.nan, math.nan
    return statistics.fmean(xs), statistics.stdev(xs) if len(xs) > 1 else math.nan


def first_eval_step(run_dir: Path, key: str, threshold: float) -> int | None:
    """First logged eval step where `key` (e.g. "eval/train_acc") is >= threshold; None if never."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if key in row and row[key] >= threshold:
                return row["step"]
    return None


def load_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    for mpath in sorted(root.rglob("metrics.json")):
        run_dir = mpath.parent
        cpath = run_dir / "config.yaml"
        if not cpath.exists():
            raise FileNotFoundError(f"{run_dir} has metrics.json but no config.yaml")
        with open(mpath, encoding="utf-8") as f:
            metrics = json.load(f)
        with open(cpath, encoding="utf-8") as f:
            config = flatten(yaml.safe_load(f))
        group = run_dir.parent.relative_to(root).as_posix() if run_dir.parent != root else "."
        runs.append({"group": group, "run_dir": run_dir, "metrics": metrics, "config": config})
    return runs


def varying_keys(configs: list[dict[str, Any]]) -> list[str]:
    keys = sorted(set().union(*configs)) if configs else []
    return [k for k in keys if len({repr(c.get(k)) for c in configs}) > 1]


def summarize(root: str | Path, train_acc: float = 0.99) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return (one row per group, one row per run, names of the config keys that vary across groups)."""
    root = Path(root)
    runs = load_runs(root)
    if not runs:
        raise FileNotFoundError(f"no metrics.json under {root}")
    for r in runs:
        r["train_step"] = first_eval_step(r["run_dir"], "eval/train_acc", train_acc)
        val_step = r["metrics"]["steps_to_target_val_acc"]
        r["delay"] = None if val_step is None or r["train_step"] is None else val_step - r["train_step"]

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        groups.setdefault(r["group"], []).append(r)
    for name, rs in groups.items():
        diff = varying_keys([r["config"] for r in rs])
        if diff:
            raise ValueError(f"group {name!r} mixes configs (differs in {diff}); not averaging")

    vary = varying_keys([rs[0]["config"] for rs in groups.values()])
    set_names = list(dict.fromkeys(s for r in runs for s in r["metrics"]["final"]))

    per_seed = []
    for r in runs:
        m = r["metrics"]
        row = {"group": r["group"], "seed": m["seed"], **{k: r["config"][k] for k in vary}}
        row |= {"steps_to_target": m["steps_to_target_val_acc"], "steps_to_train_acc": r["train_step"], "grokking_delay": r["delay"]}
        row |= {"n_params": m["n_params"], "train_time_s": m["train_time_s"]}
        for s in set_names:
            if s in m["final"]:
                row[f"{s}_acc"] = m["final"][s]["acc"]
                row[f"{s}_loss"] = m["final"][s]["loss"]
        per_seed.append(row)

    summary = []
    for name, rs in groups.items():
        ms = [r["metrics"] for r in rs]
        reached = [m["steps_to_target_val_acc"] for m in ms if m["steps_to_target_val_acc"] is not None]
        row: dict[str, Any] = {"group": name, **{k: rs[0]["config"][k] for k in vary}}
        row["n_seeds"] = len(ms)
        row["seeds"] = " ".join(str(m["seed"]) for m in sorted(ms, key=lambda m: m["seed"]))
        row["target_val_acc"] = ms[0]["target_val_acc"]
        row["steps_to_target_mean"], row["steps_to_target_std"] = mean_std(reached)
        row["n_reached"] = len(reached)
        row["train_acc_threshold"] = train_acc
        train_steps = [r["train_step"] for r in rs if r["train_step"] is not None]
        delays = [r["delay"] for r in rs if r["delay"] is not None]
        row["steps_to_train_acc_mean"], row["steps_to_train_acc_std"] = mean_std(train_steps)
        row["n_train_reached"] = len(train_steps)
        row["grokking_delay_mean"], row["grokking_delay_std"] = mean_std(delays)
        row["n_delay"] = len(delays)
        for s in set_names:
            accs = [m["final"][s]["acc"] for m in ms if s in m["final"]]
            row[f"{s}_acc_mean"], row[f"{s}_acc_std"] = mean_std(accs)
        row["n_params"] = ms[0]["n_params"]
        row["train_time_s_mean"], row["train_time_s_std"] = mean_std([m["train_time_s"] for m in ms])
        summary.append(row)
    return summary, per_seed, vary


def _pm(mean: float, std: float, scale: float = 1.0, digits: int = 1) -> str:
    if math.isnan(mean):
        return "-"
    s = f"{mean * scale:.{digits}f}"
    return s + (f" ± {std * scale:.{digits}f}" if not math.isnan(std) else " (n=1)")


def format_table(summary: list[dict[str, Any]], vary: list[str]) -> str:
    set_names = [k[: -len("_acc_mean")] for k in summary[0] if k.endswith("_acc_mean")]
    target = summary[0]["target_val_acc"]
    head = [k.split(".")[-1] for k in vary] or ["group"]
    head += ["seeds", f"steps to {target:.0%} val", f"steps to {summary[0]['train_acc_threshold']:.0%} train", "delay (val - train)"]
    head += [*(f"{s} acc %" for s in set_names), "params", "time (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in summary:
        cells = [str(r[k]) for k in vary] or [r["group"]]
        steps = _pm(r["steps_to_target_mean"], r["steps_to_target_std"], digits=0)
        cells += [str(r["n_seeds"]), f"{steps} ({r['n_reached']}/{r['n_seeds']})"]
        train = _pm(r["steps_to_train_acc_mean"], r["steps_to_train_acc_std"], digits=0)
        delay = _pm(r["grokking_delay_mean"], r["grokking_delay_std"], digits=0)
        cells += [f"{train} ({r['n_train_reached']}/{r['n_seeds']})", f"{delay} ({r['n_delay']}/{r['n_seeds']})"]
        cells += [_pm(r[f"{s}_acc_mean"], r[f"{s}_acc_std"], scale=100) for s in set_names]
        cells += [f"{r['n_params']:,}", _pm(r["train_time_s_mean"], r["train_time_s_std"], digits=0)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="directory to search for runs, e.g. runs/exp3_length_gen")
    ap.add_argument("--train-acc", type=float, default=0.99, help="train accuracy that counts as memorized (default 0.99)")
    args = ap.parse_args(argv)

    root = Path(args.root)
    summary, per_seed, vary = summarize(root, args.train_acc)
    table = format_table(summary, vary)
    few = [r["group"] for r in summary if r["n_seeds"] < 3]
    warning = f"WARNING: fewer than 3 seeds in {len(few)} group(s): {', '.join(few)}. Not reportable yet (CLAUDE.md: 3-5 seeds).\n" if few else ""
    write_csv(summary, root / "summary.csv")
    write_csv(per_seed, root / "per_seed.csv")
    # UTF-8 file copy: piped stdout on Windows uses the ANSI code page, which can garble the ± sign
    (root / "summary.md").write_text(table + "\n" + (f"\n{warning}" if warning else ""), encoding="utf-8")
    print(table)
    if warning:
        print("\n" + warning, end="")
    print(f"\nwrote summary.md, summary.csv and per_seed.csv in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
