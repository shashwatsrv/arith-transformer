"""Grid sweeps: expand a sweep spec into one YAML config per grid point, then run every seed.

A spec looks like:

    name: exp3_length_gen
    base: configs/multidigit_add.yaml
    seeds: [0, 1, 2]
    grid:
      model.pos_encoding: [learned, sinusoidal, rope]
      data.order: [normal, reversed]
    set:                       # optional: applied to every point, not part of point names
      model.abacus: true

Each grid point becomes configs/sweeps/<name>/<point>.yaml, a complete config
that can be committed. Each (point, seed) is one run in runs/<name>/<point>/seed<k>/.
So one run is still exactly one YAML file plus one seed.

Re-running a sweep is safe: finished runs (metrics.json present) are skipped,
interrupted runs (ckpt.pt but no metrics.json) resume. A point's config cannot
change once any of its runs has started; the sweep refuses instead of mixing configs.

Runs are separate processes so one crash cannot take down the sweep, and
--jobs N runs N at once (useful when small models leave the GPU idle).
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import config_from_dict

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SweepSpec:
    name: str
    base: Path
    seeds: list[int]
    grid: dict[str, list[Any]]
    fixed: dict[str, Any] = field(default_factory=dict)  # the spec's optional `set:` section


@dataclass(frozen=True)
class Run:
    point: str
    seed: int
    config_path: Path
    out_dir: Path

    @property
    def status(self) -> str:
        if (self.out_dir / "metrics.json").exists():
            return "done"
        if (self.out_dir / "ckpt.pt").exists():
            return "partial"
        return "new"


def load_spec(path: str | Path) -> SweepSpec:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    unknown = set(raw) - {"name", "base", "seeds", "grid", "set"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    fixed = raw.get("set") or {}
    if not isinstance(fixed, dict):
        raise ValueError(f"{path}: set must map dotted keys to values")
    missing = {"name", "base", "seeds", "grid"} - set(raw)
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    grid = raw["grid"] or {}
    if not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError(f"{path}: grid must map dotted keys to non-empty lists")
    overlap = set(fixed) & set(grid)
    if overlap:
        raise ValueError(f"{path}: keys in both set and grid: {sorted(overlap)}")
    seeds = raw["seeds"]
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{path}: seeds must be a non-empty list without repeats")
    base = Path(raw["base"])
    if not base.is_absolute():
        base = REPO_ROOT / base
    return SweepSpec(name=str(raw["name"]), base=base, seeds=[int(s) for s in seeds], grid=grid, fixed=fixed)


def set_dotted(d: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    for p in parents:
        d = d.setdefault(p, {})
        if not isinstance(d, dict):
            raise ValueError(f"cannot set {key!r}: {p!r} is not a mapping")
    d[leaf] = value


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return "-".join(_fmt(x) for x in v)
    return str(v)


def point_name(overrides: dict[str, Any]) -> str:
    """e.g. {'model.pos_encoding': 'rope', 'data.order': 'normal'} -> 'pos_encoding=rope__order=normal'."""
    if not overrides:
        return "base"
    leaves = [k.split(".")[-1] for k in overrides]
    short = len(set(leaves)) == len(leaves)
    return "__".join(f"{k.split('.')[-1] if short else k}={_fmt(v)}" for k, v in overrides.items())


def expand(spec: SweepSpec) -> list[tuple[str, dict[str, Any]]]:
    """Every grid point as (name, full raw config dict), validated."""
    with open(spec.base, encoding="utf-8") as f:
        base = yaml.safe_load(f)
    keys = list(spec.grid)
    points = []
    for values in itertools.product(*(spec.grid[k] for k in keys)):
        overrides = dict(zip(keys, values))
        raw = deepcopy(base)
        for k, v in (spec.fixed | overrides).items():
            set_dotted(raw, k, v)
        name = point_name(overrides)
        try:
            config_from_dict(raw)
        except ValueError as e:
            raise ValueError(f"grid point {name}: {e}") from None
        points.append((name, raw))
    names = [n for n, _ in points]
    if len(set(names)) != len(names):
        raise ValueError("grid produces duplicate point names; check for repeated values")
    return points


def write_configs(spec: SweepSpec, config_dir: Path, runs_dir: Path) -> dict[str, Path]:
    """Write one YAML per point. Refuse to change a config whose runs have already started."""
    config_dir.mkdir(parents=True, exist_ok=True)
    base = spec.base.relative_to(REPO_ROOT) if spec.base.is_relative_to(REPO_ROOT) else spec.base
    header = f"# Generated by arith.sweep from sweep '{spec.name}' (base: {base.as_posix()}). Do not edit by hand.\n"
    paths = {}
    for name, raw in expand(spec):
        path = config_dir / f"{name}.yaml"
        text = header + yaml.safe_dump(raw, sort_keys=False)
        if path.exists() and path.read_text(encoding="utf-8") != text and (runs_dir / name).exists():
            raise RuntimeError(
                f"{path} would change but runs already exist in {runs_dir / name}. "
                "Use a new sweep name (or delete those runs) instead of mixing configs."
            )
        path.write_text(text, encoding="utf-8")
        paths[name] = path
    return paths


def plan_runs(spec: SweepSpec, configs: dict[str, Path], runs_dir: Path) -> list[Run]:
    """Seed-major order: every point for seed 0 first, so a partial sweep is already comparable."""
    return [Run(point, seed, path, runs_dir / point / f"seed{seed}") for seed in spec.seeds for point, path in configs.items()]


def run_subprocess(run: Run) -> int:
    """Run one training job in a fresh Python process; its output goes to <out_dir>/train.log."""
    run.out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", "arith.train", "--config", str(run.config_path), "--seed", str(run.seed), "--out", str(run.out_dir)]
    if run.status == "partial":
        cmd.append("--resume")
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    with open(run.out_dir / "train.log", "a", encoding="utf-8") as log:
        return subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def execute(runs: list[Run], runner: Callable[[Run], int] = run_subprocess, jobs: int = 1) -> list[Run]:
    """Run every unfinished run; return the ones that failed."""
    todo = [r for r in runs if r.status != "done"]
    print(f"{len(runs)} runs: {len(runs) - len(todo)} done, {len(todo)} to run", flush=True)
    failed: list[Run] = []
    lock = threading.Lock()  # one line per print, even with several worker threads

    def say(msg: str) -> None:
        with lock:
            print(msg, flush=True)

    def one(r: Run) -> None:
        say(f"start  {r.point} seed{r.seed}" + (" (resume)" if r.status == "partial" else ""))
        code = runner(r)
        ok = code == 0 and r.status == "done"
        say(f"{'done ' if ok else 'FAIL '}  {r.point} seed{r.seed}" + ("" if ok else f" (exit {code}, see {r.out_dir / 'train.log'})"))
        if not ok:
            with lock:
                failed.append(r)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        list(pool.map(one, todo))
    return failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="sweep spec YAML, e.g. configs/sweeps/exp3_length_gen.yaml")
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--jobs", type=int, default=1, help="runs to execute at the same time")
    ap.add_argument("--dry-run", action="store_true", help="write configs and list runs without training")
    args = ap.parse_args(argv)

    spec = load_spec(args.spec)
    runs_dir = Path(args.runs_root) / spec.name
    config_dir = Path(args.spec).resolve().parent / spec.name
    configs = write_configs(spec, config_dir, runs_dir)
    runs = plan_runs(spec, configs, runs_dir)
    print(f"sweep {spec.name}: {len(configs)} points x {len(spec.seeds)} seeds; configs in {config_dir}", flush=True)
    if args.dry_run:
        for r in runs:
            print(f"  [{r.status:>7}] {r.point} seed{r.seed}")
        return 0
    failed = execute(runs, jobs=args.jobs)
    if failed:
        print(f"{len(failed)} run(s) failed:", *(f"  {r.out_dir}" for r in failed), sep="\n")
        return 1
    print(f"all runs done. Summarize with: python scripts/aggregate.py {runs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
