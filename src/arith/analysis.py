"""Error analysis for multi-digit addition runs (Experiment 5).

    python scripts/analyze.py runs/exp3_length_gen runs/exp3b_randpos runs/exp3b_abacus

For every finished run (a directory with config.yaml, ckpt.pt and metrics.json) this
rebuilds the model from its checkpoint, greedy-decodes fresh *probe* sets and writes
analysis.json next to the run. It then writes analysis.md per sweep directory with
mean +/- std over seeds.

Probe sets are separate from the headline sets: both operands have exactly d digits for
d in PROBE_DIGITS, drawn with their own seeds, excluding every train, val, test and
headline length-eval pair. The headline len6/len8 numbers stay those in metrics.json;
the probes only describe *how* models fail, so a follow-up designed from them does not
peek at the headline sets.

Per example (digit indices are by significance: 0 = units):
    exact        greedy answer equals the target (including <eos>)
    outcome      short: <eos> before the target length; right: <eos> exactly there;
                 long: no <eos> within the target length
    digit_ok[k]  answer digit k is right (aligned from the units digit; missing = wrong)
    carry_in[k]  the target's digit k receives a carry
    low_ok       the max_digits (training length) least significant digits are all right
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import zlib
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any

import torch

from .config import AdditionData, RunConfig, load_config
from .data.modular import Example
from .data.multidigit import DigitOrder, format_addition, make_length_eval, make_splits, sample_unique
from .data.tokenizer import DIGITS, EOS, digit_tokenizer
from .data.torch_data import ArithDataset
from .evaluate import greedy_answers
from .train import build_model, eval_position_seed, resolve_amp, resolve_device, to_tensors

PROBE_DIGITS = (3, 4, 5, 6, 7, 8)
OUTCOMES = ("short", "right", "long")


# --- per-example helpers ----------------------------------------------------


def carry_ins(a: int, b: int) -> list[int]:
    """carry_in[k] for every digit of a + b, by significance (carry_in[0] = 0)."""
    da, db = [int(c) for c in str(a)[::-1]], [int(c) for c in str(b)[::-1]]
    out, carry = [], 0
    for k in range(len(str(a + b))):
        out.append(carry)
        carry = ((da[k] if k < len(da) else 0) + (db[k] if k < len(db) else 0) + carry) // 10
    return out


def digits_by_significance(answer: list[str], order: DigitOrder) -> list[str]:
    """Answer tokens before <eos>, units first."""
    body = answer[: answer.index(EOS)] if EOS in answer else answer
    return list(body) if order == "reversed" else list(body[::-1])


def example_record(ex: Example, gen: list[str], target: list[str], order: DigitOrder, low_digits: int) -> dict[str, Any]:
    """Describe one greedy answer. gen and target are answer tokens, <eos> included if produced."""
    if EOS in gen:
        g, t = gen.index(EOS) + 1, len(target)
        outcome = "short" if g < t else "right" if g == t else "long"
    else:
        outcome = "long"
    want = str(ex.c)[::-1]
    got = digits_by_significance(gen, order)
    digit_ok = [k < len(got) and got[k] == want[k] for k in range(len(want))]
    carry = carry_ins(ex.a, ex.b)
    return {
        "exact": gen == target,
        "outcome": outcome,
        "digit_ok": digit_ok,
        "carry_in": carry,
        "n_carries": sum(carry),
        "low_ok": all(digit_ok[:low_digits]),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates over one probe set."""
    n = len(records)
    width = max(len(r["digit_ok"]) for r in records)
    digit_acc = []
    for k in range(width):
        oks = [r["digit_ok"][k] for r in records if k < len(r["digit_ok"])]
        digit_acc.append(sum(oks) / len(oks))
    by_carry: dict[int, list[bool]] = defaultdict(list)
    by_ncarries: dict[int, list[bool]] = defaultdict(list)
    for r in records:
        for ok, c in zip(r["digit_ok"], r["carry_in"]):
            by_carry[c].append(ok)
        by_ncarries[r["n_carries"]].append(r["exact"])
    return {
        "n": n,
        "exact": sum(r["exact"] for r in records) / n,
        "outcome": {o: sum(r["outcome"] == o for r in records) / n for o in OUTCOMES},
        "low_ok": sum(r["low_ok"] for r in records) / n,
        "digit_acc": digit_acc,
        "digit_acc_by_carry_in": {str(c): sum(v) / len(v) for c, v in sorted(by_carry.items())},
        "exact_by_n_carries": {str(c): {"acc": sum(v) / len(v), "n": len(v)} for c, v in sorted(by_ncarries.items())},
    }


# --- data -------------------------------------------------------------------


def run_examples(d: AdditionData) -> dict[str, list[Example]]:
    """Every set a run trained or was scored on, as examples (mirrors train.build_datasets)."""
    s = make_splits(d.n_train, d.n_val, d.n_test, d.max_digits, d.data_seed, d.min_digits)
    sets = {"train": s.train, "val": s.val, "test": s.test}
    train_pairs = {(e.a, e.b) for e in s.train}
    for n in d.eval_lengths:
        sets[f"len{n}"] = make_length_eval(d.n_length_eval, n, seed=d.data_seed * 100 + n, exclude=train_pairs)
    return sets


def probe_examples(d: AdditionData, n: int, n_digits: int, exclude: set[tuple[int, int]]) -> list[Example]:
    """Probe set for one digit count: its own seed, disjoint from `exclude`."""
    seed = zlib.crc32(f"probe/{d.data_seed}/{n_digits}".encode())
    return sample_unique(random.Random(seed), n, n_digits, n_digits, exclude=exclude)


def probe_sets(d: AdditionData, n: int, digits: tuple[int, ...]) -> tuple[dict[int, list[Example]], int]:
    """Probe sets per digit count, and the longest collated length among the run's own sets."""
    own = run_examples(d)
    fmt = partial(format_addition, order=d.order)
    # collated length = sequence length - 1 (the model never reads the final <eos>)
    max_len = max(len(fmt(e)) - 1 for exs in own.values() for e in exs)
    used = {(e.a, e.b) for exs in own.values() for e in exs}
    return {k: probe_examples(d, n, k, used) for k in digits}, max_len


# --- one run ----------------------------------------------------------------


@torch.no_grad()
def analyze_run(
    run_dir: str | Path,
    n_per_probe: int = 1000,
    device: str = "auto",
    digits: tuple[int, ...] = PROBE_DIGITS,
    force_length: bool = False,
) -> dict[str, Any]:
    """force_length: decode every answer at exactly its target length (<eos> blocked until then),
    to separate errors in when to stop from errors in the digits themselves."""
    run_dir = Path(run_dir)
    cfg: RunConfig = load_config(run_dir / "config.yaml")
    if cfg.task != "addition":
        raise ValueError(f"{run_dir}: error analysis is for task: addition")
    d = cfg.data
    assert isinstance(d, AdditionData)
    dev = resolve_device(device)
    amp_dtype = resolve_amp(cfg.train.amp, dev)
    tok = digit_tokenizer()

    probes, max_len = probe_sets(d, n_per_probe, digits)
    fmt = partial(format_addition, order=d.order)
    probe_len = max(len(fmt(e)) - 1 for exs in probes.values() for e in exs)
    if cfg.model.pos_encoding == "learned" and cfg.model.position_ids == "contiguous" and probe_len > max_len:
        raise ValueError(f"probes need {probe_len} positions; the learned table has {max_len}")

    model = build_model(cfg.model, tok.vocab_size, max_len, tuple(tok.token_to_id(c) for c in DIGITS)).to(dev)
    model.load_state_dict(torch.load(run_dir / "ckpt.pt", map_location=dev, weights_only=False)["model"])
    model.eval()

    random_pos = cfg.model.position_ids == "random"
    result: dict[str, Any] = {"probe_digits": list(digits), "n_per_probe": n_per_probe, "force_length": force_length, "probes": {}}
    for k, exs in probes.items():
        ds = ArithDataset.from_examples(tok, exs, fmt)
        seed = eval_position_seed(f"probe{k}", d.data_seed) if random_pos else None
        data = to_tensors(ds, tok.pad_id, dev, seed, cfg.model.max_position)
        gen, target = greedy_answers(model, data, tok.eos_id, tok.pad_id, cfg.train.eval_batch_size, amp_dtype, force_length)
        records = [
            example_record(e, tok.decode(g), tok.decode(t), d.order, d.max_digits)
            for e, g, t in zip(exs, gen, target)
        ]
        result["probes"][str(k)] = summarize_records(records)
    return result


# --- aggregation ------------------------------------------------------------


def mean_std(xs: list[float]) -> tuple[float, float]:
    return statistics.fmean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0


def pct(xs: list[float]) -> str:
    m, s = mean_std([100 * x for x in xs])
    return f"{m:.1f} ± {s:.1f}"


def group_runs(root: Path, name: str = "analysis.json") -> dict[str, list[dict[str, Any]]]:
    """<name> of every run under root, grouped by point (the run directory's parent)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in sorted(root.rglob(name)):
        groups[f.parent.parent.name].append(json.loads(f.read_text(encoding="utf-8")))
    return dict(groups)


def report(root: Path, show_digits: tuple[int, ...] = (6, 8), name: str = "analysis.json") -> str:
    """Markdown tables, mean ± std over seeds, for one sweep directory."""
    groups = group_runs(root, name)
    if not groups:
        return f"no {name} under {root}\n"
    digits = groups[next(iter(groups))][0]["probe_digits"]
    seeds = {g: len(rs) for g, rs in groups.items()}
    forced = groups[next(iter(groups))][0].get("force_length", False)
    out = [f"# Error analysis: {root.name}" + (" (forced answer length)" if forced else ""), "",
           *(["Diagnostic decoding: <eos> is blocked until the answer has its target length, then forced,",
              "so 'short' and 'long' cannot occur. Every digit is still the model's own greedy choice.", ""]
             if forced else []),
           f"Probe sets: {groups[next(iter(groups))][0]['n_per_probe']} problems per digit count, both operands",
           "exactly d digits, disjoint from train/val/test and the headline len sets. Mean ± std over seeds",
           "(seed counts per row). Digit indices are by significance: d0 = units.", ""]

    def table(title: str, cols: list[str], cell) -> None:
        out.extend([f"## {title}", "", "| point | seeds | " + " | ".join(cols) + " |",
                    "|---|---|" + "---|" * len(cols)])
        for g, rs in groups.items():
            out.append(f"| {g} | {seeds[g]} | " + " | ".join(cell(rs, c) for c in cols) + " |")
        out.append("")

    def probe(rs, k):
        return [r["probes"][str(k)] for r in rs]

    table("Exact match % by operand digits", [f"{k}d" for k in digits],
          lambda rs, c: pct([p["exact"] for p in probe(rs, int(c[:-1]))]))
    table("Low digits right % (the 4 least significant answer digits all correct)", [f"{k}d" for k in digits],
          lambda rs, c: pct([p["low_ok"] for p in probe(rs, int(c[:-1]))]))
    for k in show_digits:
        if k not in digits:
            continue
        table(f"Answer length at {k} digits (% short / right / long)", list(OUTCOMES),
              lambda rs, c, k=k: pct([p["outcome"][c] for p in probe(rs, k)]))
        width = len(probe(groups[next(iter(groups))], k)[0]["digit_acc"])
        table(f"Digit accuracy % by significance at {k} digits", [f"d{j}" for j in range(width)],
              lambda rs, c, k=k: f"{statistics.fmean(100 * p['digit_acc'][int(c[1:])] for p in probe(rs, k)):.0f}")
        table(f"Digit accuracy % by carry-in at {k} digits", ["no carry", "carry"],
              lambda rs, c, k=k: pct([p["digit_acc_by_carry_in"]["1" if c == "carry" else "0"] for p in probe(rs, k)]))
    return "\n".join(out)


def find_runs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("metrics.json") if (p.parent / "ckpt.pt").exists())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="sweep directories, e.g. runs/exp3_length_gen")
    ap.add_argument("--n", type=int, default=1000, help="problems per probe set")
    ap.add_argument("--digits", type=int, nargs="+", default=list(PROBE_DIGITS), help="operand digit counts to probe")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="recompute existing analysis.json")
    ap.add_argument("--forced-length", action="store_true",
                    help="decode at exactly the target length; writes analysis_forced.json / analysis_forced.md")
    args = ap.parse_args(argv)
    stem = "analysis_forced" if args.forced_length else "analysis"
    for root in map(Path, args.roots):
        for run in find_runs(root):
            out = run / f"{stem}.json"
            if out.exists() and not args.force:
                continue
            result = analyze_run(run, args.n, args.device, tuple(args.digits), args.forced_length)
            out.write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(f"analyzed {run.relative_to(root.parent)}", flush=True)
        md = report(root, tuple(d for d in (6, 8) if d in args.digits), f"{stem}.json")
        (root / f"{stem}.md").write_text(md, encoding="utf-8")
        print(f"wrote {root / f'{stem}.md'}", flush=True)
    return 0
