"""Figures for the README from finished sweeps (run aggregate.py, analyze.py and fourier.py first).

    python scripts/make_plots.py              # writes figures/*.png
    python scripts/make_plots.py --runs runs --out figures

Every number comes from runs/<sweep>/summary.csv, analysis.json or fourier.json (mean +/- std
over seeds); nothing is recomputed here. A sweep that is missing is skipped with a note.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

# reference light palette (validated: first three categorical slots pass all-pairs CVD checks)
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#efefef"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "font.size": 9.5,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)
MARK = {"marker": "o", "markersize": 6, "markeredgecolor": "white", "markeredgewidth": 1.2}


def read_summary(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def steps(row: dict[str, str]) -> tuple[float, float, int, int]:
    """mean, std, seeds reached, seeds run."""
    return num(row["steps_to_target_mean"]), num(row["steps_to_target_std"]) or 0.0, int(row["n_reached"]), int(row["n_seeds"])


def fmt_steps(m: float) -> str:
    return f"{m / 1000:.1f}k" if m >= 1000 else f"{m:.0f}"


def errbar_log(m: float, s: float) -> list[list[float]]:
    s = 0.0 if math.isnan(s) else s
    return [[min(s, 0.9 * m)], [s]]  # keep the lower whisker above zero on a log axis


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)
    print(f"wrote {out / name}")


# --- Experiment 2 ---------------------------------------------------------------


def grokking_curves(runs: Path, out: Path) -> None:
    cases = [
        ("weight_decay=1__train_frac=0.3", "weight decay 1.0, 30% of pairs: groks"),
        ("weight_decay=0__train_frac=0.2", "weight decay 0, 20% of pairs: memorizes only"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (point, title) in zip(axes, cases):
        f = runs / "exp2_grokking" / point / "seed0" / "metrics.jsonl"
        rows = [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if "eval/val_acc" in r and r["step"] > 0]
        x = [r["step"] for r in rows]
        for key, label, color in (("eval/train_acc", "train", SERIES[0]), ("eval/val_acc", "validation", SERIES[1])):
            y = [100 * r[key] for r in rows]
            ax.plot(x, y, color=color, label=label)
            if point.startswith("weight_decay=0_"):  # lines end far apart only in the memorizing run
                ax.annotate(label, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
        ax.axhline(95, color="#999999", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("training step (log)")
    axes[0].set_ylabel("accuracy %")
    axes[0].legend(loc="center left")
    fig.suptitle("Grokking on (a + b) mod 97 (seed 0; dashed line: 95% target)", x=0.01, y=1.04, ha="left", fontsize=11.5)
    save(fig, out, "grokking_curves.png")


def grokking_heatmap(runs: Path, out: Path) -> None:
    rows = read_summary(runs / "exp2_grokking" / "summary.csv")
    wds = sorted({num(r["optim.weight_decay"]) for r in rows})
    fracs = sorted({num(r["data.train_frac"]) for r in rows})
    cell = {(num(r["optim.weight_decay"]), num(r["data.train_frac"])): steps(r) for r in rows}
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    norm = LogNorm(vmin=200, vmax=50000)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.grid(False)
    for i, wd in enumerate(wds):
        for j, fr in enumerate(fracs):
            m, s, k, n = cell[(wd, fr)]
            if k == 0:
                color, label, ink = NEUTRAL, "never", TEXT_2
            else:
                color = cmap(norm(m))
                label = fmt_steps(m) + ("" if k == n else f"\n({k}/{n})")
                ink = "white" if norm(m) > 0.45 else TEXT
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", lw=2))
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", color=ink, fontsize=9.5)
    ax.set_xlim(0, len(fracs))
    ax.set_ylim(0, len(wds))
    ax.set_xticks([j + 0.5 for j in range(len(fracs))], [f"{f:g}" for f in fracs])
    ax.set_yticks([i + 0.5 for i in range(len(wds))], [f"{w:g}" for w in wds])
    ax.set_xlabel("fraction of the 97 x 97 table used for training")
    ax.set_ylabel("weight decay")
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label="steps to 95% validation accuracy", shrink=0.85)
    ax.set_title("Experiment 2: steps to grok (mean of seeds that reached it; 50k budget)", loc="left")
    save(fig, out, "grokking_heatmap.png")


# --- Experiments 1, 4, 6b ------------------------------------------------------------


def line_steps(ax, xs: list[float], cells: list[tuple[float, float, int, int]], color: str, label: str, dy: float = 0) -> None:
    pts = [(x, c) for x, c in zip(xs, cells) if c[2] > 0]
    px = [x for x, _ in pts]
    py = [c[0] for _, c in pts]
    ax.plot(px, py, color=color, label=label, **MARK)
    for x, (m, s, k, n) in pts:
        ax.errorbar([x], [m], yerr=errbar_log(m, s), color=color, capsize=3, lw=1)
        if k < n:
            ax.annotate(f"{k}/{n} seeds", (x, m), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", color=TEXT_2, fontsize=8.5)
    if px:
        ax.annotate(label, (px[-1], py[-1]), xytext=(8, dy), textcoords="offset points", va="center", color=TEXT, fontsize=9)


def baselines(runs: Path, out: Path) -> None:
    rows = read_summary(runs / "exp1_baselines" / "summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for color, (arch, label, dy) in zip(SERIES, (("transformer", "Transformer", 0), ("mlp", "MLP", 7), ("lstm", "LSTM", -7))):
        sel = sorted((r for r in rows if r["model.arch"] == arch), key=lambda r: num(r["data.train_frac"]))
        line_steps(ax, [num(r["data.train_frac"]) for r in sel], [steps(r) for r in sel], color, label, dy)
    ax.set_yscale("log")
    ax.set_xticks([0.2, 0.3, 0.4, 0.5])
    ax.set_xlim(0.1, 0.57)
    ax.set_xlabel("fraction of the table used for training")
    ax.set_ylabel("steps to 95% validation (log)")
    ax.legend(loc="upper right")
    ax.set_title("Experiment 1: parameter-matched baselines (~420k params, wd 1.0)", loc="left")
    save(fig, out, "baselines.png")


def depth_width(runs: Path, out: Path) -> None:
    rows = read_summary(runs / "exp4_depthwidth_modular" / "summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for color, d in zip(SERIES, (64, 128, 256)):
        sel = sorted((r for r in rows if int(num(r["model.d_model"])) == d), key=lambda r: num(r["model.n_layers"]))
        line_steps(ax, [num(r["model.n_layers"]) for r in sel], [steps(r) for r in sel], color, f"width {d}")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4])
    ax.set_xlim(0.8, 4.9)
    ax.set_xlabel("layers")
    ax.set_ylabel("steps to 95% validation (log)")
    ax.legend(loc="upper left")
    ax.set_title("Experiment 4: depth x width on modular addition (30% of pairs)", loc="left")
    save(fig, out, "depth_width.png")


def commutativity(runs: Path, out: Path) -> None:
    rows = read_summary(runs / "exp6b_commutativity" / "summary.csv")
    fracs = sorted({num(r["data.train_frac"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.36
    for off, color, (swap, label) in zip((-w / 2 - 0.01, w / 2 + 0.01), SERIES, (("False", "one order"), ("True", "both orders"))):
        for j, fr in enumerate(fracs):
            r = next(r for r in rows if r["data.swap_train"] == swap and num(r["data.train_frac"]) == fr)
            m, s, k, n = steps(r)
            s = 0.0 if math.isnan(s) else s
            if k == 0:
                ax.text(j + off, 600, "not\nreached", ha="center", va="bottom", color=TEXT_2, fontsize=8)
                continue
            ax.bar(j + off, m, w, color=color, label=label if j == len(fracs) - 1 else None)
            ax.errorbar([j + off], [m], yerr=[[min(s, m)], [s]], color=TEXT_2, capsize=3, lw=1)
            ax.text(j + off, m + s + 500, fmt_steps(m) + ("" if k == n else f"\n({k}/{n} seeds)"), ha="center", va="bottom", color=TEXT, fontsize=8.5)
    ax.set_xticks(range(len(fracs)), [f"{f:g}" for f in fracs])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # room for the value labels
    ax.set_xlabel("fraction of unordered pairs {a, b} used for training")
    ax.set_ylabel("steps to 95% validation")
    ax.legend(loc="upper left")
    ax.set_title("Experiment 6b: training on both orders of each pair (50k budget)", loc="left")
    save(fig, out, "commutativity.png")


# --- Experiments 3, 3b, 5 -------------------------------------------------------------


def length_generalization(runs: Path, out: Path) -> None:
    cases = [
        ("exp3_length_gen", "pos_encoding=rope__order=reversed", "RoPE (Exp 3)"),
        ("exp3b_randpos", "pos_encoding=sinusoidal__order=reversed", "random positions + sinusoidal (Exp 3b)"),
        ("exp3b_abacus", "pos_encoding=none__order=reversed", "Abacus, no PE (Exp 3b)"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axvspan(2.6, 4.5, color=NEUTRAL, lw=0)
    ax.text(3.55, 103, "training lengths\n(1-4 digits)", ha="center", va="bottom", color=TEXT_2, fontsize=8.5)
    for color, (sweep, point, label) in zip(SERIES, cases):
        res = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((runs / sweep / point).glob("seed*/analysis.json"))]
        if not res:
            print(f"skip {sweep}/{point}: no analysis.json")
            continue
        digits = res[0]["probe_digits"]
        vals = [[100 * r["probes"][str(d)]["exact"] for r in res] for d in digits]
        m = [statistics.fmean(v) for v in vals]
        s = [statistics.stdev(v) if len(v) > 1 else 0.0 for v in vals]
        ax.plot(digits, m, color=color, label=f"{label}, n={len(res)}", **MARK)
        ax.fill_between(digits, [max(0, a - b) for a, b in zip(m, s)], [min(100, a + b) for a, b in zip(m, s)], color=color, alpha=0.12, lw=0)
    ax.set_ylim(-3, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(range(3, 9))
    ax.set_xlabel("digits per operand (probe sets, both operands that long)")
    ax.set_ylabel("exact match %")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Length generalization, reversed digit order (mean +/- std over seeds)", loc="left")
    save(fig, out, "length_generalization.png")


# --- Experiment 6a -------------------------------------------------------------------


def fourier_spectrum(runs: Path, out: Path) -> None:
    cases = [
        ("weight_decay=1__train_frac=0.3", "groks (wd 1.0, 30% of pairs)"),
        ("weight_decay=0__train_frac=0.2", "memorizes only (wd 0, 20% of pairs)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, (point, title) in zip(axes, cases):
        r = json.loads((runs / "exp2_grokking" / point / "seed0" / "fourier.json").read_text(encoding="utf-8"))
        e = r["embed"]["energy"]
        ax.bar(range(1, len(e) + 1), [100 * x for x in e], width=0.8, color=SERIES[0])
        ax.axhline(100 / len(e), color="#999999", lw=0.8, ls="--")
        ax.set_title(f"{title}\n90% of the energy in {r['embed']['n90']} of {len(e)} frequencies", loc="left", fontsize=10)
        ax.set_xlabel("frequency k (of Z_97)")
    axes[0].set_ylabel("% of embedding energy")
    fig.suptitle("Experiment 6a: Fourier spectrum of the residue embeddings (seed 0; dashed: uniform)", x=0.01, y=1.06, ha="left", fontsize=11.5)
    save(fig, out, "fourier_spectrum.png")


FIGURES = [grokking_curves, grokking_heatmap, baselines, depth_width, commutativity, length_generalization, fourier_spectrum]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args(argv)
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for fig in FIGURES:
        try:
            fig(runs, out)
        except FileNotFoundError as e:
            print(f"skip {fig.__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
