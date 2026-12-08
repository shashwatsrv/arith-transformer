"""Fourier analysis of residue embeddings for modular addition runs (Experiment 6).

    python scripts/fourier.py runs/exp2_grokking runs/exp1_baselines runs/exp4_depthwidth_modular

For every finished modular run this reads ckpt.pt, takes the rows of the input embedding
and of the output (unembedding) matrix that belong to the residues 0..p-1, and measures how
the energy of those rows spreads over the p // 2 Fourier frequencies of Z_p. It writes
fourier.json next to the run and fourier.md per sweep directory (mean +/- std over seeds).

A model that has learned the "clock" algorithm for (a + b) mod p represents residues with a
few frequencies, so its embedding energy is concentrated; a memorizing model has no reason
to be sparse. Per matrix W ([p, d], one row per residue):

    energy[k]  sum over columns of |DFT_k(W - mean row)|^2, k = 1..p // 2, normalized to sum 1
    top1/top5  fraction of the energy in the 1 / 5 largest frequencies
    n90        fewest frequencies that hold >= 90 % of the energy
    top_freqs  the 5 largest frequencies, largest first

The reference is a Gaussian matrix of the same shape (mean over RANDOM_DRAWS draws), which
is what the embedding looks like at initialization. The measures are scale invariant, so the
init scale does not matter.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .config import ModularData, RunConfig, load_config
from .data.tokenizer import modular_tokenizer

RANDOM_DRAWS = 20
MATRICES = ("embed", "unembed")


def spectrum(w: torch.Tensor) -> torch.Tensor:
    """Fraction of the (mean-removed) energy at each frequency 1..p // 2 of the rows of w ([p, d])."""
    w = w.double()
    f = torch.fft.rfft(w - w.mean(0, keepdim=True), dim=0)  # [p // 2 + 1, d]
    energy = f[1 : w.shape[0] // 2 + 1].abs().pow(2).sum(1)
    return energy / energy.sum()


def sparsity(frac: torch.Tensor) -> dict[str, Any]:
    order = torch.argsort(frac, descending=True)
    cum = torch.cumsum(frac[order], 0)
    return {
        "top1": float(cum[0]),
        "top5": float(cum[min(4, len(cum) - 1)]),
        "n90": int(torch.searchsorted(cum, torch.tensor(0.9, dtype=cum.dtype))) + 1,
        "top_freqs": [int(k) + 1 for k in order[:5]],
    }


def random_reference(p: int, d: int, draws: int = RANDOM_DRAWS) -> dict[str, float]:
    g = torch.Generator().manual_seed(0)
    s = [sparsity(spectrum(torch.randn(p, d, generator=g))) for _ in range(draws)]
    return {k: statistics.fmean(x[k] for x in s) for k in ("top1", "top5", "n90")}


def residue_matrices(state: dict[str, torch.Tensor], arch: str, p: int) -> dict[str, torch.Tensor]:
    """Input and output rows of the residue tokens, as [p, d] matrices."""
    ids = [modular_tokenizer(p).token_to_id(str(r)) for r in range(p)]
    if arch == "transformer":
        emb, head = state["tok_emb.weight"], state["head.weight"]
    elif arch == "lstm":
        emb, head = state["emb.weight"], state["head.weight"]
    elif arch == "mlp":
        emb = state["emb.weight"]
        last = max(int(k.split(".")[1]) for k in state if k.startswith("net.") and k.endswith(".weight"))
        head = state[f"net.{last}.weight"]
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return {"embed": emb[ids].float().cpu(), "unembed": head[ids].float().cpu()}


def analyze_run(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    cfg: RunConfig = load_config(run_dir / "config.yaml")
    if cfg.task != "modular":
        raise ValueError(f"{run_dir}: Fourier analysis is for task: modular")
    assert isinstance(cfg.data, ModularData)
    p = cfg.data.p
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    state = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)["model"]
    result: dict[str, Any] = {
        "p": p,
        "arch": cfg.model.arch,
        "val_acc": metrics["final"]["val"]["acc"],
        "generalized": metrics["final"]["val"]["acc"] >= metrics["target_val_acc"],
        "steps": metrics["steps"],
    }
    for name, w in residue_matrices(state, cfg.model.arch, p).items():
        frac = spectrum(w)
        result[name] = sparsity(frac) | {"energy": [round(float(x), 6) for x in frac]}
        result[name]["random"] = random_reference(p, w.shape[1])
    return result


# --- report -----------------------------------------------------------------


def mean_std(xs: list[float]) -> str:
    m, s = statistics.fmean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}"


def group_runs(root: Path) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in sorted(root.rglob("fourier.json")):
        groups[f.parent.parent.name].append(json.loads(f.read_text(encoding="utf-8")))
    return dict(groups)


def cells(rs: list[dict[str, Any]]) -> list[str]:
    out = []
    for m in MATRICES:
        out += [mean_std([100 * r[m]["top5"] for r in rs]), mean_std([r[m]["n90"] for r in rs])]
    return out


def report(root: Path) -> str:
    groups = group_runs(root)
    if not groups:
        return f"no fourier.json under {root}\n"
    first = next(iter(groups.values()))[0]
    n_freq = first["p"] // 2
    cols = "| embed top5 % | embed n90 | unembed top5 % | unembed n90 |"
    sep = "|---|---|---|---|"
    out = [f"# Fourier analysis: {root.name}", "",
           f"Residue rows of the input embedding and the output matrix, energy over the {n_freq} frequencies",
           "of Z_p (mean row removed). top5: % of energy in the 5 largest frequencies; n90: fewest",
           "frequencies holding 90 %. Mean ± std over seeds. 'generalized': final val acc >= target.", "",
           "## By point", "",
           f"| point | seeds | generalized | val acc % {cols} random top5 % | random n90 |",
           f"|---|---|---|---{sep}---|---|"]
    for g, rs in groups.items():
        rnd = rs[0]["embed"]["random"]
        out.append(f"| {g} | {len(rs)} | {sum(r['generalized'] for r in rs)}/{len(rs)} | "
                   f"{mean_std([100 * r['val_acc'] for r in rs])} | " + " | ".join(cells(rs))
                   + f" | {100 * rnd['top5']:.1f} | {rnd['n90']:.1f} |")
    runs = [r for rs in groups.values() for r in rs]
    out += ["", "## Pooled over all runs in this sweep", "",
            f"| runs | n {cols}", f"|---|---{sep}"]
    for label, keep in (("generalized", True), ("not generalized", False)):
        sel = [r for r in runs if r["generalized"] == keep]
        if sel:
            out.append(f"| {label} | {len(sel)} | " + " | ".join(cells(sel)) + " |")
    out += ["", "## Top frequencies of the embedding (largest first, per seed)", "", "| point | seeds |", "|---|---|"]
    for g, rs in groups.items():
        out.append(f"| {g} | " + " ; ".join(",".join(map(str, r["embed"]["top_freqs"])) for r in rs) + " |")
    return "\n".join(out) + "\n"


def find_runs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("metrics.json") if (p.parent / "ckpt.pt").exists())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="sweep directories with modular runs, e.g. runs/exp2_grokking")
    ap.add_argument("--force", action="store_true", help="recompute existing fourier.json")
    args = ap.parse_args(argv)
    for root in map(Path, args.roots):
        for run in find_runs(root):
            out = run / "fourier.json"
            if out.exists() and not args.force:
                continue
            out.write_text(json.dumps(analyze_run(run), indent=1), encoding="utf-8")
        (root / "fourier.md").write_text(report(root), encoding="utf-8")
        print(f"wrote {root / 'fourier.md'}", flush=True)
    return 0
