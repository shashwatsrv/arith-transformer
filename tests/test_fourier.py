"""Fourier analysis of residue embeddings (Experiment 6)."""

import math

import pytest
import torch

from arith.config import config_from_dict
from arith.data.tokenizer import modular_tokenizer
from arith.fourier import analyze_run, main, random_reference, residue_matrices, sparsity, spectrum
from arith.train import build_model, train

P = 13


def clock(p: int, freqs: list[int], d: int = 8) -> torch.Tensor:
    """Rows r = cos/sin(2 pi k r / p) for each k in freqs, padded with zero columns."""
    r = torch.arange(p, dtype=torch.float64)[:, None]
    cols = [f(2 * math.pi * k * r / p) for k in freqs for f in (torch.cos, torch.sin)]
    w = torch.cat(cols, 1)
    return torch.nn.functional.pad(w, (0, d - w.shape[1]))


def test_spectrum_of_a_single_frequency():
    for k in (1, 4, 6):
        frac = spectrum(clock(P, [k]))
        assert len(frac) == P // 2 and frac.sum() == pytest.approx(1.0)
        s = sparsity(frac)
        assert s["top1"] == pytest.approx(1.0) and s["n90"] == 1 and s["top_freqs"][0] == k


def test_spectrum_ignores_the_mean_row_and_scale():
    w = clock(P, [2, 5])
    a, b = spectrum(w), spectrum(3.0 * w + torch.randn(1, w.shape[1], dtype=w.dtype))
    assert torch.allclose(a, b)
    s = sparsity(a)
    assert s["top5"] == pytest.approx(1.0) and s["n90"] == 2 and sorted(s["top_freqs"][:2]) == [2, 5]


def test_random_matrices_are_dense():
    ref = random_reference(97, 128, draws=5)
    assert ref["n90"] > 30 and ref["top5"] < 0.2


def small_cfg(arch: str, steps: int = 30):
    return config_from_dict(
        {
            "task": "modular",
            "data": {"p": P, "train_frac": 0.5, "data_seed": 0},
            "model": {"arch": arch, "d_model": 16, "n_layers": 1, "n_heads": 2, "pos_encoding": "learned"},
            "optim": {"lr": 3e-3, "weight_decay": 0.1, "warmup_steps": 5},
            "train": {"steps": steps, "batch_size": 32, "amp": "none", "device": "cpu", "log_every": 10, "eval_every": 10, "ckpt_every": 100},
        }
    )


@pytest.mark.parametrize("arch", ["transformer", "mlp", "lstm"])
def test_residue_matrices_pick_the_residue_rows(arch):
    tok = modular_tokenizer(P)
    model = build_model(small_cfg(arch).model, tok.vocab_size, 6)
    m = residue_matrices(model.state_dict(), arch, P)
    assert m["embed"].shape[0] == m["unembed"].shape[0] == P
    emb = model.tok_emb if arch == "transformer" else model.emb
    assert torch.equal(m["embed"][3], emb.weight[tok.token_to_id("3")].detach())
    head = model.net[-1] if arch == "mlp" else model.head
    assert torch.equal(m["unembed"][3], head.weight[tok.token_to_id("3")].detach())


def test_analyze_run_and_report(tmp_path):
    for seed in (0, 1):
        train(small_cfg("transformer"), seed=seed, out_dir=tmp_path / "sweep" / "pt" / f"seed{seed}", verbose=False)
    r = analyze_run(tmp_path / "sweep" / "pt" / "seed0")
    assert r["p"] == P and r["arch"] == "transformer" and isinstance(r["generalized"], bool)
    for m in ("embed", "unembed"):
        assert len(r[m]["energy"]) == P // 2 and 1 <= r[m]["n90"] <= P // 2 and set(r[m]["random"]) == {"top1", "top5", "n90"}

    assert main([str(tmp_path / "sweep")]) == 0
    assert (tmp_path / "sweep" / "pt" / "seed1" / "fourier.json").exists()
    md = (tmp_path / "sweep" / "fourier.md").read_text(encoding="utf-8")
    assert "| pt | 2 |" in md and "Pooled over all runs" in md


def test_rejects_addition_runs(tmp_path):
    cfg = config_from_dict(
        {
            "task": "addition",
            "data": {"max_digits": 2, "n_train": 200, "n_val": 50, "n_test": 50, "eval_lengths": [3], "n_length_eval": 20},
            "model": {"d_model": 16, "n_layers": 1, "n_heads": 2},
            "train": {"steps": 5, "batch_size": 16, "amp": "none", "device": "cpu", "log_every": 5, "eval_every": 5, "ckpt_every": 100},
        }
    )
    train(cfg, seed=0, out_dir=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="task: modular"):
        analyze_run(tmp_path)
