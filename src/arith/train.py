"""Training entry point: one YAML config + one seed = one run.

    python -m arith.train --config configs/modular_add.yaml --seed 0
    python -m arith.train --config configs/modular_add.yaml --seed 0 --resume

Writes to runs/<config name>/seed<seed>/ (or --out):
    config.yaml     the resolved config, frozen with the run
    ckpt.pt         latest checkpoint (model, optimizer, schedule, sampler and RNG state)
    events.*        TensorBoard scalars
    metrics.jsonl   the same scalars, one JSON object per log call
    metrics.json    final summary: steps to target val accuracy, final accuracies, params, time

During training only the train and val sets are evaluated. Test and the
longer-length sets are scored once, at the end, so they cannot steer tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import AdditionData, ModelConfig, ModularData, OptimConfig, RunConfig, load_config, save_config
from .data.modular import format_modular, split_modular, split_modular_unordered
from .data.multidigit import format_addition, make_length_eval, make_splits
from .data.tokenizer import DIGITS, Tokenizer, digit_tokenizer, modular_tokenizer
from .data.torch_data import IGNORE_INDEX, ArithDataset, Collator
from .evaluate import answer_diagnostics, autocast, evaluate, run_model, take
from .models.baselines import CausalMLP, LSTMBaseline
from .models.positional import random_position_ids
from .models.transformer import Transformer, TransformerConfig
from .utils.logging import MetricLogger
from .utils.seed import get_rng_state, set_rng_state, set_seed

# --- data -------------------------------------------------------------------


def build_datasets(cfg: RunConfig) -> tuple[Tokenizer, dict[str, ArithDataset], list[str]]:
    """Return the tokenizer, every named set, and the names scored only at the end."""
    d = cfg.data
    if cfg.task == "modular":
        assert isinstance(d, ModularData)
        tok = modular_tokenizer(d.p)
        if d.pairs == "unordered":
            s = split_modular_unordered(d.p, d.train_frac, d.data_seed, d.swap_train)
        else:
            s = split_modular(d.p, d.train_frac, d.data_seed)
        sets = {name: ArithDataset.from_examples(tok, exs, format_modular) for name, exs in (("train", s.train), ("val", s.val), ("test", s.test))}
        return tok, sets, ["test"]

    assert isinstance(d, AdditionData)
    tok = digit_tokenizer()
    fmt = partial(format_addition, order=d.order)
    s = make_splits(d.n_train, d.n_val, d.n_test, d.max_digits, d.data_seed, d.min_digits)
    sets = {name: ArithDataset.from_examples(tok, exs, fmt) for name, exs in (("train", s.train), ("val", s.val), ("test", s.test))}
    train_pairs = {(e.a, e.b) for e in s.train}
    final = ["test"]
    for n in d.eval_lengths:
        exs = make_length_eval(d.n_length_eval, n, seed=d.data_seed * 100 + n, exclude=train_pairs)
        sets[f"len{n}"] = ArithDataset.from_examples(tok, exs, fmt)
        final.append(f"len{n}")
    return tok, sets, final


def to_tensors(
    ds: ArithDataset,
    pad_id: int,
    device: torch.device,
    position_seed: int | None = None,
    max_position: int = 64,
) -> dict[str, torch.Tensor]:
    """Collate a whole (small) dataset once and keep it on the device.

    With position_seed, also store fixed randomized position ids (one sample per example),
    so every evaluation of this set, for every model seed, sees the same positions.
    """
    batch = Collator(pad_id)([ds[i] for i in range(len(ds))])
    if position_seed is not None:
        gen = torch.Generator().manual_seed(position_seed)
        batch["position_ids"] = random_position_ids(batch["lengths"], batch["input_ids"].shape[1], max_position, gen)
    return {k: v.to(device) for k, v in batch.items()}


def eval_position_seed(set_name: str, data_seed: int) -> int:
    """Fixed per-set seed for randomized eval positions; independent of the model seed."""
    return zlib.crc32(f"{set_name}/{data_seed}".encode())


class EpochSampler:
    """Shuffled minibatches without replacement; a new permutation each epoch. Resumable."""

    def __init__(self, n: int, batch_size: int, seed: int):
        self.n = n
        self.batch_size = min(batch_size, n)
        self.gen = torch.Generator().manual_seed(seed)
        self.perm = torch.arange(n)
        self.pos = n  # forces a fresh permutation on the first call

    def next(self) -> torch.Tensor:
        if self.pos + self.batch_size > self.n:
            self.perm = torch.randperm(self.n, generator=self.gen)
            self.pos = 0
        idx = self.perm[self.pos : self.pos + self.batch_size]
        self.pos += self.batch_size
        return idx

    def state_dict(self) -> dict[str, Any]:
        return {"gen": self.gen.get_state(), "perm": self.perm, "pos": self.pos}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.gen.set_state(state["gen"])
        self.perm = state["perm"]
        self.pos = state["pos"]


# --- model and optimizer ----------------------------------------------------


def build_model(m: ModelConfig, vocab_size: int, max_len: int, digit_ids: tuple[int, ...] | None = None) -> nn.Module:
    """max_len: longest input sequence in any train or eval set. digit_ids: needed for Abacus."""
    if m.max_len is not None and m.max_len < max_len:
        raise ValueError(f"model.max_len={m.max_len} is shorter than the longest input ({max_len})")
    max_len = m.max_len or max_len
    random_pos = m.position_ids == "random"
    if (random_pos or m.abacus) and m.arch != "transformer":
        raise ValueError("position_ids: random and abacus are only supported for arch: transformer")
    if random_pos and m.pos_encoding == "none":
        raise ValueError("position_ids: random has no effect with pos_encoding: none")
    if random_pos and m.max_position < max_len:
        raise ValueError(f"max_position={m.max_position} is shorter than the longest input ({max_len})")
    if m.abacus and digit_ids is None:
        raise ValueError("abacus embeddings need a digit vocabulary (task: addition)")
    if m.arch == "transformer":
        return Transformer(
            TransformerConfig(
                vocab_size=vocab_size,
                d_model=m.d_model,
                n_layers=m.n_layers,
                n_heads=m.n_heads,
                d_mlp=m.d_mlp,
                pos_encoding=m.pos_encoding,
                max_len=m.max_position if random_pos else max_len,
                dropout=m.dropout,
                tie_embeddings=m.tie_embeddings,
                abacus=m.abacus,
                digit_ids=digit_ids,
                abacus_max_offset=m.abacus_max_offset,
                abacus_size=max_len + m.abacus_max_offset + 1 if m.abacus else None,
            )
        )
    if m.arch == "mlp":
        return CausalMLP(vocab_size, max_len=max_len, d_embed=m.d_model, d_hidden=m.d_mlp or 4 * m.d_model, n_hidden=m.n_layers)
    if m.arch == "lstm":
        return LSTMBaseline(vocab_size, d_model=m.d_model, n_layers=m.n_layers, dropout=m.dropout)
    raise ValueError(f"unknown arch {m.arch!r}")


def make_optimizer(model: nn.Module, o: OptimConfig) -> torch.optim.AdamW:
    """Weight decay on matrices and embeddings (ndim >= 2); none on biases and norm gains."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": o.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=o.lr, betas=tuple(o.betas))


def lr_factor(step: int, warmup: int, total: int, min_ratio: float) -> float:
    """Linear warmup from 1/warmup to 1, then cosine from 1 down to min_ratio at `total`."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_amp(amp: str, device: torch.device) -> torch.dtype | None:
    if amp == "none" or device.type != "cuda":
        return None
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[amp]


# --- training ---------------------------------------------------------------


def train(
    cfg: RunConfig,
    seed: int,
    out_dir: str | Path,
    resume: bool = False,
    stop_at: int | None = None,
    verbose: bool = True,
) -> dict[str, Any] | None:
    """Run one training job. Returns the final summary, or None if halted early by `stop_at`.

    `stop_at` (a step count) checkpoints and returns early, as if interrupted; used by tests.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"
    t, o = cfg.train, cfg.optim

    set_seed(seed)
    device = resolve_device(t.device)
    amp_dtype = resolve_amp(t.amp, device)

    tok, datasets, final_names = build_datasets(cfg)
    random_pos = cfg.model.position_ids == "random"
    data_seed = cfg.data.data_seed
    data = {
        name: to_tensors(
            ds,
            tok.pad_id,
            device,
            position_seed=eval_position_seed(name, data_seed) if random_pos else None,
            max_position=cfg.model.max_position,
        )
        for name, ds in datasets.items()
    }
    max_len = max(int(d["lengths"].max()) for d in data.values())
    train_eval = {k: v[: t.max_train_eval] for k, v in data["train"].items()}
    digit_ids = tuple(tok.token_to_id(d) for d in DIGITS) if cfg.task == "addition" else None

    model = build_model(cfg.model, tok.vocab_size, max_len, digit_ids).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = make_optimizer(model, o)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, partial(lr_factor, warmup=o.warmup_steps, total=t.steps, min_ratio=o.min_lr_ratio))
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    sampler = EpochSampler(len(datasets["train"]), t.batch_size, seed)

    step, steps_to_target, elapsed = 0, None, 0.0
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        sampler.load_state_dict(ck["sampler"])
        set_rng_state(ck["rng"])
        step, steps_to_target, elapsed = ck["step"], ck["steps_to_target"], ck["elapsed"]
    else:
        save_config(cfg, out / "config.yaml")

    def save_checkpoint() -> None:
        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "sampler": sampler.state_dict(),
            "rng": get_rng_state(),
            "step": step,
            "steps_to_target": steps_to_target,
            "elapsed": elapsed,
            "seed": seed,
            "config": cfg.to_dict(),
        }
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, ckpt_path)

    def run_eval() -> None:
        nonlocal steps_to_target
        tr = evaluate(model, train_eval, t.eval_batch_size, amp_dtype)
        va = evaluate(model, data["val"], t.eval_batch_size, amp_dtype)
        if steps_to_target is None and va["acc"] >= t.target_val_acc:
            steps_to_target = step
        logger.log(step, {"eval/train_loss": tr["loss"], "eval/train_acc": tr["acc"], "eval/val_loss": va["loss"], "eval/val_acc": va["acc"]})
        if verbose:
            print(f"step {step:>7}  train loss {tr['loss']:.4f} acc {tr['acc']:.3f}  val loss {va['loss']:.4f} acc {va['acc']:.3f}", flush=True)

    logger = MetricLogger(out)
    if verbose:
        print(f"{cfg.task} | {cfg.model.arch} | {n_params:,} params | device {device} | amp {amp_dtype}", flush=True)
    if step == 0:
        run_eval()

    def target_done() -> bool:
        return t.stop_after_target is not None and steps_to_target is not None and step >= steps_to_target + t.stop_after_target

    model.train()
    t0 = time.perf_counter()
    while step < t.steps and not target_done():
        idx = sampler.next().to(device)
        x, y, pos = take(data["train"], idx)
        if random_pos:  # fresh positions every step (global RNG, saved in checkpoints)
            pos = random_position_ids(data["train"]["lengths"][idx], x.shape[1], cfg.model.max_position)
        with autocast(device, amp_dtype):
            logits = run_model(model, x, pos)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), o.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % t.log_every == 0:
            logger.log(step, {"train/loss": loss.item(), "train/grad_norm": grad_norm.item(), "train/lr": sched.get_last_lr()[0]})
        if step % t.eval_every == 0 or step == t.steps:
            run_eval()
        if step % t.ckpt_every == 0 or step == t.steps or step == stop_at or target_done():
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            t0 = time.perf_counter()
            save_checkpoint()
        if step == stop_at:
            logger.close()
            return None

    final = {name: evaluate(model, data[name], t.eval_batch_size, amp_dtype) for name in ["train", "val", *final_names]}
    logger.log(step, {f"final/{name}_{k}": v for name, m in final.items() for k, v in m.items()})
    logger.close()
    # supporting metrics on the length sets: greedy answers' length and per-position accuracy
    length_sets = [n for n in final_names if n.startswith("len")]
    diagnostics = {
        name: answer_diagnostics(model, data[name], tok.eos_id, tok.pad_id, t.eval_batch_size, amp_dtype)
        for name in length_sets
    }
    summary = {
        "task": cfg.task,
        "arch": cfg.model.arch,
        "seed": seed,
        "steps": step,
        "stopped_early": step < t.steps,
        "target_val_acc": t.target_val_acc,
        "steps_to_target_val_acc": steps_to_target,
        "n_params": n_params,
        "train_time_s": round(elapsed, 2),
        "final": final,
    }
    if diagnostics:
        summary["diagnostics"] = diagnostics
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", help="run directory (default: runs/<config name>/seed<seed>)")
    ap.add_argument("--resume", action="store_true", help="continue from ckpt.pt in the run directory")
    args = ap.parse_args(argv)

    out = Path(args.out) if args.out else Path("runs") / Path(args.config).stem / f"seed{args.seed}"
    if (out / "ckpt.pt").exists() and not args.resume:
        raise SystemExit(f"{out} already has a checkpoint; pass --resume or choose another --out")
    train(load_config(args.config), args.seed, out, resume=args.resume)


if __name__ == "__main__":
    main()
