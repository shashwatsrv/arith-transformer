"""Run configuration: one YAML file per experiment, loaded into typed dataclasses.

A run is one config plus one seed (given on the command line). The data seed
lives in the config, so every model seed of an experiment sees the same
train/val/test/length-eval sets.

Unknown keys raise, so a typo cannot silently fall back to a default. Values
are coerced to the annotated type (PyYAML reads `1e-3` as a string).
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class ModularData:
    p: int = 97
    train_frac: float = 0.3
    data_seed: int = 0
    # ordered: split the p*p ordered pairs (a, b) and (b, a) independently.
    # unordered: split the {a, b} pairs, so both orders share a split; train_frac counts {a, b}.
    pairs: Literal["ordered", "unordered"] = "ordered"
    # unordered only: train on both orders of every train pair (commutativity augmentation)
    swap_train: bool = False

    def __post_init__(self):
        if self.swap_train and self.pairs != "unordered":
            raise ValueError("data.swap_train needs data.pairs: unordered (swapped pairs could be in val/test)")


@dataclass
class AdditionData:
    order: Literal["normal", "reversed"] = "reversed"
    min_digits: int = 1
    max_digits: int = 4
    n_train: int = 100_000
    n_val: int = 2_000
    n_test: int = 2_000
    eval_lengths: list[int] = field(default_factory=lambda: [6, 8])
    n_length_eval: int = 2_000
    data_seed: int = 0


@dataclass
class ModelConfig:
    arch: Literal["transformer", "mlp", "lstm"] = "transformer"
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_mlp: int | None = None
    pos_encoding: Literal["learned", "sinusoidal", "rope", "none"] = "learned"
    max_len: int | None = None  # None: longest input across all train and eval sets
    dropout: float = 0.0
    tie_embeddings: bool = False
    # Randomized position ids (Ruoss et al., 2023): each sequence gets a sorted random subset of
    # [0, max_position) instead of 0..T-1, in training (fresh every step) and in eval (fixed seed).
    position_ids: Literal["contiguous", "random"] = "contiguous"
    max_position: int = 64
    # Abacus embeddings (McLeish et al., 2024): digit-index-within-number embedding, addition only.
    abacus: bool = False
    abacus_max_offset: int = 16


@dataclass
class OptimConfig:
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: list[float] = field(default_factory=lambda: [0.9, 0.98])
    warmup_steps: int = 10
    min_lr_ratio: float = 0.1  # cosine floor as a fraction of lr; 1.0 gives a constant schedule
    grad_clip: float = 1.0


@dataclass
class TrainConfig:
    steps: int = 20_000
    batch_size: int = 512
    amp: Literal["bf16", "fp16", "none"] = "bf16"
    device: str = "auto"
    log_every: int = 50
    eval_every: int = 100
    ckpt_every: int = 5_000
    eval_batch_size: int = 2_048
    max_train_eval: int = 5_000  # train accuracy is measured on at most this many examples
    target_val_acc: float = 0.95
    # stop this many steps after val accuracy first reaches target_val_acc (None: run all steps).
    # Decided on val only, so test and length sets still cannot steer training.
    stop_after_target: int | None = None


@dataclass
class RunConfig:
    task: Literal["modular", "addition"]
    data: ModularData | AdditionData
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(value: Any, tp: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Union or origin is types.UnionType:
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        return _coerce(value, non_none[0], where)
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{where}: {value!r} is not one of {args}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise ValueError(f"{where}: expected a list, got {value!r}")
        return [_coerce(v, args[0], f"{where}[{i}]") for i, v in enumerate(value)]
    if tp is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"{where}: expected an integer, got {value!r}")
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return str(value)
    raise TypeError(f"{where}: unsupported type {tp}")


def _build(cls: type, raw: dict[str, Any] | None, where: str):
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a mapping, got {raw!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    return cls(**{k: _coerce(v, hints[k], f"{where}.{k}") for k, v in raw.items()})


def config_from_dict(raw: dict[str, Any]) -> RunConfig:
    unknown = set(raw) - {"task", "data", "model", "optim", "train"}
    if unknown:
        raise ValueError(f"unknown top-level keys {sorted(unknown)}")
    task = raw.get("task")
    if task not in ("modular", "addition"):
        raise ValueError(f"task must be 'modular' or 'addition', got {task!r}")
    data_cls = ModularData if task == "modular" else AdditionData
    return RunConfig(
        task=task,
        data=_build(data_cls, raw.get("data"), "data"),
        model=_build(ModelConfig, raw.get("model"), "model"),
        optim=_build(OptimConfig, raw.get("optim"), "optim"),
        train=_build(TrainConfig, raw.get("train"), "train"),
    )


def load_config(path: str | Path) -> RunConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))


def save_config(cfg: RunConfig, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
