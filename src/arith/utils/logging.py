"""Scalar logging to TensorBoard and to a metrics.jsonl file.

The JSONL copy lets analysis scripts aggregate seeds with pandas without
parsing TensorBoard event files.
"""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class MetricLogger:
    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(log_dir=str(self.out_dir))
        self._jsonl = open(self.out_dir / "metrics.jsonl", "a", encoding="utf-8")

    def log(self, step: int, scalars: dict[str, float]) -> None:
        for k, v in scalars.items():
            self.tb.add_scalar(k, v, step)
        self._jsonl.write(json.dumps({"step": step, **scalars}) + "\n")
        self._jsonl.flush()

    def close(self) -> None:
        self.tb.close()
        self._jsonl.close()
