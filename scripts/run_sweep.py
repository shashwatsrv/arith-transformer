"""Run a grid sweep. See src/arith/sweep.py for the spec format.

    python scripts/run_sweep.py configs/sweeps/exp3_length_gen.yaml --dry-run
    python scripts/run_sweep.py configs/sweeps/exp3_length_gen.yaml --jobs 2
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arith.sweep import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
