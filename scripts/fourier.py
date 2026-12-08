"""Fourier analysis of finished modular runs. See src/arith/fourier.py.

    python scripts/fourier.py runs/exp2_grokking
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arith.fourier import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
