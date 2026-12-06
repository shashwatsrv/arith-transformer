"""Error analysis of finished addition runs. See src/arith/analysis.py.

    python scripts/analyze.py runs/exp3b_abacus
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arith.analysis import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
