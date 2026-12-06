"""Mean +/- std over seeds for every run group under a directory. See src/arith/aggregate.py.

    python scripts/aggregate.py runs/exp3_length_gen
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arith.aggregate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
