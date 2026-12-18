"""Start engine/run.py in a fresh process (used by edra.runner).

Seeds the random number generators first: pyDRTtools' Kramers-Kronig
scores use Monte-Carlo sampling from NumPy's global generator, so without a
seed figure 905 and the KK columns change slightly on every run.
"""
import os
import random
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / "engine"


def main() -> int:
    seed = int(os.environ.get("EDRA_SEED", "0"))
    np.random.seed(seed)
    random.seed(seed)
    sys.path.insert(0, str(ENGINE))
    try:
        import settings  # noqa: F401  (loads and checks EDRA_CONFIG first)
    except Exception as e:
        print(f"[error] {e}")
        return 2
    import diagnostics  # noqa: F401  (prints the degraded-steps summary at exit)
    import run
    return run.main()


if __name__ == "__main__":
    sys.exit(main())
