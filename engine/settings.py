"""
settings.py
===========
Supplies the analysis options to every engine module (`import settings as S`).

The options are not written here. They come from a YAML file:
  • the file named by the EDRA_CONFIG environment variable (the app and
    run_analysis.py set this for each run), or
  • config/default.yaml in the project folder when nothing is set
    (e.g. when you press Run on engine/run.py in Spyder).

Edit config/default.yaml (or use the app) instead of this file.
"""
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from edra.config import load_for_engine  # noqa: E402

CONFIG_FILE = os.environ.get("EDRA_CONFIG") or os.environ.get("CO2_CONFIG") or None   # the earlier name still works
globals().update(load_for_engine(CONFIG_FILE))
