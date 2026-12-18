"""A file of a run by its name, whichever version of EDRA made the run.

Figures and tables are numbered by topic since version 2.1 (the list is in
engine/figure_guide.py). A run made by an earlier version holds the same
files under their earlier names; `named` finds them, so that such a run still
opens in the app, in a comparison and in a report.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .config import PROJECT_ROOT

ENGINE = PROJECT_ROOT / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import figure_guide  # noqa: E402  (an engine module)


def named(folder, name: str) -> Path:
    """The file `name` in `folder` (the figures folder of a run). When the run
    has it only under the name an earlier version gave it, that file. The path
    under `name` when the run has neither, so `.is_file()` says it is missing."""
    folder = Path(folder)
    return figure_guide.find(folder, name) or folder / name


def current(name: str) -> str:
    """What a figure or table of an earlier version is called now."""
    return figure_guide.current_name(name)
