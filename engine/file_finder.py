"""
file_finder.py
==============
Which file in an experiment folder belongs to which instrument. One
definition, used by the app's data check and by the engine, so both always
pick the same file.

A file is recognised by its name:
  1. the usual names, in order of preference (PATTERNS), e.g. "ADM Flow.xlsx",
     "ADM.xlsx", "ADM 2.xlsx", "ADM.csv";
  2. for the flow instruments, the short name as a word of its own anywhere in
     the name (WORDS), e.g. "2 ADM.xlsx", "flow_ADM_run2.csv", "outlet MFC.csv".
     "admin.xlsx" or "roadmap.xlsx" are not taken: the letters must stand alone.
Files that programs leave behind while a workbook is open ("~$ADM.xlsx") and
hidden files are never taken.
"""
from __future__ import annotations

import fnmatch
import os
import re

PATTERNS = {
    "adm": ["ADM*Flow*.xls*", "ADM*.xls*", "ADM*.csv"],
    "mfc": ["MFC*.csv"],
    "cond": ["Cond*.csv", "Conductivity*.csv"],
    "ph": ["pH*.csv", "PH*.csv"],
    "gc": ["GC*parsed*.csv", "GC*.csv"],
}
WORDS = {"adm": "adm", "mfc": "mfc"}
EXCEL = (".xlsx", ".xlsm", ".xls")
EXTENSIONS = {"adm": EXCEL + (".csv",), "mfc": (".csv",) + EXCEL,
              "cond": (".csv",), "ph": (".csv",), "gc": (".csv",)}


def is_data_file(name: str) -> bool:
    """Not a lock file of an open workbook, a hidden file or a half-written one."""
    low = name.lower()
    return not (name.startswith(("~$", ".")) or low.endswith((".tmp", ".part")))


def files_in(folder) -> list[str]:
    """Names of the data files directly in `folder`, sorted."""
    try:
        return sorted(n for n in os.listdir(folder)
                      if is_data_file(n) and os.path.isfile(os.path.join(folder, n)))
    except OSError:
        return []


def candidates(folder, key: str) -> list[str]:
    """Full paths of the files that look like instrument `key`, best first."""
    names, out = files_in(folder), []
    for pat in PATTERNS[key]:
        for n in names:
            if n not in out and fnmatch.fnmatch(n.lower(), pat.lower()):
                out.append(n)
    word = WORDS.get(key)
    if word:
        alone = re.compile(rf"(?<![a-z]){word}(?![a-z])")
        for n in names:
            if n not in out and n.lower().endswith(EXTENSIONS[key]) and alone.search(n.lower()):
                out.append(n)
    return [os.path.join(str(folder), n) for n in out]


def find(folder, key: str) -> str | None:
    """The file used for instrument `key` when none is chosen: the best match."""
    got = candidates(folder, key)
    return got[0] if got else None


def choosable(folder, key: str) -> list[str]:
    """Names of the files in `folder` that could be chosen by hand for
    instrument `key`: the ones whose name fits it first, then every other file
    of the right kind that is not recognised as another instrument's."""
    likely = [os.path.basename(p) for p in candidates(folder, key)]
    others = {os.path.basename(p) for k in PATTERNS if k != key for p in candidates(folder, k)}
    rest = [n for n in files_in(folder)
            if n not in likely and n not in others and n.lower().endswith(EXTENSIONS[key])]
    return likely + rest
