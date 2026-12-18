"""
diagnostics.py
==============
Makes silent fallbacks visible. Wherever the engine carries on after a
problem -- a file it could not read, a fit that failed, an optional library
that is missing -- it calls

    diagnostics.note("DRT", "inversion failed for a spectrum", detail)

The first occurrence of each (where, what) is printed straight away as a
"[degraded]" log line; at the end of the run a summary with the counts is
printed. The app collects these lines into the run's "degraded steps" list,
so a result that was quietly produced the second-best way is never mistaken
for one produced as intended.
"""
from __future__ import annotations

import atexit

_COUNTS: dict[tuple[str, str], int] = {}
_DETAIL: dict[tuple[str, str], str] = {}


def note(where: str, what: str, detail: object = "") -> None:
    key = (str(where), str(what))
    _COUNTS[key] = _COUNTS.get(key, 0) + 1
    if _COUNTS[key] == 1:
        d = str(detail).strip().replace("\n", " ")[:200]
        _DETAIL[key] = d
        print(f"   [degraded] {where}: {what}" + (f" ({d})" if d else ""), flush=True)


def events() -> list[dict]:
    return [dict(where=w, what=t, count=n, detail=_DETAIL.get((w, t), ""))
            for (w, t), n in _COUNTS.items()]


def summary() -> None:
    if not _COUNTS:
        return
    print("\nDEGRADED STEPS (results produced with a fallback, or missing)", flush=True)
    for (w, t), n in sorted(_COUNTS.items()):
        print(f"   [degraded-summary] {w}: {t}  x{n}", flush=True)


atexit.register(summary)
