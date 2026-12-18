"""EC-Lab .mpt files as CSV tables, without starting the app.

    python tools/mpt_to_csv.py  FILE_OR_FOLDER [more ...]  [--out FOLDER] [--main] [--no-datetime] [--no-header]

A folder stands for every .mpt file in it. Without --out the CSV files go into
a folder "EC_csv" next to the first file. --main keeps only the main columns
(time, potential, current, impedance, cycle number, ...); --no-datetime leaves
out the date-and-time column; --no-header does not write the settings block
of each file as <name>_header.txt. The same conversion is on the Data page of
the app ("Potentiostat files as CSV").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import mpt_export  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EC-Lab .mpt files as CSV tables.")
    ap.add_argument("paths", nargs="+", help=".mpt files, or folders holding them")
    ap.add_argument("--out", help="folder for the CSV files (default: EC_csv next to the first file)")
    ap.add_argument("--main", action="store_true", help="keep only the main columns")
    ap.add_argument("--no-datetime", action="store_true", help="no date-and-time column")
    ap.add_argument("--no-header", action="store_true", help="do not write <name>_header.txt")
    a = ap.parse_args(argv)
    files: list[Path] = []
    for p in map(Path, a.paths):
        files += sorted(p.glob("*.mpt")) if p.is_dir() else [p]
    if not files:
        print("No .mpt files found.")
        return 1
    out = Path(a.out) if a.out else files[0].parent / "EC_csv"
    res = mpt_export.convert_many(files, out, "main" if a.main else "all", not a.no_datetime, not a.no_header,
                                  progress=lambda i, n, name: print(f"[{i + 1}/{n}] {name}"))
    bad = [r for r in res if "error" in r]
    for r in bad:
        print(f"   not converted: {r['source'].name}: {r['error']}")
    print(f"{len(res) - len(bad)} file(s) written to {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
