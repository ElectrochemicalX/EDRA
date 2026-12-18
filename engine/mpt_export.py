"""
mpt_export.py
=============
EC-Lab text files (.mpt) as plain CSV tables, for plotting in Origin, Excel or
anything else.

An .mpt file is a block of settings followed by a tab-separated table. Here
the table is written as it is, comma-separated with one row of column names;
nothing is recalculated. Optionally:
  * only the main columns are kept (time, potential, current, impedance, ...);
  * a date-and-time column is added in front: the start of the acquisition
    (from the settings block) plus time/s, so that tables of different files
    and the GC injections can be put on one clock.
The settings block is kept next to the CSV as <name>_header.txt.

Decimal commas (EC-Lab on a computer set to a comma as the decimal mark) are
written as points. The CSV is UTF-8 with a byte-order mark, which Excel needs
to show names such as "Cs/µF" correctly; Origin reads it as well.

Use from the app (Data page) or from a command line:  python tools/mpt_to_csv.py
"""
from __future__ import annotations

import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

# kept with columns="main" (when present in the file)
MAIN_COLUMNS = (
    "time/s", "Ewe/V", "<Ewe>/V", "Ece/V", "<Ece>/V", "Ewe-Ece/V", "<Ewe-Ece>/V",
    "I/mA", "<I>/mA", "control/V", "control/mA", "control/V/mA",
    "freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "|Z|/Ohm", "Phase(Z)/deg",
    "cycle number", "Ns", "(Q-Qo)/mA.h", "(Q-Qo)/C", "Q charge/discharge/mA.h", "P/W",
)
DATETIME_COLUMN = "date and time"
_DECIMAL_COMMA = re.compile(r"^-?\d+,\d+(?:[eE][+-]?\d+)?$")
_START = re.compile(r"^Acquisition started on\s*:\s*(.+)$")
_START_FORMATS = ("%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S")


class NotAnMptFile(ValueError):
    """The file has no table EC-Lab would have written."""


def _split(line: str) -> list[str]:
    cells = line.rstrip("\r\n").split("\t")
    while cells and cells[-1] == "":            # EC-Lab ends every line with a tab
        cells.pop()
    return cells


def read_header(path) -> dict:
    """The settings block of an .mpt file: its lines, the column names, the
    technique named in it and the start of the acquisition (None if absent)."""
    path = Path(path)
    lines, nb = [], None
    with open(path, "r", encoding="latin1", newline="") as fh:
        first = fh.readline()
        second = fh.readline()
        m = re.match(r"^Nb header lines\s*:\s*(\d+)", second)
        if first.strip() != "EC-Lab ASCII FILE" or not m:
            # a bare table (exported without its settings): the first line names the columns
            cols = _split(first)
            if len(cols) < 2:
                raise NotAnMptFile(f"{path.name} does not look like an EC-Lab text file "
                                   "(no 'EC-Lab ASCII FILE' heading and no tab-separated table).")
            return dict(lines=[], columns=cols, technique="", start=None, n_header=1)
        nb = int(m.group(1))
        lines = [first, second] + [fh.readline() for _ in range(nb - 2)]
    if len(lines) < nb or not lines[-1].strip():
        raise NotAnMptFile(f"{path.name} ends inside its settings block ({nb} lines announced).")
    technique = next((ln.strip() for ln in lines[2:8] if ln.strip()), "")
    start = None
    for ln in lines:
        m = _START.match(ln.strip())
        if m:
            text = m.group(1).strip()
            for fmt in _START_FORMATS:
                try:
                    start = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            break
    return dict(lines=lines[:-1], columns=_split(lines[-1]), technique=technique, start=start, n_header=nb)


def convert(path, out_dir, columns: str = "all", add_datetime: bool = True,
            keep_header: bool = True) -> dict:
    """Write the table of one .mpt file as <out_dir>/<name>.csv.

    columns       "all", or "main" for MAIN_COLUMNS only (all of them if the
                  file has none of those)
    add_datetime  put DATETIME_COLUMN first (needs time/s and a start time in
                  the settings block; left out otherwise, see "datetime" below)
    keep_header   also write the settings block as <name>_header.txt

    Returns what was written: csv, header (or None), rows, columns (names),
    technique, start, datetime (True if the column was added), bytes.
    """
    path, out_dir = Path(path), Path(out_dir)
    head = read_header(path)
    names = head["columns"]
    keep = list(range(len(names)))
    if columns == "main":
        main = [i for i, n in enumerate(names) if n in MAIN_COLUMNS]
        keep = main or keep
    elif columns != "all":
        raise ValueError(f"columns must be 'all' or 'main', not {columns!r}")
    t_col = names.index("time/s") if "time/s" in names else None
    with_time = bool(add_datetime and head["start"] is not None and t_col is not None)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (path.stem + ".csv")
    tmp = out.with_name(out.name + ".part")
    rows, comma = 0, None
    with open(path, "r", encoding="latin1", newline="") as src, \
            open(tmp, "w", encoding="utf-8-sig", newline="") as dst:
        for _ in range(head["n_header"]):
            src.readline()
        w = csv.writer(dst)
        w.writerow(([DATETIME_COLUMN] if with_time else []) + [names[i] for i in keep])
        for line in src:
            cells = _split(line)
            if not cells:
                continue
            if comma is None:                    # decided on the first row of numbers
                comma = any(_DECIMAL_COMMA.match(c) for c in cells)
            if comma:
                cells = [c.replace(",", ".") if _DECIMAL_COMMA.match(c) else c for c in cells]
            if len(cells) < len(names):
                cells += [""] * (len(names) - len(cells))
            row = [cells[i] for i in keep]
            if with_time:
                try:
                    when = head["start"] + timedelta(seconds=float(cells[t_col]))
                    row.insert(0, when.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
                except ValueError:
                    row.insert(0, "")
            w.writerow(row)
            rows += 1
    tmp.replace(out)
    header_file = None
    if keep_header and head["lines"]:
        header_file = out_dir / (path.stem + "_header.txt")
        header_file.write_text("".join(ln.rstrip("\r\n") + "\n" for ln in head["lines"]), encoding="utf-8")
    return dict(source=path, csv=out, header=header_file, rows=rows,
                columns=([DATETIME_COLUMN] if with_time else []) + [names[i] for i in keep],
                technique=head["technique"], start=head["start"], datetime=with_time,
                bytes=out.stat().st_size)


def convert_many(paths, out_dir, columns: str = "all", add_datetime: bool = True,
                 keep_header: bool = True, progress=None) -> list[dict]:
    """convert() for several files. A file that cannot be read does not stop
    the others: its entry has "error" instead of "csv". `progress(i, n, name)`
    is called before each file."""
    paths, out = [Path(p) for p in paths], []
    for i, p in enumerate(paths):
        if progress:
            progress(i, len(paths), p.name)
        try:
            out.append(convert(p, out_dir, columns, add_datetime, keep_header))
        except (OSError, ValueError) as e:
            out.append(dict(source=p, error=str(e)))
    return out
