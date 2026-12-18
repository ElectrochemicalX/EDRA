"""The numbers behind one saved figure as an Excel workbook.

Every figure of a run keeps what was plotted in figures/figure_data/<name>.csv:
one long table with a row per plotted point (panel, curve, x, y). That is easy
for a program and awkward for a person. Here the same numbers are laid out for
plotting elsewhere (Origin, Excel):

  * one sheet per panel of the figure;
  * each curve side by side in its own pair of columns, x then y;
  * row 1 says what the column holds (the axis label with its unit), row 2
    which curve it is (the legend entry), and the numbers start in row 3. In
    Origin: import with "Long Names" = row 1 and "Comments" = row 2, and the
    legend and axis titles come out right;
  * a colour map (for example the DRT map) is one table: x across, y down;
  * a first sheet "About" lists the panels and anything that was shortened.

Lines of one or two points without a legend entry (error bars, reference lines)
would each take a pair of columns of their own; they are listed together at
the right of the sheet instead, one per row with their two ends. Single points
drawn one at a time (a dot for every GC injection, say) are put together as
one curve per colour and marker. Shaded areas
with a legend entry are kept; shading without one (the grey bands that mark a
transition, say), annotations and colour bars are decoration and are left
out. A figure that is only text (a table drawn as a figure) gets its text as
one sheet.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from .plotting import _clean

MAX_ROWS = 1_048_000          # Excel holds 1,048,576 rows
MAX_COLS = 16_000             # and 16,384 columns
CURVES = ("line", "segments", "markers", "scatter", "bar")


def _sheet_name(text: str, taken: set[str]) -> str:
    name = re.sub(r"\s+", " ", re.sub(r"[\[\]:*?/\\]", " ", text)).strip()[:31].strip() or "Panel"
    base, n = name, 2
    while name.lower() in taken:
        tail = f" ({n})"
        name, n = base[:31 - len(tail)] + tail, n + 1
    taken.add(name.lower())
    return name


def _index(csv_path: Path, figure: str) -> dict[int, dict]:
    """What the figure's index knows about each panel (title, axis labels)."""
    p = csv_path.parent / "00_figure_index.csv"
    if not p.is_file():
        return {}
    try:
        idx = pd.read_csv(p, low_memory=False)
    except Exception:
        return {}
    idx = idx[idx["figure"].astype(str) == figure]
    return {int(r["axes"]): r.to_dict() for _, r in idx.iterrows()}


def _thin(values: list, limit: int) -> tuple[list, int]:
    """At most `limit` values, evenly taken; the step used (1 = all kept)."""
    step = -(-len(values) // limit) if len(values) > limit else 1
    return values[::step], step


def workbook(csv_path) -> bytes:
    """The Excel workbook for the figure whose plotted data are in `csv_path`."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    csv_path = Path(csv_path)
    figure = csv_path.stem
    df = pd.read_csv(csv_path, low_memory=False)
    meta = _index(csv_path, figure)
    wb = Workbook(write_only=True)
    about = wb.create_sheet("About")
    bold = Font(bold=True)
    taken, notes, listed = {"about"}, [], []

    def cell(ws, value, strong=False):
        from openpyxl.cell import WriteOnlyCell
        c = WriteOnlyCell(ws, value=value)
        if strong:
            c.font = bold
        return c

    panels = sorted(df["axes"].dropna().unique()) if "axes" in df.columns else []
    text_rows = []
    # stacked panels share their x axis and only the lowest one carries its label
    shared_x = next((_clean(meta[a].get("xlabel")) for a in sorted(meta, reverse=True)
                     if _clean(meta[a].get("xlabel"))), "")
    for k, ax in enumerate(panels, start=1):
        m = meta.get(int(ax), {})
        if str(m.get("is_colorbar")).lower() == "true":
            continue
        d = df[df["axes"] == ax]
        one_line = lambda t: " ".join(str(t).split())
        xlab = one_line(_clean(m.get("xlabel")) or shared_x or "x")
        ylab = one_line(_clean(m.get("ylabel")) or "y")
        title = one_line(_clean(m.get("title")) or ylab)
        for _, r in d[d["kind"] == "text"].iterrows():
            lab = _clean(r.get("label"))
            if lab:
                text_rows.append((k, r.get("x"), r.get("y"), lab))
        # ---- curves and labelled areas: x and y of each side by side
        blocks, short, dots = [], [], {}
        for (series, kind), g in d.groupby(["series", "kind"], sort=False):
            kind = str(kind)
            label = _clean(g["label"].iloc[0])
            label = "" if label.startswith("_") else label
            if kind not in CURVES and not (kind == "polygon" and label):
                continue
            x, sx = _thin(pd.to_numeric(g["x"], errors="coerce").tolist(), MAX_ROWS)
            y, _ = _thin(pd.to_numeric(g["y"], errors="coerce").tolist(), MAX_ROWS)
            if not label and kind in ("line", "segments") and len(x) <= 2:
                short.append([x[0], y[0]] + ([x[1], y[1]] if len(x) == 2 else [None, None]))
                continue
            if not label and kind in ("scatter", "markers") and len(x) == 1:
                # a dot drawn on its own: all dots of one look are one curve
                look = (str(g["color"].iloc[0]), str(g["marker"].iloc[0])) if "color" in g and "marker" in g else ()
                if look not in dots:
                    dots[look] = (f"points without a legend entry{'' if not dots else f' ({len(dots) + 1})'}", [], [])
                    blocks.append(dots[look])
                dots[look][1].append(x[0])
                dots[look][2].append(y[0])
                continue
            if sx > 1:
                notes.append(f"Panel {k}, {label or series}: every {sx}th point is given (Excel holds about a million rows).")
            what = {"polygon": "outline of the area: ", "bar": "bars: "}.get(kind, "")
            blocks.append((what + (label or f"curve {len(blocks) + 1}"), x, y))
        if len(blocks) * 2 > MAX_COLS:
            notes.append(f"Panel {k}: the first {MAX_COLS // 2} of {len(blocks)} curves are given (Excel holds 16,384 columns).")
            blocks = blocks[:MAX_COLS // 2]
        short = short[:MAX_ROWS]
        if blocks:                                   # short lines alone do not make a sheet
            name = _sheet_name(f"{k} {title}", taken)
            ws = wb.create_sheet(name)
            ends = ["short lines without a legend entry (error bars, reference lines): one end"] * 2 \
                + ["the other end"] * 2 if short else []
            ws.append([cell(ws, lab, True) for _ in blocks for lab in (xlab, ylab)]
                      + ([None] + [cell(ws, lab, True) for lab in (xlab, ylab, xlab, ylab)] if short else []))
            ws.append([cell(ws, lab) for lab, _, _ in blocks for _ in (0, 1)]
                      + ([None] + [cell(ws, e) for e in ends] if short else []))
            num = lambda v: v if v is not None and v == v else None
            for i in range(max([len(x) for _, x, _ in blocks] + [len(short)])):
                row = []
                for _, x, y in blocks:
                    row += [num(x[i]) if i < len(x) else None, num(y[i]) if i < len(y) else None]
                if i < len(short):
                    row += [None] + [num(v) for v in short[i]]
                ws.append(row)
            listed.append((name, title, xlab, ylab, f"{len(blocks)} curve(s)"
                           + (f", {len(short)} short line(s)" if short else "")))
        # ---- colour maps: x across, y down
        for n_map, (series, g) in enumerate(d[d["kind"] == "mesh"].groupby("series", sort=False), start=1):
            g = g.assign(x=pd.to_numeric(g["x"], errors="coerce"), y=pd.to_numeric(g["y"], errors="coerce"),
                         value=pd.to_numeric(g["value"], errors="coerce")).dropna(subset=["x", "y"])
            table = g.pivot_table(index="y", columns="x", values="value", aggfunc="first")
            if table.shape[1] > MAX_COLS - 1 and table.shape[0] <= MAX_COLS - 1:
                table, across, down = table.T, ylab, xlab
            else:
                across, down = xlab, ylab
            if table.shape[1] > MAX_COLS - 1 or table.shape[0] > MAX_ROWS:
                notes.append(f"Panel {k}: the colour map is too large for a sheet ({table.shape[0]} × {table.shape[1]}); "
                             "use the CSV for it.")
                continue
            name = _sheet_name(f"{k} map{'' if n_map == 1 else ' ' + str(n_map)} {title}", taken)
            ws = wb.create_sheet(name)
            ws.append([cell(ws, f"{down} ↓   {across} →", True)] + [cell(ws, float(c), True) for c in table.columns])
            for yv, row in zip(table.index, table.to_numpy()):
                ws.append([cell(ws, float(yv), True)] + [None if v != v else float(v) for v in row])
            listed.append((name, title, across, down, f"colour map, {table.shape[0]} × {table.shape[1]}"))
    if not listed and text_rows:                    # a table drawn as a figure
        ws = wb.create_sheet(_sheet_name("Text", taken))
        ws.append([cell(ws, h, True) for h in ("panel", "x", "y", "text")])
        for r in text_rows:
            ws.append(list(r))
        listed.append(("Text", "the text of the figure", "", "", f"{len(text_rows)} piece(s)"))

    about.append([cell(about, f"The numbers plotted in the figure {figure}", True)])
    about.append([f"Read from {csv_path.name} (the same numbers as one long table)."])
    about.append([])
    about.append(["Each sheet is one panel. Row 1: what the column holds (axis label). Row 2: which curve (legend entry). "
                  "Numbers from row 3. The x and the y of a curve are side by side."])
    about.append(["Origin: File > Import > Excel, with Long Names = row 1 and Comments = row 2."])
    about.append([])
    about.append([cell(about, h, True) for h in ("Sheet", "Panel", "x", "y", "Holds")])
    for row in listed:
        about.append(list(row))
    if not listed:
        about.append(["This figure has no curves, maps or text that could be listed."])
    if notes:
        about.append([])
        about.append([cell(about, "Shortened", True)])
        for n in notes:
            about.append([n])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
