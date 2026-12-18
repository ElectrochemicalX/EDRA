"""Figures that compare runs (Compare page -> Figures).

Data
    points(run)            the GC points of a run that have an FE, with the time
                           since the start, the nominal current density
                           ("level") and whether the point carries a flag
    stats(runs, cols, ..)  per run and quantity: mean, SD, peak, n of the points
                           chosen (one current density, a time window,
                           unflagged points unless asked otherwise)
    series_table(st, by)   one row per bar: a run, or a group of replicate runs
                           (mean of the run values, SD between the runs)

Figures (matplotlib, for PNG / SVG / PDF)
    product_bars    average and peak of each product, one bar per run or group
    product_split   one bar per run or group, split into the products
    over_time       each product against time, one line per run
    metric_bars     one small panel per number (C2H4/C1, cell voltage, ...)
    vs_current      each product against current density, one line per run

Liquid products (entered per experiment, see engine/liquid_products.py) are
run averages, one number per run: quantities FE_liq_<product> and the sums
FE_liq_C2plus / FE_liq_C1 have a mean but no peak and no time course. FE_C2plus,
FE_total_all and C2plus_C1_ratio add them to the mean gas FE of the points chosen.

Colour: runs take the eight colours of RUN_COLORS in the order chosen, a
palette whose neighbours stay apart with a colour-vision deficiency; products
take their own fixed colours (edra_products). More than eight runs do not get
generated colours: group them or choose fewer.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D, metadata, products as PR
from .run_files import named
from .util import as_text, in_average

RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MAX_SERIES = len(RUN_COLORS)
INK, INK2, MUTED, GRID, REST = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#e9e8e4"
SIZES = {  # width x height in inches, base font size in points
    "Wide, for slides (10 × 4 in)": (10.0, 4.0, 10.0),
    "Double column (7 × 3 in)": (7.0, 3.0, 8.0),
    "1.5 column (5 × 3.4 in)": (5.0, 3.4, 8.0),
    "Single column (3.35 × 3 in)": (3.35, 3.0, 7.0),
}
FONTS = ["Inter", "Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]


# ═════════════════════════════════════════════════════════════════
#  data
# ═════════════════════════════════════════════════════════════════
@dataclass
class Run:
    key: str                 # path of the run folder
    label: str               # name in the figure
    group: str               # replicate group
    df: pd.DataFrame         # points(run)
    color: str = RUN_COLORS[0]
    liquid: dict | None = None   # {key: (FE %, carbon atoms)} of the liquid products, if entered


RUN_LEVEL = ("FE_C2plus", "FE_C1", "FE_liquid_total", "FE_total_all", "C2plus_C1_ratio")


def liquid_of(run: Path) -> dict | None:
    """{product key: (FE %, carbon atoms)} of a run's liquid products, None if none."""
    p = named(Path(run) / "figures", "104_liquid_products.json")
    if not p.is_file():
        return None
    try:
        import json
        items = json.loads(p.read_text(encoding="utf-8")).get("products", [])
    except (OSError, ValueError):
        return None
    out = {it["key"]: (float(it["FE_pct"]), int(it.get("carbons") or 1)) for it in items
           if isinstance(it.get("FE_pct"), (int, float))}
    return out or None


def run_level(r: Run, d: pd.DataFrame) -> dict:
    """Quantities that are one number per run: every liquid product, the two
    liquid sums, and the sums of liquids with the mean gas FE of the points `d`."""
    if not r.liquid or d.empty:
        return {}
    out = {f"FE_liq_{k}": fe for k, (fe, _) in r.liquid.items()}
    c2 = sum(fe for fe, c in r.liquid.values() if c >= 2)
    c1 = sum(fe for fe, c in r.liquid.values() if c == 1)
    out.update(FE_liq_C2plus=c2, FE_liq_C1=c1, FE_liquid_total=c1 + c2)
    m = lambda c: float(pd.to_numeric(d[c], errors="coerce").mean()) if c in d and d[c].notna().any() else 0.0
    if "FE_total" in d and d["FE_total"].notna().any():
        out["FE_total_all"] = m("FE_total") + c1 + c2
        out["FE_C2plus"] = m("FE_C2H4") + c2
        out["FE_C1"] = m("FE_CO") + m("FE_CH4") + c1
        out["C2plus_C1_ratio"] = out["FE_C2plus"] / out["FE_C1"] if out["FE_C1"] > 0 else np.nan
    return out


def available(runs: list[Run]) -> set[str]:
    """Every quantity at least one run can show: its table columns and, with
    liquid products entered, the run-level ones."""
    cols = set().union(*[set(r.df.columns) for r in runs]) if runs else set()
    for r in runs:
        if r.liquid:
            cols |= {f"FE_liq_{k}" for k in r.liquid} | {"FE_liq_C2plus", "FE_liq_C1"} | set(RUN_LEVEL)
    return cols


def nominal(j) -> float:
    """The set-point a measured current density belongs to: 100.4 -> 100,
    152 -> 150, 10.03 -> 10 (nearest 5 from 20 mA cm-2, nearest 1 below)."""
    try:
        j = abs(float(j))
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(j):
        return np.nan
    return float(5 * round(j / 5)) if j >= 20 else float(round(j))


def points(run: Path) -> pd.DataFrame | None:
    """The GC points of a run that have an FE (None if the run has no FE table)."""
    ds = D.load_one(Path(run), "fe")
    if ds is None or "FE_total" not in ds.df:
        return None
    df = ds.df[ds.df["FE_total"].notna()].copy()
    df["flagged"] = ~in_average(df)            # "flagged" here: does not count in the averages
    if D.T_H in df:
        df["t_h"] = pd.to_numeric(df[D.T_H], errors="coerce")
    else:
        t = pd.to_datetime(df["datetime"], errors="coerce")
        df["t_h"] = (t - t.min()).dt.total_seconds() / 3600.0
    df["level"] = (df["j_mA_cm2"].map(nominal) if "j_mA_cm2" in df else np.nan)
    return df.reset_index(drop=True)


def short_label(experiment: str, when=None, operator: str = "") -> str:
    """A name for a legend from the experiment folder name:
    '191126_N1_B1_R1_Dom' measured on 19 Nov -> 'N1 B1 R1 (19/11)'.
    A leading date and a trailing operator name are dropped; the date of the
    measurement (`when`) is added as day/month."""
    parts = [p for p in re.split(r"[_\s]+", str(experiment).strip()) if p]
    if len(parts) > 1 and re.fullmatch(r"\d{6}|\d{8}|\d{4}-\d{2}-\d{2}", parts[0]):
        parts = parts[1:]
    if len(parts) > 1 and operator and parts[-1].lower() == str(operator).strip().lower():
        parts = parts[:-1]
    name = " ".join(parts) or str(experiment)
    try:
        d = pd.Timestamp(when)
        if pd.notna(d):
            name += f" ({d.day:02d}/{d.month:02d})"
    except (TypeError, ValueError):
        pass
    return name


def group_of(label: str) -> str:
    """The replicate group of a label: the label without its repeat number and
    date, 'N1 B1 R1 (19/11)' -> 'N1 B1'."""
    s = re.sub(r"\s*\(\d{1,2}/\d{1,2}\)\s*$", "", str(label))
    s = re.sub(r"(?<![A-Za-z0-9])R\d+(?![A-Za-z0-9])", "", s)
    return re.sub(r"\s{2,}", " ", s).strip(" -_") or str(label)


def default_names(run: Path, df: pd.DataFrame | None) -> tuple[str, str]:
    """(label, group) proposed for a run."""
    meta = metadata.for_run(run)
    when = None
    if df is not None and len(df):
        when = pd.to_datetime(df["datetime"], errors="coerce").min()
    label = short_label(Path(run).parent.name, when, meta.get("operator", ""))
    return label, group_of(label)


def levels(runs: list[Run], include_flagged: bool = False) -> pd.DataFrame:
    """Current densities with FE points: level, number of runs that have it,
    number of points; the most widely shared level first."""
    rows = {}
    for r in runs:
        d = r.df if include_flagged else r.df[~r.df["flagged"]]
        for lv, n in d["level"].dropna().value_counts().items():
            a = rows.setdefault(float(lv), [0, 0])
            a[0] += 1
            a[1] += int(n)
    out = pd.DataFrame([dict(level=k, n_runs=v[0], n_points=v[1]) for k, v in rows.items()],
                       columns=["level", "n_runs", "n_points"])
    return out.sort_values(["n_runs", "n_points", "level"], ascending=[False, False, True]).reset_index(drop=True)


def select(df: pd.DataFrame, level: float | None = None, window: tuple | None = None,
           include_flagged: bool = False) -> pd.DataFrame:
    d = df if include_flagged else df[~df["flagged"]]
    if level is not None:
        d = d[d["level"] == level]
    if window is not None:
        d = d[(d["t_h"] >= window[0] - 1e-9) & (d["t_h"] <= window[1] + 1e-9)]
    return d


def stats(runs: list[Run], cols: list[str], **sel) -> pd.DataFrame:
    """Per run and quantity: n, mean, sd (between the points), max, min. For
    the two ratios (C2_C1_ratio, S_C2H4_pct) the mean is the ratio of the mean
    FE / mean mole fractions of the points, as in the key numbers."""
    rows = []
    for r in runs:
        d = select(r.df, **sel)
        ratios = PR.of_means(d)          # C2H4/C1 and carbon selectivity: ratio of the means
        once = run_level(r, d)           # liquid products: one number per run
        for c in cols:
            if c in once or c.startswith("FE_liq_") or c in RUN_LEVEL:
                v = once.get(c, np.nan)
                rows.append(dict(run=r.key, label=r.label, group=r.group, quantity=c,
                                 n=int(np.isfinite(v)), mean=float(v), sd=np.nan, max=np.nan, min=np.nan))
                continue
            v = pd.to_numeric(d[c], errors="coerce").dropna() if c in d else pd.Series(dtype=float)
            rows.append(dict(run=r.key, label=r.label, group=r.group, quantity=c, n=int(len(v)),
                             mean=(float(ratios[c]) if c in ratios and len(v) else
                                   float(v.mean()) if len(v) else np.nan),
                             sd=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                             max=float(v.max()) if len(v) else np.nan,
                             min=float(v.min()) if len(v) else np.nan))
    return pd.DataFrame(rows, columns=["run", "label", "group", "quantity", "n", "mean", "sd", "max", "min"])


def series_table(st: pd.DataFrame, by: str = "run") -> pd.DataFrame:
    """One row per bar and quantity.

    by="run":   the bar is a run; `err` is the SD of its points.
    by="group": the bar is a group of replicate runs; `mean` is the mean of the
                run means and `err` the SD between the runs, `max` the mean of
                the run peaks and `max_err` their SD; `values` / `max_values`
                keep the single runs for drawing them as dots."""
    if by == "run":
        out = st.rename(columns={"label": "series", "sd": "err"}).copy()
        out["max_err"] = np.nan
        out["n_runs"] = 1
        out["values"] = [[] for _ in range(len(out))]
        out["max_values"] = [[] for _ in range(len(out))]
        return out[["series", "quantity", "n_runs", "n", "mean", "err", "max", "max_err", "values", "max_values"]]
    rows = []
    for (g, q), d in st.groupby(["group", "quantity"], sort=False):
        d = d[d["n"] > 0]
        m, p = d["mean"].dropna(), d["max"].dropna()
        rows.append(dict(series=f"{g} (n = {len(m)})" if len(m) != 1 else str(g), quantity=q,
                         n_runs=int(len(m)), n=int(d["n"].sum()),
                         mean=float(m.mean()) if len(m) else np.nan,
                         err=float(m.std(ddof=1)) if len(m) > 1 else np.nan,
                         max=float(p.mean()) if len(p) else np.nan,
                         max_err=float(p.std(ddof=1)) if len(p) > 1 else np.nan,
                         values=m.tolist(), max_values=p.tolist()))
    return pd.DataFrame(rows, columns=["series", "quantity", "n_runs", "n", "mean", "err", "max",
                                       "max_err", "values", "max_values"])


def quantity_label(col: str, tex: bool = False) -> str:
    """'FE_C2H4' -> 'C₂H₄' (the product) or the name of a derived number."""
    m = re.fullmatch(r"(FE|j)_([A-Z0-9]+?)(_mA_cm2)?", col)
    if m and m.group(2) in PR.PRODUCTS:
        return PR.label(m.group(2), tex)
    if col.startswith("FE_liq_"):
        return PR.liquid_label(col)
    return METRICS.get(col, (col, ""))[0]


# column -> (name, unit) of the numbers metric_bars can show
METRICS: dict[str, tuple[str, str]] = {
    "C2_C1_ratio": ("C₂H₄ / C₁ (ratio of FE)", ""),
    "S_C2H4_pct": ("Carbon selectivity to C₂H₄", "%"),
    "FE_CO2RR": ("FE carbon products", "%"),
    "FE_total": ("FE total, gas products", "%"),
    "FE_C2plus": ("FE C₂₊ (C₂H₄ + liquids)", "%"),
    "C2plus_C1_ratio": ("C₂₊ / C₁ with liquids (ratio of FE)", ""),
    "FE_liquid_total": ("FE liquid products", "%"),
    "FE_total_all": ("FE total, gas + liquid", "%"),
    "E_cell_V": ("Cell voltage", "V"),
    "EE_total_pct": ("Energy efficiency, all products", "%"),
}
for _k, _p in PR.PRODUCTS.items():
    METRICS[f"j_{_k}_mA_cm2"] = (f"j {_p.name}", "mA cm⁻²")
    METRICS[f"EE_{_k}_pct"] = (f"Energy efficiency to {_p.name}", "%")
    METRICS[f"SEC_{_k}_kWh_kg"] = (f"Energy per kg {_p.name}", "kWh kg⁻¹")


def _tex(s: str) -> str:
    """Unicode sub/superscripts -> mathtext, so every font can draw them."""
    sub = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
    s = re.sub(r"[₀-₉₊₋]+", lambda m: "$_{" + m.group(0).translate(sub) + "}$", s)
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
    return re.sub(r"[⁰¹²³⁴-⁹⁺⁻]+", lambda m: "$^{" + m.group(0).translate(sup) + "}$", s)


def level_text(level: float | None) -> str:
    return "all current densities" if level is None else f"{level:g} mA cm⁻²"


# ═════════════════════════════════════════════════════════════════
#  drawing
# ═════════════════════════════════════════════════════════════════
def _style(base: float) -> dict:
    return {
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": base,
        "mathtext.default": "regular", "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "axes.labelsize": base, "axes.titlesize": base * 1.1,
        "axes.titleweight": "regular", "axes.titlelocation": "left", "axes.titlepad": base * 0.9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": base * 0.95,
        "ytick.labelsize": base * 0.95, "xtick.major.size": 0, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
        "legend.fontsize": base * 0.92, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.dpi": 100,
    }


def _ctx(fig_or_base):
    """The style of these figures, starting from matplotlib's defaults: the
    engine sets global rcParams (minor ticks, boxed axes) that must not leak in."""
    import matplotlib
    base = fig_or_base if isinstance(fig_or_base, (int, float)) else getattr(fig_or_base, "_co2_base", 8.0)
    return matplotlib.style.context(["default", _style(float(base))])


def _figure(size, nrows=1, ncols=1, sharey=False, sharex=False, width_ratios=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w, h, base = size
    with _ctx(base):
        fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), sharey=sharey, sharex=sharex,
                                 squeeze=False, layout="constrained", width_ratios=width_ratios)
    fig._co2_base = base
    return fig, axes


def _freeze(fig) -> None:
    """Lay the figure out (breaking panel titles that are too wide, then laying
    out again with them), and fix the layout so that sizes in points can be
    turned into data units."""
    fig.canvas.draw()
    if _fit_titles(fig):
        fig.canvas.draw()
    fig.set_layout_engine("none")


def _per_point(ax) -> tuple[float, float]:
    """Data units per typographic point along x and y."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    px = ax.figure.dpi / 72.0                       # pixels in one point
    return px / abs(x1 - x0), px / abs(y1 - y0)


def _bar(ax, x0: float, w: float, h: float, color: str, r_pt: float = 1.4, horizontal=False,
         base: float = 0.0, round_end: bool = True):
    """A bar with a rounded data-end and a square foot on the baseline."""
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MPath
    ux, uy = _per_point(ax)
    if horizontal:                       # x0 = lower edge in y, w = thickness, h = length along x
        rx, ry = r_pt * ux, r_pt * uy
        if not round_end or h < 2 * rx or w < 2 * ry:
            return ax.add_patch(Rectangle((base, x0), h, w, color=color, lw=0))
        e = base + h
        v = [(base, x0), (e - rx, x0), (e, x0), (e, x0 + ry), (e, x0 + w - ry), (e, x0 + w),
             (e - rx, x0 + w), (base, x0 + w), (base, x0)]
    else:
        rx, ry = r_pt * ux, r_pt * uy
        if not round_end or h < 2 * ry or w < 2 * rx:
            return ax.add_patch(Rectangle((x0, base), w, h, color=color, lw=0))
        t = base + h
        v = [(x0, base), (x0, t - ry), (x0, t), (x0 + rx, t), (x0 + w - rx, t), (x0 + w, t),
             (x0 + w, t - ry), (x0 + w, base), (x0, base)]
    c = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3,
         MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    return ax.add_patch(PathPatch(MPath(v, c), color=color, lw=0))


def _num(v: float) -> str:
    """Bar label: no decimals from 1 up, one below ('23', '0.3')."""
    if not np.isfinite(v):
        return ""
    return f"{v:.0f}" if abs(v) >= 9.95 else (f"{v:.1f}" if abs(v) < 0.995 else f"{v:.0f}")


def _num2(v: float) -> str:
    """Label for numbers on any scale: three significant figures at most."""
    if not np.isfinite(v):
        return ""
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def _nice_top(vmax: float, percent: bool) -> float:
    if not np.isfinite(vmax) or vmax <= 0:
        return 1.0
    if percent and vmax >= 55:
        return max(105.0, vmax * 1.12)
    return vmax * 1.2


def _legend_handles(names: list[str], colors: list[str], kind: str = "bar"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if kind == "line":
        return [Line2D([0], [0], color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=_tex(n))
                for n, c in zip(names, colors)]
    return [Patch(facecolor=c, edgecolor="none", label=_tex(n)) for n, c in zip(names, colors)]


def _plain_len(label: str) -> int:
    return len(re.sub(r"[$_^{}]", "", label))


def _top_legend(fig, handles, base: float, title: str = ""):
    """Legend above the panels: one row when it fits, otherwise rows of equal
    columns that read from left to right. `title` is the figure title, set as
    the first line of this block (a separate suptitle would overlap it)."""
    n = len(handles)
    if n == 0:
        if title:
            fig.suptitle(_tex(title), x=0.01, ha="left", fontsize=base * 1.1, color=INK)
        return None
    w_in = fig.get_size_inches()[0] * 0.97
    width = lambda k: (k * 0.56 + 3.4) * base * 0.92 / 72.0      # one entry, inches
    lens = [_plain_len(h.get_label()) for h in handles]
    if sum(width(k) for k in lens) <= w_in:
        ncol = n
    else:
        ncol = max(1, min(n, int(w_in / width(max(lens)))))
        rows = int(np.ceil(n / ncol))
        ncol = int(np.ceil(n / rows))                  # even rows
        # matplotlib fills column by column: reorder so that it reads row by row
        order = [i for c in range(ncol) for i in range(c, n, ncol)]
        handles = [handles[i] for i in order]
    leg = fig.legend(handles=handles, loc="outside upper left", ncols=ncol, handlelength=1.1,
                     handleheight=0.9, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.2,
                     title=_tex(title) if title else None, alignment="left",
                     title_fontsize=base * 1.1)
    if title:
        leg.get_title().set_color(INK)
        leg._legend_box.sep = base * 0.6            # air between the title and the entries
    return leg


def _fit_titles(fig) -> bool:
    """Break a panel title that is wider than its panel into two lines.
    True if a title was changed."""
    r = fig.canvas.get_renderer()
    changed = False
    for ax in fig.axes:
        t = getattr(ax, "_left_title", ax.title)          # the titles here are left-aligned
        txt = t.get_text()
        if not txt or "\n" in txt or not ax.get_visible():
            continue
        if t.get_window_extent(r).width <= ax.get_window_extent(r).width * 1.02:
            continue
        # break at the space nearest the middle that is not inside mathtext
        cut = [i for i, ch in enumerate(txt) if ch == " " and txt[:i].count("$") % 2 == 0]
        if cut:
            mid = min(cut, key=lambda i: abs(i - len(txt) / 2))
            t.set_text(txt[:mid] + "\n" + txt[mid + 1:])
            changed = True
    return changed


def _slant_crowded_ticks(fig, axes) -> None:
    """Turn the x tick labels of all panels when those of one run into each other
    (many products, long names)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    crowded = False
    for ax in axes:
        boxes = [t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text()]
        if any(a.x1 + 2 > b.x0 for a, b in zip(boxes, boxes[1:])):
            crowded = True
    if crowded:
        for ax in axes:
            for t in ax.get_xticklabels():
                t.set_rotation(32)
                t.set_ha("right")
                t.set_rotation_mode("anchor")


def product_bars(tab: pd.DataFrame, quantities: list[str], panels=("mean", "max"), size=(10.0, 4.0, 10.0),
                 colors: list[str] | None = None, at: str = "", value_labels: bool = True,
                 error_bars: bool = False, ylabel: str = "Faradaic efficiency (%)",
                 what: str = "FE", legend: str = "auto"):
    """Grouped bars: the quantities (products) along x, one bar per series.

    tab: series_table(). panels: "mean" (Average) and/or "max" (Peak)."""
    import matplotlib
    series = list(dict.fromkeys(tab["series"]))
    colors = (colors or RUN_COLORS)[:len(series)]
    # a panel shows the quantities that have a value in it: liquid products are
    # run averages and have no peak, so they are left out of the Peak panel
    shown = {p: [q for q in quantities if np.isfinite(tab.loc[tab["quantity"] == q, p].to_numpy(float)).any()]
             or list(quantities) for p in panels}
    fig, axes = _figure(size, 1, len(panels), sharey=True,
                        width_ratios=[len(shown[p]) + 0.4 for p in panels])
    base = fig._co2_base
    with _ctx(fig):
        percent = "%" in ylabel
        err_of = {"mean": "err", "max": "max_err"}
        top = 0.0
        for p in panels:
            v = tab[p].to_numpy(float)
            e = tab[err_of[p]].to_numpy(float) if error_bars else np.zeros(len(tab))
            dots = [max(x) if x else np.nan for x in tab["values" if p == "mean" else "max_values"]]
            top = np.nanmax([top, np.nanmax(np.nan_to_num(v) + np.nan_to_num(e)),
                             np.nanmax(np.nan_to_num(np.array(dots, float)))])
        top = _nice_top(top, percent)
        n = len(series)
        group_w = 0.82
        for ax, p in zip(axes[0], panels):
            nq = len(shown[p])
            ax.set_xlim(-0.55, nq - 0.45)
            ax.set_ylim(0, top)
            ax.set_xticks(range(nq), [_tex(quantity_label(q)) for q in shown[p]], fontsize=base * 1.05,
                          color=INK)
            ax.yaxis.grid(True)
            ax.set_title(_tex(f"{'Average' if p == 'mean' else 'Peak'} {what}"
                              + (f" at {at}" if at else "")))
        axes[0][0].set_ylabel(ylabel)
        # inside legend only when the corner of the last panel is free (see below)
        handles = _legend_handles(series, colors)
        inside = None
        if legend in ("auto", "inside") and n > 1:
            inside = axes[0][-1].legend(handles=handles, loc="upper right", handlelength=1.1,
                                        handleheight=0.9, borderaxespad=0.3)
        elif n > 1:
            _top_legend(fig, handles, base)
        _slant_crowded_ticks(fig, axes[0])
        _freeze(fig)
        for ax, p in zip(axes[0], panels):
            quantities = shown[p]
            ux, uy = _per_point(ax)
            slot = group_w / n
            cap = 20 * ux                                   # never thicker than 20 pt
            gap = min(0.9 * ux, slot * 0.18)
            w = min(slot - gap, cap)
            span = n * w + (n - 1) * gap
            fs = base * 0.78
            texts = []
            for qi, q in enumerate(quantities):
                for si, s in enumerate(series):
                    row = tab[(tab["series"] == s) & (tab["quantity"] == q)]
                    if row.empty or not np.isfinite(row[p].iloc[0]):
                        continue
                    h = float(row[p].iloc[0])
                    x0 = qi - span / 2 + si * (w + gap)
                    _bar(ax, x0, w, max(h, 0.0), colors[si])
                    tip = h
                    e = float(row[err_of[p]].iloc[0]) if error_bars else np.nan
                    if np.isfinite(e) and e > 0:
                        ax.plot([x0 + w / 2] * 2, [h - e, h + e], color=INK2, lw=0.8, solid_capstyle="butt")
                        tip = h + e
                    pts = row["values" if p == "mean" else "max_values"].iloc[0]
                    if len(pts) > 1:                        # the single runs of a group
                        ax.plot([x0 + w / 2] * len(pts), pts, "o", ms=2.6, mfc="white", mec=INK2,
                                mew=0.7, zorder=4)
                        tip = max(tip, max(pts))
                    texts.append((x0 + w / 2, tip, h, qi))
            if value_labels and texts:
                slot_pt = (w + gap) / ux
                longest = max(len(_num(t[2])) for t in texts)
                if longest * 0.6 * fs > slot_pt * 1.15:
                    fs = max(5.0, slot_pt * 1.15 / (longest * 0.6))
                selective = longest * 0.6 * fs > slot_pt * 1.2     # still too wide: label the tallest
                best = {}
                for t in texts:
                    if t[3] not in best or t[2] > best[t[3]][2]:
                        best[t[3]] = t
                for t in (best.values() if selective else texts):
                    ax.annotate(_num(t[2]), (t[0], t[1]), xytext=(0, 2.2), textcoords="offset points",
                                ha="center", va="bottom", fontsize=fs, color=INK2)
        if inside is not None and legend == "auto":
            # does the legend sit on bars or labels? then move it above the panels
            ax = axes[0][-1]
            box = inside.get_window_extent().transformed(ax.transData.inverted())
            hit = False
            for patch in ax.patches:
                b = patch.get_path().get_extents()
                if b.x1 > box.x0 and b.y1 + 0.06 * top > box.y0:
                    hit = True
                    break
            if hit:
                inside.remove()
                fig.set_layout_engine("constrained")
                _top_legend(fig, handles, base)
                fig.canvas.draw()
    return fig


def product_split(tab: pd.DataFrame, quantities: list[str], size=(7.0, 3.0, 8.0), at: str = "",
                  value_labels: bool = True, rest_label: str = "not measured by the GC"):
    """One horizontal bar per series, split into the products (average FE);
    the remainder to 100 % is drawn in grey."""
    import matplotlib
    series = list(dict.fromkeys(tab["series"]))
    fig, axes = _figure(size)
    ax, base = axes[0][0], fig._co2_base
    with _ctx(fig):
        tot = {s: float(np.nansum([tab[(tab["series"] == s) & (tab["quantity"] == q)]["mean"].sum()
                                   for q in quantities])) for s in series}
        xmax = max(100.0, max(tot.values(), default=100.0) * 1.02)
        ax.set_xlim(0, xmax)
        ax.set_ylim(len(series) - 0.5, -0.5)
        ax.set_yticks(range(len(series)), [_tex(s) for s in series], color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True)
        ax.set_xlabel("Faradaic efficiency (%)")
        names = [quantity_label(q) for q in quantities]
        cols = [PR.PRODUCTS[q[3:]].color if q[3:] in PR.PRODUCTS else
                PR.LIQUID_GROUP_COLORS.get(q, MUTED) for q in quantities]
        handles = _legend_handles(names + [rest_label], cols + [REST])
        _top_legend(fig, handles, base, title="Average product split" + (f" at {at}" if at else ""))
        # the total of each bar, as tick labels on the right so the layout keeps room for them
        right = ax.secondary_yaxis("right")
        right.set_yticks(range(len(series)), [f"{_num(tot[s])} %" for s in series])
        right.tick_params(axis="y", length=0, colors=INK2, labelsize=base * 0.85)
        right.spines["right"].set_visible(False)
        _freeze(fig)
        ux, uy = _per_point(ax)
        thick = min(0.62, 18 * uy)
        gap = 0.8 * ux
        fs = base * 0.8
        for i, s in enumerate(series):
            x = 0.0
            for q, c in zip(quantities, cols):
                row = tab[(tab["series"] == s) & (tab["quantity"] == q)]
                v = float(row["mean"].iloc[0]) if len(row) and np.isfinite(row["mean"].iloc[0]) else 0.0
                if v <= 0:
                    continue
                seg = max(v - gap, 0.0)
                _bar(ax, i - thick / 2, thick, seg, c, horizontal=True, base=x, round_end=False)
                txt = _num(v)
                if value_labels and seg / ux > len(txt) * 0.62 * fs + 6:
                    r, g, b = matplotlib.colors.to_rgb(c)
                    dark = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45
                    ax.text(x + seg / 2, i, txt, ha="center", va="center", fontsize=fs,
                            color="white" if dark else INK)
                x += v
            if x < 100:
                _bar(ax, i - thick / 2, thick, 100 - x, REST, horizontal=True, base=x, round_end=False)
        ax.annotate("total", (1.0, 1.0), xycoords="axes fraction", xytext=(4, 1), textcoords="offset points",
                    ha="left", va="bottom", fontsize=fs * 0.95, color=MUTED, annotation_clip=False)
    return fig


def _grid_shape(n: int, width_in: float) -> tuple[int, int]:
    """Rows and columns for n small panels in a figure of this width."""
    per_row = 4 if width_in >= 9.5 else 3 if width_in >= 6.5 else 2 if width_in >= 4.5 else 1
    if n <= per_row:
        return 1, max(n, 1)
    if n == 4 and per_row == 3:
        return 2, 2
    return int(np.ceil(n / per_row)), per_row


def _hide_unused(axes, n_used: int) -> None:
    """Hide the empty panels of a grid and show the x tick labels of the panel
    above each of them."""
    flat = axes.ravel()
    nr, nc = axes.shape
    for k, ax in enumerate(flat):
        if k >= n_used:
            ax.set_visible(False)
            if k - nc >= 0:
                flat[k - nc].tick_params(labelbottom=True)


def over_time(runs: list[Run], quantities: list[str], size=(7.0, 4.2, 8.0), at: str = "", **sel):
    """Each quantity against the time since the start, one line per run."""
    import matplotlib
    nr, nc = _grid_shape(len(quantities), size[0])
    fig, axes = _figure(size, nr, nc, sharex=True)
    base = fig._co2_base
    with _ctx(fig):
        flat = axes.ravel()
        for ax, q in zip(flat, quantities):
            ymax = 0.0
            for r in runs:
                d = select(r.df, **sel)
                if q not in d:
                    continue
                d = d[["t_h", q]].dropna().sort_values("t_h")
                if d.empty:
                    continue
                ax.plot(d["t_h"], d[q], "-", color=r.color, lw=1.8, solid_joinstyle="round",
                        solid_capstyle="round")
                ax.plot(d["t_h"], d[q], "o", ms=5.2, mfc=r.color, mec="white", mew=1.0)
                ymax = max(ymax, float(d[q].max()))
            name, unit = (f"FE {quantity_label(q)}", "%") if q.startswith("FE_") and q[3:] in PR.PRODUCTS \
                else METRICS.get(q, (q, ""))
            ax.set_title(_tex(name + (f" ({unit})" if unit else "")))
            ax.set_ylim(0, _nice_top(ymax, False) if ymax > 0 else 1)
            ax.yaxis.grid(True)
        _hide_unused(axes, len(quantities))
        fig.supxlabel("Time since the start of the electrolysis (h)", fontsize=base)
        _top_legend(fig, _legend_handles([r.label for r in runs], [r.color for r in runs], "line"), base,
                    title="Faradaic efficiency over time" + (f" at {at}" if at else ""))
        _freeze(fig)
    return fig


def metric_bars(tab: pd.DataFrame, quantities: list[str], size=(7.0, 4.2, 8.0), colors=None,
                at: str = "", value_labels: bool = True, error_bars: bool = True, stat: str = "mean"):
    """One small panel per number, one bar per series."""
    import matplotlib
    series = list(dict.fromkeys(tab["series"]))
    colors = (colors or RUN_COLORS)[:len(series)]
    nr, nc = _grid_shape(len(quantities), size[0])
    fig, axes = _figure(size, nr, nc)
    base = fig._co2_base
    with _ctx(fig):
        flat = axes.ravel()
        n = len(series)
        for ax, q in zip(flat, quantities):
            d = tab[tab["quantity"] == q].set_index("series").reindex(series)
            v = d[stat].to_numpy(float)
            e = d["err" if stat == "mean" else "max_err"].to_numpy(float) if error_bars else np.full(n, np.nan)
            name, unit = METRICS.get(q, (q, ""))
            if q.startswith("FE_") and q[3:] in PR.PRODUCTS:
                name, unit = f"FE {quantity_label(q)}", "%"
            ax.set_title(_tex(name + (f" ({unit})" if unit else "")))
            hi = np.nanmax(np.nan_to_num(v) + np.nan_to_num(e)) if np.isfinite(v).any() else 1.0
            ax.set_xlim(-0.6, n - 0.4)
            ax.set_ylim(0, hi * 1.2 if hi > 0 else 1)
            ax.set_xticks([])
            ax.yaxis.grid(True)
            ax._co2 = (v, e, d)
        _hide_unused(axes, len(quantities))
        _top_legend(fig, _legend_handles(series, colors) if n > 1 else [], base,
                    title=("Average" if stat == "mean" else "Peak") + (f" at {at}" if at else ""))
        _freeze(fig)
        for ax, q in zip(flat, quantities):
            v, e, d = ax._co2
            ux, uy = _per_point(ax)
            gap = min(0.9 * ux, 0.15)
            w = min(1.0 - gap, 20 * ux)
            fs = base * 0.78
            if max((len(_num2(x)) for x in v if np.isfinite(x)), default=1) * 0.6 * fs > 1.0 / ux:
                fs = max(5.0, (1.0 / ux) / (5 * 0.6))
            for i, s in enumerate(series):
                if not np.isfinite(v[i]):
                    ax.text(i, 0, "–", ha="center", va="bottom", fontsize=fs, color=MUTED)
                    continue
                _bar(ax, i - w / 2, w, max(v[i], 0.0), colors[i])
                tip = v[i]
                if np.isfinite(e[i]) and e[i] > 0:
                    ax.plot([i, i], [v[i] - e[i], v[i] + e[i]], color=INK2, lw=0.8, solid_capstyle="butt")
                    tip += e[i]
                pts = d["values" if stat == "mean" else "max_values"].iloc[i]
                if isinstance(pts, list) and len(pts) > 1:
                    ax.plot([i] * len(pts), pts, "o", ms=2.6, mfc="white", mec=INK2, mew=0.7, zorder=4)
                    tip = max(tip, max(pts))
                if value_labels:
                    ax.annotate(_num2(v[i]), (i, tip), xytext=(0, 2.2), textcoords="offset points",
                                ha="center", va="bottom", fontsize=fs, color=INK2)
    return fig


def vs_current(runs: list[Run], quantities: list[str], size=(7.0, 4.2, 8.0), **sel):
    """Each quantity against the current density: mean of the points of each
    level, with the SD as a bar, one line per run."""
    import matplotlib
    sel = {k: v for k, v in sel.items() if k != "level"}
    nr, nc = _grid_shape(len(quantities), size[0])
    fig, axes = _figure(size, nr, nc, sharex=True)
    base = fig._co2_base
    with _ctx(fig):
        flat = axes.ravel()
        for ax, q in zip(flat, quantities):
            ymax = 0.0
            for r in runs:
                d = select(r.df, **sel)
                if q not in d or d["level"].isna().all():
                    continue
                g = d.groupby("level")[q].agg(["mean", "std", "count"]).dropna(subset=["mean"]).sort_index()
                if g.empty:
                    continue
                e = g["std"].where(g["count"] > 1, 0.0).fillna(0.0)
                ax.errorbar(g.index, g["mean"], yerr=e, fmt="-", color=r.color, lw=1.8, elinewidth=0.8,
                            capsize=0)
                ax.plot(g.index, g["mean"], "o", ms=5.2, mfc=r.color, mec="white", mew=1.0)
                ymax = max(ymax, float((g["mean"] + e).max()))
            name, unit = (f"FE {quantity_label(q)}", "%") if q.startswith("FE_") and q[3:] in PR.PRODUCTS \
                else METRICS.get(q, (q, ""))
            ax.set_title(_tex(name + (f" ({unit})" if unit else "")))
            ax.set_ylim(0, _nice_top(ymax, False) if ymax > 0 else 1)
            ax.yaxis.grid(True)
        _hide_unused(axes, len(quantities))
        fig.supxlabel(_tex("Current density (mA cm⁻²)"), fontsize=base)
        _top_legend(fig, _legend_handles([r.label for r in runs], [r.color for r in runs], "line"), base,
                    title="Faradaic efficiency against current density")
        _freeze(fig)
    return fig


def render(fig, fmt: str = "png", dpi: int = 300) -> bytes:
    """The figure as PNG / SVG / PDF bytes (the figure stays open)."""
    import matplotlib
    buf = io.BytesIO()
    with _ctx(fig):
        fig.savefig(buf, format=fmt, dpi=dpi)
    return buf.getvalue()


def close(fig) -> None:
    import matplotlib.pyplot as plt
    plt.close(fig)


def table_for_export(tab: pd.DataFrame) -> pd.DataFrame:
    """The numbers behind a figure, as a flat table."""
    t = tab.drop(columns=[c for c in ("values", "max_values") if c in tab]).copy()
    t.insert(2, "name", [quantity_label(q) for q in t["quantity"]])
    return t


# ═════════════════════════════════════════════════════════════════
#  one description of a figure -> the figure and its numbers
# ═════════════════════════════════════════════════════════════════
KINDS = {
    "product_bars": "Products: average and peak",
    "product_split": "Product split of each run",
    "over_time": "Products over time",
    "metric_bars": "Key numbers side by side",
    "vs_current": "Products against current density",
}


class FigureError(ValueError):
    """The figure cannot be drawn as asked; the message says why."""


def load_runs(items: list[dict], loader=points) -> list[Run]:
    """Runs from [{path, label, group}], in this order, coloured in this order."""
    runs = []
    for it in items:
        df = loader(Path(it["path"]))
        if df is None or df.empty:
            continue
        label = it.get("label") or default_names(Path(it["path"]), df)[0]
        runs.append(Run(str(it["path"]), label, it.get("group") or group_of(label), df,
                        RUN_COLORS[len(runs) % MAX_SERIES], liquid=liquid_of(Path(it["path"]))))
    return runs


def build(spec: dict, loader=points):
    """(figure, table of the numbers drawn) for a figure description:

    kind             one of KINDS
    runs             [{path, label, group}] in display order
    by               "run" (default) or "group": one bar per replicate group
    level            current density (mA cm-2) of the points to use, None = all
    window           [from, to] in hours since the start, None = all
    include_flagged  also use points that carry a quality flag
    quantities       columns to show (FE_CO, ... or METRICS keys)
    panels           product_bars: ["mean", "max"]
    stat             metric_bars: "mean" or "max"
    value_labels, error_bars, size [width, height, font size]"""
    kind = spec.get("kind", "product_bars")
    runs = load_runs(spec.get("runs", []), loader)
    if not runs:
        raise FigureError("None of the chosen runs has Faradaic-efficiency points.")
    by = spec.get("by", "run")
    sel = dict(level=spec.get("level"), window=tuple(spec["window"]) if spec.get("window") else None,
               include_flagged=bool(spec.get("include_flagged", False)))
    have = available(runs)
    q = [c for c in spec.get("quantities", []) if c in have]
    line_kind = kind in ("over_time", "vs_current")
    if line_kind:                           # liquids are one number per run: no time course
        q = [c for c in q if not c.startswith("FE_liq_") and c not in RUN_LEVEL]
    if not q:
        raise FigureError("None of the chosen runs has the quantities asked for.")
    size = tuple(spec.get("size") or SIZES["Double column (7 × 3 in)"])
    at = level_text(sel["level"]) if sel["level"] is not None else ""
    st = stats(runs, q, **sel)
    if not (st["n"] > 0).any():
        raise FigureError("No GC point is left with this current density and time window.")
    tab = series_table(st, by)
    n_series = tab["series"].nunique()
    if (len(runs) if line_kind else n_series) > MAX_SERIES:
        raise FigureError(f"{len(runs) if line_kind else n_series} series, but a figure can tell at "
                          f"most {MAX_SERIES} colours apart. Choose fewer runs, or draw one bar per "
                          f"replicate group.")
    labels = bool(spec.get("value_labels", True))
    errors = bool(spec.get("error_bars", False))
    if kind == "product_bars":
        what = "FE" if all(c.startswith("FE_") for c in q) else "partial current density"
        fig = product_bars(tab, q, panels=tuple(spec.get("panels") or ("mean", "max")), size=size, at=at,
                           value_labels=labels, error_bars=errors, what=what,
                           ylabel="Faradaic efficiency (%)" if what == "FE"
                           else _tex("Partial current density (mA cm⁻²)"))
    elif kind == "product_split":
        with_liq = [bool(r.liquid) for r in runs]
        rest = ("not accounted for" if all(with_liq) else
                "not measured or not accounted for" if any(with_liq) else "not measured by the GC")
        fig = product_split(tab, q, size=size, at=at, value_labels=labels, rest_label=rest)
    elif kind == "metric_bars":
        fig = metric_bars(tab, q, size=size, at=at, value_labels=labels, error_bars=errors,
                          stat=spec.get("stat", "mean"))
    elif kind == "over_time":
        fig = over_time(runs, q, size=size, at=at, **sel)
        tab = None
    elif kind == "vs_current":
        fig = vs_current(runs, q, size=size, **sel)
        tab = None
    else:
        raise FigureError(f"Unknown figure: {kind}")
    if tab is not None:
        out = table_for_export(tab)
    else:                                   # line figures: the points themselves
        parts = []
        for r in runs:
            d = select(r.df, **({k: v for k, v in sel.items() if k != "level"} if kind == "vs_current" else sel))
            cols = ["datetime", "t_h", "level", "flagged"] + [c for c in q if c in d]
            parts.append(d[cols].assign(series=r.label))
        out = pd.concat(parts, ignore_index=True)
        out = out[["series"] + [c for c in out.columns if c != "series"]]
    return fig, out
