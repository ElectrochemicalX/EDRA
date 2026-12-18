"""Figures on demand: one description, two renderers.

A `PlotSpec` describes a figure (traces, axes, ranges). `to_plotly` draws it
interactively in the app; `to_matplotlib` draws the same figure in the
publication style of the engine (engine/publication_style.py) for saving as
PNG / PDF / SVG.

Specs come from two places:
  * the plot builder: columns of a run's tables (`from_columns`)
  * an existing figure: the coordinates the engine captured when it saved the
    figure (figures/figure_data/<name>.csv), so any figure can be redrawn with
    new axis ranges (`from_capture`)
"""
from __future__ import annotations

import io
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT

ENGINE = PROJECT_ROOT / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222",
           "#8C6D1F", "#7BAEAE", "#9B7BC6"]
SIZES = {  # width x height, inches
    "Single column (3.35 in)": (3.35, 2.6),
    "1.5 column (5.0 in)": (5.0, 3.4),
    "Double column (7.0 in)": (7.0, 4.0),
    "Slide (10 in)": (10.0, 5.6),
}


@dataclass
class Trace:
    x: list
    y: list
    name: str = ""
    mode: str = "lines"            # lines | markers | lines+markers | fill | heatmap | bar
    color: str | None = None
    axis: str = "y"                # y | y2
    z: list | None = None          # heatmap values
    width: float = 1.5
    dash: str = "solid"
    alpha: float = 1.0


@dataclass
class PlotSpec:
    traces: list[Trace] = field(default_factory=list)
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    y2label: str = ""
    xlog: bool = False
    ylog: bool = False
    xrange: tuple | None = None
    yrange: tuple | None = None
    y2range: tuple | None = None
    x_is_time: bool = False
    colorbar: str = ""


# ═════════════════════════════════════════════════════════════════
#  building specs
# ═════════════════════════════════════════════════════════════════
def _group_colors(n: int) -> list[str]:
    """n colours along viridis (dark = first group), for e.g. cycles in time order."""
    import matplotlib
    cmap = matplotlib.colormaps["viridis"]
    return [matplotlib.colors.to_hex(cmap(v)) for v in np.linspace(0.0, 0.9, max(n, 1))]


def from_columns(layers: list[dict], datasets: dict, xrange=None, max_groups: int = 60,
                 name_fn=None, **kw) -> PlotSpec:
    """Build a spec from table columns.

    layers: [{dataset, x, ys: [...], axis: 'y'|'y2', mode, color_by}]. Rows are
    kept in their table order (so a CV or a Nyquist arc is drawn as measured).
    `color_by` splits a column into one trace per value (at most `max_groups`,
    evenly chosen)."""
    spec = PlotSpec(**kw)
    nm = name_fn or (lambda c: c)
    k_color = 0
    for L in layers:
        ds = datasets.get(L.get("dataset"))
        if ds is None or L.get("x") not in ds.df.columns:
            continue
        df, x, cb = ds.df, L["x"], L.get("color_by") or None
        for y in L.get("ys", []):
            if y not in df.columns:
                continue
            if cb and cb in df.columns:
                keys = pd.unique(df[cb].dropna())
                if len(keys) > max_groups:
                    keys = keys[np.linspace(0, len(keys) - 1, max_groups).astype(int)]
                cols = _group_colors(len(keys))
                parts = [(f"{cb} {kv}" if len(L["ys"]) == 1 else f"{nm(y)}, {cb} {kv}",
                          df[df[cb] == kv], c) for kv, c in zip(keys, cols)]
            else:
                parts = [(nm(y), df, PALETTE[k_color % len(PALETTE)])]
                k_color += 1
            for name, g, color in parts:
                d = g[[x, y]].dropna()
                if xrange is not None:
                    d = d[(d[x] >= xrange[0]) & (d[x] <= xrange[1])]
                if d.empty:
                    continue
                spec.traces.append(Trace(d[x].tolist(), d[y].tolist(), name=name,
                                         mode=L.get("mode", "lines"), color=color,
                                         axis=L.get("axis", "y")))
    if xrange is not None:
        spec.xrange = tuple(xrange)
    return spec


def capture_index(run_dir: Path) -> pd.DataFrame | None:
    p = Path(run_dir) / "figures" / "figure_data" / "00_figure_index.csv"
    if not p.is_file():
        return None
    try:
        return pd.read_csv(p, low_memory=False)
    except Exception:
        return None


def _clean(label) -> str:
    """matplotlib mathtext -> plain text for the interactive view."""
    if not isinstance(label, str) or label == "nan":
        return ""
    s = re.sub(r"\\mathdefault\{([^}]*)\}", r"\1", label)
    s = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("_", "").replace("^", "")
               .replace("{", "").replace("}", "").replace("\\", ""), s)
    return s.strip()


def from_capture(run_dir: Path, figure: str, axes: int = 0) -> PlotSpec | None:
    """Rebuild one panel (axes) of a saved figure from its captured data."""
    figdir = Path(run_dir) / "figures" / "figure_data"
    p = figdir / f"{figure}.csv"
    idx = capture_index(run_dir)
    if not p.is_file():
        return None
    df = pd.read_csv(p, low_memory=False)
    if "axes" not in df.columns:
        return None
    df = df[df["axes"] == axes]
    meta = {}
    if idx is not None:
        m = idx[(idx["figure"] == figure) & (idx["axes"] == axes)]
        if len(m):
            meta = m.iloc[0].to_dict()
    spec = PlotSpec(title=_clean(meta.get("title")) or figure,
                    xlabel=_clean(meta.get("xlabel")), ylabel=_clean(meta.get("ylabel")),
                    xlog=str(meta.get("xscale")) == "log", ylog=str(meta.get("yscale")) == "log")
    for (series, kind), g in df.groupby(["series", "kind"], sort=False):
        kind = str(kind)
        label = _clean(g["label"].iloc[0])
        if label.startswith("_"):
            label = ""
        color = g["color"].iloc[0] if isinstance(g["color"].iloc[0], str) else None
        x = pd.to_numeric(g["x"], errors="coerce").tolist()
        y = pd.to_numeric(g["y"], errors="coerce").tolist()
        if kind in ("line", "segments"):
            ls = str(g["linestyle"].iloc[0])
            mk = str(g["marker"].iloc[0])
            if ls in ("None", "", "nan") and mk not in ("None", "", "nan"):
                mode = "markers"
            else:
                mode = "lines+markers" if mk not in ("None", "", "nan") else "lines"
            dash = {"--": "dash", ":": "dot", "-.": "dashdot"}.get(ls, "solid")
            lw = pd.to_numeric(g["linewidth"].iloc[0], errors="coerce")
            spec.traces.append(Trace(x, y, label, mode, color, width=float(lw) if lw == lw else 1.5,
                                     dash=dash))
        elif kind in ("markers", "scatter"):
            spec.traces.append(Trace(x, y, label, "markers", color))
        elif kind == "polygon":
            spec.traces.append(Trace(x, y, label, "fill", color, alpha=0.25))
        elif kind == "bar":
            spec.traces.append(Trace(x, y, label, "bar", color))
        elif kind == "mesh":
            z = pd.to_numeric(g["value"], errors="coerce").tolist()
            spec.traces.append(Trace(x, y, label, "heatmap", None, z=z))
    if not spec.traces:
        return None
    return spec


def capture_panels(run_dir: Path, figure: str) -> list[tuple[int, str]]:
    """(axes number, description) for the plottable panels of a saved figure."""
    idx = capture_index(run_dir)
    if idx is None:
        return [(0, "panel 1")]
    m = idx[(idx["figure"] == figure) & (~idx["is_colorbar"].astype(bool))]
    out = []
    for _, r in m.iterrows():
        desc = _clean(r.get("title")) or f"{_clean(r.get('ylabel'))} vs {_clean(r.get('xlabel'))}"
        out.append((int(r["axes"]), f"panel {int(r['axes']) + 1}: {desc}"[:90]))
    return out or [(0, "panel 1")]


# ═════════════════════════════════════════════════════════════════
#  renderers
# ═════════════════════════════════════════════════════════════════
def to_plotly(spec: PlotSpec, height: int = 520):
    import plotly.graph_objects as go
    fig = go.Figure()
    has_y2 = any(t.axis == "y2" for t in spec.traces)
    many = sum(len(t.x) for t in spec.traces) > 20000
    for t in spec.traces:
        common = dict(name=t.name or None, showlegend=bool(t.name), yaxis=t.axis)
        if t.mode == "heatmap":
            fig.add_trace(go.Heatmap(x=t.x, y=t.y, z=t.z, colorscale="Viridis",
                                     colorbar=dict(title=spec.colorbar or ""), yaxis=t.axis))
        elif t.mode == "bar":
            fig.add_trace(go.Bar(x=t.x, y=t.y, marker_color=t.color, **common))
        elif t.mode == "fill":
            fig.add_trace(go.Scatter(x=t.x, y=t.y, fill="toself", mode="lines", line=dict(width=0),
                                     fillcolor=t.color, opacity=t.alpha, **common))
        else:
            cls = go.Scattergl if many else go.Scatter
            fig.add_trace(cls(x=t.x, y=t.y, mode=t.mode,
                              line=dict(color=t.color, width=t.width, dash=t.dash),
                              marker=dict(color=t.color, size=5), **common))
    fig.update_layout(
        template="simple_white", height=height, title=dict(text=spec.title, x=0.01, font=dict(size=15)),
        margin=dict(l=60, r=60 if has_y2 else 20, t=50, b=50),
        legend=dict(orientation="h", y=-0.18, x=0), hovermode="closest",
        xaxis=dict(title=spec.xlabel, type="log" if spec.xlog else None, showgrid=True,
                   gridcolor="#eeeeee", range=_prange(spec.xrange, spec.xlog)),
        yaxis=dict(title=spec.ylabel, type="log" if spec.ylog else None, showgrid=True,
                   gridcolor="#eeeeee", range=_prange(spec.yrange, spec.ylog)),
    )
    if has_y2:
        fig.update_layout(yaxis2=dict(title=spec.y2label, overlaying="y", side="right",
                                      range=_prange(spec.y2range, False)))
    return fig


def _prange(r, log):
    if not r or r[0] is None or r[1] is None:
        return None
    if isinstance(r[0], (pd.Timestamp, np.datetime64)) or hasattr(r[0], "isoformat"):
        return list(r)
    if log:
        return [np.log10(r[0]) if r[0] > 0 else None, np.log10(r[1]) if r[1] > 0 else None]
    return list(r)


def to_matplotlib(spec: PlotSpec, size=(5.0, 3.4), publication=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if publication:
        try:
            import publication_style as pubs
            pubs.apply_publication_style()
        except Exception:
            pass
    fig, ax = plt.subplots(figsize=size, constrained_layout=True)
    ax2 = ax.twinx() if any(t.axis == "y2" for t in spec.traces) else None
    for i, t in enumerate(spec.traces):
        a = ax2 if (t.axis == "y2" and ax2 is not None) else ax
        col = t.color or PALETTE[i % len(PALETTE)]
        lab = t.name or None
        if t.mode == "heatmap":
            d = pd.DataFrame({"x": t.x, "y": t.y, "z": t.z}).dropna()
            try:
                piv = d.pivot_table(index="y", columns="x", values="z")
                m = a.pcolormesh(piv.columns, piv.index, piv.values, shading="auto", cmap="viridis")
            except Exception:
                m = a.scatter(d["x"], d["y"], c=d["z"], s=4, cmap="viridis")
            fig.colorbar(m, ax=a, label=spec.colorbar)
        elif t.mode == "bar":
            a.bar(t.x, t.y, color=col, label=lab)
        elif t.mode == "fill":
            a.fill(t.x, t.y, color=col, alpha=t.alpha, lw=0, label=lab)
        else:
            ls = {"dash": "--", "dot": ":", "dashdot": "-."}.get(t.dash, "-")
            if t.mode == "markers":
                a.plot(t.x, t.y, "o", ms=3, color=col, label=lab)
            elif t.mode == "lines+markers":
                a.plot(t.x, t.y, ls, marker="o", ms=3, lw=t.width, color=col, label=lab)
            else:
                a.plot(t.x, t.y, ls, lw=t.width, color=col, label=lab)
    ax.set_xlabel(spec.xlabel)
    ax.set_ylabel(spec.ylabel)
    if spec.title:
        ax.set_title(spec.title)
    if spec.xlog:
        ax.set_xscale("log")
    if spec.ylog:
        ax.set_yscale("log")
    if spec.xrange and None not in spec.xrange:
        ax.set_xlim(*spec.xrange)
    if spec.yrange and None not in spec.yrange:
        ax.set_ylim(*spec.yrange)
    if ax2 is not None:
        ax2.set_ylabel(spec.y2label)
        if spec.y2range and None not in spec.y2range:
            ax2.set_ylim(*spec.y2range)
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    if handles and len(handles) <= 12:
        ax.legend(handles, labels, fontsize="small", frameon=False)
    if spec.x_is_time:
        fig.autofmt_xdate()
    return fig


def export(spec: PlotSpec, fmt: str = "png", size=(5.0, 3.4), dpi: int = 300,
           publication: bool = True) -> bytes:
    import matplotlib.pyplot as plt
    fig = to_matplotlib(spec, size, publication)
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


# ═════════════════════════════════════════════════════════════════
#  saved plot recipes (re-usable across runs)
# ═════════════════════════════════════════════════════════════════
RECIPES = PROJECT_ROOT / "config" / "plots"


def save_recipe(name: str, recipe: dict) -> Path:
    RECIPES.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip() or "plot"
    p = RECIPES / f"{safe}.json"
    p.write_text(json.dumps(recipe, indent=2, default=str), encoding="utf-8")
    return p


def list_recipes() -> list[Path]:
    return sorted(RECIPES.glob("*.json")) if RECIPES.is_dir() else []


def load_recipe(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def spec_json(spec: PlotSpec) -> str:
    d = asdict(spec)
    for t in d["traces"]:
        t["x"], t["y"] = len(t["x"]), len(t["y"])   # keep recipes small
        t.pop("z", None)
    return json.dumps(d, default=str)
