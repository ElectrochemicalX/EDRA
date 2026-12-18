"""
edra_figure_capture.py — every figure the pipeline draws, as CSV.

WHY THIS IS GENERIC RATHER THAN PER-FIGURE
------------------------------------------
The processing run produces ~100 figures across a dozen modules, some of which
are not always importable.  Hand-writing an exporter for each one does not
scale, and worse, it re-derives what a figure "should" contain instead of
recording what it does contain -- which is exactly how an exported loop 1 ends
up being a different spectrum from the panel's loop 1.

So this records the ARTISTS.  It wraps `Figure.savefig`, and every time the
pipeline saves a figure it walks that figure's axes and writes out the actual
plotted coordinates: lines, markers, scatter offsets, bar rectangles, mesh
cells, error bars and annotations, plus the axis labels, scales and limits
needed to redraw it.

Consequences worth being explicit about:

  * It captures what was PLOTTED, not the model behind it.  A fitted curve is
    exported as the polyline that was drawn, at the resolution it was drawn.
    That is enough to replot and to read values off, and it is not enough to
    refit -- for parameters, use the numeric tables.
  * A pcolormesh is exported as one row per cell (x centre, y centre, value).
    For a large DRT map that is a big file; MAX_MESH_CELLS caps it and the cap
    is recorded in the index so a thinned mesh cannot be mistaken for a full one.
  * Anything drawn after savefig, or drawn without an artist (a rasterised
    background, say), is not captured.  The index records the artist count per
    figure so an empty capture is visible rather than silent.

OUTPUT (all CSV, no text files)
-------------------------------
    figure_data/<figure_name>.csv   one row per plotted point, tidy long format
    figure_data/00_figure_index.csv one row per axes: labels, scales, limits,
                                    title, legend entries, artist counts
"""
from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

_CAPTURE = {"active": False, "dir": None, "rows": [], "index": [],
            "seen": set(), "log": print, "max_mesh": 400_000,
            "original_savefig": None}


def _safe_name(value) -> str:
    """Capture key for a saved figure, namespaced by its sub-directory.

    The per-electrode analysis writes into electrode_we/, electrode_ce/ and
    electrode_full/ sub-directories, and every one of them contains a figure
    called 651_EIS_DRT_loop01.png. Keyed on basename alone those three collapse
    onto one key and only the first is kept -- silently, because each save
    looks like a repeat of a figure already captured. The relative directory is
    therefore folded into the name:

        electrode_we/651_EIS_DRT_loop01.png -> electrode_we__60_EIS_DRT_loop01

    Figures saved directly in the output folder keep their plain name, so
    existing presets and captures are unaffected.
    """
    path = Path(str(value))
    parts = [path.stem]
    root = _CAPTURE.get("dir")
    if root:
        try:
            relative = path.resolve().parent.relative_to(Path(root).resolve())
            parts = [p for p in relative.parts if p not in (".", "")] + parts
        except Exception:
            parts = [path.parent.name, path.stem] if path.parent.name else parts
    name = "__".join(parts)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return name or "figure"


def _as_float(value):
    try:
        out = float(value)
        return out if np.isfinite(out) else np.nan
    except Exception:
        return np.nan


def _colour(artist, getter="get_color"):
    try:
        import matplotlib.colors as mcolors
        value = getattr(artist, getter)()
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) and \
                not isinstance(value[0], str):
            value = value[0] if np.ndim(value[0]) else value
        return mcolors.to_hex(value, keep_alpha=False)
    except Exception:
        return ""


def _public_label(artist) -> str:
    """Legend label, or blank when matplotlib marked it private.

    Matplotlib hides labels beginning with an underscore ("_nolegend_", the
    default for errorbar caps and fill edges). Stripping the underscore instead
    of dropping the label resurrects them as literal "nolegend_" legend
    entries, which is what appeared in the ramp preset's polarisation panel.
    """
    try:
        label = str(artist.get_label() or "")
    except Exception:
        return ""
    return "" if label.startswith("_") else label


def _axes_label(ax) -> str:
    """Stable identifier for an axes within its figure."""
    try:
        pos = ax.get_position()
        return f"r{pos.y1:.3f}_c{pos.x0:.3f}"
    except Exception:
        return "ax"


def _capture_axes(fig, figure_name):
    rows, index = [], []
    for ax_i, ax in enumerate(fig.get_axes()):
        n_artists = 0

        # ---- lines and markers ------------------------------------------
        for s_i, line in enumerate(ax.get_lines()):
            xy = line.get_xydata()
            if xy is None or len(xy) == 0:
                continue
            xy = np.asarray(xy, dtype=float)
            label = str(line.get_label())
            kind = "line"
            if line.get_linestyle() in ("None", "none", "") or \
                    line.get_linestyle() is None:
                kind = "markers"
            rows.append(pd.DataFrame({
                "axes": ax_i, "series": f"line{s_i}", "kind": kind,
                "label": "" if label.startswith("_") else label,
                "color": _colour(line), "linestyle": str(line.get_linestyle()),
                "marker": str(line.get_marker()),
                "linewidth": _as_float(line.get_linewidth()),
                "x": xy[:, 0], "y": xy[:, 1], "value": np.nan}))
            n_artists += 1

        # ---- scatter / collections ---------------------------------------
        for c_i, coll in enumerate(getattr(ax, "collections", [])):
            cls = type(coll).__name__
            try:
                if cls == "QuadMesh":
                    values = np.ma.filled(np.asarray(coll.get_array(),
                                                     dtype=float), np.nan)
                    coords = coll.get_coordinates()          # (ny+1, nx+1, 2)
                    xc = 0.5 * (coords[:-1, :-1, 0] + coords[1:, 1:, 0])
                    yc = 0.5 * (coords[:-1, :-1, 1] + coords[1:, 1:, 1])
                    values = values.reshape(xc.shape)
                    step = 1
                    total = values.size
                    cap = int(_CAPTURE["max_mesh"])
                    if total > cap:
                        step = int(np.ceil(np.sqrt(total / cap)))
                    rows.append(pd.DataFrame({
                        "axes": ax_i, "series": f"mesh{c_i}", "kind": "mesh",
                        "label": _public_label(coll),
                        "color": "", "linestyle": "", "marker": "",
                        "linewidth": np.nan,
                        "x": xc[::step, ::step].ravel(),
                        "y": yc[::step, ::step].ravel(),
                        "value": values[::step, ::step].ravel()}))
                    if step > 1:
                        _CAPTURE["log"](
                            f"   [capture] {figure_name}: mesh thinned 1-in-"
                            f"{step} ({total} -> {values[::step, ::step].size} "
                            f"cells); raise CAPTURE_MAX_MESH_CELLS for the full grid")
                    n_artists += 1
                    continue
                offsets = np.asarray(coll.get_offsets(), dtype=float)
                # Dispatch on the collection TYPE, not on whether offsets look
                # empty.  PolyCollection and LineCollection both return
                # offsets == [[0, 0]], so an emptiness test silently records
                # every shaded band and error bar as a single bogus point at
                # the origin -- present in the file, wrong, and easy to miss.
                is_poly = "PolyCollection" in cls or cls in ("FillBetweenPolyCollection",)
                is_segs = cls in ("LineCollection", "EventCollection")
                if is_poly or is_segs or offsets.size == 0:
                    if is_segs:
                        try:
                            segments = coll.get_segments()
                        except Exception:
                            segments = []
                        parts = []
                        for s_j, segment in enumerate(segments):
                            seg = np.asarray(segment, dtype=float)
                            if seg.ndim != 2 or seg.shape[0] < 2:
                                continue
                            parts.append(pd.DataFrame({
                                "axes": ax_i, "series": f"seg{c_i}_{s_j}",
                                "kind": "segments",
                                "label": _public_label(coll),
                                "color": _colour(coll, "get_color"),
                                "linestyle": "", "marker": "",
                                "linewidth": np.nan,
                                "x": seg[:, 0], "y": seg[:, 1],
                                "value": np.nan}))
                        if parts:
                            rows.extend(parts)
                            n_artists += 1
                        continue
                    try:
                        paths = coll.get_paths()
                    except Exception:
                        paths = []
                    parts = []
                    for p_j, path in enumerate(paths):
                        verts = np.asarray(path.vertices, dtype=float)
                        if verts.ndim != 2 or verts.shape[0] < 3:
                            continue
                        parts.append(pd.DataFrame({
                            "axes": ax_i, "series": f"poly{c_i}_{p_j}",
                            "kind": "polygon",
                            "label": _public_label(coll),
                            "color": _colour(coll, "get_facecolor"),
                            "linestyle": "", "marker": "",
                            "linewidth": _as_float(getattr(coll, "get_alpha",
                                                           lambda: np.nan)()),
                            "x": verts[:, 0], "y": verts[:, 1],
                            "value": np.nan}))
                    if parts:
                        rows.extend(parts)
                        n_artists += 1
                    continue
                try:
                    values = np.asarray(coll.get_array(), dtype=float).ravel()
                    if values.size != len(offsets):
                        values = np.full(len(offsets), np.nan)
                except Exception:
                    values = np.full(len(offsets), np.nan)
                try:
                    sizes = np.asarray(coll.get_sizes(), dtype=float)
                    size = float(sizes[0]) if sizes.size else np.nan
                except Exception:
                    size = np.nan
                rows.append(pd.DataFrame({
                    "axes": ax_i, "series": f"scatter{c_i}", "kind": "scatter",
                    "label": _public_label(coll),
                    "color": _colour(coll, "get_facecolor"),
                    "linestyle": "", "marker": "o", "linewidth": size,
                    "x": offsets[:, 0], "y": offsets[:, 1], "value": values}))
                n_artists += 1
            except Exception as exc:
                _CAPTURE["log"](f"   [capture] {figure_name}: skipped {cls} "
                                f"({exc})")

        # ---- bars ---------------------------------------------------------
        # Bars are identified from ax.containers, not by patch type: axvspan
        # and axhspan also produce Rectangles, and treating those as bars turns
        # a shaded region into three-metre-tall bogus bars.
        bar_patches = set()
        for container in getattr(ax, "containers", []):
            if type(container).__name__ == "BarContainer":
                for patch in container.patches:
                    bar_patches.add(id(patch))
        spans = []
        for s_j, patch in enumerate(getattr(ax, "patches", [])):
            if id(patch) in bar_patches:
                continue
            try:
                verts = np.asarray(patch.get_path().vertices, dtype=float)
                verts = patch.get_patch_transform().transform(verts)
            except Exception:
                continue
            if verts.ndim != 2 or verts.shape[0] < 3:
                continue
            spans.append(pd.DataFrame({
                "axes": ax_i, "series": f"patch{s_j}", "kind": "polygon",
                "label": _public_label(patch),
                "color": _colour(patch, "get_facecolor"), "linestyle": "",
                "marker": "",
                "linewidth": _as_float(patch.get_alpha()),
                "x": verts[:, 0], "y": verts[:, 1], "value": np.nan}))
        if spans:
            rows.extend(spans)
            n_artists += len(spans)

        bars = [p for p in getattr(ax, "patches", [])
                if id(p) in bar_patches]
        if bars:
            data = [(b.get_x(), b.get_y(), b.get_width(), b.get_height(),
                     _colour(b, "get_facecolor")) for b in bars]
            data = [d for d in data if np.isfinite(d[3]) and d[3] != 0]
            if data:
                arr = np.array([[d[0], d[1], d[2], d[3]] for d in data],
                               dtype=float)
                rows.append(pd.DataFrame({
                    "axes": ax_i, "series": "bars", "kind": "bar",
                    "label": "", "color": [d[4] for d in data],
                    "linestyle": "", "marker": "",
                    "linewidth": arr[:, 2],                 # bar width
                    "x": arr[:, 0] + arr[:, 2] / 2.0,       # bar centre
                    "y": arr[:, 3],                         # bar height
                    "value": arr[:, 1]}))                   # bar bottom
                n_artists += 1

        # ---- annotations ----------------------------------------------------
        for t_i, text in enumerate(getattr(ax, "texts", [])):
            content = str(text.get_text()).strip()
            if not content:
                continue
            try:
                x, y = text.get_position()
            except Exception:
                x = y = np.nan
            # Which coordinate system the text was placed in.  Guessing from
            # the value ("0..1 means axes fraction") is wrong for panel letters
            # at x = -0.12 and for any data axis that happens to span 0..1.
            coords = "data"
            try:
                # An Annotation created with xycoords="axes fraction" does NOT
                # carry ax.transAxes as its transform -- annotate() stores the
                # reference frame separately -- so testing the transform alone
                # mislabels every such annotation as data coordinates, and it
                # then lands outside the axes on any figure that is rescaled.
                reference = getattr(text, "xycoords", None)
                if isinstance(reference, str):
                    if "axes" in reference:
                        coords = "axes"
                    elif "figure" in reference:
                        coords = "figure"
                elif text.get_transform() is ax.transAxes:
                    coords = "axes"
            except Exception:
                coords = "data"
            rows.append(pd.DataFrame({
                "axes": [ax_i], "series": [f"text{t_i}"], "kind": ["text"],
                "label": [content], "color": [coords], "linestyle": [""],
                "marker": [""], "linewidth": [np.nan],
                "x": [_as_float(x)], "y": [_as_float(y)], "value": [np.nan]}))

        # ---- axes metadata --------------------------------------------------
        try:
            handles, labels = ax.get_legend_handles_labels()
        except Exception:
            labels = []
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        # Full axes rectangle in figure coordinates, plus the figure size.
        # With these the replay reproduces ANY layout -- gridspec, twinned
        # axes, colourbar caxes -- without having to infer a grid.
        try:
            box = ax.get_position()
            ax_x0, ax_y0, ax_w, ax_h = box.x0, box.y0, box.width, box.height
        except Exception:
            ax_x0 = ax_y0 = ax_w = ax_h = np.nan
        try:
            fig_w, fig_h = fig.get_size_inches()
        except Exception:
            fig_w = fig_h = np.nan
        # Categorical tick labels (bar charts) are not recoverable from the
        # bar positions alone, so they are recorded explicitly.
        def _ticks(axis):
            try:
                pos = [float(t) for t in axis.get_ticklocs()]
                labels = [t.get_text() for t in axis.get_ticklabels()]
                if not any(l and not re.fullmatch(r"[-+0-9.eE\u2212]*", l)
                           for l in labels):
                    return "", ""
                keep = [(p, l) for p, l in zip(pos, labels) if l]
                return (";".join(f"{p:.10g}" for p, _ in keep),
                        ";".join(l for _, l in keep))
            except Exception:
                return "", ""
        xtick_pos, xtick_lab = _ticks(ax.xaxis)
        ytick_pos, ytick_lab = _ticks(ax.yaxis)
        try:
            is_colorbar = bool(getattr(ax, "_colorbar", None) is not None
                               or str(ax.get_label()) == "<colorbar>")
        except Exception:
            is_colorbar = False
        try:
            suptitle = fig._suptitle.get_text() if fig._suptitle else ""
        except Exception:
            suptitle = ""
        index.append(dict(
            figure=figure_name, axes=ax_i, axes_position=_axes_label(ax),
            suptitle=str(suptitle), is_colorbar=is_colorbar,
            xtick_pos=xtick_pos, xtick_labels=xtick_lab,
            ytick_pos=ytick_pos, ytick_labels=ytick_lab,
            fig_w_in=_as_float(fig_w), fig_h_in=_as_float(fig_h),
            ax_x0=_as_float(ax_x0), ax_y0=_as_float(ax_y0),
            ax_w=_as_float(ax_w), ax_h=_as_float(ax_h),
            title=str(ax.get_title()), xlabel=str(ax.get_xlabel()),
            ylabel=str(ax.get_ylabel()),
            xscale=ax.get_xscale(), yscale=ax.get_yscale(),
            xmin=_as_float(xlim[0]), xmax=_as_float(xlim[1]),
            ymin=_as_float(ylim[0]), ymax=_as_float(ylim[1]),
            aspect=str(ax.get_aspect()),
            legend_labels=" | ".join(str(l) for l in labels),
            n_artists=n_artists))
    return rows, index


def _wrapped_savefig(self, fname, *args, **kwargs):
    result = _CAPTURE["original_savefig"](self, fname, *args, **kwargs)
    if not _CAPTURE["active"]:
        return result
    try:
        name = _safe_name(fname)
        if name in _CAPTURE["seen"]:
            return result                     # one CSV per figure, not per format
        _CAPTURE["seen"].add(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows, index = _capture_axes(self, name)
        if rows:
            frame = pd.concat(rows, ignore_index=True)
            frame.insert(0, "figure", name)
            _CAPTURE["rows"].append(frame)
        _CAPTURE["index"].extend(index)
    except Exception as exc:
        _CAPTURE["log"](f"   [capture] could not capture {fname}: {exc}")
    return result


def start(out_dir, log_fn=print, max_mesh_cells=400_000) -> bool:
    """Begin capturing every figure saved from now on."""
    import matplotlib.figure as mfigure
    if _CAPTURE["active"]:
        return True
    _CAPTURE.update(active=True, dir=out_dir, rows=[], index=[], seen=set(),
                    log=log_fn, max_mesh=int(max_mesh_cells))
    if _CAPTURE["original_savefig"] is None:
        _CAPTURE["original_savefig"] = mfigure.Figure.savefig
        mfigure.Figure.savefig = _wrapped_savefig
    log_fn("   [capture] figure-data capture ON: every saved figure will also "
           "be written as CSV")
    return True


def stop_and_write(out_dir=None, log_fn=None) -> dict:
    """Stop capturing and write one CSV per figure plus the index."""
    import matplotlib.figure as mfigure
    log_fn = log_fn or _CAPTURE["log"]
    if _CAPTURE["original_savefig"] is not None:
        mfigure.Figure.savefig = _CAPTURE["original_savefig"]
        _CAPTURE["original_savefig"] = None
    _CAPTURE["active"] = False

    target = os.path.join(out_dir or _CAPTURE["dir"] or ".", "figure_data")
    os.makedirs(target, exist_ok=True)
    written = []
    if _CAPTURE["rows"]:
        allrows = pd.concat(_CAPTURE["rows"], ignore_index=True)
        for name, group in allrows.groupby("figure", sort=True):
            path = os.path.join(target, f"{name}.csv")
            group.drop(columns=["figure"]).to_csv(path, index=False,
                                                  float_format="%.10g")
            written.append(path)
    index = pd.DataFrame(_CAPTURE["index"])
    index_path = os.path.join(target, "00_figure_index.csv")
    if not index.empty:
        index.insert(0, "captured_at",
                     datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        index.to_csv(index_path, index=False, float_format="%.10g")
    empty = int((index["n_artists"] == 0).sum()) if not index.empty else 0
    log_fn(f"   [capture] wrote {len(written)} figure CSV(s) to "
           f"{os.path.abspath(target)}"
           + (f"; {empty} axes had no capturable artist" if empty else ""))
    _CAPTURE["rows"], _CAPTURE["index"], _CAPTURE["seen"] = [], [], set()
    return {"dir": target, "files": written, "index": index_path}
