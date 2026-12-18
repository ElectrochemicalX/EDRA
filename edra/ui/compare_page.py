"""Compare page: key numbers, overlays and trends across runs/experiments."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import json
from datetime import datetime

from edra import (compare as CMP, compare_figs as CF, datasets as D, metadata as M, plotting as P,
                    products as PR, runner)
from edra.ui import common as C
from edra.ui.analyse import _show_and_save, pretty

ss = st.session_state
SAVE_DIR = runner.RESULTS_DIR / "_comparisons"
NAMES_FILE = SAVE_DIR / "figure_names.json"


@st.cache_data(show_spinner="Reading key numbers…", max_entries=8)
def _table(paths: tuple, stamps: tuple) -> pd.DataFrame:
    return CMP.table([Path(p) for p in paths])


@st.cache_data(show_spinner="Loading tables…", max_entries=16)
def _one(path: str, key: str, stamp: float):
    return D.load_one(Path(path), key)


def page_compare() -> None:
    C.header("Compare runs", "Put experiments side by side: their key numbers, the same quantity "
                             "overlaid, and how a result depends on a parameter such as ionomer content.")
    runs = C.runs()
    if not runs:
        st.info("No runs yet.", icon=":material/info:")
        return
    latest: dict[str, Path] = {}
    for r in runs:                       # newest first
        latest.setdefault(r.parent.name, r)
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    only_latest = c1.toggle("Latest run per experiment", value=True)
    pool = list(latest.values()) if only_latest else runs
    sel = c2.multiselect("Runs", pool, default=pool[:8], format_func=C.run_label,
                         placeholder="Choose runs to compare")
    if not sel:
        return
    df = _table(tuple(str(r) for r in sel), tuple(C.run_stamp(r) for r in sel))
    t0, t1, t2, t3 = st.tabs(["Figures", "Key numbers", "Overlay", "Number vs parameter"])
    with t0:
        figures(sel, df)
    with t1:
        show = df.drop(columns=["_path"]).rename(columns=CMP.LABELS)
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("FE numbers use the GC points that count in the averages: those without a quality "
                   "flag, unless chosen otherwise for a run (Results → Summary). Experiment details "
                   "(meta: …) come from each experiment's experiment.yaml — fill them in on the "
                   "Data page.")
        st.download_button("Download as CSV", show.to_csv(index=False).encode(), "comparison.csv",
                           icon=":material/download:")
        replicates(df)
    with t2:
        overlay(sel, df)
    with t3:
        trend(df)


def _target(df: pd.DataFrame) -> str:
    """The main product of the selected runs: C2H4 as soon as one is a Cu run."""
    t = df["target"].dropna().astype(str).tolist() if "target" in df else []
    return "C2H4" if "C2H4" in t else "CO"


def replicates(df: pd.DataFrame) -> None:
    """Mean ± SD of runs that share an experiment detail (replicates)."""
    by_opts = ["experiment"] + [c for c in df.columns if c.startswith("meta: ")]
    numeric = [c for c in df.columns if c in CMP.LABELS and pd.to_numeric(df[c], errors="coerce").notna().any()]
    if len(df) < 2 or not numeric:
        return
    st.markdown("**Replicates: mean ± SD**")
    c1, c2 = st.columns([1, 3])
    fmt = lambda c: CMP.LABELS.get(c, c.replace("meta: ", "Experiment · "))
    by = c1.selectbox("Group runs with the same", by_opts, format_func=fmt, key="rep_by",
                      index=next((i for i, c in enumerate(by_opts) if c == "meta: sample_id"), 0))
    t = _target(df)
    want = [c for c in (f"FE_{t}_mean", f"FE_{t}_max", "FE_total_mean", "C2_C1_ratio_mean",
                        "E_mean_V", f"EE_{t}_mean", "CO2_per_e_flow", "HFR_mOhm_mean") if c in numeric]
    cols = c2.multiselect("Numbers", numeric, default=want or numeric[:3], format_func=fmt, key="rep_cols")
    if not cols:
        return
    g = CMP.grouped(df, by, cols)
    g = g.rename(columns={by: fmt(by), **{c: fmt(c) for c in cols},
                          **{f"{c} ± SD": f"± SD ({fmt(c)})" for c in cols}})
    st.dataframe(g.round(3), hide_index=True, width="stretch")
    st.caption("SD is the standard deviation between runs (blank for a single run). Untick "
               "“Latest run per experiment” above to include repeated analyses of one experiment.")
    st.download_button("Download the replicate table", g.to_csv(index=False).encode(),
                       "replicates.csv", icon=":material/download:", key="rep_dl")


def overlay(sel: list[Path], df: pd.DataFrame) -> None:
    keys: dict[str, str] = {}
    for r in sel:
        for k, lab in D.available(r):
            keys.setdefault(k, lab)
    if not keys:
        st.info("The selected runs have no tables in common.")
        return
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(border=True):
            k = st.selectbox("Data", list(keys), format_func=keys.get, key="cmp_ds",
                             index=list(keys).index("fe") if "fe" in keys else 0)
            loaded = {r: _one(str(r), k, C.run_stamp(r)) for r in sel}
            loaded = {r: d for r, d in loaded.items() if d is not None}
            if not loaded:
                st.warning("None of the selected runs has this table.")
                return
            cols = sorted(set.intersection(*[set(d.numeric) for d in loaded.values()]),
                          key=lambda c: (c not in (D.T_H, D.T_ABS), c))
            x = st.selectbox("X axis", cols, format_func=pretty, key=f"cmp_x_{k}")
            ys = [c for c in cols if c not in (x, D.T_ABS, D.T_H)]
            fe_t = f"FE_{_target(df)}"
            y = st.selectbox("Y axis", ys, format_func=pretty, key=f"cmp_y_{k}",
                             index=ys.index(fe_t) if fe_t in ys else 0)
            style = st.selectbox("Style", ["Markers", "Lines", "Lines + markers"], key="cmp_style")
            meta_cols = [c for c in df.columns if c.startswith("meta: ")]
            colour = st.selectbox("Colour by", ["run"] + meta_cols, key="cmp_colour",
                                  help="Colour by an experiment detail, e.g. ionomer content.")
            xlog = st.toggle("Log X", value=x == "freq_Hz", key="cmp_xlog")
    mode = {"Markers": "markers", "Lines": "lines", "Lines + markers": "lines+markers"}[style]
    spec = P.PlotSpec(xlabel=pretty(x), ylabel=pretty(y), xlog=xlog,
                      title=f"{pretty(y)} — {len(loaded)} runs")
    order = list(loaded)
    if colour != "run":
        vals = df.set_index("_path")[colour].reindex([str(r) for r in order])
        num = pd.to_numeric(vals, errors="coerce")
        order = [r for _, r in sorted(zip(num.fillna(np.inf), order), key=lambda t: t[0])]
    cols_ = P._group_colors(len(order)) if colour != "run" else P.PALETTE
    for i, r in enumerate(order):
        d = loaded[r].df[[x, y]].dropna()
        label = C.run_label(r)
        if colour != "run":
            label = f"{df.set_index('_path').at[str(r), colour]} · {r.parent.name}"
        spec.traces.append(P.Trace(d[x].tolist(), d[y].tolist(), label, mode,
                                   cols_[i % len(cols_)]))
    with right:
        _show_and_save(sel[0], spec, default_name=f"compare_{k}_{y}"[:60],
                       recipe=dict(kind="compare", dataset=k, x=x, y=y,
                                   runs=[str(r) for r in sel]), save_dir=SAVE_DIR, key="cmpov")


def trend(df: pd.DataFrame) -> None:
    numeric = [c for c in df.columns if c not in ("_path",) and
               pd.to_numeric(df[c], errors="coerce").notna().any()]
    params = [c for c in numeric if c.startswith("meta: ")] + [c for c in numeric if not c.startswith("meta: ")]
    if len(df) < 2 or not params:
        st.info("Choose at least two runs. Fill in experiment details (Data page) to plot results "
                "against parameters such as ionomer content or temperature.")
        return
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(border=True):
            fmt = lambda c: CMP.LABELS.get(c, c.replace("meta: ", "Experiment · "))
            xi = next((i for i, c in enumerate(params) if c.startswith("meta: ")), 0)
            x = st.selectbox("X: parameter", params, index=xi, format_func=fmt, key="tr_x")
            ys = [c for c in numeric if c != x and not c.startswith("meta: ")]
            fe_t = f"FE_{_target(df)}_mean"
            y = st.selectbox("Y: result", ys, format_func=fmt, key="tr_y",
                             index=ys.index(fe_t) if fe_t in ys else 0)
            fit = st.toggle("Straight-line fit", value=False, key="tr_fit")
    d = df[[x, y, "experiment"]].copy()
    d[x], d[y] = pd.to_numeric(d[x], errors="coerce"), pd.to_numeric(d[y], errors="coerce")
    d = d.dropna()
    if d.empty:
        st.info("No run has both values.")
        return
    spec = P.PlotSpec(xlabel=fmt(x), ylabel=fmt(y), title=f"{fmt(y)} vs {fmt(x)}")
    spec.traces.append(P.Trace(d[x].tolist(), d[y].tolist(), "runs", "markers", P.PALETTE[0]))
    if fit and len(d) >= 2:
        a, b = np.polyfit(d[x], d[y], 1)
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        spec.traces.append(P.Trace(xs.tolist(), (a * xs + b).tolist(), f"fit: slope {a:.3g}",
                                   "lines", P.PALETTE[1], dash="dash"))
    with right:
        st.dataframe(d.rename(columns={x: fmt(x), y: fmt(y)}), hide_index=True, width="stretch",
                     height=min(250, 40 + 35 * len(d)))
        _show_and_save(Path(df["_path"].iloc[0]), spec, default_name=f"trend_{y}_vs_{x}".replace("meta: ", "")[:60],
                       recipe=dict(kind="trend", x=x, y=y), save_dir=SAVE_DIR, key="cmptr")


# ═════════════════════════════════════════════════════════════════
#  Figures: product distribution, selectivity, stability across runs
# ═════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False, max_entries=64)
def _points(path: str, stamp: float):
    return CF.points(Path(path))


@st.cache_data(show_spinner="Drawing…", max_entries=24)
def _draw(spec_json: str, stamps: tuple, dpi: int) -> dict:
    """Preview, the three file formats and the numbers of one figure."""
    spec = json.loads(spec_json)
    fig, tab = CF.build(spec, loader=lambda p: _points(str(p), C.run_stamp(Path(p))))
    try:
        return dict(preview=CF.render(fig, "png", 170), png=CF.render(fig, "png", dpi),
                    svg=CF.render(fig, "svg"), pdf=CF.render(fig, "pdf"), table=tab)
    finally:
        CF.close(fig)


def _saved_names() -> dict:
    try:
        return json.loads(NAMES_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _names_editor(sel: list[Path], pts: dict) -> pd.DataFrame:
    """Label and replicate group of each run; edits are kept for next time."""
    saved = _saved_names()
    rows = []
    for r in sel:
        key = f"{r.parent.name}/{r.name}"
        label, group = CF.default_names(r, pts.get(r))
        keep = saved.get(key, {})
        rows.append({"Show": True, "Order": 0, "Run": C.run_label(r), "Label": keep.get("label") or label,
                     "Group": keep.get("group") or (CF.group_of(keep["label"]) if keep.get("label") else group),
                     "_key": key, "_path": str(r), "_label0": label, "_group0": group,
                     "_order": keep.get("order")})
    base = pd.DataFrame(rows)
    # default order: by name, so replicates sit next to each other
    rank = base["Label"].str.lower().rank(method="first").astype(int)
    base["Order"] = [int(o) if isinstance(o, (int, float)) and o == o else int(r)
                     for o, r in zip(base["_order"], rank)]
    base = base.sort_values("Order", kind="stable").reset_index(drop=True)
    rank0 = dict(zip(base["_key"], base["Label"].str.lower().rank(method="first").astype(int)))
    with st.expander("Names, replicate groups and which runs to show", icon=":material/label:"):
        st.caption("The label is the name in the legend. Runs with the same group are replicates: "
                   "choose “one bar per replicate group” to draw their mean ± SD. Order: the "
                   "runs are drawn from the smallest number to the largest, and take their "
                   "colours in that order.")
        ed = st.data_editor(base.drop(columns=["_key", "_path", "_label0", "_group0", "_order"]),
                            hide_index=True, width="stretch", disabled=["Run"],
                            key="cf_names_" + str(abs(hash(tuple(base["_key"])))),
                            column_config={"Show": st.column_config.CheckboxColumn(width="small"),
                                           "Order": st.column_config.NumberColumn(width="small", step=1),
                                           "Label": st.column_config.TextColumn(required=True),
                                           "Group": st.column_config.TextColumn(required=True)})
    out = base.copy()
    out[["Show", "Order", "Label", "Group"]] = ed[["Show", "Order", "Label", "Group"]].values
    new = dict(saved)
    for _, row in out.iterrows():
        custom = {}
        if row["Label"] != row["_label0"]:
            custom["label"] = row["Label"]
        if row["Group"] != CF.group_of(row["Label"]):
            custom["group"] = row["Group"]
        if pd.notna(row["Order"]) and int(row["Order"]) != rank0[row["_key"]]:
            custom["order"] = int(row["Order"])
        if custom:
            new[row["_key"]] = custom
        else:
            new.pop(row["_key"], None)
    if new != saved:
        try:
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            NAMES_FILE.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    out["Order"] = pd.to_numeric(out["Order"], errors="coerce").fillna(1e9)
    return out[out["Show"].astype(bool)].sort_values("Order", kind="stable")


def figures(sel: list[Path], df: pd.DataFrame) -> None:
    pts = {r: _points(str(r), C.run_stamp(r)) for r in sel}
    missing = [r for r, d in pts.items() if d is None or d.empty]
    have = [r for r in sel if r not in missing]
    if not have:
        st.info("None of the chosen runs has Faradaic-efficiency points.", icon=":material/info:")
        return
    if missing:
        st.caption("No FE points, left out: " + ", ".join(C.run_label(r) for r in missing))
    names = _names_editor(have, pts)
    if names.empty:
        st.info("Tick at least one run under “Names, replicate groups and which runs to show”.")
        return
    runs = CF.load_runs([dict(path=p, label=l, group=g) for p, l, g in
                         zip(names["_path"], names["Label"], names["Group"])],
                        loader=lambda p: pts[Path(p)])
    cols_all = CF.available(runs)            # table columns and, with liquids entered, run-level numbers
    products = PR.present(cols_all)
    liquids = sorted((c for c in cols_all if c.startswith("FE_liq_") and c not in PR.LIQUID_GROUP_COLORS),
                     key=lambda c: list(PR.LIQUIDS).index(c[7:]) if c[7:] in PR.LIQUIDS else 99)
    target = PR.target_of(cols_all)
    lv = CF.levels(runs)
    many_levels = any(r.df["level"].nunique() > 1 for r in runs)

    # ── one row of choices for the whole figure ──
    c1, c2, c3, c4 = st.columns([1.5, 1.4, 1.2, 1.3], vertical_alignment="bottom")
    kinds = [k for k in CF.KINDS if k != "vs_current" or many_levels]
    kind = c1.selectbox("Figure", kinds, format_func=CF.KINDS.get, key="cf_kind")
    opts = [None] + lv["level"].tolist()
    info = {r["level"]: f"{r['level']:g} mA cm⁻²  ·  {int(r['n_runs'])} run(s), {int(r['n_points'])} points"
            for _, r in lv.iterrows()}
    shared = lv[lv["n_runs"] == len(runs)]
    start = opts.index(shared["level"].iloc[0]) if len(shared) else 0
    level = None
    if kind != "vs_current":
        level = c2.selectbox("Current density", opts, index=start, key=f"cf_level_{len(opts)}_{start}",
                             format_func=lambda v: "All current densities" if v is None else info[v],
                             help="Only GC points taken at this current density are used. The "
                                  "set-point is the measured current density rounded to the nearest "
                                  "5 mA cm⁻².")
    groups = names["Group"].nunique() < len(names)
    by = "run"
    if kind in ("product_bars", "product_split", "metric_bars"):
        by = c3.selectbox("One bar per", ["run", "group"], key="cf_by",
                          format_func={"run": "run", "group": "replicate group (mean ± SD)"}.get,
                          help="Replicate groups are set under “Names, replicate groups…”. The bar "
                               "is the mean of the runs of a group, the line is the standard "
                               "deviation between them, and each run is a dot."
                               + ("" if groups else " No two of the chosen runs share a group yet."))
    size_name = c4.selectbox("Size", list(CF.SIZES), key="cf_size",
                             index=1 if kind in ("product_bars", "product_split") else 1)
    w, h, base = CF.SIZES[size_name]

    left, right = st.columns([1, 2.6], gap="large")
    with left:
        with st.container(border=True):
            spec = dict(kind=kind, by=by, level=level,
                        runs=[dict(path=r.key, label=r.label, group=r.group) for r in runs])
            fe_cols = [f"FE_{k}" for k in products]
            lab = lambda c: CF.quantity_label(c) if c[:3] in ("FE_",) and c[3:] in PR.PRODUCTS else \
                (CF.METRICS.get(c, (pretty(c), ""))[0])
            if kind == "product_bars":
                what = st.radio("Show", ["Faradaic efficiency", "Partial current density"],
                                horizontal=True, key="cf_what")
                pool = fe_cols + liquids if what.startswith("Faradaic") else \
                    [f"j_{k}_mA_cm2" for k in products if f"j_{k}_mA_cm2" in cols_all]
                spec["quantities"] = st.multiselect(
                    "Products", pool, default=pool, key=f"cf_q_{what}_{len(liquids)}",
                    format_func=CF.quantity_label,
                    help="Liquid products (entered on the Data page) are run averages: they have "
                         "an average but no peak." if liquids else None)
                panels = st.multiselect("Panels", ["mean", "max"], default=["mean", "max"], key="cf_panels",
                                        format_func={"mean": "Average", "max": "Peak"}.get,
                                        help="Average: mean of the points. Peak: the highest single "
                                             "point, for each product on its own.")
                spec["panels"] = [p for p in ("mean", "max") if p in panels]
            elif kind == "product_split":
                order = ([c for c in PR.SPLIT_ORDER if c in cols_all] if liquids
                         else [f"FE_{k}" for k in PR.headline_order(cols_all)])
                spec["quantities"] = st.multiselect("Products, in the order they are stacked", order,
                                                    default=order, key=f"cf_q_split_{len(order)}",
                                                    format_func=CF.quantity_label)
            elif kind == "metric_bars":
                pool = [c for c in CF.METRICS if c in cols_all and (
                    c in CF.RUN_LEVEL or
                    any(pd.to_numeric(r.df[c], errors="coerce").notna().any() for r in runs if c in r.df))]
                want = (["C2_C1_ratio", "S_C2H4_pct", "FE_CO2RR", f"j_{target}_mA_cm2", "E_cell_V",
                         f"EE_{target}_pct"] if target != "CO" else
                        ["FE_total", f"j_{target}_mA_cm2", "E_cell_V", f"EE_{target}_pct",
                         f"SEC_{target}_kWh_kg"])
                if liquids:                # with liquids entered: the full C2+ numbers first
                    want = ["FE_C2plus", "C2plus_C1_ratio", "FE_total_all"] + want[2:5]
                spec["quantities"] = st.multiselect("Numbers", pool, default=[c for c in want if c in pool],
                                                    key=f"cf_q_metric_{target}_{len(liquids)}", format_func=lab)
                spec["stat"] = st.radio("Of each run", ["mean", "max"], horizontal=True, key="cf_stat",
                                        format_func={"mean": "Average", "max": "Peak"}.get)
                h = max(h, 2.2 * int(np.ceil(max(len(spec["quantities"]), 1) / 3)) + 0.9)
            else:
                spec["quantities"] = st.multiselect("Products", fe_cols, default=fe_cols, key="cf_q_line",
                                                    format_func=CF.quantity_label)
                n = max(len(spec["quantities"]), 1)
                h = max(h, 2.1 * int(np.ceil(n / (2 if n == 4 else 3))) + 0.9)
            if kind in ("product_bars", "product_split", "metric_bars"):
                spec["value_labels"] = st.toggle("Numbers on the bars", value=True, key="cf_labels")
            if kind in ("product_bars", "metric_bars"):
                spec["error_bars"] = st.toggle(
                    "Error bars", value=by == "group", key=f"cf_err_{by}",
                    help="One bar per run: ± the standard deviation of its GC points. One bar per "
                         "replicate group: ± the standard deviation between its runs.")
            spec["include_flagged"] = st.toggle(
                "Include flagged points", value=False, key="cf_flagged",
                help="Off: only the GC points that count in the averages, as everywhere else in the app. "
                     "Flagged points are, for example, the first minutes after a current step and "
                     "injections made after the current was switched off.")
            tmax = float(max(r.df["t_h"].max() for r in runs))
            if tmax > 0:
                step = 0.05 if tmax < 5 else 0.5
                top = float(np.ceil(tmax / step) * step)
                win = st.slider("Time window (h since the start)", 0.0, top, (0.0, top), step=step,
                                key=f"cf_win_{top}")
                spec["window"] = list(win) if (win[0] > 0 or win[1] < top) else None
            spec["size"] = [w, h, base]
            dpi = st.select_slider("PNG resolution (dpi)", [150, 300, 600], value=300, key="cf_dpi")

    with right:
        if not spec.get("quantities"):
            st.info("Choose at least one product or number.")
            return
        if kind == "product_bars" and not spec["panels"]:
            st.info("Choose at least one panel: Average, Peak or both.")
            return
        try:
            out = _draw(json.dumps(spec, sort_keys=True), tuple(C.run_stamp(Path(r.key)) for r in runs), int(dpi))
        except CF.FigureError as e:
            st.warning(str(e), icon=":material/warning:")
            return
        st.image(out["preview"], width="stretch")
        used = CF.stats(runs, spec["quantities"][:1], level=level, window=tuple(spec["window"]) if spec.get("window") else None,
                        include_flagged=spec["include_flagged"])
        st.caption("GC points used: " + ", ".join(f"{l} {n}" for l, n in zip(used["label"], used["n"]))
                   + ("." if spec["include_flagged"] else " (points with a quality flag are left out)."))
        name = st.text_input("File name", value=_default_name(kind, level), key=f"cf_name_{kind}_{level}")
        safe = "".join(ch if ch.isalnum() or ch in "-_ ." else "_" for ch in name).strip() or "comparison"
        b = st.columns(5)
        b[0].download_button("PNG", out["png"], f"{safe}.png", "image/png", icon=":material/download:",
                             width="stretch", key="cf_dl_png")
        b[1].download_button("SVG", out["svg"], f"{safe}.svg", "image/svg+xml", icon=":material/download:",
                             width="stretch", key="cf_dl_svg")
        b[2].download_button("PDF", out["pdf"], f"{safe}.pdf", "application/pdf", icon=":material/download:",
                             width="stretch", key="cf_dl_pdf")
        csv = out["table"].to_csv(index=False).encode("utf-8")
        b[3].download_button("CSV", csv, f"{safe}.csv", "text/csv", icon=":material/table:",
                             width="stretch", key="cf_dl_csv")
        if b[4].button("Save all", icon=":material/save:", width="stretch", key="cf_save",
                       help="PNG, SVG, PDF, the numbers and the description of this figure, into "
                            "results/_comparisons."):
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            for ext in ("png", "svg", "pdf"):
                (SAVE_DIR / f"{safe}.{ext}").write_bytes(out[ext])
            (SAVE_DIR / f"{safe}.csv").write_bytes(csv)
            (SAVE_DIR / f"{safe}.json").write_text(json.dumps(
                dict(figure=spec, dpi=int(dpi), saved=datetime.now().isoformat(timespec="seconds")),
                indent=2, ensure_ascii=False), encoding="utf-8")
            st.success(f"Saved as {SAVE_DIR / safe}.png, .svg, .pdf, .csv and .json")
        with st.expander("The numbers in this figure", icon=":material/table:"):
            st.dataframe(out["table"].round(3), hide_index=True, width="stretch")
            if kind in ("product_bars", "product_split", "metric_bars"):
                st.caption("mean and max: average and highest value of the points used. err: standard "
                           "deviation of the points of a run, or between the runs of a group. "
                           "max_err: standard deviation of the peaks of the runs of a group.")


def _default_name(kind: str, level) -> str:
    part = {"product_bars": "FE_average_peak", "product_split": "product_split", "over_time": "FE_over_time",
            "metric_bars": "key_numbers", "vs_current": "FE_vs_current_density"}[kind]
    return f"{part}_{level:g}mAcm2" if level is not None and kind != "vs_current" else part
