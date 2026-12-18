"""Results -> Publication figures: journal-size figures of a long hold (edra/paper.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from edra import cell_diagram as CD, natstyle as NS, paper as PP
from edra.ui import common as C

LABELS_FILE = "paper_diagram.json"          # beside the runs of an experiment: the labels of its cell diagram
TWO_LINES = {"feed", "gc", "anolyte", "pump", "potentiostat", "reference"}


@st.cache_resource(show_spinner="Reading the spectra…", max_entries=6)
def _hold(run: str, stamp: float, lag: float | None, prominence: float):
    return PP.load(Path(run), gc_lag_min=lag, prominence=prominence)


@st.cache_data(show_spinner=False, max_entries=6)
def _run_labels(run: str, stamp: float) -> dict:
    return PP.diagram_labels(_hold(run, stamp, None, 2.0))


@st.cache_data(show_spinner="Drawing…", max_entries=24)
def _draw(run: str, stamp: float, lag: float | None, prominence: float, kind: str, opts_json: str, dpi: int) -> dict:
    h = _hold(run, stamp, lag, prominence)
    fig = PP.build(h, kind, **json.loads(opts_json))
    try:
        import matplotlib.pyplot as plt
        out = dict(preview=NS.render(fig, "png", 220), png=NS.render(fig, "png", dpi), pdf=NS.render(fig, "pdf"),
                   svg=NS.render(fig, "svg"), check=NS.check(fig), states=getattr(fig, "_co2_states", None),
                   means=getattr(fig, "_co2_means", None), axes=PP.axes_of(fig, kind))
    finally:
        plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────
#  axes
# ─────────────────────────────────────────────────────────────────
def _number(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if pd.notna(x) else None


def limits_from_state(kind: str, key: str) -> dict:
    """The limits typed into the axes table, read from its state before the
    figure is drawn: {axis: [from, to]} with None for an empty cell."""
    edits = (st.session_state.get(key) or {}).get("edited_rows", {})
    out = {}
    for i, (ax, _) in enumerate(PP.AXES[kind]):
        row = edits.get(i) or edits.get(str(i)) or {}
        lo, hi = _number(row.get("From")), _number(row.get("To"))
        if lo is not None or hi is not None:
            out[ax] = [lo, hi]
    return out


def _fmt(x: float) -> str:
    return f"{x:.4g}".replace("-", "−")


def axes_editor(kind: str, key: str, drawn: list[dict] | None) -> None:
    """The table the limits are typed into, with the limits now in use beside it."""
    names = [name for _, name in PP.AXES[kind]]
    with st.expander("Axes", expanded=True, icon=":material/straighten:"):
        st.caption("Type a number to set where an axis starts or ends. A cell that shows None is automatic; "
                   "empty a cell to make it automatic again. Example: Time from 30 to 37 shows seven hours.")
        left, right = st.columns([1.55, 1])
        with left:
            st.data_editor(pd.DataFrame({"Axis": names, "From": [None] * len(names), "To": [None] * len(names)}),
                           key=key, hide_index=True, width="stretch", num_rows="fixed",
                           column_config={"Axis": st.column_config.TextColumn(disabled=True, width="medium"),
                                          "From": st.column_config.NumberColumn(format="%g", width="small"),
                                          "To": st.column_config.NumberColumn(format="%g", width="small")})
        with right:
            if drawn:
                now = ["not in this figure" if a["used"] is None else f"{_fmt(a['used'][0])} to {_fmt(a['used'][1])}"
                       for a in drawn]
                st.dataframe(pd.DataFrame({"In use now": now}), hide_index=True, width="stretch")
            else:
                st.caption("The limits in use are listed here once the figure is drawn.")


# ─────────────────────────────────────────────────────────────────
#  labels of the cell diagram
# ─────────────────────────────────────────────────────────────────
def _saved(run: Path) -> dict:
    p = run.parent / LABELS_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _fill(run: Path, labels: dict) -> None:
    for k in CD.KEYS:
        st.session_state[f"pf_lab_{run}_{k}"] = labels[k]


def diagram_editor(run: Path, stamp: float) -> tuple[dict, bool]:
    """Inputs for the words on the cell diagram. They start from what was
    saved for this experiment, else from what the run knows."""
    own = _run_labels(str(run), stamp)
    saved = _saved(run)
    start = CD.clean(saved.get("labels"), own)
    with st.expander("Labels of the diagram", icon=":material/edit_note:"):
        st.caption("Filled in from this run where it knows them (catalyst, area, CO₂ feed, GC interval, anolyte, "
                   "current density, frequency range). Type plainly: KHCO3, cm2 and mA cm-2 are set with sub- "
                   "and superscripts. A new line here is a new line on the figure.")
        labels = {}
        for k, name, _ in CD.FIELDS:
            key = f"pf_lab_{run}_{k}"
            if key not in st.session_state:                 # the buttons below write to these keys
                st.session_state[key] = start[k]
            labels[k] = (st.text_area(name, height=68, key=key) if k in TWO_LINES
                         else st.text_input(name, key=key))
        reference = st.checkbox("Draw the reference electrode", bool(saved.get("reference", True)),
                                key=f"pf_ref_{run}",
                                help="The reference strip in the membrane, its electrode and the dashed lead.")
        st.button("Labels from this run", on_click=_fill, args=(run, own), width="stretch",
                  key=f"pf_lab_own_{run}", help="Back to the labels taken from the data of this run.")
        st.button("Example labels", on_click=_fill, args=(run, CD.MANUSCRIPT), width="stretch",
                  key=f"pf_lab_ms_{run}", help="An example set of labels (Ag cathode, 5 cm², 50 mM KHCO₃).")
        if st.button("Save for this experiment", icon=":material/save:", width="stretch", key=f"pf_lab_save_{run}",
                     help="Kept beside the runs of this experiment and used for every run of it."):
            try:
                (run.parent / LABELS_FILE).write_text(
                    json.dumps(dict(labels=labels, reference=bool(reference)), indent=2, ensure_ascii=False),
                    encoding="utf-8")
                st.toast("Labels saved for this experiment.", icon=":material/check:")
            except OSError as e:
                st.warning(f"The labels could not be saved: {e}")
    return labels, bool(reference)


# ─────────────────────────────────────────────────────────────────
#  the tab
# ─────────────────────────────────────────────────────────────────
def paper_tab(run: Path) -> None:
    stamp = C.run_stamp(run)
    try:
        base = _hold(str(run), stamp, None, 2.0)
    except PP.PaperError as e:
        if "drt" in C.parts_left_out(run):
            st.info("The DRT was left out of this run (a custom run), and these figures are drawn from it. "
                    "Tick DRT under What to analyse on the Run page and run again.", icon=":material/info:")
        else:
            st.info(str(e) + " They need a hold with repeated impedance sweeps (GEIS loops).",
                    icon=":material/info:")
        return
    st.caption("Figures of the hold at journal size (183 mm wide, text 5.5–7 pt, embedded fonts), ready for a "
               "manuscript and drawn from the tables of this run, with limits and spectra taken from the data. "
               "Every axis can be set under the figure.")
    c1, c2, c3 = st.columns([2.2, 1, 1], vertical_alignment="bottom")
    kind = c1.selectbox("Figure", list(PP.KINDS), format_func=PP.KINDS.get, key="pf_kind")
    lag = c2.number_input("GC lag (min)", 0.0, 120.0, float(base.gc_lag_min), step=0.5, key=f"pf_lag_{run}",
                          help="Gas transit time from the cell to the GC, taken off the injection times so "
                               "that FE and impedance share one clock. Starts at the GC_DELAY_MIN of this run; "
                               "changing it here moves the FE in these figures only.")
    prom = c3.number_input("Transition: H₂ FE rise (pp)", 0.5, 50.0, 2.0, step=0.5, key="pf_prom",
                           help="An excursion of the H₂ FE counts as a transition when its maximum stands out "
                                "by at least this many percentage points.")
    h = _hold(str(run), stamp, float(lag), float(prom))
    opts: dict = {}
    axes_key = f"pf_axes_{run}_{kind}"
    left, right = st.columns([1, 3.2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(f"**{len(h.ev)} transition(s)** in {len(h.drt)} spectra")
            if len(h.ev):
                st.dataframe(h.ev.rename(columns={"n": "No.", "t_on": "onset (h)", "t_pk": "peak (h)",
                                                  "t_end": "end (h)", "H2_base": "H₂ before (%)",
                                                  "H2_pk": "H₂ peak (%)"}).round(2),
                             hide_index=True, width="stretch", height=min(220, 40 + 35 * len(h.ev)))
            if kind in ("states", "cell"):
                if h.ev.empty:
                    st.warning("No transition was found: lower the H₂ FE rise above.")
                    return
                ns_ = [int(n) for n in h.ev["n"]]
                n = st.selectbox("Transition", ns_, index=int(h.ev["H2_pk"].to_numpy().argmax()), key=f"pf_n_{run}")
                opts["transition"] = int(n)
                axes_key += f"_{n}"                          # another transition, another time axis
                try:
                    auto = PP.pick_states(h, int(n))
                except PP.PaperError as e:
                    st.warning(str(e))
                    return
                with st.expander("Choose the four spectra"):
                    st.caption("Scan numbers as in the DRT tables. Chosen automatically from the H₂ FE at each "
                               "scan: I, the lowest before the onset; II, half-way up; III, at the top, the "
                               "scan where the voltage has moved furthest; IV, the first scan at which it is "
                               "down again. The choice follows the GC lag above: scans are often no further "
                               "apart than the lag.")
                    loops = {}
                    lo, hi = int(h.drt["loop"].min()), int(h.drt["loop"].max())
                    for name in ("I", "II", "III", "IV"):
                        loops[name] = int(st.number_input(f"{name}, {NS.STATE_NAMES[name]}", lo, hi, auto[name],
                                                          key=f"pf_loop_{run}_{n}_{name}"))
                    if loops != auto:
                        opts["loops"] = loops
            if kind == "cell":
                opts["labels"], opts["reference"] = diagram_editor(run, stamp)
            if kind == "phase":
                labs = [w[0] for w in h.windows]
                opts["x"] = st.selectbox("Horizontal: window", labs, index=0, key="pf_x")
                opts["y"] = st.selectbox("Vertical: window", labs, index=min(2, len(labs) - 1), key="pf_y")
            dpi = st.select_slider("PNG resolution (dpi)", [300, 600, 1000], value=600, key="pf_dpi")
    limits = limits_from_state(kind, axes_key)
    if limits:
        opts["limits"] = limits
    with right:
        try:
            out = _draw(str(run), stamp, float(lag), float(prom), kind, json.dumps(opts, sort_keys=True), int(dpi))
        except PP.PaperError as e:
            st.warning(str(e), icon=":material/warning:")
            axes_editor(kind, axes_key, None)
            return
        st.image(out["preview"], width="stretch")
        ck = out["check"]
        st.caption(f"{ck['width_mm']:.0f} × {ck['height_mm']:.0f} mm, text {ck['text_min']:g}–{ck['text_max']:g} pt, "
                   f"lines {ck['line_min']:.2g}–{ck['line_max']:.2g} pt, {ck['font']}."
                   + (" Taller than the 170 mm a journal page usually allows." if ck["too_tall"] else ""))
        st.markdown(f"<div class='subtle'>{PP.NOTES[kind]}</div>", unsafe_allow_html=True)
        if out.get("states"):
            s = out["states"]
            st.caption("Spectra shown: " + ", ".join(f"{k} = scan {v} ({s['times'][k]:.1f} h)"
                                                     for k, v in s["loops"].items()) + ".")
        if out.get("means"):
            m = out["means"]
            st.caption(f"{m['n_CO']} CO-selective and {m['n_HER']} HER-selective scans; lobe areas "
                       f"{m['lobe_pos']:+.2f} and {m['lobe_neg']:+.2f} Ω cm².")
        name = f"{run.parent.name}_{kind}".replace(" ", "_")
        b = st.columns(4)
        b[0].download_button("PNG", out["png"], f"{name}.png", "image/png", icon=":material/download:",
                             width="stretch", key="pf_png")
        b[1].download_button("PDF", out["pdf"], f"{name}.pdf", "application/pdf", icon=":material/download:",
                             width="stretch", key="pf_pdf")
        b[2].download_button("SVG", out["svg"], f"{name}.svg", "image/svg+xml", icon=":material/download:",
                             width="stretch", key="pf_svg")
        b[3].download_button("Numbers (CSV)", PP.table(h).to_csv(index=False).encode("utf-8"),
                             f"{run.parent.name}_per_spectrum.csv", "text/csv", icon=":material/table:",
                             width="stretch", key="pf_csv",
                             help="Per spectrum: time, R∞, the resistance of each window, their sum, cell "
                                  "voltage and FE (Ω cm², V, %).")
        axes_editor(kind, axes_key, out["axes"])
