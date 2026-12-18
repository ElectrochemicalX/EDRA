"""Analyse pages: Results and Explore (figures on demand)."""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from edra import config, datasets as D, plotting as P, products as PR, runner
from edra.ui import common as C
from edra.util import as_text, in_average
from edra.ui.workflow import PAGES, summary_cards

ss = st.session_state

PRETTY = {
    D.T_H: "Time since start of electrolysis (h)", D.T_ABS: "Time",
    "FE_CO": "FE CO (%)", "FE_H2": "FE H₂ (%)", "FE_total": "FE total (%)",
    "FE_unaccounted": "FE unaccounted (%)", "FE_CH4": "FE CH₄ (%)", "FE_C2H4": "FE C₂H₄ (%)",
    "I_mA": "I (mA)", "adm_sccm": "Outlet flow (sccm)", "E_V": "E (V)", "j_mA_cm2": "j (mA cm⁻²)",
    "freq_Hz": "Frequency (Hz)", "gamma_Ohm": "γ (Ω)", "Re_Z_Ohm": "Re Z (Ω)",
    "minus_Im_Z_Ohm": "−Im Z (Ω)", "Z_mod_Ohm": "|Z| (Ω)", "phase_deg": "Phase (°)",
    "HFR_mOhm": "HFR (mΩ)", "R_inf": "R∞ (Ω)", "R_tot": "R total (Ω)", "Rs_Ohm": "R_s (Ω)",
    "Rpol_Ohm": "R_pol (Ω)", "E_mean": "E mean (V)", "E_irfree_V": "E iR-free (V)",
    "E_cell_V": "Cell voltage (V)", "EE_total_pct": "Energy efficiency, all products (%)",
    **PR.DERIVED_LABELS,
}
for _k, _p in PR.PRODUCTS.items():
    PRETTY.update({f"FE_{_k}": f"FE {_p.name} (%)", f"j_{_k}_mA_cm2": f"j {_p.name} (mA cm⁻²)",
                   f"EE_{_k}_pct": f"Energy efficiency to {_p.name} (%)",
                   f"SEC_{_k}_kWh_kg": f"Energy per kg {_p.name} (kWh kg⁻¹)",
                   f"u_FE_{_k}": f"± FE {_p.name} (pp)", f"y_{_k}": f"y {_p.name} (mole fraction)"})
WB_DESC = {
    "0_Index": "Start here: run information, links to the other workbooks, input checksums.",
    "1_FE_and_gas": "Faradaic efficiency with live formulas — change a setting and it recalculates.",
    "2_EIS_and_ECM": "Impedance points, per-cycle results, ECM fits, Nyquist viewer.",
    "3_DRT": "DRT spectra, live band resistances, peaks, DRT viewer.",
    "4_Start_and_end": "Bookend CVA, OCV and PEIS, double-layer capacitance.",
    "HalfCell": "Half-cell workbook: all data and every result as live formulas.",
}


def pretty(col: str) -> str:
    return PRETTY.get(col, col)


def _ylabel(ys: list[str]) -> str:
    if len(ys) == 1:
        return pretty(ys[0])
    if all(y.startswith("FE_") for y in ys):
        return "Faradaic efficiency (%)"
    return ", ".join(pretty(y) for y in ys)


def need_run() -> Path | None:
    run = C.current_run()
    if run is None:
        st.info("No results yet. They appear here after the first run.", icon=":material/info:")
        st.page_link(PAGES["Run"], label="Go to step 3 · Run", icon=":material/play_circle:")
    return run


# ═════════════════════════════════════════════════════════════════
#  Results
# ═════════════════════════════════════════════════════════════════
@st.dialog("Figure", width="large")
def show_figure(path: str) -> None:
    p = Path(path)
    st.image(C.preview(path, p.stat().st_mtime, 1800)[0], width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Download PNG", p.read_bytes(), file_name=p.name, icon=":material/download:",
                       width="stretch", on_click="ignore")          # the figure stays open
    cap = p.parent / "figure_data" / f"{p.stem}.csv"
    if not cap.is_file():
        st.caption("The numbers behind this figure were not saved with this run (Settings → Figures "
                   "and output → CAPTURE_FIGURE_DATA).")
        return
    if c2.button("Redraw in Explore (change ranges, style, size)", icon=":material/tune:", width="stretch"):
        ss.explore_mode = "Redraw a figure"
        ss.explore_fig = p.stem
        st.switch_page(PAGES["Explore"])
    # the numbers that were plotted; the Excel file is only made when it is asked for
    from edra import figure_export
    d1, d2 = st.columns(2)
    d1.download_button("Data as Excel (a sheet per panel, a column pair per curve)",
                       lambda: figure_export.workbook(cap), file_name=f"{p.stem}_data.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       icon=":material/table:", width="stretch", on_click="ignore",
                       help="For Origin or Excel: each curve has its x and y side by side, named by "
                            "its legend entry. Large figures take a few seconds.")
    d2.download_button("Data as CSV (one long table)", cap.read_bytes(), file_name=f"{p.stem}_data.csv",
                       mime="text/csv", icon=":material/table_rows:", width="stretch", on_click="ignore",
                       help="Every plotted point in one table: panel, curve, x, y. For scripts.")


FLAG_WORDS = {
    "low_flow": "outlet flow too low", "no_flow": "no outlet-flow reading",
    "fe_over_max": "total FE above the limit", "settling": "shortly after a current step",
    "stale_current": "current sample far from the injection", "no_current": "no current sample",
    "manual": "excluded by hand",
}


def flag_words(flags: str) -> str:
    return ", ".join(FLAG_WORDS.get(f, f) for f in str(flags or "").split(";") if f)


def page_results() -> None:
    C.header("Results")
    C.stepbar(PAGES, "Results")
    run = need_run()
    if run is None:
        return
    c1, c2, c3 = st.columns([4, 1.2, 1.2], vertical_alignment="center")
    with c1:
        run = C.run_picker() or run
    c2.page_link(PAGES["Runs"], label="All runs", icon=":material/history:")
    c3.page_link(PAGES["Explore"], label="Make a plot", icon=":material/insights:")
    note = C.run_note(run)
    if note["final"] or note["note"]:
        st.markdown(("<span class='pill star'>★ final</span>" if note["final"] else "")
                    + (f"<span class='subtle'>{note['note']}</span>" if note["note"] else ""),
                    unsafe_allow_html=True)
    out = C.parts_left_out(run)
    if out:
        import analysis_parts as AP
        st.caption("Custom run. Analysed: " + ", ".join(AP.SHORT[k] for k in AP.PARTS if k not in out)
                   + ". Left out: " + ", ".join(AP.SHORT[k] for k in out)
                   + ". To add a part, tick it under What to analyse on the Run page and run again.")
    tabs = st.tabs(["Summary", "Figures", "Carbon balance", "Tables & workbooks",
                    "Report & share", "Details", "Publication figures"])
    with tabs[0]:
        summary_tab(run)
    with tabs[1]:
        figures_tab(run)
    with tabs[2]:
        carbon_tab(run)
    with tabs[3]:
        tables_tab(run)
    with tabs[4]:
        share_tab(run)
    with tabs[5]:
        details_tab(run)
    with tabs[6]:
        from edra.ui.paper_page import paper_tab
        paper_tab(run)


# ── Summary ──────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, max_entries=8)
def _fe_table(run_dir: str, stamp: float) -> pd.DataFrame | None:
    ds = D.load_one(Path(run_dir), "fe")
    if ds is None:
        return None
    df = ds.df.copy()
    for c in ("qc_flags", "qc_note"):
        df[c] = as_text(df[c]) if c in df else ""
    return df


def fe_figure(df: pd.DataFrame, counts: pd.Series | None = None):
    """FE with uncertainty, the points that do not count in the averages as
    crosses, then voltage and current density. `counts`: which points count,
    if not the column of the table (a half-cell run: those in the average of
    their potential)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    x = D.T_H if D.T_H in df else "datetime"
    d = df[df["in_CP"].astype(str).str.lower().eq("true")] if "in_CP" in df else df
    counts = in_average(d) if counts is None else counts.reindex(d.index).fillna(False).astype(bool)
    good = d[counts & d["FE_CO"].notna()]
    flagged = d[~counts & (d["qc_flags"].ne("") | d["FE_total"].notna())]
    has_e = "E_cell_V" in d and d["E_cell_V"].notna().any()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34],
                        vertical_spacing=0.06, specs=[[{}], [{"secondary_y": True}]])
    # one colour and one marker per product, the main product first and drawn heavier
    tgt = PR.target_of(d.columns)
    symbols = {"CO": "circle", "H2": "square", "CH4": "triangle-up", "C2H4": "diamond"}
    series = [(f"FE_{k}", f"FE {PR.label(k)}", PR.PRODUCTS[k].color, symbols[k])
              for k in PR.headline_order(d.columns)]
    series.append(("FE_total", "FE total" + (" (gas)" if tgt != "CO" else ""), "#52514e", "circle-open"))
    for col, name, color, symbol in series:
        if col not in good or not good[col].notna().any():
            continue
        u = good.get("u_" + col)
        err = (dict(type="data", array=u, visible=True, thickness=0.8, width=0, color=color)
               if u is not None and u.notna().any() and float(u.max()) > 0 else None)
        main = col == f"FE_{tgt}"
        fig.add_trace(go.Scatter(
            x=good[x], y=good[col], name=name, mode="lines+markers",
            line=dict(color=color, width=2.6 if main else 1.6,
                      dash="dot" if col == "FE_total" else "solid"),
            marker=dict(size=8 if main else 6, symbol=symbol), error_y=err,
            customdata=good["datetime"].astype(str),
            hovertemplate=f"{name} %{{y:.1f}} %<br>%{{x:.2f}} h · %{{customdata}}<extra></extra>"),
            row=1, col=1)
    if len(flagged):
        ycol = f"FE_{tgt}" if f"FE_{tgt}" in flagged else "FE_CO"
        y = flagged[ycol].where(flagged[ycol].notna(), 0.0) if ycol in flagged else 0.0
        text = [(flag_words(f) or "no flag") + (f": {n}" if n else "")
                for f, n in zip(flagged["qc_flags"], flagged["qc_note"])]
        fig.add_trace(go.Scatter(
            x=flagged[x], y=y, name="not in the averages", mode="markers",
            marker=dict(symbol="x-thin", size=8, line=dict(width=1.6, color="#B8860B")),
            text=text, customdata=flagged["datetime"].astype(str),
            hovertemplate="%{text}<br>%{x:.2f} h · %{customdata}<extra>not in the averages</extra>"),
            row=1, col=1)
    if has_e:
        fig.add_trace(go.Scatter(x=d[x], y=d["E_cell_V"], name="cell voltage", mode="lines",
                                 line=dict(color="#7F3C8D", width=1.2),
                                 hovertemplate="%{y:.3f} V<extra>cell voltage</extra>"), row=2, col=1)
    jcol = "j_mA_cm2" if "j_mA_cm2" in d and d["j_mA_cm2"].notna().any() else None
    if jcol:
        fig.add_trace(go.Scatter(x=d[x], y=d[jcol], name="current density", mode="lines",
                                 line=dict(color="#11A579", width=1.2),
                                 hovertemplate="%{y:.1f} mA cm⁻²<extra>current density</extra>"),
                      row=2, col=1, secondary_y=has_e)
    else:
        fig.add_trace(go.Scatter(x=d[x], y=d["I_mA"], name="current", mode="lines",
                                 line=dict(color="#11A579", width=1.2),
                                 hovertemplate="%{y:.0f} mA<extra>current</extra>"),
                      row=2, col=1, secondary_y=has_e)
    fig.update_yaxes(title_text="Faradaic efficiency (%)", row=1, col=1, rangemode="tozero")
    if has_e:
        fig.update_yaxes(title_text="Cell voltage (V)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="j (mA cm⁻²)" if jcol else "I (mA)", row=2, col=1,
                     secondary_y=has_e, showgrid=not has_e)
    fig.update_xaxes(title_text="Time since start of electrolysis (h)" if x == D.T_H else "Time",
                     row=2, col=1)
    fig.update_layout(template="simple_white", height=560, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.07, x=0), hovermode="closest",
                      dragmode="zoom")
    return fig


def summary_tab(run: Path) -> None:
    from edra import compare
    summary_cards(run)
    m = compare.metrics(run)
    t = compare.target_of(m)                       # CO, or C2H4 for a Cu run
    tp = PR.PRODUCTS[t]
    n = tp.name
    perf = [("C2_C1_ratio_mean", "C₂H₄ / C₁", "{:.2f}", "Mean FE(C₂H₄) / (mean FE(CO) + mean "
             "FE(CH₄)) of the points that count in the averages: how far the carbon goes past CO."),
            ("S_C2H4_pct_mean", "Carbon to C₂H₄ (%)", "{:.1f}", "Carbon selectivity: the share of "
             "the carbon in the gas products (CO, CH₄, C₂H₄) that is in C₂H₄, from the mean mole "
             "fractions of the points that count in the averages."),
            ("FE_CO2RR_mean", "FE carbon products (%)", "{:.1f}", "FE(CO) + FE(CH₄) + FE(C₂H₄): "
             "what did not go to hydrogen, as far as the GC sees it. Liquid products are not "
             "measured."),
            (f"EE_{t}_mean", f"EE to {n} (%)", "{:.1f}", f"Energy efficiency: FE({n}) × "
             f"{tp.e0_cell:.3f} V / cell voltage, mean of the points that count in the averages. "
             "Not iR-corrected."),
            (f"SEC_{t}_mean", f"kWh per kg {n}", "{:.1f}" if t != "CO" else "{:.2f}",
             f"Electrical energy per kg of {n}: {tp.electrons}F × cell voltage / (FE({n}) × M({n}))."),
            (f"j_{t}_mean", f"j {n} (mA cm⁻²)", "{:.1f}", f"Partial current density: current density × FE({n})."),
            (f"u_FE_{t}_typical", f"± FE {n} (pp)", "{:.1f}", f"Typical standard uncertainty of one FE {n} "
             "point, in percentage points: standard error of the flow median and scatter of the "
             "current, plus the calibration and meter terms if set under Settings → 3."),
            ("CO2_per_e_flow", "CO₂ per e⁻", "{:.2f}", "CO₂ lost per electron, flow estimate; "
             "0.5 = carbonate, 1.0 = bicarbonate. See the Carbon balance tab."),
            ("GC_closure_pct", "GC closure (%)", "{:.1f}", "Sum of the GC mole fractions; 100 % when "
             "the GC sees all of the outlet gas.")]
    have = [(k, lab, f, h) for k, lab, f, h in perf if isinstance(m.get(k), (int, float))]
    for i in range(0, len(have), 5):
        for col, (k, lab, f, h) in zip(st.columns(5), have[i:i + 5]):
            small = k.startswith("u_FE_") and abs(m[k]) < 0.05   # not "0.0": it is not zero
            col.metric(lab, "< 0.1" if small else f.format(m[k]), help=h)
    liquid_box(run, t)
    df = _fe_table(str(run), C.run_stamp(run))
    if df is None or "FE_CO" not in df:
        st.info("This run has no Faradaic-efficiency table (no GC data, or the run failed "
                "before it).", icon=":material/info:")
        return
    st.caption("Drag to zoom, double-click to reset. Crosses are points that do not count in the "
               "averages: hover to see why, and choose which ones count in the table below. "
               "Click a point (or box-select several) to put it in the exclusion list below.")
    hold = _hold_average(run)                  # a half-cell run of an earlier version
    counts = None if hold is None else df["datetime"].astype(str).map(hold).fillna(False).astype(bool)
    ev = st.plotly_chart(fe_figure(df, counts), width="stretch", key=f"fe_plot_{run}",
                         on_select="rerun", selection_mode=("points", "box"))
    picked = []
    try:
        picked = sorted({str(p["customdata"]) for p in ev.selection.points if p.get("customdata")})
    except Exception:
        pass
    quality_box(run, df, picked)


def liquid_box(run: Path, target: str) -> None:
    """The liquid products of a run and what they add to the product balance;
    without any, a Cu run says that they are not counted."""
    from edra import compare
    liq = compare.liquid_summary(run)
    lp = [p for p in liq.get("products", []) if isinstance(p.get("FE_pct"), (int, float))]
    if not lp:
        if target != "CO":
            st.caption("Cu run: C₂H₄ is the main product, the C₂₊ product the GC measures. Ethanol, "
                       "acetate, propanol and formate stay in the liquid and are not counted, so the "
                       "total FE of the gas products is below 100 % by their share. If you quantify "
                       "them (NMR, HPLC), enter them under 1 · Data → Liquid products.")
        return
    s = liq.get("summary", {})
    st.markdown("**With the liquid products**")
    cards = [("FE C₂₊", "FE_C2plus", "{:.1f} %", "Mean FE of C₂H₄ plus the liquid products with two "
              "or more carbon atoms (ethanol, acetate, propanol…)."),
             ("C₂₊ / C₁", "C2plus_C1_ratio", "{:.2f}", "FE C₂₊ / (mean FE of CO and CH₄ + liquids "
              "with one carbon atom)."),
             ("FE liquids", "FE_liquid_total", "{:.1f} %", "Sum of the liquid products entered."),
             ("FE total (gas + liquid)", "FE_total_all", "{:.1f} %", "Mean FE of the gas products "
              "plus the liquid products. Close to 100 % when nothing is missed.")]
    have = [(lab, f.format(s[k]), h) for lab, k, f, h in cards if isinstance(s.get(k), (int, float))]
    for col, (lab, val, h) in zip(st.columns(5), have):
        col.metric(lab, val, help=h)
    with st.expander(f"{len(lp)} liquid product(s): " + ", ".join(f"{p['product']} {p['FE_pct']:.1f} %" for p in lp),
                     icon=":material/science:"):
        show = pd.DataFrame([{"Product": p["product"], "FE (%)": p["FE_pct"],
                              "Amount (µmol)": p.get("amount_umol"), "From": p.get("source"),
                              "Electrons": p.get("electrons"), "Carbon atoms": p.get("carbons")} for p in lp])
        st.dataframe(show.round(3), hide_index=True, width="stretch")
        q = liq.get("charge_C")
        st.caption("Run averages, entered under 1 · Data → Liquid products; they are not points "
                   "in the plot below. "
                   + (f"FE from an amount: n·F·N/Q with the charge of the whole electrolysis, "
                      f"Q = {q:.0f} C. " if isinstance(q, (int, float)) and
                      any(p.get("source") != "FE entered" for p in lp) else "")
                   + "They are added to the mean FE of the gas products (the GC points that count "
                     "in the averages).")
    over = s.get("FE_total_all")
    if isinstance(over, (int, float)) and over > 105:
        st.warning(f"Gas and liquid products together give {over:.0f} % FE. Check the amounts "
                   "entered, the period the liquid was collected over, and the GC calibration.",
                   icon=":material/warning:")


def _hold_average(run: Path) -> dict[str, bool] | None:
    """Half-cell runs made by earlier versions: for each GC injection, whether
    it is in the average of its potential. None for every other run: the FE
    table itself says which samples count (column qc_in_average)."""
    p = Path(run) / "figures" / "H_FE_per_GC_point.csv"
    if not p.is_file():
        return None
    try:
        h = pd.read_csv(p)
    except Exception:
        return None
    if not {"datetime", "hold_id"} <= set(h.columns):
        return None
    used = (h["in_hold_average"].astype(str).str.lower().eq("true") if "in_hold_average" in h
            else (h["hold_id"] >= 0) & h["FE_total"].notna())
    return dict(zip(h["datetime"].astype(str), used))


def average_editor_key(run, only: bool, choices: list[dict]) -> str:
    """The key of the table of ticks. It changes with the saved choices, so the
    table is drawn afresh from them after every change."""
    import zlib
    stamp = zlib.crc32(repr(sorted((c["time"], bool(c["use"]), c["reason"]) for c in choices)).encode())
    return f"avg_{run}_{bool(only)}_{stamp}"


def average_choice(run: Path, df: pd.DataFrame, folder: Path | None) -> None:
    """Which GC points count in the averages: the run's own choice (no quality
    flag), and a tick to change it for any point. The choice is kept with the
    experiment's data (metadata.AVERAGES_FILE) and used from the next run on."""
    from edra import metadata as M
    d = df[df["FE_total"].notna()].copy()
    hold = _hold_average(run)                  # a half-cell run of an earlier version
    d["_time"] = d["datetime"].astype(str)
    state = ([bool(hold.get(t, False)) for t in d["_time"]] if hold is not None
             else in_average(d).tolist())
    flagged = d["qc_flags"].ne("")
    cur = {c["time"]: c for c in (M.average_choices(folder) if folder else [])}
    st.markdown(f"**Which points count in the averages** · {int(flagged.sum())} of {len(d)} flagged")
    if d.empty:
        st.caption("This run has no GC point with a Faradaic efficiency.")
        return
    c1, c2, _c3 = st.columns([2, 2, 3], vertical_alignment="center")
    only = c1.toggle("Only flagged points", value=bool(flagged.any()), key=f"avg_only_{run}",
                     help="Off: every GC point with a Faradaic efficiency, so that a point "
                          "without a flag can be left out as well.")
    tgt = PR.target_of(d.columns)
    main = f"FE_{tgt}" if f"FE_{tgt}" in d else "FE_CO"
    full = pd.DataFrame({
        "In the averages": [cur[t]["use"] if t in cur else s_ for t, s_ in zip(d["_time"], state)],
        "Time (h)": (d[D.T_H].round(2) if D.T_H in d else pd.Series(np.nan, index=d.index)).to_numpy(),
        "Injection": d["_time"].to_numpy(),
        f"FE {PR.label(tgt)} (%)": d[main].round(1).to_numpy(),
        "FE total (%)": d["FE_total"].round(1).to_numpy(),
        "Why flagged": [flag_words(f) for f in d["qc_flags"]],
        "Chosen": ["by hand" if t in cur else "" for t in d["_time"]],
        "Reason": [cur[t]["reason"] if t in cur else "" for t in d["_time"]],
    })
    keep = flagged.to_numpy() | np.array([t in cur for t in d["_time"]]) if only else np.ones(len(d), bool)
    show = full[keep].reset_index(drop=True)
    kinds = sorted({f for fl in d["qc_flags"] for f in fl.split(";") if f and f != "manual"})
    if folder is None:
        st.dataframe(show, hide_index=True, width="stretch", height=min(360, 60 + 35 * len(show)))
        st.caption("The experiment folder of this run is no longer there, so the choice cannot "
                   "be changed.")
        return

    def save(changes: dict[str, dict]) -> None:
        M.save_average_choices(folder, list({**cur, **changes}.values()))
        st.rerun()
    edited = st.data_editor(
        show, hide_index=True, width="stretch", height=min(360, 60 + 35 * len(show)),
        key=average_editor_key(run, only, list(cur.values())),
        disabled=[c for c in show.columns if c not in ("In the averages", "Reason")],
        column_config={
            "In the averages": st.column_config.CheckboxColumn(
                "In the averages", width="medium",
                help="Ticked: the point counts in the averages. Tick a flagged point to count it "
                     "anyway; untick a point to leave it out. Its FE stays in the tables and "
                     "figures either way."),
            "Reason": st.column_config.TextColumn("Reason (optional)", help="Why you chose so; it "
                                                  "is written next to the point in the FE table."),
            "Chosen": st.column_config.TextColumn("Chosen", width="small",
                                                  help="“by hand”: you set this point yourself.")})
    changes = {}
    for i in range(len(show)):
        t = show.at[i, "Injection"]
        want, why = bool(edited.at[i, "In the averages"]), str(edited.at[i, "Reason"] or "").strip()
        if want != bool(show.at[i, "In the averages"]) or why != str(show.at[i, "Reason"] or ""):
            changes[t] = {"time": t, "use": want, "reason": why}
    if changes:
        save(changes)
    if kinds:
        with c2.popover("All points of one kind", icon=":material/checklist:", width="stretch"):
            kind = st.selectbox("Points flagged as", kinds, format_func=lambda k: FLAG_WORDS.get(k, k),
                                key=f"avg_kind_{run}")
            hit = [t for t, fl in zip(d["_time"], d["qc_flags"]) if kind in fl.split(";")]
            st.caption(f"{len(hit)} point(s) of this run carry this flag.")
            a, b = st.columns(2)
            if a.button("Count them all", key=f"avg_in_{run}", width="stretch"):
                save({t: {"time": t, "use": True, "reason": cur.get(t, {}).get("reason", "")} for t in hit})
            if b.button("Leave them all out", key=f"avg_out_{run}", width="stretch"):
                save({t: {"time": t, "use": False, "reason": cur.get(t, {}).get("reason", "")} for t in hit})
    st.caption(("Half-cell run: a tick means the point is in the average of its potential (FE vs "
                "potential); by default that is every point in the settled part of a hold, flagged "
                "or not. The key numbers at the top keep to the points without a flag. "
                if hold is not None else
                "By default a point counts when it has no quality flag. ")
               + "Tick or untick a point to choose yourself; the FE of every point stays in the "
                 "tables and figures. The limits of the flags are under Settings → 3 (Flag: …).")
    if cur and st.button(f"Back to the automatic choice ({len(cur)} point(s) set by hand)",
                         key=f"avg_reset_{run}", icon=":material/undo:"):
        M.save_average_choices(folder, [])
        st.rerun()


def quality_box(run: Path, df: pd.DataFrame, picked: list[str]) -> None:
    """Which points count in the averages, and excluding single points with a reason."""
    from edra import batch as B, metadata as M
    folder = C.experiment_folder_of(run)
    average_choice(run, df, folder)
    with st.container():
        st.markdown("**Exclude points by hand**")
        if folder is None:
            st.caption("The experiment folder of this run is no longer there, so its exclusion "
                       "list cannot be changed.")
            return
        cur = M.exclusions(folder)
        used_settings = config.load(run / "settings_used.yaml")
        used = {str(i.get("time")) for i in (used_settings.get("QC_EXCLUDE_POINTS") or [])
                if isinstance(i, dict)}
        if cur:
            for i, it in enumerate(cur):
                a, b = st.columns([3, 1], vertical_alignment="center")
                a.markdown(f"{it['time']}  \n<span class='subtle'>{it['reason'] or 'no reason given'}"
                           + ("" if it["time"] in used else " · applies from the next run") + "</span>",
                           unsafe_allow_html=True)
                if b.button("Undo", key=f"unex_{run}_{i}", width="stretch"):
                    M.save_exclusions(folder, [x for x in cur if x["time"] != it["time"]])
                    st.rerun()
        else:
            st.caption("None. An excluded point has no FE at all: it is blank in the tables and "
                       "figures. Click a point in the plot above, give the reason, and exclude it. "
                       "The list is kept with the experiment's data and used by every later run.")
        new = [t for t in picked if t not in {c["time"] for c in cur}]
        if new:
            st.markdown(f"Selected in the plot: **{len(new)}** point(s)")
            st.caption(", ".join(new[:4]) + (" …" if len(new) > 4 else ""))
            why = st.text_input("Reason", key=f"why_{run}", placeholder="e.g. GC valve stuck, air in the line")
            if st.button(f"Exclude {len(new)} point(s)", type="primary", icon=":material/block:",
                         disabled=not why.strip()):
                M.save_exclusions(folder, cur + [{"time": t, "reason": why.strip()} for t in new])
                st.rerun()
    # what was chosen since this run was made: say so, and offer the run that applies it
    pending_ex = [c for c in cur if c["time"] not in used] or [u for u in used
                                                               if u not in {c["time"] for c in cur}]
    key = lambda items: sorted((str(c.get("time")), bool(c.get("use", True))) for c in items or []
                               if isinstance(c, dict))
    pending_avg = key(M.average_choices(folder)) != key(used_settings.get("QC_AVERAGE_POINTS"))
    if pending_ex or pending_avg:
        what = " and ".join(([] if not pending_avg else ["the choice of points for the averages"])
                            + ([] if not pending_ex else ["the exclusion list"]))
        st.info(f"{what[0].upper() + what[1:]} {'have' if pending_ex and pending_avg else 'has'} changed "
                "since this run was made. Run again to apply it (the fit cache makes this quick).",
                icon=":material/info:")
        if st.button("Run again with this run's settings", type="primary", icon=":material/replay:"):
            v = config.load(run / "settings_used.yaml")
            v["QC_EXCLUDE_POINTS"] = []            # the experiment's lists are read at run time
            v["QC_AVERAGE_POINTS"] = []
            v["LIQUID_PRODUCTS"] = []              # and so are its liquid products
            job = B.add([str(folder)], v, keep_files=True, kind="single")[0]
            B.start_worker()
            ss.run_job = ss.watch_job = job["id"]
            st.switch_page(PAGES["Run"])


# ── Figures ──────────────────────────────────────────────────────────
def _figure_card(p: Path, FG, note: str = "") -> None:
    """One figure of the gallery: picture, title, what it shows, and Open."""
    title, about = FG.describe(p.stem)
    with st.container(border=True):
        img, cropped = C.preview(str(p), p.stat().st_mtime)
        st.image(img, width="stretch")
        st.markdown(f"**{title}**")
        if about or note:
            st.caption(" ".join(x for x in (about, note) if x))
        # the file name, then Open across the card: beside each other the
        # button was cut to "O…" on a narrow window
        st.caption(f"`{p.stem}`" + (" (top part)" if cropped else ""))
        if st.button("Open", key=f"open_{p.name}", width="stretch", icon=":material/open_in_full:"):
            show_figure(str(p))


VIDEOS = {"753_oscillation_animation": ("The DRT over time",
                                         "The DRT of every spectrum as a moving curve, beside the selectivity, "
                                         "the potential and the resistance of each frequency window."),
          "555_EIS_spectra_animation": ("The measured impedance spectra over time",
                                        "One frame per measured spectrum (Nyquist plot and −Z″ against "
                                        "frequency), with the Faradaic efficiency and the potential on the clock.")}


def videos_of(run: Path) -> None:
    """The videos a run made (Settings → Animation), with a player and a download."""
    found = sorted(p for p in (run / "figures").glob("*") if p.suffix.lower() in (".mp4", ".gif"))
    if not found:
        return
    st.subheader("Videos")
    for col, p in zip(st.columns(min(2, len(found))) * len(found), found):
        title, about = VIDEOS.get(C.figure_guide().current_name(p.stem), (p.stem.replace("_", " "), ""))
        with col.container(border=True):
            st.markdown(f"**{title}**")
            if about:
                st.caption(about)
            if p.suffix.lower() == ".mp4":
                st.video(str(p))
            else:
                st.image(str(p), width="stretch")
            st.download_button(f"Download {p.suffix[1:].upper()}", p.read_bytes(), file_name=p.name,
                               key=f"video_{p.name}", icon=":material/download:")


def figures_tab(run: Path) -> None:
    """The figures of a run by topic: the main ones first, each with what it
    shows; the extras (the same information drawn another way) further down."""
    FG = C.figure_guide()
    figdir = run / "figures"
    images = sorted(figdir.glob("*.png"))
    if not images:
        st.info("This run has no figures.", icon=":material/info:")
        return
    present = [p.stem for p in images]
    extra = {p.stem for p in images if FG.is_extra(p.stem, present)}
    main = [p for p in images if p.stem not in extra]
    more = [p for p in images if p.stem in extra]
    by_topic: dict[str, list[Path]] = {}
    for p in main:
        by_topic.setdefault(FG.topic(p.stem), []).append(p)
    more_by_topic: dict[str, list[Path]] = {}
    for p in more:
        more_by_topic.setdefault(FG.topic(p.stem), []).append(p)
    topics = [t for t in FG.TOPICS if t in by_topic or t in more_by_topic]
    # the search box on a row of its own, the topics on the full width below it:
    # side by side, a long row of topics ran underneath the search box
    c1, _ = st.columns([2, 3])
    q = c1.text_input("Filter", placeholder="Find a figure, e.g. FE, DRT, Nyquist",
                      icon=":material/search:", label_visibility="collapsed").strip().lower()
    pick = st.pills("Topic", ["All"] + topics, default="All",
                    format_func=lambda t: f"{t} ({len(main) if t == 'All' else len(by_topic.get(t, []))})",
                    label_visibility="collapsed")

    def fits(p: Path) -> bool:
        return not q or q in p.name.lower() or q in " ".join(FG.describe(p.stem)).lower()
    shown = 0
    for t in (topics if pick in (None, "All") else [pick]):
        figs = [p for p in by_topic.get(t, []) if fits(p)]
        if not figs:
            continue
        shown += len(figs)
        if pick in (None, "All"):
            st.markdown(f"#### {t}")
        cols = st.columns(3)
        for i, p in enumerate(figs):
            with cols[i % 3]:
                _figure_card(p, FG)
    if not shown:
        st.caption("No main figure fits." if q else "This topic has no main figure in this run.")
    # the extras: the same information drawn another way, and the long series
    rest = [p for t in (topics if pick in (None, "All") else [pick]) for p in more_by_topic.get(t, []) if fits(p)]
    made_all = str(config.load(run / "settings_used.yaml").get("FIGURE_SET") or "all").lower() == "all" \
        if (run / "settings_used.yaml").is_file() else True
    if rest:
        with st.expander(f"More figures · {len(rest)} that show the same information another way, or one "
                         "spectrum each", icon=":material/collections:"):
            st.caption("Each of these repeats what a main figure shows: one curve of a figure that has all of "
                       "them, the same spectra as a Bode plot, a table drawn as a picture, or one picture per "
                       "spectrum. The caption says which main figure to look at instead.")
            per_page = 24
            pages = max(1, int(np.ceil(len(rest) / per_page)))
            page = st.number_input("Page", 1, pages, 1, key=f"figpage_{pick}_{q}") if pages > 1 else 1
            cols = st.columns(3)
            for i, p in enumerate(rest[(page - 1) * per_page: page * per_page]):
                e = FG.entry(p.stem)
                note = f"Look instead at {FG.instead_of(e)}." if e is not None and e.instead else ""
                with cols[i % 3]:
                    _figure_card(p, FG, note)
    videos_of(run)
    if not rest and not made_all:
        st.caption("This run drew the main figures only: each piece of information once. For the extras (the "
                   "same numbers drawn another way, and one picture per spectrum), set *Figures to draw* to "
                   "*all* under Settings → Figures and output, and run again. Their plotted data are in "
                   "`figure_data` either way.")


# ── Tables & workbooks ───────────────────────────────────────────────
def tables_tab(run: Path) -> None:
    figdir = run / "figures"
    st.markdown("**Excel workbooks**")
    wbks = sorted([*run.glob("workbooks/*.xlsx"), *run.glob("*.xlsx")])
    if not wbks:
        st.caption("This run has no workbooks (Settings → Figures and output → Write the "
                   "Excel workbooks).")
    else:
        st.caption("Download them into one folder and open the Index first. In the FE "
                   "workbook, change a yellow cell on Settings and everything recalculates.")
        for wbk in wbks:
            key = next((k for k in WB_DESC if k in wbk.stem), "")
            with st.container(border=True):
                a, b = st.columns([4, 1], vertical_alignment="center")
                a.markdown(f"**{wbk.name}**  \n<span class='subtle'>{WB_DESC.get(key, '')} "
                           f"· {wbk.stat().st_size / 1e6:.1f} MB</span>", unsafe_allow_html=True)
                b.download_button("Download", wbk.read_bytes(), file_name=wbk.name,
                                  key=f"wb_{wbk.name}", icon=":material/download:", width="stretch")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for wbk in wbks:
                z.write(wbk, wbk.name)
        st.download_button("Download all workbooks (zip)", buf.getvalue(),
                           file_name=f"{run.parent.name}_{run.name}_workbooks.zip",
                           icon=":material/folder_zip:")
    st.markdown("**Tables**")
    files = sorted([*figdir.glob("*.csv"), *figdir.glob("*.txt")])
    if not files:
        st.caption("No tables.")
        return
    f = st.selectbox("Table", files, format_func=lambda p: p.name, label_visibility="collapsed")
    if f.suffix == ".csv":
        try:
            st.dataframe(pd.read_csv(f, comment="#", nrows=5000), width="stretch", height=480)
        except Exception:
            st.code(f.read_text(encoding="utf-8", errors="replace")[:20000])
    else:
        st.code(f.read_text(encoding="utf-8", errors="replace")[:30000], language=None)
    st.download_button("Download this file", f.read_bytes(), file_name=f.name,
                       icon=":material/download:")


# ── Report & share ───────────────────────────────────────────────────
def share_tab(run: Path) -> None:
    from edra import report as REP
    figdir = run / "figures"
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**PDF report**")
        st.caption("For lab meetings or the SI: experiment details, key numbers, data quality, "
                   "the figures you choose, a methods paragraph written from this run's settings, "
                   "and the software versions.")
        names = [p.stem for p in sorted(figdir.glob("*.png"))]
        default = [n for n in REP.DEFAULT_FIGURES if n in names]
        pick = st.multiselect("Figures in the report", names, default=default, key=f"rep_{run}")
        if st.button("Make the PDF report", type="primary", icon=":material/picture_as_pdf:"):
            with st.spinner("Writing the report…"):
                ss[f"report_{run}"] = str(REP.make(run, pick))
        rp = Path(ss.get(f"report_{run}") or run / "report.pdf")
        if rp.is_file():
            st.download_button(f"Download {rp.name}", rp.read_bytes(),
                               file_name=f"{run.parent.name}_{run.name}_report.pdf",
                               icon=":material/download:", mime="application/pdf")
        with st.expander("Methods paragraph (to copy)"):
            st.code(REP.methods_text(run), language=None, wrap_lines=True)
    with b:
        st.markdown("**Publication data package**")
        st.caption("One zip for Zenodo/Figshare: the raw data, this run's settings and "
                   "results, the workbooks, the code, a README with checksums and methods, "
                   "and a CITATION.cff to fill in.")
        raw = st.checkbox("Include the raw data", value=True, key=f"pkraw_{run}")
        code = st.checkbox("Include the code", value=True, key=f"pkcode_{run}")
        if st.button("Make the data package", icon=":material/inventory_2:"):
            from edra import package
            with st.spinner("Packing… (large runs take a minute)"):
                ss[f"pkg_{run}"] = package.build(run, include_raw=raw, include_code=code,
                                                 log=lambda s: None)
        if ss.get(f"pkg_{run}"):
            zp, problems = ss[f"pkg_{run}"]
            zp = Path(zp)
            for prob in problems:
                st.warning(prob, icon=":material/fact_check:")
            st.success(f"{zp.name} · {zp.stat().st_size / 1e6:.0f} MB")
            st.code(str(zp), language=None)
            c1, c2 = st.columns(2)
            if c1.button("Open the folder", icon=":material/folder_open:"):
                C.open_folder(zp.parent)
            if zp.stat().st_size < 150e6:
                c2.download_button("Download", zp.read_bytes(), file_name=zp.name,
                                   icon=":material/download:")
        st.markdown("**The whole run as a zip**")
        if st.button("Prepare the zip", icon=":material/folder_zip:"):
            ss[f"zip_{run}"] = str(runner.zip_run(run))
        if ss.get(f"zip_{run}"):
            zp = Path(ss[f"zip_{run}"])
            st.download_button("Download the zip", zp.read_bytes(), file_name=zp.name)


# ── Details ──────────────────────────────────────────────────────────
def details_tab(run: Path) -> None:
    info = C.run_info(run)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Folder**")
        st.code(str(run), language=None)
        c1, c2 = st.columns(2)
        if c1.button("Open the folder", icon=":material/folder_open:", key=f"openrun_{run}"):
            C.open_folder(run)
        if c2.button("Use this run's settings", icon=":material/settings_backup_restore:"):
            C.replace_values(config.load(run / "settings_used.yaml"), f"run {run.name}")
            st.success("Loaded. The Settings page now shows this run's choices.")
        cal = info.get("gc_calibration")
        if cal:
            from edra import calibration as CAL
            st.markdown("**GC calibration**")
            st.caption(CAL.describe(cal).replace("GC calibration: ", "") + ".")
        st.caption("Notes, the final mark, deleting a run and comparing the settings of two runs "
                   "are on the All runs page.")
    with b:
        st.markdown("**Software**")
        st.json({k: info[k] for k in ("app_version", "code_commit", "code_has_uncommitted_changes",
                                      "random_seed", "packages") if k in info}, expanded=False)
    with st.expander("Settings used"):
        st.code((run / "settings_used.yaml").read_text(encoding="utf-8"), language="yaml")
    C.run_log(run, key=f"details_{run.name}")


def carbon_tab(run: Path) -> None:
    """Carbon balance of the cathode gas: CO₂ lost per electron, GC closure,
    conversion, and what it means for the anolyte."""
    from edra import compare
    d = compare.carbon_summary(run)
    sm, an, cv = d.get("summary", {}), d.get("anolyte", {}), d.get("conventions", {})
    figdir = run / "figures"
    ok = lambda v: isinstance(v, (int, float)) and np.isfinite(v)
    if not ok(sm.get("CO2_per_e_flow")) and "carbon" in C.parts_left_out(run):
        st.info("The carbon balance was left out of this run (a custom run). Tick it under What to "
                "analyse on the Run page and run again.", icon=":material/info:")
        return
    if not ok(sm.get("CO2_per_e_flow")):
        st.info("No carbon balance for this run. It needs the inlet flow (MFC file), the outlet "
                "flow and a current for the GC points; a CO₂ peak in the GC table adds the "
                "closure check. Runs made before version 1.2 do not have it: run again.",
                icon=":material/info:")
        return
    st.caption("Per GC injection: CO₂ fed − CO₂ leaving − carbon in the gas products = CO₂ lost. "
               "Every electron makes one OH⁻ at the cathode, so the CO₂ lost per electron is 0.5 "
               "when carbonate carries the charge through the membrane and 1.0 for bicarbonate. "
               "Medians over the GC points that count in the averages.")
    f2 = lambda v, f=".2f": format(v, f) if ok(v) else "–"
    m = st.columns(5)
    m[0].metric("CO₂ lost per electron", f2(sm.get("CO2_per_e")),
                help="GC estimate: the GC fractions as calibrated. " + str(sm.get("verdict", "")))
    m[1].metric("… flow estimate", f2(sm.get("CO2_per_e_flow")),
                help="The GC fractions rescaled to sum to 100 %, i.e. the dry outlet is taken to be "
                     "only CO₂, products and H₂. " + str(sm.get("verdict_flow", "")))
    m[2].metric("GC closure", f2(sm["closure"] * 100, ".1f") + " %" if ok(sm.get("closure")) else "–",
                help=f"CO₂ + CO + H₂ (+ CH₄ + C₂H₄) as a share of the dry outlet gas. "
                     f"Expected 100 ± {sm.get('closure_tol_pct', 5):g} %.")
    m[3].metric("Single-pass conversion", f2(sm.get("single_pass_conv_pct"), ".1f") + " %",
                help="Carbon in the gas products / CO₂ fed.")
    m[4].metric("Carbon efficiency", f2(sm.get("carbon_eff_pct"), ".1f") + " %",
                help="Carbon in the gas products / (products + CO₂ lost). 50 % is the ceiling when "
                     "all charge crosses as carbonate and all current makes CO.")
    if sm.get("has_co2") and not sm.get("closure_ok", True):
        gap = (1 - sm["closure"]) * 100
        st.warning(
            f"The GC fractions sum to {sm['closure'] * 100:.1f} %, not 100 %: {abs(gap):.1f} % of the "
            f"dry outlet gas is {'not seen by the GC' if gap > 0 else 'counted twice'}. Until that is "
            f"explained, read the two estimates as a range "
            f"({f2(min(sm['CO2_per_e'], sm['CO2_per_e_flow']))}–"
            f"{f2(max(sm['CO2_per_e'], sm['CO2_per_e_flow']))} CO₂ per electron). Usual causes: a GC "
            f"calibration slope (CO₂ is the largest term), air or N₂ in the line, a pressure "
            f"difference between calibration and sampling, or an outlet flow that is not on the "
            f"same dry basis as the GC."
            + (f" The total FE of these points is {sm['FE_total']:.1f} %; if every GC fraction were "
               f"low by the same factor, every FE would be too and the total would be "
               f"**{sm['FE_total_if_rescaled']:.1f} %**. " + str(sm.get("scale_hint", "")).replace("\n", " ")
               if ok(sm.get("FE_total_if_rescaled")) else ""), icon=":material/balance:")
    elif not sm.get("has_co2"):
        st.info("The GC table has no CO₂ peak, so there is no closure check and only the flow "
                "estimate.", icon=":material/info:")
    if ok(sm.get("feed_CO2_pct")):
        off = abs(sm["feed_CO2_pct"] - 100) > sm.get("closure_tol_pct", 5)
        msg = (f"**Feed check:** on {sm['feed_n']} injection(s) before the electrolysis, with no "
               f"products in the gas, the GC reads **{sm['feed_CO2_pct']:.1f} % CO₂**. A pure CO₂ "
               f"feed should read about 100 %.")
        if ok(sm.get("feed_slope_for_100")) and abs(sm["feed_CO2_pct"] - 100) > 1:
            msg += (f" For the feed to read 100 %, the CO₂ slope would be "
                    f"**{sm['feed_slope_for_100']:,.0f}** (it is {sm['feed_slope_now']:,.0f}).")
        if off:
            st.warning(
                msg + " The gap is there without any current, so it is not made by the cell. "
                "Either the GC under-reads (then trust the flow estimate) or the gas really holds "
                "that much air/N₂ (then the GC estimate). To tell which, run the calibration "
                "standard through the same sampling path: if CO and H₂ also read low by this "
                "factor, the sample is diluted or at a lower loop pressure than at calibration and "
                "**every FE is low by the same factor**; if they read right, only the CO₂ "
                "calibration is off and the FE values are not affected.",
                icon=":material/science:")
        else:
            st.success(msg, icon=":material/check_circle:")
    a, b = st.columns([3, 2])
    with a:
        png = C.named(figdir, "201_carbon_balance.png")
        if png.is_file():
            st.image(C.preview(str(png), png.stat().st_mtime, 1600)[0], width="stretch")
    with b:
        st.markdown("**Conventions used**")
        if cv:
            st.markdown(
                f"- Inlet: MFC sccm referenced to **{cv.get('mfc_ref_temp', 23):g} °C**"
                + (f", gas factor {cv['mfc_factor']:g}" if cv.get("mfc_factor", 1) != 1 else "")
                + f"\n- Outlet meter: **{cv.get('vm_out', 24.2):g} L/mol**, measured "
                + (f"**wet** (water saturated at {cv.get('water_temp', 23):g} °C removed)"
                   if cv.get("basis") == "wet" else "**dry**")
                + "\n- GC: dry mole fractions")
        st.caption("Change these under Settings → 3 (gas-flow conventions), then run again.")
        st.markdown("**Anolyte**")
        if ok(an.get("inventory_mmol")):
            lost = an.get("lost_mmol") if ok(an.get("lost_mmol")) else an.get("lost_mmol_flow")
            lines = [f"{an['conc_M']:g} M {an['type']}, {an['volume_mL']:g} mL = "
                     f"{an['inventory_mmol']:.1f} mmol",
                     f"CO₂ lost at the cathode over the run: **{f2(lost, '.0f')} mmol** "
                     f"(flow estimate {f2(an.get('lost_mmol_flow'), '.0f')})"]
            if an["type"] == "KOH":
                lines += [f"All carbonate after **{f2(an.get('t_carbonate_h'), '.1f')} h**, all "
                          f"bicarbonate after **{f2(an.get('t_bicarbonate_h'), '.1f')} h** "
                          f"(– = not reached)"]
            elif ok(an.get("anode_CO2_per_O2")):
                lines += [f"Expected anode gas CO₂ : O₂ = **{an['anode_CO2_per_O2']:.1f} : 1** "
                          f"(2 for carbonate, 4 for bicarbonate)"]
            if an.get("state"):
                lines.append(f"Predicted: {an['state']}")
            if ok(an.get("pH_CO2_saturated")):
                lines.append(f"pH to expect: about 8.3 fresh, about **{an['pH_CO2_saturated']:.1f}** once "
                             f"saturated with the CO₂ that crosses")
                if an.get("pH"):
                    lines.append("The measured pH " + (
                        "**matches a CO₂-saturated anolyte**: CO₂ does reach the anode"
                        if an["pH"]["end"] < an["pH_CO2_saturated"] + 0.6
                        else "is above that: the anolyte is not CO₂-saturated"))
            for key, name, f in (("pH", "pH", ".2f"), ("cond_uS_cm", "conductivity (µS/cm)", ".0f")):
                mt = an.get(key)
                if mt:
                    lines.append(f"Measured {name}: {mt['start']:{f}} at {mt['from_h']:.1f} h → "
                                 f"{mt['end']:{f}} at {mt['to_h']:.1f} h"
                                 + (f" (logged only from {mt['from_h']:.1f} h)" if mt["from_h"] > 1 else ""))
            st.markdown("\n".join(f"- {x}" for x in lines))
        else:
            st.caption("Not evaluated (anolyte set to none).")
        rows = d.get("by_current") or []
        if len(rows) > 1:
            st.markdown("**Per current density**")
            t = pd.DataFrame(rows)[["j_mA_cm2", "n", "closure", "CO2_per_e", "CO2_per_e_flow",
                                    "single_pass_conv_pct", "carbon_eff_pct"]]
            t["closure"] *= 100
            t.columns = ["j (mA cm⁻²)", "n", "closure (%)", "CO₂/e⁻ GC", "CO₂/e⁻ flow",
                         "conversion (%)", "C efficiency (%)"]
            st.dataframe(t.round(2), hide_index=True, width="stretch")
        for ext, lab in ((".csv", "Table per GC point (.csv)"), (".txt", "Summary (.txt)")):
            p = C.named(figdir, "201_carbon_balance" + ext)
            if p.is_file():
                st.download_button(lab, p.read_bytes(), file_name=p.name, key=f"cb_{p.name}",
                                   icon=":material/download:")


# ═════════════════════════════════════════════════════════════════
#  Explore
# ═════════════════════════════════════════════════════════════════
def page_explore() -> None:
    C.header("Make a plot", "Plot any quantity of a run against any other, zoom into a time "
                            "range, or redraw a saved figure — then save it in publication style.")
    run = need_run()
    if run is None:
        return
    c1, c2 = st.columns([4, 1.2], vertical_alignment="center")
    with c1:
        run = C.run_picker() or run
    c2.page_link(PAGES["Results"], label="Back to Results", icon=":material/bar_chart:")
    data = C.run_datasets(str(run), C.run_stamp(run))
    if not data:
        st.info("This run has no tables to plot (it failed before writing any). Choose "
                "another run above.", icon=":material/info:")
        return
    modes = ["Plot builder", "Redraw a figure", "Saved plots"]
    mode = st.segmented_control("Mode", modes, key="explore_mode_ctl",
                                default=ss.get("explore_mode", modes[0]),
                                label_visibility="collapsed") or modes[0]
    ss.explore_mode = mode
    if mode == "Plot builder":
        builder(run, data)
    elif mode == "Redraw a figure":
        redraw(run)
    else:
        saved(run, data)


def _ds_label(data: dict, k: str) -> str:
    d = data[k]
    return f"{d.group} · {d.label}"


def _layer_controls(data: dict, prefix: str, defaults: dict, axis: str) -> dict | None:
    keys = sorted(data, key=lambda k: (data[k].group == "Other tables", data[k].group, data[k].label))
    dk = defaults.get("dataset") if defaults.get("dataset") in data else keys[0]
    ds_key = st.selectbox("Data", keys, index=keys.index(dk), key=f"{prefix}_ds",
                          format_func=lambda k: _ds_label(data, k))
    ds = data[ds_key]
    if ds.note:
        st.caption(ds.note)
    cols = list(ds.df.columns)
    num = [c for c in ds.numeric]
    x_default = defaults.get("x") if defaults.get("x") in cols else (D.T_H if D.T_H in cols else num[0])
    x = st.selectbox("X axis", cols, index=cols.index(x_default), key=f"{prefix}_x_{ds_key}",
                     format_func=pretty)
    y_opts = [c for c in num if c not in (x, D.T_ABS, D.T_H)]
    y_def = [c for c in defaults.get("ys", []) if c in y_opts] or y_opts[:1]
    ys = st.multiselect("Y axis", y_opts, default=y_def, key=f"{prefix}_y_{ds_key}",
                        format_func=pretty)
    c1, c2 = st.columns(2)
    style = c1.selectbox("Style", ["Lines", "Markers", "Lines + markers"],
                         index=["lines", "markers", "lines+markers"].index(defaults.get("mode", "lines")),
                         key=f"{prefix}_style_{ds_key}")
    groupable = [c for c in cols if c not in (x, *ys) and 1 < ds.df[c].nunique() <= 400]
    cb_def = defaults.get("color_by") if defaults.get("color_by") in groupable else "(none)"
    cb = c2.selectbox("Colour by", ["(none)"] + groupable, key=f"{prefix}_cb_{ds_key}",
                      index=(["(none)"] + groupable).index(cb_def),
                      help="One line per value, e.g. per cycle, file or loop.")
    if not ys:
        return None
    return dict(dataset=ds_key, x=x, ys=ys, axis=axis,
                mode={"Lines": "lines", "Markers": "markers", "Lines + markers": "lines+markers"}[style],
                color_by=None if cb == "(none)" else cb)


def _range_inputs(prefix: str, lo, hi, label: str, is_time: bool):
    """From/to inputs; empty = automatic. Returns (lo, hi) or None."""
    if lo is None or hi is None:
        return None
    if is_time:
        lo, hi = pd.Timestamp(lo).to_pydatetime(), pd.Timestamp(hi).to_pydatetime()
        if lo >= hi:
            return None
        r = st.slider(label, lo, hi, (lo, hi), key=f"{prefix}_{lo:%Y%m%d%H%M}",
                      format="MM-DD HH:mm")
        return None if r == (lo, hi) else r
    c1, c2 = st.columns(2)
    a = c1.number_input(f"{label} from", value=None, placeholder=f"{lo:.4g}", key=f"{prefix}_lo",
                        format="%.6g")
    b = c2.number_input(f"{label} to", value=None, placeholder=f"{hi:.4g}", key=f"{prefix}_hi",
                        format="%.6g")
    if a is None and b is None:
        return None
    return (lo if a is None else a, hi if b is None else b)


def _default_fe_columns(data: dict) -> list[str]:
    """The FE columns a new plot starts with: every product of this run, the
    main one first."""
    ds = data.get("fe")
    cols = list(ds.df.columns) if ds is not None else []
    return [f"FE_{k}" for k in PR.headline_order(cols)] or ["FE_CO", "FE_H2"]


def builder(run: Path, data: dict) -> None:
    rec = ss.pop("apply_recipe", None) or {}
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Left axis**")
            L1 = _layer_controls(data, "b1", (rec.get("layers") or [{}])[0] if rec else
                                 dict(dataset="fe", ys=_default_fe_columns(data), mode="markers"), "y")
        add2 = st.toggle("Add a series on a right-hand axis",
                         value=bool(rec and len(rec.get("layers", [])) > 1), key="b_add2")
        L2 = None
        if add2:
            with st.container(border=True):
                st.markdown("**Right axis**")
                L2 = _layer_controls(data, "b2", (rec.get("layers") or [{}, {}])[1] if rec and
                                     len(rec.get("layers", [])) > 1 else
                                     dict(dataset="vi_hold", ys=["E_V"], mode="lines"), "y2")
        if L1 is None:
            st.info("Choose at least one Y column.")
            return
        layers = [L1] + ([L2] if L2 else [])
        xcol = L1["x"]
        df1 = data[L1["dataset"]].df
        is_time = xcol == D.T_ABS
        with st.container(border=True):
            st.markdown("**Range and axes**")
            xv = df1[xcol].dropna()
            xr = _range_inputs(f"bx_{L1['dataset']}_{xcol}", xv.min() if len(xv) else None,
                               xv.max() if len(xv) else None, "X", is_time) if len(xv) else None
            c1, c2 = st.columns(2)
            ylo = c1.number_input("Y from", value=None, placeholder="auto", key="b_ylo", format="%.6g")
            yhi = c2.number_input("Y to", value=None, placeholder="auto", key="b_yhi", format="%.6g")
            c1, c2 = st.columns(2)
            xlog = c1.toggle("Log X", value=rec.get("xlog", L1["x"] == "freq_Hz"), key="b_xlog")
            ylog = c2.toggle("Log Y", value=rec.get("ylog", False), key="b_ylog")
        with st.container(border=True):
            st.markdown("**Labels**")
            title = st.text_input("Title", value=rec.get("title", ""), key="b_title")
            xlabel = st.text_input("X label", value=pretty(xcol), key=f"b_xl_{xcol}")
            ylabel = st.text_input("Y label", value=_ylabel(L1["ys"]), key=f"b_yl_{'_'.join(L1['ys'])}")
            y2label = st.text_input("Right Y label", value=pretty(L2["ys"][0]), key=f"b_y2l_{L2['ys'][0]}") \
                if L2 else ""
    if L2 and L2["x"] != xcol:
        st.warning(f"The right-hand series uses X = '{L2['x']}', the left '{xcol}'. They share one "
                   f"X axis, so choose the same quantity for both (e.g. time since electrolysis).")
    spec = P.from_columns(layers, data, xrange=xr, name_fn=pretty, title=title, xlabel=xlabel, ylabel=ylabel,
                          y2label=y2label, xlog=xlog, ylog=ylog, x_is_time=is_time,
                          yrange=(ylo, yhi) if ylo is not None and yhi is not None else None)
    recipe = dict(kind="builder", layers=layers, title=title, xlog=xlog, ylog=ylog,
                  xrange=list(xr) if xr and not is_time else None)
    with right:
        _show_and_save(run, spec, default_name=f"{L1['dataset']}_{'_'.join(L1['ys'])}"[:60],
                       recipe=recipe)


def redraw(run: Path) -> None:
    idx = P.capture_index(run)
    capdir = run / "figures" / "figure_data"
    names = sorted(p.stem for p in capdir.glob("*.csv") if p.stem != "00_figure_index") \
        if capdir.is_dir() else []
    if not names:
        st.info("This run has no captured figure data (Settings → Figures and output → "
                "CAPTURE_FIGURE_DATA).")
        return
    want = ss.pop("explore_fig", None)
    if want in names:
        ss["rd_fig"] = want
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(border=True):
            fig_name = st.selectbox("Figure", names, key="rd_fig",
                                    format_func=lambda n: f"{C.topic(n)} · {n}")
            panels = P.capture_panels(run, fig_name)
            ax = st.selectbox("Panel", [p for p, _ in panels], format_func=dict(panels).get,
                              key=f"rd_ax_{fig_name}") if len(panels) > 1 else panels[0][0]
            png = run / "figures" / f"{fig_name}.png"
            if png.is_file():
                with st.expander("Original figure"):
                    st.image(C.preview(str(png), png.stat().st_mtime)[0], width="stretch")
        spec = P.from_capture(run, fig_name, ax)
        if spec is None:
            st.warning("This figure has no plottable data.")
            return
        meta = {}
        if idx is not None:
            m = idx[(idx["figure"] == fig_name) & (idx["axes"] == ax)]
            meta = m.iloc[0].to_dict() if len(m) else {}
        with st.container(border=True):
            st.markdown("**Range and axes**")
            k = f"rd_{fig_name}_{ax}"
            c1, c2 = st.columns(2)
            x0 = c1.number_input("X from", value=None, placeholder=f"{meta.get('xmin', 0):.4g}",
                                 key=k + "x0", format="%.6g")
            x1 = c2.number_input("X to", value=None, placeholder=f"{meta.get('xmax', 1):.4g}",
                                 key=k + "x1", format="%.6g")
            y0 = c1.number_input("Y from", value=None, placeholder=f"{meta.get('ymin', 0):.4g}",
                                 key=k + "y0", format="%.6g")
            y1 = c2.number_input("Y to", value=None, placeholder=f"{meta.get('ymax', 1):.4g}",
                                 key=k + "y1", format="%.6g")
            spec.xlog = c1.toggle("Log X", value=spec.xlog, key=k + "xl")
            spec.ylog = c2.toggle("Log Y", value=spec.ylog, key=k + "yl")
        with st.container(border=True):
            st.markdown("**Labels**")
            spec.title = st.text_input("Title", value=spec.title, key=k + "t")
            spec.xlabel = st.text_input("X label", value=spec.xlabel, key=k + "xlab")
            spec.ylabel = st.text_input("Y label", value=spec.ylabel, key=k + "ylab")
    if x0 is not None or x1 is not None:
        lo = x0 if x0 is not None else meta.get("xmin")
        hi = x1 if x1 is not None else meta.get("xmax")
        spec.xrange = (lo, hi)
        for t in spec.traces:          # drop points outside so autoscaled Y follows the range
            if t.mode in ("lines", "markers", "lines+markers") and lo is not None and hi is not None:
                keep = [(a, b) for a, b in zip(t.x, t.y) if a == a and lo <= a <= hi]
                t.x, t.y = [a for a, _ in keep], [b for _, b in keep]
    if y0 is not None or y1 is not None:
        spec.yrange = (y0 if y0 is not None else meta.get("ymin"), y1 if y1 is not None else meta.get("ymax"))
    with right:
        _show_and_save(run, spec, default_name=f"{fig_name}_custom",
                       recipe=dict(kind="redraw", figure=fig_name, axes=ax,
                                   xrange=list(spec.xrange) if spec.xrange else None))


def saved(run: Path, data: dict) -> None:
    recs = P.list_recipes()
    if not recs:
        st.info("No saved plots yet. In the Plot builder, use 'Save as a reusable plot' to keep "
                "a plot definition and apply it to any run.")
        return
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        p = st.selectbox("Saved plot", recs, format_func=lambda p: p.stem)
        rec = P.load_recipe(p)
        st.caption(f"Data: {', '.join(L['dataset'] for L in rec.get('layers', []))}")
        missing = [L["dataset"] for L in rec.get("layers", []) if L["dataset"] not in data]
        if missing:
            st.warning(f"This run has no {', '.join(missing)} table.")
        c1, c2 = st.columns(2)
        if c1.button("Edit in Plot builder", icon=":material/edit:", width="stretch"):
            ss.apply_recipe = rec
            ss.explore_mode = "Plot builder"
            st.rerun()
        if c2.button("Delete", icon=":material/delete:", width="stretch"):
            p.unlink()
            st.rerun()
    if missing:
        return
    spec = P.from_columns(rec["layers"], data, xrange=rec.get("xrange"), name_fn=pretty,
                          title=rec.get("title", ""),
                          xlabel=pretty(rec["layers"][0]["x"]),
                          ylabel=pretty(rec["layers"][0]["ys"][0]),
                          y2label=pretty(rec["layers"][1]["ys"][0]) if len(rec["layers"]) > 1 else "",
                          xlog=rec.get("xlog", False), ylog=rec.get("ylog", False))
    with right:
        _show_and_save(run, spec, default_name=p.stem, recipe=rec)


def _show_and_save(run: Path, spec: P.PlotSpec, default_name: str, recipe: dict,
                   save_dir: Path | None = None, key: str = "sv") -> None:
    n = sum(len(t.x) for t in spec.traces)
    if not spec.traces:
        st.info("Nothing to plot in this range.")
        return
    st.plotly_chart(P.to_plotly(spec, height=540), width="stretch", key=f"{key}_chart",
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3}})
    st.caption(f"{len(spec.traces)} series, {n:,} points. Drag to zoom, double-click to reset. "
               "The saved file is drawn in the publication style below.")
    with st.container(border=True):
        st.markdown("**Save this figure**")
        c1, c2, c3 = st.columns([2, 1, 1])
        size_name = c1.selectbox("Size", list(P.SIZES) + ["Custom"], index=1, key=f"{key}_size")
        fmt = c2.selectbox("Format", ["png", "pdf", "svg"], key=f"{key}_fmt")
        dpi = c3.number_input("DPI", 100, 1200, 300, step=50, key=f"{key}_dpi", disabled=fmt != "png")
        if size_name == "Custom":
            a, b = st.columns(2)
            size = (a.number_input("Width (in)", 1.0, 20.0, 5.0, key=f"{key}_w"),
                    b.number_input("Height (in)", 1.0, 20.0, 3.4, key=f"{key}_h"))
        else:
            size = P.SIZES[size_name]
        name = st.text_input("File name", value=default_name, key=f"{key}_name_{default_name}")
        safe = "".join(ch if ch.isalnum() or ch in "-_ ." else "_" for ch in name).strip() or "figure"
        c1, c2, c3 = st.columns(3)
        if c1.button("Prepare download", icon=":material/draft:", width="stretch", key=f"{key}_prep"):
            with st.spinner("Drawing…"):
                ss[f"export_{key}"] = (f"{safe}.{fmt}", P.export(spec, fmt, size, int(dpi)))
        if c2.button("Save to the run folder" if save_dir is None else "Save to results/_comparisons",
                     icon=":material/save:", width="stretch", key=f"{key}_savebtn"):
            out = save_dir or (run / "custom_figures")
            out.mkdir(exist_ok=True)
            (out / f"{safe}.{fmt}").write_bytes(P.export(spec, fmt, size, int(dpi)))
            (out / f"{safe}.json").write_text(json.dumps(
                dict(recipe=recipe, size_in=size, format=fmt, dpi=int(dpi),
                     saved=datetime.now().isoformat(timespec="seconds")), indent=2, default=str),
                encoding="utf-8")
            st.success(f"Saved to {out / f'{safe}.{fmt}'}")
        if recipe.get("kind") == "builder":
            with c3.popover("Save as a reusable plot", icon=":material/bookmark_add:", width="stretch"):
                rn = st.text_input("Name", value=safe, key=f"{key}_name")
                if st.button("Save", key=f"{key}_save"):
                    p = P.save_recipe(rn, recipe)
                    st.success(f"Saved. Apply it to any run under 'Saved plots' ({p.name}).")
        if ss.get(f"export_{key}"):
            fn, data = ss[f"export_{key}"]
            st.download_button(f"Download {fn}", data, file_name=fn, icon=":material/download:",
                               type="primary", key=f"{key}_dl")
