"""GC calibration: slopes and their repeatability from calibration-gas injections."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from edra import calibration as CAL
from edra.schema import LABELS
from edra.ui import common as C

ss = st.session_state


GAS_LABEL = {"GC_SLOPE_CO": "CO", "GC_SLOPE_H2": "H₂", "GC_SLOPE_CO2": "CO₂",
             "GC_SLOPE_CH4": "CH₄", "GC_SLOPE_C2H4": "C₂H₄"}


def page_calibration() -> None:
    C.header("GC calibration", "Keep every GC calibration as a dated set, and choose which one "
                               "a run uses: one set, or automatically the set in force on the "
                               "day of the experiment.")
    t_sets, t_fit = st.tabs(["Calibration sets", "Work out slopes from injections"])
    with t_sets:
        sets_tab()
    with t_fit:
        fit_tab()


@st.dialog("Delete this calibration set?")
def confirm_delete_set(s_: dict) -> None:
    st.markdown(f"**{CAL.label(s_)}**")
    st.caption("Runs already made keep the slopes they used (they are written in each run's "
               "settings_used.yaml). Later runs can no longer choose this set.")
    c1, c2 = st.columns(2)
    if c1.button("Delete", type="primary", icon=":material/delete:", width="stretch"):
        CAL.delete_set(s_["id"])
        if ss.cfg.get("GC_CALIBRATION") == s_["id"]:
            ss.cfg["GC_CALIBRATION"] = CAL.MANUAL
        ss.pop("cal_edit", None)
        ss.gen += 1
        st.rerun()
    if c2.button("Keep it", width="stretch"):
        st.rerun()


def sets_tab() -> None:
    sets = CAL.sets()
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Calibration used for runs**")
        C.calibration_choice(f"cal_choice_page_{ss.gen}", "Calibration used for runs",
                             label_visibility="collapsed")
        st.caption("The same choice as *GC calibration* under Settings → 3. Automatic takes, for "
                   "each experiment, the newest set measured on or before its first GC injection; "
                   "in a batch every experiment gets the set of its own date.")
        when = C.gc_date()
        if when is not None:
            st.caption(f"Experiment open now: **{Path(str(ss.cfg.get('EXPERIMENT_FOLDER') or '')).name}**, "
                       f"GC data from {when:%Y-%m-%d}.")
    with right:
        st.markdown(f"**Sets** · {len(sets)}")
        if not sets:
            st.info("No calibration sets yet. Add the first one below: the form starts from the "
                    "slopes now in the settings, so give them their date and a name.",
                    icon=":material/info:")
        else:
            df = pd.DataFrame([{"Date": x["date"], "Name": x["name"],
                                **{GAS_LABEL[o]: x["slopes"].get(o) for o in CAL.SLOPE_OPTIONS},
                                "± %": x.get("uncertainty_pct"), "Note": x.get("note", "")}
                               for x in sets])
            ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun",
                              selection_mode="single-row", key=f"cal_table_{ss.gen}",
                              height=min(360, 40 + 35 * len(df)),
                              column_config={GAS_LABEL[o]: st.column_config.NumberColumn(format="%.0f")
                                             for o in CAL.SLOPE_OPTIONS})
            rows = ev.selection.rows if ev and ev.selection else []
            if rows:
                sel = sets[rows[0]]
                c1, c2, c3 = st.columns(3)
                if c1.button("Use this set", type="primary", icon=":material/check:", width="stretch",
                             help="Runs use this set whatever the date of the experiment."):
                    ss.cfg["GC_CALIBRATION"] = sel["id"]
                    ss.gen += 1
                    st.rerun()
                if c2.button("Edit", icon=":material/edit:", width="stretch"):
                    ss.cal_edit = sel["id"]
                    st.rerun()
                if c3.button("Delete…", icon=":material/delete:", width="stretch"):
                    confirm_delete_set(sel)
            else:
                st.caption("Click a row to use, edit or delete a set. The newest is on top.")
    set_form(sets)


def set_form(sets: list[dict]) -> None:
    """Add a set by typing its numbers, or change one."""
    editing = next((x for x in sets if x["id"] == ss.get("cal_edit")), None)
    title = f"Edit {CAL.label(editing)}" if editing else "Add a calibration set"
    with st.expander(title, expanded=editing is not None or not sets, icon=":material/add_circle:"):
        st.caption("Type the slopes measured on that day (area per unit of concentration, as in the "
                   "settings). Leave 0 for a gas that was not calibrated: it keeps the slope typed "
                   "in the settings.")
        with st.form(f"cal_form_{editing['id'] if editing else 'new'}_{ss.gen}"):
            c1, c2 = st.columns([1, 2])
            when = c1.date_input("Date of the calibration",
                                 value=date.fromisoformat(editing["date"]) if editing else date.today())
            name = c2.text_input("Name", value=editing["name"] if editing else "",
                                 placeholder="e.g. cylinder A, after column change")
            cols = st.columns(len(CAL.SLOPE_OPTIONS))
            slopes = {}
            for col, o in zip(cols, CAL.SLOPE_OPTIONS):
                start = (editing["slopes"].get(o, 0.0) if editing
                         else float(ss.cfg.get(o) or 0.0))
                slopes[o] = col.number_input(f"Slope {GAS_LABEL[o]}", min_value=0.0, value=float(start),
                                             format="%.10g", step=None)
            c1, c2, c3 = st.columns([1, 1, 2])
            u = c1.number_input("Uncertainty of the slopes (%)", min_value=0.0, max_value=50.0,
                                value=float((editing or {}).get("uncertainty_pct") or 0.0), format="%.4g",
                                help="Relative standard uncertainty, e.g. the repeatability of the "
                                     "calibration injections. 0 = leave the setting as it is. When "
                                     "above 0, a run with this set uses it for the ± of each FE.")
            pct = c2.checkbox("Slopes give percent", help="Untick if the slopes give a mole fraction.",
                              value=bool((editing or {}).get("slope_is_percent",
                                                             ss.cfg.get("GC_SLOPE_IS_PERCENT", True))))
            note = c3.text_input("Note", value=(editing or {}).get("note", ""))
            b1, b2 = st.columns([1, 4])
            save = b1.form_submit_button("Save the set", type="primary", icon=":material/save:")
            cancel = b2.form_submit_button("Cancel") if editing else False
        if cancel:
            ss.pop("cal_edit", None)
            st.rerun()
        if save:
            try:
                keep = {k: v for k, v in (editing or {}).items()
                        if k in ("source", "gas_pct", "repeatability_pct", "n_injections")}
                p = CAL.save_set(name, when, slopes, uncertainty_pct=u or None, slope_is_percent=pct,
                                 note=note, extra=keep, replace_id=editing["id"] if editing else None)
            except CAL.CalibrationError as e:
                st.error(str(e))
                return
            if editing and ss.cfg.get("GC_CALIBRATION") == editing["id"]:
                ss.cfg["GC_CALIBRATION"] = p.stem
            ss.pop("cal_edit", None)
            ss.gen += 1
            st.toast(f"Saved {p.name}", icon=":material/check:")
            st.rerun()
    st.caption("Sets are small files in config/calibrations/ of the app folder. Keep that folder "
               "when you update the app, and copy it to share calibrations with a colleague.")


def fit_tab() -> None:
    unit = "%" if ss.cfg.get("GC_SLOPE_IS_PERCENT", True) else "mole fraction"
    st.markdown("**1 · The injections**")
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    src = c1.text_input("Folder of GC .txt files of the calibration gas (or a parsed GC table .csv)",
                        value=ss.get("cal_src", ""), placeholder=r"e.g. D:\Data\GC calibration 2026-07-01")
    if c2.button("Read", icon=":material/upload_file:", width="stretch", disabled=not src.strip()):
        try:
            ss.cal_table = CAL.load_injections(src.strip().strip('"'))
            ss.cal_src = src.strip().strip('"')
        except Exception as e:
            ss.pop("cal_table", None)
            st.error(str(e))
    tab = ss.get("cal_table")
    if tab is None:
        st.caption("Each file is one injection. Injections of several concentrations can be mixed: "
                   "you give each row its concentration in the next step.")
        return

    st.markdown(f"**2 · What is in the calibration gas** ({unit}; leave 0 for a gas that is not in it)")
    gases = [g for g, col, _ in CAL.GASES if col in tab]
    cols = st.columns(len(gases))
    comp = {g: cols[i].number_input(g, min_value=0.0, value=float(ss.get(f"cal_c_{g}", 0.0)),
                                    format="%.6g", key=f"cal_c_{g}") for i, g in enumerate(gases)}
    ed = tab.copy()
    ed.insert(0, "use", True)
    for g in gases:
        ed[f"{g} ({unit})"] = comp[g]
    st.caption("Untick an injection to leave it out (e.g. the first one after changing the gas). "
               "For several calibration levels, edit the concentration of the rows that differ.")
    ed = st.data_editor(ed, hide_index=True, width="stretch", height=min(420, 80 + 35 * len(ed)),
                        disabled=[c for c in ed.columns if c != "use" and not c.endswith(f"({unit})")],
                        key=f"cal_ed_{ss.get('cal_src')}_{'_'.join(f'{v:g}' for v in comp.values())}")
    used = ed[ed["use"]].reset_index(drop=True)
    known = {g: used[f"{g} ({unit})"].to_numpy(float) for g in gases if used[f"{g} ({unit})"].gt(0).any()}
    if used.empty or not known:
        st.info("Enter the concentration of at least one gas.", icon=":material/info:")
        return
    res = CAL.fit(used, known)
    if res.empty:
        st.warning("No injection has both a peak and a concentration.")
        return

    st.markdown("**3 · The slopes**")
    cmp_ = CAL.compare_with_settings(res, ss.cfg)
    show = pd.DataFrame({
        "Gas": cmp_["gas"], "Injections": cmp_["n"], "Levels": cmp_["levels"],
        f"Slope (area per {unit})": cmp_["slope"].round(1),
        "Repeatability (RSD %)": cmp_["rsd_pct"].round(2),
        "R² (several levels)": cmp_["r2"].round(5),
        "Slope in the settings": cmp_["in_settings"], "Change (%)": cmp_["change_pct"].round(2)})
    st.dataframe(show, hide_index=True, width="stretch")
    big = cmp_[cmp_["change_pct"].abs() > 5]
    if len(big):
        st.warning("The slope of " + ", ".join(big["gas"]) + " differs by more than 5 % from the "
                   "one in the settings. Every concentration, and so every FE, of that gas "
                   "changes by the same percentage.", icon=":material/warning:")
    if cmp_["n"].min() < 3:
        st.caption("With fewer than 3 injections the repeatability is a rough number.")
    u = CAL.suggested_uncertainty(res)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        set_u = st.checkbox(f"Also set the GC calibration uncertainty to {u:g} % (the largest "
                            f"repeatability above)", value=u is not None, disabled=u is None)
        if st.button("Use these slopes in the settings", type="primary", icon=":material/check:"):
            for r in cmp_.itertuples():
                ss.cfg[r.option] = float(r.slope)
            if set_u and u is not None:
                ss.cfg["U_GC_CALIBRATION_PCT"] = u
            ss.gen += 1
            st.success("Settings updated: " + ", ".join(LABELS.get(o, o) for o in cmp_["option"])
                       + (f"; calibration uncertainty {u:g} %" if set_u and u is not None else "")
                       + ". They apply from the next run; save them as a preset to keep them.")
    with c2:
        name = st.text_input("Name of this calibration", placeholder="e.g. cylinder A, after column change")
        when = st.date_input("Date of the calibration", value=date.today())
        if st.button("Save as a calibration set", icon=":material/save:", disabled=not name.strip()):
            comp_rec = {g: (float(v[0]) if len(set(np.round(v, 9))) == 1 else v) for g, v in known.items()}
            p = CAL.save_record(name, res, comp_rec, when.isoformat(), source=ss.get("cal_src", ""),
                                uncertainty_pct=u if set_u else None,
                                slope_is_percent=bool(ss.cfg.get("GC_SLOPE_IS_PERCENT", True)))
            ss.gen += 1
            st.success(f"Saved {p.name}. It is now in the list on the Calibration sets tab.")
