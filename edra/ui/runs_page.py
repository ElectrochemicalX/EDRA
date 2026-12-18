"""Runs: every analysis made so far, in one table. Mark the one that counts,
add a note, compare the settings of two runs, or delete a run."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

from edra import compare, config, products as PR, runner
from edra.schema import LABELS
from edra.ui import common as C
from edra.ui.workflow import PAGES

ss = st.session_state


def _row(run: Path) -> dict:
    m = compare.metrics(run)
    t = compare.target_of(m)              # the main product: CO, or C2H4 for a Cu run
    note = C.run_note(run)
    info = C.run_info(run)
    return {"★": "★" if note["final"] else "", "Experiment": run.parent.name,
            "Run": C.run_label(run).split(" · ")[1],
            "Product": PR.label(t), "FE (%)": m.get(f"FE_{t}_mean"),
            "FE total (%)": m.get("FE_total_mean"),
            "Flagged": m.get("n_flagged"), "CO₂ per e⁻": m.get("CO2_per_e_flow"),
            "Degraded steps": m.get("n_degraded"), "Note": note["note"],
            "Version": info.get("app_version", ""), "_path": str(run)}


def _size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


@st.dialog("Delete this run?")
def confirm_delete(run: Path) -> None:
    st.markdown(f"**{C.run_label(run)}**")
    st.code(str(run), language=None)
    st.caption(f"{_size_mb(run):.0f} MB: figures, tables, workbooks, the report and the record "
               "of its settings. The raw data of the experiment is not touched. This cannot be "
               "undone.")
    if C.run_note(run)["final"]:
        st.warning("This run is marked as final.")
    c1, c2 = st.columns(2)
    if c1.button("Delete", type="primary", icon=":material/delete:", width="stretch"):
        root = runner.RESULTS_DIR.resolve()
        target = run.resolve()
        if root in target.parents and (target / "settings_used.yaml").is_file():
            shutil.rmtree(target)
            try:                                   # an experiment with no run left
                target.parent.rmdir()
            except OSError:
                pass
        if str(ss.get("run_sel")) == str(run):
            ss.run_sel = ss.last_run = None
        st.cache_data.clear()
        st.rerun()
    if c2.button("Keep it", width="stretch"):
        st.rerun()


def settings_diff(run: Path, others: list[Path]) -> None:
    other = st.selectbox("Compare its settings with", others, format_func=C.run_title,
                         index=None, placeholder="Choose another run")
    if other is None:
        return
    try:
        a, b = (config.load(r / "settings_used.yaml") for r in (run, other))
    except config.ConfigError as e:
        st.error(str(e))
        return
    d = config.diff(a, b)
    if not d:
        st.success("Both runs used the same settings (apart from the data files).",
                   icon=":material/check_circle:")
        return
    st.caption(f"{len(d)} option(s) differ.")
    st.dataframe(pd.DataFrame([{"Option": LABELS.get(k, k), "Name": k,
                                C.run_label(run): C.yaml_text(x), C.run_label(other): C.yaml_text(y)}
                               for k, x, y in d]), hide_index=True, width="stretch")


def page_runs() -> None:
    C.header("Runs", "Every analysis made so far. Select a run to open it, mark it as the "
                     "final one, add a note, compare its settings or delete it.")
    rs = C.runs()
    if not rs:
        st.info("No runs yet.", icon=":material/info:")
        st.page_link(PAGES["Run"], label="Go to Run", icon=":material/play_circle:")
        return
    c1, c2, c3 = st.columns([2, 1, 3], vertical_alignment="bottom")
    exps = sorted({r.parent.name for r in rs})
    exp = c1.selectbox("Experiment", ["All experiments"] + exps)
    only_final = c2.toggle("Final only", value=False)
    df = pd.DataFrame([_row(r) for r in rs])
    if exp != "All experiments":
        df = df[df["Experiment"] == exp]
    if only_final:
        df = df[df["★"] == "★"]
    c3.caption(f"{len(df)} run(s) in {df['Experiment'].nunique()} experiment(s). "
               "Click a row to select it.")
    if df.empty:
        st.info("No run matches.")
        return
    df = df.reset_index(drop=True)
    ev = st.dataframe(df.drop(columns="_path"), hide_index=True, width="stretch",
                      on_select="rerun", selection_mode="single-row", key="runs_table",
                      column_config={"Product": st.column_config.TextColumn(
                                         help="The main product of the run: CO, or C₂H₄ for a Cu "
                                              "catalyst. “FE (%)” is its mean Faradaic efficiency."),
                                     "FE (%)": st.column_config.NumberColumn(format="%.1f"),
                                     "FE total (%)": st.column_config.NumberColumn(format="%.1f"),
                                     "CO₂ per e⁻": st.column_config.NumberColumn(format="%.2f")})
    rows = ev.selection.rows if ev and ev.selection else []
    if not rows:
        st.caption("No run selected.")
        return
    run = Path(df.loc[rows[0], "_path"])
    note = C.run_note(run)
    st.subheader(C.run_title(run))
    a, b = st.columns([3, 2], gap="large")
    with a:
        c1, c2, c3 = st.columns(3)
        if c1.button("Open in Results", type="primary", icon=":material/bar_chart:", width="stretch"):
            C.select_run(run)
            st.switch_page(PAGES["Results"])
        if c2.button("Use its settings", icon=":material/settings_backup_restore:", width="stretch",
                     help="Load the settings of this run, e.g. to repeat it or change one option."):
            C.replace_values(config.load(run / "settings_used.yaml"), f"run {run.name}")
            C.clear_report()
            st.toast("Settings loaded.", icon=":material/check:")
        if c3.button("Delete…", icon=":material/delete:", width="stretch"):
            confirm_delete(run)
        final = st.toggle("Final: the run to use for the paper", value=note["final"],
                          key=f"final_{run}")
        txt = st.text_input("Note", value=note["note"], key=f"note_{run}",
                            placeholder="e.g. repeated with the corrected GC slopes")
        if final != note["final"] or txt != note["note"]:
            C.set_run_note(run, final=final, note=txt)
            st.rerun()
        st.caption(str(run))
    with b:
        settings_diff(run, [r for r in rs if r != run])
