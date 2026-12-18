"""Workflow pages: Overview, Data, Settings, Run."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from edra import config, products as PR, runner
from edra.schema import ESSENTIAL, MANAGED, SECTIONS, section_of
from edra.ui import common as C

ss = st.session_state


# ═════════════════════════════════════════════════════════════════
#  Overview
# ═════════════════════════════════════════════════════════════════
def page_overview() -> None:
    C.header("Overview", "EDRA analyses a CO₂ electrolysis experiment in four steps. Each step shows "
                         "what is done; click one to go there.")
    C.stepbar(PAGES, "")
    from edra import batch
    job = batch.active()
    if job:
        st.info(f"An analysis is running in the background: {Path(job['folder']).name}.",
                icon=":material/sync:")
        st.page_link(PAGES["Run"], label="Show its progress", icon=":material/monitoring:")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Experiments")
        cur = str(ss.cfg.get("EXPERIMENT_FOLDER") or "")
        rec = C.recent_folders()
        if not rec:
            st.caption("No experiment opened yet. Start with step 1 and choose the folder "
                       "that holds the data of one experiment.")
        for f in rec[:6]:
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.markdown(("**" + Path(f).name + "**  \n" if f == cur else Path(f).name + "  \n")
                        + f"<span class='subtle'>{f}</span>", unsafe_allow_html=True)
            if f == cur:
                c2.caption("open")
            elif c2.button("Open", key=f"open_{f}", width="stretch"):
                C.open_experiment(f)
                ss.gen += 1
                C.clear_report()
                st.switch_page(PAGES["Data"])
        st.page_link(PAGES["Data"], label="Open another experiment folder",
                     icon=":material/create_new_folder:")
    with right:
        run = C.current_run()
        if run:
            st.subheader("Latest results")
            st.caption(C.run_title(run))
            summary_cards(run, compact=True)
            c1, c2, c3 = st.columns(3)
            c1.page_link(PAGES["Results"], label="Open the results", icon=":material/bar_chart:")
            c2.page_link(PAGES["Explore"], label="Make a plot", icon=":material/insights:")
            c3.page_link(PAGES["Runs"], label="All runs", icon=":material/history:")
        else:
            st.subheader("Results")
            st.caption("Nothing yet: the key numbers of the latest run appear here.")


def summary_cards(run: Path, compact: bool = False) -> None:
    s = C.fe_summary(run)
    info = C.run_info(run)
    figs = run / "figures"
    avg = (f"Mean of the {s.get('n_used', 0)} GC points that count in the averages: those without "
           "a quality flag, unless chosen otherwise under Results → Summary")
    pct = lambda k: f"{s[k]:.1f} %" if k in s else "–"
    prods = s.get("products") or ["CO", "H2"]
    tgt = s.get("target", "CO")
    hydrocarbons = tgt != "CO"                 # a Cu run: C2H4 leads, CO is one of four
    cards = [("FE points", s.get("n_fe", 0),
              f"GC injections with a Faradaic efficiency, of {s.get('n_gc', 0)} GC injections")]
    if hydrocarbons:
        cards = [(f"Mean FE {PR.label(tgt)}", pct(f"FE_{tgt}"),
                  avg + ". C₂H₄ is the C₂₊ product the GC measures."),
                 (f"Peak FE {PR.label(tgt)}", pct(f"FE_{tgt}_max"),
                  "The highest single GC point that counts in the averages.")]
        cards += [(f"Mean FE {PR.label(k)}", pct(f"FE_{k}"), avg) for k in prods if k != tgt]
        cards.append(("FE total (gas)", pct("FE_total"),
                      avg + ". Gas products only: ethanol, acetate, propanol and formate stay "
                      "in the liquid and are not measured by the GC, so this is below 100 % by "
                      "their share."))
        tail = [("FE points", s.get("n_fe", 0),
                 f"GC injections with a Faradaic efficiency, of {s.get('n_gc', 0)} GC injections")]
    else:
        cards += [(f"Mean FE {PR.label(k)}", pct(f"FE_{k}"), avg) for k in prods]
        cards.append(("Mean FE total", pct("FE_total"), avg))
        tail = []
    tail.append(("Duration", f"{s['hours']:.1f} h" if "hours" in s else "–", None))
    if "n_flagged" in s:
        tail.append(("Flagged", s["n_flagged"],
                     "GC points with a quality flag. "
                     + "; ".join(f"{k}: {v}" for k, v in s.get("flags", {}).items())
                     + (f". {s['n_excluded']} excluded from FE (QC_EXCLUDE)." if s.get("n_excluded") else
                        ". None excluded; see Settings → QC_EXCLUDE.")))
    else:
        tail.append(("Figures", len(list(figs.glob("*.png"))), None))
    if not hydrocarbons:
        cards, tail = cards + tail, []
    per_row = 3 if compact else 6
    for group in (cards, tail):
        for i in range(0, len(group), per_row):
            for col, (lab, val, tip) in zip(st.columns(per_row), group[i:i + per_row]):
                col.metric(lab, val, help=tip)
    warn = info.get("warnings_after_run", []) + info.get("warnings_before_run", [])
    deg = info.get("degraded", [])
    c1, c2 = st.columns(2)
    if warn:
        with c1.expander(f"{len(warn)} data warning(s)", icon=":material/warning:"):
            for w in warn:
                st.warning(w)
    if deg:
        with c2.expander(f"{len(deg)} degraded step(s): results made with a fallback, skipped "
                         f"or failed", icon=":material/report:"):
            st.caption("Each line is something the analysis could not do the intended way. "
                       "Check whether it affects the results you use.")
            for d in deg:
                st.markdown(f"- {d}")
    elif "degraded" in info:
        c2.success("No degraded steps: every step ran as intended.", icon=":material/verified:")


# ═════════════════════════════════════════════════════════════════
#  Data
# ═════════════════════════════════════════════════════════════════
def page_data() -> None:
    C.header("Data", "The folder that holds one experiment: ADM, MFC, pH, conductivity, the "
                     "GC table (or a GC folder of Shimadzu .txt files) and the potentiostat data: "
                     "an EC folder of EC-Lab .mpt files (zips are opened automatically), or an "
                     "Electrochemical folder of the text files a Metrohm NOVA procedure exports.")
    C.stepbar(PAGES, "Data")
    browse = C.can_browse()
    c1, c2, c3 = st.columns([6, 1.2, 1.2] if browse else [6, 0.01, 1.2], vertical_alignment="bottom")
    folder = c1.text_input("Experiment folder", value=ss.cfg.get("EXPERIMENT_FOLDER") or "",
                           key=f"folder_{ss.gen}",
                           help="Paste the path, e.g. from the Windows Explorer address bar, or "
                                "use Browse. A relative path is read from the app folder.")
    if C.open_experiment(folder):
        st.rerun()        # the sidebar and the steps above were drawn for the experiment before
    no_dialog = None
    if browse and c2.button("Browse…", icon=":material/folder_open:", width="stretch",
                            help="Opens this computer's folder dialog. It can take a moment and may "
                                 "open behind the browser window: look for it on the taskbar."):
        got, no_dialog = C.pick_path("folder", ss.cfg.get("EXPERIMENT_FOLDER"))
        if got:
            C.open_experiment(got)
            ss.gen += 1
            C.clear_report()
            st.rerun()
    if c3.button("Check again", icon=":material/refresh:", width="stretch"):
        C.clear_report()
    if no_dialog:
        st.error("The folder dialog could not be opened on this computer, so paste the path of the "
                 "folder into the box instead (in Windows Explorer: click the address bar and copy it).  \n"
                 f"Reason: {no_dialog}", icon=":material/error:")
    rec = [f for f in C.recent_folders() if f != (ss.cfg.get("EXPERIMENT_FOLDER") or "")]
    if rec:
        pick = st.pills("Recent", rec[:6], format_func=lambda f: Path(f).name,
                        key=f"recent_{ss.gen}", help="Experiments opened before")
        if pick:
            C.open_experiment(pick)
            ss.gen += 1
            C.clear_report()
            st.rerun()
    rep = C.report()
    for e in rep.errors:
        st.error(e, icon=":material/error:")
    if not rep.sources:
        st.info("Choose the folder of one experiment to see which files were found.",
                icon=":material/info:")
        return
    C.remember_folder(ss.cfg.get("EXPERIMENT_FOLDER") or "")
    experiment_details(rep.folder)
    liquid_products_editor(rep.folder)
    if rep.nova:
        nova_panel(rep)
    found = sum(1 for s in rep.sources.values() if s.path or s.files)
    starts = [s.start for s in rep.sources.values() if s.start]
    ends = [s.end for s in rep.sources.values() if s.end]
    m = st.columns(4)
    m[0].metric("Controlled by", rep.proc["headline"] if rep.proc else (rep.procedure.split(" (")[0] or "–"),
                help=C.procedure_help(rep))
    m[1].metric("Instruments found", f"{found} / {len(rep.sources)}")
    m[2].metric("Time span", f"{(max(ends) - min(starts)).total_seconds() / 3600:.1f} h"
                if starts and ends else "–")
    m[3].metric("Warnings", len(rep.warnings))
    cal_info, cal_err = C.calibration_preview()
    if cal_err:
        st.error(cal_err, icon=":material/error:")
        st.page_link(PAGES["Calibration"], label="Open GC calibration", icon=":material/straighten:")
    elif cal_info:
        from edra import calibration as CAL
        st.caption(CAL.describe(cal_info) + ".")
    for w in rep.warnings:
        st.warning(w, icon=":material/warning:")
    if not rep.warnings and not rep.errors:
        st.success("All files found and their time spans line up.", icon=":material/check_circle:")
    procedure_panel(rep)
    st.subheader("Time coverage")
    st.caption(f"When each instrument recorded data. A gap in {'NOVA' if rep.nova else 'EC-Lab'} "
               "while GC was still sampling means those GC points get no current.")
    timeline(rep)
    st.subheader("Files")
    st.dataframe(rep.table(), hide_index=True, width="stretch")
    file_choices(rep)
    potentiostat_csv(rep)
    C.next_step(PAGES, "Settings", "Next: check the settings",
                "The files are found. Next, check the cell area, GC slopes and the other options.")


FILE_ROWS = [("adm", "Outlet flow (ADM)"), ("mfc", "Mass flow controller (MFC)"),
             ("cond", "Conductivity"), ("ph", "pH"), ("gc", "GC table")]
AUTO, OTHER = "(automatic)", "(another file)"


def file_choices(rep) -> None:
    """Choose by hand the file of an instrument: for a file whose name the app
    does not recognise, or when several files fit. A file in the experiment
    folder is stored by its name, any other file by its full path."""
    import file_finder as FF                       # engine module (on the path via edra.data_check)
    from edra import data_check as DC
    by_hand = [label for key, label in FILE_ROWS if ss.cfg.get(DC.SETTING_FOR[key])]
    several = [s for s in rep.sources.values() if not s.chosen and len(s.candidates) > 1]
    title = "Choose the files yourself" + (f" · {len(by_hand)} chosen by hand" if by_hand else "")
    with st.expander(title, icon=":material/rule_folder:",
                     expanded=bool(by_hand or several or not rep.sources["adm"].path)):
        st.caption("Each file is found by its name (for example an Excel or CSV file with ADM in its "
                   "name). If a file is named differently, or several fit, choose it here. The choice "
                   "applies to this experiment folder and goes back to automatic when you open another.")
        for key, label in FILE_ROWS:
            setting, src = DC.SETTING_FOR[key], rep.sources[key]
            names = DC.choosable(rep.folder, key)
            cur = ss.cfg.get(setting) or None
            here = None                             # the chosen file, if it is one of the folder's files
            if cur:
                p = config.resolve_file(cur, rep.folder)
                here = p.name if p.parent == rep.folder and p.name in names else None
            if key == "gc" and rep.gc_raw_dir is not None and not cur:
                found = f"the {len(src.files)} raw .txt files in the GC folder"
            else:
                found = src.candidates[0].name if src.candidates else "no file found"
            options = [AUTO] + names + [OTHER]
            index = 0 if not cur else options.index(here) if here else len(options) - 1
            pick = st.selectbox(label, options, index=index, key=f"file_{key}_{ss.gen}_{rep.folder}",
                                format_func=lambda o, found=found: (
                                    f"Automatic: {found}" if o == AUTO else
                                    "Another file (give its path)" if o == OTHER else o))
            new = cur
            if pick == AUTO:
                new = None
            elif pick != OTHER:
                new = pick
            else:
                c1, c2 = st.columns([6, 1.2], vertical_alignment="bottom")
                typed = c1.text_input(f"Path of the file for {label}", value="" if here or not cur else str(cur),
                                      key=f"path_{key}_{ss.gen}_{rep.folder}",
                                      placeholder=r"e.g. C:\Data\260707-B-2-R0\ADM 2.xlsx")
                new = typed.strip().strip('"') or (cur if not here else None)
                if C.can_browse() and c2.button("Browse…", key=f"browse_{key}_{ss.gen}", icon=":material/folder_open:",
                                                width="stretch"):
                    got, no_dialog = C.pick_path("file", str(rep.folder), f"Choose the file: {label}",
                                                 FF.EXTENSIONS[key])
                    if got:                         # a file of this folder is kept by its name
                        ss.cfg[setting] = Path(got).name if Path(got).parent == rep.folder else got
                        ss.gen += 1                 # the boxes show the chosen file
                        st.rerun()
                    elif no_dialog:
                        st.error("The file dialog could not be opened on this computer, so paste the path "
                                 f"of the file into the box instead.  \nReason: {no_dialog}",
                                 icon=":material/error:")
            if new != cur:
                ss.cfg[setting] = new
                st.rerun()
            if cur and not config.resolve_file(cur, rep.folder).is_file():
                st.warning(f"{label}: this file does not exist: {config.resolve_file(cur, rep.folder)}",
                           icon=":material/warning:")
        if not rep.sources["adm"].path:             # the outlet-flow file was not saved: one value instead
            st.divider()
            had = ss.cfg.get("OUTLET_FLOW_SINGLE_SCCM")
            had = float(had) if isinstance(had, (int, float)) and not isinstance(had, bool) and had > 0 else None
            one = st.number_input(
                "The outlet-flow file was not saved? One outlet-flow value for the whole run (sccm)",
                value=had, min_value=0.0, step=None, format="%.4g", placeholder="for example 20",
                key=f"oneflow_{ss.gen}_{rep.folder}",
                help="Used only while this experiment has no outlet-flow file. Every GC point gets "
                     "this flow, so the Faradaic efficiency assumes that the outlet flow did not "
                     "change during the run. It does change when CO₂ is consumed or crosses the "
                     "membrane, so the FE is less exact than with a recorded flow, and the carbon "
                     "balance from the flow means nothing. Leave it empty to make no FE.")
            new_one = float(one) if one else None
            if new_one != had:
                ss.cfg["OUTLET_FLOW_SINGLE_SCCM"] = new_one
                st.rerun()


CSV_FOLDER = "EC_csv"
ZIP_LIMIT_MB = 300          # above this the CSV files are only written to the folder


def csv_folder(folder: Path) -> Path:
    """Where the CSV copies of the potentiostat files go: next to the data, or
    in the app's results folder when the experiment folder cannot be written to."""
    d = folder / CSV_FOLDER
    try:
        d.mkdir(exist_ok=True)
        probe = d / ".write_test"
        probe.write_bytes(b"x")
        probe.unlink()
        return d
    except OSError:
        return runner.RESULTS_DIR / folder.name / CSV_FOLDER


def zip_of(paths: list[str]) -> bytes:
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            if Path(p).is_file():
                z.write(p, Path(p).name)
    return buf.getvalue()


def potentiostat_csv(rep) -> None:
    """The EC-Lab .mpt files of the experiment as CSV tables, for plotting in
    Origin, Excel or a script (engine/mpt_export.py)."""
    files = [] if rep.nova else list(rep.sources["ec"].files)
    if not files:
        return
    import mpt_export as ME                        # engine module (on the path via edra.data_check)
    with st.expander("Potentiostat files as CSV (for Origin or Excel)", icon=":material/table_view:"):
        st.caption("Writes the table of each EC-Lab .mpt file as a CSV file with one row of column "
                   "names: the numbers as they are, nothing recalculated. The settings block of each "
                   "file is kept next to it as a text file.")
        size = {p.name: p.stat().st_size / 1e6 for p in files if p.is_file()}
        names = [p.name for p in files if p.name in size]
        picked = st.multiselect("Files", names, default=names, key=f"mptcsv_files_{ss.gen}_{rep.folder}",
                                format_func=lambda n: f"{n} · {size[n]:.1f} MB")
        c1, c2 = st.columns(2)
        cols = c1.radio("Columns", ["all", "main"], key=f"mptcsv_cols_{ss.gen}",
                        format_func={"all": "All columns of the file",
                                     "main": "Main columns only (time, potential, current, impedance, cycle)"}.get)
        stamp = c2.checkbox("Add a date and time column", value=True, key=f"mptcsv_time_{ss.gen}",
                            help="The start of the acquisition plus time/s, as the first column, so "
                                 "that different files and the GC injections share one clock.")
        key = f"mptcsv_done_{rep.folder}"
        if st.button("Convert to CSV", type="primary", icon=":material/table_view:", disabled=not picked):
            out = csv_folder(rep.folder)
            bar = st.progress(0.0, text="Converting…")
            done = ME.convert_many([p for p in files if p.name in picked], out, cols, stamp,
                                   progress=lambda i, n, name: bar.progress(i / n, text=name))
            bar.empty()
            ss[key] = dict(folder=str(out), rows=[
                dict(file=r["source"].name, csv=str(r.get("csv") or ""), header=str(r.get("header") or ""),
                     error=r.get("error", ""), rows=r.get("rows"), columns=len(r.get("columns", [])),
                     mb=r.get("bytes", 0) / 1e6, technique=r.get("technique", "")) for r in done])
        got = ss.get(key)
        if not got:
            st.caption(f"The CSV files will be written to `{rep.folder / CSV_FOLDER}`.")
            return
        good = [r for r in got["rows"] if not r["error"]]
        for r in got["rows"]:
            if r["error"]:
                st.warning(f"{r['file']} was not converted: {r['error']}", icon=":material/warning:")
        if good:
            st.success(f"{len(good)} file(s) written to `{got['folder']}`", icon=":material/check_circle:")
            st.dataframe(pd.DataFrame([{"CSV file": Path(r["csv"]).name, "Technique": r["technique"],
                                        "Rows": r["rows"], "Columns": r["columns"],
                                        "Size (MB)": round(r["mb"], 2)} for r in good]),
                         hide_index=True, width="stretch")
            total = sum(r["mb"] for r in good)
            paths = [r[k] for r in good for k in ("csv", "header") if r[k]]
            if total <= ZIP_LIMIT_MB:
                st.download_button(f"Download them as one zip ({total:.0f} MB before zipping)",
                                   lambda: zip_of(paths), file_name=f"{rep.folder.name}_EC_csv.zip",
                                   mime="application/zip", icon=":material/download:", on_click="ignore")
            else:
                st.caption(f"Together they are {total:.0f} MB, too large to hand over through the "
                           "browser: take them from the folder above.")


def experiment_details(folder: Path) -> None:
    """Form for experiment.yaml (sample, catalyst, membrane, conditions...)."""
    from edra import metadata as M
    meta = M.load(folder)
    filled = sum(1 for k, *_ in M.FIELDS if meta.get(k) not in (None, "", []))
    title = (f"Experiment details · {filled} of {len(M.FIELDS)} filled" if filled
             else "Experiment details · not filled in yet")
    with st.expander(title, icon=":material/edit_note:", expanded=False):
        st.caption(f"Saved as {M.FILENAME} in the experiment folder and copied into every run. "
                   "The Compare page can group and plot runs by these values.")
        with st.form(f"meta_{folder}"):
            vals = {}
            cols = st.columns(3)
            for i, (k, label, kind, unit, help_) in enumerate(M.FIELDS):
                col = cols[i % 3] if kind != "long" else st
                lab = f"{label} ({unit})" if kind == "number" and unit else label
                cur = meta.get(k)
                if kind == "number":
                    vals[k] = col.number_input(lab, value=float(cur) if isinstance(cur, (int, float)) else None,
                                               help=help_ or None, format="%.6g")
                elif kind == "choice":
                    opts = ["—"] + list(unit)
                    vals[k] = col.selectbox(lab, opts, index=opts.index(cur) if cur in opts else 0)
                    vals[k] = None if vals[k] == "—" else vals[k]
                elif kind == "tags":
                    txt = col.text_input(lab, value=", ".join(cur) if isinstance(cur, list) else (cur or ""),
                                         help=help_ or None)
                    vals[k] = [t.strip() for t in txt.split(",") if t.strip()]
                elif kind == "long":
                    vals[k] = st.text_area(lab, value=cur or "", height=80)
                else:
                    vals[k] = col.text_input(lab, value=str(cur or ""), help=help_ or None) or None
            if st.form_submit_button("Save experiment details", icon=":material/save:"):
                extra = {k: v for k, v in meta.items() if k not in vals}
                p = M.save(folder, {**vals, **extra})
                st.success(f"Saved {p}")


LIQUID_COLUMNS = {"Product": "product", "FE (%)": "fe_pct", "Amount (µmol)": "amount_umol",
                  "Concentration (mM)": "conc_mM", "Volume (mL)": "volume_mL"}


def liquid_rows(table) -> list[dict]:
    """The editor's table as entries for liquid_products.yaml: rows with a
    product and at least one number."""
    out = []
    for _, r in table.iterrows():
        name = r.get("Product")
        if not isinstance(name, str) or not name.strip():
            continue
        row = {"product": name.strip()}
        for col, key in LIQUID_COLUMNS.items():
            v = r.get(col)
            if key != "product" and isinstance(v, (int, float)) and v == v:
                row[key] = float(v)
        if len(row) > 1:
            out.append(row)
    return out


def _same_liquids(a: list[dict], b: list[dict]) -> bool:
    """The same entries, whatever the spelling of the product ('ethanol' = 'Ethanol' = 'EtOH')."""
    def norm(rows):
        out = []
        for r in rows:
            q = PR.liquid(r.get("product"))
            name = q.key if q else str(r.get("product") or "").strip().lower()
            out.append((name, tuple(sorted((k, round(float(v), 9)) for k, v in r.items() if k != "product"))))
        return out
    return norm(a) == norm(b)


def liquid_products_editor(folder: Path) -> None:
    """Liquid products of the experiment (NMR, HPLC): the GC does not see them."""
    from edra import metadata as M
    import liquid_products as LP                     # engine module (on the path via edra.products)
    cur = M.liquids(folder)
    n = len(cur["products"])
    title = f"Liquid products (NMR, HPLC) · {n} entered" if n else "Liquid products (NMR, HPLC) · none entered"
    with st.expander(title, icon=":material/science:", expanded=False):
        st.markdown(
            "The GC only measures the gas. If you quantified the liquid (ethanol, acetate, "
            "propanol, formate…), enter it here and the next run adds it to the product balance: "
            "total FE, C₂₊ = C₂H₄ + liquids, and C₂₊/C₁.")
        st.caption(
            "One row per product. Fill **one** of: the FE if you already calculated it; the "
            "amount found; or the concentration and the volume of the liquid analysed. From an "
            "amount the app calculates FE = n·F·N/Q with the charge of the **whole electrolysis**, "
            "so the liquid must have been collected over the whole run. Add up several "
            "reservoirs (anolyte, cold trap) yourself and enter the total amount.")
        names = [q.name for q in PR.LIQUIDS.values()]
        rows = [{c: it.get(k) for c, k in LIQUID_COLUMNS.items()} for it in cur["products"]]
        for r in rows:                                   # show the app's own name of the product
            q = PR.liquid(r["Product"])
            r["Product"] = q.name if q else r["Product"]
        base = pd.DataFrame(rows, columns=list(LIQUID_COLUMNS))
        for c in list(LIQUID_COLUMNS)[1:]:
            base[c] = pd.to_numeric(base[c], errors="coerce")
        num = lambda h: st.column_config.NumberColumn(min_value=0.0, format="%.4g", help=h)
        ed = st.data_editor(
            base, num_rows="dynamic", hide_index=True, width="stretch", key=f"liq_{folder}",
            column_config={
                "Product": st.column_config.SelectboxColumn(
                    options=sorted(set(names) | set(base["Product"].dropna())), required=True,
                    help="Electrons per molecule: " + ", ".join(
                        f"{q.name} {q.electrons}" for q in PR.LIQUIDS.values())),
                "FE (%)": num("Faradaic efficiency, if you calculated it yourself."),
                "Amount (µmol)": num("Amount of the product found, summed over everything analysed."),
                "Concentration (mM)": num("Concentration in the liquid analysed; needs the volume."),
                "Volume (mL)": num("Volume of the liquid the concentration refers to.")})
        note = st.text_input("Note", value=cur["note"], key=f"liq_note_{folder}",
                             placeholder="e.g. ¹H NMR of the anolyte after the run, DMSO standard")
        new = liquid_rows(ed)
        _, problems = LP.clean(new)
        half = [r["Product"] for _, r in ed.iterrows()
                if isinstance(r.get("Product"), str) and r["Product"].strip()
                and not any(isinstance(r.get(c), (int, float)) and r[c] == r[c] for c in list(LIQUID_COLUMNS)[1:])]
        for msg in problems + [f"{h}: no number entered yet" for h in half]:
            st.warning(msg, icon=":material/warning:")
        changed = not _same_liquids(new, cur["products"]) or note.strip() != cur["note"].strip()
        c1, c2 = st.columns([1, 3], vertical_alignment="center")
        if c1.button("Save liquid products", icon=":material/save:", type="primary" if changed else "secondary",
                     disabled=not changed or bool(problems), key=f"liq_save_{folder}", width="stretch"):
            p = M.save_liquids(folder, new, note)
            st.success(f"Saved {p}" if new else "Removed: no liquid products for this experiment.")
            st.rerun()
        c2.caption(f"Kept as {M.LIQUIDS_FILE} in the experiment folder and used by every later run. "
                   + ("Not saved yet." if changed else "Run the analysis again to apply a change."))


def nova_panel(rep) -> None:
    """NOVA text files: what was read, what NOVA does not record, and a place to
    enter it (start time, sweep settings, what a file is). Kept as nova.yaml in
    the experiment folder."""
    import nova_import as NV                          # engine module (on the path via edra.data_check)
    nv, folder = rep.nova, rep.folder
    opt = nv["options"]
    eis = opt.get("eis") or {}
    fmt = "%Y-%m-%d %H:%M:%S"
    by_hand = nv["start_kind"] == "entered"
    sure = nv["start_kind"] in ("entered", "files")
    title = (f"NOVA data · {nv['n_files']} files · clock starts {nv['start']:{fmt}}"
             + (" (entered by hand)" if by_hand else "" if sure else " — please check"))
    with st.expander(title, icon=":material/developer_board:", expanded=not sure):
        st.markdown(
            "The potentiostat data of this experiment are text files exported by a **Metrohm NOVA** "
            "procedure. The app reads them into the same form as EC-Lab files, so the analysis is the "
            "same. NOVA files say less than EC-Lab files: what is missing is listed here, and what "
            "matters can be entered by hand.")
        key = f"nova_{folder}_{ss.gen}"

        st.markdown("**When the procedure started**")
        c1, c2 = st.columns([1.1, 1], vertical_alignment="top")
        c1.metric("Start of the NOVA clock (Time (s) = 0)", f"{nv['start']:{fmt}}")
        c1.caption("Taken from: " + nv["start_from"] + "."
                   + (f" time.txt gives the date {nv['date_in_file']:%Y-%m-%d}." if nv.get("date_in_file") else ""))
        typed = c2.text_input(
            "Exact start time, if you know it", value=str(opt.get("start_time") or ""),
            placeholder="YYYY-MM-DD HH:MM:SS, e.g. 2026-05-27 12:32:22", key=key + "_start",
            help="Date and time of day at which the NOVA procedure was started, on the same clock as "
                 "the GC. Leave empty to use the times at which the files were last modified. Fill it "
                 "in when the files were copied in a way that changed their times, or when this "
                 "computer is set to another time zone than the laboratory.")
        typed = typed.strip()
        when = NV.parse_time(typed)
        if typed and when is None:
            c2.warning("Not a date and time I can read. Write it as 2026-05-27 12:32:22.",
                       icon=":material/warning:")
        elif when is not None and nv.get("start_by_files") is not None:
            off = (when - nv["start_by_files"]).total_seconds()
            c2.caption(f"That is {NV._span(off)} {'after' if off > 0 else 'before'} the start worked out "
                       f"from the file times ({nv['start_by_files']:{fmt}})." if abs(off) >= 1 else
                       "The same as the start worked out from the file times.")

        st.markdown("**Settings of the impedance sweeps**")
        st.caption("NOVA does not write these into the files. They are kept with the results so that "
                   "the measurement is documented; only the DC current is used in the analysis.")
        num = lambda col, label, k, help_, **kw: col.number_input(
            label, value=eis.get(k), key=f"{key}_{k}", help=help_ or None, format="%.6g", **kw)
        cols = st.columns(3)
        new_eis = {
            "amplitude_mA": num(cols[0], "Amplitude, current (mA)", "amplitude_mA",
                                "AC amplitude of the sweeps taken at constant current.", min_value=0.0),
            "amplitude_mV": num(cols[1], "Amplitude, voltage (mV)", "amplitude_mV",
                                "AC amplitude of the sweeps taken at constant voltage or at open circuit.",
                                min_value=0.0),
            "dc_current_mA": num(cols[2], "DC current during the sweeps (mA)", "dc_current_mA",
                                 "Leave empty to take, for each sweep, the current of the step that ends "
                                 "just before it" + (f" (about {nv['hold_mA']:.0f} mA in the holds)."
                                                     if nv.get("hold_mA") is not None else ".")),
            "integration_time_s": num(cols[0], "Integration time (s)", "integration_time_s", "", min_value=0.0),
            "integration_cycles": num(cols[1], "Minimum number of cycles", "integration_cycles", "",
                                      min_value=0.0),
        }
        new_eis["note"] = cols[2].text_input("Note", value=str(eis.get("note") or ""), key=key + "_note",
                                             placeholder="e.g. single sine, 10 points per decade")

        st.markdown("**The files and what each is used as**")
        st.caption("Each file is recognised by its columns and its place on the NOVA clock, not by its "
                   "name. If one is wrong, choose what it is in the last column. The Kramers-Kronig "
                   "residual shows how consistent an impedance sweep is: a good sweep stays near 1 %.")
        label_of = {**NV.ROLE_LABELS}
        key_of = {v: k for k, v in label_of.items()}
        table = nv["table"].copy()
        table = table[table["Contains"].ne(NV.KIND_LABELS["info"])].reset_index(drop=True)
        chosen = opt.get("roles") or {}
        table["Change to"] = [label_of.get(chosen.get(f)) for f in table["File"]]
        ed = st.data_editor(
            table, hide_index=True, width="stretch", key=key + "_files",
            disabled=[c for c in table.columns if c != "Change to"],
            column_config={
                "From (h)": st.column_config.NumberColumn(format="%.3f", help="Hours on the NOVA clock"),
                "To (h)": st.column_config.NumberColumn(format="%.3f"),
                "KK residual (%)": st.column_config.NumberColumn(format="%.1f"),
                "Change to": st.column_config.SelectboxColumn(
                    options=list(label_of.values()),
                    help="Only if the app got it wrong. Leave empty to let the app decide.")})
        new_roles = {r["File"]: key_of[r["Change to"]] for _, r in ed.iterrows()
                     if isinstance(r.get("Change to"), str) and r["Change to"] in key_of}

        msg = data_check_scan_rates(rep)
        if msg:
            st.warning(msg, icon=":material/warning:")
            if st.button("Use the scan rates of the NOVA files", key=key + "_rates", icon=":material/done:"):
                ss.cfg["SCAN_RATES"] = [int(x) if float(x).is_integer() else float(x) for x in nv["scan_rates"]]
                ss.gen += 1
                st.rerun()
        if nv["notes"]:
            st.markdown("**What NOVA does not record, and what is assumed instead**\n"
                        + "\n".join(f"- {n}" for n in nv["notes"]))

        new = {"start_time": typed or None, "eis": new_eis, "roles": new_roles}
        clean = lambda o: ({"start_time": o.get("start_time") or None,
                            "eis": {k: v for k, v in (o.get("eis") or {}).items() if v not in (None, "")},
                            "roles": dict(o.get("roles") or {})})
        changed = clean(new) != clean(opt)
        bad = bool(typed) and when is None
        b1, b2 = st.columns([1, 3], vertical_alignment="center")
        if b1.button("Save NOVA details", icon=":material/save:", type="primary" if changed else "secondary",
                     disabled=not changed or bad, key=key + "_save", width="stretch"):
            NV.save_options(folder, new)
            C.clear_report()
            st.rerun()
        b2.caption(f"Kept as {NV.OPTIONS_FILE} in the experiment folder and used by every later run. "
                   + ("Not saved yet." if changed else "The files are read again after a change."))


def data_check_scan_rates(rep) -> str | None:
    from edra import data_check
    return data_check.nova_scan_rates(rep, ss.cfg)


def procedure_panel(rep) -> None:
    """What the potentiostat did, as a schematic and in words, read from its files."""
    if not rep.proc:
        return
    st.subheader("Procedure")
    st.caption("What the potentiostat did, read from its files: every step with its level and duration, the "
               "loops of the method, and the same steps on the clock. The analysis follows from this: no mode "
               "has to be chosen.")
    png = C.procedure_png(rep)
    if png:
        st.image(png, width="stretch")
    c = rep.proc["contents"]
    with st.expander("The procedure in words, and what will be analysed", icon=":material/format_list_numbered:"):
        st.markdown("\n".join(f"{i}. {line[:1].upper() + line[1:]}" for i, line in enumerate(rep.proc["lines"], 1)))
        can = []
        if c["load"]:
            can.append("Faradaic efficiency and carbon balance for every GC injection under load")
        if c["impedance_spectra"]:
            can.append(f"circuit fit and DRT of {c['impedance_spectra']} impedance spectra"
                       + (f", {c['longest_impedance_series']} of them as one series over time"
                          if c["longest_impedance_series"] >= 3 else ""))
        if c["levels_with_impedance"] >= 2:
            can.append(f"polarisation and impedance at {c['levels_with_impedance']} levels")
        if c["cv_series"]:
            rates = c["cv_scan_rates"]
            text = (f"double-layer capacitance from {c['cv_series']} CV series"
                    + (f" at {len(rates)} scan rates ({rates[0]:g}–{rates[-1]:g} mV s⁻¹)" if rates else ""))
            chosen = [float(x) for x in (ss.cfg.get("DLC_SCAN_RATES") or [])]
            if rates and chosen and set(chosen) < set(rates):
                text += (f", fitted on the {len(chosen)} named in Settings ("
                         + ", ".join(f"{r:g}" for r in sorted(chosen)) + " mV s⁻¹)")
            can.append(text)
        if c["lsv"]:
            can.append("polarisation curve from the linear sweep")
        if can:
            st.markdown("**From these steps the run makes:** " + "; ".join(can) + ".")
        st.caption(C.procedure_help(rep))


def timeline(rep) -> None:
    import plotly.express as px
    rows = []
    for key, s in rep.sources.items():
        if key == "ec":
            continue
        if s.start and s.end:
            rows.append(dict(row=s.label, start=s.start, end=s.end, kind=s.label))
    nova_rows = []
    if rep.nova:                       # one bar per NOVA file, so holds, sweeps and CVs can be told apart
        t0 = pd.Timestamp(rep.nova["start"])
        for _, r in rep.nova["table"].iterrows():
            if pd.notna(r["From (h)"]) and pd.notna(r["To (h)"]):
                a = t0 + pd.Timedelta(hours=float(r["From (h)"]))
                b = t0 + pd.Timedelta(hours=float(r["To (h)"]))
                nova_rows.append(dict(row="NOVA", start=a, end=max(b, a + pd.Timedelta(seconds=30)),
                                      kind=r["Contains"], file=f"{r['File']} ({r['Used as']})"))
    rows += nova_rows
    for name, a, b in ([] if nova_rows else sorted(rep.ec_spans, key=lambda x: x[1])):
        tech = next((t for t in ("PEIS", "GEIS", "CVA", "OCV", "LSV", "CA", "CP") if f"_{t}" in name),
                    "EC-Lab")
        rows.append(dict(row=rep.sources["ec"].label, start=a,
                         end=b if b > a else a + pd.Timedelta(seconds=30), kind=tech, file=name))
    if not rows:
        st.info("No time information found.")
        return
    df = pd.DataFrame(rows)
    fig = px.timeline(df, x_start="start", x_end="end", y="row", color="kind",
                      hover_data={"file": True} if "file" in df else None,
                      color_discrete_sequence=["#0E4D61", "#56B4E9", "#009E73", "#E69F00",
                                               "#CC79A7", "#D55E00", "#8C6D1F", "#7F7F7F"])
    gc = rep.sources["gc"]
    if gc.start and 1 < len(gc.times) <= 5000:      # a tick for every injection, on the GC bar
        fig.add_scatter(x=gc.times, y=[gc.label] * len(gc.times), mode="markers", showlegend=False,
                        marker=dict(symbol="line-ns", size=16, line=dict(width=1, color="white")),
                        hovertemplate="GC injection %{x|%H:%M:%S}<extra></extra>")
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(height=120 + 38 * df["row"].nunique(), margin=dict(l=10, r=10, t=10, b=10),
                      template="simple_white", legend=dict(orientation="h", y=-0.25, title=None))
    st.plotly_chart(fig, width="stretch")


# ═════════════════════════════════════════════════════════════════
#  Settings
# ═════════════════════════════════════════════════════════════════
def analysis_depth_choice() -> None:
    """Quick, standard or detailed: one choice that sets the options which
    decide how long a run takes and how much it makes."""
    now = config.analysis_depth(ss.cfg)
    with st.container(border=True):
        a, b = st.columns([2, 3], vertical_alignment="center")
        pick = a.segmented_control(
            "How much to analyse", list(config.DEPTHS), default=now if now in config.DEPTHS else None,
            key=f"depth_{ss.gen}_{now}",
            help="Sets a group of options at once: which figures are drawn, how many spectra of a long series "
                 "are fitted, the method checks, the workbooks and the videos. Every one of these options can "
                 "still be changed below; the choice then reads Custom.")
        shown = pick or now
        b.markdown(f"**{shown}** · " + (config.DEPTH_HELP.get(shown) or
                                         "Some of the options that the three choices set were changed one by one."))
        if pick and pick != now:
            ss.cfg = config.apply_analysis_depth(ss.cfg, pick)
            ss.gen += 1
            st.toast(f"{pick} analysis: {len(config.analysis_presets()[pick]) or len(config.analysis_presets()['Standard'])} "
                     "options set.", icon=":material/tune:")
            st.rerun()


def page_settings() -> None:
    C.header("Settings", "Options most people change are shown first. Hover ⓘ for the "
                         "explanation; options marked • differ from the defaults.")
    C.stepbar(PAGES, "Settings")
    drawn_with = dict(ss.cfg)
    res = config.check(ss.cfg, check_paths=False)
    for e in res.errors:
        st.error(e, icon=":material/error:")
    for w in res.warnings:
        st.warning(w, icon=":material/warning:")
    analysis_depth_choice()
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1], vertical_alignment="bottom")
    query = c1.text_input("Find an option", placeholder="e.g. DRT, ADM, scan rate",
                          label_visibility="collapsed").strip().upper()
    view = c2.segmented_control("View", ["Common", "All options", "Changed"], default="Common",
                                label_visibility="collapsed")
    with c4.popover("Reset", icon=":material/restart_alt:", width="stretch"):
        changed_now = C.options_to_reset()
        st.markdown("**Reset all settings to the defaults**")
        st.caption((f"{len(changed_now)} option(s) differ from the defaults now: "
                    + ", ".join(changed_now[:8]) + (" …" if len(changed_now) > 8 else "") + ". "
                    if changed_now else "No option differs from the defaults now. ")
                   + "The experiment folder, the files chosen for it and other file locations are "
                     "kept, and so are the presets you saved. To keep the present settings, save "
                     "them as a preset first (sidebar → Presets and settings files).")
        if st.button("Reset to the defaults", type="primary", disabled=not changed_now,
                     icon=":material/restart_alt:"):
            C.reset_to_defaults()
            st.toast("All settings are back to the defaults.", icon=":material/restart_alt:")
            st.rerun()
    with c3.popover("Settings file", icon=":material/description:", width="stretch"):
        st.caption("Options that differ from config/default.yaml:")
        st.code(yaml.safe_dump(config.nest(config.changed_from_defaults(ss.cfg)),
                               sort_keys=False, allow_unicode=True) or "# no changes", language="yaml")
    is_hc = C.is_halfcell()
    groups: dict[str, list[str]] = {s: [] for s in SECTIONS}
    for k in ss.cfg:
        if k in MANAGED or k == "EXPERIMENT_FOLDER":
            continue
        sec = section_of(k)
        if sec is None:
            continue
        changed = ss.cfg[k] != C.defaults().get(k)
        if query:
            if query in k or query.lower() in C.option_help().get(k, "").lower():
                groups[sec].append(k)
        elif view == "Changed":
            if changed:
                groups[sec].append(k)
        elif sec == "halfcell" and not (is_hc or view == "All options"):
            continue
        elif view == "All options" or k in ESSENTIAL or changed:
            groups[sec].append(k)
    shown = 0
    for sec, keys in groups.items():
        if not keys:
            continue
        shown += 1
        info = SECTIONS[sec]
        n_ch = sum(ss.cfg[k] != C.defaults().get(k) for k in keys)
        title = info["title"] + (f"  ·  {n_ch} changed" if n_ch else "")
        with st.expander(title, expanded=bool(query) or view == "Changed"
                         or sec in ("experiment", "gc_fe") or (sec == "halfcell" and is_hc)):
            st.caption(info["help"])
            cols = st.columns(2)
            for i, k in enumerate(keys):
                with cols[i % 2]:
                    C.option_widget(k)
    if not shown:
        st.info("No option matches." if query else "No option has been changed yet.")
    C.next_step(PAGES, "Run", "Next: run the analysis",
                "Settings are kept as you type. Save them as a preset in the sidebar to reuse them.")
    # A widget hands over its new value while the page is being drawn, so what was drawn before
    # it (the count in the sidebar, the • marks, the checks at the top, Reset) still shows the
    # settings as they were. Draw the page once more; never more than twice in a row.
    if dict(ss.cfg) != drawn_with and ss.get("_settings_redraws", 0) < 2:
        ss["_settings_redraws"] = ss.get("_settings_redraws", 0) + 1
        st.rerun()
    ss["_settings_redraws"] = 0


# ═════════════════════════════════════════════════════════════════
#  Run
# ═════════════════════════════════════════════════════════════════
def page_run() -> None:
    C.header("Run", "Runs the full analysis in the background and writes a new results folder. "
                    "You can keep using the app, or close the browser, while it runs.")
    C.stepbar(PAGES, "Run")
    one, many = st.tabs(["This experiment", "Several experiments"])
    with one:
        run_tab()
    with many:
        batch_tab()


def run_tab() -> None:
    from edra import batch as B
    rep = C.report()
    head = st.container()
    analyse_choice(rep)                # sets ANALYSE before the settings are checked
    res = config.check(ss.cfg)
    cal_info, cal_err = C.calibration_preview() if not rep.errors else (None, None)
    problems = res.errors + rep.errors + ([cal_err] if cal_err else [])
    m = head.columns(3)
    m[0].metric("Experiment", Path(str(ss.cfg.get("EXPERIMENT_FOLDER") or "–")).name)
    m[1].metric("Controlled by", rep.proc["headline"] if rep.proc else (rep.procedure or "–").split(" (")[0],
                help=C.procedure_help(rep))
    m[2].metric("Settings changed", len(C.options_to_reset()), help=ss.source)
    for e in problems:
        st.error(e, icon=":material/error:")
    if problems:
        st.page_link(PAGES["Data"] if rep.errors else PAGES["Settings"],
                     label="Fix this on the " + ("Data" if rep.errors else "Settings") + " page",
                     icon=":material/arrow_back:")
    warns = res.warnings + rep.warnings + [m for m in [data_check_scan_rates(rep)] if m]
    if warns:
        with st.expander(f"{len(warns)} warning(s) — the run can go ahead, but check these"):
            for w in warns:
                st.warning(w)
    if cal_info:
        from edra import calibration as CAL
        st.caption(CAL.describe(cal_info) + ".")
    opts = []
    bands = ss.cfg.get("EIS_DRT_PYDRT_CREDIBLE_LOOPS")
    if (bands and str(bands).strip().lower() not in ("off", "none")
            and str(ss.cfg.get("EIS_DRT_BACKEND", "")).lower().startswith("pydrt")):
        # sampled: the time is per spectrum, so a short experiment is not quicker
        opts.append("credible bands of the DRT (about a minute per spectrum"
                    + (", for the first, middle and last one" if str(bands).lower().startswith("rep") else "") + ")")
    if ss.cfg.get("OSC_ANIMATION"):
        opts.append("the DRT video (adds several minutes)")
    if ss.cfg.get("EIS_ANIMATION"):
        opts.append("the video of the measured impedance spectra (well under a minute)")
    if ss.cfg.get("WORKBOOKS", True):
        opts.append("the Excel workbooks (about a minute)")
    if opts:
        listed = opts[0] if len(opts) == 1 else ", ".join(opts[:-1]) + " and " + opts[-1]
        st.caption("This run also makes " + listed + ". Switch them off under Settings.")
    fit_cache_box()

    active = B.active()
    mine = B.get(ss["run_job"]) if ss.get("run_job") else None
    label = "Run analysis" if not active else "Add this run to the queue"
    if st.button(label, type="primary", icon=":material/play_arrow:", disabled=bool(problems)):
        job = B.add([str(ss.cfg.get("EXPERIMENT_FOLDER"))], dict(ss.cfg), keep_files=True,
                    kind="single")[0]
        B.start_worker()
        ss.run_job = ss.watch_job = job["id"]
        ss.pop("run_job_shown", None)
        st.rerun()
    show = active or mine
    if show is None:
        if C.current_run():
            st.caption(f"Latest run: {C.run_title(C.current_run())}")
            st.page_link(PAGES["Results"], label="Open the results", icon=":material/bar_chart:")
        return
    if show["status"] in ("queued", "running"):
        run_progress(show["id"])
    else:
        run_outcome(show)


def analyse_choice(rep) -> None:
    """Tick boxes for the parts of the analysis this run makes (setting ANALYSE).
    Everything ticked = a normal run; fewer = a custom run that calculates only
    those parts. Parts the experiment has no data for cannot be ticked."""
    import analysis_parts as AP                       # engine module (on the path via edra.data_check)
    from edra import data_check
    if not rep.sources or rep.errors:
        return
    avail = data_check.parts_available(rep)
    cur = AP.normalise(ss.cfg.get("ANALYSE"))
    possible = [k for k in AP.PARTS if avail[k]]
    # a box that was just clicked already holds its new value: use it for the title
    keys = {k: f"analyse_{k}_{ss.gen}_{avail[k]}" for k in AP.PARTS}
    cur = [k for k in possible if (ss[keys[k]] if keys[k] in ss else k in cur)]
    custom = [k for k in possible if k not in cur]
    title = ("What to analyse · everything this experiment holds" if not custom else
             "What to analyse · custom run: " + ", ".join(AP.SHORT[k] for k in possible if k in cur))
    with st.expander(title, icon=":material/checklist:", expanded=bool(custom)):
        st.caption("Untick a part to leave it out: it is then not calculated at all, which makes the run "
                   "shorter (the DRT is the slow part). Use this to look at one technique only, or at an "
                   "experiment that holds only some of them. Parts in grey need data this experiment "
                   "does not have.")
        cols = st.columns(2)
        new = []
        for i, (k, label) in enumerate(AP.PARTS.items()):
            ok = avail[k]
            ticked = cols[i % 2].checkbox(
                label, value=ok and k in cur, disabled=not ok, key=keys[k],
                help=None if ok else f"Not in this experiment: needs {AP.NEEDS[k]}.")
            if ticked:
                new.append(k)
        if "drt" in new and "fe" not in new and avail["fe"]:
            st.caption("The oscillation analysis inside the DRT part uses the Faradaic efficiency; it is "
                       "calculated for that, but its own figures and tables are left out.")
        # everything possible ticked = "all", so a normal run is not shown as a changed setting
        ss.cfg["ANALYSE"] = "all" if set(new) >= set(possible) else new
        if not new:
            st.warning("Nothing is ticked, so there is nothing to run.", icon=":material/warning:")


@st.fragment(run_every=2)
def run_progress(jid: str) -> None:
    """Live progress of a background job, with a Stop button."""
    from edra import batch as B
    j = B.get(jid)
    if j is None or j["status"] not in ("queued", "running"):
        st.rerun()                         # finished: show the outcome
        return
    pr = B.progress(j)
    with st.container(border=True):
        el = pr["elapsed_s"]
        took = f" · {int(el // 60)} min {int(el % 60):02d} s" if el is not None else ""
        st.markdown(f"**{Path(j['folder']).name}** · {'running' if j['status'] == 'running' else 'waiting'}{took}")
        st.progress(pr["frac"], text=f"{pr['stage']} · {pr['done']} outputs written")
        c1, c2 = st.columns([1, 4], vertical_alignment="center")
        if j.get("stop"):
            c1.caption("Stopping…")
        elif c1.button("Stop", icon=":material/stop_circle:", key=f"stop_{jid}", width="stretch"):
            B.stop(jid)
            st.rerun(scope="fragment")
        c2.caption("You can leave this page: the sidebar shows the progress, and the results "
                   "open here when it finishes.")
        if j["status"] == "queued" and not B.worker_alive():
            if st.button("Start", icon=":material/play_arrow:", key=f"start_{jid}"):
                B.start_worker()
        with st.expander("Log"):
            st.code("\n".join(pr["tail"]) or "starting…", language=None)


def run_outcome(job: dict) -> None:
    from edra import batch as B
    name = Path(job["folder"]).name
    if job["status"] == "done" and job.get("run_dir") and Path(job["run_dir"]).is_dir():
        run_dir = Path(job["run_dir"])
        if ss.get("run_job_shown") != job["id"]:
            ss.run_job_shown = job["id"]
            C.select_run(run_dir)
        st.success(f"Finished: {name} · {run_dir.name}", icon=":material/check_circle:")
        for w in C.run_info(run_dir).get("warnings_after_run", []):
            st.warning(w)
        summary_cards(run_dir)
        C.run_log(run_dir, key=f"run_{job['id']}")
        C.next_step(PAGES, "Results", "Next: look at the results")
    elif job["status"] == "cancelled":
        st.info(f"The run of {name} was stopped. Nothing was kept.", icon=":material/stop_circle:")
    elif job["status"] == "failed":
        st.error(f"The run of {name} failed.\n\n{job.get('error') or ''}", icon=":material/error:")
        text = B.log_text(job)
        with st.expander("Log of this run", expanded=True, icon=":material/receipt_long:"):
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.caption("What the analysis said until it stopped. Send this file with a problem report.")
            b.download_button("Download the log", text.encode("utf-8"), mime="text/plain",
                              file_name=f"{name}_failed_run_log.txt", icon=":material/download:",
                              key=f"faillog_{job['id']}", width="stretch", disabled=not text)
            st.code(text[-C.LOG_SHOWN:] or "(nothing was said)", language=None, height=420)


def fit_cache_box() -> None:
    import edra.data_check  # noqa: F401  (puts engine/ on the import path)
    import fit_cache
    on = ss.cfg.get("FIT_CACHE", True)
    with st.expander("Fit cache: " + (f"on, {fit_cache.size_mb():.0f} MB" if on else "off"),
                     icon=":material/cached:"):
        st.caption("DRT, Kramers–Kronig, credible-band, peak and ECM fits are kept and reused "
                   "when the same spectrum is fitted again with the same fit settings, so a "
                   "re-run after changing, e.g., a figure option is much faster. Results are "
                   f"identical with and without it. Location: {fit_cache.cache_dir()}")
        if st.button("Clear the fit cache", icon=":material/delete_sweep:"):
            st.success(f"Removed {fit_cache.clear()} cached fit(s).")


# ═════════════════════════════════════════════════════════════════
#  Batch
# ═════════════════════════════════════════════════════════════════
def batch_tab() -> None:
    from edra import batch as B
    st.caption("Run several experiments one after another in the background, with the "
               "current settings. It keeps going if you close the browser.")
    with st.container(border=True):
        txt = st.text_area("Experiment folders, one per line (wildcards allowed, e.g. "
                           "D:\\Data\\2607*)", height=110, key="batch_folders")
        st.caption(f"Settings used: {ss.source}, {len(C.options_to_reset())} "
                   "change(s) from the defaults. The data files are found again in each folder.")
        if st.button("Add to the queue and start", type="primary", icon=":material/queue_play_next:"):
            import glob
            folders = []
            for line in txt.splitlines():
                line = line.strip().strip('"')
                if line:
                    folders += sorted(glob.glob(line)) or [line]
            missing = [f for f in folders if not Path(f).is_dir()
                       and not (config.PROJECT_ROOT / f).is_dir()]
            for f in missing:
                st.warning(f"Not a folder, skipped: {f}")
            ok = [f for f in folders if f not in missing]
            if ok:
                B.add(ok, dict(ss.cfg))
                started = B.start_worker()
                st.success(f"Queued {len(ok)} experiment(s)" + ("; worker started." if started else
                                                                   "; added to the running queue."))
    status()


@st.fragment(run_every=5)
def status() -> None:
    from edra import batch as B
    jobs = B.load()
    alive = B.worker_alive()
    q = sum(j["status"] == "queued" for j in jobs)
    r = next((j for j in jobs if j["status"] == "running"), None)
    m = st.columns(4)
    m[0].metric("Worker", "running" if alive else "idle")
    m[1].metric("Queued", q)
    m[2].metric("Done", sum(j["status"] == "done" for j in jobs))
    m[3].metric("Failed", sum(j["status"] == "failed" for j in jobs))
    if q and not alive:
        if st.button("Start the worker", icon=":material/play_arrow:"):
            B.start_worker()
    if r:
        logf = B.BATCH_DIR / f"log_{r['id']}.txt"
        tail = logf.read_text(encoding="utf-8", errors="replace").splitlines()[-1:] if logf.is_file() else []
        st.info(f"Running: {r['folder']}  ·  {tail[0][:140] if tail else 'starting…'}", icon=":material/sync:")
    if jobs:
        df = pd.DataFrame([{"status": j["status"] + (" (stopping)" if j.get("stop") and j["status"] == "running" else ""),
                            "folder": j["folder"], "queued": j["queued"],
                            "finished": j.get("finished") or "", "result": j.get("run_dir") or j.get("error") or ""}
                           for j in reversed(jobs)])
        st.dataframe(df, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        if c1.button("Remove finished jobs from the list", icon=":material/clear_all:"):
            B.remove()
            st.rerun(scope="fragment")
        queued = [j for j in jobs if j["status"] in ("queued", "running") and not j.get("stop")]
        if queued:
            jid = c2.selectbox("Stop a job", [j["id"] for j in queued],
                               format_func=lambda i: next(f"{j['status']}: {j['folder']}"
                                                          for j in queued if j["id"] == i))
            if c2.button("Stop it", icon=":material/cancel:"):
                B.stop(jid)
                st.rerun(scope="fragment")
    else:
        st.caption("The queue is empty.")


PAGES: dict = {}     # filled by app.py so pages can link to each other
