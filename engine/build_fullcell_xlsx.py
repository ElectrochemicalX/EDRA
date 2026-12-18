"""
build_fullcell_xlsx.py
======================
Excel workbooks for a FULL-CELL (MEA) run, written after every run next to
the figures:

    <exp>_0_Index.xlsx          what is where, input checksums, settings
    <exp>_1_FE_and_gas.xlsx     GC, outlet flow, current -> Faradaic efficiency
                                (every step a LIVE formula, Python FE alongside)
    <exp>_2_EIS_and_ECM.xlsx    impedance points, per-cycle results, ECM fits
                                (values from Python) + a Nyquist viewer
    <exp>_3_DRT.xlsx            DRT spectra (values) + LIVE band resistances
    <exp>_4_Start_and_end.xlsx  bookend CVA / OCV / PEIS data and DLC values

No workbook refers to another, so they keep working when moved or renamed.
Formulas use classic Excel functions only (MATCH, INDEX, MEDIAN(IF()),
AVERAGEIFS, SUMPRODUCT ...): they run in Microsoft 365 and in older Excel,
and the test suite recalculates them in LibreOffice and compares with Python.

Same conventions as HalfCell_workbook.xlsx (build_halfcell_xlsx.py): yellow
cells are inputs, grey headers are calculated, a Settings tab with named
cells (s_...), data from row 7.
"""
from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula

import build_halfcell_xlsx as B
import diagnostics
from build_halfcell_xlsx import (BOX, F_B, F_IN, F_N, F_NOTE, F_T, F_WARN, FILL_FEED,
                                 FILL_HDR_CALC, FILL_IN, FILL_RES, add_series, put,
                                 scatter, widths)

R0 = 7                     # first data row on every data tab
DATE_FMT = "yyyy-mm-dd hh:mm:ss"
TAB_DATA, TAB_CALC, TAB_RES, TAB_SET = "FFD966", "A6A6A6", "70AD47", "C00000"


# ═════════════════════════════════════════════════════════════════
#  helpers
# ═════════════════════════════════════════════════════════════════
def _py(v):
    """numpy/pandas scalar -> plain Python value openpyxl can write."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(v) else pd.Timestamp(v).to_pydatetime()
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def put_text(ws, ref, text, **kw):
    """Write text that Excel must not read as a formula (e.g. '=====')."""
    c = put(ws, ref, text, **kw)
    if isinstance(text, str) and text.startswith(("=", "+", "-", "@")):
        c.data_type = "s"
    return c


def name_range(wb, name, sheet, col, n, r0=R0):
    """Defined name for a data column, sized exactly to the data."""
    last = r0 + max(n, 1) - 1
    wb.defined_names[name] = DefinedName(name, attr_text=f"{sheet}!${col}${r0}:${col}${last}")


def tab_title(ws, title, note):
    put(ws, "A1", title, font=F_T)
    put(ws, "A3", note, font=F_NOTE)
    ws.freeze_panes = f"A{R0}"


def header_row(ws, cols, calc=False):
    """cols: list of (letter, title, unit)."""
    for c, t, u in cols:
        put(ws, f"{c}6", t, bold=True, fill=FILL_HDR_CALC if calc else B.FILL_HDR_IN,
            align=Alignment(wrap_text=True, vertical="center"))
        if u:
            put(ws, f"{c}5", u, font=F_NOTE)


def write_frame(ws, df, cols, r0=R0, fmts=None):
    """Write DataFrame columns (in `cols` order) from column A, row r0."""
    fmts = fmts or {}
    data = [df[c].tolist() for c in cols]
    for i in range(len(df)):
        for j, colvals in enumerate(data):
            v = _py(colvals[i])
            if v is None:
                continue
            cell = ws.cell(row=r0 + i, column=j + 1, value=v)
            f = fmts.get(cols[j])
            if f:
                cell.number_format = f


def readme_sheet(wb, title, paragraphs):
    ws = wb.active
    ws.title = "README"
    put(ws, "A1", title, font=F_T)
    r = 3
    for text, kind in paragraphs:
        if kind == "h":
            r += 1
            put(ws, f"A{r}", text, bold=True, fill=FILL_RES)
        else:
            put(ws, f"A{r}", text, align=Alignment(wrap_text=True, vertical="top"))
            ws.row_dimensions[r].height = max(15, 15 * (len(text) // 120 + 1))
        r += 1
    ws.column_dimensions["A"].width = 130
    ws.sheet_properties.tabColor = TAB_RES
    return ws


def settings_sheet(wb, rows, title="SETTINGS — edit only the yellow cells"):
    """rows: (name, label, value, unit, note, kind)  kind: in | calc | sec."""
    ws = wb.create_sheet("Settings")
    put(ws, "A1", title, font=F_T)
    put(ws, "A2", "Blue text on yellow = input; black = calculated. The names in column A "
                  "(s_...) are used by the formulas on the other tabs.", font=F_NOTE)
    for c, t in zip("ABCDE", ["name", "setting", "value", "unit", "note"]):
        put(ws, f"{c}4", t, bold=True, fill=FILL_HDR_CALC)
    r = 5
    cells = {}
    for name, label, value, unit, note, kind in rows:
        if kind == "sec":
            put(ws, f"B{r}", label, bold=True, fill=FILL_RES)
            r += 1
            continue
        put(ws, f"A{r}", name, font=F_NOTE)
        put(ws, f"B{r}", label)
        c = ws[f"C{r}"]
        c.value = _py(value)
        c.font, c.border = (F_IN, BOX) if kind == "in" else (F_N, BOX)
        if kind == "in":
            c.fill = FILL_IN
        if isinstance(c.value, datetime):
            c.number_format = DATE_FMT
        put(ws, f"D{r}", unit, font=F_NOTE)
        put(ws, f"E{r}", note, font=F_NOTE)
        wb.defined_names[name] = DefinedName(name, attr_text=f"Settings!$C${r}")
        cells[name] = f"C{r}"
        r += 1
    widths(ws, {"A": 14, "B": 50, "C": 22, "D": 12, "E": 95})
    ws.freeze_panes = "A5"
    ws.sheet_properties.tabColor = TAB_SET

    def choice(name, items):
        dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=False)
        ws.add_data_validation(dv)
        dv.add(cells[name])
    return ws, choice


class Cols:
    """Assigns column letters to named calculated columns, in order."""
    def __init__(self, first):
        self.i = B.ci(first)
        self.map = {}
        self.spec = []

    def add(self, key, title, unit, fn, fmt=None, array=False, fill=None):
        letter = get_column_letter(self.i)
        self.i += 1
        self.map[key] = letter
        self.spec.append((key, letter, title, unit, fn, fmt, array, fill))
        return letter

    def __getitem__(self, key):
        return self.map[key]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        return pd.read_csv(path, comment="#")
    except Exception:
        return None


# ═════════════════════════════════════════════════════════════════
#  1.  FE AND GAS
# ═════════════════════════════════════════════════════════════════
FE_README = [
    ("WHAT THIS WORKBOOK DOES", "h"),
    ("Faradaic efficiency for every GC injection, computed live from the raw GC peak areas, "
     "the ADM outlet flow and the EC-Lab hold current, with the same rules as the Python "
     "pipeline. Change any yellow cell on Settings (GC slopes, flow window and filter, "
     "current rule, bin widths ...) and everything recalculates.", "p"),
    ("TABS", "h"),
    ("Results: summary, agreement with Python, charts.  GC: one row per injection; every "
     "intermediate step is its own column.  Steps: averages per current-density bin.  "
     "TimeBins: averages per time window.  ADM / MFC / EC_hold / pH / Conductivity: the data "
     "the calculation reads (yellow tab colour).", "p"),
    ("HOW EACH GC ROW IS CALCULATED (same as the Python code)", "h"),
    ("1. Mole fractions: y = peak area / GC slope (/100 when the slopes give %), never below 0.",
     "p"),
    ("2. Outlet flow: the ADM readings from s_ADMstart to s_ADMend minutes before the "
     "injection (first/last row found by MATCH on the sorted time column, so only that window "
     "is read). Filter 'median': keep readings within ± s_ADMhw of the window's own median; "
     "'fixed': keep readings in [s_ADMlo, s_ADMhi]. The flow used is the median of the kept "
     "readings, or of all readings when none is kept.", "p"),
    ("3. Current, rule 'nearest' (Python): the hold sample nearest in time within "
     "[−s_IPre, +s_IPost] minutes of the injection; if there is none, the nearest sample at "
     "most s_IMaxGap minutes away; otherwise no current and no FE. Rule 'mean': the average "
     "of the hold samples within ± s_IwinS seconds.", "p"),
    ("4. FE_i = n_i · F · ṅ_total · y_i / |I| × 100 with ṅ_total = flow × 10⁻³ / 60 / V_m. "
     "Only injections at or after s_T0 (start of the electrochemical run) and with "
     "|I| > s_Imin are counted.", "p"),
    ("5. The Python FE values are pasted alongside (columns 'Python ...') and the difference "
     "is shown. With the default settings it is 0 to rounding; when you change a setting it "
     "shows how far your choice moves each point.", "p"),
    ("6. 'Python QC flags' marks points to look at: low_flow (outlet flow below "
     "QC_MIN_FLOW_SCCM), fe_over_max, settling (soon after a current step), stale_current, "
     "no_flow, no_current. Filter that column to find or hide them.", "p"),
    ("7. Carbon balance (columns from 'MFC inlet'): CO2 lost = inlet × s_MFCfac − CO2 out − "
     "carbon in the gas products, with the outlet flows converted to sccm at the MFC reference "
     "(× s_VmMFC / s_Vm) so the two sides compare. 'CO2 lost per e⁻' divides it by |I|/F: 0.5 "
     "when carbonate carries the charge through the membrane, 1.0 for bicarbonate. 'GC closure' "
     "is the sum of the GC mole fractions; when it is not 1, the GC does not see all of the "
     "outlet gas (or a calibration is off) and the CO2 lost carries that uncertainty.", "p"),
    ("EDITING THE DATA", "h"),
    ("The calculation reads named ranges (Formulas → Name Manager: ADM_t, ADM_q, H_t, H_IA, "
     "...) sized exactly to the data. To add rows, insert them INSIDE the range (above its "
     "last row) so the names grow with it. Time columns must stay sorted (oldest first).",
     "p"),
    ("Cells with a {…} formula are array formulas: edit them with Ctrl+Shift+Enter in older "
     "Excel (Microsoft 365 handles this automatically).", "p"),
]


def build_fe(R, S, acfg, out_path, log_fn=print):
    gc = R.get("gc")
    adm = R.get("adm")
    cp = R.get("cp_all")
    if gc is None or getattr(gc, "empty", True) or cp is None or getattr(cp, "empty", True):
        log_fn("   [xlsx] FE workbook skipped: no GC table or no current trace")
        return None
    g = lambda k, d=None: getattr(S, k, d)
    wb = Workbook()
    readme_sheet(wb, "FULL CELL — FARADAIC EFFICIENCY AND GAS BALANCE", FE_README)
    res = wb.create_sheet("Results")

    # ---- data -------------------------------------------------------------
    gc = gc.copy().reset_index(drop=True)
    gcols = ["Ch1_CO_Area", "Ch2_H2_Area", "Ch1_CH4_Area", "Ch1_C2H4_Area", "Ch1_CO2_Area"]
    for c in gcols:
        if c not in gc.columns:
            gc[c] = np.nan
    has_hc = int("Ch1_CH4_Area" in R["gc"].columns and "Ch1_C2H4_Area" in R["gc"].columns)
    adm = (adm[["LogTime", "LogFlow"]].dropna().sort_values("LogTime", kind="stable")
           .reset_index(drop=True) if adm is not None else pd.DataFrame(columns=["LogTime", "LogFlow"]))
    hold = cp.copy()
    if "I_A" not in hold.columns:
        hold["I_A"] = pd.to_numeric(hold["I/mA"], errors="coerce").abs() / 1000.0
    if "<Ewe/V>" not in hold.columns:
        hold["<Ewe/V>"] = pd.to_numeric(hold.get("Ewe/V"), errors="coerce") if "Ewe/V" in hold else np.nan
    hold = (hold[["datetime", "I/mA", "I_A", "<Ewe/V>"]]
            .sort_values("datetime", kind="stable").reset_index(drop=True))
    mfc = R.get("mfc")
    if (mfc is None or getattr(mfc, "empty", True)) and getattr(acfg, "mfc_path", None):
        try:
            import edra_analysis as ca
            mfc = ca.load_adm_or_mfc(acfg.mfc_path)
        except Exception:
            mfc = None
    mfc = (mfc[["LogTime", "LogFlow"]].dropna().sort_values("LogTime", kind="stable")
           .reset_index(drop=True) if mfc is not None and not mfc.empty
           else pd.DataFrame(columns=["LogTime", "LogFlow"]))
    t0 = R.get("fe_t0") or hold["datetime"].min()
    py = R.get("fe_df")
    import carbon_balance
    conv = carbon_balance.conventions()

    # ---- Settings --------------------------------------------------------
    rows = [
        ("", "RUN", None, "", "", "sec"),
        ("s_T0", "Start of the electrochemical run (FE counted from here)", t0, "date-time",
         "From the Python run: first sample of the current trace (or the CP ramp start).", "in"),
        ("s_Area", "Geometric electrode area", g("ELECTRODE_AREA_CM2", 5.0), "cm²", "", "in"),
        ("", "GC", None, "", "", "sec"),
        ("s_Catalyst", "Catalyst", g("CATALYST", "Ag"), "list", "Ag: CO + H2.  Cu: also CH4, C2H4.", "in"),
        ("s_HasHC", "GC table has CH4/C2H4 columns", has_hc, "1/0", "", "calc"),
        ("s_IsCu", "Hydrocarbons counted?", '=IF(AND(UPPER(s_Catalyst)="CU",s_HasHC=1),1,0)',
         "1/0", "", "calc"),
        ("s_SlopeCO", "GC slope CO", g("GC_SLOPE_CO"), "area / unit", "", "in"),
        ("s_SlopeH2", "GC slope H2", g("GC_SLOPE_H2"), "area / unit", "", "in"),
        ("s_SlopeCH4", "GC slope CH4", g("GC_SLOPE_CH4"), "area / unit", "Cu only", "in"),
        ("s_SlopeC2H4", "GC slope C2H4", g("GC_SLOPE_C2H4"), "area / unit", "Cu only", "in"),
        ("s_SlopeCO2", "GC slope CO2", g("GC_SLOPE_CO2"), "area / unit", "CO2 balance only", "in"),
        ("s_SlopePct", "Slopes give concentration in %", "TRUE" if g("GC_SLOPE_IS_PERCENT", True)
         else "FALSE", "TRUE/FALSE", "", "in"),
        ("s_SlopeDiv", "Divisor", '=IF(s_SlopePct="TRUE",100,1)', "-", "", "calc"),
        ("", "CONSTANTS", None, "", "", "sec"),
        ("s_F", "Faraday constant", float(getattr(acfg, "F", 96485.0)), "C mol⁻¹",
         "The Python code uses 96485.0.", "in"),
        ("s_Vm", "Molar volume at the outlet flow meter", float(getattr(acfg, "molar_vol", 24.2)),
         "L mol⁻¹", "Litres at the meter per mol of DRY gas (MOLAR_VOLUME_L_MOL; includes the "
         "water correction when OUTLET_FLOW_BASIS is wet). Scales every FE.", "in"),
        ("s_VmMFC", "Molar volume at the MFC reference", float(conv["vm_mfc"]),
         "L mol⁻¹", f"MFC sccm are mL/min at {conv['mfc_ref_temp']:g} °C, 1 atm "
         f"(MFC_REF_TEMP_C). Carbon balance only.", "in"),
        ("s_MFCfac", "MFC gas correction factor", float(conv["mfc_factor"]), "-",
         "1 = the MFC is calibrated for CO2. Carbon balance only.", "in"),
        ("s_nCO", "Electrons per CO / H2", int(getattr(acfg, "n_elec", 2)), "-", "", "in"),
        ("s_nCH4", "Electrons per CH4", int(getattr(acfg, "n_elec_ch4", 8)), "-", "", "in"),
        ("s_nC2H4", "Electrons per C2H4", int(getattr(acfg, "n_elec_c2h4", 12)), "-", "", "in"),
        ("", "OUTLET FLOW (ADM)", None, "", "", "sec"),
        ("s_ADMstart", "Window opens before the injection", float(g("ADM_BASELINE_START_MIN")), "min", "", "in"),
        ("s_ADMend", "Window closes before the injection", float(g("ADM_BASELINE_END_MIN")), "min", "", "in"),
        ("s_ADMmode", "Filter type", str(g("ADM_FILTER_MODE", "fixed")), "list",
         "median: keep readings within ± s_ADMhw of the window median. fixed: keep [s_ADMlo, s_ADMhi].", "in"),
        ("s_ADMhw", "Half-width (median type)", float(g("ADM_FILTER_HALF_WIDTH_SCCM", 10.0)), "sccm", "", "in"),
        ("s_ADMlo", "Lowest accepted (fixed type)", float(g("ADM_FILTER_LOW")), "sccm", "", "in"),
        ("s_ADMhi", "Highest accepted (fixed type)", float(g("ADM_FILTER_HIGH")), "sccm", "", "in"),
        ("", "CURRENT AT EACH INJECTION", None, "", "", "sec"),
        ("s_GCdelay", "Gas transit time from the cell to the GC", float(g("GC_DELAY_MIN", 0.0) or 0.0), "min",
         "The current is looked up this long before each injection (GC_DELAY_MIN). 0 = at the injection.", "in"),
        ("s_IMode", "Rule", "nearest", "list",
         "nearest = the Python rule (below). mean = average of hold samples within ± s_IwinS.", "in"),
        ("s_IPre", "Nearest rule: look back at most", 15.0, "min", "", "in"),
        ("s_IPost", "Nearest rule: look ahead at most", 5.0, "min", "", "in"),
        ("s_IMaxGap", "If nothing in that window: nearest sample if within", float(g("FE_MAX_CURRENT_GAP_MIN", 20.0)),
         "min", "", "in"),
        ("s_IwinS", "Mean rule: ± window", 30.0, "s", "", "in"),
        ("s_Imin", "No FE below this |I|", 10.0, "mA", "The Python code uses 10 mA.", "in"),
        ("", "AVERAGES", None, "", "", "sec"),
        ("s_AvgFlagged", "Include flagged points in the averages?", 0, "1 = yes, 0 = no",
         "0 as in the app: injections with a quality flag (GC tab, 'Python QC flags') are left out "
         "of every average on Results, Steps and TimeBins, unless chosen otherwise by hand in the app "
         "(GC tab, 'Python: in the averages').", "in"),
        ("s_JBin", "Current-density bin (Steps tab)", float(g("FE_CURRENT_BIN_MA_CM2", 10.0)), "mA cm⁻²", "", "in"),
        ("s_TimeBinH", "Time bin (TimeBins tab)", 1.0, "h", "At least 0.25 h (the tab has a fixed number of rows).", "in"),
    ]
    _, choice = settings_sheet(wb, rows)
    choice("s_Catalyst", ["Ag", "Cu"])
    choice("s_SlopePct", ["TRUE", "FALSE"])
    choice("s_ADMmode", ["median", "fixed"])
    choice("s_IMode", ["nearest", "mean"])

    # ---- data tabs ---------------------------------------------------------
    def series_tab(name, title, df, tcol, vcol, vname, unit, nm_t, nm_v):
        ws = wb.create_sheet(name)
        tab_title(ws, title, "Data the calculation reads. Keep the time column sorted.")
        header_row(ws, [("A", "date-time", ""), ("B", vname, unit)])
        write_frame(ws, df, [tcol, vcol], fmts={tcol: DATE_FMT})
        name_range(wb, nm_t, name, "A", len(df))
        name_range(wb, nm_v, name, "B", len(df))
        widths(ws, {"A": 20, "B": 14})
        ws.sheet_properties.tabColor = TAB_DATA
        return ws

    series_tab("ADM", "ADM — cathode outlet flow", adm, "LogTime", "LogFlow", "outlet flow", "sccm",
               "ADM_t", "ADM_q")
    series_tab("MFC", "MFC — CO₂ inlet flow", mfc, "LogTime", "LogFlow", "inlet flow", "sccm",
               "MFC_t", "MFC_q")
    wsh = wb.create_sheet("EC_hold")
    tab_title(wsh, "EC-Lab current trace used for FE (hold samples)",
              "Every sample the Python FE code could pick the current from. Keep it sorted by time.")
    header_row(wsh, [("A", "date-time", ""), ("B", "I", "mA"), ("C", "|I|", "A"), ("D", "Ewe", "V")])
    write_frame(wsh, hold, ["datetime", "I/mA", "I_A", "<Ewe/V>"], fmts={"datetime": DATE_FMT})
    for nm, c in [("H_t", "A"), ("H_I", "B"), ("H_IA", "C"), ("H_E", "D")]:
        name_range(wb, nm, "EC_hold", c, len(hold))
    widths(wsh, {"A": 20, "B": 12, "C": 12, "D": 10})
    wsh.sheet_properties.tabColor = TAB_DATA
    for key, nm, col in [("ph", "pH", "pH"), ("cond", "Conductivity", "cond")]:
        df = R.get(key)
        path_ = getattr(acfg, f"{key}_path", None)
        if (df is None or getattr(df, "empty", True)) and path_:
            try:
                import edra_analysis as ca
                df = ca.load_mettler_csv(path_, col)
            except Exception:
                df = None
        ws = wb.create_sheet(nm)
        tab_title(ws, nm, "Anolyte data (not used in the FE calculation).")
        if df is not None and not getattr(df, "empty", True):
            vc = [c for c in df.columns if c != "datetime"][0]
            header_row(ws, [("A", "date-time", ""), ("B", vc, "")])
            write_frame(ws, df, ["datetime", vc], fmts={"datetime": DATE_FMT})
        else:
            put(ws, "A7", "no data in this run", font=F_NOTE)
        ws.sheet_properties.tabColor = TAB_DATA

    # ---- GC tab ----------------------------------------------------------
    ws = wb.create_sheet("GC", 2)
    n = len(gc)
    tab_title(ws, "GC injections → Faradaic efficiency (one row per injection)",
              "Yellow columns A–F are the GC data; everything else is calculated. "
              "Columns marked 'Python' are the published pipeline's values, for comparison.")
    header_row(ws, [("A", "injection time", ""), ("B", "CO area", ""), ("C", "H2 area", ""),
                    ("D", "CH4 area", "Cu only"), ("E", "C2H4 area", "Cu only"), ("F", "CO2 area", "")])
    gc_out = gc[["Acquired_dt"] + gcols]
    write_frame(ws, gc_out, list(gc_out.columns), fmts={"Acquired_dt": DATE_FMT})
    C = Cols("G")
    A = lambda r: f"$A{r}"
    # the time the analysed gas left the cell: injection time minus the GC transit delay
    TC = lambda r: f"($A{r}-s_GCdelay/1440)"
    lo_adm = lambda r: f"({A(r)}-s_ADMstart/1440)"
    hi_adm = lambda r: f"({A(r)}-s_ADMend/1440)"
    C.add("h", "elapsed", "h from s_T0", lambda r: f'=IF({A(r)}="","",({A(r)}-s_T0)*24)', "0.000")
    C.add("run", "in run", "1/0", lambda r: f'=IF({A(r)}="","",IF({TC(r)}>=s_T0,1,0))', "0")
    C.add("yco", "y CO", "mol/mol", lambda r: f'=IF(ISNUMBER($B{r}),MAX(0,$B{r}/s_SlopeCO/s_SlopeDiv),"")', "0.000000")
    C.add("yh2", "y H2", "mol/mol", lambda r: f'=IF(ISNUMBER($C{r}),MAX(0,$C{r}/s_SlopeH2/s_SlopeDiv),"")', "0.000000")
    C.add("ych4", "y CH4", "Cu only", lambda r: f'=IF(AND(s_IsCu=1,ISNUMBER($D{r})),MAX(0,$D{r}/s_SlopeCH4/s_SlopeDiv),"")', "0.000000")
    C.add("yc2h4", "y C2H4", "Cu only", lambda r: f'=IF(AND(s_IsCu=1,ISNUMBER($E{r})),MAX(0,$E{r}/s_SlopeC2H4/s_SlopeDiv),"")', "0.000000")
    # below 0.5 % the CO2 peak was not integrated (the feed is CO2): no value
    # (carbon_balance.MIN_CO2)
    C.add("yco2", "y CO2", "mol/mol; blank = no CO2 peak",
          lambda r: (f'=IF(ISNUMBER($F{r}),IF($F{r}/s_SlopeCO2/s_SlopeDiv>{carbon_balance.MIN_CO2},'
                     f'$F{r}/s_SlopeCO2/s_SlopeDiv,""),"")'), "0.0000")
    C.add("am", "ADM match", "row ≤ window start",
          lambda r: f'=IF(N({C["run"]}{r})=0,"",IFERROR(MATCH({lo_adm(r)},ADM_t,1),0))', "0")
    C.add("a1", "ADM first row", "in window",
          lambda r: (f'=IF({C["am"]}{r}="","",IF({C["am"]}{r}=0,1,'
                     f'IF(INDEX(ADM_t,{C["am"]}{r})<{lo_adm(r)},{C["am"]}{r}+1,{C["am"]}{r})))'), "0")
    C.add("a2", "ADM last row", "in window",
          lambda r: f'=IF({C["am"]}{r}="","",IFERROR(MATCH({hi_adm(r)},ADM_t,1),0))', "0")
    C.add("an", "ADM readings", "in window",
          lambda r: f'=IF({C["am"]}{r}="","",MAX(0,{C["a2"]}{r}-{C["a1"]}{r}+1))', "0")
    sl = lambda r: f'INDEX(ADM_q,{C["a1"]}{r}):INDEX(ADM_q,{C["a2"]}{r})'
    C.add("amed", "ADM median, all", "sccm",
          lambda r: f'=IF(N({C["an"]}{r})=0,"",MEDIAN({sl(r)}))', "0.000")
    C.add("flow", "outlet flow used", "sccm, filtered median",
          lambda r: (f'=IF({C["amed"]}{r}="","",IFERROR(IF(s_ADMmode="median",'
                     f'MEDIAN(IF(ABS({sl(r)}-{C["amed"]}{r})<=s_ADMhw,{sl(r)})),'
                     f'MEDIAN(IF(({sl(r)}>=s_ADMlo)*({sl(r)}<=s_ADMhi),{sl(r)}))),{C["amed"]}{r}))'),
          "0.000", array=True)
    C.add("ndot", "ṅ total", "mol s⁻¹",
          lambda r: f'=IF({C["flow"]}{r}="","",{C["flow"]}{r}*0.001/60/s_Vm)', "0.000E+00")
    C.add("hp", "hold sample before", "row",
          lambda r: f'=IF(N({C["run"]}{r})=0,"",IFERROR(MATCH({TC(r)},H_t,1),0))', "0")
    C.add("hn", "hold sample after", "row (0 = none)",
          lambda r: (f'=IF({C["hp"]}{r}="","",IF({C["hp"]}{r}=0,1,IF(INDEX(H_t,{C["hp"]}{r})={TC(r)},'
                     f'{C["hp"]}{r},IF({C["hp"]}{r}<ROWS(H_t),{C["hp"]}{r}+1,0))))'), "0")
    C.add("dp", "minutes since", "sample before",
          lambda r: f'=IF(N({C["hp"]}{r})=0,"",({TC(r)}-INDEX(H_t,{C["hp"]}{r}))*1440)', "0.00")
    C.add("dn", "minutes until", "sample after",
          lambda r: f'=IF(N({C["hn"]}{r})=0,"",(INDEX(H_t,{C["hn"]}{r})-{TC(r)})*1440)', "0.00")

    def pick(r):
        p, q, U, V = C["dp"] + str(r), C["dn"] + str(r), C["hp"] + str(r), C["hn"] + str(r)
        inp = f"AND(ISNUMBER({p}),N({p})<=s_IPre)"
        inn = f"AND(ISNUMBER({q}),N({q})<=s_IPost)"
        return (f'=IF({U}="","",IF(OR({inp},{inn}),IF(AND({inp},{inn}),IF(N({p})<=N({q}),{U},{V}),'
                f'IF({inp},{U},{V})),IF(AND(ISNUMBER({p}),OR(NOT(ISNUMBER({q})),N({p})<=N({q}))),'
                f'IF(N({p})<=s_IMaxGap,{U},""),IF(AND(ISNUMBER({q}),N({q})<=s_IMaxGap),{V},""))))')
    C.add("hrow", "sample used", "row (nearest rule)", pick, "0")
    C.add("ia", "|I|", "A",
          lambda r: (f'=IF(N({C["run"]}{r})=0,"",IF(s_IMode="mean",IFERROR(AVERAGEIFS(H_IA,H_t,'
                     f'">="&({TC(r)}-s_IwinS/86400),H_t,"<="&({TC(r)}+s_IwinS/86400)),""),'
                     f'IF({C["hrow"]}{r}="","",INDEX(H_IA,{C["hrow"]}{r}))))'), "0.000000")
    C.add("ima", "|I|", "mA", lambda r: f'=IF({C["ia"]}{r}="","",{C["ia"]}{r}*1000)', "0.00")
    C.add("e", "Ewe at injection", "V",
          lambda r: f'=IF(N({C["hrow"]}{r})=0,"",INDEX(H_E,{C["hrow"]}{r}))', "0.0000")
    C.add("ok", "FE counted", "1/0",
          lambda r: (f'=IF(AND(ISNUMBER({C["ndot"]}{r}),ISNUMBER({C["ia"]}{r})),'
                     f'IF(N({C["ia"]}{r})*1000>s_Imin,1,0),0)'), "0")

    def fe(y, n_e, cu=False):
        def f(r):
            cond = f'AND({C["ok"]}{r}=1,ISNUMBER({C[y]}{r}){",s_IsCu=1" if cu else ""})'
            return f'=IF({cond},{n_e}*s_F*{C["ndot"]}{r}*{C[y]}{r}/{C["ia"]}{r}*100,"")'
        return f
    C.add("feco", "FE CO", "%", fe("yco", "s_nCO"), "0.00")
    C.add("feh2", "FE H2", "%", fe("yh2", "s_nCO"), "0.00")
    C.add("fech4", "FE CH4", "% (Cu)", fe("ych4", "s_nCH4", True), "0.00")
    C.add("fec2h4", "FE C2H4", "% (Cu)", fe("yc2h4", "s_nC2H4", True), "0.00")
    C.add("fetot", "FE total", "%",
          lambda r: (f'=IF(AND(ISNUMBER({C["feco"]}{r}),ISNUMBER({C["feh2"]}{r})),IF(s_IsCu=1,'
                     f'IF(AND(ISNUMBER({C["fech4"]}{r}),ISNUMBER({C["fec2h4"]}{r})),{C["feco"]}{r}+{C["feh2"]}{r}'
                     f'+{C["fech4"]}{r}+{C["fec2h4"]}{r},""),{C["feco"]}{r}+{C["feh2"]}{r}),"")'), "0.00")
    C.add("feun", "FE unaccounted", "%",
          lambda r: f'=IF({C["fetot"]}{r}="","",100-{C["fetot"]}{r})', "0.00")
    C.add("j", "|j|", "mA cm⁻²", lambda r: f'=IF({C["ima"]}{r}="","",{C["ima"]}{r}/s_Area)', "0.00")
    C.add("jbin", "j bin", "mA cm⁻²",
          lambda r: f'=IF(OR({C["j"]}{r}="",{C["fetot"]}{r}=""),"",ROUND({C["j"]}{r}/s_JBin,0)*s_JBin)', "0")
    C.add("pyco", "Python FE CO", "%", None, "0.00", fill=FILL_FEED)
    C.add("pytot", "Python FE total", "%", None, "0.00", fill=FILL_FEED)
    C.add("pyu", "Python ± FE total", "pp, standard uncertainty", None, "0.00", fill=FILL_FEED)
    C.add("pyqc", "Python QC flags", "see README", None, None, fill=FILL_FEED)
    C.add("pyuse", "Python: in the averages", "1/0; a flagged point counted by hand is 1", None, "0",
          fill=FILL_FEED)
    C.add("dtot", "FE total − Python", "percentage points",
          lambda r: (f'=IF(AND(ISNUMBER({C["fetot"]}{r}),ISNUMBER({C["pytot"]}{r})),'
                     f'{C["fetot"]}{r}-{C["pytot"]}{r},IF(ISNUMBER({C["fetot"]}{r})=ISNUMBER({C["pytot"]}{r}),'
                     f'"","only one has FE"))'), "0.0000")
    # as the app decides it (no flag, unless chosen otherwise by hand); a table
    # without that column: the points without a flag
    C.add("use", "in the averages", "1/0 (see s_AvgFlagged)",
          lambda r: (f'=IF(AND(ISNUMBER({C["fetot"]}{r}),OR(s_AvgFlagged=1,'
                     f'IF({C["pyuse"]}{r}="",{C["pyqc"]}{r}="",{C["pyuse"]}{r}=1))),1,0)'), "0")
    lo_m = lambda r: f"({A(r)}-s_ADMstart/1440)"
    C.add("mm", "MFC match", "row ≤ window start",
          lambda r: f'=IF(N({C["run"]}{r})=0,"",IFERROR(MATCH({lo_m(r)},MFC_t,1),0))', "0")
    C.add("m1", "MFC first row", "",
          lambda r: (f'=IF({C["mm"]}{r}="","",IF({C["mm"]}{r}=0,1,'
                     f'IF(INDEX(MFC_t,{C["mm"]}{r})<{lo_m(r)},{C["mm"]}{r}+1,{C["mm"]}{r})))'), "0")
    C.add("m2", "MFC last row", "",
          lambda r: f'=IF({C["mm"]}{r}="","",IFERROR(MATCH({hi_adm(r)},MFC_t,1),0))', "0")
    C.add("mfc", "MFC inlet", "sccm, median",
          lambda r: (f'=IF({C["mm"]}{r}="","",IF({C["m2"]}{r}<{C["m1"]}{r},"",'
                     f'MEDIAN(INDEX(MFC_q,{C["m1"]}{r}):INDEX(MFC_q,{C["m2"]}{r}))))'), "0.000")
    # Carbon balance, as engine/carbon_balance.py: every flow in sccm AT THE MFC
    # REFERENCE (outlet reading x s_VmMFC / s_Vm), so inlet and outlet compare.
    C.add("co2out", "CO2 out", "sccm at the MFC reference",
          lambda r: (f'=IF(OR({C["flow"]}{r}="",{C["yco2"]}{r}=""),"",'
                     f'{C["flow"]}{r}*{C["yco2"]}{r}*s_VmMFC/s_Vm)'), "0.000")
    C.add("coout", "carbon in products out", "sccm at the MFC reference (CO; Cu: + CH4 + 2 C2H4)",
          lambda r: (f'=IF(OR({C["flow"]}{r}="",{C["yco"]}{r}=""),"",{C["flow"]}{r}*({C["yco"]}{r}'
                     f'+IF(s_IsCu=1,N({C["ych4"]}{r})+2*N({C["yc2h4"]}{r}),0))*s_VmMFC/s_Vm)'), "0.000")
    C.add("co2un", "CO2 lost", "inlet − CO2 out − carbon in products, sccm",
          lambda r: (f'=IF(OR({C["mfc"]}{r}="",{C["co2out"]}{r}="",{C["coout"]}{r}=""),"",'
                     f'{C["mfc"]}{r}*s_MFCfac-{C["co2out"]}{r}-{C["coout"]}{r})'), "0.000")
    C.add("co2j", "as charge", "mA cm⁻², 2 e⁻ per CO3²⁻",
          lambda r: f'=IF({C["co2un"]}{r}="","",2*s_F*({C["co2un"]}{r}*0.001/60/s_VmMFC)/s_Area*1000)', "0.00")
    C.add("clos", "GC closure", "y CO2 + CO + H2 (+ CH4 + C2H4); 1 = all seen",
          lambda r: (f'=IF(OR({C["yco2"]}{r}="",{C["yco"]}{r}=""),"",{C["yco2"]}{r}+{C["yco"]}{r}+N({C["yh2"]}{r})'
                     f'+IF(s_IsCu=1,N({C["ych4"]}{r})+N({C["yc2h4"]}{r}),0))'), "0.000")
    C.add("co2e", "CO2 lost per e⁻", "0.5 carbonate, 1.0 bicarbonate",
          lambda r: (f'=IF(OR({C["co2un"]}{r}="",N({C["ok"]}{r})=0),"",'
                     f'({C["co2un"]}{r}*0.001/60/s_VmMFC)/({C["ia"]}{r}/s_F))'), "0.000")
    C.add("pyco2e", "Python CO2 lost per e⁻", "GC estimate", None, "0.000", fill=FILL_FEED)
    C.add("pyclos", "Python GC closure", "", None, "0.000", fill=FILL_FEED)
    C.add("dco2e", "CO2 per e⁻ − Python", "",
          lambda r: (f'=IF(AND(ISNUMBER({C["co2e"]}{r}),ISNUMBER({C["pyco2e"]}{r})),'
                     f'{C["co2e"]}{r}-{C["pyco2e"]}{r},"")'), "0.0000")
    cu_now = str(g("CATALYST", "Ag")).strip().lower() == "cu"      # charts also show CH4 and C2H4
    for key, src in ([("fco", "feco"), ("fh2", "feh2"), ("ftot", "fetot"), ("fflow", "flow")]
                     + ([("fch4c", "fech4"), ("fc2h4c", "fec2h4")] if cu_now else [])):
        C.add(key, f"chart: {src}", "no point where #N/A",
              (lambda s: lambda r: f'=IF(ISNUMBER({C[s]}{r}),{C[s]}{r},NA())')(src), "0.00", fill=FILL_FEED)

    pyvals = {}
    if py is not None and len(py) == n:
        pyvals = {"pyco": py["FE_CO"].tolist(), "pytot": py["FE_total"].tolist(),
                  "pyqc": (py["qc_flags"].astype("object").where(py["qc_flags"].notna(), "").tolist()
                           if "qc_flags" in py else [""] * n),
                  "pyu": py["u_FE_total"].tolist() if "u_FE_total" in py else [None] * n}
        if "qc_in_average" in py:
            pyvals["pyuse"] = [1 if u else 0 for u in
                               py["qc_in_average"].astype(str).str.lower().eq("true")]
        cb = R.get("carbon_balance")
        if cb is not None and not getattr(cb, "empty", True):
            key = pd.to_datetime(py["datetime"]).astype("datetime64[ns]")
            look = cb.assign(datetime=pd.to_datetime(cb["datetime"]).astype("datetime64[ns]")) \
                     .drop_duplicates("datetime").set_index("datetime")
            # Python leaves out FE-flagged points only in its summary; the table has them all
            pyvals["pyco2e"] = look["CO2_per_e"].reindex(key).tolist()
            pyvals["pyclos"] = look["closure"].reindex(key).tolist()
    for key, letter, title, unit, fn, fmt, array, fill in C.spec:
        put(ws, f"{letter}6", title, bold=True, fill=FILL_HDR_CALC,
            align=Alignment(wrap_text=True, vertical="center"))
        put(ws, f"{letter}5", unit, font=F_NOTE)
        for i in range(n):
            r = R0 + i
            cell = ws[f"{letter}{r}"]
            if fn is None:
                vals = pyvals.get(key)
                v = _py(vals[i]) if vals is not None else None
                cell.value = None if (v is None or v == "") else v      # 0.0 is a value
            else:
                txt = fn(r)
                cell.value = ArrayFormula(f"{letter}{r}", txt) if array else txt
            if fmt:
                cell.number_format = fmt
            if fill:
                cell.fill = fill
    for nm, key in [("GC_h", "h"), ("GC_run", "run"), ("GC_FEco", "feco"), ("GC_FEh2", "feh2"),
                    ("GC_FEch4", "fech4"), ("GC_FEc2h4", "fec2h4"), ("GC_FEtot", "fetot"),
                    ("GC_j", "j"), ("GC_jbin", "jbin"), ("GC_E", "e"), ("GC_dtot", "dtot"),
                    ("GC_flow", "flow"), ("GC_co2j", "co2j"), ("GC_co2e", "co2e"),
                    ("GC_clos", "clos"), ("GC_use", "use")]:
        name_range(wb, nm, "GC", C[key], n)
    name_range(wb, "GC_t", "GC", "A", n)
    widths(ws, {get_column_letter(i): 11 for i in range(1, C.i)})
    ws.column_dimensions["A"].width = 20
    ws.sheet_properties.tabColor = TAB_CALC

    # ---- Steps (per current-density bin) --------------------------------
    st = wb.create_sheet("Steps", 3)
    tab_title(st, "Averages per current-density bin",
              "Bins are |j| rounded to the nearest multiple of s_JBin; injections with an FE value "
              "and, unless s_AvgFlagged = 1, without a quality flag.")
    k_rows = 40
    cols = [("A", "j bin", "mA cm⁻²"), ("B", "n", "injections"), ("C", "|j| mean", "mA cm⁻²"),
            ("D", "Ewe mean", "V"), ("E", "FE CO", "%"), ("F", "± sd", ""), ("G", "FE H2", "%"),
            ("H", "± sd", ""), ("I", "FE CH4", "% (Cu)"), ("J", "FE C2H4", "% (Cu)"),
            ("K", "FE total", "%"), ("L", "± sd", ""), ("M", "peak FE C2H4", "% (Cu)"),
            ("N", "C2H4 / C1", "FE ratio (Cu)")]
    header_row(st, cols, calc=True)
    used = "ISNUMBER(GC_jbin)*(GC_use=1)"
    for i in range(k_rows):
        r = R0 + i
        a = f"A{r}"
        if i == 0:
            st[a] = ArrayFormula(a, f'=IFERROR(SMALL(IF({used},GC_jbin),1),"")')
        else:
            st[a] = ArrayFormula(a, f'=IF(A{r-1}="","",IFERROR(SMALL(IF({used}*(GC_jbin>A{r-1}),GC_jbin),1),""))')
        e = f'IF({a}="","",'
        st[f"B{r}"] = f'={e}COUNTIFS(GC_jbin,{a},GC_use,1))'
        st[f"C{r}"] = f'={e}AVERAGEIFS(GC_j,GC_jbin,{a},GC_use,1))'
        st[f"D{r}"] = f'={e}IFERROR(AVERAGEIFS(GC_E,GC_jbin,{a},GC_use,1),""))'
        for c, rng in [("E", "GC_FEco"), ("G", "GC_FEh2"), ("K", "GC_FEtot")]:
            st[f"{c}{r}"] = f'={e}AVERAGEIFS({rng},GC_jbin,{a},GC_use,1))'
        for c, rng in [("F", "GC_FEco"), ("H", "GC_FEh2"), ("L", "GC_FEtot")]:
            st[f"{c}{r}"] = ArrayFormula(
                f"{c}{r}", f'=IF(OR({a}="",N(B{r})<2),"",STDEV(IF((GC_jbin={a})*(GC_use=1),{rng})))')
        st[f"I{r}"] = f'={e}IF(s_IsCu=1,AVERAGEIFS(GC_FEch4,GC_jbin,{a},GC_use,1),""))'
        st[f"J{r}"] = f'={e}IF(s_IsCu=1,AVERAGEIFS(GC_FEc2h4,GC_jbin,{a},GC_use,1),""))'
        st[f"M{r}"] = ArrayFormula(
            f"M{r}", f'=IF(OR({a}="",s_IsCu<>1),"",MAX(IF((GC_jbin={a})*(GC_use=1),GC_FEc2h4)))')
        st[f"N{r}"] = f'=IF(OR({a}="",s_IsCu<>1),"",IFERROR(J{r}/(E{r}+I{r}),""))'
        for c, f in zip("ABCDEFGHIJKLMN", ["0", "0", "0.00", "0.000", "0.00", "0.00", "0.00", "0.00",
                                            "0.00", "0.00", "0.00", "0.00", "0.00", "0.00"]):
            st[f"{c}{r}"].number_format = f
    widths(st, {c: 11 for c in "ABCDEFGHIJKLMN"})
    st.sheet_properties.tabColor = TAB_CALC

    # ---- TimeBins ---------------------------------------------------------
    tb = wb.create_sheet("TimeBins", 4)
    tab_title(tb, "Averages per time window",
              "Window length = s_TimeBinH hours from s_T0; injections with an FE value and, "
              "unless s_AvgFlagged = 1, without a quality flag.")
    header_row(tb, [("A", "from", "h"), ("B", "to", "h"), ("C", "n", ""), ("D", "FE CO", "%"),
                    ("E", "FE H2", "%"), ("F", "FE total", "%"), ("G", "|j|", "mA cm⁻²"),
                    ("H", "Ewe", "V")], calc=True)
    max_h = float(((hold["datetime"].max() - t0).total_seconds() / 3600.0)) if len(hold) else 0
    n_tb = int(np.clip(np.ceil(max(max_h, 1) / 0.25) + 2, 10, 600))
    crit = lambda r: f'GC_h,">="&A{r},GC_h,"<"&B{r},GC_FEtot,">-1E+300",GC_use,1'
    for i in range(n_tb):
        r = R0 + i
        tb[f"A{r}"] = f'=IF({i}*s_TimeBinH>MAX(GC_h),"",{i}*s_TimeBinH)'
        tb[f"B{r}"] = f'=IF(A{r}="","",A{r}+s_TimeBinH)'
        tb[f"C{r}"] = f'=IF(A{r}="","",COUNTIFS({crit(r)}))'
        for c, rng in [("D", "GC_FEco"), ("E", "GC_FEh2"), ("F", "GC_FEtot"), ("G", "GC_j"), ("H", "GC_E")]:
            tb[f"{c}{r}"] = f'=IF(N(C{r})=0,"",IFERROR(AVERAGEIFS({rng},{crit(r)}),""))'
        for c, f in zip("ABCDEFGH", ["0.00", "0.00", "0", "0.00", "0.00", "0.00", "0.00", "0.000"]):
            tb[f"{c}{r}"].number_format = f
    widths(tb, {c: 11 for c in "ABCDEFGH"})
    tb.sheet_properties.tabColor = TAB_CALC

    # ---- Results ----------------------------------------------------------
    tab_title(res, "RESULTS — calculated from the other tabs", "Nothing to edit here.")
    res.freeze_panes = None
    lines = [
        ("GC injections", "=COUNT(GC_t)", "0"),
        ("  at or after s_T0", "=SUM(GC_run)", "0"),
        ("  with an FE value", "=COUNT(GC_FEtot)", "0"),
        ("  in the averages below (no quality flag or chosen by hand, see s_AvgFlagged)", "=SUM(GC_use)", "0"),
        ("Mean FE CO (%)", '=IFERROR(AVERAGEIFS(GC_FEco,GC_use,1),"")', "0.00"),
        ("Mean FE H2 (%)", '=IFERROR(AVERAGEIFS(GC_FEh2,GC_use,1),"")', "0.00"),
        ("Mean FE CH4 (%, Cu)", '=IF(s_IsCu=1,IFERROR(AVERAGEIFS(GC_FEch4,GC_use,1),""),"")', "0.00"),
        ("Mean FE C2H4 (%, Cu)", '=IF(s_IsCu=1,IFERROR(AVERAGEIFS(GC_FEc2h4,GC_use,1),""),"")', "0.00"),
        ("Peak FE C2H4 (%, Cu)", "ARRAY:=IF(s_IsCu=1,IFERROR(MAX(IF(GC_use=1,GC_FEc2h4)),\"\"),\"\")", "0.00"),
        ("Mean FE total (%)", '=IFERROR(AVERAGEIFS(GC_FEtot,GC_use,1),"")', "0.00"),
        ("Injections with FE total > 105 %", '=COUNTIF(GC_FEtot,">105")', "0"),
        ("AGREEMENT WITH THE PYTHON RESULTS", None, None),
        ("Injections compared", "=COUNT(GC_dtot)", "0"),
        ("Largest |difference| in FE total (pp)",
         '=IF(COUNT(GC_dtot)=0,"",MAX(MAX(GC_dtot),-MIN(GC_dtot)))', "0.0000"),
        ("Injections with FE in only one of the two", '=COUNTIF(GC_dtot,"only one has FE")', "0"),
    ]
    r = 5
    for label, f, fmt in lines:
        if f is None:
            r += 1
            put(res, f"A{r}", label, bold=True, fill=FILL_RES)
        else:
            put(res, f"A{r}", label)
            c = res[f"B{r}"]
            c.value = ArrayFormula(f"B{r}", f[6:]) if f.startswith("ARRAY:") else f
            c.font = F_B
            if fmt:
                c.number_format = fmt
        r += 1
    put(res, f"A{r+1}", "0 differences mean this workbook reproduces the Python FE exactly. After "
        "you change a setting, the difference shows how far each point moved.", font=F_NOTE)
    widths(res, {"A": 54, "B": 16})
    ch = scatter("Faradaic efficiency vs time", "time since s_T0 (h)", "FE (%)", w=22, h=10)
    hc, last = B.ci(C["h"]), R0 + n - 1
    for key, nm, colr in ([("fco", "FE CO", "D55E00"), ("fh2", "FE H2", "0072B2")]
                          + ([("fc2h4c", "FE C2H4", "CC79A7"), ("fch4c", "FE CH4", "009E73")] if cu_now else [])
                          + [("ftot", "FE total", "444444")]):
        add_series(ch, ws, hc, B.ci(C[key]), R0, last, nm, marker=True, line=False, color=colr)
    res.add_chart(ch, "D5")
    ch2 = scatter("FE vs current density (Steps)", "|j| (mA cm⁻²)", "FE (%)", w=16, h=10)
    for c, nm, colr in ([("E", "FE CO", "D55E00"), ("G", "FE H2", "0072B2")]
                        + ([("J", "FE C2H4", "CC79A7"), ("I", "FE CH4", "009E73")] if cu_now else [])
                        + [("K", "FE total", "444444")]):
        add_series(ch2, st, 3, B.ci(c), R0, R0 + k_rows - 1, nm, marker=True, line=True, color=colr)
    res.add_chart(ch2, "D27")
    ch3 = scatter("Outlet flow used for FE", "time since s_T0 (h)", "flow (sccm)", w=16, h=10)
    add_series(ch3, ws, hc, B.ci(C["fflow"]), R0, last, "flow used", marker=True, line=False, color="7F7F7F")
    res.add_chart(ch3, "M27")
    res.sheet_properties.tabColor = TAB_RES

    wb.calculation.fullCalcOnLoad = True
    wb.save(out_path)
    log_fn(f"   [xlsx] {os.path.basename(out_path)}: {n} injections, {len(adm)} ADM, "
           f"{len(mfc)} MFC, {len(hold)} hold samples")
    return out_path


# ═════════════════════════════════════════════════════════════════
#  2.  EIS AND ECM  (values + Nyquist viewer)
# ═════════════════════════════════════════════════════════════════
def parse_ecm_table(path):
    """604_EIS_DRT_ECM_table.txt -> (per-loop DataFrame, per-arc DataFrame).

    A loop line has 13 numbers (loop, t/h, lambda, Rs, Rpol, #pk, arc, R, n, C,
    fchar, DRT%, ECM%); each further arc of that loop is a 5-number line
    (arc, R, n, C, fchar). 'nan' is accepted anywhere."""
    if not path or not os.path.isfile(path):
        return None, None

    def nums(tokens):
        try:
            return [float(t) for t in tokens]
        except ValueError:
            return None
    loops, arcs, cur = [], [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        tok = line.split()
        if not tok or not tok[0].isdigit():
            continue
        v = nums(tok)
        if v is not None and len(v) == 13:
            cur = dict(loop=int(v[0]), t_h=v[1], **{"lambda": v[2]}, Rs_Ohm=v[3], Rpol_Ohm=v[4],
                       n_peaks=int(v[5]) if np.isfinite(v[5]) else None,
                       DRT_rmse_pct=v[11], ECM_rmse_pct=v[12])
            loops.append(cur)
            arcs.append(dict(loop=cur["loop"], t_h=cur["t_h"], arc=int(v[6]), R_Ohm=v[7],
                             n=v[8], C_mF=v[9], fchar_Hz=v[10]))
        elif v is not None and len(v) == 5 and cur is not None:
            arcs.append(dict(loop=cur["loop"], t_h=cur["t_h"], arc=int(v[0]), R_Ohm=v[1],
                             n=v[2], C_mF=v[3], fchar_Hz=v[4]))
        else:
            cur = None
    if not loops:
        return None, None
    return pd.DataFrame(loops), pd.DataFrame(arcs)


def build_eis(figdir, out_path, log_fn=print):
    pts = _read_csv(os.path.join(figdir, "453_electrode_we_EIS.csv"))
    if pts is None or pts.empty:
        log_fn("   [xlsx] EIS workbook skipped: no impedance export (453_electrode_we_EIS.csv)")
        return None
    pts = pts.copy()
    key = pts["file"].astype(str) + "|" + pts["cycle"].astype(str)
    order = {k: i + 1 for i, k in enumerate(dict.fromkeys(key))}
    pts.insert(0, "spectrum", key.map(order))
    wb = Workbook()
    readme_sheet(wb, "FULL CELL — IMPEDANCE AND EQUIVALENT-CIRCUIT FITS", [
        ("WHAT THIS WORKBOOK HOLDS", "h"),
        ("Every impedance point of the run, per-cycle results and the multi-arc ECM fits. These "
         "are VALUES computed by the Python pipeline (fits need an optimiser Excel does not "
         "have); the settings used are in the run folder's settings_used.yaml.", "p"),
        ("TABS", "h"),
        ("Nyquist: type a spectrum number in the yellow cell to plot it.  Spectra: one row per "
         "spectrum (file, cycle, time, points).  EIS_points: all points.  Hold_cycles: HFR, "
         "Randles/CPE values and potentials per GEIS cycle.  ECM_loops / ECM_arcs: the DRT-seeded "
         "multi-arc fit per loop and per arc.  Trends: resistances vs time.", "p"),
    ])
    # EIS points
    ws = wb.create_sheet("EIS_points")
    cols = ["spectrum", "file", "cycle", "elapsed_h", "freq_Hz", "Re_Z_Ohm", "minus_Im_Z_Ohm",
            "Z_mod_Ohm", "phase_deg", "Re_Z_Ohm_cm2", "minus_Im_Z_Ohm_cm2", "I_dc_mA"]
    cols = [c for c in cols if c in pts.columns]
    tab_title(ws, "All impedance points", "Values from the Python export 453_electrode_we_EIS.csv.")
    header_row(ws, [(get_column_letter(i + 1), c, "") for i, c in enumerate(cols)], calc=True)
    write_frame(ws, pts, cols)
    npts = len(pts)
    for nm, c in [("EIS_spec", "spectrum"), ("EIS_re", "Re_Z_Ohm"), ("EIS_im", "minus_Im_Z_Ohm"),
                  ("EIS_f", "freq_Hz")]:
        name_range(wb, nm, "EIS_points", get_column_letter(cols.index(c) + 1), npts)
    widths(ws, {"B": 34})
    ws.sheet_properties.tabColor = TAB_DATA
    # spectra index
    spec = (pts.groupby("spectrum", sort=True)
            .agg(file=("file", "first"), cycle=("cycle", "first"), elapsed_h=("elapsed_h", "first"),
                 points=("freq_Hz", "size"), f_max_Hz=("freq_Hz", "max"), f_min_Hz=("freq_Hz", "min"))
            .reset_index())
    sp = wb.create_sheet("Spectra")
    tab_title(sp, "One row per spectrum", "Spectrum numbers are used by the Nyquist viewer.")
    scol = list(spec.columns)
    header_row(sp, [(get_column_letter(i + 1), c, "") for i, c in enumerate(scol)], calc=True)
    write_frame(sp, spec, scol)
    for nm, c in [("SP_n", "spectrum"), ("SP_file", "file"), ("SP_cycle", "cycle"), ("SP_h", "elapsed_h")]:
        name_range(wb, nm, "Spectra", get_column_letter(scol.index(c) + 1), len(spec))
    widths(sp, {"B": 34})
    sp.sheet_properties.tabColor = TAB_DATA
    # Nyquist viewer
    nv = wb.create_sheet("Nyquist", 1)
    put(nv, "A1", "Nyquist viewer", font=F_T)
    put(nv, "A3", "Spectrum number", bold=True)
    c = put(nv, "B3", 1, font=F_IN, fill=FILL_IN)
    c.comment = Comment("Type any number from the Spectra tab.", "workbook")
    put(nv, "A4", "file / cycle / time (h)")
    nv["B4"] = '=IFERROR(INDEX(SP_file,MATCH($B$3,SP_n,0))&"  cycle "&INDEX(SP_cycle,MATCH($B$3,SP_n,0))&"  at "&TEXT(INDEX(SP_h,MATCH($B$3,SP_n,0)),"0.00")&" h","not found")'
    put(nv, "D3", "first row", font=F_NOTE)
    nv["E3"] = "=IFERROR(MATCH($B$3,EIS_spec,0),0)"
    put(nv, "D4", "points", font=F_NOTE)
    nv["E4"] = "=COUNTIF(EIS_spec,$B$3)"
    maxp = int(spec["points"].max())
    header_row(nv, [("A", "k", ""), ("B", "Re Z", "Ω"), ("C", "−Im Z", "Ω"), ("D", "f", "Hz")], calc=True)
    for k in range(1, maxp + 1):
        r = R0 + k - 1
        nv[f"A{r}"] = k
        for colx, rng in [("B", "EIS_re"), ("C", "EIS_im"), ("D", "EIS_f")]:
            nv[f"{colx}{r}"] = f"=IF(AND($E$3>0,A{r}<=$E$4),INDEX({rng},$E$3+A{r}-1),NA())"
    ch = scatter("Nyquist", "Re Z (Ω)", "−Im Z (Ω)", w=16, h=12)
    add_series(ch, nv, 2, 3, R0, R0 + maxp - 1, "selected spectrum", marker=True, line=True, color="0072B2")
    nv.add_chart(ch, "F3")
    nv.sheet_properties.tabColor = TAB_RES
    widths(nv, {"A": 22, "B": 60})
    # hold cycles
    hc, hc_name = None, ""
    for hc_name in ("402_polarization_and_EIS_per_current.csv", "402_polarization_and_EIS_per_potential.csv"):
        hc = _read_csv(os.path.join(figdir, hc_name))
        if hc is not None and not hc.empty:
            break
        hc = None
    if hc is not None:
        hs = wb.create_sheet("Hold_cycles")
        tab_title(hs, "Per spectrum under load: potentials, HFR, Randles/CPE fit",
                  f"Values from {hc_name}.")
        hcols = list(hc.columns)
        header_row(hs, [(get_column_letter(i + 1), c, "") for i, c in enumerate(hcols)], calc=True)
        write_frame(hs, hc, hcols)
        hs.sheet_properties.tabColor = TAB_DATA
    # ECM
    loops, arcs = parse_ecm_table(next((p for p in [os.path.join(figdir, "604_EIS_DRT_ECM_table.txt"),
                                                    os.path.join(figdir, "63_EIS_DRT_ECM_table.txt")]
                                        if os.path.isfile(p)), None))
    if loops is not None:
        for nm, df in [("ECM_loops", loops), ("ECM_arcs", arcs)]:
            e = wb.create_sheet(nm)
            tab_title(e, "Multi-arc ECM: " + ("one row per loop" if nm == "ECM_loops" else "one row per arc"),
                      "Values from the DRT/ECM table (arc 1 = highest characteristic frequency).")
            ec = list(df.columns)
            header_row(e, [(get_column_letter(i + 1), c, "") for i, c in enumerate(ec)], calc=True)
            write_frame(e, df, ec)
            e.sheet_properties.tabColor = TAB_DATA
        tr = wb.create_sheet("Trends", 2)
        put(tr, "A1", "Resistances vs time (ECM, values)", font=F_T)
        ch = scatter("R_s and R_pol vs time", "time (h)", "R (Ω)", w=22, h=11)
        el = wb["ECM_loops"]
        add_series(ch, el, 2, list(loops.columns).index("Rs_Ohm") + 1, R0, R0 + len(loops) - 1,
                   "R_s", marker=True, line=False, color="444444")
        add_series(ch, el, 2, list(loops.columns).index("Rpol_Ohm") + 1, R0, R0 + len(loops) - 1,
                   "R_pol", marker=True, line=False, color="D55E00")
        tr.add_chart(ch, "A3")
        tr.sheet_properties.tabColor = TAB_RES
    wb.calculation.fullCalcOnLoad = True
    wb.save(out_path)
    log_fn(f"   [xlsx] {os.path.basename(out_path)}: {len(spec)} spectra, {npts} points"
           + (f", {len(loops)} ECM loops" if loops is not None else ""))
    return out_path


# ═════════════════════════════════════════════════════════════════
#  3.  DRT  (values + live band resistances)
# ═════════════════════════════════════════════════════════════════
def build_drt(figdir, S, out_path, log_fn=print):
    # The hold spectra when the run has a long hold; otherwise the spectra the
    # DRT was run on anyway (one per current step), so a short staircase run
    # also gets its DRT workbook.
    sp, what = None, ""
    step = ("every {} (this run has no long series of spectra, so a 'cycle' below is one {}, "
            "numbered as in the 651_EIS_DRT_loopNN figures)")
    for fname, what in [("602_EIS_DRT_spectra_hold_long.csv", "every hold cycle"),
                        ("603_EIS_DRT_spectra_per_current_long.csv", step.format("current step", "current step")),
                        ("603_EIS_DRT_spectra_per_potential_long.csv", step.format("potential step", "potential step")),
                        ("65_EIS_DRT_spectra_long.csv", "every analysed loop")]:
        sp = _read_csv(os.path.join(figdir, fname))
        if sp is not None and not sp.empty and "gamma_Ohm" in sp.columns:
            break
        sp = None
    if sp is None:
        log_fn("   [xlsx] DRT workbook skipped: no DRT spectra export")
        return None
    sp = sp.sort_values(["loop", "freq_Hz"], kind="stable").reset_index(drop=True)
    sp["ln_tau"] = np.log(1.0 / (2.0 * np.pi * sp["freq_Hz"].astype(float)))
    sp["gamma_pos"] = sp["gamma_Ohm"].clip(lower=0)
    if "in_band" not in sp.columns:
        sp["in_band"] = 1
    sp["in_band"] = sp["in_band"].astype(int)
    ok = np.isfinite(sp["gamma_Ohm"].astype(float))
    sp.loc[~ok, "in_band"] = 0
    wb = Workbook()
    readme_sheet(wb, "FULL CELL — DISTRIBUTION OF RELAXATION TIMES", [
        ("WHAT THIS WORKBOOK HOLDS", "h"),
        (f"The DRT spectrum γ(τ) of {what}, computed by the Python pipeline (the "
         "inversion needs a solver Excel does not have), and the band resistances, which ARE "
         "live: edit the band edges on the Bands tab and every band resistance updates.", "p"),
        ("BAND RESISTANCE", "h"),
        ("R_band = ∫ γ d ln τ over the band, by the trapezoid rule on each spectrum's own "
         "measured points (in_band = 1), with γ < 0 set to 0 and at least 5 points needed. The "
         "Python oscillation analysis (columns 'Python osc.') uses the same rule after "
         "resampling every spectrum onto one common 400-point frequency grid, so the two agree "
         "closely but not exactly (within about 3 % on the example run).", "p"),
        ("TABS", "h"),
        ("Bands: edges (yellow) and resistance per cycle.  Viewer: pick a cycle to plot γ(f).  "
         "Cycles: one row per cycle with its rows on DRT_spectra.  DRT_spectra: all points.  "
         "Summary: Python per-cycle results (λ, R_inf, band R, FE).  Peaks: tracked DRT peaks.",
         "p"),
    ])
    # spectra
    ds = wb.create_sheet("DRT_spectra")
    cols = ["loop", "elapsed_h", "freq_Hz", "tau_s", "gamma_Ohm", "in_band", "ln_tau", "gamma_pos"]
    tab_title(ds, "DRT spectra (values)", "Sorted by cycle, then frequency. ln τ and γ≥0 are used "
                                          "by the band integration.")
    header_row(ds, [(get_column_letter(i + 1), c, "") for i, c in enumerate(cols)], calc=True)
    write_frame(ds, sp, cols)
    n = len(sp)
    for nm, c in [("D_loop", "A"), ("D_f", "C"), ("D_g", "E"), ("D_in", "F"), ("D_x", "G"), ("D_gp", "H")]:
        name_range(wb, nm, "DRT_spectra", c, n)
    ds.sheet_properties.tabColor = TAB_DATA
    # cycles
    sp["row"] = np.arange(R0, R0 + n)
    cyc = (sp.groupby("loop", sort=True)
           .agg(elapsed_h=("elapsed_h", "first"), first=("row", "min"), last=("row", "max"))
           .reset_index())
    cyc["first"] -= R0 - 1
    cyc["last"] -= R0 - 1
    cy = wb.create_sheet("Cycles")
    tab_title(cy, "One row per cycle", "first/last = positions within the DRT_spectra ranges.")
    header_row(cy, [("A", "loop", ""), ("B", "elapsed", "h"), ("C", "first", "row in range"),
                    ("D", "last", "row in range")], calc=True)
    write_frame(cy, cyc, ["loop", "elapsed_h", "first", "last"])
    for nm, c in [("C_loop", "A"), ("C_h", "B"), ("C_first", "C"), ("C_last", "D")]:
        name_range(wb, nm, "Cycles", c, len(cyc))
    cy.sheet_properties.tabColor = TAB_DATA
    # bands
    bands = getattr(S, "OSC_FIXED_BANDS", None) or [
        {"f_min_hz": 0.1, "f_max_hz": 2.0, "label": "0.1-2 Hz"},
        {"f_min_hz": 2.0, "f_max_hz": 20.0, "label": "2-20 Hz"},
        {"f_min_hz": 20.0, "f_max_hz": 250.0, "label": "20-250 Hz"},
        {"f_min_hz": 250.0, "f_max_hz": None, "label": ">=250 Hz"}]
    bands = list(bands)[:6]
    bd = wb.create_sheet("Bands", 1)
    put(bd, "A1", "Band resistances per cycle (live)", font=F_T)
    put(bd, "A2", "Edit the yellow band edges (Hz). A blank upper edge = top of the measured "
                  "range. Resistances in Ω.", font=F_NOTE)
    noted = any(b.get("role") for b in bands)               # a note of the researcher's own, if one was given
    for j, (h, w) in enumerate([("band", 14), ("f from (Hz)", 12), ("f to (Hz)", 12)] + ([("note", 16)] if noted else [])):
        put(bd, f"{get_column_letter(1 + j)}3", h, bold=True, fill=FILL_HDR_CALC)
        bd.column_dimensions[get_column_letter(1 + j)].width = w
    for i, b in enumerate(bands):
        r = 4 + i
        put(bd, f"A{r}", b.get("label", f"band {i + 1}"))
        put(bd, f"B{r}", b.get("f_min_hz"), font=F_IN, fill=FILL_IN)
        put(bd, f"C{r}", b.get("f_max_hz"), font=F_IN, fill=FILL_IN)
        if noted:
            put(bd, f"D{r}", b.get("role", ""), font=F_NOTE)
    pyb = _read_csv(os.path.join(figdir, "701_oscillation_bands.csv"))
    hdr = 12
    put(bd, f"A{hdr}", "loop", bold=True, fill=FILL_HDR_CALC)
    put(bd, f"B{hdr}", "elapsed (h)", bold=True, fill=FILL_HDR_CALC)
    bcols = []
    for i, b in enumerate(bands):
        c1 = get_column_letter(3 + i)
        bcols.append(c1)
        bd[f"{c1}{hdr}"] = f"=A{4 + i}"
        bd[f"{c1}{hdr}"].font, bd[f"{c1}{hdr}"].fill = F_B, FILL_HDR_CALC
    pcols = []
    if pyb is not None:
        for i, b in enumerate(bands):
            nm = f"{b.get('label')}_R"
            if nm in pyb.columns:
                c2 = get_column_letter(3 + len(bands) + i)
                pcols.append((c2, nm, i))
                put(bd, f"{c2}{hdr}", f"Python osc. {b.get('label')}", bold=True, fill=FILL_FEED)
    for k, row in cyc.iterrows():
        r = hdr + 1 + k
        bd[f"A{r}"] = int(row["loop"])
        bd[f"B{r}"] = float(row["elapsed_h"])
        bd[f"B{r}"].number_format = "0.000"
        f, l = int(row["first"]), int(row["last"])
        rg = lambda nm, a, b_: f"INDEX({nm},{a}):INDEX({nm},{b_})"
        for i, c1 in enumerate(bcols):
            lo, hi = f"$B${4 + i}", f'IF($C${4 + i}="",1E+300,$C${4 + i})'
            cnt = (f"SUMPRODUCT(({rg('D_f', f, l)}>={lo})*({rg('D_f', f, l)}<={hi})"
                   f"*({rg('D_in', f, l)}=1))")
            m1 = f"({rg('D_f', f, l - 1)}>={lo})*({rg('D_f', f, l - 1)}<={hi})*({rg('D_in', f, l - 1)}=1)"
            m2 = f"({rg('D_f', f + 1, l)}>={lo})*({rg('D_f', f + 1, l)}<={hi})*({rg('D_in', f + 1, l)}=1)"
            trap = (f"SUMPRODUCT({m1}*{m2}*({rg('D_gp', f, l - 1)}+{rg('D_gp', f + 1, l)})/2"
                    f"*ABS({rg('D_x', f, l - 1)}-{rg('D_x', f + 1, l)}))")
            bd[f"{c1}{r}"] = f'=IF({cnt}<5,"",{trap})'
            bd[f"{c1}{r}"].number_format = "0.00000"
        j = None
        if pyb is not None and "t_h" in pyb.columns:
            dt = (pyb["t_h"] - float(row["elapsed_h"])).abs()
            j = int(dt.idxmin()) if len(dt) and dt.min() < 1e-3 else None
        if j is not None:
            for c2, nm, i in pcols:
                v = _py(pyb[nm].iloc[j])
                bd[f"{c2}{r}"] = v
                bd[f"{c2}{r}"].number_format = "0.00000"
                bd[f"{c2}{r}"].fill = FILL_FEED
    last = hdr + len(cyc)
    if pcols:
        put(bd, f"F{3}", "largest |live − Python osc.| / Python osc.", bold=True)
        for c2, nm, i in pcols:
            c1 = bcols[i]
            bd[f"G{4 + i}"] = ArrayFormula(
                f"G{4 + i}",
                f'=IFERROR(MAX(IF(ISNUMBER({c1}{hdr + 1}:{c1}{last})*ISNUMBER({c2}{hdr + 1}:{c2}{last}),'
                f'ABS({c1}{hdr + 1}:{c1}{last}-{c2}{hdr + 1}:{c2}{last})/{c2}{hdr + 1}:{c2}{last})),"")')
            bd[f"G{4 + i}"].number_format = "0.0%"
            put(bd, f"F{4 + i}", bands[i].get("label"))
    ch = scatter("Band resistance vs time", "time (h)", "R (Ω)", w=22, h=11)
    colors = ["C0AF84", "8C6D1F", "7BAEAE", "0F6B6B", "E8626B", "9B7BC6"]
    for i, c1 in enumerate(bcols):
        add_series(ch, bd, 2, B.ci(c1), hdr + 1, last, bands[i].get("label"), marker=True,
                   line=False, color=colors[i % len(colors)])
    bd.add_chart(ch, "J3")
    bd.freeze_panes = f"C{hdr + 1}"
    bd.sheet_properties.tabColor = TAB_RES
    # viewer
    vw = wb.create_sheet("Viewer", 2)
    put(vw, "A1", "DRT viewer", font=F_T)
    put(vw, "A3", "Cycle (loop)", bold=True)
    put(vw, "B3", int(cyc["loop"].iloc[0]), font=F_IN, fill=FILL_IN)
    put(vw, "A4", "elapsed (h)")
    vw["B4"] = '=IFERROR(INDEX(C_h,MATCH($B$3,C_loop,0)),"not found")'
    vw["D3"] = "=IFERROR(INDEX(C_first,MATCH($B$3,C_loop,0)),0)"
    vw["D4"] = "=IFERROR(INDEX(C_last,MATCH($B$3,C_loop,0))-D3+1,0)"
    put(vw, "C3", "first", font=F_NOTE)
    put(vw, "C4", "points", font=F_NOTE)
    header_row(vw, [("A", "k", ""), ("B", "f", "Hz"), ("C", "γ", "Ω")], calc=True)
    maxp = int((cyc["last"] - cyc["first"] + 1).max())
    for k in range(1, maxp + 1):
        r = R0 + k - 1
        vw[f"A{r}"] = k
        vw[f"B{r}"] = f"=IF(AND($D$3>0,A{r}<=$D$4),INDEX(D_f,$D$3+A{r}-1),NA())"
        vw[f"C{r}"] = f"=IF(AND($D$3>0,A{r}<=$D$4),INDEX(D_g,$D$3+A{r}-1),NA())"
    ch = scatter("γ vs frequency", "f (Hz)", "γ (Ω)", w=18, h=11)
    ch.x_axis.scaling.logBase = 10
    add_series(ch, vw, 2, 3, R0, R0 + maxp - 1, "selected cycle", marker=False, line=True, color="0F6B6B")
    vw.add_chart(ch, "E3")
    vw.sheet_properties.tabColor = TAB_RES
    # python tables
    for nm, fname, note in [("Summary", "701_oscillation_bands.csv", "Per cycle, from the oscillation analysis."),
                            ("Peaks", "702_DRT_peak_tracks.csv", "Tracked DRT peaks.")]:
        df = _read_csv(os.path.join(figdir, fname))
        if df is None or df.empty:
            continue
        w = wb.create_sheet(nm)
        tab_title(w, f"{nm} (values)", f"{note} From {fname}.")
        dc = list(df.columns)
        header_row(w, [(get_column_letter(i + 1), c, "") for i, c in enumerate(dc)], calc=True)
        write_frame(w, df, dc)
        w.sheet_properties.tabColor = TAB_DATA
    prov = wb.create_sheet("Provenance")
    put(prov, "A1", "How the DRT was computed", font=F_T)
    r = 3
    for k in sorted(vars(S)):
        if k.startswith(("EIS_DRT", "OSC_")) and not k.startswith("OSC_ANIM"):
            put(prov, f"A{r}", k, font=F_NOTE)
            put(prov, f"B{r}", str(getattr(S, k)))
            r += 1
    widths(prov, {"A": 34, "B": 80})
    wb.calculation.fullCalcOnLoad = True
    wb.save(out_path)
    log_fn(f"   [xlsx] {os.path.basename(out_path)}: {len(cyc)} cycles, {n} DRT points, "
           f"{len(bands)} live bands")
    return out_path


# ═════════════════════════════════════════════════════════════════
#  4.  START AND END  (bookend characterisation)
# ═════════════════════════════════════════════════════════════════
def build_start_end(mpt_files, figdir, out_path, log_fn=print):
    import edra_analysis as ca
    wb = Workbook()
    readme_sheet(wb, "FULL CELL — BOOKEND CHARACTERISATION", [
        ("WHAT THIS WORKBOOK HOLDS", "h"),
        ("The measurements before and after the electrolysis: cyclic voltammetry (double-layer "
         "capacitance), open-circuit voltage and potentiostatic EIS, as raw data, with the "
         "Python DLC results. One tab per EC-Lab file.", "p"),
    ])
    made = 0
    for p in sorted(mpt_files):
        tech, step = ca.classify_mpt_role(p)
        if tech not in ("CVA", "OCV", "PEIS"):
            continue
        try:
            df = ca.mpt_load(p, ca.mpt_start_time(p))
        except Exception as _e:
            diagnostics.note("Excel start/end workbook", "an EC-Lab file could not be read; its "
                             "tab is missing", f"{os.path.basename(p)}: {_e}")
            continue
        want = {"CVA": ["time/s", "Ewe/V", "<I>/mA", "cycle number"],
                "OCV": ["time/s", "Ewe/V"],
                "PEIS": ["time/s", "freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "<Ewe>/V", "<I>/mA",
                         "cycle number"]}[tech]
        cols = [c for c in want if c in df.columns]
        if not cols:
            continue
        nm = f"{tech}_{step:02d}" if step >= 0 else f"{tech}_{made + 1}"
        ws = wb.create_sheet(nm[:31])
        tab_title(ws, f"{tech}: {os.path.basename(p)}", "Raw EC-Lab data (time from the file's "
                                                        "acquisition start).")
        header_row(ws, [(get_column_letter(i + 1), c, "") for i, c in enumerate(cols)])
        write_frame(ws, df, cols)
        n = len(df)
        if tech == "CVA" and "Ewe/V" in cols and "<I>/mA" in cols:
            ch = scatter("Cyclic voltammetry", "Ewe (V)", "I (mA)", w=16, h=10)
            add_series(ch, ws, cols.index("Ewe/V") + 1, cols.index("<I>/mA") + 1, R0, R0 + n - 1,
                       "all cycles", color="E69F00")
            ws.add_chart(ch, "J3")
        elif tech == "OCV":
            ch = scatter("Open-circuit voltage", "time (s)", "Ewe (V)", w=16, h=10)
            add_series(ch, ws, 1, 2, R0, R0 + n - 1, "OCV", color="8338EC")
            ws.add_chart(ch, "E3")
        elif tech == "PEIS" and "Re(Z)/Ohm" in cols:
            ch = scatter("Nyquist", "Re Z (Ω)", "−Im Z (Ω)", w=16, h=10)
            add_series(ch, ws, cols.index("Re(Z)/Ohm") + 1, cols.index("-Im(Z)/Ohm") + 1, R0,
                       R0 + n - 1, "PEIS", marker=True, line=False, color="0072B2")
            ws.add_chart(ch, "J3")
        ws.sheet_properties.tabColor = TAB_DATA
        made += 1
    txt = os.path.join(figdir, "802_CVA_DLC_bookends.txt")
    if os.path.isfile(txt):
        ws = wb.create_sheet("DLC", 1)
        put(ws, "A1", "Double-layer capacitance (Python values)", font=F_T)
        header_row(ws, [("A", "CVA", ""), ("B", "DLC", "mF cm⁻²"), ("C", "read at", "V"),
                        ("D", "window", "mV")], calc=True)
        rows = re.findall(r"(\w+):\s*DLC\s*=\s*([-\d.eE+]+)\s*mF/cm\^2\s*at\s*E\s*=\s*([-\d.]+)\s*V"
                          r"(?:\s*\(window\s*([\d.]+)\s*mV\))?", open(txt, encoding="utf-8").read())
        for i, (lab, v, e, w) in enumerate(rows):
            r = R0 + i
            ws[f"A{r}"], ws[f"B{r}"], ws[f"C{r}"] = lab, float(v), float(e)
            ws[f"D{r}"] = float(w) if w else None
        r = R0 + len(rows) + 1
        put(ws, f"A{r}", "Full text of 802_CVA_DLC_bookends.txt:", bold=True)
        for i, line in enumerate(open(txt, encoding="utf-8").read().splitlines()):
            put_text(ws, f"A{r + 1 + i}", line, font=F_NOTE)
        ws.sheet_properties.tabColor = TAB_RES
    if made == 0:
        log_fn("   [xlsx] start/end workbook skipped: no CVA/OCV/PEIS files")
        return None
    wb.save(out_path)
    log_fn(f"   [xlsx] {os.path.basename(out_path)}: {made} bookend file(s)")
    return out_path


# ═════════════════════════════════════════════════════════════════
#  0.  INDEX
# ═════════════════════════════════════════════════════════════════
WORKBOOKS = [
    ("1_FE_and_gas", "Faradaic efficiency per GC injection, per current step and per time "
     "window; outlet flow; CO₂ balance. LIVE formulas, Python FE alongside.",
     "101–103, 151, 152, 201, 251–254"),
    ("2_EIS_and_ECM", "All impedance points, per-cycle HFR/Randles, multi-arc ECM fits "
     "(values), Nyquist viewer.", "501–506, 551–554, 601, 604, 651, 652"),
    ("3_DRT", "DRT spectra of every hold cycle (values); band resistances LIVE from editable "
     "band edges; peaks; per-cycle summary.", "602, 603, 605, 701–703, 751, 752, 901–907"),
    ("4_Start_and_end", "Bookend CVA, OCV, PEIS raw data; double-layer capacitance.",
     "801–803"),
]


def build_index(S, inputs, made, out_path, log_fn=print):
    wb = Workbook()
    ws = wb.active
    ws.title = "Index"
    put(ws, "A1", "FULL-CELL RUN — WORKBOOK INDEX", font=F_T)
    info = [("Experiment folder", getattr(S, "EXPERIMENT_FOLDER", "")),
            ("Written", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Settings file", os.environ.get("EDRA_CONFIG") or "config/default.yaml"),
            ("Electrode area (cm²)", getattr(S, "ELECTRODE_AREA_CM2", None)),
            ("Catalyst", getattr(S, "CATALYST", None))]
    try:
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=5,
                                cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        if commit:
            info.append(("Code version (git)", commit))
    except Exception:
        pass
    r = 3
    for k, v in info:
        put(ws, f"A{r}", k, bold=True)
        put(ws, f"B{r}", _py(v) if not isinstance(v, str) else v)
        r += 1
    r += 1
    put(ws, f"A{r}", "WORKBOOKS (click to open; keep them in the same folder)", bold=True, fill=FILL_RES)
    r += 1
    for c, h in zip("ABC", ["workbook", "contents", "figures it corresponds to"]):
        put(ws, f"{c}{r}", h, bold=True, fill=FILL_HDR_CALC)
    r += 1
    for key, desc, figs in WORKBOOKS:
        path = made.get(key)
        if path:
            fn = os.path.basename(path)
            ws[f"A{r}"] = f'=HYPERLINK("{fn}","{fn}")'
            ws[f"A{r}"].font = F_B
        else:
            put(ws, f"A{r}", f"{key} (not written: data not available in this run)", font=F_NOTE)
        put(ws, f"B{r}", desc, align=Alignment(wrap_text=True, vertical="top"))
        put(ws, f"C{r}", figs, font=F_NOTE)
        ws.row_dimensions[r].height = 30
        r += 1
    r += 1
    put(ws, f"A{r}", "INPUT FILES", bold=True, fill=FILL_RES)
    r += 1
    for c, h in zip("ABC", ["file", "size (bytes)", "SHA-256"]):
        put(ws, f"{c}{r}", h, bold=True, fill=FILL_HDR_CALC)
    r += 1
    for p in inputs:
        if p and os.path.isfile(p):
            put(ws, f"A{r}", p)
            put(ws, f"B{r}", os.path.getsize(p))
            put(ws, f"C{r}", _sha256(p), font=F_NOTE)
            r += 1
    widths(ws, {"A": 60, "B": 90, "C": 70})
    st = wb.create_sheet("Settings_used")
    put(st, "A1", "Every analysis setting of this run", font=F_T)
    rr = 3
    for k in sorted(v for v in vars(S) if v.isupper()):
        put(st, f"A{rr}", k, font=F_NOTE)
        put(st, f"B{rr}", str(getattr(S, k)))
        rr += 1
    widths(st, {"A": 36, "B": 100})
    wb.save(out_path)
    log_fn(f"   [xlsx] {os.path.basename(out_path)}")
    return out_path


# ═════════════════════════════════════════════════════════════════
#  entry point (called by engine/run.py)
# ═════════════════════════════════════════════════════════════════
def make_workbooks(R, S, acfg, figdir, mpt_files, log_fn=print) -> list:
    out_dir = os.path.join(figdir, "workbooks")
    os.makedirs(out_dir, exist_ok=True)
    try:
        from run import experiment_name
        exp = experiment_name()
    except Exception:
        exp = re.sub(r"[^\w.-]+", "_", os.path.basename(os.path.normpath(
            str(getattr(S, "EXPERIMENT_FOLDER", "") or "run")))).strip("_") or "run"
    path = lambda key: os.path.join(out_dir, f"{exp}_{key}.xlsx")
    log_fn("Writing the Excel workbooks ...")
    made = {}
    import analysis_parts as parts
    for key, part, fn in [("1_FE_and_gas", "fe", lambda p: build_fe(R, S, acfg, p, log_fn)),
                          ("2_EIS_and_ECM", "impedance", lambda p: build_eis(figdir, p, log_fn)),
                          ("3_DRT", "drt", lambda p: build_drt(figdir, S, p, log_fn)),
                          ("4_Start_and_end", None, lambda p: build_start_end(mpt_files, figdir, p, log_fn))]:
        if part and not parts.on(part):
            log_fn(f"   [xlsx] {key} workbook not made: {parts.SHORT[part]} is left out of this run")
            continue
        try:
            out = fn(path(key))
            if out:
                made[key] = out
        except Exception as e:
            log_fn(f"   [warn] {key} workbook not written: {e}")
    inputs = list(mpt_files) + [getattr(acfg, k, None) for k in
                                ("gc_path", "adm_path", "mfc_path", "ph_path", "cond_path")]
    try:
        made["0_Index"] = build_index(S, inputs, made, path("0_Index"), log_fn)
    except Exception as e:
        log_fn(f"   [warn] index workbook not written: {e}")
    return list(made.values())
