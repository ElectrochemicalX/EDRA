"""
Build the half-cell GDE processing workbook (the half-cell analysis as spreadsheet formulas).

    python build_halfcell_xlsx.py template  out.xlsx
    python build_halfcell_xlsx.py example   out.xlsx  <synthetic_dir>

Every result in the workbook is a live formula; this script only lays out the
sheets, the formulas, the charts and (for the example) the pasted raw data.
"""
import sys
import os
from datetime import datetime

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula
from openpyxl.chart import ScatterChart, Reference, Series
from openpyxl.chart.trendline import Trendline
from openpyxl.comments import Comment
from openpyxl.utils import get_column_letter

R0 = 7                       # first data row on every data tab
CAP = dict(PEIS=20000, CA=30000, LSV=15000, CVA=8000, OCV=5000,
           ADM=30000, MFC=30000, PH=10000, COND=10000, GC=500)
NSPEC = 40                   # PEIS segments tracked
NCA = 40                     # CA segments tracked
NSR = 10                     # CVA scan-rate rows
NQ = 150                     # points per Nyquist block

FONT = "Arial"
F_N = Font(name=FONT, size=10)
F_B = Font(name=FONT, size=10, bold=True)
F_T = Font(name=FONT, size=14, bold=True)
F_IN = Font(name=FONT, size=10, color="0000FF")
F_NOTE = Font(name=FONT, size=9, italic=True, color="555555")
F_WARN = Font(name=FONT, size=10, bold=True, color="C00000")
FILL_IN = PatternFill("solid", fgColor="FFF2A8")
FILL_HDR_IN = PatternFill("solid", fgColor="FFE066")
FILL_HDR_CALC = PatternFill("solid", fgColor="D9D9D9")
FILL_FEED = PatternFill("solid", fgColor="EDEDED")
FILL_RES = PatternFill("solid", fgColor="E2F0D9")
THIN = Side(style="thin", color="999999")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def last(cap):
    return R0 + cap - 1


def col(sheet, c, cap):
    return f"{sheet}!${c}${R0}:${c}${last(cap)}"


# ════════════════════════════════════════════════════════════════════
#  generic helpers
# ════════════════════════════════════════════════════════════════════
def put(ws, ref, value, font=F_N, fill=None, fmt=None, bold=False, align=None):
    c = ws[ref]
    c.value = value
    c.font = F_B if bold else font
    if fill:
        c.fill = fill
    if fmt:
        c.number_format = fmt
    if align:
        c.alignment = align
    return c


def header(ws, c, text, unit, is_input):
    put(ws, f"{c}6", text, bold=True,
        fill=FILL_HDR_IN if is_input else FILL_HDR_CALC,
        align=Alignment(wrap_text=True, vertical="center"))
    if unit:
        put(ws, f"{c}5", unit, font=F_NOTE)


def fill_column(ws, c, cap, f_first, f_rest=None, fmt=None, fill=None):
    """Write formula f(row) down a capacity column. f_first for row R0."""
    f_rest = f_rest or f_first
    for r in range(R0, last(cap) + 1):
        cell = ws[f"{c}{r}"]
        cell.value = (f_first if r == R0 else f_rest)(r)
        if fmt:
            cell.number_format = fmt
        if fill:
            cell.fill = fill


def carry(ws, c, cap, src_x, src_y, which):
    """Chart-feed column: copies the value from this row when BOTH x and y are
    numbers, otherwise repeats the previous feed value. Seeded with the first
    valid pair. Avoids blank-text cells, which Excel plots as zero."""
    xs, ys = src_x, src_y
    src = xs if which == "x" else ys
    rng_x = f"${xs}${R0}:${xs}${last(cap)}"
    rng_y = f"${ys}${R0}:${ys}${last(cap)}"
    rng_s = f"${src}${R0}:${src}${last(cap)}"
    seed = (f"IFERROR(INDEX({rng_s},MATCH(1,INDEX(ISNUMBER({rng_x})*ISNUMBER({rng_y}),0),0)),0)")

    def f0(r):
        return f"=IF(AND(ISNUMBER({xs}{r}),ISNUMBER({ys}{r})),{src}{r},{seed})"

    def fr(r):
        return f"=IF(AND(ISNUMBER({xs}{r}),ISNUMBER({ys}{r})),{src}{r},{c}{r-1})"
    fill_column(ws, c, cap, f0, fr, fill=FILL_FEED)


def tab_header(ws, title, note, own_clock=True, cap=None, first_col="A"):
    put(ws, "A1", title, font=F_T)
    put(ws, "A4", note, font=F_NOTE)
    if own_clock:
        put(ws, "A2", "Acquisition start of THESE data", bold=True)
        c = put(ws, "B2", "=s_AcqStart", font=F_IN, fill=FILL_IN, fmt="yyyy-mm-dd hh:mm:ss")
        c.comment = Comment("Defaults to Settings (s_AcqStart). Overwrite with this file's "
                            "'Acquisition started on' line ONLY if these data were "
                            "recorded in a different EC-Lab experiment (own clock).", "template")
        put(ws, "C2", "← from the .mpt header line 'Acquisition started on'", font=F_NOTE)
        put(ws, "A3", "Clock offset vs Settings (s)", bold=True)
        put(ws, "B3", "=(B2-s_AcqStart)*86400", fmt="0.0")
    if cap:
        put(ws, "D3", "rows pasted:", bold=True)
        put(ws, "E3", f"=COUNT({first_col}{R0}:{first_col}{last(cap)})", fmt="0")
        put(ws, "F3", f'=IF(COUNTA({first_col}{R0}:{first_col}{last(cap)})>E3,'
                      f'"WARNING: some cells in column {first_col} are text, not numbers/dates",'
                      f'IF(E3>={cap},"WARNING: capacity reached - data truncated",""))',
            font=F_WARN)
    ws.freeze_panes = f"A{R0}"


def widths(ws, d):
    for k, v in d.items():
        ws.column_dimensions[k].width = v


def scatter(title, xt, yt, w=17, h=9, xfmt=None, ymin=None):
    ch = ScatterChart()
    ch.title = title
    ch.style = 13
    ch.x_axis.title = xt
    ch.y_axis.title = yt
    ch.width, ch.height = w, h
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.legend.position = "b"
    ch.x_axis.crosses = "min"        # axes on the plot edges, not at zero
    ch.y_axis.crosses = "min"
    if xfmt:
        ch.x_axis.number_format = xfmt
    if ymin is not None:
        ch.y_axis.scaling.min = ymin
    return ch


def add_series(ch, ws, xc, yc, r1, r2, name, marker=False, line=True, color=None):
    x = Reference(ws, min_col=xc, min_row=r1, max_row=r2)
    y = Reference(ws, min_col=yc, min_row=r1, max_row=r2)
    s = Series(y, x, title=name)
    if marker:
        s.marker.symbol = "circle"
        s.marker.size = 6
        if color:
            s.marker.graphicalProperties.solidFill = color
            s.marker.graphicalProperties.line.solidFill = color
    else:
        s.marker.symbol = "none"
    if not line:
        s.graphicalProperties.line.noFill = True
    else:
        s.graphicalProperties.line.width = 15000
        if color:
            s.graphicalProperties.line.solidFill = color
    s.smooth = False
    ch.series.append(s)
    return s


def ci(letter):
    from openpyxl.utils import column_index_from_string
    return column_index_from_string(letter)


# ════════════════════════════════════════════════════════════════════
#  SETTINGS
# ════════════════════════════════════════════════════════════════════
REFS = [("Ag/AgCl (sat. KCl)", 0.197), ("Ag/AgCl (3.5 M KCl)", 0.205),
        ("Ag/AgCl (3 M KCl)", 0.210), ("Ag/AgCl (1 M KCl)", 0.235),
        ("SCE (sat.)", 0.241), ("Hg/HgO (1 M KOH)", 0.098),
        ("Hg/HgO (0.1 M KOH)", 0.165), ("Hg/Hg2SO4 (MSE, sat.)", 0.640),
        ("SHE", 0.000), ("RHE", None)]

# (name, label, default, unit, note, kind)  kind: in | calc | sec
SETTINGS = [
    ("", "CLOCK", None, "", "", "sec"),
    ("s_AcqStart", "EC-Lab 'Acquisition started on'", datetime(2026, 9, 25, 12, 45, 0),
     "date-time", "Common clock of the EC-Lab experiment. All EC-Lab time/s values count from here.", "in"),
    ("", "ELECTRODE AND POTENTIAL SCALE", None, "", "", "sec"),
    ("s_Area", "Geometric electrode area", 1.0, "cm²",
     "EC-Lab's header area is usually 0.000 - this cell is the only area used.", "in"),
    ("s_TempC", "Temperature", 23.0, "°C", "Sets the Nernst slope.", "in"),
    ("s_pH", "Catholyte bulk pH", 7.8, "-",
     "CO2-saturated 1 M KHCO3 ≈ 7.8; 0.5 M ≈ 7.2; 1 M KOH ≈ 14. Measure it if you can.", "in"),
    ("s_RefElec", "Reference electrode", "Ag/AgCl (3 M KCl)", "list",
     "Pick from the list (table in columns F:G).", "in"),
    ("s_ErefCustom", "Calibrated reference potential (optional)", None, "V vs SHE",
     "Leave blank to use the table. Your own calibration vs RHE/SHE is better.", "in"),
    ("s_Scale", "Report potentials on scale", "RHE", "list", "RHE, SHE or ref (as measured).", "in"),
    ("s_Nernst", "Nernst slope", "=0.05916*(s_TempC+273.15)/298.15", "V/pH", "", "calc"),
    ("s_ErefSHE", "Reference potential used", '=IF(ISNUMBER(s_ErefCustom),s_ErefCustom,'
     'IFERROR(VLOOKUP(s_RefElec,Settings!$F$6:$G$15,2,FALSE),0))', "V vs SHE", "", "calc"),
    ("s_Eoff", "Offset added to Ewe", '=IF(s_Scale="ref",0,IF(AND(s_RefElec="RHE",NOT(ISNUMBER(s_ErefCustom))),'
     'IF(s_Scale="SHE",-s_Nernst*s_pH,0),IF(s_Scale="SHE",s_ErefSHE,s_ErefSHE+s_Nernst*s_pH)))',
     "V", "E(scale) = Ewe + offset.  RHE: E_ref(SHE) + 0.0591·(T/298)·pH", "calc"),
    ("", "iR CORRECTION", None, "", "", "sec"),
    ("s_RuMode", "Ru source", "nearest", "list",
     "nearest = HFR of the PEIS closest in time; median = one value for the run; fixed = cell below.", "in"),
    ("s_RuFixed", "Fixed Ru (only if 'fixed')", None, "Ω", "", "in"),
    ("s_IRApplied", "Fraction compensated LIVE by EC-Lab (ZIR/MIR)", 0.0, "0-1",
     "If you used e.g. 85 % ZIR, enter 0.85: only the rest is removed here.", "in"),
    ("s_IRCorrect", "Fraction corrected here (of the remainder)", 1.0, "0-1",
     "1 = full correction, 0 = NO iR correction (all 'iR-free' values = measured).", "in"),
    ("s_IRFactor", "Net correction factor", "=(1-s_IRApplied)*s_IRCorrect", "-", "", "calc"),
    ("s_RuMedian", "Median HFR of all PEIS spectra",
     "=IFERROR(MEDIAN(PEIS_Spectra!$N$7:$N$46),\"\")", "Ω", "", "calc"),
    ("", "HOLDS AND SPECTRA", None, "", "", "sec"),
    ("s_HoldMin", "Minimum hold duration counted", 30.0, "s", "", "in"),
    ("s_Transient", "Initial transient excluded from hold averages", 30.0, "s",
     "Capped at half the hold duration.", "in"),
    ("s_OCVthr", "|j| below which a spectrum is 'OCV'", 0.05, "mA cm⁻²", "", "in"),
    ("s_PEISgap", "Time gap that starts a new PEIS segment", 600.0, "s",
     "Raise if a very-low-frequency sweep has > 600 s between points.", "in"),
    ("s_CAgap", "Time gap that starts a new CA hold", 60.0, "s", "", "in"),
    ("", "GC / FARADAIC EFFICIENCY", None, "", "", "sec"),
    ("s_Catalyst", "Catalyst", "Ag", "list", "Ag: CO + H2.  Cu: also CH4 and C2H4.", "in"),
    ("s_SlopeCO", "GC slope CO", 5398321.0, "area / unit", "", "in"),
    ("s_SlopeH2", "GC slope H2", 43596.0, "area / unit", "", "in"),
    ("s_SlopeCH4", "GC slope CH4", 6618516.0, "area / unit", "Cu only", "in"),
    ("s_SlopeC2H4", "GC slope C2H4", 10513343.0, "area / unit", "Cu only", "in"),
    ("s_SlopeCO2", "GC slope CO2", 5970240.0, "area / unit", "CO2 balance only", "in"),
    ("s_SlopePct", "Slopes give concentration in %", "TRUE", "TRUE/FALSE",
     "TRUE: area/slope = vol-%, divided by 100 to a mole fraction.", "in"),
    ("s_SlopeDiv", "Divisor", '=IF(s_SlopePct="TRUE",100,1)', "-", "", "calc"),
    ("s_IsCu", "Hydrocarbons counted?", '=IF(UPPER(s_Catalyst)="CU",1,0)', "1/0", "", "calc"),
    ("s_Vm", "Molar volume at the outlet flow meter", 24.2, "L mol⁻¹",
     "Litres at the meter per mol of dry gas; the app fills in MOLAR_VOLUME_L_MOL "
     "(24.2 = 22 °C, 24.30 = 23 °C, 24.47 = 25 °C at 1 atm).", "in"),
    ("s_F", "Faraday constant", 96485.33, "C mol⁻¹", "", "in"),
    ("s_ADMstart", "ADM window opens before GC injection", 7.0, "min", "", "in"),
    ("s_ADMend", "ADM window closes before GC injection", 4.0, "min", "", "in"),
    ("s_ADMmode", "ADM filter type", "fixed", "list",
     "median = keep readings within ± s_ADMhw of the window's own median (removes spikes; the "
     "app's default). fixed = keep readings between s_ADMlo and s_ADMhi.", "in"),
    ("s_ADMhw", "ADM filter half-width (median type)", 10.0, "sccm", "", "in"),
    ("s_ADMlo", "ADM filter (fixed type): ignore flow below", 1.0, "sccm",
     "Must be LOWER than the upper limit; if nothing passes, the unfiltered median is used and flagged.", "in"),
    ("s_ADMhi", "ADM filter (fixed type): ignore flow above", 100.0, "sccm", "", "in"),
    ("s_SettleIn", "GC points count for a hold only after (blank = ADM window)", None, "min",
     "Never shorter than the ADM window: earlier points sample the previous potential.", "in"),
    ("s_Settle", "Settle time used", "=IF(ISNUMBER(s_SettleIn),MAX(s_SettleIn,s_ADMstart),s_ADMstart)",
     "min", "", "calc"),
    ("s_Grace", "GC points still count this long after a hold ends", 1.0, "min",
     "Cut at the start of the next hold.", "in"),
    ("s_IwinS", "Current averaged ± this around each GC injection", 30.0, "s",
     "Hold rows only (CA + PEIS pre-sweep holds).", "in"),
    ("s_Imin", "Minimum |I| for an FE value", 0.1, "mA", "", "in"),
    ("", "CVA / DLC", None, "", "", "sec"),
    ("s_DLCEeval", "DLC evaluation potential (blank = auto)", None, "V vs ref",
     "Auto = Emin + 25 % of the window: away from every vertex of an Eoc→E1→E2→Eoc programme.", "in"),
    ("s_DLChw", "Averaging half-width around it", 10.0, "mV", "", "in"),
    ("", "LSV", None, "", "", "sec"),
    ("s_LSVrate", "LSV scan rate", 5.0, "mV s⁻¹", "From the LSV header dE/dt.", "in"),
    ("s_Onset1", "Potential read at |j| =", 1.0, "mA cm⁻²", "", "in"),
    ("s_Onset2", "Potential read at |j| =", 10.0, "mA cm⁻²", "", "in"),
    ("s_SubCdl", "Subtract charging current Cdl·ν before Tafel", "TRUE", "TRUE/FALSE",
     "Uses the DLC from EC_CVA_1 (or _2 if _1 has none).", "in"),
    ("s_TafJlo", "Tafel window: |j| from", 5.0, "mA cm⁻²",
     "SET BY LOOKING AT THE TAFEL PLOT. Only the post-onset CO2RR region is meaningful.", "in"),
    ("s_TafJhi", "Tafel window: |j| to", 50.0, "mA cm⁻²", "", "in"),
    ("s_TafEmax", "Tafel window: E_iR-free not above", -0.3, "V (scale)",
     "Excludes anything positive of the CO2RR onset (ORR, charging). Blank = no limit.", "in"),
    ("s_TafEmin", "Tafel window: E_iR-free not below", None, "V (scale)", "Blank = no limit.", "in"),
]


def build_settings(wb):
    ws = wb.create_sheet("Settings")
    put(ws, "A1", "SETTINGS — edit only the yellow cells", font=F_T)
    put(ws, "A2", "Blue text on yellow = input.  Black = calculated.  Every name in column A "
                  "(s_...) can be used in formulas elsewhere.", font=F_NOTE)
    for c, t in zip("ABCDE", ["name", "setting", "value", "unit", "note"]):
        put(ws, f"{c}4", t, bold=True, fill=FILL_HDR_CALC)
    r = 5
    for name, label, default, unit, note, kind in SETTINGS:
        if kind == "sec":
            put(ws, f"B{r}", label, bold=True)
            ws[f"B{r}"].fill = FILL_RES
            r += 1
            continue
        put(ws, f"A{r}", name, font=F_NOTE)
        put(ws, f"B{r}", label)
        c = ws[f"C{r}"]
        c.value = default
        if kind == "in":
            c.font, c.fill = F_IN, FILL_IN
        else:
            c.font = F_N
        c.border = BOX
        if isinstance(default, datetime):
            c.number_format = "yyyy-mm-dd hh:mm:ss"
        elif kind == "calc":
            c.number_format = "0.0000"
        put(ws, f"D{r}", unit, font=F_NOTE)
        put(ws, f"E{r}", note, font=F_NOTE)
        wb.defined_names[name] = DefinedName(name, attr_text=f"Settings!$C${r}")
        r += 1
    # reference table
    put(ws, "F4", "Reference electrode", bold=True, fill=FILL_HDR_CALC)
    put(ws, "G4", "E vs SHE (V, 25 °C)", bold=True, fill=FILL_HDR_CALC)
    put(ws, "F5", "Tabulated values; override with your calibration (s_ErefCustom).", font=F_NOTE)
    for i, (n, v) in enumerate(REFS):
        put(ws, f"F{6+i}", n)
        put(ws, f"G{6+i}", v if v is not None else "n/a", fmt="0.000")
    put(ws, "F17", "Electrons per product", bold=True, fill=FILL_HDR_CALC)
    for i, (p, n) in enumerate([("CO", 2), ("H2", 2), ("CH4", 8), ("C2H4", 12)]):
        put(ws, f"F{18+i}", p)
        put(ws, f"G{18+i}", n)
    # validations
    def dv_list(name, items):
        ref = ws[wb.defined_names[name].attr_text.split("!")[1].replace("$", "")]
        dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(ref.coordinate)
    dv = DataValidation(type="list", formula1="=$F$6:$F$15", allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(wb.defined_names["s_RefElec"].attr_text.split("!")[1].replace("$", ""))
    dv_list("s_Scale", ["RHE", "SHE", "ref"])
    dv_list("s_RuMode", ["nearest", "median", "fixed"])
    dv_list("s_Catalyst", ["Ag", "Cu"])
    dv_list("s_ADMmode", ["median", "fixed"])
    dv_list("s_SlopePct", ["TRUE", "FALSE"])
    dv_list("s_SubCdl", ["TRUE", "FALSE"])
    widths(ws, {"A": 13, "B": 52, "C": 22, "D": 13, "E": 90, "F": 24, "G": 18})
    ws.freeze_panes = "A5"
    return ws


# ════════════════════════════════════════════════════════════════════
#  SIMPLE TIME-SERIES TABS  (ADM, MFC, pH, Conductivity)
# ════════════════════════════════════════════════════════════════════
def build_timeseries(wb, name, cap, vname, vunit, title, note, chart_y):
    ws = wb.create_sheet(name)
    tab_header(ws, title, note, own_clock=False, cap=cap)
    header(ws, "A", "Date-time", "Excel date-time", True)
    header(ws, "B", vname, vunit, True)
    header(ws, "C", "elapsed (h)", "from Settings clock", False)
    fill_column(ws, "C", cap, lambda r: f'=IF(ISNUMBER(A{r}),(A{r}-s_AcqStart)*24,"")', fmt="0.000")
    for r in range(R0, last(cap) + 1):
        ws[f"A{r}"].number_format = "yyyy-mm-dd hh:mm:ss"
    ch = scatter(title, "date-time", chart_y, xfmt="hh:mm")
    add_series(ch, ws, 1, 2, R0, last(cap), vname)
    ch.legend = None
    ws.add_chart(ch, "E6")
    widths(ws, {"A": 20, "B": 14, "C": 11})
    return ws


# ════════════════════════════════════════════════════════════════════
#  EC_PEIS
# ════════════════════════════════════════════════════════════════════
def build_peis(wb):
    cap = CAP["PEIS"]
    ws = wb.create_sheet("EC_PEIS")
    tab_header(ws, "EC-Lab PEIS (all PEIS steps, pasted one below the other in time order)",
               "Paste A:G from every PEIS file: OCV bookends, the potential staircase (with its "
               "recorded holds, freq = 0 rows) and the final PEIS. Same column order every time.",
               cap=cap, first_col="D")
    for c, t, u in [("A", "freq/Hz", "Hz"), ("B", "Re(Z)/Ohm", "Ω"), ("C", "-Im(Z)/Ohm", "Ω"),
                    ("D", "time/s", "s"), ("E", "<Ewe>/V", "V vs ref"), ("F", "<I>/mA", "mA"),
                    ("G", "Ns", "sequence")]:
        header(ws, c, t, u, True)
    for c, t, u in [("H", "segment", "1 per spectrum"), ("I", "sweep row", "1 = EIS point"),
                    ("J", "HFR crossing Re", "Ω, -Im changes sign"),
                    ("K", "crossing key", "freq of upper point"),
                    ("L", "t in hold", "s"), ("M", "steady hold row", "1 = averaged")]:
        header(ws, c, t, u, False)
    S = "PEIS_Spectra"
    fill_column(ws, "H", cap, lambda r: f'=IF(D{r}="","",1)',
                lambda r: (f'=IF(D{r}="","",H{r-1}+IF(OR(G{r}<>G{r-1},AND(A{r-1}>0,A{r}=0),'
                           f'AND(A{r-1}>0,A{r}>1.5*A{r-1}),D{r}-D{r-1}>s_PEISgap),1,0))'))
    fill_column(ws, "I", cap, lambda r: f'=IF(D{r}="","",IF(A{r}>0,1,0))')
    fill_column(ws, "J", cap, lambda r: '=""',
                lambda r: (f'=IF(D{r}="","",IF(AND(I{r}=1,I{r-1}=1,H{r}=H{r-1},C{r-1}*C{r}<=0),'
                           f'B{r-1}+ABS(C{r-1})/(ABS(C{r-1})+ABS(C{r})+1E-20)*(B{r}-B{r-1}),""))'),
                fmt="0.0000")
    fill_column(ws, "K", cap, lambda r: '=""', lambda r: f'=IF(J{r}="","",A{r-1})')
    fill_column(ws, "L", cap,
                lambda r: (f'=IF(OR(D{r}="",I{r}<>0),"",IFERROR(D{r}+$B$3-INDEX({S}!$F$7:$F$46,H{r}),""))'),
                fmt="0.0")
    fill_column(ws, "M", cap,
                lambda r: (f'=IF(L{r}="","",IF(L{r}>=MIN(s_Transient,0.5*(INDEX({S}!$G$7:$G$46,H{r})'
                           f'-INDEX({S}!$F$7:$F$46,H{r}))),1,0))'))
    widths(ws, {c: 11 for c in "ABCDEFGHIJKLM"})
    return ws


def build_spectra(wb):
    ws = wb.create_sheet("PEIS_Spectra")
    put(ws, "A1", "PEIS spectra — one row per segment found in EC_PEIS (calculated, do not edit)", font=F_T)
    put(ws, "A2", "A segment = optional potentiostatic hold (freq = 0 rows) + one impedance sweep. "
                  "HFR = Re(Z) where -Im(Z) first changes sign, interpolated (same as the Python "
                  "hfr_from_eis); fallback = smallest Re(Z) of the sweep.", font=F_NOTE)
    put(ws, "A3", "R_pol ≈ Re(Z) at the lowest frequency − HFR is only an estimate; the DRT / "
                  "multi-arc ECM stay in the Python pipeline.", font=F_NOTE)
    P = "EC_PEIS"
    cap = CAP["PEIS"]
    rH, rI, rA, rB, rD, rE, rF, rJ, rK = (col(P, c, cap) for c in "HIABDEFJK")
    cols = [("A", "spectrum #", ""), ("B", "rows", ""), ("C", "hold rows", ""), ("D", "sweep points", ""),
            ("E", "first row", "index in EC_PEIS"), ("F", "hold start", "s"), ("G", "hold end", "s"),
            ("H", "sweep start", "s"), ("I", "sweep start", "h"), ("J", "E_dc", "V vs ref"),
            ("K", "I_dc", "mA"), ("L", "j", "mA cm⁻²"), ("M", "kind", ""), ("N", "HFR", "Ω"),
            ("O", "HFR", "Ω cm²"), ("P", "f min", "Hz"), ("Q", "Re(Z) at f min", "Ω"),
            ("R", "R_pol estimate", "Ω cm²"), ("S", "E", "V (scale)"), ("T", "Ru used", "Ω"),
            ("U", "E iR-free", "V (scale)"), ("V", "hold usable", "1/0"),
            ("X", "feed: t (h)", "chart"), ("Y", "feed: HFR (Ω cm²)", "chart")]
    for c, t, u in cols:
        header(ws, c, t, u, False)
    for i in range(NSPEC):
        r = 7 + i
        k = i + 1
        g = f'IF($D{r}=0,"",'
        ws[f"A{r}"] = k
        ws[f"B{r}"] = f"=COUNTIF({rH},A{r})"
        ws[f"C{r}"] = f"=COUNTIFS({rH},A{r},{rI},0)"
        ws[f"D{r}"] = f"=COUNTIFS({rH},A{r},{rI},1)"
        ws[f"E{r}"] = f'=IF(B{r}=0,"",MATCH(A{r},{rH},0))'
        ws[f"F{r}"] = f'=IF(C{r}=0,"",_xlfn.MINIFS({rD},{rH},A{r},{rI},0)+{P}!$B$3)'
        ws[f"G{r}"] = f'=IF(C{r}=0,"",_xlfn.MAXIFS({rD},{rH},A{r},{rI},0)+{P}!$B$3)'
        ws[f"H{r}"] = f'={g}_xlfn.MINIFS({rD},{rH},A{r},{rI},1)+{P}!$B$3)'
        ws[f"I{r}"] = f'={g}H{r}/3600)'
        ws[f"J{r}"] = f'={g}AVERAGEIFS({rE},{rH},A{r},{rI},1))'
        ws[f"K{r}"] = f'={g}AVERAGEIFS({rF},{rH},A{r},{rI},1))'
        ws[f"L{r}"] = f'={g}K{r}/s_Area)'
        ws[f"M{r}"] = f'={g}IF(ABS(L{r})<s_OCVthr,"OCV","operando"))'
        ws[f"N{r}"] = (f'={g}IF(COUNTIFS({rH},A{r},{rK},">0")>0,'
                       f'SUMIFS({rJ},{rH},A{r},{rK},_xlfn.MAXIFS({rK},{rH},A{r}))'
                       f'/COUNTIFS({rH},A{r},{rK},_xlfn.MAXIFS({rK},{rH},A{r})),'
                       f'_xlfn.MINIFS({rB},{rH},A{r},{rI},1)))')
        ws[f"O{r}"] = f'={g}N{r}*s_Area)'
        ws[f"P{r}"] = f'={g}_xlfn.MINIFS({rA},{rH},A{r},{rI},1))'
        ws[f"Q{r}"] = f'={g}SUMIFS({rB},{rH},A{r},{rA},P{r})/COUNTIFS({rH},A{r},{rA},P{r}))'
        ws[f"R{r}"] = f'={g}(Q{r}-N{r})*s_Area)'
        ws[f"S{r}"] = f'={g}J{r}+s_Eoff)'
        ws[f"T{r}"] = f'={g}IF(s_RuMode="fixed",s_RuFixed,IF(s_RuMode="median",s_RuMedian,N{r})))'
        ws[f"U{r}"] = f'={g}S{r}-K{r}/1000*T{r}*s_IRFactor)'
        ws[f"V{r}"] = f'=IF(C{r}=0,0,IF(G{r}-F{r}>=s_HoldMin,1,0))'
        for c, fm in zip("FGHIJKLNOPQRSTU",
                         ["0.0", "0.0", "0.0", "0.000", "0.0000", "0.000", "0.000", "0.0000",
                          "0.0000", "0.000", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000"]):
            ws[f"{c}{r}"].number_format = fm
    # chart feeds (40-row carry)
    for i in range(NSPEC):
        r = 7 + i
        seed_x = "IFERROR(INDEX($I$7:$I$46,MATCH(1,INDEX(ISNUMBER($I$7:$I$46)*ISNUMBER($O$7:$O$46),0),0)),0)"
        seed_y = "IFERROR(INDEX($O$7:$O$46,MATCH(1,INDEX(ISNUMBER($I$7:$I$46)*ISNUMBER($O$7:$O$46),0),0)),0)"
        ws[f"X{r}"] = f"=IF(AND(ISNUMBER(I{r}),ISNUMBER(O{r})),I{r},{seed_x if i == 0 else f'X{r-1}'})"
        ws[f"Y{r}"] = f"=IF(AND(ISNUMBER(I{r}),ISNUMBER(O{r})),O{r},{seed_y if i == 0 else f'Y{r-1}'})"
        ws[f"X{r}"].fill = ws[f"Y{r}"].fill = FILL_FEED
    for row in ws.iter_rows(min_row=7, max_row=46, max_col=25):
        for c in row:
            c.font = F_N
    ch = scatter("Uncompensated resistance (HFR) over the run", "time (h)", "HFR (Ω cm²)")
    add_series(ch, ws, ci("X"), ci("Y"), 7, 46, "HFR", marker=True, line=False, color="222222")
    ch.legend = None
    ws.add_chart(ch, "A49")
    widths(ws, {c: 11 for c in "ABCDEFGHIJKLMNOPQRSTUVWXY"})
    ws.freeze_panes = "B7"
    return ws


# ════════════════════════════════════════════════════════════════════
#  EC_CA + HOLDS
# ════════════════════════════════════════════════════════════════════
def build_ca(wb):
    cap = CAP["CA"]
    ws = wb.create_sheet("EC_CA")
    tab_header(ws, "EC-Lab chronoamperometry (CA) — potentiostatic holds",
               "Paste A:D from every CA file (one below the other). A new hold starts when Ns "
               "changes or the time jumps by more than s_CAgap.", cap=cap)
    for c, t, u in [("A", "time/s", "s"), ("B", "Ewe/V", "V vs ref"), ("C", "<I>/mA", "mA"),
                    ("D", "Ns", "sequence")]:
        header(ws, c, t, u, True)
    for c, t, u in [("E", "hold (CA #)", ""), ("F", "t in hold", "s"), ("G", "steady row", "1 = averaged")]:
        header(ws, c, t, u, False)
    fill_column(ws, "E", cap, lambda r: f'=IF(A{r}="","",1)',
                lambda r: f'=IF(A{r}="","",E{r-1}+IF(OR(D{r}<>D{r-1},A{r}-A{r-1}>s_CAgap),1,0))')
    fill_column(ws, "F", cap,
                lambda r: f'=IF(A{r}="","",IFERROR(A{r}+$B$3-INDEX(Holds!$D$47:$D$86,E{r}),""))',
                fmt="0.0")
    fill_column(ws, "G", cap,
                lambda r: (f'=IF(F{r}="","",IF(F{r}>=MIN(s_Transient,0.5*INDEX(Holds!$F$47:$F$86,E{r})),1,0))'))
    widths(ws, {c: 11 for c in "ABCDEFG"})
    return ws


def build_holds(wb):
    ws = wb.create_sheet("Holds")
    put(ws, "A1", "Potentiostatic holds — PEIS pre-sweep holds (rows 7-46) and CA holds (rows 47-86)",
        font=F_T)
    put(ws, "A2", "Averages exclude the initial transient. FE columns average every GC point whose "
                  "injection falls between (start + settle) and (end + grace, cut at the next hold).",
        font=F_NOTE)
    put(ws, "A3", "Ru: PEIS holds use the HFR of their own sweep; CA holds use the PEIS spectrum "
                  "nearest in time (or the median / fixed value, per Settings).", font=F_NOTE)
    cols = [("A", "hold #", ""), ("B", "source", ""), ("C", "segment", ""), ("D", "start", "s"),
            ("E", "end", "s"), ("F", "duration", "s"), ("G", "usable", "1/0"),
            ("H", "E (steady)", "V vs ref"), ("I", "I (steady)", "mA"), ("J", "sd(I)", "mA"),
            ("K", "j", "mA cm⁻²"), ("L", "kind", ""), ("M", "E", "V (scale)"), ("N", "Ru used", "Ω"),
            ("O", "E iR-free", "V (scale)"), ("P", "start", "h"),
            ("Q", "FE window from", "s"), ("R", "FE window to", "s"), ("S", "GC points", ""),
            ("T", "FE CO", "%"), ("U", "FE H2", "%"), ("V", "FE CH4", "%"), ("W", "FE C2H4", "%"),
            ("X", "FE total", "%"), ("Y", "sd FE CO", "%"), ("Z", "sd FE H2", "%"),
            ("AA", "j CO", "mA cm⁻²"), ("AB", "j H2", "mA cm⁻²"), ("AC", "j CH4", "mA cm⁻²"),
            ("AD", "j C2H4", "mA cm⁻²"),
            ("AF", "Ru nearest", "Ω (helper)"),
            ("AH", "feed E", "chart"), ("AI", "feed E iR", "chart"), ("AJ", "feed j", "chart"),
            ("AK", "feed E iR (FE)", "chart"), ("AL", "feed FE CO", "chart"), ("AM", "feed FE H2", "chart"),
            ("AN", "feed |j CO|", "chart"), ("AO", "feed |j H2|", "chart"),
            ("AP", "feed log jCO", "chart"), ("AQ", "feed log jH2", "chart"),
            ("AR", "feed FE total", "chart")]
    for c, t, u in cols:
        header(ws, c, t, u, False)
    S = "PEIS_Spectra"
    P, cP = "EC_PEIS", CAP["PEIS"]
    C_, cC = "EC_CA", CAP["CA"]
    G_, cG = "GC", CAP["GC"]
    pH_, pM, pE, pF = col(P, "H", cP), col(P, "M", cP), col(P, "E", cP), col(P, "F", cP)
    cE, cG_, cA, cB, cCc = col(C_, "E", cC), col(C_, "G", cC), col(C_, "A", cC), col(C_, "B", cC), col(C_, "C", cC)
    gX = col(G_, "X", cG)
    sH, sN = f"{S}!$H$7:$H$46", f"{S}!$N$7:$N$46"
    for i in range(NSPEC + NCA):
        r = 7 + i
        ws[f"A{r}"] = i + 1
        if i < NSPEC:
            k = i + 1
            s = 7 + i
            ws[f"B{r}"] = f'=IF({S}!V{s}=1,"PEIS hold","")'
            ws[f"C{r}"] = k
            ws[f"D{r}"] = f'=IF({S}!C{s}=0,"",{S}!F{s})'
            ws[f"E{r}"] = f'=IF({S}!C{s}=0,"",{S}!G{s})'
            ws[f"F{r}"] = f'=IF(D{r}="","",E{r}-D{r})'
            ws[f"G{r}"] = f'=IF(B{r}="",0,1)'
            ws[f"H{r}"] = f'=IF(G{r}=0,"",IFERROR(AVERAGEIFS({pE},{pH_},C{r},{pM},1),""))'
            ws[f"I{r}"] = f'=IF(G{r}=0,"",IFERROR(AVERAGEIFS({pF},{pH_},C{r},{pM},1),""))'
            ws[f"J{r}"] = ArrayFormula(f"J{r}", f'=IF(G{r}=0,"",IFERROR(STDEV(IF(({pH_}=C{r})*({pM}=1),{pF},"")),""))')
            ws[f"N{r}"] = (f'=IF(G{r}=0,"",IF(s_RuMode="fixed",s_RuFixed,IF(s_RuMode="median",s_RuMedian,'
                           f'{S}!N{s})))')
        else:
            k = i - NSPEC + 1
            ws[f"C{r}"] = k
            n = f"COUNTIF({cE},C{r})"
            ws[f"D{r}"] = f'=IF({n}=0,"",_xlfn.MINIFS({cA},{cE},C{r})+{C_}!$B$3)'
            ws[f"E{r}"] = f'=IF({n}=0,"",_xlfn.MAXIFS({cA},{cE},C{r})+{C_}!$B$3)'
            ws[f"F{r}"] = f'=IF(D{r}="","",E{r}-D{r})'
            ws[f"G{r}"] = f'=IF(D{r}="",0,IF(F{r}>=s_HoldMin,1,0))'
            ws[f"B{r}"] = f'=IF(D{r}="","",IF(G{r}=1,"CA","CA (too short)"))'
            ws[f"H{r}"] = f'=IF(G{r}=0,"",IFERROR(AVERAGEIFS({cB},{cE},C{r},{cG_},1),""))'
            ws[f"I{r}"] = f'=IF(G{r}=0,"",IFERROR(AVERAGEIFS({cCc},{cE},C{r},{cG_},1),""))'
            ws[f"J{r}"] = ArrayFormula(f"J{r}", f'=IF(G{r}=0,"",IFERROR(STDEV(IF(({cE}=C{r})*({cG_}=1),{cCc},"")),""))')
            ws[f"N{r}"] = (f'=IF(G{r}=0,"",IF(s_RuMode="fixed",s_RuFixed,IF(s_RuMode="median",s_RuMedian,AF{r})))')
        # Ru of the PEIS spectrum nearest in time (sweep start vs hold start)
        nb = f'COUNTIFS({sH},"<="&D{r},{sN},">0")'
        na = f'COUNTIFS({sH},">="&D{r},{sN},">0")'
        tb = f'IF({nb}>0,_xlfn.MAXIFS({sH},{sH},"<="&D{r},{sN},">0"),-1E+12)'
        ta = f'IF({na}>0,_xlfn.MINIFS({sH},{sH},">="&D{r},{sN},">0"),1E+12)'
        tsel = f'IF(D{r}-{tb}<={ta}-D{r},{tb},{ta})'
        ws[f"AF{r}"] = f'=IF(OR(D{r}="",{nb}+{na}=0),"",SUMIFS({sN},{sH},{tsel})/COUNTIFS({sH},{tsel}))'
        g = f'IF(G{r}=0,"",'
        ws[f"K{r}"] = f'={g}I{r}/s_Area)'
        ws[f"L{r}"] = f'={g}IF(ABS(K{r})<s_OCVthr,"OCV","operando"))'
        ws[f"M{r}"] = f'={g}H{r}+s_Eoff)'
        ws[f"O{r}"] = f'={g}M{r}-I{r}/1000*N{r}*s_IRFactor)'
        ws[f"P{r}"] = f'={g}D{r}/3600)'
        ws[f"Q{r}"] = f'=IF(G{r}=0,0,D{r}+s_Settle*60)'
        nxt = (f'IF(COUNTIFS($D$7:$D$86,">"&D{r},$G$7:$G$86,1)=0,1E+12,'
               f'_xlfn.MINIFS($D$7:$D$86,$D$7:$D$86,">"&D{r},$G$7:$G$86,1))')
        ws[f"R{r}"] = f'=IF(G{r}=0,0,MIN(E{r}+s_Grace*60,{nxt}))'
        ws[f"S{r}"] = f'=IF(G{r}=0,"",COUNTIF({gX},A{r}))'
        for c, gc in zip(["T", "U", "V", "W", "X"], ["R", "S", "T", "U", "V"]):
            ws[f"{c}{r}"] = f'=IF(G{r}=0,"",IFERROR(AVERAGEIFS({col(G_, gc, cG)},{gX},A{r}),""))'
        ws[f"Y{r}"] = ArrayFormula(f"Y{r}", f'=IF(G{r}=0,"",IFERROR(STDEV(IF({gX}=A{r},{col(G_, "R", cG)},"")),""))')
        ws[f"Z{r}"] = ArrayFormula(f"Z{r}", f'=IF(G{r}=0,"",IFERROR(STDEV(IF({gX}=A{r},{col(G_, "S", cG)},"")),""))')
        for c, fe in zip(["AA", "AB", "AC", "AD"], ["T", "U", "V", "W"]):
            ws[f"{c}{r}"] = f'=IF(ISNUMBER({fe}{r}),ABS(K{r})*{fe}{r}/100,"")'
        for c, fm in zip(["D", "E", "F", "H", "I", "J", "K", "M", "N", "O", "P", "Q", "R", "T", "U", "V",
                          "W", "X", "Y", "Z", "AA", "AB", "AC", "AD", "AF"],
                         ["0.0", "0.0", "0.0", "0.0000", "0.000", "0.000", "0.000", "0.0000", "0.0000",
                          "0.0000", "0.000", "0.0", "0.0", "0.00", "0.00", "0.00", "0.00", "0.00",
                          "0.00", "0.00", "0.000", "0.000", "0.000", "0.000", "0.0000"]):
            ws[f"{c}{r}"].number_format = fm
    # feeds (80 rows, carry)
    def feed(c, xs, ys, which, rows=(7, 86)):
        a, b = rows
        src = xs if which == "x" else ys
        seed = (f"IFERROR(INDEX(${src}${a}:${src}${b},MATCH(1,INDEX(ISNUMBER(${xs}${a}:${xs}${b})*"
                f"ISNUMBER(${ys}${a}:${ys}${b}),0),0)),0)")
        for r in range(a, b + 1):
            prev = seed if r == a else f"{c}{r-1}"
            ws[f"{c}{r}"] = f"=IF(AND(ISNUMBER({xs}{r}),ISNUMBER({ys}{r})),{src}{r},{prev})"
            ws[f"{c}{r}"].fill = FILL_FEED
    # helper log columns for the partial Tafel feed
    for r in range(7, 87):
        ws[f"AS{r}"] = f'=IF(AND(ISNUMBER(AA{r}),AA{r}>0),LOG10(AA{r}),"")'
        ws[f"AT{r}"] = f'=IF(AND(ISNUMBER(AB{r}),AB{r}>0),LOG10(AB{r}),"")'
    header(ws, "AS", "log10 j CO", "helper", False)
    header(ws, "AT", "log10 j H2", "helper", False)
    feed("AH", "M", "K", "x"); feed("AJ", "M", "K", "y")
    feed("AI", "O", "K", "x")
    feed("AK", "O", "T", "x"); feed("AL", "O", "T", "y"); feed("AM", "O", "U", "y")
    feed("AN", "O", "AA", "y"); feed("AO", "O", "AB", "y")
    feed("AP", "AS", "O", "x"); feed("AQ", "AT", "O", "x")
    feed("AR", "O", "X", "y")
    for row in ws.iter_rows(min_row=7, max_row=86, max_col=ci("AT")):
        for c in row:
            c.font = F_N
    widths(ws, {get_column_letter(i): 10.5 for i in range(1, ci("AT") + 1)})
    ws.column_dimensions["B"].width = 14
    ws.freeze_panes = "C7"
    return ws


# ════════════════════════════════════════════════════════════════════
#  GC
# ════════════════════════════════════════════════════════════════════
def build_gc(wb):
    cap = CAP["GC"]
    ws = wb.create_sheet("GC")
    tab_header(ws, "GC injections — peak areas vs time  →  Faradaic efficiency and CO₂ balance",
               "Paste A:F (one row per injection). Unused product columns can stay empty. "
               "FE = n·F·ṅ_total·y_i / |I| × 100, with ṅ_total from the ADM outlet flow.",
               own_clock=False, cap=cap)
    for c, t, u in [("A", "injection time", "Excel date-time"), ("B", "CO area", ""), ("C", "H2 area", ""),
                    ("D", "CH4 area", "Cu only"), ("E", "C2H4 area", "Cu only"), ("F", "CO2 area", "optional")]:
        header(ws, c, t, u, True)
    calc = [("G", "t", "s on EC clock"), ("H", "y CO", "mol/mol"), ("I", "y H2", ""), ("J", "y CH4", ""),
            ("K", "y C2H4", ""), ("L", "y CO2", ""), ("M", "ADM outlet flow", "sccm, median of window"),
            ("N", "ADM check", ""), ("O", "ṅ total", "mol s⁻¹"), ("P", "hold samples", "±s_IwinS"),
            ("Q", "|I|", "mA"), ("R", "FE CO", "%"), ("S", "FE H2", "%"), ("T", "FE CH4", "%"),
            ("U", "FE C2H4", "%"), ("V", "FE total", "%"), ("W", "FE unaccounted", "%"),
            ("X", "hold #", "0 = none"), ("Y", "E iR-free of hold", "V (scale)"), ("Z", "elapsed", "h"),
            ("AA", "MFC inlet", "sccm"), ("AB", "CO2 out", "sccm"), ("AC", "CO out", "sccm"),
            ("AD", "CO2 unaccounted", "in − CO2 out − CO out"), ("AE", "as charge", "mA cm⁻², 2 e⁻/CO3²⁻"),
            ("AF", "feed t (h)", "chart"), ("AG", "feed FE CO", "chart"), ("AH", "feed FE H2", "chart"),
            ("AI", "feed FE total", "chart")]
    for c, t, u in calc:
        header(ws, c, t, u, False)
    A_, M_ = "ADM", "MFC"
    aA, aB = col(A_, "A", CAP["ADM"]), col(A_, "B", CAP["ADM"])
    mA, mB = col(M_, "A", CAP["MFC"]), col(M_, "B", CAP["MFC"])
    cA, cC = col("EC_CA", "A", CAP["CA"]), col("EC_CA", "C", CAP["CA"])
    pD, pF, pA = (col("EC_PEIS", c, CAP["PEIS"]) for c in "DFA")
    for r in range(R0, last(cap) + 1):
        e = f'IF($A{r}="","",'
        ws[f"A{r}"].number_format = "yyyy-mm-dd hh:mm:ss"
        ws[f"G{r}"] = f'={e}(A{r}-s_AcqStart)*86400)'
        ws[f"H{r}"] = f'={e}MAX(0,B{r}/s_SlopeCO/s_SlopeDiv))'
        ws[f"I{r}"] = f'={e}MAX(0,C{r}/s_SlopeH2/s_SlopeDiv))'
        ws[f"J{r}"] = f'=IF(OR($A{r}="",s_IsCu=0,NOT(ISNUMBER(D{r}))),"",MAX(0,D{r}/s_SlopeCH4/s_SlopeDiv))'
        ws[f"K{r}"] = f'=IF(OR($A{r}="",s_IsCu=0,NOT(ISNUMBER(E{r}))),"",MAX(0,E{r}/s_SlopeC2H4/s_SlopeDiv))'
        ws[f"L{r}"] = f'=IF(OR($A{r}="",NOT(ISNUMBER(F{r}))),"",MAX(0,F{r}/s_SlopeCO2/s_SlopeDiv))'
        win = f"({aA}>=A{r}-s_ADMstart/1440)*({aA}<=A{r}-s_ADMend/1440)"
        med_all = f'MEDIAN(IF({win},{aB},""))'
        fixed_f = f'MEDIAN(IF({win}*({aB}>=s_ADMlo)*({aB}<=s_ADMhi),{aB},""))'
        median_f = f'MEDIAN(IF({win}*(ABS({aB}-{med_all})<=s_ADMhw),{aB},""))'
        ws[f"M{r}"] = ArrayFormula(
            f"M{r}", f'={e}IFERROR(IF(s_ADMmode="median",{median_f},{fixed_f}),'
                     f'IFERROR({med_all},"")))')
        ws[f"N{r}"] = (f'={e}IF(M{r}="","no ADM data in window",IF(s_ADMmode="median","ok",'
                       f'IF(COUNTIFS({aA},">="&(A{r}-s_ADMstart/1440),'
                       f'{aA},"<="&(A{r}-s_ADMend/1440),{aB},">="&s_ADMlo,{aB},"<="&s_ADMhi)>0,"ok",'
                       f'"UNFILTERED - check ADM limits"))))')
        ws[f"O{r}"] = f'=IF(M{r}="","",M{r}*0.001/60/s_Vm)'
        lo_c = f'G{r}-s_IwinS-EC_CA!$B$3'
        hi_c = f'G{r}+s_IwinS-EC_CA!$B$3'
        lo_p = f'G{r}-s_IwinS-EC_PEIS!$B$3'
        hi_p = f'G{r}+s_IwinS-EC_PEIS!$B$3'
        nC = f'COUNTIFS({cA},">="&({lo_c}),{cA},"<="&({hi_c}))'
        nP = f'COUNTIFS({pD},">="&({lo_p}),{pD},"<="&({hi_p}),{pA},0)'
        sC = f'SUMIFS({cC},{cA},">="&({lo_c}),{cA},"<="&({hi_c}))'
        sP = f'SUMIFS({pF},{pD},">="&({lo_p}),{pD},"<="&({hi_p}),{pA},0)'
        ws[f"P{r}"] = f'={e}{nC}+{nP})'
        ws[f"Q{r}"] = f'=IF(OR($A{r}="",P{r}=0),"",ABS(({sC}+{sP})/P{r}))'
        ok = f'IF(OR($A{r}="",M{r}="",Q{r}="",N(Q{r})<s_Imin),"",'
        ws[f"R{r}"] = f'={ok}2*s_F*O{r}*H{r}/(Q{r}/1000)*100)'
        ws[f"S{r}"] = f'={ok}2*s_F*O{r}*I{r}/(Q{r}/1000)*100)'
        ws[f"T{r}"] = f'=IF(OR(R{r}="",J{r}=""),"",8*s_F*O{r}*J{r}/(Q{r}/1000)*100)'
        ws[f"U{r}"] = f'=IF(OR(R{r}="",K{r}=""),"",12*s_F*O{r}*K{r}/(Q{r}/1000)*100)'
        ws[f"V{r}"] = f'=IF(R{r}="","",R{r}+S{r}+IF(s_IsCu=1,N(T{r})+N(U{r}),0))'
        ws[f"W{r}"] = f'=IF(V{r}="","",100-V{r})'
        ws[f"X{r}"] = (f'={e}SUMPRODUCT((Holds!$G$7:$G$86=1)*(Holds!$Q$7:$Q$86<=G{r})*'
                       f'(Holds!$R$7:$R$86>G{r})*Holds!$A$7:$A$86))')
        ws[f"Y{r}"] = f'=IF(OR($A{r}="",N(X{r})=0),"",INDEX(Holds!$O$7:$O$86,X{r}))'
        ws[f"Z{r}"] = f'={e}G{r}/3600)'
        ws[f"AA{r}"] = ArrayFormula(
            f"AA{r}", f'={e}IFERROR(MEDIAN(IF(({mA}>=A{r}-s_ADMstart/1440)*({mA}<=A{r}-s_ADMend/1440),{mB},"")),""))')
        ws[f"AB{r}"] = f'=IF(OR(M{r}="",L{r}=""),"",M{r}*L{r})'
        ws[f"AC{r}"] = f'=IF(M{r}="","",M{r}*H{r})'
        ws[f"AD{r}"] = f'=IF(OR(AA{r}="",AB{r}="",AC{r}=""),"",AA{r}-AB{r}-AC{r})'
        ws[f"AE{r}"] = f'=IF(AD{r}="","",2*s_F*(AD{r}*0.001/60/s_Vm)/s_Area*1000)'
        for c, fm in zip(["G", "H", "I", "J", "K", "L", "M", "O", "Q", "R", "S", "T", "U", "V", "W", "Y",
                          "Z", "AA", "AB", "AC", "AD", "AE"],
                         ["0.0", "0.000000", "0.000000", "0.000000", "0.000000", "0.0000", "0.000", "0.000E+00",
                          "0.000", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00", "0.0000", "0.000", "0.000",
                          "0.000", "0.000", "0.000", "0.00"]):
            ws[f"{c}{r}"].number_format = fm
    carry(ws, "AF", cap, "Z", "R", "x")
    carry(ws, "AG", cap, "Z", "R", "y")
    carry(ws, "AH", cap, "Z", "S", "y")
    carry(ws, "AI", cap, "Z", "V", "y")
    widths(ws, {get_column_letter(i): 11 for i in range(1, ci("AI") + 1)})
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["N"].width = 16
    return ws


# ════════════════════════════════════════════════════════════════════
#  EC_LSV
# ════════════════════════════════════════════════════════════════════
def build_lsv(wb):
    cap = CAP["LSV"]
    ws = wb.create_sheet("EC_LSV")
    tab_header(ws, "EC-Lab LSV — polarisation curve, onset potentials, Tafel slope",
               "Paste A:C from the LSV file. Results in columns T:V. The Tafel window is set in "
               "Settings (s_TafJlo/hi, s_TafEmax/min) — choose it from the Tafel chart.", cap=cap)
    for c, t, u in [("A", "time/s", "s"), ("B", "Ewe/V", "V vs ref"), ("C", "<I>/mA", "mA")]:
        header(ws, c, t, u, True)
    calc = [("D", "E", "V (scale)"), ("E", "j", "mA cm⁻²"), ("F", "E iR-free", "V (scale)"),
            ("G", "|j| forward", "mA cm⁻², − Cdl·ν if set"), ("H", "log10 |j|", ""),
            ("I", "in Tafel window", "1/0"), ("J", "x fit", "log|j|"), ("K", "y fit", "E iR-free"),
            ("L", "feed E", "chart"), ("M", "feed j", "chart"), ("N", "feed E iR", "chart"),
            ("O", "feed j", "chart"), ("P", "feed log|j|", "chart"), ("Q", "feed E iR", "chart")]
    for c, t, u in calc:
        header(ws, c, t, u, False)
    fill_column(ws, "D", cap, lambda r: f'=IF(A{r}="","",B{r}+s_Eoff)', fmt="0.0000")
    fill_column(ws, "E", cap, lambda r: f'=IF(A{r}="","",C{r}/s_Area)', fmt="0.0000")
    fill_column(ws, "F", cap, lambda r: f'=IF(OR(A{r}="",NOT(ISNUMBER($U$7))),"",D{r}-C{r}/1000*$U$7*s_IRFactor)',
                fmt="0.0000")
    fill_column(ws, "G", cap, lambda r: f'=IF(A{r}="","",$U$9*E{r}-IF(AND(s_SubCdl="TRUE",ISNUMBER($U$22)),$U$22,0))',
                fmt="0.0000")
    fill_column(ws, "H", cap, lambda r: f'=IF(AND(ISNUMBER(G{r}),N(G{r})>0),LOG10(G{r}),"")', fmt="0.0000")
    fill_column(ws, "I", cap,
                lambda r: (f'=IF(OR(H{r}="",NOT(ISNUMBER(F{r}))),0,IF(AND(G{r}>=s_TafJlo,G{r}<=s_TafJhi,'
                           f'OR(NOT(ISNUMBER(s_TafEmax)),F{r}<=s_TafEmax),'
                           f'OR(NOT(ISNUMBER(s_TafEmin)),F{r}>=s_TafEmin)),1,0))'))
    fill_column(ws, "J", cap, lambda r: f'=IF(I{r}=1,H{r},"")', fmt="0.0000")
    fill_column(ws, "K", cap, lambda r: f'=IF(I{r}=1,F{r},"")', fmt="0.0000")
    carry(ws, "L", cap, "D", "E", "x"); carry(ws, "M", cap, "D", "E", "y")
    carry(ws, "N", cap, "F", "E", "x"); carry(ws, "O", cap, "F", "E", "y")
    carry(ws, "P", cap, "H", "F", "x"); carry(ws, "Q", cap, "H", "F", "y")
    rA, rD, rE, rF, rG, rJ, rK = (f"${c}${R0}:${c}${last(cap)}" for c in "ADEFGJK")
    S = "PEIS_Spectra"
    sH, sN = f"{S}!$H$7:$H$46", f"{S}!$N$7:$N$46"
    put(ws, "T5", "LSV RESULTS", bold=True, fill=FILL_RES)
    res = [
        (6, "Start time (s, EC clock)", f'=IFERROR(MIN({rA})+$B$3,"")', "0.0"),
        (7, "Ru used (Ω)", None, "0.0000"),
        (8, "Ru source", '=IF(s_RuMode="nearest","PEIS nearest in time",s_RuMode)', None),
        (9, "Sweep direction (−1 cathodic)", f'=IF(COUNT({rE})=0,"",IF(ABS(MIN({rE}))>ABS(MAX({rE})),-1,1))', "0"),
        (10, "Scan rate (mV/s)", "=s_LSVrate", "0.0"),
        (11, "max |j| (mA cm⁻²)", f'=IFERROR(MAX(ABS(MIN({rE})),ABS(MAX({rE}))),"")', "0.00"),
        (12, "E at |j| = s_Onset1, raw (V)", None, "0.0000"),
        (13, "E at |j| = s_Onset1, iR-free (V)", None, "0.0000"),
        (14, "E at |j| = s_Onset2, raw (V)", None, "0.0000"),
        (15, "E at |j| = s_Onset2, iR-free (V)", None, "0.0000"),
        (16, "Tafel slope (mV dec⁻¹)", f'=IF(COUNT({rJ})<3,"too few points in window",ABS(SLOPE({rK},{rJ}))*1000)', "0.0"),
        (17, "Tafel R²", f'=IF(COUNT({rJ})<3,"",RSQ({rK},{rJ}))', "0.0000"),
        (18, "Points in window", f"=COUNT({rJ})", "0"),
        (19, "Decades spanned", f'=IF(COUNT({rJ})<2,"",MAX({rJ})-MIN({rJ}))', "0.00"),
        (20, "Intercept (V at 1 mA cm⁻²)", f'=IF(COUNT({rJ})<3,"",INTERCEPT({rK},{rJ}))', "0.0000"),
        (21, "DLC used for Cdl·ν (mF cm⁻²)", '=IF(ISNUMBER(EC_CVA_1!$T$7),EC_CVA_1!$T$7,IF(ISNUMBER(EC_CVA_2!$T$7),EC_CVA_2!$T$7,""))', "0.0000"),
        (22, "Charging current Cdl·ν (mA cm⁻²)", '=IF(ISNUMBER(U21),U21*s_LSVrate/1000,"")', "0.0000"),
    ]
    for r, lab, f, fm in res:
        put(ws, f"T{r}", lab)
        if f:
            put(ws, f"U{r}", f, fmt=fm)
        elif fm:
            ws[f"U{r}"].number_format = fm
    nb = f'COUNTIFS({sH},"<="&U6,{sN},">0")'
    na = f'COUNTIFS({sH},">="&U6,{sN},">0")'
    tb = f'IF({nb}>0,_xlfn.MAXIFS({sH},{sH},"<="&U6,{sN},">0"),-1E+12)'
    ta = f'IF({na}>0,_xlfn.MINIFS({sH},{sH},">="&U6,{sN},">0"),1E+12)'
    tsel = f'IF(U6-{tb}<={ta}-U6,{tb},{ta})'
    ws["U7"] = (f'=IF(s_RuMode="fixed",s_RuFixed,IF(s_RuMode="median",s_RuMedian,'
                f'IF(OR(U6="",{nb}+{na}=0),"",SUMIFS({sN},{sH},{tsel})/COUNTIFS({sH},{tsel}))))')
    # onset: first row where |j| (uncorrected, forward) >= threshold
    for (rr, thr, src) in [(12, "s_Onset1", rD), (13, "s_Onset1", rF), (14, "s_Onset2", rD), (15, "s_Onset2", rF)]:
        ws[f"U{rr}"] = ArrayFormula(
            f"U{rr}", f'=IFERROR(INDEX({src},MATCH(1,IF(ISNUMBER({rE}),IF($U$9*{rE}>={thr},1,0),0),0)),"")')
        ws[f"U{rr}"].number_format = "0.0000"
    put(ws, "T23", "Compare U22 with the potential-independent plateau before the CO2RR onset: "
                   "if similar, that plateau is double-layer charging; if much smaller, it is a "
                   "faradaic side reaction (usually O2 reduction).", font=F_NOTE)
    put(ws, "T24", "The Tafel slope is from the TOTAL current (CO2RR + HER). Use the Holds tab "
                   "(partial currents) for a product-resolved slope.", font=F_NOTE)
    # fit-line points
    put(ws, "T26", "fit line", bold=True)
    ws["T27"] = f'=IF(COUNT({rJ})<3,0,MIN({rJ}))'
    ws["T28"] = f'=IF(COUNT({rJ})<3,0,MAX({rJ}))'
    ws["U27"] = f'=IF(COUNT({rJ})<3,0,SLOPE({rK},{rJ})*T27+INTERCEPT({rK},{rJ}))'
    ws["U28"] = f'=IF(COUNT({rJ})<3,0,SLOPE({rK},{rJ})*T28+INTERCEPT({rK},{rJ}))'
    for r in range(5, 29):
        for c in "TU":
            if ws[f"{c}{r}"].value is not None and r > 5:
                ws[f"{c}{r}"].font = F_N
    widths(ws, {c: 11 for c in "ABCDEFGHIJKLMNOPQ"})
    ws.column_dimensions["T"].width = 34
    ws.column_dimensions["U"].width = 16
    ch = scatter("LSV", "E (V, scale)", "j (mA cm⁻²)")
    add_series(ch, ws, ci("L"), ci("M"), R0, last(cap), "as measured", color="222222")
    add_series(ch, ws, ci("N"), ci("O"), R0, last(cap), "iR-free", color="D55E00")
    ws.add_chart(ch, "W5")
    ch2 = scatter("Tafel plot (iR-free, total current)", "log10 |j| (mA cm⁻²)", "E iR-free (V, scale)")
    add_series(ch2, ws, ci("P"), ci("Q"), R0, last(cap), "LSV", color="4B3C9E")
    s = add_series(ch2, ws, ci("T"), ci("U"), 27, 28, "fit window", marker=True, color="D55E00")
    ws.add_chart(ch2, "W24")
    return ws


# ════════════════════════════════════════════════════════════════════
#  EC_CVA
# ════════════════════════════════════════════════════════════════════
def build_cva(wb, name, title):
    cap = CAP["CVA"]
    ws = wb.create_sheet(name)
    tab_header(ws, title,
               "Paste A:D from the CVA file. Enter the programmed scan rates (header row 'dE/dt') "
               "in R7:R16 in Ns order. DLC = slope of I_cap vs ν / area.", cap=cap)
    for c, t, u in [("A", "time/s", "s"), ("B", "Ewe/V", "V vs ref"), ("C", "<I>/mA", "mA"), ("D", "Ns", "sequence")]:
        header(ws, c, t, u, True)
    for c, t, u in [("E", "sweep direction", "+1 / −1"), ("F", "near E_eval", "1/0"),
                    ("G", "feed E", "chart"), ("H", "feed j", "chart"), ("I", "E (scale)", "")]:
        header(ws, c, t, u, False)
    fill_column(ws, "E", cap, lambda r: '=""',
                lambda r: (f'=IF(A{r}="","",IF(D{r}<>D{r-1},"",IF(B{r}>B{r-1},1,IF(B{r}<B{r-1},-1,E{r-1}))))'))
    fill_column(ws, "F", cap, lambda r: f'=IF(A{r}="","",IF(ABS(B{r}-$T$10)<=s_DLChw/1000,1,0))')
    fill_column(ws, "I", cap, lambda r: f'=IF(A{r}="","",B{r}+s_Eoff)', fmt="0.0000")
    fill_column(ws, "J", cap, lambda r: f'=IF(A{r}="","",C{r}/s_Area)', fmt="0.0000")
    header(ws, "J", "j", "mA cm⁻²", False)
    carry(ws, "G", cap, "I", "J", "x")
    carry(ws, "H", cap, "I", "J", "y")
    rA, rB, rC, rD, rE, rF = (f"${c}${R0}:${c}${last(cap)}" for c in "ABCDEF")
    put(ws, "L5", "SCAN-RATE TABLE", bold=True, fill=FILL_RES)
    for c, t in zip("LMNOPQ", ["Ns", "ν (mV/s)", "use (yes/no)", "points", "I anodic (mA)", "I cathodic (mA)"]):
        put(ws, f"{c}6", t, bold=True, fill=FILL_HDR_CALC)
    for c, t in zip("RSV", ["I_cap (mA)", "ν used (V/s)", "I_cap used (mA)"]):
        put(ws, f"{c}6", t, bold=True, fill=FILL_HDR_CALC)
    put(ws, "M6", "ν (mV/s)", bold=True, fill=FILL_HDR_IN)
    put(ws, "N6", "use", bold=True, fill=FILL_HDR_IN)
    rates = [10, 20, 50, 100, 300, 500, None, None, None, None]
    for i in range(NSR):
        r = 7 + i
        put(ws, f"L{r}", i)
        c = put(ws, f"M{r}", rates[i], font=F_IN, fill=FILL_IN)
        c = put(ws, f"N{r}", "yes" if rates[i] else None, font=F_IN, fill=FILL_IN)
        put(ws, f"O{r}", f"=COUNTIF({rD},L{r})")
        put(ws, f"P{r}", f'=IFERROR(AVERAGEIFS({rC},{rD},L{r},{rE},1,{rF},1),"")', fmt="0.00000")
        put(ws, f"Q{r}", f'=IFERROR(AVERAGEIFS({rC},{rD},L{r},{rE},-1,{rF},1),"")', fmt="0.00000")
        put(ws, f"R{r}", f'=IF(AND(ISNUMBER(P{r}),ISNUMBER(Q{r})),ABS(P{r}-Q{r})/2,"")', fmt="0.00000")
        put(ws, f"S{r}", f'=IF(AND(N{r}="yes",ISNUMBER(R{r}),ISNUMBER(M{r})),M{r}/1000,"")', fmt="0.000")
        put(ws, f"V{r}", f'=IF(S{r}="","",R{r})', fmt="0.00000")
    dvy = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dvy)
    dvy.add("N7:N16")
    put(ws, "T5", "DLC RESULT", bold=True, fill=FILL_RES)
    res = [(7, "DLC (mF cm⁻²)", '=IF(COUNT($S$7:$S$16)<2,"",SLOPE($V$7:$V$16,$S$7:$S$16)/s_Area)', "0.0000"),
           (8, "R² of I_cap vs ν", '=IF(COUNT($S$7:$S$16)<2,"",IF(COUNT($S$7:$S$16)=2,1,RSQ($V$7:$V$16,$S$7:$S$16)))', "0.0000"),
           (9, "Intercept (mA)", '=IF(COUNT($S$7:$S$16)<2,"",INTERCEPT($V$7:$V$16,$S$7:$S$16))', "0.00000"),
           (10, "E_eval (V vs ref)", f'=IF(ISNUMBER(s_DLCEeval),s_DLCEeval,IFERROR(MIN({rB})+0.25*(MAX({rB})-MIN({rB})),""))', "0.0000"),
           (11, "E_eval (V, scale)", '=IF(ISNUMBER(T10),T10+s_Eoff,"")', "0.0000"),
           (12, "Scan rates programmed", "=COUNT($M$7:$M$16)", "0"),
           (13, "Scan rates recorded", '=COUNTIFS($M$7:$M$16,">0",$O$7:$O$16,">0")', "0"),
           (14, "Rates used in the fit", "=COUNT($S$7:$S$16)", "0"),
           (15, "Status", '=IF(COUNT(' + rA + ')=0,"no data",IF(T13<T12,"TRUNCATED: only "&T13&" of "&T12&'
                          '" scan rates recorded",IF(T14<2,"fewer than 2 usable rates - widen s_DLChw or '
                          'check E_eval",IF(T14<T13,"ok - "&(T13-T14)&" recorded rate(s) had no points '
                          'within +/- s_DLChw of E_eval (fast scans are sparse); widen s_DLChw to include them","ok"))))', None)]
    for r, lab, f, fm in res:
        put(ws, f"U{r}", lab)
        put(ws, f"T{r}", f, fmt=fm, bold=(r == 7))
    ws["T15"].font = F_WARN
    # Icap feed (carry within the 10-row table)
    for i in range(NSR):
        r = 7 + i
        seed_x = "IFERROR(INDEX($S$7:$S$16,MATCH(1,INDEX(ISNUMBER($S$7:$S$16)*ISNUMBER($R$7:$R$16),0),0)),0)"
        seed_y = "IFERROR(INDEX($R$7:$R$16,MATCH(1,INDEX(ISNUMBER($S$7:$S$16)*ISNUMBER($R$7:$R$16),0),0)),0)"
        ws[f"W{r}"] = f"=IF(AND(ISNUMBER(S{r}),ISNUMBER(R{r})),S{r},{seed_x if i == 0 else f'W{r-1}'})"
        ws[f"X{r}"] = f"=IF(AND(ISNUMBER(S{r}),ISNUMBER(R{r})),R{r},{seed_y if i == 0 else f'X{r-1}'})"
        ws[f"W{r}"].fill = ws[f"X{r}"].fill = FILL_FEED
    put(ws, "W6", "feed ν", bold=True, fill=FILL_HDR_CALC)
    put(ws, "X6", "feed I_cap", bold=True, fill=FILL_HDR_CALC)
    widths(ws, {c: 11 for c in "ABCDEFGHIJLMNOPQRSWX"})
    ws.column_dimensions["T"].width = 16
    ws.column_dimensions["U"].width = 22
    ch = scatter("Cyclic voltammograms", "E (V, scale)", "j (mA cm⁻²)")
    add_series(ch, ws, ci("G"), ci("H"), R0, last(cap), "CVA", color="0072B2")
    ch.legend = None
    ws.add_chart(ch, "L19")
    ch2 = scatter("Capacitive current vs scan rate", "ν (V s⁻¹)", "I_cap (mA)")
    s = add_series(ch2, ws, ci("W"), ci("X"), 7, 16, "I_cap", marker=True, line=False, color="0072B2")
    s.trendline = Trendline(trendlineType="linear", dispRSqr=True, dispEq=True)
    ch2.legend = None
    ws.add_chart(ch2, "L38")
    return ws


# ════════════════════════════════════════════════════════════════════
#  EC_OCV
# ════════════════════════════════════════════════════════════════════
def build_ocv(wb):
    cap = CAP["OCV"]
    ws = wb.create_sheet("EC_OCV")
    tab_header(ws, "EC-Lab OCV", "Paste A:B from the OCV file.", cap=cap)
    header(ws, "A", "time/s", "s", True)
    header(ws, "B", "Ewe/V", "V vs ref", True)
    header(ws, "C", "t from start", "min", False)
    header(ws, "D", "E", "V (scale)", False)
    fill_column(ws, "C", cap, lambda r: f'=IF(A{r}="","",(A{r}-MIN($A${R0}:$A${last(cap)}))/60)', fmt="0.00")
    fill_column(ws, "D", cap, lambda r: f'=IF(A{r}="","",B{r}+s_Eoff)', fmt="0.0000")
    carry(ws, "E", cap, "C", "D", "x"); carry(ws, "F", cap, "C", "D", "y")
    header(ws, "E", "feed t", "chart", False)
    header(ws, "F", "feed E", "chart", False)
    put(ws, "H5", "OCV RESULT", bold=True, fill=FILL_RES)
    put(ws, "H6", "Final OCP (V, scale)")
    put(ws, "I6", f'=IF(E3=0,"",INDEX($D${R0}:$D${last(cap)},E3))', fmt="0.0000", bold=True)
    put(ws, "H7", "Duration (min)")
    put(ws, "I7", f'=IF(E3=0,"",MAX($C${R0}:$C${last(cap)}))', fmt="0.0")
    put(ws, "H8", "Drift over last 10 % (mV)")
    put(ws, "I8", f'=IF(E3<10,"",(INDEX($D${R0}:$D${last(cap)},E3)-INDEX($D${R0}:$D${last(cap)},ROUND(0.9*E3,0)))*1000)',
        fmt="0.0")
    widths(ws, {"A": 11, "B": 11, "C": 11, "D": 11, "E": 10, "F": 10, "H": 26, "I": 12})
    ch = scatter("Open-circuit potential", "time (min)", "E (V, scale)")
    add_series(ch, ws, ci("E"), ci("F"), R0, last(cap), "OCV")
    ch.legend = None
    ws.add_chart(ch, "H11")
    return ws


# ════════════════════════════════════════════════════════════════════
#  NYQUIST
# ════════════════════════════════════════════════════════════════════
def build_nyquist(wb):
    ws = wb.create_sheet("Nyquist")
    put(ws, "A1", "Nyquist viewer — type up to four spectrum numbers (PEIS_Spectra column A)", font=F_T)
    put(ws, "A2", "Impedance is area-normalised (Ω cm²). An unused or empty selection shows a single point at 0,0.",
        font=F_NOTE)
    P = "EC_PEIS"
    cap = CAP["PEIS"]
    rB, rC = col(P, "B", cap), col(P, "C", cap)
    defaults = [2, 3, 4, 5]
    colors = ["0072B2", "009E73", "E69F00", "D55E00"]
    ch = scatter("Nyquist", "Re(Z) (Ω cm²)", "−Im(Z) (Ω cm²)", w=20, h=12)
    for b in range(4):
        cx = 2 + 3 * b             # B, E, H, K
        X = get_column_letter(cx)
        Y = get_column_letter(cx + 1)
        put(ws, f"{X}3", f"spectrum {b + 1}", bold=True)
        put(ws, f"{X}4", defaults[b], font=F_IN, fill=FILL_IN)
        put(ws, f"{Y}4", "← type #", font=F_NOTE)
        put(ws, f"{X}5", f'=IFERROR("E = "&TEXT(INDEX(PEIS_Spectra!$U$7:$U$46,{X}4),"0.000")&" V, j = "&'
                         f'TEXT(INDEX(PEIS_Spectra!$L$7:$L$46,{X}4),"0.00"),"")', font=F_NOTE)
        put(ws, f"{X}6", "Re (Ω cm²)", bold=True, fill=FILL_HDR_CALC)
        put(ws, f"{Y}6", "−Im (Ω cm²)", bold=True, fill=FILL_HDR_CALC)
        first = f"INDEX(PEIS_Spectra!$E$7:$E$46,{X}$4)"
        nh = f"INDEX(PEIS_Spectra!$C$7:$C$46,{X}$4)"
        ns = f"INDEX(PEIS_Spectra!$D$7:$D$46,{X}$4)"
        for i in range(NQ):
            r = 7 + i
            idx = f"{first}+{nh}+MIN($A{r},{ns})-1"
            ws[f"{X}{r}"] = f"=IFERROR(IF({ns}=0,0,INDEX({rB},{idx})*s_Area),0)"
            ws[f"{Y}{r}"] = f"=IFERROR(IF({ns}=0,0,INDEX({rC},{idx})*s_Area),0)"
            ws[f"{X}{r}"].number_format = ws[f"{Y}{r}"].number_format = "0.0000"
        s = add_series(ch, ws, cx, cx + 1, 7, 7 + NQ - 1, f"spectrum {b + 1}", marker=True, color=colors[b])
        s.marker.size = 4
    for i in range(NQ):
        ws[f"A{7+i}"] = i + 1
    put(ws, "A6", "point", bold=True, fill=FILL_HDR_CALC)
    ws.add_chart(ch, "N3")
    widths(ws, {get_column_letter(i): 11 for i in range(1, 13)})
    return ws


# ════════════════════════════════════════════════════════════════════
#  RESULTS
# ════════════════════════════════════════════════════════════════════
def build_results(wb):
    ws = wb.create_sheet("Results", 1)
    put(ws, "A1", "HALF-CELL GDE — RESULTS SUMMARY", font=F_T)
    put(ws, "A2", "Everything on this tab is calculated from the input tabs; nothing to edit here.",
        font=F_NOTE)
    rows = [
        ("POTENTIAL SCALE", None, None),
        ("Potentials reported on", '=s_Scale&" (offset "&TEXT(s_Eoff,"+0.0000;-0.0000")&" V added to Ewe)"', None),
        ("Reference / pH / T", '=s_RefElec&" / pH "&s_pH&" / "&s_TempC&" °C"', None),
        ("Electrode area (cm²)", "=s_Area", "0.000"),
        ("iR correction factor", '=IF(s_IRFactor=0,"OFF - potentials are NOT iR-corrected",s_IRFactor)', "0.00"),
        ("Median HFR (Ω cm²)", '=IF(ISNUMBER(s_RuMedian),s_RuMedian*s_Area,"")', "0.0000"),
        ("LSV", None, None),
        ("E at |j| = s_Onset1, iR-free (V)", "=EC_LSV!U13", "0.000"),
        ("E at |j| = s_Onset2, iR-free (V)", "=EC_LSV!U15", "0.000"),
        ("Tafel slope, total current (mV/dec)", "=EC_LSV!U16", "0.0"),
        ("  R² / decades / points", '=IFERROR(TEXT(EC_LSV!U17,"0.000")&" / "&TEXT(EC_LSV!U19,"0.00")&" / "&EC_LSV!U18,"")', None),
        ("Charging current Cdl·ν (mA cm⁻²)", "=EC_LSV!U22", "0.000"),
        ("CVA / OCV", None, None),
        ("DLC initial (mF cm⁻²)", "=EC_CVA_1!T7", "0.000"),
        ("  status", "=EC_CVA_1!T15", None),
        ("DLC final (mF cm⁻²)", "=EC_CVA_2!T7", "0.000"),
        ("  status", "=EC_CVA_2!T15", None),
        ("Final OCP (V)", "=EC_OCV!I6", "0.000"),
        ("HOLDS / FE", None, None),
        ("Usable holds", "=SUM(Holds!$G$7:$G$86)", "0"),
        ("GC points assigned to a hold", f'=COUNTIF(GC!$X${R0}:$X${last(CAP["GC"])},">0")', "0"),
        ("GC injections not assigned to a hold", f'=COUNT(GC!$G${R0}:$G${last(CAP["GC"])})-B24', "0"),
        ("Settle time used (min)", "=s_Settle", "0.0"),
    ]
    r = 4
    for lab, f, fm in rows:
        if f is None:
            put(ws, f"A{r}", lab, bold=True, fill=FILL_RES)
            ws[f"B{r}"].fill = FILL_RES
        else:
            put(ws, f"A{r}", lab)
            put(ws, f"B{r}", f, fmt=fm, bold=True)
        r += 1
    widths(ws, {"A": 38, "B": 44})
    H = wb["Holds"]
    ch = scatter("Steady-state polarisation (holds)", "E (V, scale)", "j (mA cm⁻²)")
    add_series(ch, H, ci("AH"), ci("AJ"), 7, 86, "as measured", marker=True, line=False, color="222222")
    add_series(ch, H, ci("AI"), ci("AJ"), 7, 86, "iR-free", marker=True, line=False, color="D55E00")
    ws.add_chart(ch, "D3")
    ch = scatter("Faradaic efficiency per hold", "E iR-free (V, scale)", "FE (%)")
    add_series(ch, H, ci("AK"), ci("AL"), 7, 86, "FE CO", marker=True, line=False, color="D55E00")
    add_series(ch, H, ci("AK"), ci("AM"), 7, 86, "FE H2", marker=True, line=False, color="0072B2")
    add_series(ch, H, ci("AK"), ci("AR"), 7, 86, "FE total", marker=True, line=False, color="7F7F7F")
    ws.add_chart(ch, "N3")
    ch = scatter("Partial current densities", "E iR-free (V, scale)", "|j| (mA cm⁻²)")
    add_series(ch, H, ci("AK"), ci("AN"), 7, 86, "j CO", marker=True, line=False, color="D55E00")
    add_series(ch, H, ci("AK"), ci("AO"), 7, 86, "j H2", marker=True, line=False, color="0072B2")
    ws.add_chart(ch, "D22")
    ch = scatter("Partial-current Tafel plot", "log10 |j| (mA cm⁻²)", "E iR-free (V, scale)")
    add_series(ch, H, ci("AP"), ci("AK"), 7, 86, "CO", marker=True, line=False, color="D55E00")
    add_series(ch, H, ci("AQ"), ci("AK"), 7, 86, "H2", marker=True, line=False, color="0072B2")
    ws.add_chart(ch, "N22")
    G = wb["GC"]
    ch = scatter("FE vs time (every GC injection)", "time (h, EC clock)", "FE (%)", w=34)
    add_series(ch, G, ci("AF"), ci("AG"), R0, last(CAP["GC"]), "FE CO", marker=True, color="D55E00")
    add_series(ch, G, ci("AF"), ci("AH"), R0, last(CAP["GC"]), "FE H2", marker=True, color="0072B2")
    add_series(ch, G, ci("AF"), ci("AI"), R0, last(CAP["GC"]), "FE total", marker=True, color="7F7F7F")
    ws.add_chart(ch, "D41")
    return ws


# ════════════════════════════════════════════════════════════════════
#  README
# ════════════════════════════════════════════════════════════════════
README = [
    ("HALF-CELL GDE DATA PROCESSING WORKBOOK", "title"),
    ("Spreadsheet version of the half-cell analysis: PEIS segmentation and HFR, potential conversion and iR "
     "correction, potentiostatic holds, LSV onset and Tafel slope, DLC from CVA, Faradaic efficiency "
     "per GC injection and per hold, and the CO2 balance. Every result is a live formula.", "p"),
    ("HOW TO USE", "h"),
    ("1. Settings tab: fill every yellow cell. The most important are the EC-Lab acquisition start, the "
     "electrode area, the reference electrode, the pH and the GC slopes.", "p"),
    ("2. Paste each data set into its own tab, starting at row 7, in the column order shown in the "
     "yellow header row. Paste VALUES only (Ctrl+Shift+V → Values). Do not insert or delete columns.", "p"),
    ("3. Results, Holds, PEIS_Spectra and Nyquist update automatically. Check the red warnings next to "
     "'rows pasted' on each data tab and the 'ADM check' column on the GC tab.", "p"),
    ("4. Pick the Tafel window from the Tafel chart on EC_LSV (Settings s_TafJlo/hi and s_TafEmax), "
     "never from the R² alone.", "p"),
    ("COLOUR CODE", "h"),
    ("Yellow fill, blue text = input (yours to edit).  Grey header = calculated.  Light-grey columns "
     "named 'feed …' = plotting helpers (they repeat the last value past the end of the data so charts "
     "do not draw spurious zeros; ignore them).", "p"),
    ("WHAT GOES WHERE (column order; example values in the second line)", "h"),
    ("table", "table"),
    ("THE EC-LAB CLOCK", "h"),
    ("EC-Lab 'time/s' counts from 'Acquisition started on' in the .mpt header. All techniques of one "
     "EC-Lab experiment share that clock, so one entry in Settings is enough. If a technique was run as "
     "a separate experiment (its own .mpt header shows a different 'Acquisition started on'), overwrite "
     "cell B2 of that tab with its own start; B3 then shows the offset applied.", "p"),
    ("ADM, MFC, pH, conductivity and GC times must be real Excel date-times (right-aligned in the cell). "
     "A US-format GC time such as 09/25/2026 13:20 pasted into an Australian-locale Excel stays as text or "
     "is read day-first - the tab warns when column A contains text. Convert with Data → Text to Columns → "
     "Date: MDY if needed.", "p"),
    ("HOW THE CALCULATIONS FOLLOW THE PYTHON CODE", "h"),
    ("PEIS segments: a new spectrum starts when Ns changes, when sweep rows return to freq = 0 hold rows, "
     "when the frequency jumps back up, or after a time gap (s_PEISgap). HFR = Re(Z) at the first sign "
     "change of −Im(Z), linearly interpolated.", "p"),
    ("Potential: E(scale) = Ewe + E_ref(SHE) + 0.0591·(T/298.15)·pH for RHE.  "
     "iR-free: E − I·Ru·(1 − live fraction)·(post fraction).", "p"),
    ("Holds: CA segments plus the recorded pre-sweep holds of the PEIS staircase. Averages exclude the "
     "first s_Transient seconds (at most half the hold).", "p"),
    ("FE: ṅ_total = median ADM outlet flow between s_ADMstart and s_ADMend minutes before the injection "
     "(filtered to ± s_ADMhw around the window median, or to [s_ADMlo, s_ADMhi] with the fixed filter type; unfiltered fallback flagged) × 10⁻³/60/V_m; y_i = area/slope/100; "
     "FE_i = n_i·F·ṅ_total·y_i/|I| × 100. |I| = mean of hold rows within ±s_IwinS of the injection "
     "(the Python code takes the single nearest sample; the mean is less noise-sensitive). A GC point "
     "belongs to a hold from (start + settle) to (end + grace, cut at the next hold start); the settle "
     "time is never shorter than the ADM window.", "p"),
    ("CO2 balance: unaccounted CO2 = MFC inlet − ADM outlet × y_CO2 − ADM outlet × y_CO; expressed as a "
     "charge-equivalent current assuming 2 e⁻ per carbonate ion.", "p"),
    ("DLC: per scan rate, the anodic and cathodic currents are averaged within ±s_DLChw of E_eval; "
     "I_cap = |I_a − I_c|/2; DLC = slope(I_cap vs ν)/area. Auto E_eval = Emin + 25 % of the window, away "
     "from the vertices of an Eoc → E1 → E2 → Eoc programme (at the midpoint the sweep starts/ends, so "
     "both branches are not available there).", "p"),
    ("LIMITS", "h"),
    ("Capacity per tab: PEIS 20 000 rows, CA 30 000, LSV 15 000, CVA 8 000 each, OCV 5 000, ADM/MFC "
     "30 000, pH/conductivity 10 000, GC 500; 40 PEIS spectra and 40 CA holds. Longer data are cut and "
     "flagged. Not reproduced here (use the Python pipeline): CPE/Randles fits, DRT and multi-arc ECM, "
     "Kramers-Kronig scores.", "p"),
]

TABLE = [
    ("Tab", "Paste these columns, in this order", "Example row"),
    ("ADM", "A date-time | B outlet flow (sccm)", "25/09/2026 13:20:00 | 19.98"),
    ("MFC", "A date-time | B inlet CO2 flow (sccm)", "25/09/2026 13:20:00 | 16.41"),
    ("pH", "A date-time | B pH", "25/09/2026 13:20:00 | 7.81"),
    ("Conductivity", "A date-time | B conductivity (mS/cm)", "25/09/2026 13:20:00 | 82.4"),
    ("GC", "A injection date-time | B CO area | C H2 area | D CH4 | E C2H4 | F CO2 area",
     "25/09/2026 13:21:00 | 3 778 000 | 1 080 | | | 477 600 000"),
    ("EC_OCV", "A time/s | B Ewe/V", "420.0 | -0.3331"),
    ("EC_CVA_1 / _2", "A time/s | B Ewe/V | C <I>/mA | D Ns   (+ scan rates in M7:M16)", "22.13 | 0.0365 | 0.00298 | 0"),
    ("EC_LSV", "A time/s | B Ewe/V | C <I>/mA", "720.0 | -0.3331 | -0.0001"),
    ("EC_PEIS", "A freq/Hz | B Re(Z)/Ohm | C -Im(Z)/Ohm | D time/s | E <Ewe>/V | F <I>/mA | G Ns",
     "100000 | 2.512 | -0.748 | 2315.4 | -1.4331 | -19.38 | 0   (hold rows: freq = 0)"),
    ("EC_CA", "A time/s | B Ewe/V | C <I>/mA | D Ns", "6335.8 | -1.7331 | -113.4 | 0"),
]


def build_readme(wb):
    ws = wb.active
    ws.title = "README"
    r = 1
    for text, kind in README:
        if kind == "title":
            put(ws, f"A{r}", text, font=F_T)
        elif kind == "h":
            r += 1
            put(ws, f"A{r}", text, bold=True, fill=FILL_RES)
            ws.merge_cells(f"A{r}:C{r}")
        elif kind == "p":
            put(ws, f"A{r}", text, align=Alignment(wrap_text=True, vertical="top"))
            ws.merge_cells(f"A{r}:C{r}")
            ws.row_dimensions[r].height = max(15, 15 * (len(text) // 150 + 1))
        elif kind == "table":
            for i, row in enumerate(TABLE):
                for j, v in enumerate(row):
                    c = put(ws, f"{'ABC'[j]}{r}", v, bold=(i == 0),
                            fill=FILL_HDR_CALC if i == 0 else None,
                            align=Alignment(wrap_text=True, vertical="top"))
                    c.border = BOX
                r += 1
            r -= 1
        r += 1
    widths(ws, {"A": 22, "B": 75, "C": 70})
    return ws


# ════════════════════════════════════════════════════════════════════
#  EXAMPLE DATA
# ════════════════════════════════════════════════════════════════════
def read_mpt(path):
    with open(path, encoding="latin1") as fh:
        lines = fh.readlines()
    nb = int(next(l for l in lines if l.startswith("Nb header lines")).split(":")[1])
    start = None
    for l in lines[:nb]:
        if l.startswith("Acquisition started on"):
            start = datetime.strptime(l.split(":", 1)[1].strip()[:19], "%m/%d/%Y %H:%M:%S")
    df = pd.read_csv(path, sep="\t", skiprows=nb - 1, encoding="latin1")
    return df, start


def paste(ws, df, cols, r0=R0):
    for j, c in enumerate(cols):
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy() if not np.issubdtype(df[c].dtype, np.datetime64) else df[c]
        for i, v in enumerate(vals):
            if isinstance(v, (pd.Timestamp,)):
                v = v.to_pydatetime()
            elif isinstance(v, (float, np.floating)) and not np.isfinite(v):
                continue
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, np.floating):
                v = float(v)
            ws.cell(row=r0 + i, column=j + 1, value=v)


def load_example(wb, d):
    ec = os.path.join(d, "EC")
    f = {k: os.path.join(ec, f"260925-2-A-halfcell_{k}_C01.mpt")
         for k in ["01_PEIS", "02_CVA", "03_OCV", "04_LSV", "05_PEIS", "06_CA", "07_CVA", "08_PEIS"]}
    peis = []
    for k in ["01_PEIS", "05_PEIS", "08_PEIS"]:
        df, st = read_mpt(f[k])
        peis.append(df)
    peis = pd.concat(peis, ignore_index=True)
    paste(wb["EC_PEIS"], peis, ["freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "time/s", "<Ewe>/V", "<I>/mA", "Ns"])
    df, st = read_mpt(f["06_CA"])
    paste(wb["EC_CA"], df, ["time/s", "Ewe/V", "<I>/mA", "Ns"])
    df, st = read_mpt(f["04_LSV"])
    paste(wb["EC_LSV"], df, ["time/s", "Ewe/V", "<I>/mA"])
    df, st = read_mpt(f["03_OCV"])
    paste(wb["EC_OCV"], df, ["time/s", "Ewe/V"])
    df, st = read_mpt(f["02_CVA"])          # the REAL (truncated) CVA, own clock
    paste(wb["EC_CVA_1"], df, ["time/s", "Ewe/V", "<I>/mA", "Ns"])
    wb["EC_CVA_1"]["B2"] = st
    df, st = read_mpt(f["07_CVA"])
    paste(wb["EC_CVA_2"], df, ["time/s", "Ewe/V", "<I>/mA", "Ns"])
    adm = pd.read_csv(os.path.join(d, "ADM.csv"))
    adm["LogTime"] = pd.to_datetime(adm["LogTime"])
    paste(wb["ADM"], adm, ["LogTime", "LogFlow"])
    gc = pd.read_csv(os.path.join(d, "GC_Import_parsed.csv"))
    gc["Acquired_dt"] = pd.to_datetime(gc["Acquired_dt"], format="%m/%d/%Y %H:%M:%S")
    gc["CH4"] = np.nan
    gc["C2H4"] = np.nan
    paste(wb["GC"], gc, ["Acquired_dt", "Ch1_CO_Area", "Ch2_H2_Area", "CH4", "C2H4", "Ch1_CO2_Area"])
    rng = np.random.default_rng(3)
    t = adm["LogTime"]
    # inlet consistent with the synthetic outlet (20 sccm at 80 % CO2 = 16 sccm CO2)
    # plus ~0.4 sccm lost as carbonate, so the balance tab shows a realistic number
    mfc = pd.DataFrame({"t": t, "v": 16.4 + 0.02 * rng.normal(size=len(t))})
    paste(wb["MFC"], mfc, ["t", "v"])
    tt = t.iloc[::6].reset_index(drop=True)
    x = np.linspace(0, 1, len(tt))
    paste(wb["pH"], pd.DataFrame({"t": tt, "v": 7.20 + 0.15 * x + 0.01 * rng.normal(size=len(tt))}), ["t", "v"])
    paste(wb["Conductivity"], pd.DataFrame({"t": tt, "v": 82.0 - 1.5 * x + 0.1 * rng.normal(size=len(tt))}), ["t", "v"])
    # settings for the synthetic run (generated at pH 7.2, ADM filter 12-23)
    S = wb["Settings"]
    for name, val in [("s_pH", 7.2), ("s_ADMlo", 12.0), ("s_ADMhi", 23.0), ("s_TafJlo", 0.05),
                      ("s_TafJhi", 20.0), ("s_TafEmax", None), ("s_SubCdl", "FALSE")]:
        S[wb.defined_names[name].attr_text.split("!")[1].replace("$", "")] = val
    for i, sr in enumerate([10, 20, 50, 100, 300, 500]):
        wb["EC_CVA_2"][f"M{7+i}"] = sr


# ════════════════════════════════════════════════════════════════════
def set_setting(wb, name, value):
    """Write a value into the Settings cell behind a defined name (s_...)."""
    ref = wb.defined_names[name].attr_text.split("!")[1].replace("$", "")
    wb["Settings"][ref] = value


def build(out, example_dir=None, fill_fn=None):
    """Create the workbook. fill_fn(wb), if given, pastes data before saving."""
    wb = Workbook()
    build_readme(wb)
    build_settings(wb)
    build_timeseries(wb, "ADM", CAP["ADM"], "outlet flow", "sccm", "ADM — cathode outlet flow",
                     "Paste A:B (date-time, flow).", "flow (sccm)")
    build_timeseries(wb, "MFC", CAP["MFC"], "inlet CO2 flow", "sccm", "MFC — CO₂ inlet flow",
                     "Paste A:B (date-time, flow). Used for the CO2 balance on the GC tab.", "flow (sccm)")
    build_timeseries(wb, "pH", CAP["PH"], "pH", "-", "Catholyte pH", "Paste A:B (date-time, pH).", "pH")
    build_timeseries(wb, "Conductivity", CAP["COND"], "conductivity", "mS cm⁻¹", "Conductivity",
                     "Paste A:B (date-time, conductivity).", "conductivity (mS cm⁻¹)")
    build_gc(wb)
    build_ocv(wb)
    build_cva(wb, "EC_CVA_1", "EC-Lab CVA — initial (double-layer capacitance)")
    build_lsv(wb)
    build_peis(wb)
    build_ca(wb)
    build_cva(wb, "EC_CVA_2", "EC-Lab CVA — final (double-layer capacitance)")
    build_spectra(wb)
    build_holds(wb)
    build_nyquist(wb)
    build_results(wb)
    # tab colours
    for n in ["ADM", "MFC", "pH", "Conductivity", "GC", "EC_OCV", "EC_CVA_1", "EC_LSV", "EC_PEIS",
              "EC_CA", "EC_CVA_2"]:
        wb[n].sheet_properties.tabColor = "FFD966"
    for n in ["PEIS_Spectra", "Holds", "Nyquist"]:
        wb[n].sheet_properties.tabColor = "A6A6A6"
    wb["Results"].sheet_properties.tabColor = "70AD47"
    wb["Settings"].sheet_properties.tabColor = "C00000"
    for wsx in wb.worksheets:
        for row in wsx.iter_rows():
            for c in row:
                v = c.value
                if isinstance(v, str) and "MATCH(1,INDEX(ISNUMBER(" in v:
                    v = v.replace("MATCH(1,INDEX(ISNUMBER(", "MATCH(1,(ISNUMBER(")
                    # drop the matching ',0)' that closed INDEX(...,0)
                    v = v.replace("),0),0)),0)", ")),0)),0)")
                    c.value = ArrayFormula(c.coordinate, v)
    if example_dir:
        load_example(wb, example_dir)
    if fill_fn:
        fill_fn(wb)
    wb.calculation.fullCalcOnLoad = True     # Excel computes everything on open
    wb.save(out)


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    build(out, sys.argv[3] if mode == "example" and len(sys.argv) > 3 else None)
    print("written", out)
