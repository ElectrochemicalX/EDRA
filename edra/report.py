"""One-page-per-topic PDF report of a run (for lab meetings and the SI).

    make(run_dir, figures=[...]) -> path of <run>/report.pdf

Contents: experiment details, key numbers, data quality (QC flags, degraded
steps, warnings), the chosen figures, a methods paragraph written from the
settings that were actually used, the settings that differ from the defaults,
and the software versions.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from . import compare, config, credits, metadata
from .run_files import named
from .util import as_text

# main figures (engine/figure_guide.py), in the order of the report; a run has
# the ones its experiment holds (the H.. names are those of half-cell runs made
# by earlier versions)
DEFAULT_FIGURES = ["001_procedure", "101_FE_vs_time", "102_FE_vs_current_density", "102_FE_vs_potential",
                   "201_carbon_balance", "402_polarization_curve", "403_LSV", "701_oscillation_overview",
                   "602_DRT_map", "601_ECM_fit_selected", "604_EIS_ECM_multiarc_params", "802_CVA_initial_vs_final",
                   "H01_LSV", "H04_steady_state_polarisation", "H10_FE_vs_potential"]


def _flat_settings(run: Path) -> dict:
    p = run / "settings_used.yaml"
    flat = {}
    if p.is_file():
        for sec in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).values():
            if isinstance(sec, dict):
                flat.update(sec)
    return flat


def _fonts() -> tuple[str, str]:
    """DejaVu Sans (ships with matplotlib) has the subscripts, superscripts and
    symbols the report uses; the built-in Helvetica does not."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    try:
        import matplotlib
        d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("DejaVu", str(d / "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(d / "DejaVuSans-Bold.ttf")))
        return "DejaVu", "DejaVu-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def _drt_method(g) -> str:
    """The DRT solver and how its regularisation parameter was chosen."""
    if g("EIS_DRT_BACKEND") != "pydrttools":
        return f"Tikhonov regularisation, λ = {g('EIS_DRT_LAMBDA')}"
    cv, start = str(g("EIS_DRT_PYDRT_CV")), g("EIS_DRT_PYDRT_REG_PARAM", 0.001)
    if cv.lower() == "custom":
        return f"pyDRTtools, λ = {start}"
    if str(g("EIS_DRT_PYDRT_LAMBDA_SEARCH", "pydrttools")).lower() == "exact":
        return f"pyDRTtools, λ at the minimum of the {cv} score between 1e-7 and 1"
    return (f"pyDRTtools, λ by {cv} with the optimiser of pyDRTtools started at {start}, which "
            f"returns that starting value where the score is flat; the λ of each spectrum is in "
            f"the DRT tables")


def _average_words(choices) -> str:
    """One sentence on GC points counted in, or left out of, the averages by hand."""
    items = [c for c in (choices or []) if isinstance(c, dict)]
    n_in = sum(1 for c in items if c.get("use", True))
    n_out = len(items) - n_in
    if not items:
        return ""
    parts = ([f"{n_in} flagged injection(s) were counted in the summary values"] if n_in else []) \
        + ([f"{n_out} injection(s) were left out of them"] if n_out else [])
    return (" By the authors' own choice, " + " and ".join(parts)
            + "; the reasons are in the FE table (column qc_note).")


def methods_text(run: Path) -> str:
    """A methods paragraph from the settings of this run."""
    s = _flat_settings(run)
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8")) if (run / "run_info.json").is_file() else {}
    g = lambda k, d=None: s.get(k, d)
    flt = (f"readings within ±{g('ADM_FILTER_HALF_WIDTH_SCCM'):g} sccm of the window median"
           if g("ADM_FILTER_MODE") == "median" else
           f"readings between {g('ADM_FILTER_LOW')} and {g('ADM_FILTER_HIGH')} sccm")
    is_cu = str(g("CATALYST")).lower() == "cu"
    prods = "CO, H₂, CH₄ and C₂H₄" if is_cu else "CO and H₂"
    n_txt = "n = 2 for CO and H₂" + (", 8 for CH₄ and 12 for C₂H₄" if is_cu else "")
    slopes = f"CO {g('GC_SLOPE_CO'):,.0f}, H₂ {g('GC_SLOPE_H2'):,.0f}"
    if is_cu and g("GC_SLOPE_CH4") and g("GC_SLOPE_C2H4"):
        slopes += f", CH₄ {g('GC_SLOPE_CH4'):,.0f}, C₂H₄ {g('GC_SLOPE_C2H4'):,.0f}"
    liq = compare.liquid_summary(run)
    lp = [p for p in liq.get("products", []) if isinstance(p.get("FE_pct"), (int, float))]
    ratio = (" The C₂H₄/C₁ ratio is FE(C₂H₄)/(FE(CO) + FE(CH₄)); the carbon selectivity to C₂H₄ "
             "is 2y(C₂H₄)/(y(CO) + y(CH₄) + 2y(C₂H₄))." if is_cu else "")
    if lp:
        from_amount = [p for p in lp if p.get("source") != "FE entered"]
        liquids = (
            " Liquid products (" + ", ".join(f"{p['product']} {p['FE_pct']:.1f} %" for p in lp)
            + ") were quantified separately"
            + (f"; their Faradaic efficiency is FE = n·F·N/Q with the amount found N, n = "
               + ", ".join(f"{p['electrons']:g} ({p['product']})" for p in from_amount)
               + f" electrons per molecule and the charge passed over the whole electrolysis "
                 f"(Q = {liq.get('charge_C') or float('nan'):.0f} C)" if from_amount else "")
            + ". They are averages over the run and were added to the mean Faradaic efficiency "
              "of the gas products for the total, for C₂₊ (C₂H₄ and liquids with two or more "
              "carbon atoms) and for the C₂₊/C₁ ratio." + ratio)
    else:
        liquids = ((" Only gas products were quantified: products that stay in the liquid (ethanol, "
                    "acetate, n-propanol, formate) are not included, so the total Faradaic efficiency "
                    "is below 100 % by their share.") if is_cu else "") + ratio
    wet = (f" after correcting the wet outlet flow for water vapour saturated at "
           f"{g('OUTLET_WATER_TEMP_C', 23):g} °C" if g("OUTLET_FLOW_BASIS", "dry") == "wet" else
           " (outlet gas dried before the flow meter)")
    cs = compare.carbon_summary(run).get("summary", {})
    extra = [f"{name} ({g(key):g} %)" for key, name in (
        ("U_FLOW_METER_PCT", "the accuracy of the flow meter"),
        ("U_GC_CALIBRATION_PCT", "the GC calibration slope"),
        ("U_CURRENT_PCT", "the current measurement")) if g(key)]
    unc = ("The uncertainty given with each FE is a standard uncertainty (k = 1) combining, in "
           "quadrature, the standard error of the median outlet flow in its averaging window "
           "(1.2533 σ/√n) and the standard deviation of the current over the same time before "
           "the injection"
           + (", " + ", ".join(extra) if extra else "")
           + ". Flow and current are common to all products and do not average out in the "
             "total FE" + ("." if extra else "; calibration and instrument accuracies are not included."))
    pct = "vol-%" if g("GC_SLOPE_IS_PERCENT", True) else "mole fraction"
    single_flow = (g("OUTLET_FLOW_SINGLE_SCCM") not in (None, "")
                   and Path(str(g("ADM_FILE") or "")).name == "outlet_flow_single_value.csv")
    cal = info.get("gc_calibration") or {}
    cal_txt = (f"; calibration of {cal['date']}, “{cal['name']}”" if cal.get("date") else "")
    t = [
        *([f"The outlet flow was not recorded in this experiment: one value, "
           f"{g('OUTLET_FLOW_SINGLE_SCCM'):g} mL min⁻¹, was used for every injection, so the "
           f"Faradaic efficiencies assume a constant outlet flow."]
          if single_flow else []),
        f"Faradaic efficiencies of {prods} were calculated for every GC injection as "
        f"FE = n·F·ṅ·y/I × 100 (F = 96485 C mol⁻¹, {n_txt}). The mole fraction y "
        f"was obtained from the peak area divided by the calibration slope "
        f"({slopes} area per {pct}{cal_txt}).{liquids} The total outlet "
        f"molar flow ṅ was the median of the outlet flow-meter readings between "
        f"{g('ADM_BASELINE_START_MIN'):g} and {g('ADM_BASELINE_END_MIN'):g} min before the "
        f"injection, keeping {flt}, converted with a molar volume of "
        f"{g('MOLAR_VOLUME_L_MOL', 24.2):g} L mol⁻¹{wet}. The current "
        f"I was the recorded hold current nearest in time to the injection (within −15/+5 min; "
        f"otherwise the nearest sample within {g('FE_MAX_CURRENT_GAP_MIN', 20):g} min). "
        f"Points with an outlet flow below {g('QC_MIN_FLOW_SCCM', 5):g} sccm, a total FE above "
        f"{g('QC_MAX_FE_TOTAL', 105):g} %, within {g('QC_SETTLE_MIN', 15):g} min of a current "
        f"step, or with a current sample more than {g('QC_MAX_I_AGE_MIN', 5):g} min away were "
        f"flagged" + (f" and excluded ({', '.join(g('QC_EXCLUDE'))})." if g("QC_EXCLUDE") else
                      "; summary values use unflagged points only.")  # + any choice by hand, below
        + (f" The current was taken {g('GC_DELAY_MIN'):g} min before each injection, the transit "
           f"time of the gas from the cell to the GC." if g("GC_DELAY_MIN") else "")
        + (f" {len(g('QC_EXCLUDE_POINTS'))} injection(s) were excluded individually, for the "
           f"reasons listed in the FE table (column qc_note)." if g("QC_EXCLUDE_POINTS") else "")
        + _average_words(g("QC_AVERAGE_POINTS")),
        unc,
        *([f"The energy efficiency to CO was calculated as FE(CO) × 1.333 V / |E(cell)| and the "
           f"specific energy as 2F|E(cell)| / (FE(CO) × M(CO)), with the cell voltage recorded at "
           f"the injection (not iR-corrected)."] if "half" not in str(info.get("route", "")).lower()
          and not str(g("PROCEDURE", "")).lower().startswith("half")       # a run of an earlier version
          and str(g("CELL", "")).lower() != "half" else []),
        *([f"The carbon balance of the cathode gas was closed for every injection: CO₂ fed "
           f"(mass-flow controller, sccm referenced to {g('MFC_REF_TEMP_C', 23):g} °C and 1 atm"
           + (f", gas factor {g('MFC_GAS_FACTOR'):g}" if g("MFC_GAS_FACTOR", 1.0) != 1.0 else "")
           + f") minus CO₂ leaving (outlet flow × GC CO₂ fraction) minus carbon in the gas "
           f"products gave the CO₂ lost, reported per electron passed (0.5 for carbonate, 1.0 "
           f"for bicarbonate as the charge carrier). A second estimate rescaled the GC "
           f"fractions to sum to 100 %; the GC fractions summed to "
           f"{cs['closure'] * 100:.1f} % (median)."] if isinstance(cs.get("closure"), float)
          and cs["closure"] == cs["closure"] else []),
        f"Impedance spectra were analysed by the distribution of relaxation times "
        f"({_drt_method(g)}"
        f", inductive points: {g('EIS_DRT_PYDRT_INDUCT', 'discard')}) and fitted with an "
        f"equivalent circuit of a series resistance"
        f"{', a series inductance' if g('EIS_ECM_INCLUDE_INDUCTANCE') else ''} and "
        f"{'one R‖CPE element per DRT peak' if str(g('EIS_ECM_N_ARCS')) == 'auto' else str(g('EIS_ECM_N_ARCS')) + ' R‖CPE elements'}"
        f", with starting values taken from the DRT peaks. "
        f"The high-frequency resistance was taken at the high-frequency real-axis intercept.",
        f"The double-layer capacitance was obtained from cyclic voltammograms at "
        f"{', '.join(f'{x:g}' for x in _cv_rates(run, g))} mV s⁻¹ as the "
        f"slope of the capacitive current |I_a − I_c|/2 versus scan rate, divided by the "
        f"geometric area ({g('ELECTRODE_AREA_CM2'):g} cm²).",
        f"Analysis: EDRA (Electrolyser Data and Relaxation-time Analysis) {info.get('app_version', '')} "
        f"(code {str(info.get('code_commit') or '')[:10]}), Python {info.get('packages', {}).get('python', '')}, "
        f"pyDRTtools {info.get('packages', {}).get('pyDRTtools', '')}, NumPy "
        f"{info.get('packages', {}).get('numpy', '')}, SciPy {info.get('packages', {}).get('scipy', '')}. "
        f"The method is described in {credits.paper_authors(et_al=True)}, preprint at {credits.PAPER['server']}, "
        f"https://doi.org/{credits.PAPER['doi']} ({credits.PAPER['year']}).",
    ]
    proc = procedure_of(run)
    if proc and proc.get("sentence"):
        t.insert(0, "Electrochemical procedure, as recorded in the potentiostat files: " + proc["sentence"])
    return "\n\n".join(t)


def procedure_of(run: Path) -> dict | None:
    """The procedure of a run as the engine read it from the potentiostat files (None for an older run)."""
    p = Path(run) / "figures" / "procedure.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except Exception:
        return None


def _cv_rates(run: Path, g) -> list:
    """The scan rates the capacitance was fitted on: those chosen in the settings,
    else the rates the CV files record, else the list of the settings."""
    chosen = [float(x) for x in (g("DLC_SCAN_RATES") or [])]
    if chosen:
        return chosen
    proc = procedure_of(run)
    in_files = [float(x) for x in (proc or {}).get("contents", {}).get("cv_scan_rates", [])]
    asked = [float(x) for x in (g("SCAN_RATES") or [])]
    if in_files:
        # earlier versions fitted, for a looped procedure, the rates named in SCAN_RATES
        loop = (proc or {}).get("plan", {}).get("engine") == "loop"
        return [r for r in in_files if r in set(asked)] if loop and asked and set(asked) < set(in_files) else in_files
    return asked


def make(run: Path, figures: list[str] | None = None, out: Path | None = None) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
    run = Path(run)
    out = Path(out or run / "report.pdf")
    font, bold = _fonts()
    st = getSampleStyleSheet()
    for name in ("Title", "Heading2", "BodyText"):
        st[name].fontName = bold if name != "BodyText" else font
    body = ParagraphStyle("b", parent=st["BodyText"], fontName=font, fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#4A626B"))
    h1, h2 = st["Title"], ParagraphStyle("h2", parent=st["Heading2"], textColor=colors.HexColor("#017D69"))
    tbl = TableStyle([("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D1DB")),
                      ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F5")),
                      ("VALIGN", (0, 0), (-1, -1), "TOP")])
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8")) if (run / "run_info.json").is_file() else {}
    meta = metadata.for_run(run)
    m = compare.metrics(run)
    esc = lambda x: str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    story = [Paragraph(f"Run report — {esc(run.parent.name)}", h1),
             Paragraph(f"Run {esc(run.name)} · report written {datetime.now():%Y-%m-%d %H:%M}", small),
             Spacer(1, 0.4 * cm)]
    if meta:
        story += [Paragraph("Experiment", h2),
                  Table([[k.replace("_", " "), esc(", ".join(v) if isinstance(v, list) else v)]
                         for k, v in meta.items()], colWidths=[5 * cm, 11.5 * cm], style=tbl)]
    rows = [[compare.LABELS.get(k, k), f"{v:.4g}" if isinstance(v, float) else str(v)]
            for k, v in m.items() if not k.startswith("_")]
    story += [Paragraph("Key numbers", h2), Table(rows, colWidths=[8 * cm, 8.5 * cm], style=tbl),
              Paragraph("FE averages use the GC points without a quality flag, and any point "
                        "counted in or left out by hand (column qc_in_average of the FE table).", small)]
    story += [Paragraph("Data quality", h2)]
    deg, warn = info.get("degraded", []), info.get("warnings_before_run", []) + info.get("warnings_after_run", [])
    fe_csv = named(run / "figures", "101_FE_calculation.csv")
    if fe_csv.is_file():
        import pandas as pd
        fl = pd.read_csv(fe_csv).get("qc_flags")
        if fl is not None:
            counts: dict[str, int] = {}
            for v in as_text(fl):
                for f in filter(None, str(v).split(";")):
                    counts[f] = counts.get(f, 0) + 1
            story.append(Paragraph("Flagged GC points: " + (", ".join(f"{k} {v}" for k, v in counts.items())
                                                             or "none"), body))
    story.append(Paragraph(f"Degraded steps: {len(deg) or 'none'}", body))
    for d in deg:
        story.append(Paragraph("• " + esc(d), small))
    for w in warn:
        story.append(Paragraph("⚠ " + esc(w), small))
    story += [PageBreak(), Paragraph("Figures", h2)]
    figdir = run / "figures"
    names = figures if figures is not None else [f for f in DEFAULT_FIGURES if named(figdir, f"{f}.png").is_file()]
    for name in names:
        p = named(figdir, f"{name}.png")
        if not p.is_file():
            continue
        from PIL import Image as PImage
        PImage.MAX_IMAGE_PIXELS = None
        with PImage.open(p) as im:
            w, h = im.size
        if h > 3 * w:
            continue                      # tall table images do not fit a page
        width = 17 * cm
        height = min(width * h / w, 22 * cm)
        width = height * w / h
        story.append(KeepTogether([Image(str(p), width=width, height=height),
                                   Paragraph(esc(name), small), Spacer(1, 0.4 * cm)]))
    story += [PageBreak(), Paragraph("Methods (generated from the settings of this run)", h2)]
    for para in methods_text(run).split("\n\n"):
        story.append(Paragraph(esc(para), body))
        story.append(Spacer(1, 0.2 * cm))
    changed = config.changed_from_defaults(_flat_settings(run))
    skip = {"EXPERIMENT_FOLDER", "MPT_FILES", "ADM_FILE", "MFC_FILE", "COND_FILE", "PH_FILE", "GC_FILE",
            "EC_FOLDER", "NOVA_FOLDER", "OUTPUT_FOLDER"}
    rows = [[k, esc(str(v))[:90]] for k, v in changed.items() if k not in skip]
    story += [Paragraph("Settings that differ from the defaults", h2),
              Table(rows or [["(none)", ""]], colWidths=[6 * cm, 10.5 * cm], style=tbl)]
    pk = info.get("packages", {})
    story += [Paragraph("Software", h2),
              Paragraph(esc(", ".join(f"{k} {v}" for k, v in pk.items() if v)), small),
              Paragraph(f"Code commit {esc(info.get('code_commit'))}; random seed {info.get('random_seed')}.", small)]
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title=f"Run report {run.parent.name} {run.name}")
    doc.build(story)
    (run / "methods.md").write_text("# Methods\n\n" + methods_text(run) + "\n", encoding="utf-8")
    return out
