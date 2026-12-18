"""
run.py
======
The run: one analysis for every experiment.

It reads the choices from the settings, finds the data files, reads what the
potentiostat did (`ec_experiment`), works out every quantity once
(`ec_analysis`), and then makes the figures and tables of what the experiment
contains. There is no mode: an experiment with a series of spectra gets the
figures of a series, one with several levels gets the figures against the
level, one with a CV gets a capacitance, and so on. The only thing the cell
type changes is what the recorded potential means (option CELL).

    python run_analysis.py my_settings.yaml
"""
from __future__ import annotations

import os
import sys
import glob

import matplotlib
matplotlib.use("Agg")            # save figures to files (no pop-up windows)
import matplotlib.pyplot as plt

import settings as S
import edra_analysis as ca
import carbon_balance
import publication_style as pubs
import analysis_parts as parts


# ─────────────────────────────────────────────────────────────────
#  Small helpers
# ─────────────────────────────────────────────────────────────────
def banner(text: str) -> None:
    line = "═" * 66
    print(f"\n{line}\n  {text}\n{line}")


def discover_files() -> dict:
    """
    Work out where every data file is. Anything explicitly set in
    settings.py wins; otherwise we search EXPERIMENT_FOLDER.
    """
    folder = S.EXPERIMENT_FOLDER
    found = {}

    import file_finder                       # the names the app's data check looks for too
    found["adm"]  = S.ADM_FILE  or file_finder.find(folder, "adm")
    found["mfc"]  = S.MFC_FILE  or file_finder.find(folder, "mfc")
    found["cond"] = S.COND_FILE or file_finder.find(folder, "cond")
    found["ph"]   = S.PH_FILE   or file_finder.find(folder, "ph")
    found["gc"]   = S.GC_FILE   or file_finder.find(folder, "gc")

    # EC-Lab .mpt files (usually in an "EC" sub-folder; fall back to the
    # main folder, then a recursive search).
    ec_folder = S.EC_FOLDER or os.path.join(folder, "EC")
    # The app passes the exact list it checked (including .mpt files it took
    # out of zips); otherwise search the folders as before.
    if getattr(S, "MPT_FILES", None):
        found["mpt"] = list(S.MPT_FILES)
        return found
    mpt = sorted(glob.glob(os.path.join(ec_folder, "*.mpt")))
    if not mpt:
        mpt = sorted(glob.glob(os.path.join(folder, "*.mpt")))
    if not mpt:
        mpt = sorted(glob.glob(os.path.join(folder, "**", "*.mpt"), recursive=True))
    found["mpt"] = mpt
    return found


def report_files(found: dict) -> None:
    def show(label, path):
        if path:
            print(f"   [ok ] {label:<14} {os.path.basename(path)}")
        else:
            print(f"   [--] {label:<14} (not found — plots needing it are skipped)")
    show("ADM flow",     found["adm"])
    show("MFC",          found["mfc"])
    show("Conductivity", found["cond"])
    show("pH",           found["ph"])
    show("GC",           found["gc"])
    n = len(found["mpt"])
    if n:
        print(f"   [ok ] {'EC-Lab .mpt':<14} {n} file(s)")
    else:
        print(f"   [--] {'EC-Lab .mpt':<14} NONE — these are REQUIRED. Check the folder path.")


def cell_type(procedure=None) -> tuple:
    """('full' | 'half', why): what the recorded potential is. The option CELL
    says it; on 'auto' the procedure decides (ec_procedure.Procedure.cell_type:
    a cell whose load is set by potential only, or which is only swept, is a
    half-cell)."""
    asked = str(getattr(S, "CELL", "auto") or "auto").strip().lower()
    if asked in ("half", "halfcell", "half-cell", "half cell"):
        return "half", "CELL: half"
    if asked in ("full", "fullcell", "full-cell", "full cell"):
        return "full", "CELL: full"
    if procedure is not None:
        return procedure.cell_type()
    return "full", "no procedure read"


def build_config(found: dict, cell: str = "full") -> ca.AnalysisConfig:
    """The one configuration of a run, from the settings."""
    g = lambda name, default=None: getattr(S, name, default)
    half = str(cell).lower().startswith("half")
    area = float((g("HALFCELL_AREA_CM2") if half else None) or S.ELECTRODE_AREA_CM2)
    kwargs = dict(
        adm_path  = found["adm"],
        mfc_path  = found["mfc"],
        cond_path = found["cond"],
        ph_path   = found["ph"],
        gc_path   = found["gc"],
        mpt_files = found["mpt"],

        electrode_area_cm2 = area,
        temperature_C      = S.TEMPERATURE_C,
        scan_rates         = list(S.SCAN_RATES),

        gc_slope_co        = S.GC_SLOPE_CO,
        gc_slope_h2        = S.GC_SLOPE_H2,
        gc_slope_ch4       = g("GC_SLOPE_CH4", 124_816_716.3),
        gc_slope_c2h4      = g("GC_SLOPE_C2H4", 227_913_681.0),
        slope_is_percent   = S.GC_SLOPE_IS_PERCENT,
        catalyst           = g("CATALYST", "Ag"),
        fe_max_current_gap_min = g("FE_MAX_CURRENT_GAP_MIN", 20.0),

        dlc_scan_rates     = S.DLC_SCAN_RATES,
        dlc_e_eval_V       = S.DLC_EVAL_POTENTIAL_V,
        dlc_eval_mode      = g("DLC_CV_EVAL_MODE", "cycle_midpoint"),

        adm_pre_start_min  = S.ADM_BASELINE_START_MIN,
        adm_pre_end_min    = S.ADM_BASELINE_END_MIN,
        adm_lo             = S.ADM_FILTER_LOW,
        adm_hi             = S.ADM_FILTER_HIGH,
        adm_filter_mode    = g("ADM_FILTER_MODE", "fixed"),
        adm_half_width     = g("ADM_FILTER_HALF_WIDTH_SCCM", 10.0),
        # L at the outlet meter per mol of dry gas (MOLAR_VOLUME_L_MOL, with the
        # water correction when OUTLET_FLOW_BASIS is "wet")
        molar_vol          = carbon_balance.outlet_molar_volume(),

        # holds and spectra: the same for every experiment
        hold_min_s         = float(g("HOLD_MIN_S", 30.0)),
        hold_transient_s   = float(g("HOLD_TRANSIENT_S", 30.0)),
        rest_j_mA_cm2      = float(g("REST_J_MA_CM2", 0.05)),
        series_spectra     = str(g("SERIES_SPECTRA", "load")),
        eis_fmax_hz        = g("EIS_ECM_FMAX_HZ", None),
        remove_eis_outliers = bool(g("EIS_REMOVE_OUTLIERS", False)),
        eis_outlier_k      = g("EIS_OUTLIER_K", 6.0),
        cpe_rmse_max       = g("CPE_RMSE_MAX", 0.15),
        cpe_rct_span_mult  = g("CPE_RCT_SPAN_MULT", 10.0),
        cpe_alpha_max      = g("CPE_ALPHA_MAX", 0.999),
        arc_edge_decades   = g("ARC_EDGE_DECADES", 0.5),
        hold_drt_select    = g("HOLD_DRT_SELECT", None),
        hold_drt_stride    = g("HOLD_DRT_STRIDE", 10),
        hold_drt_period_h  = g("HOLD_DRT_PERIOD_H", None),
        hold_window_h      = g("HOLD_WINDOW_H", None),
        lsv_onset_j_mA_cm2 = tuple(g("LSV_ONSET_J_MA_CM2", (1.0, 10.0))),
        tafel_j_range_mA_cm2 = tuple(g("TAFEL_J_RANGE_MA_CM2", (0.05, 20.0))),
        tafel_min_decades  = float(g("TAFEL_MIN_DECADES", 0.5)),

        # the cell
        cell               = "half" if half else "full",
        ref_electrode      = g("HALFCELL_REF_ELECTRODE", "Ag/AgCl_3M"),
        ref_potential_V    = g("HALFCELL_REF_POTENTIAL_V", None),
        ph                 = float(g("HALFCELL_PH", 7.0)),
        scale              = g("HALFCELL_POTENTIAL_SCALE", "RHE"),
        ru_source          = g("HALFCELL_RU_SOURCE", "nearest"),
        ir_applied_fraction = float(g("HALFCELL_IR_APPLIED_FRACTION", 0.0)),
        ir_correct_fraction = float(g("HALFCELL_IR_CORRECT_FRACTION", 1.0)),

        output_folder      = S.OUTPUT_FOLDER,
        image_format       = g("IMAGE_FORMAT", "png"),
        image_dpi          = int(g("IMAGE_DPI", 200)),
        strip_titles       = bool(g("STRIP_TITLES", False)),
    )
    return ca.AnalysisConfig(**kwargs)


def apply_time_window(fig, window) -> None:
    """Crop the bottom (time) axis of a time-series figure to `window`
    minutes. Colour-bar axes are left alone."""
    if not window:
        return
    start, end = window
    for ax in fig.get_axes():
        if ax.get_label() == "<colorbar>":
            continue
        ax.set_xlim(start, end)


def _skip_figure(name) -> bool:
    """True when a figure name matches SKIP_FIGURE_PREFIXES in settings.py.
    A name-prefix filter, so figures from modules run.py does not own (the
    impedance figures 5xx, the DRT figures 6xx) can be switched off centrally."""
    pref = tuple(str(x) for x in getattr(S, "SKIP_FIGURE_PREFIXES", ()) or ())
    return bool(pref) and str(name).startswith(pref)


def report_saved(name: str, what: str, paths: list[str]) -> None:
    """One line of the log per figure that was saved. A figure switched off by
    SKIP_FIGURE_PREFIXES is reported as such; an extra that FIGURE_SET: main
    leaves out is not listed one by one: the run counts them at its end."""
    if paths:
        print(f"   [done] {name:<28} {what}  ->  {os.path.basename(paths[0])}")
    elif _skip_figure(name):
        print(f"   [skip] {name:<28} {what}  (left out by SKIP_FIGURE_PREFIXES)")


def save_figure(fig, name: str, out_dir: str) -> list[str]:
    """Save one figure in the requested format(s); return the paths saved."""
    if _skip_figure(name):
        return []
    # Rewrite any literal Unicode super/subscripts as mathtext before saving, so
    # a font gap can never leave a hollow box in a published axis label.
    if S.PUBLICATION_STYLE:
        try:
            pubs.sanitize_unicode_scripts(fig)
        except Exception:
            pass
    fmt = S.IMAGE_FORMAT.lower()
    stem = os.path.join(out_dir, name)
    saved = []
    if fmt in ("png", "both"):
        p = stem + ".png"
        fig.savefig(p, dpi=S.IMAGE_DPI)
        saved.append(p)
    if fmt in ("pdf", "both"):
        p = stem + ".pdf"
        fig.savefig(p)
        saved.append(p)
    if not saved:                       # unrecognised choice -> default to png
        p = stem + ".png"
        fig.savefig(p, dpi=S.IMAGE_DPI)
        saved.append(p)
    # an extra is not written while only the main figures are asked for (house_style): it is not "saved"
    return [p for p in saved if os.path.isfile(p)]


# ─────────────────────────────────────────────────────────────────
#  Excel workbooks
# ─────────────────────────────────────────────────────────────────
def experiment_name() -> str:
    import re
    base = os.path.basename(os.path.normpath(str(S.EXPERIMENT_FOLDER or "run")))
    return re.sub(r"[^\w.-]+", "_", base).strip("_") or "run"


def write_workbooks(R, acfg, out_dir, mpt_files) -> None:
    """The full-cell workbook set (build_fullcell_xlsx.py), if switched on."""
    if not getattr(S, "WORKBOOKS", True) or not isinstance(R, dict):
        return
    try:
        import build_fullcell_xlsx as fx
        fx.make_workbooks(R, S, acfg, out_dir, mpt_files, log_fn=print)
    except Exception as e:
        print(f"   [warn] Excel workbooks not written: {e}")


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────
PROCEDURE = None            # ec_procedure.Procedure of this run, once the files are found

# the figures against time that the option TIME_WINDOW_MINUTES crops
TIME_FIGURES = {"003_GC_sampling_vs_current", "101_FE_vs_time", "103_ADM_diagnostic", "351_MFC_flow_vs_time",
                "301_MFC_pressure_vs_time", "302_pH_vs_time", "303_conductivity_vs_time"}
# the other instruments against time: (file name, function of edra_analysis, arguments, part, what it shows)
STREAM_FIGURES = [
    ("003_GC_sampling_vs_current", "fig_gc_timing_vs_current", lambda R, c: (R,), "fe", "when the GC sampled, against the current"),
    ("101_FE_vs_time", "fig_fe_vs_time", lambda R, c: (R, c.electrode_area_cm2), "fe", "Faradaic efficiency against time"),
    ("103_ADM_diagnostic", "fig_adm_diagnostic", lambda R, c: (R, c), "fe", "the outlet flow used for each GC sample"),
    ("351_MFC_flow_vs_time", "fig_mfc", lambda R, c: (R,), "anolyte", "inlet flow against time"),
    ("301_MFC_pressure_vs_time", "fig_mfc_pressure", lambda R, c: (R,), "anolyte", "inlet pressure against time"),
    ("302_pH_vs_time", "fig_pH", lambda R, c: (R,), "anolyte", "anolyte pH against time"),
    ("303_conductivity_vs_time", "fig_conductivity", lambda R, c: (R,), "anolyte", "anolyte conductivity against time"),
]


def _read_procedure(mpt_files):
    """The procedure of the experiment (ec_procedure), told in the log. None if it cannot be read."""
    try:
        import ec_procedure
        proc = ec_procedure.read(list(mpt_files), area_cm2=float(S.ELECTRODE_AREA_CM2))
    except Exception as ex:
        print(f"[warn] the procedure could not be read from the potentiostat files: {ex}")
        return None
    if not proc.steps:
        return None
    print("\nElectrochemical procedure, as the potentiostat files record it:")
    for k, line in enumerate(proc.lines(), 1):
        print(f"   {k:>2}. {line[:1].upper() + line[1:]}")
    for note in proc.notes:
        print(f"   [note] {note}")
    return proc


def _save_procedure(out_dir) -> None:
    """The schematic of the procedure (001_procedure) and its description
    (procedure.json) in the folder the figures of this run go to."""
    if PROCEDURE is None:
        return
    try:
        import json
        import ec_procedure_figure
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "procedure.json"), "w", encoding="utf-8") as fh:
            json.dump(PROCEDURE.to_dict(), fh, indent=1, ensure_ascii=False)
        fig = ec_procedure_figure.draw(PROCEDURE)
        if fig is not None:
            paths = save_figure(fig, "001_procedure", out_dir)
            plt.close(fig)
            report_saved("001_procedure", "the procedure as a schematic", paths)
    except Exception as ex:
        print(f"   [warn] the schematic of the procedure was not saved: {ex}")


def _spectra_video(mpt_files, out_dir, area_cm2=None) -> None:
    """The video of the measured impedance spectra (setting EIS_ANIMATION)."""
    if not getattr(S, "EIS_ANIMATION", False):
        return
    try:
        import edra_eis_animation
        edra_eis_animation.make(list(mpt_files), out_dir,
                               area_cm2=float(area_cm2 or S.ELECTRODE_AREA_CM2), log_fn=print)
    except Exception as ex:
        print(f"   [warn] the video of the measured spectra was not made: {ex}")


def _capture_figure_data(out_dir):
    """Start keeping the plotted data of every figure saved from here on; they
    are written into `out_dir`/figure_data when the run ends. Called after the
    house style is installed, so that the data of a figure that is not drawn
    (an extra) are kept all the same. Returns the capture module, or None."""
    if not getattr(S, "CAPTURE_FIGURE_DATA", True):
        return None
    try:
        import atexit
        import edra_figure_capture as cap
        cap.start(out_dir, log_fn=print, max_mesh_cells=getattr(S, "CAPTURE_MAX_MESH_CELLS", 400_000))

        def _write_at_the_end():                 # a run that stops early still writes what it drew
            if cap._CAPTURE.get("active") and cap._CAPTURE.get("seen"):
                cap.stop_and_write(log_fn=print)
        atexit.register(_write_at_the_end)
        return cap
    except Exception as ex:
        print(f"   [warn] figure-data capture unavailable: {ex}")
        return None


def _install_style() -> None:
    if S.PUBLICATION_STYLE:
        pubs.apply_publication_style()
        pubs.replace_color_dict_in_module(ca)
        print("Using the publication (journal-ready) figure style.")
        # The journal font may lack a glyph of an axis label (the superscript
        # minus of "mA cm^-2"); DejaVu Sans, which has them all, stands behind it.
        fam = plt.rcParams.get("font.family", [])
        if isinstance(fam, str):
            fam = [fam]
        fam = [f for f in fam if f.lower() != "dejavu sans"]
        plt.rcParams["font.family"] = list(fam) + ["DejaVu Sans"]
        plt.rcParams["mathtext.fallback"] = "cm"
        try:
            print("   " + pubs.font_report())
        except Exception:
            pass
    else:
        print("Using the original figure style.")
    # One look for every figure, applied where figures are saved, and the choice
    # of which figures are drawn (house_style, figure_guide). Before anything is
    # drawn, and before the figure-data capture wraps savefig in its turn.
    try:
        import house_style
        fset = str(getattr(S, "FIGURE_SET", "all") or "all").lower()
        styled = bool(S.PUBLICATION_STYLE)
        house_style.install(figure_set=fset, style=styled)
        print(f"Figures: {'the main figures only (FIGURE_SET: main)' if fset == 'main' else 'all, including the extras'}"
              + ("; one house style for all of them." if styled else "; in the look each figure was written with."))
    except Exception as ex:
        print(f"[warn] house style not installed: {ex}")


class Saver:
    """Saves the figures of a run and counts them. A figure can be left out by
    name with the options ONLY_FIGURES and SKIP_FIGURES."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.made = 0
        only = getattr(S, "ONLY_FIGURES", None)
        self.only = {str(n) for n in only} if only else None
        self.skip = {str(n) for n in (getattr(S, "SKIP_FIGURES", None) or [])}

    def wanted(self, name: str) -> bool:
        return (self.only is None or name in self.only) and name not in self.skip

    def __call__(self, fig, name: str, what: str = "") -> None:
        if fig is None:
            return
        if not self.wanted(name):
            plt.close(fig)
            return
        if name in TIME_FIGURES:
            apply_time_window(fig, S.TIME_WINDOW_MINUTES)
        if S.STRIP_TITLES:
            pubs.strip_titles_for_manuscript({name: fig})
        paths = save_figure(fig, name, self.out_dir)
        plt.close(fig)
        self.made += bool(paths)
        report_saved(name, what, paths)

    def all(self, figs: dict, what: str = "") -> None:
        for name, fig in figs.items():
            self(fig, name, what)


def _step(what: str, fn, *needs) -> None:
    """Run one part of the output. `needs` are the parts of the analysis it
    belongs to (it runs when any of them is on); a failure is reported and the
    run goes on."""
    if needs and not any(parts.on(n) for n in needs):
        return
    try:
        fn()
    except Exception as ex:
        print(f"   [warn] {what} skipped: {ex}")


def _what_is_missing(R) -> None:
    """A part that is asked for but has no data is said so once, in plain words."""
    exp = R["experiment"]
    has = {"cv": bool(exp.cvs), "impedance": bool(exp.spectra), "drt": not R["geis_df"].empty,
           "voltage": bool(exp.holds) or bool(exp.lsvs), "ocv": bool(exp.rests)}
    what = {"cv": "CV", "impedance": "impedance sweep", "drt": "impedance sweep under load",
            "voltage": "hold or sweep", "ocv": "open-circuit step"}
    for part, there in has.items():
        if parts.on(part) and not there:
            print(f"   [note] {parts.SHORT[part]}: this experiment has no {what[part]}, so there is nothing to analyse.")


def main() -> int:
    banner("EDRA · ELECTROLYSER DATA AND RELAXATION-TIME ANALYSIS")
    _install_style()
    for line in parts.describe():
        print(line)

    # 1. The data files, the procedure, the cell ----------------------
    print(f"\nLooking for data in:\n   {S.EXPERIMENT_FOLDER}")
    found = discover_files()
    print("\nFiles found:")
    report_files(found)
    if not found["mpt"]:
        print("\nStopping: no potentiostat files were found. Check EXPERIMENT_FOLDER in the settings.")
        return 1
    global PROCEDURE
    PROCEDURE = _read_procedure(found["mpt"])
    cell, why = cell_type(PROCEDURE)
    cfg = build_config(found, cell)
    if PROCEDURE is not None:
        PROCEDURE.area_cm2 = float(cfg.electrode_area_cm2)
    for note in getattr(S, "SETTINGS_NOTES", None) or []:      # options of an earlier version
        print(f"[note] settings: {note}")
    print(f"\nCell: {'half-cell (the potential is that of one electrode against the reference)' if cfg.is_halfcell else 'full cell (the potential is the cell voltage)'}"
          f"  [{why}]")

    out_dir = S.OUTPUT_FOLDER
    os.makedirs(out_dir, exist_ok=True)
    try:                                         # the per-spectrum figure at the area of the settings
        import edra_electrode_export
        edra_electrode_export.unrestyle_fig_loop()
    except Exception as ex:
        print(f"   [warn] the per-spectrum figure keeps its earlier look: {ex}")
    capture = _capture_figure_data(out_dir)
    _save_procedure(out_dir)

    # 2. Read and calculate -------------------------------------------
    banner("READING DATA AND CALCULATING")
    import ec_analysis
    gas = parts.on("fe") or parts.on("carbon") or parts.on("drt")     # the oscillation analysis needs the FE too
    try:
        R = ec_analysis.analyse(cfg, procedure=PROCEDURE, log_fn=print, gas=gas)
    except Exception as e:
        print("\nSomething went wrong while reading the data files.")
        print(f"   Reason: {e}")
        print("\nCommon causes:")
        print("   • a file is open in Excel: close it and try again")
        print("   • a data file is empty or in an unexpected format")
        return 1
    _what_is_missing(R)

    # 3. Figures and tables -------------------------------------------
    banner("FIGURES AND TABLES")
    if S.TIME_WINDOW_MINUTES:
        a, b = S.TIME_WINDOW_MINUTES
        print(f"Figures against time are cropped to minutes {a} to {b}.\n")
    save = Saver(out_dir)
    fmt = S.IMAGE_FORMAT if str(S.IMAGE_FORMAT).lower() != "both" else "png"
    import ec_figures
    import ec_tables

    # the electrochemistry: holds, spectra, sweeps
    names = ec_figures.figure_names(R)
    what = {n: w for n, _, w in names}
    figs = ec_figures.make_figures(R, cfg, names=names, wanted=lambda n: parts.figure_on(n) and save.wanted(n))
    for name, fig in figs.items():
        save(fig, name, what[name])
    _step("tables of the electrochemistry", lambda: ec_tables.write_tables(R, cfg, out_dir, print))

    # capacitance from the CV sets
    def _capacitance():
        import edra_dlc_cv
        save.all(edra_dlc_cv.make_figures(R["dlc_cv_df"]), "capacitance from the CV sets")
        edra_dlc_cv.write_tables(R["dlc_cv_df"], out_dir, print)
    _step("capacitance from the CVs", _capacitance, "cv")

    # per-spectrum fits: one arc with diffusion, then DRT and the circuit it seeds
    R_fit = ec_analysis.series_for_fits(R, cfg, print)
    word = R["level"]["word"]

    def _randles():
        import edra_eis_randles as eis
        save.all(eis.make_eis_figures(R_fit, cfg), "one-arc circuit with diffusion")
        eis.write_eis_table(R_fit, cfg, os.path.join(out_dir, "502_EIS_randles_table.txt"))
    if not R["geis_df"].empty:
        _step("one-arc circuit fits", _randles, "impedance")

    def _drt():
        import edra_eis_drt as drt
        save.all(drt.make_drt_figures(R_fit, cfg), "DRT and multi-arc circuit")
        drt.write_drt_table(R_fit, cfg, os.path.join(out_dir, "604_EIS_DRT_ECM_table.txt"))
        if R_fit is not R:                       # the fits belong to the run, not to the selection
            for k in ("eis_drt_df", "eis_drt_list", "eis_drt_scans", "eis_cred_bands", "eis_kk_df"):
                if k in R_fit:
                    R[k] = R_fit[k]
        R["eis_drt_loops"] = R_fit.get("geis_loops")          # the spectra these results describe
        for p in drt.write_drt_spectra(R_fit, cfg, os.path.join(out_dir, f"603_EIS_DRT_spectra_per_{word}.txt")):
            if p:
                print(f"   [done] DRT spectra -> {os.path.basename(p)}")
    if not R["geis_df"].empty:
        _step("DRT and multi-arc circuit", _drt, "drt")

    # the two electrodes apart, when a reference electrode was recorded
    def _three_electrode():
        import edra_three_electrode as t3e
        frames = R.get("mpt_data") or {}
        if parts.on("impedance"):
            t3e.analyse(frames, out_dir, t0=R.get("ecl_start"), image_format=fmt, image_dpi=S.IMAGE_DPI, log_fn=print)
        if getattr(S, "THREE_ELECTRODE_DRT", True) and frames and parts.on("drt"):
            t3e.run_electrode_drt(
                frames, out_dir, fe=R.get("fe_cp"), t0=R.get("ecl_start"), geis_df=R.get("geis_df"),
                which=tuple(getattr(S, "THREE_ELECTRODE_WHICH", ("we", "ce"))),
                f_max_hz=getattr(S, "THREE_ELECTRODE_FMAX_HZ", None),
                f_min_hz=getattr(S, "THREE_ELECTRODE_FMIN_HZ", None),
                spectrum_figures=getattr(S, "THREE_ELECTRODE_SPECTRUM_FIGURES", 6),
                current_mA=getattr(S, "THREE_ELECTRODE_CURRENT", "hold"),
                acfg=cfg, image_format=fmt, image_dpi=S.IMAGE_DPI, log_fn=print)
    if not cfg.is_halfcell and not R["geis_df"].empty:
        _step("three-electrode analysis", _three_electrode, "impedance", "drt")

    # how the DRT is made (supplementary figures)
    def _si():
        import edra_si_figures
        edra_si_figures.make_si_figures(R, cfg, out_dir, image_format=fmt, image_dpi=S.IMAGE_DPI, log_fn=print)
    if getattr(S, "SI_FIGURES", True) and not R["geis_df"].empty:
        _step("supplementary DRT figures", _si, "drt")

    # a series of spectra at one level, followed over time
    def _series():
        import edra_hold_windows
        edra_hold_windows.make_hold_window_figures(R, cfg, out_dir, lambda fig, name: save(fig, name, "a window of the series"), print)
    if not R["geis_df"].empty and (R["geis_df"]["n_cycles"] > 1).any():
        _step("series of spectra over time", _series, "drt")

    # the other instruments against time
    for name, fn_name, args, part, text in STREAM_FIGURES:
        if not parts.on(part) or not save.wanted(name):
            continue
        try:
            fig = getattr(ca, fn_name)(*args(R, cfg))
        except Exception as ex:
            print(f"   [warn] figure {name} could not be drawn: {ex}")
            continue
        save(fig, name, text)

    # gas products
    def _fe():
        ec_tables.write_fe_table(R, cfg, out_dir, print)
        ec_tables.write_fe_levels(R, cfg, out_dir, print)
        gnames = ec_figures.gas_figure_names(R)
        gwhat = {n: w for n, _, w in gnames}
        for name, fig in ec_figures.make_figures(R, cfg, names=gnames, wanted=save.wanted).items():
            save(fig, name, gwhat[name])
    _step("Faradaic-efficiency tables and figures", _fe, "fe")

    def _carbon():
        import edra_crossover_figures
        edra_crossover_figures.make_figures(R, cfg, out_dir, lambda fig, name: save(fig, name, "where the CO2 goes"), print)
    _step("CO2 loss and carbon balance", _carbon, "carbon")

    # raw voltage and current, and the per-electrode exports
    def _exports():
        import edra_electrode_export
        edra_electrode_export.run_all(R=R, out_dir=out_dir, t0=R.get("ecl_start"),
                                     area_cm2=cfg.electrode_area_cm2, log_fn=print)
    if getattr(S, "ELECTRODE_EXPORT", True):
        _step("voltage, current and per-electrode exports", _exports)

    # 4. Workbooks, video, the plotted data ----------------------------
    write_workbooks(R, cfg, out_dir, found["mpt"])
    if cfg.is_halfcell and getattr(S, "HALFCELL_WORKBOOK", True):
        try:
            import populate_halfcell
            wdir = os.path.join(out_dir, "workbooks")
            os.makedirs(wdir, exist_ok=True)
            populate_halfcell.populate_from_settings(found, os.path.join(wdir, f"{experiment_name()}_HalfCell.xlsx"),
                                                     log_fn=print)
        except Exception as e:
            print(f"   [warn] half-cell workbook not written: {e}")
    _spectra_video(found["mpt"], out_dir, cfg.electrode_area_cm2)
    if capture is not None:
        try:
            capture.stop_and_write(out_dir, log_fn=print)
        except Exception as ex:
            print(f"   [warn] figure-data capture could not be written: {ex}")

    banner("DONE")
    print(f"   Figures saved : {save.made} (others are saved by the modules that make them)")
    try:
        import house_style
        n_extra = len(house_style.extras_not_drawn())
        if n_extra:
            print(f"   Not drawn     : {n_extra} extra figure(s), which repeat what a main figure shows or show one "
                  "spectrum each (FIGURE_SET: main). The Detailed analysis draws them; their data are in figure_data/.")
    except Exception:
        pass
    print(f"   Location      : {os.path.abspath(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
