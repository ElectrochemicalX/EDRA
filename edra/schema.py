"""How the options in config/*.yaml are grouped, and which have fixed choices.

The option NAMES are the ones the analysis engine reads (e.g.
ELECTRODE_AREA_CM2), so any option can be traced straight to the code. Names
of earlier versions that were renamed or dropped are listed in config.py
(RENAMED, RETIRED); a settings file that still uses them loads.
"""
from __future__ import annotations

import re

# Section id -> title, short description shown in the app, and the options it
# holds (exact names, or a regex when written as "re:...").
SECTIONS: dict[str, dict] = {
    "files": {
        "title": "1. Data files",
        "help": "Where the experiment's data is. Usually only the folder is needed; "
                "individual files are found automatically.",
        "keys": ["EXPERIMENT_FOLDER", "ADM_FILE", "MFC_FILE", "COND_FILE",
                 "PH_FILE", "GC_FILE", "EC_FOLDER", "MPT_FILES", "POTENTIOSTAT", "NOVA_FOLDER"],
    },
    "experiment": {
        "title": "2. Experiment setup",
        "help": "The cell, and which parts of the analysis to make.",
        "keys": ["ELECTRODE_AREA_CM2", "TEMPERATURE_C", "CATALYST", "SCAN_RATES",
                 "CELL", "ANALYSE"],
    },
    "gc_fe": {
        "title": "3. GC calibration and Faradaic efficiency",
        "help": "GC calibration slopes, outlet-flow baseline and FE options.",
        "keys": ["re:^GC_CALIBRATION", "re:^GC_SLOPE", "FE_MAX_CURRENT_GAP_MIN", "re:^ADM_(?!FILE)",
                 "re:^CO2_", "FE_CURRENT_BIN_MA_CM2", "re:^QC_", "MOLAR_VOLUME_L_MOL",
                 "re:^OUTLET_", "MFC_REF_TEMP_C", "MFC_GAS_FACTOR", "re:^ANOLYTE_",
                 "GC_DELAY_MIN", "re:^U_", "LIQUID_PRODUCTS"],
    },
    "figures": {
        "title": "4. Figures and output",
        "help": "Which figures to make and how to save them.",
        "keys": ["OUTPUT_FOLDER", "WORKBOOKS", "ONLY_FIGURES", "SKIP_FIGURES",
                 "SKIP_FIGURE_PREFIXES", "SI_FIGURES", "TIME_WINDOW_MINUTES",
                 "FIGURE_SET", "IMAGE_FORMAT", "IMAGE_DPI", "PUBLICATION_STYLE", "STRIP_TITLES",
                 "PUBLICATION_COLORS", "re:^CAPTURE_"],
    },
    "dlc": {
        "title": "5. Double-layer capacitance (CV)",
        "help": "How DLC is extracted from the CVA scans.",
        "keys": ["re:^DLC_"],
    },
    "eis_randles": {
        "title": "6. EIS: Randles fit and Lin-KK",
        "help": "Modified Randles + Warburg fit and Kramers-Kronig validation.",
        "keys": ["re:^EIS_LINKK_", "EIS_WARBURG_DELTA_AICC"],
    },
    "drt_ecm": {
        "title": "7. EIS: DRT and multi-arc ECM",
        "help": "Built-in DRT inversion, peak detection and equivalent-circuit fit.",
        "keys": ["re:^EIS_DRT_(?!PYDRT_|BACKEND)", "re:^EIS_ECM_", "FIT_CACHE", "FIT_CACHE_MAX_MB"],
    },
    "pydrt": {
        "title": "8. EIS: pyDRTtools engine",
        "help": "pyDRTtools backend, KK scores and Bayesian extras.",
        "keys": ["EIS_DRT_BACKEND", "re:^EIS_DRT_PYDRT_"],
    },
    "process_labels": {
        "title": "9. EIS: unit of the resistances",
        "help": "Resistances per electrode area (Ω cm²) next to Ω. No peak and no frequency window is given "
                "the name of a process; the windows themselves are OSC_FIXED_BANDS in section 11.",
        "keys": ["EIS_REPORT_ASR"],
    },
    "geis_ramp": {
        "title": "10. Holds, spectra and series",
        "help": "What counts as a hold, sweeps and Tafel fit, outlier cleaning of the spectra, "
                "which spectra of a long series get their own figure, and the limits of the one-arc fit.",
        "keys": ["re:^HOLD_", "REST_J_MA_CM2", "re:^LSV_", "re:^TAFEL_", "SERIES_SPECTRA",
                 "EIS_REMOVE_OUTLIERS", "EIS_OUTLIER_K", "re:^CPE_", "ARC_EDGE_DECADES"],
    },
    "oscillation": {
        "title": "11. Oscillation analysis",
        "help": "Links the oscillation of the FE to the DRT (figures 701 to 753), and sets the frequency windows "
                "the resistances are read in.",
        "keys": ["re:^OSC_(?!ANIM|FFMPEG)"],
    },
    "animation": {
        "title": "12. Animation (video)",
        "help": "Two optional videos: the DRT over time, and the measured impedance spectra over time. "
                "Off unless needed.",
        "keys": ["re:^OSC_ANIM", "re:^EIS_ANIM", "OSC_FFMPEG_PATH"],
    },
    "three_electrode": {
        "title": "13. Three-electrode analysis",
        "help": "Per-electrode DRT when a reference electrode is wired.",
        "keys": ["re:^THREE_ELECTRODE_"],
    },
    "export": {
        "title": "14. Electrode export",
        "help": "Text/CSV exports and per-electrode figures.",
        "keys": ["re:^EXPORT_", "ELECTRODE_EXPORT"],
    },
    "halfcell": {
        "title": "15. Half-cell",
        "help": "Electrode area, reference electrode, pH, iR correction and the half-cell workbook. "
                "Used when the cell is a half-cell.",
        "keys": ["re:^HALFCELL_"],
    },
}

# Options with a fixed set of allowed values (shown as drop-downs; anything
# else is rejected when the settings are checked).
CHOICES: dict[str, list] = {
    "CATALYST": ["Ag", "Cu"],
    "CELL": ["auto", "full", "half"],
    "POTENTIOSTAT": ["auto", "eclab", "nova"],
    "HALFCELL_REF_ELECTRODE": ["Ag/AgCl_sat", "Ag/AgCl_3.5M", "Ag/AgCl_3M", "Ag/AgCl_1M",
                               "SCE", "Hg/HgO_1M", "Hg/HgO_0.1M", "MSE", "SHE", "RHE"],
    "HALFCELL_POTENTIAL_SCALE": ["RHE", "SHE", "ref"],
    "SERIES_SPECTRA": ["load", "rest", "all"],
    "IMAGE_FORMAT": ["png", "pdf", "both"],
    "FIGURE_SET": ["main", "all"],
    "DLC_CV_EVAL_MODE": ["common_midpoint", "cycle_midpoint", "non_faradaic"],
    "EIS_DRT_BACKEND": ["pydrttools", "builtin"],
    "EIS_DRT_PYDRT_CV": ["GCV", "mGCV", "rGCV", "LC", "re-im", "kf", "custom"],
    "EIS_DRT_PYDRT_INDUCT": ["discard", "without", "fit"],
    "EIS_DRT_PYDRT_LAMBDA_SEARCH": ["pydrttools", "exact"],
    "EIS_DRT_PYDRT_SHAPE_CONTROL": ["FWHM Coefficient", "Shape Factor"],
    "EIS_DRT_PYDRT_PEAK_METHOD": ["separate", "combine"],
    "OSC_ANIM_STYLE": ["deck", "classic"],
    "OSC_ANIM_THEME": ["light", "dark"],
    "EXPORT_PANEL_GROUP_BY": ["current", "file"],
    "EXPORT_VI_TEXT_SEGMENT": ["hold", "sweep", "both"],
    "EXPORT_EIS_LOOPS_FITTER": ["pipeline", "local", "auto"],
    "ADM_FILTER_MODE": ["median", "fixed"],
    "OUTLET_FLOW_BASIS": ["dry", "wet"],
    "ANOLYTE_TYPE": ["KHCO3", "KOH", "none"],
}

# Options the app shows up front (the rest sit under "advanced").
ESSENTIAL = {
    "EXPERIMENT_FOLDER", "ELECTRODE_AREA_CM2", "TEMPERATURE_C", "CATALYST",
    "SCAN_RATES", "GC_SLOPE_CO", "GC_SLOPE_H2", "GC_SLOPE_CH4", "GC_SLOPE_C2H4",
    "GC_SLOPE_CO2", "GC_SLOPE_IS_PERCENT",
    "FIGURE_SET", "IMAGE_FORMAT", "IMAGE_DPI", "TIME_WINDOW_MINUTES", "WORKBOOKS", "FE_MAX_CURRENT_GAP_MIN",
    "ADM_BASELINE_START_MIN", "ADM_BASELINE_END_MIN", "ADM_FILTER_MODE",
    "ADM_FILTER_HALF_WIDTH_SCCM", "OSC_ANIMATION", "EIS_ANIMATION", "CELL", "ANALYSE",
    "HALFCELL_AREA_CM2", "HALFCELL_REF_ELECTRODE", "HALFCELL_REF_POTENTIAL_V",
    "HALFCELL_PH", "HALFCELL_POTENTIAL_SCALE", "HALFCELL_RU_SOURCE",
    "HALFCELL_IR_APPLIED_FRACTION", "HALFCELL_IR_CORRECT_FRACTION", "HALFCELL_WORKBOOK",
    "QC_MIN_FLOW_SCCM", "QC_MAX_FE_TOTAL", "QC_SETTLE_MIN", "QC_EXCLUDE",
    "MOLAR_VOLUME_L_MOL", "OUTLET_FLOW_BASIS", "MFC_REF_TEMP_C",
    "ANOLYTE_TYPE", "ANOLYTE_CONC_M", "ANOLYTE_VOLUME_ML",
    "GC_DELAY_MIN", "U_FLOW_METER_PCT", "U_GC_CALIBRATION_PCT", "U_CURRENT_PCT",
    "GC_CALIBRATION",
}

# Plain-language labels for the common options (the option name is still
# shown in the help text, so it can be found in the YAML file and the code).
LABELS: dict[str, str] = {
    "ELECTRODE_AREA_CM2": "Electrode area (cm²)",
    "TEMPERATURE_C": "Temperature (°C)",
    "CATALYST": "Cathode catalyst",
    "SCAN_RATES": "CV scan rates (mV/s), for files that do not record them",
    "CELL": "Cell (auto: from the procedure; full cell; half-cell)",
    "ANALYSE": "What to analyse (all, or only some parts: a custom run)",
    "POTENTIOSTAT": "Potentiostat software (auto, EC-Lab or NOVA)",
    "NOVA_FOLDER": "Folder of the NOVA text files (blank = found automatically)",
    "GC_CALIBRATION": "GC calibration",
    "GC_SLOPE_CO": "GC slope: CO",
    "GC_SLOPE_H2": "GC slope: H₂",
    "GC_SLOPE_CH4": "GC slope: CH₄ (Cu only)",
    "GC_SLOPE_C2H4": "GC slope: C₂H₄ (Cu only)",
    "GC_SLOPE_CO2": "GC slope: CO₂",
    "GC_SLOPE_IS_PERCENT": "GC slopes give percent",
    "FE_MAX_CURRENT_GAP_MIN": "Max. gap to a current reading (min)",
    "ADM_BASELINE_START_MIN": "Flow baseline opens (min before GC)",
    "ADM_BASELINE_END_MIN": "Flow baseline closes (min before GC)",
    "ADM_FILTER_MODE": "Flow filter type",
    "ADM_FILTER_HALF_WIDTH_SCCM": "Flow filter: ± around window median (sccm)",
    "ADM_FILTER_LOW": "Flow filter (fixed): lowest accepted (sccm)",
    "ADM_FILTER_HIGH": "Flow filter (fixed): highest accepted (sccm)",
    "IMAGE_FORMAT": "Image format",
    "FIGURE_SET": "Figures to draw (main = each piece of information once; all = also the extras)",
    "IMAGE_DPI": "Image resolution (dpi)",
    "TIME_WINDOW_MINUTES": "Time window for time plots (min)",
    "OSC_ANIMATION": "Make the DRT video (slow)",
    "EIS_ANIMATION": "Make the video of the measured impedance spectra",
    "EIS_ANIM_TRAIL": "Spectra video: earlier spectra kept in grey",
    "WORKBOOKS": "Write the Excel workbooks",
    "QC_MIN_FLOW_SCCM": "Flag: outlet flow below (sccm)",
    "QC_MAX_FE_TOTAL": "Flag: total FE above (%)",
    "QC_SETTLE_MIN": "Flag: within this long after a current step (min)",
    "QC_STEP_REL": "Current step = jump larger than (fraction)",
    "QC_MAX_I_AGE_MIN": "Flag: current sample further away than (min)",
    "QC_EXCLUDE": "Exclude flagged points from FE",
    "MOLAR_VOLUME_L_MOL": "Gas molar volume at the outlet flow meter (L/mol)",
    "OUTLET_FLOW_SINGLE_SCCM": "Outlet flow when no file was saved: one value for the whole run (sccm)",
    "OUTLET_FLOW_BASIS": "Gas at the outlet flow meter is",
    "OUTLET_WATER_TEMP_C": "If wet: saturated with water at (°C)",
    "MFC_REF_TEMP_C": "MFC 'sccm' reference temperature (°C)",
    "MFC_GAS_FACTOR": "MFC gas correction factor (1 = calibrated for CO₂)",
    "QC_CLOSURE_TOL_PCT": "Flag: GC fractions sum outside 100 ± (%)",
    "ANOLYTE_TYPE": "Anolyte",
    "ANOLYTE_CONC_M": "Anolyte concentration (mol/L)",
    "ANOLYTE_VOLUME_ML": "Anolyte volume (mL)",
    "GC_DELAY_MIN": "Gas transit time from cell to GC (min)",
    "U_FLOW_METER_PCT": "Uncertainty: outlet flow meter (%)",
    "U_GC_CALIBRATION_PCT": "Uncertainty: GC calibration slope (%)",
    "U_CURRENT_PCT": "Uncertainty: current (%)",
    "QC_EXCLUDE_POINTS": "GC points excluded by hand",
    "QC_AVERAGE_POINTS": "GC points counted in, or left out of, the averages by hand",
    "LIQUID_PRODUCTS": "Liquid products (NMR / HPLC)",
    "HALFCELL_AREA_CM2": "Half-cell electrode area (cm²; blank = same as above)",
    "HALFCELL_REF_ELECTRODE": "Reference electrode",
    "HALFCELL_REF_POTENTIAL_V": "Calibrated reference potential (V vs SHE, optional)",
    "HALFCELL_PH": "Catholyte pH",
    "HALFCELL_POTENTIAL_SCALE": "Report potentials vs",
    "HALFCELL_RU_SOURCE": "Ru for iR correction",
    "HALFCELL_IR_APPLIED_FRACTION": "iR already compensated live (0-1)",
    "HALFCELL_IR_CORRECT_FRACTION": "iR corrected here (0-1)",
    "HALFCELL_WORKBOOK": "Also write the half-cell Excel workbook",
}

# Options the app fills in itself for every run (each run gets its own
# results folder), so they are not shown as form fields.
MANAGED = {"OUTPUT_FOLDER", "MPT_FILES", "QC_EXCLUDE_POINTS", "QC_AVERAGE_POINTS", "GC_CALIBRATION_USED",
           "LIQUID_PRODUCTS"}

# Options the engine has always received as tuples (YAML has only lists).
TUPLE_KEYS = {"SKIP_FIGURE_PREFIXES", "THREE_ELECTRODE_WHICH", "EXPORT_ELECTRODES"}
TUPLE_ITEM_KEYS: set = set()              # lists whose items the engine reads as tuples (none at present)

# Options that say which spectra a step takes: a word (off, all, representative,
# first, last), a number or a list of numbers. YAML reads a bare `off` or `no` as
# false and `on` or `yes` as true, so a word typed without quotes arrives as a
# boolean; config.plain_selectors turns it back into the word that was meant.
SPECTRUM_SELECTORS = ("EIS_DRT_PYDRT_KK_LOOPS", "EIS_DRT_PYDRT_COMPARE_LOOPS", "EIS_DRT_PYDRT_CREDIBLE_LOOPS",
                      "EIS_DRT_PYDRT_CREDIBLE_HOLD_LOOPS", "EIS_DRT_PYDRT_PEAK_LOOPS",
                      "THREE_ELECTRODE_SPECTRUM_FIGURES", "EXPORT_ECM_LOOPS", "EXPORT_EIS_LOOPS_SELECT")

# Options holding a file or folder path (relative paths are read from the
# project folder).
PATH_KEYS = {"EXPERIMENT_FOLDER", "ADM_FILE", "MFC_FILE", "COND_FILE", "PH_FILE",
             "GC_FILE", "EC_FOLDER", "NOVA_FOLDER", "OUTPUT_FOLDER", "OSC_FFMPEG_PATH",
             "OSC_ANIM_FONT_DIR"}


def section_of(key: str) -> str | None:
    """Return the section id that holds `key`, or None."""
    for sec_id, sec in SECTIONS.items():
        for pat in sec["keys"]:
            if pat.startswith("re:"):
                if re.match(pat[3:], key):
                    return sec_id
            elif pat == key:
                return sec_id
    return None
