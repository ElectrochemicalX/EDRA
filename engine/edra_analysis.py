"""
edra_analysis.py
===============
Building blocks shared by the analysis: the configuration of a run
(AnalysisConfig), the readers of the instrument files (EC-Lab .mpt, outlet flow
meter, mass-flow controller, pH and conductivity meters, GC table), the
impedance primitives (high-frequency resistance, one-arc fit, arc apex), the
outlet-flow baseline, and the figures of the instrument streams against time
(GC sampling, FE, flow, pH, conductivity).

The analysis itself is in ec_analysis.py (one path for every procedure, on the
parts ec_experiment.py cuts the files into); engine/run.py runs it and saves
the figures and tables. All file paths and parameters are passed in.
"""
from __future__ import annotations
import os, re
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import openpyxl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")


# ═════════════════════════════════════════════════════════════════
#  GLOBAL PLOT STYLE
# ═════════════════════════════════════════════════════════════════
plt.rcParams.update({
    "figure.dpi": 110, "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "axes.linewidth": 1.1,
    "lines.linewidth": 1.6, "legend.fontsize": 8, "legend.framealpha": 0.85,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})

C = dict(CO="#E63946", H2="#457B9D", TOT="#2D6A4F", EWE="#6A0572",
         J="#1D3557", PH="#F4A261", COND="#2A9D8F", MFC="#264653", OCV="#8338EC",
         GC="#FF6B35", CH4="#2A9D8F", C2H4="#E9C46A")


# Reference electrode potentials vs SHE at 25 C (V). Keys are matched without
# regard to case, spaces or underscores. HALFCELL_REF_POTENTIAL_V overrides the
# table (recommended: measure your reference against an RHE and use that number).
REF_POTENTIALS_SHE = {
    "rhe": None,                       # already RHE -> no conversion
    "she": 0.000, "nhe": 0.000,
    "ag/agcl_sat": 0.197, "ag/agcl_saturated": 0.197, "ag/agcl_satkcl": 0.197,
    "ag/agcl_3.5m": 0.205, "ag/agcl_3m": 0.210, "ag/agcl_3mkcl": 0.210,
    "ag/agcl_1m": 0.235,
    "ag/agcl": 0.197,                  # bare name -> saturated KCl
    "sce": 0.241, "sce_sat": 0.241,
    "hg/hgo_1m": 0.098, "hg/hgo_1mkoh": 0.098, "hg/hgo_0.1m": 0.165,
    "hg/hgo": 0.098,
    "hg/hg2so4_sat": 0.640, "mse": 0.640,
}


# ═════════════════════════════════════════════════════════════════
#  CONFIGURATION DATACLASS
# ═════════════════════════════════════════════════════════════════
@dataclass
class AnalysisConfig:
    # Files (all optional; analyses skip plots that need missing files)
    adm_path:    Optional[str] = None
    mfc_path:    Optional[str] = None
    cond_path:   Optional[str] = None
    ph_path:     Optional[str] = None
    gc_path:     Optional[str] = None
    mpt_files:   list[str]     = field(default_factory=list)

    # GC calibration
    gc_slope_co: float = 5_417_323.9250
    gc_slope_h2: float = 35_944.8598
    # Hydrocarbon channels (Cu catalyst only; unused and unread for Ag).
    gc_slope_ch4:  float = 124_816_716.3
    gc_slope_c2h4: float = 227_913_681.0
    # If True, slopes are area/% concentration → divide by 100 to get fraction.
    # If False, slopes give mole fraction directly (area/fraction).
    slope_is_percent: bool = True

    # Cathode catalyst. "Ag" (default) -> FE balance is CO + H2 only.
    # "Cu" -> FE balance also includes CH4 and C2H4 (via gc_slope_ch4/gc_slope_c2h4).
    catalyst: str = "Ag"

    # Electrochem
    electrode_area_cm2: float = 5.0
    n_elec:        int   = 2           # electrons per CO2->CO or 2H+->H2 (both 2 e-)
    n_elec_ch4:    int   = 8           # CO2 + 8H+ + 8e- -> CH4 + 2H2O
    n_elec_c2h4:   int   = 12          # 2CO2 + 12H+ + 12e- -> C2H4 + 4H2O
    F:             float = 96485.0
    molar_vol:     float = 24.2        # L at the outlet meter per mol of dry gas
                                       # (run.py sets it from MOLAR_VOLUME_L_MOL)
    scan_rates:    list[int] = field(default_factory=lambda: [10, 20, 50, 100, 200, 500])
    # Subset of `scan_rates` to INCLUDE in the DLC linear fit.
    #   None  → use every scan rate in `scan_rates` (original behaviour).
    #   list  → use only these scan rates for the ΔI/2-vs-ν fit, e.g. [20, 50, 100].
    #           Values must be a subset of `scan_rates`; any not found there are
    #           ignored with a warning. Excluded rates are dropped from the fit
    #           and do not appear in the DLC fit-panel scatter.
    dlc_scan_rates: Optional[list[int]] = None
    temperature_C: float = 25.0   # Operating temperature in °C

    # DLC extraction potential.
    #   None  → auto: use midpoint of the common overlapping CV window across
    #           all in-loop CVAs (cancels EC-Lab window walking between loops).
    #   float → fixed E (V). If a loop's CV window does not contain this value,
    #           that loop's DLC is set to NaN (NO silent midpoint fallback).
    dlc_e_eval_V:  Optional[float] = None

    # ADM stable-baseline window
    adm_pre_start_min: float = 12.0
    adm_pre_end_min:   float = 1
    adm_lo:            float = 1
    adm_hi:            float = 21
    # How readings in the baseline window are screened before taking the median:
    #   "fixed"  -> keep readings inside [adm_lo, adm_hi] sccm
    #   "median" -> keep readings within +/- adm_half_width of the window's own
    #               median (removes spikes; the band follows the flow)
    adm_filter_mode:   str   = "fixed"
    adm_half_width:    float = 10.0

    # A GC point's current is normally looked up within [-15, +5] min of its
    # injection time (see current_at_gc_time). If nothing falls in that
    # window, the single nearest EC sample is reused only if it's within this
    # many minutes -- otherwise there's no real current data for that GC
    # point (e.g. the technique tripped/ended early but GC/ADM logging kept
    # going) and its FE is left NaN rather than computed from a stale current.
    fe_max_current_gap_min: float = 20.0

    # ── the cell ──
    # "full": two electrodes, the recorded potential is the cell voltage.
    # "half": one electrode against a reference; potentials are put on the scale
    # below and corrected for the uncompensated resistance.
    cell: str = "full"
    ref_electrode: str = "Ag/AgCl_3M"
    ref_potential_V: Optional[float] = None      # vs SHE; overrides the table
    ph: float = 7.0
    scale: str = "RHE"                           # "RHE" | "SHE" | "ref"
    ru_source: object = "nearest"                # "nearest" | "median" | a number (ohm)
    ir_applied_fraction: float = 0.0             # compensated live by the instrument
    ir_correct_fraction: float = 1.0             # corrected here, of the remainder

    # ── holds and spectra ──
    hold_min_s: float = 30.0                     # a shorter stretch is not a hold
    hold_transient_s: float = 30.0               # left out of the average of a hold
    rest_j_mA_cm2: float = 0.05                  # below this |j| a part is at rest
    series_spectra: str = "load"                 # spectra followed over time: "load" | "rest" | "all"
    eis_fmax_hz: Optional[float] = None          # points above this frequency are dropped
    remove_eis_outliers: bool = False
    eis_outlier_k: float = 6.0
    cpe_rmse_max: float = 0.15                   # acceptance of the one-arc (CPE) fit
    cpe_rct_span_mult: float = 10.0
    cpe_alpha_max: float = 0.999
    arc_edge_decades: float = 0.5
    hold_drt_select: object = None               # which repeats of a level get a per-spectrum figure
    hold_drt_stride: int = 10
    hold_drt_period_h: Optional[float] = None
    hold_window_h: Optional[float] = None

    # ── linear sweeps ──
    lsv_onset_j_mA_cm2: tuple = (1.0, 10.0)
    tafel_j_range_mA_cm2: tuple = (0.05, 20.0)
    tafel_min_decades: float = 0.5

    # ── capacitance from voltammograms ──
    dlc_eval_mode: str = "cycle_midpoint"        # where the current is read (see edra_dlc_cv)
    dlc_window_mV: float = 5.0

    # ── output ──
    output_folder: str = "figures"
    image_format: str = "png"
    image_dpi: int = 200
    strip_titles: bool = False

    # ── derived ──
    @property
    def is_halfcell(self) -> bool:
        return str(self.cell).strip().lower().startswith("half")

    @property
    def area_cm2(self) -> float:
        return float(self.electrode_area_cm2)

    def nernst(self) -> float:
        return 0.05916 * (self.temperature_C + 273.15) / 298.15

    def ref_offset_V(self) -> float:
        """What is added to a recorded potential to put it on the chosen scale.
        A full cell records the cell voltage: nothing is added."""
        sc = str(self.scale).strip().lower()
        if not self.is_halfcell or sc in ("ref", "reference", "none"):
            return 0.0
        key = re.sub(r"[\s_]+", "", str(self.ref_electrode).lower())
        if self.ref_potential_V is not None:
            e_ref = float(self.ref_potential_V)
        else:
            match = [v for k, v in REF_POTENTIALS_SHE.items() if re.sub(r"[\s_]+", "", k) == key]
            if not match:
                raise ValueError(f"Unknown reference electrode '{self.ref_electrode}'. Use one of "
                                 f"{sorted(REF_POTENTIALS_SHE)} or set HALFCELL_REF_POTENTIAL_V.")
            e_ref = match[0]
        if e_ref is None:                                  # recorded against RHE already
            return -self.nernst() * self.ph if sc == "she" else 0.0
        return e_ref if sc == "she" else e_ref + self.nernst() * self.ph

    def scale_label(self) -> str:
        """The potential axis in words: 'V vs RHE', or the cell voltage of a full cell."""
        if not self.is_halfcell:
            return "V"
        sc = str(self.scale).strip().lower()
        if sc in ("ref", "reference", "none"):
            return f"V vs {self.ref_electrode}"
        return f"V vs {self.scale.upper()}"

    @property
    def ir_factor(self) -> float:
        """Share of I·Ru taken off a potential here: all of it in a full cell;
        in a half-cell what the instrument did not already compensate."""
        if not self.is_halfcell:
            return 1.0
        return (1.0 - float(self.ir_applied_fraction)) * float(self.ir_correct_fraction)


# ═════════════════════════════════════════════════════════════════
#  EC-LAB .MPT PARSING UTILITIES
# ═════════════════════════════════════════════════════════════════
def mpt_load(path: str, ecl_start: datetime) -> pd.DataFrame:
    """Load EC-Lab .mpt; return DataFrame with 'datetime' column."""
    with open(path, "r", encoding="latin1") as fh:
        lines = fh.readlines()
    nb = int(next(l for l in lines if l.startswith("Nb header lines")).split(":")[1])
    df = pd.read_csv(path, sep="\t", skiprows=nb - 1, encoding="latin1", low_memory=False)
    if "time/s" in df.columns:
        df["datetime"] = pd.to_datetime(
            [ecl_start + timedelta(seconds=float(s)) for s in df["time/s"]])
    return df


def mpt_start_time(path: str) -> datetime:
    with open(path, "r", encoding="latin1") as fh:
        for line in fh:
            if line.startswith("Acquisition started on"):
                ts = line.split(":", 1)[1].strip()
                return datetime.strptime(ts[:19], "%m/%d/%Y %H:%M:%S")
    return datetime(2000, 1, 1)


def mpt_technique_start(path: str) -> datetime:
    with open(path, "r", encoding="latin1") as fh:
        for line in fh:
            if line.startswith("Technique started on"):
                ts = line.split(":", 1)[1].strip()
                return datetime.strptime(ts[:19], "%m/%d/%Y %H:%M:%S")
    return mpt_start_time(path)


def mpt_loop_boundaries(path: str) -> list[tuple[int, int, int]]:
    """Parse 'Loop N from point number X to Y' lines from header.
    Returns list of (loop_idx, start_pt, end_pt). end_pt is INCLUSIVE."""
    with open(path, "r", encoding="latin1") as fh:
        lines = fh.readlines()
    nb = int(next(l for l in lines if l.startswith("Nb header lines")).split(":")[1])
    out = []
    for line in lines[:nb]:
        m = re.match(r'\s*Loop (\d+) from point number (\d+) to (\d+)', line)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return out


def mpt_technique(path: str) -> str:
    with open(path, "r", encoding="latin1") as fh:
        for i, line in enumerate(fh):
            if i == 3:
                return line.strip()
    return "?"


# ═════════════════════════════════════════════════════════════════
#  WHAT A FILE HOLDS, FROM ITS TECHNIQUE AND ITS NAME
# ═════════════════════════════════════════════════════════════════
# Technique titles as EC-Lab writes them on line 4 of the .mpt header, used
# when the file name carries no technique token (e.g. a renamed file).
_HEADER_TECHNIQUES = (("potentio electrochemical impedance", "PEIS"),
                      ("galvano electrochemical impedance", "GEIS"),
                      ("cyclic voltammetry", "CVA"),
                      ("linear sweep voltammetry", "LSV"),
                      ("chronoamperometry", "CA"),
                      ("chronopotentiometry", "CP"),
                      ("open circuit voltage", "OCV"))


def classify_mpt_file(path: str) -> str:
    """Return one of: PEIS, GEIS, CVA, OCV, CP, LSV, CA, OTHER (file-name
    token first, then the technique line of the header)."""
    name = os.path.basename(path).upper()
    for tag in ("PEIS", "GEIS", "CVA", "OCV", "CP", "LSV", "CA"):
        if f"_{tag}_" in name or name.endswith(f"_{tag}.MPT"):
            return tag
    try:
        title = mpt_technique(path).lower()
    except Exception:
        return "OTHER"
    for text, tag in _HEADER_TECHNIQUES:
        if title.startswith(text):
            return tag
    return "OTHER"


def classify_mpt_role(path: str) -> tuple[str, int]:
    """Return (technique, step_number) where step_number is the digit after
    the experiment ID, e.g. '..._05_CP_...' → ('CP', 5)."""
    name = os.path.basename(path)
    m = re.search(r'_(\d{2})_(PEIS|GEIS|CVA|OCV|CP|LSV|CA|LOOP)_', name, flags=re.I)
    if m:
        return m.group(2).upper(), int(m.group(1))
    return classify_mpt_file(path), -1


# ═════════════════════════════════════════════════════════════════
#  ANCILLARY FILE LOADERS
# ═════════════════════════════════════════════════════════════════
def load_adm_or_mfc(path: str) -> pd.DataFrame:
    """Generic loader for ADM/MFC-style xlsx or CSV with LogTime/LogFlow columns.
    Also captures LogPressure if present."""
    if path.lower().endswith((".xlsx", ".xls")):
        wb = openpyxl.load_workbook(path, read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        hi = None
        for i, r in enumerate(rows):
            if r and any(c == "LogTime" for c in r if isinstance(c, str)):
                hi = i
                break
        if hi is None:
            raise ValueError(f"LogTime header not found in {path}")
        header = list(rows[hi])
        time_col = header.index("LogTime")
        flow_col = header.index("LogFlow")
        pres_col = header.index("LogPressure") if "LogPressure" in header else None
        data = []
        for r in rows[hi + 1:]:
            if r is None or len(r) <= max(time_col, flow_col):
                continue
            t, f = r[time_col], r[flow_col]
            if t is None or f is None:
                continue
            row = {"LogTime": t, "LogFlow": f}
            if pres_col is not None and len(r) > pres_col:
                row["LogPressure"] = r[pres_col]
            data.append(row)
        df = pd.DataFrame(data)
        df["LogTime"] = pd.to_datetime(df["LogTime"])
        df["LogFlow"] = pd.to_numeric(df["LogFlow"], errors="coerce")
        if "LogPressure" in df.columns:
            df["LogPressure"] = pd.to_numeric(df["LogPressure"], errors="coerce")
        return df.dropna(subset=["LogFlow"]).reset_index(drop=True)
    else:
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]

        # Normalise time column -> LogTime
        for tc in ("LogTime", "Time"):
            if tc in df.columns and "LogTime" not in df.columns:
                df = df.rename(columns={tc: "LogTime"})
                break
        df["LogTime"] = pd.to_datetime(df["LogTime"], errors="coerce")

        # Normalise flow column -> LogFlow
        for fc in ("LogFlow", "Vol_Flow", "Mass_Flow"):
            if fc in df.columns and "LogFlow" not in df.columns:
                df = df.rename(columns={fc: "LogFlow"})
                break

        # Normalise pressure column -> LogPressure
        for pc in ("LogPressure", "Vol_Pressure", "Pressure_", "Pressure"):
            if pc in df.columns and "LogPressure" not in df.columns:
                df = df.rename(columns={pc: "LogPressure"})
                break

        if "LogFlow" not in df.columns:
            raise ValueError(f"Could not find a flow column in {path}. "
                             f"Available: {df.columns.tolist()}")

        df["LogFlow"] = pd.to_numeric(df["LogFlow"], errors="coerce")
        if "LogPressure" in df.columns:
            df["LogPressure"] = pd.to_numeric(df["LogPressure"], errors="coerce")
        return df.dropna(subset=["LogFlow"]).reset_index(drop=True)


def load_mettler_csv(path: str, value_col: str) -> pd.DataFrame:
    """Load Mettler conductivity/pH CSV (utf-16 TSV)."""
    df = pd.read_csv(path, encoding="utf-16", sep="\t")[["Date/Time", "Result"]].copy()
    df.columns = ["datetime", value_col]
    for fmt in ("%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S",
                "%d/%m/%Y %I:%M %p", "%d/%m/%Y %H:%M"):
        try:
            df["datetime"] = pd.to_datetime(df["datetime"], format=fmt, errors="raise")
            break
        except Exception:
            continue
    else:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna().sort_values("datetime").reset_index(drop=True)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    return df.dropna()


def load_gc(path: str, slope_co: float, slope_h2: float, slope_is_pct: bool,
            slope_ch4: float = None, slope_c2h4: float = None,
            catalyst: str = "Ag") -> pd.DataFrame:
    """Load GC CSV; compute concentrations and mole fractions.

    CH4/C2H4 (Ch1_CH4_Area / Ch1_C2H4_Area) are only converted to mole
    fractions when `catalyst` is "Cu" AND those columns are present in the
    export — an Ag run's FE balance stays CO/H2-only even if the raw GC
    method happens to carry the hydrocarbon channels.
    """
    df = pd.read_csv(path)
    df["Acquired_dt"] = pd.to_datetime(df["Acquired_dt"], errors="coerce", dayfirst=False)
    df = df.dropna(subset=["Acquired_dt"]).reset_index(drop=True)
    div = 100.0 if slope_is_pct else 1.0
    df["conc_CO_pct"] = df["Ch1_CO_Area"] / slope_co
    df["conc_H2_pct"] = df["Ch2_H2_Area"] / slope_h2
    df["y_CO"] = (df["conc_CO_pct"] / div).clip(lower=0)
    df["y_H2"] = (df["conc_H2_pct"] / div).clip(lower=0)
    if (str(catalyst).lower() == "cu" and slope_ch4 and slope_c2h4
            and "Ch1_CH4_Area" in df.columns and "Ch1_C2H4_Area" in df.columns):
        df["conc_CH4_pct"]  = df["Ch1_CH4_Area"]  / slope_ch4
        df["conc_C2H4_pct"] = df["Ch1_C2H4_Area"] / slope_c2h4
        df["y_CH4"]  = (df["conc_CH4_pct"]  / div).clip(lower=0)
        df["y_C2H4"] = (df["conc_C2H4_pct"] / div).clip(lower=0)
    return df


# ═════════════════════════════════════════════════════════════════
#  ANALYSIS PRIMITIVES
# ═════════════════════════════════════════════════════════════════
def hfr_from_eis(df_eis: pd.DataFrame) -> float:
    """Re(Z) at first −Im(Z) zero-crossing (high→low freq direction)."""
    if "freq/Hz" not in df_eis.columns:
        return np.nan
    order = np.argsort(df_eis["freq/Hz"].values)[::-1]
    re_s = df_eis["Re(Z)/Ohm"].values[order]
    im_s = df_eis["-Im(Z)/Ohm"].values[order]
    for i in range(len(im_s) - 1):
        if im_s[i] * im_s[i + 1] <= 0:
            frac = abs(im_s[i]) / (abs(im_s[i]) + abs(im_s[i + 1]) + 1e-20)
            return re_s[i] + frac * (re_s[i + 1] - re_s[i])
    return re_s[np.argmin(np.abs(im_s[:len(im_s) // 2]))]


def cpe_fit_from_eis(df_eis: pd.DataFrame, area: float) -> dict:
    """
    Constant-phase-element (CPE) fit of the EIS double-layer arc, following
    the methodology of Mygind, Rost & Escudero-Escribano, ACS Energy Lett.
    2026, 11, 2508 (eqs 3-4).

    The paper models the non-ideal interfacial capacitance with a CPE:

        Z_CPE(w) = 1 / ( (j w)^alpha * Q )

    where alpha quantifies the deviation from ideal capacitive behaviour
    (alpha -> 1 is an ideal capacitor). A bare CPE produces a straight line
    in the Nyquist plane; a real electrode that also passes faradaic current
    shows a depressed semicircle, so the CPE is fitted in parallel with a
    charge-transfer resistance Rct, in series with the uncompensated
    solution resistance Ru (a CPE-Randles cell):

        Z(w) = Ru + Rct / ( 1 + (j w)^alpha * Rct * Q )

    The effective (true) capacitance is recovered from the fitted Q and
    alpha using the Brug relation:

        C_eff = Q^(1/alpha) * (1/Ru + 1/Rct)^((alpha - 1)/alpha)

    Interpretation
    --------------
    As the paper stresses, when alpha departs from unity the fitted Q is no
    longer a single physical capacitor but an effective parameter reflecting
    a distribution of interfacial time constants. Report alpha alongside the
    capacitance; values well below ~0.8 mean the number should be treated as
    an operational proxy, not an ECSA-grade C_dl. Under CO2RR operating bias
    the arc additionally mixes pseudocapacitance and faradaic relaxation.

    Returns dict with keys:
        cpe_Ru, cpe_Rct, cpe_Q, cpe_alpha,
        cpe_C_F, cpe_C_mF_cm2,
        cpe_rmse_frac (modulus-weighted fit residual),
        cpe_valid (bool)
    """
    nan_result = dict(
        cpe_Ru=np.nan, cpe_Rct=np.nan, cpe_Q=np.nan, cpe_alpha=np.nan,
        cpe_C_F=np.nan, cpe_C_mF_cm2=np.nan, cpe_rmse_frac=np.nan,
        cpe_valid=False,
    )

    required = {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"}
    if not required.issubset(df_eis.columns) or df_eis.empty:
        return nan_result

    try:
        from scipy.optimize import least_squares
    except Exception:
        # scipy not available - skip CPE fitting gracefully
        return nan_result

    freq     = df_eis["freq/Hz"].values
    re_z     = df_eis["Re(Z)/Ohm"].values
    im_z_neg = df_eis["-Im(Z)/Ohm"].values        # EC-Lab stores -Im(Z)
    Z_meas   = re_z + 1j * (-im_z_neg)             # reconstruct complex Z

    # Restrict to the capacitive arc (allow a small negative margin so the
    # high-frequency shoulder is included). Need a handful of points to fit.
    mask = im_z_neg > -0.05
    if mask.sum() < 5:
        return nan_result
    f  = freq[mask]
    Zc = Z_meas[mask]
    w  = 2.0 * np.pi * f

    def _model(p, w):
        Ru, Rct, logQ, alpha = p
        Q = 10.0 ** logQ
        return Ru + Rct / (1.0 + (1j * w) ** alpha * Rct * Q)

    def _resid(p, w, Zm):
        # Modulus (proportional) weighting so every frequency decade counts.
        r = (_model(p, w) - Zm) / np.abs(Zm)
        return np.concatenate([r.real, r.imag])

    # Initial guesses from the raw spectrum
    Ru0  = float(re_z.min())
    Rct0 = float(re_z.max() - Ru0)
    apex = int(np.argmax(im_z_neg))
    w_pk = 2.0 * np.pi * freq[apex]
    Q0   = 1.0 / (w_pk * Rct0) if Rct0 > 0 else 1e-3
    p0   = [max(Ru0, 1e-3), max(Rct0, 1e-3), np.log10(max(Q0, 1e-6)), 0.85]

    try:
        res = least_squares(
            _resid, p0, args=(w, Zc), method="trf",
            bounds=([0.0, 1e-4, -9.0, 0.30], [np.inf, np.inf, 3.0, 1.0]),
            max_nfev=20000,
        )
    except Exception:
        return nan_result

    Ru, Rct, logQ, alpha = res.x
    Q = 10.0 ** logQ

    # Brug effective capacitance
    if Ru > 0 and Rct > 0:
        C_eff = Q ** (1.0 / alpha) * ((1.0 / Ru) + (1.0 / Rct)) ** ((alpha - 1.0) / alpha)
    else:
        C_eff = np.nan

    # Root-mean-square modulus-weighted residual as a fit-quality figure
    rmse = float(np.sqrt(np.mean(_resid(res.x, w, Zc) ** 2)))

    return dict(
        cpe_Ru=float(Ru),
        cpe_Rct=float(Rct),
        cpe_Q=float(Q),
        cpe_alpha=float(alpha),
        cpe_C_F=float(C_eff),
        cpe_C_mF_cm2=float(C_eff / area * 1000.0) if np.isfinite(C_eff) else np.nan,
        cpe_rmse_frac=rmse,
        cpe_valid=bool(res.success and np.isfinite(C_eff)),
    )


def dlc_from_eis(df_eis: pd.DataFrame, area: float) -> dict:
    """
    Extract arc-equivalent capacitance from the apex of the EIS Nyquist
    semicircle.

    At the top of the charge-transfer arc, ω_peak = 1 / (R_f · C), where
    R_f is the arc resistance (semicircle diameter):

        C        = 1 / (ω_peak · R_f)         [F]
        C_arc    = C / area                   [F cm-²] → mF cm-²

    Interpretation
    --------------
    For a CO2RR electrode at operating bias, this is NOT a clean double-
    layer capacitance. The apex arc combines:
      • true interfacial C_dl,
      • pseudocapacitance from adsorbed intermediates (*CO, *COOH, ...),
      • faradaic relaxation of the reaction itself.

    Report this as an arc-equivalent capacitance at bias, not as ECSA-
    relevant C_dl. Use CVA in the non-faradaic window for the latter.

    R_f estimation
    --------------
    1. Restrict to the capacitive semicircle region: −Im(Z) > 0.
    2. Find the frequency at which −Im(Z) is maximum → f_peak, ω_peak.
    3. Estimate R_f from the two real-axis intercepts:
         R_hf  = high-freq intercept (≈ HFR, from hfr_from_eis)
         R_lf  = low-freq intercept (first Re(Z) point after the arc
                 returns to the real axis).
       Fallback if the arc does not fully close:
         R_f   = 2 · Im(Z)_apex   (ideal semicircle radius geometry).

    Returns dict with keys:
        f_peak_Hz, omega_peak, Re_Z_apex, Im_Z_apex,
        R_hf, R_lf, R_f,
        C_F, C_arc_mF_cm2, DLC_mF_cm2 (alias of C_arc_mF_cm2),
        capacitance_type, valid (bool)
    """
    nan_result = dict(
        f_peak_Hz=np.nan, omega_peak=np.nan,
        Re_Z_apex=np.nan, Im_Z_apex=np.nan,
        R_hf=np.nan, R_lf=np.nan, R_f=np.nan,
        C_F=np.nan,
        C_arc_mF_cm2=np.nan, DLC_mF_cm2=np.nan,
        capacitance_type="EIS_arc_equivalent_not_true_DLC",
        valid=False,
    )

    required = {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"}
    if not required.issubset(df_eis.columns) or df_eis.empty:
        return nan_result

    # Sort high → low frequency (standard EIS sweep direction)
    df = df_eis.sort_values("freq/Hz", ascending=False).reset_index(drop=True)
    freq = df["freq/Hz"].values
    re_z = df["Re(Z)/Ohm"].values
    im_z = df["-Im(Z)/Ohm"].values   # EC-Lab convention: positive = capacitive

    # -- 1. Restrict to capacitive arc (−Im(Z) > 0) ----------------
    cap_mask = im_z > 0
    if cap_mask.sum() < 3:
        return nan_result

    freq_cap = freq[cap_mask]
    re_cap   = re_z[cap_mask]
    im_cap   = im_z[cap_mask]

    # -- 2. Find apex: maximum −Im(Z) ------------------------------
    apex_idx   = np.argmax(im_cap)
    f_peak     = freq_cap[apex_idx]
    omega_peak = 2.0 * np.pi * f_peak
    Re_apex    = re_cap[apex_idx]
    Im_apex    = im_cap[apex_idx]

    # -- 3. R_hf: high-freq real-axis intercept (= HFR) ------------
    R_hf = hfr_from_eis(df_eis)

    # -- 4. R_lf: low-freq real-axis intercept ---------------------
    # The first point *after* the arc re-crosses zero (coming from low freq)
    post_cap_re = re_z[~cap_mask]
    # Keep only points that are on the low-frequency side of the apex
    # i.e. higher Re(Z) than Re_apex
    lf_candidates = post_cap_re[post_cap_re > Re_apex]
    if len(lf_candidates) > 0:
        R_lf = lf_candidates[0]
    else:
        # Fallback: perfect-semicircle geometry → R_lf = 2*Re_apex - R_hf
        R_lf = 2.0 * Re_apex - R_hf

    R_f = R_lf - R_hf
    if not np.isfinite(R_f) or R_f <= 0:
        # Secondary fallback: R_f = 2 * Im_apex (ideal semicircle radius)
        R_f = 2.0 * Im_apex
    if not np.isfinite(R_f) or R_f <= 0:
        return nan_result

    # -- 5. Capacitance ---------------------------------------------
    C_F          = 1.0 / (omega_peak * R_f)    # Farads
    C_arc_mF_cm2 = C_F / area * 1000.0         # mF cm-²

    return dict(
        f_peak_Hz=f_peak,
        omega_peak=omega_peak,
        Re_Z_apex=Re_apex,
        Im_Z_apex=Im_apex,
        R_hf=R_hf,
        R_lf=R_lf,
        R_f=R_f,
        C_F=C_F,
        C_arc_mF_cm2=C_arc_mF_cm2,
        DLC_mF_cm2=C_arc_mF_cm2,   # alias for backward-compat
        capacitance_type="EIS_arc_equivalent_not_true_DLC",
        valid=True,
    )


def adm_stable_flow_stats(t_gc: pd.Timestamp, adm_df: pd.DataFrame, cfg: AnalysisConfig):
    """(flow, standard deviation, number of readings) of the stable
    cathode-outlet baseline before a GC injection. The flow is the median of
    the readings kept by the filter (of all readings when none is kept); the
    standard deviation is that of the same readings (NaN for fewer than two)."""
    t_end = t_gc - pd.Timedelta(minutes=cfg.adm_pre_end_min)
    t_start = t_gc - pd.Timedelta(minutes=cfg.adm_pre_start_min)
    win = adm_df[(adm_df["LogTime"] >= t_start) & (adm_df["LogTime"] <= t_end)]
    if win.empty:
        return np.nan, np.nan, 0
    if cfg.adm_filter_mode == "median":
        ref = win["LogFlow"].median()
        s = win[(win["LogFlow"] - ref).abs() <= cfg.adm_half_width]
    else:
        s = win[(win["LogFlow"] >= cfg.adm_lo) & (win["LogFlow"] <= cfg.adm_hi)]
    used = s["LogFlow"] if not s.empty else win["LogFlow"]
    return used.median(), (float(used.std(ddof=1)) if len(used) > 1 else np.nan), int(len(used))


def adm_stable_flow(t_gc: pd.Timestamp, adm_df: pd.DataFrame, cfg: AnalysisConfig) -> float:
    """Stable cathode-outlet baseline before a GC injection."""
    return adm_stable_flow_stats(t_gc, adm_df, cfg)[0]


def adm_filter_text(cfg) -> str:
    """The flow filter in words, for logs, tables and figure legends."""
    if getattr(cfg, "adm_filter_mode", "fixed") == "median":
        return f"window median ± {cfg.adm_half_width:g} sccm"
    return f"{cfg.adm_lo:g}–{cfg.adm_hi:g} sccm"


def sccm_to_mol_s(sccm: float, molar_vol: float) -> float:
    return (sccm * 1e-3) / 60.0 / molar_vol

def to_ns(values) -> np.ndarray:
    """Timestamps as int64 nanoseconds, whatever resolution they are stored in.

    pandas 3 keeps datetimes at second/milli/microsecond resolution when the
    source has it, so `.values.astype("int64")` no longer always means
    nanoseconds. Comparing such numbers with Timestamp.value (always ns) made
    nearest_value() return the LAST sample instead of the nearest one."""
    s = pd.to_datetime(pd.Series(values))
    return s.to_numpy(dtype="datetime64[ns]").astype("int64")


def nearest_value(t_target, df: pd.DataFrame, dt_col: str, val_col: str):
    arr = to_ns(df[dt_col])
    tgt = np.int64(pd.Timestamp(t_target).value)
    return df.iloc[np.argmin(np.abs(arr - tgt))][val_col]


def diagnose_empty_fe(fe_cp: pd.DataFrame, gc: pd.DataFrame, adm: pd.DataFrame,
                       cp_all: pd.DataFrame, log_fn=print) -> None:
    """If FE ended up computed for zero GC points despite GC/ADM/current data
    all being present, explain WHY instead of leaving a bare '0 points' log
    line. By far the most common cause is a time-range mismatch between the
    outlet-flow (ADM) file and the actual CP/ramp window -- e.g. the ADM
    export is actually from a different experiment/session that happens to
    share a folder or a date. Checked in order; reports the first match."""
    if fe_cp is not None and not fe_cp.empty:
        return
    if gc is None or getattr(gc, "empty", True):
        return  # already explained elsewhere (no GC file)
    if adm is None or getattr(adm, "empty", True):
        log_fn("   [aux] WARNING: FE computed for 0 GC points -- no outlet-flow "
               "(ADM/MFC) data was loaded, so n_dot_total (and every FE_*) is "
               "NaN for every point. Check ADM_FILE/MFC_FILE in settings.py.")
        return
    if cp_all is None or getattr(cp_all, "empty", True):
        log_fn("   [aux] WARNING: FE computed for 0 GC points -- no cell-current "
               "(CP/GEIS) data was available to look up against.")
        return
    adm_lo, adm_hi = adm["LogTime"].min(), adm["LogTime"].max()
    cp_lo, cp_hi = cp_all["datetime"].min(), cp_all["datetime"].max()
    if adm_hi < cp_lo or adm_lo > cp_hi:
        gap = (cp_lo - adm_hi) if adm_hi < cp_lo else (adm_lo - cp_hi)
        log_fn(f"   [aux] WARNING: FE computed for 0 GC points. The outlet-flow "
               f"(ADM) file covers {adm_lo} -> {adm_hi}, but the current/CP data "
               f"covers {cp_lo} -> {cp_hi} -- a {gap} gap with NO overlap, so no "
               f"outlet flow is available at ANY GC injection time during CP. "
               f"This almost always means the ADM export is from a different "
               f"experiment/session than the one being analysed here -- double "
               f"check its provenance (filename, folder, sample ID) before "
               f"re-running.")
    else:
        log_fn("   [aux] WARNING: FE computed for 0 GC points, even though GC, "
               "ADM and current data all overlap in time. Check adm_lo/adm_hi "
               "(the accepted outlet-flow band) and adm_pre_start_min/"
               "adm_pre_end_min against this file's actual flow values -- the "
               "stable-baseline window may not be finding any in-range samples.")


def in_average(fe: pd.DataFrame) -> pd.Series:
    """True for the FE points every average uses. That is the column
    `qc_in_average` of the FE table (fe_core: an FE value and no quality flag,
    unless the user chose otherwise for the point). A table from before that
    column existed: the points without a quality flag; one without flags: all."""
    if "qc_in_average" in fe.columns:
        return fe["qc_in_average"].astype(str).str.strip().str.lower().eq("true")
    if "qc_flags" not in fe.columns:
        return pd.Series(True, index=fe.index)
    f = fe["qc_flags"]
    return f.isna() | f.astype(str).eq("")


def unflagged(fe: pd.DataFrame) -> pd.DataFrame:
    """The FE points every average uses (see in_average)."""
    return fe[in_average(fe)]


# ═════════════════════════════════════════════════════════════════
#  PLOTTING FUNCTIONS
# ═════════════════════════════════════════════════════════════════

# -- NEW FIGURE: GC sampling times + cell current -----------------
def fig_gc_timing_vs_current(R):
    gc = R.get("gc")
    ec_timeline = R.get("ec_timeline")
    cp_all = R.get("cp_all")

    if gc is None or gc.empty:
        return None

    # Use ec_timeline as the current source — it covers all segments
    # (CP, OCV, GEIS, CVA) and already zeroes out non-CP periods.
    # Fall back to cp_all only if ec_timeline is unavailable.
    if ec_timeline is not None:
        t0 = ec_timeline["datetime"].min()
        cur_t = (ec_timeline["datetime"] - t0).dt.total_seconds() / 60.0
        cur_I = ec_timeline["I_mA"].abs()
    elif cp_all is not None:
        t0 = cp_all["datetime"].min()
        cur_t = (cp_all["datetime"] - t0).dt.total_seconds() / 60.0
        cur_I = cp_all["I/mA"].abs()
    else:
        t0 = gc["Acquired_dt"].min()
        cur_t = None
        cur_I = None

    # -- GC injection events ----------------------------------------
    gc_t = (gc["Acquired_dt"] - t0).dt.total_seconds() / 60.0

    fe_df = R.get("fe_df")
    if fe_df is not None and not fe_df.empty and "in_CP" in fe_df.columns:
        on_current = np.array([bool(fe_df.loc[(fe_df["datetime"] - t_g).abs().idxmin(), "in_CP"])
                               for t_g in gc["Acquired_dt"]], dtype=bool)
    else:
        on_current = np.ones(len(gc_t), dtype=bool)
    # on current: the colour of the GC marks (not a product colour: this is
    # about when a sample was taken, not what was in it)
    colours_gc = np.where(on_current, C["GC"], "#888888")
    n_on = int(on_current.sum())
    many = len(gc_t) > 40

    if many:
        # hundreds of injections: a tick each in two rows above the current (on
        # current, off current); stems with numbers would be a solid block
        fig, (ax_gc, ax_i) = plt.subplots(2, 1, figsize=(12, 5), sharex=True,
                                          gridspec_kw=dict(height_ratios=[1, 4.5], hspace=0.07))
        ax_gc.eventplot([np.asarray(gc_t)[~on_current], np.asarray(gc_t)[on_current]],
                        lineoffsets=[0, 1], linelengths=0.72, linewidths=0.6,
                        colors=["#888888", C["GC"]])
        ax_gc.set_ylim(-0.6, 1.6)
        ax_gc.set_yticks([0, 1])
        ax_gc.set_yticklabels([f"off current ({len(gc_t) - n_on})", f"on current ({n_on})"])
        ax_gc.tick_params(axis="y", length=0)
        ax_gc.tick_params(axis="x", labelbottom=False)
        ax_gc.set_title("GC injections and the cell current")
    else:
        fig, ax_i = plt.subplots(figsize=(12, 5))
        ax_gc = ax_i.twinx()
        markerline, stemlines, baseline = ax_gc.stem(
            gc_t, np.ones(len(gc_t)),
            linefmt="-", markerfmt="D", basefmt=" "
        )
        plt.setp(stemlines, color=C["GC"], linewidth=1.2, alpha=0.7)
        plt.setp(markerline, color=C["GC"], markersize=7, markerfacecolor=C["GC"],
                 markeredgewidth=0.5, markeredgecolor="white", zorder=5)

        for idx_g, (t_g, col) in enumerate(zip(gc_t, colours_gc)):
            ax_gc.text(t_g, 1.04, str(idx_g + 1),
                       ha="center", va="bottom", fontsize=7, color=col,
                       rotation=90 if len(gc_t) > 15 else 0)
        ax_gc.set_ylim(0, 1.35)
        ax_gc.set_yticks([])
        ax_gc.set_ylabel("GC injection", color=C["GC"])
        ax_gc.yaxis.label.set_color(C["GC"])
        ax_i.set_title("GC injections and the cell current")

    # -- Cell current -----------------------------------------------
    if cur_t is not None:
        step = max(1, len(cur_t) // 5000)
        ax_i.plot(cur_t.iloc[::step], cur_I.iloc[::step],
                  c=C["J"], lw=1.4, alpha=0.85, label="|I| (mA)", zorder=2)
    ax_i.set_ylabel("|I| (mA)")

    # -- Legend (the numbered marks need one; the two rows are labelled) ----
    if not many:
        from matplotlib.lines import Line2D
        legend_handles = [
            Line2D([0], [0], color=C["J"],  lw=1.8, label="|I| (mA)"),
            Line2D([0], [0], color=C["GC"], lw=0, marker="D", markersize=7,
                   markerfacecolor=C["GC"], label="GC injection"),
            Line2D([0], [0], color=C["GC"], lw=0, marker="$1$", markersize=7,
                   label="number: on current"),
            Line2D([0], [0], color="#888",  lw=0, marker="$1$", markersize=7,
                   label="number: before the current"),
        ]
        ax_i.legend(handles=legend_handles, fontsize=8, loc="upper left", framealpha=0.9)

    ax_i.set_xlabel("Elapsed time from the start of the experiment (min)")
    ax_i.xaxis.set_minor_locator(mticker.AutoMinorLocator())
    fig.tight_layout()
    return fig

# -- Existing figures ----------------------------------------------
def fig_fe_vs_time(R, area):
    fe_cp = R.get("fe_cp")
    cp_all = R.get("cp_all")
    ec_timeline = R.get("ec_timeline")
    if fe_cp is None or fe_cp.empty or cp_all is None:
        return None
    t0 = cp_all["datetime"].min()
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True,
                              gridspec_kw={"height_ratios": [2.5, 2, 1.5]})
    fe_t = (fe_cp["datetime"] - t0).dt.total_seconds() / 60.0
    cp_t = (cp_all["datetime"] - t0).dt.total_seconds() / 60.0
    cp_ramp = R.get("paths", {}).get("cp_ramp")
    if cp_ramp:
        ramp_df = R["mpt_data"].get(os.path.basename(cp_ramp))
        ramp_end = (ramp_df["datetime"].iloc[-1] - t0).total_seconds() / 60.0 if ramp_df is not None else 0
    else:
        ramp_end = 0

    has_cu = "FE_CH4" in fe_cp.columns and fe_cp["FE_CH4"].notna().any()

    ax = axes[0]
    ax.plot(fe_t, fe_cp["FE_CO"], "o-", c=C["CO"], ms=6, lw=1.8, label="FE$_{CO}$", zorder=4)
    ax.plot(fe_t, fe_cp["FE_H2"], "s-", c=C["H2"], ms=5, lw=1.5, label="FE$_{H_2}$", zorder=4)
    # ± standard uncertainty of each point (fe_core: flow and current scatter,
    # plus the calibration / meter terms when they are set)
    for _p in ("CO", "H2", "CH4", "C2H4"):
        _u = fe_cp.get(f"u_FE_{_p}")
        if _u is not None and np.isfinite(_u).any() and float(np.nanmax(_u)) > 0:
            ax.errorbar(fe_t, fe_cp[f"FE_{_p}"], yerr=_u, fmt="none", ecolor=C[_p],
                        elinewidth=0.7, alpha=0.55, zorder=3)
    # Shading: each product gets its own fill from 0 up to ITS OWN curve (not a
    # cumulative stackplot) so the shaded region always sits directly under its
    # matching line -- a stackplot instead offsets each band by the sum of the
    # ones below it, which visually decouples the shading from the line/markers.
    ax.fill_between(fe_t, 0, fe_cp["FE_CO"], color=C["CO"], alpha=0.18, zorder=2)
    ax.fill_between(fe_t, 0, fe_cp["FE_H2"], color=C["H2"], alpha=0.18, zorder=2)
    if has_cu:
        ax.plot(fe_t, fe_cp["FE_CH4"],  "^-", c=C["CH4"],  ms=5, lw=1.5, label="FE$_{CH_4}$", zorder=4)
        ax.plot(fe_t, fe_cp["FE_C2H4"], "d-", c=C["C2H4"], ms=5, lw=1.5, label="FE$_{C_2H_4}$", zorder=4)
        ax.fill_between(fe_t, 0, fe_cp["FE_CH4"],  color=C["CH4"],  alpha=0.18, zorder=2)
        ax.fill_between(fe_t, 0, fe_cp["FE_C2H4"], color=C["C2H4"], alpha=0.18, zorder=2)
    # "Unaccounted" is bounded below by the actual summed FE (FE_total) and
    # above by 100% -- this band's position doesn't depend on how the
    # individual products above are drawn.
    ax.fill_between(fe_t, fe_cp["FE_total"].clip(upper=100), 100,
                    color="#AAAAAA", alpha=0.25, zorder=1, label="FE unaccounted")
    ax.axhline(100, ls="--", c="black", lw=1.0, alpha=0.5)
    if ramp_end > 0:
        ax.axvspan(0, ramp_end, alpha=0.06, color=C["CO"])
        ax.axvspan(ramp_end, cp_t.max() + 5, alpha=0.06, color=C["H2"])
    ax.set_ylabel("Faradaic Efficiency (%)"); ax.set_ylim(-2, 108)
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        if ll not in seen:
            seen[ll] = hh
    ax.legend(seen.values(), seen.keys(), ncol=1, loc="lower right", fontsize=8)
    ax.set_title("(a)  Faradaic Efficiency – gas products + unaccounted"
                 + ("  (Cu: CO, H\u2082, CH\u2084, C\u2082H\u2084)" if has_cu else ""))

    # Use ec_timeline so zero-current gaps between loops are visible
    if ec_timeline is not None:
        ec_t_b = (ec_timeline["datetime"] - t0).dt.total_seconds() / 60.0
        step_b = max(1, len(ec_timeline) // 5000)
        axes[1].plot(ec_t_b.iloc[::step_b],
                     ec_timeline["I_mA"].abs().iloc[::step_b] / area,
                     c=C["J"], lw=1.4)
    else:
        axes[1].plot(cp_t, cp_all["I/mA"].abs() / area, c=C["J"], lw=1.4)
    if ramp_end > 0:
        axes[1].axvspan(0, ramp_end, alpha=0.06, color=C["CO"])
        axes[1].axvspan(ramp_end, cp_t.max() + 5, alpha=0.06, color=C["H2"])
    axes[1].set_ylabel("|j| (mA cm-²)")
    axes[1].set_title("(b) Applied Current Density")

    if ec_timeline is not None:
        ec_t = (ec_timeline["datetime"] - t0).dt.total_seconds() / 60.0
        axes[2].plot(ec_t, ec_timeline["Ewe"], c=C["EWE"], lw=0.8)
        rests = ec_timeline[ec_timeline["segment"] == "OCV_5s"]
        if not rests.empty:
            rt = (rests["datetime"] - t0).dt.total_seconds() / 60.0
            axes[2].scatter(rt, rests["Ewe"], c="green", s=10, zorder=5, label="OCV 5-s rest")
            axes[2].legend(fontsize=8, loc="upper right")
        axes[2].axhline(0, ls=":", c="gray", lw=0.8)
    else:
        axes[2].plot(cp_t, cp_all["<Ewe/V>"], c=C["EWE"], lw=0.8)
    if ramp_end > 0:
        axes[2].axvspan(0, ramp_end, alpha=0.06, color=C["CO"])
        axes[2].axvspan(ramp_end, cp_t.max() + 5, alpha=0.06, color=C["H2"])
    axes[2].set_ylabel("$E_{we}$ (V)"); axes[2].set_xlabel("Elapsed Time from CP Start (min)")
    axes[2].set_title("(c) Working Electrode Potential (full timeline)")

    fig.suptitle("Faradaic Efficiency Analysis", y=1.01)
    fig.tight_layout()
    return fig


def fig_adm_diagnostic(R, cfg):
    adm = R.get("adm"); fe_df = R.get("fe_df")
    if adm is None or fe_df is None or fe_df.empty:
        return None
    cp_all = R.get("cp_all")
    if cp_all is None:
        return None
    t0 = cp_all["datetime"].min()
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False,
                              gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    adm_t = (adm["LogTime"] - t0).dt.total_seconds() / 60.0
    ax.plot(adm_t, adm["LogFlow"], c=C["MFC"], lw=0.6, alpha=0.7, label="ADM raw")
    if getattr(cfg, "adm_filter_mode", "fixed") == "median":
        ax.plot([], [], " ", label=f"Accepted: {adm_filter_text(cfg)}")
    else:
        ax.axhspan(cfg.adm_lo, cfg.adm_hi, alpha=0.12, color=C["TOT"],
                   label=f"Stable band ({cfg.adm_lo:.1f}–{cfg.adm_hi:.1f} sccm)")
    for _, r in fe_df.iterrows():
        if not r.get("in_CP", False) or pd.isna(r["adm_sccm"]):
            continue
        tm = (r["datetime"] - t0).total_seconds() / 60.0
        ax.scatter(tm, r["adm_sccm"], c=C["CO"], s=30, zorder=5)
    ax.set_ylabel("ADM Flow (sccm)")
    ax.set_title("ADM Outlet: raw + stable baseline used for FE (red dots)")
    ax.legend(loc="upper right", fontsize=8)

    ax2 = axes[1]
    fe_cp = R.get("fe_cp")
    if fe_cp is not None and not fe_cp.empty:
        fc_t = (fe_cp["datetime"] - t0).dt.total_seconds() / 60.0
        ax2.plot(fc_t, fe_cp["y_CO"] * 100, "o-", c=C["CO"], ms=4, lw=1.4, label="CO mol %")
    ax2.set_ylabel("CO Outlet (mol %)"); ax2.set_xlabel("Elapsed Time from CP Start (min)")
    ax2.set_title("GC CO mole fraction"); ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle("ADM Flow Diagnostic")
    fig.tight_layout()
    return fig


def fig_mfc_pressure(R):
    """
    MFC inlet pressure vs. elapsed time.
    Uses LogPressure column from the MFC file if available.
    If both flow and pressure exist, plots them on twin axes for easy comparison.
    """
    mfc = R.get("mfc")
    if mfc is None or mfc.empty:
        return None
    if "LogPressure" not in mfc.columns:
        return None   # pressure column not in this file

    t0   = mfc["LogTime"].iloc[0]
    t    = (mfc["LogTime"] - t0).dt.total_seconds() / 60.0
    step = max(1, len(mfc) // 2000)

    has_flow = "LogFlow" in mfc.columns

    if has_flow:
        fig, (ax_p, ax_f) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    else:
        fig, ax_p = plt.subplots(figsize=(11, 4))

    # -- Pressure panel ---------------------------------------------
    ax_p.plot(t.iloc[::step], mfc["LogPressure"].iloc[::step],
              c="#C77DFF", lw=1.4, alpha=0.9)
    ax_p.set_ylabel("Inlet Pressure (bar / psi)")
    ax_p.set_title("MFC Inlet Pressure vs. Time")
    ax_p.xaxis.set_minor_locator(mticker.AutoMinorLocator())

    # -- Flow panel (if available) ----------------------------------
    if has_flow:
        ax_f.plot(t.iloc[::step], mfc["LogFlow"].iloc[::step],
                  c=C["MFC"], lw=1.4, alpha=0.9)
        ax_f.set_ylabel("CO2 Flow (sccm)")
        ax_f.set_title("MFC Flow Rate vs. Time")
        ax_f.set_xlabel("Elapsed Time (min)")
        ax_f.xaxis.set_minor_locator(mticker.AutoMinorLocator())
    else:
        ax_p.set_xlabel("Elapsed Time (min)")

    fig.suptitle("MFC Inlet Pressure Diagnostic", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_simple_time_series(df, val_col, label, color, title):
    if df is None or df.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    t0 = df["datetime"].iloc[0] if "datetime" in df.columns else df["LogTime"].iloc[0]
    tcol = "datetime" if "datetime" in df.columns else "LogTime"
    t = (df[tcol] - t0).dt.total_seconds() / 60.0
    step = max(1, len(df) // 2000)
    ax.plot(t.iloc[::step], df[val_col].iloc[::step], c=color, lw=1.2)
    ax.set_xlabel("Elapsed Time (min)"); ax.set_ylabel(label)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_pH(R):
    return fig_simple_time_series(R.get("ph"), "pH", "pH", C["PH"], "Anolyte pH vs. Time")


def fig_conductivity(R):
    return fig_simple_time_series(R.get("cond"), "cond_uS_cm",
                                   "Conductivity (µS cm-1)", C["COND"],
                                   "Anolyte Conductivity vs. Time")


def fig_mfc(R):
    mfc = R.get("mfc")
    if mfc is None:
        return None
    return fig_simple_time_series(mfc, "LogFlow", "CO2 Flow (sccm)", C["MFC"],
                                   "Cathode CO2 Feed (MFC) vs. Time")


