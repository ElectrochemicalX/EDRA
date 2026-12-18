"""
ec_analysis.py
==============
The analysis of an experiment: one path for every procedure.

`ec_experiment` cuts the potentiostat files into holds, impedance spectra, CV
sets, linear sweeps and rests. This module works out, from those parts and
nothing else, every number the figures, tables and workbooks show:

    R = ec_analysis.analyse(cfg)

    R["geis_df"]        one row per impedance spectrum under load (the series):
                        level, potential of its hold, HFR, one-arc fit, arc apex
    R["geis_loops"]     the spectra themselves, aligned with the rows
    R["geis_hold_dfs"]  the hold recorded before each spectrum
    R["rest_df"], R["rest_loops"]     the same for spectra at open circuit
    R["holds"], R["hold_dfs"]         every hold, with its steady-state average
    R["dlc_cv_df"]      capacitance of every CV set (edra_dlc_cv)
    R["lsv"]            linear sweeps: onset potentials and Tafel slope
    R["rests"]          open-circuit steps
    R["cp_all"]         current and potential against time while a level was held
    R["ec_timeline"]    the same for every part of the experiment
    R["fe_df"], R["fe_cp"], R["fe_by_level"]     Faradaic efficiency (fe_core)
    R["gc"], R["adm"], R["mfc"], R["ph"], R["cond"]     the other instruments

Nothing here asks which method the experiment was made with. What differs
between experiments is what they CONTAIN, and two properties that are read from
the parts:

  * what the instrument controlled at each level (current or potential), which
    decides whether a figure is drawn against current density or potential;
  * the cell (`cfg.cell`): in a half-cell the potential is put on the chosen
    scale (reference electrode, pH) and corrected for the uncompensated
    resistance by the share the instrument did not compensate; a full cell
    records the cell voltage, which is corrected by I·HFR.

One rule per quantity
---------------------
  spectrum     points above EIS_ECM_FMAX_HZ dropped, isolated outliers removed if
               asked, then HFR, the one-arc (CPE) fit and the arc apex; a fit or
               an apex that does not pass the acceptance tests is flagged.
  level        under current control the programmed current, with the potential
               of the recorded hold (of the sweep where no hold was recorded);
               under potential control the potential and current during the sweep.
  hold         average after the first `hold_transient_s` seconds; stretches
               shorter than `hold_min_s` are not holds.
  iR-free      E + offset - I · R · share, with the R of the spectrum itself, or
               of the spectrum nearest in time for a hold or a sweep.
  capacitance  edra_dlc_cv, on every CV set with the scan rates of its own file.
  FE           fe_core, with the current of the hold a gas sample was made in.
               A sample counts in an average when its `qc_in_average` is true.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

import edra_analysis as ca
import ec_experiment
from ec_experiment import potential, current_mA


# ═════════════════════════════════════════════════════════════════
#  NUMERICAL BUILDING BLOCKS
# ═════════════════════════════════════════════════════════════════
def hold_potential(hold_df: pd.DataFrame, eis_df: pd.DataFrame) -> dict:
    """
    Summarise the held cell voltage. Prefer the recorded hold trace; fall back
    to the impedance-sweep <Ewe> when no hold was recorded (step 05 here).
    """
    def col(df, *names):
        for n in names:
            if n in df.columns:
                return pd.to_numeric(df[n], errors="coerce").values
        return None

    if hold_df is not None and len(hold_df) >= 2:
        e = col(hold_df, "<Ewe>/V", "<Ewe/V>", "Ewe/V")
        t = col(hold_df, "time/s")
        if e is not None:
            e = e[np.isfinite(e)]
            return dict(E_mean=float(np.nanmean(e)), E_std=float(np.nanstd(e)),
                        E_first=float(e[0]), E_last=float(e[-1]),
                        E_min=float(np.nanmin(e)), E_max=float(np.nanmax(e)),
                        hold_recorded=True, n_hold=int(len(e)),
                        hold_minutes=float((t[-1] - t[0]) / 60.0) if t is not None else np.nan)
    # Fallback: no hold recorded -> use the sweep's own <Ewe>
    e = col(eis_df, "<Ewe>/V", "<Ewe/V>", "Ewe/V")
    if e is not None:
        e = e[np.isfinite(e)]
        if e.size:
            return dict(E_mean=float(np.nanmean(e)), E_std=float(np.nanstd(e)),
                        E_first=float(e[0]), E_last=float(e[-1]),
                        E_min=float(np.nanmin(e)), E_max=float(np.nanmax(e)),
                        hold_recorded=False, n_hold=0, hold_minutes=np.nan)
    return dict(E_mean=np.nan, E_std=np.nan, E_first=np.nan, E_last=np.nan,
                E_min=np.nan, E_max=np.nan, hold_recorded=False, n_hold=0,
                hold_minutes=np.nan)


def ramp_phase(mags: list[float]) -> list[str]:
    """
    Tag each step 'up' or 'down' from the |current| sequence (chronological).
    Switches to 'down' permanently the first time |I| drops below the previous
    value; the peak step stays in 'up'. Robust to flat repeats.
    """
    out, ph, prev = [], "up", None
    for v in mags:
        if prev is not None and v < prev - 1e-9:
            ph = "down"
        out.append(ph)
        prev = v
    return out


def apply_fmax(eis_df: pd.DataFrame, fmax: Optional[float]) -> pd.DataFrame:
    if fmax is None or "freq/Hz" not in eis_df.columns:
        return eis_df
    return eis_df[eis_df["freq/Hz"] <= float(fmax)].copy().reset_index(drop=True)


def re_z_span(eis_df: pd.DataFrame) -> float:
    """Real-axis span max(Re Z) - min(Re Z) of a spectrum, in ohm.

    Used as the natural scale against which an Rct from the Randles fit is judged:
    a charge-transfer arc that is physically resolved must close within roughly
    this span, so an Rct many times larger means the semicircle never closed
    inside the measured window and the value is an extrapolation, not a fit.
    """
    if eis_df is None or eis_df.empty or "Re(Z)/Ohm" not in eis_df.columns:
        return np.nan
    re = pd.to_numeric(eis_df["Re(Z)/Ohm"], errors="coerce").values
    re = re[np.isfinite(re)]
    if re.size < 2:
        return np.nan
    return float(np.nanmax(re) - np.nanmin(re))


def cpe_is_usable(cpe: dict, re_span: float, cfg) -> bool:
    """Decide whether a CPE-Randles fit is trustworthy enough to plot in a trend.

    See the setting cpe_rmse_max / cpe_rct_span_mult for the rationale.  The test
    is deliberately conservative: anything the engine already rejected, or whose
    fractional RMSE is high, or whose Rct is implausibly large relative to the
    spectrum's own real-axis span, is excluded from the trend axes.
    """
    if not cpe.get("cpe_valid", False):
        return False
    rmse = cpe.get("cpe_rmse_frac", np.nan)
    if not np.isfinite(rmse) or rmse > cfg.cpe_rmse_max:
        return False
    rct = cpe.get("cpe_Rct", np.nan)
    if not np.isfinite(rct) or rct <= 0:
        return False
    alpha = cpe.get("cpe_alpha", np.nan)
    if np.isfinite(alpha) and alpha >= cfg.cpe_alpha_max:
        return False
    if np.isfinite(re_span) and re_span > 0 and rct > cfg.cpe_rct_span_mult * re_span:
        return False
    return True


def arc_is_usable(eis_df: pd.DataFrame, arc: dict, cfg) -> bool:
    """Decide whether the model-free apex-arc capacitance is trustworthy.

    The apex-arc reading needs the -Im(Z) maximum to be captured inside the
    measured band; if it sits at the low-frequency limit the arc has not closed
    and C = 1/(2*pi*f_peak*R_f) is a meaningless extrapolation.  We require the
    apex frequency to clear the lowest capacitive frequency by at least
    cfg.arc_edge_decades decades (see the setting arc_edge_decades).
    """
    if not arc.get("valid", False):
        return False
    f_peak = arc.get("f_peak_Hz", np.nan)
    if not np.isfinite(f_peak) or f_peak <= 0:
        return False
    if eis_df is None or eis_df.empty or "freq/Hz" not in eis_df.columns \
            or "-Im(Z)/Ohm" not in eis_df.columns:
        return False
    fr = pd.to_numeric(eis_df["freq/Hz"], errors="coerce").values
    im = pd.to_numeric(eis_df["-Im(Z)/Ohm"], errors="coerce").values
    fcap = fr[(im > 0) & np.isfinite(fr)]
    if fcap.size < 3:
        return False
    fmin = float(np.nanmin(fcap))
    if fmin <= 0:
        return False
    return np.log10(f_peak / fmin) >= cfg.arc_edge_decades


def safe_eis_metrics(eis_df, area):
    """HFR / CPE-Randles / apex-arc for one spectrum, tolerant of a missing or
    truncated impedance sweep.

    A GEIS file whose EIS sweep was not recorded (or was cut short) yields an
    empty or 1-2 point spectrum.  cpe_fit_from_eis and dlc_from_eis already
    return their own NaN result for that, but hfr_from_eis indexes into the
    array and raises "argmin of an empty sequence".  We require at least a few
    points and wrap every call, so one incomplete GEIS file sets HFR/Rct/arc to
    NaN for that current instead of aborting the whole run.  Returns
    (R_hf, cpe_dict, arc_dict, eis_ok).
    """
    nan_cpe = dict(cpe_Ru=np.nan, cpe_Rct=np.nan, cpe_Q=np.nan, cpe_alpha=np.nan,
                   cpe_C_F=np.nan, cpe_C_mF_cm2=np.nan, cpe_rmse_frac=np.nan,
                   cpe_valid=False)
    nan_arc = dict(f_peak_Hz=np.nan, omega_peak=np.nan, R_hf=np.nan, R_lf=np.nan,
                   R_f=np.nan, C_F=np.nan, C_arc_mF_cm2=np.nan, DLC_mF_cm2=np.nan,
                   valid=False)
    need = {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"}
    if (eis_df is None or eis_df.empty or not need.issubset(eis_df.columns)
            or len(eis_df) < 3):
        return np.nan, nan_cpe, nan_arc, False
    try:
        R_hf = ca.hfr_from_eis(eis_df)
    except Exception:
        R_hf = np.nan
    try:
        cpe = ca.cpe_fit_from_eis(eis_df, area)
    except Exception:
        cpe = nan_cpe
    try:
        arc = ca.dlc_from_eis(eis_df, area)
    except Exception:
        arc = nan_arc
    return R_hf, cpe, arc, True


def remove_eis_outliers(eis_df, k=6.0, log_fn=None, step=None):
    """Flag and drop isolated bad-frequency points from an EIS spectrum.

    A single glitched frequency (mains pickup, a momentary loose contact) appears
    as one point that jumps far from its neighbours while the rest of the arc is
    smooth.  We order the spectrum by frequency and compare each point to a
    centred rolling-median smooth of the complex impedance: the median tracks the
    charge-transfer arc and the low-frequency Warburg / high-frequency inductive
    tails (which are smooth, even where they curve sharply) but ignores a lone
    spike, so only a true outlier gets a large residual.  A point is dropped when
    its residual exceeds the median residual by more than k robust MADs.
    Endpoints are never dropped.  Returns a cleaned copy (or the original).
    """
    need = {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"}
    if (eis_df is None or eis_df.empty or not need.issubset(eis_df.columns)
            or len(eis_df) < 7):
        return eis_df
    df = eis_df.sort_values("freq/Hz", ascending=False)
    idx = df.index.to_numpy()
    re = pd.to_numeric(df["Re(Z)/Ohm"], errors="coerce")
    im = pd.to_numeric(df["-Im(Z)/Ohm"], errors="coerce")
    n = len(df)
    win = 5 if n >= 5 else (3 if n >= 3 else 1)
    re_s = re.rolling(win, center=True, min_periods=1).median()
    im_s = im.rolling(win, center=True, min_periods=1).median()
    res = np.hypot((re - re_s).to_numpy(float), (im - im_s).to_numpy(float))
    interior = res[1:-1]
    interior = interior[np.isfinite(interior)]
    if interior.size == 0:
        return eis_df
    med = np.median(interior)
    mad = np.median(np.abs(interior - med))
    scale = 1.4826 * mad if mad > 0 else (interior.std() if interior.std() > 0 else 1.0)
    thresh = med + k * scale
    bad = np.where(res > thresh)[0]
    bad = bad[(bad > 0) & (bad < n - 1)]          # never drop the two endpoints
    if bad.size == 0:
        return eis_df
    drop_idx = idx[bad]
    if log_fn is not None:
        tag = f"GEIS {int(step):02d}: " if step is not None else ""
        freqs = pd.to_numeric(df.loc[drop_idx, "freq/Hz"], errors="coerce").tolist()
        log_fn(f"  {tag}removed {len(drop_idx)} EIS outlier(s) at "
               + ", ".join(f"{f:.3g} Hz" for f in freqs))
    return eis_df.drop(index=drop_idx).reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════
#  WHICH SPECTRA OF A SERIES GET THEIR OWN FIGURE
# ═════════════════════════════════════════════════════════════════


def select_hold_cycles(gdf, select, log_fn=print):
    """Choose which hold cycles get their own per-spectrum DRT/ECM (60_) figure.

    The staircase (first cycle at each current) is ALWAYS kept.  `select` may be:
      "all"           -> every hold cycle
      list of hours   -> the hold cycle nearest each elapsed-time mark
      int N           -> every Nth hold cycle
      None            -> every 10th hold cycle (a safe default)
    Returns (keep_mask, human-readable description).
    """
    is_hold = (gdf["n_cycles"] > 1).values
    keep = (gdf["cycle"] == 1).values.copy()          # staircase always kept
    if not is_hold.any():
        return keep, "no extended hold"
    t = pd.to_datetime(gdf["datetime"], errors="coerce")
    hold_pos = np.where(is_hold & t.notna().values)[0]
    if hold_pos.size == 0:
        return keep, "hold cycles have no timestamps"
    t0 = t.iloc[hold_pos].min()
    el = (t - t0).dt.total_seconds().values / 3600.0  # elapsed hours (all rows)

    if isinstance(select, str) and select.strip().lower() in (
            "all", "all_loops", "every", "everything"):
        keep[hold_pos] = True
        return keep, f"all {hold_pos.size} hold cycles"

    if isinstance(select, (list, tuple, np.ndarray)):
        marks = [float(x) for x in select]
        for tt in marks:
            j = hold_pos[int(np.argmin(np.abs(el[hold_pos] - tt)))]
            keep[j] = True
        n = int((keep & is_hold).sum())
        return keep, (f"{n} cycle(s) nearest t = "
                      + ", ".join(f"{m:g}" for m in marks) + " h")

    stride = 10 if select is None else max(1, int(select))
    cyc = gdf["cycle"].values
    keep = keep | (is_hold & ((cyc - 1) % stride == 0))
    return keep, f"every {stride}th hold cycle"


def tafel_fit(E, j_abs, j_range=(0.05, 20.0), min_decades=0.5, min_pts=6,
              bin_dec=0.02):
    """Best straight line of E vs log10|j| over a window spanning at least
    `min_decades`, restricted to `j_range` (mA cm-2).  Points are binned in
    log|j| first so dense low-current regions do not dominate the fit.
    Returns dict(slope_mV_dec, intercept_V, r2, j_lo, j_hi, n) or None."""
    E = np.asarray(E, float)
    j = np.asarray(j_abs, float)
    m = np.isfinite(E) & np.isfinite(j) & (j >= j_range[0]) & (j <= j_range[1])
    if m.sum() < min_pts:
        return None
    x, y = np.log10(j[m]), E[m]
    edges = np.arange(x.min(), x.max() + bin_dec, bin_dec)
    idx = np.digitize(x, edges)
    xb = np.array([np.median(x[idx == k]) for k in np.unique(idx)])
    yb = np.array([np.median(y[idx == k]) for k in np.unique(idx)])
    o = np.argsort(xb)
    xb, yb = xb[o], yb[o]
    if len(xb) < min_pts:
        return None
    best = None
    n = len(xb)
    for a in range(n):
        for b in range(a + min_pts, n + 1):
            if xb[b - 1] - xb[a] < min_decades:
                continue
            xs, ys = xb[a:b], yb[a:b]
            k, c = np.polyfit(xs, ys, 1)
            res = ys - (k * xs + c)
            ss = np.sum((ys - ys.mean()) ** 2)
            r2 = 1 - np.sum(res ** 2) / ss if ss > 0 else 0.0
            span = xs[-1] - xs[0]
            score = r2 + 0.002 * span          # prefer wider windows on ties
            if best is None or score > best[0]:
                best = (score, k, c, r2, xs[0], xs[-1], b - a)
    if best is None:
        return None
    _, k, c, r2, lo, hi, nn = best
    return dict(slope_mV_dec=abs(k) * 1000.0, slope_signed_V_dec=k,
                intercept_V=c, r2=r2, j_lo=10 ** lo, j_hi=10 ** hi, n=nn)


def lsv_metrics(L, cfg):
    j = np.asarray(L["j"], float)
    sgn = -1.0 if np.nanmedian(j[np.isfinite(j)][-max(3, len(j) // 5):]) < 0 else 1.0
    jc = sgn * j                                         # positive = "forward"
    out = {"sign": sgn}
    for key, E in (("raw", L["E_V"]), ("iR", L["E_irfree_V"])):
        E = np.asarray(E, float)
        for thr in cfg.lsv_onset_j_mA_cm2:
            val = np.nan
            above = np.where(np.isfinite(jc) & (jc >= thr))[0]
            if above.size and above[0] > 0 and np.isfinite(E[above[0]]):
                i = above[0]
                j0, j1 = jc[i - 1], jc[i]
                w = (thr - j0) / (j1 - j0) if j1 != j0 else 0.0
                val = float(E[i - 1] + w * (E[i] - E[i - 1]))
            out[f"onset_{thr:g}_{key}"] = val
    Eir = np.asarray(L["E_irfree_V"], float)
    E_fit = Eir if np.isfinite(Eir).any() else np.asarray(L["E_V"], float)
    fwd = jc > 0
    out["tafel"] = tafel_fit(E_fit[fwd], jc[fwd], cfg.tafel_j_range_mA_cm2,
                             cfg.tafel_min_decades)
    out["tafel_on_iR"] = bool(np.isfinite(Eir).any())
    out["j_max_mA_cm2"] = float(np.nanmax(np.abs(j))) if np.isfinite(j).any() else np.nan
    return out


# ═════════════════════════════════════════════════════════════════
#  5.  CVA / DLC


# ═════════════════════════════════════════════════════════════════
#  THE PARTS OF THE EXPERIMENT AS TABLES
# ═════════════════════════════════════════════════════════════════
def _median(a) -> float:
    a = np.asarray(a, float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan


def set_at_open_circuit(part) -> bool:
    """True when the method sets the part at the open-circuit potential (0 V
    against Eoc). Such a part is at rest whatever small current the instrument
    recorded while the cell relaxed; for every other part the measured current
    density decides (REST_J_MA_CM2)."""
    return (part.control == "potential" and str(part.versus).strip().lower() in ("eoc", "ocv")
            and np.isfinite(part.level) and abs(part.level) < 1e-9)


def hold_stats(part, cfg) -> Optional[dict]:
    """The summary of one hold, or None for a stretch too short to be one."""
    d = part.df
    if d is None or len(d) < 3 or "datetime" not in d.columns:
        return None
    t = pd.to_datetime(d["datetime"])
    dur = (t.iloc[-1] - t.iloc[0]).total_seconds()
    if dur < float(cfg.hold_min_s):
        return None
    E, I = potential(d), current_mA(d)
    ts = (t - t.iloc[0]).dt.total_seconds().to_numpy()
    steady = ts >= min(float(cfg.hold_transient_s), 0.5 * dur)
    charge = float(np.trapezoid(np.nan_to_num(I) / 1000.0, ts)) if len(ts) > 1 else np.nan
    return dict(source=part.tech if part.tech in ("CP", "CA") else f"{part.tech}-hold", file=part.file,
                step=int(part.step), control=part.control, set_level=part.level, versus=part.versus,
                repeat=int(part.cycle), t_start=t.iloc[0], t_end=t.iloc[-1], duration_s=dur,
                E_mean=float(np.nanmean(E[steady])), E_std=float(np.nanstd(E[steady])),
                I_mA=float(np.nanmean(I[steady])), I_std_mA=float(np.nanstd(I[steady])),
                I_first_mA=float(I[0]), I_last_mA=float(I[-1]), charge_C=charge, n_points=int(len(d)))


def _own_hold(spectrum, holds, tolerance_s=180.0):
    """The hold a spectrum was measured at the end of: the rows recorded before
    its sweep in the same file, or else the hold of an earlier step that ended
    just before the sweep at the same set point (a CP step followed by GEIS)."""
    if spectrum.hold is not None and len(spectrum.hold) >= 2:
        for h in holds:
            if h.file == spectrum.file and h.t_start == spectrum.t_start:
                return h
        return None
    sweep_start = pd.to_datetime(spectrum.df["datetime"].iloc[0])
    best = None
    for h in holds:
        if h.control != spectrum.control or h.t_end is None or h.t_end > sweep_start:
            continue
        if (sweep_start - h.t_end).total_seconds() > tolerance_s:
            continue
        if np.isfinite(h.level) and np.isfinite(spectrum.level) \
                and abs(h.level - spectrum.level) > 0.01 * max(abs(spectrum.level), 1e-9):
            continue
        if best is None or h.t_end > best.t_end:
            best = h
    return best


def _spectrum_row(p, hold_part, cfg, log_fn) -> tuple:
    """(row, sweep rows used, hold rows) of one impedance spectrum."""
    area = float(cfg.electrode_area_cm2)
    sweep = apply_fmax(p.df, cfg.eis_fmax_hz)
    if cfg.remove_eis_outliers:
        sweep = remove_eis_outliers(sweep, cfg.eis_outlier_k, log_fn if p.n_cycles == 1 else None, p.step)
    hold = hold_part.df if hold_part is not None else p.df.iloc[0:0]
    stat = hold_potential(hold, sweep)
    R_hf, cpe, arc, ok = safe_eis_metrics(sweep, area)
    if not ok and p.n_cycles == 1:
        log_fn(f"  {p.tech} {int(p.step):02d}: impedance sweep missing or too short "
               f"({len(sweep)} pts) -> HFR, Rct and arc are not given for it")
    if p.control == "current":
        # the level is the programmed current; a method that does not say it
        # (NOVA) leaves the current measured during the hold or the sweep
        I_mA = float(p.level) if np.isfinite(p.level) else _median(current_mA(hold) if len(hold) else current_mA(sweep))
    else:
        # the level is the potential; the current is what the cell answered with
        I_mA = _median(current_mA(sweep))
        e_dc = _median(potential(sweep))
        if np.isfinite(e_dc):
            stat["E_mean"] = e_dc
    j = I_mA / area if np.isfinite(I_mA) else np.nan
    if set_at_open_circuit(p):
        kind = "rest"
    elif np.isfinite(j):
        kind = "load" if abs(j) >= float(cfg.rest_j_mA_cm2) else "rest"
    else:
        kind = "load" if p.control == "current" else "rest"
    E_V = stat["E_mean"] + cfg.ref_offset_V() if np.isfinite(stat["E_mean"]) else np.nan
    E_ir = (E_V - (I_mA / 1000.0) * R_hf * cfg.ir_factor
            if np.isfinite(E_V) and np.isfinite(R_hf) and np.isfinite(I_mA) else np.nan)
    re_span = re_z_span(sweep)
    rows = pd.concat([hold, sweep]) if len(hold) and hold_part is not None and hold_part.file == p.file else sweep
    t_all = pd.to_numeric(rows.get("time/s"), errors="coerce").to_numpy(float) if "time/s" in rows else np.array([])
    t_lo, t_hi = ((float(np.nanmin(t_all)), float(np.nanmax(t_all))) if np.isfinite(t_all).any() else (np.nan, np.nan))
    sweep_t = pd.to_datetime(sweep["datetime"].iloc[0]) if len(sweep) and "datetime" in sweep else pd.NaT
    start = hold_part.t_start if hold_part is not None and hold_part.t_start is not None else sweep_t
    row = dict(
        step=int(p.step), path=p.path, file=p.file, tech=p.tech, control=p.control, ns=int(p.ns),
        set_level=p.level, versus=p.versus, kind=kind, cycle=int(p.cycle), n_cycles=int(p.n_cycles),
        Is_mA=I_mA, j_mA_cm2=j, abs_j=abs(j) if np.isfinite(j) else np.nan,
        t_start_s=t_lo, t_end_s=t_hi, datetime=start, sweep_datetime=sweep_t,
        R_hf_Ohm=R_hf, HFR_mOhm=R_hf * 1000.0 if np.isfinite(R_hf) else np.nan,
        HFR_ASR_Ohm_cm2=R_hf * area if np.isfinite(R_hf) else np.nan,
        E_V=E_V, E_irfree_V=E_ir,
        cpe_Ru_Ohm=cpe["cpe_Ru"], cpe_Rct_Ohm=cpe["cpe_Rct"],
        cpe_Rct_ASR_Ohm_cm2=cpe["cpe_Rct"] * area if np.isfinite(cpe["cpe_Rct"]) else np.nan,
        cpe_Q=cpe["cpe_Q"], cpe_alpha=cpe["cpe_alpha"], cpe_C_mF_cm2=cpe["cpe_C_mF_cm2"],
        cpe_valid=cpe["cpe_valid"], cpe_rmse_frac=cpe["cpe_rmse_frac"],
        ReZ_span_Ohm=re_span, cpe_usable=cpe_is_usable(cpe, re_span, cfg),
        f_peak_Hz=arc["f_peak_Hz"], R_f_Ohm=arc["R_f"],
        R_f_ASR_Ohm_cm2=arc["R_f"] * area if np.isfinite(arc["R_f"]) else np.nan,
        C_arc_mF_cm2=arc["C_arc_mF_cm2"], arc_valid=arc["valid"], arc_usable=arc_is_usable(sweep, arc, cfg),
        n_freq=int(len(sweep)))
    row.update(stat)
    sweep = sweep.copy()
    sweep.attrs["Is_mA"], sweep.attrs["j_mA_cm2"] = I_mA, j
    return row, sweep, (hold if len(hold) else None)


def _level_magnitude(first_rows: pd.DataFrame, kind: str) -> list:
    """How far each level is from the first one, for telling the way up a
    staircase from the way down: |j| under current control; under potential
    control the distance from the first potential, in the direction of the staircase."""
    if kind == "current":
        return [float(v) if np.isfinite(v) else np.nan for v in first_rows["abs_j"]]
    e = first_rows["E_mean"].to_numpy(float)
    if not np.isfinite(e).any():
        return [np.nan] * len(e)
    d = e - e[np.isfinite(e)][0]
    far = d[np.nanargmax(np.abs(d))] if np.isfinite(d).any() else 0.0
    return list(np.sign(far if far != 0 else 1.0) * d)


def spectra_tables(exp, cfg, log_fn=print) -> dict:
    """Every impedance spectrum as a row (see the module docstring)."""
    rows, sweeps, holds = [], [], []
    hold_parts = exp.holds
    for p in exp.spectra:
        own = _own_hold(p, hold_parts)
        row, sweep, hold = _spectrum_row(p, own, cfg, log_fn)
        row["_level_key"] = (p.order, p.ns)
        row["hold_file"] = own.file if own is not None else ""
        rows.append(row); sweeps.append(sweep); holds.append(hold)
    allS = pd.DataFrame(rows)
    out = {"spectra_all": allS, "spectra_all_dfs": sweeps, "spectra_all_holds": holds}
    if allS.empty:
        out.update(geis_df=pd.DataFrame(), geis_loops=[], geis_hold_dfs=[], rest_df=pd.DataFrame(), rest_loops=[])
        return out
    want = str(cfg.series_spectra).strip().lower()
    want = {"operando": "load", "ocv": "rest"}.get(want, want)
    in_series = (allS["kind"] == want) if want in ("load", "rest") else pd.Series(True, index=allS.index)
    if not in_series.any() and want == "load":
        # an experiment of impedance at rest only (characterisation, or NOVA sweeps
        # whose current is not known): the spectra there are, are the series
        log_fn("   [note] no impedance spectrum was taken under load: the spectra at rest are fitted and followed instead.")
        in_series = pd.Series(True, index=allS.index)
    S = allS[in_series].reset_index(drop=True)
    rest = allS[allS["kind"] == "rest"].reset_index(drop=True)
    out["geis_loops"] = [d for d, k in zip(sweeps, in_series) if k]
    out["geis_hold_dfs"] = [h for h, k in zip(holds, in_series) if k]
    out["rest_loops"] = [d for d, k in zip(sweeps, allS["kind"] == "rest") if k]
    if not S.empty:
        # a level is one set point of one step; `order` numbers the levels in time
        keys = list(dict.fromkeys(S["_level_key"]))
        S["order"] = [keys.index(k) for k in S["_level_key"]]
        control = S["control"].mode().iloc[0]
        first = S[S["cycle"] == 1].drop_duplicates("order").set_index("order")
        phase_of = dict(zip(first.index, ramp_phase(_level_magnitude(first, control))))
        S["phase"] = [phase_of.get(o, "up") if c == 1 else "hold" for o, c in zip(S["order"], S["cycle"])]
    out["geis_df"] = S.drop(columns=["_level_key"], errors="ignore")
    out["rest_df"] = rest.drop(columns=["_level_key"], errors="ignore")
    out["spectra_all"] = allS.drop(columns=["_level_key"], errors="ignore")
    return out


def resistance_lookup(spectra: pd.DataFrame, cfg, log_fn=print):
    """ru_at(time): the resistance a hold or a sweep is corrected with: the HFR
    of the spectrum nearest in time, the median of all spectra, or a number
    (the setting HALFCELL_RU_SOURCE; a full cell always uses the nearest)."""
    times, vals = [], []
    if spectra is not None and not spectra.empty:
        ok = np.isfinite(spectra["R_hf_Ohm"]) & (spectra["R_hf_Ohm"] > 0)
        times = list(pd.to_datetime(spectra.loc[ok, "sweep_datetime"]))
        vals = list(spectra.loc[ok, "R_hf_Ohm"].astype(float))
    source = cfg.ru_source if cfg.is_halfcell else "nearest"

    def ru_at(t):
        if isinstance(source, (int, float)) and not isinstance(source, bool):
            return float(source)
        if not vals:
            return np.nan
        if str(source).lower() == "median":
            return float(np.median(vals))
        dt = [abs((pd.Timestamp(t) - x).total_seconds()) for x in times]
        return float(vals[int(np.argmin(dt))])

    if cfg.is_halfcell:
        if not vals and not isinstance(source, (int, float)):
            log_fn("   [warn] no impedance spectrum gave an HFR -> potentials are NOT iR-corrected "
                   "(set HALFCELL_RU_SOURCE to a number in ohm to force it)")
        elif vals:
            log_fn(f"Ru from the HFR of the spectra: median {np.median(vals):.3f} ohm "
                   f"({np.median(vals) * cfg.electrode_area_cm2:.3f} ohm cm2), range {min(vals):.3f}-{max(vals):.3f}; "
                   f"share corrected here {cfg.ir_factor:.2f} (compensated live {cfg.ir_applied_fraction:.2f})")
    return ru_at


def holds_table(exp, spectra_all: pd.DataFrame, cfg, ru_at) -> tuple:
    """(table, frames) of every hold of the experiment."""
    rows, frames = [], []
    own_R = {}
    if spectra_all is not None and not spectra_all.empty:
        for _, s in spectra_all.iterrows():
            if s.get("hold_recorded") and np.isfinite(s["R_hf_Ohm"]):
                own_R[(s["hold_file"] or s["file"], pd.Timestamp(s["datetime"]))] = float(s["R_hf_Ohm"])
    off, share, area = cfg.ref_offset_V(), cfg.ir_factor, float(cfg.electrode_area_cm2)
    for p in exp.holds:
        h = hold_stats(p, cfg)
        if h is None:
            continue
        ru = own_R.get((p.file, pd.Timestamp(h["t_start"])))
        if ru is None:
            ru = ru_at(h["t_start"])
        h["E_V"] = h["E_mean"] + off
        h["E_irfree_V"] = (h["E_V"] - (h["I_mA"] / 1000.0) * ru * share) if np.isfinite(ru) else np.nan
        h["Ru_used_Ohm"] = ru
        h["j_mA_cm2"] = h["I_mA"] / area
        h["kind"] = ("rest" if set_at_open_circuit(p) or abs(h["j_mA_cm2"]) < float(cfg.rest_j_mA_cm2)
                     else "load")
        rows.append(h); frames.append(p.df)
    H = pd.DataFrame(rows)
    if not H.empty:
        H.insert(0, "hold_id", np.arange(len(H)))
    return H, frames


def lsv_table(exp, cfg, ru_at, log_fn=print) -> list:
    """Every linear sweep with its potentials on the chosen scale, the onset
    potentials and the Tafel slope."""
    out = []
    off, share, area = cfg.ref_offset_V(), cfg.ir_factor, float(cfg.electrode_area_cm2)
    for p in exp.lsvs:
        d = p.df
        E, I = potential(d), current_mA(d)
        ru = ru_at(p.t_start)
        L = dict(file=p.file, step=int(p.step), df=d, t_start=p.t_start,
                 scan_rate_mV_s=float(p.scan_rates[0]) if p.scan_rates else np.nan,
                 E_V=E + off, I_mA=I, j=I / area, Ru_used_Ohm=ru)
        L["E_irfree_V"] = (L["E_V"] - I / 1000.0 * ru * share) if np.isfinite(ru) else np.full(len(E), np.nan)
        step = np.nanmedian(np.diff(E)) if len(E) > 2 else 0.0
        L["direction"] = "cathodic" if step < 0 else "anodic"
        L.update(lsv_metrics(L, cfg))
        out.append(L)
        log_fn(f"  LSV {p.file}: {L['direction']}, {L['scan_rate_mV_s']:g} mV/s, Ru {ru:.3f} ohm | "
               + ", ".join(f"E(|j|={thr:g})={L.get(f'onset_{thr:g}_iR', np.nan):+.3f} V" for thr in cfg.lsv_onset_j_mA_cm2)
               + (f" | Tafel {L['tafel']['slope_mV_dec']:.0f} mV/dec (R2 {L['tafel']['r2']:.3f})" if L.get("tafel") else ""))
    return out


def level_description(R, cfg) -> dict:
    """What the levels of this experiment are, in the words and units the figures
    and file names use: `kind` is 'current' or 'potential'."""
    S, H = R.get("geis_df"), R.get("holds")
    kind = "current"
    if S is not None and not S.empty:
        kind = "potential" if S["control"].mode().iloc[0] == "potential" else "current"
    elif H is not None and not H.empty and (H["kind"] == "load").any():
        kind = "potential" if H.loc[H["kind"] == "load", "control"].mode().iloc[0] == "potential" else "current"
    ir = cfg.ir_factor > 0
    if kind == "current":
        return dict(kind=kind, word="current", column="abs_j", label="|j|  (mA cm$^{-2}$)",
                    name=lambda r: f"{abs(r['Is_mA']):.0f} mA")
    e_label = (r"$E_{iR\text{-free}}$" if ir else r"$E$") + f"  ({cfg.scale_label()})"
    return dict(kind=kind, word="potential", column="x_level", label=e_label,
                name=lambda r: f"{r['x_level']:+.2f} V")


# ═════════════════════════════════════════════════════════════════
#  THE OTHER INSTRUMENTS AND THE FARADAIC EFFICIENCY
# ═════════════════════════════════════════════════════════════════
def load_streams(R, cfg, log_fn=print) -> None:
    """The gas chromatograph, the flow meters and the anolyte probes, read once."""
    def read(key, path, fn, what):
        if not path:
            R[key] = None
            return
        try:
            R[key] = fn(path)
        except Exception as ex:
            R[key] = None
            log_fn(f"   [warn] the {what} file could not be read ({os.path.basename(str(path))}): {ex}")
    read("adm", cfg.adm_path, ca.load_adm_or_mfc, "outlet-flow")
    read("mfc", cfg.mfc_path, ca.load_adm_or_mfc, "inlet-flow")
    read("cond", cfg.cond_path, lambda p: ca.load_mettler_csv(p, "cond_uS_cm"), "conductivity")
    read("ph", cfg.ph_path, lambda p: ca.load_mettler_csv(p, "pH"), "pH")
    read("gc", cfg.gc_path, lambda p: ca.load_gc(p, cfg.gc_slope_co, cfg.gc_slope_h2, cfg.slope_is_percent,
                                                 cfg.gc_slope_ch4, cfg.gc_slope_c2h4, cfg.catalyst), "GC")


def faradaic_efficiency(R, cfg, log_fn=print) -> None:
    """FE of every gas sample (fe_core), with the current of the hold it was
    made in, and its average per level."""
    gc, cp_all = R.get("gc"), R.get("cp_all")
    if gc is None or getattr(gc, "empty", True):
        return
    if cp_all is None or cp_all.empty:
        log_fn("   [fe] no hold at a set current or potential was recorded -> no Faradaic efficiency")
        return
    adm = R.get("adm")
    if adm is None and R.get("mfc") is not None:
        adm = R["mfc"]
        log_fn("   [aux] WARNING: no outlet-flow (ADM) file; the INLET flow is used for the FE instead. "
               "These are different quantities -- set the outlet-flow file.")
    import fe_core
    T0 = cp_all["datetime"].min()
    R["fe_t0"] = T0
    is_cu = (str(cfg.catalyst).lower() == "cu" and "y_CH4" in gc.columns and "y_C2H4" in gc.columns)
    fe = fe_core.compute_fe(gc, adm, cp_all, cfg, T0, log_fn, cell_voltage=not cfg.is_halfcell)
    R["fe_df"], R["fe_cp"], R["catalyst"] = fe, fe_core.fe_cp(fe), "Cu" if is_cu else "Ag"
    fcp = R["fe_cp"]
    log_fn(f"   [aux] FE computed for {len(fcp)} GC points (catalyst: "
           f"{'Cu -> CO, H2, CH4, C2H4' if is_cu else 'Ag -> CO, H2'})")
    if not fcp.empty:
        log_fn(f"   [aux] FE inputs: flow window [-{cfg.adm_pre_start_min:g},-{cfg.adm_pre_end_min:g}] min, "
               f"filter {ca.adm_filter_text(cfg)}, Vm={cfg.molar_vol:g} L/mol, slopes CO={cfg.gc_slope_co:.0f} "
               f"H2={cfg.gc_slope_h2:.0f} (percent={cfg.slope_is_percent})")
        log_fn(f"   [aux] FE medians: CO {fcp['FE_CO'].median():.1f} %, H2 {fcp['FE_H2'].median():.1f} %, "
               f"flow {fcp['adm_sccm'].median():.2f} sccm, |I| {fcp['I_mA'].median():.0f} mA")
        if is_cu:
            log_fn(f"   [aux] FE medians (Cu): C2H4 {fcp['FE_C2H4'].median():.1f} %, CH4 {fcp['FE_CH4'].median():.1f} %, "
                   f"total of the gas products {fcp['FE_total'].median():.1f} % (the GC does not see liquid products)")
        low = (fcp["FE_total"].median() < 20) if is_cu else (fcp["FE_CO"].median() < 20)
        if low:
            log_fn(f"   [aux] WARNING: median {'total FE' if is_cu else 'FE_CO'} is implausibly low. Check that the "
                   "ADM file is the outlet flow meter and that the GC slopes and GC_SLOPE_IS_PERCENT match your calibration.")
    ca.diagnose_empty_fe(R["fe_cp"], gc, adm, cp_all, log_fn)
    fe_per_level(R, cfg, log_fn)


HOLD_GRACE_MIN = 1.0        # a gas sample still belongs to a hold this long (min) after it ends


def fe_per_level(R, cfg, log_fn=print) -> None:
    """Which hold every gas sample was made in, and the FE averaged per level.

    A sample belongs to the hold that was running when its gas was made (the
    injection time less the GC transit delay), including the impedance sweep
    that ends the hold. It counts in the average of its level when its
    `qc_in_average` is true: an FE value, no quality flag, unless chosen
    otherwise by hand. A level none of whose samples count is still listed,
    with the average of all its samples and `counted` false, so that a short
    step of a ramp is not left blank."""
    import fe_core
    fe, H, exp = R.get("fe_df"), R.get("holds"), R.get("experiment")
    if fe is None or fe.empty or H is None or H.empty:
        return
    grace = pd.Timedelta(minutes=HOLD_GRACE_MIN)
    spans = []                                   # (start, end, hold_id) of every hold with its sweep
    S = R.get("spectra_all")
    sweep_end = {}
    if S is not None and not S.empty and exp is not None:
        ends = {(p.file, p.t_start): p.t_end for p in exp.spectra}
        for _, s in S.iterrows():
            if s.get("hold_recorded"):
                e = ends.get((s["file"], pd.Timestamp(s["datetime"])))
                if e is None:
                    e = ends.get((s["file"], pd.Timestamp(s["sweep_datetime"])))
                sweep_end[(s["hold_file"] or s["file"], pd.Timestamp(s["datetime"]))] = e
    for _, h in H.iterrows():
        end = sweep_end.get((h["file"], pd.Timestamp(h["t_start"])))
        end = max(h["t_end"], end) if end is not None and pd.notna(end) else h["t_end"]
        spans.append((h["t_start"], end, int(h["hold_id"])))
    spans.sort(key=lambda s: s[0])
    starts = [s[0] for s in spans]
    t_cell = pd.to_datetime(fe_core.cell_time(fe))
    hid = []
    for t in t_cell:
        k = int(np.searchsorted(np.array(starts, dtype="datetime64[ns]"), np.datetime64(t), side="right")) - 1
        if k < 0 or pd.isna(t):
            hid.append(-1)
            continue
        a, b, i = spans[k]
        hid.append(i if t <= b + grace else -1)
    fe["hold_id"] = hid
    R["fe_df"], R["fe_cp"] = fe, fe_core.fe_cp(fe)
    counted = ca.in_average(fe) & fe["FE_total"].notna()
    has_fe = fe["FE_total"].notna() & (fe["hold_id"] >= 0)
    by_id = H.set_index("hold_id")
    prods = [c for c in ("FE_CO", "FE_H2", "FE_CH4", "FE_C2H4", "FE_total") if c in fe.columns]
    area = float(cfg.electrode_area_cm2)
    rows = []
    for i, g in fe[has_fe].groupby("hold_id"):
        h = by_id.loc[i]
        if h["kind"] != "load":
            continue
        use = g[counted.loc[g.index]]
        basis = use if len(use) else g
        rec = dict(hold_id=int(i), step=int(h["step"]), control=h["control"], set_level=h["set_level"],
                   t_start=h["t_start"], I_mA=h["I_mA"], j_mA_cm2=h["j_mA_cm2"], E_mean=h["E_mean"],
                   E_V=h["E_V"], E_irfree_V=h["E_irfree_V"], n_gc=int(len(use)), n_gc_all=int(len(g)),
                   counted=bool(len(use)))
        for c in prods:
            rec[c] = float(basis[c].mean())
            rec[c + "_sd"] = float(basis[c].std()) if len(basis) > 1 else np.nan
            if c != "FE_total":
                pj = np.abs(h["j_mA_cm2"]) * basis[c] / 100.0
                rec["j_" + c[3:] + "_mA_cm2"] = float(pj.mean())
                rec["j_" + c[3:] + "_mA_cm2_sd"] = float(pj.std()) if len(basis) > 1 else np.nan
        rows.append(rec)
    R["fe_by_hold"] = pd.DataFrame(rows)
    R["fe_by_level"], level_of_hold = _pool_levels(fe[has_fe], counted, by_id, prods, cfg)
    fe["level_id"] = fe["hold_id"].map(level_of_hold).fillna(-1).astype(int)   # row of fe_by_level
    n_out = int((fe["FE_total"].notna() & (fe["hold_id"] < 0)).sum())
    if rows:
        none = sum(1 for r in rows if not r["counted"])
        log_fn(f"   [fe] FE averaged over {len(rows)} hold(s)"
               + (f"; at {none} of them no sample passed the checks (average of all their samples, marked)" if none else "")
               + (f"; {n_out} sample(s) outside every hold" if n_out else ""))


def _pool_levels(fe, counted, holds, prods, cfg) -> pd.DataFrame:
    """The FE per level: the samples of every hold at one set point pooled
    (the way up and the way down of a ramp are one level). The set point is
    the programmed one; where the method does not say it, the measured current
    density rounded to FE_CURRENT_BIN_MA_CM2."""
    try:
        import settings as S
        step = float(getattr(S, "FE_CURRENT_BIN_MA_CM2", 10.0) or 10.0)
    except Exception:
        step = 10.0
    area = float(cfg.electrode_area_cm2)
    load = holds[holds["kind"] == "load"]
    if load.empty or fe.empty:
        return pd.DataFrame(), {}

    def key(h):
        if np.isfinite(h["set_level"]):
            return (h["control"], round(float(h["set_level"]), 6))
        return (h["control"], round(h["j_mA_cm2"] / step) * step * area)
    level_of = {i: key(h) for i, h in load.iterrows()}
    fe = fe[fe["hold_id"].isin(level_of)]
    rows = []
    for lv, g in fe.groupby(fe["hold_id"].map(level_of)):
        use = g[counted.loc[g.index]]
        basis = use if len(use) else g
        hs = load.loc[sorted(set(basis["hold_id"]))]
        rec = dict(_key=lv, control=lv[0], set_level=lv[1], j_mA_cm2=float(hs["j_mA_cm2"].mean()),
                   E_mean=float(hs["E_mean"].mean()), E_V=float(hs["E_V"].mean()),
                   E_irfree_V=float(hs["E_irfree_V"].mean()) if hs["E_irfree_V"].notna().any() else np.nan,
                   n_holds=int(len(hs)), n_gc=int(len(use)), n_gc_all=int(len(g)), counted=bool(len(use)))
        j_of = basis["hold_id"].map(load["j_mA_cm2"]).abs()
        for c in prods:
            rec[c + "_mean"] = float(basis[c].mean())
            rec[c + "_std"] = float(basis[c].std()) if len(basis) > 1 else np.nan
            if c != "FE_total":
                pj = j_of * basis[c] / 100.0
                rec["j_" + c[3:] + "_mA_cm2"] = float(pj.mean())
                rec["j_" + c[3:] + "_mA_cm2_sd"] = float(pj.std()) if len(basis) > 1 else np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    if out.empty:
        return out, {}
    out["abs_j"] = out["j_mA_cm2"].abs()
    out = out.sort_values("abs_j" if (out["control"] == "current").all() else "E_V").reset_index(drop=True)
    row_of = {k: i for i, k in enumerate(out.pop("_key"))}
    return out, {h: row_of[k] for h, k in level_of.items() if k in row_of}


# ═════════════════════════════════════════════════════════════════
#  THE ANALYSIS
# ═════════════════════════════════════════════════════════════════
def analyse(cfg, exp=None, procedure=None, log_fn=print, gas=True) -> dict:
    """Read the experiment and work out everything (see the module docstring).
    `gas` False leaves out the Faradaic efficiency (a run without that part)."""
    if not cfg.mpt_files:
        raise ValueError("No potentiostat files were given.")
    if exp is None:
        exp = ec_experiment.read(cfg.mpt_files, procedure=procedure, log_fn=log_fn)
    R: dict = {"_cfg": cfg, "experiment": exp, "procedure": exp.procedure,
               "ecl_start": exp.t0, "t0": exp.t0, "mpt_data": exp.frames}
    kinds = {k: len(exp.of(k)) for k in ("hold", "spectrum", "cv", "lsv", "rest")}
    log_fn(f"Acquisition reference time: {exp.t0}")
    log_fn("Parts of the experiment: " + ", ".join(
        f"{n} {w}" for w, n in (("hold(s)", kinds["hold"]), ("impedance spectra", kinds["spectrum"]),
                                ("CV set(s)", kinds["cv"]), ("linear sweep(s)", kinds["lsv"]),
                                ("rest(s)", kinds["rest"])) if n))
    if cfg.is_halfcell:
        log_fn(f"Half-cell. Potential scale: {cfg.scale_label()} (offset {cfg.ref_offset_V():+.4f} V; reference "
               f"{cfg.ref_electrode}, pH {cfg.ph:g}, {cfg.temperature_C:g} C); electrode area {cfg.electrode_area_cm2:g} cm2")
        if cfg.ir_factor <= 0:
            log_fn("iR correction: OFF (HALFCELL_IR_CORRECT_FRACTION = 0) -- every 'iR-free' column "
                   "equals the measured potential")

    # ── impedance spectra ──
    R.update(spectra_tables(exp, cfg, log_fn))
    S = R["geis_df"]
    R["ru_at"] = resistance_lookup(R["spectra_all"], cfg, log_fn)

    # ── holds ──
    R["holds"], R["hold_dfs"] = holds_table(exp, R["spectra_all"], cfg, R["ru_at"])
    R["level"] = level_description(R, cfg)
    if not S.empty:
        ir = cfg.ir_factor > 0
        S["x_level"] = (S["abs_j"] if R["level"]["kind"] == "current"
                        else S["E_irfree_V"].where(np.isfinite(S["E_irfree_V"]) & ir, S["E_V"]))
        _log_spectra(S, R["level"], log_fn)
    rest = R["rest_df"]
    R["peis_hfr"] = {}
    first_load = _first_load(R)
    R["first_load"] = first_load
    if not rest.empty:
        t = pd.to_datetime(rest["sweep_datetime"])
        before = rest[t < first_load] if first_load is not None else rest.iloc[0:0]
        ini = before.index[-1] if len(before) else None
        fin = rest.index[-1] if (ini is None or rest.index[-1] != ini) and (first_load is None or t.iloc[-1] > first_load) else None
        if ini is None and fin is None:
            ini = rest.index[0]
        R["rest_initial"], R["rest_final"] = ini, fin
        for name, i in (("initial", ini), ("final", fin)):
            if i is not None:
                R["peis_hfr"][name] = float(rest.loc[i, "R_hf_Ohm"])

    # ── voltammetry ──
    import edra_dlc_cv
    R["dlc_cv_df"] = edra_dlc_cv.analyse(exp.cvs, cfg, t0=first_load or exp.t0, first_load=first_load, log_fn=log_fn)
    R["lsv"] = lsv_table(exp, cfg, R["ru_at"], log_fn)
    R["rests"] = [dict(file=p.file, step=int(p.step), repeat=int(p.cycle), df=p.df, t_start=p.t_start,
                       E_last_V=(float(potential(p.df)[np.isfinite(potential(p.df))][-1]) + cfg.ref_offset_V()
                                 if np.isfinite(potential(p.df)).any() else np.nan))
                  for p in exp.rests]

    # ── the load against time, the other instruments, the gas products ──
    cp_all = exp.load_trace(log_fn)
    if cp_all is not None:
        R["cp_all"] = cp_all
    tl = exp.timeline()
    if tl is not None:
        R["ec_timeline"] = tl
    load_streams(R, cfg, log_fn)
    if gas:
        try:
            faradaic_efficiency(R, cfg, log_fn)
        except Exception as ex:
            log_fn(f"   [aux] Faradaic efficiency could not be worked out: {ex}")
    log_fn("Analysis complete.")
    return R


def _first_load(R):
    """When the cell was first put under load: the start of the first hold or
    spectrum with a current through the cell."""
    times = []
    H, S = R.get("holds"), R.get("spectra_all")
    if H is not None and not H.empty and (H["kind"] == "load").any():
        times.append(pd.to_datetime(H.loc[H["kind"] == "load", "t_start"]).min())
    if S is not None and not S.empty and (S["kind"] == "load").any():
        times.append(pd.to_datetime(S.loc[S["kind"] == "load", "datetime"]).min())
    return min(times) if times else None


def _log_spectra(S, level, log_fn) -> None:
    for _, row in S.iterrows():
        if row["cycle"] > 1:
            continue
        note = "" if row["hold_recorded"] else "  [no hold recorded -> potential from the sweep]"
        fit = "" if row["cpe_usable"] else "  [one-arc fit rejected]"
        log_fn(f"  {row['tech']} {int(row['step']):02d}: I={row['Is_mA']:+8.1f} mA (j={row['j_mA_cm2']:+7.1f} mA/cm2, "
               f"{row['phase']:>4}) | E={row['E_mean']:+.3f}±{row['E_std']:.3f} V | HFR={row['HFR_mOhm']:.1f} mOhm | "
               f"Rct={row['cpe_Rct_Ohm']:.3f} Ohm (a={row['cpe_alpha']:.2f}){fit}{note}")
        if row["n_cycles"] > 1:
            sub = S[S["order"] == row["order"]]
            tt = pd.to_datetime(sub["datetime"], errors="coerce")
            dur_h = ((tt.max() - tt.min()).total_seconds() / 3600.0 if tt.notna().sum() >= 2 else float("nan"))
            log_fn(f"           series at this level: {len(sub)} spectra over {dur_h:.1f} h | "
                   f"E {sub['E_mean'].iloc[0]:+.3f} -> {sub['E_mean'].iloc[-1]:+.3f} V | "
                   f"HFR {sub['HFR_mOhm'].iloc[0]:.1f} -> {sub['HFR_mOhm'].iloc[-1]:.1f} mOhm")


def series_for_fits(R, cfg, log_fn=print) -> dict:
    """The results restricted to the spectra that get a per-spectrum figure and
    fit: the first spectrum of every level, and of a series at one level the
    repeats chosen by HOLD_DRT_SELECT / HOLD_DRT_PERIOD_H / HOLD_DRT_STRIDE.
    Returns R itself when nothing is left out."""
    gdf = R.get("geis_df")
    if gdf is None or gdf.empty or not (gdf["n_cycles"] > 1).any():
        return R
    select = cfg.hold_drt_select
    if select is None:
        if cfg.hold_drt_period_h and cfg.hold_drt_period_h > 0:
            is_hold = (gdf["n_cycles"] > 1).values
            t = pd.to_datetime(gdf["datetime"], errors="coerce")
            el = (t - t.iloc[np.where(is_hold)[0]].min()).dt.total_seconds().values / 3600.0
            select = list(np.arange(0.0, float(np.nanmax(el[is_hold])) + 1e-9, cfg.hold_drt_period_h))
        else:
            select = cfg.hold_drt_stride
    keep, how = select_hold_cycles(gdf, select)
    if keep.sum() >= len(gdf):
        return R
    out = dict(R)
    out["geis_loops"] = [d for d, k in zip(R["geis_loops"], keep) if k]
    out["geis_hold_dfs"] = [d for d, k in zip(R["geis_hold_dfs"], keep) if k]
    out["geis_df"] = gdf[keep].reset_index(drop=True)
    log_fn(f"   [note] series at one level: {keep.sum()} of {len(gdf)} spectra get a per-spectrum fit and figure ({how})")
    return out
