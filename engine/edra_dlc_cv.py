"""
edra_dlc_cv.py
=============
Double-layer capacitance from cyclic voltammograms: the one calculation every
experiment uses, whatever its method.

A CV set is one pass through all scan rates (one repeat of a CV step). For every
set:

  1. THE SCAN RATES are those the file itself records, one per sequence (Ns).
     The option SCAN_RATES is used only for a file that records none (data
     converted from NOVA). All of them are fitted, unless DLC_SCAN_RATES names
     the ones to fit.

  2. THE POTENTIAL the current is read at (DLC_CV_EVAL_MODE):
       cycle_midpoint   the middle of the set's own potential window (default)
       common_midpoint  the middle of the window all sets share
       non_faradaic     the potential where the fitted line passes closest to
                        the origin (least faradaic current)
     or DLC_EVAL_POTENTIAL_V, a fixed potential for every set.

  3. THE CURRENT of the anodic and of the cathodic sweep at that potential, each
     by a straight line through the samples within +/- DLC_CV_WINDOW_MV of it.
     A sweep is a monotonic run of the potential. Where several runs of one
     direction pass the potential (a CV that starts and ends in the middle of
     its window does), the run that has been sweeping longest when it gets
     there is used: its current has settled. Of two equal ones, the later.

  4. THE CAPACITANCE: I_cap = |I_a - I_c| / 2 against scan rate; the slope of
     the straight line, divided by the electrode area. Reported with its
     standard error, R2, the intercept (zero for an ideal capacitor) and the
     slope of the line forced through the origin.

`analyse(cv_parts, cfg)` returns one row per set. "before" is the last set
recorded before the cell was first put under load, "after" the last set of the
experiment.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edra_analysis import C


def _cfg_get(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


DLC_CV_WINDOW_MV = _cfg_get("DLC_CV_WINDOW_MV", 5.0)
DLC_CV_MIN_PTS = _cfg_get("DLC_CV_MIN_PTS", 3)
DLC_CV_SHOW_ZERO = _cfg_get("DLC_CV_SHOW_ZERO_INTERCEPT", True)
DLC_CV_EVAL_MODE = _cfg_get("DLC_CV_EVAL_MODE", "cycle_midpoint")
DLC_CV_AUTO_GRID_N = _cfg_get("DLC_CV_AUTO_GRID_N", 81)          # candidate potentials
DLC_CV_AUTO_EDGE_FRAC = _cfg_get("DLC_CV_AUTO_EDGE_FRAC", 0.12)  # trim near the vertices
DLC_CV_AUTO_BAND_MV = _cfg_get("DLC_CV_AUTO_BAND_MV", 40.0)      # smoothing band

E_NAMES = ("Ewe/V", "<Ewe>/V", "<Ewe/V>")
I_NAMES = ("<I>/mA", "I/mA")

_EVAL_MODE_ALIASES = {
    "common_midpoint": "common_midpoint", "common": "common_midpoint",
    "cycle_midpoint": "cycle_midpoint", "window_midpoint": "cycle_midpoint",
    "per_loop_midpoint": "cycle_midpoint", "loop_midpoint": "cycle_midpoint",
    "non_faradaic": "non_faradaic", "nonfaradaic": "non_faradaic",
    "non-faradaic": "non_faradaic", "auto": "non_faradaic",
}
_EVAL_MODE_LABEL = {
    "fixed": "fixed potential",
    "common_midpoint": "middle of the potential window all CV sets share",
    "cycle_midpoint": "middle of each CV set's own potential window",
    "non_faradaic": "the potential with the least faradaic current, found per CV set",
}


# ─────────────────────────────────────────────────────────────────
#  reading one CV set
# ─────────────────────────────────────────────────────────────────
def _column(df, names):
    for c in names:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    return np.full(len(df), np.nan)


def monotonic_runs(E) -> list:
    """The sweeps of a voltammogram: [(first, last + 1, direction), ...] of every
    stretch in which the potential moves one way (direction +1 anodic, -1 cathodic)."""
    d = np.sign(np.diff(E))
    for i in range(1, len(d)):                  # a flat step keeps the direction
        if d[i] == 0:
            d[i] = d[i - 1]
    runs, a = [], 0
    for i in range(1, len(d)):
        if d[i] != d[i - 1]:
            runs.append((a, i + 1, d[i - 1]))
            a = i
    if len(d):
        runs.append((a, len(E), d[-1]))
    return [(a, b, s) for a, b, s in runs if b - a >= 3 and s != 0]


def branch_current(E, I, runs, e, direction, half_window_V=None, min_pts=None) -> float:
    """The current at potential `e` on the sweep of one direction (see point 3
    of the module docstring)."""
    hw = DLC_CV_WINDOW_MV / 1000.0 if half_window_V is None else half_window_V
    need = DLC_CV_MIN_PTS if min_pts is None else min_pts
    best, best_d = None, -1.0
    for a, b, s in runs:
        if s != direction:
            continue
        lo, hi = np.nanmin(E[a:b]), np.nanmax(E[a:b])
        if not (lo - hw <= e <= hi + hw):
            continue
        swept = abs(e - E[a])                   # how far the sweep has come when it reaches e
        if swept >= best_d - 1e-9:              # ">=": of two equal ones, the later
            best, best_d = (a, b), max(swept, best_d)
    if best is None:
        return np.nan
    a, b = best
    Ee, Ii = E[a:b], I[a:b]
    ok = np.isfinite(Ee) & np.isfinite(Ii)
    Ee, Ii = Ee[ok], Ii[ok]
    near = np.abs(Ee - e) <= hw
    if near.sum() >= max(2, need) and np.ptp(Ee[near]) > 0:
        k, c = np.polyfit(Ee[near], Ii[near], 1)
        return float(k * e + c)
    if len(Ee) < 2:
        return np.nan
    o = np.argsort(Ee)
    return float(np.interp(e, Ee[o], Ii[o]))


def _sequences(df, n_rates) -> dict:
    """{Ns: (E, I, runs)} of every scan rate of a set that holds a full cycle."""
    E, I = _column(df, E_NAMES), _column(df, I_NAMES)
    ns = (pd.to_numeric(df["Ns"], errors="coerce").fillna(0).astype(int).to_numpy()
          if "Ns" in df.columns else np.zeros(len(df), int))
    out = {}
    for k in range(n_rates):
        m = ns == k
        if m.sum() < 6:
            continue
        runs = monotonic_runs(E[m])
        if {s for _, _, s in runs} >= {1, -1}:
            out[k] = (E[m], I[m], runs)
    return out


def window(df, n_rates=None):
    """(low, high) of the potential window every scan rate of the set covers."""
    E = _column(df, E_NAMES)
    if "Ns" not in df.columns or n_rates is None:
        return (float(np.nanmin(E)), float(np.nanmax(E))) if np.isfinite(E).any() else (np.nan, np.nan)
    seq = _sequences(df, n_rates)
    if not seq:
        return (float(np.nanmin(E)), float(np.nanmax(E))) if np.isfinite(E).any() else (np.nan, np.nan)
    return (float(max(np.nanmin(v[0]) for v in seq.values())),
            float(min(np.nanmax(v[0]) for v in seq.values())))


def icap_at(df, rates, include, e) -> np.ndarray:
    """I_cap = |I_a - I_c| / 2 (mA) at potential `e`, one value per scan rate
    (NaN for a rate that is not fitted or not recorded)."""
    out = np.full(len(rates), np.nan)
    if not np.isfinite(e):
        return out
    for k, (E, I, runs) in _sequences(df, len(rates)).items():
        if float(rates[k]) not in include:
            continue
        ia = branch_current(E, I, runs, e, 1)
        ic = branch_current(E, I, runs, e, -1)
        if np.isfinite(ia) and np.isfinite(ic):
            out[k] = abs(ia - ic) / 2.0
    return out


def fit_dlc(scan_rates_mV, icap_mA, area) -> dict:
    """Fit I_cap = slope * v (+ b). The scan rate is taken in V/s, so slope / area
    is mF cm-2 directly."""
    nan = dict(DLC_mF_cm2=np.nan, DLC_SE_mF_cm2=np.nan, R2=np.nan, intercept_mA=np.nan, n_pts=0,
               DLC0_mF_cm2=np.nan, slope=np.nan, slope0=np.nan)
    sr = np.asarray(scan_rates_mV, float)
    im = np.asarray(icap_mA, float)
    v = np.isfinite(sr) & np.isfinite(im)
    x, y = sr[v] * 1e-3, im[v]
    if v.sum() < 2:
        return nan
    slope, intercept = np.polyfit(x, y, 1)
    res = y - (slope * x + intercept)
    ss_res, ss_tot = float(np.sum(res ** 2)), float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    n = len(x)
    sxx = float(np.sum((x - x.mean()) ** 2))
    se = np.sqrt(ss_res / (n - 2)) / np.sqrt(sxx) if n > 2 and sxx > 0 else np.nan
    slope0 = float(np.sum(x * y) / np.sum(x * x)) if np.sum(x * x) > 0 else np.nan
    return dict(DLC_mF_cm2=float(slope / area), DLC_SE_mF_cm2=float(se / area) if np.isfinite(se) else np.nan,
                R2=float(r2) if np.isfinite(r2) else np.nan, intercept_mA=float(intercept), n_pts=int(n),
                DLC0_mF_cm2=float(slope0 / area) if np.isfinite(slope0) else np.nan,
                slope=float(slope), slope0=slope0)


def nonfaradaic_potential(df, rates, include, area):
    """The potential of a set at which the fitted line passes closest to the
    origin: (E, (band_low, band_high), intercept there). The intercept is
    smoothed over DLC_CV_AUTO_BAND_MV so that one noisy potential cannot win."""
    lo, hi = window(df, len(rates))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return np.nan, (np.nan, np.nan), np.nan
    span = hi - lo
    lo, hi = lo + DLC_CV_AUTO_EDGE_FRAC * span, hi - DLC_CV_AUTO_EDGE_FRAC * span
    if hi <= lo:
        return np.nan, (np.nan, np.nan), np.nan
    grid = np.linspace(lo, hi, int(DLC_CV_AUTO_GRID_N))
    b = np.full(grid.size, np.nan)
    k = np.full(grid.size, np.nan)
    for j, e in enumerate(grid):
        fit = fit_dlc(rates, icap_at(df, rates, include, e), area)
        b[j], k[j] = fit["intercept_mA"], fit["slope"]
    ab = np.abs(b)
    if not np.isfinite(ab).any():
        return np.nan, (np.nan, np.nan), np.nan
    w = max(1, int(round((DLC_CV_AUTO_BAND_MV / 1000.0) / np.median(np.diff(grid)))))
    smooth = np.convolve(np.nan_to_num(ab, nan=np.nanmax(ab)), np.ones(w) / w, mode="same")
    smooth[~(k > 0)] = np.inf
    if not np.isfinite(smooth).any():
        smooth = np.where(np.isfinite(ab), ab, np.inf)
    j = int(np.argmin(smooth))
    half = DLC_CV_AUTO_BAND_MV / 2000.0
    return float(grid[j]), (float(grid[j]) - half, float(grid[j]) + half), float(b[j])


# ─────────────────────────────────────────────────────────────────
#  every CV set of an experiment
# ─────────────────────────────────────────────────────────────────
def resolve_mode(cfg):
    """(mode, fixed potential or None) from the configuration."""
    if getattr(cfg, "dlc_e_eval_V", None) is not None:
        return "fixed", float(cfg.dlc_e_eval_V)
    raw = str(getattr(cfg, "dlc_eval_mode", None) or DLC_CV_EVAL_MODE).strip().lower()
    mode = _EVAL_MODE_ALIASES.get(raw)
    if mode is None:
        print(f"   [warn] DLC_CV_EVAL_MODE = '{raw}' is not known; using 'cycle_midpoint'. "
              "Known: 'cycle_midpoint', 'common_midpoint', 'non_faradaic'.")
        mode = "cycle_midpoint"
    return mode, None


def rates_of(part, cfg):
    """(scan rates in the order of Ns, the rates that are fitted, where they come from)."""
    own = [float(r) for r in (getattr(part, "scan_rates", None) or [])]
    asked = [float(r) for r in (getattr(cfg, "scan_rates", None) or [])]
    rates, source = (own, "file") if own else (asked, "SCAN_RATES")
    chosen = getattr(cfg, "dlc_scan_rates", None)
    include = ({float(r) for r in chosen} & set(rates)) if chosen else set(rates)
    return rates, include, source


def analyse(cv_parts, cfg, t0=None, first_load=None, log_fn=print) -> pd.DataFrame:
    """One row per CV set (see the module docstring). `t0` is the time zero of
    `elapsed_h`; `first_load` the moment the cell was first put under load."""
    sets = [p for p in cv_parts if p.df is not None and len(p.df) >= 6]
    if not sets:
        return pd.DataFrame()
    mode, fixed = resolve_mode(cfg)
    how = f"fixed potential {fixed:+.3f} V" if mode == "fixed" else _EVAL_MODE_LABEL[mode]
    log_fn(f"[DLC] capacitance from {len(sets)} CV set(s); current read at: {how}")
    area = float(cfg.electrode_area_cm2)

    prepared = []
    for p in sets:
        rates, include, source = rates_of(p, cfg)
        lo, hi = window(p.df, len(rates)) if rates else (np.nan, np.nan)
        prepared.append((p, rates, include, source, lo, hi))
    shared = {(tuple(r), tuple(sorted(i)), s) for _, r, i, s, _, _ in prepared}
    for rates, include, source in sorted(shared):
        log_fn(f"[DLC] scan rates ({'from the CV file' if source == 'file' else 'option SCAN_RATES'}): "
               f"{', '.join(f'{r:g}' for r in rates)} mV s-1"
               + ("" if set(include) == set(rates)
                  else f"; fitted on {', '.join(f'{r:g}' for r in include)}"))

    common = np.nan
    if mode == "common_midpoint":
        los = [lo for *_, lo, hi in prepared if np.isfinite(lo)]
        his = [hi for *_, lo, hi in prepared if np.isfinite(hi)]
        if los and max(los) < min(his):
            common = (max(los) + min(his)) / 2.0
        else:
            log_fn("[DLC] WARNING: the CV sets share no potential window; no capacitance at a common potential.")

    if t0 is None:
        t0 = min(p.t_start for p in sets if p.t_start is not None)
    rows = []
    for k, (p, rates, include, source, lo, hi) in enumerate(prepared, 1):
        band, note = (np.nan, np.nan), ""
        if not rates:
            e, note = np.nan, "no scan rates: set SCAN_RATES"
        elif mode == "fixed":
            e = fixed
        elif mode == "common_midpoint":
            e = common
        elif mode == "cycle_midpoint":
            e = (lo + hi) / 2.0
        else:
            e, band, _ = nonfaradaic_potential(p.df, rates, include, area)
        inside = np.isfinite(e) and np.isfinite(lo) and lo <= e <= hi
        if rates and np.isfinite(e) and not inside:
            note = f"{e:+.3f} V is outside the window of this set"
        icap = icap_at(p.df, rates, include, e if inside else np.nan) if rates else np.array([])
        fit = fit_dlc(rates, icap, area) if rates else fit_dlc([], [], area)
        recorded = (sorted(set(pd.to_numeric(p.df["Ns"], errors="coerce").dropna().astype(int)))
                    if "Ns" in p.df.columns else [0])
        if rates and len(recorded) < len(rates):
            note = "; ".join(filter(None, [note, f"only {len(recorded)} of {len(rates)} scan rates recorded"]))
        if rates and fit["n_pts"] < 2:
            note = "; ".join(filter(None, [note, "fewer than 2 usable scan rates"]))
        rows.append({
            "set": k, "loop": k, "step": int(p.step), "file": p.file, "repeat": int(p.cycle),
            "which": "", "datetime": p.t_start,
            "elapsed_h": (p.t_start - t0).total_seconds() / 3600.0 if p.t_start is not None else np.nan,
            "E_eval_V": e if inside else np.nan, "band_lo_V": band[0], "band_hi_V": band[1],
            "E_lo_V": lo, "E_hi_V": hi, "Ewe_range_V": hi - lo,
            "sr_arr": np.asarray(rates, float), "icap_arr": np.asarray(icap, float), **fit, "note": note})
    df = pd.DataFrame(rows)
    # before the first load, and at the end
    if first_load is not None and pd.notna(first_load):
        before = df.index[pd.to_datetime(df["datetime"]) < pd.Timestamp(first_load)]
    else:
        before = df.index[:0]
    if len(before):
        df.loc[before[-1], "which"] = "initial"
    if len(df) and df["which"].iloc[-1] == "" and (len(before) or len(df) > 1):
        df.loc[df.index[-1], "which"] = "final"
    if len(df) == 1 and not len(before):
        df.loc[df.index[0], "which"] = "final"
    for _, r in df.iterrows():
        tag = f" ({r['which']})" if r["which"] else ""
        if np.isfinite(r["DLC_mF_cm2"]):
            log_fn(f"  CV set {int(r['set'])}{tag}, step {int(r['step']):02d} repeat {int(r['repeat'])}: "
                   f"{r['DLC_mF_cm2']:.4f} ± {r['DLC_SE_mF_cm2']:.4f} mF cm-2 at {r['E_eval_V']:+.3f} V "
                   f"(R2 {r['R2']:.4f}, {int(r['n_pts'])} rates)" + (f"   [!] {r['note']}" if r["note"] else ""))
        else:
            log_fn(f"  CV set {int(r['set'])}{tag}, step {int(r['step']):02d} repeat {int(r['repeat'])}: "
                   f"no capacitance" + (f" ({r['note']})" if r["note"] else ""))
    df.attrs["eval_how"] = how
    df.attrs["eval_mode"] = mode
    return df


# ─────────────────────────────────────────────────────────────────
#  figures
# ─────────────────────────────────────────────────────────────────
def fig_fit(row):
    """Current against scan rate of one CV set, with the fitted line."""
    sr = np.asarray(row["sr_arr"], float)
    im = np.asarray(row["icap_arr"], float)
    v = np.isfinite(sr) & np.isfinite(im)
    if v.sum() < 2:
        return None
    x, y = sr[v], im[v]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.scatter(x, y, s=55, c=C["CO"], zorder=5, edgecolors="k", linewidths=0.5,
               label="$I_{cap}=|I_a-I_c|/2$")
    xs = np.linspace(0, x.max() * 1.05, 100)
    ax.plot(xs, row["slope"] * xs * 1e-3 + row["intercept_mA"], "-", c=C["J"], lw=1.8,
            label=f"line: {row['DLC_mF_cm2']:.3f}±{row['DLC_SE_mF_cm2']:.3f} mF cm⁻²")
    if DLC_CV_SHOW_ZERO and np.isfinite(row["slope0"]):
        ax.plot(xs, row["slope0"] * xs * 1e-3, "--", c=C["COND"], lw=1.4,
                label=f"through the origin: {row['DLC0_mF_cm2']:.3f} mF cm⁻²")
    ax.set_xlabel("Scan rate ν (mV s⁻¹)")
    ax.set_ylabel("$I_{cap}$ (mA)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=min(0, y.min()))
    ax.grid(True, alpha=0.25, lw=0.6)
    at = f"read at {row['E_eval_V']:+.3f} V" if np.isfinite(row["E_eval_V"]) else ""
    ax.set_title(f"CV set {int(row['set'])}: capacitance fit  ({at})")
    ax.text(0.03, 0.97, f"R² = {row['R2']:.4f}\nintercept = {row['intercept_mA']:+.4f} mA\n"
            f"n = {int(row['n_pts'])} rates", transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return fig


def fig_trend(df):
    """The capacitance of every CV set against time."""
    v = df[np.isfinite(df["DLC_mF_cm2"])]
    if len(v) < 2:
        return None
    x = v["elapsed_h"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x, v["DLC_mF_cm2"], yerr=v["DLC_SE_mF_cm2"], fmt="o-", c=C["CO"], ms=6, lw=1.5, capsize=3,
                label="slope of the fitted line")
    if DLC_CV_SHOW_ZERO and np.isfinite(v["DLC0_mF_cm2"]).any():
        ax.plot(x, v["DLC0_mF_cm2"], "s--", c=C["COND"], ms=5, lw=1.3, label="line through the origin")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Capacitance (mF cm⁻²)")
    ax.set_title("Double-layer capacitance from the CV sets")
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend()
    for _, r in v.iterrows():
        if np.isfinite(r["R2"]) and r["R2"] < 0.98:
            ax.annotate(f"R²={r['R2']:.2f}", (r["elapsed_h"], r["DLC_mF_cm2"]), textcoords="offset points",
                        xytext=(0, 10), fontsize=7, color="crimson", ha="center")
    fig.tight_layout()
    return fig


def make_figures(df) -> dict:
    """{name: figure}: the trend over the experiment and the fit of every set."""
    figs = {}
    if df is None or df.empty:
        return figs
    trend = fig_trend(df)
    if trend is not None:
        figs["803_DLC_CV_trend"] = trend
    for _, row in df.iterrows():
        fig = fig_fit(row)
        if fig is not None:
            figs[f"851_DLC_CV_fit_set{int(row['set']):02d}"] = fig
    return figs


# ─────────────────────────────────────────────────────────────────
#  tables
# ─────────────────────────────────────────────────────────────────
def write_tables(df, out_dir: str, log_fn=print) -> None:
    """802_CVA_DLC.csv (every set, with its fit) and 802_CVA_DLC_bookends.txt
    (the capacitance before and after, in words)."""
    if df is None or df.empty:
        return
    keep = ["set", "which", "step", "repeat", "file", "datetime", "elapsed_h", "E_eval_V", "E_lo_V", "E_hi_V",
            "DLC_mF_cm2", "DLC_SE_mF_cm2", "R2", "intercept_mA", "DLC0_mF_cm2", "n_pts", "note"]
    t = df[[c for c in keep if c in df.columns]].copy()
    rates = sorted({float(r) for a in df["sr_arr"] for r in np.asarray(a, float)})
    for r in rates:
        t[f"Icap_mA_at_{r:g}_mV_s"] = [
            (float(ic[list(np.asarray(sr, float)).index(r)])
             if r in list(np.asarray(sr, float)) and len(ic) == len(sr) else np.nan)
            for sr, ic in zip(df["sr_arr"], df["icap_arr"])]
    path = os.path.join(out_dir, "802_CVA_DLC.csv")
    t.to_csv(path, index=False, float_format="%.6g")
    log_fn(f"   [done] wrote {os.path.basename(path)}")

    ends = df[df["which"].isin(["initial", "final"])]
    path = os.path.join(out_dir, "802_CVA_DLC_bookends.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("DOUBLE-LAYER CAPACITANCE FROM THE CYCLIC VOLTAMMOGRAMS\n")
        fh.write("=" * 62 + "\n")
        fh.write("I_cap = |I_a - I_c| / 2 against scan rate; capacitance = slope / area.\n")
        fh.write(f"Current read at: {df.attrs.get('eval_how', '?')},\n"
                 f"by a straight line through the samples within ±{DLC_CV_WINDOW_MV:g} mV.\n")
        fh.write("initial = the last CV set before the cell was put under load; final = the last CV set.\n\n")
        for _, r in ends.iterrows():
            fh.write(f"{r['which']:>8}: DLC = {r['DLC_mF_cm2']:.4f} mF/cm^2 at E = {r['E_eval_V']:+.3f} V "
                     f"(window {r['Ewe_range_V'] * 1000:.0f} mV)\n")
        vals = {r["which"]: r["DLC_mF_cm2"] for _, r in ends.iterrows()}
        d0, d1 = vals.get("initial", np.nan), vals.get("final", np.nan)
        if np.isfinite(d0) and np.isfinite(d1) and d0 != 0:
            fh.write(f"\n   change: {d1 - d0:+.4f} mF/cm^2 ({100 * (d1 - d0) / d0:+.1f} %)\n")
        fh.write("\nEvery CV set:\n")
        fh.write(f"{'set':>4} {'step':>4} {'rep':>4} {'t/h':>8} {'E/V':>8} {'DLC':>9} {'±SE':>8} {'R2':>7} "
                 f"{'b/mA':>9} {'DLC0':>9} {'n':>3}\n")
        for _, r in df.iterrows():
            fh.write(f"{int(r['set']):>4} {int(r['step']):>4} {int(r['repeat']):>4} {r['elapsed_h']:>8.2f} "
                     f"{r['E_eval_V']:>+8.3f} {r['DLC_mF_cm2']:>9.4f} {r['DLC_SE_mF_cm2']:>8.4f} {r['R2']:>7.4f} "
                     f"{r['intercept_mA']:>+9.4f} {r['DLC0_mF_cm2']:>9.4f} {int(r['n_pts']):>3}"
                     + (f"   {r['note']}" if r["note"] else "") + "\n")
    log_fn(f"   [done] wrote {os.path.basename(path)}")
