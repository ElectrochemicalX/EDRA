"""
edra_oscillation.py
==================
Oscillation analysis for galvanostatic CO2 electrolysis: links the selectivity
oscillation seen in the GC/FE record to the impedance evolution seen in the DRT.

WHAT THIS MODULE ANSWERS
------------------------
When a cell at constant current starts swinging between CO and H2, the raw
questions are: how fast is the swing, is it growing, and what is the impedance
doing while it happens?  A single number like R_pol cannot answer the last one,
because during an oscillation resistance MOVES BETWEEN TIMESCALES rather than
simply growing.  So everything here is organised around resolving the DRT into
frequency bands and tracking each band separately.

FIGURES AND TABLES PRODUCED
---------------------------
  701_oscillation_overview   FE, band resistances, DRT map and R_inf vs FE_H2 on
                            one time axis -- the summary figure.
  602_DRT_map                the DRT time-frequency map on its own, large, with
                            unmeasured regions greyed rather than shown black.
  702_DRT_peak_shift         DRT before / during / after each oscillation, plus
                            the centroid shift and resistance redistribution.
  701_oscillation_summary.txt   periods, amplitudes, band table, correlations.
  701_oscillation_bands.csv     per-spectrum band resistances + centroids + FE.
  702_DRT_peak_shift_table.txt  the per-cycle shift numbers.

METHOD NOTES THAT MATTER FOR PUBLICATION
----------------------------------------
* Band edges are found from the MINIMA of the mean DRT of this run, not
  hard-coded.  Different cells resolve different peaks, and a band edge that
  falls on the flank of a peak makes the integral depend on peak position.
  Set OSC_BANDS in settings.py to override.
* Peak position is reported as the CENTROID of gamma over ln(tau) within a
  band, not as the argmax.  DRT peaks are broad and often carry shoulders, so
  argmax jumps around between adjacent spectra and manufactures scatter that
  looks like physics.  The centroid is stable.
* Cycles whose FE excursion is below OSC_MIN_AMPLITUDE_PCT are reported but
  excluded from the means, and labelled "cycle 0".  A start-up transient looks
  like an oscillation to a peak finder but is not one, and keeping it visible as
  a control is more convincing than silently dropping it.
* The DRT map masks out-of-band points instead of plotting them as zero.  A
  black wedge at the top of the map reads as a real feature; it is missing data.
* gamma height depends on the regularisation, so the lambda spread across the
  run is reported.  A large spread means peak heights moved because the fit
  moved, and the evolution figure should be re-run at fixed lambda.

Nothing here fits an equivalent circuit.  Band integrals are model-free, which
is the point: an ECM that picks 2 arcs for one spectrum and 3 for the next puts
a step in the parameter-vs-time plot that belongs to the model, not the cell.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import fit_cache


# ═════════════════════════════════════════════════════════════════
#  settings access
# ═════════════════════════════════════════════════════════════════
def _cfg(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


PHASE_COLOURS = {"before": "#4C4C9D", "during": "#D55E00", "after": "#009E73"}
# Fallback categorical set; overridden by publication_style shade families when
# available (one hue per physical quantity, shades = ordering within it).
BAND_COLOURS = ["#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8B4789", "#666666"]
COL_CO, COL_H2, COL_E, COL_EIR = "#a61c3c", "#8e44ad", "#222222", "#9467BD"
MAP_CMAP = "magma"
try:
    import publication_style as _ps
    if hasattr(_ps, "shades"):
        # selectivity family: CO dark, H2 stays Okabe-Ito blue for continuity
        COL_CO = _ps.shades("selectivity", 3)[2]
        COL_E, COL_EIR = _ps.shades("potential", 3)[2], _ps.shades("potential", 3)[0]
        def _band_colours(n):
            # split slow (transport-side) and fast (interfacial-side) bands
            # into two hue families at the midpoint; the oscillation analysis
            # itself showed the two halves move in opposite directions.
            return _ps.band_shades(n, split=max(1, n // 2))

        def _band_lw(n):
            # Widths matched to the shades, lightest = thickest. A pale line and
            # a dark line of equal width do not read as equally present; this
            # equalises perceived weight without compressing the ramp.
            return _ps.band_line_widths(n)
except Exception:
    pass
if "_band_colours" not in dir():
    def _band_colours(n):
        return (BAND_COLOURS * (1 + n // len(BAND_COLOURS)))[:n]

# Wrap whatever _band_colours ended up being, so a fixed-band palette is used
# by the map, the overview, the animation and the shift figures alike -- they
# all call this one function, and a band that changes colour between figures is
# as confusing as one that changes edges.
_band_colours_auto = _band_colours


def _asr():
    """(factor, unit) that turn ohm into what the figures show: ohm cm2 with the
    electrode area, as in the figures of the spectra (60_...), or ohm when the
    results are not referred to the area."""
    try:
        import edra_spectrum_figure as SF
        area, norm = SF._settings()
    except Exception:
        area, norm = 1.0, False
    return (float(area) if norm else 1.0), (r"$\Omega$ cm$^2$" if norm else r"$\Omega$")


def windows(grid, G, log_fn=print):
    """The frequency windows of the analysis as (f_lo, f_hi, name): the fixed
    windows of the settings (OSC_FIXED_BANDS), or OSC_BANDS, or windows cut at
    the minima of the mean DRT of this run. Every figure and table that sums
    the DRT over a range of frequencies uses these."""
    return (resolve_fixed_bands(grid, _cfg("OSC_FIXED_BANDS", None), log_fn)
            or _cfg("OSC_BANDS", None)
            or auto_bands(grid, G, max_bands=int(_cfg("OSC_MAX_BANDS", 5))))


def _range_name(lo, hi) -> str:
    """The name of a window that has none: its range."""
    return f"{lo:.2g}-{hi:.2g} Hz"


def band_text(name, lo, hi) -> str:
    """The legend entry of a frequency window: its name, with the range only
    when the name does not already give it ("0.1-2 Hz", not "0.1-2 Hz 0.1-2 Hz")."""
    nm = str(name)
    if "hz" in nm.lower():
        return nm.replace(">=", "≥ ").replace("-", "–")
    return f"{nm} ({lo:.3g}–{hi:.3g} Hz)"


def _band_colours(n):                                    # noqa: F811
    if _FIXED_BAND_COLOURS and len(_FIXED_BAND_COLOURS) == n:
        return list(_FIXED_BAND_COLOURS)
    return _band_colours_auto(n)
if "_band_lw" not in dir():
    def _band_lw(n):
        return [2.3 - (2.3 - 0.95) * i / max(1, n - 1) for i in range(n)]


# ═════════════════════════════════════════════════════════════════
#  1.  gamma on a common grid
# ═════════════════════════════════════════════════════════════════
def build_gamma_matrix(drt_list, n_grid: int = 400):
    """Resample every DRT onto one log-frequency grid.

    Returns (grid_Hz, G, ok) where G has one row per spectrum and NaN wherever
    that spectrum had no measured data -- masking rather than zero-filling, so
    the map cannot show absence of data as a black band of "no resistance".
    """
    fs = [d for d in drt_list if d is not None and len(np.asarray(d["f"])) > 5]
    if not fs:
        return None, None, None
    lo = max(np.nanmin([np.nanmin(d.get("f_meas", (np.nan,))[0]) for d in fs]), 1e-3)
    hi = np.nanmedian([d.get("f_meas", (np.nan, np.nan))[1] for d in fs])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = np.nanmin([np.nanmin(d["f"]) for d in fs])
        hi = np.nanmax([np.nanmax(d["f"]) for d in fs])
    grid = np.logspace(np.log10(lo), np.log10(hi), n_grid)
    rows, ok = [], []
    for d in drt_list:
        if d is None:
            rows.append(np.full(n_grid, np.nan))
            ok.append(False)
            continue
        f = np.asarray(d["f"], float)
        g = np.asarray(d["gamma"], float)
        s = np.argsort(f)
        y = np.interp(np.log10(grid), np.log10(f[s]), g[s],
                      left=np.nan, right=np.nan)
        fl, fh = d.get("f_meas", (np.nan, np.nan))
        if np.isfinite(fl) and np.isfinite(fh):
            y[(grid < fl) | (grid > fh)] = np.nan     # mask extrapolation
        rows.append(y)
        ok.append(True)
    return grid, np.asarray(rows), np.asarray(ok)


# ═════════════════════════════════════════════════════════════════
#  2.  band edges from the data
# ═════════════════════════════════════════════════════════════════
# ── fixed frequency bands ────────────────────────────────────────────────
# Auto-detected bands are cut at the minima of THIS run's mean DRT, so their
# edges move from run to run and, in an animation, the comparison the viewer
# is being invited to make ("this band grew") is confounded with the band
# itself having moved. Fixed bands trade a little per-run optimality for the
# ability to compare frames and runs directly, which is what an animation is
# for. Configure with OSC_FIXED_BANDS in settings.py.
_FIXED_BAND_COLOURS: list | None = None
_FIXED_BAND_ROLES: list | None = None     # optional "role" per fixed band (animation)


def resolve_fixed_bands(grid, spec=None, log_fn=print):
    """Turn the OSC_FIXED_BANDS dict form into internal (lo, hi, name) tuples.

    `grid` is in Hz (band_metrics integrates over ln(1/(2*pi*f))), so the
    f_min_hz / f_max_hz values are used directly with no conversion.

    An open upper edge (f_max_hz = None) is resolved to the top of the measured
    grid rather than left as None, and every edge is clipped to the grid. A band
    lying wholly outside the measured window is DROPPED with a warning: kept, it
    would integrate to NaN and render as a permanently empty bar in the
    animation, which reads as "this process vanished" rather than "this band was
    never measured".
    """
    global _FIXED_BAND_COLOURS, _FIXED_BAND_ROLES
    if not spec:
        _FIXED_BAND_COLOURS = None
        _FIXED_BAND_ROLES = None
        return None

    grid = np.asarray(grid, dtype=float)
    g_lo, g_hi = float(np.nanmin(grid)), float(np.nanmax(grid))

    bands, colours, roles, dropped, clipped = [], [], [], [], []
    for i, entry in enumerate(spec, 1):
        role = ""
        if isinstance(entry, dict):
            lo = entry.get("f_min_hz")
            hi = entry.get("f_max_hz")
            name = str(entry.get("label") or "")
            colour = entry.get("color")
            role = str(entry.get("role") or "")
        else:                                    # (lo, hi, name) tuple form
            lo, hi = entry[0], entry[1]
            name = str(entry[2]) if len(entry) > 2 else ""
            colour = entry[3] if len(entry) > 3 else None
        lo = g_lo if lo is None else float(lo)
        hi = g_hi if hi is None else float(hi)
        name = name or _range_name(lo, hi)              # a window is named by its frequencies, never numbered
        # Order matters: an open-topped band (f_max_hz = None) resolves its
        # upper edge to the grid maximum, so a band starting above the measured
        # window ends up with hi <= lo. Reporting that as "upper edge <= lower"
        # would send you looking for a typo in the band definition instead of
        # at the frequency range you actually measured.
        if hi <= g_lo or lo >= g_hi:
            dropped.append(f"{name} ({lo:g}-{hi:g} Hz lies outside the measured "
                           f"{g_lo:.3g}-{g_hi:.3g} Hz window)")
            continue
        if hi <= lo:
            dropped.append(f"{name} (upper edge <= lower edge)")
            continue
        lo_c, hi_c = max(lo, g_lo), min(hi, g_hi)
        if (lo_c, hi_c) != (lo, hi):
            clipped.append(f"{name} -> {lo_c:.3g}-{hi_c:.3g} Hz")
        bands.append((lo_c, hi_c, name))
        colours.append(colour)
        roles.append(role)

    if not bands:
        log_fn("   [osc] OSC_FIXED_BANDS left no band inside the measured "
               "window; falling back to auto-detected bands")
        _FIXED_BAND_COLOURS = None
        _FIXED_BAND_ROLES = None
        return None

    _FIXED_BAND_COLOURS = (colours if all(c for c in colours) else None)
    _FIXED_BAND_ROLES = (roles if any(roles) else None)
    log_fn(f"   [osc] fixed frequency bands ({len(bands)}): "
           + ", ".join(f"{nm} [{lo:g}-{hi:g} Hz]" for lo, hi, nm in bands))
    if clipped:
        log_fn("   [osc] clipped to the measured window: " + "; ".join(clipped))
    if dropped:
        log_fn("   [osc] dropped: " + "; ".join(dropped))
    return bands


def auto_bands(grid, G, max_bands: int = 5, min_prom: float = 0.01):
    """Split the frequency axis at the MINIMA of the mean DRT.

    Peaks vary from cell to cell, and an edge sitting on a peak flank makes the
    band integral track peak position instead of peak size.  Cutting at minima
    keeps each window centred on one peak. The windows are named by their range.
    """
    from scipy.signal import find_peaks
    import warnings
    with warnings.catch_warnings():        # all-NaN columns are expected: they
        warnings.simplefilter("ignore")    # are frequencies no spectrum reached
        mean = np.nanmean(G, axis=0)
    good = np.isfinite(mean)
    if good.sum() < 20:
        return [(grid[0], grid[-1], _range_name(grid[0], grid[-1]))]
    m = np.where(good, mean, 0.0)
    pk, _ = find_peaks(m, prominence=min_prom)
    if len(pk) == 0:
        return [(grid[0], grid[-1], _range_name(grid[0], grid[-1]))]
    if len(pk) > max_bands:                       # keep the tallest
        pk = np.sort(pk[np.argsort(m[pk])[-max_bands:]])
    cuts = [grid[good].min()]
    for a, b in zip(pk[:-1], pk[1:]):
        cuts.append(grid[a + int(np.argmin(m[a:b]))])
    cuts.append(grid[good].max())
    return [(cuts[i], cuts[i + 1], _range_name(cuts[i], cuts[i + 1])) for i in range(len(cuts) - 1)]


def band_metrics(grid, G, bands):
    """Per spectrum, per band: resistance (integral of gamma d ln tau) and the
    centroid frequency.  Centroid rather than argmax -- see the module docstring.
    """
    lnt = np.log(1.0 / (2.0 * np.pi * grid))
    out = {}
    for lo, hi, name in bands:
        Rs, Fc = [], []
        for g in G:
            m = (grid >= lo) & (grid <= hi) & np.isfinite(g)
            if m.sum() < 5:
                Rs.append(np.nan)
                Fc.append(np.nan)
                continue
            gg = np.clip(g[m], 0, None)
            x = lnt[m]
            R = float(np.trapezoid(gg[::-1], x[::-1]))
            Rs.append(R)
            Fc.append(1.0 / (2 * np.pi * np.exp(
                float(np.trapezoid((gg * x)[::-1], x[::-1])) / R)) if R > 0 else np.nan)
        out[name + "_R"] = np.asarray(Rs)
        out[name + "_fc"] = np.asarray(Fc)
    return out


# ═════════════════════════════════════════════════════════════════
#  3.  cycle detection
# ═════════════════════════════════════════════════════════════════
# Why a peak of the FE of hydrogen is not counted as an oscillation cycle.
WHY_SMALL = "smaller than the threshold"
WHY_NO_RETURN = "a rise without a return (or a return without a rise): a change of level"
WHY_EDGE = "too close to the start or the end of the record"
WHY_INTERRUPTED = "follows an interruption of the hold"


def detect_cycles(t_h, fe_h2, prominence=None, min_sep_h=0.5,
                  min_amplitude=1.0, phase_offset_h=0.6,
                  interruptions=(), settle_h=0.0):
    """Find selectivity oscillations and define before/during/after sampling.

    Peaks are found on the DETRENDED FE_H2 trace, because the baseline usually
    drifts upward over a long hold and an un-detrended search finds only the late
    cycles.  Each peak is then given a uniform +-phase_offset_h pair of baseline
    points: uniform sampling keeps cycles comparable, whereas bracketing by the
    neighbouring minima fails whenever a minimum is shallow.

    A peak is an oscillation cycle when all of this holds:

    * its excursion, the peak above the mean of the two baseline points, is at
      least `min_amplitude` percentage points;
    * the FE rises by at least that much from the point before AND has come
      back by at least that much at the point after. A step up that stays up
      is a change of level, not an oscillation;
    * both baseline points lie inside the record;
    * the load was not interrupted between them. `interruptions` lists the
      stretches (start_h, end_h) in which the cell was away from the level of
      the series: a set of voltammograms, a rest, another current. The FE
      needs `settle_h` after such a stretch before it is a baseline again, so
      a peak whose window [t_before - settle_h, t_after] meets one is the
      answer of the cell to the procedure, not an oscillation of its own.

    The other peaks are kept and flagged `is_control=True`, with the reason in
    `why_not`, so that a start-up transient or the bump after each interruption
    can be shown as a negative control instead of being silently discarded.
    """
    from scipy.signal import find_peaks, detrend
    t = np.asarray(t_h, float)
    y = np.asarray(fe_h2, float)
    m = np.isfinite(t) & np.isfinite(y)
    t, y = t[m], y[m]
    if len(t) < 12:
        return pd.DataFrame(), np.nan
    dt = float(np.median(np.diff(t)))
    if prominence is None:
        prominence = max(0.5, 0.15 * np.nanstd(y))
    pk, _ = find_peaks(detrend(y), prominence=prominence,
                       distance=max(2, int(min_sep_h / max(dt, 1e-9))))
    if len(pk) == 0:
        return pd.DataFrame(), np.nan
    gaps = [(float(a), float(b)) for a, b in (g[:2] for g in (interruptions or ()))
            if np.isfinite(a) and np.isfinite(b)]
    settle_h = max(0.0, float(settle_h or 0.0))
    rows = []
    for i, p in enumerate(pk):
        tb, tp, ta = t[p] - phase_offset_h, t[p], t[p] + phase_offset_h
        hb = float(np.interp(tb, t, y))
        ha = float(np.interp(ta, t, y))
        amp = float(y[p] - 0.5 * (hb + ha))
        rise, back = float(y[p] - hb), float(y[p] - ha)
        if any(a <= ta and b >= tb - settle_h for a, b in gaps):
            why = WHY_INTERRUPTED
        elif tb < t[0] - 1e-9 or ta > t[-1] + 1e-9:
            why = WHY_EDGE
        elif amp < min_amplitude:
            why = WHY_SMALL
        elif min(rise, back) < min_amplitude:
            why = WHY_NO_RETURN
        else:
            why = ""
        rows.append(dict(cycle=i, t_before=tb, t_peak=tp, t_after=ta,
                         H2_before=hb, H2_peak=float(y[p]), H2_after=ha,
                         amplitude=amp, rise=rise, recovery=back,
                         is_control=bool(why), why_not=why))
    C = pd.DataFrame(rows)
    real = C[~C.is_control]
    period = float(np.mean(np.diff(real.t_peak))) if len(real) > 1 else np.nan
    # number real cycles 1..n, controls 0
    n = 0
    lab = []
    for _, r in C.iterrows():
        if r.is_control:
            lab.append(0)
        else:
            n += 1
            lab.append(n)
    C["label"] = lab
    return C, period


def interruptions(parts, control, level, t_first, t_last, t0, rest_s=60.0):
    """When the cell was away from the level of a series of spectra.

    `parts` are the parts of the experiment (ec_experiment.Part). Between the
    first and the last spectrum of the series (`t_first`, `t_last`), every set
    of voltammograms, every sweep, every rest of `rest_s` seconds or more and
    every hold or spectrum at another level is an interruption. A hold or a
    spectrum at the level of the series is not: a galvanostatic spectrum at the
    same current leaves the cell where it was. Returns [(start_h, end_h), ...]
    on the clock of `t0`, neighbours joined."""
    out = []
    try:
        level = float(level)
    except (TypeError, ValueError):
        level = np.nan
    tol = max(1e-9, 0.02 * abs(level)) if np.isfinite(level) else np.nan
    for q in parts or ():
        a, b = getattr(q, "t_start", None), getattr(q, "t_end", None)
        if a is None or b is None or pd.isna(a) or pd.isna(b) or b < t_first or a > t_last:
            continue
        if q.kind in ("cv", "lsv"):
            away = True
        elif q.kind == "rest":
            away = (b - a).total_seconds() >= rest_s
        else:
            lv = getattr(q, "level", np.nan)
            away = (q.control != control
                    or (np.isfinite(level) and lv is not None and np.isfinite(lv) and abs(float(lv) - level) > tol))
        if away:
            out.append(((a - t0).total_seconds() / 3600.0, (b - t0).total_seconds() / 3600.0))
    out.sort()
    joined = []
    for a, b in out:
        if joined and a <= joined[-1][1] + 5.0 / 60.0:
            joined[-1] = (joined[-1][0], max(joined[-1][1], b))
        else:
            joined.append((a, b))
    return joined


def lagged_correlation(x, y, dt_h, max_lag_h=1.5):
    """Best lag and r between two series on a common time base.

    Positive lag means x LEADS y.  Interpretation warning that belongs next to
    every number this returns: product gas reaches the GC only after the cell's
    dead volume has been swept, so an apparent impedance lead of a few minutes
    is within the measurement delay and is not evidence of causation.
    """
    from scipy.signal import detrend
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 12 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan
    x = detrend(x)
    y = detrend(y)
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    n = len(x)
    L = max(1, int(max_lag_h / max(dt_h, 1e-9)))
    best, rb = 0, 0.0
    r0 = float(np.corrcoef(x, y)[0, 1])
    for k in range(-L, L + 1):
        if k < 0:
            a, b = x[-k:], y[:n + k]
        elif k > 0:
            a, b = x[:n - k], y[k:]
        else:
            a, b = x, y
        if len(a) < 8:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if abs(r) > abs(rb):
            best, rb = k, r
    return best * dt_h, rb, r0


# ═════════════════════════════════════════════════════════════════
#  4.  figures
# ═════════════════════════════════════════════════════════════════

def _vmax(G, default_pct=99.0):
    """Upper colour limit for a DRT map, robust to a start-up transient.

    A plain percentile is NOT enough on a short run. If the first few spectra
    are large and the record is short, those values are a big fraction of the
    whole array and the percentile lands inside the transient: with 41 spectra a
    3-spectrum transient is 7 % of all values, so even p99 is set by it and
    every later spectrum renders black. (With 101 spectra it is 3 % and p99
    mostly escapes -- which is why the same code looked fine on a longer run.)

    So the ceiling is computed from the data AFTER any leading transient, while
    the figure still DISPLAYS every spectrum. That keeps the map honest -- no
    data is dropped -- and merely stops three settling spectra from choosing the
    scale for the other thirty-eight. The transient is then clipped, which the
    caption should say if the figure is published.

    Set OSC_CMAP_ROBUST = False to go back to a plain percentile over everything.
    """
    pct = float(_cfg("OSC_CMAP_PERCENTILE", default_pct))
    G = np.asarray(G, float)

    def _p(A):
        import warnings
        A = np.asarray(A, float)
        if A.size == 0 or not np.any(np.isfinite(A)):
            return np.nan          # an all-NaN slice is expected, not an error
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = float(np.nanpercentile(A, pct))
        return v if np.isfinite(v) and v > 0 else np.nan

    v_all = _p(G)
    if _cfg("OSC_CMAP_ROBUST", True) and G.ndim == 2 and len(G) >= 8:
        # Find how long the transient actually lasts instead of assuming a
        # fraction: take each spectrum's peak gamma, compare against the median
        # peak of the back half of the record, and count the LEADING run that
        # exceeds it by OSC_CMAP_HEAD_FACTOR. A fixed 10 % head silently fails
        # both ways -- too short for a long transient, and it eats real data
        # when there is no transient at all.
        import warnings
        with warnings.catch_warnings():
            # All-NaN rows are expected (frequencies no spectrum reached); the
            # NaN result is handled below, so the warning is pure noise.
            warnings.simplefilter("ignore")
            peak = np.nanmax(G, axis=1)
            ref = float(np.nanmedian(peak[len(peak) // 2:]))
        head = 0
        if np.isfinite(ref) and ref > 0:
            fac = float(_cfg("OSC_CMAP_HEAD_FACTOR", 1.8))
            cap = max(1, int(len(G) * float(_cfg("OSC_CMAP_HEAD_MAX_FRAC", 0.35))))
            while head < cap and np.isfinite(peak[head]) and peak[head] > fac * ref:
                head += 1
        if head:
            v_tail = _p(G[head:])
            if np.isfinite(v_tail) and np.isfinite(v_all) and v_all > 1.2 * v_tail:
                return v_tail
    if np.isfinite(v_all):
        return v_all
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # an all-NaN G is handled by the fallback
        m = float(np.nanmax(G)) if G.size and np.any(np.isfinite(G)) else 1.0
    return m if np.isfinite(m) and m > 0 else 1.0


def _mask_cmap(name="magma", bad="0.82"):
    cm = matplotlib.colormaps[name].copy()
    cm.set_bad(bad)                       # unmeasured -> grey, never black
    return cm


def fig_map(t, grid, G, bands=None, marks=(), vmax=None, title="DRT map"):
    """The time-frequency map on its own.

    x = when, y = how fast the process is, colour = how much resistance sits at
    that timescale.  Horizontal streaks are persistent processes; vertical
    features are events; a band moving up or down is its timescale changing.
    """
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    k, unit = _asr()
    G = np.asarray(G, float) * k
    vmax = _vmax(G) if vmax is None else vmax * k
    pc = ax.pcolormesh(t, grid, np.ma.masked_invalid(G).T, shading="auto",
                       cmap=_mask_cmap(), vmin=0, vmax=vmax)
    ax.set_yscale("log")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("Frequency (Hz)")
    cb = fig.colorbar(pc, ax=ax, pad=0.015)
    cb.set_label(r"$\gamma(\ln\tau)$ (" + unit + ")")
    for m in marks:
        ax.axvline(m, color="w", lw=0.7, alpha=0.55)
    if bands:
        # the name of each frequency window inside the map at its right edge
        # (outside it would sit on the colour bar), white with a dark outline so
        # that it reads on both the bright and the dark parts of the map
        import matplotlib.patheffects as pe
        y0, y1 = float(np.nanmin(grid)), float(np.nanmax(grid))
        for lo, hi, nm in bands:
            ax.axhline(hi, color="w", lw=0.5, ls=":", alpha=0.5)
            a, b = max(lo, y0), min(hi, y1)
            if not (a > 0 and b > a):
                continue
            ax.text(0.994, np.sqrt(a * b), band_text(nm, lo, hi), transform=ax.get_yaxis_transform(),
                    color="w", fontsize=7, va="center", ha="right", fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="0.1")])
    ax.set_title(f"{title}   (grey = outside the measured band, i.e. no data)",
                 fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def fig_overview(t, grid, G, B, bands, fe, marks, period, r_inf):
    """FE, the resistance of each frequency window, the DRT map and R_inf with
    the FE of H2, on one time axis."""
    k, unit = _asr()
    G = np.asarray(G, float) * k
    r_inf = np.asarray(r_inf, float) * k
    fig = plt.figure(figsize=(7.6, 9.0))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1.35, 1], hspace=0.36)
    xmin, xmax = float(np.nanmin(t)), float(np.nanmax(t))

    ax = fig.add_subplot(gs[0])
    ax.plot(fe["t_h"], fe["FE_CO"], "-", lw=1.0, color=COL_CO, label=r"FE$_{CO}$")
    ax.plot(fe["t_h"], fe["FE_H2"], "-", lw=1.0, color=COL_H2, label=r"FE$_{H_2}$")
    for m in marks:
        ax.axvline(m, color="0.85", lw=0.6, zorder=0)
    ax.set_ylabel("FE (%)")
    ax.legend(ncol=2, fontsize=7)
    ax.set_xlim(xmin, xmax)
    ttl = "(a)  Selectivity"
    if np.isfinite(period):                    # the time from one peak to the next, which need not be a steady period
        ttl += f"   ({len(marks)} cycles, on average {period:.2f} h apart)"
    ax.set_title(ttl, loc="left", fontsize=9)

    ax = fig.add_subplot(gs[1])
    for (lo, hi, nm), c, lw in zip(bands, _band_colours(len(bands)),
                                   _band_lw(len(bands))):
        ax.plot(t, np.asarray(B[nm + "_R"], float) * k, "-", lw=lw, color=c,
                label=band_text(nm, lo, hi))
    for m in marks:
        ax.axvline(m, color="0.85", lw=0.6, zorder=0)
    ax.set_ylabel(r"$R$ (" + unit + ")")
    ax.legend(fontsize=6.2, ncol=2)
    ax.set_xlim(xmin, xmax)
    ax.set_title("(b)  Resistance of each frequency window", loc="left", fontsize=9)

    ax = fig.add_subplot(gs[2])
    pc = ax.pcolormesh(t, grid, np.ma.masked_invalid(G).T, shading="auto",
                       cmap=_mask_cmap(), vmin=0,
                       vmax=_vmax(G))
    ax.set_yscale("log")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlim(xmin, xmax)
    for m in marks:
        ax.axvline(m, color="w", lw=0.6, alpha=0.5)
    # the colour bar stands in the margin, so that the four panels share one time axis
    fig.colorbar(pc, cax=ax.inset_axes([1.012, 0.0, 0.016, 1.0]), label=r"$\gamma$ (" + unit + ")")
    ax.set_title("(c)  DRT map  (grey = no data)", loc="left", fontsize=9)

    ax = fig.add_subplot(gs[3])
    ax.plot(t, r_inf, "-", lw=1.2, color="#222222")
    a2 = ax.twinx()
    a2.plot(fe["t_h"], fe["FE_H2"], "-", lw=0.9, color=COL_H2, alpha=0.7)
    a2.set_ylabel(r"FE$_{H_2}$ (%)", color=COL_H2, fontsize=8)
    ax.set_ylabel(r"$R_{\infty}$ (" + unit + ")")
    ax.set_xlabel("time (h)")
    ax.set_xlim(xmin, xmax)
    ax.set_title(r"(d)  Ohmic resistance and the FE of H$_2$", loc="left", fontsize=9)
    for a in fig.get_axes():
        a.grid(alpha=0.15)
    return fig


def fig_peak_shift(t, grid, G, B, bands, C, fe, R_inf=None):
    """702_DRT_peak_shift: the DRT before, at and after the peak of each cycle,
    and what the peak changed in each frequency window, in the ohmic resistance
    and in their total (edra_cycle_figures.peak_shift)."""
    real = C[~C.is_control]
    if real.empty:
        return None
    import edra_cycle_figures
    k, unit = _asr()
    return edra_cycle_figures.peak_shift(real, t, grid, G, B, bands, _band_colours(len(bands)),
                                         R_inf=R_inf, fe=fe, k=k, unit=unit)


# ═════════════════════════════════════════════════════════════════
#  5.  entry point
# ═════════════════════════════════════════════════════════════════
def analyse(R, acfg, out_dir, drt_list=None, drt_df=None, t0=None,
            image_format="png", image_dpi=200, log_fn=print) -> dict:
    """Run the whole oscillation analysis and write figures + tables.

    `drt_list` / `drt_df` default to R["eis_drt_list"] / R["eis_drt_df"].  `t0`
    is the timestamp that DRT elapsed time is measured from; the FE table is put
    on the same clock so the two can be compared point by point.

    Returns {name: Figure} for anything the caller would rather save itself; the
    files are written here regardless.
    """
    if not _cfg("OSC_ANALYSIS", True):
        return {}
    drt_list = drt_list if drt_list is not None else R.get("eis_drt_list")
    drt_df = drt_df if drt_df is not None else R.get("eis_drt_df")
    if not drt_list or drt_df is None or getattr(drt_df, "empty", True):
        log_fn("   [osc] no DRT results available -- oscillation analysis skipped")
        return {}
    fe = R.get("fe_cp")
    if fe is None or getattr(fe, "empty", True):
        fe = R.get("fe_df")
    if fe is None or getattr(fe, "empty", True):
        log_fn("   [osc] no FE table -- oscillation analysis needs GC + ADM data")
        return {}

    grid, G, ok = build_gamma_matrix(drt_list)
    if grid is None:
        log_fn("   [osc] DRT spectra unusable")
        return {}
    t = np.asarray(drt_df["elapsed_h"], float)
    if len(t) != len(G):
        t = np.arange(len(G), dtype=float)
    R_inf = np.asarray(drt_df.get("R_inf_DRT", pd.Series(np.full(len(G), np.nan))), float)
    lam = np.asarray(drt_df.get("lambda", pd.Series(np.full(len(G), np.nan))), float)

    # ---- trim the start-up transient ---------------------------------------
    # The first spectra of a hold are often taken while the cell is still
    # settling, and their gamma can be several times anything that follows. Left
    # in, they set the colour scale of every map and the y-limit of the
    # animation, so the whole rest of the run renders as flat black. Trimming
    # here -- before bands, cycles, figures and the animation are built -- keeps
    # every output on one consistent window.
    keep = np.ones(len(t), dtype=bool)
    _skip_n = int(_cfg("OSC_SKIP_LOOPS", 0) or 0)
    if _skip_n > 0:
        keep[:_skip_n] = False
    _t0h, _t1h = _cfg("OSC_START_H", None), _cfg("OSC_END_H", None)
    if _t0h is not None:
        keep &= t >= float(_t0h)
    if _t1h is not None:
        keep &= t <= float(_t1h)
    if keep.sum() < 3:
        log_fn(f"   [osc] trim would leave {int(keep.sum())} spectra — ignored")
        keep = np.ones(len(t), dtype=bool)
    elif not keep.all():
        log_fn(f"   [osc] analysing {int(keep.sum())} of {len(t)} spectra "
               f"(t = {t[keep].min():.2f}-{t[keep].max():.2f} h) after "
               f"OSC_SKIP_LOOPS / OSC_START_H / OSC_END_H")
        t, G, R_inf, lam = t[keep], G[keep], R_inf[keep], lam[keep]
        drt_list = [d for d, k in zip(drt_list, keep) if k]
        drt_df = drt_df.loc[keep].reset_index(drop=True)

    # If the transient is still dominating the colour scale, say so with the
    # number needed to act on it, rather than leaving a washed-out figure.
    if len(G) > 10:
        with np.errstate(invalid="ignore"):
            _head = np.nanmax(G[:max(2, len(G) // 10)])
            _rest = np.nanpercentile(G[max(2, len(G) // 10):], 99)
        if np.isfinite(_head) and np.isfinite(_rest) and _rest > 0 \
                and _head > 2.0 * _rest:
            log_fn(f"   [osc] WARNING: the first {max(2, len(G) // 10)} spectra "
                   f"peak at gamma={_head:.3g}, {_head / _rest:.1f}x the rest "
                   f"({_rest:.3g}). They will dominate every colour scale.")
            log_fn(f"        Set OSC_START_H = {t[max(2, len(G) // 10)]:.2f} "
                   f"(or OSC_SKIP_LOOPS) to exclude the start-up transient.")

    bands = windows(grid, G, log_fn)
    B = band_metrics(grid, G, bands)

    # FE onto the DRT clock
    fe = fe.copy()
    if t0 is not None and "datetime" in fe.columns:
        # the cell's clock: injection time minus the GC transit delay, if one is set
        _tc = pd.to_datetime(fe["datetime_cell"] if "datetime_cell" in fe.columns
                             else fe["datetime"])
        fe["t_h"] = (_tc - pd.Timestamp(t0)).dt.total_seconds() / 3600.0
    elif "elapsed_min" in fe.columns:
        fe["t_h"] = pd.to_numeric(fe["elapsed_min"], errors="coerce") / 60.0
    else:
        fe["t_h"] = np.linspace(float(np.nanmin(t)), float(np.nanmax(t)), len(fe))
    for c in ("FE_CO", "FE_H2"):
        if c not in fe.columns:
            fe[c] = np.nan
    fe = fe.dropna(subset=["t_h"]).sort_values("t_h")

    # The cycles are looked for in the FE at the level of the series only, and
    # not across an interruption of the hold: at another current the FE is
    # another number, and after a set of voltammograms or a rest the cell
    # answers the procedure.
    fe_level = fe
    level = R.get("osc_level_mA")
    if level is not None and np.isfinite(level) and "I_mA" in fe.columns:
        i_abs = pd.to_numeric(fe["I_mA"], errors="coerce").abs()
        at = (i_abs - abs(float(level))).abs() <= max(1.0, 0.05 * abs(float(level)))
        if at.sum() >= 12:
            fe_level = fe[at]
    gaps = list(R.get("osc_interruptions") or [])
    C, period = detect_cycles(
        fe_level["t_h"].values, fe_level["FE_H2"].values,
        prominence=_cfg("OSC_FE_PROMINENCE", None),
        min_amplitude=float(_cfg("OSC_MIN_AMPLITUDE_PCT", 1.0)),
        phase_offset_h=float(_cfg("OSC_PHASE_OFFSET_H", 0.6)),
        interruptions=gaps, settle_h=float(_cfg("QC_SETTLE_MIN", 15.0) or 0.0) / 60.0)
    marks = list(C[~C.is_control].t_peak) if not C.empty else []
    n_real = int((~C.is_control).sum()) if not C.empty else 0
    # for the caller, which draws the windows around each cycle from the spectra it holds
    # for the caller: the cycles that count (the peaks kept as controls are not cycles), and the windows
    R["osc_cycles"], R["osc_period_h"], R["osc_windows"] = (C[~C.is_control] if not C.empty else C), period, [
        (lo, hi, band_text(nm, lo, hi), c) for (lo, hi, nm), c in zip(bands, _band_colours(len(bands)))]
    log_fn(f"   [osc] {len(G)} spectra, {len(bands)} bands, "
           + (f"{n_real} oscillation cycle(s)" if n_real else "no oscillation of the selectivity")
           + (f", mean period {period:.2f} h" if np.isfinite(period) else ""))
    if gaps:
        log_fn(f"   [osc] the hold was interrupted {len(gaps)} time(s) between the spectra of this series "
               f"(voltammograms, a rest or another level)")
    if not C.empty and C.is_control.any():
        for why, n_ in C.loc[C.is_control, "why_not"].value_counts().items():
            log_fn(f"   [osc] {n_} peak(s) of the FE of H2 not counted as oscillation: {why}")

    # ---- merged per-spectrum table -------------------------------------
    T = pd.DataFrame({"t_h": t, "R_inf": R_inf, "lambda": lam})
    for k, v in B.items():
        T[k] = v
    # Total = ohmic + every band.  Exported so the "constant total, shifting
    # composition" claim can be checked directly against the band columns.
    T["R_tot"] = T["R_inf"] + T[[nm + "_R" for _, _, nm in bands]].sum(axis=1)
    for c in ("FE_CO", "FE_H2"):
        T[c] = np.interp(t, fe["t_h"], fe[c], left=np.nan, right=np.nan)
    csv = os.path.join(out_dir, "701_oscillation_bands.csv")
    T.to_csv(csv, index=False, float_format="%.6g")

    # ---- figures --------------------------------------------------------
    figs = {}
    try:
        figs["701_oscillation_overview"] = fig_overview(
            t, grid, G, B, bands, fe, marks, period, R_inf)
    except Exception as ex:
        log_fn(f"   [osc] overview figure failed: {ex}")
    try:
        figs["602_DRT_map"] = fig_map(t, grid, G, bands, marks,
                                     title="DRT map")
    except Exception as ex:
        log_fn(f"   [osc] map figure failed: {ex}")
    if n_real:
        try:
            f = fig_peak_shift(t, grid, G, B, bands, C, fe, R_inf=R_inf)
            if f is not None:
                figs["702_DRT_peak_shift"] = f
        except Exception as ex:
            log_fn(f"   [osc] peak-shift figure failed: {ex}")
    else:
        log_fn("   [osc] not made, because they show an oscillation cycle and none was found: "
               "702_DRT_peak_shift, 703_oscillation_cycle")

    # ---- total impedance vs time ----------------------------------------
    try:
        I_A = None
        gd = R.get("geis_df")
        if gd is not None and "Is_mA" in getattr(gd, "columns", []):
            I_A = abs(float(pd.to_numeric(gd["Is_mA"], errors="coerce").median())) / 1000.0
        f = fig_total_impedance(t, B, bands, R_inf, fe=fe,
                                volt=_voltage_series(R, t0) if t0 is not None else None,
                                marks=marks, I_A=I_A)
        if f is not None:
            figs["605_total_impedance"] = f
    except Exception as ex:
        log_fn(f"   [osc] total-impedance figure failed: {ex}")

    # ---- oscillation frequency ------------------------------------------
    try:
        f = fig_frequency(fe, C, period, t, B, bands)
        if f is not None:
            figs["751_oscillation_frequency"] = f
    except Exception as ex:
        log_fn(f"   [osc] frequency figure failed: {ex}")

    # The windows around each cycle (703_oscillation_cycleNN) are drawn by the
    # caller, edra_hold_windows, from the spectra, the fits and the voltage it
    # holds: one figure for the DRT, the Nyquist plots and the selectivity.
    try:
        peaks = track_peaks(t, grid, G)
        if len(peaks):
            peaks.to_csv(os.path.join(out_dir, "702_DRT_peak_tracks.csv"),
                         index=False, float_format="%.6g")
    except Exception as ex:
        log_fn(f"   [osc] peak tracking failed: {ex}")

    # ---- slow changes over the series (table and summary; no figure of its own:
    #      the resistances against time are in 75 and 74) -------------------
    deg_stats = {}
    try:
        Ddeg, deg_stats = degradation_metrics(t, B, bands, R_inf)
        Ddeg.to_csv(os.path.join(out_dir, "701_degradation_metrics.csv"),
                    index=False, float_format="%.6g")
    except Exception as ex:
        log_fn(f"   [osc] the table of slow changes was not written: {ex}")

    # ---- the change at each cycle (table; drawn in 702_DRT_peak_shift) ----
    arc = pd.DataFrame()
    try:
        arc = arc_growth_per_cycle(t, B, bands, R_inf, C)
        if not arc.empty:
            arc.to_csv(os.path.join(out_dir, "702_arc_growth_per_cycle.csv"),
                       index=False, float_format="%.6g")
    except Exception as ex:
        log_fn(f"   [osc] the table of the change at each cycle was not written: {ex}")

    for name, fig in figs.items():
        p = os.path.join(out_dir, f"{name}.{image_format}")
        try:
            import publication_style as _p
            _p.sanitize_unicode_scripts(fig)
        except Exception:
            pass
        fig.savefig(p, dpi=image_dpi, bbox_inches="tight")
        plt.close(fig)
        log_fn(f"   [done] {name}  ->  {os.path.basename(p)}")

    # ---- animation (SI / presentation asset, off by default: it is slow) ----
    if _cfg("OSC_ANIMATION", False):
        log_fn(f"   [osc] animation enabled — rendering {len(t)} frame(s); "
               f"this is the slow step")
        try:
            animate(t, grid, G, B, bands, fe, R_inf,
                    os.path.join(out_dir, "753_oscillation_animation"),
                    volt=_voltage_series(R, t0) if t0 is not None else None,
                    marks=marks, fps=int(_cfg("OSC_ANIM_FPS", 8)),
                    max_frames=int(_cfg("OSC_ANIM_MAX_FRAMES", 400)),
                    resolution=_cfg("OSC_ANIM_RESOLUTION", "1080p"),
                    log_fn=log_fn)
        except Exception as ex:
            import traceback
            log_fn(f"   [osc] animation FAILED: {type(ex).__name__}: {ex}")
            log_fn("        " + traceback.format_exc().strip().replace(
                "\n", "\n        "))
    else:
        # Silence here was the problem: with the flag off nothing was logged, so
        # a mis-set flag looked identical to a crash. Say so explicitly.
        log_fn("   [osc] the DRT video is not made (OSC_ANIMATION is off; the Detailed analysis makes it)")

    _write_summary(os.path.join(out_dir, "701_oscillation_summary.txt"),
                   t, grid, G, B, bands, T, C, period, lam, fe,
                   deg=deg_stats, arc=arc)
    if n_real:
        _write_shift_table(os.path.join(out_dir, "702_DRT_peak_shift_table.txt"),
                           t, B, bands, C, R_inf=R_inf)
    log_fn(f"   [done] oscillation tables -> 701_oscillation_summary.txt, "
           f"{os.path.basename(csv)}")
    return figs


def _write_summary(path, t, grid, G, B, bands, T, C, period, lam, fe,
                   deg=None, arc=None):
    L, W = [], 78
    L.append("=" * W)
    L.append("  OSCILLATION ANALYSIS  —  selectivity vs DRT")
    L.append("=" * W)
    L.append(f"  spectra: {len(t)}   span: {np.nanmin(t):.2f} - {np.nanmax(t):.2f} h"
             f"   cadence: {np.median(np.diff(t)) * 60:.1f} min")
    lam = np.asarray(lam, float)
    lam = lam[np.isfinite(lam)]
    if lam.size and np.nanmin(lam) > 0:
        sp = lam.max() / lam.min()
        L.append(f"  lambda: median {np.nanmedian(lam):.4g}, spread x{sp:.2f}"
                 + ("   (stable: peak heights are comparable across the run)"
                    if sp < 2 else
                    "   ** >x2: peak heights partly reflect the fit, not the cell;"
                    " re-run at fixed lambda for the evolution figure **"))
    L.append("")
    L.append("  FREQUENCY WINDOWS  (resistance = the DRT summed over the window; no window is")
    L.append("  given the name of a process: which process sits where is for the reader to decide)")
    L.append(f"   {'window':>12} {'range (Hz)':>22} {'tau (s)':>22} {'mean R':>10} {'% R_pol':>8}")
    tot = np.nansum([np.nanmean(B[nm + '_R']) for _, _, nm in bands])
    for lo, hi, nm in bands:
        r = np.nanmean(B[nm + "_R"])
        L.append(f"   {nm:>12} {f'{lo:.3g} - {hi:.3g}':>22} "
                 f"{f'{1/(2*np.pi*hi):.3g} - {1/(2*np.pi*lo):.3g}':>22} "
                 f"{r:9.4f}\u03a9 {100 * r / tot if tot else np.nan:7.0f}%")
    L.append("")
    real = C[~C.is_control] if not C.empty else C
    L.append("  CYCLES  (a peak of the FE of H2 that rises and comes back, under uninterrupted load)")
    if len(real):
        L.append(f"   {'cycle':>6} {'t_peak/h':>10} {'FE_H2 peak':>11} {'amplitude':>10} {'rise':>7} {'return':>7}")
        for _, r in real.iterrows():
            L.append(f"   {int(r.label):6d} {r.t_peak:10.2f} {r.H2_peak:10.1f}% "
                     f"{r.amplitude:9.1f} {r.get('rise', np.nan):7.1f} {r.get('recovery', np.nan):7.1f}")
        if np.isfinite(period):
            gaps = peak_spacing(C)
            L.append(f"   mean period between cycles: {period:.2f} h"
                     + (f"   (the intervals run from {gaps.min():.2f} to {gaps.max():.2f} h)" if gaps.size > 1 else ""))
        if len(real) > 1:
            g = np.polyfit(range(len(real)), real.amplitude.values, 1)[0]
            L.append(f"   amplitude trend: {g:+.2f} percentage points per cycle")
    else:
        L.append("   none: no oscillation of the selectivity was found in this series")
    other = C[C.is_control] if not C.empty else C
    if len(other):
        L.append("  PEAKS NOT COUNTED  (kept as controls)")
        L.append(f"   {'t_peak/h':>10} {'FE_H2 peak':>11} {'amplitude':>10} {'rise':>7} {'return':>7}  why")
        for _, r in other.iterrows():
            L.append(f"   {r.t_peak:10.2f} {r.H2_peak:10.1f}% {r.amplitude:9.1f} "
                     f"{r.get('rise', np.nan):7.1f} {r.get('recovery', np.nan):7.1f}  {r.get('why_not', '')}")
    L.append("")
    L.append("  TOTAL vs COMPOSITION")
    _tot = (np.asarray(T["R_tot"], float) if "R_tot" in T else np.array([np.nan]))
    _tot = _tot[np.isfinite(_tot)]
    if _tot.size > 2:
        cvt = 100 * np.std(_tot) / np.mean(_tot)
        L.append(f"   R_tot = R_inf + all windows : mean {np.mean(_tot):.4f} ohm, "
                 f"varies {cvt:.1f} % (sd/mean)")
        worst = ("", 0.0)
        for lo, hi, nm in bands:
            v = np.asarray(B[nm + "_R"], float); v = v[np.isfinite(v)]
            if v.size > 2 and np.mean(v):
                cv = 100 * np.std(v) / np.mean(v)
                L.append(f"   {nm:<27} : mean {np.mean(v):.4f} ohm, "
                         f"varies {cv:.1f} %")
                if cv > worst[1]:
                    worst = (nm, cv)
        if worst[1] > 2 * cvt:
            L.append(f"   -> {worst[0]} varies {worst[1] / cvt:.1f}x more than the total")
    L.append("")
    L.append("  PERIODOGRAM  (Lomb-Scargle, because the sampling is not exactly even; the linear")
    L.append("  trend is removed first, and periods run from two sampling intervals to half the record)")
    S = oscillation_spectrum(fe["t_h"].values, fe["FE_H2"].values)
    if S:
        sig = "ABOVE" if S["peak_power"] > S["threshold"] else "BELOW"
        L.append(f"   FE_H2 strongest period : {S['best_period_h']:.2f} h "
                 f"(+-{S['resolution_h']:.2f} h for a record of {S['span_h']:.1f} h)")
        L.append(f"   peak power {S['peak_power']:.3f} is {sig} the 95 % "
                 f"permutation threshold {S['threshold']:.3f}")
        gaps = peak_spacing(C)
        if even_spacing(gaps) is False:
            L.append(f"   the peaks counted above are {gaps.min():.1f} to {gaps.max():.1f} h apart: they are not evenly")
            L.append("   spaced, so no single period describes this series, and the strongest period of")
            L.append("   the periodogram is not the time between two peaks")
        elif S["n_cycles"] < 4:
            L.append(f"   only {S['n_cycles']:.1f} such periods fit in the record: indicative, not resolved")
        for lo, hi, nm in bands:
            s = oscillation_spectrum(t, B[nm + "_R"])
            if s:
                d = 100 * abs(s["best_period_h"] - S["best_period_h"]) / S["best_period_h"]
                L.append(f"   {nm:<21} : {s['best_period_h']:.2f} h "
                         f"({d:.0f} % from the strongest period of the selectivity)")
    L.append("")
    L.append("  CORRELATION WITH FE_H2   (positive lag = impedance LEADS selectivity)")
    L.append("   NOTE: product gas reaches the GC only after the dead volume is swept,")
    L.append("   so a lead of a few minutes is within the measurement delay.")
    dt = float(np.median(np.diff(t)))
    L.append(f"   {'quantity':>14} {'r at lag 0':>11} {'best lag':>10} {'r at best':>10}")
    for col in [nm + "_R" for _, _, nm in bands] + ["R_inf"]:
        if col not in T:
            continue
        lag, rb, r0 = lagged_correlation(T[col], T["FE_H2"], dt)
        L.append(f"   {col:>14} {r0:+11.3f} {lag * 60:+8.0f} min {rb:+10.3f}")
    L.append("")
    if arc is not None and not getattr(arc, "empty", True):
        L.append("  POLARISATION RESISTANCE AT EACH CYCLE")
        L.append("   R_pol = the sum of the frequency windows (the width of the Nyquist arc),")
        L.append("   against the local baseline (the mean before and after the peak), so that")
        L.append("   a drifting baseline is not counted as part of the swing.")
        L.append(f"   {'cyc':>4}{'t/h':>7}{'base':>9}{'peak':>9}{'swing':>8}"
                 f"{'dR_pol':>9}{'dR_inf':>9}")
        for r in arc.itertuples():
            L.append(f"   {int(r.cycle):4d}{r.t_peak_h:7.2f}{r.R_pol_base:9.4f}"
                     f"{r.R_pol_peak:9.4f}{r.swing_x:7.2f}x{r.pct_R_pol:+8.0f}%"
                     f"{r.pct_R_inf:+8.0f}%")
        L.append(f"   mean swing x{arc.swing_x.mean():.2f}  "
                 f"(largest x{arc.swing_x.max():.2f} at {arc.loc[arc.swing_x.idxmax(),'t_peak_h']:.1f} h)")
        L.append("")
    if deg:
        L.append("  SLOW CHANGES OVER THE SERIES  (Spearman rho against time)")
        L.append("   |rho| near 1 = a one-way trend; near 0 = no trend, or the cycles dominate.")
        L.append(f"   {'quantity':<24}{'rho':>7}{'early':>10}{'late':>10}{'change':>9}{'per hour':>12}")
        rows = [(nm + "_R", nm) for _, _, nm in bands] + [("R_inf", "R_inf"), ("R_tot", "R_tot"),
                                                          ("slow_fast_ratio", deg.get("_ratio_label", "low / high"))]
        for k, lab in rows:
            d = deg.get(k)
            if not d:
                continue
            L.append(f"   {lab:<24}{d['rho']:+7.3f}{d['early']:10.4g}{d['late']:10.4g}"
                     f"{d['pct']:+8.0f}%{d['rate_per_h']:+12.4g}")
        L.append("   (early and late: the median of the first and of the last 15 % of the series)")
        L.append("")
    L.append("  HOW TO READ THE MAP (figure 602)")
    L.append("   x = when.  y = how fast the process is (high = fast).")
    L.append("   colour = how much resistance sits at that timescale.")
    L.append("   horizontal streak  -> a relaxation present the whole time")
    L.append("   streak moving up/down -> its timescale is changing")
    L.append("   vertical feature   -> the whole spectrum changes at that time")
    L.append("   grey               -> outside the measured band: NO DATA, not zero")
    L.append("=" * W)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def _write_shift_table(path, t, B, bands, C, R_inf=None):
    """The numbers of 702_DRT_peak_shift: for each cycle, the change at the peak
    of the FE of H2 against the mean of the spectra before and after it."""
    import edra_cycle_figures
    real = C[~C.is_control]
    ctrl = C[C.is_control]
    k, _unit = _asr()
    unit = "ohm cm2" if k != 1.0 else "ohm"
    L, W = [], 78
    L.append("=" * W)
    L.append("  DRT PEAK SHIFT: before / at / after the peak of each oscillation cycle")
    L.append("=" * W)
    L.append("  Change at the peak against the mean of the spectra before and after it.")
    L.append("  Frequency = the centroid of gamma over ln(tau) in each window, not the")
    L.append("  position of the maximum: DRT peaks are broad and the maximum jumps between")
    L.append("  adjacent spectra.")
    L.append("")
    ch = edra_cycle_figures.cycle_changes(real, t, B, bands, R_inf)
    cc = edra_cycle_figures.cycle_changes(ctrl, t, B, bands, R_inf) if len(ctrl) else []
    head = f"   {'':>12}" + "".join(f"{'cycle ' + str(c['label']):>11}" for c in ch) + f"{'mean':>11}"

    def line(label, vals, fmt, ctrl_vals=None):
        txt = f"   {label:>12}" + "".join(format(v, fmt).rjust(11) for v in vals) \
            + format(float(np.nanmean(vals)) if len(vals) else np.nan, fmt).rjust(11)
        if ctrl_vals:
            txt += f"   (peaks not counted: {format(float(np.nanmean(ctrl_vals)), fmt)})"
        L.append(txt)

    L.append(f"RESISTANCE  ({unit})")
    L.append(head)
    for _lo, _hi, nm in bands:
        line(nm, [c["dR"][nm] * k for c in ch], "+.4f", [c["dR"][nm] * k for c in cc])
    line("R_inf", [c["dR_inf"] * k for c in ch], "+.4f", [c["dR_inf"] * k for c in cc])
    line("total", [c["dR_tot"] * k for c in ch], "+.4f", [c["dR_tot"] * k for c in cc])
    L.append("")
    L.append("RESISTANCE  (% of its value before and after)")
    L.append(head)
    for _lo, _hi, nm in bands:
        pct = lambda c: 100.0 * c["dR"][nm] / c["base_R"][nm] if c["base_R"][nm] else np.nan
        line(nm, [pct(c) for c in ch], "+.0f", [pct(c) for c in cc])
    L.append("")
    L.append("CENTRE FREQUENCY  (%)")
    L.append(head)
    for _lo, _hi, nm in bands:
        line(nm, [c["dfc_pct"][nm] for c in ch], "+.0f", [c["dfc_pct"][nm] for c in cc])
    L.append("")
    L.append("=" * W)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


# ═════════════════════════════════════════════════════════════════
#  6.  PEAK TRACKING  (every resolved peak, not just band centroids)
# ═════════════════════════════════════════════════════════════════
def track_peaks(t, grid, G, prominence_frac: float = 0.08, min_gamma_frac: float = 0.05):
    """Find EVERY resolved DRT peak in every spectrum.

    Band centroids answer "how much resistance is in this region"; they cannot
    show a peak splitting in two, a new process appearing, or a peak sliding
    across a band edge.  Overlaying the raw peak positions on the map shows all
    three, and is what makes a peak TRAJECTORY visible rather than inferred.

    Thresholds are relative to each spectrum's own maximum, so a spectrum taken
    when the cell is quiet is not swamped by one taken mid-excursion.

    Returns a tidy DataFrame: t_h, f_Hz, tau_s, gamma, prominence.
    """
    from scipy.signal import find_peaks, peak_prominences
    rows = []
    for i, g in enumerate(G):
        m = np.isfinite(g)
        if m.sum() < 20:
            continue
        y = np.where(m, g, 0.0)
        gmax = float(np.nanmax(y))
        if gmax <= 0:
            continue
        pk, _ = find_peaks(y, prominence=prominence_frac * gmax,
                           height=min_gamma_frac * gmax)
        if len(pk) == 0:
            continue
        prom = peak_prominences(y, pk)[0]
        for p, pr in zip(pk, prom):
            if not m[p]:
                continue
            rows.append(dict(t_h=float(t[i]), f_Hz=float(grid[p]),
                             tau_s=float(1.0 / (2 * np.pi * grid[p])),
                             gamma=float(g[p]), prominence=float(pr)))
    return pd.DataFrame(rows)


def _voltage_series(R, t0):
    """Per-cycle hold potential from the ramp results, on the DRT clock.

    Returns (t_h, E_mean, E_irfree, E_std) with NaN arrays when unavailable.
    E_irfree = E - I*R_hf strips the ohmic term, which is what separates "the
    cell is getting more resistive" from "the electrode is getting worse".
    """
    g = R.get("geis_df")
    if g is None or getattr(g, "empty", True) or "datetime" not in g.columns:
        return (np.array([]),) * 4
    d = g.copy()
    if "cycle" in d.columns and "n_cycles" in d.columns:
        pass                                   # keep every cycle of the hold
    t = (pd.to_datetime(d["datetime"]) - pd.Timestamp(t0)).dt.total_seconds() / 3600.0
    def col(name):
        return (pd.to_numeric(d[name], errors="coerce").to_numpy(float)
                if name in d.columns else np.full(len(d), np.nan))
    return (t.to_numpy(float), col("E_mean"), col("E_irfree_V"), col("E_std"))


# ═════════════════════════════════════════════════════════════════
#  7.  OSCILLATION FREQUENCY
# ═════════════════════════════════════════════════════════════════
@fit_cache.cached("osc.spectrum")
def oscillation_spectrum(t_h, y, p_min_h=0.3, p_max_h=None, n_freq=2000,
                         n_perm=400, seed=0):
    """Lomb-Scargle periodogram of one series, with a permutation threshold.

    Lomb-Scargle rather than an FFT because GC injections and GEIS cycles are
    not exactly evenly spaced, and an FFT silently assumes they are.  LS fits
    sinusoids by least squares at each trial frequency and so handles the real
    sampling times.

    Significance is a PERMUTATION test: the same values are reshuffled in time
    n_perm times and the highest power found in each shuffle is recorded.  The
    95th percentile of that distribution is the level a peak must clear to be
    something other than the same numbers in a different order.  This is more
    honest than an analytic false-alarm probability, which assumes white
    Gaussian noise that electrochemical drift does not satisfy.

    Two things keep the periodogram to what the series can show.  The shortest
    period tried is two sampling intervals: a faster one cannot be seen with
    this sampling, and a period equal to the sampling interval would only
    repeat the slow drift of the series as a false peak.  And a straight line
    is taken out of the series first, because a slow one-way drift otherwise
    appears as power at the longest periods.

    Returns dict with period_h, power, best_period_h, threshold, n_cycles.
    """
    from scipy.signal import lombscargle
    t = np.asarray(t_h, float)
    y = np.asarray(y, float)
    m = np.isfinite(t) & np.isfinite(y)
    t, y = t[m], y[m]
    if len(t) < 12:
        return None
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    span = float(t.max() - t.min())
    if p_max_h is None:
        p_max_h = span / 2.0            # need >=2 cycles to claim a period
    step = np.diff(t)
    step = step[step > 0]
    if step.size:
        p_min_h = max(float(p_min_h), 2.0 * float(np.median(step)))
    if p_max_h <= p_min_h:
        return None
    yc = y - np.polyval(np.polyfit(t - t.mean(), y, 1), t - t.mean())
    if np.std(yc) == 0:
        return None
    yc = yc / np.std(yc)
    per = np.logspace(np.log10(p_min_h), np.log10(p_max_h), n_freq)
    w = 2.0 * np.pi / per
    P = lombscargle(t, yc, w, normalize=True)
    rng = np.random.default_rng(seed)
    peak_null = np.array([
        lombscargle(t, rng.permutation(yc), w, normalize=True).max()
        for _ in range(n_perm)])
    best = float(per[int(np.argmax(P))])
    return dict(period_h=per, power=P, best_period_h=best,
                threshold=float(np.percentile(peak_null, 95)),
                peak_power=float(P.max()), span_h=span,
                n_cycles=span / best if best > 0 else np.nan,
                # frequency resolution of a record this long: two periods are
                # only distinguishable if they differ by more than this
                resolution_h=best ** 2 / span if span > 0 else np.nan)


def peak_spacing(C):
    """The intervals between the counted peaks, in hours (empty with fewer than two)."""
    real = C[~C.is_control] if C is not None and not C.empty else None
    if real is None or len(real) < 2:
        return np.array([])
    return np.diff(np.sort(real.t_peak.values.astype(float)))


def even_spacing(gaps, tol=0.25):
    """Are the counted peaks evenly spaced (scatter of the intervals within tol of their mean)?
    None with fewer than two intervals: one interval says nothing about evenness."""
    gaps = np.asarray(gaps, float)
    if gaps.size < 2 or not np.mean(gaps):
        return None
    return bool(np.std(gaps) / np.mean(gaps) <= tol)


def fig_frequency(fe, C, period, t, B, bands, out_note=None):
    """How fast is the oscillation, is it steady, and does the impedance share it?

    (a) Lomb-Scargle periodogram of the selectivity, with the permutation
        threshold drawn.  (b) The same for each DRT band: bands that peak at the
        SAME period as the selectivity are part of the same oscillation, and
        that is the claim worth making.  (c) Cycle-by-cycle period and amplitude
        -- a drifting period or a growing amplitude means the limit cycle is not
        stationary, which matters because a periodogram assumes it is.
    """
    S = oscillation_spectrum(fe["t_h"].values, fe["FE_H2"].values)
    if S is None:
        return None
    real = C[~C.is_control] if not C.empty else C
    pairs = len(real) > 1                              # without two peaks there is no interval to draw
    fig = plt.figure(figsize=(9.4, 7.4 if pairs else 4.4))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.26) if pairs else \
        fig.add_gridspec(1, 2, wspace=0.26, top=0.74, bottom=0.14)      # a low figure: room for the heading

    # (a) selectivity periodogram
    ax = fig.add_subplot(gs[0, 0])
    for col, c, lab in (("FE_H2", COL_H2, r"FE$_{H_2}$"),
                        ("FE_CO", COL_CO, r"FE$_{CO}$")):
        s = oscillation_spectrum(fe["t_h"].values, fe[col].values)
        if s:
            ax.plot(s["period_h"], s["power"], "-", lw=1.3, color=c, label=lab)
    ax.axhline(S["threshold"], ls="--", lw=0.9, color="0.35",
               label="95 % permutation")
    ax.axvline(S["best_period_h"], ls=":", lw=0.9, color=COL_H2)
    ax.annotate(f"{S['best_period_h']:.1f} h", (S["best_period_h"], S["peak_power"]),
                xytext=(-5, 3), textcoords="offset points", ha="right", fontsize=8,
                color=COL_H2, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("period (h)")
    ax.set_ylabel("normalised LS power")
    ax.legend(fontsize=7)
    ax.set_title("(a)  Selectivity periodogram", loc="left", fontsize=9)

    # (b) DRT bands
    ax = fig.add_subplot(gs[0, 1])
    for (lo, hi, nm), c, lw in zip(bands, _band_colours(len(bands)),
                                   _band_lw(len(bands))):
        s = oscillation_spectrum(t, B[nm + "_R"])
        if s:
            ax.plot(s["period_h"], s["power"], "-", lw=lw, color=c,
                    label=f"{band_text(nm, lo, hi)} ({s['best_period_h']:.2f} h)")
    ax.axvline(S["best_period_h"], ls=":", lw=1.0, color=COL_H2, label="strongest period of the selectivity")
    ax.set_xscale("log")
    ax.set_xlabel("period (h)")
    ax.set_ylabel("normalised LS power")
    ax.legend(fontsize=6.5)
    ax.set_title("(b)  Resistance of each frequency window", loc="left", fontsize=9)

    # (c) the time from each peak to the next, and the amplitude
    if pairs:
        ax = fig.add_subplot(gs[1, :])
        tp = real.t_peak.values
        mid = 0.5 * (tp[1:] + tp[:-1])
        per_c = np.diff(tp)
        ax.plot(mid, per_c, "o-", ms=5, lw=1.2, color="#222222", label="period")
        ax.axhline(np.mean(per_c), ls="--", lw=0.8, color="0.5")
        ax.set_ylabel("time between peaks (h)")
        ax.set_xlabel("time (h)")
        a2 = ax.twinx()
        a2.plot(tp, real.amplitude.values, "s--", ms=5, lw=1.1,
                color=COL_H2, alpha=0.8)
        a2.set_ylabel("excursion amplitude (pp)", color=COL_H2)
        rel = np.std(per_c) / np.mean(per_c) if np.mean(per_c) else np.nan
        ax.set_title(f"(c)  Peak to peak:  mean interval {np.mean(per_c):.2f} h, "
                     f"scatter {100 * rel:.0f} %   |   squares: amplitude",
                     loc="left", fontsize=9)
    note = (f"record {S['span_h']:.1f} h;  strongest period of the periodogram {S['best_period_h']:.1f} h "
            f"(\u00b1{S['resolution_h']:.1f} h for a record this long)")
    gaps = peak_spacing(C)
    if gaps.size:
        note += (f";  {gaps.size + 1} peaks counted, {gaps.min():.1f}\u2013{gaps.max():.1f} h apart"
                 if gaps.size > 1 else f";  2 peaks counted, {gaps[0]:.1f} h apart")
    else:
        note += f";  {len(real)} peak{'' if len(real) == 1 else 's'} counted as a cycle"
    if S["peak_power"] <= S["threshold"]:
        note += "\nno period stands out: the highest peak is below the level that the same values reach in shuffled order"
    elif even_spacing(gaps) is False:
        note += "\nthe peaks are not evenly spaced: no single period describes this series"
    elif S["n_cycles"] < 4:
        note += "\nfewer than four such periods fit in the record: the period is indicative, not resolved"
    fig.suptitle("Oscillation frequency", y=0.985, fontsize=11)
    fig.text(0.5, 0.955 if pairs else 0.925, note, ha="center", va="top", fontsize=7.5, color="0.35",
             linespacing=1.35)
    for a in fig.get_axes():
        a.grid(alpha=0.15)
    return fig


# ═════════════════════════════════════════════════════════════════
#  8.  TOTAL IMPEDANCE vs TIME
# ═════════════════════════════════════════════════════════════════
def fig_total_impedance(t, B, bands, R_inf, fe=None, volt=None, marks=(),
                        I_A=None):
    """Total cell resistance and its composition on one axis.

    The point of this figure is a contrast that no lumped quantity can show:
    the TOTAL (top edge of the stack) can sit almost still while the bands
    underneath it trade resistance back and forth.  A conventional analysis --
    HFR, total R_pol, a Nyquist series, any single-arc fit -- reports the top
    edge only, and would call the oscillation a null result.

    Panel (a) stacks R_inf and every band, so the top edge IS the total.
    Panel (b) normalises each stack to 100 %, which removes the total entirely
    and leaves only the composition, i.e. the redistribution on its own.
    Panel (c) tests whether the measured overpotential change is explained by
    the resistance change.  EIS returns the DIFFERENTIAL resistance dE/dI, not
    E/I, and for Tafel kinetics R_ct = b/(2.303 I) is independent of exchange
    current and active area -- so a cell can lose area, raise its overpotential,
    and show no impedance change at all.  When the measured dE and the I*dR
    prediction diverge, the polarisation curve has SHIFTED (area loss, a
    Nernstian shift, a change of reaction); when they track, a barrier grew.
    """
    names = [nm for _, _, nm in bands]
    k, unit = _asr()
    stack = [np.asarray(R_inf, float) * k] + [np.asarray(B[nm + "_R"], float) * k
                                              for nm in names]
    labels = [r"$R_\infty$ (ohmic)"] + [
        band_text(nm, lo, hi) for lo, hi, nm in bands]
    cols = ["#B0B0B0"] + list(_band_colours(len(bands)))
    S = np.vstack(stack)
    good = np.isfinite(S).all(axis=0)
    if good.sum() < 3:
        return None
    tt, S = np.asarray(t, float)[good], S[:, good]
    tot = S.sum(axis=0)

    fig = plt.figure(figsize=(8.2, 8.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 1.0], hspace=0.34)

    # (a) absolute stack
    ax = fig.add_subplot(gs[0])
    ax.stackplot(tt, S, labels=labels, colors=cols, alpha=0.92, lw=0)
    ax.plot(tt, tot, "-", lw=1.6, color="#111111", label="total")
    for m in marks:
        ax.axvline(m, color="w", lw=0.8, alpha=0.7, zorder=5)
    ax.set_ylabel(r"$R$ (" + unit + ")")
    ax.legend(fontsize=6.3, ncol=3, loc="lower left")
    cv_tot = 100 * np.nanstd(tot) / np.nanmean(tot)
    cv_band = max(100 * np.nanstd(S[i]) / np.nanmean(S[i])
                  for i in range(1, S.shape[0]))
    ax.set_title(f"(a)  Total resistance and its composition — the total varies "
                 f"{cv_tot:.0f} %, the most variable window {cv_band:.0f} %",
                 loc="left", fontsize=9)

    # (b) composition only
    ax = fig.add_subplot(gs[1])
    frac = 100.0 * S / tot
    ax.stackplot(tt, frac, colors=cols, alpha=0.92, lw=0)
    for m in marks:
        ax.axvline(m, color="w", lw=0.8, alpha=0.7, zorder=5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("share of total (%)")
    ax.set_title("(b)  The same as shares of the total", loc="left", fontsize=9)

    # (c) is the voltage change explained by the resistance change?
    ax = fig.add_subplot(gs[2])
    ax.plot(tt, tot, "-", lw=1.4, color="#111111", label=r"$R_{tot}$")
    ax.set_ylabel(r"$R_{tot}$ (" + unit + ")")
    ax.set_xlabel("time (h)")
    note = ""
    if volt is not None and len(volt[0]):
        tv, Em = np.asarray(volt[0], float), np.asarray(volt[1], float)
        mv = np.isfinite(tv) & np.isfinite(Em)
        if mv.sum() > 3:
            a2 = ax.twinx()
            a2.plot(tv[mv], np.abs(Em[mv]), "-", lw=1.1, color=COL_E, alpha=0.75)
            a2.set_ylabel(r"$|E|$ (V)", color=COL_E)
            Ei = np.interp(tt, tv[mv], np.abs(Em[mv]))
            n = max(3, len(tt) // 10)
            dE = float(np.nanmean(Ei[-n:]) - np.nanmean(Ei[:n]))
            dR = float(np.nanmean(tot[-n:]) - np.nanmean(tot[:n]))
            gd = np.isfinite(Ei) & np.isfinite(tot)
            r = (float(np.corrcoef(Ei[gd], tot[gd])[0, 1])
                 if gd.sum() > 3 else np.nan)
            if I_A and np.isfinite(dE):
                # the two numbers side by side, without a verdict: EIS gives the slope dE/dI at the
                # working point, so I x dR need not equal the change of the potential
                note = (f"   |  first to last tenth: $\\Delta|E|$ = {1000 * dE:+.0f} mV, "
                        f"$I\\,\\Delta R_{{tot}}$ = {1000 * dR / k * I_A:+.0f} mV")
            if np.isfinite(r):
                note += f"   |  correlation $r$ = {r:+.2f}"
    for m in marks:
        ax.axvline(m, color="0.85", lw=0.7, zorder=0)
    ax.set_title("(c)  Total resistance and the measured potential" + note,
                 loc="left", fontsize=7.6, wrap=True)
    for a in fig.get_axes():
        a.grid(alpha=0.15)
    return fig


# ═════════════════════════════════════════════════════════════════
#  9.  ANIMATION
# ═════════════════════════════════════════════════════════════════

# Named output sizes for the animation.  Video players and slide decks expect
# standard frames, and H.264 additionally requires EVEN pixel dimensions -- an
# odd width silently fails to encode on some ffmpeg builds -- so the geometry is
# derived rather than left to whatever figsize*dpi happens to produce.
ANIM_PRESETS = {
    "720p":  (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k":    (3840, 2160),
}


def _anim_geometry(resolution, base_w_in=12.8):
    """(figsize, dpi, font_scale) for a target frame size.

    Raising dpi alone makes every element bigger in pixels but keeps its size
    RELATIVE to the frame, so a layout that was cramped stays cramped -- it is
    just cramped at higher resolution.  Readable output needs the type scaled
    relative to the figure as well, which is what font_scale carries.
    """
    if isinstance(resolution, (tuple, list)) and len(resolution) == 2:
        w_px, h_px = int(resolution[0]), int(resolution[1])
    else:
        w_px, h_px = ANIM_PRESETS.get(str(resolution).lower(),
                                      ANIM_PRESETS["1080p"])
    dpi = max(50, int(round(w_px / base_w_in)))
    # force even pixel dimensions for the encoder
    w_in = round(w_px / dpi, 6)
    h_in = round(h_px / dpi, 6)
    if int(round(w_in * dpi)) % 2:
        w_in = (int(round(w_in * dpi)) + 1) / dpi
    if int(round(h_in * dpi)) % 2:
        h_in = (int(round(h_in * dpi)) + 1) / dpi
    # 1080p at 12.8 in wide is the reference; scale type with the frame
    font_scale = (w_px / 1920.0) ** 0.5 * float(_cfg("OSC_ANIM_FONT_SCALE", 1.25))
    return (w_in, h_in), dpi, font_scale


def _animate_classic(t, grid, G, B, bands, fe, R_inf, out_path, volt=None, loops=None,
                     marks=(), fps=8, dpi=None, max_frames=400, resolution="1080p",
                     log_fn=print):
    """The original figure-79b animation (OSC_ANIM_STYLE = "classic"): the DRT
    spectrum morphing beside the time series, white matplotlib grid, ohms.

    A static DRT map compresses the spectrum into a colour axis, which is why
    peak SHAPE -- splitting, broadening, a shoulder growing into its own peak --
    is hard to read there.  Playing the spectrum back as a curve restores the
    shape and makes the reader see the redistribution happen rather than infer
    it from a colour gradient.  The time series carry a playhead so the spectrum
    is always anchored to a point in the selectivity and voltage record.

    This is a supporting-information / presentation asset, not evidence: a
    reviewer may never press play, so nothing load-bearing should live only
    here.  Every quantity shown is also in the figures 602, 605 and 701 to 752.

    Writes .mp4 when ffmpeg is available, otherwise .gif.  Returns the path.
    """
    import matplotlib.animation as animation
    n = len(t)
    if n < 3:
        return None
    step = max(1, int(np.ceil(n / max_frames)))
    frames = list(range(0, n, step))

    figsize, dpi_out, fscale = _anim_geometry(resolution)
    if dpi is not None:
        dpi_out = int(dpi)
    base = 10.0 * fscale
    rc = {"font.size": base, "axes.titlesize": base * 1.05,
          "axes.labelsize": base, "xtick.labelsize": base * 0.88,
          "ytick.labelsize": base * 0.88, "legend.fontsize": base * 0.80,
          "lines.linewidth": 1.4 * fscale, "axes.linewidth": 0.9 * fscale}
    _rc_ctx = plt.rc_context(rc)
    _rc_ctx.__enter__()
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0], hspace=0.42, wspace=0.24)
    axD = fig.add_subplot(gs[:2, 0])          # DRT spectrum (large)
    axN = fig.add_subplot(gs[2, 0])           # Nyquist or band bar chart
    axF = fig.add_subplot(gs[0, 1])           # selectivity
    axV = fig.add_subplot(gs[1, 1])           # potential
    axR = fig.add_subplot(gs[2, 1])           # resistances

    cols = _band_colours(len(bands))
    gmax = _vmax(G, 99.5)

    # --- static backdrops -------------------------------------------------
    axD.set_xscale("log")
    axD.set_xlim(grid[0], grid[-1])
    axD.set_ylim(0, gmax * 1.12)
    axD.set_xlabel("Frequency (Hz)")
    axD.set_ylabel(r"$\gamma(\ln\tau)$  ($\Omega$)")
    for (lo, hi, nm), c in zip(bands, cols):
        axD.axvspan(lo, hi, color=c, alpha=0.10, zorder=0)
        axD.text(np.sqrt(lo * hi), gmax * 1.05, nm, ha="center", fontsize=8,
                 color=c, fontweight="bold")
    # faint envelope of every spectrum, so the reader sees the range travelled
    # Envelope of every spectrum, so a viewer sees the range travelled rather
    # than only the current curve.  Frequencies no spectrum reached are all-NaN
    # columns; suppress the warning and drop them from the envelope.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_lo, g_hi = np.nanmin(G, axis=0), np.nanmax(G, axis=0)
    _ok = np.isfinite(g_lo) & np.isfinite(g_hi)
    if _ok.any():
        axD.fill_between(grid[_ok], g_lo[_ok], g_hi[_ok],
                         color="0.85", alpha=0.55, lw=0, zorder=0)
    (ln_drt,) = axD.plot([], [], "-", lw=2.2, color="#111111", zorder=5)
    # Sit the clock BELOW the band labels: at 0.94 it collided with the first
    # label, which lives at the left edge of the same row.
    txt_t = axD.text(0.015, 0.855, "", transform=axD.transAxes, fontsize=11,
                     fontweight="bold")

    few = fe.dropna(subset=["t_h"])
    axF.plot(few["t_h"], few["FE_CO"], "-", lw=1.0, color=COL_CO, label=r"FE$_{CO}$")
    axF.plot(few["t_h"], few["FE_H2"], "-", lw=1.0, color=COL_H2, label=r"FE$_{H_2}$")
    axF.set_ylabel("FE (%)")
    axF.legend(fontsize=6.5, ncol=2, loc="center left")

    has_v = volt is not None and len(volt[0]) and np.isfinite(volt[1]).any()
    if has_v:
        tv, Em = np.asarray(volt[0], float), np.asarray(volt[1], float)
        mv = np.isfinite(tv) & np.isfinite(Em)
        axV.plot(tv[mv], np.abs(Em[mv]), "-", lw=1.0, color=COL_E)
        axV.set_ylabel(r"$|E|$ (V)")
    else:
        axV.text(0.5, 0.5, "no potential record", ha="center", va="center",
                 transform=axV.transAxes, color="gray", fontsize=9)

    Rtot = np.asarray(R_inf, float).copy()
    for _, _, nm in bands:
        Rtot = Rtot + np.asarray(B[nm + "_R"], float)
    for (lo, hi, nm), c in zip(bands, cols):
        axR.plot(t, B[nm + "_R"], "-", lw=1.0, color=c, label=nm)
    axR.plot(t, Rtot, "-", lw=1.6, color="#111111", label="total")
    axR.set_ylabel(r"$R$ ($\Omega$)")
    axR.set_xlabel("time (h)")
    axR.legend(fontsize=6.0, ncol=len(bands) + 1)

    for ax in (axF, axV, axR):
        ax.set_xlim(float(np.nanmin(t)), float(np.nanmax(t)))
        for m in marks:
            ax.axvline(m, color="0.86", lw=0.7, zorder=0)
        ax.grid(alpha=0.15)
    playheads = [ax.axvline(t[0], color="#C2401C", lw=1.6, zorder=6)
                 for ax in (axF, axV, axR)]

    # bottom-left: live band composition as a bar chart (works with no raw Z)
    xb = np.arange(len(bands))
    barsR = axN.bar(xb, [np.nan] * len(bands), color=cols, alpha=0.9)
    axN.set_xticks(xb)
    axN.set_xticklabels([nm for _, _, nm in bands], fontsize=8)
    axN.set_ylabel(r"$R$ ($\Omega$)")
    axN.set_ylim(0, float(np.nanmax([np.nanmax(B[nm + "_R"])
                                     for _, _, nm in bands])) * 1.15)
    txt_tot = axN.text(0.98, 0.90, "", transform=axN.transAxes, ha="right",
                       fontsize=9, fontweight="bold")

    fig.suptitle("CO$_2$ electrolysis — DRT, selectivity, "
                 "potential and resistance", y=0.975, fontsize=11)

    def update(i):
        ln_drt.set_data(grid, G[i])
        txt_t.set_text(f"t = {t[i]:.2f} h")
        for ph in playheads:
            ph.set_xdata([t[i], t[i]])
        for b, (_, _, nm) in zip(barsR, bands):
            v = B[nm + "_R"][i]
            b.set_height(0.0 if not np.isfinite(v) else v)
        txt_tot.set_text(f"total {Rtot[i]:.3f} $\\Omega$"
                         if np.isfinite(Rtot[i]) else "")
        return [ln_drt, txt_t, txt_tot, *playheads, *barsR]

    try:
        import publication_style as _p
        _p.sanitize_unicode_scripts(fig)
    except Exception:
        pass
    ani = animation.FuncAnimation(fig, update, frames=frames,
                                  interval=1000 / fps, blit=False)
    stem = os.path.splitext(out_path)[0]
    # WHICH FILE YOU GET DEPENDS ON WHETHER ffmpeg IS INSTALLED.
    # ffmpeg present -> .mp4;  absent -> .gif.  ffmpeg does not ship with
    # matplotlib or with Python, so on a stock Windows/conda install there is
    # usually NO ffmpeg and the output is a GIF.  Looking for a .mp4 that was
    # never written is the most common reason for "the video is missing".
    import matplotlib.animation as _a
    # Windows/Spyder trap: matplotlib finds ffmpeg with shutil.which(), which
    # searches PATH.  A Spyder launched from `base` while merely USING the
    # co2rr interpreter often does not have that env's Library\bin on PATH, so
    # an ffmpeg that is definitely installed is still not found.  An explicit
    # path in settings.py removes the guesswork.
    _ff = _cfg("OSC_FFMPEG_PATH", None)
    if _ff:
        if os.path.exists(_ff):
            plt.rcParams["animation.ffmpeg_path"] = str(_ff)
        else:
            log_fn(f"   [osc] OSC_FFMPEG_PATH does not exist: {_ff}")
    # Bitrate has to grow with frame area or a 1080p/4K export looks blockier
    # than the 720p one it replaced.
    px = figsize[0] * dpi_out * figsize[1] * dpi_out
    bitrate = int(max(2400, 2400 * px / (1920 * 1080)))
    _auto_ff = _find_ffmpeg(log_fn)
    if _auto_ff:
        plt.rcParams["animation.ffmpeg_path"] = _auto_ff
    have_ffmpeg = _a.writers.is_available("ffmpeg")
    if not have_ffmpeg:
        log_fn("   [osc] ffmpeg not found -> writing a GIF instead of MP4. "
               "For MP4: conda install -c conda-forge ffmpeg  (or pip install "
               "imageio-ffmpeg)")
    path = None
    try:
        if have_ffmpeg:
            path = stem + ".mp4"
            ani.save(path, writer=_a.FFMpegWriter(fps=fps, bitrate=bitrate), dpi=dpi_out)
        else:
            path = stem + ".gif"
            ani.save(path, writer=_a.PillowWriter(fps=fps), dpi=dpi_out)
    except Exception as ex:
        log_fn(f"   [osc] {'MP4' if have_ffmpeg else 'GIF'} writer failed "
               f"({type(ex).__name__}: {ex}); retrying as GIF")
        try:
            path = stem + ".gif"
            ani.save(path, writer=_a.PillowWriter(fps=fps), dpi=dpi_out)
        except Exception as ex2:
            log_fn(f"   [osc] GIF writer also failed ({type(ex2).__name__}: {ex2})"
                   " -- no animation written")
            plt.close(fig)
            try:
                _rc_ctx.__exit__(None, None, None)
            except Exception:
                pass
            return None
    plt.close(fig)
    try:
        _rc_ctx.__exit__(None, None, None)   # restore the global rcParams
    except Exception:
        pass
    if path and os.path.exists(path):
        log_fn(f"   [done] animation ({len(frames)} frames, "
               f"{int(round(figsize[0] * dpi_out))}x{int(round(figsize[1] * dpi_out))} px, "
               f"{os.path.getsize(path) / 1e6:.2f} MB) -> {os.path.abspath(path)}")
    else:
        log_fn("   [osc] animation reported success but no file on disk -- "
               "check write permissions on the output folder")
        return None
    return path


# ── deck-style animation (presentation + latest manuscript look) ─────────
# The figure-79b video used to be a white matplotlib grid in raw ohms with an
# auto palette. This version follows the talk and the paper: Lato type, the
# fixed-window band palette, area-specific units (Ω cm²), band labels written
# as frequency ranges, and the Resolve -> Integrate -> Track layout of the
# framework slide. The old look is kept as OSC_ANIM_STYLE = "classic".
ANIM_THEMES = {
    # dark: the conference deck (#18202B background, card panels)
    "dark": dict(bg="#18202B", card="#1C2532", edge="#2A3543", ink="#E9EEF2",
                 body="#D9E1E6", muted="#8E9AA8", dim="#707C8B", grid="#2A3543",
                 accent="#4CC9BC", co="#FF8B3D", h2="#B98CFF", volt="#E9EEF2",
                 env_alpha=0.06, tint_alpha=0.07, fill_alpha=0.50,
                 bands=["#D6BF8F", "#B8922F", "#7CC7C0", "#2AA198", "#9FB3C8", "#C792EA"]),
    # light: the manuscript / SI palette (settings.PUBLICATION_COLORS wins)
    "light": dict(bg="#FFFFFF", card="#F5F7FA", edge="#DDE3EA", ink="#1B2430",
                  body="#2B3542", muted="#5E6B7A", dim="#8994A3", grid="#E4E9EF",
                  accent="#007C91", co="#a61c3c", h2="#8e44ad", volt="#222222",
                  env_alpha=0.10, tint_alpha=0.08, fill_alpha=0.55,
                  bands=["#C0AF84", "#8C6D1F", "#7BAEAE", "#0F6B6B", "#3CA53C", "#9B7BC6"]),
}


def _anim_theme(name, n_bands):
    th = dict(ANIM_THEMES.get(str(name).lower(), ANIM_THEMES["dark"]))
    if str(name).lower() == "light":
        pc = _cfg("PUBLICATION_COLORS", None) or {}
        th["co"] = pc.get("fe_co", th["co"])
        th["h2"] = pc.get("fe_h2", th["h2"])
        th["volt"] = pc.get("voltage", th["volt"])
        th["accent"] = pc.get("eis_fit", th["accent"])
        if _FIXED_BAND_COLOURS and len(_FIXED_BAND_COLOURS) == n_bands:
            th["bands"] = list(_FIXED_BAND_COLOURS)
    pal = th["bands"]
    th["bands"] = (pal * (1 + n_bands // len(pal)))[:n_bands]
    return th


def _find_ffmpeg(log_fn=print):
    """Path to an ffmpeg executable, or None (with a log line saying where it looked).

    1. OSC_FFMPEG_PATH, if set.
    2. Exactly what the original code relied on: matplotlib's own check, i.e.
       "ffmpeg" on PATH (or animation.ffmpeg_path).
    3. Every usual install folder, because Spyder's PATH depends on how it was
       started: this Python's environment, the conda root (base) and every
       sibling env (an ffmpeg installed into base or another env is found too),
       winget / Chocolatey / Scoop / C:\\ffmpeg on Windows.
    4. The copy bundled with `pip install imageio-ffmpeg` (matplotlib never
       looks there by itself).
    """
    import glob
    import shutil
    import sys
    import matplotlib.animation as _a
    tried = []
    ff = _cfg("OSC_FFMPEG_PATH", None)
    if ff:
        if os.path.isfile(str(ff)):
            return str(ff)
        log_fn(f"   [osc] OSC_FFMPEG_PATH does not exist: {ff} -- searching elsewhere")
        tried.append("OSC_FFMPEG_PATH")
    try:
        if _a.writers.is_available("ffmpeg"):
            b = str(plt.rcParams["animation.ffmpeg_path"])
            return shutil.which(b) or b
    except Exception:
        pass
    for name in ("ffmpeg", "ffmpeg.exe"):
        p = shutil.which(name)
        if p:
            return p
    tried.append("PATH")

    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    roots = [sys.prefix, os.environ.get("CONDA_PREFIX", "")]
    ce = os.environ.get("CONDA_EXE", "")                      # <root>\Scripts\conda.exe
    if ce:
        roots.append(os.path.dirname(os.path.dirname(ce)))
    for r in list(roots):
        tag = os.sep + "envs" + os.sep
        if r and tag in r:
            roots.append(r.split(tag)[0])                     # conda root = base env
    for r in list(roots):
        if r and os.path.isdir(os.path.join(r, "envs")):
            roots += glob.glob(os.path.join(r, "envs", "*"))  # sibling envs
    cands = []
    for r in dict.fromkeys(x for x in roots if x):
        cands += [os.path.join(r, "Library", "bin", exe), os.path.join(r, "bin", exe),
                  os.path.join(r, "Scripts", exe)]
    if os.name == "nt":
        la = os.environ.get("LOCALAPPDATA", "")
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        cands += [os.path.join(la, "Microsoft", "WinGet", "Links", exe),
                  r"C:\ffmpeg\bin\ffmpeg.exe", os.path.join(pf, "ffmpeg", "bin", exe),
                  r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
                  os.path.join(os.path.expanduser("~"), "scoop", "shims", exe)]
        cands += glob.glob(os.path.join(la, "Microsoft", "WinGet", "Packages", "*FFmpeg*",
                                        "*", "bin", exe))
    for c in dict.fromkeys(cands):
        if c and os.path.isfile(c):
            return c
    tried.append(f"{len(set(cands))} install folders (this env, conda base + sibling envs"
                 + (", winget / Chocolatey / Scoop / C:\\ffmpeg" if os.name == "nt" else "") + ")")
    try:
        import imageio_ffmpeg
        c = imageio_ffmpeg.get_ffmpeg_exe()
        if c and os.path.isfile(c):
            return c
        tried.append("imageio-ffmpeg (no binary)")
    except Exception:
        tried.append("imageio-ffmpeg (not installed)")
    log_fn(f"   [osc] ffmpeg search: Python = {sys.executable}; checked " + "; ".join(tried))
    return None


def _ffmpeg_encoders(path):
    """Video encoder names this ffmpeg build offers (empty set if unknown)."""
    import subprocess
    try:
        out = subprocess.run([path, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, timeout=20).stdout
    except Exception:
        return set()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0].startswith("V"):
            names.add(parts[1])
    return names


def _ffmpeg_can_encode(path, codec, args=()):
    """True if this ffmpeg can actually encode a few tiny frames with `codec`.
    Builds list GPU encoders (h264_nvenc, h264_qsv, ...) even on machines without
    that GPU, so the list alone would cost a full failed render."""
    import subprocess
    cmd = [path, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
           "color=c=black:s=320x240:r=24:d=0.25", "-frames:v", "4", "-c:v", codec,
           "-pix_fmt", "yuv420p", *args, "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=30).returncode == 0
    except Exception:
        return False


def _anim_font(log_fn=print):
    """Return (family, found). Lato is the deck/paper face; it is looked up in
    matplotlib's cache first, then in the usual font folders (per-user Windows
    installs are often missing from the cache), then a sans-serif fallback."""
    from matplotlib import font_manager as fm
    want = str(_cfg("OSC_ANIM_FONT", "Lato"))

    def have(name):
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            return True
        except Exception:
            return False

    if not have(want):
        import glob
        dirs = [_cfg("OSC_ANIM_FONT_DIR", None),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
                os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
                os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts"),
                os.path.expanduser("~/Library/Fonts"), "/Library/Fonts", "/usr/share/fonts"]
        for d in dirs:
            if not d or not os.path.isdir(d):
                continue
            for p in glob.glob(os.path.join(d, "**", want + "*.[ot]tf"), recursive=True):
                try:
                    fm.fontManager.addfont(p)
                except Exception:
                    pass
        try:
            fm._get_font.cache_clear()
        except Exception:
            pass
        try:
            fm.fontManager._findfont_cached.cache_clear()
        except Exception:
            pass
    if have(want):
        return want, True
    log_fn(f"   [osc] font '{want}' not found -- the video falls back to a system "
           f"sans-serif. Install Lato (fonts.google.com/specimen/Lato) or point "
           f"OSC_ANIM_FONT_DIR at its .ttf files for the deck look.")
    for alt in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if have(alt):
            return alt, False
    return "DejaVu Sans", False


def _nice_num(x):
    """Band-edge numbers as the paper writes them: snap to a round value within
    4 % (grid edges land on 0.0999 or 1947 Hz), else 2 significant figures."""
    if not np.isfinite(x) or x <= 0:
        return "?"
    e = 10.0 ** np.floor(np.log10(x))
    m = x / e
    for c in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 8, 10):
        if abs(m - c) / c <= 0.04:
            v = c * e
            break
    else:
        v = float(f"{x:.2g}")
    v = float(f"{v:.6g}")
    return str(int(v)) if v == int(v) else f"{v:g}"


def _font_ok(name):
    from matplotlib import font_manager as fm
    try:
        fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        return True
    except Exception:
        return False


def _band_range_label(lo, hi):
    """'0.1–2 Hz', '20–250 Hz', '0.25–2 kHz' -- the paper's band names, built
    from the edges actually used (after clipping to the measured window)."""
    if hi >= 1000 and lo >= 100:
        return f"{_nice_num(lo / 1000)}–{_nice_num(hi / 1000)} kHz"
    return f"{_nice_num(lo)}–{_nice_num(hi)} Hz"


def animate(t, grid, G, B, bands, fe, R_inf, out_path, volt=None, loops=None,
            marks=(), fps=8, dpi=None, max_frames=400, resolution="1080p",
            log_fn=print):
    """Animate the run (figure 753). Dispatches on OSC_ANIM_STYLE:
    "deck" (default) = the presentation / manuscript look, "classic" = the
    original white grid. Same arguments and return value either way."""
    if str(_cfg("OSC_ANIM_STYLE", "deck")).lower() == "classic":
        return _animate_classic(t, grid, G, B, bands, fe, R_inf, out_path, volt=volt,
                                loops=loops, marks=marks, fps=fps, dpi=dpi,
                                max_frames=max_frames, resolution=resolution,
                                log_fn=log_fn)
    return _animate_deck(t, grid, G, B, bands, fe, R_inf, out_path, volt=volt,
                         marks=marks, fps=fps, dpi=dpi, max_frames=max_frames,
                         resolution=resolution, log_fn=log_fn)


def _animate_deck(t, grid, G, B, bands, fe, R_inf, out_path, volt=None, marks=(),
                  fps=8, dpi=None, max_frames=400, resolution="1080p", log_fn=print):
    """Resolve -> Integrate -> Track, played back spectrum by spectrum.

    * Resolve: the current DRT, filled per fixed window, over the faint range
      the run travelled and the dashed mean of the first OSC_ANIM_NORM_H hours.
    * Integrate: the four band resistances as bars, with a dashed tick at each
      band's starting level, and R_inf / R_total read out underneath.
    * Track: selectivity, cell voltage and R / R_0 drawn up to the playhead;
      oscillation peaks are marked as the playhead reaches them.

    OSC_ANIM_FPS keeps its meaning (spectra per second); OSC_ANIM_SUBFRAMES
    in-between frames interpolate gamma and every trace, so the curve morphs
    instead of jumping. Nothing here is new evidence: every number is also in
    the figures 602, 605 and 701 to 752 and the 701_oscillation_bands.csv table.
    """
    import warnings
    import matplotlib.animation as _a
    from matplotlib.patches import FancyBboxPatch, Circle

    path = None
    t = np.asarray(t, float)
    G = np.asarray(G, float)
    R_inf = np.asarray(R_inf, float)
    marks = sorted(float(m) for m in marks if np.isfinite(m))
    t_cap = _cfg("OSC_ANIM_T_MAX_H", None)
    if t_cap is not None and not (np.isfinite(t).any() and np.nanmax(t) > float(t_cap)):
        t_cap = None                               # the series ends before the cap: show all of it, and no further
    if t_cap is not None:
        t_cap = float(t_cap)
        keep = t <= t_cap + 1e-9
        if keep.sum() >= 3:
            t, G, R_inf = t[keep], G[keep], R_inf[keep]
            B = {k: np.asarray(v)[keep] for k, v in B.items()}
            if fe is not None:
                fe = fe[fe["t_h"] <= t_cap]
            if volt is not None and len(volt[0]):
                mv_ = np.asarray(volt[0], float) <= t_cap
                volt = tuple(np.asarray(v_)[mv_] for v_ in volt)
            marks = [m for m in marks if m <= t_cap]
        else:
            t_cap = None
    n = len(t)
    if n < 3:
        return None
    nb = len(bands)

    # ---- units: area-specific (Ω cm²) like the manuscript -------------------
    area_flag = _cfg("OSC_ANIM_AREA_NORMALISE", None)
    if area_flag is None:
        area_flag = bool(_cfg("EIS_REPORT_ASR", True))
    area = float(_cfg("ELECTRODE_AREA_CM2", 1.0) or 1.0) if area_flag else 1.0
    unit = r"$\Omega\,$cm$^{2}$" if area_flag else r"$\Omega$"
    G = G * area
    Rb = np.vstack([np.asarray(B[nm + "_R"], float) * area for _, _, nm in bands])
    Ri = R_inf * area
    with np.errstate(invalid="ignore"):
        Rt = Ri + np.nansum(Rb, axis=0)
    Rt[~np.isfinite(Ri) | np.all(~np.isfinite(Rb), axis=0)] = np.nan

    # ---- reference state for R/R0 and the dashed spectrum --------------------
    norm_h = float(_cfg("OSC_ANIM_NORM_H", 3.5) or 0.0)
    ref = t <= (np.nanmin(t) + norm_h)
    if ref.sum() < 3:
        ref = np.zeros(n, bool)
        ref[:min(3, n)] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Rb0 = np.nanmean(Rb[:, ref], axis=1)
        Rt0 = np.nanmean(Rt[ref])
        g_ref = np.nanmean(G[ref], axis=0)
        g_lo, g_hi = np.nanpercentile(G, 5, axis=0), np.nanpercentile(G, 95, axis=0)
        gmax = float(np.nanpercentile(G, 99.7))
    nRb = Rb / Rb0[:, None]
    nRt = Rt / Rt0 if np.isfinite(Rt0) and Rt0 > 0 else np.full(n, np.nan)

    # ---- frame schedule: subsample spectra, then interpolate in between -----
    step = max(1, int(np.ceil(n / max_frames)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    sub = max(1, int(_cfg("OSC_ANIM_SUBFRAMES", 3)))
    fps_out = max(1, int(fps)) * sub
    # Slow motion around each oscillation: playback slows smoothly on the
    # approach, is slowest at the H2 peak (OSC_ANIM_SLOW_FACTOR x) and is back to
    # normal OSC_ANIM_SLOW_WINDOW_H hours either side. More in-between frames are
    # interpolated there, so the slow stretch stays smooth.
    slow = max(1.0, float(_cfg("OSC_ANIM_SLOW_FACTOR", 5.0) or 1.0))
    sig = max(1e-3, float(_cfg("OSC_ANIM_SLOW_WINDOW_H", 1.5)) / 2.0)

    def slow_w(tt):
        if slow <= 1.0 or not marks:
            return 1.0
        return 1.0 + (slow - 1.0) * max(np.exp(-0.5 * ((tt - m) / sig) ** 2) for m in marks)

    us = []
    for a, b in zip(idx[:-1], idx[1:]):
        k = max(1, int(round(sub * slow_w(0.5 * (t[a] + t[b])))))
        us += [a + (b - a) * s / k for s in range(k)]
    us.append(float(idx[-1]))
    hold0 = int(round(float(_cfg("OSC_ANIM_HOLD_START_S", 1.0)) * fps_out))
    hold1 = int(round(float(_cfg("OSC_ANIM_HOLD_END_S", 3.0)) * fps_out))
    schedule = [us[0]] * hold0 + us + [us[-1]] * hold1

    def lerp_row(M, u):                      # M: (n, ...) -> row at fractional u
        i0 = int(np.floor(u))
        a = u - i0
        if a < 1e-9 or i0 >= len(M) - 1:
            return M[min(i0, len(M) - 1)]
        return (1 - a) * M[i0] + a * M[i0 + 1]

    def lerp_col(M, u):                      # M: (k, n) -> (k,)
        i0 = int(np.floor(u))
        a = u - i0
        if a < 1e-9 or i0 >= M.shape[1] - 1:
            return M[:, min(i0, M.shape[1] - 1)]
        return (1 - a) * M[:, i0] + a * M[:, i0 + 1]

    def t_at(u):
        i0 = int(np.floor(u))
        a = u - i0
        return t[i0] if a < 1e-9 or i0 >= n - 1 else (1 - a) * t[i0] + a * t[i0 + 1]

    # ---- theme, type, geometry ----------------------------------------------
    th = _anim_theme(_cfg("OSC_ANIM_THEME", "dark"), nb)
    import logging
    _fm_log = logging.getLogger("matplotlib.font_manager")
    _fm_level = _fm_log.level
    _fm_log.setLevel(logging.ERROR)            # no "findfont: weight 900" spam per frame
    family, have_lato = _anim_font(log_fn)
    fam_black = family + " Black" if _font_ok(family + " Black") else family
    fam_light = family + " Light" if _font_ok(family + " Light") else family

    def fams(w):
        return [fam_black if w >= 800 else fam_light if w <= 300 else family, "DejaVu Sans"]
    figsize, dpi_out, _ = _anim_geometry(resolution)
    if dpi is not None:
        dpi_out = int(dpi)
    W, H = 1920.0, 1080.0                      # layout units: 1080p pixels
    px_per_in = W / figsize[0]
    fs_scale = float(_cfg("OSC_ANIM_FONT_SCALE", 1.25)) / 1.25

    def F(px):                                 # font size given in 1080p pixels
        return px * 72.0 / px_per_in * fs_scale

    rc = {"font.family": [family, "DejaVu Sans"], "font.size": F(18),
          "mathtext.default": "regular", "axes.unicode_minus": True,
          "text.color": th["ink"], "axes.edgecolor": th["edge"],
          "axes.labelcolor": th["muted"], "xtick.color": th["muted"],
          "ytick.color": th["muted"], "xtick.labelcolor": th["muted"],
          "ytick.labelcolor": th["muted"], "axes.linewidth": 1.0,
          "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0,
          "ytick.minor.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
          "savefig.facecolor": th["bg"], "figure.facecolor": th["bg"]}
    _rc = plt.rc_context(rc)
    _rc.__enter__()
    try:
        fig = plt.figure(figsize=figsize, dpi=dpi_out)
        fig.patch.set_facecolor(th["bg"])
        bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
        bg.set_xlim(0, W)
        bg.set_ylim(H, 0)
        bg.axis("off")

        def ax_at(x0, y0, x1, y1, **kw):       # axes from a pixel box (y down)
            a = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H], **kw)
            a.set_facecolor("none")
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(th["edge"])
            a.tick_params(labelsize=F(17))
            return a

        def txt(x, y, s, size=18, color=None, weight=400, ha="left", va="baseline", **kw):
            return bg.text(x, y, s, fontsize=F(size), color=color or th["ink"],
                           fontweight=weight, fontfamily=fams(weight), ha=ha, va=va, **kw)

        def card(x0, y0, x1, y1, num, title, subtitle):
            bg.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                        boxstyle="round,pad=0,rounding_size=16",
                                        fc=th["card"], ec=th["edge"], lw=1.2))
            bg.add_patch(Circle((x0 + 44, y0 + 44), 17, fc="none", ec=th["accent"], lw=1.6))
            txt(x0 + 44, y0 + 45, str(num), 17, th["accent"], 900, ha="center", va="center")
            txt(x0 + 78, y0 + 52, title, 28, th["ink"], 900)
            txt(x0 + 78, y0 + 82, subtitle, 18, th["muted"])

        bcol = th["bands"]
        labels = [_band_range_label(lo, hi) for lo, hi, _ in bands]
        roles = list(_FIXED_BAND_ROLES) if (_FIXED_BAND_ROLES and
                                            len(_FIXED_BAND_ROLES) == nb) else [""] * nb

        # ---- header ----------------------------------------------------------
        title = _cfg("OSC_ANIM_TITLE", "Tracking resistances with operando DRT")
        if title:
            txt(60, 66, title, 32, th["ink"], 900)
        sub_bits = ["DRT integrated over fixed frequency windows",
                    "One spectrum per GEIS cycle"]
        if area_flag:
            sub_bits.append(f"Electrode area = {_nice_num(area)} cm²")
        txt(60, 102, ". ".join(sub_bits) + ".", 19, th["muted"])
        clock = txt(1860, 74, "", 44, th["ink"], 300, ha="right")
        counter = txt(1860, 104, "", 18, th["muted"], ha="right")

        # ---- card 1: Resolve (current DRT) ------------------------------------
        card(60, 132, 1150, 600, 1, "Resolve", "DRT of the current spectrum")
        axD = ax_at(170, 252, 1112, 518)
        axD.set_xscale("log")
        axD.set_xlim(grid[0], grid[-1])
        axD.set_ylim(0, gmax * 1.08 if np.isfinite(gmax) and gmax > 0 else 1)
        axD.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        axD.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: (f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")))
        axD.grid(axis="y", color=th["grid"], lw=1.0)
        axD.spines["left"].set_visible(False)
        axD.set_xlabel("frequency (Hz)", fontsize=F(19), color=th["muted"], labelpad=8)
        axD.set_ylabel(r"$\gamma$ (" + unit + ")", fontsize=F(19), color=th["muted"], labelpad=10)
        for (lo, hi, _), c in zip(bands, bcol):
            axD.axvspan(lo, hi, color=c, alpha=th["tint_alpha"], lw=0, zorder=0)
            axD.axvspan(lo, hi, ymin=1.012, ymax=1.040, color=c, lw=0, clip_on=False)
            axD.axvline(hi, color=th["bg"], lw=2.0, ymin=1.0, ymax=1.045, clip_on=False)
        ok = np.isfinite(g_lo) & np.isfinite(g_hi)
        if ok.any():
            axD.fill_between(grid[ok], g_lo[ok], g_hi[ok], color=th["ink"],
                             alpha=th["env_alpha"], lw=0, zorder=1)
        if np.isfinite(g_ref).any():
            axD.plot(grid, g_ref, "--", color=th["muted"], lw=1.4, zorder=3)
        (ln_g,) = axD.plot([], [], "-", color=th["ink"], lw=2.6, zorder=5,
                           solid_joinstyle="round")
        fills = []
        ev_tag = txt(1112, 172, "", 22, th["h2"], 700, ha="right")
        ev_info = []
        for j, m in enumerate(marks):
            pk = np.nan
            if fe is not None and len(fe):
                w_ = fe[(fe["t_h"] >= m - 0.75) & (fe["t_h"] <= m + 0.75)]["FE_H2"]
                pk = float(np.nanmax(w_)) if len(w_) and np.isfinite(w_).any() else np.nan
            ev_info.append((m, f"H$_2$ event {j + 1}" + (f"  ·  FE peak {pk:.0f} %" if np.isfinite(pk) else "")))
        txt(1112, 200, f"dashed: mean of the first {norm_h:g} h  ·  shaded: 5–95 % range",
            15, th["dim"], ha="right")     # short: it shares the line with the subtitle of the card

        # ---- card 2: Integrate (band resistances) -------------------------------
        card(1180, 132, 1860, 600, 2, "Integrate", "One resistance per window")
        axB = ax_at(1236, 262, 1834, 476)
        axB.spines["left"].set_visible(False)
        axB.set_yticks([])
        axB.set_xticks([])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bmax = float(np.nanmax(Rb)) if np.isfinite(Rb).any() else 1.0
        axB.set_xlim(-0.6, nb - 0.4)
        axB.set_ylim(0, bmax * 1.18)
        txt(1236, 238, r"R$_{\rm band}$ (" + unit + ")", 17, th["muted"])
        bars = axB.bar(np.arange(nb), np.zeros(nb), width=0.6, color=bcol, zorder=3)
        for k in range(nb):
            if np.isfinite(Rb0[k]):
                axB.plot([k - 0.36, k + 0.36], [Rb0[k]] * 2, "--", color=th["muted"],
                         lw=1.3, zorder=4)
        vals = [axB.text(k, 0, "", ha="center", va="bottom", fontsize=F(22),
                         fontweight=700, color=th["ink"], zorder=5) for k in range(nb)]
        xc = [1236 + (k + 0.6) / nb * (1834 - 1236) for k in range(nb)]
        for k in range(nb):
            txt(xc[k], 504, labels[k], 18 if nb <= 4 else 15, bcol[k], 700, ha="center")
            if roles[k]:
                txt(xc[k], 528, roles[k], 16, th["muted"], ha="center")
        rinf_txt = txt(1236, 572, "", 18, th["muted"])
        rtot_txt = txt(1834, 572, "", 18, th["muted"], ha="right")
        txt(1834, 238, "dashed: starting level", 15, th["dim"], ha="right")

        # ---- card 3: Track (time series) -----------------------------------------
        card(60, 624, 1860, 1034, 3, "Track", "Selectivity, cell voltage and resistance")
        tmin, tmax = float(np.nanmin(t)), float(np.nanmax(t))
        if t_cap is not None:
            tmax = t_cap
        x_left = 0.0 if tmin < 0.05 * tmax else tmin
        has_v = volt is not None and len(volt[0]) and np.isfinite(np.asarray(volt[1], float)).any()
        has_fe = fe is not None and len(fe) and np.isfinite(fe["FE_H2"].to_numpy(float)).any()
        strips = (["fe"] if has_fe else []) + (["v"] if has_v else []) + ["r"]
        x0p, x1p = 250, 1620
        top, bot, gap = 742, 976, 16
        hts = {"fe": 1.0, "v": 0.75, "r": 1.25}
        tot_h = (bot - top) - gap * (len(strips) - 1)
        unit_h = tot_h / sum(hts[s] for s in strips)
        axes, y = {}, top
        for s in strips:
            h = hts[s] * unit_h
            a = ax_at(x0p, y, x1p, y + h)
            a.set_xlim(x_left, tmax)
            a.spines["left"].set_visible(False)
            a.grid(axis="y", color=th["grid"], lw=1.0)
            a.tick_params(axis="x", labelbottom=(s == strips[-1]))
            if s != strips[-1]:
                a.spines["bottom"].set_visible(False)
            axes[s] = (a, y, y + h)
            y += h + gap

        def right_labels(items, y0, y1, ax):
            """Static labels in the right margin at each series' final value,
            nudged apart so they never overlap."""
            if not items:
                return
            lo, hi = ax.get_ylim()
            pos = []
            for text_, col, v in items:
                fy = y1 - (v - lo) / (hi - lo) * (y1 - y0) if np.isfinite(v) else (y0 + y1) / 2
                pos.append([min(max(fy, y0 + 6), y1 - 2), text_, col])
            pos.sort(key=lambda p: p[0])
            sp, lim = 21, y1 + 8
            for i in range(1, len(pos)):
                pos[i][0] = max(pos[i][0], pos[i - 1][0] + sp)
            over = pos[-1][0] - lim
            if over > 0:
                pos[-1][0] = lim
                for i in range(len(pos) - 2, -1, -1):
                    pos[i][0] = min(pos[i][0], pos[i + 1][0] - sp)
            for fy, text_, col in pos:
                txt(x1p + 16, fy + 6, text_, 17, col, 700)

        lines = {}
        if "fe" in axes:
            a, y0, y1 = axes["fe"]
            a.set_ylim(0, 100)
            a.set_yticks([0, 50, 100])
            txt(230 - 64, (y0 + y1) / 2 + 6, "FE (%)", 17, th["muted"], ha="right")
            few = fe.dropna(subset=["t_h"]).sort_values("t_h")
            ft = few["t_h"].to_numpy(float)
            fco, fh2 = few["FE_CO"].to_numpy(float), few["FE_H2"].to_numpy(float)
            lines["co"] = (a.plot([], [], color=th["co"], lw=2.0)[0], ft, fco)
            lines["h2"] = (a.plot([], [], color=th["h2"], lw=2.0)[0], ft, fh2)
            for j, (text_, col) in enumerate((("CO", th["co"]), ("H$_2$", th["h2"]))):
                txt(x1p + 16, (y0 + y1) / 2 - 10.5 + 21 * j + 6, text_, 17, col, 700)
        if "v" in axes:
            a, y0, y1 = axes["v"]
            tv, Ev = np.asarray(volt[0], float), np.abs(np.asarray(volt[1], float))
            mv = np.isfinite(tv) & np.isfinite(Ev)
            tv, Ev = tv[mv], Ev[mv]
            o = np.argsort(tv)
            tv, Ev = tv[o], Ev[o]
            sel = (tv >= tmin - 1e-9) & (tv <= tmax + 1e-9)
            vlo, vhi = (np.nanpercentile(Ev[sel], [0.5, 99.5]) if sel.sum() > 3
                        else (np.nanmin(Ev), np.nanmax(Ev)))
            pad = 0.12 * max(vhi - vlo, 1e-3)
            a.set_ylim(vlo - pad, vhi + pad)
            a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
            a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
            txt(230 - 64, (y0 + y1) / 2 + 6, "|E| (V)", 17, th["muted"], ha="right")
            lines["v"] = (a.plot([], [], color=th["volt"], lw=1.6)[0], tv, Ev)
        a, y0, y1 = axes["r"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rmax = float(np.nanmax(np.r_[nRb.ravel(), nRt]))
        rmax = max(1.5, np.ceil(rmax * 1.08 * 2) / 2)
        a.set_ylim(0, rmax)
        a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        a.axhline(1.0, color=th["muted"], lw=1.0, ls=(0, (3, 4)), alpha=0.8)
        txt(230 - 64, (y0 + y1) / 2 + 6, r"R / R$_0$", 17, th["muted"], ha="right")
        a.set_xlabel("")
        txt(x1p + 40, bot + 32, "time (h)", 17, th["muted"])
        rl = []
        for k in range(nb):
            lines[f"b{k}"] = (a.plot([], [], color=bcol[k], lw=1.8)[0], t, nRb[k])
            fin = nRb[k][np.isfinite(nRb[k])]
            rl.append((labels[k], bcol[k], fin[-1] if len(fin) else np.nan))
        if np.isfinite(nRt).any():
            lines["tot"] = (a.plot([], [], color=th["ink"], lw=2.8, zorder=6)[0], t, nRt)
            fin = nRt[np.isfinite(nRt)]
            rl.append((r"R$_{\rm total}$", th["ink"], fin[-1]))
        # a legend in band order (slow -> fast, then total), centred on the strip:
        # labels pinned to final values would sit beside the wrong line mid-run
        ys0 = (y0 + y1) / 2 - 21 * (len(rl) - 1) / 2
        for j, (text_, col, _) in enumerate(rl):
            txt(x1p + 16, ys0 + 21 * j + 6, text_, 17, col, 700)

        # playhead + oscillation markers
        heads = [axes[s][0].axvline(tmin, color=th["accent"], lw=1.8, zorder=8) for s in strips]
        mk_art = []
        top_ax = axes[strips[0]][0]
        for j, m in enumerate(marks):
            arts = [axes[s][0].axvspan(m - 0.012 * (tmax - tmin), m + 0.012 * (tmax - tmin),
                                       color=th["h2"], alpha=0.12, lw=0, zorder=0) for s in strips]
            arts.append(top_ax.text(m, 1.0, str(j + 1), transform=top_ax.get_xaxis_transform(),
                                    ha="center", va="bottom", fontsize=F(15), fontweight=900,
                                    fontfamily=fams(900), color=th["h2"], clip_on=False))
            for x_ in arts:
                x_.set_visible(False)
            mk_art.append((m, arts))

        foot = _cfg("OSC_ANIM_FOOTNOTE", None)
        if foot is None:
            foot = (f"R$_0$ = mean of the first {norm_h:g} h. Bands are fixed windows of the DRT; "
                    f"R$_{{\\rm total}}$ = R$_\\infty$ + $\\Sigma$R$_{{\\rm band}}$."
                    + (" Numbered marks: H$_2$ FE peaks." if len(mk_art) else ""))
        if foot:
            txt(60, 1062, foot, 15, th["dim"])

        # ---- per-frame update ------------------------------------------------------
        def update(u):
            for p in fills:
                p.remove()
            fills.clear()
            g = lerp_row(G, u)
            ln_g.set_data(grid, g)
            for (lo, hi, _), c in zip(bands, bcol):
                m = (grid >= lo) & (grid <= hi) & np.isfinite(g)
                if m.sum() > 1:
                    fills.append(axD.fill_between(grid[m], 0, g[m], color=c,
                                                  alpha=th["fill_alpha"], lw=0, zorder=2))
            tt = t_at(u)
            i_near = int(round(u))
            clock.set_text(f"t = {tt:.1f} h")
            counter.set_text(f"spectrum {i_near + 1} of {n}")
            rb = lerp_col(Rb, u)
            for k, (bar, v) in enumerate(zip(bars, rb)):
                v = float(v) if np.isfinite(v) else 0.0
                bar.set_height(v)
                top_ = max(v, float(Rb0[k]) if np.isfinite(Rb0[k]) else 0.0)
                vals[k].set_position((k, top_ + bmax * 0.03))
                vals[k].set_text(f"{v:.2f}" if v > 0 else "")
            ri, rt = float(lerp_row(Ri, u)), float(lerp_row(Rt, u))
            rinf_txt.set_text(r"R$_\infty$  " + (f"{ri:.2f}" if np.isfinite(ri) else "–"))
            rtot_txt.set_text(r"R$_{\rm total}$  " + (f"{rt:.2f}" if np.isfinite(rt) else "–")
                              + "  " + unit)
            for key, (ln, xs, ys) in lines.items():
                m = xs <= tt
                if key.startswith("b") or key == "tot":
                    if m.any() and np.isfinite(ys[m][-1]) and tt > xs[m][-1]:
                        j = int(np.searchsorted(xs, tt))
                        if j < len(xs) and np.isfinite(ys[j]):
                            a_ = (tt - xs[j - 1]) / (xs[j] - xs[j - 1])
                            ln.set_data(np.r_[xs[m], tt], np.r_[ys[m], (1 - a_) * ys[j - 1] + a_ * ys[j]])
                            continue
                ln.set_data(xs[m], ys[m])
            for h in heads:
                h.set_xdata([tt, tt])
            if ev_info:
                m_, lab_ = min(ev_info, key=lambda e: abs(e[0] - tt))
                a_ = float(np.exp(-0.5 * ((tt - m_) / sig) ** 2))
                ev_tag.set_text(lab_ if a_ > 0.25 else "")
                ev_tag.set_alpha(min(1.0, (a_ - 0.25) / 0.35) if a_ > 0.25 else 0.0)
            for m_, arts in mk_art:
                vis = tt >= m_ - (1.67 * sig if slow > 1.0 else 0.0) - 1e-9   # with the slow-down
                for x_ in arts:
                    x_.set_visible(vis)

        # ---- write ------------------------------------------------------------------
        stem = os.path.splitext(out_path)[0]
        ff_path = _find_ffmpeg(log_fn)
        if ff_path:
            plt.rcParams["animation.ffmpeg_path"] = ff_path
        have_ffmpeg = bool(ff_path) and _a.writers.is_available("ffmpeg")
        px = figsize[0] * dpi_out * figsize[1] * dpi_out
        kbps = int(max(8000, 8000 * px / (1920 * 1080)))
        attempts = []
        if have_ffmpeg:
            enc = _ffmpeg_encoders(ff_path)
            crf = int(_cfg("OSC_ANIM_CRF", 18))
            mk = lambda codec, args, br=-1: (lambda: _a.FFMpegWriter(
                fps=fps_out, codec=codec, bitrate=br,
                extra_args=["-pix_fmt", "yuv420p"] + args + ["-movflags", "+faststart"]))
            # 1) libx264, constant quality: in GPL builds (pip imageio-ffmpeg, gyan.dev,
            #    conda-forge's gpl variant). conda-forge's DEFAULT ffmpeg is LGPL and has none.
            # 2) otherwise the first other H.264 encoder that really works here
            #    (OpenH264, Windows Media Foundation, GPU encoders).
            # Each candidate is test-encoded on a few tiny frames first.
            for h, h_args, br in (("libx264", ["-crf", str(crf), "-preset", "medium", "-tune", "animation"], -1),
                                  ("libopenh264", [], kbps), ("h264_mf", [], kbps),
                                  ("h264_nvenc", [], kbps), ("h264_qsv", [], kbps), ("h264_amf", [], kbps)):
                if (not enc or h in enc) and _ffmpeg_can_encode(ff_path, h):
                    attempts.append((f"MP4 / H.264 ({h})", stem + ".mp4", mk(h, h_args, br)))
                    break
            # 3) MPEG-4 Part 2 is built into EVERY ffmpeg, so an MP4 is always possible
            attempts.append(("MP4 / MPEG-4", stem + ".mp4", mk("mpeg4", ["-q:v", "2"])))
            log_fn(f"   [osc] ffmpeg: {ff_path}  (encoders tried in order: "
                   + ", ".join(a[0].split("(")[-1].rstrip(")") if "(" in a[0] else "mpeg4"
                               for a in attempts) + ")")
        else:
            log_fn("   [osc] ffmpeg not found -> writing a GIF instead of MP4. Quickest fix, in "
                   "the Spyder console of this environment:  %pip install imageio-ffmpeg  "
                   "(bundles ffmpeg with H.264; no PATH changes needed). Or set OSC_FFMPEG_PATH "
                   "to an ffmpeg.exe.")
        attempts.append(("GIF", stem + ".gif", lambda: _a.PillowWriter(fps=min(fps_out, 25))))
        log_fn(f"   [osc] rendering {len(schedule)} frames ({len(idx)} spectra, {sub} "
               f"sub-frames, up to {slow:g}x slower at {len(marks)} oscillation(s), "
               f"{fps_out} fps, {len(schedule) / fps_out:.0f} s, theme "
               f"'{_cfg('OSC_ANIM_THEME', 'dark')}', font {family})")
        path = None
        for label, cand, make in attempts:
            try:
                writer = make()
                with writer.saving(fig, cand, dpi=dpi_out):
                    last = None
                    for u in schedule:
                        if u != last:
                            update(u)
                            last = u
                        writer.grab_frame(facecolor=th["bg"])
                if os.path.exists(cand) and os.path.getsize(cand) > 0:
                    path = cand
                    break
            except Exception as ex:
                err = str(getattr(ex, "stderr", "") or "").strip().splitlines()
                log_fn(f"   [osc] {label} writer failed ({type(ex).__name__})"
                       + (f": {err[-1]}" if err else f": {ex}")
                       + ("; trying the next option" if (label, cand, make) != attempts[-1] else ""))
        plt.close(fig)
    finally:
        try:
            _rc.__exit__(None, None, None)
        except Exception:
            pass
        _fm_log.setLevel(_fm_level)
    if path and os.path.exists(path):
        log_fn(f"   [done] animation ({len(schedule)} frames, "
               f"{int(round(figsize[0] * dpi_out))}x{int(round(figsize[1] * dpi_out))} px, "
               f"{os.path.getsize(path) / 1e6:.2f} MB) -> {os.path.abspath(path)}")
        return path
    log_fn("   [osc] no animation written")
    return None


# ═════════════════════════════════════════════════════════════════
#  10.  SLOW CHANGES OVER THE SERIES
# ═════════════════════════════════════════════════════════════════
def degradation_metrics(t, B, bands, R_inf):
    """Quantities for the slow change of a series, next to its cycles.

    A cell that oscillates moves resistance back and forth in every cycle, so
    the trace of a window mixes a swing that comes back with a drift that does
    not. For every spectrum this gives the resistance of each frequency
    window, the capacitance that goes with it (C = 1 / (2 pi f_c R), with f_c
    the centre frequency of the window), the ohmic resistance, the total, and
    the ratio of the resistance in the lower half of the windows to that in
    the upper half ("low / high": a number without a unit, so that it can be
    compared between cells of different size).

    Nothing here says what a window is: the split is by frequency alone.

    Returns a DataFrame (one row per spectrum) and a dict of the trends
    (Spearman rho against time, the median of the first and of the last 15 %
    of the series, their change in per cent and per hour).
    """
    from scipy.stats import spearmanr
    names = [nm for _, _, nm in bands]
    half = max(1, len(names) // 2)
    slow, fast = names[:half], names[half:]

    D = pd.DataFrame({"t_h": np.asarray(t, float),
                      "R_inf": np.asarray(R_inf, float)})
    for nm in names:
        R = np.asarray(B[nm + "_R"], float)
        fc = np.asarray(B[nm + "_fc"], float)
        D[nm + "_R"] = R
        with np.errstate(divide="ignore", invalid="ignore"):
            D[nm + "_C_mF"] = np.where((fc > 0) & (R > 0),
                                       1000.0 / (2 * np.pi * fc * R), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = D[[nm + "_R" for nm in slow]].sum(axis=1) if slow else np.nan
        den = D[[nm + "_R" for nm in fast]].sum(axis=1) if fast else np.nan
        D["slow_fast_ratio"] = np.where(np.asarray(den, float) > 0, num / den, np.nan)
    D["R_tot"] = D["R_inf"] + D[[nm + "_R" for nm in names]].sum(axis=1)

    stats, span = {}, (float(np.nanmax(t)) - float(np.nanmin(t)))
    head = D[D.t_h <= np.nanmin(t) + 0.15 * span]
    tail = D[D.t_h >= np.nanmax(t) - 0.15 * span]
    for c in ["R_inf", "R_tot", "slow_fast_ratio"] + [nm + "_R" for nm in names]:
        v = D[c].to_numpy(float)
        m = np.isfinite(v) & np.isfinite(D.t_h.to_numpy(float))
        if m.sum() < 8:
            continue
        rho, pval = spearmanr(D.t_h[m], v[m])
        e, l = float(head[c].median()), float(tail[c].median())
        rate = (l - e) / span if span > 0 else np.nan
        stats[c] = dict(rho=float(rho), p=float(pval), early=e, late=l,
                        pct=100 * (l / e - 1) if e else np.nan, rate_per_h=rate)
    if slow and fast:
        stats["_ratio_label"] = f"({' + '.join(slow)}) / ({' + '.join(fast)})"
    return D, stats


# ═════════════════════════════════════════════════════════════════
#  11.  THE POLARISATION RESISTANCE AT EACH CYCLE
# ═════════════════════════════════════════════════════════════════
def arc_growth_per_cycle(t, B, bands, R_inf, C, phase_pad_h=None):
    """How much the Nyquist semicircle grows in each individual oscillation.

    R_pol = sum of the band resistances = the arc diameter.  Reported per cycle
    against the LOCAL baseline (the mean of the pre- and post-event windows),
    not against the run mean, because the baseline itself drifts upward over a
    long hold -- measuring every cycle against a fixed reference would fold that
    drift into the swing and inflate the later cycles.

    Also reports R_inf over the same window, so that the two can be compared.

    Returns one row per cycle with the baseline, the peak, the swing factor and
    the change in R_inf.
    """
    names = [nm for _, _, nm in bands]
    t = np.asarray(t, float)
    Rpol = np.sum([np.asarray(B[nm + "_R"], float) for nm in names], axis=0)
    Ri = np.asarray(R_inf, float)
    if C is None or getattr(C, "empty", True):
        return pd.DataFrame()
    real = C[~C.is_control] if "is_control" in C.columns else C
    if real.empty:
        return pd.DataFrame()
    if phase_pad_h is None:
        phase_pad_h = float(_cfg("OSC_PHASE_OFFSET_H", 0.6))
    rows = []
    for _, r in real.iterrows():
        tp = float(r.t_peak)
        # local baseline: the two flanking windows, so a drifting baseline is
        # subtracted rather than accumulated
        pre = (t >= tp - 2 * phase_pad_h) & (t <= tp - 0.5 * phase_pad_h)
        post = (t >= tp + 0.5 * phase_pad_h) & (t <= tp + 2 * phase_pad_h)
        core = (t >= tp - 0.6 * phase_pad_h) & (t <= tp + 0.6 * phase_pad_h)
        if core.sum() < 1 or (pre.sum() + post.sum()) < 2:
            continue
        base = np.nanmean(np.concatenate([Rpol[pre], Rpol[post]]))
        peak = np.nanmax(Rpol[core])
        base_i = np.nanmean(np.concatenate([Ri[pre], Ri[post]]))
        ri_at = Ri[core][int(np.nanargmax(Rpol[core]))]
        rows.append(dict(
            cycle=int(r.label) if "label" in r.index else len(rows) + 1,
            t_peak_h=tp,
            R_pol_base=base, R_pol_peak=peak,
            swing_x=peak / base if base else np.nan,
            delta_R_pol=peak - base,
            R_inf_base=base_i, R_inf_at_peak=ri_at,
            delta_R_inf=ri_at - base_i,
            pct_R_pol=100 * (peak / base - 1) if base else np.nan,
            pct_R_inf=100 * (ri_at / base_i - 1) if base_i else np.nan,
            FE_H2_peak=float(r.H2_peak) if "H2_peak" in r.index else np.nan))
    return pd.DataFrame(rows)
