"""Publication figures of a long hold, drawn from the tables of a run (Results ->
Publication figures). They follow the layouts of the manuscript figures and the
Nature style of natstyle.py; limits and the spectra shown are taken from the
data of the run instead of being typed in.

Data (`load`)
    one clock for everything: t = hours since the start of the electrolysis,
    with the GC transit time taken off the injection times;
    band resistances = integral of gamma over ln(tau) inside each frequency
    window, over the measured part of each DRT spectrum, times the electrode
    area (ohm cm2);
    transitions = excursions of the H2 FE (`events`): onset, peak, end.

Figures
    series   cell voltage and FE; band resistances with their sum; R_inf with
             the CO2 lost from the gas stream; DRT map                 (Fig. 2)
    states   one transition: voltage and H2 FE, then the Nyquist and DRT
             spectra of four states I-IV                            (Fig. 1b-d)
    cell     the same with the system diagram above it (cell_diagram.py) (Fig. 1)
    phase    band resistances relative to their initial value, their spread,
             and each transition as a loop in the plane of two windows (Fig. 6)
    means    DRT averaged over the CO-selective and over the HER-selective
             scans, and their difference                           (Fig. 3c,d)

Axes
    Every figure takes `limits` = {axis: (from, to)}; either end may be None
    (automatic). AXES lists the axes of each figure. A time axis that begins
    within the first hours of the electrolysis starts at 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import cell_diagram, config, datasets as D, natstyle as ns
from .util import in_average

F = 96485.0
KINDS = {"series": "Time series: FE, voltage, band resistances, DRT map",
         "states": "One transition: voltage, Nyquist and DRT of four states",
         "cell": "Cell diagram and one transition (Figure 1)",
         "phase": "Relative band resistances and transition loops",
         "means": "Mean DRT of the CO-selective and HER-selective scans"}


NOTES = {
    "series": "a, cell voltage and faradaic efficiencies; b, resistance of each frequency window of the DRT "
              "and their sum (broken axis); c, ohmic resistance and the CO₂ lost from the cathode gas stream "
              "(flow estimate; dashed: uptake as carbonate, 0.5 CO₂ per electron); d, DRT map. Grey: transitions.",
    "states": "a, cell voltage and H₂ FE around one transition, with the four spectra marked; b, their Nyquist "
              "spectra (points: measured; lines: impedance rebuilt from the DRT; equal scales) with the "
              "high-frequency intercepts enlarged; c, their DRT spectra with the frequency windows.",
    "cell": "a, the cell and what is recorded (framed in green); b, cell voltage and H₂ FE around one transition, "
            "with the four spectra marked; c, their Nyquist spectra (points: measured; lines: impedance rebuilt "
            "from the DRT; equal scales) with the high-frequency intercepts enlarged; d, their DRT spectra.",
    "phase": "a, resistance of two windows and the total, relative to their mean over the first hours, with "
             "range, quartiles and coefficient of variation; b, each transition as a loop in the plane of the "
             "two windows, from 1 h before the onset to 0.5 h after the end, coloured by the H₂ FE.",
    "means": "a, DRT averaged over the CO-selective scans (H₂ FE within 20 % of the rise above the baseline "
             "around a transition) and over the HER-selective scans (top 40 % of the rise), mean ± s.d.; "
             "b, their difference with its 95 % band and the areas of the two lobes over ln(frequency).",
}

# The axes of each figure that can be given limits: key, name.
_STATE_AXES = [("t", "Time (h)"), ("v", "Cell voltage (V)"), ("h2", "H₂ FE (%)"), ("zre", "Z′ (Ω cm²)"),
               ("zim", "−Z″ (Ω cm²)"), ("zoom", "Z′ in the enlarged part (Ω cm²)"), ("f", "Frequency (Hz)"),
               ("gamma", "γ (Ω cm²)")]
AXES = {
    "series": [("t", "Time (h)"), ("v", "Cell voltage (V)"), ("fe", "FE (%)"),
               ("bands", "Resistance of the windows (Ω cm²)"), ("sum", "Sum of the windows (Ω cm²)"),
               ("rinf", "R∞ (Ω cm²)"), ("co2", "CO₂ lost (sccm)"), ("f", "Frequency (Hz)"),
               ("gamma", "Colour scale, γ (Ω cm²)")],
    "states": _STATE_AXES,
    "cell": _STATE_AXES,
    "phase": [("t", "Time (h)"), ("r", "R / R initial"), ("px", "Loops, horizontal (R / initial)"),
              ("py", "Loops, vertical (R / initial)"), ("h2", "Colour scale, H₂ FE (%)")],
    "means": [("f", "Frequency (Hz)"), ("gamma", "γ (Ω cm²)"), ("dgamma", "Δγ (Ω cm²)")],
}
LOG_AXES = {"f"}


class PaperError(ValueError):
    """The figure cannot be drawn from this run; the message says why."""


@dataclass
class Hold:
    run: Path
    area: float                       # cm2
    current_A: float                  # |I| of the hold
    windows: list[tuple[str, float, float]]
    spectra: dict[int, np.ndarray]    # loop -> [freq_Hz, tau_s, gamma (ohm cm2), in_band], by frequency
    drt: pd.DataFrame                 # per spectrum: loop, t, R_inf, one column per window, R_sum, R_tot, V, H2, CO
    fe: pd.DataFrame                  # t, CO, H2
    v: pd.DataFrame                   # t, V  (hold only)
    ev: pd.DataFrame                  # transitions: n, t_on, t_pk, t_end, H2_base, H2_pk
    carbon: pd.DataFrame = field(default_factory=pd.DataFrame)   # t, lost (sccm)
    carbonate_sccm: float = np.nan    # CO2 taken up as carbonate at this current (0.5 per electron)
    gc_lag_min: float = 0.0
    info: dict = field(default_factory=dict)   # what the run knows about the set-up (cell_diagram.defaults)


class Limits:
    """The limits of the axes of one figure: the user's where given, the
    automatic ones elsewhere. `used` records both, per axis key."""

    def __init__(self, kind: str, want: dict | None = None):
        self.names = dict(AXES[kind])
        self.want = {}
        for k, v in (want or {}).items():
            if k in self.names and v is not None:
                a, b = (list(v) + [None, None])[:2]
                self.want[k] = tuple(None if x is None or not np.isfinite(float(x)) else float(x) for x in (a, b))
        self.used: dict[str, dict] = {}

    def given(self, key: str) -> tuple[float | None, float | None]:
        return self.want.get(key, (None, None))

    def __call__(self, key: str, lo: float, hi: float) -> tuple[float, float]:
        a, b = self.given(key)
        out = (float(lo) if a is None else a, float(hi) if b is None else b)
        if key in LOG_AXES and out[0] <= 0:
            raise PaperError(f"{self.names[key]}: a logarithmic axis starts above 0.")
        if not out[1] > out[0]:
            raise PaperError(f"{self.names[key]}: 'from' ({out[0]:g}) must be below 'to' ({out[1]:g}).")
        self.used[key] = dict(auto=(float(lo), float(hi)), used=out, set=(a is not None, b is not None))
        return out


# ═════════════════════════════════════════════════════════════════
#  data
# ═════════════════════════════════════════════════════════════════
def events(t, h2, prominence: float = 2.0, t_min: float = 0.5) -> pd.DataFrame:
    """Transitions as excursions of the H2 FE: for every maximum of its 3-point
    running median that stands out by `prominence` (percentage points), the
    onset (walking back while it still rises by more than 0.35 pp over two
    points), the peak, and the end (back within a quarter of the rise)."""
    from scipy.signal import find_peaks
    t = np.asarray(t, float)
    s = pd.Series(np.asarray(h2, float)).rolling(3, center=True, min_periods=1).median().to_numpy()
    cols = ["n", "t_on", "t_pk", "t_end", "H2_base", "H2_pk"]
    if len(s) < 7:
        return pd.DataFrame(columns=cols)
    pk, _ = find_peaks(s, prominence=prominence, distance=5)
    out = []
    for p in (p for p in pk if t[p] > t_min):
        i = p
        while i > 2 and (s[i] - s[i - 2]) > 0.35:
            i -= 1
        j, base = p, s[i]
        while j < len(s) - 1 and s[j] > base + 0.25 * (s[p] - base):
            j += 1
        out.append(dict(n=len(out) + 1, t_on=t[i], t_pk=t[p], t_end=t[j], H2_base=s[i], H2_pk=s[p]))
    return pd.DataFrame(out, columns=cols)


def band_resistance(a: np.ndarray, lo: float, hi: float) -> float:
    """Resistance of the measured part of one DRT spectrum between two
    frequencies: integral of gamma over ln(tau). `a` = [f, tau, gamma, in_band]."""
    a = a[a[:, 3] > 0]
    a = a[np.argsort(a[:, 1])]
    m = (a[:, 0] >= lo) & (a[:, 0] < hi)
    return float(np.trapezoid(a[m, 2], np.log(a[m, 1]))) if m.sum() > 1 else 0.0


def load(run: Path, windows=None, gc_lag_min: float | None = None, prominence: float = 2.0) -> Hold:
    """Everything the figures need from a run folder. gc_lag_min: gas transit
    time from the cell to the GC; None = the GC_DELAY_MIN of the run."""
    run = Path(run)
    windows = [tuple(w) for w in (windows or ns.WINDOWS)]
    sp = D.load_one(run, "drt_spectra")
    bands = D.load_one(run, "drt_bands")
    if sp is None or bands is None or sp.df.empty:
        raise PaperError("This run has no DRT spectra of a long hold (602_EIS_DRT_spectra_hold), "
                         "which these figures are drawn from.")
    try:
        s = config.load(run / "settings_used.yaml")
    except Exception:
        s = {}
    area = float(s.get("ELECTRODE_AREA_CM2") or 1.0)
    lag = float(s.get("GC_DELAY_MIN") or 0.0) if gc_lag_min is None else float(gc_lag_min)

    spectra, rows = {}, []
    b = bands.df.sort_values(D.T_H).reset_index(drop=True)
    groups = list(sp.df.groupby("loop", sort=True))
    for k, (loop, g) in enumerate(groups):
        a = g[["freq_Hz", "tau_s", "gamma_Ohm", "in_band"]].to_numpy(float)
        a = a[np.argsort(a[:, 0])]
        a[:, 2] *= area
        spectra[int(loop)] = a
        t = float(g[D.T_H].iloc[0])
        r_inf = float(b["R_inf"].iloc[int(np.argmin(np.abs(b[D.T_H].to_numpy(float) - t)))]) * area
        row = dict(loop=int(loop), t=t, R_inf=r_inf)
        for lab, lo, hi in windows:
            row[lab] = band_resistance(a, lo, hi)
        rows.append(row)
    drt = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    labs = [w[0] for w in windows]
    drt["R_sum"] = drt[labs].sum(axis=1)
    drt["R_tot"] = drt["R_sum"] + drt["R_inf"]

    vi = D.load_one(run, "vi_hold")
    v = pd.DataFrame(columns=["t", "V"])
    current = np.nan
    if vi is not None and not vi.df.empty and D.T_H in vi.df.columns:
        d = vi.df[[D.T_H, "E_V", "I_mA"]].dropna()
        hold = d[d["I_mA"].abs() >= 0.8 * d["I_mA"].abs().max()]
        v = pd.DataFrame({"t": hold[D.T_H].to_numpy(float), "V": hold["E_V"].to_numpy(float)}).sort_values("t")
        current = float(hold["I_mA"].abs().median()) / 1000.0
    tv, vv = v["t"].to_numpy(float), v["V"].to_numpy(float)
    # mean cell voltage over the 10 min of galvanostatic operation before each sweep
    drt["V"] = [float(vv[(tv >= t - 10 / 60) & (tv < t)].mean()) if ((tv >= t - 10 / 60) & (tv < t)).any()
                else np.nan for t in drt["t"]]

    fe = pd.DataFrame(columns=["t", "CO", "H2"])
    ft = D.load_one(run, "fe")
    if ft is not None and "FE_total" in ft.df:
        d = ft.df[ft.df["FE_total"].notna()]
        d = d[in_average(d)]                    # the points that count in the averages
        fe = pd.DataFrame({"t": d[D.T_H].to_numpy(float) - lag / 60.0, "CO": d["FE_CO"].to_numpy(float),
                           "H2": d["FE_H2"].to_numpy(float)}).sort_values("t").reset_index(drop=True)
    if len(fe) > 1:
        drt["H2"] = np.interp(drt["t"], fe["t"], fe["H2"])
        drt["CO"] = np.interp(drt["t"], fe["t"], fe["CO"])
    else:
        drt["H2"] = drt["CO"] = np.nan
    ev = events(fe["t"], fe["H2"], prominence) if len(fe) else events([], [])

    carbon, limit = pd.DataFrame(columns=["t", "lost"]), np.nan
    cb = D.load_one(run, "carbon")
    if cb is not None and "CO2_lost_flow_umol_s" in cb.df:
        vm = float(s.get("MOLAR_VOLUME_L_MOL") or 24.2) * 1000.0          # mL per mol
        d = cb.df[[D.T_H, "CO2_lost_flow_umol_s"]].dropna()
        carbon = pd.DataFrame({"t": d[D.T_H].to_numpy(float) - lag / 60.0,
                               "lost": d["CO2_lost_flow_umol_s"].to_numpy(float) * 1e-6 * vm * 60.0})
        if np.isfinite(current):
            limit = current / (2 * F) * vm * 60.0
    return Hold(run, area, current, windows, spectra, drt, fe, v, ev, carbon.sort_values("t").reset_index(drop=True),
                limit, lag, _info(run, s, area, current, drt, ft, cb))


def _info(run: Path, s: dict, area: float, current: float, drt: pd.DataFrame, ft, cb) -> dict:
    """What the run knows about the set-up, for the labels of the cell diagram."""
    from . import metadata
    try:
        meta = metadata.for_run(run)
    except Exception:
        meta = {}
    out = dict(catalyst=s.get("CATALYST") or meta.get("catalyst"), area_cm2=area, membrane=meta.get("membrane"))
    if np.isfinite(current) and area > 0:
        out["j_mA_cm2"] = 1000.0 * current / area
    kind, conc = s.get("ANOLYTE_TYPE") or meta.get("electrolyte"), s.get("ANOLYTE_CONC_M") or meta.get("electrolyte_M")
    if kind:
        out["anolyte"] = str(kind)
        try:
            out["anolyte_mM"] = 1000.0 * float(conc)
        except (TypeError, ValueError):
            pass
    if cb is not None and "mfc_sccm" in cb.df and cb.df["mfc_sccm"].notna().any():
        out["feed_sccm"] = float(cb.df["mfc_sccm"].median())
    elif meta.get("co2_flow_sccm"):
        out["feed_sccm"] = float(meta["co2_flow_sccm"])
    if ft is not None and len(ft.df) > 2:
        from . import products
        out["products"] = list(products.headline_order(ft.df.columns))
        out["gc_min"] = 60.0 * float(np.median(np.diff(np.sort(ft.df[D.T_H].to_numpy(float)))))
    if len(drt) > 2:
        out["eis_min"] = 60.0 * float(np.median(np.diff(drt["t"].to_numpy(float))))
    return out


def sweep_range(h: Hold) -> tuple[float, float] | None:
    """Highest and lowest frequency of the impedance sweeps of the hold (Hz), from the measured points."""
    pts = D.load_one(h.run, "eis_pts")
    if pts is None or pts.df.empty or "freq_Hz" not in pts.df:
        return None
    d = pts.df
    if "I_dc_mA" in d and np.isfinite(h.current_A):
        d = d[d["I_dc_mA"].abs() >= 0.8e3 * h.current_A]
    f = d["freq_Hz"].to_numpy(float)
    f = f[np.isfinite(f) & (f > 0)]
    return (float(f.max()), float(f.min())) if f.size else None


def diagram_labels(h: Hold) -> dict:
    """The labels of the cell diagram, as far as this run knows them."""
    info = dict(h.info)
    try:
        rng = sweep_range(h)
    except Exception:
        rng = None
    if rng:
        info["f_hi_Hz"], info["f_lo_Hz"] = rng
    return cell_diagram.defaults(info)


def _from_zero(t_min: float, t_max: float) -> float:
    """Where a time axis starts: at 0 when the data begin within the first
    hours of the electrolysis (the first tenth of the axis), so that 0 is on it."""
    return 0.0 if 0.0 <= t_min <= 0.1 * t_max else float(t_min)


# ═════════════════════════════════════════════════════════════════
#  drawing helpers
# ═════════════════════════════════════════════════════════════════
def _colors(h: Hold) -> dict:
    return {w[0]: ns.BANDS.get(w[0], ns.BAND_RAMP[i % len(ns.BAND_RAMP)]) for i, w in enumerate(h.windows)}


def _shade(ax, h: Hold, t0, t1, y=None, numbers=True):
    import matplotlib.patheffects as pe
    for _, e in h.ev.iterrows():
        a, b = max(e.t_on, t0), min(e.t_end + 0.5, t1)
        if b <= a:
            continue
        ax.axvspan(a, b, color=ns.SHADE, lw=0, zorder=0)
        if y is not None and numbers:
            ax.text((a + b) / 2, y, str(int(e.n)), ha="center", va="top", fontsize=7, fontweight="bold",
                    color=ns.INK2, zorder=20, path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])


def _thin(x, y, n=5000):
    step = max(1, len(x) // n)
    return x[::step], y[::step]


def _gaps(t, *ys, factor: float = 4.0):
    """Break a line where the sampling pauses: NaN after every interval longer
    than `factor` times the usual one, so that no straight segment bridges it."""
    t = np.asarray(t, float)
    ys = [np.asarray(y, float) for y in ys]
    if len(t) < 3:
        return (t, *ys)
    dt = np.diff(t)
    cut = np.nonzero(dt > factor * np.median(dt))[0] + 1
    return (np.insert(t, cut, np.nan), *[np.insert(y, cut, np.nan) for y in ys])


def _robust(x, also=(), k: float = 10.0) -> tuple[float, float]:
    """Range of `x` (and the values in `also`) without gross outliers: its
    minimum and maximum, each kept within k scaled median deviations of the
    median. A dip during a transition stays on the axis; a jump of the flow
    reading at the end of a run does not flatten everything else."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med))) or 1e-9
    lo = max(float(x.min()), med - k * mad)
    hi = min(float(x.max()), med + k * mad)
    for v in also:
        if np.isfinite(v):
            lo, hi = min(lo, v), max(hi, v)
    return lo, hi


LEGEND = dict(loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1.6, columnspacing=1.3,
              borderaxespad=0.15, handletextpad=0.5)


def _range(h: Hold, t0, t1) -> tuple[float, float]:
    lo = float(h.drt["t"].min()) if t0 is None else float(t0)
    hi = float(h.drt["t"].max()) if t1 is None else float(t1)
    if hi <= lo:
        raise PaperError("The time range is empty.")
    return lo, hi


# ═════════════════════════════════════════════════════════════════
#  series: the whole hold
# ═════════════════════════════════════════════════════════════════
def series(h: Hold, t0=None, t1=None, gamma_max: float | None = None, limits: dict | None = None):
    """Cell voltage and FE (a), band resistances with their sum on a broken
    axis (b), ohmic resistance with the CO2 lost (c), DRT map (d)."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    lim = Limits("series", limits)
    d_lo, d_hi = _range(h, t0, t1)
    T0, T1 = lim("t", _from_zero(d_lo, d_hi) if t0 is None else d_lo, d_hi)
    col = _colors(h)
    labs = [w[0] for w in h.windows]
    edges = [h.windows[0][1]] + [w[2] for w in h.windows]
    with ns.context():
        X0, WP = 14.0, 150.0
        HA, HB1, HB2, HC, HD = 23.0, 12.0, 25.0, 21.0, 39.0
        LEG, XL = 4.5, 8.5
        ya = LEG
        yb = ya + HA + XL + LEG
        yc = yb + HB1 + HB2 + XL + LEG
        yd = yc + HC + XL + 2.0
        cv = ns.Canvas(yd + HD + XL)
        fig = cv.fig
        d = h.drt[(h.drt["t"] >= T0) & (h.drt["t"] <= T1)]
        if len(d) < 3:
            raise PaperError("Fewer than three spectra in this time range.")
        t = d["t"].to_numpy(float)

        # a: cell voltage and faradaic efficiencies
        ax_v = cv.ax(X0, ya, WP, HA)
        vv = h.v[(h.v["t"] >= T0) & (h.v["t"] <= T1)]
        if len(vv):
            ax_v.plot(*_thin(vv["t"].to_numpy(), vv["V"].to_numpy()), color="black", lw=0.7, label="cell voltage")
            lo, hi = ns.nice(float(vv["V"].quantile(0.002)), float(vv["V"].quantile(0.998)), 0.1, 0.03)
            ax_v.set_ylim(*lim("v", lo, hi))
        ax_v.set_xlim(T0, T1)
        ax_v.set_ylabel("cell voltage (V)")
        ax_v.set_xlabel("time (h)", labelpad=1.5)
        ax_v.tick_params(right=False)
        ax_f = ax_v.twinx()
        f = h.fe[(h.fe["t"] >= T0) & (h.fe["t"] <= T1)]
        tg, co, h2g = _gaps(f["t"], f["CO"], f["H2"])
        ax_f.plot(tg, co, color=ns.FE_CO, lw=0.8, marker="o", ms=0.9, label="CO FE")
        ax_f.plot(tg, h2g, color=ns.FE_H2, lw=0.8, marker="o", ms=0.9, label=r"H$_2$ FE")
        ax_f.set_ylim(*lim("fe", 0, 120))
        if lim.given("fe") == (None, None):
            ax_f.set_yticks(range(0, 101, 20))
        ax_f.set_ylabel("FE (%)")
        _shade(ax_v, h, T0, T1, y=ax_v.get_ylim()[1] - 0.03 * np.ptp(ax_v.get_ylim()))
        h1, l1 = ax_f.get_legend_handles_labels()
        h2, l2 = ax_v.get_legend_handles_labels()
        ax_v.legend(h1 + h2, l1 + l2, ncol=3, **LEGEND)

        # b: band resistances, their sum on a broken axis
        ax_t = cv.ax(X0, yb, WP, HB1)
        ax_b = cv.ax(X0, yb + HB1, WP, HB2)
        ax_t.plot(t, d["R_sum"], color="black", lw=1.0, label="sum of windows")
        for lab in labs:
            ax_b.plot(t, d[lab], color=col[lab], lw=1.0, label=lab)
        top = float(d[labs].to_numpy().max())
        s_lo, s_hi = float(d["R_sum"].min()), float(d["R_sum"].max())
        step = 0.5 if s_hi - s_lo > 1.2 else 0.2
        b_hi = ns.nice(0, top, 0.1, 0.06 * top)[1]
        t_lo, t_hi = ns.nice(s_lo, s_hi, step, 0.08 * (s_hi - s_lo))
        if t_lo <= b_hi:                                       # the sum overlaps the bands: no break needed
            t_lo = b_hi
        t_lo, t_hi = lim("sum", t_lo, t_hi)
        ax_t.set_ylim(t_lo, t_hi)
        ax_b.set_ylim(*lim("bands", 0, b_hi))
        ax_t.spines["bottom"].set_visible(False)
        ax_b.spines["top"].set_visible(False)
        ax_t.tick_params(bottom=False, labelbottom=False)
        ax_b.tick_params(top=False)
        kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=5, linestyle="none", color="k", mec="k", mew=0.6,
                  clip_on=False)
        ax_t.plot([0, 1], [0, 0], transform=ax_t.transAxes, **kw)
        ax_b.plot([0, 1], [1, 1], transform=ax_b.transAxes, **kw)
        for ax in (ax_t, ax_b):
            _shade(ax, h, T0, T1)
            ax.set_xlim(T0, T1)
        _shade(ax_t, h, T0, T1, y=t_hi - 0.04 * (t_hi - t_lo))
        ax_b.set_xlabel("time (h)", labelpad=1.5)
        ax_b.set_ylabel(r"resistance ($\Omega$ cm$^2$)")
        hb, lb = ax_b.get_legend_handles_labels()
        ht, lt = ax_t.get_legend_handles_labels()
        ax_t.legend(hb + ht, lb + lt, ncol=len(labs) + 1, **LEGEND)

        # c: ohmic resistance and the CO2 lost from the cathode gas stream
        ax_r = cv.ax(X0, yc, WP, HC)
        ax_r.plot(t, d["R_inf"], color="black", lw=1.0, label=r"$R_\infty$")
        _shade(ax_r, h, T0, T1)
        ax_r.set_xlim(T0, T1)
        r_lo, r_hi = float(d["R_inf"].min()), float(d["R_inf"].max())
        ax_r.set_ylim(*lim("rinf", *ns.nice(r_lo, r_hi, 0.05, 0.12 * max(r_hi - r_lo, 0.02))))
        ax_r.set_ylabel(r"$R_\infty$ ($\Omega$ cm$^2$)")
        ax_r.set_xlabel("time (h)", labelpad=1.5)
        hh, ll = ax_r.get_legend_handles_labels()
        c = h.carbon[(h.carbon["t"] >= T0) & (h.carbon["t"] <= T1)]
        if len(c) > 7:
            ax_r.tick_params(right=False)
            med = c["lost"].rolling(7, center=True, min_periods=1).median()
            ok = (c["lost"] - med).abs() < 0.8                     # single spikes of the flow readings
            ax_c = ax_r.twinx()
            ax_c.plot(*_gaps(c["t"][ok], c["lost"][ok]), color=ns.CO2_LOST, lw=0.8, zorder=1, label=r"CO$_2$ lost")
            if np.isfinite(h.carbonate_sccm):
                ax_c.axhline(h.carbonate_sccm, color=ns.CO2_LOST, lw=0.6, ls=(0, (2, 2)), label="carbonate limit")
            lo, hi = _robust(c["lost"][ok], also=(h.carbonate_sccm,))
            ax_c.set_ylim(*lim("co2", *ns.nice(lo, hi, 0.5, 0.12 * max(hi - lo, 0.2))))
            ax_c.set_xlim(T0, T1)
            ax_c.set_ylabel(r"CO$_2$ lost (sccm)")
            h2_, l2_ = ax_c.get_legend_handles_labels()
            ax_c.legend(hh + h2_, ll + l2_, ncol=3, **LEGEND)
        else:
            ax_r.legend(hh, ll, ncol=1, **LEGEND)

        # d: DRT map
        ax_h = cv.ax(X0, yd, WP, HD)
        axs = cv.ax(X0 + WP + 0.7, yd, 1.7, HD)
        cax = cv.ax(X0 + WP + 4.2, yd, 2.6, HD)
        f_lo, f_hi = lim("f", edges[0], edges[-1])
        fgrid = np.logspace(np.log10(f_lo), np.log10(f_hi), 220)
        G = np.full((len(fgrid), len(d)), np.nan)
        for j, lp in enumerate(d["loop"]):
            a = h.spectra[int(lp)]
            a = a[a[:, 3] > 0]
            G[:, j] = np.interp(np.log10(fgrid), np.log10(a[:, 0]), a[:, 2], left=np.nan, right=np.nan)
        te = np.concatenate([[t[0] - (t[1] - t[0]) / 2], (t[:-1] + t[1:]) / 2, [t[-1] + (t[-1] - t[-2]) / 2]])
        fe_ = np.logspace(np.log10(f_lo), np.log10(f_hi), len(fgrid) + 1)
        cm = plt.get_cmap("magma").with_extremes(bad="black")
        vmin, vmax = lim("gamma", 0, gamma_max or float(np.ceil(np.nanpercentile(G, 99.5) * 10) / 10))
        im = ax_h.pcolormesh(te, fe_, np.ma.masked_invalid(G), cmap=cm, vmin=vmin, vmax=vmax, shading="flat",
                             rasterized=True)
        ax_h.set_yscale("log")
        ax_h.set_ylim(f_lo, f_hi)
        ax_h.set_xlim(T0, T1)
        ax_h.set_ylabel("frequency (Hz)")
        ax_h.set_xlabel("time (h)", labelpad=1.5)
        for f_ in edges[1:-1]:
            if f_lo < f_ < f_hi:
                ax_h.axhline(f_, color="white", lw=0.6, ls="--")
        for _, e in h.ev.iterrows():
            for x in (e.t_on, e.t_end + 0.5):
                if T0 < x < T1:
                    ax_h.axvline(x, color="white", lw=0.5, ls=":")
        axs.set_yscale("log")
        axs.set_ylim(f_lo, f_hi)
        axs.set_xlim(0, 1)
        axs.axis("off")
        for lab, lo, hi in h.windows:                              # window colours as a strip beside the map
            lo, hi = max(lo, f_lo), min(hi, f_hi)
            if hi <= lo:
                continue
            axs.add_patch(Rectangle((0, lo), 1, hi - lo, fc=col[lab], ec="white", lw=0.5))
            ax_h.text(T1 - 0.008 * (T1 - T0), np.sqrt(lo * hi), lab, color="white", fontsize=6.5,
                      fontweight="bold", ha="right", va="center",
                      path_effects=[pe.withStroke(linewidth=1.4, foreground="black")])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(r"$\gamma$ ($\Omega$ cm$^2$)")
        cb.ax.tick_params(direction="out", length=2, width=ns.LW_TICK)
        cb.outline.set_linewidth(ns.LW_AXES)
        for ax in (ax_v, ax_r, ax_h):
            ax.yaxis.set_label_coords(-0.052, 0.5)
        ax_b.yaxis.set_label_coords(-0.052, (HB1 + HB2) / 2 / HB2)
        for y_, letter in [(ya - LEG, "a"), (yb - LEG, "b"), (yc - LEG, "c"), (yd - 3.2, "d")]:
            cv.letter(1.0, y_ + 0.4, letter)
        ns.sentence_case(fig)
    fig._co2_axes = lim.used
    return fig


# ═════════════════════════════════════════════════════════════════
#  states: one transition and four spectra
# ═════════════════════════════════════════════════════════════════
def pick_states(h: Hold, n: int) -> dict[str, int]:
    """The four spectra that show transition n, one for each state at its
    clearest. They are chosen from the H2 FE at the time of each scan:

      I    the scan with the lowest H2 FE in the hours before the onset
           (from 8 h to 1 h before it, and after the transition before);
      II   on the way up, the scan whose H2 FE is nearest half-way between
           the last scan before the onset and the highest scan;
      III  of the scans within a tenth of the rise of the highest H2 FE (they
           are the same within the error of reading the FE at a scan), the
           one at which the cell voltage has moved furthest;
      IV   the first scan after III at which the H2 FE is down again: within
           5 % of the rise of the lowest value of the next 3 h.

    Without an FE or a voltage at the scans, the times of the transition
    decide: first scan after the onset, nearest the peak, first after the end."""
    if h.ev.empty or n not in set(h.ev["n"].astype(int)):
        raise PaperError("No transition with this number was found in the H2 FE of this run.")
    e = h.ev[h.ev["n"] == n].iloc[0]
    d = h.drt
    t = d["t"].to_numpy(float)
    prev_end = float(h.ev.loc[h.ev["n"] == n - 1, "t_end"].iloc[0]) + 1.0 if n > 1 else float(t.min())
    nxt = h.ev.loc[h.ev["n"] == n + 1, "t_on"]
    next_on = float(nxt.iloc[0]) if len(nxt) else np.inf
    before = d[(d["t"] >= max(prev_end, e.t_on - 8.0)) & (d["t"] <= e.t_on - 1.0)]
    if before.empty:
        before = d[d["t"] < e.t_on]
    after = d[d["t"] > e.t_end + 0.15]
    if before.empty or after.empty:
        raise PaperError("There are no spectra before and after this transition.")
    near = lambda x: int(d["loop"].iloc[int(np.argmin(np.abs(t - x)))])
    one = before.loc[before["H2"].idxmin()] if before["H2"].notna().any() else before.iloc[-1]
    rise = d[(d["t"] > e.t_on) & (d["t"] < e.t_pk)]
    by_time = {"I": int(one["loop"]), "II": int(rise["loop"].iloc[0]) if len(rise) else near(e.t_on),
               "III": near(e.t_pk), "IV": int(after["loop"].iloc[0])}

    base = d[d["t"] <= e.t_on].tail(1)                      # the last scan before the H2 FE starts to rise
    ex = d[(d["t"] > e.t_on) & (d["t"] <= e.t_end) & d["H2"].notna()]
    if base.empty or ex.empty or not np.isfinite(base["H2"].iloc[0]):
        return by_time
    h2_0, top = float(base["H2"].iloc[0]), float(ex["H2"].max())
    height = top - h2_0
    if not height > 0:
        return by_time
    up = ex[ex["t"] <= float(ex.loc[ex["H2"].idxmax(), "t"])]
    two = up.loc[(up["H2"] - (h2_0 + 0.5 * height)).abs().idxmin()]
    plateau = ex[ex["H2"] >= top - 0.1 * height]
    moved = (plateau["V"] - float(base["V"].iloc[0])).abs()
    three = plateau.loc[moved.idxmax() if moved.notna().any() else plateau["H2"].idxmax()]
    rec = d[(d["t"] > float(three["t"])) & (d["t"] <= min(float(three["t"]) + 3.0, next_on)) & d["H2"].notna()]
    down = rec[rec["H2"] <= rec["H2"].min() + 0.05 * (top - rec["H2"].min())] if len(rec) else rec
    four = int(down["loop"].iloc[0]) if len(down) else by_time["IV"]
    if int(two["loop"]) == int(three["loop"]):               # one scan on the way up: II is the scan before it
        earlier = up[up["t"] < float(three["t"])]
        two = earlier.iloc[-1] if len(earlier) else base.iloc[0]
    return {"I": int(one["loop"]), "II": int(two["loop"]), "III": int(three["loop"]), "IV": four}


def _measured(h: Hold, t: float):
    """Measured impedance of the sweep nearest time t: (f, Z' , -Z'') in ohm cm2."""
    pts = D.load_one(h.run, "eis_pts")
    if pts is None or pts.df.empty:
        return None
    d = pts.df
    if "I_dc_mA" in d and np.isfinite(h.current_A):
        d = d[d["I_dc_mA"].abs() >= 0.8e3 * h.current_A]
    first = d.groupby(["file", "cycle"])[D.T_H].min()
    if first.empty:
        return None
    key = first.index[int(np.argmin(np.abs(first.to_numpy(float) - t)))]
    if abs(float(first.loc[key]) - t) > 0.2:                 # not the same sweep
        return None
    g = d[(d["file"] == key[0]) & (d["cycle"] == key[1])].sort_values("freq_Hz")
    return g["freq_Hz"].to_numpy(float), g["Re_Z_Ohm_cm2"].to_numpy(float), g["minus_Im_Z_Ohm_cm2"].to_numpy(float)


def rebuilt(h: Hold, loop: int, f):
    """Impedance rebuilt from a DRT spectrum: Z = R_inf + sum gamma dln(tau) / (1 + j w tau), ohm cm2."""
    a = h.spectra[loop]
    tau = a[:, 1]
    gw = a[:, 2] * np.abs(np.gradient(np.log(tau)))
    r_inf = float(h.drt.loc[h.drt["loop"] == loop, "R_inf"].iloc[0])
    return r_inf + np.sum(gw[None, :] / (1 + 2j * np.pi * np.asarray(f)[:, None] * tau[None, :]), axis=1)


def states(h: Hold, n: int | None = None, loops: dict | None = None, hours_before: float = 7.0,
           limits: dict | None = None, diagram: dict | None = None, reference: bool = True):
    """One transition: cell voltage and H2 FE (a), Nyquist spectra (b) and DRT
    spectra (c) of the four states. `loops` = {"I": loop, ...} overrides the
    spectra chosen by pick_states(). With `diagram` (the labels of
    cell_diagram, {} for those of the run) the system diagram is panel a and
    the others follow as b, c and d; `reference`: draw its reference electrode."""
    if n is None:
        if h.ev.empty:
            raise PaperError("No transition was found in the H2 FE of this run.")
        n = int(h.ev.loc[h.ev["H2_pk"].idxmax(), "n"])
    kind = "states" if diagram is None else "cell"
    lim = Limits(kind, limits)
    st = {**pick_states(h, n), **{k: int(v) for k, v in (loops or {}).items()}}
    missing = [lp for lp in st.values() if lp not in h.spectra]
    if missing:
        raise PaperError(f"There is no spectrum with scan number {missing[0]} in this run.")
    e = h.ev[h.ev["n"] == n].iloc[0]
    col = _colors(h)
    ts = {k: float(h.drt.loc[h.drt["loop"] == lp, "t"].iloc[0]) for k, lp in st.items()}
    W0, W1 = min(ts["I"] - 0.8, e.t_on - hours_before), max(ts["IV"], e.t_end) + 1.2
    W0, W1 = lim("t", max(W0, float(h.drt["t"].min())), W1)
    with ns.context():
        X0, WP = 14.0, 155.0
        HB, HL, HAX, XL, LEG = 30.0, 4.5, 40.0, 8.5, 4.5
        y0 = 0.0 if diagram is None else 1.5 + cell_diagram.H_MM + 3.0
        yb = y0 + LEG
        yl = yb + HB + XL + 1.5
        yc = yl + HL + 3.0
        WC, GX = 70.0, 18.0
        cv = ns.Canvas(yc + HAX + XL)
        fig = cv.fig
        if diagram is not None:
            cell_diagram.draw(cv.ax((ns.W_MM - cell_diagram.W_MM) / 2, 1.5, cell_diagram.W_MM, cell_diagram.H_MM),
                              cell_diagram.clean(diagram, diagram_labels(h)), reference)
        axb = cv.ax(X0, yb, WP, HB)
        vv = h.v[(h.v["t"] >= W0) & (h.v["t"] <= W1)]
        axb.plot(*_thin(vv["t"].to_numpy(), vv["V"].to_numpy(), 4000), color="black", lw=0.9, label="cell voltage")
        axb.set_xlim(W0, W1)
        axb.set_ylabel("cell voltage (V)")
        axb.set_xlabel("time (h)", labelpad=1.5)
        axb.tick_params(right=False, top=False)
        if len(vv):
            lo, hi = ns.nice(float(vv["V"].min()), float(vv["V"].max()), 0.05, 0.02)
            axb.set_ylim(*lim("v", lo, hi))
        ax2 = axb.twinx()
        f = h.fe[(h.fe["t"] >= W0) & (h.fe["t"] <= W1)]
        ax2.plot(*_gaps(f["t"], f["H2"]), color=ns.FE_H2, lw=1.0, marker="o", ms=1.6, label=r"H$_2$ FE")
        ax2.set_ylim(*lim("h2", 0, ns.nice(0, float(f["H2"].max()) if len(f) else 40, 10, 4)[1]))
        ax2.set_ylabel(ns.FE_H2_LABEL)
        ax2.tick_params(top=False)
        h1, l1 = axb.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        axb.legend(h1 + h2, l1 + l2, ncol=2, **LEGEND)
        y1, span = axb.get_ylim()[1], W1 - W0
        for name, t_ in ts.items():
            if not W0 <= t_ <= W1:                                  # outside the time shown
                continue
            c = ns.STATES[name]
            axb.axvspan(t_ - 0.006 * span, t_ + 0.006 * span, color=c, alpha=0.32, lw=0, zorder=1)
            axb.axvline(t_, color=c, lw=1.2, zorder=2)
            axb.plot([t_], [y1], marker="v", ms=5, color=c, clip_on=False, zorder=6)
            left = name == "II"
            axb.text(t_ + (-0.009 if left else 0.009) * span, y1 - 0.03 * np.ptp(axb.get_ylim()), name,
                     color=ns.INK, fontsize=7, fontweight="bold", va="top", ha="right" if left else "left")
        axl = cv.ax(X0, yl, WP, HL)
        axl.axis("off")
        axl.set_xlim(0, 1)
        axl.set_ylim(0, 1)
        for k, name in enumerate(st):                                # the key of the panels
            x0 = k * 0.255
            axl.plot([x0, x0 + 0.034], [0.5, 0.5], color=ns.STATES[name], lw=1.4, solid_capstyle="butt",
                     dash_capstyle="butt", ls=ns.LS_III if name == "III" else "-")
            axl.text(x0 + 0.04, 0.5, f"{name}, {ns.STATE_NAMES[name]} ({ts[name]:.1f} h)", va="center", ha="left",
                     fontsize=7, color=ns.INK)

        # Nyquist, measured points and the impedance rebuilt from the DRT, equal scales
        axc = cv.ax(X0, yc, WC, HAX)
        xs, ys = [], []
        for name, lp in st.items():
            c, ls, z = ns.STATES[name], (ns.LS_III if name == "III" else "-"), (4 if name == "III" else 3)
            a = h.spectra[lp]
            m = _measured(h, ts[name])
            f_lo = float(m[0].min()) if m else float(a[a[:, 3] > 0, 0].min())
            fm = np.logspace(np.log10(f_lo), np.log10(a[a[:, 3] > 0, 0].max()), 400)
            zm = rebuilt(h, lp, fm)
            axc.plot(zm.real, -zm.imag, color=c, lw=1.0, ls=ls, zorder=z)
            xs += [zm.real.min(), zm.real.max()]
            ys.append((-zm.imag).max())
            if m:
                keep = m[2] > -0.06                                    # the inductive tail is not shown
                kw = dict(mfc="white", mec=c, mew=0.5) if name == "III" else dict(mec="none")
                axc.plot(m[1][keep], m[2][keep], ls="none", marker="o", ms=1.7, color=c, zorder=z + 2, **kw)
                xs += [m[1][keep].min(), m[1][keep].max()]
                ys.append(m[2][keep].max())
        axc.axhline(0, color="black", lw=0.5, zorder=1)
        x_lo, x_hi = ns.nice(min(xs), max(xs), 0.5, 0.08)
        y_span = (x_hi - x_lo) * HAX / WC                           # equal scales on both axes
        if max(ys) + 0.1 > y_span - 0.1:                            # taller than the panel: widen x instead
            x_hi = x_lo + (max(ys) + 0.3) * WC / HAX
        x_lo, x_hi = lim("zre", x_lo, x_hi)
        y_lo, y_hi = lim("zim", -0.1, -0.1 + (x_hi - x_lo) * HAX / WC)
        axc.set_xlim(x_lo, x_hi)
        axc.set_ylim(y_lo, y_hi)
        axc.set_aspect("equal", adjustable="box")
        r_inf = {k: float(h.drt.loc[h.drt["loop"] == lp, "R_inf"].iloc[0]) for k, lp in st.items()}
        if y_hi - max(ys) > 0.45 * (y_hi - y_lo) or lim.given("zoom") != (None, None):
            ix0 = np.floor((min(r_inf.values()) - 0.06) * 10) / 10       # room above the arcs: enlarge the intercepts
            ix0, ix1 = lim("zoom", ix0, ix0 + max(0.5, np.ceil((max(r_inf.values()) - ix0 + 0.15) * 10) / 10))
            axi = axc.inset_axes([0.075, 0.5, 0.36, 0.40])
            iy0 = -0.17 * (ix1 - ix0)
            iy1 = iy0 + (ix1 - ix0) * (0.40 * HAX) / (0.36 * WC)
            for line in axc.get_lines():
                axi.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), ls=line.get_linestyle(),
                         lw=line.get_linewidth(), marker=line.get_marker(), ms=line.get_markersize() * 1.4,
                         mfc=line.get_markerfacecolor(), mec=line.get_markeredgecolor(), mew=line.get_markeredgewidth())
            axi.set_xlim(ix0, ix1)
            axi.set_ylim(iy0, iy1)
            axi.set_aspect("equal", adjustable="box")
            axi.tick_params(labelsize=6, top=True, right=True, labeltop=True, labelbottom=False, labelright=True,
                            labelleft=False, pad=1.5)
            y_arrow = 0.6 * iy0
            for nm in ("I", "III"):
                axi.plot([r_inf[nm]] * 2, [0, y_arrow], color=ns.STATES[nm], lw=0.9, ls=(0, (2, 1.5)), zorder=2)
            if abs(r_inf["III"] - r_inf["I"]) > 0.06 * (ix1 - ix0):
                axi.annotate("", xy=(r_inf["III"], y_arrow), xytext=(r_inf["I"], y_arrow),
                             arrowprops=dict(arrowstyle="<->", color=ns.INK, lw=0.8, shrinkA=0, shrinkB=0,
                                             mutation_scale=6))
                axi.text(max(r_inf["I"], r_inf["III"]) + 0.04 * (ix1 - ix0), y_arrow, r"$\Delta R_\infty$",
                         fontsize=7, ha="left", va="center", color=ns.INK)
            axc.indicate_inset_zoom(axi, edgecolor="#6b737d", lw=0.6, alpha=1.0)
        axc.set_xlabel(r"$Z'$ ($\Omega$ cm$^2$)", labelpad=1.5)
        axc.set_ylabel(r"$-Z''$ ($\Omega$ cm$^2$)")

        # DRT of the same spectra, with the frequency windows
        axd = cv.ax(X0 + WC + GX, yc, WP - WC - GX, HAX)
        f_lo, f_hi = lim("f", h.windows[0][1], h.windows[-1][2])
        gmax = 0.0
        for lab, lo, hi in h.windows:
            lo, hi = max(lo, f_lo), min(hi, f_hi)
            if hi <= lo:
                continue
            axd.axvspan(lo, hi, color=col[lab], alpha=0.16, lw=0, zorder=0)
            axd.text(np.sqrt(lo * hi), 0.965, lab, transform=axd.get_xaxis_transform(), fontsize=6,
                     fontweight="bold", ha="center", va="top", color=ns.INK)
        for name, lp in st.items():
            a = h.spectra[lp]
            a = a[(a[:, 3] > 0) & (a[:, 0] >= f_lo) & (a[:, 0] <= f_hi)]
            if not len(a):
                continue
            gmax = max(gmax, float(a[:, 2].max()))
            axd.plot(a[:, 0], a[:, 2], color=ns.STATES[name], lw=1.2, ls=ns.LS_III if name == "III" else "-",
                     zorder=4 if name == "III" else 3)
        axd.set_xscale("log")
        axd.set_xlim(f_lo, f_hi)
        axd.set_ylim(*lim("gamma", 0, np.ceil(max(gmax, 0.05) * 1.16 * 10) / 10))
        axd.set_xlabel("frequency (Hz)", labelpad=1.5)
        axd.set_ylabel(r"$\gamma$ ($\Omega$ cm$^2$)")
        axd.tick_params(top=False)
        letters = "abc" if diagram is None else "bcd"
        if diagram is not None:
            cv.letter(1.0, 0.4, "a")
        cv.letter(1.0, y0 + 0.4, letters[0])
        cv.letter(1.0, yc - 3.4, letters[1])
        cv.letter(X0 + WC + GX - 11.0, yc - 3.4, letters[2])
        ns.sentence_case(fig)
    fig._co2_states = dict(transition=int(n), loops=st, times={k: round(v, 3) for k, v in ts.items()})
    fig._co2_axes = lim.used
    return fig


# ═════════════════════════════════════════════════════════════════
#  phase: relative resistances and transition loops
# ═════════════════════════════════════════════════════════════════
def phase(h: Hold, x: str | None = None, y: str | None = None, t_initial: float = 2.5, t1=None,
          before: float = 1.0, after: float = 0.5, limits: dict | None = None):
    """Band resistances relative to their mean over the first `t_initial`
    hours, with their spread (a), and each transition as a loop in the plane
    of two windows, coloured by the H2 FE (b)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    labs = [w[0] for w in h.windows]
    x = x or labs[0]
    y = y or (labs[2] if len(labs) > 2 else labs[-1])
    if x not in labs or y not in labs or x == y:
        raise PaperError("Choose two different frequency windows.")
    col = _colors(h)
    lim = Limits("phase", limits)
    d_lo, d_hi = _range(h, None, t1)
    T0, T1 = lim("t", _from_zero(d_lo, d_hi), d_hi)
    d = h.drt[h.drt["t"] <= T1]                 # the initial value is that of the first hours, whatever is shown
    if len(d) < 3:
        raise PaperError("Fewer than three spectra in this time range.")
    t = d["t"].to_numpy(float)
    ini = t <= max(t_initial, t[min(2, len(t) - 1)])
    ser = [(x, x, col[x]), (y, y, col[y]), ("R_tot", "total", "black")]
    N = {c: d[c].to_numpy(float) / d[c].to_numpy(float)[ini].mean() for c, *_ in ser}
    ev = h.ev[(h.ev["t_on"] < t.max()) & (h.ev["t_end"] > T0)]
    with ns.context():
        X0, WL, GX, WR = 14.0, 112.0, 13.0, 34.0
        HA, XL, LEG, HP = 36.0, 8.5, 4.5, 34.0
        yp = LEG + HA + XL + 9.0
        cv = ns.Canvas(yp + HP + XL if len(ev) else LEG + HA + XL)
        fig = cv.fig
        axl = cv.ax(X0, LEG, WL, HA)
        axr = cv.ax(X0 + WL + GX, LEG, WR, HA)
        low, top = lim("r", 0, ns.nice(0, max(float(np.nanmax(v)) for v in N.values()), 1.0, 0.25)[1])
        for _, e in ev.iterrows():
            axl.axvspan(e.t_on, e.t_end + 0.5, color=ns.SHADE, lw=0, zorder=0)
            if T0 < (e.t_on + e.t_end + 0.5) / 2 < T1:
                axl.text((e.t_on + e.t_end + 0.5) / 2, top - 0.035 * (top - low), str(int(e.n)), ha="center",
                         va="top", fontsize=7, fontweight="bold", color=ns.INK2)
        for c, lab, cl in ser:
            axl.plot(t, N[c], color=cl, lw=1.0, label=lab, zorder=3 if c == "R_tot" else 2)
        axl.set_ylim(low, top)
        axl.set_xlim(T0, T1)
        axl.set_ylabel(r"$R$ / $R_{\mathrm{initial}}$")
        axl.set_xlabel("time (h)", labelpad=1.5)
        axl.legend(ncol=3, **LEGEND)
        for j, (c, lab, cl) in enumerate(ser):
            v = N[c][np.isfinite(N[c]) & (t >= T0)]             # the spread of what is shown
            b = axr.boxplot(v, positions=[j], widths=0.5, whis=(0, 100), patch_artist=True, showfliers=False)
            for el in b["boxes"]:
                el.set(facecolor=cl, edgecolor=cl, linewidth=0.8)
            for el in b["whiskers"] + b["caps"]:
                el.set(color=cl, linewidth=0.9)
            for el in b["medians"]:
                el.set(color="white", linewidth=1.0)
            axr.text(j, top - 0.035 * (top - low), f"{100 * v.std() / v.mean():.1f}%", ha="center", va="top",
                     fontsize=6.5)
        axr.set_ylim(low, top)
        axr.set_xlim(-0.7, 2.7)
        axr.set_ylabel(r"$R$ / $R_{\mathrm{initial}}$")
        axr.set_xticks(range(3))
        axr.tick_params(axis="x", top=False, length=0)
        axr.set_xticklabels([s.replace(" ", "\n", 1) for _, s, _ in ser], fontsize=6.5)
        axr.set_title("coefficient of variation", fontsize=7, pad=3, fontweight="bold", color=ns.INK)
        cv.letter(1.0, 0.4, "a")
        if len(ev):
            n_ev = min(len(ev), 6)
            wp = min(34.0, (WL + GX + WR - 8.0 - 2.5 * (n_ev - 1)) / n_ev)
            cmap = LinearSegmentedColormap.from_list("h2", ["#e9dff0", "#b88fd0", "#8e44ad", "#4a1d63"])
            norm = Normalize(*lim("h2", 0, max(50.0, float(np.ceil(d["H2"].max() / 10) * 10))))
            xr = [np.inf, -np.inf]
            yr = [np.inf, -np.inf]
            segs = []
            for _, e in ev.iloc[:n_ev].iterrows():
                m = (t >= e.t_on - before) & (t <= e.t_end + after)
                segs.append((int(e.n), N[x][m], N[y][m], d["H2"].to_numpy(float)[m]))
                if m.any():
                    xr = [min(xr[0], N[x][m].min()), max(xr[1], N[x][m].max())]
                    yr = [min(yr[0], N[y][m].min()), max(yr[1], N[y][m].max())]
            xl = lim("px", *ns.nice(min(xr[0], 1.0), max(xr[1], 1.0), 0.5, 0.15))
            yl = lim("py", *ns.nice(min(yr[0], 1.0), max(yr[1], 1.0), 0.1, 0.05))
            for i, (n, xs_, ys_, hs_) in enumerate(segs):
                ax = cv.ax(X0 + i * (wp + 2.5), yp, wp, HP)
                ax.axhline(1, color="#b9bec6", lw=0.5, ls=":", zorder=0)
                ax.axvline(1, color="#b9bec6", lw=0.5, ls=":", zorder=0)
                ax.plot(xs_, ys_, "-", color="#6b7480", lw=0.7, zorder=2)
                ax.scatter(xs_, ys_, s=9, c=hs_, cmap=cmap, norm=norm, ec="#3a424d", lw=0.3, zorder=4)
                if len(xs_):
                    ax.scatter(xs_[:1], ys_[:1], s=30, marker="s", fc="none", ec="black", lw=0.7, zorder=5)
                    ax.scatter(xs_[-1:], ys_[-1:], s=30, marker="D", fc="none", ec="black", lw=0.7, zorder=5)
                ax.set_xlim(*xl)
                ax.set_ylim(*yl)
                ax.set_title(f"transition {n}", fontsize=7, pad=2.5, fontweight="bold", color=ns.INK)
                ax.tick_params(top=False, right=False)
                if i:
                    ax.tick_params(labelleft=False)
                else:
                    ax.set_ylabel(f"$R$ ({y}) / initial")
                    ax.legend(handles=[Line2D([], [], marker="s", ls="none", mfc="none", mec="black", ms=4, label="first"),
                                       Line2D([], [], marker="D", ls="none", mfc="none", mec="black", ms=4, label="last")],
                              loc="lower left", fontsize=6, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.3)
            cv.text(X0 + (n_ev * wp + (n_ev - 1) * 2.5) / 2, yp + HP + 4.6, f"$R$ ({x}) / initial", ha="center",
                    va="top", fontsize=7)
            cax = cv.ax(X0 + n_ev * (wp + 2.5) + 0.5, yp, 2.4, HP)
            cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
            cb.set_label(ns.FE_H2_LABEL)
            cb.ax.tick_params(direction="out", length=2, width=ns.LW_TICK)
            cb.outline.set_linewidth(ns.LW_AXES)
            cv.letter(1.0, yp - 5.0, "b")
        ns.sentence_case(fig)
    fig._co2_axes = lim.used
    return fig


# ═════════════════════════════════════════════════════════════════
#  means: CO-selective versus HER-selective scans
# ═════════════════════════════════════════════════════════════════
def classify(h: Hold, base_frac: float = 0.2, top_frac: float = 0.6) -> np.ndarray:
    """Each spectrum as 0 (CO-selective), 1 (HER-selective) or -1 (neither):
    around every transition, scans with an H2 FE in the top part of the rise
    are HER-selective, scans near the baseline are CO-selective."""
    t, h2 = h.drt["t"].to_numpy(float), h.drt["H2"].to_numpy(float)
    cls = np.full(len(t), -1)
    if h.ev.empty:
        return cls
    T = float(np.median(np.diff(h.ev["t_pk"]))) if len(h.ev) > 1 else 10.0
    for _, e in h.ev.iterrows():
        win = (t > e.t_pk - T / 2) & (t < e.t_pk + T / 2)
        if win.sum() < 3:
            continue
        base = np.nanmin(h2[win])
        amp = e.H2_pk - base
        cls[win & (h2 >= base + top_frac * amp)] = 1
        cls[win & (h2 <= base + base_frac * amp) & (cls != 1)] = 0
    return cls


def means(h: Hold, coverage: float = 0.5, limits: dict | None = None):
    """DRT averaged over the CO-selective and over the HER-selective scans
    (mean and standard deviation), and their difference with its 95 % band."""
    from matplotlib.lines import Line2D
    cls = classify(h)
    n0, n1 = int((cls == 0).sum()), int((cls == 1).sum())
    if n0 < 3 or n1 < 2:
        raise PaperError(f"Too few scans to average: {n0} CO-selective and {n1} HER-selective "
                         "(at least 3 and 2 are needed).")
    lim = Limits("means", limits)
    f_lo, f_hi = lim("f", h.windows[0][1], h.windows[-1][2])
    fg = np.logspace(np.log10(f_lo), np.log10(f_hi), 400)
    G = np.full((len(h.drt), fg.size), np.nan)
    for i, lp in enumerate(h.drt["loop"]):
        a = h.spectra[int(lp)]
        a = a[a[:, 3] > 0]
        G[i] = np.interp(np.log10(fg), np.log10(a[:, 0]), a[:, 2], left=np.nan, right=np.nan)
    import warnings
    stat = {}
    for c in (0, 1):
        Gi = G[cls == c]
        n = np.sum(~np.isnan(Gi), axis=0)
        with warnings.catch_warnings():                    # frequencies no scan of a class reaches stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            stat[c] = (np.nanmean(Gi, axis=0), np.nanstd(Gi, axis=0), Gi.shape[0],
                       n >= max(2, coverage * Gi.shape[0]))
    (g0, s0, _, m0), (g1, s1, _, m1) = stat[0], stat[1]
    m = m0 & m1
    if not m.any():
        raise PaperError("No frequency in this range is covered by both groups of scans.")
    dlt = g1 - g0
    se = np.sqrt(s0 ** 2 / n0 + s1 ** 2 / n1)
    dz = np.where(m, dlt, 0.0)
    pos = float(np.trapezoid(np.clip(dz, 0, None), np.log(fg)))
    neg = float(np.trapezoid(np.clip(dz, None, 0), np.log(fg)))
    col = _colors(h)
    c_co, c_her = ns.STATES["I"], ns.STATES["III"]
    with ns.context():
        X0, WP, HC, HD, GD, XL, LEG = 14.0, 165.0, 44.0, 24.0, 1.5, 8.5, 5.0
        cv = ns.Canvas(LEG + HC + GD + HD + XL, ns.W_MM)
        fig = cv.fig
        ax = cv.ax(X0, LEG, WP, HC)
        axd = cv.ax(X0, LEG + HC + GD, WP, HD)
        for a_ in (ax, axd):
            for lab, lo, hi in h.windows:
                if min(hi, f_hi) > max(lo, f_lo):
                    a_.axvspan(max(lo, f_lo), min(hi, f_hi), color=col[lab], alpha=0.13, lw=0, zorder=0)
            a_.set_xscale("log")
            a_.set_xlim(f_lo, f_hi)
        for lab, lo, hi in h.windows:
            lo, hi = max(lo, f_lo), min(hi, f_hi)
            if hi > lo:
                ax.text(np.sqrt(lo * hi), 0.975, lab, transform=ax.get_xaxis_transform(), fontsize=6,
                        fontweight="bold", ha="center", va="top", color=ns.INK)
        for c, cl, ls in ((0, c_co, "-"), (1, c_her, ns.LS_III)):
            gm, sd, n, mm = stat[c]
            ax.fill_between(fg[mm], (gm - sd)[mm], (gm + sd)[mm], color=cl, alpha=0.18, lw=0, zorder=1)
            ax.plot(fg[mm], gm[mm], color=cl, lw=1.0, ls=ls, zorder=3)
        ax.set_ylim(*lim("gamma", 0, np.ceil(1.2 * max(np.nanmax((g0 + s0)[m0]), np.nanmax((g1 + s1)[m1])) * 10) / 10))
        ax.tick_params(labelbottom=False)
        ax.set_ylabel(r"$\gamma$ ($\Omega$ cm$^2$)")
        ax.legend(handles=[Line2D([], [], color=c_co, lw=1.0, label=f"CO-selective, $n$ = {n0}"),
                           Line2D([], [], color=c_her, lw=1.0, ls=ns.LS_III, label=f"HER-selective, $n$ = {n1}")],
                  ncol=2, **LEGEND)
        axd.axhline(0, color="black", lw=0.4, zorder=2)
        axd.fill_between(fg[m], (dlt - 1.96 * se)[m], (dlt + 1.96 * se)[m], color="0.15", alpha=0.14, lw=0, zorder=1)
        axd.fill_between(fg[m], 0, dlt[m], where=dlt[m] > 0, color=c_her, alpha=0.40, lw=0, zorder=2, interpolate=True)
        axd.fill_between(fg[m], 0, dlt[m], where=dlt[m] < 0, color=c_co, alpha=0.40, lw=0, zorder=2, interpolate=True)
        axd.plot(fg[m], dlt[m], color="black", lw=0.8, zorder=3)
        top = 1.25 * float(np.nanmax(np.abs(dlt[m]) + 1.96 * se[m]))
        axd.set_ylim(*lim("dgamma", -top, top))
        axd.set_xlabel("frequency (Hz)", labelpad=1.5)
        axd.set_ylabel(r"$\Delta\gamma$ ($\Omega$ cm$^2$)")
        for yy, va, val in ((0.93, "top", pos), (0.07, "bottom", neg)):
            axd.text(0.985, yy, f"{val:+.2f}".replace("-", "−") + r" $\Omega$ cm$^2$", transform=axd.transAxes,
                     ha="right", va=va, fontsize=6.5)
        for a_ in (ax, axd):
            a_.yaxis.set_label_coords(-0.052, 0.5)
        cv.letter(1.0, 0.4, "a")
        cv.letter(1.0, LEG + HC + GD - 0.5, "b")
        ns.sentence_case(fig)
    fig._co2_means = dict(n_CO=n0, n_HER=n1, lobe_pos=pos, lobe_neg=neg)
    fig._co2_axes = lim.used
    return fig


def build(h: Hold, kind: str, **kw):
    """The figure `kind` (one of KINDS) with the options that apply to it."""
    lim = kw.get("limits")
    if kind == "series":
        return series(h, kw.get("t0"), kw.get("t1"), kw.get("gamma_max"), limits=lim)
    if kind == "states":
        return states(h, kw.get("transition"), kw.get("loops"), limits=lim)
    if kind == "cell":
        return states(h, kw.get("transition"), kw.get("loops"), limits=lim, diagram=kw.get("labels") or {},
                      reference=bool(kw.get("reference", True)))
    if kind == "phase":
        return phase(h, kw.get("x"), kw.get("y"), t1=kw.get("t1"), limits=lim)
    if kind == "means":
        return means(h, limits=lim)
    raise PaperError(f"Unknown figure: {kind}")


def axes_of(fig, kind: str) -> list[dict]:
    """The axes of a drawn figure that take limits, in the order of AXES:
    key, name, the automatic limits and the limits used (None where the
    figure has no such axis, e.g. no CO2 balance)."""
    used = getattr(fig, "_co2_axes", {})
    return [dict(key=k, name=name, auto=used[k]["auto"] if k in used else None,
                 used=used[k]["used"] if k in used else None) for k, name in AXES[kind]]


def table(h: Hold) -> pd.DataFrame:
    """The per-spectrum numbers behind the figures (ohm cm2, V, %)."""
    return h.drt.rename(columns={"t": "t_h", "H2": "FE_H2_pct", "CO": "FE_CO_pct", "V": "cell_voltage_V"})
