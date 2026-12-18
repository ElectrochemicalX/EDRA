"""The circuit fit of a few spectra spread over the run, in one figure.

A long hold has hundreds of spectra, and each one gets a panel of its own
(651_EIS_DRT_loopNN). This figure is what a reader needs of them: up to six
spectra, evenly spread over the run, each with

    grey points   the measured spectrum
    black line    the fitted circuit, over the measured frequencies
    coloured arcs each R||CPE element of the circuit, drawn in full and one
                  after the other from the series resistance, coloured by the
                  frequency window that holds its characteristic frequency

All panels share their limits and have equal scales on both axes, so the arcs
can be compared between panels and a semicircle is drawn as one. It is drawn
from exactly the curves of the per-spectrum panels (edra_electrode_export
records them as they are plotted), so the two cannot disagree.
"""
from __future__ import annotations

import numpy as np

MM = 1 / 25.4
PAGE_MM = 183.0
DEFAULT_BANDS = [(0.1, 2.0, "0.1–2 Hz", "#c5b085"), (2.0, 20.0, "2–20 Hz", "#8b6914"),
                 (20.0, 250.0, "20–250 Hz", "#7fb2b2"), (250.0, 2000.0, "0.25–2 kHz", "#006d68"),
                 (2000.0, np.inf, "above 2 kHz", "#b5b5b5")]
GREY = "#6b7280"


def bands_from_settings() -> list[tuple]:
    """The frequency windows of the DRT analysis (setting OSC_FIXED_BANDS),
    as (f_lo, f_hi, label, colour); the windows of the manuscript without it."""
    try:
        import settings as S
        raw = getattr(S, "OSC_FIXED_BANDS", None) or []
        out = []
        for i, b in enumerate(raw):
            lo = float(b.get("f_min_hz") or 0.0)
            hi = b.get("f_max_hz")
            hi = float(hi) if hi not in (None, "") else np.inf
            out.append((lo, hi, str(b.get("label") or f"window {i + 1}").replace("-", "–").replace(">=", "≥ "),
                        str(b.get("color") or DEFAULT_BANDS[i % len(DEFAULT_BANDS)][3])))
        return sorted(out) or list(DEFAULT_BANDS)
    except Exception:
        return list(DEFAULT_BANDS)


def band_of(f_hz: float, bands) -> tuple:
    """The window that holds a frequency (the lowest one for anything below it)."""
    for b in bands:
        if b[0] <= f_hz < b[1]:
            return b
    return bands[0] if f_hz < bands[0][0] else bands[-1]


def pick(frames: list, n: int = 6) -> list:
    """Up to n of the captured spectra, evenly spread, first and last included."""
    good = [f for f in frames if f is not None and len(f) and (f["series"] == "fit").any()]
    good.sort(key=lambda f: (float(f["elapsed_h"].iloc[0]) if np.isfinite(f["elapsed_h"].iloc[0]) else 0.0,
                             float(f["loop"].iloc[0]) if np.isfinite(f["loop"].iloc[0]) else 0.0))
    if len(good) <= n:
        return good
    idx = np.unique(np.linspace(0, len(good) - 1, n).round().astype(int))
    return [good[i] for i in idx]


def figure(frames: list, bands=None, n: int = 6):
    """The figure, or None when no spectrum with a fit was captured."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    sel = pick(frames, n)
    if not sel:
        return None
    bands = bands or bands_from_settings()
    panels = []
    for fr in sel:
        d = fr[fr["series"] == "data"]
        fit = fr[fr["series"] == "fit"].sort_values("freq_Hz", ascending=False)
        top = float(np.nanmax(d["minusIm_Z_Ohm_cm2"])) if len(d) else 0.0
        d = d[d["minusIm_Z_Ohm_cm2"] > -0.08 * max(top, 1e-9)]           # the inductive tail is not what the figure is about
        arcs = []
        for name in sorted({s for s in fr["series"].unique() if str(s).startswith("arc")},
                           key=lambda s: int(str(s)[3:])):
            a = fr[fr["series"] == name].sort_values("freq_Hz", ascending=False)
            if len(a) < 3:
                continue
            f_c = float(a["freq_Hz"].iloc[int(np.nanargmax(a["minusIm_Z_Ohm_cm2"].to_numpy()))])
            arcs.append((a, band_of(f_c, bands)))
        panels.append((fr, d, fit, arcs))
    def extent(p):
        """(x_min, x_max, y_max) of one panel: its measured points and its fitted curve."""
        xd, yd = p[1]["Re_Z_Ohm_cm2"].to_numpy(float), p[1]["minusIm_Z_Ohm_cm2"].to_numpy(float)
        xf, yf = p[2]["Re_Z_Ohm_cm2"].to_numpy(float), p[2]["minusIm_Z_Ohm_cm2"].to_numpy(float)
        xd, yd, xf, yf = (v[np.isfinite(v)] for v in (xd, yd, xf, yf))
        if not len(xf) or not len(yf):
            return None
        # a few stray points must not set the scale: the fitted curve, and all
        # but the outermost few per cent of the measured points
        x_lo = min(float(xf.min()), float(np.percentile(xd, 2)) if len(xd) > 8 else float(xf.min()))
        x_hi = max(float(xf.max()), float(np.percentile(xd, 97)) if len(xd) > 8 else float(xf.max()))
        y_hi = max(float(yf.max()), float(np.percentile(yd, 96)) if len(yd) > 8 else float(yf.max()))
        return x_lo, x_hi, max(y_hi, 1e-9)
    ext = [extent(p) for p in panels]
    panels = [p for p, e in zip(panels, ext) if e is not None]
    ext = [e for e in ext if e is not None]
    if not panels:
        return None
    spans = [max(e[1] - e[0], 1e-9) for e in ext]
    # Spectra of about the same size share their limits, so that they can be
    # compared panel to panel (a long hold). When one is several times larger
    # than another (the first spectrum of a ramp, a hold at another potential),
    # shared limits would shrink the small ones to a dot: each panel then has
    # its own limits, still with equal scales on both axes.
    shared = max(spans) <= 2.5 * min(spans) and max(e[2] for e in ext) <= 3.0 * min(e[2] for e in ext)
    cols = 1 if len(panels) == 1 else 2
    rows = -(-len(panels) // cols)
    left, top_mm, bottom = 16.0, 8.0, 9.5
    gap_x, gap_y = (13.0, 5.5) if shared else (17.0, 10.0)
    wp = (PAGE_MM - left - 3.0 - (cols - 1) * gap_x) / cols
    HEAD = 1.34                                                           # room above the arc for the time label
    if shared:
        x_lo, x_hi, y_hi = min(e[0] for e in ext), max(e[1] for e in ext), max(e[2] for e in ext)
        span = max(x_hi - x_lo, 1e-9)
        lims = [(x_lo - 0.04 * span, x_hi + 0.04 * span, y_hi * HEAD)] * len(panels)
        ratio = (y_hi * HEAD * 1.06) / (span * 1.08)
    else:
        ratio = float(np.median([(e[2] * HEAD * 1.06) / (sp * 1.08) for e, sp in zip(ext, spans)]))
    hp = min(max(wp * ratio, 20.0), 62.0)
    if not shared:                                                        # the same panel shape for all: widen x or y to fill it
        lims = []
        for e, sp in zip(ext, spans):
            y_top = e[2] * HEAD
            x_rng = max(sp * 1.08, y_top * 1.06 * wp / hp)
            mid = 0.5 * (e[0] + e[1])
            lims.append((mid - 0.5 * x_rng, mid + 0.5 * x_rng, x_rng * hp / wp / 1.06))
    h_mm = top_mm + rows * hp + (rows - 1) * gap_y + bottom
    fig = plt.figure(figsize=(PAGE_MM * MM, h_mm * MM))
    used = []
    hours = max(float(p[0]["elapsed_h"].iloc[0]) for p in panels if np.isfinite(p[0]["elapsed_h"].iloc[0])) \
        if any(np.isfinite(p[0]["elapsed_h"].iloc[0]) for p in panels) else np.nan
    for i, ((fr, d, fit, arcs), (x0, x1, y1)) in enumerate(zip(panels, lims)):
        y0 = -0.06 * y1
        r, c = divmod(i, cols)
        ax = fig.add_axes([(left + c * (wp + gap_x)) / PAGE_MM, 1 - (top_mm + r * (hp + gap_y) + hp) / h_mm,
                           wp / PAGE_MM, hp / h_mm])
        for a, band in arcs:
            ax.plot(a["Re_Z_Ohm_cm2"], a["minusIm_Z_Ohm_cm2"], color=band[3], lw=0.9, zorder=2)
            if band not in used:
                used.append(band)
        ax.plot(d["Re_Z_Ohm_cm2"], d["minusIm_Z_Ohm_cm2"], ls="none", marker="o", ms=2.0, mfc=GREY, mec="none", zorder=3)
        ax.plot(fit["Re_Z_Ohm_cm2"], fit["minusIm_Z_Ohm_cm2"], color="black", lw=0.7, zorder=4)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        t = float(fr["elapsed_h"].iloc[0])
        if np.isfinite(t):
            when = f"$t$ = {t:.1f} h" if (np.isfinite(hours) and hours >= 2) else f"$t$ = {t * 60:.0f} min"
        else:
            when = f"spectrum {int(fr['loop'].iloc[0])}"
        chi = float(fr["rmsd_pct"].iloc[0]) if "rmsd_pct" in fr else np.nan
        ax.text(0.03, 0.93, when, transform=ax.transAxes, ha="left", va="top", fontsize=7)
        if np.isfinite(chi):
            ax.text(0.97, 0.93, f"residual {chi:.1f} %", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6, color="#555b66")
        last_in_column = r == rows - 1 or i + cols >= len(panels)
        if last_in_column:
            ax.set_xlabel(r"$Z'$ ($\Omega$ cm$^2$)", labelpad=1.5)
        elif shared:
            ax.tick_params(labelbottom=False)
        if c == 0:
            ax.set_ylabel(r"$-Z''$ ($\Omega$ cm$^2$)")
        elif shared:
            ax.tick_params(labelleft=False)
        if len(panels) > 1:
            fig.text((left + c * (wp + gap_x) - (11.0 if c == 0 else (4.5 if shared else 8.5))) / PAGE_MM,
                     1 - (top_mm + r * (hp + gap_y) - 1.0) / h_mm, "abcdefgh"[i],
                     fontsize=8, fontweight="bold", va="top", ha="left")
    used.sort()
    handles = [Line2D([], [], ls="none", marker="o", ms=2.6, mfc=GREY, mec="none", label="measured"),
               Line2D([], [], color="black", lw=0.7, label="fit")] \
        + [Line2D([], [], color=b[3], lw=1.0, label=b[2]) for b in used]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1.5, columnspacing=1.3, handletextpad=0.4, borderaxespad=0.2, fontsize=7,
               frameon=False)
    return fig
