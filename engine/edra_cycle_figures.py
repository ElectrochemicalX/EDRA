"""The spectra, the DRT and the selectivity side by side, in the style of the
figures of the manuscript.

    window_rows   one row per window of time. In each row: the Nyquist plots
                  of the spectra recorded in the window with their circuit
                  fits, the DRT of the same spectra over the frequency
                  windows, and the voltage with the Faradaic efficiencies.
                  Everything is coloured by time, and a mark on the voltage
                  panel shows when each spectrum was recorded. Used for the
                  windows around each oscillation cycle (703_oscillation_cycleNN)
                  and for the whole series, four windows to a page
                  (752_hold_evolution_...).

    peak_shift    for each oscillation cycle the DRT before, at and after the
                  peak of the FE of H2, and below them what the peak changed:
                  the resistance of each frequency window, the ohmic
                  resistance and their total, and the centre frequency of each
                  window (702_DRT_peak_shift).

Nothing is fitted here, and no frequency window is given the name of a
process: the windows are named by their frequencies.
"""
from __future__ import annotations

import numpy as np

MM = 1 / 25.4
PAGE_MM = 183.0
INK, INK2, GREY = "#1f2a37", "#555b66", "#9e9e9e"
FE_COLOURS = {"FE_CO": "#a61c3c", "FE_H2": "#8e44ad"}
TIME_CMAP = "viridis"
DASH = (0, (4.0, 1.6))
GAP_MIN = 5.0        # a pause of the voltage record longer than this (minutes) is a gap in its line


def _axes(fig, h_mm, x, y, w, h):
    """Axes placed in millimetres from the top left corner of the page."""
    return fig.add_axes([x / PAGE_MM, 1 - (y + h) / h_mm, w / PAGE_MM, h / h_mm])


def _fonts(fig, tick=6.0, label=6.5):
    """Tick and axis labels at the sizes of the manuscript figures, whatever the defaults are."""
    for ax in fig.axes:
        ax.tick_params(labelsize=tick)
        for lab in (ax.xaxis.label, ax.yaxis.label):
            lab.set_fontsize(label)


def _decades(ax, f_lo, f_hi, drop_last=False):
    """A tick with a label at every decade of a frequency axis. `drop_last`
    leaves the label of a decade at the right end out (the next panel starts there)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    lo, hi = int(np.ceil(np.log10(f_lo) - 1e-9)), int(np.floor(np.log10(f_hi) + 1e-9))
    step = 1 if hi - lo <= 6 else 2
    major = [10.0 ** e for e in range(lo, hi + 1, step)]
    span = max(np.log10(f_hi) - np.log10(f_lo), 1e-9)

    def text(v, _pos):
        if drop_last and (np.log10(v) - np.log10(f_lo)) / span > 0.93:
            return ""
        return rf"$10^{{{int(round(np.log10(v)))}}}$"
    ax.xaxis.set_major_locator(FixedLocator(major))
    ax.xaxis.set_major_formatter(FuncFormatter(text))
    ax.xaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10) * 0.1, numticks=14))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _nice_top(v, steps=(1, 2, 2.5, 5, 10)):
    """The next round number at or above v."""
    if not np.isfinite(v) or v <= 0:
        return 1.0
    p = 10 ** np.floor(np.log10(v))
    for s in steps:
        if s * p >= v:
            return float(s * p)
    return float(10 * p)


def fe_traces(fe) -> list[tuple]:
    """(column, legend text, colour) of the products that have data in an FE table."""
    out = [(c, lab, FE_COLOURS[c]) for c, lab in (("FE_CO", "CO FE"), ("FE_H2", r"H$_2$ FE"))
           if fe is not None and c in fe.columns and fe[c].notna().any()]
    try:
        import edra_products as prod
        for col, lab, colour, _marker in prod.hydrocarbon_traces(fe):
            out.append((col, lab, colour))
    except Exception:
        pass
    return out


# ─────────────────────────────────────────────────────────────────
#  windows of time, one row each
# ─────────────────────────────────────────────────────────────────
def window_rows(rows, spectra, fe=None, volt=None, bands=(), unit=r"$\Omega$ cm$^2$",
                volt_label="cell voltage (V)", pad_h=0.25):
    """The figure, or None when no spectrum falls in any of the windows.

    rows     the windows as (start, end) in hours, in order
    spectra  one dict per spectrum: t (h), re and im (Z' and -Z'' as plotted),
             fit_re and fit_im (the circuit fit, or None), f and g (the DRT
             inside the measured range, or None)
    fe       the FE table with a column t (h) and FE_<product> columns
    volt     (t in h, voltage). The line runs through the few minutes of a
             spectrum, during which the load stays on, and stops where the
             record pauses for longer (GAP_MIN), so that a pause is not drawn
             as a straight line
    bands    the frequency windows as (f_lo, f_hi, label, colour)
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    rows = [(float(a), float(b)) for a, b in rows]
    per = [[s for s in spectra if a <= s["t"] < b] for a, b in rows]
    keep = [i for i, p in enumerate(per) if p]
    if not keep:
        return None
    rows, per = [rows[i] for i in keep], [per[i] for i in keep]
    ta, tb = rows[0][0], rows[-1][1]
    cmap = plt.get_cmap(TIME_CMAP)
    col = lambda t: cmap(min(max((t - ta) / max(tb - ta, 1e-9), 0.0), 1.0))

    # ── limits shared by all rows, so that the rows can be compared ──
    every = [s for p in per for s in p]
    im_all = np.concatenate([np.asarray(s["im"], float) for s in every])
    top = float(np.nanmax(im_all)) if np.isfinite(im_all).any() else 1.0
    top = max(top, 1e-9)
    xs = []
    for s in every:
        re, im = np.asarray(s["re"], float), np.asarray(s["im"], float)
        xs.append(re[im > -0.06 * top])                 # the inductive tail is not what the figure is about
        if s.get("fit_re") is not None:
            fr, fi = np.asarray(s["fit_re"], float), np.asarray(s["fit_im"], float)
            xs.append(fr[fi > -0.06 * top])
    xs = np.concatenate([x for x in xs if len(x)]) if any(len(x) for x in xs) else np.array([0.0, 1.0])
    x_lo, x_hi = float(np.nanmin(xs)), float(np.nanmax(xs))
    span = max(x_hi - x_lo, 1e-9)
    x0, x1 = x_lo - 0.05 * span, x_hi + 0.05 * span
    y1 = 1.34 * top                                     # room above the arcs for the label of the window
    y0 = -0.06 * y1
    XN, WN, XD, WD, XS, WS = 14.0, 61.0, 88.0, 39.0, 141.0, 32.0
    TOP, GY, BOTTOM = 10.5, 7.5, 8.5
    HN = WN * (y1 - y0) / (x1 - x0)
    hn = min(max(HN, 17.0), 40.0)
    if hn > HN:                                         # a flat spectrum: more room above it
        y1 = (x1 - x0) * hn / WN / 1.06
        y0 = -0.06 * y1
    elif hn < HN:                                       # a tall spectrum: room at its sides
        mid, xr = 0.5 * (x0 + x1), (y1 - y0) * WN / hn
        x0, x1 = mid - 0.5 * xr, mid + 0.5 * xr
    with_drt = [s for s in every if s.get("f") is not None and len(s["f"])]
    f_lo = min(float(np.nanmin(s["f"])) for s in with_drt) if with_drt else 0.1
    f_hi = max(float(np.nanmax(s["f"])) for s in with_drt) if with_drt else 1e4
    g_top = _nice_top(1.08 * max(float(np.nanmax(s["g"])) for s in with_drt)) if with_drt else 1.0
    v_lim = None
    gap_h = np.inf
    if volt is not None and len(volt[0]):
        tv, vv = np.asarray(volt[0], float), np.asarray(volt[1], float)
        ok = np.isfinite(tv) & np.isfinite(vv)
        order = np.argsort(tv[ok], kind="stable")
        tv, vv = tv[ok][order], vv[ok][order]
        if tv.size > 2:                                # a record sampled more coarsely than GAP_MIN is still one line
            gap_h = max(GAP_MIN / 60.0, 4.0 * float(np.median(np.diff(tv))))
        m = (tv >= ta - pad_h) & (tv <= tb + pad_h)
        if m.sum() > 1:
            lo, hi = float(np.nanmin(vv[m])), float(np.nanmax(vv[m]))
            d = max(hi - lo, 0.02)
            v_lim = (lo - 0.12 * d, hi + 0.12 * d)
    traces = fe_traces(fe) if fe is not None and len(fe) else []

    n = len(rows)
    h_mm = TOP + n * hn + (n - 1) * GY + BOTTOM
    fig = plt.figure(figsize=(PAGE_MM * MM, h_mm * MM))
    for i, ((t0, t1), sp) in enumerate(zip(rows, per)):
        y = TOP + i * (hn + GY)
        last = i == n - 1
        # the spectra and their fits
        ax = _axes(fig, h_mm, XN, y, WN, hn)
        ax.axhline(0, color="black", lw=0.4)
        for s in sp:
            c = col(s["t"])
            ax.plot(s["re"], s["im"], ls="none", marker="o", ms=1.5, mfc=c, mec="none", zorder=3)
            if s.get("fit_re") is not None:
                ax.plot(s["fit_re"], s["fit_im"], color=c, lw=0.6, zorder=2)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel(rf"$-Z''$ ({unit})")
        ax.yaxis.set_label_coords(-0.105, 0.5)
        ax.text(0.03, 0.92, f"{t0:g}–{t1:g} h", transform=ax.transAxes, ha="left", va="top", fontsize=7)
        # their DRT over the frequency windows
        axd = _axes(fig, h_mm, XD, y, WD, hn)
        for lo, hi, _label, colour in bands:
            a, b = max(lo, f_lo), min(hi, f_hi)
            if b > a:
                axd.axvspan(a, b, color=colour, alpha=0.13, lw=0, zorder=0)
        for s in sp:
            if s.get("f") is not None and len(s["f"]):
                o = np.argsort(s["f"])
                axd.plot(np.asarray(s["f"])[o], np.asarray(s["g"])[o], color=col(s["t"]), lw=0.7)
        axd.set_xscale("log")
        axd.set_xlim(f_lo, f_hi)
        axd.set_ylim(0, g_top)
        axd.set_ylabel(rf"$\gamma$ ({unit})")
        axd.yaxis.set_label_coords(-0.19, 0.5)
        axd.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        axd.yaxis.set_minor_locator(AutoMinorLocator(2))
        _decades(axd, f_lo, f_hi)
        # the voltage and the Faradaic efficiencies, with a mark where each spectrum was recorded
        axv = _axes(fig, h_mm, XS, y, WS, hn)
        if v_lim is not None:
            m = (tv >= t0 - pad_h) & (tv <= t1 + pad_h)
            step = max(1, int(m.sum()) // 2000)
            tw, vw = tv[m][::step], vv[m][::step]
            pause = np.flatnonzero(np.diff(tw) > gap_h) + 1
            axv.plot(np.insert(tw, pause, np.nan), np.insert(vw, pause, np.nan), color="black", lw=0.7)
            axv.set_ylim(*v_lim)
            axv.set_ylabel(volt_label)
            axv.yaxis.set_label_coords(-0.29, 0.5)
            axv.yaxis.set_major_locator(MaxNLocator(4))
            axv.yaxis.set_minor_locator(AutoMinorLocator(2))
        else:
            axv.tick_params(left=False, labelleft=False)
        axv.tick_params(right=False)
        if traces:
            axf = axv.twinx()
            f_ = fe[(fe["t"] >= t0 - pad_h) & (fe["t"] <= t1 + pad_h)]
            for c_, _lab, colour in traces:
                axf.plot(f_["t"], f_[c_], color=colour, lw=0.7, marker="o", ms=1.3)
            axf.set_ylim(0, 105)
            axf.set_yticks([0, 50, 100])
            axf.set_ylabel("FE (%)")
            axf.yaxis.set_label_coords(1.0 + 7.4 / WS, 0.5)
            axf.tick_params(pad=1.5)
        axv.set_xlim(t0 - pad_h, t1 + pad_h)
        axv.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        axv.xaxis.set_minor_locator(AutoMinorLocator(5))
        for s in sp:
            axv.plot([s["t"]], [1.0], marker="v", ms=3.0, mfc=col(s["t"]), mec="none",
                     transform=axv.get_xaxis_transform(), clip_on=False, zorder=6)
        if last:
            ax.set_xlabel(rf"$Z'$ ({unit})", labelpad=1.5)
            axd.set_xlabel("frequency (Hz)", labelpad=1.5)
            axv.set_xlabel("time (h)", labelpad=1.5)
        else:
            ax.tick_params(labelbottom=False)
            axd.tick_params(labelbottom=False)
        if n > 1:
            fig.text(1.0 / PAGE_MM, 1 - (y - 1.0) / h_mm, "abcdefghijkl"[i % 12], fontsize=8, fontweight="bold",
                     va="top", ha="left")
    _fonts(fig)
    # the colour of time, above the DRT
    cax = _axes(fig, h_mm, XD, TOP - 5.2, WD, 1.6)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(ta, tb)), cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(direction="out", length=1.5, width=0.6, pad=0.5, labelsize=6)
    cb.outline.set_linewidth(0.75)
    edges = sorted({t for w in rows for t in w})
    cb.set_ticks(edges if len(edges) <= 6 else [edges[0], edges[len(edges) // 2], edges[-1]])
    fig.text((XD - 1.5) / PAGE_MM, 1 - (TOP - 5.4) / h_mm, "time (h)", fontsize=7, ha="right", va="top")
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=2.2, mfc="black", mec="none", label="measured"),
                        Line2D([], [], color="black", lw=0.6, label="fit")],
               ncol=2, loc="lower left", bbox_to_anchor=(XN / PAGE_MM, 1 - (TOP - 1.2) / h_mm), handlelength=1.3,
               columnspacing=0.9, handletextpad=0.35, borderaxespad=0.0, frameon=False, fontsize=7)
    right = ([Line2D([], [], color="black", lw=0.7, label=volt_label.split(" (")[0])] if v_lim is not None else []) \
        + [Line2D([], [], color=colour, lw=0.7, marker="o", ms=1.6, label=lab) for _c, lab, colour in traces]
    if right:
        fig.legend(handles=right, ncol=min(len(right), 3), loc="lower right",
                   bbox_to_anchor=((XS + WS + 7.0) / PAGE_MM, 1 - (TOP - 1.2) / h_mm), handlelength=1.3,
                   columnspacing=0.9, handletextpad=0.35, borderaxespad=0.0, frameon=False, fontsize=7)
    return fig


def rows_around(t_peak, window_h, before=2, after=1, t_first=None, t_last=None):
    """The windows of a cycle on the grid of the series: the window that holds
    the peak, `before` windows ahead of it and `after` behind, clipped to the
    series."""
    w = float(window_h)
    i = int(np.floor(float(t_peak) / w))
    out = []
    for k in range(i - before, i + after + 1):
        a, b = k * w, (k + 1) * w
        if b <= (t_first if t_first is not None else -np.inf) or a > (t_last if t_last is not None else np.inf):
            continue
        if a < 0:
            continue
        out.append((a, b))
    return out


# ─────────────────────────────────────────────────────────────────
#  the DRT before, at and after each cycle
# ─────────────────────────────────────────────────────────────────
def cycle_changes(cycles, t, B, bands, R_inf):
    """What the peak of each cycle changed, against the mean of the spectra
    before and after it (cycles: rows with label, t_before, t_peak, t_after).

    Returns a list of dicts, one per cycle: label, t_peak, and for every
    frequency window dR (ohm) and dfc_pct (centre frequency, %), with dR_inf
    and dR_tot (ohm)."""
    t = np.asarray(t, float)
    Ri = np.asarray(R_inf, float) if R_inf is not None else np.full(len(t), np.nan)
    at = lambda tt: int(np.nanargmin(np.abs(t - tt)))
    out = []
    for _, r in cycles.iterrows():
        ib, ip, ia = at(r.t_before), at(r.t_peak), at(r.t_after)
        rec = dict(label=int(r.label), t_peak=float(r.t_peak), dR={}, dfc_pct={}, base_R={})
        tot = 0.0
        for _lo, _hi, nm in bands:
            R, fc = np.asarray(B[nm + "_R"], float), np.asarray(B[nm + "_fc"], float)
            base = 0.5 * (R[ib] + R[ia])
            rec["dR"][nm] = float(R[ip] - base)
            rec["base_R"][nm] = float(base)
            fb = 0.5 * (fc[ib] + fc[ia])
            rec["dfc_pct"][nm] = float(100.0 * (fc[ip] / fb - 1.0)) if fb else np.nan
            tot += rec["dR"][nm]
        rec["dR_inf"] = float(Ri[ip] - 0.5 * (Ri[ib] + Ri[ia]))
        rec["dR_tot"] = float(tot + rec["dR_inf"]) if np.isfinite(rec["dR_inf"]) else float(tot)
        out.append(rec)
    return out


def peak_shift(cycles, t, grid, G, B, bands, colours, R_inf=None, fe=None, k=1.0, unit=r"$\Omega$ cm$^2$",
               max_cycles=6):
    """702_DRT_peak_shift. `bands` are (f_lo, f_hi, name) with `colours` in the
    same order; `k` turns ohm into the unit of the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    from matplotlib.transforms import blended_transform_factory
    if cycles is None or len(cycles) == 0:
        return None
    cyc = cycles.head(max_cycles)
    n = len(cyc)
    t = np.asarray(t, float)
    grid = np.asarray(grid, float)
    labels = [str(nm).replace(">=", "≥ ").replace("-", "–") if "hz" in str(nm).lower() else f"{nm} ({lo:.3g}–{hi:.3g} Hz)"
              for lo, hi, nm in bands]
    at = lambda tt: int(np.nanargmin(np.abs(t - tt)))
    LEFT, RIGHT, GX, TOP, HP = 14.0, 3.0, 4.5, 15.5, 40.0
    WP = min((PAGE_MM - LEFT - RIGHT - (n - 1) * GX) / n, 80.0)        # one or two cycles: not stretched over the page
    GAP, HB, BOTTOM = 18.0, 42.0, 9.5
    h_mm = TOP + HP + GAP + HB + BOTTOM
    fig = plt.figure(figsize=(PAGE_MM * MM, h_mm * MM))
    finite = np.isfinite(G).any(axis=0)
    f_lo, f_hi = float(grid[finite].min()), float(grid[finite].max())
    picked = [(at(r.t_before), at(r.t_peak), at(r.t_after)) for _, r in cyc.iterrows()]
    g_top = _nice_top(1.08 * k * max(float(np.nanmax(G[i])) for tri in picked for i in tri))
    offset = float(np.nanmedian(cyc.t_peak - cyc.t_before))
    styles = (("before", GREY, "-", 0.9), ("peak", "black", "-", 1.0), ("after", INK2, DASH, 0.9))
    for c, ((_, r), tri) in enumerate(zip(cyc.iterrows(), picked)):
        ax = _axes(fig, h_mm, LEFT + c * (WP + GX), TOP, WP, HP)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for (lo, hi, _nm), colour in zip(bands, colours):
            a, b = max(lo, f_lo), min(hi, f_hi)
            if b > a:
                ax.axvspan(a, b, color=colour, alpha=0.13, lw=0, zorder=0)
                ax.add_patch(Rectangle((a, 1.0 + 0.45 / HP), b - a, 1.3 / HP, transform=tr, fc=colour, ec="none",
                                       clip_on=False))
        for (_name, colour, ls, lw), i in zip(styles, tri):
            ax.plot(grid, G[i] * k, color=colour, ls=ls, lw=lw, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(f_lo, f_hi)
        ax.set_ylim(0, g_top)
        ax.set_xlabel("frequency (Hz)", labelpad=1.5)
        _decades(ax, f_lo, f_hi, drop_last=c < n - 1)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        if c == 0:
            ax.set_ylabel(rf"$\gamma$ ({unit})")
        else:
            ax.tick_params(labelleft=False)
        head = f"cycle {int(r.label)} · $t$ = {r.t_peak:.1f} h"
        if fe is not None and len(fe) and "FE_H2" in fe:
            h2 = [float(np.interp(tt, fe["t_h"], fe["FE_H2"])) for tt in (r.t_before, r.t_peak, r.t_after)]
            head += "\n" + r"H$_2$ FE " + " → ".join(f"{v:.0f}" for v in h2) + " %"
        ax.text(0.5, 1.0 + 2.6 / HP, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5,
                linespacing=1.25)

    # ── what the peak changed ──
    ch = cycle_changes(cyc, t, B, bands, R_inf)
    has_inf = any(np.isfinite(c_["dR_inf"]) for c_ in ch)
    WB = 100.0
    XC = LEFT + WB + 17.0
    WC = PAGE_MM - RIGHT - XC
    yb = TOP + HP + GAP
    x = np.arange(n)
    ax = _axes(fig, h_mm, LEFT, yb, WB, HB)
    series = [(labels[i], [c_["dR"][nm] * k for c_ in ch], dict(color=colours[i]))
              for i, (_lo, _hi, nm) in enumerate(bands)]
    if has_inf:
        series.append((r"$R_\infty$", [c_["dR_inf"] * k for c_ in ch], dict(facecolor="white", edgecolor=INK, linewidth=0.6)))
    series.append(("total", [c_["dR_tot"] * k for c_ in ch], dict(color="black")))
    w = 0.84 / len(series)
    for i, (_lab, vals, kw) in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w * 0.92, **kw)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c_["label"]) for c_ in ch])
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xlabel("oscillation cycle", labelpad=1.5)
    ax.set_ylabel(f"change at the peak ({unit})")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="x", which="both", top=False, length=0)
    ax.set_title("Resistance at the peak, against the mean of before and after", loc="left", fontsize=6.5)
    ax = _axes(fig, h_mm, XC, yb, WC, HB)
    w = 0.84 / len(bands)
    for i, (_lo, _hi, nm) in enumerate(bands):
        ax.bar(x + (i - (len(bands) - 1) / 2) * w, [c_["dfc_pct"][nm] for c_ in ch], w * 0.92, color=colours[i])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c_["label"]) for c_ in ch])
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xlabel("oscillation cycle", labelpad=1.5)
    ax.set_ylabel("change at the peak (%)")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="x", which="both", top=False, length=0)
    ax.set_title("Centre frequency of each window", loc="left", fontsize=6.5)

    _fonts(fig)
    for (x_mm, y_mm), letter in zip(((1.0, TOP - 5.0), (1.0, yb - 5.0), (XC - 13.0, yb - 5.0)), "abc"):
        fig.text(x_mm / PAGE_MM, 1 - y_mm / h_mm, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    handles = [Line2D([], [], color=GREY, lw=0.9, label=f"{offset:.2g} h before"),
               Line2D([], [], color="black", lw=1.0, label="at the peak"),
               Line2D([], [], color=INK2, lw=0.9, ls=DASH, label=f"{offset:.2g} h after")] \
        + [Patch(fc=c_, ec="none", label=lab) for c_, lab in zip(colours, labels)] \
        + ([Patch(fc="white", ec=INK, lw=0.6, label=r"$R_\infty$")] if has_inf else []) \
        + [Patch(fc="black", ec="none", label="total")]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.3,
               columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2, fontsize=6.5, frameon=False)
    return fig
