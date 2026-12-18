"""One figure per impedance spectrum, the same for every kind of experiment.

    a  Nyquist plot: the measured points, the fitted circuit, and one
       semicircle per circuit element, in the colour of the frequency window
       the element lies in
    b  the distribution of relaxation times of the same spectrum, with the
       frequency windows shaded in the same colours, its peaks, its fit error
       and, where one was computed, its credible band
    c  the residual of the circuit fit against frequency (the error of the fit
       at every measured point), with the points the fit left out shaded

It is the only figure of a single spectrum: the style, the colours and the
shape of the Nyquist panel are those of the figure of selected fits
(601_ECM_fit_selected, edra_ecm_selected), so one spectrum looks the same in
both. Nothing is fitted here: the circuit and the DRT are the ones in the
tables. No element and no peak is given the name of a process: they are named
by their frequency and coloured by the frequency window they lie in.

Used by edra_eis_drt.make_drt_figures for all procedures, full cell and
half-cell, and for each electrode of a three-electrode cell.
"""
from __future__ import annotations

import numpy as np

MM = 1 / 25.4
PAGE_MM = 183.0
GREY = "#6b7280"
INK = "#1f2a37"
SOFT = "#9aa3ad"
LINE_MM = 2.9        # the height of one line of the notes in panel a

_AREA = {"area_cm2": None, "area_norm": None}


def set_area(area_cm2=None, area_norm=None) -> None:
    """The electrode area the figure refers its resistances to (None: the
    settings ELECTRODE_AREA_CM2 and EXPORT_AREA_NORMALISE). The half-cell
    analysis sets its own area here."""
    _AREA.update(area_cm2=area_cm2, area_norm=area_norm)


def _settings():
    try:
        import settings as S
    except Exception:
        S = None
    area = _AREA["area_cm2"]
    if area is None:
        area = getattr(S, "ELECTRODE_AREA_CM2", 1.0) if S is not None else 1.0
    norm = _AREA["area_norm"]
    if norm is None:
        norm = getattr(S, "EXPORT_AREA_NORMALISE", True) if S is not None else True
    return float(area or 1.0), bool(norm)


def _when(row) -> str:
    t = row.get("elapsed_h", np.nan)
    if t is None or not np.isfinite(t):
        return ""
    return f"t = {t:.1f} h" if abs(t) >= 1 else f"t = {t * 60:.0f} min"


def figure(row, df_e, drt, hold_df=None, band=None):
    """The figure of one spectrum (None when the spectrum cannot be read).

    row      one row of the circuit table (R_s, L_H, R1, Q1, n1, ..., loop, elapsed_h)
    df_e     the spectrum as the potentiostat wrote it
    drt      the DRT of the spectrum (edra_eis_drt), or None
    hold_df  not drawn (the hold before a spectrum is in 401_chronopotentiograms); kept for the callers
    band     the credible band of the DRT (dict f, lo, hi), when one was computed
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    import edra_eis_drt as D
    import edra_ecm_selected as SEL
    import edra_electrode_export as EX

    f, Z = D._complex_from_eclab(df_e)
    f, Z = D._apply_fmax(f, Z)
    if f is None:
        return None
    area, norm = _settings()
    k = area if norm else 1.0
    unit = "Ω cm²" if norm else "Ω"
    unit_tex = r"$\Omega$ cm$^2$" if norm else r"$\Omega$"
    bands = SEL.bands_from_settings()

    arcs, i = [], 1
    while f"R{i}" in row.index and np.isfinite(row.get(f"R{i}", np.nan)):
        arcs.append((float(row[f"R{i}"]), float(row.get(f"Q{i}", np.nan)), float(row.get(f"n{i}", np.nan))))
        i += 1
    r_s = float(row.get("R_s", np.nan))
    have_fit = bool(arcs) and np.isfinite(r_s)

    # ── the curves of panel a, before the figure is made: its height follows from them ──
    zr, zi = Z.real * k, -Z.imag * k
    top = float(np.nanmax(zi[zi > 0])) if np.any(zi > 0) else float(np.nanmax(np.abs(zi)) or 1.0)
    seen = zi > -0.08 * top                            # an inductive tail below the view does not set the width
    if seen.sum() < 3:
        seen = np.isfinite(zr)
    x_lo, x_hi = float(np.nanmin(zr[seen])), float(np.nanmax(zr[seen]))
    drawn, fit_curve, used = [], None, []
    if have_fit:
        Zf = EX.ecm_impedance(f, r_s, float(row.get("L_H", np.nan)), arcs)
        rm = np.nan
        for c in ("ecm_rmse_pct", "ecm_rmsd_pct", "rmsd_pct"):
            if c in row.index and np.isfinite(row.get(c, np.nan)):
                rm = float(row[c]) / 100.0
                break
        if not np.isfinite(rm):
            good = np.isfinite(np.abs(Z)) & (np.abs(Z) > 0)
            rm = float(np.sqrt(np.mean(np.abs((Zf[good] - Z[good]) / np.abs(Z[good])) ** 2)))
        fit = dict(R_s=r_s, L_H=float(row.get("L_H", np.nan)), arcs=arcs, n_arcs=len(arcs), f=f, Z_data=Z,
                   Z_fit=Zf, rmsd=rm, rmsd_pct=100 * rm, n_inductive_excluded=0,
                   source="edra_eis_drt circuit table")
        frame = EX.ecm_plot_series(fit, area, norm)
        # the same numbers go to the table of plotted data and to the figure of
        # selected fits (601_ECM_fit_selected), whatever the procedure
        EX._capture_spectrum(row.get("loop", np.nan), row.get("elapsed_h", np.nan), fit, area, norm)
        for name in sorted({s for s in frame["series"].unique() if str(s).startswith("arc")},
                           key=lambda s: int(str(s)[3:])):
            a = frame[frame["series"] == name].sort_values("freq_Hz", ascending=False)
            if len(a) < 3:
                continue
            f_c = float(a["freq_Hz"].iloc[int(np.nanargmax(a["minusIm_Z_Ohm_cm2"].to_numpy()))])
            b = SEL.band_of(f_c, bands)
            if b not in used:
                used.append(b)
            drawn.append((a, b))
            x_hi = max(x_hi, float(np.nanmax(a["Re_Z_Ohm_cm2"])))
            x_lo = min(x_lo, float(np.nanmin(a["Re_Z_Ohm_cm2"])))
            top = max(top, float(np.nanmax(a["minusIm_Z_Ohm_cm2"])))
        fit_curve = frame[frame["series"] == "fit"].sort_values("freq_Hz", ascending=False)

    # ── the layout, in millimetres: the Nyquist panel has the shape it has in 601_ECM_fit_selected
    #    (equal scales on both axes, as high as the spectrum needs), the DRT stands beside it at the
    #    same height, and the residual of the fit runs below over the full width ──
    left, right, top_mm, bottom, gap_x, gap_y, h_res = 16.0, 3.0, 11.5, 10.0, 16.0, 15.5, 25.0
    wp = (PAGE_MM - left - right - gap_x) / 2
    span = max(x_hi - x_lo, 1e-9)
    # the notes of the panel (the time; the residual, R_s and, with an inductive tail, how many
    # points lie below the view) stand above the arcs: the panel is made that much higher, so
    # that no note covers a point
    n_notes = (2 if have_fit else 0) + (1 if np.any(zi < -0.06 * top) else 0)
    note_mm = 3.4 + LINE_MM * max(n_notes, 1)
    u = span * 1.08 / wp                               # ohm per millimetre: the same on both axes
    hp = 1.06 * (top * 1.03 / u + note_mm)
    if hp < 30.0:
        hp = 30.0
    elif hp > 62.0:                                    # a very high arc: the height decides the scale
        hp = 62.0
        u = max(u, top * 1.03 / (hp / 1.06 - note_mm))
    x_rng = u * wp
    mid = 0.5 * (x_lo + x_hi)
    xa, xb = mid - 0.5 * x_rng, mid + 0.5 * x_rng
    yb = hp * u / 1.06
    ya = -0.06 * yb
    h_mm = top_mm + hp + gap_y + h_res + bottom
    fig = plt.figure(figsize=(PAGE_MM * MM, h_mm * MM))

    def panel(x_mm, y_top_mm, w_mm, h_panel):
        return fig.add_axes([x_mm / PAGE_MM, 1 - (y_top_mm + h_panel) / h_mm, w_mm / PAGE_MM, h_panel / h_mm])
    axn = panel(left, top_mm, wp, hp)
    axd = panel(left + wp + gap_x, top_mm, wp, hp)
    axr = panel(left, top_mm + hp + gap_y, PAGE_MM - left - right, h_res)

    # ── a: Nyquist, fit and one semicircle per element ──
    for a, b in drawn:
        axn.plot(a["Re_Z_Ohm_cm2"], a["minusIm_Z_Ohm_cm2"], color=b[3], lw=0.9, zorder=2)
    if fit_curve is not None:
        axn.plot(fit_curve["Re_Z_Ohm_cm2"], fit_curve["minusIm_Z_Ohm_cm2"], color="black", lw=0.7, zorder=4)
    axn.plot(zr, zi, ls="none", marker="o", ms=2.0, mfc=GREY, mec="none", zorder=3)
    axn.set_xlim(xa, xb)
    axn.set_ylim(ya, yb)
    axn.set_aspect("equal", adjustable="box")
    hidden = int((zi < ya).sum())                      # an inductive tail that falls below the view
    axn.set_xlabel(f"$Z'$ ({unit_tex})", labelpad=1.5)
    axn.set_ylabel(f"$-Z''$ ({unit_tex})")
    axn.xaxis.set_major_locator(MaxNLocator(6))
    axn.yaxis.set_major_locator(MaxNLocator(4))
    axn.xaxis.set_minor_locator(AutoMinorLocator(2))
    axn.yaxis.set_minor_locator(AutoMinorLocator(2))
    when = _when(row)
    y_note = 1.0 - 2.2 / hp                            # 2.2 mm under the top edge, whatever the height
    if when:
        axn.text(0.03, y_note, "$t$" + when[1:], transform=axn.transAxes, ha="left", va="top", fontsize=7)
    notes = []
    if have_fit:
        notes.append(f"residual {fit['rmsd_pct']:.1f} %")
        notes.append(f"$R_s$ = {r_s * k:.3g} {unit_tex}, {len(arcs)} element{'s' if len(arcs) != 1 else ''}")
    if hidden:
        notes.append(f"{hidden} inductive point{'s' if hidden != 1 else ''} below the view")
    if notes:                                          # top right: in the room kept above the arcs
        axn.text(0.97, y_note, "\n".join(notes), transform=axn.transAxes, ha="right", va="top", fontsize=6,
                 color="#555b66", linespacing=1.35)
    n = row.get("loop", np.nan)
    head = [f"Spectrum {int(n)}" if n is not None and np.isfinite(n) else "Spectrum"]
    i_mA = row.get("Is_mA", np.nan)
    if i_mA is not None and np.isfinite(i_mA) and abs(i_mA) > 0:
        head.append(f"{abs(i_mA) / area:.3g} mA cm⁻²" if area else f"{abs(i_mA):.3g} mA")
    axn.set_title(" · ".join(head), loc="left", fontsize=6.5)

    # ── b: the DRT, with the frequency windows in the colours of the semicircles ──
    if drt is not None:
        fd, g = np.asarray(drt["f"], float), np.asarray(drt["gamma"], float) * k
        f_lo, f_hi = drt["f_meas"]
        for lo, hi, _label, colour in bands:
            a, b = max(lo, float(fd.min())), min(hi, float(fd.max()))
            if b > a:
                axd.axvspan(a, b, color=colour, alpha=0.2, lw=0, zorder=0)
        if band is not None:
            try:
                fb = np.asarray(band["f"], float)
                o = np.argsort(fb)
                axd.fill_between(fb[o], np.asarray(band["lo"], float)[o] * k, np.asarray(band["hi"], float)[o] * k,
                                 color=INK, alpha=0.16, lw=0, zorder=2, label="99 % credible band")
            except Exception:
                band = None
        axd.semilogx(fd, g, "-", color=INK, lw=0.9, zorder=3)
        for a, b in ((float(fd.min()), f_lo), (f_hi, float(fd.max()))):   # outside the measured range
            if b > a:
                axd.axvspan(a, b, facecolor="white", alpha=0.72, lw=0, zorder=1)
                axd.axvspan(a, b, facecolor="none", edgecolor=SOFT, hatch="////", lw=0, zorder=1, alpha=0.5)
        peaks = sorted(list(drt["peaks"][:D.ECM_MAX_ARCS]), key=lambda p: p["f"])
        lines = []
        for pk in peaks:
            col = SEL.band_of(float(pk["f"]), bands)[3]
            axd.axvline(pk["f"], ls=(0, (1, 1.6)), color=INK, lw=0.5, zorder=2)
            inside = f_lo <= pk["f"] <= f_hi
            lines.append((f"{pk['f']:.3g} Hz · {pk['R'] * k:.3g} {unit}" + ("" if inside else " (outside the data)"), col))
        # the labels of the peaks stand above the curve, so that none of them covers a peak: in two
        # columns, the lower frequencies in the left one, as the peaks lie on the axis
        ncol = 2 if len(lines) > 1 else 1
        nrow = int(np.ceil(len(lines) / ncol))
        step = min(0.105, 3.4 / hp)                    # the labels keep their distance in a low panel
        for i, (text, col) in enumerate(lines):
            c, r = divmod(i, nrow)
            axd.text(0.985 - (ncol - 1 - c) * 0.495, 0.955 - r * step, text, transform=axd.transAxes, ha="right",
                     va="top", fontsize=5.6, color=INK,
                     bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.8, alpha=0.92), zorder=5)
        g_top = float(np.nanmax(g)) if np.isfinite(g).any() else 1.0
        if band is not None:
            hi_b = np.asarray(band["hi"], float) * k
            if np.isfinite(hi_b).any():
                g_top = max(g_top, float(np.nanmax(hi_b)))
        y_bot = min(0.0, float(np.nanmin(g)) * 1.05) if np.isfinite(g).any() else 0.0
        room = (nrow * step + 0.05) if nrow else 0.04
        axd.set_ylim(y_bot, y_bot + (1.03 * g_top - y_bot) / (1.0 - room))
        axd.set_xlim(float(fd.min()), float(fd.max()))
        axd.set_title(f"DRT · λ = {drt['lambda_reg']:g} · $R_{{pol}}$ = {drt['R_pol'] * k:.3g} {unit_tex} · "
                      f"fit error {drt['rmsd'] * 100:.2f} %", loc="left", fontsize=6.5)
    else:
        axd.text(0.5, 0.5, "no DRT for this spectrum", transform=axd.transAxes, ha="center", va="center",
                 fontsize=6.5, color=GREY)
        axd.set_xscale("log")
    axd.set_xlabel("frequency (Hz)", labelpad=1.5)
    axd.set_ylabel(rf"$\gamma(\ln\tau)$ ({unit_tex})")
    axd.yaxis.set_major_locator(MaxNLocator(5))

    # ── c: the error of the circuit fit at every frequency ──
    if have_fit:
        Zm = EX.ecm_impedance(f, r_s, float(row.get("L_H", np.nan)), arcs)
        res_re = 100.0 * (Zm.real - Z.real) / np.abs(Z)
        res_im = 100.0 * (Zm.imag - Z.imag) / np.abs(Z)
        axr.semilogx(f, res_re, "-", marker="o", ms=2.2, lw=0.7, color=INK, mfc=INK, mec="none", label="real part")
        axr.semilogx(f, res_im, "-", marker="s", ms=2.2, lw=0.7, color=GREY, mfc="white", mec=GREY, mew=0.6,
                     label="imaginary part")
        axr.axhline(0, color=SOFT, lw=0.4)
        for lvl in (2, -2):
            axr.axhline(lvl, ls=(0, (1, 2)), color=SOFT, lw=0.5)
        # the points the fit itself left out (edra_eis_drt.fit_multi_rq): the low-frequency
        # pseudo-inductive run always, the high-frequency inductive branch when there is no
        # series inductance to describe it
        fit_m = ~D._lf_inductive_run(f, Z)
        if not D._should_include_L(f, Z):
            fit_m &= D._ecm_fit_mask(f, Z, force=True)
            cap = Z.imag <= 0
            if int((fit_m & cap).sum()) >= max(8, int(0.6 * Z.size)):
                fit_m = fit_m & cap
        if int(fit_m.sum()) < 8:
            fit_m = np.ones(f.size, bool)
        rr, ri = res_re[fit_m], res_im[fit_m]
        rmse = float(np.sqrt(np.sum(rr ** 2 + ri ** 2) / (2 * rr.size)))
        title = f"Residual of the circuit fit · RMSE {rmse:.2f} %"
        n_out = int((~fit_m).sum())
        if n_out:
            lfr = D._lf_inductive_run(f, Z) & ~fit_m
            hfr = (~D._ecm_fit_mask(f, Z, force=True)) & ~fit_m
            if lfr.any():
                axr.axvspan(float(np.nanmin(f) * 0.95), float(np.nanmax(f[lfr])), color="0.88", lw=0, zorder=0)
            if hfr.any():
                axr.axvspan(float(np.nanmin(f[hfr])), float(np.nanmax(f) * 1.05), color="0.88", lw=0, zorder=0)
            all_pt = float(np.sqrt(np.sum(res_re ** 2 + res_im ** 2) / (2 * res_re.size)))
            title += f" · {n_out} inductive point{'s' if n_out != 1 else ''} left out (shaded; with them {all_pt:.1f} %)"
        lim = max(4.0, float(np.nanpercentile(np.abs(np.r_[rr, ri]), 98)) * 1.6) if rr.size else 4.0
        axr.set_ylim(-lim, lim)
        axr.set_title(title, loc="left", fontsize=6.5)
        # above the panel at the right, so that it covers no point
        axr.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=5.8, ncol=2, handlelength=1.6,
                   columnspacing=1.2, borderaxespad=0.2, frameon=False)
    else:
        axr.text(0.5, 0.5, "no circuit fit for this spectrum", transform=axr.transAxes, ha="center", va="center",
                 fontsize=6.5, color=GREY)
        axr.set_xscale("log")
    axr.set_xlim(float(np.nanmin(f)) * 0.9, float(np.nanmax(f)) * 1.1)
    axr.set_xlabel("frequency (Hz)", labelpad=1.5)
    axr.set_ylabel("residual (%)")

    # ── panel letters and one legend above the figure, as in 601_ECM_fit_selected ──
    for (x_mm, y_mm), letter, ax in zip(((left - 11.0, top_mm - 4.2), (left + wp + gap_x - 11.0, top_mm - 4.2),
                                         (left - 11.0, top_mm + hp + gap_y - 4.2)), "abc", (axn, axd, axr)):
        fig.text(x_mm / PAGE_MM, 1 - y_mm / h_mm, letter, fontsize=8, fontweight="bold", va="top", ha="left")
        ax.tick_params(labelsize=6)
        for lab in (ax.xaxis.label, ax.yaxis.label):
            lab.set_fontsize(6.5)
    handles = [Line2D([], [], ls="none", marker="o", ms=2.6, mfc=GREY, mec="none", label="measured")]
    if have_fit:
        handles.append(Line2D([], [], color="black", lw=0.7, label="fit"))
    shown = sorted(used) or ([] if not have_fit else list(bands))
    handles += [Line2D([], [], color=b[3], lw=1.0, label=b[2]) for b in shown]
    if band is not None:
        handles.append(Line2D([], [], color=INK, lw=4, alpha=0.16, label="99 % credible band"))
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1.5, columnspacing=1.3, handletextpad=0.4, borderaxespad=0.2, fontsize=7,
               frameon=False)
    return fig
