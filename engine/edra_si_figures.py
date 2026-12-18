"""
edra_si_figures.py
=================
Supplementary-information figures for the EIS / DRT methods section.

These are METHODS-JUSTIFICATION figures, not results figures.  Each one exists
to pre-empt a specific referee objection to a DRT-based argument:

  952_lambda_sensitivity   "your peaks are a regularisation artefact"
  906_stationarity         "a 2 min sweep on a drifting cell is not valid"
  953_why_DRT              "a normal EIS fit would have told you the same"

953_why_DRT is the one that carries the paper's methods argument: if the total
resistance barely moves while the frequency windows move an order of magnitude
more, a lumped resistance or a single-arc fit reports a null result, and the
timescale decomposition is a necessity rather than a stylistic preference.

(Versions before 2.1 called these S5a, S5c and S5d. Their S5b, which marked
the peaks of one DRT as P1, P2, ..., is not made: the analysis names
resistances by their frequency window and does not number peaks.)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COL_BAND = ["#8C6D1F", "#B08D28", "#0F6B6B", "#4A2E70", "#C2401C"]


def _bands_shades(n):
    try:
        import publication_style as ps
        return ps.band_shades(n, split=max(1, n // 2))
    except Exception:
        return (COL_BAND * (1 + n // len(COL_BAND)))[:n]


def _bands_lw(n):
    """Widths matched to the shades: lightest thickest, so a pale band reads as
    present as a dark one without compressing the colour ramp."""
    try:
        import publication_style as ps
        return ps.band_line_widths(n)
    except Exception:
        return [2.3 - (2.3 - 0.95) * i / max(1, n - 1) for i in range(n)]


# ═════════════════════════════════════════════════════════════════
#  952  REGULARISATION SENSITIVITY
# ═════════════════════════════════════════════════════════════════
def fig_lambda_sensitivity(f, Z, lambdas=None, log_fn=print):
    """gamma(ln tau) for one spectrum across a decade sweep of lambda.

    The single most useful methods figure for a DRT paper.  A referee's first
    question is whether the peaks are real or a regularisation artefact, and the
    answer is visual: if the peak COUNT and POSITIONS survive a two-decade
    change in lambda while only the heights move, the structure is in the data.

    IMPORTANT: this must be computed with the SAME solver used for the results.
    A sweep run on a different backend answers a question nobody asked -- it
    characterises the wrong inversion.
    """
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    if lambdas is None:
        lambdas = [1e-4, 1e-3, 1e-2, 1e-1]
    import edra_eis_drt as drt
    # the one lambda sweep of the toolkit, made with the DRT code of the run; a
    # lambda that code cannot fit is left out (never filled in with the other)
    scan = drt.drt_lambda_scan(f, Z, lambdas)
    res = [(lam, d) for lam, _, d in scan if d is not None]
    skipped = [lam for lam, _, d in scan if d is None]
    if skipped:
        log_fn("   [warn] 952_lambda_sensitivity: no DRT at lambda = "
               + ", ".join(f"{v:g}" for v in skipped) + "; those curves are left out of the figure")
    if not res:
        return None

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0),
                                  gridspec_kw=dict(width_ratios=[1.5, 1.0],
                                                   wspace=0.28))
    cmap = plt.cm.viridis
    for i, (lam, d) in enumerate(res):
        c = cmap(i / max(1, len(res) - 1))
        ax.plot(d["f"], d["gamma"], "-", lw=1.6, color=c,
                label=rf"$\lambda$ = {lam:.0e}")
    ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"$\gamma(\ln\tau)$  ($\Omega$)")
    ax.legend(fontsize=7)
    ax.set_title("(a)  DRT across two decades of regularisation",
                 loc="left", fontsize=9)

    # peak count and fit quality vs lambda -- the quantitative companion
    from scipy.signal import find_peaks
    lam_v, npk, rms, rpol = [], [], [], []
    for lam, d in res:
        g = np.asarray(d["gamma"], float)
        pk, _ = find_peaks(g, prominence=0.05 * np.nanmax(g))
        lam_v.append(lam)
        npk.append(len(pk))
        rms.append(100 * float(d.get("rmsd", np.nan)))
        rpol.append(float(d.get("R_pol", np.nan)))
    ax2.semilogx(lam_v, npk, "o-", color="#0F6B6B", label="peaks resolved")
    ax2.set_xlabel(r"$\lambda$")
    ax2.set_ylabel("peak count", color="#0F6B6B")
    ax2.set_ylim(0, max(npk) + 1.5)
    a3 = ax2.twinx()
    a3.semilogx(lam_v, rms, "s--", color="#C2401C", label="fit residual")
    a3.set_ylabel("fit rmsd (%)", color="#C2401C")
    stable = len(set(npk)) == 1
    ax2.set_title("(b)  " + ("peak count INVARIANT across the sweep"
                             if stable else "peak count varies — report this"),
                  loc="left", fontsize=8.5)
    for a in (ax, ax2):
        a.grid(alpha=0.15)
    return fig


# ═════════════════════════════════════════════════════════════════
#  906  STATIONARITY
# ═════════════════════════════════════════════════════════════════
def fig_stationarity(hold_frames, t0=None, sweep_min=None):
    """Evidence that the cell is quasi-stationary across each 2 min sweep.

    A DRT is only meaningful if the system is time-invariant for the duration of
    the measurement.  This quantifies that directly: the potential noise and
    end-to-end drift of the hold bracketing every sweep, over the whole run.
    """
    rows = []
    for i, h in enumerate(hold_frames or []):
        if h is None or len(h) < 3:
            continue
        ec = next((c for c in ("<Ewe>/V", "<Ewe/V>", "Ewe/V") if c in h.columns), None)
        if ec is None:
            continue
        e = pd.to_numeric(h[ec], errors="coerce").to_numpy(float)
        e = e[np.isfinite(e)]
        if e.size < 3:
            continue
        if "datetime" in h.columns and t0 is not None:
            th = (pd.to_datetime(h["datetime"], errors="coerce").iloc[0]
                  - pd.Timestamp(t0)).total_seconds() / 3600.0
        else:
            th = float(i)
        rows.append(dict(t_h=th, sd_mV=1000 * np.std(e),
                         drift_mV=1000 * (e[-1] - e[0]), E=np.mean(e)))
    if not rows:
        return None, pd.DataFrame()
    D = pd.DataFrame(rows).sort_values("t_h")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=True,
                                  gridspec_kw=dict(hspace=0.14))
    ax.plot(D.t_h, D.sd_mV, "o-", ms=3, lw=0.9, color="#0F6B6B")
    ax.set_ylabel("noise, sd (mV)")
    ax.set_title(f"(a)  Potential noise within each hold — median "
                 f"{D.sd_mV.median():.1f} mV", loc="left", fontsize=9)
    ax2.plot(D.t_h, D.drift_mV, "o-", ms=3, lw=0.9, color="#C2401C")
    ax2.axhline(0, color="0.4", lw=0.8)
    ax2.set_ylabel("drift across hold (mV)")
    ax2.set_xlabel("time (h)")
    ttl = (f"(b)  End-to-end drift — median |drift| "
           f"{D.drift_mV.abs().median():.1f} mV")
    if sweep_min:
        ttl += f"; sweep duration {sweep_min:.1f} min"
    ax2.set_title(ttl, loc="left", fontsize=9)
    for a in (ax, ax2):
        a.grid(alpha=0.15)
    return fig, D


# ═════════════════════════════════════════════════════════════════
#  953  WHY DRT WAS NECESSARY
# ═════════════════════════════════════════════════════════════════
def fig_why_drt(t, B, bands, R_inf):
    """The quantitative case that a lumped resistance would have missed this.

    Left: each band's coefficient of variation next to that of the total.
    Right: the total and the bands on one normalised axis, so a reader can see
    the total sitting still while the components move.
    """
    names = [nm for _, _, nm in bands]
    S = np.vstack([np.asarray(B[nm + "_R"], float) for nm in names])
    Ri = np.asarray(R_inf, float)
    tot = S.sum(axis=0) + Ri
    ok = np.isfinite(tot) & np.isfinite(S).all(axis=0)
    if ok.sum() < 5:
        return None
    S, tot, tt, Ri = S[:, ok], tot[ok], np.asarray(t, float)[ok], Ri[ok]
    cv = [100 * np.nanstd(S[i]) / np.nanmean(S[i]) for i in range(len(names))]
    cv_tot = 100 * np.nanstd(tot) / np.nanmean(tot)
    try:
        import edra_oscillation as osc
        cols = osc._band_colours(len(names))
        labels = [osc.band_text(nm, lo, hi) for lo, hi, nm in bands]
    except Exception:
        cols, labels = _bands_shades(len(names)), list(names)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0),
                                  gridspec_kw=dict(width_ratios=[1.0, 1.5],
                                                   wspace=0.26))
    x = np.arange(len(names) + 1)
    ax.bar(x[:-1], cv, color=cols)
    ax.bar(x[-1], cv_tot, color="#111111")
    ax.set_xticks(x)
    ax.set_xticklabels(labels + ["total"], fontsize=7.5)
    ax.set_ylabel("coefficient of variation (%)")
    amp = max(cv) / cv_tot if cv_tot else np.nan
    ax.set_title(f"(a)  The windows vary up to {amp:.0f}x more than their sum",
                 loc="left", fontsize=9)
    for i, v in enumerate(cv):
        ax.annotate(f"{v:.0f}", (i, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.5)
    ax.annotate(f"{cv_tot:.1f}", (x[-1], cv_tot), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=7.5,
                fontweight="bold")

    lws = _bands_lw(len(names))
    for i, nm in enumerate(names):
        ax2.plot(tt, S[i] / np.nanmean(S[i]), "-", lw=lws[i], color=cols[i], label=labels[i])
    ax2.plot(tt, tot / np.nanmean(tot), "-", lw=2.0, color="#111111",
             label="total (what a lumped fit sees)")
    ax2.set_xlabel("time (h)")
    ax2.set_ylabel("value / mean")
    ax2.legend(fontsize=6.8, ncol=3)
    ax2.set_title("(b)  Normalised: the total against the frequency windows",
                  loc="left", fontsize=9)
    for a in (ax, ax2):
        a.grid(alpha=0.15)
    return fig


# ═════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═════════════════════════════════════════════════════════════════
def make_si_figures(R, acfg, out_dir, image_format="png", image_dpi=200,
                    log_fn=print) -> dict:
    """Build the S5 methods figures from a completed analysis."""
    import edra_oscillation as osc
    # Prefer the loop list the DRT results were actually computed from: when
    # the hold is subsampled these are a subset of geis_loops, and pairing a
    # subsampled DRT list with the full loop list mismatches the indices.
    drt_list = R.get("eis_drt_list") or []
    loops = R.get("eis_drt_loops") or R.get("geis_loops") or []
    if not loops:
        log_fn("   [SI] no spectra available — S5 figures skipped")
        return {}
    if not drt_list:
        log_fn("   [SI] no DRT results on R — only the lambda-sensitivity and "
               "stationarity figures can be built")
    figs = {}
    # representative spectrum: the middle of the record
    i = len(loops) // 2
    try:
        d = loops[i]
        f = pd.to_numeric(d["freq/Hz"], errors="coerce").to_numpy(float)
        Z = (pd.to_numeric(d["Re(Z)/Ohm"], errors="coerce").to_numpy(float)
             - 1j * pd.to_numeric(d["-Im(Z)/Ohm"], errors="coerce").to_numpy(float))
        fg = fig_lambda_sensitivity(f, Z, log_fn=log_fn)
        if fg is not None:
            figs["952_lambda_sensitivity"] = fg
    except Exception as ex:
        log_fn(f"   [SI] lambda-sensitivity figure failed: {ex}")
    if drt_list:
        try:
            grid, G, _ = osc.build_gamma_matrix(drt_list)
            bands = osc.windows(grid, G, log_fn=lambda *a: None)      # the windows of the whole analysis
            B = osc.band_metrics(grid, G, bands)
            df = R.get("eis_drt_df")
            t = (np.asarray(df["elapsed_h"], float) if df is not None
                 and "elapsed_h" in getattr(df, "columns", []) else np.arange(len(G), float))
            Ri = (np.asarray(df.get("R_inf_DRT"), float) if df is not None
                  else np.full(len(G), np.nan))
            fg = fig_why_drt(t, B, bands, Ri)
            if fg is not None:
                figs["953_why_DRT"] = fg
        except Exception as ex:
            log_fn(f"   [SI] why-DRT figure failed: {ex}")
    try:
        fg, D = fig_stationarity(R.get("geis_hold_dfs") or [],
                                 t0=R.get("ecl_start"))
        if fg is not None:
            figs["906_stationarity"] = fg
            D.to_csv(os.path.join(out_dir, "906_stationarity.csv"), index=False,
                     float_format="%.6g")
    except Exception as ex:
        log_fn(f"   [SI] stationarity figure failed: {ex}")
    for nm, fg in figs.items():
        p = os.path.join(out_dir, f"{nm}.{image_format}")
        try:
            import publication_style as _ps
            _ps.sanitize_unicode_scripts(fg)
        except Exception:
            pass
        fg.savefig(p, dpi=image_dpi, bbox_inches="tight")
        plt.close(fg)
        log_fn(f"   [done] {nm}  ->  {os.path.basename(p)}")
    return figs
