"""
edra_eis_randles.py
==================
In-line-EIS analysis matching Warkentin et al., *ChemSusChem* 2023, 16,
e202300657 ("Early Warning for the Electrolyzer").

What this module adds on top of the existing engine
---------------------------------------------------
The engine's `cpe_fit_from_eis` fits a bare CPE-Randles arc (Ru ‖ CPE) and
has no diffusion branch and no formal data-validity test. This module
reproduces the paper's full pipeline:

  1.  VALIDATION — linear Kramers-Kronig (Lin-KK) test.
      A measured spectrum is only physically interpretable if the system
      is linear, time-invariant and causal; under those conditions Re(Z)
      and Im(Z) are tied by the Kramers-Kronig relations. The Lin-KK test
      (Schönleber, Klotz & Ivers-Tiffée, Electrochim. Acta 2014, 131, 20)
      fits the data to a series Voigt chain of (RC) elements with FIXED,
      logarithmically-spaced time constants. Because the time constants
      are fixed the fit is *linear* and unconstrained, so a low, randomly
      scattered residual is strong evidence of KK compliance. We follow
      the paper's rule of ~6 (RC) elements per frequency decade (which
      gives M≈23 over 5 Hz–40 kHz).

  2.  EEC FITTING — the paper's modified Randles circuit (Fig. 3g inset):

          R0 ── [ (R1 + W1) ‖ CPE1 ]

      R0  bulk/series resistance
      R1  faradaic (charge-transfer) resistance
      W1  semi-infinite Warburg (linear diffusion of reactants)
      CPE1 constant-phase element (double layer made non-ideal by porosity,
           roughness, variable thickness), parameters Q and n.

      Z_CPE = 1 / (Q·(jω)^n)
      Z_W   = σ·(jω)^(-1/2)          (σ = Warburg coefficient, Ω·s^-1/2)
      Z     = R0 + [Z_CPE·(R1+Z_W)] / [Z_CPE + (R1+Z_W)]

      The semi-infinite Warburg has no DC resistance, so the single number
      the paper calls "Warburg resistance" is this coefficient σ. It fits
      to ≈0 when the cell is not diffusion-limited (cf. the paper's
      baseline at 100 mA cm⁻²) and grows with salt accumulation / flooding.

  3.  EFFECTIVE CAPACITANCE — Brug relation, the paper's Equation (1)
      (Brug et al. 1984; Orazem & Tribollet 2017):

          C_eff = Q^(1/n) · ( R0·R1 / (R0 + R1) )^((1-n)/n)

      When n→1 this collapses to C_eff = Q. Reported in mF and mF cm⁻².
      (Algebraically identical to the engine's existing Brug expression
      Q^(1/n)·(1/R0 + 1/R1)^((n-1)/n); written here in the paper's form.)

`make_eis_figures(R, cfg)` and `write_eis_table(R, cfg, path)` are both driven
off the spectra under load that the analysis exposes in R["geis_loops"]
(ec_analysis.series_for_fits).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Reuse the engine's palette and HF-intercept helper so styling/HFR stay
# consistent with the rest of the toolkit.
from edra_analysis import C, hfr_from_eis


# ────────────────────────────────────────────────────────────────────
#  Settings access (optional knobs, with paper-matching defaults)
# ────────────────────────────────────────────────────────────────────
def _cfg_get(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


# Points per frequency decade for the Lin-KK Voigt chain (paper: ~6).
LINKK_POINTS_PER_DECADE = _cfg_get("EIS_LINKK_POINTS_PER_DECADE", 6.0)
# Add a series inductance to the Lin-KK chain to absorb high-frequency
# cabling inductance (does not affect the cell EEC parameters).
LINKK_ADD_INDUCTANCE    = _cfg_get("EIS_LINKK_ADD_INDUCTANCE", True)
# Lin-KK pass thresholds on the relative residual (fraction, not %).
LINKK_RMSE_PASS         = _cfg_get("EIS_LINKK_RMSE_PASS", 0.01)   # 1 %
LINKK_MAX_PASS          = _cfg_get("EIS_LINKK_MAX_PASS", 0.025)   # 2.5 %
# Minimum AICc improvement required to ADD the Warburg branch to a spectrum
# (parsimony: default to the simpler circuit unless diffusion is well supported).
WARBURG_DELTA_AICC      = _cfg_get("EIS_WARBURG_DELTA_AICC", 2.0)


# ────────────────────────────────────────────────────────────────────
#  Low-level helpers
# ────────────────────────────────────────────────────────────────────
def _complex_from_eclab(df_eis: pd.DataFrame):
    """Return (f, Z) sorted high→low frequency from an EC-Lab/NOVA EIS frame.

    EC-Lab stores the capacitive part as a positive "-Im(Z)/Ohm" column, so
    the physical impedance is Z = Re(Z) - j·(-Im(Z))."""
    required = {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"}
    if not required.issubset(df_eis.columns) or df_eis.empty:
        return None, None
    d = df_eis.sort_values("freq/Hz", ascending=False)
    f = d["freq/Hz"].to_numpy(dtype=float)
    Z = d["Re(Z)/Ohm"].to_numpy(dtype=float) - 1j * d["-Im(Z)/Ohm"].to_numpy(dtype=float)
    good = np.isfinite(f) & np.isfinite(Z.real) & np.isfinite(Z.imag) & (f > 0)
    return f[good], Z[good]


def _trim_hf_inductance(f, Z):
    """Drop the leading high-frequency points that sit below the real axis
    (inductive shoulder) so the capacitive cell model is not corrupted.
    Keeps the low-frequency Warburg tail intact."""
    neg_im = -Z.imag                      # +ve = capacitive
    keep_from = 0
    for i in range(len(neg_im)):
        if neg_im[i] >= -1e-9:
            keep_from = i
            break
    else:
        return f, Z
    return f[keep_from:], Z[keep_from:]


# ────────────────────────────────────────────────────────────────────
#  1.  Lin-KK validation
# ────────────────────────────────────────────────────────────────────
def lin_kk(f, Z, points_per_decade: float = LINKK_POINTS_PER_DECADE,
           add_inductance: bool = LINKK_ADD_INDUCTANCE) -> dict:
    """Linear Kramers-Kronig test (Schönleber et al. 2014).

    Fits Z to  R_s [+ jωL] + Σ_k R_k/(1 + jωτ_k)  with FIXED τ_k spaced
    logarithmically across the measured band, by |Z|-weighted complex linear
    least squares. Returns the fit, the relative residuals, and pass flags.
    """
    out = dict(M=0, Z_fit=None, res_re=None, res_im=None, freq=None,
               rmse_frac=np.nan, max_frac=np.nan, valid=False)
    if f is None or len(f) < 6:
        return out

    w = 2.0 * np.pi * f
    f_max, f_min = f.max(), f.min()
    n_dec = np.log10(f_max / f_min) if f_max > f_min else 1.0
    M = int(max(2, round(points_per_decade * n_dec)))
    M = min(M, max(2, len(f) - 2))                      # never over-parameterise

    tau = np.logspace(np.log10(1.0 / w.max()), np.log10(1.0 / w.min()), M)

    # Complex design matrix: [R_s], [jωL], [1/(1+jωτ_k)]
    cols = [np.ones_like(w, dtype=complex)]
    if add_inductance:
        cols.append(1j * w)
    for tk in tau:
        cols.append(1.0 / (1.0 + 1j * w * tk))
    A = np.column_stack(cols)

    # |Z|-proportional weighting, then split into a real linear system.
    Wt = 1.0 / np.abs(Z)
    Aw = A * Wt[:, None]
    bw = Z * Wt
    A_real = np.vstack([Aw.real, Aw.imag])
    b_real = np.concatenate([bw.real, bw.imag])

    try:
        x, *_ = np.linalg.lstsq(A_real, b_real, rcond=None)
    except Exception:
        return out

    Z_fit = A @ x
    absZ  = np.abs(Z)
    res_re = (Z.real - Z_fit.real) / absZ
    res_im = (Z.imag - Z_fit.imag) / absZ
    rmse = float(np.sqrt(np.mean(res_re**2 + res_im**2)))
    mx   = float(np.max(np.abs(np.concatenate([res_re, res_im]))))

    out.update(M=M, Z_fit=Z_fit, res_re=res_re, res_im=res_im, freq=f,
               rmse_frac=rmse, max_frac=mx,
               valid=bool(rmse < LINKK_RMSE_PASS and mx < LINKK_MAX_PASS))
    return out


# ────────────────────────────────────────────────────────────────────
#  2.  Modified Randles + Warburg EEC fit
# ────────────────────────────────────────────────────────────────────
def randles_impedance(p, w):
    """Z(ω) for R0 ── [ (R1 + W1) ‖ CPE1 ].  p = [R0, R1, sigma, Q, n]."""
    R0, R1, sigma, Q, n = p
    jw = 1j * w
    Z_cpe = 1.0 / (Q * jw**n)
    Z_w   = sigma * jw**(-0.5)
    Z_far = R1 + Z_w
    Z_par = (Z_cpe * Z_far) / (Z_cpe + Z_far)
    return R0 + Z_par


def brug_capacitance(R0, R1, Q, n):
    """Effective capacitance, Brug / paper Eq. (1):
        C_eff = Q^(1/n) · ( R0·R1/(R0+R1) )^((1-n)/n)."""
    if not (np.isfinite(R0) and np.isfinite(R1) and R0 > 0 and R1 > 0
            and np.isfinite(Q) and np.isfinite(n) and n > 0):
        return np.nan
    Rpar = (R0 * R1) / (R0 + R1)
    return float(Q**(1.0 / n) * Rpar**((1.0 - n) / n))


def _initial_guess(f, Z, df_eis):
    w = 2.0 * np.pi * f
    R0_0 = hfr_from_eis(df_eis)
    if not np.isfinite(R0_0) or R0_0 <= 0:
        R0_0 = float(np.min(Z.real))
    neg_im = -Z.imag
    apex = int(np.argmax(neg_im))
    R1_0 = max(float(Z.real.max() - R0_0), 1e-3)
    w_pk = w[apex] if w[apex] > 0 else w[len(w) // 2]
    n_0 = 0.85
    Q_0 = 1.0 / (R1_0 * w_pk ** n_0)
    return R0_0, R1_0, Q_0, n_0


def _fit_one(f, Z, with_warburg, df_eis):
    """Fit either the 5-param (with Warburg) or 4-param (no Warburg) circuit.
    Returns params (always length-5, σ=0 when absent), RSS, #params, #residuals."""
    from scipy.optimize import least_squares
    w = 2.0 * np.pi * f
    absZ = np.abs(Z)
    R0_0, R1_0, Q_0, n_0 = _initial_guess(f, Z, df_eis)

    def expand(p):
        if with_warburg:
            return np.asarray(p, float)
        return np.array([p[0], p[1], 0.0, p[2], p[3]], float)

    def resid(p):
        r = (randles_impedance(expand(p), w) - Z) / absZ
        return np.concatenate([r.real, r.imag])

    if with_warburg:
        lower = [0.0, 1e-5, 0.0, 1e-9, 0.30]
        upper = [np.inf, np.inf, np.inf, 1e2, 1.0]
        scale = [max(R0_0, 1e-3), max(R1_0, 1e-3), max(R1_0, 1e-2), max(Q_0, 1e-6), 1.0]
        starts = [[max(R0_0, 1e-3), R1_0, s, max(Q_0, 1e-6), n_0]
                  for s in (1e-4, 1e-2, 0.1 * R1_0)]
    else:
        lower = [0.0, 1e-5, 1e-9, 0.30]
        upper = [np.inf, np.inf, 1e2, 1.0]
        scale = [max(R0_0, 1e-3), max(R1_0, 1e-3), max(Q_0, 1e-6), 1.0]
        starts = [[max(R0_0, 1e-3), R1_0, max(Q_0, 1e-6), n_0]]

    best = None
    for p0 in starts:
        try:
            res = least_squares(resid, p0, bounds=(lower, upper),
                                x_scale=scale, method="trf", max_nfev=20000)
        except Exception:
            continue
        rss = float(np.sum(resid(res.x) ** 2))
        if best is None or rss < best[0]:
            best = (rss, res)
    if best is None:
        return None
    rss, res = best
    return dict(params=expand(res.x), rss=rss, npar=int(len(res.x)),
                Nres=int(2 * len(f)), success=bool(res.success))


def _aicc(rss, N, npar):
    """Small-sample-corrected Akaike information criterion (Gaussian errors)."""
    k = npar + 1
    if rss <= 0 or N <= 0:
        return np.inf
    aic = N * np.log(rss / N) + 2 * k
    denom = N - k - 1
    return aic + (2 * k * (k + 1) / denom if denom > 0 else 0.0)


def fit_randles(df_eis: pd.DataFrame, area: float,
                warburg_delta_aicc: float = None) -> dict:
    """Fit the modified Randles circuit and return parameters, Brug effective
    capacitance, and fit quality.

    The Warburg branch is included only if the data support it: we fit both the
    full circuit  R0─[(R1+W)‖CPE]  and the reduced one  R0─[R1‖CPE], and keep
    the Warburg term only when it lowers the (small-sample-corrected) Akaike
    information criterion AICc by at least `warburg_delta_aicc`. This replaces
    the old behaviour where σ was always fitted and silently railed to 0 on
    spectra without a diffusion tail — which scrambled the Q/n partition (and
    hence C_eff) from loop to loop."""
    if warburg_delta_aicc is None:
        warburg_delta_aicc = WARBURG_DELTA_AICC
    nan = dict(R0_Ohm=np.nan, R1_Ohm=np.nan, sigma_Ohm_s_p5=np.nan,
               Q_S_sn=np.nan, n=np.nan, Ceff_F=np.nan, Ceff_mF=np.nan,
               Ceff_mF_cm2=np.nan, fit_rmse_frac=np.nan, eec_valid=False,
               warburg=False, model="none", delta_aicc=np.nan)

    f, Z = _complex_from_eclab(df_eis)
    if f is None or len(f) < 6:
        return nan
    f, Z = _trim_hf_inductance(f, Z)
    if len(f) < 6:
        return nan
    try:
        from scipy.optimize import least_squares      # noqa: F401
    except Exception:
        return nan

    mW = _fit_one(f, Z, True, df_eis)
    m0 = _fit_one(f, Z, False, df_eis)
    if mW is None and m0 is None:
        return nan

    # Model selection: default to the simpler circuit; adopt Warburg only when
    # it improves AICc by the threshold AND σ is non-trivial.
    if m0 is not None and mW is not None:
        a0 = _aicc(m0["rss"], m0["Nres"], m0["npar"])
        aW = _aicc(mW["rss"], mW["Nres"], mW["npar"])
        if (aW + warburg_delta_aicc < a0) and (mW["params"][2] > 1e-3):
            model, m, wused, daicc = "Randles+W", mW, True, a0 - aW
        else:
            model, m, wused, daicc = "Randles", m0, False, a0 - aW
    elif mW is not None:
        model, m, wused, daicc = "Randles+W", mW, True, np.nan
    else:
        model, m, wused, daicc = "Randles", m0, False, np.nan

    R0, R1, sigma, Q, n = m["params"]
    rmse = float(np.sqrt(m["rss"] / m["Nres"]))
    C_F = brug_capacitance(R0, R1, Q, n)
    return dict(
        R0_Ohm=float(R0), R1_Ohm=float(R1),
        sigma_Ohm_s_p5=float(sigma) if wused else 0.0,
        Q_S_sn=float(Q), n=float(n),
        Ceff_F=C_F,
        Ceff_mF=C_F * 1e3 if np.isfinite(C_F) else np.nan,
        Ceff_mF_cm2=(C_F / area * 1e3) if np.isfinite(C_F) else np.nan,
        fit_rmse_frac=rmse,
        eec_valid=bool(m["success"] and np.isfinite(C_F)),
        warburg=bool(wused), model=model, delta_aicc=float(daicc) if np.isfinite(daicc) else np.nan,
    )


# ────────────────────────────────────────────────────────────────────
#  3.  Per-loop analysis table
# ────────────────────────────────────────────────────────────────────
def analyse_loops(R, cfg) -> pd.DataFrame:
    """Run Lin-KK + Randles fit on every GEIS loop and return a tidy frame."""
    loops = R.get("geis_loops") or []
    if not loops:
        return pd.DataFrame()

    cp_all = R.get("cp_all")
    if cp_all is not None and not cp_all.empty:
        t0 = cp_all["datetime"].min()
    else:
        t0 = loops[0]["datetime"].iloc[0]

    rows = []
    for i, df_e in enumerate(loops):
        t_loop = df_e["datetime"].iloc[0]
        elapsed_h = (t_loop - t0).total_seconds() / 3600.0
        f, Z = _complex_from_eclab(df_e)
        kk = lin_kk(f, Z)
        fit = fit_randles(df_e, cfg.electrode_area_cm2)
        rows.append({
            "loop": i + 1,
            "elapsed_h": elapsed_h,
            **fit,
            "linkk_M": kk["M"],
            "linkk_rmse_pct": kk["rmse_frac"] * 100.0 if np.isfinite(kk["rmse_frac"]) else np.nan,
            "linkk_max_pct":  kk["max_frac"] * 100.0 if np.isfinite(kk["max_frac"]) else np.nan,
            "linkk_valid":    kk["valid"],
            "datetime": t_loop,
        })
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────
#  4.  Figures
# ────────────────────────────────────────────────────────────────────
def _fmt_axes(ax):
    ax.grid(True, alpha=0.25, lw=0.6)


def _fit_curve(row, f):
    """Dense fitted spectrum for a loop using its stored, selected-model params."""
    fdense = np.logspace(np.log10(f.min()), np.log10(f.max()), 400)
    Zf = randles_impedance(
        [row["R0_Ohm"], row["R1_Ohm"], row["sigma_Ohm_s_p5"],
         row["Q_S_sn"], row["n"]], 2 * np.pi * fdense)
    return fdense, Zf


def _fig_nyquist_fits(R, cfg, df):
    """Overview Nyquist: every loop coloured by elapsed time, with the fitted
    curve overlaid (cf. paper Fig. 3a / 5e)."""
    loops = R.get("geis_loops") or []
    if not loops:
        return None
    hours = df["elapsed_h"].to_numpy()
    norm = Normalize(vmin=np.nanmin(hours), vmax=np.nanmax(hours) + 1e-9)
    cmap = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    for i, df_e in enumerate(loops):
        f, Z = _complex_from_eclab(df_e)
        if f is None:
            continue
        col = cmap(norm(df["elapsed_h"].iloc[i]))
        ax.plot(Z.real, -Z.imag, "o", ms=3.2, mfc=col, mec="none", alpha=0.75)
        row = df.iloc[i]
        if row["eec_valid"]:
            _, Zf = _fit_curve(row, f)
            ax.plot(Zf.real, -Zf.imag, "-", c=col, lw=1.3, alpha=0.9)

    ax.axhline(0, ls="--", c="gray", lw=0.8)
    ax.set_xlabel("Re(Z) (Ω)"); ax.set_ylabel("−Im(Z) (Ω)")
    ax.set_title("Nyquist overview: measured (○) + fit (—)")
    ax.set_aspect("equal", adjustable="datalim")
    _fmt_axes(ax)
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label("Elapsed time (h)")
    fig.tight_layout()
    return fig


def _fig_eec_parameters(R, cfg, df):
    """Time-resolved EEC parameters (cf. paper Fig. 3d / 6a). The Warburg panel
    marks which loops actually retained a Warburg branch (filled) versus those
    described by the reduced R0─[R1‖CPE] circuit (hollow)."""
    if df.empty:
        return None
    x = df["elapsed_h"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    l1 = ax1.plot(x, df["R0_Ohm"], "o-", c=C["J"],  ms=4, lw=1.4, label="$R_0$ (bulk)")
    l2 = ax1.plot(x, df["R1_Ohm"], "s-", c=C["CO"], ms=4, lw=1.4, label="$R_1$ (faradaic)")
    ax1.set_ylabel("Resistance (Ω)"); _fmt_axes(ax1)
    ax1c = ax1.twinx()
    l3 = ax1c.plot(x, df["Ceff_mF"], "^-", c=C["COND"], ms=4, lw=1.4, label="$C_{eff}$ (Brug)")
    ax1c.set_ylabel("Effective capacitance (mF)", color=C["COND"])
    ax1c.tick_params(axis="y", colors=C["COND"])
    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="best")
    ax1.set_title("Modified-Randles parameters over time")

    wmask = df["warburg"].to_numpy(dtype=bool)
    ax2.plot(x, df["sigma_Ohm_s_p5"], "-", c=C["OCV"], lw=1.2, zorder=1)
    if wmask.any():
        ax2.scatter(x[wmask], df["sigma_Ohm_s_p5"].to_numpy()[wmask], s=40,
                    facecolors=C["OCV"], edgecolors="k", lw=0.4, zorder=3,
                    label="Warburg retained")
    if (~wmask).any():
        ax2.scatter(x[~wmask], df["sigma_Ohm_s_p5"].to_numpy()[~wmask], s=40,
                    facecolors="white", edgecolors=C["OCV"], lw=1.0, zorder=3,
                    label="no Warburg (reduced circuit)")
    ax2.set_ylabel("Warburg σ\n(Ω s$^{-1/2}$)")
    ax2.set_xlabel("Elapsed time (h)")
    ax2.legend(fontsize=8, loc="best"); _fmt_axes(ax2)
    fig.tight_layout()
    return fig


def make_eis_figures(R, cfg) -> dict:
    """Return {name: figure}: the parameter trend and a Nyquist overview of the
    one-arc fits. (The figure of a single spectrum is 651_EIS_DRT_loopNN, made
    by edra_eis_drt: there is one such figure, not one per kind of fit.)"""
    df = analyse_loops(R, cfg)
    R["eis_randles_df"] = df
    if df.empty:
        return {}
    figs = {}
    p = _fig_eec_parameters(R, cfg, df)
    if p is not None:
        figs["502_EIS_randles_parameters"] = p
    o = _fig_nyquist_fits(R, cfg, df)
    if o is not None:
        figs["501_EIS_nyquist_overview"] = o
    return figs


# ────────────────────────────────────────────────────────────────────
#  5.  Text table
# ────────────────────────────────────────────────────────────────────
def write_eis_table(R, cfg, path: str) -> None:
    df = R.get("eis_randles_df")
    if df is None:
        df = analyse_loops(R, cfg)
    if df is None or df.empty:
        return

    lines = []
    lines.append("=" * 78)
    lines.append("  IN-LINE EIS — modified Randles circuit  R0 ─ [(R1+W1) ‖ CPE1]")
    lines.append("  Method: Warkentin et al., ChemSusChem 2023, 16, e202300657")
    lines.append("=" * 78)
    lines.append("  Effective capacitance C_eff via Brug Eq.(1):")
    lines.append("      C_eff = Q^(1/n) · ( R0·R1/(R0+R1) )^((1-n)/n)")
    lines.append("  Warburg σ is the semi-infinite Warburg coefficient (Ω s^-1/2).")
    lines.append("  The Warburg branch is kept per-spectrum only when it improves AICc")
    lines.append(f"  by ≥ {WARBURG_DELTA_AICC:.1f} (model = 'Randles+W'); otherwise the reduced")
    lines.append("  circuit R0─[R1‖CPE] is used (model = 'Randles', σ reported as 0).")
    lines.append(f"  Validity by Lin-KK (pass: RMSE < {LINKK_RMSE_PASS*100:.1f}% and max < {LINKK_MAX_PASS*100:.1f}%).")
    lines.append("-" * 78)
    hdr = (f"{'loop':>4} {'t/h':>7} {'R0/Ω':>8} {'R1/Ω':>8} {'σ':>9} "
           f"{'Q':>10} {'n':>6} {'Ceff/mF':>9} {'Ceff/mFcm⁻²':>12} "
           f"{'model':>10} {'fit%':>6} {'KK%':>6} {'KK_ok':>6}")
    lines.append(hdr)
    lines.append("-" * 78)
    for _, r in df.iterrows():
        def g(k, fmt, scale=1.0):
            v = r.get(k, np.nan)
            return (fmt % (v * scale)) if pd.notna(v) and np.isfinite(v) else "    nan"
        lines.append(
            f"{int(r['loop']):>4} {g('elapsed_h','%7.2f')} "
            f"{g('R0_Ohm','%8.4f')} {g('R1_Ohm','%8.4f')} "
            f"{g('sigma_Ohm_s_p5','%9.4f')} {g('Q_S_sn','%10.3e')} "
            f"{g('n','%6.3f')} {g('Ceff_mF','%9.4f')} {g('Ceff_mF_cm2','%12.4f')} "
            f"{str(r.get('model','?')):>10} "
            f"{g('fit_rmse_frac','%6.2f', 100.0)} "
            f"{g('linkk_rmse_pct','%6.2f')} "
            f"{str(bool(r['linkk_valid'])):>6}")
    lines.append("-" * 78)

    val = df[df["eec_valid"]]
    if not val.empty:
        lines.append("  Summary over EEC-valid loops:")
        lines.append(f"    R0   : {val['R0_Ohm'].mean():.4f} ± {val['R0_Ohm'].std():.4f} Ω")
        lines.append(f"    R1   : {val['R1_Ohm'].mean():.4f} ± {val['R1_Ohm'].std():.4f} Ω")
        lines.append(f"    Ceff : {val['Ceff_mF'].mean():.4f} ± {val['Ceff_mF'].std():.4f} mF")
        lines.append(f"    n    : {val['n'].mean():.3f} ± {val['n'].std():.3f}")
        nz = val[val['sigma_Ohm_s_p5'] > 1e-3]
        if not nz.empty:
            lines.append(f"    σ (where retained): {nz['sigma_Ohm_s_p5'].mean():.4f} Ω s^-1/2")
        nW = int(df["warburg"].sum()) if "warburg" in df else 0
        lines.append(f"    Warburg retained: {nW}/{len(df)} loops")
        kkok = int(df["linkk_valid"].sum())
        lines.append(f"    Lin-KK pass: {kkok}/{len(df)} loops")
    lines.append("=" * 78)

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
