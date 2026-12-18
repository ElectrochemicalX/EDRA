"""
edra_eis_drt.py
==============
Distribution-of-relaxation-times (DRT) + multi-arc equivalent-circuit (ECM)
analysis of GEIS loops, mirroring the workflow of

    Ranz et al., "Dynamics of anion exchange membrane electrolysis ...",
    J. Power Sources 605 (2024) 234455.

WHY THIS MODULE (vs edra_eis_randles.py)
---------------------------------------
The Randles module fits ONE depressed arc (R0─[(R1+W)‖CPE]). Once you extend
the GEIS to low frequency (≈0.1 Hz) a second small arc appears at the tail
(paper Fig. 7). A single-arc fit cannot represent it, so that process gets
mis-folded into R1/n and drags the Brug C_eff around. This module instead:

  1.  DRT  — deconvolves each spectrum into γ(ln τ) WITHOUT assuming a circuit,
      so the number and characteristic frequencies of the processes are read
      directly from the data (paper §3.3, Table 2 settings).
  2.  multi-R‖CPE ECM — fits  R_s + jωL + Σ_m R_m/(1 + R_m Q_m (jω)^n_m), with
      the number of arcs taken from the DRT peak count and the time constants
      seeded from the DRT peak positions (paper §3.2, Eq. 3, Fig. 5b).

This separates the high-frequency double-layer arc (C1) from the newly
resolved low-frequency arc (R2/C2), which is exactly the ambiguity that made
the single-arc C_eff trend hard to read.

PUBLIC API (used by run.py)
---------------------------
    make_drt_figures(R, cfg)  -> {name: matplotlib Figure}
    write_drt_table(R, cfg, path)

Arcs and peaks are labelled by their characteristic frequency only: nothing
here gives one the name of a process. What a peak means in a cell is for the
researcher to decide.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import diagnostics
import fit_cache


# ── settings access ──────────────────────────────────────────────────

def _trapz(y, x):
    """numpy 1.x/2.x-safe trapezoidal integral."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, x)

def _cfg_get(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


# DRT (paper Table 2 defaults)
DRT_LAMBDA       = _cfg_get("EIS_DRT_LAMBDA", 1e-3)     # Tikhonov regularisation
DRT_PER_DECADE   = _cfg_get("EIS_DRT_PER_DECADE", 10)   # basis points / decade
DRT_DERIV_ORDER  = _cfg_get("EIS_DRT_DERIV_ORDER", 1)   # 1st-order derivative reg.
DRT_EXTEND_DEC   = _cfg_get("EIS_DRT_EXTEND_DECADES", 0.5)  # τ-grid overhang
DRT_PEAK_PROM    = _cfg_get("EIS_DRT_PEAK_PROMINENCE", 0.05)  # rel. to max(γ)
DRT_PEAK_MIN_SEP_DEC = _cfg_get("EIS_DRT_PEAK_MIN_SEP_DECADES", 0.7)  # merge ripple
DRT_PEAK_MIN_AREA = _cfg_get("EIS_DRT_PEAK_MIN_AREA_FRAC", 0.05)  # min R_peak/R_pol
DRT_LAMBDA_SCAN  = _cfg_get("EIS_DRT_LAMBDA_SCAN", False)     # single λ-sweep fig
# Per-loop λ selection at the RMSD "knee" (largest λ whose DRT reconstruction
# residual is still within KNEE_TOL of the best achievable). When True, each
# loop uses its own knee λ instead of the fixed DRT_LAMBDA above.
DRT_LAMBDA_AUTO  = _cfg_get("EIS_DRT_LAMBDA_AUTO", False)
DRT_LAMBDA_GRID  = _cfg_get("EIS_DRT_LAMBDA_GRID", None)      # None -> logspace
DRT_LAMBDA_KNEE_TOL = _cfg_get("EIS_DRT_LAMBDA_KNEE_TOL", 0.01)
DRT_LAMBDA_PER_LOOP_FIG = _cfg_get("EIS_DRT_LAMBDA_PER_LOOP_FIG", False)

# multi-arc ECM
# Number of R‖CPE arcs. An integer (recommended; Ranz et al. fix it from the
# DRT + physics) or "auto" (counts significant DRT peaks per loop — convenient
# but can over-count on ripply spectra, and makes the trend plot ragged because
# the arc count may change loop-to-loop). Default 2 = the paper's circuit.
ECM_N_ARCS       = _cfg_get("EIS_ECM_N_ARCS", 2)
ECM_MAX_ARCS     = int(_cfg_get("EIS_ECM_MAX_ARCS", 6))
ECM_AUTO_FMIN    = _cfg_get("EIS_ECM_AUTO_FMIN_HZ", 0.05)    # band for auto count
ECM_AUTO_FMAX    = _cfg_get("EIS_ECM_AUTO_FMAX_HZ", 5000.0)
# Include a series inductance jωL in the ECM. Set False to fit R_s + Σ R‖CPE
# only; when False, inductive points (Im > 0) are also dropped from the ECM fit
# (a no-L model cannot represent them), matching what the DRT already does.
# "auto" (recommended) enables L only when the measured high-frequency inductive
# branch is significant relative to the arc.  At low current the arc is large and
# the tail is a minor perturbation, so a no-L fit is tighter; at high current the
# arc collapses (its height falls ~30x from 10 to 300 mA/cm2) while the ~1 uH lead
# inductance is unchanged, so the tail dominates and MUST be modelled.
ECM_INCLUDE_L    = _cfg_get("EIS_ECM_INCLUDE_INDUCTANCE", "auto")
if isinstance(ECM_INCLUDE_L, str) and ECM_INCLUDE_L.strip().lower() != "auto":
    ECM_INCLUDE_L = ECM_INCLUDE_L.strip().lower() in ("1", "true", "yes", "on")
# |wL| at the top measured frequency, divided by the arc height, above which the
# inductive branch is judged significant enough to warrant the L term.
ECM_L_AUTO_RATIO = float(_cfg_get("EIS_ECM_L_AUTO_RATIO", 5.0))


def _should_include_L(f, Z):
    """Decide whether the series-L term is warranted for THIS spectrum."""
    if ECM_INCLUDE_L is True or ECM_INCLUDE_L is False:
        return bool(ECM_INCLUDE_L)
    f = np.asarray(f, float); im = -np.asarray(Z).imag
    cap = im[im > 0]
    if not cap.size or not (im < 0).any():
        return False                       # no inductive branch at all
    hf = ~_ecm_fit_mask(f, Z, force=True)  # contiguous HF inductive run
    if not hf.any():
        return False
    return bool((np.abs(im[hf]).max() / float(cap.max())) >= ECM_L_AUTO_RATIO)
# Half-width (decades) of the window each ECM arc may move within, around its
# DRT-seeded characteristic frequency. Smaller = arcs stay locked to the DRT.
ECM_FCHAR_WINDOW_DEC = _cfg_get("EIS_ECM_FCHAR_WINDOW_DECADES", 0.3)

# ---- ECM fit-band control (affects the ECM fit ONLY, never the DRT) ----
# At high frequency the cell impedance turns inductive (-Im < 0) from cabling
# and the porous electrode.  A single series-L cannot reproduce that branch, so
# the optimiser abuses the highest-frequency R||CPE as a sponge for it: that arc
# rails to n ~ 0.4 (a 45-degree line, not a semicircle) and its f_char drifts
# off its DRT peak, which is what makes the arc markers pile up and the fitted
# curve detach from the measured arc.  Excluding the inductive points from the
# FIT (they are still measured, still plotted, and still used by the DRT) lets
# every arc land on its own DRT process.
# "auto" -> drop the trailing inductive points at the high-frequency end
# float  -> drop everything above this frequency (Hz)
# None   -> keep every point (old behaviour)
ECM_FIT_EXCLUDE_INDUCTIVE = _cfg_get("EIS_ECM_FIT_EXCLUDE_INDUCTIVE", "auto")

# Per-loop arc-count override {loop_number: n_arcs}: pins the ECM arc count for
# specific loops, overriding "auto"/EIS_ECM_N_ARCS for those loops only.  Arcs
# beyond the DRT's detected peaks are seeded at spread frequencies with wide
# bounds, so they migrate to whatever structure the fit is missing.  Loop numbers
# are 1-based and match the "Loop N" figure titles.
_apl = _cfg_get("EIS_ECM_ARCS_PER_LOOP", None) or {}
try:
    ECM_ARCS_PER_LOOP = {int(k): max(1, int(v)) for k, v in dict(_apl).items()}
except Exception:
    ECM_ARCS_PER_LOOP = {}


def _lf_inductive_run(f, Z):
    """Contiguous inductive run at the LOW-frequency end of the spectrum.

    Unlike the high-frequency branch (a lead/series inductance, Im = wL), a
    low-frequency Im>0 run is a pseudo-inductive loop: a slow surface relaxation
    (adsorbed-intermediate coverage, salt/flooding dynamics) that no series L can
    reproduce.  It appears intermittently at higher current densities.  Fitting
    it with an R||CPE ladder is meaningless, so it is excluded from the ECM fit.
    """
    f = np.asarray(f, float)
    im = -np.asarray(Z).imag
    run = np.zeros(f.size, bool)
    for i in np.argsort(f):                    # low -> high frequency
        if im[i] < 0:
            run[i] = True
        else:
            break
    return run


def _ecm_fit_mask(f, Z, force=False):
    """Boolean mask of the points the ECM fit should use.  Never trims below 8
    points, and only removes a CONTIGUOUS inductive run at the high-frequency
    end (an isolated -Im<0 point in the middle of the arc is noise, not the
    inductive branch, and is left to the outlier filter).

    `force=True` applies the contiguous-run rule regardless of
    ECM_FIT_EXCLUDE_INDUCTIVE; a real inductive branch cannot be represented by
    either the L or the no-L model, so it is always excluded from the fit."""
    mode = ECM_FIT_EXCLUDE_INDUCTIVE
    f = np.asarray(f, float)
    keep = np.ones(f.size, bool)
    if (mode is None and not force) or f.size < 10:
        return keep
    if isinstance(mode, (int, float)) and not isinstance(mode, bool):
        keep = f <= float(mode)
        return keep if keep.sum() >= 8 else np.ones(f.size, bool)
    if not force and not (isinstance(mode, str) and mode.lower() == "auto"):
        return keep
    order = np.argsort(f)[::-1]              # high -> low frequency
    im = -np.asarray(Z).imag
    drop = []
    for i in order:                          # walk down from the top frequency
        if im[i] < 0:
            drop.append(i)
        else:
            break                            # first capacitive point ends the tail
    if drop and (f.size - len(drop)) >= 8:
        keep[np.array(drop)] = False
    return keep
# High-frequency cutoff (Hz): drop measured points above this before DRT and ECM
# fitting, to exclude the measurement-edge inductive/artifact region that the
# capacitive model cannot represent (cf. Qu et al., who restrict to 28.5k-1k Hz).
# None/0 = no cutoff (default, nothing changes). Applied to both panels of figure 651.
_fmax_cfg = _cfg_get("EIS_ECM_FMAX_HZ", None)
ECM_FMAX_HZ = (float(_fmax_cfg) if _fmax_cfg not in (None, "", 0, 0.0) else None)
# Optional: fix the arc characteristic frequencies yourself (e.g. from your own
# EC-Lab Z-fit). A list like [950, 90, 14, 0.5] Hz overrides the DRT seeding and
# sets the arc count. Each arc is then refined only within ±ECM_FCHAR_WINDOW_DEC.
ECM_FCHAR_HZ     = _cfg_get("EIS_ECM_FCHAR_HZ", None)


# ── reuse helpers from the validated EIS module, with fallbacks ───────
try:
    from edra_eis_randles import _complex_from_eclab, lin_kk
except Exception:                                          # pragma: no cover
    def _complex_from_eclab(df_eis):
        cols = {c.lower(): c for c in df_eis.columns}
        f = df_eis[cols.get("freq/hz", "freq/Hz")].to_numpy(float)
        re = df_eis[cols.get("re(z)/ohm", "Re(Z)/Ohm")].to_numpy(float)
        nim = df_eis[cols.get("-im(z)/ohm", "-Im(Z)/Ohm")].to_numpy(float)
        Z = re - 1j * nim
        order = np.argsort(f)[::-1]
        return f[order], Z[order]
    lin_kk = None

try:
    from edra_analysis import C
except Exception:                                          # pragma: no cover
    C = {"CO": "#1f77b4", "H2": "#d62728", "J": "#2ca02c", "OCV": "#9467bd",
         "COND": "#17becf", "ADM": "#ff7f0e"}

_ARC_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd",
               "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]


# ════════════════════════════════════════════════════════════════════
#  1.  Distribution of relaxation times
# ════════════════════════════════════════════════════════════════════
def _drt_matrices(w, x_centers, sigma):
    """Real/imag DRT design matrices for Gaussian RBF centres x_centers
    (x = ln τ), built by numerical integration on a fine ln τ grid."""
    xf = np.linspace(x_centers[0] - 3 * sigma, x_centers[-1] + 3 * sigma,
                     max(8 * x_centers.size, 600))
    dxf = xf[1] - xf[0]
    phi = np.exp(-0.5 * ((xf[:, None] - x_centers[None, :]) / sigma) ** 2)  # (Nf,M)
    tau = np.exp(xf)
    wt = w[:, None] * tau[None, :]                       # (Nfreq, Nfine)
    denom = 1.0 + wt ** 2
    K_re = 1.0 / denom
    K_im = -wt / denom
    A_re = (K_re * dxf) @ phi                            # (Nfreq, M)
    A_im = (K_im * dxf) @ phi
    return A_re, A_im, xf, phi


_BACKEND = str(_cfg_get("EIS_DRT_BACKEND", "builtin")).lower()


def _apply_fmax(f, Z):
    """Drop measured points above EIS_ECM_FMAX_HZ (the measurement-edge artifact
    trim). No-op when the cutoff is None/0 or would leave too few points. Keeps
    f and Z aligned and is applied before both DRT and ECM so the two panels of
    figure 651 always describe the same data."""
    if f is None or Z is None or ECM_FMAX_HZ is None:
        return f, Z
    f = np.asarray(f, float)
    m = f <= ECM_FMAX_HZ
    if int(m.sum()) < 6:                 # never trim into uselessness
        return f, Z
    return f[m], np.asarray(Z)[m]


def solver() -> str:
    """The DRT code every figure and table of this run is made with:
    "pydrttools" when EIS_DRT_BACKEND asks for it and the package can be
    loaded, else "builtin". One answer for the whole run, so that no figure is
    made with a different code from the one the results come from."""
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = "builtin"
        if _BACKEND == "pydrttools":
            try:
                import edra_pydrt
                if edra_pydrt.available():
                    _SOLVER = "pydrttools"
            except Exception:
                pass
            if _SOLVER != "pydrttools":
                print("   [warn] EIS_DRT_BACKEND is pydrttools but pyDRTtools cannot be loaded "
                      "(pip install pyDRTtools cvxopt): EVERY DRT of this run is made with the built-in "
                      "solver instead, and the tables say so.")
    return _SOLVER


_SOLVER = None


def compute_drt(f, Z, lambda_reg=DRT_LAMBDA, per_decade=DRT_PER_DECADE,
                deriv_order=DRT_DERIV_ORDER, extend_decades=DRT_EXTEND_DEC,
                peak_prominence=DRT_PEAK_PROM):
    """The DRT of one spectrum with the code of this run (see solver()).
    Both codes return the same dict, so the rest of the pipeline is unaffected.
    With pyDRTtools a spectrum it cannot fit has no DRT: the built-in solver
    is never used in its place, because its lambda is on a different scale."""
    if solver() == "pydrttools":
        import edra_pydrt
        try:
            return edra_pydrt.compute_drt(
                f, Z, lambda_reg=lambda_reg, per_decade=per_decade,
                deriv_order=deriv_order, extend_decades=extend_decades,
                peak_prominence=peak_prominence)
        except Exception as ex:
            print(f"   [warn] pyDRTtools could not fit one spectrum ({ex}); it has no DRT.")
            return None
    return _compute_drt_builtin(
        f, Z, lambda_reg=lambda_reg, per_decade=per_decade,
        deriv_order=deriv_order, extend_decades=extend_decades,
        peak_prominence=peak_prominence)


def _compute_drt_builtin(f, Z, lambda_reg=DRT_LAMBDA, per_decade=DRT_PER_DECADE,
                         deriv_order=DRT_DERIV_ORDER, extend_decades=DRT_EXTEND_DEC,
                         peak_prominence=DRT_PEAK_PROM):
    """Tikhonov-regularised DRT (Gaussian RBF, modulus weighting, non-negative).

    Returns a dict with the γ(ln τ) curve on a fine grid, R_inf, R_pol, the
    detected peaks (characteristic frequency + per-peak resistance), and the
    back-transformed-fit residuals — or None if the spectrum is unusable."""
    try:
        from scipy.optimize import nnls
    except Exception as _e:
        diagnostics.note("DRT (built-in)", "scipy unavailable; DRT skipped", _e)
        return None

    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    # paper: disregard inductive (positive-imag) data for DRT
    keep = Z.imag <= 1e-9
    f, Z = f[keep], Z[keep]
    if f.size < 10:
        return None
    order = np.argsort(f)
    f, Z = f[order], Z[order]
    w = 2.0 * np.pi * f

    f_lo, f_hi = f.min(), f.max()
    x_lo = np.log(1.0 / w.max()) - extend_decades * np.log(10)
    x_hi = np.log(1.0 / w.min()) + extend_decades * np.log(10)
    M = max(8, int(round(per_decade * (x_hi - x_lo) / np.log(10))))
    xc = np.linspace(x_lo, x_hi, M)
    dx = xc[1] - xc[0]
    sigma = dx / (2.0 * np.sqrt(2.0 * np.log(2.0)))      # FWHM = centre spacing

    A_re, A_im, xf, phi = _drt_matrices(w, xc, sigma)
    # append R_inf column (real only)
    A_re = np.hstack([A_re, np.ones((A_re.shape[0], 1))])
    A_im = np.hstack([A_im, np.zeros((A_im.shape[0], 1))])

    wv = 1.0 / np.abs(Z)                                 # modulus weighting
    Ar = A_re * wv[:, None]
    Ai = A_im * wv[:, None]
    br = Z.real * wv
    bi = Z.imag * wv

    # derivative regularisation on the γ block only (zero col for R_inf)
    if deriv_order == 2:
        D = (np.diff(np.eye(M), n=2, axis=0))
    else:
        D = np.diff(np.eye(M), n=1, axis=0)
    D = np.hstack([D, np.zeros((D.shape[0], 1))])

    Msys = np.vstack([Ar, Ai, np.sqrt(lambda_reg) * D])
    d = np.concatenate([br, bi, np.zeros(D.shape[0])])
    try:
        x, _ = nnls(Msys, d, maxiter=5000)
    except Exception as _e:
        diagnostics.note("DRT (built-in)", "inversion failed for a spectrum, which has no DRT", _e)
        return None

    gamma_c = x[:M]
    R_inf = float(x[M])
    gamma_f = phi @ gamma_c                              # γ on fine grid
    tau_f = np.exp(xf)
    f_grid = 1.0 / (2.0 * np.pi * tau_f)
    R_pol = float(_trapz(gamma_f, xf))

    # back-transformed fit + residuals (on measured points)
    Zfit = (A_re[:, :M] @ gamma_c) + 1j * (A_im[:, :M] @ gamma_c) + R_inf
    res_re = (Zfit.real - Z.real) / np.abs(Z)
    res_im = (Zfit.imag - Z.imag) / np.abs(Z)
    rmsd = float(np.sqrt(np.mean(res_re ** 2 + res_im ** 2)))

    peaks = _drt_peaks(xf, gamma_f, f_grid, f_lo, f_hi, peak_prominence)

    return dict(f=f_grid, tau=tau_f, lntau=xf, gamma=gamma_f,
                R_inf=R_inf, R_pol=R_pol, peaks=peaks,
                f_meas=(f_lo, f_hi), res_re=res_re, res_im=res_im,
                res_f=f, rmsd=rmsd, lambda_reg=lambda_reg)


def _drt_peaks(xf, gamma, f_grid, f_lo, f_hi, rel_prom,
               min_sep_dec=DRT_PEAK_MIN_SEP_DEC, min_area_frac=DRT_PEAK_MIN_AREA):
    """Detect γ peaks robustly. Ridge-regression DRT tends to split one physical
    process into several ripple peaks (paper §4.4), so we (a) enforce a minimum
    peak separation, (b) partition the polarisation resistance among peaks using
    the minima between consecutive peaks (clipped to the measured frequency
    range) and keep only peaks carrying a meaningful fraction of R_pol, and
    (c) report only peaks inside the measured range. Per-peak R = ∫γ d lnτ."""
    g = np.asarray(gamma, float)
    if g.max() <= 0:
        return []
    meas = np.where((f_grid >= f_lo) & (f_grid <= f_hi))[0]
    if meas.size < 3:
        return []
    i0, i1 = int(meas.min()), int(meas.max())             # measured-range clip
    R_pol_meas = float(_trapz(g[i0:i1 + 1], xf[i0:i1 + 1]))

    dx = abs(np.median(np.diff(xf)))
    dist = max(1, int(round(min_sep_dec * np.log(10) / dx)))
    try:
        from scipy.signal import find_peaks
        idx, _ = find_peaks(g, prominence=rel_prom * g.max(), distance=dist)
    except Exception:
        idx = np.array([int(i0 + np.argmax(g[i0:i1 + 1]))])
    idx = sorted(p for p in idx if i0 <= p <= i1)          # ascending xf (desc f)
    if not idx:
        idx = [int(i0 + np.argmax(g[i0:i1 + 1]))]

    # territory boundaries: clip ends + γ-minimum between consecutive peaks
    bnds = [i0]
    for a, b in zip(idx[:-1], idx[1:]):
        bnds.append(a + int(np.argmin(g[a:b + 1])))
    bnds.append(i1)

    out = []
    for j, p in enumerate(idx):
        lo, hi = bnds[j], bnds[j + 1]
        R_m = float(_trapz(g[lo:hi + 1], xf[lo:hi + 1]))
        if R_pol_meas > 0 and (R_m / R_pol_meas) < min_area_frac:
            continue
        out.append(dict(f=float(f_grid[p]), tau=float(1.0 / (2 * np.pi * f_grid[p])),
                        gamma=float(g[p]), R=R_m))
    out.sort(key=lambda d: d["f"], reverse=True)           # high-f first
    return out


def drt_lambda_scan(f, Z, lambdas=None):
    """The DRT of one spectrum at each λ of a list: [(λ, reconstruction RMSD,
    drt_dict), ...] sorted by λ ascending. Made with the code of this run
    (see solver()): with pyDRTtools every curve is a pyDRTtools fit at that
    fixed λ, so the sweep describes the inversion the results come from. A λ
    the code cannot fit has drt_dict None (it is never filled in with the
    other code)."""
    if lambdas is None:
        lambdas = _lambda_grid()
    res = []
    use_pydrt = solver() == "pydrttools"
    if use_pydrt:
        import edra_pydrt
    for lam in sorted(lambdas):
        if use_pydrt:
            d = edra_pydrt.compute_drt(f, Z, cv_method="custom", reg_param=float(lam))
        else:
            d = _compute_drt_builtin(f, Z, lambda_reg=lam)
        res.append((float(lam), d["rmsd"] if d else np.nan, d))
    return res


def _lambda_grid():
    """Default λ candidate grid (2 points/decade, 1e-5 .. 1e-1)."""
    if DRT_LAMBDA_GRID is not None:
        return np.asarray(sorted(DRT_LAMBDA_GRID), float)
    return np.logspace(-5, -1, 9)


def _knee_lambda(scan, tol=DRT_LAMBDA_KNEE_TOL):
    """Pick the knee λ: the LARGEST λ whose reconstruction RMSD is still within
    (1+tol) of the best (smallest) RMSD in the sweep. This is the most-smoothed
    solution that hasn't yet started to fit worse — the discrepancy-plateau
    criterion behind the paper's Fig. 6d. Returns (λ*, rmsd*)."""
    lams = np.array([s[0] for s in scan], float)
    rms = np.array([s[1] for s in scan], float)
    ok = np.isfinite(rms)
    if not ok.any():
        return DRT_LAMBDA, np.nan
    lams, rms = lams[ok], rms[ok]
    floor = np.nanmin(rms)
    within = rms <= floor * (1.0 + tol)
    lam_star = float(lams[within].max())          # largest λ on the plateau
    rms_star = float(rms[np.argmin(np.abs(lams - lam_star))])
    return lam_star, rms_star


# ════════════════════════════════════════════════════════════════════
#  2.  Multi-arc R‖CPE equivalent-circuit model
# ════════════════════════════════════════════════════════════════════
def rq_impedance(params, w, n_arcs):
    """Z = R_s + jωL + Σ_m R_m / (1 + R_m Q_m (jω)^n_m)."""
    Rs = params[0]
    L = params[1]
    Z = Rs + 1j * w * L
    jw = 1j * w
    for m in range(n_arcs):
        R = params[2 + 3 * m]
        Q = params[3 + 3 * m]
        n = params[4 + 3 * m]
        Z = Z + R / (1.0 + R * Q * jw ** n)
    return Z


def _arc_capacitance(R, Q, n):
    """ω_max effective capacitance of a single R‖CPE arc: C = Q^(1/n) R^((1-n)/n)."""
    if R <= 0 or Q <= 0 or n <= 0:
        return np.nan
    return Q ** (1.0 / n) * R ** ((1.0 - n) / n)


def _arc_charf(R, Q, n):
    """Characteristic frequency of an R‖CPE arc: f = 1/(2π (R Q)^(1/n))."""
    if R <= 0 or Q <= 0 or n <= 0:
        return np.nan
    tau = (R * Q) ** (1.0 / n)
    return 1.0 / (2.0 * np.pi * tau)


def _hfr_and_L(f, Z):
    """Estimate the high-frequency resistance (real-axis intercept where the
    inductive tail crosses Im=0) and the series inductance from the highest-f
    inductive points."""
    order = np.argsort(f)[::-1]                 # high -> low frequency
    fo, Zo = f[order], Z[order]
    w = 2 * np.pi * fo
    im = Zo.imag                                 # >0 inductive, <0 capacitive
    # HFR: first high->low crossing from inductive(+) to capacitive(-).
    # Fallback when no crossing exists (a purely capacitive spectrum): the point
    # closest to the real axis, searched ONLY in the high-frequency half.  A
    # closed arc also approaches the real axis at its LOW-frequency end, where
    # Re(Z) = R_s + R_pol; picking that point would mistake the low-frequency
    # intercept for the series resistance.
    half = max(2, len(im) // 2)
    hfr = float(Zo.real[:half][np.argmin(np.abs(im[:half]))])
    sign = np.sign(im)
    cross = np.where(np.diff(sign) < 0)[0]
    if cross.size:
        i = cross[0]
        # linear interpolate the real part at im=0
        x0, x1 = im[i], im[i + 1]
        if x0 != x1:
            t = x0 / (x0 - x1)
            hfr = float(Zo.real[i] + t * (Zo.real[i + 1] - Zo.real[i]))
    # inductance from the topmost inductive points: Im ≈ ωL
    ind = im > 0
    if ind.sum() >= 2:
        L = float(np.clip(np.median(im[ind][:5] / w[ind][:5]), 0, None))
    else:
        L = 1e-7
    return hfr, L


@fit_cache.cached("eis_drt.fit_multi_rq")
def fit_multi_rq(f, Z, n_arcs, drt_result=None, fchar_override=None,
                 include_L=None):
    """Fit the multi-R‖CPE ECM. Each arc is parametrised by (R_m, f_char_m, n_m)
    with f_char_m BOUNDED to a window around either a user-supplied frequency
    (fchar_override) or the DRT-identified frequency. R_s is pinned near the
    high-frequency intercept. A series inductance jωL is included only when
    include_L is True; when False the L term is dropped and inductive points
    (Im > 0) are removed from the fit set (a no-L model cannot represent them)."""
    try:
        from scipy.optimize import least_squares
    except Exception:
        return None
    has_L = _should_include_L(f, Z) if include_L is None else bool(include_L)
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    keep = np.isfinite(f) & np.isfinite(Z)
    f, Z = f[keep], Z[keep]
    # Point selection depends on whether a series inductance is in the model.
    #
    #   has_L = True : the high-frequency branch IS the model's job (Im = wL is
    #       an excellent description of it — a lead inductance of ~1 uH fits the
    #       measured tail with R^2 > 0.999), so it is KEPT.  Only a low-frequency
    #       pseudo-inductive run is dropped: that is a slow surface relaxation,
    #       which a series L cannot represent and which would drag Rs and L.
    #   has_L = False: a purely capacitive model cannot follow any inductive
    #       point, so the trailing high-frequency run is dropped as well.
    #
    # In both cases only CONTIGUOUS runs at the spectrum ends are removed; an
    # isolated Im>0 point mid-arc is noise, left to the outlier filter.  Blanket
    # `Im<=0` masking would silently delete low-frequency arc points.
    keep = np.ones(f.size, bool)
    f_all, Z_all = f.copy(), Z.copy()      # keep the un-masked spectrum for Rs0/L0
    lf_run = _lf_inductive_run(f, Z)
    if lf_run.any() and (f.size - int(lf_run.sum())) >= 8:
        keep &= ~lf_run
    if not has_L:
        hf = ~_ecm_fit_mask(f, Z, force=True)      # contiguous HF inductive run
        if hf.any() and (int((keep & ~hf).sum())) >= 8:
            keep &= ~hf
    if int(keep.sum()) >= 8 and int(keep.sum()) < f.size:
        f, Z = f[keep], Z[keep]
    if not has_L:
        cap = Z.imag <= 0                          # any stray survivor
        if int(cap.sum()) >= max(8, int(0.6 * Z.size)):
            f, Z = f[cap], Z[cap]
    if fchar_override is not None:
        n_arcs = len(fchar_override)
    lead = 2 if has_L else 1          # leading params before the arc triplets
    if f.size < 2 * (lead + 3 * n_arcs):
        n_arcs = max(1, min(n_arcs, (f.size // 6)))
    w = 2.0 * np.pi * f
    absZ = np.abs(Z)
    f_min, f_max = f.min(), f.max()
    lf_min, lf_max = np.log10(f_min), np.log10(f_max)

    # Rs0/L0 MUST be estimated on the un-masked spectrum.  The high-frequency
    # inductive branch is what makes the Im=0 crossing measurable; once it has
    # been masked out of the fit there is no crossing left, and the fallback
    # (the point closest to the real axis) can land on the LOW-frequency end of
    # a closed arc.  That returns Rs0 ~ R_s + R_pol, which then rails R_s to its
    # lower bound and leaves Rpol0 ~ 0, so every arc is seeded at the same tiny
    # Rshare and the whole ECM collapses onto a stub.
    Rs0, L0 = _hfr_and_L(f_all, Z_all)
    Rs0 = max(Rs0, 1e-4)
    Rpol0 = max(float(Z.real.max() - Rs0), 1e-3)

    # characteristic-frequency seeds: user override > DRT peaks; pad with
    # spread frequencies if a loop's DRT yields fewer peaks than n_arcs (so the
    # seed list is always exactly n_arcs long and never runs short).
    seeded = []                                   # list of (f_char, from_data)
    if fchar_override is not None:
        for x in sorted((float(v) for v in fchar_override), reverse=True):
            seeded.append((x, True))
    elif drt_result and drt_result.get("peaks"):
        by_area = sorted(drt_result["peaks"], key=lambda p: p["R"], reverse=True)
        for fc in sorted((p["f"] for p in by_area[:n_arcs]), reverse=True):
            seeded.append((fc, True))
    if len(seeded) < n_arcs:                       # pad the remaining arcs
        fill = list(np.logspace(np.log10(f_max / 2), np.log10(f_min * 2),
                                max(n_arcs, 1)))
        fi = 0
        while len(seeded) < n_arcs and fi < len(fill):
            seeded.append((fill[fi], False)); fi += 1
    seeded = sorted(seeded[:n_arcs], key=lambda t: t[0], reverse=True)
    fchars = [float(np.clip(fc, f_min, f_max)) for fc, _ in seeded]
    is_seeded = [s for _, s in seeded]

    def unpack(p):
        Rs = p[0]; L = p[1] if has_L else 0.0
        arcs = []
        for m in range(n_arcs):
            R = p[lead + 3 * m]
            fc = 10.0 ** p[lead + 1 + 3 * m]
            n = p[lead + 2 + 3 * m]
            tau = 1.0 / (2 * np.pi * fc)
            Q = (tau ** n) / max(R, 1e-9)
            arcs.append((R, Q, n, fc))
        return Rs, L, arcs

    def model(p):
        Rs, L, arcs = unpack(p)
        Zm = np.full(w.shape, complex(Rs), dtype=complex)
        if has_L:
            Zm = Zm + 1j * w * L
        jw = 1j * w
        for (R, Q, n, fc) in arcs:
            Zm = Zm + R / (1.0 + R * Q * jw ** n)
        return Zm

    def resid(p):
        r = (model(p) - Z) / absZ
        return np.concatenate([r.real, r.imag])

    # initial guess + bounds.  Each arc's characteristic frequency is bounded
    # to a window around its DRT-identified frequency (the DRT locates the
    # processes; the ECM only refines each arc within its band). This prevents
    # arcs collapsing onto one process or railing to the frequency limits.
    W = ECM_FCHAR_WINDOW_DEC
    # Series inductance: seed from the measured HF branch and allow a decade
    # either side.  A zero lower bound plus a 10*L0 upper bound lets L collapse
    # to 0 whenever the seed is poor; cell + lead inductance is physically of
    # order 0.1-10 uH, so bound it there instead of at zero.
    L_seed = max(float(L0), 1e-9) if np.isfinite(L0) else 1e-6
    p0 = [Rs0] + ([L_seed] if has_L else [])
    # Rs is the real-axis intercept where the inductive tail crosses Im=0; when a
    # genuine inductive branch is present that crossing is measured directly and
    # is one of the best-determined quantities in the spectrum, so keep Rs close
    # to it.  Without such a branch the intercept is extrapolated and needs slack.
    # Rs is the real-axis intercept where the inductive tail crosses Im=0.  When
    # the (un-masked) spectrum actually contains that inductive branch, the
    # crossing is measured directly and is one of the best-determined quantities
    # in the spectrum, so keep Rs close to it — whether or not the L term is in
    # the model.  Without such a branch the intercept is extrapolated: give slack.
    has_ind = bool((Z_all.imag > 0).any())
    rs_lo, rs_hi = ((0.92, 1.06) if has_ind else (0.5, 1.15))
    lo = [rs_lo * Rs0] + ([0.05 * L_seed] if has_L else [])
    hi = [rs_hi * Rs0] + ([20.0 * L_seed] if has_L else [])
    Rshare = Rpol0 / n_arcs
    for m in range(n_arcs):
        lfc = np.log10(fchars[m])
        wm = W if is_seeded[m] else (lf_max - lf_min)   # padded arcs roam freely
        p0 += [Rshare, lfc, 0.80]
        lo += [1e-6, max(lf_min, lfc - wm), 0.40]
        hi += [10 * Rpol0, min(lf_max, lfc + wm), 1.0]
    x_scale = [max(abs(v), 1e-6) for v in p0]

    best = None
    rng = np.random.default_rng(0)
    seeds = [p0]
    for _ in range(4):
        pert = np.array(p0, float)
        # perturb only R and n (keep seeded f_char), then clip
        for m in range(n_arcs):
            pert[lead + 3 * m] *= (1 + 0.4 * rng.standard_normal())
            pert[lead + 2 + 3 * m] += 0.1 * rng.standard_normal()
        pert = np.clip(pert, lo, hi)
        seeds.append(list(pert))
    for s in seeds:
        try:
            r = least_squares(resid, s, bounds=(lo, hi), x_scale=x_scale,
                              method="trf", max_nfev=20000)
        except Exception:
            continue
        rss = float(np.sum(resid(r.x) ** 2))
        if best is None or rss < best[0]:
            best = (rss, r)
    if best is None:
        return None
    rss, r = best
    Rs, L, arc_tuples = unpack(r.x)
    rmse = float(np.sqrt(rss / (2 * f.size)))

    arcs = []
    for (R, Q, n, fc) in arc_tuples:
        arcs.append(dict(R=float(R), Q=float(Q), n=float(n),
                         C=_arc_capacitance(R, Q, n), f=float(fc)))
    arcs.sort(key=lambda d: (d["f"] if np.isfinite(d["f"]) else -1), reverse=True)

    return dict(params=r.x, n_arcs=n_arcs, R_s=float(Rs), L=float(L),
                arcs=arcs, R_pol=float(sum(a["R"] for a in arcs)),
                rmse=rmse, success=bool(r.success))


def _auto_n_arcs(drt_result):
    """Number of arcs in 'auto' mode = the number of DRT peaks the figure
    labels (capped at ECM_MAX_ARCS), so the arc count and the labelled peak
    count can never disagree. No separate frequency-band filter."""
    if not drt_result or not drt_result.get("peaks"):
        return 2
    return int(max(1, min(ECM_MAX_ARCS, len(drt_result["peaks"]))))


# ════════════════════════════════════════════════════════════════════
#  3.  Per-loop analysis
# ════════════════════════════════════════════════════════════════════
def _lambda_text():
    """How lambda is chosen under the pyDRTtools backend, in a few words."""
    cv = str(_cfg_get("EIS_DRT_PYDRT_CV", "GCV"))
    if cv.lower() == "custom":
        return f"λ = {float(_cfg_get('EIS_DRT_PYDRT_REG_PARAM', 1e-3)):g} (fixed)"
    exact = str(_cfg_get("EIS_DRT_PYDRT_LAMBDA_SEARCH", "pydrttools")).lower() == "exact"
    return f"λ via {cv}" + (", exact search" if exact else "")


def lambda_stalled(drt_list):
    """(n_stalled, n_fitted, start): the spectra whose cross-validated lambda is
    still the value the search started from. pyDRTtools minimises the CV score
    with an absolute tolerance, so on a small, flat score (impedances of a few
    ohm) its optimiser returns the starting value: lambda was not selected."""
    n = k = 0
    start = None
    for d in drt_list or []:
        if not isinstance(d, dict) or d.get("lambda_start") is None:
            continue
        lam = d.get("lambda_reg")
        try:
            lam = float(lam)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(lam) or lam <= 0:
            continue
        n += 1
        start = float(d["lambda_start"])
        if abs(np.log(lam / start)) < 0.05:
            k += 1
    return k, n, start


def lambda_stall_note(drt_list):
    """A sentence about lambda_stalled(), or '' when there is nothing to say."""
    if solver() != "pydrttools":
        return ""
    if str(_cfg_get("EIS_DRT_PYDRT_LAMBDA_SEARCH", "pydrttools")).lower() == "exact":
        return ""
    k, n, start = lambda_stalled(drt_list)
    if not k:
        return ""
    cv = _cfg_get("EIS_DRT_PYDRT_CV", "GCV")
    return (f"{cv}: λ is still the starting value {start:g} for {k} of {n} spectra "
            f"(the optimiser of pyDRTtools stops early when the score is small and flat), "
            f"so for these λ is in effect fixed. "
            f"EIS_DRT_PYDRT_LAMBDA_SEARCH: exact searches the whole range instead.")


def analyse_loops(R, cfg):
    """Run DRT + multi-RQ ECM on every GEIS loop. Returns (df, drt_list)."""
    loops = R.get("geis_loops") or []
    if not loops:
        return pd.DataFrame(), []

    cp_all = R.get("cp_all")
    t0 = cp_all["datetime"].min() if (cp_all is not None and not cp_all.empty) \
        else loops[0]["datetime"].iloc[0]

    n_arcs_cfg = ECM_N_ARCS
    fchar_override = ECM_FCHAR_HZ
    arc_msg = (f"arcs fixed at {list(fchar_override)} Hz"
               if fchar_override is not None else f"arcs = {n_arcs_cfg}")
    if solver() == "pydrttools":
        print(f"   DRT engine = pyDRTtools ({_lambda_text()}); ECM {arc_msg}")
    elif DRT_LAMBDA_AUTO:
        print(f"   DRT λ = auto (knee, tol {DRT_LAMBDA_KNEE_TOL:g}); ECM {arc_msg}")
    else:
        print(f"   DRT λ = {DRT_LAMBDA:g}; ECM {arc_msg}")
    if ECM_ARCS_PER_LOOP:
        print(f"   ECM per-loop arc overrides (loop:arcs) = {ECM_ARCS_PER_LOOP}")

    rows, drt_list, scans, lambdas_used = [], [], [], []
    for i, df_e in enumerate(loops):
        f, Z = _complex_from_eclab(df_e)
        f, Z = _apply_fmax(f, Z)            # measurement-edge artifact trim
        # --- DRT, optionally with per-loop knee-λ selection ---
        scan = None
        if f is None:
            drt = None; lam_used = np.nan
        elif DRT_LAMBDA_AUTO and solver() == "builtin":
            scan = drt_lambda_scan(f, Z)
            lam_used, _ = _knee_lambda(scan)
            drt = next((d for (lm, _, d) in scan if lm == lam_used and d), None)
            if drt is None:
                drt = compute_drt(f, Z, lambda_reg=lam_used)
        else:
            drt = compute_drt(f, Z)
            lam_used = (drt.get("lambda_reg", DRT_LAMBDA)
                        if isinstance(drt, dict) else DRT_LAMBDA)
        drt_list.append(drt)
        scans.append(scan)
        lambdas_used.append(lam_used)

        if fchar_override is not None and (i + 1) not in ECM_ARCS_PER_LOOP:
            n_arcs = len(fchar_override)
            loop_fchar = fchar_override
        elif (i + 1) in ECM_ARCS_PER_LOOP:
            n_arcs = ECM_ARCS_PER_LOOP[i + 1]     # per-loop override wins
            loop_fchar = None                     # seed from DRT peaks; extras roam
            if f is not None:
                print(f"      loop {i + 1}: ECM arc count forced to {n_arcs}")
        elif isinstance(n_arcs_cfg, str) and n_arcs_cfg.lower() == "auto":
            n_arcs = _auto_n_arcs(drt)
            loop_fchar = None
        else:
            n_arcs = int(n_arcs_cfg)
            loop_fchar = None
        ecm = fit_multi_rq(f, Z, n_arcs, drt, loop_fchar) if f is not None else None

        try:
            t_h = (df_e["datetime"].iloc[0] - t0).total_seconds() / 3600.0
        except Exception:
            t_h = float(i)

        row = {"loop": i + 1, "elapsed_h": t_h,
               "lambda": lam_used,
               "n_peaks": (len(drt["peaks"]) if drt else 0),
               "R_pol_DRT": (drt["R_pol"] if drt else np.nan),
               "R_inf_DRT": (drt["R_inf"] if drt else np.nan),
               "drt_rmsd_pct": (drt["rmsd"] * 100 if drt else np.nan)}
        if ecm:
            row["n_arcs"] = ecm["n_arcs"]
            row["R_s"] = ecm["R_s"]
            row["L_H"] = ecm["L"]
            row["R_pol_ECM"] = ecm["R_pol"]
            row["ecm_rmse_pct"] = ecm["rmse"] * 100
            for k, a in enumerate(ecm["arcs"], start=1):
                row[f"R{k}"] = a["R"]; row[f"Q{k}"] = a["Q"]; row[f"n{k}"] = a["n"]
                row[f"C{k}_F"] = a["C"]; row[f"fchar{k}_Hz"] = a["f"]
        else:
            row["n_arcs"] = 0
        rows.append(row)

    note = lambda_stall_note(drt_list)
    if note:
        print(f"   [note] {note}")
    return pd.DataFrame(rows), drt_list, scans, lambdas_used


# ════════════════════════════════════════════════════════════════════
#  4.  Figures
# ════════════════════════════════════════════════════════════════════
def _fmt(ax):
    ax.grid(True, alpha=0.25, lw=0.6)


def _n_arcs_in_df(df, cap=12):
    n = 0
    for k in range(1, cap + 1):
        if f"R{k}" in df.columns and df[f"R{k}"].notna().any():
            n = k
    return n


def _fig_loop(row, df_e, drt, hold_df=None, band=None):
    """The figure of one spectrum, the only one there is and the same for every
    procedure (edra_spectrum_figure): Nyquist with the fit and one semicircle
    per circuit element, the DRT with its frequency windows and fit error, and
    the residual of the circuit fit against frequency, in the style of
    601_ECM_fit_selected. If it cannot be drawn the log says why and the run
    goes on; no figure in another style takes its place."""
    try:
        import edra_spectrum_figure
        return edra_spectrum_figure.figure(row, df_e, drt, hold_df=hold_df, band=band)
    except Exception as ex:
        n = row.get("loop", np.nan)
        which = f"{int(n)}" if n is not None and np.isfinite(n) else "?"
        print(f"   [warn] figure of spectrum {which} was not drawn: {type(ex).__name__}: {ex}")
        return None


def _fig_waterfall(df, drt_list):
    """γ(f) for all loops coloured by elapsed time (paper Fig. 8a style)."""
    valid = [(i, d) for i, d in enumerate(drt_list) if d is not None]
    if not valid:
        return None
    hours = df["elapsed_h"].to_numpy()
    norm = Normalize(vmin=np.nanmin(hours), vmax=np.nanmax(hours) + 1e-9)
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for i, d in valid:
        ax.semilogx(d["f"], d["gamma"], "-", lw=1.4,
                    color=cmap(norm(df["elapsed_h"].iloc[i])), alpha=0.85)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"$\gamma(\ln\tau)$  (Ω)")
    ax.set_title("DRT vs elapsed time — watch the low-frequency arc develop")
    _fmt(ax)
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label("Elapsed time (h)")
    fig.tight_layout()
    return fig


def _fig_multiarc(df):
    """Per-arc R and C trends over time (paper Fig. 5c style)."""
    if df.empty:
        return None
    x = df["elapsed_h"].to_numpy()
    n_show = _n_arcs_in_df(df)
    if n_show == 0:
        return None

    fig, (axR, axC) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True)
    if "R_s" in df:
        axR.plot(x, df["R_s"], "o-", c="0.25", ms=4, lw=1.3, label="$R_s$ (series)")
    for k in range(1, n_show + 1):
        col = _ARC_COLORS[(k - 1) % len(_ARC_COLORS)]
        fc = df[f"fchar{k}_Hz"].median() if f"fchar{k}_Hz" in df else np.nan
        lbl = f"$R_{k}$" + (f" (~{fc:.3g} Hz)" if np.isfinite(fc) else "")
        axR.plot(x, df[f"R{k}"], "s-", c=col, ms=4, lw=1.3, label=lbl)
    axR.set_ylabel("Resistance (Ω)")
    axR.set_title("Multi-arc ECM parameters over time")
    axR.legend(fontsize=8, loc="best"); _fmt(axR)

    for k in range(1, n_show + 1):
        col = _ARC_COLORS[(k - 1) % len(_ARC_COLORS)]
        if f"C{k}_F" in df:
            axC.semilogy(x, df[f"C{k}_F"] * 1e3, "^-", c=col, ms=4, lw=1.3,
                         label=f"$C_{k}$")
    axC.set_ylabel("Arc capacitance (mF, log)")
    axC.set_xlabel("Elapsed time (h)")
    axC.legend(fontsize=8, loc="best"); _fmt(axC)
    fig.tight_layout()
    return fig


def _fig_lambda_loop(scan, lam_star, loop_no, t_h, how="knee λ", used=None):
    """λ sweep of one spectrum: γ(f) for each λ (left) and the reconstruction
    RMSD and peak count against λ (right), with the λ of the results marked.
    `how` says in a few words how that λ was chosen; `used` is the DRT of the
    results themselves, drawn when its λ is not one of the sweep."""
    if not scan or not any(d is not None for _, _, d in scan):
        return None
    fig, (axg, axr) = plt.subplots(1, 2, figsize=(12, 4.6))
    cmap = plt.get_cmap("plasma")
    n = len(scan)
    on_grid = False
    for j, (lam, rmsd, d) in enumerate(scan):
        if d is None:
            continue
        is_star = np.isfinite(lam_star) and abs(np.log(lam / lam_star)) < 1e-6
        on_grid = on_grid or is_star
        axg.semilogx(d["f"], d["gamma"], lw=2.4 if is_star else 1.2,
                     color=cmap(j / max(1, n - 1)), alpha=1.0 if is_star else 0.7,
                     label=(f"λ={lam:.3g}" + (" (used)" if is_star else "")))
    if used is not None and not on_grid and np.isfinite(lam_star):
        axg.semilogx(used["f"], used["gamma"], lw=2.4, color="k", label=f"λ={lam_star:.3g} (used)")
    code = "pyDRTtools" if solver() == "pydrttools" else "built-in solver"
    axg.set_xlabel("Frequency (Hz)"); axg.set_ylabel(r"$\gamma(\ln\tau)$ (Ω)")
    axg.set_title(f"Spectrum {loop_no}: DRT against λ, {code}  (t = {t_h:.1f} h)")
    axg.legend(fontsize=7, ncol=2); _fmt(axg)

    lams = np.array([s[0] for s in scan if s[2] is not None])
    rmsds = np.array([s[1] * 100 for s in scan if s[2] is not None])
    npks = np.array([len(s[2]["peaks"]) for s in scan if s[2] is not None])
    axr.semilogx(lams, rmsds, "o-", c=C["CO"], zorder=2, label="RMSD")
    axr.set_xlabel("λ"); axr.set_ylabel("DRT reconstruction RMSD (%)", color=C["CO"])
    axr.tick_params(axis="y", labelcolor=C["CO"])
    # peak count on a twin axis — the real discriminator when RMSD is flat
    axp = axr.twinx()
    axp.step(lams, npks, where="mid", c="0.45", lw=1.4, ls="--", zorder=1)
    axp.plot(lams, npks, "s", c="0.45", ms=4, zorder=1)
    axp.set_ylabel("# DRT peaks", color="0.45")
    axp.tick_params(axis="y", labelcolor="0.45")
    axp.set_ylim(0, max(npks.max() + 1, 2))
    axp.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    if np.isfinite(lam_star):
        if used is not None and np.isfinite(used.get("rmsd", np.nan)):
            rs = 100 * float(used["rmsd"])
        else:
            rs = rmsds[np.argmin(np.abs(np.log(lams / lam_star)))]
        axr.axvline(lam_star, ls="--", c=C["H2"], lw=1.4, zorder=3)
        axr.plot([lam_star], [rs], "*", ms=16, c=C["H2"], zorder=4,
                 label=f"{how} = {lam_star:.3g}")
        if how.startswith("knee"):
            floor = np.nanmin(rmsds)
            axr.axhspan(floor, floor * (1 + DRT_LAMBDA_KNEE_TOL),
                        color="0.85", alpha=0.6, lw=0, zorder=0)
        axr.legend(fontsize=8, loc="upper left")
    axr.set_title("Fit residual and number of peaks against λ")
    _fmt(axr)
    fig.tight_layout()
    return fig


def _fig_lambda_scan(df, drt_list, loops):
    """λ sweep of the last spectrum that has a DRT, made with the code of the
    results. The λ marked is the one those results used: under pyDRTtools the
    value its own selection (EIS_DRT_PYDRT_CV) gave for this spectrum, under
    the built-in solver the knee of the sweep or the fixed EIS_DRT_LAMBDA."""
    idx = next((i for i in range(len(loops) - 1, -1, -1)
                if drt_list[i] is not None), None)
    if idx is None:
        return None
    f, Z = _complex_from_eclab(loops[idx])
    f, Z = _apply_fmax(f, Z)
    scan = drt_lambda_scan(f, Z)
    used = None
    if solver() == "pydrttools":
        used = drt_list[idx]
        try:
            lam_star = float(np.ravel(used.get("lambda_reg"))[0])
        except Exception:
            lam_star = np.nan
        cv = str(_cfg_get("EIS_DRT_PYDRT_CV", "GCV"))
        how = "λ fixed" if cv.lower() == "custom" else f"λ chosen by {cv}"
    elif DRT_LAMBDA_AUTO:
        lam_star, _ = _knee_lambda(scan)
        how = "knee λ"
    else:
        lam_star, how = float(DRT_LAMBDA), "λ fixed"
    return _fig_lambda_loop(scan, lam_star, idx + 1,
                            float(df["elapsed_h"].iloc[idx]), how=how, used=used)


def _fig_param_trend(df, col, title, ylabel, color, logy=False):
    if col not in df or not df[col].notna().any():
        return None
    x = df["elapsed_h"].to_numpy()
    y = df[col].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    if logy:
        ax.semilogy(x, y, "o-", c=color, ms=5, lw=1.5)
    else:
        ax.plot(x, y, "o-", c=color, ms=5, lw=1.5)
    ax.set_xlabel("Elapsed time (h)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _fmt(ax)
    fig.tight_layout()
    return fig


def write_drt_spectra(R, cfg, path):
    """Write the computed DRT spectra, gamma(ln tau) vs frequency, to disk so the
    curves can be replotted and explored outside this toolkit.

    Produces three files from one call, all sharing the stem of `path`:

      <stem>.txt       human-readable, one block per analysed loop, each block
                       headed with the loop number, elapsed time, lambda,
                       R_inf/R_pol and the measured frequency band.  Preceded by
                       an index table mapping loop number -> elapsed time.
      <stem>.csv       WIDE form for plotting: one freq_Hz column plus one
                       gamma_loopNN column per loop, all on a common grid.
                       Drop it straight into Origin/Excel and plot columns.
      <stem>_long.csv  TIDY form for analysis: one row per (loop, frequency)
                       with loop, elapsed_h, freq_Hz, tau_s, gamma_Ohm, in_band.
                       This is the one to read with pandas and group by loop.

    gamma has units of ohm: integrating gamma d(ln tau) across a peak gives that
    process's resistance.  in_band=0 marks grid points outside the measured
    frequency range, i.e. where the DRT is extrapolating rather than resolving
    anything -- do not read peaks there.

    If Bayesian credible bands have been computed and stored on
    ``R["eis_cred_bands"]`` (a list aligned with the DRT list, entries being the
    dicts returned by edra_pydrt.bayesian_band, or None), three further columns
    appear in the long CSV and in the text blocks: gamma_lo and gamma_hi (the
    99 % credible interval) and gamma_mean (the posterior mean, as against
    gamma_Ohm which is the MAP/ridge estimate).  Bands are interpolated onto each
    loop's own DRT grid in log-frequency so a band and its curve always share an
    x-axis; loops with no band get NaN rather than being dropped.  A peak whose
    gamma_lo does not lift clear of the neighbouring baseline is not resolved by
    the data, however clean it looks in the MAP curve.

    Returns (txt_path, wide_csv_path, long_csv_path); entries are None if that
    file could not be written.
    """
    drt_list = R.get("eis_drt_list") or []
    df = R.get("eis_drt_df")
    if not drt_list or df is None or getattr(df, "empty", True):
        return (None, None, None)
    bands = R.get("eis_cred_bands")
    has_bands = bool(bands) and any(b is not None for b in bands)

    def _band_on(i, f_target):
        """Credible band for loop index i, resampled onto f_target (log-f).
        Returns (lo, hi, mean) arrays of NaN when no band exists."""
        nan = np.full(np.shape(f_target), np.nan, float)
        if not has_bands or i >= len(bands) or bands[i] is None:
            return nan, nan, nan
        b = bands[i]
        try:
            fb = np.asarray(b["f"], float)
            si = np.argsort(fb)
            lg, lgb = np.log10(f_target), np.log10(fb[si])
            out = []
            for key in ("lo", "hi", "gamma_mean"):
                v = np.asarray(b[key], float)[si]
                out.append(np.interp(lg, lgb, v, left=np.nan, right=np.nan))
            return tuple(out)
        except Exception:
            return nan, nan, nan

    lines = []
    lines.append("=" * 78)
    lines.append("  DRT SPECTRA  —  gamma(ln tau) vs frequency, one block per loop")
    lines.append("=" * 78)
    lines.append("  gamma has units of ohm; integrating gamma d(ln tau) over a peak")
    lines.append("  gives that process's resistance.  in_band=0 marks grid points")
    lines.append("  outside the measured frequency range (DRT extrapolation).")
    if has_bands:
        n_b = sum(1 for b in bands if b is not None)
        lines.append(f"  Bayesian credible bands present for {n_b}/{len(drt_list)} "
                     f"loop(s): gamma_lo/gamma_hi bound the 99 % interval and")
        lines.append("  gamma_mean is the posterior mean (gamma_Ohm is the MAP estimate).")
        lines.append("  A peak whose gamma_lo does not rise clear of the local baseline")
        lines.append("  is not resolved by the data, however smooth the MAP curve looks.")
    lines.append("")
    # Index table first: makes the file navigable, and is the loop -> time key
    # the wide CSV's column names deliberately do not carry.
    lines.append("  INDEX")
    lines.append(f"   {'loop':>6} {'t_h':>10} {'lambda':>12} {'R_pol_Ohm':>12} "
                 f"{'rmsd_%':>9} {'n_grid':>7}")
    for i, d in enumerate(drt_list):
        if d is None:
            continue
        sub = df.loc[df["loop"] == i + 1]
        t_h = float(sub["elapsed_h"].iloc[0]) if len(sub) else float("nan")
        lines.append(f"   {i + 1:6d} {t_h:10.3f} "
                     f"{_scalar_or_nan(d.get('lambda_reg')):12.4g} "
                     f"{_scalar_or_nan(d.get('R_pol')):12.5g} "
                     f"{_scalar_or_nan(d.get('rmsd')) * 100:9.3f} "
                     f"{len(d['f']):7d}")
    lines.append("")
    # lambda spread across the series.  Under the pyDRTtools backend with a CV
    # method, lambda is re-selected for EVERY spectrum, so peak heights can move
    # because the regularisation moved rather than because the cell did.  For a
    # published evolution figure, take the median below, set
    # EIS_DRT_PYDRT_CV = "custom" and EIS_DRT_PYDRT_REG_PARAM to it, and re-run.
    _lams = np.array([_scalar_or_nan(d.get("lambda_reg")) for d in drt_list
                      if d is not None], float)
    _lams = _lams[np.isfinite(_lams)]
    if _lams.size > 1:
        lines.append(f"  lambda across {_lams.size} loop(s): median "
                     f"{np.median(_lams):.4g}, range {_lams.min():.4g} .. "
                     f"{_lams.max():.4g}  (spread x{_lams.max() / max(_lams.min(), 1e-30):.1f})")
        lines.append("  For a fixed-lambda publication figure use the median above with")
        lines.append('  EIS_DRT_PYDRT_CV = "custom" / EIS_DRT_PYDRT_REG_PARAM.')
        lines.append("")
    for i, d in enumerate(drt_list):
        if d is None:
            continue
        sub = df.loc[df["loop"] == i + 1]
        t_h = float(sub["elapsed_h"].iloc[0]) if len(sub) else float("nan")
        f_lo, f_hi = d.get("f_meas", (np.nan, np.nan))
        lines.append("-" * 78)
        lines.append(f"LOOP {i + 1}   t = {t_h:.3f} h   lambda = "
                     f"{_scalar_or_nan(d.get('lambda_reg')):.6g}")
        lines.append(f"   R_inf = {_scalar_or_nan(d.get('R_inf')):.6g} ohm   "
                     f"R_pol = {_scalar_or_nan(d.get('R_pol')):.6g} ohm   "
                     f"DRT fit rmsd = {_scalar_or_nan(d.get('rmsd')) * 100:.3f} %")
        lines.append(f"   measured band: {f_lo:.6g} .. {f_hi:.6g} Hz   "
                     f"grid points: {len(d['f'])}")
        lo_a, hi_a, mn_a = _band_on(i, np.asarray(d["f"], float))
        if has_bands and np.isfinite(lo_a).any():
            lines.append(f"   {'freq_Hz':>14} {'tau_s':>14} {'gamma_Ohm':>14} "
                         f"{'gamma_lo':>14} {'gamma_hi':>14} {'gamma_mean':>14} "
                         f"{'in_band':>8}")
            for j, (fv, tv, gv) in enumerate(zip(d["f"], d["tau"], d["gamma"])):
                ib = 1 if (f_lo <= fv <= f_hi) else 0
                lines.append(f"   {fv:14.6g} {tv:14.6g} {gv:14.6g} "
                             f"{lo_a[j]:14.6g} {hi_a[j]:14.6g} {mn_a[j]:14.6g} "
                             f"{ib:8d}")
        else:
            lines.append(f"   {'freq_Hz':>14} {'tau_s':>14} {'gamma_Ohm':>14} {'in_band':>8}")
            for fv, tv, gv in zip(d["f"], d["tau"], d["gamma"]):
                ib = 1 if (f_lo <= fv <= f_hi) else 0
                lines.append(f"   {fv:14.6g} {tv:14.6g} {gv:14.6g} {ib:8d}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    # wide CSV companion: one frequency column + one gamma column per loop.
    # Each loop keeps its own tau grid, so we interpolate onto the first loop's
    # grid and say so, rather than pretending the grids coincide.  np.interp
    # requires ASCENDING x, and the DRT grid is stored descending in frequency,
    # so both the target and the source are sorted before interpolating.
    wide_path = long_path = None
    try:
        import pandas as _pd
        base = None
        cols = {}
        for i, d in enumerate(drt_list):
            if d is None:
                continue
            fi = np.asarray(d["f"], float)
            gi = np.asarray(d["gamma"], float)
            si = np.argsort(fi)                     # ascending frequency
            if base is None:
                base = fi[si]
                cols["freq_Hz"] = base
            cols[f"gamma_loop{i + 1:02d}"] = np.interp(
                np.log10(base), np.log10(fi[si]), gi[si],
                left=np.nan, right=np.nan)
        if base is not None:
            wide_path = os.path.splitext(path)[0] + ".csv"
            _pd.DataFrame(cols).to_csv(wide_path, index=False, float_format="%.6g")
    except Exception as ex:
        print(f"   [warn] DRT spectra wide CSV skipped: {ex}")

    # tidy/long CSV: one row per (loop, frequency), every loop on its OWN native
    # grid so nothing is interpolated at all.  This is the lossless export --
    # read it with pandas and df.groupby("loop") to get each curve back exactly
    # as computed.
    try:
        import pandas as _pd
        recs = []
        for i, d in enumerate(drt_list):
            if d is None:
                continue
            sub = df.loc[df["loop"] == i + 1]
            t_h = float(sub["elapsed_h"].iloc[0]) if len(sub) else float("nan")
            f_lo, f_hi = d.get("f_meas", (np.nan, np.nan))
            fi = np.asarray(d["f"], float)
            rec = {
                "loop": i + 1,
                "elapsed_h": t_h,
                "freq_Hz": fi,
                "tau_s": np.asarray(d["tau"], float),
                "gamma_Ohm": np.asarray(d["gamma"], float),
                "in_band": ((fi >= f_lo) & (fi <= f_hi)).astype(int),
            }
            if has_bands:
                lo_a, hi_a, mn_a = _band_on(i, fi)
                rec["gamma_lo"] = lo_a
                rec["gamma_hi"] = hi_a
                rec["gamma_mean"] = mn_a
            recs.append(_pd.DataFrame(rec))
        if recs:
            long_path = os.path.splitext(path)[0] + "_long.csv"
            _pd.concat(recs, ignore_index=True).to_csv(
                long_path, index=False, float_format="%.6g")
    except Exception as ex:
        print(f"   [warn] DRT spectra long CSV skipped: {ex}")
    return (path, wide_path, long_path)


def _scalar_or_nan(v):
    try:
        a = np.asarray(v, float).ravel()
        return float(a[0]) if a.size else float("nan")
    except Exception:
        return float("nan")


def make_drt_figures(R, cfg):
    df, drt_list, scans, lambdas_used = analyse_loops(R, cfg)
    R["eis_drt_df"] = df
    R["eis_drt_list"] = drt_list
    R["eis_drt_scans"] = scans
    if df.empty:
        return {}
    figs = {}
    loops = R.get("geis_loops") or []
    holds = R.get("geis_hold_dfs") or []
    cred = R.get("eis_cred_bands") or []                # credible bands, where they were computed
    for _, row in df.iterrows():
        idx = int(row["loop"]) - 1
        if 0 <= idx < len(loops):
            try:
                hd = holds[idx] if idx < len(holds) else None
                fg = _fig_loop(row, loops[idx], drt_list[idx], hold_df=hd,
                               band=cred[idx] if idx < len(cred) else None)
            except Exception as ex:
                print(f"   [warn] DRT per-loop figure (loop {idx+1}) failed: {ex}")
                fg = None
            if fg is not None:
                figs[f"651_EIS_DRT_loop{idx+1:02d}"] = fg
            # per-loop λ sweep figure (when a sweep was computed for this loop)
            if DRT_LAMBDA_PER_LOOP_FIG and idx < len(scans) and scans[idx]:
                try:
                    lf = _fig_lambda_loop(scans[idx], lambdas_used[idx],
                                          idx + 1, float(row["elapsed_h"]))
                    if lf is not None:
                        figs[f"904_EIS_lambda_loop{idx+1:02d}"] = lf
                except Exception as ex:
                    print(f"   [warn] λ figure (loop {idx+1}) failed: {ex}")
    wf = _fig_waterfall(df, drt_list)
    if wf is not None:
        figs["603_EIS_DRT_waterfall"] = wf
    mp = _fig_multiarc(df)
    if mp is not None:
        figs["604_EIS_ECM_multiarc_params"] = mp

    # one separate figure per resistance and per capacitance
    rs = _fig_param_trend(df, "R_s", "Series resistance $R_s$ over time",
                          "$R_s$ (Ω)", "0.25")
    if rs is not None:
        figs["652_ECM_Rs_trend"] = rs
    n_show = _n_arcs_in_df(df)
    for k in range(1, n_show + 1):
        col = _ARC_COLORS[(k - 1) % len(_ARC_COLORS)]
        fc = df[f"fchar{k}_Hz"].median() if f"fchar{k}_Hz" in df else np.nan
        tag = f" (~{fc:.3g} Hz)" if np.isfinite(fc) else ""
        rk = _fig_param_trend(df, f"R{k}", f"Arc {k} resistance $R_{k}${tag}",
                              f"$R_{k}$ (Ω)", col)
        if rk is not None:
            figs[f"652_ECM_R{k}_trend"] = rk
        if f"C{k}_F" in df and df[f"C{k}_F"].notna().any():
            dfc = df.copy()
            dfc[f"C{k}_mF"] = dfc[f"C{k}_F"] * 1e3
            ck = _fig_param_trend(dfc, f"C{k}_mF", f"Arc {k} capacitance $C_{k}${tag}",
                                  f"$C_{k}$ (mF)", col, logy=True)
            if ck is not None:
                figs[f"652_ECM_C{k}_trend"] = ck

    if DRT_LAMBDA_SCAN:
        ls = _fig_lambda_scan(df, drt_list, loops)
        if ls is not None:
            figs["901_EIS_DRT_lambda_scan"] = ls
    if solver() == "pydrttools":
        try:
            import edra_pydrt
            figs.update(edra_pydrt.make_pydrt_figures(R, cfg))
        except Exception as ex:
            print(f"   [warn] pyDRTtools extra figures failed: {ex}")
    return figs


# ════════════════════════════════════════════════════════════════════
#  5.  Text table
# ════════════════════════════════════════════════════════════════════
def write_drt_table(R, cfg, path):
    df = R.get("eis_drt_df")
    if df is None:
        df, _, _, _ = analyse_loops(R, cfg)
    lines = []
    lines.append("=" * 92)
    lines.append("  DRT + multi-arc ECM analysis (Ranz et al., J. Power Sources 2024)")
    lines.append("=" * 92)
    if solver() == "pydrttools":
        lines.append(f"  DRT: pyDRTtools ({_cfg_get('EIS_DRT_PYDRT_RBF', 'Gaussian')} RBF), "
                     f"{_lambda_text()}; "
                     f"inductance treatment: {_cfg_get('EIS_DRT_PYDRT_INDUCT', 'discard')}.")
        note = lambda_stall_note(R.get("eis_drt_list"))
        if note:
            import textwrap
            lines.extend(textwrap.wrap(note, 88, initial_indent="  NOTE ", subsequent_indent="       "))
    else:
        lam_note = ("auto per-loop (knee, tol "
                    f"{DRT_LAMBDA_KNEE_TOL:g})" if DRT_LAMBDA_AUTO else f"{DRT_LAMBDA:g}")
        lines.append(f"  DRT: built-in solver, Gaussian RBF, 1st-order Tikhonov, λ={lam_note}, "
                     "inductive points dropped.")
        if _BACKEND == "pydrttools":
            lines.append("  NOTE pyDRTtools was asked for (EIS_DRT_BACKEND) but could not be loaded.")
    ind_note = ("+ jωL (auto) " if ECM_INCLUDE_L == "auto"
                else ("+ jωL " if ECM_INCLUDE_L else "(no L; inductive pts dropped) "))
    lines.append(f"  ECM: R_s {ind_note}+ Σ R_m‖Q_m, arcs={ECM_N_ARCS} "
                 "(seeded from DRT peaks); C_m via ω_max form Q^(1/n)·R^((1-n)/n).")
    lines.append("  Arcs are labelled by characteristic frequency (high-f = arc 1); none is given")
    lines.append("  the name of a process.")
    lines.append("-" * 92)

    if df.empty:
        lines.append("  (no GEIS loops)")
        open(path, "w", encoding="utf-8").write("\n".join(lines))
        return

    hdr = (f"{'loop':>4} {'t/h':>6} {'lambda':>8} {'Rs/Ω':>7} {'Rpol/Ω':>7} "
           f"{'#pk':>3} {'arc':>3} {'R/Ω':>8} {'n':>5} {'C/mF':>9} "
           f"{'fchar/Hz':>10} {'DRT%':>5} {'ECM%':>5}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for _, r in df.iterrows():
        n_arcs = int(r.get("n_arcs", 0) or 0)
        base = (f"{int(r['loop']):>4} {r['elapsed_h']:>6.1f} "
                f"{r.get('lambda', np.nan):>8.1e} "
                f"{r.get('R_s', np.nan):>7.4f} {r.get('R_pol_ECM', np.nan):>7.4f} "
                f"{int(r.get('n_peaks', 0)):>3} ")
        if n_arcs == 0:
            lines.append(base + "  (fit failed)")
            continue
        for k in range(1, n_arcs + 1):
            C_mF = r.get(f"C{k}_F", np.nan)
            C_mF = C_mF * 1e3 if np.isfinite(C_mF) else np.nan
            arc_str = (f"{k:>3} {r.get(f'R{k}', np.nan):>8.4f} "
                       f"{r.get(f'n{k}', np.nan):>5.2f} {C_mF:>9.4f} "
                       f"{r.get(f'fchar{k}_Hz', np.nan):>10.3g}")
            if k == 1:
                lines.append(base + arc_str +
                             f" {r.get('drt_rmsd_pct', np.nan):>5.2f}"
                             f" {r.get('ecm_rmse_pct', np.nan):>5.2f}")
            else:
                lines.append(" " * len(base) + arc_str)
    lines.append("-" * len(hdr))
    if solver() == "pydrttools":
        try:
            import edra_pydrt
            lines += edra_pydrt.kk_table_lines(R, cfg)
        except Exception as ex:
            lines.append(f"  [warn] KK score table unavailable: {ex}")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
