"""
edra_pydrt.py
============
pyDRTtools backend + extras for the GEIS DRT analysis.

This module lets the Ciucci group's **pyDRTtools** (Wan et al. 2015; Maradesa
et al. 2023) drive the distribution-of-relaxation-times step in place of the
hand-rolled solver in ``edra_eis_drt.py``, while leaving the rest of that module
(multi-arc ECM, the figure catalog, the table) untouched. It adds three
pyDRTtools-only capabilities on top:

  1.  a builtin-vs-pyDRTtools comparison (per-loop gamma overlay + R_inf/R_pol
      agreement scatter), so the engine swap is auditable;
  2.  per-loop Kramers-Kronig quality scores via the Bayesian Hilbert transform
      (the 8 Liu-Wan-Ciucci scores) — these flag the late loops whose spectra
      are no longer KK-consistent, i.e. too non-stationary to trust the DRT;
  3.  Bayesian credible bands on gamma and a peak-deconvolution cross-check,
      both on a configurable subset of loops (they are slow).

HOW IT PLUGS IN
---------------
``edra_eis_drt.compute_drt`` is turned into a thin dispatcher: when
``settings.EIS_DRT_BACKEND == "pydrttools"`` it calls :func:`compute_drt` here,
which returns a dict with the *exact* same keys the builtin produced, so the
whole downstream pipeline keeps working. The extra figures are merged into
``edra_eis_drt.make_drt_figures`` and the KK table is appended by
``edra_eis_drt.write_drt_table`` — so ``run.py`` needs no change.

NOTES ON pyDRTtools INTERNALS (verified against pyDRTtools 0.2)
--------------------------------------------------------------
* The package ``__init__`` eagerly imports its Qt GUI; we load only the compute
  submodules (``basics``, ``runs``, ``BHT`` ...) to run headless. If PyQt5 is
  installed the normal import is used instead.
* ``runs.BHT_run`` passes a ``(3,1)`` ``theta_0`` into ``scipy.optimize.minimize``;
  modern SciPy requires a 1-D ``x0`` and raises, and BHT_run retries forever in a
  ``while True`` loop. We therefore call ``BHT.HT_single_est`` / ``BHT.EIS_score``
  directly with a *flattened* ``theta_0`` and a *bounded* retry, returning NaN
  scores (never hanging) if a spectrum genuinely will not converge.
* ``EIS_object.out_tau_vec`` is the physical relaxation time tau; an R||C arc of
  time constant tau peaks there, so the characteristic frequency is 1/(2*pi*tau),
  matching ``edra_eis_drt``'s convention (checked numerically).
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import diagnostics
import fit_cache


# ── settings access (same pattern as edra_eis_drt) ────────────────────
def _cfg_get(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, x)


# Backend selection
BACKEND        = str(_cfg_get("EIS_DRT_BACKEND", "builtin")).lower()

# pyDRTtools simple-run options
PYDRT_RBF      = _cfg_get("EIS_DRT_PYDRT_RBF", "Gaussian")
PYDRT_CV       = _cfg_get("EIS_DRT_PYDRT_CV", "GCV")            # GCV/mGCV/rGCV/LC/re-im/kf/custom
PYDRT_REG      = float(_cfg_get("EIS_DRT_PYDRT_REG_PARAM", 1e-3))  # used only if CV='custom'
PYDRT_COEFF    = float(_cfg_get("EIS_DRT_PYDRT_SHAPE_COEFF", 0.5))
PYDRT_SHAPE    = _cfg_get("EIS_DRT_PYDRT_SHAPE_CONTROL", "FWHM Coefficient")
PYDRT_INDUCT   = str(_cfg_get("EIS_DRT_PYDRT_INDUCT", "discard")).lower()  # discard/without/fit
# How the CV score is minimised: "pydrttools" = the library's own optimiser
# (it often stops at its starting value, EIS_DRT_PYDRT_REG_PARAM), "exact" =
# search the whole range 1e-7..1 for the true minimum of the same score.
PYDRT_SEARCH   = str(_cfg_get("EIS_DRT_PYDRT_LAMBDA_SEARCH", "pydrttools")).lower()

# extras: which loops, and cost knobs
KK_LOOPS       = _cfg_get("EIS_DRT_PYDRT_KK_LOOPS", "all")           # KK is cheap -> all
KK_NMC         = int(_cfg_get("EIS_DRT_PYDRT_KK_NMC", 2000))
KK_MAX_TRIES   = int(_cfg_get("EIS_DRT_PYDRT_KK_MAX_TRIES", 30))
KK_PASS_PCT    = float(_cfg_get("EIS_DRT_PYDRT_KK_PASS_PCT", 80.0))  # guidance line on the figure
CRED_LOOPS     = _cfg_get("EIS_DRT_PYDRT_CREDIBLE_LOOPS", "representative")  # slow
CRED_NMC       = int(_cfg_get("EIS_DRT_PYDRT_CREDIBLE_NMC", 1000))   # HMC samples (>=1000)
PEAK_LOOPS     = _cfg_get("EIS_DRT_PYDRT_PEAK_LOOPS", "representative")
PEAK_N         = int(_cfg_get("EIS_DRT_PYDRT_PEAK_NPEAKS", 4))
PEAK_METHOD    = _cfg_get("EIS_DRT_PYDRT_PEAK_METHOD", "separate")   # separate/combine
COMPARE_LOOPS  = _cfg_get("EIS_DRT_PYDRT_COMPARE_LOOPS", "representative")

# area-specific resistance in the figures
REPORT_ASR     = bool(_cfg_get("EIS_REPORT_ASR", True))
AREA_CM2       = float(_cfg_get("ELECTRODE_AREA_CM2", 1.0))


# colours (reuse edra_analysis palette with a fallback)
try:
    from edra_analysis import C
except Exception:
    C = {"CO": "#1f77b4", "H2": "#d62728", "J": "#2ca02c", "OCV": "#9467bd",
         "COND": "#17becf", "ADM": "#ff7f0e"}
# 8 distinct colours so peaks/arcs never collide (was 4 -> peak 5 reused red)
_ARC_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd",
               "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]

try:
    from edra_eis_randles import _complex_from_eclab
except Exception:                                          # pragma: no cover
    def _complex_from_eclab(df_eis):
        cols = {c.lower(): c for c in df_eis.columns}
        f = df_eis[cols.get("freq/hz", "freq/Hz")].to_numpy(float)
        re = df_eis[cols.get("re(z)/ohm", "Re(Z)/Ohm")].to_numpy(float)
        nim = df_eis[cols.get("-im(z)/ohm", "-Im(Z)/Ohm")].to_numpy(float)
        Z = re - 1j * nim
        order = np.argsort(f)[::-1]
        return f[order], Z[order]


# ════════════════════════════════════════════════════════════════════
#  0.  Headless loader for the pyDRTtools compute core
# ════════════════════════════════════════════════════════════════════
_RUNS = None
_BASICS = None
_BHT = None
_PYDRT_ERR = None


def _load_pydrt():
    """Return (runs, basics, BHT) modules, importing pyDRTtools' compute core
    without its Qt GUI. Cached. Raises RuntimeError with a helpful message if
    pyDRTtools (or cvxopt) is not installed."""
    global _RUNS, _BASICS, _BHT, _PYDRT_ERR
    if _RUNS is not None:
        return _RUNS, _BASICS, _BHT
    if _PYDRT_ERR is not None:
        raise RuntimeError(_PYDRT_ERR)

    import contextlib, io
    _hush = contextlib.redirect_stdout(io.StringIO())   # pyDRTtools prints on import

    # 1) normal import — works when PyQt5 is installed (manual's setup)
    try:
        with _hush:
            from pyDRTtools import runs, basics, BHT
        _RUNS, _BASICS, _BHT = runs, basics, BHT
        try:
            from cvxopt import solvers
            solvers.options["show_progress"] = False
        except Exception:
            pass
        return _RUNS, _BASICS, _BHT
    except Exception:
        pass

    # 2) headless — exec only the compute submodules, bypassing __init__/GUI
    import importlib.util, types, os
    try:
        with _hush:
            spec = importlib.util.find_spec("pyDRTtools")
            if spec is None or not spec.submodule_search_locations:
                raise ImportError("pyDRTtools not found")
            pkg_dir = list(spec.submodule_search_locations)[0]
            pkg = types.ModuleType("pyDRTtools")
            pkg.__path__ = [pkg_dir]
            pkg.__package__ = "pyDRTtools"
            sys.modules.setdefault("pyDRTtools", pkg)
            order = ["nearest_PD", "peak_analysis", "HMC", "BHT",
                     "basics", "parameter_selection", "runs"]
            built = {}
            for name in order:                   # pre-register for circular imports
                full = f"pyDRTtools.{name}"
                sp = importlib.util.spec_from_file_location(
                    full, os.path.join(pkg_dir, name + ".py"))
                mod = importlib.util.module_from_spec(sp)
                sys.modules[full] = mod
                built[name] = (sp, mod)
            for name in order:
                sp, mod = built[name]
                sp.loader.exec_module(mod)
        _RUNS = sys.modules["pyDRTtools.runs"]
        _BASICS = sys.modules["pyDRTtools.basics"]
        _BHT = sys.modules["pyDRTtools.BHT"]
        try:                                  # silence cvxopt QP iteration tables
            from cvxopt import solvers
            solvers.options["show_progress"] = False
        except Exception:
            pass
        return _RUNS, _BASICS, _BHT
    except Exception as ex:
        _PYDRT_ERR = (
            "pyDRTtools could not be imported (" + repr(ex) + "). Install it with:\n"
            "    pip install pyDRTtools cvxopt\n"
            "(PyQt5 is only needed for its GUI; this toolkit runs it headless.)")
        raise RuntimeError(_PYDRT_ERR)


def available() -> bool:
    try:
        _load_pydrt()
        return True
    except Exception:
        return False


def _scalar(x, default=np.nan):
    a = np.asarray(x).ravel()
    return float(a[0]) if a.size else float(default)


import contextlib as _contextlib
import io as _io


@_contextlib.contextmanager
def _silence():
    """Swallow stdout from pyDRTtools/scipy (GCV notices, optimizer 'disp'
    tables, BHT 'sigma_n;...' lines) so a 30-loop run does not flood the log."""
    with _contextlib.redirect_stdout(_io.StringIO()):
        yield


# ════════════════════════════════════════════════════════════════════
#  1.  DRT via pyDRTtools simple_run  (drop-in for edra_eis_drt.compute_drt)
# ════════════════════════════════════════════════════════════════════
def _induct_args(Z):
    """Map EIS_DRT_PYDRT_INDUCT to (keep_mask, induct_used)."""
    if PYDRT_INDUCT == "fit":
        return np.ones(Z.shape, bool), 1        # model jwL, keep all points
    if PYDRT_INDUCT == "without":
        return np.ones(Z.shape, bool), 0        # no L term, keep all points
    # "discard" (default): drop inductive points, no L term (matches builtin)
    return (Z.imag <= 0), 0


def _pydrt_order(f, Z):
    """Sort a spectrum by DESCENDING frequency, the order pyDRTtools assumes.

    pyDRTtools takes the RBF shape factor from the mean step of ln(1/f)
    (basics.compute_epsilon), so with ascending frequencies that step, and with
    it epsilon, is NEGATIVE. The Gaussian is even in epsilon, so the fit matrix
    is unchanged, but the penalty matrix M is odd in epsilon: it changes sign
    and the "smoothing" term rewards roughness. The fit then still returns a
    curve at small lambda, the CV score is erratic, and the QP solver stops with
    "Rank(A) < p or Rank([P; A; G]) < n" once lambda*M outweighs the data term
    (large lambda, or a spectrum with a very large impedance)."""
    order = np.argsort(f, kind="stable")[::-1]
    return f[order], Z[order]


def _exact_lambda(A_re, A_im, Z_re, Z_im, M, data_used, induct_used, log_lambda_0, cv_type):
    """Drop-in for pyDRTtools' basics.optimal_lambda that finds the true minimum
    of the SAME score over the SAME range (1e-7..1): a scan of 4 points per
    decade, then a bounded refinement around the best one. pyDRTtools itself
    uses SLSQP with an absolute tolerance of 1e-6, which ends at the starting
    value whenever the score is small and flat (impedances of a few ohm)."""
    from scipy.optimize import minimize_scalar
    param = sys.modules["pyDRTtools.parameter_selection"]
    score = {"GCV": param.compute_GCV, "mGCV": param.compute_mGCV, "rGCV": param.compute_rGCV,
             "LC": param.compute_LC, "re-im": param.compute_re_im_cv}.get(cv_type)
    if score is None:                              # kf: stateful, leave it to pyDRTtools
        return _EXACT_FALLBACK(A_re, A_im, Z_re, Z_im, M, data_used, induct_used,
                               log_lambda_0, cv_type)
    args = (A_re, A_im, Z_re, Z_im, M, data_used, induct_used)

    def fn(x):
        try:
            v = float(np.ravel(score(x, *args))[0])
        except Exception:
            return np.inf
        return v if np.isfinite(v) else np.inf

    grid = np.linspace(np.log(1e-7), 0.0, 29)
    val = np.array([fn(x) for x in grid])
    k = int(np.argmin(val))
    best, best_val = grid[k], val[k]
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
    if np.isfinite(best_val) and hi > lo:
        res = minimize_scalar(fn, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
        if res.fun <= best_val:
            best = float(res.x)
    return np.array([np.exp(best)])


_EXACT_FALLBACK = None


@_contextlib.contextmanager
def _lambda_search(basics):
    """Use the exact lambda search inside pyDRTtools for the calls in this
    block when EIS_DRT_PYDRT_LAMBDA_SEARCH = "exact"."""
    global _EXACT_FALLBACK
    if PYDRT_SEARCH != "exact":
        yield
        return
    original = basics.optimal_lambda
    _EXACT_FALLBACK = original
    basics.optimal_lambda = _exact_lambda
    try:
        yield
    finally:
        basics.optimal_lambda = original


def _describe(f, Z):
    """One spectrum in words, for a message about a failed fit."""
    try:
        return (f"{f.size} points, {f.min():.3g} Hz to {f.max():.3g} Hz, "
                f"|Z| up to {np.abs(Z).max():.4g} Ohm")
    except Exception:
        return "spectrum"


def _kfold(*args, **kwargs):
    """pyDRTtools' k-fold lambda selection depends on a hidden call counter,
    so those results cannot be reused from the cache."""
    return str(kwargs.get("cv_method") or PYDRT_CV).lower() == "kf"


@fit_cache.cached("pydrt.compute_drt", skip=_kfold)
def compute_drt(f, Z, lambda_reg=None, per_decade=None, deriv_order=1,
                extend_decades=None, peak_prominence=None, cv_method=None,
                reg_param=None, data_used="combined"):
    """pyDRTtools DRT with the SAME return-dict contract as
    ``edra_eis_drt.compute_drt`` (so it drops straight in).

    ``lambda_reg``/``per_decade``/``extend_decades`` are accepted for signature
    compatibility; pyDRTtools controls the tau grid itself and selects lambda via
    ``EIS_DRT_PYDRT_CV`` (GCV by default), unless ``cv_method``/``reg_param``
    are given (e.g. cv_method="custom", reg_param=1e-3 for a fixed lambda).
    ``deriv_order`` maps to der_used.
    ``peak_prominence`` is forwarded to the shared peak finder.
    ``data_used`` is the part of the impedance that is inverted: "combined"
    (real and imaginary together, as for every result), "re" or "im" (the
    consistency check of the export). The imaginary part holds no information
    on R_inf, so R_inf is NaN for "im".

    Returns None when pyDRTtools cannot be loaded or cannot fit the spectrum:
    no other solver is used in its place (edra_eis_drt.solver() decides once,
    for the whole run, which code is used)."""
    try:
        runs, basics, _ = _load_pydrt()
    except Exception as ex:
        # Warn ONCE per session, not once per loop: a 150-cycle hold otherwise
        # emits 150 identical multi-line messages and buries the real log.
        global _PYDRT_WARNED
        if not globals().get("_PYDRT_WARNED"):
            _PYDRT_WARNED = True
            print(f"   [warn] pyDRTtools cannot be loaded, so its DRT is not made: {ex}")
        return None
    part = str(data_used or "combined").strip().lower()
    part = {"combined re-im data": "combined", "re data": "re", "im data": "im",
            "real": "re", "imag": "im", "imaginary": "im"}.get(part, part)
    if part not in ("combined", "re", "im"):
        raise ValueError(f"data_used must be combined, re or im, not {data_used!r}")

    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    keep, induct_used = _induct_args(Z)
    f, Z = f[keep], Z[keep]
    if f.size < 10:
        return None
    f, Z = _pydrt_order(f, Z)                      # descending: see _pydrt_order
    f_lo, f_hi = float(f.min()), float(f.max())

    der_used = "2nd order" if int(deriv_order) == 2 else "1st order"
    # cv_method / reg_param override the settings for one call (used by the
    # lambda-sensitivity figure 952, which needs pyDRTtools at a FIXED lambda).
    cv_set = cv_method if cv_method is not None else PYDRT_CV
    cv = "custom" if str(cv_set).lower() == "custom" else cv_set
    if reg_param is not None:
        reg = float(reg_param)
    else:
        reg = float(lambda_reg) if (cv == "custom" and lambda_reg) else PYDRT_REG

    try:
        e = runs.EIS_object(f, Z.real, Z.imag)
        # pyDRTtools prints entry.lambda_lambda (a misspelt name) in its real-part
        # branch, which stops the run unless the attribute exists
        e.lambda_lambda = None
        with _silence(), _lambda_search(basics):
            e = runs.simple_run(e, rbf_type=PYDRT_RBF,
                                data_used={"combined": "Combined Re-Im Data", "re": "Re Data",
                                           "im": "Im Data"}[part],
                                induct_used=induct_used, der_used=der_used,
                                cv_type=cv, reg_param=reg,
                                shape_control=PYDRT_SHAPE, coeff=PYDRT_COEFF)
    except Exception as ex:
        # "simple_run" is pyDRTtools' own standard DRT routine (as opposed to its
        # Bayesian and Hilbert runs), not the built-in solver of this toolkit.
        lam_txt = f"lambda = {reg:g}" if cv == "custom" else f"lambda by {cv}"
        print(f"   [warn] pyDRTtools could not fit one spectrum ({_describe(f, Z)}; {lam_txt}): "
              f"{ex}. This spectrum has no DRT; no other solver is used in its place.")
        return None

    tau = np.asarray(e.out_tau_vec, float).ravel()
    gamma = np.asarray(e.gamma, float).ravel()
    srt = np.argsort(tau)                          # ascending tau == ascending ln tau
    tau, gamma = tau[srt], gamma[srt]
    lntau = np.log(tau)
    f_grid = 1.0 / (2.0 * np.pi * tau)             # characteristic frequency
    # the imaginary part says nothing about R_inf (pyDRTtools returns 0 there)
    R_inf = np.nan if part == "im" else _scalar(getattr(e, "R", np.nan))
    L = _scalar(getattr(e, "L", np.nan))
    R_pol = float(_trapz(gamma, lntau))

    # back-transformed fit residuals at the (kept) measured frequencies
    try:
        mu_re = np.asarray(e.mu_Z_re, float).ravel()
        mu_im = np.asarray(e.mu_Z_im, float).ravel()
        Zfit = mu_re + 1j * mu_im
        res_re = (Zfit.real - Z.real) / np.abs(Z)
        res_im = (Zfit.imag - Z.imag) / np.abs(Z)
        if part == "re":
            rmsd = float(np.sqrt(np.mean(res_re ** 2)))
        elif part == "im":                         # the real part was not fitted (no R_inf)
            rmsd = float(np.sqrt(np.mean(res_im ** 2)))
        else:
            rmsd = float(np.sqrt(np.mean(res_re ** 2 + res_im ** 2)))
        # hand the residuals back in ascending frequency, as before
        res_f, res_re, res_im = f[::-1], res_re[::-1], res_im[::-1]
        Z_fit, Z_data = Zfit[::-1], Z[::-1]
    except Exception:
        res_re = res_im = res_f = np.array([])
        Z_fit = Z_data = np.array([], complex)
        rmsd = np.nan

    # reuse the shared peak finder so peaks/ECM seeding match the builtin path
    from edra_eis_drt import _drt_peaks, DRT_PEAK_PROM
    prom = peak_prominence if peak_prominence is not None else DRT_PEAK_PROM
    peaks = _drt_peaks(lntau, gamma, f_grid, f_lo, f_hi, prom)

    return dict(f=f_grid, tau=tau, lntau=lntau, gamma=gamma,
                R_inf=R_inf, R_pol=R_pol, peaks=peaks, L=L,
                f_meas=(f_lo, f_hi), res_re=res_re, res_im=res_im,
                res_f=res_f, rmsd=rmsd, lambda_reg=_scalar(e.lambda_value),
                lambda_start=(None if cv == "custom" else float(reg)),
                Z_fit=Z_fit, f_data=res_f, Z_data=Z_data, part=part,
                backend="pydrttools")


# ════════════════════════════════════════════════════════════════════
#  2.  Kramers-Kronig quality scores (bounded BHT, SciPy-safe)
# ════════════════════════════════════════════════════════════════════
# Derivative order for the Tikhonov penalty, shared by EVERY pyDRTtools call
# in this module.  It used to be hardcoded to "1st order" in bayesian_band()
# and peak_deconv() and to default to it in kk_scores(), so EIS_DRT_DERIV_ORDER
# only ever reached compute_drt().  Second-order narrows the Bayesian credible
# band and speeds the sampler, which is exactly why one would set it.
_PYDRT_WARNED = False

PYDRT_DER = ("2nd order" if int(_cfg_get("EIS_DRT_DERIV_ORDER", 1)) == 2
             else "1st order")


_SCORE_KEYS = ["s_res_re", "s_res_im", "s_mu_re", "s_mu_im",
               "s_HD_re", "s_HD_im", "s_JSD_re", "s_JSD_im"]


@fit_cache.cached("pydrt.kk_scores", rng=True)   # EIS_score draws MC samples from np.random
def kk_scores(f, Z, max_tries=None, n_mc=None, seed=0,
              rbf_type=None, der_used=None, coeff=None, shape_control=None):
    """Bayesian-Hilbert-transform Kramers-Kronig scores for one spectrum.

    Returns a dict of the 8 scores in PERCENT (0-100), or None if the Hilbert
    estimate will not converge within ``max_tries`` random initial conditions
    (never hangs — see module docstring on the SciPy/(3,1) issue). All inductive
    (Im>0) points are kept; the BHT models L on the imaginary branch."""
    try:
        runs, basics, BHT = _load_pydrt()
    except Exception as _e:
        diagnostics.note("Kramers-Kronig scores", "pyDRTtools unavailable; no KK scores", _e)
        return None
    max_tries = KK_MAX_TRIES if max_tries is None else int(max_tries)
    n_mc = KK_NMC if n_mc is None else int(n_mc)
    rbf_type = PYDRT_RBF if rbf_type is None else rbf_type
    der_used = PYDRT_DER if der_used is None else der_used
    coeff = PYDRT_COEFF if coeff is None else coeff
    shape_control = PYDRT_SHAPE if shape_control is None else shape_control

    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    good = np.isfinite(f) & np.isfinite(Z)
    f, Z = f[good], Z[good]
    if f.size < 10:
        return None
    f, Z = _pydrt_order(f, Z)                       # descending freq (pyDRTtools convention)

    try:
        e = runs.EIS_object(f, Z.real, Z.imag)
        omega = 2 * np.pi * e.freq
        Nf, Nt = e.freq.size, e.tau.size
        eps = basics.compute_epsilon(e.freq, coeff, rbf_type, shape_control)
        A_re_t = basics.assemble_A_re(e.freq, e.tau, eps, rbf_type)
        A_im_t = basics.assemble_A_im(e.freq, e.tau, eps, rbf_type)
        A_re = np.append(np.ones([Nf, 1]), A_re_t, axis=1)
        A_im = np.append(omega.reshape(Nf, 1), A_im_t, axis=1)
        M_t = (basics.assemble_M_1(e.tau, eps, rbf_type) if der_used == "1st order"
               else basics.assemble_M_2(e.tau, eps, rbf_type))
        M = np.zeros((Nt + 1, Nt + 1)); M[1:, 1:] = M_t
    except Exception as _e:
        diagnostics.note("Kramers-Kronig scores", "could not set up a spectrum; it has no score", _e)
        return None

    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        try:
            theta = (10.0 ** (6.0 * rng.random(3) - 3.0)).ravel()   # 1-D x0 (SciPy fix)
            with _silence():
                odr = BHT.HT_single_est(theta, Z.real, A_re, A_im_t, M, Nf, Nt)
                th2 = np.asarray(odr["theta"], float).ravel()
                odi = BHT.HT_single_est(th2, Z.imag, A_im, A_re_t, M, Nf, Nt)
                sc = BHT.EIS_score(th2, e.freq, e.Z_exp, odr, odi, N_MC_samples=n_mc)
            out = {}
            for k in _SCORE_KEYS:
                v = _scalar(sc.get(k, np.nan))
                out[k] = v * 100.0 if np.isfinite(v) and v <= 1.0 else v  # -> percent
            return out
        except Exception:
            continue
    diagnostics.note("Kramers-Kronig scores", f"Hilbert fit did not converge in {max_tries} tries "
                     "for a spectrum; it has no score")
    return None


def compute_kk_dataframe(R, cfg, loops_spec=None):
    """Run KK scoring over the selected loops; return a DataFrame
    (loop, elapsed_h, the 8 scores, score_min)."""
    loops = R.get("geis_loops") or []
    if not loops:
        return pd.DataFrame()
    idxs = _select_loops(len(loops), KK_LOOPS if loops_spec is None else loops_spec)
    if not idxs:
        return pd.DataFrame()
    df_drt = R.get("eis_drt_df")
    rows = []
    n_done = 0
    for i in idxs:
        f, Z = _complex_from_eclab(loops[i])
        sc = kk_scores(f, Z) if f is not None else None
        t_h = _loop_elapsed_h(R, loops, i, df_drt)
        row = {"loop": i + 1, "elapsed_h": t_h}
        if sc is None:
            for k in _SCORE_KEYS:
                row[k] = np.nan
            row["score_min"] = np.nan
            row["kk_ok"] = False
        else:
            row.update(sc)
            row["score_min"] = float(np.nanmin([sc[k] for k in _SCORE_KEYS]))
            row["kk_ok"] = True
            n_done += 1
        rows.append(row)
    if n_done:
        print(f"   pyDRTtools KK (Hilbert) scores computed on {n_done}/{len(idxs)} selected loop(s)")
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════
#  3.  Bayesian credible bands  +  peak deconvolution (slow -> subset)
# ════════════════════════════════════════════════════════════════════
@fit_cache.cached("pydrt.bayesian_band", rng=True, skip=_kfold)     # HMC draws from np.random
def bayesian_band(f, Z, n_mc=None):
    """Bayesian DRT (MAP + mean + 99% credible band) for one spectrum.
    Returns dict(tau, f, gamma_map, gamma_mean, lo, hi) or None."""
    try:
        runs, basics, _ = _load_pydrt()
    except Exception as _e:
        diagnostics.note("DRT credible bands", "pyDRTtools unavailable; no credible bands", _e)
        return None
    n_mc = max(CRED_NMC if n_mc is None else int(n_mc), 1000)   # <1000 errors in pyDRTtools
    f = np.asarray(f, float); Z = np.asarray(Z, complex)
    keep, induct_used = _induct_args(Z)
    f, Z = f[keep], Z[keep]
    if f.size < 10:
        return None
    f, Z = _pydrt_order(f, Z)
    try:
        e = runs.EIS_object(f, Z.real, Z.imag)
        with _silence(), _lambda_search(basics):
            runs.simple_run(e, rbf_type=PYDRT_RBF, data_used="Combined Re-Im Data",
                            induct_used=induct_used, der_used=PYDRT_DER,
                            cv_type=("custom" if str(PYDRT_CV).lower() == "custom" else PYDRT_CV),
                            reg_param=PYDRT_REG, shape_control=PYDRT_SHAPE, coeff=PYDRT_COEFF)
            runs.Bayesian_run(e, rbf_type=PYDRT_RBF, data_used="Combined Re-Im Data",
                              induct_used=induct_used, der_used=PYDRT_DER,
                              cv_type=("custom" if str(PYDRT_CV).lower() == "custom" else PYDRT_CV),
                              reg_param=PYDRT_REG, shape_control=PYDRT_SHAPE,
                              coeff=PYDRT_COEFF, NMC_sample=n_mc)
    except Exception as ex:
        print(f"   [warn] pyDRTtools could not compute the credible band of one spectrum "
              f"({_describe(f, Z)}): {ex}")
        return None
    tau = np.asarray(e.out_tau_vec, float).ravel()
    return dict(tau=tau, f=1.0 / (2 * np.pi * tau),
                gamma_map=np.asarray(e.gamma, float).ravel(),
                gamma_mean=np.asarray(e.mean, float).ravel(),
                lo=np.asarray(e.lower_bound, float).ravel(),
                hi=np.asarray(e.upper_bound, float).ravel())


@fit_cache.cached("pydrt.peak_deconv", skip=_kfold)
def peak_deconv(f, Z, n_peaks=None, method=None):
    """pyDRTtools peak deconvolution (Gaussian fit of the DRT). Returns
    dict(tau, f, gamma, components[list], total) or None."""
    try:
        runs, basics, _ = _load_pydrt()
    except Exception as _e:
        diagnostics.note("DRT peak deconvolution", "pyDRTtools unavailable; skipped", _e)
        return None
    n_peaks = PEAK_N if n_peaks is None else int(n_peaks)
    method = PEAK_METHOD if method is None else method
    f = np.asarray(f, float); Z = np.asarray(Z, complex)
    keep, induct_used = _induct_args(Z)
    f, Z = f[keep], Z[keep]
    if f.size < 10:
        return None
    f, Z = _pydrt_order(f, Z)
    kw = dict(rbf_type=PYDRT_RBF, data_used="Combined Re-Im Data", induct_used=induct_used, der_used=PYDRT_DER,
              cv_type=("custom" if str(PYDRT_CV).lower() == "custom" else PYDRT_CV),
              reg_param=PYDRT_REG, shape_control=PYDRT_SHAPE, coeff=PYDRT_COEFF)
    try:
        # pyDRTtools 0.2 fails when it is asked for more peaks than the DRT has (it sets up the fit
        # for the peaks it finds, then evaluates it for the number asked). So count them first, with
        # its own rule, and ask for no more than that.
        from scipy.signal import find_peaks
        probe = runs.EIS_object(f, Z.real, Z.imag)
        with _silence(), _lambda_search(basics):
            runs.simple_run(probe, **kw)
        g = np.asarray(probe.gamma, float).ravel()
        found = len(find_peaks(g, height=0.005 * np.std(g), distance=5)[0])
        if found == 0:
            print(f"   [note] peak deconvolution: the DRT of one spectrum has no peak to fit ({_describe(f, Z)})")
            return None
        if found < n_peaks:
            print(f"   [note] peak deconvolution: the DRT of one spectrum has {found} peak(s), so {found} "
                  f"are fitted, not the {n_peaks} of EIS_DRT_PYDRT_PEAK_NPEAKS ({_describe(f, Z)})")
            n_peaks = found
        e = runs.EIS_object(f, Z.real, Z.imag)
        with _silence(), _lambda_search(basics):
            runs.peak_analysis(e, peak_method=method, N_peaks=n_peaks, **kw)
    except Exception as ex:
        print(f"   [warn] pyDRTtools could not deconvolve the peaks of one spectrum "
              f"({_describe(f, Z)}): {ex}")
        return None
    tau = np.asarray(e.out_tau_vec, float).ravel()
    comps = []
    if method == "separate" and hasattr(e, "Gaussian"):
        comps = [np.asarray(g, float).ravel() for g in np.asarray(e.Gaussian)]
    total = np.asarray(getattr(e, "gamma_fit_tot",
                               getattr(e, "out_gamma_fit", np.zeros_like(tau))), float).ravel()
    return dict(tau=tau, f=1.0 / (2 * np.pi * tau),
                gamma=np.asarray(e.gamma, float).ravel(),
                components=comps, total=total)


# ════════════════════════════════════════════════════════════════════
#  4.  Helpers
# ════════════════════════════════════════════════════════════════════
def _select_loops(n, spec):
    """Return sorted 0-based indices. ``spec`` may be None/'off', 'all',
    'representative', 'first', 'last', one 1-based loop number or a list of them.

    A bare ``off`` in a settings file is read by YAML as false (and ``on`` as
    true), so the two booleans are taken as off and representative."""
    if spec is None or spec is False:
        return []
    if spec is True:
        spec = "representative"
    if isinstance(spec, (int, float, np.integer, np.floating)):
        spec = [spec]
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in ("none", "off", ""):
            return []
        if s == "all":
            return list(range(n))
        if s in ("representative", "repr", "rep"):
            return list(range(n)) if n <= 3 else sorted({0, n // 2, n - 1})
        if s == "first":
            return [0] if n else []
        if s == "last":
            return [n - 1] if n else []
        return []
    out = []
    for v in spec:
        try:
            i = int(v) - 1
        except Exception:
            continue
        if 0 <= i < n:
            out.append(i)
    return sorted(set(out))


def _loop_elapsed_h(R, loops, i, df_drt=None):
    if df_drt is not None and "loop" in df_drt and "elapsed_h" in df_drt:
        m = df_drt.loc[df_drt["loop"] == i + 1, "elapsed_h"]
        if len(m):
            return float(m.iloc[0])
    cp_all = R.get("cp_all")
    try:
        t0 = (cp_all["datetime"].min() if (cp_all is not None and not cp_all.empty)
              else loops[0]["datetime"].iloc[0])
        return (loops[i]["datetime"].iloc[0] - t0).total_seconds() / 3600.0
    except Exception:
        return float(i)


def _fmt(ax):
    ax.grid(True, alpha=0.25, lw=0.6)


# ════════════════════════════════════════════════════════════════════
#  5.  Figures
# ════════════════════════════════════════════════════════════════════
def _fig_compare_overlay(loop_no, t_h, f, Z, drt_builtin, drt_pydrt):
    """gamma(f) overlay: builtin solver vs pyDRTtools, for one loop."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    if drt_builtin is not None:
        ax.semilogx(drt_builtin["f"], drt_builtin["gamma"], "-", c="0.45", lw=1.8,
                    label=(f"builtin (λ={_scalar(drt_builtin.get('lambda_reg')):.2g}, "
                           f"$R_∞$={_scalar(drt_builtin.get('R_inf')):.3g})"))
    if drt_pydrt is not None:
        ax.semilogx(drt_pydrt["f"], drt_pydrt["gamma"], "-", c=C["H2"], lw=1.8,
                    label=(f"pyDRTtools (λ={_scalar(drt_pydrt.get('lambda_reg')):.2g}, "
                           f"$R_∞$={_scalar(drt_pydrt.get('R_inf')):.3g})"))
        f_lo, f_hi = drt_pydrt["f_meas"]
        ax.axvspan(min(drt_pydrt["f"].min(), drt_pydrt["f"].max()), f_lo,
                   color="0.9", alpha=0.5, lw=0)
        ax.axvspan(f_hi, max(drt_pydrt["f"].min(), drt_pydrt["f"].max()),
                   color="0.9", alpha=0.5, lw=0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"$\gamma(\ln\tau)$  (Ω)")
    ax.set_title(f"DRT engine comparison — loop {loop_no}  (t = {t_h:.1f} h)")
    ax.legend(fontsize=8, loc="best")
    _fmt(ax)
    fig.tight_layout()
    return fig


def _fig_compare_summary(rows):
    """Scatter builtin vs pyDRTtools for R_inf and R_pol across loops (y=x line)."""
    if not rows:
        return None
    bi_Rinf = np.array([r["b_Rinf"] for r in rows], float)
    pd_Rinf = np.array([r["p_Rinf"] for r in rows], float)
    bi_Rpol = np.array([r["b_Rpol"] for r in rows], float)
    pd_Rpol = np.array([r["p_Rpol"] for r in rows], float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, xb, xp, name in ((a1, bi_Rinf, pd_Rinf, r"$R_\infty$"),
                             (a2, bi_Rpol, pd_Rpol, r"$R_{pol}$")):
        good = np.isfinite(xb) & np.isfinite(xp)
        ax.scatter(xb[good], xp[good], s=30, c=C["CO"], zorder=3)
        if good.any():
            lo = float(min(xb[good].min(), xp[good].min()))
            hi = float(max(xb[good].max(), xp[good].max()))
            pad = 0.05 * (hi - lo + 1e-12)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", c="0.5", lw=1)
        ax.set_xlabel(f"builtin {name} (Ω)")
        ax.set_ylabel(f"pyDRTtools {name} (Ω)")
        ax.set_title(f"{name}: builtin vs pyDRTtools")
        _fmt(ax)
    fig.tight_layout()
    return fig


def _fig_kk_scores(df_kk):
    """The 8 Kramers-Kronig scores vs elapsed time, with a guidance pass line.
    Low scores at late times flag non-stationary (KK-inconsistent) spectra."""
    if df_kk is None or df_kk.empty or not df_kk["score_min"].notna().any():
        return None
    x = df_kk["elapsed_h"].to_numpy()
    fig, (ax, axm) = plt.subplots(2, 1, figsize=(8.6, 7.2), sharex=True,
                                  gridspec_kw={"height_ratios": [2.0, 1.0]})
    styles = {"s_res_re": ("Residual", "-", C["CO"]), "s_res_im": ("Residual", "--", C["CO"]),
              "s_mu_re": ("Mean", "-", C["J"]), "s_mu_im": ("Mean", "--", C["J"]),
              "s_HD_re": ("Hellinger", "-", C["H2"]), "s_HD_im": ("Hellinger", "--", C["H2"]),
              "s_JSD_re": ("JSD", "-", C["OCV"]), "s_JSD_im": ("JSD", "--", C["OCV"])}
    seen = set()
    for k, (name, ls, col) in styles.items():
        if k not in df_kk:
            continue
        lbl = name if name not in seen else None
        seen.add(name)
        ax.plot(x, df_kk[k].to_numpy(), ls, c=col, lw=1.5, marker="o", ms=3, label=lbl)
    ax.axhline(KK_PASS_PCT, ls=":", c="0.4", lw=1.2)
    ax.text(ax.get_xlim()[1], KK_PASS_PCT, f"  {KK_PASS_PCT:.0f}%", va="center",
            ha="left", fontsize=8, color="0.4")
    ax.set_ylabel("KK / Hilbert score (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Kramers–Kronig consistency vs time (solid = real, dashed = imag)")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    _fmt(ax)

    # lower panel: worst-of-8 score, the single non-stationarity flag
    axm.plot(x, df_kk["score_min"].to_numpy(), "o-", c="0.2", lw=1.6, ms=4)
    axm.axhline(KK_PASS_PCT, ls=":", c="0.4", lw=1.2)
    axm.fill_between(x, 0, KK_PASS_PCT, color=C["H2"], alpha=0.06)
    axm.set_ylabel("worst score (%)")
    axm.set_xlabel("Elapsed time (h)")
    axm.set_ylim(0, 102)
    _fmt(axm)
    fig.tight_layout()
    return fig


def _windows():
    """The frequency windows of the DRT analysis as (f_lo, f_hi, label, colour)."""
    import edra_ecm_selected as SEL
    return SEL.bands_from_settings()


def _shade_windows(ax, f):
    """The frequency windows as light bands behind a DRT, in their colours."""
    lo_f, hi_f = float(np.nanmin(f)), float(np.nanmax(f))
    for lo, hi, _label, colour in _windows():
        a, b = max(lo, lo_f), min(hi, hi_f)
        if b > a:
            ax.axvspan(a, b, color=colour, alpha=0.16, lw=0, zorder=0)
    ax.set_xlim(lo_f, hi_f)


def _fig_credible(loop_no, t_h, band):
    if band is None:
        return None
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    f = np.asarray(band["f"], float)
    _shade_windows(ax, f)
    ax.fill_between(f, _to_asr(np.asarray(band["lo"], float)), _to_asr(np.asarray(band["hi"], float)),
                    color="#1f2a37", alpha=0.16, lw=0, label="99 % credible band")
    ax.semilogx(f, _to_asr(np.asarray(band["gamma_map"], float)), "-", c="#1f2a37", lw=1.4, label="most probable DRT")
    ax.semilogx(f, _to_asr(np.asarray(band["gamma_mean"], float)), "--", c="#6b7280", lw=1.1, label="mean of the samples")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(r"$\gamma(\ln\tau)$ (" + _ohm_unit() + ")")
    ax.set_title(f"Credible band of the DRT · spectrum {loop_no} · t = {t_h:.1f} h", loc="left")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def _fig_peakdeconv(loop_no, t_h, pk):
    """The DRT as a sum of peaks. Each peak is named by the frequency of its
    maximum and drawn in the colour of the frequency window it lies in; no
    peak is given the name of a process."""
    if pk is None:
        return None
    import edra_ecm_selected as SEL
    bands = _windows()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    farr = np.asarray(pk["f"], float)
    lnf = np.log(farr)
    order = np.argsort(lnf)
    comps = [np.asarray(c, float) for c in pk["components"]]
    peak_f = [float(farr[int(np.argmax(c))]) if c.size else np.nan for c in comps]   # the frequency of the maximum
    # lowest frequency first, as in the other figures (a peak without a maximum last)
    for fc, comp in sorted(zip(peak_f, comps), key=lambda fc_c: (not np.isfinite(fc_c[0]), fc_c[0])):
        col = SEL.band_of(float(fc), bands)[3] if np.isfinite(fc) else "#9aa3ad"
        r_pk = float(abs(np.trapezoid(comp[order], lnf[order]))) if comp.size else np.nan
        ax.fill_between(farr, 0, _to_asr(comp), color=col, alpha=0.3, lw=0)
        ax.semilogx(farr, _to_asr(comp), "-", c=col, lw=1.0,
                    label=f"{_fmt_hz(fc)} · {_to_asr(r_pk):.3g} " + ("Ω cm²" if REPORT_ASR else "Ω"))
    ax.semilogx(farr, _to_asr(np.asarray(pk["gamma"], float)), "-", c="#1f2a37", lw=1.4, label="DRT", zorder=5)
    ax.set_xlim(float(np.nanmin(farr)), float(np.nanmax(farr)))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(r"$\gamma(\ln\tau)$ (" + _ohm_unit() + ")")
    ax.set_title(f"The DRT as a sum of peaks · spectrum {loop_no} · t = {t_h:.1f} h", loc="left")
    ax.legend(fontsize=7.5, loc="best", title="peak at · its resistance", title_fontsize=7)
    fig.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════
#  6.  Orchestration (called from edra_eis_drt.make_drt_figures)
# ════════════════════════════════════════════════════════════════════
def _fmt_hz(fc):
    if not np.isfinite(fc):
        return "n/a"
    if fc >= 1000:
        return f"{fc / 1000:.2g} kHz"
    if fc < 1:
        return f"{fc:.2g} Hz"
    return f"{fc:.3g} Hz"


def _ohm_unit():
    return r"$\Omega\,\mathrm{cm}^2$" if REPORT_ASR else r"$\Omega$"


def _to_asr(R):
    """Area-specific resistance (Ω·cm² = R·A) if enabled, else raw Ω."""
    return R * AREA_CM2 if REPORT_ASR else R


def make_pydrt_figures(R, cfg):
    """The method checks made with pyDRTtools: its DRT against the built-in
    one, the Kramers-Kronig scores, credible bands and the DRT as a sum of
    peaks. Returns {name: Figure}. Stores the KK DataFrame on R['eis_kk_df']
    for the table writer. (The semicircles of the circuit are drawn in the
    figure of each spectrum, 651_EIS_DRT_loopNN, and nowhere else.)"""
    figs = {}
    loops = R.get("geis_loops") or []
    if not loops:
        return figs
    df_drt = R.get("eis_drt_df")

    if not available():
        print("   [warn] pyDRTtools not available — skipping its DRT/KK/Bayesian figures.")
        return figs

    pydrt_list = R.get("eis_drt_list")     # already the pydrt DRTs when backend=pydrt

    # --- comparison: builtin vs pyDRTtools on the selected loops ---
    from edra_eis_drt import _compute_drt_builtin
    summ_rows = []
    for i in _select_loops(len(loops), COMPARE_LOOPS):
        f, Z = _complex_from_eclab(loops[i])
        if f is None:
            continue
        d_py = (pydrt_list[i] if (pydrt_list and i < len(pydrt_list)
                                  and pydrt_list[i] is not None) else compute_drt(f, Z))
        try:
            d_bi = _compute_drt_builtin(f, Z)
        except Exception as ex:
            print(f"   [warn] builtin DRT (compare, loop {i+1}) failed: {ex}")
            d_bi = None
        t_h = _loop_elapsed_h(R, loops, i, df_drt)
        figs[f"955_EIS_compare_loop{i+1:02d}"] = _fig_compare_overlay(
            i + 1, t_h, f, Z, d_bi, d_py)
        if d_bi is not None and d_py is not None:
            summ_rows.append(dict(b_Rinf=_scalar(d_bi.get("R_inf")),
                                  p_Rinf=_scalar(d_py.get("R_inf")),
                                  b_Rpol=_scalar(d_bi.get("R_pol")),
                                  p_Rpol=_scalar(d_py.get("R_pol"))))
    sm = _fig_compare_summary(summ_rows)
    if sm is not None:
        figs["954_EIS_compare_summary"] = sm

    # --- KK quality scores (cheap; default all loops) ---
    df_kk = compute_kk_dataframe(R, cfg)
    R["eis_kk_df"] = df_kk
    kf = _fig_kk_scores(df_kk)
    if kf is not None:
        figs["905_EIS_KK_scores"] = kf

    # --- Bayesian credible bands (slow; subset) ---
    # Each band is sampled (1000 draws at least), which takes from half a minute to
    # two minutes per spectrum whatever the size of the experiment, and nothing is
    # written meanwhile: say so, spectrum by spectrum, so that the run is not taken
    # for one that has stopped.
    sel = _select_loops(len(loops), CRED_LOOPS)
    if sel:
        print(f"   [drt] credible bands of the DRT for {len(sel)} of {len(loops)} spectra: each is sampled, "
              f"which takes about a minute per spectrum (a band kept from an earlier run is reused at once)",
              flush=True)
    for k, i in enumerate(sel, 1):
        f, Z = _complex_from_eclab(loops[i])
        if f is None:
            continue
        print(f"   [drt] credible band {k} of {len(sel)} (spectrum {i + 1}) ...", flush=True)
        band = bayesian_band(f, Z)
        cf = _fig_credible(i + 1, _loop_elapsed_h(R, loops, i, df_drt), band)
        if cf is not None:
            figs[f"902_EIS_credible_loop{i+1:02d}"] = cf

    # --- peak deconvolution cross-check (subset) ---
    sel = _select_loops(len(loops), PEAK_LOOPS)
    for k, i in enumerate(sel, 1):
        f, Z = _complex_from_eclab(loops[i])
        if f is None:
            continue
        print(f"   [drt] peak deconvolution {k} of {len(sel)} (spectrum {i + 1}) ...", flush=True)
        pk = peak_deconv(f, Z)
        pf = _fig_peakdeconv(i + 1, _loop_elapsed_h(R, loops, i, df_drt), pk)
        if pf is not None:
            figs[f"903_EIS_peakdeconv_loop{i+1:02d}"] = pf

    return figs


# ════════════════════════════════════════════════════════════════════
#  7.  KK table section (appended by edra_eis_drt.write_drt_table)
# ════════════════════════════════════════════════════════════════════
def kk_table_lines(R, cfg):
    df = R.get("eis_kk_df")
    if df is None:
        df = compute_kk_dataframe(R, cfg)
    lines = []
    lines.append("")
    lines.append("=" * 92)
    lines.append("  Kramers–Kronig / Bayesian-Hilbert quality scores (Liu, Wan & Ciucci 2020)")
    lines.append("=" * 92)
    lines.append("  Scores are 0–100%; ~100% = KK-consistent. A LOW score (esp. at late times)")
    lines.append("  flags a non-stationary spectrum whose DRT should not be over-interpreted.")
    lines.append(f"  Computed via the SciPy-safe bounded BHT, N_MC={KK_NMC}, on loops: {KK_LOOPS}.")
    lines.append("-" * 92)
    if df is None or df.empty:
        lines.append("  (no loops scored)")
        return lines
    hdr = (f"{'loop':>4} {'t/h':>6} {'res_re':>7} {'res_im':>7} {'mu_re':>7} {'mu_im':>7} "
           f"{'HD_re':>7} {'HD_im':>7} {'JSD_re':>7} {'JSD_im':>7} {'worst':>7}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for _, r in df.iterrows():
        def g(k):
            v = r.get(k, np.nan)
            return f"{v:7.1f}" if np.isfinite(v) else f"{'--':>7}"
        if not bool(r.get("kk_ok", False)):
            lines.append(f"{int(r['loop']):>4} {r['elapsed_h']:>6.1f}   (Hilbert estimate did not converge)")
            continue
        lines.append(f"{int(r['loop']):>4} {r['elapsed_h']:>6.1f} "
                     f"{g('s_res_re')} {g('s_res_im')} {g('s_mu_re')} {g('s_mu_im')} "
                     f"{g('s_HD_re')} {g('s_HD_im')} {g('s_JSD_re')} {g('s_JSD_im')} {g('score_min')}")
    return lines
