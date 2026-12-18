"""engine/edra_pydrt.py: how spectra are handed to pyDRTtools.

pyDRTtools assumes frequencies from high to low. Handed the other way round,
its smoothing penalty changes sign: small lambdas still return a curve, the
cross-validation score is erratic, and the solver stops with
"Rank(A) < p or Rank([P; A; G]) < n" at large lambda or large impedance."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import edra_eis_drt as E  # noqa: E402
import edra_pydrt as P  # noqa: E402

pytestmark = pytest.mark.skipif(not P.available(), reason="pyDRTtools is not installed")


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setenv("EDRA_FIT_CACHE", "0")
    monkeypatch.setattr(P, "PYDRT_SEARCH", "pydrttools")


def two_arcs(n=46, noise=0.002):
    """0.4 ohm + two depressed arcs (0.3 ohm at 16 Hz, 1.0 ohm at 0.5 Hz)."""
    f = np.logspace(-1, 3.5, n)
    w = 2 * np.pi * f
    Z = 0.4 + 0.3 / (1 + (1j * w * 1e-2) ** 0.9) + 1.0 / (1 + (1j * w * 0.3) ** 0.85)
    rng = np.random.default_rng(4)
    return f, Z + noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def test_pydrttools_is_given_descending_frequencies(monkeypatch):
    runs, basics, _ = P._load_pydrt()
    seen = []
    original = runs.simple_run

    def spy(e, **kw):
        seen.append(np.array(e.freq, float))
        return original(e, **kw)
    monkeypatch.setattr(runs, "simple_run", spy)
    f, Z = two_arcs()
    for order in (slice(None), slice(None, None, -1)):
        assert P.compute_drt.uncached(f[order], Z[order]) is not None
        assert P.peak_deconv.uncached(f[order], Z[order]) is not None
    assert len(seen) >= 2
    for fr in seen:
        assert np.all(np.diff(fr) < 0)
        # the shape factor, and with it the penalty matrix, is positive
        eps = basics.compute_epsilon(fr, P.PYDRT_COEFF, P.PYDRT_RBF, P.PYDRT_SHAPE)
        assert eps > 0
        M = basics.assemble_M_1(1 / fr, eps, P.PYDRT_RBF)
        assert np.linalg.eigvalsh((M + M.T) / 2).min() > -1e-8


def test_the_peak_fit_takes_as_many_peaks_as_the_drt_has(capsys):
    """pyDRTtools 0.2 stops with "The map-like callable must be of the form f(func, iterable)" when asked
    for more peaks than the DRT has, and the figure 903_EIS_peakdeconv was then left out without a word."""
    f = np.logspace(0.7, 3.5, 30)
    Z = 0.4 + 0.5 / (1 + (1j * 2 * np.pi * f * 2e-3) ** 0.95)          # one arc
    out = P.peak_deconv.uncached(f, Z, n_peaks=4)
    assert out is not None
    said = capsys.readouterr().out
    assert "[note] peak deconvolution" in said and "EIS_DRT_PYDRT_PEAK_NPEAKS" in said
    f2, Z2 = two_arcs()
    assert P.peak_deconv.uncached(f2, Z2, n_peaks=2) is not None


def test_same_result_for_either_input_order():
    f, Z = two_arcs()
    a = P.compute_drt.uncached(f, Z)
    b = P.compute_drt.uncached(f[::-1], Z[::-1])
    assert np.allclose(a["gamma"], b["gamma"]) and a["lambda_reg"] == b["lambda_reg"]
    assert np.all(np.diff(a["res_f"]) > 0) and len(a["res_f"]) == len(a["res_re"]) == f.size
    assert abs(a["R_inf"] - 0.4) < 0.03 and abs(a["R_pol"] - 1.3) < 0.1 and a["rmsd"] < 0.01


def test_every_lambda_fits_and_a_larger_one_is_smoother(capsys):
    f, Z = two_arcs()
    peak, resid = [], []
    for lam in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        d = P.compute_drt.uncached(f, Z, cv_method="custom", reg_param=lam)
        assert d is not None, f"no fit at lambda = {lam:g}"
        assert d["lambda_reg"] == lam and d["lambda_start"] is None
        peak.append(d["gamma"].max())
        resid.append(d["rmsd"])
    assert all(a > b for a, b in zip(peak, peak[1:])), peak        # lower, wider peaks
    assert all(a <= b + 1e-9 for a, b in zip(resid, resid[1:])), resid
    assert "[warn]" not in capsys.readouterr().out


def test_a_blocking_spectrum_with_kilo_ohm_impedance_fits(capsys):
    """A cell at open circuit before any current: almost a capacitor. With the
    wrong frequency order this is the spectrum pyDRTtools could not fit."""
    f = np.logspace(-1, 4.4, 55)
    w = 2 * np.pi * f
    Z = 2.1 + 1.0 / (2.5e-4 * (1j * w) ** 0.72)
    assert abs(Z).max() > 3000
    d = P.compute_drt.uncached(f, Z)
    assert d is not None and d["rmsd"] < 0.1 and d["backend"] == "pydrttools"
    assert "[warn]" not in capsys.readouterr().out


def test_a_failed_fit_says_which_spectrum_and_names_no_other_solver(monkeypatch, capsys):
    runs, _, _ = P._load_pydrt()

    def boom(e, **kw):
        raise ValueError("Rank(A) < p or Rank([P; A; G]) < n")
    monkeypatch.setattr(runs, "simple_run", boom)
    f, Z = two_arcs()
    assert P.compute_drt.uncached(f, Z) is None
    out = capsys.readouterr().out
    assert "[warn] pyDRTtools could not fit one spectrum (46 points, 0.1 Hz to" in out
    assert "lambda by GCV" in out and "no other solver" in out and "simple_run" not in out


def test_exact_search_finds_the_minimum_of_the_same_score(monkeypatch):
    runs, basics, _ = P._load_pydrt()
    param = sys.modules["pyDRTtools.parameter_selection"]
    f, Z = two_arcs()
    lib = P.compute_drt.uncached(f, Z)
    assert lib["lambda_start"] == P.PYDRT_REG
    monkeypatch.setattr(P, "PYDRT_SEARCH", "exact")
    original = basics.optimal_lambda
    exact = P.compute_drt.uncached(f, Z)
    assert basics.optimal_lambda is original                 # put back after the call

    fd, Zd = P._pydrt_order(f, Z)
    eps = basics.compute_epsilon(fd, P.PYDRT_COEFF, P.PYDRT_RBF, P.PYDRT_SHAPE)
    n = fd.size
    A_re = np.zeros((n, n + 1)); A_re[:, 1:] = basics.assemble_A_re(fd, 1 / fd, eps, P.PYDRT_RBF); A_re[:, 0] = 1
    A_im = np.zeros((n, n + 1)); A_im[:, 1:] = basics.assemble_A_im(fd, 1 / fd, eps, P.PYDRT_RBF)
    M = np.zeros((n + 1, n + 1)); M[1:, 1:] = basics.assemble_M_1(1 / fd, eps, P.PYDRT_RBF)

    def score(lam):
        return float(np.ravel(param.compute_GCV(np.log(lam), A_re, A_im, Zd.real, Zd.imag, M,
                                                "Combined Re-Im Data", 0))[0])
    grid = np.logspace(-7, 0, 71)
    best = min(score(x) for x in grid)
    assert score(exact["lambda_reg"]) <= best * (1 + 1e-6)
    assert score(exact["lambda_reg"]) <= score(lib["lambda_reg"])
    assert 1e-7 <= exact["lambda_reg"] <= 1.0


def _run_with(monkeypatch, code):
    """Make `code` the DRT code of the run (edra_eis_drt.solver() answers once per run)."""
    monkeypatch.setattr(E, "_BACKEND", code)
    monkeypatch.setattr(E, "_SOLVER", code)


def test_lambda_left_at_its_start_value_is_reported(monkeypatch):
    _run_with(monkeypatch, "pydrttools")
    fits = [dict(lambda_reg=1e-3, lambda_start=1e-3), dict(lambda_reg=1.004e-3, lambda_start=1e-3),
            dict(lambda_reg=2.4e-5, lambda_start=1e-3), None,
            dict(lambda_reg=1e-3, lambda_start=None)]          # fixed lambda: not counted
    assert E.lambda_stalled(fits) == (2, 3, 1e-3)
    note = E.lambda_stall_note(fits)
    assert "starting value 0.001 for 2 of 3 spectra" in note and "exact" in note
    assert E.lambda_stall_note([fits[2]]) == ""
    _run_with(monkeypatch, "builtin")
    assert E.lambda_stall_note(fits) == ""


def _no_builtin(monkeypatch):
    import edra_electrode_export as X

    def never(*a, **k):
        raise AssertionError("the built-in solver was used in a pyDRTtools run")
    monkeypatch.setattr(E, "_compute_drt_builtin", never)
    monkeypatch.setattr(X, "_compute_drt_tikhonov", never)


def test_lambda_sweep_figure_uses_one_solver(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import edra_si_figures as SI
    _run_with(monkeypatch, "pydrttools")
    _no_builtin(monkeypatch)
    f, Z = two_arcs()
    real = P.compute_drt.uncached

    def sometimes(f_, Z_, cv_method=None, reg_param=None, **kw):
        return None if reg_param == 1e-1 else real(f_, Z_, cv_method=cv_method, reg_param=reg_param)
    monkeypatch.setattr(P, "compute_drt", sometimes)
    log = []
    fig = SI.fig_lambda_sensitivity(f, Z, log_fn=log.append)
    assert len(fig.axes[0].lines) == 3
    assert any("[warn] 952_lambda_sensitivity: no DRT at lambda = 0.1" in s for s in log)      # left out, not filled in
    plt.close(fig)


def test_every_drt_of_a_run_is_made_with_the_chosen_code(monkeypatch):
    """With pyDRTtools chosen, the results, the lambda sweep (figures 901 and 952), the
    DRT from the real and from the imaginary part, and the quality check of a
    three-electrode cell all come from pyDRTtools: the built-in solver is never called."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import edra_electrode_export as X
    _run_with(monkeypatch, "pydrttools")
    _no_builtin(monkeypatch)
    f, Z = two_arcs()
    d = E.compute_drt(f, Z)
    assert d is not None and d["backend"].lower() == "pydrttools" and X.drt_code() == "pydrttools"
    # the sweep: one pyDRTtools fit per lambda, each at that fixed lambda
    scan = E.drt_lambda_scan(f, Z, [1e-4, 1e-3, 1e-2])
    assert [lam for lam, _, _ in scan] == [1e-4, 1e-3, 1e-2]
    assert all(c["backend"].lower() == "pydrttools" and float(c["lambda_reg"]) == pytest.approx(lam)
               for lam, _, c in scan)
    assert scan[0][1] < scan[2][1]                                           # less smoothing fits closer
    # figure 901: drawn from that sweep, and it marks the lambda pyDRTtools chose for the results
    sweep = pd.DataFrame({"freq/Hz": f, "Re(Z)/Ohm": Z.real, "-Im(Z)/Ohm": -Z.imag})
    fig = E._fig_lambda_scan(pd.DataFrame({"elapsed_h": [1.5]}), [d], [sweep])
    try:
        assert "pyDRTtools" in fig.axes[0].get_title() and len(fig.axes[0].lines) == len(E._lambda_grid())
        labels = [t.get_text() for ax in fig.axes for t in (ax.get_legend().get_texts() if ax.get_legend() else [])]
        assert any("chosen by GCV" in t for t in labels)
    finally:
        plt.close(fig)
    # the DRT from each part of the data (the Re / Im consistency check of the export)
    parts = {part: X.compute_drt(f, Z, part=part) for part in ("combined", "re", "im")}
    assert all(v is not None and v["backend"].lower() == "pydrttools" and v["part"] == part
               for part, v in parts.items())
    assert np.isnan(parts["im"]["R_inf"]) and np.isfinite(parts["re"]["R_inf"])
    rp = [parts[k]["R_pol"] for k in ("combined", "re", "im")]
    assert max(rp) - min(rp) < 0.05 * np.mean(rp)                            # one gamma: the three agree
    assert "pyDRTtools" in " ".join(X.drt_method_lines(1e-3, 10, 0, 1))
    # a spectrum pyDRTtools cannot fit has no DRT; nothing else fills in
    monkeypatch.setattr(P, "compute_drt", lambda *a, **k: None)
    assert E.compute_drt(f, Z) is None and X.compute_drt(f, Z, part="re") is None


def test_the_built_in_solver_is_used_when_it_is_the_choice(monkeypatch):
    import edra_electrode_export as X
    _run_with(monkeypatch, "builtin")

    def never(*a, **k):
        raise AssertionError("pyDRTtools was used in a run of the built-in solver")
    monkeypatch.setattr(P, "compute_drt", never)
    f, Z = two_arcs()
    assert str(E.compute_drt(f, Z).get("backend", "builtin")).lower() != "pydrttools" and X.drt_code() == "builtin"
    assert len(E.drt_lambda_scan(f, Z, [1e-3, 1e-2])) == 2
    assert X.compute_drt(f, Z, part="im") is not None
    assert "built-in solver" in " ".join(X.drt_method_lines(1e-3, 10, 0, 1))


def test_off_typed_without_quotes_selects_no_spectrum():
    """`off` without quotes is false to YAML. The choice of spectra took a word or
    a list, and a boolean stopped every extra DRT figure of the run with
    "'bool' object is not iterable"."""
    import edra_electrode_export as X
    import edra_three_electrode as T
    for select in (P._select_loops, X._select_loops, T._select_fig_loops):
        assert select(5, False) == [] and select(5, "off") == [], select.__module__
        assert select(5, True) == [0, 2, 4] and select(5, "representative") == [0, 2, 4], select.__module__
        assert select(5, [1, 5]) == [0, 4] and select(5, "all") == [0, 1, 2, 3, 4], select.__module__
    assert P._select_loops(5, None) == [] and P._select_loops(5, 3) == [2] and P._select_loops(5, 9) == []
