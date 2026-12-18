"""The circuit fit of the per-electrode exports (edra_electrode_export.fit_ecm)."""
import numpy as np


def _spectrum(tail):
    f = np.logspace(-1, 5, 61)
    jw = 2j * np.pi * f
    Z = 0.25 + 0.25 / (1 + 0.25 * 2e-3 * jw ** 0.9) + 0.30 / (1 + 0.30 * 0.05 * jw ** 0.9)
    if tail:                                    # a slow drift: a little capacitive rise at the lowest frequencies
        Z = Z + 1.0 / (300.0 * jw ** 0.9)
    rng = np.random.default_rng(4)
    return f, Z * (1 + 0.01 * rng.standard_normal(f.size)) + 0.01j * np.abs(Z) * rng.standard_normal(f.size)


def test_an_arc_that_runs_to_its_bound_is_left_out(monkeypatch):
    """A DRT peak below the lowest measured frequency seeds an arc whose
    resistance the data cannot give: it runs to the bound of the fit (10 kOhm)
    and would make the polarisation resistance of that spectrum meaningless."""
    monkeypatch.setenv("EDRA_FIT_CACHE", "0")
    import edra_electrode_export as X
    f, Z = _spectrum(tail=True)
    peaks = [dict(tau=4e-4, gamma=0.25), dict(tau=1.2e-2, gamma=0.30), dict(tau=30.0, gamma=0.05)]
    fit = X.fit_ecm(f, Z, n_arcs="auto", drt=dict(peaks=peaks))
    R = [a[0] for a in fit["arcs"]]
    assert fit["n_arcs"] == 2 and max(R) < 1.0, R
    assert abs(sum(R) - 0.55) < 0.05 and fit["rmsd_pct"] < 3.0


def test_a_spectrum_at_rest_keeps_its_open_arc(monkeypatch):
    """At open circuit the electrode is nearly blocking: the open arc is the
    spectrum, and the fit without it would be far worse."""
    monkeypatch.setenv("EDRA_FIT_CACHE", "0")
    import edra_electrode_export as X
    f = np.logspace(-1, 5, 61)
    jw = 2j * np.pi * f
    Z = 0.25 + 0.5 / (1 + 0.5 * 1e-3 * jw ** 0.9) + 1.0 / (0.02 * jw ** 0.9)
    peaks = [dict(tau=2e-4, gamma=0.5), dict(tau=50.0, gamma=5.0)]
    fit = X.fit_ecm(f, Z, n_arcs="auto", drt=dict(peaks=peaks))
    assert fit["n_arcs"] == 2 and max(a[0] for a in fit["arcs"]) > 100.0
    assert fit["rmsd_pct"] < 3.0
