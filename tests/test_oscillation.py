"""What counts as an oscillation of the selectivity (engine/edra_oscillation.py).

A cycle is a rise of the FE of H2 that comes back, on a load that was not
interrupted. A step up that stays up, and the bump after a set of
voltammograms, are the answer of the cell to the procedure: they are kept as
controls with the reason, and no period or cycle figure is made from them."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import edra_oscillation as O  # noqa: E402


def _bumps(centres, t_end=60.0, width=0.5, height=12.0, drift=0.05):
    """FE of H2 every 0.15 h: a slowly rising baseline with a bump (up and back) at each centre."""
    t = np.arange(0.0, t_end, 0.15)
    y = 4.0 + drift * t
    for c in centres:
        y = y + height * np.exp(-0.5 * ((t - c) / width) ** 2)
    return t, y + 0.05 * np.sin(37.0 * t)


def _steps(edges, t_end=22.0, step=4.0, decay=0.15):
    """FE of H2 that jumps at each edge and stays up, relaxing only a little: what a set of
    voltammograms between two holds does to a cell that is degrading."""
    t = np.arange(0.0, t_end, 0.2)
    y = np.full_like(t, 4.0)
    for e in edges:
        after = t >= e
        y[after] += step * (1.0 - decay * (1.0 - np.exp(-(t[after] - e) / 0.3)))
    return t, y + 0.05 * np.sin(31.0 * t)


def test_a_rise_that_comes_back_is_a_cycle_and_gives_the_period():
    t, y = _bumps([10.0, 25.0, 40.0])
    cyc, period = O.detect_cycles(t, y)
    real = cyc[~cyc["is_control"]]
    assert len(real) == 3 and period == pytest.approx(15.0, abs=0.3)
    assert (real["rise"] > 5).all() and (real["recovery"] > 5).all() and (real["why_not"] == "").all()
    assert np.allclose(real["t_peak"], [10.0, 25.0, 40.0], atol=0.2)


def test_a_step_up_that_stays_up_is_not_a_cycle():
    """Without knowing the procedure: the FE rises and does not come back, so it is a change of level."""
    t, y = _steps(np.arange(1.5, 21.0, 1.5))
    cyc, period = O.detect_cycles(t, y)
    assert len(cyc) and cyc["is_control"].all() and np.isnan(period)
    assert set(cyc["why_not"]) <= {O.WHY_NO_RETURN, O.WHY_SMALL, O.WHY_EDGE}
    assert (cyc["why_not"] == O.WHY_NO_RETURN).any()


def test_a_bump_after_an_interruption_is_not_a_cycle():
    """A real-looking bump is still not an oscillation when the hold was interrupted just before it."""
    centres = [6.0, 12.0, 18.0]
    t, y = _bumps(centres, t_end=24.0)
    free, _ = O.detect_cycles(t, y)
    assert (~free["is_control"]).sum() == 3                          # counted when nothing is known about the load
    gaps = [(c - 0.9, c - 0.7) for c in centres]                     # a set of voltammograms before each
    cyc, period = O.detect_cycles(t, y, interruptions=gaps, settle_h=0.25)
    assert cyc["is_control"].all() and np.isnan(period)
    assert (cyc["why_not"] == O.WHY_INTERRUPTED).all()
    # an interruption far from a bump does not touch it
    cyc, _ = O.detect_cycles(t, y, interruptions=[(8.5, 8.7)], settle_h=0.25)
    assert (~cyc["is_control"]).sum() == 3


def test_a_peak_at_the_edge_of_the_record_is_a_control():
    t, y = _bumps([0.3, 20.0], t_end=40.0)
    cyc, _ = O.detect_cycles(t, y)
    edge = cyc[cyc["t_peak"] < 1.0]
    assert len(edge) == 1 and bool(edge["is_control"].iloc[0]) and edge["why_not"].iloc[0] == O.WHY_EDGE
    assert (~cyc["is_control"]).sum() == 1


def _part(kind, start_min, end_min, control="current", level=500.0):
    t0 = pd.Timestamp("2026-06-11 09:00:00")
    return SimpleNamespace(kind=kind, control=control, level=level,
                           t_start=t0 + pd.Timedelta(minutes=start_min), t_end=t0 + pd.Timedelta(minutes=end_min))


def test_interruptions_are_read_from_the_procedure():
    t0 = pd.Timestamp("2026-06-11 09:00:00")
    parts = [
        _part("hold", 0, 85), _part("spectrum", 85, 87),             # the series: 500 mA, then its spectrum
        _part("cv", 87, 95, control="potential", level=np.nan),      # voltammograms: away
        _part("rest", 95, 95.05, control="open circuit"),            # 3 s: too short to count
        _part("hold", 95.1, 180), _part("spectrum", 180, 182),
        _part("rest", 182, 202, control="open circuit"),             # 20 min at rest: away
        _part("hold", 202, 290, level=250.0),                        # another current: away
        _part("hold", 290, 380), _part("spectrum", 380, 382),
        _part("lsv", 500, 505, control="potential"),                 # after the last spectrum: not counted
    ]
    gaps = O.interruptions(parts, "current", 500.0, t0, t0 + pd.Timedelta(minutes=382), t0)
    assert len(gaps) == 2
    assert gaps[0] == pytest.approx((87 / 60, 95 / 60), abs=1e-6)
    assert gaps[1] == pytest.approx((182 / 60, 290 / 60), abs=1e-6)
    # a spectrum at the level of the series, and a short rest on its own, leave the cell where it was
    quiet = [_part("hold", 0, 85), _part("spectrum", 85, 87), _part("rest", 87, 87.05, control="open circuit"),
             _part("hold", 87.1, 170)]
    assert O.interruptions(quiet, "current", 500.0, t0, t0 + pd.Timedelta(minutes=170), t0) == []
    assert O.interruptions(None, "current", 500.0, t0, t0, t0) == []


def test_the_video_is_about_any_series_and_as_long_as_it():
    """The title does not promise oscillations, and the time axis is that of the series: 70 h was the length
    of one experiment, and a 22 h run was drawn on it."""
    from edra import config
    v = config.load()
    assert v["OSC_ANIM_TITLE"] == "Tracking resistances with operando DRT"
    assert v["OSC_ANIM_T_MAX_H"] is None
    src = (ROOT / "engine" / "edra_oscillation.py").read_text(encoding="utf-8")
    assert "the series ends before the cap" in src and "oscillatory" not in src.lower()


def test_the_oscillation_figures_show_each_thing_once():
    """One set of figures: the overview, the DRT around each cycle with what the peak changed, and the
    windows of time around each cycle. The pictures that repeated them are no longer drawn; their numbers
    are still written."""
    import edra_oscillation as O
    import figure_guide as G
    for gone in ("fig_window", "fig_control_index", "fig_degradation", "fig_arc_growth", "dimensionless_numbers"):
        assert not hasattr(O, gone), gone
    src = (ROOT / "engine" / "edra_oscillation.py").read_text(encoding="utf-8")
    for table in ("701_degradation_metrics.csv", "702_arc_growth_per_cycle.csv", "702_DRT_peak_tracks.csv",
                  "702_DRT_peak_shift_table.txt", "701_oscillation_summary.txt"):
        assert table in src, table
    for name in ("701_oscillation_overview", "702_DRT_peak_shift", "703_oscillation_cycle01"):
        e = G.entry(name)
        assert e is not None and not e.old and not e.extra and e.topic == "Oscillations", name
    assert G.is_extra("752_hold_evolution_000.0-006.0h") and G.is_extra("751_oscillation_frequency")
    for name in ("72_degradation", "71_arc_growth", "73_control_index", "78_oscillation_window_01", "S5b_peak_metrics"):
        assert G.entry(name).old, name                                             # earlier runs still open
    for name in ("903_EIS_peakdeconv_loop01", "902_EIS_credible_loop16"):
        assert G.entry(name) is not None and not G.entry(name).old, name
    assert not G.is_extra("72_degradation") and G.is_extra("48_EIS_fit_loop01")


def test_the_periodogram_stays_within_what_the_sampling_can_show(monkeypatch):
    """A slowly drifting series sampled every 0.37 h has no period of 0.37 h: the shortest period tried
    is two sampling intervals, and a straight line is taken out before the periodogram is made."""
    monkeypatch.setenv("EDRA_FIT_CACHE", "0")
    step = 0.37
    t = np.arange(0.0, 74.0, step)
    rng = np.random.default_rng(3)
    drift = 0.2 + 0.004 * t + 0.002 * rng.standard_normal(t.size)
    S = O.oscillation_spectrum(t, drift, n_perm=20, n_freq=400)
    assert S["period_h"].min() == pytest.approx(2 * step) and S["best_period_h"] > 2 * step
    # the drift alone is not a period: without it nothing clears the threshold by much
    assert S["peak_power"] < 0.2
    # a real period on top of the drift is found, whichever order the samples come in
    y = drift + 0.05 * np.sin(2 * np.pi * t / 12.0)
    order = rng.permutation(t.size)
    S = O.oscillation_spectrum(t[order], y[order], n_perm=20, n_freq=400)
    assert S["best_period_h"] == pytest.approx(12.0, rel=0.05) and S["peak_power"] > S["threshold"]
    assert S["n_cycles"] == pytest.approx(S["span_h"] / S["best_period_h"])


def test_unevenly_spaced_peaks_are_not_given_one_period(monkeypatch):
    """Peaks 8, 12 and 25 h apart have a mean interval, not a period: the figure and the summary say so."""
    monkeypatch.setenv("EDRA_FIT_CACHE", "0")
    C = pd.DataFrame(dict(t_peak=[14.65, 23.13, 35.22, 59.97, 70.0], is_control=[False] * 4 + [True]))
    gaps = O.peak_spacing(C)
    assert gaps == pytest.approx([8.48, 12.09, 24.75]) and O.even_spacing(gaps) is False
    assert O.even_spacing([10.0, 10.5, 9.8]) is True
    # one interval says nothing about evenness, and no cycle gives no interval
    assert O.even_spacing(O.peak_spacing(C.iloc[:2])) is None
    assert O.peak_spacing(C.iloc[4:]).size == 0 and O.peak_spacing(C.iloc[:0]).size == 0
    import matplotlib
    matplotlib.use("Agg")
    t = np.arange(0.0, 74.0, 0.37)
    fe = pd.DataFrame(dict(t_h=t, FE_H2=5 + sum(15 * np.exp(-0.5 * ((t - c) / 0.5) ** 2) for c in C.t_peak[:4])))
    fe["FE_CO"] = 95 - fe.FE_H2
    C = C.assign(amplitude=15.0)
    B = pd.DataFrame({"w_R": 0.2 + 0.01 * np.sin(t)})
    fig = O.fig_frequency(fe, C, 15.1, t, B, [(1.0, 10.0, "w")])
    words = " ".join(x.get_text() for x in fig.texts)
    assert "4 peaks counted, 8.5–24.8 h apart" in words and "no single period describes this series" in words
    assert "cycles;" not in words                                   # the record is not counted in periods it does not have
    titles = [a.get_title(loc="left") for a in fig.axes]
    assert any(x.startswith("(c)  Peak to peak:  mean interval 15.11 h") for x in titles)
    assert "(b)  Resistance of each frequency window" in titles
    matplotlib.pyplot.close(fig)
    # without a cycle there is no panel of intervals, and a periodogram without a peak above the level of
    # shuffled values is said to show no period
    rng = np.random.default_rng(1)
    flat = pd.DataFrame(dict(t_h=t, FE_H2=5 + 0.2 * rng.standard_normal(t.size), FE_CO=90 + 0.2 * rng.standard_normal(t.size)))
    fig = O.fig_frequency(flat, C.iloc[:0], np.nan, t, B, [(1.0, 10.0, "w")])
    words = " ".join(x.get_text() for x in fig.texts)
    assert "0 peaks counted as a cycle" in words and "no period stands out" in words
    assert [a.get_title(loc="left")[:3] for a in fig.axes] == ["(a)", "(b)"]
    assert fig.get_size_inches()[1] < 5
    matplotlib.pyplot.close(fig)
