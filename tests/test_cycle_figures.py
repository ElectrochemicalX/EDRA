"""The figures of an oscillating series (engine/edra_cycle_figures.py), and the
rule they follow: a frequency window is named by its frequencies, never by a
process.

    703_oscillation_cycleNN   one row per window of time around a cycle: the
                             Nyquist plots with their fits, the DRT, and the
                             voltage with the Faradaic efficiencies
    702_DRT_peak_shift        the DRT before, at and after each peak, and what
                             the peak changed in each frequency window
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import edra_cycle_figures as CF  # noqa: E402

WINDOWS = [(0.1, 2.0, "0.1–2 Hz", "#c5b085"), (2.0, 20.0, "2–20 Hz", "#8b6914"),
           (20.0, 250.0, "20–250 Hz", "#7fb2b2"), (250.0, 1e4, "≥ 250 Hz", "#006d68")]
ARCS = [(0.35, 800.0), (0.50, 60.0), (0.25, 5.0), (0.15, 0.5)]          # resistance (ohm cm2), frequency (Hz)
PEAK_H = 35.2


def _grow(t):
    """The two middle arcs grow around the peak of the cycle and come back."""
    return 1.0 + 0.6 * np.exp(-((t - PEAK_H) / 0.5) ** 2)


def _spectrum(t):
    f = np.logspace(4, -1, 40)
    a = _grow(t)
    scale = [1.0, a, a, 1.0]
    z = 0.9 + sum(r * s / (1 + (1j * f / fc) ** 0.85) for (r, fc), s in zip(ARCS, scale))
    fd = np.logspace(-1, 4, 160)
    g = sum(r * s * np.exp(-0.5 * ((np.log10(fd) - np.log10(fc)) / 0.25) ** 2) for (r, fc), s in zip(ARCS, scale))
    return dict(t=t, re=z.real, im=-z.imag, fit_re=z.real, fit_im=-z.imag, f=fd, g=g)


@pytest.fixture()
def series():
    spectra = [_spectrum(t) for t in np.arange(30.2, 38.0, 0.35)]
    tf = np.arange(30.0, 38.5, 0.25)
    bump = 30.0 * np.exp(-((tf - PEAK_H) / 0.5) ** 2)
    fe = pd.DataFrame({"t": tf, "FE_CO": 92.0 - bump, "FE_H2": 6.0 + bump})
    tv = np.linspace(30.0, 38.5, 800)
    volt = (tv, 3.2 + 0.25 * np.exp(-((tv - PEAK_H) / 0.5) ** 2))
    return spectra, fe, volt


def test_the_windows_of_a_cycle_lie_on_the_grid_of_the_series():
    """Two windows before the one with the peak and one after, as in the supplementary figure; the same
    windows whatever the cycle, so that a window of the whole-series pages and of a cycle figure agree."""
    assert CF.rows_around(35.22, 1.5) == [(31.5, 33.0), (33.0, 34.5), (34.5, 36.0), (36.0, 37.5)]
    assert CF.rows_around(1.0, 1.5) == [(0.0, 1.5), (1.5, 3.0)]                     # nothing before the series
    assert CF.rows_around(59.9, 1.5, t_first=0.0, t_last=60.4) == [(55.5, 57.0), (57.0, 58.5), (58.5, 60.0), (60.0, 61.5)]
    assert CF.rows_around(59.9, 1.5, t_first=0.0, t_last=59.95)[-1] == (58.5, 60.0)  # nor after it
    assert CF.rows_around(10.0, 2.0, before=1, after=0) == [(8.0, 10.0), (10.0, 12.0)]


def test_one_row_per_window_with_the_three_panels_of_the_supplementary_figure(series):
    spectra, fe, volt = series
    rows = CF.rows_around(PEAK_H, 1.5)
    fig = CF.window_rows(rows, spectra, fe=fe, volt=volt, bands=WINDOWS)
    try:
        w, h = fig.get_size_inches() * 25.4
        assert w == pytest.approx(183.0, abs=0.1)                                   # the page of the paper figures
        nyq = [ax for ax in fig.axes if "Z''" in ax.get_ylabel()]
        drt = [ax for ax in fig.axes if "gamma" in ax.get_ylabel()]
        vlt = [ax for ax in fig.axes if ax.get_ylabel() == "cell voltage (V)"]
        fes = [ax for ax in fig.axes if ax.get_ylabel() == "FE (%)"]
        assert len(nyq) == len(drt) == len(vlt) == len(fes) == 4
        # the rows share their limits, so that they can be compared by eye, and a semicircle is one
        assert len({ax.get_xlim() for ax in nyq}) == 1 and len({ax.get_ylim() for ax in drt}) == 1
        assert all(ax.get_aspect() == 1.0 for ax in nyq) and all(ax.get_xscale() == "log" for ax in drt)
        assert [ax.texts[0].get_text() for ax in nyq] == ["31.5–33 h", "33–34.5 h", "34.5–36 h", "36–37.5 h"]
        # every spectrum of a window: its points, its fit and a mark at its time on the voltage panel
        for (a, b), an, av in zip(rows, nyq, vlt):
            n = sum(a <= s["t"] < b for s in spectra)
            points = [ln for ln in an.lines if ln.get_linestyle() == "None"]
            fits = [ln for ln in an.lines if ln.get_linestyle() == "-" and len(ln.get_xdata()) > 2]
            marks = [ln for ln in av.lines if ln.get_marker() == "v"]
            assert len(points) == len(fits) == len(marks) == n > 0
            assert av.get_xlim() == pytest.approx((a - 0.25, b + 0.25))
        # the frequency windows are shaded in their colours, and time is the colour of every curve
        shades = {matplotlib.colors.to_hex(p.get_facecolor()) for p in drt[0].patches}
        assert shades == {c for *_x, c in WINDOWS}
        first, last = nyq[0].lines[1].get_markerfacecolor(), nyq[-1].lines[-2].get_markerfacecolor()
        assert matplotlib.colors.to_hex(first) != matplotlib.colors.to_hex(last)
        # the products in their colours, the voltage in black
        assert {matplotlib.colors.to_hex(ln.get_color()) for ln in fes[0].lines} == {"#a61c3c", "#8e44ad"}
        legends = [[t.get_text() for t in lg.get_texts()] for lg in fig.legends]
        assert ["measured", "fit"] in legends and ["cell voltage", "CO FE", "H$_2$ FE"] in legends
        letters = sorted(t.get_text() for t in fig.texts if t.get_fontweight() == "bold")
        assert letters == ["a", "b", "c", "d"]
    finally:
        plt.close(fig)


def test_a_window_without_spectra_is_left_out_and_data_may_be_missing(series):
    spectra, fe, volt = series
    fig = CF.window_rows([(0.0, 1.5), (31.5, 33.0)], spectra, fe=fe, volt=volt, bands=WINDOWS)
    assert sum("Z''" in ax.get_ylabel() for ax in fig.axes) == 1                    # one row: the window with spectra
    assert not [t for t in fig.texts if t.get_fontweight() == "bold"]               # and no letter on a single row
    plt.close(fig)
    assert CF.window_rows([(0.0, 1.5)], spectra, fe=fe, volt=volt, bands=WINDOWS) is None
    # a half-cell without gas analysis and without a recorded hold: the spectra and the DRT are drawn
    bare = [dict(s, fit_re=None, fit_im=None) for s in spectra]
    fig = CF.window_rows([(34.5, 36.0)], bare, fe=None, volt=None, bands=WINDOWS, volt_label="$E$ (V)")
    assert not [ax for ax in fig.axes if ax.get_ylabel() == "FE (%)"]
    assert [[t.get_text() for t in lg.get_texts()] for lg in fig.legends] == [["measured", "fit"]]
    plt.close(fig)


def _tables(spectra):
    t = np.array([s["t"] for s in spectra])
    grid = spectra[0]["f"]
    G = np.vstack([s["g"] for s in spectra])
    B = {}
    for lo, hi, name, _c in WINDOWS:
        m = (grid >= lo) & (grid < hi)
        B[name + "_R"] = np.array([np.trapezoid(g[m], np.log(grid[m])) for g in G])
        B[name + "_fc"] = np.exp((G[:, m] * np.log(grid[m])).sum(axis=1) / G[:, m].sum(axis=1))
    return t, grid, G, B


def test_what_the_peak_of_a_cycle_changed(series):
    """Each window at the peak against the mean of before and after: the two middle windows grew, the
    outer two did not, and the total is their sum with the ohmic resistance."""
    spectra, _fe, _volt = series
    t, _grid, _G, B = _tables(spectra)
    cycles = pd.DataFrame({"label": [1], "t_before": [PEAK_H - 0.9], "t_peak": [PEAK_H], "t_after": [PEAK_H + 0.9]})
    names = [(lo, hi, nm) for lo, hi, nm, _c in WINDOWS]
    r_inf = 0.18 + 0.02 * np.exp(-((t - PEAK_H) / 0.5) ** 2)
    [c] = CF.cycle_changes(cycles, t, B, names, r_inf)
    assert c["label"] == 1 and c["t_peak"] == PEAK_H
    assert c["dR"]["2–20 Hz"] > 0.05 and c["dR"]["20–250 Hz"] > 0.1
    assert abs(c["dR"]["≥ 250 Hz"]) < 0.02 and abs(c["dR"]["0.1–2 Hz"]) < 0.02
    assert c["dR_inf"] == pytest.approx(0.02, abs=0.004)
    assert c["dR_tot"] == pytest.approx(sum(c["dR"].values()) + c["dR_inf"])
    assert set(c["dfc_pct"]) == {nm for _lo, _hi, nm in names}
    [d] = CF.cycle_changes(cycles, t, B, names, None)                               # no ohmic resistance given
    assert np.isnan(d["dR_inf"]) and d["dR_tot"] == pytest.approx(sum(d["dR"].values()))


def test_the_peak_shift_figure_shows_the_drt_and_the_changes(series):
    spectra, fe, _volt = series
    t, grid, G, B = _tables(spectra)
    cycles = pd.DataFrame({"label": [1, 2], "t_before": [PEAK_H - 0.9, 36.1], "t_peak": [PEAK_H, 36.8],
                           "t_after": [PEAK_H + 0.9, 37.5]})
    names = [(lo, hi, nm) for lo, hi, nm, _c in WINDOWS]
    colours = [c for *_x, c in WINDOWS]
    fig = CF.peak_shift(cycles, t, grid, G, B, names, colours, R_inf=np.full(len(t), 0.18),
                        fe=fe.rename(columns={"t": "t_h"}), k=1.0)
    try:
        assert fig.get_size_inches()[0] * 25.4 == pytest.approx(183.0, abs=0.1)
        drt = [ax for ax in fig.axes if ax.get_xscale() == "log"]
        bars = [ax for ax in fig.axes if ax.get_xscale() != "log"]
        assert len(drt) == 2 and len(bars) == 2                                    # a panel per cycle, and two of bars
        # before in grey, the peak in black, after dashed: the line styles of the manuscript
        lines = [ln for ln in drt[0].lines if len(ln.get_xdata()) == len(grid)]
        assert [matplotlib.colors.to_hex(ln.get_color()) for ln in lines] == ["#9e9e9e", "#000000", "#555b66"]
        assert lines[2].get_linestyle() == "--" and lines[0].get_linestyle() == lines[1].get_linestyle() == "-"
        assert "cycle 1" in drt[0].texts[0].get_text() and "35.2 h" in drt[0].texts[0].get_text()
        assert "H$_2$ FE" in drt[0].texts[0].get_text()
        # four windows, the ohmic resistance and the total for each of the two cycles
        assert len(bars[0].patches) == 6 * 2 and len(bars[1].patches) == 4 * 2
        assert "change at the peak" in bars[0].get_ylabel() and bars[1].get_ylabel() == "change at the peak (%)"
        total = max(bars[0].patches, key=lambda p: p.get_height())
        assert matplotlib.colors.to_hex(total.get_facecolor()) == "#000000"         # the total is the largest: in black
        legend = [t.get_text() for t in fig.legends[0].get_texts()]
        assert legend[1] == "at the peak" and legend[3:7] == [nm for _lo, _hi, nm in names]
        assert sorted(t.get_text() for t in fig.texts if t.get_fontweight() == "bold") == ["a", "b", "c"]
    finally:
        plt.close(fig)
    assert CF.peak_shift(cycles.iloc[:0], t, grid, G, B, names, colours) is None    # no cycle: no figure


def test_no_window_and_no_peak_is_given_the_name_of_a_process():
    """What a frequency window means in a cell is for the researcher to decide: the defaults name none,
    and the options that did are no longer options."""
    from edra import config
    v = config.load()
    assert all("role" not in w for w in v["OSC_FIXED_BANDS"])
    assert [w["label"] for w in v["OSC_FIXED_BANDS"]] == ["0.1-2 Hz", "2-20 Hz", "20-250 Hz", ">=250 Hz"]
    for gone in ("EIS_PROCESS_LABELS_ON", "EIS_PROCESS_BANDS", "EIS_PROCESS_CORRELATION", "OSC_BAND_ROLES",
                 "OSC_FEED_SCCM", "OSC_GDL_THICKNESS_UM", "EIS_DRT_PYDRT_ARCOVERLAY_LOOPS", "OSC_WINDOW_PER_CYCLE"):
        assert gone in config.RETIRED and gone not in v, gone
    # a settings file of an earlier version still loads, and says what became of the options
    user, notes = config.modernise({"EIS_PROCESS_BANDS": [[0, 10, "CO2 mass transport", "P1"]], "OSC_WINDOW_PAD_H": 1.0,
                                    "EIS_REPORT_ASR": True})
    assert user == {"EIS_REPORT_ASR": True} and len(notes) == 2 and "names of processes" in notes[0]
    # the windows of a run without labels are named by their frequencies, not numbered
    import edra_oscillation as O
    grid = np.logspace(-1, 4, 200)
    named = O.resolve_fixed_bands(grid, [{"f_min_hz": 0.1, "f_max_hz": 2.0}, {"f_min_hz": 2.0, "f_max_hz": None}],
                                  log_fn=lambda *_: None)
    assert [nm for _lo, _hi, nm in named] == [O._range_name(0.1, 2.0), O._range_name(2.0, 1e4)]
    assert not any(nm.startswith("P") for _lo, _hi, nm in named)
    assert O._FIXED_BAND_ROLES is None                                              # and no second line in the video
    O.resolve_fixed_bands(grid, None, log_fn=lambda *_: None)
    # nothing the engine draws or writes carries the names the earlier versions used
    words = ("mass transport", "gas transport", "liquid film", "charge transfer (", "ionic transport", "cathodic HER",
             "ion conduction", "CL/membrane contact")
    for mod in ("edra_oscillation.py", "edra_pydrt.py", "edra_eis_drt.py", "edra_spectrum_figure.py",
                "edra_ecm_selected.py", "edra_cycle_figures.py", "edra_si_figures.py", "edra_hold_windows.py"):
        src = (ROOT / "engine" / mod).read_text(encoding="utf-8")
        assert not [w for w in words if w.lower() in src.lower()], mod


def test_a_pause_in_the_record_is_a_gap_in_the_voltage_not_a_line(series):
    """The line of the voltage runs through the two minutes of a spectrum, when the load stays on, and
    stops where the record pauses for longer: nothing was measured there."""
    spectra, fe, (tv, vv) = series
    keep = ~(((tv > 32.00) & (tv < 32.04)) | ((tv > 35.0) & (tv < 35.3)))          # 2.4 min and 18 min without data
    rows = CF.rows_around(PEAK_H, 1.5)
    fig = CF.window_rows(rows, spectra, fe=fe, volt=(tv[keep], vv[keep]), bands=WINDOWS)
    try:
        vlt = [ax for ax in fig.axes if ax.get_ylabel() == "cell voltage (V)"]
        lines = [next(ln for ln in ax.lines if ln.get_marker() != "v") for ax in vlt]
        gaps = [int(np.isnan(ln.get_xdata()).sum()) for ln in lines]
        assert gaps == [0, 0, 1, 0]                                                # only the long pause, in its window
        t = lines[2].get_xdata()
        i = int(np.flatnonzero(np.isnan(t))[0])
        assert t[i - 1] <= 35.0 and t[i + 1] >= 35.3
    finally:
        plt.close(fig)


def test_the_voltage_of_the_windows_comes_from_the_holds():
    """All the holds on one clock; a full cell is shown by the size of its voltage, a half-cell with its sign."""
    import edra_hold_windows as H
    t0 = pd.Timestamp("2026-01-01 00:00:00")

    def hold(start_s, n):
        s = start_s + 2.0 * np.arange(n)
        return pd.DataFrame({"datetime": t0 + pd.to_timedelta(s, unit="s"), "<Ewe>/V": -3.0 - 1e-5 * s})

    traces = [hold(0, 300), hold(900, 300), None, hold(4000, 300)]
    spectra, fe, volt, label, unit = H._figure_inputs([], [], None, np.array([0.0, 0.25, 0.9, 1.1]), traces, t0, None)
    assert spectra == [] and fe is None and label == "cell voltage (V)"
    t, e = volt
    assert len(t) == len(e) == 900 and np.isfinite(t).all() and np.all(np.diff(t) > 0)
    assert t[0] == 0.0 and t[-1] == pytest.approx((4000 + 2 * 299) / 3600.0) and np.min(e) > 0
    _s, _f, volt, label, _u = H._figure_inputs([], [], None, np.array([0.0]), traces[:1], t0, None, is_halfcell=True)
    assert np.max(volt[1]) < 0 and label == r"$E$ (V)"
