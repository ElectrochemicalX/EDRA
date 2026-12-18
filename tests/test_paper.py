"""edra/paper.py and natstyle.py: Nature-style figures of a long hold."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edra import natstyle as ns, paper as P

WIN = ns.WINDOWS
PEAKS = [(0.5, "0.1–2 Hz"), (6.0, "2–20 Hz"), (70.0, "20–250 Hz"), (450.0, "0.25–2 kHz")]


def _h2(t):
    """H2 FE with two transitions, at 10 h and 25 h."""
    return 6 + 20 * np.exp(-((t - 10.0) / 0.45) ** 2) + 34 * np.exp(-((t - 25.0) / 0.5) ** 2)


def _hold(tmp_path, n=120, hours=30.0, transitions=True) -> P.Hold:
    area = 5.0
    f = np.logspace(np.log10(0.05), np.log10(2000), 160)
    t = np.linspace(0.5, hours, n)
    h2 = _h2(t) if transitions else np.full(n, 6.0)
    spectra, rows = {}, []
    for i in range(n):
        up = (h2[i] - 6) / 30                               # slow window grows, charge transfer shrinks
        amp = {"0.1–2 Hz": 0.5 + 0.9 * up, "2–20 Hz": 0.5, "20–250 Hz": 0.5 - 0.25 * up, "0.25–2 kHz": 0.3}
        g = sum(amp[lab] * np.exp(-(np.log(f / fc) / 0.7) ** 2) for fc, lab in PEAKS)
        a = np.c_[f, 1 / (2 * np.pi * f), g, (f >= 0.1).astype(float)]
        spectra[i + 1] = a
        row = dict(loop=i + 1, t=t[i], R_inf=1.3 - 0.2 * up, V=-2.9 - 0.15 * up, H2=h2[i], CO=92 - h2[i])
        for lab, lo, hi in WIN:
            row[lab] = P.band_resistance(a, lo, hi)
        rows.append(row)
    drt = pd.DataFrame(rows)
    labs = [w[0] for w in WIN]
    drt["R_sum"] = drt[labs].sum(axis=1)
    drt["R_tot"] = drt["R_sum"] + drt["R_inf"]
    tf = np.arange(0.0, hours, 7 / 60)
    hf = _h2(tf) if transitions else np.full(tf.size, 6.0)
    fe = pd.DataFrame({"t": tf, "CO": 92 - hf, "H2": hf})
    tv = np.arange(0.0, hours, 1 / 120)
    v = pd.DataFrame({"t": tv, "V": -2.9 - 0.15 * (np.interp(tv, tf, hf) - 6) / 30})
    carbon = pd.DataFrame({"t": tf, "lost": 3.8 - 0.01 * hf})
    return P.Hold(tmp_path, area, 0.5, list(WIN), spectra, drt, fe, v, P.events(tf, hf), carbon, 3.78, 0.0)


def test_transitions_are_found_with_onset_peak_and_end():
    t = np.arange(0, 30, 7 / 60)
    ev = P.events(t, _h2(t))
    assert ev["n"].tolist() == [1, 2]
    assert np.allclose(ev["t_pk"], [10.0, 25.0], atol=0.15) and np.allclose(ev["H2_pk"], [26, 40], atol=1.0)
    assert (ev["t_on"] < ev["t_pk"]).all() and (ev["t_pk"] < ev["t_end"]).all()
    assert (ev["t_pk"] - ev["t_on"] < 1.5).all() and (ev["t_end"] - ev["t_pk"] < 1.5).all()
    assert len(P.events(t, _h2(t), prominence=25.0)) == 1          # only the larger one stands out by 25 pp
    assert P.events(t, np.full(t.size, 6.0)).empty and P.events([], []).empty


def test_band_resistance_is_the_area_under_the_spectrum():
    f = np.logspace(-2, 4, 2000)
    g = 0.8 * np.exp(-(np.log(f / 6.0) / 0.5) ** 2)                 # one Gaussian in ln f, centred at 6 Hz
    a = np.c_[f, 1 / (2 * np.pi * f), g, np.ones_like(f)]
    assert P.band_resistance(a, 2, 20) == pytest.approx(0.8 * 0.5 * np.sqrt(np.pi), rel=0.03)
    assert P.band_resistance(a, 250, 2000) < 1e-6
    a[:, 3] = 0                                                      # outside the measured range: nothing
    assert P.band_resistance(a, 2, 20) == 0.0


@pytest.mark.parametrize("kind", list(P.KINDS))
def test_every_figure_follows_the_nature_rules(tmp_path, kind):
    import matplotlib.pyplot as plt
    h = _hold(tmp_path)
    fig = P.build(h, kind)
    try:
        ck = ns.check(fig)
        assert ck["width_mm"] == pytest.approx(183.0) and not ck["too_tall"]
        assert ns.FS_MIN <= ck["text_min"] and ck["text_max"] <= ns.FS_MAX
        assert ck["line_max"] <= 1.4 and ck["font"] in ns.FAMILIES
        letters = [t.get_text() for t in fig.texts if ns._is_panel_letter(t)]
        assert letters[:2] == ["a", "b"] and all(t.get_fontsize() == ns.FS_PANEL for t in fig.texts
                                                 if ns._is_panel_letter(t))
        labels = [ax.get_ylabel() for ax in fig.axes if ax.get_ylabel()]
        assert labels and all(not ("a" <= s[0] <= "z") for s in labels)          # sentence case
        assert ns.render(fig, "png", 100)[:4] == b"\x89PNG"
        pdf = ns.render(fig, "pdf")
        assert pdf[:4] == b"%PDF" and b"/Type42" in pdf or b"FontFile2" in pdf    # TrueType embedded
        assert b"<svg" in ns.render(fig, "svg")[:400]
    finally:
        plt.close(fig)
    assert kind in P.NOTES


def test_state_spectra_show_each_state_at_its_clearest(tmp_path):
    """II half-way up, III the scan on the plateau where the voltage has moved
    furthest, IV the first scan at which the H2 FE is down again (the H2 FE
    and voltages of transition 3 of the example run, scans 91 to 100)."""
    h = _hold(tmp_path, transitions=False)
    d = h.drt
    k = int(d.index[d["loop"] == 60][0])
    d.loc[k:k + 9, "H2"] = [7.7, 8.9, 20.7, 35.4, 35.0, 17.9, 8.5, 6.0, 5.5, 5.5]
    d.loc[k:k + 9, "V"] = [-2.954, -2.953, -2.962, -3.039, -3.078, -3.065, -2.929, -2.920, -2.920, -2.921]
    t = d["t"].to_numpy(float)
    h.ev = pd.DataFrame([dict(n=1, t_on=t[k] + 0.05, t_pk=t[k + 3] + 0.1, t_end=t[k + 6] - 0.1,
                              H2_base=7.9, H2_pk=37.0)])
    st = P.pick_states(h, 1)
    assert (st["II"], st["III"], st["IV"]) == (62, 64, 67)
    assert t[d.index[d["loop"] == st["I"]][0]] <= h.ev["t_on"].iloc[0] - 1.0
    d["V"] = np.nan                                             # no voltage: the highest H2 FE is state III
    assert P.pick_states(h, 1)["III"] == 63
    d["H2"] = np.nan                                            # no FE at the scans: the times decide
    st = P.pick_states(h, 1)
    assert (st["II"], st["III"], st["IV"]) == (61, 63, 67)


def test_state_spectra_are_picked_around_the_transition_and_can_be_overridden(tmp_path):
    import matplotlib.pyplot as plt
    h = _hold(tmp_path)
    st = P.pick_states(h, 2)
    t = h.drt.set_index("loop")["t"]
    e = h.ev[h.ev["n"] == 2].iloc[0]
    assert t[st["I"]] < e.t_on - 0.9 and e.t_on < t[st["II"]] < e.t_pk
    assert abs(t[st["III"]] - e.t_pk) < 0.2 and t[st["IV"]] > e.t_end
    assert h.drt.set_index("loop")["H2"][st["III"]] > 30 > 10 > h.drt.set_index("loop")["H2"][st["I"]]
    fig = P.states(h)                                           # default: the largest transition
    assert fig._co2_states["transition"] == 2 and fig._co2_states["loops"] == st
    plt.close(fig)
    fig = P.states(h, 1, loops={"III": 40})
    assert fig._co2_states["loops"]["III"] == 40 and fig._co2_states["loops"]["I"] == P.pick_states(h, 1)["I"]
    plt.close(fig)
    with pytest.raises(P.PaperError, match="No transition with this number"):
        P.pick_states(h, 7)
    # the impedance rebuilt from a DRT ends at R_inf + the area of the spectrum
    z = P.rebuilt(h, 1, np.array([1e-4, 1e6]))
    r_inf = float(h.drt["R_inf"].iloc[0])
    assert z[1].real == pytest.approx(r_inf, abs=0.02) and z[0].real > r_inf + 1.0


def test_scans_are_sorted_into_co_and_her_selective(tmp_path):
    import matplotlib.pyplot as plt
    h = _hold(tmp_path)
    cls = P.classify(h)
    h2 = h.drt["H2"].to_numpy()
    assert (h2[cls == 1] > 15).all() and (h2[cls == 0] < 13).all() and (cls == 1).sum() >= 2
    fig = P.means(h)
    m = fig._co2_means
    assert m["n_HER"] == int((cls == 1).sum()) and m["lobe_pos"] > 0.1 > -0.02 > m["lobe_neg"]
    plt.close(fig)


def test_runs_without_what_a_figure_needs_say_so(tmp_path):
    with pytest.raises(P.PaperError, match="no DRT spectra of a long hold"):
        P.load(tmp_path)
    quiet = _hold(tmp_path, transitions=False)
    assert quiet.ev.empty
    with pytest.raises(P.PaperError, match="No transition was found"):
        P.states(quiet)
    with pytest.raises(P.PaperError, match="Too few scans"):
        P.means(quiet)
    import matplotlib.pyplot as plt
    for kind in ("series", "phase"):                           # these do not need a transition
        plt.close(P.build(quiet, kind))
    with pytest.raises(P.PaperError, match="two different frequency windows"):
        P.phase(quiet, x="2–20 Hz", y="2–20 Hz")
    with pytest.raises(P.PaperError, match="Fewer than three spectra"):
        P.series(quiet, 0.5, 0.6)


def test_style_helpers():
    assert ns.nice(0.93, 4.42, 0.5) == pytest.approx((0.5, 4.5))
    assert ns.nice(-3.07, -2.91, 0.1, 0.03) == pytest.approx((-3.1, -2.8))
    assert ns.W_MM == 183.0 and ns.HMAX_MM == 170.0 and len(ns.WINDOWS) == 4
    assert set(ns.STATES) == {"I", "II", "III", "IV"} == set(ns.STATE_NAMES)
    import matplotlib
    before = dict(matplotlib.rcParams)
    with ns.context():
        cv = ns.Canvas(50.0)
        ax = cv.ax(10, 5, 100, 30)
        assert matplotlib.rcParams["pdf.fonttype"] == 42 and matplotlib.rcParams["xtick.direction"] == "in"
        box = ax.get_position()
        assert box.x0 == pytest.approx(10 / 183) and box.height == pytest.approx(30 / 50)
        import matplotlib.pyplot as plt
        plt.close(cv.fig)
    assert dict(matplotlib.rcParams) == before                  # nothing leaks into other figures
    lo, hi = P._robust(np.r_[np.full(200, 3.8) + np.linspace(-0.2, 0.2, 200), np.full(8, 20.0)], also=(3.78,))
    assert 3.4 < lo < 3.8 and 3.9 < hi < 6.0                    # a short spike does not set the axis
    t, y = P._gaps(np.r_[np.arange(10.0), 30.0, 31.0], np.arange(12.0))
    assert np.isnan(t[10]) and np.isnan(y[10]) and len(t) == 13


# ─────────────────────────────────────────────────────────────────
#  axes, the time axis from 0, the cell diagram
# ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("kind", list(P.KINDS))
def test_every_axis_of_every_figure_can_be_set(tmp_path, kind):
    """The limits typed for an axis are the limits of the figure; an axis
    left alone keeps its automatic limits."""
    import matplotlib.pyplot as plt
    h = _hold(tmp_path)
    fig = P.build(h, kind)
    auto = {a["key"]: a["auto"] for a in P.axes_of(fig, kind)}
    plt.close(fig)
    assert [a for a, _ in P.AXES[kind]] == list(auto) and all(v is not None for v in auto.values())
    want = {}
    for k, (lo, hi) in auto.items():                            # the middle half of every axis
        if k in P.LOG_AXES:
            want[k] = [float(np.sqrt(lo * np.sqrt(lo * hi))), float(np.sqrt(hi * np.sqrt(lo * hi)))]
        else:
            want[k] = [lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)]
    fig = P.build(h, kind, limits=want)
    used = {a["key"]: a["used"] for a in P.axes_of(fig, kind)}
    for k, v in want.items():
        assert used[k] == pytest.approx(v), k
    limits = [ax.get_xlim() for ax in fig.axes] + [ax.get_ylim() for ax in fig.axes]
    for k in ("t", "f"):                                        # the axes themselves carry them
        if k in want:
            assert any(lim == pytest.approx(want[k]) for lim in limits), k
    plt.close(fig)
    first = P.AXES[kind][0][0]
    fig = P.build(h, kind, limits={first: [None, want[first][1]]})          # one end only
    one = P.axes_of(fig, kind)[0]
    assert one["used"][0] == pytest.approx(one["auto"][0]) and one["used"][1] == pytest.approx(want[first][1])
    plt.close(fig)


def test_limits_that_cannot_be_drawn_say_so(tmp_path):
    h = _hold(tmp_path)
    with pytest.raises(P.PaperError, match="must be below"):
        P.build(h, "series", limits={"v": [-2.0, -3.0]})
    with pytest.raises(P.PaperError, match="logarithmic axis starts above 0"):
        P.build(h, "means", limits={"f": [0.0, 100.0]})
    with pytest.raises(P.PaperError, match="Fewer than three spectra"):
        P.build(h, "series", limits={"t": [5.0, 5.2]})
    with pytest.raises(P.PaperError, match="no spectrum with scan number 999"):
        P.states(h, 1, loops={"I": 999})
    import matplotlib.pyplot as plt
    fig = P.build(h, "series", limits={"nonsense": [0, 1], "t": None})      # unknown axes are ignored
    plt.close(fig)


def test_time_axis_starts_at_zero_when_the_data_do(tmp_path):
    import matplotlib.pyplot as plt
    h = _hold(tmp_path)                                         # first spectrum at 0.5 h of 30 h
    for kind in ("series", "phase"):
        fig = P.build(h, kind)
        ax = fig.axes[0]
        assert ax.get_xlim()[0] == 0.0 and 0.0 in list(ax.get_xticks()), kind
        plt.close(fig)
    fig = P.series(h, 12.0, 28.0)                               # a part of the hold: its own start
    assert fig.axes[0].get_xlim() == pytest.approx((12.0, 28.0))
    plt.close(fig)
    assert P._from_zero(0.4, 70.0) == 0.0 and P._from_zero(12.0, 70.0) == 12.0 and P._from_zero(-1.0, 70.0) == -1.0


def test_cell_figure_puts_the_diagram_above_the_transition(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    from edra import cell_diagram as CD
    h = _hold(tmp_path)
    h.info = dict(catalyst="Cu", area_cm2=5.0, feed_sccm=20.6, products=["C2H4", "CO", "CH4", "H2"], gc_min=7.0,
                  anolyte="KOH", anolyte_mM=500.0, j_mA_cm2=100.4, eis_min=22.1)
    lab = P.diagram_labels(h)
    assert lab["cathode"] == "Cu GDE" and lab["cell"] == "5 cm2 zero-gap MEA" and lab["feed"].startswith("21 sccm")
    assert lab["gc"] == "C2H4, CO, CH4, H2\nevery 7 min" and lab["anolyte"] == "anolyte\n0.5 M KOH"
    assert lab["potentiostat"] == "100 mA cm-2 hold · cell voltage\nGEIS, every 22 min"
    assert lab["anode"] == "anode" and lab["pump"] == "pump"    # what a run cannot know stays general
    assert CD.defaults({"f_hi_Hz": 1e5, "f_lo_Hz": 0.0999})["potentiostat"].endswith("GEIS, 100 kHz–0.1 Hz")
    plain = P.build(h, "states")
    fig = P.build(h, "cell", labels={"anode": "IrO2 anode", "pump": "pump\n40.5 mL min-1"})
    words = [t.get_text() for t in fig.findobj(Text)]
    assert {"a", "b", "c", "d"} <= set(words) and "d" not in [t.get_text() for t in plain.findobj(Text)]
    assert "Cu GDE" in words and "IrO$_{2}$ anode" in words and "Pump\n40.5 mL min$^{-1}$" in words
    assert "Potentiostat" in words and "Selected runs" in words and "Reference\nstrip, Ag/AgCl" in words
    ck, ck0 = ns.check(fig), ns.check(plain)
    assert ck["height_mm"] == pytest.approx(ck0["height_mm"] + CD.H_MM + 4.5) and not ck["too_tall"]
    assert ck["text_min"] >= ns.FS_MIN and ck["text_max"] <= ns.FS_MAX
    assert fig._co2_states == plain._co2_states                 # the same transition and spectra
    assert ns.render(fig, "pdf")[:4] == b"%PDF"
    plt.close(fig)
    plt.close(plain)
    fig = P.build(h, "cell", reference=False)
    words = [t.get_text() for t in fig.findobj(Text)]
    assert "Selected runs" not in words and not any("strip" in w for w in words) and "Recorded signal" in words
    plt.close(fig)


def test_labels_are_typed_plainly_and_set_as_printed():
    for typed, printed in [("50 mM KHCO3", "50 mM KHCO$_{3}$"), ("IrO2 anode", "IrO$_{2}$ anode"),
                           ("5 cm2 zero-gap MEA", "5 cm$^{2}$ zero-gap MEA"),
                           ("100 mA cm-2 hold", "100 mA cm$^{-2}$ hold"), ("40.5 mL min-1", "40.5 mL min$^{-1}$"),
                           ("CO, H2, C2H4", "CO, H$_{2}$, C$_{2}$H$_{4}$"), ("CO₂ feed", "CO$_{2}$ feed"),
                           ("mA cm⁻²", "mA cm$^{-2}$"),
                           # names and sample codes are not formulas
                           ("Sustainion X37-50", "Sustainion X37-50"), ("Nafion D520", "Nafion D520"),
                           ("N1 B1 R0", "N1 B1 R0"), ("Sigracet 39BB", "Sigracet 39BB"), ("Ag/AgCl", "Ag/AgCl"),
                           ("0.5 M KOH", "0.5 M KOH"), (r"IrO$_2$ anode", r"IrO$_2$ anode"), ("", "")]:
        assert ns.tex(typed) == printed, typed


def test_axes_table_and_diagram_labels_on_the_tab(tmp_path, monkeypatch):
    """The tab draws every figure, reads the limits typed into the axes
    table, and keeps the diagram labels of an experiment."""
    import json
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from edra.ui import paper_page as page
    run = tmp_path / "experiment" / "20260101_000000"
    run.mkdir(parents=True)
    hold = _hold(run)
    hold.info = dict(area_cm2=5.0, catalyst="Ag")
    monkeypatch.setattr(page, "_hold", lambda *a: hold)

    key = f"pf_axes_{run}_series"
    monkeypatch.setattr(st, "session_state", {key: {"edited_rows": {0: {"From": 30, "To": 37.0}, 2: {"To": 60},
                                                                    3: {"From": None, "To": None}}}})
    assert page.limits_from_state("series", key) == {"t": [30.0, 37.0], "fe": [None, 60.0]}
    assert page.limits_from_state("series", "another key") == {}
    monkeypatch.undo()
    monkeypatch.setattr(page, "_hold", lambda *a: hold)

    def _script(run):
        from pathlib import Path
        from edra.ui.paper_page import paper_tab
        paper_tab(Path(run))

    at = AppTest.from_function(_script, args=(str(run),), default_timeout=180).run()
    for kind in P.KINDS:
        at.selectbox(key="pf_kind").set_value(kind).run()
        assert not at.exception and not at.warning, kind
        assert any("In use now" in str(d.value.columns[0]) for d in at.dataframe), kind
    at.selectbox(key="pf_kind").set_value("cell").run()
    typed = {t.label: t for t in list(at.text_input) + list(at.text_area)}
    assert typed["Cell"].value == "5 cm2 zero-gap MEA" and typed["Anode"].value == "anode"
    [b for b in at.button if b.label == "Example labels"][0].click().run()
    typed = {t.label: t for t in list(at.text_input) + list(at.text_area)}
    assert typed["Anode"].value == "IrO2 anode" and typed["Under the pump"].value == "pump\n40.5 mL min-1"
    typed["Anode"].set_value("NiFe anode").run()
    [b for b in at.button if b.label == "Save for this experiment"][0].click().run()
    assert not at.exception
    saved = json.loads((run.parent / page.LABELS_FILE).read_text(encoding="utf-8"))
    assert saved["labels"]["anode"] == "NiFe anode" and saved["reference"] is True
    again = AppTest.from_function(_script, args=(str(run),), default_timeout=180).run()
    again.selectbox(key="pf_kind").set_value("cell").run()            # a new session starts from what was saved
    assert {t.label: t.value for t in again.text_input}["Anode"] == "NiFe anode"
