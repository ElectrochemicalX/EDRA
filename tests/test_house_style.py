"""The one look of every generated figure (engine/house_style.py), the figure
guide with its main figures and extras (engine/figure_guide.py), the figure of
selected circuit fits (engine/edra_ecm_selected.py) and the credits."""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure as mfigure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))
import edra_ecm_selected as SEL   # noqa: E402
import edra_products as PR        # noqa: E402
import figure_guide as FG        # noqa: E402
import house_style as HS         # noqa: E402


@pytest.fixture
def clean_matplotlib():
    """Whatever a test hooks into matplotlib is taken out again."""
    before = mfigure.Figure.savefig
    with matplotlib.rc_context():
        yield
    mfigure.Figure.savefig = before
    HS._STATE.update(installed=False, original=None, figure_set="all", style=True, extra_seen=set())
    plt.close("all")


# ── labels ───────────────────────────────────────────────────────
@pytest.mark.parametrize("label, product", [
    ("FE$_{CO}$", "CO"), ("CO", "CO"), ("FE CO (%)", "CO"), ("j$_{CO}$", "CO"),
    ("FE$_{H_2}$", "H2"), ("H₂", "H2"), ("H$_2$", "H2"),
    ("CH$_4$", "CH4"), ("FE$_{CH_4}$", "CH4"), ("C$_2$H$_4$", "C2H4"), ("FE C₂H₄", "C2H4"),
    ("CO$_2$ out", None), ("CO2RR", None), ("CO₂ lost (GC)", None), ("HCO3-", None),
    ("conductivity", None), ("H2O", None), ("COND file", None), ("|I| (mA)", None), ("_nolegend_", None), ("", None),
])
def test_a_product_is_recognised_by_its_label_only(label, product):
    assert HS.product_of(label) == product


@pytest.mark.parametrize("before, after", [
    ("Faradaic Efficiency vs Current Density", "Faradaic efficiency vs current density"),
    ("DRT Map", "DRT map"),
    ("Nyquist Plot (EIS)", "Nyquist plot (EIS)"),
    ("Elapsed Time (h)", "Elapsed time (h)"),
    ("$R_{ct}$ vs Time", "$R_{ct}$ vs time"),
    ("Tafel Slope", "Tafel slope"),
    ("GC Sampling Events vs. Cell Current", "GC sampling events vs. cell current"),
    ("Cell Voltage: Start And End", "Cell voltage: Start and end"),
    ("f (Hz)", "f (Hz)"),
    ("pH", "pH"),
])
def test_titles_and_axis_labels_are_put_in_sentence_case(before, after):
    assert HS.sentence_case(before) == after


def test_product_colours_are_defined_once():
    assert HS.PRODUCT_COLOURS == {k: p.color for k, p in PR.PRODUCTS.items()}
    assert len(set(HS.PRODUCT_COLOURS.values())) == len(HS.PRODUCT_COLOURS)
    assert dict((t[0][3:], t[2]) for t in PR.HYDROCARBON_TRACES) == {k: PR.PRODUCTS[k].color for k in ("CH4", "C2H4")}
    assert not set(PR.LIQUID_GROUP_COLORS.values()) & set(HS.PRODUCT_COLOURS.values())


# ── the look ─────────────────────────────────────────────────────
def _figure(width=12.0):
    fig, ax = plt.subplots(figsize=(width, 5))
    x = np.arange(10.0)
    ax.plot(x, x, "o-", color="tab:orange", lw=3.0, ms=12, label="FE$_{CO}$")
    ax.plot(x, 10 - x, "s-", color="tab:blue", lw=3.0, ms=12, label="FE$_{H_2}$")
    ax.plot(x, x * 0 + 5, color="0.4", lw=0.1, label="CO$_2$ fed")
    ax.set_title("Faradaic Efficiency Over Time", fontsize=20, fontweight="bold")
    ax.set_xlabel("Elapsed Time (h)", fontsize=3)
    ax.set_ylabel("FE (%)")
    ax.grid(True)
    ax.legend(frameon=True, edgecolor="black")
    return fig, ax


def test_the_look_is_the_same_whatever_a_figure_asked_for(clean_matplotlib):
    fig, ax = _figure()
    HS.apply(fig)
    k = fig.get_figwidth() / HS.PAGE_W_IN
    co, h2, fed = ax.lines
    assert matplotlib.colors.to_hex(co.get_color()) == PR.PRODUCTS["CO"].color
    assert matplotlib.colors.to_hex(h2.get_color()) == PR.PRODUCTS["H2"].color
    assert matplotlib.colors.to_hex(fed.get_color()) == matplotlib.colors.to_hex("0.4")       # CO2 is not the product CO
    assert ax.get_title() == "Faradaic efficiency over time" and ax.get_xlabel() == "Elapsed time (h)"
    assert ax.title.get_fontweight() == "normal"
    # on the page (the figure scaled to 183 mm): text 5.5 to 7 pt, lines 0.4 to 1 pt
    assert ax.title.get_fontsize() / k == pytest.approx(HS.TEXT_MAX)
    assert ax.xaxis.label.get_fontsize() <= 3 * HS.GROW_MAX + 1e-9                             # enlarged, but not without limit
    for ln in ax.lines:
        assert HS.LINE_MIN - 1e-9 <= ln.get_linewidth() / k <= HS.LINE_MAX + 1e-9
    assert co.get_markersize() / k <= HS.MARK_MAX + 1e-9
    assert not any(g.get_visible() for g in ax.get_xgridlines() + ax.get_ygridlines())
    frame = ax.get_legend().get_frame()
    assert frame.get_linewidth() == 0 and matplotlib.colors.to_hex(frame.get_facecolor()) == "#ffffff"
    assert [matplotlib.colors.to_hex(h.get_color()) for h in ax.get_legend().legend_handles[:2]] == \
        [PR.PRODUCTS["CO"].color, PR.PRODUCTS["H2"].color]


def test_the_look_is_applied_once(clean_matplotlib):
    fig, ax = _figure()
    HS.apply(fig)
    sizes = [t.get_fontsize() for t in (ax.title, ax.xaxis.label)], [ln.get_linewidth() for ln in ax.lines]
    HS.apply(fig)
    assert sizes == ([t.get_fontsize() for t in (ax.title, ax.xaxis.label)], [ln.get_linewidth() for ln in ax.lines])


def test_a_small_and_a_wide_figure_look_alike_on_the_page(clean_matplotlib):
    (f1, a1), (f2, a2) = _figure(6.0), _figure(14.0)
    HS.apply(f1), HS.apply(f2)
    k1, k2 = f1.get_figwidth() / HS.PAGE_W_IN, f2.get_figwidth() / HS.PAGE_W_IN
    assert a1.title.get_fontsize() / k1 == pytest.approx(a2.title.get_fontsize() / k2)
    assert a1.lines[0].get_linewidth() / k1 == pytest.approx(a2.lines[0].get_linewidth() / k2)


# ── main figures and extras ──────────────────────────────────────
EXTRA = "151_FE_stacked_vs_current_density"


def test_every_figure_of_the_guide_is_found_by_its_own_entry():
    """An entry must not be hidden behind an earlier one whose name is the start of its own."""
    for e in FG.GUIDE:
        first = FG.entry(e.start)
        assert first is e or (first.extra, first.topic) == (e.extra, e.topic), (e.start, first.start)
    assert {e.topic for e in FG.GUIDE} <= set(FG.TOPICS)
    assert all(e.title and e.about for e in FG.GUIDE)
    for e in FG.GUIDE:
        if e.instead and " " not in e.instead:                                  # a figure name, not a phrase
            other = FG.entry(e.instead)
            assert other is not None and not other.extra, f"{e.start}: 'instead' must name a main figure"
            assert other.title in FG.instead_of(e)
    table = FG.entry("152_FE_summary_table")
    assert FG.instead_of(table) == table.instead and FG.instead_of(FG.entry("101_FE_vs_time")) == ""


def test_the_number_of_a_figure_says_its_topic():
    """Three digits: the first is the topic, main figures count from x01 and extras from x51."""
    now = [e for e in FG.GUIDE if not e.old]
    assert len(now) > 60 and not [e.start for e in now if not FG.number_fits(e)]
    assert FG.TOPICS[:10] == ["Overview", "Faradaic efficiency", "Carbon balance", "Flow, pH, conductivity",
                              "Voltage and current", "Impedance", "DRT and circuit fit", "Oscillations",
                              "Before and after, capacitance", "Method checks"]
    for name, topic, extra in (("101_FE_vs_time", "Faradaic efficiency", False), ("201_carbon_balance", "Carbon balance", False),
                               ("302_pH_vs_time", "Flow, pH, conductivity", False), ("402_polarization_curve", "Voltage and current", False),
                               ("551_nyquist_grid_per_current", "Impedance", True), ("651_EIS_DRT_loop07", "DRT and circuit fit", True),
                               ("703_oscillation_cycle02", "Oscillations", False), ("803_DLC_CV_trend", "Before and after, capacitance", False),
                               ("952_lambda_sensitivity", "Method checks", True)):
        assert (FG.topic(name), FG.is_extra(name)) == (topic, extra), name
    # the figure against the level that was set has one number, whichever was set
    a, b = FG.entry("102_FE_vs_current_density"), FG.entry("102_FE_vs_potential")
    assert a.start[:3] == b.start[:3] == "102" and (a.topic, a.extra) == (b.topic, b.extra)
    # every new start is used by one figure or one family only (no two figures under one number by accident)
    starts = [e.start for e in now]
    assert len(starts) == len(set(starts))


def test_names_of_earlier_versions_are_known(tmp_path):
    """Until 2.0 figures were numbered in the order they were added. Those names still
    mean the same figure: a run made then opens, and a settings file that names them works."""
    for old, new in (("01A_FE_vs_time", "101_FE_vs_time"), ("02E_carbon_balance.png", "201_carbon_balance.png"),
                     ("pH_vs_time", "302_pH_vs_time"),
                     ("60_EIS_DRT_loop07", "651_EIS_DRT_loop07"), ("60_ECM_fit_selected", "601_ECM_fit_selected"),
                     ("75_oscillation_overview", "701_oscillation_overview"), ("S5c_stationarity", "906_stationarity"),
                     ("81_DRT_cell_map_re_im", "951_DRT_cell_map_re_im"), ("81_DRT_cell_re_im_comparison", "907_DRT_cell_re_im_comparison"),
                     ("94_three_electrode_potential", "406_three_electrode_potential")):
        assert FG.current_name(old) == new and old in FG.earlier_names(new), old
        assert FG.entry(old) is FG.entry(new) and FG.topic(old) == FG.topic(new) != "Other", old
    assert FG.current_name("101_FE_vs_time") == "101_FE_vs_time" and FG.earlier_names("something_new") == []
    # the tables written next to the figures carry the number of their figure
    for old, new in (("01_FE_calculation.csv", "101_FE_calculation.csv"), ("02_carbon_balance.csv", "201_carbon_balance.csv"),
                     ("75_oscillation_bands.csv", "701_oscillation_bands.csv"), ("90_CVA_DLC.csv", "802_CVA_DLC.csv"),
                     ("82_polarization_and_EIS_per_current.csv", "402_polarization_and_EIS_per_current.csv")):
        assert FG.current_name(old) == new and old in FG.earlier_names(new), old
    for old, new in FG.RENAMED:                              # each earlier name leads to a figure of this version
        assert new[:3].isdigit() and new[3] == "_" and not old[:3].isdigit(), (old, new)
        assert FG.current_name(old) == new, old
    # a figure of this run is not counted as "present" under its earlier name only
    assert FG.is_extra("61_EIS_DRT_waterfall", present=["76_DRT_map"]) and not FG.is_extra("61_EIS_DRT_waterfall")
    # the start of a name, as SKIP_FIGURE_PREFIXES takes it
    assert FG.current_prefixes("60_EIS_DRT") == ["651_EIS_DRT"] and FG.current_prefixes("651_EIS_DRT") == ["651_EIS_DRT"]
    assert sorted(FG.current_prefixes("62")) == ["604_EIS_ECM_multiarc", "652_ECM_"]
    assert FG.current_prefixes("60") == ["60"] and FG.current_prefixes("7") == ["7"]      # numbers of this version
    assert FG.current_prefixes("48") == ["48"]                                              # names nothing
    # a file of a run, under its name or the earlier one
    (tmp_path / "01_FE_calculation.csv").write_text("a\n1\n")
    (tmp_path / "201_carbon_balance.csv").write_text("a\n1\n")
    (tmp_path / "02_carbon_balance.csv").write_text("old\n")
    assert FG.find(tmp_path, "101_FE_calculation.csv").name == "01_FE_calculation.csv"
    assert FG.find(tmp_path, "201_carbon_balance.csv").name == "201_carbon_balance.csv"
    assert FG.find(tmp_path, "402_polarization_curve.png") is None


def test_the_page_of_figure_numbers_is_the_guide():
    """docs/figure_numbers.md lists every figure and table by number."""
    from conftest import ROOT
    page = (ROOT / "docs" / "figure_numbers.md").read_text(encoding="utf-8")
    for e in FG.GUIDE:
        if not e.old:
            assert f"| `{e.start}` | {e.title} | {'extra' if e.extra else 'main'} |" in page, e.start
    for i, topic in enumerate(FG.TOPICS[:10]):
        assert f"| `{i}xx` | {topic} |" in page and f"## {i}xx  {topic}" in page


def test_main_and_extra_figures():
    assert not FG.is_extra("101_FE_vs_time") and not FG.is_extra("601_ECM_fit_selected")
    assert FG.is_extra("151_FE_stacked_vs_current_density") and FG.is_extra("251_CO2_outlet_vs_FE")
    assert FG.is_extra("101_FE_vs_time_plain")                              # the copy without annotations
    assert not FG.is_extra("something_new")                                 # a figure the guide does not know is drawn
    assert FG.topic("something_new") == "Other" and FG.describe("something_new") == ("something new", "")
    # a waterfall is an extra only next to the map that shows the same spectra
    assert not FG.is_extra("603_EIS_DRT_waterfall")
    assert FG.is_extra("603_EIS_DRT_waterfall", present=["602_DRT_map", "101_FE_vs_time"])
    title, about = FG.describe("602_DRT_map")
    assert title and about and FG.topic("602_DRT_map") in FG.TOPICS


def test_an_extra_is_not_drawn_but_its_data_are_kept(tmp_path, clean_matplotlib):
    import edra_figure_capture as CAP
    HS.install(figure_set="main", log_fn=lambda *_: None)
    CAP.start(str(tmp_path), log_fn=lambda *_: None)
    try:
        for name in ("101_FE_vs_time", EXTRA):
            fig, _ = _figure()
            fig.savefig(tmp_path / f"{name}.png", dpi=40)
            plt.close(fig)
    finally:
        CAP.stop_and_write(str(tmp_path), log_fn=lambda *_: None)
    assert (tmp_path / "101_FE_vs_time.png").is_file()
    assert not (tmp_path / f"{EXTRA}.png").exists()
    assert HS.extras_not_drawn() == [EXTRA]
    for name in ("101_FE_vs_time", EXTRA):
        data = pd.read_csv(tmp_path / "figure_data" / f"{name}.csv")
        assert len(data) > 10, name
    index = pd.read_csv(tmp_path / "figure_data" / "00_figure_index.csv")
    assert {"101_FE_vs_time", EXTRA} <= set(index["figure"])


def test_with_all_figures_an_extra_is_drawn(tmp_path, clean_matplotlib):
    HS.install(figure_set="all", log_fn=lambda *_: None)
    fig, _ = _figure()
    fig.savefig(tmp_path / f"{EXTRA}.png", dpi=40)
    assert (tmp_path / f"{EXTRA}.png").is_file() and HS.extras_not_drawn() == []


def test_without_the_look_the_extras_are_still_left_out(tmp_path, clean_matplotlib):
    """PUBLICATION_STYLE: false switches the look off, not the choice of figures."""
    HS.install(figure_set="main", log_fn=lambda *_: None, style=False)
    for name in ("101_FE_vs_time", EXTRA):
        fig, ax = _figure()
        fig.savefig(tmp_path / f"{name}.png", dpi=40)
    assert (tmp_path / "101_FE_vs_time.png").is_file() and not (tmp_path / f"{EXTRA}.png").exists()
    assert ax.get_title() == "Faradaic Efficiency Over Time"                 # as the figure wrote it
    assert matplotlib.colors.to_hex(ax.lines[0].get_color()) == matplotlib.colors.to_hex("tab:orange")


def test_a_figure_is_saved_even_if_the_styling_fails(tmp_path, clean_matplotlib, monkeypatch):
    said = []
    HS.install(figure_set="all", log_fn=said.append)
    monkeypatch.setattr(HS, "_products", lambda fig: 1 / 0)
    fig, _ = _figure()
    fig.savefig(tmp_path / "101_FE_vs_time.png", dpi=40)
    assert (tmp_path / "101_FE_vs_time.png").is_file()
    assert said and "house style not applied" in said[0]


def test_figure_set_is_an_option_with_two_values():
    from edra import config, schema
    assert config.load_defaults()["FIGURE_SET"] == "main"
    assert schema.CHOICES["FIGURE_SET"] == ["main", "all"]
    bad = config.check(dict(config.load(), FIGURE_SET="some"), check_paths=False)
    assert any("FIGURE_SET" in str(e) for e in bad.errors)
    assert not any("FIGURE_SET" in str(e) for e in config.check(config.load(), check_paths=False).errors)


# ── selected circuit fits ────────────────────────────────────────
def _spectrum(loop, hours, r=(0.4, 0.6), f_c=(800.0, 5.0), r0=1.2, noise=0.0):
    """One spectrum as the engine captures it: measured points, the fitted curve and one arc per element."""
    f = np.logspace(4, -1, 40)
    z = r0 + sum(ri / (1 + 1j * f / fi) for ri, fi in zip(r, f_c))
    rng = np.random.default_rng(loop)
    rows = [pd.DataFrame(dict(series="data", freq_Hz=f, Re_Z_Ohm_cm2=z.real + noise * rng.normal(size=f.size),
                              minusIm_Z_Ohm_cm2=-z.imag)),
            pd.DataFrame(dict(series="fit", freq_Hz=f, Re_Z_Ohm_cm2=z.real, minusIm_Z_Ohm_cm2=-z.imag))]
    start = r0
    for i, (ri, fi) in enumerate(zip(r, f_c), 1):
        arc = ri / (1 + 1j * f / fi)
        rows.append(pd.DataFrame(dict(series=f"arc{i}", freq_Hz=f, Re_Z_Ohm_cm2=start + arc.real,
                                      minusIm_Z_Ohm_cm2=-arc.imag)))
        start += ri
    frame = pd.concat(rows, ignore_index=True)
    frame["loop"], frame["elapsed_h"], frame["rmsd_pct"] = float(loop), float(hours), 1.0
    return frame


def test_selected_fits_are_spread_over_the_run():
    frames = [_spectrum(i, i * 0.5) for i in range(1, 41)]
    chosen = SEL.pick(frames, 6)
    assert len(chosen) == 6
    assert [int(f["loop"].iloc[0]) for f in chosen][0] == 1 and int(chosen[-1]["loop"].iloc[0]) == 40
    assert len(SEL.pick(frames[:4], 6)) == 4
    without_fit = frames[0][frames[0]["series"] == "data"]
    assert SEL.pick([without_fit, None], 6) == []


def test_selected_fit_figure(clean_matplotlib):
    frames = [_spectrum(i, i * 2.0) for i in range(1, 13)]
    fig = SEL.figure(frames, bands=SEL.DEFAULT_BANDS)
    panels = [ax for ax in fig.axes if ax.lines]
    assert len(panels) == 6
    assert fig.get_figwidth() == pytest.approx(SEL.PAGE_MM / 25.4, rel=0.02)
    ax = panels[0]
    colours = {matplotlib.colors.to_hex(ln.get_color()) for ln in ax.lines}
    # each arc in the colour of the frequency window its top lies in (800 Hz and 5 Hz)
    assert {SEL.band_of(800.0, SEL.DEFAULT_BANDS)[3], SEL.band_of(5.0, SEL.DEFAULT_BANDS)[3]} <= colours
    assert "#000000" in colours                                                # the fit
    assert ax.get_aspect() == 1.0 or ax.get_aspect() == "equal"
    texts = " ".join(t.get_text() for a in fig.axes for t in a.texts)
    assert "= 2.0 h" in texts and "residual 1.0 %" in texts
    assert SEL.figure([], bands=SEL.DEFAULT_BANDS) is None


def test_a_frequency_belongs_to_one_window():
    b = SEL.DEFAULT_BANDS
    assert SEL.band_of(1.0, b)[2] == "0.1–2 Hz" and SEL.band_of(2.0, b)[2] == "2–20 Hz"
    assert SEL.band_of(0.01, b) == b[0] and SEL.band_of(1e6, b) == b[-1]


# ── credits ──────────────────────────────────────────────────────
def test_every_library_the_app_needs_is_credited():
    from edra import credits
    import re
    names = {lib[0].lower() for lib in credits.LIBRARIES}
    wanted = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            wanted.add(re.split(r"[<>=!~\[; ]", line)[0].lower())
    missing = wanted - names - {"pytest"}
    assert not missing, f"not in edra/credits.py: {sorted(missing)}"
    libs = credits.libraries()
    assert all(lib["version"] for lib in libs if lib["name"].lower() in ("numpy", "pandas", "matplotlib", "streamlit"))
    assert any("pyDRTtools" in m["name"] for m in credits.METHODS)
    assert all(m["refs"] and all(r.strip() for r in m["refs"]) for m in credits.METHODS)
