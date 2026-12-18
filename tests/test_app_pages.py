"""Every page of the app opens without an error (with and without results)."""
import pytest

PAGES = ["Overview", "Data", "Settings", "Run", "Results", "Explore", "Compare", "Runs", "Calibration",
         "Help", "About"]


def _script(target):
    import streamlit as st
    from edra.ui import (analyse, calibration_page, common, compare_page, help_page, runs_page,
                           workflow)
    common.init()
    fns = {"Overview": workflow.page_overview, "Data": workflow.page_data,
           "Settings": workflow.page_settings, "Run": workflow.page_run,
           "Results": analyse.page_results, "Explore": analyse.page_explore,
           "Compare": compare_page.page_compare, "Runs": runs_page.page_runs,
           "Calibration": calibration_page.page_calibration,
           "Help": help_page.page_help, "About": help_page.page_about}
    pages = {k: st.Page(fn, title=k, url_path=k.lower(), default=(k == target)) for k, fn in fns.items()}
    workflow.PAGES.update(pages)
    nav = st.navigation(list(pages.values()))
    common.sidebar(pages, page=nav.title)
    nav.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_opens(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_script, args=(page,), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title and at.title[0].value            # the page drew its heading


def test_pages_open_without_any_run(monkeypatch, tmp_path):
    """A fresh installation: no results folder yet."""
    from streamlit.testing.v1 import AppTest
    from edra import batch, runner
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(batch, "BATCH_DIR", tmp_path / "results" / "_batch")
    monkeypatch.setattr(batch, "QUEUE", tmp_path / "results" / "_batch" / "queue.json")
    monkeypatch.setattr(batch, "LOCK", tmp_path / "results" / "_batch" / "worker.pid")
    for page in PAGES:
        at = AppTest.from_function(_script, args=(page,), default_timeout=120)
        at.run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert at.title and at.title[0].value, page


# ── Help, About and credits ──────────────────────────────────────
def _all_text(at) -> str:
    return "\n".join(str(el.value) for el in list(at.markdown) + list(at.caption))


def test_help_lists_the_options_with_their_explanations():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_script, args=("Help",), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    [find] = [t for t in at.text_input if t.label == "Find an option"]
    find.set_value("outlet flow").run()
    text = _all_text(at)
    # the option for a run without the outlet-flow file, with its name in a settings file and its help text
    assert "Outlet flow when no file was saved" in text and "OUTLET_FLOW_SINGLE_SCCM" in text
    assert "default: not set" in text and "did not change during the ru" in text
    assert "ELECTRODE_AREA_CM2" not in text                                  # the search narrows the list
    find.set_value("no option is called this").run()
    assert "No option fits." in _all_text(at)


def test_help_lists_every_main_figure_once():
    from streamlit.testing.v1 import AppTest
    from edra.ui import common
    FG = common.figure_guide()
    at = AppTest.from_function(_script, args=("Help",), default_timeout=120)
    at.run()
    text = _all_text(at)
    now = [e for e in FG.GUIDE if not e.old]                                 # what this version makes
    titles = {e.title for e in now if not e.extra}
    assert titles and all(text.count(f"**{t}**") == 1 for t in titles), \
        [t for t in titles if text.count(f"**{t}**") != 1]
    assert all(f"`{e.start}`" in text for e in now if not e.extra)
    # names only earlier versions wrote are known (their runs still open) but not listed
    assert "H01_LSV" not in text and "80_ramp_experiment_map" not in text and "Linear sweep (half-cell)" not in text
    extras = at.dataframe[0].value                                           # the extras, each with where to look instead
    assert len(extras) == sum(e.extra for e in now)
    assert extras["Look instead at"].str.contains("the figure “").any()


def test_about_credits_the_methods_and_the_libraries(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from edra import FULL_NAME, NAME, __version__, credits, problem_report
    monkeypatch.setattr(problem_report, "support", lambda: {"email": "someone@example.org", "name": ""})
    monkeypatch.setattr(problem_report, "repository", lambda: "https://github.com/some-lab/EDRA")
    at = AppTest.from_function(_script, args=("About",), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = _all_text(at)
    assert "pyDRTtools" in text and "Wan, T. H." in text and "Maradesa" in text and "Schönleber" in text
    assert "mailto:someone@example.org" in text
    assert "(https://github.com/some-lab/EDRA)" in text and "(https://github.com/some-lab/EDRA/issues)" in text
    assert credits.WRITTEN_WITH in text and "Claude Code" in credits.WRITTEN_WITH       # said openly
    assert credits.AUTHOR in text and credits.LICENCE in text and "MIT License" in credits.LICENCE
    assert credits.paper_reference() in text                                 # how to cite: the paper of the method
    assert f"**{NAME}** ({FULL_NAME})" in text and credits.LOGO in text                # the name, written out
    assert [m.value for m in at.metric] == [__version__]
    table = at.dataframe[0].value
    assert set(table["Library"]) == {lib[0] for lib in credits.LIBRARIES}
    assert (table["Version"] != "").all() and table.loc[table["Library"] == "pyDRTtools", "Licence"].iloc[0]
    assert "Array programming with NumPy" in text                            # references in full, not cut in a table


def test_a_preview_cut_off_is_made_again(tmp_path):
    """The Results page shows screen-sized copies of the figures, kept next to the run. The app can be closed
    while one is written; an empty or cut-off copy must not stop the page the next time."""
    from pathlib import Path
    from PIL import Image
    from edra.ui import common as C
    figs = tmp_path / "exp" / "2026-01-01_000000" / "figures"
    figs.mkdir(parents=True)
    src = figs / "101_FE_vs_time.png"
    Image.new("RGB", (1200, 800), "white").save(src)
    make = C.preview.__wrapped__                                    # without the cache of the session
    out = Path(make(str(src), src.stat().st_mtime)[0])
    assert out.parent.name == ".previews" and C._is_picture(out)
    whole = out.read_bytes()
    for broken in (b"", whole[: len(whole) // 2]):                  # empty, and cut off half way
        out.write_bytes(broken)
        assert not C._is_picture(out)
        assert Path(make(str(src), src.stat().st_mtime)[0]) == out and C._is_picture(out)
    assert [p.name for p in out.parent.iterdir()] == [out.name]     # nothing left of the write under another name


def test_the_paper_is_cited_the_same_everywhere(tmp_path):
    """One reference, typed in edra/credits.py: the README, CITATION.cff, the methods text of a report and the
    citation file of a data package all give it."""
    import yaml
    from conftest import ROOT
    from edra import __version__, credits, package, report
    ref = credits.paper_reference()
    assert ref.startswith("Ibrahim, M. H., Clancy, D., Knibbe, R., Seger, B. & Rufford, T. E. ")
    assert ref.endswith(f"Preprint at ChemRxiv https://doi.org/{credits.PAPER['doi']} ({credits.PAPER['year']}).")
    assert credits.PAPER["doi"] in credits.PAPER["url"] and credits.paper_authors(et_al=True) == "Ibrahim et al."
    assert ref in (ROOT / "README.md").read_text(encoding="utf-8")
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["preferred-citation"] == credits.paper_cff()
    assert cff["version"] == __version__, "CITATION.cff gives another version than the app"
    run = tmp_path / "exp" / "2026-01-01_000000"
    run.mkdir(parents=True)
    (run / "settings_used.yaml").write_text((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"),
                                            encoding="utf-8")
    assert f"https://doi.org/{credits.PAPER['doi']}" in report.methods_text(run)
    data = yaml.safe_load(package._citation(run, {}))
    assert data["references"] == [credits.paper_cff()] and data["type"] == "dataset"


def test_the_help_text_of_an_option_is_about_that_option():
    import re
    from edra import config
    helps = config.option_help()
    assert not [k for k, v in helps.items() if re.search(r"^[-=─]{3,}.*[-=─]{3,}$", v, re.M)]
    assert helps["MOLAR_VOLUME_L_MOL"].startswith("Litres of gas per mole")
    assert helps["OUTLET_FLOW_SINGLE_SCCM"] and helps["FIGURE_SET"]


# ── the procedure on the Data page; how much to analyse ──────────
def test_data_page_shows_the_procedure_read_from_the_files():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_script, args=("Data",), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Procedure" in [h.value for h in at.subheader]
    text = _all_text(at)
    # the long example: two current levels, then 199 holds each followed by a spectrum
    assert "Repeated 199 times: 100 mA cm⁻² held for 22 min, then an impedance spectrum" in text
    assert "From these steps the run makes:" in text and "as one series over time" in text
    assert [m.value for m in at.metric if m.label == "Controlled by"] == ["Current"]
    # the schematic itself, from the files the data check found
    from edra import config, data_check
    from edra.ui import common
    rep = data_check.inspect(config.load())
    assert rep.proc and rep.proc["plan"]["cell"] == "full" and rep.proc["plan"]["level"] == "current"
    assert rep.procedure == "full cell" and "engine" not in rep.proc["plan"]
    assert len(rep.ec_files) == 9 and common.procedure_png(rep)[:8] == b"\x89PNG\r\n\x1a\n"


def test_how_much_to_analyse_sets_its_options_and_reads_them_back():
    from streamlit.testing.v1 import AppTest
    from edra import config
    at = AppTest.from_function(_script, args=("Settings",), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert config.analysis_depth(at.session_state.cfg) == "Standard"
    [depth] = [b for b in at.button_group if b.label == "How much to analyse"]
    assert list(depth.options) and depth.value == "Standard"
    depth.set_value("Quick").run()
    assert not at.exception, [e.value for e in at.exception]
    assert config.analysis_depth(at.session_state.cfg) == "Quick" and at.session_state.cfg["FIGURE_SET"] == "main"
    assert at.session_state.cfg["WORKBOOKS"] is False
    assert "**Quick**" in _all_text(at)


def test_the_logo_needs_no_font():
    """The logo files hold outlines only, so they look the same on every computer, and name the app."""
    from edra import FULL_NAME, NAME
    from edra.ui import common
    files = {p.name: p.read_text(encoding="utf-8") for p in common.ASSETS.glob("*.svg")}
    assert {"logo.svg", "icon.svg", "logo_dark.svg", "logo_full.svg", "logo_full_dark.svg", "sign.svg"} <= set(files)
    for name, svg in files.items():
        assert "<text" not in svg and "font-family" not in svg, name
        assert f"<title>{NAME}" in svg and svg.count("<path") >= 2, name
    assert FULL_NAME in files["logo_full.svg"]                                          # read out by a screen reader


def test_off_typed_in_a_box_of_the_settings_page_is_off():
    """The box of a choice of spectra showed 'off' in quotes; typed without them
    the word became false, and the run then left out its extra DRT figures."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_script, args=("Settings",), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    # as a session was left by the earlier version: false where a word belongs; and two options changed
    at.session_state.cfg["EIS_DRT_PYDRT_CREDIBLE_LOOPS"] = False
    at.session_state.cfg["EIS_DRT_PYDRT_COMPARE_LOOPS"] = "off"            # the default is last, so its box is shown
    at.session_state.cfg["EIS_DRT_PYDRT_PEAK_LOOPS"] = "representative"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    # opening the page is enough to make the setting the word again (it is then the default, so its box is not shown)
    assert at.session_state.cfg["EIS_DRT_PYDRT_CREDIBLE_LOOPS"] == "off"
    gen = at.session_state.gen
    boxes = {t.key: t for t in at.text_input}
    assert boxes[f"opt_EIS_DRT_PYDRT_COMPARE_LOOPS_{gen}"].value == "off"                # the plain word, no quotes
    peak = boxes[f"opt_EIS_DRT_PYDRT_PEAK_LOOPS_{gen}"]
    assert peak.value == "representative"
    peak.set_value("off").run()                                                         # typed as one would
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.cfg["EIS_DRT_PYDRT_PEAK_LOOPS"] == "off"
    assert at.session_state.cfg["EIS_DRT_PYDRT_COMPARE_LOOPS"] == "off"
