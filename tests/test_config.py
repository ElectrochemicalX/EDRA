"""Settings: the YAML file, its checks, and how settings files are read."""
import os
import subprocess
import sys

import pytest

from edra import config
from conftest import ROOT

def test_settings_files_of_earlier_versions_still_load(tmp_path):
    """Renamed options are read under their new name, retired ones are dropped, and each
    is said once (the run log prints these notes)."""
    p = tmp_path / "old.yaml"
    p.write_text("experiment:\n  PROCEDURE: halfcell\n  ELECTRODE_AREA_CM2: 4.0\n"
                 "figures:\n  GROUPS_TO_MAKE: all\n  INCLUDE_ADVANCED: true\n"
                 "halfcell:\n  HALFCELL_HOLD_MIN_S: 45\n  HALFCELL_DRT_SPECTRA: ocv\n  HALFCELL_DRT: false\n"
                 "  HALFCELL_OCV_J_MA_CM2: 0.1\n  HALFCELL_FE_SETTLE_MIN: null\n", encoding="utf-8")
    notes = []
    v = config.load(p, notes=notes)
    assert v["CELL"] == "half" and v["HOLD_MIN_S"] == 45 and v["SERIES_SPECTRA"] == "rest"
    assert v["REST_J_MA_CM2"] == 0.1 and "drt" not in v["ANALYSE"] and "fe" in v["ANALYSE"]
    assert not [k for k in v if k in config.RETIRED or k in config.RENAMED]
    assert config.check(v, check_paths=False).ok
    text = " | ".join(notes)
    assert "PROCEDURE: halfcell is now CELL: half" in text and "HALFCELL_HOLD_MIN_S is now called HOLD_MIN_S" in text
    assert "HALFCELL_DRT: false is now ANALYSE without drt" in text
    assert config.load_for_engine(p)["SETTINGS_NOTES"] == notes
    # a file that forced one of the full-cell routes: nothing to set, the files say
    p.write_text("experiment:\n  PROCEDURE: ramp\n", encoding="utf-8")
    notes = []
    v = config.load(p, notes=notes)
    assert v["CELL"] == "auto" and len(notes) == 1 and "one analysis" in notes[0]
    # every renamed option exists under its new name, and none under the old
    d = config.load()
    assert all(new in d and old not in d for old, new in config.RENAMED.items())
    assert not [k for k in config.RETIRED if k in d]


def test_figure_names_of_earlier_versions_in_a_settings_file(tmp_path):
    """Figures are numbered by topic since 2.1; a file that names them the old way means the same figures."""
    p = tmp_path / "old.yaml"
    p.write_text("figures:\n  ONLY_FIGURES: [01A_FE_vs_time, 82_polarization_curve, 401_chronopotentiograms]\n"
                 "  SKIP_FIGURES: [81_FE_stacked_vs_current_density]\n"
                 "  SKIP_FIGURE_PREFIXES: [60_EIS_DRT, '62', 9]\n"
                 "three_electrode:\n  THREE_ELECTRODE_FIG60_LOOPS: 6\n", encoding="utf-8")
    notes = []
    v = config.load(p, notes=notes)
    assert v["ONLY_FIGURES"] == ["101_FE_vs_time", "402_polarization_curve", "401_chronopotentiograms"]
    assert v["SKIP_FIGURES"] == ["151_FE_stacked_vs_current_density"]
    assert v["SKIP_FIGURE_PREFIXES"] == ["651_EIS_DRT", "604_EIS_ECM_multiarc", "652_ECM_", "9"]
    assert v["THREE_ELECTRODE_SPECTRUM_FIGURES"] == 6 and config.check(v, check_paths=False).ok
    text = " | ".join(notes)
    assert "01A_FE_vs_time is now 101_FE_vs_time" in text and "60_EIS_DRT is now 651_EIS_DRT" in text
    assert "THREE_ELECTRODE_FIG60_LOOPS is now called THREE_ELECTRODE_SPECTRUM_FIGURES" in text
    assert "401_chronopotentiograms is now" not in text
    # a file that names them the new way is read as it stands, without a note
    p.write_text("figures:\n  ONLY_FIGURES: [101_FE_vs_time]\n  SKIP_FIGURE_PREFIXES: ['651_EIS_DRT', '60']\n", encoding="utf-8")
    notes = []
    v = config.load(p, notes=notes)
    assert v["ONLY_FIGURES"] == ["101_FE_vs_time"] and v["SKIP_FIGURE_PREFIXES"] == ["651_EIS_DRT", "60"] and not notes


def test_every_option_has_a_section():
    from edra.schema import section_of
    assert all(section_of(k) for k in config.load())


def test_unknown_option_is_rejected(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("experiment:\n  ELECTRODE_AREA: 5\n")
    with pytest.raises(config.ConfigError, match="ELECTRODE_AREA_CM2"):
        config.load(p)


def test_wrong_type_and_bad_window_are_errors():
    v = config.load()
    v["ELECTRODE_AREA_CM2"] = "five"
    v["ADM_BASELINE_START_MIN"], v["ADM_BASELINE_END_MIN"] = 2, 4
    v["TIME_WINDOW_MINUTES"] = [120, 60]
    errs = "\n".join(config.check(v, check_paths=False).errors)
    assert "ELECTRODE_AREA_CM2" in errs
    assert "ADM_BASELINE_START_MIN" in errs
    assert "TIME_WINDOW_MINUTES" in errs


def test_reversed_flow_filter_is_a_warning():
    v = config.load()
    v["ADM_FILTER_MODE"] = "fixed"
    v["ADM_FILTER_LOW"], v["ADM_FILTER_HIGH"] = 33, 25
    res = config.check(v, check_paths=False)
    assert res.ok and any("ADM_FILTER_LOW" in w for w in res.warnings)


def test_partial_preset_round_trip(tmp_path):
    v = config.load()
    v["CATALYST"] = "Cu"
    p = config.save(v, tmp_path / "p.yaml", only_changes=True)
    assert "CATALYST" in p.read_text() and "GC_SLOPE_CO" not in p.read_text()
    assert config.load(p)["CATALYST"] == "Cu"


def test_engine_refuses_invalid_settings(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment:\n  CATALYST: Pt\n")
    r = subprocess.run([sys.executable, "-c", "import settings"], cwd=ROOT / "engine",
                       env=dict(os.environ, EDRA_CONFIG=str(bad)),
                       capture_output=True, text=True)
    assert r.returncode != 0 and "CATALYST" in r.stderr


def test_the_earlier_name_of_the_settings_variable_still_works(tmp_path):
    """CO2_CONFIG named the settings file before the app was called EDRA; a script that sets it keeps working."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment:\n  CATALYST: Pt\n")
    env = {k: v for k, v in os.environ.items() if k != "EDRA_CONFIG"}
    r = subprocess.run([sys.executable, "-c", "import settings"], cwd=ROOT / "engine",
                       env=dict(env, CO2_CONFIG=str(bad)), capture_output=True, text=True)
    assert r.returncode != 0 and "CATALYST" in r.stderr


def test_a_bare_off_in_a_settings_file_is_the_word(tmp_path):
    """YAML reads `off` and `no` without quotes as false, `on` and `yes` as true.
    For the options that name the spectra of a step the word is what was meant."""
    f = tmp_path / "mine.yaml"
    f.write_text("pydrt:\n  EIS_DRT_PYDRT_CREDIBLE_LOOPS: off\n  EIS_DRT_PYDRT_PEAK_LOOPS: no\n"
                 "  EIS_DRT_PYDRT_KK_LOOPS: on\n  EIS_DRT_PYDRT_COMPARE_LOOPS: [1, 3]\n"
                 "drt_ecm:\n  EIS_ECM_INCLUDE_INDUCTANCE: false\n", encoding="utf-8")
    v = config.load(f)
    assert (v["EIS_DRT_PYDRT_CREDIBLE_LOOPS"], v["EIS_DRT_PYDRT_PEAK_LOOPS"]) == ("off", "off")
    assert v["EIS_DRT_PYDRT_KK_LOOPS"] == "representative" and v["EIS_DRT_PYDRT_COMPARE_LOOPS"] == [1, 3]
    assert v["EIS_ECM_INCLUDE_INDUCTANCE"] is False              # a true/false option stays one
    assert not config.check(v, check_paths=False).errors
    eng = config.load_for_engine(f)
    assert eng["EIS_DRT_PYDRT_CREDIBLE_LOOPS"] == "off"
    # every such option is one of the settings
    from edra.schema import SPECTRUM_SELECTORS
    assert set(SPECTRUM_SELECTORS) <= set(config.load_defaults())
