"""GC calibration sets: several calibrations by date, and choosing one for a run."""
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

from edra import calibration as CAL, config, runner
from conftest import ROOT


@pytest.fixture
def cal_dir(tmp_path, monkeypatch):
    d = tmp_path / "calibrations"
    monkeypatch.setattr(CAL, "CAL_DIR", d)
    return d


def three_sets():
    CAL.save_set("spring", "2026-06-01", {"GC_SLOPE_CO": 5.0e6, "GC_SLOPE_H2": 4.0e4})
    CAL.save_set("cylinder A", "2026-07-05", {"GC_SLOPE_CO": 5.4e6, "GC_SLOPE_H2": 4.4e4,
                                               "GC_SLOPE_CO2": 5.41e6, "GC_SLOPE_CH4": 0},
                 uncertainty_pct=1.5, slope_is_percent=True, note="after column change")
    CAL.save_set("autumn", "2026-08-01", {"GC_SLOPE_CO": 6.0e6})


def test_the_set_in_force_on_a_date(cal_dir):
    assert CAL.sets() == [] and CAL.in_force("2026-07-07") is None
    three_sets()
    assert [s["id"] for s in CAL.sets()] == ["2026-08-01_autumn", "2026-07-05_cylinder_A",
                                             "2026-06-01_spring"]                # newest first
    assert CAL.in_force("2026-07-07")["name"] == "cylinder A"
    assert CAL.in_force(datetime(2026, 7, 5, 23, 59))["name"] == "cylinder A"    # the same day counts
    assert CAL.in_force("2026-07-04")["name"] == "spring"
    assert CAL.in_force("2026-12-31")["name"] == "autumn"
    assert CAL.in_force("2026-05-31") is None                                     # before the first set
    a = CAL.get("2026-07-05_cylinder_A")
    assert "GC_SLOPE_CH4" not in a["slopes"] and a["uncertainty_pct"] == 1.5      # 0 = not in the set


def test_resolve_writes_plain_slopes(cal_dir):
    three_sets()
    v = config.load()
    typed_co2, typed_ch4 = v["GC_SLOPE_CO2"], v["GC_SLOPE_CH4"]
    out, info = CAL.resolve(v, datetime(2026, 7, 7, 7, 32))                        # manual: nothing changes
    assert info == {"mode": "manual"} and out["GC_SLOPE_CO"] == v["GC_SLOPE_CO"]

    v["GC_CALIBRATION"] = "auto"
    out, info = CAL.resolve(v, datetime(2026, 7, 7, 7, 32))
    assert info["id"] == "2026-07-05_cylinder_A" and info["mode"] == "auto" and info["age_days"] == 2
    assert out["GC_SLOPE_CO"] == 5.4e6 and out["GC_SLOPE_H2"] == 4.4e4 and out["GC_SLOPE_CO2"] == 5.41e6
    assert out["GC_SLOPE_CH4"] == typed_ch4 and "GC_SLOPE_CH4" in info["kept"]    # not in the set: kept
    assert out["U_GC_CALIBRATION_PCT"] == 1.5
    # the result is pinned: repeating a run from it cannot pick another set
    assert out["GC_CALIBRATION"] == "manual" and "cylinder A" in out["GC_CALIBRATION_USED"]
    assert "in force on the experiment of 2026-07-07" in out["GC_CALIBRATION_USED"]
    again, info2 = CAL.resolve(out, datetime(2026, 12, 1))
    assert info2["mode"] == "manual" and again["GC_SLOPE_CO"] == 5.4e6
    assert info2["matches"] == "2026-07-05_cylinder_A"            # typed slopes that are a set's
    assert "those of 2026-07-05 · cylinder A" in again["GC_CALIBRATION_USED"]
    again["GC_SLOPE_CO"] = 5.5e6                                   # changed by hand: no longer that set
    assert CAL.resolve(again, datetime(2026, 12, 1))[0]["GC_CALIBRATION_USED"] is None
    assert v["GC_CALIBRATION"] == "auto" and v["GC_SLOPE_CO2"] == typed_co2        # the input is untouched
    assert config.check(out).errors == []
    assert "measured 2 day(s) before" in CAL.describe(info) and "CO 5,400,000" in CAL.describe(info)

    v["GC_CALIBRATION"] = "2026-08-01_autumn"                                      # one set, whatever the date
    out, info = CAL.resolve(v, datetime(2026, 7, 7))
    assert out["GC_SLOPE_CO"] == 6.0e6 and out["GC_SLOPE_H2"] == v["GC_SLOPE_H2"]
    assert info["age_days"] == -25 and "AFTER" in CAL.describe(info)


def test_choices_that_cannot_be_met(cal_dir):
    v = dict(config.load(), GC_CALIBRATION="auto")
    with pytest.raises(CAL.CalibrationError, match="no calibration sets yet"):
        CAL.resolve(v, datetime(2026, 7, 7))
    three_sets()
    with pytest.raises(CAL.CalibrationError, match="earliest set is 2026-06-01"):
        CAL.resolve(v, datetime(2026, 1, 1))
    with pytest.raises(CAL.CalibrationError, match="no GC data"):
        CAL.resolve(v, None)
    v["GC_CALIBRATION"] = "2020-01-01_gone"
    with pytest.raises(CAL.CalibrationError, match="not in config/calibrations"):
        CAL.resolve(v, datetime(2026, 7, 7))
    assert any("2020-01-01_gone" in e for e in config.check(v).errors)
    assert config.check(dict(v, GC_CALIBRATION="2026-07-05_cylinder_A")).errors == []


def test_edit_delete_and_hand_written_files(cal_dir):
    three_sets()
    p = CAL.save_set("cylinder B", "2026-07-06", {"GC_SLOPE_CO": 5.5e6}, replace_id="2026-07-05_cylinder_A")
    assert p.stem == "2026-07-06_cylinder_B" and CAL.get("2026-07-05_cylinder_A") is None
    assert CAL.delete_set("2026-07-06_cylinder_B") and not CAL.delete_set("nothing")
    with pytest.raises(CAL.CalibrationError):
        CAL.save_set("empty", "2026-07-01", {"GC_SLOPE_CO": 0})
    with pytest.raises(CAL.CalibrationError):
        CAL.save_set("  ", "2026-07-01", {"GC_SLOPE_CO": 1.0})
    # a file written by hand: an unquoted date, an option that is not a slope, a broken file
    (cal_dir / "2026-09-01_by_hand.yaml").write_text(
        "name: by hand\ndate: 2026-09-01\nslopes: {GC_SLOPE_CO: 5100000, SOMETHING_ELSE: 3}\n", encoding="utf-8")
    (cal_dir / "broken.yaml").write_text("slopes: [1, 2\n", encoding="utf-8")
    (cal_dir / "no_date.yaml").write_text("name: x\nslopes: {GC_SLOPE_CO: 1}\n", encoding="utf-8")
    s = CAL.in_force("2026-09-02")
    assert s["name"] == "by hand" and s["slopes"] == {"GC_SLOPE_CO": 5100000.0}
    assert len(CAL.sets()) == 3


def test_a_run_stops_before_it_starts_when_no_set_applies(cal_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    v = config.load(ROOT / "config" / "presets" / "example_potential_controlled.yaml")
    v["GC_CALIBRATION"] = "auto"
    with pytest.raises(config.ConfigError, match="no calibration sets yet"):
        runner.run(v, log=lambda s: None)
    assert not (tmp_path / "results").exists()                                      # nothing was written


@pytest.mark.slow
def test_halfcell_run_with_the_calibration_of_its_date(cal_dir, tmp_path):
    """A whole run with GC_CALIBRATION = auto: the set in force on the day of
    the experiment (30 Sept 2026) gives the slopes, the run records them, and
    the concentrations in the FE table are the peak areas over those slopes."""
    CAL.save_set("old", "2026-06-01", {"GC_SLOPE_CO": 1.0e6, "GC_SLOPE_H2": 1.0e4})
    CAL.save_set("september", "2026-09-29", {"GC_SLOPE_CO": 6.0e6, "GC_SLOPE_H2": 5.0e4},
                 uncertainty_pct=2.0)
    CAL.save_set("later", "2026-10-15", {"GC_SLOPE_CO": 9.0e6})
    v = config.load(ROOT / "config" / "presets" / "example_potential_controlled.yaml")
    v["GC_CALIBRATION"] = "auto"
    v["HALFCELL_WORKBOOK"] = False
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    lines = []
    runner.run(v, log=lines.append, run_dir=run_dir)
    used = config.load(run_dir / "settings_used.yaml")
    assert used["GC_SLOPE_CO"] == 6.0e6 and used["GC_SLOPE_H2"] == 5.0e4
    assert used["GC_CALIBRATION"] == "manual" and "september" in used["GC_CALIBRATION_USED"]
    assert used["U_GC_CALIBRATION_PCT"] == 2.0
    import json
    cal = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))["gc_calibration"]
    assert cal["id"] == "2026-09-29_september" and cal["age_days"] == 1 and cal["mode"] == "auto"
    assert any("GC calibration: 2026-09-29 · september" in ln for ln in lines)
    fe = pd.read_csv(run_dir / "figures" / "101_FE_calculation.csv")
    ok = fe[fe["FE_CO"].notna() & (fe["CO_area"] > 0)]
    assert len(ok) > 5
    assert (ok["conc_CO_pct"] / (ok["CO_area"] / 6.0e6)).between(0.9999, 1.0001).all()
    assert (ok["u_FE_CO"] >= ok["FE_CO"] * 0.02 * 0.999).all()                     # the set's 2 % is in the ±
