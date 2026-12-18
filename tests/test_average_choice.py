"""Which GC points count in the averages: the automatic rule and the user's own choice."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edra import config, metadata
from edra.util import in_average
from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))
from test_fe_core import _run_fe  # noqa: E402


# ─────────────────────────────────────────────────────────────────
#  the engine
# ─────────────────────────────────────────────────────────────────
def test_points_counted_or_left_out_by_hand(monkeypatch):
    import edra_analysis as ca
    fe0, gc, _ = _run_fe(monkeypatch)
    t = lambda i: str(gc["Acquired_dt"].iloc[i])
    flagged = fe0.index[fe0["qc_flags"].eq("settling")]
    clean = fe0.index[fe0["qc_flags"].eq("") & fe0["FE_total"].notna()]
    assert len(flagged) and len(clean) > 3
    # without a choice: a point counts when it has an FE value and no flag
    assert fe0["qc_in_average"].tolist() == (fe0["qc_flags"].eq("") & fe0["FE_total"].notna()).tolist()
    assert (fe0["qc_by_hand"] == "").all()
    f, c, x = int(flagged[0]), int(clean[1]), int(clean[2])
    logs = []
    import fe_core
    import settings
    monkeypatch.setattr(settings, "QC_EXCLUDE_POINTS", [{"time": t(x), "reason": "valve"}], raising=False)
    monkeypatch.setattr(settings, "QC_AVERAGE_POINTS", [
        {"time": t(f), "use": True, "reason": "flow was steady"},      # flagged, counted anyway
        {"time": t(c), "use": False, "reason": ""},                    # not flagged, left out
        {"time": t(x), "use": True},                                   # excluded from the FE: cannot count
        {"time": "2020-01-01 00:00:00", "use": True}], raising=False)  # no such injection
    fe, _, _ = _run_fe_keep(monkeypatch, logs)
    assert bool(fe.loc[f, "qc_in_average"]) and fe.loc[f, "qc_by_hand"] == "in"
    assert fe.loc[f, "qc_flags"] == "settling"                         # the flag itself stays
    assert fe.loc[f, "qc_note"] == "counted in the averages by hand: flow was steady"
    assert not fe.loc[c, "qc_in_average"] and fe.loc[c, "qc_by_hand"] == "out"
    assert fe.loc[c, "qc_note"] == "left out of the averages by hand"
    assert not fe.loc[x, "qc_in_average"] and fe.loc[x, "qc_by_hand"] == "" and fe.loc[x, "qc_note"] == "valve"
    # the FE of a point chosen either way is untouched: only the averages change
    keep = fe.index != x
    pd.testing.assert_series_equal(fe.loc[keep, "FE_CO"], fe0.loc[keep, "FE_CO"])
    assert set(ca.unflagged(fe).index) == (set(clean) | {f}) - {c, x}
    assert ca.in_average(fe).sum() == len(clean) - 1
    assert any("no GC injection within" in ln and "QC_AVERAGE_POINTS" in ln for ln in logs)
    assert any("excluded from the FE, so it cannot count" in ln for ln in logs)
    assert any("1 flagged or doubtful GC point(s) counted by hand, 1 left out by hand" in ln for ln in logs)
    # a table from before the column existed: the points without a flag
    old = fe.drop(columns=["qc_in_average", "qc_by_hand"])
    assert ca.in_average(old).tolist() == old["qc_flags"].eq("").tolist()
    assert in_average(old).tolist() == old["qc_flags"].eq("").tolist()
    assert in_average(pd.read_csv(_csv(fe))).tolist() == fe["qc_in_average"].tolist()   # as read back from a file
    assert fe_core.parse_average_points([{"time": "2026-07-07 14:32:10", "use": "no", "reason": "r"},
                                         {"time": "x"}, "text"]) == [(pd.Timestamp("2026-07-07 14:32:10"), False, "r")]


def _run_fe_keep(monkeypatch, logs):
    """_run_fe with the settings already patched kept, and the log lines collected."""
    import fe_core
    import settings
    from test_fe_core import _cfg
    t0 = pd.Timestamp("2026-07-07 12:00:00")
    tc = pd.date_range(t0, periods=600, freq="30s")
    i_a = np.where(tc < t0 + pd.Timedelta(hours=2), 0.25, 0.50)
    cp = pd.DataFrame({"datetime": tc, "I_A": i_a, "I/mA": -i_a * 1000, "<Ewe/V>": -3.0})
    ta = pd.date_range(t0 - pd.Timedelta(minutes=30), periods=3600, freq="6s")
    adm = pd.DataFrame({"LogTime": ta, "LogFlow": 17.0})
    tg = pd.date_range(t0 + pd.Timedelta(minutes=23), periods=30, freq="9min")
    gc = pd.DataFrame({"Acquired_dt": tg, "Ch1_CO_Area": 1.0, "Ch2_H2_Area": 1.0,
                       "conc_CO_pct": 18.0, "conc_H2_pct": 1.5, "y_CO": 0.18, "y_H2": 0.015})
    fe = fe_core.compute_fe(gc, adm, cp, _cfg(electrode_area_cm2=5.0), t0, log_fn=logs.append)
    return fe, gc, cp


def _csv(fe) -> "Path":
    import tempfile
    p = Path(tempfile.mkdtemp()) / "fe.csv"
    fe.to_csv(p, index=False)
    return p


def test_level_averages_use_the_samples_that_count():
    """FE per level, the same for a held current and a held potential: a sample belongs to
    the hold its gas was made in (with a minute of grace after the hold), the holds at one
    set point are one level, and the average uses the samples that count. A level none of
    whose samples count is still listed, from all its samples, and marked."""
    import ec_analysis as EA
    t0 = pd.Timestamp("2026-09-30 09:00:00")

    def at(m):
        return t0 + pd.Timedelta(minutes=m)
    holds = pd.DataFrame({
        "hold_id": [0, 1, 2, 3], "step": [1, 2, 3, 4], "kind": ["load", "rest", "load", "load"],
        "control": "potential", "set_level": [-0.9, np.nan, -1.3, -0.9], "file": "a.mpt",
        "t_start": [at(0), at(31), at(40), at(72)], "t_end": [at(30), at(39), at(70), at(102)],
        "I_mA": [-40.0, 0.0, -160.0, -48.0], "j_mA_cm2": [-10.0, 0.0, -40.0, -12.0],
        "E_mean": [-0.9, -0.1, -1.3, -0.9], "E_V": [-0.3, 0.5, -0.7, -0.3], "E_irfree_V": [-0.28, 0.5, -0.6, -0.27]})
    minutes = [-5, 8, 15, 30.5, 33, 45, 55, 80, 90]
    fe = pd.DataFrame({
        "datetime": [at(m) for m in minutes],
        "FE_CO": [np.nan, 80, 84, 150, 20, 30, 50, 60, 64.0],
        "FE_H2": [np.nan] + [10.0] * 8,
        "I_mA": -40.0, "in_CP": [False] + [True] * 8,
        "qc_flags": ["no_current", "", "", "fe_over_max", "", "settling", "settling", "", ""],
        "qc_in_average": [False, True, True, False, False, False, False, True, True]})
    fe["FE_total"] = fe["FE_CO"] + fe["FE_H2"]
    R = {"fe_df": fe, "holds": holds, "experiment": None, "spectra_all": None}
    cfg = type("C", (), {"electrode_area_cm2": 4.0})()
    logs = []
    EA.fe_per_level(R, cfg, logs.append)
    # which hold made the gas: before the first hold none, 30.5 min still the first hold, 33 min the rest
    assert R["fe_df"]["hold_id"].tolist() == [-1, 0, 0, 0, 1, 2, 2, 3, 3]
    by_hold = R["fe_by_hold"].set_index("hold_id")
    assert list(by_hold.index) == [0, 2, 3]                                   # the rest is not a level
    assert by_hold.loc[0, "n_gc"] == 2 and by_hold.loc[0, "n_gc_all"] == 3 and by_hold.loc[0, "FE_CO"] == pytest.approx(82.0)
    assert not by_hold.loc[2, "counted"] and by_hold.loc[2, "n_gc"] == 0 and by_hold.loc[2, "FE_CO"] == pytest.approx(40.0)
    levels = R["fe_by_level"]
    assert levels["set_level"].tolist() == [-1.3, -0.9] and levels["n_holds"].tolist() == [1, 2]
    assert levels["counted"].tolist() == [False, True] and levels["n_gc"].tolist() == [0, 4]
    assert levels.loc[1, "FE_CO_mean"] == pytest.approx(np.mean([80, 84, 60, 64]))
    assert levels.loc[1, "j_CO_mA_cm2"] == pytest.approx(np.mean([8.0, 8.4, 7.2, 7.68]))
    assert R["fe_df"]["level_id"].tolist() == [-1, 1, 1, 1, -1, 0, 0, 1, 1]
    assert any("at 1 of them no sample passed the checks" in ln for ln in logs)
    # the choice by hand reaches the level through qc_in_average: count the two settling samples
    fe2 = fe.drop(columns=["hold_id", "level_id"]).assign(
        qc_in_average=[False, True, True, False, False, True, True, True, True])
    R = {"fe_df": fe2, "holds": holds, "experiment": None, "spectra_all": None}
    EA.fe_per_level(R, cfg, logs.append)
    assert R["fe_by_level"]["counted"].all() and R["fe_by_level"].loc[0, "n_gc"] == 2


# ─────────────────────────────────────────────────────────────────
#  the experiment's own list, and the settings
# ─────────────────────────────────────────────────────────────────
def test_choices_are_kept_with_the_experiment(tmp_path):
    assert metadata.average_choices(tmp_path) == []
    p = metadata.save_average_choices(tmp_path, [
        {"time": "2026-07-07 14:32:10", "use": True, "reason": " steady "},
        {"time": "2026-07-07 13:05:00", "use": False},
        {"time": "2026-07-07 14:32:10", "use": False},                    # a time given twice: the first stays
        {"time": ""}, "text"])
    assert p.name == "average_points.yaml" and p.read_text(encoding="utf-8").startswith("# GC injections")
    got = metadata.average_choices(tmp_path)
    assert got == [{"time": "2026-07-07 13:05:00", "use": False, "reason": ""},
                   {"time": "2026-07-07 14:32:10", "use": True, "reason": "steady"}]
    merged = metadata.merge_average_choices(got, [{"time": "2026-07-07 13:05:00", "use": True, "reason": "x"}])
    assert [(m["time"][-8:], m["use"]) for m in merged] == [("13:05:00", True), ("14:32:10", True)]
    metadata.save_average_choices(tmp_path, [])
    assert not p.exists()
    p.write_text("not: [a list", encoding="utf-8")
    assert metadata.average_choices(tmp_path) == []
    # the setting: filled in by the app for each run, checked like the other lists
    v = config.load()
    assert v["QC_AVERAGE_POINTS"] == [] and "QC_AVERAGE_POINTS" in config.MANAGED
    v["QC_AVERAGE_POINTS"] = got
    assert not config.check(v, check_paths=False).errors
    assert "QC_AVERAGE_POINTS" not in config.changed_from_defaults(v)
    v["QC_AVERAGE_POINTS"] = [{"time": "yesterday-ish", "use": True}]
    assert any("QC_AVERAGE_POINTS" in e for e in config.check(v, check_paths=False).errors)


# ─────────────────────────────────────────────────────────────────
#  the app
# ─────────────────────────────────────────────────────────────────
@pytest.fixture
def run_with_flags(tmp_path):
    """A run of 8 GC points (the first and the last flagged) and its experiment folder."""
    exp = tmp_path / "exp 260101"
    exp.mkdir()
    run = tmp_path / "results" / "exp 260101" / "2026-01-01_120000"
    (run / "figures").mkdir(parents=True)
    t = pd.date_range("2026-01-01 12:00", periods=8, freq="12min")
    df = pd.DataFrame({"datetime": t, "in_CP": True, "I_mA": 500.0, "adm_sccm": 45.0,
                       "FE_CO": [20.0, 80, 82, 84, 86, 88, 90, 40], "FE_H2": 10.0,
                       "j_mA_cm2": 100.0, "E_cell_V": 2.8,
                       "qc_flags": ["settling"] + [""] * 6 + ["stale_current"], "qc_note": ""})
    df["FE_total"] = df["FE_CO"] + df["FE_H2"]
    df["qc_excluded"] = False
    df["qc_in_average"] = df["qc_flags"].eq("")
    df["qc_by_hand"] = ""
    df.to_csv(run / "figures" / "101_FE_calculation.csv", index=False)
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(exp)
    config.save(v, run / "settings_used.yaml")
    (run / "run_info.json").write_text(json.dumps({"degraded": [], "t0": "2026-01-01 12:00:00"}), encoding="utf-8")
    return run, exp


def test_key_numbers_use_the_points_that_count(run_with_flags):
    from edra import compare
    from edra.ui import common
    run, _exp = run_with_flags
    s = common.fe_summary(run)
    assert s["n_used"] == 6 and s["FE_CO"] == pytest.approx(85.0) and s["n_flagged"] == 2
    m = compare.metrics(run)
    assert m["n_fe_used"] == 6 and m["FE_CO_mean"] == pytest.approx(85.0)
    # the run after a choice: the flagged first point counted, an unflagged one left out
    p = run / "figures" / "101_FE_calculation.csv"
    df = pd.read_csv(p)
    df["qc_by_hand"] = ""                                   # an empty text column is read back as numbers
    df.loc[0, "qc_in_average"], df.loc[0, "qc_by_hand"] = True, "in"
    df.loc[3, "qc_in_average"], df.loc[3, "qc_by_hand"] = False, "out"
    df.to_csv(p, index=False)
    s = common.fe_summary(run)
    assert s["n_used"] == 6 and s["FE_CO"] == pytest.approx(np.mean([20, 80, 82, 86, 88, 90]))
    assert compare.metrics(run, refresh=True)["FE_CO_mean"] == pytest.approx(np.mean([20, 80, 82, 86, 88, 90]))
    # a run from before the column existed: the points without a flag, as it was
    df.drop(columns=["qc_in_average", "qc_by_hand"]).to_csv(p, index=False)
    assert common.fe_summary(run)["FE_CO"] == pytest.approx(85.0)


def _quality(run):
    from pathlib import Path
    from edra.ui import analyse, common
    common.init()
    analyse.quality_box(Path(run), analyse._fe_table(run, common.run_stamp(Path(run))), [])


def _table(at):
    return next(d for d in at.dataframe if "In the averages" in d.value.columns)


def test_choose_on_the_results_page_which_points_count(run_with_flags):
    from streamlit.testing.v1 import AppTest
    from edra.ui import analyse
    run, exp = run_with_flags
    at = AppTest.from_function(_quality, args=(str(run),), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Which points count in the averages" in m.value and "2 of 8 flagged" in m.value for m in at.markdown)
    t = _table(at).value
    assert t["In the averages"].tolist() == [False, False]              # only the flagged points, not counted
    assert t["Why flagged"].tolist() == ["shortly after a current step", "current sample far from the injection"]
    assert not at.info                                                   # nothing has changed yet
    # tick the first flagged point, with a reason
    at.session_state[analyse.average_editor_key(run, True, [])] = {
        "edited_rows": {0: {"In the averages": True, "Reason": "flow was steady"}}, "added_rows": [], "deleted_rows": []}
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert metadata.average_choices(exp) == [{"time": "2026-01-01 12:00:00", "use": True, "reason": "flow was steady"}]
    t = _table(at).value
    assert t["In the averages"].tolist() == [True, False] and t["Chosen"].tolist() == ["by hand", ""]
    assert any("The choice of points for the averages has changed since this run was made" in i.value for i in at.info)
    assert any(b.label == "Run again with this run's settings" for b in at.button)
    # every point, to leave an unflagged one out
    next(tg for tg in at.toggle if tg.label == "Only flagged points").set_value(False).run()
    t = _table(at).value
    assert len(t) == 8 and t["In the averages"].tolist() == [True] + [True] * 6 + [False]
    cur = metadata.average_choices(exp)
    at.session_state[analyse.average_editor_key(run, False, cur)] = {
        "edited_rows": {3: {"In the averages": False}}, "added_rows": [], "deleted_rows": []}
    at.run()
    assert [(c["time"][-8:], c["use"]) for c in metadata.average_choices(exp)] == [("12:00:00", True), ("12:36:00", False)]
    # all points of one kind at once
    next(b for b in at.button if b.label == "Leave them all out").click().run()
    assert not at.exception, [e.value for e in at.exception]
    got = {c["time"][-8:]: c for c in metadata.average_choices(exp)}
    assert got["12:00:00"]["use"] is False and got["12:00:00"]["reason"] == "flow was steady"
    # and back to the automatic choice
    next(b for b in at.button if b.label.startswith("Back to the automatic choice")).click().run()
    assert metadata.average_choices(exp) == [] and not (exp / "average_points.yaml").exists()
    assert not at.info


def test_a_run_made_with_the_choice_shows_nothing_pending(run_with_flags):
    from streamlit.testing.v1 import AppTest
    run, exp = run_with_flags
    choice = [{"time": "2026-01-01 12:00:00", "use": True, "reason": ""}]
    metadata.save_average_choices(exp, choice)
    v = config.load(run / "settings_used.yaml")
    v["QC_AVERAGE_POINTS"] = choice
    config.save(v, run / "settings_used.yaml")
    at = AppTest.from_function(_quality, args=(str(run),), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.info and _table(at).value["In the averages"].tolist() == [True, False]
    # the experiment folder is gone: the table is shown, the choice cannot be changed
    (exp / "average_points.yaml").unlink()
    exp.rmdir()
    at = AppTest.from_function(_quality, args=(str(run),), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("the choice cannot be changed" in c.value for c in at.caption)


def test_half_cell_table_shows_the_hold_averages(run_with_flags):
    """In a half-cell run the tick is the membership in the average of the potential."""
    from streamlit.testing.v1 import AppTest
    run, _exp = run_with_flags
    fe = pd.read_csv(run / "figures" / "101_FE_calculation.csv")
    h = fe.assign(hold_id=[-1, 0, 0, 0, 1, 1, 1, -1],
                  in_hold_average=[False, True, True, True, True, True, False, False])
    h.loc[0, "qc_flags"] = "settling"
    h.to_csv(run / "figures" / "H_FE_per_GC_point.csv", index=False)
    at = AppTest.from_function(_quality, args=(str(run),), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    next(tg for tg in at.toggle if tg.label == "Only flagged points").set_value(False).run()
    assert _table(at).value["In the averages"].tolist() == [False, True, True, True, True, True, False, False]
    assert any("Half-cell run" in c.value for c in at.caption)


def test_the_run_takes_the_experiment_s_choice():
    """The list kept with the experiment is what the engine is given."""
    from edra import runner
    src = Path(runner.__file__).read_text(encoding="utf-8")
    assert 'values["QC_AVERAGE_POINTS"] = metadata.merge_average_choices(' in src
    assert "metadata.average_choices(report.folder)" in src
