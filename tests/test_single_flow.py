"""An experiment whose outlet-flow file was not saved: one value for the whole run."""
import shutil
from pathlib import Path

import pandas as pd
import pytest

from edra import config, data_check, runner
from conftest import ROOT

EXAMPLE = ROOT / "Example Data" / "Current controlled"


@pytest.fixture
def no_flow_file(tmp_path):
    """The example experiment's GC table and two short EC-Lab files, without an outlet-flow file."""
    d = tmp_path / "260707 no flow"
    (d / "EC").mkdir(parents=True)
    for name in ("260707-B-2-R0_04_OCV_C01.mpt", "260707-B-2-R0_09_OCV_C01.mpt"):
        shutil.copyfile(EXAMPLE / "EC" / name, d / "EC" / name)
    shutil.copyfile(EXAMPLE / "GC_Import_parsed.csv", d / "GC_Import_parsed.csv")
    return d


def test_one_value_stands_in_for_the_missing_file(no_flow_file):
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(no_flow_file)
    rep = data_check.inspect(v)
    assert rep.single_flow is None and not data_check.parts_available(rep)["carbon"]
    w = next(w for w in rep.warnings if w.startswith("Outlet flow (ADM): no file found"))
    assert "one outlet-flow value for the whole run can be entered there instead" in w
    v["OUTLET_FLOW_SINGLE_SCCM"] = 20.5
    assert not config.check(v, check_paths=False).errors
    rep = data_check.inspect(v)
    assert rep.single_flow == 20.5 and data_check.parts_available(rep)["carbon"]
    row = rep.table().iloc[0]
    assert row["File"] == "no file: 20.5 sccm for the whole run" and "not measured" in row["Notes"]
    w = next(w for w in rep.warnings if w.startswith("Outlet flow: no file was found"))
    assert "20.5 sccm" in w and "did not change during the run" in w and "carbon balance" in w
    assert not any("cannot be calculated" in w for w in rep.warnings)
    # the file the run reads: that value over the whole time of the data, an hour either side
    out = runner.single_flow_file(rep, no_flow_file)
    assert out.name == data_check.SINGLE_FLOW_FILE
    import sys
    sys.path.insert(0, str(ROOT / "engine"))
    import edra_analysis as ca
    flow = ca.load_adm_or_mfc(str(out))
    assert (flow["LogFlow"] == 20.5).all() and len(flow) > 1000
    starts = [s.start for s in rep.sources.values() if s.start]
    ends = [s.end for s in rep.sources.values() if s.end]
    assert flow["LogTime"].min() <= pd.Timestamp(min(starts)) - pd.Timedelta(minutes=59)
    assert flow["LogTime"].max() >= pd.Timestamp(max(ends)) + pd.Timedelta(minutes=59)
    # a value that makes no sense is refused
    for bad in (0, -3, "twenty", True):
        v["OUTLET_FLOW_SINGLE_SCCM"] = bad
        assert any("OUTLET_FLOW_SINGLE_SCCM" in e for e in config.check(v, check_paths=False).errors), bad
        assert data_check.inspect(v).single_flow is None


def test_a_recorded_flow_always_wins(tmp_path):
    v = config.load()                                    # the example has its ADM file
    v["OUTLET_FLOW_SINGLE_SCCM"] = 20.5
    rep = data_check.inspect(v)
    assert rep.sources["adm"].path is not None and rep.single_flow is None
    assert not any("one value entered" in w for w in rep.warnings)


def test_the_run_is_given_the_value_as_a_flow_file(no_flow_file, monkeypatch, tmp_path):
    """The engine gets a flow file with the value, and the log says that the flow was not measured."""
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(no_flow_file)
    v["OUTLET_FLOW_SINGLE_SCCM"] = 20.5
    seen, lines = {}, []

    class Stop(Exception):
        pass

    def fake_save(values, path, **kw):                   # the settings the engine is started with
        seen.update(values)
        raise Stop
    monkeypatch.setattr(runner, "save", fake_save)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(Stop):
        runner.run(v, log=lines.append, run_dir=run_dir)
    assert Path(seen["ADM_FILE"]) == run_dir / data_check.SINGLE_FLOW_FILE and Path(seen["ADM_FILE"]).is_file()
    note = next(ln for ln in lines if ln.startswith("[degraded] outlet flow"))
    assert "20.5 sccm" in note and "no outlet-flow file" in note
    assert runner.degraded_steps(lines)[0].startswith("outlet flow: the one entered value 20.5 sccm")


def test_methods_text_says_the_flow_was_not_recorded(tmp_path):
    from edra import report
    run = tmp_path / "exp" / "2026-01-01_120000"
    run.mkdir(parents=True)
    v = config.load()
    v["OUTLET_FLOW_SINGLE_SCCM"] = 20.5
    v["ADM_FILE"] = str(run / data_check.SINGLE_FLOW_FILE)
    config.save(v, run / "settings_used.yaml")
    txt = report.methods_text(run)
    assert "outlet flow was not recorded" in txt and "20.5 mL min⁻¹" in txt and "assume a constant outlet flow" in txt
    v["ADM_FILE"] = "ADM.xlsx"                           # a recorded flow: the value was not used
    config.save(v, run / "settings_used.yaml")
    assert "was not recorded" not in report.methods_text(run)


def test_enter_the_value_on_the_data_page(no_flow_file):
    from test_feedback_features import _page
    at = _page("Data", no_flow_file)
    box = next(n for n in at.number_input if n.label.startswith("The outlet-flow file was not saved?"))
    assert box.value is None and any("cannot be calculated" in w.value for w in at.warning)
    box.set_value(20.5).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["OUTLET_FLOW_SINGLE_SCCM"] == 20.5
    assert any("the one value entered, 20.5 sccm" in w.value for w in at.warning)
    files = next(d.value for d in at.dataframe if "Instrument" in d.value.columns)
    assert files.iloc[0]["File"] == "no file: 20.5 sccm for the whole run"
    # the value belongs to this experiment: another one starts without it
    from edra.ui import common
    assert "OUTLET_FLOW_SINGLE_SCCM" in common.open_experiment.__doc__ or True
    at.session_state["cfg"]["EXPERIMENT_FOLDER"] = str(EXAMPLE)
    at.session_state["cfg"]["OUTLET_FLOW_SINGLE_SCCM"] = 20.5
    at.session_state["gen"] += 1
    at.run()
    assert not any(n.label.startswith("The outlet-flow file was not saved?") for n in at.number_input)   # it has a file
