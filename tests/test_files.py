"""Which file belongs to which instrument, choosing one by hand, and the Browse dialog."""
import base64
import json
import os
import shutil
import subprocess
import sys

import pytest

from edra import config, data_check
from conftest import ROOT

EXAMPLE = ROOT / "Example Data" / "Current controlled"
sys.path.insert(0, str(ROOT / "engine"))
import file_finder  # noqa: E402


def _folder(tmp_path, names):
    d = tmp_path / "exp"
    d.mkdir()
    for n in names:
        (d / n).write_text("x")
    return d


# ─────────────────────────────────────────────────────────────────
#  Recognising a file by its name
# ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", ["ADM.xlsx", "ADM 2.xlsx", "adm 2.XLSX", "ADM2.xlsx", "ADM Flow 3.xlsx",
                                  "2 ADM.xlsx", "flow_ADM_run2.csv", "ADM.csv", "outlet-adm.xlsm"])
def test_outlet_flow_file_is_recognised(tmp_path, name):
    d = _folder(tmp_path, [name, "notes.txt", "GC_Import_parsed.csv"])
    assert file_finder.find(d, "adm") == os.path.join(str(d), name)


@pytest.mark.parametrize("name", ["roadmap.xlsx", "~$ADM.xlsx", ".ADM.xlsx", "outlet flow.xlsx", "ADM.txt",
                                  "ADM.xlsx.part"])
def test_other_files_are_not_taken_as_outlet_flow(tmp_path, name):
    assert file_finder.find(_folder(tmp_path, [name]), "adm") is None


def test_the_usual_name_wins_when_several_fit(tmp_path):
    d = _folder(tmp_path, ["2 ADM.xlsx", "ADM.csv", "ADM.xlsx", "ADM Flow.xlsx", "~$ADM.xlsx"])
    assert [os.path.basename(p) for p in file_finder.candidates(d, "adm")] == \
        ["ADM Flow.xlsx", "ADM.xlsx", "ADM.csv", "2 ADM.xlsx"]
    assert file_finder.choosable(d, "adm")[:4] == ["ADM Flow.xlsx", "ADM.xlsx", "ADM.csv", "2 ADM.xlsx"]


def test_files_offered_for_a_choice_by_hand(tmp_path):
    d = _folder(tmp_path, ["ADM 2.xlsx", "outlet flow.xlsx", "MFC 1 .csv", "readme.txt", "~$ADM 2.xlsx"])
    assert file_finder.choosable(d, "adm") == ["ADM 2.xlsx", "outlet flow.xlsx"]   # not the MFC's file
    assert file_finder.choosable(d, "mfc") == ["MFC 1 .csv", "outlet flow.xlsx"]
    (d / "probe export.csv").write_text("x")
    assert file_finder.choosable(d, "ph") == ["probe export.csv"]      # only .csv can be a pH file


# ─────────────────────────────────────────────────────────────────
#  The data check
# ─────────────────────────────────────────────────────────────────
@pytest.fixture
def exp(tmp_path):
    """An experiment folder with the example's flow file under other names."""
    d = tmp_path / "260707 test"
    d.mkdir()
    shutil.copyfile(EXAMPLE / "ADM.xlsx", d / "ADM 2.xlsx")
    shutil.copyfile(EXAMPLE / "ADM.xlsx", d / "outlet flow.xlsx")
    for name in ("MFC 1 .csv", "GC_Import_parsed.csv", "Cond1.csv", "pH1.csv"):
        shutil.copyfile(EXAMPLE / name, d / name)
    return d


def _values(folder, **kw):
    """Settings for that folder; the potentiostat files are read from the example (EC_FOLDER)."""
    return {**config.load(), "EXPERIMENT_FOLDER": str(folder), "EC_FOLDER": str(EXAMPLE / "EC"), **kw}


def test_renamed_flow_file_is_found_and_read(exp):
    rep = data_check.inspect(_values(exp))
    adm = rep.sources["adm"]
    assert adm.path == exp / "ADM 2.xlsx" and not adm.chosen and not adm.error
    assert adm.n and adm.start < adm.end
    assert not any("files fit" in w for w in rep.warnings)


def test_several_fitting_files_are_reported(exp):
    shutil.copyfile(EXAMPLE / "ADM.xlsx", exp / "ADM.xlsx")
    rep = data_check.inspect(_values(exp))
    assert rep.sources["adm"].path == exp / "ADM 2.xlsx"
    w = [w for w in rep.warnings if "files fit" in w]
    assert len(w) == 1 and "ADM 2.xlsx, ADM.xlsx" in w[0] and "ADM 2.xlsx is used" in w[0]
    rep = data_check.inspect(_values(exp, ADM_FILE="ADM.xlsx"))       # chosen: nothing left to warn about
    assert rep.sources["adm"].path == exp / "ADM.xlsx"
    assert not any("files fit" in w for w in rep.warnings)


def test_no_flow_file_says_how_to_choose_one(exp):
    (exp / "ADM 2.xlsx").unlink()
    rep = data_check.inspect(_values(exp))
    assert rep.sources["adm"].path is None
    assert any("Outlet flow (ADM): no file found" in w and "choose it under 'Files'" in w for w in rep.warnings)


def test_a_file_chosen_by_name_is_read_from_the_experiment_folder(exp):
    v = _values(exp, ADM_FILE="outlet flow.xlsx")
    rep = data_check.inspect(v)
    adm = rep.sources["adm"]
    assert adm.path == exp / "outlet flow.xlsx" and adm.chosen and adm.n
    assert rep.table().iloc[0]["Notes"] == "chosen by hand"
    assert not [e for e in config.check(v).errors if "ADM_FILE" in e]
    assert config.to_engine(v)["ADM_FILE"] == str(exp / "outlet flow.xlsx")   # what the engine opens
    assert config.resolve_file(str(exp / "ADM 2.xlsx"), exp) == exp / "ADM 2.xlsx"   # a full path stays as given


def test_a_chosen_file_that_is_missing_is_an_error(exp):
    v = _values(exp, ADM_FILE="ADM 9.xlsx")
    assert data_check.inspect(v).sources["adm"].error == "file not found"
    assert any("ADM_FILE not found" in e for e in config.check(v).errors)


def test_the_run_uses_the_chosen_file(exp, monkeypatch, tmp_path):
    """The engine is started with the full path of the file the check read."""
    from edra import runner
    handed = {}

    class Stop(Exception):
        pass

    real = subprocess.Popen

    def popen(cmd, *a, **kw):
        if "edra.engine_entry" not in cmd:                  # git, asked for the version of the code
            return real(cmd, *a, **kw)
        handed.update(config.load(kw["env"]["EDRA_CONFIG"]))   # where the engine would start
        raise Stop
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    with pytest.raises(Stop):
        runner.run(_values(exp, ADM_FILE="outlet flow.xlsx"), log=lambda s: None)
    assert handed["ADM_FILE"] == str(exp / "outlet flow.xlsx")      # chosen by name
    assert handed["MFC_FILE"] == str(exp / "MFC 1 .csv")            # found by its name


# ─────────────────────────────────────────────────────────────────
#  The Data page
# ─────────────────────────────────────────────────────────────────
def _data_page(folder):
    from streamlit.testing.v1 import AppTest
    from test_app_pages import _script
    at = AppTest.from_function(_script, args=("Data",), default_timeout=180)
    at.run()
    at.session_state["cfg"]["EXPERIMENT_FOLDER"] = str(folder)
    if folder != EXAMPLE:
        at.session_state["cfg"]["EC_FOLDER"] = str(EXAMPLE / "EC")
    at.session_state["gen"] += 1
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _box(at, label):
    return next(s for s in at.selectbox if s.label == label)


def _files(at):
    """The Files table of the page."""
    return next(d.value for d in at.dataframe if "Instrument" in d.value.columns)


def test_choose_the_flow_file_on_the_data_page(exp):
    shutil.copyfile(EXAMPLE / "ADM.xlsx", exp / "ADM.xlsx")
    at = _data_page(exp)
    assert any("2 files fit" in w.value for w in at.warning)
    box = _box(at, "Outlet flow (ADM)")
    assert box.options[0] == "Automatic: ADM 2.xlsx" and "outlet flow.xlsx" in box.options
    assert box.options[-1] == "Another file (give its path)"
    box.set_value("outlet flow.xlsx").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["ADM_FILE"] == "outlet flow.xlsx"
    files = _files(at)
    assert files.iloc[0]["File"] == "outlet flow.xlsx" and files.iloc[0]["Notes"] == "chosen by hand"
    assert not any("files fit" in w.value for w in at.warning)
    assert any("1 chosen by hand" in e.label for e in at.expander)
    # back to automatic
    _box(at, "Outlet flow (ADM)").set_value("(automatic)").run()
    assert at.session_state["cfg"]["ADM_FILE"] is None
    assert _files(at).iloc[0]["File"] == "ADM 2.xlsx"


def test_a_path_typed_for_another_file(exp, tmp_path):
    elsewhere = tmp_path / "other place" / "flow of that day.xlsx"
    elsewhere.parent.mkdir()
    shutil.copyfile(EXAMPLE / "ADM.xlsx", elsewhere)
    at = _data_page(exp)
    _box(at, "Outlet flow (ADM)").set_value("(another file)").run()
    box = next(t for t in at.text_input if t.label == "Path of the file for Outlet flow (ADM)")
    box.set_value(f'"{elsewhere}"').run()                      # pasted with quotes, as Windows copies a path
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["ADM_FILE"] == str(elsewhere)
    assert _files(at).iloc[0]["File"] == "flow of that day.xlsx"
    next(t for t in at.text_input if t.label.startswith("Path of the file")).set_value(str(tmp_path / "gone.xlsx")).run()
    assert any("this file does not exist" in w.value for w in at.warning)


def test_file_choices_do_not_follow_to_another_experiment(exp):
    at = _data_page(exp)
    _box(at, "Outlet flow (ADM)").set_value("outlet flow.xlsx").run()
    assert at.session_state["cfg"]["ADM_FILE"] == "outlet flow.xlsx"
    next(t for t in at.text_input if t.label == "Experiment folder").set_value(str(EXAMPLE)).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["ADM_FILE"] is None
    assert at.session_state["cfg"]["EC_FOLDER"] is None       # nor does a folder given for the first one
    assert _files(at).iloc[0]["File"] == "ADM.xlsx"


def test_a_file_added_while_the_app_is_open_is_seen(exp):
    """The check is repeated when the folder's content changes, without 'Check again'."""
    (exp / "ADM 2.xlsx").rename(exp / "flow.xlsx")             # no name the app recognises
    at = _data_page(exp)
    assert _files(at).iloc[0]["File"] == "not found"
    (exp / "flow.xlsx").rename(exp / "ADM run 2.xlsx")
    at.run()
    assert _files(at).iloc[0]["File"] == "ADM run 2.xlsx"


# ─────────────────────────────────────────────────────────────────
#  The Browse dialog
# ─────────────────────────────────────────────────────────────────
class _Done:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _picker(monkeypatch, methods, answers):
    """pick_path with the given methods; `answers` maps the program started to what it returns."""
    from edra.ui import common as C
    calls = []

    def run(cmd, **kw):
        prog = "tk" if cmd[0] == sys.executable else cmd[0]
        calls.append((prog, cmd, kw.get("env")))
        a = answers[prog]
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(C, "_dialog_methods", lambda: list(methods))
    monkeypatch.setattr(subprocess, "run", run)
    return C, calls


def test_dialog_answer_is_returned(monkeypatch, tmp_path):
    C, calls = _picker(monkeypatch, ["tk"], {"tk": _Done(0, "PICKED:" + json.dumps("C:/Data/260707 B/é"))})
    got, why = C.pick_path("folder", str(tmp_path))
    assert got == os.path.normpath("C:/Data/260707 B/é") and why is None
    cmd = calls[0][1]
    assert cmd[3:6] == ["folder", str(tmp_path), "Choose the experiment folder"]
    compile(cmd[2], "dialog", "exec")                          # the code handed to the other process is valid


def test_cancel_is_not_an_error_and_tries_nothing_else(monkeypatch):
    C, calls = _picker(monkeypatch, ["tk", "powershell"], {"tk": _Done(0, 'PICKED:""')})
    assert C.pick_path("folder") == (None, None)
    assert [c[0] for c in calls] == ["tk"]


def test_second_method_when_the_first_cannot_open_a_dialog(monkeypatch, tmp_path):
    """tkinter broken (as in some Windows environments): the Windows Forms dialog is used."""
    picked = "C:\\Data\\Ærø\\ADM 2.xlsx"
    C, calls = _picker(monkeypatch, ["tk", "powershell"], {
        "tk": _Done(1, "", "Traceback ...\n_tkinter.TclError: Can't find a usable init.tcl"),
        "powershell": _Done(0, "PICKED:" + base64.b64encode(picked.encode("utf-8")).decode())})
    got, why = C.pick_path("file", str(tmp_path), "Choose the file: Outlet flow (ADM)", (".xlsx", ".csv"))
    assert got == os.path.normpath(picked) and why is None
    prog, cmd, env = calls[1]
    assert prog == "powershell" and "-EncodedCommand" in cmd
    script = base64.b64decode(cmd[-1]).decode("utf-16-le")
    assert "OpenFileDialog" in script and "FolderBrowserDialog" in script and '"' not in script
    assert env["CO2APP_PICK_KIND"] == "file" and env["CO2APP_PICK_START"] == str(tmp_path)
    assert env["CO2APP_PICK_FILTER"] == "Data files (*.xlsx;*.csv)|*.xlsx;*.csv|All files (*.*)|*.*"


def test_reason_is_returned_when_no_dialog_can_be_opened(monkeypatch):
    C, _ = _picker(monkeypatch, ["tk", "powershell"], {
        "tk": _Done(1, "", "_tkinter.TclError: Can't find a usable init.tcl"),
        "powershell": FileNotFoundError("powershell not found")})
    got, why = C.pick_path("folder")
    assert got is None
    assert "tkinter: _tkinter.TclError: Can't find a usable init.tcl" in why and "PowerShell: powershell not found" in why
    C, _ = _picker(monkeypatch, ["tk"], {"tk": subprocess.TimeoutExpired("x", 1)})
    assert "hidden behind another window" in C.pick_path("folder")[1]
    C, _ = _picker(monkeypatch, [], {})
    assert C.pick_path("folder") == (None, "this computer shows no desktop to the app")


def test_browse_on_the_data_page(exp, monkeypatch):
    """Browse opens the chosen folder; when no dialog can be opened the page says why."""
    from edra.ui import common as C
    monkeypatch.setattr(C, "can_browse", lambda: True)
    monkeypatch.setattr(C, "pick_path", lambda *a, **k: (None, "tkinter: no init.tcl; PowerShell: blocked"))
    at = _data_page(EXAMPLE)
    next(b for b in at.button if b.label == "Browse…").click().run()
    assert not at.exception, [e.value for e in at.exception]
    err = [e.value for e in at.error]
    assert any("could not be opened" in e and "PowerShell: blocked" in e and "paste the path" in e for e in err)
    monkeypatch.setattr(C, "pick_path", lambda *a, **k: (str(exp), None))
    next(b for b in at.button if b.label == "Browse…").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["EXPERIMENT_FOLDER"] == str(exp)
    assert _files(at).iloc[0]["File"] == "ADM 2.xlsx"
    # a file for one instrument
    seen = {}

    def pick(kind, start=None, title=None, extensions=()):
        seen.update(kind=kind, start=start, title=title, extensions=tuple(extensions))
        return str(exp / "outlet flow.xlsx"), None
    monkeypatch.setattr(C, "pick_path", pick)
    _box(at, "Mass flow controller (MFC)")                    # the chooser is there for every instrument
    _box(at, "Outlet flow (ADM)").set_value("(another file)").run()
    next(b for b in at.button if b.label == "Browse…" and "adm" in str(b.key)).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert seen == dict(kind="file", start=str(exp), title="Choose the file: Outlet flow (ADM)",
                        extensions=(".xlsx", ".xlsm", ".xls", ".csv"))
    assert at.session_state["cfg"]["ADM_FILE"] == "outlet flow.xlsx"      # in the folder: kept by its name
    assert _box(at, "Outlet flow (ADM)").value == "outlet flow.xlsx"
    assert _files(at).iloc[0]["File"] == "outlet flow.xlsx"
