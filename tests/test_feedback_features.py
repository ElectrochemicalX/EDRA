"""Potentiostat files as CSV, the data of a figure as Excel, reset to defaults, problem report."""
import io
import json
import shutil
import sys
import zipfile
from datetime import datetime
from urllib.parse import parse_qs, unquote, urlsplit

import openpyxl
import pandas as pd
import pytest

from edra import config, figure_export, problem_report
from conftest import ROOT

EXAMPLE = ROOT / "Example Data" / "Current controlled"
EC = EXAMPLE / "EC"
sys.path.insert(0, str(ROOT / "engine"))
import mpt_export  # noqa: E402


# ─────────────────────────────────────────────────────────────────
#  EC-Lab .mpt -> CSV
# ─────────────────────────────────────────────────────────────────
def test_mpt_table_is_written_unchanged_with_a_clock(tmp_path):
    import edra_analysis as ca
    src = EC / "260707-B-2-R0_02_CVA_C01.mpt"
    r = mpt_export.convert(src, tmp_path)
    assert r["csv"] == tmp_path / "260707-B-2-R0_02_CVA_C01.csv" and r["technique"] == "Cyclic Voltammetry Advanced"
    assert r["csv"].read_bytes()[:3] == b"\xef\xbb\xbf"             # Excel reads the µ of "Cs/µF" only with this mark
    got = pd.read_csv(r["csv"])
    ref = ca.mpt_load(str(src), ca.mpt_start_time(str(src)))         # what the analysis itself reads
    assert len(got) == len(ref) == r["rows"]
    assert list(got.columns)[0] == mpt_export.DATETIME_COLUMN and r["datetime"]
    for col in ("time/s", "Ewe/V", "<I>/mA", "cycle number"):
        assert (got[col].to_numpy() == ref[col].to_numpy()).all(), col
    first = datetime.strptime(got[mpt_export.DATETIME_COLUMN].iloc[0], "%Y-%m-%d %H:%M:%S.%f")
    assert abs((first - r["start"]).total_seconds() - got["time/s"].iloc[0]) < 0.002
    head = r["header"].read_text(encoding="utf-8")
    assert head.startswith("EC-Lab ASCII FILE") and "Acquisition started on" in head and "time/s" not in head


def test_main_columns_only_and_no_clock(tmp_path):
    r = mpt_export.convert(EC / "260707-B-2-R0_01_PEIS_C01.mpt", tmp_path, columns="main", add_datetime=False,
                           keep_header=False)
    assert r["columns"] == ["freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "|Z|/Ohm", "Phase(Z)/deg", "time/s", "<Ewe>/V",
                            "<I>/mA", "cycle number", "Ns", "(Q-Qo)/mA.h"]
    assert list(pd.read_csv(r["csv"]).columns) == r["columns"]
    assert r["header"] is None and not r["datetime"] and not list(tmp_path.glob("*_header.txt"))


def _mpt(path, rows, columns=("time/s", "Ewe/V", "I/mA"), start="07/07/2026 12:40:02.821"):
    head = ["EC-Lab ASCII FILE", "Nb header lines : 6", "", "Chronopotentiometry", f"Acquisition started on : {start}",
            "\t".join(columns) + "\t"]
    # bytes, so that the line ends are those of EC-Lab on every system
    path.write_bytes(("\r\n".join(head + ["\t".join(r) + "\t" for r in rows]) + "\r\n").encode("latin1"))
    return path


def test_decimal_commas_become_points(tmp_path):
    src = _mpt(tmp_path / "comma.mpt", [("0,5", "-1,25E+000", "3"), ("1,5", "-1,30E+000", "4")])
    r = mpt_export.convert(src, tmp_path / "out")
    got = pd.read_csv(r["csv"])
    assert got["time/s"].tolist() == [0.5, 1.5] and got["Ewe/V"].tolist() == [-1.25, -1.30] and got["I/mA"].tolist() == [3, 4]
    assert got[mpt_export.DATETIME_COLUMN].tolist() == ["2026-07-07 12:40:03.321", "2026-07-07 12:40:04.321"]


def test_files_without_what_is_needed(tmp_path):
    # no time column, or no start time: the table is written, without the clock column
    r = mpt_export.convert(_mpt(tmp_path / "a.mpt", [("1", "2")], columns=("freq/Hz", "Re(Z)/Ohm")), tmp_path / "o")
    assert not r["datetime"] and r["columns"] == ["freq/Hz", "Re(Z)/Ohm"]
    # none of the main columns: all are kept
    r = mpt_export.convert(_mpt(tmp_path / "b.mpt", [("1", "2")], columns=("x", "y")), tmp_path / "o", columns="main")
    assert r["columns"] == ["x", "y"]
    # a table saved without its settings block
    bare = tmp_path / "bare.mpt"
    bare.write_bytes(b"time/s\tEwe/V\r\n0.0\t1.0\r\n1.0\t1.1\r\n")
    r = mpt_export.convert(bare, tmp_path / "o")
    assert r["rows"] == 2 and r["header"] is None and r["columns"] == ["time/s", "Ewe/V"]
    # something else: said plainly, and the other files of a batch are still converted
    other = tmp_path / "notes.mpt"
    other.write_bytes(b"just some words\r\n")
    with pytest.raises(mpt_export.NotAnMptFile):
        mpt_export.convert(other, tmp_path / "o")
    seen = []
    res = mpt_export.convert_many([other, bare], tmp_path / "o2", progress=lambda i, n, name: seen.append((i, n, name)))
    assert "does not look like an EC-Lab text file" in res[0]["error"] and res[1]["rows"] == 2
    assert seen == [(0, 2, "notes.mpt"), (1, 2, "bare.mpt")]


def test_command_line_tool(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "tools"))
    import mpt_to_csv
    src = tmp_path / "exp" / "EC"
    src.mkdir(parents=True)
    for name in ("260707-B-2-R0_04_OCV_C01.mpt", "260707-B-2-R0_09_OCV_C01.mpt"):
        shutil.copyfile(EC / name, src / name)
    assert mpt_to_csv.main([str(src), "--main"]) == 0
    out = src / "EC_csv"
    assert sorted(p.name for p in out.glob("*.csv")) == ["260707-B-2-R0_04_OCV_C01.csv", "260707-B-2-R0_09_OCV_C01.csv"]
    assert "2 file(s) written to" in capsys.readouterr().out
    assert mpt_to_csv.main([str(tmp_path / "nothing here")]) == 1


@pytest.fixture
def small_exp(tmp_path):
    """An experiment folder with two short EC-Lab files."""
    d = tmp_path / "260707 short"
    (d / "EC").mkdir(parents=True)
    for name in ("260707-B-2-R0_04_OCV_C01.mpt", "260707-B-2-R0_09_OCV_C01.mpt"):
        shutil.copyfile(EC / name, d / "EC" / name)
    return d


def _page(page, folder=None, **cfg):
    from streamlit.testing.v1 import AppTest
    from test_app_pages import _script
    at = AppTest.from_function(_script, args=(page,), default_timeout=180)
    at.run()
    if folder is not None:
        at.session_state["cfg"]["EXPERIMENT_FOLDER"] = str(folder)
    for k, v in cfg.items():
        at.session_state["cfg"][k] = v
    at.session_state["gen"] += 1
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_potentiostat_files_as_csv_on_the_data_page(small_exp):
    at = _page("Data", small_exp)
    assert any("Potentiostat files as CSV" in e.label for e in at.expander)
    files = next(m for m in at.multiselect if m.label == "Files")
    assert len(files.value) == 2
    next(r for r in at.radio if r.label == "Columns").set_value("main").run()
    next(b for b in at.button if b.label == "Convert to CSV").click().run()
    assert not at.exception, [e.value for e in at.exception]
    out = small_exp / "EC_csv"
    assert sorted(p.name for p in out.iterdir()) == [
        "260707-B-2-R0_04_OCV_C01.csv", "260707-B-2-R0_04_OCV_C01_header.txt",
        "260707-B-2-R0_09_OCV_C01.csv", "260707-B-2-R0_09_OCV_C01_header.txt"]
    assert list(pd.read_csv(out / "260707-B-2-R0_04_OCV_C01.csv").columns)[:2] == [mpt_export.DATETIME_COLUMN, "time/s"]
    assert any("2 file(s) written to" in s.value and "EC_csv" in s.value for s in at.success)
    table = next(d.value for d in at.dataframe if "CSV file" in d.value.columns)
    assert table["Technique"].tolist() == ["Open Circuit Voltage"] * 2 and (table["Rows"] > 100).all()
    assert any("one zip" in d.proto.label for d in at.get("download_button"))
    # the new folder is not mistaken for data
    assert next(d.value for d in at.dataframe if "Instrument" in d.value.columns).iloc[0]["File"] == "not found"


def test_csv_goes_to_the_results_folder_when_the_experiment_cannot_be_written(small_exp, monkeypatch, tmp_path):
    from pathlib import Path
    from edra import runner
    from edra.ui import workflow
    real = Path.mkdir

    def mkdir(self, *a, **k):
        if self.name == workflow.CSV_FOLDER and self.parent == small_exp:
            raise PermissionError("read-only")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    assert workflow.csv_folder(small_exp) == tmp_path / "results" / "260707 short" / "EC_csv"
    monkeypatch.undo()
    assert workflow.csv_folder(small_exp) == small_exp / "EC_csv"
    data = workflow.zip_of([str(EC / "260707-B-2-R0_09_OCV_C01.mpt"), str(tmp_path / "gone.csv")])
    assert zipfile.ZipFile(io.BytesIO(data)).namelist() == ["260707-B-2-R0_09_OCV_C01.mpt"]


# ─────────────────────────────────────────────────────────────────
#  The numbers of a figure as Excel
# ─────────────────────────────────────────────────────────────────
COLS = ["axes", "series", "kind", "label", "color", "linestyle", "marker", "linewidth", "x", "y", "value"]


@pytest.fixture
def captured(tmp_path):
    """figures/demo.png with its plotted data: two stacked panels sharing x, a colour map and its colour bar."""
    figs = tmp_path / "run" / "figures"
    cap = figs / "figure_data"
    cap.mkdir(parents=True)
    rows = []

    def add(axes, series, kind, label, xs, ys, values=None):
        for i, (x, y) in enumerate(zip(xs, ys)):
            rows.append([axes, series, kind, label, "#000000", "-", "None", 1.0, x, y,
                         values[i] if values else None])
    add(0, "line0", "line", "FE$_{CO}$", [0, 1, 2], [90.0, 91.5, 60.0])
    add(0, "line1", "line", "FE$_{H_2}$", [0, 1, 2, 3], [5.0, 4.0, 30.0, 31.0])
    for k, x in enumerate([0, 1, 2]):                                   # error bars: a line of two points each
        add(0, f"line{2 + k}", "line", "_child", [x, x], [88.0 + k, 92.0 + k])
    add(0, "patch0", "polygon", "FE unaccounted", [0, 1, 1, 0], [95, 95, 100, 100])
    add(0, "patch1", "polygon", "_nolegend_", [1, 2, 2, 1], [0, 0, 100, 100])   # a grey band: decoration
    add(0, "text0", "text", "transition 1", [1.5], [50])
    for k, x in enumerate([0.5, 1.5, 2.5]):                             # a dot drawn for each GC injection
        add(0, f"scatter{k}", "scatter", "", [x], [70.0 + k])
    add(1, "line0", "line", "", [0, 1, 2], [-3.0, -3.1, -3.05])          # one curve, no legend
    add(1, "bar0", "bar", "counts", [0, 1], [4, 7])
    add(2, "mesh0", "mesh", "", [0, 1, 0, 1, 0, 1], [10, 10, 100, 100, 1000, 1000], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    add(3, "mesh0", "mesh", "", [0, 0], [0, 1], [0.1, 0.6])               # the colour bar
    pd.DataFrame(rows, columns=COLS).to_csv(cap / "demo.csv", index=False)
    idx = pd.DataFrame([
        dict(figure="demo", axes=0, is_colorbar=False, title="(a) Faradaic efficiency: gas/products", xlabel="",
             ylabel="FE (%)"),
        dict(figure="demo", axes=1, is_colorbar=False, title="", xlabel="time  (h)", ylabel="$E_{cell}$\n(V)"),
        dict(figure="demo", axes=2, is_colorbar=False, title="DRT map", xlabel="time  (h)", ylabel="f (Hz)"),
        dict(figure="demo", axes=3, is_colorbar=True, title="", xlabel="", ylabel="gamma"),
        dict(figure="other", axes=0, is_colorbar=False, title="not this one", xlabel="q", ylabel="r")])
    idx.to_csv(cap / "00_figure_index.csv", index=False)
    pd.DataFrame([[0, "text0", "text", "FE CO 92 %", "", "", "", "", 0.1, 0.9, None],
                  [0, "text1", "text", "FE H2 5 %", "", "", "", "", 0.1, 0.8, None]],
                 columns=COLS).to_csv(cap / "table.csv", index=False)
    from PIL import Image
    Image.new("RGB", (300, 200), "white").save(figs / "demo.png")
    return figs


def _sheets(data):
    wb = openpyxl.load_workbook(io.BytesIO(data))
    return {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}


def test_figure_data_as_a_workbook(captured):
    s = _sheets(figure_export.workbook(captured / "figure_data" / "demo.csv"))
    assert list(s) == ["About", "1 (a) Faradaic efficiency gas p", "2 Ecell (V)", "3 map DRT map"]   # no colour bar
    a = s["1 (a) Faradaic efficiency gas p"]
    # row 1: what the column holds; row 2: which curve. The stacked panel takes the x label of the lowest one.
    assert a[0][:8] == ["time (h)", "FE (%)"] * 4
    assert a[1][:8] == ["FECO", "FECO", "FEH2", "FEH2"] + ["outline of the area: FE unaccounted"] * 2 \
        + ["points without a legend entry"] * 2
    assert [r[:4] for r in a[2:6]] == [[0, 90, 0, 5], [1, 91.5, 1, 4], [2, 60, 2, 30], [None, None, 3, 31]]
    # the three dots drawn one at a time: one curve, not three
    assert [r[6:8] for r in a[2:6]] == [[0.5, 70], [1.5, 71], [2.5, 72], [None, None]]
    # the three error bars: together at the right, one per row with both ends, not three more curves
    assert a[0][8:13] == [None, "time (h)", "FE (%)", "time (h)", "FE (%)"]
    assert "error bars" in a[1][9] and a[1][11] == "the other end"
    assert [r[9:13] for r in a[2:5]] == [[0, 88, 0, 92], [1, 89, 1, 93], [2, 90, 2, 94]]
    assert len(a[0]) == 13                                           # the grey band and the note are left out
    b = s["2 Ecell (V)"]
    assert b[0] == ["time (h)", "Ecell (V)"] * 2 and b[1] == ["curve 1", "curve 1", "bars: counts", "bars: counts"]
    m = s["3 map DRT map"]
    assert m[0] == ["f (Hz) ↓   time (h) →", 0, 1]
    assert m[1:] == [[10, 0.1, 0.2], [100, 0.3, 0.4], [1000, 0.5, 0.6]]
    about = [r[0] for r in s["About"] if r[0]]
    assert about[0] == "The numbers plotted in the figure demo" and any("Long Names = row 1" in t for t in about)
    listed = [r for r in s["About"] if r[0] in s]
    assert [r[4] for r in listed] == ["4 curve(s), 3 short line(s)", "2 curve(s)", "colour map, 3 × 2"]


def test_a_figure_that_is_only_text(captured):
    s = _sheets(figure_export.workbook(captured / "figure_data" / "table.csv"))
    assert list(s) == ["About", "Text"]
    assert s["Text"] == [["panel", "x", "y", "text"], [1, 0.1, 0.9, "FE CO 92 %"], [1, 0.1, 0.8, "FE H2 5 %"]]


def test_long_curves_are_thinned_and_said_so(captured, monkeypatch):
    monkeypatch.setattr(figure_export, "MAX_ROWS", 2)
    s = _sheets(figure_export.workbook(captured / "figure_data" / "demo.csv"))
    assert [r[2:4] for r in s["1 (a) Faradaic efficiency gas p"][2:4]] == [[0, 5], [2, 30]]     # every 2nd of 4
    assert any("every 2th point" in str(r[0]) for r in s["About"])


def _figure_window(path):
    import streamlit as st
    from edra.ui import analyse, common
    common.init()
    analyse.show_figure(path)


def test_figure_window_offers_the_data(captured):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_figure_window, args=(str(captured / "demo.png"),), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [d.proto.label for d in at.get("download_button")]
    assert labels[0] == "Download PNG" and any("Data as Excel" in t for t in labels) and any("Data as CSV" in t for t in labels)
    assert any(b.label.startswith("Redraw in Explore") for b in at.button)
    (captured / "figure_data" / "demo.csv").unlink()                  # a run made without the figure data
    at = AppTest.from_function(_figure_window, args=(str(captured / "demo.png"),), default_timeout=120).run()
    assert [d.proto.label for d in at.get("download_button")] == ["Download PNG"]
    assert any("were not saved with this run" in c.value for c in at.caption)


# ─────────────────────────────────────────────────────────────────
#  Reset to defaults
# ─────────────────────────────────────────────────────────────────
def test_reset_on_the_settings_page_keeps_the_experiment():
    d = config.load()
    at = _page("Settings")
    reset = next(b for b in at.button if b.label == "Reset to the defaults")
    assert reset.disabled                                             # nothing to reset yet
    at = _page("Settings", EXAMPLE, ELECTRODE_AREA_CM2=1.23, TEMPERATURE_C=60, ADM_FILE="ADM.xlsx",
               OSC_FFMPEG_PATH="C:/tools/ffmpeg.exe")
    reset = next(b for b in at.button if b.label == "Reset to the defaults")
    assert not reset.disabled
    assert any("2 option(s) differ from the defaults now: ELECTRODE_AREA_CM2, TEMPERATURE_C" in c.value
               for c in at.caption)
    reset.click().run()
    assert not at.exception, [e.value for e in at.exception]
    cfg = at.session_state["cfg"]
    assert cfg["ELECTRODE_AREA_CM2"] == d["ELECTRODE_AREA_CM2"] and cfg["TEMPERATURE_C"] == d["TEMPERATURE_C"]
    assert cfg["EXPERIMENT_FOLDER"] == str(EXAMPLE) and cfg["ADM_FILE"] == "ADM.xlsx"      # which experiment: kept
    assert cfg["OSC_FFMPEG_PATH"] == "C:/tools/ffmpeg.exe"                                 # this computer: kept
    assert any("0 changed" in c.value for c in at.sidebar.caption)
    assert at.session_state["source"] == "default settings"
    assert next(b for b in at.button if b.label == "Reset to the defaults").disabled
    # the same reset from the sidebar
    at.session_state["cfg"]["ELECTRODE_AREA_CM2"] = 7.0
    at.run()
    next(b for b in at.sidebar.button if b.label == "Reset to defaults").click().run()
    assert at.session_state["cfg"]["ELECTRODE_AREA_CM2"] == d["ELECTRODE_AREA_CM2"]
    assert at.session_state["cfg"]["ADM_FILE"] == "ADM.xlsx"


def test_a_changed_option_shows_at_once():
    """The count in the sidebar, the mark on the option and Reset are drawn before the option
    itself; they must not lag one click behind it."""
    at = _page("Settings", EXAMPLE)
    area = next(n for n in at.number_input if n.label.startswith("Electrode area"))
    area.set_value(1.23).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["ELECTRODE_AREA_CM2"] == 1.23
    assert any("1 changed" in c.value for c in at.sidebar.caption)
    assert any(n.label.startswith("Electrode area") and n.label.endswith("•") for n in at.number_input)
    reset = next(b for b in at.button if b.label == "Reset to the defaults")
    assert not reset.disabled
    reset.click().run()
    assert at.session_state["cfg"]["ELECTRODE_AREA_CM2"] == config.load()["ELECTRODE_AREA_CM2"]
    assert any("0 changed" in c.value for c in at.sidebar.caption)
    assert at.session_state["cfg"]["EXPERIMENT_FOLDER"] == str(EXAMPLE)


# ─────────────────────────────────────────────────────────────────
#  Report a problem
# ─────────────────────────────────────────────────────────────────
def test_who_gets_the_reports(tmp_path, monkeypatch):
    f = tmp_path / "app.yaml"
    monkeypatch.setattr(problem_report, "APP_FILE", f)
    assert problem_report.support() == {"email": "", "name": ""}                  # no file
    f.write_text("support_email:\nsupport_name:\n", encoding="utf-8")
    assert problem_report.support() == {"email": "", "name": ""}                  # as shipped
    f.write_text("support_email: someone@lab.example.org\nsupport_name: Sam Example\n", encoding="utf-8")
    assert problem_report.support() == {"email": "someone@lab.example.org", "name": "Sam Example"}
    f.write_text("support_email: not an address\n", encoding="utf-8")
    assert problem_report.support()["email"] == ""
    f.write_text(": : not yaml : [", encoding="utf-8")
    assert problem_report.support() == {"email": "", "name": ""}
    monkeypatch.undo()                                                           # the file that comes with the app
    assert problem_report.support() == {"email": "", "name": ""}                  # no personal address is published


def test_where_the_app_lives(tmp_path, monkeypatch):
    f = tmp_path / "app.yaml"
    monkeypatch.setattr(problem_report, "APP_FILE", f)
    assert problem_report.repository() == ""                                     # no file
    for given, read in (("https://github.com/some-lab/EDRA", "https://github.com/some-lab/EDRA"),
                        ("https://github.com/some-lab/EDRA/", "https://github.com/some-lab/EDRA"),
                        ("https://github.com/some-lab/EDRA.git", "https://github.com/some-lab/EDRA"),
                        ("", ""), ("github.com/some-lab/EDRA", ""), ("http://github.com/some-lab/EDRA", ""),
                        ("https://github.com/some-lab", ""), ("https://github.com/a/b/issues?x=<script>", "")):
        f.write_text(f"repository: {given}\n", encoding="utf-8")
        assert problem_report.repository() == read, given
    monkeypatch.undo()                                                           # the file that comes with the app
    assert problem_report.repository() in ("",) or problem_report.repository().startswith("https://github.com/")


def test_the_home_folder_is_not_in_a_report(tmp_path, monkeypatch):
    """A report is usually posted in public; the home folder carries the name of the account."""
    home = tmp_path / "Users" / "Jane Doe"
    monkeypatch.setattr(problem_report.Path, "home", classmethod(lambda cls: home))
    h = str(home)
    said = problem_report.private(f"folder: {h}/Documents/exp 1\nother: {h}ring/x\nquoted: \"{h}\"\nlast: {h}")
    assert said == f"folder: ~/Documents/exp 1\nother: {h}ring/x\nquoted: \"~\"\nlast: ~"
    # as Windows writes it: backslashes, doubled in JSON, forward slashes, any case
    monkeypatch.setattr(problem_report, "_home_forms",
                        lambda: sorted({r"C:\Users\Jane Doe", "C:/Users/Jane Doe", r"C:\\Users\\Jane Doe"}, key=len, reverse=True))
    said = problem_report.private('a: C:\\Users\\Jane Doe\\OneDrive - Uni\\exp\nb: "C:\\\\Users\\\\Jane Doe\\\\x"\n'
                                  'c: c:/users/jane doe/y\nd: D:\\Data\\Jane\\z')
    assert said == 'a: ~\\OneDrive - Uni\\exp\nb: "~\\\\x"\nc: ~/y\nd: D:\\Data\\Jane\\z'
    monkeypatch.undo()
    monkeypatch.setattr(problem_report.Path, "home", classmethod(lambda cls: home))
    # every file of the report
    run = home / "EDRA" / "results" / "exp" / "2026-12-01_120000"
    run.mkdir(parents=True)
    (run / "log.txt").write_text(f"Experiment folder: {home / 'Documents' / 'exp'}\n", encoding="utf-8")
    (run / "run_info.json").write_text(json.dumps({"inputs": [{"file": str(home / "Documents" / "exp" / "ADM.xlsx")}]}), encoding="utf-8")
    import yaml                                                              # as the app writes it: a long path is broken at a space
    (run / "settings_used.yaml").write_text(yaml.safe_dump({"files": {"EXPERIMENT_FOLDER": str(home / "Documents" / "exp")}}),
                                            encoding="utf-8")
    assert "Jane\n" in (run / "settings_used.yaml").read_text(encoding="utf-8")
    values = {**config.load(), "EXPERIMENT_FOLDER": str(home / "Documents" / "exp")}
    data = problem_report.build(f"It failed for {home / 'Documents' / 'exp'}", values, run, None, "3 · Run")
    z = zipfile.ZipFile(io.BytesIO(data))
    for name in z.namelist():
        text = z.read(name).decode("utf-8")
        assert "Jane Doe" not in text and "~" in text, name
    assert "Jane%20Doe" not in problem_report.issue_link("https://github.com/a/b", f"It failed for {home}/Documents", "f.zip")


def test_report_holds_what_is_needed_and_no_data(tmp_path):
    from edra import data_check
    run = tmp_path / "results" / "exp" / "2026-12-01_120000"
    (run / "figures").mkdir(parents=True)
    (run / "log.txt").write_bytes(("start\n[warn] something odd\n" + "x" * 500_000 + "\nTHE END\n").encode())
    (run / "run_info.json").write_text(json.dumps({"app_version": "1.7.1"}), encoding="utf-8")
    (run / "settings_used.yaml").write_text("cell:\n  ELECTRODE_AREA_CM2: 5.0\n", encoding="utf-8")
    (run / "figures" / "101_FE_calculation.csv").write_text("measured,numbers\n1,2\n", encoding="utf-8")
    values = {**config.load(), "ELECTRODE_AREA_CM2": 1.23}
    rep = data_check.inspect(config.load())
    when = datetime(2026, 12, 2, 9, 30)
    data = problem_report.build("The Run page stopped.\nIt said KeyError 'GEIS'.", values, run, rep, "3 · Run", when)
    names = dict(problem_report.contents(data))
    assert sorted(names) == ["report.txt", "run/log.txt", "run/run_info.json", "run/settings_used.yaml",
                             "settings_changed.yaml"]                              # no figures, no tables
    z = zipfile.ZipFile(io.BytesIO(data))
    text = z.read("report.txt").decode("utf-8")
    from edra import __version__
    for piece in ("It said KeyError 'GEIS'.", f"version: {__version__}", "page open: 3 · Run", "written: 2026-12-02 09:30",
                  "Outlet flow (ADM): ADM.xlsx", "1 option(s) differ from the defaults",
                  problem_report.private(str(run)),      # as written: on Windows the temporary folder is under the home folder
                  "steps that did not run as intended: 1"):
        assert piece in text, piece
    assert "ELECTRODE_AREA_CM2: 1.23" in z.read("settings_changed.yaml").decode("utf-8")
    log = z.read("run/log.txt").decode("utf-8")
    assert log.startswith("[the first ") and log.endswith("THE END\n") and len(log) < 500_000   # the end of a long log
    assert problem_report.file_name(when) == "EDRA_problem_report_2026-12-02_0930.zip"
    # nothing to report on: still a report
    names = dict(problem_report.contents(problem_report.build("", config.load(), None, None)))
    assert sorted(names) == ["report.txt", "settings_changed.yaml"]


def test_email_link():
    words = "Browse does nothing & shows 100% CPU\nSecond line: path C:\\Data\\x"
    url = problem_report.mailto("someone@lab.example.org", words, "EDRA_problem_report_2026-12-02_0930.zip")
    assert url.startswith("mailto:someone@lab.example.org?subject=")              # the @ is left as it is
    q = parse_qs(urlsplit(url).query)
    assert q["subject"] == ["EDRA: Browse does nothing & shows 100% CPU"]
    assert q["body"][0].startswith(words)
    assert "Please attach the report file you saved: EDRA_problem_report_2026-12-02_0930.zip" in q["body"][0]
    assert " " not in url and "\n" not in url and url.count("&") == 1 and url.count("?") == 1   # all else is encoded
    assert len(problem_report.mailto("a@b.org", "x" * 10_000, "f.zip")) < 2100    # short enough for any email program
    assert "subject=EDRA%3A%20problem%20report" in problem_report.mailto("a@b.org", "", "f.zip")


def test_issue_link():
    words = "Browse does nothing & shows 100% CPU\nSecond line: path D:\\Data\\x #3"
    url = problem_report.issue_link("https://github.com/some-lab/EDRA", words, "EDRA_problem_report_2026-12-02_0930.zip")
    assert url.startswith("https://github.com/some-lab/EDRA/issues/new?title=")
    q = parse_qs(urlsplit(url).query)
    assert q["title"] == ["Browse does nothing & shows 100% CPU"]
    assert q["body"][0].startswith(words)
    assert "drag the file you saved (EDRA_problem_report_2026-12-02_0930.zip) into this box" in q["body"][0]
    from edra import __version__
    assert f"EDRA {__version__}" in q["body"][0]
    assert " " not in url and "\n" not in url and "#" not in url and url.count("&") == 1 and url.count("?") == 1
    assert len(problem_report.issue_link("https://github.com/a/b", "x" * 10_000, "f.zip")) < 2100
    assert "title=problem%20report&" in problem_report.issue_link("https://github.com/a/b", "", "f.zip")


def test_report_a_problem_window(monkeypatch):
    def open_window(words=""):
        at = _page("Data", EXAMPLE)
        at.session_state["problem_words"] = words
        next(b for b in at.sidebar.button if b.label == "Report a problem").click().run()
        assert not at.exception, [e.value for e in at.exception]
        return at
    monkeypatch.setattr(problem_report, "support", lambda: {"email": "", "name": ""})
    monkeypatch.setattr(problem_report, "repository", lambda: "")
    at = open_window()
    assert any(t.label == "What happened?" for t in at.text_area)
    assert [d.proto.label for d in at.get("download_button")][-1] == "1 · Save the report file"
    assert not at.get("link_button")                                            # nowhere to send it is configured
    assert any("config/app.yaml" in c.value for c in at.caption)
    assert any("page open: Data" in c.value and "(nothing written)" in c.value for c in at.code)
    # the public copy: a new issue on its GitHub page
    monkeypatch.setattr(problem_report, "repository", lambda: "https://github.com/some-lab/EDRA")
    at = open_window("The timeline is empty.")
    links = [b.proto for b in at.get("link_button")]
    assert [b.label for b in links] == ["2 · Open a new issue on GitHub"]
    assert links[0].url.startswith("https://github.com/some-lab/EDRA/issues/new?title=The%20timeline%20is%20empty.")
    assert any("drag the saved file" in c.value and "read by anyone" in c.value for c in at.caption)
    assert any("The timeline is empty." in c.value for c in at.code)
    # a group with its own address: the issue, or an email
    monkeypatch.setattr(problem_report, "support", lambda: {"email": "someone@lab.example.org", "name": "Sam Example"})
    at = open_window("The timeline is empty.")
    links = [b.proto for b in at.get("link_button")]
    assert [b.label for b in links] == ["2 · Open a new issue on GitHub", "Or email Sam Example"]
    assert links[1].url.startswith("mailto:someone@lab.example.org?subject=EDRA%3A%20The%20timeline%20is%20empty.")
    # an address only
    monkeypatch.setattr(problem_report, "repository", lambda: "")
    at = open_window("The timeline is empty.")
    assert [b.proto.label for b in at.get("link_button")] == ["2 · Open an email to Sam Example"]


# ─────────────────────────────────────────────────────────────────
#  The data check in the app answers for the settings in force
# ─────────────────────────────────────────────────────────────────
def test_data_page_check_knows_the_catalyst_and_the_calibration(tmp_path):
    """The check on the Data page used to get the file locations only, so it took the
    catalyst for Ag whatever was set."""
    exp = tmp_path / "exp cu"
    (exp / "GC").mkdir(parents=True)
    (exp / "EC").mkdir()
    d = config.load()
    slope = {k: float(d[f"GC_SLOPE_{k}"]) for k in ("CO", "H2", "C2H4")}
    (exp / "GC" / "a_001.txt").write_text(
        "[Header]\n\n[Sample Information]\nAcquired\t07/07/2026 10:00:00 AM\n\n"
        "[Compound Results(Ch1)]\n# of IDs\t2\nID#\tName\tR.Time\tArea\tHeight\tConc.\n"
        f"1\tCO\t3.7\t{2 * slope['CO']}\t10\t2.0\n2\tC2H4\t6.5\t{1.2 * slope['C2H4']}\t10\t1.2\n\n"
        "[Compound Results(Ch2)]\n# of IDs\t1\nID#\tName\tR.Time\tArea\tHeight\tConc.\n"
        f"1\tH2\t5.6\t{slope['H2']}\t10\t1.0\n\n[Group Results(Ch1)]\n", encoding="utf-8")
    at = _page("Data", exp)
    assert any("Is the cathode a Cu catalyst?" in w.value and "1.2 % C₂H₄" in w.value for w in at.warning)
    at = _page("Data", exp, CATALYST="Cu")
    assert not any("Cu catalyst?" in w.value for w in at.warning)
    # a C2H4 slope twice as large: half the concentration is quoted
    at = _page("Data", exp, GC_SLOPE_C2H4=2 * slope["C2H4"])
    assert any("0.6 % C₂H₄" in w.value for w in at.warning)
