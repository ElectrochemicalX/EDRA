"""Half-cell route: detection, settings hand-over and the live-formula workbook."""
import shutil
import subprocess
import sys
import types

import pandas as pd
import pytest

from edra import config, runner
from conftest import ROOT

HC = ROOT / "Example Data" / "Potential controlled"
sys.path.insert(0, str(ROOT / "engine"))


def test_halfcell_detected_and_full_cell_not():
    """The cell follows from the procedure: held at potentials (or only swept) against a
    reference is a half-cell; a load set by current is a full cell."""
    import ec_procedure as EP
    hc = sorted(str(p) for p in (HC / "EC").glob("*.mpt"))
    full = sorted(str(p) for p in (ROOT / "Example Data" / "Current controlled" / "EC").glob("*.mpt"))
    assert EP.read(hc).cell_type()[0] == "half"
    assert EP.read(full).cell_type()[0] == "full"


def test_lsv_recognised_from_header_when_renamed():
    import edra_analysis as ca
    lsv = next((HC / "EC").glob("*LSV*Water Bath.mpt"))
    assert ca.classify_mpt_role(str(lsv))[0] == "LSV"


def test_nearest_value_is_resolution_independent():
    """pandas 3 keeps us/s resolution; the lookup must still pick the nearest."""
    import edra_analysis as ca
    for unit in ("s", "ms", "us", "ns"):
        df = pd.DataFrame({"t": pd.to_datetime(["2026-01-01 00:00:00", "2026-01-01 00:01:00",
                                                "2026-01-01 00:10:00"]).as_unit(unit),
                           "v": [1, 2, 3]})
        assert ca.nearest_value(pd.Timestamp("2026-01-01 00:00:50"), df, "t", "v") == 2, unit


def test_workbook_settings_follow_the_app():
    import populate_halfcell as ph
    S = types.SimpleNamespace(**config.to_engine(config.load(
        ROOT / "config" / "presets" / "example_potential_controlled.yaml")))
    w = ph.workbook_settings(S)
    assert w["s_Area"] == 4.0 and w["s_pH"] == 8.4
    assert w["s_RefElec"] == "Ag/AgCl (3 M KCl)"
    assert w["s_ADMmode"] == "median" and w["s_ADMhw"] == 10.0
    assert w["s_RuMode"] == "nearest" and w["s_RuFixed"] is None


@pytest.mark.slow
def test_halfcell_run_and_workbook_agree(tmp_path):
    """Full half-cell run; when LibreOffice is installed, the workbook is
    recalculated and its FE must match the Python FE table."""
    v = config.load(ROOT / "config" / "presets" / "example_potential_controlled.yaml")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner.run(v, log=lambda s: None, run_dir=run_dir)
    wbk = next((run_dir / "workbooks").glob("*_HalfCell.xlsx"))
    fe = pd.read_csv(run_dir / "figures" / "102_FE_per_level.csv")
    assert wbk.is_file() and len(fe) == 4 and (fe["control"] == "potential").all()
    # nothing skipped or failed (on Windows this caught a text file written as cp1252)
    import json
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["degraded"] == [], info["degraded"]
    assert (run_dir / "figures" / "604_EIS_DRT_ECM_table.txt").is_file()
    assert not [p.name for p in (run_dir / "figures").iterdir() if p.name.startswith("H")]   # one set of names
    # The main figures only are drawn; the plotted data of every figure, the
    # extras included, are kept.
    import figure_guide as FG
    drawn = {p.stem for p in (run_dir / "figures").glob("*.png")}
    kept = {p.stem for p in (run_dir / "figures" / "figure_data").glob("*.csv")} - {"00_figure_index"}
    assert drawn and not [n for n in drawn if FG.is_extra(n)]
    assert drawn <= kept and [n for n in kept - drawn if FG.is_extra(n)]
    assert {"403_LSV", "102_FE_vs_potential", "401_chronoamperograms", "601_ECM_fit_selected"} <= drawn
    soffice = shutil.which("soffice")
    if not soffice:
        pytest.skip("LibreOffice not installed: workbook formulas not recalculated")
    out = tmp_path / "calc"
    subprocess.run([soffice, "--headless", "--calc", "--convert-to", "xlsx", "--outdir",
                    str(out), str(wbk)], check=True, capture_output=True, timeout=900)
    import openpyxl
    ws = openpyxl.load_workbook(out / wbk.name, data_only=True, read_only=True)["GC"]
    rows = [r for r in ws.iter_rows(min_row=7, max_row=600, max_col=18, values_only=True) if r[0]]
    x = pd.DataFrame({"datetime": [r[0] for r in rows], "FE_CO_xlsx": [r[17] for r in rows]})
    py = pd.read_csv(run_dir / "figures" / "101_FE_calculation.csv", parse_dates=["datetime"])
    m = x.merge(py, on="datetime")
    m = m[m.FE_CO.notna() & pd.to_numeric(m.FE_CO_xlsx, errors="coerce").notna()]
    rel = (pd.to_numeric(m.FE_CO_xlsx) - m.FE_CO).abs() / m.FE_CO * 100
    assert len(m) >= 20
    # the workbook averages |I| over ±30 s, Python takes the nearest sample
    assert rel.median() < 0.5 and rel.max() < 5, rel.describe()
