"""Custom runs: only some parts of the analysis (setting ANALYSE), and
experiments that hold only some of the techniques."""
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import nova_files as NF
from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))
REF = ROOT / "tests" / "reference"


# ─────────────────────────────────────────────────────────────────
#  The setting
# ─────────────────────────────────────────────────────────────────
def test_parts_setting():
    import analysis_parts as AP
    from edra import config
    assert AP.normalise("all") == list(AP.PARTS) == AP.normalise(None) == AP.normalise(["all"])
    assert AP.normalise(["drt", "fe"]) == ["fe", "drt"]            # in the order of the parts
    assert AP.normalise("cv, ocv") == ["ocv", "cv"]
    v = config.load()
    assert v["ANALYSE"] == "all" and config.check(v, check_paths=False).ok
    v["ANALYSE"] = ["fe", "voltge"]
    assert any("voltge" in e for e in config.check(v, check_paths=False).errors)
    v["ANALYSE"] = []
    assert any("no part is chosen" in e for e in config.check(v, check_paths=False).errors)


def test_every_figure_has_a_part():
    """One list of figures for every experiment; each belongs to a part or is always made."""
    import analysis_parts as AP
    import ec_figures as EF
    for level in ({"kind": "current", "word": "current"}, {"kind": "potential", "word": "potential"}):
        names = [n for n, _, _ in EF.figure_names({"level": level}) + EF.gas_figure_names({})]
        assert {AP.of_figure(n) for n in names} == {None, "voltage", "impedance", "cv", "ocv", "fe"}
    assert AP.of_figure("002_experiment_map") is None and AP.of_figure("102_FE_vs_potential") == "fe"
    assert AP.of_figure("401_chronoamperograms") == "voltage" and AP.of_figure("151_FE_stacked_vs_potential") == "fe"
    assert [AP.of_figure(n) for n in ("201_carbon_balance", "302_pH_vs_time", "301_MFC_pressure_vs_time", "803_DLC_CV_trend")] \
        == ["carbon", "anolyte", "anolyte", "cv"]


# ─────────────────────────────────────────────────────────────────
#  Experiments that hold only some techniques (NOVA files)
# ─────────────────────────────────────────────────────────────────
@pytest.fixture()
def full(tmp_path):
    folder = tmp_path / "full"
    info = NF.make(folder / "Electrochemical", loops=3)
    return folder, info


def _only(full_folder, tmp_path, name, patterns):
    """A copy of the experiment that keeps only some NOVA files (with their times)."""
    dst = tmp_path / name / "Electrochemical"
    dst.mkdir(parents=True)
    for pat in list(patterns) + ["time.txt"]:
        for p in sorted((full_folder / "Electrochemical").glob(pat)):
            shutil.copy2(p, dst / p.name)
    return dst.parent


def _convert(folder):
    import nova_import as NV
    return NV.convert(folder / "Electrochemical", NV.default_options(), name=folder.name)


def _analyse(conv, log=None, files=None, **kw):
    """The one analysis, on the electrochemistry alone."""
    import edra_analysis as ca
    import ec_analysis as EA
    cfg = ca.AnalysisConfig(mpt_files=files or [str(p) for p in conv.outputs], scan_rates=[10, 20, 50], **kw)
    return EA.analyse(cfg, log_fn=log or (lambda *a: None), gas=False)


def test_only_cvs_are_a_series(full, tmp_path):
    folder = _only(full[0], tmp_path, "cv-only", ["operational_cv*.txt"])
    c = _convert(folder)
    assert sorted((f.role, f.loop) for f in c.files if f.kind == "cv") == [("cva_loop", 1), ("cva_loop", 2), ("cva_loop", 3)]
    assert not [w for w in c.warnings if "not used" in w]
    assert any("no constant-current step" in n for n in c.notes)
    R = _analyse(c)
    assert R["dlc_cv_df"]["DLC_mF_cm2"].to_numpy() == pytest.approx([4.0, 4.0, 4.0], rel=0.02)
    assert R["holds"].empty and R["geis_df"].empty and R["rests"] == []


def test_only_sweeps_or_only_open_circuit_are_a_series(full, tmp_path):
    c = _convert(_only(full[0], tmp_path, "eis-only", ["operating_geis*.txt", "100mA_geis.txt"]))
    assert sorted(f.loop for f in c.files if f.role == "geis_loop") == [1, 2, 3, 4]
    said = []
    R = _analyse(c, log=said.append)
    S = R["geis_df"]
    assert len(S) == 4 and S["HFR_mOhm"].iloc[1] == pytest.approx(350, rel=0.05)
    # NOVA does not record the current of a sweep. With no current step before them the
    # spectra count as measured at rest, and they are still the series that is fitted.
    assert (S["kind"] == "rest").all() and len(R["geis_loops"]) == 4
    assert any("the spectra at rest are fitted and followed instead" in ln for ln in said)
    c = _convert(_only(full[0], tmp_path, "ocp-only", ["initial_ocp.txt", "final_ocp.txt"]))
    assert sorted((f.role, f.loop) for f in c.files if f.kind == "ocp") == [("ocv_loop", 1), ("ocv_loop", 2)]
    assert len(_analyse(c)["rests"]) == 2


def test_only_current_steps(full, tmp_path):
    c = _convert(_only(full[0], tmp_path, "cp-only", ["ramping_cp.txt", "100mAcm-2_operating*.txt"]))
    assert c.n_loops == 3 and "cp_ramp" in c.roles
    R = _analyse(c)
    H = R["holds"]
    # three levels of the ramp, then the three holds of the loops at the last of them
    assert H["set_level"].to_numpy() == pytest.approx([-50, -250, -500, -500, -500, -500], abs=0.01)
    assert (H["kind"] == "load").all()
    assert R["dlc_cv_df"].empty and R["geis_df"].empty and R["level"]["kind"] == "current"


def test_a_single_file_of_a_kind_keeps_its_place(full, tmp_path):
    """Characterisation before an experiment: one sweep, one CV, one open-circuit step."""
    c = _convert(_only(full[0], tmp_path, "before", ["prelim_peis1.txt", "prelim_cv1.txt", "initial_ocp.txt"]))
    assert {f.name: f.role for f in c.files if f.kind != "info"} == {
        "prelim_peis1.txt": "peis_initial", "prelim_cv1.txt": "cva_initial", "initial_ocp.txt": "ocv_initial"}


# ─────────────────────────────────────────────────────────────────
#  EC-Lab files without the step numbers of the standard procedure
# ─────────────────────────────────────────────────────────────────
def test_ec_lab_files_are_read_by_technique_whatever_their_numbers(full, tmp_path):
    """An experiment made with another EC-Lab method: a hold and its CVs, numbered 01 and 02.
    Nothing is placed by step number: each file is read for what it holds."""
    conv = _convert(full[0])
    ec = tmp_path / "other-method" / "EC"
    ec.mkdir(parents=True)
    src = {p.name.split("_")[1] + "_" + p.name.split("_")[2]: p for p in conv.outputs}
    shutil.copy2(src["09_CP"], ec / "exp_01_CP_C01.mpt")
    shutil.copy2(src["11_CVA"], ec / "exp_02_CVA_C01.mpt")
    said = []
    R = _analyse(None, log=said.append, files=sorted(str(p) for p in ec.glob("*.mpt")))
    assert len(R["holds"]) == 3 and (R["holds"]["kind"] == "load").all()
    assert R["dlc_cv_df"]["DLC_mF_cm2"].to_numpy() == pytest.approx([4.0, 4.0, 4.0], rel=0.02)
    assert any("3 hold(s)" in ln and "3 CV set(s)" in ln for ln in said)


# ─────────────────────────────────────────────────────────────────
#  Only some parts of the analysis
# ─────────────────────────────────────────────────────────────────
def _values(folder, **kw):
    from edra import config
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(folder)
    v.update(SCAN_RATES=[10, 20, 50], IMAGE_DPI=60)
    v.update(kw)
    return v


def test_parts_available_follow_the_data(full, tmp_path):
    from edra import data_check
    folder, info = full
    got = data_check.parts_available(data_check.inspect(_values(folder)))
    assert got == {"fe": False, "carbon": False, "voltage": True, "ocv": True, "cv": True,
                   "impedance": True, "drt": True, "anolyte": False}
    NF.add_gc_and_flow(folder, info, [(s + 900) / 60 for s in info["hold_starts"]])
    got = data_check.parts_available(data_check.inspect(_values(folder)))
    assert got["fe"] and got["carbon"]
    only = _only(folder, tmp_path, "cv-only", ["operational_cv*.txt"])
    got = data_check.parts_available(data_check.inspect(_values(only)))
    assert [k for k, v in got.items() if v] == ["cv"]


def test_a_run_makes_only_the_chosen_parts(full, tmp_path, monkeypatch):
    """FE and voltage of a full experiment: no capacitance, impedance fit or DRT is calculated."""
    from edra import runner
    folder, info = full
    NF.add_gc_and_flow(folder, info, [(s + 900) / 60 for s in info["hold_starts"]])
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    lines = []
    run = runner.run(_values(folder, ANALYSE=["fe", "voltage"]), log=lines.append)
    figs = {p.name for p in (run / "figures").iterdir()}
    assert {"101_FE_calculation.csv", "452_raw_VI_hold.csv", "101_FE_vs_time.png", "102_FE_per_level.csv",
            "401_chronopotentiograms.png", "401_holds.csv"} <= figs
    for stem in ("46_EIS", "47_EIS", "5", "6", "02", "405_OCV", "83_", "86_", "89_", "90_CVA", "95_", "96_", "97_"):
        assert not [n for n in figs if n.startswith(stem)], (stem, sorted(figs))
    books = {p.name.split("_", 1)[1] for p in (run / "workbooks").iterdir()}
    assert any(b.endswith("1_FE_and_gas.xlsx") for b in books) and not any("DRT" in b or "EIS" in b for b in books)
    log = "\n".join(lines)
    assert "Custom run" in log and "left out : Carbon balance" in log
    assert "[warn]" not in log and "[fail]" not in log and "Traceback" not in log
    fe = pd.read_csv(run / "figures" / "101_FE_calculation.csv")
    assert fe["FE_total"].notna().sum() == 3
    # log.txt of the run is the whole log: a first line that says which run of which version, the files
    # found, then every line the run said, in order, up to "Done"
    from edra import NAME, __version__
    kept = (run / "log.txt").read_text(encoding="utf-8").splitlines()
    assert kept[0].startswith(f"{NAME} {__version__} · run {run.name} · started ")
    assert kept[1] == f"Experiment folder: {folder}" and any("Outlet flow (ADM)" in ln for ln in kept[2:12])
    said = [ln for piece in lines for ln in str(piece).splitlines()]
    assert said and said[-1].startswith("Done.") and "Starting the analysis engine..." in said
    it = iter(kept)
    missing = [ln for ln in said if not any(ln == k for k in it)]
    assert not missing, missing[:5]


def test_run_page_has_the_choice(full):
    from streamlit.testing.v1 import AppTest
    from test_app_pages import _script
    folder, _ = full
    at = AppTest.from_function(_script, args=("Run",), default_timeout=120)
    at.run()
    at.session_state["cfg"]["EXPERIMENT_FOLDER"] = str(folder)
    at.session_state["cfg"]["SCAN_RATES"] = [10, 20, 50]
    at.session_state["gen"] += 1
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(e.label.startswith("What to analyse · everything") for e in at.expander)
    boxes = {c.label.split(":")[0].split(" (")[0]: c for c in at.checkbox}
    assert boxes["Faradaic efficiency and gas"].disabled          # no GC in this experiment
    assert boxes["DRT, multi-arc circuit and oscillation analysis"].value
    boxes["DRT, multi-arc circuit and oscillation analysis"].uncheck().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cfg"]["ANALYSE"] == ["voltage", "ocv", "cv", "impedance"]
    assert any(e.label.startswith("What to analyse · custom run") for e in at.expander)


@pytest.mark.slow
def test_the_long_example_with_only_the_chosen_parts(tmp_path):
    """The example (current ramp and 60 h hold) with gas and voltage only: the
    FE and the carbon balance are the numbers of the full run, and no impedance
    fit or DRT is made (about a minute instead of ten)."""
    from edra import config, runner
    v = config.load()
    v.update(OSC_ANIMATION=False, ANALYSE=["fe", "carbon", "voltage"])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    lines = []
    runner.run(v, log=lines.append, run_dir=run_dir)
    figs = run_dir / "figures"
    for name in ("101_FE_calculation.csv", "201_carbon_balance.csv"):
        assert (figs / name).read_text(encoding="utf-8") == (REF / name).read_text(encoding="utf-8"), name
    names = {p.name for p in figs.iterdir()}
    assert {"401_chronopotentiograms.png", "452_raw_VI_hold.csv", "101_FE_vs_time.png"} <= names
    for stem in ("60_", "61_", "62_", "7", "83_", "84_", "86_", "91_", "95_", "96_", "97_", "S5", "89_", "90_CVA_initial"):
        assert not [n for n in names if n.startswith(stem)], (stem, sorted(names))
    log = "\n".join(lines)
    assert "DRT is left out of this run" in log and "Traceback" not in log
    assert not [ln for ln in lines if "[warn]" in ln or "[fail]" in ln], [ln for ln in lines if "[warn]" in ln]
