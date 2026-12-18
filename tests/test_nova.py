"""Metrohm NOVA text exports: reading, start time, place in the procedure,
what is reported as missing, and the analysis on the converted files."""
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import nova_files as NF
from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))


@pytest.fixture()
def exp(tmp_path):
    folder = tmp_path / "270526-test"
    info = NF.make(folder / "Electrochemical")
    return folder, info


def _convert(folder, **options):
    import nova_import as NV
    opt = NV.default_options()
    opt.update(options)
    return NV.convert(folder / "Electrochemical", opt, name=folder.name)


# ─────────────────────────────────────────────────────────────────
#  Reading and placing the files
# ─────────────────────────────────────────────────────────────────
def test_every_file_is_recognised_and_placed(exp):
    folder, info = exp
    c = _convert(folder)
    by = {f.name: f for f in c.files}
    assert {f.kind for f in c.files} == {"eis", "cp", "ocp", "cv", "info"}
    want = {"prelim_peis1.txt": ("peis_initial", 0), "prelim_cv1.txt": ("cva_initial", 0),
            "initial_ocp.txt": ("ocv_initial", 0), "ramping_cp.txt": ("cp_ramp", 0),
            "100mA_geis.txt": ("geis_postramp", 0), "ramping_cv.txt": ("cva_postramp", 0),
            "operational_ocp1.txt": ("ocv_loop", 1), "100mAcm-2_operating1.txt": ("cp_loop", 1),
            "operating_geis1.txt": ("geis_loop", 1), "operational_cv1.txt": ("cva_loop", 1),
            "operational_ocp2.txt": ("ocv_loop", 2), "100mAcm-2_operating2.txt": ("cp_loop", 2),
            "operating_geis2.txt": ("geis_loop", 2), "operational_cv2.txt": ("cva_loop", 2),
            "final_ocp.txt": ("ocv_final", 0), "postexperiment_geis.txt": ("peis_final", 0)}
    assert {n: (by[n].role, by[n].loop) for n in want} == want
    assert c.n_loops == 2 and c.hold_mA == pytest.approx(-500, abs=1)
    assert c.scan_rates_mV_s == [10.0, 20.0, 50.0]
    assert any("text above the column names" in n for n in by["prelim_peis1.txt"].notes)
    # the three steps of the ramp, from the repeated header lines
    import nova_import as NV
    assert [round(s["I_mA"]) for s in NV.current_steps(by["ramping_cp.txt"])] == [-50, -250, -500]


def test_place_comes_from_the_clock_not_the_file_name(exp):
    """NOVA numbers its files as the procedure says, not as the loop counts
    (operating_geis2 can follow hold 1): the name must not decide."""
    folder, _ = exp
    d = folder / "Electrochemical"
    (d / "operating_geis1.txt").rename(d / "sweep_b.txt")
    (d / "operating_geis2.txt").rename(d / "operating_geis1.txt")       # the later sweep now carries the 1
    (d / "100mAcm-2_operating1.txt").rename(d / "something.txt")
    c = _convert(folder)
    by = {f.name: f for f in c.files}
    assert (by["sweep_b.txt"].role, by["sweep_b.txt"].loop) == ("geis_loop", 1)
    assert (by["operating_geis1.txt"].role, by["operating_geis1.txt"].loop) == ("geis_loop", 2)
    assert (by["something.txt"].role, by["something.txt"].loop) == ("cp_loop", 1)


def test_converted_files_are_read_by_the_engine(exp):
    import edra_analysis as ca
    folder, info = exp
    c = _convert(folder)
    paths = [str(p) for p in c.outputs]
    import ec_experiment as EX
    ex = EX.read(paths, log_fn=lambda *_: None)        # the one reader, as for EC-Lab's own files
    steps = {}
    for part in ex.parts:
        steps.setdefault((part.kind, part.tech), []).append(part.step)
    assert steps == {("spectrum", "PEIS"): [1, 14], ("cv", "CVA"): [2, 7, 11, 11], ("rest", "OCV"): [4, 8, 8, 13],
                     ("hold", "CP"): [5, 5, 5, 9, 9], ("spectrum", "GEIS"): [6, 10, 10]}
    assert all(part.scan_rates == [10, 20, 50] for part in ex.cvs)       # written into the converted file
    hold = next(p for p in paths if "_09_CP_" in p)
    assert len(ca.mpt_loop_boundaries(hold)) == 2
    t0 = ca.mpt_start_time(hold)                       # the start of the NOVA clock, to the second
    assert t0 == c.start.replace(microsecond=0) and abs((t0 - info["start"]).total_seconds()) <= 2
    assert all(ca.mpt_start_time(p) == t0 for p in paths) and ex.t0 == t0
    loops = [part for part in ex.holds if part.step == 9]
    assert [len(part.df) for part in loops] == [NF.HOLD_S, NF.HOLD_S]
    assert abs((loops[0].df["datetime"].iloc[0].to_pydatetime()
                - (t0 + timedelta(seconds=info["hold_starts"][0]))).total_seconds()) < 0.01
    assert np.median(EX.current_mA(loops[0].df)) == pytest.approx(-500, abs=1)             # A -> mA
    assert [round(part.level) for part in ex.holds] == [-50, -250, -500, -500, -500]       # the ramp, then the holds
    sweep = ca.mpt_load(next(p for p in paths if "_10_GEIS_" in p), t0)
    assert {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "|Z|/Ohm", "Phase(Z)/deg", "time/s", "<I>/mA"} <= set(sweep.columns)
    assert "<Ewe>/V" not in sweep.columns            # not recorded by NOVA, so not invented
    assert (sweep["Phase(Z)/deg"] < 0).all()         # a capacitive arc has a negative phase in EC-Lab's sign


def test_conversion_is_not_repeated_for_unchanged_files(exp):
    folder, _ = exp
    a = _convert(folder)
    stamp = {p: p.stat().st_mtime_ns for p in a.outputs}
    b = _convert(folder)
    assert {p: p.stat().st_mtime_ns for p in b.outputs} == stamp
    c = _convert(folder, start_time="2026-05-27 12:40:00")               # something entered by hand: written again
    assert any(p.stat().st_mtime_ns != stamp[p] for p in c.outputs)


# ─────────────────────────────────────────────────────────────────
#  Start of the NOVA clock
# ─────────────────────────────────────────────────────────────────
def test_start_time_from_the_file_times(exp):
    folder, info = exp
    c = _convert(folder)
    assert c.start_kind == "files"
    assert abs((c.start - info["start"]).total_seconds()) < 3
    assert c.date_in_file == datetime(2026, 5, 27)
    assert not any("start time" in w for w in c.warnings)


def test_start_time_entered_by_hand_wins(exp):
    folder, info = exp
    c = _convert(folder, start_time="2026-05-27 12:32:30")
    assert c.start == datetime(2026, 5, 27, 12, 32, 30) and c.start_kind == "entered"
    assert not any("start time" in w for w in c.warnings)                # 8 s from the file times: fine
    far = _convert(folder, start_time="27/05/2026 22:32")                # 10 h away: used, but said
    assert far.start == datetime(2026, 5, 27, 22, 32)
    assert any("entered by hand" in w and "10.0 h" in w for w in far.warnings)
    bad = _convert(folder, start_time="yesterday lunchtime")
    assert bad.start_kind == "files" and any("could not be read" in w for w in bad.warnings)


def test_lost_file_times_are_reported(tmp_path):
    """Copied in a way that resets the file times: no time of day is left."""
    import nova_import as NV
    folder = tmp_path / "exp"
    NF.make(folder / "Electrochemical", keep_times=False)
    c = NV.convert(folder / "Electrochemical", NV.default_options(), name="exp")
    assert c.start_kind == "date_only" and c.start == datetime(2026, 5, 27)
    assert any("Only the date" in w or "only the date" in w for w in c.warnings)
    # CVs without any time are then placed by their name, and still get one
    by = {f.name: f for f in c.files}
    assert by["prelim_cv1.txt"].role == "cva_initial" and by["ramping_cv.txt"].role == "cva_postramp"
    assert by["ramping_cv.txt"].t1 < by["operational_ocp1.txt"].t0
    fixed = NV.convert(folder / "Electrochemical", {**NV.default_options(), "start_time": "2026-05-27 12:32:22"},
                       name="exp")
    assert fixed.start_kind == "entered" and not any("start time" in w for w in fixed.warnings)


# ─────────────────────────────────────────────────────────────────
#  What is missing, and what is entered by hand
# ─────────────────────────────────────────────────────────────────
def test_dc_current_of_each_sweep(exp):
    folder, _ = exp
    c = _convert(folder)
    dc = {f.name: round(f.dc_mA) for f in c.files if f.kind == "eis"}
    assert dc == {"prelim_peis1.txt": 0, "100mA_geis.txt": -500, "operating_geis1.txt": -500,
                  "operating_geis2.txt": -500, "postexperiment_geis.txt": 0}
    assert any("DC voltage and current at each frequency" in n for n in c.notes)
    typed = _convert(folder, eis={"dc_current_mA": -480.0, "amplitude_mA": 10.0})
    dc = {f.name: round(f.dc_mA) for f in typed.files if f.kind == "eis"}
    assert dc["operating_geis1.txt"] == -480 and dc["prelim_peis1.txt"] == 0


def test_amplitude_is_asked_for_until_entered(exp):
    folder, _ = exp
    assert any("amplitude" in w for w in _convert(folder).warnings)
    assert not any("amplitude" in w for w in _convert(folder, eis={"amplitude_mA": 10.0}).warnings)


def test_a_missing_sweep_is_reported(exp):
    folder, _ = exp
    (folder / "Electrochemical" / "operating_geis1.txt").unlink()
    c = _convert(folder)
    assert any("2 hold(s) but 1 impedance sweep" in w and "hold 1" in w for w in c.warnings)


def test_what_a_file_is_can_be_chosen_by_hand(exp):
    import nova_import as NV
    folder, _ = exp
    c = _convert(folder, roles={"postexperiment_geis.txt": "ignore"})
    assert "peis_final" not in c.roles and not any("_14_PEIS_" in p.name for p in c.outputs)
    wrong = _convert(folder, roles={"final_ocp.txt": "geis_loop"})       # an open-circuit file is no sweep
    assert {f.name: f.role for f in wrong.files}["final_ocp.txt"] == "ocv_final"
    assert any("cannot be used as" in w for w in wrong.warnings)
    # kept with the experiment
    NV.save_options(folder, {"start_time": "2026-05-27 12:32:22", "eis": {"amplitude_mA": 10.0, "note": ""},
                             "roles": {"postexperiment_geis.txt": "ignore"}})
    got = NV.load_options(folder)
    assert got["start_time"] == "2026-05-27 12:32:22" and got["eis"]["amplitude_mA"] == 10.0
    assert got["roles"] == {"postexperiment_geis.txt": "ignore"}
    NV.save_options(folder, NV.default_options())
    assert not (folder / NV.OPTIONS_FILE).exists()


# ─────────────────────────────────────────────────────────────────
#  In the app: data check
# ─────────────────────────────────────────────────────────────────
def _values(folder, **kw):
    from edra import config
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(folder)
    v.update(kw)
    return v


def test_data_check_reads_nova_when_there_are_no_ec_lab_files(exp):
    from edra import data_check
    folder, info = exp
    rep = data_check.inspect(_values(folder))
    assert not rep.errors and rep.nova and rep.sources["ec"].label == "NOVA"
    assert len(rep.sources["ec"].files) == 12 and all(p.suffix == ".mpt" for p in rep.sources["ec"].files)
    assert rep.procedure == "full cell (NOVA files)" and rep.proc["plan"]["level"] == "current"
    assert abs((rep.sources["ec"].start - info["start"]).total_seconds()) < 10
    assert "KK residual (%)" in rep.nova["table"] and rep.nova["table"]["KK residual (%)"].max() < 2
    assert not any("too noisy" in w for w in rep.warnings)
    # the scan rates travel with the converted files: the option SCAN_RATES need not be set
    assert rep.proc["contents"]["cv_scan_rates"] == [10, 20, 50]
    assert data_check.nova_scan_rates(rep, _values(folder)) is None
    # files that could not be given their rates: the sentence that says what to set
    rep.proc["contents"]["cv_scan_rates"] = []
    msg = data_check.nova_scan_rates(rep, _values(folder))
    assert msg and "10, 20, 50" in msg
    assert data_check.nova_scan_rates(rep, _values(folder, SCAN_RATES=[10, 20, 50])) is None
    # EC-Lab files are asked for explicitly: NOVA is not read
    only = data_check.inspect(_values(folder, POTENTIOSTAT="eclab"))
    assert only.nova is None and any("No potentiostat data" in e for e in only.errors)


def test_noisy_sweeps_are_named_before_the_run(tmp_path):
    from edra import data_check
    folder = tmp_path / "noisy"
    NF.make(folder / "Electrochemical", noisy_hold_sweeps=True)
    rep = data_check.inspect(_values(folder))
    w = [x for x in rep.warnings if "too noisy" in x]
    assert len(w) == 1 and "2 of 2 sweep(s)" in w[0] and "impedance after a hold" in w[0]


def test_nova_asked_for_but_absent_is_an_error(tmp_path):
    from edra import data_check
    (tmp_path / "empty").mkdir()
    rep = data_check.inspect(_values(tmp_path / "empty", POTENTIOSTAT="nova"))
    assert any("No NOVA text files" in e for e in rep.errors)


def test_data_page_shows_the_nova_section(exp):
    from streamlit.testing.v1 import AppTest
    from test_app_pages import _script
    folder, _ = exp
    at = AppTest.from_function(_script, args=("Data",), default_timeout=120)
    at.run()
    at.session_state["cfg"]["EXPERIMENT_FOLDER"] = str(folder)
    at.session_state["gen"] += 1
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("NOVA data" in e.label for e in at.expander)
    box = next(t for t in at.text_input if t.label.startswith("Exact start time"))
    box.set_value("2026-05-27 12:32:25").run()
    assert not at.exception
    next(b for b in at.button if b.label == "Save NOVA details").click().run()
    assert not at.exception, [e.value for e in at.exception]
    import nova_import as NV
    assert NV.load_options(folder)["start_time"] == "2026-05-27 12:32:25"
    assert any("entered by hand" in e.label for e in at.expander)


# ─────────────────────────────────────────────────────────────────
#  The analysis on the converted files
# ─────────────────────────────────────────────────────────────────
def test_fe_uses_the_current_at_the_gc_time_on_the_nova_clock(exp):
    """GC injections during the 250 mA ramp step and during the 500 mA holds get
    those currents: the NOVA clock and the GC clock are lined up."""
    import edra_analysis as ca
    folder, info = exp
    ramp250 = next(r for r in info["ramp"] if r[2] == -0.25)
    minutes = [(ramp250[0] + 30) / 60, (info["hold_starts"][0] + 900) / 60, (info["hold_starts"][1] + 900) / 60]
    NF.add_gc_and_flow(folder, info, minutes)
    c = _convert(folder)
    import ec_analysis as EA
    cfg = ca.AnalysisConfig(mpt_files=[str(p) for p in c.outputs], gc_path=str(folder / "GC_Import_parsed.csv"),
                            adm_path=str(folder / "ADM Flow.xlsx"), scan_rates=[1, 2, 3],     # not used: the files say
                            adm_pre_start_min=7, adm_pre_end_min=1, adm_filter_mode="median")
    R = EA.analyse(cfg, log_fn=lambda *a: None)
    fe = R["fe_df"]
    assert len(fe) == 3 and fe["hold_id"].tolist() == [1, 3, 4]          # the 250 mA step, then the two holds
    assert list(np.round(fe["I_mA"].abs())) == [250, 500, 500]
    # FE of the hold points from the formula: n F (flow) y / I
    n_tot = 20.0 * 1e-3 / 60 / cfg.molar_vol
    y_co = 4.0e6 / cfg.gc_slope_co / 100
    assert fe["FE_CO"].iloc[1] == pytest.approx(2 * 96485.0 * n_tot * y_co / 0.5 * 100, rel=2e-3)
    # the capacitance the CVs were drawn with (0.02 F on 5 cm2 = 4 mF cm-2): units and scan-rate order
    assert R["dlc_cv_df"]["DLC_mF_cm2"].to_numpy() == pytest.approx([4.0, 4.0, 4.0, 4.0], rel=0.02)
    assert R["dlc_cv_df"]["which"].tolist() == ["initial", "", "", "final"]
    S = R["geis_df"]                                                     # after the ramp, then one per loop
    assert len(S) == 3 and S["HFR_mOhm"].iloc[1] == pytest.approx(350, rel=0.05) and (S["kind"] == "load").all()
    # FE per level: the sample half a minute into the 250 mA step is flagged (the cell had not settled), so
    # that level is listed from it and marked; the two holds at 500 mA are one level with two samples
    L = R["fe_by_level"]
    assert L["set_level"].abs().round().tolist() == [250, 500] and L["n_holds"].tolist() == [1, 2]
    assert L["n_gc"].tolist() == [0, 2] and L["n_gc_all"].tolist() == [1, 2] and L["counted"].tolist() == [False, True]


def test_full_run_on_nova_files(exp, tmp_path, monkeypatch):
    """The whole analysis through the app's runner (about 20 s)."""
    from edra import config, runner
    folder, info = exp
    NF.add_gc_and_flow(folder, info, [(s + 900) / 60 for s in info["hold_starts"]])
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    v = _values(folder, SCAN_RATES=[10, 20, 50], IMAGE_DPI=60)
    lines = []
    run = runner.run(v, log=lines.append)
    used = config.load(run / "settings_used.yaml")
    assert "PROCEDURE" not in used and used["CELL"] == "auto"            # nothing is set for NOVA: the files say
    assert (run / "nova.yaml").is_file() and (run / "nova_files.csv").is_file()
    import nova_import as NV
    kept = NV.parse_time(NV.load_options(run)["start_time"])            # the start that was used, kept with the run
    assert abs((kept - info["start"]).total_seconds()) <= 2
    figs = {p.name for p in (run / "figures").iterdir()}
    for name in ("101_FE_calculation.csv", "802_CVA_DLC.csv", "604_EIS_DRT_ECM_table.txt", "401_holds.csv",
                 "102_FE_per_level.csv", "002_experiment_map.png"):
        assert name in figs, name
    assert not [ln for ln in lines if "[fail]" in ln or "Traceback" in ln]
    fe = pd.read_csv(run / "figures" / "101_FE_calculation.csv")
    assert fe["FE_total"].notna().sum() == 2
    # the data package: the NOVA files as measured, the start time that was used, nothing converted
    import zipfile
    from edra import package
    zp, _ = package.build(run, out=tmp_path / "package.zip", include_code=False, log=lambda *a: None)
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        top = names[0].split("/")[0]
        assert f"{top}/raw_data/Electrochemical/ramping_cp.txt" in names
        assert not [n for n in names if ".converted_for_analysis" in n and "/raw_data/" in n]
        kept_in_package = z.read(f"{top}/raw_data/nova.yaml").decode("utf-8")
        assert "NOVA" in z.read(f"{top}/README.md").decode("utf-8")
    assert f"start_time: '{kept:%Y-%m-%d %H:%M:%S}'" in kept_in_package
