"""The electrochemical procedure read from the potentiostat files, and what
follows from it for every kind of experiment: the schematic, the choice of
the analysis, the scan rates of the voltammograms, the one figure per
spectrum, the video of the measured spectra, and the quick and detailed
analyses."""
from __future__ import annotations

import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))
import ec_procedure as EP            # noqa: E402
import ec_procedure_figure as EF     # noqa: E402

NAMES = {"OCV": "Open Circuit Voltage", "CP": "Chronopotentiometry",
         "GEIS": "Galvano Electrochemical Impedance Spectroscopy",
         "PEIS": "Potentio Electrochemical Impedance Spectroscopy",
         "CVA": "Cyclic Voltammetry Advanced", "LSV": "Linear Sweep Voltammetry"}


def _row(key, *values) -> str:
    """One row of EC-Lab's parameter table: the name and each value in 20 characters."""
    return f"{key:<20}" + "".join(f"{str(v):<20}" for v in values)


def write_mpt(folder, number, code, params, columns, data, loops=None, t_offset_s=0.0, name="exp"):
    """A small EC-Lab text file with a real header: technique, start, parameter
    table, the point range of each loop, and tab-separated data."""
    data = np.asarray(data, float)
    loops = loops or [(0, len(data) - 1)]
    head = ["EC-Lab ASCII FILE", "Nb header lines : 0", "", NAMES[code], "",
            "Run on channel : 1 (SN 12345)",
            "Acquisition started on : 06/11/2026 08:00:00.000",
            "Technique started on : " + (datetime(2026, 6, 11, 8) + pd.Timedelta(seconds=t_offset_s)).strftime(
                "%m/%d/%Y %H:%M:%S.%f")[:-3],
            "Cycle Definition : Charge/Discharge alternance"]
    head += [_row(p[0], *p[1:]) for p in params]
    head += [f"Number of loops : {len(loops)}"] + [f"Loop {i} from point number {a} to {b}"
                                                   for i, (a, b) in enumerate(loops)]
    head += ["", "\t".join(columns)]
    head[1] = f"Nb header lines : {len(head)}"
    body = ["\t".join(f"{v:.9E}" for v in row) for row in data]
    path = folder / f"{name}_{number:02d}_{code}_C01.mpt"
    path.write_bytes(("\r\n".join(head + body) + "\r\n").encode("latin-1"))
    return path


def _sweep(t0, i_mA=0.0, e_V=0.0, f_hi=1e4, f_lo=1.0, n=13):
    f = np.logspace(np.log10(f_hi), np.log10(f_lo), n)
    z = 0.2 + 0.4 / (1 + 1j * f / 50.0)
    t = t0 + np.arange(n) * 2.0
    return np.column_stack([f, z.real, -z.imag, t, np.full(n, e_V), np.full(n, i_mA)])


EIS_COLS = ["freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "time/s", "<Ewe>/V", "<I>/mA"]
CVA_PARAMS = [("Ns", 0, 1, 2, 3), ("Ei (V)", "0.000", "0.000", "0.000", "0.000"), ("vs.", "Eoc", "Eoc", "Eoc", "Eoc"),
              ("dE/dt", "10.000", "20.000", "50.000", "100.000"), ("dE/dt unit", "mV/s", "mV/s", "mV/s", "mV/s"),
              ("E1 (V)", "0.100", "0.100", "0.100", "0.100"), ("nc cycles", 1, 1, 1, 1)]


def _cva(t0, n_loops=1):
    rows, loops, k = [], [], 0
    for lp in range(n_loops):
        a = k
        for ns in range(4):
            for i in range(20):
                e = 0.1 * np.sin(2 * np.pi * i / 20)
                rows.append([t0 + k, e, e, 0.5 * (ns + 1) * np.cos(2 * np.pi * i / 20), ns])
                k += 1
        loops.append((a, k - 1))
    return np.array(rows), loops


@pytest.fixture
def loop_experiment(tmp_path):
    """Current steps, then a loop of rest, current hold, impedance and CVs, three times."""
    ec = tmp_path / "loopexp" / "EC"
    ec.mkdir(parents=True)
    write_mpt(ec, 1, "PEIS", [("E (V)", "0.0000"), ("vs.", "Eoc"), ("tE (h:m:s)", "0:00:0.0000"),
                              ("fi", "10.000"), ("unit fi", "kHz"), ("ff", "1.000"), ("unit ff", "Hz"),
                              ("Nd", 4), ("Va (mV)", "10.0")], EIS_COLS, _sweep(10.0))
    # a current staircase of three levels
    t = np.arange(0, 1800, 10.0)
    ns = np.repeat([0, 1, 2], 60)
    cp = np.column_stack([ns, 100 + t, [-50, -250, -500] * 60 if False else np.repeat([-50.0, -250.0, -500.0], 60),
                          np.full(t.size, -2.5), np.repeat([-50.0, -250.0, -500.0], 60)])
    write_mpt(ec, 5, "CP", [("Ns", 0, 1, 2), ("Is", "-50.000", "-250.000", "-500.000"), ("unit Is", "mA", "mA", "mA"),
                            ("ts (h:m:s)", "0:10:0.0000", "0:10:0.0000", "0:10:0.0000")],
              ["Ns", "time/s", "control/mA", "<Ewe/V>", "I/mA"], cp, t_offset_s=100)
    # the loop: rest, hold, impedance, voltammetry, each recorded three times
    rest = np.column_stack([2000 + np.arange(9) * 1.0, np.full(9, -0.1)])
    for i in range(3):
        rest[i * 3:(i + 1) * 3, 0] = 2000 + i * 2000 + np.arange(3)
    write_mpt(ec, 8, "OCV", [("tR (h:m:s)", "0:00:5.0000")], ["time/s", "<Ewe/V>"], rest,
              loops=[(0, 2), (3, 5), (6, 8)], t_offset_s=2000)
    hold = np.concatenate([np.column_stack([np.zeros(60), 2010 + i * 2000 + np.arange(60) * 30.0,
                                            np.full(60, -500.0), np.full(60, -3.0), np.full(60, -500.0)])
                           for i in range(3)])
    write_mpt(ec, 9, "CP", [("Is", "-500.000"), ("unit Is", "mA"), ("ts (h:m:s)", "0:30:0.0000")],
              ["Ns", "time/s", "control/mA", "<Ewe/V>", "I/mA"], hold,
              loops=[(0, 59), (60, 119), (120, 179)], t_offset_s=2010)
    geis = np.concatenate([_sweep(3810 + i * 2000, i_mA=-500.0, e_V=-3.0) for i in range(3)])
    write_mpt(ec, 10, "GEIS", [("Is", "-500.000"), ("unit Is", "mA"), ("tIs (h:m:s)", "0:00:0.0000"),
                               ("fi", "10.000"), ("unit fi", "kHz"), ("ff", "1.000"), ("unit ff", "Hz"),
                               ("Nd", 4), ("Ia", "10.000"), ("unit  Ia", "mA")], EIS_COLS, geis,
              loops=[(0, 12), (13, 25), (26, 38)], t_offset_s=3810)
    cva, loops = _cva(3850.0, 3)
    for i, (a, b) in enumerate(loops):
        cva[a:b + 1, 0] = 3850 + i * 2000 + np.arange(b - a + 1)
    write_mpt(ec, 11, "CVA", CVA_PARAMS, ["time/s", "control/V", "Ewe/V", "<I>/mA", "Ns"], cva, loops=loops,
              t_offset_s=3850)
    return ec.parent


@pytest.fixture
def staircase_experiment(tmp_path):
    """Four current levels, each held and followed by a spectrum: the current is held by the impedance steps."""
    ec = tmp_path / "stairs" / "EC"
    ec.mkdir(parents=True)
    for k, level in enumerate([-50.0, -250.0, -500.0, -250.0]):
        t0 = 100 + k * 1300
        hold = np.column_stack([np.zeros(40), np.zeros(40), np.zeros(40), t0 + np.arange(40) * 30.0,
                                np.full(40, -2.4 - 0.1 * k), np.full(40, level)])
        write_mpt(ec, 5 + k, "GEIS", [("Is", f"{level:.3f}"), ("unit Is", "mA"), ("tIs (h:m:s)", "0:20:0.0000"),
                                      ("fi", "100.000"), ("unit fi", "kHz"), ("ff", "100.000"), ("unit ff", "mHz"),
                                      ("Nd", 10), ("Ia", "10.000"), ("unit  Ia", "mA")], EIS_COLS,
                  np.vstack([hold, _sweep(t0 + 1200, i_mA=level, e_V=-2.4, f_hi=1e5, f_lo=0.1, n=25)]), t_offset_s=t0)
    return ec.parent


@pytest.fixture
def potential_experiment(tmp_path):
    """A linear sweep and impedance at two set potentials: a half-cell procedure."""
    ec = tmp_path / "halfcell" / "EC"
    ec.mkdir(parents=True)
    lsv = np.column_stack([10 + np.arange(50.0), -np.linspace(0, 2, 50), -np.linspace(0, 2, 50), -np.linspace(0, 80, 50)])
    write_mpt(ec, 5, "LSV", [("dE/dt", "50.000"), ("dE/dt unit", "mV/s"), ("Ei (V)", "0.000"), ("vs.", "Eoc"),
                             ("EL (V)", "-2.000"), ("vs.", "Ref")], ["time/s", "control/V", "Ewe/V", "<I>/mA"], lsv)
    for k, e in enumerate([-1.6, -2.0]):
        t0 = 100 + k * 2000
        hold = np.column_stack([np.zeros(30), np.zeros(30), np.zeros(30), t0 + np.arange(30) * 60.0,
                                np.full(30, e), np.full(30, -40.0 * (k + 1))])
        write_mpt(ec, 6 + k, "PEIS", [("E (V)", f"{e:.4f}"), ("vs.", "Ref"), ("tE (h:m:s)", "0:30:0.0000"),
                                      ("fi", "100.000"), ("unit fi", "kHz"), ("ff", "0.100"), ("unit ff", "Hz"),
                                      ("Nd", 10), ("Va (mV)", "10.0")], EIS_COLS,
                  np.vstack([hold, _sweep(t0 + 1800, i_mA=-40.0 * (k + 1), e_V=e, f_hi=1e5, f_lo=0.1, n=25)]),
                  t_offset_s=t0)
    return ec.parent


# ── reading ──────────────────────────────────────────────────────
def test_a_step_is_read_from_the_header_of_its_file(loop_experiment):
    steps = {s.number: s for s in EP.read(EP.find_files(str(loop_experiment)), area_cm2=5.0).steps}
    ramp, hold, geis, cva = steps[5], steps[9], steps[10], steps[11]
    assert (ramp.code, ramp.kind, ramp.control) == ("CP", "hold", "current")
    assert [lv.value for lv in ramp.levels] == [-50.0, -250.0, -500.0]
    assert [lv.duration_s for lv in ramp.levels] == [600.0, 600.0, 600.0]      # a row named "ts (h:m:s)" is a parameter
    assert ramp.level_text(5.0) == "10 → 100 mA cm⁻² in 3 steps" and ramp.under_load
    assert hold.repeats == 3 and len(hold.repeat_times) == 3 and hold.level_text(5.0) == "100 mA cm⁻²"
    assert hold.duration_s == pytest.approx(3 * 59 * 30.0, rel=0.02)
    assert (geis.f_max_hz, geis.f_min_hz, geis.sweeps, geis.amplitude) == (10000.0, 1.0, 3, "10 mA")
    assert cva.scan_rates_mV_s == [10.0, 20.0, 50.0, 100.0] and not cva.under_load
    assert steps[1].kind == "impedance" and not steps[1].under_load                   # 0 V against open circuit: no load
    assert steps[8].kind == "rest" and steps[8].repeats == 3


def test_the_loop_of_the_method_is_found_and_told(loop_experiment):
    proc = EP.read(EP.find_files(str(loop_experiment)), area_cm2=5.0)
    assert proc.blocks == [(2, 5, 3)]                                               # steps 8 to 11, three times
    assert [g[0] for g in proc.groups()] == ["step", "step", "loop"]
    lines = proc.lines()
    assert lines[1] == "constant current at 10 → 100 mA cm⁻² in 3 steps for 30 min"
    assert lines[2].startswith("Repeated 3 times: rest at open circuit")
    assert "constant current at 100 mA cm⁻² for 30 min" in lines[2] and "4 scan rates (10–100 mV s⁻¹)" in lines[2]
    c = proc.contents()
    assert c["galvanostatic"] and not c["potentiostatic"] and c["holds"] == 2
    assert c["impedance_spectra"] == 4 and c["impedance_under_load"] == 3 and c["cv_series"] == 3
    assert c["cv_scan_rates"] == [10.0, 20.0, 50.0, 100.0] and c["repeated_block"] == 3
    assert proc.sentence().endswith(".") and proc.headline() == "Current"


def test_levels_held_by_impedance_steps_are_told_as_a_staircase(staircase_experiment):
    proc = EP.read(EP.find_files(str(staircase_experiment)), area_cm2=5.0)
    assert [g[0] for g in proc.groups()] == ["stairs"]
    assert proc.lines() == ["4 current levels (10, 50, 100, 50 mA cm⁻²), each held for 21 min with an impedance "
                            "spectrum (100 kHz to 0.1 Hz) on each"]
    s = proc.steps[0]
    assert s.hold_before_s == 1200.0 and s.f_min_hz == pytest.approx(0.1) and s.under_load and s.sweeps == 1


@pytest.mark.parametrize("which, cell, level, control", [
    ("loop_experiment", "full", "current", "galvanostatic"),
    ("staircase_experiment", "full", "current", "galvanostatic"),
    ("potential_experiment", "half", "potential", "potentiostatic")])
def test_the_analysis_follows_from_what_the_procedure_contains(which, cell, level, control, request):
    """One analysis for every procedure. What the procedure decides is what the potential
    means (cell voltage, or one electrode against the reference) and what the results are
    drawn against."""
    proc = EP.read(EP.find_files(str(request.getfixturevalue(which))), area_cm2=5.0)
    plan = proc.plan()
    assert (plan["cell"], plan["level"], proc.cell()) == (cell, level, control)
    assert "engine" not in plan and proc.cell_type()[0] == cell
    assert plan["why"].startswith("Half-cell (" if cell == "half" else "Full cell (")
    assert plan["parts"]["fe"] == "" and plan["parts"]["impedance"] == ""
    d = proc.to_dict()
    import json
    json.dumps(d)                                                                  # plain data: it is saved with a run
    assert d["plan"]["cell"] == cell and len(d["steps"]) == len(proc.steps) and d["lines"] == proc.lines()


def test_the_examples_are_read_as_the_cells_they_are():
    """The examples in the repository, named by what was controlled: a full cell held at a
    current, a half-cell held at potentials. The option CELL decides only when it is set."""
    import run as RUN
    import settings as S
    for folder, cell, level in (("Current controlled", "full", "current"), ("Potential controlled", "half", "potential")):
        files = EP.find_files(str(ROOT / "Example Data" / folder))
        assert files, folder
        proc = EP.read(files, area_cm2=5.0)
        plan = proc.plan()
        assert (plan["cell"], plan["level"]) == (cell, level)
        assert RUN.cell_type(proc)[0] == cell
    old = getattr(S, "CELL", "auto")
    try:
        S.CELL = "half"
        assert RUN.cell_type(proc)[0] == "half" and "CELL" in RUN.cell_type(proc)[1]
        S.CELL = "full"
        assert RUN.cell_type(proc)[0] == "full"
    finally:
        S.CELL = old
    hold = [s for s in EP.read(EP.find_files(str(ROOT / "Example Data" / "Current controlled")), 5.0).steps if s.repeats > 100]
    assert len(hold) == 1 and hold[0].sweeps >= 190 and hold[0].level_text(5.0) == "100 mA cm⁻²"


def test_a_file_that_cannot_be_read_does_not_hide_the_rest(loop_experiment):
    bad = loop_experiment / "EC" / "exp_12_GEIS_C01.mpt"
    bad.write_bytes(b"not an EC-Lab file\r\n")
    proc = EP.read(EP.find_files(str(loop_experiment)), area_cm2=5.0)
    assert len(proc.steps) == 6                                                    # the others; the odd file adds none
    assert proc.notes == ["exp_12_GEIS_C01.mpt has no EC-Lab header and is left out of the procedure"]
    nothing = EP.read([])
    assert nothing.steps == [] and nothing.plan()["cell"] == "full" and nothing.plan()["level"] == "none"
    assert all(nothing.plan()["parts"][k] for k in ("fe", "voltage", "cv", "impedance"))   # each with its reason


# ── the schematic ────────────────────────────────────────────────
@pytest.mark.parametrize("which", ["loop_experiment", "staircase_experiment", "potential_experiment"])
def test_the_schematic_is_drawn_for_every_procedure(which, request):
    proc = EP.read(EP.find_files(str(request.getfixturevalue(which))), area_cm2=5.0)
    fig = EF.draw(proc)
    try:
        assert fig.get_figwidth() == pytest.approx(EF.PAGE_MM / 25.4)
        # (after the publication style has been used in this process, matplotlib
        # holds superscripts as mathtext: both spellings are the same label)
        texts = [t.get_text().replace("$^{-2}$", "⁻²").replace("$^{-1}$", "⁻¹")
                 for ax in fig.axes for t in ax.texts]
        assert "Electrochemical procedure" in texts
        if which == "loop_experiment":
            assert "repeated 3 times" in texts and "100 mA cm⁻²" in texts and "CVs" in texts
        if which == "staircase_experiment":
            assert "Current steps" in texts and "+ impedance" in texts and "4 × GEIS" in texts
        if which == "potential_experiment":
            assert "Potential steps" in texts and "Linear" in texts
            assert any("vs Ref" in t for t in texts)
        assert len(fig.axes) == 2 and fig.axes[1].get_xlabel() == "time (h)"          # the steps on the clock
        assert getattr(fig, "_house_style_done", False)                             # drawn at page size already
    finally:
        plt.close(fig)
    data = EF.png(proc, dpi=60)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert EF.draw(EP.read([])) is None


def test_many_steps_are_drawn_in_two_rows(loop_experiment):
    proc = EP.read(EP.find_files(str(loop_experiment)) * 1, area_cm2=5.0)
    blocks = EF._layout(proc) * 3                                                   # 18 blocks
    for i, b in enumerate(blocks):
        b = dict(b)
        b["group"] = b["group"] + 10 * (i // 6)
        blocks[i] = b
    rows = EF._rows(blocks)
    assert len(rows) == 2 and sum(len(r) for r in rows) == len(blocks)
    assert rows[0][-1]["group"] != rows[1][0]["group"]                               # a loop is never cut in two


# ── scan rates of the voltammograms ──────────────────────────────
def _cfg(scan_rates, dlc=None):
    import edra_analysis as CA
    return CA.AnalysisConfig(scan_rates=list(scan_rates), dlc_scan_rates=dlc)


def _cv_parts(folder_or_files):
    import ec_experiment as EX
    files = folder_or_files if isinstance(folder_or_files, list) else EP.find_files(str(folder_or_files))
    return EX.read(files, log_fn=lambda *_: None).cvs


def test_scan_rates_come_from_the_cv_file(loop_experiment):
    import edra_dlc_cv as DC
    parts = _cv_parts(loop_experiment)
    assert len(parts) == 3 and all(p.scan_rates == [10, 20, 50, 100] for p in parts)
    for asked in ([30, 40, 50, 100, 300, 500], [50, 100], [10, 20, 50, 100]):       # the option is not needed
        rates, include, source = DC.rates_of(parts[0], _cfg(asked))
        assert rates == [10, 20, 50, 100] and include == set(rates) and source == "file"


def test_the_rates_to_fit_are_chosen_with_their_own_option(loop_experiment):
    """Every recorded rate is fitted unless DLC_SCAN_RATES names some of them; a rate
    the file does not hold is ignored. SCAN_RATES never pairs a sequence with a rate."""
    import edra_dlc_cv as DC
    parts = _cv_parts(loop_experiment)
    said = []
    every = DC.analyse(parts, _cfg([10, 20, 50, 100]), log_fn=said.append)
    assert every["n_pts"].tolist() == [4, 4, 4]
    assert any("scan rates (from the CV file): 10, 20, 50, 100 mV s-1" in ln and "fitted on" not in ln for ln in said)
    said.clear()
    some = DC.analyse(parts, _cfg([10, 20, 50, 100], dlc=[50, 100, 300]), log_fn=said.append)
    assert some["n_pts"].tolist() == [2, 2, 2]
    assert np.isnan(some["icap_arr"].iloc[0][:2]).all() and np.isfinite(some["icap_arr"].iloc[0][2:]).all()
    assert any("fitted on 50, 100" in ln for ln in said)
    # 1.5 and 2.0 mA at 50 and 100 mV/s on 5 cm2: 0.5 mA per 50 mV/s = 10 mF = 2 mF cm-2
    assert some["DLC_mF_cm2"].to_numpy() == pytest.approx([2.0, 2.0, 2.0], rel=1e-6)


def test_without_rates_in_the_file_the_option_is_used(tmp_path):
    import edra_dlc_cv as DC
    cva, loops = _cva(0.0)
    p = write_mpt(tmp_path, 11, "CVA", [("Ns", 0, 1, 2, 3)], ["time/s", "control/V", "Ewe/V", "<I>/mA", "Ns"], cva)
    [part] = _cv_parts([str(p)])
    assert part.scan_rates == []
    rates, include, source = DC.rates_of(part, _cfg([10, 20, 30, 40]))
    assert rates == [10, 20, 30, 40] and include == set(rates) and source == "SCAN_RATES"
    assert DC.analyse([part], _cfg([10, 20, 30, 40]), log_fn=lambda *_: None)["n_pts"].tolist() == [4]
    none = DC.analyse([part], _cfg([]), log_fn=lambda *_: None)                      # nothing to go by: said, not guessed
    assert np.isnan(none["DLC_mF_cm2"].iloc[0]) and "set SCAN_RATES" in none["note"].iloc[0]


# ── one figure per spectrum ──────────────────────────────────────
def _spectrum():
    f = np.logspace(4, 0, 41)
    arcs = [(0.05, 2e-3, 0.9), (0.30, 6e-2, 0.85)]
    z = 0.2 + sum(r / (1 + r * q * (2j * np.pi * f) ** n) for r, q, n in arcs)
    df = pd.DataFrame({"freq/Hz": f, "Re(Z)/Ohm": z.real, "-Im(Z)/Ohm": -z.imag})
    row = pd.Series({"loop": 3, "elapsed_h": 4.5, "R_s": 0.2, "L_H": np.nan, "n_arcs": 2,
                     "R1": 0.05, "Q1": 2e-3, "n1": 0.9, "R2": 0.30, "Q2": 6e-2, "n2": 0.85, "rmsd_pct": 0.4})
    fd = np.logspace(-0.5, 4.5, 120)
    gamma = 0.05 * np.exp(-0.5 * ((np.log10(fd) - 3.0) / 0.25) ** 2) + 0.3 * np.exp(-0.5 * ((np.log10(fd) - 1.0) / 0.3) ** 2)
    drt = dict(f=fd, gamma=gamma, f_meas=(1.0, 1e4), lambda_reg=1e-3, R_pol=0.35, R_inf=0.2, rmsd=0.012,
               peaks=[dict(f=1000.0, R=0.05, gamma=0.05), dict(f=10.0, R=0.30, gamma=0.3)])
    return row, df, drt


def test_one_figure_shows_the_semicircles_the_drt_and_the_residual(monkeypatch):
    """Every spectrum has one figure, with the panels and colours of 601_ECM_fit_selected: the Nyquist plot
    with the fit and the semicircles, the DRT, and the residual of the fit."""
    import edra_eis_drt as D
    import edra_electrode_export as EX
    import edra_ecm_selected as SEL
    import edra_spectrum_figure as SF
    monkeypatch.setattr(EX, "_SPECTRUM_CAPTURE", [])
    SF.set_area(5.0, True)
    row, df, drt = _spectrum()
    hold = pd.DataFrame({"time/s": np.arange(60) * 30.0, "<Ewe>/V": -3.0 + 0.001 * np.arange(60)})
    fig = D._fig_loop(row, df, drt, hold_df=hold)
    try:
        axn, axd, axr = fig.axes                                                   # three panels, with or without a hold
        colours = {matplotlib.colors.to_hex(ln.get_color()) for ln in axn.lines}
        bands = SEL.bands_from_settings()
        # an arc at 10 Hz and one near 1.6 kHz, each in the colour of its frequency window
        assert {SEL.band_of(10.0, bands)[3].lower(), SEL.band_of(1600.0, bands)[3].lower()} <= colours
        assert "#000000" in colours                                                # the fit
        assert "Spectrum 3" in axn.get_title(loc="left")
        assert any("4.5 h" in t.get_text() for t in axn.texts)                     # the time, as in 601_ECM_fit_selected
        assert "Ω cm" in axn.get_xlabel().replace("$\\Omega$", "Ω").replace("$^2$", "²")
        assert axn.get_aspect() == 1.0                                             # a semicircle is drawn as one
        assert "fit error 1.20 %" in axd.get_title(loc="left") and axd.get_xscale() == "log"
        assert "Residual of the circuit fit" in axr.get_title(loc="left")
        assert {ln.get_label() for ln in axr.lines} >= {"real part", "imaginary part"}
        legend = [t.get_text() for t in fig.legends[0].get_texts()]
        assert legend[:2] == ["measured", "fit"] and set(legend[2:]) <= {b[2] for b in bands}
        w, h = fig.get_size_inches() * 25.4
        assert w == pytest.approx(183.0, abs=0.1) and 85 < h < 140                 # the page width of the paper figures
        # nothing in the figure names a process
        said = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text)).lower()
        assert not any(wd in said for wd in ("transport", "charge transfer", "ionic", "her ", "oer "))
        # the same numbers go to the plotted-data table and to the figure of selected fits
        assert len(EX._SPECTRUM_CAPTURE) == 1 and set(EX._SPECTRUM_CAPTURE[0]["series"]) >= {"data", "fit", "arc1", "arc2"}
    finally:
        plt.close(fig)
        SF.set_area(None, None)
    fig = D._fig_loop(row, df, drt)                                                 # no hold: the same three panels
    assert len(fig.axes) == 3
    plt.close(fig)


def test_there_is_one_figure_per_spectrum_and_no_other(monkeypatch, capsys):
    """The one-arc panel (48), the arcs on their own (72_EIS) and the three-spectrum panel (83) showed the
    same fit in other styles. They are gone, and so is the layout that was drawn when the figure failed."""
    import edra_eis_drt as D
    import edra_eis_randles as RA
    import edra_electrode_export as EX
    import edra_pydrt as PY
    import edra_spectrum_figure as SF
    import figure_guide as FG
    for mod, name in ((D, "_fig_loop_classic"), (RA, "_fig_fit_loop"), (EX, "fig_ecm_overlay"), (PY, "_fig_arc_overlay"),
                      (PY, "_fig_process_correlation"), (PY, "process_label")):
        assert not hasattr(mod, name), name
    for old in ("48_EIS_fit_loop01", "72_EIS_arc_overlay_loop01", "83_ECM_fit_loop001", "73_EIS_process_vs_FE_Vcell"):
        assert FG.entry(old).old, old                                              # known, so that earlier runs still open
    now = FG.entry("651_EIS_DRT_loop01")
    assert not now.old and now.extra and "residual" in now.about
    monkeypatch.setattr(SF, "figure", lambda *a, **k: 1 / 0)
    row, df, drt = _spectrum()
    assert D._fig_loop(row, df, drt) is None                                       # said, and nothing in another style
    assert "figure of spectrum 3 was not drawn" in capsys.readouterr().out


def test_the_table_picture_and_the_old_schematic_are_gone():
    import edra_analysis as CA
    import ec_figures as EFIG
    import figure_guide as FG
    names = {n for lv in ("current", "potential") for n, _, _ in EFIG.figure_names({"level": {"kind": lv, "word": lv}})}
    assert not {"01c_FE_summary_table", "00b_experiment_schematic"} & names
    assert not hasattr(CA, "fig_fe_summary_table") and not hasattr(CA, "ALL_PLOTS")
    assert not FG.is_extra("001_procedure") and FG.topic("001_procedure") == "Overview"
    assert FG.is_extra("00b_experiment_schematic") and FG.is_extra("50_DLC_CV_fit_loop07")
    assert FG.is_extra("851_DLC_CV_fit_set07") and not FG.is_extra("803_DLC_CV_trend")
    # names only earlier versions wrote are still known, so that their runs open; they are marked
    assert FG.entry("00b_experiment_schematic").old and FG.entry("H01_LSV").old and FG.entry("80_ramp_experiment_map").old
    assert not FG.entry("002_experiment_map").old and not FG.entry("403_LSV").old
    # every figure the analysis draws is in the guide, under a topic
    assert all(FG.entry(n) is not None and FG.topic(n) != "Other" for n in names)


# ── the video of the measured spectra ────────────────────────────
def test_spectra_are_read_in_time_order_from_any_procedure(loop_experiment, potential_experiment):
    import edra_eis_animation as AN
    sp = AN.read_spectra(EP.find_files(str(loop_experiment)), area_cm2=5.0)
    assert len(sp) == 4 and [s["under_load"] for s in sp] == [False, True, True, True]
    assert all(a["t"] < b["t"] for a, b in zip(sp, sp[1:]))
    assert sp[1]["z"].real.max() == pytest.approx(5.0 * 0.6, rel=0.02) and AN._condition(sp[1], 5.0) == "100 mA cm⁻²"
    hc = AN.read_spectra(EP.find_files(str(potential_experiment)))
    assert len(hc) == 2 and AN._condition(hc[0], None) == "-1.6 V vs Ref"


def test_the_video_of_the_measured_spectra_is_written(loop_experiment, tmp_path):
    import edra_eis_animation as AN
    said = []
    path = AN.make(EP.find_files(str(loop_experiment)), str(tmp_path), area_cm2=5.0, log_fn=said.append)
    assert path and path.endswith((".mp4", ".gif")) and (tmp_path / path).is_file()
    assert (tmp_path / path).stat().st_size > 2000 and any("3 measured spectra" in s for s in said)
    one = [f for f in EP.find_files(str(loop_experiment)) if "_01_PEIS" in f]
    assert AN.make(one, str(tmp_path / "x"), log_fn=said.append) is None             # one spectrum: nothing to show


# ── quick, standard, detailed ────────────────────────────────────
def test_the_three_depths_set_a_group_of_options():
    from edra import config
    v = config.load()
    assert config.analysis_depth(v) == "Standard" and v["OSC_ANIMATION"] is False and v["EIS_ANIMATION"] is False
    quick = config.apply_analysis_depth(v, "Quick")
    assert config.analysis_depth(quick) == "Quick"
    assert (quick["FIGURE_SET"], quick["WORKBOOKS"], quick["HOLD_DRT_SELECT"]) == ("main", False, 4)
    detailed = config.apply_analysis_depth(quick, "Detailed")
    assert config.analysis_depth(detailed) == "Detailed"
    assert detailed["FIGURE_SET"] == "all" and detailed["EIS_ANIMATION"] and detailed["OSC_ANIMATION"]
    assert detailed["EIS_DRT_PYDRT_PEAK_LOOPS"] == "representative" and detailed["HOLD_DRT_SELECT"] == "all"
    # the credible bands of the DRT and the scan of lambda are off at every depth; choosing a depth switches
    # them off again when they were switched on one by one
    for depth in config.DEPTHS:
        at = config.apply_analysis_depth(dict(v, EIS_DRT_PYDRT_CREDIBLE_LOOPS="all", EIS_DRT_LAMBDA_SCAN=True,
                                              EIS_DRT_PYDRT_CREDIBLE_HOLD_LOOPS="representative"), depth)
        assert (at["EIS_DRT_PYDRT_CREDIBLE_LOOPS"], at["EIS_DRT_PYDRT_CREDIBLE_HOLD_LOOPS"],
                at["EIS_DRT_LAMBDA_SCAN"]) == ("off", "off", False), depth
    # no family of figures is left out by name: the per-spectrum figures are extras, which FIGURE_SET chooses
    assert v["SKIP_FIGURE_PREFIXES"] == [] and detailed["SKIP_FIGURE_PREFIXES"] == []
    assert config.apply_analysis_depth(detailed, "Standard") == v                    # and back, exactly
    changed = dict(v, WORKBOOKS=False)
    assert config.analysis_depth(changed) == "Custom"
    for values in (quick, detailed):
        assert not config.check(values, check_paths=False).errors
    presets = config.analysis_presets()
    assert set(presets["Quick"]) | set(presets["Detailed"]) == set(presets["Standard"])
    assert not {"EXPERIMENT_FOLDER", "ELECTRODE_AREA_CM2", "CATALYST"} & set(presets["Standard"])
    with pytest.raises(config.ConfigError):
        config.apply_analysis_depth(v, "Fast")
