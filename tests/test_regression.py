"""Full run on the example data: the results must match tests/reference/.

The reference files come from a full run of the example experiment (incl.
the 74 h hold). With the old flow filter, its FE table was identical to
`Example results/101_FE_calculation.txt` made by the original scripts; the
window-median ±10 sccm filter then moved 12 of 642 points by <= 0.06 pp.

DRT outputs are not compared: pyDRTtools picks lambda by an optimisation
whose result shifts by ~1-2 % between machines and library versions.
If a deliberate change alters a number, regenerate the references and say so
in the commit message. This test takes about 10 minutes.
"""
import re
import shutil
import subprocess

import pandas as pd

import pytest

from edra import config, runner
from conftest import ROOT

REF = ROOT / "tests" / "reference"
VOLATILE = re.compile(r"generated|/|\\|20\d\d-\d\d-\d\d[ _]\d\d:?\d\d")


def _lines(p):
    return [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()
            if not VOLATILE.search(ln)]


@pytest.mark.slow
def test_full_run_matches_reference(tmp_path):
    v = config.load()
    v["OSC_ANIMATION"] = False
    # a liquid product, given as an amount: its FE needs the charge of the whole run
    v["LIQUID_PRODUCTS"] = [{"product": "formate", "amount_umol": 1000.0}]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner.run(v, log=lambda s: None, run_dir=run_dir)
    figs = run_dir / "figures"
    for ref in sorted(REF.iterdir()):
        new = figs / ref.name
        assert new.is_file(), f"{ref.name} was not produced"
        if ref.suffix == ".csv":
            assert new.read_text(encoding="utf-8") == ref.read_text(encoding="utf-8"), ref.name
        else:
            assert _lines(new) == _lines(ref), ref.name
    assert (run_dir / "settings_used.yaml").is_file()
    assert (run_dir / "run_info.json").is_file()
    # every spectrum has a pyDRTtools fit (also at each lambda of figure 952),
    # and the ECM export is paired with the figure-651 panels
    import json
    degraded = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))["degraded"]
    assert not [d for d in degraded if "pyDRTtools" in d or "figure-651" in d or "952_lambda" in d], degraded
    log = (run_dir / "log.txt").read_text(encoding="utf-8")
    assert "ECM panels use the" in log and "could not fit one spectrum" not in log
    assert log.startswith("EDRA ") and "Starting the analysis engine..." in log and "\nDone. Results in" in log
    # the long example oscillates: four cycles, as in the paper; none of them is explained away
    osc = (figs / "701_oscillation_summary.txt").read_text(encoding="utf-8")
    assert "4 oscillation cycle(s), mean period 15.10 h" in log and "mean period between cycles: 15.10 h" in osc
    assert "follows an interruption" not in osc
    # one figure of the windows of time around each cycle, and the DRT around all of them
    assert sorted(p.name for p in figs.glob("703_oscillation_cycle*.png")) == [f"703_oscillation_cycle{i:02d}.png" for i in (1, 2, 3, 4)]
    assert (figs / "702_DRT_peak_shift.png").is_file() and (figs / "701_oscillation_overview.png").is_file()
    # the pictures that repeated them are gone; their numbers are kept
    for gone in ("71_arc_growth.png", "72_degradation.png", "73_control_index.png", "S5b_peak_metrics.png"):
        assert not (figs / gone).exists(), gone
    assert not list(figs.glob("78_oscillation_window_*")) and not list(figs.glob("48_EIS_fit_loop*"))
    assert (figs / "701_degradation_metrics.csv").is_file() and (figs / "702_arc_growth_per_cycle.csv").is_file()
    # the periodogram does not give these unevenly spaced peaks one period, nor the sampling interval as a period
    assert "not evenly" in osc and "0.37 h" not in osc
    # the figure of every spectrum is an extra: not written by this run, not reported as saved, and counted
    assert not list(figs.glob("651_EIS_DRT_loop*.png")) and "[done] 651_EIS_DRT_loop" not in log
    assert re.search(r"Not drawn     : \d+ extra figure", log)
    # no window and no peak carries the name of a process
    assert "no window is given the name of a process" in " ".join(osc.split())
    assert not any(w in osc.lower() for w in ("mass transport", "charge transfer", "ionic", "liquid film"))
    # carbon balance: the summary, incl. the feed check on the pure-CO2 injections
    # made before the electrolysis started (the GC reads about 90.6 % there)
    cs = json.loads((figs / "201_carbon_balance_summary.json").read_text(encoding="utf-8"))["summary"]
    assert abs(cs["CO2_per_e"] - 0.71) < 0.01 and abs(cs["CO2_per_e_flow"] - 0.51) < 0.01
    assert abs(cs["closure"] - 0.906) < 0.002
    assert cs["feed_n"] >= 5 and abs(cs["feed_CO2_pct"] - 90.6) < 0.5
    # liquid products: about 0.5 A for 74.6 h, impedance sweeps bridged (134 kC)
    lq = json.loads((figs / "104_liquid_products.json").read_text(encoding="utf-8"))
    assert 132_000 < lq["charge_C"] < 136_500, lq["charge_C"]
    fe_formate = lq["products"][0]["FE_pct"]
    assert abs(fe_formate - 2 * 96485.0 * 1000e-6 / lq["charge_C"] * 100) < 1e-6
    assert abs(lq["summary"]["FE_total_all"] - (lq["gas_mean"]["FE_total"] + fe_formate)) < 1e-6
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert abs(m["FE_liq_formate"] - fe_formate) < 1e-6 and abs(m["FE_total_all"] - m["FE_total_mean"] - fe_formate) < 0.01
    assert abs(m["FE_CO_mean"] - 82.92) < 0.01 and 1.0 < m["u_FE_CO_typical"] < 3.0
    assert 35 < m["EE_CO_mean"] < 41 and 6.5 < m["SEC_CO_mean"] < 7.5
    check_workbooks(run_dir)
    check_paper_figures(run_dir)


def check_paper_figures(run_dir):
    """The Nature-style figures are drawn from the tables of the run: the hold
    of the example has four transitions, the third peaking near 35.5 h."""
    import matplotlib.pyplot as plt
    from edra import natstyle, paper
    h = paper.load(run_dir)
    assert len(h.spectra) == len(h.drt) > 150 and h.area == 5.0 and abs(h.current_A - 0.5) < 0.01
    assert h.ev["n"].tolist() == [1, 2, 3, 4] and abs(h.ev["t_pk"].iloc[2] - 35.5) < 0.3
    assert 3.6 < h.carbonate_sccm < 3.9 and len(h.carbon) > 500
    st = paper.pick_states(h, 3)
    t = h.drt.set_index("loop")["t"]
    assert t[st["I"]] < t[st["II"]] < t[st["III"]] < t[st["IV"]] and abs(t[st["III"]] - 35.5) < 0.4
    # with the gas transit time of this cell (24.2 min) taken off: the spectra of the manuscript figure
    lagged = paper.pick_states(paper.load(run_dir, gc_lag_min=24.2), 3)
    assert (lagged["II"], lagged["III"], lagged["IV"]) == (93, 95, 98)
    lab = paper.diagram_labels(h)                               # the cell diagram is labelled from the run
    assert lab["cathode"] == "Ag GDE" and lab["cell"] == "5 cm2 zero-gap MEA" and lab["anolyte"].endswith("50 mM KHCO3")
    assert lab["feed"].startswith("21 sccm") and lab["gc"] == "CO, H2\nevery 7 min"
    assert lab["potentiostat"].startswith("100 mA cm-2 hold") and "100 kHz–0.1 Hz" in lab["potentiostat"]
    fig = paper.build(h, "series", limits={"t": [30.0, 37.0]})
    assert fig.axes[0].get_xlim() == (30.0, 37.0)
    plt.close(fig)
    for kind in paper.KINDS:
        fig = paper.build(h, kind)
        if kind in ("series", "phase"):
            assert fig.axes[0].get_xlim()[0] == 0.0               # the time axis shows 0
        ck = natstyle.check(fig)
        assert abs(ck["width_mm"] - 183) < 0.1 and not ck["too_tall"], (kind, ck)
        assert natstyle.render(fig, "png", 120)[:4] == b"\x89PNG"
        plt.close(fig)


def _recalc(path, out):
    """Open a workbook in LibreOffice so every formula is computed."""
    soffice = shutil.which("soffice")
    if not soffice:
        return None
    subprocess.run([soffice, "--headless", "--calc", "--convert-to", "xlsx", "--outdir",
                    str(out), str(path)], check=True, capture_output=True, timeout=1200)
    return out / path.name


def check_workbooks(run_dir):
    import openpyxl
    wdir = run_dir / "workbooks"
    names = sorted(p.name.split("_", 1)[1] if p.name.count("_") else p.name
                   for p in wdir.glob("*.xlsx"))
    for key in ("0_Index", "1_FE_and_gas", "2_EIS_and_ECM", "3_DRT", "4_Start_and_end"):
        assert any(key in n for n in names), (key, names)
    if not shutil.which("soffice"):
        return
    # FE: every live value must equal the Python FE table
    fe_x = _recalc(next(wdir.glob("*_1_FE_and_gas.xlsx")), run_dir / "calc")
    ws = openpyxl.load_workbook(fe_x, data_only=True, read_only=True)["GC"]
    hdr = next(ws.iter_rows(min_row=6, max_row=6, values_only=True))
    i_tot = hdr.index("FE total")
    vals = [r[i_tot] for r in ws.iter_rows(min_row=7, max_row=7 + 2000, values_only=True)]
    py = pd.read_csv(run_dir / "figures" / "101_FE_calculation.csv")
    x = pd.to_numeric(pd.Series(vals[:len(py)]), errors="coerce")
    assert (x.notna() == py["FE_total"].notna()).all()
    both = x.notna()
    # the CSV is written rounded; the workbook's own comparison uses full precision
    assert ((x[both] - py["FE_total"][both]).abs() < 0.01).all()
    i_d = hdr.index("FE total − Python")
    d = pd.to_numeric(pd.Series([r[i_d] for r in ws.iter_rows(min_row=7, max_row=6 + len(py),
                                                               values_only=True)]), errors="coerce")
    assert d.notna().sum() == both.sum() and d.abs().max() < 1e-9
    # carbon balance: the live CO2 lost per electron must equal carbon_balance.py
    i_c = hdr.index("CO2 per e⁻ − Python")
    dc = pd.to_numeric(pd.Series([r[i_c] for r in ws.iter_rows(min_row=7, max_row=6 + len(py),
                                                                values_only=True)]), errors="coerce")
    assert dc.notna().sum() > 0.9 * both.sum() and dc.abs().max() < 1e-6, dc.describe()
    # DRT: live band resistances must equal the Python band table
    drt_x = _recalc(next(wdir.glob("*_3_DRT.xlsx")), run_dir / "calc")
    bd = openpyxl.load_workbook(drt_x, data_only=True, read_only=True)["Bands"]
    # relative difference to the oscillation analysis, which integrates the same
    # spectra after resampling them onto a common grid
    diffs = [r[6] for r in bd.iter_rows(min_row=4, max_row=9, values_only=True)
             if isinstance(r[6], (int, float))]
    assert diffs and max(diffs) < 0.05, diffs
