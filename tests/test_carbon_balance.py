"""engine/carbon_balance.py on made-up data where the right answer is known."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import carbon_balance as cbm  # noqa: E402
import settings  # noqa: E402

F = 96485.0
DEFAULTS = dict(MOLAR_VOLUME_L_MOL=24.2, OUTLET_FLOW_BASIS="dry", OUTLET_WATER_TEMP_C=23.0,
                MFC_REF_TEMP_C=23.0, MFC_GAS_FACTOR=1.0, QC_CLOSURE_TOL_PCT=5.0,
                ANOLYTE_TYPE="KHCO3", ANOLYTE_CONC_M=0.05, ANOLYTE_VOLUME_ML=200.0)


@pytest.fixture
def S(monkeypatch):
    for k, v in DEFAULTS.items():
        monkeypatch.setattr(settings, k, v, raising=False)
    return lambda **kw: [monkeypatch.setattr(settings, k, v, raising=False) for k, v in kw.items()]


def make(co2_per_e=0.5, fe_co=0.9, feed_ratio=5.0, I_A=0.5, n=40, hours=20.0, gc_scale=1.0,
         mfc_ref_C=23.0, with_co2=True):
    """A run whose true CO2 loss per electron is `co2_per_e`."""
    n_e = I_A / F
    n_in = feed_ratio * n_e / 2
    n_co, n_h2 = fe_co * n_e / 2, (1 - fe_co) * n_e / 2
    n_lost = co2_per_e * n_e
    n_co2_out = n_in - n_co - n_lost
    n_out = n_co2_out + n_co + n_h2
    t = pd.date_range("2026-07-07 12:00", periods=n, freq=pd.Timedelta(hours=hours / (n - 1)))
    fe = pd.DataFrame({"datetime": t, "in_CP": True, "I_mA": -I_A * 1000,
                       "adm_sccm": n_out * 24.2 * 60e3,
                       "y_CO": n_co / n_out * gc_scale, "y_H2": n_h2 / n_out * gc_scale,
                       "qc_flags": ""})
    co2 = pd.DataFrame({"Acquired_dt": t, "y_CO2": n_co2_out / n_out * gc_scale}) if with_co2 else None
    tm = pd.date_range(t[0] - pd.Timedelta(minutes=30), t[-1], freq="1min")
    mfc = pd.DataFrame({"LogTime": tm, "LogFlow": n_in * cbm.molar_volume(mfc_ref_C) * 60e3})
    acfg = types.SimpleNamespace(molar_vol=cbm.outlet_molar_volume(), adm_pre_start_min=7,
                                 adm_pre_end_min=4, electrode_area_cm2=5.0)
    return fe, co2, mfc, acfg, dict(n_e=n_e, n_in=n_in, n_co=n_co, n_lost=n_lost)


def test_conventions(S):
    assert cbm.molar_volume(0) == pytest.approx(22.414, abs=0.002)
    assert cbm.molar_volume(25) == pytest.approx(24.465, abs=0.002)
    assert cbm.water_fraction(23) == pytest.approx(0.0277, abs=0.0004)
    assert cbm.outlet_molar_volume() == 24.2                      # dry: nothing changes
    S(OUTLET_FLOW_BASIS="wet")
    assert cbm.outlet_molar_volume() == pytest.approx(24.2 / (1 - 0.0277), rel=1e-3)


@pytest.mark.parametrize("r", [0.5, 1.0, 0.3])
def test_recovers_the_co2_lost_per_electron(S, r):
    fe, co2, mfc, acfg, true = make(co2_per_e=r)
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    s = cbm.summarise(cb, 5.0, 10.0)
    assert s["closure"] == pytest.approx(1.0, abs=1e-9) and s["closure_ok"]
    assert s["CO2_per_e"] == pytest.approx(r, abs=1e-6)
    assert s["CO2_per_e_flow"] == pytest.approx(r, abs=1e-6)       # both agree when closed
    assert s["single_pass_conv_pct"] == pytest.approx(true["n_co"] / true["n_in"] * 100)
    assert s["carbon_eff_pct"] == pytest.approx(true["n_co"] / (true["n_co"] + true["n_lost"]) * 100)
    assert s["feed_ratio"] == pytest.approx(5.0)
    assert cb["cb_flags"].eq("").all()
    assert "carbonate" in cbm.verdict(0.5) and "bicarbonate" in cbm.verdict(1.0)
    assert "OH" in cbm.verdict(0.3)


def test_mfc_reference_temperature_matters(S):
    """The same MFC numbers read as 0 °C sccm mean 8 % more CO2 fed."""
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5)
    S(MFC_REF_TEMP_C=0.0)
    s = cbm.summarise(cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None))
    extra = (cbm.molar_volume(23) / cbm.molar_volume(0) - 1) * 5.0 / 2      # more CO2 in, per e-
    assert s["CO2_per_e"] == pytest.approx(0.5 + extra, abs=1e-6)
    S(MFC_REF_TEMP_C=23.0, MFC_GAS_FACTOR=0.9)
    s = cbm.summarise(cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None))
    assert s["CO2_per_e"] == pytest.approx(0.5 - 0.1 * 5.0 / 2, abs=1e-6)


def test_closure_off_gives_a_range_and_a_flag(S):
    """GC reading everything 10 % low: the GC estimate overstates the loss,
    the flow estimate (fractions rescaled) still gives the true value."""
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5, gc_scale=0.9)
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    s = cbm.summarise(cb)
    assert s["closure"] == pytest.approx(0.9) and not s["closure_ok"]
    assert s["CO2_per_e_flow"] == pytest.approx(0.5, abs=1e-6)
    assert s["CO2_per_e"] > 0.6
    assert cb["cb_flags"].eq("closure_low").all()
    txt = "\n".join(cbm.text_lines(s, cbm.anolyte(cb)))
    assert "not seen by the GC" in txt and "range" in txt
    # with the FE in the table: what the total FE would be if all fractions are low alike
    fe["FE_total"] = 90.0
    s = cbm.summarise(cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None))
    assert s["FE_total_if_rescaled"] == pytest.approx(100.0)
    assert "close the FE balance" in "\n".join(cbm.text_lines(s, {}))
    # a total FE that is already near 100 % would go above it: not a common factor
    fe["FE_total"] = 95.0
    s = cbm.summarise(cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None))
    assert s["FE_total_if_rescaled"] == pytest.approx(105.6, abs=0.1)
    assert "CO₂\nreading alone is low" in s["scale_hint"]


def test_without_a_co2_peak_only_the_flow_estimate(S):
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5, with_co2=False)
    cb = cbm.compute(fe, None, mfc, acfg, log_fn=lambda s: None)
    s = cbm.summarise(cb)
    assert not s["has_co2"] and np.isnan(s["CO2_per_e"])
    assert s["CO2_per_e_flow"] == pytest.approx(0.5, abs=1e-6)
    assert "no CO₂ peak" in "\n".join(cbm.text_lines(s, cbm.anolyte(cb)))


def test_flagged_fe_points_and_missing_inlet_are_left_out(S):
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5)
    fe.loc[:4, "qc_flags"] = "settling"
    fe.loc[:4, "y_CO"] = 0.9                      # nonsense values on the flagged points
    cb = cbm.compute(fe, co2, mfc.iloc[:600], acfg, log_fn=lambda s: None)   # MFC log stops early
    s = cbm.summarise(cb)
    assert s["n_used"] < len(cb) - 5 and cb["cb_flags"].str.contains("no_inlet").any()
    assert s["CO2_per_e"] == pytest.approx(0.5, abs=1e-6)


def test_anolyte_koh_milestones(S):
    S(ANOLYTE_TYPE="KOH", ANOLYTE_CONC_M=1.0, ANOLYTE_VOLUME_ML=200.0)
    fe, co2, mfc, acfg, true = make(co2_per_e=0.5, I_A=0.5, hours=40.0, n=81)
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    a = cbm.anolyte(cb)
    rate = true["n_lost"]                                   # mol/s
    assert a["inventory_mmol"] == pytest.approx(200.0)
    assert a["t_carbonate_h"] == pytest.approx(0.1 / rate / 3600, rel=1e-3)     # 0.2 mol OH- / 2
    assert a["t_bicarbonate_h"] == pytest.approx(0.2 / rate / 3600, rel=1e-3)   # all 0.2 mol
    assert a["lost_mmol"] == pytest.approx(rate * 40 * 3600 * 1e3, rel=1e-3)
    assert "leaves with the anode gas" in a["state"]
    S(ANOLYTE_VOLUME_ML=1000.0)                             # 1 mol OH-: 0.5 mol not reached in 40 h
    a = cbm.anolyte(cb)
    assert np.isnan(a["t_carbonate_h"]) and "still strongly alkaline" in a["state"]
    assert "not reached" in "\n".join(cbm.text_lines(cbm.summarise(cb), a))


def test_anolyte_khco3_releases_at_the_anode(S):
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5)
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    t0 = cb["datetime"].min()
    ph = pd.DataFrame({"datetime": pd.date_range(t0 + pd.Timedelta(hours=15), periods=20, freq="10min"),
                       "pH": np.linspace(8.3, 7.9, 20)})
    a = cbm.anolyte(cb, ph, None, t0)
    assert a["anode_CO2_per_O2"] == pytest.approx(2.0, abs=1e-5)      # carbonate: 2 CO2 per O2
    assert a["pH"]["from_h"] == pytest.approx(15.0) and a["pH"]["start"] > a["pH"]["end"]
    assert a["pH_CO2_saturated"] == pytest.approx(6.35 + np.log10(0.05 / 0.0334))     # about 6.5
    txt = "\n".join(cbm.text_lines(cbm.summarise(cb), a))
    assert "logged only from 15.0 h" in txt and "2.0 : 1" in txt
    S(ANOLYTE_TYPE="none")
    assert "inventory_mmol" not in cbm.anolyte(cb)


def test_write_and_figure(S, tmp_path):
    import json
    import matplotlib
    matplotlib.use("Agg")
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.7, gc_scale=0.95)
    R = {"fe_df": fe, "mfc": mfc}
    cb, summ, ano = cbm.run(R, acfg, co2, str(tmp_path), log_fn=lambda s: None)
    assert (tmp_path / "201_carbon_balance.txt").read_text(encoding="utf-8").startswith("CARBON BALANCE")
    d = json.loads((tmp_path / "201_carbon_balance_summary.json").read_text(encoding="utf-8"))
    assert d["summary"]["CO2_per_e_flow"] == pytest.approx(0.7, abs=1e-4)
    assert d["conventions"]["mfc_ref_temp"] == 23.0
    t = pd.read_csv(tmp_path / "201_carbon_balance.csv")
    assert {"closure", "CO2_per_e", "CO2_lost_umol_s", "cb_flags"} <= set(t.columns)
    fig = cbm.figure(cb, summ, ano)
    assert len(fig.axes) == 4


def test_feed_check_reads_the_gc_on_pure_co2(S, tmp_path):
    """Injections before the electrolysis with no products: the GC should read
    about 100 % CO2. Here it reads 89 %, as a GC that under-reads would."""
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5, gc_scale=0.9)
    t0 = fe["datetime"].min()
    pre_t = pd.date_range(t0 - pd.Timedelta(minutes=40), periods=5, freq="7min")
    pre = pd.DataFrame({"datetime": pre_t, "in_CP": False, "I_mA": np.nan, "adm_sccm": np.nan,
                        "y_CO": [0.0, 0.004, 0.002, 0.001, 0.2], "y_H2": 0.002, "qc_flags": ""})
    co2_pre = pd.DataFrame({"Acquired_dt": pre_t, "y_CO2": [0.0, 0.87, 0.89, 0.89, 0.70]})
    fe2 = pd.concat([pre, fe], ignore_index=True)
    co22 = pd.concat([co2_pre, co2], ignore_index=True)
    fc = cbm.feed_check(fe2, co22, t0)
    assert fc["n"] == 3 and fc["CO2_pct"] == pytest.approx(89.0)     # blank and product points left out
    cb, summ, ano = cbm.run({"fe_df": fe2, "mfc": mfc}, acfg, co22, str(tmp_path), t0, log_fn=lambda s: None)
    assert summ["feed_CO2_pct"] == pytest.approx(89.0) and len(cb) == len(fe)
    txt = (tmp_path / "201_carbon_balance.txt").read_text(encoding="utf-8")
    assert "Feed check" in txt and "not made by the cell" in txt
    assert cbm.feed_check(fe, co2, t0) == {}                          # no injection before the start


def test_a_missing_co2_peak_is_not_zero_percent(S):
    """An injection whose CO2 peak was not integrated (area 0) must not look
    like 0 % CO2: it gets the flag and only the flow estimate."""
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5)
    co2.loc[3, "y_CO2"], co2.loc[9, "y_CO2"] = 0.0, 0.0001      # a noise peak, as in real exports
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    assert cb.loc[[3, 9], "cb_flags"].eq("no_co2").all()
    assert cb.loc[[3, 9], "CO2_per_e"].isna().all() and cb.loc[[3, 9], "closure"].isna().all()
    assert cb.loc[[3, 9], "CO2_per_e_flow"].to_numpy() == pytest.approx(0.5, abs=1e-6)
    assert cbm.summarise(cb)["CO2_per_e"] == pytest.approx(0.5, abs=1e-6)


def test_there_is_one_carbon_balance(S):
    """Every experiment goes through carbon_balance.compute: the figures of the CO2 loss
    read its table, and no module holds a second calculation."""
    import inspect

    import edra_analysis as ca
    import edra_crossover_figures as CF
    assert not hasattr(ca, "estimate_carbonate_crossover")               # the copy of the loop route is gone
    src = inspect.getsource(CF)
    assert "carbon_balance" in src and "def estimate" not in src
    fe, co2, mfc, acfg, true = make(co2_per_e=0.5)
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    sm = cbm.summarise(cb)
    assert cb["CO2_per_e"].median() == pytest.approx(0.5, abs=1e-6) and sm["n_used"] == len(fe)


def test_points_chosen_by_hand_are_followed(S):
    """A flagged point counted by hand is used; an unflagged one left out by hand is not.
    Without a choice nothing changes: the points without an FE flag."""
    fe, co2, mfc, acfg, _ = make(co2_per_e=0.5)
    fe.loc[:4, "qc_flags"] = "settling"
    base = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    assert cbm._fe_ok(base).tolist() == fe["qc_flags"].eq("").tolist()
    assert cbm._fe_ok(base.drop(columns=["qc_ok"])).tolist() == fe["qc_flags"].eq("").tolist()   # an older table
    fe["qc_by_hand"] = ""
    fe.loc[2, "qc_by_hand"] = "in"
    fe.loc[10, "qc_by_hand"] = "out"
    cb = cbm.compute(fe, co2, mfc, acfg, log_fn=lambda s: None)
    ok = cbm._fe_ok(cb)
    assert bool(ok[2]) and not ok[10] and not ok[0] and bool(ok[11])
    assert cbm.summarise(cb)["n_used"] == cbm.summarise(base)["n_used"]      # one more, one fewer
