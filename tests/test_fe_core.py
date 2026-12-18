"""engine/fe_core.py: the single FE implementation and its quality flags."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))


def _cfg(**kw):
    c = dict(F=96485.0, n_elec=2, n_elec_ch4=8, n_elec_c2h4=12, molar_vol=24.2, catalyst="Ag",
             fe_max_current_gap_min=20.0, adm_pre_start_min=7, adm_pre_end_min=4,
             adm_filter_mode="median", adm_half_width=10.0, adm_lo=1, adm_hi=100)
    c.update(kw)
    return types.SimpleNamespace(**c)


def _data():
    t0 = pd.Timestamp("2026-01-01 10:00")
    cp = pd.DataFrame({"datetime": t0 + pd.to_timedelta(np.arange(0, 120 * 60, 10), unit="s")})
    cp["I_A"] = np.where(cp["datetime"] < t0 + pd.Timedelta(minutes=60), 0.05, 0.25)
    adm = pd.DataFrame({"LogTime": t0 + pd.to_timedelta(np.arange(-600, 130 * 60, 5), unit="s")})
    adm["LogFlow"] = np.where(adm["LogTime"] < t0 + pd.Timedelta(minutes=100), 20.0, 2.0)
    gc = pd.DataFrame({"Acquired_dt": t0 + pd.to_timedelta([-5, 10, 30, 64, 90, 112], unit="min")})
    gc["y_CO"], gc["y_H2"] = 0.01, 0.001
    for c in ("Ch1_CO_Area", "Ch2_H2_Area", "conc_CO_pct", "conc_H2_pct"):
        gc[c] = 1.0
    return t0, cp, adm, gc


def test_fe_formula_and_flags():
    import fe_core
    t0, cp, adm, gc = _data()
    fe = fe_core.compute_fe(gc, adm, cp, _cfg(), t0, log_fn=lambda *a: None)
    assert not fe.loc[0, "in_CP"] and np.isnan(fe.loc[0, "FE_total"])        # before t0
    n_tot = 20.0 * 1e-3 / 60 / 24.2
    assert np.isclose(fe.loc[2, "FE_CO"], 2 * 96485.0 * n_tot * 0.01 / 0.05 * 100)
    flags = fe["qc_flags"].tolist()
    assert "settling" in flags[1]        # 10 min after the start
    assert flags[2] == ""                # steady
    assert "settling" in flags[3]        # 4 min after the 50 -> 250 mA step
    assert "low_flow" in flags[5]        # outlet flow 2 sccm


def test_exclusion(monkeypatch):
    import fe_core
    t0, cp, adm, gc = _data()
    real = fe_core.qc_settings()
    monkeypatch.setattr(fe_core, "qc_settings", lambda: dict(real, exclude=["low_flow"]))
    fe = fe_core.compute_fe(gc, adm, cp, _cfg(), t0, log_fn=lambda *a: None)
    assert fe.loc[5, "qc_excluded"] and np.isnan(fe.loc[5, "FE_total"])
    assert len(fe_core.fe_cp(fe)) == 4          # 5 points after t0, 1 excluded


def test_current_rule_prefers_window_then_gap():
    import fe_core
    t = pd.Timestamp("2026-01-01 12:00")
    times = np.array([pd.Timestamp("2026-01-01 11:40").value,      # 20 min before
                      pd.Timestamp("2026-01-01 12:04").value], np.int64)
    i, used = fe_core.current_at(t, times, np.array([1.0, 2.0]), 20.0)
    assert i == 2.0                                                 # +4 min is in [-15, +5]
    i, used = fe_core.current_at(t, times[:1], np.array([1.0]), 10.0)
    assert np.isnan(i) and used is None                             # only 20 min away > gap


# ── 1.3: uncertainty, GC delay, performance numbers, exclusion by hand ──────
def _run_fe(monkeypatch, cfg_kw=None, cell_voltage=True, flow_noise=0.0, **settings_kw):
    import fe_core
    import settings
    base = dict(GC_DELAY_MIN=0.0, U_FLOW_METER_PCT=0.0, U_GC_CALIBRATION_PCT=0.0, U_CURRENT_PCT=0.0,
                QC_EXCLUDE_POINTS=[], QC_EXCLUDE=[], QC_MIN_FLOW_SCCM=5.0, QC_MAX_FE_TOTAL=105.0,
                QC_SETTLE_MIN=15.0, QC_STEP_REL=0.2, QC_MAX_I_AGE_MIN=5.0)
    base.update(settings_kw)
    for k, v in base.items():
        monkeypatch.setattr(settings, k, v, raising=False)
    t0 = pd.Timestamp("2026-07-07 12:00:00")
    tc = pd.date_range(t0, periods=600, freq="30s")                       # 5 h of hold samples
    i_a = np.where(tc < t0 + pd.Timedelta(hours=2), 0.25, 0.50)           # step 250 -> 500 mA at 2 h
    cp = pd.DataFrame({"datetime": tc, "I_A": i_a, "I/mA": -i_a * 1000, "<Ewe/V>": -3.0})
    rng = np.random.default_rng(0)
    ta = pd.date_range(t0 - pd.Timedelta(minutes=30), periods=3600, freq="6s")
    adm = pd.DataFrame({"LogTime": ta, "LogFlow": 17.0 + flow_noise * rng.standard_normal(len(ta))})
    tg = pd.date_range(t0 + pd.Timedelta(minutes=23), periods=30, freq="9min")   # one at 14:02
    gc = pd.DataFrame({"Acquired_dt": tg, "Ch1_CO_Area": 1.0, "Ch2_H2_Area": 1.0,
                       "conc_CO_pct": 18.0, "conc_H2_pct": 1.5, "y_CO": 0.18, "y_H2": 0.015})
    acfg = _cfg(electrode_area_cm2=5.0, **(cfg_kw or {}))
    fe = fe_core.compute_fe(gc, adm, cp, acfg, t0, log_fn=lambda s: None, cell_voltage=cell_voltage)
    return fe, gc, cp


def test_performance_numbers(monkeypatch):
    fe, _, _ = _run_fe(monkeypatch)
    r = fe[fe.qc_flags == ""].iloc[0]
    assert r["E_cell_V"] == 3.0 and r["j_mA_cm2"] == pytest.approx(r["I_mA"] / 5.0)
    assert r["j_CO_mA_cm2"] == pytest.approx(r["j_mA_cm2"] * r["FE_CO"] / 100)
    assert r["EE_CO_pct"] == pytest.approx(r["FE_CO"] * 1.333 / 3.0)
    assert r["EE_total_pct"] == pytest.approx((r["FE_CO"] * 1.333 + r["FE_H2"] * 1.229) / 3.0)
    # 2 F E / (FE M) in kWh per kg of CO
    assert r["SEC_CO_kWh_kg"] == pytest.approx(2 * 96485 * 3.0 / (r["FE_CO"] / 100 * 0.02801 * 3.6e6))
    half, _, _ = _run_fe(monkeypatch, cell_voltage=False)                 # half-cell: no cell voltage
    assert "E_cell_V" not in half and "EE_CO_pct" not in half and "j_CO_mA_cm2" in half


def test_uncertainty_combines_in_quadrature(monkeypatch):
    fe, _, _ = _run_fe(monkeypatch)                                       # steady flow and current
    ok = fe[fe.qc_flags == ""]
    assert (ok["u_FE_CO"].abs() < 1e-9).all() and (ok["flow_sd_sccm"] == 0).all()
    fe, _, _ = _run_fe(monkeypatch, U_FLOW_METER_PCT=3.0, U_GC_CALIBRATION_PCT=4.0)
    r = fe[fe.qc_flags == ""].iloc[0]
    assert r["u_FE_CO"] == pytest.approx(r["FE_CO"] * 0.05)               # sqrt(3² + 4²) = 5 %
    # flow error is common to both products, calibration errors are independent
    want = np.sqrt((r["FE_total"] * 0.03) ** 2 + (r["FE_CO"] * 0.04) ** 2 + (r["FE_H2"] * 0.04) ** 2)
    assert r["u_FE_total"] == pytest.approx(want)
    noisy, _, _ = _run_fe(monkeypatch, flow_noise=0.5)                    # scatter in the flow window
    r = noisy[noisy.qc_flags == ""].iloc[3]
    assert r["flow_sd_sccm"] == pytest.approx(0.5, rel=0.4) and r["flow_n"] == 31      # 3 min at 6 s
    # the flow used is a median of n readings: standard error 1.2533 sd / sqrt(n)
    se = 1.2533 * r["flow_sd_sccm"] / np.sqrt(r["flow_n"])
    assert r["u_FE_CO"] == pytest.approx(r["FE_CO"] * se / r["adm_sccm"])


def test_gc_delay_moves_the_current_and_the_cell_time(monkeypatch):
    fe0, gc, _ = _run_fe(monkeypatch)
    fe6, _, _ = _run_fe(monkeypatch, GC_DELAY_MIN=6.0)
    assert "datetime_cell" not in fe0 and "datetime_cell" in fe6
    import fe_core
    assert (fe_core.cell_time(fe0) == fe0["datetime"]).all()
    assert ((fe6["datetime"] - fe_core.cell_time(fe6)) == pd.Timedelta(minutes=6)).all()
    # the injection 2 min after the 250 -> 500 mA step (at 2 h) analysed gas made at 250 mA
    step = pd.Timestamp("2026-07-07 14:00:00")
    j = int((gc["Acquired_dt"] == step + pd.Timedelta(minutes=2)).idxmax())
    assert gc["Acquired_dt"][j] == step + pd.Timedelta(minutes=2)
    assert fe0.loc[j, "I_mA"] == 500 and fe6.loc[j, "I_mA"] == 250
    assert fe6.loc[j, "FE_CO"] == pytest.approx(2 * fe0.loc[j, "FE_CO"])


def test_exclude_one_point_by_hand(monkeypatch):
    fe0, gc, _ = _run_fe(monkeypatch)
    when = gc["Acquired_dt"].iloc[10] + pd.Timedelta(seconds=20)          # close enough to match
    fe, _, _ = _run_fe(monkeypatch, QC_EXCLUDE_POINTS=[
        {"time": str(when), "reason": "GC valve stuck"}, {"time": "2020-01-01 00:00", "reason": "x"}])
    assert fe["qc_excluded"].sum() == 1 and bool(fe.loc[10, "qc_excluded"])
    assert "manual" in fe.loc[10, "qc_flags"] and fe.loc[10, "qc_note"] == "GC valve stuck"
    assert np.isnan(fe.loc[10, "FE_CO"]) and np.isnan(fe.loc[10, "u_FE_CO"]) and np.isnan(fe.loc[10, "EE_CO_pct"])
    assert fe.loc[10, "adm_sccm"] == fe0.loc[10, "adm_sccm"]              # the inputs stay visible
    others = fe.index != 10
    pd.testing.assert_series_equal(fe.loc[others, "FE_CO"], fe0.loc[others, "FE_CO"])
    assert fe_core_parse() == [(pd.Timestamp("2026-07-07 14:32:10"), "why")]


def fe_core_parse():
    import fe_core
    return fe_core.parse_excluded_points(["2026-07-07 14:32:10 | why", {"time": "not a time"}])
