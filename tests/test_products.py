"""The product table, the Cu numbers of the FE calculation, and how the key
numbers and the app follow the main product (CO on Ag, C2H4 on Cu)."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import edra_products as prod  # noqa: E402
from test_fe_core import _cfg, _data  # noqa: E402


def test_product_table_and_main_product():
    assert prod.target("Ag") == "CO" and prod.target("Cu") == "C2H4"
    assert prod.target("CuO nanocubes") == "C2H4" and prod.target(None) == "CO"
    assert prod.C2PLUS == ("C2H4",) and set(prod.C1) == {"CO", "CH4"}
    ag = ["datetime", "FE_CO", "FE_H2", "FE_total"]
    cu = ag + ["FE_CH4", "FE_C2H4"]
    assert prod.present(cu) == ["CO", "H2", "CH4", "C2H4"]
    assert prod.target_of(ag) == "CO" and prod.target_of(cu) == "C2H4"
    assert prod.headline_order(cu) == ["C2H4", "CO", "CH4", "H2"]      # main first, hydrogen last
    assert prod.headline_order(ag) == ["CO", "H2"]
    # electrons, carbon atoms and equilibrium cell voltage of each product
    e = {k: (p.electrons, p.carbons, p.e0_cell) for k, p in prod.PRODUCTS.items()}
    assert e == {"CO": (2, 1, 1.333), "H2": (2, 0, 1.229), "CH4": (8, 1, 1.060), "C2H4": (12, 2, 1.150)}
    assert len({p.color for p in prod.PRODUCTS.values()}) == 4


def test_derived_numbers_of_one_point():
    d = prod.add_derived(dict(FE_CO=20.0, FE_CH4=5.0, FE_C2H4=50.0, y_CO=0.010, y_CH4=0.002, y_C2H4=0.004))
    assert d["FE_CO2RR"] == 75.0 and d["C2_C1_ratio"] == 2.0
    assert np.isclose(d["S_C2H4_pct"], 100 * 0.008 / 0.020)          # 2 C per C2H4
    assert np.isnan(prod.add_derived(dict(FE_CO=0.0, FE_CH4=0.0, FE_C2H4=0.0,
                                          y_CO=0.0, y_CH4=0.0, y_C2H4=0.0))["C2_C1_ratio"])
    assert prod.add_derived(dict(FE_CO=20.0, FE_CH4=np.nan, FE_C2H4=5.0)) == {}


def _cu_fe(**cfg):
    import fe_core
    t0, cp, adm, gc = _data()
    cp["<Ewe/V>"] = -3.0
    gc["y_CH4"], gc["y_C2H4"] = 0.0002, 0.003
    for c in ("Ch1_CH4_Area", "Ch1_C2H4_Area", "conc_CH4_pct", "conc_C2H4_pct"):
        gc[c] = 1.0
    acfg = _cfg(catalyst="Cu", electrode_area_cm2=5.0, **cfg)
    return fe_core.compute_fe(gc, adm, cp, acfg, t0, log_fn=lambda *a: None), gc


def test_cu_run_counts_hydrocarbons_and_gets_the_c2h4_numbers():
    fe, gc = _cu_fe()
    r = fe.loc[2]                                           # 50 mA, 20 sccm, steady
    n_tot = 20.0 * 1e-3 / 60 / 24.2
    fe_c2 = 12 * 96485.0 * n_tot * 0.003 / 0.05 * 100
    fe_ch4 = 8 * 96485.0 * n_tot * 0.0002 / 0.05 * 100
    assert np.isclose(r["FE_C2H4"], fe_c2) and np.isclose(r["FE_CH4"], fe_ch4)
    assert np.isclose(r["FE_total"], r["FE_CO"] + r["FE_H2"] + fe_ch4 + fe_c2)
    assert np.isclose(r["FE_CO2RR"], r["FE_CO"] + fe_ch4 + fe_c2)
    assert np.isclose(r["C2_C1_ratio"], fe_c2 / (r["FE_CO"] + fe_ch4))
    assert np.isclose(r["S_C2H4_pct"], 100 * 2 * 0.003 / (0.01 + 0.0002 + 2 * 0.003))
    assert np.isclose(r["EE_C2H4_pct"], fe_c2 * 1.150 / 3.0)
    assert np.isclose(r["SEC_C2H4_kWh_kg"], 12 * 96485.0 * 3.0 / (fe_c2 / 100 * 28.054e-3 * 3.6e6))
    assert np.isclose(r["j_C2H4_mA_cm2"], 10.0 * fe_c2 / 100)
    # an Ag run of the same data has none of these columns
    import fe_core
    t0, cp, adm, gc2 = _data()
    ag = fe_core.compute_fe(gc2, adm, cp, _cfg(), t0, log_fn=lambda *a: None)
    assert not {"FE_C2H4", "FE_CO2RR", "C2_C1_ratio", "EE_C2H4_pct"} & set(ag.columns)


def test_excluded_point_loses_the_cu_numbers_too(monkeypatch):
    import fe_core
    real = fe_core.qc_settings()
    monkeypatch.setattr(fe_core, "qc_settings", lambda: dict(real, exclude=["low_flow"]))
    fe, _ = _cu_fe()
    bad = fe.loc[5]                                         # outlet flow 2 sccm
    assert bad["qc_excluded"]
    assert all(np.isnan(bad[c]) for c in ("FE_C2H4", "FE_CO2RR", "C2_C1_ratio", "S_C2H4_pct", "EE_C2H4_pct"))


def test_engine_averages_leave_flagged_points_out():
    import edra_analysis as ca
    fe = pd.DataFrame({"FE_CO": [10.0, 20.0, 30.0, 0.0], "qc_flags": ["settling", "", np.nan, "stale_current"]})
    assert ca.unflagged(fe)["FE_CO"].tolist() == [20.0, 30.0]
    assert len(ca.unflagged(fe.drop(columns="qc_flags"))) == 4


def _run_folder(tmp_path, cu: bool, name="exp/2026-01-01_120000", scale=1.0):
    run = tmp_path / name
    figs = run / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    t = pd.date_range("2026-01-01 12:00", periods=8, freq="12min")
    df = pd.DataFrame({"datetime": t, "in_CP": True, "I_mA": 500.0, "adm_sccm": 45.0,
                       "FE_CO": np.linspace(26, 10, 8) * scale, "FE_H2": np.linspace(10, 45, 8),
                       "j_mA_cm2": 100.3, "E_cell_V": 2.8,
                       "qc_flags": ["settling"] + [""] * 6 + ["stale_current"]})
    if cu:
        df["FE_CH4"] = 0.1
        df["FE_C2H4"] = [12, 26, 33, 35, 30, 25, 22, 0.0]
        df["y_CO"], df["y_CH4"], df["y_C2H4"] = 0.01, 0.0001, 0.004
        df["FE_total"] = df[["FE_CO", "FE_H2", "FE_CH4", "FE_C2H4"]].sum(axis=1)
        extra = pd.DataFrame([prod.add_derived(r) for r in df.to_dict("records")])
        df = pd.concat([df, extra], axis=1)
        df["j_C2H4_mA_cm2"] = df["FE_C2H4"] * 1.003
        df["EE_C2H4_pct"] = df["FE_C2H4"] * 1.150 / 2.8
    else:
        df["FE_total"] = df["FE_CO"] + df["FE_H2"]
    df.to_csv(figs / "101_FE_calculation.csv", index=False)
    (run / "settings_used.yaml").write_text("experiment:\n  CATALYST: %s\n" % ("Cu" if cu else "Ag"))
    (run / "run_info.json").write_text(json.dumps({"degraded": [], "t0": "2026-01-01 12:00:00"}))
    (run / "experiment.yaml").write_text("operator: Dom\ncatalyst: %s\n" % ("Cu" if cu else "Ag"))
    return run


def test_key_numbers_follow_the_main_product(tmp_path):
    from edra import compare
    cu = compare.metrics(_run_folder(tmp_path, True))
    assert cu["target"] == "C2H4" and compare.target_of(cu) == "C2H4"
    good = [26, 33, 35, 30, 25, 22]                          # unflagged points only
    assert np.isclose(cu["FE_C2H4_mean"], np.mean(good)) and cu["FE_C2H4_max"] == 35
    assert "FE_C2H4_first2h" in cu and "FE_CO_first2h" not in cu
    # ratios of a run are ratios of the means, not means of the point ratios
    assert np.isclose(cu["C2_C1_ratio_mean"], cu["FE_C2H4_mean"] / (cu["FE_CO_mean"] + cu["FE_CH4_mean"]))
    assert np.isclose(cu["S_C2H4_pct_mean"], 100 * 2 * 0.004 / (0.01 + 0.0001 + 2 * 0.004))
    assert np.isclose(cu["FE_CO2RR_mean"], cu["FE_CO_mean"] + cu["FE_CH4_mean"] + cu["FE_C2H4_mean"])
    assert compare.LABELS["FE_C2H4_max"] == "Peak FE C₂H₄ (%)"
    ag = compare.metrics(_run_folder(tmp_path, False, "ag/2026-01-01_120000"))
    assert ag["target"] == "CO" and "FE_CO_first2h" in ag and "FE_C2H4_mean" not in ag
    assert compare.target_of({"FE_CO_mean": 80.0}) == "CO"   # a run from an older version
    assert all(k in compare.LABELS for k in list(cu) + list(ag) if not k.startswith("_"))


def test_catalyst_setting_is_checked_against_the_experiment(tmp_path):
    from edra import config, data_check, metadata
    exp = tmp_path / "exp"
    (exp / "EC").mkdir(parents=True)
    metadata.save(exp, {"catalyst": "Cu nanoparticles"})
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(exp)
    rep = data_check.inspect(v)
    assert any("catalyst” is Ag" in w and "Cu nanoparticles" in w for w in rep.warnings)
    v["CATALYST"] = "Cu"
    assert not any("catalyst”" in w for w in data_check.inspect(v).warnings)
    # no experiment details, but the GC itself shows C2H4
    metadata.path_for(exp).unlink()
    (exp / "GC").mkdir()

    def gc_file(name, when, co, h2, ch4, c2h4, own="1.361"):
        """A raw GC export: the areas, and next to them the GC software's own concentration."""
        (exp / "GC" / name).write_text(
            f"[Header]\n\n[Sample Information]\nAcquired\t{when}\nSample Type\t1:Standard\n\n"
            "[Compound Results(Ch1)]\n# of IDs\t3\nID#\tName\tR.Time\tArea\tHeight\tConc.\n"
            f"1\tCO\t3.7\t{co}\t10\t2.1\n2\tCH4\t5.1\t{ch4}\t10\t{own}\n"
            f"3\tC2H4\t6.5\t{c2h4}\t552024\t{own}\n\n"
            "[Compound Results(Ch2)]\n# of IDs\t1\nID#\tName\tR.Time\tArea\tHeight\tConc.\n"
            f"1\tH2\t5.6\t{h2}\t10\t1.0\n\n[Group Results(Ch1)]\n", encoding="utf-8")
    v["CATALYST"] = "Ag"
    slope = {k: float(v[f"GC_SLOPE_{k}"]) for k in ("CO", "H2", "CH4", "C2H4")}
    # 2 % CO, 1 % H2 and 1.2 % C2H4 by the app's slopes: 12 e- each, so most of the electrons
    gc_file("a_001.txt", "07/07/2026 10:00:00 AM", 2 * slope["CO"], slope["H2"], 0, 1.2 * slope["C2H4"])
    rep = data_check.inspect(v)
    hc = data_check.gc_hydrocarbons(rep, v)
    assert hc["C2H4"] == pytest.approx(1.2) and hc["share"] == pytest.approx(100 * 14.4 / (4 + 2 + 14.4))
    w = next(w for w in rep.warnings if "Cu catalyst?" in w)
    assert "1.2 % C₂H₄" in w and "about 71 % of the Faradaic efficiency" in w and "Settings → 2" in w
    # traces: 0.03 % C2H4 and 0.04 % CH4 next to 6 % CO and 8 % H2. The GC software's own
    # number next to them (0.48, of a calibration that does not apply) is not what is quoted.
    gc_file("a_001.txt", "07/07/2026 10:00:00 AM", 6 * slope["CO"], 8 * slope["H2"],
            0.04 * slope["CH4"], 0.03 * slope["C2H4"], own="0.478")
    rep = data_check.inspect(v)
    w = next(w for w in rep.warnings if "small CH₄ and C₂H₄ peaks" in w)
    assert "0.03 % C₂H₄ and 0.04 % CH₄" in w and "at most about 2 % of the Faradaic efficiency" in w
    assert "Nothing needs to be changed for an Ag cathode" in w and "0.48" not in w
    # peaks of a few ppm are noise, however little else is in the injection
    gc_file("a_001.txt", "07/07/2026 10:00:00 AM", 0.05 * slope["CO"], 0.02 * slope["H2"],
            0.004 * slope["CH4"], 0.003 * slope["C2H4"])
    rep = data_check.inspect(v)
    assert data_check.gc_hydrocarbons(rep, v)["share"] == 0 and not any("C₂H₄" in w for w in rep.warnings)
    v["CATALYST"] = "Cu"
    assert not any("C₂H₄" in w for w in data_check.inspect(v).warnings)


def test_gc_span_of_raw_files_follows_the_injections_not_the_names(tmp_path):
    """A GC sequence stopped and started again gives a second series of file names that
    sorts before the first: the span is that of all injections."""
    from edra import config, data_check
    exp = tmp_path / "exp"
    (exp / "GC").mkdir(parents=True)
    (exp / "EC").mkdir()

    def gc_file(name, when):
        (exp / "GC" / name).write_text(
            "[Header]\nApplication Name\tLabSolutions\n\n[Sample Information]\n"
            f"Operator Name\tSystem Administrator\nAcquired\t{when}\nSample ID\t1\n", encoding="utf-8")
    gc_file("run_30092026_001.txt", "30/09/2026 8:43:43 AM")          # the first start
    for i, when in enumerate(("8:50:35 AM", "8:57:30 AM", "11:29:54 AM", "1:05:00 PM"), start=1):
        gc_file(f"run-1_30092026_{i:03d}.txt", f"30/09/2026 {when}")  # started again: names sort first
    (exp / "GC" / "notes.txt").write_text("not a GC export\n", encoding="utf-8")
    v = config.load()
    v["EXPERIMENT_FOLDER"] = str(exp)
    rep = data_check.inspect(v)
    gc = rep.sources["gc"]
    assert rep.gc_mode == "raw" and gc.n == 6 and len(gc.times) == 5
    assert f"{gc.start:%H:%M:%S}" == "08:43:43" and f"{gc.end:%H:%M:%S}" == "13:05:00"
    assert gc.files[0].name == "run_30092026_001.txt" and gc.files[-1].name == "notes.txt"
    assert "1 without an acquisition time" in gc.note
    assert data_check.gc_times(rep) == gc.times == sorted(gc.times)
    assert data_check.gc_acquired(exp / "GC" / "notes.txt") is None
    # a UTF-16 export is read as well
    (exp / "GC" / "wide.txt").write_bytes("[Sample Information]\r\nAcquired\t30/09/2026 2:00:00 PM\r\n".encode("utf-16"))
    assert f"{data_check.gc_acquired(exp / 'GC' / 'wide.txt'):%H:%M}" == "14:00"


def test_methods_text_names_the_hydrocarbons(tmp_path):
    from edra import config, report
    run = _run_folder(tmp_path, True)
    v = config.load()
    v["CATALYST"] = "Cu"
    config.save(v, run / "settings_used.yaml")
    txt = report.methods_text(run)
    assert "CO, H₂, CH₄ and C₂H₄" in txt and "12 for C₂H₄" in txt and "ethanol" in txt
    assert f"C₂H₄ {v['GC_SLOPE_C2H4']:,.0f}" in txt
    v["CATALYST"] = "Ag"
    config.save(v, run / "settings_used.yaml")
    txt = report.methods_text(run)
    assert "CO and H₂ were" in txt and "ethanol" not in txt


def test_ratio_of_a_set_of_points_is_the_ratio_of_the_means():
    df = pd.DataFrame({"FE_CO": [1.0, 30.0], "FE_CH4": [0.0, 0.0], "FE_C2H4": [20.0, 30.0],
                       "y_CO": [0.001, 0.03], "y_CH4": [0.0, 0.0], "y_C2H4": [0.004, 0.006]})
    r = prod.of_means(df)
    assert np.isclose(r["C2_C1_ratio"], 25.0 / 15.5)             # not (20 + 1) / 2 = 10.5
    assert np.isclose(r["S_C2H4_pct"], 100 * 2 * 0.005 / (0.0155 + 2 * 0.005))
    assert prod.of_means(df[["FE_CO"]]) == {} and prod.of_means(df.iloc[0:0]) == {}
