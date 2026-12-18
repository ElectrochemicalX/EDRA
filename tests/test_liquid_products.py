"""Liquid products entered per experiment: FE from an amount and the charge
passed, the combined product balance, and how the app carries them."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import edra_products as prod  # noqa: E402
import liquid_products as LP  # noqa: E402
from test_products import _run_folder  # noqa: E402

F = 96485.0


def test_liquid_table_and_names():
    e = {k: (q.electrons, q.carbons) for k, q in prod.LIQUIDS.items()}
    assert e["formate"] == (2, 1) and e["methanol"] == (6, 1) and e["acetate"] == (8, 2)
    assert e["ethanol"] == (12, 2) and e["acetaldehyde"] == (10, 2) and e["propanol"] == (18, 3)
    for name, key in [("EtOH", "ethanol"), ("n-Propanol", "propanol"), ("1-propanol", "propanol"),
                      ("acetic acid", "acetate"), ("Formate", "formate"), ("Ethylene glycol", "ethylene_glycol"),
                      ("  ethanol ", "ethanol")]:
        assert prod.liquid(name).key == key, name
    assert prod.liquid("glycerol") is None and prod.liquid(None) is None
    assert prod.liquid_label("FE_liq_propanol") == "n-Propanol"
    assert prod.liquid_label("FE_liq_C2plus") == "C₂₊ liquids"
    assert set(prod.SPLIT_ORDER) >= set(prod.LIQUID_GROUP_COLORS)


def test_entries_are_checked_one_by_one():
    good, bad = LP.clean([
        {"product": "ethanol", "fe_pct": 12.0},
        {"product": "acetate", "amount_umol": 35.0},
        {"product": "formate", "conc_mM": 1.2, "volume_mL": 25},
        {"product": "glycolaldehyde", "amount_umol": 4.0, "electrons": 8, "carbons": 2},
        {"product": "glycerol", "amount_umol": 3.0},            # unknown, no electrons
        {"product": "methanol"},                                # no number
        {"product": "EtOH", "fe_pct": 1.0},                     # ethanol again
        {"product": "propanol", "fe_pct": 400},                 # impossible
        {"product": "acetone", "conc_mM": -1, "volume_mL": 5},
        "ethanol 12",
    ])
    assert [e["key"] for e in good] == ["ethanol", "acetate", "formate", "glycolaldehyde"]
    assert good[2]["amount_umol"] == pytest.approx(30.0) and good[2]["source"] == "concentration x volume"
    assert good[3]["electrons"] == 8 and good[3]["carbons"] == 2
    assert len(bad) == 6
    assert any("glycerol" in b and "electrons" in b for b in bad)
    assert any("twice" in b for b in bad) and any("outside 0 to 150" in b for b in bad)


def _current(hours=1.0, amps=0.5, step_s=10, gaps=()):
    t0 = pd.Timestamp("2026-01-01 10:00")
    t = t0 + pd.to_timedelta(np.arange(0, hours * 3600 + 1, step_s), unit="s")
    cp = pd.DataFrame({"datetime": t, "I_A": -amps})          # reduction current: negative
    for a, b in gaps:                                         # minutes without samples
        cp = cp[~((cp["datetime"] > t0 + pd.Timedelta(minutes=a)) & (cp["datetime"] < t0 + pd.Timedelta(minutes=b)))]
    return cp


def test_charge_bridges_an_impedance_sweep_but_not_a_long_pause():
    assert LP.charge_passed(_current())["Q_C"] == pytest.approx(1800.0)
    sweep = LP.charge_passed(_current(gaps=[(20, 25)]))       # 5 min without samples, current on
    assert sweep["Q_C"] == pytest.approx(1800.0) and sweep["n_gaps"] == 0
    pause = LP.charge_passed(_current(gaps=[(20, 50)]))       # 30 min: not counted, and said so
    assert pause["Q_C"] == pytest.approx(1800.0 - 0.5 * 30 * 60) and pause["n_gaps"] == 1
    assert pause["gap_min"] == pytest.approx(30.0)
    assert np.isnan(LP.charge_passed(None)["Q_C"]) and np.isnan(LP.charge_passed(_current().iloc[:1])["Q_C"])


def test_fe_from_amount_and_back():
    entries, _ = LP.clean([{"product": "ethanol", "amount_umol": 60.0}, {"product": "propanol", "fe_pct": 3.5}])
    liq = LP.compute(entries, 1908.0).set_index("key")
    assert liq.loc["ethanol", "FE_pct"] == pytest.approx(12 * F * 60e-6 / 1908.0 * 100)
    # an FE that was entered is kept, and the amount it stands for is given
    assert liq.loc["propanol", "FE_pct"] == 3.5
    assert liq.loc["propanol", "amount_umol"] == pytest.approx(0.035 * 1908.0 / (18 * F) * 1e6)
    assert liq.loc["ethanol", "carbon_class"] == "C2+"
    no_q = LP.compute(entries, np.nan).set_index("key")
    assert np.isnan(no_q.loc["ethanol", "FE_pct"]) and no_q.loc["propanol", "FE_pct"] == 3.5


def test_combined_balance():
    entries, _ = LP.clean([{"product": "ethanol", "fe_pct": 10.0}, {"product": "acetate", "fe_pct": 2.0},
                           {"product": "formate", "fe_pct": 1.0}])
    liq = LP.compute(entries, 1000.0)
    s = LP.combine(liq, dict(FE_CO=15.0, FE_H2=30.0, FE_CH4=1.0, FE_C2H4=30.0, FE_total=76.0))
    assert s["FE_liquid_total"] == 13.0 and s["FE_liq_C2plus"] == 12.0 and s["FE_liq_C1"] == 1.0
    assert s["FE_total_all"] == 89.0 and s["FE_C2plus"] == 42.0 and s["FE_C1"] == 17.0
    assert s["C2plus_C1_ratio"] == pytest.approx(42.0 / 17.0)
    # without gas FE only the liquid sums are given
    assert set(LP.combine(liq, {})) == {"FE_liquid_total", "FE_liq_C2plus", "FE_liq_C1"}
    # an Ag run with formate: no C2H4, the ratio is 0
    ag = LP.combine(liq.iloc[2:], dict(FE_CO=80.0, FE_H2=8.0, FE_total=88.0))
    assert ag["FE_total_all"] == 89.0 and ag["FE_C2plus"] == 0.0 and ag["C2plus_C1_ratio"] == 0.0


def test_run_writes_the_tables_and_warns(tmp_path, monkeypatch):
    fe = pd.DataFrame({"FE_CO": [16.0, 10.0], "FE_H2": [30.0, 0.0], "FE_CH4": [0.0, 0.0],
                       "FE_C2H4": [30.0, 0.0], "FE_total": [76.0, 10.0], "qc_flags": ["", "stale_current"]})
    R = {"cp_all": _current(), "fe_cp": fe}
    items = [{"product": "ethanol", "amount_umol": 20.0}, {"product": "nonsense", "amount_umol": 1.0}]
    monkeypatch.setattr(LP, "_cfg", lambda k, d: items if k == "LIQUID_PRODUCTS" else d)
    log = []
    out = LP.run(R, str(tmp_path), log.append)
    fe_et = 12 * F * 20e-6 / 1800.0 * 100
    assert out["products"][0]["FE_pct"] == pytest.approx(fe_et) and out["charge_C"] == pytest.approx(1800.0)
    assert out["gas_mean"]["FE_C2H4"] == 30.0                        # the flagged point is left out
    assert out["summary"]["FE_total_all"] == pytest.approx(76.0 + fe_et)
    assert any("[warn] liquid products: 'nonsense'" in s for s in log)
    saved = json.loads((tmp_path / "104_liquid_products.json").read_text())
    assert saved["summary"]["FE_C2plus"] == pytest.approx(30.0 + fe_et)
    assert pd.read_csv(tmp_path / "104_liquid_products.csv")["product"].tolist() == ["Ethanol"]
    # more than 105 % in all is reported
    monkeypatch.setattr(LP, "_cfg", lambda k, d: [{"product": "ethanol", "fe_pct": 40.0}] if k == "LIQUID_PRODUCTS" else d)
    log.clear()
    LP.run(R, str(tmp_path), log.append)
    assert any("[warn] gas and liquid products together give 116 % FE" in s for s in log)
    # nothing entered: nothing written, nothing said
    monkeypatch.setattr(LP, "_cfg", lambda k, d: d)
    assert LP.run(R, str(tmp_path / "none"), log.append) is None and not (tmp_path / "none").exists()


def test_experiment_list_round_trip_and_settings_check(tmp_path):
    from edra import config, metadata
    assert metadata.liquids(tmp_path) == {"products": [], "note": ""}
    rows = [{"product": "Ethanol", "conc_mM": 2.0, "volume_mL": 30.0}, {"product": "Acetate", "fe_pct": 1.5},
            {"product": "", "fe_pct": 3.0}, {"product": "Formate"}]           # the last two are dropped
    p = metadata.save_liquids(tmp_path, rows, "NMR of the anolyte")
    got = metadata.liquids(tmp_path)
    assert got["products"] == rows[:2] and got["note"] == "NMR of the anolyte" and p.name == "liquid_products.yaml"
    metadata.save_liquids(tmp_path, [])
    assert not p.exists()
    v = config.load()
    assert v["LIQUID_PRODUCTS"] == [] and "LIQUID_PRODUCTS" not in config.changed_from_defaults(v)
    v["LIQUID_PRODUCTS"] = rows[:2]
    assert not [e for e in config.check(v, check_paths=False).errors if "LIQUID" in e]
    v["LIQUID_PRODUCTS"] = [{"product": "glycerol", "amount_umol": 3}, {"product": "acetate"}]
    errs = [e for e in config.check(v, check_paths=False).errors if "LIQUID" in e]
    assert len(errs) == 2 and "glycerol" in errs[0] and "acetate needs" in errs[1]


def _with_liquids(run, fe=(("ethanol", "Ethanol", 12, 2, 10.0), ("formate", "Formate", 2, 1, 1.0))):
    liq = pd.DataFrame([dict(key=k, product=n, electrons=e, carbons=c, carbon_class="C2+" if c > 1 else "C1",
                             source="FE entered", amount_umol=None, FE_pct=v) for k, n, e, c, v in fe])
    good = pd.read_csv(run / "figures" / "101_FE_calculation.csv")
    good = good[good["qc_flags"].isna()]
    gas = {c: float(good[c].mean()) for c in ("FE_CO", "FE_H2", "FE_CH4", "FE_C2H4", "FE_total")}
    payload = dict(products=json.loads(liq.to_json(orient="records")), charge_C=1800.0,
                   gas_mean=gas, summary=LP.combine(liq, gas))
    (run / "figures" / "104_liquid_products.json").write_text(json.dumps(payload))
    return payload


def test_key_numbers_and_figures_carry_the_liquids(tmp_path):
    from edra import compare, compare_figs as CF
    a = _run_folder(tmp_path, True, "011126_S0_B1_R0_Dom/2026-01-01_120000")
    b = _run_folder(tmp_path, True, "011126_S1_B1_R0_Dom/2026-01-01_120000", scale=1.3)
    pay = _with_liquids(a)
    m = compare.metrics(a)
    assert m["n_liquid"] == 2 and m["FE_liq_ethanol"] == 10.0 and m["FE_liquid_total"] == 11.0
    assert m["FE_C2plus"] == pytest.approx(m["FE_C2H4_mean"] + 10.0)
    assert m["FE_total_all"] == pytest.approx(m["FE_total_mean"] + 11.0)
    assert all(k in compare.LABELS for k in m if not k.startswith("_"))
    assert "FE_liquid_total" not in compare.metrics(b)

    runs = CF.load_runs([dict(path=str(a)), dict(path=str(b))])
    assert runs[0].liquid == {"ethanol": (10.0, 2), "formate": (1.0, 1)} and runs[1].liquid is None
    assert {"FE_liq_ethanol", "FE_liq_C2plus", "FE_C2plus", "FE_total_all"} <= CF.available(runs)
    st = CF.stats(runs, ["FE_liq_ethanol", "FE_liq_C2plus", "FE_liq_C1", "FE_C2plus", "C2plus_C1_ratio"],
                  level=100.0).set_index(["label", "quantity"])
    la, lb = runs[0].label, runs[1].label
    assert st.loc[(la, "FE_liq_ethanol"), "mean"] == 10.0 and np.isnan(st.loc[(la, "FE_liq_ethanol"), "max"])
    assert st.loc[(la, "FE_C2plus"), "mean"] == pytest.approx(pay["summary"]["FE_C2plus"])
    assert st.loc[(la, "C2plus_C1_ratio"), "mean"] == pytest.approx(pay["summary"]["C2plus_C1_ratio"])
    assert st.loc[(lb, "FE_liq_ethanol"), "n"] == 0 and np.isnan(st.loc[(lb, "FE_C2plus"), "mean"])
    # no points chosen: no liquid value either
    assert CF.stats(runs, ["FE_liq_ethanol"], level=250.0)["n"].sum() == 0

    items = [dict(path=str(a)), dict(path=str(b))]
    fig, tab = CF.build(dict(kind="product_split", runs=items, level=100.0, quantities=list(prod.SPLIT_ORDER)))
    CF.close(fig)
    t = tab.set_index(["series", "quantity"])
    assert t.loc[(la, "FE_liq_C2plus"), "mean"] == 10.0 and t.loc[(la, "FE_liq_C2plus"), "name"] == "C₂₊ liquids"
    q = ["FE_CO", "FE_C2H4", "FE_liq_ethanol", "FE_liq_formate"]
    fig, _ = CF.build(dict(kind="product_bars", runs=items, level=100.0, quantities=q))
    try:
        avg, peak = fig.axes[0], fig.axes[1]
        assert [t.get_text() for t in avg.get_xticklabels()] == ["CO", "C$_{2}$H$_{4}$", "Ethanol", "Formate"]
        assert len(peak.get_xticklabels()) == 2            # a run average has no peak
    finally:
        CF.close(fig)
    # liquids have no time course
    fig, tab = CF.build(dict(kind="over_time", runs=items, quantities=["FE_C2H4", "FE_liq_ethanol"]))
    CF.close(fig)
    assert "FE_liq_ethanol" not in tab.columns
    with pytest.raises(CF.FigureError):
        CF.build(dict(kind="over_time", runs=items, quantities=["FE_liq_ethanol"]))


def test_editor_rows_and_methods_text(tmp_path):
    from edra import config, report
    from edra.ui import workflow
    table = pd.DataFrame({"Product": ["Ethanol", "Acetate", None, "Formate"],
                          "FE (%)": [np.nan, 1.5, 2.0, np.nan], "Amount (µmol)": [np.nan] * 4,
                          "Concentration (mM)": [2.0, np.nan, np.nan, np.nan],
                          "Volume (mL)": [30.0, np.nan, np.nan, np.nan]})
    assert workflow.liquid_rows(table) == [{"product": "Ethanol", "conc_mM": 2.0, "volume_mL": 30.0},
                                           {"product": "Acetate", "fe_pct": 1.5}]
    # the same list with another spelling of a product is not a change to save
    assert workflow._same_liquids([{"product": "Ethanol", "conc_mM": 2.0, "volume_mL": 30}],
                                  [{"product": "EtOH", "volume_mL": 30.0, "conc_mM": 2}])
    assert not workflow._same_liquids([{"product": "Ethanol", "fe_pct": 2.0}], [{"product": "Ethanol", "fe_pct": 2.1}])
    assert not workflow._same_liquids([{"product": "Ethanol", "fe_pct": 2.0}], [])
    run = _run_folder(tmp_path, True)
    v = config.load()
    v["CATALYST"] = "Cu"
    config.save(v, run / "settings_used.yaml")
    assert "Only gas products were quantified" in report.methods_text(run)
    _with_liquids(run)
    txt = report.methods_text(run)
    assert "Liquid products (Ethanol 10.0 %, Formate 1.0 %) were quantified separately" in txt
    assert "Only gas products" not in txt and "C₂₊/C₁ ratio" in txt


def test_pages_show_the_liquids(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from edra import batch, metadata, runner
    from test_app_pages import _script
    res = tmp_path / "results"
    run = _run_folder(res, True, "191126_N1_B1_R1_Dom/2026-01-01_120000")
    _with_liquids(run)
    from edra import config
    v = config.load()
    v["CATALYST"] = "Cu"
    config.save(v, run / "settings_used.yaml")               # a real run has all its settings
    monkeypatch.setattr(runner, "RESULTS_DIR", res)
    monkeypatch.setattr(batch, "BATCH_DIR", res / "_batch")
    monkeypatch.setattr(batch, "QUEUE", res / "_batch" / "queue.json")
    monkeypatch.setattr(batch, "LOCK", res / "_batch" / "worker.pid")
    from edra.ui import common
    monkeypatch.setattr(common, "STATE_FILE", res / "_app_state.json")   # not the user's recent folders
    at = AppTest.from_function(_script, args=("Results",), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("With the liquid products" in m.value for m in at.markdown)
    labels = {m.label: m.value for m in at.metric}
    assert labels["FE liquids"] == "11.0 %" and "FE C₂₊" in labels and "FE total (gas + liquid)" in labels
    # the Data page offers the editor and shows what the experiment already has
    exp = tmp_path / "exp"
    (exp / "EC").mkdir(parents=True)
    metadata.save_liquids(exp, [{"product": "Ethanol", "fe_pct": 12.0}], "NMR")
    at = AppTest.from_function(_script, args=("Data",), default_timeout=180)
    cfg = config.load()
    cfg["EXPERIMENT_FOLDER"] = str(exp)
    for k, val in dict(cfg=cfg, source="test", gen=0, last_run=None).items():
        at.session_state[k] = val
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(e.label == "Liquid products (NMR, HPLC) · 1 entered" for e in at.expander)
    shown = [d.value for d in at.dataframe if "Product" in getattr(d.value, "columns", [])]
    assert shown and shown[0]["Product"].tolist() == ["Ethanol"] and shown[0]["FE (%)"].tolist() == [12.0]
    assert [i.value for i in at.text_input if i.label == "Note"] == ["NMR"]


def test_liquids_stay_with_their_experiment(tmp_path, monkeypatch):
    """Settings loaded from another run must not bring that run's liquids along,
    and the experiment's own file wins over a list in the settings."""
    import streamlit as st
    from edra import config
    from edra.ui import common
    v = config.load()
    v["LIQUID_PRODUCTS"] = [{"product": "ethanol", "fe_pct": 12.0}]
    monkeypatch.setattr(common, "ss", type("S", (), {"gen": 0})())
    common.replace_values(v, "run 2026-01-01")
    assert common.ss.cfg["LIQUID_PRODUCTS"] == [] and v["LIQUID_PRODUCTS"]      # the caller's dict is untouched
    assert common.ss.gen == 1 and common.ss.source == "run 2026-01-01"
