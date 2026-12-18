"""Explore page back end: common time axes, plot specs, rendering, redraw."""
import pandas as pd
import pytest

from edra import datasets as D, plotting as P


def _ds(df, key="t"):
    return {key: D.Dataset(key, key, "g", None, df, "", D._numeric(df))}


def test_time_bases_land_on_one_clock():
    ck = {"acq": pd.Timestamp("2026-01-01 12:00"), "elec": pd.Timestamp("2026-01-01 12:30"),
          "hold": pd.Timestamp("2026-01-01 13:00")}
    a = D._add_time(pd.DataFrame({"h": [1.0]}), ("acq_h", "h"), ck)      # 13:00
    b = D._add_time(pd.DataFrame({"h": [0.0]}), ("hold_h", "h"), ck)     # 13:00
    c = D._add_time(pd.DataFrame({"t": ["2026-01-01 13:00"]}), ("abs", "t"), ck)
    for df in (a, b, c):
        assert df[D.T_ABS].iloc[0] == pd.Timestamp("2026-01-01 13:00")
        assert df[D.T_H].iloc[0] == pytest.approx(0.5)


def test_the_clock_of_a_run_whose_data_folder_was_moved(tmp_path):
    """A run records where its EC-Lab files were. When they are no longer there,
    the start of the acquisition comes from the run's own tables, so that every
    table still lands on the clock of the electrolysis (and the page of
    publication figures opens)."""
    run = tmp_path / "exp" / "2026-01-01_120000"
    figs = run / "figures"
    figs.mkdir(parents=True)
    (run / "settings_used.yaml").write_text(
        "data:\n  MPT_FILES: ['" + (tmp_path / "moved" / "a_01_CP_C01.mpt").as_posix() + "']\n", encoding="utf-8")
    # the acquisition began at 12:00; the first file under load began 0.5 h into it
    pd.DataFrame({"file": ["a_01_CP_C01.mpt"] * 3 + ["a_02_CP_C01.mpt"] * 2,
                  "segment": "hold", "elapsed_h": [0.5, 0.75, 1.0, 1.5, 2.0],
                  "E_V": -3.0, "I_mA": -500.0}).to_csv(figs / "452_raw_VI_hold.csv", index=False)
    pd.DataFrame({"file": ["a_01_CP_C01.mpt", "a_01_CP_C01.mpt", "a_02_CP_C01.mpt"],
                  "t_start": ["2026-01-01 12:30:00", "2026-01-01 12:45:00", "2026-01-01 13:30:00"],
                  "kind": "load"}).to_csv(figs / "401_holds.csv", index=False)
    ck = D.clocks(run)
    assert ck["acq"] == pd.Timestamp("2026-01-01 12:00") and ck["elec"] == pd.Timestamp("2026-01-01 12:30")
    vi = D.load_one(run, "vi_hold")
    assert list(vi.df[D.T_H]) == pytest.approx([0.0, 0.25, 0.5, 1.0, 1.5])
    # nothing to go by: no clock, and the table is given as it is
    (figs / "401_holds.csv").unlink()
    assert "acq" not in D.clocks(run) and D.T_H not in D.load_one(run, "vi_hold").df.columns


def test_from_columns_layers_range_and_groups():
    df = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "y": [1, 2, 3, 4, 5, 6], "z": [9, 8, 7, 6, 5, 4],
                       "cyc": [1, 1, 1, 2, 2, 2]})
    data = _ds(df)
    spec = P.from_columns([dict(dataset="t", x="x", ys=["y"]),
                           dict(dataset="t", x="x", ys=["z"], axis="y2")], data, xrange=(1, 4))
    assert [t.axis for t in spec.traces] == ["y", "y2"]
    assert spec.traces[0].x == [1, 2, 3, 4]
    g = P.from_columns([dict(dataset="t", x="x", ys=["y"], color_by="cyc")], data)
    assert len(g.traces) == 2 and g.traces[0].color != g.traces[1].color


def test_render_and_export():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, 4, 9, 16]})
    spec = P.from_columns([dict(dataset="t", x="x", ys=["y"], mode="lines+markers")], _ds(df),
                          xlabel="x", ylabel="y", title="t", ylog=True)
    assert len(P.to_plotly(spec).data) == 1
    assert P.export(spec, "png", (3, 2), 100)[:4] == b"\x89PNG"
    assert P.export(spec, "pdf", (3, 2))[:4] == b"%PDF"
    assert b"<svg" in P.export(spec, "svg", (3, 2))[:500]


def test_redraw_from_captured_figure(tmp_path):
    fd = tmp_path / "figures" / "figure_data"
    fd.mkdir(parents=True)
    pd.DataFrame({"axes": [0, 0, 0, 0], "series": ["line0", "line0", "fill0", "fill0"],
                  "kind": ["line", "line", "polygon", "polygon"], "label": ["FE$_{CO}$"] * 2 + [""] * 2,
                  "color": ["#d55e00"] * 4, "linestyle": ["-"] * 4, "marker": ["o"] * 4,
                  "linewidth": [1.8] * 4, "x": [0, 1, 0, 1], "y": [1, 2, 0, 0], "value": [None] * 4}
                 ).to_csv(fd / "101_FE_vs_time.csv", index=False)
    pd.DataFrame({"figure": ["101_FE_vs_time"], "axes": [0], "is_colorbar": [False],
                  "title": ["FE"], "xlabel": ["t (h)"], "ylabel": ["FE (%)"], "xscale": ["linear"],
                  "yscale": ["linear"], "xmin": [0], "xmax": [1], "ymin": [0], "ymax": [2]}
                 ).to_csv(fd / "00_figure_index.csv", index=False)
    spec = P.from_capture(tmp_path, "101_FE_vs_time", 0)
    assert spec.xlabel == "t (h)" and [t.mode for t in spec.traces] == ["lines+markers", "fill"]
    assert spec.traces[0].name == "FECO"
    assert P.capture_panels(tmp_path, "101_FE_vs_time")[0][0] == 0


def test_recipes_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "RECIPES", tmp_path)
    p = P.save_recipe("FE vs time", {"kind": "builder", "layers": [{"dataset": "fe"}]})
    assert P.list_recipes() == [p] and P.load_recipe(p)["layers"][0]["dataset"] == "fe"


def test_compare_groups_replicates():
    import numpy as np
    import pandas as pd
    from edra import compare
    df = pd.DataFrame({"meta: catalyst": ["Ag", "Ag", "Ag", "Cu", None],
                       "FE_CO_mean": [80.0, 82.0, 84.0, 30.0, 50.0], "E_mean_V": [-2.9, -3.0, -3.1, -3.4, -3.0]})
    g = compare.grouped(df, "meta: catalyst", ["FE_CO_mean", "E_mean_V"]).set_index("meta: catalyst")
    assert g.loc["Ag", "n"] == 3 and g.loc["Ag", "FE_CO_mean"] == 82.0
    assert g.loc["Ag", "FE_CO_mean ± SD"] == 2.0
    assert g.loc["Cu", "n"] == 1 and np.isnan(g.loc["Cu", "FE_CO_mean ± SD"])
    assert "(not set)" in g.index


def test_settings_diff_between_runs():
    from edra import config
    a = config.load()
    b = dict(a, GC_SLOPE_CO=1.0, ADM_FILE="x.xlsx", MPT_FILES=["a.mpt"], QC_SETTLE_MIN=20.0)
    d = config.diff(a, b)
    assert [k for k, _x, _y in d] == ["GC_SLOPE_CO", "QC_SETTLE_MIN"]      # files are left out
    assert config.diff(a, dict(a)) == []


def test_calibration_fit(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from edra import calibration as CAL
    t = pd.DataFrame({"Acquired_dt": pd.date_range("2026-07-01", periods=6, freq="7min"),
                      "Ch1_CO_Area": [5.0e6, 5.1e6, 4.9e6, 10.0e6, 10.2e6, 9.8e6],
                      "Ch2_H2_Area": [4.0e4, 4.0e4, 4.0e4, 0, 0, 0],
                      "Ch1_CO2_Area": 0.0})
    one = CAL.fit(t.iloc[:3], {"CO": 1.0, "H2": 1.0}).set_index("gas")
    assert one.loc["CO", "slope"] == pytest.approx(5.0e6, rel=1e-3) and one.loc["CO", "n"] == 3
    assert one.loc["CO", "rsd_pct"] == pytest.approx(2.0, rel=1e-6)          # 0.1/5 = 2 %
    assert one.loc["H2", "rsd_pct"] == 0 and "CO2" not in one.index          # no peak: left out
    two = CAL.fit(t, {"CO": np.array([1.0, 1, 1, 2, 2, 2])}).set_index("gas")   # two levels
    assert two.loc["CO", "levels"] == 2 and two.loc["CO", "slope"] == pytest.approx(5.0e6, rel=1e-3)
    assert two.loc["CO", "r2"] > 0.99
    cmp_ = CAL.compare_with_settings(one.reset_index(), {"GC_SLOPE_CO": 5.5e6, "GC_SLOPE_H2": 4.0e4})
    assert cmp_.set_index("gas").loc["CO", "change_pct"] == pytest.approx(-9.09, abs=0.01)
    assert CAL.suggested_uncertainty(one.reset_index()) == 2.0
    monkeypatch.setattr(CAL, "CAL_DIR", tmp_path)
    p = CAL.save_record("cylinder A", one.reset_index(), {"CO": 1.0, "H2": 1.0}, "2026-07-01")
    rec = CAL.records()[0]
    assert p.name == "2026-07-01_cylinder_A.yaml" and rec["slopes"]["GC_SLOPE_CO"] == pytest.approx(5.0e6, rel=1e-3)
    assert rec["repeatability_pct"]["CO"] == 2.0


def test_an_all_empty_text_column_reads_as_text(tmp_path):
    """No flagged point and no note: the CSV columns are empty and pandas reads
    them as numbers; the app must still treat them as text."""
    import warnings
    import pandas as pd
    from edra import compare
    from edra.util import as_text
    figs = tmp_path / "run" / "figures"
    figs.mkdir(parents=True)
    t = pd.date_range("2026-01-01 12:00", periods=8, freq="30min")
    pd.DataFrame({"datetime": t, "FE_CO": 80.0, "FE_H2": 8.0, "FE_total": 88.0, "I_mA": 100.0,
                  "qc_flags": "", "qc_note": ""}).to_csv(figs / "101_FE_calculation.csv", index=False)
    df = pd.read_csv(figs / "101_FE_calculation.csv")
    assert df["qc_flags"].dtype.kind == "f"                    # empty text came back as numbers
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert as_text(df["qc_flags"]).eq("").all()
        m = compare.compute(tmp_path / "run")
    assert m["n_flagged"] == 0 and m["n_fe_used"] == 8 and "_errors" not in m
