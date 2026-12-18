"""edra/compare_figs.py: the numbers and the figures that compare runs."""
import numpy as np
import pandas as pd
import pytest

from edra import compare_figs as F
from test_products import _run_folder


def test_nominal_current_density_and_names():
    assert [F.nominal(v) for v in (100.39, -100.39, 152.0, 50.2, 10.03, 2.4)] == [100, 100, 150, 50, 10, 2]
    assert np.isnan(F.nominal("x")) and np.isnan(F.nominal(np.nan))
    assert F.short_label("191126_N1_B1_R1_Dom", "2026-11-19 14:47", "Dom") == "N1 B1 R1 (19/11)"
    assert F.short_label("191126_N1_B1_R1_Dom", None, "") == "N1 B1 R1 Dom"
    assert F.short_label("Example Data", "2026-07-07") == "Example Data (07/07)"
    assert F.group_of("N1 B1 R1 (19/11)") == "N1 B1" and F.group_of("N1 B1 R0 (17/11)") == "N1 B1"
    assert F.group_of("Example Data (07/07)") == "Example Data" and F.group_of("R1") == "R1"
    assert F.quantity_label("FE_C2H4") == "C₂H₄" and F.quantity_label("j_CO_mA_cm2") == "CO"
    assert F._tex("C₂H₄ at 100 mA cm⁻²") == "C$_{2}$H$_{4}$ at 100 mA cm$^{-2}$"


def _runs(tmp_path, n=3):
    items = []
    for i in range(n):
        run = _run_folder(tmp_path, True, f"0{i}1126_S{i // 2}_B1_R{i % 2}_Dom/2026-01-01_120000", scale=1 + 0.3 * i)
        items.append(dict(path=str(run)))
    return items


def test_points_stats_and_replicate_groups(tmp_path):
    items = _runs(tmp_path, 3)
    runs = F.load_runs(items)
    assert [r.label for r in runs] == ["S0 B1 R0 (01/01)", "S0 B1 R1 (01/01)", "S1 B1 R0 (01/01)"]
    assert [r.group for r in runs] == ["S0 B1", "S0 B1", "S1 B1"]
    assert [r.color for r in runs] == F.RUN_COLORS[:3]
    d = runs[0].df
    assert d["flagged"].tolist() == [True] + [False] * 6 + [True] and set(d["level"]) == {100.0}
    lv = F.levels(runs)
    assert lv.loc[0, "level"] == 100.0 and lv.loc[0, "n_runs"] == 3 and lv.loc[0, "n_points"] == 18
    st = F.stats(runs, ["FE_C2H4", "FE_CO"], level=100.0)
    a = st[(st["label"] == "S0 B1 R0 (01/01)") & (st["quantity"] == "FE_C2H4")].iloc[0]
    good = [26, 33, 35, 30, 25, 22]                      # the flagged first and last point are out
    assert a["n"] == 6 and np.isclose(a["mean"], np.mean(good)) and a["max"] == 35
    assert np.isclose(a["sd"], np.std(good, ddof=1))
    every = F.stats(runs, ["FE_C2H4"], level=100.0, include_flagged=True).iloc[0]
    assert every["n"] == 8 and every["mean"] < a["mean"]          # the zero after the run drags it down
    early = F.stats(runs, ["FE_C2H4"], window=(0.0, 0.5)).iloc[0]
    assert early["n"] == 2 and early["max"] == 33
    assert F.stats(runs, ["FE_C2H4"], level=50.0)["n"].sum() == 0
    # one bar per run: err is the SD of the points; per group: SD between the runs
    per_run = F.series_table(st, "run")
    assert len(per_run) == 6 and np.isclose(per_run.loc[0, "err"], a["sd"])
    g = F.series_table(st, "group").set_index(["series", "quantity"])
    co = st[st["quantity"] == "FE_CO"].set_index("label")["mean"]
    two = g.loc[("S0 B1 (n = 2)", "FE_CO")]
    assert two["n_runs"] == 2 and np.isclose(two["mean"], co.iloc[:2].mean())
    assert np.isclose(two["err"], co.iloc[:2].std(ddof=1)) and len(two["values"]) == 2
    one = g.loc[("S1 B1", "FE_CO")]
    assert one["n_runs"] == 1 and np.isnan(one["err"])


KINDS = {"product_bars": ["FE_CO", "FE_H2", "FE_CH4", "FE_C2H4"],
         "product_split": ["FE_C2H4", "FE_CH4", "FE_CO", "FE_H2"],
         "over_time": ["FE_CO", "FE_C2H4"], "vs_current": ["FE_C2H4", "FE_H2"],
         "metric_bars": ["C2_C1_ratio", "S_C2H4_pct", "E_cell_V", "j_C2H4_mA_cm2", "EE_C2H4_pct"]}


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("by", ["run", "group"])
def test_every_figure_draws_and_exports(tmp_path, kind, by):
    spec = dict(kind=kind, runs=_runs(tmp_path, 3), by=by, level=100.0, quantities=KINDS[kind],
                error_bars=True, size=list(F.SIZES["Double column (7 × 3 in)"]))
    fig, tab = F.build(spec)
    try:
        assert F.render(fig, "png", 80)[:4] == b"\x89PNG"
        assert b"<svg" in F.render(fig, "svg")[:400] and F.render(fig, "pdf")[:4] == b"%PDF"
        assert len(tab) and "series" in tab.columns
        if kind == "product_bars":
            assert len(fig.axes) == 2
            assert fig.axes[0].get_title(loc="left") == "Average FE at 100 mA cm$^{-2}$"
            assert fig.axes[1].get_title(loc="left") == "Peak FE at 100 mA cm$^{-2}$"
            n_series = 3 if by == "run" else 2
            assert len(fig.axes[0].patches) == n_series * 4           # one bar per series and product
            m = tab[(tab["quantity"] == "FE_C2H4")].iloc[0]
            assert m["name"] == "C₂H₄" and m["max"] >= m["mean"] > 0
        if kind == "product_split":
            assert fig.axes[0].get_xlim()[1] >= 100
    finally:
        F.close(fig)


def test_figure_refuses_what_it_cannot_show(tmp_path):
    with pytest.raises(F.FigureError, match="most 8 colours"):
        F.build(dict(kind="product_bars", runs=_runs(tmp_path, 9), quantities=["FE_CO"]))
    # nine runs in four replicate groups are fine as bars, not as lines
    fig, _ = F.build(dict(kind="product_bars", runs=_runs(tmp_path, 9), by="group", quantities=["FE_CO"]))
    F.close(fig)
    with pytest.raises(F.FigureError, match="No GC point"):
        F.build(dict(kind="product_bars", runs=_runs(tmp_path, 2), level=250.0, quantities=["FE_CO"]))
    with pytest.raises(F.FigureError, match="quantities"):
        F.build(dict(kind="product_bars", runs=_runs(tmp_path, 2), quantities=["FE_C3H6"]))
    with pytest.raises(F.FigureError, match="None of the chosen runs"):
        F.build(dict(kind="product_bars", runs=[dict(path=str(tmp_path / "nothing"))], quantities=["FE_CO"]))


def test_ag_and_cu_runs_share_a_figure(tmp_path):
    ag = _run_folder(tmp_path, False, "Ag example/2026-01-01_120000")
    items = _runs(tmp_path, 1) + [dict(path=str(ag), label="Ag")]
    fig, tab = F.build(dict(kind="product_bars", runs=items, quantities=KINDS["product_bars"], level=100.0))
    F.close(fig)
    t = tab.set_index(["series", "quantity"])
    assert np.isnan(t.loc[("Ag", "FE_C2H4"), "mean"]) and t.loc[("Ag", "FE_CO"), "mean"] > 0


def test_many_narrow_bars_keep_their_labels_apart(tmp_path):
    """Eight runs in a single-column figure: the numbers on the bars must not
    overlap, so only the tallest bar of each product is labelled."""
    spec = dict(kind="product_bars", runs=_runs(tmp_path, 8), quantities=KINDS["product_bars"],
                panels=["mean"], size=list(F.SIZES["Single column (3.35 × 3 in)"]))
    fig, _ = F.build(spec)
    try:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(r) for t in fig.axes[0].texts if t.get_text()]
        assert 0 < len(boxes) <= 4
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    finally:
        F.close(fig)


def test_compare_page_draws_the_figures(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from edra import batch, runner
    from test_app_pages import _script
    res = tmp_path / "results"
    for i, name in enumerate(["171126_N1_B1_R0_Dom", "191126_N1_B1_R1_Dom", "171126_S1_B1_R0_Dom"]):
        _run_folder(res, True, f"{name}/2026-01-01_12000{i}", scale=1 + 0.4 * i)
    monkeypatch.setattr(runner, "RESULTS_DIR", res)
    monkeypatch.setattr(batch, "BATCH_DIR", res / "_batch")
    monkeypatch.setattr(batch, "QUEUE", res / "_batch" / "queue.json")
    monkeypatch.setattr(batch, "LOCK", res / "_batch" / "worker.pid")
    from edra.ui import compare_page
    monkeypatch.setattr(compare_page, "SAVE_DIR", res / "_comparisons")
    monkeypatch.setattr(compare_page, "NAMES_FILE", res / "_comparisons" / "figure_names.json")
    at = AppTest.from_function(_script, args=("Compare",), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    box = lambda label: [s for s in at.selectbox if s.label == label][0]
    assert box("Current density").value == 100.0                 # the level all three runs share
    names = at.dataframe[0].value
    assert names["Label"].tolist() == ["N1 B1 R0 (01/01)", "N1 B1 R1 (01/01)", "S1 B1 R0 (01/01)"]
    assert names["Group"].tolist() == ["N1 B1", "N1 B1", "S1 B1"]
    for kind in ("product_split", "over_time", "metric_bars", "product_bars"):
        box("Figure").set_value(kind).run()
        assert not at.exception, (kind, [e.value for e in at.exception])
        assert not at.warning, (kind, [w.value for w in at.warning])
        assert any("GC points used" in c.value for c in at.caption), kind
    box("One bar per").set_value("group").run()
    assert not at.exception, [e.value for e in at.exception]
    [b for b in at.button if b.label == "Save all"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    saved = sorted(p.suffix for p in (res / "_comparisons").glob("FE_average_peak_100mAcm2.*"))
    assert saved == [".csv", ".json", ".pdf", ".png", ".svg"]


def test_a_long_panel_title_is_broken_into_two_lines(tmp_path):
    spec = dict(kind="metric_bars", runs=_runs(tmp_path, 2), quantities=["S_C2H4_pct", "EE_C2H4_pct", "C2_C1_ratio"],
                size=[6.5, 2.4, 12.0])
    fig, _ = F.build(spec)
    try:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        titles = [ax.get_title(loc="left") for ax in fig.axes if ax.get_visible()]
        assert any("\n" in t for t in titles)
        for ax in fig.axes:
            if ax.get_visible():
                assert ax._left_title.get_window_extent(r).width <= ax.get_window_extent(r).width * 1.6   # any font
    finally:
        F.close(fig)
