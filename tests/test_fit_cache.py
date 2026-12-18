"""engine/fit_cache.py: reuse slow fits only when nothing that matters changed."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

import diagnostics  # noqa: E402
import fit_cache  # noqa: E402
import settings  # noqa: E402


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EDRA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(fit_cache, "_ENV", None)
    for k in fit_cache.stats:
        fit_cache.stats[k] = 0
    yield fit_cache
    fit_cache._ENV = None


def test_hit_returns_the_same_result(cache):
    calls = []

    @cache.cached("t.square")
    def square(x, scale=1.0):
        calls.append(1)
        return {"y": np.asarray(x) ** 2 * scale}

    x = np.linspace(0, 1, 50)
    a = square(x, scale=2.0)
    b = square(x.copy(), scale=2.0)
    assert len(calls) == 1 and cache.stats == {"hit": 1, "miss": 1, "skip": 0}
    np.testing.assert_array_equal(a["y"], b["y"])
    square(x, scale=3.0)                                   # other argument: computed again
    x2 = x.copy()
    x2[3] += 1e-12                                         # a different spectrum, however close
    square(x2, scale=2.0)
    assert len(calls) == 3


def test_fit_setting_change_misses(cache, monkeypatch):
    calls = []

    @cache.cached("t.f")
    def f(x):
        calls.append(1)
        return x

    f(1.0)
    monkeypatch.setattr(settings, "EIS_DRT_PYDRT_CV", "mGCV")   # a pydrt-section option
    cache._ENV = None
    f(1.0)
    assert len(calls) == 2
    monkeypatch.setattr(settings, "FIG_DPI", 123, raising=False)  # not a fit option
    cache._ENV = None
    f(1.0)
    assert len(calls) == 2


def test_notes_and_prints_are_replayed(cache, capsys, monkeypatch):
    seen = []
    monkeypatch.setattr(diagnostics, "note", lambda w, t, d="": seen.append((w, t)))

    @cache.cached("t.noisy")
    def noisy(x):
        print("   [warn] something")
        diagnostics.note("Fit", "fell back")
        return x

    noisy(2)
    noisy(2)
    assert seen == [("Fit", "fell back")] * 2
    assert capsys.readouterr().out.count("[warn] something") == 2


def test_global_rng_state_is_restored(cache):
    @cache.cached("t.rand", rng=True)
    def draw(n):
        return np.random.randn(n)

    np.random.seed(7)
    a = draw(3)
    after_a = np.random.rand()
    np.random.seed(7)
    b = draw(3)                                            # from the cache
    after_b = np.random.rand()
    assert cache.stats["hit"] == 1
    np.testing.assert_array_equal(a, b)
    assert after_a == after_b                              # the rest of the run is unchanged


def test_unhashable_and_skip_compute_directly(cache):
    calls = []

    @cache.cached("t.obj", skip=lambda x: x == "kf")
    def g(x):
        calls.append(1)
        return 1

    g(object())
    g(object())
    g("kf")
    g("kf")
    assert len(calls) == 4 and cache.stats["skip"] == 4


def test_switch_off(cache, monkeypatch):
    monkeypatch.setattr(settings, "FIT_CACHE", False)
    calls = []

    @cache.cached("t.off")
    def h(x):
        calls.append(1)
        return x

    h(1)
    h(1)
    assert len(calls) == 2 and not any(cache.cache_dir().glob("*/*.pkl"))


def test_cached_fits_declare_global_rng_use(monkeypatch):
    """A cached fit that draws from np.random without rng=True would make a run
    with the cache differ from one without (found once with the KK scores)."""
    monkeypatch.setenv("EDRA_FIT_CACHE", "0")
    import edra_eis_drt as E
    import edra_electrode_export as X
    import edra_oscillation as O
    import edra_pydrt as P
    f = np.logspace(-1, 4, 45)
    w = 2 * np.pi * f
    Z = 0.25 + 0.3 / (1 + (1j * w * 3e-4) ** 0.85) + 0.2 / (1 + (1j * w * 1e-2) ** 0.9)
    Z = Z + 0.001 * np.random.default_rng(1).standard_normal(f.size)
    drt = P.compute_drt(f, Z)
    t = np.linspace(0, 60, 200)
    calls = [(P.compute_drt, (f, Z), {}), (P.kk_scores, (f, Z), {}), (P.peak_deconv, (f, Z), {}),
             (E.fit_multi_rq, (f, Z, 2), {"drt_result": drt}), (X.fit_ecm, (f, Z), {"drt": drt}),
             (O.oscillation_spectrum, (t, np.sin(t / 2)), {"n_perm": 20, "n_freq": 200})]
    for fn, args, kw in calls:
        np.random.seed(3)
        before = np.random.get_state()[1].copy(), np.random.get_state()[2]
        fn(*args, **kw)
        after = np.random.get_state()[1], np.random.get_state()[2]
        used = not (np.array_equal(before[0], after[0]) and before[1] == after[1])
        assert fn.rng or not used, f"{fn.cache_name} draws from np.random: declare rng=True"


def test_the_cache_folder_carries_the_name_of_the_app_and_an_earlier_one_stays_in_use(tmp_path, monkeypatch):
    monkeypatch.delenv("EDRA_CACHE_DIR", raising=False)
    fit_cache._default_dir.cache_clear()
    win, home = tmp_path / "AppData" / "Local", tmp_path / "home"
    assert fit_cache._default_dir(str(win), str(home)) == win / "EDRA" / "fit_cache"
    assert fit_cache._default_dir("", str(home)) == home / ".cache" / "edra" / "fit_cache"
    # a cache made before the app was named EDRA is not left behind
    fit_cache._default_dir.cache_clear()
    (win / "CO2Analysis" / "fit_cache").mkdir(parents=True)
    (home / ".cache" / "co2analysis" / "fit_cache").mkdir(parents=True)
    assert fit_cache._default_dir(str(win), str(home)) == win / "CO2Analysis" / "fit_cache"
    assert fit_cache._default_dir("", str(home)) == home / ".cache" / "co2analysis" / "fit_cache"
    # once the new folder exists it is the one used
    fit_cache._default_dir.cache_clear()
    (win / "EDRA" / "fit_cache").mkdir(parents=True)
    assert fit_cache._default_dir(str(win), str(home)) == win / "EDRA" / "fit_cache"
    fit_cache._default_dir.cache_clear()


def test_the_earlier_names_of_the_cache_variables_still_work(tmp_path, monkeypatch):
    monkeypatch.delenv("EDRA_CACHE_DIR", raising=False)
    monkeypatch.delenv("EDRA_FIT_CACHE", raising=False)
    monkeypatch.setenv("CO2_CACHE_DIR", str(tmp_path / "old"))
    assert fit_cache.cache_dir() == tmp_path / "old"
    monkeypatch.setenv("EDRA_CACHE_DIR", str(tmp_path / "new"))        # the new name wins
    assert fit_cache.cache_dir() == tmp_path / "new"
    assert fit_cache.enabled()
    monkeypatch.setenv("CO2_FIT_CACHE", "0")
    assert not fit_cache.enabled()
    monkeypatch.setenv("EDRA_FIT_CACHE", "1")
    assert fit_cache.enabled()
