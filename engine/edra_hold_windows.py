"""
edra_hold_windows.py
===================
A series of spectra at one level (the repeats of one hold, e.g. a GEIS that
is run again and again during a long electrolysis): the DRT of every spectrum
of the series, the DRT spectra as tables, the oscillation analysis on the same
clock, and figures of how the spectra, the DRT, the voltage and the Faradaic
efficiency go together in windows of time: the windows around each oscillation
cycle (703_oscillation_cycleNN) and the whole series, four windows to a page
(752_hold_evolution_...). Both are drawn by edra_cycle_figures.window_rows.

    edra_hold_windows.make_hold_window_figures(R, cfg, out_dir, save, log_fn)

`R` is the result of `ec_analysis.analyse`; the series are the rows of
`R["geis_df"]` with `n_cycles` > 1.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

ROWS_PER_PAGE = 4          # windows of time on one page of 752_hold_evolution
MAX_CYCLE_FIGURES = 12     # 703_oscillation_cycleNN: at most this many cycles get a figure of their own


def _eis_xy(df):
    return df["Re(Z)/Ohm"].values, df["-Im(Z)/Ohm"].values


def _ecm_curve_from_row(row, f):
    """Evaluate the fitted ECM impedance Z(f) = R_s + jωL + Σ R/(1+R·Q·(jω)^n)
    from one row of the DRT module's ECM table (columns R_s, L_H, R{k}/Q{k}/n{k})."""
    w = 2 * np.pi * np.asarray(f, float)
    Rs = row.get("R_s", np.nan)
    Z = np.full(w.shape, complex(Rs if np.isfinite(Rs) else 0.0), dtype=complex)
    L = row.get("L_H", np.nan)
    if np.isfinite(L):
        Z = Z + 1j * w * L
    jw = 1j * w
    k = 1
    while f"R{k}" in row.index:
        Rk = row.get(f"R{k}", np.nan)
        if not np.isfinite(Rk):
            break
        Qk, nk = row.get(f"Q{k}", np.nan), row.get(f"n{k}", np.nan)
        if np.isfinite(Qk) and np.isfinite(nk):
            Z = Z + Rk / (1.0 + Rk * Qk * jw ** nk)
        k += 1
    return Z


def _figure_inputs(hold_loops, drt_list, df_ecm, elapsed_h, hold_traces, t0, fe_all, is_halfcell=False):
    """What the figures of the windows are drawn from, in the unit of the other
    figures: the spectra with their circuit fits and DRT (each at its own
    time), the FE table and the voltage of the holds, all on the hold clock.

    Returns (spectra, fe, volt, volt_label, unit)."""
    import edra_oscillation as osc
    k, unit = osc._asr()
    by_loop = {}
    if df_ecm is not None and len(df_ecm) and "loop" in df_ecm.columns:
        by_loop = {int(r["loop"]): r for _, r in df_ecm.iterrows() if np.isfinite(r.get("loop", np.nan))}
    spectra = []
    for j, d in enumerate(hold_loops):
        if d is None or d.empty or "freq/Hz" not in d.columns:
            continue
        f = pd.to_numeric(d["freq/Hz"], errors="coerce").to_numpy(float)
        x, y = _eis_xy(d)
        x, y = np.asarray(x, float), np.asarray(y, float)
        m = np.isfinite(f) & (f > 0) & np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            continue
        row = by_loop.get(j + 1)
        t_j = float(row["elapsed_h"]) if row is not None and np.isfinite(row.get("elapsed_h", np.nan)) else float(elapsed_h[j])
        if not np.isfinite(t_j):
            continue
        rec = dict(t=t_j, re=x[m] * k, im=y[m] * k, fit_re=None, fit_im=None, f=None, g=None)
        if row is not None and row.get("n_arcs", 0) and np.isfinite(row.get("R_s", np.nan)):
            ff = np.logspace(np.log10(f[m].max()), np.log10(f[m].min()), 200)
            Zc = _ecm_curve_from_row(row, ff)
            rec["fit_re"], rec["fit_im"] = Zc.real * k, -Zc.imag * k
        dr = drt_list[j] if j < len(drt_list) else None
        if dr is not None:
            fd, gd = np.asarray(dr["f"], float), np.asarray(dr["gamma"], float)
            lo, hi = dr.get("f_meas", (f[m].min(), f[m].max()))
            inside = np.isfinite(fd) & np.isfinite(gd) & (fd >= lo) & (fd <= hi)
            if inside.sum() > 3:
                rec["f"], rec["g"] = fd[inside], gd[inside] * k
        spectra.append(rec)

    fe = None
    if fe_all is not None and len(fe_all):
        fe = fe_all.assign(t=pd.to_numeric(fe_all["elapsed_h"], errors="coerce"))
        fe = fe[np.isfinite(fe["t"])].sort_values("t")

    volt, tv, ev = None, [], []
    if hold_traces and t0 is not None:
        t0 = pd.Timestamp(t0)
        for j, hd in enumerate(hold_traces):
            if hd is None or len(hd) < 2:
                continue
            ecol = next((c for c in ("<Ewe>/V", "<Ewe/V>", "Ewe/V") if c in hd.columns), None)
            if ecol is None:
                continue
            e = pd.to_numeric(hd[ecol], errors="coerce").to_numpy(float)
            if "datetime" in hd.columns:
                th = (pd.to_datetime(hd["datetime"], errors="coerce") - t0).dt.total_seconds().to_numpy(float) / 3600.0
            else:                                           # the clock of the cycle itself
                ts = pd.to_numeric(hd.get("time/s"), errors="coerce").to_numpy(float)
                th = float(elapsed_h[j]) + (ts - np.nanmin(ts)) / 3600.0
            good = np.isfinite(th) & np.isfinite(e)
            if good.sum() < 2:
                continue
            step = max(1, int(good.sum()) // 400)           # a hold of a minute or two: 400 points are plenty
            tv += list(th[good][::step])                    # where the record pauses, the figure breaks the line
            ev += list(e[good][::step])
        if tv:
            ev = np.asarray(ev, float)
            volt = (np.asarray(tv, float), ev if is_halfcell else np.abs(ev))
    volt_label = r"$E$ (V)" if is_halfcell else "cell voltage (V)"
    return spectra, fe, volt, volt_label, unit


def make_hold_window_figures(R, cfg, out_dir: str, save, log_fn=print) -> None:
    """For a series of spectra at one level (repeats of one hold): the DRT
    spectra of the whole series as tables (70S_...); the oscillation analysis;
    and the spectra, their DRT, the voltage and the FE in windows of
    cfg.hold_window_h hours: the windows around each oscillation cycle
    (703_oscillation_cycleNN) and the whole series, four windows to a page
    (752_hold_evolution_...). The DRT of every spectrum of the series is worked
    out once here. `save(fig, name)` writes a figure."""
    window_h = getattr(cfg, "hold_window_h", None)
    if not window_h or window_h <= 0:
        return
    os.makedirs(out_dir, exist_ok=True)
    gdf = R.get("geis_df")
    if (gdf is None or gdf.empty or "n_cycles" not in gdf.columns
            or not (gdf["n_cycles"] > 1).any()):
        return
    is_hold = (gdf["n_cycles"] > 1).values
    hold_pos = np.where(is_hold)[0]
    if hold_pos.size < 2:
        return
    loops_all = R.get("geis_loops", [])
    hold_loops = [loops_all[i] for i in hold_pos]
    # The recorded constant-current trace of each hold cycle (freq==0 rows),
    # aligned 1:1 with gdf and therefore with hold_pos.  Feeds the voltage
    # panel of the window figures.
    traces_all = R.get("geis_hold_dfs", []) or []
    hold_traces = [traces_all[i] if i < len(traces_all) else None for i in hold_pos]
    t = pd.to_datetime(gdf["datetime"].iloc[hold_pos].values, errors="coerce")
    if pd.isna(t).all():
        return
    t0 = pd.Series(t).min()
    elapsed_h = (pd.Series(t) - t0).dt.total_seconds().values / 3600.0

    fe_df = R.get("fe_df")
    fe_all = None
    if fe_df is not None and not fe_df.empty and "FE_CO" in fe_df.columns:
        fe_all = fe_df.copy()
        import fe_core
        ft = fe_core.cell_time(fe_all)          # injection time minus the GC transit delay
        fe_all["elapsed_h"] = (ft - t0).dt.total_seconds() / 3600.0

    try:
        import edra_eis_drt as drt
        mini_R = dict(R)
        mini_R["geis_loops"] = hold_loops
        mini_R["geis_df"] = gdf.iloc[hold_pos].reset_index(drop=True)
        # mini_R is a SHALLOW copy, so it inherits any DRT/KK results already
        # cached on R by run_optional_modules (which runs first and analyses the
        # per-current loop set).  kk_table_lines and friends reuse those caches
        # when present, so leaving them in place would silently label the hold
        # export with scores computed for a different set of spectra.  Drop them
        # and let everything be recomputed against hold_loops.
        for _stale in ("eis_kk_df", "eis_drt_df", "eis_drt_list", "eis_drt_scans",
                       "eis_cred_bands", "eis_peak_fits"):
            mini_R.pop(_stale, None)
        log_fn(f"   [note] hold-window figures: fitting DRT/ECM for "
               f"{len(hold_loops)} hold spectra (this is the slow step)")
        df_ecm, drt_list, _, _ = drt.analyse_loops(mini_R, cfg)
    except Exception as ex:
        log_fn(f"   [warn] hold-window figures skipped (DRT/ECM failed): {ex}")
        return
    # analyse_loops measures elapsed_h from the start of the electrolysis
    # (min of cp_all), but every consumer below -- the 70S export ("time into
    # the hold") and the oscillation analysis, which puts the FE table on the
    # clock of t0 -- expects time into the HOLD. Without this the DRT and the FE
    # were compared 24 min apart on the example run (13:10:27 vs 13:34:38).
    # Keep each spectrum's own time (its sweep start); only move the zero to t0.
    if df_ecm is not None and "elapsed_h" in df_ecm.columns:
        cp_ref = mini_R.get("cp_all")
        base = (cp_ref["datetime"].min() if cp_ref is not None and not cp_ref.empty
                else hold_loops[0]["datetime"].iloc[0])
        shift_h = (pd.Timestamp(t0) - pd.Timestamp(base)).total_seconds() / 3600.0
        df_ecm = df_ecm.copy()
        df_ecm["elapsed_h"] = df_ecm["elapsed_h"] - shift_h
        log_fn(f"   [note] hold DRT times: hours into the hold (from {pd.Timestamp(t0):%H:%M:%S})")

    # These are exactly the DRT curves drawn in the window figures.  Export them
    # so the gamma(ln tau) spectra of the extended hold can be replotted and
    # explored independently.  "loop" here numbers the HOLD CYCLES in order, and
    # elapsed_h is time into the hold -- the same axis the window figures use.
    try:
        mini_R["eis_drt_df"] = df_ecm
        mini_R["eis_drt_list"] = drt_list
        _add_hold_credible_bands(mini_R, drt_list, hold_loops, log_fn)
        # NOTE on numbering: settings.py reserves 70 for pyDRTtools' Bayesian
        # credible bands and 71 for its peak deconvolution, while this module
        # already owns 752_hold_evolution_*.  "70S" (S for spectra) keeps the hold
        # export inside the 70 family without colliding with either.
        txt_path = os.path.join(out_dir, "602_EIS_DRT_spectra_hold.txt")
        for p in drt.write_drt_spectra(mini_R, cfg, txt_path):
            if p:
                log_fn(f"   [done] hold DRT spectra -> {os.path.basename(p)}")
        # Kramers-Kronig / Bayesian-Hilbert quality scores for THESE spectra.
        # write_drt_table appends them for the 60-series per-loop path, but the
        # hold-window path never went through write_drt_table, so the extended
        # hold -- the spectra most likely to be non-stationary, and the ones whose
        # low-frequency peaks most need validating -- had no KK scoring at all.
        if drt.solver() == "pydrttools":
            try:
                import edra_pydrt
                kk = edra_pydrt.kk_table_lines(mini_R, cfg)
                if kk:
                    with open(txt_path, "a", encoding="utf-8") as fh:
                        fh.write("\n" + "=" * 78 + "\n")
                        fh.write("  KRAMERS-KRONIG / BAYESIAN-HILBERT QUALITY SCORES\n")
                        fh.write("  Low scores flag non-stationary or noisy spectra: treat their\n"
                                 "  low-frequency DRT peaks as suspect.\n")
                        fh.write("=" * 78 + "\n")
                        fh.write("\n".join(kk) + "\n")
                    log_fn(f"   [done] hold KK scores appended to "
                           f"{os.path.basename(txt_path)}")
            except Exception as ex:
                log_fn(f"   [warn] hold KK scores unavailable: {ex}")
    except Exception as ex:
        log_fn(f"   [warn] hold DRT spectra export skipped: {ex}")

    # ---- oscillation analysis on the extended hold --------------------------
    # These are the same spectra the 70_ window figures are drawn from, and the
    # same FE table 01A uses, so the selectivity oscillation and the impedance
    # evolution are on one clock and can be compared point by point.
    try:
        import edra_oscillation as osc
        series = gdf.iloc[hold_pos]
        control = str(series["control"].mode().iloc[0]) if "control" in series else "current"
        level = float(pd.to_numeric(series.get("set_level"), errors="coerce").median()) if "set_level" in series else np.nan
        sweeps = pd.to_datetime(series.get("sweep_datetime", series["datetime"]), errors="coerce")
        exp = R.get("experiment")
        gaps = (osc.interruptions(exp.parts, control, level, pd.Series(t).min(), sweeps.max(), pd.Timestamp(t0))
                if exp is not None else [])
        level_mA = (float(pd.to_numeric(series["Is_mA"], errors="coerce").abs().median())
                    if control == "current" and "Is_mA" in series else None)
        Rx = dict(R, eis_drt_list=drt_list, eis_drt_df=df_ecm, osc_interruptions=gaps, osc_level_mA=level_mA)
        osc.analyse(Rx, cfg, out_dir, drt_list=drt_list, drt_df=df_ecm, t0=t0,
                    image_format=getattr(cfg, "image_format", "png"),
                    image_dpi=getattr(cfg, "image_dpi", 200), log_fn=log_fn)
    except Exception as ex:
        Rx = {}
        log_fn(f"   [warn] oscillation analysis skipped: {ex}")

    # ---- the spectra, their DRT, the voltage and the FE in windows of time ----
    try:
        import edra_cycle_figures as cyc
        import edra_ecm_selected
        spectra, fe, volt, volt_label, unit = _figure_inputs(
            hold_loops, drt_list, df_ecm, elapsed_h, hold_traces, t0, fe_all,
            is_halfcell=bool(getattr(cfg, "is_halfcell", False)))
        bands = Rx.get("osc_windows") or edra_ecm_selected.bands_from_settings()
    except Exception as ex:
        log_fn(f"   [warn] figures of the windows skipped: {type(ex).__name__}: {ex}")
        return
    if not spectra:
        log_fn("   [note] figures of the windows: no spectrum to draw")
        return
    t_all = np.array([s_["t"] for s_ in spectra], float)
    t_first, t_last = float(t_all.min()), float(t_all.max())

    def _draw(rows):
        return cyc.window_rows(rows, spectra, fe=fe, volt=volt, bands=bands, unit=unit, volt_label=volt_label)

    # around each cycle: two windows before the peak, the one with the peak, one after
    C = Rx.get("osc_cycles")
    n_cyc = 0
    if C is not None and len(C):
        if "is_control" in C.columns:
            C = C[~C["is_control"].astype(bool)]
        if len(C) > MAX_CYCLE_FIGURES:                      # a long series with many cycles: an even choice of them
            pick = np.unique(np.linspace(0, len(C) - 1, MAX_CYCLE_FIGURES).round().astype(int))
            log_fn(f"   [note] {len(C)} oscillation cycles: the windows of {len(pick)} of them are drawn "
                   f"(703_oscillation_cycleNN); every window of the series is in 752_hold_evolution_...")
            C = C.iloc[pick]
        for _, r in C.iterrows():
            rows = cyc.rows_around(float(r.t_peak), window_h, before=2, after=1, t_first=t_first, t_last=t_last)
            try:
                fig = _draw(rows) if rows else None
            except Exception as ex:
                log_fn(f"   [warn] figure of cycle {int(r.label)} failed: {type(ex).__name__}: {ex}")
                continue
            if fig is not None:
                save(fig, f"703_oscillation_cycle{int(r.label):02d}")
                n_cyc += 1
        if n_cyc:
            log_fn(f"   [done] {n_cyc} figure(s) of the windows around each oscillation cycle (703_oscillation_cycleNN)")

    # the whole series, four windows to a page
    first, last = int(np.floor(t_first / window_h)), int(np.floor(t_last / window_h))
    filled = [w_ for w_ in range(first, last + 1)
              if ((t_all >= w_ * window_h) & (t_all < (w_ + 1) * window_h)).any()]
    n = 0
    for i in range(0, len(filled), ROWS_PER_PAGE):
        page = filled[i:i + ROWS_PER_PAGE]
        rows = [(w_ * window_h, (w_ + 1) * window_h) for w_ in page]
        try:
            fig = _draw(rows)
        except Exception as ex:
            log_fn(f"   [warn] windows {rows[0][0]:g}-{rows[-1][1]:g} h: figure failed: {type(ex).__name__}: {ex}")
            continue
        if fig is None:
            continue
        save(fig, f"752_hold_evolution_{rows[0][0]:06.1f}-{rows[-1][1]:06.1f}h")
        n += 1
    log_fn(f"   [done] {n} page(s) of the series in windows of {window_h:g} h (752_hold_evolution_...)")


def _add_hold_credible_bands(mini_R, drt_list, hold_loops, log_fn=print):
    """Compute pyDRTtools Bayesian credible bands for the selected hold cycles and
    store them on mini_R['eis_cred_bands'], aligned with drt_list, so
    write_drt_spectra adds gamma_lo/gamma_hi/gamma_mean to its export.

    Gated by EIS_DRT_PYDRT_CREDIBLE_HOLD_LOOPS in settings.py, which takes the
    same loop-selector grammar as the other pyDRTtools options ("off" / "all" /
    "representative" / "first" / "last" / a list of 1-based cycle numbers) and
    defaults to "off".  The default matters: the sampler is Hamiltonian MC at
    roughly 1-2 min per spectrum, and an extended hold can hold hundreds of
    cycles, so "all" is rarely what you want -- "representative" gives the first,
    middle and last cycle of the window, which is enough to see whether the band
    widens as the cell degrades.
    """
    try:
        import settings as S
        spec = getattr(S, "EIS_DRT_PYDRT_CREDIBLE_HOLD_LOOPS", "off")
    except Exception:
        spec = "off"
    try:
        import edra_pydrt
        import edra_eis_drt as drt
    except Exception as ex:
        if str(spec).strip().lower() not in ("off", "none", ""):
            log_fn(f"   [warn] credible bands need pyDRTtools: {ex}")
        return
    idxs = edra_pydrt._select_loops(len(drt_list), spec)
    if not idxs:
        return
    if not edra_pydrt.available():
        log_fn("   [warn] credible bands skipped: pyDRTtools is not installed "
               "(pip install pyDRTtools cvxopt)")
        return
    log_fn(f"   [drt] Bayesian credible bands on {len(idxs)} of "
           f"{len(drt_list)} hold cycle(s) — the HMC sampler is ~1-2 min each, "
           f"so expect roughly {len(idxs) * 1.5:.0f} min")
    bands = [None] * len(drt_list)
    n_ok = 0
    for i in idxs:
        if i >= len(hold_loops) or drt_list[i] is None:
            continue
        try:
            f, Z = drt._complex_from_eclab(hold_loops[i])
            if f is None or np.size(f) < 10:
                continue
            b = edra_pydrt.bayesian_band(f, Z)
        except Exception as ex:
            log_fn(f"   [warn] credible band failed on hold cycle {i + 1}: {ex}")
            b = None
        if b is not None:
            bands[i] = b
            n_ok += 1
    if n_ok:
        mini_R["eis_cred_bands"] = bands
        log_fn(f"   [drt] credible bands computed for {n_ok}/{len(idxs)} "
               f"selected hold cycle(s)")
