"""
edra_crossover_figures.py
========================
Where the CO2 goes: the outlet CO2 from the GC against the Faradaic
efficiency (02A), the CO2 balance over the cell (02B), the outlet CO2 against
the anolyte conductivity and pH (02C), the CO2 consumed against the CO2 the
charge accounts for (02D), and the carbon balance (02E, from
`carbon_balance`). One calculation for every experiment.

    edra_crossover_figures.make_figures(R, cfg, out_dir, save, log_fn)

Needs the GC file (with a CO2 area), the FE table and the current against
time (`R["fe_df"]`, `R["cp_all"]`); the balance and anolyte panels appear when
the flow, conductivity and pH files are there. `save(fig, name)` writes a figure.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import edra_analysis as ca
import diagnostics
import carbon_balance


def _co2_cfg(name, default):
    """Read a CO2-diagnostics knob from settings.py, with a default."""
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


def load_gc_co2(path, slope_co2, slope_is_pct=True, log_fn=print):
    """Outlet CO2 mole fraction per GC injection (see carbon_balance.load_co2)."""
    return carbon_balance.load_co2(path, slope_co2, slope_is_pct, log_fn)


def _co2_baseline_window(fe, el_h, ok_pct, min_pts=3):
    """The reference period with no significant unaccounted FE: the longest
    consecutive run of points with |FE_unaccounted| <= ok_pct.  Returns
    (lo_h, hi_h, mask) or (None, None, zeros) if none qualifies."""
    ok = (fe["FE_unaccounted"].abs() <= ok_pct) & fe["FE_unaccounted"].notna()
    ok = ok.values
    best, cur, best_len = None, None, 0
    for i, v in enumerate(ok):
        if v:
            cur = i if cur is None else cur
            if i - cur + 1 > best_len:
                best, best_len = (cur, i), i - cur + 1
        else:
            cur = None
    if best is None or best_len < min_pts:
        return None, None, np.zeros(len(fe), bool)
    mask = np.zeros(len(fe), bool)
    mask[best[0]:best[1] + 1] = True
    return float(el_h[best[0]]), float(el_h[best[1]]), mask


def make_figures(R, acfg, out_dir, save, log_fn=print):
    """Emit the CO2-crossover diagnostic figures (251, 252, 253).  Needs the GC
    file (with a CO2 area column) and the reconstructed FE; the balance and
    anolyte panels appear when ADM/MFC and conductivity/pH data are present."""
    gc_path = getattr(acfg, "gc_path", None)
    fe = R.get("fe_df")
    cp_all = R.get("cp_all")
    if not gc_path or fe is None or getattr(fe, "empty", True) or cp_all is None:
        return
    slope = float(_co2_cfg("GC_SLOPE_CO2", 4_892_116.0))
    ok_pct = float(_co2_cfg("CO2_FE_UNACC_OK_PCT", 10.0))
    manual_win = _co2_cfg("CO2_BASELINE_WINDOW_H", None)
    co2 = load_gc_co2(gc_path, slope, getattr(acfg, "slope_is_percent", True), log_fn)
    if co2 is None or co2.empty:
        return
    T0 = cp_all["datetime"].min()
    co2_all = co2          # incl. injections before the electrolysis: the feed check needs them
    co2 = co2[co2["Acquired_dt"] >= T0].reset_index(drop=True)
    co2["el_h"] = (co2["Acquired_dt"] - T0).dt.total_seconds() / 3600.0
    fe = fe[fe["in_CP"] == True].reset_index(drop=True)          # noqa: E712
    fe["el_h"] = (pd.to_datetime(fe["datetime"]) - T0).dt.total_seconds() / 3600.0

    # reference window: manual (hours) or auto from FE_unaccounted
    if manual_win and len(manual_win) == 2:
        lo_h, hi_h = float(manual_win[0]), float(manual_win[1])
        bmask = (fe["el_h"] >= lo_h) & (fe["el_h"] <= hi_h)
        src = "manual"
    else:
        lo_h, hi_h, bmask = _co2_baseline_window(fe, fe["el_h"].values, ok_pct)
        src = f"auto: longest run with |FE_unacc| <= {ok_pct:g}%"
    have_base = lo_h is not None
    cmask = ((co2["el_h"] >= lo_h) & (co2["el_h"] <= hi_h)) if have_base \
        else np.zeros(len(co2), bool)
    co2_base = float(co2.loc[cmask, "y_CO2"].mean() * 100) if cmask.any() else np.nan
    co2_end = float(co2["y_CO2"].tail(max(3, len(co2) // 20)).mean() * 100)

    def _shade(ax):
        if have_base:
            ax.axvspan(lo_h, hi_h, color="#2A9D8F", alpha=0.12, zorder=0)

    saved = 0
    # The carbon balance is computed ONCE (carbon_balance.py: stated flow
    # conventions, measured CO2); 02B, 02D and 02E all draw from it.
    cb = pd.DataFrame()
    cb_summ, cb_ano = {}, {}
    try:
        cb, cb_summ, cb_ano = carbon_balance.run(R, acfg, co2_all, out_dir, T0, log_fn=log_fn)
    except Exception as ex:
        diagnostics.note("Carbon balance", "calculation failed; the figures 201, 252 and 254 are left out", ex)
    vm_ref = carbon_balance.conventions()["vm_mfc"]      # L/mol at the MFC reference
    # ---------- 02A: outlet CO2 + FE ----------
    try:
        fig, (a, b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        a.plot(co2["el_h"], co2["y_CO2"] * 100, "o-", ms=3.5, lw=1.2,
               color="#264653", label="CO$_2$ outlet")
        if "y_CO" in fe:
            a.plot(fe["el_h"], fe["y_CO"] * 100, "s-", ms=3, lw=1.0,
                   color="#E63946", alpha=0.85, label="CO outlet")
        if np.isfinite(co2_base):
            a.axhline(co2_base, ls="--", c="#2A9D8F", lw=1.2)
            a.annotate(f"baseline {co2_base:.1f}%  ({src})",
                       (0.01, co2_base), xycoords=("axes fraction", "data"),
                       va="bottom", fontsize=8, color="#2A9D8F")
            a.annotate(f"Δ(end−baseline) = {co2_end - co2_base:+.1f} % CO$_2$",
                       (0.99, 0.05), xycoords="axes fraction", ha="right",
                       fontsize=10, color="#264653",
                       bbox=dict(fc="white", ec="#264653", alpha=0.8))
        _shade(a)
        a.set_ylabel("outlet mole fraction  (%)")
        a.set_title("Outlet CO$_2$ (GC, slope %.0f) vs the FE balance" % slope)
        a.legend(fontsize=8)
        import edra_products as prod
        for col_, lab, c_ in ([("FE_CO", "FE$_{CO}$", "#E63946"), ("FE_H2", "FE$_{H_2}$", "#1D3557")]
                              + [t[:3] for t in prod.hydrocarbon_traces(fe)]       # Cu: CH4, C2H4
                              + [("FE_unaccounted", "FE$_{unacc}$", "#8338EC")]):
            b.plot(fe["el_h"], fe[col_], "o-", ms=3, lw=1.1, color=c_, label=lab)
        b.axhline(0, ls=":", c="gray", lw=0.8); b.axhline(100, ls=":", c="gray", lw=0.8)
        _shade(b)
        b.set_ylabel("FE  (%)"); b.set_xlabel("time from CP start  (h)")
        b.legend(fontsize=8, ncol=3)
        for ax in (a, b):
            ax.grid(alpha=0.2)
        fig.tight_layout()
        save(fig, "251_CO2_outlet_vs_FE")
        log_fn("   [done] 251_CO2_outlet_vs_FE"); saved += 1
    except Exception as ex:
        log_fn(f"   [warn] 02A failed: {ex}")

    # ---------- 02B: molar balance / crossover rate ----------
    try:
        mfc = R.get("mfc")
        m = cb.dropna(subset=["out_dry_sccm"]) if not cb.empty else cb
        if not m.empty:
            cu = "y_CH4" in m
            have_in = m["CO2_in_sccm"].notna().any()
            fig, (a, b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            if mfc is not None and not getattr(mfc, "empty", True):
                tm = (mfc["LogTime"] - T0).dt.total_seconds() / 3600.0
                sl = max(1, len(mfc) // 2000)
                a.plot(tm.iloc[::sl], mfc["LogFlow"].iloc[::sl]
                       * carbon_balance.conventions()["mfc_factor"], "-", lw=0.9,
                       color="gray", alpha=0.8, label="CO$_2$ in (MFC)")
            a.plot(m["el_h"], m["out_dry_sccm"], "^-", ms=3, lw=1.0, color="#F4A261",
                   label="dry outlet gas (flow meter)")
            a.plot(m["el_h"], m["CO2_out_sccm"], "o-", ms=3.5, lw=1.2,
                   color="#264653", label="CO$_2$ out")
            a.plot(m["el_h"], m["C_products_sccm"], "s-", ms=3, lw=1.0,
                   color="#E63946", label="carbon in gas products" if cu else "CO out")
            _shade(a); a.set_ylabel("flow  (sccm at the MFC reference)")
            a.set_title("CO$_2$ molar balance at each GC point")
            a.legend(fontsize=8, ncol=2); a.grid(alpha=0.2)
            if have_in:
                # the loss is drawn for points without an FE quality flag only
                # (e.g. a collapsed outlet flow makes it meaningless)
                mk = m[carbon_balance._fe_ok(m)]
                b.plot(mk["el_h"], mk["CO2_lost_sccm"], "o-", ms=3.5, lw=1.2,
                       color="#8338EC",
                       label="CO$_2$ lost = in − CO$_2$ out − carbon in products  (GC estimate)")
                b.plot(mk["el_h"], mk["CO2_lost_flow_sccm"], "s-", ms=2.5, lw=0.9,
                       color="#6C757D", alpha=0.8,
                       label="flow estimate (GC fractions rescaled to 100 %)")
                area = getattr(acfg, "electrode_area_cm2", 5.0)
                j_eq = 2 * getattr(acfg, "F", 96485.0) * mk["CO2_lost_umol_s"] * 1e-6 / area * 1000.0
                b2 = b.twinx()
                b2.plot(mk["el_h"], j_eq, alpha=0)      # scale only
                b2.set_ylabel("charge-equivalent  (mA cm$^{-2}$, 2e$^-$ per CO$_3^{2-}$)",
                              color="#8338EC")
                b.legend(fontsize=8)
            else:
                if np.isfinite(co2_base) and cmask.any():
                    ref = float(m.loc[(m["el_h"] >= lo_h) & (m["el_h"] <= hi_h),
                                      "CO2_out_sccm"].mean())
                    b.plot(m["el_h"], ref - m["CO2_out_sccm"], "o-", ms=3.5, lw=1.2,
                           color="#8338EC", label="CO$_2$-out deficit vs baseline")
                    b.legend(fontsize=8)
                b.set_title("(no MFC file found -> inlet unknown; deficit vs baseline shown)")
            b.axhline(0, ls=":", c="gray", lw=0.8)
            _shade(b); b.set_ylabel("flow  (sccm at the MFC reference)")
            b.set_xlabel("time from CP start  (h)"); b.grid(alpha=0.2)
            fig.tight_layout()
            save(fig, "252_CO2_crossover_balance")
            log_fn("   [done] 252_CO2_crossover_balance"); saved += 1
    except Exception as ex:
        log_fn(f"   [warn] 02B failed: {ex}")

    # ---------- 02C: anolyte chemistry on the SAME clock + correlation ----------
    try:
        cond = R.get("cond"); ph = R.get("ph")
        fig = plt.figure(figsize=(12.5, 9))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
        a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
        # (a) conductivity + pH on the experiment clock, late start marked
        drew = False
        if cond is not None and not getattr(cond, "empty", True):
            tc = (cond["datetime"] - T0).dt.total_seconds() / 3600.0
            sl = max(1, len(cond) // 3000)
            a.plot(tc.iloc[::sl], cond["cond_uS_cm"].iloc[::sl], "-", lw=1.2,
                   color="#264653", label="conductivity")
            a.set_ylabel("conductivity  (µS cm$^{-1}$)", color="#264653")
            if tc.iloc[0] > 0.05:
                a.axvline(tc.iloc[0], ls="--", c="#264653", lw=0.9, alpha=0.6)
                a.annotate(f"meter log starts {tc.iloc[0]:.1f} h after CP start",
                           (tc.iloc[0], 0.97), xycoords=("data", "axes fraction"),
                           rotation=90, va="top", ha="right", fontsize=8,
                           color="#264653", alpha=0.8)
            drew = True
        if ph is not None and not getattr(ph, "empty", True):
            a2 = a.twinx()
            tp = (ph["datetime"] - T0).dt.total_seconds() / 3600.0
            sl = max(1, len(ph) // 3000)
            a2.plot(tp.iloc[::sl], ph["pH"].iloc[::sl], "-", lw=1.2,
                    color="#E76F51", label="pH")
            a2.set_ylabel("pH", color="#E76F51")
            drew = True
        _shade(a)
        a.set_xlabel("time from CP start  (h)")
        a.set_title("Anolyte chemistry on the experiment clock "
                    "(late meter start appears at t > 0, not re-zeroed)")
        a.grid(alpha=0.2)
        # (b) outlet CO2 on the same clock
        b.plot(co2["el_h"], co2["y_CO2"] * 100, "o-", ms=3, lw=1.1, color="#264653")
        _shade(b); b.set_xlabel("time from CP start  (h)")
        b.set_ylabel("outlet CO$_2$  (%)"); b.grid(alpha=0.2)
        b.set_title("Outlet CO$_2$")
        # (c) correlation: FE_unaccounted vs conductivity at each GC time
        if cond is not None and not getattr(cond, "empty", True):
            xv, yv, tv = [], [], []
            for _, r_ in fe.iterrows():
                cv = ca.nearest_value(r_["datetime"], cond, "datetime", "cond_uS_cm")
                if np.isfinite(cv) and np.isfinite(r_["FE_unaccounted"]):
                    xv.append(cv); yv.append(r_["FE_unaccounted"]); tv.append(r_["el_h"])
            if len(xv) >= 3:
                sc = c.scatter(xv, yv, c=tv, cmap="viridis", s=22)
                fig.colorbar(sc, ax=c, label="time (h)", shrink=0.85)
                r = float(np.corrcoef(xv, yv)[0, 1])
                c.annotate(f"Pearson r = {r:+.2f}  (n={len(xv)})", (0.03, 0.95),
                           xycoords="axes fraction", va="top", fontsize=10,
                           bbox=dict(fc="white", ec="gray", alpha=0.8))
                c.set_xlabel("conductivity at GC time  (µS cm$^{-1}$)")
                c.set_ylabel("FE$_{unaccounted}$  (%)")
                c.set_title("Carbonate-crossover test")
                c.grid(alpha=0.2)
            else:
                c.axis("off")
        else:
            c.text(0.5, 0.5, "no conductivity file", ha="center", va="center",
                   color="gray"); c.axis("off")
        if drew or True:
            fig.tight_layout()
            save(fig, "253_CO2_vs_anolyte")
            log_fn("   [done] 253_CO2_vs_anolyte"); saved += 1
    except Exception as ex:
        log_fn(f"   [warn] 02C failed: {ex}")

    # ---------- 02D: theoretical vs actual CO2 consumption (rate + cumulative) ----------
    # theoretical (electrochemical) CO2 consumed = CO produced, since CO2RR to CO
    # is 1:1 (I*FE_CO/2F).  actual CO2 consumed = CO2_in - CO2_out (needs MFC).
    # their difference is CO2 removed by non-Faradaic routes: carbonate
    # crossover + dissolution.  Integrated over time it shows the deficit grow.
    try:
        molar_vol = vm_ref               # every flow below is in sccm at the MFC reference
        m = cb.dropna(subset=["out_dry_sccm", "CO2_out_sccm"]) if not cb.empty else cb
        if not m.empty:
            m = pd.DataFrame({
                "el_h": m["el_h"].to_numpy(),
                "co_prod_sccm": m["C_products_sccm"].to_numpy(),          # theoretical
                "co2_out_sccm": m["CO2_out_sccm"].to_numpy(),
                # current-based ideal demand (all charge -> CO): I/2F
                "co2_ideal_sccm": m["electrons_umol_s"].to_numpy() / 2 * 1e-6 * vm_ref * 60_000.0,
                "mfc_sccm": m["CO2_in_sccm"].to_numpy(),
            }).sort_values("el_h").reset_index(drop=True)
            have_mfc = bool(m["mfc_sccm"].notna().any())
            if have_mfc:
                m = m.dropna(subset=["mfc_sccm"])
            if not m.empty:
                def _cumtrapz(y, x):        # x in hours -> integrate to sccm*min = mL
                    y = np.asarray(y, float); x = np.asarray(x, float) * 60.0
                    out = np.zeros(len(y))
                    if len(y) > 1:
                        out[1:] = np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2.0)
                    return out                # mL of gas (sccm are mL/min)

                fig, (a, b) = plt.subplots(2, 1, figsize=(12, 9))
                # --- top: instantaneous rates ---
                a.plot(m["el_h"], m["co_prod_sccm"], "s-", ms=3.5, lw=1.3,
                       color="#E63946",
                       label="theoretical (electrochemical) = CO produced")
                if have_mfc:
                    m["co2_consumed_sccm"] = m["mfc_sccm"] - m["co2_out_sccm"]
                    a.plot(m["el_h"], m["co2_consumed_sccm"], "o-", ms=3.5, lw=1.3,
                           color="#264653", label="actual CO$_2$ consumed (in − out)")
                    a.fill_between(m["el_h"], m["co_prod_sccm"], m["co2_consumed_sccm"],
                                   where=(m["co2_consumed_sccm"] >= m["co_prod_sccm"]),
                                   color="#8338EC", alpha=0.18,
                                   label="excess = crossover + dissolution")
                a.plot(m["el_h"], m["co2_ideal_sccm"], ":", lw=1.1, color="gray",
                       label="ideal demand if 100% CO (I/2F)")
                _shade(a)
                a.set_ylabel("CO$_2$ rate  (sccm)")
                a.set_title("Theoretical vs actual CO$_2$ consumption")
                a.legend(fontsize=8); a.grid(alpha=0.2)
                # --- bottom: cumulative (mmol) ---
                theo_ml = _cumtrapz(m["co_prod_sccm"], m["el_h"].values)
                theo_mmol = theo_ml / molar_vol
                b.plot(m["el_h"], theo_mmol, "-", lw=1.6, color="#E63946",
                       label="cumulative theoretical (CO made)")
                if have_mfc:
                    act_mmol = _cumtrapz(m["co2_consumed_sccm"], m["el_h"].values) / molar_vol
                    b.plot(m["el_h"], act_mmol, "-", lw=1.6, color="#264653",
                           label="cumulative actual CO$_2$ consumed")
                    b.fill_between(m["el_h"], theo_mmol, act_mmol,
                                   where=(act_mmol >= theo_mmol),
                                   color="#8338EC", alpha=0.2)
                    gap = float(act_mmol[-1] - theo_mmol[-1])
                    b.annotate(f"CO$_2$ to crossover/dissolution by end:\n"
                               f"{gap:+.2f} mmol  ({gap * molar_vol:.0f} mL)",
                               (0.99, 0.05), xycoords="axes fraction", ha="right",
                               fontsize=10, color="#8338EC",
                               bbox=dict(fc="white", ec="#8338EC", alpha=0.85))
                _shade(b)
                b.set_ylabel("cumulative CO$_2$  (mmol)")
                b.set_xlabel("time from CP start  (h)")
                b.legend(fontsize=8, loc="upper left"); b.grid(alpha=0.2)
                if not have_mfc:
                    a.text(0.5, 0.94, "no MFC file -> inlet unknown; actual "
                           "consumption not shown (theoretical only)",
                           transform=a.transAxes, ha="center", fontsize=9,
                           color="gray")
                fig.tight_layout()
                save(fig, "254_CO2_theoretical_vs_actual")
                log_fn("   [done] 254_CO2_theoretical_vs_actual"); saved += 1
    except Exception as ex:
        log_fn(f"   [warn] 02D failed: {ex}")

    # ---------- 02E: carbon balance: CO2 per electron, closure, cumulative ----------
    try:
        if not cb.empty and "CO2_per_e_flow" in cb_summ:
            save(carbon_balance.figure(cb, cb_summ, cb_ano), "201_carbon_balance")
            log_fn("   [done] 201_carbon_balance"); saved += 1
    except Exception as ex:
        log_fn(f"   [warn] 02E failed: {ex}")

    if saved == 0:
        log_fn("   [co2] no CO2 diagnostics could be drawn (missing data?)")
