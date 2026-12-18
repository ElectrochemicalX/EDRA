"""
carbon_balance.py
=================
The one carbon balance of the cathode gas stream, and the conventions it
rests on. Every experiment goes through this module, so the CO2 lost to
(bi)carbonate is the same number everywhere.

Conventions (options in the "GC calibration and FE" section)
------------------------------------------------------------
inlet    The MFC reading is in sccm: mL/min at the MFC's reference temperature
         (MFC_REF_TEMP_C) and 1 atm. MFC_GAS_FACTOR multiplies it when the MFC
         is not calibrated for CO2.
outlet   The outlet flow meter reads mL/min at the meter. MOLAR_VOLUME_L_MOL
         converts it to mol/s (24.2 L/mol = 22 C, 24.30 = 23 C, 24.47 = 25 C,
         all at 1 atm). With OUTLET_FLOW_BASIS = "wet" the gas at the meter
         still holds water vapour (saturated at OUTLET_WATER_TEMP_C) while the
         GC sees dry gas, so the dry flow is the reading x (1 - y_H2O). With a
         drying column (e.g. Drierite) before the meter, use "dry".
GC       Mole fractions are on the dry basis.

Per GC injection
----------------
    n_in        CO2 fed                               (mol/s)
    n_out       dry outlet gas                        (mol/s)
    closure     y_CO2 + y_CO + y_H2 (+ y_CH4 + y_C2H4): 1.00 when the GC sees
                everything in the outlet and its calibrations are right
    CO2 lost    n_in - CO2 out - carbon in gas products
                  "GC"    estimate: fractions as calibrated
                  "flow"  estimate: fractions rescaled to sum to 1, i.e. the
                          outlet is taken to be only CO2 + products + H2
                The two agree when the closure is 1; their spread is the
                uncertainty that an imperfect closure puts on the balance.
    CO2 per e-  CO2 lost / (I/F). Every electron makes one OH- at the cathode:
                  CO2 + 2 OH- -> CO3^2- + H2O    0.5 CO2 per electron
                  CO2 +   OH- -> HCO3-           1.0 CO2 per electron
                so 0.5 means carbonate carries the charge through the
                membrane, 1.0 bicarbonate, below 0.5 part of it is OH-.
    single-pass conversion   carbon in gas products / CO2 fed
    CO2 consumed             (CO2 fed - CO2 out) / CO2 fed
    carbon efficiency        carbon in gas products / (products + CO2 lost)
    feed ratio               CO2 fed / (I/2F): 1 = just enough CO2 to turn
                             every electron pair into CO

Feed check
----------
GC injections taken BEFORE the electrolysis starts, with no products in the
gas (CO + H2 below 1 %), sample the feed itself. With a pure CO2 feed the GC
should then read about 100 % CO2. If it reads less, the closure gap is in the
measurement (GC calibration, dilution of the sample, air in the line) and
not made by the cell.

Anolyte
-------
The CO2 lost is integrated over the run and compared with what the anolyte
can absorb (ANOLYTE_TYPE, ANOLYTE_CONC_M, ANOLYTE_VOLUME_ML):
  KOH     CO2 + 2 OH- -> CO3^2-  until half the OH- is used (all carbonate),
          then CO2 + CO3^2- + H2O -> 2 HCO3-  until all is bicarbonate; only
          after that does the CO2 leave with the anode gas.
  KHCO3   already bicarbonate: it absorbs nothing, the CO2 that crosses is
          released at the anode (CO2 : O2 = 4 x CO2-per-electron : 1).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import diagnostics

R_GAS = 0.082057366          # L atm mol-1 K-1
FARADAY = 96485.0
FLAGS = ("closure_low", "closure_high", "no_inlet", "no_co2")
MIN_CO2 = 0.005              # outlet CO2 below 0.5 % = the CO2 peak was not integrated
PKA1_CO2 = 6.35              # apparent first pKa of dissolved CO2, 25 C
CO2_SOLUBILITY_M = 0.0334    # mol/L of CO2 dissolved under 1 atm CO2, 25 C


def _S(name, default):
    try:
        import settings as S
        v = getattr(S, name, default)
        return default if v is None else v
    except Exception:
        return default


# ═════════════════════════════════════════════════════════════════
#  conventions
# ═════════════════════════════════════════════════════════════════
def molar_volume(temp_C: float, pressure_kPa: float = 101.325) -> float:
    """Ideal-gas molar volume in L/mol."""
    return R_GAS * (float(temp_C) + 273.15) * 101.325 / float(pressure_kPa)


def water_fraction(temp_C: float, pressure_kPa: float = 101.325) -> float:
    """Mole fraction of water in gas saturated at temp_C (Buck equation)."""
    t = float(temp_C)
    p_sat = 0.61121 * np.exp((18.678 - t / 234.5) * (t / (257.14 + t)))     # kPa
    return float(min(max(p_sat / float(pressure_kPa), 0.0), 0.99))


def conventions() -> dict:
    """The flow conventions from the settings, with the derived numbers."""
    vm_out = float(_S("MOLAR_VOLUME_L_MOL", 24.2))
    basis = str(_S("OUTLET_FLOW_BASIS", "dry")).lower()
    t_wet = float(_S("OUTLET_WATER_TEMP_C", 23.0))
    y_w = water_fraction(t_wet) if basis == "wet" else 0.0
    t_ref = float(_S("MFC_REF_TEMP_C", 23.0))
    return dict(vm_out=vm_out, basis=basis, water_temp=t_wet, y_water=y_w,
                vm_out_eff=vm_out / (1.0 - y_w),
                mfc_ref_temp=t_ref, vm_mfc=molar_volume(t_ref),
                mfc_factor=float(_S("MFC_GAS_FACTOR", 1.0)),
                closure_tol=float(_S("QC_CLOSURE_TOL_PCT", 5.0)) / 100.0)


def outlet_molar_volume() -> float:
    """L of gas AT THE OUTLET METER per mol of DRY gas: the number the FE
    calculation and this balance divide the meter reading by."""
    return conventions()["vm_out_eff"]


def conventions_text(c: dict | None = None) -> list[str]:
    c = c or conventions()
    out = [f"inlet : MFC sccm referenced to {c['mfc_ref_temp']:g} °C, 1 atm "
           f"({c['vm_mfc']:.2f} L/mol)"
           + (f", x gas factor {c['mfc_factor']:g}" if c["mfc_factor"] != 1 else ""),
           f"outlet: flow-meter reading / {c['vm_out']:g} L/mol"
           + (f", measured wet: x {1 - c['y_water']:.4f} (water saturated at "
              f"{c['water_temp']:g} °C)" if c["basis"] == "wet" else ", measured dry"),
           "GC    : mole fractions on the dry basis"]
    return out


# ═════════════════════════════════════════════════════════════════
#  the balance
# ═════════════════════════════════════════════════════════════════
def load_co2(path, slope_co2=None, slope_is_pct=None, log_fn=print):
    """Outlet CO2 mole fraction per GC injection from the CO2 area column of
    the GC table. Calibration-standard injections are excluded (they contain
    calibration gas, not cell outlet). Returns Acquired_dt, conc_CO2_pct, y_CO2
    -- or None when the table has no CO2 area."""
    slope_co2 = float(_S("GC_SLOPE_CO2", 5_970_240.0) if slope_co2 is None else slope_co2)
    slope_is_pct = bool(_S("GC_SLOPE_IS_PERCENT", True) if slope_is_pct is None else slope_is_pct)
    try:
        df = pd.read_csv(path)
    except Exception as _e:
        diagnostics.note("CO2 diagnostics (02A-E)", "GC table could not be read; skipped", _e)
        return None
    col = next((c for c in df.columns if "CO2" in c.upper() and "AREA" in c.upper()), None)
    if col is None:
        log_fn("   [co2] GC export has no CO2 area column -> no measured outlet CO2")
        return None
    df["Acquired_dt"] = pd.to_datetime(df["Acquired_dt"], errors="coerce", dayfirst=False)
    df = df.dropna(subset=["Acquired_dt"]).reset_index(drop=True)
    stype = next((c for c in df.columns if c.strip().lower() == "sample type"), None)
    if stype is not None:
        is_std = df[stype].astype(str).str.contains("standard", case=False, na=False)
        # Only exclude standards when the export ALSO contains non-standard rows;
        # some GC methods label every injection "Standard", in which case the
        # label is meaningless and everything is kept.
        if is_std.any() and (~is_std).any():
            df = df[~is_std]
            log_fn(f"   [co2] excluded {int(is_std.sum())} calibration-standard "
                   f"injection(s)")
    div = 100.0 if slope_is_pct else 1.0
    out = pd.DataFrame({"Acquired_dt": df["Acquired_dt"]})
    out["conc_CO2_pct"] = pd.to_numeric(df[col], errors="coerce") / slope_co2
    out["y_CO2"] = (out["conc_CO2_pct"] / div).clip(lower=0)
    return out.dropna(subset=["y_CO2"]).reset_index(drop=True)


def _ns(values) -> np.ndarray:
    return pd.to_datetime(pd.Series(values)).astype("datetime64[ns]").astype("int64").to_numpy()


def inlet_flow(times, mfc, pre_start_min: float, pre_end_min: float) -> np.ndarray:
    """MFC reading for each GC time: the median over the same window before
    the injection as the outlet flow uses; the nearest reading if the window
    is empty (within 10 min), else NaN."""
    out = np.full(len(times), np.nan)
    if mfc is None or getattr(mfc, "empty", True) or "LogFlow" not in mfc:
        return out
    m = mfc.dropna(subset=["LogTime", "LogFlow"]).sort_values("LogTime")
    tm, q = _ns(m["LogTime"]), pd.to_numeric(m["LogFlow"], errors="coerce").to_numpy(float)
    if not len(tm):
        return out
    lo_w, hi_w = int(pre_start_min * 60e9), int(pre_end_min * 60e9)
    for i, t in enumerate(_ns(times)):
        a, b = np.searchsorted(tm, t - lo_w, "left"), np.searchsorted(tm, t - hi_w, "right")
        if b > a:
            out[i] = np.nanmedian(q[a:b])
        else:
            j = min(max(np.searchsorted(tm, t), 1), len(tm) - 1)
            j = j if abs(tm[j] - t) < abs(tm[j - 1] - t) else j - 1
            if abs(tm[j] - t) <= 10 * 60e9:
                out[i] = q[j]
    return out


def compute(fe: pd.DataFrame, co2: pd.DataFrame | None, mfc: pd.DataFrame | None,
            acfg, t0=None, log_fn=print) -> pd.DataFrame:
    """Carbon balance for every GC point of the electrolysis.

    fe    the FE table of fe_core.compute_fe (datetime, in_CP, I_mA, adm_sccm,
          y_CO, y_H2, [y_CH4, y_C2H4], qc_flags)
    co2   outlet CO2 per injection (Acquired_dt, y_CO2), or None
    mfc   inlet flow log (LogTime, LogFlow), or None
    """
    c = conventions()
    vm_out = float(getattr(acfg, "molar_vol", c["vm_out_eff"]))     # same as the FE
    d = fe[fe["in_CP"] == True].copy()                               # noqa: E712
    d["datetime"] = pd.to_datetime(d["datetime"]).astype("datetime64[ns]")
    d = d.sort_values("datetime").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame()
    t0 = pd.Timestamp(t0) if t0 is not None else d["datetime"].min()
    d["el_h"] = (d["datetime"] - t0).dt.total_seconds() / 3600.0

    if co2 is not None and not getattr(co2, "empty", True):
        g = co2[["Acquired_dt", "y_CO2"]].copy()
        g["Acquired_dt"] = pd.to_datetime(g["Acquired_dt"]).astype("datetime64[ns]")
        d = pd.merge_asof(d, g.sort_values("Acquired_dt"), left_on="datetime",
                          right_on="Acquired_dt", direction="nearest",
                          tolerance=pd.Timedelta(minutes=2)).drop(columns="Acquired_dt")
    else:
        d["y_CO2"] = np.nan
    num = lambda k: pd.to_numeric(d[k], errors="coerce").clip(lower=0) if k in d else 0.0
    y_co2, y_co, y_h2, y_ch4, y_c2h4 = (num(k) for k in ("y_CO2", "y_CO", "y_H2", "y_CH4", "y_C2H4"))
    # The feed is CO2, so a reading of (almost) 0 is a peak the GC did not
    # integrate: a missing value, not 0 % CO2.
    y_co2 = y_co2.where(y_co2 > MIN_CO2)
    closure = y_co2 + y_co + y_h2 + y_ch4 + y_c2h4
    y_c_prod = y_co + y_ch4 + 2 * y_c2h4                       # carbon atoms in gas products

    pre_a = float(getattr(acfg, "adm_pre_start_min", 7.0))
    pre_b = float(getattr(acfg, "adm_pre_end_min", 4.0))
    mfc_sccm = inlet_flow(d["datetime"], mfc, pre_a, pre_b)
    adm = pd.to_numeric(d["adm_sccm"], errors="coerce")
    n_in = mfc_sccm * c["mfc_factor"] * 1e-3 / 60.0 / c["vm_mfc"]          # mol/s
    n_out = adm * 1e-3 / 60.0 / vm_out
    n_e = pd.to_numeric(d["I_mA"], errors="coerce").abs() / 1000.0 / FARADAY
    n_e = n_e.where(n_e > 1e-9)
    n_co2_out, n_prod = n_out * y_co2, n_out * y_c_prod
    lost_gc = n_in - n_co2_out - n_prod
    lost_flow = n_in - n_out * (y_co2 + y_c_prod) / closure.where(closure > 0)
    # no CO2 peak in the GC table: only the flow estimate is possible, taking
    # the outlet to be CO2 apart from the measured products and H2
    have_co2 = y_co2.notna() if hasattr(y_co2, "notna") else pd.Series(False, index=d.index)
    lost_flow = lost_flow.where(have_co2, n_in - n_out * (1.0 - y_h2 - y_ch4 - y_c2h4 + y_c_prod - y_co))

    to_sccm = c["vm_mfc"] * 60e3                # mol/s -> sccm at the MFC reference
    out = pd.DataFrame({
        "datetime": d["datetime"], "el_h": d["el_h"], "I_mA": d["I_mA"],
        "mfc_sccm": mfc_sccm, "adm_sccm": adm,
        "y_CO2": y_co2, "y_CO": y_co, "y_H2": y_h2,
    })
    if "y_CH4" in d:
        out["y_CH4"], out["y_C2H4"] = y_ch4, y_c2h4
    out["closure"] = closure
    if "FE_total" in d:
        out["FE_total"] = pd.to_numeric(d["FE_total"], errors="coerce")
    out["CO2_in_umol_s"] = n_in * 1e6
    out["out_dry_umol_s"] = n_out * 1e6
    out["CO2_out_umol_s"] = n_co2_out * 1e6
    out["C_products_umol_s"] = n_prod * 1e6
    out["CO2_lost_umol_s"] = lost_gc * 1e6
    out["CO2_lost_flow_umol_s"] = lost_flow * 1e6
    out["electrons_umol_s"] = n_e * 1e6
    out["CO2_per_e"] = lost_gc / n_e
    out["CO2_per_e_flow"] = lost_flow / n_e
    out["single_pass_conv_pct"] = n_prod / n_in * 100
    out["CO2_consumed_pct"] = (n_in - n_co2_out) / n_in * 100
    out["carbon_eff_pct"] = (n_prod / (n_prod + lost_gc).where((n_prod + lost_gc) > 0)) * 100
    out["feed_ratio"] = n_in / (n_e / 2.0)
    # the same flows in sccm at the MFC reference, for figures
    out["CO2_in_sccm"] = n_in * to_sccm
    out["out_dry_sccm"] = n_out * to_sccm
    out["CO2_out_sccm"] = n_co2_out * to_sccm
    out["C_products_sccm"] = n_prod * to_sccm
    out["CO2_lost_sccm"] = lost_gc * to_sccm
    out["CO2_lost_flow_sccm"] = lost_flow * to_sccm

    tol = c["closure_tol"]
    flags = []
    for i in range(len(out)):
        f = []
        if not have_co2.iloc[i]:
            f.append("no_co2")
        elif np.isfinite(closure.iloc[i]):
            if closure.iloc[i] < 1 - tol:
                f.append("closure_low")
            elif closure.iloc[i] > 1 + tol:
                f.append("closure_high")
        if not np.isfinite(mfc_sccm[i]):
            f.append("no_inlet")
        flags.append(";".join(f))
    out["cb_flags"] = flags
    out["qc_flags"] = (d["qc_flags"].astype("object").where(d["qc_flags"].notna(), "").astype(str)
                       if "qc_flags" in d else "")
    # the points the summaries below use: no FE quality flag, unless the user
    # chose otherwise for the point (fe_core, column qc_by_hand). A point
    # without an FE value (no current yet) still has flows, so it stays in.
    by_hand = (d["qc_by_hand"].astype("object").where(d["qc_by_hand"].notna(), "").astype(str)
               if "qc_by_hand" in d else pd.Series("", index=d.index))
    out["qc_ok"] = ((out["qc_flags"].eq("").to_numpy() | by_hand.eq("in").to_numpy())
                    & ~by_hand.eq("out").to_numpy())
    n = {f: int(out["cb_flags"].str.contains(f).sum()) for f in FLAGS}
    if any(n.values()):
        log_fn("   [carbon] flagged: " + ", ".join(f"{k} {v}" for k, v in n.items() if v))
    return out


def feed_check(fe: pd.DataFrame, co2: pd.DataFrame | None, t0) -> dict:
    """What the GC reads on the feed gas: injections before the electrolysis
    starts with no products in the gas. {} when there is none."""
    if co2 is None or getattr(co2, "empty", True) or fe is None or fe.empty or t0 is None:
        return {}
    d = fe.copy()
    d["datetime"] = pd.to_datetime(d["datetime"]).astype("datetime64[ns]")
    d = d[d["datetime"] < pd.Timestamp(t0)].sort_values("datetime")
    if d.empty:
        return {}
    g = co2[["Acquired_dt", "y_CO2"]].copy()
    g["Acquired_dt"] = pd.to_datetime(g["Acquired_dt"]).astype("datetime64[ns]")
    d = pd.merge_asof(d, g.sort_values("Acquired_dt"), left_on="datetime", right_on="Acquired_dt",
                      direction="nearest", tolerance=pd.Timedelta(minutes=2))
    prod = sum(pd.to_numeric(d[k], errors="coerce").fillna(0).clip(lower=0)
               for k in ("y_CO", "y_H2", "y_CH4", "y_C2H4") if k in d)
    ok = d[(prod < 0.01) & (d["y_CO2"] > 0.5)]         # a blank / air injection reads ~0 CO2
    if ok.empty:
        return {}
    return dict(n=int(len(ok)), CO2_pct=float(ok["y_CO2"].median() * 100),
                CO2_pct_min=float(ok["y_CO2"].min() * 100), CO2_pct_max=float(ok["y_CO2"].max() * 100),
                last=str(ok["datetime"].iloc[-1]))


def _fe_ok(cb: pd.DataFrame) -> pd.Series:
    """The points the summaries use: no FE quality flag, unless chosen
    otherwise by hand (column qc_ok; a table from before that column: those
    without an FE quality flag)."""
    if "qc_ok" in cb.columns:
        return cb["qc_ok"].astype(str).str.lower().eq("true")
    return cb["qc_flags"].eq("")


def _good(cb: pd.DataFrame) -> pd.DataFrame:
    """Points the summary uses: a current, an inlet, an outlet CO2 reading and
    no FE quality flag (closure flags stay in: an off closure is usually the
    whole run, and it is reported next to the result)."""
    ok = (_fe_ok(cb) & cb["CO2_per_e_flow"].notna() & cb["electrons_umol_s"].notna()
          & ~cb["cb_flags"].str.contains("no_inlet"))
    return cb[ok]


SUMMARY_KEYS = ("closure", "CO2_per_e", "CO2_per_e_flow", "CO2_lost_umol_s", "CO2_lost_flow_umol_s",
                "single_pass_conv_pct", "CO2_consumed_pct", "carbon_eff_pct", "feed_ratio")


def verdict(r: float) -> str:
    """Plain words for a CO2-per-electron ratio."""
    if not np.isfinite(r):
        return "not available"
    if r < 0.4:
        return "below carbonate alone: part of the charge crosses as OH⁻"
    if r <= 0.6:
        return "carbonate (CO₃²⁻) carries the charge"
    if r < 0.9:
        return "between carbonate (0.5) and bicarbonate (1.0)"
    if r <= 1.1:
        return "bicarbonate (HCO₃⁻) carries the charge"
    return ("more than (bi)carbonate transport can take: CO₂ is also lost another way "
            "(absorbed by a flowing electrolyte, a leak) or a flow is off")


def scale_hint(summ: dict) -> str:
    """What the total FE says about WHY the closure is off ('' if nothing)."""
    fe, fr = summ.get("FE_total"), summ.get("FE_total_if_rescaled")
    if fe is None or fr is None or not (np.isfinite(fe) and np.isfinite(fr)) or summ.get("closure_ok", True):
        return ""
    if abs(fr - 100) < 3 and abs(fe - 100) > 5:
        return ("That would close the FE balance as well, so a common factor on all GC fractions\n"
                "(diluted sample, loop pressure) is the likely cause, and every FE is low by it.")
    if fr > 103 and summ.get("closure", 1) < 1:
        return ("That is above 100 %, which a common factor cannot give: more likely the CO₂\n"
                "reading alone is low, and the FE values are not affected.")
    return ""


def summarise(cb: pd.DataFrame, area_cm2: float | None = None, bin_mA_cm2: float | None = None) -> dict:
    """Run-level numbers (medians over the usable points) and a table per
    current density."""
    if cb is None or cb.empty:
        return {}
    g = _good(cb)
    c = conventions()
    s: dict = {"n_points": int(len(cb)), "n_used": int(len(g)),
               "n_closure_flagged": int(cb["cb_flags"].str.contains("closure").sum()),
               "closure_tol_pct": c["closure_tol"] * 100}
    if g.empty:
        return s
    for k in SUMMARY_KEYS:
        s[k] = float(g[k].median())
    s["closure_p10"], s["closure_p90"] = (float(g["closure"].quantile(q)) for q in (0.1, 0.9))
    if "FE_total" in g and g["FE_total"].notna().any():
        # If every GC fraction is low by the same factor (diluted sample, loop
        # pressure), every FE is low by it too: what the total FE would then be.
        s["FE_total"] = float(g["FE_total"].median())
        if np.isfinite(s["closure"]) and s["closure"] > 0:
            s["FE_total_if_rescaled"] = float((g["FE_total"] / g["closure"]).median())
    s["verdict"] = verdict(s["CO2_per_e"])
    s["verdict_flow"] = verdict(s["CO2_per_e_flow"])
    s["has_co2"] = bool(np.isfinite(s["closure"]))
    s["closure_ok"] = bool(not s["has_co2"] or abs(s["closure"] - 1.0) <= c["closure_tol"])
    s["scale_hint"] = scale_hint(s)
    if area_cm2 and bin_mA_cm2:
        j = (g["I_mA"].abs() / float(area_cm2) / float(bin_mA_cm2)).round() * float(bin_mA_cm2)
        rows = []
        for jv, q in g.groupby(j):
            rows.append(dict(j_mA_cm2=float(jv), n=int(len(q)),
                             **{k: float(q[k].median()) for k in SUMMARY_KEYS}))
        s["by_current"] = rows
    return s


# ═════════════════════════════════════════════════════════════════
#  anolyte
# ═════════════════════════════════════════════════════════════════
def _cumulative_mol(el_h, umol_s) -> np.ndarray:
    """Running integral of a rate in µmol/s over hours -> mol. Missing values
    are bridged by interpolation."""
    t = np.asarray(el_h, float) * 3600.0
    y = pd.Series(np.asarray(umol_s, float)).interpolate(limit_direction="both").to_numpy() * 1e-6
    out = np.zeros(len(t))
    if len(t) > 1:
        out[1:] = np.cumsum(np.diff(t) * (y[1:] + y[:-1]) / 2.0)
    return out


def _reach(el_h, cum, target) -> float:
    """Time (h) at which a running total first reaches target, else NaN."""
    cum = np.asarray(cum, float)
    idx = np.nonzero(cum >= target)[0]
    if target <= 0 or not len(idx):
        return np.nan
    i = int(idx[0])
    if i == 0:
        return float(el_h[0])
    f = (target - cum[i - 1]) / (cum[i] - cum[i - 1]) if cum[i] > cum[i - 1] else 0.0
    return float(el_h[i - 1] + f * (el_h[i] - el_h[i - 1]))


def _meter(df, col, t0):
    """First and last reading of a pH / conductivity log on the run clock."""
    if df is None or getattr(df, "empty", True) or col not in df:
        return None
    d = df.dropna(subset=["datetime", col]).sort_values("datetime")
    if len(d) < 2:
        return None
    h = (pd.to_datetime(d["datetime"]) - pd.Timestamp(t0)).dt.total_seconds() / 3600.0
    k = min(5, max(1, len(d) // 4))
    return dict(start=float(d[col].iloc[:k].mean()), end=float(d[col].iloc[-k:].mean()),
                from_h=float(h.iloc[0]), to_h=float(h.iloc[-1]), n=int(len(d)))


def anolyte(cb: pd.DataFrame, ph=None, cond=None, t0=None) -> dict:
    """What the integrated CO2 loss means for the anolyte, and what the pH
    and conductivity logs show."""
    kind = str(_S("ANOLYTE_TYPE", "KHCO3")).strip().upper()
    conc, vol = float(_S("ANOLYTE_CONC_M", 0.05)), float(_S("ANOLYTE_VOLUME_ML", 200.0))
    a: dict = {"type": kind, "conc_M": conc, "volume_mL": vol}
    if cb is None or cb.empty or kind in ("NONE", ""):
        return a
    use = cb[cb["CO2_lost_flow_umol_s"].notna() & _fe_ok(cb)]
    if len(use) < 2:
        return a
    t = use["el_h"].to_numpy(float)
    n_inv = conc * vol / 1000.0                                  # mol of OH- or HCO3-
    a["inventory_mmol"] = n_inv * 1e3
    a["from_h"], a["to_h"] = float(t[0]), float(t[-1])
    for tag, col in (("", "CO2_lost_umol_s"), ("_flow", "CO2_lost_flow_umol_s")):
        cum = _cumulative_mol(t, use[col])
        a[f"lost_mmol{tag}"] = float(cum[-1] * 1e3)
        if n_inv > 0:
            a[f"lost_per_inventory{tag}"] = float(cum[-1] / n_inv)
        if kind == "KOH" and n_inv > 0:
            a[f"t_carbonate_h{tag}"] = _reach(t, cum, n_inv / 2.0)
            a[f"t_bicarbonate_h{tag}"] = _reach(t, cum, n_inv)
    if kind == "KOH" and n_inv > 0:
        x = a["lost_per_inventory"] if np.isfinite(a["lost_per_inventory"]) else a["lost_per_inventory_flow"]
        a["state"] = ("KOH with some carbonate: still strongly alkaline" if x < 0.4 else
                      "close to all carbonate: pH should have fallen to about 11-12" if x < 0.6 else
                      "carbonate turning into bicarbonate: pH about 9-11" if x < 1.0 else
                      "all bicarbonate: the CO₂ that crosses now leaves with the anode gas")
    elif kind == "KHCO3":
        r = float(use["CO2_per_e"].median())
        r = r if np.isfinite(r) else float(use["CO2_per_e_flow"].median())
        if r <= 1.1:                       # above that the CO2 is not carried by the charge
            a["anode_CO2_per_O2"] = 4.0 * r
        if conc > 0:
            # pH = pKa1 + log([HCO3-]/[CO2(aq)]); fresh bicarbonate is about 8.3
            a["pH_CO2_saturated"] = float(PKA1_CO2 + np.log10(conc / CO2_SOLUBILITY_M))
        a["state"] = ("bicarbonate anolyte absorbs nothing: the CO₂ that crosses is released "
                      "at the anode")
    if t0 is not None:
        a["pH"] = _meter(ph, "pH", t0)
        a["cond_uS_cm"] = _meter(cond, "cond_uS_cm", t0)
    return a


# ═════════════════════════════════════════════════════════════════
#  outputs
# ═════════════════════════════════════════════════════════════════
def _fmt(x, f=".2f"):
    try:
        return format(float(x), f) if np.isfinite(float(x)) else "–"
    except (TypeError, ValueError):
        return "–"


def text_lines(summ: dict, ano: dict, conv: dict | None = None) -> list[str]:
    conv = conv or conventions()
    L = ["CARBON BALANCE OF THE CATHODE GAS", "=" * 78, "Conventions"]
    L += ["  " + x for x in conventions_text(conv)]
    L += ["", f"GC points: {summ.get('n_points', 0)} in the electrolysis, "
              f"{summ.get('n_used', 0)} used (inlet, outlet CO₂ and current present, no FE flag)"]
    if "CO2_per_e_flow" not in summ:
        L.append("No point has everything the balance needs (MFC file, outlet flow, current).")
        return L
    pct = lambda k: _fmt(summ[k] * 100, "6.1f")
    L += ["", "Medians over the points used"]
    if summ.get("has_co2"):
        L.append(f"  mole-fraction closure    {pct('closure')} %   "
                 f"(10-90 %: {summ['closure_p10'] * 100:.1f}-{summ['closure_p90'] * 100:.1f}; "
                 f"expected 100 ± {summ['closure_tol_pct']:g})")
    else:
        L.append("  mole-fraction closure         –     (the GC table has no CO₂ peak: only the flow "
                 "estimate, which takes the rest of the outlet to be CO₂)")
    L += [f"  CO₂ lost                 {_fmt(summ['CO2_lost_umol_s'], '6.2f')} µmol/s  (GC estimate)   "
          f"{_fmt(summ['CO2_lost_flow_umol_s'])} µmol/s (flow estimate)",
          f"  CO₂ lost per electron    {_fmt(summ['CO2_per_e'], '6.2f')}          (GC estimate)   "
          f"{_fmt(summ['CO2_per_e_flow'])}        (flow estimate)",
          f"      0.5 = carbonate, 1.0 = bicarbonate.  GC: {summ['verdict']}.",
          f"      flow: {summ['verdict_flow']}.",
          f"  single-pass conversion   {_fmt(summ['single_pass_conv_pct'], '6.1f')} %   (carbon in gas products / CO₂ fed)",
          f"  CO₂ consumed             {_fmt(summ['CO2_consumed_pct'], '6.1f')} %   ((fed - out) / fed)",
          f"  carbon efficiency        {_fmt(summ['carbon_eff_pct'], '6.1f')} %   (products / (products + lost))",
          f"  feed ratio               {_fmt(summ['feed_ratio'], '6.2f')}     (CO₂ fed / (I/2F))"]
    if max(summ["CO2_per_e_flow"], summ["CO2_per_e"] if np.isfinite(summ["CO2_per_e"]) else 0) > 1.1:
        L += ["", "  More than 1 CO₂ per electron cannot be carried by the charge: the CO₂ is absorbed",
              "  chemically (normal in a half-cell with a flowing electrolyte). The per-electron number",
              "  then depends on the current; compare the CO₂ lost in µmol/s instead."]
    if "feed_CO2_pct" in summ:
        L += ["", f"  Feed check: on {summ['feed_n']} injection(s) before the electrolysis, with no products "
                  f"in the gas,",
              f"  the GC reads {summ['feed_CO2_pct']:.1f} % CO₂ "
              f"({summ['feed_CO2_pct_min']:.1f}-{summ['feed_CO2_pct_max']:.1f}). A pure CO₂ feed should read about 100 %."]
        if "feed_slope_for_100" in summ and abs(summ["feed_CO2_pct"] - 100) > 1:
            L += [f"  For the feed to read 100 %, GC_SLOPE_CO2 would be {summ['feed_slope_for_100']:,.0f} "
                  f"(it is {summ['feed_slope_now']:,.0f})."]
        if abs(summ["feed_CO2_pct"] - 100) > summ["closure_tol_pct"]:
            L += ["  -> The gap is there without any current, so it is not made by the cell. Either the GC",
                  "     under-reads (then the flow estimate is the one to trust) or the gas really holds",
                  "     that much air/N₂ (then the GC estimate is). To tell which, run the calibration",
                  "     standard through the same sampling path: if CO and H₂ also read low by this",
                  "     factor, the whole sample is diluted or at a lower loop pressure than at",
                  "     calibration, and every FE is low by the same factor; if they read right, only",
                  "     the CO₂ calibration is off (often: calibrated at low CO₂, used near 100 %)",
                  "     and the FE values are not affected."]
    if not summ.get("closure_ok", True):
        gap = (1 - summ["closure"]) * 100
        L += ["", f"  ! The GC fractions sum to {summ['closure'] * 100:.1f} %, not 100 %: "
                  f"{abs(gap):.1f} % of the dry outlet gas is "
                  + ("not seen by the GC." if gap > 0 else "counted twice."),
              "    Until that is explained, read the two estimates as a range. Usual causes: a GC",
              "    calibration slope (CO₂ is the largest term), air or N₂ in the line, a pressure",
              "    difference between calibration and sampling, or an outlet flow reading that is",
              "    not on the same (dry) basis as the GC."]
        if "FE_total_if_rescaled" in summ:
            L += [f"    Total FE of these points: {summ['FE_total']:.1f} %. If every GC fraction were low by the",
                  f"    same factor, every FE would be too, and the total would be {summ['FE_total_if_rescaled']:.1f} %."]
            L += ["    " + x for x in scale_hint(summ).split("\n") if x]
    if summ.get("by_current"):
        L += ["", "Per current density (medians)",
              f"  {'j/mA cm⁻²':>10} {'n':>4} {'closure/%':>10} {'CO₂/e⁻ GC':>10} {'CO₂/e⁻ flow':>12} "
              f"{'conv/%':>7} {'C eff/%':>8} {'feed':>6}"]
        for r in summ["by_current"]:
            L.append(f"  {r['j_mA_cm2']:>10.0f} {r['n']:>4d} {_fmt(r['closure'] * 100, '.1f'):>10} "
                     f"{_fmt(r['CO2_per_e']):>10} {_fmt(r['CO2_per_e_flow']):>12} "
                     f"{_fmt(r['single_pass_conv_pct'], '.1f'):>7} {_fmt(r['carbon_eff_pct'], '.1f'):>8} "
                     f"{_fmt(r['feed_ratio']):>6}")
    L += ["", "ANOLYTE", "-" * 78]
    if "inventory_mmol" not in ano:
        L.append("  not evaluated (ANOLYTE_TYPE is none, or too few points)")
        return L
    L += [f"  {ano['conc_M']:g} M {ano['type']}, {ano['volume_mL']:g} mL = {ano['inventory_mmol']:.1f} mmol",
          f"  CO₂ lost from the cathode gas between {ano['from_h']:.1f} and {ano['to_h']:.1f} h: "
          f"{_fmt(ano['lost_mmol'], '.1f')} mmol (GC estimate), {_fmt(ano['lost_mmol_flow'], '.1f')} mmol (flow estimate)",
          f"  = {_fmt(ano.get('lost_per_inventory'))} (GC) / {_fmt(ano.get('lost_per_inventory_flow'))} (flow) "
          f"times the {'OH⁻' if ano['type'] == 'KOH' else 'HCO₃⁻'} in the anolyte"]
    if ano["type"] == "KOH":
        L += [f"  all carbonate after     {_fmt(ano.get('t_carbonate_h'), '.1f')} h (GC) / "
              f"{_fmt(ano.get('t_carbonate_h_flow'), '.1f')} h (flow)   (– = not reached in this run)",
              f"  all bicarbonate after   {_fmt(ano.get('t_bicarbonate_h'), '.1f')} h (GC) / "
              f"{_fmt(ano.get('t_bicarbonate_h_flow'), '.1f')} h (flow)"]
    elif ano["type"] == "KHCO3" and "anode_CO2_per_O2" in ano:
        L += [f"  expected anode gas: CO₂ : O₂ = {_fmt(ano.get('anode_CO2_per_O2'), '.1f')} : 1 "
              f"(2 : 1 for carbonate, 4 : 1 for bicarbonate)"]
    if ano.get("state"):
        L.append(f"  predicted: {ano['state']}")
    if "pH_CO2_saturated" in ano:
        L.append(f"  pH to expect: about 8.3 for the fresh solution, about {ano['pH_CO2_saturated']:.1f} "
                 f"once it is saturated with the CO₂ that crosses")
        if ano.get("pH"):
            sat = ano["pH"]["end"] < ano["pH_CO2_saturated"] + 0.6
            L.append("    -> the measured pH " + ("matches a CO₂-saturated anolyte: CO₂ does reach the anode"
                                                 if sat else "is above that: the anolyte is not CO₂-saturated"))
    for key, name, f in (("pH", "pH", ".2f"), ("cond_uS_cm", "conductivity (µS/cm)", ".0f")):
        m = ano.get(key)
        if m:
            L.append(f"  measured {name}: {m['start']:{f}} at {m['from_h']:.1f} h -> "
                     f"{m['end']:{f}} at {m['to_h']:.1f} h ({m['n']} readings)")
            if m["from_h"] > 1.0:
                L.append(f"    (logged only from {m['from_h']:.1f} h: the change before that is not seen)")
        elif key == "pH":
            L.append("  no pH log: the prediction cannot be compared with a measurement")
    return L


def write(cb: pd.DataFrame, summ: dict, ano: dict, out_dir: str, prefix: str = "201_carbon_balance",
          log_fn=print) -> None:
    """<prefix>.csv (per GC point), .txt (summary) and _summary.json (for the app)."""
    import os
    cols = [c for c in cb.columns if not c.endswith("_sccm") or c in ("mfc_sccm", "adm_sccm")]
    cb[cols].to_csv(os.path.join(out_dir, f"{prefix}.csv"), index=False, float_format="%.6g")
    with open(os.path.join(out_dir, f"{prefix}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(text_lines(summ, ano)) + "\n")
    flat = {k: v for k, v in summ.items() if k != "by_current"}
    with open(os.path.join(out_dir, f"{prefix}_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": flat, "by_current": summ.get("by_current", []), "anolyte": ano,
                   "conventions": conventions()}, fh, indent=2, default=float)
    log_fn(f"   [done] wrote {prefix}.csv, {prefix}.txt")


def figure(cb: pd.DataFrame, summ: dict, ano: dict):
    """02E: flows, CO2 lost per electron, closure, cumulative loss."""
    import matplotlib.pyplot as plt
    g = cb[_fe_ok(cb)]
    tol = conventions()["closure_tol"]
    fig, ax = plt.subplots(4, 1, figsize=(12, 13), sharex=True)
    a, b, c, d = ax
    a.plot(g["el_h"], g["CO2_in_umol_s"], "-", lw=1.2, color="gray", label="CO$_2$ fed (MFC)")
    a.plot(g["el_h"], g["out_dry_umol_s"], "^-", ms=3, lw=1.0, color="#F4A261", label="dry outlet gas")
    a.plot(g["el_h"], g["CO2_out_umol_s"], "o-", ms=3, lw=1.1, color="#264653", label="CO$_2$ out")
    a.plot(g["el_h"], g["C_products_umol_s"], "s-", ms=3, lw=1.0, color="#E63946",
           label="carbon in gas products")
    a.plot(g["el_h"], g["CO2_lost_umol_s"], "o-", ms=3, lw=1.1, color="#8338EC", label="CO$_2$ lost (GC)")
    a.set_ylabel("flow  (µmol s$^{-1}$)")
    a.set_title("Carbon balance of the cathode gas")
    a.legend(fontsize=8, ncol=3)

    b.axhspan(0.4, 0.6, color="#2A9D8F", alpha=0.10)
    b.axhspan(0.9, 1.1, color="#E9C46A", alpha=0.15)
    b.axhline(0.5, ls="--", c="#2A9D8F", lw=1.0)
    b.axhline(1.0, ls="--", c="#B8860B", lw=1.0)
    b.plot(g["el_h"], g["CO2_per_e"], "o-", ms=3, lw=1.1, color="#8338EC", label="GC estimate")
    b.plot(g["el_h"], g["CO2_per_e_flow"], "s-", ms=3, lw=1.0, color="#6C757D", alpha=0.85,
           label="flow estimate (fractions rescaled to 100 %)")
    side = b.secondary_yaxis("right")
    side.set_yticks([0.5, 1.0])
    side.set_yticklabels(["carbonate\nCO$_3^{2-}$", "bicarbonate\nHCO$_3^{-}$"], fontsize=8)
    lo = float(np.nanmin([g["CO2_per_e"].quantile(0.02), g["CO2_per_e_flow"].quantile(0.02), 0.3]))
    hi = float(np.nanmax([g["CO2_per_e"].quantile(0.98), g["CO2_per_e_flow"].quantile(0.98), 1.2]))
    b.set_ylim(lo - 0.1, hi + 0.1)
    b.set_ylabel("CO$_2$ lost per electron")
    b.legend(fontsize=8, loc="upper left", ncol=2)

    c.axhspan((1 - tol) * 100, (1 + tol) * 100, color="#2A9D8F", alpha=0.12)
    c.axhline(100, ls=":", c="gray", lw=0.9)
    c.plot(g["el_h"], g["closure"] * 100, "o-", ms=3, lw=1.1, color="#264653")
    c.set_ylabel("GC closure  (%)")
    if "closure" in summ:
        c.annotate(f"median {summ['closure'] * 100:.1f} %  (expected 100 ± {tol * 100:g})",
                   (0.01, 0.06), xycoords="axes fraction", fontsize=9,
                   bbox=dict(fc="white", ec="gray", alpha=0.85))

    use = g[g["CO2_lost_umol_s"].notna()]
    if len(use) > 1:
        t = use["el_h"].to_numpy(float)
        d.plot(t, _cumulative_mol(t, use["CO2_lost_umol_s"]) * 1e3, "-", lw=1.6, color="#8338EC",
               label="cumulative CO$_2$ lost (GC)")
        d.plot(t, _cumulative_mol(t, use["CO2_lost_flow_umol_s"]) * 1e3, "-", lw=1.3, color="#6C757D",
               label="cumulative CO$_2$ lost (flow)")
        inv = ano.get("inventory_mmol")
        if inv and ano.get("type") == "KOH":
            d.axhline(inv / 2, ls="--", c="#2A9D8F", lw=1.0)
            d.axhline(inv, ls="--", c="#B8860B", lw=1.0)
            d.annotate("anolyte all carbonate", (0.01, inv / 2), xycoords=("axes fraction", "data"),
                       va="bottom", fontsize=8, color="#2A9D8F")
            d.annotate("anolyte all bicarbonate", (0.01, inv), xycoords=("axes fraction", "data"),
                       va="bottom", fontsize=8, color="#B8860B")
        elif inv:
            d.annotate(f"anolyte: {ano['conc_M']:g} M {ano['type']}, {ano['volume_mL']:g} mL = "
                       f"{inv:.0f} mmol; it absorbs nothing, the CO$_2$ leaves at the anode",
                       (0.01, 0.9), xycoords="axes fraction", fontsize=8.5, color="#444444")
        d.legend(fontsize=8, loc="lower right")
    d.set_ylabel("CO$_2$ lost  (mmol)")
    d.set_xlabel("time from start of electrolysis  (h)")
    for x in ax:
        x.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def run(R: dict, acfg, co2, out_dir: str, t0=None, prefix: str = "201_carbon_balance",
        log_fn=print) -> tuple[pd.DataFrame, dict, dict]:
    """Compute, summarise and write the balance for a run. Stores the results
    in R["carbon_balance"], R["carbon_summary"], R["carbon_anolyte"]."""
    fe = R.get("fe_df")
    if fe is None or getattr(fe, "empty", True):
        return pd.DataFrame(), {}, {}
    mfc = R.get("mfc")
    if mfc is None or getattr(mfc, "empty", True):
        diagnostics.note("Carbon balance", "no MFC file: the CO₂ fed is unknown, so no CO₂ loss "
                         "or CO₂ per electron")
    if co2 is None or getattr(co2, "empty", True):
        diagnostics.note("Carbon balance", "no CO₂ peak in the GC table: no closure and no "
                         "CO₂ loss")
    cb = compute(fe, co2, mfc, acfg, t0, log_fn)
    if cb.empty:
        return cb, {}, {}
    summ = summarise(cb, getattr(acfg, "electrode_area_cm2", None),
                     _S("FE_CURRENT_BIN_MA_CM2", 10.0))
    try:
        fc = feed_check(fe, co2, t0 if t0 is not None else cb["datetime"].min())
    except Exception as ex:                       # a check, never a reason to lose the balance
        fc = {}
        diagnostics.note("Carbon balance", "feed check failed", ex)
    if fc:
        summ["feed_CO2_pct"], summ["feed_n"] = fc["CO2_pct"], fc["n"]
        summ["feed_CO2_pct_min"], summ["feed_CO2_pct_max"] = fc["CO2_pct_min"], fc["CO2_pct_max"]
        # the CO2 slope that would make the feed read 100 %
        slope = float(_S("GC_SLOPE_CO2", np.nan))
        if np.isfinite(slope) and fc["CO2_pct"] > 0:
            summ["feed_slope_now"] = slope
            summ["feed_slope_for_100"] = slope * fc["CO2_pct"] / 100.0
        log_fn(f"   [carbon] feed check: the GC reads {fc['CO2_pct']:.1f} % CO₂ on {fc['n']} injection(s) "
               f"before the electrolysis with no products in the gas (pure CO₂ feed: about 100 %)")
    ano = anolyte(cb, R.get("ph"), R.get("cond"), t0 if t0 is not None else cb["datetime"].min())
    R["carbon_balance"], R["carbon_summary"], R["carbon_anolyte"] = cb, summ, ano
    write(cb, summ, ano, out_dir, prefix, log_fn)
    if "CO2_per_e_flow" in summ:
        log_fn(f"   [carbon] CO₂ lost per electron {_fmt(summ['CO2_per_e'])} (GC) / "
               f"{_fmt(summ['CO2_per_e_flow'])} (flow); closure {_fmt(summ['closure'] * 100, '.1f')} %; "
               f"single-pass conversion {_fmt(summ['single_pass_conv_pct'], '.1f')} %")
        if not summ["closure_ok"]:
            log_fn(f"   [carbon] closure is outside 100 ± {summ['closure_tol_pct']:g} %: "
                   f"read the two estimates as a range (see {prefix}.txt)")
    return cb, summ, ano
