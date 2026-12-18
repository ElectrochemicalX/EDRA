"""
fe_core.py
==========
Faradaic efficiency per GC injection -- the ONE implementation, used for every
experiment (holds at a set current or at a set potential, full cell or half-cell).

For each injection at time t (at or after t0):
  flow   = ADM outlet flow: median of the baseline window before t, filtered
           (edra_analysis.adm_stable_flow)
  I      = |current| of the hold sample nearest t within [-15, +5] min; if
           none, the nearest sample at most `fe_max_current_gap_min` away
  FE_i   = n_i * F * (flow * 1e-3 / 60 / Vm) * y_i / I * 100
FE is computed only when flow and I are known and the cell is under load
(|j| above the rest threshold, 0.05 mA cm-2).

GC transit delay (GC_DELAY_MIN, default 0): the gas the GC analyses at t left
the cell `delay` minutes earlier. The current, the settling test and the
"in the run" test then use t - delay, and `datetime_cell` holds that time so
FE can be paired with impedance data on the cell's clock (cell_time()).

Standard uncertainty of each FE (columns u_FE_*, percentage points, k = 1):
  flow     the flow used is the MEDIAN of the n readings kept in the window,
           so its statistical uncertainty is the standard error of that
           median, 1.2533 * flow_sd_sccm / sqrt(flow_n) (the scatter of single
           readings is meter noise that the median averages out); plus the
           meter's own accuracy (U_FLOW_METER_PCT)
  current  the current is ONE sample, so its uncertainty is the scatter of
           the current over the time before the injection (I_sd_mA), plus
           U_CURRENT_PCT
  GC       U_GC_CALIBRATION_PCT, the relative uncertainty of a calibration slope
combined in quadrature. Flow and current are common to all products, so they
do not average out in the total FE; the calibration terms are independent.
With the three U_* options at 0 (the default) the bars show scatter only.

Performance numbers per point: current density and partial current densities;
for a full cell also the cell voltage at the injection, the energy efficiency
EE_i = FE_i * E0_i / |E_cell| and the specific energy per kg of CO.

Cu catalyst (CH4 and C2H4 counted): the main product is C2H4, the C2+ product
the GC sees. Each point also gets the FE of the carbon products (FE_CO2RR),
the ratio FE(C2H4) / (FE(CO) + FE(CH4)) (C2_C1_ratio), the share of the carbon
in the gas products that is in C2H4 (S_C2H4_pct), and for a full cell the
energy efficiency to C2H4 and the energy per kg of C2H4. Products that stay in
the liquid (ethanol, acetate, propanol, formate) are not measured by the GC,
so the total FE of a Cu run is below 100 % by their share.

Quality flags (column `qc_flags`, ';'-separated) mark points to look at:
  low_flow       outlet flow below QC_MIN_FLOW_SCCM
  fe_over_max    total FE above QC_MAX_FE_TOTAL (%)
  settling       less than QC_SETTLE_MIN minutes after a current step (or
                 after the start of the electrolysis)
  stale_current  the current sample used is more than QC_MAX_I_AGE_MIN away
  no_flow        no outlet-flow reading in the baseline window
  no_current     no current sample close enough
  manual         excluded by hand (QC_EXCLUDE_POINTS; reason in `qc_note`)
Flags listed in QC_EXCLUDE are also removed from FE (values set to NaN,
`qc_excluded` = True); by default only hand-excluded points are.

Which points count in the averages is the column `qc_in_average`: a point with
an FE value and no flag does, a flagged one does not. QC_AVERAGE_POINTS changes
that for single points, either way ({time, use: true/false, reason}); the
choice is recorded in `qc_by_hand` ("in" / "out") and in `qc_note`. Every
average is taken over edra_analysis.unflagged(fe), which reads that column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import edra_analysis as ca
import edra_products as prod

FLAGS = ("low_flow", "fe_over_max", "settling", "stale_current", "no_flow", "no_current", "manual")
# Equilibrium cell voltages (V, 25 C) of CO2 (or water) reduction paired with
# oxygen evolution, from the Gibbs energies of reaction.
E0 = {k: p.e0_cell for k, p in prod.PRODUCTS.items()}
M_CO = prod.PRODUCTS["CO"].molar_mass             # kg/mol
MANUAL_TOL_S = 90.0          # a hand-excluded time matches the injection this close to it
SE_MEDIAN = 1.2533           # standard error of a median = 1.2533 * SD / sqrt(n)  (normal data)
# columns that are meaningless once a point is excluded from FE
FE_DERIVED = ("FE_CO", "FE_H2", "FE_CH4", "FE_C2H4", "FE_total", "FE_unaccounted",
              "u_FE_CO", "u_FE_H2", "u_FE_CH4", "u_FE_C2H4", "u_FE_total",
              "j_CO_mA_cm2", "j_H2_mA_cm2", "j_CH4_mA_cm2", "j_C2H4_mA_cm2",
              "EE_CO_pct", "EE_total_pct", "SEC_CO_kWh_kg",
              "EE_C2H4_pct", "SEC_C2H4_kWh_kg") + prod.DERIVED


def _cfg(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:          # settings are validated before any run starts
        return default


def qc_settings() -> dict:
    return dict(min_flow=float(_cfg("QC_MIN_FLOW_SCCM", 5.0)),
                max_fe=float(_cfg("QC_MAX_FE_TOTAL", 105.0)),
                settle_min=float(_cfg("QC_SETTLE_MIN", 15.0)),
                step_rel=float(_cfg("QC_STEP_REL", 0.2)),
                max_age_min=float(_cfg("QC_MAX_I_AGE_MIN", 5.0)),
                exclude=list(_cfg("QC_EXCLUDE", []) or []),
                exclude_points=parse_excluded_points(_cfg("QC_EXCLUDE_POINTS", []) or []),
                average_points=parse_average_points(_cfg("QC_AVERAGE_POINTS", []) or []))


def calc_settings() -> dict:
    pct = lambda k: max(float(_cfg(k, 0.0) or 0.0), 0.0) / 100.0
    return dict(delay_min=float(_cfg("GC_DELAY_MIN", 0.0) or 0.0),
                u_flow=pct("U_FLOW_METER_PCT"), u_cal=pct("U_GC_CALIBRATION_PCT"),
                u_i=pct("U_CURRENT_PCT"))


def parse_excluded_points(items) -> list[tuple[pd.Timestamp, str]]:
    """[(time, reason)] from a list of {time:, reason:} (or 'time | reason')."""
    out = []
    for it in items or []:
        if isinstance(it, dict):
            t, why = it.get("time"), str(it.get("reason") or "")
        else:
            t, _, why = str(it).partition("|")
        ts = pd.to_datetime(str(t).strip(), errors="coerce")
        if pd.notna(ts):
            out.append((pd.Timestamp(ts), why.strip()))
    return out


def parse_average_points(items) -> list[tuple[pd.Timestamp, bool, str]]:
    """[(time, use, reason)] from a list of {time:, use:, reason:}: GC points the
    user wants counted in the averages (use: true) or left out of them (false),
    whatever their flags say."""
    out = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        ts = pd.to_datetime(str(it.get("time")).strip(), errors="coerce")
        use = it.get("use", True)
        if isinstance(use, str):
            use = use.strip().lower() not in ("false", "no", "0", "out", "")
        if pd.notna(ts):
            out.append((pd.Timestamp(ts), bool(use), str(it.get("reason") or "").strip()))
    return out


def cell_time(fe: pd.DataFrame) -> pd.Series:
    """The time each GC point describes the CELL at (injection time minus the
    GC transit delay): use this to pair FE with electrochemical data."""
    col = "datetime_cell" if "datetime_cell" in fe.columns else "datetime"
    return pd.to_datetime(fe[col])


def _nearest_index(tns: int, times: np.ndarray, max_gap_min: float,
                   pre_min: float = 15.0, post_min: float = 5.0):
    d = times - tns
    lo, hi = -int(pre_min * 60e9), int(post_min * 60e9)
    inwin = (d >= lo) & (d <= hi)
    if inwin.any():
        idx = np.flatnonzero(inwin)
        return int(idx[np.argmin(np.abs(d[idx]))])
    if len(d) == 0:
        return None
    k = int(np.argmin(np.abs(d)))
    return None if abs(d[k]) / 60e9 > max_gap_min else k


def current_at(t, times: np.ndarray, i_a: np.ndarray, max_gap_min: float,
               pre_min: float = 15.0, post_min: float = 5.0):
    """(|I| in A, time of the sample used) by the pipeline's rule: the nearest
    sample within [t - pre, t + post]; else the nearest sample overall if it is
    at most max_gap_min away; else (nan, None). Ties go to the earlier row, as
    numpy argmin does."""
    k = _nearest_index(np.int64(pd.Timestamp(t).value), times, max_gap_min, pre_min, post_min)
    if k is None:
        return np.nan, None
    return float(i_a[k]), times[k]


def step_times(cp_all: pd.DataFrame, rel: float) -> np.ndarray:
    """Times (ns) where |I| jumps by more than `rel` between consecutive samples
    (ignoring currents below 1 mA): the starts of current steps."""
    if cp_all is None or len(cp_all) < 2:
        return np.array([], dtype=np.int64)
    s = cp_all.sort_values("datetime")
    t = ca.to_ns(s["datetime"])
    i = np.abs(pd.to_numeric(s["I_A"], errors="coerce").to_numpy()) * 1000.0
    prev, cur = i[:-1], i[1:]
    big = np.maximum(np.abs(prev), 1.0)
    jump = (np.abs(cur - prev) / big > rel) & (np.maximum(prev, cur) >= 1.0)
    return t[1:][jump]


def compute_fe(gc: pd.DataFrame, adm, cp_all: pd.DataFrame, acfg, t0,
               log_fn=print, cell_voltage: bool = True) -> pd.DataFrame:
    """One row per GC injection: FE with its uncertainty, the flow and current
    used, performance numbers and quality flags (see the module docstring).

    cell_voltage=False for a half-cell, where the recorded potential is that of
    one electrode: no cell voltage, energy efficiency or specific energy."""
    is_cu = (str(getattr(acfg, "catalyst", "Ag")).lower() == "cu"
             and "y_CH4" in gc.columns and "y_C2H4" in gc.columns)
    q, cs = qc_settings(), calc_settings()
    delay = pd.Timedelta(minutes=cs["delay_min"])
    times = ca.to_ns(cp_all["datetime"])
    i_a = pd.to_numeric(cp_all["I_A"], errors="coerce").to_numpy()
    e_col = next((c for c in ("<Ewe/V>", "Ewe/V", "<Ewe>/V") if c in cp_all.columns), None)
    e_v = pd.to_numeric(cp_all[e_col], errors="coerce").to_numpy() if e_col else None
    # the start of the electrolysis counts as a step too
    steps = np.sort(np.append(step_times(cp_all, q["step_rel"]), np.int64(pd.Timestamp(t0).value)))
    max_gap = float(getattr(acfg, "fe_max_current_gap_min", 20.0))
    area = float(getattr(acfg, "electrode_area_cm2", np.nan) or np.nan)
    # below this current the cell is at rest and an FE has no meaning: the rest
    # threshold as a current density, so that a small electrode is not left out
    rest_j = float(getattr(acfg, "rest_j_mA_cm2", 0.05) or 0.05)
    i_min = rest_j * area / 1000.0 if np.isfinite(area) and area > 0 else 0.01
    i_win = int(float(getattr(acfg, "adm_pre_start_min", 7.0)) * 60e9)
    F, n2 = acfg.F, acfg.n_elec
    prods = [("CO", n2), ("H2", n2)] + ([("CH4", acfg.n_elec_ch4), ("C2H4", acfg.n_elec_c2h4)]
                                         if is_cu else [])
    rows = []
    for _, r in gc.iterrows():
        t = r["Acquired_dt"]
        t_ref = t - delay                       # when the analysed gas left the cell
        base = dict(datetime=t, CO_area=r.get("Ch1_CO_Area"),
                    H2_area=r.get("Ch2_H2_Area"), conc_CO_pct=r.get("conc_CO_pct"),
                    conc_H2_pct=r.get("conc_H2_pct"),
                    y_CO=max(0.0, r["y_CO"]), y_H2=max(0.0, r["y_H2"]))
        if is_cu:
            base.update(CH4_area=r.get("Ch1_CH4_Area"), C2H4_area=r.get("Ch1_C2H4_Area"),
                        conc_CH4_pct=r.get("conc_CH4_pct"), conc_C2H4_pct=r.get("conc_C2H4_pct"),
                        y_CH4=max(0.0, r["y_CH4"]), y_C2H4=max(0.0, r["y_C2H4"]))
        if delay.value:
            base["datetime_cell"] = t_ref
        cu_nan = dict(FE_CH4=np.nan, FE_C2H4=np.nan) if is_cu else {}
        if t_ref < t0:
            rows.append(dict(base, in_CP=False, adm_sccm=np.nan, I_mA=np.nan,
                             FE_CO=np.nan, FE_H2=np.nan, FE_unaccounted=np.nan,
                             FE_total=np.nan, **cu_nan, I_age_min=np.nan, qc_flags=""))
            continue
        flow, flow_sd, flow_n = (ca.adm_stable_flow_stats(t, adm, acfg) if adm is not None
                                 else (np.nan, np.nan, 0))
        n_tot = ca.sccm_to_mol_s(flow, acfg.molar_vol) if not np.isnan(flow) else np.nan
        tns = np.int64(pd.Timestamp(t_ref).value)
        k = _nearest_index(tns, times, max_gap)
        I_A = float(i_a[k]) if k is not None else np.nan
        age = abs(int(times[k]) - int(tns)) / 60e9 if k is not None else np.nan
        # scatter of the current over the time the sampled gas was made
        seg = i_a[(times >= tns - i_win) & (times <= tns)]
        seg = seg[np.isfinite(seg)]
        i_sd = float(np.std(seg, ddof=1)) if len(seg) > 1 else np.nan
        extra = dict(cu_nan)
        perf: dict = {"flow_sd_sccm": flow_sd, "flow_n": flow_n,
                      "I_sd_mA": i_sd * 1000 if np.isfinite(i_sd) else np.nan}
        if not np.isnan(flow) and not np.isnan(I_A) and I_A > i_min:
            fe_i = {p: n * F * n_tot * base[f"y_{p}"] / I_A * 100 for p, n in prods}
            fe_co, fe_h2 = fe_i["CO"], fe_i["H2"]
            if is_cu:
                fe_tot = fe_co + fe_h2 + fe_i["CH4"] + fe_i["C2H4"]
                extra = dict(FE_CH4=fe_i["CH4"], FE_C2H4=fe_i["C2H4"])
                extra.update(prod.add_derived({**base, "FE_CO": fe_co, **extra}))
            else:
                fe_tot = fe_co + fe_h2
            fe_un = 100 - fe_tot
            # --- standard uncertainty ---
            rel2 = cs["u_flow"] ** 2 + cs["u_i"] ** 2
            if np.isfinite(flow_sd) and flow > 0 and flow_n > 1:
                rel2 += (SE_MEDIAN * flow_sd / np.sqrt(flow_n) / flow) ** 2
            if np.isfinite(i_sd):
                rel2 += (i_sd / I_A) ** 2
            for p, _n_el in prods:
                perf[f"u_FE_{p}"] = fe_i[p] * np.sqrt(rel2 + cs["u_cal"] ** 2)
            perf["u_FE_total"] = float(np.sqrt(fe_tot ** 2 * rel2
                                               + sum((fe_i[p] * cs["u_cal"]) ** 2 for p, _n_el in prods)))
            # --- performance ---
            if np.isfinite(area) and area > 0:
                j = I_A * 1000 / area
                perf["j_mA_cm2"] = j
                for p, _n_el in prods:
                    perf[f"j_{p}_mA_cm2"] = j * fe_i[p] / 100
            e_cell = abs(float(e_v[k])) if (cell_voltage and e_v is not None and k is not None
                                             and np.isfinite(e_v[k])) else np.nan
            if cell_voltage:
                perf["E_cell_V"] = e_cell
                if np.isfinite(e_cell) and e_cell > 0:
                    perf["EE_CO_pct"] = fe_co * E0["CO"] / e_cell
                    perf["EE_total_pct"] = sum(fe_i[p] * E0[p] for p, _n_el in prods) / e_cell
                    if fe_co > 0:
                        perf["SEC_CO_kWh_kg"] = n2 * F * e_cell / (fe_co / 100 * M_CO * 3.6e6)
                    if is_cu:
                        c2 = prod.PRODUCTS["C2H4"]
                        perf["EE_C2H4_pct"] = fe_i["C2H4"] * c2.e0_cell / e_cell
                        if fe_i["C2H4"] > 0:
                            perf["SEC_C2H4_kWh_kg"] = (acfg.n_elec_c2h4 * F * e_cell
                                                       / (fe_i["C2H4"] / 100 * c2.molar_mass * 3.6e6))
        else:
            fe_co = fe_h2 = fe_un = fe_tot = np.nan
        flags = []
        if np.isnan(flow):
            flags.append("no_flow")
        elif flow < q["min_flow"]:
            flags.append("low_flow")
        if np.isnan(I_A):
            flags.append("no_current")
        elif age > q["max_age_min"]:
            flags.append("stale_current")
        if fe_tot == fe_tot and fe_tot > q["max_fe"]:
            flags.append("fe_over_max")
        before = steps[steps <= tns]
        if len(before) and (tns - before[-1]) / 60e9 < q["settle_min"]:
            flags.append("settling")
        rows.append(dict(base, in_CP=True, adm_sccm=flow, I_mA=I_A * 1000,
                         FE_CO=fe_co, FE_H2=fe_h2, FE_unaccounted=fe_un,
                         FE_total=fe_tot, **extra, I_age_min=age, qc_flags=";".join(flags),
                         **perf))
    fe = pd.DataFrame(rows)
    fe["qc_excluded"] = False
    fe["qc_note"] = ""
    if len(fe):
        # points excluded by hand, each with its reason
        tg = ca.to_ns(fe["datetime"])
        for when, why in q["exclude_points"]:
            d = np.abs(tg - np.int64(when.value)) / 1e9
            j = int(np.argmin(d))
            if d[j] <= MANUAL_TOL_S:
                cur = fe.at[j, "qc_flags"]
                fe.at[j, "qc_flags"] = ";".join(filter(None, [cur, "manual"]))
                fe.at[j, "qc_note"] = why
            else:
                log_fn(f"   [qc] QC_EXCLUDE_POINTS: no GC injection within {MANUAL_TOL_S:g} s of "
                       f"{when} -- ignored")
    drop = set(q["exclude"]) | {"manual"}
    if len(fe):
        hit = fe["qc_flags"].apply(lambda s: bool(set(filter(None, s.split(";"))) & drop))
        fe.loc[hit, "qc_excluded"] = True
        for c in FE_DERIVED:
            if c in fe.columns:
                fe.loc[hit, c] = np.nan
        n_man = int(fe["qc_flags"].str.contains("manual").sum())
        if hit.any():
            log_fn(f"   [qc] {int(hit.sum())} GC point(s) excluded from FE"
                   + (f" ({n_man} by hand" + (f", the rest by QC_EXCLUDE = {q['exclude']})"
                                               if q["exclude"] else ")") if n_man
                      else f" (QC_EXCLUDE = {q['exclude']})"))
    # which points count in the averages: an FE value and no flag, unless the
    # user has said otherwise for the point
    fe["qc_by_hand"] = ""
    fe["qc_in_average"] = False
    if len(fe):
        has_fe = fe["FE_total"].notna()
        fe["qc_in_average"] = has_fe & fe["qc_flags"].eq("") & ~fe["qc_excluded"]
        n_in = n_out = 0
        for when, use, why in q["average_points"]:
            d = np.abs(tg - np.int64(when.value)) / 1e9
            j = int(np.argmin(d))
            if d[j] > MANUAL_TOL_S:
                log_fn(f"   [qc] QC_AVERAGE_POINTS: no GC injection within {MANUAL_TOL_S:g} s of "
                       f"{when} -- ignored")
                continue
            if fe.at[j, "qc_excluded"]:
                log_fn(f"   [qc] QC_AVERAGE_POINTS: the injection at {when} is excluded from the "
                       f"FE, so it cannot count in the averages -- ignored")
                continue
            fe.at[j, "qc_by_hand"] = "in" if use else "out"
            fe.at[j, "qc_in_average"] = bool(use) and bool(has_fe.iloc[j])
            words = ("counted in the averages by hand" if use else "left out of the averages by hand")
            fe.at[j, "qc_note"] = "; ".join(filter(None, [fe.at[j, "qc_note"], words + (f": {why}" if why else "")]))
            n_in, n_out = n_in + bool(use), n_out + (not use)
        if n_in or n_out:
            log_fn(f"   [qc] averages: {n_in} flagged or doubtful GC point(s) counted by hand, "
                   f"{n_out} left out by hand (QC_AVERAGE_POINTS)")
    counts = {f: int(fe["qc_flags"].str.contains(f).sum()) for f in FLAGS} if len(fe) else {}
    flagged = {k: v for k, v in counts.items() if v}
    if flagged:
        log_fn("   [qc] flagged GC points: " + ", ".join(f"{k} {v}" for k, v in flagged.items()))
    if cs["delay_min"]:
        log_fn(f"   [fe] GC transit delay {cs['delay_min']:g} min: current and flags taken "
               f"{cs['delay_min']:g} min before each injection")
    return fe


def fe_cp(fe: pd.DataFrame) -> pd.DataFrame:
    """The valid FE points (the selection every figure and summary uses)."""
    return fe[fe["in_CP"] & fe["FE_CO"].notna()].copy()
