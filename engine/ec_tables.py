"""
ec_tables.py
============
The tables of the electrochemistry and of the Faradaic efficiency, written
from the results of `ec_analysis`. One set for every experiment; a table is
written when the experiment holds what it lists.

    402_polarization_and_EIS_per_<current|potential>.csv   every spectrum under load
    801_spectra_at_rest.csv                                every spectrum at rest
    401_holds.csv                                          every hold
    402_polarization_summary.txt                           the above in words
    403_LSV_summary.csv                                    every linear sweep
    101_FE_calculation.csv / .txt                          every GC sample
    102_FE_per_level.csv, 102_FE_per_hold.csv               FE averaged per level and per hold

The capacitance tables (802_CVA_DLC.*) are written by `edra_dlc_cv`.
"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd

import edra_analysis as ca

SPECTRUM_COLUMNS = ["step", "cycle", "n_cycles", "phase", "Is_mA", "j_mA_cm2", "datetime", "hold_recorded",
                    "hold_minutes", "E_mean", "E_std", "E_first", "E_last", "E_irfree_V", "HFR_mOhm",
                    "HFR_ASR_Ohm_cm2", "cpe_Ru_Ohm", "cpe_Rct_Ohm", "cpe_Rct_ASR_Ohm_cm2", "cpe_alpha",
                    "cpe_C_mF_cm2", "cpe_rmse_frac", "ReZ_span_Ohm", "cpe_usable", "f_peak_Hz", "R_f_Ohm",
                    "C_arc_mF_cm2", "arc_usable",
                    # since the single analysis: what the row is, and the potential on the chosen scale
                    "E_V", "tech", "control", "set_level", "kind", "order", "sweep_datetime", "file"]


def _csv(df, out_dir, name, log_fn, fmt="%.6g") -> None:
    if df is None or getattr(df, "empty", True):
        return
    df.to_csv(os.path.join(out_dir, name), index=False, float_format=fmt)
    log_fn(f"   [done] wrote {name}")


def _t_h(t, t0) -> float:
    return (pd.to_datetime(t) - pd.Timestamp(t0)).total_seconds() / 3600.0 if t0 is not None else float("nan")


def lsv_rows(R, cfg) -> list:
    rows = []
    for l in R.get("lsv") or []:
        rec = dict(file=l["file"], step=l["step"], t_start=l["t_start"], direction=l["direction"],
                   scan_rate_mV_s=l["scan_rate_mV_s"], Ru_used_Ohm=l["Ru_used_Ohm"], j_max_mA_cm2=l["j_max_mA_cm2"])
        for thr in cfg.lsv_onset_j_mA_cm2:
            rec[f"E_at_{thr:g}mA_cm2_raw_V"] = l.get(f"onset_{thr:g}_raw")
            rec[f"E_at_{thr:g}mA_cm2_iRfree_V"] = l.get(f"onset_{thr:g}_iR")
        tf = l.get("tafel") or {}
        rec.update(tafel_mV_dec=tf.get("slope_mV_dec"), tafel_r2=tf.get("r2"), tafel_j_lo=tf.get("j_lo"),
                   tafel_j_hi=tf.get("j_hi"), tafel_on_iRfree=l.get("tafel_on_iR"))
        rows.append(rec)
    return rows


def write_tables(R, cfg, out_dir: str, log_fn=print) -> None:
    """The tables of the spectra, the holds and the linear sweeps, and the
    summary in words."""
    os.makedirs(out_dir, exist_ok=True)
    word = (R.get("level") or {}).get("word", "current")
    S, rest, H = R.get("geis_df"), R.get("rest_df"), R.get("holds")
    if S is not None and not S.empty:
        _csv(S[[c for c in SPECTRUM_COLUMNS if c in S.columns]], out_dir,
             f"402_polarization_and_EIS_per_{word}.csv", log_fn, "%.5g")
    if rest is not None and not rest.empty:
        _csv(rest[[c for c in SPECTRUM_COLUMNS if c in rest.columns]], out_dir, "801_spectra_at_rest.csv", log_fn, "%.5g")
    _csv(H, out_dir, "401_holds.csv", log_fn)
    lrows = lsv_rows(R, cfg)
    _csv(pd.DataFrame(lrows), out_dir, "403_LSV_summary.csv", log_fn)
    write_summary(R, cfg, out_dir, lrows, log_fn)


def write_summary(R, cfg, out_dir, lrows, log_fn=print) -> None:
    """402_polarization_summary.txt: the levels, the spectra at rest, the linear
    sweeps and the capacitance in words."""
    S, rest, H = R.get("geis_df"), R.get("rest_df"), R.get("holds")
    t0 = R.get("t0")
    half = cfg.is_halfcell
    L = ["ELECTROCHEMISTRY SUMMARY", "=" * 78, f"generated      : {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"electrode area : {cfg.electrode_area_cm2:g} cm^2", f"temperature    : {cfg.temperature_C:g} C"]
    if half:
        L += [f"potential scale: {cfg.scale_label()}  (E_scale = E_measured {cfg.ref_offset_V():+.4f} V)",
              f"   reference {cfg.ref_electrode}"
              + (f" = {cfg.ref_potential_V:+.4f} V vs SHE (entered)" if cfg.ref_potential_V is not None
                 else " (tabulated)") + f", pH {cfg.ph:g}",
              f"iR correction  : E_iRfree = E - I*Ru*{cfg.ir_factor:.2f}   (Ru from: {cfg.ru_source})"]
    else:
        L += ["potential      : cell voltage as recorded; E_irfree = E - I*HFR of the same spectrum"]
    L.append("")
    if S is not None and not S.empty:
        L.append("SPECTRA UNDER LOAD (first spectrum of each level)")
        L.append(f"{'I/mA':>8} {'j/mAcm-2':>9} {'phase':>5} {'E/V':>9} {'E_irfree':>9} {'HFR/mOhm':>9} "
                 f"{'Rct/Ohm':>9} {'alpha':>6}")
        for _, r in S.iterrows():
            if r.get("cycle", 1) > 1:
                continue                          # the repeats are in the CSV and figure 554
            L.append(f"{r['Is_mA']:8.1f} {r['j_mA_cm2']:9.1f} {r['phase']:>5} {r['E_V']:9.3f} "
                     f"{r['E_irfree_V']:9.3f} {r['HFR_mOhm']:9.1f} {r['cpe_Rct_Ohm']:9.3f} {r['cpe_alpha']:6.2f}"
                     f"{'' if r['hold_recorded'] else '   *E from sweep (no hold)'}"
                     f"{'' if r['cpe_usable'] else '   [one-arc fit rejected]'}")
        series = S[S["n_cycles"] > 1]
        for order, sub in series.groupby("order"):
            t = pd.to_datetime(sub["datetime"], errors="coerce")
            L.append(f"   series at {(R.get('level') or {}).get('name', lambda r: '')(sub.iloc[0])}: {len(sub)} spectra over "
                     f"{(t.max() - t.min()).total_seconds() / 3600.0:.1f} h; E {sub['E_V'].iloc[0]:+.3f} -> "
                     f"{sub['E_V'].iloc[-1]:+.3f} V; HFR {sub['HFR_mOhm'].iloc[0]:.1f} -> {sub['HFR_mOhm'].iloc[-1]:.1f} mOhm")
        L.append("")
    if rest is not None and not rest.empty:
        L.append("SPECTRA AT REST")
        L.append(f"{'t/h':>7} {'step':>5} {'E/V':>9} {'HFR/mOhm':>9} {'which':>8}")
        for i, r in rest.iterrows():
            which = "initial" if i == R.get("rest_initial") else "final" if i == R.get("rest_final") else ""
            L.append(f"{_t_h(r['sweep_datetime'], t0):7.2f} {int(r['step']):5d} {r['E_V']:9.3f} "
                     f"{r['HFR_mOhm']:9.1f} {which:>8}")
        L.append("")
    if H is not None and not H.empty:
        load = H[H["kind"] == "load"]
        if len(load):
            L.append(f"HOLDS UNDER LOAD ({len(load)}; every hold is in 401_holds.csv)")
            L.append(f"{'t/h':>7} {'step':>5} {'dur/min':>8} {'E/V':>9} {'E_irfree':>9} {'j/mAcm-2':>9} {'sd(j)':>7}")
            shown = load if len(load) <= 40 else pd.concat([load.head(20), load.tail(20)])
            for _, r in shown.iterrows():
                L.append(f"{_t_h(r['t_start'], t0):7.2f} {int(r['step']):5d} {r['duration_s'] / 60:8.1f} "
                         f"{r['E_V']:+9.3f} {r['E_irfree_V']:+9.3f} {r['j_mA_cm2']:9.2f} "
                         f"{r['I_std_mA'] / cfg.electrode_area_cm2:7.2f}")
            if len(load) > 40:
                L.append(f"   (first and last 20 of {len(load)} shown)")
            L.append("")
    if lrows:
        L.append("LINEAR SWEEPS")
        for r in lrows:
            L.append(f"step {int(r['step']):02d} ({r['file']}): {r['direction']}, {r['scan_rate_mV_s']:g} mV/s")
            for thr in cfg.lsv_onset_j_mA_cm2:
                a, b = r[f"E_at_{thr:g}mA_cm2_raw_V"], r[f"E_at_{thr:g}mA_cm2_iRfree_V"]
                if a is not None and np.isfinite(a):
                    L.append(f"    E at {thr:g} mA/cm2: as measured {a:+.3f} V"
                             + (f", iR-free {b:+.3f} V" if b is not None and np.isfinite(b) else ""))
            if r["tafel_mV_dec"] and half:
                L.append(f"    Tafel (total current): {r['tafel_mV_dec']:.0f} mV/dec, R2 {r['tafel_r2']:.3f}, "
                         f"{r['tafel_j_lo']:.2g}-{r['tafel_j_hi']:.2g} mA/cm2")
        L.append("")
    D = R.get("dlc_cv_df")
    if D is not None and not D.empty:
        L.append("DOUBLE-LAYER CAPACITANCE FROM THE CV SETS (802_CVA_DLC.csv)")
        for _, r in D.iterrows():
            v = f"{r['DLC_mF_cm2']:.4f} mF/cm2 at {r['E_eval_V']:+.3f} V" if np.isfinite(r["DLC_mF_cm2"]) else "n/a"
            L.append(f"set {int(r['set'])} (step {int(r['step']):02d}, repeat {int(r['repeat'])}, "
                     f"t = {r['elapsed_h']:+.2f} h){' ' + r['which'] if r['which'] else ''}: {v}"
                     + (f"   [{r['note']}]" if r["note"] else ""))
        L.append("")
    L.append("=" * 78)
    name = "402_polarization_summary.txt"
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log_fn(f"   [done] wrote {name}")


def write_fe_levels(R, cfg, out_dir: str, log_fn=print) -> None:
    """102_FE_per_level.csv and 102_FE_per_hold.csv."""
    _csv(R.get("fe_by_level"), out_dir, "102_FE_per_level.csv", log_fn)
    _csv(R.get("fe_by_hold"), out_dir, "102_FE_per_hold.csv", log_fn)


def write_fe_table(R, cfg, out_dir: str, log_fn=print) -> None:
    """The Faradaic-efficiency calculation on disk: 101_FE_calculation.csv with
    every GC sample (inputs, FE of each product, flags, the hold and level it
    belongs to) and 101_FE_calculation.txt with the samples and the average of
    each level. Nothing is written when there is no FE."""
    fe_df = R.get("fe_df")
    if fe_df is None or getattr(fe_df, "empty", True):
        return
    area = getattr(cfg, "electrode_area_cm2", np.nan)
    is_cu = "FE_CH4" in fe_df.columns and fe_df["FE_CH4"].notna().any()

    # full per-point CSV
    cols = [c for c in ["datetime", "in_CP", "I_mA", "adm_sccm",
                        "conc_CO_pct", "conc_H2_pct", "conc_CH4_pct", "conc_C2H4_pct",
                        "y_CO", "y_H2", "y_CH4", "y_C2H4",
                        "CO_area", "H2_area", "CH4_area", "C2H4_area",
                        "FE_CO", "FE_H2", "FE_CH4", "FE_C2H4",
                        "FE_total", "FE_unaccounted", "I_age_min", "hold_id", "level_id", "qc_flags",
                        "qc_excluded",
                        # added in 1.8: which points count in the averages, and a choice made by hand
                        "qc_in_average", "qc_by_hand",
                        # added in 1.3: uncertainty, performance, hand exclusions
                        "datetime_cell", "flow_sd_sccm", "flow_n", "I_sd_mA",
                        "u_FE_CO", "u_FE_H2", "u_FE_CH4", "u_FE_C2H4", "u_FE_total",
                        "E_cell_V", "j_mA_cm2", "j_CO_mA_cm2", "j_H2_mA_cm2",
                        "j_CH4_mA_cm2", "j_C2H4_mA_cm2",
                        "EE_CO_pct", "EE_total_pct", "SEC_CO_kWh_kg",
                        # added in 1.5, Cu only: the C2H4 (C2+) numbers
                        "FE_CO2RR", "C2_C1_ratio", "S_C2H4_pct",
                        "EE_C2H4_pct", "SEC_C2H4_kWh_kg", "qc_note"]
            if c in fe_df.columns]
    csv_path = os.path.join(out_dir, "101_FE_calculation.csv")
    fe_df[cols].to_csv(csv_path, index=False, float_format="%.5g")
    log_fn(f"   [done] wrote {os.path.basename(csv_path)}")

    # readable txt: per-point table (valid FE points) + per-current summary
    fe_cp = R.get("fe_cp")
    if fe_cp is None:
        fe_cp = fe_df[fe_df.get("FE_CO").notna()]
    txt_path = os.path.join(out_dir, "101_FE_calculation.txt")
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write("FARADAIC EFFICIENCY CALCULATION\n")
        fh.write("=" * 78 + "\n")
        fh.write(f"electrode area   : {area} cm^2\n")
        fh.write(f"catalyst         : {'Cu' if is_cu else 'Ag'}\n")
        if is_cu:
            fh.write(f"n electrons      : {getattr(cfg, 'n_elec', 2)} (CO2->CO, H2); "
                     f"{getattr(cfg, 'n_elec_ch4', 8)} (CH4); "
                     f"{getattr(cfg, 'n_elec_c2h4', 12)} (C2H4)\n")
        else:
            fh.write(f"n electrons      : {getattr(cfg, 'n_elec', 2)} (CO2->CO, H2)\n")
        fh.write("current per point: potentiostat current when the gas was made "
                 "(injection time less the GC delay)\n")
        fh.write("outlet flow      : ADM stable baseline before each injection\n")
        fh.write(f"valid FE points  : {len(fe_cp)} of {len(fe_df)} GC injections\n\n")
        if is_cu:
            fh.write(f"{'time':>19} {'I/mA':>8} {'flow/sccm':>9} {'CO%':>6} {'H2%':>6} "
                     f"{'FE_CO':>7} {'FE_H2':>7} {'FE_CH4':>7} {'FE_C2H4':>8} {'FE_tot':>7}\n")
        else:
            fh.write(f"{'time':>19} {'I/mA':>8} {'flow/sccm':>9} {'CO%':>6} {'H2%':>6} "
                     f"{'FE_CO':>7} {'FE_H2':>7} {'FE_tot':>7}\n")
        fh.write("-" * 78 + "\n")
        for _, r in fe_cp.iterrows():
            tt = pd.to_datetime(r["datetime"]).strftime("%Y-%m-%d %H:%M:%S") \
                if pd.notna(r["datetime"]) else ""
            if is_cu:
                fh.write(f"{tt:>19} {r['I_mA']:8.1f} {r['adm_sccm']:9.2f} "
                         f"{r.get('conc_CO_pct', np.nan):6.2f} {r.get('conc_H2_pct', np.nan):6.2f} "
                         f"{r['FE_CO']:7.1f} {r['FE_H2']:7.1f} "
                         f"{r.get('FE_CH4', np.nan):7.1f} {r.get('FE_C2H4', np.nan):8.1f} "
                         f"{r['FE_total']:7.1f}\n")
            else:
                fh.write(f"{tt:>19} {r['I_mA']:8.1f} {r['adm_sccm']:9.2f} "
                         f"{r.get('conc_CO_pct', np.nan):6.2f} {r.get('conc_H2_pct', np.nan):6.2f} "
                         f"{r['FE_CO']:7.1f} {r['FE_H2']:7.1f} {r['FE_total']:7.1f}\n")
        # the average of each level: the samples that count in the averages
        L = R.get("fe_by_level")
        if L is not None and not L.empty:
            fh.write("\n" + "=" * 78 + "\n")
            pot = bool((L["control"] == "potential").all())
            fh.write("AVERAGE FE AT EACH LEVEL\n")
            fh.write("  samples that count in the averages (qc_in_average in the CSV); a level marked *\n"
                     "  has none: its line is the mean of all its samples and is not a result\n")
            prods = [p for p in ("CO", "H2", "CH4", "C2H4") if f"FE_{p}_mean" in L.columns
                     and (is_cu or p in ("CO", "H2"))]
            head = f"{'E/V' if pot else 'j/mAcm-2':>9} {'n_pts':>6} " + " ".join(f"{'FE_' + p:>8}" for p in prods)
            fh.write(head + f" {'FE_tot':>8}\n")
            for _, r in L.iterrows():
                x = (r["E_irfree_V"] if np.isfinite(r["E_irfree_V"]) else r["E_V"]) if pot else r["abs_j"]
                n = int(r["n_gc"]) if r["counted"] else int(r["n_gc_all"])
                fh.write((f"{x:+9.3f}" if pot else f"{x:9.1f}") + f" {n:6d} "
                         + " ".join(f"{r[f'FE_{p}_mean']:8.1f}" for p in prods)
                         + f" {r.get('FE_total_mean', np.nan):8.1f}" + ("" if r["counted"] else "  *") + "\n")
            # Cu: the C2H4 (C2+) view of the same samples
            if is_cu and "C2_C1_ratio" in fe_df.columns and "level_id" in fe_df.columns:
                import edra_products as prod
                g = fe_df[ca.in_average(fe_df) & fe_df["FE_total"].notna() & (fe_df["level_id"] >= 0)]
                fh.write("\n" + "=" * 78 + "\n")
                fh.write("C2H4 (THE C2+ PRODUCT THE GC SEES) AT EACH LEVEL\n")
                fh.write("  peak = highest single point; C2/C1 = FE_C2H4 / (FE_CO + FE_CH4)\n"
                         "  of the mean FE; S_C2H4 = share of the carbon in the gas products\n"
                         "  that is in C2H4, from the mean mole fractions;\n"
                         "  FE_CO2RR = FE of the carbon products (CO + CH4 + C2H4).\n"
                         "  Products that stay in the liquid (ethanol, acetate, propanol,\n"
                         "  formate) are not measured: FE_tot is the gas products only.\n")
                fh.write(f"{'j/mAcm-2':>9} {'n_pts':>6} {'FE_C2H4':>8} {'peak':>7} "
                         f"{'j_C2H4':>8} {'C2/C1':>7} {'S_C2H4%':>8} {'FE_CO2RR':>9}\n")
                for k, sub in g.groupby("level_id"):
                    lv = L.iloc[int(k)]
                    rt = prod.of_means(sub)
                    fh.write(f"{lv['abs_j']:9.1f} {len(sub):6d} {sub['FE_C2H4'].mean():8.1f} "
                             f"{sub['FE_C2H4'].max():7.1f} {lv.get('j_C2H4_mA_cm2', np.nan):8.1f} "
                             f"{rt.get('C2_C1_ratio', np.nan):7.2f} "
                             f"{rt.get('S_C2H4_pct', np.nan):8.1f} {sub['FE_CO2RR'].mean():9.1f}\n")
    log_fn(f"   [done] wrote {os.path.basename(txt_path)}")
    # liquid products entered with the experiment (run averages; see liquid_products.py)
    try:
        import liquid_products
        liquid_products.run(R, out_dir, log_fn)
    except Exception as ex:
        log_fn(f"   [warn] liquid products skipped: {ex}")
