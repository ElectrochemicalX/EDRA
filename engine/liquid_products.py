"""
liquid_products.py
==================
Liquid products of a run. The GC only sees the gas; ethanol, acetate,
propanol, formate ... stay in the electrolyte and are quantified elsewhere
(NMR, HPLC). Entered with the experiment (LIQUID_PRODUCTS), they complete the
product balance of a Cu run.

LIQUID_PRODUCTS is a list with one entry per product. Give ONE of:
  - {product: ethanol, fe_pct: 12.0}                 the FE, already calculated
  - {product: acetate, amount_umol: 35.0}            the amount found
  - {product: formate, conc_mM: 1.2, volume_mL: 25}  concentration x volume
A product that is not in the table of edra_products.LIQUIDS also needs
`electrons` (per molecule, from CO2) and `carbons`.

From an amount N:   FE = n F N / Q x 100,   Q = integral of |I| dt
over the whole electrolysis. Intervals without a current sample up to
MAX_GAP_MIN minutes (an impedance sweep at the same DC current) are bridged
with the mean of the currents before and after; longer ones are not counted.
The liquid must therefore have been collected over the whole electrolysis.

These are RUN AVERAGES: one number per product, not one per GC injection. They
are kept apart from the FE table and combined only with the mean gas FE of the
unflagged GC points:
    FE_total_all       mean FE of the gas products + all liquids
    FE_C2plus          mean FE(C2H4) + liquids with two or more carbon atoms
    FE_C1              mean FE(CO) + mean FE(CH4) + liquids with one carbon atom
    C2plus_C1_ratio    FE_C2plus / FE_C1

Output (figures folder): 104_liquid_products.csv, 104_liquid_products.json.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import edra_analysis as ca
import edra_products as prod

MAX_GAP_MIN = 15.0
F = 96485.0


def _cfg(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def check_entry(it) -> tuple[dict | None, str]:
    """(clean entry, '') or (None, why it cannot be used). A clean entry has
    key, name, electrons, carbons and one of fe_pct / amount_umol."""
    if not isinstance(it, dict):
        return None, f"{it!r} is not an entry like {{product: ethanol, fe_pct: 12}}"
    name = str(it.get("product") or "").strip()
    if not name:
        return None, "an entry has no product name"
    known = prod.liquid(name)
    n_e, n_c = _num(it.get("electrons")), _num(it.get("carbons"))
    if known is not None:
        key, label = known.key, known.name
        n_e = n_e if n_e is not None else known.electrons
        n_c = n_c if n_c is not None else known.carbons
    else:
        if n_e is None or n_c is None:
            return None, (f"'{name}' is not a product the app knows ({', '.join(q.name for q in prod.LIQUIDS.values())}); "
                          f"give its electrons per molecule and carbon atoms (electrons:, carbons:)")
        key = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_") or "other"
        label = name
    if n_e <= 0 or n_c < 1:
        return None, f"{label}: electrons must be above 0 and carbons at least 1"
    out = dict(key=key, name=label, electrons=float(n_e), carbons=int(n_c))
    fe, amount = _num(it.get("fe_pct")), _num(it.get("amount_umol"))
    conc, vol = _num(it.get("conc_mM")), _num(it.get("volume_mL"))
    if fe is not None:
        if not 0 <= fe <= 150:
            return None, f"{label}: FE {fe:g} % is outside 0 to 150 %"
        out.update(fe_pct=fe, source="FE entered")
    elif amount is not None:
        if amount < 0:
            return None, f"{label}: the amount cannot be negative"
        out.update(amount_umol=amount, source="amount")
    elif conc is not None and vol is not None:
        if conc < 0 or vol <= 0:
            return None, f"{label}: concentration must not be negative and the volume above 0"
        out.update(amount_umol=conc * vol, conc_mM=conc, volume_mL=vol,
                   source="concentration x volume")
    else:
        return None, (f"{label}: give the FE (fe_pct), the amount (amount_umol) or the "
                      f"concentration and the volume (conc_mM and volume_mL)")
    return out, ""


def clean(items) -> tuple[list[dict], list[str]]:
    """(usable entries, problems). A product named twice is a problem."""
    good, bad, seen = [], [], set()
    for it in items or []:
        e, why = check_entry(it)
        if e is None:
            bad.append(why)
        elif e["key"] in seen:
            bad.append(f"{e['name']} is entered twice: give the sum once")
        else:
            seen.add(e["key"])
            good.append(e)
    return good, bad


def charge_passed(cp_all: pd.DataFrame, max_gap_min: float = MAX_GAP_MIN) -> dict:
    """Charge of the electrolysis from its current samples (datetime, I_A):
    {Q_C, hours, n_gaps, gap_min} with the trapezoid rule, leaving out
    intervals longer than max_gap_min."""
    if cp_all is None or len(cp_all) < 2 or "I_A" not in cp_all.columns:
        return dict(Q_C=np.nan, hours=np.nan, n_gaps=0, gap_min=0.0)
    d = cp_all[["datetime", "I_A"]].dropna().sort_values("datetime")
    t = ca.to_ns(d["datetime"]).astype(float) / 1e9
    i = np.abs(d["I_A"].to_numpy(float))
    dt = np.diff(t)
    ok = (dt > 0) & (dt <= max_gap_min * 60.0)
    q = float(np.sum(0.5 * (i[1:] + i[:-1])[ok] * dt[ok]))
    skipped = dt[(dt > max_gap_min * 60.0)]
    return dict(Q_C=q, hours=float(np.sum(dt[ok]) / 3600.0), n_gaps=int(len(skipped)),
                gap_min=float(np.sum(skipped) / 60.0))


def compute(entries: list[dict], q_c: float) -> pd.DataFrame:
    """One row per product with its FE (from the amount and the charge, or as entered)."""
    rows = []
    for e in entries:
        fe = e.get("fe_pct")
        amount = e.get("amount_umol")
        if fe is None:
            fe = (e["electrons"] * F * amount * 1e-6 / q_c * 100.0
                  if np.isfinite(q_c) and q_c > 0 else np.nan)
        elif amount is None and np.isfinite(q_c) and q_c > 0:
            amount = fe / 100.0 * q_c / (e["electrons"] * F) * 1e6     # what this FE means in umol
        rows.append(dict(key=e["key"], product=e["name"], electrons=e["electrons"], carbons=e["carbons"],
                         carbon_class="C2+" if e["carbons"] >= 2 else "C1", source=e["source"],
                         conc_mM=e.get("conc_mM", np.nan), volume_mL=e.get("volume_mL", np.nan),
                         amount_umol=amount if amount is not None else np.nan, FE_pct=fe))
    return pd.DataFrame(rows, columns=["key", "product", "electrons", "carbons", "carbon_class", "source",
                                       "conc_mM", "volume_mL", "amount_umol", "FE_pct"])


def combine(liq: pd.DataFrame, gas: dict) -> dict:
    """Run-level sums of the liquids and their combination with the mean gas FE
    (`gas`: mean FE_CO, FE_H2, FE_CH4, FE_C2H4, FE_total of the unflagged points)."""
    fe = liq["FE_pct"].to_numpy(float) if len(liq) else np.array([])
    c2 = float(np.nansum(fe[liq["carbons"].to_numpy() >= 2])) if len(liq) else 0.0
    c1 = float(np.nansum(fe[liq["carbons"].to_numpy() == 1])) if len(liq) else 0.0
    g = lambda k: float(gas[k]) if gas.get(k) is not None and np.isfinite(gas.get(k)) else 0.0
    out = dict(FE_liquid_total=c1 + c2, FE_liq_C2plus=c2, FE_liq_C1=c1)
    if gas.get("FE_total") is not None and np.isfinite(gas["FE_total"]):
        out["FE_total_all"] = g("FE_total") + c1 + c2
        out["FE_C2plus"] = g("FE_C2H4") + c2
        out["FE_C1"] = g("FE_CO") + g("FE_CH4") + c1
        out["C2plus_C1_ratio"] = out["FE_C2plus"] / out["FE_C1"] if out["FE_C1"] > 0 else np.nan
    return out


def run(R: dict, out_dir: str, log_fn=print) -> dict | None:
    """Compute and write the liquid products of this run; None when none were
    entered. Problems with single entries are reported and the rest is used."""
    entries, problems = clean(_cfg("LIQUID_PRODUCTS", []) or [])
    for p in problems:
        log_fn(f"   [warn] liquid products: {p}; this entry is left out")
    if not entries:
        return None
    ch = charge_passed(R.get("cp_all"))
    need_q = any(e.get("fe_pct") is None for e in entries)
    if need_q and not (np.isfinite(ch["Q_C"]) and ch["Q_C"] > 0):
        log_fn("   [warn] liquid products: the charge passed could not be worked out, so amounts "
               "cannot be turned into FE; only entries given as FE are used")
    if ch["n_gaps"]:
        log_fn(f"   [liquid] {ch['n_gaps']} interval(s) without current data longer than "
               f"{MAX_GAP_MIN:g} min ({ch['gap_min']:.0f} min in all) are not counted in the charge")
    liq = compute(entries, ch["Q_C"])
    fe_cp = R.get("fe_cp")
    gas = {}
    if fe_cp is not None and not getattr(fe_cp, "empty", True):
        good = ca.unflagged(fe_cp)
        gas = {c: float(good[c].mean()) for c in ("FE_CO", "FE_H2", "FE_CH4", "FE_C2H4", "FE_total")
               if c in good.columns and good[c].notna().any()}
    summ = combine(liq, gas)
    os.makedirs(out_dir, exist_ok=True)
    liq.to_csv(os.path.join(out_dir, "104_liquid_products.csv"), index=False, float_format="%.6g")
    clean_num = lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else v
    payload = dict(
        products=[{k: clean_num(v) for k, v in r.items()} for r in liq.to_dict("records")],
        charge_C=clean_num(ch["Q_C"]), charge_hours=clean_num(ch["hours"]),
        gaps_not_counted=ch["n_gaps"], gas_mean={k: clean_num(v) for k, v in gas.items()},
        summary={k: clean_num(float(v)) for k, v in summ.items()},
        note=("Run averages. FE from an amount: n F N / Q over the whole electrolysis. Combined "
              "with the mean FE of the gas products over the unflagged GC points."))
    with open(os.path.join(out_dir, "104_liquid_products.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    txt = ", ".join(f"{r['product']} {r['FE_pct']:.1f} %" for _, r in liq.iterrows()
                    if np.isfinite(r["FE_pct"]))
    log_fn(f"   [liquid] {len(liq)} liquid product(s): {txt or 'no FE could be calculated'}"
           + (f"; charge passed {ch['Q_C']:.0f} C" if need_q and np.isfinite(ch["Q_C"]) else ""))
    if "FE_total_all" in summ:
        log_fn(f"   [liquid] FE gas {gas.get('FE_total', float('nan')):.1f} % + liquid "
               f"{summ['FE_liquid_total']:.1f} % = {summ['FE_total_all']:.1f} %; "
               f"C2+ {summ['FE_C2plus']:.1f} %, C2+/C1 {summ['C2plus_C1_ratio']:.2f}")
        if summ["FE_total_all"] > float(_cfg("QC_MAX_FE_TOTAL", 105.0)):
            log_fn(f"   [warn] gas and liquid products together give {summ['FE_total_all']:.0f} % FE, "
                   f"above {float(_cfg('QC_MAX_FE_TOTAL', 105.0)):g} %: check the amounts entered, the "
                   f"period the liquid was collected over, and the GC calibration")
    log_fn("   [done] wrote 104_liquid_products.csv, 104_liquid_products.json")
    R["liquid_products"] = liq
    R["liquid_summary"] = summ
    return payload
