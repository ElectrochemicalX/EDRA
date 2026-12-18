"""Key numbers of a run, for comparing experiments.

`metrics(run)` reads a few small result files and returns one flat dict
(FE averages, stability, voltage, HFR, DLC, quality flags, degraded steps).
FE numbers use the GC points that count in the averages: those without a
quality flag, unless chosen otherwise for a point (see engine/fe_core.py).
It is stored as metrics.json in the run folder, so comparing many runs does
not reload every table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import metadata, products as PR
from .run_files import named
from .util import as_text, in_average

VERSION = 8          # bump when the metric definitions change

LABELS = {
    "duration_h": "Duration (h)", "n_fe": "GC points with FE", "n_flagged": "Flagged GC points",
    "n_fe_used": "GC points in the averages",
    "target": "Main product", "FE_total_mean": "Mean FE total, gas products (%)",
    "FE_CO2RR_mean": "Mean FE carbon products (%)",
    "C2_C1_ratio_mean": "C₂H₄ / C₁ (ratio of the mean FE)",
    "S_C2H4_pct_mean": "Carbon selectivity to C₂H₄ (%)",
    "j_hold_mA_cm2": "Hold current density (mA cm⁻²)", "I_hold_mA": "Hold current (mA)", "E_mean_V": "Mean cell potential (V)",
    "E_drift_mV_h": "Potential drift (mV h⁻¹)", "HFR_mOhm_mean": "Mean HFR (mΩ)",
    "HFR_ASR_Ohm_cm2_mean": "Mean HFR·A (Ω cm²)", "DLC_initial_mF_cm2": "DLC initial (mF cm⁻²)",
    "DLC_final_mF_cm2": "DLC final (mF cm⁻²)", "n_degraded": "Degraded steps",
    "CO2_per_e": "CO₂ lost per electron (GC)", "CO2_per_e_flow": "CO₂ lost per electron (flow)",
    "GC_closure_pct": "GC closure (%)", "GC_feed_CO2_pct": "GC reading on the CO₂ feed (%)",
    "single_pass_conv_pct": "Single-pass conversion (%)",
    "CO2_consumed_pct": "CO₂ consumed (%)", "carbon_eff_pct": "Carbon efficiency (%)",
    "feed_ratio": "CO₂ feed ratio (fed / (I/2F))", "CO2_lost_mmol": "CO₂ lost over the run (mmol)",
    "EE_total_mean": "Energy efficiency, all products (%)",
    "n_excluded_by_hand": "GC points excluded by hand",
}
for _k, _p in PR.PRODUCTS.items():           # the same numbers for every product
    LABELS.update({
        f"FE_{_k}_mean": f"Mean FE {_p.name} (%)", f"FE_{_k}_max": f"Peak FE {_p.name} (%)",
        f"FE_{_k}_first2h": f"FE {_p.name}, first 2 h (%)",
        f"FE_{_k}_last2h": f"FE {_p.name}, last 2 h (%)",
        f"FE_{_k}_slope_per10h": f"FE {_p.name} trend (pp per 10 h)",
        f"j_{_k}_mean": f"Partial current density {_p.name} (mA cm⁻²)",
        f"EE_{_k}_mean": f"Energy efficiency to {_p.name} (%)",
        f"SEC_{_k}_mean": f"Energy per kg {_p.name} (kWh kg⁻¹)",
        f"u_FE_{_k}_typical": f"Typical uncertainty of FE {_p.name} (± pp)"})


LABELS.update({
    "FE_liquid_total": "FE liquid products (%)", "FE_liq_C2plus": "FE C₂₊ liquids (%)",
    "FE_liq_C1": "FE C₁ liquids (%)", "FE_total_all": "FE total, gas + liquid (%)",
    "FE_C2plus": "FE C₂₊, C₂H₄ + liquids (%)", "FE_C1": "FE C₁ products (%)",
    "C2plus_C1_ratio": "C₂₊ / C₁, with liquids (ratio of FE)", "n_liquid": "Liquid products entered"})
for _k, _q in PR.LIQUIDS.items():
    LABELS[f"FE_liq_{_k}"] = f"FE {_q.name} (%)"


def liquid_summary(run: Path) -> dict:
    """What the engine wrote about the liquid products of a run ({} if none)."""
    p = named(Path(run) / "figures", "104_liquid_products.json")
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _liquid(figs: Path) -> dict:
    d = liquid_summary(figs.parent)
    out = {}
    prods = [p for p in d.get("products", []) if isinstance(p.get("FE_pct"), (int, float))]
    if not prods:
        return out
    out["n_liquid"] = len(prods)
    for p in prods:
        out[f"FE_liq_{p['key']}"] = float(p["FE_pct"])
        LABELS.setdefault(f"FE_liq_{p['key']}", f"FE {p.get('product', p['key'])} (%)")
    for k, v in (d.get("summary") or {}).items():
        if isinstance(v, (int, float)) and np.isfinite(v):
            out[k] = float(v)
    return out


def target_of(m: dict) -> str:
    """The main product of a run from its key numbers (older runs: CO)."""
    t = m.get("target")
    return t if t in PR.PRODUCTS else ("C2H4" if "FE_C2H4_mean" in m else "CO")


def _fe(figs: Path) -> dict:
    out = {}
    for name in ("101_FE_calculation.csv", "H_FE_per_GC_point.csv"):
        p = named(figs, name)
        if not p.is_file():
            continue
        df = pd.read_csv(p, parse_dates=["datetime"])
        fe = df[df["FE_total"].notna()].copy() if "FE_total" in df else df.iloc[0:0]
        out["n_fe"] = len(fe)
        if "qc_flags" in df:
            flagged = as_text(df["qc_flags"]).ne("")
            out["n_flagged"] = int(flagged.sum())
            # summary numbers use the points that count in the averages: those
            # without a flag, unless chosen otherwise for a point
            fe = fe[in_average(df).loc[fe.index]]
            out["n_fe_used"] = len(fe)
        prods = PR.present(df.columns)
        tgt = PR.target_of(df.columns)       # C2H4 for a Cu run, CO otherwise
        out["target"] = tgt
        if fe.empty:
            return out
        for k in prods:
            out[f"FE_{k}_mean"] = float(fe[f"FE_{k}"].mean())
            out[f"FE_{k}_max"] = float(fe[f"FE_{k}"].max())
        out["FE_total_mean"] = float(fe["FE_total"].mean())
        h = (fe["datetime"] - fe["datetime"].min()).dt.total_seconds() / 3600
        out["duration_h"] = float(h.max())
        # how the main product holds up over the run
        col = f"FE_{tgt}"
        out[f"{col}_first2h"] = float(fe.loc[h <= 2, col].mean())
        out[f"{col}_last2h"] = float(fe.loc[h >= h.max() - 2, col].mean())
        if len(fe) > 3 and h.max() > 1:
            out[f"{col}_slope_per10h"] = float(np.polyfit(h, fe[col], 1)[0] * 10)
        if "I_mA" in fe:
            out["I_hold_mA"] = float(fe["I_mA"].median())
        if "j_mA_cm2" in fe and fe["j_mA_cm2"].notna().any():
            out["_j_fe"] = float(fe["j_mA_cm2"].abs().median())   # where the GC points were taken
        pairs = [("EE_total_pct", "EE_total_mean")]
        pairs += [(f"j_{k}_mA_cm2", f"j_{k}_mean") for k in prods]
        pairs += [(f"EE_{k}_pct", f"EE_{k}_mean") for k in prods]
        pairs += [(f"SEC_{k}_kWh_kg", f"SEC_{k}_mean") for k in prods]
        pairs += [(c, f"{c}_mean") for c in PR.DERIVED]
        for c, key in pairs:
            if c in fe and fe[c].notna().any():
                out[key] = float(fe[c].mean())
        # ratios of a run: from the mean FE and mean mole fractions (ratio of the means)
        for c, v in PR.of_means(fe).items():
            if np.isfinite(v):
                out[f"{c}_mean"] = float(v)
        for k in prods:
            u = f"u_FE_{k}"
            if u in fe and fe[u].notna().any():
                out[f"u_FE_{k}_typical"] = float(fe[u].median())
        if "qc_flags" in df:
            out["n_excluded_by_hand"] = int(as_text(df["qc_flags"]).str.contains("manual").sum())
        break
    return out


def _voltage(figs: Path, j_ref: float | None = None) -> dict:
    """Voltage and HFR of the hold. The hold is the level measured again and
    again (a series); in a run without one (a short staircase) it is the level
    the GC points were taken at (`j_ref`), not the average over all levels."""
    out = {}
    p = next((named(figs, n) for n in ("402_polarization_and_EIS_per_current.csv",
                                       "402_polarization_and_EIS_per_potential.csv") if named(figs, n).is_file()), None)
    if p is None:
        return out
    df = pd.read_csv(p, parse_dates=["datetime"])
    hold = df[df.get("n_cycles", 1) > 1] if "n_cycles" in df else df
    if hold.empty:
        hold = df
        if j_ref and "j_mA_cm2" in df and df["j_mA_cm2"].notna().any():
            j = df["j_mA_cm2"].abs()
            hold = df[j == j.iloc[(j - j_ref).abs().argmin()]]
    if "j_mA_cm2" in hold:
        out["j_hold_mA_cm2"] = float(hold["j_mA_cm2"].abs().median())
    if "E_mean" in hold:
        out["E_mean_V"] = float(hold["E_mean"].mean())
        if len(hold) > 3:
            h = (hold["datetime"] - hold["datetime"].min()).dt.total_seconds() / 3600
            if h.max() > 0:
                out["E_drift_mV_h"] = float(np.polyfit(h, hold["E_mean"], 1)[0] * 1000)
    for c, k in (("HFR_mOhm", "HFR_mOhm_mean"), ("HFR_ASR_Ohm_cm2", "HFR_ASR_Ohm_cm2_mean")):
        if c in hold:
            out[k] = float(hold[c].mean())
    return out


def _dlc(figs: Path) -> dict:
    out = {}
    p = named(figs, "802_CVA_DLC_bookends.txt")
    if p.is_file():
        for lab, v in re.findall(r"(initial|final):\s*DLC\s*=\s*([-\d.eE+]+)", p.read_text(encoding="utf-8")):
            out[f"DLC_{lab}_mF_cm2"] = float(v)
    p = figs / "H_DLC.csv"                       # half-cell runs of earlier versions
    if p.is_file() and not out:
        d = pd.read_csv(p)
        col = next((c for c in d.columns if "DLC" in c and "mF" in c), None)
        if col and len(d):
            out["DLC_initial_mF_cm2"], out["DLC_final_mF_cm2"] = float(d[col].iloc[0]), float(d[col].iloc[-1])
    return out


def carbon_summary(run: Path) -> dict:
    """The carbon-balance summary the engine wrote for a run ({} if none)."""
    p = named(Path(run) / "figures", "201_carbon_balance_summary.json")
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _carbon(figs: Path) -> dict:
    d = carbon_summary(figs.parent)
    s, a = d.get("summary", {}), d.get("anolyte", {})
    out = {}
    for k in ("CO2_per_e", "CO2_per_e_flow", "single_pass_conv_pct", "CO2_consumed_pct",
              "carbon_eff_pct", "feed_ratio"):
        if isinstance(s.get(k), (int, float)) and np.isfinite(s[k]):
            out[k] = float(s[k])
    if isinstance(s.get("closure"), (int, float)) and np.isfinite(s["closure"]):
        out["GC_closure_pct"] = float(s["closure"]) * 100
    if isinstance(s.get("feed_CO2_pct"), (int, float)) and np.isfinite(s["feed_CO2_pct"]):
        out["GC_feed_CO2_pct"] = float(s["feed_CO2_pct"])
    v = a.get("lost_mmol")
    if not (isinstance(v, (int, float)) and np.isfinite(v)):
        v = a.get("lost_mmol_flow")
    if isinstance(v, (int, float)) and np.isfinite(v):
        out["CO2_lost_mmol"] = float(v)
    return out


def compute(run: Path) -> dict:
    run = Path(run)
    figs = run / "figures"
    m = {"_version": VERSION}
    for part in (_fe, _voltage, _dlc, _carbon, _liquid):
        try:
            m.update(part(figs, m.get("_j_fe")) if part is _voltage else part(figs))
        except Exception as e:      # one unreadable file must not hide the rest
            m.setdefault("_errors", []).append(f"{part.__name__}: {e}")
    m.pop("_j_fe", None)
    info = run / "run_info.json"
    if info.is_file():
        i = json.loads(info.read_text(encoding="utf-8"))
        m["n_degraded"] = len(i.get("degraded", []))
    return m


def metrics(run: Path, refresh: bool = False) -> dict:
    """Cached in run/metrics.json; recomputed when the definitions change,
    when the run finished after the cache was written, or on refresh."""
    p = Path(run) / "metrics.json"
    info = Path(run) / "run_info.json"
    if p.is_file() and not refresh:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            fresh = not info.is_file() or p.stat().st_mtime >= info.stat().st_mtime
            if m.get("_version") == VERSION and fresh:
                return m
        except Exception:
            pass
    m = compute(run)
    try:
        p.write_text(json.dumps(m, indent=2), encoding="utf-8")
    except OSError:
        pass
    return m


def table(runs: list[Path]) -> pd.DataFrame:
    """One row per run: experiment, date, metadata, key numbers."""
    rows = []
    for r in runs:
        row = {"experiment": r.parent.name, "run": r.name, "_path": str(r)}
        meta = metadata.for_run(r)
        for k, v in meta.items():
            row[f"meta: {k}"] = ", ".join(v) if isinstance(v, list) else v
        row.update({k: v for k, v in metrics(r).items() if not k.startswith("_")})
        rows.append(row)
    return pd.DataFrame(rows)


def grouped(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    """Replicates as one row: for each group of runs with the same value of
    `by`, the number of runs and the mean and standard deviation of `cols`
    (SD is blank for a single run)."""
    d = df.copy()
    d[by] = d[by].astype(str).where(d[by].notna(), "(not set)")
    rows = []
    for key, g in d.groupby(by, sort=True):
        row = {by: key, "n": int(len(g))}
        for c in cols:
            v = pd.to_numeric(g[c], errors="coerce").dropna() if c in g else pd.Series(dtype=float)
            row[c] = float(v.mean()) if len(v) else np.nan
            row[f"{c} ± SD"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
