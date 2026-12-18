"""The data tables of one run, ready to plot.

Each table gets a readable name and, where it has a time, two common time
columns so different tables can be overlaid on one axis:

    time [datetime]               absolute date-time
    t_h  [h since electrolysis]   hours since the cell was first put under
                                  load (the start of the first hold)

The engine writes times on different clocks (EC-Lab acquisition start, start
of the electrolysis, start of the extended hold); `TIME_BASES` records which
clock each export uses so they can all be converted.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import PROJECT_ROOT
from .run_files import named

ENGINE = PROJECT_ROOT / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

T_ABS = "time [datetime]"
T_H = "t_h [h since electrolysis]"


@dataclass
class Dataset:
    key: str
    label: str
    group: str
    path: Path
    df: pd.DataFrame
    note: str = ""
    numeric: list[str] = field(default_factory=list)


# key, label, group, file, time basis, note
#   file:  one name, or several: the first that the run has is read. A run of a
#          version before 2.1 has its tables under earlier numbers (run_files.named
#          finds those); the H_... names are those of half-cell runs before 2.0.
#   basis: ("abs", col)       column holds a date-time
#          ("acq_h", col)     hours since the EC-Lab acquisition start
#          ("elec_h", col)    hours since the start of the electrolysis
#          ("hold_h", col)    hours since the first spectrum of a series
SPECS = [
    ("fe", "Faradaic efficiency per GC injection", "Gas & FE", "101_FE_calculation.csv",
     ("abs", "datetime"), "FE, outlet flow and current at every GC injection, with the hold it was made in."),
    ("fe_level", "Faradaic efficiency per level", "Gas & FE",
     ("102_FE_per_level.csv", "H_FE_vs_potential.csv"), None,
     "The average at each set point (current or potential); 'counted' is false where no sample passed the checks."),
    ("fe_hold", "Faradaic efficiency per hold", "Gas & FE", "102_FE_per_hold.csv", ("abs", "t_start"), ""),
    ("carbon", "Carbon balance per GC injection", "Gas & FE", "201_carbon_balance.csv",
     ("abs", "datetime"), "CO₂ fed, out and lost, CO₂ lost per electron, GC closure."),
    ("holds", "Holds: potential and current at steady state", "Electrochemistry",
     ("401_holds.csv", "H_holds.csv"), ("abs", "t_start"), "One row per hold at a set current or potential."),
    ("vi_hold", "Voltage & current during holds", "Electrochemistry", "452_raw_VI_hold.csv",
     ("acq_h", "elapsed_h"), "Every recorded hold sample (all techniques)."),
    ("vi_sweep", "Voltage & current during EIS sweeps", "Electrochemistry", "452_raw_VI_sweep.csv",
     ("acq_h", "elapsed_h"), ""),
    ("dlc", "Double-layer capacitance of every CV set", "Electrochemistry",
     ("802_CVA_DLC.csv", "H_DLC.csv"), ("abs", "datetime"), ""),
    ("lsv", "Linear sweeps: onset potentials and Tafel slope", "Electrochemistry",
     ("403_LSV_summary.csv", "H_LSV_summary.csv"), None, ""),
    ("eis_pts", "Impedance points (all spectra)", "Impedance", "453_electrode_we_EIS.csv",
     ("acq_h", "elapsed_h"), "Re/−Im Z, |Z|, phase per frequency; colour by 'cycle' or 'file'."),
    ("eis_cycles", "Impedance spectra under load: level, potential, HFR, one-arc fit", "Impedance",
     ("402_polarization_and_EIS_per_current.csv", "402_polarization_and_EIS_per_potential.csv", "H_spectra.csv"),
     ("abs", "datetime"), "One row per spectrum."),
    ("eis_rest", "Impedance spectra at rest (open circuit)", "Impedance", "801_spectra_at_rest.csv",
     ("abs", "datetime"), ""),
    ("drt_level", "DRT spectra γ(f) of the spectra under load", "DRT",
     ("603_EIS_DRT_spectra_per_current_long.csv", "603_EIS_DRT_spectra_per_potential_long.csv",
      "H_EIS_DRT_spectra_long.csv"), None, "Plot γ vs freq_Hz and colour by 'loop'."),
    ("drt_bands", "DRT band resistances & oscillation", "DRT", "701_oscillation_bands.csv",
     ("hold_h", "t_h"), "Per spectrum of a series: band R, R_inf, λ, and FE at that time."),
    ("degradation", "Slow changes over a series: resistance and capacitance of each frequency window", "DRT",
     "701_degradation_metrics.csv", ("hold_h", "t_h"), "One row per spectrum."),
    ("drt_spectra", "DRT spectra γ(f), every spectrum of a series", "DRT", "602_EIS_DRT_spectra_hold_long.csv",
     ("hold_h", "elapsed_h"), "Plot γ vs freq_Hz and colour by 'loop'."),
    ("drt_peaks", "Tracked DRT peaks", "DRT", "702_DRT_peak_tracks.csv", ("hold_h", "t_h"), ""),
    ("stationarity", "Potential noise & drift per hold", "Electrochemistry", "906_stationarity.csv",
     ("hold_h", "t_h"), ""),
    # a table only runs of earlier versions have (now part of 101_FE_calculation.csv)
    ("hc_fe", "Half-cell (earlier version): FE per GC injection", "Gas & FE", "H_FE_per_GC_point.csv",
     ("abs", "datetime"), ""),
]


def _file(figs: Path, names) -> Path | None:
    """The table of a SPECS entry in a run's figures folder: the first of its
    names that exists, under that name or the one an earlier version gave it."""
    for n in ((names,) if isinstance(names, str) else names):
        p = named(figs, n)
        if p.is_file():
            return p
    return None


def _read(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path, comment="#", low_memory=False)
    except Exception:
        return None


def _settings(run_dir: Path) -> dict:
    p = run_dir / "settings_used.yaml"
    if not p.is_file():
        return {}
    flat = {}
    for sec in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).values():
        if isinstance(sec, dict):
            flat.update(sec)
    return flat


def _acq_from_tables(vi: pd.DataFrame | None, holds: pd.DataFrame | None) -> pd.Timestamp | None:
    """The start of the acquisition from the tables of a run, for a run whose
    EC-Lab files are no longer where they were: the start of the first hold of
    a file (a clock time) less the time into the acquisition of the first point
    of that file. The median over the files is taken."""
    if vi is None or holds is None or not {"file", "elapsed_h"} <= set(vi.columns) \
            or not {"file", "t_start"} <= set(holds.columns):
        return None
    first = vi.groupby(vi["file"].astype(str))["elapsed_h"].min()
    t0 = pd.to_datetime(holds["t_start"], errors="coerce").groupby(holds["file"].astype(str)).min()
    est = [t0[f] - pd.Timedelta(hours=float(first[f])) for f in t0.index
           if f in first.index and pd.notna(t0[f]) and pd.notna(first[f])]
    if not est:
        return None
    return pd.Timestamp(int(pd.Series([e.value for e in est]).median())).round("ms")


def clocks(run_dir: Path) -> dict:
    """The reference times of a run: acquisition start, start of the
    electrolysis, start of the extended hold (whichever can be found)."""
    figs = run_dir / "figures"
    out: dict[str, pd.Timestamp] = {}
    mpt = _settings(run_dir).get("MPT_FILES") or []
    try:
        import edra_analysis as ca
        starts = [pd.Timestamp(ca.mpt_start_time(p)) for p in mpt if Path(p).is_file()]
        if starts:
            out["acq"] = min(starts)
    except Exception:
        pass
    vi = _read(named(figs, "452_raw_VI_hold.csv"))
    if "acq" not in out:                           # the EC-Lab files were moved or deleted since the run
        h_file = _file(figs, ("401_holds.csv", "H_holds.csv"))
        acq = _acq_from_tables(vi, _read(h_file) if h_file else None)
        if acq is not None:
            out["acq"] = acq
    if vi is not None and "acq" in out and "file" in vi.columns:
        el = vi[vi["file"].astype(str).str.contains(r"_(?:GEIS|CP|CA)_", regex=True)]
        if len(el):
            out["elec"] = out["acq"] + pd.Timedelta(hours=float(el["elapsed_h"].min()))
    cyc_file = _file(figs, ("402_polarization_and_EIS_per_current.csv", "402_polarization_and_EIS_per_potential.csv"))
    cyc = _read(cyc_file) if cyc_file else None
    if cyc is not None and {"datetime", "n_cycles"} <= set(cyc.columns):
        hold = cyc[cyc["n_cycles"] > 1]
        if len(hold):
            out["hold"] = pd.to_datetime(hold["datetime"]).min()
    h_file = _file(figs, ("401_holds.csv", "H_holds.csv"))
    h = _read(h_file) if h_file else None
    if h is not None and "t_start" in h.columns:
        load = h[h["kind"].astype(str) == "load"] if "kind" in h.columns else h
        if len(load):                              # the cell first under load: the clock of every table
            out["elec"] = pd.to_datetime(load["t_start"]).min()
    if "elec" not in out:
        fe = _read(named(figs, "101_FE_calculation.csv"))
        if fe is not None and "in_CP" in fe.columns:
            t = pd.to_datetime(fe.loc[fe["in_CP"].astype(bool), "datetime"])
            if len(t):
                out["elec"] = t.min()
    return out


def _add_time(df: pd.DataFrame, basis, ck: dict) -> pd.DataFrame:
    if not basis:
        return df
    kind, col = basis
    if col not in df.columns:
        return df
    if kind == "abs":
        t = pd.to_datetime(df[col], errors="coerce")
    else:
        ref = {"acq_h": ck.get("acq"), "elec_h": ck.get("elec"), "hold_h": ck.get("hold")}[kind]
        if ref is None:
            return df
        t = ref + pd.to_timedelta(pd.to_numeric(df[col], errors="coerce"), unit="h")
    df = df.copy()
    df.insert(0, T_ABS, t)
    if ck.get("elec") is not None:
        df.insert(1, T_H, (t - ck["elec"]).dt.total_seconds() / 3600.0)
    return df


def load_one(run_dir: Path, key: str) -> Dataset | None:
    """One table of a run (used to overlay the same table from several runs)."""
    run_dir = Path(run_dir)
    figs = run_dir / "figures"
    for k, label, group, fname, basis, note in SPECS:
        path = _file(figs, fname) if k == key else None
        if path is not None:
            df = _read(path)
            if df is None or df.empty:
                return None
            df = _add_time(df, basis, clocks(run_dir))
            return Dataset(k, label, group, path, df, note, _numeric(df))
    if key in ("ecm", "ecm_arcs"):
        return load_run(run_dir).get(key)
    return None


def available(run_dir: Path) -> list[tuple[str, str]]:
    """(key, label) of the standard tables a run has, without loading them."""
    figs = Path(run_dir) / "figures"
    return [(k, f"{g} · {lab}") for k, lab, g, fname, _, _ in SPECS if _file(figs, fname) is not None]


def load_run(run_dir: Path) -> dict[str, Dataset]:
    """Every plottable table of a run, keyed by dataset key."""
    run_dir = Path(run_dir)
    figs = run_dir / "figures"
    ck = clocks(run_dir)
    out: dict[str, Dataset] = {}
    seen = set()
    for key, label, group, fname, basis, note in SPECS:
        p = _file(figs, fname)
        if p is None:
            continue
        df = _read(p)
        if df is None or df.empty:
            continue
        seen.add(p.name)
        df = _add_time(df, basis, ck)
        out[key] = Dataset(key, label, group, p, df, note, _numeric(df))
    try:
        import build_fullcell_xlsx as fx
        for name in ("604_EIS_DRT_ECM_table.txt", "63_EIS_DRT_ECM_table.txt"):
            if named(figs, name).is_file():
                loops, arcs = fx.parse_ecm_table(str(named(figs, name)))
                if loops is not None:
                    df = _add_time(loops, ("elec_h", "t_h"), ck)
                    out["ecm"] = Dataset("ecm", "Equivalent-circuit fit per loop", "Impedance",
                                         figs / name, df, "R_s, R_pol and fit quality.", _numeric(df))
                    df = _add_time(arcs, ("elec_h", "t_h"), ck)
                    out["ecm_arcs"] = Dataset("ecm_arcs", "Equivalent-circuit arcs", "Impedance",
                                              figs / name, df, "Colour by 'arc'.", _numeric(df))
                break
    except Exception:
        pass
    for p in sorted(figs.glob("*.csv")):
        if p.name in seen or p.stat().st_size > 30e6:      # skip very large raw exports
            continue
        df = _read(p)
        if df is None or df.empty or len(df.columns) < 2:
            continue
        key = "other:" + p.stem
        out[key] = Dataset(key, p.stem, "Other tables", p, df, "", _numeric(df))
    return out


def _numeric(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c == T_ABS or pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def thin(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """Evenly thin a table for display (the saved figure uses all points)."""
    if len(df) <= max_points:
        return df
    step = int(np.ceil(len(df) / max_points))
    return df.iloc[::step]
