"""
populate_halfcell.py
====================
Fill the half-cell GDE calculator workbook straight from the raw instrument
files. Two ways to use it:

  * The app (and engine/run.py) call populate_from_settings() after every
    half-cell run, with the files and settings of that run, and save
    HalfCell_workbook.xlsx in the run folder.
  * Stand-alone: edit the paths below and run   python populate_halfcell.py

Needs build_halfcell_xlsx.py in the same folder (it creates the workbook,
formulas and charts; this script only reads your files and pastes them in).

What it handles for you
  * EC-Lab .mpt files: sorted by technique (from the header, not the file
    name), put on one common clock, column-name variants (<Ewe>/V, <Ewe/V>,
    Ewe/V) resolved; scan rates read from the headers.
  * Date formats: ISO (2026-10-06 13:04), ISO with 'T', and slash dates
    (6/10/2026 or 10/06/2026, with or without AM/PM). For slash dates both
    day-first and month-first are tried and the one that falls on the day of
    the EC run is used.
  * ADM/MFC logs longer than the workbook capacity are trimmed to the run
    window (and thinned evenly only if still too long).
  * Conductivity in µS/cm is converted to mS/cm.
Anything set to None is skipped.
"""
import os
import re
import glob
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import build_halfcell_xlsx as B

# ════════════════════════════════════════════════════════════════════
#  1.  YOUR FILES  (edit these)
# ════════════════════════════════════════════════════════════════════
EC_FOLDER = r"C:\Experiments\half-cell\EC"              # folder with the .mpt files
EC_FILES = None                               # or a list of .mpt paths (overrides EC_FOLDER)
ADM_FILE = r"C:\Experiments\half-cell\adm naf 10 up.xlsx"         # .xlsx or .csv
MFC_FILE = r"C:\Experiments\half-cell\MFC 1 .csv"
GC_FILE = r"C:\Experiments\half-cell\GC_Import_parsed.csv"
PH_FILE = r"C:\Experiments\half-cell\pH.csv"   # None if not measured
COND_FILE = r"C:\Experiments\half-cell\cond.csv"      # None if not measured
OUTPUT = r"C:\Experiments\half-cell\test.xlsx"

# Settings to write into the Settings tab (anything left out keeps the
# template default). Names are the s_... names in column A of Settings.
SETTINGS = {
    "s_Area": 4.0,                      # cm2
    "s_pH": 8.4,                        # catholyte bulk pH
    "s_RefElec": "Ag/AgCl (3 M KCl)",
    "s_Catalyst": "Ag",
    # "s_ADMlo": 1, "s_ADMhi": 100,
    # "s_TafJlo": 10, "s_TafJhi": 50, "s_TafEmax": -0.35,
}

# ════════════════════════════════════════════════════════════════════
#  2.  READERS
# ════════════════════════════════════════════════════════════════════
TECH_TITLES = [("potentio electrochemical impedance", "PEIS"),
               ("galvano electrochemical impedance", "GEIS"),
               ("cyclic voltammetry advanced", "CVA"), ("cyclic voltammetry", "CVA"),
               ("linear sweep voltammetry", "LSV"), ("chronoamperometry", "CA"),
               ("chronopotentiometry", "CP"), ("open circuit voltage", "OCV")]


def read_mpt(path):
    """One EC-Lab ASCII file -> dict(tech, acq, start, rates, df)."""
    with open(path, encoding="latin1") as fh:
        head = [next(fh) for _ in range(3)]
    nb = int(re.search(r"(\d+)", head[1]).group(1))
    with open(path, encoding="latin1") as fh:
        lines = [next(fh) for _ in range(nb)]
    tech = "OTHER"
    for line in lines[:8]:
        low = line.strip().lower()
        for title, tag in TECH_TITLES:
            if low.startswith(title):
                tech = tag
                break
        if tech != "OTHER":
            break

    def stamp(key):
        for line in lines:
            if line.startswith(key):
                txt = line.split(":", 1)[1].strip()
                return datetime.strptime(txt.split(".")[0], "%m/%d/%Y %H:%M:%S")   # EC-Lab: month first
        return None
    rates = None
    for line in lines:
        if line.startswith("dE/dt") and "unit" not in line:
            rates = [float(v) for v in re.findall(r"[-+]?\d+\.?\d*", line[5:])]
            break
    df = pd.read_csv(path, sep="\t", skiprows=nb - 1, encoding="latin1")
    df.columns = [c.strip() for c in df.columns]
    return dict(path=path, tech=tech, acq=stamp("Acquisition started on"),
                start=stamp("Technique started on"), rates=rates, df=df)


def pick(df, *names):
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce")
    return None


def E_col(df):
    return pick(df, "<Ewe>/V", "<Ewe/V>", "Ewe/V")


def I_col(df):
    v = pick(df, "<I>/mA", "I/mA")
    if v is None:
        v = pick(df, "<I>/A", "I/A")
        v = None if v is None else v * 1000
    return v


def parse_times(values, ref):
    """Parse a column of times whatever the format. Slash dates are read both
    day-first and month-first; the reading that lands nearest `ref` wins."""
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s)
    if s.map(lambda v: isinstance(v, datetime)).all():
        return pd.to_datetime(s)
    s = s.astype(str).str.strip()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if s.str.match(r"^\d{4}-\d{2}-\d{2}").all():
            return pd.to_datetime(s, format="ISO8601", errors="coerce")
        a = pd.to_datetime(s, dayfirst=True, errors="coerce")
        b = pd.to_datetime(s, dayfirst=False, errors="coerce")
    if ref is None:
        return a
    da = abs((a.dropna().median() - ref).total_seconds()) if a.notna().any() else np.inf
    db = abs((b.dropna().median() - ref).total_seconds()) if b.notna().any() else np.inf
    return a if da <= db else b


def read_table(path):
    """CSV (comma or tab) or Excel -> DataFrame with the real header row."""
    if path.lower().endswith((".xlsx", ".xlsm", ".xls")):
        raw = pd.read_excel(path, header=None)
    else:
        with open(path, "rb") as fh:
            bom = fh.read(4)
        # Mettler-Toledo meters export UTF-16; most loggers write UTF-8
        enc = "utf-16" if bom[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        with open(path, encoding=enc, errors="replace") as fh:
            first = fh.readline()
        sep = "\t" if first.count("\t") > first.count(",") else ","
        raw = pd.read_csv(path, header=None, sep=sep, encoding=enc,
                          encoding_errors="replace", dtype=str, keep_default_na=False)
    time_names = {"logtime", "time", "date/time", "acquired_dt", "datetime", "date", "timestamp"}
    for i in range(min(len(raw), 30)):
        row = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
        if any(v in time_names for v in row):
            df = raw.iloc[i + 1:].copy()
            df.columns = [str(v).strip() for v in raw.iloc[i].tolist()]
            df = df.loc[:, [c for c in df.columns if c and c.lower() != "nan"]]
            return df.reset_index(drop=True)
    raise ValueError(f"no time column found in {os.path.basename(path)}")


def first_col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def read_series(path, value_names, ref, scale=None):
    """Two-column (time, value) series from a logger export."""
    df = read_table(path)
    tc = first_col(df, "LogTime", "Time", "Date/Time", "Acquired_dt", "Datetime", "Date", "Timestamp")
    vc = first_col(df, *value_names)
    if vc is None:
        raise ValueError(f"{os.path.basename(path)}: none of {value_names} found; columns are {list(df.columns)}")
    out = pd.DataFrame({"t": parse_times(df[tc].values, ref),
                        "v": pd.to_numeric(df[vc], errors="coerce")})
    if scale is not None:
        out["v"] = out["v"] * scale(df)
    return out.dropna().sort_values("t").drop_duplicates("t").reset_index(drop=True)


def cond_scale(df):
    uc = first_col(df, "Result Unit", "Unit")
    if uc is None:
        return 1.0
    return df[uc].astype(str).str.contains("µS|uS|μS", regex=True).map({True: 0.001, False: 1.0}).values


def fit_capacity(ts, cap, lo, hi, name):
    """Trim a logger series to [lo, hi]; thin evenly if still above capacity."""
    if ts.empty:
        return ts
    n0 = len(ts)
    ts = ts[(ts.t >= lo) & (ts.t <= hi)]
    if len(ts) > cap:
        step = int(np.ceil(len(ts) / cap))
        ts = ts.iloc[::step]
        _log(f"   {name}: {n0} rows -> trimmed to run window and thinned 1:{step} -> {len(ts)} rows")
    elif len(ts) < n0:
        _log(f"   {name}: {n0} rows -> trimmed to the run window -> {len(ts)} rows")
    return ts.reset_index(drop=True)


# ════════════════════════════════════════════════════════════════════
#  3.  WRITE INTO THE WORKBOOK
# ════════════════════════════════════════════════════════════════════
_log = print          # replaced by populate(..., log_fn=...)


def write_cols(ws, cols, cap, name):
    n = len(cols[0])
    if n > cap:
        _log(f"   [!] {name}: {n} rows exceed capacity {cap}; the last {n - cap} are cut")
        n = cap
    for j, col in enumerate(cols):
        vals = list(col[:n])
        for i, v in enumerate(vals):
            if v is None:
                continue
            if isinstance(v, (pd.Timestamp, np.datetime64)):
                if pd.isna(v):
                    continue
                v = pd.Timestamp(v).to_pydatetime()
            elif isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    continue
                v = float(v)
            elif isinstance(v, np.integer):
                v = int(v)
            ws.cell(row=B.R0 + i, column=j + 1, value=v)
    _log(f"   {name}: {n} rows")


def fill(wb, ec_files=None, gc_file=None, adm_file=None, mfc_file=None,
         ph_file=None, cond_file=None, settings=None):
    """Paste every data set into the workbook. Arguments left as None fall
    back to the paths at the top of this file (stand-alone use)."""
    if ec_files is None:
        ec_files = EC_FILES or sorted(glob.glob(os.path.join(EC_FOLDER, "*.mpt")))
        gc_file, adm_file, mfc_file = GC_FILE, ADM_FILE, MFC_FILE
        ph_file, cond_file, settings = PH_FILE, COND_FILE, SETTINGS
    files = list(ec_files)
    runs = [read_mpt(p) for p in files]
    runs = [r for r in runs if r["acq"] is not None]
    if not runs:
        raise SystemExit("No readable .mpt files found.")
    runs.sort(key=lambda r: r["start"] or r["acq"])
    ref = min(r["acq"] for r in runs)
    if len({r["acq"] for r in runs}) > 1:
        _log("   note: files have different acquisition starts - all put on the earliest clock")
    for r in runs:                                   # common clock (s from `ref`)
        r["t"] = pd.to_numeric(r["df"]["time/s"], errors="coerce") + (r["acq"] - ref).total_seconds()
        _log(f"   {r['tech']:<5} {os.path.basename(r['path'])}  ({len(r['df'])} rows)")
    B.set_setting(wb, "s_AcqStart", ref)
    by = {}
    for r in runs:
        by.setdefault(r["tech"], []).append(r)
    for t in by:
        if t not in ("PEIS", "CA", "LSV", "OCV", "CVA"):
            _log(f"   [!] {t} files are not used by the half-cell workbook: "
                  + ", ".join(os.path.basename(r['path']) for r in by[t]))

    def stack(lst, extra):
        parts = []
        for k, r in enumerate(lst):
            df = r["df"]
            ns = pick(df, "Ns")
            ns = (ns.fillna(0) if ns is not None else pd.Series(0, index=df.index)) + 100 * k
            parts.append(extra(df, r["t"], ns))
        return pd.concat(parts, ignore_index=True)

    if "PEIS" in by:
        d = stack(by["PEIS"], lambda df, t, ns: pd.DataFrame(
            {"f": pick(df, "freq/Hz"), "re": pick(df, "Re(Z)/Ohm"), "im": pick(df, "-Im(Z)/Ohm"),
             "t": t, "E": E_col(df), "I": I_col(df), "ns": ns}))
        write_cols(wb["EC_PEIS"], [d[c].values for c in ["f", "re", "im", "t", "E", "I", "ns"]],
                   B.CAP["PEIS"], "EC_PEIS")
    if "CA" in by:
        d = stack(by["CA"], lambda df, t, ns: pd.DataFrame({"t": t, "E": E_col(df), "I": I_col(df), "ns": ns}))
        write_cols(wb["EC_CA"], [d[c].values for c in ["t", "E", "I", "ns"]], B.CAP["CA"], "EC_CA")
    if "LSV" in by:
        if len(by["LSV"]) > 1:
            _log(f"   [!] {len(by['LSV'])} LSV files: only the first goes into EC_LSV")
        r = by["LSV"][0]
        write_cols(wb["EC_LSV"], [r["t"].values, E_col(r["df"]).values, I_col(r["df"]).values],
                   B.CAP["LSV"], "EC_LSV")
        if r["rates"]:
            B.set_setting(wb, "s_LSVrate", r["rates"][0])
    if "OCV" in by:
        if len(by["OCV"]) > 1:
            _log(f"   [!] {len(by['OCV'])} OCV files: only the first goes into EC_OCV")
        r = by["OCV"][0]
        write_cols(wb["EC_OCV"], [r["t"].values, E_col(r["df"]).values], B.CAP["OCV"], "EC_OCV")
    if "CVA" in by:
        cvas = by["CVA"]
        if len(cvas) > 2:
            _log(f"   [!] {len(cvas)} CVA files: the first and the last are used")
        for tab, r in zip(["EC_CVA_1", "EC_CVA_2"], [cvas[0], cvas[-1]] if len(cvas) > 1 else [cvas[0]]):
            ns = pick(r["df"], "Ns")
            write_cols(wb[tab], [r["t"].values, E_col(r["df"]).values, I_col(r["df"]).values,
                                 (ns.fillna(0) if ns is not None else pd.Series(0, index=r["df"].index)).values],
                       B.CAP["CVA"], tab)
            for i in range(B.NSR):
                rate = r["rates"][i] if r["rates"] and i < len(r["rates"]) else None
                wb[tab][f"M{7+i}"] = rate
                wb[tab][f"N{7+i}"] = "yes" if rate else None

    t_end = ref + timedelta(seconds=float(max(r["t"].max() for r in runs)))
    lo, hi = ref - timedelta(minutes=30), t_end + timedelta(minutes=30)

    # ---- GC ----------------------------------------------------------
    if gc_file:
        g = read_table(gc_file)
        tc = first_col(g, "Acquired_dt", "Date/Time", "Time")
        cols = ["Ch1_CO_Area", "Ch2_H2_Area", "Ch1_CH4_Area", "Ch1_C2H4_Area", "Ch1_CO2_Area"]
        t = parse_times(g[tc].values, ref)
        vals = [pd.to_numeric(g[c], errors="coerce") if c in g.columns else pd.Series(np.nan, index=g.index)
                for c in cols]
        keep = t.notna().values
        write_cols(wb["GC"], [t[keep].values] + [v[keep].values for v in vals], B.CAP["GC"], "GC")
        lo = min(lo, t.min() - timedelta(minutes=15))
        hi = max(hi, t.max() + timedelta(minutes=15))

    # ---- loggers -----------------------------------------------------
    jobs = [(adm_file, "ADM", ("LogFlow", "Flow", "Mass_Flow"), None, True),
            (mfc_file, "MFC", ("Mass_Flow", "LogFlow", "Flow"), None, True),
            (ph_file, "pH", ("Result", "pH"), None, False),
            (cond_file, "Conductivity", ("Result", "Conductivity"), cond_scale, False)]
    cap = {"ADM": B.CAP["ADM"], "MFC": B.CAP["MFC"], "pH": B.CAP["PH"], "Conductivity": B.CAP["COND"]}
    for path, tab, names, scale, trim in jobs:
        if not path:
            continue
        ts = read_series(path, names, ref, scale)
        if trim:
            ts = fit_capacity(ts, cap[tab], lo, hi, tab)
        overlap = ((ts.t >= ref) & (ts.t <= t_end)).sum() if not ts.empty else 0
        if overlap == 0:
            _log(f"   [!] {tab}: no data between {ref:%d %b %H:%M} and {t_end:%H:%M} (the EC run); "
                  f"its data run {ts.t.min():%d %b %H:%M} - {ts.t.max():%H:%M}" if not ts.empty else
                  f"   [!] {tab}: no usable rows")
        write_cols(wb[tab], [ts.t.values, ts.v.values], cap[tab], tab)

    for k, v in (settings or {}).items():
        B.set_setting(wb, k, v)


# ════════════════════════════════════════════════════════════════════
#  4.  CALLED BY THE APP / engine/run.py
# ════════════════════════════════════════════════════════════════════
# Python reference-electrode keys (edra_analysis.REF_POTENTIALS_SHE) -> workbook list entries
REF_NAMES = {
    "ag/agcl_sat": "Ag/AgCl (sat. KCl)", "ag/agcl": "Ag/AgCl (sat. KCl)",
    "ag/agcl_3.5m": "Ag/AgCl (3.5 M KCl)", "ag/agcl_3m": "Ag/AgCl (3 M KCl)",
    "ag/agcl_1m": "Ag/AgCl (1 M KCl)", "sce": "SCE (sat.)",
    "hg/hgo_1m": "Hg/HgO (1 M KOH)", "hg/hgo": "Hg/HgO (1 M KOH)",
    "hg/hgo_0.1m": "Hg/HgO (0.1 M KOH)", "mse": "Hg/Hg2SO4 (MSE, sat.)",
    "she": "SHE", "nhe": "SHE", "rhe": "RHE",
}


def _outlet_molar_volume() -> float:
    """L at the outlet meter per mol of dry gas (MOLAR_VOLUME_L_MOL, with the
    water correction when the outlet is measured wet): the value the Python FE uses."""
    try:
        import carbon_balance
        return float(carbon_balance.outlet_molar_volume())
    except Exception:
        return 24.2


def workbook_settings(S) -> dict:
    """The app's settings, translated to the workbook's s_... names, so the
    workbook starts from exactly the choices the Python run used."""
    g = lambda k, d=None: getattr(S, k, d)
    area = g("HALFCELL_AREA_CM2") or g("ELECTRODE_AREA_CM2", 1.0)
    ref_key = re.sub(r"[\s_]+", "", str(g("HALFCELL_REF_ELECTRODE", "Ag/AgCl_3M")).lower())
    ref = next((v for k, v in REF_NAMES.items() if re.sub(r"[\s_]+", "", k) == ref_key), None)
    ru = g("HALFCELL_RU_SOURCE", "nearest")
    onset = list(g("LSV_ONSET_J_MA_CM2", (1.0, 10.0)) or (1.0, 10.0))
    taf = list(g("TAFEL_J_RANGE_MA_CM2", (0.05, 20.0)) or (0.05, 20.0))
    try:                                   # the gas samples of a hold: the rule of the analysis itself
        import ec_analysis
        grace = float(ec_analysis.HOLD_GRACE_MIN)
    except Exception:
        grace = 1.0
    out = {
        "s_Area": float(area), "s_TempC": float(g("TEMPERATURE_C", 25.0)),
        "s_Vm": _outlet_molar_volume(),
        "s_pH": float(g("HALFCELL_PH", 7.0)),
        "s_ErefCustom": g("HALFCELL_REF_POTENTIAL_V"),
        "s_Scale": str(g("HALFCELL_POTENTIAL_SCALE", "RHE")).replace("REF", "ref"),
        "s_RuMode": ru if ru in ("nearest", "median") else "fixed",
        "s_RuFixed": None if ru in ("nearest", "median") else float(ru),
        "s_IRApplied": float(g("HALFCELL_IR_APPLIED_FRACTION", 0.0)),
        "s_IRCorrect": float(g("HALFCELL_IR_CORRECT_FRACTION", 1.0)),
        "s_HoldMin": float(g("HOLD_MIN_S", 30.0)),
        "s_Transient": float(g("HOLD_TRANSIENT_S", 30.0)),
        "s_OCVthr": float(g("REST_J_MA_CM2", 0.05)),
        "s_Catalyst": g("CATALYST", "Ag"),
        "s_SlopeCO": float(g("GC_SLOPE_CO")), "s_SlopeH2": float(g("GC_SLOPE_H2")),
        "s_SlopeCH4": float(g("GC_SLOPE_CH4")), "s_SlopeC2H4": float(g("GC_SLOPE_C2H4")),
        "s_SlopeCO2": float(g("GC_SLOPE_CO2")),
        "s_SlopePct": "TRUE" if g("GC_SLOPE_IS_PERCENT", True) else "FALSE",
        "s_ADMstart": float(g("ADM_BASELINE_START_MIN")),
        "s_ADMend": float(g("ADM_BASELINE_END_MIN")),
        "s_ADMmode": str(g("ADM_FILTER_MODE", "fixed")),
        "s_ADMhw": float(g("ADM_FILTER_HALF_WIDTH_SCCM", 10.0)),
        "s_ADMlo": float(g("ADM_FILTER_LOW")), "s_ADMhi": float(g("ADM_FILTER_HIGH")),
        "s_SettleIn": g("QC_SETTLE_MIN"),          # a sample this soon after a step is not counted
        "s_Grace": grace,
        "s_DLCEeval": g("DLC_EVAL_POTENTIAL_V"),
        "s_Onset1": float(onset[0]), "s_Onset2": float(onset[-1]),
        "s_TafJlo": float(taf[0]), "s_TafJhi": float(taf[-1]),
    }
    if ref:
        out["s_RefElec"] = ref
    return out


def populate(output, ec_files, gc_file=None, adm_file=None, mfc_file=None,
             ph_file=None, cond_file=None, settings=None, log_fn=print):
    """Build the workbook and paste the data in. Returns the output path."""
    global _log
    _log = log_fn
    try:
        B.build(output, fill_fn=lambda wb: fill(
            wb, ec_files, gc_file, adm_file, mfc_file, ph_file, cond_file, settings))
    finally:
        _log = print
    return output


def populate_from_settings(found: dict, output, log_fn=print):
    """Entry point for engine/run.py: `found` is run.py's file discovery."""
    import settings as S
    log_fn("Writing the half-cell workbook (live Excel formulas) ...")
    populate(output, found["mpt"], found.get("gc"), found.get("adm"), found.get("mfc"),
             found.get("ph"), found.get("cond"), workbook_settings(S), log_fn=log_fn)
    log_fn(f"   [done] {os.path.basename(output)} (Excel recalculates it when opened)")
    return output


if __name__ == "__main__":
    print("Building workbook ...")
    B.build(OUTPUT, fill_fn=fill)
    print(f"Saved: {OUTPUT}\nOpen it in Excel (it recalculates on opening), then check the Settings tab.")
