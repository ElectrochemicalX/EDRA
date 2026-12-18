"""
nova_import.py
==============
Read the text files a Metrohm Autolab NOVA procedure exports and write them
out again in the layout of EC-Lab .mpt files, so that the rest of the analysis
(which reads .mpt files) runs on NOVA data unchanged.

What NOVA exports (two procedures of May and June 2026 were used to write this)
------------------------------------------------------------------------------
* One text file per command: columns separated by tabs, one header line of
  column names, UTF-8 with a byte-order mark.
* A file can hold several blocks, each with its own header line (the steps of a
  current ramp), and a stray line of program text above the header.
* Every measured point carries "Time (s)" on ONE clock that runs through the
  whole procedure. CV files give the scan rate once per block of scans; their
  last column is the scan number, and only sometimes a time.
* No file says at what time of day the procedure started, which technique a
  file belongs to, what the settings of an impedance sweep were, or what the DC
  voltage and current were at each frequency.

How the gaps are filled
-----------------------
* Start time: the "Time (s)" of a file's last row is when the file was written,
  so  start = time the file was last modified - last "Time (s)".  The median
  over the files is used when they agree; otherwise the time of time.txt, and
  a start time entered by hand always wins.
* Technique and place in the procedure: from the columns of each file and its
  place on the clock (ramp, hold, sweep after each hold, ...), never from the
  file name alone. A choice made by hand wins.
* DC current of an impedance sweep: the current of the step that ends just
  before it (a sweep after an open-circuit step, or before any current, is at
  zero current). A value entered by hand wins.
* Whatever stays unknown is NOT invented: the converted files simply lack that
  column, and `Conversion.notes` / `.warnings` say so.

The procedure this understands is the lab's standard full-cell one:
  impedance, CV, open circuit -> current ramp -> impedance, CV ->
  N x [open circuit, constant-current hold, impedance, CV] -> open circuit, impedance.
Any of these parts may be missing.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 3                              # raise when the conversion changes: converted files are then made again
OUT_DIR = ".converted_for_analysis"      # made inside the NOVA folder
OPTIONS_FILE = "nova.yaml"               # kept in the experiment folder
FOLDER_NAMES = ("Electrochemical", "Nova", "NOVA", "Autolab", "EC")
STATE_FILE = "conversion.json"

# role -> (EC-Lab step number, EC-Lab technique token): the numbering the
# classic pipeline (edra_analysis.run_analysis) looks its files up by.
ROLES = {
    "peis_initial":  (1, "PEIS"), "cva_initial":   (2, "CVA"), "ocv_initial":  (4, "OCV"),
    "cp_ramp":       (5, "CP"),   "geis_postramp": (6, "GEIS"), "cva_postramp": (7, "CVA"),
    "ocv_loop":      (8, "OCV"),  "cp_loop":       (9, "CP"),  "geis_loop":    (10, "GEIS"),
    "cva_loop":      (11, "CVA"), "ocv_final":     (13, "OCV"), "peis_final":   (14, "PEIS"),
}
LOOPED = ("ocv_loop", "cp_loop", "geis_loop", "cva_loop")
ROLE_LABELS = {
    "peis_initial": "Impedance before the experiment", "cva_initial": "CV before the experiment",
    "ocv_initial": "Open circuit before the ramp", "cp_ramp": "Current ramp",
    "geis_postramp": "Impedance after the ramp", "cva_postramp": "CV after the ramp",
    "ocv_loop": "Open circuit before a hold", "cp_loop": "Constant-current hold",
    "geis_loop": "Impedance after a hold", "cva_loop": "CV after a hold",
    "ocv_final": "Open circuit at the end", "peis_final": "Impedance at the end",
    "ignore": "Not used",
}
KIND_LABELS = {"eis": "Impedance sweep", "cp": "Constant current", "ocp": "Open circuit",
               "cv": "CV", "ca": "Constant potential", "info": "Procedure name and date",
               "unknown": "Not recognised"}
KIND_OF_ROLE = {"PEIS": "eis", "GEIS": "eis", "CVA": "cv", "OCV": "ocp", "CP": "cp"}
TITLES = {"PEIS": "Potentio Electrochemical Impedance Spectroscopy",
          "GEIS": "Galvano Electrochemical Impedance Spectroscopy",
          "CVA": "Cyclic Voltammetry Advanced", "OCV": "Open Circuit Voltage",
          "CP": "Chronopotentiometry"}

MAX_START_SPREAD_S = 120.0     # file times "agree" when their start estimates lie within this
LOAD_GAP_S = 120.0             # a sweep this soon after a current step is taken to be under that current


class NovaError(ValueError):
    pass


# ─────────────────────────────────────────────────────────────────
#  Reading one file
# ─────────────────────────────────────────────────────────────────
def _column(name: str) -> str | None:
    """Our name for a NOVA column heading (None = not used)."""
    s = name.strip().lower().replace("ω", "ohm").replace("Ω".lower(), "ohm")
    if not s:
        return None
    if "frequency" in s:
        return "f"
    if s.startswith("-z''") or s.startswith("-z\""):
        return "mzim"
    if s.startswith("z''") or s.startswith("z\""):
        return "zim"
    if s.startswith("z'"):
        return "zre"
    if s.startswith("-phase"):
        return "mphase"
    if s.startswith("z ") or s.startswith("z(") or s == "z" or s.startswith("|z|"):
        return "zmod"
    if "time" in s:
        return "t"
    if "v/s" in s or "scan rate" in s or "scanrate" in s:
        return "rate"
    if s.startswith("scan"):
        return "scan"
    dc, ac = bool(re.search(r"\bdc\b", s)), bool(re.search(r"\bac\b", s))
    if "potential" in s:
        return "e_dc" if dc else "e_ac" if ac else "E"
    if "current" in s:
        return "i_dc" if dc else "i_ac" if ac else "I"
    return None


def _delimiter(line: str) -> str:
    return max(("\t", ";", ","), key=line.count)


def _is_header(parts: list[str]) -> bool:
    known = [_column(p) for p in parts]
    return sum(k is not None for k in known) >= 2 or (len(parts) >= 2 and parts[0].strip() == "ProcedureName")


def _number(x: str, comma: bool) -> float:
    x = x.strip()
    if comma:
        x = x.replace(",", ".")
    try:
        return float(x)
    except ValueError:
        return math.nan


@dataclass
class NovaFile:
    path: Path
    kind: str = "unknown"            # eis | cp | ca | ocp | cv | info | unknown
    blocks: list = field(default_factory=list)      # one DataFrame per header line
    notes: list = field(default_factory=list)
    modified: datetime | None = None                # file time, as this computer's local time
    columns: list = field(default_factory=list)     # the headings as NOVA wrote them
    info: dict = field(default_factory=dict)        # time.txt: procedure, date
    # filled in by the plan
    role: str = "ignore"
    loop: int = 0
    why: str = ""
    dc_mA: float | None = None       # impedance: DC current during the sweep
    dc_from: str = ""
    t_est: bool = False              # times were estimated, not measured

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def data(self) -> pd.DataFrame:
        return pd.concat(self.blocks, ignore_index=True) if self.blocks else pd.DataFrame()

    def _t(self):
        t = [b["t"].to_numpy(float) for b in self.blocks if "t" in b]
        t = np.concatenate(t) if t else np.array([])
        return t[np.isfinite(t)]

    @property
    def t0(self) -> float:
        t = self._t()
        return float(t.min()) if t.size else math.nan

    @property
    def t1(self) -> float:
        t = self._t()
        return float(t.max()) if t.size else math.nan


_DATA_ROW = re.compile(r"^\s*[-+]?[\d.]")


def read_file(path: Path) -> NovaFile:
    path = Path(path)
    nf = NovaFile(path=path, modified=datetime.fromtimestamp(path.stat().st_mtime))
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError as e:
        nf.notes.append(f"could not be read: {e}")
        return nf
    cols: list | None = None
    keys: list = []
    rows: list = []
    skipped = 0
    delim, comma = "\t", False

    def flush():
        if cols and rows:
            a = np.array(rows, dtype=float)
            use = [(i, k) for i, k in enumerate(keys) if k]
            seen, frame = set(), {}
            for i, k in use:                       # a second column of the same kind is left out
                if k not in seen:
                    seen.add(k)
                    frame[k] = a[:, i]
            nf.blocks.append(pd.DataFrame(frame))

    for line in lines:
        if not line.strip():
            continue
        row = cols is not None and _DATA_ROW.match(line) is not None
        d = delim if row else _delimiter(line)
        parts = line.split(d)
        if not row and _is_header(parts):
            flush()
            cols, rows, delim = parts, [], d
            keys = [_column(p) for p in parts]
            if not nf.columns:
                nf.columns = [p.strip() for p in parts]
            if parts[0].strip() == "ProcedureName":
                nf.kind = "info"
            comma = delim != ","
            continue
        if cols is None:
            if re.search(r"[A-Za-z]{4}", line):
                nf.notes.append(f"a line of text above the column names was skipped ({line.strip()[:40]})")
            continue
        if not row:
            parts = line.split(delim)
        if nf.kind == "info":
            nf.info = {c.strip(): p.strip() for c, p in zip(cols, parts)}
            continue
        if len(parts) != len(cols):
            skipped += 1
            continue
        rows.append([_number(p, comma and "," in p and "." not in p) for p in parts])
    flush()
    if skipped:
        nf.notes.append(f"{skipped} line(s) with a different number of columns were skipped")
    if nf.kind == "info":
        return nf
    d = nf.data
    has = lambda *k: all(c in d and np.isfinite(d[c]).any() for c in k)
    if d.empty:
        nf.kind = "unknown"
    elif has("f", "zre") and (has("mzim") or has("zim")):
        nf.kind = "eis"
        if "mzim" not in d:
            for b in nf.blocks:
                b["mzim"] = -b["zim"]
    elif "rate" in d or "scan" in d:
        nf.kind = "cv" if has("E", "I") else "unknown"
        if nf.kind == "cv":
            nf.blocks = [_tidy_cv(d, nf)]
    elif has("E", "I", "t"):
        nf.kind = "ca" if _potentiostatic(nf.blocks) else "cp"
    elif has("E", "t"):
        nf.kind = "ocp"
    return nf


def _potentiostatic(blocks: list) -> bool:
    """True when the potential is held and the current is free (a CA, not a CP)."""
    votes = []
    for b in blocks:
        e, i = b["E"].to_numpy(float), b["I"].to_numpy(float)
        if len(e) < 5:
            continue
        iqr = lambda x: float(np.subtract(*np.nanpercentile(x, [75, 25])))
        scale = max(abs(float(np.nanmedian(i))), 1e-9)
        votes.append(iqr(e) < 5e-4 and iqr(i) / scale > 0.05)
    return bool(votes) and sum(votes) > len(votes) / 2


def _tidy_cv(d: pd.DataFrame, nf: NovaFile) -> pd.DataFrame:
    """Scan rate filled down each block; the last NOVA column is the scan number
    or, in some blocks, a time on the procedure clock: told apart by size."""
    d = d.copy()
    d["rate"] = d["rate"].ffill() if "rate" in d else np.nan
    x = np.full(len(d), np.nan)
    for c in ("scan", "t"):
        if c in d:
            v = d[c].to_numpy(float)
            x = np.where(np.isfinite(x), x, v)
    whole = np.isfinite(x) & (np.abs(x - np.round(x)) < 1e-9) & (x >= 1) & (x <= 50)
    is_time = np.isfinite(x) & ~whole
    d["scan"] = np.where(whole, x, np.nan)
    d["t"] = np.where(is_time, x, np.nan)
    d["Ns"] = (d["rate"].ne(d["rate"].shift()) & d["rate"].notna()).cumsum().sub(1).clip(lower=0)
    if is_time.any() and not is_time.all():
        nf.notes.append("only some of its rows have a time")
    elif not is_time.any():
        nf.notes.append("has no time column")
    return d


# ─────────────────────────────────────────────────────────────────
#  Finding and reading the folder
# ─────────────────────────────────────────────────────────────────
def looks_like_nova(path: Path) -> bool:
    """A text file whose first lines hold NOVA column names."""
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            head = [next(fh, "") for _ in range(4)]
    except OSError:
        return False
    for line in head:
        if "WE(1)." in line or ("Frequency (Hz)" in line and "Z'" in line) or line.startswith("ProcedureName"):
            return True
    return False


def find_folder(experiment: Path, explicit: str | Path | None = None) -> Path | None:
    """The folder holding the NOVA text files of an experiment, if there is one."""
    if explicit:
        p = Path(explicit)
        return p if p.is_dir() else None
    experiment = Path(experiment)
    if not experiment.is_dir():
        return None
    cands = [experiment / n for n in FOLDER_NAMES] + [experiment]
    seen = set()
    for c in cands:
        if not c.is_dir() or c.resolve() in seen:
            continue
        seen.add(c.resolve())
        txt = sorted(c.glob("*.txt"))[:40]
        if sum(looks_like_nova(p) for p in txt) >= 1:
            return c
    return None


def default_options() -> dict:
    return {"start_time": None,
            "eis": {"amplitude_mA": None, "amplitude_mV": None, "dc_current_mA": None,
                    "integration_time_s": None, "integration_cycles": None, "note": ""},
            "roles": {}}


def load_options(experiment: Path) -> dict:
    """What was entered by hand for this experiment (nova.yaml), over the defaults."""
    import yaml
    out = default_options()
    p = Path(experiment) / OPTIONS_FILE
    if not p.is_file():
        return out
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return out
    if not isinstance(data, dict):
        return out
    if data.get("start_time"):
        out["start_time"] = str(data["start_time"]).strip()
    if isinstance(data.get("eis"), dict):
        for k in out["eis"]:
            v = data["eis"].get(k)
            if k == "note":
                out["eis"][k] = str(v or "")
            elif isinstance(v, (int, float)) and v == v:
                out["eis"][k] = float(v)
    if isinstance(data.get("roles"), dict):
        out["roles"] = {str(k): str(v) for k, v in data["roles"].items()
                        if str(v) in ROLES or str(v) == "ignore"}
    return out


def save_options(experiment: Path, options: dict) -> Path:
    """Write nova.yaml (only what was filled in; nothing filled in removes the file)."""
    import yaml
    clean: dict = {}
    if options.get("start_time"):
        clean["start_time"] = str(options["start_time"]).strip()
    eis = {k: v for k, v in (options.get("eis") or {}).items() if v not in (None, "")}
    if eis:
        clean["eis"] = eis
    roles = {k: v for k, v in (options.get("roles") or {}).items() if v}
    if roles:
        clean["roles"] = roles
    p = Path(experiment) / OPTIONS_FILE
    if not clean:
        if p.is_file():
            p.unlink()
        return p
    p.write_text("# NOVA data of this experiment: what the files do not say, entered in EDRA.\n"
                 "# start_time = start of the NOVA procedure clock, as YYYY-MM-DD HH:MM:SS.\n"
                 + yaml.safe_dump(clean, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def parse_time(text) -> datetime | None:
    """A start time typed by hand: date and time of day in the common spellings."""
    if isinstance(text, datetime):
        return text
    s = str(text or "").strip().replace("T", " ")
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _date_in_time_txt(info: dict, near: datetime | None) -> datetime | None:
    """The date NOVA wrote into time.txt. '9/06/2026' can be read two ways: the
    reading that matches the file time is taken, else day first."""
    raw = str(info.get("Date") or "").strip()
    m = re.match(r"^(\d{1,4})[/.\-](\d{1,2})[/.\-](\d{1,4})", raw)
    if not m:
        return None
    a, b, c = (int(x) for x in m.groups())
    cands = []
    for y, mo, d in ((c, b, a), (c, a, b), (a, b, c)):
        try:
            if y > 1900:
                cands.append(datetime(y, mo, d))
        except ValueError:
            pass
    if not cands:
        return None
    if near is not None:
        for x in cands:
            if x.date() == near.date():
                return x
    return cands[0]


@dataclass
class Conversion:
    folder: Path
    files: list = field(default_factory=list)          # every NovaFile read
    start: datetime | None = None                      # start of the procedure clock
    start_from: str = ""                               # how it was found (shown to the user)
    start_kind: str = "none"                           # entered | files | time_txt | date_only | none
    start_by_files: datetime | None = None
    start_spread_s: float | None = None
    procedure: str = ""
    date_in_file: datetime | None = None
    roles: dict = field(default_factory=dict)          # role -> [NovaFile, ...] in time order
    warnings: list = field(default_factory=list)       # need attention
    notes: list = field(default_factory=list)          # what was assumed or is not recorded
    outputs: list = field(default_factory=list)        # converted files written
    out_dir: Path | None = None
    options: dict = field(default_factory=default_options)
    scan_rates_mV_s: list = field(default_factory=list)
    hold_mA: float | None = None

    @property
    def n_loops(self) -> int:
        return len(self.roles.get("cp_loop", []))

    def table(self) -> pd.DataFrame:
        """One row per NOVA file, for the app."""
        rows = []
        key = lambda f: (f.t0 if np.isfinite(f.t0) else 1e99, f.name)
        for f in sorted(self.files, key=key):
            d = f.data
            if f.kind == "eis":
                det = f"{len(d)} frequencies, {_hz(d['f'].max())} to {_hz(d['f'].min())}"
                if f.dc_mA is not None:
                    det += f" · DC {f.dc_mA:.0f} mA ({f.dc_from})"
            elif f.kind in ("cp", "ca"):
                lv = [s["I_mA"] for s in current_steps(f)]
                det = (f"{lv[0]:.0f} mA" if len(lv) == 1 else
                       f"{len(lv)} steps: " + ", ".join(f"{x:.0f}" for x in lv) + " mA")
            elif f.kind == "ocp":
                det = f"{d['E'].iloc[0]:.3f} → {d['E'].iloc[-1]:.3f} V" if len(d) else ""
            elif f.kind == "cv":
                r = sorted({round(float(x) * 1000, 3) for x in d["rate"].dropna()})
                det = ", ".join(f"{x:g}" for x in r) + " mV/s" if r else "scan rate not given"
            elif f.kind == "info":
                det = ", ".join(f"{k}: {v}" for k, v in f.info.items())
            else:
                det = ""
            used = ROLE_LABELS.get(f.role, f.role)
            if f.role in LOOPED and f.loop:
                used += f" {f.loop}"
            rows.append({"File": f.name, "Contains": KIND_LABELS.get(f.kind, f.kind),
                         "From (h)": round(f.t0 / 3600, 3) if np.isfinite(f.t0) else None,
                         "To (h)": round(f.t1 / 3600, 3) if np.isfinite(f.t1) else None,
                         "Used as": used if f.kind not in ("info", "unknown") else "–",
                         "Details": det,
                         "Notes": "; ".join(([f.why] if f.why else []) + f.notes)})
        return pd.DataFrame(rows)


def _hz(f: float) -> str:
    return f"{f / 1000:g} kHz" if f >= 1000 else f"{f:g} Hz"


def current_steps(f: NovaFile) -> list[dict]:
    """Constant-current stretches of a CP file: {i0, i1 (rows of f.data), I_mA, t0, t1}."""
    out, base = [], 0
    for b in f.blocks:
        i = b["I"].to_numpy(float) * 1000.0
        t = b["t"].to_numpy(float)
        n = len(i)
        if n == 0:
            continue
        tol = max(0.02 * float(np.nanmax(np.abs(i))), 0.5)       # mA
        dt = float(np.nanmedian(np.diff(t))) if n > 1 else 0.0
        start = 0
        level = float(np.nanmedian(i[:min(n, 5)]))
        k = 1
        while k < n:
            if abs(i[k] - level) > tol and k + 2 < n and all(abs(i[k + j] - level) > tol for j in (1, 2)):
                out.append(dict(i0=base + start, i1=base + k - 1, t0=t[start], t1=t[k - 1], dt=dt,
                                I_mA=float(np.nanmedian(i[start:k]))))
                start, level = k, float(np.nanmedian(i[k:min(n, k + 5)]))
            k += 1
        out.append(dict(i0=base + start, i1=base + n - 1, t0=t[start], t1=t[n - 1], dt=dt,
                        I_mA=float(np.nanmedian(i[start:]))))
        base += n
    return out


def read_folder(folder: Path, options: dict | None = None) -> Conversion:
    """Read every NOVA file of the folder, find the start time and give each file its place."""
    folder = Path(folder)
    conv = Conversion(folder=folder, options=options or default_options())
    paths = [p for p in sorted(folder.glob("*.txt")) if p.is_file()]
    conv.files = [read_file(p) for p in paths]
    info = next((f for f in conv.files if f.kind == "info"), None)
    if info is not None:
        conv.procedure = str(info.info.get("ProcedureName") or "")
    data = [f for f in conv.files if f.kind in ("eis", "cp", "ca", "ocp", "cv")]
    if not data:
        raise NovaError(f"No NOVA measurement files were recognised in {folder}.")
    _start_time(conv, info)
    _estimate_times(conv)
    _plan(conv)
    _checks(conv)
    return conv


# ─────────────────────────────────────────────────────────────────
#  Start of the procedure clock
# ─────────────────────────────────────────────────────────────────
def _start_time(conv: Conversion, info: NovaFile | None) -> None:
    est = [f.modified - timedelta(seconds=f.t1) for f in conv.files
           if f.kind in ("cp", "ca", "ocp") and np.isfinite(f.t1) and f.modified]
    if len(est) >= 2:
        secs = np.array([(e - est[0]).total_seconds() for e in est])
        conv.start_spread_s = float(secs.max() - secs.min())
        if conv.start_spread_s <= MAX_START_SPREAD_S:
            conv.start_by_files = est[0] + timedelta(seconds=float(np.median(secs)))
    elif len(est) == 1:
        conv.start_spread_s = None
    conv.date_in_file = _date_in_time_txt(info.info, conv.start_by_files or info.modified) if info else None

    typed = conv.options.get("start_time")
    manual = parse_time(typed)
    if typed and manual is None:
        conv.warnings.append(
            f"NOVA start time: what was entered by hand (“{typed}”) could not be read and is not used. "
            f"Write it as YYYY-MM-DD HH:MM:SS, e.g. 2026-05-27 12:32:22.")
    fmt = "%Y-%m-%d %H:%M:%S"
    if manual is not None:
        conv.start, conv.start_kind = manual, "entered"
        conv.start_from = "entered by hand"
        if conv.start_by_files is not None:
            off = (manual - conv.start_by_files).total_seconds()
            if abs(off) > 120:
                conv.warnings.append(
                    f"NOVA start time: the time entered by hand ({manual:{fmt}}) is {_span(abs(off))} "
                    f"{'after' if off > 0 else 'before'} the start worked out from the file times "
                    f"({conv.start_by_files:{fmt}}). The entered time is used; check it against the GC.")
    elif conv.start_by_files is not None:
        conv.start, conv.start_kind = conv.start_by_files, "files"
        conv.start_from = (f"the times at which {len(est)} files were last modified "
                           f"(they agree within {conv.start_spread_s:.0f} s)")
    elif info is not None and info.modified and (
            conv.date_in_file is None or conv.date_in_file.date() == info.modified.date()):
        conv.start, conv.start_kind = info.modified, "time_txt"
        conv.start_from = "the time at which time.txt was last modified"
        conv.warnings.append(
            "NOVA start time: the times of the data files do not agree with each other"
            + (f" (they differ by {_span(conv.start_spread_s)})" if conv.start_spread_s else "")
            + f", so the time of time.txt is used ({info.modified:{fmt}}). It is right only if time.txt "
              f"still carries its original time. Check it, or enter the exact start time under NOVA data.")
    elif conv.date_in_file is not None:
        conv.start, conv.start_kind = conv.date_in_file, "date_only"
        conv.start_from = "the date written in time.txt; the time of day is not known"
        conv.warnings.append(
            f"NOVA start time: only the date ({conv.date_in_file:%Y-%m-%d}) is known. The files have lost "
            f"their original times (copied or downloaded in a way that resets them), so the GC cannot be "
            f"lined up with the current: enter the exact start time under NOVA data before trusting any "
            f"Faradaic efficiency.")
    else:
        conv.start, conv.start_kind = datetime(2000, 1, 1), "none"
        conv.start_from = "not known"
        conv.warnings.append(
            "NOVA start time: not known. The files carry no usable time and there is no time.txt, so the "
            "GC cannot be lined up with the current. Enter the exact start time under NOVA data.")
    if (conv.start_kind in ("files", "time_txt") and conv.date_in_file is not None
            and abs((conv.start.date() - conv.date_in_file.date()).days) >= 1):
        conv.warnings.append(
            f"NOVA start time: the file times give {conv.start:%Y-%m-%d}, but time.txt says the "
            f"procedure ran on {conv.date_in_file:%Y-%m-%d}. If the files were copied on a computer in "
            f"another time zone, enter the exact start time under NOVA data.")


def _span(seconds: float) -> str:
    s = abs(float(seconds))
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h"


# ─────────────────────────────────────────────────────────────────
#  Times of CV points NOVA did not record
# ─────────────────────────────────────────────────────────────────
def _estimate_times(conv: Conversion) -> None:
    """A CV file has a time for some rows or for none. The missing ones are
    worked out from the scan rate (time between points = potential step / scan
    rate), counting on from the last recorded time, or back from the time the
    file was written."""
    trusted = conv.start_kind in ("entered", "files") and conv.start_by_files is not None
    for f in conv.files:
        if f.kind != "cv":
            continue
        d = f.blocks[0]
        t = d["t"].to_numpy(float)
        if np.isfinite(t).all():
            continue
        e, v = d["E"].to_numpy(float), d["rate"].to_numpy(float)
        step = np.abs(np.diff(e, prepend=e[0])) / np.where(np.isfinite(v) & (v > 0), v, np.nan)
        step = np.where(np.isfinite(step), step, 0.1)
        step[0] = 0.0
        new_block = np.r_[False, np.diff(d["Ns"].to_numpy(float)) != 0]
        step[new_block] = 0.0
        out = t.copy()
        known = np.where(np.isfinite(t))[0]
        if known.size:
            last = known[-1]
            for i in range(last + 1, len(out)):
                out[i] = out[i - 1] + step[i]
            for i in range(known[0] - 1, -1, -1):
                out[i] = out[i + 1] - step[i + 1]
            # gaps inside the recorded stretch
            bad = ~np.isfinite(out)
            if bad.any():
                out = pd.Series(out).interpolate(limit_direction="both").to_numpy()
        elif trusted and f.modified is not None:
            end = (f.modified - conv.start_by_files).total_seconds()
            out = end - (step.sum() - np.cumsum(step))
        else:
            continue                       # placed by the plan, from its neighbours
        d["t"] = out
        f.t_est = True


# ─────────────────────────────────────────────────────────────────
#  Which file is which part of the procedure
# ─────────────────────────────────────────────────────────────────
def _plan(conv: Conversion) -> None:
    files = [f for f in conv.files if f.kind in ("eis", "cp", "ocp", "cv")]
    timed = sorted([f for f in files if np.isfinite(f.t0)], key=lambda f: (f.t0, f.name))
    cps = [f for f in timed if f.kind == "cp"]
    for f in conv.files:
        if f.kind == "ca":
            f.why = "a constant-potential step: half-cell NOVA procedures are not read yet"
        elif f.kind == "unknown":
            f.why = "its columns were not recognised"
        elif f.kind in ("eis", "cp", "ocp") and not np.isfinite(f.t0):
            f.why = "has no Time (s) column, so its place in the procedure is not known"

    # the ramp: the first current file with more than one current level
    steps = {f.name: current_steps(f) for f in cps}
    live = lambda f: [s for s in steps[f.name] if abs(s["I_mA"]) > 0.5]
    ramp = next((f for f in cps if len(live(f)) > 1), None)
    holds = [f for f in cps if f is not ramp and (ramp is None or f.t0 >= ramp.t1) and live(f)]
    before_ramp = [f for f in cps if f is not ramp and f not in holds]
    for f in before_ramp:
        f.why = "a current step before the ramp or without current: not used"
    roles: dict = {r: [] for r in ROLES}
    if ramp is not None:
        roles["cp_ramp"] = [ramp]
    roles["cp_loop"] = holds
    if holds:
        conv.hold_mA = float(np.median([np.median([s["I_mA"] for s in live(f)]) for f in holds]))

    first_current = min([f.t0 for f in cps if f is ramp or f in holds], default=math.inf)
    ramp_end = ramp.t1 if ramp is not None else first_current
    hold_start = [f.t0 for f in holds]
    last_hold_end = holds[-1].t1 if holds else ramp_end

    def loop_of(t: float) -> int:
        """1-based hold whose interval [start, next start) contains t; 0 = before the first hold."""
        k = 0
        for i, s in enumerate(hold_start):
            if t >= s:
                k = i + 1
        return k

    rest = [f for f in timed if f.kind != "cp"]
    # the open-circuit step right before a hold belongs to that hold
    for f in [x for x in rest if x.kind == "ocp"]:
        nxt = next((i + 1 for i, s in enumerate(hold_start) if 0 <= s - f.t1 <= 60), 0)
        if nxt:
            f.role, f.loop = "ocv_loop", nxt
        elif f.t1 <= first_current:
            f.role = "ocv_initial"
        elif holds and f.t0 >= last_hold_end:
            f.role = "ocv_final"
        elif not holds and f.t0 >= ramp_end:
            f.role = "ocv_final"
        else:
            f.why = "an open-circuit step in the middle of the procedure: not used"
    final_ocv = next((f for f in rest if f.role == "ocv_final"), None)

    for f in [x for x in rest if x.kind in ("eis", "cv")]:
        e = f.kind == "eis"
        if f.t0 < first_current:
            f.role = "peis_initial" if e else "cva_initial"
        elif not holds or f.t0 < hold_start[0]:
            f.role = "geis_postramp" if e else "cva_postramp"
        else:
            k = loop_of(f.t0)
            after_final = final_ocv is not None and f.t0 >= final_ocv.t0 and k == len(holds)
            if after_final:
                f.role = "peis_final" if e else "ignore"
                if not e:
                    f.why = "a CV after the last open-circuit step: not used"
            else:
                f.role, f.loop = ("geis_loop" if e else "cva_loop"), k

    # No hold at all (an experiment of only CVs, only sweeps, only open-circuit
    # steps, or a mix without a hold): several files of one kind that would
    # compete for the same single place are a series, numbered in time order.
    if not holds:
        for kind, single, series in (("eis", ("peis_initial", "geis_postramp", "peis_final"), "geis_loop"),
                                     ("cv", ("cva_initial", "cva_postramp"), "cva_loop"),
                                     ("ocp", ("ocv_initial", "ocv_final"), "ocv_loop")):
            for role in single:
                same = sorted([f for f in rest if f.kind == kind and f.role == role], key=lambda f: f.t0)
                if len(same) > 1:
                    taken = max([f.loop for f in rest if f.role == series], default=0)
                    for k, f in enumerate(same, start=taken + 1):
                        f.role, f.loop = series, k
                        f.why = "one of a series without a hold between them: numbered in time order"

    # CV files with no time at all: by their name, between their neighbours
    for f in [x for x in files if x.kind == "cv" and not np.isfinite(x.t0)]:
        n = f.name.lower()
        if re.search(r"prelim|initial|pre[-_ ]|before|^pre", n):
            f.role = "cva_initial"
        elif re.search(r"ramp|post", n):
            f.role = "cva_postramp"
        else:
            f.role, f.why = "ignore", ("has no time and its place in the procedure cannot be told "
                                       "from its name: choose what it is under NOVA data")
            continue
        f.why = "placed by its name: the file has no time, and the file times cannot be used"

    # choices made by hand
    for name, role in (conv.options.get("roles") or {}).items():
        f = next((x for x in files if x.name == name), None)
        if f is None:
            continue
        want = KIND_OF_ROLE.get(ROLES[role][1]) if role in ROLES else None
        if role != "ignore" and want != f.kind:
            conv.warnings.append(
                f"NOVA: {name} holds {KIND_LABELS.get(f.kind, f.kind).lower()} data and cannot be used as "
                f"“{ROLE_LABELS[role]}”; the choice made by hand is not applied.")
            continue
        if role == f.role:
            continue
        f.role, f.why = role, "chosen by hand"
        f.loop = loop_of(f.t0) if role in LOOPED and np.isfinite(f.t0) else 0

    # one file per place: the first is kept, later ones are set aside
    for f in sorted(files, key=lambda x: (x.t0 if np.isfinite(x.t0) else 1e99, x.name)):
        if f.kind == "cp":
            continue
        if f.role in LOOPED:
            taken = [g for g in roles[f.role] if g.loop == f.loop]
            if taken:
                f.why = (f"a second {KIND_LABELS[f.kind].lower()} after hold {f.loop} "
                         f"({taken[0].name} is used): not used")
                f.role = "ignore"
                continue
            roles[f.role].append(f)
        elif f.role in ROLES:
            if roles[f.role]:
                keep_last = f.role in ("peis_final", "ocv_final")
                old = roles[f.role][0]
                loser = old if keep_last else f
                loser.why = (f"another file ({(f if keep_last else old).name}) is used as "
                             f"“{ROLE_LABELS[f.role]}”: not used")
                loser.role = "ignore"
                if keep_last:
                    roles[f.role] = [f]
                continue
            roles[f.role].append(f)
    for i, f in enumerate(holds):
        f.role, f.loop = "cp_loop", i + 1
    if ramp is not None:
        ramp.role = "cp_ramp"
    conv.roles = {r: v for r, v in roles.items() if v}

    # CV files without a time: give them one, right before what follows them
    order = sorted([f for f in files if np.isfinite(f.t0)], key=lambda f: f.t0)
    for f in [x for x in files if x.kind == "cv" and not np.isfinite(x.t0) and x.role in ROLES]:
        nxt = (first_current if f.role == "cva_initial" else
               (hold_start[0] if holds else (order[-1].t1 + 600 if order else 600)))
        ocv = next((g for g in order if g.kind == "ocp" and g.t0 < nxt and g.role in ("ocv_initial", "ocv_loop")
                    and (f.role == "cva_initial" or g.t0 >= ramp_end)), None)
        if ocv is not None:
            nxt = ocv.t0
        d = f.blocks[0]
        e, v = d["E"].to_numpy(float), d["rate"].to_numpy(float)
        step = np.abs(np.diff(e, prepend=e[0])) / np.where(np.isfinite(v) & (v > 0), v, np.nan)
        step = np.where(np.isfinite(step), step, 0.1)
        step[0] = 0.0
        if not math.isfinite(nxt):
            nxt = step.sum() + 2.0
        d["t"] = (nxt - 1.0) - (step.sum() - np.cumsum(step))
        f.t_est = True

    # DC current of each impedance sweep
    typed = (conv.options.get("eis") or {}).get("dc_current_mA")
    marks = sorted([(s["t1"], s["I_mA"]) for f in cps for s in steps[f.name]]
                   + [(f.t1, 0.0) for f in timed if f.kind == "ocp"])
    for f in [x for x in files if x.kind == "eis"]:
        d = f.data
        if "i_dc" in d and np.isfinite(d["i_dc"]).any():
            f.dc_mA, f.dc_from = float(np.nanmedian(d["i_dc"]) * 1000), "recorded by NOVA"
            continue
        prev = [m for m in marks if m[0] <= f.t0 + 1]
        if prev and f.t0 - prev[-1][0] <= LOAD_GAP_S and abs(prev[-1][1]) > 0.5:
            f.dc_mA, f.dc_from = prev[-1][1], "the current step before it"
        else:
            f.dc_mA, f.dc_from = 0.0, "no current step right before it"
        if typed is not None and f.role in ("geis_loop", "geis_postramp") and abs(f.dc_mA) > 0.5:
            f.dc_mA, f.dc_from = float(typed), "entered by hand"


# ─────────────────────────────────────────────────────────────────
#  What is missing, said plainly
# ─────────────────────────────────────────────────────────────────
def _checks(conv: Conversion) -> None:
    W, N = conv.warnings.append, conv.notes.append
    roles = conv.roles
    if not roles.get("cp_loop") and not roles.get("cp_ramp"):
        N("There is no constant-current step in these files (a file with potential, current and time at "
          "a steady current), so no Faradaic efficiency can be calculated. What is there is analysed "
          "as a series in the order it was measured.")
    n = conv.n_loops
    for r, what in (("geis_loop", "impedance sweep"), ("cva_loop", "CV"), ("ocv_loop", "open-circuit step")):
        got = {f.loop for f in roles.get(r, [])}
        if n and got and len(got) != n:
            miss = sorted(set(range(1, n + 1)) - got)
            W(f"NOVA: {n} hold(s) but {len(got)} {what}(s) between them; none was found for hold "
              f"{', '.join(map(str, miss[:8]))}{'…' if len(miss) > 8 else ''}. The {what}s are numbered in "
              f"the order they were measured, so from there on their loop number is one lower than "
              f"the hold they follow.")
    ign = [f for f in conv.files if f.kind in ("eis", "cv", "ocp", "cp") and f.role == "ignore"]
    if ign:
        W("NOVA: " + f"{len(ign)} file(s) are not used: "
          + "; ".join(f"{f.name} ({f.why or 'no place in the procedure'})" for f in ign[:6])
          + ("…" if len(ign) > 6 else "") + ". Choose what each is under NOVA data if that is wrong.")
    bad = [f for f in conv.files if f.kind in ("unknown", "ca")]
    if bad:
        W("NOVA: " + f"{len(bad)} file(s) could not be used: "
          + "; ".join(f"{f.name} ({f.why})" for f in bad[:6]) + ("…" if len(bad) > 6 else "") + ".")

    eis = [f for f in conv.files if f.kind == "eis" and f.role in ROLES]
    opt = conv.options.get("eis") or {}
    if eis:
        cols = set().union(*[set(f.data.columns) for f in eis])
        if not {"e_dc", "i_dc"} <= cols:
            N("NOVA does not export the DC voltage and current at each frequency of an impedance sweep. "
              "The check for drift during a sweep is therefore not available, and the DC current of each "
              "sweep is taken from the current step that ends just before it.")
        loaded = [f for f in eis if abs(f.dc_mA or 0) > 0.5]
        if opt.get("amplitude_mA") is None and opt.get("amplitude_mV") is None and "i_ac" not in cols:
            W("NOVA: the amplitude of the impedance sweeps is not in the files. Enter it under NOVA data "
              "so that it is kept with the results (the calculation does not need it).")
        if loaded:
            N(f"{len(loaded)} of {len(eis)} impedance sweeps start within {LOAD_GAP_S:.0f} s of a current "
              f"step and are taken to be measured at that current; the others at zero current.")
    cvs = [f for f in conv.files if f.kind == "cv" and f.role in ROLES]
    if any(f.t_est for f in cvs):
        N("NOVA records no time for most CV points. Their times are worked out from the scan rate and "
          "are used only to place each CV on the time axis.")
    rates = []
    for f in roles.get("cva_loop", []) or cvs:
        r = [round(float(x) * 1000, 3) for x in pd.unique(f.data["rate"].dropna())]
        if len(r) > len(rates):
            rates = r
    conv.scan_rates_mV_s = rates
    if conv.start_kind == "files":
        N(f"Start of the procedure clock: {conv.start:%Y-%m-%d %H:%M:%S}, from {conv.start_from}. "
          f"These are times of this computer's clock; they are right when the files still carry the "
          f"time at which NOVA wrote them.")


# ─────────────────────────────────────────────────────────────────
#  Writing EC-Lab-style files
# ─────────────────────────────────────────────────────────────────
def _stamp(t: datetime) -> str:
    return t.strftime("%m/%d/%Y %H:%M:%S.") + f"{t.microsecond // 1000:03d}"


def _hms(seconds: float) -> str:
    s = max(0.0, float(seconds))
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:.4f}"


def _frame(f: NovaFile, tech: str) -> pd.DataFrame:
    """One NOVA file as a table with EC-Lab column names."""
    d = f.data
    if tech in ("PEIS", "GEIS"):
        d = d.sort_values("t", kind="stable") if d["t"].notna().all() else d
        zre, mzim = d["zre"].to_numpy(float), d["mzim"].to_numpy(float)
        out = pd.DataFrame({"freq/Hz": d["f"].to_numpy(float), "Re(Z)/Ohm": zre, "-Im(Z)/Ohm": mzim,
                            "|Z|/Ohm": np.hypot(zre, mzim),
                            "Phase(Z)/deg": np.degrees(np.arctan2(-mzim, zre)),
                            "time/s": d["t"].to_numpy(float)})
        if "e_dc" in d and np.isfinite(d["e_dc"]).any():
            out["<Ewe>/V"] = d["e_dc"].to_numpy(float)
        out["<I>/mA"] = (d["i_dc"].to_numpy(float) * 1000 if "i_dc" in d and np.isfinite(d["i_dc"]).any()
                         else float(f.dc_mA or 0.0))
        out["cycle number"] = 1.0
        return out
    if tech == "CP":
        rows = []
        for ns, s in enumerate(current_steps(f)):
            b = d.iloc[s["i0"]:s["i1"] + 1]
            e, i = b["E"].to_numpy(float), b["I"].to_numpy(float) * 1000
            rows.append(pd.DataFrame({"mode": 1, "ox/red": int(s["I_mA"] > 0), "error": 0, "Ns": ns,
                                      "time/s": b["t"].to_numpy(float), "control/mA": s["I_mA"],
                                      "Ewe/V": e, "<Ewe/V>": e, "I/mA": i, "<I>/mA": i,
                                      "cycle number": 0.0}))
        return pd.concat(rows, ignore_index=True)
    if tech == "OCV":
        e = d["E"].to_numpy(float)
        return pd.DataFrame({"mode": 3, "error": 0, "time/s": d["t"].to_numpy(float),
                             "Ewe/V": e, "<Ewe/V>": e})
    if tech == "CVA":
        e = d["E"].to_numpy(float)
        up = np.r_[np.diff(e) > 0, False]
        if len(up) > 1:
            up[-1] = up[-2]
        cyc = d["scan"].ffill().bfill().fillna(1.0).to_numpy(float) if "scan" in d else np.ones(len(d))
        return pd.DataFrame({"mode": 2, "ox/red": up.astype(int), "error": 0,
                             "time/s": d["t"].to_numpy(float), "control/V": e, "Ewe/V": e,
                             "<I>/mA": d["I"].to_numpy(float) * 1000, "cycle number": cyc,
                             "Ns": d["Ns"].to_numpy(float).astype(int)})
    raise NovaError(f"unknown technique {tech}")


def _write_mpt(path: Path, tech: str, parts: list, conv: Conversion, extra: list[str]) -> None:
    """parts = [(NovaFile, DataFrame)], one per loop, already in time order."""
    frames = [p[1] for p in parts]
    table = pd.concat(frames, ignore_index=True)
    t0 = float(np.nanmin(table["time/s"])) if len(table) else 0.0
    head = ["EC-Lab ASCII FILE", "Nb header lines : {NB}", "", TITLES[tech], "",
            "Converted by EDRA from Metrohm Autolab NOVA text files. EC-Lab did not write this file.",
            "NOVA file(s) : " + ", ".join(p[0].name for p in parts),
            f"Acquisition started on : {_stamp(conv.start)}",
            f"Technique started on : {_stamp(conv.start + timedelta(seconds=t0))}",
            f"Start of the NOVA clock taken from : {conv.start_from}",
            *extra,
            f"Number of loops : {len(parts)}"]
    at = 0
    for k, fr in enumerate(frames):
        head.append(f"Loop {k} from point number {at} to {at + len(fr) - 1}")
        at += len(fr)
    head.append("")
    nb = len(head) + 1
    head[1] = f"Nb header lines : {nb}"
    for c in ("mode", "ox/red", "error", "Ns"):
        if c in table:
            table[c] = table[c].astype(int)
    if not np.isfinite(table["time/s"].to_numpy(float)).all():
        raise NovaError(f"{', '.join(p[0].name for p in parts)}: some points have no time")
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="latin1", errors="replace", newline="\n") as fh:
        fh.write("\n".join(head) + "\n")
        table.to_csv(fh, sep="\t", index=False, float_format="%.9E", lineterminator="\n")
    tmp.replace(path)


def signature(folder: Path, options: dict, prefix: str) -> str:
    """Changes when a NOVA file, what was entered by hand, or this code changes."""
    h = hashlib.sha256(f"v{VERSION}|{prefix}|".encode())
    for p in sorted(Path(folder).glob("*.txt")):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{st.st_mtime_ns}|".encode())
    h.update(json.dumps(options, sort_keys=True, default=str).encode())
    return h.hexdigest()


def convert(folder: Path, options: dict | None = None, name: str | None = None,
            out_dir: Path | None = None) -> Conversion:
    """Read the NOVA folder and write the EC-Lab-style files (into
    `folder/.converted_for_analysis` unless told otherwise). Files that are
    already there for the same input are left alone."""
    folder = Path(folder)
    options = options or default_options()
    conv = read_folder(folder, options)
    prefix = re.sub(r"[^A-Za-z0-9.-]+", "-", name or folder.parent.name or "nova").strip("-") or "nova"
    out = Path(out_dir) if out_dir else folder / OUT_DIR
    conv.out_dir = out
    sig = signature(folder, options, prefix)
    state = out / STATE_FILE
    want = {r: out / f"{prefix}_{ROLES[r][0]:02d}_{ROLES[r][1]}_NOVA.mpt" for r in conv.roles}
    try:
        old = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {}
    except (OSError, ValueError):
        old = {}
    if old.get("signature") == sig and all(p.is_file() for p in want.values()):
        conv.outputs = [want[r] for r in ROLES if r in want]
        return conv

    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.mpt"):
        stale.unlink()
    for role in ROLES:
        if role not in conv.roles:
            continue
        tech = ROLES[role][1]
        files = sorted(conv.roles[role], key=lambda f: (f.loop, f.t0 if np.isfinite(f.t0) else 0.0))
        parts = [(f, _frame(f, tech)) for f in files]
        if role in LOOPED and tech != "CVA":       # a CV keeps its scan number there
            for f, fr in parts:
                fr["cycle number"] = float(f.loop)
        extra: list[str] = []
        if role == "cp_ramp":
            st = [s for s in current_steps(files[0])]
            col = lambda v: "".join(f"{x:<20}" for x in v)
            extra = ["Ns                  " + col(range(len(st))),
                     "Is                  " + col(f"{s['I_mA']:.3f}" for s in st),
                     "unit Is             " + col("mA" for _ in st),
                     "ts                  " + col(_hms(round(s["t1"] - s["t0"] + s["dt"])) for s in st)]
        if tech == "CVA":
            # the scan rates, in the order of Ns, as EC-Lab writes them: the analysis
            # reads them from the file, so the option SCAN_RATES is not needed
            lists = [[round(float(x) * 1000, 3) for x in pd.unique(f.data["rate"].dropna())]
                     if "rate" in f.data else [] for f in files]
            if lists[0] and all(r == lists[0] for r in lists):
                col = lambda v: "".join(f"{x:<20}" for x in v)
                extra = ["Ns                  " + col(range(len(lists[0]))),
                         "dE/dt               " + col(f"{r:.3f}" for r in lists[0]),
                         "dE/dt unit          " + col("mV/s" for _ in lists[0])]
        if tech in ("PEIS", "GEIS"):
            eis = conv.options.get("eis") or {}
            extra = [f"DC current during the sweep (mA) : "
                     + ", ".join(f"{f.dc_mA:.3f} ({f.dc_from})" for f in files[:3])
                     + (" ..." if len(files) > 3 else ""),
                     "Sweep settings entered by hand : " + (
                         ", ".join(f"{k} = {v}" for k, v in eis.items() if v not in (None, ""))
                         or "none (NOVA does not export them)")]
        _write_mpt(want[role], tech, parts, conv, extra)
    conv.outputs = [want[r] for r in ROLES if r in want]
    state.write_text(json.dumps({
        "signature": sig, "version": VERSION, "written": datetime.now().isoformat(timespec="seconds"),
        "start": conv.start.isoformat(sep=" "), "start_from": conv.start_from,
        "files": {f.name: {"kind": f.kind, "role": f.role, "loop": f.loop} for f in conv.files},
    }, indent=1), encoding="utf-8")
    return conv
