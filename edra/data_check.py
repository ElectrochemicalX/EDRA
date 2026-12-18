"""Find an experiment's data files and check they line up in time.

Before a run this answers: which file was found for each instrument, what
time span does each cover, and are there GC injections with no EC-Lab or
outlet-flow data underneath them? A missing .mpt file shows up as a gap.

Potentiostat data comes either as EC-Lab .mpt files or as the text files of a
Metrohm NOVA procedure; the latter are converted to the .mpt layout here
(engine/nova_import.py), so everything after this point reads one format.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath

import pandas as pd

from .config import PROJECT_ROOT, resolve_file, resolve_path

ENGINE = PROJECT_ROOT / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import file_finder  # noqa: E402  (engine module: the names the app and the engine both look for)

LABELS = {"adm": "Outlet flow (ADM)", "mfc": "Mass flow controller (MFC)",
          "cond": "Conductivity", "ph": "pH", "gc": "GC", "ec": "EC-Lab"}
SETTING_FOR = {"adm": "ADM_FILE", "mfc": "MFC_FILE", "cond": "COND_FILE",
               "ph": "PH_FILE", "gc": "GC_FILE"}

EC_GAP_MIN = 30.0  # a pause between EC-Lab files longer than this is reported

# What the check reads besides the file locations. The app hands these over as
# well (ui/common.files_json), so that the check answers for the settings in
# force: the catalyst that is set, the cell that is set, the GC calibration.
ALSO_READ = ("CATALYST", "CELL", "DLC_SCAN_RATES", "GC_CALIBRATION", "GC_SLOPE_CO", "GC_SLOPE_H2",
             "GC_SLOPE_CH4", "GC_SLOPE_C2H4", "GC_SLOPE_IS_PERCENT", "OUTLET_FLOW_SINGLE_SCCM",
             "ELECTRODE_AREA_CM2", "HALFCELL_AREA_CM2", "SCAN_RATES")
SINGLE_FLOW_FILE = "outlet_flow_single_value.csv"   # written into the run folder when that value is used


@dataclass
class Source:
    key: str
    label: str
    path: Path | None = None
    files: list[Path] = field(default_factory=list)
    start: datetime | None = None
    end: datetime | None = None
    n: int | None = None           # records / injections / files
    note: str = ""
    error: str = ""
    candidates: list[Path] = field(default_factory=list)   # every file whose name fits this instrument
    chosen: bool = False            # the file was named in the settings, not found by its name
    times: list[datetime] = field(default_factory=list)    # GC only: when each injection was made


@dataclass
class DataReport:
    folder: Path
    sources: dict[str, Source]
    gc_mode: str = "none"           # "table", "raw", or "none"
    procedure: str = ""             # the cell, in a word or two ("half-cell" / "full cell", "... (set in Settings)")
    proc: dict | None = None        # the electrochemical procedure read from the files (ec_procedure.Procedure.to_dict)
    ec_files: list = field(default_factory=list)   # the potentiostat text files the procedure was read from
    gc_raw_dir: Path | None = None
    nova: dict | None = None        # set when the potentiostat data are NOVA text files
    single_flow: float | None = None   # no outlet-flow file: the one value (sccm) used for the whole run
    ec_spans: list[tuple[str, datetime, datetime]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        rows = []
        for s in self.sources.values():
            name = (s.path.name if s.path else
                    f"no file: {self.single_flow:g} sccm for the whole run" if s.key == "adm" and self.single_flow else
                    f"{self.nova['n_files']} text file(s)" if self.nova and s.key == "ec" and s.files else
                    f"{len(s.files)} file(s)" if s.files else "not found")
            rows.append({
                "Instrument": s.label, "File": name,
                "From": s.start.strftime("%Y-%m-%d %H:%M") if s.start else "",
                "To": s.end.strftime("%Y-%m-%d %H:%M") if s.end else "",
                "Records": s.n if s.n is not None else "",
                "Notes": s.error or "; ".join(x for x in (s.note, "chosen by hand" if s.chosen else "") if x),
            })
        return pd.DataFrame(rows)


UNZIP_DIR = ".unzipped"


def unzip_mpt(ec_dir: Path, present: set[str]) -> tuple[list[Path], list[str]]:
    """Take the .mpt files out of any zip in `ec_dir` (GitHub's website limits
    uploads to 25 MB, so long EC-Lab files arrive zipped). They go into
    `ec_dir/.unzipped/`; the zip is left as it is, and a file already present
    as a plain .mpt is not taken again. Only the file name inside the zip is
    used, so an archive cannot write outside that folder."""
    out, got, warnings = ec_dir / UNZIP_DIR, [], []
    for zp in sorted(ec_dir.glob("*.zip")):
        try:
            z = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            warnings.append(f"{zp.name} is not a readable zip file and was skipped.")
            continue
        with z:
            for info in z.infolist():
                name = PurePosixPath(info.filename.replace("\\", "/")).name
                if info.is_dir() or not name.lower().endswith(".mpt") or name in present:
                    continue
                dest = out / name
                if not (dest.is_file() and dest.stat().st_size == info.file_size):
                    out.mkdir(exist_ok=True)
                    tmp = dest.with_name(name + ".part")
                    with z.open(info) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    tmp.replace(dest)
                present.add(name)
                got.append(dest)
    return got, warnings


def choosable(folder: Path, key: str) -> list[str]:
    """Names of the files in the experiment folder that can be chosen by hand
    for instrument `key`, the likely ones first."""
    return file_finder.choosable(folder, key)


# ─────────────────────────────────────────────────────────────────
#  Time span of each kind of file
# ─────────────────────────────────────────────────────────────────
def mpt_span(path: Path) -> tuple[datetime, datetime]:
    """(first, last) timestamps of an EC-Lab .mpt, reading only the
    header and the last line (hold files can be hundreds of MB)."""
    import edra_analysis as ca
    start = ca.mpt_start_time(str(path))
    with open(path, "r", encoding="latin1") as fh:
        nb = None
        for i, line in enumerate(fh):
            if line.startswith("Nb header lines"):
                nb = int(line.split(":")[1])
            if nb is not None and i == nb - 1:
                cols = line.rstrip("\n").split("\t")
                first = fh.readline()
                break
        else:
            raise ValueError("no data header found")
    ti = cols.index("time/s")
    size = path.stat().st_size
    with open(path, "rb") as fh:
        fh.seek(max(0, size - 65536))
        tail = [ln for ln in fh.read().decode("latin1").splitlines() if ln.strip()]
    last = tail[-1]
    t0 = float(first.split("\t")[ti])
    t1 = float(last.split("\t")[ti])
    return start + timedelta(seconds=t0), start + timedelta(seconds=t1)


def _span_df(df: pd.DataFrame, col: str) -> tuple[datetime, datetime, int]:
    t = pd.to_datetime(df[col], errors="coerce").dropna()
    return t.min().to_pydatetime(), t.max().to_pydatetime(), int(len(t))


def gc_acquired(path: Path) -> datetime | None:
    """When a raw Shimadzu export was acquired. The line is near the top of the
    file, so only the start is read (a file is several hundred kB); None if the
    file does not say."""
    import parse_shimadzu_gc_to_import_spyder_peak_fallback as gcp
    try:
        with open(path, "rb") as fh:
            head = fh.read(8192)
        text = head.decode("utf-16" if head[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("Acquired\t"):
                return gcp.parse_datetime(line.split("\t", 1)[1])
        return gcp.parse_gc_file(path).get("Acquired_dt")     # an unusual layout: read it all
    except Exception:
        return None


def _gc_raw_times(files: list[Path]) -> list[tuple[datetime, Path]]:
    """(time, file) of every raw GC file that says when it was acquired, in
    the order of the injections. The names are not used for the order: a GC
    sequence that was stopped and started again gives a second series of
    names, which does not sort after the first."""
    got = [(gc_acquired(f), f) for f in files]
    return sorted(((t, f) for t, f in got if t), key=lambda x: x[0])


# ─────────────────────────────────────────────────────────────────
#  Main entry
# ─────────────────────────────────────────────────────────────────
def inspect(values: dict) -> DataReport:
    """Locate every input for the settings in `values` and check coverage."""
    import edra_analysis as ca

    folder = resolve_path(values.get("EXPERIMENT_FOLDER") or ".")
    rep = DataReport(folder=folder, sources={})
    if not folder.is_dir():
        rep.errors.append(f"Experiment folder not found: {folder}")
        return rep

    for key in ("adm", "mfc", "cond", "ph", "gc"):
        explicit = values.get(SETTING_FOR[key])
        found = [Path(p) for p in file_finder.candidates(folder, key)]
        path = resolve_file(explicit, folder) if explicit else (found[0] if found else None)
        rep.sources[key] = Source(key, LABELS[key], path=path, candidates=found, chosen=bool(explicit))

    # no outlet-flow file, but one value entered for the whole run
    one = values.get("OUTLET_FLOW_SINGLE_SCCM")
    if not rep.sources["adm"].path and isinstance(one, (int, float)) and not isinstance(one, bool) and one > 0:
        rep.single_flow = float(one)
        rep.sources["adm"].note = "entered by hand (Settings → 3), not measured"

    # GC: a parsed table, or raw Shimadzu .txt exports to parse at run time
    gc = rep.sources["gc"]
    raw_dir = folder / "GC"
    raw = sorted(raw_dir.glob("*.txt")) if raw_dir.is_dir() else []
    if values.get("GC_FILE"):
        rep.gc_mode = "table"
    elif raw and gc.path:
        n_tab = len(pd.read_csv(gc.path, usecols=["Acquired_dt"]))
        if n_tab > len(raw):
            rep.gc_mode = "table"
            rep.warnings.append(
                f"GC: the parsed table {gc.path.name} has {n_tab} injections but the "
                f"GC folder holds only {len(raw)} raw .txt file(s), so the table is "
                f"used. Add all raw files to re-parse them instead.")
        else:
            rep.gc_mode, gc.path, gc.files = "raw", None, raw
    elif raw:
        rep.gc_mode, gc.files = "raw", raw
    elif gc.path:
        rep.gc_mode = "table"
    rep.gc_raw_dir = raw_dir if rep.gc_mode == "raw" else None

    # EC-Lab
    ec_dir = resolve_path(values["EC_FOLDER"]) if values.get("EC_FOLDER") else folder / "EC"
    mpt = sorted(ec_dir.glob("*.mpt")) if ec_dir.is_dir() else []
    from_zip: list[Path] = []
    if ec_dir.is_dir():
        from_zip, zip_warnings = unzip_mpt(ec_dir, {p.name for p in mpt})
        rep.warnings.extend(zip_warnings)
    mpt = sorted(mpt + from_zip, key=lambda p: p.name)
    if not mpt:
        mpt = sorted(folder.glob("*.mpt")) or sorted(
            p for p in folder.rglob("*.mpt") if NOVA_OUT not in p.parts)
    ec = Source("ec", LABELS["ec"], files=mpt)
    rep.sources["ec"] = ec
    # Metrohm NOVA text files instead of EC-Lab files
    source = str(values.get("POTENTIOSTAT") or "auto").lower()
    if source == "nova" or (source == "auto" and not mpt):
        mpt = _nova(rep, values, folder, required=(source == "nova"))

    # Spans
    def guarded(src: Source, fn):
        try:
            fn()
        except Exception as e:  # report, keep going
            src.error = f"could not read: {e}"

    def adm():
        s = rep.sources["adm"]
        s.start, s.end, s.n = _span_df(ca.load_adm_or_mfc(str(s.path)), "LogTime")

    def mfc():
        s = rep.sources["mfc"]
        if s.path.suffix.lower() in file_finder.EXCEL:
            s.start, s.end, s.n = _span_df(ca.load_adm_or_mfc(str(s.path)), "LogTime")
            return
        df = pd.read_csv(s.path, usecols=[0])
        s.start, s.end, s.n = _span_df(df, df.columns[0])

    def mettler(key, col):
        def f():
            s = rep.sources[key]
            s.start, s.end, s.n = _span_df(ca.load_mettler_csv(str(s.path), col), "datetime")
        return f

    def gc_span():
        if rep.gc_mode == "table":
            t = pd.to_datetime(pd.read_csv(gc.path, usecols=["Acquired_dt"])["Acquired_dt"],
                               errors="coerce").dropna().sort_values()
            gc.times = [x.to_pydatetime() for x in t]
            gc.start, gc.end, gc.n = t.min().to_pydatetime(), t.max().to_pydatetime(), int(len(t))
            gc.note = "parsed GC table"
        elif rep.gc_mode == "raw":
            timed = _gc_raw_times(gc.files)
            gc.times = [t for t, _ in timed]
            if timed:
                gc.start, gc.end = timed[0][0], timed[-1][0]
                # in the order of the injections, then any file without a time
                gc.files = [f for _, f in timed] + [f for f in gc.files if f not in {x for _, x in timed}]
            gc.n = len(gc.files)
            gc.note = "raw Shimadzu .txt files, parsed at the start of each run"
            if len(timed) < len(gc.files):
                gc.note += f"; {len(gc.files) - len(timed)} without an acquisition time"

    def ec_span():
        for p in mpt:
            try:
                a, b = mpt_span(p)
                rep.ec_spans.append((p.name, a, b))
            except Exception as e:
                rep.warnings.append(f"EC-Lab {p.name}: could not read times ({e}).")
        if rep.ec_spans:
            ec.start = min(a for _, a, _ in rep.ec_spans)
            ec.end = max(b for _, _, b in rep.ec_spans)
        ec.n = len(mpt)
        if rep.nova:
            ec.n = rep.nova["n_files"]
            ec.note = (f"{rep.nova['n_files']} NOVA text file(s) in {Path(rep.nova['folder']).name}, "
                       f"read as {len(mpt)} technique(s)")
        else:
            ec.note = f"{len(mpt)} .mpt file(s)" + (
                f", {len(from_zip)} taken from zip" if from_zip else "")

    for key, fn in (("adm", adm), ("mfc", mfc), ("cond", mettler("cond", "cond")),
                    ("ph", mettler("ph", "pH"))):
        if rep.sources[key].path:
            if not rep.sources[key].path.is_file():
                rep.sources[key].error = "file not found"
            else:
                guarded(rep.sources[key], fn)
    if rep.gc_mode != "none":
        guarded(gc, gc_span)
    ec_span()

    rep.ec_files = [str(p) for p in mpt]
    rep.proc = _read_procedure(values, mpt, rep)
    rep.procedure = _procedure(values, mpt, rep.proc) + (" (NOVA files)" if rep.nova else "")
    _coverage_checks(rep, values)
    _catalyst_check(rep, values)
    return rep


# ─────────────────────────────────────────────────────────────────
#  Metrohm NOVA
# ─────────────────────────────────────────────────────────────────
NOVA_OUT = ".converted_for_analysis"      # nova_import.OUT_DIR


def _nova(rep: DataReport, values: dict, folder: Path, required: bool) -> list[Path]:
    """Find the NOVA text files of the experiment, convert them to the .mpt
    layout and note what is missing. Returns the converted files ([] if none)."""
    import nova_import as NV
    explicit = resolve_path(values["NOVA_FOLDER"]) if values.get("NOVA_FOLDER") else None
    nova_dir = NV.find_folder(folder, explicit)
    if nova_dir is None:
        if required or explicit:
            rep.errors.append(
                "No NOVA text files were found" + (f" in {explicit}" if explicit else
                " (they are looked for in a sub-folder named Electrochemical, Nova or EC, and in the "
                "experiment folder itself)") + ". They are the text files NOVA exports, one per command.")
        return []
    options = NV.load_options(folder)
    try:
        try:
            conv = NV.convert(nova_dir, options, name=folder.name)
        except PermissionError:
            # a data folder that cannot be written to (a read-only share): convert beside the results
            import hashlib
            tag = hashlib.sha1(str(nova_dir.resolve()).encode()).hexdigest()[:12]
            conv = NV.convert(nova_dir, options, name=folder.name,
                              out_dir=PROJECT_ROOT / "results" / "_nova_converted" / tag)
    except (NV.NovaError, OSError, ValueError) as e:
        rep.errors.append(f"The NOVA files in {nova_dir} could not be read: {e}")
        return []
    if not conv.outputs:
        rep.errors.append(
            f"The NOVA files in {nova_dir} hold nothing the full-cell analysis can use (a constant-current "
            f"step, an impedance sweep or a CV with a place in the procedure)."
            + (" Constant-potential (half-cell) NOVA procedures are not read yet."
               if any(f.kind == "ca" for f in conv.files) else ""))
        return []
    ec = rep.sources["ec"]
    ec.label, ec.files = "NOVA", list(conv.outputs)
    rep.warnings.extend(conv.warnings)
    kk = nova_kk(conv)
    rep.warnings.extend(kk["warnings"])
    table = conv.table()
    if kk["rows"]:
        table["KK residual (%)"] = table["File"].map(kk["rows"])
    rep.nova = {
        "folder": str(nova_dir), "n_files": len(conv.files), "procedure": conv.procedure,
        "start": conv.start, "start_kind": conv.start_kind, "start_from": conv.start_from,
        "start_by_files": conv.start_by_files, "date_in_file": conv.date_in_file,
        "table": table, "notes": list(conv.notes), "warnings": list(conv.warnings) + kk["warnings"],
        "options": options, "n_loops": conv.n_loops, "hold_mA": conv.hold_mA,
        "scan_rates": list(conv.scan_rates_mV_s),
        "originals": [str(f.path) for f in conv.files],
        "roles": {f.name: f.role for f in conv.files if f.kind in ("eis", "cp", "ocp", "cv")},
        "kinds": {f.name: f.kind for f in conv.files},
    }
    return list(conv.outputs)


def nova_kk(conv) -> dict:
    """Kramers-Kronig residual of every NOVA impedance sweep (the engine's own
    Lin-KK test), so that sweeps too noisy to analyse are named before the run."""
    out = {"rows": {}, "warnings": []}
    try:
        import numpy as np
        import edra_eis_randles as er
    except Exception:
        return out
    fails = {}
    for f in conv.files:
        if f.kind != "eis":
            continue
        d = f.data.sort_values("f", ascending=False)
        try:
            r = er.lin_kk(d["f"].to_numpy(float), d["zre"].to_numpy(float) - 1j * d["mzim"].to_numpy(float))
        except Exception:
            continue
        if r.get("rmse_frac") is None or not np.isfinite(r["rmse_frac"]):
            continue
        out["rows"][f.name] = round(100 * float(r["rmse_frac"]), 2)
        if f.role != "ignore" and r["rmse_frac"] > NOVA_KK_BAD:
            fails.setdefault(f.role, []).append(100 * float(r["rmse_frac"]))
    import nova_import as NV
    for role, v in fails.items():
        n = len(conv.roles.get(role, []))
        what = NV.ROLE_LABELS.get(role, role).lower()
        span = f"{min(v):.0f} to {max(v):.0f} %" if len(v) > 1 else f"{v[0]:.0f} %"
        out["warnings"].append(
            f"NOVA impedance: {len(v)} of {n} sweep(s) used as “{what}” are too noisy to analyse. Their "
            f"Kramers-Kronig residual is {span}, where a good sweep stays near {100 * er.LINKK_RMSE_PASS:.0f} %. "
            f"Their DRT, fits and resistances will not mean anything. Check the sweep settings in NOVA "
            f"(amplitude, integration time and number of cycles).")
    return out


NOVA_KK_BAD = 0.10      # r.m.s. Lin-KK residual above which a sweep is called unusable


def nova_scan_rates(rep: DataReport, values: dict) -> str | None:
    """A sentence when the CV scan rates in the NOVA files are not the ones in the settings.
    Only for files that could not be given their rates (CV files of one series run at
    different sets of rates): otherwise the rates travel with the converted files."""
    if not rep.nova or not rep.nova.get("scan_rates"):
        return None
    if ((rep.proc or {}).get("contents") or {}).get("cv_scan_rates"):
        return None
    found = [float(x) for x in rep.nova["scan_rates"]]
    want = [float(x) for x in (values.get("SCAN_RATES") or [])]
    if found == want:
        return None
    show = lambda v: ", ".join(f"{x:g}" for x in v)
    return (f"The CVs in the NOVA files were run at {show(found)} mV/s, but the setting “CVA scan rates” is "
            f"{show(want)}. The double-layer capacitance pairs them in order, so set the scan rates to "
            f"{show(found)} under Settings → 2 (Experiment setup).")


def parts_available(rep: DataReport) -> dict[str, bool]:
    """For each part of the analysis (engine/analysis_parts.py): does this
    experiment hold the data it needs? Used by the Run page to grey out the
    parts a custom run cannot make. What the potentiostat files hold is the
    procedure read from them (engine/ec_procedure.py), not their names."""
    import analysis_parts as AP
    has = lambda key: bool(rep.sources.get(key) and (rep.sources[key].path or rep.sources[key].files))
    missing = ((rep.proc or {}).get("plan") or {}).get("parts")          # {part: why not, or ''}
    ec_files = has("ec")
    ec = (lambda part: ec_files and not missing.get(part)) if missing is not None else (lambda part: ec_files)
    gc = rep.gc_mode != "none"
    flow = has("adm") or bool(rep.single_flow)
    out = {"fe": gc and flow and ec("fe"), "carbon": gc and flow,
           "voltage": ec("voltage"), "ocv": ec("ocv"), "cv": ec("cv"),
           "impedance": ec("impedance"), "drt": ec("drt"),
           "anolyte": has("ph") or has("cond") or has("mfc")}
    return {k: bool(out.get(k)) for k in AP.PARTS}


GC_AREA = {"CO": "Ch1_CO_Area", "H2": "Ch2_H2_Area", "CH4": "Ch1_CH4_Area", "C2H4": "Ch1_C2H4_Area"}
GC_LOOK = 60                  # raw GC files read for the look at CH4 and C2H4 (spread over the run)
HC_MIN_PCT = 0.01             # a CH4 or C2H4 peak below this (vol-%, 100 ppm) is baseline noise here
HC_NOTE_PCT = 1.0             # CH4 + C2H4 carry at least this share of the electrons: say so
HC_CU_PCT = 10.0              # ... this share: the cathode is very likely Cu


def gc_hydrocarbons(rep: DataReport, values: dict) -> dict | None:
    """What the GC sees of CH4 and C2H4, with the calibration a run would use.

    {"CH4": largest vol-%, "C2H4": largest vol-%, "share": the largest share
    (%) of the electrons in the gas products that CH4 and C2H4 carry in one
    injection, "n": injections looked at}; None when there is nothing to read.

    The peak AREAS are used with the app's own slopes. The concentrations the
    GC software writes next to them follow whatever calibration was loaded in
    that method (and are relative numbers when the samples were run as
    "Standard"), so they can be far off. The share needs no flow and no
    current: every product is seen in the same injection, so it is
    n_e x mole fraction of the hydrocarbons over the same sum for all four."""
    import edra_products as PR
    gc = rep.sources.get("gc")
    if gc is None or rep.gc_mode == "none":
        return None
    try:
        if rep.gc_mode == "table":
            tab = pd.read_csv(gc.path)
        else:
            import parse_shimadzu_gc_to_import_spyder_peak_fallback as gcp
            files = gc.files
            if len(files) > GC_LOOK:
                files = [files[round(i * (len(files) - 1) / (GC_LOOK - 1))] for i in range(GC_LOOK)]
            rows = []
            for f in files:
                try:
                    rows.append(gcp.parse_gc_file(f))
                except Exception:
                    continue
            tab = pd.DataFrame(rows)
    except Exception:
        return None
    if tab.empty or GC_AREA["C2H4"] not in tab.columns:
        return None
    # the slopes a run would use: those of the calibration chosen, else the ones
    # typed in the settings (the defaults for any the caller did not hand over)
    from . import calibration, config as _config
    defaults = _config.load_defaults()
    v = {**{k: defaults.get(k) for k in ALSO_READ},
         **{k: x for k, x in values.items() if x is not None}}
    try:
        v, _info = calibration.resolve(v, gc.start)
    except Exception:
        pass                                   # the slopes typed in the settings
    pct = 1.0 if v.get("GC_SLOPE_IS_PERCENT", True) else 100.0
    x = {}
    for k, col in GC_AREA.items():
        try:
            slope = float(v.get(f"GC_SLOPE_{k}") or 0.0)
        except (TypeError, ValueError):
            slope = 0.0
        area = pd.to_numeric(tab[col], errors="coerce").fillna(0.0) if col in tab.columns else 0.0
        x[k] = (area / slope * pct) if slope > 0 else area * 0.0        # vol-%
    x = pd.DataFrame(x)
    electrons = pd.DataFrame({k: PR.PRODUCTS[k].electrons * x[k] for k in GC_AREA})
    total = electrons.sum(axis=1)
    # injections with products in them (not a blank) and a hydrocarbon peak above the noise
    seen = (x.sum(axis=1) > 0.05) & ((x["CH4"] >= HC_MIN_PCT) | (x["C2H4"] >= HC_MIN_PCT))
    share = 100.0 * (electrons["CH4"] + electrons["C2H4"])[seen] / total[seen]
    return {"CH4": float(x["CH4"].max()), "C2H4": float(x["C2H4"].max()),
            "share": float(share.max()) if len(share) else 0.0, "n": int(len(tab))}


def _catalyst_check(rep: DataReport, values: dict) -> None:
    """The catalyst setting decides which products are counted: say so when it
    disagrees with the experiment details, or with what the GC sees."""
    from . import metadata, products as PR
    setting = PR.catalyst_key(values.get("CATALYST"))
    told = str(metadata.load(rep.folder).get("catalyst") or "").strip()
    if told and PR.catalyst_key(told) == "cu" and setting == "ag":
        rep.warnings.append(
            f"The experiment details give the catalyst as “{told}”, but the setting “Cathode "
            f"catalyst” is Ag: CH₄ and C₂H₄ would not be counted and C₂H₄ would not be the main "
            f"product. Set it to Cu under Settings → 2 (Experiment setup).")
        return
    if setting != "ag":
        return
    hc = gc_hydrocarbons(rep, values)
    if not hc or hc["share"] < HC_NOTE_PCT:
        return
    seen = f"up to {hc['C2H4']:.2g} % C₂H₄ and {hc['CH4']:.2g} % CH₄"
    if hc["share"] >= HC_CU_PCT:
        rep.warnings.append(
            f"Is the cathode a Cu catalyst? The GC shows {seen}, which would be about "
            f"{hc['share']:.0f} % of the Faradaic efficiency, but “Cathode catalyst” is set to Ag, "
            f"so CH₄ and C₂H₄ are left out of the FE. For Cu, set it to Cu under Settings → 2 "
            f"(Experiment setup); C₂H₄ then becomes the main product.")
    else:
        rep.warnings.append(
            f"The GC also shows small CH₄ and C₂H₄ peaks ({seen}): at most about "
            f"{hc['share']:.0f} % of the Faradaic efficiency. With “Cathode catalyst” set to Ag "
            f"they are not counted, so the total FE can be lower by that much. Nothing needs to "
            f"be changed for an Ag cathode. If the cathode is Cu, set it to Cu under Settings → 2 "
            f"(Experiment setup).")


def _cell(values: dict, proc=None) -> tuple:
    """('half' | 'full', set in the settings?): the cell the engine will take
    this to be (engine/run.cell_type: the option CELL, else what the procedure
    says). `proc` is an ec_procedure.Procedure or its to_dict()."""
    asked = str(values.get("CELL") or "auto").strip().lower()
    if asked in ("half", "full"):
        return asked, True
    if proc is not None:
        plan = proc["plan"] if isinstance(proc, dict) else proc.plan()
        return ("half" if plan.get("cell") == "half" else "full"), False
    return "full", False


def _read_procedure(values: dict, mpt: list[Path], rep) -> dict | None:
    """The procedure of the experiment, read from the potentiostat files by the
    engine's own reader (engine/ec_procedure.py), as plain data."""
    if not mpt:
        return None
    try:
        import ec_procedure
        area = values.get("ELECTRODE_AREA_CM2")
        proc = ec_procedure.read([str(p) for p in mpt], area_cm2=float(area) if area else None)
        if _cell(values, proc)[0] == "half" and values.get("HALFCELL_AREA_CM2"):
            proc.area_cm2 = float(values["HALFCELL_AREA_CM2"])
        for note in proc.notes:
            rep.warnings.append(f"Procedure: {note}.")
        # the capacitance is fitted on the scan rates recorded in the files; say so when the
        # option that chooses some of them names rates the files do not have
        rates = proc.contents()["cv_scan_rates"]
        chosen = values.get("DLC_SCAN_RATES")
        chosen = [float(x) for x in chosen] if isinstance(chosen, (list, tuple)) else []
        absent = [r for r in chosen if not any(abs(r - x) < 1e-6 for x in rates)]
        if rates and absent:
            rep.warnings.append(
                "Scan rates: the CV files record " + ", ".join(f"{r:g}" for r in rates) + " mV/s, and the option "
                "DLC_SCAN_RATES (Settings → 5) also names " + ", ".join(f"{r:g}" for r in absent) + ", which were "
                "not measured. Only rates of the files can be fitted.")
        return proc.to_dict() if proc.steps else None
    except Exception as e:
        rep.warnings.append(f"The procedure could not be read from the potentiostat files ({e}).")
        return None


def _procedure(values: dict, mpt: list[Path], proc: dict | None = None) -> str:
    """The cell, in a word or two. Every experiment goes through the same
    analysis; the cell only says what the recorded potential is."""
    cell, forced = _cell(values, proc)
    return ("half-cell" if cell == "half" else "full cell") + (" (set in Settings)" if forced else "")


def gc_times(rep: DataReport) -> list[datetime]:
    """When each GC injection was made (a parsed table or raw files)."""
    return list(rep.sources["gc"].times)


def _coverage_checks(rep: DataReport, values: dict) -> None:
    W, E = rep.warnings.append, rep.errors.append
    if not rep.sources["ec"].files:
        if not rep.errors:
            E("No potentiostat data found. They are required: EC-Lab .mpt files in an 'EC' sub-folder "
              "of the experiment folder, or the text files of a NOVA procedure in a sub-folder named "
              "'Electrochemical' or 'Nova'.")
    if rep.gc_mode == "none":
        W("GC: no parsed table or raw .txt files found, so Faradaic efficiency "
          "cannot be calculated.")
    if not rep.sources["adm"].path and rep.single_flow:
        W(f"Outlet flow: no file was found, so the one value entered, {rep.single_flow:g} sccm, is used "
          f"for every GC point. The Faradaic efficiency then assumes that the outlet flow did not "
          f"change during the run, and the carbon balance from the flow means nothing. If the file "
          f"exists under another name, choose it under 'Files' on the Data page.")
    elif not rep.sources["adm"].path:
        W("Outlet flow (ADM): no file found, so Faradaic efficiency cannot be calculated. The app "
          "looks for an Excel or CSV file with ADM in its name; if yours is named differently, "
          "choose it under 'Files' on the Data page. If the file was not saved, one outlet-flow "
          "value for the whole run can be entered there instead.")
    for key, s in rep.sources.items():
        used = s.path is not None and (key != "gc" or rep.gc_mode == "table")
        if key != "ec" and used and not s.chosen and len(s.candidates) > 1:
            W(f"{s.label}: {len(s.candidates)} files fit ({', '.join(p.name for p in s.candidates)}). "
              f"{s.path.name} is used; choose another under 'Files' on the Data page if that is not the one.")

    spans = sorted(rep.ec_spans, key=lambda s: s[1])
    if rep.nova:                       # name the part of the procedure, not the converted file
        import re
        import nova_import as NV
        step = {f"{n:02d}_{t}": NV.ROLE_LABELS[r].lower() for r, (n, t) in NV.ROLES.items()}

        def part(name: str) -> str:
            m = re.search(r"_(\d{2}_[A-Z]+)_NOVA", name)
            return "the " + step.get(m.group(1), name) if m else name
        spans = [(part(n), a, b) for n, a, b in spans]
    times = gc_times(rep)
    gap = timedelta(minutes=EC_GAP_MIN)
    # pauses between consecutive EC-Lab files
    for (n1, _, e1), (n2, s2, _) in zip(spans, spans[1:]):
        if s2 - e1 > gap:
            inside = [t for t in times if e1 < t < s2]
            hrs = (s2 - e1).total_seconds() / 3600
            src = "NOVA" if rep.nova else "EC-Lab"
            msg = (f"{src} data has a {hrs:.1f} h gap between {n1} (ends {e1:%m-%d %H:%M}) "
                   f"and {n2} (starts {s2:%m-%d %H:%M}).")
            if inside:
                msg += (f" {len(inside)} GC injection(s) fall in this gap and get no "
                        f"current value. Is {'a file' if rep.nova else 'an .mpt file'} missing (e.g. the hold)?")
            W(msg)
    if spans and times:
        after = [t for t in times if t > spans[-1][2] + gap]
        if after:
            W(f"{len(after)} GC injection(s) were taken after the last {'NOVA' if rep.nova else 'EC-Lab'} data "
              f"({spans[-1][2]:%m-%d %H:%M}); they get no current value.")
    adm = rep.sources["adm"]
    if adm.start and times:
        out = [t for t in times if t < adm.start or t > adm.end + gap]
        if out:
            W(f"{len(out)} GC injection(s) fall outside the ADM outlet-flow record "
              f"({adm.start:%m-%d %H:%M} to {adm.end:%m-%d %H:%M}).")
