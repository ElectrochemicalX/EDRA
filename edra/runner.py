"""Run one analysis: prepare inputs, run the engine, record what was done.

Every run gets its own folder:

    results/<experiment>/<date_time>/
        figures/            all figures and tables the engine wrote
        settings_used.yaml  the complete settings for this run
        run_info.json       software versions, code version, input checksums
        log.txt             everything the engine printed
        GC_Import_parsed.csv  (only when raw GC files were parsed)

so any figure can be traced back to the exact settings, code and data.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import NAME, __version__
from .config import PROJECT_ROOT, ConfigError, check, plain_selectors, save
from .data_check import DataReport, inspect, nova_scan_rates
from .run_files import named

RESULTS_DIR = PROJECT_ROOT / "results"
ENGINE_DIR = PROJECT_ROOT / "engine"
SEED = 0
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "openpyxl", "pyDRTtools",
            "cvxopt", "scikit-learn", "PyYAML", "streamlit"]


class RunFailed(RuntimeError):
    pass


class RunCancelled(RuntimeError):
    """The run was stopped on request; its folder has been removed."""


def new_run_dir(values: dict) -> Path:
    exp = Path(str(values.get("EXPERIMENT_FOLDER") or "experiment")).name or "experiment"
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    d = RESULTS_DIR / exp / stamp
    d.mkdir(parents=True, exist_ok=False)
    return d


def parse_raw_gc(raw_files: list[Path], out_csv: Path) -> int:
    """Parse Shimadzu LabSolutions .txt exports into the GC_Import table."""
    if str(ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(ENGINE_DIR))
    import parse_shimadzu_gc_to_import_spyder_peak_fallback as gcp
    rows = [gcp.parse_gc_file(p) for p in raw_files]
    rows.sort(key=lambda r: (r.get("Acquired_dt") or datetime.min, str(r.get("file"))))
    gcp.write_summary_csv(rows, out_csv)
    return len(rows)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _input_files(report: DataReport) -> list[Path]:
    files = []
    for s in report.sources.values():
        if s.path:
            files.append(s.path)
        files.extend(s.files)
    if report.nova:                    # the NOVA text files the converted ones were made from
        files.extend(Path(p) for p in report.nova["originals"])
    return files


def nova_for_run(report: DataReport, values: dict, run_dir: Path, log: Callable[[str], None]) -> None:
    """A run on NOVA data: say what was read and assumed, and keep with the run
    the start time that was used and what was entered by hand."""
    if str(ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(ENGINE_DIR))
    import nova_import as NV
    nv = report.nova
    log(f"Potentiostat data: {nv['n_files']} NOVA text file(s) in {nv['folder']}, read as "
        f"{len(values['MPT_FILES'])} technique(s); {nv['n_loops']} hold(s)"
        + (f" at {nv['hold_mA']:.0f} mA." if nv.get("hold_mA") is not None else "."))
    log(f"   start of the NOVA clock: {nv['start']:%Y-%m-%d %H:%M:%S} ({nv['start_from']})")
    for n in nv["notes"]:
        log(f"   note: {n}")
    msg = nova_scan_rates(report, values)
    if msg:
        log(f"[check] {msg}")
    used = dict(nv["options"])
    used["start_time"] = nv["start"].strftime("%Y-%m-%d %H:%M:%S")
    NV.save_options(run_dir, used)
    try:
        nv["table"].to_csv(run_dir / "nova_files.csv", index=False, encoding="utf-8-sig")
    except OSError:
        pass


def single_flow_file(report: DataReport, run_dir: Path, step_s: int = 10) -> Path:
    """A flow file that holds the one outlet-flow value entered for an
    experiment without an outlet-flow file, over the whole time of its data
    (and an hour either side), so that the engine reads it like a recorded one."""
    from .data_check import SINGLE_FLOW_FILE
    starts = [s.start for s in report.sources.values() if s.start]
    ends = [s.end for s in report.sources.values() if s.end]
    if not starts or not ends:
        raise ConfigError("An outlet-flow value was entered, but no data with a time was found "
                          "to apply it to.")
    t = pd.date_range(pd.Timestamp(min(starts)).floor("s") - pd.Timedelta(hours=1),
                      pd.Timestamp(max(ends)).ceil("s") + pd.Timedelta(hours=1), freq=f"{int(step_s)}s")
    out = Path(run_dir) / SINGLE_FLOW_FILE
    pd.DataFrame({"LogTime": t.strftime("%Y-%m-%d %H:%M:%S"), "LogFlow": float(report.single_flow)}).to_csv(
        out, index=False, encoding="utf-8")
    return out


def _why_fe_high(r, med_i: float) -> str:
    """Most likely reason for one impossible FE value, from its own row."""
    fl = r.get("qc_flags")
    flags = set(filter(None, ("" if fl is None or pd.isna(fl) else str(fl)).split(";")))
    age, i_ma = r.get("I_age_min"), abs(r.get("I_mA") or np.nan)
    if "stale_current" in flags or (pd.notna(age) and age > 5):
        return (f"the nearest current sample is {age:.0f} min from the injection: no EC-Lab "
                "data at that time (a file missing, or a technique the FE code does not use "
                "as a hold), so a current from another step was used")
    if "settling" in flags:
        return ("it is shortly after a current/potential step: the gas still comes from "
                "the previous step, which had a different current")
    if flags & {"low_flow", "no_flow"}:
        return "the outlet-flow reading in the window before the injection is low or missing"
    if pd.notna(i_ma) and med_i > 0 and i_ma < 0.5 * med_i:
        return (f"the current used ({i_ma:.0f} mA) is far below the typical {med_i:.0f} mA: "
                "the gas was probably made at a higher current before a step")
    return ("current and flow look normal for this point: check the GC peak areas and "
            "calibration slopes for this injection")


def fe_sanity(figures_dir: Path) -> list[str]:
    """Explain physically impossible FE values (total > 105 %) point by point."""
    p = named(figures_dir, "101_FE_calculation.csv")
    if not p.is_file():
        return []
    df = pd.read_csv(p)
    if "FE_total" not in df:
        return []
    for c in ("FE_total", "I_mA", "I_age_min", "adm_sccm"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[df["FE_total"] > 105].sort_values("FE_total", ascending=False)
    if bad.empty:
        return []
    med_i = float(df.loc[df["FE_total"].notna(), "I_mA"].abs().median()) if "I_mA" in df else np.nan
    # is the point in the average of its level (a hold at one set point)?
    counted = (df["qc_in_average"].astype(str).str.lower().eq("true")
               if "qc_in_average" in df else pd.Series(False, index=df.index))
    in_hold = pd.to_numeric(df["hold_id"], errors="coerce") >= 0 if "hold_id" in df else None
    out = [f"{len(bad)} GC point(s) have total FE above 105 % (impossible), so the current, "
           f"flow or GC area used for them is wrong. They are flagged fe_over_max. "
           f"Each one below. To choose which of them count in the averages: Results → Summary → "
           f"“Which points count in the averages”. To drop them from the FE altogether, add "
           f"fe_over_max to QC_EXCLUDE (Settings → 3)."]
    for i, r in bad.head(8).iterrows():
        used = ("" if in_hold is None else
                " It IS counted in the FE average of its level." if bool(in_hold.loc[i]) and bool(counted.loc[i])
                else " It is not counted in the FE average of its level.")
        out.append(f"{r['datetime']}: FE {r['FE_total']:.0f} %, I {abs(r.get('I_mA', np.nan)):.0f} mA "
                   f"({r.get('I_age_min', np.nan):.1f} min away), flow {r.get('adm_sccm', np.nan):.1f} sccm. "
                   f"Likely: {_why_fe_high(r, med_i)}.{used}")
    if len(bad) > 8:
        out.append(f"... and {len(bad) - 8} more (see 101_FE_calculation.csv, column qc_flags).")
    return out


def run(values: dict, log: Callable[[str], None] = print,
        run_dir: Path | None = None,
        should_stop: Callable[[], bool] | None = None) -> Path:
    """Run the full analysis for `values` (a complete settings dict).
    Returns the run folder. Raises ConfigError / RunFailed with a readable
    message when it cannot run.

    should_stop is asked about once a second; when it returns True the engine
    is stopped, the unfinished run folder is removed and RunCancelled is raised.

    Every line handed to `log` is also kept in log.txt of the run folder: what
    is said before the engine starts, what the engine prints, and what is said
    after it. That file is the record of the run."""
    said: list[str] = []                 # the lines of the log so far
    kept = {"file": None}                # log.txt, once what was said before the engine started is in it
    tell = log

    def log(line: str) -> None:
        tell(line)
        if kept["file"] is None:
            said.append(str(line))
        elif kept["file"].parent.is_dir():       # not after a stop: the run folder is gone, and its log with it
            try:
                with open(kept["file"], "a", encoding="utf-8") as fh:
                    fh.write(str(line) + "\n")
            except OSError:
                pass                             # keeping the log must never stop a run

    res = check(values)
    if res.errors:
        raise ConfigError("Please fix these settings first:\n  • " + "\n  • ".join(res.errors))
    report = inspect(values)
    if report.errors:
        raise ConfigError("Data problems:\n  • " + "\n  • ".join(report.errors))

    values = plain_selectors(dict(values))       # "off" typed without quotes is false to YAML: the word again
    # GC calibration: turn the choice (a set, or the one in force on the day of
    # the experiment) into plain slopes, which settings_used.yaml then records
    from . import calibration
    gc_src = report.sources.get("gc")
    starts = [s.start for s in report.sources.values() if s.start]
    when = (gc_src.start if gc_src and gc_src.start else (min(starts) if starts else None))
    try:
        values, cal_info = calibration.resolve(values, when)
    except calibration.CalibrationError as e:
        raise ConfigError(str(e)) from None
    if cal_info.get("mode") != calibration.MANUAL:
        log(calibration.describe(cal_info))
        if cal_info.get("kept"):
            log("   not in this calibration set, so taken from the settings: "
                + ", ".join(o.replace("GC_SLOPE_", "") for o in cal_info["kept"]))
        if (cal_info.get("age_days") or 0) < 0:
            log(f"[check] The calibration set {cal_info['label']} was measured AFTER this experiment.")
    run_dir = run_dir or new_run_dir(values)
    figures = run_dir / "figures"
    values["OUTPUT_FOLDER"] = str(figures)
    for w in res.warnings + report.warnings:
        log(f"[check] {w}")

    # Pin the files the data check found, so the engine uses the same ones.
    for key, setting in (("adm", "ADM_FILE"), ("mfc", "MFC_FILE"),
                         ("cond", "COND_FILE"), ("ph", "PH_FILE"), ("gc", "GC_FILE")):
        src = report.sources.get(key)
        if src and src.path:              # also a file chosen by name: its full path, as the check read it
            values[setting] = str(src.path)
    flow_note = None
    if not values.get("ADM_FILE") and report.single_flow:
        values["ADM_FILE"] = str(single_flow_file(report, run_dir))
        flow_note = (f"outlet flow: the one entered value {report.single_flow:g} sccm is used for "
                     f"every GC point (no outlet-flow file was found; the FE assumes a constant "
                     f"outlet flow and the carbon balance from the flow means nothing)")
        log(f"[degraded] {flow_note}")
    values["MPT_FILES"] = [str(p) for p in report.sources["ec"].files]
    if report.nova:
        nova_for_run(report, values, run_dir, log)
    if report.gc_mode == "raw":
        out_csv = run_dir / "GC_Import_parsed.csv"
        log(f"Parsing {len(report.sources['gc'].files)} raw GC file(s)...")
        n = parse_raw_gc(report.sources["gc"].files, out_csv)
        log(f"   GC table written: {out_csv.name} ({n} injections)")
        values["GC_FILE"] = str(out_csv)

    from . import metadata
    meta = metadata.load(report.folder)
    if meta:                       # the experiment's details travel with every run
        metadata.save(run_dir, meta)
    # GC points excluded by hand: the experiment's own list plus any in the settings
    values["QC_EXCLUDE_POINTS"] = metadata.merge_exclusions(
        values.get("QC_EXCLUDE_POINTS"), metadata.exclusions(report.folder))
    if values["QC_EXCLUDE_POINTS"]:
        log(f"{len(values['QC_EXCLUDE_POINTS'])} GC point(s) are excluded by hand "
            f"({metadata.EXCLUSIONS_FILE} in the experiment folder).")
    # ... and those counted in, or left out of, the averages by hand
    values["QC_AVERAGE_POINTS"] = metadata.merge_average_choices(
        values.get("QC_AVERAGE_POINTS"), metadata.average_choices(report.folder))
    if values["QC_AVERAGE_POINTS"]:
        n_in = sum(1 for c in values["QC_AVERAGE_POINTS"] if c["use"])
        log(f"Averages: {n_in} GC point(s) counted and {len(values['QC_AVERAGE_POINTS']) - n_in} "
            f"left out by hand ({metadata.AVERAGES_FILE} in the experiment folder).")
    # liquid products: the experiment's own list wins over one in the settings
    liq = metadata.liquids(report.folder)
    if liq["products"]:
        values["LIQUID_PRODUCTS"] = liq["products"]
        metadata.save_liquids(run_dir, liq["products"], liq["note"])
        log(f"{len(liq['products'])} liquid product(s) are taken from "
            f"{metadata.LIQUIDS_FILE} in the experiment folder.")
    settings_file = save(values, run_dir / "settings_used.yaml",
                         header=f"Settings used for this run ({run_dir.name}).\n"
                                f"Load this file in the app to repeat the run exactly.")

    info = {
        "app_version": __version__,
        "started": datetime.now().isoformat(timespec="seconds"),
        "code_commit": _git("rev-parse", "HEAD"),
        "code_has_uncommitted_changes": bool(_git("status", "--porcelain", "--", "engine", "edra")),
        "random_seed": SEED,
        "platform": platform.platform(),
        "packages": _versions(),
        "route": report.procedure,                     # the cell: "full cell" / "half-cell"
        "gc_calibration": cal_info,
        "warnings_before_run": res.warnings + report.warnings,
        "inputs": [{"file": str(p), "bytes": p.stat().st_size, "sha256": _sha256(p)}
                   for p in _input_files(report) if p.is_file()],
    }
    if report.nova:
        nv = report.nova
        info["nova"] = {"folder": nv["folder"], "files": nv["n_files"], "procedure": nv["procedure"],
                        "clock_start": nv["start"].isoformat(sep=" ", timespec="seconds"),
                        "clock_start_from": nv["start_from"], "entered_by_hand": nv["options"],
                        "not_recorded_by_nova": nv["notes"]}

    # PYTHONUTF8: files the engine writes are UTF-8 even on Windows, whose default
    # (cp1252) has no λ, Ω or subscripts -- a write that forgot encoding= would fail.
    env = dict(os.environ, EDRA_CONFIG=str(settings_file), EDRA_SEED=str(SEED),
               PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               MPLBACKEND="Agg")
    cmd = [sys.executable, "-m", "edra.engine_entry"]
    log("Starting the analysis engine...")
    lines: list[str] = []
    with open(run_dir / "log.txt", "w", encoding="utf-8") as logf:
        logf.write(f"{NAME} {__version__} · run {run_dir.name} · started {info['started'].replace('T', ' ')}\n"
                   f"Experiment folder: {report.folder}\n\n"
                   f"{report.table().to_string(index=False)}\n\n")
        logf.write("".join(ln + "\n" for ln in said))
        logf.flush()
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1)
        assert proc.stdout is not None
        stopped = threading.Event()
        finished = threading.Event()

        def watch() -> None:           # the engine can be silent for minutes while fitting
            while not finished.wait(1.0):
                try:
                    if should_stop():
                        stopped.set()
                        proc.terminate()
                        try:
                            proc.wait(10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        return
                except Exception:      # a failing check must never stop a run
                    pass

        if should_stop is not None:
            threading.Thread(target=watch, daemon=True).start()
        for line in proc.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            logf.write(line + "\n")
            logf.flush()
            tell(line)
        code = proc.wait()
        finished.set()
    kept["file"] = run_dir / "log.txt"          # what is said from here on is added to it

    if stopped.is_set():
        shutil.rmtree(run_dir, ignore_errors=True)
        log("Stopped on request; the unfinished run folder was removed.")
        raise RunCancelled("The run was stopped.")

    # Workbooks go in <run>/workbooks/, where they are easy to find.
    wsrc = figures / "workbooks"
    if wsrc.is_dir():
        shutil.move(str(wsrc), str(run_dir / "workbooks"))

    # the fallbacks the engine reports, and the one made before it started
    info["degraded"] = ([flow_note] if flow_note else []) + degraded_steps(lines)
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    info["exit_code"] = code
    info["warnings_after_run"] = fe_sanity(figures)
    for w in info["warnings_after_run"]:
        log(f"[check] {w}")
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=str),
                                           encoding="utf-8")
    if code != 0:
        tail = "\n".join(lines[-15:])
        raise RunFailed(f"The analysis stopped with an error (exit code {code}). "
                        f"Last lines of the log:\n{tail}")
    try:
        from . import compare
        compare.metrics(run_dir, refresh=True)     # key numbers for the Compare page
    except Exception as e:
        log(f"[warn] key numbers for comparison not written: {e}")
    log(f"Done. Results in: {run_dir}")
    return run_dir


def degraded_steps(lines: list[str]) -> list[str]:
    """Everything in the log that says a result was produced with a fallback,
    skipped, or failed: the engine's [degraded] notes (with counts from the
    end-of-run summary) and its [warn]/[fail] lines."""
    import re
    out: dict[str, str] = {}
    counts = {}
    for ln in lines:
        m = re.search(r"\[degraded-summary\]\s*(.+?)\s+x(\d+)\s*$", ln)
        if m:
            counts[m.group(1)] = int(m.group(2))
    for ln in lines:
        s = ln.strip()
        if s.startswith("[degraded]"):
            body = s[len("[degraded]"):].strip()
            key = body.split(" (")[0]
            n = counts.get(key, 1)
            out.setdefault(key, body + (f"  — {n} times" if n > 1 else ""))
        elif s.startswith(("[warn]", "[fail]")):
            body = s.split("]", 1)[1].strip()
            out.setdefault(body[:120], ("Failed: " if s.startswith("[fail]") else "") + body)
    return list(out.values())


def zip_run(run_dir: Path) -> Path:
    """Zip a run folder (for download / sharing)."""
    import zipfile
    zp = run_dir.parent / f"{run_dir.parent.name}_{run_dir.name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.rglob("*")):
            rel = p.relative_to(run_dir)
            if p.is_file() and rel.parts[0] != ".previews":
                z.write(p, rel)
    return zp


def list_runs() -> list[Path]:
    if not RESULTS_DIR.is_dir():
        return []
    # run_info.json is written when a run ends (also when it fails), so a run
    # that is still being made is not listed
    runs = [p for p in RESULTS_DIR.glob("*/*") if (p / "settings_used.yaml").is_file()
            and (p / "run_info.json").is_file()]
    return sorted(runs, key=lambda p: p.name, reverse=True)
