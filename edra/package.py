"""Publication data package of a run (ready to upload to Zenodo, Figshare, ...).

    build(run_dir) -> results/_packages/<experiment>_<run>_data_package.zip

Inside the zip, in one top folder:

    README.md            what is in the package, how it was made, how to reproduce it
    CITATION.cff         citation template (fill in the authors and DOI)
    MANIFEST-sha256.txt  checksum of every file in the package
    raw_data/            the experiment folder as measured (zips kept zipped)
    analysis/            settings_used.yaml, run_info.json, experiment.yaml, log,
                         metrics, methods.md, report.pdf, figures/, workbooks/
    code/                the analysis code at the commit that made the run

Raw files are checked against the checksums recorded when the run was made; a
file that changed since is reported in the README and in the return value.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile
from datetime import date
from pathlib import Path, PurePosixPath

import yaml

from . import compare, config, credits, metadata, runner
from .data_check import NOVA_OUT, UNZIP_DIR

OUT_DIR = runner.RESULTS_DIR / "_packages"
CODE_PATHS = ["engine", "edra", "config", "app.py", "run_analysis.py", "requirements.txt",
              "start_app.bat", "start_app.command", "README.md"]
SKIP_PARTS = {UNZIP_DIR, NOVA_OUT, "__pycache__", ".previews", ".git"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _settings(run: Path) -> dict:
    flat = {}
    p = run / "settings_used.yaml"
    if p.is_file():
        for sec in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).values():
            if isinstance(sec, dict):
                flat.update(sec)
    return flat


def _code_files(commit: str | None) -> tuple[dict[str, bytes], str]:
    """The code at `commit` (git archive), else the current files."""
    if commit:
        try:
            out = subprocess.run(["git", "archive", "--format=zip", commit, *CODE_PATHS],
                                 cwd=config.PROJECT_ROOT, capture_output=True, timeout=120)
            if out.returncode == 0 and out.stdout:
                files = {}
                with zipfile.ZipFile(io.BytesIO(out.stdout)) as z:
                    for i in z.infolist():
                        if not i.is_dir():
                            files[i.filename] = z.read(i)
                return files, f"exactly as in commit {commit}"
        except (OSError, subprocess.SubprocessError):
            pass
    files = {}
    for name in CODE_PATHS:
        p = config.PROJECT_ROOT / name
        for f in ([p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []):
            rel = f.relative_to(config.PROJECT_ROOT)
            if f.is_file() and not SKIP_PARTS & set(rel.parts) and f.suffix != ".pyc":
                files[rel.as_posix()] = f.read_bytes()
    note = ("the current files (the commit of the run could not be read"
            + (f": {commit}" if commit else "") + "); they may differ from the code that made the run")
    return files, note


def _raw_files(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.rglob("*"))
            if p.is_file() and not SKIP_PARTS & set(p.relative_to(folder).parts)]


def _check_inputs(info: dict, folder: Path) -> tuple[list[dict], list[str]]:
    """Inventory of the inputs the run used, checked against the files now."""
    rows, problems = [], []
    for i in info.get("inputs", []):
        p = Path(i["file"])
        try:
            rel = p.relative_to(folder)
        except ValueError:
            rows.append(dict(file=p.name, bytes=i["bytes"], sha256=i["sha256"], status="outside the experiment folder"))
            problems.append(f"{p} was used by the run but is outside the experiment folder, so it is not in raw_data/.")
            continue
        if UNZIP_DIR in rel.parts:
            status = "taken from a .zip in the same folder"
        elif NOVA_OUT in rel.parts:
            status = "made from the NOVA text files in the same folder"
        elif not p.is_file():
            status = "MISSING now"
            problems.append(f"{rel.as_posix()} was used by the run but is no longer there.")
        elif p.stat().st_size != i["bytes"] or _sha_file(p) != i["sha256"]:
            status = "CHANGED since the run"
            problems.append(f"{rel.as_posix()} changed after the run was made; re-run before publishing.")
        else:
            status = "unchanged"
        rows.append(dict(file=rel.as_posix(), bytes=i["bytes"], sha256=i["sha256"], status=status))
    return rows, problems


def _readme(run: Path, s: dict, info: dict, meta: dict, inv: list[dict], problems: list[str],
            code_note: str, include_raw: bool, top: str) -> str:
    from .report import methods_text
    m = compare.metrics(run)
    title = meta.get("sample_id") or run.parent.name
    L = [f"# Data package: {title}", "",
         f"CO₂ electrolysis experiment **{run.parent.name}**, analysis run `{run.name}`, "
         f"package made {date.today().isoformat()}.", ""]
    if problems:
        L += ["> **Check before publishing:**", ">"] + [f"> - {p}" for p in problems] + [""]
    if meta:
        L += ["## Experiment", "", "| | |", "|---|---|"]
        L += [f"| {k.replace('_', ' ')} | {', '.join(v) if isinstance(v, list) else v} |"
              for k, v in meta.items()]
        L.append("")
    ec_files = ("the text files of the Metrohm NOVA procedure and `nova.yaml` (the start time of the NOVA "
                "clock and the sweep settings that this run used)" if info.get("nova")
                else "EC-Lab files (`EC/`, long files zipped)")
    L += ["## Contents", "",
          "| Folder / file | What it is |", "|---|---|",
          "| `raw_data/` | " + (f"The experiment folder as measured: {ec_files}, "
                                "GC files, flow meter/controller, pH and conductivity logs, `experiment.yaml`. |"
                                if include_raw else "Not included in this package (see the inventory below). |"),
          "| `analysis/settings_used.yaml` | Every setting of the analysis, as used. |",
          "| `analysis/run_info.json` | Code commit, package versions, random seed, input checksums, warnings, degraded steps. |",
          "| `analysis/figures/` | All figures (PNG) and the tables behind them (CSV / TXT). `101_FE_calculation.csv` holds the Faradaic efficiency of every GC injection with its quality flags. |",
          "| `analysis/workbooks/` | Excel workbooks: live FE formulas you can change, EIS/ECM, DRT, start and end characterisation. |",
          "| `analysis/methods.md` | Methods paragraph written from the settings of this run. |",
          "| `analysis/report.pdf` | Summary report, if one was made. |",
          f"| `code/` | The analysis code: {code_note}. |",
          "| `reproduce.yaml` | The settings of this run, with file locations inside this package. |",
          "| `MANIFEST-sha256.txt` | SHA-256 checksum of every file. |", ""]
    L += ["## Key numbers", "", "| Quantity | Value |", "|---|---|"]
    L += [f"| {compare.LABELS.get(k, k)} | {v:.4g} |" if isinstance(v, float) else f"| {compare.LABELS.get(k, k)} | {v} |"
          for k, v in m.items() if not k.startswith("_")]
    L += ["", "FE averages use the GC points without a quality flag, and any point counted in or "
          "left out by hand (`qc_in_average` column of `analysis/figures/101_FE_calculation.csv`; "
          "the flags are in `qc_flags`, a choice made by hand in `qc_by_hand` and `qc_note`).", ""]
    L += ["## Methods", "", methods_text(run), ""]
    deg = info.get("degraded", [])
    if deg:
        L += ["### Steps done with a fallback", ""] + [f"- {d}" for d in deg] + [""]
    L += ["## Reproducing the analysis", "",
          "`reproduce.yaml` holds the settings of this run with the file locations pointing "
          "into `raw_data/`. With Python 3.12–3.14, from the `code/` folder:", "", "```",
          "pip install -r requirements.txt",
          "python run_analysis.py ../reproduce.yaml",
          "```", "",
          f"Results appear in `code/results/`. The random seed ({info.get('random_seed')}) is fixed. "
          "DRT regularisation parameters chosen by cross-validation can differ by ~1–2 % between "
          "machines and library versions; the FE tables are reproduced exactly.", ""]
    pk = info.get("packages", {})
    L += ["## Software", "", ", ".join(f"{k} {v}" for k, v in pk.items() if v) + ".", ""]
    if inv:
        L += ["## Raw data inventory", "",
              "Files the analysis read, with the checksums recorded when the run was made.", "",
              "| File | Bytes | SHA-256 | Now |", "|---|---:|---|---|"]
        L += [f"| `{r['file']}` | {r['bytes']:,} | `{r['sha256'][:16]}…` | {r['status']} |" for r in inv]
        L.append("")
    L += ["## Licence and citation", "",
          "Choose a licence when you upload (CC BY 4.0 is the usual choice for research data and "
          "Zenodo's default). Fill in the authors, title and DOI in `CITATION.cff` and here.", ""]
    return "\n".join(L)


def _citation(run: Path, meta: dict) -> str:
    who = meta.get("operator")
    authors = ([{"name": str(who)}] if who else [{"family-names": "Surname", "given-names": "Given"}])
    c = {"cff-version": "1.2.0",
         "message": "If you use this dataset, please cite it as below.",
         "type": "dataset",
         "title": f"CO2 electrolysis dataset {meta.get('sample_id') or run.parent.name}",
         "authors": authors,
         "version": run.name,
         "date-released": date.today().isoformat(),
         "keywords": ["CO2 electrolysis", "Faradaic efficiency", "electrochemical impedance spectroscopy",
                      "distribution of relaxation times"] + [str(t) for t in (meta.get("tags") or [])],
         "identifiers": [{"type": "doi", "value": "10.5281/zenodo.0000000",
                          "description": "Replace with the DOI you are given on upload"}],
         "references": [credits.paper_cff()]}      # the method the data were analysed with
    return yaml.safe_dump(c, sort_keys=False, allow_unicode=True)


FILE_KEYS = ("ADM_FILE", "MFC_FILE", "COND_FILE", "PH_FILE", "GC_FILE", "EC_FOLDER", "NOVA_FOLDER")


def _reproduce_settings(s: dict, folder: Path) -> str:
    """settings_used with the inputs pointing into raw_data/ (paths are read
    relative to the code/ folder, where run_analysis.py is started)."""
    v = dict(s)
    v["EXPERIMENT_FOLDER"] = "../raw_data"
    v["MPT_FILES"] = None                       # found again in raw_data/EC (zips included)
    v.pop("OUTPUT_FOLDER", None)
    for k in FILE_KEYS:
        p = v.get(k)
        if not p:
            continue
        try:
            v[k] = "../raw_data/" + config.resolve_path(p).relative_to(folder).as_posix()
        except ValueError:
            v[k] = None                         # outside the experiment folder: search again
    head = ("Settings of this run with file locations inside the data package.\n"
            "Run from the code/ folder:  python run_analysis.py ../reproduce.yaml")
    return ("".join(f"# {ln}\n" for ln in head.splitlines()) + "\n"
            + yaml.safe_dump(config.nest(v), sort_keys=False, allow_unicode=True, width=100,
                             default_flow_style=None))


def build(run: Path, out: Path | None = None, include_raw: bool = True,
          include_code: bool = True, log=print) -> tuple[Path, list[str]]:
    """Write the package. Returns (zip path, problems to look at before publishing)."""
    run = Path(run)
    s = _settings(run)
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8")) if (run / "run_info.json").is_file() else {}
    folder = config.resolve_path(s.get("EXPERIMENT_FOLDER") or ".")
    meta = metadata.for_run(run) or metadata.load(folder)       # older runs: the folder's copy
    inv, problems = _check_inputs(info, folder)
    if include_raw and not folder.is_dir():
        problems.append(f"The experiment folder {folder} was not found; raw_data/ is empty.")
    if info.get("code_has_uncommitted_changes"):
        problems.append("The run was made with code changes that were not committed; code/ may not match it exactly.")
    top = f"{run.parent.name}_{run.name}".replace(" ", "_")
    out = Path(out or OUT_DIR / f"{top}_data_package.zip")
    out.parent.mkdir(parents=True, exist_ok=True)

    manifest: list[tuple[str, str]] = []

    def put(z: zipfile.ZipFile, arc: str, data: bytes | None = None, src: Path | None = None) -> None:
        if src is not None:
            z.write(src, f"{top}/{arc}")
            manifest.append((_sha_file(src), arc))
        else:
            z.writestr(f"{top}/{arc}", data)
            manifest.append((_sha(data), arc))

    code_note = "not included"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        if include_raw and folder.is_dir():
            log(f"Adding the raw data from {folder} ...")
            # NOVA data: the copy of nova.yaml kept with the run names the start
            # time that was used, so a repeat does not depend on the file times
            nova_used = run / "nova.yaml"
            for p in _raw_files(folder):
                if nova_used.is_file() and p == folder / "nova.yaml":
                    continue
                put(z, "raw_data/" + p.relative_to(folder).as_posix(), src=p)
            if nova_used.is_file():
                put(z, "raw_data/nova.yaml", src=nova_used)
        log("Adding the analysis results ...")
        for p in sorted(run.rglob("*")):
            rel = p.relative_to(run)
            if p.is_file() and not SKIP_PARTS & set(rel.parts) and p.suffix != ".zip":
                put(z, "analysis/" + rel.as_posix(), src=p)
        if include_code:
            log("Adding the code ...")
            files, code_note = _code_files(info.get("code_commit"))
            for name, data in sorted(files.items()):
                put(z, "code/" + str(PurePosixPath(name)), data)
        put(z, "CITATION.cff", _citation(run, meta).encode("utf-8"))
        put(z, "reproduce.yaml", _reproduce_settings(s, folder).encode("utf-8"))
        readme = _readme(run, s, info, meta, inv, problems, code_note, include_raw, top)
        put(z, "README.md", readme.encode("utf-8"))
        z.writestr(f"{top}/MANIFEST-sha256.txt",
                   "".join(f"{h}  {a}\n" for h, a in sorted(manifest, key=lambda x: x[1])))
    log(f"Package written: {out} ({out.stat().st_size / 1e6:.1f} MB, {len(manifest) + 1} files)")
    for p in problems:
        log(f"[check] {p}")
    return out, problems
