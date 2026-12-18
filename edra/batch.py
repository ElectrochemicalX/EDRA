"""Run analyses in the background: one experiment from the Run page, or many
one after another.

The queue is a JSON file (results/_batch/queue.json). Each job is one
experiment folder with a snapshot of the settings to use. A worker process
(`python -m edra.batch`) takes queued jobs one at a time, runs them with
the normal runner and records the outcome; it keeps going when the browser is
closed and exits when the queue is empty. Only one worker runs at a time.

A running job can be stopped (stop()); progress() reads its log to say which
stage it is in and how far along.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import config, runner

BATCH_DIR = runner.RESULTS_DIR / "_batch"
QUEUE = BATCH_DIR / "queue.json"
LOCK = BATCH_DIR / "worker.pid"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load() -> list[dict]:
    if not QUEUE.is_file():
        return []
    try:
        return json.loads(QUEUE.read_text(encoding="utf-8")).get("jobs", [])
    except (OSError, json.JSONDecodeError):
        return []


def _save(jobs: list[dict]) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    tmp = QUEUE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"jobs": jobs}, indent=2), encoding="utf-8")
    tmp.replace(QUEUE)


def add(folders: list[str], values: dict, keep_files: bool = False, kind: str = "batch") -> list[dict]:
    """Queue one job per folder, each with a copy of `values`.

    keep_files=True keeps the individual data files named in the settings (a
    single run of the experiment they belong to); otherwise they are found
    again in each folder."""
    jobs = load()
    new = []
    for f in folders:
        f = str(f).strip().strip('"')
        if not f:
            continue
        jid = uuid.uuid4().hex[:8]
        v = dict(values)
        v["EXPERIMENT_FOLDER"] = f
        if not keep_files:
            for k in ("ADM_FILE", "MFC_FILE", "COND_FILE", "PH_FILE", "GC_FILE", "EC_FOLDER", "NOVA_FOLDER"):
                v[k] = None                   # found again in each folder
        v["MPT_FILES"] = None
        sfile = config.save(v, BATCH_DIR / f"settings_{jid}.yaml",
                            header=f"Job {jid}: {f}")
        job = dict(id=jid, kind=kind, folder=f, settings=str(sfile), status="queued", queued=_now(),
                   started=None, finished=None, run_dir=None, error=None, stop=False)
        jobs.append(job)
        new.append(job)
    _save(jobs)
    return new


def update(jid: str, **kw) -> None:
    jobs = load()
    for j in jobs:
        if j["id"] == jid:
            j.update(kw)
    _save(jobs)


def remove(statuses: tuple = ("done", "failed", "cancelled")) -> None:
    _save([j for j in load() if j["status"] not in statuses])


def cancel(jid: str) -> None:
    jobs = load()
    for j in jobs:
        if j["id"] == jid and j["status"] == "queued":
            j["status"] = "cancelled"
    _save(jobs)


def stop(jid: str) -> None:
    """Stop a job: a queued one is cancelled, a running one is asked to stop
    (the worker ends the engine within a few seconds and removes the
    unfinished run folder)."""
    jobs = load()
    for j in jobs:
        if j["id"] != jid:
            continue
        if j["status"] == "queued":
            j["status"] = "cancelled"
        elif j["status"] == "running":
            j["stop"] = True
    _save(jobs)


def get(jid: str) -> dict | None:
    return next((j for j in load() if j["id"] == jid), None)


def active() -> dict | None:
    """The job that is running, else the next one queued, else None. Jobs left
    'running' by a worker that is gone (computer restarted) are closed first."""
    jobs = load()
    alive = worker_alive()
    changed = False
    for j in jobs:
        if j["status"] == "running" and not alive:
            j.update(status="failed", finished=_now(), error="The run was interrupted "
                     "(the app or the computer was closed while it ran).")
            changed = True
    if changed:
        _save(jobs)
    return (next((j for j in jobs if j["status"] == "running"), None)
            or next((j for j in jobs if j["status"] == "queued"), None))


# A line of the log that starts a stage, and what the app then shows. The stage
# shown is that of the last such line. Every text here is one the engine (or the
# runner) prints: tests/test_batch_report.py checks that, because a stage whose
# line is no longer printed leaves the label of the stage before it standing
# through the slowest part of a run.
STAGES = [("Starting the analysis engine", "Starting"),
          ("READING DATA", "Reading the data, holds, voltammograms and impedance"),
          ("DRT engine =", "Fitting DRT and equivalent circuits (the slow step)"),
          ("fitting DRT", "Fitting DRT and equivalent circuits of the series (the slow step)"),
          ("[drt] credible band", "Credible bands of the DRT (about a minute per spectrum)"),
          ("[drt] Bayesian credible bands", "Credible bands of the DRT (about a minute per spectrum)"),
          ("[drt] peak deconvolution", "Peak deconvolution of the DRT"),
          ("[osc]", "Oscillation analysis"),
          ("animation enabled", "Making the DRT video (several minutes)"),
          ("[carbon]", "Faradaic efficiency and carbon balance"),
          ("[export]", "Exporting tables"),
          ("[DRT] part=", "Method checks of the DRT"),
          ("Writing the Excel", "Writing the Excel workbooks"),
          ("Writing the half-cell workbook", "Writing the Excel workbooks"),
          ("Done. Results in", "Finished")]


def expected_outputs(folder: str) -> int:
    """How many outputs the last finished run of this experiment wrote."""
    exp = Path(str(folder)).name
    for run in sorted((runner.RESULTS_DIR / exp).glob("*/log.txt"), reverse=True):
        try:
            n = sum(("[done]" in ln or "[xlsx]" in ln)
                    for ln in run.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            continue
        if n > 20:
            return n
    return 300


def log_text(job: dict) -> str:
    """Everything a job has said so far (also of a job that failed and so has no run folder to keep it in)."""
    logf = BATCH_DIR / f"log_{job['id']}.txt"
    return logf.read_text(encoding="utf-8", errors="replace") if logf.is_file() else ""


def progress(job: dict, tail: int = 25) -> dict:
    """Stage, fraction done and the last log lines of a job."""
    logf = BATCH_DIR / f"log_{job['id']}.txt"
    lines = (logf.read_text(encoding="utf-8", errors="replace").splitlines()
             if logf.is_file() else [])
    stage, done = "Waiting to start" if job["status"] == "queued" else "Starting", 0
    for ln in lines:
        if "[done]" in ln or "[xlsx]" in ln:
            done += 1
        for key, label in STAGES:
            if key in ln:
                stage = label
    frac = min(0.98, 0.03 + 0.95 * done / max(expected_outputs(job["folder"]), 50)) if lines else 0.0
    if job["status"] in ("done", "failed", "cancelled"):
        frac = 1.0
    started = job.get("started")
    elapsed = ((datetime.now() - datetime.fromisoformat(started)).total_seconds()
               if started and job["status"] == "running" else None)
    return dict(stage=stage, done=done, frac=frac, tail=lines[-tail:], elapsed_s=elapsed)


def worker_alive() -> bool:
    try:
        pid = int(LOCK.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return False
    try:
        if sys.platform.startswith("win"):
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
            return str(pid) in out.stdout
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_worker() -> bool:
    """Start the background worker unless one is running. True if started."""
    if worker_alive():
        return False
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    kw = dict(cwd=str(config.PROJECT_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform.startswith("win"):
        # Its own hidden console (CREATE_NO_WINDOW): survives closing the app's
        # window, and the engine runs it starts do not pop up console windows.
        kw["creationflags"] = 0x08000000 | 0x00000200      # CREATE_NO_WINDOW | NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen([sys.executable, "-m", "edra.batch"], **kw)
    LOCK.write_text(str(p.pid), encoding="ascii")
    return True


def run_queue(log_to_console: bool = False) -> int:
    """Process queued jobs until none is left. Returns the number run."""
    n = 0
    while True:
        job = next((j for j in load() if j["status"] == "queued"), None)
        if job is None:
            return n
        jid = job["id"]
        update(jid, status="running", started=_now())
        logf = BATCH_DIR / f"log_{jid}.txt"
        with open(logf, "w", encoding="utf-8") as fh:
            def log(line: str) -> None:
                fh.write(line + "\n")
                fh.flush()
                if log_to_console:
                    print(line)
            try:
                values = config.load(job["settings"])
                run_dir = runner.run(values, log=log,
                                     should_stop=lambda: bool((get(jid) or {}).get("stop")))
                update(jid, status="done", finished=_now(), run_dir=str(run_dir))
            except runner.RunCancelled:
                fh.write("\nSTOPPED on request.\n")
                update(jid, status="cancelled", finished=_now())
            except Exception as e:                       # record and go on with the next job
                fh.write(f"\nFAILED: {e}\n")
                update(jid, status="failed", finished=_now(), error=str(e)[:2000])
        n += 1


def main() -> int:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(str(os.getpid()), encoding="ascii")
    try:
        run_queue()
    finally:
        try:
            LOCK.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    time.sleep(0.2)
    sys.exit(main())
