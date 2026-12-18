"""Batch queue and PDF report, without running the analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edra import batch, config, report, runner


@pytest.fixture
def queue_dir(tmp_path, monkeypatch):
    d = tmp_path / "_batch"
    monkeypatch.setattr(batch, "BATCH_DIR", d)
    monkeypatch.setattr(batch, "QUEUE", d / "queue.json")
    monkeypatch.setattr(batch, "LOCK", d / "worker.pid")
    return d


def test_queue_add_cancel_remove(queue_dir):
    v = config.load()
    v["ADM_FILE"] = "something.txt"
    jobs = batch.add(["exp_a", " ", '"exp_b"'], v)
    assert [j["folder"] for j in jobs] == ["exp_a", "exp_b"]
    saved = config.load(jobs[0]["settings"])
    assert saved["EXPERIMENT_FOLDER"] == "exp_a"
    assert saved["ADM_FILE"] is None                    # found again in each folder
    batch.cancel(jobs[1]["id"])
    assert [j["status"] for j in batch.load()] == ["queued", "cancelled"]
    batch.remove()
    assert [j["folder"] for j in batch.load()] == ["exp_a"]
    assert not batch.worker_alive()


def test_run_queue_records_success_and_failure(queue_dir, monkeypatch, tmp_path):
    def fake_run(values, log=print, should_stop=None):
        log(f"running {values['EXPERIMENT_FOLDER']}")
        if values["EXPERIMENT_FOLDER"] == "bad":
            raise runner.RunFailed("engine stopped")
        return tmp_path / "results" / values["EXPERIMENT_FOLDER"]
    monkeypatch.setattr(runner, "run", fake_run)
    batch.add(["good", "bad", "good2"], config.load())
    assert batch.run_queue() == 3
    st = {j["folder"]: j for j in batch.load()}
    assert st["good"]["status"] == "done" and st["good"]["run_dir"].endswith("good")
    assert st["bad"]["status"] == "failed" and "engine stopped" in st["bad"]["error"]
    assert st["good2"]["status"] == "done"            # a failure does not stop the queue
    assert "running bad" in (queue_dir / f"log_{st['bad']['id']}.txt").read_text()


def _fake_run(tmp_path: Path) -> Path:
    run = tmp_path / "Exp1" / "2026-01-01_120000"
    figs = run / "figures"
    figs.mkdir(parents=True)
    t = pd.date_range("2026-01-01 12:00", periods=12, freq="30min")
    pd.DataFrame({"datetime": t, "FE_CO": np.linspace(80, 70, 12), "FE_H2": 8.0,
                  "FE_total": np.linspace(88, 78, 12), "I_mA": 100.0,
                  "qc_flags": ["settling"] + [""] * 11}).to_csv(figs / "101_FE_calculation.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(range(5))
    fig.savefig(figs / "101_FE_vs_time.png")
    plt.close(fig)
    v = config.load()
    v["ADM_FILTER_HALF_WIDTH_SCCM"] = 7.5
    config.save(v, run / "settings_used.yaml")
    (run / "run_info.json").write_text(json.dumps({"app_version": "test", "code_commit": "abc",
                                                   "packages": {"python": "3.x"}, "degraded": ["x: y"]}))
    return run


def test_report_pdf_and_methods(tmp_path):
    run = _fake_run(tmp_path)
    txt = report.methods_text(run)
    assert "±7.5 sccm" in txt and "unflagged" in txt
    out = report.make(run)
    assert out.read_bytes()[:4] == b"%PDF" and out.stat().st_size > 5000
    assert (run / "methods.md").read_text(encoding="utf-8").startswith("# Methods")


def test_data_package(tmp_path):
    import hashlib
    import zipfile
    from edra import package
    exp = tmp_path / "raw_exp"
    (exp / "EC" / ".unzipped").mkdir(parents=True)
    (exp / "ADM.xlsx").write_bytes(b"flow data")
    (exp / "pH1.csv").write_text("t,pH\n0,7\n")
    (exp / "EC" / ".unzipped" / "x.mpt").write_text("unzipped copy")    # not packed
    run = _fake_run(tmp_path)
    v = config.load(run / "settings_used.yaml")
    v["EXPERIMENT_FOLDER"] = str(exp)
    config.save(v, run / "settings_used.yaml")
    sha = lambda b: hashlib.sha256(b).hexdigest()
    info = json.loads((run / "run_info.json").read_text())
    info["inputs"] = [dict(file=str(exp / "ADM.xlsx"), bytes=9, sha256=sha(b"flow data")),
                      dict(file=str(exp / "pH1.csv"), bytes=3, sha256=sha(b"old"))]
    (run / "run_info.json").write_text(json.dumps(info))
    out, problems = package.build(run, out=tmp_path / "pkg.zip", include_code=False, log=lambda s: None)
    assert any("pH1.csv changed" in p for p in problems)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        top = names[0].split("/")[0]
        assert f"{top}/raw_data/ADM.xlsx" in names
        assert not any(".unzipped" in n for n in names)
        assert f"{top}/analysis/figures/101_FE_calculation.csv" in names
        readme = z.read(f"{top}/README.md").decode()
        assert "CHANGED since the run" in readme and "## Methods" in readme
        manifest = z.read(f"{top}/MANIFEST-sha256.txt").decode().splitlines()
        h, name = manifest[0].split("  ", 1)
        assert sha(z.read(f"{top}/{name}")) == h
        assert len(manifest) == len(names) - 1


def test_fe_sanity_explains_each_point(tmp_path):
    figs = tmp_path / "figures"
    figs.mkdir()
    t = [f"2026-09-30 {h:02d}:00:00" for h in range(10, 16)]
    table = pd.DataFrame({"datetime": t,
                          "FE_total": [95, 96, 391, 140, 120, 94],
                          "I_mA": [-50, -50, -48, -10, -50, -50],
                          "I_age_min": [0.5, 0.5, 17.0, 0.4, 0.5, 0.5],
                          "adm_sccm": [20, 20, 20, 20, 20, 20],
                          "qc_flags": ["", "", "stale_current;fe_over_max", "fe_over_max", "fe_over_max", ""],
                          "qc_in_average": [True, True, False, False, True, True],      # the 120 % point counted by hand
                          "hold_id": [0, 0, -1, 1, 2, 2]})
    table.to_csv(figs / "101_FE_calculation.csv", index=False)
    msgs = runner.fe_sanity(figs)
    assert msgs[0].startswith("3 GC point(s)") and "QC_EXCLUDE" in msgs[0]
    first, second, third = msgs[1:]
    assert "391 %" in first and "17 min" in first and "is not counted" in first     # sorted, worst first
    assert "140 %" in second and "far below" in second and "is not counted" in second
    assert "120 %" in third and "calibration" in third and "IS counted in the FE average of its level" in third
    # a run of an earlier version, whose table does not say which hold a point belongs to
    table.drop(columns=["hold_id", "qc_in_average"]).to_csv(figs / "101_FE_calculation.csv", index=False)
    assert all("counted" not in m for m in runner.fe_sanity(figs)[1:])
    assert runner.fe_sanity(tmp_path / "nothing") == []


def test_every_stage_of_the_progress_is_a_line_the_run_prints():
    """The app names the stage of a run by the last log line that starts one. A
    stage whose line is no longer printed leaves the label before it standing:
    a Detailed run then read "Reading the data" through the minutes in which
    the credible bands of the DRT were sampled, and looked as if it had stopped."""
    from conftest import ROOT
    printed = "".join(f.read_text(encoding="utf-8") for f in [*sorted((ROOT / "engine").glob("*.py")),
                                                             ROOT / "edra" / "runner.py"])
    for key, label in batch.STAGES:
        assert key in printed, f"no line of a run contains {key!r} (stage {label!r})"


def test_the_stage_shown_follows_a_detailed_run(queue_dir):
    queue_dir.mkdir(parents=True, exist_ok=True)

    def stage(lines):
        (queue_dir / "log_x.txt").write_text("\n".join(lines), encoding="utf-8")
        return batch.progress(dict(id="x", status="running", folder="exp", started=None))["stage"]

    log = ["Starting the analysis engine...", "  READING DATA AND CALCULATING", "   [done] 401_holds.csv"]
    assert stage(log).startswith("Reading the data")
    log += ["   DRT engine = pyDRTtools (λ via GCV); ECM arcs = auto",
            "   pyDRTtools KK (Hilbert) scores computed on 4/4 selected loop(s)"]
    assert stage(log).startswith("Fitting DRT")
    log += ["   [drt] credible bands of the DRT for 3 of 4 spectra: each is sampled, which takes about a minute",
            "   [drt] credible band 2 of 3 (spectrum 3) ..."]
    assert stage(log).startswith("Credible bands of the DRT")
    log += ["   [drt] peak deconvolution 1 of 3 (spectrum 1) ..."]
    assert stage(log) == "Peak deconvolution of the DRT"
    log += ["   [carbon] flagged: closure_low 25", "   [export] done",
            "Writing the half-cell workbook (live Excel formulas) ..."]
    assert stage(log) == "Writing the Excel workbooks"
    assert stage(log + ["Done. Results in: somewhere"]) == "Finished"


def test_single_run_job_stop_and_progress(queue_dir, monkeypatch, tmp_path):
    v = config.load()
    v["ADM_FILE"] = "mine.xlsx"
    job = batch.add(["exp_a"], v, keep_files=True, kind="single")[0]
    assert config.load(job["settings"])["ADM_FILE"] == "mine.xlsx" and job["kind"] == "single"
    assert batch.active()["id"] == job["id"] and batch.progress(job)["stage"] == "Waiting to start"

    def fake_run(values, log=print, should_stop=None):
        log("Starting the analysis engine...")
        log("   [done] 101_FE_vs_time")
        log("   fitting DRT for 200 spectra")
        assert batch.progress(batch.get(job["id"]))["stage"].startswith("Fitting DRT")
        batch.stop(job["id"])                       # the user presses Stop
        assert should_stop() is True
        raise runner.RunCancelled("stopped")
    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    batch.run_queue()
    j = batch.get(job["id"])
    assert j["status"] == "cancelled" and batch.active() is None
    pr = batch.progress(j)
    assert pr["done"] == 1 and pr["frac"] == 1.0 and "STOPPED" in "\n".join(pr["tail"])
    # a job left "running" by a worker that is gone is closed, not shown as running for ever
    k = batch.add(["exp_b"], v)[0]
    batch.update(k["id"], status="running", started="2026-01-01T00:00:00")
    assert batch.active() is None and "interrupted" in batch.get(k["id"])["error"]


def test_a_real_run_can_be_stopped(tmp_path):
    """Start the engine on the half-cell example and stop it after 2 s: the
    engine ends and the unfinished run folder is removed."""
    import time
    from conftest import ROOT
    v = config.load(ROOT / "config" / "presets" / "example_potential_controlled.yaml")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    t0 = time.time()
    with pytest.raises(runner.RunCancelled):
        runner.run(v, log=lambda s: None, run_dir=run_dir, should_stop=lambda: time.time() - t0 > 2)
    assert time.time() - t0 < 40 and not run_dir.exists()
