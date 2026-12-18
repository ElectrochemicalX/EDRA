"""The log of a run is kept and offered where one looks for it: on the Run page
when a run ends (also a run that failed), and with the run under Results."""
from pathlib import Path


def _outcome(job, batch_dir):
    from pathlib import Path
    from edra import batch
    from edra.ui import common, workflow
    batch.BATCH_DIR = Path(batch_dir)
    common.init()
    workflow.run_outcome(job)


def _log_view(run):
    from pathlib import Path
    from edra.ui import common
    common.init()
    common.run_log(Path(run), key="t", expanded=True)


def _labels(at):
    return [d.proto.label for d in at.get("download_button")]


def test_the_log_of_a_run_is_shown_whole_with_a_download(tmp_path):
    from streamlit.testing.v1 import AppTest
    run = tmp_path / "results" / "exp A" / "2026-01-01_120000"
    run.mkdir(parents=True)
    lines = ["EDRA 2.1.0 · run 2026-01-01_120000 · started 2026-01-01 12:00:00"] + [f"line {i}" for i in range(4000)]
    (run / "log.txt").write_text("\n".join(lines + ["Done."]) + "\n", encoding="utf-8")
    at = AppTest.from_function(_log_view, args=(str(run),), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [e.label for e in at.expander] == ["Log of this run"] and _labels(at) == ["Download the log"]
    [code] = at.code
    assert code.value.startswith("EDRA 2.1.0 · run") and code.value.rstrip().endswith("Done.")      # all of it
    assert "line 0\n" in code.value and "line 3999\n" in code.value
    # a run of an earlier version without a log: nothing is shown, and nothing fails
    (run / "log.txt").unlink()
    at = AppTest.from_function(_log_view, args=(str(run),), default_timeout=60)
    at.run()
    assert not at.exception and not at.expander


def test_a_failed_run_offers_its_log(tmp_path):
    """A run that failed has no finished run folder: what it said until then is in the log of its job."""
    from streamlit.testing.v1 import AppTest
    batch_dir = tmp_path / "_batch"
    batch_dir.mkdir()
    (batch_dir / "log_j7.txt").write_text("Starting the analysis engine...\nTraceback: boom\n", encoding="utf-8")
    job = {"id": "j7", "folder": str(tmp_path / "exp B"), "status": "failed", "error": "The engine stopped (boom)."}
    at = AppTest.from_function(_outcome, args=(job, str(batch_dir)), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("failed" in e.value and "boom" in e.value for e in at.error)
    assert _labels(at) == ["Download the log"] and any("Traceback: boom" in c.value for c in at.code)
    # nothing was said: the button is there, switched off, and the page still opens
    (batch_dir / "log_j7.txt").unlink()
    at = AppTest.from_function(_outcome, args=(job, str(batch_dir)), default_timeout=60)
    at.run()
    assert not at.exception and at.get("download_button")[0].proto.disabled
    assert any("(nothing was said)" in c.value for c in at.code)


def test_the_log_of_a_job_is_read_from_its_file(tmp_path, monkeypatch):
    from edra import batch
    monkeypatch.setattr(batch, "BATCH_DIR", tmp_path)
    assert batch.log_text({"id": "nope"}) == ""
    Path(tmp_path / "log_a1.txt").write_text("one\ntwo\n", encoding="utf-8")
    assert batch.log_text({"id": "a1"}) == "one\ntwo\n"
