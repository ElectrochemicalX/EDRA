r"""Run the analysis without the app.

    python run_analysis.py                          # config/default.yaml
    python run_analysis.py my_settings.yaml         # your settings / preset
    python run_analysis.py my_settings.yaml --check # only check settings + data
    python run_analysis.py --batch D:\data\exp1 D:\data\exp2   # several folders in turn
    python run_analysis.py --package "results/exp1/2026-07-07_120000"   # data package of a run

Results go to results/<experiment>/<date_time>/.
"""
from __future__ import annotations

import argparse
import sys

from edra import config, data_check, runner


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings", nargs="?", help="settings YAML (default: config/default.yaml)")
    ap.add_argument("--folder", help="experiment folder (overrides EXPERIMENT_FOLDER)")
    ap.add_argument("--check", action="store_true", help="check settings and data, don't run")
    ap.add_argument("--batch", nargs="+", metavar="FOLDER",
                    help="run these experiment folders one after another (globs allowed)")
    ap.add_argument("--package", metavar="RUN_FOLDER",
                    help="make the publication data package of a finished run")
    ap.add_argument("--no-raw", action="store_true", help="with --package: leave out the raw data")
    a = ap.parse_args()
    if a.package:
        from pathlib import Path
        from edra import package
        package.build(Path(a.package), include_raw=not a.no_raw)
        return 0

    notes: list[str] = []
    try:
        values = config.load(a.settings, notes=notes)
    except config.ConfigError as e:
        print(e)
        return 2
    for note in notes:                       # options and figure names of an earlier version
        print(f"[note] settings: {note}")
    if a.folder:
        values["EXPERIMENT_FOLDER"] = a.folder
    if a.batch:
        import glob
        from edra import batch
        folders = [f for pat in a.batch for f in (sorted(glob.glob(pat)) or [pat])]
        jobs = batch.add(folders, values)
        print(f"Queued {len(jobs)} experiment(s); running them now.")
        batch.run_queue(log_to_console=True)
        for j in batch.load():
            if j["id"] in {x["id"] for x in jobs}:
                print(f"  {j['status']:>7}  {j['folder']}  {j.get('run_dir') or j.get('error') or ''}")
        return 0

    res = config.check(values)
    rep = data_check.inspect(values)
    print(rep.table().to_string(index=False))
    for w in res.warnings + rep.warnings:
        print(f"[warning] {w}")
    for e in res.errors + rep.errors:
        print(f"[ERROR] {e}")
    if res.errors or rep.errors:
        return 2
    from edra import calibration            # which GC calibration the run will use
    gc = rep.sources.get("gc")
    starts = [x.start for x in rep.sources.values() if x.start]
    try:
        _v, cal = calibration.resolve(values, gc.start if gc and gc.start else (min(starts) if starts else None))
        print(calibration.describe(cal))
    except calibration.CalibrationError as e:
        print(f"[ERROR] {e}")
        return 2
    if a.check:
        return 0
    try:
        runner.run(values)
    except (config.ConfigError, runner.RunFailed) as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
