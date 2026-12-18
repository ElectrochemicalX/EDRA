"""GC calibration from injections of a calibration gas.

    table = load_injections(folder_or_csv)       # one row per injection, peak areas
    result = fit(table, known)                   # slope and repeatability per gas

The app converts a peak area to a concentration as  conc = area / slope, so
the slope is the area per unit of concentration (per % when the settings say
GC_SLOPE_IS_PERCENT). With injections at one concentration the slope is the
mean area divided by that concentration; with several concentrations it is
the least-squares line through the origin. The relative standard deviation of
the single-injection response factors (area / concentration) is the
repeatability, which is what U_GC_CALIBRATION_PCT asks for.

Calibrations can be saved as small files in config/calibrations/ (name, date,
slopes, repeatability, the gas used), so the one in force on a given day can
be found again.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config, runner

# gas, area column of the GC table, option holding its slope
GASES = [("CO", "Ch1_CO_Area", "GC_SLOPE_CO"), ("H2", "Ch2_H2_Area", "GC_SLOPE_H2"),
         ("CO2", "Ch1_CO2_Area", "GC_SLOPE_CO2"), ("CH4", "Ch1_CH4_Area", "GC_SLOPE_CH4"),
         ("C2H4", "Ch1_C2H4_Area", "GC_SLOPE_C2H4")]
CAL_DIR = config.PROJECT_ROOT / "config" / "calibrations"


def load_injections(source: str | Path) -> pd.DataFrame:
    """The injections in a folder of Shimadzu .txt exports, or in a GC table
    (.csv) the app has already parsed: file, Acquired_dt and the peak areas."""
    p = config.resolve_path(source)
    if p.is_dir():
        raw = sorted(p.glob("*.txt"))
        if not raw:
            raise ValueError(f"No GC .txt files in {p}")
        tmp = runner.RESULTS_DIR / "_calibration" / "injections.csv"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        runner.parse_raw_gc(raw, tmp)
        p = tmp
    elif not p.is_file():
        raise ValueError(f"Not found: {p}")
    df = pd.read_csv(p)
    if "Acquired_dt" not in df:
        raise ValueError(f"{p.name} is not a GC table (no Acquired_dt column)")
    keep = ["file", "Acquired_dt"] + [col for _, col, _ in GASES if col in df]
    out = df[[c for c in keep if c in df]].copy()
    out["Acquired_dt"] = pd.to_datetime(out["Acquired_dt"], errors="coerce")
    return out.sort_values("Acquired_dt").reset_index(drop=True)


def fit(table: pd.DataFrame, known: dict) -> pd.DataFrame:
    """Slope and repeatability per gas.

    known[gas] is the concentration of that gas in the calibration gas: one
    number for all rows, or one per row (several calibration levels). Rows
    with no concentration or no peak are left out. Returns one row per gas:
    gas, n, levels, slope, rsd_pct, r2 (r2 only with several levels)."""
    rows = []
    for gas, col, _opt in GASES:
        if col not in table or gas not in known:
            continue
        c = np.broadcast_to(np.asarray(pd.to_numeric(pd.Series(known[gas]), errors="coerce"), float),
                            (len(table),)) if np.ndim(known[gas]) == 0 else \
            pd.to_numeric(pd.Series(known[gas]), errors="coerce").to_numpy(float)
        a = pd.to_numeric(table[col], errors="coerce").to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(c) & (a > 0) & (c > 0)
        if not ok.any():
            continue
        a, c = a[ok], c[ok]
        slope = float(np.sum(a * c) / np.sum(c * c))               # line through the origin
        rf = a / c
        rsd = float(np.std(rf, ddof=1) / np.mean(rf) * 100) if len(rf) > 1 else np.nan
        levels = int(len(np.unique(np.round(c, 9))))
        r2 = np.nan
        if levels > 1:
            ss_res = float(np.sum((a - slope * c) ** 2))
            ss_tot = float(np.sum((a - a.mean()) ** 2))
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rows.append(dict(gas=gas, n=int(len(a)), levels=levels, slope=slope, rsd_pct=rsd, r2=r2))
    return pd.DataFrame(rows, columns=["gas", "n", "levels", "slope", "rsd_pct", "r2"])


def compare_with_settings(result: pd.DataFrame, values: dict) -> pd.DataFrame:
    """Add the slope now in the settings and the change in percent."""
    opt = {g: o for g, _c, o in GASES}
    out = result.copy()
    out["option"] = out["gas"].map(opt)
    out["in_settings"] = [values.get(o) for o in out["option"]]
    cur = pd.to_numeric(out["in_settings"], errors="coerce")
    out["change_pct"] = (out["slope"] / cur - 1) * 100
    return out


def suggested_uncertainty(result: pd.DataFrame) -> float | None:
    """The largest repeatability of the fitted gases, rounded up to 0.1 %."""
    r = pd.to_numeric(result.get("rsd_pct"), errors="coerce").dropna()
    return float(np.ceil(r.max() * 10) / 10) if len(r) else None


# ── calibration sets ─────────────────────────────────────────────────
#  A set is one calibration: the day it was measured, a name, the slopes it
#  gives and (optionally) their uncertainty. Sets are small YAML files in
#  config/calibrations/, named <date>_<name>.yaml; the file name without
#  ".yaml" is the set's id.
#
#  The option GC_CALIBRATION says which slopes a run uses:
#    manual      the slopes typed in the settings (GC_SLOPE_...)
#    auto        the set in force on the day of the experiment: the newest
#                set measured on or before the first GC injection
#    <set id>    that set, whatever its date
#  resolve() turns the choice into plain slopes before a run starts, so the
#  run's settings_used.yaml always holds the numbers that were used.
MANUAL, AUTO = "manual", "auto"
SLOPE_OPTIONS = [o for _g, _c, o in GASES]


class CalibrationError(ValueError):
    pass


def _as_date(v) -> date | None:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return pd.Timestamp(str(v)).date()
    except (ValueError, TypeError):
        return None


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip()) or "calibration"


def label(s: dict) -> str:
    return f"{s['date']} · {s['name']}"


def sets() -> list[dict]:
    """All calibration sets, newest first. Each: id, name, date (ISO text),
    slopes {GC_SLOPE_...: number}, uncertainty_pct, slope_is_percent, note,
    plus whatever else the file holds."""
    out = []
    for p in sorted(CAL_DIR.glob("*.yaml")) if CAL_DIR.is_dir() else []:
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        if not isinstance(d, dict) or not isinstance(d.get("slopes"), dict):
            continue
        when = _as_date(d.get("date"))
        if when is None:
            continue
        d["slopes"] = {k: float(v) for k, v in d["slopes"].items()
                       if k in SLOPE_OPTIONS and isinstance(v, (int, float)) and v > 0}
        d.update(id=p.stem, date=when.isoformat(), name=str(d.get("name") or p.stem), _path=str(p))
        u = d.get("uncertainty_pct")
        d["uncertainty_pct"] = float(u) if isinstance(u, (int, float)) else None
        out.append(d)
    return sorted(out, key=lambda d: (d["date"], d["id"]), reverse=True)


def get(set_id: str) -> dict | None:
    return next((s for s in sets() if s["id"] == set_id), None)


def in_force(when) -> dict | None:
    """The newest set measured on or before `when` (a date or time)."""
    day = _as_date(when)
    if day is None:
        return None
    return next((s for s in sets() if s["date"] <= day.isoformat()), None)


def save_set(name: str, when, slopes: dict, uncertainty_pct: float | None = None,
             slope_is_percent: bool | None = None, note: str = "", extra: dict | None = None,
             replace_id: str | None = None) -> Path:
    """Write a calibration set. `slopes` maps GC_SLOPE_... to a number; gases
    left out (or 0) are not part of the set. replace_id: the set this one
    replaces (when its date or name was edited)."""
    day = _as_date(when)
    if day is None:
        raise CalibrationError(f"Not a date: {when!r}")
    if not name.strip():
        raise CalibrationError("Give the calibration set a name.")
    clean = {k: float(v) for k, v in slopes.items()
             if k in SLOPE_OPTIONS and isinstance(v, (int, float)) and v > 0}
    if not clean:
        raise CalibrationError("A calibration set needs at least one slope above 0.")
    rec = {"name": name.strip(), "date": day.isoformat(), "slopes": clean}
    if uncertainty_pct is not None and float(uncertainty_pct) > 0:
        rec["uncertainty_pct"] = float(uncertainty_pct)
    if slope_is_percent is not None:
        rec["slope_is_percent"] = bool(slope_is_percent)
    if note.strip():
        rec["note"] = note.strip()
    rec.update({k: v for k, v in (extra or {}).items() if k not in rec})
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    p = CAL_DIR / f"{rec['date']}_{_safe(name)}.yaml"
    if replace_id and replace_id != p.stem:
        delete_set(replace_id)
    p.write_text("# GC calibration set (EDRA): slopes measured on the date below.\n"
                 + yaml.safe_dump(rec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def delete_set(set_id: str) -> bool:
    p = CAL_DIR / f"{set_id}.yaml"
    if p.is_file() and p.parent.resolve() == CAL_DIR.resolve():
        p.unlink()
        return True
    return False


def choice_label(choice: str) -> str:
    """The GC_CALIBRATION value in words."""
    if choice in (None, "", MANUAL):
        return "The slopes typed in the settings"
    if choice == AUTO:
        return "Automatic: the set in force on the experiment's date"
    s = get(choice)
    return label(s) if s else f"{choice} (not found)"


def resolve(values: dict, when) -> tuple[dict, dict]:
    """Apply the GC_CALIBRATION choice to a settings dict.

    Returns (settings with plain slopes, info). The returned settings have
    GC_CALIBRATION = manual and the slopes of the chosen set written in, so
    repeating the run from them gives the same numbers even if sets are added
    or changed later; GC_CALIBRATION_USED says where the slopes came from.
    Gases the set does not hold keep the slope typed in the settings.
    Raises CalibrationError when the choice cannot be met."""
    out = dict(values)
    choice = out.get("GC_CALIBRATION") or MANUAL
    day = _as_date(when)
    if choice == MANUAL:
        # typed slopes; say so if they are exactly those of a set (e.g. a run
        # repeated from the settings an earlier run recorded)
        same = next((s for s in sets() if s["slopes"]
                     and all(out.get(o) == v for o, v in s["slopes"].items())), None)
        out["GC_CALIBRATION_USED"] = (f"slopes as typed in the settings; they are those of "
                                      f"{label(same)}" if same else None)
        return out, ({"mode": MANUAL, "matches": same["id"], "label": label(same)} if same
                     else {"mode": MANUAL})
    if choice == AUTO:
        if day is None:
            raise CalibrationError("GC_CALIBRATION is auto, but the experiment has no GC data to "
                                   "take a date from. Choose a calibration set by name.")
        s = in_force(day)
        if s is None:
            all_ = sets()
            raise CalibrationError(
                f"GC_CALIBRATION is auto, but no calibration set was measured on or before the "
                f"experiment ({day.isoformat()}). "
                + (f"The earliest set is {label(all_[-1])}. " if all_ else "There are no calibration sets yet. ")
                + "Add one on the GC calibration page, or choose a set by name.")
    else:
        s = get(str(choice))
        if s is None:
            raise CalibrationError(f"GC_CALIBRATION names the set '{choice}', which is not in "
                                   f"config/calibrations/. Choose another on the Settings page.")
    applied = {}
    for opt, v in s["slopes"].items():
        out[opt] = float(v)
        applied[opt] = float(v)
    if isinstance(s.get("slope_is_percent"), bool):
        out["GC_SLOPE_IS_PERCENT"] = s["slope_is_percent"]
    if s.get("uncertainty_pct"):
        out["U_GC_CALIBRATION_PCT"] = float(s["uncertainty_pct"])
    age = (day - _as_date(s["date"])).days if day is not None else None
    how = ("in force on" if choice == AUTO else "chosen for")
    out["GC_CALIBRATION"] = MANUAL
    out["GC_CALIBRATION_USED"] = (f"{label(s)} ({how} the experiment of {day.isoformat()})"
                                  if day is not None else label(s))
    info = dict(mode=AUTO if choice == AUTO else "set", id=s["id"], name=s["name"], date=s["date"],
                age_days=age, applied=applied,
                kept=[o for o in SLOPE_OPTIONS if o not in applied],
                uncertainty_pct=s.get("uncertainty_pct"), label=label(s))
    return out, info


def describe(info: dict) -> str:
    """One line for logs and pages about a resolved calibration."""
    if not info or info.get("mode") == MANUAL:
        return ("GC calibration: the slopes typed in the settings"
                + (f" (the same as {info['label']})" if info and info.get("matches") else ""))
    age = info.get("age_days")
    when = ("" if age is None else " (measured the same day)" if age == 0
            else f" (measured {age} day(s) before the experiment)" if age > 0
            else f" (measured {-age} day(s) AFTER the experiment)")
    gases = ", ".join(f"{o.replace('GC_SLOPE_', '')} {v:,.0f}" for o, v in info["applied"].items())
    return (f"GC calibration: {info['label']}{when}"
            + (", chosen automatically" if info["mode"] == AUTO else "") + f": {gases}"
            + (f"; calibration uncertainty {info['uncertainty_pct']:g} %" if info.get("uncertainty_pct") else ""))


def save_record(name: str, result: pd.DataFrame, known: dict, when: str | None = None,
                note: str = "", source: str = "", uncertainty_pct: float | None = None,
                slope_is_percent: bool | None = None) -> Path:
    """A calibration set from a fit of calibration-gas injections (fit())."""
    opt = {g: o for g, _c, o in GASES}
    extra = {"source": str(source),
             "gas_pct": {g: (float(v) if np.ndim(v) == 0 else "several levels") for g, v in known.items()},
             "repeatability_pct": {r.gas: (None if not np.isfinite(r.rsd_pct) else round(float(r.rsd_pct), 3))
                                   for r in result.itertuples()},
             "n_injections": {r.gas: int(r.n) for r in result.itertuples()}}
    return save_set(name, when or date.today().isoformat(),
                    {opt[r.gas]: float(r.slope) for r in result.itertuples()},
                    uncertainty_pct=uncertainty_pct, slope_is_percent=slope_is_percent,
                    note=note, extra=extra)


def records() -> list[dict]:
    """The calibration sets (earlier name)."""
    return sets()
