"""Load, check and save analysis settings (config/*.yaml).

config/default.yaml is the reference: it lists every option the engine reads,
with its default value and explanation. A preset or run file may hold only
some options; the rest come from default.yaml. Unknown option names and
values of the wrong type are reported as errors instead of being ignored.
"""
from __future__ import annotations

import re

import difflib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .schema import (CHOICES, MANAGED, PATH_KEYS, SECTIONS, SPECTRUM_SELECTORS, TUPLE_ITEM_KEYS,
                     TUPLE_KEYS, section_of)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"
PRESET_DIR = PROJECT_ROOT / "config" / "presets"


class ConfigError(ValueError):
    """Raised when settings cannot be used; the message lists every problem."""


@dataclass
class CheckResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# ─────────────────────────────────────────────────────────────────
#  Reading
# ─────────────────────────────────────────────────────────────────
def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: not valid YAML.\n{e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected sections of options at the top level.")
    return data


def flatten(nested: dict, source: str = "settings") -> dict:
    """{section: {KEY: value}} -> {KEY: value}. Plain top-level KEYs are also
    accepted, so a flat file works too."""
    flat: dict[str, Any] = {}
    for k, v in nested.items():
        if isinstance(v, dict) and k in SECTIONS:
            for kk, vv in v.items():
                flat[str(kk)] = vv
        elif isinstance(v, dict) and not str(k).isupper():
            raise ConfigError(f"{source}: unknown section '{k}'. "
                              f"Sections are: {', '.join(SECTIONS)}")
        else:
            flat[str(k)] = v
    return flat


def nest(flat: dict) -> dict:
    """{KEY: value} -> {section: {KEY: value}} in the default.yaml order."""
    out: dict[str, dict] = {s: {} for s in SECTIONS}
    for k, v in flat.items():
        out[section_of(k) or "files"][k] = v
    return {s: d for s, d in out.items() if d}


def load_defaults() -> dict:
    return flatten(_read_yaml(DEFAULT_CONFIG), str(DEFAULT_CONFIG))


def option_help() -> dict[str, str]:
    """The comment written above each option in default.yaml (shown as help
    text in the app)."""
    helps: dict[str, str] = {}
    buf: list[str] = []
    for line in DEFAULT_CONFIG.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if line.startswith("  #"):
            text = s[2:] if s.startswith("# ") else s[1:]
            if re.fullmatch(r"[-=─━]{2,}.*[-=─━]{2,}|[-=─━]{4,}", text.strip()):
                continue                              # a divider between groups of options, not help for one
            buf.append(text)
        elif line.startswith("  ") and ":" in s and s.split(":")[0].isupper():
            helps[s.split(":")[0]] = "\n".join(buf).strip()
            buf = []
        elif not s:
            continue
        else:
            buf = []
    return helps


# ─────────────────────────────────────────────────────────────────
#  Options of earlier versions
# ─────────────────────────────────────────────────────────────────
# A settings file written for an earlier version still loads: an option that
# was renamed is read under its new name, and one that no longer does anything
# is left out. What was changed is said once, in the run log and in the app.
RENAMED = {
    "HALFCELL_HOLD_MIN_S": "HOLD_MIN_S",
    "HALFCELL_HOLD_TRANSIENT_S": "HOLD_TRANSIENT_S",
    "HALFCELL_OCV_J_MA_CM2": "REST_J_MA_CM2",
    "HALFCELL_LSV_ONSET_J_MA_CM2": "LSV_ONSET_J_MA_CM2",
    "HALFCELL_TAFEL_J_RANGE_MA_CM2": "TAFEL_J_RANGE_MA_CM2",
    "HALFCELL_TAFEL_MIN_DECADES": "TAFEL_MIN_DECADES",
    "HALFCELL_DRT_SPECTRA": "SERIES_SPECTRA",
    "THREE_ELECTRODE_FIG60_LOOPS": "THREE_ELECTRODE_SPECTRUM_FIGURES",     # 2.1: figures are numbered by topic
}
RENAMED_VALUES = {"SERIES_SPECTRA": {"operando": "load", "ocv": "rest"}}
RETIRED = {
    "PROCEDURE": "there is one analysis for every procedure now; CELL says whether the cell is a full cell "
                 "or a half-cell",
    "GROUPS_TO_MAKE": "ANALYSE chooses the parts of the analysis",
    "INCLUDE_ADVANCED": "FIGURE_SET chooses between the main figures and all of them",
    "RESTYLE_FIG60": "there is one figure per spectrum",
    "HALFCELL_FE_SETTLE_MIN": "the gas samples of a half-cell follow the same checks as every other run "
                              "(QC_SETTLE_MIN)",
    "HALFCELL_FE_GRACE_MIN": "the gas samples of a half-cell follow the same checks as every other run",
    "HALFCELL_DRT": "ANALYSE chooses the parts of the analysis (leave out drt)",
    # 2.1: one figure per spectrum, and no peak or frequency window carries the name of a process
    **{k: "every spectrum has one figure, 651_EIS_DRT_loopNN, with a fixed layout"
       for k in ("EIS_NYQUIST_EQUAL_ASPECT", "EIS_NYQUIST_CLIP_INDUCTIVE", "EIS_NYQUIST_IND_MARGIN",
                 "EIS_DRT_LABEL_SHADED", "EIS_DRT_PYDRT_ARCOVERLAY_LOOPS", "EXPORT_ECM_SHOW_ARCS",
                 "EXPORT_ECM_EQUAL_ASPECT")},
    **{k: "peaks and frequency windows are no longer given the names of processes; the windows are "
          "OSC_FIXED_BANDS"
       for k in ("EIS_PROCESS_LABELS_ON", "EIS_PROCESS_BANDS", "EIS_PROCESS_CORRELATION", "OSC_BAND_ROLES",
                 "OSC_FEED_SCCM", "OSC_GDL_THICKNESS_UM")},
    **{k: "the windows of time around each cycle are drawn by 703_oscillation_cycleNN; their length is "
          "HOLD_WINDOW_H"
       for k in ("OSC_WINDOW_H", "OSC_WINDOW_PER_CYCLE", "OSC_WINDOW_PAD_H", "OSC_MAX_WINDOWS",
                 "OSC_WINDOW_PLAIN_COPY")},
}


def modernise(user: dict) -> tuple[dict, list[str]]:
    """Options of an earlier version, read as this version names them.
    Returns (the options, a note for each one that was renamed or left out)."""
    out, notes = {}, []
    retired = {}
    for k, v in user.items():
        if k in RENAMED:
            new = RENAMED[k]
            v = RENAMED_VALUES.get(new, {}).get(v, v) if isinstance(v, str) else v
            if new not in user:
                out[new] = v
            notes.append(f"{k} is now called {new}"
                         + (" (the value given under the new name is used)" if new in user else ""))
        elif k in RETIRED:
            retired[k] = v
        else:
            out[k] = v
    for k, v in retired.items():
        note = f"{k} is no longer an option: {RETIRED[k]}"
        if k == "PROCEDURE":
            if str(v).strip().lower() == "halfcell" and "CELL" not in out:
                out["CELL"] = "half"
                note = "PROCEDURE: halfcell is now CELL: half"
            elif str(v).strip().lower() in ("auto", "", "none"):
                continue                               # the default of earlier versions: nothing to say
        elif k == "HALFCELL_DRT":
            if v is not False:
                continue
            given = out.get("ANALYSE", "all")
            if given in (None, "", "all"):
                import sys as _sys
                _eng = str(PROJECT_ROOT / "engine")
                if _eng not in _sys.path:
                    _sys.path.insert(0, _eng)
                import analysis_parts as _parts
                out["ANALYSE"] = [p for p in _parts.PARTS if p != "drt"]
                note = "HALFCELL_DRT: false is now ANALYSE without drt"
        elif k in ("GROUPS_TO_MAKE", "INCLUDE_ADVANCED", "RESTYLE_FIG60"):
            if v in ("all", True, None):
                continue                               # the default: nothing was asked for
        elif k == "HALFCELL_FE_SETTLE_MIN" and v is None:
            continue
        elif k == "HALFCELL_FE_GRACE_MIN" and v == 1.0:
            continue
        notes.append(note)
    notes.extend(_renumber_figures(out))
    return out, notes


def _figure_guide():
    import sys as _sys
    _eng = str(PROJECT_ROOT / "engine")
    if _eng not in _sys.path:
        _sys.path.insert(0, _eng)
    import figure_guide
    return figure_guide


def _renumber_figures(options: dict) -> list[str]:
    """Figures are numbered by topic since 2.1. The names of earlier versions
    in ONLY_FIGURES, SKIP_FIGURES and SKIP_FIGURE_PREFIXES are replaced, in
    `options`, by what those figures are called now. Returns the notes."""
    notes = []
    FG = None
    for key in ("ONLY_FIGURES", "SKIP_FIGURES", "SKIP_FIGURE_PREFIXES"):
        given = options.get(key)
        if not given or isinstance(given, str) or not isinstance(given, (list, tuple)):
            continue
        FG = FG or _figure_guide()
        new, said = [], []
        for item in given:
            now = FG.current_prefixes(str(item)) if key == "SKIP_FIGURE_PREFIXES" else [FG.current_name(str(item))]
            if now != [str(item)]:
                said.append(f"{item} is now {', '.join(now)}")
            new.extend(n for n in now if n not in new)
        if said:
            options[key] = new
            notes.append(f"{key}: figures are numbered by topic since version 2.1 ({'; '.join(said)})")
    return notes


def selector_word(value):
    """A choice of spectra as the engine reads it: `off` typed without quotes is
    false to YAML (and `on` true), which is given back as the word."""
    if isinstance(value, bool):
        return "representative" if value else "off"
    return value


def plain_selectors(values: dict) -> dict:
    """`values` with every choice of spectra that YAML read as true/false put
    back as a word (in place)."""
    for k in SPECTRUM_SELECTORS:
        if isinstance(values.get(k), bool):
            values[k] = selector_word(values[k])
    return values


def load(path: str | Path | None = None, notes: list | None = None) -> dict:
    """Defaults overlaid with the options in `path` (if given). Raises
    ConfigError on unknown names; run `check()` for value problems. Options of
    earlier versions are read as `modernise` says; pass a list as `notes` to
    be told which."""
    values = load_defaults()
    if path:
        user, said = modernise(flatten(_read_yaml(Path(path)), str(path)))
        if notes is not None:
            notes.extend(said)
        unknown = [k for k in user if k not in values]
        if unknown:
            msgs = []
            for k in unknown:
                close = difflib.get_close_matches(k, values, n=1)
                msgs.append(f"  • {k}" + (f"  (did you mean {close[0]}?)" if close else ""))
            raise ConfigError(f"{path}: unknown option name(s):\n" + "\n".join(msgs))
        values.update(user)
    return plain_selectors(values)


# ─────────────────────────────────────────────────────────────────
#  Checking
# ─────────────────────────────────────────────────────────────────
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _type_name(v) -> str:
    return {bool: "true/false", int: "a number", float: "a number", str: "text",
            list: "a list", dict: "a mapping"}.get(type(v), type(v).__name__)


def check(values: dict, *, check_paths: bool = True) -> CheckResult:
    """Look for settings that would make the analysis fail or mislead."""
    res = CheckResult()
    defaults = load_defaults()
    E, W = res.errors.append, res.warnings.append

    # 1. types follow default.yaml (a null default accepts anything)
    for k, v in values.items():
        d = defaults.get(k)
        if d is None or v is None:
            continue
        if isinstance(d, bool) or isinstance(v, bool):
            if type(d) is not type(v) and not isinstance(d, str):
                E(f"{k}: expected {_type_name(d)}, got {v!r}")
        elif _is_num(d) and not _is_num(v):
            E(f"{k}: expected a number, got {v!r}")
        elif isinstance(d, list) and not isinstance(v, (list, str)):
            E(f"{k}: expected a list like {d!r}, got {v!r}")
        elif isinstance(d, dict) and not isinstance(v, dict):
            E(f"{k}: expected a mapping, got {v!r}")

    # 2. fixed choices
    for k, allowed in CHOICES.items():
        if k in values and values[k] is not None and values[k] not in allowed:
            E(f"{k}: '{values[k]}' is not one of {allowed}")

    g = values.get
    # which parts of the analysis to make
    import sys as _sys0
    _eng0 = str(PROJECT_ROOT / "engine")
    if _eng0 not in _sys0.path:
        _sys0.path.insert(0, _eng0)
    import analysis_parts as _parts
    _bad = _parts.unknown(g("ANALYSE"))
    if _bad:
        E(f"ANALYSE: {', '.join(_bad)} is not a part of the analysis. Use all, or a list of: "
          f"{', '.join(_parts.PARTS)}.")
    elif g("ANALYSE") not in (None, "", "all") and not _parts.normalise(g("ANALYSE")):
        E("ANALYSE: no part is chosen, so the run would make nothing. Use all, or a list of: "
          f"{', '.join(_parts.PARTS)}.")
    # 3. physical / logical sanity
    if _is_num(g("ELECTRODE_AREA_CM2")) and g("ELECTRODE_AREA_CM2") <= 0:
        E("ELECTRODE_AREA_CM2 must be above 0.")
    if _is_num(g("TEMPERATURE_C")) and not -30 <= g("TEMPERATURE_C") <= 200:
        W(f"TEMPERATURE_C = {g('TEMPERATURE_C')} °C looks unusual.")
    cal = g("GC_CALIBRATION")
    if cal not in (None, "", "manual", "auto"):
        from . import calibration
        if not isinstance(cal, str) or calibration.get(cal) is None:
            known = ", ".join(s["id"] for s in calibration.sets()[:8]) or "none yet"
            E(f"GC_CALIBRATION: '{cal}' is not manual, auto or a calibration set in "
              f"config/calibrations/ (sets: {known}).")
    if _is_num(g("GC_DELAY_MIN")) and not 0 <= g("GC_DELAY_MIN") <= 60:
        E(f"GC_DELAY_MIN = {g('GC_DELAY_MIN')} min: use 0 to 60 (tubing volume / outlet flow).")
    for k in ("U_FLOW_METER_PCT", "U_GC_CALIBRATION_PCT", "U_CURRENT_PCT"):
        if _is_num(g(k)) and not 0 <= g(k) <= 50:
            E(f"{k} = {g(k)}: a relative standard uncertainty in percent, 0 to 50.")
    for it in g("QC_EXCLUDE_POINTS") or []:
        t = it.get("time") if isinstance(it, dict) else str(it).partition("|")[0]
        try:
            import pandas as _pd
            bad = _pd.isna(_pd.to_datetime(str(t).strip(), errors="coerce"))
        except Exception:
            bad = True
        if bad:
            E(f"QC_EXCLUDE_POINTS: cannot read the time in {it!r}; write it like "
              f'{{time: "2026-07-07 14:32:10", reason: "why"}}.')
    for it in g("QC_AVERAGE_POINTS") or []:
        try:
            import pandas as _pd
            bad = not isinstance(it, dict) or _pd.isna(_pd.to_datetime(str(it.get("time")).strip(),
                                                                       errors="coerce"))
        except Exception:
            bad = True
        if bad:
            E(f"QC_AVERAGE_POINTS: cannot read {it!r}; write it like "
              f'{{time: "2026-07-07 14:32:10", use: true, reason: "why"}}.')
    if g("LIQUID_PRODUCTS"):
        try:
            import sys as _sys
            _eng = str(PROJECT_ROOT / "engine")
            if _eng not in _sys.path:
                _sys.path.insert(0, _eng)
            import edra_products as _prod
            import numpy as _np

            def _n(v):
                try:
                    return float(v) if _np.isfinite(float(v)) else None
                except (TypeError, ValueError):
                    return None
            if not isinstance(g("LIQUID_PRODUCTS"), list):
                E("LIQUID_PRODUCTS: a list is expected, e.g. - {product: ethanol, fe_pct: 12}.")
            else:
                for it in g("LIQUID_PRODUCTS"):
                    if not isinstance(it, dict) or not str(it.get("product") or "").strip():
                        E(f"LIQUID_PRODUCTS: {it!r} needs a product name, e.g. "
                          f"{{product: ethanol, fe_pct: 12}}.")
                        continue
                    nm = it["product"]
                    if _prod.liquid(nm) is None and (_n(it.get("electrons")) is None or _n(it.get("carbons")) is None):
                        E(f"LIQUID_PRODUCTS: '{nm}' is not a product the app knows; add its electrons "
                          f"per molecule and carbon atoms (electrons:, carbons:).")
                    have = (_n(it.get("fe_pct")) is not None or _n(it.get("amount_umol")) is not None
                            or (_n(it.get("conc_mM")) is not None and _n(it.get("volume_mL")) is not None))
                    if not have:
                        E(f"LIQUID_PRODUCTS: {nm} needs fe_pct, amount_umol, or conc_mM and volume_mL.")
        except ImportError:
            pass
    one = g("OUTLET_FLOW_SINGLE_SCCM")
    if one not in (None, "") and not (_is_num(one) and 0 < one < 100000):
        E(f"OUTLET_FLOW_SINGLE_SCCM = {one!r}: give the outlet flow as one positive number in sccm "
          f"(mL/min), or leave it blank.")
    vm = g("MOLAR_VOLUME_L_MOL")
    if _is_num(vm) and not 20 <= vm <= 30:
        E(f"MOLAR_VOLUME_L_MOL = {vm}: a gas near room conditions has 22.4-25.5 L/mol "
          f"(24.2 at 22 °C, 24.47 at 25 °C).")
    for k, lo_, hi_ in (("MFC_REF_TEMP_C", -5, 40), ("OUTLET_WATER_TEMP_C", 0, 95)):
        if _is_num(g(k)) and not lo_ <= g(k) <= hi_:
            E(f"{k} = {g(k)} °C is outside {lo_}-{hi_} °C.")
    if _is_num(g("MFC_GAS_FACTOR")) and not 0.1 <= g("MFC_GAS_FACTOR") <= 5:
        E("MFC_GAS_FACTOR must be between 0.1 and 5 (1 = the MFC is calibrated for CO2).")
    if _is_num(g("QC_CLOSURE_TOL_PCT")) and g("QC_CLOSURE_TOL_PCT") <= 0:
        E("QC_CLOSURE_TOL_PCT must be above 0.")
    for k in ("ANOLYTE_CONC_M", "ANOLYTE_VOLUME_ML"):
        if _is_num(g(k)) and g(k) < 0:
            E(f"{k} cannot be negative.")
    if g("ANOLYTE_TYPE") == "KOH" and _is_num(g("ANOLYTE_CONC_M")) and g("ANOLYTE_CONC_M") < 0.01:
        W(f"ANOLYTE_CONC_M = {g('ANOLYTE_CONC_M')} mol/L is very dilute for a KOH anolyte.")
    sr = g("SCAN_RATES")
    if isinstance(sr, list) and (not sr or not all(_is_num(x) and x > 0 for x in sr)):
        E("SCAN_RATES must be a list of positive numbers in mV/s, e.g. [10, 20, 50].")
    for k in ("GC_SLOPE_CO", "GC_SLOPE_H2", "GC_SLOPE_CO2", "GC_SLOPE_CH4", "GC_SLOPE_C2H4"):
        if _is_num(g(k)) and g(k) <= 0:
            E(f"{k} must be above 0.")
    hw = g("ADM_FILTER_HALF_WIDTH_SCCM")
    if _is_num(hw) and hw <= 0:
        E("ADM_FILTER_HALF_WIDTH_SCCM must be above 0.")
    lo, hi = g("ADM_FILTER_LOW"), g("ADM_FILTER_HIGH")
    if g("ADM_FILTER_MODE") == "fixed" and _is_num(lo) and _is_num(hi) and lo >= hi:
        W(f"ADM_FILTER_LOW ({lo}) is not below ADM_FILTER_HIGH ({hi}) sccm, so no "
          f"flow reading can pass the filter. The FE calculation then uses the "
          f"median of ALL readings in the baseline window (the filter is "
          f"effectively off). If you meant to keep {min(lo, hi)}-{max(lo, hi)} sccm, "
          f"swap the two values.")
    a, b = g("ADM_BASELINE_START_MIN"), g("ADM_BASELINE_END_MIN")
    if _is_num(a) and _is_num(b) and a <= b:
        E(f"ADM_BASELINE_START_MIN ({a}) must be larger than ADM_BASELINE_END_MIN ({b}): "
          f"the window runs from {a} to {b} minutes before each GC injection.")
    for k in ("TIME_WINDOW_MINUTES", "CO2_BASELINE_WINDOW_H"):
        v = g(k)
        if v is None:
            continue
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v)):
            E(f"{k}: use null or a pair [start, end], e.g. [0, 120].")
        elif v[0] >= v[1]:
            E(f"{k}: start ({v[0]}) must be before end ({v[1]}).")
    dpi = g("IMAGE_DPI")
    if _is_num(dpi) and not 50 <= dpi <= 1200:
        W(f"IMAGE_DPI = {dpi}: 200 is normal on screen, 600 for print.")
    # half-cell
    for k in ("HALFCELL_IR_APPLIED_FRACTION", "HALFCELL_IR_CORRECT_FRACTION"):
        if _is_num(g(k)) and not 0 <= g(k) <= 1:
            E(f"{k} must be between 0 and 1.")
    ru = g("HALFCELL_RU_SOURCE")
    if ru is not None and not (ru in ("nearest", "median") or (_is_num(ru) and ru > 0)):
        E('HALFCELL_RU_SOURCE: use "nearest", "median" or a resistance in ohm.')
    if _is_num(g("HALFCELL_AREA_CM2")) and g("HALFCELL_AREA_CM2") <= 0:
        E("HALFCELL_AREA_CM2 must be above 0 (or null to use ELECTRODE_AREA_CM2).")
    if _is_num(g("HALFCELL_PH")) and not -1 <= g("HALFCELL_PH") <= 15:
        E(f"HALFCELL_PH = {g('HALFCELL_PH')} is outside 0-14.")
    for k in ("LSV_ONSET_J_MA_CM2", "TAFEL_J_RANGE_MA_CM2"):
        v = g(k)
        if v is not None and not (isinstance(v, (list, tuple)) and v
                                  and all(_is_num(x) and x > 0 for x in v)):
            E(f"{k}: use a list of positive current densities, e.g. [1, 10].")
    ex = g("QC_EXCLUDE")
    allowed = {"low_flow", "fe_over_max", "settling", "stale_current", "no_flow", "no_current"}
    if ex is not None and (not isinstance(ex, list) or set(ex) - allowed):
        E(f"QC_EXCLUDE: use a list of flags from {sorted(allowed)}, e.g. [low_flow].")
    for k, v in values.items():
        if _is_num(v) and isinstance(v, float) and not math.isfinite(v):
            E(f"{k}: {v} is not a usable number.")

    # 4. files and folders exist
    if check_paths:
        folder = g("EXPERIMENT_FOLDER")
        if not folder:
            E("EXPERIMENT_FOLDER is empty: choose the folder holding one experiment.")
        elif not resolve_path(folder).is_dir():
            E(f"EXPERIMENT_FOLDER not found: {resolve_path(folder)}")
        for k in FILE_KEYS:
            if g(k) and not resolve_file(g(k), folder).is_file():
                E(f"{k} not found: {resolve_file(g(k), folder)}"
                  + ("" if Path(str(g(k))).is_absolute() or not folder else
                     f" (and no file of that name in the experiment folder {resolve_path(folder)})"))
        for k in ("EC_FOLDER", "NOVA_FOLDER"):
            if g(k) and not resolve_path(g(k)).is_dir():
                E(f"{k} not found: {resolve_path(g(k))}")
    return res


def resolve_path(p: str | Path) -> Path:
    """Relative paths are read from the project folder. Windows paths keep
    working on Windows; elsewhere they are left as typed."""
    p = Path(str(p).strip().strip('"').strip("'"))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


FILE_KEYS = ("ADM_FILE", "MFC_FILE", "COND_FILE", "PH_FILE", "GC_FILE")


def resolve_file(p: str | Path, folder: str | Path | None) -> Path:
    """One of the data-file options. A full path is used as it is. A file name
    (or relative path) is the file of that name in the experiment folder when
    there is one, so "ADM 2.xlsx" means the file next to the other data; if
    there is none it is read from the project folder, as other paths are."""
    q = Path(str(p).strip().strip('"').strip("'"))
    if q.is_absolute():
        return q
    if folder:
        inside = resolve_path(folder) / q
        if inside.is_file():
            return inside
    return PROJECT_ROOT / q


# ─────────────────────────────────────────────────────────────────
#  Handing settings to the engine
# ─────────────────────────────────────────────────────────────────
def to_engine(values: dict) -> dict:
    """The exact objects the engine modules expect (tuples where they always
    had tuples, absolute paths, the colour alias)."""
    out = dict(values)
    for k in TUPLE_KEYS:
        if isinstance(out.get(k), list):
            out[k] = tuple(out[k])
    for k in TUPLE_ITEM_KEYS:
        if isinstance(out.get(k), list):
            out[k] = [tuple(x) if isinstance(x, list) else x for x in out[k]]
    for k in PATH_KEYS:
        if out.get(k):
            out[k] = str(resolve_file(out[k], values.get("EXPERIMENT_FOLDER")) if k in FILE_KEYS
                         else resolve_path(out[k]))
    out["OSC_BAND_COLORS"] = out.get("PUBLICATION_COLORS")
    return out


def load_for_engine(path: str | Path | None) -> dict:
    """Used by engine/settings.py. Stops with a clear message if the settings
    have errors, because the engine modules would otherwise fall back to their
    own built-in defaults without saying so."""
    notes: list[str] = []
    values = load(path, notes)
    res = check(values, check_paths=False)
    if res.errors:
        raise ConfigError("The settings have problems:\n  • " + "\n  • ".join(res.errors))
    out = to_engine(values)
    out["SETTINGS_NOTES"] = notes          # options of an earlier version that were renamed or left out
    return out


# ─────────────────────────────────────────────────────────────────
#  Writing
# ─────────────────────────────────────────────────────────────────
def changed_from_defaults(values: dict) -> dict:
    d = load_defaults()
    return {k: v for k, v in values.items() if k not in MANAGED and d.get(k) != v}


def diff(a: dict, b: dict) -> list[tuple[str, object, object]]:
    """Options whose value differs between two complete settings dicts, as
    (name, value in a, value in b). File locations and the options the app
    fills in for each run are left out: they differ between any two runs."""
    out = []
    for k in sorted(set(a) | set(b), key=lambda k: (list(SECTIONS).index(section_of(k))
                                                    if section_of(k) in SECTIONS else 99, k)):
        if k in PATH_KEYS or k in MANAGED:
            continue
        if a.get(k) != b.get(k):
            out.append((k, a.get(k), b.get(k)))
    return out


def save(values: dict, path: str | Path, *, only_changes: bool = False,
         header: str | None = None) -> Path:
    """Write settings as sectioned YAML. With only_changes, just the options
    that differ from default.yaml (a compact preset)."""
    data = changed_from_defaults(values) if only_changes else dict(values)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(nest(data), sort_keys=False, allow_unicode=True,
                          width=100, default_flow_style=None)
    if header:
        text = "".join(f"# {ln}\n" if ln else "#\n" for ln in header.splitlines()) + "\n" + text
    path.write_text(text, encoding="utf-8")
    return path


# ─────────────────────────────────────────────────────────────────
#  how much to analyse: quick, standard, detailed
# ─────────────────────────────────────────────────────────────────
ANALYSIS_DIR = PRESET_DIR.parent / "analysis"
DEPTHS = ("Quick", "Standard", "Detailed")
DEPTH_HELP = {
    "Quick": "The main results in the shortest time: main figures only, no workbooks, no method checks, "
             "and on a long series of impedance spectra every fourth spectrum.",
    "Standard": "The usual analysis: every spectrum is fitted, the method checks and the workbooks are made, "
                "the main figures are drawn.",
    "Detailed": "Everything: all figures, the peak deconvolution of the DRT for the first, middle and last "
                "spectrum, and both videos. Allow a minute or two more than Standard. The credible bands of the "
                "DRT and the scan of the regularisation parameter are off at every depth; switch them on under "
                "Settings when you want them.",
}


def analysis_presets() -> dict[str, dict]:
    """The options each depth sets: {'Quick': {...}, 'Standard': {...}, 'Detailed': {...}}.
    Quick and Detailed are the files in config/analysis; Standard is the default
    of every option either of them touches."""
    out = {}
    for name in ("Quick", "Detailed"):
        p = ANALYSIS_DIR / f"{name.lower()}.yaml"
        out[name] = flatten(_read_yaml(p), source=p.name) if p.is_file() else {}
    defaults = load_defaults()
    keys = sorted(set(out["Quick"]) | set(out["Detailed"]))
    out["Standard"] = {k: defaults.get(k) for k in keys}
    return {d: out[d] for d in DEPTHS}


def analysis_depth(values: dict) -> str:
    """Which depth the settings are at now: 'Quick', 'Standard', 'Detailed', or
    'Custom' when the options of the presets were changed one by one."""
    presets = analysis_presets()
    keys = presets["Standard"].keys()
    for name in ("Standard", "Quick", "Detailed"):
        full = {**presets["Standard"], **presets[name]}
        if all(values.get(k) == full[k] for k in keys):
            return name
    return "Custom"


def apply_analysis_depth(values: dict, depth: str) -> dict:
    """The settings with the options of that depth set (all other options untouched)."""
    presets = analysis_presets()
    if depth not in presets:
        raise ConfigError(f"Unknown analysis depth {depth!r}; choose one of {', '.join(DEPTHS)}.")
    return {**values, **presets["Standard"], **presets[depth]}


def list_presets() -> list[Path]:
    PRESET_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(PRESET_DIR.glob("*.yaml"))
