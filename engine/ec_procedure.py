"""The electrochemical procedure of an experiment, read from its potentiostat files.

One description for every kind of experiment (full cell or half-cell, constant
current or constant potential, EC-Lab or NOVA): an ordered list of STEPS, each
with what the potentiostat controlled (current, potential, nothing), at which
level and for how long, whether an impedance spectrum or a voltammogram was
taken, and how often the step was repeated. Everything else that needs to know
"what was done" asks this module: the schematic on the Data page, the choice of
the analyses a run makes, and the words of the methods text.

    proc = ec_procedure.read(mpt_files, area_cm2=5.0)
    proc.steps            -> [Step, ...] in the order they were run
    proc.blocks           -> [(first, last, repeats), ...]  loops of the method
    proc.contents()       -> what there is to analyse (load, impedance, CVs ...)
    proc.sentence()       -> the procedure in words
    proc.to_dict()        -> plain data (JSON)

EC-Lab writes all of this into the header of each .mpt file (the technique, its
table of parameters, when it started, and the point range of every repetition),
so the header is read and, for the times, two columns of the data. Files
written by the NOVA reader (nova_import) carry the same header fields.

No other module of the engine is imported here, so the app can call it on a
folder before anything is analysed.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

import numpy as np

# The techniques, by the name the instrument writes in the file:
#   (code, kind, control). kind is what the step IS for the analysis:
#   rest       nothing applied (open circuit)
#   hold       a constant current or potential (one level or a staircase)
#   impedance  an impedance spectrum, at open circuit or on top of a held level
#   sweep      a voltammogram (cyclic or linear)
TECHNIQUES = {
    "open circuit voltage": ("OCV", "rest", "open circuit"),
    "chronopotentiometry": ("CP", "hold", "current"),
    "chronoamperometry / chronocoulometry": ("CA", "hold", "potential"),
    "chronoamperometry": ("CA", "hold", "potential"),
    "galvano electrochemical impedance spectroscopy": ("GEIS", "impedance", "current"),
    "potentio electrochemical impedance spectroscopy": ("PEIS", "impedance", "potential"),
    "cyclic voltammetry advanced": ("CVA", "sweep", "potential"),
    "cyclic voltammetry": ("CV", "sweep", "potential"),
    "linear sweep voltammetry": ("LSV", "sweep", "potential"),
    "constant current": ("CC", "hold", "current"),
    "constant voltage": ("CV_hold", "hold", "potential"),
}
BY_CODE = {v[0]: v for v in TECHNIQUES.values()}
BY_CODE.update({"CV": ("CV", "sweep", "potential"), "ZIR": ("ZIR", "impedance", "potential")})
_NAME_CODE = re.compile(r"_(\d{2,3})_([A-Za-z]{2,5})_")
_KEY_VALUE = re.compile(r"^[^:\t]{1,48} : ")              # "Run on channel : 1": a header line, not a parameter row

# plain names, for the schematic and the methods text
PLAIN = {"rest": "Rest at open circuit", "hold": "Hold", "impedance": "Impedance", "sweep": "Voltammetry"}


@dataclass
class Level:
    """One set point of a step: a current (mA) or a potential (V) and how long it was asked for."""
    value: float
    unit: str                      # "mA" or "V"
    duration_s: float | None = None
    versus: str = ""               # for a potential: "Ref", "Eoc", ... as the method says


@dataclass
class Step:
    number: int                    # place in the method (from the file name; the order otherwise)
    code: str                      # OCV, CP, CA, GEIS, PEIS, CVA, LSV ...
    name: str                      # the technique as the instrument names it
    kind: str                      # rest | hold | impedance | sweep
    control: str                   # current | potential | open circuit
    file: str = ""
    levels: list = field(default_factory=list)          # [Level]
    hold_before_s: float | None = None                  # impedance: time at the level before the sweep starts
    f_max_hz: float | None = None
    f_min_hz: float | None = None
    points_per_decade: float | None = None
    amplitude: str = ""                                 # "10 mA" / "10 mV"
    scan_rates_mV_s: list = field(default_factory=list)
    e_limits_V: list = field(default_factory=list)      # sweep: the vertices, as written
    repeats: int = 1                                    # how many times the step was recorded (loops of the method)
    sweeps: int = 0                                     # impedance: spectra recorded in all repeats together
    start: datetime | None = None
    end: datetime | None = None
    repeat_times: list = field(default_factory=list)    # [(start, end)] of every repeat
    mean_current_mA: float | None = None                # measured, over the step (None where not recorded)
    mean_potential_V: float | None = None
    points: int = 0

    # ── derived ──
    @property
    def duration_s(self) -> float | None:
        if self.repeat_times:
            return float(sum((b - a).total_seconds() for a, b in self.repeat_times))
        if self.start and self.end:
            return float((self.end - self.start).total_seconds())
        return None

    @property
    def under_load(self) -> bool:
        """True when the step drives a current through the cell: a current hold,
        an impedance spectrum on a current, or a potential hold away from open circuit."""
        if self.kind == "rest" or self.kind == "sweep":
            return False
        if self.control == "current":
            return any(abs(lv.value) > 0 for lv in self.levels) or self._measured_current()
        if self.control == "potential":
            away = any(str(lv.versus).lower() not in ("eoc", "ocv", "ectrl", "") or abs(lv.value) > 1e-9
                       for lv in self.levels if str(lv.versus).lower() != "eoc" or abs(lv.value) > 1e-9)
            return bool(away and self.levels) or (self.kind == "hold" and self._measured_current())
        return False

    def _measured_current(self) -> bool:
        return self.mean_current_mA is not None and abs(self.mean_current_mA) > 0.5

    def level_text(self, area_cm2: float | None = None) -> str:
        """The set point(s) in words: '100 mA cm⁻²', '10 → 100 mA cm⁻² in 5 steps', '−1.0 V vs Ref'."""
        if not self.levels:
            return ""
        unit = self.levels[0].unit
        vals = [lv.value for lv in self.levels]
        if unit == "mA":
            if area_cm2:
                vals, unit = [abs(v) / float(area_cm2) for v in vals], "mA cm⁻²"
            else:
                vals = [abs(v) for v in vals]
        vs = f" vs {self.levels[0].versus}" if self.levels[0].versus and self.levels[0].unit == "V" else ""
        if len(vals) == 1:
            return f"{_num(vals[0])} {unit}{vs}"
        return f"{_num(vals[0])} → {_num(vals[-1])} {unit}{vs} in {len(vals)} steps"

    def title(self) -> str:
        """A short name of the step for a block of the schematic."""
        if self.kind == "rest":
            return "Rest"
        if self.kind == "hold":
            if len(self.levels) > 1:
                return "Current steps" if self.control == "current" else "Potential steps"
            return "Constant current" if self.control == "current" else "Constant potential"
        if self.kind == "impedance":
            if self.under_load:
                return "Hold + impedance" if (self.hold_before_s or 0) >= 60 or self.sweeps > max(1, self.repeats) \
                    else "Impedance"
            return "Impedance at open circuit"
        if self.kind == "sweep":
            return "Linear sweep" if self.code == "LSV" else "Cyclic voltammetry"
        return self.name


@dataclass
class Procedure:
    steps: list = field(default_factory=list)            # [Step], in the order they were run
    blocks: list = field(default_factory=list)           # [(first_index, last_index, repeats)] over self.steps
    source: str = "EC-Lab"
    area_cm2: float | None = None
    notes: list = field(default_factory=list)

    # ── what there is ──
    def of_kind(self, kind: str) -> list:
        return [s for s in self.steps if s.kind == kind]

    def contents(self) -> dict:
        """What the procedure holds, as the analysis needs to know it."""
        load = [s for s in self.steps if s.under_load]
        imp = self.of_kind("impedance")
        sweeps = self.of_kind("sweep")
        cv = [s for s in sweeps if s.code != "LSV"]
        n_spectra = sum(max(s.sweeps, s.repeats) for s in imp)
        on_load = [s for s in imp if s.under_load]
        longest = max((max(s.sweeps, s.repeats) for s in on_load), default=0)
        return {
            "load": bool(load),
            "galvanostatic": any(s.control == "current" for s in load),
            "potentiostatic": any(s.control == "potential" for s in load),
            "holds": len([s for s in load if s.kind == "hold"]),
            "impedance_spectra": int(n_spectra),
            "impedance_under_load": int(sum(max(s.sweeps, s.repeats) for s in on_load)),
            "impedance_at_open_circuit": int(n_spectra - sum(max(s.sweeps, s.repeats) for s in on_load)),
            "longest_impedance_series": int(longest),
            # spectra taken by a galvanostatic technique, also where the file does not
            # say at which current (NOVA does not export it)
            "galvanostatic_impedance": int(sum(max(s.sweeps, s.repeats) for s in imp if s.control == "current")),
            "levels_with_impedance": len({round(lv.value, 6) for s in on_load for lv in s.levels}),
            "cv_series": int(sum(s.repeats for s in cv)),
            "cv_scan_rates": sorted({r for s in cv for r in s.scan_rates_mV_s}),
            "lsv": int(sum(s.repeats for s in sweeps if s.code == "LSV")),
            "rests": len(self.of_kind("rest")),
            "repeated_block": max((r for _, _, r in self.blocks), default=1),
        }

    def cell(self) -> str:
        """'potentiostatic' when the load is set by potential only (the usual
        half-cell experiment), 'galvanostatic' when by current, 'mixed', or
        'none' when nothing drives the cell."""
        c = self.contents()
        if c["galvanostatic"] and c["potentiostatic"]:
            return "mixed"
        if c["galvanostatic"]:
            return "galvanostatic"
        if c["potentiostatic"]:
            return "potentiostatic"
        return "none"

    def cell_type(self) -> tuple:
        """('half' | 'full', why): what the recorded potential most likely is.
        A cell whose load is set by potential only, or which is only swept, is
        taken as a half-cell (one electrode against a reference), since that
        is how one is run; a cell driven by current as a full cell. The option
        CELL overrides this."""
        c = self.contents()
        if c["potentiostatic"] and not c["galvanostatic"]:
            return "half", "the load is set by potential only"
        if not c["load"] and c["lsv"]:
            return "half", "linear sweeps and no hold under load"
        if c["load"]:
            return "full", "the load is set by current"
        return "full", "no step puts the cell under load"

    def plan(self) -> dict:
        """What the analysis makes of this experiment. There is one analysis
        for every procedure: each hold, impedance spectrum, voltammogram and
        sweep is worked out in the same way, and the results are drawn against
        the level that was set. This says, from what the procedure contains:

        cell    'half' or 'full' (see cell_type; the option CELL overrides it)
        level   what the results are drawn against: 'current', 'potential',
                or 'none' when nothing drives the cell
        why     the two in a sentence
        parts   {part: reason it cannot be made, or ''}  (parts as in analysis_parts)
        """
        c = self.contents()
        cell, cell_why = self.cell_type()
        level = "potential" if cell == "half" else ("current" if c["load"] else "none")
        have = [w for w, n in (("holds", c["holds"]), ("impedance spectra", c["impedance_spectra"]),
                               ("voltammograms", c["cv_series"]), ("linear sweeps", c["lsv"]),
                               ("rests at open circuit", c["rests"])) if n]
        listed = (", ".join(have[:-1]) + " and " + have[-1]) if len(have) > 1 else (have[0] if have else "")
        why = (("Half-cell" if cell == "half" else "Full cell") + f" ({cell_why})"
               + (f": the {listed} are each analysed" if listed else "")
               + (f", and the results are drawn against the {'potential' if level == 'potential' else 'current density'}"
                  if listed and level != "none" else "")
               + (". A level measured again and again is also followed over time." if c["impedance_under_load"] else "."))
        no_load = "" if c["load"] else "no step drives a current through the cell"
        parts = {
            "fe": no_load,
            "carbon": no_load,
            "voltage": "" if c["load"] or c["lsv"] else "the procedure has no hold under load and no sweep",
            "ocv": "" if c["rests"] else "the procedure has no rest at open circuit",
            "cv": "" if c["cv_series"] else "the procedure has no cyclic voltammogram",
            "impedance": "" if c["impedance_spectra"] else "the procedure has no impedance spectrum",
            "drt": "" if c["impedance_spectra"] else "the procedure has no impedance spectrum",
            "anolyte": "",
        }
        return dict(cell=cell, level=level, why=why, parts=parts)

    def headline(self) -> str:
        """What drives the cell, in a word or two, for a number card ("Controlled by ...")."""
        return {"galvanostatic": "Current", "potentiostatic": "Potential",
                "mixed": "Both", "none": "No load"}[self.cell()]

    # ── in words ──
    def groups(self) -> list:
        """The steps as the schematic and the text show them: [(kind, first, last, repeats)].
        kind 'loop' = a block of the method that was repeated; 'stairs' = neighbouring
        steps of one technique that differ only in their level (a current staircase
        with an impedance spectrum on every level); 'step' = one step."""
        out, i = [], 0
        inside = {a: (b, r) for a, b, r in self.blocks}
        while i < len(self.steps):
            if i in inside:
                b, r = inside[i]
                out.append(("loop", i, b, r))
                i = b + 1
                continue
            j = i
            while (j + 1 < len(self.steps) and (j + 1) not in inside
                   and _same_but_level(self.steps[i], self.steps[j + 1])):
                j += 1
            out.append(("stairs" if j > i else "step", i, j, 1))
            i = j + 1
        return out

    def lines(self) -> list:
        """One line per step, staircase or loop, for a list under the schematic."""
        out = []
        for kind, a, b, r in self.groups():
            if kind == "loop":
                parts = "; ".join(self._phrase(s, in_loop=True) for s in self.steps[a:b + 1])
                out.append(f"Repeated {r} times: {parts}")
            elif kind == "stairs":
                out.append(self._stairs_phrase(self.steps[a:b + 1]))
            else:
                out.append(self._phrase(self.steps[a]))
        return out

    def _stairs_phrase(self, steps: list) -> str:
        first = steps[0]
        vals = [abs(lv.value) / (self.area_cm2 or 1.0) if lv.unit == "mA" else lv.value
                for s in steps for lv in s.levels[:1]]
        unit = ("mA cm⁻²" if self.area_cm2 else "mA") if first.control == "current" else \
            "V" + (f" vs {first.levels[0].versus}" if first.levels and first.levels[0].versus else "")
        seq = ", ".join(_num(v) for v in vals)
        each = _dur(np.median([s.duration_s for s in steps if s.duration_s])) if any(s.duration_s for s in steps) else ""
        what = "current" if first.control == "current" else "potential"
        if first.kind == "impedance":
            rng = f" ({_freq(first.f_max_hz)} to {_freq(first.f_min_hz)})" if first.f_max_hz and first.f_min_hz else ""
            held = f", each held for {each}" if each else ""
            return f"{len(steps)} {what} levels ({seq} {unit}){held} with an impedance spectrum{rng} on each"
        return f"{len(steps)} {what} levels ({seq} {unit})" + (f", {each} each" if each else "")

    def sentence(self) -> str:
        return ". ".join(_cap(x) for x in self.lines()) + ("." if self.steps else "")

    def _phrase(self, s: Step, in_loop: bool = False) -> str:
        dur = s.duration_s
        if dur is not None and s.repeats > 1:
            dur = dur / s.repeats
        t = f" for {_dur(dur)}" if dur and dur >= 1 and s.kind in ("rest", "hold") else ""
        lv = s.level_text(self.area_cm2)
        if s.kind == "rest":
            return f"rest at open circuit{t}"
        if s.kind == "hold":
            what = "constant current" if s.control == "current" else "constant potential"
            return f"{what} at {lv}{t}" if lv else f"{what}{t}"
        if s.kind == "impedance":
            rng = f" ({_freq(s.f_max_hz)} to {_freq(s.f_min_hz)})" if s.f_max_hz and s.f_min_hz else ""
            n = max(s.sweeps, s.repeats)
            per = n / max(s.repeats, 1)
            many = f"{_num(per)} impedance spectra" if per >= 2 else "an impedance spectrum"
            if s.under_load:
                if dur and (s.hold_before_s or 0) >= 60 and per < 2:
                    return f"{lv} held for {_dur(dur)}, then {many}{rng}"
                held = f" held for {_dur(dur)}" if dur and per >= 2 else ""
                return f"{many}{rng} at {lv}{held}"
            return f"{many}{rng} at open circuit"
        if s.kind == "sweep":
            if s.code == "LSV":
                r = f" at {_num(s.scan_rates_mV_s[0])} mV s⁻¹" if s.scan_rates_mV_s else ""
                return f"a linear sweep{r}"
            r = ""
            if s.scan_rates_mV_s:
                a, b = min(s.scan_rates_mV_s), max(s.scan_rates_mV_s)
                r = f" at {_num(a)} mV s⁻¹" if a == b else f" at {len(s.scan_rates_mV_s)} scan rates ({_num(a)}–{_num(b)} mV s⁻¹)"
            return f"cyclic voltammograms{r}"
        return s.name

    def to_dict(self) -> dict:
        def step(s: Step) -> dict:
            d = asdict(s)
            for k in ("start", "end"):
                d[k] = d[k].isoformat() if d[k] else None
            d["repeat_times"] = [[a.isoformat(), b.isoformat()] for a, b in s.repeat_times]
            d.update(under_load=s.under_load, duration_s=s.duration_s, title=s.title(),
                     level_text=s.level_text(self.area_cm2))
            return d
        return dict(source=self.source, area_cm2=self.area_cm2, cell=self.cell(), headline=self.headline(),
                    contents=self.contents(), plan=self.plan(), blocks=[list(b) for b in self.blocks],
                    groups=[list(g) for g in self.groups()], lines=self.lines(), sentence=self.sentence(),
                    notes=list(self.notes), steps=[step(s) for s in self.steps])


# ─────────────────────────────────────────────────────────────────
#  small helpers
# ─────────────────────────────────────────────────────────────────
def _same_but_level(a: Step, b: Step) -> bool:
    """True for two steps of one technique that differ only in the level they hold."""
    return (a.code == b.code and a.kind in ("hold", "impedance") and a.under_load and b.under_load
            and a.repeats == b.repeats == 1 and len(a.levels) == len(b.levels) == 1
            and a.levels[0].unit == b.levels[0].unit
            and (a.f_max_hz, a.f_min_hz) == (b.f_max_hz, b.f_min_hz))


def _num(v) -> str:
    v = float(v)
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}"
    return f"{v:.3g}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _dur(seconds) -> str:
    s = float(seconds or 0)
    if s < 90:
        return f"{_num(round(s))} s"
    if s < 90 * 60:
        return f"{_num(round(s / 60))} min"
    return f"{s / 3600:.3g} h"


def _freq(hz) -> str:
    hz = float(hz)
    if hz >= 1e6:
        return f"{_num(hz / 1e6)} MHz"
    if hz >= 1e3:
        return f"{_num(hz / 1e3)} kHz"
    return f"{_num(hz)} Hz"


def _float(text):
    try:
        return float(str(text).replace(",", ".").strip())
    except (TypeError, ValueError):
        return None


def _hms(text) -> float | None:
    """'1:28:0.0000' -> seconds."""
    m = re.match(r"^\s*(\d+):(\d+):([\d.,]+)\s*$", str(text))
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3).replace(",", "."))


def _stamp(text) -> datetime | None:
    text = str(text).strip()
    for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S", "%m-%d-%Y %H:%M:%S.%f", "%m-%d-%Y %H:%M:%S",
                "%d/%m/%Y %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


_UNIT = {"a": 1e3, "ma": 1.0, "µa": 1e-3, "ua": 1e-3, "μa": 1e-3, "na": 1e-6,
         "hz": 1.0, "khz": 1e3, "mhz": 1e-3, "µhz": 1e-6, "MHz": 1e6}


def _scale(unit: str, kind: str) -> float:
    """Factor to mA (kind 'I') or Hz (kind 'f'). EC-Lab writes mHz and MHz: case decides."""
    u = str(unit or "").strip()
    if kind == "f":
        if u == "MHz":
            return 1e6
        return _UNIT.get(u.lower(), 1.0)
    return _UNIT.get(u.lower().replace("\xb5", "µ"), 1.0)


# ─────────────────────────────────────────────────────────────────
#  the header of one file
# ─────────────────────────────────────────────────────────────────
def read_header(path: str) -> dict:
    """The header of an EC-Lab text file: technique, start times, the table of
    parameters (every row as a list of values, the latest setting last), the
    point range of each loop, and the column names."""
    with open(path, "rb") as fh:
        raw = fh.read(400_000).decode("latin-1", errors="replace")
    lines = raw.splitlines()
    m = re.search(r"Nb header lines\s*:\s*(\d+)", raw[:2000])
    n = int(m.group(1)) if m else 0
    head = lines[:n] if n else []
    out = dict(path=path, n_header=n, technique="", acquisition=None, started=None, params={}, loops=[],
               columns=[], modified=False)
    if not head:
        return out
    out["columns"] = [c.strip() for c in head[-1].split("\t") if c.strip()]
    # the technique: the first non-empty line after the "Nb header lines" line
    for ln in head[2:8]:
        if ln.strip():
            out["technique"] = ln.strip()
            break
    last_key = ""
    for ln in head[:-1]:
        s = ln.rstrip()
        if s.startswith("Acquisition started on"):
            out["acquisition"] = _stamp(s.split(":", 1)[1])
        elif s.startswith("Technique started on"):
            out["started"] = _stamp(s.split(":", 1)[1])
        elif s.startswith("Modify on"):
            out["modified"] = True
        elif s.startswith("Number of loops"):
            pass
        elif s.startswith("Loop ") and "from point number" in s:
            mm = re.search(r"from point number\s+(\d+)\s+to\s+(\d+)", s)
            if mm:
                out["loops"].append((int(mm.group(1)), int(mm.group(2))))
        elif len(s) > 20 and s[:1].strip() and not _KEY_VALUE.match(s):
            # a row of the parameter table: the name in the first 20 characters,
            # one value per 20 characters after it (one per sequence Ns)
            key = s[:20].strip()
            vals = [s[i:i + 20].strip() for i in range(20, len(s), 20)]
            vals = [v for v in vals if v != ""]
            if not key or not vals:
                continue
            if key == "vs.":                               # belongs to the potential above it
                key = f"{last_key} vs"
            else:
                last_key = key
            out["params"][key] = vals                      # a later "Modify on" block overwrites: the last setting
    return out


def _param(h: dict, *keys):
    for k in keys:
        if k in h["params"]:
            return h["params"][k]
    return None


def _read_columns(path: str, n_header: int, columns: list, wanted: list) -> dict:
    """The wanted columns of the data, as float arrays (missing ones are left out)."""
    idx = {}
    for w in wanted:
        for i, c in enumerate(columns):
            if c == w or (w.endswith("*") and c.startswith(w[:-1])):
                idx[w] = i
                break
    if not idx or not n_header:
        return {}
    import pandas as pd
    try:
        df = pd.read_csv(path, sep="\t", skiprows=n_header, header=None, usecols=sorted(set(idx.values())),
                         encoding="latin-1", dtype=str, na_filter=False, engine="c")
    except Exception:
        return {}
    out = {}
    for w, i in idx.items():
        col = df[i].str.replace(",", ".", regex=False)
        out[w] = pd.to_numeric(col, errors="coerce").to_numpy(float)
    return out


def read_step(path: str, number: int | None = None, with_data: bool = True) -> Step | None:
    """One potentiostat file as a Step (None for a file that is not an EC-Lab text file)."""
    h = read_header(path)
    if not h["n_header"]:                                   # no EC-Lab header: not a file this reader knows
        return None
    base = os.path.basename(path)
    m = _NAME_CODE.search(base)
    name = h["technique"]
    spec = TECHNIQUES.get(name.lower())
    if spec is None and m and m.group(2).upper() in BY_CODE:
        spec = BY_CODE[m.group(2).upper()]
    if spec is None:
        spec = ((m.group(2).upper() if m else name[:6] or "?"), "hold", "unknown")
    code, kind, control = spec
    if number is None:
        number = int(m.group(1)) if m else -1
    s = Step(number=number, code=code, name=name or code, kind=kind, control=control, file=base,
             start=h["started"], repeats=max(1, len(h["loops"])))
    P = h["params"]

    # ── set points ──
    if "Is" in P:                                           # galvanostatic: CP (one value per sequence) or GEIS
        units = P.get("unit Is") or ["mA"]
        durs = P.get("ts (h:m:s)") or P.get("tIs (h:m:s)") or P.get("ts") or []
        for i, v in enumerate(P["Is"]):
            val = _float(v)
            if val is None:
                continue
            u = units[i] if i < len(units) else units[-1]
            d = _hms(durs[i]) if i < len(durs) else (_hms(durs[-1]) if durs and len(P["Is"]) == 1 else None)
            s.levels.append(Level(val * _scale(u, "I"), "mA", d))
        s.control = "current"
    elif kind == "impedance" and "E (V)" in P:              # potentiostatic impedance: at a potential or at open circuit
        vs = (P.get("E (V) vs") or [""])[0]
        val = _float(P["E (V)"][0])
        if val is not None:
            s.levels.append(Level(val, "V", _hms((P.get("tE (h:m:s)") or [""])[0]), vs))
    elif kind == "hold" and ("Ei (V)" in P or "E (V)" in P):  # chronoamperometry
        key = "Ei (V)" if "Ei (V)" in P else "E (V)"
        vs = P.get(f"{key} vs") or [""]
        durs = P.get("ti (h:m:s)") or P.get("tE (h:m:s)") or []
        for i, v in enumerate(P[key]):
            val = _float(v)
            if val is not None:
                s.levels.append(Level(val, "V", _hms(durs[i]) if i < len(durs) else None,
                                      vs[i] if i < len(vs) else vs[-1]))
    if kind == "rest":
        d = _hms((P.get("tR (h:m:s)") or [""])[0])
        if d is not None:
            s.levels = []
            s.hold_before_s = d
    if kind == "impedance":
        fi, ff = _float((P.get("fi") or [None])[0]), _float((P.get("ff") or [None])[0])
        if fi is not None and ff is not None:
            a = fi * _scale((P.get("unit fi") or ["Hz"])[0], "f")
            b = ff * _scale((P.get("unit ff") or ["Hz"])[0], "f")
            s.f_max_hz, s.f_min_hz = max(a, b), min(a, b)
        s.points_per_decade = _float((P.get("Nd") or [None])[0])
        if "Ia" in P:
            s.amplitude = f"{_num(_float(P['Ia'][0]) or 0)} {(P.get('unit  Ia') or P.get('unit Ia') or ['mA'])[0]}"
        elif "Va (mV)" in P:
            s.amplitude = f"{_num(_float(P['Va (mV)'][0]) or 0)} mV"
        hold = (P.get("tIs (h:m:s)") or P.get("tE (h:m:s)") or [None])[0]
        s.hold_before_s = _hms(hold) if hold else None
    if kind == "sweep":
        rates = [_float(v) for v in (P.get("dE/dt") or [])]
        units = P.get("dE/dt unit") or ["mV/s"]
        for i, r in enumerate(rates):
            if r is None:
                continue
            u = (units[i] if i < len(units) else units[-1]).lower()
            s.scan_rates_mV_s.append(r * (1000.0 if u.startswith("v/") else 1.0))
        for key in ("Ei (V)", "E1 (V)", "E2 (V)", "EL (V)", "Ef (V)"):
            if key in P:
                v = _float(P[key][0])
                if v is not None:
                    s.e_limits_V.append((key.split(" ")[0], v, (P.get(f"{key} vs") or [""])[0]))

    # ── when, from the data ──
    if with_data and h["n_header"]:
        want = ["time/s", "freq/Hz", "<I>/mA", "I/mA", "<Ewe>/V", "<Ewe/V>", "Ewe/V"]
        d = _read_columns(path, h["n_header"], h["columns"], want)
        t = d.get("time/s")
        if t is not None and len(t) and h["acquisition"]:
            s.points = int(len(t))
            t0 = h["acquisition"]
            ok = np.isfinite(t)
            if ok.any():
                s.start = s.start or (t0 + timedelta(seconds=float(t[ok][0])))
                s.end = t0 + timedelta(seconds=float(t[ok][-1]))
                loops = h["loops"] or [(0, len(t) - 1)]
                for a, b in loops:
                    a, b = max(0, a), min(len(t) - 1, b)
                    if b >= a and np.isfinite(t[a]) and np.isfinite(t[b]):
                        s.repeat_times.append((t0 + timedelta(seconds=float(t[a])),
                                               t0 + timedelta(seconds=float(t[b]))))
                # the first loop starts when the technique starts (a hold before a sweep has no data points)
                if s.repeat_times and h["started"] and h["started"] < s.repeat_times[0][0]:
                    s.repeat_times[0] = (h["started"], s.repeat_times[0][1])
                    s.start = h["started"]
        f = d.get("freq/Hz")
        if kind == "impedance" and f is not None and len(f):
            g = f[np.isfinite(f) & (f > 0)]
            s.sweeps = int(1 + np.sum(g[1:] > g[:-1] * 1.5)) if len(g) else 0
            if len(g) and not s.f_max_hz:
                s.f_max_hz, s.f_min_hz = float(g.max()), float(g.min())
        cur = d.get("<I>/mA") if d.get("<I>/mA") is not None else d.get("I/mA")
        if cur is not None and np.isfinite(cur).any():
            s.mean_current_mA = float(np.nanmean(cur))
        for k in ("<Ewe>/V", "<Ewe/V>", "Ewe/V"):
            if d.get(k) is not None and np.isfinite(d[k]).any():
                s.mean_potential_V = float(np.nanmean(d[k]))
                break
        # a galvanostatic step whose header gives no level (a converted file): the measured current
        if s.control == "current" and not s.levels and s.mean_current_mA is not None:
            s.levels.append(Level(round(s.mean_current_mA, 3), "mA", None))
    return s


# ─────────────────────────────────────────────────────────────────
#  the whole procedure
# ─────────────────────────────────────────────────────────────────
def _blocks(steps: list) -> list:
    """Loops of the method: runs of neighbouring steps that were all recorded
    the same number of times (more than once)."""
    out, i = [], 0
    while i < len(steps):
        r = steps[i].repeats
        j = i
        while j + 1 < len(steps) and steps[j + 1].repeats == r:
            j += 1
        if r > 1:
            out.append((i, j, r))
        i = j + 1
    return out


def read(mpt_files, area_cm2: float | None = None, with_data: bool = True) -> Procedure:
    """The procedure of an experiment from its potentiostat files."""
    steps = []
    for k, p in enumerate(sorted(mpt_files)):
        try:
            s = read_step(p, with_data=with_data)
        except Exception as ex:                                 # one unreadable file must not hide the rest
            s = None
            note = f"{os.path.basename(p)} could not be read ({ex})"
            steps.append(note)
            continue
        if s is None:
            steps.append(f"{os.path.basename(p)} has no EC-Lab header and is left out of the procedure")
        else:
            if s.number < 0:
                s.number = k + 1
            steps.append(s)
    notes = [x for x in steps if isinstance(x, str)]
    steps = [x for x in steps if isinstance(x, Step)]
    far = datetime.max
    # the order of the method: by its numbering; by time where a file carries no number
    numbered = all(_NAME_CODE.search(s.file) for s in steps)
    steps.sort(key=(lambda s: (s.number, s.start or far)) if numbered else (lambda s: (s.start or far, s.number)))
    source = "NOVA" if steps and all(s.file.endswith("_NOVA.mpt") for s in steps) else "EC-Lab"
    return Procedure(steps=steps, blocks=_blocks(steps), source=source,
                     area_cm2=float(area_cm2) if area_cm2 else None, notes=notes)


def find_files(folder: str) -> list:
    """The potentiostat text files of an experiment folder (its EC subfolder, or the folder itself)."""
    import glob
    for sub in ("EC", "ec", "Ec", "electrochemical", "."):
        d = os.path.join(folder, sub)
        files = sorted(glob.glob(os.path.join(d, "*.mpt")))
        if files:
            # files the app took out of a zip in that folder belong to it too
            return sorted(files + glob.glob(os.path.join(d, ".unzipped", "**", "*.mpt"), recursive=True))
    return []
