"""The potentiostat files of an experiment, cut into the parts the analysis works on.

`ec_procedure` says WHAT was done (the steps of the method). This module reads
the DATA of those steps, once, and cuts every file into parts of five kinds,
whatever the procedure and whatever the instrument controlled:

    hold      a stretch at one set current or potential, recorded against time
              (a CP or CA step, one level of a staircase, or the time a GEIS or
              PEIS step waits at its level before it sweeps)
    spectrum  one impedance sweep, with the hold recorded just before it
    cv        one set of cyclic voltammograms (all scan rates of one pass)
    lsv       one linear sweep
    rest      a stretch at open circuit

    exp = ec_experiment.read(mpt_files)
    exp.spectra, exp.holds, exp.cvs, exp.lsvs, exp.rests     -> [Part, ...] in time order
    exp.load_trace()     -> current and potential against time while a level was held
    exp.timeline()       -> the same for every part, for a map of the experiment

Every later calculation starts from these parts: there is no other reader, and
no part of the analysis asks which method the experiment was made with.

How a file is cut
-----------------
  * a file that the method repeated carries the point range of every repeat in
    its header ("Loop i from point number a to b"): each repeat is cut there;
  * an impedance file is cut where the sequence (Ns) changes, where a sweep is
    followed by hold rows (a looped technique), and where the frequency jumps
    back up inside sweep rows (a looped technique that records no hold);
  * a hold or a linear sweep is cut where Ns or the cycle number changes;
  * a set of voltammograms and a rest are one part per repeat.

Each file keeps the clock of its own acquisition ("Acquisition started on"), so
files recorded as separate experiments still land at the right time.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import edra_analysis as ca
import ec_procedure

E_COLS = ("<Ewe>/V", "<Ewe/V>", "Ewe/V")
I_COLS = ("<I>/mA", "I/mA")
Z_COLS = ("freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm")
MIN_SWEEP_POINTS = 3          # fewer frequencies than this is not a spectrum


def num(values) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _first(df, names):
    for c in names:
        if df is not None and c in df.columns:
            return num(df[c]).to_numpy(float)
    return np.full(0 if df is None else len(df), np.nan)


def potential(df) -> np.ndarray:
    """The potential column of a frame (V), whichever name the technique gave it."""
    return _first(df, E_COLS)


def current_mA(df) -> np.ndarray:
    """The current column of a frame (mA)."""
    if df is not None:
        for c, k in (("<I>/mA", 1.0), ("I/mA", 1.0), ("control/mA", 1.0), ("<I>/A", 1e3), ("I/A", 1e3)):
            if c in df.columns:
                return num(df[c]).to_numpy(float) * k
    return np.full(0 if df is None else len(df), np.nan)


def load_file(path: str) -> pd.DataFrame:
    """One potentiostat file with a `datetime` column on the clock of its own acquisition."""
    return ca.mpt_load(path, ca.mpt_start_time(path))


# ─────────────────────────────────────────────────────────────────
#  cutting
# ─────────────────────────────────────────────────────────────────
def split_impedance(df: pd.DataFrame) -> list:
    """An impedance file as [(hold rows, sweep rows, Ns), ...] in the order recorded.
    The hold rows are those with no frequency (freq = 0); they are empty when
    the potential was not recorded against time before the sweep. A hold whose
    sweep never ran (a run stopped mid-cycle) comes back with empty sweep rows."""
    if df is None or df.empty:
        return []
    if "freq/Hz" not in df.columns:
        return [(df.iloc[0:0].copy(), df.copy().reset_index(drop=True), 0)]
    f = num(df["freq/Hz"]).fillna(0.0).to_numpy()
    sw = f > 0
    ns = num(df["Ns"]).fillna(-1).to_numpy() if "Ns" in df.columns else np.zeros(len(df))
    cuts = [0]
    for i in range(1, len(df)):
        if ns[i] != ns[i - 1]:
            cuts.append(i)
        elif sw[i - 1] and not sw[i]:
            cuts.append(i)
        elif sw[i - 1] and sw[i] and f[i] > 1.5 * f[i - 1]:
            cuts.append(i)
    cuts.append(len(df))
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        chunk, s = df.iloc[a:b], sw[a:b]
        out.append((chunk[~s].copy().reset_index(drop=True), chunk[s].copy().reset_index(drop=True),
                    int(ns[a]) if ns[a] >= 0 else 0))
    return out


def split_sequences(df: pd.DataFrame) -> list:
    """A hold or sweep file as one frame per (Ns, cycle number)."""
    if df is None or df.empty:
        return []
    keys = [c for c in ("Ns", "cycle number") if c in df.columns]
    if not keys:
        return [df.copy().reset_index(drop=True)]
    k = df[keys].apply(num).fillna(-1).astype(int).astype(str).agg("|".join, axis=1)
    grp = np.cumsum((k != k.shift()).to_numpy())
    return [g.copy().reset_index(drop=True) for _, g in df.groupby(grp, sort=True)]


def split_repeats(df: pd.DataFrame, path: str) -> list:
    """A file as one frame per repeat of the method (the point ranges in its header)."""
    try:
        bounds = ca.mpt_loop_boundaries(path)
    except Exception:
        bounds = []
    if len(bounds) <= 1:
        return [df]
    return [df.iloc[a:b + 1] for (_, a, b) in bounds if b >= a]


# ─────────────────────────────────────────────────────────────────
#  the parts
# ─────────────────────────────────────────────────────────────────
@dataclass
class Part:
    kind: str                       # hold | spectrum | cv | lsv | rest
    tech: str                       # GEIS, PEIS, CP, CA, CVA, LSV, OCV ...
    step: int                       # number of the step in the method
    file: str                       # name of the file it comes from
    path: str
    control: str                    # current | potential | open circuit
    df: pd.DataFrame                # its rows (a spectrum: the sweep rows)
    order: int = 0                  # position of the file in the method (0, 1, 2 ...)
    cycle: int = 1                  # which repeat of its level this is within the file (1 = first)
    n_cycles: int = 1               # how many repeats of that level the file holds
    ns: int = 0                     # sequence of the technique (the level of a staircase)
    level: float = np.nan           # the set point from the method: mA (current) or V (potential)
    versus: str = ""                # a set potential: against what ("Ref", "Eoc" ...)
    hold: pd.DataFrame | None = None        # spectrum: the rows of the hold before the sweep
    scan_rates: list = field(default_factory=list)      # cv / lsv: mV/s, in the order of Ns
    t_start: pd.Timestamp | None = None
    t_end: pd.Timestamp | None = None
    technique_start: pd.Timestamp | None = None         # when the instrument started the step

    @property
    def under_current_control(self) -> bool:
        return self.control == "current"


@dataclass
class Experiment:
    parts: list = field(default_factory=list)
    frames: dict = field(default_factory=dict)          # {file name: its whole frame}
    procedure: object = None
    t0: pd.Timestamp | None = None                      # the earliest acquisition start
    notes: list = field(default_factory=list)

    def of(self, kind: str) -> list:
        return [p for p in self.parts if p.kind == kind]

    spectra = property(lambda self: self.of("spectrum"))
    holds = property(lambda self: self.of("hold"))
    cvs = property(lambda self: self.of("cv"))
    lsvs = property(lambda self: self.of("lsv"))
    rests = property(lambda self: self.of("rest"))

    # ── current and potential against time ──
    def load_trace(self, log_fn=print) -> pd.DataFrame | None:
        """Current and potential while a level was held: every hold part, in
        time order (columns datetime, I/mA, I_A, <Ewe/V>). This is the trace a
        gas sample is paired with. Sweeps are left out on purpose: a sample
        taken during a voltammogram has no one current to divide by.

        A current-controlled impedance step whose hold was not recorded against
        time still held its current: that stretch is filled with the set
        current, from the start of the step (or the end of the part before) to
        the first point of the sweep."""
        rows = []
        for p in self.holds:
            if p.control not in ("current", "potential") or len(p.df) < 2:
                continue
            rows.append(pd.DataFrame({"datetime": pd.to_datetime(p.df["datetime"]),
                                      "I/mA": current_mA(p.df), "<Ewe/V>": potential(p.df)}))
        ends = {}
        for p in self.parts:                    # where the recording of each file had got to
            if p.t_end is not None:
                ends.setdefault(p.file, []).append(p.t_end)
        for p in self.spectra:
            if p.control != "current" or (p.hold is not None and len(p.hold) >= 2) or not np.isfinite(p.level):
                continue
            t1 = p.t_start
            earlier = [t for t in ends.get(p.file, []) if t < t1]
            t0 = max(earlier) if earlier else p.technique_start
            if t0 is None or t1 is None or pd.isna(t0) or pd.isna(t1) or t1 <= t0:
                continue
            e = potential(p.df)
            rows.append(pd.DataFrame({"datetime": pd.date_range(t0, t1, periods=60), "I/mA": float(p.level),
                                      "<Ewe/V>": float(np.nanmean(e)) if np.isfinite(e).any() else np.nan}))
            log_fn(f"   [aux] {p.tech} step {int(p.step):02d}: hold not recorded; taken as {p.level:+.0f} mA "
                   f"over {t0:%H:%M}-{t1:%H:%M} for the current at the GC injections")
        if not rows:
            return None
        cp = (pd.concat(rows, ignore_index=True).dropna(subset=["datetime"])
              .sort_values("datetime", kind="stable").reset_index(drop=True))
        cp["I_A"] = cp["I/mA"].abs() / 1000.0
        return cp

    def timeline(self) -> pd.DataFrame | None:
        """Potential and current of every part against time (columns datetime,
        I_mA, Ewe, segment), with a break wherever nothing was recorded for more
        than two minutes, so that a plot does not join one step to the next."""
        rows = []
        for p in self.parts:
            d = p.df
            if d is None or d.empty or "datetime" not in d.columns:
                continue
            i = current_mA(d)
            if p.kind == "rest":
                i = np.zeros(len(d))
            rows.append(pd.DataFrame({"datetime": pd.to_datetime(d["datetime"]), "I_mA": i,
                                      "Ewe": potential(d), "segment": f"{p.tech}_{p.kind}"}))
        if not rows:
            return None
        t = pd.concat(rows, ignore_index=True).dropna(subset=["datetime"]).sort_values("datetime", kind="stable")
        t = t.reset_index(drop=True)
        gap = t["datetime"].diff().dt.total_seconds()
        at = gap[gap > 120].index
        if len(at):
            brk = pd.DataFrame({"datetime": t.loc[at, "datetime"] - pd.Timedelta(seconds=1),
                                "I_mA": np.nan, "Ewe": np.nan, "segment": "gap"})
            t = pd.concat([t, brk], ignore_index=True).sort_values("datetime", kind="stable").reset_index(drop=True)
        return t


def _times(df):
    if df is None or df.empty or "datetime" not in df.columns:
        return None, None
    t = pd.to_datetime(df["datetime"])
    return t.iloc[0], t.iloc[-1]


def _level(step, ns: int):
    """(value, versus) of sequence `ns` of a step, from the method."""
    if step is None or not step.levels:
        return np.nan, ""
    lv = step.levels[min(max(ns, 0), len(step.levels) - 1)]
    return float(lv.value), str(lv.versus or "")


def read(mpt_files, procedure=None, log_fn=print) -> Experiment:
    """Read every file once and cut it into parts (see the module docstring)."""
    files = list(mpt_files)
    if procedure is None:
        procedure = ec_procedure.read(files)
    by_name = {os.path.basename(p): p for p in files}
    exp = Experiment(procedure=procedure, notes=list(getattr(procedure, "notes", []) or []))
    starts = []
    for order, step in enumerate(procedure.steps):
        path = by_name.get(step.file)
        if path is None:
            continue
        try:
            df = load_file(path)
        except Exception as ex:
            exp.notes.append(f"{step.file} could not be read ({ex})")
            log_fn(f"   [warn] could not read {step.file}: {ex}")
            continue
        exp.frames[step.file] = df
        try:
            starts.append(pd.Timestamp(ca.mpt_start_time(path)))
            tech_start = pd.Timestamp(ca.mpt_technique_start(path))
        except Exception:
            tech_start = None
        if df.empty:
            continue
        common = dict(tech=step.code, step=int(step.number), file=step.file, path=path, control=step.control,
                      order=order, technique_start=tech_start)
        made = []
        if step.kind == "impedance":
            segs = split_impedance(df)
            # a level of the step is one sequence (Ns); a level repeated (a looped
            # technique, or a loop of the method) is a series at that level
            per_level = {}
            for _, _, ns in segs:
                per_level[ns] = per_level.get(ns, 0) + 1
            seen = {}
            for hold, sweep, ns in segs:
                k = seen[ns] = seen.get(ns, 0) + 1
                n = per_level[ns]
                value, vs = _level(step, ns)
                if len(hold) >= 2:
                    a, b = _times(hold)
                    made.append(Part(kind="hold", df=hold, cycle=k, n_cycles=n, ns=ns, level=value, versus=vs,
                                     t_start=a, t_end=b, **common))
                if len(sweep) >= MIN_SWEEP_POINTS and set(Z_COLS) <= set(sweep.columns):
                    a, b = _times(sweep)
                    made.append(Part(kind="spectrum", df=sweep, hold=hold if len(hold) else None, cycle=k,
                                     n_cycles=n, ns=ns, level=value, versus=vs,
                                     t_start=(_times(hold)[0] if len(hold) else a), t_end=b, **common))
        elif step.kind == "hold":
            # every repeat of the method, and within it every sequence (level)
            seqs = [q for rep in split_repeats(df, path) for q in split_sequences(rep)]
            for k, seq in enumerate(seqs, 1):
                ns = int(num(seq["Ns"]).iloc[0]) if "Ns" in seq.columns and num(seq["Ns"]).notna().any() else 0
                value, vs = _level(step, ns)
                a, b = _times(seq)
                made.append(Part(kind="hold", df=seq, cycle=k, n_cycles=len(seqs), ns=ns, level=value, versus=vs,
                                 t_start=a, t_end=b, **common))
        elif step.kind == "sweep" and step.code == "LSV":
            seqs = [s for s in split_sequences(df) if len(s) >= 10]
            for k, seq in enumerate(seqs, 1):
                a, b = _times(seq)
                made.append(Part(kind="lsv", df=seq, cycle=k, n_cycles=len(seqs), t_start=a, t_end=b,
                                 scan_rates=list(step.scan_rates_mV_s), **common))
        elif step.kind in ("sweep", "rest"):
            reps = split_repeats(df, path)
            kind = "cv" if step.kind == "sweep" else "rest"
            for k, rep in enumerate(reps, 1):
                rep = rep.copy().reset_index(drop=True)
                a, b = _times(rep)
                made.append(Part(kind=kind, df=rep, cycle=k, n_cycles=len(reps), t_start=a, t_end=b,
                                 scan_rates=list(step.scan_rates_mV_s), **common))
        exp.parts.extend(made)
    far = pd.Timestamp.max
    exp.parts.sort(key=lambda p: (p.t_start if p.t_start is not None and not pd.isna(p.t_start) else far, p.order))
    exp.t0 = min(starts) if starts else None
    return exp
