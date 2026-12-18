"""Write a small experiment in the layout of Metrohm NOVA text exports (for tests).

The layout copies real exports of the lab's standard procedure: tab-separated
text with a byte-order mark and Windows line ends; a line of program text above
the first impedance header; the current ramp as blocks that each repeat the
header; CV files that give the scan rate once per block and whose last column
is headed "Scan" or "Time (s)" but holds a time for the first block only; and
time.txt with the procedure name and the date. Each file's modification time is
the moment NOVA would have written it.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

START = datetime(2026, 5, 27, 12, 32, 22)
HOLD_A = -0.5                   # hold current
C_DL = 0.02                     # F: the capacitance the CVs are drawn with
RATES = (0.01, 0.02, 0.05)      # V/s
HOLD_S = 1200
BOM, EOL = "﻿", "\r\n"


def num(x) -> str:
    """A number as NOVA writes it: plain decimal text."""
    return repr(float(x))


def _write(path: Path, lines: list[str], when: datetime) -> None:
    path.write_bytes((BOM + EOL.join(lines) + EOL).encode("utf-8"))
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def _z(f, r0=0.35, arcs=((0.25, 4e-4), (0.3, 5e-2)), noise=0.0, rng=None):
    w = 2 * np.pi * np.asarray(f, float)
    z = r0 + sum(r / (1 + 1j * w * r * c) for r, c in arcs)
    if noise:
        z = z * (1 + noise * rng.standard_normal(len(w))) + 1j * z.real * noise * rng.standard_normal(len(w))
    return z


def eis_lines(t0: float, noise=0.0, junk=False, seed=0, fmax=1e5, fmin=0.1, **kw) -> tuple[list[str], float]:
    f = np.logspace(np.log10(fmax), np.log10(fmin), 31)
    z = _z(f, noise=noise, rng=np.random.default_rng(seed), **kw)
    t = t0 + np.arange(len(f)) * 1.0
    head = ["System.Collections.Generic.List`1[System.Double]"] if junk else []
    head.append("Z' (Ω)\t-Z'' (Ω)\tFrequency (Hz)\t-Phase (°)\tTime (s)")
    rows = [f"{num(a.real)}\t{num(-a.imag)}\t{num(x)}\t{num(-np.degrees(np.angle(a)))}\t{num(s)}"
            for a, x, s in zip(z.tolist(), f.tolist(), t.tolist())]
    return head + rows, float(t[-1])


def cv_lines(centre: float, t0: float | None, rates=RATES) -> tuple[list[str], float]:
    """Two scans per scan rate, +-0.1 V about `centre`. t0=None: no time at all
    (last column headed Scan); else a time for the first block only."""
    up = np.arange(-0.1, 0.1001, 0.005)
    e_scan = centre + np.r_[up, up[::-1][1:]]
    sign = np.r_[np.ones(len(up)), -np.ones(len(up) - 1)]
    lines = [f"Column 1 (V/s)\tWE(1).Current (A)\tWE(1).Potential (V)\t{'Scan' if t0 is None else 'Time (s)'}"]
    t, dur = t0 or 0.0, 0.0
    for b, v in enumerate(rates):
        for scan in (1, 2):
            for k, (e, s) in enumerate(zip(e_scan, sign)):
                first = f"{num(v)}" if (scan == 1 and k == 0) else ""
                i = s * C_DL * v + 2e-4 * (e - centre)
                last = f"{num(t)}" if (t0 is not None and b == 0) else str(scan)
                lines.append(f"{first}\t{num(i)}\t{num(e)}\t{last}")
                t += 0.005 / v
                dur += 0.005 / v
    return lines, dur


def make(folder: Path, loops: int = 2, start: datetime = START, noisy_hold_sweeps: bool = False,
         time_txt: bool = True, final: bool = True, keep_times: bool = True) -> dict:
    """Write the NOVA files of one experiment into `folder` (created).
    Returns {start, hold_starts: [s on the NOVA clock], ramp: [(t0, t1, A)], end}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    at = lambda s: start + timedelta(seconds=float(s))
    info = {"start": start, "hold_starts": [], "ramp": []}

    if time_txt:
        _write(folder / "time.txt", ["ProcedureName\tDate", f"Test_procedure\t{start.day}/{start.month:02d}/{start.year}"], at(3))
    lines, t = eis_lines(5.0, junk=True, arcs=((2.0, 1e-4), (20.0, 2e-2)))
    _write(folder / "prelim_peis1.txt", lines, at(t + 8))
    lines, dur = cv_lines(0.0, None)
    t = t + 10 + dur
    _write(folder / "prelim_cv1.txt", lines, at(t + 2))
    t0 = t + 5
    tt = t0 + np.arange(30.0)
    _write(folder / "initial_ocp.txt", ["WE(1).Potential (V)\tTime (s)"] + [f"{num(0.01 - 1e-4 * k)}\t{num(s)}" for k, s in enumerate(tt)],
           at(tt[-1] + 1))
    t = tt[-1] + 2
    lines = []
    for amp in (-0.05, -0.25, HOLD_A):
        tt = t + np.arange(60.0)
        lines.append("WE(1).Potential (V)\tWE(1).Current (A)\tTime (s)")
        lines += [f"{num(-1.8 + 2.4 * amp - 1e-4 * k)}\t{num(amp * (1 + 1e-4 * np.sin(k)))}\t{num(s)}" for k, s in enumerate(tt)]
        info["ramp"].append((float(tt[0]), float(tt[-1]), amp))
        t = tt[-1] + 1
    _write(folder / "ramping_cp.txt", lines, at(t))
    lines, t = eis_lines(t + 2, fmax=1e4, fmin=5.0)
    _write(folder / "100mA_geis.txt", lines, at(t + 4))
    lines, dur = cv_lines(-0.9, None)
    t = t + 6 + dur
    _write(folder / "ramping_cv.txt", lines, at(t + 2))
    t += 4
    for k in range(1, loops + 1):
        tt = t + np.arange(5.0)
        _write(folder / f"operational_ocp{k}.txt",
               ["WE(1).Potential (V)\tTime (s)"] + [f"{num(-2.2 + 0.1 * j)}\t{num(s)}" for j, s in enumerate(tt)], at(tt[-1] + 1))
        t = tt[-1] + 2
        tt = t + np.arange(float(HOLD_S))
        info["hold_starts"].append(float(tt[0]))
        _write(folder / f"100mAcm-2_operating{k}.txt",
               ["WE(1).Potential (V)\tWE(1).Current (A)\tTime (s)"]
               + [f"{num(-3.0 - 0.01 * k - 2e-5 * j)}\t{num(HOLD_A * (1 + 1e-4 * np.sin(j)))}\t{num(s)}" for j, s in enumerate(tt)],
               at(tt[-1] + 2))
        lines, t = eis_lines(tt[-1] + 3, noise=0.35 if noisy_hold_sweeps else 0.0, seed=k)
        _write(folder / f"operating_geis{k}.txt", lines, at(t + 9))
        lines, dur = cv_lines(-1.7, t + 3)
        t = t + 3 + dur
        _write(folder / f"operational_cv{k}.txt", lines, at(t + 2))
        t += 4
    if final:
        tt = t + np.arange(60.0)
        _write(folder / "final_ocp.txt",
               ["WE(1).Potential (V)\tTime (s)"] + [f"{num(-0.6 + 5e-3 * j)}\t{num(s)}" for j, s in enumerate(tt)], at(tt[-1] + 1))
        lines, t = eis_lines(tt[-1] + 50, arcs=((2.0, 1e-4), (10.0, 2e-2)), fmax=2e5, fmin=1.0)
        _write(folder / "postexperiment_geis.txt", lines, at(t + 3))
    info["end"] = float(t)
    if not keep_times:                       # as after a download that resets every file time
        now = datetime(2026, 11, 1, 9, 0, 0).timestamp()
        for p in folder.glob("*.txt"):
            os.utime(p, (now, now))
    return info


def add_gc_and_flow(experiment: Path, info: dict, minutes: list[float], co_area: float = 4.0e6,
                    h2_area: float = 2.0e3, flow_sccm: float = 20.0) -> list[datetime]:
    """A parsed GC table and an outlet-flow file on the same clock as the NOVA
    files; `minutes` are the GC injection times after the start of the clock."""
    import openpyxl
    times = [info["start"] + timedelta(minutes=float(m)) for m in minutes]
    rows = ["file,Sample ID,Sample Type,Sample Name,Acquired_dt,Ch1_CO_Area,Ch1_CO2_Area,Ch2_H2_Area"]
    rows += [f"gc_{i:03d}.txt,{i},1:Standard,test,{t:%Y-%m-%d %H:%M:%S},{co_area},500000000,{h2_area}"
             for i, t in enumerate(times, 1)]
    (experiment / "GC_Import_parsed.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["LogTime", "LogFlow"])
    t = info["start"] - timedelta(minutes=20)
    end = info["start"] + timedelta(seconds=info["end"]) + timedelta(minutes=20)
    while t <= end:
        ws.append([t, flow_sccm])
        t += timedelta(seconds=10)
    wb.save(experiment / "ADM Flow.xlsx")
    return times
