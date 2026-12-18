"""
analysis_parts.py
=================
Which parts of the analysis a run makes (the setting ANALYSE).

A run normally does everything the data allow. ANALYSE narrows that to a list
of parts, e.g. only the voltage and the Faradaic efficiency of a long hold
without any impedance fitting, or only the CVs of an experiment. A part that is
switched off is not calculated, not only not drawn, so leaving out "drt" saves
the time its fits take.

The run (run.py) and the modules it calls ask this module. With ANALYSE: all
(the default) nothing is switched off.
"""
from __future__ import annotations

# key -> what it covers (shown in the app and in the log)
PARTS = {
    "fe":        "Faradaic efficiency and gas (GC, outlet flow)",
    "carbon":    "Carbon balance and CO₂ crossover",
    "voltage":   "Voltage and current of the holds and sweeps",
    "ocv":       "Open-circuit steps (OCP)",
    "cv":        "CVs and double-layer capacitance",
    "impedance": "Impedance: Nyquist, resistances, circuit fit, Kramers-Kronig",
    "drt":       "DRT, multi-arc circuit and oscillation analysis",
    "anolyte":   "pH, conductivity and gas-flow logs",
}
SHORT = {"fe": "FE and gas", "carbon": "Carbon balance", "voltage": "Voltage and current",
         "ocv": "Open circuit (OCP)", "cv": "CVs and capacitance", "impedance": "Impedance",
         "drt": "DRT", "anolyte": "pH, conductivity, flow"}

# what each part needs from the experiment (for the app: is there data for it?)
NEEDS = {
    "fe": "a GC table, the outlet flow and a hold under load",
    "carbon": "a GC table with CO₂ and the outlet flow",
    "voltage": "a hold (at a current or a potential) or a linear sweep",
    "ocv": "an open-circuit step",
    "cv": "a CV",
    "impedance": "an impedance sweep",
    "drt": "an impedance sweep",
    "anolyte": "a pH, conductivity or mass-flow log",
}


def normalise(value) -> list[str]:
    """The setting as a list of part keys in the order of PARTS.
    None, "", "all" or a list containing "all" mean every part."""
    if value is None or value == "" or (isinstance(value, str) and value.strip().lower() == "all"):
        return list(PARTS)
    if isinstance(value, str):
        value = [v for v in value.replace(";", ",").split(",")]
    want = {str(v).strip().lower() for v in value}
    if "all" in want:
        return list(PARTS)
    return [k for k in PARTS if k in want]


def unknown(value) -> list[str]:
    """Entries of the setting that are not a part (for the settings check)."""
    if value is None or isinstance(value, str) and value.strip().lower() in ("", "all"):
        return []
    items = value.replace(";", ",").split(",") if isinstance(value, str) else list(value)
    return [str(v) for v in items if str(v).strip().lower() not in PARTS and str(v).strip().lower() != "all"]


def chosen() -> list[str]:
    """The parts of this run, from the settings."""
    try:
        import settings as S
        return normalise(getattr(S, "ANALYSE", "all"))
    except Exception:
        return list(PARTS)


def on(part: str) -> bool:
    return part in chosen()


def left_out() -> list[str]:
    c = set(chosen())
    return [k for k in PARTS if k not in c]


def describe() -> list[str]:
    """Lines for the top of the run log (empty when everything is analysed)."""
    out = left_out()
    if not out:
        return []
    return ["Custom run: only part of the analysis is made (setting ANALYSE).",
            "   analysed : " + ", ".join(SHORT[k] for k in chosen()),
            "   left out : " + ", ".join(SHORT[k] for k in out)]


# ─────────────────────────────────────────────────────────────────
#  Which part a figure belongs to
# ─────────────────────────────────────────────────────────────────
# by the start of the file name; the first match counts (None = always made).
# The first digit of a name is the topic of the figure (figure_guide.py): 1 is
# the Faradaic efficiency, 2 the carbon balance, 3 the flow, pH and conductivity logs.
FIGURE_PARTS = [
    ("002_experiment_map", None), ("001_procedure", None), ("003_GC", "fe"),
    ("1", "fe"), ("404_partial_current", "fe"),
    ("2", "carbon"),
    ("3", "anolyte"),
    ("401_chrono", "voltage"), ("402_polarization", "voltage"), ("403_LSV", "voltage"), ("451_LSV", "voltage"),
    ("405_OCV", "ocv"),
    ("802_CVA", "cv"), ("803_DLC", "cv"), ("851_DLC", "cv"),
    ("501_EIS_loops", "impedance"), ("503_", "impedance"), ("504_", "impedance"), ("505_", "impedance"),
    ("506_", "impedance"), ("507_", "impedance"), ("551_", "impedance"), ("552_", "impedance"),
    ("553_", "impedance"), ("554_", "impedance"), ("801_PEIS", "impedance"),
]


def of_figure(name: str) -> str | None:
    """The part of the analysis a figure belongs to (None = always made)."""
    for start, part in FIGURE_PARTS:
        if str(name).startswith(start):
            return part
    return None


def figure_on(name: str) -> bool:
    part = of_figure(name)
    return part is None or on(part)
