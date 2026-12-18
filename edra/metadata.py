"""Experiment metadata: what was measured, stored next to the data.

Each experiment folder can hold an `experiment.yaml` with the sample and
conditions (catalyst, loading, membrane, ionomer %, temperature, ...). It
travels with the data, is copied into every run folder, and lets the Compare
page group and plot runs by these parameters ("FE vs ionomer %").
"""
from __future__ import annotations

from pathlib import Path

import yaml

FILENAME = "experiment.yaml"

# key, label, kind (text | number | choice | tags | long), unit / choices, help
FIELDS = [
    ("sample_id", "Sample / experiment ID", "text", "", "e.g. 260707-B-2-R0"),
    ("date", "Date", "text", "", "Day of the experiment, e.g. 2026-07-07"),
    ("operator", "Operator", "text", "", ""),
    ("cell", "Cell", "choice", ["MEA (full cell)", "Half-cell GDE", "Flow cell", "Other"], ""),
    ("catalyst", "Catalyst", "text", "", "e.g. Ag nanoparticles"),
    ("loading_mg_cm2", "Catalyst loading", "number", "mg cm⁻²", ""),
    ("ionomer", "Ionomer", "text", "", "e.g. Nafion D520"),
    ("ionomer_pct", "Ionomer content", "number", "wt %", ""),
    ("membrane", "Membrane", "text", "", "e.g. Sustainion X37-50"),
    ("gdl", "Gas-diffusion layer", "text", "", "e.g. Sigracet 39BB"),
    ("electrolyte", "Anolyte / electrolyte", "text", "", "e.g. KHCO3"),
    ("electrolyte_M", "Electrolyte concentration", "number", "mol L⁻¹", ""),
    ("temperature_C", "Cell temperature", "number", "°C", ""),
    ("co2_flow_sccm", "CO₂ feed", "number", "sccm", ""),
    ("j_mA_cm2", "Current density (hold)", "number", "mA cm⁻²", ""),
    ("tags", "Tags", "tags", "", "Comma-separated, e.g. stability, Nafion series"),
    ("notes", "Notes", "long", "", ""),
]
NUMERIC = [k for k, _, kind, _, _ in FIELDS if kind == "number"]


def path_for(folder: str | Path) -> Path:
    return Path(folder) / FILENAME


def load(folder: str | Path) -> dict:
    p = path_for(folder)
    if not p.is_file():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return data if isinstance(data, dict) else {}
    except yaml.YAMLError:
        return {}


def save(folder: str | Path, meta: dict) -> Path:
    clean = {k: v for k, v in meta.items() if v not in (None, "", [])}
    p = path_for(folder)
    p.write_text("# Experiment details, written by EDRA.\n"
                 + yaml.safe_dump(clean, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def for_run(run_dir: str | Path) -> dict:
    """The metadata copied into a run folder (empty for older runs)."""
    return load(run_dir)


# ─────────────────────────────────────────────────────────────────
#  GC points excluded by hand
# ─────────────────────────────────────────────────────────────────
EXCLUSIONS_FILE = "excluded_points.yaml"


def exclusions(folder: str | Path) -> list[dict]:
    """GC injections of this experiment that are left out of the FE, each
    {time: "YYYY-mm-dd HH:MM:SS", reason: "..."}. Kept next to the data, so
    every later run of the experiment leaves the same points out."""
    p = Path(folder) / EXCLUSIONS_FILE
    if not p.is_file():
        return []
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    except yaml.YAMLError:
        return []
    out = []
    for it in data if isinstance(data, list) else []:
        if isinstance(it, dict) and it.get("time"):
            out.append({"time": str(it["time"]), "reason": str(it.get("reason") or "")})
    return out


def save_exclusions(folder: str | Path, items: list[dict]) -> Path:
    p = Path(folder) / EXCLUSIONS_FILE
    seen, clean = set(), []
    for it in items:
        t = str(it.get("time") or "").strip()
        if t and t not in seen:
            seen.add(t)
            clean.append({"time": t, "reason": str(it.get("reason") or "").strip()})
    clean.sort(key=lambda d: d["time"])
    if not clean:
        if p.is_file():
            p.unlink()
        return p
    p.write_text("# GC injections left out of the FE by hand (EDRA).\n"
                 + yaml.safe_dump(clean, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


# ─────────────────────────────────────────────────────────────────
#  GC points counted in, or left out of, the averages by hand
# ─────────────────────────────────────────────────────────────────
AVERAGES_FILE = "average_points.yaml"


def _clean_average(items) -> list[dict]:
    seen, out = set(), []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        t = str(it.get("time") or "").strip()
        use = it.get("use", True)
        if isinstance(use, str):
            use = use.strip().lower() not in ("false", "no", "0", "out", "")
        if t and t not in seen:
            seen.add(t)
            out.append({"time": t, "use": bool(use), "reason": str(it.get("reason") or "").strip()})
    return sorted(out, key=lambda d: d["time"])


def average_choices(folder: str | Path) -> list[dict]:
    """The user's own choice for single GC injections of this experiment:
    {time: "YYYY-mm-dd HH:MM:SS", use: True/False, reason: "..."}. use True:
    the point counts in the averages although it is flagged; False: it is left
    out of them although it is not. Its FE stays in the tables and figures.
    Kept next to the data, so every later run of the experiment does the same."""
    p = Path(folder) / AVERAGES_FILE
    if not p.is_file():
        return []
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    except (OSError, yaml.YAMLError):
        return []
    return _clean_average(data if isinstance(data, list) else [])


def save_average_choices(folder: str | Path, items: list[dict]) -> Path:
    p = Path(folder) / AVERAGES_FILE
    clean = _clean_average(items)
    if not clean:
        if p.is_file():
            p.unlink()
        return p
    p.write_text("# GC injections counted in the averages (use: true) or left out of them\n"
                 "# (use: false) by hand, whatever their quality flags say (EDRA).\n"
                 + yaml.safe_dump(clean, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def merge_average_choices(*lists) -> list[dict]:
    """Several lists as one; for a time given twice the later list wins."""
    by_time: dict[str, dict] = {}
    for lst in lists:
        for it in _clean_average(lst):
            by_time[it["time"]] = it
    return sorted(by_time.values(), key=lambda d: d["time"])


def merge_exclusions(*lists) -> list[dict]:
    """Several exclusion lists as one, without repeating a time."""
    seen, out = set(), []
    for lst in lists:
        for it in lst or []:
            if isinstance(it, dict):
                t, why = str(it.get("time") or "").strip(), str(it.get("reason") or "")
            else:
                t, _, why = str(it).partition("|")
                t, why = t.strip(), why.strip()
            if t and t not in seen:
                seen.add(t)
                out.append({"time": t, "reason": why})
    return out


# ────────────────────────────────────────────────────────
#  Liquid products (NMR / HPLC), entered per experiment
# ────────────────────────────────────────────────────────
LIQUIDS_FILE = "liquid_products.yaml"
LIQUID_FIELDS = ("fe_pct", "amount_umol", "conc_mM", "volume_mL", "electrons", "carbons")


def liquids(folder: str | Path) -> dict:
    """{products: [{product, fe_pct | amount_umol | conc_mM + volume_mL}], note}
    of this experiment ({products: [], note: ""} when none were entered)."""
    p = Path(folder) / LIQUIDS_FILE
    out = {"products": [], "note": ""}
    if not p.is_file():
        return out
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return out
    items = data.get("products") if isinstance(data, dict) else data
    for it in items or []:
        if isinstance(it, dict) and str(it.get("product") or "").strip():
            row = {"product": str(it["product"]).strip()}
            for k in LIQUID_FIELDS:
                v = it.get(k)
                if isinstance(v, (int, float)) and v == v:
                    row[k] = float(v)
            out["products"].append(row)
    if isinstance(data, dict):
        out["note"] = str(data.get("note") or "")
    return out


def save_liquids(folder: str | Path, products: list[dict], note: str = "") -> Path:
    """Write the list (rows without a product name or without any number are
    dropped; an empty list removes the file)."""
    p = Path(folder) / LIQUIDS_FILE
    rows = []
    for it in products or []:
        name = str(it.get("product") or "").strip()
        row = {"product": name}
        for k in LIQUID_FIELDS:
            v = it.get(k)
            if isinstance(v, (int, float)) and v == v:
                row[k] = float(v)
        if name and len(row) > 1:
            rows.append(row)
    if not rows:
        if p.is_file():
            p.unlink()
        return p
    p.write_text("# Liquid products of this experiment (NMR, HPLC), entered in EDRA.\n"
                 "# Per product ONE of: fe_pct, amount_umol, or conc_mM with volume_mL.\n"
                 + yaml.safe_dump({"products": rows, "note": str(note or "").strip()},
                                  sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p
