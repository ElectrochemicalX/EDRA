"""
edra_products.py
===============
The gas products the analysis knows, and which of them a catalyst is run for.
One table, used by the FE calculation, the figures, the key numbers and the
comparison figures, so that a product is described in one place only.

Catalyst      products counted            main product (the "target")
  Ag          CO, H2                      CO
  Cu          CO, H2, CH4, C2H4           C2H4  (the C2+ product the GC sees)

Only what the GC measures is here. On Cu, ethanol, acetate, n-propanol and
formate stay in the liquid and are NOT counted: the total FE of the gas
products is then below 100 % by the FE of the liquid products.

Derived numbers per GC point (Cu only; add_derived):
  FE_CO2RR      FE of the carbon products (CO + CH4 + C2H4): what did not go
                to hydrogen, as far as the GC sees it
  C2_C1_ratio   FE(C2H4) / (FE(CO) + FE(CH4))
  S_C2H4_pct    carbon selectivity: the share of the carbon in the gas
                products that is in C2H4, 2 y(C2H4) / (y(CO) + y(CH4) + 2 y(C2H4))
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Product:
    key: str            # column suffix: FE_<key>, y_<key>, j_<key>_mA_cm2
    name: str           # plain text: "C₂H₄"
    tex: str            # matplotlib mathtext: "C$_2$H$_4$"
    electrons: int      # electrons per molecule
    carbons: int        # carbon atoms per molecule
    e0_cell: float      # equilibrium cell voltage against oxygen evolution (V, 25 C)
    molar_mass: float   # kg / mol
    color: str          # the colour of this product in every figure of the app


# Colours: one colour per product in every figure, those of a run (engine,
# applied by house_style.py) and those the app draws itself. CO crimson and H2
# purple as in the publication figures; CH4 and C2H4 two more that stay apart
# from them and from each other, also with a colour-vision deficiency (checked
# with the Machado 2009 matrices: worst pair deltaE 32.6 under protanopia, 62
# with full colour vision).
PRODUCTS: dict[str, Product] = {
    "CO":   Product("CO", "CO", "CO", 2, 1, 1.333, 28.010e-3, "#a61c3c"),
    "H2":   Product("H2", "H₂", "H$_2$", 2, 0, 1.229, 2.016e-3, "#8e44ad"),
    "CH4":  Product("CH4", "CH₄", "CH$_4$", 8, 1, 1.060, 16.043e-3, "#2a9d8f"),
    "C2H4": Product("C2H4", "C₂H₄", "C$_2$H$_4$", 12, 2, 1.150, 28.054e-3, "#d59a1c"),
}
ORDER = ("CO", "H2", "CH4", "C2H4")              # column order of the FE table
CATALYSTS = {
    "ag": dict(name="Ag", products=("CO", "H2"), target="CO"),
    "cu": dict(name="Cu", products=("CO", "H2", "CH4", "C2H4"), target="C2H4"),
}
C2PLUS = tuple(k for k, p in PRODUCTS.items() if p.carbons >= 2)
C1 = tuple(k for k, p in PRODUCTS.items() if p.carbons == 1)
DERIVED = ("FE_CO2RR", "C2_C1_ratio", "S_C2H4_pct")
DERIVED_LABELS = {
    "FE_CO2RR": "FE carbon products (%)",
    "C2_C1_ratio": "C₂H₄ / C₁ (ratio of FE)",
    "S_C2H4_pct": "Carbon selectivity to C₂H₄ (%)",
}


def catalyst_key(catalyst) -> str:
    """'cu' for any text that starts with Cu (Cu, CuO, Cu2O, copper...), else 'ag'."""
    s = str(catalyst or "").strip().lower()
    return "cu" if s.startswith(("cu", "copper")) else "ag"


def target(catalyst) -> str:
    return CATALYSTS[catalyst_key(catalyst)]["target"]


def present(columns) -> list[str]:
    """The products that have an FE column, in the order of the FE table."""
    cols = set(columns)
    return [k for k in ORDER if f"FE_{k}" in cols]


def target_of(columns) -> str:
    """The main product of an FE table, from its columns: a Cu run has FE_C2H4."""
    return "C2H4" if "FE_C2H4" in set(columns) else "CO"


def headline_order(columns) -> list[str]:
    """Products for display, the main product first, hydrogen last."""
    have = present(columns)
    t = target_of(columns)
    rest = [k for k in have if k not in (t, "H2")]
    return [k for k in [t] + rest + ["H2"] if k in have]


def label(key: str, tex: bool = False) -> str:
    p = PRODUCTS.get(key)
    return (p.tex if tex else p.name) if p else key


def add_derived(row: dict) -> dict:
    """The Cu numbers of one GC point, from its FE and mole fractions (see the
    module docstring). Returns {} when the point has no hydrocarbon FE."""
    fe = {k: row.get(f"FE_{k}") for k in ("CO", "CH4", "C2H4")}
    if any(v is None or not np.isfinite(v) for v in fe.values()):
        return {}
    out = {"FE_CO2RR": fe["CO"] + fe["CH4"] + fe["C2H4"]}
    c1 = fe["CO"] + fe["CH4"]
    out["C2_C1_ratio"] = fe["C2H4"] / c1 if c1 > 0 else np.nan
    y = {k: row.get(f"y_{k}") for k in ("CO", "CH4", "C2H4")}
    if all(v is not None and np.isfinite(v) for v in y.values()):
        carbon = y["CO"] + y["CH4"] + 2 * y["C2H4"]
        out["S_C2H4_pct"] = 200 * y["C2H4"] / carbon if carbon > 0 else np.nan
    return out


def of_means(df) -> dict:
    """C2_C1_ratio and S_C2H4_pct of a SET of points (a run, a current step):
    taken from the mean FE and the mean mole fractions, i.e. the ratio of the
    means. The mean of the single-point ratios is not used for a summary: one
    point with little CO would dominate it. {} without hydrocarbon columns."""
    need = ("FE_CO", "FE_CH4", "FE_C2H4")
    if any(c not in df.columns for c in need) or not len(df):
        return {}
    m = {c: float(np.nanmean(df[c].to_numpy(float))) for c in need}
    out = {}
    c1 = m["FE_CO"] + m["FE_CH4"]
    out["C2_C1_ratio"] = m["FE_C2H4"] / c1 if np.isfinite(c1) and c1 > 0 else np.nan
    ys = ("y_CO", "y_CH4", "y_C2H4")
    if all(c in df.columns for c in ys):
        y = {c: float(np.nanmean(df[c].to_numpy(float))) for c in ys}
        carbon = y["y_CO"] + y["y_CH4"] + 2 * y["y_C2H4"]
        out["S_C2H4_pct"] = 200 * y["y_C2H4"] / carbon if np.isfinite(carbon) and carbon > 0 else np.nan
    return out


# The hydrocarbon traces the engine's own figures add next to CO and H2 on a
# Cu run: (column, mathtext label, colour, marker).
HYDROCARBON_TRACES = (("FE_CH4", "FE$_{CH_4}$", PRODUCTS["CH4"].color, "^"),
                      ("FE_C2H4", "FE$_{C_2H_4}$", PRODUCTS["C2H4"].color, "v"))


def hydrocarbon_traces(df) -> list[tuple[str, str, str, str]]:
    """HYDROCARBON_TRACES that have data in this FE table (none on an Ag run)."""
    return [t for t in HYDROCARBON_TRACES if t[0] in df.columns and df[t[0]].notna().any()]


# ═════════════════════════════════════════════════════════════════
#  Liquid products (not seen by the GC; entered from NMR / HPLC)
# ═════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Liquid:
    key: str            # used in file and column names: FE_liq_<key>
    name: str           # plain text
    electrons: int      # electrons per molecule, from CO2
    carbons: int        # carbon atoms per molecule


# Electrons per molecule from CO2 (Kuhl et al., Energy Environ. Sci. 2012, 5, 7050).
LIQUIDS: dict[str, Liquid] = {
    "formate":          Liquid("formate", "Formate", 2, 1),
    "methanol":         Liquid("methanol", "Methanol", 6, 1),
    "acetate":          Liquid("acetate", "Acetate", 8, 2),
    "ethanol":          Liquid("ethanol", "Ethanol", 12, 2),
    "acetaldehyde":     Liquid("acetaldehyde", "Acetaldehyde", 10, 2),
    "ethylene_glycol":  Liquid("ethylene_glycol", "Ethylene glycol", 10, 2),
    "propanol":         Liquid("propanol", "n-Propanol", 18, 3),
    "allyl_alcohol":    Liquid("allyl_alcohol", "Allyl alcohol", 16, 3),
    "propionaldehyde":  Liquid("propionaldehyde", "Propionaldehyde", 16, 3),
    "acetone":          Liquid("acetone", "Acetone", 16, 3),
}
_LIQUID_ALIASES = {
    "formic acid": "formate", "hcooh": "formate", "hcoo-": "formate", "meoh": "methanol",
    "acetic acid": "acetate", "ch3cooh": "acetate", "etoh": "ethanol", "c2h5oh": "ethanol",
    "n-propanol": "propanol", "1-propanol": "propanol", "n propanol": "propanol", "proh": "propanol",
    "ethylene glycol": "ethylene_glycol", "glycol": "ethylene_glycol",
    "allyl alcohol": "allyl_alcohol", "propanal": "propionaldehyde", "ethanal": "acetaldehyde",
}


# In a figure by product the liquids are two groups, in two more colours (dark
# blue, light salmon), stacked in SPLIT_ORDER: neighbours stay apart with a
# colour-vision deficiency (checked: worst neighbouring pair deltaE 32.6 under
# CVD, 49 without; worst of all pairs 14.1 under tritanopia).
LIQUID_GROUP_COLORS = {"FE_liq_C2plus": "#27496d", "FE_liq_C1": "#f3b49f"}
SPLIT_ORDER = ("FE_C2H4", "FE_liq_C2plus", "FE_CH4", "FE_CO", "FE_liq_C1", "FE_H2")


def liquid(name) -> Liquid | None:
    """The liquid product a name stands for ('EtOH', 'n-Propanol', 'acetic acid'), or None."""
    s = str(name or "").strip().lower()
    s = _LIQUID_ALIASES.get(s, s).replace(" ", "_").replace("-", "_")
    if s in LIQUIDS:
        return LIQUIDS[s]
    for q in LIQUIDS.values():
        if q.name.lower() == str(name or "").strip().lower():
            return q
    return None


def liquid_label(key: str) -> str:
    """'FE_liq_ethanol' or 'ethanol' -> 'Ethanol'; the two sums -> their names."""
    k = key[7:] if key.startswith("FE_liq_") else key
    if k == "C2plus":
        return "C₂₊ liquids"
    if k == "C1":
        return "C₁ liquids"
    return LIQUIDS[k].name if k in LIQUIDS else k.replace("_", " ")
