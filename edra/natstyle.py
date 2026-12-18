"""Nature-style figures: one style for every paper figure the app draws.

Rules applied (research-figure-guide.nature.com): 183 mm double-column width
(89 mm single column), at most 170 mm tall, one sans-serif family, text
5.5-7 pt, panel letters 8 pt bold lower case, lines 0.25-1 pt, labels in
sentence case, fonts embedded as TrueType (type 42).

The palette is the one of the manuscript figures: four fixed frequency windows,
four cell states, CO and H2. `Canvas` places axes in millimetres from the
top-left corner, so a layout is written the way it is measured on the page.

Nothing here changes matplotlib's global settings: draw inside `context()`.
"""
from __future__ import annotations

import io

MM = 1 / 25.4
W_MM, W1_MM, HMAX_MM = 183.0, 89.0, 170.0
FS_MIN, FS_MAX, FS_PANEL = 5.5, 7.0, 8.0
LW_MAX, LW_AXES, LW_TICK = 1.0, 0.75, 0.6

# frequency windows of the DRT (label, from Hz, to Hz) and their colours
WINDOWS = [("0.1–2 Hz", 0.1, 2.0), ("2–20 Hz", 2.0, 20.0), ("20–250 Hz", 20.0, 250.0),
           ("0.25–2 kHz", 250.0, 2000.0)]
BANDS = {"0.1–2 Hz": "#c5b085", "2–20 Hz": "#8b6914", "20–250 Hz": "#7fb2b2",
         "0.25–2 kHz": "#006d68", "above 2 kHz": "#b5b5b5"}
BAND_RAMP = ["#c5b085", "#8b6914", "#7fb2b2", "#006d68", "#b5b5b5", "#5b6f8f"]   # for other window sets
# cell states: CO-selective, transition, HER-selective (drawn dashed), recovery
STATES = {"I": "#0f6e66", "II": "#d59a1c", "III": "#c9432e", "IV": "#4a7ec2"}
STATE_NAMES = {"I": "CO-selective", "II": "transition", "III": "HER-selective", "IV": "recovery"}
LS_III = (0, (4.0, 1.6))
FE_CO, FE_H2 = "#a61c3c", "#8e44ad"
INK, INK2, SHADE, CO2_LOST = "#1f2a37", "#555b66", "#e6e6e6", "#2a7f9e"
FE_H2_LABEL = r"H$_2$ FE (%)"
FAMILIES = ["Arial", "Helvetica", "Liberation Sans", "Arimo", "Nimbus Sans", "DejaVu Sans"]


def family() -> str:
    """The first of the sans-serif families Nature accepts that is installed."""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    return next((f for f in FAMILIES if f in have), "DejaVu Sans")


def rc(dpi: int = 600) -> dict:
    fam = family()
    return {"font.family": fam, "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
            "axes.linewidth": LW_AXES, "axes.edgecolor": "black", "lines.linewidth": 1.0,
            "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
            "xtick.major.width": LW_TICK, "ytick.major.width": LW_TICK,
            "xtick.major.size": 2.5, "ytick.major.size": 2.5,
            "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
            "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
            "legend.frameon": False, "mathtext.fontset": "custom", "mathtext.rm": fam,
            "mathtext.it": fam + ":italic", "mathtext.bf": fam + ":bold", "mathtext.cal": fam,
            "mathtext.sf": fam, "mathtext.tt": fam, "mathtext.bfit": fam + ":italic:bold",
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
            "savefig.dpi": dpi, "figure.dpi": 100, "pdf.fonttype": 42, "ps.fonttype": 42,
            "svg.fonttype": "none"}


def context(dpi: int = 600):
    """Style context that starts from matplotlib's defaults (the engine sets
    global rcParams that must not leak into a paper figure)."""
    import matplotlib
    matplotlib.use("Agg")
    return matplotlib.style.context(["default", rc(dpi)])


class Canvas:
    """A figure whose axes are placed in millimetres from the top-left corner."""

    def __init__(self, h_mm: float, w_mm: float = W_MM):
        import matplotlib.pyplot as plt
        self.w, self.h = w_mm, h_mm
        self.fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", 7)
        kw.setdefault("va", "top")
        kw.setdefault("ha", "left")
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def letter(self, x, y, s):
        return self.fig.text(x / self.w, 1 - y / self.h, s, fontsize=FS_PANEL, fontweight="bold",
                             va="top", ha="left")


def _is_panel_letter(t) -> bool:
    s = t.get_text()
    return len(s) == 1 and s in "abcdefgh" and str(t.get_fontweight()) in ("bold", "700", "600")


def sentence_case(fig) -> None:
    """Capitalise the first letter of every label that starts with a lower-case
    letter (panel letters, units and maths are left alone)."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        s = t.get_text()
        if (len(s) > 1 and "a" <= s[0] <= "z" and not _is_panel_letter(t)
                and not s.startswith(("pH", "sccm", "mL ", "mM", "mA"))):
            t.set_text(s[0].upper() + s[1:])


def check(fig) -> dict:
    """What a figure measures against the rules: text and line ranges, size."""
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    ts = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip() and not _is_panel_letter(t)]
    lw = [l.get_linewidth() for l in fig.findobj(Line2D) if l.get_linewidth() > 0 and l.get_visible()]
    w, h = fig.get_size_inches()
    return dict(text_min=min(ts) if ts else None, text_max=max(ts) if ts else None,
                line_min=min(lw) if lw else None, line_max=max(lw) if lw else None,
                width_mm=w / MM, height_mm=h / MM, too_tall=h / MM > HMAX_MM, font=family())


def render(fig, fmt: str = "png", dpi: int = 600) -> bytes:
    """PNG / PDF / SVG bytes at the size the figure was laid out in."""
    buf = io.BytesIO()
    with context(dpi):
        fig.savefig(buf, format=fmt, dpi=dpi)
    return buf.getvalue()


_ELEMENTS = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br "
                "Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er "
                "Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi".split())
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


def tex(s: str) -> str:
    """A label as it is typed, set the way it is printed: 'KHCO3' and 'IrO2'
    get subscripts, 'cm2', 'mA cm-2' and 'mL min-1' get superscripts. Text
    that already holds maths ($...$) is returned as it is. A word counts as
    a formula when it is made of element symbols and numbers only ('X37-50'
    and 'D520' are names and stay as typed)."""
    import re
    s = str(s or "")
    if "$" in s:
        return s
    s = re.sub(r"[₀-₉₊₋]+", lambda m: "_{" + m.group(0).translate(_SUB) + "}", s)
    s = re.sub(r"[⁰¹²³⁴-⁹⁺⁻]+", lambda m: "^{" + m.group(0).translate(_SUP) + "}", s)
    s = re.sub(r"(?<![A-Za-z])(cm|mm|min|mL|mol|kg|L|h|s|m)(-[1-3]|[23])(?![0-9A-Za-z])", r"\1^{\2}", s)

    def formula(m):
        w = m.group(0)
        parts = re.findall(r"([A-Z][a-z]?)(\d*)", w)
        if "".join(a + b for a, b in parts) != w or not all(a in _ELEMENTS for a, _ in parts):
            return w
        if not any(b for _, b in parts) or (len(parts) == 1 and parts[0][1] == "1"):
            return w
        return "".join(a + (f"_{{{b}}}" if b else "") for a, b in parts)

    s = re.sub(r"(?<![A-Za-z0-9_{^\-])[A-Z][A-Za-z0-9]*(?![A-Za-z0-9\-])", formula, s)
    s = re.sub(r"([_^])\{([^}]*)\}", r"$\1{\2}$", s)             # maths sets "-" as a minus sign
    return s.replace("$$", "")


def nice(lo: float, hi: float, step: float, pad: float = 0.0) -> tuple[float, float]:
    """Axis limits on multiples of `step` that hold [lo, hi] with `pad` to spare."""
    import math
    return (math.floor((lo - pad) / step + 1e-9) * step, math.ceil((hi + pad) / step - 1e-9) * step)
