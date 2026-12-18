"""
publication_style.py
====================
Drop-in module that converts the figures from `edra_analysis.py` into a
publication-ready style suitable for ACS / Nature / J. Power Sources /
Joule submission.

USAGE
-----
At the top of your analysis script:

    import publication_style as pubs
    pubs.apply_publication_style()         # one line, replaces your rcParams block

When saving figures:

    pubs.savefig_publication(fig, "figures/101_FE_vs_time")
    # writes both 101_FE_vs_time.pdf (vector, for the manuscript)
    # and       101_FE_vs_time.png (600 dpi raster, for SI / slides)

DESIGN PRINCIPLES
-----------------
1. Single column width = 3.33 in; double column = 6.85 in (ACS/Nature standard).
   Stop using arbitrary figsizes. Choose sw, dw, or full-page.
2. Serif (Times-style) for axis text; tabular figures for tick labels so
   numbers align across panels.
3. Minor ticks on, ticks pointing IN, on all four spines.
4. No gridlines unless the data demand them (your HFR / FE timelines benefit;
   Nyquist plots do not).
5. Colour palette is colour-blind safe (Okabe–Ito + two custom for CO/H2).
6. Panel labels (a), (b), (c) placed inside the axes at upper-left, bold.
7. Vector output (PDF) for line plots; raster (PNG @ 600 dpi) only for
   density / heatmap-style content.

If your target journal mandates sans-serif (e.g. Nature uses Helvetica/Arial),
flip `FONT_FAMILY` to "sans-serif" — everything else still works.
"""
from __future__ import annotations
import os
import logging
from typing import Optional, Sequence

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.figure import Figure


# ═════════════════════════════════════════════════════════════════
#  1.  FIGURE SIZING (use named widths, not magic numbers)
# ═════════════════════════════════════════════════════════════════
# Single-column, double-column, and full-page widths in inches.
# These are the most-common journal standards; tweak if your target differs.
SW = 3.33      # single column (ACS, RSC, Elsevier)
DW = 6.85      # double column / full text width
FP = 7.20      # full page width landscape

# Golden-ratio-ish default heights
SW_H = 2.50
DW_H = 4.20


def figsize(width: str = "single", aspect: float = 0.75) -> tuple[float, float]:
    """Convenience: figsize('double', aspect=0.5) → (6.85, 3.43)."""
    w = {"single": SW, "double": DW, "page": FP}.get(width, DW)
    return (w, w * aspect)


# ═════════════════════════════════════════════════════════════════
#  2.  COLOUR PALETTE (colour-blind safe)
# ═════════════════════════════════════════════════════════════════
# Based on Okabe-Ito, with two custom assignments for the dominant
# species in CO2 electrolysis (CO red-orange, H2 cool blue).
PUB_COLORS = dict(
    CO   = "#a61c3c",   # crimson     – CO2RR product (as edra_products.PRODUCTS)
    H2   = "#8e44ad",   # purple      – HER product
    TOT  = "#009E73",   # green       – total / sum
    EWE  = "#56195A",   # deep purple – potential
    J    = "#1F2C56",   # navy        – current density
    PH   = "#E69F00",   # orange      – pH
    COND = "#56B4E9",   # sky blue    – conductivity
    MFC  = "#0E3D59",   # dark navy   – gas flow
    OCV  = "#7B3F99",   # violet      – OCV
    GC   = "#CC79A7",   # rose        – GC sampling
    CARB = "#117733",   # dark green  – carbonate
    NEUT = "#888888",   # neutral grey
)

# ── SHADE FAMILIES ──────────────────────────────────────────────────
# One HUE per physical quantity, several SHADES within it for related
# series.  This is the visual grammar Nature-family figures use: a reader
# should be able to say "everything teal is impedance, everything coral is
# selectivity" before reading a single legend entry, and shades within a hue
# encode ordering (light -> dark = slow -> fast, or first -> last).
# Anchors are colour-blind checked (deuteranopia/protanopia distinct).
SHADE_FAMILIES = {
    "selectivity": "#C2401C",   # coral/vermillion – FE, products
    "impedance":   "#0F6B6B",   # deep teal        – DRT bands, R
    "potential":   "#4A2E70",   # aubergine        – E, E iR-free
    "flow":        "#8C6D1F",   # ochre            – gas flows, GC
    "neutral":     "#4D4D4D",   # graphite         – guides, fits
}


def shades(family: str, n: int, lo: float = 0.35, hi: float = 1.0) -> list:
    """n shades of one family hue, light -> dark.

    Built by blending the anchor towards white, which preserves the hue while
    stepping lightness -- so a greyscale print keeps the ordering (journals
    still ask).  lo/hi set the lightness span; the defaults keep even the
    palest shade legible on white.
    """
    import matplotlib.colors as mcolors
    base = np.array(mcolors.to_rgb(SHADE_FAMILIES.get(family, family)))
    if n <= 0:
        return []
    if n == 1:
        return [mcolors.to_hex(base)]
    out = []
    for i in range(n):
        f = lo + (hi - lo) * i / (n - 1)
        out.append(mcolors.to_hex(1 - f * (1 - base)))
    return out


def band_shades(n: int, split: Optional[int] = None) -> list:
    """Colours for n frequency windows of the DRT, lowest first, using the shade grammar.

    One family of shades reads beautifully in a legend but poorly on the plot
    when several traces cross constantly, which DRT bands do.  So when `split`
    is given, bands 1..split take shades of the FLOW family (ochre; the
    slow/transport side) and the rest take shades of the IMPEDANCE family
    (teal; the fast/interfacial side) -- two hues carrying the physics, shades
    carrying the ordering within each.  With split=None all n are teal shades.
    """
    if split is None or split <= 0 or split >= n:
        return shades("impedance", n)
    return (shades("flow", split, lo=0.55) +
            shades("impedance", n - split, lo=0.55))


def band_line_widths(n: int, lo: float = 0.95, hi: float = 2.3) -> list:
    """Line widths matched to `band_shades`, LIGHTEST FIRST and THICKEST.

    A pale line and a dark line of equal width do not read as equally present:
    the pale one recedes.  Weighting inversely to shade equalises perceived
    weight, so a four-step ramp stays legible without compressing the ramp
    itself.  Compression is the obvious alternative and it is the wrong trade --
    raising the lightest shade from 1.7:1 to 2.8:1 contrast also halves the
    luminance gap between adjacent shades (0.098 -> 0.053), so the curves become
    easier to SEE and harder to TELL APART.  For a multi-band plot the second
    property matters more.

    Returns widths in points, aligned index-for-index with band_shades(n).
    """
    if n <= 0:
        return []
    if n == 1:
        return [0.5 * (lo + hi)]
    return [hi - (hi - lo) * i / (n - 1) for i in range(n)]


def band_style(n: int, split: Optional[int] = None) -> list:
    """[(colour, linewidth), ...] for n bands -- the pairing to use everywhere.

    Keeping colour and width together stops the two drifting apart when a figure
    is edited: the width IS part of the encoding, not decoration.
    """
    return list(zip(band_shades(n, split=split), band_line_widths(n)))


def shaded_cmap(family: str):
    """A white->family-hue colormap, e.g. for a DRT map that should sit in the
    same visual language as the band traces around it."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        f"pub_{family}", ["#FFFFFF", SHADE_FAMILIES.get(family, family)])


# Sequential colourmap for ordered loop data – use viridis (perceptually
# uniform, colour-blind safe). Plasma is also fine but viridis is the
# Nature / Science house standard.
LOOP_CMAP = mpl.colormaps["viridis"]

# Categorical palette for scan rates / discrete series.
PUB_SCAN_COLS = ["#D55E00", "#0072B2", "#009E73",
                 "#CC79A7", "#56B4E9", "#E69F00"]


def loop_colours(n: int) -> list:
    """Return n colours from the publication loop colourmap."""
    if n <= 0:
        return []
    if n == 1:
        return [LOOP_CMAP(0.5)]
    return [LOOP_CMAP(i / (n - 1)) for i in range(n)]


# ═════════════════════════════════════════════════════════════════
#  3.  GLOBAL rcParams – the heart of the makeover
# ═════════════════════════════════════════════════════════════════
FONT_FAMILY = "sans-serif"   # change to "serif" for journals that want Times

# Arial first, as requested. Helvetica is the metric-compatible Mac/Linux twin,
# Liberation Sans the metric-compatible open clone, and DejaVu Sans is the
# last resort because it SHIPS WITH MATPLOTLIB and so is guaranteed present --
# without a guaranteed tail the stack can fall through to a font named
# 'default' that is missing superscript glyphs.
_SANS_STACK = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
               "DejaVu Sans", "sans-serif"]
_SERIF_STACK = ["Times New Roman", "Liberation Serif", "Nimbus Roman",
                "DejaVu Serif", "serif"]


def font_report() -> str:
    """Say which font matplotlib will ACTUALLY use, and warn if it is not the
    first choice. Arial ships with Windows and Office but not with Linux or
    matplotlib, so on another machine the figures can silently change font."""
    from matplotlib.font_manager import findfont, FontProperties
    import os as _os
    want = _SANS_STACK if FONT_FAMILY == "sans-serif" else _SERIF_STACK
    got = _os.path.basename(findfont(FontProperties(family=want[0])))
    ok = want[0].lower().replace(" ", "") in got.lower().replace(" ", "")
    if ok:
        return f"Font: {want[0]} (resolved to {got})"
    return (f"Font: {want[0]} NOT found -- matplotlib resolved to {got}. "
            f"Figures will not be in {want[0]}; install it or accept the "
            f"fallback.")


def apply_publication_style(font_family: str = FONT_FAMILY) -> None:
    """Apply journal-ready matplotlib rcParams. Call once at startup."""
    serif_stack = list(_SERIF_STACK)
    sans_stack  = list(_SANS_STACK)

    plt.rcParams.update({
        # ── Fonts ────────────────────────────────────────────────
        "font.family":          font_family,
        "font.serif":           serif_stack,
        "font.sans-serif":      sans_stack,
        "font.size":            9,
        "axes.titlesize":       9,
        "axes.titleweight":     "regular",
        "axes.labelsize":       9,
        "axes.labelweight":     "regular",
        "xtick.labelsize":      8,
        "ytick.labelsize":      8,
        "legend.fontsize":      8,
        "legend.title_fontsize": 8,
        "figure.titlesize":     10,

        # ── Math text uses same family as surrounding text ──────
        # "regular" makes $...$ render in the TEXT font (Arial) instead of an
        # italic math font, so "$R_{ct}$" matches the rest of the label. The
        # fallback is what stops a missing glyph becoming a hollow box: anything
        # Arial lacks is fetched from Computer Modern rather than substituted
        # with a dummy symbol.
        "mathtext.fontset":     "stix" if font_family == "serif" else "dejavusans",
        "mathtext.default":     "regular",
        "mathtext.fallback":    "cm",
        "axes.unicode_minus":   True,

        # ── Lines & markers ─────────────────────────────────────
        "lines.linewidth":      1.2,
        "lines.markersize":     4.0,
        "lines.markeredgewidth": 0.6,

        # ── Axes ────────────────────────────────────────────────
        "axes.linewidth":       0.8,
        "axes.edgecolor":       "#222222",
        "axes.labelcolor":      "#222222",
        "axes.titlepad":        4,
        "axes.spines.top":      True,
        "axes.spines.right":    True,
        "axes.grid":            False,
        "axes.axisbelow":       True,

        # ── Ticks: in, on all four spines, with minor ticks ─────
        "xtick.direction":      "in",
        "ytick.direction":      "in",
        "xtick.top":            True,
        "ytick.right":          True,
        "xtick.minor.visible":  True,
        "ytick.minor.visible":  True,
        "xtick.major.size":     3.5,
        "ytick.major.size":     3.5,
        "xtick.minor.size":     1.8,
        "ytick.minor.size":     1.8,
        "xtick.major.width":    0.7,
        "ytick.major.width":    0.7,
        "xtick.color":          "#222222",
        "ytick.color":          "#222222",

        # ── Legend ──────────────────────────────────────────────
        "legend.frameon":       True,
        "legend.framealpha":    0.92,
        "legend.fancybox":      False,
        "legend.edgecolor":     "#888888",
        "legend.borderpad":     0.4,
        "legend.handlelength":  1.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,

        # ── Figure & saving ─────────────────────────────────────
        "figure.dpi":           120,
        "figure.facecolor":     "white",
        "savefig.facecolor":    "white",
        "savefig.dpi":          600,        # raster fallback
        "savefig.bbox":         "tight",
        "savefig.pad_inches":   0.02,
        "savefig.format":       "pdf",     # journals want vector
        "pdf.fonttype":         42,         # embed fonts as TrueType, not Type-3
        "ps.fonttype":          42,
        "svg.fonttype":         "none",     # editable text in SVG
    })

    # Convert Unicode super/subscripts to mathtext the moment any text is set --
    # before tight_layout() or draw() can ask a font for a glyph it hasn't got.
    install_unicode_script_guard()
    install_glyph_warning_dedup()


# ═════════════════════════════════════════════════════════════════
#  4.  HELPERS for use INSIDE individual fig_* functions
# ═════════════════════════════════════════════════════════════════
# ═════════════════════════════════════════════════════════════════
#  3b.  UNICODE SUPER/SUBSCRIPT SANITISER
# ═════════════════════════════════════════════════════════════════
# Literal Unicode superscripts and subscripts ("mA cm⁻²", "H₂") are the usual
# cause of "Font 'x' does not have a glyph for '\u207b' ... substituting with a
# dummy symbol". Font coverage of the U+2070-209F blocks is patchy -- Arial in
# particular is missing most of the superscript block -- and matplotlib's math
# fonts do not carry them at all, so anything inside $...$ is worse still. A
# hollow box in an axis label is a publication blocker, and chasing the offending
# string through every plotting module is endless.
#
# So instead of relying on fonts having these characters, rewrite them into
# mathtext, which matplotlib always renders. Call sanitize_unicode_scripts(fig)
# once before saving and the problem cannot occur, whichever module made the
# label. This is deliberately done at save time rather than by editing labels at
# their source: it catches modules this file has never heard of.
_SUP_MAP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5",
            "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-",
            "⁼": "=", "⁽": "(", "⁾": ")", "ⁿ": "n", "ⁱ": "i"}
_SUB_MAP = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5",
            "₆": "6", "₇": "7", "₈": "8", "₉": "9", "₊": "+", "₋": "-",
            "₌": "=", "₍": "(", "₎": ")", "ₐ": "a", "ₑ": "e", "ₒ": "o",
            "ₓ": "x", "ₕ": "h", "ₖ": "k", "ₗ": "l", "ₘ": "m", "ₙ": "n",
            "ₚ": "p", "ₛ": "s", "ₜ": "t"}


def _rewrite_scripts(s: str) -> str:
    """Replace runs of Unicode super/subscripts with mathtext equivalents.

    "mA cm⁻²" -> "mA cm$^{-2}$";  "H₂O" -> "H$_{2}$O". Runs are collapsed so
    "x⁻¹²" becomes one $^{-12}$ rather than three separate groups.

    Strings that ALREADY contain mathtext are the important case, not the
    exception: "C$_{dl}$ (mF cm⁻²)" is exactly the label that fails, because
    matplotlib sends the whole string through the math engine once it sees a '$',
    and the math fonts have no U+207B at all. So split on the '$' delimiters and
    rewrite only the segments OUTSIDE math mode -- that keeps the delimiters
    balanced. Inside math mode the characters are downgraded to their ASCII
    equivalents, which renders a normal-height glyph rather than a hollow box.
    """
    if not s:
        return s
    if not any(ch in _SUP_MAP or ch in _SUB_MAP for ch in s):
        return s
    parts = s.split("$")
    for k, seg in enumerate(parts):
        if not seg:
            continue
        if k % 2:                       # inside $...$ -> ASCII downgrade only
            parts[k] = "".join(_SUP_MAP.get(c, _SUB_MAP.get(c, c)) for c in seg)
            continue
        out, i, n = [], 0, len(seg)
        while i < n:
            for mp, mark in ((_SUP_MAP, "^"), (_SUB_MAP, "_")):
                if seg[i] in mp:
                    j, run = i, []
                    while j < n and seg[j] in mp:
                        run.append(mp[seg[j]])
                        j += 1
                    out.append(f"${mark}{{{''.join(run)}}}$")
                    i = j
                    break
            else:
                out.append(seg[i])
                i += 1
        parts[k] = "".join(out)
    return "$".join(parts)


def sanitize_unicode_scripts(fig) -> int:
    """Rewrite Unicode super/subscripts as mathtext in every text object of
    `fig` -- titles, axis labels, tick labels, legend entries, annotations.
    Returns the number of strings changed. Safe to call on any figure.

    With the set_text guard installed (install_unicode_script_guard) every
    string was already rewritten when it was set, so there is nothing to do;
    walking every artist of a large figure costs seconds. Set
    EDRA_AUDIT_SCRIPTS=1 to walk them anyway and report any string changed."""
    import os
    from matplotlib.text import Text
    audit = os.environ.get("EDRA_AUDIT_SCRIPTS") == "1"
    if getattr(Text.set_text, "_pubstyle_script_guard", False) and not audit:
        return 0
    n = 0
    for t in fig.findobj(Text):
        try:
            old = t.get_text()
        except Exception:
            continue
        new = _rewrite_scripts(old)
        if new != old:
            if audit:
                print(f"   [audit] script rewritten at save time: {old!r}")
            t.set_text(new)
            n += 1
    return n


def install_unicode_script_guard() -> bool:
    """Sanitise super/subscripts AT THE MOMENT ANY TEXT IS SET, globally.

    Doing it at save time is too late: most fig_* functions call tight_layout()
    while building the figure, and tight_layout -- like canvas.draw() and
    get_tightbbox() -- measures text, which needs glyphs, which fires the
    "does not have a glyph" warning right there. By then the label has already
    been rendered once with a dummy symbol and the layout has been computed from
    its wrong width.

    So wrap matplotlib.text.Text.set_text, which every high-level call funnels
    through -- set_xlabel, set_title, legend, annotate, tick formatters. Any
    Unicode super/subscript is converted to mathtext before matplotlib ever looks
    for a glyph, so no module needs changing and none can reintroduce the problem.

    Idempotent: safe against repeated apply_publication_style() calls, which is
    what happens every time Spyder re-runs with module reloading. Returns True if
    the guard was installed by this call, False if it was already active.
    """
    from matplotlib.text import Text
    if getattr(Text.set_text, "_pubstyle_script_guard", False):
        return False
    _orig_set_text = Text.set_text

    def set_text(self, s):
        if isinstance(s, str):
            s = _rewrite_scripts(s)
        return _orig_set_text(self, s)

    set_text._pubstyle_script_guard = True
    set_text.__doc__ = getattr(_orig_set_text, "__doc__", None)
    set_text.__name__ = "set_text"
    Text.set_text = set_text
    return True


class _DedupGlyphFilter(logging.Filter):
    """Collapse repeated identical font-glyph warnings to one line each.

    The guard above should mean there are none, but if a glyph outside the
    super/subscript blocks is ever missing, one warning is informative and four
    hundred identical ones bury the rest of the log.
    """

    def __init__(self):
        super().__init__()
        self._seen = set()

    def filter(self, record):
        msg = str(record.getMessage())
        if "does not have a glyph" not in msg:
            return True
        if msg in self._seen:
            return False
        self._seen.add(msg)
        record.msg = msg + "  [further identical warnings suppressed]"
        record.args = ()
        return True


def install_glyph_warning_dedup() -> None:
    """Attach the de-duplicating filter to matplotlib's mathtext/font loggers."""
    flt = _DedupGlyphFilter()
    for name in ("matplotlib._mathtext", "matplotlib.mathtext",
                 "matplotlib.font_manager", "matplotlib.texmanager"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _DedupGlyphFilter) for f in lg.filters):
            lg.addFilter(flt)


def panel_label(ax, label: str, x: float = 0.02, y: float = 0.96,
                weight: str = "bold", fontsize: int = 10) -> None:
    """Place an (a), (b), (c) label inside the upper-left of an axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            ha="left", va="top",
            fontsize=fontsize, fontweight=weight,
            bbox=dict(boxstyle="round,pad=0.18",
                      fc="white", ec="none", alpha=0.7))


def tighten_ticks(ax, n_major: int = 5, n_minor: int = 4) -> None:
    """Force a sensible number of major/minor ticks on both axes."""
    ax.xaxis.set_major_locator(mticker.MaxNLocator(n_major))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(n_major))
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(n_minor))
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(n_minor))


def loop_colourbar(fig, mappable_or_ax, n: int, label: str = "Loop number",
                   pad: float = 0.015, shrink: float = 0.85) -> None:
    """Standardised colourbar for loop-coloured plots."""
    if n <= 1:
        return
    sm = plt.cm.ScalarMappable(cmap=LOOP_CMAP,
                                norm=mpl.colors.Normalize(vmin=1, vmax=n))
    sm.set_array([])
    if isinstance(mappable_or_ax, plt.Axes):
        cb = fig.colorbar(sm, ax=mappable_or_ax, pad=pad, shrink=shrink)
    else:
        cb = fig.colorbar(mappable_or_ax, pad=pad, shrink=shrink)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7, width=0.7, length=2.5)
    cb.outline.set_linewidth(0.7)
    n_ticks = min(n, 6)
    cb.set_ticks(np.linspace(1, n, n_ticks, dtype=int))


def add_phase_shading(ax, t_ramp_end: Optional[float],
                      t_max: float,
                      ramp_color: str = PUB_COLORS["CO"],
                      loop_color: str = PUB_COLORS["H2"],
                      alpha: float = 0.05) -> None:
    """Shade the ramp and loop phases of a timeline plot."""
    if t_ramp_end is None or t_ramp_end <= 0:
        return
    ax.axvspan(0, t_ramp_end, alpha=alpha, color=ramp_color, zorder=0)
    ax.axvspan(t_ramp_end, t_max, alpha=alpha, color=loop_color, zorder=0)


def annotate_phase_bands(ax, t_ramp_end: float, t_max: float,
                          y_frac: float = 0.97) -> None:
    """Add 'Ramp' and 'Loop' labels above shaded bands."""
    if t_ramp_end <= 0:
        return
    yt = ax.get_ylim()[0] + y_frac * (ax.get_ylim()[1] - ax.get_ylim()[0])
    ax.text(t_ramp_end / 2, yt, "Current ramp",
            ha="center", va="top", fontsize=7,
            color=PUB_COLORS["CO"], style="italic")
    ax.text((t_ramp_end + t_max) / 2, yt, "Constant-current loops",
            ha="center", va="top", fontsize=7,
            color=PUB_COLORS["H2"], style="italic")


# ═════════════════════════════════════════════════════════════════
#  5.  SAVE FUNCTION (vector + raster, deterministic naming)
# ═════════════════════════════════════════════════════════════════
def savefig_publication(fig: Figure, path_no_ext: str,
                         formats: Sequence[str] = ("pdf", "png"),
                         dpi_png: int = 600) -> list[str]:
    """
    Save a figure as vector PDF (primary) + raster PNG (backup).
    Returns list of paths written.

    Example
    -------
    >>> pubs.savefig_publication(fig, "figures/101_FE_vs_time")
    ['figures/101_FE_vs_time.pdf', 'figures/101_FE_vs_time.png']
    """
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    written = []
    for ext in formats:
        path = f"{path_no_ext}.{ext}"
        if ext == "png":
            fig.savefig(path, dpi=dpi_png, bbox_inches="tight",
                        pad_inches=0.02, facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight",
                        pad_inches=0.02, facecolor="white")
        written.append(path)
    return written


# ═════════════════════════════════════════════════════════════════
#  6.  CONVENIENCE: post-process every figure produced by
#      `make_all_figures` to apply the publication style to titles
#      and panel labels without rewriting each fig_* function.
# ═════════════════════════════════════════════════════════════════
def strip_titles_for_manuscript(figs: dict) -> None:
    """
    Remove on-figure titles (manuscript figures carry only captions).
    """
    for name, fig in figs.items():
        fig.suptitle("")
        for ax in fig.get_axes():
            ax.set_title("")


def relabel_panels(fig, labels: Sequence[str] = ("a", "b", "c", "d")) -> None:
    """Add (a), (b), … labels to every subplot in `fig`."""
    axes = [ax for ax in fig.get_axes() if not ax.get_label() == "<colorbar>"]
    for ax, lab in zip(axes, labels):
        panel_label(ax, f"({lab})")


def replace_color_dict_in_module(edra_module) -> None:
    """
    Monkey-patch the colour dict in your edra_analysis module to use the
    publication palette. Call once after `import edra_analysis as ca`:

        import publication_style as pubs
        import edra_analysis as ca
        pubs.apply_publication_style()
        pubs.replace_color_dict_in_module(ca)

    All subsequent fig_* calls will use the new colours automatically.
    """
    edra_module.C.update(PUB_COLORS)
    if hasattr(edra_module, "SCAN_COLS"):
        edra_module.SCAN_COLS[:] = PUB_SCAN_COLS
    # Replace loop-colour helper if present
    if hasattr(edra_module, "_loop_colours"):
        edra_module._loop_colours = loop_colours
