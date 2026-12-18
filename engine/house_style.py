"""One look for every figure the analysis saves.

The figures are drawn by a dozen modules written at different times, each with
its own font sizes, line widths, legends and colours. Rather than restyling
each one by hand, the look is applied in ONE place: when a figure is saved
(a wrapper around ``Figure.savefig``, installed by :func:`install`). It follows
the figures of the manuscript and its supplementary information:

  * **typography in page units.** A figure may be laid out at any size. Its
    text and lines are set so that, placed at the double-column width of a
    journal page (183 mm), text is 5.5 to 7 pt, panel letters 8 pt and lines
    0.4 to 1 pt. A figure 12 inches wide therefore keeps larger text than one
    7 inches wide; on the page both look the same;
  * one sans-serif family, ticks pointing in, no grid, legends without a box
    (on a white ground, so that they stay readable over data), titles and axis
    labels in sentence case;
  * **products in the same colour everywhere**: a curve, bar or legend entry
    labelled CO, H2, CH4 or C2H4 (FE, partial current, mole fraction ...) gets
    the colour of that product, whichever module drew it.

Nothing here changes a number: the figure is restyled after it has been drawn,
and the plotted data are captured from the same figure (edra_figure_capture).

It also decides WHICH figures are drawn (see figure_guide): with the setting
FIGURE_SET = main, a figure that only repeats what a main figure shows is not
rendered. Its plotted data are still captured as CSV, so nothing that reads
``figure_data`` loses its input.
"""
from __future__ import annotations

import os
import re

PAGE_W_IN = 183.0 / 25.4          # double-column width of a journal page
TEXT_MIN, TEXT_MAX, PANEL = 5.5, 7.0, 8.0     # points on the page
LINE_MIN, LINE_MAX = 0.4, 1.0
MARK_MIN, MARK_MAX = 1.2, 3.2
LW_AXES, LW_TICK, LW_MINOR = 0.75, 0.6, 0.45
TICK_LEN, MINOR_LEN = 2.5, 1.5
GROW_MAX = 1.3                    # text is enlarged by at most this factor (a layout made for small text must survive)

# products: one colour each, defined once in edra_products.py (the app's own
# plots take them from there too)
try:
    import edra_products as _PR
    PRODUCT_COLOURS = {k: p.color for k, p in _PR.PRODUCTS.items()}
except Exception:                                   # used on its own, outside the engine folder
    PRODUCT_COLOURS = {"CO": "#a61c3c", "H2": "#8e44ad", "CH4": "#2a9d8f", "C2H4": "#d59a1c"}
INK = "#1f2a37"

# frequency windows of the DRT, as in the manuscript (low to high frequency)
BAND_COLOURS = ["#c5b085", "#8b6914", "#7fb2b2", "#006d68", "#b5b5b5"]

# words that keep their capital in a sentence-case label
PROPER = {"Faradaic", "Nyquist", "Bode", "Randles", "Tafel", "Warburg", "Kramers", "Kronig", "Kramers–Kronig",
          "Hilbert", "Hellinger", "Pearson", "Brug", "Ohm", "Lomb", "Scargle", "Nernstian", "Nafion", "Shimadzu",
          "Python", "Excel", "Jensen", "Shannon", "Tikhonov", "Gaussian", "Coulomb", "Faraday", "Celsius",
          "Kelvin", "Hz", "Re", "Im"}

_STATE = {"installed": False, "original": None, "figure_set": "all", "style": True, "log": print,
          "extra_seen": set()}


# ─────────────────────────────────────────────────────────────────
#  labels
# ─────────────────────────────────────────────────────────────────
def _plain(label: str) -> str:
    """A label without mathtext markup: 'FE$_{CO}$' -> 'FECO', 'CO$_2$ out' -> 'CO2 out'."""
    s = str(label or "")
    s = re.sub(r"\\(mathrm|mathregular|text|rm|,|;|!)", "", s)
    s = s.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    return re.sub(r"[${}_\\^]", "", s)


def product_of(label) -> str | None:
    """Which product a curve labelled `label` shows (None if it is not one).
    'CO' must not be read into CO2, CO2RR, COND or a file name."""
    s = _plain(label)
    if not s or s.startswith("_") or len(s) > 60:
        return None
    if re.search(r"C2H4", s):
        return "C2H4"
    if re.search(r"CH4", s):
        return "CH4"
    if re.search(r"(?<![A-Za-z])H2(?![A-Za-z0-9])", s) or re.search(r"(FE|j|i|y) ?H2\b", s):
        return "H2"
    t = re.sub(r"CO2\w*|CO3\w*|HCO3\w*", " ", s)                      # CO2, CO2RR, carbonate: not the product CO
    if re.search(r"(?<![A-Za-z])CO(?![A-Za-z0-9])", t) or re.search(r"(FE|j|i|y) ?CO\b", t):
        return "CO"
    return None


def sentence_case(text: str) -> str:
    """'Faradaic Efficiency vs Current Density' -> 'Faradaic efficiency vs
    current density'. Only plain Capitalised words are lowered; acronyms,
    units, names (PROPER), mathtext and the first word are left as they are."""
    if not text or len(text) < 4:
        return text
    parts = text.split("$")
    first_done = False
    for i in range(0, len(parts), 2):                                 # outside mathtext only
        out = []
        for tok in re.split(r"(\s+)", parts[i]):
            core = tok.strip("()[],.;:!?–—-·|/\"'")
            plain_word = core.isalpha() and core[:1].isupper() and core[1:].islower() and len(core) > 2
            if not core or not core.isalpha():
                out.append(tok)
                if core[:1].isalpha():
                    first_done = True
                continue
            if not first_done:
                first_done = True
                out.append(tok)
                continue
            if plain_word and core not in PROPER and not out_ends_sentence(out):
                tok = tok.replace(core, core.lower(), 1)
            out.append(tok)
        parts[i] = "".join(out)
    return "$".join(parts)


def out_ends_sentence(out: list) -> bool:
    """True when the text so far ends a sentence or a heading part: the next word keeps its capital."""
    prev = "".join(out).rstrip()
    return bool(re.search(r"(\(\w\)|[:—?!|])$", prev))


# ─────────────────────────────────────────────────────────────────
#  the look
# ─────────────────────────────────────────────────────────────────
def _is_panel_letter(t) -> bool:
    s = t.get_text().strip()
    return (len(s) == 1 and s.isalpha() and str(t.get_fontweight()) in ("bold", "700", "600", "heavy")) \
        or bool(re.fullmatch(r"\(?[a-h]\)", s) and str(t.get_fontweight()) in ("bold", "700", "600", "heavy"))


def _clamp(v, lo, hi):
    return min(max(v, lo), hi)


def _recolour(artist, colour) -> None:
    """Give one plotted artist (line, bar, area, markers) the colour of its product."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    try:
        if isinstance(artist, Line2D):
            hollow = str(artist.get_markerfacecolor()).lower() in ("none", "white", "w", "#ffffff")
            artist.set_color(colour)
            artist.set_markeredgecolor(colour)
            if not hollow:
                artist.set_markerfacecolor(colour)
        elif isinstance(artist, Patch):
            alpha = artist.get_alpha()
            artist.set_facecolor(colour)
            if alpha is not None:
                artist.set_alpha(alpha)
        elif isinstance(artist, Collection):
            if len(artist.get_facecolor()):
                a = artist.get_alpha()
                artist.set_facecolor(colour)
                if a is not None:
                    artist.set_alpha(a)
            if len(artist.get_edgecolor()) and not len(artist.get_facecolor()):
                artist.set_edgecolor(colour)
    except Exception:
        pass


def _hex(colour) -> str | None:
    from matplotlib.colors import to_hex
    try:
        return to_hex(colour, keep_alpha=False).lower()
    except Exception:
        return None


def _colours_of(artist) -> set:
    """The colours one artist is drawn in (as hex)."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    out = set()
    try:
        if isinstance(artist, Line2D):
            out.add(_hex(artist.get_color()))
        elif isinstance(artist, Patch):
            out.add(_hex(artist.get_facecolor()))
        elif isinstance(artist, Collection):
            for c in list(artist.get_facecolor()) + list(artist.get_edgecolor()):
                out.add(_hex(c))
    except Exception:
        pass
    return {c for c in out if c}


def _legend_rows(lg):
    """(artists of the handle, text) of every entry of a legend."""
    rows = []
    try:
        for col in lg._legend_handle_box.get_children():
            for row in col.get_children():
                kids = row.get_children()
                if len(kids) < 2:
                    continue
                txt = kids[1].get_text() if hasattr(kids[1], "get_text") else kids[1]._text.get_text()
                rows.append((list(kids[0].get_children()), txt))
    except Exception:
        handles = getattr(lg, "legend_handles", None) or getattr(lg, "legendHandles", [])
        rows = [([h], t.get_text()) for h, t in zip(handles, lg.get_texts())]
    return rows


def _products(fig) -> None:
    """A curve, bar or legend entry labelled with a product gets its colour;
    so does what was drawn with it in the same colour without a label of its
    own (the area under the curve, its error bars)."""
    for ax in fig.axes:
        swap: dict[str, str] = {}                       # the colour a product had in these axes -> its house colour
        named = set()
        arts = list(ax.lines) + list(ax.patches) + list(ax.collections)
        for art in arts:
            p = product_of(art.get_label())
            if p:
                for c in _colours_of(art):
                    swap.setdefault(c, PRODUCT_COLOURS[p])
                _recolour(art, PRODUCT_COLOURS[p])
                named.add(id(art))
        for cont in getattr(ax, "containers", []):
            p = product_of(cont.get_label())
            if not p:
                continue
            for child in cont.get_children():
                for c in _colours_of(child):
                    swap.setdefault(c, PRODUCT_COLOURS[p])
                _recolour(child, PRODUCT_COLOURS[p])
                if child.__class__.__name__ == "LineCollection":
                    child.set_color(PRODUCT_COLOURS[p])
                named.add(id(child))
        # one unnamed curve on an axis that is labelled with a product (the H2 FE
        # on the right-hand axis of another panel): the curve, and the axis
        # label and numbers if they were in its colour
        p_axis = product_of(ax.get_ylabel())
        unnamed = [ln for ln in ax.lines if id(ln) not in named and len(ln.get_xdata()) > 2
                   and str(ln.get_label() or "").startswith("_")]
        if p_axis and len(unnamed) == 1 and not named:
            was = _hex(unnamed[0].get_color())
            _recolour(unnamed[0], PRODUCT_COLOURS[p_axis])
            named.add(id(unnamed[0]))
            if _hex(ax.yaxis.label.get_color()) == was:
                ax.yaxis.label.set_color(PRODUCT_COLOURS[p_axis])
                ax.tick_params(axis="y", which="both", labelcolor=PRODUCT_COLOURS[p_axis])
        swap = {old: new for old, new in swap.items() if old not in set(PRODUCT_COLOURS.values())}
        if swap:
            for art in arts:
                if id(art) in named or product_of(art.get_label()):
                    continue
                lab = str(art.get_label() or "")
                if lab and not lab.startswith("_"):
                    continue                            # something else with a name of its own
                cs = _colours_of(art)
                if len(cs) == 1 and next(iter(cs)) in swap:
                    _recolour(art, swap[next(iter(cs))])
    legends = [lg for lg in ([ax.get_legend() for ax in fig.axes] + list(fig.legends)) if lg is not None]
    for lg in legends:
        for handles, text in _legend_rows(lg):
            p = product_of(text)
            if p:
                for h in handles:
                    _recolour(h, PRODUCT_COLOURS[p])
                    if h.__class__.__name__ == "LineCollection":
                        h.set_color(PRODUCT_COLOURS[p])


def _nyquist(fig) -> None:
    """Nyquist panels with equal scales on both axes, as in the manuscript: a
    semicircle is drawn as one. Left alone when the data are far from square
    (a flat arc would become a sliver) or when the axes are shared."""
    for ax in fig.axes:
        xl, yl = _plain(ax.get_xlabel()), _plain(ax.get_ylabel())
        real = ("Re(Z)" in xl or "Z'" in xl or "Zreal" in xl or "Z′" in xl) and "Im" not in xl
        imag = "Im(Z)" in yl or "Z''" in yl or "Z″" in yl or "Zimag" in yl
        if not (real and imag) or ax.get_xscale() != "linear" or ax.get_yscale() != "linear":
            continue
        try:
            if len(ax.get_shared_x_axes().get_siblings(ax)) > 1 or len(ax.get_shared_y_axes().get_siblings(ax)) > 1:
                continue
            (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
            ratio = abs(y1 - y0) / max(abs(x1 - x0), 1e-12)
            box = ax.get_position()
            fw, fh = fig.get_size_inches()
            box_ratio = (box.height * fh) / max(box.width * fw, 1e-12)
            if 0.5 * box_ratio <= ratio <= 2.0 * box_ratio:        # close enough to the panel that little space is lost
                ax.set_aspect("equal", adjustable="box")
        except Exception:
            pass


def apply(fig) -> None:
    """Bring one figure to the house look (once; safe to call again)."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    if getattr(fig, "_house_style_done", False):
        return
    fig._house_style_done = True
    k = max(float(fig.get_figwidth()) / PAGE_W_IN, 0.35)             # this figure against the page
    _products(fig)
    _nyquist(fig)
    # titles and axis labels in sentence case
    heads = [ax.title for ax in fig.axes] + [ax.xaxis.label for ax in fig.axes] + [ax.yaxis.label for ax in fig.axes]
    for ax in fig.axes:
        heads += [getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)]
    sup = getattr(fig, "_suptitle", None)
    for t in [h for h in heads + [sup] if h is not None]:
        s = t.get_text()
        if s:
            t.set_text(sentence_case(s))
            if t is not sup and str(t.get_fontweight()) in ("bold", "700", "600", "heavy") and len(s) > 3:
                t.set_fontweight("normal")
    # text: 5.5 to 7 pt on the page
    for t in fig.findobj(Text):
        if not t.get_text().strip():
            continue
        if _is_panel_letter(t):
            t.set_fontsize(PANEL * k)
            continue
        size = float(t.get_fontsize())
        page = size / k
        new = _clamp(page, TEXT_MIN, TEXT_MAX) * k
        t.set_fontsize(min(new, size * GROW_MAX))
    # lines and markers: 0.4 to 1 pt on the page
    for ln in fig.findobj(Line2D):
        lw = float(ln.get_linewidth() or 0)
        if lw > 0:
            ln.set_linewidth(_clamp(lw / k, LINE_MIN, LINE_MAX) * k)
        ms = float(ln.get_markersize() or 0)
        if ms > 0 and str(ln.get_marker()) not in ("None", "none", "", " "):
            ln.set_markersize(_clamp(ms / k, MARK_MIN, MARK_MAX) * k)
            ln.set_markeredgewidth(min(float(ln.get_markeredgewidth() or 0), 0.5 * k))
    for pa in fig.findobj(Patch):
        lw = pa.get_linewidth()
        if lw and lw > LINE_MAX * k:
            pa.set_linewidth(LINE_MAX * k)
    for co in fig.findobj(Collection):
        try:
            lws = co.get_linewidths()
            if len(lws):
                co.set_linewidths([_clamp(float(w) / k, 0.0, LINE_MAX) * k for w in lws])
        except Exception:
            pass
    # axes: thin frame, ticks pointing in, no grid
    for ax in fig.axes:
        for sp in ax.spines.values():
            if sp.get_linewidth() > 0:
                sp.set_linewidth(LW_AXES * k)
        ax.tick_params(which="major", width=LW_TICK * k, length=TICK_LEN * k, direction="in")
        ax.tick_params(which="minor", width=LW_MINOR * k, length=MINOR_LEN * k, direction="in")
        try:
            ax.grid(False, which="both")
        except Exception:
            pass
    # legends: no box, a white ground
    for lg in [x for x in ([ax.get_legend() for ax in fig.axes] + list(fig.legends)) if x is not None]:
        fr = lg.get_frame()
        fr.set_edgecolor("none")
        fr.set_linewidth(0)
        fr.set_facecolor("white")
        fr.set_alpha(0.85)
        lg.set_frame_on(True)


# ─────────────────────────────────────────────────────────────────
#  the hook
# ─────────────────────────────────────────────────────────────────
def _name(fname) -> str:
    try:
        return os.path.splitext(os.path.basename(os.fspath(fname)))[0]
    except TypeError:
        return ""


def _savefig(self, fname, *args, **kwargs):
    """Figure.savefig with the house look, and without rendering a figure
    that is an 'extra' while only the main figures are asked for."""
    if _STATE["style"]:
        try:
            apply(self)
        except Exception as ex:                            # a figure must be saved even if the styling fails
            _STATE["log"](f"   [style] {_name(fname)}: house style not applied ({ex})")
    name = _name(fname)
    if name and _STATE["figure_set"] == "main":
        try:
            import figure_guide
            if figure_guide.is_extra(name):
                if name not in _STATE["extra_seen"]:
                    _STATE["extra_seen"].add(name)
                return None                                # not drawn; its data are captured by the caller of this hook
        except Exception:
            pass
    return _STATE["original"](self, fname, *args, **kwargs)


def install(figure_set: str = "all", log_fn=print, style: bool = True) -> None:
    """Wrap Figure.savefig for the rest of this process. Call before the
    figure-data capture is started, so that the capture sees every figure,
    also one that is not rendered. `style=False` leaves the look of the
    figures alone and only keeps the extras from being drawn."""
    import matplotlib.figure as mfigure
    import matplotlib.pyplot as plt
    from cycler import cycler
    _STATE.update(figure_set=str(figure_set or "all").lower(), log=log_fn, style=bool(style))
    if style:
        plt.rcParams["axes.prop_cycle"] = cycler(color=[INK, "#0f6e66", "#c9432e", "#4a7ec2", "#d59a1c", "#8e44ad",
                                                        "#7a8f2a", "#9aa3ad"])
        plt.rcParams.update({"legend.frameon": True, "legend.edgecolor": "none", "legend.framealpha": 0.85,
                             "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    if not _STATE["installed"]:
        _STATE["original"] = mfigure.Figure.savefig
        mfigure.Figure.savefig = _savefig
        _STATE["installed"] = True


def extras_not_drawn() -> list[str]:
    """Names of the extra figures that were not rendered in this process."""
    return sorted(_STATE["extra_seen"])
