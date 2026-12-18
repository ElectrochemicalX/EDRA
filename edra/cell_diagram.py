"""The system diagram of the manuscript's Figure 1a: gas feed, zero-gap cell
in cross-section, product-gas line with GC and flow meter, anolyte loop,
potentiostat with its leads, and the optional reference electrode.

The drawing is fixed (100 units wide); the words on it are `labels`, which
`defaults()` fills from the run where the run knows them (catalyst, electrode
area, CO2 feed, GC interval, anolyte, current density, frequency range and
interval of the impedance sweeps). What a run cannot know (anode, membrane,
pump rate) starts as general wording and is typed in by the user.

Labels are typed plainly ("50 mM KHCO3", "100 mA cm-2"); natstyle.tex() sets
the sub- and superscripts.
"""
from __future__ import annotations

from . import natstyle as ns

TEAL, GREY, INK, GAS, LIQ, WIRE = "#0f6e66", "#8a929c", "#222831", "#4d5560", "#4a7ec2", "#7a4a14"
XR = 100.0                         # width of the drawing in its own units
ASPECT = 2.42 / (7.1 * 0.96)       # height / width of the panel, as in the manuscript figure
W_MM = 0.96 * ns.W_MM
H_MM = W_MM * ASPECT

# key, what the label is (shown beside the input), general wording
FIELDS = [
    ("cathode", "Cathode", "cathode GDE"),
    ("membrane", "Membrane", "AEM"),
    ("anode", "Anode", "anode"),
    ("cell", "Cell", "zero-gap MEA"),
    ("feed", "Under the mass-flow controller", "inlet pressure"),
    ("gc", "Under the GC", "CO, H2"),
    ("anolyte", "Anolyte", "anolyte"),
    ("pump", "Under the pump", "pump"),
    ("potentiostat", "Potentiostat", "cell voltage\nGEIS"),
    ("reference", "Reference electrode", "reference\nstrip, Ag/AgCl"),
    ("reference_key", "Key of the dashed line", "selected runs"),
]
KEYS = [k for k, _, _ in FIELDS]
GENERAL = {k: v for k, _, v in FIELDS}
MANUSCRIPT = {      # the labels of the manuscript figure (Ag, 5 cm2, 50 mM KHCO3, 100 mA cm-2)
    "cathode": "Ag GDE", "membrane": "AEM", "anode": "IrO2 anode", "cell": "5 cm2 zero-gap MEA",
    "feed": "21 sccm\ninlet pressure", "gc": "CO, H2\nevery 7 min", "anolyte": "anolyte\n50 mM KHCO3",
    "pump": "pump\n40.5 mL min-1",
    "potentiostat": "100 mA cm-2 hold · cell voltage\nGEIS, 100 kHz–0.1 Hz, every 20 min",
    "reference": "reference\nstrip, Ag/AgCl", "reference_key": "selected runs",
}


def _frequency(f: float) -> str:
    """100000 -> '100 kHz', 0.0999 -> '0.1 Hz' (two significant figures)."""
    f = float(f"{f:.2g}")
    for unit, k in (("MHz", 1e6), ("kHz", 1e3), ("Hz", 1e-2)):
        if f >= k:
            return f"{f / max(k, 1.0):g} {unit}"
    return f"{f * 1000:g} mHz"


def defaults(info: dict | None) -> dict:
    """Labels from what the run knows (`info`, see paper.load); general
    wording for the rest. Keys of `info`, all optional: catalyst, area_cm2,
    feed_sccm, products, gc_min, anolyte, anolyte_mM, membrane, j_mA_cm2,
    f_hi_Hz, f_lo_Hz, eis_min."""
    i = {k: v for k, v in (info or {}).items() if v not in (None, "")}
    out = dict(GENERAL)
    if i.get("catalyst"):
        out["cathode"] = f"{i['catalyst']} GDE"
    if i.get("area_cm2"):
        out["cell"] = f"{i['area_cm2']:g} cm2 zero-gap MEA"
    if i.get("feed_sccm"):
        out["feed"] = f"{i['feed_sccm']:.0f} sccm\ninlet pressure"
    gas = ", ".join(i.get("products") or ["CO", "H2"])
    out["gc"] = gas + (f"\nevery {i['gc_min']:.0f} min" if i.get("gc_min") else "")
    if i.get("anolyte"):
        conc = i.get("anolyte_mM")
        strength = "" if not conc else (f"{conc:g} mM " if conc < 100 else f"{conc / 1000:g} M ")
        out["anolyte"] = f"anolyte\n{strength}{i['anolyte']}"
    first = (f"{i['j_mA_cm2']:.0f} mA cm-2 hold · " if i.get("j_mA_cm2") else "") + "cell voltage"
    second = "GEIS"
    if i.get("f_hi_Hz") and i.get("f_lo_Hz"):
        second += f", {_frequency(i['f_hi_Hz'])}–{_frequency(i['f_lo_Hz'])}"
    if i.get("eis_min"):
        second += f", every {i['eis_min']:.0f} min"
    out["potentiostat"] = first + "\n" + second
    return out


def clean(labels: dict | None, base: dict | None = None) -> dict:
    """`labels` over `base` (or the general wording), known keys only, as text."""
    out = dict(base or GENERAL)
    for k in KEYS:
        if labels and labels.get(k) is not None:
            out[k] = str(labels[k]).replace("\\n", "\n").strip()
    return out


def draw(ax, labels: dict | None = None, reference: bool = True) -> None:
    """Draw the diagram into `ax` (it is given the drawing's own units and
    its frame is switched off). `reference`: with the reference electrode and
    its lead (dashed), for cells that have one."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
    lab = {k: ns.tex(v) for k, v in clean(labels).items()}
    ax.set_xlim(0, XR)
    ax.set_ylim(0, XR * ASPECT)
    ax.axis("off")
    y_top, y_bot = 21.5, 8.0            # gas inlet and outlet rows
    c0, c1 = 4.5, 25.0                  # bottom and top of the cell

    def box(x0, x1, yc, txt, meas=False, h=4.6, fs=6.0):
        ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.7",
                                    fc="#eaf5f3" if meas else "#f4f5f7", ec=TEAL if meas else GREY,
                                    lw=1.0 if meas else 0.8, zorder=3))
        ax.text((x0 + x1) / 2, yc, txt, ha="center", va="center", fontsize=fs, color=INK, zorder=4,
                linespacing=1.05)

    def note(x, y, txt, ha="center", va="top"):
        if txt:
            ax.text(x, y, txt, ha=ha, va=va, fontsize=5.5, color=INK, zorder=4, linespacing=1.05)

    def pipe(pts, col, arrow=True, lw=0.95, ls="-"):
        xs, ys = zip(*pts)
        cut = arrow and len(pts) > 2                        # one stroke per path: a dashed lead keeps one phase
        ax.plot(xs[:-1] if cut else xs, ys[:-1] if cut else ys, color=col, lw=lw, ls=ls, solid_capstyle="butt",
                solid_joinstyle="miter", dash_capstyle="butt", zorder=2)
        if arrow:
            ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, color=col, lw=lw,
                                         shrinkA=0, shrinkB=0, zorder=2, linestyle=ls))

    # the cell in cross-section
    layers = [(38.0, 43.0, "#9aa3ad", "flow plate", "white"), (43.0, 46.9, "#3b4350", lab["cathode"], "white"),
              (46.9, 47.8, "#b9c0c8", "", INK), (47.8, 52.2, "#bfe6e2", lab["membrane"], INK),
              (52.2, 57.0, "#d9cfe6", lab["anode"], INK), (57.0, 62.0, "#9aa3ad", "flow plate", "white")]
    for k, (x0, x1, c, txt, tc) in enumerate(layers):
        ax.add_patch(Rectangle((x0, c0), x1 - x0, c1 - c0, fc=c, ec="white", lw=0.5, zorder=3))
        if txt:                                             # the membrane's label sits below the reference strip
            ax.text((x0 + x1) / 2, (c0 + c1) / 2 - (4.0 if k == 3 and reference else 0), txt, rotation=90,
                    ha="center", va="center", fontsize=6.0, color=tc, zorder=4)
    ax.add_patch(Rectangle((38.0, c0), 24.0, c1 - c0, fc="none", ec=INK, lw=0.9, zorder=5))
    ax.text(50, c0 - 0.9, lab["cell"], ha="center", va="top", fontsize=6.0, color=INK, fontweight="bold")

    # gas feed (top row, left to right)
    ax.add_patch(FancyBboxPatch((2.2, y_top - 3.6), 4.6, 7.2, boxstyle="round,pad=0,rounding_size=1.6",
                                fc="#f4f5f7", ec=GREY, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((3.9, y_top + 3.6), 1.2, 0.9, fc=GREY, ec="none", zorder=3))
    ax.text(4.5, y_top, r"CO$_2$", ha="center", va="center", fontsize=6.0, color=INK, zorder=4)
    box(11.0, 19.0, y_top, "MFC", meas=True)
    note(15.0, y_top - 2.8, lab["feed"])
    box(23.5, 33.0, y_top, "humidifier")
    pipe([(6.8, y_top), (11.0, y_top)], GAS)
    pipe([(19.0, y_top), (23.5, y_top)], GAS)
    pipe([(33.0, y_top), (38.0, y_top)], GAS)

    # product gas (bottom row, right to left)
    box(26.8, 35.0, y_bot, "gas–liquid\nseparator")
    box(17.0, 24.6, y_bot, "desiccant")
    box(9.6, 14.8, y_bot, "GC", meas=True)
    box(1.4, 7.4, y_bot, "flow\nmeter", meas=True)
    note(12.2, y_bot - 2.8, lab["gc"])
    note(4.4, y_bot - 2.8, "outlet\nflow")
    for a, b in ((38.0, 35.0), (26.8, 24.6), (17.0, 14.8), (9.6, 7.4)):
        pipe([(a, y_bot), (b, y_bot)], GAS)
    note(22.3, y_bot + 2.8, "product gas", va="bottom")
    note(28.25, y_top + 2.8, r"humidified CO$_2$ feed", va="bottom")

    # anolyte loop (right)
    rx0, rx1, ry0, ry1 = 79.0, 95.0, 4.5, 16.0
    ax.add_patch(FancyBboxPatch((rx0, ry0), rx1 - rx0, ry1 - ry0, boxstyle="round,pad=0,rounding_size=0.9",
                                fc="white", ec=GREY, lw=0.8, zorder=3))
    ax.add_patch(FancyBboxPatch((rx0 + 0.35, ry0 + 0.35), rx1 - rx0 - 0.7, (ry1 - ry0) * 0.68,
                                boxstyle="round,pad=0,rounding_size=0.7", fc="#dbe8f6", ec="none", zorder=3))
    ax.text((rx0 + rx1) / 2, ry0 + (ry1 - ry0) * 0.36, lab["anolyte"], ha="center", va="center", fontsize=6.0,
            color=INK, zorder=4, linespacing=1.1)
    ax.add_patch(Circle((70.5, y_bot), 2.0, fc="#f4f5f7", ec=GREY, lw=0.8, zorder=3))
    ax.add_patch(Polygon([(71.5, y_bot), (69.9, y_bot + 1.0), (69.9, y_bot - 1.0)], closed=True, fc=GREY,
                         ec="none", zorder=4))
    note(70.5, y_bot - 2.6, lab["pump"])
    pipe([(rx0, y_bot), (72.5, y_bot)], LIQ, arrow=False)
    pipe([(68.5, y_bot), (62.0, y_bot)], LIQ)
    pipe([(62.0, y_top), (87.0, y_top), (87.0, ry1)], LIQ)

    # potentiostat and its leads
    px0, px1, py0, py1 = 67.0, 97.0, 26.6, 33.4
    ax.add_patch(FancyBboxPatch((px0, py0), px1 - px0, py1 - py0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="#eaf5f3", ec=TEAL, lw=1.0, zorder=3))
    ax.text((px0 + px1) / 2, py1 - 1.25, "potentiostat", ha="center", va="center", fontsize=6.2,
            fontweight="bold", color=INK, zorder=4)
    ax.text((px0 + px1) / 2, py0 + 2.35, lab["potentiostat"], ha="center", va="center", fontsize=5.5, color=INK,
            zorder=4, linespacing=1.15)
    y_w, y_r, y_c = py1 - 1.2, (py0 + py1) / 2, py0 + 1.2
    pipe([(40.5, c1), (40.5, y_w), (px0, y_w)], WIRE, arrow=False, lw=0.65)
    pipe([(59.5, c1), (59.5, y_c), (px0, y_c)], WIRE, arrow=False, lw=0.65)

    # key
    kx, ky = 66.5, 0.9
    ax.add_patch(FancyBboxPatch((kx, ky - 0.75), 2.6, 1.5, boxstyle="round,pad=0,rounding_size=0.35",
                                fc="#eaf5f3", ec=TEAL, lw=1.0))
    ax.text(kx + 3.4, ky, "recorded signal", ha="left", va="center", fontsize=5.5, color=INK)

    if reference:                       # strip in the membrane, electrode and lead: all dashed
        dash = (0, (3, 2))
        ax.plot([50, 50], [c1 - 5.5, c1 + 1.0], color=WIRE, lw=1.0, zorder=6, ls=(0, (3 * 0.65, 2 * 0.65)),
                dash_capstyle="butt")
        ax.add_patch(FancyBboxPatch((49.1, c1 + 1.0), 1.8, 2.3, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc="white", ec=WIRE, lw=0.9, zorder=6, linestyle=dash))
        pipe([(50, c1 + 3.3), (50, y_r), (px0, y_r)], WIRE, arrow=False, lw=0.65, ls=dash)
        note(48.4, c1 + 2.2, lab["reference"], ha="right", va="center")
        if lab["reference_key"]:
            ax.plot([kx + 16.5, kx + 19.5], [ky, ky], color=WIRE, lw=0.65, ls=dash)
            ax.text(kx + 20.3, ky, lab["reference_key"], ha="left", va="center", fontsize=5.5, color=INK)
