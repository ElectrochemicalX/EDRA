"""The schematic of an electrochemical procedure (ec_procedure.Procedure).

One drawing for every experiment: the steps as blocks in the order they were
run, each with a small picture of what the potentiostat did (a held level, a
staircase, a sine for an impedance spectrum, a triangle for a voltammogram),
its level and its duration; loops of the method in a frame with the number of
repeats; and, underneath, the same steps on the real time axis.

    fig = ec_procedure_figure.draw(proc)

Used on the Data page of the app (before anything is analysed) and saved with
every run as 001_procedure. Only matplotlib is needed.
"""
from __future__ import annotations

import textwrap

import numpy as np

MM = 1 / 25.4
PAGE_MM = 183.0

# one colour per kind of step (fill, text)
KIND = {
    "rest":      ("#eceff3", "#374151"),
    "hold":      ("#27496d", "#ffffff"),
    "impedance": ("#006d68", "#ffffff"),
    "sweep":     ("#8b6914", "#ffffff"),
}
INK = "#1f2a37"
MUTED = "#5b6573"
FRAME = "#9aa3ad"


def _short_title(step) -> list:
    """The name of a step in at most two short lines."""
    if step.kind == "rest":
        return ["Rest"]
    if step.kind == "hold":
        what = "Current" if step.control == "current" else "Potential"
        return [what, "steps" if len(step.levels) > 1 else "hold"]
    if step.kind == "impedance":
        if step.under_load and ((step.hold_before_s or 0) >= 60 or step.sweeps > max(1, step.repeats)):
            return ["Hold +", "impedance"]
        return ["Impedance"]
    if step.kind == "sweep":
        return ["Linear", "sweep"] if step.code == "LSV" else ["CVs"]
    return textwrap.wrap(step.name, 11)[:2]


def _details(step, area, per_repeat: bool = True) -> list:
    """Up to three short lines under the title: level, duration, range."""
    from ec_procedure import _dur, _freq, _num
    out = []
    lv = step.level_text(area)
    many = len(step.levels) > 1
    if step.kind in ("hold", "impedance") and lv:
        if step.kind == "impedance" and not step.under_load:
            out.append("open circuit")
        else:
            out.append(lv.split(" in ")[0] if many else lv)
    elif step.kind == "impedance":
        out.append("open circuit")
    dur = step.duration_s
    if dur and step.repeats > 1 and per_repeat:
        dur = dur / step.repeats
    if dur and dur >= 1 and step.kind in ("rest", "hold"):
        out.append(f"{len(step.levels)} steps, {_dur(dur)}" if many else _dur(dur))
    if step.kind == "impedance":
        if step.under_load and dur and (step.hold_before_s or 0) >= 60:
            out.append(_dur(dur))
        if step.f_max_hz and step.f_min_hz:
            out.append(f"{_freq(step.f_max_hz)}–{_freq(step.f_min_hz)}")
    if step.kind == "sweep" and step.scan_rates_mV_s:
        a, b = min(step.scan_rates_mV_s), max(step.scan_rates_mV_s)
        out.append(f"{_num(a)} mV/s" if a == b else f"{_num(a)}–{_num(b)} mV/s")
        if len(step.scan_rates_mV_s) > 1:
            out.append(f"{len(step.scan_rates_mV_s)} scan rates")
    return out[:3]


def _glyph(ax, x0, y0, w, h, kind, colour, stairs=False, loaded=False, lsv=False, levels=None):
    """A small picture of what the potentiostat did, inside the box (x0, y0, w, h).
    `levels`: the set points of a staircase, so that it goes up and down as the method did."""
    x = np.linspace(0, 1, 120)
    lw = 0.9
    if kind == "rest":
        ax.plot([x0, x0 + w], [y0 + 0.35 * h] * 2, color=colour, lw=lw, ls=(0, (2, 1.6)), solid_capstyle="butt")
        return
    if kind == "hold" and not stairs:
        ax.plot([x0, x0 + 0.18 * w, x0 + 0.18 * w, x0 + w], [y0 + 0.15 * h, y0 + 0.15 * h, y0 + 0.75 * h, y0 + 0.75 * h],
                color=colour, lw=lw, solid_joinstyle="miter")
        return
    if stairs:
        lv = np.abs(np.asarray(levels if levels is not None and len(levels) > 1 else [1, 2, 3, 4], float))
        lv = lv[:12]
        lo, hi = float(lv.min()), float(lv.max())
        height = 0.25 + 0.6 * ((lv - lo) / (hi - lo) if hi > lo else np.full(len(lv), 0.5))
        n = len(lv)
        xs, ys = [x0], [y0 + 0.08 * h]
        for i in range(n):
            xs += [x0 + w * i / n, x0 + w * (i + 1) / n]
            ys += [y0 + h * height[i]] * 2
        ax.plot(xs, ys, color=colour, lw=lw, solid_joinstyle="miter")
        if kind == "impedance":                              # a spectrum on every level
            for i in range(n):
                xa = x0 + w * (i + 0.5) / n
                xx = xa + np.linspace(0, w * 0.42 / n, 40)
                ax.plot(xx, y0 + h * height[i] + 0.1 * h * np.sin(np.linspace(0, 4 * np.pi, 40)),
                        color=colour, lw=0.55)
        return
    if kind == "impedance":
        base = 0.62 if loaded else 0.5
        amp = 0.2 * (1 - 0.55 * x)                           # a sine that gets slower: a frequency sweep
        phase = 2 * np.pi * (6.0 * x - 3.2 * x ** 2)
        if loaded:
            ax.plot([x0, x0 + 0.12 * w, x0 + 0.12 * w], [y0 + 0.12 * h, y0 + 0.12 * h, y0 + base * h],
                    color=colour, lw=lw, solid_joinstyle="miter")
            xs = x0 + w * (0.12 + 0.88 * x)
        else:
            xs = x0 + w * x
        ax.plot(xs, y0 + h * (base + amp * np.sin(phase)), color=colour, lw=lw)
        return
    if kind == "sweep":
        if lsv:
            ax.plot([x0, x0 + w], [y0 + 0.8 * h, y0 + 0.12 * h], color=colour, lw=lw)
        else:
            xs = x0 + w * np.array([0, 0.17, 0.5, 0.83, 1.0])
            ax.plot(xs, y0 + h * np.array([0.45, 0.82, 0.1, 0.82, 0.45]), color=colour, lw=lw, solid_joinstyle="miter")


def _layout(proc):
    """The drawn blocks: a list of dicts (group index, width factor, steps), with stairs as one wide block."""
    blocks = []
    for g, (kind, a, b, r) in enumerate(proc.groups()):
        if kind == "stairs":
            blocks.append(dict(group=g, steps=proc.steps[a:b + 1], wide=1.75, stairs=True, loop=None))
        elif kind == "loop":
            for s in proc.steps[a:b + 1]:
                blocks.append(dict(group=g, steps=[s], wide=1.0, stairs=False, loop=r))
        else:
            blocks.append(dict(group=g, steps=[proc.steps[a]], wide=1.0, stairs=False, loop=None))
    return blocks


def _rows(blocks, per_row: float = 10.5):
    """Blocks in one row if they fit, else two rows cut between groups near the middle."""
    total = sum(b["wide"] for b in blocks)
    if total <= per_row:
        return [blocks]
    best, acc, cuts = None, 0.0, []
    for i, b in enumerate(blocks[:-1]):
        acc += b["wide"]
        if blocks[i + 1]["group"] != b["group"]:
            cuts.append((abs(acc - total / 2), i + 1))
    if not cuts:
        return [blocks]
    best = min(cuts)[1]
    return [blocks[:best], blocks[best:]]


def draw(proc, area_cm2: float | None = None, title: str | None = None, timeline: bool = True):
    """The schematic as a matplotlib Figure (None when the procedure has no steps)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from ec_procedure import _dur, _num
    if not proc or not proc.steps:
        return None
    area = area_cm2 if area_cm2 is not None else proc.area_cm2
    rows = _rows(_layout(proc))
    W = PAGE_MM
    gap, pad = 2.2, 4.0
    bh, tag = 27.0, 5.0                                   # block height; room above a row for a loop's tag
    row_h = bh + tag + 4.0
    top = 7.0
    strip_h = 20.0 if timeline else 0.0
    H = top + len(rows) * row_h + strip_h + 2.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # heading: what kind of procedure, how long, how many spectra
    c = proc.contents()
    total = None
    starts = [s.start for s in proc.steps if s.start]
    ends = [s.end for s in proc.steps if s.end]
    if starts and ends:
        total = (max(ends) - min(starts)).total_seconds()
    control = {"galvanostatic": "current-controlled", "potentiostatic": "potential-controlled",
               "mixed": "current- and potential-controlled", "none": "no load applied"}[proc.cell()]
    bits = [control]
    if total:
        bits.append(_dur(total))
    if c["impedance_spectra"]:
        bits.append(f"{c['impedance_spectra']} impedance spectra")
    if c["cv_series"]:
        bits.append(f"{c['cv_series']} CV series")
    ax.text(pad, H - 3.4, title or "Electrochemical procedure", fontsize=7, color=INK, fontweight="bold", va="center")
    ax.text(W - pad, H - 3.4, " · ".join(bits), fontsize=6, color=MUTED, va="center", ha="right")

    bw = min([21.0] + [(W - 2 * pad - gap * (len(row) - 1)) / sum(b["wide"] for b in row) for row in rows])
    for r, row in enumerate(rows):
        units = sum(b["wide"] for b in row)
        used = bw * units + gap * (len(row) - 1)
        x = pad + (W - 2 * pad - used) / 2 if len(rows) == 1 else pad
        y = H - top - (r + 1) * row_h + 4.0
        spans = {}                                         # loop group -> (x0, x1, repeats)
        for i, b in enumerate(row):
            w = bw * b["wide"]
            s0 = b["steps"][0]
            fill, ink = KIND.get(s0.kind, KIND["hold"])
            ax.add_patch(FancyBboxPatch((x, y), w, bh, boxstyle="round,pad=0,rounding_size=1.6",
                                        fc=fill, ec="none", zorder=2))
            levels = ([lv.value for s in b["steps"] for lv in s.levels[:1]] if b["stairs"]
                      else [lv.value for lv in s0.levels])
            _glyph(ax, x + 0.16 * w if not b["stairs"] else x + 0.1 * w, y + bh - 9.0,
                   w * (0.68 if not b["stairs"] else 0.8), 7.0, s0.kind, ink,
                   stairs=b["stairs"] or (s0.kind == "hold" and len(s0.levels) > 1),
                   loaded=s0.under_load, lsv=(s0.code == "LSV"), levels=levels)
            if b["stairs"]:
                steps = b["steps"]
                what = "Current" if s0.control == "current" else "Potential"
                names = [f"{what} steps", "+ impedance"] if s0.kind == "impedance" else [f"{what} steps"]
                vals = [abs(lv.value) / (area or 1.0) if lv.unit == "mA" else lv.value
                        for s in steps for lv in s.levels[:1]]
                unit = ("mA cm⁻²" if area else "mA") if s0.control == "current" else \
                    "V" + (f" vs {s0.levels[0].versus}" if s0.levels and s0.levels[0].versus else "")
                seq = ", ".join(_num(v) for v in vals)
                det = textwrap.wrap(seq, max(12, int(w / 1.05)))[:1]
                if len(seq) > len(det[0]):
                    det = [f"{_num(vals[0])} … {_num(max(vals, key=abs))} … {_num(vals[-1])}"]
                durs = [s.duration_s for s in steps if s.duration_s]
                det.append(unit + (f", {_dur(float(np.median(durs)))} each" if durs else ""))
            else:
                names, det = _short_title(s0), _details(s0, area)
            ty = y + bh - 11.6
            for ln in names:
                ax.text(x + w / 2, ty, ln, fontsize=6.3, color=ink, fontweight="bold", ha="center", va="center", zorder=3)
                ty -= 2.7
            ty -= 0.5
            for ln in det:
                ax.text(x + w / 2, ty, ln, fontsize=5.5, color=ink, ha="center", va="center", zorder=3, alpha=0.95)
                ty -= 2.45
            ax.text(x + 1.3, y + 1.4, s0.code if not b["stairs"] else f"{len(b['steps'])} × {s0.code}",
                    fontsize=4.6, color=ink, alpha=0.65, ha="left", va="center", zorder=3)
            if b["loop"]:
                a0, a1, _ = spans.get(b["group"], (x, x + w, b["loop"]))
                spans[b["group"]] = (min(a0, x), max(a1, x + w), b["loop"])
            if i < len(row) - 1:                           # the arrow to the next block
                ax.annotate("", xy=(x + w + gap - 0.25, y + bh / 2), xytext=(x + w + 0.25, y + bh / 2),
                            arrowprops=dict(arrowstyle="-|>", color=FRAME, lw=0.5, mutation_scale=4.5), zorder=1)
            elif r < len(rows) - 1:                        # the row goes on below
                ax.text(x + w + 3.0, y + bh / 2, "continues\nbelow  ↓", fontsize=5.5, color=MUTED,
                        ha="left", va="center")
            x += w + gap
        for a0, a1, rep in spans.values():                 # the frame of a loop and how often it ran
            ax.add_patch(FancyBboxPatch((a0 - 1.0, y - 1.0), a1 - a0 + 2.0, bh + 2.0,
                                        boxstyle="round,pad=0,rounding_size=2.2", fc="none", ec=INK, lw=0.7,
                                        ls=(0, (3, 1.5)), zorder=1))
            ax.text((a0 + a1) / 2, y + bh + 1.0, f"repeated {rep} times" if a1 - a0 > 30 else f"× {rep}",
                    fontsize=6, color=INK, fontweight="bold",
                    ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))

    # the same steps on the real time axis
    if timeline and starts and ends:
        t0 = min(starts)
        span_h = max((max(ends) - t0).total_seconds() / 3600.0, 1e-6)
        ax2 = fig.add_axes([pad / W, 7.5 / H, 1 - 2 * pad / W, 5.2 / H])
        shown = []
        for s in proc.steps:
            fill, _ = KIND.get(s.kind, KIND["hold"])
            times = s.repeat_times or ([(s.start, s.end)] if s.start and s.end else [])
            bars = [((a - t0).total_seconds() / 3600.0, max((b - a).total_seconds() / 3600.0, span_h / 1500.0))
                    for a, b in times]
            if not bars:
                continue
            shown.append(s.kind)
            held = float(s.hold_before_s or 0) / 3600.0
            if s.kind == "impedance" and s.under_load and held >= 60 / 3600.0:
                # most of such a step is the hold; the spectrum is its last part
                holds = [(a, min(held, 0.97 * d)) for a, d in bars]
                ax2.broken_barh(holds, (0, 1), facecolors=KIND["hold"][0], edgecolor="none")
                ax2.broken_barh([(a + h, max(d - h, span_h / 1500.0)) for (a, d), (_, h) in zip(bars, holds)],
                                (0, 1), facecolors=fill, edgecolor="none")
                shown.append("hold")
            else:
                ax2.broken_barh(bars, (0, 1), facecolors=fill, edgecolor="none")
        ax2.set_xlim(0, span_h)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        for sp in ("left", "right", "top"):
            ax2.spines[sp].set_visible(False)
        ax2.spines["bottom"].set_linewidth(0.5)
        ax2.tick_params(axis="x", labelsize=5.5, width=0.5, length=2, colors=MUTED)
        ax2.set_xlabel("time (h)", fontsize=5.8, color=MUTED, labelpad=1.5)
        ax.text(pad, (7.5 + 5.2 + 1.9), "On the clock", fontsize=5.8, color=MUTED, va="center")
        seen = [k for k in ("rest", "hold", "impedance", "sweep") if k in shown]
        xk = W - pad
        for kind in reversed(seen):                        # a small key, right-aligned above the strip
            label = {"rest": "rest", "hold": "hold", "impedance": "impedance", "sweep": "voltammetry"}[kind]
            ax.text(xk, 7.5 + 5.2 + 1.9, label, fontsize=5.5, color=MUTED, ha="right", va="center")
            xk -= 1.12 * len(label) + 1.0
            ax.add_patch(FancyBboxPatch((xk - 2.2, 7.5 + 5.2 + 1.2), 2.2, 1.4, boxstyle="round,pad=0,rounding_size=0.3",
                                        fc=KIND[kind][0], ec=FRAME if kind == "rest" else "none", lw=0.3))
            xk -= 4.6
    fig._house_style_done = True                           # drawn at page size already: house_style leaves it alone
    return fig


def png(proc, area_cm2: float | None = None, dpi: int = 220) -> bytes | None:
    """The schematic as PNG bytes (for the app)."""
    import io
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    fig = draw(proc, area_cm2=area_cm2)
    if fig is None:
        return None
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return buf.getvalue()
