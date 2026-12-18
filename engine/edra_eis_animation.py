"""A video of the measured impedance spectra over the experiment.

One frame per spectrum, in the order they were measured:

    top     the Nyquist plot of the spectrum, on axes that stay fixed for the
            whole video, with the spectra before it fading out behind it
    below   the same spectrum against frequency (−Z″, the imaginary part), and
            the Faradaic efficiency and the potential over time with a marker
            at the moment of the spectrum

Nothing is fitted: these are the measured points. The spectra are read from the
potentiostat files through the procedure of the experiment (ec_procedure), so
the video is made the same way for every procedure: a long hold, a loop with
voltammetry, potential steps of a half-cell.

    edra_eis_animation.make(proc_files, out_dir, area_cm2=5.0)

Settings: EIS_ANIMATION (on/off), EIS_ANIM_TRAIL (how many earlier spectra stay
visible), and the frame rate, size and ffmpeg location of the DRT video
(OSC_ANIM_FPS, OSC_ANIM_RESOLUTION, OSC_FFMPEG_PATH).
"""
from __future__ import annotations

import os
from datetime import timedelta

import numpy as np

INK = "#1f2a37"
GREY = "#6b7280"
SOFT = "#c9ced6"
ACCENT = "#006d68"
CO, H2 = "#a61c3c", "#8e44ad"
STEM = "555_EIS_spectra_animation"


def _cfg(name, default=None):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


def read_spectra(mpt_files, area_cm2: float | None = None) -> list:
    """Every impedance spectrum of the experiment, in time order:
    [dict(t, f, z, level, unit, under_load, code, file)], z in ohm (times the area when given)."""
    import ec_procedure as EP
    out = []
    for path in sorted(mpt_files):
        try:
            step = EP.read_step(path, with_data=False)
            if step is None or step.kind != "impedance":
                continue
            h = EP.read_header(path)
            d = EP._read_columns(path, h["n_header"], h["columns"],
                                 ["freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm", "time/s", "<I>/mA", "<Ewe>/V"])
        except Exception:
            continue
        f = d.get("freq/Hz")
        if f is None or "Re(Z)/Ohm" not in d or "-Im(Z)/Ohm" not in d:
            continue
        re, im, t = d["Re(Z)/Ohm"], d["-Im(Z)/Ohm"], d.get("time/s")
        ok = np.isfinite(f) & (f > 0) & np.isfinite(re) & np.isfinite(im)
        idx = np.flatnonzero(ok)
        if idx.size < 5:
            continue
        # a new spectrum starts where the frequency jumps back up, or after hold rows (f = 0)
        cuts = [0] + [k for k in range(1, idx.size)
                      if f[idx[k]] > 1.5 * f[idx[k - 1]] or idx[k] - idx[k - 1] > 1] + [idx.size]
        k_area = float(area_cm2) if area_cm2 else 1.0
        level = step.levels[0] if step.levels else None
        for a, b in zip(cuts[:-1], cuts[1:]):
            sel = idx[a:b]
            if sel.size < 5:
                continue
            when = None
            if t is not None and h["acquisition"] is not None and np.isfinite(t[sel[0]]):
                when = h["acquisition"] + timedelta(seconds=float(t[sel[0]]))
            cur = d.get("<I>/mA")
            pot = d.get("<Ewe>/V")
            out.append(dict(
                t=when, f=f[sel], z=(re[sel] - 1j * im[sel]) * k_area,
                level=(level.value if level else None), unit=(level.unit if level else ""),
                versus=(level.versus if level else ""), under_load=step.under_load, code=step.code,
                file=os.path.basename(path),
                i_mA=float(np.nanmean(cur[sel])) if cur is not None and np.isfinite(cur[sel]).any() else None,
                e_V=float(np.nanmean(pot[sel])) if pot is not None and np.isfinite(pot[sel]).any() else None))
    timed = [s for s in out if s["t"] is not None]
    timed.sort(key=lambda s: s["t"])
    return timed or out


def _condition(s, area) -> str:
    if not s["under_load"]:
        return "open circuit"
    if s["unit"] == "mA" and s["level"] is not None:
        return f"{abs(s['level']) / area:.3g} mA cm⁻²" if area else f"{abs(s['level']):.3g} mA"
    if s["unit"] == "V" and s["level"] is not None:
        return f"{s['level']:+.3g} V" + (f" vs {s['versus']}" if s["versus"] else "")
    return ""


def _fe_table(out_dir):
    """The FE of every GC injection of this run, if the run made one (datetime, FE columns)."""
    import pandas as pd
    for name in ("101_FE_calculation.csv",):
        p = os.path.join(out_dir, name)
        if os.path.isfile(p):
            try:
                df = pd.read_csv(p, parse_dates=["datetime"])
                cols = [c for c in ("FE_CO", "FE_H2", "FE_CH4", "FE_C2H4") if c in df.columns and df[c].notna().any()]
                if cols and "datetime" in df.columns:
                    if "in_CP" in df.columns:
                        df = df[df["in_CP"].astype(str).str.lower().isin(("true", "1"))]
                    return df[["datetime"] + cols].dropna(subset=["datetime"])
            except Exception:
                return None
    return None


def _writers(stem, fps, log_fn):
    """(label, path, make_writer) to try in order: H.264, MPEG-4, GIF (as for the DRT video)."""
    import matplotlib
    import matplotlib.animation as anim
    attempts = []
    try:
        import edra_oscillation as OSC
        ff = OSC._find_ffmpeg(log_fn=lambda *_: None)
    except Exception:
        OSC, ff = None, None
    if ff:
        matplotlib.rcParams["animation.ffmpeg_path"] = ff
        enc = OSC._ffmpeg_encoders(ff)
        crf = int(_cfg("OSC_ANIM_CRF", 18))

        def mk(codec, args, br=-1):
            return lambda: anim.FFMpegWriter(fps=fps, codec=codec, bitrate=br,
                                             extra_args=["-pix_fmt", "yuv420p"] + args + ["-movflags", "+faststart"])
        for h, args, br in (("libx264", ["-crf", str(crf), "-preset", "medium", "-tune", "animation"], -1),
                            ("libopenh264", [], 6000), ("h264_mf", [], 6000)):
            if (not enc or h in enc) and OSC._ffmpeg_can_encode(ff, h):
                attempts.append((f"MP4 ({h})", stem + ".mp4", mk(h, args, br)))
                break
        attempts.append(("MP4 (mpeg4)", stem + ".mp4", mk("mpeg4", ["-q:v", "2"])))
    else:
        log_fn("   [eis video] ffmpeg not found: a GIF is written instead of an MP4 "
               "(pip install imageio-ffmpeg, or set OSC_FFMPEG_PATH).")
    attempts.append(("GIF", stem + ".gif", lambda: anim.PillowWriter(fps=min(fps, 25))))
    return attempts


def make(mpt_files, out_dir, area_cm2: float | None = None, log_fn=print, max_frames: int | None = None):
    """Write the video into out_dir; returns its path, or None when there is nothing to show."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    norm = bool(_cfg("EXPORT_AREA_NORMALISE", True)) and bool(area_cm2)
    area = float(area_cm2) if area_cm2 else None
    spectra = read_spectra(mpt_files, area if norm else None)
    loaded = [s for s in spectra if s["under_load"]]
    show = loaded if len(loaded) >= 2 else spectra
    if len(show) < 2:
        log_fn("   [eis video] fewer than two impedance spectra: no video")
        return None
    cap = int(max_frames or _cfg("OSC_ANIM_MAX_FRAMES", 400) or 400)
    if len(show) > cap:
        keep = np.unique(np.linspace(0, len(show) - 1, cap).round().astype(int))
        show = [show[i] for i in keep]
    unit = r"$\Omega$ cm$^2$" if norm else r"$\Omega$"
    t0 = min((s["t"] for s in spectra if s["t"] is not None), default=None)
    hours = [((s["t"] - t0).total_seconds() / 3600.0 if s["t"] is not None and t0 is not None else float(i))
             for i, s in enumerate(show)]
    trail = max(0, int(_cfg("EIS_ANIM_TRAIL", 8) or 0))
    fps = int(_cfg("OSC_ANIM_FPS", 8) or 8)
    if len(show) < 40:                                     # a few spectra: slow enough to look at each
        fps = max(1, min(fps, int(np.ceil(len(show) / 12.0))))
    res = str(_cfg("OSC_ANIM_RESOLUTION", "1080p")).lower()
    px_h = {"720p": 720, "1080p": 1080, "1440p": 1440, "4k": 2160}.get(res, 1080)
    dpi = px_h / 6.75

    # fixed axes for the whole video: all but the outermost points of the spectra shown
    re_all = np.concatenate([s["z"].real for s in show])
    im_all = np.concatenate([-s["z"].imag for s in show])
    x_lo, x_hi = np.nanpercentile(re_all, [0.5, 99.5])
    y_hi = float(np.nanpercentile(im_all, 99.5))
    y_lo = -0.12 * max(y_hi, 1e-12)
    pad = 0.06 * max(x_hi - x_lo, 1e-12)
    f_all = np.concatenate([s["f"] for s in show])
    fe = _fe_table(out_dir)
    has_fe = fe is not None and len(fe) > 1 and t0 is not None
    volts = [s["e_V"] for s in show]
    has_e = sum(v is not None for v in volts) >= 2

    rc = {"font.size": 11, "axes.linewidth": 0.8, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
          "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
          "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(12.0, 6.75))
        # the Nyquist plot across the top (spectra are wider than tall), the two others below it
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.12, 0.88],
                              left=0.07, right=0.93, top=0.855, bottom=0.1, hspace=0.42, wspace=0.22)
        axn = fig.add_subplot(gs[0, :])
        axb = fig.add_subplot(gs[1, 0])
        axt = fig.add_subplot(gs[1, 1])
        fig._house_style_done = True

        # equal scales on both axes, with limits chosen to fill the panel exactly
        box = axn.get_position()
        ratio = (box.height * fig.get_figheight()) / (box.width * fig.get_figwidth())   # panel height / width
        xa, xb, ya, yb = x_lo - pad, x_hi + pad, y_lo, 1.15 * y_hi
        if (yb - ya) < ratio * (xb - xa):
            yb = ya + ratio * (xb - xa)
        else:                                              # a panel wider than the spectra: room on the right
            xb = xa + (yb - ya) / ratio
        axn.set_xlim(xa, xb)
        axn.set_ylim(ya, yb)
        axn.set_aspect("equal", adjustable="box")
        axn.axhline(0, color=SOFT, lw=0.8)
        axn.set_xlabel(f"Z′ ({unit})")
        axn.set_ylabel(f"−Z″ ({unit})")
        axn.xaxis.set_major_locator(MaxNLocator(9))
        axn.yaxis.set_major_locator(MaxNLocator(5))
        axn.xaxis.set_minor_locator(AutoMinorLocator(2))
        axn.yaxis.set_minor_locator(AutoMinorLocator(2))
        ghosts = [axn.plot([], [], "-", color=GREY, lw=0.9, alpha=0.0)[0] for _ in range(trail)]
        (now_line,) = axn.plot([], [], "-", color=INK, lw=1.1)
        (now_pts,) = axn.plot([], [], "o", ms=4.5, mfc=ACCENT, mec="white", mew=0.5)

        axb.set_xscale("log")
        axb.set_xlim(float(np.nanmin(f_all)) * 0.8, float(np.nanmax(f_all)) * 1.25)
        axb.set_ylim(y_lo, 1.15 * y_hi)
        axb.axhline(0, color=SOFT, lw=0.8)
        axb.set_xlabel("frequency (Hz)")
        axb.set_ylabel(f"−Z″ ({unit})")
        bghosts = [axb.plot([], [], "-", color=GREY, lw=0.9, alpha=0.0)[0] for _ in range(trail)]
        (bnow,) = axb.plot([], [], "-", marker="o", ms=3.6, color=INK, mfc=ACCENT, mec="white", mew=0.4, lw=1.1)

        h_lo, h_hi = min(hours), max(hours)
        span = max(h_hi - h_lo, 1e-9)
        axt.set_xlim(h_lo - 0.02 * span, h_hi + 0.02 * span)
        axt.set_xlabel("time (h)")
        handles = []
        if has_fe:
            th = (fe["datetime"] - t0).dt.total_seconds() / 3600.0
            for col, colour, label in (("FE_CO", CO, "FE CO"), ("FE_H2", H2, r"FE H$_2$"),
                                       ("FE_CH4", "#2a9d8f", r"FE CH$_4$"), ("FE_C2H4", "#d59a1c", r"FE C$_2$H$_4$")):
                if col in fe.columns:
                    handles += axt.plot(th, fe[col], "-", color=colour, lw=1.4, label=label)
            axt.set_ylabel("Faradaic efficiency (%)")
            axt.set_ylim(0, max(100.0, float(np.nanmax(fe.drop(columns=["datetime"]).to_numpy())) * 1.05))
        if has_e:
            ax2 = axt.twinx() if has_fe else axt
            ev = np.array([np.nan if v is None else v for v in volts], float)
            handles += ax2.plot(hours, ev, "-", color=GREY, lw=1.1, label="potential at the spectrum")
            ax2.set_ylabel("E (V)")
        if not has_fe and not has_e:
            axt.plot(hours, np.zeros(len(hours)), "|", color=GREY, ms=12)
            axt.set_yticks([])
        cursor = axt.axvline(hours[0], color=ACCENT, lw=1.6)
        if handles:
            axt.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=len(handles),
                       fontsize=9.5, handlelength=1.6, columnspacing=1.4)

        fig.text(0.07, 0.945, "Measured impedance spectra over the experiment", fontsize=15, fontweight="bold",
                 va="center")
        stamp = fig.text(0.93, 0.945, "", fontsize=13, va="center", ha="right", color=ACCENT, fontweight="bold")
        count = fig.text(0.07, 0.9, "", fontsize=10.5, va="center", color=GREY)

        def update(i):
            s = show[i]
            order = np.argsort(-s["f"])
            x, y = s["z"].real[order], -s["z"].imag[order]
            now_line.set_data(x, y)
            now_pts.set_data(x, y)
            bnow.set_data(s["f"][order], y)
            for g, bg, k in zip(ghosts, bghosts, range(1, trail + 1)):
                j = i - k
                if j >= 0:
                    o = np.argsort(-show[j]["f"])
                    g.set_data(show[j]["z"].real[o], -show[j]["z"].imag[o])
                    bg.set_data(show[j]["f"][o], -show[j]["z"].imag[o])
                    alpha = 0.55 * (1 - k / (trail + 1))
                else:
                    g.set_data([], [])
                    bg.set_data([], [])
                    alpha = 0.0
                g.set_alpha(alpha)
                bg.set_alpha(alpha)
            cursor.set_xdata([hours[i], hours[i]])
            when = f"t = {hours[i]:.1f} h" if span >= 2 else f"t = {hours[i] * 60:.0f} min"
            stamp.set_text(" · ".join(x for x in (when, _condition(s, area)) if x))
            earlier = min(trail, i)
            count.set_text(f"spectrum {i + 1} of {len(show)}"
                           + (f", the {earlier} before it in grey" if earlier > 1 else
                              ", the one before it in grey" if earlier == 1 else ""))

        stem = os.path.join(out_dir, STEM)
        path = None
        frames = list(range(len(show))) + [len(show) - 1] * max(1, fps)       # rest on the last spectrum for a second
        for label, cand, make_writer in _writers(stem, fps, log_fn):
            try:
                writer = make_writer()
                with writer.saving(fig, cand, dpi=dpi):
                    for i in frames:
                        update(i)
                        writer.grab_frame(facecolor="white")
                if os.path.exists(cand) and os.path.getsize(cand) > 0:
                    path = cand
                    break
            except Exception as ex:
                log_fn(f"   [eis video] {label} failed ({type(ex).__name__}: {ex}); trying the next format")
        plt.close(fig)
    if path:
        log_fn(f"   [done] {STEM:<28} {len(show)} measured spectra, {len(frames) / fps:.0f} s  ->  "
               f"{os.path.basename(path)}")
    else:
        log_fn("   [warn] the video of the measured spectra could not be written")
    return path
