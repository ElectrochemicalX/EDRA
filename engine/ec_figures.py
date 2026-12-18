"""
ec_figures.py
=============
The figures of the electrochemistry, drawn from the results of `ec_analysis`.

One set for every experiment. A figure is made when the experiment holds what
it shows, and the levels are drawn against what the instrument controlled:
current density for a current-controlled experiment, potential for a
potential-controlled one. Its file name says which ("..._by_current" or
"..._by_potential").

    figs = ec_figures.make_figures(R, cfg)        # {name: figure}

Figures of other modules (per-spectrum fits, DRT, hold windows, CO2 loss,
carbon balance) are made by those modules; `run.py` calls them all.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import edra_analysis as ca
from ec_analysis import apply_fmax
from ec_experiment import potential, current_mA

UP_COLOR = "#1D3557"               # way up a staircase
DOWN_COLOR = "#E63946"             # way down
HOLD_COLOR = "#F4A261"             # repeats at one level
INIT_COLOR = "#2D6A4F"             # before the cell was under load
FINAL_COLOR = "#8338EC"            # at the end
COL_RAW, COL_IR = "#222222", "#D55E00"
PRODUCTS = [("H2", "s", ca.C.get("H2", "#457B9D"), "H$_2$"), ("CO", "o", ca.C.get("CO", "#E63946"), "CO"),
            ("CH4", "^", ca.C.get("CH4", "#2A9D8F"), "CH$_4$"), ("C2H4", "v", ca.C.get("C2H4", "#E9C46A"), "C$_2$H$_4$")]


# ─────────────────────────────────────────────────────────────────
#  the level: current density or potential
# ─────────────────────────────────────────────────────────────────
def _lv(R) -> dict:
    return R.get("level") or dict(kind="current", word="current", label="|j|  (mA cm$^{-2}$)",
                                  name=lambda r: f"{abs(r['Is_mA']):.0f} mA")


def _potential_controlled(R) -> bool:
    return _lv(R)["kind"] == "potential"


def _elabel(cfg, ir=False) -> str:
    """Axis label of a potential: the cell voltage of a full cell, the electrode
    potential on its scale for a half-cell, said to be iR-free only when it is."""
    if not cfg.is_halfcell:
        return r"$E_{iR\text{-free}}$ (cell)  (V)" if ir else "$E_{we}$ (cell)  (V)"
    if ir and cfg.ir_factor <= 0:
        tag = (f", {cfg.ir_applied_fraction:.0%} compensated live" if cfg.ir_applied_fraction > 0
               else ", no iR correction")
        return r"$E$" + f"  ({cfg.scale_label()}{tag})"
    return (r"$E_{iR\text{-free}}$" if ir else r"$E$") + f"  ({cfg.scale_label()})"


def _level_norm(values, R):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if _potential_controlled(R):
        if v.size == 0:
            return mcolors.Normalize(0, 1)
        lo, hi = float(v.min()), float(v.max())
        return mcolors.Normalize(lo, hi if hi > lo else lo + 1e-3)
    v = v[v > 0]
    if v.size == 0:
        return mcolors.Normalize(vmin=0, vmax=1)
    lo, hi = float(v.min()), float(v.max())
    return mcolors.LogNorm(vmin=lo, vmax=hi if hi > lo else lo * 1.5 + 1e-6)


def _cmap(R):
    return plt.cm.viridis_r if _potential_controlled(R) else plt.cm.viridis


def _level_color(x, norm, R):
    if not np.isfinite(x) or (not _potential_controlled(R) and x <= 0):
        return "0.5"
    return _cmap(R)(norm(x))


def _level_colorbar(fig, ax, norm, R):
    sm = ScalarMappable(cmap=_cmap(R), norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.9)
    cb.set_label(_lv(R)["label"])
    return cb


def _eis_xy(df):
    return df["Re(Z)/Ohm"].values, df["-Im(Z)/Ohm"].values


def _phase_color(phase: str) -> str:
    return {"up": UP_COLOR, "down": DOWN_COLOR}.get(phase, HOLD_COLOR)


def _t_h(t, t0) -> float:
    return (pd.to_datetime(t) - pd.Timestamp(t0)).total_seconds() / 3600.0


def _level_view(R):
    """(rows, spectra, holds) of the first spectrum of every level: what the
    figures against the level show. Repeats at one level have their own figures."""
    gdf = R.get("geis_df")
    loops = R.get("geis_loops", [])
    holds = R.get("geis_hold_dfs", [])
    if gdf is None or gdf.empty:
        return gdf, loops, holds
    keep = (gdf["cycle"] == 1).values
    return (gdf[keep].copy(), [d for d, k in zip(loops, keep) if k], [h for h, k in zip(holds, keep) if k])


# ─────────────────────────────────────────────────────────────────
#  the experiment against time
# ─────────────────────────────────────────────────────────────────
def fig_experiment_map(R, cfg) -> Optional[plt.Figure]:
    """Current density (top) and potential (bottom) of every part of the
    experiment against time, with the impedance spectra and CV sets marked."""
    tl = R.get("ec_timeline")
    if tl is None or tl.empty:
        return None
    t0 = R.get("t0") or tl["datetime"].min()
    th = (pd.to_datetime(tl["datetime"]) - pd.Timestamp(t0)).dt.total_seconds() / 3600.0
    area = float(cfg.electrode_area_cm2)
    fig, (axI, axE) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3]))
    kinds = {"hold": ("#1D3557", "hold"), "spectrum": ("#56B4E9", "impedance sweep"), "cv": ("#E69F00", "CV"),
             "lsv": ("#D55E00", "linear sweep"), "rest": ("#8338EC", "rest")}
    seg = tl["segment"].astype(str)
    for kind, (col, lab) in kinds.items():
        m = seg.str.endswith("_" + kind).to_numpy()
        if not m.any():
            continue
        # one line per kind, broken wherever another kind or a gap lies between
        yI = np.where(m, tl["I_mA"].to_numpy(float) / area, np.nan)
        yE = np.where(m, tl["Ewe"].to_numpy(float) + cfg.ref_offset_V(), np.nan)
        axI.plot(th, yI, "-", color=col, lw=1.3, label=lab)
        axE.plot(th, yE, "-", color=col, lw=1.0)
    S = R.get("spectra_all")
    if S is not None and not S.empty:
        ts = [_t_h(t, t0) for t in S["sweep_datetime"]]
        axI.plot(ts, np.zeros(len(ts)), "|", color="#56B4E9", ms=9, mew=1.2, transform=axI.get_xaxis_transform(),
                 clip_on=False)
    axI.axhline(0, color="0.6", lw=0.6)
    axI.set_ylabel("j  (mA cm$^{-2}$)")
    axI.set_title("The experiment against time")
    axI.legend(loc="best", fontsize=8, ncol=5)
    axE.set_xlabel("time  (h)")
    axE.set_ylabel(_elabel(cfg))
    axE.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_hold_traces(R, cfg) -> Optional[plt.Figure]:
    """What the cell answered with during the hold at each level: the potential
    under current control, the current density under potential control."""
    gdf, _, holds = _level_view(R)
    if gdf is None or gdf.empty:
        return None
    pot = _potential_controlled(R)
    norm = _level_norm(gdf["x_level"].values, R)
    area = float(cfg.electrode_area_cm2)
    fig, ax = plt.subplots(figsize=(11, 6))
    missing, drawn = [], 0
    for (_, r), hold in zip(gdf.iterrows(), holds):
        if hold is None or len(hold) < 2:
            missing.append(_lv(R)["name"](r))
            continue
        t = pd.to_numeric(hold.get("time/s"), errors="coerce").to_numpy(float)
        y = current_mA(hold) / area if pot else potential(hold) + cfg.ref_offset_V()
        ax.plot((t - t[0]) / 60.0, y, color=_level_color(r["x_level"], norm, R), lw=1.4,
                ls="-" if r["phase"] == "up" else "--")
        drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xlabel("time into hold  (min)")
    ax.set_ylabel("j  (mA cm$^{-2}$)" if pot else _elabel(cfg))
    ttl = (("Current during the hold at each potential" if pot else "Potential during the hold at each current")
           + "  (solid = way up, dashed = way down)")
    if missing:
        ttl += f"\n(no hold recorded for: {', '.join(missing)})"
    ax.set_title(ttl)
    ax.grid(alpha=0.25)
    _level_colorbar(fig, ax, norm, R)
    fig.tight_layout()
    return fig


def fig_polarization(R, cfg) -> Optional[plt.Figure]:
    """The polarisation curve from the levels: potential against current
    density, as measured and iR-free, the way up and the way down."""
    gdf = R.get("geis_df")
    if gdf is None or gdf.empty:
        return None
    g = gdf[(gdf["cycle"] == 1) & np.isfinite(gdf["abs_j"]) & np.isfinite(gdf["E_V"])].copy()
    if g.empty:
        return None
    half = cfg.is_halfcell
    val = (lambda s: s) if half else np.abs          # a full cell: the size of the cell voltage
    off = cfg.ref_offset_V()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, logx in ((axL, False), (axR, True)):
        for phase, col, mk in (("up", UP_COLOR, "o"), ("down", DOWN_COLOR, "s")):
            sub = g[g["phase"] == phase].sort_values("abs_j")
            if sub.empty:
                continue
            lo, hi = val(sub["E_min"] + off), val(sub["E_max"] + off)
            y = val(sub["E_V"])
            yerr = np.abs(np.vstack([y - np.minimum(lo, hi), np.maximum(lo, hi) - y]))
            ax.errorbar(sub["abs_j"], y, yerr=yerr, fmt=mk + "-", color=col, ms=7, lw=1.6, capsize=3,
                        label=f"{phase} (as measured)")
            if sub["E_irfree_V"].notna().any() and cfg.ir_factor > 0:
                ax.plot(sub["abs_j"], val(sub["E_irfree_V"]), mk + "--", color=col, ms=6, lw=1.2, alpha=0.7,
                        mfc="white", label=f"{phase} (iR-free)")
            appx = sub[~sub["hold_recorded"].astype(bool)]
            if not appx.empty:
                ax.scatter(appx["abs_j"], val(appx["E_V"]), s=160, facecolors="none", edgecolors="black",
                           linewidths=1.3, zorder=5)
        ax.set_xlabel("|j|  (mA cm$^{-2}$)")
        ax.set_ylabel(_elabel(cfg) if half else "|$E_{we}$| (cell voltage)  (V)")
        if logx:
            ax.set_xscale("log")
        ax.set_title("log current axis" if logx else "linear current axis")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Polarisation curve from the held levels  (open black ring = potential from the "
                 "impedance sweep, no hold recorded)", y=1.02, fontsize=11)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
#  impedance against the level
# ─────────────────────────────────────────────────────────────────
def fig_nyquist_overlay(R, cfg) -> Optional[plt.Figure]:
    """The spectrum of every level on one Nyquist plot, coloured by the level."""
    gdf, loops, _ = _level_view(R)
    if gdf is None or gdf.empty:
        return None
    norm = _level_norm(gdf["x_level"].values, R)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for x_lv, df in zip(gdf["x_level"], loops):
        if df is None or df.empty:
            continue
        x, y = _eis_xy(df)
        ax.plot(x, y, "o-", color=_level_color(x_lv, norm, R), ms=3, lw=1.1, alpha=0.85)
    ax.axhline(0, ls="--", c="gray", lw=0.8)
    ax.set_xlabel("Re(Z)  (Ω)")
    ax.set_ylabel("−Im(Z)  (Ω)")
    ax.set_title(f"Nyquist plot at each {_lv(R)['word']}")
    ax.set_aspect("equal", adjustable="datalim")
    _level_colorbar(fig, ax, norm, R)
    fig.tight_layout()
    return fig


def fig_nyquist_grid(R, cfg) -> Optional[plt.Figure]:
    """One Nyquist panel per level, with its HFR and one-arc fit."""
    gdf, loops, _ = _level_view(R)
    if gdf is None or gdf.empty:
        return None
    n = len(loops)
    ncol = min(4, max(1, n))
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.2 * nrow), squeeze=False)
    axes = axes.flatten()
    for k, ((_, r), df) in enumerate(zip(gdf.iterrows(), loops)):
        ax = axes[k]
        if df is not None and not df.empty:
            x, y = _eis_xy(df)
            ax.plot(x, y, "o-", color=UP_COLOR if r["phase"] == "up" else DOWN_COLOR, ms=3, lw=1.0)
            ax.axhline(0, ls="--", c="gray", lw=0.6)
            ax.set_aspect("equal", adjustable="datalim")
            txt = f"{_lv(R)['name'](r)} ({r['phase']})\nHFR={r['HFR_mOhm']:.0f} mΩ"
            if bool(r["cpe_usable"]) and np.isfinite(r["cpe_Rct_Ohm"]):
                txt += f"\nRct={r['cpe_Rct_Ohm']:.2f} Ω, α={r['cpe_alpha']:.2f}"
            else:
                txt += "\none-arc fit rejected"
            ax.set_title(txt, fontsize=8)
        ax.tick_params(labelsize=7)
    for k in range(n, len(axes)):
        axes[k].axis("off")
    fig.supxlabel("Re(Z)  (Ω)")
    fig.supylabel("−Im(Z)  (Ω)")
    fig.suptitle(f"Nyquist plot at each {_lv(R)['word']} (blue = way up, red = way down)", y=1.0)
    fig.tight_layout()
    return fig


def fig_bode_overlay(R, cfg) -> Optional[plt.Figure]:
    """|Z| and phase against frequency for every level."""
    gdf, loops, _ = _level_view(R)
    if gdf is None or gdf.empty:
        return None
    norm = _level_norm(gdf["x_level"].values, R)
    fig, (axZ, axP) = plt.subplots(1, 2, figsize=(13, 5))
    for x_lv, df in zip(gdf["x_level"], loops):
        if df is None or df.empty or "|Z|/Ohm" not in df.columns:
            continue
        c = _level_color(x_lv, norm, R)
        axZ.loglog(df["freq/Hz"], df["|Z|/Ohm"], "-", color=c, lw=1.1, alpha=0.85)
        axP.semilogx(df["freq/Hz"], df["Phase(Z)/deg"], "-", color=c, lw=1.1, alpha=0.85)
    axZ.set_xlabel("Frequency (Hz)"); axZ.set_ylabel("|Z|  (Ω)"); axZ.set_title("Bode magnitude")
    axP.set_xlabel("Frequency (Hz)"); axP.set_ylabel("Phase  (°)"); axP.set_title("Bode phase")
    for ax in (axZ, axP):
        ax.grid(alpha=0.25, which="both")
    _level_colorbar(fig, axP, norm, R)
    fig.tight_layout()
    return fig


def _trend_vs_level(R, ycol, ylabel, title, asr_col=None, asr_label=None, logy=False, usable_only=False):
    gdf = R.get("geis_df")
    if gdf is None or gdf.empty or ycol not in gdf.columns:
        return None
    g = gdf[(gdf["cycle"] == 1) & np.isfinite(gdf["x_level"]) & np.isfinite(gdf[ycol])].copy()
    n_dropped = 0
    if usable_only:
        n_dropped = int((~g["cpe_usable"].astype(bool)).sum())
        g = g[g["cpe_usable"].astype(bool)].copy()
    if g.empty:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for phase, col, mk in (("up", UP_COLOR, "o"), ("down", DOWN_COLOR, "s")):
        sub = g[g["phase"] == phase].sort_values("x_level")
        if not sub.empty:
            ax.plot(sub["x_level"], sub[ycol], mk + "-", color=col, ms=7, lw=1.6, label=phase)
    ax.set_xlabel(_lv(R)["label"])
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} against {_lv(R)['word']}")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    if n_dropped:
        cfg = R.get("_cfg")
        ax.text(0.01, 0.02, f"{n_dropped} point(s) hidden: one-arc fit rejected\n"
                f"(α pinned, rmse > {getattr(cfg, 'cpe_rmse_max', 0.15):g}, or Rct ≫ arc span)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, style="italic", color="0.35")
    if asr_col and asr_col in g.columns:
        ratio = (g[asr_col] / g[ycol]).replace([np.inf, -np.inf], np.nan).dropna()
        if not ratio.empty:                      # second axis: the same numbers times the area
            ax2 = ax.twinx()
            lo, hi = ax.get_ylim()
            ax2.set_ylim(lo * float(ratio.iloc[0]), hi * float(ratio.iloc[0]))
            ax2.set_ylabel(asr_label)
    fig.tight_layout()
    return fig


def fig_hfr_vs_level(R, cfg):
    return _trend_vs_level(R, "HFR_mOhm", "HFR  (mΩ)", "High-frequency (ohmic) resistance",
                           asr_col="HFR_ASR_Ohm_cm2", asr_label="ASR  (Ω cm$^{2}$)")


def fig_rct_vs_level(R, cfg):
    return _trend_vs_level(R, "cpe_Rct_Ohm", "$R_{ct}$ (one-arc fit)  (Ω)", "Charge-transfer resistance",
                           asr_col="cpe_Rct_ASR_Ohm_cm2", asr_label="ASR  (Ω cm$^{2}$)", logy=True, usable_only=True)


def fig_capacitance_vs_level(R, cfg) -> Optional[plt.Figure]:
    """Apex-arc capacitance and CPE effective capacitance (left axis) plus the
    CPE exponent alpha (right axis) against the level.

    The apex-arc capacitance is model-free (peak of the arc) and is shown for
    every current; the CPE-derived C_eff and alpha are shown only where the
    one-arc fit passed the quality gate, since a rejected fit gives a
    meaningless effective capacitance."""
    gdf = R.get("geis_df")
    if gdf is None or gdf.empty:
        return None
    g = gdf[(gdf["cycle"] == 1) & np.isfinite(gdf["x_level"])].copy().sort_values("x_level")
    usable = g["cpe_usable"].astype(bool) if "cpe_usable" in g.columns \
        else pd.Series(True, index=g.index)
    arc_ok = g["arc_usable"].astype(bool) if "arc_usable" in g.columns \
        else pd.Series(True, index=g.index)
    gc = g[usable]
    ga = g[arc_ok]
    n_cpe_drop = int((~usable).sum())
    n_arc_drop = int((~arc_ok).sum())
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plotted = False

    def _plot_by_phase(frame, col, color, marker, base_label):
        nonlocal plotted
        first = True
        for phase, ls in (("up", "-"), ("down", "--")):
            sub = frame[frame["phase"] == phase].sort_values("x_level")
            if sub.empty or not sub[col].notna().any():
                continue
            ax.plot(sub["x_level"], sub[col], marker, ls=ls, color=color,
                    ms=6, lw=1.5,
                    label=base_label if first else None)
            plotted = True
            first = False

    _plot_by_phase(ga, "C_arc_mF_cm2", "#2A9D8F", "o", "apex arc C (model-free)")
    _plot_by_phase(gc, "cpe_C_mF_cm2", "#264653", "s", "CPE $C_{eff}$ (Brug)")
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(_lv(R)["label"])
    ax.set_ylabel("Capacitance  (mF cm$^{-2}$)")
    ax.set_title(f"Interfacial capacitance under load against {_lv(R)['word']}\n"
                 "(arc-equivalent — mixes $C_{dl}$, pseudocap. & faradaic relaxation)")
    ax.grid(alpha=0.25)
    notes = ["solid = way up,  dashed = way down"]
    if n_arc_drop:
        notes.append(f"apex-arc: {n_arc_drop} hidden (arc not closed in window)")
    if n_cpe_drop:
        notes.append(f"CPE: {n_cpe_drop} hidden (fit rejected)")
    if notes:
        ax.text(0.99, 0.97, "\n".join(notes),
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                style="italic", color="0.35")
    ax2 = ax.twinx()
    if gc["cpe_alpha"].notna().any():
        first = True
        for phase, ls in (("up", "-"), ("down", "--")):
            sub = gc[gc["phase"] == phase].sort_values("x_level")
            if sub.empty or not sub["cpe_alpha"].notna().any():
                continue
            ax2.plot(sub["x_level"], sub["cpe_alpha"], "^", ls=ls, color="#E76F51",
                     ms=6, lw=1.2, label="CPE α" if first else None)
            first = False
        ax2.set_ylabel("CPE exponent α", color="#E76F51")
        ax2.tick_params(axis="y", colors="#E76F51")
        ax2.set_ylim(0.3, 1.02)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def fig_hold_trends(R, cfg) -> Optional[plt.Figure]:
    """Extended-hold evolution: cell voltage, HFR and charge-transfer metrics of
    every repeated GEIS cycle at the held current, against elapsed time.  Only
    produced when the experiment contains a looped GEIS (repeats at one
    current); a plain up/down ramp skips it."""
    gdf = R.get("geis_df")
    if gdf is None or gdf.empty or "n_cycles" not in gdf.columns:
        return None
    h = gdf[gdf["n_cycles"] > 1].copy()
    if len(h) < 3:
        return None
    t = pd.to_datetime(h["datetime"], errors="coerce")
    if t.notna().sum() < 3:
        return None
    h["elapsed_h"] = (t - t.min()).dt.total_seconds() / 3600.0

    fig, (axE, axH, axR) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    pot = _potential_controlled(R)
    currents = sorted(h["order"].dropna().unique())
    multi = len(currents) > 1
    for jv in currents:
        s = h[h["order"] == jv].sort_values("elapsed_h")
        lab = _lv(R)["name"](s.iloc[0]) if multi else None
        if pot:                                  # potential held: what evolves is the current
            axE.plot(s["elapsed_h"], s["abs_j"], "o-", ms=3.5, lw=1.2,
                     color=HOLD_COLOR if not multi else None, label=lab)
        else:
            axE.plot(s["elapsed_h"], np.abs(s["E_mean"]), "o-", ms=3.5, lw=1.2,
                     color=HOLD_COLOR if not multi else None, label=lab)
            axE.fill_between(s["elapsed_h"], np.abs(s["E_min"]), np.abs(s["E_max"]),
                             alpha=0.18, color=HOLD_COLOR if not multi else None)
        axH.plot(s["elapsed_h"], s["HFR_mOhm"], "s-", ms=3.5, lw=1.2,
                 color="#1D3557", label=lab)
        su = s[s["cpe_usable"]]
        axR.plot(su["elapsed_h"], su["cpe_Rct_Ohm"], "o-", ms=3.5, lw=1.2,
                 color="#264653", label="$R_{ct}$ (one-arc fit)" if jv == currents[0] else None)
    axC = axR.twinx()
    for jv in currents:
        s = h[(h["order"] == jv) & h["arc_usable"]].sort_values("elapsed_h")
        axC.plot(s["elapsed_h"], s["C_arc_mF_cm2"], "^--", ms=3.5, lw=1.0,
                 color="#2A9D8F", alpha=0.8,
                 label="apex arc C" if jv == currents[0] else None)
    axE.set_ylabel("|j|  (mA cm$^{-2}$)" if pot else "|$E_{we}$|  (V)")
    axE.set_title("Series of spectra at one level: how each repeat evolved"
                  + ("" if pot else "\n(band = lowest to highest potential within each repeat)"))
    axH.set_ylabel("HFR  (m$\\Omega$)")
    axR.set_ylabel("$R_{ct}$  ($\\Omega$)", color="#264653")
    axC.set_ylabel("C$_{arc}$  (mF cm$^{-2}$)", color="#2A9D8F")
    axR.set_xlabel("time into hold  (h)")
    for ax in (axE, axH, axR):
        ax.grid(alpha=0.25)
    if multi:
        axE.legend(fontsize=8)
    ln1, lb1 = axR.get_legend_handles_labels()
    ln2, lb2 = axC.get_legend_handles_labels()
    if ln1 or ln2:
        axR.legend(ln1 + ln2, lb1 + lb2, fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def fig_hold_nyquist_evolution(R, cfg, max_spectra: int = 24) -> Optional[plt.Figure]:
    """Nyquist evolution over an extended hold: the repeated GEIS spectra at the
    held current, coloured by elapsed time (evenly subsampled to stay legible)."""
    gdf = R.get("geis_df")
    loops = R.get("geis_loops", [])
    if gdf is None or gdf.empty or "n_cycles" not in gdf.columns:
        return None
    mask = (gdf["n_cycles"] > 1).values
    if mask.sum() < 3:
        return None
    sub = gdf[mask].reset_index(drop=True)
    sub_loops = [d for d, k in zip(loops, mask) if k]
    t = pd.to_datetime(sub["datetime"], errors="coerce")
    el_h = (t - t.min()).dt.total_seconds() / 3600.0
    # even subsample, always keeping first and last
    n = len(sub)
    idx = (list(range(n)) if n <= max_spectra else
           sorted(set(np.linspace(0, n - 1, max_spectra).round().astype(int))))
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=0.0, vmax=max(float(el_h.max()), 1e-9))
    cmap = plt.cm.plasma
    fig, ax = plt.subplots(figsize=(9, 7))
    for i in idx:
        d = sub_loops[i]
        if d is None or d.empty:
            continue
        x, y = _eis_xy(d)
        # Markers, not a connected line: with dozens of overlaid spectra the
        # connecting segments cross each other and turn the plot into a mesh,
        # and a stray point drags a visible spike across the figure.
        ax.plot(x, y, "o", color=cmap(norm(el_h.iloc[i])), ms=2.6, alpha=0.85,
                mew=0)
    ax.axhline(0, ls="--", c="gray", lw=0.8)
    first = sub.drop_duplicates("order")
    jtxt = ", ".join(_lv(R)["name"](r) for _, r in first.iterrows())
    ax.set_xlabel("Re(Z)  (Ω)")
    ax.set_ylabel("−Im(Z)  (Ω)")
    ax.set_title(f"Impedance over the series at {jtxt}\n({len(idx)} of {n} spectra shown)")
    ax.set_aspect("equal", adjustable="datalim")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label="time into hold  (h)", shrink=0.85)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
#  before the load and at the end
# ─────────────────────────────────────────────────────────────────
def fig_rest_initial_final(R, cfg) -> Optional[plt.Figure]:
    """The spectrum at rest before the cell was first under load and the last
    one at rest, on one Nyquist and one Bode plot, with the change in HFR."""
    rest, loops = R.get("rest_df"), R.get("rest_loops", [])
    if rest is None or rest.empty:
        return None
    picks = [(R.get("rest_initial"), INIT_COLOR, "initial"), (R.get("rest_final"), FINAL_COLOR, "final")]
    picks = [(i, c, lab) for i, c, lab in picks if i is not None]
    if not picks:
        return None
    pos = {idx: k for k, idx in enumerate(rest.index)}
    fig, (axn, axb) = plt.subplots(1, 2, figsize=(13, 5.5))
    for i, c, lab in picks:
        df = loops[pos[i]]
        if df is None or df.empty:
            continue
        x, y = _eis_xy(df)
        axn.plot(x, y, "o-", color=c, ms=3.5, lw=1.3, label=lab)
        if "|Z|/Ohm" in df.columns:
            axb.loglog(df["freq/Hz"], df["|Z|/Ohm"], "-", color=c, lw=1.4, label=lab)
    axn.axhline(0, ls="--", c="gray", lw=0.8)
    axn.set_xlabel("Re(Z)  (Ω)"); axn.set_ylabel("−Im(Z)  (Ω)")
    axn.set_aspect("equal", adjustable="datalim")
    hfr = R.get("peis_hfr", {})
    sub = "Nyquist plot at rest"
    a, b = hfr.get("initial", np.nan), hfr.get("final", np.nan)
    if np.isfinite(a) and np.isfinite(b):
        sub += f"   (HFR {a * 1000:.0f} → {b * 1000:.0f} mΩ, Δ = {(b - a) * 1000:+.0f} mΩ)"
    axn.set_title(sub)
    axn.legend()
    axb.set_xlabel("Frequency (Hz)"); axb.set_ylabel("|Z|  (Ω)")
    axb.set_title("Bode magnitude at rest"); axb.legend(); axb.grid(alpha=0.25, which="both")
    fig.tight_layout()
    return fig


def _cv_sets(R):
    exp = R.get("experiment")
    return [p for p in (exp.cvs if exp is not None else []) if p.df is not None and len(p.df) >= 6]


def fig_cva_initial_final(R, cfg) -> Optional[plt.Figure]:
    """The CV before the first load and the last one (at the fastest scan
    rate), and the capacitance fit of each."""
    D = R.get("dlc_cv_df")
    if D is None or D.empty:
        return None
    rows = [(r, c) for which, c in (("initial", INIT_COLOR), ("final", FINAL_COLOR))
            for _, r in D[D["which"] == which].iterrows()]
    if not rows:
        return None
    sets = _cv_sets(R)
    area = float(cfg.electrode_area_cm2)
    fig, (axc, axf) = plt.subplots(1, 2, figsize=(13, 5.5))
    for r, c in rows:
        k = int(r["set"]) - 1
        if not 0 <= k < len(sets):
            continue
        df = sets[k].df
        rates = np.asarray(r["sr_arr"], float)
        ns = (pd.to_numeric(df["Ns"], errors="coerce").fillna(0).astype(int).to_numpy()
              if "Ns" in df.columns else np.zeros(len(df), int))
        present = [n for n in sorted(set(ns)) if n < len(rates)]
        if not present:
            continue
        top = max(present, key=lambda n: rates[n])
        m = ns == top
        axc.plot(potential(df)[m] + cfg.ref_offset_V(), current_mA(df)[m] / area, color=c, lw=1.3,
                 label=f"{r['which']} ({rates[top]:g} mV s$^{{-1}}$)")
        sr, im = rates, np.asarray(r["icap_arr"], float)
        ok = np.isfinite(sr) & np.isfinite(im)
        if ok.sum() >= 1:
            lab = (f"{r['which']}: {r['DLC_mF_cm2']:.3f} mF cm$^{{-2}}$ at {r['E_eval_V']:+.3f} V"
                   if np.isfinite(r["DLC_mF_cm2"]) else r["which"])
            axf.scatter(sr[ok], im[ok], color=c, s=45, zorder=3, label=lab)
        if ok.sum() >= 2 and np.isfinite(r["slope"]):
            xx = np.linspace(0, sr[ok].max() * 1.05, 50)
            axf.plot(xx, r["slope"] * xx * 1e-3 + r["intercept_mA"], color=c, lw=1.4, alpha=0.8)
    axc.axhline(0, ls="--", c="gray", lw=0.8)
    axc.set_xlabel(_elabel(cfg)); axc.set_ylabel("j  (mA cm$^{-2}$)")
    axc.set_title("CV before the first load and at the end (fastest scan rate)")
    axc.legend(fontsize=8); axc.grid(alpha=0.2)
    axf.set_xlabel("scan rate ν  (mV s$^{-1}$)")
    axf.set_ylabel("|$I_a-I_c$|/2  (mA)")
    axf.set_title("Double-layer capacitance fit")
    axf.legend(fontsize=8); axf.grid(alpha=0.2)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
#  linear sweeps and rests
# ─────────────────────────────────────────────────────────────────
def fig_lsv(R, cfg) -> Optional[plt.Figure]:
    """Every linear sweep: current density against potential, as measured and
    iR-corrected (one panel when no correction is applied)."""
    L = R.get("lsv") or []
    if not L:
        return None
    ir = cfg.ir_factor > 0 and any(np.isfinite(l["E_irfree_V"]).any() for l in L)
    if ir:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    else:
        fig, a1 = plt.subplots(figsize=(8, 5.2))
        a2 = a1
    cols = plt.cm.plasma(np.linspace(0.05, 0.85, len(L)))
    t0 = R.get("t0")
    for c, l in zip(cols, L):
        when = f"t = {_t_h(l['t_start'], t0):.2f} h, " if t0 is not None and l.get("t_start") is not None else ""
        a1.plot(l["E_V"], l["j"], "-", color=c, lw=1.4,
                label=f"step {int(l['step']):02d}  ({when}{l['scan_rate_mV_s']:g} mV s$^{{-1}}$)")
        if ir and np.isfinite(l["E_irfree_V"]).any():
            a2.plot(l["E_irfree_V"], l["j"], "-", color=c, lw=1.4, label=f"Ru = {l['Ru_used_Ohm']:.2f} Ω")
        for thr in cfg.lsv_onset_j_mA_cm2:
            v = l.get(f"onset_{thr:g}_iR", np.nan)
            if np.isfinite(v):
                a2.plot(v, l["sign"] * thr, "o", mfc="white", mec=c, ms=6)
    panels = ((a1, "(a) as measured", False), (a2, "(b) iR-corrected", True)) if ir else ((a1, "", False),)
    for a, ttl, ir_ in panels:
        a.axhline(0, color="0.6", lw=0.7)
        a.set_xlabel(_elabel(cfg, ir_))
        a.set_title(ttl, loc="left")
        a.legend(fontsize=7)
        a.grid(alpha=0.25)
    a1.set_ylabel("j  (mA cm$^{-2}$)")
    fig.suptitle("Linear sweep voltammetry  (open circles: onset at "
                 + ", ".join(f"{t:g}" for t in cfg.lsv_onset_j_mA_cm2) + " mA cm$^{-2}$)")
    fig.tight_layout()
    return fig


def fig_lsv_tafel(R, cfg) -> Optional[plt.Figure]:
    """Tafel plot of the linear sweeps of a half-cell (total current)."""
    if not cfg.is_halfcell:
        return None                              # a cell voltage has no Tafel slope
    L = [l for l in (R.get("lsv") or []) if l.get("tafel")]
    if not L:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 6))
    cols = plt.cm.plasma(np.linspace(0.05, 0.85, len(L)))
    for c, l in zip(cols, L):
        E = l["E_irfree_V"] if l["tafel_on_iR"] else l["E_V"]
        jc = l["sign"] * l["j"]
        m = jc > 0
        ax.plot(np.log10(jc[m]), E[m], "-", color=c, lw=1.1, alpha=0.8)
        tf = l["tafel"]
        xs = np.linspace(np.log10(tf["j_lo"]), np.log10(tf["j_hi"]), 20)
        ax.plot(xs, tf["slope_signed_V_dec"] * xs + tf["intercept_V"], "--", color=c, lw=2.2,
                label=f"step {int(l['step']):02d}: {tf['slope_mV_dec']:.0f} mV dec$^{{-1}}$ "
                      f"(R²={tf['r2']:.3f}, {np.log10(tf['j_hi'] / tf['j_lo']):.1f} dec)")
    ax.set_xlabel("log$_{10}$ |j|  (mA cm$^{-2}$)")
    ax.set_ylabel(_elabel(cfg, ir=L[0]["tafel_on_iR"]))
    ax.set_title(("" if cfg.ir_factor > 0 else "Not iR-corrected: the slope includes the ohmic drop. ")
                 + "Tafel analysis of the linear sweep (total current: every reaction together;\n"
                   "404_partial_current_Tafel gives the slope of each product)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_rest_potential(R, cfg) -> Optional[plt.Figure]:
    """The potential at open circuit against time, for every rest."""
    O = [o for o in (R.get("rests") or []) if o.get("df") is not None and len(o["df"]) > 1]
    if not O:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    shown = O if len(O) <= 8 else O[:4] + O[-4:]
    for o in shown:
        d = o["df"]
        t = pd.to_numeric(d.get("time/s"), errors="coerce").to_numpy(float)
        ax.plot((t - t[0]) / 60.0, potential(d) + cfg.ref_offset_V(), "-",
                label=f"step {int(o['step']):02d}" + (f" (repeat {int(o['repeat'])})" if int(o["repeat"]) > 1 else "")
                      + f": ends at {o['E_last_V']:+.3f} V")
    ax.set_xlabel("time  (min)")
    ax.set_ylabel(_elabel(cfg))
    ax.set_title("Potential at open circuit" + (f"  (first and last 4 of {len(O)} rests)" if len(O) > 8 else ""))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
#  gas products against the level
# ─────────────────────────────────────────────────────────────────
def _fe_levels(R, cfg):
    """(table, x, axis label, are bars categories) of the FE per level."""
    F = R.get("fe_by_level")
    if F is None or F.empty:
        return None, None, None
    F = F.copy()
    if (F["control"] == "potential").all():
        ir = cfg.ir_factor > 0
        F["x"] = F["E_irfree_V"].where(np.isfinite(F["E_irfree_V"]) & ir, F["E_V"])
        label = _elabel(cfg, True)
    else:
        F["x"] = F["abs_j"]
        label = "|j|  (mA cm$^{-2}$)"
    F = F[np.isfinite(F["x"])].sort_values("x").reset_index(drop=True)
    return (F, F["x"].to_numpy(float), label) if len(F) else (None, None, None)


def _products_in(F):
    return [(p, mk, col, lab) for p, mk, col, lab in PRODUCTS
            if f"FE_{p}_mean" in F.columns and F[f"FE_{p}_mean"].notna().any()]


def _uncounted_note(ax, F):
    n = int((~F["counted"].astype(bool)).sum())
    if n:
        ax.text(0.01, 0.02, f"hollow: {n} level(s) where no sample passed the checks\n(mean of all its samples, "
                "not a result)", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, style="italic",
                color="0.35")


def fig_fe_vs_level(R, cfg) -> Optional[plt.Figure]:
    """Faradaic efficiency (left) and partial current density (right) of each
    gas product against the level. Mean ± s.d. of the samples that count in
    the averages; a level where none counts is drawn hollow."""
    F, x, xlabel = _fe_levels(R, cfg)
    if F is None:
        return None
    prods = _products_in(F)
    if not prods:
        return None
    ok = F["counted"].astype(bool).to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for p, mk, col, lab in prods:
        for ax, ycol, ecol in ((a1, f"FE_{p}_mean", f"FE_{p}_std"), (a2, f"j_{p}_mA_cm2", f"j_{p}_mA_cm2_sd")):
            if ycol not in F.columns:
                continue
            y = F[ycol].to_numpy(float)
            e = F[ecol].to_numpy(float) if ecol in F.columns else np.full(len(F), np.nan)
            e = np.where(np.isfinite(e), e, 0.0)
            ax.plot(x, y, "-", color=col, lw=1.2, alpha=0.6, zorder=2)
            if ok.any():
                ax.errorbar(x[ok], y[ok], yerr=e[ok], fmt=mk, color=col, ms=7, capsize=3, lw=1.2, label=lab, zorder=3)
            if (~ok).any():
                ax.plot(x[~ok], y[~ok], mk, mfc="white", mec=col, ms=7, zorder=3, label=None if ok.any() else lab)
    if "FE_total_mean" in F.columns and F["FE_total_mean"].notna().any():
        a1.plot(x, F["FE_total_mean"], "k--", lw=1, label="total")
    a1.axhline(100, color="0.6", lw=0.7, ls=":")
    a1.set_ylabel("Faradaic efficiency  (%)")
    a2.set_ylabel("partial |j|  (mA cm$^{-2}$)")
    for a in (a1, a2):
        a.set_xlabel(xlabel)
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    a1.set_ylim(bottom=0)
    a1.set_title("Faradaic efficiency at each level", loc="left")
    a2.set_title("Partial current densities", loc="left")
    _uncounted_note(a1, F)
    fig.tight_layout()
    return fig


def fig_fe_stacked(R, cfg) -> Optional[plt.Figure]:
    """One stacked bar per level: the share of each gas product."""
    F, x, xlabel = _fe_levels(R, cfg)
    if F is None:
        return None
    prods = _products_in(F)
    if not prods:
        return None
    pot = (F["control"] == "potential").all()
    ok = F["counted"].astype(bool).to_numpy()
    pos = np.arange(len(F))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(F) + 3), 5.2))
    bottom = np.zeros(len(F))
    for p, _, col, lab in prods:
        y = np.nan_to_num(F[f"FE_{p}_mean"].to_numpy(float))
        bars = ax.bar(pos, y, 0.65, bottom=bottom, color=col, edgecolor="white", lw=0.6, label=lab)
        for k, (b, v) in enumerate(zip(bars, y)):
            if not ok[k]:
                b.set_hatch("///"); b.set_alpha(0.45)
            if v >= 4:
                ax.text(b.get_x() + b.get_width() / 2, bottom[k] + v / 2, f"{v:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if ok[k] else "0.2")
        bottom += y
    ax.axhline(100, color="0.4", lw=0.8, ls=":")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{v:+.2f}" if pot else f"{v:g}" for v in np.round(x, 2 if pot else 1)])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Faradaic efficiency  (%)")
    ax.set_title("Gas products at each level")
    ax.legend(fontsize=8, ncol=len(prods), loc="upper right")
    ax.set_ylim(0, max(110.0, float(np.nanmax(bottom)) * 1.12))
    if (~ok).any():
        ax.text(0.01, 0.98, "hatched: no sample passed the checks (mean of all its samples, not a result)",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.5, style="italic", color="0.35")
    fig.tight_layout()
    return fig


def fig_partial_tafel(R, cfg) -> Optional[plt.Figure]:
    """Electrode potential against the logarithm of each product's partial
    current density (half-cell), with a straight line through the levels."""
    if not cfg.is_halfcell:
        return None
    F = R.get("fe_by_level")
    if F is None or F.empty:
        return None
    F = F[F["counted"].astype(bool)]
    if len(F) < 2:
        return None
    ir = cfg.ir_factor > 0
    x = F["E_irfree_V"].where(np.isfinite(F["E_irfree_V"]) & ir, F["E_V"]).to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    lines = []
    for p, mk, col, lab in PRODUCTS:
        c = f"j_{p}_mA_cm2"
        if c not in F.columns:
            continue
        j = F[c].to_numpy(float)
        m = np.isfinite(j) & (j > 0) & np.isfinite(x)
        if m.sum() < 2:
            continue
        lj = np.log10(j[m])
        ax.plot(lj, x[m], mk, color=col, label=lab)
        k, b = np.polyfit(lj, x[m], 1)
        xs = np.linspace(lj.min(), lj.max(), 10)
        ax.plot(xs, k * xs + b, "--", color=col)
        lines.append(f"{p}: {abs(k) * 1000:.0f} mV/dec over {int(m.sum())} levels")
    if not lines:
        plt.close(fig)
        return None
    ax.set_xlabel("log$_{10}$ partial |j|  (mA cm$^{-2}$)")
    ax.set_ylabel(_elabel(cfg, True))
    ax.set_title("Partial-current Tafel plot\n" + "; ".join(lines)
                 + "\n(straight line through all levels: check the plot for curvature)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
#  the set
# ─────────────────────────────────────────────────────────────────
def figure_names(R) -> list:
    """[(file name, function, what it shows)] in the order they are made. The
    names that depend on the level use its word ('current' or 'potential')."""
    w = _lv(R)["word"]
    pot = _potential_controlled(R)
    return [
        ("002_experiment_map", fig_experiment_map, "current and potential of every part against time"),
        ("401_chronoamperograms" if pot else "401_chronopotentiograms", fig_hold_traces,
         "the current during each hold" if pot else "the potential during each hold"),
        ("402_polarization_curve", fig_polarization, "potential against current density from the held levels"),
        (f"503_nyquist_overlay_by_{w}", fig_nyquist_overlay, f"the spectrum at each {w} on one plot"),
        (f"551_nyquist_grid_per_{w}", fig_nyquist_grid, f"one Nyquist panel per {w}"),
        (f"552_bode_overlay_by_{w}", fig_bode_overlay, f"|Z| and phase at each {w}"),
        (f"504_HFR_vs_{w}", fig_hfr_vs_level, f"ohmic resistance against {w}"),
        (f"505_Rct_vs_{w}", fig_rct_vs_level, f"charge-transfer resistance against {w}"),
        (f"506_capacitance_vs_{w}", fig_capacitance_vs_level, f"capacitance under load against {w}"),
        ("801_PEIS_initial_vs_final", fig_rest_initial_final, "the spectrum at rest before and after"),
        ("802_CVA_initial_vs_final", fig_cva_initial_final, "the CV and its capacitance fit before and after"),
        ("554_hold_trends_vs_time", fig_hold_trends, "potential, HFR and arc of a series at one level"),
        ("553_hold_nyquist_evolution", fig_hold_nyquist_evolution, "the spectra of a series at one level"),
        ("403_LSV", fig_lsv, "the linear sweeps"),
        ("451_LSV_Tafel", fig_lsv_tafel, "Tafel plot of the linear sweeps"),
        ("405_OCV", fig_rest_potential, "the potential at open circuit"),
    ]


def gas_figure_names(R) -> list:
    """The figures of the gas products against the level."""
    pot = False
    F = R.get("fe_by_level")
    if F is not None and not F.empty:
        pot = bool((F["control"] == "potential").all())
    return [
        ("102_FE_vs_potential" if pot else "102_FE_vs_current_density", fig_fe_vs_level,
         "Faradaic efficiency and partial current of each product at each level"),
        ("151_FE_stacked_vs_potential" if pot else "151_FE_stacked_vs_current_density", fig_fe_stacked,
         "the share of each product at each level"),
        ("404_partial_current_Tafel", fig_partial_tafel, "potential against each product's partial current"),
    ]


def make_figures(R, cfg, names=None, wanted=None, log_fn=print) -> dict:
    """{file name: figure}. `names` defaults to `figure_names(R)`; `wanted`
    is a function of the file name saying whether a figure is asked for."""
    figs = {}
    for name, fn, _ in (names if names is not None else figure_names(R)):
        if wanted is not None and not wanted(name):
            continue
        try:
            fig = fn(R, cfg)
        except Exception as ex:
            log_fn(f"   [warn] figure {name} could not be drawn: {ex}")
            continue
        if fig is not None:
            figs[name] = fig
    return figs
