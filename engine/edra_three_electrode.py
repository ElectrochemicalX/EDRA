"""
edra_three_electrode.py
======================
Reference-strip (three-electrode) analysis: splits a whole-cell measurement into
its cathode and anode halves.

WHY THIS MODULE EXISTS
----------------------
A two-electrode MEA measurement returns one impedance and one voltage for the
whole cell, so every feature is a sum: a rising arc could be the cathode
flooding or the anode drying and there is no way to tell.  With a reference
strip between the membrane layers EC-Lab records the working electrode against
the reference (``<Ewe>``, ``Re(Z)``), the counter electrode against the same
reference (``<Ece>``, ``Re(Zce)``), and the full cell (``<Ewe-Ece>``,
``Re(Zwe-ce)``).  Every claim of the form "the CATHODE does X" needs this file;
without it the honest phrasing is "the cell does X".

WHAT IS PRODUCED
----------------
  508_three_electrode_nyquist    WE | CE | full cell | the three overlaid
  406_three_electrode_potential  Ewe, Ece and Ewe-Ece vs time, plus the split of
                                the cell voltage into its two electrode shares
  508_three_electrode_table.txt  per-cycle R_hf, arc size and potential for each
                                electrode, and the cathode's share of each

A NOTE ON WHAT THE SPLIT DOES AND DOES NOT GIVE
-----------------------------------------------
The reference sees a point in the membrane, so "cathode" here means everything
between the working electrode and that point -- catalyst layer, ionomer, and
whatever fraction of the membrane lies on the cathode side.  It is a cut, not a
perfect electrode isolation, and its position is not exactly known.  Report it
as "cathode-side" rather than "cathode", and treat the SPLIT RATIO as the robust
quantity rather than either absolute value.

Reference-strip spectra also carry a characteristic artefact: at high frequency
the strip geometry can push Re(Zce) slightly NEGATIVE, which is unphysical for a
passive element and signals reference-electrode impedance coupling rather than
cell behaviour.  The code flags this instead of hiding it; those points must be
excluded before any DRT or ECM fitting of the CE spectrum.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ── column names EC-Lab uses, in the order we prefer them ────────────────
WE_COLS = dict(re="Re(Z)/Ohm", im="-Im(Z)/Ohm", E="<Ewe>/V")
CE_COLS = dict(re="Re(Zce)/Ohm", im="-Im(Zce)/Ohm", E="<Ece>/V")
FULL_COLS = dict(re="Re(Zwe-ce)/Ohm", im="-Im(Zwe-ce)/Ohm", E="<Ewe-Ece>/V")

COL_WE = "#0F6B6B"      # teal    – working electrode (cathode)
COL_CE = "#C2401C"      # coral   – counter electrode (anode)
COL_FULL = "#4A2E70"    # aubergine – full cell


def has_ce_data(df) -> bool:
    """True when a frame carries usable counter-electrode data.

    Presence of the column is not enough: EC-Lab writes the CE columns for
    two-electrode runs too and fills them with zeros or NaN, so require some
    genuine variation before claiming a three-electrode measurement.
    """
    if df is None or getattr(df, "empty", True):
        return False
    cols = set(getattr(df, "columns", []))
    if not ({CE_COLS["re"], CE_COLS["E"]} & cols):
        return False
    for c in (CE_COLS["E"], CE_COLS["re"]):
        if c in cols:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size > 3 and np.nanstd(v) > 1e-9 and np.any(np.abs(v) > 1e-6):
                return True
    return False


def detect(mpt_frames, log_fn=print) -> dict:
    """Scan loaded .mpt frames and report which carry CE data."""
    hits = {name: has_ce_data(df) for name, df in (mpt_frames or {}).items()}
    n = sum(hits.values())
    if n:
        log_fn(f"   [3E] reference strip detected: counter-electrode data in "
               f"{n}/{len(hits)} file(s) — cathode/anode split available")
    return hits


def split_frame(df) -> dict:
    """Separate one frame into sweep (freq>0) and hold (freq==0) parts and pull
    out the WE / CE / full-cell impedance and potential columns."""
    d = df.copy()
    d = d.loc[:, ~d.columns.duplicated()]
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    # Techniques with no frequency axis (OCV, CP, CVA) have no "freq/Hz" column
    # at all.  d.get() then returns None and the comparison collapses to a
    # scalar instead of a row mask, so build an explicit all-hold mask instead.
    if "freq/Hz" in d.columns:
        f = pd.to_numeric(d["freq/Hz"], errors="coerce")
        sweep, hold = d[f > 0].copy(), d[(f == 0) | f.isna()].copy()
    else:
        f = pd.Series(np.nan, index=d.index)
        sweep, hold = d.iloc[0:0].copy(), d.copy()
    out = dict(sweep=sweep, hold=hold)
    for tag, cols in (("we", WE_COLS), ("ce", CE_COLS), ("full", FULL_COLS)):
        if cols["re"] in sweep.columns and cols["im"] in sweep.columns:
            out[f"Z_{tag}"] = (sweep[cols["re"]].to_numpy(float)
                               - 1j * sweep[cols["im"]].to_numpy(float))
        if cols["E"] in d.columns:
            out[f"E_{tag}"] = d[cols["E"]].to_numpy(float)
    out["f"] = sweep["freq/Hz"].to_numpy(float) if len(sweep) else np.array([])
    return out


def check_consistency(S) -> dict:
    """Verify Z_full == Z_we + Z_ce and E_full == E_we - E_ce.

    EC-Lab derives the full-cell columns from the two half measurements, so
    these should agree to machine precision.  A non-zero residual means the
    columns were not all recorded in the same run and the split cannot be
    trusted.  Also counts high-frequency points where Re(Zce) < 0, which is
    the reference-strip artefact, not cell behaviour.
    """
    r = {}
    if all(k in S for k in ("Z_we", "Z_ce", "Z_full")):
        num = np.abs(S["Z_full"] - (S["Z_we"] + S["Z_ce"]))
        den = np.abs(S["Z_full"])
        e = 100 * num[den > 0] / den[den > 0]
        r["Z_resid_pct_median"] = float(np.nanmedian(e)) if e.size else np.nan
        r["Z_resid_pct_max"] = float(np.nanmax(e)) if e.size else np.nan
        r["Z_additive"] = bool(r.get("Z_resid_pct_max", 1e9) < 1.0)
    if "Z_ce" in S:
        neg = np.real(S["Z_ce"]) < 0
        r["ce_negative_Re_pts"] = int(np.sum(neg))
        r["ce_negative_Re_frac"] = float(np.mean(neg)) if neg.size else np.nan
        if r["ce_negative_Re_pts"] and "f" in S and len(S["f"]) == neg.size:
            r["ce_negative_f_min"] = float(np.nanmin(S["f"][neg]))
    if all(k in S for k in ("E_we", "E_ce", "E_full")):
        d = np.abs(S["E_full"] - (S["E_we"] - S["E_ce"]))
        r["E_resid_V_median"] = float(np.nanmedian(d))
    return r


# ═════════════════════════════════════════════════════════════════
#  FIGURES
# ═════════════════════════════════════════════════════════════════
def fig_nyquist(S, chk=None, title="Three-electrode Nyquist"):
    """WE | CE | full cell | the three overlaid.

    The overlay is the point of the figure: the full-cell arc a two-electrode
    measurement would have returned is the SUM of two arcs that need not have
    the same shape or the same characteristic frequency.  Seeing them separated
    is what licenses attributing a feature to one electrode.
    """
    if "Z_we" not in S or "Z_ce" not in S:
        return None
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 7.4))
    axs = axs.ravel()
    sets = [("Z_we", "working electrode (cathode side)", COL_WE),
            ("Z_ce", "counter electrode (anode side)", COL_CE),
            ("Z_full", "full cell (WE-CE)", COL_FULL)]
    for ax, (k, lab, c) in zip(axs[:3], sets):
        if k not in S:
            ax.axis("off")
            continue
        Z = S[k]
        ax.plot(Z.real, -Z.imag, "o-", ms=2.6, lw=1.0, color=c)
        ax.axhline(0, ls="--", lw=0.7, color="0.6")
        ax.set_xlabel(r"Re($Z$) ($\Omega$)")
        ax.set_ylabel(r"$-$Im($Z$) ($\Omega$)")
        ax.set_title(lab, fontsize=8.5, loc="left")
        ax.set_aspect("equal", adjustable="datalim")
    ax = axs[3]
    for k, lab, c in sets:
        if k in S:
            Z = S[k]
            ax.plot(Z.real, -Z.imag, "-", lw=1.5, color=c,
                    label=lab.split(" (")[0])
    ax.axhline(0, ls="--", lw=0.7, color="0.6")
    ax.set_xlabel(r"Re($Z$) ($\Omega$)")
    ax.set_ylabel(r"$-$Im($Z$) ($\Omega$)")
    ax.legend(fontsize=7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("superposition — the full cell is the sum of the two halves",
                 fontsize=8.5, loc="left")
    note = ""
    if chk:
        if chk.get("Z_additive"):
            note = (f"  |  additivity verified: residual "
                    f"{chk.get('Z_resid_pct_max', float('nan')):.2f} % max")
        if chk.get("ce_negative_Re_pts"):
            note += (f"  |  {chk['ce_negative_Re_pts']} CE points with Re(Z)<0 "
                     f"above {chk.get('ce_negative_f_min', float('nan')):.3g} Hz "
                     f"— reference-strip artefact, exclude before fitting")
    fig.suptitle(title + note, y=0.985, fontsize=9.5)
    for a in axs:
        a.grid(alpha=0.15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def fig_potential(frames, t0=None, title="Three-electrode potentials"):
    """Ewe, Ece and Ewe-Ece against time, plus the split of the cell voltage.

    Panel (b) is the one that matters: the full-cell voltage is stacked into the
    cathode-side and anode-side shares, so a rise in cell voltage is immediately
    attributable.  In a two-electrode measurement this decomposition does not
    exist -- the same total could come from either electrode.
    """
    rec = []
    for name, df in frames:
        d = df.copy()
        d = d.loc[:, ~d.columns.duplicated()]
        if "freq/Hz" in d.columns:
            f = pd.to_numeric(d["freq/Hz"], errors="coerce")
            h = d[(f == 0) | f.isna()]
        else:
            h = d                     # no frequency axis: the whole file is hold
        if h.empty:
            continue
        for c in (WE_COLS["E"], CE_COLS["E"], FULL_COLS["E"], "time/s"):
            if c in h.columns:
                h[c] = pd.to_numeric(h[c], errors="coerce")
        if "datetime" in h.columns:
            tt = pd.to_datetime(h["datetime"], errors="coerce")
            th = ((tt - (pd.Timestamp(t0) if t0 is not None else tt.iloc[0]))
                  .dt.total_seconds() / 3600.0).to_numpy(float)
        else:
            ts = h.get("time/s", pd.Series(np.arange(len(h)))).to_numpy(float)
            th = (ts - np.nanmin(ts)) / 3600.0
        rec.append(pd.DataFrame({
            "t_h": th,
            "E_we": h.get(WE_COLS["E"], np.nan),
            "E_ce": h.get(CE_COLS["E"], np.nan),
            "E_full": h.get(FULL_COLS["E"], np.nan)}))
    if not rec:
        return None, None
    D = pd.concat(rec, ignore_index=True).sort_values("t_h")
    D = D[np.isfinite(D.t_h)]
    if D.empty:
        return None, None

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True,
                                  gridspec_kw=dict(hspace=0.14))
    ax.plot(D.t_h, D.E_we, "-", lw=1.2, color=COL_WE, label=r"$E_{we}$ (cathode side)")
    ax.plot(D.t_h, D.E_ce, "-", lw=1.2, color=COL_CE, label=r"$E_{ce}$ (anode side)")
    ax.plot(D.t_h, D.E_full, "-", lw=1.4, color=COL_FULL, label=r"$E_{we}-E_{ce}$ (cell)")
    ax.axhline(0, ls=":", lw=0.8, color="0.6")
    ax.set_ylabel(r"$E$ vs reference (V)")
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("(a)  All three potentials on one axis", loc="left", fontsize=9)

    # split of |cell voltage| into the two electrode shares
    we = np.abs(D.E_we.to_numpy(float))
    ce = np.abs(D.E_ce.to_numpy(float))
    tot = we + ce
    ax2.stackplot(D.t_h, we, ce, colors=[COL_WE, COL_CE], alpha=0.9, lw=0,
                  labels=["cathode-side share", "anode-side share"])
    ax2.plot(D.t_h, np.abs(D.E_full.to_numpy(float)), "-", lw=1.3, color="#111111",
             label=r"$|E_{cell}|$")
    ax2.set_ylabel(r"$|E|$ (V)")
    ax2.set_xlabel("time (h)")
    ax2.legend(fontsize=7, ncol=3, loc="lower left")
    frac = float(np.nanmean(we / tot)) * 100 if np.any(tot > 0) else np.nan
    ax2.set_title(f"(b)  Cell voltage split by electrode — cathode side carries "
                  f"{frac:.0f} % on average", loc="left", fontsize=9)
    for a in (ax, ax2):
        a.grid(alpha=0.15)
    fig.suptitle(title, y=0.965, fontsize=10.5)
    return fig, D


def write_table(path, entries):
    """Per-file summary: R_hf, arc size and potential for each electrode, plus
    the cathode's share of each."""
    L, W = [], 78
    L.append("=" * W)
    L.append("  THREE-ELECTRODE (REFERENCE STRIP) SUMMARY")
    L.append("=" * W)
    L.append("  'cathode side' is everything between the working electrode and the")
    L.append("  reference point inside the membrane -- a cut, not a perfect electrode")
    L.append("  isolation. Report the SHARE as the robust quantity, not either")
    L.append("  absolute value.")
    L.append("")
    L.append(f"  {'file':<26}{'R_hf,we':>9}{'R_hf,ce':>9}{'R_hf,%we':>9}"
             f"{'|E_we|':>8}{'|E_ce|':>8}{'E%we':>7}")
    for e in entries:
        L.append(f"  {e['name'][:25]:<26}{e.get('Rhf_we', np.nan):9.4f}"
                 f"{e.get('Rhf_ce', np.nan):9.4f}{e.get('Rhf_frac_we', np.nan):8.0f}%"
                 f"{e.get('E_we', np.nan):8.3f}{e.get('E_ce', np.nan):8.3f}"
                 f"{e.get('E_frac_we', np.nan):6.0f}%")
    L.append("")
    for e in entries:
        c = e.get("check", {})
        if not c:
            continue
        L.append(f"  {e['name']}")
        if "Z_resid_pct_max" in c:
            L.append(f"     additivity Z_full vs Z_we+Z_ce : max residual "
                     f"{c['Z_resid_pct_max']:.3f} %"
                     + ("  (verified)" if c.get("Z_additive") else
                        "  ** NOT ADDITIVE - the split cannot be trusted **"))
        if c.get("ce_negative_Re_pts"):
            L.append(f"     CE Re(Z) < 0 at {c['ce_negative_Re_pts']} point(s) above "
                     f"{c.get('ce_negative_f_min', float('nan')):.3g} Hz")
            L.append("        -> reference-strip artefact; exclude before DRT/ECM fitting")
    L.append("=" * W)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def analyse(mpt_frames, out_dir, t0=None, image_format="png", image_dpi=200,
            log_fn=print) -> dict:
    """Detect reference-strip data and produce the three-electrode figures."""
    frames = [(n, d) for n, d in (mpt_frames or {}).items() if has_ce_data(d)]
    if not frames:
        return {}
    log_fn(f"   [3E] reference strip detected in {len(frames)} file(s) — "
           f"producing the cathode/anode split")
    figs, entries = {}, []
    best = None
    for name, df in frames:
        S = split_frame(df)
        chk = check_consistency(S)
        e = dict(name=name, check=chk)
        if "Z_we" in S and len(S["Z_we"]):
            e["Rhf_we"] = float(np.real(S["Z_we"])[np.argmax(S["f"])])
            e["Rhf_ce"] = (float(np.real(S["Z_ce"])[np.argmax(S["f"])])
                           if "Z_ce" in S else np.nan)
            tot = e["Rhf_we"] + e["Rhf_ce"]
            e["Rhf_frac_we"] = 100 * e["Rhf_we"] / tot if tot else np.nan
        for tag in ("we", "ce"):
            k = f"E_{tag}"
            if k in S and np.isfinite(S[k]).any():
                e[k] = float(np.nanmedian(S[k]))
        if np.isfinite(e.get("E_we", np.nan)) and np.isfinite(e.get("E_ce", np.nan)):
            tot = abs(e["E_we"]) + abs(e["E_ce"])
            e["E_frac_we"] = 100 * abs(e["E_we"]) / tot if tot else np.nan
        entries.append(e)
        if best is None or len(S.get("f", [])) > len(best[1].get("f", [])):
            best = (name, S, chk)
    if best is not None:
        f = fig_nyquist(best[1], best[2],
                        title=f"Three-electrode Nyquist — {best[0]}")
        if f is not None:
            figs["508_three_electrode_nyquist"] = f
    fp, _ = fig_potential(frames, t0=t0)
    if fp is not None:
        figs["406_three_electrode_potential"] = fp
    for nm, fg in figs.items():
        p = os.path.join(out_dir, f"{nm}.{image_format}")
        try:
            import publication_style as _ps
            _ps.sanitize_unicode_scripts(fg)
        except Exception:
            pass
        fg.savefig(p, dpi=image_dpi, bbox_inches="tight")
        plt.close(fg)
        log_fn(f"   [done] {nm}  ->  {os.path.basename(p)}")
    write_table(os.path.join(out_dir, "508_three_electrode_table.txt"), entries)
    log_fn("   [done] 508_three_electrode_table.txt")
    return figs


# ═════════════════════════════════════════════════════════════════
#  ELECTRODE-RESOLVED SPECTRA FOR THE DRT / OSCILLATION PIPELINE
# ═════════════════════════════════════════════════════════════════
_I_COLS = ("<I>/mA", "I/mA", "control/mA", "<I>/A", "I/A")


def _cycle_current_mA(sub):
    """Median |I| of one cycle, in mA, from whichever current column exists."""
    for c in _I_COLS:
        if c in sub.columns:
            v = pd.to_numeric(sub[c], errors="coerce").abs()
            v = v[np.isfinite(v)]
            if v.size:
                return float(v.median()) * (1000.0 if c.endswith("/A") else 1.0)
    return float("nan")


def electrode_loops(mpt_frames, which="we", f_max_hz=None, f_min_hz=None,
                    drop_negative_re=True, t0_fallback=None,
                    current_mA="hold", current_tol=0.15, log_fn=print):
    """Return per-cycle spectra for ONE electrode, shaped like geis_loops.

    `which` is "we" (cathode side), "ce" (anode side) or "full" (cell). The
    frames come back with the standard EC-Lab column names -- freq/Hz,
    Re(Z)/Ohm, -Im(Z)/Ohm, datetime -- so anything downstream that already
    consumes geis_loops (analyse_loops, the DRT export, edra_oscillation) can be
    pointed at one electrode without modification.

    Cleaning applied, and why each matters for an inversion:
      * points with Re(Z) < 0 are dropped when `drop_negative_re`. On the CE
        this is the reference-strip artefact -- negative real impedance is
        unphysical for a passive element, violates Kramers-Kronig, and a DRT
        asked to fit it will invent structure.
      * `f_max_hz` / `f_min_hz` trim the window. The high end is where the strip
        artefact lives; the low end is worth raising only if the sweep did not
        settle.
    Inductive points (Im > 0) are left alone -- the DRT routines already handle
    them per EIS_DRT_INDUCT.

    Returns (loops, meta) where meta carries datetime and cycle number per loop.
    """
    cols = {"we": WE_COLS, "ce": CE_COLS, "full": FULL_COLS}[which]
    loops, meta = [], []
    n_neg = n_trim = 0
    for name, df in (mpt_frames or {}).items():
        if not has_ce_data(df) or cols["re"] not in df.columns:
            continue
        d = df.loc[:, ~df.columns.duplicated()].copy()
        for c in (cols["re"], cols["im"], "freq/Hz", "cycle number"):
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce")
        if "freq/Hz" not in d.columns:
            continue
        sweep = d[d["freq/Hz"] > 0]
        if sweep.empty:
            continue
        cyc = (sweep["cycle number"] if "cycle number" in sweep.columns
               else pd.Series(1, index=sweep.index))
        for cv in sorted(pd.unique(cyc.dropna())):
            s = sweep[cyc == cv]
            re_, im_ = s[cols["re"]].to_numpy(float), s[cols["im"]].to_numpy(float)
            f = s["freq/Hz"].to_numpy(float)
            keep = np.isfinite(f) & np.isfinite(re_) & np.isfinite(im_)
            if drop_negative_re:
                bad = keep & (re_ < 0)
                n_neg += int(bad.sum())
                keep &= ~(re_ < 0)
            if f_max_hz:
                n_trim += int((keep & (f > f_max_hz)).sum())
                keep &= f <= f_max_hz
            if f_min_hz:
                n_trim += int((keep & (f < f_min_hz)).sum())
                keep &= f >= f_min_hz
            if keep.sum() < 15:
                continue
            g = pd.DataFrame({"freq/Hz": f[keep], "Re(Z)/Ohm": re_[keep],
                              "-Im(Z)/Ohm": im_[keep],
                              "Im(Z)/Ohm": -im_[keep]})
            if "datetime" in s.columns:
                g["datetime"] = pd.to_datetime(
                    s["datetime"], errors="coerce").to_numpy()[keep]
            elif "time/s" in s.columns:
                # ca.mpt_load normally attaches an absolute datetime; a plainer
                # loader may not.  Downstream (analyse_loops, the oscillation
                # module) needs one, so synthesise it from the technique clock
                # relative to `t0_fallback` rather than failing.
                ts = pd.to_numeric(s["time/s"], errors="coerce").to_numpy(float)[keep]
                base = pd.Timestamp(t0_fallback) if t0_fallback is not None \
                    else pd.Timestamp("1970-01-01")
                g["datetime"] = base + pd.to_timedelta(
                    np.nan_to_num(ts, nan=0.0), unit="s")
            loops.append(g)
            meta.append(dict(file=name, cycle=int(cv), n_points=int(keep.sum()),
                             I_mA=_cycle_current_mA(s),
                             datetime=(g["datetime"].iloc[0]
                                       if "datetime" in g.columns else pd.NaT)))
    # ---- keep ONE operating current -----------------------------------------
    # A reference-strip run writes CE columns for every technique, so this
    # function otherwise pools the PEIS at OCV, each rung of the current ramp,
    # and the extended hold into one list.  Those are different operating
    # points, not a time series: a near-OCV spectrum can be a hundred times
    # larger than a hold spectrum, which then sets the colour scale of every map
    # and makes the hold render flat.  Worse, an oscillation analysis run over
    # the pooled set is comparing currents, not tracking time.
    #   "hold"  -> the current with the MOST cycles (the extended hold)
    #   "max"   -> the highest current
    #   number  -> that current, within current_tol (fractional)
    #   None    -> no filtering (the old behaviour)
    M = pd.DataFrame(meta)
    if loops and current_mA is not None and "I_mA" in M.columns \
            and np.isfinite(M["I_mA"]).any():
        cur = M["I_mA"].to_numpy(float)
        grp = np.round(cur, 0)
        if isinstance(current_mA, str) and current_mA.lower() == "hold":
            vals, counts = np.unique(grp[np.isfinite(grp)], return_counts=True)
            target = float(vals[int(np.argmax(counts))])
        elif isinstance(current_mA, str) and current_mA.lower() == "max":
            target = float(np.nanmax(cur))
        else:
            target = float(current_mA)
        sel = np.isfinite(cur) & (np.abs(cur - target) <= current_tol * max(abs(target), 1e-9))
        if sel.sum() >= 3 and sel.sum() < len(loops):
            dropped = sorted({round(x) for x in cur[~sel] if np.isfinite(x)})
            log_fn(f"   [3E] {which.upper()}: keeping the {int(sel.sum())} cycle(s) at "
                   f"|I| ~ {target:.0f} mA; dropped {int((~sel).sum())} at "
                   f"{dropped} mA (different operating points, not a time series)")
            loops = [g for g, k in zip(loops, sel) if k]
            M = M.loc[sel].reset_index(drop=True)
        elif sel.sum() < 3:
            log_fn(f"   [3E] {which.upper()}: current filter would leave "
                   f"{int(sel.sum())} cycle(s) — keeping all")
    meta = M
    if loops:
        msg = (f"   [3E] {which.upper()} spectra extracted: {len(loops)} cycle(s)")
        if n_neg:
            msg += f", {n_neg} negative-Re point(s) removed"
        if n_trim:
            msg += f", {n_trim} point(s) outside the frequency window"
        log_fn(msg)
    return loops, meta


def quality_report(loops, label="", log_fn=print) -> dict:
    """Fit each spectrum and report whether it is fit to invert.

    The number that decides publishability is not the fit residual but the
    OUT-OF-BAND fraction: how much of R_pol the inversion placed at time
    constants outside the measured window, where no data can contradict it. A
    spectrum whose arc has not closed inside the window will fit beautifully and
    still be meaningless.
    """
    try:
        import edra_eis_drt as _drt
    except Exception as ex:
        log_fn(f"   [3E] quality report needs edra_eis_drt: {ex}")
        return {}
    rows = []
    for g in loops:
        f = g["freq/Hz"].to_numpy(float)
        Z = g["Re(Z)/Ohm"].to_numpy(float) - 1j * g["-Im(Z)/Ohm"].to_numpy(float)
        r = _drt.compute_drt(f, Z)                 # the DRT code of the run
        if r is None:
            continue
        gg, lnt, fi = r["gamma"], np.log(r["tau"]), r["f"]
        lo, hi = r.get("f_meas", (np.nan, np.nan))
        inb = (fi >= lo) & (fi <= hi)
        tot = abs(np.trapezoid(gg, lnt))
        rows.append(dict(rmsd_pct=100 * r["rmsd"], R_inf=r["R_inf"],
                         R_pol=r["R_pol"],
                         oob_pct=(100 * (1 - abs(np.trapezoid(gg[inb], lnt[inb])) / tot)
                                  if tot else np.nan)))
    if not rows:
        return {}
    D = pd.DataFrame(rows)
    out = dict(n=len(D), rmsd_median=float(D.rmsd_pct.median()),
               rmsd_max=float(D.rmsd_pct.max()),
               R_inf_median=float(D.R_inf.median()),
               R_pol_median=float(D.R_pol.median()),
               oob_median=float(D.oob_pct.median()),
               frac_oob_gt30=float((D.oob_pct > 30).mean()))
    verdict = ("OK" if out["oob_median"] < 10 and out["rmsd_median"] < 3 else
               "MARGINAL" if out["oob_median"] < 25 else "NOT PUBLISHABLE")
    out["verdict"] = verdict
    log_fn(f"   [3E] {label or 'spectra'}: n={out['n']}, fit {out['rmsd_median']:.2f} % "
           f"(max {out['rmsd_max']:.2f}), out-of-band {out['oob_median']:.1f} % "
           f"({100 * out['frac_oob_gt30']:.0f} % of cycles >30 %) -> {verdict}")
    if verdict != "OK":
        log_fn("        out-of-band means the arc has not closed inside the measured")
        log_fn("        window: extend the LOW-frequency limit (~0.01 Hz) before using")
        log_fn("        these for band analysis"
               + ("." if _drt.solver() == "pydrttools" else " (and set EIS_DRT_EXTEND_DECADES = 0)."))
    return out



def _select_fig_loops(n, spec):
    """Which loops get a figure-651 panel.

    Accepts "all", "none"/"off", "first", "last", "representative"
    (first/middle/last), an int (that many, evenly spaced), or an explicit list
    of 1-based loop numbers.  Default is a cap rather than "all" because one
    figure per loop per electrode multiplies fast: a 148-cycle hold across three
    electrodes is ~450 files.
    """
    if n <= 0:
        return []
    if spec is None:
        spec = 6
    if isinstance(spec, bool):          # a bare off / on of a settings file, as YAML reads it
        spec = "representative" if spec else "off"
    if isinstance(spec, (list, tuple, set)):
        return sorted({int(i) - 1 for i in spec if 1 <= int(i) <= n})
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        k = int(spec)
        if k <= 0:
            return []
        if k >= n:
            return list(range(n))
        return sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})
    t = str(spec).strip().lower()
    if t in ("none", "off", ""):
        return []
    if t == "all":
        return list(range(n))
    if t == "first":
        return [0]
    if t == "last":
        return [n - 1]
    if t in ("representative", "rep"):
        return sorted({0, n // 2, n - 1})
    return sorted({0, n // 2, n - 1})


def run_electrode_drt(mpt_frames, out_dir, fe=None, t0=None, geis_df=None,
                      which=("we", "ce"), f_max_hz=None, f_min_hz=None,
                      acfg=None, image_format="png", image_dpi=200,
                      spectrum_figures=6, current_mA="hold", log_fn=print) -> dict:
    """Run the DRT + oscillation analysis separately for each electrode.

    This is what turns "the cell oscillates" into "the CATHODE SIDE oscillates".
    Outputs land in a per-electrode sub-folder so the electrode-resolved figures
    cannot be confused with the whole-cell ones, which share figure numbers.

    Each electrode is quality-gated first: a spectrum whose arc has not closed
    inside the measured window produces band resistances that are mostly
    extrapolation, so the gate reports a verdict and the caller can see it
    rather than discovering it in a figure.
    """
    results = {}
    for w in which:
        loops, meta = electrode_loops(mpt_frames, which=w, f_max_hz=f_max_hz,
                                      f_min_hz=f_min_hz, t0_fallback=t0,
                                      current_mA=current_mA, log_fn=log_fn)
        if len(loops) < 3:
            continue
        q = quality_report(loops, label=f"{w.upper()} spectra", log_fn=log_fn)
        sub = os.path.join(out_dir, f"electrode_{w}")
        os.makedirs(sub, exist_ok=True)
        results[w] = dict(n_loops=len(loops), quality=q, out_dir=sub, meta=meta)
        try:
            import edra_eis_drt as _drt
            dts = (meta["datetime"] if "datetime" in meta.columns
                   else pd.Series([pd.NaT] * len(loops)))
            mini = {"geis_loops": loops, "geis_df": pd.DataFrame({"datetime": dts})}
            df_ecm, drt_list, _, _ = _drt.analyse_loops(mini, acfg)
            if df_ecm is None or getattr(df_ecm, "empty", True):
                continue
            mini["eis_drt_df"], mini["eis_drt_list"] = df_ecm, drt_list
            for p in _drt.write_drt_spectra(
                    mini, acfg, os.path.join(sub, f"603_DRT_spectra_{w}.txt")):
                if p:
                    log_fn(f"   [done] {w.upper()} DRT spectra -> {os.path.basename(p)}")
            # Per-loop DRT/ECM figures (the 60 series) for THIS electrode.
            # Built by calling _fig_loop directly on the results already
            # computed above: make_drt_figures would re-run analyse_loops (a
            # second full inversion of every spectrum) AND draw one figure per
            # loop, which on a 148-cycle hold across three electrodes is ~450
            # figures and many minutes.  Selection is capped by
            # THREE_ELECTRODE_SPECTRUM_FIGURES.
            sel = _select_fig_loops(len(drt_list), spectrum_figures)
            n_made, skipped = 0, []
            for idx in sel:
                # Skips are reported, not silent: otherwise the count in the log
                # quietly disagrees with what was asked for and looks like a bug.
                if idx >= len(loops) or drt_list[idx] is None:
                    skipped.append(idx + 1)
                    continue
                rows_i = df_ecm.loc[df_ecm["loop"] == idx + 1]
                if rows_i.empty:
                    skipped.append(idx + 1)
                    continue
                try:
                    fg = _drt._fig_loop(rows_i.iloc[0], loops[idx], drt_list[idx])
                except Exception as ex:
                    log_fn(f"   [3E] {w.upper()} figure 651 loop {idx + 1} failed: {ex}")
                    continue
                if fg is None:
                    continue
                fp = os.path.join(sub, f"651_EIS_DRT_{w}_loop{idx + 1:02d}.{image_format}")
                try:
                    import publication_style as _ps
                    _ps.sanitize_unicode_scripts(fg)
                except Exception:
                    pass
                fg.savefig(fp, dpi=image_dpi, bbox_inches="tight")
                plt.close(fg)
                n_made += 1
            if n_made:
                msg = (f"   [done] {w.upper()} figure 651: {n_made} of "
                       f"{len(sel)} requested loop(s) -> electrode_{w}/")
                if skipped:
                    msg += (f"  (loop(s) {skipped} had no usable DRT fit)")
                log_fn(msg)
            try:
                _drt.write_drt_table(
                    mini, acfg, os.path.join(sub, f"604_DRT_ECM_table_{w}.txt"))
            except Exception as ex:
                log_fn(f"   [3E] {w.upper()} DRT/ECM table failed: {ex}")
            if fe is not None and not getattr(fe, "empty", True):
                import edra_oscillation as _osc
                _osc.analyse({"fe_cp": fe, "geis_df": geis_df}, acfg, sub,
                             drt_list=drt_list, drt_df=df_ecm, t0=t0,
                             image_format=image_format, image_dpi=image_dpi,
                             log_fn=log_fn)
            results[w]["ok"] = True
        except Exception as ex:
            log_fn(f"   [3E] {w.upper()} DRT/oscillation analysis failed: {ex}")
    if len(results) > 1:
        _compare_electrodes(results, out_dir, log_fn)
    return results


def _compare_electrodes(results, out_dir, log_fn=print):
    """One line per electrode so the split is visible without opening figures."""
    L = ["=" * 78, "  ELECTRODE-RESOLVED DRT — QUALITY AND SPLIT", "=" * 78,
         "  R_pol share tells you which electrode dominates the polarisation.",
         "  A verdict other than OK means the band resistances for that electrode",
         "  are substantially extrapolation and must not be published as such.",
         ""]
    L.append(f"  {'electrode':<12}{'cycles':>8}{'fit %':>8}{'oob %':>8}"
             f"{'R_inf':>9}{'R_pol':>9}  verdict")
    tot = sum(r["quality"].get("R_pol_median", 0) for r in results.values()
              if r.get("quality"))
    for w, r in results.items():
        q = r.get("quality") or {}
        L.append(f"  {w.upper():<12}{r['n_loops']:8d}{q.get('rmsd_median', float('nan')):8.2f}"
                 f"{q.get('oob_median', float('nan')):8.1f}"
                 f"{q.get('R_inf_median', float('nan')):9.4f}"
                 f"{q.get('R_pol_median', float('nan')):9.4f}  {q.get('verdict', '--')}")
    if tot:
        for w, r in results.items():
            q = r.get("quality") or {}
            if q.get("R_pol_median"):
                L.append(f"  {w.upper()} share of R_pol: "
                         f"{100 * q['R_pol_median'] / tot:.0f} %")
    L.append("")
    L.append("  NOTE: R_pol from two separately regularised DRTs does NOT sum to the")
    L.append("  full-cell R_pol (a regularised inversion is not additive). Use the RAW")
    L.append("  impedance additivity in 508_three_electrode_table.txt as the check.")
    L.append("=" * 78)
    p = os.path.join(out_dir, "606_electrode_DRT_comparison.txt")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log_fn(f"   [done] {os.path.basename(p)}")
