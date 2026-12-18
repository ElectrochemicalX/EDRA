"""
edra_electrode_export.py
=======================
Add-on module: electrode-resolved exports, Re/Im-resolved DRT, the tables of
the circuit fits, and the three-electrode panel set.

WHY THIS IS A NEW FILE RATHER THAN AN EDIT
------------------------------------------
Everything here is additive.  It consumes what the existing pipeline already
produces (loaded .mpt frames, geis_loops, the DRT module's ECM table when it
exists) and writes new files alongside them.  Nothing in edra_analysis.py or
edra_eis_drt.py is modified, so the validated engine keeps its behaviour and
this module can be deleted without consequence.

It is also deliberately STANDALONE: the DRT inversion and the ECM fit are
implemented here rather than imported, so the module runs even when
edra_eis_drt.py / pyDRTtools are unavailable.  Where the existing modules ARE
importable they are preferred, so numbers stay consistent with the rest of the
pipeline; the fallback is announced in the log and recorded in every exported
file's header so a figure can never silently come from a different solver than
the one you think produced it.

WHAT IT PRODUCES
----------------
  (1) 452_raw_VI_*.csv                 raw voltage vs current, per file and pooled
      452_raw_VI_polarisation.csv      one row per GEIS cycle (median E, I, j)
      452_raw_VI.<fmt>                 E-t / I-t / polarisation curve figure

  (2) 907_DRT_<part>_spectra_long.csv  DRT from Re-only / Im-only / Combined data
      907_DRT_<part>_map.csv           gamma on a common grid, one row per cycle
      907_DRT_map_re_im.<fmt>          the three maps side by side (time x tau)
      907_DRT_re_im_comparison.<fmt>   R_pol and peak positions, Re vs Im vs both

  (3) 453_electrode_<w>_EIS.csv        f, Re(Z), -Im(Z) per cycle, per electrode
      453_electrode_<w>_VI.csv         hold voltage and current, per electrode
      453_electrode_summary.txt        what was available and what was not

  (4) 601_ECM_fit_sourcedata.csv       measured and fitted impedance of selected spectra
      601_ECM_fit_table.txt            their fitted parameters

  (5) 507_three_electrode_panels.<fmt> anode | cathode | cell | resistance bars
      507_three_electrode_sourcedata.csv   every series and bar value plotted

A NOTE ON WHAT TWO-ELECTRODE DATA CAN AND CANNOT GIVE
-----------------------------------------------------
Items (3) and (5) are electrode-resolved.  With a two-electrode measurement
EC-Lab writes no Re(Zce)/<Ece> columns at all, so the cathode and anode halves
DO NOT EXIST in the file and cannot be recovered by any amount of processing.
This module does not fabricate them: it emits the cell ("full") channel, marks
the WE and CE channels as unavailable in 453_electrode_summary.txt, and draws
the panel figure with the missing half-cell panels left explicitly empty rather
than filled with the cell spectrum under an electrode label.  Re-run with the
reference strip wired and the same code fills them in.
"""
from __future__ import annotations

import os
import re as _re
import glob
import warnings
from datetime import datetime, timedelta
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import diagnostics
import fit_cache


# ═════════════════════════════════════════════════════════════════
#  0.  SETTINGS ACCESS
# ═════════════════════════════════════════════════════════════════
def _cfg(name: str, default):
    """Read a key from settings.py, falling back to `default`.

    Every new knob this module introduces is read this way, so an un-updated
    settings.py cannot break the run -- it just gets the defaults.
    """
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


# Column names.  WE = working electrode (cathode side), CE = counter electrode
# (anode side), FULL = whole cell.  Kept identical to edra_three_electrode.py so
# the two modules cannot drift apart.
WE_COLS = dict(re="Re(Z)/Ohm", im="-Im(Z)/Ohm", E="<Ewe>/V", I="<I>/mA")
CE_COLS = dict(re="Re(Zce)/Ohm", im="-Im(Zce)/Ohm", E="<Ece>/V", I="<I>/mA")
FULL_COLS = dict(re="Re(Zwe-ce)/Ohm", im="-Im(Zwe-ce)/Ohm", E="<Ewe-Ece>/V",
                 I="<I>/mA")
ELECTRODES = dict(we=WE_COLS, ce=CE_COLS, full=FULL_COLS)

ELECTRODE_LABEL = dict(we="working electrode (cathode side)",
                       ce="counter electrode (anode side)",
                       full="full cell")

# Figure colours, chosen to match the reference figures supplied.
COL_DATA = "#7F7F7F"      # grey filled circles -- measured points
COL_FIT = "#2C7C8C"       # teal line          -- the fit
COL_ARC = ["#3CA53C", "#E8863A", "#4FB3D9", "#E8626B", "#9B7BC6"]
COL_WE = "#0F6B6B"
COL_CE = "#C2401C"
COL_FULL = "#4A2E70"

_I_COLS = ("<I>/mA", "I/mA", "control/mA", "<I>/A", "I/A")
_E_COLS = ("<Ewe>/V", "Ewe/V", "<Ewe-Ece>/V")


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _first_col(df, names):
    for c in names:
        if c in df.columns:
            return c
    return None


def _current_mA(df) -> np.ndarray:
    """Current in mA from whichever column exists, sign preserved."""
    c = _first_col(df, _I_COLS)
    if c is None:
        return np.full(len(df), np.nan)
    v = _num(df[c]).to_numpy(float)
    return v * (1000.0 if c.endswith("/A") else 1.0)


def _split_sweep_hold(df):
    """Separate the EIS sweep (freq > 0) from the constant-current hold
    (freq == 0).  EC-Lab writes both into one GEIS file."""
    d = df.loc[:, ~df.columns.duplicated()].copy()
    if "freq/Hz" not in d.columns:
        return d.iloc[0:0].copy(), d
    f = _num(d["freq/Hz"])
    return d[f > 0].copy(), d[(f == 0) | f.isna()].copy()


def _elapsed_h(d, t0=None):
    """Elapsed hours, from absolute datetime when present and the technique
    clock otherwise.  Never raises: a figure with a wrong x-axis is worse than
    one that says the axis is relative."""
    if "datetime" in d.columns:
        tt = pd.to_datetime(d["datetime"], errors="coerce")
        base = pd.Timestamp(t0) if t0 is not None else tt.min()
        return ((tt - base).dt.total_seconds() / 3600.0).to_numpy(float)
    ts = _num(d.get("time/s", pd.Series(np.arange(len(d)), index=d.index)))
    ts = ts.to_numpy(float)
    return (ts - np.nanmin(ts)) / 3600.0 if ts.size else ts


# ═════════════════════════════════════════════════════════════════
#  0b.  STANDALONE .mpt LOADER (used only when run directly)
# ═════════════════════════════════════════════════════════════════
def load_mpt_frames(mpt_files: Sequence[str], log_fn=print) -> tuple[dict, object]:
    """Load .mpt files into {basename: DataFrame}, preferring edra_analysis.

    Falls back to a local reader with the same semantics (header-line count
    from the header, absolute datetime from the acquisition start) so this
    module can be run on its own.
    """
    try:
        import edra_analysis as ca
        loader, starter = ca.mpt_load, ca.mpt_start_time
    except Exception:
        loader = starter = None

    def _local_start(path):
        with open(path, "r", encoding="latin1") as fh:
            for line in fh:
                if line.startswith("Acquisition started on"):
                    ts = line.split(":", 1)[1].strip()
                    return datetime.strptime(ts[:19], "%m/%d/%Y %H:%M:%S")
        return datetime(2000, 1, 1)

    def _local_load(path, t0):
        with open(path, "r", encoding="latin1") as fh:
            lines = fh.readlines()
        nb = int(next(l for l in lines
                      if l.startswith("Nb header lines")).split(":")[1])
        df = pd.read_csv(path, sep="\t", skiprows=nb - 1, encoding="latin1",
                         low_memory=False)
        if "time/s" in df.columns:
            df["datetime"] = pd.to_datetime(
                [t0 + timedelta(seconds=float(s)) for s in df["time/s"]])
        return df

    if loader is None:
        loader, starter = _local_load, _local_start

    frames, t0 = {}, None
    for p in sorted(mpt_files):
        try:
            s = starter(p)
            t0 = s if t0 is None else min(t0, s)
        except Exception:
            s = datetime(2000, 1, 1)
        try:
            frames[os.path.basename(p)] = loader(p, s)
        except Exception as ex:
            log_fn(f"   [warn] could not read {os.path.basename(p)}: {ex}")
    return frames, t0


def _stamp(extra: str = "") -> list[str]:
    """Provenance header written into every CSV this module exports."""
    L = [f"# written by edra_electrode_export.py on "
         f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"]
    if extra:
        L += [f"# {x}" for x in extra.splitlines()]
    return L


def _write_csv(df: pd.DataFrame, path: str, note: str = "", log_fn=print):
    """CSV with a commented provenance header, so an exported table always
    carries the assumptions it was made under."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(_stamp(note)) + "\n")
        df.to_csv(fh, index=False, lineterminator="\n")
    log_fn(f"   [done] {os.path.basename(path)}  ({len(df)} row(s))")
    return path


def _save_fig(fig, name, out_dir, image_format="png", image_dpi=300,
              log_fn=print):
    if fig is None:
        return None
    try:
        import publication_style as _ps
        _ps.sanitize_unicode_scripts(fig)
    except Exception:
        pass
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{name}.{image_format}")
    fig.savefig(p, dpi=image_dpi, bbox_inches="tight")
    plt.close(fig)
    log_fn(f"   [done] {os.path.basename(p)}")
    return p


# ═════════════════════════════════════════════════════════════════
#  1.  RAW VOLTAGE vs CURRENT
# ═════════════════════════════════════════════════════════════════
def export_raw_vi(frames: dict, out_dir: str, t0=None, area_cm2: float = 5.0,
                  image_format="png", image_dpi=300, log_fn=print) -> dict:
    """Export the raw voltage and current, unprocessed and unaveraged.

    THREE products, because "voltage vs current" means different things at
    different points in a galvanostatic experiment and conflating them is how
    a polarisation curve ends up containing EIS perturbation points:

      * 452_raw_VI_hold.csv      every recorded point of the constant-current
                                HOLD segments (freq == 0).  This is the raw
                                chronopotentiometry: what the cell actually did.
      * 452_raw_VI_sweep.csv     the points recorded DURING the EIS sweeps.
                                Kept separate because the current here is the
                                DC level plus the AC perturbation, so these
                                must not be pooled into a polarisation curve.
      * 452_raw_VI_polarisation.csv   one row per GEIS cycle: the median hold
                                current and potential.  This is the E-j pair
                                that belongs on a polarisation plot.

    Sign convention is left exactly as EC-Lab wrote it (cathodic current
    negative); |j| is added as a separate column rather than silently
    rectifying the raw columns.
    """
    hold_rows, sweep_rows, pol_rows = [], [], []
    for name, df in (frames or {}).items():
        sweep, hold = _split_sweep_hold(df)
        for tag, d, sink in (("hold", hold, hold_rows), ("sweep", sweep, sweep_rows)):
            if d is None or d.empty:
                continue
            E = _num(d.get(_first_col(d, _E_COLS), pd.Series(np.nan, index=d.index)))
            I = _current_mA(d)
            cyc = (_num(d["cycle number"]).to_numpy(float)
                   if "cycle number" in d.columns else np.full(len(d), np.nan))
            rec = pd.DataFrame({
                "file": name,
                "segment": tag,
                "cycle": cyc,
                "time_s": _num(d.get("time/s", pd.Series(np.nan, index=d.index))),
                "elapsed_h": _elapsed_h(d, t0),
                "E_V": E.to_numpy(float),
                "I_mA": I,
                "j_mA_cm2": I / float(area_cm2),
            })
            if "freq/Hz" in d.columns:
                rec["freq_Hz"] = _num(d["freq/Hz"]).to_numpy(float)
            sink.append(rec)

        # ---- one polarisation point per cycle, from the HOLD only ----------
        if hold is not None and not hold.empty:
            E = _num(hold.get(_first_col(hold, _E_COLS),
                              pd.Series(np.nan, index=hold.index))).to_numpy(float)
            I = _current_mA(hold)
            eh = _elapsed_h(hold, t0)
            cyc = (_num(hold["cycle number"]).to_numpy(float)
                   if "cycle number" in hold.columns
                   else np.ones(len(hold), float))
            for cv in np.unique(cyc[np.isfinite(cyc)]):
                m = cyc == cv
                if m.sum() < 1:
                    continue
                pol_rows.append(dict(
                    file=name, cycle=int(cv), n_points=int(m.sum()),
                    elapsed_h=float(np.nanmedian(eh[m])),
                    E_V_median=float(np.nanmedian(E[m])),
                    E_V_std=float(np.nanstd(E[m])),
                    E_V_first=float(E[m][0]) if m.sum() else np.nan,
                    E_V_last=float(E[m][-1]) if m.sum() else np.nan,
                    I_mA_median=float(np.nanmedian(I[m])),
                    j_mA_cm2=float(np.nanmedian(I[m]) / area_cm2)))

    note = (f"raw voltage and current as recorded by EC-Lab (sign preserved)\n"
            f"electrode area = {area_cm2} cm2; j = I / area\n"
            f"'hold' = freq==0 (constant-current); 'sweep' = points during the "
            f"EIS perturbation -- do NOT pool the two into a polarisation curve")
    out = {}
    if hold_rows:
        H = pd.concat(hold_rows, ignore_index=True)
        out["hold"] = _write_csv(H, os.path.join(out_dir, "452_raw_VI_hold.csv"),
                                 note, log_fn)
    if sweep_rows:
        Sw = pd.concat(sweep_rows, ignore_index=True)
        out["sweep"] = _write_csv(Sw, os.path.join(out_dir, "452_raw_VI_sweep.csv"),
                                  note, log_fn)
    P = pd.DataFrame(pol_rows)
    if not P.empty:
        P = P.sort_values(["elapsed_h", "cycle"]).reset_index(drop=True)
        out["polarisation"] = _write_csv(
            P, os.path.join(out_dir, "452_raw_VI_polarisation.csv"), note, log_fn)

    Hcat = pd.concat(hold_rows, ignore_index=True) if hold_rows else None
    fig = _fig_raw_vi(Hcat, P, area_cm2)
    out["figure"] = _save_fig(fig, "452_raw_VI", out_dir, image_format,
                              image_dpi, log_fn)
    out["text"] = write_raw_vi_text(
        Hcat, P, os.path.join(out_dir, "452_raw_VI_table.txt"), area_cm2, log_fn)

    # The trace itself, plain text, ready to plot.
    seg = str(_cfg("EXPORT_VI_TEXT_SEGMENT", "hold")).lower()
    mx = _cfg("EXPORT_VI_TEXT_MAX_ROWS", None)
    both = None
    if seg == "both" and hold_rows and sweep_rows:
        both = pd.concat([Hcat, pd.concat(sweep_rows, ignore_index=True)],
                         ignore_index=True)
    src = both if both is not None else (
        pd.concat(sweep_rows, ignore_index=True) if seg == "sweep" and sweep_rows
        else Hcat)
    out["timeseries_text"] = write_vi_timeseries_text(
        src, os.path.join(out_dir, "452_raw_VI_timeseries.txt"),
        area_cm2, segment=seg, max_rows=mx,
        per_file=bool(_cfg("EXPORT_VI_TEXT_PER_FILE", True)), log_fn=log_fn)
    return out


def _fig_raw_vi(H, P, area_cm2):
    """E-t, I-t and the polarisation curve built from the per-cycle medians."""
    if (H is None or H.empty) and (P is None or P.empty):
        return None
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.9))
    axE, axI, axP = axs
    if H is not None and not H.empty:
        for name, g in H.groupby("file"):
            g = g.sort_values("elapsed_h")
            axE.plot(g.elapsed_h, g.E_V, "-", lw=0.9, label=str(name)[:22])
            axI.plot(g.elapsed_h, g.j_mA_cm2, "-", lw=0.9)
        axE.set_xlabel("elapsed time (h)")
        axE.set_ylabel(r"$E_{cell}$ (V)")
        axE.set_title("(a)  raw potential (hold segments)", loc="left", fontsize=9)
        axE.legend(fontsize=6.5, ncol=1)
        axI.set_xlabel("elapsed time (h)")
        axI.set_ylabel(r"$j$ (mA cm$^{-2}$)")
        axI.set_title("(b)  raw current density", loc="left", fontsize=9)
    if P is not None and not P.empty:
        axP.plot(np.abs(P.j_mA_cm2), np.abs(P.E_V_median), "o", ms=5,
                 color=COL_FIT, mec="0.25", mew=0.6)
        axP.set_xlabel(r"$|j|$ (mA cm$^{-2}$)")
        axP.set_ylabel(r"$|E_{cell}|$ (V)")
        axP.set_title("(c)  polarisation (median per GEIS cycle)", loc="left",
                      fontsize=9)
    for a in axs:
        a.grid(alpha=0.18)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════
#  2.  DRT — COMPUTED SEPARATELY FROM THE REAL AND IMAGINARY PARTS
# ═════════════════════════════════════════════════════════════════
#  Model
#  -----
#      Z(w) = R_inf + jwL + INT gamma(ln tau) / (1 + jw tau) d ln tau
#
#  so the real and imaginary parts carry the SAME gamma through different
#  kernels:
#
#      Re Z(w) = R_inf + INT gamma /(1 + (w tau)^2)          d ln tau
#     -Im Z(w) = -wL   + INT gamma * w tau /(1 + (w tau)^2)  d ln tau
#
#  Inverting each separately is a genuine consistency test, not a cosmetic
#  variation: the two kernels weight the tau axis differently, so agreement
#  between the Re-only and Im-only gamma is evidence the spectrum is
#  Kramers-Kronig consistent and the regularisation is not inventing structure,
#  while disagreement localises WHERE in tau the spectrum is untrustworthy.
#
#  TWO STRUCTURAL FACTS THAT MUST BE REPORTED WITH THESE RESULTS
#  ------------------------------------------------------------
#    * The imaginary part contains NO information about R_inf -- it drops out
#      of -Im Z entirely.  The Im-only inversion therefore cannot return an
#      R_inf, and this module reports NaN for it rather than quietly
#      substituting the high-frequency intercept.
#    * The real part is almost blind to the series inductance L (it enters only
#      through second-order effects), so the Re-only inversion does not fit L.
#  Any comparison of R_pol across the three variants must be read with that in
#  mind: R_pol itself IS comparable (it is the integral of gamma), R_inf is not.
DRT_PARTS = ("combined", "re", "im")


def _drt_matrices(f, tau):
    """Trapezoid-weighted design matrices on the ln(tau) grid.

    Returns (A_re, A_im, w) where A_re @ gamma gives the polarisation part of
    Re(Z) and A_im @ gamma gives -Im(Z), both excluding R_inf and L.
    """
    f = np.asarray(f, float)
    tau = np.asarray(tau, float)
    w = 2.0 * np.pi * f[:, None]
    wt = w * tau[None, :]
    denom = 1.0 + wt ** 2
    lnt = np.log(tau)
    # trapezoid weights in ln tau
    dl = np.gradient(lnt)
    A_re = (1.0 / denom) * dl[None, :]
    A_im = (wt / denom) * dl[None, :]
    return A_re, A_im, dl


def _deriv_matrix(n, order=1):
    """First- or second-difference operator used as the Tikhonov penalty."""
    if n < 3:
        return np.zeros((1, n))
    if int(order) == 2:
        D = np.zeros((n - 2, n))
        for i in range(n - 2):
            D[i, i], D[i, i + 1], D[i, i + 2] = 1.0, -2.0, 1.0
        return D
    D = np.zeros((n - 1, n))
    for i in range(n - 1):
        D[i, i], D[i, i + 1] = -1.0, 1.0
    return D


def drt_code() -> str:
    """The DRT code of this run ("pydrttools" or "builtin"): the one answer of
    edra_eis_drt.solver(), so the export never uses a different code from the
    results."""
    try:
        import edra_eis_drt as _d
        return _d.solver()
    except Exception:
        return "builtin"


def drt_method_lines(lam, per_decade, extend_decades, deriv_order) -> list:
    """How the DRT of the export was made, for the headers of its files."""
    if drt_code() == "pydrttools":
        import edra_eis_drt as _d
        return [f"DRT by pyDRTtools ({_cfg('EIS_DRT_PYDRT_RBF', 'Gaussian')} RBF), {_d._lambda_text()}, "
                f"selected for each spectrum and each part",
                f"derivative order = {deriv_order};  inductance treatment: "
                f"{_cfg('EIS_DRT_PYDRT_INDUCT', 'discard')}"]
    return [f"DRT by non-negative Tikhonov inversion (built-in solver)",
            f"lambda = {lam};  points/decade = {per_decade};  grid extension = {extend_decades} decade(s);  "
            f"derivative order = {deriv_order}"]


def compute_drt(f, Z, part="combined", lam=None, per_decade=None,
                extend_decades=None, deriv_order=None, fit_L=True,
                peak_prominence=None, exclude_inductive=True):
    """Re-only / Im-only / combined DRT of one spectrum, made with the DRT code
    of the run (drt_code()): pyDRTtools inverting that part of the data, or
    the built-in Tikhonov variant below. Both return the same dict.

    Two facts that must travel with the results, whichever code made them:
      * -Im(Z) contains no information about R_inf, so the Im-only inversion
        cannot return one.  R_inf is NaN there BY CONSTRUCTION.
      * R_pol, the integral of gamma, IS comparable across the three parts.
    """
    if drt_code() == "pydrttools":
        return _compute_drt_pydrt(f, Z, part, peak_prominence, exclude_inductive, deriv_order)
    return _compute_drt_tikhonov(f, Z, part=part, lam=lam, per_decade=per_decade,
                                 extend_decades=extend_decades, deriv_order=deriv_order, fit_L=fit_L,
                                 peak_prominence=peak_prominence, exclude_inductive=exclude_inductive)


def _compute_drt_pydrt(f, Z, part, peak_prominence, exclude_inductive, deriv_order):
    """pyDRTtools on the chosen part of the data, with the options of the
    results (lambda selection, basis, inductance treatment)."""
    import edra_pydrt
    if peak_prominence is None:
        peak_prominence = _cfg("EIS_DRT_PEAK_PROMINENCE", 0.05)
    deriv_order = _cfg("EIS_DRT_DERIV_ORDER", 1) if deriv_order is None else deriv_order
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    ok = np.isfinite(f) & np.isfinite(Z.real) & np.isfinite(Z.imag) & (f > 0)
    f, Z = f[ok], Z[ok]
    inductive = Z.imag > 1e-9
    dropped_by_code = str(_cfg("EIS_DRT_PYDRT_INDUCT", "discard")).lower() == "discard"
    n_induct = int(inductive.sum()) if (exclude_inductive or dropped_by_code) else 0
    if exclude_inductive:
        f, Z = f[~inductive], Z[~inductive]
    if f.size < 10:
        return None
    r = edra_pydrt.compute_drt(f, Z, deriv_order=deriv_order, peak_prominence=peak_prominence,
                              data_used=part)
    if r is None:
        return None
    r = dict(r)
    gg, lnt, fi = np.asarray(r["gamma"], float), np.asarray(r["lntau"], float), np.asarray(r["f"], float)
    f_lo, f_hi = r.get("f_meas", (np.nan, np.nan))
    inb = (fi >= f_lo) & (fi <= f_hi)
    tot = abs(np.trapezoid(gg, lnt))
    oob = 100.0 * (1 - abs(np.trapezoid(gg[inb], lnt[inb])) / tot) if tot else np.nan
    r.update(oob_pct=float(oob) if np.isfinite(oob) else np.nan, n_inductive_excluded=n_induct,
             part=part, backend="pyDRTtools")
    return r


def _compute_drt_tikhonov(f, Z, part="combined", lam=None, per_decade=None,
                          extend_decades=None, deriv_order=None, fit_L=True,
                          peak_prominence=None, exclude_inductive=True):
    """Re-only / Im-only / combined DRT, using edra_eis_drt's OWN discretisation.

    This is a thin variant of edra_eis_drt._compute_drt_builtin, not a second
    solver.  It imports that module's Gaussian-RBF design matrices and its peak
    finder and assembles the identical system, changing exactly one thing:
    which of the two data blocks (Ar, Ai) enters it.  Everything else -- the
    basis, the FWHM=spacing shape, the modulus weighting, the derivative
    penalty, the non-negativity -- is byte-identical, which is the only way
    EIS_DRT_LAMBDA can mean the same number in both places.  In "combined" mode
    this reproduces _compute_drt_builtin exactly, so the Re/Im variants are
    comparable to the pipeline's own output rather than to a parallel model.

    A private-name import is a real coupling: if _drt_matrices or _drt_peaks
    changes signature this breaks loudly rather than silently diverging, which
    is the failure mode worth having.  If edra_eis_drt cannot be imported at all
    the local fallback below is used and every exported file records that.

    Two facts that must travel with the results:
      * -Im(Z) contains no information about R_inf, so the Im-only inversion
        cannot return one.  R_inf is NaN there BY CONSTRUCTION -- not missing,
        not zero, and not to be filled in from the high-frequency intercept.
      * Inductive points are dropped (as edra_eis_drt does): the DRT owns only
        capacitive kernels, so asked to fit them it puts a spike at the fastest
        tau on the grid.
    """
    from scipy.optimize import nnls

    lam = _cfg("EIS_DRT_LAMBDA", 1e-3) if lam is None else lam
    per_decade = _cfg("EIS_DRT_PER_DECADE", 10) if per_decade is None else per_decade
    deriv_order = _cfg("EIS_DRT_DERIV_ORDER", 1) if deriv_order is None else deriv_order
    if extend_decades is None:
        extend_decades = _cfg("EIS_DRT_EXTEND_DECADES", 0.5)
    if peak_prominence is None:
        peak_prominence = _cfg("EIS_DRT_PEAK_PROMINENCE", 0.05)

    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    ok = np.isfinite(f) & np.isfinite(Z.real) & np.isfinite(Z.imag) & (f > 0)
    f, Z = f[ok], Z[ok]
    n_induct = 0
    if exclude_inductive:
        keep = Z.imag <= 1e-9
        n_induct = int((~keep).sum())
        f, Z = f[keep], Z[keep]
    if f.size < 10:
        return None
    o = np.argsort(f)
    f, Z = f[o], Z[o]
    w = 2.0 * np.pi * f
    f_lo, f_hi = float(f.min()), float(f.max())

    try:
        from edra_eis_drt import _drt_matrices as _mats
        backend = "edra_eis_drt discretisation (shared)"
    except Exception:
        _mats, backend = None, "edra_electrode_export fallback (edra_eis_drt not importable)"

    x_lo = np.log(1.0 / w.max()) - extend_decades * np.log(10)
    x_hi = np.log(1.0 / w.min()) + extend_decades * np.log(10)
    M = max(8, int(round(per_decade * (x_hi - x_lo) / np.log(10))))
    xc = np.linspace(x_lo, x_hi, M)
    dx = xc[1] - xc[0]
    sigma = dx / (2.0 * np.sqrt(2.0 * np.log(2.0)))       # FWHM = centre spacing

    if _mats is not None:
        A_re, A_im, xf, phi = _mats(w, xc, sigma)
    else:
        xf = np.linspace(xc[0] - 3 * sigma, xc[-1] + 3 * sigma,
                         max(8 * xc.size, 600))
        dxf = xf[1] - xf[0]
        phi = np.exp(-0.5 * ((xf[:, None] - xc[None, :]) / sigma) ** 2)
        wt = w[:, None] * np.exp(xf)[None, :]
        den = 1.0 + wt ** 2
        A_re = ((1.0 / den) * dxf) @ phi
        A_im = ((-wt / den) * dxf) @ phi

    # R_inf enters the real block only.  For the Im-only inversion it is not
    # identifiable, so the column is omitted rather than left for nnls to pin
    # at an arbitrary non-negative value.
    use_Rinf = part in ("combined", "re")
    if use_Rinf:
        A_re = np.hstack([A_re, np.ones((A_re.shape[0], 1))])
        A_im = np.hstack([A_im, np.zeros((A_im.shape[0], 1))])
    ncol = M + int(use_Rinf)

    wv = 1.0 / np.abs(Z)                                   # modulus weighting
    blocks, rhs = [], []
    if part in ("combined", "re"):
        blocks.append(A_re * wv[:, None])
        rhs.append(Z.real * wv)
    if part in ("combined", "im"):
        blocks.append(A_im * wv[:, None])
        rhs.append(Z.imag * wv)

    D = np.diff(np.eye(M), n=2 if int(deriv_order) == 2 else 1, axis=0)
    if use_Rinf:
        D = np.hstack([D, np.zeros((D.shape[0], 1))])

    Msys = np.vstack(blocks + [np.sqrt(max(lam, 0.0)) * D])
    d = np.concatenate(rhs + [np.zeros(D.shape[0])])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x, _ = nnls(Msys, d, maxiter=5000)
    except Exception as _e:
        diagnostics.note("DRT export (81)", "inversion failed for a spectrum, left out", _e)
        return None

    gamma_c = x[:M]
    R_inf = float(x[M]) if use_Rinf else np.nan
    gamma_f = phi @ gamma_c
    tau_f = np.exp(xf)
    f_grid = 1.0 / (2.0 * np.pi * tau_f)
    R_pol = float(np.trapezoid(gamma_f, xf))

    Zfit = ((A_re[:, :M] @ gamma_c)
            + 1j * (A_im[:, :M] @ gamma_c)
            + (R_inf if use_Rinf else 0.0))
    res_re = (Zfit.real - Z.real) / np.abs(Z)
    res_im = (Zfit.imag - Z.imag) / np.abs(Z)
    if part == "re":
        rmsd = float(np.sqrt(np.mean(res_re ** 2)))
    elif part == "im":
        rmsd = float(np.sqrt(np.mean(res_im ** 2)))
    else:
        rmsd = float(np.sqrt(np.mean(res_re ** 2 + res_im ** 2)))

    peaks = _drt_peaks(xf, gamma_f, f_grid, f_lo, f_hi, peak_prominence)
    inb = (f_grid >= f_lo) & (f_grid <= f_hi)
    tot = abs(np.trapezoid(gamma_f, xf))
    oob = 100.0 * (1 - abs(np.trapezoid(gamma_f[inb], xf[inb])) / tot) if tot else np.nan

    return dict(f=f_grid, tau=tau_f, lntau=xf, gamma=gamma_f,
                R_inf=R_inf, L=np.nan, R_pol=R_pol, peaks=peaks, rmsd=rmsd,
                oob_pct=float(oob) if np.isfinite(oob) else np.nan,
                n_inductive_excluded=n_induct,
                f_meas=(f_lo, f_hi), part=part, lambda_reg=float(lam),
                res_re=res_re, res_im=res_im, res_f=f,
                Z_fit=Zfit, f_data=f, Z_data=Z, backend=backend)


def _drt_peaks(lntau, gamma, f_grid, f_lo, f_hi, prominence=0.05):
    """Peak list, prominence measured as a fraction of max(gamma).

    Uses the pipeline's own peak finder when edra_eis_drt is importable so peak
    definitions stay identical across modules; falls back to scipy otherwise.
    """
    try:
        from edra_eis_drt import _drt_peaks as _shared
        return _shared(lntau, gamma, f_grid, f_lo, f_hi, prominence)
    except Exception:
        pass
    try:
        from scipy.signal import find_peaks
    except Exception:
        return []
    g = np.asarray(gamma, float)
    if not np.isfinite(g).any() or np.nanmax(g) <= 0:
        return []
    idx, _ = find_peaks(g, prominence=float(prominence) * np.nanmax(g))
    out = []
    for i in idx:
        out.append(dict(index=int(i), tau=float(np.exp(lntau[i])),
                        f=float(f_grid[i]), gamma=float(g[i]),
                        in_band=bool(f_lo <= f_grid[i] <= f_hi)))
    return out


def _gamma_matrix(results, n_grid=400):
    """Interpolate a list of DRT results onto ONE common ln(tau) grid.

    Per-loop grids differ whenever the measured window differs, so a map built
    without this step is silently comparing different tau axes column to
    column.  Points outside a given loop's own grid are left NaN rather than
    extrapolated -- a masked column is honest, an extrapolated one is not.
    """
    ok = [r for r in results if r is not None]
    if not ok:
        return None, None
    lo = min(float(r["lntau"].min()) for r in ok)
    hi = max(float(r["lntau"].max()) for r in ok)
    grid = np.linspace(lo, hi, int(n_grid))
    G = np.full((len(results), grid.size), np.nan)
    for i, r in enumerate(results):
        if r is None:
            continue
        G[i] = np.interp(grid, r["lntau"], r["gamma"], left=np.nan, right=np.nan)
    return grid, G


def drt_re_im(loops, out_dir, elapsed_h=None, meta=None, label="",
              parts=DRT_PARTS, lam=None, per_decade=None, extend_decades=None,
              deriv_order=None, n_grid=400, image_format="png", image_dpi=300,
              log_fn=print) -> dict:
    """Invert every spectrum three ways (combined / Re-only / Im-only) and
    export both the spectra and the time-resolved map for each.

    `loops` is a list of per-cycle DataFrames carrying freq/Hz, Re(Z)/Ohm and
    -Im(Z)/Ohm -- i.e. exactly the `geis_loops` structure the rest of the
    pipeline already builds, so this can be pointed at the cell or at one
    electrode without change.

    Exports, per part:
        907_DRT_<part>_spectra_long.csv   tidy: loop, elapsed_h, tau, f, gamma
        907_DRT_<part>_map.csv            wide: one row per loop on the shared
                                         ln(tau) grid (the map as plotted)
        907_DRT_<part>_summary.csv        per loop: R_inf, L, R_pol, rmsd, oob,
                                         and every peak found
    plus two figures: the three maps side by side, and a Re-vs-Im consistency
    comparison.
    """
    lam = _cfg("EIS_DRT_LAMBDA", 1e-3) if lam is None else lam
    per_decade = _cfg("EIS_DRT_PER_DECADE", 10) if per_decade is None else per_decade
    # Deliberately NOT inheriting EIS_DRT_EXTEND_DECADES: on this data that
    # setting (0.5) puts a third of R_pol outside the measured window.  The
    # export defaults to no extension and EXPORT_DRT_EXTEND_DECADES overrides.
    extend_decades = (_cfg("EXPORT_DRT_EXTEND_DECADES", 0.0)
                      if extend_decades is None else extend_decades)
    deriv_order = (_cfg("EIS_DRT_DERIV_ORDER", 1)
                   if deriv_order is None else deriv_order)
    prom = _cfg("EIS_DRT_PEAK_PROMINENCE", 0.05)
    excl = _cfg("EXPORT_DRT_EXCLUDE_INDUCTIVE", True)

    tag = f"_{label}" if label else ""
    if elapsed_h is None:
        elapsed_h = np.arange(len(loops), dtype=float)
    elapsed_h = np.asarray(elapsed_h, float)

    note = ("\n".join(drt_method_lines(lam, per_decade, extend_decades, deriv_order)) + "\n"
            f"gamma is gamma(ln tau) in Ohm; R_pol = integral of gamma d ln tau\n"
            f"part=re : R_inf fitted, L NOT fitted (Re(Z) is blind to L)\n"
            f"part=im : R_inf is NaN BY CONSTRUCTION "
            f"(R_inf does not appear in Im(Z)) -- do not compare R_inf across parts")

    out, maps, summaries = {}, {}, {}
    for part in parts:
        results = []
        for g in loops:
            if g is None or getattr(g, "empty", True):
                results.append(None)
                continue
            f = _num(g["freq/Hz"]).to_numpy(float)
            Z = (_num(g["Re(Z)/Ohm"]).to_numpy(float)
                 - 1j * _num(g["-Im(Z)/Ohm"]).to_numpy(float))
            try:
                results.append(compute_drt(
                    f, Z, part=part, lam=lam, per_decade=per_decade,
                    extend_decades=extend_decades, deriv_order=deriv_order,
                    peak_prominence=prom, exclude_inductive=excl))
            except Exception as ex:
                log_fn(f"   [warn] DRT ({part}) failed on a loop: {ex}")
                results.append(None)

        n_ok = sum(r is not None for r in results)
        if not n_ok:
            log_fn(f"   [warn] DRT part='{part}': no spectrum inverted")
            continue
        log_fn(f"   [DRT] part='{part}'{tag}: {n_ok}/{len(loops)} spectra inverted")

        # ---- tidy spectra ------------------------------------------------
        rows = []
        for i, r in enumerate(results):
            if r is None:
                continue
            rows.append(pd.DataFrame({
                "loop": i + 1,
                "elapsed_h": elapsed_h[i] if i < elapsed_h.size else np.nan,
                "part": part,
                "tau_s": r["tau"], "ln_tau": r["lntau"],
                "f_char_Hz": r["f"], "gamma_Ohm": r["gamma"]}))
        long = pd.concat(rows, ignore_index=True)
        out[f"{part}_long"] = _write_csv(
            long, os.path.join(out_dir, f"907_DRT{tag}_{part}_spectra_long.csv"),
            note, log_fn)

        # ---- the map itself, exactly as plotted ---------------------------
        grid, G = _gamma_matrix(results, n_grid)
        maps[part] = (grid, G, results)
        W = pd.DataFrame(G, columns=[f"{np.exp(v):.6e}" for v in grid])
        W.insert(0, "elapsed_h", elapsed_h[:len(W)])
        W.insert(0, "loop", np.arange(1, len(W) + 1))
        out[f"{part}_map"] = _write_csv(
            W, os.path.join(out_dir, f"907_DRT{tag}_{part}_map.csv"),
            note + "\ncolumn headers are tau in seconds; values are gamma(ln tau) in Ohm",
            log_fn)

        # ---- per-loop summary + peaks -------------------------------------
        srows = []
        for i, r in enumerate(results):
            if r is None:
                continue
            d = dict(loop=i + 1,
                     elapsed_h=elapsed_h[i] if i < elapsed_h.size else np.nan,
                     part=part, R_inf_Ohm=r["R_inf"], L_H=r["L"],
                     R_pol_Ohm=r["R_pol"], rmsd_pct=100 * r["rmsd"],
                     out_of_band_pct=r["oob_pct"],
                     n_inductive_excluded=r.get("n_inductive_excluded", 0),
                     n_peaks=len(r["peaks"]))
            for k, p in enumerate(sorted(r["peaks"], key=lambda q: q["tau"]), 1):
                d[f"peak{k}_tau_s"] = p["tau"]
                d[f"peak{k}_f_Hz"] = p["f"]
                d[f"peak{k}_gamma_Ohm"] = p["gamma"]
            srows.append(d)
        Sm = pd.DataFrame(srows)
        summaries[part] = Sm
        out[f"{part}_summary"] = _write_csv(
            Sm, os.path.join(out_dir, f"907_DRT{tag}_{part}_summary.csv"),
            note, log_fn)

    if summaries:
        bk = "unknown"
        for part in summaries:
            for r in maps.get(part, (None, None, []))[2]:
                if r is not None:
                    bk = r.get("backend", "unknown")
                    break
            if bk != "unknown":
                break
        out["text"] = write_drt_text(
            summaries, os.path.join(out_dir, f"907_DRT{tag}_re_im_table.txt"),
            lam, per_decade, extend_decades, deriv_order, bk, log_fn)
    if maps:
        fig = _fig_drt_maps(maps, elapsed_h, label)
        out["map_figure"] = _save_fig(fig, f"951_DRT{tag}_map_re_im", out_dir,
                                      image_format, image_dpi, log_fn)
        fig2 = _fig_drt_re_im_compare(maps, summaries, elapsed_h, label)
        out["compare_figure"] = _save_fig(fig2, f"907_DRT{tag}_re_im_comparison",
                                          out_dir, image_format, image_dpi, log_fn)
    return out


def _fig_drt_maps(maps, elapsed_h, label=""):
    """The three DRT maps on a shared colour scale: gamma(ln tau) vs time."""
    parts = [p for p in DRT_PARTS if p in maps]
    if not parts:
        return None
    vmax = np.nanpercentile(
        np.concatenate([maps[p][1][np.isfinite(maps[p][1])].ravel()
                        for p in parts if np.isfinite(maps[p][1]).any()]), 99.0)
    fig, axs = plt.subplots(1, len(parts), figsize=(4.6 * len(parts), 4.3),
                            sharey=True, squeeze=False)
    axs = axs.ravel()
    titles = dict(combined="combined Re+Im data", re="real part only",
                  im="imaginary part only")
    pc = None
    for ax, p in zip(axs, parts):
        grid, G, _ = maps[p]
        t = elapsed_h[:G.shape[0]]
        pc = ax.pcolormesh(t, np.exp(grid), np.ma.masked_invalid(G).T,
                           shading="auto", cmap="magma", vmin=0, vmax=vmax)
        ax.set_yscale("log")
        ax.set_xlabel("elapsed time (h)")
        ax.set_title(titles.get(p, p), fontsize=9.5, loc="left")
    axs[0].set_ylabel(r"$\tau$ (s)")
    if pc is not None:
        fig.colorbar(pc, ax=list(axs), label=r"$\gamma(\ln\tau)$  ($\Omega$)",
                     shrink=0.85, pad=0.02)
    fig.suptitle(f"DRT map{' — ' + label if label else ''}: inverted from the "
                 f"real part, the imaginary part, and both", y=1.0, fontsize=10.5)
    return fig


def _fig_drt_re_im_compare(maps, summaries, elapsed_h, label=""):
    """Do the Re-only and Im-only inversions agree?

    Panel (a) overlays the three gamma curves for the first, middle and last
    spectrum.  Panel (b) tracks R_pol from each.  Divergence between them is
    the diagnostic: because R_pol is an integral of the same gamma, the three
    should track together, and a gap that OPENS with time is evidence of drift
    or non-stationarity rather than of a real change in the distribution.
    """
    parts = [p for p in DRT_PARTS if p in maps]
    if not parts:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    styles = dict(combined=("-", "0.15"), re=("-", COL_FIT), im=("--", COL_CE))
    n = max(len(maps[p][2]) for p in parts)
    picks = sorted({0, n // 2, n - 1}) if n > 2 else list(range(n))
    alphas = np.linspace(0.35, 1.0, max(len(picks), 1))
    for p in parts:
        ls, c = styles.get(p, ("-", "0.4"))
        res = maps[p][2]
        for a, i in zip(alphas, picks):
            if i >= len(res) or res[i] is None:
                continue
            r = res[i]
            a1.semilogx(r["tau"], r["gamma"], ls, color=c, lw=1.5, alpha=a,
                        label=p if i == picks[-1] else None)
    a1.set_xlabel(r"$\tau$ (s)")
    a1.set_ylabel(r"$\gamma(\ln\tau)$  ($\Omega$)")
    a1.set_title("(a)  first / middle / last spectrum (fading = earlier)",
                 loc="left", fontsize=9)
    a1.legend(fontsize=8)
    for p in parts:
        Sm = summaries.get(p)
        if Sm is None or Sm.empty:
            continue
        ls, c = styles.get(p, ("-", "0.4"))
        a2.plot(Sm.elapsed_h, Sm.R_pol_Ohm, ls, color=c, lw=1.4, marker="o",
                ms=3, label=p)
    a2.set_xlabel("elapsed time (h)")
    a2.set_ylabel(r"$R_{pol}$  ($\Omega$)")
    a2.set_title("(b)  $R_{pol}$ from each inversion — divergence flags "
                 "non-stationarity", loc="left", fontsize=9)
    a2.legend(fontsize=8)
    for a in (a1, a2):
        a.grid(alpha=0.18)
    fig.suptitle(f"Re / Im consistency of the DRT{' — ' + label if label else ''}",
                 y=1.0, fontsize=10.5)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════
#  3.  PER-ELECTRODE EIS, VOLTAGE AND CURRENT
# ═════════════════════════════════════════════════════════════════
def electrode_channels(frames: dict) -> dict:
    """Which of the three channels actually exist in the loaded data.

    Presence of a column is not sufficient.  EC-Lab writes the CE columns for
    two-electrode runs as well and fills them with zeros, so a channel counts
    as available only when its values vary and are non-trivial.  This is the
    gate that stops a two-electrode cell spectrum being exported under an
    "anode" label.
    """
    avail = {}
    for w, cols in ELECTRODES.items():
        ok = False
        for name, df in (frames or {}).items():
            if df is None or getattr(df, "empty", True):
                continue
            have = set(df.columns)
            probe = [c for c in (cols["re"], cols["E"]) if c in have]
            for c in probe:
                v = _num(df[c]).to_numpy(float)
                v = v[np.isfinite(v)]
                if v.size > 3 and np.nanstd(v) > 1e-9 and np.any(np.abs(v) > 1e-6):
                    ok = True
                    break
            if ok:
                break
        avail[w] = ok
    # The WE columns of a two-electrode GEIS ARE the cell measurement: EC-Lab
    # writes <Ewe>/Re(Z) with no reference wired.  Mark the cell channel
    # available in that case so the export is not empty, but record that it
    # came from the two-electrode columns, not from a WE-vs-reference channel.
    if avail.get("we") and not avail.get("ce"):
        avail["full"] = True
    return avail


def export_electrode_eis_vi(frames: dict, out_dir: str, t0=None,
                            area_cm2: float = 5.0, which=("we", "ce", "full"),
                            log_fn=print) -> dict:
    """Export EIS, voltage and current for each of the three electrodes.

    For every requested channel this writes:
        453_electrode_<w>_EIS.csv   one row per frequency per cycle:
                                   f, Re(Z), -Im(Z), |Z|, phase, and the ASR
                                   forms (Ohm cm2) using `area_cm2`
        453_electrode_<w>_VI.csv    the constant-current hold: E and I vs time
    and one 453_electrode_summary.txt saying, per channel, whether it was found.

    Channels that are not in the data are reported as MISSING and no file is
    written for them.  That is deliberate: an empty or duplicated file under an
    electrode name is the failure mode that ends up in a manuscript as a claim
    about the cathode that the measurement never supported.
    """
    avail = electrode_channels(frames)
    written, lines = {}, []
    two_electrode = avail.get("we") and not avail.get("ce")

    for w in which:
        cols = ELECTRODES[w]
        if not avail.get(w):
            lines.append(f"  {w.upper():<6} {ELECTRODE_LABEL[w]:<34} MISSING "
                         f"(no {cols['re']} / {cols['E']} in the data)")
            continue

        # For a two-electrode run the physical meaning of the WE columns is the
        # CELL, so label it honestly in the exported file.
        meaning = ELECTRODE_LABEL[w]
        if two_electrode and w in ("we", "full"):
            meaning = ("whole cell (two-electrode measurement: no reference "
                       "strip, so this is NOT an electrode-resolved channel)")

        eis_rows, vi_rows = [], []
        for name, df in (frames or {}).items():
            if cols["re"] not in df.columns and cols["E"] not in df.columns:
                continue
            sweep, hold = _split_sweep_hold(df)
            # -------- EIS --------
            if not sweep.empty and cols["re"] in sweep.columns:
                re_ = _num(sweep[cols["re"]]).to_numpy(float)
                im_ = (_num(sweep[cols["im"]]).to_numpy(float)
                       if cols["im"] in sweep.columns else np.full(len(sweep), np.nan))
                f = _num(sweep["freq/Hz"]).to_numpy(float)
                cyc = (_num(sweep["cycle number"]).to_numpy(float)
                       if "cycle number" in sweep.columns else np.ones(len(sweep)))
                Z = re_ - 1j * im_
                eis_rows.append(pd.DataFrame({
                    "file": name, "electrode": w, "cycle": cyc,
                    "elapsed_h": _elapsed_h(sweep, t0),
                    "freq_Hz": f,
                    "Re_Z_Ohm": re_, "minus_Im_Z_Ohm": im_,
                    "Z_mod_Ohm": np.abs(Z),
                    "phase_deg": np.degrees(np.angle(Z)),
                    "Re_Z_Ohm_cm2": re_ * area_cm2,
                    "minus_Im_Z_Ohm_cm2": im_ * area_cm2,
                    "I_dc_mA": _current_mA(sweep)}))
            # -------- V and I --------
            if not hold.empty:
                Ecol = cols["E"] if cols["E"] in hold.columns else _first_col(hold, _E_COLS)
                if Ecol is not None:
                    I = _current_mA(hold)
                    cyc = (_num(hold["cycle number"]).to_numpy(float)
                           if "cycle number" in hold.columns else np.ones(len(hold)))
                    vi_rows.append(pd.DataFrame({
                        "file": name, "electrode": w, "cycle": cyc,
                        "elapsed_h": _elapsed_h(hold, t0),
                        "time_s": _num(hold.get("time/s", pd.Series(np.nan, index=hold.index))),
                        "E_V": _num(hold[Ecol]).to_numpy(float),
                        "I_mA": I, "j_mA_cm2": I / float(area_cm2)}))

        note = (f"channel: {w} — {meaning}\n"
                f"columns read: {cols['re']}, {cols['im']}, {cols['E']}\n"
                f"electrode area = {area_cm2} cm2 (ASR columns = Ohm * area)")
        if eis_rows:
            E = pd.concat(eis_rows, ignore_index=True).sort_values(
                ["elapsed_h", "freq_Hz"], ascending=[True, False])
            written[f"{w}_EIS"] = _write_csv(
                E, os.path.join(out_dir, f"453_electrode_{w}_EIS.csv"), note, log_fn)
        if vi_rows:
            V = pd.concat(vi_rows, ignore_index=True).sort_values("elapsed_h")
            written[f"{w}_VI"] = _write_csv(
                V, os.path.join(out_dir, f"453_electrode_{w}_VI.csv"), note, log_fn)
        n_eis = sum(len(x) for x in eis_rows)
        n_vi = sum(len(x) for x in vi_rows)
        if n_eis == 0 and n_vi == 0:
            # The channel was flagged available but nothing was written, which
            # happens for the synthesised 'full' entry on a two-electrode run:
            # the cell data lives in the WE columns and is exported there.
            lines.append(f"  {w.upper():<6} {'(no separate columns)':<34} "
                         f"--  same measurement as WE above; not duplicated")
        else:
            lines.append(f"  {w.upper():<6} {meaning[:34]:<34} OK  "
                         f"({n_eis} EIS point(s), {n_vi} hold point(s))")

    # ---- the summary file, which is the part that must not be skipped ------
    L = ["=" * 78, "  PER-ELECTRODE EXPORT — WHAT WAS AND WAS NOT AVAILABLE", "=" * 78, ""]
    L += lines
    L.append("")
    if two_electrode:
        L += [
            "  THIS DATASET IS TWO-ELECTRODE.",
            "  EC-Lab recorded <Ewe>/V, <I>/mA, Re(Z)/Ohm and -Im(Z)/Ohm and no",
            "  reference-strip columns (Re(Zce), <Ece>, Re(Zwe-ce)).  The cathode",
            "  and anode halves are therefore NOT PRESENT in the file: every",
            "  quantity here is a whole-cell sum, and no processing can separate",
            "  it.  The 'we'/'full' export above is that cell measurement.",
            "",
            "  To fill the WE and CE channels, re-run with the reference strip",
            "  wired between the membrane layers so EC-Lab writes:",
            "      <Ewe>/V, Re(Z)/Ohm, -Im(Z)/Ohm          (cathode side)",
            "      <Ece>/V, Re(Zce)/Ohm, -Im(Zce)/Ohm      (anode side)",
            "      <Ewe-Ece>/V, Re(Zwe-ce)/Ohm, -Im(Zwe-ce)/Ohm  (cell)",
            "  This module then produces all three channels with no code change.",
        ]
    else:
        L += ["  Three-electrode data detected: the channels above are genuinely",
              "  electrode-resolved.  Note that 'cathode side' means everything",
              "  between the working electrode and the reference point inside the",
              "  membrane — a cut, not a perfect isolation."]
    L.append("=" * 78)
    p = os.path.join(out_dir, "453_electrode_summary.txt")
    os.makedirs(out_dir, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log_fn(f"   [done] {os.path.basename(p)}")
    written["summary"] = p
    written["_available"] = avail
    return written


# ═════════════════════════════════════════════════════════════════
#  4.  ECM FIT — MEASURED DATA PLOTTED OVER THE FIT
# ═════════════════════════════════════════════════════════════════
#  Z(w) = R_s + jwL + SUM_k  R_k / (1 + R_k Q_k (jw)^n_k)
#
#  identical in form to the model the DRT module fits, so an ECM table produced
#  by edra_eis_drt.py can be handed straight to the figure below and no second
#  fit is performed.  The local fitter exists only for the case where that
#  module is unavailable; which one produced a given panel is recorded in the
#  exported source data so the two can never be confused.
def ecm_impedance(f, R_s, L, arcs):
    """arcs = [(R, Q, n), ...]"""
    w = 2.0 * np.pi * np.asarray(f, float)
    jw = 1j * w
    Z = np.full(w.shape, complex(R_s), dtype=complex)
    if np.isfinite(L):
        Z = Z + 1j * w * L
    for (R, Q, n) in arcs:
        if not (np.isfinite(R) and np.isfinite(Q) and np.isfinite(n)):
            continue
        Z = Z + R / (1.0 + R * Q * jw ** n)
    return Z


def ecm_from_row(row, f):
    """Rebuild Z(f) from one row of the DRT module's ECM table."""
    arcs, k = [], 1
    idx = getattr(row, "index", [])
    while f"R{k}" in idx:
        R, Q, n = row.get(f"R{k}"), row.get(f"Q{k}"), row.get(f"n{k}")
        if not np.isfinite(R):
            break
        arcs.append((float(R), float(Q), float(n)))
        k += 1
    return ecm_impedance(f, float(row.get("R_s", np.nan)),
                         float(row.get("L_H", np.nan)), arcs)


def hfr_estimate(f, Z):
    """R_s from the inductive-to-capacitive zero crossing, not from min(Re Z).

    This is the seed that decides whether a multi-arc fit succeeds.  Taking
    min(Re Z) as the series resistance fails whenever the spectrum has an
    inductive tail: the real part DIPS below its true high-frequency intercept
    there, so min(Re Z) underestimates R_s, the optimiser compensates by
    inflating the fastest arc, and the fit converges to R_s ~ 0 with a
    physically meaningless arc absorbing the wiring inductance.  The zero
    crossing of Im(Z) is where the inductance stops contributing, so Re(Z)
    there is the honest estimate.

    Falls back to min(Re Z) when the spectrum never crosses (purely capacitive).
    """
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    o = np.argsort(f)[::-1]                      # high -> low frequency
    f, Z = f[o], Z[o]
    im = Z.imag
    sign = np.sign(im)
    idx = np.where((sign[:-1] > 0) & (sign[1:] <= 0))[0]
    if idx.size:
        i = int(idx[0])
        y0, y1 = im[i], im[i + 1]
        w = y0 / (y0 - y1) if (y0 - y1) != 0 else 0.0
        return float(Z.real[i] + w * (Z.real[i + 1] - Z.real[i]))
    return float(np.nanmin(Z.real))


@fit_cache.cached("export.fit_ecm")
def fit_ecm(f, Z, n_arcs=None, include_L="auto", drt=None, max_arcs=5,
            exclude_inductive="auto"):
    """Fit R_s + jwL + n x (R || CPE) with modulus-proportional weighting.

    Seeding matters more than the optimiser here: a multi-arc CPE fit is
    strongly non-convex and a bad seed converges to a solution that reproduces
    the spectrum with physically meaningless arcs.  When a DRT result is
    supplied the arcs are seeded from its peaks (position -> time constant,
    area -> resistance), which is the whole reason the pipeline computes the
    DRT before the ECM.  Without one, the arcs are seeded by splitting the
    measured frequency range evenly in log space.

    `n_arcs=None` uses the DRT peak count when available, else 2.
    Returns a dict, or None if the fit fails.
    """
    from scipy.optimize import least_squares

    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    m = np.isfinite(f) & np.isfinite(Z.real) & np.isfinite(Z.imag) & (f > 0)
    f, Z = f[m], Z[m]
    if f.size < 8:
        return None
    o = np.argsort(f)[::-1]                    # high -> low frequency
    f, Z = f[o], Z[o]

    # R_s must be estimated on the FULL spectrum, before any trimming, because
    # the crossing that defines it lives in the points about to be trimmed.
    R_s0 = max(hfr_estimate(f, Z), 1e-6)

    # Inductive points (Im > 0) are wiring, not electrode physics.  Left in,
    # a CPE arc will be spent reproducing them.  Excluded by default, matching
    # EIS_ECM_FIT_EXCLUDE_INDUCTIVE in settings.py.
    if exclude_inductive == "auto":
        exclude_inductive = _cfg("EIS_ECM_FIT_EXCLUDE_INDUCTIVE", "auto")
    drop = np.zeros(f.size, bool)
    if exclude_inductive not in (False, "off", "no"):
        drop = Z.imag > 0
        if drop.sum() >= f.size - 8:           # would leave too little to fit
            drop = np.zeros(f.size, bool)
    f_fit, Z_fit_in = f[~drop], Z[~drop]
    n_induct = int(drop.sum())
    w = 2 * np.pi * f_fit

    peaks = sorted((drt or {}).get("peaks", []), key=lambda p: p["tau"]) if drt else []
    if n_arcs in (None, "auto"):
        n_arcs = len(peaks) if peaks else 2
    n_arcs = int(np.clip(int(n_arcs), 1, int(max_arcs)))

    R_tot = float(np.nanmax(Z_fit_in.real) - R_s0)
    R_tot = R_tot if R_tot > 0 else 1.0

    # inductance: only meaningful if inductive points were KEPT
    if include_L == "auto":
        use_L = bool(n_induct == 0 and np.nanmedian(Z.imag[:max(3, f.size // 12)]) > 0)
    else:
        use_L = bool(include_L)
    L0 = 1e-6 if use_L else 0.0

    seeds = []
    if peaks and len(peaks) >= n_arcs:
        sel = peaks[-n_arcs:] if len(peaks) > n_arcs else peaks
        tot_g = sum(max(p["gamma"], 1e-12) for p in sel)
        for p in sel:
            Rk = R_tot * max(p["gamma"], 1e-12) / tot_g
            tk = p["tau"]
            seeds.append((max(Rk, 1e-4), tk))
    else:
        taus = np.logspace(np.log10(1 / (2 * np.pi * f.max())),
                           np.log10(1 / (2 * np.pi * f.min())), n_arcs + 2)[1:-1]
        for tk in taus:
            seeds.append((R_tot / n_arcs, tk))

    LOG_R_MAX = 4.0                            # largest arc resistance allowed: 10 kOhm

    def start(seeds):
        # R_s is bounded around its estimate rather than left free over nine
        # decades.  Unbounded, the optimiser trades R_s against the fastest arc
        # and returns R_s ~ 0 -- a fit that reproduces the spectrum and reports
        # a series resistance that is not the cell's.
        p0 = [np.log10(max(R_s0, 1e-6))]
        lo = [np.log10(max(0.2 * R_s0, 1e-9))]
        hi_b = [np.log10(max(3.0 * R_s0, 1e-6))]
        if use_L:
            p0 += [np.log10(max(L0, 1e-12))]
            lo += [-14.0]
            hi_b += [-2.0]
        for (Rk, tk) in seeds:
            Qk = tk ** 0.85 / max(Rk, 1e-9)   # from tau = (R Q)^(1/n), n~0.85
            p0 += [np.log10(max(Rk, 1e-6)), np.log10(max(Qk, 1e-12)), 0.85]
            lo += [-6.0, -14.0, 0.35]
            hi_b += [LOG_R_MAX, 4.0, 1.0]
        return p0, lo, hi_b

    def unpack(p):
        i = 0
        R_s = 10 ** p[i]
        i += 1
        if use_L:
            L = 10 ** p[i]
            i += 1
        else:
            L = np.nan
        arcs = []
        while i + 3 <= len(p):
            arcs.append((10 ** p[i], 10 ** p[i + 1], p[i + 2]))
            i += 3
        return R_s, L, arcs

    def resid(p):
        R_s, L, arcs = unpack(p)
        Zm = ecm_impedance(f_fit, R_s, L, arcs)
        d = (Zm - Z_fit_in) / np.abs(Z_fit_in)
        return np.concatenate([d.real, d.imag])

    def solve(seeds):
        p0, lo, hi_b = start(seeds)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = least_squares(resid, p0, bounds=(lo, hi_b), method="trf", max_nfev=30000)
        return r, float(np.sqrt(np.mean(r.fun ** 2) * 2))  # relative RMS residual per point

    try:
        res, rms = solve(seeds)
        # An arc whose resistance ran to its bound is not in the data: its time
        # constant lies below the lowest measured frequency, so only its
        # capacitive branch is seen and the resistance is whatever the bound
        # is. Fit again without it and keep that fit when it describes the
        # spectrum about as well (a spectrum at rest needs the open arc: there
        # the fit without it is much worse, and the first one is kept).
        _, _, a0 = unpack(res.x)
        closed = [(R, (R * Q) ** (1.0 / n)) for (R, Q, n) in a0 if R < 0.5 * 10 ** LOG_R_MAX]
        if closed and len(closed) < len(a0):
            res2, rms2 = solve(closed)
            if rms2 <= 1.25 * rms:
                res = res2
    except Exception as _e:
        diagnostics.note("ECM export fit (501/601)", "fit failed for a spectrum, left out", _e)
        return None

    R_s, L, arcs = unpack(res.x)
    arcs = sorted(arcs, key=lambda a: a[0] * a[1])        # by time constant
    # Score on the points ACTUALLY fitted; excluded inductive points would
    # otherwise inflate the residual of a fit that never claimed to model them.
    Zf_in = ecm_impedance(f_fit, R_s, L, arcs)
    rmsd = float(np.sqrt(np.mean(((Zf_in - Z_fit_in) / np.abs(Z_fit_in)).real ** 2
                                 + ((Zf_in - Z_fit_in) / np.abs(Z_fit_in)).imag ** 2)))
    out = dict(R_s=float(R_s), L_H=float(L) if use_L else np.nan,
               n_arcs=len(arcs), rmsd=rmsd, rmsd_pct=100 * rmsd,
               f=f_fit, Z_data=Z_fit_in, Z_fit=Zf_in, arcs=arcs,
               f_all=f, Z_all=Z, n_inductive_excluded=n_induct,
               R_s_seed=float(R_s0), success=bool(res.success),
               source="edra_electrode_export.fit_ecm")
    for k, (R, Q, n) in enumerate(arcs, 1):
        tau_k = (R * Q) ** (1.0 / n) if (R > 0 and Q > 0 and n > 0) else np.nan
        out[f"R{k}"] = float(R)
        out[f"Q{k}"] = float(Q)
        out[f"n{k}"] = float(n)
        out[f"tau{k}_s"] = float(tau_k)
        out[f"f{k}_Hz"] = float(1 / (2 * np.pi * tau_k)) if tau_k > 0 else np.nan
    out["R_pol"] = float(sum(a[0] for a in arcs))
    return out


def _style_nyquist_axis(ax, area_norm=True, lw=1.6, adjustable="box"):
    """Heavy box, inward ticks, equal aspect — the reference-figure look.

    `adjustable="box"` (the default) keeps equal aspect WITHOUT overriding the
    axis limits: matplotlib reshapes the axes box instead of stretching the
    data range.  The alternative, "datalim", silently discards any set_xlim /
    set_ylim, which on a Nyquist plot with an inductive tail undoes the whole
    point of choosing the view.
    """
    for s in ax.spines.values():
        s.set_linewidth(lw)
        s.set_color("black")
    ax.tick_params(direction="in", which="both", top=True, right=True,
                   width=lw, length=5, labelsize=11)
    unit = r"$\Omega$ cm$^2$" if area_norm else r"$\Omega$"
    ax.set_xlabel(rf"$Z'$ / {unit}", fontsize=13)
    ax.set_ylabel(rf"$-Z''$ / {unit}", fontsize=13)
    ax.set_aspect("equal", adjustable=adjustable)


# ═════════════════════════════════════════════════════════════════
#  5.  THREE-ELECTRODE PANEL FIGURE (anode | cathode | cell | bars)
# ═════════════════════════════════════════════════════════════════
def _draw_circuit(ax, n_blocks=1, r_label=r"$R_s$", block_labels=None,
                  rect=(0.06, 0.62, 0.42, 0.30)):
    """Small R_s + n x (C || R) schematic drawn into an inset axis.

    Matches the circuit insets of the reference figure: a series resistance
    followed by one parallel C||R block per electrode.
    """
    ins = ax.inset_axes(rect)
    ins.set_xlim(0, 10 + 6 * n_blocks)
    ins.set_ylim(0, 6)
    ins.axis("off")
    lw = 1.1
    x = 0.6
    ins.plot([x, x + 1.4], [3, 3], "-k", lw=lw)
    x += 1.4
    ins.add_patch(matplotlib.patches.Rectangle((x, 2.35), 2.6, 1.3, fill=False,
                                               ec="k", lw=lw))
    ins.text(x + 1.3, 4.05, r_label, ha="center", va="bottom", fontsize=7.5)
    x += 2.6
    ins.plot([x, x + 1.0], [3, 3], "-k", lw=lw)
    x += 1.0
    labs = block_labels or [(r"$C_{dl}$", r"$R_{ct}$")] * n_blocks
    for b in range(n_blocks):
        cl, rl = labs[b] if b < len(labs) else (r"$C_{dl}$", r"$R_{ct}$")
        x0, x1 = x, x + 4.4
        ins.plot([x0, x0], [1.4, 4.6], "-k", lw=lw)
        ins.plot([x1, x1], [1.4, 4.6], "-k", lw=lw)
        # capacitor branch (top)
        ins.plot([x0, x0 + 1.7], [4.6, 4.6], "-k", lw=lw)
        ins.plot([x0 + 1.7, x0 + 1.7], [4.05, 5.15], "-k", lw=lw)
        ins.plot([x0 + 2.1, x0 + 2.1], [4.05, 5.15], "-k", lw=lw)
        ins.plot([x0 + 2.1, x1], [4.6, 4.6], "-k", lw=lw)
        ins.text(x0 + 1.9, 5.3, cl, ha="center", va="bottom", fontsize=7)
        # resistor branch (bottom)
        ins.plot([x0, x0 + 1.0], [1.4, 1.4], "-k", lw=lw)
        ins.add_patch(matplotlib.patches.Rectangle((x0 + 1.0, 0.85), 2.4, 1.1,
                                                   fill=False, ec="k", lw=lw))
        ins.text(x0 + 2.2, 0.25, rl, ha="center", va="top", fontsize=7)
        ins.plot([x0 + 3.4, x1], [1.4, 1.4], "-k", lw=lw)
        x = x1
    ins.plot([x, x + 1.2], [3, 3], "-k", lw=lw)
    return ins


def _condition_groups(loops, meta, group_by="current", labels=None):
    """Split the spectra into the conditions that become one series each.

    Default groups by DC current rung, which is what a current-ramp procedure
    varies; a hold produces a single group.  `labels` overrides the auto names.
    """
    if meta is None or getattr(meta, "empty", True):
        return [("all", list(range(len(loops))))]
    if group_by == "current" and "I_mA" in meta.columns:
        # Cluster, do not round.  A galvanostatic hold drifts by a milliamp or
        # two over 48 h, so rounding to 1 mA splits ONE operating point into
        # "502 mA" and "503 mA" and the figure then shows two conditions that
        # are the same experiment.  Group anything within `tol` of a running
        # cluster mean instead.
        cur = np.abs(_num(meta["I_mA"]).to_numpy(float))
        tol = float(_cfg("EXPORT_PANEL_CURRENT_TOL", 0.05))
        order = np.argsort(np.where(np.isfinite(cur), cur, np.inf))
        clusters = []                     # [(mean, [indices])]
        for i in order:
            v = cur[i]
            if not np.isfinite(v):
                continue
            placed = False
            for c in clusters:
                if abs(v - c[0]) <= tol * max(c[0], 1e-9):
                    c[1].append(int(i))
                    c[0] = float(np.mean(cur[c[1]]))
                    placed = True
                    break
            if not placed:
                clusters.append([float(v), [int(i)]])
        groups = [(f"{c[0]:.0f} mA", sorted(c[1]))
                  for c in sorted(clusters, key=lambda c: c[0])]
        if groups:
            return groups
    if group_by == "file" and "file" in meta.columns:
        return [(str(n), list(g.index)) for n, g in meta.groupby("file")]
    return [("all", list(range(len(loops))))]


def three_electrode_panels(frames: dict, out_dir: str, t0=None, area_cm2=5.0,
                           area_norm=True, group_by="current",
                           image_format="png", image_dpi=300, log_fn=print) -> dict:
    """The four-panel electrode-resolved figure, plus its source data.

    Panels, following the reference figure:
        (a) anode (CE) impedance, one series per condition, R_s + C||R inset
        (b) cathode (WE) impedance, same treatment
        (c) total cell impedance, R_s + two C||R blocks inset
        (d) charge-transfer resistance per condition as stacked bars, compared
            two ways: summed from the SEPARATE half-cell fits, and taken from
            the TOTAL-CELL fit.  Agreement between the two bars is the check
            that the split is self-consistent.

    Panel (d)'s assignment of the two total-cell arcs to cathode and anode is
    made by matching time constants to the half-cell fits, and that matching is
    written into the source data so it can be audited.  Where no half-cell data
    exists there is nothing to match against and the assignment is NOT guessed:
    the arcs are reported as arc-1 / arc-2 and labelled as unassigned.
    """
    avail = electrode_channels(frames)
    two_electrode = avail.get("we") and not avail.get("ce")
    # Without a reference electrode two of the four panels can only say "not
    # available", and the other two repeat the whole-cell figures. With the
    # main figures only (FIGURE_SET) the picture is then left out; its tables
    # (507_three_electrode_table, _resistances, _sourcedata) are written as ever.
    no_picture = bool(two_electrode) and str(_cfg("FIGURE_SET", "all") or "all").lower() == "main"

    # ---- collect per-cycle spectra for each channel -----------------------
    # A two-electrode run writes its whole-cell spectrum into the WE columns.
    # Those columns must therefore feed the TOTAL CELL panel, never the cathode
    # panel: labelling a cell spectrum "cathode impedance" is the single
    # failure this figure exists to prevent.
    remap = {"we": "full"} if two_electrode else {}
    chans = {}
    for w, cols in ELECTRODES.items():
        if not avail.get(w):
            continue
        if two_electrode and w == "full" and "Re(Zwe-ce)/Ohm" not in \
                set().union(*[set(d.columns) for d in (frames or {}).values()]):
            continue                    # synthesised availability; real data is under WE
        loops, meta = [], []
        for name, df in (frames or {}).items():
            if cols["re"] not in df.columns:
                continue
            sweep, _ = _split_sweep_hold(df)
            if sweep.empty:
                continue
            cyc = (_num(sweep["cycle number"]).to_numpy(float)
                   if "cycle number" in sweep.columns else np.ones(len(sweep)))
            for cv in sorted(set(cyc[np.isfinite(cyc)])):
                s = sweep[cyc == cv]
                f = _num(s["freq/Hz"]).to_numpy(float)
                re_ = _num(s[cols["re"]]).to_numpy(float)
                im_ = _num(s[cols["im"]]).to_numpy(float)
                k = np.isfinite(f) & np.isfinite(re_) & np.isfinite(im_) & (f > 0)
                if k.sum() < 10:
                    continue
                loops.append(pd.DataFrame({"freq/Hz": f[k], "Re(Z)/Ohm": re_[k],
                                           "-Im(Z)/Ohm": im_[k]}))
                I = _current_mA(s)
                meta.append(dict(file=name, cycle=int(cv),
                                 I_mA=float(np.nanmedian(I)) if I.size else np.nan,
                                 elapsed_h=float(np.nanmedian(_elapsed_h(s, t0)))))
        if loops:
            chans[remap.get(w, w)] = (loops, pd.DataFrame(meta))

    if not chans:
        log_fn("   [warn] no impedance channel available for the panel figure")
        return {}

    # ---- one representative spectrum + ECM fit per condition per channel ---
    series, fits = {}, {}
    ref = "full" if "full" in chans else list(chans)[0]
    groups = _condition_groups(*chans[ref], group_by=group_by)
    for w, (loops, meta) in chans.items():
        g_w = _condition_groups(loops, meta, group_by=group_by)
        gmap = dict(g_w)
        for cond, _ in groups:
            idx = gmap.get(cond, [])
            if not idx:
                continue
            j = idx[len(idx) // 2]              # median cycle of the condition
            d = loops[j]
            f = d["freq/Hz"].to_numpy(float)
            Z = d["Re(Z)/Ohm"].to_numpy(float) - 1j * d["-Im(Z)/Ohm"].to_numpy(float)
            series[(w, cond)] = (f, Z, meta.iloc[j].to_dict())
            n_arc = 2 if w == "full" else 1
            try:
                fits[(w, cond)] = fit_ecm(f, Z, n_arcs=n_arc)
            except Exception as ex:
                log_fn(f"   [warn] ECM fit failed for {w}/{cond}: {ex}")

    cond_names = [c for c, _ in groups]
    fig = _fig_three_electrode(series, fits, cond_names, area_cm2, area_norm,
                               two_electrode)
    out = {}
    if no_picture:
        plt.close(fig)
        log_fn("   [skip] 507_three_electrode_panels: two-electrode data, no anode or cathode impedance "
               "to show (FIGURE_SET: main); its tables are written")
    else:
        out["figure"] = _save_fig(fig, "507_three_electrode_panels", out_dir,
                                  image_format, image_dpi, log_fn)

    # ---- source data: every plotted point, plus every bar value -----------
    k = float(area_cm2) if area_norm else 1.0
    rows = []
    for (w, cond), (f, Z, m) in series.items():
        rows.append(pd.DataFrame({
            "panel": {"ce": "a_anode", "we": "b_cathode",
                      "full": "c_total_cell"}.get(w, w),
            "electrode": w, "condition": cond, "cycle": m.get("cycle"),
            "elapsed_h": m.get("elapsed_h"), "I_mA": m.get("I_mA"),
            "freq_Hz": f, "Re_Z_Ohm": Z.real, "minus_Im_Z_Ohm": -Z.imag,
            "Re_Z_Ohm_cm2": Z.real * k, "minus_Im_Z_Ohm_cm2": -Z.imag * k}))
    src = (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())
    note = (f"source data for 507_three_electrode_panels\n"
            f"area = {area_cm2} cm2; ASR columns = Ohm * area\n"
            f"panel a = anode (CE), b = cathode (WE), c = total cell")
    if not src.empty:
        out["sourcedata"] = _write_csv(
            src, os.path.join(out_dir, "507_three_electrode_sourcedata.csv"),
            note, log_fn)

    bars = _bar_table(fits, cond_names, k, two_electrode)
    if not bars.empty:
        out["bars"] = _write_csv(
            bars, os.path.join(out_dir, "507_three_electrode_resistances.csv"),
            note + "\npanel d bar values; 'source' says which fit each came from",
            log_fn)
    out["text"] = write_panels_text(
        series, fits, cond_names, bars,
        os.path.join(out_dir, "507_three_electrode_table.txt"),
        area_cm2, area_norm, two_electrode, log_fn)
    return out


def _bar_table(fits, cond_names, k, two_electrode):
    """Panel (d) values, with the provenance of every number."""
    rows = []
    for cond in cond_names:
        fw, fc, ff = (fits.get(("we", cond)), fits.get(("ce", cond)),
                      fits.get(("full", cond)))
        if fw and fw.get("n_arcs"):
            rows.append(dict(condition=cond, quantity="R_ct_cathode",
                             source="fit from cathode impedance",
                             value_Ohm=fw["R1"], value_Ohm_cm2=fw["R1"] * k,
                             R_s_Ohm=fw["R_s"], rmsd_pct=fw["rmsd_pct"]))
        if fc and fc.get("n_arcs"):
            rows.append(dict(condition=cond, quantity="R_ct_anode",
                             source="fit from anode impedance",
                             value_Ohm=fc["R1"], value_Ohm_cm2=fc["R1"] * k,
                             R_s_Ohm=fc["R_s"], rmsd_pct=fc["rmsd_pct"]))
        if ff and ff.get("n_arcs"):
            n = ff["n_arcs"]
            taus = [ff.get(f"tau{i}_s", np.nan) for i in range(1, n + 1)]
            # Assign the total-cell arcs to electrodes ONLY when half-cell fits
            # exist to match time constants against.  Otherwise report them as
            # unassigned arcs -- a two-arc cell fit does not by itself say which
            # arc belongs to which electrode.
            assign = [None] * n
            if fw and fc and n >= 2:
                tw = fw.get("tau1_s", np.nan)
                tc = fc.get("tau1_s", np.nan)
                if np.isfinite(tw) and np.isfinite(tc):
                    iw = int(np.nanargmin([abs(np.log10(t / tw)) if t > 0 else 9e9
                                           for t in taus]))
                    ic = int(np.nanargmin([abs(np.log10(t / tc)) if t > 0 else 9e9
                                           for t in taus]))
                    if iw != ic:
                        assign[iw], assign[ic] = "cathode", "anode"
            for i in range(1, n + 1):
                who = assign[i - 1]
                rows.append(dict(
                    condition=cond,
                    quantity=(f"R_ct_{who}_from_cell" if who
                              else f"R_arc{i}_from_cell_UNASSIGNED"),
                    source="fit from total cell impedance",
                    value_Ohm=ff[f"R{i}"], value_Ohm_cm2=ff[f"R{i}"] * k,
                    tau_s=ff.get(f"tau{i}_s", np.nan),
                    R_s_Ohm=ff["R_s"], rmsd_pct=ff["rmsd_pct"]))
    return pd.DataFrame(rows)


_PANEL_MARKERS = ["v", "^", "o", "s", "D", "<", ">"]
_PANEL_COLORS = ["#2E9E4F", "#2E6FD9", "#D62828", "#4A4A4A", "#7B4FA8"]


def _fig_three_electrode(series, fits, cond_names, area_cm2, area_norm,
                         two_electrode):
    """Assemble the 2x2 panel figure in the reference style."""
    k = float(area_cm2) if area_norm else 1.0
    unit = r"Ohm cm$^2$" if area_norm else r"Ohm"
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 8.6))
    (aA, aC), (aT, aB) = axs
    spec = [("ce", aA, "a", "Anode impedance", 1,
             [(r"$C_{dl}^{anode}$", r"$R_{ct}^{anode}$")], r"$R_s^{anode}$"),
            ("we", aC, "b", "Cathode impedance", 1,
             [(r"$C_{dl}^{cathode}$", r"$R_{ct}^{cathode}$")], r"$R_s^{cathode}$"),
            ("full", aT, "c", "Total cell impedance", 2,
             [(r"$C_{dl,cell}^{cathode}$", r"$R_{ct,cell}^{cathode}$"),
              (r"$C_{dl,cell}^{anode}$", r"$R_{ct,cell}^{anode}$")], r"$R_s$")]

    for w, ax, letter, title, nblk, blabs, rlab in spec:
        drew = False
        for i, cond in enumerate(cond_names):
            it = series.get((w, cond))
            if it is None:
                continue
            f, Z, _ = it
            ax.plot(Z.real * k, -Z.imag * k, _PANEL_MARKERS[i % len(_PANEL_MARKERS)],
                    ms=5.5, mfc="none", mew=1.3,
                    color=_PANEL_COLORS[i % len(_PANEL_COLORS)], label=cond)
            ft = fits.get((w, cond))
            if ft is not None:
                fs = np.logspace(np.log10(f.min()), np.log10(f.max()), 500)
                Zf = ecm_impedance(fs, ft["R_s"], ft.get("L_H", np.nan),
                                   ft["arcs"]) * k
                ax.plot(Zf.real, -Zf.imag, "-", lw=1.3,
                        color=_PANEL_COLORS[i % len(_PANEL_COLORS)], alpha=0.9)
            drew = True
        _style_nyquist_axis(ax, area_norm, lw=1.3, adjustable="box")
        ax.set_aspect("auto")
        ax.set_xlabel(rf"$Z'$ ({unit})", fontsize=11)
        ax.set_ylabel(rf"$-Z''$ ({unit})", fontsize=11)
        ax.annotate(f"{letter}", (-0.14, 1.04), xycoords="axes fraction",
                    fontsize=15, fontweight="bold")
        if drew:
            # Same reasoning as the ECM panel: the inductive tail is drawn but
            # is not allowed to set the scale, and the headroom above the arcs
            # is what the circuit inset and legend sit in.
            xs, ys = [], []
            for cond in cond_names:
                it = series.get((w, cond))
                if it is None:
                    continue
                _, Zc, _ = it
                cap = -Zc.imag >= 0
                if cap.sum():
                    xs.append(Zc.real[cap] * k)
                    ys.append(-Zc.imag[cap] * k)
            if xs:
                xall = np.concatenate(xs)
                yall = np.concatenate(ys)
                xlo, xhi = float(np.nanmin(xall)), float(np.nanmax(xall))
                yhi = float(np.nanmax(yall))
                padx = 0.06 * max(xhi - xlo, 1e-9)
                ax.set_xlim(min(0.0, xlo - padx), xhi + padx)
                ax.set_ylim(-0.05 * yhi, 2.5 * yhi)
            ax.annotate(title, (0.03, 0.96), xycoords="axes fraction",
                        fontsize=10.5, va="top")
            ax.legend(fontsize=8.5, frameon=False, loc="upper right")
            _draw_circuit(ax, nblk, rlab, blabs,
                          rect=(0.06, 0.60, 0.34 + 0.11 * nblk, 0.22))
        else:
            ax.annotate(title, (0.03, 0.96), xycoords="axes fraction",
                        fontsize=10.5, va="top")
            if two_electrode and w == "we":
                # The WE columns DO exist here -- they are the cell, and they
                # are drawn in panel (c).  Saying "no Re(Z) column" would be
                # simply untrue and would send you looking for a missing file.
                msg = ("not available\n\n"
                       "two-electrode measurement: the <Ewe>/V and Re(Z)/Ohm\n"
                       "columns are the WHOLE CELL, not the cathode.\n"
                       "They are plotted in panel (c).")
            else:
                msg = (f"not available\n\n"
                       f"two-electrode measurement: no reference strip, so\n"
                       f"EC-Lab wrote no {ELECTRODES[w]['re']} column.")
            ax.text(0.5, 0.5, msg, ha="center", va="center",
                    transform=ax.transAxes, fontsize=9.5, color="0.45")
            ax.set_aspect("auto")
            ax.set_xticks([])
            ax.set_yticks([])

    # ---- panel (d): stacked resistance bars -------------------------------
    _fig_bars(aB, fits, cond_names, k, unit, two_electrode)
    fig.tight_layout()
    return fig


def _fig_bars(ax, fits, cond_names, k, unit, two_electrode):
    """Stacked R_ct bars: separate half-cell fits vs the total-cell fit."""
    x = np.arange(len(cond_names), dtype=float)
    wbar = 0.34
    C_CATH, C_AN = "#1F6FD0", "#3FBFB0"
    any_half = False
    for i, cond in enumerate(cond_names):
        fw, fc = fits.get(("we", cond)), fits.get(("ce", cond))
        ff = fits.get(("full", cond))
        # left bar: from the separate half-cell fits
        if fw or fc:
            any_half = True
            rc = (fw["R1"] * k) if fw else 0.0
            ra = (fc["R1"] * k) if fc else 0.0
            ax.bar(x[i] - wbar / 2, rc, wbar, color=C_CATH, edgecolor="k", lw=0.6)
            ax.bar(x[i] - wbar / 2, ra, wbar, bottom=rc, color=C_AN,
                   edgecolor="k", lw=0.6)
        # right bar: from the total-cell fit
        if ff and ff.get("n_arcs"):
            n = ff["n_arcs"]
            vals = [ff[f"R{j}"] * k for j in range(1, n + 1)]
            bottom = 0.0
            cols = [C_CATH, C_AN, "#9B7BC6", "#E8A33D", "#B0B0B0"]
            xpos = x[i] + wbar / 2 if any_half else x[i]
            for j, v in enumerate(vals):
                ax.bar(xpos, v, wbar, bottom=bottom, color=cols[j % len(cols)],
                       edgecolor="k", lw=0.6, hatch="//" if any_half else None)
                bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels(cond_names, fontsize=10)
    ax.set_ylabel(rf"Resistance ({unit})", fontsize=11)
    ax.annotate("d", (-0.14, 1.04), xycoords="axes fraction", fontsize=15,
                fontweight="bold")
    for s in ax.spines.values():
        s.set_linewidth(1.3)
    ax.tick_params(direction="in", which="both", top=True, right=True, width=1.3)
    handles = [matplotlib.patches.Patch(facecolor=C_CATH, edgecolor="k",
                                        label=r"$R_{ct}^{cathode}$"),
               matplotlib.patches.Patch(facecolor=C_AN, edgecolor="k",
                                        label=r"$R_{ct}^{anode}$")]
    if any_half:
        handles += [matplotlib.patches.Patch(facecolor="w", edgecolor="k",
                                             hatch="//", label="from total cell fit"),
                    matplotlib.patches.Patch(facecolor="w", edgecolor="k",
                                             label="from half-cell fits")]
        ax.annotate("hatched = fit from total cell impedance\n"
                    "plain    = fit from cathode and anode impedance",
                    (0.98, 0.97), xycoords="axes fraction", ha="right", va="top",
                    fontsize=8)
    else:
        ax.annotate("two-electrode data: only the TOTAL-CELL fit exists.\n"
                    "The arcs are shown unassigned — a cell fit alone does\n"
                    "not say which arc belongs to which electrode.",
                    (0.97, 0.74), xycoords="axes fraction", ha="right",
                    va="top", fontsize=8.5, color="0.35")
        handles = [matplotlib.patches.Patch(facecolor="#1F6FD0", edgecolor="k",
                                            label="cell fit, arc 1"),
                   matplotlib.patches.Patch(facecolor="#3FBFB0", edgecolor="k",
                                            label="cell fit, arc 2")]
    ax.legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left")


# ═════════════════════════════════════════════════════════════════
#  6.  ECM PANEL DRIVER  +  ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════
def export_ecm_panels(loops, out_dir, elapsed_h=None, ecm_df=None,
                      select="representative", area_cm2=5.0, area_norm=True,
                      image_format="png", image_dpi=300,
                      log_fn=print, meta=None, paired_with_spectrum_figures=False) -> dict:
    """Export the numbers of the circuit fit of selected loops (tables only;
    the figure of a spectrum is 651_EIS_DRT_loopNN).

    When `ecm_df` (the DRT module's ECM table) is supplied its parameters are
    used directly, so the figure shows the SAME fit the rest of the pipeline
    reports.  Otherwise this module fits the spectrum itself and says so in the
    source data.
    """
    if not loops:
        return {}
    n = len(loops)
    if elapsed_h is None:
        elapsed_h = np.full(n, np.nan)
    elapsed_h = np.asarray(elapsed_h, float)
    # An ECM table may ONLY be indexed against the loop list it was computed
    # from.  edra_eis_drt fits a per-current subset (43 rows here) while the raw
    # GEIS list holds every cycle (405): indexing one by the other silently
    # applies loop 1's parameters to an unrelated spectrum and produces a fit
    # curve that misses the data entirely.  That is exactly the failure this
    # guard exists to prevent, so the pairing is verified on BOTH the row count
    # and the elapsed time, not assumed from the caller.
    paired = False
    if ecm_df is not None and not getattr(ecm_df, "empty", True) \
            and "loop" in getattr(ecm_df, "columns", []):
        same_n = int(pd.to_numeric(ecm_df["loop"], errors="coerce").max()) == n
        same_t = True
        if same_n and "elapsed_h" in ecm_df.columns and elapsed_h is not None:
            te = pd.to_numeric(ecm_df.sort_values("loop")["elapsed_h"],
                               errors="coerce").to_numpy(float)
            tl = np.asarray(elapsed_h, float)[:te.size]
            ok = np.isfinite(te) & np.isfinite(tl)
            same_t = bool(ok.sum() >= 2 and np.allclose(te[ok], tl[ok],
                                                        rtol=0.02, atol=0.02))
        paired = bool(same_n and same_t)
        if not paired:
            log_fn("   [warn] the supplied ECM table does not correspond to "
                   "these loops (row count or time grid differs); refitting "
                   "locally rather than mis-indexing it")

    sel = _select_loops(n, select)
    rows, made, kept = [], [], []
    for pos, i in enumerate(sel):
        d = loops[i]
        if d is None or getattr(d, "empty", True):
            continue
        f = _num(d["freq/Hz"]).to_numpy(float)
        Z = (_num(d["Re(Z)/Ohm"]).to_numpy(float)
             - 1j * _num(d["-Im(Z)/Ohm"]).to_numpy(float))
        fit = None
        if ecm_df is not None and not getattr(ecm_df, "empty", True) and paired:
            r = ecm_df.loc[ecm_df.get("loop", pd.Series(dtype=float)) == i + 1]
            if not r.empty:
                row = r.iloc[0]
                arcs, kk = [], 1
                while f"R{kk}" in row.index and np.isfinite(row.get(f"R{kk}", np.nan)):
                    arcs.append((float(row[f"R{kk}"]), float(row.get(f"Q{kk}", np.nan)),
                                 float(row.get(f"n{kk}", np.nan))))
                    kk += 1
                if arcs:
                    Zf = ecm_impedance(f, float(row.get("R_s", np.nan)),
                                       float(row.get("L_H", np.nan)), arcs)
                    # Report the ECM table's OWN residual when it has one.
                    # Recomputing it here over every point charges the fit for
                    # the inductive branch it scored differently, and the
                    # exported number then contradicts the 604 tables and
                    # trips downstream "bad fit" warnings on a good fit.
                    rm = np.nan
                    for c in ("ecm_rmse_pct", "ecm_rmsd_pct", "rmsd_pct"):
                        if c in row.index and np.isfinite(row.get(c, np.nan)):
                            rm = float(row[c]) / 100.0
                            break
                    if not np.isfinite(rm):
                        good = np.isfinite(np.abs(Z)) & (np.abs(Z) > 0)
                        rm = float(np.sqrt(np.mean(
                            np.abs((Zf[good] - Z[good]) / np.abs(Z[good])) ** 2)))
                    fit = dict(R_s=float(row.get("R_s", np.nan)),
                               L_H=float(row.get("L_H", np.nan)),
                               arcs=arcs, n_arcs=len(arcs), f=f, Z_data=Z,
                               Z_fit=Zf, rmsd=rm, rmsd_pct=100 * rm,
                               source="edra_eis_drt ECM table")
                    for kk2, (R, Q, nn) in enumerate(arcs, 1):
                        t = (R * Q) ** (1 / nn) if (R > 0 and Q > 0 and nn > 0) else np.nan
                        fit[f"R{kk2}"], fit[f"Q{kk2}"], fit[f"n{kk2}"] = R, Q, nn
                        fit[f"tau{kk2}_s"] = t
        if fit is None:
            try:
                drt = compute_drt(f, Z, part="combined",
                                  lam=_cfg("EIS_DRT_LAMBDA", 1e-3),
                                  per_decade=_cfg("EIS_DRT_PER_DECADE", 10),
                                  peak_prominence=_cfg("EIS_DRT_PEAK_PROMINENCE", 0.05))
            except Exception:
                drt = None
            fit = fit_ecm(f, Z, n_arcs=_cfg("EIS_ECM_N_ARCS", "auto"), drt=drt,
                          max_arcs=_cfg("EIS_ECM_MAX_ARCS", 5))
        if fit is None:
            log_fn(f"   [warn] ECM fit failed for loop {i + 1}")
            continue
        t_min = elapsed_h[i] * 60.0 if i < elapsed_h.size else None
        kept.append(dict(loop=i + 1, t_min=t_min, fit=fit))
        # No picture is drawn here: the figure of a spectrum is 651_EIS_DRT_loopNN
        # (edra_spectrum_figure), and there is one such figure. This function
        # writes the numbers of the selected fits.
        kk = float(area_cm2) if area_norm else 1.0
        # Export EVERY measured point, not just the fitted subset, so this file
        # and the figure-651 panel show the same spectrum.  `in_fit` marks which
        # points the ECM actually used.
        f_all = np.asarray(fit.get("f_all", fit["f"]), float)
        Z_all = np.asarray(fit.get("Z_all", fit["Z_data"]), complex)
        Zf_all = ecm_impedance(f_all, fit["R_s"], fit.get("L_H", np.nan),
                               fit["arcs"])
        in_fit = np.ones(f_all.shape, float)
        if not np.isfinite(fit.get("L_H", np.nan)):
            in_fit[Z_all.imag > 0] = 0.0
        rec = {
            "loop": i + 1,
            "elapsed_h": elapsed_h[i] if i < elapsed_h.size else np.nan,
            "t_min": t_min, "fit_source": fit.get("source", "?"),
            "freq_Hz": f_all,
            "Re_Z_data_Ohm_cm2": np.real(Z_all) * kk,
            "minus_Im_Z_data_Ohm_cm2": -np.imag(Z_all) * kk,
            "Re_Z_fit_Ohm_cm2": np.real(Zf_all) * kk,
            "minus_Im_Z_fit_Ohm_cm2": -np.imag(Zf_all) * kk,
            "in_fit": in_fit,
            "R_s_Ohm": fit["R_s"],
            # Carried so a downstream plotter can annotate R_s in the same
            # units as the plotted axes without having to know the cell area.
            "R_s_Ohm_cm2": fit["R_s"] * kk,
            "area_cm2": float(area_cm2) if area_norm else 1.0,
            "L_H": fit.get("L_H", np.nan),
            "rmsd_pct": fit["rmsd_pct"],
            "n_arcs": fit["n_arcs"]}
        # Per-arc component curves, each starting where the previous ended --
        # the cumulative convention the overlay figure draws.  Without these
        # the plotter cannot render the coloured arc fills at all.
        offset = fit["R_s"]
        for a_i, a in enumerate(fit["arcs"], 1):
            Za = ecm_impedance(f_all, offset, np.nan, [a]) * kk
            rec[f"Re_Z_arc{a_i}_Ohm_cm2"] = np.real(Za)
            rec[f"minus_Im_Z_arc{a_i}_Ohm_cm2"] = -np.imag(Za)
            rec[f"R_arc{a_i}_Ohm"] = a[0]
            offset += a[0]
        rows.append(pd.DataFrame(rec))
    out = {"figures": [m for m in made if m]}
    if rows:
        out["sourcedata"] = _write_csv(
            pd.concat(rows, ignore_index=True),
            os.path.join(out_dir, "601_ECM_fit_sourcedata.csv"),
            f"measured and fitted impedance of the selected spectra (figures: 651_EIS_DRT_loopNN)\n"
            f"area = {area_cm2} cm2; ASR = Ohm * area\n"
            f"'fit_source' records which module produced the parameters\n"
            f"'in_fit' = 1 if the point entered the ECM fit, 0 if excluded "
            f"(inductive, no L term); rmsd_pct is over in_fit==1 only\n"
            f"Re/minus_Im_Z_arc<k> are the individual R||CPE arcs, drawn "
            f"cumulatively from R_s (arc k starts where arc k-1 ended)",
            log_fn)
    if kept:
        out["text"] = write_ecm_text(
            kept, os.path.join(out_dir, "601_ECM_fit_table.txt"),
            area_cm2, area_norm, log_fn)
    # ---- loop identity crosswalk -----------------------------------------
    # The single most confusing thing about these exports is that "loop 1"
    # means different spectra in different files: edra_eis_drt numbers the
    # subset it analysed, the raw GEIS list numbers every cycle, and a
    # current-filtered list numbers only the hold.  This file states, per
    # exported loop, the time and cycle it actually refers to and whether the
    # numbering is the same as the 651_EIS_DRT_loopNN panels.
    idx_lines = [
        "=" * 78,
        "  ECM EXPORT — WHICH SPECTRUM IS 'loop N'?",
        "=" * 78,
        f"  written {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    if paired_with_spectrum_figures:
        idx_lines += [
            "  These loop numbers ARE the figure-651 numbers: loop N here is",
            "  651_EIS_DRT_loopNN in the processing output, same spectrum and",
            "  same ECM parameters.",
        ]
    else:
        idx_lines += [
            "  WARNING: these loop numbers are NOT the figure-651 numbers.",
            "  The figure-651 loop list was unavailable, so every recorded",
            "  spectrum (ramp rungs AND hold) is exported in acquisition order.",
            "  Match figures on elapsed_h / t_min, never on loop number.",
        ]
    idx_lines += [
        "",
        f"  {'loop':>6}{'t_min':>10}{'elapsed_h':>12}{'cycle':>8}"
        f"{'I_mA':>10}{'R_s':>10}{'n_arcs':>8}{'chi_%':>8}  source file",
        "  " + "-" * 74,
    ]
    for it in kept:
        f_ = it["fit"]
        i = it["loop"] - 1
        cyc = cur = np.nan
        src = ""
        if meta is not None and not getattr(meta, "empty", True) and i < len(meta):
            row = meta.iloc[i]
            cyc = row.get("cycle", np.nan)
            cur = row.get("I_mA", np.nan)
            src = str(row.get("file", ""))
        idx_lines.append(
            f"  {it['loop']:6d}{_fmt_num(it.get('t_min'), 10, 1)}"
            f"{_fmt_num(elapsed_h[i] if i < elapsed_h.size else np.nan, 12, 4)}"
            f"{('%8.0f' % cyc) if np.isfinite(cyc) else '     n/a'}"
            f"{_fmt_num(cur, 10, 1)}"
            f"{_fmt_num(f_['R_s'] * (area_cm2 if area_norm else 1.0), 10, 4)}"
            f"{f_['n_arcs']:8d}{_fmt_num(f_['rmsd_pct'], 8, 2)}  {src[:28]}")
    idx_lines.append("=" * 78)
    out["loop_index"] = _write_text(
        os.path.join(out_dir, "601_ECM_fit_loop_index.txt"), idx_lines, log_fn)
    return out


def _select_loops(n, spec):
    """Same selection grammar as THREE_ELECTRODE_SPECTRUM_FIGURES."""
    if n <= 0:
        return []
    if spec is None:
        spec = "representative"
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
        return sorted({int(round(v)) for v in np.linspace(0, n - 1, k)})
    t = str(spec).strip().lower()
    if t in ("none", "off", ""):
        return []
    if t == "all":
        return list(range(n))
    if t == "first":
        return [0]
    if t == "last":
        return [n - 1]
    return sorted({0, n // 2, n - 1})


def cell_loops(frames, t0=None, current_mA=None, current_tol=0.15, log_fn=print):
    """Per-cycle whole-cell spectra + meta, from the two-electrode columns.

    `current_mA` filters to ONE operating point, matching the semantics of
    edra_three_electrode.electrode_loops:
        None    keep everything (default)
        "hold"  the current with the most cycles -- the extended hold
        "max"   the highest current
        number  that current, within `current_tol` (fractional)

    This matters for the DRT map specifically.  A ramp file set pools the
    near-OCV rung, each rung of the ramp, and the hold into one list; those are
    DIFFERENT OPERATING POINTS, not a time series.  A low-current spectrum can
    be several times larger than a hold spectrum, so it sets the colour scale
    of the whole map and renders the hold -- the part you care about -- flat.
    """
    loops, meta = [], []
    for name, df in (frames or {}).items():
        sweep, _ = _split_sweep_hold(df)
        if sweep.empty or "Re(Z)/Ohm" not in sweep.columns:
            continue
        cyc = (_num(sweep["cycle number"]).to_numpy(float)
               if "cycle number" in sweep.columns else np.ones(len(sweep)))
        for cv in sorted(set(cyc[np.isfinite(cyc)])):
            s = sweep[cyc == cv]
            f = _num(s["freq/Hz"]).to_numpy(float)
            re_ = _num(s["Re(Z)/Ohm"]).to_numpy(float)
            im_ = _num(s["-Im(Z)/Ohm"]).to_numpy(float)
            k = np.isfinite(f) & np.isfinite(re_) & np.isfinite(im_) & (f > 0)
            if k.sum() < 10:
                continue
            g = pd.DataFrame({"freq/Hz": f[k], "Re(Z)/Ohm": re_[k],
                              "-Im(Z)/Ohm": im_[k], "Im(Z)/Ohm": -im_[k]})
            # A 'datetime' column is REQUIRED by edra_eis_drt.analyse_loops and
            # by edra_oscillation; without it these loops are not drop-in
            # compatible with the rest of the pipeline.  Matches the behaviour
            # of edra_three_electrode.electrode_loops.
            if "datetime" in s.columns:
                g["datetime"] = pd.to_datetime(
                    s["datetime"], errors="coerce").to_numpy()[k]
            elif "time/s" in s.columns:
                ts = _num(s["time/s"]).to_numpy(float)[k]
                base = pd.Timestamp(t0) if t0 is not None else pd.Timestamp("1970-01-01")
                g["datetime"] = base + pd.to_timedelta(np.nan_to_num(ts, nan=0.0),
                                                       unit="s")
            loops.append(g)
            I = _current_mA(s)
            meta.append(dict(file=name, cycle=int(cv),
                             I_mA=float(np.nanmedian(I)) if I.size else np.nan,
                             datetime=(g["datetime"].iloc[0]
                                       if "datetime" in g.columns else pd.NaT),
                             elapsed_h=float(np.nanmedian(_elapsed_h(s, t0)))))
    M = pd.DataFrame(meta)
    if loops and current_mA is not None and "I_mA" in M.columns \
            and np.isfinite(M["I_mA"]).any():
        cur = M["I_mA"].to_numpy(float)
        grp = np.round(np.abs(cur), 0)
        if isinstance(current_mA, str) and current_mA.lower() == "hold":
            vals, counts = np.unique(grp[np.isfinite(grp)], return_counts=True)
            target = float(vals[int(np.argmax(counts))])
        elif isinstance(current_mA, str) and current_mA.lower() == "max":
            target = float(np.nanmax(np.abs(cur)))
        elif isinstance(current_mA, str) and current_mA.lower() == "all":
            target = None
        else:
            target = float(abs(current_mA))
        if target is not None:
            sel = (np.isfinite(cur)
                   & (np.abs(np.abs(cur) - target) <= current_tol * max(target, 1e-9)))
            if 3 <= sel.sum() < len(loops):
                dropped = sorted({round(abs(x)) for x in cur[~sel] if np.isfinite(x)})
                log_fn(f"   [export] keeping the {int(sel.sum())} cycle(s) at "
                       f"|I| ~ {target:.0f} mA; dropped {int((~sel).sum())} at "
                       f"{dropped} mA (different operating points, not a time series)")
                loops = [g for g, k in zip(loops, sel) if k]
                M = M.loc[sel].reset_index(drop=True)
    return loops, M


def run_all(frames=None, mpt_files=None, out_dir="figures_export", t0=None,
            area_cm2=None, R=None, log_fn=print) -> dict:
    """Produce every export in this module in one call.

    Either hand it `frames` (the {name: DataFrame} dict the pipeline already
    holds in R["mpt_data"]) or `mpt_files` and it will load them itself.
    """
    if area_cm2 is None:
        area_cm2 = _cfg("ELECTRODE_AREA_CM2", 5.0)
    area_norm = _cfg("EXPORT_AREA_NORMALISE", True)
    image_format = _cfg("IMAGE_FORMAT", "png")
    if str(image_format).lower() == "both":
        image_format = "png"
    image_dpi = _cfg("IMAGE_DPI", 300)

    if frames is None and R is not None:
        frames = R.get("mpt_data")
        t0 = t0 or R.get("ecl_start")
    if frames is None:
        if not mpt_files:
            raise ValueError("run_all needs frames, R, or mpt_files")
        frames, t0_found = load_mpt_frames(mpt_files, log_fn)
        t0 = t0 or t0_found
    os.makedirs(out_dir, exist_ok=True)
    log_fn(f"\n   [export] edra_electrode_export -> {os.path.abspath(out_dir)}")

    # A custom run (setting ANALYSE) makes only the exports of its parts.
    import analysis_parts as parts
    do_v, do_z, do_drt = parts.on("voltage"), parts.on("impedance"), parts.on("drt")
    res = {}
    # (1) raw V-I
    if do_v:
        res["raw_vi"] = export_raw_vi(frames, out_dir, t0, area_cm2, image_format,
                                      image_dpi, log_fn)
    # (3) per-electrode EIS / V / I
    if do_v or do_z:
        res["electrodes"] = export_electrode_eis_vi(
            frames, out_dir, t0, area_cm2,
            which=tuple(_cfg("EXPORT_ELECTRODES", ("we", "ce", "full"))), log_fn=log_fn)

    if do_drt:
        loops, meta = cell_loops(frames, t0,
                                 current_mA=_cfg("EXPORT_DRT_CURRENT", None),
                                 log_fn=log_fn)
        el_h = meta["elapsed_h"].to_numpy(float) if not meta.empty else None
        # (2) DRT from Re / Im / both
        if loops and _cfg("EXPORT_DRT_RE_IM", True):
            res["drt"] = drt_re_im(loops, out_dir, el_h, meta, label="cell",
                                   image_format=image_format, image_dpi=image_dpi,
                                   log_fn=log_fn)
        # (4) tables of the circuit fits (the figure of a spectrum is 651_EIS_DRT_loopNN).
        # Prefer the loop list edra_eis_drt itself analysed: those loops and that
        # ECM table are what the figure-651 panels were drawn from, so building the
        # source data from them makes the exported overlay identical to figure 651
        # by construction rather than by coincidence.
        #
        # The fallback here matters more than the preferred path.  `loops` above is
        # CURRENT-FILTERED (EXPORT_DRT_CURRENT defaults to "hold"), so falling back
        # to it silently drops the ramp rungs and makes exported loop 1 the first
        # HOLD spectrum while figure-651 loop 1 is the first RAMP spectrum -- two
        # different measurements under one number, with no message.  The fallback
        # is therefore the UNFILTERED loop list, and which set was used is stated.
        ecm_loops, ecm_el, ecm_tbl, ecm_meta = None, None, None, None
        if R:
            pl, pt = R.get("eis_drt_loops"), R.get("eis_drt_df")
            if pl and pt is not None and not getattr(pt, "empty", True):
                if len(pl) == len(pt):
                    ecm_loops, ecm_tbl = pl, pt
                    ecm_el = (pd.to_numeric(pt.sort_values("loop")["elapsed_h"],
                                            errors="coerce").to_numpy(float)
                              if "elapsed_h" in pt.columns else None)
                    log_fn(f"   [export] ECM panels use the {len(pl)} loop(s) "
                           f"edra_eis_drt analysed — same spectra and same fit as "
                           f"the figure-651 series")
                else:
                    log_fn(f"   [warn] edra_eis_drt analysed {len(pl)} loop(s) but "
                           f"its ECM table has {len(pt)} row(s); these cannot be "
                           f"paired, so the ECM export will NOT match the "
                           f"figure-651 numbering")
        if ecm_loops is None:
            # Everything, ramp rungs included, in acquisition order.
            ecm_loops, ecm_meta = cell_loops(frames, t0, current_mA=None,
                                             log_fn=lambda *a: None)
            ecm_el = (ecm_meta["elapsed_h"].to_numpy(float)
                      if not ecm_meta.empty else None)
            log_fn(f"   [warn] the figure-651 loop list was unavailable; the ECM "
                   f"export falls back to ALL {len(ecm_loops)} spectra "
                   f"(ramp + hold, unfiltered). Loop numbers will not match the "
                   f"651_EIS_DRT_loopNN panels — compare on elapsed_h, and see "
                   f"601_ECM_fit_loop_index.txt")
        if ecm_loops:
            res["ecm"] = export_ecm_panels(
                ecm_loops, out_dir, ecm_el,
                ecm_df=ecm_tbl,
                select=_cfg("EXPORT_ECM_LOOPS", "representative"),
                area_cm2=area_cm2, area_norm=area_norm,
                image_format=image_format, image_dpi=image_dpi, log_fn=log_fn,
                meta=ecm_meta, paired_with_spectrum_figures=(ecm_tbl is not None))
    # (6) loop-series impedance + fit, ONE FILE PER ELECTRODE CHANNEL.
    # Driven off the channels actually present, so a reference-strip run emits
    # we/ce/full and a two-electrode run emits only the cell -- without ever
    # writing a cell spectrum under an electrode label.
    if do_z and do_drt and _cfg("EXPORT_EIS_LOOPS", True):      # the fit shown is the DRT-seeded circuit
        res["eis_loops"] = {}
        for w in tuple(_cfg("EXPORT_ELECTRODES", ("we", "ce", "full"))):
            lp, mt = channel_loops(
                frames, which=w, t0=t0,
                current_mA=_cfg("EXPORT_EIS_LOOPS_CURRENT", None), log_fn=log_fn)
            if not lp:
                continue
            sel = _select_loops(len(lp), _cfg("EXPORT_EIS_LOOPS_SELECT", "all"))
            if len(sel) < len(lp):
                mt = mt.iloc[sel].reset_index(drop=True)
                lp = [lp[i] for i in sel]
                log_fn(f"   [export] {w.upper()}: exporting {len(lp)} selected loop(s)")
            try:
                res["eis_loops"][w] = export_eis_loops(
                    lp, mt, out_dir, label=w, acfg=(R or {}).get("acfg"),
                    area_cm2=area_cm2, t0=t0, log_fn=log_fn)
            except Exception as ex:
                log_fn(f"   [warn] loop-series export failed for {w}: {ex}")

    # (5) three-electrode panels
    if do_z:
        res["panels"] = three_electrode_panels(
            frames, out_dir, t0, area_cm2, area_norm,
            group_by=_cfg("EXPORT_PANEL_GROUP_BY", "current"),
            image_format=image_format, image_dpi=image_dpi, log_fn=log_fn)
    # Written last: the figure-651 panels are drawn earlier in the run, so by
    # now every panel has passed through the captured _fig_loop.
    if do_drt:
        res["spectrum_sourcedata"] = write_spectrum_sourcedata(out_dir, log_fn)
        # ... and the figure of a few of them, spread over the run: what a
        # reader needs of the per-spectrum panels (edra_ecm_selected)
        try:
            import edra_ecm_selected
            res["ecm_selected"] = _save_fig(edra_ecm_selected.figure(_SPECTRUM_CAPTURE), "601_ECM_fit_selected",
                                            out_dir, image_format, image_dpi, log_fn)
        except Exception as ex:
            log_fn(f"   [warn] figure 6511_ECM_fit_selected not made: {ex}")
    log_fn(f"   [export] done -> {os.path.abspath(out_dir)}")
    return res


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Electrode-resolved exports")
    ap.add_argument("mpt", nargs="*", help=".mpt files (or a folder)")
    ap.add_argument("-o", "--out", default="figures_export")
    ap.add_argument("--area", type=float, default=None)
    a = ap.parse_args()
    files = []
    for p in a.mpt:
        files += (sorted(glob.glob(os.path.join(p, "*.mpt")))
                  if os.path.isdir(p) else [p])
    if not files:
        print("no .mpt files given")
        return 1
    run_all(mpt_files=files, out_dir=a.out, area_cm2=a.area)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ═════════════════════════════════════════════════════════════════
#  7.  RESTYLE THE PIPELINE'S OWN FIGURE-60 SERIES, IN PLACE
# ═════════════════════════════════════════════════════════════════
# ═════════════════════════════════════════════════════════════════
#  9b.  FIGURE-60 SOURCE CAPTURE
# ═════════════════════════════════════════════════════════════════
#  Every array the figure of a spectrum draws is produced HERE, and the capture below
#  writes these same arrays to CSV.  That is the whole point: the exported file
#  is not reconstructed from a loop list that might or might not correspond to
#  the figure -- it is the figure's own data, recorded as it is drawn.  No loop
#  matching, no pairing guard, nothing to get out of step.
def ecm_plot_series(fit, area_cm2=5.0, area_norm=True, n_points=600):
    """Long table of exactly what the figure of a spectrum plots.

    series = 'data'  measured points, at the measured frequencies
             'fit'   the total ECM curve on a smooth log-frequency grid
             'arc<k>' the individual R||CPE arcs, cumulative from R_s
    """
    k = float(area_cm2) if area_norm else 1.0
    f = np.asarray(fit.get("f_all", fit["f"]), float)
    Z = np.asarray(fit.get("Z_all", fit["Z_data"]), complex) * k
    f_s = np.logspace(np.log10(max(f.min(), 1e-6)), np.log10(f.max()), n_points)
    Zf = ecm_impedance(f_s, fit["R_s"], fit.get("L_H", np.nan), fit["arcs"]) * k

    blocks = [pd.DataFrame({"series": "data", "freq_Hz": f,
                            "Re_Z_Ohm_cm2": Z.real,
                            "minusIm_Z_Ohm_cm2": -Z.imag}),
              pd.DataFrame({"series": "fit", "freq_Hz": f_s,
                            "Re_Z_Ohm_cm2": Zf.real,
                            "minusIm_Z_Ohm_cm2": -Zf.imag})]
    offset = fit["R_s"]
    for i, arc in enumerate(fit["arcs"], 1):
        # Each arc gets its OWN frequency grid, centred on its characteristic
        # frequency and wide enough to close the semicircle.
        #
        # Drawn on the shared measured grid, an arc whose characteristic
        # frequency sits near the low-frequency end is truncated before it
        # returns to the real axis: the slowest arc of a five-arc fit here has
        # f_c ~ 12 Hz and needs ~0.4 Hz to close, but the measurement stops at
        # 0.1 Hz shared with the four faster arcs. The result is a last arc
        # that never touches the axis, which reads as a bad fit and is only a
        # plotting-range artefact. The TOTAL fit curve is still drawn strictly
        # over the measured window -- only the component arcs are extended,
        # because only they are model curves rather than a comparison to data.
        R_k, Q_k, n_k = arc
        span = float(_cfg("EXPORT_ARC_DECADES", 3.5))
        if R_k > 0 and Q_k > 0 and n_k > 0:
            tau_k = (R_k * Q_k) ** (1.0 / n_k)
            f_c = 1.0 / (2.0 * np.pi * tau_k)
            f_arc = np.logspace(np.log10(f_c) - span, np.log10(f_c) + span,
                                n_points)
        else:
            f_arc = f_s
        Za = ecm_impedance(f_arc, offset, np.nan, [arc]) * k
        blocks.append(pd.DataFrame({"series": f"arc{i}", "freq_Hz": f_arc,
                                    "Re_Z_Ohm_cm2": Za.real,
                                    "minusIm_Z_Ohm_cm2": -Za.imag}))
        offset += arc[0]
    return pd.concat(blocks, ignore_index=True)


_SPECTRUM_CAPTURE = []


def _capture_spectrum(loop, elapsed_h, fit, area_cm2, area_norm):
    try:
        frame = ecm_plot_series(fit, area_cm2, area_norm)
    except Exception:
        return
    frame.insert(0, "loop", int(loop) if np.isfinite(loop) else np.nan)
    frame.insert(1, "elapsed_h", float(elapsed_h) if elapsed_h is not None
                 and np.isfinite(elapsed_h) else np.nan)
    frame.insert(2, "t_min", frame["elapsed_h"] * 60.0)
    k = float(area_cm2) if area_norm else 1.0
    frame["R_s_Ohm_cm2"] = fit["R_s"] * k
    frame["n_arcs"] = int(fit["n_arcs"])
    frame["rmsd_pct"] = float(fit["rmsd_pct"])
    frame["area_cm2"] = k
    _SPECTRUM_CAPTURE.append(frame)


def write_spectrum_sourcedata(out_dir, log_fn=print):
    """Write everything captured while the figure-651 panels were drawn."""
    if not _SPECTRUM_CAPTURE:
        return None
    frame = pd.concat(_SPECTRUM_CAPTURE, ignore_index=True)
    frame = frame.sort_values(["loop", "series", "freq_Hz"],
                              ascending=[True, True, False], kind="mergesort")
    note = ("source data for the 651_EIS_DRT_loopNN panels, captured AS THEY "
            "WERE DRAWN\n"
            "loop N here is 651_EIS_DRT_loopNN -- same call, same arrays\n"
            "series: 'data' = measured points; 'fit' = total ECM curve; "
            "'arc<k>' = individual R||CPE arcs, cumulative from R_s\n"
            "impedance columns are ASR (Ohm cm2); area_cm2 gives the factor used")
    path = _write_csv(frame, os.path.join(out_dir,
                                          "651_EIS_DRT_fit_sourcedata.csv"),
                      note, log_fn)
    n_loops = int(frame["loop"].nunique())
    log_fn(f"   [export] captured {n_loops} figure-651 panel(s) "
           f"({len(frame)} row(s)) exactly as plotted")
    return path


def restyle_fig_loop(show_arcs=None, area_cm2=None, area_norm=None,
                     equal_aspect=None, log_fn=print):
    """Set the electrode area the per-spectrum figure refers its resistances to.

    There is one per-spectrum figure now, for every procedure
    (edra_spectrum_figure): it shows the semicircle of each circuit element, the
    DRT and the residual of the fit together. This function used to swap the
    figure of edra_eis_drt for a one-panel layout; it is kept because the
    half-cell analysis passes its own electrode area through it. The other
    arguments are no longer used."""
    try:
        import edra_spectrum_figure
        edra_spectrum_figure.set_area(area_cm2, area_norm)
    except Exception as ex:
        log_fn(f"   [warn] the area of the per-spectrum figure was not set: {ex}")
    return None


def unrestyle_fig_loop():
    """Back to the area of the settings for the per-spectrum figure."""
    try:
        import edra_spectrum_figure
        edra_spectrum_figure.set_area(None, None)
        return True
    except Exception:
        return False


# ═════════════════════════════════════════════════════════════════
#  8.  TEXT REPORTS — EVERY NEW FIGURE'S NUMBERS, READABLE
# ═════════════════════════════════════════════════════════════════
#  Each figure this module draws gets a matching .txt.  The CSVs are for
#  replotting; these are for reading, for pasting into a lab notebook, and for
#  checking a figure without opening it.  Every one states the assumptions it
#  was produced under, because a table of resistances with no record of the
#  area, the lambda, or which solver produced it is not auditable later.
_W = 82


def _hdr(title, note_lines=()):
    L = ["=" * _W, f"  {title}", "=" * _W]
    L.append(f"  generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
             f"by edra_electrode_export.py")
    for n in note_lines:
        L.append(f"  {n}")
    L.append("")
    return L


def _write_text(path, lines, log_fn=print):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    log_fn(f"   [done] {os.path.basename(path)}")
    return path


def _fmt_num(v, w=10, p=4):
    try:
        v = float(v)
    except Exception:
        return " " * (w - 3) + "n/a"
    return f"{v:{w}.{p}f}" if np.isfinite(v) else " " * (w - 3) + "n/a"


def write_raw_vi_text(H, P, path, area_cm2, log_fn=print):
    """Text companion to 452_raw_VI."""
    L = _hdr("RAW VOLTAGE AND CURRENT — SUMMARY",
             [f"electrode area = {area_cm2} cm2;  j = I / area",
              "sign is EC-Lab's own (cathodic negative); |.| columns are magnitudes",
              "'hold' rows only: points recorded DURING an EIS sweep are excluded",
              "because their current is the DC level plus the AC perturbation."])
    if H is not None and not H.empty:
        L.append("  PER FILE")
        L.append(f"  {'file':<28}{'n':>7}{'t_start_h':>11}{'t_end_h':>10}"
                 f"{'E_med_V':>10}{'E_sd_V':>9}{'I_med_mA':>10}{'j_mA/cm2':>10}")
        L.append("  " + "-" * (_W - 4))
        for name, g in H.groupby("file"):
            L.append(f"  {str(name)[:27]:<28}{len(g):7d}"
                     f"{_fmt_num(g.elapsed_h.min(), 11, 3)}"
                     f"{_fmt_num(g.elapsed_h.max(), 10, 3)}"
                     f"{_fmt_num(g.E_V.median(), 10, 4)}"
                     f"{_fmt_num(g.E_V.std(), 9, 4)}"
                     f"{_fmt_num(g.I_mA.median(), 10, 2)}"
                     f"{_fmt_num(g.j_mA_cm2.median(), 10, 2)}")
        L.append("")
    if P is not None and not P.empty:
        L.append("  POLARISATION POINTS (one per GEIS cycle, hold medians)")
        L.append("  Grouped by current rung; a rung with many cycles is an")
        L.append("  extended hold, and its E spread is drift, not scatter.")
        L.append("")
        L.append(f"  {'|j| mA/cm2':>12}{'n_cycles':>10}{'|E| first_V':>13}"
                 f"{'|E| last_V':>12}{'drift_mV':>10}{'|E| sd_V':>10}")
        L.append("  " + "-" * (_W - 4))
        j = np.abs(P.j_mA_cm2.to_numpy(float))
        keys = np.round(j / max(np.nanmax(j), 1e-9) * 0 + j, 0)
        for k in sorted(set(np.round(keys[np.isfinite(keys)] / 5) * 5)):
            m = np.abs(keys - k) <= 3
            if not m.any():
                continue
            g = P.loc[m].sort_values("elapsed_h")
            e = np.abs(g.E_V_median.to_numpy(float))
            drift = (e[-1] - e[0]) * 1000 if e.size > 1 else np.nan
            L.append(f"{k:12.0f}{int(m.sum()):10d}"
                     f"{_fmt_num(e[0], 13, 4)}{_fmt_num(e[-1], 12, 4)}"
                     f"{_fmt_num(drift, 10, 1)}{_fmt_num(np.nanstd(e), 10, 4)}")
        L.append("")
    L.append("=" * _W)
    return _write_text(path, L, log_fn)


def write_vi_timeseries_text(H, path, area_cm2, segment="hold",
                             max_rows=None, per_file=True, log_fn=print):
    """Point-by-point time / voltage / current, as a plain text table.

    This is the trace itself, not a summary: one row per recorded sample, in a
    format any plotting tool reads without configuration.  Columns are
    TAB-separated with a single header line, and every line above it starts
    with '#', which Origin, gnuplot, numpy.loadtxt and pandas.read_csv all skip
    by default.  That is why it is not a CSV with a comment block: a comment
    block confuses the delimiter sniffing in several of those.

    EVERY COLUMN IS NUMERIC.  The source .mpt is identified by an integer
    `file_id` whose mapping to filenames is written in the header comments,
    rather than by a text column.  A single text column is enough to break
    np.loadtxt and np.genfromtxt outright, and it forces usecols gymnastics on
    anyone who just wants to plot the thing -- which is the entire point of
    this file.  Both loaders were run against the emitted output:

        pandas : pd.read_csv(path, sep="\t", comment="#")
        numpy  : np.loadtxt(path, skiprows=N)   -- N is printed in the header
        Origin : import ASCII, tab delimiter, skip lines beginning '#'

    N is written into the file rather than left for you to count because
    numpy's `skiprows` counts comment lines too, so it needs a number that
    changes whenever the header does.  (np.genfromtxt(names=True) is NOT
    recommended: with the default delimiter it whitespace-splits the comment
    block and miscounts the columns.)

    `segment` selects which points are written:
        "hold"  the constant-current segments only (the chronopotentiometry).
                This is the default and is what belongs on an E-vs-t plot.
        "sweep" the points recorded during the EIS perturbation.
        "both"  everything, with a `segment` column to tell them apart.
    They are separable rather than pooled because a sweep point's current is
    the DC level plus the AC perturbation; plotting the two together produces a
    voltage trace with periodic excursions that look like cell instability and
    are not.

    `max_rows` evenly decimates for plotting; None (the default) writes every
    point.  Decimation is recorded in the header so a thinned file can never be
    mistaken for the full record.
    """
    if H is None or getattr(H, "empty", True):
        log_fn("   [warn] no V-I time series to write")
        return None
    D = H.copy()
    if "segment" in D.columns and segment in ("hold", "sweep"):
        D = D[D["segment"] == segment]
    if D.empty:
        log_fn(f"   [warn] no '{segment}' points to write")
        return None
    D = D.sort_values(["file", "elapsed_h"]).reset_index(drop=True)

    n_full = len(D)
    step = 1
    if max_rows and n_full > int(max_rows):
        step = int(np.ceil(n_full / float(max_rows)))
        D = D.iloc[::step].reset_index(drop=True)

    # Replace the text columns with integer codes, and record the mapping in
    # the header so nothing is lost.
    names = sorted(D["file"].astype(str).unique()) if "file" in D.columns else []
    fid = {n: i + 1 for i, n in enumerate(names)}
    if names:
        D = D.copy()
        D["file_id"] = D["file"].astype(str).map(fid)
    seg_code = {"hold": 0, "sweep": 1}
    if "segment" in D.columns:
        D["segment_id"] = D["segment"].astype(str).map(seg_code).fillna(-1)

    cols = ["file_id", "segment_id", "cycle", "time_s", "elapsed_h", "E_V",
            "I_mA", "j_mA_cm2"]
    cols = [c for c in cols if c in D.columns]
    if segment in ("hold", "sweep") and "segment_id" in cols:
        cols.remove("segment_id")

    head = [
        "# time / voltage / current — point-by-point trace",
        f"# written by edra_electrode_export.py on "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"# segment written : {segment}",
        f"# electrode area  : {area_cm2} cm2   (j = I / area)",
        "# sign            : as recorded by EC-Lab (cathodic current negative)",
        f"# rows            : {len(D)} of {n_full}"
        + (f"  (decimated 1-in-{step} for plotting)" if step > 1
           else "  (complete, not decimated)"),
        "# time_s          : the instrument clock for that technique",
        "# elapsed_h       : hours since the start of the whole experiment",
        "#                   -- use THIS one when plotting several files together,",
        "#                   because time_s restarts on each technique",
        "# columns are TAB separated; this comment block starts with '#'",
        "# all columns are numeric (source .mpt given as file_id, mapped below)",
    ]
    if names:
        head.append("# file_id mapping:")
        for n in names:
            head.append(f"#     {fid[n]} = {n}")
    if "segment_id" in cols:
        head.append("# segment_id: 0 = constant-current hold, 1 = EIS sweep")
    if segment == "hold":
        head.append("# NOTE: EIS-sweep points are excluded. Their current is the DC")
        head.append("#       level plus the AC perturbation, so including them puts")
        head.append("#       periodic excursions on the trace that are not cell behaviour.")

    def _dump(frame, out_path, extra_head=(), drop_text=False):
        # A redundant id column forces every numeric reader into usecols
        # gymnastics, so the per-file exports drop it: their source is already
        # named in the header.
        use = [c for c in cols if not (drop_text and c == "file_id")]
        cm = list(head) + [f"# {x}" for x in extra_head if x]
        # Self-describing header count: +1 for the line being inserted, +1 for
        # the column-name line, so N is the exact skiprows value.
        n_head = len(cm) + 2
        cm.insert(1, f"# header lines: {n_head}   ->   "
                     f"np.loadtxt(path, skiprows={n_head})")
        lines = cm + ["\t".join(use)]
        for row in frame[use].itertuples(index=False, name=None):
            vals = []
            for c, v in zip(use, row):
                if c in ("file_id", "segment_id", "cycle"):
                    vals.append(f"{v:.0f}" if np.isfinite(v) else "nan")
                elif c == "E_V":
                    vals.append(f"{v:.6f}" if np.isfinite(v) else "nan")
                elif c in ("time_s", "elapsed_h"):
                    vals.append(f"{v:.6f}" if np.isfinite(v) else "nan")
                else:
                    vals.append(f"{v:.4f}" if np.isfinite(v) else "nan")
            lines.append("\t".join(vals))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        log_fn(f"   [done] {os.path.basename(out_path)}  ({len(frame)} row(s))")
        return out_path

    written = [_dump(D, path)]
    # One file per source .mpt as well: each is a different current rung, and a
    # per-rung file is usually what goes straight onto an axis.
    if per_file and "file" in D.columns and D["file"].nunique() > 1:
        stem = os.path.splitext(path)[0]
        for name, g in D.groupby("file"):
            tag = _re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))
            tag = os.path.splitext(tag)[0]
            j = g["j_mA_cm2"].median() if "j_mA_cm2" in g else np.nan
            written.append(_dump(
                g, f"{stem}__{tag}.txt",
                extra_head=(f"source file    : {name}",
                            f"median j       : {j:.2f} mA/cm2"
                            if np.isfinite(j) else ""),
                drop_text=True))
    return written


def write_drt_text(summaries, path, lam, per_decade, extend_decades,
                   deriv_order, backend, log_fn=print):
    """Text companion to the 81 DRT figures, including the Re/Im consistency
    check that is the whole point of computing the three variants."""
    L = _hdr("DRT FROM THE REAL PART, THE IMAGINARY PART, AND BOTH",
             drt_method_lines(lam, per_decade, extend_decades, deriv_order) + [
              f"made with: {backend}",
              "gamma is gamma(ln tau) in Ohm; R_pol = integral gamma d ln tau",
              "",
              "  R_inf IS NaN FOR THE Im-ONLY INVERSION BY CONSTRUCTION:",
              "  R_inf does not appear in Im(Z), so the imaginary part carries no",
              "  information about it.  It is not missing data and must not be",
              "  filled in from the high-frequency intercept.  R_pol, being an",
              "  integral of gamma, IS comparable across all three."])
    for part in DRT_PARTS:
        Sm = summaries.get(part)
        if Sm is None or Sm.empty:
            continue
        L.append(f"  PART = {part.upper()}   ({len(Sm)} spectra)")
        L.append(f"  {'quantity':<22}{'median':>12}{'min':>12}{'max':>12}")
        L.append("  " + "-" * (_W - 4))
        for col, lab in (("R_inf_Ohm", "R_inf (Ohm)"),
                         ("R_pol_Ohm", "R_pol (Ohm)"),
                         ("rmsd_pct", "fit residual (%)"),
                         ("out_of_band_pct", "out-of-band (%)"),
                         ("n_peaks", "peaks found")):
            if col not in Sm.columns or not np.isfinite(
                    pd.to_numeric(Sm[col], errors="coerce")).any():
                continue
            v = pd.to_numeric(Sm[col], errors="coerce")
            L.append(f"  {lab:<22}{_fmt_num(v.median(), 12, 4)}"
                     f"{_fmt_num(v.min(), 12, 4)}{_fmt_num(v.max(), 12, 4)}")
        if "n_inductive_excluded" in Sm.columns:
            L.append(f"  inductive points excluded per spectrum: median "
                     f"{int(pd.to_numeric(Sm.n_inductive_excluded).median())}")
        L.append("")

    # ---- the consistency check --------------------------------------------
    have = [p for p in DRT_PARTS if summaries.get(p) is not None
            and not summaries[p].empty]
    if len(have) > 1:
        L.append("  Re / Im CONSISTENCY")
        L.append("  The three inversions share one gamma, so R_pol should track")
        L.append("  together.  A CONSTANT offset is systematic (regularisation or")
        L.append("  band-edge); an offset that OPENS with time is evidence the")
        L.append("  spectrum is not stationary and the DRT is fitting drift.")
        L.append("")
        base = summaries[have[0]]
        L.append(f"  {'pair':<20}{'mean diff %':>14}{'sd of diff %':>15}"
                 f"{'trend %/day':>14}")
        L.append("  " + "-" * (_W - 4))
        for i in range(len(have)):
            for j2 in range(i + 1, len(have)):
                a, b = summaries[have[i]], summaries[have[j2]]
                n = min(len(a), len(b))
                if n < 3:
                    continue
                ra = pd.to_numeric(a.R_pol_Ohm, errors="coerce").to_numpy()[:n]
                rb = pd.to_numeric(b.R_pol_Ohm, errors="coerce").to_numpy()[:n]
                t = pd.to_numeric(a.elapsed_h, errors="coerce").to_numpy()[:n]
                d = 100 * (ra - rb) / np.where(rb != 0, rb, np.nan)
                ok = np.isfinite(d) & np.isfinite(t)
                slope = (np.polyfit(t[ok], d[ok], 1)[0] * 24
                         if ok.sum() > 3 else np.nan)
                L.append(f"  {have[i] + ' vs ' + have[j2]:<20}"
                         f"{_fmt_num(np.nanmean(d), 14, 2)}"
                         f"{_fmt_num(np.nanstd(d), 15, 2)}"
                         f"{_fmt_num(slope, 14, 2)}")
        L.append("")
    L.append("  PER-SPECTRUM VALUES are in 907_DRT_*_summary.csv;")
    L.append("  the full gamma curves are in 907_DRT_*_spectra_long.csv.")
    L.append("=" * _W)
    return _write_text(path, L, log_fn)


def write_ecm_text(fits, path, area_cm2, area_norm, log_fn=print):
    """601_ECM_fit_table.txt: every fitted parameter of the selected spectra."""
    k = float(area_cm2) if area_norm else 1.0
    unit = "Ohm cm2" if area_norm else "Ohm"
    L = _hdr("ECM FIT — MEASURED DATA vs FIT",
             [f"model: Z = R_s + jwL + SUM_k R_k / (1 + R_k Q_k (jw)^n_k)",
              f"resistances below are in {unit} (area = {area_cm2} cm2)",
              "chi is the modulus-weighted RMS residual, in per cent",
              "",
              "  Arcs are NOT assigned to named processes.  A fit reproduces a",
              "  spectrum; it does not identify what produced it.  Assignment",
              "  requires an independent handle (operating-point dependence,",
              "  a reference electrode, a deliberate perturbation)."])
    if not fits:
        L += ["  no ECM fit available", "=" * _W]
        return _write_text(path, L, log_fn)
    L.append(f"  {'loop':>6}{'t_min':>9}{'R_s':>10}{'R_pol':>10}{'n_arcs':>8}"
             f"{'chi_%':>8}  fit source")
    L.append("  " + "-" * (_W - 4))
    for it in fits:
        f_ = it["fit"]
        L.append(f"  {it['loop']:6d}{_fmt_num(it.get('t_min'), 9, 1)}"
                 f"{_fmt_num(f_['R_s'] * k, 10, 4)}"
                 f"{_fmt_num(sum(a[0] for a in f_['arcs']) * k, 10, 4)}"
                 f"{f_['n_arcs']:8d}{_fmt_num(f_['rmsd_pct'], 8, 2)}  "
                 f"{f_.get('source', '?')}")
    L.append("")
    L.append("  PER-ARC PARAMETERS")
    L.append(f"  {'loop':>6}{'arc':>5}{'R':>11}{'Q':>13}{'n':>7}"
             f"{'tau_s':>13}{'f_char_Hz':>13}")
    L.append("  " + "-" * (_W - 4))
    for it in fits:
        f_ = it["fit"]
        for i, (R, Q, n) in enumerate(f_["arcs"], 1):
            tau = (R * Q) ** (1.0 / n) if (R > 0 and Q > 0 and n > 0) else np.nan
            fc = 1.0 / (2 * np.pi * tau) if tau and np.isfinite(tau) and tau > 0 else np.nan
            L.append(f"  {it['loop']:6d}{i:5d}{_fmt_num(R * k, 11, 4)}"
                     f"{Q:13.4e}{_fmt_num(n, 7, 3)}{tau:13.4e}{fc:13.4e}")
        nb = f_.get("n_inductive_excluded", 0)
        if nb:
            L.append(f"  {'':6}{'':5}  ({nb} inductive point(s) excluded from "
                     f"this fit: a no-L model cannot represent them)")
    L.append("")
    L.append("=" * _W)
    return _write_text(path, L, log_fn)


def write_panels_text(series, fits, cond_names, bars, path, area_cm2,
                      area_norm, two_electrode, log_fn=print):
    """Text companion to 507_three_electrode_panels."""
    k = float(area_cm2) if area_norm else 1.0
    unit = "Ohm cm2" if area_norm else "Ohm"
    notes = [f"resistances in {unit} (area = {area_cm2} cm2)",
             "panel a = anode (CE), b = cathode (WE), c = total cell, d = R_ct bars"]
    if two_electrode:
        notes += ["",
                  "  THIS DATASET IS TWO-ELECTRODE.  Panels (a) and (b) are empty",
                  "  because EC-Lab wrote no reference-strip columns; the cathode",
                  "  and anode halves are absent from the file and cannot be",
                  "  recovered.  The spectrum shown in (c) is the whole cell."]
    L = _hdr("THREE-ELECTRODE PANELS — SOURCE VALUES", notes)
    L.append("  SPECTRA PLOTTED")
    L.append(f"  {'panel':<14}{'condition':<12}{'cycle':>7}{'t_h':>9}"
             f"{'I_mA':>10}{'n_freq':>8}{'Z_re range':>22}")
    L.append("  " + "-" * (_W - 4))
    pnames = {"ce": "a anode", "we": "b cathode", "full": "c total cell"}
    for (w, cond), (f_, Z, m) in sorted(series.items(), key=lambda x: (x[0][0], x[0][1])):
        rng = f"{Z.real.min() * k:.3f} .. {Z.real.max() * k:.3f}"
        L.append(f"  {pnames.get(w, w):<14}{cond:<12}"
                 f"{int(m.get('cycle', 0)):7d}{_fmt_num(m.get('elapsed_h'), 9, 2)}"
                 f"{_fmt_num(m.get('I_mA'), 10, 1)}{f_.size:8d}{rng:>22}")
    L.append("")
    L.append("  ECM FIT PER PANEL")
    L.append(f"  {'panel':<14}{'condition':<12}{'R_s':>10}{'n_arcs':>8}"
             f"{'R_ct(sum)':>12}{'chi_%':>8}")
    L.append("  " + "-" * (_W - 4))
    for (w, cond), ft in sorted(fits.items(), key=lambda x: (x[0][0], x[0][1])):
        if ft is None:
            continue
        L.append(f"  {pnames.get(w, w):<14}{cond:<12}"
                 f"{_fmt_num(ft['R_s'] * k, 10, 4)}{ft['n_arcs']:8d}"
                 f"{_fmt_num(sum(a[0] for a in ft['arcs']) * k, 12, 4)}"
                 f"{_fmt_num(ft['rmsd_pct'], 8, 2)}")
    L.append("")
    L.append("  PANEL (d) BAR VALUES")
    if bars is None or bars.empty:
        L.append("    none")
    else:
        L.append(f"  {'condition':<12}{'quantity':<34}{'value':>12}  source")
        L.append("  " + "-" * (_W - 4))
        for _, r in bars.iterrows():
            L.append(f"  {str(r['condition']):<12}{str(r['quantity'])[:33]:<34}"
                     f"{_fmt_num(r.get('value_Ohm_cm2' if area_norm else 'value_Ohm'), 12, 4)}"
                     f"  {r.get('source', '')}")
        if any("UNASSIGNED" in str(q) for q in bars["quantity"]):
            L.append("")
            L.append("  UNASSIGNED means the arc was NOT attributed to an electrode.")
            L.append("  A total-cell fit alone does not say which arc belongs to")
            L.append("  which half; that needs half-cell spectra to match time")
            L.append("  constants against.  Naming them anyway would be a guess")
            L.append("  presented as a measurement.")
    L.append("")
    L.append("=" * _W)
    return _write_text(path, L, log_fn)


# ═════════════════════════════════════════════════════════════════
#  9.  LOOP-SERIES EXPORT: MEASURED IMPEDANCE + ITS FIT, PER CHANNEL
# ═════════════════════════════════════════════════════════════════
def channel_loops(frames, which="full", t0=None, current_mA=None,
                  current_tol=0.15, drop_negative_re=True, log_fn=print):
    """Per-cycle spectra for ONE electrode channel, with experimental time.

    `which` is "we" (cathode side), "ce" (anode side) or "full" (cell).  On a
    TWO-electrode run the WE columns are the cell, so "full" reads them and
    "we"/"ce" correctly return nothing -- the same remap the panel figure uses,
    so the two cannot disagree about which channel a spectrum belongs to.

    Negative-Re points are dropped by default.  On the CE this is the
    reference-strip artefact: negative real impedance is unphysical for a
    passive element, violates Kramers-Kronig, and any fit or inversion asked to
    reproduce it will invent structure.

    Returns (loops, meta) shaped like geis_loops, with a `datetime` column on
    every loop so the result is drop-in for edra_eis_drt.analyse_loops.
    """
    avail = electrode_channels(frames)
    two_electrode = avail.get("we") and not avail.get("ce")
    src = which
    if two_electrode:
        if which == "full":
            src = "we"                 # the cell lives in the WE columns
        elif which in ("we", "ce"):
            return [], pd.DataFrame()  # genuinely absent, do not fabricate
    cols = ELECTRODES[src]

    loops, meta = [], []
    n_neg = 0
    for name, df in (frames or {}).items():
        if cols["re"] not in df.columns:
            continue
        sweep, _ = _split_sweep_hold(df)
        if sweep.empty:
            continue
        cyc = (_num(sweep["cycle number"]).to_numpy(float)
               if "cycle number" in sweep.columns else np.ones(len(sweep)))
        for cv in sorted(set(cyc[np.isfinite(cyc)])):
            sub = sweep[cyc == cv]
            f = _num(sub["freq/Hz"]).to_numpy(float)
            re_ = _num(sub[cols["re"]]).to_numpy(float)
            im_ = (_num(sub[cols["im"]]).to_numpy(float)
                   if cols["im"] in sub.columns else np.full(len(sub), np.nan))
            k = np.isfinite(f) & np.isfinite(re_) & np.isfinite(im_) & (f > 0)
            if drop_negative_re:
                n_neg += int((k & (re_ < 0)).sum())
                k &= re_ >= 0
            if k.sum() < 10:
                continue
            g = pd.DataFrame({"freq/Hz": f[k], "Re(Z)/Ohm": re_[k],
                              "-Im(Z)/Ohm": im_[k], "Im(Z)/Ohm": -im_[k]})
            if "datetime" in sub.columns:
                g["datetime"] = pd.to_datetime(
                    sub["datetime"], errors="coerce").to_numpy()[k]
            elif "time/s" in sub.columns:
                ts = _num(sub["time/s"]).to_numpy(float)[k]
                base = pd.Timestamp(t0) if t0 is not None else pd.Timestamp("1970-01-01")
                g["datetime"] = base + pd.to_timedelta(np.nan_to_num(ts, nan=0.0),
                                                       unit="s")
            loops.append(g)
            I = _current_mA(sub)
            ts = _num(sub.get("time/s", pd.Series(np.nan, index=sub.index))).to_numpy(float)[k]
            meta.append(dict(file=name, cycle=int(cv), channel=which,
                             I_mA=float(np.nanmedian(I)) if I.size else np.nan,
                             time_s=float(np.nanmedian(ts)) if ts.size else np.nan,
                             datetime=(g["datetime"].iloc[0]
                                       if "datetime" in g.columns else pd.NaT),
                             elapsed_h=float(np.nanmedian(_elapsed_h(sub, t0)[k]))))
    M = pd.DataFrame(meta)

    if loops and current_mA is not None and not M.empty \
            and np.isfinite(M["I_mA"]).any():
        cur = np.abs(M["I_mA"].to_numpy(float))
        if isinstance(current_mA, str) and current_mA.lower() == "hold":
            grp = np.round(cur, 0)
            vals, counts = np.unique(grp[np.isfinite(grp)], return_counts=True)
            target = float(vals[int(np.argmax(counts))])
        elif isinstance(current_mA, str) and current_mA.lower() == "max":
            target = float(np.nanmax(cur))
        elif isinstance(current_mA, str) and current_mA.lower() == "all":
            target = None
        else:
            target = float(abs(current_mA))
        if target is not None:
            sel = np.isfinite(cur) & (np.abs(cur - target) <= current_tol * max(target, 1e-9))
            if 3 <= sel.sum() < len(loops):
                loops = [g for g, kk in zip(loops, sel) if kk]
                M = M.loc[sel].reset_index(drop=True)

    if loops:
        msg = f"   [export] {which.upper()}: {len(loops)} loop(s)"
        if two_electrode and which == "full":
            msg += "  (from the two-electrode WE columns = whole cell)"
        if n_neg:
            msg += f", {n_neg} negative-Re point(s) removed"
        log_fn(msg)
    return loops, M


def fit_loops(loops, meta, acfg=None, ecm_df=None, fitter=None, log_fn=print):
    """Fit every loop; which fitter is used is a stated choice, not an accident.

    Two routes, and they are NOT equivalent in cost:

      "pipeline"  edra_eis_drt.analyse_loops -- the authoritative fit, identical
                  to what the 604 tables report, but it re-runs a DRT with
                  lambda selection per spectrum.  Measured here at ~1.2 s per
                  loop, i.e. about 8 minutes for a 405-loop hold.
      "local"     this module's fit_ecm, DRT-seeded.  Measured at ~0.10 s per
                  loop (~40 s for the same 405) and, on this data, a slightly
                  LOWER residual.  It is a different optimiser with different
                  bounds, so its numbers can differ from the tables in the last
                  significant figure.

    "auto" (the default) uses the pipeline route while the loop count is small
    enough for it to be cheap and switches to local beyond that, logging the
    switch.  A silent eight-minute stall inside an export step is worse than a
    stated approximation, and whichever route ran is written into the header of
    every file produced, so a series can always be traced back to its fitter.

    `ecm_df` short-circuits both: if a table is supplied whose loop count
    matches, its parameters are used directly and nothing is refitted.
    """
    n = len(loops)
    # A caller-supplied table wins: no refit can be more consistent than the
    # numbers the rest of the run already used.
    if ecm_df is not None and not getattr(ecm_df, "empty", True) \
            and "loop" in getattr(ecm_df, "columns", []) \
            and int(ecm_df["loop"].max()) >= n:
        fits = []
        for i in range(n):
            row = ecm_df.loc[ecm_df["loop"] == i + 1]
            if row.empty:
                fits.append(None)
                continue
            r = row.iloc[0]
            arcs, k = [], 1
            while f"R{k}" in r.index and np.isfinite(r.get(f"R{k}", np.nan)):
                arcs.append((float(r[f"R{k}"]), float(r.get(f"Q{k}", np.nan)),
                             float(r.get(f"n{k}", np.nan))))
                k += 1
            fits.append(dict(R_s=float(r.get("R_s", np.nan)),
                             L_H=float(r.get("L_H", np.nan)),
                             arcs=arcs, n_arcs=len(arcs)) if arcs else None)
        return fits, "supplied ECM table (no refit)"

    if fitter is None:
        fitter = str(_cfg("EXPORT_EIS_LOOPS_FITTER", "auto")).lower()
    cap = int(_cfg("EXPORT_EIS_LOOPS_PIPELINE_MAX", 60))
    if fitter == "auto":
        fitter = "pipeline" if n <= cap else "local"
        if fitter == "local":
            log_fn(f"   [export] {n} loops > {cap}: using the local ECM fitter "
                   f"(~{0.10 * n:.0f} s, vs ~{1.2 * n / 60:.0f} min for the "
                   f"pipeline fit). Set EXPORT_EIS_LOOPS_FITTER='pipeline' to "
                   f"force the authoritative route.")

    fits, source = [], "edra_electrode_export.fit_ecm (local)"
    if fitter == "pipeline":
      try:
        import edra_eis_drt as _drt
        dts = (meta["datetime"] if "datetime" in getattr(meta, "columns", [])
               else pd.Series([pd.NaT] * len(loops)))
        mini = {"geis_loops": loops, "geis_df": pd.DataFrame({"datetime": dts})}
        df_ecm, drt_list, _, _ = _drt.analyse_loops(mini, acfg)
        if df_ecm is not None and not getattr(df_ecm, "empty", True):
            source = "edra_eis_drt.analyse_loops (pipeline ECM)"
            for i, g in enumerate(loops):
                row = df_ecm.loc[df_ecm["loop"] == i + 1]
                if row.empty:
                    fits.append(None)
                    continue
                r = row.iloc[0]
                arcs, k = [], 1
                while f"R{k}" in r.index and np.isfinite(r.get(f"R{k}", np.nan)):
                    arcs.append((float(r[f"R{k}"]), float(r.get(f"Q{k}", np.nan)),
                                 float(r.get(f"n{k}", np.nan))))
                    k += 1
                fits.append(dict(R_s=float(r.get("R_s", np.nan)),
                                 L_H=float(r.get("L_H", np.nan)),
                                 arcs=arcs, n_arcs=len(arcs)) if arcs else None)
            return fits, source
      except Exception as ex:
        log_fn(f"   [export] pipeline ECM unavailable ({ex}); fitting locally")

    t_start = datetime.now()
    for j, g in enumerate(loops):
        if n > 100 and j and j % 100 == 0:
            el = (datetime.now() - t_start).total_seconds()
            log_fn(f"   [export] fitted {j}/{n} loops ({el:.0f} s elapsed, "
                   f"~{el / j * (n - j):.0f} s remaining)")
        f = g["freq/Hz"].to_numpy(float)
        Z = g["Re(Z)/Ohm"].to_numpy(float) - 1j * g["-Im(Z)/Ohm"].to_numpy(float)
        try:
            drt = compute_drt(f, Z, part="combined")
        except Exception:
            drt = None
        try:
            ft = fit_ecm(f, Z, n_arcs=_cfg("EIS_ECM_N_ARCS", "auto"), drt=drt,
                         max_arcs=_cfg("EIS_ECM_MAX_ARCS", 5))
        except Exception:
            ft = None
        fits.append(dict(R_s=ft["R_s"], L_H=ft.get("L_H", np.nan),
                         arcs=ft["arcs"], n_arcs=ft["n_arcs"]) if ft else None)
    return fits, source


def export_eis_loops(loops, meta, out_dir, label="cell", acfg=None,
                     area_cm2=5.0, t0=None, ecm_df=None, log_fn=print) -> dict:
    """Loop-series text export: every spectrum, its fit, and its time.

    Two files per channel:
      501_EIS_loops_<label>.txt        one row per frequency per loop -- the
                                      measured Re/-Im, the fitted Re/-Im, and
                                      the residual, with the loop's elapsed
                                      time on every row so a subset can be
                                      pulled out without a second lookup
      501_EIS_loops_<label>_index.txt  one row per loop: time, current, R_s,
                                      R_pol, n_arcs and fit residual

    Both are fully numeric with a self-describing header, same convention as
    the V-I trace.  Loops are numbered 1..N in time order within the channel.
    """
    if not loops:
        log_fn(f"   [export] no loops for '{label}' — nothing to write")
        return {}
    fits, fit_source = fit_loops(loops, meta, acfg, ecm_df=ecm_df, log_fn=log_fn)

    el = (meta["elapsed_h"].to_numpy(float) if "elapsed_h" in getattr(meta, "columns", [])
          else np.full(len(loops), np.nan))
    cyc = (meta["cycle"].to_numpy(float) if "cycle" in getattr(meta, "columns", [])
           else np.arange(1, len(loops) + 1, dtype=float))
    cur = (meta["I_mA"].to_numpy(float) if "I_mA" in getattr(meta, "columns", [])
           else np.full(len(loops), np.nan))
    tsec = (meta["time_s"].to_numpy(float) if "time_s" in getattr(meta, "columns", [])
            else np.full(len(loops), np.nan))
    k = float(area_cm2)

    rows, idx = [], []
    for i, g in enumerate(loops):
        f = g["freq/Hz"].to_numpy(float)
        Zd = g["Re(Z)/Ohm"].to_numpy(float) - 1j * g["-Im(Z)/Ohm"].to_numpy(float)
        ft = fits[i] if i < len(fits) else None
        if ft is not None:
            Zf = ecm_impedance(f, ft["R_s"], ft.get("L_H", np.nan), ft["arcs"])
            den = np.abs(Zd)
            res = np.where(den > 0, 100.0 * np.abs(Zf - Zd) / den, np.nan)
            # Which points the ECM actually fitted.  When no inductance term
            # was fitted, the inductive points were EXCLUDED from the fit --
            # a purely capacitive model cannot represent them.  Scoring chi
            # over them anyway charges the fit for data it never claimed, and
            # turns a ~1 % fit into a ~30 % one; that number then looks like a
            # bad fit rather than what it is, an accounting error.
            in_fit = np.ones(f.shape, float)
            if not np.isfinite(ft.get("L_H", np.nan)):
                in_fit[Zd.imag > 0] = 0.0
            m = in_fit > 0
            chi = (float(np.sqrt(np.nanmean((res[m] / 100.0) ** 2))) * 100
                   if m.any() else np.nan)
            R_pol = float(sum(a[0] for a in ft["arcs"]))
        else:
            Zf = np.full(f.shape, np.nan + 0j)
            res = np.full(f.shape, np.nan)
            in_fit = np.zeros(f.shape, float)
            chi, R_pol = np.nan, np.nan
        n = f.size
        rows.append(np.column_stack([
            np.full(n, i + 1), np.full(n, cyc[i]), np.full(n, el[i]),
            np.full(n, el[i] * 60.0), f,
            Zd.real, -Zd.imag, Zf.real, -Zf.imag,
            Zd.real * k, -Zd.imag * k, Zf.real * k, -Zf.imag * k, res, in_fit]))
        idx.append([i + 1, cyc[i], el[i], el[i] * 60.0, tsec[i], cur[i],
                    (ft["R_s"] if ft else np.nan),
                    (ft["R_s"] * k if ft else np.nan),
                    R_pol, R_pol * k if np.isfinite(R_pol) else np.nan,
                    (ft["n_arcs"] if ft else 0), chi, n,
                    float(n - int(in_fit.sum()))])

    A = np.vstack(rows)
    I = np.array(idx, float)
    n_ok = int(np.sum([f_ is not None for f_ in fits]))

    common = [
        f"# channel        : {label}",
        f"# fit source     : {fit_source}",
        f"# ECM model      : Z = R_s + jwL + SUM_k R_k / (1 + R_k Q_k (jw)^n_k)",
        f"# electrode area : {area_cm2} cm2  (Ohm_cm2 columns = Ohm * area)",
        f"# loops          : {len(loops)}  ({n_ok} with a usable fit)",
        f"# elapsed_h      : hours since the start of the whole experiment",
        "#                   -- loops are numbered 1..N in time order WITHIN",
        "#                      this channel, so loop numbers are not comparable",
        "#                      across channels; compare on elapsed_h instead",
        "# fit columns are NaN for any loop whose ECM fit failed",
        "# all columns numeric; columns are TAB separated",
    ]

    def _dump(arr, path, names, extra):
        cm = ["# " + extra[0]] + common + [f"# {x}" for x in extra[1:]]
        n_head = len(cm) + 2
        cm.insert(1, f"# header lines: {n_head}   ->   "
                     f"np.loadtxt(path, skiprows={n_head})")
        L = cm + ["\t".join(names)]
        for r in arr:
            L.append("\t".join("nan" if not np.isfinite(v) else
                               (f"{v:.0f}" if nm in ("loop", "cycle", "n_arcs",
                                                     "n_points")
                                else f"{v:.6g}")
                               for v, nm in zip(r, names)))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        log_fn(f"   [done] {os.path.basename(path)}  ({len(arr)} row(s))")
        return path

    out = {}
    out["spectra"] = _dump(
        A, os.path.join(out_dir, f"501_EIS_loops_{label}.txt"),
        ["loop", "cycle", "elapsed_h", "t_min", "freq_Hz",
         "Re_Z_data_Ohm", "minusIm_Z_data_Ohm",
         "Re_Z_fit_Ohm", "minusIm_Z_fit_Ohm",
         "Re_Z_data_Ohm_cm2", "minusIm_Z_data_Ohm_cm2",
         "Re_Z_fit_Ohm_cm2", "minusIm_Z_fit_Ohm_cm2", "residual_pct", "in_fit"],
        ("impedance loop series: measured spectrum and its ECM fit",
         "residual_pct = 100 * |Z_fit - Z_data| / |Z_data|, per point",
         "in_fit = 1 if the point entered the ECM fit, 0 if excluded.",
         "  Inductive points (Im(Z) > 0) are excluded when no L term was",
         "  fitted: a capacitive model cannot represent them.  They are still",
         "  written here -- they are real data -- but chi_pct in the index is",
         "  computed over in_fit == 1 only, so the residual is not inflated by",
         "  points the fit never claimed to reproduce."))
    out["index"] = _dump(
        I, os.path.join(out_dir, f"501_EIS_loops_{label}_index.txt"),
        ["loop", "cycle", "elapsed_h", "t_min", "time_s", "I_mA",
         "R_s_Ohm", "R_s_Ohm_cm2", "R_pol_Ohm", "R_pol_Ohm_cm2",
         "n_arcs", "chi_pct", "n_points", "n_excluded"],
        ("impedance loop index: one row per loop",
         "chi_pct is the RMS fractional residual over the FITTED points only",
         "n_excluded counts points left out of the fit (inductive, no L term)",
         "R_pol is the sum of the fitted arc resistances"))
    return out
