"""State, cached look-ups and small layout helpers shared by the app pages."""
from __future__ import annotations

import json
import os
from datetime import datetime
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from edra import __version__, config, data_check, datasets, products as PR, runner
from edra.run_files import named
from edra.schema import CHOICES, LABELS, PATH_KEYS, SECTIONS, SPECTRUM_SELECTORS
from edra.util import as_text, in_average

ss = st.session_state
ASSETS = Path(__file__).parent / "assets"

CSS = """
<style>
/* tighter top spacing, calmer headings */
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
/* metric cards */
div[data-testid="stMetric"] {
  background: var(--secondary-background-color, #F1F5F5);
  border: 1px solid rgba(6, 46, 58, 0.10); border-radius: 0.6rem;
  padding: 0.7rem 0.9rem;
}
div[data-testid="stMetricLabel"] p {font-size: 0.82rem; opacity: 0.8;}
/* step chips on the overview page */
.step {border: 1px solid rgba(6,46,58,.14); border-radius: .6rem; padding: .8rem 1rem;
       height: 100%; background: #fff;}
.step .n {font-size: .78rem; font-weight: 600; letter-spacing: .04em; opacity: .65;}
.step .t {font-size: 1.05rem; font-weight: 600; margin: .15rem 0 .35rem 0;}
.step .s {font-size: .88rem;}
.ok {color: #1E7B4F;} .warn {color: #A15C00;} .todo {color: #6B7280;}
.subtle {color: #4A626B; font-size: 0.92rem;}
/* the four-step bar at the top of the workflow pages */
.stepn {font-size: .72rem; font-weight: 600; letter-spacing: .05em; opacity: .6;
        border-top: 3px solid transparent; padding-top: .2rem; margin: -0.2rem 0 -0.2rem 0;}
.stepn.here {color: #017D69; opacity: 1; border-top-color: #019C83;}
.steps {font-size: .82rem; margin: -0.3rem 0 .35rem 0;}
.pill {display: inline-block; padding: .05rem .5rem; border-radius: 1rem; font-size: .78rem;
       background: #E3F4F0; color: #016B5B; margin-right: .3rem;}
.pill.star {background: #FFF4D6; color: #8A5A00;}
/* larger navigation: icons and page names in the sidebar */
[data-testid="stSidebarNavLink"] {padding-top: .42rem; padding-bottom: .42rem;}
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {font-size: 1.5rem; margin-right: .15rem;}
[data-testid="stSidebarNavLink"] span {font-size: 1.04rem;}
[data-testid="stNavSectionHeader"] {font-size: .86rem;}
/* larger icons on buttons, links to pages, tabs and expanders */
button [data-testid="stIconMaterial"], [data-testid="stPageLink"] [data-testid="stIconMaterial"],
[data-testid="stExpander"] summary [data-testid="stIconMaterial"] {font-size: 1.35rem;}
button[data-baseweb="tab"] p {font-size: 1.04rem;}
/* the explanation of an option on the Help page: as written in default.yaml, line breaks kept */
.opthelp {white-space: pre-wrap; font-size: .93rem; color: #1F3B45; margin: -0.55rem 0 1.0rem 0;
          padding-left: .8rem; border-left: 2px solid #D6E0E1;}
/* captions and help text were small for a text-heavy app */
[data-testid="stCaptionContainer"] {font-size: .92rem;}
</style>
"""


def init() -> None:
    if "cfg" not in ss:
        ss.cfg = config.load()
        ss.source = "default settings"
        ss.gen = 0            # bumped when settings are replaced, to reset the forms
        ss.last_run = None
    st.markdown(CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
#  cached look-ups
# ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def option_help() -> dict:
    return config.option_help()


@st.cache_data(show_spinner=False)
def defaults() -> dict:
    return config.load_defaults()


@st.cache_data(show_spinner="Reading the data files…", ttl=600)
def _inspect(values_json: str) -> data_check.DataReport:
    return data_check.inspect(json.loads(values_json))


@st.cache_data(show_spinner=False, max_entries=12)
def _procedure_png(files: tuple, stamps: tuple, area: float | None) -> bytes | None:
    import ec_procedure                    # engine modules (on the path via edra.data_check)
    import ec_procedure_figure
    return ec_procedure_figure.png(ec_procedure.read(list(files), area_cm2=area), dpi=220)


def procedure_png(rep) -> bytes | None:
    """The schematic of the procedure of the experiment that is open (None if it cannot be drawn)."""
    if not rep.proc or not rep.ec_files:
        return None
    try:
        stamps = tuple(Path(f).stat().st_mtime for f in rep.ec_files)
        return _procedure_png(tuple(rep.ec_files), stamps, rep.proc.get("area_cm2"))
    except Exception:
        return None


def procedure_help(rep) -> str:
    """What the analysis makes of the experiment, for the help of the number card."""
    if not rep.proc:
        return rep.procedure or ""
    plan = rep.proc.get("plan") or {}
    why = _cap(plan.get("why") or "")
    if "set in Settings" in (rep.procedure or ""):
        cell = "half-cell" if rep.procedure.startswith("half") else "full cell"
        # the sentence of the procedure names the cell it would take; say that the setting decides
        why = re.sub(r"^(Half-cell|Full cell) \([^)]*\)", f"{_cap(cell)} (the option Cell in Settings)", why)
    return why


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


DATA_EXTENSIONS = (".xlsx", ".xlsm", ".xls", ".csv", ".txt", ".mpt", ".zip")
DATA_SUBFOLDERS = ("ec", "gc", "electrochemical", "nova")


def folder_stamp(folder) -> list:
    """What the experiment folder holds now: the data files with their size and
    time of last change, and the same for its EC, GC and NOVA sub-folders. The
    data check is repeated when this changes, so a file that was added, renamed
    or replaced while the app is open is seen without pressing a button."""
    out = []
    try:
        with os.scandir(config.resolve_path(folder or ".")) as top:
            for e in top:
                low = e.name.lower()
                if e.is_file() and low.endswith(DATA_EXTENSIONS) and not e.name.startswith(("~$", ".")):
                    s = e.stat()
                    out.append([e.name, s.st_size, int(s.st_mtime)])
                elif e.is_dir() and low in DATA_SUBFOLDERS:
                    with os.scandir(e.path) as sub:
                        inside = [(f.name, f.stat().st_size, int(f.stat().st_mtime))
                                  for f in sub if f.is_file() and f.name.lower().endswith(DATA_EXTENSIONS)]
                    out.append([e.name + "/", len(inside), sum(x[1] for x in inside),
                                max((x[2] for x in inside), default=0)])
    except OSError:
        pass
    return sorted(out, key=str)


def files_json() -> str:
    """Only the options the data check reads (which files are used, the
    catalyst, the cell, the GC calibration), so that it is not repeated after
    every unrelated settings change, and what is in the experiment folder (see
    folder_stamp)."""
    v = {k: ss.cfg.get(k) for k in tuple(SECTIONS["files"]["keys"]) + data_check.ALSO_READ}
    v["_folder_now"] = folder_stamp(v.get("EXPERIMENT_FOLDER"))
    return json.dumps(v, sort_keys=True, default=str)


def open_experiment(folder: str) -> bool:
    """Make `folder` the experiment of this session. The files and the
    potentiostat folder chosen by hand for the previous experiment do not apply
    to another one, so they go back to automatic, and so does an outlet-flow
    value entered because that experiment had no flow file. True if the folder
    changed."""
    folder = str(folder or "").strip().strip('"')
    if folder == (ss.cfg.get("EXPERIMENT_FOLDER") or ""):
        return False
    ss.cfg["EXPERIMENT_FOLDER"] = folder
    for k in config.FILE_KEYS + ("EC_FOLDER", "NOVA_FOLDER", "OUTLET_FLOW_SINGLE_SCCM"):
        ss.cfg[k] = None
    return True


def report() -> data_check.DataReport:
    return _inspect(files_json())


def clear_report() -> None:
    _inspect.clear()


@st.cache_data(show_spinner="Loading the run's tables…", max_entries=4)
def run_datasets(run_dir: str, stamp: float) -> dict:
    return datasets.load_run(Path(run_dir))


def replace_values(values: dict, source: str, notes: list | None = None) -> None:
    """Take the settings of a preset, a file or a run. `notes`: what
    config.load said about options of an earlier version (shown in the sidebar)."""
    # Liquid products belong to an experiment (its liquid_products.yaml), not to
    # a settings file: a list that came with another run's settings must not be
    # applied to the experiment chosen here.
    values = dict(values)
    values["LIQUID_PRODUCTS"] = []
    ss.cfg = values
    ss.source = source
    ss.load_notes = list(notes or [])
    ss.gen += 1


# File locations are not analysis settings: which experiment is open, the files chosen for it,
# and where programs are on this computer (ffmpeg, fonts). A reset leaves them alone, as
# config.diff leaves them out of what counts as a changed option.
KEPT_ON_RESET = tuple(sorted(set(config.PATH_KEYS) - set(config.MANAGED)))


def options_to_reset() -> list[str]:
    """Names of the options a reset would change (those that differ from the defaults)."""
    return [k for k, _, _ in config.diff(ss.cfg, config.load())]


def reset_to_defaults() -> None:
    """Every option back to the default of this version of the app. File
    locations stay: which experiment is open, the files chosen for it, and
    where programs are on this computer."""
    v = config.load()
    for k in KEPT_ON_RESET:
        v[k] = ss.cfg.get(k)
    replace_values(v, "default settings")


def is_halfcell() -> bool:
    return report().procedure.startswith("half-cell")


# ─────────────────────────────────────────────────────────────────
#  runs
# ─────────────────────────────────────────────────────────────────
def runs() -> list[Path]:
    return runner.list_runs()


def run_label(p: Path) -> str:
    """'Example Data · 2026-11-18 00:32' from results/Example Data/2026-11-18_003230."""
    try:
        when = datetime.strptime(p.name, "%Y-%m-%d_%H%M%S").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        when = p.name
    return f"{p.parent.name} · {when}"


def current_run() -> Path | None:
    rs = runs()
    if not rs:
        return None
    want = ss.get("run_sel") or ss.get("last_run")
    for r in rs:
        if want and str(r) == str(want):
            return r
    return rs[0]


def run_info(run: Path) -> dict:
    p = run / "run_info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


# notes on a run: {"final": bool, "note": str}, kept in the run folder
def run_note(run: Path) -> dict:
    p = Path(run) / "run_notes.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, json.JSONDecodeError):
        d = {}
    return {"final": bool(d.get("final")), "note": str(d.get("note") or "")}


def set_run_note(run: Path, **kw) -> None:
    d = run_note(run)
    d.update(kw)
    (Path(run) / "run_notes.json").write_text(json.dumps(d, indent=2), encoding="utf-8")


def run_title(p: Path) -> str:
    """run_label with a star for a run marked final."""
    return ("★ " if run_note(p)["final"] else "") + run_label(p)


def parts_left_out(run: Path) -> list[str]:
    """Parts of the analysis a run did not make (a custom run; [] for a normal one)."""
    try:
        import analysis_parts as AP                 # engine module (on the path via edra.data_check)
        got = AP.normalise(config.load(Path(run) / "settings_used.yaml").get("ANALYSE"))
        return [k for k in AP.PARTS if k not in got]
    except Exception:
        return []


def experiment_folder_of(run: Path) -> Path | None:
    """The experiment folder a run was made from (None if it is gone)."""
    try:
        v = config.load(Path(run) / "settings_used.yaml")
        f = config.resolve_path(v.get("EXPERIMENT_FOLDER") or "")
        return f if f.is_dir() else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────
#  small things the app remembers between starts
# ─────────────────────────────────────────────────────────────────
STATE_FILE = runner.RESULTS_DIR / "_app_state.json"


def _state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def recent_folders() -> list[str]:
    return [f for f in _state().get("recent_folders", []) if Path(f).is_dir()
            or (config.PROJECT_ROOT / f).is_dir()]


def remember_folder(folder: str) -> None:
    folder = str(folder).strip()
    if not folder:
        return
    d = _state()
    rec = [folder] + [f for f in d.get("recent_folders", []) if f != folder]
    if rec[:12] == d.get("recent_folders"):
        return
    d["recent_folders"] = rec[:12]
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except OSError:
        pass


# ─────────────────────────────────────────────────────────────────
#  the system's own folder / file dialog
# ─────────────────────────────────────────────────────────────────
# The app runs on the user's computer, so "Browse" can show that computer's
# dialog. It is opened by a separate process (the page keeps its own state),
# and by more than one method: if the first cannot open a dialog, the next is
# tried, and if none can, the reason is returned so the page can show it.
PICK_TIMEOUT_S = 900
_MARK = "PICKED:"

_TK_DIALOG = r"""
import json, sys
import tkinter as tk
from tkinter import filedialog
kind, start, title = sys.argv[1], sys.argv[2], sys.argv[3]
exts = [e for e in sys.argv[4].split(";") if e]
root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)    # the dialog belongs to this window, so it opens above the browser
except tk.TclError:
    pass
root.update()
root.lift()
root.focus_force()
opts = dict(parent=root, title=title)
if start:
    opts["initialdir"] = start
if kind == "folder":
    got = filedialog.askdirectory(mustexist=True, **opts)
else:
    types = ([("Data files", " ".join("*" + e for e in exts))] if exts else []) + [("All files", "*.*")]
    got = filedialog.askopenfilename(filetypes=types, **opts)
root.destroy()
sys.stdout.write("PICKED:" + json.dumps(got if isinstance(got, str) else ""))
"""

# Windows without a working tkinter: the dialogs of Windows Forms. Texts come in
# through the environment, so nothing has to be quoted inside the script.
_POWERSHELL_DIALOG = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.Opacity = 0
$owner.Width = 1
$owner.Height = 1
$owner.StartPosition = 'CenterScreen'
$owner.Show()
$owner.Activate()
if ($env:CO2APP_PICK_KIND -eq 'folder') {
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = $env:CO2APP_PICK_TITLE
    $dlg.ShowNewFolderButton = $false
    if ($env:CO2APP_PICK_START) { $dlg.SelectedPath = $env:CO2APP_PICK_START }
    $result = $dlg.ShowDialog($owner)
    $picked = $dlg.SelectedPath
} else {
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = $env:CO2APP_PICK_TITLE
    $dlg.Filter = $env:CO2APP_PICK_FILTER
    if ($env:CO2APP_PICK_START) { $dlg.InitialDirectory = $env:CO2APP_PICK_START }
    $result = $dlg.ShowDialog($owner)
    $picked = $dlg.FileName
}
$owner.Close()
if ($result -ne [System.Windows.Forms.DialogResult]::OK) { $picked = '' }
[Console]::Out.Write('PICKED:' + [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($picked)))
"""


def _dialog_methods() -> list[str]:
    import importlib.util
    import shutil
    import sys
    tk = ["tk"] if importlib.util.find_spec("tkinter") is not None else []
    if sys.platform.startswith("win"):
        return tk + ["powershell"]
    if sys.platform == "darwin":
        return ["osascript"] + tk
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return []
    return tk + [m for m in ("zenity", "kdialog") if shutil.which(m)]


def can_browse() -> bool:
    """A folder or file dialog can be shown (the app runs on this computer's desktop)."""
    return bool(_dialog_methods())


def _run_dialog(method: str, kind: str, start: str, title: str, extensions: tuple[str, ...]) -> tuple[str, str]:
    """One attempt: ("ok", path), ("cancel", "") or ("error", why)."""
    import base64
    import subprocess
    import sys
    env, decode = None, "json"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)         # Windows: no console window flashes up
    if method == "tk":
        cmd = [sys.executable, "-c", _TK_DIALOG, kind, start, title, ";".join(extensions)]
    elif method == "powershell":
        stars = ";".join("*" + e for e in extensions)
        env = dict(os.environ, CO2APP_PICK_KIND=kind, CO2APP_PICK_START=start, CO2APP_PICK_TITLE=title,
                   CO2APP_PICK_FILTER=(f"Data files ({stars})|{stars}|" if stars else "") + "All files (*.*)|*.*")
        cmd = ["powershell", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
               base64.b64encode(_POWERSHELL_DIALOG.encode("utf-16-le")).decode("ascii")]
        decode = "base64"
    elif method == "osascript":
        quote = lambda t: '"' + t.replace("\\", "\\\\").replace('"', '\\"') + '"'
        what = "choose folder" if kind == "folder" else "choose file"
        where = f" default location (POSIX file {quote(start)})" if start else ""
        cmd = ["osascript", "-e", 'tell application "System Events" to activate',
               "-e", f'tell application "System Events" to set p to POSIX path of ({what} with prompt {quote(title)}{where})',
               "-e", f'return "{_MARK}" & p']
        decode = "plain"
    elif method == "zenity":
        cmd = ["zenity", "--file-selection", f"--title={title}"] + (["--directory"] if kind == "folder" else []) \
            + ([f"--filename={start.rstrip('/')}/"] if start else [])
        decode = "raw"
    elif method == "kdialog":
        cmd = ["kdialog", "--title", title, "--getexistingdirectory" if kind == "folder" else "--getopenfilename", start or "."]
        decode = "raw"
    else:
        return "error", f"unknown method {method}"
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=PICK_TIMEOUT_S, env=env,
                             creationflags=flags)
    except subprocess.TimeoutExpired:
        return "error", (f"the dialog stayed open for {PICK_TIMEOUT_S // 60} minutes without an answer "
                         "(it may be hidden behind another window)")
    except OSError as e:
        return "error", str(e)
    text, err = (out.stdout or "").strip(), (out.stderr or "").strip()
    if decode == "raw":                               # zenity, kdialog: the path, or exit code 1 on Cancel
        if out.returncode == 0 and text:
            return "ok", text.splitlines()[-1]
        if out.returncode == 1:                       # (their warnings on stderr do not make it a failure)
            return "cancel", ""
        return "error", err.splitlines()[-1] if err else f"exit code {out.returncode}"
    if _MARK not in text:
        if method == "osascript" and "-128" in err:   # "User canceled."
            return "cancel", ""
        last = [ln for ln in err.splitlines() if ln.strip()]
        return "error", last[-1].strip() if last else f"exit code {out.returncode}, no answer"
    got = text.split(_MARK, 1)[1].strip()
    try:
        if decode == "json":
            got = json.loads(got)
        elif decode == "base64":
            got = base64.b64decode(got).decode("utf-8")
    except ValueError as e:
        return "error", f"answer not understood ({e})"
    return ("ok", got) if got else ("cancel", "")


def pick_path(kind: str = "folder", start: str | None = None, title: str | None = None,
              extensions: tuple[str, ...] = ()) -> tuple[str | None, str | None]:
    """Ask for a folder (kind "folder") or a file (kind "file") with the
    system's own dialog. Returns (path, None) when one was chosen, (None, None)
    when the dialog was cancelled, and (None, reason) when no dialog could be
    opened on this computer."""
    title = title or ("Choose the experiment folder" if kind == "folder" else "Choose the file")
    begin = ""
    if start:
        s = config.resolve_path(start)
        s = s if s.is_dir() else s.parent
        begin = str(s) if s.is_dir() else ""
    methods, errors = _dialog_methods(), []
    for method in methods:
        state, value = _run_dialog(method, kind, begin, title, tuple(extensions))
        if state == "ok":
            return os.path.normpath(value), None
        if state == "cancel":
            return None, None
        errors.append(f"{ {'tk': 'tkinter', 'powershell': 'PowerShell'}.get(method, method) }: {value}")
    return None, "; ".join(errors) if errors else "this computer shows no desktop to the app"


def browse_folder(start: str | None = None) -> str | None:
    """Ask for a folder with the system's own dialog. None if cancelled or not possible."""
    return pick_path("folder", start)[0]


LOG_SHOWN = 400_000        # characters of a log shown on a page; the file and the download hold all of it


def run_log(run: Path, key: str, expanded: bool = False) -> None:
    """The log of a run: where it is kept, a download, and the text itself (the
    button on the text copies all of it)."""
    p = Path(run) / "log.txt"
    if not p.is_file():
        return
    text = p.read_text(encoding="utf-8", errors="replace")
    with st.expander("Log of this run", expanded=expanded, icon=":material/receipt_long:"):
        a, b = st.columns([3, 1], vertical_alignment="center")
        a.caption("Everything the analysis said during this run: what it found, every figure and table it "
                  "wrote, and what it left out and why. It is kept with the run as `log.txt`, so it is "
                  "still here after the app is closed. The button at the top right of the text copies it.")
        b.download_button("Download the log", text.encode("utf-8"), mime="text/plain",
                          file_name=f"{Path(run).parent.name}_{Path(run).name}_log.txt",
                          icon=":material/download:", key=f"log_{key}", width="stretch")
        if len(text) > LOG_SHOWN:
            st.caption(f"The log is long: its last part is shown, the download has all of it.")
            text = text[-LOG_SHOWN:]
        st.code(text, language=None, height=420)


def run_stamp(run: Path) -> float:
    p = run / "run_info.json"
    return p.stat().st_mtime if p.is_file() else 0.0


def fe_summary(run: Path) -> dict:
    """Key numbers of a run for the overview cards."""
    figs = run / "figures"
    out = {}
    for name in ("101_FE_calculation.csv", "H_FE_per_GC_point.csv"):
        p = named(figs, name)
        if p.is_file():
            df = pd.read_csv(p)
            fe = df[df["FE_total"].notna()] if "FE_total" in df else df.iloc[0:0]
            out["n_fe"] = len(fe)
            out["n_gc"] = len(df)
            # averages: the points that count (no flag, unless chosen otherwise), as in Compare and the report
            use = fe[in_average(df).loc[fe.index]]
            out["n_used"] = len(use)
            out["products"] = PR.headline_order(df.columns)   # main product first
            out["target"] = PR.target_of(df.columns)
            for c in [f"FE_{k}" for k in out["products"]] + ["FE_total"]:
                if c in use and len(use):
                    out[c] = float(use[c].mean())
                    out[c + "_max"] = float(use[c].max())
            if "datetime" in df and len(fe):
                t = pd.to_datetime(fe["datetime"])
                out["hours"] = (t.max() - t.min()).total_seconds() / 3600
            if "qc_flags" in df:
                fl = as_text(df["qc_flags"])
                out["n_flagged"] = int((fl != "").sum())
                counts: dict[str, int] = {}
                for v in fl:
                    for f in filter(None, v.split(";")):
                        counts[f] = counts.get(f, 0) + 1
                out["flags"] = counts
                if "qc_excluded" in df:
                    out["n_excluded"] = int(df["qc_excluded"].astype(str).str.lower().eq("true").sum())
            break
    return out


# ─────────────────────────────────────────────────────────────────
#  layout
# ─────────────────────────────────────────────────────────────────
def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.markdown(f"<div class='subtle'>{subtitle}</div>", unsafe_allow_html=True)
    st.write("")


STEPS = [("Data", "data", "Choose the experiment"), ("Settings", "settings", "Check the options"),
         ("Run", "run", "Run the analysis"), ("Results", "results", "Look at the results")]


def step_states() -> dict[str, tuple[str, str]]:
    """{step: (state, one line)} with state ok / warn / todo / busy."""
    from edra import batch
    rep = report()
    res = config.check(ss.cfg, check_paths=False)
    run = current_run()
    job = batch.active()
    found = sum(1 for s in rep.sources.values() if s.path or s.files)
    out = {}
    if rep.sources and not rep.errors:
        out["Data"] = ("warn" if rep.warnings else "ok",
                       f"{found} of {len(rep.sources)} instruments"
                       + (f", {len(rep.warnings)} warning(s)" if rep.warnings else ""))
    else:
        out["Data"] = ("todo", "choose the experiment folder")
    n = len(options_to_reset())
    n_err = len(res.errors) + (1 if out["Data"][0] != "todo" and calibration_preview()[1] else 0)
    out["Settings"] = (("warn", f"{n_err} problem(s) to fix") if n_err
                       else ("ok", f"{n} changed from the defaults" if n else "defaults"))
    if job:
        out["Run"] = ("busy", "in progress")
    else:
        out["Run"] = ("ok", "last: " + run_label(run).split(" · ")[1]) if run else ("todo", "not run yet")
    out["Results"] = ("ok", run.parent.name) if run else ("todo", "after a run")
    return out


STEP_ICONS = {"Data": ":material/folder_open:", "Settings": ":material/tune:",
              "Run": ":material/play_circle:", "Results": ":material/bar_chart:"}


def stepbar(pages: dict, here: str) -> None:
    """The four steps of the workflow, with where you are and what is done.
    (Streamlit page links, so moving between steps keeps unsaved settings.)"""
    states = step_states()
    icon = {"ok": "✓", "warn": "!", "todo": "○", "busy": "⟳"}
    cls = {"ok": "ok", "warn": "warn", "todo": "todo", "busy": "warn"}
    for col, (i, (name, _url, _hint)) in zip(st.columns(4), enumerate(STEPS, 1)):
        state, line = states[name]
        with col.container(border=True):
            st.markdown(f"<div class='stepn{' here' if name == here else ''}'>STEP {i}"
                        f"{' · you are here' if name == here else ''}</div>", unsafe_allow_html=True)
            st.page_link(pages[name], label=f"**{name}**", icon=STEP_ICONS[name])
            st.markdown(f"<div class='steps {cls[state]}'>{icon[state]} {line}</div>",
                        unsafe_allow_html=True)


def next_step(pages: dict, key: str, label: str, hint: str = "") -> None:
    """A clear way on at the bottom of a workflow page."""
    st.divider()
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    if hint:
        c1.caption(hint)
    c2.page_link(pages[key], label=label, icon=":material/arrow_forward:", width="stretch")


def run_picker(label: str = "Run") -> Path | None:
    """Choose which run a page shows (the choice is shared by all pages)."""
    rs = runs()
    if not rs:
        return None
    cur = current_run()
    idx = rs.index(cur) if cur in rs else 0
    key = f"run_pick_{ss.get('run_pick_gen', 0)}"

    def chosen() -> None:                # before the page is drawn again, so that the sidebar
        i = ss.get(key)                  # and the steps above the picker name the run chosen
        if isinstance(i, int) and 0 <= i < len(rs):
            ss.run_sel = str(rs[i])

    sel = st.selectbox(label, range(len(rs)), index=idx, format_func=lambda i: run_title(rs[i]),
                       key=key, label_visibility="collapsed", on_change=chosen)
    ss.run_sel = str(rs[sel])
    return rs[sel]


def select_run(run: Path | str) -> None:
    ss.run_sel = ss.last_run = str(run)
    ss.run_pick_gen = ss.get("run_pick_gen", 0) + 1       # the pickers show the new choice


def job_status(pages: dict) -> None:
    """Sidebar: what the background worker is doing, refreshed while it works."""
    from edra import batch
    job = batch.active()
    watching = ss.get("watch_job")
    if job is None and not watching:
        return

    def body() -> None:
        j = batch.active()
        w = ss.get("watch_job")
        if j is None:
            if w:                                   # the job we were watching has ended
                done = batch.get(w) or {}
                ss.watch_job = None
                if done.get("status") == "done" and done.get("run_dir"):
                    select_run(done["run_dir"])
                    st.toast(f"Finished: {Path(done['folder']).name}", icon=":material/check_circle:")
                elif done.get("status") == "failed":
                    st.toast(f"The run of {Path(done.get('folder', '')).name} failed. See the Run page.",
                             icon=":material/error:")
                st.rerun()
            return
        ss.watch_job = j["id"]
        pr = batch.progress(j, tail=1)
        with st.container(border=True):
            st.caption(f"**Running:** {Path(j['folder']).name}" if j["status"] == "running"
                       else f"**Waiting:** {Path(j['folder']).name}")
            st.progress(pr["frac"], text=pr["stage"])
            st.page_link(pages["Run"], label="Show progress", icon=":material/monitoring:")

    st.fragment(run_every=3)(body)()


def sidebar(pages: dict | None = None, page: str = "") -> None:
    """`page`: the title of the page being shown (goes into a problem report)."""
    with st.sidebar:
        if pages:
            job_status(pages)
        folder = ss.cfg.get("EXPERIMENT_FOLDER") or "—"
        run = current_run()
        st.caption(f"Experiment: **{Path(str(folder)).name}**  \n"
                   f"Settings: {ss.source} · {len(options_to_reset())} changed"
                   + (f"  \nRun shown: **{run_title(run).split(' · ')[-1]}** "
                      f"({run.parent.name})" if run else ""))
        if ss.get("load_notes"):               # a file of an earlier version: what was read differently
            st.info("These settings were written for an earlier version:\n"
                    + "\n".join(f"- {n}" for n in ss.load_notes), icon=":material/info:")
        with st.expander("Presets and settings files"):
            presets = config.list_presets()
            choice = st.selectbox("Preset", ["—"] + [p.stem for p in presets],
                                  help="Presets are in config/presets/ and store only the "
                                       "options that differ from the defaults.")
            if st.button("Load preset", disabled=choice == "—", width="stretch"):
                try:
                    said: list[str] = []
                    v = config.load(config.PRESET_DIR / f"{choice}.yaml", notes=said)
                    if not v.get("EXPERIMENT_FOLDER") or choice not in str(ss.source):
                        v["EXPERIMENT_FOLDER"] = v.get("EXPERIMENT_FOLDER") or ss.cfg.get("EXPERIMENT_FOLDER")
                    replace_values(v, f"preset '{choice}'", said)
                    clear_report()
                    st.rerun()
                except config.ConfigError as e:
                    st.error(str(e))
            name = st.text_input("Save current settings as", placeholder="e.g. Ag_500mA_hold")
            if st.button("Save preset", disabled=not name.strip(), width="stretch"):
                safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
                p = config.save(ss.cfg, config.PRESET_DIR / f"{safe}.yaml", only_changes=True,
                                header=f"Preset '{safe}': only options that differ from default.yaml.")
                st.success(f"Saved {p.name}")
            up = st.file_uploader("Open a settings file", type=["yaml", "yml"],
                                  help="e.g. settings_used.yaml of an earlier run, to repeat it.")
            if up is not None and st.button("Use this file", width="stretch"):
                tmp = runner.RESULTS_DIR / "_uploaded_settings.yaml"
                tmp.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(up.getvalue())
                try:
                    said = []
                    replace_values(config.load(tmp, notes=said), f"file '{up.name}'", said)
                    clear_report()
                    st.rerun()
                except config.ConfigError as e:
                    st.error(str(e))
            if st.button("Reset to defaults", width="stretch",
                         help="Every option back to the default of this app version. The "
                              "experiment folder, the files chosen for it and other file "
                              "locations are kept."):
                reset_to_defaults()
                st.rerun()
        if st.button("Report a problem", icon=":material/bug_report:", width="stretch",
                     help="Saves a small report file (no measurement data) and opens a new "
                          "issue on the GitHub page of the app, or an email to whoever looks "
                          "after your copy."):
            report_problem(page)
        st.caption(f"Version {__version__}")


@st.dialog("Report a problem", width="large")
def report_problem(page: str = "") -> None:
    """Describe a problem, save a report file, and open an issue on the GitHub
    page of the app or an email with it (edra/problem_report.py)."""
    from edra import problem_report as PRB
    who, repo = PRB.support(), PRB.repository()
    st.caption("Describe what you did and what went wrong, save the report file, and send it. "
               "The file holds the app version, your computer's system and package versions, "
               "the changed settings, the files found for the experiment and the log of the "
               "run that is open. It holds no measurement data.")
    words = st.text_area("What happened?", height=150, key="problem_words",
                         placeholder="What you clicked, what you expected and what you saw instead. "
                                     "Paste any error text here.")
    try:
        rep = report()
    except Exception:                      # the report must not fail because the data check does
        rep = None
    data = PRB.build(words, dict(ss.cfg), current_run(), rep, page)
    name = PRB.file_name()
    st.download_button("1 · Save the report file", data, file_name=name, mime="application/zip",
                       icon=":material/download:", type="primary", on_click="ignore")
    if repo:
        st.link_button("2 · Open a new issue on GitHub", PRB.issue_link(repo, words, name),
                       icon=":material/open_in_new:")
        st.caption("Your description is filled in; **drag the saved file into the text box of the issue** "
                   "to attach it, then press *Create*. This needs a GitHub account (free), and an issue "
                   "can be read by anyone: look through *What the file contains* below before you post it.")
    if who["email"]:
        st.link_button(f"{'Or email' if repo else '2 · Open an email to'} {who['name'] or who['email']}",
                       PRB.mailto(who["email"], words, name), icon=":material/mail:")
        st.caption("Attach the saved file to the email: an email program cannot be handed a file by "
                   f"this page. If no email opens, send the file to {who['email']}.")
    if not repo and not who["email"]:
        st.caption("2 · Send the saved file to the person who looks after this app for your group. "
                   "(`config/app.yaml` can name the GitHub page of the app or an email address; this "
                   "window then opens an issue or an email with your description filled in.)")
    with st.expander("What the file contains"):
        st.caption("Folder and file names are in it, because they often show what went wrong. Your home "
                   "folder (the part of a path with your account name) is written as `~`.")
        st.markdown("\n".join(f"- `{n}` · {size / 1000:.1f} kB" for n, size in PRB.contents(data)))
        st.code(PRB.text(words, dict(ss.cfg), current_run(), rep, page), language=None)


# ─────────────────────────────────────────────────────────────────
#  settings widgets
# ─────────────────────────────────────────────────────────────────
def yaml_text(v) -> str:
    if v is None:
        return ""
    return yaml.safe_dump(v, default_flow_style=True, allow_unicode=True,
                          width=10_000, sort_keys=False).strip().removesuffix("...").strip()


def gc_date():
    """The day of the experiment as the calibration sees it: the first GC
    injection (else the earliest data). None when no data is found."""
    rep = report()
    src = rep.sources.get("gc")
    if src is not None and src.start:
        return src.start
    starts = [s.start for s in rep.sources.values() if s.start]
    return min(starts) if starts else None


def calibration_preview() -> tuple[dict | None, str | None]:
    """(info, error) of the GC calibration the current settings would use for
    the current experiment. info is None for 'manual'."""
    from edra import calibration as CAL
    if (ss.cfg.get("GC_CALIBRATION") or CAL.MANUAL) == CAL.MANUAL:
        return None, None
    try:
        _v, info = CAL.resolve(ss.cfg, gc_date())
        return info, None
    except CAL.CalibrationError as e:
        return None, str(e)


def calibration_choice(key: str, label: str = "GC calibration", helptext: str | None = None,
                       label_visibility: str = "visible") -> None:
    """The GC_CALIBRATION selector: typed slopes, automatic by date, or one set."""
    from edra import calibration as CAL
    opts = [CAL.MANUAL, CAL.AUTO] + [s_["id"] for s_ in CAL.sets()]
    cur = ss.cfg.get("GC_CALIBRATION") or CAL.MANUAL
    if cur not in opts:
        opts.append(cur)
    new = st.selectbox(label, opts, index=opts.index(cur), format_func=CAL.choice_label,
                       key=key, help=helptext, label_visibility=label_visibility)
    ss.cfg["GC_CALIBRATION"] = new
    info, err = calibration_preview()
    if err:
        st.error(err, icon=":material/error:")
    elif info:
        st.caption(CAL.describe(info).replace("GC calibration: ", "For this experiment: ") + "."
                   + (" Gases not in the set keep the slope typed below: "
                      + ", ".join(o.replace("GC_SLOPE_", "") for o in info["kept"]) + "."
                      if info["kept"] else ""))
        if (info.get("age_days") or 0) < 0:
            st.warning("This calibration was measured after the experiment.", icon=":material/warning:")


def option_widget(k: str) -> None:
    v = ss.cfg.get(k)
    d = defaults().get(k)
    helptext = option_help().get(k) or ""
    wkey = f"opt_{k}_{ss.gen}"
    changed = v != d
    label = LABELS.get(k, k) + ("  •" if changed else "")
    helptext = (helptext + "\n\n" if helptext else "") + f"Option name: `{k}`"
    if changed:
        helptext += f"  \nDefault: `{yaml_text(d) or 'not set'}`"
    if k == "GC_CALIBRATION":
        calibration_choice(wkey, label, helptext)
        return
    if k.startswith("GC_SLOPE_") or k == "U_GC_CALIBRATION_PCT":
        # a slope the chosen calibration set provides is shown, not edited
        info, _err = calibration_preview()
        if info:
            got = (info["applied"].get(k) if k != "U_GC_CALIBRATION_PCT"
                   else info.get("uncertainty_pct"))
            if got:
                st.number_input(LABELS.get(k, k) + "  (from the calibration set)", value=float(got),
                                disabled=True, format="%.10g", key=f"{wkey}_cal_{got}",
                                help=helptext + "  \nSet by the GC calibration chosen above; "
                                     f"the value typed in the settings ({yaml_text(v)}) is not used.")
                return
    if k == "ANALYSE":
        import analysis_parts as AP                 # engine module (on the path via edra.data_check)
        picked = st.multiselect(label, list(AP.PARTS), default=AP.normalise(v), key=wkey,
                                format_func=lambda p: AP.SHORT[p],
                                help=helptext + "\n\nEverything selected = all (a normal run). The Run page "
                                                "has the same choice with what the experiment holds.")
        ss.cfg[k] = "all" if len(picked) == len(AP.PARTS) else picked
        return
    if k in CHOICES:
        opts = list(CHOICES[k])
        if v not in opts:
            opts.append(v)
        new = st.selectbox(label, opts, index=opts.index(v), key=wkey, help=helptext)
    elif isinstance(d, bool) and isinstance(v, bool):
        new = st.toggle(label, value=v, key=wkey, help=helptext)
    elif k in PATH_KEYS:
        txt = st.text_input(label, value=v or "", key=wkey, help=helptext, placeholder="(automatic)")
        new = txt.strip().strip('"') or None
    elif isinstance(d, int) and not isinstance(d, bool) and isinstance(v, int):
        new = int(st.number_input(label, value=v, step=1, key=wkey, help=helptext))
    elif isinstance(d, float) and isinstance(v, (int, float)):
        new = float(st.number_input(label, value=float(v), key=wkey, help=helptext,
                                    format="%.10g", step=None))
    else:
        nested = isinstance(v, (list, dict)) and len(yaml_text(v)) > 70
        widget = st.text_area if nested else st.text_input
        # A choice of spectra is shown as the plain word: YAML writes off as 'off'
        # (a bare off is false to it), and the quotes invite typing it without.
        selector = k in SPECTRUM_SELECTORS
        shown = (config.selector_word(v) if selector and isinstance(v, (str, bool)) else yaml_text(v))
        txt = widget(label, value=shown, key=wkey, placeholder="(not set)",
                     help=helptext + ("\n\nType off, all, representative (first, middle and last), first, last, "
                                      "or a list of spectrum numbers written [1, 5, 9]." if selector else
                                      "\n\nLeave blank for none. A list is written [a, b]; "
                                      "true/false; text as is."))
        try:
            new = yaml.safe_load(txt) if txt.strip() else None
        except yaml.YAMLError:
            st.error(f"{k}: could not read this value; check brackets and commas.")
            return
        if selector:
            new = config.selector_word(new)          # off typed plainly is false to YAML
    ss.cfg[k] = new


# ─────────────────────────────────────────────────────────────────
#  figures
# ─────────────────────────────────────────────────────────────────
def figure_guide():
    """The guide to the figures (engine/figure_guide.py): topic, title and one
    line on what each figure shows, and which ones are extras."""
    import figure_guide as FG              # engine module (on the path via edra.data_check)
    return FG


def topic(name: str) -> str:
    """The topic a figure belongs to (by its file name)."""
    return figure_guide().topic(Path(str(name)).stem)


def _is_picture(path: Path) -> bool:
    """Whether a file is a whole image (not empty, not cut off)."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


@st.cache_data(show_spinner=False, max_entries=2000)
def preview(path: str, mtime: float, box: int = 900) -> tuple[str, bool]:
    """A screen-sized copy of a figure (some tables are saved as images tens of
    thousands of pixels tall). Returns (preview path, cropped?).

    The copy is kept next to the run (.previews). It is written under another
    name and then renamed, and a copy that cannot be read is made again: the
    app can be closed while it writes one, and a copy cut off that way would
    otherwise stop the Results page of that run every time it is opened."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    src = Path(path)
    out = src.parent.parent / ".previews" / f"{box}_{src.name}"
    out.parent.mkdir(exist_ok=True)
    if out.is_file() and out.stat().st_mtime >= mtime and _is_picture(out):
        with Image.open(src) as im:
            w, h = im.size
        return str(out), h > 3 * w
    part = out.with_name(f"part{os.getpid()}_{out.name}")
    try:
        with Image.open(src) as im:
            w, h = im.size
            cropped = h > 3 * w
            if cropped:
                im = im.crop((0, 0, w, 2 * w))
            im.thumbnail((box, box * 2))
            im.save(part)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return str(out), cropped


def open_folder(path: Path) -> None:
    """Open a folder in Explorer / Finder (the app runs on the user's own computer)."""
    import os
    import subprocess
    import sys
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))                      # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        st.info(f"Could not open it here ({e}); the path is shown above.")
