"""Help (how to use the app, what each figure shows, what each option does)
and About (version, how to cite, and whose work the app stands on)."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from edra import FULL_NAME, NAME, __version__, config, credits
from edra.ui import common as C

ss = st.session_state

STEPS = [
    ("1 · Data", ":material/folder_open:",
     "Choose the folder of one experiment. The app finds the file of each instrument by its name, shows what "
     "the potentiostat did as a schematic (read from its files) and when each instrument recorded. Read the "
     "warnings: they say what a run would be missing.",
     ["The folder holds the outlet-flow file (ADM), the mass-flow-controller file (MFC), optionally pH and "
      "conductivity, a `GC` folder of Shimadzu text exports (or a parsed GC table) and an `EC` folder of "
      "EC-Lab `.mpt` files (or the text files of a Metrohm NOVA procedure).",
      "No kind of experiment has to be chosen: the procedure is read from the files, and the analysis "
      "follows from the steps it contains.",
      "A file with another name: *Files → Choose the files yourself*.",
      "The outlet-flow file was not saved: enter one outlet-flow value for the whole run in the same place."]),
    ("2 · Settings", ":material/tune:",
     "Choose how much to analyse (quick, standard or detailed), then check the electrode area, the catalyst "
     "and the GC calibration. *Common* shows the options most people change; *Find an option* searches all "
     "of them. *Reset* puts everything back to the defaults.",
     ["An option that differs from its default is marked •.",
      "Save a set of options as a preset in the sidebar, for example one per cell or catalyst."]),
    ("3 · Run", ":material/play_circle:",
     "Start the analysis. It runs in the background and writes a new results folder each time, so an earlier "
     "result is never overwritten.",
     ["*What to analyse* runs only some parts, for example the Faradaic efficiency without the impedance fits.",
      "*Several experiments* queues many folders."]),
    ("4 · Results", ":material/bar_chart:",
     "Key numbers and the Faradaic efficiency over time first, then the figures by topic, the carbon balance, "
     "the tables and workbooks, and a PDF report.",
     ["Click *Open* on a figure for its full size, its data (Excel or CSV) and a redraw with other ranges.",
      "*Which points count in the averages* lets you count a flagged GC point, or leave any point out."]),
]

QUESTIONS = [
    ("A file is not found, or the wrong one is taken",
     "Files are found by their names: an Excel or CSV file with ADM in its name for the outlet flow, MFC for the "
     "mass-flow controller, and so on. On the Data page open *Files → Choose the files yourself* and pick the "
     "file from the list, or give its path."),
    ("The outlet-flow (ADM) file was not saved",
     "On the Data page, under *Files → Choose the files yourself*, enter one outlet-flow value in sccm. It is used "
     "for every GC point, so the Faradaic efficiency assumes that the outlet flow did not change during the run. "
     "The result says so, and the carbon balance from the flow means nothing in that case."),
    ("What is a flagged point, and does it count?",
     "A GC point is flagged when something about it is doubtful: the outlet flow was too low, the total FE is above "
     "the limit, it was taken shortly after a current step, or the current sample is far from the injection. "
     "A flagged point stays in the tables and figures, and by default it does not count in the averages. Under "
     "*Results → Summary → Which points count in the averages* you decide for each point. In a half-cell run the "
     "averages are those of each potential, and every point in the settled part of a hold counts unless you untick it."),
    ("Do I have to say what kind of experiment it is?",
     "No. The procedure is read from the potentiostat files: every step with its set point and duration, and the "
     "loops of the method. The Data page shows it as a schematic and in words. From it the app decides how to "
     "analyse: the cell driven at set potentials (the usual half-cell experiment), the current held by the "
     "impedance steps, or current holds, impedance and voltammetry as separate steps. The same things are made "
     "from the same steps either way. For an unusual method the option *Procedure* in Settings forces one of "
     "the three."),
    ("Quick, standard or detailed?",
     "*Settings → How much to analyse*. Quick gives the main figures in the shortest time and fits every fourth "
     "spectrum of a long series. Standard is the usual analysis. Detailed adds every figure, the peak "
     "deconvolution of the DRT for three spectra, and both videos; allow a minute or two more. The credible "
     "bands of the DRT and the scan of the regularisation parameter are off at every depth: switch them on "
     "under *Settings* (`EIS_DRT_PYDRT_CREDIBLE_LOOPS`, `EIS_DRT_LAMBDA_SCAN`) when you want them."),
    ("Can I get a video?",
     "Two, under *Settings → Animation*: the measured impedance spectra over time (quick to make, for every "
     "experiment with two spectra or more) and the DRT over time (slow). They play under Results → Figures."),
    ("Which figures does a run make?",
     "By default the main figures: each piece of information once. The *Figures* tab of this page lists them with "
     "what they show. The extras repeat information another way (one curve of a figure that has all of them, the same "
     "spectra as a Bode plot) or give one picture per spectrum. To draw them too, set *Figures to draw* to *all* "
     "under Settings → Figures and output. The plotted data of every figure, extras included, are always written "
     "to the folder `figure_data` of the run."),
    ("How do I get the numbers behind a figure?",
     "Open the figure under Results → Figures. *Data as Excel* gives one sheet per panel with each curve in its own "
     "pair of columns; *Data as CSV* gives the same numbers as one long table. The tables of a run (FE, carbon "
     "balance, impedance parameters) are under Results → Tables & workbooks."),
    ("How do I plot potentiostat data elsewhere?",
     "Data → *Potentiostat files as CSV* writes each EC-Lab `.mpt` file as a CSV table, with a date-and-time column "
     "that puts all files and the GC on one clock."),
    ("Something does not work",
     "Use *Report a problem* in the sidebar. It saves a small file with the app version, the settings you changed "
     "and the log of the run, without any measurement data, and opens a new issue on the GitHub page of the app "
     "with your description filled in; attach the file there."),
]


def _getting_started() -> None:
    st.markdown("An analysis is four steps, in the order of the sidebar. Each page shows the same four steps at "
                "the top, with what is done.")
    for title, icon, what, more in STEPS:
        with st.container(border=True):
            st.markdown(f"#### {icon} {title}")
            st.markdown(what)
            st.markdown("\n".join(f"- {m}" for m in more))
    st.markdown("#### Then")
    st.markdown("- **Make a plot**: any table of a run against any other, on one time axis.\n"
                "- **Compare runs**: key numbers of many runs side by side, replicates as mean ± SD.\n"
                "- **All runs**: every run made so far; mark the one that counts, see which settings differ.\n"
                "- **GC calibration**: keep the calibrations as dated sets; a run takes the one in force on its day.")
    st.markdown("#### Where results go")
    st.markdown("Every run writes its own folder `results/<experiment>/<date_time>/`: the figures and tables, "
                "the settings that were used, the log, the plotted data of every figure (`figure_data`), and the "
                "Excel workbooks.")


def _figures() -> None:
    FG = C.figure_guide()
    st.markdown("A run makes the **main figures**: each piece of information once. Below, by topic, what each one "
                "shows. A figure appears only when the experiment has the data for it.")
    st.markdown("The **number at the start of a file name is the topic** ("
                + "; ".join(f"{i}xx {t}" for i, t in enumerate(FG.TOPICS[:10]))
                + "), so the figures folder of a run, sorted by name, reads topic by topic. Main figures count "
                "from x01 and extras from x51; a table carries the number of the figure drawn from it.")
    q = st.text_input("Find a figure", placeholder="e.g. Nyquist, FE, capacitance", key="help_fig_q").strip().lower()
    for topic in FG.TOPICS:
        # one line per figure: a figure drawn against the level has one name for a
        # current and one for a potential, and is listed once with both. Names
        # only earlier versions wrote are left out.
        by_title: dict[str, list] = {}
        for e in FG.GUIDE:
            if e.topic != topic or e.extra or e.old:
                continue
            if q and q not in (e.title + " " + e.about + " " + e.start).lower():
                continue
            by_title.setdefault(e.title, []).append(e)
        rows = []
        for title, entries in by_title.items():
            names = " or ".join(f"`{e.start}`" for e in entries)
            rows.append(f"- **{title}** · {max((e.about for e in entries), key=len)}  \n"
                        f"  <span class='subtle'>file name starts with {names}</span>")
        if rows:
            number = f"{FG.TOPICS.index(topic)}xx · " if FG.TOPICS.index(topic) < 10 else ""
            st.markdown(f"#### {number}{topic}")
            st.markdown("\n".join(rows), unsafe_allow_html=True)
    extras = [e for e in FG.GUIDE if e.extra and not e.old
              and (not q or q in (e.title + " " + e.about + " " + e.start).lower())]
    with st.expander(f"The extras · {len(extras)} kinds of figure that repeat information", icon=":material/collections:"):
        st.caption("Not drawn unless *Figures to draw* is set to *all* (Settings → Figures and output). Their plotted "
                   "data are written to `figure_data` either way.")
        st.dataframe(pd.DataFrame([{"Figure": e.title, "File name starts with": e.start, "Topic": e.topic,
                                    "Shows": e.about, "Look instead at": FG.instead_of(e)} for e in extras]),
                     hide_index=True, width="stretch")


def _short(text: str, n: int = 70) -> str:
    """A default value on one line (a long list or table is cut)."""
    one = " ".join(str(text or "").split())
    if not one or one in ("null", "~"):
        return "not set"
    return f"`{one}`" if len(one) <= n else f"`{one[:n]}…`"


def _options() -> None:
    helps, defaults = C.option_help(), C.defaults()
    st.markdown("Every option, with its default and what it does. The same explanations are behind the ⓘ on the "
                "Settings page, and in `config/default.yaml`.")
    q = st.text_input("Find an option", placeholder="e.g. flow, DRT, scan rate, uncertainty", key="help_opt_q").strip().lower()
    by_section: dict[str, list] = {sec: [] for sec in config.SECTIONS}
    for k in defaults:
        sec = config.section_of(k)
        if sec is None or k in config.MANAGED:
            continue
        label, text = C.LABELS.get(k, k), helps.get(k, "")
        if q and q not in (k + " " + label + " " + text).lower():
            continue
        by_section[sec].append((k, label, text))
    shown = sum(len(v) for v in by_section.values())
    for sec, rows in by_section.items():
        if not rows:
            continue
        info = config.SECTIONS[sec]
        with st.expander(f"{info['title']} · {len(rows)} option{'s' if len(rows) != 1 else ''}", expanded=bool(q) and shown <= 25):
            st.caption(info["help"])
            for k, label, text in rows:
                default = _short(C.yaml_text(defaults.get(k)))
                st.markdown(f"**{label}**  \n<span class='subtle'>`{k}` · default: {default}</span>",
                            unsafe_allow_html=True)
                if text:
                    st.markdown(f"<div class='opthelp'>{html.escape(text)}</div>", unsafe_allow_html=True)
    if not shown:
        st.caption("No option fits.")


def _questions() -> None:
    for q, a in QUESTIONS:
        with st.expander(q):
            st.markdown(a)


def page_help() -> None:
    C.header("Help", "How to use the app, what each figure shows and what each option does.")
    tabs = st.tabs(["Getting started", "Figures", "Options", "Questions"])
    with tabs[0]:
        _getting_started()
    with tabs[1]:
        _figures()
    with tabs[2]:
        _options()
    with tabs[3]:
        _questions()


def page_about() -> None:
    from edra import problem_report as PRB
    C.header("About and credits", f"What {NAME} is, how to cite it, and whose work it stands on.")
    who, repo = PRB.support(), PRB.repository()
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(str(C.ASSETS / "logo_full.svg"), width=380)
        st.markdown(
            f"**{NAME}** ({FULL_NAME}) analyses CO₂-electrolysis experiments: the Faradaic efficiency of the gas products from the "
            "GC and the outlet flow, the carbon balance of the cathode gas, cell voltage and polarisation, and "
            "impedance spectra by equivalent-circuit fits and by the distribution of relaxation times, also over a "
            "long hold with changing selectivity. It reads EC-Lab and Metrohm NOVA potentiostat files, Shimadzu GC "
            "exports and the flow, pH and conductivity logs, for full cells and for half-cells.")
        st.caption(credits.LOGO)
        st.markdown("#### Author")
        st.markdown(credits.AUTHOR)
        st.markdown("#### How to cite")
        st.markdown(credits.how_to_cite(NAME, __version__))
        st.markdown("#### How the code was written")
        st.markdown(credits.WRITTEN_WITH)
        st.markdown("#### Licence")
        st.markdown(credits.LICENCE)
    with right:
        with st.container(border=True):
            st.metric("Version", __version__)
            st.caption(f"Python {credits.python_version()}")
            if repo:
                st.markdown(f"Source code and new versions: [{repo.split('//', 1)[1]}]({repo})  \n"
                            f"Questions and problems: [its issues page]({repo}/issues)")
            if who["email"]:
                st.markdown(f"{'For this copy' if repo else 'Questions and problems'}: "
                            f"{who['name'] + ', ' if who['name'] else ''}[{who['email']}](mailto:{who['email']})")
            st.caption("*Report a problem* in the sidebar saves what is needed to look into one.")
    st.divider()
    st.markdown("### Methods taken from the literature")
    st.caption("If you publish results made with this app, cite the method behind what you use.")
    for m in credits.METHODS:
        with st.container(border=True):
            st.markdown(f"**{m['name']}** · {m['by']}")
            st.markdown(m["where"])
            for r in m["refs"]:
                st.markdown(f"- {r}")
            if m["url"]:
                st.caption(m["url"])
    st.markdown("### Libraries")
    st.caption("The open-source libraries the app runs on, with the version installed here and the licence each "
               "one declares. A reference is given where the library asks for one.")
    libs = credits.libraries()
    st.dataframe(pd.DataFrame([{"Library": lib["name"], "Version": lib["version"], "Used for": lib["use"],
                                "Licence": lib["licence"], "Home page": lib["url"]} for lib in libs]),
                 hide_index=True, width="stretch",
                 column_config={"Home page": st.column_config.LinkColumn(width="medium")})
    refs = [lib for lib in libs if lib["reference"] and not lib["reference"].startswith("see ")]
    if refs:
        st.markdown("**References of the libraries**")
        st.markdown("\n".join(f"- **{lib['name']}** · {lib['reference']}" for lib in refs))
