"""EDRA (Electrolyser Data and Relaxation-time Analysis): the app.

Start it with   streamlit run app.py   (or the start_app launcher). The pages
live in edra/ui/: workflow.py (Overview, Data, Settings, Run), analyse.py
(Results, Explore), compare_page.py, runs_page.py, calibration_page.py and
help_page.py (Help, About and credits).
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="EDRA", page_icon=str(Path(__file__).parent / "edra" / "ui" / "assets" / "icon.svg"),
                   layout="wide", initial_sidebar_state="expanded")

from edra.ui import (analyse, calibration_page, common, compare_page, help_page,  # noqa: E402
                       runs_page, workflow)

common.init()
st.logo(str(common.ASSETS / "logo.svg"), icon_image=str(common.ASSETS / "icon.svg"), size="large")
pages = {
    "Overview": st.Page(workflow.page_overview, title="Overview", icon=":material/home:",
                        default=True),
    "Data": st.Page(workflow.page_data, title="1 · Data", icon=":material/folder_open:",
                    url_path="data"),
    "Settings": st.Page(workflow.page_settings, title="2 · Settings", icon=":material/tune:",
                        url_path="settings"),
    "Run": st.Page(workflow.page_run, title="3 · Run", icon=":material/play_circle:", url_path="run"),
    "Results": st.Page(analyse.page_results, title="4 · Results", icon=":material/bar_chart:",
                       url_path="results"),
    "Explore": st.Page(analyse.page_explore, title="Make a plot", icon=":material/insights:",
                       url_path="explore"),
    "Compare": st.Page(compare_page.page_compare, title="Compare runs",
                       icon=":material/compare_arrows:", url_path="compare"),
    "Runs": st.Page(runs_page.page_runs, title="All runs", icon=":material/history:",
                    url_path="runs"),
    "Calibration": st.Page(calibration_page.page_calibration, title="GC calibration",
                           icon=":material/straighten:", url_path="calibration"),
    "Help": st.Page(help_page.page_help, title="Help", icon=":material/help:", url_path="help"),
    "About": st.Page(help_page.page_about, title="About and credits", icon=":material/info:",
                     url_path="about"),
}
workflow.PAGES.update(pages)
nav = st.navigation({"": [pages["Overview"]],
                     "One experiment": [pages["Data"], pages["Settings"], pages["Run"],
                                        pages["Results"]],
                     "Go further": [pages["Explore"], pages["Compare"], pages["Runs"]],
                     "Tools": [pages["Calibration"]],
                     "Help": [pages["Help"], pages["About"]]})
common.sidebar(pages, page=nav.title)
nav.run()
