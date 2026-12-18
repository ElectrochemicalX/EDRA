"""Whose work this app stands on: the methods it uses and the libraries it runs on.

Shown on the About page, written into the methods text of a report where a
method is used, and kept here in one place so that a reference is typed once.
The versions and licences of the libraries are read from what is installed.
"""
from __future__ import annotations

from importlib import metadata

# Who the app is by, said once and shown on the About page and in the README.
AUTHOR = ("Mohamed H. Ibrahim, School of Chemical Engineering and ARC Centre of Excellence for Green "
          "Electrochemical Transformation of Carbon Dioxide (GETCO2), The University of Queensland, St Lucia, "
          "Queensland 4072, Australia.")

# The paper that describes the method of the app. Typed once, here: the About
# page, the README, the methods text of every report, the file CITATION.cff and
# the citation file of a data package all take it from this dictionary
# (tests/test_app_pages.py holds them together).
PAPER = dict(
    authors=[("Ibrahim", "Mohamed H."), ("Clancy", "Dominick"), ("Knibbe", "Ruth"), ("Seger", "Brian"),
             ("Rufford", "Thomas E.")],
    title="Relaxation-time analysis reveals resistance redistribution during selectivity oscillations in "
          "CO2-to-CO electrolysers",
    server="ChemRxiv", status="preprint", year=2026,
    doi="10.26434/chemrxiv.15011992/v2",
    url="https://chemrxiv.org/doi/full/10.26434/chemrxiv.15011992/v2")


def _initials(given: str) -> str:
    return " ".join(w[0] + "." for w in given.replace("-", " ").split())


def paper_authors(et_al: bool = False) -> str:
    """The authors as a reference list gives them: "Ibrahim, M. H., ... & Rufford, T. E." (or "Ibrahim et al.")."""
    names = [f"{family}, {_initials(given)}" for family, given in PAPER["authors"]]
    if et_al:
        return f"{PAPER['authors'][0][0]} et al."
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " & " + names[-1]


def paper_reference() -> str:
    """The paper as one reference, in the form journals ask for a preprint."""
    return (f"{paper_authors()} {PAPER['title'].replace('CO2', 'CO₂')}. Preprint at {PAPER['server']} "
            f"https://doi.org/{PAPER['doi']} ({PAPER['year']}).")


def paper_cff() -> dict:
    """The paper as a reference of the Citation File Format (CITATION.cff, and the citation file of a data package)."""
    return {"type": "article", "status": PAPER["status"],
            "authors": [{"family-names": family, "given-names": given} for family, given in PAPER["authors"]],
            "title": PAPER["title"], "journal": PAPER["server"], "year": PAPER["year"],
            "doi": PAPER["doi"], "url": PAPER["url"]}


def how_to_cite(name: str, version: str) -> str:
    """What to cite for a result made with the app (About page, README)."""
    return (f"If you publish results made with {name}, cite the paper that describes its method:\n\n"
            f"> {paper_reference()}\n\n"
            f"and give the version of the app (**{version}**), so that a result can be traced to the code that "
            "made it. Every run records the version and the checksums of its input files in `run_info.json`. "
            "Cite also the method behind what you use (pyDRTtools for every DRT; the list is below).")


# What the logo shows, and the typeface of its letters.
LOGO = ("The sign: the two arcs of an impedance spectrum over its distribution of relaxation times, one peak "
        "under each arc. The step in the E is a current step. The letters are set in Montserrat (The Montserrat "
        "Project Authors, SIL Open Font License).")

# How the code was written, said once and shown on the About page and in the README.
WRITTEN_WITH = ("This app was coded with Claude Code, the AI coding assistant of Anthropic, under the direction "
                "of the authors. The methods and the choices in the analysis are the authors'; the code that "
                "carries them out, the app around it and its tests were written by the assistant and reviewed "
                "by the authors. The automated tests run the example experiments from start to end and compare "
                "the numbers with reference results.")

# The licence of this code, said once (About page, README). The text itself is
# the file LICENSE at the top of the repository.
LICENCE = ("This code is released under the MIT License (the file `LICENSE`): anyone may use, change and share "
           "it, also in their own work, as long as the copyright notice and the licence text stay with it. It "
           "comes without warranty. The libraries it uses keep their own licences, listed below.")

# Methods: what the analysis takes from the literature. `where` says where in
# the app it is used, so that a reader can tell what to cite for what.
#
# Where each reference was checked (December 2026): the pyDRTtools ones against
# the "How to cite" list of the pyDRTtools README, and the DRTtools paper of
# 2025 against the record of its publisher and of the authors' university; NumPy, SciPy, pandas and
# scikit-learn against the CITATION file each project keeps in its repository;
# Matplotlib against matplotlib.__bibtex__; the linear Kramers–Kronig test
# (journal, volume, pages, DOI) against the reference in impedance.py, which
# gives the first author only.
METHODS = [
    dict(name="pyDRTtools",
         by="F. Ciucci and co-workers",
         where="The distribution of relaxation times (DRT) of every impedance spectrum, and the choice of its "
               "regularisation parameter λ, are computed with pyDRTtools.",
         refs=["Wan, T. H., Saccoccio, M., Chen, C. & Ciucci, F. Influence of the discretization methods on the "
               "distribution of relaxation times deconvolution: implementing radial basis functions with DRTtools. "
               "Electrochim. Acta 184, 483–499 (2015). https://doi.org/10.1016/j.electacta.2015.09.097",
               "Maradesa, A., Py, B., Wan, T. H., Effat, M. B. & Ciucci, F. Selecting the regularization parameter in "
               "the distribution of relaxation times. J. Electrochem. Soc. 170, 030502 (2023). "
               "https://doi.org/10.1149/1945-7111/acbca4",
               "Wang, Z., Wang, Y., Py, B., Maradesa, A., Liu, J., Wan, T. H., Saccoccio, M. & Ciucci, F. "
               "DRTtools: freely accessible distribution of relaxation times analysis for electrochemical "
               "impedance spectroscopy. ACS Electrochem. 1, 2680–2689 (2025). "
               "https://doi.org/10.1021/acselectrochem.5c00334"],
         url="https://github.com/ciuccislab/pyDRTtools"),
    dict(name="Bayesian credible intervals of the DRT (optional)",
         by="F. Ciucci, C. Chen and M. B. Effat",
         where="When credible bands are switched on (EIS_DRT_PYDRT_CREDIBLE_LOOPS, off by default), the band "
               "around a DRT is the Bayesian credible interval of pyDRTtools.",
         refs=["Ciucci, F. & Chen, C. Analysis of electrochemical impedance spectroscopy data using the "
               "distribution of relaxation times: a Bayesian and hierarchical Bayesian approach. "
               "Electrochim. Acta 167, 439–454 (2015). https://doi.org/10.1016/j.electacta.2015.03.123",
               "Effat, M. B. & Ciucci, F. Bayesian and hierarchical Bayesian based regularization for "
               "deconvolving the distribution of relaxation times from electrochemical impedance spectroscopy "
               "data. Electrochim. Acta 247, 1117–1129 (2017). https://doi.org/10.1016/j.electacta.2017.07.050"],
         url=""),
    dict(name="Bayesian Hilbert transform (Kramers–Kronig quality scores)",
         by="J. Liu, T. H. Wan and F. Ciucci",
         where="The consistency scores of each spectrum (figure 905, Method checks) are those of the Bayesian "
               "Hilbert transform, as implemented in pyDRTtools.",
         refs=["Liu, J., Wan, T. H. & Ciucci, F. A Bayesian view on the Hilbert transform and the Kramers–Kronig "
               "transform of electrochemical impedance data: probabilistic estimates and quality scores. "
               "Electrochim. Acta 357, 136864 (2020). https://doi.org/10.1016/j.electacta.2020.136864"],
         url=""),
    dict(name="Linear Kramers–Kronig test",
         by="M. Schönleber, D. Klotz and E. Ivers-Tiffée",
         where="The linear Kramers–Kronig validity test of the Randles analysis follows this method.",
         refs=["Schönleber, M., Klotz, D. & Ivers-Tiffée, E. A method for improving the robustness of linear "
               "Kramers–Kronig validity tests. Electrochim. Acta 131, 20–27 (2014). "
               "https://doi.org/10.1016/j.electacta.2014.01.034"],
         url=""),
]

# Libraries: (distribution name, what the app uses it for, reference or "", home page)
LIBRARIES = [
    ("numpy", "arrays and numerics",
     "Harris, C. R. et al. Array programming with NumPy. Nature 585, 357–362 (2020). "
     "https://doi.org/10.1038/s41586-020-2649-2", "https://numpy.org"),
    ("scipy", "fitting, optimisation, signal processing",
     "Virtanen, P. et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. "
     "Nat. Methods 17, 261–272 (2020). https://doi.org/10.1038/s41592-019-0686-2", "https://scipy.org"),
    ("pandas", "tables and time series",
     "McKinney, W. Data structures for statistical computing in Python. Proc. 9th Python in Science Conf., "
     "56–61 (2010). https://doi.org/10.25080/Majora-92bf1922-00a", "https://pandas.pydata.org"),
    ("matplotlib", "every figure of a run",
     "Hunter, J. D. Matplotlib: a 2D graphics environment. Comput. Sci. Eng. 9, 90–95 (2007). "
     "https://doi.org/10.1109/MCSE.2007.55", "https://matplotlib.org"),
    ("pyDRTtools", "distribution of relaxation times", "see the methods above", "https://github.com/ciuccislab/pyDRTtools"),
    ("cvxopt", "the quadratic programme behind the DRT",
     "Andersen, M. S., Dahl, J. & Vandenberghe, L. CVXOPT: a Python package for convex optimization. "
     "https://cvxopt.org", "https://cvxopt.org"),
    ("scikit-learn", "used by pyDRTtools",
     "Pedregosa, F. et al. Scikit-learn: machine learning in Python. J. Mach. Learn. Res. 12, 2825–2830 (2011).",
     "https://scikit-learn.org"),
    ("streamlit", "the app in the browser", "", "https://streamlit.io"),
    ("plotly", "the interactive plots of the app", "", "https://plotly.com/python"),
    ("openpyxl", "reading and writing Excel workbooks", "", "https://openpyxl.readthedocs.io"),
    ("PyYAML", "settings files", "", "https://pyyaml.org"),
    ("pillow", "previews of the figures", "", "https://python-pillow.org"),
    ("reportlab", "the PDF report", "", "https://www.reportlab.com/opensource"),
    ("imageio-ffmpeg", "the optional animation (it brings FFmpeg)", "", "https://github.com/imageio/imageio-ffmpeg"),
]


def _licence(dist: str) -> str:
    """The licence a distribution declares, as short as it says it."""
    try:
        md = metadata.metadata(dist)
    except Exception:
        return ""
    expr = (md.get("License-Expression") or "").strip()
    if expr:
        return expr
    for c in md.get_all("Classifier") or []:
        if c.startswith("License ::"):
            return c.split("::")[-1].strip()
    full = (md.get("License") or "").strip()
    # some packages put the whole licence text in this field: name it by what it says
    for words, name in (("GNU General Public License", "GNU General Public License (GPL)"),
                        ("GNU Lesser General Public", "GNU Lesser General Public License (LGPL)"),
                        ("Apache License", "Apache License"), ("MIT License", "MIT License"),
                        ("BSD", "BSD License")):
        if words in full[:2000] and len(full) > 80:
            return name
    lic = full.splitlines()
    return lic[0][:60] if lic and lic[0] else ""


def libraries() -> list[dict]:
    """The libraries with the version installed here and the licence each declares."""
    out = []
    for dist, use, ref, url in LIBRARIES:
        try:
            ver = metadata.version(dist)
        except Exception:
            ver = "not installed"
        out.append(dict(name=dist, version=ver, use=use, licence=_licence(dist), reference=ref, url=url))
    return out


def python_version() -> str:
    import platform
    return platform.python_version()
