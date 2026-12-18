"""Which figures a run makes, what each one shows, and which of them matter.

A full run can save several hundred pictures. Many show the same numbers a
second time (one curve of a figure that already has all of them, the same
spectra as a Bode plot, a table drawn as an image), and a few come in long
series (one picture per spectrum). This guide sorts them:

    main    what a reader needs: each piece of information once
    extra   the same information drawn another way, a specialist check, or
            one picture per spectrum. `instead` names the main figure that
            shows it.

The number at the start of a name says what the figure is about:

    0xx  Overview                    5xx  Impedance
    1xx  Faradaic efficiency         6xx  DRT and circuit fit
    2xx  Carbon balance              7xx  Oscillations
    3xx  Flow, pH, conductivity      8xx  Before and after, capacitance
    4xx  Voltage and current         9xx  Method checks

Within a topic the main figures count from x01 and the extras from x51, so a
folder sorted by name reads topic by topic, and the main figures of a topic
come first. Figures that differ only in what was set (..._vs_current_density,
..._vs_potential) or that form a series (..._loop01, _loop02) share a number.
A table carries the number of the figure that is drawn from it.

The guide is used in two places. The app shows the main figures of each topic
first, with their title and one line on what they show, and the extras under
"More figures". The engine (house_style) does not render the extras when the
setting FIGURE_SET is `main`; their plotted data are still written to
figure_data, so a script that reads them keeps working.

One entry per figure, or per series of figures, by the start of the name. The
first entry that fits a name is the one used, so longer starts come first.

Versions before 2.1 numbered the figures in the order in which they were
added (00 to 99, S5a to S5d, and two without a number). RENAMED lists what
each of those names is now. With it a run made by an earlier version still
opens with its titles (`entry`), the app finds its tables (`find`), and a
settings file that names figures the old way still means the same
(`current_name`, `current_prefixes`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# the topics in the order of their numbers: TOPICS[3] is the topic of 3xx
TOPICS = ["Overview", "Faradaic efficiency", "Carbon balance", "Flow, pH, conductivity",
          "Voltage and current", "Impedance", "DRT and circuit fit", "Oscillations",
          "Before and after, capacitance", "Method checks", "Other"]
FIRST_EXTRA = 51          # within a topic: x01 to x50 are main figures, x51 to x99 extras


@dataclass(frozen=True)
class Entry:
    start: str          # the figure name starts with this
    topic: str
    title: str
    about: str          # one sentence: what it shows
    extra: bool = False
    instead: str = ""   # extras: the main figure that shows the same
    unless: str = ""    # this figure is an extra only when a figure starting with `unless` exists in the run
    old: bool = False   # a name only earlier versions wrote: known, so that their runs still open


def M(start, topic, title, about, unless=""):
    return Entry(start, topic, title, about, False, "", unless)


def X(start, topic, title, about, instead=""):
    return Entry(start, topic, title, about, True, instead)


def MO(start, topic, title, about):
    return Entry(start, topic, title, about, False, "", "", True)


def XO(start, topic, title, about, instead=""):
    return Entry(start, topic, title, about, True, instead, "", True)


# Every experiment goes through one analysis, so a figure has one name whatever
# the procedure was. Where a figure is drawn against the level that was set,
# its name ends in "current" (current density) or "potential".
GUIDE: list[Entry] = [
    # ---- 0xx  Overview --------------------------------------------------
    M("001_procedure", "Overview", "The procedure",
      "What the potentiostat did, step by step: holds, impedance spectra, voltammograms, the loops of the "
      "method and how long each took. Read from the files, the same for every kind of experiment."),
    M("002_experiment_map", "Overview", "Map of the experiment",
      "Current and potential of every part of the experiment against time: holds, impedance sweeps, "
      "voltammograms, linear sweeps and rests."),
    M("003_GC_sampling", "Overview", "GC injections on the current",
      "When each GC injection was made, drawn on the current of the cell: which injections fall on a hold."),

    # ---- 1xx  Faradaic efficiency ---------------------------------------
    M("101_FE_vs_time", "Faradaic efficiency", "Faradaic efficiency over time",
      "FE of each gas product at every GC injection, with the current density and the potential below."),
    M("102_FE_vs_current_density", "Faradaic efficiency", "FE at each current density",
      "Mean FE and partial current density of each product at each level (all holds at one set current "
      "together), from the samples that pass the checks; a level at which none does is marked."),
    M("102_FE_vs_potential", "Faradaic efficiency", "FE at each potential",
      "Mean FE and partial current density of each product at each held potential, from the samples that "
      "pass the checks; a potential at which none does is marked."),
    M("103_ADM_diagnostic", "Faradaic efficiency", "Outlet flow used for the FE",
      "The outlet-flow record with the value taken for each GC injection: check that it is a steady "
      "reading."),
    X("151_FE_stacked_vs_current_density", "Faradaic efficiency", "FE at each current density, stacked bars",
      "The same means as stacked bars.", "102_FE_vs_current_density"),
    X("151_FE_stacked_vs_potential", "Faradaic efficiency", "FE at each potential, stacked bars",
      "The same means as stacked bars.", "102_FE_vs_potential"),
    X("152_FE_summary_table", "Faradaic efficiency", "FE table as a picture",
      "Every number of the FE calculation, drawn as an image.", "the FE table under Tables & workbooks"),

    # ---- 2xx  Carbon balance --------------------------------------------
    M("201_carbon_balance", "Carbon balance", "Carbon balance of the cathode gas",
      "CO₂ fed, CO₂ out and carbon in the products; the CO₂ lost per electron against the carbonate and "
      "bicarbonate limits; the GC closure; and the cumulative loss."),
    X("251_CO2_outlet_vs_FE", "Carbon balance", "Outlet CO₂ and FE",
      "Outlet mole fractions of CO₂ and CO above the FE.", "201_carbon_balance and 101_FE_vs_time"),
    X("252_CO2_crossover_balance", "Carbon balance", "CO₂ flows and loss",
      "The flows and the CO₂ loss of the first two panels of the carbon balance, in sccm.", "201_carbon_balance"),
    X("253_CO2_vs_anolyte", "Carbon balance", "CO₂ and the anolyte",
      "Conductivity and pH with the outlet CO₂, and the unaccounted FE against conductivity.",
      "201_carbon_balance and the pH and conductivity figures"),
    X("254_CO2_theoretical_vs_actual", "Carbon balance", "CO₂ consumed against CO made",
      "CO₂ consumed against the CO produced, as a rate and summed.", "201_carbon_balance"),

    # ---- 3xx  Flow, pH, conductivity ------------------------------------
    M("301_MFC_pressure", "Flow, pH, conductivity", "Inlet pressure and flow",
      "Pressure and flow of the CO₂ feed: a rising pressure points to a blocked gas channel."),
    M("302_pH_vs_time", "Flow, pH, conductivity", "Anolyte pH",
      "pH of the anolyte over the experiment."),
    M("303_conductivity_vs_time", "Flow, pH, conductivity", "Anolyte conductivity",
      "Conductivity of the anolyte over the experiment."),
    X("351_MFC_flow", "Flow, pH, conductivity", "Inlet flow",
      "The flow of the CO₂ feed alone.", "301_MFC_pressure_vs_time"),

    # ---- 4xx  Voltage and current ---------------------------------------
    M("401_chronoamperograms", "Voltage and current", "Current at each held potential",
      "The current during each hold at a set potential, one curve per hold."),
    M("401_chronopotentiograms", "Voltage and current", "Potential at each held current",
      "The potential during each hold at a set current, one curve per hold."),
    M("402_polarization_curve", "Voltage and current", "Polarisation curve",
      "Potential against current density from the steady state of every hold, as measured and without the "
      "ohmic drop."),
    M("403_LSV", "Voltage and current", "Linear sweeps",
      "Current density against potential for every linear sweep, as measured and without the ohmic drop."),
    M("404_partial_current_Tafel", "Voltage and current", "Tafel plot per product (half-cell)",
      "Potential without the ohmic drop against the partial current density of each product."),
    M("405_OCV", "Voltage and current", "Potential at open circuit",
      "The potential during each rest at open circuit."),
    M("406_three_electrode_potential", "Voltage and current", "Potential of each electrode",
      "The potential of the cathode side, of the anode side and of the cell against time, and the cell "
      "voltage split between the two sides. Made when a reference electrode was recorded."),
    X("451_LSV_Tafel", "Voltage and current", "Tafel plot of the sweep (half-cell)",
      "Tafel analysis of the total current, which mixes CO₂ reduction and hydrogen evolution.",
      "404_partial_current_Tafel"),
    X("452_raw_VI", "Voltage and current", "Raw potential and current",
      "Potential and current of every file against time.", "002_experiment_map and 402_polarization_curve"),

    # ---- 5xx  Impedance -------------------------------------------------
    M("501_EIS_nyquist_overview", "Impedance", "Every spectrum, with its fit",
      "Nyquist plot of all impedance spectra under load, coloured by time, each with its fitted curve."),
    M("502_EIS_randles", "Impedance", "Resistances and capacitance over time",
      "Ohmic and charge-transfer resistance, effective capacitance and Warburg coefficient of each "
      "spectrum."),
    M("503_nyquist_overlay", "Impedance", "Spectra at each level",
      "Nyquist plot of the first spectrum at each current density (or potential)."),
    M("504_HFR_vs", "Impedance", "Ohmic resistance at each level",
      "High-frequency resistance against current density (or potential)."),
    M("505_Rct_vs", "Impedance", "Charge-transfer resistance at each level",
      "Resistance of the one-arc fit against current density (or potential); fits that fail the acceptance "
      "tests are left out."),
    M("506_capacitance_vs", "Impedance", "Capacitance at each level",
      "Interfacial capacitance under load against current density (or potential)."),
    M("507_three_electrode", "Impedance", "Anode and cathode impedance",
      "Impedance of each electrode, when a reference electrode was recorded."),
    M("508_three_electrode_nyquist", "Impedance", "One spectrum, split between the electrodes",
      "The spectrum of the cathode side, of the anode side and of the cell, and the three on one plot. "
      "Made when a reference electrode was recorded."),
    X("551_nyquist_grid", "Impedance", "Spectra at each level, one panel each",
      "The same spectra in separate panels, with the fitted resistances.", "503_nyquist_overlay"),
    X("552_bode_overlay", "Impedance", "Spectra at each level, Bode plot",
      "The same spectra as magnitude and phase against frequency.", "503_nyquist_overlay"),
    X("553_hold_nyquist", "Impedance", "Spectra of a series",
      "Nyquist plot of the spectra measured again and again at one level, coloured by time.",
      "501_EIS_nyquist_overview"),
    X("554_hold_trends", "Impedance", "Potential and resistances of a series",
      "Potential, ohmic and charge-transfer resistance against time at one level.",
      "502_EIS_randles_parameters and 101_FE_vs_time"),

    # ---- 6xx  DRT and circuit fit ---------------------------------------
    M("601_ECM_fit_selected", "DRT and circuit fit", "Circuit fit of selected spectra",
      "Measured spectrum, the fitted curve and each arc of the circuit, for spectra spread over the run. "
      "The arcs are coloured by the frequency window of their characteristic frequency."),
    M("602_DRT_map", "DRT and circuit fit", "DRT over time",
      "The distribution of relaxation times of every spectrum as a map: frequency up, time across, colour "
      "for the resistance density."),
    M("603_EIS_DRT_waterfall", "DRT and circuit fit", "DRT of every spectrum",
      "The distribution of relaxation times of every spectrum, coloured by time.", unless="602_DRT_map"),
    M("604_EIS_ECM_multiarc", "DRT and circuit fit", "Circuit parameters over time",
      "Resistance and capacitance of every arc of the fitted circuit against time."),
    M("605_total_impedance", "DRT and circuit fit", "Total resistance and its parts",
      "The resistance of each frequency window stacked to the total, as measured and as shares, and the "
      "total against the potential."),
    X("651_EIS_DRT_loop", "DRT and circuit fit", "Circuit fit, DRT and residual of one spectrum",
      "One spectrum with its fitted curve and each arc of the circuit, its DRT over the frequency windows, "
      "and the residual of the fit against frequency: one picture per spectrum, in the colours of "
      "601_ECM_fit_selected. Drawn by the Detailed analysis.", "601_ECM_fit_selected"),
    X("652_ECM_", "DRT and circuit fit", "One circuit parameter over time",
      "One curve of the figure of all circuit parameters.", "604_EIS_ECM_multiarc_params"),

    # ---- 7xx  Oscillations ----------------------------------------------
    M("701_oscillation_overview", "Oscillations", "Selectivity and resistances over the hold",
      "FE, the resistance of each frequency window, the DRT map and the ohmic resistance on one time axis."),
    M("702_DRT_peak_shift", "Oscillations", "DRT before, at and after each cycle",
      "The DRT before, at and after the peak of the H₂ FE of every cycle, and what the peak changed: the "
      "resistance of each frequency window, the ohmic resistance and their total, and the centre frequency "
      "of each window."),
    M("703_oscillation_cycle", "Oscillations", "Spectra, DRT and selectivity around one cycle",
      "One row per window of time around a cycle (two before its peak, the one with the peak, one after): "
      "the Nyquist plots with their fits, the DRT over the frequency windows, and the voltage with the FE, "
      "all coloured by time. One picture per cycle."),
    X("751_oscillation_frequency", "Oscillations", "Period of the oscillation",
      "Periodograms of the FE and of the window resistances (periods from two sampling intervals to half "
      "the series, linear trend removed), and the time from each peak to the next. Peaks that are not "
      "evenly spaced have no single period, and the figure says so.",
      "701_oscillation_overview, which gives the mean time between peaks"),
    X("752_hold_evolution", "Oscillations", "The whole series in windows of time",
      "The Nyquist plots with their fits, the DRT, the voltage and the FE of every window of the series, "
      "four windows to a page, drawn like 703_oscillation_cycleNN.",
      "701_oscillation_overview and 703_oscillation_cycleNN"),

    # ---- 8xx  Before and after, capacitance -----------------------------
    M("801_PEIS_initial_vs_final", "Before and after, capacitance", "Impedance before and after",
      "The spectrum at open circuit before the experiment and after it."),
    M("802_CVA_initial_vs_final", "Before and after, capacitance", "Voltammetry and capacitance before and after",
      "Cyclic voltammograms and the double-layer capacitance from them, before the cell was put under load "
      "and at the end."),
    M("803_DLC_CV_trend", "Before and after, capacitance", "Capacitance of every CV set",
      "The double-layer capacitance from every set of cyclic voltammograms against time: the slope of the "
      "capacitive current against scan rate."),
    X("851_DLC_CV_fit_set", "Before and after, capacitance", "Capacitance fit of one CV set",
      "Capacitive current against scan rate of one CV set with its fitted line (free intercept, and through "
      "the origin for comparison): one picture per set.", "803_DLC_CV_trend"),

    # ---- 9xx  Method checks ---------------------------------------------
    M("901_EIS_DRT_lambda_scan", "Method checks", "Choice of the DRT regularisation",
      "The DRT of the last spectrum at several values of λ, with the fit error and the number of peaks, "
      "made with the DRT code of the run; the λ the results used is marked. Made when EIS_DRT_LAMBDA_SCAN "
      "is switched on (off at every depth of analysis)."),
    M("902_EIS_credible", "Method checks", "Credible band of the DRT",
      "The DRT of one spectrum with the band in which it lies with 99 % probability (pyDRTtools, Bayesian). "
      "Made for the spectra named in EIS_DRT_PYDRT_CREDIBLE_LOOPS (off at every depth of analysis: a band "
      "is sampled, about a minute per spectrum)."),
    M("903_EIS_peakdeconv", "Method checks", "The DRT as a sum of peaks",
      "The DRT of one spectrum split into Gaussian peaks (pyDRTtools), each with its frequency. Made for "
      "the spectra named in EIS_DRT_PYDRT_PEAK_LOOPS; the Detailed analysis takes the first, middle and "
      "last."),
    M("904_EIS_lambda_loop", "Method checks", "Choice of λ for one spectrum",
      "Fit error and peaks of one spectrum against λ. Only with the built-in DRT solver choosing λ per "
      "spectrum."),
    M("905_EIS_KK_scores", "Method checks", "Kramers–Kronig test of every spectrum",
      "Consistency scores of each spectrum over time: low values mean the cell was not steady during the "
      "sweep."),
    M("906_stationarity", "Method checks", "Steadiness during each spectrum",
      "Noise and drift of the potential during each impedance sweep."),
    M("907_DRT_cell_re_im_comparison", "Method checks", "DRT from the real and from the imaginary part",
      "The two must agree for a valid spectrum. Made with the DRT code of the run."),
    X("951_DRT_cell_map_re_im", "Method checks", "DRT maps from the real and the imaginary part",
      "The same comparison as three maps.", "907_DRT_cell_re_im_comparison"),
    X("952_lambda_sensitivity", "Method checks", "DRT against the regularisation",
      "The DRT across two decades of λ, made with the DRT code of the run.", "901_EIS_DRT_lambda_scan"),
    X("953_why_DRT", "Method checks", "Windows against their sum",
      "The window resistances vary more than the total.", "605_total_impedance"),
    X("954_EIS_compare", "Method checks", "Two DRT codes compared",
      "The DRT of the run (pyDRTtools) against the built-in solver: the one figure that shows both codes.",
      "901_EIS_DRT_lambda_scan"),
    X("955_EIS_compare", "Method checks", "Two DRT codes compared, one spectrum",
      "pyDRTtools against the built-in solver for one spectrum.", "901_EIS_DRT_lambda_scan"),

    # ---- figures only earlier versions made ------------------------------------
    # (one set of names per kind of experiment until 1.9, and the figures 2.1
    # replaced). Known, so that a run of those versions still opens with titles.
    # Overview
    MO("00a_GC_timing", "Overview", "GC injections on the current",
       "When each GC injection was made, drawn on the current of the cell."),
    XO("00b_experiment_schematic", "Overview", "Map of the experiment (older runs)",
       "The steps of a loop experiment as boxes.", "001_procedure"),
    MO("80_ramp_experiment_map", "Overview", "Map of the experiment",
       "The current steps and the cell voltage over the whole experiment."),
    MO("H00_experiment_map", "Overview", "Map of the experiment (half-cell)",
       "Potential and current of every technique over the whole experiment."),
    # Faradaic efficiency
    MO("01_FE_vs_time", "Faradaic efficiency", "Faradaic efficiency over time",
       "FE of each gas product at every GC injection, with the current and the potential."),
    XO("01c_FE_summary_table", "Faradaic efficiency", "FE table as a picture",
       "Average FE per loop, drawn as an image.", "the FE table under Tables & workbooks"),
    MO("H10_FE_vs_potential", "Faradaic efficiency", "FE and partial currents at each potential (half-cell)",
       "Mean FE and partial current density of each product per potentiostatic hold."),
    XO("01f_", "Faradaic efficiency", "FE against the time on current (loops)",
       "A check of the FE against how much of the sampling window was on current.", "01_FE_vs_time"),
    XO("01g_", "Faradaic efficiency", "FE against the time on current (ramp)",
       "The same check for the current ramp.", "01_FE_vs_time"),
    XO("01h_", "Faradaic efficiency", "FE with a look-back window (loops)",
       "FE recalculated with a look-back averaging window.", "01_FE_vs_time"),
    XO("01i_", "Faradaic efficiency", "FE with a look-back window (ramp)",
       "The same for the current ramp.", "01_FE_vs_time"),
    XO("01j_", "Faradaic efficiency", "FE against the look-back length",
       "How the FE changes with the length of the look-back window.", "01_FE_vs_time"),
    XO("24_FE_vs_charge", "Faradaic efficiency", "FE against charge",
       "FE against the charge passed instead of time.", "01_FE_vs_time"),
    XO("27_mass_balance_closure", "Faradaic efficiency", "FE closure",
       "How close the FE of all gas products comes to 100 %.", "01_FE_vs_time"),
    # Carbon balance
    MO("01d_carbonate_crossover", "Carbon balance", "Carbonate crossover",
       "Carbonate carried through the membrane over time."),
    XO("01e_carbonate_vs_cycles", "Carbon balance", "Carbonate and the current cycles",
       "The same loss with the current on/off pattern behind it.", "01d_carbonate_crossover"),
    XO("25_carbonate_vs_HFR", "Carbon balance", "Carbonate against the ohmic resistance",
       "Carbonate build-up against the high-frequency resistance.", "01d_carbonate_crossover"),
    # Flow, pH, conductivity
    MO("12_pH_vs_time", "Flow, pH, conductivity", "Anolyte pH",
       "pH of the anolyte over the experiment."),
    MO("13_conductivity", "Flow, pH, conductivity", "Anolyte conductivity",
       "Conductivity of the anolyte over the experiment."),
    XO("26_anolyte_pH_cond", "Flow, pH, conductivity", "pH against conductivity",
       "pH against conductivity of the anolyte.", "the pH and conductivity figures"),
    # Voltage and current
    MO("H01_LSV", "Voltage and current", "Linear sweep (half-cell)",
       "Current against potential, as measured and without the ohmic drop."),
    XO("H02_LSV_Tafel", "Voltage and current", "Tafel plot of the sweep (half-cell)",
       "Tafel analysis of the total current, which mixes CO₂ reduction and hydrogen evolution.",
       "H11_partial_current_Tafel"),
    MO("H03_chronoamperometry", "Voltage and current", "Current at each held potential (half-cell)",
       "The current during each potentiostatic hold."),
    MO("H04_steady_state", "Voltage and current", "Steady-state polarisation (half-cell)",
       "Mean current of each hold against its potential, over the sweep."),
    MO("H11_partial_current_Tafel", "Voltage and current", "Tafel plot per product (half-cell)",
       "Potential against the partial current of each product."),
    MO("H12_OCV", "Voltage and current", "Open-circuit potential (half-cell)",
       "The potential at rest."),
    MO("02_initial_OCV", "Voltage and current", "Open-circuit voltage at the start",
       "The cell settling before the experiment."),
    MO("03a_final_OCV", "Voltage and current", "Open-circuit voltage at the end",
       "The cell relaxing after the experiment."),
    XO("03b_loop_OCV", "Voltage and current", "Open-circuit voltage between loops",
       "The short rests between loops, overlaid.", "02_initial_OCV and 03a_final_OCV"),
    MO("15_Ewe_loop", "Voltage and current", "Potential across the loops",
       "The working-electrode potential during each constant-current loop."),
    XO("20_voltage_loss", "Voltage and current", "Voltage-loss breakdown",
       "The cell voltage split into ohmic and other losses.", "15_Ewe_loop_evolution and 10_HFR_all_EIS"),
    XO("21_tafel", "Voltage and current", "Tafel plot without the ohmic drop",
       "Tafel analysis after removing the ohmic drop.", "15_Ewe_loop_evolution"),
    # Impedance
    XO("48_EIS_fit_loop", "Impedance", "One-arc fit of every spectrum",
       "One spectrum with the fitted one-arc circuit with diffusion, one picture per spectrum. Since 2.1 "
       "every spectrum has one figure, 651_EIS_DRT_loopNN.", "501_EIS_nyquist_overview"),
    MO("H05_nyquist_by_potential", "Impedance", "Spectra at each potential (half-cell)",
       "Nyquist plot of the spectrum at each held potential."),
    MO("H05b_nyquist_OCV", "Impedance", "Spectra at open circuit (half-cell)",
       "The spectra at rest, before and after."),
    XO("H06_bode", "Impedance", "Spectra at each potential, Bode plot (half-cell)",
       "The same spectra as magnitude and phase.", "H05_nyquist_by_potential"),
    MO("H07_Ru_Rct_C", "Impedance", "Resistances and capacitance at each potential (half-cell)",
       "Uncompensated and charge-transfer resistance and capacitance against potential."),
    MO("H08_Ru_vs_time", "Impedance", "Uncompensated resistance over time (half-cell)",
       "A rise often means flooding of the electrode or salt in it."),
    MO("04_initial_PEIS", "Impedance", "Spectrum of the fresh cell",
       "Impedance before the experiment."),
    MO("08_GEIS_after_ramp", "Impedance", "Spectrum after the ramp",
       "Impedance after the current ramp."),
    MO("09_loop_GEIS", "Impedance", "Spectra across the loops",
       "How the impedance changes loop by loop."),
    MO("10_HFR_all_EIS", "Impedance", "Ohmic resistance of every spectrum",
       "High-frequency resistance from every impedance measurement."),
    XO("16_Nyquist_all", "Impedance", "All spectra overlaid",
       "Every spectrum in one plot.", "09_loop_GEIS_evolution"),
    XO("22_bode_phase", "Impedance", "Phase across the loops",
       "Bode phase of the loop spectra.", "09_loop_GEIS_evolution"),
    # DRT and circuit fit
    XO("83_ECM_fit_loop", "DRT and circuit fit", "Circuit fit of the first, middle and last spectrum",
       "Three spectra with their fit. Since 2.1: 651_EIS_DRT_loopNN.", "601_ECM_fit_selected"),
    XO("72_EIS_arc_overlay", "DRT and circuit fit", "The arcs of the circuit, every spectrum",
       "One spectrum with each arc of its fitted circuit drawn on it, one picture per spectrum. Since 2.1: "
       "651_EIS_DRT_loopNN.", "601_ECM_fit_selected"),
    Entry("73_EIS_process", "DRT and circuit fit", "Resistance of each arc and FE",
          "Resistance of each arc of the circuit against time, above the FE. Not made since 2.1: the arcs "
          "carried the names of processes.", False, "", "701_oscillation_overview", True),
    XO("23_drt_loops", "DRT and circuit fit", "DRT across the loops",
       "Distribution of relaxation times of the loop spectra.", "09_loop_GEIS_evolution"),
    # Oscillations
    MO("73_control_index", "Oscillations", "Low-frequency against high-frequency resistance",
       "The ratio of the low-frequency to the high-frequency windows with the H₂ FE. Not made since 2.1."),
    XO("78_oscillation_window_", "Oscillations", "One transition in detail",
       "FE, potential, window resistances, DRT map and peak positions around one transition. Since 2.1: "
       "703_oscillation_cycleNN.", "701_oscillation_overview and 702_DRT_peak_shift"),
    MO("72_degradation", "Oscillations", "Slow changes over the hold",
       "What changes steadily rather than in cycles. Since 2.1 as numbers in 701_oscillation_summary.txt and "
       "701_degradation_metrics.csv."),
    MO("71_arc_growth", "Oscillations", "How much each resistance grows in a cycle",
       "The rise of each frequency window from the quiet stretch before a transition to its peak. Since 2.1 "
       "in 702_DRT_peak_shift and 702_arc_growth_per_cycle.csv."),
    # Before and after, capacitance
    MO("H09b_DLC_vs_time", "Before and after, capacitance", "Double-layer capacitance over time (half-cell)",
       "The capacitance from each set of voltammograms."),
    MO("H09_CVA_DLC", "Before and after, capacitance", "Voltammetry and capacitance (half-cell)",
       "Cyclic voltammograms at several scan rates and the capacitance fitted to them."),
    MO("05_initial_CVA", "Before and after, capacitance", "Voltammetry of the fresh cell",
       "Cyclic voltammograms at several scan rates."),
    MO("06_CVA_after_ramp", "Before and after, capacitance", "Voltammetry after the ramp",
       "The reference state for the double-layer capacitance."),
    MO("07_loop_CVA", "Before and after, capacitance", "Voltammetry across the loops",
       "How the voltammogram changes loop by loop."),
    MO("11a_DLC_vs_loop", "Before and after, capacitance", "Double-layer capacitance per loop",
       "The capacitance of each loop, with the scan-rate fits."),
    XO("50_DLC_CV_fit_loop", "Before and after, capacitance", "Capacitance fit of one loop",
       "Current against scan rate of one loop with its fitted line: one picture per loop.", "803_DLC_CV_trend"),
    XO("11b_DLC_growth", "Before and after, capacitance", "Capacitance change",
       "The same capacitance relative to the state after the ramp.", "11a_DLC_vs_loop"),
    XO("11c_DLC_EIS_apex", "Before and after, capacitance", "Capacitance from the impedance arc",
       "A cross-check from the top of the Nyquist arc.", "11a_DLC_vs_loop"),
    # Method checks
    MO("40c_DLC_CV_free_vs_zero", "Method checks", "Capacitance: line through the origin or with an offset",
       "The capacitance of every loop from a line forced through zero and from one with a free intercept."),
    XO("40a_DLC_CV_zero_intercept_fit", "Method checks", "Capacitance fit through the origin",
       "Current against scan rate with the line through zero.", "40c_DLC_CV_free_vs_zero"),
    XO("40b_DLC_CV_zero_intercept_vs_loop", "Method checks", "Capacitance through the origin, per loop",
       "The capacitance from the line through zero over the loops.", "40c_DLC_CV_free_vs_zero"),
    MO("S5b_peak_metrics", "Method checks", "How the window resistances are read",
       "One DRT with the frequency windows, their resistance (the area) and centroid frequency. Not made "
       "since 2.1."),
]

# The start of a file name until version 2.0, and what it is since 2.1, for
# figures and for the tables written next to them. Longer starts come first
# where one is the beginning of another.
RENAMED: list[tuple[str, str]] = [
    ("00b_procedure", "001_procedure"), ("80_experiment_map", "002_experiment_map"),
    ("00_GC_sampling", "003_GC_sampling"), ("01A_FE_vs_time", "101_FE_vs_time"),
    ("01_FE_calculation", "101_FE_calculation"), ("80_FE_vs_", "102_FE_vs_"), ("80_FE_per_", "102_FE_per_"),
    ("01b_ADM_diagnostic", "103_ADM_diagnostic"), ("03_liquid_products", "104_liquid_products"),
    ("81_FE_stacked_vs_", "151_FE_stacked_vs_"), ("01B_FE_summary_table", "152_FE_summary_table"),
    ("02E_carbon_balance", "201_carbon_balance"), ("02_carbon_balance", "201_carbon_balance"),
    ("02A_CO2_outlet_vs_FE", "251_CO2_outlet_vs_FE"), ("02B_CO2_crossover_balance", "252_CO2_crossover_balance"),
    ("02C_CO2_vs_anolyte", "253_CO2_vs_anolyte"),
    ("02D_CO2_theoretical_vs_actual", "254_CO2_theoretical_vs_actual"), ("14b_MFC_pressure", "301_MFC_pressure"),
    ("pH_vs_time", "302_pH_vs_time"), ("conductivity_vs_time", "303_conductivity_vs_time"),
    ("14_MFC_flow", "351_MFC_flow"), ("81_chronopotentiograms", "401_chronopotentiograms"),
    ("81_chronoamperograms", "401_chronoamperograms"), ("82_holds", "401_holds"),
    ("82_polarization", "402_polarization"), ("93_LSV", "403_LSV"), ("98_partial_current", "404_partial_current"),
    ("99_OCV", "405_OCV"), ("94_LSV", "451_LSV"), ("80_raw_VI", "452_raw_VI"), ("82_electrode_", "453_electrode_"),
    ("47_EIS_nyquist_overview", "501_EIS_nyquist_overview"), ("85_EIS_loops_", "501_EIS_loops_"),
    ("46_EIS_randles", "502_EIS_randles"), ("95_EIS_randles_table", "502_EIS_randles_table"),
    ("83_nyquist_overlay", "503_nyquist_overlay"), ("86_HFR_vs", "504_HFR_vs"), ("87_Rct_vs", "505_Rct_vs"),
    ("88_capacitance_vs", "506_capacitance_vs"), ("84_three_electrode", "507_three_electrode"),
    ("93_three_electrode", "508_three_electrode"),
    ("94_three_electrode_potential", "406_three_electrode_potential"), ("84_nyquist_grid", "551_nyquist_grid"),
    ("85_bode_overlay", "552_bode_overlay"), ("92_hold_nyquist", "553_hold_nyquist"),
    ("91_hold_trends", "554_hold_trends"), ("79c_EIS_spectra_animation", "555_EIS_spectra_animation"),
    ("60_ECM_fit_selected", "601_ECM_fit_selected"), ("83_ECM_fit_table", "601_ECM_fit_table"),
    ("83_ECM_fit_sourcedata", "601_ECM_fit_sourcedata"), ("83_ECM_fit_loop_index", "601_ECM_fit_loop_index"),
    ("76_DRT_map", "602_DRT_map"), ("70S_EIS_DRT_spectra_hold", "602_EIS_DRT_spectra_hold"),
    ("61_EIS_DRT_waterfall", "603_EIS_DRT_waterfall"), ("97_EIS_DRT_spectra_per_", "603_EIS_DRT_spectra_per_"),
    ("98_DRT_spectra_", "603_DRT_spectra_"), ("62_EIS_ECM_multiarc", "604_EIS_ECM_multiarc"),
    ("96_EIS_DRT_ECM_table", "604_EIS_DRT_ECM_table"), ("63_DRT_ECM_table_", "604_DRT_ECM_table_"),
    ("74_total_impedance", "605_total_impedance"), ("98_electrode_DRT_comparison", "606_electrode_DRT_comparison"),
    ("60_EIS_DRT", "651_EIS_DRT"), ("62_ECM_", "652_ECM_"), ("75_oscillation_", "701_oscillation_"),
    ("72_degradation_metrics", "701_degradation_metrics"), ("77_DRT_peak_shift", "702_DRT_peak_shift"),
    ("78_DRT_peak_tracks", "702_DRT_peak_tracks"), ("71_arc_growth_per_cycle", "702_arc_growth_per_cycle"),
    ("78_oscillation_cycle", "703_oscillation_cycle"), ("79_oscillation_frequency", "751_oscillation_frequency"),
    ("70_hold_evolution", "752_hold_evolution"), ("79b_oscillation_animation", "753_oscillation_animation"),
    ("89_PEIS_initial_vs_final", "801_PEIS_initial_vs_final"), ("82_spectra_at_rest", "801_spectra_at_rest"),
    ("90_CVA_initial_vs_final", "802_CVA_initial_vs_final"), ("90_CVA_DLC", "802_CVA_DLC"),
    ("51_DLC_CV_trend", "803_DLC_CV_trend"), ("50_DLC_CV_fit_set", "851_DLC_CV_fit_set"),
    ("64_EIS_DRT_lambda_scan", "901_EIS_DRT_lambda_scan"), ("70_EIS_credible", "902_EIS_credible"),
    ("71_EIS_peakdeconv", "903_EIS_peakdeconv"), ("65_EIS_lambda_loop", "904_EIS_lambda_loop"),
    ("68_EIS_KK_scores", "905_EIS_KK_scores"), ("S5c_stationarity", "906_stationarity"),
    ("81_DRT_cell_map_re_im", "951_DRT_cell_map_re_im"), ("81_DRT_we_map_re_im", "951_DRT_we_map_re_im"),
    ("81_DRT_ce_map_re_im", "951_DRT_ce_map_re_im"), ("81_DRT_map_re_im", "951_DRT_map_re_im"),
    ("81_DRT", "907_DRT"), ("S5a_lambda_sensitivity", "952_lambda_sensitivity"), ("S5d_why_DRT", "953_why_DRT"),
    ("66_EIS_compare", "954_EIS_compare"), ("67_EIS_compare", "955_EIS_compare"),
]
_OLD_FIRST = sorted(RENAMED, key=lambda p: -len(p[0]))
_NEW_FIRST = sorted(RENAMED, key=lambda p: -len(p[1]))


def current_name(name: str) -> str:
    """The name this version gives the figure or table an earlier version
    called `name`; `name` itself when it was not renamed."""
    name = str(name)
    for old, new in _OLD_FIRST:
        if name.startswith(old):
            return new + name[len(old):]
    return name


def current_prefixes(prefix: str) -> list[str]:
    """What the start of a name stands for now (the setting
    SKIP_FIGURE_PREFIXES). The start of a name of this version is returned as
    it is. One of an earlier version gives the new start, or each of them when
    it covered several figures ("62" for 62_ECM_R1_trend and for
    62_EIS_ECM_multiarc_params). A start that names nothing is returned as it is."""
    prefix = str(prefix)
    if not prefix or any(e.start.startswith(prefix) or prefix.startswith(e.start) for e in GUIDE if not e.old) \
            or any(new.startswith(prefix) or prefix.startswith(new) for _, new in RENAMED):
        return [prefix]                      # the start of a name of this version
    out = []
    for old, new in _OLD_FIRST:
        if prefix.startswith(old):
            return [new + prefix[len(old):]]
        if prefix and old.startswith(prefix) and new not in out:
            out.append(new)
    return out or [prefix]


def earlier_names(name: str) -> list[str]:
    """The names versions before 2.1 could have given the file `name`
    (empty when it was not renamed)."""
    name, out = str(name), []
    for old, new in _NEW_FIRST:
        if name.startswith(new) and old + name[len(new):] not in out:
            out.append(old + name[len(new):])
    return out


def find(folder, name: str):
    """The file `name` in `folder` as a Path, or the same file under the name
    an earlier version gave it; None when neither is there."""
    folder = Path(folder)
    for n in [str(name), *earlier_names(name)]:
        if (folder / n).is_file():
            return folder / n
    return None


def _lookup(name: str) -> Entry | None:
    for e in GUIDE:
        if name.startswith(e.start):
            return e
    return None


def entry(name: str) -> Entry | None:
    """The guide entry of a figure (None for one the guide does not know). A
    name of an earlier version gives the entry of what the figure is now."""
    name = str(name)
    return _lookup(name) or (_lookup(current_name(name)) if current_name(name) != name else None)


def is_extra(name: str, present=()) -> bool:
    """True for a figure that repeats what a main figure shows. `present`:
    the names of the figures of the run, for the few figures that are an
    extra only when another one exists (a DRT waterfall next to a DRT map)."""
    if str(name).endswith("_plain"):
        return True
    e = entry(name)
    if e is None:
        return False
    if e.extra:
        return True
    return bool(e.unless) and any(current_name(str(p)).startswith(e.unless) for p in present)


def topic(name: str) -> str:
    e = entry(name)
    return e.topic if e else "Other"


def number_fits(e: Entry) -> bool:
    """True when the number of a figure of this version says its topic and
    whether it is a main figure or an extra."""
    n = e.start[:3]
    if e.old or not n.isdigit() or e.topic not in TOPICS[:10]:
        return False
    return int(n[0]) == TOPICS.index(e.topic) and (int(n[1:]) >= FIRST_EXTRA) == e.extra and int(n[1:]) > 0


def instead_of(e: Entry) -> str:
    """Where to look instead of an extra, in words: the title of the main
    figure it names, or the phrase itself when it names none (a table)."""
    if not e or not e.instead:
        return ""
    other = entry(e.instead) if " " not in e.instead else None
    return f"the figure “{other.title}”" if other else e.instead


def describe(name: str) -> tuple[str, str]:
    """(title, what it shows); the name itself for a figure the guide does not know."""
    e = entry(name)
    return (e.title, e.about) if e else (str(name).replace("_", " "), "")
