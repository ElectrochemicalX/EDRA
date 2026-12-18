<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="edra/ui/assets/logo_full_dark.svg">
    <img src="edra/ui/assets/logo_full.svg" alt="EDRA: Electrolyser Data and Relaxation-time Analysis" width="440">
  </picture>
</p>

# EDRA

**Electrolyser Data and Relaxation-time Analysis.** Processes one CO₂ electrolysis experiment (EC-Lab electrochemistry, Shimadzu GC,
ADM outlet flow, MFC, pH and conductivity) into Faradaic efficiencies, EIS / DRT
analysis, capacitance and publication-ready figures and tables, through a
browser-based app.

## Starting the app

Get the app from [github.com/ElectrochemicalX/EDRA](https://github.com/ElectrochemicalX/EDRA): press the green
**Code** button, choose **Download ZIP** and unzip it where you keep your
work (or `git clone https://github.com/ElectrochemicalX/EDRA`).

You need **Python 3.12, 3.13 or 3.14** ([python.org](https://www.python.org/downloads/)).
Newer versions such as 3.15 do not work yet, because some packages (e.g. `cvxopt`)
have no ready-made build for them. You can install 3.13 alongside a newer Python;
the launcher picks a supported one by itself.

| Windows | macOS |
|---|---|
| Double-click **`start_app.bat`** | Double-click **`start_app.command`** (first time: right-click → Open) |

The first start installs the required packages into a private Python
environment (a few minutes, once): on Windows in
`%LOCALAPPDATA%\EDRA\venv`, on macOS in the project's `.venv` folder.
On Windows it lives outside the project folder because some packages contain
deeply nested files, which can exceed Windows' 260-character path limit when
the project sits in a long folder path. The app then opens in your web browser.
Keep the black window open while you use it; close it to stop the app.

<details><summary>Starting it by hand instead</summary>

```bash
py -3.13 -m venv .venv          # macOS/Linux: python3.13 -m venv .venv
```
```bash
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
```
```bash
pip install --only-binary=:all: -r requirements.txt
```
```bash
streamlit run app.py
```
</details>

## Updating the app

Your own work lives in three folders inside the app folder: `results/` (all
runs), `config/presets/` (saved settings) and `config/calibrations/` (GC
calibration sets). To update, download the new version from
[the GitHub page](https://github.com/ElectrochemicalX/EDRA) and **copy its files
over the old folder** (choose *Replace the files* when Windows asks), rather
than deleting the old folder: that keeps these three. Or copy the three
folders into the new one before deleting the old. Then start `start_app.bat`
as usual.

## Using it

The sidebar follows the work on one experiment in four numbered steps, and
every page shows the same four steps at the top with what is done:

| Step | What you do there |
|---|---|
| **1 · Data** | Choose the experiment folder (paste the path, *Browse…*, or pick a recent one). You get **the procedure of the experiment as a schematic and in words**, read from the potentiostat files (below), which file was found for each instrument, a **timeline of when each instrument recorded**, and warnings such as a gap in EC-Lab data while the GC was still sampling. Files are found by their names (for example an Excel or CSV file with ADM in its name); if one is named differently, or several fit, pick it under **Files → Choose the files yourself**. Potentiostat data can be EC-Lab files or **Metrohm NOVA** text files (below). Fill in the **experiment details** (sample, catalyst, loading, membrane, electrolyte, …); they are saved as `experiment.yaml` in the experiment folder and copied into every run. |
| **2 · Settings** | *How much to analyse* (quick, standard or detailed; below), then cell area, catalyst, GC slopes, flow window and filter, figure choices… *Common* shows the usual ones, *All options* all ~200, *Changed* only yours, and *Find an option* searches names and explanations. Hover ⓘ for explanations; changed options are marked •. |
| **3 · Run** | Choose **what to analyse** (everything, or a custom run of only some parts; below), then start the analysis. It runs **in the background**: the page shows the stage and a progress bar, the sidebar shows it on every other page, and *Stop* ends it. You can keep using the app or close the browser. The *Several experiments* tab queues many folders. |
| **4 · Results** | Opens on a **Summary**: key numbers, an interactive FE plot with error bars and the flagged points marked, and the list of points to look at. Then *Figures* (the main figures by topic, each with what it shows), *Carbon balance*, *Tables & workbooks*, *Report & share* (PDF report, publication data package) and *Details*. |

**Two example experiments** come with the app, in `Example Data/` (its README
describes them and their files). `Current controlled` is a full cell held at
100 mA cm⁻² for 74 h with an impedance spectrum every 22 min; a new
installation opens with it, so *Data* → *Run* gives a first result.
`Potential controlled` is a half cell held at four potentials; load the preset
`example_potential_controlled` on the *Settings* page for it.

Then, under *Go further*:

| Page | What it is for |
|---|---|
| **Make a plot** | Figures on demand (below). |
| **Compare runs** | Key numbers of many runs side by side, **replicates as mean ± SD**, overlaid curves, and any number against any experiment detail (e.g. FE CO vs catalyst loading). |
| **All runs** | Every run made so far in one table. Mark the run that counts as **final** (★), add a note, see **which settings differ between two runs**, reuse a run's settings, or delete a run. |
| **GC calibration** | Keep several GC calibrations as dated sets and choose which one a run uses, by name or automatically by the experiment's date (below). |

Under *Help*: **Help** (the four steps, what every figure shows, every option
with its default, common questions) and **About and credits** (version, how to
cite, the methods and libraries the app uses, with their references).

The *Overview* page lists the experiments opened recently and the key numbers
of the latest run. The sidebar also has **presets**: saved sets of changed
options, e.g. one per catalyst or cell.

**Back to the defaults:** *Settings → Reset* puts every option back to its
default (it first says how many differ, and which). The experiment that is
open, the files chosen for it and other file locations are kept. *Reset to
defaults* in the sidebar does the same.

**Report a problem** (sidebar, every page): write what happened and save the
report file. It holds your description, the app version, the system and
package versions, the options you changed, the files found for the experiment
with the warnings of the data check, and the log of the run that is open. It
holds no measurement data, and the window shows what is in it. Your home
folder (the part of a path that carries your account name) is written as `~`
in it; other folder and file names are kept, because they often show what
went wrong.

The window then opens **a new issue on the GitHub page of the app**
([github.com/ElectrochemicalX/EDRA/issues](https://github.com/ElectrochemicalX/EDRA/issues)) with your
description filled in: drag the saved file into the text box of the issue to
attach it and press *Create*. That needs a free GitHub account, and an issue
can be read by anyone, so look through *What the file contains* first.

Where reports go is set in `config/app.yaml`. A group that looks after its own
copy can name its own page there and add an address; the window then also
offers an email to that person:

```yaml
repository: https://github.com/ElectrochemicalX/EDRA     # the GitHub page of the app
support_email: name@university.edu                    # optional
support_name: Jane Smith
```

The window then has a button that opens an email to that person, with the
subject and your description filled in. Attach the saved file to it yourself:
a page in a browser cannot hand a file to an email program.

### The procedure: read from the files, and what follows from it

The app does not ask what kind of experiment it is. It reads the procedure
from the headers of the potentiostat files (`engine/ec_procedure.py`): every
step with its technique, set point, duration, frequency range or scan rates,
and how often the method repeated it. The **Data page** shows the result
before anything is analysed:

- a **schematic**: one block per step with a small picture of what was applied
  (a held level, a staircase, a sine for an impedance spectrum, a triangle for
  voltammetry), the loops of the method in a frame with the number of repeats,
  and the same steps on the clock;
- the procedure **in words**, and what a run will make from it.

Every run saves the schematic as `001_procedure` and the description as
`procedure.json`.

There is **one analysis for every experiment**. What a run makes follows from
what the files contain, step by step, not from a kind of experiment:

| In the files | What is made from it |
|---|---|
| holds at a set current or potential (CP, CA, or held by the impedance steps) | one row per hold with its potential, iR-free potential and current density (`401_holds.csv`); the polarisation curve; the traces over time |
| GC injections during the holds | Faradaic efficiency and carbon balance of every injection; the averages per hold and per level (`102_FE_per_hold.csv`, `102_FE_per_level.csv`) |
| impedance spectra, galvanostatic or potentiostatic | high-frequency resistance, circuit fit and DRT of every spectrum; spectra under load and at rest (`801_spectra_at_rest.csv`) are told apart |
| six spectra or more under load | the series followed over time: DRT map, resistance of each frequency window, their link to the selectivity |
| a series repeated at one level (a long hold) | the windows of time around each cycle (`703_oscillation_cycleNN`) and the oscillation analysis (figures 7xx) |
| cyclic voltammograms at several scan rates | double-layer capacitance of every set (`802_CVA_DLC.csv`) and its trend |
| linear sweeps | the sweep, its onset and its Tafel slope |
| open-circuit steps | the open-circuit potential over time |

The levels can be currents or potentials; file and figure names say which
(`504_HFR_vs_current` or `504_HFR_vs_potential`). Each quantity is calculated in
one place whatever the experiment (see *How the analysis is organised* below).

The files cannot say for certain **what the recorded potential is**: the cell
voltage (full cell), or one electrode against a reference (half-cell). The app
decides from the procedure (a cell whose load is set by potential only, or
which is only swept, is taken as a half-cell) and says so on the Data page and
in the log. The option *Cell* (`CELL`: `auto`, `full`, `half`) overrides it.

**One figure per spectrum** (`651_EIS_DRT_loopNN`, extras) for every procedure,
in the look of `601_ECM_fit_selected`: (a) the Nyquist plot with the fitted
circuit and one semicircle per circuit element, (b) the DRT with its fit error
(and its credible band when one was computed), (c) the residual of the circuit
fit against frequency. Semicircles and DRT windows share the colours of the
frequency windows. It is the only figure of a single spectrum with its fit.

**Scan rates of the voltammograms** are read from the files (EC-Lab files, and
the files the app writes from NOVA data). The capacitance is fitted on every
recorded rate; `DLC_SCAN_RATES` names the ones to fit instead. *CV scan rates*
(`SCAN_RATES`) is read only for files that do not record their rates.

### How much to analyse: quick, standard, detailed

*Settings → How much to analyse* sets a group of options at once.

| | What a run makes | Time |
|---|---|---|
| **Quick** | the main figures; no workbooks, no method checks; of a long series of spectra every fourth is fitted | shortest |
| **Standard** | every spectrum fitted, the method checks, the workbooks, the main figures | as before |
| **Detailed** | all figures, also the figure of every single spectrum (`651_EIS_DRT_loopNN`) and the whole series in windows of time (`752_hold_evolution_…`), the peak deconvolution of the DRT for the first, middle and last spectrum, both videos | a minute or two more |

The two files are `config/analysis/quick.yaml` and `detailed.yaml`; change them
to your taste. Every option they set can still be changed on its own; the
choice then reads *Custom*.

*Detailed* leaves no figure out. A figure that is still missing has a reason,
and the log of the run says it: the figures of the oscillation cycles
(`702_DRT_peak_shift`, `703_oscillation_cycleNN`) need a cycle
to show, the figures against the electrode potential need a reference
electrode, and the peak fit is drawn for three spectra
(`EIS_DRT_PYDRT_PEAK_LOOPS: all` draws it for every spectrum).

Two figures are **off at every depth** and are switched on one by one under
*Settings* when you want them; choosing a depth switches them off again:

- the credible band of the DRT (`902_EIS_credible_loopNN`):
  `EIS_DRT_PYDRT_CREDIBLE_LOOPS: representative` for the first, middle and
  last spectrum, `all`, or a list of spectrum numbers. A band is sampled,
  about a minute per spectrum whatever the size of the experiment, and the
  log says which one it is at.
- the scan of the regularisation parameter (`901_EIS_DRT_lambda_scan`):
  `EIS_DRT_LAMBDA_SCAN: true`.

### Videos

Both are optional (*Settings → Animation*), off unless asked for, and play
under *Results → Figures*:

- **the measured impedance spectra over time** (`EIS_ANIMATION`): one frame per
  spectrum, the Nyquist plot with the spectra before it fading out, the same
  spectrum against frequency, and the Faradaic efficiency and potential on the
  clock. Nothing is fitted; it is made for every procedure with two spectra or
  more, in about a second per ten spectra.
- **the DRT over time** (`OSC_ANIMATION`): the DRT as a moving curve beside
  the selectivity and the resistance of each frequency window. Slow (minutes).
  Its time axis is that of the series, and its title (`OSC_ANIM_TITLE`,
  "Tracking resistances with operando DRT") holds for any series, with or
  without oscillations.

### What counts as an oscillation

For a series of spectra at one level the app looks for oscillations of the
selectivity in the Faradaic efficiency of H₂. A peak is counted as a cycle
when the FE rises by at least one percentage point and comes back by at least
as much (0.6 h before and after the peak), and when the load was not
interrupted around it. A set of voltammograms, a rest or another current
between two holds is such an interruption: the bump of the FE that follows it
is the answer of the cell to the procedure, not an oscillation of its own, and
so is a step up that stays up. These peaks are listed with the reason in
`701_oscillation_summary.txt` and in the log, and no period is given from
them. The cell voltage is not part of the rule. The two numbers are options
(`OSC_MIN_AMPLITUDE_PCT`, `OSC_PHASE_OFFSET_H`). An experiment that is
interrupted more often than about every hour and a half cannot show a cycle
by this rule: an oscillation, if there is one, cannot be told from the answer
to the procedure.

### The figures of a series, and what they do not say

A series of spectra at one level is shown once in each of these, all in the
colours and the page width of the paper figures:

| Figure | What it shows |
|---|---|
| `701_oscillation_overview` | the FE, the resistance of each frequency window, the DRT map and the ohmic resistance on one time axis |
| `702_DRT_peak_shift` | for every cycle the DRT before, at and after the peak of the H₂ FE; below, what the peak changed: the resistance of each frequency window, the ohmic resistance and their total, and the centre frequency of each window |
| `703_oscillation_cycleNN` | one figure per cycle. One row per window of time (two windows before the peak, the one with the peak, one after): the Nyquist plots with their fits, the DRT over the frequency windows, and the cell voltage with the FE of CO and H₂. Everything is coloured by time, and a mark on the voltage panel shows when each spectrum was recorded |
| `602_DRT_map`, `605_total_impedance` | the DRT of the whole series as a map; the window resistances stacked to the total |
| `752_hold_evolution_…` (extra) | the whole series drawn like `703`, four windows to a page |
| `751_oscillation_frequency` (extra) | periodograms of the FE and of the window resistances, and the time from each peak to the next (peaks that are not evenly spaced are not given one period) |

The windows of time are `HOLD_WINDOW_H` hours long (1.5 h) and lie on one grid
from the start of the series, so a window means the same in every figure. The
numbers behind the figures are in `701_oscillation_summary.txt`,
`702_DRT_peak_shift_table.txt`, `701_oscillation_bands.csv`,
`701_degradation_metrics.csv` (slow changes over the series) and
`702_arc_growth_per_cycle.csv`.

**No peak, arc or frequency window is given the name of a process.** A peak is
described by its frequency and its resistance, and the resistances are read in
frequency windows (`OSC_FIXED_BANDS`: 0.1–2 Hz, 2–20 Hz, 20–250 Hz, ≥ 250 Hz)
that are named by their frequencies. What a window means in a given cell is
for the researcher to decide. If you want a line of your own under each bar of
the DRT video, add `role: "your text"` to a window in `OSC_FIXED_BANDS`; it is
shown nowhere else.

### Figures of a run: the main ones, in one look

A run draws the **main figures**: each piece of information once. *Results →
Figures* lists them by topic, each with a title and one line that says what it
shows; *Help → Figures* has the same list for every kind of experiment.

**The number at the start of a name is the topic**, so the `figures` folder,
sorted by name, reads topic by topic. Tables carry the number of the figure
drawn from them (`101_FE_vs_time`, `101_FE_calculation.csv`).

| Number | Topic | Number | Topic |
|---|---|---|---|
| `0xx` | Overview: procedure, map of the experiment | `5xx` | Impedance |
| `1xx` | Faradaic efficiency | `6xx` | DRT and circuit fit |
| `2xx` | Carbon balance | `7xx` | Oscillations |
| `3xx` | Flow, pH, conductivity | `8xx` | Before and after, capacitance |
| `4xx` | Voltage and current | `9xx` | Method checks |

Within a topic the main figures count from `x01` and the extras from `x51`.
[`docs/figure_numbers.md`](docs/figure_numbers.md) lists every figure and table
by number.

The **extras** repeat what a main figure shows: one curve of a figure that has
all of them, the same spectra as a Bode plot, a table drawn as a picture, one
picture per spectrum, single views of the CO₂ crossover that the carbon-balance
figure covers. They are not drawn unless you set *Figures to draw* to `all`
(*Settings → Figures and output*, option `FIGURE_SET`).

The long hold of the example draws 36 figures with the default; with `all` it
also draws one figure per spectrum and per CV set, several hundred for its 200
spectra.

The **plotted data of every figure, extras included, are written to
`figures/figure_data/` either way** (one CSV per figure and an index), so a
script that reads those files does not depend on this option.

All figures get one look when they are saved (`engine/house_style.py`): text
of 5.5–7 pt and lines of 0.4–1 pt at the width of a journal page (183 mm),
whatever size the figure was drawn at; sentence-case titles and axis labels;
no grid; legends without a box; Nyquist panels with equal axes. Each product
has one colour everywhere, also in the plots the app draws itself: CO crimson,
H₂ purple, CH₄ teal, C₂H₄ gold (defined once, in `engine/edra_products.py`).
`PUBLICATION_STYLE: false` switches the look off.

`601_ECM_fit_selected` is the figure to judge the circuit fits by: up to six
spectra spread over the run, each with its measured points, the fit, and one
semicircle per circuit element in the colour of the frequency window it lies
in. The figure of a single spectrum (`651_EIS_DRT_loopNN`) is drawn the same
way and adds the DRT and the residual of the fit.

### Make a plot: figures on demand

* **Plot builder**: pick a table of the run and choose the X and Y columns.
  You can add a second series on a right-hand axis from another table, colour
  by cycle, loop or file, set the X/Y range, and use log axes. Every table with a
  time has the column *Time since start of electrolysis (h)*, so FE, cell
  voltage, HFR and DRT bands can be overlaid on the same time axis.
* **Redraw a figure**: any figure the run saved can be redrawn from its
  plotted data with a new X/Y range (e.g. one oscillation), log axes, or new
  labels.
* **The numbers of a figure**: click a figure under *Results → Figures*. Next
  to *Download PNG* and *Redraw in Explore* the window offers the plotted data
  as an **Excel workbook** and as CSV. The workbook is laid out for plotting
  elsewhere: one sheet per panel, each curve in its own pair of columns (x,
  y), the axis labels in row 1 and the legend entries in row 2 (in Origin:
  Long Names = row 1, Comments = row 2). A colour map such as the DRT map is
  one table, x across and y down. The CSV is the same numbers as one long
  table with a row per plotted point.
* **Save**: choose the size (single, 1.5 or double journal column, slide, or
  custom), the format (PNG, PDF or SVG) and the DPI. The file is drawn in the
  publication style of the other figures. *Prepare download* gives you the
  file; *Save to the run folder* writes it to `custom_figures/` with a small
  `.json` that records how it was made.
* **Saved plots**: *Save as a reusable plot* keeps the plot definition (not
  the data) in `config/plots/`, so the same plot can be made for any other run
  in one click.

### Uncertainty, efficiency and timing

Every GC point carries more than its FE (all in `101_FE_calculation.csv`):

* **± on each FE** (`u_FE_CO`, `u_FE_H2`, `u_FE_total`, in percentage points,
  standard uncertainty k = 1), drawn as error bars. Always included: the
  standard error of the median outlet flow in its window and the scatter of
  the current before the injection. Add what the data cannot show under
  *Settings → 3*: the flow meter's accuracy (`U_FLOW_METER_PCT`), the GC
  calibration (`U_GC_CALIBRATION_PCT`, which the calibration page works out)
  and the current measurement (`U_CURRENT_PCT`). Flow and current are common
  to all products, so they do not average out in the total FE.
* **Performance**: current density and the partial current density of each
  product; for a full cell also the cell voltage at the injection, the
  **energy efficiency** (FE × E° / cell voltage, E° = 1.333 V for CO) and the
  **energy per kg of CO**. The cell voltage is not iR-corrected.
* **Gas transit time** (`GC_DELAY_MIN`, default 0): the gas the GC analyses
  left the cell some minutes earlier. Set the delay (tubing, trap and drying
  column volume ÷ outlet flow) and the current, the *settling* flag and the
  pairing of FE with impedance data (DRT, oscillation analysis) are taken
  that much earlier. The full-cell FE workbook follows the same delay; the
  half-cell workbook does not (it averages the current around the injection).

### Cu catalysts: C₂H₄ as the main product

Set *Settings → 2 → Cathode catalyst* to **Cu** and the run counts CH₄ and
C₂H₄ as well (their slopes are under *Settings → 3*). The app then treats
**C₂H₄**, the C₂₊ product the GC measures, as the main product instead of CO:

* *Results* leads with the mean and peak FE of C₂H₄, then CO, CH₄, H₂ and the
  total of the gas products; *All runs* and *Compare* show C₂H₄ as the FE of
  the run; the stability numbers (first and last 2 h, trend) are those of
  C₂H₄.
* Extra numbers per GC point, in `101_FE_calculation.csv`:

  | Column | Meaning |
  |---|---|
  | `FE_CO2RR` | FE of the carbon products, CO + CH₄ + C₂H₄ |
  | `C2_C1_ratio` | FE(C₂H₄) / (FE(CO) + FE(CH₄)) |
  | `S_C2H4_pct` | carbon selectivity: the share of the carbon in the gas products that is in C₂H₄, 2y(C₂H₄) / (y(CO) + y(CH₄) + 2y(C₂H₄)) |
  | `EE_C2H4_pct`, `SEC_C2H4_kWh_kg` | energy efficiency to C₂H₄ (E° = 1.150 V) and energy per kg of C₂H₄ (full cell) |

* `101_FE_calculation.txt` adds a C₂H₄ table per current density (mean, peak,
  partial current density, C₂H₄/C₁, carbon selectivity).
* For a run, a current step or a bar in a figure, C₂H₄/C₁ and the carbon
  selectivity are ratios of the means (mean FE of C₂H₄ over mean FE of CO +
  CH₄), not the mean of the single-point ratios, which one point with little
  CO would dominate.

**Liquid products are not measured by the GC.** Ethanol, acetate, propanol
and formate stay in the electrolyte. On Cu the total FE of the gas products
therefore stays below 100 % by their share; the figures call the rest "not
measured by the GC". If you quantify them, enter them (next section).

### Liquid products (NMR, HPLC)

*1 · Data → Liquid products* takes one row per product, with **one** of:

| You have | Enter | The app does |
|---|---|---|
| the FE already | FE (%) | uses it as it is |
| the amount found | Amount (µmol) | FE = n·F·N / Q |
| a concentration | Concentration (mM) and Volume (mL) | amount = c·V, then the same |

Q is the charge of the **whole electrolysis** (∫|I| dt; an impedance sweep
without current samples is bridged, pauses longer than 15 min are not
counted), so the liquid must have been collected over the whole run. Add up
several reservoirs (anolyte, cold trap) and enter the total. Known products
and their electrons per molecule: formate 2, methanol 6, acetate 8, ethanol
12, acetaldehyde 10, ethylene glycol 10, n-propanol 18, allyl alcohol 16,
propionaldehyde 16, acetone 16.

The list is kept as `liquid_products.yaml` in the experiment folder and used
by every later run, which writes `104_liquid_products.csv` / `.json` and adds
to the key numbers:

| Number | Meaning |
|---|---|
| FE of each liquid, FE liquids | as entered or calculated; their sum |
| FE C₂₊ | mean FE of C₂H₄ + liquids with two or more carbon atoms |
| C₂₊ / C₁ | FE C₂₊ / (mean FE of CO and CH₄ + liquids with one carbon atom) |
| FE total (gas + liquid) | mean FE of the gas products + all liquids |

These are **run averages**: one number per product, not one per GC injection.
They are not points in the FE-over-time plots and have no peak; the
comparison figures show them in the *Average* panel, in the product split (as
C₂₊ liquids and C₁ liquids) and under *Key numbers*. A total above 105 % is
reported. Without the app: `LIQUID_PRODUCTS` in a settings file.

The Data page warns when the experiment details name a Cu catalyst, or the GC
itself reports C₂H₄, while the setting is still Ag.

### GC calibration: several sets by date

Every GC calibration is kept as a **dated set**: the day it was measured, a
name, the slopes it gave and, optionally, their uncertainty. The *GC
calibration* page lists them and lets you add one (type the numbers, or work
them out from calibration-gas injections), edit it or delete it.

*GC calibration* under *Settings → 3* (and on the calibration page) says which
one a run uses:

| Choice | Slopes used |
|---|---|
| **The slopes typed in the settings** | `GC_SLOPE_…`, as before (the default) |
| **Automatic** | the set in force on the day of the experiment: the newest set measured on or before its first GC injection |
| **one set by name** | that set, whatever the date of the experiment |

With *Automatic*, a batch of experiments from different months gives each one
the calibration of its own date. A set replaces the slopes of the gases it
holds; a gas it does not hold keeps the slope typed in the settings. The Data,
Settings and Run pages say which set applies to the open experiment and how
many days before it was measured. If no set is old enough for an experiment,
the run stops before it starts and says so.

Each run writes the slopes it used into its `settings_used.yaml` and names
the set in `GC_CALIBRATION_USED`, `run_info.json`, the log and the report.
Adding or changing sets later therefore never changes what an existing run
used, and repeating a run from its recorded settings gives the same numbers.

**Working out slopes from injections.** The second tab reads a folder of GC
files of calibration-gas injections, takes the concentration of each gas, and
gives each slope with its repeatability (relative standard deviation of the
injections; for several concentration levels, a line through the origin with
R²). It shows the change from the slopes now in the settings and saves the
result as a calibration set.

Sets are small files in `config/calibrations/` (format in the README there).

### Data quality: flags and degraded steps

Every GC point gets **quality flags** (column `qc_flags` of
`101_FE_calculation.csv` and of the FE workbook):

| Flag | Meaning (thresholds in *Settings → 3*) |
|---|---|
| `no_flow`, `low_flow` | no outlet-flow reading, or below `QC_MIN_FLOW_SCCM` |
| `no_current` | no current sample close enough |
| `stale_current` | the current sample is more than `QC_MAX_I_AGE_MIN` from the injection |
| `settling` | within `QC_SETTLE_MIN` of a current step or of the start |
| `fe_over_max` | total FE above `QC_MAX_FE_TOTAL` |

Flagged points stay in the tables and figures; by default every average uses
unflagged points only: Results, Compare, the report, the comparison figures,
the per-current averages in `101_FE_calculation.txt` and the Excel FE
workbook (there `s_AvgFlagged` on *Settings*
switches them back in). To drop points from the FE altogether, list the flags
under `QC_EXCLUDE`.

**Choosing which points count in the averages.** *Results → Summary → Which
points count in the averages* lists the flagged points (or every point, with
*Only flagged points* switched off) with a tick, *In the averages*. Tick a
flagged point to count it anyway; untick any point to leave it out; write the
reason next to it if you like. *All points of one kind* does this for every
point with one flag (for example all the `settling` ones). The FE of the
point itself is not changed, only whether it goes into the averages. The
choice is kept as `average_points.yaml` in the experiment folder, so every
later run does the same, and it applies from the next run: the page says so
and offers *Run again with this run's settings*. In the FE table the result
is the column `qc_in_average`; a choice made by hand is marked in `qc_by_hand`
(`in` / `out`) with the reason in `qc_note`.

In a **half-cell** run the averages are those of each potential (FE vs
potential). By default they take every GC point in the settled part of a
hold, flagged or not, so the table shows those as ticked. Untick a point to
leave it out of its potential's average; tick one outside the settled part
and it is counted for the hold that had started last before it.

**Excluding one point.** This goes further than leaving a point out of the
averages: an excluded point has no FE at all (blank in tables and figures).
On *Results → Summary*, click a point in the plot
(or box-select several), give the reason and exclude it. The list is kept as
`excluded_points.yaml` in the experiment folder, so every later run leaves
the same points out; they carry the flag `manual` and the reason in
`qc_note`. *Undo* brings a point back. Exclusions apply from the next run.

**Degraded steps**: where the analysis carried on after a problem (a file it
could not read, a fit that failed, a fallback method), it says so in the log as
`[degraded]`, and Results lists these steps, so a number made the second-best
way is never mistaken for one made as intended.

**The outlet-flow file was not saved.** Everything else can still be analysed
with **one outlet-flow value for the whole run**: on the Data page, under
*Files → Choose the files yourself*, enter it in sccm (shown when no
outlet-flow file is found; option `OUTLET_FLOW_SINGLE_SCCM`). The Faradaic
efficiency then assumes that the outlet flow did not change during the run.
The Data page, the log, the degraded steps of the run and the methods text of
the report say so. The carbon balance from the flow means nothing for such a
run, because the flow it would test is the number you typed.

### Carbon balance

For every GC injection the app closes the carbon balance of the cathode gas
(`engine/carbon_balance.py`, the same calculation for every experiment):

    CO₂ lost = CO₂ fed − CO₂ leaving − carbon in the gas products

and reports it **per electron**. Every electron makes one OH⁻ at the cathode,
so 0.5 CO₂ per electron means carbonate (CO₃²⁻) carries the charge through
the membrane, 1.0 means bicarbonate (HCO₃⁻), and less than 0.5 means part of
it crosses as OH⁻. It also gives the single-pass conversion, the CO₂
consumed, the carbon efficiency and the feed ratio. Results are on *Results →
Carbon balance*, in `201_carbon_balance.csv/.txt`, figure `201_carbon_balance`, the FE
workbook, Compare and the report.

The answer depends on how the flows are defined, so these are settings
(*Settings → 3*), not assumptions hidden in the code:

| Setting | Meaning | Default |
|---|---|---|
| `MFC_REF_TEMP_C` | reference temperature of the MFC's "sccm" (0, 20, 21.1 and 25 °C are all common; 8 % between 0 and 23 °C) | 23 |
| `MFC_GAS_FACTOR` | correction if the MFC is not calibrated for CO₂ | 1 |
| `MOLAR_VOLUME_L_MOL` | litres per mole at the outlet flow meter; also scales every FE (24.2 = 22 °C, 24.30 = 23 °C, 24.47 = 25 °C) | 24.2 |
| `OUTLET_FLOW_BASIS` | `dry` when a drying column (e.g. Drierite) sits before the outlet meter; `wet` removes the water vapour (2.8 % at 23 °C) | dry |
| `ANOLYTE_TYPE`, `ANOLYTE_CONC_M`, `ANOLYTE_VOLUME_ML` | the anolyte, for the check below | KHCO3, 0.05 M, 200 mL |

**GC closure.** The GC mole fractions (CO₂ + CO + H₂, + CH₄ + C₂H₄ for Cu)
should sum to 100 % of the dry outlet gas. When they do not (outside
100 ± `QC_CLOSURE_TOL_PCT`), the GC misses part of the gas or a calibration
is off. The app then shows two estimates of the CO₂ lost: *GC* (fractions as
calibrated) and *flow* (fractions rescaled to 100 %). They agree when the
closure is 100 %; otherwise read them as a range.

**Feed check.** GC injections taken before the electrolysis starts, with no
products in the gas, sample the feed itself; with a pure CO₂ feed the GC
should read about 100 % CO₂. The app reports what it reads, and the CO₂
slope that would make it read 100 %. A low reading means the closure gap is
in the measurement, not made by the cell. Running the
calibration standard through the same sampling path then tells whether only
the CO₂ calibration is off (FE unaffected) or the whole sample is diluted
(every FE low by that factor). A few injections before switching the current
on are enough to get this check for free.

**Anolyte.** The CO₂ lost is integrated over the run and compared with what
the anolyte can take up. KOH absorbs CO₂ until it is all carbonate, then all
bicarbonate; the app gives the hours at which each is reached. A KHCO₃
anolyte absorbs nothing, so the CO₂ leaves at the anode, in a CO₂ : O₂ ratio
of 2 (carbonate) to 4 (bicarbonate). The measured pH and conductivity are
shown next to the prediction; log them from the start of the run to make the
comparison meaningful. For KHCO₃ the app also gives the pH to expect once the
anolyte is saturated with the CO₂ that crosses (about 6.5 for 50 mM, against
8.3 for the fresh solution) and says whether the measured pH matches.

A GC injection whose CO₂ reading is below 0.5 % is treated as a missing CO₂
peak (flag `no_co2`), not as 0 % CO₂.

### Comparing, batches, reports

* **Compare runs** reads a small `metrics.json` from each run (FE averages, FE in
  the first and last 2 h, FE trend, voltage and its drift, HFR, DLC, flags),
  so comparing dozens of runs is quick. Charts can be saved like the figures
  of *Make a plot* (to `results/_comparisons/`).
* **Compare runs → Figures** draws figures made for comparing experiments,
  ready for a paper or a slide:

  | Figure | Shows |
  |---|---|
  | Products: average and peak | for each product, one bar per run: the mean FE and the highest single point (or partial current densities) |
  | Product split of each run | one bar per run, split into the products; the rest to 100 % in grey |
  | Products over time | each product against time, one line per run |
  | Key numbers side by side | C₂H₄/C₁, carbon selectivity, partial current density, cell voltage, energy efficiency… one small panel each |
  | Products against current density | when runs have several current steps |

  Choose the **current density** (only GC points at that set-point are used),
  a **time window**, and whether flagged points count (off by default, as
  everywhere in the app). *Names, replicate groups…* sets the legend names
  (proposed from the folder name: `191126_N1_B1_R1_Dom` → `N1 B1 R1 (19/11)`),
  the order and the replicate groups; **one bar per replicate group** draws
  the mean of the runs with the SD between them and each run as a dot.
  Download as PNG, SVG or PDF with the numbers as CSV, or *Save all* into
  `results/_comparisons/`. Up to eight runs or groups per figure: the colours
  are a fixed set that stays distinguishable with a colour-vision deficiency.
* **Run → Several experiments** (or `python run_analysis.py --batch
  D:\Data\2607*`) uses the current settings for every folder; the data files
  are found again in each.
* **Results → Report & share** writes `report.pdf`: experiment details, key numbers,
  data quality, the figures you pick, a methods paragraph written from the
  settings of the run (also saved as `methods.md`, to paste into a paper or
  SI), the settings you changed, and software versions.

### Publication figures (journal size)

*Results → Publication figures* draws figures of a long hold at journal size from
the tables of the run. They need a hold with repeated impedance sweeps.

| Figure | Panels |
|---|---|
| Time series | cell voltage and FE; resistance of each DRT frequency window and their sum (broken axis); R∞ with the CO₂ lost from the gas stream and the carbonate limit; DRT map |
| One transition | voltage and H₂ FE around a transition with four spectra marked (I CO-selective, II transition, III HER-selective, IV recovery); their Nyquist spectra with the high-frequency intercepts enlarged; their DRT spectra |
| Cell diagram and one transition (Figure 1) | the same, with the diagram of the cell and what is recorded as panel a: gas feed, zero-gap cell in cross-section, product-gas line with GC and flow meter, anolyte loop, potentiostat, optional reference electrode |
| Relative band resistances | two windows and the total relative to their initial value, with range and coefficient of variation; each transition as a loop in the plane of the two windows, coloured by the H₂ FE |
| Mean DRT of the two states | DRT averaged over the CO-selective and over the HER-selective scans (mean ± s.d.); their difference with its 95 % band and lobe areas |

* **Style** (`edra/natstyle.py`): 183 mm wide, at most 170 mm tall, one
  sans-serif family (Arial or its metric twin), text 5.5–7 pt, panel letters
  8 pt bold, lines up to 1 pt, sentence case, fonts embedded as TrueType.
  Under each figure the app states what it measures. PNG (300–1000 dpi), PDF
  and SVG; the per-spectrum numbers as CSV.
* **One clock**: hours since the start of the electrolysis. The gas transit
  time to the GC (`GC_DELAY_MIN`, or *GC lag* on the tab) is taken off the
  injection times, so FE and impedance line up.
* **Transitions** are excursions of the H₂ FE: every maximum of its 3-point
  running median that stands out by at least 2 percentage points (adjustable),
  with its onset, peak and end. They are numbered and shaded.
* **Band resistance** = ∫γ d ln τ inside a frequency window, over the measured
  part of each spectrum, times the electrode area (Ω cm²). Windows: 0.1–2 Hz,
  2–20 Hz, 20–250 Hz, 0.25–2 kHz.
* **The four spectra** of a transition are chosen from the H₂ FE at the time
  of each scan, one for each state at its clearest: I, the lowest H₂ FE from
  8 h to 1 h before the onset; II, the scan nearest half-way up the rise;
  III, of the scans within a tenth of the rise of the highest H₂ FE, the one
  at which the cell voltage has moved furthest; IV, the first scan at which
  the H₂ FE is down again (within 5 % of the rise of the lowest value of the
  next 3 h). They can be replaced by scan numbers of your choice. The choice
  depends on the GC lag: with scans about as far apart as the lag, a wrong
  lag moves every choice by one scan.
* FE points with a quality flag are left out, as everywhere in the app.
* **Axes**: under every figure is a table of its axes (time, voltage, FE,
  resistances, frequency, γ, colour scales…). Type a *From* or a *To* to set
  that end; an empty cell is automatic, and the limits in use are listed
  beside it. Time from 30 to 37 shows seven hours. A time axis that begins
  in the first hours of the electrolysis starts at 0.
* **Labels of the cell diagram** are filled in from the run where it knows
  them: catalyst, electrode area, CO₂ feed (median of the mass-flow
  controller), products and interval of the GC, anolyte, current density,
  frequency range and interval of the impedance sweeps. What a run cannot
  know (anode, membrane, pump rate) starts as general wording: type it in.
  Write plainly (`KHCO3`, `cm2`, `mA cm-2`); sub- and superscripts are set
  for you. *Save for this experiment* keeps the labels beside its runs
  (`paper_diagram.json`); *Example labels* fills in an example set. The
  reference electrode can be left out.

### Publication data package

*Results → Report & share → Make the data package* (or `python run_analysis.py
--package "results/<experiment>/<run>"`) writes one zip to
`results/_packages/`, ready to upload to Zenodo or Figshare:

```
<experiment>_<run>/
├── README.md            contents, key numbers, methods, fallbacks, raw-data inventory
├── CITATION.cff         citation template: fill in authors and DOI
├── reproduce.yaml       this run's settings with paths inside the package
├── MANIFEST-sha256.txt  checksum of every file
├── raw_data/            the experiment folder as measured
├── analysis/            settings, run info, figures, tables, workbooks, report
└── code/                the analysis code at the commit that made the run
```

The raw files are checked against the checksums recorded at run time, and
the README warns if one changed since. Anyone can redo the analysis with
`python run_analysis.py ../reproduce.yaml` from `code/`.

### Custom run: only part of the analysis, or only some techniques

A run normally makes everything the data allow. On the **Run** page, *What to
analyse* has a tick box for each part:

| Part | What it covers |
|---|---|
| Faradaic efficiency and gas | FE of every GC injection, FE figures and table, FE vs current, the FE workbook |
| Carbon balance | CO₂ fed, out and lost; CO₂ crossover figures |
| Voltage and current (CP) | the current steps: voltage and current traces, polarisation |
| Open circuit (OCP) | the open-circuit steps |
| CVs and capacitance | the CVs and the double-layer capacitance from them |
| Impedance | Nyquist and Bode plots, resistances, circuit fit, Kramers-Kronig |
| DRT | DRT, multi-arc circuit, the hold-window, DRT-map and oscillation figures |
| pH, conductivity, flow | the logs of the anolyte and the gas flow |

Untick a part and it is **not calculated at all**, not merely hidden, so the
run gets shorter. The current-controlled example (a 74 h hold) takes about 10 minutes in
full and under a minute with only *FE*, *carbon balance* and *voltage* ticked;
the FE and carbon-balance tables are the same file either way. Parts the
experiment has no data for are grey. The choice is the setting `ANALYSE`
(`all`, or a list such as `[fe, voltage]`), so it can be kept in a preset and
is used by batch runs. It works the same for every experiment, half-cells
included.

Things that follow from leaving a part out:

- Without **DRT** there are no hold-window, DRT-map, oscillation or
  supplementary DRT figures, and the *Publication figures* tab has nothing to draw.
- **DRT** without *FE* still calculates the FE, because the oscillation
  analysis needs it, but writes no FE figures or tables.
- The workbooks follow the parts: no DRT workbook without DRT, and so on.

**Experiments with only some techniques** need no setting. A folder that holds
only current steps, only CVs, only open-circuit steps, only impedance sweeps,
or any mix, is analysed for what is there:

Every file is read by its technique and its place on the clock, taken from
its header, whatever its name or number. Several files of one technique
without a hold between them are a series, numbered in the order they were
measured (one CV set gives one capacitance each). When no spectrum was taken
under load, the spectra at rest are fitted and followed instead, and the log
says so.

### Potentiostat files as CSV (for Origin or Excel)

*Data → Potentiostat files as CSV* writes the table of each EC-Lab `.mpt`
file as a CSV file: one row of column names, then the numbers exactly as
EC-Lab exported them (nothing is recalculated; decimal commas become points).

* Choose the files, and **all columns** or only the **main** ones (time,
  potential, current, impedance, cycle number, …).
* **Date and time column** (on by default): the start of the acquisition plus
  `time/s`, as the first column. Different files, and the GC injections, then
  share one clock.
* The settings block at the top of each `.mpt` file is kept next to its CSV as
  `<name>_header.txt`.
* The files go to `EC_csv` in the experiment folder (to
  `results/<experiment>/EC_csv` when that folder cannot be written). Up to
  300 MB they can also be downloaded as one zip.

Without the app:

```bash
python tools/mpt_to_csv.py "D:\Data\260707-B-2-R0\EC"
```
```bash
python tools/mpt_to_csv.py file1.mpt file2.mpt --out "D:\csv" --main
```

`--main` keeps only the main columns, `--no-datetime` leaves out the date and
time column, `--no-header` does not write the header files.

### Metrohm NOVA data (instead of EC-Lab)

The potentiostat data can also be the **text files a Metrohm Autolab NOVA
procedure exports** (one file per command). Put them in a sub-folder named
`Electrochemical` (or `Nova`); when the experiment has no EC-Lab `.mpt` files,
the app reads them by itself. To force one or the other, set *Potentiostat
software* under *Settings → 1. Data files*.

The app writes the NOVA data out again in the layout of EC-Lab files (into
`Electrochemical/.converted_for_analysis/`; your files are left as they are),
so the analysis that follows is exactly the one used for EC-Lab data. It
understands the lab's standard full-cell procedure, any part of which may be
missing:

```
impedance, CV, open circuit  →  current ramp  →  impedance, CV  →
N × [ open circuit, constant-current hold, impedance, CV ]  →  open circuit, impedance
```

Each file is recognised by its **columns and its place on the NOVA clock**
(every NOVA point carries `Time (s)` on one clock for the whole procedure),
not by its name. The Data page shows a **NOVA data** section with every file,
what it is used as, and the Kramers-Kronig residual of every impedance sweep.

NOVA files say less than EC-Lab files. What is missing is listed in that
section, and what matters can be entered there (kept as `nova.yaml` in the
experiment folder, and copied into every run):

| Not in the NOVA files | What the app does | Enter by hand |
|---|---|---|
| The time of day the procedure started (`time.txt` has only the date) | Start = time a file was last modified − its last `Time (s)`; the median over the files, if they agree within 2 min. Otherwise the time of `time.txt`, with a warning | **Exact start time**, e.g. `2026-05-27 12:32:22`. Needed when the files were copied in a way that reset their times, or on a computer in another time zone |
| DC voltage and current at each frequency | The DC current of a sweep is the current of the step that ends just before it (zero after an open-circuit step). The drift check during a sweep is not available | DC current during the sweeps |
| Settings of the impedance sweeps (amplitude, integration) | Nothing is assumed; a warning asks for the amplitude | Amplitude, integration time, cycles, a note. Kept with the results; the calculation does not need them |
| Which technique a file is, and the loop table | Worked out from the columns and the clock | *Change to* in the table of files, if one is wrong |
| The time of most CV points | Worked out from the scan rate; used only to place the CV in time | – |

Things to know:

- **File times matter.** Keep the files as NOVA wrote them (copying on Windows
  and zipping keep the *modified* time; some downloads do not). If the times
  are lost the app says so and asks for the start time; without it the GC
  cannot be lined up with the current.
- **Scan rates** are read from the scan-rate column of the NOVA CV files and
  written into the converted files. *CV scan rates* in the settings is asked
  for only when an export has no such column.
- **Noisy sweeps are named before the run.** A sweep whose Kramers-Kronig
  residual is above 10 % is reported as too noisy to analyse (a good sweep
  stays near 1 %); check its amplitude and integration settings in NOVA.
- NOVA data go through the same analysis as EC-Lab files. The oscillation
  figures (7xx, *Publication figures*) need a series of spectra repeated
  at one level. Half-cell NOVA procedures (constant potential) and a second
  voltage channel are not converted yet.
- The GC must be the same text export as for EC-Lab experiments (a `GC` folder
  of LabSolutions `.txt` files, or `GC_Import_parsed.csv`); the binary `.gcd`
  files are not read.

### Experiment folder layout

```
260707-B-2-R0/
├── ADM.xlsx                 outlet flow   (ADM*.xlsx)
├── MFC 1 .csv               mass flow controller (MFC*.csv)
├── Cond1.csv, pH1.csv       Mettler conductivity / pH
├── GC/                      Shimadzu LabSolutions .txt exports (parsed automatically)
│   or GC_Import_parsed.csv  an already-parsed GC table
├── EC/                      EC-Lab .mpt files, or zip files containing them
│   or Electrochemical/      the text files of a Metrohm NOVA procedure (above)
├── EC_csv/                  only if you made them: the EC-Lab tables as CSV (above)
└── nova.yaml                NOVA only: start time and sweep settings entered in the app
```

GitHub's website accepts files up to 25 MB, so long EC-Lab files can be
uploaded zipped. The app takes the `.mpt` files out of any zip in the `EC`
folder by itself (into `EC/.unzipped/`; the zip is left as it is).

File names are matched by these patterns. If one is found wrongly, set the exact
file under *Settings → 1. Data files* (advanced).

## Where results go

Every run writes a new folder, so earlier results are never overwritten:

```
results/<experiment>/<date_time>/
├── figures/             all figures (.png/.pdf) and tables (.csv/.txt)
├── settings_used.yaml   the complete settings of this run
├── run_info.json        code version, package versions, input-file checksums
├── log.txt              the full log of the run, from the data check to "Done"
├── experiment.yaml      the experiment details
├── metrics.json         key numbers (for Compare)
├── workbooks/           Excel workbooks (see below)
├── custom_figures/      figures you saved from Make a plot
└── report.pdf, methods.md   when you make a report
```

### The log of a run

Everything a run says is kept as `log.txt` in its folder: which files were
found and what they cover, the warnings of the data check, every figure made
or left out with the reason, the notes of the fits, and the closing checks.
The app shows it on the *Run* page when a run ends and under *Results →
Details → Log of this run*, each with **Download the log** and a copy button.
For a run that failed, the log up to the failure is offered where the failure
is reported. *Report a problem* puts the log into its report file.

### Fit cache

The slow fits (pyDRTtools DRT, Kramers–Kronig scores, credible bands, peak
deconvolution, equivalent-circuit fits, oscillation periodograms) are kept on
disk and reused when the same spectrum is fitted again with the same fit
settings, code and library versions, so a re-run after changing, e.g., a
figure option or the GC slopes is much faster. Results are identical with and
without it (tested). It lives in your user folder
(`%LOCALAPPDATA%\EDRA\fit_cache` on Windows), is limited to 2 GB, and
can be cleared on the Run page or switched off with `FIT_CACHE`.

### DRT with pyDRTtools: how λ is chosen

With `EIS_DRT_BACKEND: pydrttools` every DRT of a run is computed by
pyDRTtools (its standard routine is called `simple_run`): the DRT of every
spectrum, the λ sweeps (`901_EIS_DRT_lambda_scan`, `952_lambda_sensitivity`),
the DRT of the real and imaginary parts in the exports (`907_DRT_…`) and the
three-electrode check. A spectrum pyDRTtools cannot fit gets no DRT and is
listed under degraded steps; nothing is substituted. The only figures that
show the built-in solver are the comparisons of the two codes
(`954_EIS_compare_summary`, `955_EIS_compare_loopNN`), which say so in their
titles; `EIS_DRT_PYDRT_COMPARE_LOOPS: off` leaves them out.

The regularisation parameter λ is chosen per spectrum by the method in
`EIS_DRT_PYDRT_CV` (GCV by default). pyDRTtools minimises that score with an
optimiser that stops early when the score is small and flat, which is the
usual case for impedances of a few ohm: it then returns the value it started
from (`EIS_DRT_PYDRT_REG_PARAM`, 0.001). The run log and
`604_EIS_DRT_ECM_table.txt` say for how many spectra this happened, and the λ
of every spectrum is in the DRT tables. Two ways to make the choice explicit:

- `EIS_DRT_PYDRT_CV: custom` uses `EIS_DRT_PYDRT_REG_PARAM` for every
  spectrum (the same result as above when the optimiser did not move);
- `EIS_DRT_PYDRT_LAMBDA_SEARCH: exact` searches the whole range 1e-7 to 1 for
  the true minimum of the same score. This usually gives a smaller λ, so
  sharper spectra with more peaks, and more arcs in the circuit fit when
  `EIS_ECM_N_ARCS` is `auto`.

Figure `952_lambda_sensitivity` shows how the peaks of one spectrum depend
on λ; use it to judge which peaks are in the data.

## Excel workbooks

Every run also writes Excel workbooks into `workbooks/`, so you can check,
change and reuse the numbers without Python. Download them into one folder
and open the Index first. Switch this off with *Settings → 4 → Write the
Excel workbooks*.

**Every run** gets five workbooks, split by topic. None of them links to
another, so they keep working when moved or renamed:

| Workbook | What's inside | Live? |
|---|---|---|
| `<exp>_0_Index` | run info, links to the other workbooks, input files with checksums, every setting | – |
| `<exp>_1_FE_and_gas` | FE for every GC injection, with each step in its own column (mole fractions, outlet-flow window and filter, current at the injection, FE per product); averages per current density and per time window; CO₂ balance | **live formulas** |
| `<exp>_2_EIS_and_ECM` | every impedance point, per-cycle HFR/Randles, multi-arc ECM fits, Nyquist viewer | values |
| `<exp>_3_DRT` | DRT spectrum of every hold cycle (of every current step when the run has no long hold), band resistances from band edges you can edit, peaks, DRT viewer | values + live bands |
| `<exp>_4_Start_and_end` | bookend CVA, OCV and PEIS data; double-layer capacitance | values |

In the FE workbook, change any yellow cell on *Settings*: GC slopes, flow
window and filter, the current rule (Python's nearest sample, or a ±30 s
average), or the bin widths. The whole workbook then recalculates. Next to
every FE value, it shows Python's value and the difference. With the
default settings the difference is 0 (verified in the tests: the FE of all
642 injections of the example run match Python to rounding).

DRT, ECM and Kramers–Kronig results come from optimisers that Excel doesn't
have, so they're values computed by Python. The DRT band resistances are the
exception: they are live sums. Python's oscillation analysis first resamples
the spectra onto a common grid, so the two agree to within about 3 %.

The formulas use classic Excel functions (`MATCH`, `INDEX`, `MEDIAN(IF())`,
`AVERAGEIFS`, `SUMPRODUCT`). They work in Microsoft 365 and older versions,
and each intermediate step stays visible in its own column.

**Half-cell runs** also get `<exp>_HalfCell.xlsx` (see below).

To repeat a run exactly, load its `settings_used.yaml` (sidebar → *open a
settings file*, or *All runs → Use its settings*).

## Half-cell (potentiostatic GDE) runs

A half-cell goes through the same analysis as every other experiment and
writes the same files; only the meaning of the potential differs. The cell is
taken as a half-cell when its load is set by potential only or the files hold
only linear sweeps, or when *Settings → Cell* (`CELL`) is `half`. Section
*15. Half-cell* of the settings then applies: electrode area, reference
electrode, pH, potential scale and iR correction. Potentials are put on the
chosen scale and corrected for iR with the resistance that section names (by
default the high-frequency resistance of the nearest spectrum), and the Tafel
analysis of the sweep is added (`403_LSV`, `451_LSV_Tafel`).

Each half-cell run also writes **`workbooks/<exp>_HalfCell.xlsx`** (`engine/build_halfcell_xlsx.py`,
filled by `engine/populate_halfcell.py`). It contains all the raw data, and
every result is an Excel formula, so you can change a value on its *Settings*
tab (pH, Ru, flow filter, Tafel window ...) and the workbook recalculates. It
starts from the same settings as the Python run. It is a second, independent
calculation by design: the workbook averages the current over ±30 s around an
injection where Python takes the current when the gas was made, and it fits
the Tafel and capacitance windows you pick where Python chooses its own, so
its numbers can differ slightly from the tables of the run.

`config/presets/example_potential_controlled.yaml` runs the example in
`Example Data/Potential controlled/`.

## Without the app

```bash
python run_analysis.py                       # uses config/default.yaml
```
```bash
python run_analysis.py my_settings.yaml --folder "D:\Data\260707-B-2-R0"
```
```bash
python run_analysis.py --check               # only check the settings and data
```
```bash
python run_analysis.py --batch "D:\Data\exp1" "D:\Data\exp2"   # several, one after another
```
```bash
python run_analysis.py --package "results/exp1/2026-07-07_120000"   # data package of a run
```

`engine/run.py` can still be run directly (e.g. in Spyder). It reads
`config/default.yaml`, or the file named by the `EDRA_CONFIG` environment variable.

## How the analysis is organised

Every experiment takes the same path, and each quantity is calculated in one
place:

```
potentiostat files → ec_experiment.read → ec_analysis.analyse → figures, tables, workbooks
```

| Step | Where | What it does |
|---|---|---|
| read | `engine/ec_experiment.py` | every potentiostat file read once, by technique: its steps and points on one clock |
| procedure | `engine/ec_procedure.py` | the steps and loops of the method; whether the cell is a full cell or a half-cell |
| analyse | `engine/ec_analysis.py` | the holds, the spectra (under load or at rest, and their series), the CV sets, the sweeps, the open-circuit steps; FE per injection, per hold and per level |
| Faradaic efficiency | `engine/fe_core.py` | the one FE calculation and its quality flags |
| carbon balance | `engine/carbon_balance.py` | the one CO₂ balance |
| capacitance | `engine/edra_dlc_cv.py` | one straight-line fit of current against scan rate for every CV set |
| impedance | `engine/edra_eis_randles.py`, `engine/edra_eis_drt.py`, `engine/edra_pydrt.py` | high-frequency resistance, circuit fit and DRT of every spectrum, with the DRT code chosen in the settings |
| series | `engine/edra_hold_windows.py`, `engine/edra_si_figures.py` | a series at one level over time: frequency windows, oscillation |
| output | `engine/ec_figures.py`, `engine/ec_tables.py`, `engine/edra_crossover_figures.py` | figures and tables, drawn from the results above; their names and descriptions are in `engine/figure_guide.py` |

`engine/run.py` calls these in order. Three parts keep a calculation of their
own, on purpose or for now: the Excel workbooks recompute with spreadsheet
formulas so that they can be checked by hand; the per-electrode exports
(`engine/edra_electrode_export.py`: the `452_raw_VI`, `907_DRT`, `453_electrode`,
`601_ECM` and `501_EIS_loops` tables) split the files and fit a circuit with a
free number of arcs themselves, taking only the DRT from the common code; and
the three-electrode check (`engine/edra_three_electrode.py`) reads its two
voltage channels itself.

## Project layout

| Path | What it is |
|---|---|
| `app.py`, `edra/ui/` | the browser app (pages) |
| `edra/ui/assets/`, `docs/logo/` | the logo: vector files (for light and dark backgrounds, with the full name, the sign alone, the icon) and PNG copies |
| `edra/datasets.py`, `edra/plotting.py` | tables of a run with a common time axis; figures on demand |
| `config/default.yaml` | **every option, its default and its explanation** |
| `config/presets/` | saved presets |
| `engine/` | the analysis code |
| `engine/settings.py` | hands the YAML settings to the engine modules |
| `engine/build_halfcell_xlsx.py`, `engine/populate_halfcell.py` | half-cell workbook |
| `engine/build_fullcell_xlsx.py` | the five workbooks of every run |
| `engine/nova_import.py` | reads Metrohm NOVA text files and writes them in the EC-Lab layout |
| `engine/mpt_export.py`, `tools/mpt_to_csv.py` | EC-Lab `.mpt` tables as CSV; the same from the command line |
| `engine/analysis_parts.py` | which parts of the analysis a run makes (setting `ANALYSE`) |
| `engine/fe_core.py` | the one FE calculation and its quality flags |
| `engine/carbon_balance.py` | the one carbon balance, its flow conventions and the anolyte check |
| `engine/diagnostics.py` | the `[degraded]` notes |
| `engine/fit_cache.py` | disk cache for the slow fits |
| `engine/ec_procedure.py`, `engine/ec_procedure_figure.py` | the procedure of an experiment read from its potentiostat files, and its schematic |
| `engine/edra_spectrum_figure.py` | the one figure per impedance spectrum (semicircle fit, DRT, residual) |
| `engine/edra_eis_animation.py` | the video of the measured impedance spectra |
| `config/analysis/` | what *Quick* and *Detailed* set (Settings → How much to analyse) |
| `engine/house_style.py` | the one look of every figure of a run; leaves the extras undrawn |
| `engine/figure_guide.py` | every figure: its topic, title, what it shows, main or extra |
| `engine/edra_ecm_selected.py` | the figure of selected circuit fits (`601_ECM_fit_selected`) |
| `engine/edra_cycle_figures.py` | the figures of an oscillating series: the windows of time around each cycle (`703_oscillation_cycleNN`, `752_hold_evolution_…`) and the DRT around each peak (`702_DRT_peak_shift`) |
| `edra/` | settings checks, data checks, run bookkeeping |
| `edra/metadata.py`, `compare.py`, `batch.py`, `report.py`, `package.py` | experiment details and excluded points, run comparison, background queue, PDF report, data package |
| `edra/calibration.py` | GC slopes and repeatability from calibration injections |
| `edra/figure_export.py` | the plotted data of a figure as an Excel workbook |
| `edra/problem_report.py`, `config/app.yaml` | the report file of *Report a problem*; the GitHub page (and, for a group, the address) it goes to |
| `edra/credits.py`, `edra/ui/help_page.py` | the paper to cite, methods and libraries with their references; the Help and About pages |
| `CITATION.cff` | how to cite the app (GitHub shows it as *Cite this repository*) |
| `.github/workflows/tests.yml` | automatic tests on GitHub (Windows and Linux) |
| `tests/` | automated checks, including a full run compared with saved results |
| `Example Data/Current controlled/` | example: a full cell held at one current for 74 h, with a spectrum every 22 min |
| `Example Data/Potential controlled/` | example: a half cell held at four potentials |
| `Example results/` | the main figures of the current-controlled example |
| `docs/figure_numbers.md` | every figure and table by number |

## Checks built in

- **Settings:** an unknown option name (e.g. a typo) or a value of the wrong type
  stops the run with a message. Logical problems are flagged too, e.g. a flow
  baseline window that ends before it starts, or a flow filter whose low limit
  is above its high limit.
- **Data:** a missing instrument file, a gap between EC-Lab files, and GC
  injections that fall outside the EC-Lab or outlet-flow record.
- **Results:** quality flags on every GC point and the list of degraded steps
  (see *Data quality* above).
- **Reproducibility:** random sampling (pyDRTtools' Kramers–Kronig scores) is
  seeded, so the same data and settings always give the same numbers.

## How to cite

If you publish results made with EDRA, cite the paper that describes its
method:

> Ibrahim, M. H., Clancy, D., Knibbe, R., Seger, B. & Rufford, T. E. Relaxation-time analysis reveals resistance redistribution during selectivity oscillations in CO₂-to-CO electrolysers. Preprint at ChemRxiv https://doi.org/10.26434/chemrxiv.15011992/v2 (2026).

and give the version of the app (*About and credits* shows it; every run
records it in `run_info.json`), so that a result can be traced to the code
that made it. The same reference is in [`CITATION.cff`](CITATION.cff), which
GitHub offers as *Cite this repository*, in the methods text of every report,
and in the citation file of a data package. Cite also the method behind what
you use: the list follows.

## Credits

The app stands on the work of others. *About and credits* in the app lists
them with the installed versions and licences; in short:

- **pyDRTtools** (F. Ciucci and co-workers) computes every distribution of
  relaxation times and chooses its regularisation parameter. If you publish a
  DRT made with this app, cite, as its authors ask: Wan, Saccoccio, Chen &
  Ciucci, *Electrochim. Acta* **184**, 483–499 (2015),
  [doi:10.1016/j.electacta.2015.09.097](https://doi.org/10.1016/j.electacta.2015.09.097);
  and Maradesa, Py, Wan, Effat & Ciucci, *J. Electrochem. Soc.* **170**, 030502
  (2023), [doi:10.1149/1945-7111/acbca4](https://doi.org/10.1149/1945-7111/acbca4);
  and Wang, Wang, Py, Maradesa, Liu, Wan, Saccoccio & Ciucci, DRTtools: freely
  accessible distribution of relaxation times analysis for electrochemical
  impedance spectroscopy, *ACS Electrochem.* **1**, 2680–2689 (2025),
  [doi:10.1021/acselectrochem.5c00334](https://doi.org/10.1021/acselectrochem.5c00334).
  For the Kramers–Kronig quality scores: Liu, Wan & Ciucci, *Electrochim. Acta*
  **357**, 136864 (2020). For credible bands, if you switch them on: Ciucci &
  Chen, *Electrochim. Acta* **167**, 439–454 (2015), and Effat & Ciucci,
  *Electrochim. Acta* **247**, 1117–1129 (2017).
- The linear Kramers–Kronig test follows Schönleber, Klotz & Ivers-Tiffée,
  *Electrochim. Acta* **131**, 20–27 (2014).
- **NumPy**, **SciPy**, **pandas** and **Matplotlib** do the numerics, the
  tables and every figure; **CVXOPT** and **scikit-learn** are used through
  pyDRTtools; **Streamlit** and **Plotly** are the app in the browser;
  **openpyxl**, **PyYAML**, **Pillow**, **ReportLab** and **imageio-ffmpeg**
  write the workbooks, settings, previews, PDF report and the animation.
- The letters of the logo are set in **Montserrat** (The Montserrat Project
  Authors, SIL Open Font License).

## Author

Mohamed H. Ibrahim, School of Chemical Engineering and ARC Centre of Excellence
for Green Electrochemical Transformation of Carbon Dioxide (GETCO2), The
University of Queensland, St Lucia, Queensland 4072, Australia.

## How this code was written

This app was coded with Claude Code, the AI coding assistant of Anthropic,
under the direction of the authors. The methods and the choices in the
analysis are the authors'; the code that carries them out, the app around it
and its tests were written by the assistant and reviewed by the authors. The
automated tests run the example experiments from start to end and compare the
numbers with reference results (`tests/reference/`).

## Licence

MIT License: see the file [`LICENSE`](LICENSE). Anyone may use, change and
share this code, also in their own work, as long as the copyright notice and
the licence text stay with it; it comes without warranty. The libraries the
app uses keep their own licences (*About and credits* in the app lists them).

## For developers

```bash
python -m pytest -m "not slow"     # quick checks (seconds)
```
```bash
python -m pytest                   # also a full run (~10 min) compared with tests/reference/
```

GitHub runs the quick checks on Windows and Linux, and checks that
`start_app.bat` sets up a fresh laptop, after every push (*Actions* tab). The
full run is checked on `main` and when started by hand there.
