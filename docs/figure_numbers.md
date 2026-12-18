# Figure and table numbers

Every figure and table of a run starts with a three-digit number. The first digit is the topic,
so the `figures` folder, sorted by name, reads topic by topic:

| Number | Topic |
|---|---|
| `0xx` | Overview |
| `1xx` | Faradaic efficiency |
| `2xx` | Carbon balance |
| `3xx` | Flow, pH, conductivity |
| `4xx` | Voltage and current |
| `5xx` | Impedance |
| `6xx` | DRT and circuit fit |
| `7xx` | Oscillations |
| `8xx` | Before and after, capacitance |
| `9xx` | Method checks |

Within a topic the **main figures** count from `x01` and the **extras** from `x51` (an extra repeats
what a main figure shows, or is one picture per spectrum; it is drawn with *Figures to draw*: `all`).
Figures that differ only in what was set (`102_FE_vs_current_density`, `102_FE_vs_potential`) and the
figures of a series (`651_EIS_DRT_loop01`, `_loop02`, …) share a number. A table carries the number of
the figure that is drawn from it (`101_FE_calculation.csv` belongs to `101_FE_vs_time`).

Two files keep their names: `procedure.json` and `figure_data/00_figure_index.csv`.

The list below is the one the app shows under *Help → Figures*; it is kept in
`engine/figure_guide.py`.

## 0xx  Overview

| Name starts with | Shows | |
|---|---|---|
| `001_procedure` | The procedure | main |
| `002_experiment_map` | Map of the experiment | main |
| `003_GC_sampling` | GC injections on the current | main |

## 1xx  Faradaic efficiency

| Name starts with | Shows | |
|---|---|---|
| `101_FE_vs_time` | Faradaic efficiency over time | main |
| `102_FE_vs_current_density` | FE at each current density | main |
| `102_FE_vs_potential` | FE at each potential | main |
| `103_ADM_diagnostic` | Outlet flow used for the FE | main |
| `151_FE_stacked_vs_current_density` | FE at each current density, stacked bars | extra |
| `151_FE_stacked_vs_potential` | FE at each potential, stacked bars | extra |
| `152_FE_summary_table` | FE table as a picture | extra |

## 2xx  Carbon balance

| Name starts with | Shows | |
|---|---|---|
| `201_carbon_balance` | Carbon balance of the cathode gas | main |
| `251_CO2_outlet_vs_FE` | Outlet CO₂ and FE | extra |
| `252_CO2_crossover_balance` | CO₂ flows and loss | extra |
| `253_CO2_vs_anolyte` | CO₂ and the anolyte | extra |
| `254_CO2_theoretical_vs_actual` | CO₂ consumed against CO made | extra |

## 3xx  Flow, pH, conductivity

| Name starts with | Shows | |
|---|---|---|
| `301_MFC_pressure` | Inlet pressure and flow | main |
| `302_pH_vs_time` | Anolyte pH | main |
| `303_conductivity_vs_time` | Anolyte conductivity | main |
| `351_MFC_flow` | Inlet flow | extra |

## 4xx  Voltage and current

| Name starts with | Shows | |
|---|---|---|
| `401_chronoamperograms` | Current at each held potential | main |
| `401_chronopotentiograms` | Potential at each held current | main |
| `402_polarization_curve` | Polarisation curve | main |
| `403_LSV` | Linear sweeps | main |
| `404_partial_current_Tafel` | Tafel plot per product (half-cell) | main |
| `405_OCV` | Potential at open circuit | main |
| `406_three_electrode_potential` | Potential of each electrode | main |
| `451_LSV_Tafel` | Tafel plot of the sweep (half-cell) | extra |
| `452_raw_VI` | Raw potential and current | extra |

## 5xx  Impedance

| Name starts with | Shows | |
|---|---|---|
| `501_EIS_nyquist_overview` | Every spectrum, with its fit | main |
| `502_EIS_randles` | Resistances and capacitance over time | main |
| `503_nyquist_overlay` | Spectra at each level | main |
| `504_HFR_vs` | Ohmic resistance at each level | main |
| `505_Rct_vs` | Charge-transfer resistance at each level | main |
| `506_capacitance_vs` | Capacitance at each level | main |
| `507_three_electrode` | Anode and cathode impedance | main |
| `508_three_electrode_nyquist` | One spectrum, split between the electrodes | main |
| `551_nyquist_grid` | Spectra at each level, one panel each | extra |
| `552_bode_overlay` | Spectra at each level, Bode plot | extra |
| `553_hold_nyquist` | Spectra of a series | extra |
| `554_hold_trends` | Potential and resistances of a series | extra |

## 6xx  DRT and circuit fit

| Name starts with | Shows | |
|---|---|---|
| `601_ECM_fit_selected` | Circuit fit of selected spectra | main |
| `602_DRT_map` | DRT over time | main |
| `603_EIS_DRT_waterfall` | DRT of every spectrum | main |
| `604_EIS_ECM_multiarc` | Circuit parameters over time | main |
| `605_total_impedance` | Total resistance and its parts | main |
| `651_EIS_DRT_loop` | Circuit fit, DRT and residual of one spectrum | extra |
| `652_ECM_` | One circuit parameter over time | extra |

## 7xx  Oscillations

| Name starts with | Shows | |
|---|---|---|
| `701_oscillation_overview` | Selectivity and resistances over the hold | main |
| `702_DRT_peak_shift` | DRT before, at and after each cycle | main |
| `703_oscillation_cycle` | Spectra, DRT and selectivity around one cycle | main |
| `751_oscillation_frequency` | Period of the oscillation | extra |
| `752_hold_evolution` | The whole series in windows of time | extra |

## 8xx  Before and after, capacitance

| Name starts with | Shows | |
|---|---|---|
| `801_PEIS_initial_vs_final` | Impedance before and after | main |
| `802_CVA_initial_vs_final` | Voltammetry and capacitance before and after | main |
| `803_DLC_CV_trend` | Capacitance of every CV set | main |
| `851_DLC_CV_fit_set` | Capacitance fit of one CV set | extra |

## 9xx  Method checks

| Name starts with | Shows | |
|---|---|---|
| `901_EIS_DRT_lambda_scan` | Choice of the DRT regularisation | main |
| `902_EIS_credible` | Credible band of the DRT | main |
| `903_EIS_peakdeconv` | The DRT as a sum of peaks | main |
| `904_EIS_lambda_loop` | Choice of λ for one spectrum | main |
| `905_EIS_KK_scores` | Kramers–Kronig test of every spectrum | main |
| `906_stationarity` | Steadiness during each spectrum | main |
| `907_DRT_cell_re_im_comparison` | DRT from the real and from the imaginary part | main |
| `951_DRT_cell_map_re_im` | DRT maps from the real and the imaginary part | extra |
| `952_lambda_sensitivity` | DRT against the regularisation | extra |
| `953_why_DRT` | Windows against their sum | extra |
| `954_EIS_compare` | Two DRT codes compared | extra |
| `955_EIS_compare` | Two DRT codes compared, one spectrum | extra |
