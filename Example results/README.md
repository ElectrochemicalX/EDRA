# Example results

Output of the analysis on `Example Data/Current controlled/` (run
260707-B-2-R0, a hold of about 74 h with repeated impedance sweeps) with the
default settings (`config/default.yaml`), made with version 2.1.0 on
2026-12-04.

What is here:

- the **36 figures** the run draws (`FIGURE_SET: main`, the default): each
  piece of information once, all in one look, among them the schematic of the
  procedure read from the potentiostat files (`001_procedure`) and one figure
  for each of the four oscillation cycles (`703_oscillation_cycle01` to `04`:
  the spectra, their DRT, the cell voltage and the Faradaic efficiencies in
  windows of 1.5 h around the cycle). The number at the start of a name is
  the topic (`1xx` Faradaic efficiency, `5xx` impedance, `7xx` oscillations,
  …); `docs/figure_numbers.md`, and *Help → Figures* in the app, say what
  each one shows.
- a few of its tables: the Faradaic efficiency of every GC injection
  (`101_FE_calculation`), the carbon balance (`201_carbon_balance`), the DRT of
  every spectrum of the hold (`602_EIS_DRT_spectra_hold.txt`), and the summary
  and the peak-shift table of the oscillation analysis.

A full run writes more: every table, the plotted data of every figure
(`figure_data/`), the Excel workbooks, the settings and the log. With
`FIGURE_SET: all` it also draws the extras (about 250 pictures for this
experiment): the same information drawn another way, and one picture per
spectrum.

To reproduce: open `Example Data/Current controlled` in the app and run it
with the default settings, or `python run_analysis.py`. Numbers that come out of the DRT can
differ in the last digits between computers and library versions.
