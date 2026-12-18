# Example data

Two experiments to try EDRA with. They differ in what the potentiostat held
constant, which is the first thing the app reads from the files.

| Folder | Experiment | What was set | Procedure |
|---|---|---|---|
| `Current controlled/` | full cell, `260707-B-2-R0`, Ag catalyst | the current | impedance at open circuit and voltammograms at eight scan rates; 10 and 50 mA cm⁻² for 12 min each; then **100 mA cm⁻² for about 74 h** as 199 × (hold of 22 min, impedance spectrum from 100 kHz to 0.1 Hz); 694 GC injections |
| `Potential controlled/` | half cell with a reference electrode, `300926-B-2` | the potential | impedance at open circuit and voltammograms at six scan rates; a linear sweep; then **four potentials (−1.6, −2.0, −2.4 and −2.8 V against the reference) held for 41 min each**, each with an impedance spectrum; 33 GC injections |

The first shows what the app does with a long series of spectra at one level
(the DRT over time, the resistance of each frequency window, the oscillation
of the selectivity). The second shows a staircase of potentials: Faradaic
efficiency, polarisation curve and impedance against the potential, on the
RHE scale and corrected for iR.

## Running them

**Current controlled** is the folder a new installation opens with. In the
app: *Data* → *Run*. From the command line:

```bash
python run_analysis.py
```

**Potential controlled**: choose the folder on the *Data* page and load the
preset `example_potential_controlled` on the *Settings* page, then *Run*. A
half cell needs three values that the files do not hold, and the preset sets
them: the area of the electrode, the pH of the electrolyte and the reference
electrode. From the command line:

```bash
python run_analysis.py config/presets/example_potential_controlled.yaml
```

The first run of the current-controlled example takes about ten minutes (200
spectra are fitted; the fits are kept, so a second run is much shorter). The
potential-controlled one takes about two minutes. With *Detailed* chosen
under *Settings → How much to analyse*, allow a minute or two more. Results go to
`results/<folder name>/<date_time>/`; `Example results/` holds the main
figures of the current-controlled example.

## The files

| File | What it is |
|---|---|
| `EC/*.mpt` | the text files EC-Lab exports, one per technique of the procedure |
| `EC/260707-B-2-R0_07_GEIS_C01.zip` | the long hold with its 199 spectra (41 MB as text), zipped; the app takes the `.mpt` out by itself |
| `EC/*.mps` | the EC-Lab settings file of the procedure (kept for reference; the app does not read it) |
| `GC_Import_parsed.csv` | one row per GC injection: time and peak areas, as the app writes it from the Shimadzu exports |
| `GC/` (current controlled) | the Shimadzu LabSolutions exports of the first 25 injections, as an example of the raw files. The table has all 694, so the app uses the table and says so in a warning |
| `GC.zip` (potential controlled) | the Shimadzu exports of all 33 injections. To have the app parse them itself, unzip it here (it makes a folder `GC`) and remove `GC_Import_parsed.csv` |
| `ADM.xlsx`, `adm naf20wb.xlsx` | the log of the flow meter at the cathode outlet |
| `MFC 1 .csv` | the log of the mass-flow controller of the CO₂ feed |
| `Cond1.csv`, `pH1.csv` | conductivity and pH of the anolyte (current controlled only) |
| `experiment.yaml` | the experiment details entered in the app (sample, catalyst) |

The layout of an experiment folder, and the file names the app looks for, are
described in the main README (*Experiment folder layout*).

## What was changed for publication

The files are as the instruments wrote them, with these changes:

* Folder paths in the headers of the EC-Lab and Shimadzu text files (where
  the instrument computer kept the data and the method files) were replaced
  by neutral ones (`C:\Data\Experiments\…`, `C:\Data\Procedures\…`,
  `C:\LabSolutions\…`). No measured value was touched.
* The two flow-meter workbooks no longer carry the name of their author or
  the folder they were last saved in.
* The binary files the instrument software writes next to its text exports
  (EC-Lab `.mpr`, `.mgr`, `.sta`; Shimadzu `.gcd`, `.gcb`) are not included. The app
  reads the text exports only.
