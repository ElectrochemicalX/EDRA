# GC calibration sets

Each `.yaml` file here is one GC calibration: the day it was measured, a name
and the slopes it gave. The app writes them (GC calibration page), and you can
write or edit them by hand:

```yaml
name: cylinder A
date: '2026-07-05'          # the day the calibration was measured
slopes:                      # area per unit of concentration, as in the settings
  GC_SLOPE_CO: 5412000.0
  GC_SLOPE_H2: 44010.0
  GC_SLOPE_CO2: 5410404.0    # leave a gas out if it was not calibrated
uncertainty_pct: 1.5         # optional: relative standard uncertainty of the slopes
slope_is_percent: true       # optional: the slopes give percent (false: mole fraction)
note: after column change    # optional
```

The file name, without `.yaml`, is the set's id (`2026-07-05_cylinder_A`).

Which set a run uses is the option `GC_CALIBRATION` (Settings → 3):

- `manual`: the slopes typed in the settings;
- `auto`: the newest set measured on or before the first GC injection of the
  experiment;
- a set's id: that set, whatever the date of the experiment.

Every run writes the slopes it used into its `settings_used.yaml`, so adding
or changing sets later never changes what an existing run says it used.

Keep this folder when you update the app, and copy it to share calibrations.
