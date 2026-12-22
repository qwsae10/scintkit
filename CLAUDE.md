# scintkit conventions

Priorities when they conflict: correct, then readable, then fast. If a
convention causes a bug, report it instead of changing it.

## Data

- **Levels:** lvl0 is full rate, lvl2 is 1 s, lvl3 is 1 min. Files are named `<raw name>_<level>.pq`.
- **Files:** Parquet with brotli compression, a fixed column schema in `schema.py`, and metadata in the footer. Files are written to `.part` and then renamed.
- **Time:** `datetime` is UTC without a time zone, as datetime64[ns]. lvl2 and lvl3 rows carry the start of the interval. Receiver times and the times in ScintPi 4 file names are GPS time.
- **Rows:** long tables with one row per satellite and time. Full-rate frames stay in receiver row order, and `epoch` numbers the receiver epochs.
- **Units:** dB-Hz, cycles, metres, degrees, MHz, TECU, radians and seconds.
- **Coordinates:** latitude is positive north and longitude is positive east, in degrees. Elevation can be negative.
- **Missing data:** NaN, never zero. A channel is blanked when its C/N0, phase or pseudorange is zero.
- **Flags:** 0 is good and 1 is bad, with separate flags for S4 and sigma-phi.
- Never edit raw data or overwrite existing outputs without asking.

## Names

- `cons`, `svid`, `prn`, `elev`, `azim`, `snr`, `cph`, `rng`. `prn` is the RINEX label, such as G01.
- Measurements are `snr1`, `cph1`, `rng1`. Derived values are `s4_1`, `sigma_phi_1`, `freq_1`. TEC uses the pair, as in `tec_cph12`.
- Constants and variables carry a unit suffix such as `_HZ`, `_S`, `_M` or `_ns`. `fs` is the sampling rate in Hz.

## Code

- One module per processing step, thresholds in `constants.py`, private helpers with a leading underscore.
- Each function does one job. Flat over nested. No clever one-liners.
- Docstrings are a one-line summary with units, then short prose, without parameter tables. Comments explain the reason for a value, not what the code does.
- One bad file is logged and never stops a batch. A classifier failure leaves minutes Unclassified and is recorded in the metadata.
- Do not change the classifier features (`machine_learning/features.py`) without retraining the model.
- `legacy/` is kept for reference and is not maintained.

## Plots

TEC black, elevation green on the right axis, S4 blue, sigma-phi red, channel 2
dashed, dashed grid, time axis labeled UT as HH:MM.

## Tests

pytest functions with descriptive names, and small fixtures in `tests/fixtures`:

```bash
python -m pytest tests
```
