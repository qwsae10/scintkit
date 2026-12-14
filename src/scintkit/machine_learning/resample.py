"""Resample a full-rate frame to 20 Hz so that receivers faster than 20 Hz (ScintPi 4 at 50 Hz) can be classified.

The classifier features assume 20 Hz. C/N0 (as linear power) and TEC of every
satellite are resampled with a polyphase anti-aliasing filter, one run of
continuous samples at a time. On 28 hand-labeled ScintPi 4 receiver-days the S4
of the resampled data agreed with the S4 at 50 Hz within 0.001 for almost all minutes.
"""

from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import signal

TARGET_HZ = 20
TARGET_NS = 10**9 // TARGET_HZ
MIN_RUN_S = 2  # shorter runs of continuous samples are dropped
COLUMNS = ["datetime", "prn", "epoch", "elev", "snr1", "snr2", "tec_cph12"]


def source_period_ns(time_ns):
    """Sampling period of the receiver (ns): the most common step between successive epochs.

    This is used instead of the detected rate because one ScintPi 4 drops one of
    its 50 samples every second: its rate is detected as 49 Hz, but its samples
    are on the 20 ms grid.
    """
    steps = np.diff(np.unique(time_ns))
    values, counts = np.unique(steps[steps > 0], return_counts=True)
    return int(values[counts.argmax()])


def _dense(slots, values):
    """Values on every grid slot from the first to the last; single missing samples are filled linearly."""
    dense = np.full(slots[-1] - slots[0] + 1, np.nan)
    dense[slots - slots[0]] = values
    gap = np.flatnonzero(np.isnan(dense[1:-1])) + 1
    gap = gap[np.isfinite(dense[gap - 1]) & np.isfinite(dense[gap + 1])]
    dense[gap] = (dense[gap - 1] + dense[gap + 1]) / 2
    return dense


def _runs(finite):
    """(start, stop) positions of the runs of finite values."""
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False].astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def _resample_series(first_slot, values, period, ratio, align):
    """One satellite's series on the 20 Hz grid, run by run: ``(times ns, values)``.

    ``values`` are on consecutive source slots starting at ``first_slot``.
    ``align`` is the number of source samples between two slots that also lie
    on the 20 Hz grid (5 at 50 Hz); every run starts on such a slot.
    """
    times, out = [], []
    for start, stop in _runs(np.isfinite(values)):
        start += (-(first_slot + start)) % align
        if (stop - start) * period < MIN_RUN_S * 10**9:
            continue
        resampled = signal.resample_poly(values[start:stop], ratio.numerator, ratio.denominator, padtype="line")
        times.append((first_slot + start) * period + np.arange(len(resampled), dtype=np.int64) * TARGET_NS)
        out.append(resampled)
    if not times:
        return np.empty(0, dtype=np.int64), np.empty(0)
    return np.concatenate(times), np.concatenate(out)


def resample_to_20hz(frame):
    """Full-rate frame (after compute_products) -> 20 Hz frame with the columns ``compute_features`` reads.

    ``epoch`` numbers the 20 Hz epochs. Elevation is interpolated.
    """
    time_all = frame["datetime"].to_numpy("datetime64[ns]").view(np.int64)
    period = source_period_ns(time_all)
    ratio = Fraction(period, TARGET_NS)  # output samples per input sample (2/5 at 50 Hz)
    align = int(np.lcm(period, TARGET_NS) // period)
    series_columns = {name: frame[name].to_numpy(dtype=float) for name in ("snr1", "snr2", "tec_cph12")}
    elev_all = frame["elev"].to_numpy(dtype=float)
    parts = []
    for prn, pos in frame.groupby("prn", sort=False, observed=True).indices.items():
        pos = pos[np.argsort(time_all[pos], kind="stable")]
        slots = np.rint(time_all[pos] / period).astype(np.int64)
        keep = np.r_[True, np.diff(slots) > 0]  # one sample per grid slot
        pos, slots = pos[keep], slots[keep]
        series = {}
        for name, values in series_columns.items():
            values = values[pos]
            if name != "tec_cph12":
                values = 10 ** (values / 10)  # resample power, not dB
            times, resampled = _resample_series(slots[0], _dense(slots, values), period, ratio, align)
            if name != "tec_cph12":
                resampled = 10 * np.log10(np.maximum(resampled, 1e-3))
            series[name] = pd.Series(resampled, index=times)
        table = pd.DataFrame(series)
        table = table[(table.index >= slots[0] * period) & (table.index <= slots[-1] * period)]
        if table.empty:
            continue
        elev = elev_all[pos]
        known = np.isfinite(elev)
        table["elev"] = np.interp(table.index.to_numpy(), slots[known] * period, elev[known]) if known.any() else np.nan
        table["prn"] = prn
        parts.append(table.rename_axis("time_ns").reset_index())
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c == "datetime" else float) for c in COLUMNS})
    out = pd.concat(parts, ignore_index=True)
    out["epoch"] = out["time_ns"] // TARGET_NS
    out["datetime"] = pd.to_datetime(out.pop("time_ns"))
    return out[COLUMNS]
