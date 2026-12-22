"""Slant TEC from dual-frequency carrier phase and pseudorange."""

import numpy as np
import pandas as pd

from scintkit.constants import (
    IONO_CONSTANT,
    SPEED_OF_LIGHT,
    TEC_MAX_GAP,
    TEC_SLIP_THRESHOLD_TECU,
    TECU,
)
from scintkit.phase import repair_discontinuities_pos


def _tec_factor(f1_hz, f2_hz):
    return (f1_hz**2 * f2_hz**2) / (IONO_CONSTANT * (f1_hz**2 - f2_hz**2))


def carrier_phase_tec(phi1_cyc, phi2_cyc, f1_hz, f2_hz):
    """Relative TEC in TECU from carrier phases in cycles (ambiguous offset)."""
    phi1_m = phi1_cyc * (SPEED_OF_LIGHT / f1_hz)
    phi2_m = phi2_cyc * (SPEED_OF_LIGHT / f2_hz)
    return _tec_factor(f1_hz, f2_hz) * (phi1_m - phi2_m) / TECU


def pseudorange_tec(P1_m, P2_m, f1_hz, f2_hz):
    """Absolute but noisy TEC in TECU from pseudoranges in meters."""
    return _tec_factor(f1_hz, f2_hz) * (P2_m - P1_m) / TECU


def _segment_starts(time, carrier_valid, gap_ns):
    """True where a new leveling segment starts: after a time step or a carrier outage longer than ``gap_ns``.

    ``time`` (ns) and ``carrier_valid`` belong to one satellite in time order.
    """
    new = np.zeros(len(time), dtype=bool)
    if len(time) < 2:
        return new
    nat = np.datetime64("NaT", "ns").astype("int64")
    new[1:] = (np.diff(time) > gap_ns) | (time[1:] == nat)
    # Position of the latest valid carrier sample before each row, -1 if there is none.
    last_valid = np.maximum.accumulate(np.where(carrier_valid, np.arange(len(time)), -1))
    previous = np.r_[-1, last_valid[:-1]]
    has_previous = previous >= 0
    new[has_previous] |= carrier_valid[has_previous] & (time[has_previous] - time[previous[has_previous]] > gap_ns)
    new[0] = False
    return new


def _float_column(df, column):
    return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)


def _level_carrier_tec(carrier, pseudo, fs):
    """Slip-repaired carrier TEC of one segment, shifted to the median of the pseudorange TEC (TECU).

    All NaN where the two have no common epochs.
    """
    carrier = repair_discontinuities_pos(carrier, fs=fs, threshold=TEC_SLIP_THRESHOLD_TECU)[0].to_numpy()
    common = np.isfinite(carrier) & np.isfinite(pseudo)
    if not common.any():
        return np.full(len(carrier), np.nan)
    return carrier + (np.median(pseudo[common]) - np.median(carrier[common]))


def add_tec_columns(df, pair="13", *, fs, max_gap=TEC_MAX_GAP, copy=True):
    """Add ``tec_cph{pair}`` and ``tec_rng{pair}`` in TECU for signals ``pair``, e.g. "12".

    Per PRN, data are split where the time step (or carrier outage) exceeds
    ``max_gap``. Within each segment the carrier TEC is slip-repaired and shifted
    so its median matches the pseudorange TEC median at common epochs; it is left
    NaN where there is no pseudorange overlap. The pseudorange TEC is not
    repaired: its noise often exceeds the slip threshold, and removing those
    steps would make the series drift by hundreds of TECU.
    Zero pseudoranges are set to NaN in ``df``. ``fs`` is the sampling rate in Hz.
    """
    if copy:
        df = df.copy()
    gap_ns = pd.to_timedelta(max_gap).value
    a, b = pair

    for column in (f"rng{a}", f"rng{b}"):
        df[column] = df[column].mask(df[column].eq(0))
    f1_hz = _float_column(df, f"freq_{a}") * 1e6
    f2_hz = _float_column(df, f"freq_{b}") * 1e6
    f1_hz[f1_hz == f2_hz] = np.nan  # one frequency gives no TEC
    carrier_raw = carrier_phase_tec(_float_column(df, f"cph{a}"), _float_column(df, f"cph{b}"), f1_hz, f2_hz)
    pseudo = pseudorange_tec(_float_column(df, f"rng{a}"), _float_column(df, f"rng{b}"), f1_hz, f2_hz)
    time_ns = pd.to_datetime(df["datetime"], errors="coerce").to_numpy(dtype="datetime64[ns]").astype("int64")

    carrier = np.full(len(df), np.nan)
    for pos in df.groupby("prn", sort=False, observed=True).indices.values():
        pos = pos[np.argsort(time_ns[pos], kind="stable")]
        new_segment = _segment_starts(time_ns[pos], np.isfinite(carrier_raw[pos]), gap_ns)
        for segment in np.split(pos, np.flatnonzero(new_segment)):
            carrier[segment] = _level_carrier_tec(carrier_raw[segment], pseudo[segment], fs)

    df[f"tec_cph{pair}"] = carrier
    df[f"tec_rng{pair}"] = pseudo
    return df
