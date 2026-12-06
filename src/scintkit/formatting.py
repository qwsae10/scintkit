"""Decode lvl0 receiver codes into constellation, PRN, signal and frequency columns."""

import logging

import numpy as np
import pandas as pd

from scintkit.constants import (
    CONSTELLATIONS,
    GLONASS_K,
    GLONASS_L1_MHZ,
    GLONASS_L1_STEP_MHZ,
    GLONASS_L2_MHZ,
    GLONASS_L2_STEP_MHZ,
    PSEUDORANGE_MAX_M,
    PSEUDORANGE_MIN_M,
    RECEIVER_CLOCK_MAX_S,
    RINEX_PREFIX,
    RINEX_SVID_OFFSET,
    SIGNALS,
    SPEED_OF_LIGHT,
)

logger = logging.getLogger(__name__)

SATELLITE_COLUMNS = ["cons", "prn", "sig_1", "freq_1", "sig_2", "freq_2"]

SIGNAL_COLUMNS = ["sig_1", "freq_1", "sig_2", "freq_2"]


def plausible_ranges(df, column):
    """True where ``column`` (m) can be a recorded pseudorange: a geometric range plus c times the clock bias.

    With the receiver clock bias of each row (``clock_bias``, s, from
    timing.fix_epochs) the range minus that bias must lie within
    PSEUDORANGE_MIN_M-PSEUDORANGE_MAX_M; the bias estimate (about 2 ms, 600 km)
    fits inside their margins. Rows without it allow any bias up to
    RECEIVER_CLOCK_MAX_S, i.e. 1,500-60,000 km.
    """
    rng = df[column].to_numpy(dtype=float)
    bias = df["clock_bias"].to_numpy(dtype=float) if "clock_bias" in df.columns else np.full(len(df), np.nan)
    known = np.isfinite(bias)
    lo = np.where(known, PSEUDORANGE_MIN_M, PSEUDORANGE_MIN_M - SPEED_OF_LIGHT * RECEIVER_CLOCK_MAX_S)
    hi = np.where(known, PSEUDORANGE_MAX_M, PSEUDORANGE_MAX_M + SPEED_OF_LIGHT * RECEIVER_CLOCK_MAX_S)
    geometric = rng - SPEED_OF_LIGHT * np.where(known, bias, 0.0)
    return (geometric >= lo) & (geometric <= hi)


def channels(df):
    """Receiver channels to process: (1, 2, 3) when the frame carries channel 3 (ScintPi 4), else (1, 2)."""
    has_third = all(c in df.columns for c in ("snr3", "cph3", "rng3", "freq_3"))
    return (1, 2, 3) if has_third else (1, 2)


def satellite(code, svid):
    """``(cons, prn, sig_1, freq_1, sig_2, freq_2)`` for a constellation code and svid; MHz, None/NaN if no signal."""
    cons = CONSTELLATIONS[code]
    prn = f"{RINEX_PREFIX[cons]}{svid - RINEX_SVID_OFFSET.get(cons, 0):02d}"
    for name, first, last, sig_1, freq_1, sig_2, freq_2 in SIGNALS:
        if name == cons and first <= svid <= last:
            if cons == "GLO":
                k = GLONASS_K.get(svid, np.nan)
                freq_1 = GLONASS_L1_MHZ + GLONASS_L1_STEP_MHZ * k
                freq_2 = GLONASS_L2_MHZ + GLONASS_L2_STEP_MHZ * k
            return cons, prn, sig_1, freq_1, sig_2, np.nan if freq_2 is None else freq_2
    return cons, prn, None, np.nan, None, np.nan


def format_lvl0(df):
    """Add constellation names, RINEX ``prn``, ``sig_1/2`` and ``freq_1/2`` (MHz); blank absent channels.

    Signals and frequencies already in the file (ScintPi 4) are kept; otherwise
    they come from the ScintPi 3 table. A channel is absent in a row (snr, cph,
    rng -> NaN) when it has no signal or any of its snr, cph, rng is 0; a
    pseudorange that cannot be a geometric range plus the receiver clock bias is
    NaN (``plausible_ranges``). Ranges are kept as recorded, clock bias included.
    Keeps row order; returns a fresh RangeIndex.
    """
    known = df["cons"].isin(list(CONSTELLATIONS))
    if not known.all():
        logger.warning("dropping %d rows with unknown constellation codes", (~known).sum())
    df = df[known].reset_index(drop=True)

    # One integer per satellite, so the signal table is looked up once per satellite instead of once per row.
    key = df["cons"].to_numpy(np.int64) * 1000 + df["svid"].to_numpy(np.int64)
    codes = np.unique(key)
    table = pd.DataFrame([satellite(int(k // 1000), int(k % 1000)) for k in codes],
                         index=codes, columns=SATELLITE_COLUMNS)
    rows = table.reindex(key)
    keep = SIGNAL_COLUMNS if "sig_1" in df.columns else []
    for column in SATELLITE_COLUMNS:
        if column not in keep:
            df[column] = rows[column].to_numpy()

    for i in channels(df):
        snr, cph, rng = (df[f"{name}{i}"] for name in ("snr", "cph", "rng"))
        absent = df[f"sig_{i}"].isna() | snr.eq(0) | cph.eq(0) | rng.eq(0)
        df[f"snr{i}"] = snr.astype(np.float32).mask(absent)
        df[f"cph{i}"] = cph.astype(float).mask(absent)
        df[f"rng{i}"] = rng.astype(float).mask(absent | ~plausible_ranges(df, f"rng{i}"))
    return df


def first_samples(df, interval):
    """First full-rate row of every satellite and ``interval`` ("1s", "1min"); ``datetime`` = interval start.

    Rows must be in time order within each satellite. The input is not modified.
    """
    start = df["datetime"].dt.floor(interval)
    keep = ~pd.MultiIndex.from_arrays([start, df["prn"]]).duplicated()
    out = df.loc[keep].copy()
    out["datetime"] = start[keep]
    return out.reset_index(drop=True)
