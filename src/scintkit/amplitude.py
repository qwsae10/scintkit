"""Amplitude scintillation: SNR detrending, S4, bias-corrected S4 and tau."""

import numpy as np
import pandas as pd

from scintkit.constants import (
    DETRENDED_SNR_OFFSET_DB,
    MIN_TAU_SECONDS,
    MIN_UNIQUE_SNR,
    SNR_DETREND_WINDOW,
    TAU_CORRELATION_LEVEL,
)


def add_detrended_snr(df, i=1):
    """Add ``snr{i}_avg`` (centered moving average, dB) and ``snr{i}_new`` (detrended SNR, dB).

    The detrended SNR is offset by DETRENDED_SNR_OFFSET_DB so it stays positive.
    """
    snr = df[f"snr{i}"].to_numpy()
    time = df["datetime"].to_numpy()
    average = np.full(len(df), np.nan)
    for pos in df.groupby("prn", sort=False, observed=True).indices.values():
        pos = pos[np.argsort(time[pos], kind="stable")]
        series = pd.Series(snr[pos], index=pd.DatetimeIndex(time[pos]))
        average[pos] = series.rolling(SNR_DETREND_WINDOW, center=True).mean().to_numpy()
    df[f"snr{i}_avg"] = average
    df[f"snr{i}_new"] = snr - average + DETRENDED_SNR_OFFSET_DB
    return df


def _valid(snr):
    """Valid samples as double precision."""
    snr = np.asarray(snr, dtype=float)
    return snr[~np.isnan(snr)]


def compute_s4(snr):
    """S4 from SNR samples in dB; NaN if there are none."""
    snr = _valid(snr)
    if len(snr) == 0:
        return np.nan
    lin_snr = 10 ** (snr / 10)
    return np.std(lin_snr) / np.mean(lin_snr)


def compute_s4_corrected(snr):
    """S4 with the C/N0 noise contribution removed (Van Dierendonck 1993)."""
    snr = _valid(snr)
    if len(snr) == 0:
        return np.nan
    lin_snr = 10 ** (snr / 10)
    mean = np.mean(lin_snr)
    s4 = np.std(lin_snr) / mean
    # S4 that receiver noise alone produces at this mean C/N0 (linear, Hz).
    s4_noise = np.sqrt(100 / mean * (1 + 500 / (19 * mean)))
    val = s4**2 - s4_noise**2
    return np.sqrt(val) if val > 0 else 0


def _autocorrelation(x):
    """Sum of lagged products of ``x`` for lags 0, 1, ... samples."""
    return np.correlate(x, x, mode="full")[len(x) - 1:]


def compute_tau(snr, time_ns, fs):
    """Decorrelation time (s): the first lag at which the normalized autocorrelation of the
    linear intensity 10**(snr/10) drops below 0.5.

    Samples are placed by their time, so a gap does not shorten the lags across it.
    NaN with fewer than MIN_TAU_SECONDS * fs samples, flat input, or no such lag.
    """
    valid = ~np.isnan(snr)
    snr = _valid(snr)
    if len(snr) < MIN_TAU_SECONDS * fs or len(np.unique(snr)) < MIN_UNIQUE_SNR:
        return np.nan
    intensity = 10 ** (snr / 10)
    deviation = intensity - intensity.mean()
    time_ns = time_ns[valid]
    slot = np.rint((time_ns - time_ns.min()) * fs / 1e9).astype(int)
    n_slots = slot.max() + 1
    x = np.zeros(n_slots)
    x[slot] = deviation
    ac = _autocorrelation(x)
    if len(snr) < n_slots:
        # Fewer sample pairs contribute where samples are missing, so scale each lag to a full set of pairs.
        present = np.zeros(n_slots)
        present[slot] = 1
        n_pairs = _autocorrelation(present)
        n_pairs[n_pairs == 0] = np.nan
        ac = ac * np.arange(n_slots, 0, -1) / n_pairs
    below = np.flatnonzero(ac < TAU_CORRELATION_LEVEL * ac[0])
    return below[0] / fs if len(below) else np.nan
