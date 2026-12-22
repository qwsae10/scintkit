"""Carrier-phase detrending: cycle-slip repair, high-pass filter, edge mask, receiver clock."""

import logging

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from scintkit.constants import (
    CLOCK_ELEVATION_MASK_DEG,
    CYCLE_SLIP_THRESHOLD_RAD,
    EDGE_PAD_S,
    HIGHPASS_CUTOFF_HZ,
    L1_FREQUENCY_MHZ,
    MAX_SLIP_FRACTION,
    REPAIR_WINDOW_S,
)

from scintkit.formatting import channels
from scintkit.timing import longest_continuous_step_s

logger = logging.getLogger(__name__)


def _rolling_median(series, window):
    """Centered rolling median with at least a tenth of ``window`` samples, like ``Series.rolling().median()``.

    ``series`` may be missing only its first value. The rank filter is about four
    times faster than pandas but needs full windows, so pandas computes both ends.
    """
    def pandas_median(part):
        return part.rolling(window, center=True, min_periods=max(3, window // 10)).median()

    if len(series) < 4 * window or window % 2:
        return pandas_median(series)
    values = series.to_numpy()
    lower = ndimage.rank_filter(values[1:], window // 2 - 1, size=window)
    upper = ndimage.rank_filter(values[1:], window // 2, size=window)
    median = np.r_[np.nan, (lower + upper) / 2]
    median[:window] = pandas_median(series.iloc[:2 * window]).to_numpy()[:window]
    median[-window:] = pandas_median(series.iloc[-2 * window:]).to_numpy()[-window:]
    return pd.Series(median, index=series.index)


def repair_discontinuities_pos(vec, fs, threshold=1, svid=None):
    """Remove steps larger than ``threshold`` from a series sampled at ``fs`` Hz.

    Returns ``(repaired, slip_mask, too_many_slips)``. Missing samples stay missing, and
    a step across them is treated like a step between adjacent samples. A series
    with too many slips is returned as is.
    """
    vec = pd.Series(vec)
    y = vec.dropna()
    slip_mask = pd.Series(False, index=vec.index)
    if y.empty:
        return vec, slip_mask, False

    window = int(REPAIR_WINDOW_S * fs)
    delt = y.diff()
    trend = _rolling_median(delt, window).bfill().ffill()
    residual = (delt - trend).abs()
    good = residual.le(threshold) | residual.isna()
    slip_mask[y.index] = ~good
    n_slips = int(slip_mask.sum())

    if n_slips / len(vec) > MAX_SLIP_FRACTION and len(vec) > 10:
        logger.debug("many cycle slips for %s: %d/%d", svid, n_slips, len(vec))
        return vec, slip_mask, True

    increments = delt.where(good).iloc[1:].interpolate(limit_direction="both").fillna(0.0)
    repaired = y.copy()
    repaired.iloc[1:] = y.iloc[0] + increments.cumsum()
    return repaired.reindex(vec.index), slip_mask, False


def filter_signal_cascaded(x, f_N=HIGHPASS_CUTOFF_HZ, fs=10):
    """Causal 6th-order Butterworth high-pass at ``f_N`` Hz, as three biquads."""
    omega_N = 2 * np.pi * f_N
    y = x
    for a in (np.sqrt(2 + np.sqrt(3)), np.sqrt(2), np.sqrt(2 - np.sqrt(3))):
        b_z, a_z = signal.bilinear([1, 0, 0], [1, a * omega_N, omega_N**2], fs)
        y = signal.lfilter(b_z, a_z, y)
    return y


def make_edge_gap_mask(time, phase, fs, longest_step_s, pad_seconds=EDGE_PAD_S):
    """True within ``pad_seconds`` of arc ends, time steps above ``longest_step_s`` and missing phase samples."""
    phase = np.asarray(phase, dtype=float)
    n = len(phase)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask

    pad = int(round(fs * pad_seconds))
    dt = pd.Series(pd.to_datetime(time)).diff().dt.total_seconds().to_numpy()
    break_idx = np.where((dt > longest_step_s) | ~np.isfinite(phase))[0]
    for p in [0, n - 1, *break_idx.tolist()]:
        mask[max(0, p - pad):min(n, p + pad + 1)] = True
    return mask


def _filter_positions(time_ns, fs, n_dropped, longest_step_s):
    """Position of every sample of one satellite in the series that is filtered.

    A regularly dropped sample leaves an empty position, so that the filter sees
    the true time between samples. A gap leaves none, because it is masked.
    """
    if n_dropped == 0:
        return np.arange(len(time_ns))
    steps = np.diff(time_ns) * fs / 1e9
    steps = np.where(steps > longest_step_s * fs, 1, np.rint(steps)).astype(int)
    return np.r_[0, np.cumsum(steps)]


def highpass_phase(df, fs, in_col="cph1", out_col="detrended_cph1", tr=CYCLE_SLIP_THRESHOLD_RAD,
                   f_N=HIGHPASS_CUTOFF_HZ, n_dropped=0):
    """Add slip-repaired, high-pass filtered phase in radians, plus slip and edge masks.

    Writes ``out_col``, ``cycleslips_*`` and ``edgegap_mask_*``; ``fs`` in Hz.
    ``n_dropped`` is the number of samples the receiver drops every second.
    """
    slip_col = out_col.replace("detrended", "cycleslips")
    mask_col = out_col.replace("detrended", "edgegap_mask")
    df[out_col] = np.nan
    df[slip_col] = False
    df[mask_col] = False

    phase_all = df[in_col].to_numpy(dtype=float)
    time_all = df["datetime"].to_numpy("datetime64[ns]")
    longest_step_s = longest_continuous_step_s(time_all.view(np.int64), fs, n_dropped)
    out_loc, slip_loc, mask_loc = (df.columns.get_loc(c) for c in (out_col, slip_col, mask_col))

    for prn, pos in df.groupby("prn", sort=False).indices.items():
        phase = phase_all[pos]
        finite = np.isfinite(phase)
        if not finite.any():
            continue

        # Interpolate across missing samples so the filter sees a continuous arc.
        positions = _filter_positions(time_all[pos].view(np.int64), fs, n_dropped, longest_step_s)
        phase_rad = np.full(positions[-1] + 1, np.nan)
        phase_rad[positions] = phase
        phase_rad = pd.Series(phase_rad).interpolate(limit_direction="both") * 2 * np.pi
        repaired, cycleslips, too_many_slips = repair_discontinuities_pos(phase_rad, fs=fs, threshold=tr, svid=prn)

        filtered = np.asarray(
            filter_signal_cascaded(repaired.to_numpy(dtype=float), f_N=f_N, fs=fs), dtype=float
        )[positions]
        filtered[~finite] = np.nan
        slip_mask = cycleslips.to_numpy(dtype=bool)[positions]
        slip_mask[~finite] = False

        df.iloc[pos, out_loc] = filtered
        df.iloc[pos, slip_loc] = slip_mask
        # A phase that could not be repaired is flagged like an unsettled filter, for the whole file.
        df.iloc[pos, mask_loc] = too_many_slips | make_edge_gap_mask(time_all[pos], phase, fs, longest_step_s)

    return df


def highpass_all_phases(df, fs, tr=CYCLE_SLIP_THRESHOLD_RAD, n_dropped=0):
    """Detrend ``cph1``, ``cph2`` (and ``cph3`` if present); the slip threshold scales with frequency."""
    for i in channels(df):
        scaled_tr = tr * df[f"freq_{i}"].median() / L1_FREQUENCY_MHZ
        df = highpass_phase(df, fs, in_col=f"cph{i}", out_col=f"detrended_cph{i}", tr=scaled_tr,
                            n_dropped=n_dropped)
    return df


def has_elevation(df):
    """True when any row has a finite elevation."""
    return bool(df["elev"].notna().any()) if "elev" in df.columns else False


def estimate_clock(df, elev_mask=CLOCK_ELEVATION_MASK_DEG):
    """Add ``clock_term``: per receiver epoch, median of detrended phase / frequency (rad/MHz).

    Uses satellites above ``elev_mask`` degrees, or all satellites when the file
    has no elevation at all, and groups by ``epoch`` (see timing.fix_epochs), not by timestamp.
    """
    if has_elevation(df):
        use = ((df["elev"] > elev_mask) & (df["elev"] < 90)).to_numpy()
    else:
        logger.warning("no elevation in the file: receiver clock estimated from all satellites")
        use = np.ones(len(df), dtype=bool)
    epoch = df["epoch"].to_numpy()[use]
    chans = channels(df)
    values = [(df[f"detrended_cph{i}"] / df[f"freq_{i}"]).to_numpy()[use] for i in chans]
    curve = pd.Series(np.concatenate(values), index=np.tile(epoch, len(chans))).dropna()
    curve = curve.groupby(level=0).median()
    df["clock_term"] = curve.reindex(df["epoch"].to_numpy()).to_numpy()
    return df


def clock_correction(df):
    """Add ``detrended_noclk_cph1/2(/3)``: detrended phase minus the receiver clock (rad)."""
    for i in channels(df):
        df[f"detrended_noclk_cph{i}"] = df[f"detrended_cph{i}"] - df["clock_term"] * df[f"freq_{i}"]
    return df


def process_phases(df, fs, tr=CYCLE_SLIP_THRESHOLD_RAD, n_dropped=0):
    """Detrend every channel's phase at ``fs`` Hz and remove the common receiver clock."""
    df = highpass_all_phases(df, fs, tr, n_dropped)
    df = estimate_clock(df)
    return clock_correction(df)
