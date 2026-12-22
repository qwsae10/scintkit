"""Per-minute scintillation products, their quality flags, and lvl2/lvl3 assembly."""

import logging

import numpy as np
import pandas as pd

from scintkit import schema
from scintkit.amplitude import add_detrended_snr, compute_s4, compute_s4_corrected, compute_tau
from scintkit.constants import S4_MIN_SAMPLE_FRACTION, SIGMA_PHI_MAX_DROPPED_SAMPLES
from scintkit.formatting import channels, first_samples, format_lvl0
from scintkit.phase import process_phases
from scintkit.tec import add_tec_columns
from scintkit.timing import detect_sampling, fix_epochs

logger = logging.getLogger(__name__)


def compute_sigma_phi(phase):
    """Standard deviation of detrended phase (rad); NaN if there are no samples."""
    phase = phase[~np.isnan(phase)]
    return np.std(phase) if len(phase) > 0 else np.nan


def _add_quality_flags(minute, expected):
    """Add 0/1 ``sigma_phi_quality_flag_*`` and ``s4_quality_flag_*`` (1 = bad).

    sigma-phi is bad near an arc edge or gap, with more than
    SIGMA_PHI_MAX_DROPPED_SAMPLES missing, or for GLONASS; S4 is bad with fewer
    than S4_MIN_SAMPLE_FRACTION of the samples ``expected`` in a minute.
    """
    is_glonass = minute["prn"].str.startswith("R")
    for i in (i for i in (1, 2, 3) if f"n_s4_{i}" in minute.columns):
        sigma_phi_bad = (
            minute.pop(f"_edge_gap_{i}")
            | minute[f"n_sigphi_{i}"].lt(expected - SIGMA_PHI_MAX_DROPPED_SAMPLES)
            | is_glonass
        )
        minute[f"sigma_phi_quality_flag_{i}"] = sigma_phi_bad.astype(np.int8)
        minute[f"s4_quality_flag_{i}"] = minute[f"n_s4_{i}"].lt(expected * S4_MIN_SAMPLE_FRACTION).astype(np.int8)
    return minute


def minute_products(df, fs, n_dropped=0):
    """One row per satellite and UTC minute (``datetime`` = minute start) with the per-channel products.

    ``df`` is the full-rate frame after process_phases; ``fs`` in Hz. ``n_dropped`` samples
    of every second are not expected (see timing.detect_sampling). See docs/data_levels.md.
    """
    keys = [df["prn"], df["datetime"].dt.floor("1min")]
    grouped = df.groupby(keys, sort=False)
    number = grouped.ngroup().to_numpy()
    n_minutes = grouped.ngroups
    # Rows of each satellite-minute, in time order as in ``df``.
    order = np.argsort(number, kind="stable")
    rows = np.split(order, np.flatnonzero(np.diff(number[order])) + 1)

    time_ns = df["datetime"].to_numpy("datetime64[ns]").astype(np.int64)
    minute = pd.DataFrame({key.name: key.to_numpy()[[r[0] for r in rows]] for key in keys})
    for i in channels(df):
        df = add_detrended_snr(df, i=i)
        snr = df[f"snr{i}"].to_numpy()
        snr_detrended = df[f"snr{i}_new"].to_numpy()
        phase = df[f"detrended_noclk_cph{i}"].to_numpy()
        minute[f"s4_{i}"] = [compute_s4(snr[r]) for r in rows]
        minute[f"s4_corrected_{i}"] = [compute_s4_corrected(snr[r]) for r in rows]
        minute[f"s4_detrended_{i}"] = [compute_s4(snr_detrended[r]) for r in rows]
        minute[f"tau_{i}"] = [compute_tau(snr[r], time_ns[r], fs) for r in rows]
        minute[f"sigma_phi_{i}"] = [compute_sigma_phi(phase[r]) for r in rows]
        minute[f"n_s4_{i}"] = _count(number, ~np.isnan(snr), n_minutes)
        minute[f"n_sigphi_{i}"] = _count(number, ~np.isnan(phase), n_minutes)
        minute[f"n_cycleslip_{i}"] = _count(number, df[f"cycleslips_cph{i}"].to_numpy(), n_minutes)
        minute[f"_edge_gap_{i}"] = _count(number, df[f"edgegap_mask_cph{i}"].to_numpy(), n_minutes) > 0
    return _add_quality_flags(minute, expected=(fs - n_dropped) * 60)


def _count(number, selected, n_minutes):
    """Number of ``selected`` samples in every satellite-minute; ``number`` is the satellite-minute of each sample."""
    return np.bincount(number[selected], minlength=n_minutes)


def compute_products(df, fs=None):
    """lvl0 frame -> ``(frame, minute, fs)``.

    ``frame`` is the full-rate frame (receiver epochs fixed, signals decoded,
    detrended phase and TEC added; channel 3 and TEC pair 13 when present), ``minute`` the per-minute products, and
    ``fs`` the sampling rate in Hz (detected from the data when None).
    """
    n_dropped = 0
    if fs is None:
        fs, n_dropped = detect_sampling(df)
    logger.info("sampling rate %g Hz, %d samples dropped every second", fs, n_dropped)
    df = format_lvl0(fix_epochs(df, fs))
    logger.info("processing phases")
    df = process_phases(df, fs, n_dropped=n_dropped)
    logger.info("computing TEC")
    for pair in ("12", "13") if 3 in channels(df) else ("12",):
        df = add_tec_columns(df, pair=pair, fs=fs, copy=False)
    logger.info("computing minute products")
    return df, minute_products(df, fs, n_dropped), fs


def assemble(frame, minute, interval):
    """lvl3 (``interval="1min"``) or lvl2 (``"1s"``) table: first sample per satellite and interval
    plus that satellite-minute's products, conformed to schema.LVL3_COLUMNS or schema.COLUMNS
    (channel-3 columns only when the frame has them).

    For lvl3, ``minute`` must carry the classification columns (see machine_learning.classify).
    """
    rows = first_samples(frame, interval)
    rows["_minute"] = rows["datetime"].dt.floor("1min")
    rows = rows.merge(minute.rename(columns={"datetime": "_minute"}), on=["prn", "_minute"], how="left")
    return schema.conform(rows, schema.LVL3_COLUMNS if interval == "1min" else schema.COLUMNS)
