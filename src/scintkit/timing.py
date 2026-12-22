"""Sampling rate and receiver epochs recovered from damaged float32 time-of-week stamps.

The receiver stores time-of-week as float32: late in the GPS week adjacent
20 Hz epochs share one value, and a file crossing the week boundary jumps back
7 days. Rows are written epoch by epoch, so row order still separates epochs.
"""

import logging

import numpy as np
import pandas as pd

from scintkit.constants import (
    CLOCK_ELEVATION_MASK_DEG,
    CLOCK_ERROR_S,
    CLOCK_FIT_MIN_SHARE,
    EARTH_RADIUS_M,
    FACE_VALUE_GAP_MARGIN_S,
    FLOAT32_TOW_MAX_ERROR_S,
    GPS_ORBIT_RADIUS_M,
    MAX_CLOCK_CORRECTION_S,
    MAX_GAP_PASSES,
    MIN_MODAL_FRACTION,
    ROW_ORDER_MIN_SIDE_EPOCHS,
    ROW_ORDER_WINDOW_EPOCHS,
    SPEED_OF_LIGHT,
)

logger = logging.getLogger(__name__)

WEEK_NS = 7 * 86400 * 10**9


def detect_sampling(df):
    """``(sampling rate in Hz, samples dropped in every second)`` from the modal samples per satellite-second.

    One ScintPi 4 drops one of its 50 samples every second: it has 49 samples
    per second on a 20 ms grid. Its rate is 50 Hz, with one regular drop.
    Raises ValueError when the frame is empty or no count dominates.
    """
    counts = df.groupby([df["datetime"].dt.floor("1s"), "cons", "svid"], observed=True).size()
    if counts.empty:
        raise ValueError("cannot determine the sampling rate of an empty frame")
    share = counts.value_counts(normalize=True)
    if share.iloc[0] < MIN_MODAL_FRACTION:
        raise ValueError(f"no dominant samples-per-second count: {share.head(3).to_dict()}")
    count = int(share.index[0])
    if 10**9 % count:  # no whole-nanosecond period, so not a sampling rate of the receivers
        steps = np.diff(np.unique(df["datetime"].to_numpy("datetime64[ns]").view(np.int64)))
        periods, n_steps = np.unique(steps, return_counts=True)
        if periods[n_steps.argmax()] * (count + 1) == 10**9:
            return float(count + 1), 1
    return float(count), 0


def detect_sampling_rate(df):
    """Sampling rate (Hz) from the data, see ``detect_sampling``."""
    return detect_sampling(df)[0]


def receiver_epochs(df):
    """Receiver epoch number (0, 1, ...) of every row, from row order and raw ``datetime``.

    A new epoch starts when the time changes, or when a satellite reappears
    under the same time (two epochs collapsed onto one float32 value).
    """
    keys = [df["datetime"], df["cons"], df["svid"]]
    occurrence = df.groupby(keys, sort=False, observed=True).cumcount()
    level = occurrence.groupby(df["datetime"], sort=False).cummax().to_numpy()
    time = df["datetime"].to_numpy()
    boundary = np.r_[True, (time[1:] != time[:-1]) | (level[1:] > level[:-1])]
    return np.cumsum(boundary) - 1


def longest_continuous_step_s(time_ns, fs, n_dropped=0):
    """Longest time step (s) between two samples of one satellite that is not a gap.

    ``n_dropped`` samples missing in a row are allowed (see detect_sampling). Times that fix_epochs could not place on the 1/fs grid keep their float32
    rounding, so a longer step is allowed for them.
    """
    if np.all(time_ns % round(1e9 / fs) == 0):
        return (1.5 + n_dropped) / fs
    return (1 + n_dropped) / fs + 2 * FLOAT32_TOW_MAX_ERROR_S + FACE_VALUE_GAP_MARGIN_S


def unwrap_weeks(times):
    """Undo the 7-day jump back at a GPS week boundary (ns); ValueError if time still runs backwards."""
    times = times + np.r_[0, np.cumsum(np.diff(times) < -WEEK_NS // 2)] * WEEK_NS
    if np.any(np.diff(times) < 0):
        raise ValueError("timestamps run backwards")
    return times


def _grid_slots(times, period):
    """Strictly increasing grid slots (multiples of ``period`` ns) nearest ``times`` (ns).

    Each epoch takes the grid slot just below or above its time; dynamic
    programming picks the path with the fewest skipped slots, then the
    smallest squared residual.
    """
    lower = times // period
    cand = np.stack([lower, lower + 1], axis=1)
    resid = np.abs(times[:, None] - cand * period).astype(float)
    ok = resid <= max(0.625 * period + 1000, period / 2)  # float32 error is up to 31.25 ms
    if not ok.any(axis=1).all():
        raise ValueError("timestamps too far from the sampling grid")

    # cost[s] is (skipped slots, squared residual) of the best path that puts the
    # current epoch in candidate slot s. back[e, s] is the candidate the previous
    # epoch took on that path. Tuples compare skipped slots first.
    cand_l, err_l, ok_l = cand.tolist(), (resid**2).tolist(), ok.tolist()
    unreachable = (np.inf, np.inf)
    cost = [(0, err_l[0][s]) if ok_l[0][s] else unreachable for s in (0, 1)]
    back = np.zeros((len(times), 2), dtype=np.int8)
    for e in range(1, len(times)):
        new = [unreachable, unreachable]
        for s in (0, 1):
            if not ok_l[e][s]:
                continue
            for p in (0, 1):
                step = cand_l[e][s] - cand_l[e - 1][p]
                if step >= 1 and cost[p] != unreachable:
                    c = (cost[p][0] + step - 1, cost[p][1] + err_l[e][s])
                    if c < new[s]:
                        new[s], back[e, s] = c, p
        if new == [unreachable, unreachable]:
            raise ValueError(f"no increasing grid path at epoch {e}")
        cost = new

    # Walk back from the cheaper final candidate.
    slots = np.empty(len(times), dtype=np.int64)
    s = 0 if cost[0] <= cost[1] else 1
    for e in range(len(times) - 1, -1, -1):
        slots[e] = cand_l[e][s]
        s = back[e, s]
    return slots


def receiver_clock(df, epoch):
    """Receiver clock bias (ns) of every receiver epoch from the GPS pseudoranges; None if the frame has none.

    A ScintPi 3 stamp is receiver time, GPS time plus the clock bias, and the
    pseudoranges carry the same bias times c. Subtracting a geometric range from
    each satellite's recorded elevation (circular GPS orbit, spherical Earth)
    leaves the bias to about 2 ms, the per-epoch median over satellites above
    CLOCK_ELEVATION_MASK_DEG. That is far inside the 25 ms that separates two
    20 Hz slots, which the stamps alone cannot tell apart once the bias passes
    half a period. Epochs without GPS pseudoranges are interpolated.
    """
    if not {"rng1", "elev", "cons"} <= set(df.columns):
        return None
    rng = df["rng1"].to_numpy(dtype=float)
    elev = df["elev"].to_numpy(dtype=float)
    use = (df["cons"].to_numpy() == 0) & (elev >= CLOCK_ELEVATION_MASK_DEG) & (elev < 90) & (rng > 0)
    sin_el = np.sin(np.radians(elev[use]))
    geometric = np.sqrt(GPS_ORBIT_RADIUS_M**2 - EARTH_RADIUS_M**2 * (1 - sin_el**2)) - EARTH_RADIUS_M * sin_el
    bias = (rng[use] - geometric) / SPEED_OF_LIGHT * 1e9
    # the raw ranges come before format_lvl0, so the plausibility test is on the bias
    keep = np.abs(bias) < MAX_CLOCK_CORRECTION_S * 1e9
    if not keep.any():
        return None
    per_epoch = pd.Series(bias[keep]).groupby(epoch[use][keep]).median()
    return np.interp(np.arange(int(epoch[-1]) + 1), per_epoch.index.to_numpy(), per_epoch.to_numpy())


def _face_value_gaps(times, period):
    """Missing epochs before each epoch where consecutive stamps jump too far for the rounding to explain.

    Two consecutive stamps differ by one period plus at most twice the float32
    rounding (62.5 ms), so a longer jump (plus FACE_VALUE_GAP_MARGIN_S) is an
    outage. Its length, rint(jump / period) - 1 epochs, can be off by as much
    as that rounding, so it is settled with the median stamp offset of up to
    ROW_ORDER_WINDOW_EPOCHS epochs on either side, each side cut at the next
    outage: two outages a few epochs apart are each measured on their own.
    """
    n, window = len(times), ROW_ORDER_WINDOW_EPOCHS
    jump = np.diff(times)
    limit = period + (2 * FLOAT32_TOW_MAX_ERROR_S + FACE_VALUE_GAP_MARGIN_S) * 1e9
    after = np.flatnonzero(jump >= limit) + 1  # first epoch after each outage
    missing = np.zeros(n, dtype=np.int64)
    if not after.size:
        return missing
    missing[after] = np.rint(jump[after - 1] / period).astype(np.int64) - 1
    offset = (times - (times[0] // period + np.arange(n) + np.cumsum(missing)) * period).astype(float)
    edges = np.r_[0, after, n]
    for i, j in enumerate(after):
        before = np.median(offset[max(edges[i], j - window):j])
        later = np.median(offset[j:min(edges[i + 2], j + window)])
        missing[j] = max(missing[j] + int(np.rint((later - before) / period)), 0)
    return missing


def _missing_epoch_steps(offset, period):
    """Slots to skip at each epoch where the median ``offset`` (ns) steps by whole periods; zero elsewhere."""
    n, window = len(offset), ROW_ORDER_WINDOW_EPOCHS
    k = np.arange(n)
    trailing = pd.Series(offset).rolling(window, min_periods=1).median().to_numpy()
    before = np.r_[trailing[0], trailing[:-1]]  # median of the window that ends just before each epoch
    after = trailing[np.minimum(k + window - 1, n - 1)]  # and of the window that starts at it
    step = np.rint((after - before) / period).astype(np.int64)
    # a median of a few epochs at either end of the file is one rounding error, not a level
    step[(np.minimum(k, n - k) < ROW_ORDER_MIN_SIDE_EPOCHS)] = 0
    found = np.flatnonzero(step)
    # Largest steps first; each claims one window on either side. The step goes where
    # the offsets before it fit the level before and those after it the level after.
    # Steps are signed: where two gaps lie within a window of each other the first
    # pass skips too many slots at one of them, and the next pass takes them back.
    change = np.zeros(n, dtype=np.int64)
    free = np.ones(n, dtype=bool)
    for peak in found[np.argsort(-np.abs(after - before)[found], kind="stable")]:
        if not free[peak]:
            continue
        free[max(peak - window, 0):peak + window] = False
        a, b = max(peak - window // 2, 0), min(peak + window // 2 + 1, n)
        early = np.r_[0, np.cumsum(np.abs(offset[a:b] - before[peak]))]
        late = np.r_[0, np.cumsum(np.abs(offset[a:b] - after[peak])[::-1])][::-1]
        change[min(a + int(np.argmin(early + late)), n - 1)] = step[peak]
    return change


def _slots_from_stamps(stamps, period, clock_free=False):
    """``(slots, share)``: row-order slots (multiples of ``period`` ns) for ``stamps`` (ns, one per epoch), and the
    share of epochs whose stamp lies within the float32 rounding (plus CLOCK_ERROR_S) of its slot. ``clock_free``:
    the receiver clock bias has been taken off the stamps.

    The stamps enter only through their offset from the row-order grid,
    ``stamps - k * period`` for epoch ``k``: the float32 rounding of each stamp
    plus whatever clock bias is left in it. Jumps between consecutive stamps that
    the rounding cannot explain are outages and are skipped at face value
    (``_face_value_gaps``). Then, where the median offset of the window after an
    epoch exceeds that of the window before it by whole periods, epochs are
    missing there and that many slots are skipped. Slower changes and steps of
    less than half a period move no epoch, so one stamp that rounds late cannot
    delay the epochs after it. The median offset left over fixes the first slot,
    taken to lie within half a period (a tie goes to the earlier slot). Last,
    single epochs left a period from their stamps are settled
    (``_settle_single_epochs``).
    """
    n, window = len(stamps), ROW_ORDER_WINDOW_EPOCHS
    k = np.arange(n)
    first = int(stamps[0] // period)
    offset = (stamps - (first + k) * period).astype(float)
    gaps = np.cumsum(_face_value_gaps(stamps, period))
    offset -= gaps * period
    for _ in range(MAX_GAP_PASSES):
        change = _missing_epoch_steps(offset, period)
        if not change.any():
            break
        gaps += np.cumsum(change)
        offset -= np.cumsum(change) * period
    else:
        raise ValueError("missing epochs could not be located from row order")
    gaps = np.maximum.accumulate(np.maximum(gaps, 0))  # time never runs backwards
    shift = int(np.ceil(np.median(offset) / period - 0.5))
    slots = first + shift + k + gaps
    # the clock bias left in the stamps: none when the clock was taken off, else the local median offset
    level = 0.0 if clock_free else pd.Series((stamps - slots * period).astype(float)).rolling(
        window, center=True, min_periods=1).median().to_numpy()
    slots = _settle_single_epochs(stamps, slots, period, level)
    resid = (stamps - slots * period).astype(float) - level
    share = float(np.mean(np.abs(resid) <= (FLOAT32_TOW_MAX_ERROR_S + CLOCK_ERROR_S) * 1e9))
    return slots, share


def _settle_single_epochs(stamps, slots, period, level):
    """Move single epochs next to a gap by one or two slots where their own stamp says so.

    Medians cannot place a missing epoch that lies between one epoch and an
    outage (one missing, one epoch, then many missing), so such an epoch can be
    left a period or two from its stamp. An epoch whose stamp, minus ``level``
    (the clock bias left in the stamps, ns), lies beyond the float32 rounding
    plus CLOCK_ERROR_S from its slot moves to the nearby slot within that
    distance when the gap leaves room. Epochs that fit either slot stay.
    """
    tol = (FLOAT32_TOW_MAX_ERROR_S + CLOCK_ERROR_S) * 1e9
    resid = (stamps - slots * period).astype(float) - level
    slots = slots.copy()
    for m in (1, -1, 2, -2):
        step = np.diff(slots)
        room = np.r_[step > m, True] if m > 0 else np.r_[True, step > -m]
        move = (np.abs(resid) > tol) & (np.abs(resid - m * period) <= tol) & room
        slots[move] += m
        resid[move] -= m * period
    return slots


def _row_order_slots(times, period, clock=None):
    """Grid slots (multiples of ``period`` ns) from row order: consecutive epochs take consecutive slots.

    With the receiver clock bias (``clock``, ns per epoch) the stamps minus the
    clock are GPS time plus the float32 rounding, so neither a bias beyond half a
    period nor a clock reset can be taken for a missing epoch or move the first
    slot. That clock is used only if most epochs then sit within the rounding of
    their slots; otherwise, and without a clock, the stamps alone are used, with
    the bias taken to lie within half a period. See ``_slots_from_stamps``.
    """
    if clock is not None:
        slots, share = _slots_from_stamps(times - np.asarray(clock, dtype=float), period, clock_free=True)
        if share >= CLOCK_FIT_MIN_SHARE:
            return slots
        logger.warning("pseudorange clock does not fit the time stamps (%.2f of epochs): epochs placed from the "
                       "stamps alone", share)
    return _slots_from_stamps(times, period)[0]


def grid_times(times, fs, clock=None):
    """``(grid times, fallback used)``: strictly increasing times (ns) on the 1/fs grid nearest ``times`` (ns).

    When no path stays within the float32 error (the stamps also carry the
    receiver clock bias), row order wins: see ``_row_order_slots``, which takes
    ``clock`` (receiver clock bias in ns per epoch, or None) off the stamps first.
    """
    period = round(1e9 / fs)
    if period * fs != 1e9:
        raise ValueError(f"{fs:g} Hz has no whole-nanosecond period")
    try:
        return _grid_slots(times, period) * period, False
    except ValueError:
        return _row_order_slots(times, period, clock) * period, True


def fix_epochs(df, fs):
    """Add ``epoch`` (receiver epoch number) and move ``datetime`` onto the 1/fs grid, one time per epoch.

    ``df`` must be in receiver row order. If the reconstruction cannot be
    trusted the raw times are kept and a warning is logged. GPS pseudoranges
    (``rng1``, ``elev``), when present, give the receiver clock bias, which is
    taken off the stamps of epochs placed by row order (see ``receiver_clock``)
    and added as ``clock_bias`` (s) for formatting.format_lvl0's range test.
    """
    df = df.reset_index(drop=True)
    epoch = receiver_epochs(df)
    df["epoch"] = epoch
    starts = np.r_[0, np.flatnonzero(np.diff(epoch)) + 1]
    raw = df["datetime"].to_numpy("datetime64[ns]").astype(np.int64)[starts]
    clock = receiver_clock(df, epoch)
    if clock is not None:
        df["clock_bias"] = clock[epoch] / 1e9
    try:
        unwrapped = unwrap_weeks(raw)
        fixed, fallback = grid_times(unwrapped, fs, clock)
        worst = np.abs(fixed - unwrapped).max() / 1e9
        if worst > MAX_CLOCK_CORRECTION_S:
            raise ValueError(f"an epoch would move by {worst:.2f} s")
    except ValueError as error:
        logger.warning("keeping raw timestamps, epoch reconstruction failed: %s", error)
        return df
    if fallback and clock is None:
        logger.warning("epochs placed by row order without GPS pseudoranges: the first slot assumes a receiver "
                       "clock bias within half a sampling interval")
    logger.info("%d receiver epochs, %d shared a timestamp%s", len(raw), len(raw) - len(np.unique(raw)),
                "; placed by row order" if fallback else "")
    df["datetime"] = pd.to_datetime(fixed[epoch])
    return df
