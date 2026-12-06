import numpy as np
import pandas as pd
import pytest

from scintkit.formatting import format_lvl0, satellite
from scintkit.timing import detect_sampling_rate, fix_epochs


def _row(cons, svid, **values):
    row = {"cons": cons, "svid": svid, "snr1": 40, "snr2": 40,
           "cph1": 1e8, "cph2": 8e7, "rng1": 2e7, "rng2": 2e7}
    return {**row, **values}


def test_signal_table():
    assert satellite(6, 5) == ("GLO", "R05", "GLO_L1OF", 1602.5625, "GLO_L2OF", 1246.4375)
    assert satellite(6, 26)[3] == 1602 - 6 * 0.5625
    assert satellite(3, 11) == ("BDS", "C11", "BDS_B1I", 1561.098, "BDS_B2I", 1207.14)
    assert satellite(3, 23)[:4] == ("BDS", "C23", "BDS_B1I", 1561.098)
    assert satellite(3, 23)[4] is None and np.isnan(satellite(3, 23)[5])
    assert satellite(5, 194)[1:3] == ("J02", "QZS_L1CA")
    assert satellite(1, 131)[1:3] == ("S31", "SBAS_L1CA")
    assert satellite(2, 11)[1:] == ("E11", "GAL_E1", 1575.42, "GAL_E5b", 1207.14)


def test_absent_channels_and_bad_pseudoranges_become_nan():
    df = format_lvl0(pd.DataFrame([
        _row(0, 1),
        _row(0, 2, cph2=0.0),  # no L2C: channel 2 absent
        _row(3, 23),  # BeiDou-3: channel 2 is junk
        _row(1, 131),  # SBAS: no channel 2
        _row(2, 5, rng1=3.2e8),  # impossible pseudorange
        _row(4, 1),  # unknown constellation code: dropped
    ]))
    assert df["prn"].tolist() == ["G01", "G02", "C23", "S31", "E05"]
    assert df[["snr2", "cph2", "rng2"]].isna().all(axis=1).tolist() == [False, True, True, True, False]
    assert df[["snr1", "cph1"]].notna().all().all()
    assert np.isnan(df["rng1"].iloc[4])


def _ranges_with_clock(bias_s, elev=(15.0, 45.0, 85.0)):
    """GPS ScintPi 3 rows whose pseudoranges are the geometric range at each elevation plus c * bias."""
    sin_el = np.sin(np.radians(np.asarray(elev)))
    geometric = np.sqrt(26_560e3**2 - 6_371e3**2 * (1 - sin_el**2)) - 6_371e3 * sin_el
    rows = [_row(0, k + 1, rng1=r + 299792458.0 * bias_s, rng2=r + 299792458.0 * bias_s + 5.0)
            for k, r in enumerate(geometric)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("bias_ms", [-22.0, -29.0, 21.0])
def test_pseudoranges_of_a_receiver_clock_off_by_tens_of_ms_are_kept(bias_ms):
    # 22 ms behind takes 6,600 km off every range: overhead GPS satellites read about 13,600 km, below the
    # 18,000 km that the old test required.
    df = _ranges_with_clock(bias_ms / 1e3)
    out = format_lvl0(df)
    assert out[["rng1", "rng2"]].notna().all().all()
    assert np.array_equal(out["rng1"].to_numpy(), df["rng1"].to_numpy())  # stored as recorded, bias included


def test_garbage_pseudoranges_are_still_dropped():
    df = pd.DataFrame([_row(0, 1, rng1=3.2e8), _row(0, 2, rng1=1.0e3), _row(0, 3, rng1=-2.0e7),
                       _row(0, 4, rng1=7.0e7, rng2=1.0e6)])
    out = format_lvl0(df)
    assert out["rng1"].isna().all()
    assert out["rng2"].isna().tolist() == [False, False, False, True]


def test_scintpi4_pseudoranges_are_unchanged():
    # ScintPi 4 (Septentrio) frames carry their own signals and a clock bias below 1 ms.
    df = _ranges_with_clock(0.0004)
    for name, value in (("snr3", 40), ("cph3", 1.1e8), ("rng3", 0.0)):
        df[name] = value
    df["rng3"] = df["rng1"] + 7.0
    df["sig_1"], df["freq_1"] = "GPS_L1CA", 1575.42
    df["sig_2"], df["freq_2"] = "GPS_L2C", 1227.60
    df["sig_3"], df["freq_3"] = "GPS_L5", 1176.45
    out = format_lvl0(df)
    for i in (1, 2, 3):
        assert np.array_equal(out[f"rng{i}"].to_numpy(), df[f"rng{i}"].to_numpy())


def _synthetic(fs, seconds=5, n_sats=4, start="2024-01-01"):
    times = pd.Timestamp(start) + pd.to_timedelta(np.arange(int(seconds * fs)) / fs, unit="s")
    return pd.DataFrame({
        "datetime": np.repeat(times, n_sats),
        "cons": 0,
        "svid": np.tile(np.arange(1, n_sats + 1), len(times)),
    })


@pytest.mark.parametrize("fs", [10, 20, 25])
def test_rate_detection(fs):
    df = _synthetic(fs)
    df = df.drop(index=df.index[::97])  # a few dropped samples do not matter
    assert detect_sampling_rate(df) == fs


def test_rate_detection_fails_loudly():
    with pytest.raises(ValueError):
        detect_sampling_rate(_synthetic(20).iloc[:0])


def test_collapsed_and_week_wrapped_epochs_get_distinct_times():
    # Last seconds of a GPS week: float32 time-of-week has 62.5 ms steps, so
    # 20 Hz epochs collapse; after the boundary time-of-week restarts at 0.
    week_end = pd.Timestamp("2024-01-21")  # Sunday 00:00, GPS week boundary
    true = week_end - pd.Timedelta(seconds=2) + pd.to_timedelta(np.arange(80) * 50, unit="ms")
    tow = (true - pd.Timestamp("2024-01-14")).total_seconds().to_numpy()
    stamp = pd.Timestamp("2024-01-14") + pd.to_timedelta(np.round(tow / 0.0625) * 0.0625 % (7 * 86400), unit="s")
    df = pd.DataFrame({"datetime": np.repeat(stamp, 3), "cons": 0, "svid": np.tile([1, 2, 3], len(stamp))})
    assert df.groupby("datetime").ngroups < 80

    fixed = fix_epochs(df, 20)

    assert fixed["epoch"].nunique() == 80
    times = fixed.groupby("epoch")["datetime"].first()
    assert times.is_unique and times.is_monotonic_increasing
    assert (times.to_numpy() == true.to_numpy()).mean() > 0.9


def _float32_stamped(tow, bias_ms, n_sats=3, ranges=False):
    """Frame stamped like a ScintPi 3 file: float32 of the time of week (s) plus the receiver clock bias.

    ``ranges`` adds GPS elevations and pseudoranges that carry the same bias (c times it) on top of the
    geometric range, with a few hundred km of satellite-dependent error (orbit, satellite clock).
    """
    week = pd.Timestamp("2024-01-14")  # Sunday 00:00, start of a GPS week
    bias_s = np.broadcast_to(np.asarray(bias_ms, dtype=float), np.shape(tow)) / 1e3
    stamp = np.float32(tow + bias_s).astype(float)
    df = pd.DataFrame({
        "datetime": np.repeat(week + pd.to_timedelta(np.round(stamp * 1e9).astype(np.int64)), n_sats),
        "cons": 0,
        "svid": np.tile(np.arange(1, n_sats + 1), len(tow)),
    })
    if ranges:
        elev = np.tile(np.linspace(25.0, 70.0, n_sats), len(tow))
        sin_el = np.sin(np.radians(elev))
        geometric = np.sqrt(26_560e3**2 - 6_371e3**2 * (1 - sin_el**2)) - 6_371e3 * sin_el
        df["elev"] = elev
        satellite_error = np.tile(np.linspace(-4e5, 3e5, n_sats), len(tow))  # m: orbit eccentricity, satellite clock
        df["rng1"] = geometric + 299792458.0 * np.repeat(bias_s, n_sats) + satellite_error
    return df, (week + pd.to_timedelta(np.round(tow * 1e9).astype(np.int64))).to_numpy()


SATURDAY_0200 = 6 * 86400 + 2 * 3600  # float32 time-of-week steps are 62.5 ms from Saturday 01:37:50


@pytest.mark.parametrize("bias_ms", [8.0, 17.0, -12.0])
def test_clock_bias_late_in_the_week_does_not_delay_epochs(bias_ms):
    # The stamp is receiver time, GPS time plus a clock bias of up to about 20 ms.
    # With 62.5 ms steps some stamps then lie more than half a period late, and
    # nearest-slot placement by row order used to push every later epoch 50 ms late.
    df, true = _float32_stamped(SATURDAY_0200 + np.arange(6000) / 20, bias_ms)
    fixed = fix_epochs(df, 20)
    assert (fixed.groupby("epoch")["datetime"].first().to_numpy() == true).all()


def test_clock_drift_and_reset_do_not_move_epochs():
    k = np.arange(12000)
    bias_ms = 6.0 + 2.0 * k / 72000 - 21.0 * (k >= 7000)  # 2 ms per hour, then the receiver resets its clock
    df, true = _float32_stamped(SATURDAY_0200 + k / 20, bias_ms)
    fixed = fix_epochs(df, 20)
    assert (fixed.groupby("epoch")["datetime"].first().to_numpy() == true).all()


def test_missing_epochs_keep_their_slots_when_placed_by_row_order():
    # One lost epoch, two more a few seconds apart, and an 18 s outage, all under a clock bias.
    k = np.setdiff1d(np.arange(12000), np.r_[2000, 5000, 5150, np.arange(8000, 8360)])
    df, true = _float32_stamped(SATURDAY_0200 + k / 20, 8.0)
    fixed = fix_epochs(df, 20)
    times = fixed.groupby("epoch")["datetime"].first()
    assert times.is_unique and times.is_monotonic_increasing
    assert (times.to_numpy() == true).all()


@pytest.mark.parametrize("bias_ms", [-22.0, -28.0, 28.0])
def test_clock_bias_beyond_half_a_period_is_taken_from_the_pseudoranges(bias_ms):
    # A bias between 18.75 and 31.25 ms puts the 62.5 ms stamps on the same lattice as a bias 50 ms
    # away, so the stamps alone choose the wrong slot for a whole file (Campina Grande, 2024-09-21,
    # receiver E). The pseudoranges carry the bias and settle it.
    k = np.arange(6000)
    df, true = _float32_stamped(SATURDAY_0200 + k / 20, bias_ms + 2.0 * k / 72000, ranges=True)
    fixed = fix_epochs(df, 20)
    assert (fixed.groupby("epoch")["datetime"].first().to_numpy() == true).all()


def test_forward_clock_reset_near_half_a_period_is_not_a_missing_epoch():
    # A clock drifting from -16 to -26 ms and reset by +24 ms (Campina Grande, receiver E, 2025-02-15 and
    # 2024-03-09): the stamp offsets jump by half a period, which the stamps alone read as a lost epoch.
    k = np.arange(12000)
    bias_ms = -16.0 - 10.0 * k / 7000 + 24.0 * (k >= 7000)
    df, true = _float32_stamped(SATURDAY_0200 + k / 20, bias_ms, ranges=True)
    fixed = fix_epochs(df, 20)
    assert (fixed.groupby("epoch")["datetime"].first().to_numpy() == true).all()


def test_without_pseudoranges_the_first_slot_assumes_a_small_bias(caplog):
    df, true = _float32_stamped(SATURDAY_0200 + np.arange(6000) / 20, 8.0)
    fixed = fix_epochs(df, 20)
    assert (fixed.groupby("epoch")["datetime"].first().to_numpy() == true).all()
    assert "without GPS pseudoranges" in caplog.text


def test_outages_a_few_epochs_apart_are_skipped_at_face_value():
    # Two outages of 171 and 63 epochs with 4 epochs between them (Campina Grande, 2023-01-28, receiver W):
    # one window of medians spans both, so without the face-value step both were skipped at the first one.
    k = np.setdiff1d(np.arange(12000), np.r_[np.arange(3000, 3171), np.arange(3175, 3238)])
    df, true = _float32_stamped(SATURDAY_0200 + k / 20, 8.0, ranges=True)
    fixed = fix_epochs(df, 20)
    times = fixed.groupby("epoch")["datetime"].first()
    assert times.is_unique and times.is_monotonic_increasing
    assert (times.to_numpy() == true).all()


def test_ranges_are_tested_with_the_clock_from_fix_epochs():
    # The clock from the pseudoranges (fix_epochs) is taken off before the geometric-range test: a receiver
    # 22 ms behind keeps every range, while a range that is implausible for that clock is dropped.
    k = np.arange(1200)
    df, _ = _float32_stamped(SATURDAY_0200 + k / 20, -22.0, ranges=True)
    df = df.assign(snr1=40, snr2=40, cph1=1e8, cph2=8e7, rng2=df["rng1"] + 5.0)
    df.loc[df["svid"] == 2, "rng2"] = 8.0e6  # with a -22 ms clock: a geometric range of 14,600 km, below any satellite
    out = format_lvl0(fix_epochs(df, 20))
    assert np.allclose(out["clock_bias"], -0.022, atol=0.003)
    assert out["rng1"].notna().all()
    assert out.loc[out["svid"] != 2, "rng2"].notna().all() and out.loc[out["svid"] == 2, "rng2"].isna().all()
    assert np.array_equal(out["rng1"].to_numpy(), df["rng1"].to_numpy())


def test_untrusted_reconstruction_keeps_raw_times(caplog):
    df = _synthetic(20, seconds=2)
    df.loc[df.index[-4:], "datetime"] -= pd.Timedelta(hours=1)  # time runs backwards
    fixed = fix_epochs(df, 20)
    assert fixed["datetime"].equals(df["datetime"])
    assert "keeping raw timestamps" in caplog.text
