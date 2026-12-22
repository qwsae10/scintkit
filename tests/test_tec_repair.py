import numpy as np
import pandas as pd

from scintkit.phase import _rolling_median, repair_discontinuities_pos
from scintkit.tec import add_tec_columns, pseudorange_tec


def test_repair_discontinuities_anchors_at_first_finite_value():
    values = pd.Series([np.nan, 10.0, 11.0, 12.0])

    repaired, _, _ = repair_discontinuities_pos(values, fs=1, threshold=2)

    assert np.isnan(repaired.iloc[0])
    np.testing.assert_allclose(repaired.iloc[1:], [10.0, 11.0, 12.0])


def test_repair_discontinuities_preserves_valid_blocks_after_gaps():
    values = pd.Series([1.0, 2.0, np.nan, 10.0, np.nan, 20.0, 21.0])

    repaired, _, _ = repair_discontinuities_pos(values, fs=1)

    assert repaired.notna().equals(values.notna())


def test_carrier_tec_survives_missing_first_phase_pair():
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=4, freq="s"),
            "prn": ["G15"] * 4,
            "cph1": [1.0, 2.0, 3.0, 4.0],
            "cph2": [np.nan, 1.5, 2.5, 3.5],
            "rng1": [20_000_000.0] * 4,
            "rng2": [20_000_010.0] * 4,
            "freq_1": [1575.42] * 4,
            "freq_2": [1227.60] * 4,
        }
    )

    result = add_tec_columns(frame, pair="12", fs=1)

    assert np.isnan(result["tec_cph12"].iloc[0])
    assert result["tec_cph12"].iloc[1:].notna().all()


def test_zero_pseudorange_is_treated_as_missing():
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=3, freq="s"),
            "prn": ["C21"] * 3,
            "cph1": [1.0, 2.0, 3.0],
            "cph2": [1.0, 2.0, 3.0],
            "rng1": [20_000_000.0] * 3,
            "rng2": [0.0] * 3,
            "freq_1": [1561.098] * 3,
            "freq_2": [1207.14] * 3,
        }
    )

    result = add_tec_columns(frame, pair="12", fs=1)

    assert result["tec_rng12"].isna().all()
    assert result["tec_cph12"].isna().all()


def test_carrier_tec_median_is_leveled_to_pseudorange_by_time_segment():
    first_segment = pd.date_range("2024-01-01 00:00:00", periods=3, freq="s")
    second_segment = pd.date_range("2024-01-01 00:10:00", periods=3, freq="s")
    frame = pd.DataFrame(
        {
            "datetime": first_segment.append(second_segment),
            "prn": ["G15"] * 6,
            "cph1": [1_000.0] * 3 + [2_000.0] * 3,
            "cph2": [900.0] * 3 + [1_800.0] * 3,
            "rng1": [20_000_000.0] * 6,
            "rng2": [20_000_010.0] * 3 + [20_000_100.0] * 3,
            "freq_1": [1575.42] * 6,
            "freq_2": [1227.60] * 6,
        }
    )

    result = add_tec_columns(frame, pair="12", fs=1, max_gap="5min")
    segment = result["datetime"].diff().gt(pd.Timedelta("5min")).cumsum()

    for _, values in result.groupby(segment):
        assert np.isclose(
            values["tec_cph12"].median(),
            values["tec_rng12"].median(),
        )


def test_carrier_data_outage_over_five_minutes_starts_new_segment():
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range(
                "2024-01-01 00:00:00", periods=10, freq="min"
            ),
            "prn": ["G15"] * 10,
            "cph1": [1_000.0, 1_000.0] + [np.nan] * 6 + [2_000.0, 2_000.0],
            "cph2": [900.0, 900.0] + [np.nan] * 6 + [1_800.0, 1_800.0],
            "rng1": [20_000_000.0] * 10,
            "rng2": [20_000_010.0] * 8 + [20_000_100.0] * 2,
            "freq_1": [1575.42] * 10,
            "freq_2": [1227.60] * 10,
        }
    )

    result = add_tec_columns(frame, pair="12", fs=1, max_gap="5min")

    for rows in ([0, 1], [8, 9]):
        assert np.isclose(
            result.loc[rows, "tec_cph12"].median(),
            result.loc[rows, "tec_rng12"].median(),
        )


def _noisy_tec_frame(fs=10, minutes=20, noise_m=0.0):
    """G15 with 30 TECU of slant TEC, a smooth carrier and pseudorange noise on channel 2 (1 m is 9.5 TECU)."""
    rng = np.random.default_rng(0)
    n = minutes * 60 * fs
    f1, f2 = 1575.42e6, 1227.60e6
    delay1_m, delay2_m = (40.3 * 30e16 / f**2 for f in (f1, f2))
    # Rises are sharp and falls are slow, so removing only the large steps leaves a drift.
    noise2 = noise_m * (np.convolve(rng.exponential(size=n), [1, 0.7, 0.4], "same") - 2.1)
    return pd.DataFrame({
        "datetime": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) / fs, unit="s"),
        "prn": "G15",
        "cph1": (2.2e7 - delay1_m) * f1 / 299792458, "cph2": (2.2e7 - delay2_m) * f2 / 299792458,
        "rng1": np.full(n, 2.2e7 + delay1_m), "rng2": 2.2e7 + delay2_m + noise2,
        "freq_1": 1575.42, "freq_2": 1227.60,
    })


def test_pseudorange_noise_above_the_slip_threshold_does_not_shift_the_tec():
    # About 10% of the pseudorange steps exceed 1 TECU here.
    frame = _noisy_tec_frame(noise_m=0.05)
    result = add_tec_columns(frame, pair="12", fs=10)
    steps = result["tec_rng12"].diff().abs()
    assert 0.02 < steps.gt(1).mean() < 0.2
    assert np.abs(result["tec_cph12"] - 30).max() < 0.5
    expected = pseudorange_tec(frame["rng1"], frame["rng2"], 1575.42e6, 1227.60e6)
    np.testing.assert_allclose(result["tec_rng12"], expected)


def test_carrier_jump_across_missing_samples_is_removed():
    # The same jump must be removed whether the missing samples are NaN rows or absent rows.
    frame = _noisy_tec_frame()
    after = np.arange(len(frame)) >= 6000
    frame.loc[after, "cph1"] += 500.0
    missing = np.arange(5990, 6000)
    absent = add_tec_columns(frame.drop(index=missing), pair="12", fs=10)
    frame.loc[missing, ["cph1", "cph2"]] = np.nan
    nan_rows = add_tec_columns(frame, pair="12", fs=10)
    assert np.abs(absent["tec_cph12"] - 30).max() < 0.01
    assert nan_rows.loc[missing, "tec_cph12"].isna().all()
    assert np.abs(nan_rows["tec_cph12"].dropna() - 30).max() < 0.01


def test_rolling_median_equals_pandas():
    series = pd.Series(np.random.default_rng(0).normal(size=1000).round(1)).diff()
    expected = series.rolling(100, center=True, min_periods=10).median()
    pd.testing.assert_series_equal(_rolling_median(series, 100), expected, check_exact=True)
