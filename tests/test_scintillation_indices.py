import numpy as np
import pandas as pd

from scintkit.amplitude import compute_s4, compute_s4_corrected, compute_tau
from scintkit.phase import process_phases
from scintkit.products import compute_products

FS = 20


def _time_ns(seconds):
    return np.rint(seconds * 1e9).astype(np.int64)


def _snr_db(intensity):
    return pd.Series(10 * np.log10(intensity))


def test_s4_is_the_normalized_standard_deviation_of_linear_intensity():
    # A sine of relative amplitude a has a standard deviation of a / sqrt(2).
    t = np.arange(60 * FS) / FS
    intensity = 1e4 * (1 + 0.6 * np.sin(2 * np.pi * 0.5 * t))
    assert np.isclose(compute_s4(_snr_db(intensity)), 0.6 / np.sqrt(2))


def test_corrected_s4_removes_the_noise_expected_at_the_mean_cn0():
    t = np.arange(60 * FS) / FS
    snr = _snr_db(1e4 * (1 + 0.6 * np.sin(2 * np.pi * 0.5 * t)))
    noise_variance = 100 / 1e4 * (1 + 500 / (19 * 1e4))
    assert np.isclose(compute_s4_corrected(snr), np.sqrt(0.6**2 / 2 - noise_variance))
    assert compute_s4_corrected(pd.Series(np.full(1200, 40.0))) == 0


def test_missing_samples_are_left_out_of_s4():
    snr = pd.Series([40.0, 43.0, np.nan, 40.0, 43.0])
    assert compute_s4(snr) == compute_s4(snr.dropna())
    assert np.isnan(compute_s4(pd.Series([np.nan, np.nan])))


def test_tau_is_the_lag_where_the_autocorrelation_drops_below_half():
    # The autocorrelation of a 5 s cosine is cos(2 pi lag / 5) apart from the finite minute; 0.5 is at 5/6 s.
    t = np.arange(60 * FS) / FS
    tau = compute_tau(_snr_db(1e4 * (1 + 0.2 * np.cos(2 * np.pi * t / 5))), _time_ns(t), FS)
    assert abs(tau - 5 / 6) <= 1 / FS
    assert np.isnan(compute_tau(np.full(1200, 40.0), _time_ns(t), FS))


def test_tau_is_not_shortened_by_missing_samples():
    t = np.arange(60 * FS) / FS
    snr = _snr_db(1e4 * (1 + 0.2 * np.cos(2 * np.pi * t / 5)))
    received = t % 7 > 1  # one second missing in every seven
    tau = compute_tau(snr[received], _time_ns(t[received]), FS)
    assert abs(tau - 5 / 6) <= 1 / FS
    blanked = compute_tau(snr.where(received), _time_ns(t), FS)
    assert blanked == tau


def _phase_frame(minutes=10, n_satellites=7):
    """Satellites at 40 degrees with a Doppler ramp, a shared receiver clock, and 0.3 rad at 1 Hz on G01."""
    n = minutes * 60 * FS
    t = np.arange(n) / FS
    clock_cycles = 0.5 * np.sin(2 * np.pi * 0.3 * t)  # at L1
    satellites = []
    for svid in range(1, n_satellites + 1):
        fluctuation_rad = 0.3 * np.sin(2 * np.pi * t) if svid == 1 else 0.0
        cph1 = 1e8 + 700.0 * svid * t + clock_cycles + fluctuation_rad / (2 * np.pi)
        satellites.append(pd.DataFrame({
            "datetime": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) * 50, unit="ms"),
            "epoch": np.arange(n), "prn": f"G{svid:02d}", "elev": 40.0,
            "cph1": cph1, "cph2": cph1 * 1227.60 / 1575.42, "freq_1": 1575.42, "freq_2": 1227.60,
        }))
    return pd.concat(satellites, ignore_index=True)


def test_detrended_phase_keeps_a_1_hz_fluctuation_and_removes_the_clock():
    df = process_phases(_phase_frame(), FS)
    settled = ~df["edgegap_mask_cph1"]
    sigma_phi = df[settled].groupby("prn")["detrended_noclk_cph1"].std(ddof=0)
    assert abs(sigma_phi["G01"] - 0.3 / np.sqrt(2)) < 0.01
    assert sigma_phi.drop("G01").max() < 0.01


def test_one_cycle_slip_does_not_change_the_detrended_phase():
    clean = _phase_frame()
    slipped = clean.copy()
    late = (slipped["prn"] == "G02") & (slipped["epoch"] >= 6000)
    slipped.loc[late, "cph1"] += 25.0
    a = process_phases(clean, FS)
    b = process_phases(slipped, FS)
    assert b.loc[b["prn"] == "G02", "cycleslips_cph1"].sum() == 1
    settled = ~a["edgegap_mask_cph1"]
    difference = (a["detrended_noclk_cph1"] - b["detrended_noclk_cph1"])[settled]
    assert difference.abs().max() < 0.05


def test_a_phase_with_too_many_slips_is_flagged():
    df = _phase_frame()
    rng = np.random.default_rng(0)
    rows = df.index[df["prn"] == "G04"]
    slipping = rng.choice(rows, len(rows) // 6, replace=False)
    df.loc[slipping, "cph1"] += rng.integers(1, 50, len(slipping))
    out = process_phases(df, FS)
    flagged = out.groupby("prn")["edgegap_mask_cph1"].mean()
    assert flagged["G04"] == 1 and flagged["G03"] < 1


def test_a_short_outage_is_masked_like_a_missing_sample():
    df = _phase_frame()
    outage = (df["prn"] == "G03") & df["epoch"].between(6000, 6019)  # 1 s at minute 5
    absent = process_phases(df[~outage].reset_index(drop=True), FS)
    near = (absent["prn"] == "G03") & absent["epoch"].between(6000 - 180 * FS, 6019 + 180 * FS)
    assert absent.loc[near, "edgegap_mask_cph1"].all()
    others = absent["epoch"].between(4000, 8000) & absent["prn"].ne("G03")
    assert not absent.loc[others, "edgegap_mask_cph1"].any()


def test_float32_time_stamps_off_the_grid_are_not_gaps():
    df = _phase_frame()
    ns = df["datetime"].astype("int64")
    df["datetime"] = pd.to_datetime((ns / 62_500_000).round().astype("int64") * 62_500_000)
    out = process_phases(df, FS)
    assert not out.loc[out["epoch"].between(4000, 8000), "edgegap_mask_cph1"].any()


def test_a_receiver_that_drops_one_sample_per_second_is_processed_at_its_true_rate():
    n = 10 * 60 * 50
    t = np.arange(n) / 50
    satellites = [pd.DataFrame({
        "datetime": pd.Timestamp("2026-01-07") + pd.to_timedelta(np.arange(n) * 20, unit="ms"),
        "cons": 0, "svid": svid, "elev": 40.0, "azim": 10.0, "snr1": 45.0, "snr2": 42.0,
        "cph1": 1e8 + 700.0 * svid * t + (0.05 * np.sin(2 * np.pi * 0.12 * t) if svid == 1 else 0),
        "cph2": 8e7 + 545.45 * svid * t, "rng1": 2.2e7, "rng2": 2.2e7 + 5,
    }) for svid in range(1, 8)]
    full = pd.concat(satellites).sort_values(["datetime", "svid"], kind="stable").reset_index(drop=True)
    dropped = full[(np.arange(len(full)) // 7) % 50 != 17].reset_index(drop=True)

    _, minute_full, _ = compute_products(full)
    _, minute, fs = compute_products(dropped)

    assert fs == 50
    settled = minute["sigma_phi_quality_flag_1"].eq(0)
    assert settled.sum() == 2 * 7  # minutes 4 and 5, more than 180 s from both ends
    assert minute.loc[settled, "n_s4_1"].eq(49 * 60).all()
    np.testing.assert_allclose(minute.loc[settled, "sigma_phi_1"], minute_full.loc[settled, "sigma_phi_1"], rtol=2e-3)
