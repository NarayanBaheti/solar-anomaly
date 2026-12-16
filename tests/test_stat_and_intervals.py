"""Unit tests for interval consolidation, statistical detectors, and leakage guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.intervals import consolidate_intervals
from src.preprocess import compute_intense_storm_missingness
from src.stat_detect import (
    bootstrap_icme_recall,
    calibrate_threshold_for_interval_pct,
    compute_cusum_bidirectional,
    empirical_percentile_normalize,
    fit_and_score_statistical,
    random_shift_icme_recall,
)


def test_interval_hysteresis_merge_and_gap_break() -> None:
    t = pd.date_range("2020-01-01", periods=35, freq="1h", tz="UTC")
    # Interval A: idx 2..4 (3h, peak at 3), 4h low gap at 5..8, Interval B: idx 9..11 -> merges into 2..11
    # Then 4h NaN data gap at 12..15 -> must NOT merge with Interval C at 16..18 (even though total gap is 4h <= 6h)
    # Short 1h spike at idx 27 (gap = 8h > 6h) -> kept ONLY if short_exception_mask is True
    scores = np.zeros(35, dtype="float64")
    scores[2:5] = [0.91, 0.98, 0.91]
    scores[9:12] = [0.92, 0.97, 0.91]
    scores[12:16] = np.nan
    scores[16:19] = [0.91, 0.99, 0.92]
    scores[27] = 0.9995

    exc = pd.Series(scores >= 0.999)
    spans = consolidate_intervals(
        pd.Series(t),
        pd.Series(scores),
        high_threshold=0.95,
        low_threshold=0.90,
        merge_gap_hours=6,
        min_duration_hours=3,
        max_data_gap_hours=3,
        short_exception_mask=exc,
    )

    assert len(spans) == 3
    # Merged span 2..11 (10h), right-adjacent to 4h NaN gap -> edge_censored=True
    assert spans[0]["start_idx"] == 2
    assert spans[0]["end_idx"] == 11
    assert spans[0]["duration_h"] == 10
    assert spans[0]["edge_censored"] is True

    # Span 16..18 left-adjacent to 4h NaN gap -> edge_censored=True
    assert spans[1]["start_idx"] == 16
    assert spans[1]["end_idx"] == 18
    assert spans[1]["edge_censored"] is True

    # Short 1h exception kept
    assert spans[2]["start_idx"] == 27
    assert spans[2]["duration_h"] == 1
    assert spans[2]["short_exception"] is True


def test_cusum_reset_on_long_gap_and_cap() -> None:
    z = pd.Series([3.0, 3.0, 4.0, np.nan, np.nan, np.nan, 0.0, 20.0, 20.0])
    # With h=8.0, idx 2 reaches 2.5 + 2.5 + 3.5 = 8.5 (> 8.0), records 8.5 then resets to 0
    s_pos, s_neg = compute_cusum_bidirectional(z, k=0.5, h=8.0, cap=10.0, reset_gap_hours=3)
    assert s_pos[2] == pytest.approx(8.5)
    assert pd.isna(s_pos[3])
    # After 3h NaN gap, state is 0 -> at idx 6 (z=0) S+ = 0; at idx 7 S+ = 10.0 (capped)
    assert s_pos[6] == pytest.approx(0.0)
    assert s_pos[7] == pytest.approx(10.0)
    assert s_pos[8] == pytest.approx(10.0)


def test_stat_leakage_guard_and_fit_isolation() -> None:
    cfg = load_config()
    n = 40
    df = pd.DataFrame(
        {
            "time_utc": pd.date_range("2019-12-30", periods=n, freq="1h", tz="UTC"),
            "split": pd.Categorical(["fit"] * 20 + ["tune"] * 20, categories=["fit", "tune", "test"], ordered=True),
            "V": [400.0] * 20 + [1200.0] * 20,
            "log_Np": [0.7] * n,
            "log_Tp_Texp": [0.0] * n,
            "log_B": [0.8] * n,
            "Bz": [0.0] * n,
            "B": [6.3] * n,
            "V_roll27d_med": [400.0] * n,
            "V_roll27d_mad": [20.0] * n,
            "log_Np_roll27d_med": [0.7] * n,
            "log_Np_roll27d_mad": [0.1] * n,
            "log_Tp_Texp_roll27d_med": [0.0] * n,
            "log_Tp_Texp_roll27d_mad": [0.1] * n,
            "log_B_roll27d_med": [0.8] * n,
            "log_B_roll27d_mad": [0.1] * n,
            "Bz_roll27d_med": [0.0] * n,
            "Bz_roll27d_mad": [1.5] * n,
        }
    )
    # Adding small jitter in fit so MAD > 0
    df.loc[:19, "V"] = 400.0 + np.linspace(-10.0, 10.0, 20)

    scored, params = fit_and_score_statistical(df, cfg)
    # Fit median must ignore tune=1200 values
    assert params["variables"]["V"]["fit_median"] == pytest.approx(400.0)
    assert scored.loc[25, "s_global_rz"] == pytest.approx(1.0)

    # Leakage guard must raise if test rows are passed
    df_bad = df.copy()
    df_bad.loc[39, "split"] = "test"
    with pytest.raises(AssertionError, match="Leakage guard"):
        fit_and_score_statistical(df_bad, cfg)


def test_empirical_percentile_normalize_and_storm_missingness() -> None:
    fit_s = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    target = np.array([1.0, 3.0, 10.0, np.nan])
    norm = empirical_percentile_normalize(fit_s, target)
    assert norm[0] == pytest.approx(0.25)
    assert norm[1] == pytest.approx(0.75)
    assert norm[2] == pytest.approx(1.0)
    assert pd.isna(norm[3])

    t = pd.date_range("2015-03-16", periods=60, freq="1h", tz="UTC")
    storm_df = pd.DataFrame(
        {
            "time_utc": t,
            "split": ["fit"] * 60,
            "Dst": [-20.0] * 29 + [-120.0, -150.0, -110.0] + [-40.0] * 28,
            "V": [400.0] * 60,
            "Np": [5.0] * 60,
            "Tp": [50000.0] * 60,
            "B": [10.0] * 60,
            "Bz": [-5.0] * 60,
        }
    )
    storm_df.loc[20:24, "V"] = np.nan  # 5 missing hours inside [-24h, +24h] of idx 30 (49h window)
    res = compute_intense_storm_missingness(storm_df)
    assert len(res) == 1
    assert res.loc[0, "min_dst_nt"] == pytest.approx(-150.0)
    assert res.loc[0, "V_miss_pct"] == pytest.approx(round(100.0 * 5 / 49, 2))


def test_matched_calibration_bootstrap_and_random_shift() -> None:
    n = 200
    t = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(123)
    scores = rng.uniform(0.0, 0.99, n)
    scores[50:60] = 0.995
    df = pd.DataFrame(
        {
            "time_utc": t,
            "split": ["tune"] * n,
            "s_test": scores,
            "V": [400.0] * n,
            "Np": [5.0] * n,
            "Tp": [50000.0] * n,
            "B": [5.0] * n,
            "Bz": [0.0] * n,
            "Pdyn": [1.5] * n,
            "Tp_Texp": [1.0] * n,
            "Dst": [-10.0] * n,
        }
    )

    hi, lo, iv, ach_pct, matched_ok = calibrate_threshold_for_interval_pct(
        df, score_col="s_test", target_pct=5.0, base_low_pct=0.90, merge_gap_hours=6, min_duration_hours=3
    )
    assert matched_ok is True
    assert abs(ach_pct - 5.0) <= 1.0
    assert lo <= hi

    icme = pd.DataFrame(
        {
            "event_start": [t[52], t[150]],
            "event_end": [t[58], t[160]],
        }
    )
    boot = bootstrap_icme_recall(iv, icme, n_boot=500, seed=42, tolerance_hours=6)
    assert 0.0 <= boot["ci_low"] <= boot["recall"] <= boot["ci_high"] <= 1.0

    rand = random_shift_icme_recall(
        iv,
        icme,
        window_start=t[0],
        window_end_exclusive=t[-1] + pd.Timedelta(hours=1),
        n_repeats=200,
        seed=42,
        tolerance_hours=6,
    )
    assert 0.0 <= rand["rand_p05"] <= rand["rand_mean"] <= rand["rand_p95"] <= 1.0
    assert 0.0 < rand["p_value"] <= 1.0
