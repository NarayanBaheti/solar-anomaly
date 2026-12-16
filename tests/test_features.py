"""Unit tests for trailing-only engineered features and missing-data gap rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features import (
    compute_texp_1e3k,
    engineer_features,
    trailing_rolling_median_mad,
)


def _make_hourly_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "time_utc": pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC"),
            "V": 400.0 + rng.normal(0, 15, n),
            "Np": 5.0 + rng.uniform(0, 2, n),
            "Tp": 60000.0 + rng.uniform(0, 10000, n),
            "B": 6.0 + rng.uniform(0, 1.5, n),
            "Bz": rng.normal(-1.0, 2.0, n),
        }
    )


def test_short_gap_interp_vs_long_gap_no_diff() -> None:
    cfg = load_config()
    df = _make_hourly_frame(25)
    df["V"] = np.arange(25, dtype="float64") * 10.0 + 300.0
    df["B"] = 5.0

    # Create a 2-hour interior gap at indices 5, 6
    df.loc[[5, 6], "V"] = np.nan
    # Create a 3-hour interior gap at indices 12, 13, 14
    df.loc[[12, 13, 14], "V"] = np.nan

    feat = engineer_features(df, cfg)

    # Primary V stays NaN in both gaps
    assert pd.isna(feat.loc[5, "V"])
    assert pd.isna(feat.loc[6, "V"])
    assert pd.isna(feat.loc[12, "V"])

    # is_interp is True only for the 1-2 h gap, False for the >=3 h gap
    assert bool(feat.loc[5, "is_interp"]) is True
    assert bool(feat.loc[6, "is_interp"]) is True
    assert bool(feat.loc[12, "is_interp"]) is False
    assert bool(feat.loc[13, "is_interp"]) is False
    assert bool(feat.loc[14, "is_interp"]) is False

    # Delta dV is bridged smoothly across 2 h gap, but NaN inside & right after 3 h gap
    assert feat.loc[5, "dV"] == pytest.approx(10.0)
    assert feat.loc[6, "dV"] == pytest.approx(10.0)
    assert feat.loc[7, "dV"] == pytest.approx(10.0)
    assert pd.isna(feat.loc[12, "dV"])
    assert pd.isna(feat.loc[14, "dV"])
    assert pd.isna(feat.loc[15, "dV"])


def test_trailing_windows_have_zero_lookahead() -> None:
    cfg = load_config()
    cfg["features"]["rolling_baseline_hours"] = 10
    cfg["features"]["rolling_baseline_min_coverage"] = 0.7

    df1 = _make_hourly_frame(30)
    df2 = df1.copy()
    # Perturb everything strictly after index 19
    df2.loc[20:, "V"] += 500.0
    df2.loc[20:, "B"] += 50.0
    df2.loc[20:, "Bz"] -= 40.0

    f1 = engineer_features(df1, cfg)
    f2 = engineer_features(df2, cfg)

    check_cols = [
        "dV",
        "std6_B",
        "std6_Bz",
        "V_roll27d_med",
        "V_roll27d_mad",
        "Bz_roll27d_med",
        "Bz_south_hours",
    ]
    for col in check_cols:
        pd.testing.assert_series_equal(
            f1.loc[:19, col],
            f2.loc[:19, col],
            check_names=False,
        )


def test_trailing_rolling_median_mad_matches_reference() -> None:
    vals = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0, 100.0, 4.0, 6.0])
    med, mad = trailing_rolling_median_mad(vals, window=5, min_periods=4, chunk_size=3)

    assert pd.isna(med.iloc[2])
    assert med.iloc[4] == pytest.approx(2.5)
    assert mad.iloc[4] == pytest.approx(1.4826 * 1.0)
    assert med.iloc[7] == pytest.approx(5.5)
    assert mad.iloc[7] == pytest.approx(1.4826 * 1.0)


def test_physical_engineered_quantities() -> None:
    cfg = load_config()
    df = pd.DataFrame(
        {
            "time_utc": pd.date_range("2020-01-01", periods=5, freq="1h", tz="UTC"),
            "V": [400.0, 500.0, 600.0, 400.0, 400.0],
            "Np": [5.0, 5.0, 5.0, 5.0, 5.0],
            "Tp": [53290.0, 113000.0, 164000.0, 53290.0, 53290.0],
            "B": [10.0, 10.0, 10.0, 10.0, 10.0],
            "Bz": [-6.0, -7.0, -4.0, -8.0, np.nan],
        }
    )
    feat = engineer_features(df, cfg)

    assert feat.loc[0, "Pdyn"] == pytest.approx(1.6)
    assert compute_texp_1e3k(np.array([400.0]))[0] == pytest.approx(53.29)
    assert feat.loc[0, "Tp_Texp"] == pytest.approx(1.0)
    assert feat.loc[1, "Tp_Texp"] == pytest.approx(1.0)
    assert feat.loc[0, "Ey"] == pytest.approx(2.4)
    assert list(feat["Bz_south_hours"]) == [1, 2, 0, 1, 0]
