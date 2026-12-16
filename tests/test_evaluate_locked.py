"""Unit tests for frozen config loading and leak-free test evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import load_frozen_config, score_all_splits_from_frozen


def test_frozen_config_values() -> None:
    fcfg = load_frozen_config()
    pm = fcfg["primary_model"]
    assert pm["name"] == "Global Robust Z"
    assert pm["operating_point"]["s_high"] == pytest.approx(0.9632)
    assert pm["operating_point"]["s_low"] == pytest.approx(0.90)
    assert pm["operating_point"]["merge_gap_hours"] == 6
    assert pm["operating_point"]["min_duration_hours"] == 3


def test_frozen_scoring_is_invariant_to_test_perturbations() -> None:
    fcfg = load_frozen_config()
    rng = np.random.default_rng(99)
    n = 150
    df1 = pd.DataFrame(
        {
            "time_utc": pd.date_range("2019-12-28", periods=n, freq="1h", tz="UTC"),
            "split": pd.Categorical(
                ["fit"] * 80 + ["tune"] * 40 + ["test"] * 30,
                categories=["fit", "tune", "test"],
                ordered=True,
            ),
            "V": 400.0 + rng.normal(0, 20, n),
            "Np": 5.0 + rng.uniform(0, 2, n),
            "Tp": 60000.0 + rng.uniform(0, 10000, n),
            "B": 5.5 + rng.uniform(0, 1.5, n),
            "Bz": rng.normal(0, 2, n),
            "std6_Bz": np.abs(rng.normal(1.2, 0.3, n)),
            "dV": rng.normal(0, 10, n),
        }
    )
    df1["log_Np"] = np.log10(df1["Np"])
    df1["log_Tp"] = np.log10(df1["Tp"])
    df1["log_Tp_Texp"] = rng.normal(0, 0.1, n)
    df1["log_B"] = np.log10(df1["B"])
    df1["log_Pdyn"] = rng.normal(0.2, 0.1, n)
    for c in ["V", "log_Np", "log_Tp_Texp", "log_B", "Bz"]:
        df1[f"{c}_roll27d_med"] = df1[c].median()
        df1[f"{c}_roll27d_mad"] = 1.0

    df2 = df1.copy()
    # Extreme perturbation strictly in test split
    df2.loc[120:, "V"] = 1800.0
    df2.loc[120:, "B"] = 70.0
    df2.loc[120:, "Bz"] = -55.0
    df2.loc[120:, "log_B"] = np.log10(70.0)

    s1 = score_all_splits_from_frozen(df1, fcfg)
    s2 = score_all_splits_from_frozen(df2, fcfg)

    # Fit & tune scores must be bit-for-bit identical regardless of test data
    for col in ["s_global_rz", "s_MCD_5f_sf085", "s_IF_8f_ms256", "s_LOF_8f_k50", "s_Ens_GlobalZ_MCD"]:
        pd.testing.assert_series_equal(s1.loc[:119, col], s2.loc[:119, col], check_names=False)
