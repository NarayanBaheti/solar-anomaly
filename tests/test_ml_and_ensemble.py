"""Unit tests for Phase 3 ML detectors, ensembles, paired bootstrap, and selection rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.ensemble import (
    _intervals_to_hour_mask,
    compute_onset_offsets,
    compute_storm_recall,
    extract_dst_storms,
    paired_bootstrap_diff,
    select_winner_by_rule,
)
from src.ml_detect import _fit_score_single_model, fit_and_score_ml_suite


def test_ml_leakage_guard_and_nan_preservation() -> None:
    cfg = load_config()
    rng = np.random.default_rng(11)
    n = 120
    df = pd.DataFrame(
        {
            "time_utc": pd.date_range("2019-12-25", periods=n, freq="1h", tz="UTC"),
            "split": pd.Categorical(["fit"] * 80 + ["tune"] * 40, categories=["fit", "tune", "test"], ordered=True),
            "V": 400.0 + rng.normal(0, 20, n),
            "log_Np": 0.7 + rng.normal(0, 0.1, n),
            "log_Tp": 4.8 + rng.normal(0, 0.1, n),
            "log_Tp_Texp": 0.0 + rng.normal(0, 0.1, n),
            "log_B": 0.7 + rng.normal(0, 0.1, n),
            "Bz": rng.normal(0, 2, n),
            "std6_Bz": np.abs(rng.normal(1.5, 0.4, n)),
            "log_Pdyn": 0.2 + rng.normal(0, 0.1, n),
            "dV": rng.normal(0, 10, n),
        }
    )
    # Add missing value on one row -> ML raw score must be NaN (never imputed)
    df.loc[95, "V"] = np.nan

    for kind, params in [
        ("iforest", {"n_estimators": 20, "max_samples": 32}),
        ("lof", {"n_neighbors": 10}),
        ("mcd", {"support_fraction": 0.85}),
    ]:
        scores, elapsed = _fit_score_single_model(
            df[cfg["features"]["model_features_8"]],
            df["split"] == "fit",
            kind,
            params,
            seed=42,
        )
        assert elapsed >= 0.0
        assert pd.isna(scores[95])
        assert np.all(np.isfinite(scores[:80]))

    # Leakage guard check
    df_bad = df.copy()
    df_bad.loc[119, "split"] = "test"
    with pytest.raises(AssertionError, match="Leakage guard"):
        fit_and_score_ml_suite(df_bad, cfg)


def test_paired_bootstrap_storm_recall_and_onset_offset() -> None:
    hits_m = np.array([1, 1, 0, 1, 1, 0], dtype=bool)
    hits_r = np.array([1, 0, 0, 1, 0, 0], dtype=bool)
    p = paired_bootstrap_diff(hits_m, hits_r, n_boot=500, seed=42)
    assert p["diff"] == pytest.approx(2 / 6)
    assert p["only_model"] == 2
    assert p["only_ref"] == 0
    assert p["both_hit"] == 2

    t = pd.date_range("2021-05-10", periods=60, freq="1h", tz="UTC")
    df = pd.DataFrame({"time_utc": t, "Dst": [-10.0] * 30 + [-55.0, -70.0, -52.0] + [-20.0] * 27})
    storms = extract_dst_storms(df, dst_threshold=-50.0, episode_gap_hours=48)
    assert len(storms) == 1
    assert storms.loc[0, "min_dst"] == pytest.approx(-70.0)

    # Interval overlapping [t_min - 24h, t_min] -> hit
    iv = pd.DataFrame({"start": [t[20]], "end": [t[25]]})
    rec, sh, st = compute_storm_recall(iv, storms, preceding_hours=24)
    assert (sh, st) == (1, 1)
    assert rec == pytest.approx(1.0)

    # Onset offset = interval start (t[20]) - event_start (t[22]) = -2.0 h
    icme = pd.DataFrame({"event_start": [t[22]], "event_end": [t[30]]})
    onset = compute_onset_offsets(iv, icme, tolerance_hours=6)
    assert onset["n_matched"] == 1
    assert onset["median_h"] == pytest.approx(-2.0)

    # Interval mask conversion with tz-aware Series and ISO strings
    iv_str = pd.DataFrame({"start": [t[2].isoformat()], "end": [t[5].isoformat()]})
    mask = _intervals_to_hour_mask(iv_str, pd.Series(t))
    assert int(mask.sum()) == 3
    assert bool(mask[2]) is True and bool(mask[5]) is False


def test_selection_rule_prefers_simpler_within_2_events() -> None:
    cand = pd.DataFrame(
        [
            {"name": "ComplexEns", "matched_ok": True, "icme_hits": 29, "complexity_rank": 6.5, "storm_recall": 0.90, "runtime_sec": 30.0},
            {"name": "GlobalRobustZ", "matched_ok": True, "icme_hits": 27, "complexity_rank": 2.0, "storm_recall": 0.85, "runtime_sec": 0.05},
            {"name": "WeakBaseline", "matched_ok": True, "icme_hits": 19, "complexity_rank": 1.0, "storm_recall": 0.60, "runtime_sec": 0.01},
        ]
    )
    winner = select_winner_by_rule(cand)
    assert winner["name"] == "GlobalRobustZ"

    # If ComplexEns beats by 3 events (>= max - 2 excludes GlobalRobustZ), ComplexEns wins
    cand2 = cand.copy()
    cand2.loc[0, "icme_hits"] = 30
    winner2 = select_winner_by_rule(cand2)
    assert winner2["name"] == "ComplexEns"
