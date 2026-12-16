"""Unit tests for physical signature labelling, severity/confidence, and Dst analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.case_studies import _summarize_hro_onset
from src.catalogue_match import classify_interval_physics, compute_severity_and_confidence
from src.dst import compute_contingency_and_risk_ratio, compute_ey_dst_lag_correlation


def _base_window(n: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_utc": pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC"),
            "V": np.full(n, 380.0),
            "Np": np.full(n, 5.0),
            "Tp_Texp": np.full(n, 1.0),
            "B": np.full(n, 5.0),
            "Bz": np.zeros(n),
            "std6_B": np.full(n, 0.5),
            "dV": np.zeros(n),
            "dNp_ratio": np.ones(n),
            "dB_ratio": np.ones(n),
        }
    )


def test_physical_labelling_icme_shock_sir_hss_unclassified() -> None:
    # ICME-like
    w_icme = _base_window(10)
    w_icme["Tp_Texp"] = 0.3
    w_icme["B"] = 14.0
    lbls, _ = classify_interval_physics(w_icme, w_icme)
    assert "ICME-like" in lbls

    # Shock-like
    w_shk = _base_window(6)
    w_shk.loc[2, "dV"] = 60.0
    w_shk.loc[2, "dNp_ratio"] = 2.0
    w_shk.loc[2, "dB_ratio"] = 1.8
    lbls_shk, _ = classify_interval_physics(w_shk, w_shk)
    assert "Shock-like" in lbls_shk

    # SIR-like (V rises >=100 km/s in 24h and Np/B peak before V_max)
    w_sir = _base_window(16)
    w_sir["Np"] = [5, 8, 15, 22, 18, 12, 8, 6, 5, 4, 4, 4, 4, 4, 4, 4]
    w_sir["B"] = [5, 7, 12, 16, 13, 10, 8, 7, 6, 5, 5, 5, 5, 5, 5, 5]
    w_sir["V"] = np.linspace(340, 560, 16)
    lbls_sir, _ = classify_interval_physics(w_sir, w_sir)
    assert "SIR-like" in lbls_sir

    # HSS-like (V > 500 for >=24h with low Np)
    w_hss = _base_window(30)
    w_hss["V"] = 620.0
    w_hss["Np"] = 2.5
    lbls_hss, _ = classify_interval_physics(w_hss, w_hss)
    assert "HSS-like" in lbls_hss

    # Unclassified
    w_unc = _base_window(6)
    lbls_unc, _ = classify_interval_physics(w_unc, w_unc)
    assert lbls_unc == ["Unclassified"]


def test_severity_and_confidence() -> None:
    df = pd.DataFrame(
        {
            "peak_score": [0.99, 0.70],
            "mean_score": [0.95, 0.60],
            "duration_h": [24, 3],
            "detectors_agreeing": [5, 1],
            "missing_fraction": [0.0, 0.5],
        }
    )
    out = compute_severity_and_confidence(
        df,
        peak_ens5=pd.Series([0.98, 0.65]),
        mean_ens5=pd.Series([0.90, 0.55]),
    )
    # Row 0: 0.5*0.99 + 0.3*0.95 + 0.2*1.0 = 0.98 -> High, high confidence
    assert out.loc[0, "severity"] == pytest.approx(0.98)
    assert out.loc[0, "severity_class"] == "High"
    assert out.loc[0, "confidence"] == "high"
    assert out.loc[1, "confidence"] == "low"


def test_ey_dst_lag_correlation_and_contingency() -> None:
    n = 300
    t = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(5)
    ey = np.abs(rng.normal(0.5, 0.2, n))
    ey[100:115] = 8.0
    # Dst responds with 2-hour lag
    dst = np.full(n, -10.0)
    dst[2:] = -10.0 * ey[:-2]
    df = pd.DataFrame({"time_utc": t, "Ey": ey, "Dst": dst})

    lag_df = compute_ey_dst_lag_correlation(df, max_lag_h=6)
    best_lag = int(lag_df.loc[lag_df["pearson_r"].idxmin(), "lag_hours"])
    assert best_lag == 2
    assert lag_df.loc[lag_df["lag_hours"] == 2, "pearson_r"].iloc[0] == pytest.approx(-1.0)

    cat = pd.DataFrame(
        {
            "event_id": ["SOL-1"],
            "start": [t[100].isoformat()],
            "end": [t[115].isoformat()],
            "duration_h": [15],
            "year": [2020],
            "min_dst": [-80.0],
        }
    )
    cont = compute_contingency_and_risk_ratio(cat, df, dst_thresholds=(-50.0,), n_repeats=100, seed=42)
    assert cont.loc[0, "pod_storm_recall"] == pytest.approx(1.0)
    assert cont.loc[0, "risk_ratio"] > 1.0


def test_hro_onset_summary() -> None:
    t = pd.date_range("2024-05-10T16:50:00Z", periods=20, freq="1min", tz="UTC")
    hro = pd.DataFrame(
        {
            "time_utc": t,
            "V": [420.0] * 10 + [510.0] * 10,
            "B": [8.0] * 10 + [18.0] * 10,
            "percent_interp": [0.0] * 20,
            "timeshift_sec": [2400.0] * 20,
            "sym_h": [-10.0] * 10 + [-35.0] * 10,
        }
    )
    res = _summarize_hro_onset(hro)
    assert res["n_1min_rows"] == 20
    assert res["max_1min_dV"] == pytest.approx(90.0)
    assert res["max_1min_dB"] == pytest.approx(10.0)
    assert res["shock_onset_1min_utc"] == t[10].isoformat()
