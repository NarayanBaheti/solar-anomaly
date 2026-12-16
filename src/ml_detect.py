"""Phase 3 Unsupervised ML Anomaly Detection (fit 2010-2019 ONLY, score 2010-2022).

Selection rule (pre-registered):
- Compare at 5% interval-flagged hours on 2020-2022 (tune), after hysteresis, 6 h merging,
  and 3 h min-duration filtering.
- Prefer highest ICME recall; if methods are within 2 ICME events, choose the simpler one.
- Report 3% and 7% as sensitivity checks.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from src.stat_detect import _assert_no_test_data, empirical_percentile_normalize


def build_rolling_normalized_matrix(
    df: pd.DataFrame,
    fit_mask: pd.Series,
) -> pd.DataFrame:
    """
    Build 8-feature matrix where slow-drifting variables use 27-day rolling robust Z
    (Section 7.3: compare rolling-normalised against raw inputs).
    """
    out = pd.DataFrame(index=df.index)
    roll_cols = ["V", "log_Np", "log_Tp_Texp", "log_B", "Bz", "log_Pdyn"]
    for col in roll_cols:
        fit_vals = df.loc[fit_mask, col].dropna()
        fit_med = float(fit_vals.median())
        fit_scaled_mad = max(1.4826 * float((fit_vals - fit_med).abs().median()), 1e-6)
        rmed = df[f"{col}_roll27d_med"].to_numpy(dtype="float64")
        rmad = np.maximum(df[f"{col}_roll27d_mad"].to_numpy(dtype="float64"), 0.1 * fit_scaled_mad)
        out[f"{col}_rz27"] = (df[col].to_numpy(dtype="float64") - rmed) / rmad

    out["std6_Bz"] = df["std6_Bz"].to_numpy(dtype="float64")
    out["dV"] = df["dV"].to_numpy(dtype="float64")
    return out


def compute_feature_attributions(
    df: pd.DataFrame,
    fit_mask: pd.Series,
    feature_cols: list[str],
) -> tuple[pd.Series, pd.Series]:
    """
    Compute fit-period robust Z per feature and return (top1_feature, top2_features) per row.
    """
    z_abs = np.full((len(df), len(feature_cols)), np.nan, dtype="float64")
    for j, col in enumerate(feature_cols):
        fvals = df.loc[fit_mask, col].dropna()
        med = float(fvals.median())
        mad = max(1.4826 * float((fvals - med).abs().median()), 1e-6)
        z_abs[:, j] = np.abs((df[col].to_numpy(dtype="float64") - med) / mad)

    top1: list[str | None] = []
    top2: list[str | None] = []
    for i in range(len(df)):
        row = z_abs[i]
        valid = np.isfinite(row)
        if not np.any(valid):
            top1.append(None)
            top2.append(None)
            continue
        order = np.argsort(np.where(valid, row, -np.inf))[::-1]
        valid_order = [feature_cols[idx] for idx in order if valid[idx]]
        top1.append(valid_order[0])
        top2.append(";".join(valid_order[:2]))

    return pd.Series(top1, index=df.index, dtype="string"), pd.Series(top2, index=df.index, dtype="string")


def _fit_score_single_model(
    X_df: pd.DataFrame,
    fit_mask: pd.Series,
    model_kind: str,
    params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, float]:
    """
    Fit scaler + ML detector strictly on complete-case `fit` rows, then score all complete-case rows.

    Returns (raw_scores_higher_more_unusual, runtime_seconds).
    Missing feature rows receive NaN (never imputed).
    """
    t0 = time.perf_counter()
    complete_mask = X_df.notna().all(axis=1).to_numpy(dtype=bool)
    fit_complete = complete_mask & fit_mask.to_numpy(dtype=bool)

    X_fit = X_df.loc[fit_complete].to_numpy(dtype="float64")
    X_all_valid = X_df.loc[complete_mask].to_numpy(dtype="float64")

    raw_scores = np.full(len(X_df), np.nan, dtype="float64")

    if model_kind == "iforest":
        model = IsolationForest(
            n_estimators=int(params["n_estimators"]),
            max_samples=int(params["max_samples"]),
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_fit)
        # Flip sign so higher = more anomalous
        raw_scores[complete_mask] = -model.decision_function(X_all_valid)

    elif model_kind == "lof":
        scaler = RobustScaler()
        X_fit_sc = scaler.fit_transform(X_fit)
        X_all_sc = scaler.transform(X_all_valid)
        model = LocalOutlierFactor(
            n_neighbors=int(params["n_neighbors"]),
            novelty=True,
            n_jobs=-1,
        )
        model.fit(X_fit_sc)
        # Flip sign so higher = more anomalous
        raw_scores[complete_mask] = -model.decision_function(X_all_sc)

    elif model_kind == "mcd":
        scaler = RobustScaler()
        X_fit_sc = scaler.fit_transform(X_fit)
        X_all_sc = scaler.transform(X_all_valid)
        model = MinCovDet(
            support_fraction=float(params["support_fraction"]),
            random_state=seed,
        )
        model.fit(X_fit_sc)
        # Mahalanobis distance (higher = further from robust ellipse)
        raw_scores[complete_mask] = np.sqrt(np.maximum(model.mahalanobis(X_all_sc), 0.0))

    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    elapsed = time.perf_counter() - t0
    return raw_scores, float(elapsed)


def fit_and_score_ml_suite(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Fit all Phase 3 ML models (IF, LOF, MinCovDet + 5f ablation + rolling-norm comparison)
    strictly on 2010-2019 (`fit`) and score 2010-2022 (`fit` + `tune`).
    """
    _assert_no_test_data(df, cfg)
    out = df.copy()
    fit_mask = out["split"] == "fit"
    seed = int(cfg["project"]["random_seed"])

    feat_8 = list(cfg["features"]["model_features_8"])
    feat_5 = list(cfg["features"]["ablation_features_5"])

    X_8f = out[feat_8]
    X_5f = out[feat_5]
    X_8f_roll = build_rolling_normalized_matrix(out, fit_mask)

    # Feature-level attribution for 8f
    dom1, top2 = compute_feature_attributions(out, fit_mask, feat_8)
    out["dom_ml_8f"] = dom1
    out["top2_ml_8f"] = top2

    # All model configurations to try & report
    model_specs: list[dict[str, Any]] = [
        # Isolation Forest (8f sweep + 5f ablation + rolling-norm check)
        {"name": "IF_8f_ms256", "family": "IsolationForest", "feature_set": "8f", "complexity": 5, "kind": "iforest", "X": X_8f, "params": {"n_estimators": 300, "max_samples": 256}},
        {"name": "IF_8f_ms1024", "family": "IsolationForest", "feature_set": "8f", "complexity": 5, "kind": "iforest", "X": X_8f, "params": {"n_estimators": 300, "max_samples": 1024}},
        {"name": "IF_8f_ms4096", "family": "IsolationForest", "feature_set": "8f", "complexity": 5, "kind": "iforest", "X": X_8f, "params": {"n_estimators": 300, "max_samples": 4096}},
        {"name": "IF_5f_ms1024", "family": "IsolationForest", "feature_set": "5f_ablation", "complexity": 4.9, "kind": "iforest", "X": X_5f, "params": {"n_estimators": 300, "max_samples": 1024}},
        {"name": "IF_8f_roll_ms1024", "family": "IsolationForest", "feature_set": "8f_roll27d", "complexity": 5.1, "kind": "iforest", "X": X_8f_roll, "params": {"n_estimators": 300, "max_samples": 1024}},
        # Local Outlier Factor (8f sweep + 5f ablation)
        {"name": "LOF_8f_k50", "family": "LOF", "feature_set": "8f", "complexity": 5, "kind": "lof", "X": X_8f, "params": {"n_neighbors": 50}},
        {"name": "LOF_8f_k100", "family": "LOF", "feature_set": "8f", "complexity": 5, "kind": "lof", "X": X_8f, "params": {"n_neighbors": 100}},
        {"name": "LOF_8f_k200", "family": "LOF", "feature_set": "8f", "complexity": 5, "kind": "lof", "X": X_8f, "params": {"n_neighbors": 200}},
        {"name": "LOF_5f_k100", "family": "LOF", "feature_set": "5f_ablation", "complexity": 4.9, "kind": "lof", "X": X_5f, "params": {"n_neighbors": 100}},
        # Robust Mahalanobis / MinCovDet (8f sweep + 5f ablation + rolling-norm check)
        {"name": "MCD_8f_sf075", "family": "MinCovDet", "feature_set": "8f", "complexity": 4, "kind": "mcd", "X": X_8f, "params": {"support_fraction": 0.75}},
        {"name": "MCD_8f_sf085", "family": "MinCovDet", "feature_set": "8f", "complexity": 4, "kind": "mcd", "X": X_8f, "params": {"support_fraction": 0.85}},
        {"name": "MCD_8f_sf095", "family": "MinCovDet", "feature_set": "8f", "complexity": 4, "kind": "mcd", "X": X_8f, "params": {"support_fraction": 0.95}},
        {"name": "MCD_5f_sf085", "family": "MinCovDet", "feature_set": "5f_ablation", "complexity": 3.9, "kind": "mcd", "X": X_5f, "params": {"support_fraction": 0.85}},
        {"name": "MCD_8f_roll_sf085", "family": "MinCovDet", "feature_set": "8f_roll27d", "complexity": 4.1, "kind": "mcd", "X": X_8f_roll, "params": {"support_fraction": 0.85}},
    ]

    meta_rows: list[dict[str, Any]] = []
    fit_mask_np = fit_mask.to_numpy(dtype=bool)

    for spec in model_specs:
        name = spec["name"]
        raw_vals, elapsed = _fit_score_single_model(
            X_df=spec["X"],
            fit_mask=fit_mask,
            model_kind=spec["kind"],
            params=spec["params"],
            seed=seed,
        )
        raw_col = f"raw_{name}"
        s_col = f"s_{name}"
        out[raw_col] = raw_vals
        out[s_col] = empirical_percentile_normalize(raw_vals[fit_mask_np], raw_vals)

        meta_rows.append(
            {
                "name": name,
                "family": spec["family"],
                "feature_set": spec["feature_set"],
                "complexity_rank": spec["complexity"],
                "params": str(spec["params"]),
                "raw_col": raw_col,
                "s_col": s_col,
                "runtime_sec": round(elapsed, 3),
                "n_valid_fit": int(np.sum(np.isfinite(raw_vals[fit_mask_np]))),
                "n_valid_total": int(np.sum(np.isfinite(raw_vals))),
            }
        )

    return out, meta_rows
