"""Locked 2023-2025 test-set evaluation using frozen_config.yaml (no recalibration)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.config import get_project_root, load_config
from src.ensemble import (
    compute_onset_offsets,
    compute_storm_recall,
    extract_dst_storms,
    paired_bootstrap_diff,
)
from src.intervals import build_interval_catalogue
from src.ml_detect import _fit_score_single_model
from src.stat_detect import (
    CUSUM_VARS,
    STAT_VARS,
    _icme_hit_vector,
    bootstrap_icme_recall,
    compute_cusum_bidirectional,
    empirical_percentile_normalize,
    random_shift_icme_recall,
)


def load_frozen_config(frozen_path: str | Path | None = None) -> dict[str, Any]:
    """Load the committed frozen_config.yaml file."""
    root = get_project_root()
    path = Path(frozen_path) if frozen_path is not None else root / "frozen_config.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def score_all_splits_from_frozen(
    full_df: pd.DataFrame,
    frozen_cfg: dict[str, Any],
) -> pd.DataFrame:
    """
    Score all rows (fit, tune, test) strictly using frozen 2010-2019 parameters and fit CDFs.

    No parameters, scalers, models, or empirical quantiles are ever fit on tune or test.
    """
    out = full_df.copy().reset_index(drop=True)
    fit_mask = (out["split"] == "fit").to_numpy(dtype=bool)
    fit_params = frozen_cfg["fitted_parameters_2010_2019"]
    stat_vars_cfg = fit_params["stat_variables"]
    seed = int(frozen_cfg["frozen_metadata"]["random_seed"])

    # 1. Statistical detectors using frozen 2010-2019 fit parameters
    std_z_abs = np.full((len(out), len(STAT_VARS)), np.nan, dtype="float64")
    global_rz_abs = np.full((len(out), len(STAT_VARS)), np.nan, dtype="float64")
    roll_rz_abs = np.full((len(out), len(STAT_VARS)), np.nan, dtype="float64")

    for j, var in enumerate(STAT_VARS):
        p = stat_vars_cfg[var]
        vals = out[var].to_numpy(dtype="float64")
        z_std = (vals - float(p["fit_mean"])) / max(float(p["fit_std"]), 1e-6)
        z_global = 0.6745 * (vals - float(p["fit_median"])) / max(float(p["fit_raw_mad"]), 1e-6)
        out[f"M_global_{var}"] = z_global

        roll_med = out[f"{var}_roll27d_med"].to_numpy(dtype="float64")
        roll_mad = np.maximum(
            out[f"{var}_roll27d_mad"].to_numpy(dtype="float64"),
            0.1 * float(p["fit_scaled_mad"]),
        )
        z_roll = (vals - roll_med) / roll_mad

        std_z_abs[:, j] = np.abs(z_std)
        global_rz_abs[:, j] = np.abs(z_global)
        roll_rz_abs[:, j] = np.abs(z_roll)

    def _row_nanmax_with_arg(mat: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str | None]]:
        all_na = np.all(~np.isfinite(mat), axis=1)
        safe = np.where(np.isfinite(mat), mat, -np.inf)
        best_idx = np.argmax(safe, axis=1)
        best_val = safe[np.arange(len(mat)), best_idx]
        best_val[all_na] = np.nan
        dom = [None if all_na[i] else names[int(best_idx[i])] for i in range(len(mat))]
        return best_val, dom

    out["raw_std_z"], _ = _row_nanmax_with_arg(std_z_abs, STAT_VARS)
    out["raw_global_rz"], out["dom_global_rz"] = _row_nanmax_with_arg(global_rz_abs, STAT_VARS)
    out["raw_roll_rz"], out["dom_roll_rz"] = _row_nanmax_with_arg(roll_rz_abs, STAT_VARS)

    # Causal sequential CUSUM from 2010-2025 using frozen 2010-2019 k, h, cap
    cusum_cfg = fit_params["cusum"]
    cusum_mat = np.full((len(out), len(CUSUM_VARS)), np.nan, dtype="float64")
    for j, var in enumerate(CUSUM_VARS):
        sp, sn = compute_cusum_bidirectional(
            out[f"M_global_{var}"],
            k=float(cusum_cfg["k"]),
            h=float(cusum_cfg["h"]),
            cap=float(cusum_cfg["cap"]),
            reset_gap_hours=int(cusum_cfg["reset_gap_hours"]),
        )
        cusum_mat[:, j] = np.fmax(sp, sn)
    out["raw_cusum"], out["dom_cusum"] = _row_nanmax_with_arg(cusum_mat, CUSUM_VARS)
    out["raw_baseline_B"] = out["B"].to_numpy(dtype="float64")

    for raw_col, s_col in [
        ("raw_std_z", "s_std_z"),
        ("raw_global_rz", "s_global_rz"),
        ("raw_roll_rz", "s_roll_rz"),
        ("raw_cusum", "s_cusum"),
        ("raw_baseline_B", "s_baseline_B"),
    ]:
        out[s_col] = empirical_percentile_normalize(
            out.loc[fit_mask, raw_col].to_numpy(dtype="float64"),
            out[raw_col].to_numpy(dtype="float64"),
        )

    # 2. Frozen ML comparison models (fit strictly on 2010-2019, score 2010-2025)
    ml_cfg = fit_params["ml_models"]
    feat_8 = list(ml_cfg["features_8f"])
    feat_5 = list(ml_cfg["features_5f"])
    fit_series = out["split"] == "fit"

    ml_specs = [
        ("MCD_5f_sf085", "mcd", out[feat_5], {"support_fraction": ml_cfg["MCD_5f_sf085"]["support_fraction"]}),
        ("IF_8f_ms256", "iforest", out[feat_8], {"n_estimators": ml_cfg["IF_8f_ms256"]["n_estimators"], "max_samples": ml_cfg["IF_8f_ms256"]["max_samples"]}),
        ("LOF_8f_k50", "lof", out[feat_8], {"n_neighbors": ml_cfg["LOF_8f_k50"]["n_neighbors"]}),
        ("MCD_8f_sf095", "mcd", out[feat_8], {"support_fraction": ml_cfg["MCD_8f_sf095"]["support_fraction"]}),
    ]
    for name, kind, X_df, params in ml_specs:
        raw_vals, _ = _fit_score_single_model(X_df=X_df, fit_mask=fit_series, model_kind=kind, params=params, seed=seed)
        out[f"raw_{name}"] = raw_vals
        out[f"s_{name}"] = empirical_percentile_normalize(raw_vals[fit_mask], raw_vals)

    # 3. Frozen comparison ensembles (fit CDF strictly from 2010-2019)
    for comp in frozen_cfg["comparison_detectors_frozen"]:
        if "members" not in comp:
            continue
        s_col = comp["s_col"]
        mat = out[comp["members"]].to_numpy(dtype="float64")
        valid_count = np.sum(np.isfinite(mat), axis=1)
        sum_vals = np.nansum(mat, axis=1)
        raw_mean = np.where(valid_count >= 2, sum_vals / np.maximum(valid_count, 1), np.nan)
        out[s_col] = empirical_percentile_normalize(raw_mean[fit_mask], raw_mean)

    return out


def _evaluate_slice(
    slice_df: pd.DataFrame,
    iv_df: pd.DataFrame,
    icme_slice: pd.DataFrame,
    storms50_slice: pd.DataFrame,
    storms100_slice: pd.DataFrame,
    s_col: str,
    s_high: float,
    win_start: pd.Timestamp,
    win_end_excl: pd.Timestamp,
    seed: int,
    ref_hits_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all test-evaluation metrics for one detector on a time slice."""
    n_hours = len(slice_df)
    pt_pct = 100.0 * float((slice_df[s_col] >= s_high).mean())
    iv_hours = int(iv_df["duration_h"].sum()) if not iv_df.empty else 0
    iv_pct = 100.0 * iv_hours / n_hours if n_hours > 0 else 0.0

    hits_vec = _icme_hit_vector(iv_df, icme_slice, tolerance_hours=6)
    boot = bootstrap_icme_recall(iv_df, icme_slice, n_boot=2000, seed=seed, tolerance_hours=6)
    rand = random_shift_icme_recall(
        iv_df, icme_slice, window_start=win_start, window_end_exclusive=win_end_excl,
        n_repeats=1000, seed=seed, tolerance_hours=6,
    )
    st50_rec, st50_hits, st50_tot = compute_storm_recall(iv_df, storms50_slice, preceding_hours=24)
    st100_rec, st100_hits, st100_tot = compute_storm_recall(iv_df, storms100_slice, preceding_hours=24)
    onset = compute_onset_offsets(iv_df, icme_slice, tolerance_hours=6)

    out = {
        "n_hours": n_hours,
        "point_flagged_pct": round(pt_pct, 3),
        "interval_flagged_pct": round(iv_pct, 3),
        "n_intervals": len(iv_df),
        "icme_hits": int(np.sum(hits_vec)),
        "icme_total": len(icme_slice),
        "icme_recall": round(boot["recall"], 4) if np.isfinite(boot["recall"]) else np.nan,
        "boot_ci95_low": round(boot["ci_low"], 4) if np.isfinite(boot["ci_low"]) else np.nan,
        "boot_ci95_high": round(boot["ci_high"], 4) if np.isfinite(boot["ci_high"]) else np.nan,
        "rand_shift_mean": round(rand["rand_mean"], 4) if np.isfinite(rand["rand_mean"]) else np.nan,
        "rand_shift_p95": round(rand["rand_p95"], 4) if np.isfinite(rand["rand_p95"]) else np.nan,
        "lift_over_random": round(boot["recall"] - rand["rand_mean"], 4) if np.isfinite(boot["recall"]) else np.nan,
        "rand_p_value": round(rand["p_value"], 4) if np.isfinite(rand["p_value"]) else np.nan,
        "storm50_hits": st50_hits,
        "storm50_total": st50_tot,
        "storm50_recall": round(st50_rec, 4) if np.isfinite(st50_rec) else np.nan,
        "storm100_hits": st100_hits,
        "storm100_total": st100_tot,
        "storm100_recall": round(st100_rec, 4) if np.isfinite(st100_rec) else np.nan,
        "onset_offset_median_h": round(onset["median_h"], 2) if np.isfinite(onset["median_h"]) else np.nan,
        "onset_offset_q25_h": round(onset["q25_h"], 2) if np.isfinite(onset["q25_h"]) else np.nan,
        "onset_offset_q75_h": round(onset["q75_h"], 2) if np.isfinite(onset["q75_h"]) else np.nan,
    }
    if ref_hits_vec is not None:
        paired = paired_bootstrap_diff(hits_vec, ref_hits_vec, n_boot=2000, seed=seed)
        out["paired_diff_vs_primary"] = round(paired["diff"], 4)
        out["paired_ci95_low"] = round(paired["ci_low"], 4)
        out["paired_ci95_high"] = round(paired["ci_high"], 4)
        out["paired_p_value"] = round(paired["p_value"], 4)
    else:
        out["paired_diff_vs_primary"] = 0.0
        out["paired_ci95_low"] = 0.0
        out["paired_ci95_high"] = 0.0
        out["paired_p_value"] = 1.0
    return out


def run_locked_test_evaluation(
    config_path: str | Path | None = None,
    frozen_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run the locked 2023-2025 evaluation ONCE using frozen_config.yaml.
    """
    cfg = load_config(config_path)
    frozen_cfg = load_frozen_config(frozen_path)

    proc_dir = Path(cfg["_resolved_paths"]["processed_dir"])
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    res_dir = Path(cfg["_resolved_paths"]["results_dir"])
    test_dir = res_dir / "test_eval"
    test_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_parquet(proc_dir / "omni_hourly.parquet")
    scored_all = score_all_splits_from_frozen(full_df, frozen_cfg)

    pm = frozen_cfg["primary_model"]
    op = pm["operating_point"]
    merge_gap = int(op["merge_gap_hours"])
    min_dur = int(op["min_duration_hours"])
    max_data_gap = int(op["max_data_gap_hours"])
    short_exc_s = float(op["short_exception_s"])
    seed = int(frozen_cfg["frozen_metadata"]["random_seed"])

    # Sanity check that frozen primary model reproduces Phase 3 tune result (29/33, ~5.01%)
    icme = pd.read_csv(raw_dir / "catalogues" / "icme_list.csv")
    icme["disturbance_utc"] = pd.to_datetime(icme["disturbance_utc"], utc=True, errors="coerce")
    icme["icme_start_utc"] = pd.to_datetime(icme["icme_start_utc"], utc=True, errors="coerce")
    icme["icme_end_utc"] = pd.to_datetime(icme["icme_end_utc"], utc=True, errors="coerce")
    icme["event_start"] = icme["disturbance_utc"].fillna(icme["icme_start_utc"])
    icme["event_end"] = icme["icme_end_utc"].fillna(icme["event_start"] + pd.Timedelta(hours=12))

    tune_df = scored_all.loc[scored_all["split"] == "tune"].copy().reset_index(drop=True)
    tune_iv = build_interval_catalogue(
        tune_df, score_col=pm["score_col"], high_threshold=float(op["s_high"]), low_threshold=float(op["s_low"]),
        merge_gap_hours=merge_gap, min_duration_hours=min_dur, max_data_gap_hours=max_data_gap,
        short_exception_mask=tune_df[pm["score_col"]] >= short_exc_s, dominant_var_col=pm["dom_col"],
    )
    tune_icme = icme.loc[
        icme["event_start"].notna()
        & (icme["event_end"] >= pd.Timestamp(cfg["periods"]["tune_start"]))
        & (icme["event_start"] <= pd.Timestamp(cfg["periods"]["tune_end"]))
    ]
    tune_hits = int(np.sum(_icme_hit_vector(tune_iv, tune_icme, tolerance_hours=6)))
    if tune_hits != 29:
        raise AssertionError(f"Frozen reproduction check failed on tune: expected 29/33, got {tune_hits}/{len(tune_icme)}")

    # Extract LOCKED test split (2023-2025)
    test_start = pd.Timestamp(cfg["periods"]["test_start"])
    test_end = pd.Timestamp(cfg["periods"]["test_end"])
    test_end_excl = test_end + pd.Timedelta(hours=1)
    test_df = scored_all.loc[scored_all["split"] == "test"].copy().reset_index(drop=True)

    test_icme = icme.loc[
        icme["event_start"].notna()
        & (icme["event_end"] >= test_start)
        & (icme["event_start"] <= test_end)
    ].copy().reset_index(drop=True)

    storms50_test = extract_dst_storms(test_df, dst_threshold=-50.0, episode_gap_hours=48)
    storms100_test = extract_dst_storms(test_df, dst_threshold=-100.0, episode_gap_hours=48)

    # Build primary model intervals on 2023-2025
    prim_iv = build_interval_catalogue(
        test_df, score_col=pm["score_col"], high_threshold=float(op["s_high"]), low_threshold=float(op["s_low"]),
        merge_gap_hours=merge_gap, min_duration_hours=min_dur, max_data_gap_hours=max_data_gap,
        short_exception_mask=test_df[pm["score_col"]] >= short_exc_s, dominant_var_col=pm["dom_col"],
        id_prefix="TEST_PRIM",
    )
    prim_hits_vec = _icme_hit_vector(prim_iv, test_icme, tolerance_hours=6)

    summary_rows: list[dict[str, Any]] = []
    prim_metrics = _evaluate_slice(
        test_df, prim_iv, test_icme, storms50_test, storms100_test,
        s_col=pm["score_col"], s_high=float(op["s_high"]),
        win_start=test_start, win_end_excl=test_end_excl, seed=seed, ref_hits_vec=None,
    )
    summary_rows.append(
        {
            "role": "PRIMARY (FROZEN)",
            "name": pm["name"],
            "s_high": float(op["s_high"]),
            "s_low": float(op["s_low"]),
            **prim_metrics,
        }
    )

    # Comparison detectors at their frozen thresholds (for comparison only)
    iv_by_detector: dict[str, pd.DataFrame] = {pm["name"]: prim_iv}
    det_specs_for_yearly = [(pm["name"], pm["score_col"], float(op["s_high"]))]

    for comp in frozen_cfg["comparison_detectors_frozen"]:
        c_name = comp["name"]
        c_col = comp["s_col"]
        c_hi = float(comp["s_high"])
        c_lo = float(comp["s_low"])
        c_iv = build_interval_catalogue(
            test_df, score_col=c_col, high_threshold=c_hi, low_threshold=c_lo,
            merge_gap_hours=merge_gap, min_duration_hours=min_dur, max_data_gap_hours=max_data_gap,
            short_exception_mask=test_df[c_col] >= short_exc_s, id_prefix="TEST_CMP",
        )
        iv_by_detector[c_name] = c_iv
        det_specs_for_yearly.append((c_name, c_col, c_hi))
        c_metrics = _evaluate_slice(
            test_df, c_iv, test_icme, storms50_test, storms100_test,
            s_col=c_col, s_high=c_hi,
            win_start=test_start, win_end_excl=test_end_excl, seed=seed, ref_hits_vec=prim_hits_vec,
        )
        summary_rows.append(
            {
                "role": "COMPARISON (FROZEN)",
                "name": c_name,
                "s_high": c_hi,
                "s_low": c_lo,
                **c_metrics,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(test_dir / "locked_test_summary.csv", index=False)

    # Results by year (2023, 2024, 2025)
    yearly_rows: list[dict[str, Any]] = []
    for yr in [2023, 2024, 2025]:
        yr_start = pd.Timestamp(f"{yr}-01-01T00:00:00Z")
        yr_end_excl = pd.Timestamp(f"{yr + 1}-01-01T00:00:00Z")
        yr_df = test_df.loc[(test_df["time_utc"] >= yr_start) & (test_df["time_utc"] < yr_end_excl)].copy().reset_index(drop=True)
        yr_icme = test_icme.loc[(test_icme["event_end"] >= yr_start) & (test_icme["event_start"] < yr_end_excl)].copy()
        yr_st50 = storms50_test.loc[(storms50_test["t_min"] >= yr_start) & (storms50_test["t_min"] < yr_end_excl)].copy()
        yr_st100 = storms100_test.loc[(storms100_test["t_min"] >= yr_start) & (storms100_test["t_min"] < yr_end_excl)].copy()

        for det_name, s_col, s_hi in det_specs_for_yearly:
            full_iv = iv_by_detector[det_name]
            if not full_iv.empty:
                iv_s_dt = pd.to_datetime(full_iv["start"], utc=True)
                iv_e_dt = pd.to_datetime(full_iv["end"], utc=True)
                yr_iv = full_iv.loc[(iv_e_dt > yr_start) & (iv_s_dt < yr_end_excl)].copy()
            else:
                yr_iv = full_iv
            # Clip interval hours strictly inside yr for accurate yearly flagged %
            if not yr_iv.empty:
                clipped_s = pd.to_datetime(yr_iv["start"], utc=True).clip(lower=yr_start)
                clipped_e = pd.to_datetime(yr_iv["end"], utc=True).clip(upper=yr_end_excl)
                yr_iv = yr_iv.assign(duration_h=((clipped_e - clipped_s).dt.total_seconds() / 3600.0).round().astype(int))

            m_yr = _evaluate_slice(
                yr_df, yr_iv, yr_icme, yr_st50, yr_st100,
                s_col=s_col, s_high=s_hi, win_start=yr_start, win_end_excl=yr_end_excl, seed=seed,
            )
            yearly_rows.append(
                {
                    "year": yr,
                    "role": "PRIMARY (FROZEN)" if det_name == pm["name"] else "COMPARISON",
                    "name": det_name,
                    **m_yr,
                }
            )

    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(test_dir / "locked_test_by_year.csv", index=False)

    # Save locked test hourly scores & primary intervals (to inspect without re-running)
    prim_iv.to_csv(test_dir / "locked_test_primary_intervals.csv", index=False)

    # Figure: Test-set comparison (ICME recall, Dst<=-50 & <=-100 recall, Alarm %) + Primary by year
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    y_pos = np.arange(len(summary_df))
    elo = np.maximum(0.0, summary_df["icme_recall"] - summary_df["boot_ci95_low"])
    ehi = np.maximum(0.0, summary_df["boot_ci95_high"] - summary_df["icme_recall"])
    bar_colors = ["#ef6c00" if r == "PRIMARY (FROZEN)" else "#1976d2" for r in summary_df["role"]]
    axes[0].barh(y_pos, summary_df["icme_recall"], xerr=[elo, ehi], color=bar_colors, alpha=0.88, capsize=3, label="ICME Recall (95% boot CI)")
    axes[0].scatter(summary_df["rand_shift_mean"], y_pos, color="black", marker="D", s=25, zorder=4, label="Random shift (1000x)")
    axes[0].axvline(0.70, color="green", linestyle="--", linewidth=1.1, label="S1 Target (70%)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(summary_df["name"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel("Locked Test ICME Recall (2023–2025)")
    axes[0].set_title("Locked Test (2023–2025): Primary vs Frozen Comparison Detectors")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, axis="x", alpha=0.3)

    prim_yr = yearly_df.loc[yearly_df["name"] == pm["name"]].sort_values("year")
    x_yr = np.arange(len(prim_yr))
    w = 0.22
    axes[1].bar(x_yr - w, prim_yr["icme_recall"], width=w, label="ICME Recall (S1 >= 0.70)", color="#1565c0")
    axes[1].bar(x_yr, prim_yr["storm50_recall"], width=w, label="Dst <= -50 nT Recall", color="#2e7d32")
    axes[1].bar(x_yr + w, prim_yr["storm100_recall"], width=w, label="Dst <= -100 nT Recall (S2 >= 0.90)", color="#c62828")
    axes[1].axhline(0.70, color="#1565c0", linestyle="--", linewidth=0.9)
    axes[1].axhline(0.90, color="#c62828", linestyle=":", linewidth=1.0)
    axes[1].set_xticks(x_yr)
    axes[1].set_xticklabels([f"{int(r['year'])}\n(alarm {r['interval_flagged_pct']:.1f}%)" for _, r in prim_yr.iterrows()])
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Recall")
    axes[1].set_title(f"Primary Frozen Model ({pm['name']}) by Test Year")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(test_dir / "locked_test_comparison.png", dpi=150)
    plt.close(fig)

    # Markdown report
    disp_cols = [
        "role", "name", "s_high", "interval_flagged_pct", "point_flagged_pct", "n_intervals",
        "icme_hits", "icme_total", "icme_recall", "boot_ci95_low", "boot_ci95_high",
        "rand_shift_mean", "lift_over_random", "rand_p_value",
        "storm50_hits", "storm50_total", "storm50_recall",
        "storm100_hits", "storm100_total", "storm100_recall",
        "onset_offset_median_h", "onset_offset_q25_h", "onset_offset_q75_h",
        "paired_diff_vs_primary", "paired_p_value",
    ]
    yr_cols = [
        "year", "interval_flagged_pct", "point_flagged_pct", "n_intervals",
        "icme_hits", "icme_total", "icme_recall", "boot_ci95_low", "boot_ci95_high",
        "rand_shift_mean", "storm50_hits", "storm50_total", "storm50_recall",
        "storm100_hits", "storm100_total", "storm100_recall", "onset_offset_median_h",
    ]

    md_lines = [
        "# Locked Test Set Evaluation Report (2023–2025, Single Run, No Recalibration)",
        "",
        "Executed once using committed `frozen_config.yaml` (`Global Robust Z`, `s_high = 0.9632`, `s_low = 0.90`, `merge_gap = 6 h`, `min_duration = 3 h`).",
        f"- **Sanity check (reproducing frozen tune ICME recall)**: `{tune_hits}/{len(tune_icme)}` on `2020–2022`.",
        f"- **Test period**: `2023-01-01` to `2025-12-31` (**{len(test_df):,}** hours; **{len(test_icme)}** R&C ICMEs; **{len(storms50_test)}** `Dst <= -50 nT` storms; **{len(storms100_test)}** `Dst <= -100 nT` storms).",
        "",
        "## 1. Frozen Primary Model & Comparison Detectors on 2023–2025",
        "",
        summary_df[disp_cols].to_markdown(index=False),
        "",
        "## 2. Primary Model (`Global Robust Z`) Results by Year (2023, 2024, 2025)",
        "",
        prim_yr[yr_cols].to_markdown(index=False),
        "",
        "## 3. All Frozen Detectors by Year (Compact Summary)",
        "",
        yearly_df[["year", "name", "interval_flagged_pct", "icme_hits", "icme_total", "icme_recall", "storm50_recall", "storm100_recall", "onset_offset_median_h"]].to_markdown(index=False),
    ]
    (test_dir / "locked_test_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "test_dir": str(test_dir),
        "primary_name": pm["name"],
        "primary_metrics": prim_metrics,
        "n_test_hours": len(test_df),
        "n_test_icmes": len(test_icme),
        "n_test_storms50": len(storms50_test),
        "n_test_storms100": len(storms100_test),
    }


def export_precomputed_scores_for_app(
    scored_all: pd.DataFrame,
    res_dir: Path,
) -> Path:
    """Save precomputed frozen detector scores (2010-2025) for read-only Streamlit explorer."""
    score_cols = [
        "time_utc", "split", "V", "Np", "Tp", "B", "Bz", "Dst", "Pdyn", "Tp_Texp",
        "s_global_rz", "s_roll_rz", "s_cusum", "s_std_z", "s_baseline_B",
        "s_MCD_5f_sf085", "s_IF_8f_ms256", "s_LOF_8f_k50", "s_MCD_8f_sf095",
        "s_Ens_PRD_5", "s_Ens_GlobalZ_ML4", "s_Ens_ML3_only", "s_Ens_GlobalZ_MCD", "s_Ens_GlobalZ_IF",
        "dom_global_rz",
    ]
    keep = [c for c in score_cols if c in scored_all.columns]
    out_pq = res_dir / "precomputed_detector_scores.parquet"
    scored_all[keep].to_parquet(out_pq, index=False)
    return out_pq
