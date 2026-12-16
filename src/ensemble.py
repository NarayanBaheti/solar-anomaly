"""Phase 3 Ensemble, Paired Bootstrap, Storm Recall, Onset Offset, and Selection Rule."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config
from src.ml_detect import fit_and_score_ml_suite
from src.stat_detect import (
    _assert_no_test_data,
    _icme_hit_vector,
    bootstrap_icme_recall,
    calibrate_threshold_for_interval_pct,
    empirical_percentile_normalize,
    fit_and_score_statistical,
    random_shift_icme_recall,
)


def extract_dst_storms(
    df: pd.DataFrame,
    dst_threshold: float = -50.0,
    episode_gap_hours: int = 48,
) -> pd.DataFrame:
    """Identify distinct geomagnetic storm episodes (Dst <= dst_threshold)."""
    dist = df.loc[df["Dst"] <= dst_threshold].copy()
    if dist.empty:
        return pd.DataFrame(columns=["episode", "t_first", "t_min", "min_dst"])
    dist["episode"] = (dist["time_utc"].diff() > pd.Timedelta(hours=episode_gap_hours)).cumsum() + 1
    rows = []
    for ep, grp in dist.groupby("episode"):
        idx_min = grp["Dst"].idxmin()
        rows.append(
            {
                "episode": int(ep),
                "t_first": grp["time_utc"].min(),
                "t_min": df.loc[idx_min, "time_utc"],
                "min_dst": float(grp["Dst"].min()),
            }
        )
    return pd.DataFrame(rows)


def compute_storm_recall(
    intervals_df: pd.DataFrame,
    storms_df: pd.DataFrame,
    preceding_hours: int = 24,
) -> tuple[float, int, int]:
    """
    Share of Dst <= -50 nT storms overlapped by >=1 interval in [t_min - 24h, t_min].
    """
    if storms_df.empty:
        return np.nan, 0, 0
    if intervals_df.empty:
        return 0.0, 0, len(storms_df)

    iv_s = pd.to_datetime(intervals_df["start"], utc=True).to_numpy()
    iv_e = pd.to_datetime(intervals_df["end"], utc=True).to_numpy()
    st_s = (pd.to_datetime(storms_df["t_min"], utc=True) - pd.Timedelta(hours=preceding_hours)).to_numpy()
    st_e = pd.to_datetime(storms_df["t_min"], utc=True).to_numpy()

    ov = (iv_s[:, None] <= st_e[None, :]) & (iv_e[:, None] >= st_s[None, :])
    hits = int(np.sum(np.any(ov, axis=0)))
    return float(hits / len(storms_df)), hits, len(storms_df)


def compute_onset_offsets(
    intervals_df: pd.DataFrame,
    icme_df: pd.DataFrame,
    tolerance_hours: int = 6,
) -> dict[str, float]:
    """
    For matched ICMEs, compute onset_offset = earliest_overlapping_interval_start - event_start (hours).
    """
    if intervals_df.empty or icme_df.empty:
        return {"n_matched": 0, "median_h": np.nan, "q25_h": np.nan, "q75_h": np.nan}

    tol = pd.Timedelta(hours=tolerance_hours)
    iv_s = pd.to_datetime(intervals_df["start"], utc=True)
    iv_e = pd.to_datetime(intervals_df["end"], utc=True)

    offsets: list[float] = []
    for _, row in icme_df.iterrows():
        c_s = row["event_start"]
        c_e = row["event_end"]
        mask = (iv_s < c_e + tol) & (iv_e > c_s - tol)
        if mask.any():
            earliest_start = iv_s.loc[mask].min()
            offsets.append(float((earliest_start - c_s).total_seconds() / 3600.0))

    if not offsets:
        return {"n_matched": 0, "median_h": np.nan, "q25_h": np.nan, "q75_h": np.nan}
    arr = np.asarray(offsets, dtype="float64")
    return {
        "n_matched": int(len(arr)),
        "median_h": float(np.median(arr)),
        "q25_h": float(np.percentile(arr, 25)),
        "q75_h": float(np.percentile(arr, 75)),
    }


def paired_bootstrap_diff(
    hits_model: np.ndarray,
    hits_ref: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired event-level bootstrap comparison: recall(model) - recall(reference).
    """
    m = hits_model.astype("float64")
    r = hits_ref.astype("float64")
    n = len(m)
    if n == 0:
        return {
            "diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
            "p_value": np.nan, "both_hit": 0, "only_model": 0, "only_ref": 0,
        }
    diff_vec = m - r
    obs_diff = float(np.mean(diff_vec))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff_vec[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    # Two-sided paired bootstrap p-value centered under null (or fraction crossing 0)
    centered = boot_diffs - obs_diff
    p_val = float((1 + np.sum(np.abs(centered) >= abs(obs_diff))) / (n_boot + 1))

    return {
        "diff": obs_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_val,
        "both_hit": int(np.sum((m == 1) & (r == 1))),
        "only_model": int(np.sum((m == 1) & (r == 0))),
        "only_ref": int(np.sum((m == 0) & (r == 1))),
    }


def _intervals_to_hour_mask(intervals_df: pd.DataFrame, time_utc: pd.Series) -> np.ndarray:
    """Convert consolidated intervals into a boolean mask aligned with `time_utc`."""
    mask = np.zeros(len(time_utc), dtype=bool)
    if intervals_df.empty:
        return mask
    t_ns = pd.to_datetime(time_utc, utc=True).astype("int64").to_numpy()
    iv_s = pd.to_datetime(intervals_df["start"], utc=True).astype("int64").to_numpy()
    iv_e = pd.to_datetime(intervals_df["end"], utc=True).astype("int64").to_numpy()
    for s, e in zip(iv_s, iv_e):
        mask |= (t_ns >= s) & (t_ns < e)
    return mask


def select_winner_by_rule(df_5pct: pd.DataFrame) -> pd.Series:
    """
    Apply the pre-registered selection rule at 5% interval-flagged hours on 2020-2022:
    1. Consider all feasible configurations (`matched_ok == True`).
    2. Find maximum ICME hits (`max_hits`).
    3. Keep candidates within 2 ICME events (`icme_hits >= max_hits - 2`).
    4. Choose the simplest configuration (`lowest complexity_rank`), breaking ties by
       highest `icme_hits`, highest `storm_recall`, then lowest `runtime_sec`.
    """
    feasible = df_5pct.loc[df_5pct["matched_ok"]].copy()
    max_hits = int(feasible["icme_hits"].max())
    near_best = feasible.loc[feasible["icme_hits"] >= (max_hits - 2)].copy()
    ordered = near_best.sort_values(
        by=["complexity_rank", "icme_hits", "storm_recall", "runtime_sec"],
        ascending=[True, False, False, True],
    )
    return ordered.iloc[0]


def run_phase3_ml_and_ensemble(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Run Phase 3 ML models, ablations, ensembles, and comparisons on 2010-2022 ONLY.
    """
    cfg = load_config(config_path)
    proc_dir = Path(cfg["_resolved_paths"]["processed_dir"])
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    res_dir = Path(cfg["_resolved_paths"]["results_dir"])
    ml_dir = res_dir / "ml"
    ml_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_parquet(proc_dir / "omni_hourly.parquet")
    df = full_df.loc[full_df["split"].isin(["fit", "tune"])].copy().reset_index(drop=True)
    _assert_no_test_data(df, cfg)

    # 1. Statistical detectors (fit 2010-2019, score 2010-2022)
    print("[phase3] running statistical detectors...", flush=True)
    stat_df, _ = fit_and_score_statistical(df, cfg)

    # 2. ML detectors (fit scalers & models strictly on 2010-2019, score 2010-2022)
    print("[phase3] fitting and scoring ML suite (14 models)...", flush=True)
    scored_df, ml_meta = fit_and_score_ml_suite(stat_df, cfg)
    print(f"[phase3] ML suite done in {sum(m['runtime_sec'] for m in ml_meta):.1f}s", flush=True)

    # Load 2020-2022 tune ICMEs and Dst <= -50 nT storms
    icme = pd.read_csv(raw_dir / "catalogues" / "icme_list.csv")
    icme["disturbance_utc"] = pd.to_datetime(icme["disturbance_utc"], utc=True, errors="coerce")
    icme["icme_start_utc"] = pd.to_datetime(icme["icme_start_utc"], utc=True, errors="coerce")
    icme["icme_end_utc"] = pd.to_datetime(icme["icme_end_utc"], utc=True, errors="coerce")
    icme["event_start"] = icme["disturbance_utc"].fillna(icme["icme_start_utc"])
    icme["event_end"] = icme["icme_end_utc"].fillna(icme["event_start"] + pd.Timedelta(hours=12))

    tune_start = pd.Timestamp(cfg["periods"]["tune_start"])
    tune_end = pd.Timestamp(cfg["periods"]["tune_end"])
    tune_end_excl = tune_end + pd.Timedelta(hours=1)
    tune_icme = icme.loc[
        icme["event_start"].notna()
        & (icme["event_end"] >= tune_start)
        & (icme["event_start"] <= tune_end)
    ].copy().reset_index(drop=True)

    int_cfg = cfg["detection"]["intervals"]
    merge_gap = int(int_cfg["merge_gap_hours"])
    min_dur = int(int_cfg["min_duration_hours"])
    low_pct = float(int_cfg["hysteresis_low_percentile"])
    seed = int(cfg["project"]["random_seed"])

    tune_mask = (scored_df["split"] == "tune").to_numpy(dtype=bool)
    fit_mask = (scored_df["split"] == "fit").to_numpy(dtype=bool)
    tune_df = scored_df.loc[tune_mask].copy().reset_index(drop=True)
    tune_storms = extract_dst_storms(tune_df, dst_threshold=-50.0, episode_gap_hours=48)

    # Pick best 8f hyperparameter per ML family at 5% tune interval-flagged hours for ensemble building
    ml_5pct_pick: list[dict[str, Any]] = []
    for m in ml_meta:
        if m["feature_set"] != "8f":
            continue
        _, _, iv_tmp, ach, ok = calibrate_threshold_for_interval_pct(
            tune_df, m["s_col"], target_pct=5.0, base_low_pct=low_pct,
            merge_gap_hours=merge_gap, min_duration_hours=min_dur, dominant_var_col="dom_ml_8f",
        )
        hits = int(np.sum(_icme_hit_vector(iv_tmp, tune_icme, tolerance_hours=6)))
        ml_5pct_pick.append({**m, "hits_5pct": hits, "ach_5pct": ach, "ok": ok})

    pick_df = pd.DataFrame(ml_5pct_pick)
    best_if = pick_df.loc[pick_df["family"] == "IsolationForest"].sort_values(["hits_5pct", "runtime_sec"], ascending=[False, True]).iloc[0]
    best_lof = pick_df.loc[pick_df["family"] == "LOF"].sort_values(["hits_5pct", "runtime_sec"], ascending=[False, True]).iloc[0]
    best_mcd = pick_df.loc[pick_df["family"] == "MinCovDet"].sort_values(["hits_5pct", "runtime_sec"], ascending=[False, True]).iloc[0]

    s_if_col = str(best_if["s_col"])
    s_lof_col = str(best_lof["s_col"])
    s_mcd_col = str(best_mcd["s_col"])

    # 3. Build Ensemble configurations (with & without weaker statistical detectors RollZ & CUSUM)
    ens_definitions: list[dict[str, Any]] = [
        {"name": "Ens_PRD_5 (RollZ+CUSUM+IF+LOF+MCD)", "members": ["s_roll_rz", "s_cusum", s_if_col, s_lof_col, s_mcd_col], "complexity": 6.5, "note": "Exact PRD 9.2 5-member ensemble (includes weaker RollZ & CUSUM)"},
        {"name": "Ens_GlobalZ_ML4 (GlobalZ+IF+LOF+MCD)", "members": ["s_global_rz", s_if_col, s_lof_col, s_mcd_col], "complexity": 6.4, "note": "Replaces weaker RollZ & CUSUM with Global Robust Z"},
        {"name": "Ens_ML3_only (IF+LOF+MCD)", "members": [s_if_col, s_lof_col, s_mcd_col], "complexity": 6.3, "note": "Pure ML ensemble without any statistical detectors"},
        {"name": "Ens_All6 (GlobalZ+RollZ+CUSUM+IF+LOF+MCD)", "members": ["s_global_rz", "s_roll_rz", "s_cusum", s_if_col, s_lof_col, s_mcd_col], "complexity": 6.6, "note": "All 3 stat + all 3 ML detectors"},
        {"name": "Ens_RollZ_IF_MCD (no CUSUM/LOF)", "members": ["s_roll_rz", s_if_col, s_mcd_col], "complexity": 6.2, "note": "Without CUSUM and LOF"},
        {"name": "Ens_GlobalZ_IF", "members": ["s_global_rz", s_if_col], "complexity": 6.1, "note": "Minimal 2-member GlobalZ + Isolation Forest"},
        {"name": "Ens_GlobalZ_MCD", "members": ["s_global_rz", s_mcd_col], "complexity": 6.1, "note": "Minimal 2-member GlobalZ + MinCovDet"},
        {"name": "Ens_GlobalZ_LOF", "members": ["s_global_rz", s_lof_col], "complexity": 6.1, "note": "Minimal 2-member GlobalZ + LOF"},
    ]

    for ed in ens_definitions:
        cols = ed["members"]
        mat = scored_df[cols].to_numpy(dtype="float64")
        valid_count = np.sum(np.isfinite(mat), axis=1)
        sum_vals = np.nansum(mat, axis=1)
        raw_mean = np.where(valid_count >= 2, sum_vals / np.maximum(valid_count, 1), np.nan)
        col_key = ed["name"].split(" ")[0]
        raw_col = f"raw_{col_key}"
        s_col = f"s_{col_key}"
        scored_df[raw_col] = raw_mean
        scored_df[s_col] = empirical_percentile_normalize(raw_mean[fit_mask], raw_mean)
        ed["s_col"] = s_col
        ed["raw_col"] = raw_col

    tune_df = scored_df.loc[tune_mask].copy().reset_index(drop=True)

    # Full list of all configurations to evaluate (Statistical + All ML + All Ensembles)
    all_configs: list[dict[str, Any]] = [
        {"name": "Baseline |B|", "group": "Statistical", "feature_set": "1f", "complexity_rank": 1.0, "s_col": "s_baseline_B", "dom_col": None, "runtime_sec": 0.01},
        {"name": "Global Robust Z", "group": "Statistical", "feature_set": "5f_stat", "complexity_rank": 2.0, "s_col": "s_global_rz", "dom_col": "dom_global_rz", "runtime_sec": 0.05},
        {"name": "Standard Z (ref)", "group": "Statistical", "feature_set": "5f_stat", "complexity_rank": 2.0, "s_col": "s_std_z", "dom_col": None, "runtime_sec": 0.03},
        {"name": "Rolling Robust Z", "group": "Statistical", "feature_set": "5f_stat", "complexity_rank": 3.0, "s_col": "s_roll_rz", "dom_col": "dom_roll_rz", "runtime_sec": 0.05},
        {"name": "CUSUM (reset h=8)", "group": "Statistical", "feature_set": "3f_stat", "complexity_rank": 3.0, "s_col": "s_cusum", "dom_col": "dom_cusum", "runtime_sec": 0.15},
    ]
    for m in ml_meta:
        all_configs.append(
            {
                "name": m["name"],
                "group": f"ML ({m['family']})",
                "feature_set": m["feature_set"],
                "complexity_rank": m["complexity_rank"],
                "s_col": m["s_col"],
                "dom_col": "dom_ml_8f",
                "runtime_sec": m["runtime_sec"],
            }
        )
    for ed in ens_definitions:
        all_configs.append(
            {
                "name": ed["name"],
                "group": "Ensemble",
                "feature_set": "+".join(ed["members"]),
                "complexity_rank": ed["complexity"],
                "s_col": ed["s_col"],
                "dom_col": "dom_ml_8f",
                "runtime_sec": round(float(best_if["runtime_sec"] + best_lof["runtime_sec"] + best_mcd["runtime_sec"]), 3),
            }
        )

    # 4. Evaluate ALL configurations at 5% (primary) + 3% and 7% (sensitivity)
    targets = [5.0, 3.0, 7.0]
    eval_rows: list[dict[str, Any]] = []
    masks_5pct: dict[str, np.ndarray] = {}

    # Pre-compute Global Robust Z hit vectors & intervals at 3%, 5%, 7% for paired bootstrap
    ref_hits_by_tgt: dict[float, np.ndarray] = {}
    for tgt in targets:
        _, _, iv_ref, _, _ = calibrate_threshold_for_interval_pct(
            tune_df, score_col="s_global_rz", target_pct=tgt,
            base_low_pct=low_pct, merge_gap_hours=merge_gap, min_duration_hours=min_dur,
            dominant_var_col="dom_global_rz",
        )
        ref_hits_by_tgt[tgt] = _icme_hit_vector(iv_ref, tune_icme, tolerance_hours=6)

    jaccard_watch = {
        "Global Robust Z",
        "Rolling Robust Z",
        "CUSUM (reset h=8)",
        "Baseline |B|",
        str(best_if["name"]),
        str(best_lof["name"]),
        str(best_mcd["name"]),
        "Ens_PRD_5 (RollZ+CUSUM+IF+LOF+MCD)",
        "Ens_GlobalZ_ML4 (GlobalZ+IF+LOF+MCD)",
        "Ens_ML3_only (IF+LOF+MCD)",
    }

    for tgt in targets:
        ref_hits = ref_hits_by_tgt[tgt]
        for cfg_item in all_configs:
            hi_c, lo_c, iv_c, ach_pct, matched_ok = calibrate_threshold_for_interval_pct(
                tune_df,
                score_col=cfg_item["s_col"],
                target_pct=tgt,
                base_low_pct=low_pct,
                merge_gap_hours=merge_gap,
                min_duration_hours=min_dur,
                dominant_var_col=cfg_item["dom_col"],
            )
            hits_vec = _icme_hit_vector(iv_c, tune_icme, tolerance_hours=6)
            boot = bootstrap_icme_recall(iv_c, tune_icme, n_boot=2000, seed=seed, tolerance_hours=6)
            paired = paired_bootstrap_diff(hits_vec, ref_hits, n_boot=2000, seed=seed)
            rand = random_shift_icme_recall(
                iv_c, tune_icme, window_start=tune_start, window_end_exclusive=tune_end_excl,
                n_repeats=1000, seed=seed, tolerance_hours=6,
            )
            st_rec, st_hits, st_tot = compute_storm_recall(iv_c, tune_storms, preceding_hours=24)
            onset = compute_onset_offsets(iv_c, tune_icme, tolerance_hours=6)

            if tgt == 5.0 and cfg_item["name"] in jaccard_watch:
                masks_5pct[cfg_item["name"]] = _intervals_to_hour_mask(iv_c, tune_df["time_utc"])

            eval_rows.append(
                {
                    "target_interval_pct": tgt,
                    "name": cfg_item["name"],
                    "group": cfg_item["group"],
                    "feature_set": cfg_item["feature_set"],
                    "complexity_rank": cfg_item["complexity_rank"],
                    "matched_ok": matched_ok,
                    "achieved_interval_pct": round(ach_pct, 3),
                    "s_high": round(hi_c, 4),
                    "s_low": round(lo_c, 4),
                    "n_intervals": len(iv_c),
                    "icme_hits": int(np.sum(hits_vec)),
                    "icme_total": len(tune_icme),
                    "icme_recall": round(boot["recall"], 4),
                    "boot_ci95_low": round(boot["ci_low"], 4),
                    "boot_ci95_high": round(boot["ci_high"], 4),
                    "paired_diff_vs_globalZ": round(paired["diff"], 4),
                    "paired_ci95_low": round(paired["ci_low"], 4),
                    "paired_ci95_high": round(paired["ci_high"], 4),
                    "paired_p_value": round(paired["p_value"], 4),
                    "both_hit_vs_globalZ": paired["both_hit"],
                    "only_model_vs_globalZ": paired["only_model"],
                    "only_globalZ_vs_model": paired["only_ref"],
                    "storm_hits_dst50": st_hits,
                    "storm_total_dst50": st_tot,
                    "storm_recall": round(st_rec, 4),
                    "onset_offset_median_h": round(onset["median_h"], 2) if np.isfinite(onset["median_h"]) else np.nan,
                    "onset_offset_q25_h": round(onset["q25_h"], 2) if np.isfinite(onset["q25_h"]) else np.nan,
                    "onset_offset_q75_h": round(onset["q75_h"], 2) if np.isfinite(onset["q75_h"]) else np.nan,
                    "rand_shift_mean": round(rand["rand_mean"], 4),
                    "lift_over_random": round(boot["recall"] - rand["rand_mean"], 4),
                    "rand_p_value": round(rand["p_value"], 4),
                    "runtime_sec": cfg_item["runtime_sec"],
                }
            )

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(ml_dir / "all_configs_tune_comparison.csv", index=False)

    df_5 = eval_df.loc[eval_df["target_interval_pct"] == 5.0].sort_values(
        ["icme_hits", "storm_recall", "complexity_rank"], ascending=[False, False, True]
    )
    df_5.to_csv(ml_dir / "matched_5pct_summary.csv", index=False)

    # Apply pre-registered selection rule
    winner = select_winner_by_rule(df_5)

    # Pairwise Jaccard matrix at 5%
    j_names = [n for n in jaccard_watch if n in masks_5pct]
    j_mat = np.ones((len(j_names), len(j_names)), dtype="float64")
    for i, a in enumerate(j_names):
        for j, b in enumerate(j_names):
            ma, mb = masks_5pct[a], masks_5pct[b]
            union = np.sum(ma | mb)
            j_mat[i, j] = float(np.sum(ma & mb) / union) if union > 0 else 0.0
    jaccard_df = pd.DataFrame(j_mat, index=j_names, columns=j_names).round(3)
    jaccard_df.to_csv(ml_dir / "jaccard_overlap_5pct.csv")

    # Save fit+tune ML & ensemble scores (NEVER 2023-2025)
    save_cols = [
        "time_utc", "split", "V", "Np", "Tp", "B", "Bz", "Dst",
        "s_global_rz", "s_roll_rz", "s_cusum", "s_baseline_B",
        "dom_ml_8f", "top2_ml_8f",
    ] + [m["s_col"] for m in ml_meta] + [ed["s_col"] for ed in ens_definitions]
    scored_df[save_cols].to_parquet(ml_dir / "ml_scores_fit_tune.parquet", index=False)

    # Save provisional selection metadata (still tune-only until user approves Phase 4/test unlock)
    selection_meta = {
        "status": "provisional_pending_review",
        "selection_rule": "At 5% interval-flagged hours on 2020-2022 (tune), prefer highest ICME recall; if within 2 events, choose simpler model.",
        "best_per_ml_family_8f": {
            "IsolationForest": str(best_if["name"]),
            "LOF": str(best_lof["name"]),
            "MinCovDet": str(best_mcd["name"]),
        },
        "winner_5pct": {
            "name": str(winner["name"]),
            "group": str(winner["group"]),
            "complexity_rank": float(winner["complexity_rank"]),
            "s_high": float(winner["s_high"]),
            "s_low": float(winner["s_low"]),
            "achieved_interval_pct": float(winner["achieved_interval_pct"]),
            "icme_hits": int(winner["icme_hits"]),
            "icme_total": int(winner["icme_total"]),
            "icme_recall": float(winner["icme_recall"]),
            "storm_recall_dst50": float(winner["storm_recall"]),
            "onset_offset_median_h": float(winner["onset_offset_median_h"]),
        },
        "max_icme_hits_at_5pct": int(df_5["icme_hits"].max()),
        "near_best_within_2_events": df_5.loc[df_5["icme_hits"] >= int(df_5["icme_hits"].max()) - 2, ["name", "complexity_rank", "icme_hits", "icme_recall", "storm_recall"]].to_dict(orient="records"),
    }
    with (ml_dir / "selected_model_tune.json").open("w", encoding="utf-8") as fh:
        json.dump(selection_meta, fh, indent=2)

    # Plot 1: 5% matched comparison with 95% bootstrap CIs & paired difference vs Global Robust Z
    plot_names = [
        "Baseline |B|", "Rolling Robust Z", "CUSUM (reset h=8)", "Global Robust Z",
        str(best_mcd["name"]), "MCD_5f_sf085",
        str(best_if["name"]), "IF_5f_ms1024",
        str(best_lof["name"]), "LOF_5f_k100",
        "Ens_PRD_5 (RollZ+CUSUM+IF+LOF+MCD)",
        "Ens_GlobalZ_ML4 (GlobalZ+IF+LOF+MCD)",
        "Ens_ML3_only (IF+LOF+MCD)",
        "Ens_GlobalZ_IF",
        "Ens_GlobalZ_MCD",
    ]
    sub5 = df_5.set_index("name").reindex(plot_names).dropna(subset=["icme_recall"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    y = np.arange(len(sub5))
    elo = np.maximum(0.0, sub5["icme_recall"] - sub5["boot_ci95_low"])
    ehi = np.maximum(0.0, sub5["boot_ci95_high"] - sub5["icme_recall"])
    colors = ["#ef6c00" if idx == winner["name"] else ("#2e7d32" if g == "Ensemble" else ("#1565c0" if "ML" in g else "#546e7a")) for idx, g in zip(sub5.index, sub5["group"])]
    axes[0].barh(y, sub5["icme_recall"], xerr=[elo, ehi], color=colors, alpha=0.88, capsize=3)
    axes[0].scatter(sub5["rand_shift_mean"], y, color="black", marker="D", s=25, zorder=4, label="Random shift (1000x)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sub5.index, fontsize=8.5)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("ICME Recall (2020–2022)")
    axes[0].set_title("ICME Recall at ~5% Interval Hours")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, axis="x", alpha=0.3)

    dlo = np.maximum(0.0, sub5["paired_diff_vs_globalZ"] - sub5["paired_ci95_low"])
    dhi = np.maximum(0.0, sub5["paired_ci95_high"] - sub5["paired_diff_vs_globalZ"])
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].errorbar(sub5["paired_diff_vs_globalZ"], y, xerr=[dlo, dhi], fmt="o", color="#b71c1c", capsize=3)
    axes[1].set_xlabel("Paired Recall Difference vs Global Robust Z")
    axes[1].set_title("Paired Bootstrap 95% CI (2,000×)")
    axes[1].grid(True, axis="x", alpha=0.3)
    fig.suptitle(f"Phase 3 Tune (2020–2022) Comparison at 5% Interval Hours | Selection Winner: {winner['name']}")
    fig.tight_layout()
    fig.savefig(ml_dir / "ml_vs_stat_matched_5pct.png", dpi=150)
    plt.close(fig)

    # Plot 2: 3% / 5% / 7% sensitivity curve for main families
    sens_names = [
        "Baseline |B|", "Global Robust Z", str(best_if["name"]), str(best_lof["name"]), str(best_mcd["name"]),
        "Ens_PRD_5 (RollZ+CUSUM+IF+LOF+MCD)", "Ens_GlobalZ_ML4 (GlobalZ+IF+LOF+MCD)", "Ens_ML3_only (IF+LOF+MCD)",
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    for nm in sens_names:
        g = eval_df.loc[eval_df["name"] == nm].sort_values("achieved_interval_pct")
        ax.plot(g["achieved_interval_pct"], g["icme_recall"], marker="o", linewidth=1.8, label=nm)
    ax.set_xlabel("Matched Interval-Flagged Hours (%) [2020–2022]")
    ax.set_ylabel("ICME Recall (R&C ±6 h)")
    ax.set_title("ICME Recall Sensitivity Across 3%, 5%, 7% Interval Budgets (2020–2022 Tune)")
    ax.set_ylim(0.3, 1.0)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(ml_dir / "ml_recall_vs_alarm_tune.png", dpi=150)
    plt.close(fig)

    # Plot 3: Pairwise Jaccard heatmap at 5%
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(jaccard_df, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0, ax=ax)
    ax.set_title("Pairwise Jaccard Overlap of Flagged Intervals at 5% Budget (2020–2022)")
    fig.tight_layout()
    fig.savefig(ml_dir / "ml_jaccard_heatmap_5pct.png", dpi=150)
    plt.close(fig)

    # Write detailed report
    disp_cols = [
        "name", "group", "feature_set", "complexity_rank", "achieved_interval_pct",
        "icme_hits", "icme_recall", "boot_ci95_low", "boot_ci95_high",
        "paired_diff_vs_globalZ", "paired_ci95_low", "paired_ci95_high", "paired_p_value",
        "storm_hits_dst50", "storm_recall", "onset_offset_median_h", "runtime_sec",
    ]
    df_3 = eval_df.loc[eval_df["target_interval_pct"] == 3.0].sort_values(["icme_hits", "complexity_rank"], ascending=[False, True])
    df_7 = eval_df.loc[eval_df["target_interval_pct"] == 7.0].sort_values(["icme_hits", "complexity_rank"], ascending=[False, True])

    md_lines = [
        "# Phase 3 Unsupervised ML & Ensemble Comparison (Fit 2010–2019, Tune 2020–2022)",
        "",
        "Strict chronological isolation: all scalers, models, and empirical score percentiles were fit on **2010–2019** only; "
        "all comparisons were run on **2020–2022** only; locked **2023–2025** was untouched.",
        "",
        "## 1. Pre-Registered Selection Rule & Result",
        "",
        "- **Rule**: Compare all configurations at **5% interval-flagged hours on 2020–2022**. Prefer the highest ICME recall (`±6 h`, `n = 33`); if methods are within **2 ICME events** (`>= max_hits - 2`), choose the **simpler** model.",
        f"- **Maximum ICME hits at 5%**: **{int(df_5['icme_hits'].max())}/33 ({100*df_5['icme_recall'].max():.1f}%)**",
        f"- **Selected Winner (Parsimony Tie-Breaker Applied)**: **`{winner['name']}`** "
        f"(complexity `{winner['complexity_rank']}`, `{winner['achieved_interval_pct']}%` interval hours, "
        f"**{int(winner['icme_hits'])}/33 = {100*winner['icme_recall']:.1f}%** ICME recall, "
        f"Dst ≤ −50 nT storm recall **{int(winner['storm_hits_dst50'])}/{int(winner['storm_total_dst50'])} ({100*winner['storm_recall']:.1f}%)**, "
        f"median onset offset `{winner['onset_offset_median_h']:+.1f} h`, `s_high = {winner['s_high']}`)",
        "",
        "### Candidates Within 2 Events of Best at 5%",
        "",
        pd.DataFrame(selection_meta["near_best_within_2_events"]).to_markdown(index=False),
        "",
        "## 2. Primary Comparison: All 27 Configurations at ~5% Interval-Flagged Hours (2020–2022)",
        "",
        df_5[disp_cols].to_markdown(index=False),
        "",
        "## 3. Sensitivity Check: ~3% Interval-Flagged Hours (2020–2022)",
        "",
        df_3[disp_cols].to_markdown(index=False),
        "",
        "## 4. Sensitivity Check: ~7% Interval-Flagged Hours (2020–2022)",
        "",
        df_7[disp_cols].to_markdown(index=False),
        "",
        "## 5. Pairwise Jaccard Overlap at 5% Interval-Flagged Hours (2020–2022)",
        "",
        jaccard_df.to_markdown(),
    ]
    (ml_dir / "ml_method_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "ml_dir": str(ml_dir),
        "n_configs_evaluated": len(all_configs),
        "winner_name": str(winner["name"]),
        "winner_hits": int(winner["icme_hits"]),
        "winner_icme_total": int(winner["icme_total"]),
        "winner_storm_hits": int(winner["storm_hits_dst50"]),
        "winner_storm_total": int(winner["storm_total_dst50"]),
        "max_hits_5pct": int(df_5["icme_hits"].max()),
    }
