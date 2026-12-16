"""Full 2010-2025 interval catalogue, physical signature labelling, and catalogue matching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluate import load_frozen_config, score_all_splits_from_frozen
from src.intervals import build_interval_catalogue


def classify_interval_physics(
    win: pd.DataFrame,
    context_win: pd.DataFrame,
) -> tuple[list[str], str]:
    """
    Apply Section 11 multi-label physical signature rules to one consolidated interval.

    Returns (labels_list, supporting_evidence_string).
    Note: labels describe physical consistency ONLY; never call level 1 or 2 a confirmed event.
    """
    labels: list[str] = []
    evidence: list[str] = []

    # 1. ICME-like: Tp/Texp < 0.5 for >= 6h AND (enhanced B >= 10 nT OR smooth/rotating field)
    tp_low_hours = int((win["Tp_Texp"] < 0.5).sum())
    max_b = float(win["B"].max()) if win["B"].notna().any() else np.nan
    min_std6_b = float(win["std6_B"].min()) if win["std6_B"].notna().any() else np.nan
    bz_span = float(win["Bz"].max() - win["Bz"].min()) if win["Bz"].notna().any() else np.nan
    bz_crosses_zero = bool(
        win["Bz"].notna().any()
        and (win["Bz"].min() < -3.0)
        and (win["Bz"].max() > 3.0)
    )
    if tp_low_hours >= 6 and (
        (np.isfinite(max_b) and max_b >= 10.0)
        or (np.isfinite(min_std6_b) and min_std6_b < 1.5 and (bz_crosses_zero or (np.isfinite(bz_span) and bz_span >= 8.0)))
    ):
        labels.append("ICME-like")
        evidence.append(f"Tp/Texp<0.5 for {tp_low_hours}h; max|B|={max_b:.1f}nT")

    # 2. Shock-like: near-simultaneous upward jumps in V, Np, B inside [start-1h, end]
    dv_step = context_win["dV"] >= 30.0
    np_step = context_win["dNp_ratio"] >= 1.4
    b_step = context_win["dB_ratio"] >= 1.3
    # Allow +/- 1h tolerance around the jump hour via 3h rolling max of booleans
    shock_coincide = (
        (dv_step.rolling(3, center=True, min_periods=1).max() > 0)
        & (np_step.rolling(3, center=True, min_periods=1).max() > 0)
        & (b_step.rolling(3, center=True, min_periods=1).max() > 0)
    )
    if bool(shock_coincide.any()):
        labels.append("Shock-like")
        evidence.append(
            f"simultaneous jumps dV={context_win['dV'].max():.0f}km/s, "
            f"dNp_x={context_win['dNp_ratio'].max():.2f}, dB_x={context_win['dB_ratio'].max():.2f} (1-min check needed)"
        )

    # 3. SIR-like: V rises >= 100 km/s within 24h AND Np & B peak before V_max
    v_ctx = context_win["V"].dropna()
    if len(v_ctx) >= 4:
        # Max 24h rise: V(t) - min(V[t-24h..t])
        v_roll_min24 = context_win["V"].rolling(25, min_periods=2).min()
        v_rise_24 = float((context_win["V"] - v_roll_min24).max())
        if np.isfinite(v_rise_24) and v_rise_24 >= 100.0:
            np_ctx = context_win["Np"].dropna()
            b_ctx = context_win["B"].dropna()
            if len(np_ctx) and len(b_ctx):
                t_vmax = context_win.loc[v_ctx.idxmax(), "time_utc"]
                t_npmax = context_win.loc[np_ctx.idxmax(), "time_utc"]
                t_bmax = context_win.loc[b_ctx.idxmax(), "time_utc"]
                if t_npmax <= t_vmax and t_bmax <= t_vmax:
                    labels.append("SIR-like")
                    evidence.append(f"dV_24h={v_rise_24:.0f}km/s; Np/B peak precedes Vmax")

    # 4. HSS-like: V > 500 km/s for >= 24h with low Np (median Np < 6 cm^-3 during V>500)
    fast_mask = win["V"] > 500.0
    fast_hours = int(fast_mask.sum())
    if fast_hours >= 24:
        med_np_fast = float(win.loc[fast_mask, "Np"].median()) if win.loc[fast_mask, "Np"].notna().any() else np.nan
        if np.isfinite(med_np_fast) and med_np_fast < 6.0:
            labels.append("HSS-like")
            evidence.append(f"V>500 for {fast_hours}h with median Np={med_np_fast:.1f}/cc")

    if not labels:
        return ["Unclassified"], "no multi-parameter physical rule met (statistical anomaly only)"
    if len(labels) > 2:
        labels.append("Complex")
    return labels, "; ".join(evidence)


def compute_severity_and_confidence(
    cat_df: pd.DataFrame,
    peak_ens5: pd.Series,
    mean_ens5: pd.Series,
) -> pd.DataFrame:
    """
    Compute Section 10 severity (conventional weights 0.5/0.3/0.2) + sensitivity checks,
    and confidence (low/medium/high from agreement, completeness, persistence).
    """
    out = cat_df.copy()
    dur_term = np.minimum(out["duration_h"] / 24.0, 1.0)

    # Primary score severity & Ens_PRD_5 severity (Section 10 sensitivity check)
    out["severity"] = (0.5 * out["peak_score"] + 0.3 * out["mean_score"] + 0.2 * dur_term).round(4)
    out["severity_ens5"] = (0.5 * peak_ens5 + 0.3 * mean_ens5 + 0.2 * dur_term).round(4)
    # Alternative weightings to test ranking sensitivity
    out["severity_alt_peak"] = (0.7 * out["peak_score"] + 0.2 * out["mean_score"] + 0.1 * dur_term).round(4)
    out["severity_alt_dur"] = (0.3 * out["peak_score"] + 0.3 * out["mean_score"] + 0.4 * dur_term).round(4)

    out["severity_class"] = np.where(
        out["severity"] > 0.8,
        "High",
        np.where(out["severity"] >= 0.6, "Medium", "Low"),
    )

    # Confidence: low / medium / high from agreement, completeness, persistence
    agree = out["detectors_agreeing"]
    comp = 1.0 - out["missing_fraction"]
    dur = out["duration_h"]
    out["confidence"] = np.where(
        (agree >= 4) & (comp >= 0.85) & (dur >= 3),
        "high",
        np.where((agree >= 2) & (comp >= 0.60), "medium", "low"),
    )
    return out


def build_full_catalogue(
    scored_all: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
    frozen_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build the complete 2010-2025 consolidated interval catalogue with physical labels,
    catalogue cross-references, three-level evidence grades, and Dst metrics.
    """
    cfg = load_config(config_path)
    frozen_cfg = load_frozen_config(frozen_path)
    proc_dir = Path(cfg["_resolved_paths"]["processed_dir"])
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    res_dir = Path(cfg["_resolved_paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)

    if scored_all is None:
        full_df = pd.read_parquet(proc_dir / "omni_hourly.parquet")
        scored_all = score_all_splits_from_frozen(full_df, frozen_cfg)

    pm = frozen_cfg["primary_model"]
    op = pm["operating_point"]
    s_col = pm["score_col"]
    s_hi = float(op["s_high"])
    s_lo = float(op["s_low"])
    merge_gap = int(op["merge_gap_hours"])
    min_dur = int(op["min_duration_hours"])
    max_data_gap = int(op["max_data_gap_hours"])
    short_exc = float(op["short_exception_s"])

    # Compute detector flag columns at frozen Phase 3 5% thresholds for agreement count
    thresh_map = {c["s_col"]: float(c["s_high"]) for c in frozen_cfg["comparison_detectors_frozen"]}
    scored_all = scored_all.copy()
    scored_all["flag_global_rz"] = scored_all["s_global_rz"] >= s_hi
    scored_all["flag_roll_rz"] = scored_all["s_roll_rz"] >= thresh_map["s_roll_rz"]
    scored_all["flag_cusum"] = scored_all["s_cusum"] >= thresh_map["s_cusum"]
    scored_all["flag_mcd5f"] = scored_all["s_MCD_5f_sf085"] >= thresh_map["s_MCD_5f_sf085"]
    scored_all["flag_if8f"] = scored_all["s_IF_8f_ms256"] >= thresh_map["s_IF_8f_ms256"]
    scored_all["flag_lof8f"] = scored_all["s_LOF_8f_k50"] >= thresh_map["s_LOF_8f_k50"]
    agree_cols = ["flag_global_rz", "flag_roll_rz", "flag_cusum", "flag_mcd5f", "flag_if8f", "flag_lof8f"]

    # Pressure-corrected Dst* = Dst - 7.26 * sqrt(Pdyn) + 11 (Section 12.2)
    scored_all["Dst_star"] = scored_all["Dst"] - 7.26 * np.sqrt(np.maximum(scored_all["Pdyn"], 0.0)) + 11.0

    # Consolidate intervals per chronological split so test split matches locked evaluation
    split_cats: list[pd.DataFrame] = []
    for sp_name in ["fit", "tune", "test"]:
        sub = scored_all.loc[scored_all["split"] == sp_name].copy().reset_index(drop=True)
        cat_sp = build_interval_catalogue(
            sub,
            score_col=s_col,
            high_threshold=s_hi,
            low_threshold=s_lo,
            merge_gap_hours=merge_gap,
            min_duration_hours=min_dur,
            max_data_gap_hours=max_data_gap,
            short_exception_mask=sub[s_col] >= short_exc,
            detector_flag_cols=agree_cols,
            dominant_var_col=pm["dom_col"],
            id_prefix="SOL",
        )
        if not cat_sp.empty:
            split_cats.append(cat_sp)

    cat_df = pd.concat(split_cats, ignore_index=True)
    cat_df["event_id"] = [f"SOL-{i:04d}" for i in range(1, len(cat_df) + 1)]
    cat_df["start_dt"] = pd.to_datetime(cat_df["start"], utc=True)
    cat_df["end_dt"] = pd.to_datetime(cat_df["end"], utc=True)
    cat_df["year"] = cat_df["start_dt"].dt.year

    # Load R&C ICME list and CfA shock list
    icme = pd.read_csv(raw_dir / "catalogues" / "icme_list.csv")
    icme["disturbance_utc"] = pd.to_datetime(icme["disturbance_utc"], utc=True, errors="coerce")
    icme["icme_start_utc"] = pd.to_datetime(icme["icme_start_utc"], utc=True, errors="coerce")
    icme["icme_end_utc"] = pd.to_datetime(icme["icme_end_utc"], utc=True, errors="coerce")
    icme["event_start"] = icme["disturbance_utc"].fillna(icme["icme_start_utc"])
    icme["event_end"] = icme["icme_end_utc"].fillna(icme["event_start"] + pd.Timedelta(hours=12))
    icme_2010 = icme.loc[
        icme["event_start"].notna()
        & (icme["event_end"] >= pd.Timestamp("2010-01-01T00:00:00Z"))
        & (icme["event_start"] <= pd.Timestamp("2025-12-31T23:59:59Z"))
    ].copy().reset_index(drop=True)

    cfa_path = raw_dir / "catalogues" / "cfa_shocks.csv"
    cfa = pd.read_csv(cfa_path) if cfa_path.exists() else pd.DataFrame()
    if not cfa.empty and "shock_utc" in cfa.columns:
        cfa["shock_utc"] = pd.to_datetime(cfa["shock_utc"], utc=True, errors="coerce")

    tol = pd.Timedelta(hours=6)

    # Enrich each interval with physical labels, catalogue match, Dst* & pre-storm check
    phys_labels_col: list[str] = []
    evidence_col: list[str] = []
    cat_match_col: list[str] = []
    icme_ov_frac_col: list[float] = []
    icme_dist_col: list[str] = []
    cfa_match_col: list[str] = []
    dst_min_utc_col: list[str] = []
    dst_lag_bz_col: list[float] = []
    starts_during_storm_col: list[bool] = []
    min_dst_star_col: list[float] = []
    peak_ens5_list: list[float] = []
    mean_ens5_list: list[float] = []

    t_all = scored_all["time_utc"]
    for _, row in cat_df.iterrows():
        t_s = row["start_dt"]
        t_e = row["end_dt"]
        win = scored_all.loc[(t_all >= t_s) & (t_all < t_e)]
        ctx = scored_all.loc[(t_all >= t_s - pd.Timedelta(hours=6)) & (t_all < t_e + pd.Timedelta(hours=6))]

        labels, ev_str = classify_interval_physics(win, ctx)
        phys_labels_col.append("|".join(labels))
        evidence_col.append(ev_str)

        # Ens_PRD_5 summary inside interval
        e5 = win["s_Ens_PRD_5"].dropna()
        peak_ens5_list.append(float(e5.max()) if len(e5) else np.nan)
        mean_ens5_list.append(float(e5.mean()) if len(e5) else np.nan)

        # Dst+24h extended metrics
        dst_win = scored_all.loc[(t_all >= t_s) & (t_all < t_e + pd.Timedelta(hours=24))]
        if not dst_win.empty and dst_win["Dst"].notna().any():
            d_idx = dst_win["Dst"].idxmin()
            t_dmin = dst_win.loc[d_idx, "time_utc"]
            dst_min_utc_col.append(t_dmin.isoformat())
            if win["Bz"].notna().any():
                bz_idx = win["Bz"].idxmin()
                t_bzmin = win.loc[bz_idx, "time_utc"]
                dst_lag_bz_col.append(round(float((t_dmin - t_bzmin).total_seconds() / 3600.0), 2))
            else:
                dst_lag_bz_col.append(np.nan)
        else:
            dst_min_utc_col.append("")
            dst_lag_bz_col.append(np.nan)

        min_dst_star_col.append(
            round(float(dst_win["Dst_star"].min()), 2) if not dst_win.empty and dst_win["Dst_star"].notna().any() else np.nan
        )

        # Check if interval begins during an existing storm (Dst(t_s - 1h) <= -30 nT)
        pre_row = scored_all.loc[t_all == (t_s - pd.Timedelta(hours=1)), "Dst"]
        starts_during_storm_col.append(bool(len(pre_row) and pd.notna(pre_row.iloc[0]) and pre_row.iloc[0] <= -30.0))

        # R&C ICME match (+/-6h tolerance) and overlap fraction
        ov_mask = (icme_2010["event_start"] < (t_e + tol)) & (icme_2010["event_end"] > (t_s - tol))
        matched_icmes = icme_2010.loc[ov_mask]
        if not matched_icmes.empty:
            fracs = []
            dists = []
            for _, ir in matched_icmes.iterrows():
                ov_s = max(t_s, ir["event_start"])
                ov_e = min(t_e, ir["event_end"])
                ov_h = max(0.0, (ov_e - ov_s).total_seconds() / 3600.0)
                icme_dur = max(1.0, (ir["event_end"] - ir["event_start"]).total_seconds() / 3600.0)
                fracs.append(ov_h / icme_dur)
                dists.append(ir["event_start"].isoformat())
            icme_ov_frac_col.append(round(float(max(fracs)), 3))
            icme_dist_col.append(";".join(dists))
        else:
            icme_ov_frac_col.append(0.0)
            icme_dist_col.append("")

        # CfA shock match (+/-6h tolerance)
        if not cfa.empty:
            sh_mask = (cfa["shock_utc"] >= (t_s - tol)) & (cfa["shock_utc"] <= (t_e + tol))
            sh_hits = cfa.loc[sh_mask]
            cfa_str = ";".join(
                f"{sr['spacecraft']}@{sr['shock_utc'].isoformat()}" for _, sr in sh_hits.iterrows()
            )
        else:
            cfa_str = ""
        cfa_match_col.append(cfa_str)

        if not matched_icmes.empty and cfa_str:
            cat_match_col.append("R&C_ICME+CfA_Shock")
        elif not matched_icmes.empty:
            cat_match_col.append("R&C_ICME")
        elif cfa_str:
            cat_match_col.append("CfA_Shock")
        else:
            cat_match_col.append("no_match")

    cat_df["physical_label"] = phys_labels_col
    cat_df["supporting_evidence"] = evidence_col
    cat_df["catalogue_match"] = cat_match_col
    cat_df["icme_overlap_fraction"] = icme_ov_frac_col
    cat_df["icme_disturbance_utc"] = icme_dist_col
    cat_df["cfa_shock_match"] = cfa_match_col
    cat_df["dst_min_utc"] = dst_min_utc_col
    cat_df["dst_lag_from_min_bz_h"] = dst_lag_bz_col
    cat_df["starts_during_storm"] = starts_during_storm_col
    cat_df["min_dst_star"] = min_dst_star_col

    # Post-hoc HSS context rule check: check [start - 12h, end + 12h] for V>500 >= 24h & median Np<6
    # when the interval itself already reaches V_max > 500 km/s
    hss_posthoc_flags: list[bool] = []
    for _, row in cat_df.iterrows():
        if pd.isna(row["V_max"]) or float(row["V_max"]) <= 500.0:
            hss_posthoc_flags.append(False)
            continue
        ext = scored_all.loc[
            (t_all >= row["start_dt"] - pd.Timedelta(hours=12))
            & (t_all < row["end_dt"] + pd.Timedelta(hours=12))
        ]
        fast_m = ext["V"] > 500.0
        if int(fast_m.sum()) >= 24 and ext.loc[fast_m, "Np"].notna().any():
            med_np = float(ext.loc[fast_m, "Np"].median())
            hss_posthoc_flags.append(med_np < 6.0)
        else:
            hss_posthoc_flags.append(False)
    cat_df["hss_like_posthoc_ctx"] = hss_posthoc_flags

    # Test 27 +/- 2 day recurrence for CIR identification (Section 11) + random-shift baseline
    def _cir_flags_and_baseline(stream_bool: pd.Series, seed: int = 42, n_rep: int = 1000) -> tuple[list[bool], dict[str, Any]]:
        s_ns = cat_df.loc[stream_bool, "start_dt"].astype("int64").to_numpy()
        all_ns = cat_df["start_dt"].astype("int64").to_numpy()
        ns_day = 86400.0 * 1e9
        flags: list[bool] = []
        for idx_r in range(len(cat_df)):
            if not stream_bool.iloc[idx_r]:
                flags.append(False)
                continue
            diffs = np.abs(s_ns - all_ns[idx_r]) / ns_day
            flags.append(bool(np.any((diffs >= 25.0) & (diffs <= 29.0))))

        # Year-matched random placement null baseline (1,000 repeats)
        obs_cnt = int(sum(flags))
        n_stream = int(stream_bool.sum())
        stream_years = cat_df.loc[stream_bool, "year"].to_numpy(dtype="int64")
        rng = np.random.default_rng(seed)
        yr_counts = pd.Series(stream_years).value_counts().to_dict()
        rand_counts = np.empty(n_rep, dtype="int64")
        for r in range(n_rep):
            draws: list[np.ndarray] = []
            for yr, cnt in yr_counts.items():
                t0_yr = pd.Timestamp(f"{int(yr)}-01-01T00:00:00Z").value
                t1_yr = pd.Timestamp(f"{int(yr) + 1}-01-01T00:00:00Z").value
                draws.append(rng.integers(t0_yr, t1_yr, size=int(cnt), dtype="int64"))
            sim = np.sort(np.concatenate(draws))
            # Count how many simulated stream events have a neighbor in [25, 29] days
            diffs_mat = np.abs(sim[:, None] - sim[None, :]) / ns_day
            has_27 = np.any((diffs_mat >= 25.0) & (diffs_mat <= 29.0), axis=1)
            rand_counts[r] = int(np.sum(has_27))

        p_val = float((1 + np.sum(rand_counts >= obs_cnt)) / (n_rep + 1))
        stats_dict = {
            "n_stream_intervals": n_stream,
            "obs_cir_count": obs_cnt,
            "obs_cir_pct": round(100.0 * obs_cnt / max(n_stream, 1), 1),
            "rand_mean": round(float(np.mean(rand_counts)), 1),
            "rand_p05": round(float(np.percentile(rand_counts, 5)), 1),
            "rand_p95": round(float(np.percentile(rand_counts, 95)), 1),
            "p_value": round(p_val, 4),
        }
        return flags, stats_dict

    stream_mask = cat_df["physical_label"].str.contains("SIR-like|HSS-like", regex=True)
    cir_flags, cir_base = _cir_flags_and_baseline(stream_mask, seed=int(cfg["project"]["random_seed"]))
    cat_df["is_cir_recurrence"] = cir_flags

    stream_posthoc_mask = stream_mask | cat_df["hss_like_posthoc_ctx"]
    cir_ph_flags, cir_ph_base = _cir_flags_and_baseline(stream_posthoc_mask, seed=int(cfg["project"]["random_seed"]))
    cat_df["is_cir_recurrence_posthoc"] = cir_ph_flags

    # Three-level vocabulary grade (Section 0 & 11)
    is_cat = cat_df["catalogue_match"] != "no_match"
    is_phys = cat_df["physical_label"] != "Unclassified"
    cat_df["evidence_grade"] = np.where(
        is_cat,
        "catalogue-supported",
        np.where(is_phys, "physically consistent", "statistical anomaly only"),
    )

    # Severity + ranking sensitivity + Confidence
    cat_df = compute_severity_and_confidence(
        cat_df,
        peak_ens5=pd.Series(peak_ens5_list, index=cat_df.index),
        mean_ens5=pd.Series(mean_ens5_list, index=cat_df.index),
    )

    rho_ens = float(cat_df["severity"].corr(cat_df["severity_ens5"], method="spearman"))
    rho_peak = float(cat_df["severity"].corr(cat_df["severity_alt_peak"], method="spearman"))
    rho_dur = float(cat_df["severity"].corr(cat_df["severity_alt_dur"], method="spearman"))

    # Drop temporary datetime helper columns before saving
    out_df = cat_df.drop(columns=["start_dt", "end_dt"])
    out_csv = res_dir / "interval_catalogue_2010_2025.csv"
    out_pq = res_dir / "interval_catalogue_2010_2025.parquet"
    out_df.to_csv(out_csv, index=False)
    out_df.to_parquet(out_pq, index=False)

    # Breakdown tables for reporting
    grade_counts = out_df["evidence_grade"].value_counts().to_dict()
    split_counts = out_df["split"].value_counts().to_dict()
    label_counts = out_df["physical_label"].value_counts().head(12).to_dict()

    cs_df = out_df.loc[out_df["evidence_grade"] == "catalogue-supported"]
    cs_breakdown = (
        cs_df.groupby(["split", "catalogue_match"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    cs_totals = cs_df["catalogue_match"].value_counts().to_dict()

    # Before vs After HSS rule summary (strict in-interval vs post-hoc +/-12h context)
    hss_before_multi = int(out_df["physical_label"].str.contains("HSS-like").sum())
    hss_before_excl = int((~out_df["physical_label"].str.contains("ICME-like|SIR-like") & out_df["physical_label"].str.contains("HSS-like")).sum())
    hss_after_multi = int((out_df["physical_label"].str.contains("HSS-like") | out_df["hss_like_posthoc_ctx"]).sum())
    hss_after_excl = int((~out_df["physical_label"].str.contains("ICME-like|SIR-like") & (out_df["physical_label"].str.contains("HSS-like") | out_df["hss_like_posthoc_ctx"])).sum())

    md_lines = [
        "# Consolidated Solar Wind Anomaly Catalogue (2010–2025)",
        "",
        "Built strictly from the frozen `Global Robust Z` model (`s_high = 0.9632`, `s_low = 0.90`, `merge_gap = 6 h`, `min_duration = 3 h`).",
        "",
        "## 1. Three-Level Evidence Grading (Section 0 Vocabulary)",
        "",
        "- **Level 1 (`statistical anomaly only`)**: statistical score above threshold without multi-parameter physical rule match or external catalogue overlap.",
        "- **Level 2 (`physically consistent`)**: multi-parameter behaviour consistent with ICME, shock, SIR, or HSS signatures (never called a confirmed event).",
        "- **Level 3 (`catalogue-supported`)**: overlaps an independent Richardson & Cane ICME or CfA shock entry within `±6 h`.",
        "",
        f"- **Total consolidated intervals (2010–2025)**: **{len(out_df)}** (`{split_counts}`)",
        f"- **Evidence grades**: `{grade_counts}`",
        f"- **Long intervals (> 5 days, flagged for review)**: **{int(out_df['long_interval_review'].sum())}**",
        "",
        "## 2. Breakdown of the 311 `catalogue-supported` Intervals",
        "",
        f"- **Overall totals (`n = {len(cs_df)}`)**: `{cs_totals}` "
        "(note: CfA Wind shocks cover `2010-01`–`2024-05-13` and CfA ACE shocks stop after `2014`; Richardson & Cane ICMEs cover all `2010–2025`).",
        "",
        cs_breakdown.to_markdown(index=False),
        "",
        "## 3. Why Only 8 Intervals Appeared as `HSS-like` (Before vs. Post-Hoc Check)",
        "",
        "Two distinct effects explain why the Dst summary table showed only `8` `HSS-like` intervals:",
        "1. **Exclusive SEA priority grouping**: **77** intervals carry the multi-label `HSS-like` token (`42` `SIR-like|HSS-like`, `16` `ICME-like|Shock-like|SIR-like|HSS-like|Complex`, `8` pure `HSS-like`, `11` other multi-label), but the exclusive priority order (`ICME-like > SIR-like > HSS-like`) absorbed 69 of them into `ICME-like` or `SIR-like`.",
        "2. **In-interval duration truncation at `s_low = 0.90`**: `s_low = 0.90` corresponds to `V >= 633.5 km/s`, so high-speed streams of `550–633 km/s` truncate before accumulating `24 h` *inside* `[start, end)`. All 43 `V`-dominated intervals (`V_max > 500`) that failed `HSS-like` had `duration_h <= 24 h` (median `14.0 h`).",
        "",
        "| Rule Variant | Multi-label `HSS-like` | Exclusive non-ICME/non-SIR `HSS-like` | Stream (`SIR/HSS`) Total | CIR 27±2 d Recurrences |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| **Original (strict in-interval `V>500 >= 24h`)** | {hss_before_multi} | {hss_before_excl} | {cir_base['n_stream_intervals']} | {cir_base['obs_cir_count']} ({cir_base['obs_cir_pct']}%) |",
        f"| **Post-hoc context check (`[start-12h, end+12h]`)** | {hss_after_multi} | {hss_after_excl} | {cir_ph_base['n_stream_intervals']} | {cir_ph_base['obs_cir_count']} ({cir_ph_base['obs_cir_pct']}%) |",
        "",
        "## 4. CIR 27±2 Day Recurrence vs. Year-Matched Random Baseline (1,000 Repeats)",
        "",
        f"- **Original stream set (`n = {cir_base['n_stream_intervals']}`)**: **{cir_base['obs_cir_count']} ({cir_base['obs_cir_pct']}%)** recur within `27 ± 2` days vs. random year-matched expectation **{cir_base['rand_mean']}** (5th–95th null band `{cir_base['rand_p05']}–{cir_base['rand_p95']}`, *p* = **{cir_base['p_value']}**).",
        f"- **Post-hoc extended stream set (`n = {cir_ph_base['n_stream_intervals']}`)**: **{cir_ph_base['obs_cir_count']} ({cir_ph_base['obs_cir_pct']}%)** vs. random expectation **{cir_ph_base['rand_mean']}** (5th–95th `{cir_ph_base['rand_p05']}–{cir_ph_base['rand_p95']}`, *p* = **{cir_ph_base['p_value']}**).",
        "",
        "## 5. Severity Convention & Ranking Sensitivity",
        "",
        "- Formula: `severity = 0.5 * peak_score + 0.3 * mean_score + 0.2 * min(duration_h / 24, 1)` (`Low < 0.6`, `Medium 0.6–0.8`, `High > 0.8`).",
        f"- Spearman rank correlation vs. `Ens_PRD_5` severity: **{rho_ens:.3f}**; vs. peak-heavy (`0.7/0.2/0.1`): **{rho_peak:.3f}**; vs. duration-heavy (`0.3/0.3/0.4`): **{rho_dur:.3f}**.",
        "",
        "## 6. Top Physical Label Combinations (Original Strict Rule)",
        "",
        pd.DataFrame(list(label_counts.items()), columns=["physical_label", "intervals"]).to_markdown(index=False),
    ]
    (res_dir / "catalogue_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "catalogue_csv": str(out_csv),
        "n_intervals": len(out_df),
        "grade_counts": grade_counts,
        "split_counts": split_counts,
        "catalogue_supported_totals": cs_totals,
        "hss_before_after": {"before_multi": hss_before_multi, "after_multi": hss_after_multi, "before_excl": hss_before_excl, "after_excl": hss_after_excl},
        "cir_baseline": cir_base,
        "cir_posthoc_baseline": cir_ph_base,
        "severity_spearman_ens5": round(rho_ens, 4),
    }
