"""Preprocessing, quality control, UTC alignment, and data-quality reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.features import engineer_features

OMNI_DATA_COLS = [
    "sc_imf",
    "sc_plasma",
    "n_imf",
    "n_plasma",
    "B",
    "Bz",
    "Tp",
    "Np",
    "V",
    "Pdyn_omni",
    "dst_omni",
]

DST_VERSION_MAP = {
    2: "final",
    1: "provisional",
    0: "real-time",
}


def parse_omni2_file(path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """Parse one annual OMNI2 fixed-width/whitespace ASCII file using 1-based word numbers."""
    omni_cfg = cfg["sources"]["omni2"]
    cols_1b: dict[str, int] = omni_cfg["columns_1based"]
    fills: dict[str, float] = omni_cfg["fill_values"]

    ordered_names = list(cols_1b.keys())
    usecols = [cols_1b[name] - 1 for name in ordered_names]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        usecols=usecols,
        names=ordered_names,
        engine="c",
    )

    # Convert fill values to NaN per column before timestamp/type conversion
    for col, fill_val in fills.items():
        if col in df.columns:
            numeric_col = pd.to_numeric(df[col], errors="coerce").astype("float64")
            is_fill = np.isclose(numeric_col, float(fill_val), rtol=0.0, atol=1e-6)
            df[col] = numeric_col.mask(is_fill, np.nan)

    # Build UTC hour-start timestamps from (year, doy, hour)
    year_int = df["year"].astype("int64")
    doy_int = df["doy"].astype("int64")
    hour_int = df["hour"].astype("int64")
    dates = pd.to_datetime(year_int * 1000 + doy_int, format="%Y%j", utc=True)
    df["time_utc"] = (dates + pd.to_timedelta(hour_int, unit="h")).dt.as_unit("ns")

    keep_cols = ["time_utc"] + [c for c in OMNI_DATA_COLS if c in df.columns]
    return df[keep_cols]


def deduplicate_timestamps(df: pd.DataFrame, value_cols: list[str]) -> tuple[pd.DataFrame, int]:
    """
    Sort by time_utc, drop exact duplicate rows, and fail on conflicting duplicates.

    Returns (deduplicated_df, n_exact_duplicates_dropped).
    """
    sorted_df = df.sort_values("time_utc").reset_index(drop=True)
    dup_mask = sorted_df.duplicated(subset=["time_utc"], keep=False)
    if not dup_mask.any():
        return sorted_df, 0

    dup_rows = sorted_df.loc[dup_mask]
    for ts, grp in dup_rows.groupby("time_utc"):
        for col in value_cols:
            if col not in grp.columns:
                continue
            vals = grp[col].dropna()
            if len(vals) > 1 and vals.nunique() > 1:
                raise ValueError(
                    f"Conflicting duplicate values at {ts} for column '{col}': {vals.tolist()}"
                )
            # Also conflict if one row has NaN and another has a value? Exact duplicate means identical row.
            if grp[col].isna().any() and grp[col].notna().any():
                raise ValueError(
                    f"Conflicting duplicate (NaN vs value) at {ts} for column '{col}'."
                )

    before = len(sorted_df)
    deduped = sorted_df.drop_duplicates(subset=["time_utc"], keep="first").reset_index(drop=True)
    return deduped, before - len(deduped)


def align_wdc_hour_1_24(
    dates: pd.Series,
    hours_1_to_24: pd.Series,
) -> pd.Series:
    """
    Convert WDC Dst convention (hour 1..24 ending at HH:00) to hour-start 0..23 UTC.
    """
    base = pd.to_datetime(dates, utc=True).dt.normalize()
    hrs = pd.to_numeric(hours_1_to_24, errors="raise").astype("int64") - 1
    if ((hrs < 0) | (hrs > 23)).any():
        raise ValueError("WDC hours must be in 1..24.")
    return (base + pd.to_timedelta(hrs, unit="h")).dt.as_unit("ns")


def parse_kyoto_hapi_dst(csv_path: Path, fill_value: int = 99999) -> pd.DataFrame:
    """
    Parse Kyoto HAPI hour_dst CSV (center timestamps HH:29:30Z -> hour start HH:00:00Z).
    """
    raw = pd.read_csv(csv_path, header=None, names=["time_str", "dst_raw", "version_code"])
    ts = pd.to_datetime(raw["time_str"], utc=True).dt.floor("h").dt.as_unit("ns")
    dst_num = pd.to_numeric(raw["dst_raw"], errors="coerce").astype("float64")
    dst_num = dst_num.mask(np.isclose(dst_num, float(fill_value), atol=1e-6), np.nan)

    ver_code = pd.to_numeric(raw["version_code"], errors="coerce").fillna(-1).astype("int64")
    major = ver_code // 10
    dst_version = major.map(DST_VERSION_MAP).fillna("real-time")

    out = pd.DataFrame({"time_utc": ts, "Dst": dst_num, "dst_version": dst_version})
    out, _ = deduplicate_timestamps(out, ["Dst", "dst_version"])
    return out


def apply_physical_and_plausibility_checks(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Apply physical validity checks and wide plausibility flags without deleting extremes.

    Physically impossible values (V, Np, Tp, B <= 0 or |Bz| > B + tol) become NaN.
    Wide plausibility extremes and low OMNI point counts set qc_flag=True and remain intact.
    """
    out = df.copy()
    prep = cfg["preprocessing"]
    tol = float(prep["bz_round_tolerance_nt"])
    limits = prep["plausibility_limits"]
    low_imf = int(prep["low_count_imf_threshold"])
    low_pl = int(prep["low_count_plasma_threshold"])

    counts: dict[str, int] = {}

    # Positivity checks
    for col in ["V", "Np", "Tp", "B"]:
        bad = out[col].notna() & (out[col] <= 0.0)
        counts[f"impossible_nonpositive_{col}"] = int(bad.sum())
        out.loc[bad, col] = np.nan

    # |Bz| <= |B| beyond rounding tolerance
    bz_gt_b = out["B"].notna() & out["Bz"].notna() & (out["Bz"].abs() > (out["B"] + tol))
    counts["impossible_abs_bz_gt_b"] = int(bz_gt_b.sum())
    out.loc[bz_gt_b, "Bz"] = np.nan

    # Wide plausibility flags (keep values; flag for manual review)
    reasons = pd.Series("", index=out.index, dtype="object")

    def _add_flag(mask: pd.Series, label: str) -> None:
        counts[f"flag_{label}"] = int(mask.sum())
        nonlocal reasons
        reasons = np.where(
            mask,
            np.where(reasons == "", label, reasons + ";" + label),
            reasons,
        )

    _add_flag(out["V"].notna() & (out["V"] < float(limits["V_min"])), "V_below_200")
    _add_flag(out["V"].notna() & (out["V"] > float(limits["V_max"])), "V_above_2500")
    _add_flag(out["Np"].notna() & (out["Np"] > float(limits["Np_max"])), "Np_above_200")
    _add_flag(out["B"].notna() & (out["B"] > float(limits["B_max"])), "B_above_100")
    _add_flag(out["n_imf"].notna() & (out["n_imf"] < low_imf), "low_n_imf")
    _add_flag(out["n_plasma"].notna() & (out["n_plasma"] < low_pl), "low_n_plasma")

    out["qc_reason"] = pd.Series(reasons, index=out.index, dtype="string")
    out["qc_flag"] = out["qc_reason"] != ""
    out["plasma_missing"] = (out["Np"].isna() | out["Tp"].isna() | out["V"].isna()) & out["B"].notna()

    return out, counts


def assign_splits(time_utc: pd.Series, cfg: dict[str, Any]) -> pd.Series:
    """Assign chronological fit (2010-2019), tune (2020-2022), and test (2023-2025) labels."""
    p = cfg["periods"]
    fit_end = pd.Timestamp(p["fit_end"])
    tune_end = pd.Timestamp(p["tune_end"])

    labels = np.where(
        time_utc <= fit_end,
        "fit",
        np.where(time_utc <= tune_end, "tune", "test"),
    )
    return pd.Categorical(labels, categories=["fit", "tune", "test"], ordered=True)


def compute_gap_stats(series: pd.Series) -> dict[str, Any]:
    """Summarize missingness fraction and gap-length distribution for a Series."""
    is_na = series.isna()
    n_total = len(series)
    n_missing = int(is_na.sum())
    if n_missing == 0:
        return {
            "missing_count": 0,
            "missing_pct": 0.0,
            "n_gaps": 0,
            "max_gap_h": 0,
            "gaps_1_2h": 0,
            "gaps_3_6h": 0,
            "gaps_7_24h": 0,
            "gaps_gt_24h": 0,
        }

    grp = (is_na != is_na.shift(fill_value=False)).cumsum()
    gap_lengths = is_na[is_na].groupby(grp[is_na]).size()
    return {
        "missing_count": n_missing,
        "missing_pct": round(100.0 * n_missing / n_total, 3),
        "n_gaps": int(len(gap_lengths)),
        "max_gap_h": int(gap_lengths.max()),
        "gaps_1_2h": int((gap_lengths <= 2).sum()),
        "gaps_3_6h": int(((gap_lengths >= 3) & (gap_lengths <= 6)).sum()),
        "gaps_7_24h": int(((gap_lengths >= 7) & (gap_lengths <= 24)).sum()),
        "gaps_gt_24h": int((gap_lengths > 24).sum()),
    }


def compute_intense_storm_missingness(
    df: pd.DataFrame,
    dst_threshold: float = -100.0,
    window_hours: int = 24,
    episode_gap_hours: int = 48,
) -> pd.DataFrame:
    """
    For every distinct intense storm episode (Dst <= dst_threshold), compute missingness %
    for V, Np, Tp, B, and Bz from -window_hours to +window_hours around the minimum Dst.
    """
    intense = df.loc[df["Dst"] <= dst_threshold].copy()
    if intense.empty:
        return pd.DataFrame()

    intense["episode_id"] = (
        intense["time_utc"].diff() > pd.Timedelta(hours=episode_gap_hours)
    ).cumsum() + 1

    rows: list[dict[str, Any]] = []
    for ep_id, grp in intense.groupby("episode_id"):
        idx_min = grp["Dst"].idxmin()
        t_min = df.loc[idx_min, "time_utc"]
        win = df.loc[
            (df["time_utc"] >= t_min - pd.Timedelta(hours=window_hours))
            & (df["time_utc"] <= t_min + pd.Timedelta(hours=window_hours))
        ]
        rec: dict[str, Any] = {
            "episode": int(ep_id),
            "split": str(df.loc[idx_min, "split"]),
            "t_min_utc": t_min.isoformat(),
            "min_dst_nt": float(df.loc[idx_min, "Dst"]),
            "hours_le_threshold": int(len(grp)),
            "window_hours": int(len(win)),
        }
        for col in ["V", "Np", "Tp", "B", "Bz"]:
            rec[f"{col}_miss_pct"] = round(float(100.0 * win[col].isna().mean()), 2)
        rows.append(rec)

    return pd.DataFrame(rows)


def compute_dst_alignment(df: pd.DataFrame) -> dict[str, Any]:
    """Cross-check Kyoto Dst against OMNI word 41 overall and by dst_version."""
    both = df["Dst"].notna() & df["dst_omni"].notna()
    diff = (df.loc[both, "Dst"] - df.loc[both, "dst_omni"]).abs()
    summary: dict[str, Any] = {
        "compared_hours": int(both.sum()),
        "exact_match_hours": int((diff == 0).sum()),
        "mae_nt": round(float(diff.mean()), 4) if len(diff) else None,
        "max_abs_diff_nt": float(diff.max()) if len(diff) else None,
        "by_version": {},
    }
    for ver in ["final", "provisional", "real-time"]:
        sub_mask = both & (df["dst_version"] == ver)
        if not sub_mask.any():
            continue
        sub_diff = (df.loc[sub_mask, "Dst"] - df.loc[sub_mask, "dst_omni"]).abs()
        ver_rows = df.loc[df["dst_version"] == ver, "time_utc"]
        summary["by_version"][ver] = {
            "hours": int((df["dst_version"] == ver).sum()),
            "start_utc": ver_rows.min().isoformat(),
            "end_utc": ver_rows.max().isoformat(),
            "compared_hours": int(sub_mask.sum()),
            "exact_match_hours": int((sub_diff == 0).sum()),
            "mae_nt": round(float(sub_diff.mean()), 4),
            "max_abs_diff_nt": float(sub_diff.max()),
        }
    return summary


def write_quality_report(
    df: pd.DataFrame,
    qc_counts: dict[str, int],
    n_exact_dups: int,
    dst_align: dict[str, Any],
    out_md: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Generate markdown and JSON data-quality reports."""
    params = ["V", "Np", "Tp", "B", "Bz", "Dst"]
    gap_stats = {p: compute_gap_stats(df[p]) for p in params}

    yearly_missing = (
        df.assign(year=df["time_utc"].dt.year)
        .groupby("year")[params]
        .apply(lambda g: (g.isna().mean() * 100.0).round(2))
    )
    split_missing = (
        df.groupby("split", observed=True)[params]
        .apply(lambda g: (g.isna().mean() * 100.0).round(2))
    )

    valid_plasma = df.loc[df["V"].notna() & df["Np"].notna() & df["Tp"].notna(), "time_utc"]
    valid_imf = df.loc[df["B"].notna() & df["Bz"].notna(), "time_utc"]

    summary: dict[str, Any] = {
        "n_rows": len(df),
        "start_utc": df["time_utc"].min().isoformat(),
        "end_utc": df["time_utc"].max().isoformat(),
        "exact_duplicates_dropped": n_exact_dups,
        "latest_valid_plasma_utc": valid_plasma.max().isoformat() if len(valid_plasma) else None,
        "latest_valid_imf_utc": valid_imf.max().isoformat() if len(valid_imf) else None,
        "is_interp_hours": int(df["is_interp"].sum()),
        "plasma_missing_hours": int(df["plasma_missing"].sum()),
        "qc_flagged_hours": int(df["qc_flag"].sum()),
        "qc_counts": qc_counts,
        "gap_stats": gap_stats,
        "dst_alignment": dst_align,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    lines = [
        "# Phase 1 Data Quality Report",
        "",
        f"- **Hourly grid**: `{summary['start_utc']}` to `{summary['end_utc']}` (**{summary['n_rows']:,}** hours)",
        f"- **Exact duplicates dropped**: {n_exact_dups}",
        f"- **Latest valid plasma hour**: `{summary['latest_valid_plasma_utc']}`",
        f"- **Latest valid IMF hour**: `{summary['latest_valid_imf_utc']}`",
        f"- **Rows with 1–2 h interpolation (for delta/rolling features only)**: {summary['is_interp_hours']:,} ({100*summary['is_interp_hours']/len(df):.2f}%)",
        f"- **Rows with plasma missing while IMF B present (`plasma_missing`)**: {summary['plasma_missing_hours']:,} ({100*summary['plasma_missing_hours']/len(df):.2f}%)",
        f"- **Rows flagged for review (`qc_flag`)**: {summary['qc_flagged_hours']:,}",
        "",
        "## 1. Missingness and Gap-Length Distribution",
        "",
        "| Parameter | Missing Hours | Missing % | # Gaps | Max Gap (h) | 1–2 h | 3–6 h | 7–24 h | >24 h |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in params:
        gs = gap_stats[p]
        lines.append(
            f"| {p} | {gs['missing_count']:,} | {gs['missing_pct']:.2f}% | {gs['n_gaps']:,} | "
            f"{gs['max_gap_h']:,} | {gs['gaps_1_2h']:,} | {gs['gaps_3_6h']:,} | "
            f"{gs['gaps_7_24h']:,} | {gs['gaps_gt_24h']:,} |"
        )

    lines.extend(["", "## 2. Missingness (%) by Chronological Split", ""])
    lines.append(split_missing.to_markdown())

    lines.extend(["", "## 3. Missingness (%) by Year", ""])
    lines.append(yearly_missing.to_markdown())

    lines.extend(["", "## 4. Physical Validity and Plausibility Checks", ""])
    lines.append("| Check | Count | Action |")
    lines.append("| --- | ---: | --- |")
    for k, v in qc_counts.items():
        action = "Set to NaN (physically impossible)" if k.startswith("impossible_") else "Kept raw value, set qc_flag=True"
        lines.append(f"| `{k}` | {v:,} | {action} |")

    lines.extend(
        [
            "",
            "## 5. Kyoto Dst Version Boundaries and OMNI2 Word 41 Alignment",
            "",
            f"- Compared hours: **{dst_align['compared_hours']:,}** | Exact matches: **{dst_align['exact_match_hours']:,}** | "
            f"Overall MAE: **{dst_align['mae_nt']} nT** | Max |diff|: **{dst_align['max_abs_diff_nt']} nT**",
            "",
            "| Dst Version | Hours | Start UTC | End UTC | Exact Matches | MAE (nT) | Max |diff| (nT) |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for ver, info in dst_align["by_version"].items():
        lines.append(
            f"| {ver} | {info['hours']:,} | `{info['start_utc']}` | `{info['end_utc']}` | "
            f"{info['exact_match_hours']:,} / {info['compared_hours']:,} | {info['mae_nt']:.4f} | {info['max_abs_diff_nt']:.1f} |"
        )

    storm_df = compute_intense_storm_missingness(df)
    storm_csv = out_md.parent / "intense_storm_missingness.csv"
    storm_df.to_csv(storm_csv, index=False)
    lines.extend(
        [
            "",
            "## 6. Intense Storm (Dst <= -100 nT) Data-Completeness Audit (+/-24 h around Dst Min)",
            "",
            f"- Distinct intense storm episodes (48 h separation): **{len(storm_df)}** "
            f"(saved to `{storm_csv.name}`)",
            "",
            storm_df.to_markdown(index=False),
            "",
            "## 7. Known Reference Catalogue Coverage Limitations",
            "",
            "- **CfA Interplanetary Shock Database (Wind & ACE)**: Downloaded `wi_2010.html`–`wi_2024.html` "
            "(230 Wind shocks, `2010-01-11` to `2024-05-13`) and `ac_master_2010.html`–`ac_master_2014.html` "
            "(20 ACE shocks, stopping after 2014). Wind shocks do not cover late 2024–2025, and ACE shocks do not cover 2015–2025.",
            "- **Helsinki IPShocks (`ipshocks.fi` / `ipshocks.helsinki.fi`)**: The `ipshocks.fi` domain no longer "
            "hosts the Helsinki shock database, and `ipshocks.helsinki.fi` timed out when probed; therefore no Helsinki shock list is available.",
            "- **Grandin et al. (2019) HSS/SIR list**: Covers 1995–2017 only (absent for 2018–2025).",
            "- **Impact / Mitigation**: Richardson & Cane's ICME list covers the full 2010–2025 study period (`Revised July 23, 2026`), "
            "whereas external shock and SIR/HSS lists are incomplete. Phase 4 interpretation must apply the written Section 11 physical rules "
            "(plus 1-min OMNI HRO inspection for shocks) and must not treat absence from the CfA shock list in uncovered periods (e.g. 2024-06 to 2025-12) as evidence against a shock.",
        ]
    )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_preprocessing(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute full Phase 1 preprocessing from raw files to Parquet + quality report."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    proc_dir = Path(cfg["_resolved_paths"]["processed_dir"])
    res_dir = Path(cfg["_resolved_paths"]["results_dir"])

    omni_cfg = cfg["sources"]["omni2"]
    omni_dir = raw_dir / "omni2"

    frames = []
    for year in omni_cfg["years"]:
        fpath = omni_dir / omni_cfg["file_template"].format(year=year)
        frames.append(parse_omni2_file(fpath, cfg))
    omni_raw = pd.concat(frames, ignore_index=True)

    omni_dedup, n_dups = deduplicate_timestamps(omni_raw, OMNI_DATA_COLS)

    # Complete hourly UTC grid
    full_grid = pd.date_range(
        start=pd.Timestamp(cfg["periods"]["start_utc"]),
        end=pd.Timestamp(cfg["periods"]["end_utc"]),
        freq="1h",
        tz="UTC",
    ).as_unit("ns")
    grid_df = pd.DataFrame({"time_utc": full_grid})

    merged = grid_df.merge(omni_dedup, on="time_utc", how="left")

    # Left-join Kyoto Dst
    dst_cfg = cfg["sources"]["kyoto_dst"]
    dst_csv = raw_dir / "dst" / f"{dst_cfg['dataset_id']}_2010_2025.csv"
    dst_df = parse_kyoto_hapi_dst(dst_csv, fill_value=int(dst_cfg["fill_value"]))
    merged = merged.merge(dst_df, on="time_utc", how="left")

    # Enforce nullable Int16 for point counts and spacecraft IDs
    for int_col in ["n_imf", "n_plasma", "sc_imf", "sc_plasma"]:
        if int_col in merged.columns:
            merged[int_col] = merged[int_col].round().astype("Int16")

    # Physical & plausibility checks
    checked, qc_counts = apply_physical_and_plausibility_checks(merged, cfg)

    # Chronological splits & categorical types
    checked["split"] = assign_splits(checked["time_utc"], cfg)
    checked["dst_version"] = pd.Categorical(
        checked["dst_version"].fillna("real-time"),
        categories=["final", "provisional", "real-time"],
        ordered=False,
    )

    # Compute trailing-only features
    featured = engineer_features(checked, cfg)

    # Reorder schema columns cleanly (Section 4.4 first, then additional engineered cols)
    primary_schema = [
        "time_utc",
        "V",
        "Np",
        "Tp",
        "B",
        "Bz",
        "Pdyn",
        "Tp_Texp",
        "dV",
        "std6_B",
        "std6_Bz",
        "Ey",
        "Dst",
        "n_imf",
        "n_plasma",
        "is_interp",
        "plasma_missing",
        "qc_flag",
        "dst_version",
        "split",
    ]
    extra_cols = [c for c in featured.columns if c not in primary_schema]
    final_df = featured[primary_schema + extra_cols]

    proc_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = proc_dir / "omni_hourly.parquet"
    final_df.to_parquet(parquet_path, index=False)

    dst_align = compute_dst_alignment(final_df)
    summary = write_quality_report(
        final_df,
        qc_counts=qc_counts,
        n_exact_dups=n_dups,
        dst_align=dst_align,
        out_md=res_dir / "data_quality_report.md",
        out_json=res_dir / "data_quality_summary.json",
    )

    return {
        "parquet_path": str(parquet_path),
        "report_path": str(res_dir / "data_quality_report.md"),
        "summary": summary,
    }


def preprocess_hro_window(
    asc_path: Path,
    start_utc: str,
    end_utc: str,
) -> pd.DataFrame:
    """
    Parse a 1-minute OMNI HRO ASCII file for a bounded case-study window.

    Keeps percent_interp and timeshift_sec quality fields per Section 4.1.
    """
    # 1-based word indices from hroformat.txt:
    # 1:Year, 2:Day, 3:Hour, 4:Min, 7:n_imf, 8:n_plasma, 9:pct_interp, 10:timeshift,
    # 14:|B|, 19:Bz_GSM, 22:V, 26:Np, 27:Tp, 28:Pdyn, 42:SYM/H
    usecols = [0, 1, 2, 3, 6, 7, 8, 9, 13, 18, 21, 25, 26, 27, 41]
    names = [
        "year",
        "doy",
        "hour",
        "minute",
        "n_imf",
        "n_plasma",
        "percent_interp",
        "timeshift_sec",
        "B",
        "Bz",
        "V",
        "Np",
        "Tp",
        "Pdyn",
        "sym_h",
    ]
    fills = {
        "n_imf": 999,
        "n_plasma": 999,
        "percent_interp": 999,
        "timeshift_sec": 999999,
        "B": 9999.99,
        "Bz": 9999.99,
        "V": 99999.9,
        "Np": 999.99,
        "Tp": 9999999.0,
        "Pdyn": 99.99,
        "sym_h": 99999,
    }

    df = pd.read_csv(asc_path, sep=r"\s+", header=None, usecols=usecols, names=names, engine="c")
    dates = pd.to_datetime(df["year"].astype("int64") * 1000 + df["doy"].astype("int64"), format="%Y%j", utc=True)
    df["time_utc"] = (
        dates
        + pd.to_timedelta(df["hour"].astype("int64"), unit="h")
        + pd.to_timedelta(df["minute"].astype("int64"), unit="m")
    ).dt.as_unit("ns")

    t0 = pd.Timestamp(start_utc)
    t1 = pd.Timestamp(end_utc)
    df = df.loc[(df["time_utc"] >= t0) & (df["time_utc"] <= t1)].copy()

    for col, fv in fills.items():
        num = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df[col] = num.mask(np.isclose(num, float(fv), atol=1e-4), np.nan)

    return df.sort_values("time_utc").reset_index(drop=True)
