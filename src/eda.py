"""Phase 2 Exploratory Data Analysis strictly on fit (2010-2019) and tune (2020-2022)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from src.config import load_config
from src.features import compute_texp_1e3k


def _assert_no_test_leakage(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Hard guard ensuring locked 2023-2025 test data is never touched in Phase 2."""
    test_start = pd.Timestamp(cfg["periods"]["test_start"])
    if (df["time_utc"] >= test_start).any() or (df["split"] == "test").any():
        raise AssertionError("Leakage guard triggered: test split (2023-2025) must not enter Phase 2!")


def _compute_acf(series: pd.Series, max_lag_hours: int = 960) -> np.ndarray:
    """Compute sample autocorrelation for lags 0..max_lag_hours handling NaNs pairwise."""
    arr = series.to_numpy(dtype="float64")
    valid = np.isfinite(arr)
    mean = np.nanmean(arr)
    centered = np.where(valid, arr - mean, 0.0)
    var = np.sum(centered[valid] ** 2)
    acf = np.ones(max_lag_hours + 1, dtype="float64")
    if var <= 0.0:
        return acf
    for lag in range(1, max_lag_hours + 1):
        v_mask = valid[:-lag] & valid[lag:]
        if not np.any(v_mask):
            acf[lag] = np.nan
            continue
        num = np.sum(centered[:-lag][v_mask] * centered[lag:][v_mask])
        den = np.sqrt(np.sum(centered[:-lag][v_mask] ** 2) * np.sum(centered[lag:][v_mask] ** 2))
        acf[lag] = num / den if den > 0 else np.nan
    return acf


def _effective_sample_size(n_valid: int, acf: np.ndarray) -> float:
    """Compute Bartlett-style effective sample size N_eff = N / (1 + 2 * sum_{k>=1} r_k until <= 0)."""
    pos_sum = 0.0
    for val in acf[1:]:
        if not np.isfinite(val) or val <= 0.0:
            break
        pos_sum += float(val)
    return float(n_valid) / (1.0 + 2.0 * pos_sum)


def run_eda(config_path: str | Path | None = None) -> dict[str, Any]:
    """Generate all Section 5 EDA figures and the normal-conditions summary (2010-2022 only)."""
    cfg = load_config(config_path)
    proc_dir = Path(cfg["_resolved_paths"]["processed_dir"])
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    res_dir = Path(cfg["_resolved_paths"]["results_dir"])
    eda_dir = res_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_parquet(proc_dir / "omni_hourly.parquet")
    df = full_df.loc[full_df["split"].isin(["fit", "tune"])].copy().reset_index(drop=True)
    _assert_no_test_leakage(df, cfg)

    sns.set_theme(style="whitegrid", context="notebook")
    params = ["V", "Np", "Tp", "B", "Bz"]
    units = {"V": "km/s", "Np": "cm^-3", "Tp": "K", "B": "nT", "Bz": "nT"}

    # 1a. Five-panel full 2010-2022 overview (daily median + hourly envelope for readability)
    daily = df.set_index("time_utc")[params].resample("1D").median()
    fig, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=True)
    for ax, col in zip(axes, params):
        ax.plot(df["time_utc"], df[col], color="#90a4ae", linewidth=0.35, alpha=0.45, label="Hourly")
        ax.plot(daily.index, daily[col], color="#0d47a1", linewidth=0.9, label="Daily median")
        ax.set_ylabel(f"{col}\n({units[col]})")
        if col == "Bz":
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.7)
    axes[0].legend(loc="upper right", ncol=2, frameon=True)
    axes[0].set_title("Solar Wind Primary Parameters (2010–2022: Fit + Tune Only)")
    axes[-1].set_xlabel("UTC Time")
    fig.tight_layout()
    fig.savefig(eda_dir / "01_timeseries_2010_2022.png", dpi=150)
    plt.close(fig)

    # 1b. Event zoom: March 2015 St Patrick's Day storm (fit period)
    zoom = df.loc[
        (df["time_utc"] >= pd.Timestamp("2015-03-16T00:00:00Z"))
        & (df["time_utc"] <= pd.Timestamp("2015-03-20T00:00:00Z"))
    ]
    fig, axes = plt.subplots(6, 1, figsize=(12, 11), sharex=True)
    for ax, col in zip(axes[:5], params):
        ax.plot(zoom["time_utc"], zoom[col], color="#1565c0", linewidth=1.2)
        ax.set_ylabel(f"{col}\n({units[col]})")
        if col == "Bz":
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.7)
    axes[5].plot(zoom["time_utc"], zoom["Dst"], color="#b71c1c", linewidth=1.3)
    axes[5].axhline(-100.0, color="black", linestyle=":", linewidth=0.8)
    axes[5].set_ylabel("Dst\n(nT)")
    axes[0].set_title("Event Zoom: March 2015 St Patrick's Day Storm (Fit Period)")
    axes[-1].set_xlabel("UTC Time")
    fig.tight_layout()
    fig.savefig(eda_dir / "01b_timeseries_st_patricks_2015.png", dpi=150)
    plt.close(fig)

    # Interactive Plotly zoomable series (daily median + hourly Dst for snappy browser rendering)
    pfig = make_subplots(rows=6, cols=1, shared_xaxes=True, subplot_titles=[*params, "Dst (nT)"])
    for idx, col in enumerate(params, start=1):
        pfig.add_trace(
            go.Scatter(x=daily.index, y=daily[col], name=f"{col} (1d med)", mode="lines"),
            row=idx,
            col=1,
        )
    dst_daily_min = df.set_index("time_utc")["Dst"].resample("1D").min()
    pfig.add_trace(
        go.Scatter(x=dst_daily_min.index, y=dst_daily_min, name="Dst (1d min)", mode="lines"),
        row=6,
        col=1,
    )
    pfig.update_layout(height=1050, title_text="Zoomable Solar Wind & Dst Overview (2010–2022)", showlegend=False)
    pfig.write_html(eda_dir / "eda_timeseries_2010_2022.html", include_plotlyjs="cdn")

    # 2. Histograms: linear and log10
    skew_rows = []
    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
    pairs = [
        ("V", None),
        ("Np", "log_Np"),
        ("Tp", "log_Tp"),
        ("B", "log_B"),
    ]
    for r_idx, (lin_col, log_col) in enumerate(pairs):
        s_lin = df[lin_col].dropna()
        axes[r_idx, 0].hist(s_lin, bins=80, color="#1976d2", alpha=0.85)
        axes[r_idx, 0].set_title(f"{lin_col} (skew={s_lin.skew():.2f})")
        if log_col:
            s_log = df[log_col].dropna()
            axes[r_idx, 1].hist(s_log, bins=80, color="#00796b", alpha=0.85)
            axes[r_idx, 1].set_title(f"{log_col} (skew={s_log.skew():.2f})")
            skew_rows.append({"param": lin_col, "skew_linear": round(float(s_lin.skew()), 3), "skew_log10": round(float(s_log.skew()), 3)})
        else:
            s_bz = df["Bz"].dropna()
            axes[r_idx, 1].hist(s_bz, bins=80, color="#5e35b1", alpha=0.85)
            axes[r_idx, 1].set_title(f"Bz (skew={s_bz.skew():.2f})")
            skew_rows.append({"param": "V", "skew_linear": round(float(s_lin.skew()), 3), "skew_log10": None})
            skew_rows.append({"param": "Bz", "skew_linear": round(float(s_bz.skew()), 3), "skew_log10": None})
    fig.suptitle("Distributions: Linear vs Log10 Transforms (2010–2022)", y=1.01)
    fig.tight_layout()
    fig.savefig(eda_dir / "02_histograms_linear_log.png", dpi=150)
    plt.close(fig)

    # 3. Box plots by year and by month
    df["year"] = df["time_utc"].dt.year
    df["month"] = df["time_utc"].dt.month
    fig, axes = plt.subplots(5, 2, figsize=(15, 14))
    for r_idx, col in enumerate(params):
        sns.boxplot(data=df, x="year", y=col, ax=axes[r_idx, 0], showfliers=False, color="#64b5f6")
        axes[r_idx, 0].set_title(f"{col} by Year (2010–2022)")
        axes[r_idx, 0].tick_params(axis="x", rotation=45)
        sns.boxplot(data=df, x="month", y=col, ax=axes[r_idx, 1], showfliers=False, color="#81c784")
        axes[r_idx, 1].set_title(f"{col} by Month (2010–2022)")
    fig.tight_layout()
    fig.savefig(eda_dir / "03_boxplots_year_month.png", dpi=150)
    plt.close(fig)

    # 4. Spearman correlation heatmap
    corr_cols = ["V", "Np", "Tp", "B", "Bz", "Pdyn", "Tp_Texp", "dV", "std6_B", "std6_Bz", "Ey"]
    spearman = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(spearman, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, ax=ax)
    ax.set_title("Spearman Rank Correlation Heatmap (2010–2022)")
    fig.tight_layout()
    fig.savefig(eda_dir / "04_spearman_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Hexbin V-Tp (with Lopez Texp curve), V-Np, B-Bz
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    m1 = df["V"].notna() & df["log_Tp"].notna()
    axes[0].hexbin(df.loc[m1, "V"], df.loc[m1, "log_Tp"], gridsize=60, cmap="viridis", mincnt=1, bins="log")
    v_grid = np.linspace(220, 950, 200)
    axes[0].plot(v_grid, np.log10(compute_texp_1e3k(v_grid) * 1000.0), color="red", linewidth=2, label="Lopez Texp")
    axes[0].set_xlabel("V (km/s)")
    axes[0].set_ylabel("log10(Tp [K])")
    axes[0].set_title("V vs log10(Tp)")
    axes[0].legend()

    m2 = df["V"].notna() & df["log_Np"].notna()
    axes[1].hexbin(df.loc[m2, "V"], df.loc[m2, "log_Np"], gridsize=60, cmap="viridis", mincnt=1, bins="log")
    axes[1].set_xlabel("V (km/s)")
    axes[1].set_ylabel("log10(Np [cm^-3])")
    axes[1].set_title("V vs log10(Np)")

    m3 = df["B"].notna() & df["Bz"].notna()
    axes[2].hexbin(df.loc[m3, "B"], df.loc[m3, "Bz"], gridsize=60, cmap="viridis", mincnt=1, bins="log")
    axes[2].axhline(0.0, color="white", linestyle="--", linewidth=0.8)
    axes[2].set_xlabel("|B| (nT)")
    axes[2].set_ylabel("Bz GSM (nT)")
    axes[2].set_title("|B| vs Bz")
    fig.tight_layout()
    fig.savefig(eda_dir / "05_hexbin_relationships.png", dpi=150)
    plt.close(fig)

    # 6. 27-day rolling median & MAD vs rolling mean & std (showing storm distortion of mean/std)
    win27 = int(cfg["features"]["rolling_baseline_hours"])
    min27 = int(np.ceil(win27 * float(cfg["features"]["rolling_baseline_min_coverage"])))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for col_idx, var in enumerate(["V", "B"]):
        roll_mean = df[var].rolling(win27, min_periods=min27).mean()
        roll_std = df[var].rolling(win27, min_periods=min27).std()
        med_col = f"{var}_roll27d_med" if var == "V" else "log_B_roll27d_med"
        mad_col = f"{var}_roll27d_mad" if var == "V" else "log_B_roll27d_mad"
        roll_med = df[med_col] if var == "V" else (10.0 ** df[med_col])
        roll_mad = df[mad_col] if var == "V" else df["B"].rolling(win27, min_periods=min27).apply(
            lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True
        )
        axes[0, col_idx].plot(df["time_utc"], roll_mean, label="27d mean", color="#d32f2f", alpha=0.85)
        axes[0, col_idx].plot(df["time_utc"], roll_med, label="27d median", color="#1976d2", alpha=0.9)
        axes[0, col_idx].set_title(f"{var}: 27-day Rolling Mean vs Median")
        axes[0, col_idx].legend()

        axes[1, col_idx].plot(df["time_utc"], roll_std, label="27d std", color="#d32f2f", alpha=0.85)
        axes[1, col_idx].plot(df["time_utc"], roll_mad, label="27d MAD", color="#1976d2", alpha=0.9)
        axes[1, col_idx].set_title(f"{var}: 27-day Rolling Std vs MAD")
        axes[1, col_idx].legend()
    fig.tight_layout()
    fig.savefig(eda_dir / "06_rolling_baselines_27d.png", dpi=150)
    plt.close(fig)

    # 7. Autocorrelation up to 40 days (960 hours)
    lags_h = np.arange(961)
    lags_d = lags_h / 24.0
    neff_rows = []
    fig, ax = plt.subplots(figsize=(11, 5))
    for col in ["V", "log_Np", "log_Tp", "log_B", "Bz"]:
        acf = _compute_acf(df[col], max_lag_hours=960)
        neff = _effective_sample_size(int(df[col].notna().sum()), acf)
        neff_rows.append({"feature": col, "n_valid": int(df[col].notna().sum()), "n_eff": round(neff, 1), "acf_27d": round(float(acf[27 * 24]), 3)})
        ax.plot(lags_d, acf, label=f"{col} (27d={acf[648]:.2f})")
    ax.axvline(27.0, color="black", linestyle="--", linewidth=0.9, label="27 days")
    ax.axhline(0.0, color="gray", linewidth=0.7)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Autocorrelation up to 40 Days (2010–2022)")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(eda_dir / "07_autocorrelation_40d.png", dpi=150)
    plt.close(fig)

    # 8. Missingness matrix (monthly %) & gap-length histogram + disturbed vs quiet missingness
    monthly_miss = df.assign(ym=df["time_utc"].dt.to_period("M")).groupby("ym")[params].apply(lambda g: g.isna().mean() * 100.0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.heatmap(monthly_miss.T, cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Missing %"})
    axes[0].set_title("Monthly Missingness (%) by Parameter (2010–2022)")
    axes[0].set_xlabel("Year-Month")

    gap_lens = []
    for col in params:
        na = df[col].isna()
        grp = (na != na.shift(fill_value=False)).cumsum()
        gl = na[na].groupby(grp[na]).size()
        for val in gl:
            gap_lens.append({"param": col, "gap_hours": int(val)})
    gap_df = pd.DataFrame(gap_lens)
    if not gap_df.empty:
        axes[1].hist(gap_df["gap_hours"], bins=np.arange(1, min(36, gap_df["gap_hours"].max() + 2)), color="#ef6c00", edgecolor="white")
    axes[1].set_xlabel("Gap length (hours)")
    axes[1].set_ylabel("Gap count (pooled across parameters)")
    axes[1].set_title("Gap-Length Distribution (2010–2022)")
    fig.tight_layout()
    fig.savefig(eda_dir / "08_missingness_and_gaps.png", dpi=150)
    plt.close(fig)

    disturbed_mask = df["Dst"] <= -50.0
    miss_compare = {
        col: {
            "disturbed_pct": round(float(df.loc[disturbed_mask, col].isna().mean() * 100.0), 3),
            "quiet_pct": round(float(df.loc[~disturbed_mask, col].isna().mean() * 100.0), 3),
        }
        for col in params
    }

    # 9. Top 1% std6_B windows (2010-2022)
    p99_std6_b = float(df["std6_B"].quantile(0.99))
    top_mask = df["std6_B"] >= p99_std6_b
    top_grp = (top_mask != top_mask.shift(fill_value=False)).cumsum()
    top_windows = (
        df.loc[top_mask]
        .groupby(top_grp[top_mask])
        .agg(
            start_utc=("time_utc", "min"),
            end_utc=("time_utc", "max"),
            hours=("time_utc", "count"),
            max_std6_B=("std6_B", "max"),
            max_B=("B", "max"),
            min_Bz=("Bz", "min"),
            min_Dst=("Dst", "min"),
        )
        .sort_values("max_std6_B", ascending=False)
        .reset_index(drop=True)
    )
    top_windows.to_csv(eda_dir / "top_1pct_std6_b_windows.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(df["time_utc"], df["std6_B"], color="#546e7a", linewidth=0.4)
    ax.axhline(p99_std6_b, color="#d32f2f", linestyle="--", linewidth=1.0, label=f"p99 = {p99_std6_b:.2f} nT")
    ax.scatter(df.loc[top_mask, "time_utc"], df.loc[top_mask, "std6_B"], color="#d32f2f", s=4, zorder=3)
    ax.set_ylabel("std_6h(|B|) (nT)")
    ax.set_title("Top 1% Trailing 6-hour |B| Variability Windows (2010–2022)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(eda_dir / "09_top1pct_std6_b_windows.png", dpi=150)
    plt.close(fig)

    # 10. Superposed epoch around FIT-period (2010-2019) ICME starts
    icme = pd.read_csv(raw_dir / "catalogues" / "icme_list.csv")
    icme["icme_start_utc"] = pd.to_datetime(icme["icme_start_utc"], utc=True, errors="coerce")
    fit_icme = icme.loc[
        icme["icme_start_utc"].notna()
        & (icme["icme_start_utc"] >= pd.Timestamp(cfg["periods"]["fit_start"]))
        & (icme["icme_start_utc"] <= pd.Timestamp(cfg["periods"]["fit_end"]))
    ].copy()

    df_indexed = df.set_index("time_utc")
    offsets = np.arange(-24, 49)
    sea_vars = ["V", "Np", "Tp_Texp", "B", "Bz", "Dst"]
    sea_store: dict[str, list[np.ndarray]] = {v: [] for v in sea_vars}
    for t0 in fit_icme["icme_start_utc"].dt.floor("h"):
        grid = t0 + pd.to_timedelta(offsets, unit="h")
        sub = df_indexed.reindex(grid)
        for v in sea_vars:
            sea_store[v].append(sub[v].to_numpy(dtype="float64"))

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for ax, v in zip(axes.ravel(), sea_vars):
        mat = np.vstack(sea_store[v])
        q25 = np.nanpercentile(mat, 25, axis=0)
        q50 = np.nanpercentile(mat, 50, axis=0)
        q75 = np.nanpercentile(mat, 75, axis=0)
        ax.fill_between(offsets, q25, q75, color="#90caf9", alpha=0.45, label="IQR")
        ax.plot(offsets, q50, color="#0d47a1", linewidth=1.8, label="Median")
        ax.axvline(0, color="red", linestyle="--", linewidth=0.9)
        ax.set_ylabel(v)
        ax.set_title(f"{v} around fit-period ICME starts (n={len(fit_icme)})")
    axes[2, 0].set_xlabel("Hours relative to ICME start")
    axes[2, 1].set_xlabel("Hours relative to ICME start")
    fig.tight_layout()
    fig.savefig(eda_dir / "10_superposed_epoch_fit_icmes.png", dpi=150)
    plt.close(fig)

    # Normal-conditions summary table (median & p5-p95 per parameter and year, 2010-2022)
    summary_records = []
    for yr, grp in df.groupby("year"):
        for col in params + ["Pdyn", "Tp_Texp"]:
            s = grp[col].dropna()
            summary_records.append(
                {
                    "year": int(yr),
                    "parameter": col,
                    "n_valid": int(len(s)),
                    "p05": round(float(s.quantile(0.05)), 3),
                    "median": round(float(s.median()), 3),
                    "p95": round(float(s.quantile(0.95)), 3),
                }
            )
    norm_df = pd.DataFrame(summary_records)
    norm_df.to_csv(eda_dir / "normal_conditions_by_year.csv", index=False)

    overall_rows = []
    for col in params + ["Pdyn", "Tp_Texp"]:
        s = df[col].dropna()
        overall_rows.append(
            {
                "parameter": col,
                "p05": round(float(s.quantile(0.05)), 3),
                "median": round(float(s.median()), 3),
                "p95": round(float(s.quantile(0.95)), 3),
            }
        )
    overall_df = pd.DataFrame(overall_rows)
    piv_med = norm_df.pivot(index="year", columns="parameter", values="median")[params]
    piv_p05_p95 = norm_df.pivot(index="year", columns="parameter", values="p05").astype(str) + "–" + norm_df.pivot(index="year", columns="parameter", values="p95").astype(str)

    md_lines = [
        "# EDA Normal Solar Wind Conditions Summary (2010–2022 Only)",
        "",
        "Strict chronological isolation: computed solely on `fit` (2010–2019) and `tune` (2020–2022); "
        "locked `test` (2023–2025) was excluded before any plotting or computation.",
        "",
        "## 1. Overall Typical Ranges (2010–2022)",
        "",
        overall_df.to_markdown(index=False),
        "",
        "## 2. Annual Medians by Year (2010–2022)",
        "",
        piv_med.to_markdown(),
        "",
        "## 3. Annual 5th–95th Percentile Ranges (2010–2022)",
        "",
        piv_p05_p95[params].to_markdown(),
        "",
        "## 4. Skewness, Persistence, and Missingness Diagnostics",
        "",
        "### Skewness (Linear vs Log10)",
        pd.DataFrame(skew_rows).to_markdown(index=False),
        "",
        "### Persistence (40-Day ACF & Effective Sample Size)",
        pd.DataFrame(neff_rows).to_markdown(index=False),
        "",
        "### Missingness: Disturbed (Dst <= -50 nT) vs Quiet (Dst > -50 nT)",
        pd.DataFrame.from_dict(miss_compare, orient="index").reset_index(names="parameter").to_markdown(index=False),
        "",
        f"- **Top 1% `std6_B` threshold (2010–2022)**: `{p99_std6_b:.3f} nT` ({len(top_windows)} windows saved to `top_1pct_std6_b_windows.csv`).",
        f"- **Fit-period ICME superposed epoch**: `{len(fit_icme)}` ICME starts (2010–2019).",
    ]
    (eda_dir / "eda_normal_conditions.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "eda_dir": str(eda_dir),
        "n_rows_eda": len(df),
        "p99_std6_B": p99_std6_b,
        "top_std6_b_windows": len(top_windows),
        "fit_icme_count": len(fit_icme),
    }
