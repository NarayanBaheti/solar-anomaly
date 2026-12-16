"""Trailing-only physical and rolling feature engineering (zero look-ahead)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def interpolate_short_gaps(
    series: pd.Series,
    max_gap_hours: int = 2,
) -> tuple[pd.Series, pd.Series]:
    """
    Linearly interpolate ONLY interior NaN gaps of length <= max_gap_hours.

    Leading/trailing NaN runs and gaps longer than max_gap_hours remain NaN.
    Returns (interpolated_series, is_interpolated_mask).
    """
    s = series.astype("float64").copy()
    is_na = s.isna()
    if not is_na.any():
        return s, pd.Series(False, index=s.index, dtype=bool)

    # Identify contiguous NaN runs
    group_id = (is_na != is_na.shift(fill_value=False)).cumsum()
    run_lengths = is_na.groupby(group_id).transform("sum")

    # Determine interior gaps: must have a valid point before and after the run
    has_before = s.ffill().notna()
    has_after = s.bfill().notna()
    short_gap_mask = is_na & (run_lengths <= max_gap_hours) & has_before & has_after

    if not short_gap_mask.any():
        return s, pd.Series(False, index=s.index, dtype=bool)

    interp_full = s.interpolate(method="linear", limit_area="inside")
    out = s.where(~short_gap_mask, interp_full)
    return out, short_gap_mask


def compute_texp_1e3k(v_kms: pd.Series | np.ndarray) -> np.ndarray:
    """
    Lopez-type expected proton temperature Texp in units of 10^3 K.

    V < 500: (0.031 * V - 5.1)^2
    V >= 500: 0.51 * V - 142
    """
    v = np.asarray(v_kms, dtype="float64")
    low = np.square(np.maximum(0.031 * v - 5.1, 0.0))
    high = 0.51 * v - 142.0
    out = np.where(v < 500.0, low, high)
    out = np.where(np.isfinite(v) & (v > 0.0), out, np.nan)
    return out


def compute_consecutive_south_hours(
    bz: pd.Series,
    threshold_nt: float = -5.0,
) -> pd.Series:
    """Count consecutive hours with Bz < threshold_nt; reset on NaN or Bz >= threshold_nt."""
    arr = bz.to_numpy(dtype="float64")
    counts = np.zeros(len(arr), dtype="int32")
    running = 0
    for i, val in enumerate(arr):
        if np.isfinite(val) and val < threshold_nt:
            running += 1
        else:
            running = 0
        counts[i] = running
    return pd.Series(counts, index=bz.index, dtype="int32")


def trailing_rolling_median_mad(
    series: pd.Series,
    window: int = 648,
    min_periods: int = 454,
    chunk_size: int = 10000,
) -> tuple[pd.Series, pd.Series]:
    """
    Compute strictly trailing rolling median and scaled MAD (1.4826 * MAD).

    Window at index i uses indices [i - window + 1, ..., i] (no future values).
    Returns (median_series, mad_series) with NaN wherever valid count < min_periods.
    """
    arr = series.to_numpy(dtype="float64")
    n = len(arr)
    med_out = np.full(n, np.nan, dtype="float64")
    mad_out = np.full(n, np.nan, dtype="float64")

    if n == 0 or window <= 0:
        return (
            pd.Series(med_out, index=series.index),
            pd.Series(mad_out, index=series.index),
        )

    # Pad front with (window - 1) NaNs so window i ends exactly at arr[i]
    padded = np.concatenate([np.full(window - 1, np.nan, dtype="float64"), arr])

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub = padded[start : end + window - 1]
        windows = sliding_window_view(sub, window_shape=window)
        valid_counts = np.sum(np.isfinite(windows), axis=1)
        enough = valid_counts >= min_periods
        if not np.any(enough):
            continue
        sub_win = windows[enough]
        med_vals = np.nanmedian(sub_win, axis=1)
        abs_dev = np.abs(sub_win - med_vals[:, None])
        mad_vals = 1.4826 * np.nanmedian(abs_dev, axis=1)

        out_slice = np.where(enough)[0] + start
        med_out[out_slice] = med_vals
        mad_out[out_slice] = mad_vals

    return (
        pd.Series(med_out, index=series.index, dtype="float64"),
        pd.Series(mad_out, index=series.index, dtype="float64"),
    )


def engineer_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """
    Compute engineered physical, delta, trailing short-window, and 27-day baseline features.

    Primary columns (V, Np, Tp, B, Bz) are left unmodified (NaN where missing).
    Short gaps (<= max_interp_gap_hours) are interpolated ONLY for delta and rolling features,
    with `is_interp` set True on rows where any primary parameter was interpolated.
    """
    out = df.copy()
    prep_cfg = cfg["preprocessing"]
    feat_cfg = cfg["features"]

    max_gap = int(prep_cfg["max_interp_gap_hours"])
    short_win = int(feat_cfg["rolling_short_hours"])
    short_min = max(1, int(np.ceil(short_win * 0.65)))
    base_win = int(feat_cfg["rolling_baseline_hours"])
    base_cov = float(feat_cfg["rolling_baseline_min_coverage"])
    base_min = int(np.ceil(base_win * base_cov))
    bz_thresh = float(feat_cfg["bz_south_threshold_nt"])

    # Interpolate only 1-2 h interior gaps into working series for deltas & rolling windows
    work: dict[str, pd.Series] = {}
    interp_any = pd.Series(False, index=out.index, dtype=bool)
    for col in ["V", "Np", "Tp", "B", "Bz"]:
        w_col, mask = interpolate_short_gaps(out[col], max_gap_hours=max_gap)
        work[col] = w_col
        interp_any = interp_any | mask

    out["is_interp"] = interp_any

    # Physical engineered features on primary (non-interpolated) observations
    out["Pdyn"] = 2.0e-6 * out["Np"] * np.square(out["V"])
    texp_1e3k = compute_texp_1e3k(out["V"])
    texp_k = texp_1e3k * 1000.0
    out["Texp_K"] = texp_k
    out["Tp_Texp"] = np.where(texp_k > 0.0, out["Tp"] / texp_k, np.nan)
    out["Ey"] = -out["V"] * out["Bz"] * 1.0e-3
    out["Bz_south_hours"] = compute_consecutive_south_hours(out["Bz"], threshold_nt=bz_thresh)
    out["beta"] = np.where(
        out["B"] > 0.0,
        (4.16e-5 * out["Tp"] + 5.34) * out["Np"] / np.square(out["B"]),
        np.nan,
    )

    # Deltas / step ratios using gap-safe working series (NaN across gaps >= 3 h)
    out["dV"] = work["V"] - work["V"].shift(1)
    prev_np = work["Np"].shift(1)
    out["dNp_ratio"] = np.where((work["Np"] > 0.0) & (prev_np > 0.0), work["Np"] / prev_np, np.nan)
    prev_b = work["B"].shift(1)
    out["dB_ratio"] = np.where((work["B"] > 0.0) & (prev_b > 0.0), work["B"] / prev_b, np.nan)

    # Trailing 6 h standard deviations (no look-ahead)
    out["std6_B"] = work["B"].rolling(window=short_win, min_periods=short_min).std(ddof=1)
    out["std6_Bz"] = work["Bz"].rolling(window=short_win, min_periods=short_min).std(ddof=1)

    # Log transforms (base-10) for skewed positive quantities
    out["log_Np"] = np.where(out["Np"] > 0.0, np.log10(out["Np"]), np.nan)
    out["log_Tp"] = np.where(out["Tp"] > 0.0, np.log10(out["Tp"]), np.nan)
    out["log_Tp_Texp"] = np.where(out["Tp_Texp"] > 0.0, np.log10(out["Tp_Texp"]), np.nan)
    out["log_B"] = np.where(out["B"] > 0.0, np.log10(out["B"]), np.nan)
    out["log_Pdyn"] = np.where(out["Pdyn"] > 0.0, np.log10(out["Pdyn"]), np.nan)

    # Trailing 27-day (648 h) rolling median & MAD baselines (minimum 70% coverage)
    work_pdyn = 2.0e-6 * work["Np"] * np.square(work["V"])
    work_texp_k = compute_texp_1e3k(work["V"]) * 1000.0
    work_tp_texp = np.where(work_texp_k > 0.0, work["Tp"] / work_texp_k, np.nan)

    baseline_inputs: dict[str, pd.Series] = {
        "V": work["V"],
        "log_Np": pd.Series(np.where(work["Np"] > 0.0, np.log10(work["Np"]), np.nan), index=out.index),
        "log_Tp_Texp": pd.Series(np.where(work_tp_texp > 0.0, np.log10(work_tp_texp), np.nan), index=out.index),
        "log_B": pd.Series(np.where(work["B"] > 0.0, np.log10(work["B"]), np.nan), index=out.index),
        "Bz": work["Bz"],
        "log_Pdyn": pd.Series(np.where(work_pdyn > 0.0, np.log10(work_pdyn), np.nan), index=out.index),
    }
    for name, b_series in baseline_inputs.items():
        med, mad = trailing_rolling_median_mad(
            b_series,
            window=base_win,
            min_periods=base_min,
        )
        out[f"{name}_roll27d_med"] = med
        out[f"{name}_roll27d_mad"] = mad

    return out
