"""Hysteresis interval detection and consolidation (Section 10)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def consolidate_intervals(
    time_utc: pd.Series,
    score: pd.Series,
    high_threshold: float,
    low_threshold: float,
    merge_gap_hours: int = 6,
    min_duration_hours: int = 3,
    max_data_gap_hours: int = 3,
    short_exception_mask: pd.Series | None = None,
) -> list[dict[str, Any]]:
    """
    Convert an hourly anomaly score series into consolidated intervals.

    Rules (Section 10):
    - Trigger on score >= high_threshold and extend while score >= low_threshold
      (connected components of score >= low_threshold containing >= 1 point >= high_threshold).
    - Never extend or merge across a data gap (NaN score) longer than max_data_gap_hours.
    - Merge consecutive intervals separated by <= merge_gap_hours (provided no data gap > max_data_gap_hours lies between them).
    - Keep intervals with duration_h >= min_duration_hours, or shorter intervals where
      short_exception_mask is True (e.g. score >= fit p99.9 or shock-like jump).
    - Mark edge_censored if touching dataset ends or adjacent to a data gap > max_data_gap_hours.
    """
    n = len(score)
    if n == 0:
        return []

    s_arr = score.to_numpy(dtype="float64")
    t_arr = pd.to_datetime(time_utc, utc=True).to_numpy()
    exc_arr = (
        short_exception_mask.fillna(False).to_numpy(dtype=bool)
        if short_exception_mask is not None
        else np.zeros(n, dtype=bool)
    )

    is_nan = ~np.isfinite(s_arr)
    is_high = (~is_nan) & (s_arr >= high_threshold)
    is_low = (~is_nan) & (s_arr >= low_threshold)

    # Identify contiguous non-NaN active runs where score >= low_threshold
    raw_spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if is_low[i]:
            j = i
            has_high = is_high[i]
            while j + 1 < n and is_low[j + 1]:
                j += 1
                if is_high[j]:
                    has_high = True
            if has_high:
                raw_spans.append((i, j))
            i = j + 1
        else:
            i += 1

    if not raw_spans:
        return []

    # Helper: max contiguous NaN run strictly inside index range (a, b)
    def _has_long_data_gap_between(end_idx: int, next_start_idx: int) -> bool:
        if next_start_idx <= end_idx + 1:
            return False
        gap_slice = is_nan[end_idx + 1 : next_start_idx]
        if not np.any(gap_slice):
            return False
        # Max consecutive True in gap_slice
        max_run = 0
        run = 0
        for flag in gap_slice:
            if flag:
                run += 1
                if run > max_run:
                    max_run = run
            else:
                run = 0
        return max_run > max_data_gap_hours

    # Merge spans separated by <= merge_gap_hours without crossing long data gaps
    merged_spans: list[tuple[int, int]] = [raw_spans[0]]
    for cur_start, cur_end in raw_spans[1:]:
        prev_start, prev_end = merged_spans[-1]
        gap_hours = cur_start - prev_end - 1
        if gap_hours <= merge_gap_hours and not _has_long_data_gap_between(prev_end, cur_start):
            merged_spans[-1] = (prev_start, cur_end)
        else:
            merged_spans.append((cur_start, cur_end))

    # Filter by minimum duration or short-event exception, and flag edge_censored
    def _adjacent_long_nan(idx: int, direction: int) -> bool:
        # Check whether immediately adjacent side (direction -1 or +1) is a >3h NaN run or dataset edge
        pos = idx + direction
        if pos < 0 or pos >= n:
            return True
        if not is_nan[pos]:
            return False
        run = 0
        while 0 <= pos < n and is_nan[pos]:
            run += 1
            pos += direction
        return run > max_data_gap_hours

    results: list[dict[str, Any]] = []
    for start_idx, end_idx in merged_spans:
        duration_h = end_idx - start_idx + 1
        has_exception = bool(np.any(exc_arr[start_idx : end_idx + 1]))
        if duration_h < min_duration_hours and not has_exception:
            continue

        edge_censored = _adjacent_long_nan(start_idx, -1) or _adjacent_long_nan(end_idx, +1)
        results.append(
            {
                "start_idx": int(start_idx),
                "end_idx": int(end_idx),
                "start": pd.Timestamp(t_arr[start_idx], tz="UTC")
                if pd.Timestamp(t_arr[start_idx]).tzinfo is None
                else pd.Timestamp(t_arr[start_idx]),
                "end": (
                    pd.Timestamp(t_arr[end_idx], tz="UTC")
                    if pd.Timestamp(t_arr[end_idx]).tzinfo is None
                    else pd.Timestamp(t_arr[end_idx])
                )
                + pd.Timedelta(hours=1),
                "duration_h": int(duration_h),
                "edge_censored": bool(edge_censored),
                "short_exception": bool(duration_h < min_duration_hours and has_exception),
                "long_interval_review": bool(duration_h > 120),
            }
        )

    return results


def build_interval_catalogue(
    df: pd.DataFrame,
    score_col: str,
    high_threshold: float,
    low_threshold: float,
    merge_gap_hours: int = 6,
    min_duration_hours: int = 3,
    max_data_gap_hours: int = 3,
    short_exception_mask: pd.Series | None = None,
    detector_flag_cols: list[str] | None = None,
    dominant_var_col: str | None = None,
    id_prefix: str = "STAT",
) -> pd.DataFrame:
    """Build a populated Section 10 interval catalogue from an hourly DataFrame."""
    spans = consolidate_intervals(
        time_utc=df["time_utc"],
        score=df[score_col],
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        merge_gap_hours=merge_gap_hours,
        min_duration_hours=min_duration_hours,
        max_data_gap_hours=max_data_gap_hours,
        short_exception_mask=short_exception_mask,
    )
    if not spans:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for idx, sp in enumerate(spans, start=1):
        s_i, e_i = sp["start_idx"], sp["end_idx"]
        win = df.iloc[s_i : e_i + 1]
        # Post-interval +24h window for Dst minimum (Section 12.2)
        t_start = sp["start"]
        t_end_plus24 = sp["end"] + pd.Timedelta(hours=24)
        dst_win = df.loc[(df["time_utc"] >= t_start) & (df["time_utc"] < t_end_plus24)]

        rec: dict[str, Any] = {
            "event_id": f"{id_prefix}-{idx:04d}",
            "start": t_start.isoformat(),
            "end": sp["end"].isoformat(),
            "duration_h": sp["duration_h"],
            "split": str(win["split"].iloc[0]) if "split" in win.columns else None,
        }

        for param in ["V", "Np", "Tp", "B", "Bz"]:
            s_p = win[param].dropna()
            rec[f"{param}_max"] = round(float(s_p.max()), 3) if len(s_p) else np.nan
            rec[f"{param}_min"] = round(float(s_p.min()), 3) if len(s_p) else np.nan
            rec[f"{param}_mean"] = round(float(s_p.mean()), 3) if len(s_p) else np.nan
            rec[f"{param}_std"] = round(float(s_p.std(ddof=1)), 3) if len(s_p) > 1 else np.nan

        rec["max_Pdyn"] = round(float(win["Pdyn"].max()), 3) if win["Pdyn"].notna().any() else np.nan
        rec["min_Tp_Texp"] = round(float(win["Tp_Texp"].min()), 3) if win["Tp_Texp"].notna().any() else np.nan
        rec["hours_bz_lt_neg5"] = int((win["Bz"] < -5.0).sum())
        rec["hours_bz_lt_neg10"] = int((win["Bz"] < -10.0).sum())

        if dominant_var_col and dominant_var_col in win.columns:
            dom_counts = win[dominant_var_col].dropna().value_counts()
            rec["dominant_variables"] = ";".join(dom_counts.index[:2].tolist())
        else:
            rec["dominant_variables"] = ""

        if detector_flag_cols:
            agree_count = sum(bool(win[c].any()) for c in detector_flag_cols if c in win.columns)
            rec["detectors_agreeing"] = int(agree_count)
        else:
            rec["detectors_agreeing"] = 1

        sc = win[score_col].dropna()
        rec["peak_score"] = round(float(sc.max()), 4) if len(sc) else np.nan
        rec["mean_score"] = round(float(sc.mean()), 4) if len(sc) else np.nan
        rec["missing_fraction"] = round(
            float(win[["V", "Np", "Tp", "B", "Bz"]].isna().any(axis=1).mean()), 3
        )
        rec["edge_censored"] = sp["edge_censored"]
        rec["short_exception"] = sp["short_exception"]
        rec["long_interval_review"] = sp["long_interval_review"]

        if not dst_win.empty and dst_win["Dst"].notna().any():
            dst_idx = dst_win["Dst"].idxmin()
            rec["min_dst"] = float(dst_win.loc[dst_idx, "Dst"])
            rec["dst_lag_h"] = float(
                (dst_win.loc[dst_idx, "time_utc"] - t_start).total_seconds() / 3600.0
            )
        else:
            rec["min_dst"] = np.nan
            rec["dst_lag_h"] = np.nan

        rows.append(rec)

    return pd.DataFrame(rows)
