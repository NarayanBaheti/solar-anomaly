"""Read-only Streamlit + Plotly Solar Wind Anomaly Explorer (PRD Section 13)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MONTH_START = date(2024, 5, 1)
DEFAULT_MONTH_END = date(2024, 5, 31)

QUICK_PRESETS: dict[str, tuple[date, date]] = {
    "Custom / May 2024 (Gannon Superstorm, 1 month)": (date(2024, 5, 1), date(2024, 5, 31)),
    "Oct 2024 (Superstorm & Unmatched Cases, 1 month)": (date(2024, 10, 1), date(2024, 10, 31)),
    "Mar 2024 (Pre-May False Alarm SOL-0584, 1 month)": (date(2024, 3, 1), date(2024, 3, 31)),
    "Aug 2024 (ICME SOL-0605, 1 month)": (date(2024, 8, 1), date(2024, 8, 31)),
    "Mar 2015 (St Patrick's Day Storm, 1 month)": (date(2015, 3, 1), date(2015, 3, 31)),
    "Jan 2015 (Pre-May False Alarm SOL-0234, 1 month)": (date(2015, 1, 1), date(2015, 1, 31)),
    "Oct 2015 (CIR/HSS Intense Storm SOL-0267, 1 month)": (date(2015, 10, 1), date(2015, 10, 31)),
}


def highlight_category_for_grade(evidence_grade: str) -> str:
    """PRD Sec. 0/13 rule: label every highlight Statistical Anomaly unless catalogue-supported."""
    if str(evidence_grade).strip() == "catalogue-supported":
        return "Catalogue-Supported Event"
    return "Statistical Anomaly"


@st.cache_data(show_spinner=False)
def load_frozen_detector_specs(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load frozen model & comparison detector thresholds without modifying or refitting."""
    cfg_path = root / "frozen_config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        frozen = yaml.safe_load(fh)
    pm = frozen["primary_model"]
    op = pm["operating_point"]
    detectors: list[dict[str, Any]] = [
        {
            "name": str(pm["name"]),
            "role": "Primary (Frozen)",
            "s_col": str(pm["score_col"]),
            "s_high": float(op["s_high"]),
            "s_low": float(op["s_low"]),
        }
    ]
    for comp in frozen.get("comparison_detectors_frozen", []):
        detectors.append(
            {
                "name": str(comp["name"]),
                "role": "Comparison (Frozen)",
                "s_col": str(comp["s_col"]),
                "s_high": float(comp["s_high"]),
                "s_low": float(comp["s_low"]),
            }
        )
    return {"frozen": frozen, "detectors": detectors}


@st.cache_data(show_spinner=False)
def load_precomputed_scores(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load precomputed hourly solar wind & frozen detector score table."""
    df = pd.read_parquet(root / "results" / "precomputed_detector_scores.parquet")
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    return df


@st.cache_data(show_spinner=False)
def load_interval_catalogue(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load saved 2010-2025 interval catalogue without NA-coercion of 'none' tokens."""
    df = pd.read_csv(
        root / "results" / "interval_catalogue_2010_2025.csv",
        keep_default_na=False,
    )
    df["start_dt"] = pd.to_datetime(df["start"], utc=True)
    df["end_dt"] = pd.to_datetime(df["end"], utc=True)
    df["highlight_label"] = df["evidence_grade"].map(highlight_category_for_grade)
    return df


@st.cache_data(show_spinner=False)
def load_icme_catalogue(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load Richardson & Cane ICME catalogue for F7 overlay."""
    icme = pd.read_csv(root / "data" / "raw" / "catalogues" / "icme_list.csv")
    icme["disturbance_utc"] = pd.to_datetime(icme["disturbance_utc"], utc=True, errors="coerce")
    icme["icme_start_utc"] = pd.to_datetime(icme["icme_start_utc"], utc=True, errors="coerce")
    icme["icme_end_utc"] = pd.to_datetime(icme["icme_end_utc"], utc=True, errors="coerce")
    icme["event_start"] = icme["disturbance_utc"].fillna(icme["icme_start_utc"])
    icme["event_end"] = icme["icme_end_utc"].fillna(icme["event_start"] + pd.Timedelta(hours=12))
    return icme.dropna(subset=["event_start"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_posthoc_and_summaries(root: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Load saved post-hoc diagnostics, Dst contingency table, and case study summaries."""
    return {
        "driver_split": pd.read_csv(root / "results" / "posthoc" / "posthoc_driver_by_split.csv"),
        "driver_year": pd.read_csv(root / "results" / "posthoc" / "posthoc_driver_by_year.csv"),
        "dst_contingency": pd.read_csv(root / "results" / "dst" / "dst_contingency_table.csv"),
        "case_studies": pd.read_csv(
            root / "results" / "case_studies" / "case_studies_summary.csv",
            keep_default_na=False,
        ),
    }


def slice_window(
    scores_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    icme_df: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Slice hourly scores, primary intervals, and ICME entries to [start_date, end_date] UTC."""
    t0 = pd.Timestamp(datetime(start_date.year, start_date.month, start_date.day, 0, 0, tzinfo=timezone.utc))
    t1 = pd.Timestamp(datetime(end_date.year, end_date.month, end_date.day, 23, 59, 59, tzinfo=timezone.utc))
    win_scores = scores_df.loc[(scores_df["time_utc"] >= t0) & (scores_df["time_utc"] <= t1)].copy()
    win_cat = cat_df.loc[(cat_df["end_dt"] >= t0) & (cat_df["start_dt"] <= t1)].copy()
    win_icme = icme_df.loc[(icme_df["event_end"] >= t0) & (icme_df["event_start"] <= t1)].copy()
    return win_scores, win_cat, win_icme


def build_solar_wind_figure(
    win_scores: pd.DataFrame,
    win_cat: pd.DataFrame,
    win_icme: pd.DataFrame,
    selected_detectors: list[dict[str, Any]],
    show_tp: bool,
    show_bz: bool,
    show_icme_overlay: bool,
    show_point_markers: bool,
) -> go.Figure:
    """Build shared-time-axis Plotly figure covering F1, F2, F3, F4, and F7."""
    panels: list[tuple[str, str]] = [
        ("V", "Flow Speed V (km/s)"),
        ("Np", "Proton Density Np (cm^-3)"),
        ("B", "IMF |B| (nT)"),
    ]
    if show_tp:
        panels.append(("Tp", "Proton Temp Tp (K)"))
    if show_bz:
        panels.append(("Bz", "IMF Bz GSM (nT)"))
    panels.append(("SCORES", "Frozen Detector Score"))
    panels.append(("Dst", "Dst Index (nT)"))

    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        subplot_titles=[label for _, label in panels],
    )

    t = win_scores["time_utc"]
    primary_det = selected_detectors[0] if selected_detectors else None
    shapes: list[dict[str, Any]] = []

    def _yref(row: int) -> str:
        return "y" if row == 1 else f"y{row}"

    def _xref(row: int) -> str:
        return "x" if row == 1 else f"x{row}"

    for row_idx, (key, _) in enumerate(panels, start=1):
        if key == "V":
            fig.add_trace(go.Scatter(x=t, y=win_scores["V"], name="V (km/s)", line=dict(color="#1d4ed8", width=1.4)), row=row_idx, col=1)
        elif key == "Np":
            fig.add_trace(go.Scatter(x=t, y=win_scores["Np"], name="Np (cm^-3)", line=dict(color="#15803d", width=1.4)), row=row_idx, col=1)
        elif key == "B":
            fig.add_trace(go.Scatter(x=t, y=win_scores["B"], name="|B| (nT)", line=dict(color="#7e22ce", width=1.5)), row=row_idx, col=1)
            if show_point_markers and primary_det and primary_det["s_col"] in win_scores.columns:
                pt_mask = win_scores[primary_det["s_col"]] >= primary_det["s_high"]
                fig.add_trace(
                    go.Scatter(
                        x=win_scores.loc[pt_mask, "time_utc"],
                        y=win_scores.loc[pt_mask, "B"],
                        mode="markers",
                        name=f"Statistical Anomaly Point ({primary_det['name']} >= {primary_det['s_high']:.4f})",
                        marker=dict(color="#dc2626", size=5, symbol="circle"),
                    ),
                    row=row_idx,
                    col=1,
                )
        elif key == "Tp":
            fig.add_trace(go.Scatter(x=t, y=win_scores["Tp"], name="Tp (K)", line=dict(color="#c2410c", width=1.3)), row=row_idx, col=1)
            fig.update_yaxes(type="log", row=row_idx, col=1)
        elif key == "Bz":
            fig.add_trace(go.Scatter(x=t, y=win_scores["Bz"], name="Bz GSM (nT)", line=dict(color="#b91c1c", width=1.4)), row=row_idx, col=1)
            shapes.append(dict(type="line", xref=f"{_xref(row_idx)} domain", x0=0, x1=1, yref=_yref(row_idx), y0=0.0, y1=0.0, line=dict(color="#64748b", width=1, dash="dot")))
        elif key == "SCORES":
            palette = ["#ef4444", "#0284c7", "#d97706", "#16a34a", "#9333ea", "#db2777", "#65a30d", "#0d9488", "#ea580c"]
            for idx, det in enumerate(selected_detectors):
                s_col = det["s_col"]
                if s_col not in win_scores.columns:
                    continue
                color = palette[idx % len(palette)]
                dash_style = "solid" if idx == 0 else "dot"
                fig.add_trace(
                    go.Scatter(
                        x=t,
                        y=win_scores[s_col],
                        name=f"{det['name']} (thr={det['s_high']:.4f})",
                        line=dict(color=color, width=1.8 if idx == 0 else 1.3, dash=dash_style),
                    ),
                    row=row_idx,
                    col=1,
                )
                shapes.append(dict(type="line", xref=f"{_xref(row_idx)} domain", x0=0, x1=1, yref=_yref(row_idx), y0=det["s_high"], y1=det["s_high"], line=dict(color=color, width=0.9, dash="dash")))
                if show_point_markers:
                    m = win_scores[s_col] >= det["s_high"]
                    if m.any():
                        fig.add_trace(
                            go.Scatter(
                                x=win_scores.loc[m, "time_utc"],
                                y=win_scores.loc[m, s_col],
                                mode="markers",
                                name=f"Anomaly Pt: {det['name']}",
                                marker=dict(color=color, size=4),
                                showlegend=False,
                            ),
                            row=row_idx,
                            col=1,
                        )
            fig.update_yaxes(range=[0.4, 1.03], row=row_idx, col=1)
        elif key == "Dst":
            fig.add_trace(go.Scatter(x=t, y=win_scores["Dst"], name="Dst (nT)", line=dict(color="#3b82f6", width=1.6)), row=row_idx, col=1)
            shapes.append(dict(type="line", xref=f"{_xref(row_idx)} domain", x0=0, x1=1, yref=_yref(row_idx), y0=-50.0, y1=-50.0, line=dict(color="#d97706", width=1, dash="dash")))
            shapes.append(dict(type="line", xref=f"{_xref(row_idx)} domain", x0=0, x1=1, yref=_yref(row_idx), y0=-100.0, y1=-100.0, line=dict(color="#dc2626", width=1, dash="dash")))

    # F2: Shaded anomaly intervals from saved catalogue (vocabulary strictly enforced)
    bottom_xref = _xref(len(panels))
    legend_added: set[str] = set()
    for _, iv in win_cat.iterrows():
        hl = str(iv["highlight_label"])
        is_cat = hl == "Catalogue-Supported Event"
        fill = "rgba(2, 132, 199, 0.16)" if is_cat else "rgba(217, 119, 6, 0.18)"
        border = "rgba(2, 132, 199, 0.55)" if is_cat else "rgba(217, 119, 6, 0.55)"
        shapes.append(
            dict(
                type="rect",
                xref=bottom_xref,
                yref="paper",
                x0=iv["start_dt"].isoformat(),
                x1=iv["end_dt"].isoformat(),
                y0=0.0,
                y1=1.0,
                fillcolor=fill,
                line=dict(color=border, width=1),
                layer="below",
            )
        )
        if hl not in legend_added:
            legend_added.add(hl)
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(size=10, color=border, symbol="square"),
                    name=f"Interval Highlight: {hl}",
                ),
                row=1,
                col=1,
            )

    # F7: Richardson & Cane ICME overlay
    if show_icme_overlay and not win_icme.empty:
        icme_leg = False
        for _, row in win_icme.iterrows():
            shapes.append(
                dict(
                    type="rect",
                    xref=bottom_xref,
                    yref="paper",
                    x0=row["event_start"].isoformat(),
                    x1=row["event_end"].isoformat(),
                    y0=0.0,
                    y1=1.0,
                    fillcolor="rgba(16, 185, 129, 0.08)",
                    line=dict(color="rgba(5, 150, 105, 0.7)", width=1.2, dash="dot"),
                    layer="below",
                )
            )
            if not icme_leg:
                icme_leg = True
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        marker=dict(size=10, color="rgba(5, 150, 105, 0.7)", symbol="square-open"),
                        name="R&C ICME List Window",
                    ),
                    row=1,
                    col=1,
                )

    fig.update_layout(
        shapes=shapes,
        height=max(760, 165 * len(panels)),
        margin=dict(l=55, r=25, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Solar Wind Anomaly Explorer", layout="wide")
    st.title("Solar Wind Anomaly Explorer (Read-Only Frozen Pipeline)")
    st.caption(
        "Reads precomputed 2010–2025 OMNI2 hourly outputs and frozen thresholds from `frozen_config.yaml`. "
        "Zero threshold recalibration or model refitting occurs in this app."
    )

    specs = load_frozen_detector_specs()
    scores_df = load_precomputed_scores()
    cat_df = load_interval_catalogue()
    icme_df = load_icme_catalogue()
    extras = load_posthoc_and_summaries()

    detectors = specs["detectors"]
    det_by_name = {d["name"]: d for d in detectors}

    with st.sidebar:
        st.header("Controls")
        preset_choice = st.selectbox("Quick Window Preset (1-month windows)", list(QUICK_PRESETS.keys()), index=0)
        p_start, p_end = QUICK_PRESETS[preset_choice]

        min_d = scores_df["time_utc"].min().date()
        max_d = scores_df["time_utc"].max().date()
        date_sel = st.date_input(
            "Date Range (UTC)",
            value=(p_start, p_end),
            min_value=min_d,
            max_value=max_d,
        )
        if isinstance(date_sel, tuple) and len(date_sel) == 2:
            start_d, end_d = date_sel
        else:
            start_d, end_d = p_start, p_end
        if start_d > end_d:
            start_d, end_d = end_d, start_d

        st.subheader("Parameters (F1)")
        show_tp = st.checkbox("Show Proton Temperature (Tp)", value=True)
        show_bz = st.checkbox("Show IMF Bz GSM", value=True)

        st.subheader("Frozen Detectors (F3)")
        default_dets = [detectors[0]["name"]]
        for cand in ["Rolling Robust Z", "MCD_5f_sf085", "IF_8f_ms256"]:
            if cand in det_by_name:
                default_dets.append(cand)
        chosen_det_names = st.multiselect(
            "Compare Statistical & ML Detectors",
            options=[d["name"] for d in detectors],
            default=default_dets,
        )
        if not chosen_det_names:
            chosen_det_names = [detectors[0]["name"]]
        selected_detectors = [det_by_name[n] for n in chosen_det_names]

        st.subheader("Overlays (F2 & F7)")
        show_point_markers = st.checkbox("Show Point Anomaly Markers", value=True)
        show_icme_overlay = st.checkbox("Overlay Richardson & Cane ICME List", value=True)

    win_scores, win_cat, win_icme = slice_window(scores_df, cat_df, icme_df, start_d, end_d)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hours in Window", f"{len(win_scores):,}")
    c2.metric("Primary Intervals", f"{len(win_cat)}")
    c3.metric("Catalogue-Supported", f"{int((win_cat['evidence_grade'] == 'catalogue-supported').sum())}")
    c4.metric(
        "Statistical Anomaly Highlights",
        f"{int((win_cat['evidence_grade'] != 'catalogue-supported').sum())}",
    )

    tab_explorer, tab_posthoc, tab_dst = st.tabs(
        ["Time Series & Intervals", "Post-Hoc Diagnostics [POST-HOC]", "Dst Contingency & Case Studies"]
    )

    with tab_explorer:
        st.info(
            "Vocabulary rule: shaded highlights are labelled **Statistical Anomaly** unless backed by an "
            "independent catalogue match (`evidence_grade == catalogue-supported`). "
            "`evidence_grade` and `physical_label` are reported separately."
        )

        if win_scores.empty:
            st.warning("No hourly records in the selected date window.")
        else:
            fig = build_solar_wind_figure(
                win_scores=win_scores,
                win_cat=win_cat,
                win_icme=win_icme,
                selected_detectors=selected_detectors,
                show_tp=show_tp,
                show_bz=show_bz,
                show_icme_overlay=show_icme_overlay,
                show_point_markers=show_point_markers,
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detected Intervals in Window (F5)")
        if win_cat.empty:
            st.write("No detected intervals in this date range.")
        else:
            table_df = win_cat[
                [
                    "event_id",
                    "start",
                    "end",
                    "duration_h",
                    "highlight_label",
                    "evidence_grade",
                    "physical_label",
                    "confidence",
                    "severity",
                    "severity_class",
                    "catalogue_match",
                    "V_max",
                    "Np_max",
                    "Tp_max",
                    "B_max",
                    "Bz_min",
                    "min_dst",
                    "dominant_variables",
                    "detectors_agreeing",
                    "hss_like_posthoc_ctx",
                    "is_cir_recurrence_posthoc",
                ]
            ].rename(
                columns={
                    "highlight_label": "Highlight Vocabulary",
                    "hss_like_posthoc_ctx": "[POST-HOC] HSS Context",
                    "is_cir_recurrence_posthoc": "[POST-HOC] CIR Recurrence",
                }
            )
            st.dataframe(table_df, use_container_width=True, hide_index=True)

            dl_col1, dl_col2 = st.columns(2)
            dl_col1.download_button(
                "Download Window Intervals CSV (F6)",
                data=table_df.to_csv(index=False).encode("utf-8"),
                file_name=f"intervals_{start_d}_{end_d}.csv",
                mime="text/csv",
            )
            dl_col2.download_button(
                "Download Window Hourly Scores CSV (F6)",
                data=win_scores.to_csv(index=False).encode("utf-8"),
                file_name=f"hourly_scores_{start_d}_{end_d}.csv",
                mime="text/csv",
            )

            st.subheader("Event Drill-Down (F6)")
            ev_ids = win_cat["event_id"].tolist()
            sel_ev = st.selectbox("Select Interval for Inspection", ev_ids)
            ev_row = win_cat.loc[win_cat["event_id"] == sel_ev].iloc[0]

            d1, d2, d3 = st.columns(3)
            d1.markdown(f"**Highlight Class:** `{ev_row['highlight_label']}`")
            d1.markdown(f"**Evidence Grade:** `{ev_row['evidence_grade']}`")
            d2.markdown(f"**Physical Label (rule heuristic):** `{ev_row['physical_label']}`")
            d2.markdown(f"**Catalogue Match:** `{ev_row['catalogue_match']}`")
            d3.markdown(f"**Confidence / Severity:** `{ev_row['confidence']}` / `{ev_row['severity']:.3f} ({ev_row['severity_class']})`")
            d3.markdown(f"**Dominant Var / Detectors Agreeing:** `{ev_row['dominant_variables']}` / `{ev_row['detectors_agreeing']}`")

            st.markdown(
                f"**Supporting Evidence:** {ev_row['supporting_evidence']}  \n"
                f"**[POST-HOC] HSS context rule:** `{ev_row['hss_like_posthoc_ctx']}` | "
                f"**[POST-HOC] CIR +/-27d recurrence:** `{ev_row['is_cir_recurrence_posthoc']}`"
            )

    with tab_posthoc:
        st.warning(
            "**[POST-HOC DIAGNOSTIC]** These tables were computed after unlocking the 2023–2025 test set "
            "to diagnose why the locked test alarm burden reached 14.04% (>8% S3 target). "
            "Neither the detector nor any thresholds were modified."
        )
        st.markdown("**Post-Hoc Driver Breakdown by Split (`fit` vs `tune` vs `test`)**")
        st.dataframe(extras["driver_split"], use_container_width=True, hide_index=True)
        st.markdown("**Post-Hoc Driver Breakdown by Year (2010–2025)**")
        st.dataframe(extras["driver_year"], use_container_width=True, hide_index=True)

    with tab_dst:
        st.markdown("**Dst Storm Contingency Table (Full 2010–2025 & Per Split)**")
        st.dataframe(extras["dst_contingency"], use_container_width=True, hide_index=True)
        st.markdown("**1-Minute OMNI HRO Case Studies Summary (13 Intervals)**")
        st.dataframe(extras["case_studies"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
