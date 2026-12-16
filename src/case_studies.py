"""1-Minute OMNI HRO Case Studies & Per-Event Cards (Section 11 & Success Criterion S5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.ensemble import extract_dst_storms
from src.evaluate import load_frozen_config, score_all_splits_from_frozen
from src.preprocess import preprocess_hro_window


def _summarize_hro_onset(hro_df: pd.DataFrame) -> dict[str, Any]:
    """Extract 1-min shock-jump & quality summary from an HRO window."""
    if hro_df.empty:
        return {
            "n_1min_rows": 0,
            "pct_interp_mean": np.nan,
            "timeshift_med_s": np.nan,
            "max_1min_dV": np.nan,
            "max_1min_dB": np.nan,
            "sym_h_min": np.nan,
            "shock_onset_1min_utc": None,
        }
    dv_1m = hro_df["V"].diff()
    db_1m = hro_df["B"].diff()
    # Look for sharp 1-min forward jump in both V and B (e.g. dV >= 20 & dB >= 2.0)
    jump_mask = (dv_1m >= 20.0) & (db_1m >= 2.0)
    onset_ts = hro_df.loc[jump_mask, "time_utc"].min() if jump_mask.any() else None
    return {
        "n_1min_rows": len(hro_df),
        "pct_interp_mean": round(float(hro_df["percent_interp"].mean()), 1) if hro_df["percent_interp"].notna().any() else np.nan,
        "timeshift_med_s": round(float(hro_df["timeshift_sec"].median()), 0) if hro_df["timeshift_sec"].notna().any() else np.nan,
        "max_1min_dV": round(float(dv_1m.max()), 1) if dv_1m.notna().any() else np.nan,
        "max_1min_dB": round(float(db_1m.max()), 2) if db_1m.notna().any() else np.nan,
        "sym_h_min": round(float(hro_df["sym_h"].min()), 1) if hro_df["sym_h"].notna().any() else np.nan,
        "shock_onset_1min_utc": onset_ts.isoformat() if pd.notna(onset_ts) else None,
    }


def _plot_event_card(
    case_id: str,
    title: str,
    hr_win: pd.DataFrame,
    hro_win: pd.DataFrame,
    shade_start: pd.Timestamp,
    shade_end: pd.Timestamp,
    shade_color: str,
    shade_label: str,
    out_png: Path,
) -> None:
    """Render 6-panel hourly + 1-min HRO event card figure."""
    fig, axes = plt.subplots(6, 1, figsize=(13, 12.5), sharex=True)
    panels = [
        ("V", "V (km/s)", "#1565c0"),
        ("Np", "Np (cm^-3)", "#2e7d32"),
        ("Tp", "Tp (K)", "#ef6c00"),
        ("B", "|B| (nT)", "#6a1b9a"),
        ("Bz", "Bz GSM (nT)", "#c62828"),
    ]
    for ax, (col, ylabel, color) in zip(axes[:5], panels):
        if not hro_win.empty and col in hro_win.columns:
            ax.plot(hro_win["time_utc"], hro_win[col], color=color, linewidth=0.55, alpha=0.45, label="1-min HRO")
        ax.plot(hr_win["time_utc"], hr_win[col], color=color, linewidth=1.6, label="1-h OMNI2")
        if col == "Tp" and "Texp_K" in hr_win.columns:
            ax.plot(hr_win["time_utc"], hr_win["Texp_K"], color="black", linestyle="--", linewidth=1.0, label="Lopez Texp")
            ax.set_yscale("log")
        if col == "Bz":
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.7)
        ax.axvspan(shade_start, shade_end, color=shade_color, alpha=0.16)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    axes[0].axvspan(shade_start, shade_end, color=shade_color, alpha=0.16, label=shade_label)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[2].legend(loc="upper right", ncol=3, fontsize=8)

    if not hro_win.empty and hro_win["sym_h"].notna().any():
        axes[5].plot(hro_win["time_utc"], hro_win["sym_h"], color="#90a4ae", linewidth=0.6, alpha=0.6, label="1-min SYM-H")
    axes[5].plot(hr_win["time_utc"], hr_win["Dst"], color="#212121", linewidth=1.7, label="1-h Dst")
    axes[5].axhline(-50.0, color="orange", linestyle=":", linewidth=0.9)
    axes[5].axhline(-100.0, color="red", linestyle=":", linewidth=0.9)
    axes[5].axvspan(shade_start, shade_end, color=shade_color, alpha=0.16)
    axes[5].set_ylabel("Dst / SYM-H (nT)")
    axes[5].set_xlabel("UTC Time")
    axes[5].legend(loc="lower left", ncol=2, fontsize=8)
    axes[5].grid(True, alpha=0.3)

    axes[0].set_title(f"{case_id}: {title}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_case_studies(
    scored_all: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
    frozen_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Generate 12 detailed 1-minute HRO case studies (6 detections across ICME/Shock/SIR/HSS/superstorms,
    3 false alarms, 2 missed R&C ICMEs, and 1 missed Dst <= -50 moderate storm) in 2015 and 2024.
    """
    cfg = load_config(config_path)
    frozen_cfg = load_frozen_config(frozen_path)
    proc_dir = Path(cfg["_resolved_paths"]["processed_dir"])
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    res_dir = Path(cfg["_resolved_paths"]["results_dir"])
    cs_dir = res_dir / "case_studies"
    cs_dir.mkdir(parents=True, exist_ok=True)

    if scored_all is None:
        full_df = pd.read_parquet(proc_dir / "omni_hourly.parquet")
        scored_all = score_all_splits_from_frozen(full_df, frozen_cfg)

    cat_df = pd.read_csv(res_dir / "interval_catalogue_2010_2025.csv", keep_default_na=False)
    cat_df["start_dt"] = pd.to_datetime(cat_df["start"], utc=True)
    cat_df["end_dt"] = pd.to_datetime(cat_df["end"], utc=True)

    hro_files = {
        2015: raw_dir / "hro" / "omni_min2015.asc",
        2024: raw_dir / "hro" / "omni_min2024.asc",
    }

    # Find the missed moderate storm (Dst <= -50) in 2024 for inclusion
    df_2024 = scored_all.loc[scored_all["time_utc"].dt.year == 2024].copy()
    st_2024 = extract_dst_storms(df_2024, dst_threshold=-50.0, episode_gap_hours=48)
    cat_2024 = cat_df.loc[cat_df["year"] == 2024]
    missed_2024_storm = None
    for _, sr in st_2024.iterrows():
        tmin = sr["t_min"]
        hit = ((cat_2024["start_dt"] <= tmin) & (cat_2024["end_dt"] >= tmin - pd.Timedelta(hours=24))).any()
        if not hit:
            missed_2024_storm = sr
            break

    # Curated case-study roster (13 intervals: 6 detections + 2 pre-May-2024 false alarms + 2 unmatched non-geoeffective + 3 misses)
    cases: list[dict[str, Any]] = [
        # True positives across fit & test
        {"case_id": "CASE-01_SOL-0238", "kind": "True Positive (Fit Shock/ICME)", "year": 2015, "event_id": "SOL-0238", "alt_note": "St Patrick's Day storm: 1-min fast forward shock precedes sheath compression and rotating cloud ejecta."},
        {"case_id": "CASE-02_SOL-0254", "kind": "True Positive (Fit Multi-Shock)", "year": 2015, "event_id": "SOL-0254", "alt_note": "Summer Solstice storm: multiple interplanetary shocks resolve clearly in 1-min HRO."},
        {"case_id": "CASE-03_SOL-0267", "kind": "True Positive (Fit CIR/HSS)", "year": 2015, "event_id": "SOL-0267", "alt_note": "Non-ICME intense storm (Dst=-130 nT) driven by a stream interaction region + high-speed stream."},
        {"case_id": "CASE-04_SOL-0592", "kind": "True Positive (Test Superstorm)", "year": 2024, "event_id": "SOL-0592", "alt_note": "May 2024 Gannon superstorm (Dst=-406 nT): multi-CME complex ejecta."},
        {"case_id": "CASE-05_SOL-0620", "kind": "True Positive (Test Superstorm)", "year": 2024, "event_id": "SOL-0620", "alt_note": "October 2024 intense storm (Dst=-333 nT): extreme southward Bz (-42.2 nT)."},
        {"case_id": "CASE-06_SOL-0605", "kind": "True Positive (Test ICME)", "year": 2024, "event_id": "SOL-0605", "alt_note": "August 2024 ICME with clean cold Tp/Texp < 0.5 flux rope."},
        # Pre-May-2024 intervals (within full R&C ICME and CfA Wind shock coverage; quiet Dst > -30 nT)
        {"case_id": "CASE-07_SOL-0234", "kind": "unmatched, non-geoeffective (Pre-May-2024 Fit)", "year": 2015, "event_id": "SOL-0234", "alt_note": "Unmatched, non-geoeffective (within full CfA Wind + R&C coverage): SIR-like compression (|B|=18.8 nT) with near-zero/northward Bz (min -0.6 nT); absent from R&C ICME/CfA shock lists and Dst stayed -20 nT."},
        {"case_id": "CASE-08_SOL-0584", "kind": "False Alarm (Pre-May-2024 Test)", "year": 2024, "event_id": "SOL-0584", "alt_note": "Pre-May-2024 false alarm (within CfA Wind coverage through 2024-05-13): triggered on V / Tp_Texp deviation without enhanced |B| (4.4 nT) or southward Bz (-0.5 nT); Dst stayed -28 nT."},
        # Late-2024 unmatched, non-geoeffective intervals (outside CfA shock coverage, which ends 2024-05-13)
        {"case_id": "CASE-09_SOL-0622", "kind": "unmatched, non-geoeffective (Test)", "year": 2024, "event_id": "SOL-0622", "alt_note": "Unmatched, non-geoeffective: compressed |B| (24.3 nT) with 16:30 UT 1-min jump and mostly northward Bz (Dst=-20 nT). Note CfA Wind shock list ends 2024-05-13, so a shock cannot be ruled out by CfA coverage."},
        {"case_id": "CASE-10_SOL-0623", "kind": "unmatched, non-geoeffective (Test)", "year": 2024, "event_id": "SOL-0623", "alt_note": "Unmatched, non-geoeffective: clear 04:53 UT 1-min shock/SIR pulse (dV=155.1 km/s, B=15.4 nT) with northward Bz (min -0.8 nT, Dst=-4 nT). Unmatched to CfA solely due to the CfA shock coverage gap after 2024-05-13."},
        # Missed R&C ICMEs in 2024
        {"case_id": "CASE-11_MISS_ICME_20240103", "kind": "Missed ICME (Test)", "year": 2024, "start": "2024-01-03T15:10:00Z", "end": "2024-01-04T10:00:00Z", "alt_note": "Weak/moderate R&C ICME (B~7 nT, V~450 km/s, Dst_min=+3 nT) below s_high=0.9632 (|M|<3.68)."},
        {"case_id": "CASE-12_MISS_ICME_20240123", "kind": "Missed ICME (Test)", "year": 2024, "start": "2024-01-23T23:00:00Z", "end": "2024-01-25T06:00:00Z", "alt_note": "Weak slow R&C ICME (B~4 nT, V~440 km/s, Dst_min=+2 nT) without geoeffectiveness or strong field jump."},
    ]
    if missed_2024_storm is not None:
        tm = missed_2024_storm["t_min"]
        cases.append(
            {
                "case_id": "CASE-13_MISS_MOD_STORM_2024",
                "kind": "Missed Moderate Storm (Test, Dst<=-50)",
                "year": 2024,
                "start": (tm - pd.Timedelta(hours=12)).isoformat(),
                "end": (tm + pd.Timedelta(hours=2)).isoformat(),
                "alt_note": f"Moderate storm (min Dst={missed_2024_storm['min_dst']:.0f} nT at {tm.isoformat()}): a single hour crossed s_high (s=0.9645, |M|=3.71 at Bz=-7.8 nT), but neighboring hours stayed below s_low=0.90 so the 3 h minimum-duration filter pruned it.",
            }
        )

    summary_rows: list[dict[str, Any]] = []
    card_md: list[str] = [
        f"# 1-Minute OMNI HRO Case Studies & Per-Event Cards ({len(cases)} Intervals)",
        "",
        "Covers 6 catalogue/storm detections (spanning ICME, Shock, SIR, HSS, and superstorms), "
        "1 pre-May-2024 false alarm (within full R&C ICME and CfA Wind shock coverage), "
        "3 `unmatched, non-geoeffective` intervals (SOL-0234 pre-May-2024 SIR-like compression within coverage, plus SOL-0622 and SOL-0623 noting the CfA shock coverage gap after 2024-05-13), "
        "2 missed Richardson & Cane ICMEs, and 1 missed moderate storm (`Dst <= -50 nT`), "
        "using `omni_min2015.asc` (`fit`) and `omni_min2024.asc` (`test`).",
        "",
    ]

    for c in cases:
        yr = int(c["year"])
        if "event_id" in c:
            row = cat_df.loc[cat_df["event_id"] == c["event_id"]].iloc[0]
            t_s = row["start_dt"]
            t_e = row["end_dt"]
            shade_color = "#e53935" if ("False Alarm" in c["kind"] or "unmatched" in c["kind"]) else "#1e88e5"
            shade_label = "Detected Interval (Statistical Anomaly)" if row["evidence_grade"] != "catalogue-supported" else "Detected Interval (Catalogue-Supported)"
            meta_info = row.to_dict()
        else:
            t_s = pd.Timestamp(c["start"])
            t_e = pd.Timestamp(c["end"])
            shade_color = "#fb8c00"
            shade_label = "Missed Catalogue/Storm Window"
            meta_info = {}

        pad_s = t_s - pd.Timedelta(hours=12)
        pad_e = t_e + pd.Timedelta(hours=24)
        hr_win = scored_all.loc[(scored_all["time_utc"] >= pad_s) & (scored_all["time_utc"] <= pad_e)].copy()
        hro_win = preprocess_hro_window(hro_files[yr], pad_s.isoformat(), pad_e.isoformat())
        hro_sum = _summarize_hro_onset(hro_win)

        # Peak Global Robust Z inside [t_s, t_e] and Dst inside [t_s, t_e + 24h)
        in_win = scored_all.loc[(scored_all["time_utc"] >= t_s) & (scored_all["time_utc"] < t_e)]
        dst_post_win = scored_all.loc[(scored_all["time_utc"] >= t_s) & (scored_all["time_utc"] < t_e + pd.Timedelta(hours=24))]
        peak_s = float(in_win["s_global_rz"].max()) if not in_win.empty and in_win["s_global_rz"].notna().any() else np.nan
        peak_raw = float(in_win["raw_global_rz"].max()) if not in_win.empty and in_win["raw_global_rz"].notna().any() else np.nan
        min_dst_w = float(dst_post_win["Dst"].min()) if dst_post_win["Dst"].notna().any() else np.nan

        png_name = f"{c['case_id']}.png"
        _plot_event_card(
            case_id=c["case_id"],
            title=f"{c['kind']} ({t_s.strftime('%Y-%m-%d %H:%M')} to {t_e.strftime('%Y-%m-%d %H:%M UTC')})",
            hr_win=hr_win,
            hro_win=hro_win,
            shade_start=t_s,
            shade_end=t_e,
            shade_color=shade_color,
            shade_label=shade_label,
            out_png=cs_dir / png_name,
        )

        # Build signatures present / absent summary
        pres = []
        abs_sig = []
        if in_win["B"].max() >= 10.0:
            pres.append(f"enhanced |B| ({in_win['B'].max():.1f} nT)")
        else:
            abs_sig.append(f"|B| <= 10 nT (max {in_win['B'].max():.1f} nT)")
        if in_win["Bz"].min() <= -5.0:
            pres.append(f"southward Bz (min {in_win['Bz'].min():.1f} nT)")
        else:
            abs_sig.append(f"weak/northward Bz (min {in_win['Bz'].min():.1f} nT)")
        if (in_win["Tp_Texp"] < 0.5).sum() >= 6:
            pres.append(f"low Tp/Texp (<0.5 for {(in_win['Tp_Texp']<0.5).sum()}h)")
        else:
            abs_sig.append("no sustained Tp/Texp < 0.5")
        if in_win["V"].max() >= 500.0:
            pres.append(f"high V (max {in_win['V'].max():.0f} km/s)")

        lbl = meta_info.get("physical_label", "Missed (below threshold)")
        conf = meta_info.get("confidence", "n/a")
        grade = meta_info.get("evidence_grade", "missed")
        cat_m = meta_info.get("catalogue_match", "R&C_ICME" if "ICME" in c["kind"] else "no_match")

        summary_rows.append(
            {
                "case_id": c["case_id"],
                "kind": c["kind"],
                "year": yr,
                "start_utc": t_s.isoformat(),
                "end_utc": t_e.isoformat(),
                "peak_s_global_rz": round(peak_s, 4) if np.isfinite(peak_s) else np.nan,
                "peak_M_global_rz": round(peak_raw, 2) if np.isfinite(peak_raw) else np.nan,
                "min_dst_nt": round(min_dst_w, 1) if np.isfinite(min_dst_w) else np.nan,
                "physical_label": lbl,
                "evidence_grade": grade,
                "confidence": conf,
                "catalogue_match": cat_m,
                **hro_sum,
            }
        )

        card_md.extend(
            [
                f"## {c['case_id']} — {c['kind']}",
                "",
                f"- **Window**: `{t_s.isoformat()}` to `{t_e.isoformat()}`",
                f"- **Detector score**: peak `s_global_rz = {peak_s:.4f}` (`max |M| = {peak_raw:.2f}`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = {min_dst_w:.1f} nT`",
                f"- **Classification**: label=`{lbl}`, evidence_grade=`{grade}`, confidence=`{conf}`, catalogue_match=`{cat_m}`",
                f"- **1-min HRO diagnostics**: `{hro_sum['n_1min_rows']}` rows, mean `percent_interp = {hro_sum['pct_interp_mean']}%`, median `timeshift = {hro_sum['timeshift_med_s']} s`, max 1-min `dV = {hro_sum['max_1min_dV']} km/s`, max 1-min `d|B| = {hro_sum['max_1min_dB']} nT`, `SYM/H min = {hro_sum['sym_h_min']} nT`, 1-min shock onset=`{hro_sum['shock_onset_1min_utc']}`",
                f"- **Signatures present**: {', '.join(pres) if pres else 'none'}",
                f"- **Signatures absent**: {', '.join(abs_sig) if abs_sig else 'none'}",
                f"- **Interpretation / alternative explanation**: {c['alt_note']}",
                f"- **Plot**: `{png_name}`",
                "",
            ]
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(cs_dir / "case_studies_summary.csv", index=False)
    (cs_dir / "case_studies_report.md").write_text("\n".join(card_md) + "\n", encoding="utf-8")

    return {
        "case_studies_dir": str(cs_dir),
        "n_cases": len(sum_df),
        "summary_csv": str(cs_dir / "case_studies_summary.csv"),
    }
