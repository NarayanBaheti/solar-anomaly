"""Single-command reproducible entrypoint for solar-anomaly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.case_studies import run_case_studies
from src.catalogue_match import build_full_catalogue
from src.download import download_all
from src.dst import run_dst_analysis
from src.eda import run_eda
from src.ensemble import run_phase3_ml_and_ensemble
from src.evaluate import run_locked_test_evaluation
from src.posthoc_diagnostic import run_posthoc_driver_diagnostic
from src.preprocess import run_preprocessing
from src.stat_detect import run_phase2_statistical


def main() -> None:
    parser = argparse.ArgumentParser(description="Solar wind anomaly detection pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--phase1", action="store_true", help="Run Phase 1 (download + preprocess)")
    parser.add_argument("--phase2", action="store_true", help="Run Phase 2 (EDA + statistical detectors, 2010-2022 only)")
    parser.add_argument("--phase3", action="store_true", help="Run Phase 3 (ML + ensembles, 2010-2022 only)")
    parser.add_argument("--phase4-test", action="store_true", help="Run locked 2023-2025 test evaluation once using frozen_config.yaml")
    parser.add_argument("--phase4-catalogue-dst", action="store_true", help="Run post-hoc driver diagnostic, 2010-2025 interval catalogue, and Dst analysis")
    parser.add_argument("--phase4-cases", action="store_true", help="Run 1-min HRO case studies and event cards")
    parser.add_argument("--skip-download", action="store_true", help="Reuse existing raw files")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw files")
    parser.add_argument(
        "--with-hro",
        action="store_true",
        help="Also download OMNI 1-min HRO files for configured case-study years",
    )
    args = parser.parse_args()

    run_all_flag = not (args.phase1 or args.phase2 or args.phase3 or args.phase4_test or args.phase4_catalogue_dst or args.phase4_cases)

    if args.phase1 or run_all_flag:
        if not args.skip_download:
            dl_res = download_all(
                config_path=args.config,
                force=args.force_download,
                with_hro=args.with_hro,
            )
            print(
                f"[download] files={dl_res['n_files_recorded']} "
                f"icme_rows={dl_res['icme_rows']} cfa_shocks={dl_res['cfa_shock_rows']}"
            )

        prep_res = run_preprocessing(config_path=args.config)
        s = prep_res["summary"]
        print(
            f"[preprocess] rows={s['n_rows']} parquet={prep_res['parquet_path']} "
            f"report={prep_res['report_path']}"
        )

    if args.phase2 or run_all_flag:
        eda_res = run_eda(config_path=args.config)
        print(
            f"[eda] rows={eda_res['n_rows_eda']} dir={eda_res['eda_dir']} "
            f"fit_icmes={eda_res['fit_icme_count']}"
        )
        stat_res = run_phase2_statistical(config_path=args.config)
        print(
            f"[stat] provisional_s={stat_res['provisional_s_threshold']} ({stat_res['status']}) "
            f"intervals={stat_res['first_catalogue_intervals']} "
            f"tune_icme={stat_res['tune_icme_hits']}/{stat_res['tune_icme_total']}"
        )

    if args.phase3 or run_all_flag:
        ml_res = run_phase3_ml_and_ensemble(config_path=args.config)
        print(
            f"[ml+ens] configs={ml_res['n_configs_evaluated']} "
            f"winner={ml_res['winner_name']} "
            f"icme={ml_res['winner_hits']}/{ml_res['winner_icme_total']} "
            f"storms={ml_res['winner_storm_hits']}/{ml_res['winner_storm_total']}"
        )

    if args.phase4_test or run_all_flag:
        test_res = run_locked_test_evaluation(config_path=args.config)
        pm = test_res["primary_metrics"]
        print(
            f"[test-eval] primary={test_res['primary_name']} "
            f"flagged={pm['interval_flagged_pct']:.2f}% "
            f"icme={pm['icme_hits']}/{pm['icme_total']} "
            f"dst50={pm['storm50_hits']}/{pm['storm50_total']} "
            f"dst100={pm['storm100_hits']}/{pm['storm100_total']}"
        )

    scored_all_shared = None
    if args.phase4_catalogue_dst or args.phase4_cases or run_all_flag:
        from src.config import load_config
        from src.evaluate import (
            export_precomputed_scores_for_app,
            load_frozen_config,
            score_all_splits_from_frozen,
        )
        import pandas as pd

        cfg_loaded = load_config(args.config)
        frozen_loaded = load_frozen_config()
        full_df = pd.read_parquet(Path(cfg_loaded["_resolved_paths"]["processed_dir"]) / "omni_hourly.parquet")
        scored_all_shared = score_all_splits_from_frozen(full_df, frozen_loaded)
        pre_pq = export_precomputed_scores_for_app(
            scored_all_shared,
            Path(cfg_loaded["_resolved_paths"]["results_dir"]),
        )
        print(f"[export] precomputed_scores={pre_pq}")

    if args.phase4_catalogue_dst or run_all_flag:
        ph_res = run_posthoc_driver_diagnostic(scored_all=scored_all_shared, config_path=args.config)
        print(f"[posthoc] dir={ph_res['posthoc_dir']}")
        cat_res = build_full_catalogue(scored_all=scored_all_shared, config_path=args.config)
        print(
            f"[catalogue] intervals={cat_res['n_intervals']} "
            f"grades={cat_res['grade_counts']} csv={cat_res['catalogue_csv']}"
        )
        dst_res = run_dst_analysis(config_path=args.config)
        print(
            f"[dst] intense_missed={dst_res['n_intense_missed']}/{dst_res['n_intense_storms_total']} "
            f"peak_Ey_lag={dst_res['peak_ey_dst_lag_h']}h (r={dst_res['peak_ey_dst_pearson']})"
        )

    if args.phase4_cases or run_all_flag:
        cs_res = run_case_studies(scored_all=scored_all_shared, config_path=args.config)
        print(f"[cases] n_cases={cs_res['n_cases']} dir={cs_res['case_studies_dir']}")

    if run_all_flag:
        print("[info] Streamlit app pending final phase.")


if __name__ == "__main__":
    main()
