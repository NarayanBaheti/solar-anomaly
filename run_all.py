"""Single-command reproducible entrypoint for solar-anomaly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.download import download_all
from src.eda import run_eda
from src.ensemble import run_phase3_ml_and_ensemble
from src.preprocess import run_preprocessing
from src.stat_detect import run_phase2_statistical


def main() -> None:
    parser = argparse.ArgumentParser(description="Solar wind anomaly detection pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--phase1", action="store_true", help="Run Phase 1 (download + preprocess)")
    parser.add_argument("--phase2", action="store_true", help="Run Phase 2 (EDA + statistical detectors, 2010-2022 only)")
    parser.add_argument("--phase3", action="store_true", help="Run Phase 3 (ML + ensembles, 2010-2022 only)")
    parser.add_argument("--skip-download", action="store_true", help="Reuse existing raw files")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw files")
    parser.add_argument(
        "--with-hro",
        action="store_true",
        help="Also download OMNI 1-min HRO files for configured case-study years",
    )
    args = parser.parse_args()

    run_all_flag = not (args.phase1 or args.phase2 or args.phase3)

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

    if run_all_flag:
        print("[info] Phase 4 (locked test evaluation & interpretation) not yet enabled.")


if __name__ == "__main__":
    main()
