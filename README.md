# Solar Wind Anomaly Detection (`solar-anomaly`)

Reproducible Python pipeline for detecting unusual variations in near-Earth solar wind conditions (2010–2025), comparing statistical and unsupervised machine learning detectors, cross-referencing with physical signatures and published event catalogues, and measuring geomagnetic association via the Dst index.

## Project Layout

```
solar-anomaly/
├── config.yaml           # Periods, data URLs, OMNI2 column definitions, parameters, paths
├── requirements.txt      # Python dependencies
├── run_all.py            # Reproducible CLI entrypoint
├── data/
│   ├── raw/              # Unmodified downloaded data + SHA-256 manifest
│   └── processed/        # Cleaned hourly Parquet dataset
├── src/
│   ├── config.py         # Configuration loader
│   ├── download.py       # Raw data acquisition + SHA-256 manifest + catalogue parsing
│   ├── preprocess.py     # QC, UTC grid alignment, Dst cross-check, missingness handling
│   ├── features.py       # Trailing-only engineered physical and rolling features
│   ├── stat_detect.py    # Phase 2: Global/rolling robust Z & CUSUM
│   ├── ml_detect.py      # Phase 3: Isolation Forest, LOF, MinCovDet
│   ├── ensemble.py       # Phase 3: Percentile normalisation & ensemble
│   ├── intervals.py      # Phase 4: Hysteresis interval consolidation
│   ├── catalogue_match.py# Phase 4: ICME/shock matching & rule-based labels
│   ├── dst.py            # Phase 4: Geomagnetic Dst analysis
│   └── evaluate.py       # Phase 4: Recall-vs-alarm curves & random baselines
├── notebooks/            # Exploratory notebooks
├── app/app.py            # Optional Streamlit + Plotly explorer
├── tests/                # Unit tests (fill values, alignment, trailing windows, gaps)
└── results/              # Data quality reports, figures, catalogues
```

## Quickstart (Phase 1)

From inside `solar-anomaly/`:

```bash
python run_all.py --phase1
```

To also download OMNI 1-minute HRO files for the configured case-study years:

```bash
python run_all.py --phase1 --with-hro
```

Run unit tests:

```bash
pytest -v
```

## Known Data & Catalogue Limitations

- **Shock list coverage gap**: CfA Wind shocks cover `2010-01` through `2024-05-13` (missing late 2024 and all of 2025); CfA ACE shocks stop after `2014`. `ipshocks.fi` no longer serves the Helsinki shock database (`ipshocks.helsinki.fi` timed out). Consequently, shock validation in `2024-06`–`2025-12` (and ACE after `2014`) relies on Section 11 physical jump rules and 1-min OMNI HRO inspection rather than an external shock catalogue.
- **SIR/HSS coverage**: Grandin et al. (2019) ends in 2017, so Phase 4 labels SIRs and HSSs via the Section 11 physical rules.
- **Missed 8% alarm-rate target on 2023–2025**: The frozen `Global Robust Z` model (`s_high = 0.9632`) exceeded the 8% S3 alarm-burden target on the locked `2023–2025` test set (`14.04%` overall, peaking at `18.23%` in `2025`). Post-hoc diagnostics show two compounding causes: (1) `s_high = 0.9632` was calibrated to yield `5.0%` flagged hours on the unusually quiet rising-phase `2020–2022` tune window (when the same threshold already flagged `7.08%` in `2010–2019` `fit`), and (2) Solar Cycle 25 peak activity brought strong `Bz` excursions in `2023–2024` and a surge in `V`-driven high-speed streams in `2025` (`8.62%` of all hours / `47.3%` of flagged hours) relative to the fixed `2010–2019` baseline.
- **Future work**: Adaptive **rolling baselines** (e.g., 27-day trailing robust Z or hybrid rolling-plus-severity thresholds and slow/fast-wind regime-aware baselines) to keep alarm burden bounded across solar-cycle maxima without losing ICME/storm recall.

