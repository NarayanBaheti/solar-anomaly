# Phase 3 Model & Ensemble Selection Rule (Pre-Registered Before Running)

1. **Evaluation Split & Leakage Guard**:
   - All scalers (`RobustScaler`), ML models (`IsolationForest`, `LocalOutlierFactor(novelty=True)`, `MinCovDet`), and empirical score percentiles are fit **strictly on `fit` (2010–2019)**.
   - All hyperparameter comparisons, ablation checks, ensemble comparisons, and threshold calibrations are evaluated **strictly on `tune` (2020–2022)**.
   - Locked `test` (**2023–2025**) remains **completely untouched**.

2. **Primary Operating Criterion**:
   - Compare every statistical detector, ML model configuration, 5-feature ablation, and ensemble variant at **5% interval-flagged hours on 2020–2022** (calibrated after hysteresis, 6 h merging, and 3 h minimum-duration filtering).
   - Report **3%** and **7%** interval-flagged hours as sensitivity checks.

3. **Decision / Parsimony Rule**:
   - Prefer the configuration with the **highest ICME recall** (`±6 h` overlap with the 33 Richardson & Cane ICMEs in 2020–2022) at **5% interval-flagged hours**.
   - **Parsimony tie-breaker**: if two methods are **within 2 ICME events** (`|hits_A - hits_B| <= 2`), **choose the simpler method** according to the pre-registered complexity hierarchy:
     1. Univariate fixed threshold (`Baseline |B|`)
     2. Univariate global robust Z (`Global Robust Z`)
     3. Stateful/local univariate (`Rolling Robust Z`, `CUSUM (reset h=8)`)
     4. Single parametric covariance model (`MinCovDet` — `5f` simpler than `8f`)
     5. Single non-parametric ML model (`Isolation Forest`, `LOF` — `5f` simpler than `8f`)
     6. Multi-detector ensemble (fewer members simpler than more members)

4. **Supporting Diagnostics Reported for Every Configuration**:
   - Paired bootstrap differences (`2,000` event resamples) against `Global Robust Z` (95% CI, concordance counts, and two-sided paired p-value).
   - Storm recall for `Dst <= -50 nT` episodes in `2020–2022` (preceding 24 h window through storm minimum).
   - Onset offset (`interval start - catalogued disturbance time`, median and IQR in hours).
   - Random-shift baseline (`1,000` circular shifts) and pairwise Jaccard overlap at 5%.
   - All ensemble variants tested with and without the weaker statistical detectors (`Rolling Robust Z`, `CUSUM`).
