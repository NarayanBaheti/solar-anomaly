# Phase 1 Data Quality Report

- **Hourly grid**: `2010-01-01T00:00:00+00:00` to `2025-12-31T23:00:00+00:00` (**140,256** hours)
- **Exact duplicates dropped**: 0
- **Latest valid plasma hour**: `2025-12-31T23:00:00+00:00`
- **Latest valid IMF hour**: `2025-12-31T23:00:00+00:00`
- **Rows with 1–2 h interpolation (for delta/rolling features only)**: 195 (0.14%)
- **Rows with plasma missing while IMF B present (`plasma_missing`)**: 1,188 (0.85%)
- **Rows flagged for review (`qc_flag`)**: 579

## 1. Missingness and Gap-Length Distribution

| Parameter | Missing Hours | Missing % | # Gaps | Max Gap (h) | 1–2 h | 3–6 h | 7–24 h | >24 h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V | 720 | 0.51% | 129 | 28 | 66 | 27 | 34 | 2 |
| Np | 1,407 | 1.00% | 222 | 54 | 109 | 46 | 59 | 8 |
| Tp | 883 | 0.63% | 200 | 28 | 127 | 33 | 38 | 2 |
| B | 352 | 0.25% | 40 | 28 | 10 | 10 | 18 | 2 |
| Bz | 378 | 0.27% | 41 | 28 | 10 | 9 | 20 | 2 |
| Dst | 0 | 0.00% | 0 | 0 | 0 | 0 | 0 | 0 |

## 2. Missingness (%) by Chronological Split

| split   |    V |   Np |   Tp |    B |   Bz |   Dst |
|:--------|-----:|-----:|-----:|-----:|-----:|------:|
| fit     | 0.02 | 0.77 | 0.17 | 0.01 | 0.04 |     0 |
| tune    | 0.95 | 1.05 | 0.97 | 0.82 | 0.82 |     0 |
| test    | 1.73 | 1.73 | 1.82 | 0.49 | 0.49 |     0 |

## 3. Missingness (%) by Year

|   year |    V |   Np |   Tp |    B |   Bz |   Dst |
|-------:|-----:|-----:|-----:|-----:|-----:|------:|
|   2010 | 0.05 | 1.47 | 0.56 | 0    | 0    |     0 |
|   2011 | 0.01 | 0.83 | 0.24 | 0    | 0    |     0 |
|   2012 | 0.05 | 0.96 | 0.5  | 0    | 0    |     0 |
|   2013 | 0    | 0.09 | 0.03 | 0    | 0    |     0 |
|   2014 | 0    | 2.98 | 0.09 | 0    | 0    |     0 |
|   2015 | 0    | 0.34 | 0.08 | 0    | 0    |     0 |
|   2016 | 0    | 0.26 | 0.05 | 0.01 | 0.01 |     0 |
|   2017 | 0.07 | 0.11 | 0.14 | 0.07 | 0.37 |     0 |
|   2018 | 0    | 0.02 | 0    | 0    | 0    |     0 |
|   2019 | 0    | 0.63 | 0.03 | 0    | 0    |     0 |
|   2020 | 0.01 | 0.06 | 0.02 | 0    | 0    |     0 |
|   2021 | 2.42 | 2.68 | 2.42 | 2.48 | 2.48 |     0 |
|   2022 | 0.42 | 0.42 | 0.46 | 0    | 0    |     0 |
|   2023 | 2.18 | 2.18 | 2.28 | 0.55 | 0.55 |     0 |
|   2024 | 2.31 | 2.31 | 2.4  | 0.36 | 0.36 |     0 |
|   2025 | 0.7  | 0.7  | 0.76 | 0.55 | 0.55 |     0 |

## 4. Physical Validity and Plausibility Checks

| Check | Count | Action |
| --- | ---: | --- |
| `impossible_nonpositive_V` | 0 | Set to NaN (physically impossible) |
| `impossible_nonpositive_Np` | 0 | Set to NaN (physically impossible) |
| `impossible_nonpositive_Tp` | 0 | Set to NaN (physically impossible) |
| `impossible_nonpositive_B` | 0 | Set to NaN (physically impossible) |
| `impossible_abs_bz_gt_b` | 0 | Set to NaN (physically impossible) |
| `flag_V_below_200` | 0 | Kept raw value, set qc_flag=True |
| `flag_V_above_2500` | 0 | Kept raw value, set qc_flag=True |
| `flag_Np_above_200` | 0 | Kept raw value, set qc_flag=True |
| `flag_B_above_100` | 0 | Kept raw value, set qc_flag=True |
| `flag_low_n_imf` | 35 | Kept raw value, set qc_flag=True |
| `flag_low_n_plasma` | 545 | Kept raw value, set qc_flag=True |

## 5. Kyoto Dst Version Boundaries and OMNI2 Word 41 Alignment

- Compared hours: **140,256** | Exact matches: **140,256** | Overall MAE: **0.0 nT** | Max |diff|: **0.0 nT**

| Dst Version | Hours | Start UTC | End UTC | Exact Matches | MAE (nT) | Max |diff| (nT) |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| final | 96,432 | `2010-01-01T00:00:00+00:00` | `2020-12-31T23:00:00+00:00` | 96,432 / 96,432 | 0.0000 | 0.0 |
| provisional | 43,824 | `2021-01-01T00:00:00+00:00` | `2025-12-31T23:00:00+00:00` | 43,824 / 43,824 | 0.0000 | 0.0 |

## 6. Intense Storm (Dst <= -100 nT) Data-Completeness Audit (+/-24 h around Dst Min)

- Distinct intense storm episodes (48 h separation): **51** (saved to `intense_storm_missingness.csv`)

|   episode | split   | t_min_utc                 |   min_dst_nt |   hours_le_threshold |   window_hours |   V_miss_pct |   Np_miss_pct |   Tp_miss_pct |   B_miss_pct |   Bz_miss_pct |
|----------:|:--------|:--------------------------|-------------:|---------------------:|---------------:|-------------:|--------------:|--------------:|-------------:|--------------:|
|         1 | fit     | 2011-08-06T03:00:00+00:00 |         -115 |                    2 |             49 |         0    |          0    |          0    |         0    |          0    |
|         2 | fit     | 2011-09-26T23:00:00+00:00 |         -118 |                    4 |             49 |         0    |          0    |          0    |         0    |          0    |
|         3 | fit     | 2011-10-25T01:00:00+00:00 |         -147 |                    9 |             49 |         0    |          0    |          0    |         0    |          0    |
|         4 | fit     | 2012-03-09T08:00:00+00:00 |         -145 |                   11 |             49 |         0    |          0    |          0    |         0    |          0    |
|         5 | fit     | 2012-04-24T04:00:00+00:00 |         -120 |                    7 |             49 |         0    |          0    |          0    |         0    |          0    |
|         6 | fit     | 2012-07-15T16:00:00+00:00 |         -139 |                   26 |             49 |         0    |          0    |          0    |         0    |          0    |
|         7 | fit     | 2012-10-01T04:00:00+00:00 |         -122 |                    6 |             49 |         0    |          0    |          0    |         0    |          0    |
|         8 | fit     | 2012-10-09T08:00:00+00:00 |         -109 |                    5 |             49 |         0    |          0    |          0    |         0    |          0    |
|         9 | fit     | 2012-11-14T07:00:00+00:00 |         -108 |                    4 |             49 |         0    |          0    |          0    |         0    |          0    |
|        10 | fit     | 2013-03-17T20:00:00+00:00 |         -132 |                    5 |             49 |         0    |          0    |          0    |         0    |          0    |
|        11 | fit     | 2013-06-01T08:00:00+00:00 |         -124 |                    6 |             49 |         0    |          0    |          0    |         0    |          0    |
|        12 | fit     | 2013-06-29T06:00:00+00:00 |         -102 |                    5 |             49 |         0    |          0    |          0    |         0    |          0    |
|        13 | fit     | 2014-02-19T08:00:00+00:00 |         -119 |                    2 |             49 |         0    |          0    |          0    |         0    |          0    |
|        14 | fit     | 2015-01-07T11:00:00+00:00 |         -107 |                    5 |             49 |         0    |          0    |          0    |         0    |          0    |
|        15 | fit     | 2015-03-17T22:00:00+00:00 |         -234 |                   20 |             49 |         0    |          0    |          0    |         0    |          0    |
|        16 | fit     | 2015-06-23T04:00:00+00:00 |         -198 |                   19 |             49 |         0    |          0    |          0    |         0    |          0    |
|        17 | fit     | 2015-08-27T20:00:00+00:00 |         -103 |                    5 |             49 |         0    |          0    |          0    |         0    |          0    |
|        18 | fit     | 2015-09-09T12:00:00+00:00 |         -105 |                    3 |             49 |         0    |          0    |          0    |         0    |          0    |
|        19 | fit     | 2015-10-07T22:00:00+00:00 |         -130 |                    7 |             49 |         0    |          0    |          0    |         0    |          0    |
|        20 | fit     | 2015-12-20T22:00:00+00:00 |         -166 |                   19 |             49 |         0    |          0    |          0    |         0    |          0    |
|        21 | fit     | 2016-01-01T00:00:00+00:00 |         -116 |                    4 |             49 |         0    |          0    |          0    |         0    |          0    |
|        22 | fit     | 2016-01-20T16:00:00+00:00 |         -101 |                    1 |             49 |         0    |          0    |          0    |         0    |          0    |
|        23 | fit     | 2016-10-13T17:00:00+00:00 |         -110 |                    6 |             49 |         0    |          0    |          0    |         0    |          0    |
|        24 | fit     | 2017-05-28T07:00:00+00:00 |         -146 |                    7 |             49 |         0    |          0    |          0    |         0    |          0    |
|        25 | fit     | 2017-09-08T01:00:00+00:00 |         -148 |                   18 |             49 |         0    |          0    |          0    |         0    |          0    |
|        26 | fit     | 2018-08-26T07:00:00+00:00 |         -176 |                   10 |             49 |         0    |          0    |          0    |         0    |          0    |
|        27 | tune    | 2021-11-04T13:00:00+00:00 |         -105 |                    2 |             49 |         0    |          0    |          0    |         0    |          0    |
|        28 | test    | 2023-02-27T12:00:00+00:00 |         -132 |                    9 |             49 |        18.37 |         18.37 |         18.37 |         0    |          0    |
|        29 | test    | 2023-03-24T02:00:00+00:00 |         -163 |                   13 |             49 |         0    |          0    |          0    |         0    |          0    |
|        30 | test    | 2023-04-24T05:00:00+00:00 |         -213 |                   20 |             49 |         0    |          0    |          0    |         0    |          0    |
|        31 | test    | 2023-11-05T19:00:00+00:00 |         -163 |                   19 |             49 |         0    |          0    |          2.04 |         0    |          0    |
|        32 | test    | 2023-12-01T13:00:00+00:00 |         -108 |                    3 |             49 |         0    |          0    |          0    |         0    |          0    |
|        33 | test    | 2024-03-03T19:00:00+00:00 |         -112 |                    3 |             49 |         0    |          0    |          0    |         0    |          0    |
|        34 | test    | 2024-03-24T20:00:00+00:00 |         -128 |                    7 |             49 |         0    |          0    |          0    |         0    |          0    |
|        35 | test    | 2024-04-19T19:00:00+00:00 |         -117 |                    3 |             49 |         0    |          0    |          0    |         0    |          0    |
|        36 | test    | 2024-05-11T02:00:00+00:00 |         -406 |                   44 |             49 |         0    |          0    |          0    |         0    |          0    |
|        37 | test    | 2024-06-28T12:00:00+00:00 |         -107 |                    1 |             49 |        10.2  |         10.2  |         10.2  |         0    |          0    |
|        38 | test    | 2024-08-04T17:00:00+00:00 |         -100 |                    1 |             49 |         0    |          0    |          0    |         0    |          0    |
|        39 | test    | 2024-08-12T16:00:00+00:00 |         -188 |                   20 |             49 |        12.24 |         12.24 |         12.24 |        12.24 |         12.24 |
|        40 | test    | 2024-09-12T14:00:00+00:00 |         -121 |                    9 |             49 |         0    |          0    |          0    |         0    |          0    |
|        41 | test    | 2024-09-17T08:00:00+00:00 |         -121 |                    9 |             49 |         0    |          0    |          0    |         0    |          0    |
|        42 | test    | 2024-10-08T07:00:00+00:00 |         -148 |                   10 |             49 |         0    |          0    |          0    |         0    |          0    |
|        43 | test    | 2024-10-11T01:00:00+00:00 |         -333 |                   26 |             49 |         0    |          0    |          0    |         0    |          0    |
|        44 | test    | 2024-11-09T12:00:00+00:00 |         -101 |                    1 |             49 |         0    |          0    |          0    |         0    |          0    |
|        45 | test    | 2025-01-01T15:00:00+00:00 |         -212 |                   17 |             49 |         0    |          0    |          0    |         0    |          0    |
|        46 | test    | 2025-04-16T17:00:00+00:00 |         -138 |                    8 |             49 |         0    |          0    |          0    |         0    |          0    |
|        47 | test    | 2025-06-01T13:00:00+00:00 |         -119 |                   13 |             49 |         0    |          0    |          2.04 |         0    |          0    |
|        48 | test    | 2025-06-13T20:00:00+00:00 |         -101 |                    2 |             49 |         0    |          0    |          0    |         0    |          0    |
|        49 | test    | 2025-09-30T07:00:00+00:00 |         -106 |                    2 |             49 |         0    |          0    |          0    |         0    |          0    |
|        50 | test    | 2025-11-06T06:00:00+00:00 |         -116 |                    1 |             49 |         0    |          0    |          0    |         0    |          0    |
|        51 | test    | 2025-11-12T04:00:00+00:00 |         -217 |                   27 |             49 |         0    |          0    |          0    |         0    |          0    |

## 7. Known Reference Catalogue Coverage Limitations

- **CfA Interplanetary Shock Database (Wind & ACE)**: Downloaded `wi_2010.html`–`wi_2024.html` (230 Wind shocks, `2010-01-11` to `2024-05-13`) and `ac_master_2010.html`–`ac_master_2014.html` (20 ACE shocks, stopping after 2014). Wind shocks do not cover late 2024–2025, and ACE shocks do not cover 2015–2025.
- **Helsinki IPShocks (`ipshocks.fi` / `ipshocks.helsinki.fi`)**: The `ipshocks.fi` domain no longer hosts the Helsinki shock database, and `ipshocks.helsinki.fi` timed out when probed; therefore no Helsinki shock list is available.
- **Grandin et al. (2019) HSS/SIR list**: Covers 1995–2017 only (absent for 2018–2025).
- **Impact / Mitigation**: Richardson & Cane's ICME list covers the full 2010–2025 study period (`Revised July 23, 2026`), whereas external shock and SIR/HSS lists are incomplete. Phase 4 interpretation must apply the written Section 11 physical rules (plus 1-min OMNI HRO inspection for shocks) and must not treat absence from the CfA shock list in uncovered periods (e.g. 2024-06 to 2025-12) as evidence against a shock.
