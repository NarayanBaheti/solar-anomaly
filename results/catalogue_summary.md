# Consolidated Solar Wind Anomaly Catalogue (2010–2025)

Built strictly from the frozen `Global Robust Z` model (`s_high = 0.9632`, `s_low = 0.90`, `merge_gap = 6 h`, `min_duration = 3 h`).

## 1. Three-Level Evidence Grading (Section 0 Vocabulary)

- **Level 1 (`statistical anomaly only`)**: statistical score above threshold without multi-parameter physical rule match or external catalogue overlap.
- **Level 2 (`physically consistent`)**: multi-parameter behaviour consistent with ICME, shock, SIR, or HSS signatures (never called a confirmed event).
- **Level 3 (`catalogue-supported`)**: overlaps an independent Richardson & Cane ICME or CfA shock entry within `±6 h`.

- **Total consolidated intervals (2010–2025)**: **707** (`{'fit': 393, 'test': 197, 'tune': 117}`)
- **Evidence grades**: `{'catalogue-supported': 311, 'physically consistent': 202, 'statistical anomaly only': 194}`
- **Long intervals (> 5 days, flagged for review)**: **0**

## 2. Breakdown of the 311 `catalogue-supported` Intervals

- **Overall totals (`n = 311`)**: `{'R&C_ICME': 220, 'R&C_ICME+CfA_Shock': 57, 'CfA_Shock': 34}` (note: CfA Wind shocks cover `2010-01`–`2024-05-13` and CfA ACE shocks stop after `2014`; Richardson & Cane ICMEs cover all `2010–2025`).

| split   |   CfA_Shock |   R&C_ICME |   R&C_ICME+CfA_Shock |
|:--------|------------:|-----------:|---------------------:|
| fit     |          28 |        129 |                   39 |
| test    |           4 |         66 |                    9 |
| tune    |           2 |         25 |                    9 |

## 3. Why Only 8 Intervals Appeared as `HSS-like` (Before vs. Post-Hoc Check)

Two distinct effects explain why the Dst summary table showed only `8` `HSS-like` intervals:
1. **Exclusive SEA priority grouping**: **77** intervals carry the multi-label `HSS-like` token (`42` `SIR-like|HSS-like`, `16` `ICME-like|Shock-like|SIR-like|HSS-like|Complex`, `8` pure `HSS-like`, `11` other multi-label), but the exclusive priority order (`ICME-like > SIR-like > HSS-like`) absorbed 69 of them into `ICME-like` or `SIR-like`.
2. **In-interval duration truncation at `s_low = 0.90`**: `s_low = 0.90` corresponds to `V >= 633.5 km/s`, so high-speed streams of `550–633 km/s` truncate before accumulating `24 h` *inside* `[start, end)`. All 43 `V`-dominated intervals (`V_max > 500`) that failed `HSS-like` had `duration_h <= 24 h` (median `14.0 h`).

| Rule Variant | Multi-label `HSS-like` | Exclusive non-ICME/non-SIR `HSS-like` | Stream (`SIR/HSS`) Total | CIR 27±2 d Recurrences |
| --- | ---: | ---: | ---: | ---: |
| **Original (strict in-interval `V>500 >= 24h`)** | 77 | 8 | 287 | 153 (53.3%) |
| **Post-hoc context check (`[start-12h, end+12h]`)** | 122 | 24 | 304 | 161 (53.0%) |

## 4. CIR 27±2 Day Recurrence vs. Year-Matched Random Baseline (1,000 Repeats)

- **Original stream set (`n = 287`)**: **153 (53.3%)** recur within `27 ± 2` days vs. random year-matched expectation **107.0** (5th–95th null band `89.0–125.0`, *p* = **0.001**).
- **Post-hoc extended stream set (`n = 304`)**: **161 (53.0%)** vs. random expectation **118.6** (5th–95th `100.0–136.0`, *p* = **0.001**).

## 5. Severity Convention & Ranking Sensitivity

- Formula: `severity = 0.5 * peak_score + 0.3 * mean_score + 0.2 * min(duration_h / 24, 1)` (`Low < 0.6`, `Medium 0.6–0.8`, `High > 0.8`).
- Spearman rank correlation vs. `Ens_PRD_5` severity: **0.941**; vs. peak-heavy (`0.7/0.2/0.1`): **0.991**; vs. duration-heavy (`0.3/0.3/0.4`): **0.994**.

## 6. Top Physical Label Combinations (Original Strict Rule)

| physical_label                                 |   intervals |
|:-----------------------------------------------|------------:|
| Unclassified                                   |         314 |
| SIR-like                                       |         142 |
| Shock-like|SIR-like                            |          52 |
| ICME-like                                      |          47 |
| Shock-like                                     |          45 |
| SIR-like|HSS-like                              |          42 |
| ICME-like|Shock-like|SIR-like|HSS-like|Complex |          16 |
| ICME-like|Shock-like                           |          14 |
| ICME-like|Shock-like|SIR-like|Complex          |          11 |
| HSS-like                                       |           8 |
| ICME-like|Shock-like|HSS-like|Complex          |           6 |
| ICME-like|SIR-like                             |           5 |
