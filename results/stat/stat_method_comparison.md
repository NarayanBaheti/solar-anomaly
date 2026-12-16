# Phase 2 Statistical Anomaly Detection Summary (Fit 2010–2019, Tune 2020–2022)

Strict chronological discipline: all baselines (`mean`, `std`, `median`, `MAD`, and empirical percentiles) were fit on **2010–2019** only; tuning and evaluation were performed on **2020–2022** only; **2023–2025** was completely excluded.

## 1. Provisional Operating Point (Until Phase 3 ML & Ensemble Comparison)

- **Score column**: `s_stat_mean_pct` (the 2010–2019 empirical percentile of `mean(s_global_rz, s_roll_rz, s_cusum)`).
- **Provisional threshold**: `s_stat_mean_pct >= 0.96` (hysteresis extend `>= 0.9`, merge gap `6 h`, min duration `3 h`).
- **Why chosen (provisionally)**: Highest Youden index (`J = recall - interval_fraction = 0.7479`) on `s_stat_mean_pct` under the `<= 8%` alarm-burden target (`7.03%` interval-flagged hours on 2020–2022, `27/33 = 81.8%` ICME recall).
- **Status**: **PROVISIONAL** — Global Robust Z alone achieves comparable or higher ICME recall at lower interval alarm rates (Section 2 below), so the final operating threshold will be chosen only after Phase 3 ML detectors and the combined ensemble are compared on 2020–2022.
- **First interval catalogue (`fit` + `tune`, 2010–2022)**: **663** intervals saved to `stat_intervals_fit_tune.csv`.

## 2. Matched Interval-Flagged Hours Comparison on 2020–2022 (3%, 5%, 7%)

Each detector's high threshold `s_high` was calibrated on `tune` (2020–2022) so that **after hysteresis, 6 h merging, and 3 h min-duration filtering**, the resulting interval-flagged hours match **3%**, **5%**, and **7%**. Uncertainty is reported via event-level bootstrap (2,000 resamples of the 33 tune ICMEs) and a 1,000-repeat circular random-shift baseline.

|   target_interval_pct | detector                             | matched_ok   |   achieved_interval_pct |   s_high |   n_intervals |   icme_hits |   icme_total |   icme_recall |   boot_ci95_low |   boot_ci95_high |   rand_shift_mean |   lift_over_random |   rand_p_value |
|----------------------:|:-------------------------------------|:-------------|------------------------:|---------:|--------------:|------------:|-------------:|--------------:|----------------:|-----------------:|------------------:|-------------------:|---------------:|
|                     3 | Global Robust Z                      | True         |                   2.988 |   0.9852 |            59 |          24 |           33 |        0.7273 |          0.5758 |           0.8788 |            0.1223 |             0.605  |         0.001  |
|                     3 | Rolling Robust Z                     | True         |                   3     |   0.9912 |            39 |          15 |           33 |        0.4545 |          0.3023 |           0.6364 |            0.0966 |             0.358  |         0.001  |
|                     3 | CUSUM (reset h=8)                    | True         |                   3.049 |   0.9794 |            76 |          20 |           33 |        0.6061 |          0.4545 |           0.7879 |            0.1379 |             0.4681 |         0.001  |
|                     3 | CUSUM (capped S<=30)                 | False        |                  42.149 |   0.9995 |           212 |          29 |           33 |        0.8788 |          0.7576 |           0.9697 |            0.669  |             0.2098 |         0.005  |
|                     3 | CUSUM (capped S<=500)                | False        |                   3.958 |   0.9995 |             5 |           2 |           33 |        0.0606 |          0      |           0.1515 |            0.0475 |             0.0131 |         0.4496 |
|                     3 | Standard Z (ref)                     | True         |                   3.015 |   0.9878 |            58 |          20 |           33 |        0.6061 |          0.4242 |           0.7576 |            0.1221 |             0.484  |         0.001  |
|                     3 | Baseline |B|                         | True         |                   3.053 |   0.989  |            37 |          15 |           33 |        0.4545 |          0.2727 |           0.6061 |            0.0931 |             0.3614 |         0.002  |
|                     3 | Stat Mean Ensemble (s_stat_mean_pct) | True         |                   2.984 |   0.985  |            84 |          22 |           33 |        0.6667 |          0.4848 |           0.8182 |            0.1549 |             0.5118 |         0.001  |
|                     5 | Global Robust Z                      | True         |                   5.011 |   0.9632 |           117 |          29 |           33 |        0.8788 |          0.7576 |           0.9697 |            0.2187 |             0.6601 |         0.001  |
|                     5 | Rolling Robust Z                     | True         |                   4.984 |   0.9785 |            79 |          21 |           33 |        0.6364 |          0.4545 |           0.7879 |            0.1725 |             0.4638 |         0.001  |
|                     5 | CUSUM (reset h=8)                    | True         |                   4.988 |   0.9693 |           110 |          23 |           33 |        0.697  |          0.5455 |           0.8485 |            0.2005 |             0.4965 |         0.001  |
|                     5 | CUSUM (capped S<=30)                 | False        |                  42.149 |   0.9995 |           212 |          29 |           33 |        0.8788 |          0.7576 |           0.9697 |            0.669  |             0.2098 |         0.005  |
|                     5 | CUSUM (capped S<=500)                | True         |                   4.935 |   0.9145 |             7 |           3 |           33 |        0.0909 |          0      |           0.1826 |            0.0606 |             0.0303 |         0.3157 |
|                     5 | Standard Z (ref)                     | True         |                   4.973 |   0.9639 |           115 |          29 |           33 |        0.8788 |          0.7576 |           0.9697 |            0.2249 |             0.6538 |         0.001  |
|                     5 | Baseline |B|                         | True         |                   4.95  |   0.9761 |            70 |          19 |           33 |        0.5758 |          0.4242 |           0.7273 |            0.1651 |             0.4107 |         0.002  |
|                     5 | Stat Mean Ensemble (s_stat_mean_pct) | True         |                   4.98  |   0.9739 |           122 |          25 |           33 |        0.7576 |          0.6061 |           0.9091 |            0.2278 |             0.5298 |         0.002  |
|                     7 | Global Robust Z                      | True         |                   7.01  |   0.941  |           150 |          29 |           33 |        0.8788 |          0.7576 |           0.9697 |            0.2826 |             0.5962 |         0.001  |
|                     7 | Rolling Robust Z                     | True         |                   6.999 |   0.9605 |           116 |          25 |           33 |        0.7576 |          0.6061 |           0.8788 |            0.2477 |             0.5099 |         0.001  |
|                     7 | CUSUM (reset h=8)                    | True         |                   6.991 |   0.9606 |           140 |          25 |           33 |        0.7576 |          0.6061 |           0.9091 |            0.2542 |             0.5034 |         0.001  |
|                     7 | CUSUM (capped S<=30)                 | False        |                  42.149 |   0.9995 |           212 |          29 |           33 |        0.8788 |          0.7576 |           0.9697 |            0.669  |             0.2098 |         0.005  |
|                     7 | CUSUM (capped S<=500)                | True         |                   7.018 |   0.8761 |             9 |           4 |           33 |        0.1212 |          0.0303 |           0.2424 |            0.086  |             0.0352 |         0.3546 |
|                     7 | Standard Z (ref)                     | True         |                   7.048 |   0.9371 |           165 |          30 |           33 |        0.9091 |          0.7879 |           1      |            0.3038 |             0.6052 |         0.001  |
|                     7 | Baseline |B|                         | True         |                   7.056 |   0.9507 |           119 |          26 |           33 |        0.7879 |          0.6364 |           0.9091 |            0.2516 |             0.5363 |         0.001  |
|                     7 | Stat Mean Ensemble (s_stat_mean_pct) | True         |                   6.991 |   0.9602 |           152 |          27 |           33 |        0.8182 |          0.6667 |           0.9394 |            0.2865 |             0.5317 |         0.001  |

## 3. CUSUM Comparison: Reset-on-Alarm (`h=8`) vs. Capped without Reset

- **CUSUM (reset `h=8`)**: resets to `0` after `S > 8` (and across `>= 3 h` missing gaps). It stays responsive to repeated onset/shift events and matches 3%, 5%, and 7% interval budgets cleanly.
- **CUSUM (capped `S <= 30`, no reset)**: because solar wind velocity has ~100 h autocorrelation, `41.8%` of `fit` hours saturate at the `30.0` cap; therefore `s == 1.0` already flags ~42% of `tune` hours and **cannot** achieve 3%, 5%, or 7% alarm rates (`matched_ok = False`).
- **CUSUM (capped `S <= 500`, no reset)**: raising the cap to `500` avoids flat saturation, allowing 3–7% matching, but multi-day HSS runs push `S` to 300–500 and monopolize the top 3–7% budget into only ~4–8 long intervals, yielding much lower ICME recall than reset CUSUM (see table above).

## 4. Equal 3% Fit-Budget Point Comparison (Reference)

| detector              |   raw_threshold |   tune_point_flagged_pct |   tune_interval_flagged_pct |   tune_intervals |   tune_icme_hits |   tune_icme_total |   tune_icme_recall |
|:----------------------|----------------:|-------------------------:|----------------------------:|-----------------:|-----------------:|------------------:|-------------------:|
| Global Robust Z       |           3.854 |                    2.494 |                       4.486 |              102 |               27 |                33 |             0.8182 |
| Rolling Robust Z      |           4.287 |                    2.844 |                       6.071 |               99 |               21 |                33 |             0.6364 |
| CUSUM (reset h=8)     |           9.092 |                    2.49  |                       4.874 |              108 |               22 |                33 |             0.6667 |
| CUSUM (capped S<=30)  |          30     |                   40.956 |                      42.149 |              212 |               29 |                33 |             0.8788 |
| CUSUM (capped S<=500) |         500     |                    1.669 |                       3.958 |                5 |                2 |                33 |             0.0606 |
| Standard Z (ref)      |           3.197 |                    2.635 |                       4.581 |              108 |               26 |                33 |             0.7879 |
| Baseline |B|          |          11.7   |                    2.832 |                       5.524 |               81 |               22 |                33 |             0.6667 |

## 5. PELT Change-Point Case Study (March 2015 St Patrick's Day Storm)

- Detected `|B|` change points (indices): [29, 48, 63] -> ['2015-03-17T05:00:00+00:00', '2015-03-18T00:00:00+00:00', '2015-03-18T15:00:00+00:00']
- Detected `V` change points (indices): [14, 30, 66, 75] -> ['2015-03-16T14:00:00+00:00', '2015-03-17T06:00:00+00:00', '2015-03-18T18:00:00+00:00', '2015-03-19T03:00:00+00:00']
