# 1-Minute OMNI HRO Case Studies & Per-Event Cards (13 Intervals)

Covers 6 catalogue/storm detections (spanning ICME, Shock, SIR, HSS, and superstorms), 1 pre-May-2024 false alarm (within full R&C ICME and CfA Wind shock coverage), 3 `unmatched, non-geoeffective` intervals (SOL-0234 pre-May-2024 SIR-like compression within coverage, plus SOL-0622 and SOL-0623 noting the CfA shock coverage gap after 2024-05-13), 2 missed Richardson & Cane ICMEs, and 1 missed moderate storm (`Dst <= -50 nT`), using `omni_min2015.asc` (`fit`) and `omni_min2024.asc` (`test`).

## CASE-01_SOL-0238 — True Positive (Fit Shock/ICME)

- **Window**: `2015-03-17T04:00:00+00:00` to `2015-03-18T00:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9998` (`max |M| = 9.73`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -234.0 nT`
- **Classification**: label=`Shock-like`, evidence_grade=`catalogue-supported`, confidence=`high`, catalogue_match=`R&C_ICME+CfA_Shock`
- **1-min HRO diagnostics**: `3361` rows, mean `percent_interp = 47.9%`, median `timeshift = 2643.0 s`, max 1-min `dV = 50.1 km/s`, max 1-min `d|B| = 10.07 nT`, `SYM/H min = -234.0 nT`, 1-min shock onset=`None`
- **Signatures present**: enhanced |B| (31.5 nT), southward Bz (min -18.6 nT), high V (max 614 km/s)
- **Signatures absent**: no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: St Patrick's Day storm: 1-min fast forward shock precedes sheath compression and rotating cloud ejecta.
- **Plot**: `CASE-01_SOL-0238.png`

## CASE-02_SOL-0254 — True Positive (Fit Multi-Shock)

- **Window**: `2015-06-22T14:00:00+00:00` to `2015-06-24T02:00:00+00:00`
- **Detector score**: peak `s_global_rz = 1.0000` (`max |M| = 12.57`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -198.0 nT`
- **Classification**: label=`Shock-like|SIR-like|HSS-like|Complex`, evidence_grade=`catalogue-supported`, confidence=`high`, catalogue_match=`R&C_ICME+CfA_Shock`
- **1-min HRO diagnostics**: `4321` rows, mean `percent_interp = 45.6%`, median `timeshift = 2226.0 s`, max 1-min `dV = 146.5 km/s`, max 1-min `d|B| = 26.7 nT`, `SYM/H min = -208.0 nT`, 1-min shock onset=`2015-06-22T18:39:00+00:00`
- **Signatures present**: enhanced |B| (37.7 nT), southward Bz (min -26.2 nT), high V (max 742 km/s)
- **Signatures absent**: no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Summer Solstice storm: multiple interplanetary shocks resolve clearly in 1-min HRO.
- **Plot**: `CASE-02_SOL-0254.png`

## CASE-03_SOL-0267 — True Positive (Fit CIR/HSS)

- **Window**: `2015-10-07T04:00:00+00:00` to `2015-10-09T17:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9926` (`max |M| = 5.40`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -130.0 nT`
- **Classification**: label=`SIR-like|HSS-like`, evidence_grade=`physically consistent`, confidence=`high`, catalogue_match=`no_match`
- **1-min HRO diagnostics**: `5821` rows, mean `percent_interp = 58.0%`, median `timeshift = 2364.0 s`, max 1-min `dV = 111.2 km/s`, max 1-min `d|B| = 3.18 nT`, `SYM/H min = -124.0 nT`, 1-min shock onset=`2015-10-07T20:28:00+00:00`
- **Signatures present**: enhanced |B| (20.4 nT), southward Bz (min -11.3 nT), high V (max 775 km/s)
- **Signatures absent**: no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Non-ICME intense storm (Dst=-130 nT) driven by a stream interaction region + high-speed stream.
- **Plot**: `CASE-03_SOL-0267.png`

## CASE-04_SOL-0592 — True Positive (Test Superstorm)

- **Window**: `2024-05-10T18:00:00+00:00` to `2024-05-14T07:00:00+00:00`
- **Detector score**: peak `s_global_rz = 1.0000` (`max |M| = 16.96`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -406.0 nT`
- **Classification**: label=`ICME-like|Shock-like|SIR-like|HSS-like|Complex`, evidence_grade=`catalogue-supported`, confidence=`high`, catalogue_match=`R&C_ICME+CfA_Shock`
- **1-min HRO diagnostics**: `7261` rows, mean `percent_interp = 60.4%`, median `timeshift = 1714.0 s`, max 1-min `dV = 244.0 km/s`, max 1-min `d|B| = 23.62 nT`, `SYM/H min = -518.0 nT`, 1-min shock onset=`2024-05-10T17:14:00+00:00`
- **Signatures present**: enhanced |B| (68.9 nT), southward Bz (min -35.3 nT), low Tp/Texp (<0.5 for 45h), high V (max 1006 km/s)
- **Signatures absent**: none
- **Interpretation / alternative explanation**: May 2024 Gannon superstorm (Dst=-406 nT): multi-CME complex ejecta.
- **Plot**: `CASE-04_SOL-0592.png`

## CASE-05_SOL-0620 — True Positive (Test Superstorm)

- **Window**: `2024-10-10T15:00:00+00:00` to `2024-10-12T07:00:00+00:00`
- **Detector score**: peak `s_global_rz = 1.0000` (`max |M| = 20.28`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -333.0 nT`
- **Classification**: label=`ICME-like|Shock-like|SIR-like|HSS-like|Complex`, evidence_grade=`catalogue-supported`, confidence=`high`, catalogue_match=`R&C_ICME`
- **1-min HRO diagnostics**: `4561` rows, mean `percent_interp = 52.3%`, median `timeshift = 1864.0 s`, max 1-min `dV = 283.1 km/s`, max 1-min `d|B| = 10.12 nT`, `SYM/H min = -390.0 nT`, 1-min shock onset=`2024-10-10T15:22:00+00:00`
- **Signatures present**: enhanced |B| (43.7 nT), southward Bz (min -42.2 nT), low Tp/Texp (<0.5 for 15h), high V (max 753 km/s)
- **Signatures absent**: none
- **Interpretation / alternative explanation**: October 2024 intense storm (Dst=-333 nT): extreme southward Bz (-42.2 nT).
- **Plot**: `CASE-05_SOL-0620.png`

## CASE-06_SOL-0605 — True Positive (Test ICME)

- **Window**: `2024-08-11T04:00:00+00:00` to `2024-08-12T13:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9998` (`max |M| = 10.07`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -188.0 nT`
- **Classification**: label=`ICME-like`, evidence_grade=`catalogue-supported`, confidence=`high`, catalogue_match=`R&C_ICME`
- **1-min HRO diagnostics**: `4141` rows, mean `percent_interp = 36.1%`, median `timeshift = 3268.0 s`, max 1-min `dV = 44.0 km/s`, max 1-min `d|B| = 6.47 nT`, `SYM/H min = -216.0 nT`, 1-min shock onset=`None`
- **Signatures present**: enhanced |B| (22.9 nT), southward Bz (min -21.0 nT), low Tp/Texp (<0.5 for 9h), high V (max 523 km/s)
- **Signatures absent**: none
- **Interpretation / alternative explanation**: August 2024 ICME with clean cold Tp/Texp < 0.5 flux rope.
- **Plot**: `CASE-06_SOL-0605.png`

## CASE-07_SOL-0234 — unmatched, non-geoeffective (Pre-May-2024 Fit)

- **Window**: `2015-01-20T18:00:00+00:00` to `2015-01-21T11:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9965` (`max |M| = 6.46`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -20.0 nT`
- **Classification**: label=`SIR-like`, evidence_grade=`physically consistent`, confidence=`high`, catalogue_match=`no_match`
- **1-min HRO diagnostics**: `3181` rows, mean `percent_interp = 39.3%`, median `timeshift = 4331.0 s`, max 1-min `dV = 86.3 km/s`, max 1-min `d|B| = 3.07 nT`, `SYM/H min = -23.0 nT`, 1-min shock onset=`None`
- **Signatures present**: enhanced |B| (18.8 nT)
- **Signatures absent**: weak/northward Bz (min -0.6 nT), no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Unmatched, non-geoeffective (within full CfA Wind + R&C coverage): SIR-like compression (|B|=18.8 nT) with near-zero/northward Bz (min -0.6 nT); absent from R&C ICME/CfA shock lists and Dst stayed -20 nT.
- **Plot**: `CASE-07_SOL-0234.png`

## CASE-08_SOL-0584 — False Alarm (Pre-May-2024 Test)

- **Window**: `2024-03-27T16:00:00+00:00` to `2024-03-28T11:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9930` (`max |M| = 5.46`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -28.0 nT`
- **Classification**: label=`Unclassified`, evidence_grade=`statistical anomaly only`, confidence=`medium`, catalogue_match=`no_match`
- **1-min HRO diagnostics**: `3301` rows, mean `percent_interp = 55.8%`, median `timeshift = 2652.0 s`, max 1-min `dV = 5.9 km/s`, max 1-min `d|B| = 0.98 nT`, `SYM/H min = -32.0 nT`, 1-min shock onset=`None`
- **Signatures present**: low Tp/Texp (<0.5 for 19h), high V (max 518 km/s)
- **Signatures absent**: |B| <= 10 nT (max 4.4 nT), weak/northward Bz (min -0.5 nT)
- **Interpretation / alternative explanation**: Pre-May-2024 false alarm (within CfA Wind coverage through 2024-05-13): triggered on V / Tp_Texp deviation without enhanced |B| (4.4 nT) or southward Bz (-0.5 nT); Dst stayed -28 nT.
- **Plot**: `CASE-08_SOL-0584.png`

## CASE-09_SOL-0622 — unmatched, non-geoeffective (Test)

- **Window**: `2024-10-26T15:00:00+00:00` to `2024-10-27T09:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9748` (`max |M| = 4.00`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -20.0 nT`
- **Classification**: label=`Unclassified`, evidence_grade=`statistical anomaly only`, confidence=`high`, catalogue_match=`no_match`
- **1-min HRO diagnostics**: `3241` rows, mean `percent_interp = 47.4%`, median `timeshift = 4108.0 s`, max 1-min `dV = 155.1 km/s`, max 1-min `d|B| = 11.22 nT`, `SYM/H min = -23.0 nT`, 1-min shock onset=`2024-10-26T16:30:00+00:00`
- **Signatures present**: enhanced |B| (24.3 nT), southward Bz (min -6.4 nT)
- **Signatures absent**: no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Unmatched, non-geoeffective: compressed |B| (24.3 nT) with 16:30 UT 1-min jump and mostly northward Bz (Dst=-20 nT). Note CfA Wind shock list ends 2024-05-13, so a shock cannot be ruled out by CfA coverage.
- **Plot**: `CASE-09_SOL-0622.png`

## CASE-10_SOL-0623 — unmatched, non-geoeffective (Test)

- **Window**: `2024-10-28T05:00:00+00:00` to `2024-10-28T13:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9838` (`max |M| = 4.43`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -4.0 nT`
- **Classification**: label=`Shock-like|SIR-like`, evidence_grade=`physically consistent`, confidence=`high`, catalogue_match=`no_match`
- **1-min HRO diagnostics**: `2641` rows, mean `percent_interp = 57.4%`, median `timeshift = 3421.0 s`, max 1-min `dV = 155.1 km/s`, max 1-min `d|B| = 11.22 nT`, `SYM/H min = -22.0 nT`, 1-min shock onset=`2024-10-28T04:53:00+00:00`
- **Signatures present**: enhanced |B| (15.4 nT), high V (max 572 km/s)
- **Signatures absent**: weak/northward Bz (min -0.8 nT), no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Unmatched, non-geoeffective: clear 04:53 UT 1-min shock/SIR pulse (dV=155.1 km/s, B=15.4 nT) with northward Bz (min -0.8 nT, Dst=-4 nT). Unmatched to CfA solely due to the CfA shock coverage gap after 2024-05-13.
- **Plot**: `CASE-10_SOL-0623.png`

## CASE-11_MISS_ICME_20240103 — Missed ICME (Test)

- **Window**: `2024-01-03T15:10:00+00:00` to `2024-01-04T10:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.8707` (`max |M| = 2.70`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -22.0 nT`
- **Classification**: label=`Missed (below threshold)`, evidence_grade=`missed`, confidence=`n/a`, catalogue_match=`R&C_ICME`
- **1-min HRO diagnostics**: `3291` rows, mean `percent_interp = 50.4%`, median `timeshift = 3431.0 s`, max 1-min `dV = 85.3 km/s`, max 1-min `d|B| = 2.48 nT`, `SYM/H min = -25.0 nT`, 1-min shock onset=`2024-01-03T05:38:00+00:00`
- **Signatures present**: southward Bz (min -5.7 nT)
- **Signatures absent**: |B| <= 10 nT (max 8.8 nT), no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Weak/moderate R&C ICME (B~7 nT, V~450 km/s, Dst_min=+3 nT) below s_high=0.9632 (|M|<3.68).
- **Plot**: `CASE-11_MISS_ICME_20240103.png`

## CASE-12_MISS_ICME_20240123 — Missed ICME (Test)

- **Window**: `2024-01-23T23:00:00+00:00` to `2024-01-25T06:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.8593` (`max |M| = 2.64`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -15.0 nT`
- **Classification**: label=`Missed (below threshold)`, evidence_grade=`missed`, confidence=`n/a`, catalogue_match=`R&C_ICME`
- **1-min HRO diagnostics**: `4021` rows, mean `percent_interp = 45.6%`, median `timeshift = 3161.0 s`, max 1-min `dV = 28.7 km/s`, max 1-min `d|B| = 2.04 nT`, `SYM/H min = -24.0 nT`, 1-min shock onset=`None`
- **Signatures present**: southward Bz (min -5.2 nT), low Tp/Texp (<0.5 for 22h)
- **Signatures absent**: |B| <= 10 nT (max 7.4 nT)
- **Interpretation / alternative explanation**: Weak slow R&C ICME (B~4 nT, V~440 km/s, Dst_min=+2 nT) without geoeffectiveness or strong field jump.
- **Plot**: `CASE-12_MISS_ICME_20240123.png`

## CASE-13_MISS_MOD_STORM_2024 — Missed Moderate Storm (Test, Dst<=-50)

- **Window**: `2024-09-24T17:00:00+00:00` to `2024-09-25T07:00:00+00:00`
- **Detector score**: peak `s_global_rz = 0.9645` (`max |M| = 3.71`; frozen threshold `s >= 0.9632` / `|M| >= 3.68`), min `Dst = -53.0 nT`
- **Classification**: label=`Missed (below threshold)`, evidence_grade=`missed`, confidence=`n/a`, catalogue_match=`no_match`
- **1-min HRO diagnostics**: `3001` rows, mean `percent_interp = 53.2%`, median `timeshift = 2380.0 s`, max 1-min `dV = 67.5 km/s`, max 1-min `d|B| = 2.7 nT`, `SYM/H min = -69.0 nT`, 1-min shock onset=`None`
- **Signatures present**: enhanced |B| (11.3 nT), southward Bz (min -7.8 nT)
- **Signatures absent**: no sustained Tp/Texp < 0.5
- **Interpretation / alternative explanation**: Moderate storm (min Dst=-53 nT at 2024-09-25T05:00:00+00:00): a single hour crossed s_high (s=0.9645, |M|=3.71 at Bz=-7.8 nT), but neighboring hours stayed below s_low=0.90 so the 3 h minimum-duration filter pruned it.
- **Plot**: `CASE-13_MISS_MOD_STORM_2024.png`

