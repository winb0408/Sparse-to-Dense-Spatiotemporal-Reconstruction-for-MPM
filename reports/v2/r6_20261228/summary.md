# R6 master tables summary

Generated: 2026-12-29T20:02:39+00:00 (CPU only).

## Stage status

| stage | status | count | artifacts |
| --- | --- | ---: | --- |
| `R6_unified_eval` | done | 245 | `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_analytic_ky2.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_analytic_ky8.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t0_analytic_ky4.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t0_bridge_p1_6x_ky4.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t0_ky2.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t0_ky8.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t1r_ky2.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t1r_ky4.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t1r_ky8.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t1r_last_ky4.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t2r_ky2.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t2r_ky4.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t2r_ky8.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t2r_last_ky4.json`, `/ssd1/wjb/SPUR-MPM/reports/v2/r6_20261228/eval_r6_t2r_static_ky4.json` |
| `q1_domain_audit` | done | 792 | `domain_audit.csv` |
| `q1_catalog_manifest` | done | 0 | `catalog_manifest.json` |
| `q1_r5_to_r6_rescore` | done | 360 | `r5_to_r6_rescore.csv` |
| `q1_audit_report` | done | 0 | `q1_audit.md` |
| `q2_anchor_regression` | done | 93 | `anchor_regression.csv` |
| `q2_anchor_report` | done | 0 | `q2_anchor.md` |
| `p_per_phase` | done | 570 | `budget_per_phase.csv` |
| `p_paired` | done | 290 | `budget_paired.csv` |
| `p_paired_diffs` | done | 4130 | `budget_paired_diffs.csv` |
| `p_budget_froc` | done | 2470 | `budget_froc.csv` |
| `p_budget_strata` | done | 580 | `budget_strata.csv` |
| `p_budget_meta` | done | 0 | `budget_meta.json` |
| `p_budget_report` | done | 0 | `p_budget.md` |
| `a_three_photon_readiness` | done | 0 | `three_photon_readiness.md` |
| `s_structure` | done | 80 | `structure.csv` |
| `s_fusion` | done | 80 | `fusion.csv` |
| `u_uncertainty` | done | 748 | `uncertainty.csv` |
| `s_m_u_report` | done | 0 | `downstream_s_m_u.md` |
| `dev_froc_raw_roi0` | done | 0 | `dev_froc_raw_roi0.json` |
| `stage_timing` | done | 0 | `timing.json` |

**Inputs scanned**: 35 artifacts; **metric rows**: 245; **event count rows**: 245; **FROC rows**: 4655; **operating points**: 33.

## R6 eval JSON readiness (15 expected)

| eval JSON | status | rows | dark_b0_mode | ky |
| --- | --- | ---: | --- | ---: |
| `eval_r6_analytic_ky2.json` | done | 30 | ['border_p1_nonneg'] | 2 |
| `eval_r6_analytic_ky8.json` | done | 30 | ['border_p1_nonneg'] | 8 |
| `eval_r6_t0_analytic_ky4.json` | done | 70 | ['border_p1_nonneg'] | 4 |
| `eval_r6_t0_bridge_p1_6x_ky4.json` | done | 5 | ['border_p1'] | 4 |
| `eval_r6_t1r_ky4.json` | done | 10 | ['border_p1_nonneg'] | 4 |
| `eval_r6_t2r_ky4.json` | done | 10 | ['border_p1_nonneg'] | 4 |
| `eval_r6_t2r_last_ky4.json` | done | 10 | ['border_p1_nonneg'] | 4 |
| `eval_r6_t2r_ky8.json` | done | 10 | ['border_p1_nonneg'] | 8 |
| `eval_r6_t1r_last_ky4.json` | done | 10 | ['border_p1_nonneg'] | 4 |
| `eval_r6_t2r_static_ky4.json` | done | 10 | ['border_p1_nonneg'] | 4 |
| `eval_r6_t2r_ky2.json` | done | 10 | ['border_p1_nonneg'] | 2 |
| `eval_r6_t1r_ky2.json` | done | 10 | ['border_p1_nonneg'] | 2 |
| `eval_r6_t1r_ky8.json` | done | 10 | ['border_p1_nonneg'] | 8 |
| `eval_r6_t0_ky2.json` | done | 10 | ['border_p1_nonneg'] | 2 |
| `eval_r6_t0_ky8.json` | done | 10 | ['border_p1_nonneg'] | 8 |

**15 done / 0 pending** out of 15 expected eval JSONs.

## Main protocol aggregates (`border_p1_nonneg`, strictly by ky/geometry)

### Group aggregates (5 movies / 4 external / 4 labs / 3 external labs / worst movie)

| bucket | arm | f | metric | 5-movie mean | 4-movie mean | 4-lab mean | 3-ext-lab mean | worst movie |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | event_f1 | 0.5089 | 0.5128 | 0.5166 | 0.5244 | neurofinder.03.00 (0.4509) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | all_ref_peak_adu_signed_med | -133.64 | -158.60 | -132.18 | -164.97 | neurofinder.03.00 (-338.28) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | all_ref_peak_adu_rel_signed_med_pct | -41.75 | -40.38 | -40.94 | -38.86 | neurofinder.02.01 (-47.19) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | fp_per_min_per_cell | 1.033 | 0.964 | 0.995 | 0.890 | neurofinder.01.01 (1.380) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | event_f1 | 0.3402 | 0.3487 | 0.3330 | 0.3420 | neurofinder.03.00 (0.2063) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | all_ref_peak_adu_signed_med | -139.33 | -164.13 | -139.00 | -171.97 | neurofinder.03.00 (-358.07) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | all_ref_peak_adu_rel_signed_med_pct | -42.40 | -40.21 | -41.61 | -38.43 | neurofinder.02.01 (-51.16) |
| `ky4/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | fp_per_min_per_cell | 2.872 | 1.706 | 3.006 | 1.495 | neurofinder.02.01 (7.539) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | event_f1 | 0.5219 | 0.5228 | 0.5193 | 0.5198 | neurofinder.03.00 (0.4611) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | all_ref_peak_adu_signed_med | -21.86 | -24.69 | -22.08 | -25.92 | neurofinder.03.00 (-51.40) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | all_ref_peak_adu_rel_signed_med_pct | -8.86 | -7.36 | -9.20 | -7.31 | neurofinder.02.01 (-14.89) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | fp_per_min_per_cell | 2.913 | 2.446 | 2.881 | 2.247 | neurofinder.02.01 (4.781) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | event_f1 | 0.2918 | 0.3150 | 0.2788 | 0.3054 | neurofinder.03.00 (0.1889) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | all_ref_peak_adu_signed_med | -40.00 | -39.83 | -40.62 | -40.60 | neurofinder.03.00 (-78.85) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | all_ref_peak_adu_rel_signed_med_pct | -18.54 | -10.68 | -20.02 | -10.03 | neurofinder.02.01 (-49.96) |
| `ky4/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | fp_per_min_per_cell | 8.127 | 3.417 | 8.999 | 3.010 | neurofinder.02.01 (26.965) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 1× | event_f1 | 0.5367 | 0.5370 | 0.5388 | 0.5399 | neurofinder.03.00 (0.4654) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 1× | all_ref_peak_adu_signed_med | -107.34 | -127.77 | -107.31 | -134.54 | neurofinder.03.00 (-281.67) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 1× | all_ref_peak_adu_rel_signed_med_pct | -32.72 | -31.79 | -32.36 | -30.98 | neurofinder.01.01 (-37.02) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 1× | fp_per_min_per_cell | 1.583 | 1.452 | 1.535 | 1.345 | neurofinder.02.01 (2.105) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 6× | event_f1 | 0.3309 | 0.3479 | 0.3201 | 0.3391 | neurofinder.03.00 (0.2095) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 6× | all_ref_peak_adu_signed_med | -117.84 | -137.45 | -118.22 | -144.50 | neurofinder.03.00 (-302.37) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 6× | all_ref_peak_adu_rel_signed_med_pct | -36.20 | -32.83 | -36.16 | -31.66 | neurofinder.02.01 (-49.67) |
| `ky4/psis/border_p1_nonneg` | `I0_psis_st` | 6× | fp_per_min_per_cell | 5.232 | 2.583 | 5.657 | 2.266 | neurofinder.02.01 (15.829) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | event_f1 | 0.5179 | 0.5222 | 0.5212 | 0.5281 | neurofinder.03.00 (0.4442) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | all_ref_peak_adu_signed_med | -174.00 | -208.22 | -176.10 | -222.43 | neurofinder.03.00 (-477.97) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | all_ref_peak_adu_rel_signed_med_pct | -53.55 | -52.76 | -53.75 | -52.77 | neurofinder.03.00 (-63.68) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | fp_per_min_per_cell | 1.682 | 1.385 | 1.689 | 1.294 | neurofinder.02.01 (2.872) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | event_f1 | 0.3691 | 0.3752 | 0.3628 | 0.3687 | neurofinder.03.00 (0.2502) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | all_ref_peak_adu_signed_med | -226.00 | -269.26 | -228.03 | -286.38 | neurofinder.03.00 (-613.76) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | all_ref_peak_adu_rel_signed_med_pct | -70.82 | -66.98 | -71.16 | -66.16 | neurofinder.02.01 (-86.17) |
| `ky4/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | fp_per_min_per_cell | 2.229 | 1.954 | 2.211 | 1.838 | neurofinder.02.01 (3.330) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | event_f1 | 0.4709 | 0.4713 | 0.4741 | 0.4756 | neurofinder.01.01 (0.4388) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | all_ref_peak_adu_signed_med | -171.18 | -203.68 | -168.71 | -211.21 | neurofinder.03.00 (-416.65) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | all_ref_peak_adu_rel_signed_med_pct | -60.75 | -59.93 | -60.66 | -59.54 | neurofinder.01.01 (-64.79) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | fp_per_min_per_cell | 1.267 | 1.137 | 1.230 | 1.044 | neurofinder.02.01 (1.787) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | event_f1 | 0.3340 | 0.3419 | 0.3242 | 0.3314 | neurofinder.03.00 (0.1965) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | all_ref_peak_adu_signed_med | -239.60 | -285.87 | -240.17 | -302.05 | neurofinder.03.00 (-634.12) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | all_ref_peak_adu_rel_signed_med_pct | -78.14 | -75.41 | -77.97 | -74.27 | neurofinder.02.01 (-89.07) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | fp_per_min_per_cell | 1.854 | 1.663 | 1.843 | 1.584 | neurofinder.02.01 (2.619) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 1× | event_f1 | 0.4901 | 0.4924 | 0.4940 | 0.4983 | neurofinder.03.00 (0.4547) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 1× | all_ref_peak_adu_signed_med | -160.20 | -190.43 | -160.19 | -200.50 | neurofinder.03.00 (-410.71) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 1× | all_ref_peak_adu_rel_signed_med_pct | -56.80 | -55.32 | -57.02 | -55.12 | neurofinder.02.01 (-62.72) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 1× | fp_per_min_per_cell | 1.260 | 1.175 | 1.218 | 1.090 | neurofinder.02.01 (1.603) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 6× | event_f1 | 0.3275 | 0.3415 | 0.3147 | 0.3292 | neurofinder.03.00 (0.1656) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 6× | all_ref_peak_adu_signed_med | -244.17 | -291.28 | -245.61 | -308.91 | neurofinder.03.00 (-657.57) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 6× | all_ref_peak_adu_rel_signed_med_pct | -78.62 | -75.24 | -78.72 | -74.24 | neurofinder.02.01 (-92.14) |
| `ky4/psis/border_p1_nonneg` | `r6_t1r_control_last` | 6× | fp_per_min_per_cell | 1.569 | 1.528 | 1.483 | 1.400 | neurofinder.01.01 (2.399) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | event_f1 | 0.5223 | 0.5278 | 0.5245 | 0.5326 | neurofinder.03.00 (0.4610) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | all_ref_peak_adu_signed_med | -180.02 | -214.92 | -180.18 | -226.76 | neurofinder.03.00 (-475.38) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | all_ref_peak_adu_rel_signed_med_pct | -57.88 | -56.81 | -57.87 | -56.44 | neurofinder.03.00 (-65.24) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | fp_per_min_per_cell | 1.752 | 1.710 | 1.691 | 1.615 | neurofinder.01.01 (2.134) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | event_f1 | 0.3635 | 0.3681 | 0.3536 | 0.3564 | neurofinder.03.00 (0.2253) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | all_ref_peak_adu_signed_med | -232.78 | -277.52 | -233.16 | -292.95 | neurofinder.03.00 (-616.02) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | all_ref_peak_adu_rel_signed_med_pct | -74.56 | -71.84 | -74.46 | -70.81 | neurofinder.02.01 (-85.42) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | fp_per_min_per_cell | 2.397 | 2.137 | 2.344 | 1.981 | neurofinder.02.01 (3.435) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 1× | event_f1 | 0.5209 | 0.5296 | 0.5225 | 0.5345 | neurofinder.03.00 (0.4614) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 1× | all_ref_peak_adu_signed_med | -179.54 | -214.19 | -179.91 | -226.24 | neurofinder.03.00 (-475.16) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 1× | all_ref_peak_adu_rel_signed_med_pct | -58.36 | -57.28 | -58.36 | -56.92 | neurofinder.03.00 (-65.56) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 1× | fp_per_min_per_cell | 1.863 | 1.809 | 1.794 | 1.699 | neurofinder.01.00 (2.175) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 6× | event_f1 | 0.3447 | 0.3553 | 0.3324 | 0.3425 | neurofinder.03.00 (0.1990) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 6× | all_ref_peak_adu_signed_med | -244.84 | -292.13 | -245.80 | -309.17 | neurofinder.03.00 (-655.32) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 6× | all_ref_peak_adu_rel_signed_med_pct | -78.77 | -75.71 | -78.51 | -74.34 | neurofinder.02.01 (-91.02) |
| `ky4/psis/border_p1_nonneg` | `r6_t2r_full_last` | 6× | fp_per_min_per_cell | 2.043 | 1.955 | 1.935 | 1.781 | neurofinder.01.01 (3.247) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 1× | event_f1 | 0.4786 | 0.4771 | 0.4928 | 0.4956 | neurofinder.01.01 (0.4195) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 1× | all_ref_peak_adu_signed_med | -150.65 | -179.27 | -150.06 | -188.03 | neurofinder.03.00 (-388.12) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 1× | all_ref_peak_adu_rel_signed_med_pct | -50.27 | -49.13 | -49.56 | -47.80 | neurofinder.01.01 (-56.31) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 1× | fp_per_min_per_cell | 1.155 | 0.863 | 1.219 | 0.850 | neurofinder.02.01 (2.326) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 6× | event_f1 | 0.2678 | 0.3019 | 0.2666 | 0.3117 | neurofinder.01.00 (0.1260) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 6× | all_ref_peak_adu_signed_med | -200.66 | -237.22 | -196.04 | -243.25 | neurofinder.03.00 (-486.24) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 6× | all_ref_peak_adu_rel_signed_med_pct | -67.68 | -59.60 | -67.23 | -56.30 | neurofinder.02.01 (-100.00) |
| `ky4/psis/border_p1_nonneg` | `unet3d_l1_psis_ky4` | 6× | fp_per_min_per_cell | 21.572 | 11.237 | 21.703 | 7.965 | neurofinder.02.01 (62.916) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | event_f1 | 0.6606 | 0.6669 | 0.6660 | 0.6761 | neurofinder.01.00 (0.6206) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | all_ref_peak_adu_signed_med | -58.26 | -68.71 | -57.32 | -70.94 | neurofinder.03.00 (-143.63) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | all_ref_peak_adu_rel_signed_med_pct | -17.81 | -16.60 | -17.59 | -15.89 | neurofinder.02.01 (-22.66) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | fp_per_min_per_cell | 1.271 | 1.144 | 1.216 | 1.029 | neurofinder.02.01 (1.778) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | event_f1 | 0.3916 | 0.4128 | 0.3796 | 0.4039 | neurofinder.03.00 (0.2744) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | all_ref_peak_adu_signed_med | -68.09 | -78.32 | -67.16 | -80.49 | neurofinder.03.00 (-162.54) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | all_ref_peak_adu_rel_signed_med_pct | -21.73 | -18.36 | -21.90 | -17.46 | neurofinder.02.01 (-35.20) |
| `ky2/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | fp_per_min_per_cell | 4.185 | 2.295 | 4.438 | 2.002 | neurofinder.02.01 (11.747) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | event_f1 | 0.6578 | 0.6636 | 0.6623 | 0.6715 | neurofinder.03.00 (0.6181) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | all_ref_peak_adu_signed_med | -6.17 | -6.41 | -6.03 | -6.31 | neurofinder.01.00 (-11.19) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | all_ref_peak_adu_rel_signed_med_pct | -2.75 | -1.78 | -2.95 | -1.72 | neurofinder.02.01 (-6.65) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | fp_per_min_per_cell | 1.913 | 1.627 | 1.837 | 1.431 | neurofinder.02.01 (3.054) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | event_f1 | 0.3567 | 0.3855 | 0.3415 | 0.3749 | neurofinder.02.01 (0.2413) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | all_ref_peak_adu_signed_med | -21.07 | -20.70 | -21.43 | -21.06 | neurofinder.03.00 (-41.68) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | all_ref_peak_adu_rel_signed_med_pct | -10.19 | -4.92 | -11.17 | -4.48 | neurofinder.02.01 (-31.26) |
| `ky2/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | fp_per_min_per_cell | 6.252 | 2.843 | 6.822 | 2.466 | neurofinder.02.01 (19.889) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 1× | event_f1 | 0.6585 | 0.6635 | 0.6649 | 0.6736 | neurofinder.01.00 (0.6171) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 1× | all_ref_peak_adu_signed_med | -62.08 | -73.65 | -60.86 | -75.87 | neurofinder.03.00 (-153.79) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 1× | all_ref_peak_adu_rel_signed_med_pct | -18.66 | -17.84 | -18.19 | -16.94 | neurofinder.02.01 (-21.93) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 1× | fp_per_min_per_cell | 1.176 | 1.063 | 1.125 | 0.958 | neurofinder.02.01 (1.626) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 6× | event_f1 | 0.3885 | 0.4118 | 0.3764 | 0.4034 | neurofinder.03.00 (0.2718) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 6× | all_ref_peak_adu_signed_med | -72.16 | -83.43 | -71.53 | -86.34 | neurofinder.03.00 (-177.40) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 6× | all_ref_peak_adu_rel_signed_med_pct | -22.09 | -18.99 | -22.03 | -17.88 | neurofinder.02.01 (-34.48) |
| `ky2/psis/border_p1_nonneg` | `I0_psis_st` | 6× | fp_per_min_per_cell | 4.449 | 2.262 | 4.769 | 1.959 | neurofinder.02.01 (13.197) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | event_f1 | 0.6174 | 0.6308 | 0.6203 | 0.6392 | neurofinder.02.01 (0.5638) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | all_ref_peak_adu_signed_med | -118.57 | -140.46 | -119.82 | -149.43 | neurofinder.03.00 (-318.52) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | all_ref_peak_adu_rel_signed_med_pct | -38.42 | -35.89 | -39.01 | -35.84 | neurofinder.02.01 (-48.51) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | fp_per_min_per_cell | 1.904 | 1.322 | 2.023 | 1.286 | neurofinder.02.01 (4.232) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | event_f1 | 0.4006 | 0.4093 | 0.3950 | 0.4046 | neurofinder.03.00 (0.2990) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | all_ref_peak_adu_signed_med | -211.32 | -250.96 | -213.50 | -267.08 | neurofinder.03.00 (-578.75) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | all_ref_peak_adu_rel_signed_med_pct | -64.02 | -59.46 | -63.99 | -57.90 | neurofinder.02.01 (-82.27) |
| `ky2/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | fp_per_min_per_cell | 2.137 | 1.834 | 2.178 | 1.787 | neurofinder.02.01 (3.351) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | event_f1 | 0.6224 | 0.6265 | 0.6274 | 0.6345 | neurofinder.01.00 (0.5884) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | all_ref_peak_adu_signed_med | -128.46 | -153.31 | -127.27 | -160.01 | neurofinder.03.00 (-323.22) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | all_ref_peak_adu_rel_signed_med_pct | -42.10 | -42.19 | -41.91 | -41.97 | neurofinder.01.00 (-44.20) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | fp_per_min_per_cell | 1.225 | 1.049 | 1.190 | 0.944 | neurofinder.02.01 (1.928) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | event_f1 | 0.3847 | 0.3995 | 0.3720 | 0.3875 | neurofinder.03.00 (0.2449) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | all_ref_peak_adu_signed_med | -225.53 | -268.24 | -226.63 | -283.94 | neurofinder.03.00 (-606.94) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | all_ref_peak_adu_rel_signed_med_pct | -69.25 | -64.89 | -69.20 | -63.37 | neurofinder.02.01 (-86.68) |
| `ky2/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | fp_per_min_per_cell | 1.754 | 1.727 | 1.639 | 1.564 | neurofinder.01.01 (2.878) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | event_f1 | 0.6512 | 0.6597 | 0.6548 | 0.6674 | neurofinder.03.00 (0.6052) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | all_ref_peak_adu_signed_med | -121.76 | -145.04 | -122.43 | -153.70 | neurofinder.03.00 (-331.08) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | all_ref_peak_adu_rel_signed_med_pct | -36.30 | -34.66 | -36.29 | -34.11 | neurofinder.03.00 (-45.19) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | fp_per_min_per_cell | 1.571 | 1.468 | 1.537 | 1.388 | neurofinder.02.01 (1.984) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | event_f1 | 0.4251 | 0.4356 | 0.4150 | 0.4257 | neurofinder.03.00 (0.3113) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | all_ref_peak_adu_signed_med | -204.75 | -242.82 | -203.42 | -253.73 | neurofinder.03.00 (-532.31) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | all_ref_peak_adu_rel_signed_med_pct | -61.51 | -57.28 | -61.06 | -55.27 | neurofinder.02.01 (-78.41) |
| `ky2/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | fp_per_min_per_cell | 2.343 | 2.249 | 2.259 | 2.106 | neurofinder.01.01 (3.369) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 1× | event_f1 | 0.5081 | 0.5117 | 0.5141 | 0.5209 | neurofinder.03.00 (0.4454) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 1× | all_ref_peak_adu_signed_med | -132.35 | -156.94 | -130.46 | -162.62 | neurofinder.03.00 (-331.57) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 1× | all_ref_peak_adu_rel_signed_med_pct | -41.33 | -39.83 | -40.74 | -38.55 | neurofinder.02.01 (-47.29) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 1× | fp_per_min_per_cell | 0.996 | 0.923 | 0.958 | 0.848 | neurofinder.02.01 (1.286) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 6× | event_f1 | 0.3441 | 0.3535 | 0.3354 | 0.3451 | neurofinder.03.00 (0.2103) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 6× | all_ref_peak_adu_signed_med | -144.19 | -169.76 | -141.64 | -174.88 | neurofinder.03.00 (-353.07) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 6× | all_ref_peak_adu_rel_signed_med_pct | -42.83 | -39.53 | -42.38 | -37.83 | neurofinder.02.01 (-56.02) |
| `ky4/static/border_p1_nonneg` | `I0_gauss_static` | 6× | fp_per_min_per_cell | 2.843 | 1.675 | 2.978 | 1.464 | neurofinder.02.01 (7.519) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 1× | event_f1 | 0.5307 | 0.5335 | 0.5291 | 0.5323 | neurofinder.03.00 (0.4573) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 1× | all_ref_peak_adu_signed_med | -19.27 | -21.10 | -19.35 | -21.80 | neurofinder.03.00 (-41.30) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 1× | all_ref_peak_adu_rel_signed_med_pct | -7.90 | -5.84 | -8.57 | -6.06 | neurofinder.02.01 (-16.11) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 1× | fp_per_min_per_cell | 2.713 | 2.204 | 2.655 | 1.958 | neurofinder.02.01 (4.748) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 6× | event_f1 | 0.2939 | 0.3184 | 0.2789 | 0.3065 | neurofinder.03.00 (0.1847) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 6× | all_ref_peak_adu_signed_med | -42.13 | -42.60 | -39.38 | -39.08 | neurofinder.01.00 (-92.99) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 6× | all_ref_peak_adu_rel_signed_med_pct | -19.32 | -10.67 | -20.71 | -9.63 | neurofinder.02.01 (-53.94) |
| `ky4/static/border_p1_nonneg` | `I0_static` | 6× | fp_per_min_per_cell | 8.023 | 3.333 | 8.870 | 2.899 | neurofinder.02.01 (26.786) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 1× | event_f1 | 0.5250 | 0.5286 | 0.5251 | 0.5300 | neurofinder.03.00 (0.4617) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 1× | all_ref_peak_adu_signed_med | -178.22 | -212.56 | -178.27 | -224.08 | neurofinder.03.00 (-467.21) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 1× | all_ref_peak_adu_rel_signed_med_pct | -57.69 | -56.69 | -57.81 | -56.53 | neurofinder.03.00 (-63.91) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 1× | fp_per_min_per_cell | 1.685 | 1.627 | 1.613 | 1.511 | neurofinder.01.00 (2.005) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 6× | event_f1 | 0.3671 | 0.3691 | 0.3565 | 0.3556 | neurofinder.03.00 (0.2230) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 6× | all_ref_peak_adu_signed_med | -236.14 | -281.16 | -236.53 | -296.69 | neurofinder.03.00 (-624.47) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 6× | all_ref_peak_adu_rel_signed_med_pct | -75.13 | -72.58 | -75.01 | -71.58 | neurofinder.03.00 (-85.81) |
| `ky4/static/border_p1_nonneg` | `r6_t2r_full_static` | 6× | fp_per_min_per_cell | 2.334 | 2.127 | 2.270 | 1.972 | neurofinder.02.01 (3.163) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | event_f1 | 0.3819 | 0.3887 | 0.3882 | 0.3993 | neurofinder.03.00 (0.3292) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | all_ref_peak_adu_signed_med | -196.45 | -233.64 | -195.20 | -244.36 | neurofinder.03.00 (-503.88) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | all_ref_peak_adu_rel_signed_med_pct | -63.94 | -62.09 | -63.13 | -60.39 | neurofinder.02.01 (-71.33) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 1× | fp_per_min_per_cell | 0.720 | 0.685 | 0.706 | 0.655 | neurofinder.01.01 (0.879) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | event_f1 | 0.2609 | 0.2658 | 0.2576 | 0.2631 | neurofinder.03.00 (0.1546) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | all_ref_peak_adu_signed_med | -207.72 | -245.84 | -207.17 | -257.83 | neurofinder.03.00 (-533.82) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | all_ref_peak_adu_rel_signed_med_pct | -61.94 | -59.71 | -61.51 | -58.39 | neurofinder.02.01 (-70.85) |
| `ky8/psis/border_p1_nonneg` | `I0_gauss_psis` | 6× | fp_per_min_per_cell | 1.644 | 1.091 | 1.689 | 0.968 | neurofinder.02.01 (3.853) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | event_f1 | 0.4274 | 0.4277 | 0.4207 | 0.4188 | neurofinder.03.00 (0.3562) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | all_ref_peak_adu_signed_med | -51.05 | -57.29 | -51.62 | -60.15 | neurofinder.03.00 (-118.89) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | all_ref_peak_adu_rel_signed_med_pct | -20.58 | -16.84 | -21.83 | -17.27 | neurofinder.02.01 (-35.52) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 1× | fp_per_min_per_cell | 4.011 | 3.217 | 4.086 | 3.054 | neurofinder.02.01 (7.185) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | event_f1 | 0.2368 | 0.2575 | 0.2256 | 0.2495 | neurofinder.03.00 (0.1500) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | all_ref_peak_adu_signed_med | -97.05 | -105.35 | -95.34 | -105.83 | neurofinder.03.00 (-196.86) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | all_ref_peak_adu_rel_signed_med_pct | -40.45 | -26.55 | -43.22 | -25.61 | neurofinder.02.01 (-96.06) |
| `ky8/psis/border_p1_nonneg` | `I0_linear_psis` | 6× | fp_per_min_per_cell | 12.158 | 4.420 | 13.675 | 3.863 | neurofinder.02.01 (43.112) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 1× | event_f1 | 0.4595 | 0.4546 | 0.4552 | 0.4472 | neurofinder.03.00 (0.3706) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 1× | all_ref_peak_adu_signed_med | -147.58 | -174.89 | -148.23 | -184.85 | neurofinder.03.00 (-385.18) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 1× | all_ref_peak_adu_rel_signed_med_pct | -47.29 | -45.37 | -47.68 | -45.24 | neurofinder.02.01 (-55.00) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 1× | fp_per_min_per_cell | 2.533 | 2.344 | 2.499 | 2.235 | neurofinder.02.01 (3.292) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 6× | event_f1 | 0.2824 | 0.2977 | 0.2700 | 0.2862 | neurofinder.03.00 (0.1729) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 6× | all_ref_peak_adu_signed_med | -174.06 | -202.76 | -173.84 | -212.03 | neurofinder.03.00 (-434.33) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 6× | all_ref_peak_adu_rel_signed_med_pct | -55.26 | -49.29 | -56.32 | -48.72 | neurofinder.02.01 (-79.14) |
| `ky8/psis/border_p1_nonneg` | `I0_psis_st` | 6× | fp_per_min_per_cell | 7.308 | 3.626 | 7.914 | 3.207 | neurofinder.02.01 (22.033) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | event_f1 | 0.4173 | 0.4155 | 0.4163 | 0.4137 | neurofinder.03.00 (0.3030) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | all_ref_peak_adu_signed_med | -207.69 | -248.40 | -209.83 | -264.82 | neurofinder.03.00 (-566.48) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | all_ref_peak_adu_rel_signed_med_pct | -63.46 | -62.81 | -63.77 | -63.01 | neurofinder.03.00 (-75.52) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 1× | fp_per_min_per_cell | 1.613 | 1.418 | 1.589 | 1.321 | neurofinder.02.01 (2.393) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | event_f1 | 0.2911 | 0.2974 | 0.2839 | 0.2898 | neurofinder.03.00 (0.1766) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | all_ref_peak_adu_signed_med | -240.77 | -287.02 | -240.70 | -302.33 | neurofinder.03.00 (-632.03) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | all_ref_peak_adu_rel_signed_med_pct | -76.18 | -72.40 | -76.60 | -71.70 | neurofinder.02.01 (-91.30) |
| `ky8/psis/border_p1_nonneg` | `r5_t0_corrected` | 6× | fp_per_min_per_cell | 2.185 | 2.029 | 2.170 | 1.957 | neurofinder.01.01 (3.158) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | event_f1 | 0.3822 | 0.3838 | 0.3812 | 0.3830 | neurofinder.01.01 (0.3466) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | all_ref_peak_adu_signed_med | -192.58 | -228.24 | -189.28 | -235.73 | neurofinder.03.00 (-460.79) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | all_ref_peak_adu_rel_signed_med_pct | -70.37 | -68.31 | -70.32 | -67.56 | neurofinder.02.01 (-78.59) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 1× | fp_per_min_per_cell | 1.245 | 1.183 | 1.232 | 1.145 | neurofinder.01.00 (1.647) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | event_f1 | 0.2801 | 0.2840 | 0.2737 | 0.2769 | neurofinder.03.00 (0.1807) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | all_ref_peak_adu_signed_med | -247.97 | -295.82 | -247.92 | -311.70 | neurofinder.03.00 (-647.11) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | all_ref_peak_adu_rel_signed_med_pct | -83.95 | -81.81 | -83.74 | -80.83 | neurofinder.02.01 (-92.47) |
| `ky8/psis/border_p1_nonneg` | `r6_t1r_control` | 6× | fp_per_min_per_cell | 2.049 | 1.756 | 2.136 | 1.775 | neurofinder.02.01 (3.221) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | event_f1 | 0.4064 | 0.4102 | 0.4059 | 0.4108 | neurofinder.03.00 (0.3305) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | all_ref_peak_adu_signed_med | -220.39 | -262.97 | -220.86 | -277.79 | neurofinder.03.00 (-579.58) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | all_ref_peak_adu_rel_signed_med_pct | -73.56 | -72.35 | -73.74 | -72.17 | neurofinder.03.00 (-79.75) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 1× | fp_per_min_per_cell | 1.483 | 1.510 | 1.454 | 1.481 | neurofinder.01.00 (1.631) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | event_f1 | 0.2874 | 0.2921 | 0.2769 | 0.2796 | neurofinder.03.00 (0.1465) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | all_ref_peak_adu_signed_med | -250.29 | -298.61 | -251.20 | -315.94 | neurofinder.03.00 (-660.85) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | all_ref_peak_adu_rel_signed_med_pct | -84.32 | -82.15 | -84.61 | -81.80 | neurofinder.02.01 (-93.03) |
| `ky8/psis/border_p1_nonneg` | `r6_t2r_full` | 6× | fp_per_min_per_cell | 2.376 | 2.014 | 2.391 | 1.914 | neurofinder.02.01 (3.822) |

## `border_p1` → `border_p1_nonneg` bridge comparison (T0 6×, isolated — never pooled with main protocol)

| bucket | arm | f | metric | 5-movie mean | 4-movie mean | 4-lab mean | 3-ext-lab mean | worst movie |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `ky4/psis/border_p1` | `r5_t0_corrected` | 6× | event_f1 | 0.3678 | 0.3735 | 0.3611 | 0.3665 | neurofinder.03.00 (0.2435) |
| `ky4/psis/border_p1` | `r5_t0_corrected` | 6× | all_ref_peak_adu_signed_med | -226.46 | -269.82 | -228.59 | -287.13 | neurofinder.03.00 (-616.02) |
| `ky4/psis/border_p1` | `r5_t0_corrected` | 6× | all_ref_peak_adu_rel_signed_med_pct | -70.93 | -67.12 | -71.30 | -66.34 | neurofinder.02.01 (-86.17) |
| `ky4/psis/border_p1` | `r5_t0_corrected` | 6× | fp_per_min_per_cell | 2.240 | 1.967 | 2.224 | 1.856 | neurofinder.02.01 (3.330) |

## Per-movie primary metrics (`raw_roi0`, z=3 frozen catalog, all modes)

| movie | arm | f | ky | geom | dark_b0 | F1 | prec | rec | FP/min/cell | all-ref ADU med | ADU rel % | ΔF/F med | onset lag ms | null F1 p95 |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neurofinder.01.00 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6206 | 0.6440 | 0.5987 | 1.231 | -102.71 | -18.10 | -0.0770 | -18.98 | 0.1453 |
| neurofinder.01.00 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4675 | 0.5912 | 0.3866 | 0.995 | -228.03 | -42.80 | -0.1763 | -59.71 | 0.1204 |
| neurofinder.01.00 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3387 | 0.5706 | 0.2409 | 0.674 | -331.49 | -66.17 | -0.2550 | -123.63 | 0.0892 |
| neurofinder.01.00 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4580 | 0.5808 | 0.3780 | 1.015 | -230.68 | -42.55 | -0.1749 | -51.40 | 0.1229 |
| neurofinder.01.00 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6208 | 0.5791 | 0.6689 | 1.808 | -11.19 | -1.93 | +0.0021 | +9.09 | 0.1525 |
| neurofinder.01.00 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.5055 | 0.4509 | 0.5753 | 2.606 | -31.90 | -5.99 | +0.0041 | +18.44 | 0.1402 |
| neurofinder.01.00 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.4121 | 0.3553 | 0.4907 | 3.312 | -79.07 | -14.01 | -0.0050 | +26.20 | 0.1282 |
| neurofinder.01.00 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6171 | 0.6546 | 0.5836 | 1.145 | -110.68 | -19.77 | -0.0833 | -21.88 | 0.1431 |
| neurofinder.01.00 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.5154 | 0.5445 | 0.4892 | 1.522 | -175.20 | -31.39 | -0.1315 | -32.32 | 0.1355 |
| neurofinder.01.00 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.4463 | 0.4267 | 0.4677 | 2.337 | -238.74 | -42.89 | -0.1742 | -9.12 | 0.1375 |
| neurofinder.01.00 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.5075 | 0.4610 | 0.5645 | 2.455 | -32.89 | -5.93 | +0.0022 | +21.07 | 0.1463 |
| neurofinder.01.00 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5958 | 0.6189 | 0.5744 | 1.316 | -188.79 | -35.50 | -0.1165 | -5.44 | 0.1456 |
| neurofinder.01.00 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.4977 | 0.5450 | 0.4580 | 1.423 | -275.22 | -51.98 | -0.1943 | -26.60 | 0.1323 |
| neurofinder.01.00 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.3932 | 0.4689 | 0.3386 | 1.427 | -333.29 | -63.00 | -0.2583 | -49.19 | 0.1205 |
| neurofinder.01.00 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.5884 | 0.6530 | 0.5354 | 1.058 | -222.80 | -44.20 | -0.1568 | -21.39 | 0.1439 |
| neurofinder.01.00 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4777 | 0.5261 | 0.4374 | 1.466 | -294.38 | -57.39 | -0.2044 | -20.91 | 0.1392 |
| neurofinder.01.00 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.4259 | 0.4686 | 0.3903 | 1.647 | -332.39 | -63.87 | -0.2347 | -39.15 | 0.1362 |
| neurofinder.01.00 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4808 | 0.5466 | 0.4291 | 1.324 | -257.27 | -51.43 | -0.1794 | -35.82 | 0.1371 |
| neurofinder.01.00 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6217 | 0.6139 | 0.6296 | 1.473 | -203.59 | -39.42 | -0.1047 | -7.47 | 0.1501 |
| neurofinder.01.00 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.5047 | 0.5034 | 0.5060 | 1.857 | -298.54 | -58.09 | -0.1971 | -19.58 | 0.1430 |
| neurofinder.01.00 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3953 | 0.4469 | 0.3544 | 1.631 | -361.52 | -72.20 | -0.2692 | -49.06 | 0.1211 |
| neurofinder.01.00 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.5080 | 0.4799 | 0.5396 | 2.175 | -295.01 | -57.20 | -0.1878 | -20.47 | 0.1492 |
| neurofinder.01.00 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.5094 | 0.4938 | 0.5260 | 2.005 | -297.22 | -57.64 | -0.1902 | -23.83 | 0.1389 |
| neurofinder.01.00 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4244 | 0.6090 | 0.3257 | 0.778 | -248.15 | -49.95 | -0.1586 | -63.97 | 0.1134 |
| neurofinder.01.00 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3802 | 0.3351 | 0.4394 | 3.244 | -119.65 | -20.25 | -0.0431 | +5.92 | 0.1230 |
| neurofinder.01.00 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.3262 | 0.3302 | 0.3224 | 2.433 | -225.63 | -41.63 | -0.1431 | -34.72 | 0.1119 |
| neurofinder.01.00 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.2409 | 0.3167 | 0.1944 | 1.560 | -346.44 | -61.73 | -0.2484 | -118.75 | 0.0831 |
| neurofinder.01.00 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.3343 | 0.3393 | 0.3294 | 2.386 | -258.36 | -43.92 | -0.1645 | -49.50 | 0.1089 |
| neurofinder.01.00 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3513 | 0.2867 | 0.4532 | 4.193 | -32.43 | -6.62 | +0.0616 | +45.65 | 0.1221 |
| neurofinder.01.00 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2804 | 0.2202 | 0.3857 | 5.080 | -60.54 | -11.66 | +0.1160 | +57.65 | 0.1080 |
| neurofinder.01.00 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.2188 | 0.1581 | 0.3552 | 7.038 | -179.10 | -33.92 | +0.0785 | +77.24 | 0.0976 |
| neurofinder.01.00 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.3750 | 0.3267 | 0.4401 | 3.374 | -124.65 | -21.31 | -0.0521 | +3.25 | 0.1246 |
| neurofinder.01.00 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.3196 | 0.2725 | 0.3861 | 3.834 | -188.06 | -33.57 | -0.0954 | +0.15 | 0.1172 |
| neurofinder.01.00 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.2730 | 0.2084 | 0.3956 | 5.589 | -292.11 | -50.81 | -0.1712 | +34.72 | 0.1073 |
| neurofinder.01.00 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.2905 | 0.2276 | 0.4017 | 5.072 | -92.99 | -16.53 | +0.0726 | +61.76 | 0.1106 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.3638 | 0.4887 | 0.2897 | 1.127 | -347.38 | -69.68 | -0.2528 | -40.95 | 0.1269 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.3489 | 0.4306 | 0.2932 | 1.442 | -371.23 | -74.42 | -0.2776 | -56.60 | 0.1224 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.3489 | 0.4306 | 0.2932 | 1.442 | -371.23 | -74.42 | -0.2776 | -56.60 | 0.1224 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.2546 | 0.3562 | 0.1981 | 1.332 | -409.38 | -79.63 | -0.3216 | -31.42 | 0.0927 |
| neurofinder.01.00 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.3856 | 0.4481 | 0.3384 | 1.551 | -384.90 | -78.83 | -0.2908 | -30.22 | 0.1299 |
| neurofinder.01.00 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.3432 | 0.4159 | 0.2921 | 1.526 | -402.67 | -82.79 | -0.3102 | -43.01 | 0.1224 |
| neurofinder.01.00 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.2693 | 0.3463 | 0.2202 | 1.546 | -414.69 | -86.32 | -0.3198 | -48.56 | 0.0936 |
| neurofinder.01.00 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.3355 | 0.4213 | 0.2788 | 1.424 | -406.46 | -83.61 | -0.3099 | -53.35 | 0.1180 |
| neurofinder.01.00 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.4104 | 0.4259 | 0.3960 | 1.986 | -365.11 | -71.80 | -0.2587 | -35.79 | 0.1306 |
| neurofinder.01.00 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.3536 | 0.3747 | 0.3346 | 2.077 | -391.91 | -78.89 | -0.3008 | -35.80 | 0.1218 |
| neurofinder.01.00 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.2782 | 0.3134 | 0.2501 | 2.038 | -411.56 | -85.10 | -0.3180 | -21.85 | 0.1004 |
| neurofinder.01.00 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.3518 | 0.4047 | 0.3112 | 1.703 | -410.30 | -85.50 | -0.3173 | -42.63 | 0.1245 |
| neurofinder.01.00 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.3569 | 0.3736 | 0.3417 | 2.131 | -398.25 | -79.54 | -0.2951 | -38.57 | 0.1203 |
| neurofinder.01.00 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.1260 | 0.0688 | 0.7434 | 37.398 | -370.71 | -73.79 | +1.2823 | +72.25 | 0.0829 |
| neurofinder.01.01 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6579 | 0.6888 | 0.6297 | 1.746 | -21.36 | -19.32 | -0.0549 | -21.51 | 0.1944 |
| neurofinder.01.01 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4888 | 0.6380 | 0.3961 | 1.380 | -50.92 | -47.14 | -0.1335 | -55.70 | 0.1551 |
| neurofinder.01.01 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3750 | 0.6481 | 0.2638 | 0.879 | -71.45 | -68.24 | -0.1820 | -124.27 | 0.1130 |
| neurofinder.01.01 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.5100 | 0.6648 | 0.4137 | 1.280 | -49.09 | -44.81 | -0.1222 | -64.01 | 0.1537 |
| neurofinder.01.01 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6587 | 0.6213 | 0.7009 | 2.623 | -2.27 | -1.97 | +0.0001 | +6.97 | 0.2112 |
| neurofinder.01.01 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.5583 | 0.5171 | 0.6068 | 3.479 | -10.11 | -9.02 | -0.0122 | +18.64 | 0.2071 |
| neurofinder.01.01 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.4969 | 0.4521 | 0.5516 | 4.104 | -18.39 | -17.08 | -0.0257 | +31.86 | 0.2030 |
| neurofinder.01.01 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6489 | 0.6978 | 0.6064 | 1.612 | -23.29 | -21.34 | -0.0605 | -25.85 | 0.1886 |
| neurofinder.01.01 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.5409 | 0.5990 | 0.4931 | 2.027 | -39.73 | -37.02 | -0.1018 | -31.01 | 0.1777 |
| neurofinder.01.01 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.5071 | 0.5083 | 0.5058 | 3.004 | -51.28 | -48.60 | -0.1298 | +4.14 | 0.1926 |
| neurofinder.01.01 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.5665 | 0.5243 | 0.6162 | 3.432 | -5.07 | -4.46 | +0.0019 | +17.42 | 0.2091 |
| neurofinder.01.01 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.6152 | 0.6886 | 0.5560 | 1.544 | -38.35 | -36.60 | -0.0911 | -16.23 | 0.1807 |
| neurofinder.01.01 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.5111 | 0.5931 | 0.4490 | 1.891 | -55.94 | -53.52 | -0.1408 | -30.36 | 0.1693 |
| neurofinder.01.01 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.4489 | 0.5412 | 0.3834 | 1.995 | -64.97 | -61.42 | -0.1669 | -38.10 | 0.1595 |
| neurofinder.01.01 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.6167 | 0.6756 | 0.5672 | 1.672 | -43.63 | -41.50 | -0.0878 | -4.80 | 0.1914 |
| neurofinder.01.01 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4388 | 0.6074 | 0.3435 | 1.363 | -67.80 | -64.79 | -0.1462 | -17.12 | 0.1514 |
| neurofinder.01.01 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.3466 | 0.6096 | 0.2422 | 0.952 | -79.17 | -77.24 | -0.1822 | -30.05 | 0.1191 |
| neurofinder.01.01 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4685 | 0.6045 | 0.3825 | 1.536 | -63.17 | -60.42 | -0.1526 | -22.82 | 0.1596 |
| neurofinder.01.01 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6520 | 0.6682 | 0.6365 | 1.940 | -34.52 | -33.22 | -0.0604 | -7.16 | 0.1985 |
| neurofinder.01.01 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.5221 | 0.5779 | 0.4761 | 2.134 | -60.27 | -57.74 | -0.1371 | -9.31 | 0.1844 |
| neurofinder.01.01 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.4215 | 0.5686 | 0.3349 | 1.560 | -75.53 | -73.54 | -0.1826 | -22.73 | 0.1507 |
| neurofinder.01.01 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.5214 | 0.5802 | 0.4735 | 2.103 | -61.06 | -59.54 | -0.1398 | -21.79 | 0.1820 |
| neurofinder.01.01 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.5395 | 0.6061 | 0.4861 | 1.939 | -58.82 | -56.76 | -0.1358 | -17.78 | 0.1783 |
| neurofinder.01.01 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4195 | 0.6503 | 0.3096 | 1.022 | -57.86 | -56.31 | -0.1303 | -71.66 | 0.1263 |
| neurofinder.01.01 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.4989 | 0.4973 | 0.5005 | 3.105 | -23.94 | -21.90 | -0.0431 | +0.10 | 0.1929 |
| neurofinder.01.01 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.4119 | 0.4924 | 0.3540 | 2.240 | -55.59 | -49.49 | -0.1330 | -47.04 | 0.1640 |
| neurofinder.01.01 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.3070 | 0.4994 | 0.2216 | 1.364 | -73.36 | -65.62 | -0.1800 | -110.57 | 0.1169 |
| neurofinder.01.01 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.4232 | 0.5022 | 0.3658 | 2.226 | -50.42 | -45.36 | -0.1154 | -52.35 | 0.1667 |
| neurofinder.01.01 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.4830 | 0.4564 | 0.5129 | 3.750 | -6.81 | -5.87 | +0.0131 | +28.01 | 0.1935 |
| neurofinder.01.01 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.4068 | 0.3861 | 0.4299 | 4.195 | -14.51 | -13.59 | +0.0133 | +41.09 | 0.1768 |
| neurofinder.01.01 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.3446 | 0.3135 | 0.3825 | 5.141 | -28.70 | -24.85 | -0.0012 | +58.50 | 0.1577 |
| neurofinder.01.01 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.4990 | 0.5051 | 0.4931 | 2.966 | -24.74 | -23.29 | -0.0486 | -4.21 | 0.1924 |
| neurofinder.01.01 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.4290 | 0.4419 | 0.4168 | 3.232 | -44.52 | -39.16 | -0.0957 | -5.53 | 0.1766 |
| neurofinder.01.01 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.3912 | 0.3751 | 0.4087 | 4.179 | -57.77 | -51.18 | -0.1302 | +31.22 | 0.1742 |
| neurofinder.01.01 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.4173 | 0.3937 | 0.4440 | 4.198 | -13.33 | -10.98 | +0.0218 | +34.28 | 0.1785 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.4830 | 0.5030 | 0.4646 | 2.818 | -57.82 | -58.59 | -0.1519 | +2.97 | 0.1920 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.4404 | 0.4538 | 0.4278 | 3.160 | -64.59 | -64.51 | -0.1503 | -7.14 | 0.1858 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.4404 | 0.4538 | 0.4278 | 3.160 | -64.59 | -64.51 | -0.1503 | -7.14 | 0.1858 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.3853 | 0.4126 | 0.3614 | 3.158 | -72.79 | -69.39 | -0.1650 | -3.09 | 0.1765 |
| neurofinder.01.01 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.4856 | 0.5012 | 0.4710 | 2.878 | -57.37 | -60.10 | -0.1336 | +5.63 | 0.1982 |
| neurofinder.01.01 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.4033 | 0.4834 | 0.3460 | 2.270 | -72.01 | -74.86 | -0.1669 | -2.83 | 0.1754 |
| neurofinder.01.01 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.3419 | 0.4703 | 0.2686 | 1.857 | -81.65 | -83.23 | -0.1941 | -8.90 | 0.1521 |
| neurofinder.01.01 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.4214 | 0.4871 | 0.3713 | 2.399 | -70.34 | -72.90 | -0.1596 | +1.18 | 0.1815 |
| neurofinder.01.01 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.5204 | 0.4981 | 0.5447 | 3.369 | -55.06 | -54.82 | -0.1330 | -2.05 | 0.2082 |
| neurofinder.01.01 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.4527 | 0.4639 | 0.4421 | 3.136 | -70.59 | -70.99 | -0.1780 | -1.26 | 0.1986 |
| neurofinder.01.01 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.3811 | 0.4422 | 0.3349 | 2.593 | -81.69 | -81.27 | -0.2087 | +12.56 | 0.1750 |
| neurofinder.01.01 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.4358 | 0.4461 | 0.4260 | 3.247 | -71.73 | -74.14 | -0.1712 | +2.38 | 0.2008 |
| neurofinder.01.01 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.4620 | 0.4751 | 0.4497 | 3.050 | -70.94 | -71.63 | -0.1833 | -10.44 | 0.1979 |
| neurofinder.01.01 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.4190 | 0.3791 | 0.4681 | 4.706 | -67.55 | -65.20 | +0.1188 | +3.77 | 0.1804 |
| neurofinder.02.01 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6355 | 0.6641 | 0.6092 | 1.778 | -16.45 | -22.66 | -0.2368 | -20.25 | 0.1098 |
| neurofinder.02.01 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4935 | 0.6391 | 0.4019 | 1.310 | -33.79 | -47.19 | -0.4994 | -51.05 | 0.0895 |
| neurofinder.02.01 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3550 | 0.6247 | 0.2480 | 0.860 | -47.71 | -71.33 | -0.7191 | -97.47 | 0.0677 |
| neurofinder.02.01 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4936 | 0.6426 | 0.4007 | 1.286 | -33.97 | -47.29 | -0.4979 | -45.10 | 0.0923 |
| neurofinder.02.01 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6347 | 0.5732 | 0.7109 | 3.054 | -5.22 | -6.65 | -0.0342 | +2.36 | 0.1185 |
| neurofinder.02.01 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.5181 | 0.4355 | 0.6393 | 4.781 | -10.54 | -14.89 | -0.0614 | +16.50 | 0.1215 |
| neurofinder.02.01 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.4264 | 0.3282 | 0.6084 | 7.185 | -26.05 | -35.52 | -0.2494 | +40.51 | 0.1171 |
| neurofinder.02.01 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6389 | 0.6810 | 0.6016 | 1.626 | -15.82 | -21.93 | -0.2238 | -22.15 | 0.1058 |
| neurofinder.02.01 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.5356 | 0.5778 | 0.4991 | 2.105 | -25.61 | -36.48 | -0.3782 | -30.28 | 0.1055 |
| neurofinder.02.01 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.4794 | 0.4646 | 0.4950 | 3.292 | -38.36 | -55.00 | -0.5578 | +19.47 | 0.1126 |
| neurofinder.02.01 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.5195 | 0.4374 | 0.6396 | 4.748 | -11.98 | -16.11 | -0.0934 | +15.24 | 0.1202 |
| neurofinder.02.01 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5638 | 0.4813 | 0.6805 | 4.232 | -31.00 | -48.51 | -0.3671 | +1.77 | 0.1165 |
| neurofinder.02.01 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.5006 | 0.5012 | 0.5000 | 2.872 | -37.10 | -56.71 | -0.3923 | -14.82 | 0.1060 |
| neurofinder.02.01 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.4242 | 0.4787 | 0.3808 | 2.393 | -44.85 | -66.02 | -0.5367 | +4.98 | 0.0974 |
| neurofinder.02.01 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.6060 | 0.6345 | 0.5800 | 1.928 | -29.04 | -41.74 | -0.2473 | -3.71 | 0.1150 |
| neurofinder.02.01 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4694 | 0.5647 | 0.4016 | 1.787 | -41.18 | -64.03 | -0.4561 | -7.00 | 0.0975 |
| neurofinder.02.01 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.3757 | 0.5295 | 0.2912 | 1.493 | -49.92 | -78.59 | -0.6470 | -9.78 | 0.0829 |
| neurofinder.02.01 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4809 | 0.5929 | 0.4045 | 1.603 | -39.26 | -62.72 | -0.3930 | -19.58 | 0.0988 |
| neurofinder.02.01 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6171 | 0.6356 | 0.5996 | 1.984 | -28.61 | -42.82 | -0.3244 | -10.84 | 0.1117 |
| neurofinder.02.01 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.5001 | 0.5720 | 0.4442 | 1.918 | -40.42 | -62.16 | -0.5264 | -19.23 | 0.1003 |
| neurofinder.02.01 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3913 | 0.5585 | 0.3011 | 1.374 | -50.09 | -78.44 | -0.7069 | +8.49 | 0.0833 |
| neurofinder.02.01 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.4864 | 0.5480 | 0.4372 | 2.081 | -40.94 | -62.70 | -0.4264 | -20.79 | 0.1032 |
| neurofinder.02.01 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.5104 | 0.5787 | 0.4565 | 1.918 | -40.86 | -61.67 | -0.5422 | -5.12 | 0.1038 |
| neurofinder.02.01 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4845 | 0.5267 | 0.4486 | 2.326 | -36.14 | -54.83 | +0.1229 | -32.31 | 0.1016 |
| neurofinder.02.01 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3066 | 0.2126 | 0.5496 | 11.747 | -27.18 | -35.20 | +0.1662 | +38.12 | 0.1204 |
| neurofinder.02.01 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.3059 | 0.2417 | 0.4165 | 7.539 | -40.11 | -51.16 | -0.1741 | -16.57 | 0.1075 |
| neurofinder.02.01 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.2412 | 0.2551 | 0.2287 | 3.853 | -55.20 | -70.85 | -0.6713 | -97.70 | 0.0839 |
| neurofinder.02.01 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.3063 | 0.2422 | 0.4165 | 7.519 | -41.91 | -56.02 | -0.2819 | -15.52 | 0.1100 |
| neurofinder.02.01 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2413 | 0.1504 | 0.6101 | 19.889 | -22.54 | -31.26 | +1.0181 | +69.11 | 0.1135 |
| neurofinder.02.01 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.1990 | 0.1183 | 0.6268 | 26.965 | -40.70 | -49.96 | +2.5926 | +95.06 | 0.1195 |
| neurofinder.02.01 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1541 | 0.0865 | 0.7071 | 43.112 | -63.89 | -96.06 | -0.7337 | +116.89 | 0.1112 |
| neurofinder.02.01 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.2954 | 0.1994 | 0.5695 | 13.197 | -27.09 | -34.48 | +0.2286 | +31.79 | 0.1195 |
| neurofinder.02.01 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.2631 | 0.1713 | 0.5669 | 15.829 | -39.37 | -49.67 | -0.0058 | +44.63 | 0.1176 |
| neurofinder.02.01 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.2213 | 0.1357 | 0.5996 | 22.033 | -59.27 | -79.14 | -0.7171 | +100.34 | 0.1130 |
| neurofinder.02.01 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.1962 | 0.1168 | 0.6136 | 26.786 | -40.25 | -53.94 | +2.2843 | +94.72 | 0.1161 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.3659 | 0.3787 | 0.3540 | 3.351 | -52.76 | -82.27 | -0.7917 | +11.96 | 0.0907 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.3448 | 0.3628 | 0.3286 | 3.330 | -52.99 | -86.17 | -0.7955 | +20.78 | 0.0932 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.3448 | 0.3628 | 0.3286 | 3.330 | -52.99 | -86.17 | -0.7955 | +20.78 | 0.0932 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.2661 | 0.3192 | 0.2281 | 2.808 | -55.81 | -91.30 | -0.8489 | -1.12 | 0.0818 |
| neurofinder.02.01 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.3253 | 0.4431 | 0.2570 | 1.864 | -54.67 | -86.68 | -0.8128 | +21.16 | 0.0878 |
| neurofinder.02.01 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.3025 | 0.3634 | 0.2591 | 2.619 | -54.54 | -89.07 | -0.8078 | +11.84 | 0.0851 |
| neurofinder.02.01 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.2642 | 0.2982 | 0.2371 | 3.221 | -56.59 | -92.47 | -0.8829 | +40.64 | 0.0848 |
| neurofinder.02.01 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.2714 | 0.4047 | 0.2041 | 1.733 | -55.71 | -92.14 | -0.8250 | -15.20 | 0.0726 |
| neurofinder.02.01 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.3830 | 0.4252 | 0.3484 | 2.719 | -52.50 | -78.41 | -0.7701 | +3.25 | 0.1016 |
| neurofinder.02.01 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.3451 | 0.3585 | 0.3327 | 3.435 | -53.79 | -85.42 | -0.7847 | +30.84 | 0.1068 |
| neurofinder.02.01 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.2686 | 0.2802 | 0.2579 | 3.822 | -56.98 | -93.03 | -0.8652 | +88.90 | 0.0963 |
| neurofinder.02.01 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.3020 | 0.3774 | 0.2518 | 2.397 | -55.71 | -91.02 | -0.8112 | +30.31 | 0.0900 |
| neurofinder.02.01 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.3591 | 0.3820 | 0.3388 | 3.163 | -56.07 | -85.32 | -0.8312 | +19.83 | 0.1023 |
| neurofinder.02.01 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.1312 | 0.0712 | 0.8359 | 62.916 | -54.42 | -100.00 | -1.1830 | +150.77 | 0.0982 |
| neurofinder.03.00 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6231 | 0.6868 | 0.5703 | 0.982 | -143.63 | -17.80 | -0.0770 | -30.70 | 0.0685 |
| neurofinder.03.00 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4509 | 0.6218 | 0.3537 | 0.812 | -338.28 | -43.60 | -0.1842 | -72.90 | 0.0562 |
| neurofinder.03.00 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3292 | 0.5897 | 0.2283 | 0.600 | -503.88 | -65.83 | -0.2737 | -117.44 | 0.0440 |
| neurofinder.03.00 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4454 | 0.6125 | 0.3500 | 0.837 | -331.57 | -43.14 | -0.1829 | -70.66 | 0.0559 |
| neurofinder.03.00 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6181 | 0.6668 | 0.5760 | 1.087 | -10.93 | -1.30 | +0.0005 | -2.58 | 0.0722 |
| neurofinder.03.00 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4611 | 0.5266 | 0.4101 | 1.393 | -51.40 | -5.75 | -0.0190 | -4.21 | 0.0640 |
| neurofinder.03.00 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3562 | 0.4127 | 0.3133 | 1.684 | -118.89 | -13.61 | -0.0653 | +7.81 | 0.0601 |
| neurofinder.03.00 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6184 | 0.6950 | 0.5570 | 0.923 | -153.79 | -19.34 | -0.0790 | -37.37 | 0.0676 |
| neurofinder.03.00 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.4654 | 0.5690 | 0.3938 | 1.127 | -281.67 | -35.11 | -0.1448 | -62.77 | 0.0593 |
| neurofinder.03.00 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.3706 | 0.4492 | 0.3153 | 1.461 | -385.18 | -47.11 | -0.2015 | -30.52 | 0.0560 |
| neurofinder.03.00 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.4573 | 0.5216 | 0.4071 | 1.410 | -41.30 | -4.62 | -0.0150 | -3.50 | 0.0642 |
| neurofinder.03.00 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5872 | 0.5752 | 0.5998 | 1.673 | -318.52 | -41.95 | -0.1623 | -8.21 | 0.0687 |
| neurofinder.03.00 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.4442 | 0.5326 | 0.3809 | 1.263 | -477.97 | -63.68 | -0.2493 | -39.74 | 0.0542 |
| neurofinder.03.00 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.3030 | 0.4837 | 0.2206 | 0.889 | -566.48 | -75.52 | -0.2994 | -64.49 | 0.0417 |
| neurofinder.03.00 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.6025 | 0.6774 | 0.5424 | 0.976 | -323.22 | -42.53 | -0.1697 | -13.88 | 0.0681 |
| neurofinder.03.00 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4588 | 0.5720 | 0.3830 | 1.082 | -416.65 | -54.42 | -0.2217 | -23.38 | 0.0570 |
| neurofinder.03.00 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.3606 | 0.4470 | 0.3022 | 1.412 | -460.79 | -58.76 | -0.2466 | -17.41 | 0.0520 |
| neurofinder.03.00 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4547 | 0.5506 | 0.3873 | 1.194 | -410.71 | -55.56 | -0.2179 | -46.40 | 0.0585 |
| neurofinder.03.00 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6052 | 0.5924 | 0.6186 | 1.608 | -331.08 | -45.19 | -0.1702 | -5.19 | 0.0700 |
| neurofinder.03.00 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.4610 | 0.4947 | 0.4317 | 1.665 | -475.38 | -65.24 | -0.2483 | -24.22 | 0.0622 |
| neurofinder.03.00 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3305 | 0.4198 | 0.2725 | 1.423 | -579.58 | -79.75 | -0.3042 | -43.53 | 0.0496 |
| neurofinder.03.00 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.4614 | 0.4884 | 0.4372 | 1.730 | -475.16 | -65.56 | -0.2428 | -30.57 | 0.0622 |
| neurofinder.03.00 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.4617 | 0.4941 | 0.4332 | 1.675 | -467.21 | -63.91 | -0.2403 | -17.86 | 0.0642 |
| neurofinder.03.00 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4512 | 0.5721 | 0.3725 | 1.053 | -388.12 | -51.58 | -0.1920 | -67.80 | 0.0559 |
| neurofinder.03.00 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2744 | 0.3857 | 0.2129 | 1.281 | -162.54 | -19.99 | -0.0361 | -6.46 | 0.0528 |
| neurofinder.03.00 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2063 | 0.3526 | 0.1458 | 1.011 | -358.07 | -43.58 | -0.1649 | -49.67 | 0.0402 |
| neurofinder.03.00 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1546 | 0.3595 | 0.0984 | 0.663 | -533.82 | -64.28 | -0.2739 | -102.64 | 0.0292 |
| neurofinder.03.00 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.2103 | 0.3508 | 0.1501 | 1.049 | -353.07 | -41.51 | -0.1607 | -48.99 | 0.0424 |
| neurofinder.03.00 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2544 | 0.3550 | 0.1982 | 1.360 | -41.68 | -4.30 | +0.0721 | +30.89 | 0.0512 |
| neurofinder.03.00 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.1889 | 0.2473 | 0.1529 | 1.758 | -78.85 | -9.16 | +0.0982 | +35.03 | 0.0459 |
| neurofinder.03.00 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1500 | 0.1842 | 0.1265 | 2.116 | -196.86 | -21.80 | +0.0365 | +56.62 | 0.0466 |
| neurofinder.03.00 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.2718 | 0.3915 | 0.2082 | 1.222 | -177.40 | -21.11 | -0.0400 | -12.14 | 0.0523 |
| neurofinder.03.00 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.2095 | 0.2972 | 0.1618 | 1.445 | -302.37 | -35.73 | -0.1090 | -35.29 | 0.0436 |
| neurofinder.03.00 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.1729 | 0.2216 | 0.1417 | 1.880 | -434.33 | -50.86 | -0.1852 | +12.30 | 0.0454 |
| neurofinder.03.00 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.1847 | 0.2482 | 0.1471 | 1.683 | -58.67 | -7.10 | +0.1039 | +26.62 | 0.0449 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.2990 | 0.4595 | 0.2216 | 0.985 | -578.75 | -77.74 | -0.3109 | -64.07 | 0.0488 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.2435 | 0.3695 | 0.1815 | 1.170 | -616.02 | -83.35 | -0.3345 | -78.56 | 0.0432 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.2502 | 0.3853 | 0.1853 | 1.116 | -613.76 | -82.79 | -0.3309 | -72.92 | 0.0430 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.1766 | 0.3429 | 0.1189 | 0.861 | -632.03 | -83.39 | -0.3383 | -65.19 | 0.0362 |
| neurofinder.03.00 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.2449 | 0.4212 | 0.1727 | 0.896 | -606.94 | -82.15 | -0.3252 | -32.96 | 0.0421 |
| neurofinder.03.00 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.1965 | 0.3070 | 0.1445 | 1.232 | -634.12 | -85.73 | -0.3394 | -24.23 | 0.0366 |
| neurofinder.03.00 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.1807 | 0.2379 | 0.1457 | 1.763 | -647.11 | -87.28 | -0.3455 | -23.70 | 0.0413 |
| neurofinder.03.00 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.1656 | 0.3796 | 0.1059 | 0.654 | -657.57 | -90.85 | -0.3495 | -87.88 | 0.0278 |
| neurofinder.03.00 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.3113 | 0.3840 | 0.2618 | 1.586 | -532.31 | -71.16 | -0.2816 | -32.86 | 0.0538 |
| neurofinder.03.00 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.2253 | 0.3564 | 0.1647 | 1.124 | -616.02 | -83.34 | -0.3309 | -48.62 | 0.0411 |
| neurofinder.03.00 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.1465 | 0.3204 | 0.0950 | 0.761 | -660.85 | -90.57 | -0.3507 | -61.28 | 0.0289 |
| neurofinder.03.00 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.1990 | 0.4159 | 0.1308 | 0.694 | -655.32 | -90.39 | -0.3516 | -60.13 | 0.0358 |
| neurofinder.03.00 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.2230 | 0.3508 | 0.1634 | 1.142 | -624.47 | -85.81 | -0.3356 | -56.15 | 0.0432 |
| neurofinder.03.00 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.2167 | 0.3076 | 0.1673 | 1.422 | -486.24 | -59.99 | -0.1539 | -45.02 | 0.0423 |
| neurofinder.04.00 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.7661 | 0.8130 | 0.7242 | 0.616 | -7.14 | -11.17 | -0.0453 | -19.42 | 0.0582 |
| neurofinder.04.00 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.6440 | 0.7562 | 0.5609 | 0.669 | -17.16 | -27.99 | -0.1067 | -35.08 | 0.0495 |
| neurofinder.04.00 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.5119 | 0.7149 | 0.3987 | 0.588 | -27.73 | -48.14 | -0.1734 | -67.20 | 0.0452 |
| neurofinder.04.00 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.6333 | 0.7789 | 0.5335 | 0.560 | -16.42 | -28.83 | -0.1037 | -34.13 | 0.0477 |
| neurofinder.04.00 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.7567 | 0.7423 | 0.7717 | 0.991 | -1.26 | -1.91 | -0.0063 | +4.98 | 0.0593 |
| neurofinder.04.00 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.5663 | 0.5070 | 0.6412 | 2.306 | -5.36 | -8.66 | -0.0272 | +15.47 | 0.0562 |
| neurofinder.04.00 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.4455 | 0.3622 | 0.5786 | 3.769 | -12.82 | -22.67 | -0.0662 | +76.50 | 0.0583 |
| neurofinder.04.00 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.7695 | 0.8239 | 0.7219 | 0.571 | -6.84 | -10.92 | -0.0426 | -20.80 | 0.0580 |
| neurofinder.04.00 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.6261 | 0.6601 | 0.5955 | 1.134 | -14.47 | -23.62 | -0.0898 | -29.85 | 0.0524 |
| neurofinder.04.00 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.4944 | 0.4445 | 0.5568 | 2.573 | -24.35 | -42.87 | -0.1505 | +7.28 | 0.0555 |
| neurofinder.04.00 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.6027 | 0.5970 | 0.6086 | 1.520 | -5.12 | -8.37 | -0.0248 | +8.79 | 0.0539 |
| neurofinder.04.00 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.7248 | 0.7701 | 0.6846 | 0.756 | -16.19 | -29.53 | -0.0960 | -23.32 | 0.0556 |
| neurofinder.04.00 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.6358 | 0.6929 | 0.5874 | 0.963 | -23.75 | -41.88 | -0.1459 | -24.46 | 0.0517 |
| neurofinder.04.00 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.5170 | 0.5642 | 0.4770 | 1.363 | -28.86 | -51.31 | -0.1833 | -13.93 | 0.0489 |
| neurofinder.04.00 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.6985 | 0.8210 | 0.6077 | 0.490 | -23.59 | -40.52 | -0.1340 | -7.88 | 0.0495 |
| neurofinder.04.00 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.5099 | 0.7001 | 0.4010 | 0.636 | -35.90 | -63.12 | -0.2163 | -17.43 | 0.0383 |
| neurofinder.04.00 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.4021 | 0.6062 | 0.3008 | 0.723 | -40.62 | -73.37 | -0.2473 | +16.35 | 0.0372 |
| neurofinder.04.00 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.5655 | 0.7264 | 0.4630 | 0.645 | -30.57 | -53.87 | -0.1874 | -53.76 | 0.0457 |
| neurofinder.04.00 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.7601 | 0.7664 | 0.7539 | 0.850 | -10.97 | -20.83 | -0.0596 | -6.01 | 0.0575 |
| neurofinder.04.00 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.6234 | 0.6513 | 0.5978 | 1.184 | -25.49 | -46.17 | -0.1492 | -10.03 | 0.0513 |
| neurofinder.04.00 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.4936 | 0.5408 | 0.4540 | 1.426 | -35.25 | -63.90 | -0.2084 | -0.10 | 0.0469 |
| neurofinder.04.00 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.6275 | 0.6472 | 0.6089 | 1.228 | -25.52 | -46.81 | -0.1428 | -17.07 | 0.0530 |
| neurofinder.04.00 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.6040 | 0.6912 | 0.5364 | 0.886 | -27.00 | -48.47 | -0.1567 | -14.56 | 0.0471 |
| neurofinder.04.00 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.6135 | 0.7608 | 0.5140 | 0.598 | -22.96 | -38.70 | -0.1322 | -71.43 | 0.0473 |
| neurofinder.04.00 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.4978 | 0.5288 | 0.4703 | 1.550 | -7.13 | -11.32 | -0.0294 | +12.57 | 0.0523 |
| neurofinder.04.00 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.4506 | 0.5527 | 0.3803 | 1.139 | -17.22 | -26.15 | -0.0949 | -16.68 | 0.0445 |
| neurofinder.04.00 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.3608 | 0.5586 | 0.2665 | 0.779 | -29.75 | -47.22 | -0.1794 | -55.21 | 0.0386 |
| neurofinder.04.00 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.4463 | 0.5674 | 0.3678 | 1.037 | -17.19 | -27.33 | -0.0969 | -18.42 | 0.0440 |
| neurofinder.04.00 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.4533 | 0.4498 | 0.4569 | 2.067 | -1.89 | -2.89 | +0.0137 | +47.49 | 0.0555 |
| neurofinder.04.00 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.3837 | 0.3634 | 0.4065 | 2.635 | -5.42 | -8.32 | +0.0065 | +59.96 | 0.0535 |
| neurofinder.04.00 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.3167 | 0.2825 | 0.3602 | 3.383 | -16.72 | -25.65 | -0.0563 | +114.02 | 0.0548 |
| neurofinder.04.00 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.5012 | 0.5385 | 0.4688 | 1.486 | -6.91 | -10.25 | -0.0281 | +9.48 | 0.0514 |
| neurofinder.04.00 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.4337 | 0.4563 | 0.4132 | 1.821 | -14.86 | -22.87 | -0.0725 | -3.45 | 0.0494 |
| neurofinder.04.00 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.3536 | 0.3301 | 0.3806 | 2.857 | -26.81 | -44.30 | -0.1543 | +49.87 | 0.0518 |
| neurofinder.04.00 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.3809 | 0.3755 | 0.3864 | 2.377 | -5.42 | -8.04 | +0.0069 | +59.06 | 0.0528 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.4915 | 0.4527 | 0.5376 | 2.404 | -19.87 | -31.83 | -0.0730 | +27.93 | 0.0563 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.4613 | 0.4532 | 0.4697 | 2.096 | -27.46 | -46.22 | -0.1366 | +14.70 | 0.0532 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.4613 | 0.4532 | 0.4697 | 2.096 | -27.46 | -46.22 | -0.1366 | +14.70 | 0.0532 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.3728 | 0.3488 | 0.4004 | 2.765 | -33.87 | -57.20 | -0.1973 | +24.13 | 0.0518 |
| neurofinder.04.00 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.4820 | 0.5145 | 0.4534 | 1.582 | -23.75 | -38.48 | -0.1148 | +32.64 | 0.0491 |
| neurofinder.04.00 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.4244 | 0.4690 | 0.3876 | 1.623 | -34.69 | -58.24 | -0.1793 | +19.92 | 0.0483 |
| neurofinder.04.00 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.3443 | 0.3834 | 0.3125 | 1.859 | -39.81 | -70.43 | -0.2201 | +60.06 | 0.0462 |
| neurofinder.04.00 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.4435 | 0.4817 | 0.4109 | 1.635 | -30.75 | -53.61 | -0.1612 | +1.36 | 0.0468 |
| neurofinder.04.00 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.5004 | 0.4831 | 0.5189 | 2.054 | -18.78 | -31.35 | -0.0868 | +28.68 | 0.0553 |
| neurofinder.04.00 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.4407 | 0.4302 | 0.4517 | 2.212 | -31.58 | -54.15 | -0.1756 | +18.82 | 0.0519 |
| neurofinder.04.00 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.3627 | 0.3459 | 0.3812 | 2.666 | -40.35 | -71.65 | -0.2344 | +42.44 | 0.0510 |
| neurofinder.04.00 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.4346 | 0.4285 | 0.4409 | 2.175 | -31.17 | -52.80 | -0.1593 | +13.50 | 0.0527 |
| neurofinder.04.00 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.4343 | 0.4277 | 0.4412 | 2.183 | -30.99 | -53.34 | -0.1760 | +29.63 | 0.0539 |
| neurofinder.04.00 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.4460 | 0.5084 | 0.3972 | 1.421 | -24.38 | -39.42 | -0.1095 | -31.71 | 0.0448 |

## FROC interpolated recall at fixed FP anchors (strictly bucketed, left end NEVER clamped)

`—` means the anchor lies below the minimum attained `fp_per_min_per_cell` of that movie's FROC curve (unsupported budget, not 0).

### FROC anchor common-support summary (canonical 5 movies)

| arm | f | ky | geom | dark_b0 | recall@1.5 mean (k/5 reached) | recall@2.0 mean (k/5 reached) | recall@3.0 mean (k/5 reached) |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6485 (5/5) | 0.6921 (5/5) | 0.7438 (5/5) |
| `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4666 (5/5) | 0.5022 (5/5) | 0.5507 (5/5) |
| `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3490 (5/5) | 0.3764 (5/5) | 0.4147 (5/5) |
| `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4704 (5/5) | 0.5046 (5/5) | 0.5526 (5/5) |
| `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6408 (5/5) | 0.6939 (5/5) | 0.7584 (5/5) |
| `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4433 (5/5) | 0.4981 (5/5) | 0.5795 (5/5) |
| `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3202 (5/5) | 0.3727 (5/5) | 0.4526 (5/5) |
| `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6446 (5/5) | 0.6869 (5/5) | 0.7385 (5/5) |
| `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.4834 (5/5) | 0.5303 (5/5) | 0.5902 (5/5) |
| `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.3695 (5/5) | 0.4186 (5/5) | 0.4946 (5/5) |
| `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.4628 (5/5) | 0.5156 (5/5) | 0.5911 (5/5) |
| `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.6017 (5/5) | 0.6449 (5/5) | 0.7040 (5/5) |
| `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.4597 (5/5) | 0.5027 (5/5) | 0.5641 (5/5) |
| `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.3493 (5/5) | 0.3893 (5/5) | 0.4505 (5/5) |
| `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.6040 (5/5) | 0.6505 (5/5) | 0.7081 (5/5) |
| `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4234 (5/5) | 0.4686 (5/5) | 0.5330 (5/5) |
| `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.3372 (5/5) | 0.3727 (5/5) | 0.4293 (5/5) |
| `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4443 (5/5) | 0.4851 (5/5) | 0.5452 (5/5) |
| `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6377 (5/5) | 0.6799 (5/5) | 0.7353 (5/5) |
| `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.4668 (5/5) | 0.5114 (5/5) | 0.5736 (5/5) |
| `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3439 (5/5) | 0.3842 (5/5) | 0.4454 (5/5) |
| `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.4677 (5/5) | 0.5103 (5/5) | 0.5727 (5/5) |
| `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.4749 (5/5) | 0.5188 (5/5) | 0.5792 (5/5) |
| `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4363 (5/5) | 0.4738 (5/5) | 0.5271 (5/5) |
| `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3341 (4/5) | 0.3802 (4/5) | 0.4026 (5/5) |
| `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2543 (5/5) | 0.2926 (5/5) | 0.3487 (5/5) |
| `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.2051 (5/5) | 0.2310 (5/5) | 0.2718 (5/5) |
| `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.2590 (5/5) | 0.2961 (5/5) | 0.3519 (5/5) |
| `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2976 (4/5) | 0.3440 (4/5) | 0.4106 (4/5) |
| `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2200 (4/5) | 0.2569 (4/5) | 0.3172 (4/5) |
| `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1638 (4/5) | 0.1949 (4/5) | 0.2455 (4/5) |
| `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.3362 (4/5) | 0.3785 (4/5) | 0.4439 (4/5) |
| `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.2646 (4/5) | 0.3020 (4/5) | 0.3617 (4/5) |
| `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.2063 (4/5) | 0.2428 (4/5) | 0.2988 (4/5) |
| `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.2247 (4/5) | 0.2619 (4/5) | 0.3223 (4/5) |
| `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.3165 (5/5) | 0.3604 (5/5) | 0.4253 (5/5) |
| `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.2806 (5/5) | 0.3198 (5/5) | 0.3798 (5/5) |
| `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.2819 (5/5) | 0.3209 (5/5) | 0.3805 (5/5) |
| `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.2121 (5/5) | 0.2454 (5/5) | 0.3000 (5/5) |
| `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.3086 (5/5) | 0.3488 (5/5) | 0.4114 (5/5) |
| `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.2567 (5/5) | 0.2931 (5/5) | 0.3504 (5/5) |
| `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.2031 (5/5) | 0.2359 (5/5) | 0.2889 (5/5) |
| `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.2591 (5/5) | 0.2944 (5/5) | 0.3508 (5/5) |
| `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.3401 (5/5) | 0.3817 (5/5) | 0.4478 (5/5) |
| `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.2755 (5/5) | 0.3140 (5/5) | 0.3721 (5/5) |
| `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.2034 (5/5) | 0.2381 (5/5) | 0.2909 (5/5) |
| `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.2640 (5/5) | 0.3018 (5/5) | 0.3624 (5/5) |
| `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.2753 (5/5) | 0.3170 (5/5) | 0.3796 (5/5) |
| `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.2715 (3/5) | 0.3103 (3/5) | 0.3687 (3/5) |

### Per-movie FROC anchor recall (strictly bucketed)

| movie | arm | f | ky | geom | dark_b0 | recall@1.5 | recall@2.0 | recall@3.0 |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| neurofinder.01.00 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6248 | 0.6732 | 0.7292 |
| neurofinder.01.00 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4400 | 0.4723 | 0.5220 |
| neurofinder.01.00 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3093 | 0.3338 | 0.3706 |
| neurofinder.01.00 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4287 | 0.4668 | 0.5172 |
| neurofinder.01.00 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6282 | 0.6827 | 0.7499 |
| neurofinder.01.00 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4609 | 0.5181 | 0.5965 |
| neurofinder.01.00 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3410 | 0.3912 | 0.4686 |
| neurofinder.01.00 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6175 | 0.6608 | 0.7186 |
| neurofinder.01.00 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.4861 | 0.5287 | 0.5873 |
| neurofinder.01.00 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.3900 | 0.4381 | 0.5058 |
| neurofinder.01.00 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.4679 | 0.5208 | 0.5945 |
| neurofinder.01.00 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5942 | 0.6481 | 0.7087 |
| neurofinder.01.00 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.4644 | 0.5053 | 0.5637 |
| neurofinder.01.00 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.3440 | 0.3812 | 0.4371 |
| neurofinder.01.00 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.5890 | 0.6311 | 0.6881 |
| neurofinder.01.00 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4405 | 0.4852 | 0.5542 |
| neurofinder.01.00 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.3767 | 0.4138 | 0.4710 |
| neurofinder.01.00 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4454 | 0.4903 | 0.5501 |
| neurofinder.01.00 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6318 | 0.6723 | 0.7323 |
| neurofinder.01.00 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.4682 | 0.5148 | 0.5725 |
| neurofinder.01.00 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3426 | 0.3812 | 0.4406 |
| neurofinder.01.00 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.4803 | 0.5245 | 0.5876 |
| neurofinder.01.00 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.4789 | 0.5255 | 0.5872 |
| neurofinder.01.00 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4065 | 0.4455 | 0.5047 |
| neurofinder.01.00 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3073 | 0.3542 | 0.4241 |
| neurofinder.01.00 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2599 | 0.2945 | 0.3501 |
| neurofinder.01.00 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1911 | 0.2155 | 0.2576 |
| neurofinder.01.00 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.2638 | 0.3024 | 0.3588 |
| neurofinder.01.00 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2723 | 0.3231 | 0.3892 |
| neurofinder.01.00 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.1877 | 0.2263 | 0.2884 |
| neurofinder.01.00 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1325 | 0.1622 | 0.2095 |
| neurofinder.01.00 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.3098 | 0.3548 | 0.4195 |
| neurofinder.01.00 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.2416 | 0.2824 | 0.3454 |
| neurofinder.01.00 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.1911 | 0.2304 | 0.2830 |
| neurofinder.01.00 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.2016 | 0.2396 | 0.3049 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.3269 | 0.3676 | 0.4289 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.2978 | 0.3365 | 0.3939 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.2978 | 0.3365 | 0.3939 |
| neurofinder.01.00 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.2113 | 0.2470 | 0.3005 |
| neurofinder.01.00 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.3335 | 0.3697 | 0.4308 |
| neurofinder.01.00 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.2898 | 0.3268 | 0.3836 |
| neurofinder.01.00 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.2167 | 0.2477 | 0.3025 |
| neurofinder.01.00 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.2848 | 0.3220 | 0.3777 |
| neurofinder.01.00 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.3574 | 0.3969 | 0.4525 |
| neurofinder.01.00 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.2898 | 0.3287 | 0.3854 |
| neurofinder.01.00 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.2102 | 0.2472 | 0.3012 |
| neurofinder.01.00 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.2929 | 0.3323 | 0.3944 |
| neurofinder.01.00 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.2934 | 0.3319 | 0.3920 |
| neurofinder.01.00 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | — | — | — |
| neurofinder.01.01 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.5958 | 0.6501 | 0.7151 |
| neurofinder.01.01 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4095 | 0.4588 | 0.5128 |
| neurofinder.01.01 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3164 | 0.3454 | 0.3834 |
| neurofinder.01.01 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4358 | 0.4769 | 0.5339 |
| neurofinder.01.01 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.5668 | 0.6357 | 0.7245 |
| neurofinder.01.01 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.3925 | 0.4632 | 0.5654 |
| neurofinder.01.01 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3204 | 0.3833 | 0.4705 |
| neurofinder.01.01 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.5899 | 0.6412 | 0.7044 |
| neurofinder.01.01 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.4260 | 0.4898 | 0.5651 |
| neurofinder.01.01 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.3600 | 0.4170 | 0.5055 |
| neurofinder.01.01 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.4144 | 0.4820 | 0.5818 |
| neurofinder.01.01 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5501 | 0.5961 | 0.6694 |
| neurofinder.01.01 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.4101 | 0.4579 | 0.5263 |
| neurofinder.01.01 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.3429 | 0.3838 | 0.4505 |
| neurofinder.01.01 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.5450 | 0.5983 | 0.6696 |
| neurofinder.01.01 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.3590 | 0.4104 | 0.4828 |
| neurofinder.01.01 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.2972 | 0.3375 | 0.4022 |
| neurofinder.01.01 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.3778 | 0.4268 | 0.4972 |
| neurofinder.01.01 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.5819 | 0.6409 | 0.7072 |
| neurofinder.01.01 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.4070 | 0.4621 | 0.5399 |
| neurofinder.01.01 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3274 | 0.3758 | 0.4454 |
| neurofinder.01.01 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.4111 | 0.4634 | 0.5380 |
| neurofinder.01.01 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.4373 | 0.4910 | 0.5621 |
| neurofinder.01.01 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.3599 | 0.4007 | 0.4582 |
| neurofinder.01.01 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3417 | 0.4060 | 0.4927 |
| neurofinder.01.01 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2823 | 0.3314 | 0.4006 |
| neurofinder.01.01 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.2297 | 0.2580 | 0.3011 |
| neurofinder.01.01 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.2990 | 0.3468 | 0.4092 |
| neurofinder.01.01 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3157 | 0.3744 | 0.4621 |
| neurofinder.01.01 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.2358 | 0.2810 | 0.3577 |
| neurofinder.01.01 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1813 | 0.2192 | 0.2830 |
| neurofinder.01.01 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.3438 | 0.4047 | 0.4953 |
| neurofinder.01.01 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.2693 | 0.3180 | 0.3989 |
| neurofinder.01.01 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.2236 | 0.2699 | 0.3455 |
| neurofinder.01.01 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.2421 | 0.2920 | 0.3696 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.3348 | 0.3930 | 0.4778 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.2914 | 0.3432 | 0.4174 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.2914 | 0.3432 | 0.4174 |
| neurofinder.01.01 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.2434 | 0.2857 | 0.3520 |
| neurofinder.01.01 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.3345 | 0.3903 | 0.4791 |
| neurofinder.01.01 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.2696 | 0.3212 | 0.3960 |
| neurofinder.01.01 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.2339 | 0.2787 | 0.3433 |
| neurofinder.01.01 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.2788 | 0.3321 | 0.4140 |
| neurofinder.01.01 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.3588 | 0.4224 | 0.5153 |
| neurofinder.01.01 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.2889 | 0.3476 | 0.4315 |
| neurofinder.01.01 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.2516 | 0.2954 | 0.3620 |
| neurofinder.01.01 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.2791 | 0.3317 | 0.4097 |
| neurofinder.01.01 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.3003 | 0.3607 | 0.4459 |
| neurofinder.01.01 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.2400 | 0.2925 | 0.3705 |
| neurofinder.02.01 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.5776 | 0.6244 | 0.6848 |
| neurofinder.02.01 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4173 | 0.4558 | 0.5041 |
| neurofinder.02.01 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3053 | 0.3323 | 0.3674 |
| neurofinder.02.01 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4210 | 0.4633 | 0.5125 |
| neurofinder.02.01 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.5738 | 0.6315 | 0.7070 |
| neurofinder.02.01 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4076 | 0.4581 | 0.5422 |
| neurofinder.02.01 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3087 | 0.3525 | 0.4277 |
| neurofinder.02.01 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.5847 | 0.6287 | 0.6860 |
| neurofinder.02.01 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.4424 | 0.4893 | 0.5484 |
| neurofinder.02.01 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.3600 | 0.4078 | 0.4778 |
| neurofinder.02.01 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.4126 | 0.4721 | 0.5520 |
| neurofinder.02.01 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5123 | 0.5573 | 0.6222 |
| neurofinder.02.01 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.3783 | 0.4336 | 0.5074 |
| neurofinder.02.01 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.3045 | 0.3477 | 0.4189 |
| neurofinder.02.01 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.5267 | 0.5849 | 0.6476 |
| neurofinder.02.01 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.3701 | 0.4178 | 0.4885 |
| neurofinder.02.01 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.2917 | 0.3272 | 0.3823 |
| neurofinder.02.01 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.3936 | 0.4368 | 0.5103 |
| neurofinder.02.01 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.5504 | 0.6006 | 0.6580 |
| neurofinder.02.01 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.4063 | 0.4502 | 0.5173 |
| neurofinder.02.01 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.3112 | 0.3494 | 0.4111 |
| neurofinder.02.01 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.3898 | 0.4307 | 0.5023 |
| neurofinder.02.01 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.4207 | 0.4628 | 0.5323 |
| neurofinder.02.01 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.3866 | 0.4282 | 0.4830 |
| neurofinder.02.01 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | — | — | 0.2238 |
| neurofinder.02.01 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.1479 | 0.1955 | 0.2577 |
| neurofinder.02.01 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1379 | 0.1624 | 0.2019 |
| neurofinder.02.01 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.1469 | 0.1857 | 0.2493 |
| neurofinder.02.01 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `I0_static` | 6× | 4 | static | border_p1_nonneg | — | — | — |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.2329 | 0.2761 | 0.3361 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.2040 | 0.2424 | 0.3099 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.2040 | 0.2424 | 0.3099 |
| neurofinder.02.01 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.1508 | 0.1834 | 0.2371 |
| neurofinder.02.01 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.2267 | 0.2654 | 0.3192 |
| neurofinder.02.01 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.1934 | 0.2228 | 0.2782 |
| neurofinder.02.01 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.1466 | 0.1771 | 0.2267 |
| neurofinder.02.01 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.1909 | 0.2171 | 0.2685 |
| neurofinder.02.01 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.2604 | 0.2956 | 0.3638 |
| neurofinder.02.01 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.2187 | 0.2556 | 0.3097 |
| neurofinder.02.01 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.1404 | 0.1737 | 0.2228 |
| neurofinder.02.01 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.1860 | 0.2256 | 0.2917 |
| neurofinder.02.01 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.2227 | 0.2651 | 0.3293 |
| neurofinder.02.01 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | — | — | — |
| neurofinder.03.00 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6189 | 0.6599 | 0.7096 |
| neurofinder.03.00 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4107 | 0.4375 | 0.4844 |
| neurofinder.03.00 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.2876 | 0.3106 | 0.3491 |
| neurofinder.03.00 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.4104 | 0.4358 | 0.4814 |
| neurofinder.03.00 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.6122 | 0.6560 | 0.7060 |
| neurofinder.03.00 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.4165 | 0.4466 | 0.4994 |
| neurofinder.03.00 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.2996 | 0.3279 | 0.3734 |
| neurofinder.03.00 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.6121 | 0.6514 | 0.7051 |
| neurofinder.03.00 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.4200 | 0.4549 | 0.5036 |
| neurofinder.03.00 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.3176 | 0.3460 | 0.3941 |
| neurofinder.03.00 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.4131 | 0.4469 | 0.5028 |
| neurofinder.03.00 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.5819 | 0.6191 | 0.6750 |
| neurofinder.03.00 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.3958 | 0.4270 | 0.4780 |
| neurofinder.03.00 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.2633 | 0.2893 | 0.3342 |
| neurofinder.03.00 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.5922 | 0.6324 | 0.6869 |
| neurofinder.03.00 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.4136 | 0.4492 | 0.4957 |
| neurofinder.03.00 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.3073 | 0.3365 | 0.3844 |
| neurofinder.03.00 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.4086 | 0.4434 | 0.4901 |
| neurofinder.03.00 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.6077 | 0.6435 | 0.7006 |
| neurofinder.03.00 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.4186 | 0.4500 | 0.5003 |
| neurofinder.03.00 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.2766 | 0.3029 | 0.3440 |
| neurofinder.03.00 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.4202 | 0.4508 | 0.4986 |
| neurofinder.03.00 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.4199 | 0.4517 | 0.5033 |
| neurofinder.03.00 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.4057 | 0.4376 | 0.4848 |
| neurofinder.03.00 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2236 | 0.2481 | 0.2872 |
| neurofinder.03.00 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.1680 | 0.1888 | 0.2256 |
| neurofinder.03.00 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1321 | 0.1494 | 0.1766 |
| neurofinder.03.00 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.1710 | 0.1929 | 0.2324 |
| neurofinder.03.00 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.2048 | 0.2284 | 0.2665 |
| neurofinder.03.00 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.1410 | 0.1615 | 0.1968 |
| neurofinder.03.00 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.1048 | 0.1224 | 0.1516 |
| neurofinder.03.00 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.2211 | 0.2445 | 0.2834 |
| neurofinder.03.00 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.1638 | 0.1825 | 0.2167 |
| neurofinder.03.00 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.1273 | 0.1457 | 0.1785 |
| neurofinder.03.00 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.1388 | 0.1587 | 0.1947 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.2487 | 0.2705 | 0.3079 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.1961 | 0.2164 | 0.2510 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.2027 | 0.2219 | 0.2547 |
| neurofinder.03.00 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.1448 | 0.1631 | 0.1968 |
| neurofinder.03.00 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.2054 | 0.2271 | 0.2646 |
| neurofinder.03.00 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.1567 | 0.1787 | 0.2139 |
| neurofinder.03.00 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.1348 | 0.1540 | 0.1867 |
| neurofinder.03.00 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.1452 | 0.1628 | 0.1922 |
| neurofinder.03.00 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.2566 | 0.2799 | 0.3196 |
| neurofinder.03.00 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.1812 | 0.2022 | 0.2392 |
| neurofinder.03.00 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.1239 | 0.1410 | 0.1703 |
| neurofinder.03.00 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.1715 | 0.1915 | 0.2263 |
| neurofinder.03.00 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.1804 | 0.2025 | 0.2399 |
| neurofinder.03.00 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.1702 | 0.1892 | 0.2236 |
| neurofinder.04.00 | `I0_gauss_psis` | 1× | 2 | psis | border_p1_nonneg | 0.8254 | 0.8530 | 0.8802 |
| neurofinder.04.00 | `I0_gauss_psis` | 1× | 4 | psis | border_p1_nonneg | 0.6552 | 0.6867 | 0.7302 |
| neurofinder.04.00 | `I0_gauss_psis` | 1× | 8 | psis | border_p1_nonneg | 0.5264 | 0.5601 | 0.6028 |
| neurofinder.04.00 | `I0_gauss_static` | 1× | 4 | static | border_p1_nonneg | 0.6560 | 0.6804 | 0.7178 |
| neurofinder.04.00 | `I0_linear_psis` | 1× | 2 | psis | border_p1_nonneg | 0.8233 | 0.8636 | 0.9043 |
| neurofinder.04.00 | `I0_linear_psis` | 1× | 4 | psis | border_p1_nonneg | 0.5388 | 0.6046 | 0.6940 |
| neurofinder.04.00 | `I0_linear_psis` | 1× | 8 | psis | border_p1_nonneg | 0.3315 | 0.4086 | 0.5229 |
| neurofinder.04.00 | `I0_psis_st` | 1× | 2 | psis | border_p1_nonneg | 0.8186 | 0.8524 | 0.8783 |
| neurofinder.04.00 | `I0_psis_st` | 1× | 4 | psis | border_p1_nonneg | 0.6427 | 0.6885 | 0.7468 |
| neurofinder.04.00 | `I0_psis_st` | 1× | 8 | psis | border_p1_nonneg | 0.4202 | 0.4839 | 0.5896 |
| neurofinder.04.00 | `I0_static` | 1× | 4 | static | border_p1_nonneg | 0.6058 | 0.6563 | 0.7243 |
| neurofinder.04.00 | `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 0.7701 | 0.8041 | 0.8448 |
| neurofinder.04.00 | `r5_t0_corrected` | 1× | 4 | psis | border_p1_nonneg | 0.6501 | 0.6894 | 0.7450 |
| neurofinder.04.00 | `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 0.4919 | 0.5447 | 0.6119 |
| neurofinder.04.00 | `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 0.7669 | 0.8060 | 0.8481 |
| neurofinder.04.00 | `r6_t1r_control` | 1× | 4 | psis | border_p1_nonneg | 0.5339 | 0.5804 | 0.6439 |
| neurofinder.04.00 | `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 0.4133 | 0.4486 | 0.5066 |
| neurofinder.04.00 | `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 0.5960 | 0.6284 | 0.6786 |
| neurofinder.04.00 | `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 0.8168 | 0.8423 | 0.8786 |
| neurofinder.04.00 | `r6_t2r_full` | 1× | 4 | psis | border_p1_nonneg | 0.6339 | 0.6796 | 0.7382 |
| neurofinder.04.00 | `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 0.4616 | 0.5118 | 0.5856 |
| neurofinder.04.00 | `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 0.6372 | 0.6822 | 0.7368 |
| neurofinder.04.00 | `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 0.6176 | 0.6629 | 0.7111 |
| neurofinder.04.00 | `unet3d_l1_psis_ky4` | 1× | 4 | psis | border_p1_nonneg | 0.6228 | 0.6569 | 0.7046 |
| neurofinder.04.00 | `I0_gauss_psis` | 6× | 2 | psis | border_p1_nonneg | 0.4639 | 0.5123 | 0.5855 |
| neurofinder.04.00 | `I0_gauss_psis` | 6× | 4 | psis | border_p1_nonneg | 0.4137 | 0.4531 | 0.5093 |
| neurofinder.04.00 | `I0_gauss_psis` | 6× | 8 | psis | border_p1_nonneg | 0.3347 | 0.3696 | 0.4215 |
| neurofinder.04.00 | `I0_gauss_static` | 6× | 4 | static | border_p1_nonneg | 0.4141 | 0.4527 | 0.5099 |
| neurofinder.04.00 | `I0_linear_psis` | 6× | 2 | psis | border_p1_nonneg | 0.3976 | 0.4499 | 0.5244 |
| neurofinder.04.00 | `I0_linear_psis` | 6× | 4 | psis | border_p1_nonneg | 0.3157 | 0.3591 | 0.4260 |
| neurofinder.04.00 | `I0_linear_psis` | 6× | 8 | psis | border_p1_nonneg | 0.2366 | 0.2758 | 0.3379 |
| neurofinder.04.00 | `I0_psis_st` | 6× | 2 | psis | border_p1_nonneg | 0.4699 | 0.5101 | 0.5775 |
| neurofinder.04.00 | `I0_psis_st` | 6× | 4 | psis | border_p1_nonneg | 0.3836 | 0.4250 | 0.4861 |
| neurofinder.04.00 | `I0_psis_st` | 6× | 8 | psis | border_p1_nonneg | 0.2832 | 0.3251 | 0.3880 |
| neurofinder.04.00 | `I0_static` | 6× | 4 | static | border_p1_nonneg | 0.3161 | 0.3572 | 0.4198 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 0.4394 | 0.4946 | 0.5760 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 0.4137 | 0.4607 | 0.5266 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 4 | psis | border_p1_nonneg | 0.4137 | 0.4607 | 0.5266 |
| neurofinder.04.00 | `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 0.3104 | 0.3481 | 0.4134 |
| neurofinder.04.00 | `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 0.4431 | 0.4914 | 0.5631 |
| neurofinder.04.00 | `r6_t1r_control` | 6× | 4 | psis | border_p1_nonneg | 0.3739 | 0.4158 | 0.4802 |
| neurofinder.04.00 | `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 0.2834 | 0.3222 | 0.3855 |
| neurofinder.04.00 | `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 0.3958 | 0.4379 | 0.5017 |
| neurofinder.04.00 | `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 0.4671 | 0.5139 | 0.5879 |
| neurofinder.04.00 | `r6_t2r_full` | 6× | 4 | psis | border_p1_nonneg | 0.3987 | 0.4359 | 0.4949 |
| neurofinder.04.00 | `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 0.2907 | 0.3332 | 0.3982 |
| neurofinder.04.00 | `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 0.3907 | 0.4279 | 0.4899 |
| neurofinder.04.00 | `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 0.3798 | 0.4247 | 0.4909 |
| neurofinder.04.00 | `unet3d_l1_psis_ky4` | 6× | 4 | psis | border_p1_nonneg | 0.4043 | 0.4491 | 0.5119 |

## F4 main-grid `ky=4 PSIS` dev-matched operating points (`raw_roi0` 19-pt FP burden)

Dev split: `neurofinder.00.08 [0,1600)` at 7 Hz, 460 ROIs, 5151 frozen reference events, `border_p1_nonneg`. Per photon factor, each arm selects the `z` in `1.50..6.00` (step 0.25) minimizing `|dev_fp(z) - dev_target_fp|` (tie -> lower dev_fp), where the target is `r5_t0_corrected` at `z=3` (`1×: 2.99364`, `6×: 6.91060` FP/min/cell). The dev-locked `z` is then evaluated on the 5-movie unified test FROC (equal mean); this is a **dev-matched operating point** and does NOT claim identical test FP. `unreached_above_target` arms never attained the target FP budget on dev and are reported only at their dev boundary (`z=6.0`).

| arm | f | dev target FP | dev matched FP | dev z | dev support status | dev P | dev R | test mean P | test mean R | test mean F1 | test mean FP |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `I0_gauss_psis` | 1× | 2.99364 | 2.55367 | 2.75 | `in_support_matched` | 0.2765 | 0.3320 | 0.5775 | 0.4741 | 0.5201 | 1.566 |
| `I0_linear_psis` | 1× | 2.99364 | 3.15285 | 3.00 | `in_support_matched` | 0.2426 | 0.3436 | 0.4874 | 0.5745 | 0.5219 | 2.913 |
| `I0_psis_st` | 1× | 2.99364 | 2.48291 | 3.00 | `in_support_matched` | 0.2828 | 0.3331 | 0.5901 | 0.4941 | 0.5367 | 1.583 |
| `r5_t0_corrected` | 1× | 2.99364 | 2.99364 | 3.00 | `exact_target` | 0.2784 | 0.3929 | 0.5730 | 0.4751 | 0.5179 | 1.682 |
| `r6_t1r_control` | 1× | 2.99364 | 2.66380 | 2.75 | `in_support_matched` | 0.2666 | 0.3295 | 0.5313 | 0.4499 | 0.4839 | 1.857 |
| `r6_t2r_full` | 1× | 2.99364 | 2.43440 | 3.00 | `in_support_matched` | 0.2890 | 0.3366 | 0.5599 | 0.4912 | 0.5223 | 1.752 |
| `unet3d_l1_psis_ky4` | 1× | 2.99364 | 2.65011 | 3.00 | `in_support_matched` | 0.2763 | 0.3442 | 0.6238 | 0.3941 | 0.4786 | 1.155 |
| `I0_gauss_psis` | 6× | 6.91060 | 7.25927 | 2.75 | `in_support_matched` | 0.0761 | 0.2035 | 0.3421 | 0.3709 | 0.3446 | 3.872 |
| `I0_linear_psis` | 6× | 6.91060 | 11.94147 | 6.00 | `unreached_above_target` | 0.0342 | 0.1440 | 0.5488 | 0.0975 | 0.0773 | 3.510 |
| `I0_psis_st` | 6× | 6.91060 | 6.97508 | 4.00 | `in_support_matched` | 0.0639 | 0.1621 | 0.5019 | 0.2207 | 0.2601 | 2.300 |
| `r5_t0_corrected` | 6× | 6.91060 | 6.91060 | 3.00 | `exact_target` | 0.0995 | 0.2598 | 0.4172 | 0.3409 | 0.3691 | 2.229 |
| `r6_t1r_control` | 6× | 6.91060 | 6.77022 | 2.25 | `in_support_matched` | 0.0807 | 0.2021 | 0.2809 | 0.4310 | 0.3372 | 4.963 |
| `r6_t2r_full` | 6× | 6.91060 | 7.84019 | 2.75 | `in_support_matched` | 0.0786 | 0.2275 | 0.3505 | 0.3894 | 0.3648 | 3.239 |
| `unet3d_l1_psis_ky4` | 6× | 6.91060 | 73.69573 | 6.00 | `unreached_above_target` | 0.0292 | 0.7529 | 0.4740 | 0.2974 | 0.1192 | 17.695 |

### Legacy extension arms — old-domain historical working points (`legacy_old_domain_extension_ref_only`)

Not `raw_roi0` FP-matched (old 40-ROI `precision>=0.50` selector, dev FP unavailable); strictly reference-only and separated from the F4 main grid.

| arm | f | ky | geom | dark_b0 | legacy z | legacy dev P | legacy dev R | prec≥0.50 met | legacy status | test mean P | test mean R | test mean F1 | test mean FP |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `r5_t0_corrected` | 1× | 2 | psis | border_p1_nonneg | 4.00 | 0.5738 | 0.2652 | yes | `legacy_unmatched_old_domain` | 0.8203 | 0.3750 | 0.5084 | 0.471 |
| `r5_t0_corrected` | 1× | 8 | psis | border_p1_nonneg | 5.00 | 0.3968 | 0.0631 | no | `legacy_unmatched_old_domain` | 0.7650 | 0.1232 | 0.2094 | 0.209 |
| `r6_t1r_control` | 1× | 2 | psis | border_p1_nonneg | 3.50 | 0.5801 | 0.2652 | yes | `legacy_unmatched_old_domain` | 0.8031 | 0.4300 | 0.5588 | 0.544 |
| `r6_t1r_control` | 1× | 8 | psis | border_p1_nonneg | 5.00 | 0.5000 | 0.0556 | yes | `legacy_unmatched_old_domain` | 0.7725 | 0.1073 | 0.1876 | 0.157 |
| `r6_t1r_control_last` | 1× | 4 | psis | border_p1_nonneg | 4.00 | 0.5588 | 0.1439 | yes | `legacy_unmatched_old_domain` | 0.7827 | 0.2435 | 0.3702 | 0.346 |
| `r6_t2r_full` | 1× | 2 | psis | border_p1_nonneg | 3.50 | 0.5677 | 0.3283 | yes | `legacy_unmatched_old_domain` | 0.7795 | 0.5083 | 0.6153 | 0.683 |
| `r6_t2r_full` | 1× | 8 | psis | border_p1_nonneg | 5.00 | 0.4821 | 0.0682 | no | `legacy_unmatched_old_domain` | 0.7543 | 0.1296 | 0.2185 | 0.201 |
| `r6_t2r_full_last` | 1× | 4 | psis | border_p1_nonneg | 4.00 | 0.5393 | 0.1212 | yes | `legacy_unmatched_old_domain` | 0.7422 | 0.3124 | 0.4379 | 0.521 |
| `r6_t2r_full_static` | 1× | 4 | static | border_p1_nonneg | 4.00 | 0.5126 | 0.1540 | yes | `legacy_unmatched_old_domain` | 0.7796 | 0.2981 | 0.4302 | 0.416 |
| `r5_t0_corrected` | 6× | 2 | psis | border_p1_nonneg | 5.00 | 0.3750 | 0.0379 | no | `legacy_unmatched_old_domain` | 0.7197 | 0.1259 | 0.2119 | 0.271 |
| `r5_t0_corrected` | 6× | 4 | psis | border_p1 | 5.00 | 0.1833 | 0.0556 | no | `legacy_unmatched_old_domain` | 0.6793 | 0.1116 | 0.1896 | 0.290 |
| `r5_t0_corrected` | 6× | 8 | psis | border_p1_nonneg | 5.00 | 0.1961 | 0.0253 | no | `legacy_unmatched_old_domain` | 0.5922 | 0.0748 | 0.1301 | 0.273 |
| `r6_t1r_control` | 6× | 2 | psis | border_p1_nonneg | 5.00 | 0.4231 | 0.0278 | no | `legacy_unmatched_old_domain` | 0.7268 | 0.1153 | 0.1950 | 0.244 |
| `r6_t1r_control` | 6× | 8 | psis | border_p1_nonneg | 5.00 | 0.0893 | 0.0126 | no | `legacy_unmatched_old_domain` | 0.5765 | 0.0755 | 0.1316 | 0.301 |
| `r6_t1r_control_last` | 6× | 4 | psis | border_p1_nonneg | 5.00 | 0.4167 | 0.0253 | no | `legacy_unmatched_old_domain` | 0.6950 | 0.1016 | 0.1741 | 0.245 |
| `r6_t2r_full` | 6× | 2 | psis | border_p1_nonneg | 5.00 | 0.3191 | 0.0379 | no | `legacy_unmatched_old_domain` | 0.7258 | 0.1481 | 0.2426 | 0.312 |
| `r6_t2r_full` | 6× | 8 | psis | border_p1_nonneg | 5.00 | 0.0743 | 0.0278 | no | `legacy_unmatched_old_domain` | 0.5769 | 0.0849 | 0.1443 | 0.363 |
| `r6_t2r_full_last` | 6× | 4 | psis | border_p1_nonneg | 5.00 | 0.3056 | 0.0278 | no | `legacy_unmatched_old_domain` | 0.6458 | 0.1105 | 0.1842 | 0.359 |
| `r6_t2r_full_static` | 6× | 4 | static | border_p1_nonneg | 4.00 | 0.1032 | 0.0732 | no | `legacy_unmatched_old_domain` | 0.5702 | 0.1973 | 0.2857 | 0.769 |

## Core paired deltas (5 canonical movies equal mean, Δevent_f1, wins/5)

| contrast | f | ky | mean ΔF1 | wins / n | status |
| --- | ---: | ---: | ---: | ---: | --- |
| `r6_t2r_full − r6_t1r_control` | 1× | 2 | +0.0288 | 5/5 | done |
| `r6_t2r_full − r6_t1r_control` | 1× | 4 | +0.0514 | 5/5 | done |
| `r6_t2r_full − r6_t1r_control` | 1× | 8 | +0.0242 | 3/5 | done |
| `r6_t2r_full − r6_t1r_control` | 6× | 2 | +0.0404 | 5/5 | done |
| `r6_t2r_full − r6_t1r_control` | 6× | 4 | +0.0295 | 5/5 | done |
| `r6_t2r_full − r6_t1r_control` | 6× | 8 | +0.0073 | 4/5 | done |
| `r6_t2r_full − r5_t0_corrected` | 1× | 2 | +0.0338 | 5/5 | done |
| `r6_t2r_full − r5_t0_corrected` | 1× | 4 | +0.0044 | 3/5 | done |
| `r6_t2r_full − r5_t0_corrected` | 1× | 8 | -0.0108 | 2/5 | done |
| `r6_t2r_full − r5_t0_corrected` | 6× | 2 | +0.0244 | 5/5 | done |
| `r6_t2r_full − r5_t0_corrected` | 6× | 4 | -0.0057 | 3/5 | done |
| `r6_t2r_full − r5_t0_corrected` | 6× | 8 | -0.0037 | 2/5 | done |
| `r6_t2r_full − I0_psis_st` | 1× | 2 | -0.0073 | 2/5 | done |
| `r6_t2r_full − I0_psis_st` | 1× | 4 | -0.0144 | 0/5 | done |
| `r6_t2r_full − I0_psis_st` | 1× | 8 | -0.0531 | 0/5 | done |
| `r6_t2r_full − I0_psis_st` | 6× | 2 | +0.0366 | 4/5 | done |
| `r6_t2r_full − I0_psis_st` | 6× | 4 | +0.0325 | 5/5 | done |
| `r6_t2r_full − I0_psis_st` | 6× | 8 | +0.0050 | 3/5 | done |
| `r6_t2r_full − I0_gauss_psis` | 1× | 2 | -0.0094 | 1/5 | done |
| `r6_t2r_full − I0_gauss_psis` | 1× | 4 | +0.0133 | 4/5 | done |
| `r6_t2r_full − I0_gauss_psis` | 1× | 8 | +0.0245 | 4/5 | done |
| `r6_t2r_full − I0_gauss_psis` | 6× | 2 | +0.0335 | 5/5 | done |
| `r6_t2r_full − I0_gauss_psis` | 6× | 4 | +0.0233 | 4/5 | done |
| `r6_t2r_full − I0_gauss_psis` | 6× | 8 | +0.0265 | 4/5 | done |
| `r5_t0_corrected − I0_gauss_psis` | 1× | 2 | -0.0432 | 0/5 | done |
| `r5_t0_corrected − I0_gauss_psis` | 1× | 4 | +0.0089 | 3/5 | done |
| `r5_t0_corrected − I0_gauss_psis` | 1× | 8 | +0.0353 | 4/5 | done |
| `r5_t0_corrected − I0_gauss_psis` | 6× | 2 | +0.0091 | 2/5 | done |
| `r5_t0_corrected − I0_gauss_psis` | 6× | 4 | +0.0290 | 5/5 | done |
| `r5_t0_corrected − I0_gauss_psis` | 6× | 8 | +0.0302 | 5/5 | done |
| `best − last` (T2R) | 1× | 4 | +0.0013 | 2/5 | done |
| `best − last` (T2R) | 6× | 4 | +0.0188 | 5/5 | done |
| `best − last` (T1R) | 1× | 4 | -0.0192 | 1/5 | done |
| `best − last` (T1R) | 6× | 4 | +0.0065 | 3/5 | done |
| `PSIS − Static` (T2R) | 1× | 4 | -0.0027 | 1/5 | done |
| `PSIS − Static` (T2R) | 6× | 4 | -0.0036 | 2/5 | done |
| `PSIS − Static` (`I0_linear_psis − I0_static`) | 1× | 4 | -0.0089 | 1/5 | done |
| `PSIS − Static` (`I0_linear_psis − I0_static`) | 6× | 4 | -0.0022 | 3/5 | done |
| `PSIS − Static` (`I0_psis_st − I0_static`) | 1× | 4 | +0.0060 | 4/5 | done |
| `PSIS − Static` (`I0_psis_st − I0_static`) | 6× | 4 | +0.0370 | 5/5 | done |
| `PSIS − Static` (`I0_gauss_psis − I0_gauss_static`) | 1× | 4 | +0.0009 | 3/5 | done |
| `PSIS − Static` (`I0_gauss_psis − I0_gauss_static`) | 6× | 4 | -0.0039 | 1/5 | done |


## Inference timing / memory

| arm | cold median (s) | hot median (s) | ms/frame | fps | peak allocated (GiB) | peak reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `I0_linear_psis@1x` | 5.4781 | 5.4781 | 10.6994 | 93.463 | 0.000 | 0.000 |
| `I0_psis_st@1x` | 8.0200 | 8.0200 | 15.6641 | 63.840 | 0.000 | 0.000 |
| `I0_gauss_psis@1x` | 8.3346 | 8.3346 | 16.2785 | 61.431 | 0.000 | 0.000 |
| `I0_linear_psis@6x` | 5.0125 | 5.0125 | 9.7900 | 102.145 | 0.000 | 0.000 |
| `I0_psis_st@6x` | 7.6582 | 7.6582 | 14.9575 | 66.856 | 0.000 | 0.000 |
| `I0_gauss_psis@6x` | 7.7704 | 7.7704 | 15.1765 | 65.891 | 0.000 | 0.000 |
| `unet3d_l1_psis_ky4@1x` | 75.5613 | 71.0324 | 138.7353 | 6.776 | 0.918 | 1.217 |
| `r5_t0_corrected@1x` | 159.6725 | 155.1412 | 303.0101 | 3.207 | 4.237 | 4.559 |
| `r6_t1r_control@1x` | 167.5733 | 162.9216 | 318.2062 | 3.055 | 0.940 | 1.141 |
| `r6_t2r_full@1x` | 197.0186 | 192.5812 | 376.1352 | 2.599 | 3.859 | 4.090 |

## Companion R6 artifacts

| artifact | exists | sha256 (12) |
| --- | --- | --- |
| `domain_audit.csv` | yes | a86e3b697201 |
| `catalog_manifest.json` | yes | ba8db74564a3 |
| `r5_to_r6_rescore.csv` | yes | bcd43ee07216 |
| `q1_audit.md` | yes | 18d42fde99ea |
| `anchor_regression.csv` | yes | 87b1f468aca0 |
| `q2_anchor.md` | yes | c30a1220fd9f |
| `budget_per_phase.csv` | yes | b50a271f7d4b |
| `budget_paired.csv` | yes | 5c19429d56a4 |
| `budget_paired_diffs.csv` | yes | 77667b69844c |
| `budget_froc.csv` | yes | 892c3f405eb4 |
| `budget_strata.csv` | yes | 29d870009863 |
| `budget_meta.json` | yes | 3b89cfcaa3f9 |
| `p_budget.md` | yes | 8a1317e1e818 |
| `three_photon_readiness.md` | yes | 442ed0061fce |
| `structure.csv` | yes | e911015cc1c0 |
| `fusion.csv` | yes | a641a201ba5f |
| `uncertainty.csv` | yes | 713abddd6af1 |
| `downstream_s_m_u.md` | yes | 54c2954af259 |
| `dev_froc_raw_roi0.json` | yes | 7aa65d073a29 |
| `timing.json` | yes | 5105f1ecbbd8 |

