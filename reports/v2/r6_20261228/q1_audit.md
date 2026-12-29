# R6 Q1 · Physical-domain / dark-pedestal / frozen-catalog audit

Generated: 2026-12-29T05:18:50+00:00 (100% CPU).

## 1. Root cause & fix summary

- **Dark-pedestal bug**: `fit_movie_obs_norm` took the P1 percentile of observed border pixels as `dark_b0`.
  On `neurofinder.03.00` 6x (read SD ~3695 ADU) this yielded `dark_b0 ≈ -8098 ADU`; the legacy R5 transform
  `max(scale*mu + offset - dark_b0, 0)` then added `+8098 ADU` to every pixel, and the corrupted
  `dark_offset_norm` collapsed blind `read_var` estimation to `0.0`.
- **Fix (R6 locked)**: `dark_b0_mode='border_p1_nonneg'` (default remains `'border_p1'` for 100% backward compatibility)
  using `max(0.0, P1(observed border pixels))`.  It keeps an exact `0.0` dark floor on dark/clean borders
  (e.g. `03.00` 1x, `02.01`, `00.08`) and eliminates the negative read-noise collapse
  (`03.00` 6x `-8098 ADU` -> `0.0`), while **not** mistaking bright tissue-filled borders for a dark pedestal.
  The earlier `border_median_nonneg` estimator (`max(0.0, median(observed border pixels))`) is retained only as a
  diagnostic comparator: it over-subtracts on bright tissue borders (`03.00` 1x ~2375 ADU, `01.00` 1x ~341 ADU)
  and on strong-noise frames (border median of zero-mean read noise is positive).
  Threaded through `load_func_records`, `FuncClipDataset`, `FuncWindowDataset`, `_prepare_tyx_clip_obs_only`,
  `train.py` (`data.dark_b0_mode`), and `eval_neurofinder_phase2.py` (`--dark-b0-mode`).
- **Unified physical domain (`spur_mpm/v2/metrics/functional.py::evaluate_traces_against_frozen_catalog`)**
  - primary `raw_roi0`: `F_pix = scale*mu + offset` (no dark_b0 subtraction), unbiased signed ROI mean first,
    non-negative clamp on the ROI trace, per-ROI P20 as `F0`, shared frozen-catalog floor
    `f0_floor = max(1e-4, 0.05 * median_ROI(|F0_ref|))`, `ΔF/F = (trace - F0) / max(max(F0,0), f0_floor)`.
  - sensitivity modes `signed` (no clamp at all) and `raw_pix0` (per-pixel clamp before ROI mean).
  - ONE 1-to-1 optimal matching table per mode drives all event metrics; full-reference (incl. FN) peak
    amplitudes use the same pre-onset local baseline window `[onset-5, onset-1]`; full validation suite
    (silent-ROI FP, unilateral near-neighbor crosstalk, 19-point fixed-z FROC, 31 circular time shifts).

## 2. Synthetic closed-loop ledger (border_p1 vs border_p1_nonneg [R6 locked] vs border_median_nonneg [diagnostic])

| case | factor | stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | neg_frac | F0 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| syn_const_500__f1 | 1 | obs_norm_fit_metadata | border_p1 | 500 | 500 | 1e-06 | 0 | 0.3 | 0.0001 | 0 | 200 |
| syn_const_500__f1 | 1 | roi_summary_raw_roi0 | border_p1 | 500 | 500 | 1e-06 | 0 | 0.3 | 0.0001 | 0 | 500 |
| syn_const_500__f1 | 1 | obs_norm_fit_metadata | border_p1_nonneg | 500 | 500 | 1e-06 | 0 | 0.3 | 0.0001 | 0 | 200 |
| syn_const_500__f1 | 1 | roi_summary_raw_roi0 | border_p1_nonneg | 500 | 500 | 1e-06 | 0 | 0.3 | 0.0001 | 0 | 500 |
| syn_const_500__f1 | 1 | obs_norm_fit_metadata | border_median_nonneg | 500 | 500 | 1e-06 | 0 | 0.3 | 0.0001 | 0 | 200 |
| syn_const_500__f1 | 1 | roi_summary_raw_roi0 | border_median_nonneg | 500 | 500 | 1e-06 | 0 | 0.3 | 0.0001 | 0 | 500 |
| syn_const_500__f6 | 6 | obs_norm_fit_metadata | border_p1 | -114.279 | -43.7229 | 2972.29 | 0.0237381 | 0.162975 | 0.0115243 | 0.666667 | -86.0567 |
| syn_const_500__f6 | 6 | roi_summary_raw_roi0 | border_p1 | -114.279 | -43.7229 | 2972.29 | 0.0237381 | 0.162975 | 0.0115243 | 0 | 402.858 |
| syn_const_500__f6 | 6 | obs_norm_fit_metadata | border_p1_nonneg | 0 | -43.7229 | 2972.29 | -0.0147102 | 0.168256 | 0.0166329 | 0.333333 | -26.2337 |
| syn_const_500__f6 | 6 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | -43.7229 | 2972.29 | -0.0147102 | 0.168256 | 0.0166329 | 0 | 402.858 |
| syn_const_500__f6 | 6 | obs_norm_fit_metadata | border_median_nonneg | 548.207 | -43.7229 | 2972.29 | -0.19915 | 0.386699 | 0.0218753 | 0.333333 | 193.049 |
| syn_const_500__f6 | 6 | roi_summary_raw_roi0 | border_median_nonneg | 548.207 | -43.7229 | 2972.29 | -0.19915 | 0.386699 | 0.0218753 | 0 | 402.858 |
| syn_dark_pedestal_300__f1 | 1 | obs_norm_fit_metadata | border_p1 | 300 | 300 | 320.295 | 0 | 0.3 | 0.0001 | 0 | 300 |
| syn_dark_pedestal_300__f1 | 1 | roi_summary_raw_roi0 | border_p1 | 300 | 300 | 320.295 | 0 | 0.3 | 0.0001 | 0 | 300 |
| syn_dark_pedestal_300__f1 | 1 | obs_norm_fit_metadata | border_p1_nonneg | 300 | 300 | 320.295 | 0 | 0.3 | 0.0001 | 0 | 300 |
| syn_dark_pedestal_300__f1 | 1 | roi_summary_raw_roi0 | border_p1_nonneg | 300 | 300 | 320.295 | 0 | 0.3 | 0.0001 | 0 | 300 |
| syn_dark_pedestal_300__f1 | 1 | obs_norm_fit_metadata | border_median_nonneg | 300 | 300 | 320.295 | 0 | 0.3 | 0.0001 | 0 | 300 |
| syn_dark_pedestal_300__f1 | 1 | roi_summary_raw_roi0 | border_median_nonneg | 300 | 300 | 320.295 | 0 | 0.3 | 0.0001 | 0 | 300 |
| syn_dark_pedestal_300__f6 | 6 | obs_norm_fit_metadata | border_p1 | -123.877 | -58.0809 | 1985.18 | 0.0331437 | 0.32564 | 0 | 0.666667 | -97.5586 |
| syn_dark_pedestal_300__f6 | 6 | roi_summary_raw_roi0 | border_p1 | -123.877 | -58.0809 | 1985.18 | 0.0331437 | 0.32564 | 0 | 0 | 199.898 |
| syn_dark_pedestal_300__f6 | 6 | obs_norm_fit_metadata | border_p1_nonneg | 0 | -58.0809 | 1985.18 | -0.0292573 | 0.411744 | 0 | 0.333333 | -34.8486 |
| syn_dark_pedestal_300__f6 | 6 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | -58.0809 | 1985.18 | -0.0292573 | 0.411744 | 0 | 0 | 199.898 |
| syn_dark_pedestal_300__f6 | 6 | obs_norm_fit_metadata | border_median_nonneg | 55.957 | -58.0809 | 1985.18 | -0.0574447 | 0.459019 | 0 | 0.333333 | -12.4658 |
| syn_dark_pedestal_300__f6 | 6 | roi_summary_raw_roi0 | border_median_nonneg | 55.957 | -58.0809 | 1985.18 | -0.0574447 | 0.459019 | 0 | 0 | 199.898 |
| syn_single_peak__f1 | 1 | obs_norm_fit_metadata | border_p1 | 600 | 600 | 264.749 | 0 | 0.3 | 0.0001 | 0 | 398.849 |
| syn_single_peak__f1 | 1 | roi_summary_raw_roi0 | border_p1 | 600 | 600 | 264.749 | 0 | 0.3 | 0.0001 | 0 | 600 |
| syn_single_peak__f1 | 1 | obs_norm_fit_metadata | border_p1_nonneg | 600 | 600 | 264.749 | 0 | 0.3 | 0.0001 | 0 | 398.849 |
| syn_single_peak__f1 | 1 | roi_summary_raw_roi0 | border_p1_nonneg | 600 | 600 | 264.749 | 0 | 0.3 | 0.0001 | 0 | 600 |
| syn_single_peak__f1 | 1 | obs_norm_fit_metadata | border_median_nonneg | 600 | 600 | 264.749 | 0 | 0.3 | 0.0001 | 0 | 398.849 |
| syn_single_peak__f1 | 1 | roi_summary_raw_roi0 | border_median_nonneg | 600 | 600 | 264.749 | 0 | 0.3 | 0.0001 | 0 | 600 |
| syn_single_peak__f6 | 6 | obs_norm_fit_metadata | border_p1 | -110.781 | -34.6308 | 3055.01 | 0.0249262 | 0.137154 | 0.0116148 | 0.666667 | -80.3207 |
| syn_single_peak__f6 | 6 | roi_summary_raw_roi0 | border_p1 | -110.781 | -34.6308 | 3055.01 | 0.0249262 | 0.137154 | 0.0116148 | 0 | 490.993 |
| syn_single_peak__f6 | 6 | obs_norm_fit_metadata | border_p1_nonneg | 0 | -34.6308 | 3055.01 | -0.0113357 | 0.139853 | 0.0159565 | 0.333333 | -20.7785 |
| syn_single_peak__f6 | 6 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | -34.6308 | 3055.01 | -0.0113357 | 0.139853 | 0.0159565 | 0 | 490.993 |
| syn_single_peak__f6 | 6 | obs_norm_fit_metadata | border_median_nonneg | 582.124 | -34.6308 | 3055.01 | -0.201883 | 0.281204 | 0.0230107 | 0.333333 | 212.071 |
| syn_single_peak__f6 | 6 | roi_summary_raw_roi0 | border_median_nonneg | 582.124 | -34.6308 | 3055.01 | -0.201883 | 0.281204 | 0.0230107 | 0 | 490.993 |
| syn_adjacent_double_peak__f1 | 1 | obs_norm_fit_metadata | border_p1 | 600 | 600 | 200 | 0 | 0.3 | 0.0001 | 0 | 360 |
| syn_adjacent_double_peak__f1 | 1 | roi_summary_raw_roi0 | border_p1 | 600 | 600 | 200 | 0 | 0.3 | 0.0001 | 0 | 600 |
| syn_adjacent_double_peak__f1 | 1 | obs_norm_fit_metadata | border_p1_nonneg | 600 | 600 | 200 | 0 | 0.3 | 0.0001 | 0 | 360 |
| syn_adjacent_double_peak__f1 | 1 | roi_summary_raw_roi0 | border_p1_nonneg | 600 | 600 | 200 | 0 | 0.3 | 0.0001 | 0 | 600 |
| syn_adjacent_double_peak__f1 | 1 | obs_norm_fit_metadata | border_median_nonneg | 600 | 600 | 200 | 0 | 0.3 | 0.0001 | 0 | 360 |
| syn_adjacent_double_peak__f1 | 1 | roi_summary_raw_roi0 | border_median_nonneg | 600 | 600 | 200 | 0 | 0.3 | 0.0001 | 0 | 600 |
| syn_adjacent_double_peak__f6 | 6 | obs_norm_fit_metadata | border_p1 | -111.253 | -35.527 | 3054.21 | 0.0247941 | 0.140869 | 0.0115331 | 0.666667 | -80.9628 |
| syn_adjacent_double_peak__f6 | 6 | roi_summary_raw_roi0 | border_p1 | -111.253 | -35.527 | 3054.21 | 0.0247941 | 0.140869 | 0.0115331 | 0 | 454.371 |
| syn_adjacent_double_peak__f6 | 6 | obs_norm_fit_metadata | border_p1_nonneg | 0 | -35.527 | 3054.21 | -0.0116321 | 0.143664 | 0.016011 | 0.333333 | -21.3162 |
| syn_adjacent_double_peak__f6 | 6 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | -35.527 | 3054.21 | -0.0116321 | 0.143664 | 0.016011 | 0 | 454.371 |
| syn_adjacent_double_peak__f6 | 6 | obs_norm_fit_metadata | border_median_nonneg | 580.95 | -35.527 | 3054.21 | -0.201845 | 0.293829 | 0.0226893 | 0.333333 | 211.064 |
| syn_adjacent_double_peak__f6 | 6 | roi_summary_raw_roi0 | border_median_nonneg | 580.95 | -35.527 | 3054.21 | -0.201845 | 0.293829 | 0.0226893 | 0 | 454.371 |
| syn_no_event_noise__f1 | 1 | obs_norm_fit_metadata | border_p1 | 364.498 | 365.618 | 78.3691 | 0.0142874 | 0 | 0.043099 | 0 | 192.821 |
| syn_no_event_noise__f1 | 1 | roi_summary_raw_roi0 | border_p1 | 364.498 | 365.618 | 78.3691 | 0.0142874 | 0 | 0.043099 | 0 | 397.14 |
| syn_no_event_noise__f1 | 1 | obs_norm_fit_metadata | border_p1_nonneg | 364.498 | 365.618 | 78.3691 | 0.0142874 | 0 | 0.043099 | 0 | 192.821 |
| syn_no_event_noise__f1 | 1 | roi_summary_raw_roi0 | border_p1_nonneg | 364.498 | 365.618 | 78.3691 | 0.0142874 | 0 | 0.043099 | 0 | 397.14 |
| syn_no_event_noise__f1 | 1 | obs_norm_fit_metadata | border_median_nonneg | 400.174 | 380.798 | 63.1889 | -0.306639 | 0.205439 | 0.0473432 | 0 | 190.233 |
| syn_no_event_noise__f1 | 1 | roi_summary_raw_roi0 | border_median_nonneg | 400.174 | 380.798 | 63.1889 | -0.306639 | 0.205439 | 0.0473432 | 0 | 397.221 |
| syn_no_event_noise__f6 | 6 | obs_norm_fit_metadata | border_p1 | -121.816 | -51.7633 | 2481.46 | 0.0282305 | 0.302467 | 0 | 0.666667 | -93.7951 |
| syn_no_event_noise__f6 | 6 | roi_summary_raw_roi0 | border_p1 | -121.816 | -51.7633 | 2481.46 | 0.0282305 | 0.302467 | 0 | 0 | 302.309 |
| syn_no_event_noise__f6 | 6 | obs_norm_fit_metadata | border_p1_nonneg | 0 | -51.7633 | 2481.46 | -0.02086 | 0.36349 | 0 | 0.333333 | -31.058 |
| syn_no_event_noise__f6 | 6 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | -51.7633 | 2481.46 | -0.02086 | 0.36349 | 0 | 0 | 302.309 |
| syn_no_event_noise__f6 | 6 | obs_norm_fit_metadata | border_median_nonneg | 126.307 | -51.7633 | 2481.46 | -0.0717602 | 0.444469 | 0.000654561 | 0.333333 | 19.4648 |
| syn_no_event_noise__f6 | 6 | roi_summary_raw_roi0 | border_median_nonneg | 126.307 | -51.7633 | 2481.46 | -0.0717602 | 0.444469 | 0.000654561 | 0 | 302.309 |
| syn_near_zero_baseline__f1 | 1 | obs_norm_fit_metadata | border_p1 | 0 | 0 | 49.3335 | 0 | 0.00157194 | 8.82997e-06 | 0 | 0 |
| syn_near_zero_baseline__f1 | 1 | roi_summary_raw_roi0 | border_p1 | 0 | 0 | 49.3335 | 0 | 0.00157194 | 8.82997e-06 | 0 | 1.28434e-08 |
| syn_near_zero_baseline__f1 | 1 | obs_norm_fit_metadata | border_p1_nonneg | 0 | 0 | 49.3335 | 0 | 0.00157194 | 8.82997e-06 | 0 | 0 |
| syn_near_zero_baseline__f1 | 1 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | 0 | 49.3335 | 0 | 0.00157194 | 8.82997e-06 | 0 | 1.28434e-08 |
| syn_near_zero_baseline__f1 | 1 | obs_norm_fit_metadata | border_median_nonneg | 0 | 0 | 49.3335 | 0 | 0.00157194 | 8.82997e-06 | 0 | 0 |
| syn_near_zero_baseline__f1 | 1 | roi_summary_raw_roi0 | border_median_nonneg | 0 | 0 | 49.3335 | 0 | 0.00157194 | 8.82997e-06 | 0 | 1.28434e-08 |
| syn_near_zero_baseline__f6 | 6 | obs_norm_fit_metadata | border_p1 | -137.538 | -77.2685 | 253.214 | 0.238017 | 0.000916063 | 0.0629722 | 0.666667 | -113.43 |
| syn_near_zero_baseline__f6 | 6 | roi_summary_raw_roi0 | border_p1 | -137.538 | -77.2685 | 253.214 | 0.238017 | 0.000916063 | 0.0629722 | 0 | 0 |
| syn_near_zero_baseline__f6 | 6 | obs_norm_fit_metadata | border_p1_nonneg | 0 | -77.2685 | 253.214 | -0.305151 | 0.210507 | 0.0457692 | 0.333333 | -46.3611 |
| syn_near_zero_baseline__f6 | 6 | roi_summary_raw_roi0 | border_p1_nonneg | 0 | -77.2685 | 253.214 | -0.305151 | 0.210507 | 0.0457692 | 0 | 0 |
| syn_near_zero_baseline__f6 | 6 | obs_norm_fit_metadata | border_median_nonneg | 0 | -77.2685 | 253.214 | -0.305151 | 0.210507 | 0.0457692 | 0.333333 | -46.3611 |
| syn_near_zero_baseline__f6 | 6 | roi_summary_raw_roi0 | border_median_nonneg | 0 | -77.2685 | 253.214 | -0.305151 | 0.210507 | 0.0457692 | 0 | 0 |

## 3. Real slices: `03.00 ROI 165 [340,415)` + `02.01` + `00.08`

### neurofinder.03.00__340_415__f6

| stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | F0 | peak_height | neg_frac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| degraded_roi_traces_signed | border_p1 |  |  |  |  |  |  | 1946.54 | 2379.76 | 0 |
| degraded_roi_traces_signed | border_p1_nonneg |  |  |  |  |  |  | 1946.54 | 2379.76 | 0 |
| degraded_roi_traces_signed | border_median_nonneg |  |  |  |  |  |  | 1946.54 | 2379.76 | 0 |
| obs_norm_fit_metadata | border_p1 | -8111.24 | -8066.92 | 38757.5 | 0.00114355 | 0.104752 | 0 | -8093.51 | 46851 | 0.666667 |
| obs_norm_fit_metadata | border_p1_nonneg | 0 | -3920.6 | 34611.2 | -0.113276 | 0.244374 | 0.00833443 | -2352.36 | 36963.6 | 0.333333 |
| obs_norm_fit_metadata | border_median_nonneg | 1762 | -3920.6 | 34611.2 | -0.164184 | 0.295393 | 0.0126014 | -1647.56 | 36258.8 | 0.333333 |
| roi_summary_raw_roi0 | border_p1 | -8111.24 | -8066.92 | 38757.5 | 0.00114355 | 0.104752 | 0 | 1803.46 | 3462.55 | 0 |
| roi_summary_raw_roi0 | border_p1_nonneg | 0 | -3920.6 | 34611.2 | -0.113276 | 0.244374 | 0.00833443 | 1803.46 | 3462.55 | 0 |
| roi_summary_raw_roi0 | border_median_nonneg | 1762 | -3920.6 | 34611.2 | -0.164184 | 0.295393 | 0.0126014 | 1803.46 | 3462.55 | 0 |
| roi_summary_signed | border_p1 | -8111.24 | -8066.92 | 38757.5 | 0.00114355 | 0.104752 | 0 | 1803.46 | 3462.55 | 0 |
| roi_summary_signed | border_p1_nonneg | 0 | -3920.6 | 34611.2 | -0.113276 | 0.244374 | 0.00833443 | 1803.46 | 3462.55 | 0 |
| roi_summary_signed | border_median_nonneg | 1762 | -3920.6 | 34611.2 | -0.164184 | 0.295393 | 0.0126014 | 1803.46 | 3462.55 | 0 |
| roi_summary_raw_pix0 | border_p1 | -8111.24 | -8066.92 | 38757.5 | 0.00114355 | 0.104752 | 0 | 2770.25 | 2655.46 | 0 |
| roi_summary_raw_pix0 | border_p1_nonneg | 0 | -3920.6 | 34611.2 | -0.113276 | 0.244374 | 0.00833443 | 2770.25 | 2655.46 | 0 |
| roi_summary_raw_pix0 | border_median_nonneg | 1762 | -3920.6 | 34611.2 | -0.164184 | 0.295393 | 0.0126014 | 2770.25 | 2655.46 | 0 |

### neurofinder.03.00__340_415__f1

| stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | F0 | peak_height | neg_frac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| obs_norm_fit_metadata | border_p1 | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 207.2 | 7465.8 | 0 |
| obs_norm_fit_metadata | border_p1_nonneg | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 207.2 | 7465.8 | 0 |
| obs_norm_fit_metadata | border_median_nonneg | 2415 | 518 | 7673 | -0.247231 | 0.0484551 | 0.0212364 | 1276.8 | 6396.2 | 0 |
| roi_summary_raw_roi0 | border_p1 | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 2095.62 | 2142.2 | 0 |
| roi_summary_raw_roi0 | border_p1_nonneg | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 2095.62 | 2142.2 | 0 |
| roi_summary_raw_roi0 | border_median_nonneg | 2415 | 518 | 7673 | -0.247231 | 0.0484551 | 0.0212364 | 2095.62 | 2142.2 | 0 |
| roi_summary_signed | border_p1 | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 2095.62 | 2142.2 | 0 |
| roi_summary_signed | border_p1_nonneg | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 2095.62 | 2142.2 | 0 |
| roi_summary_signed | border_median_nonneg | 2415 | 518 | 7673 | -0.247231 | 0.0484551 | 0.0212364 | 2095.62 | 2142.2 | 0 |
| roi_summary_raw_pix0 | border_p1 | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 2095.62 | 2142.2 | 0 |
| roi_summary_raw_pix0 | border_p1_nonneg | 0 | 518 | 7673 | 0.0675094 | 0.04398 | 0.0113525 | 2095.62 | 2142.2 | 0 |
| roi_summary_raw_pix0 | border_median_nonneg | 2415 | 518 | 7673 | -0.247231 | 0.0484551 | 0.0212364 | 2095.62 | 2142.2 | 0 |

### neurofinder.02.01__0_400__f6

| stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | F0 | peak_height | neg_frac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| degraded_roi_traces_signed | border_p1 |  |  |  |  |  |  | 40.1954 | 1141.4 | 0 |
| degraded_roi_traces_signed | border_p1_nonneg |  |  |  |  |  |  | 40.1954 | 1141.4 | 0 |
| degraded_roi_traces_signed | border_median_nonneg |  |  |  |  |  |  | 40.1954 | 1141.4 | 0 |
| obs_norm_fit_metadata | border_p1 | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 3296.02 | 0 |
| obs_norm_fit_metadata | border_p1_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 3296.02 | 0 |
| obs_norm_fit_metadata | border_median_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 3296.02 | 0 |
| roi_summary_raw_roi0 | border_p1 | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_raw_roi0 | border_p1_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_raw_roi0 | border_median_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_signed | border_p1 | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_signed | border_p1_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_signed | border_median_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_raw_pix0 | border_p1 | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_raw_pix0 | border_p1_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |
| roi_summary_raw_pix0 | border_median_nonneg | 0 | 0 | 3296.02 | 0 | 1.15666 | 0 | 0 | 724.098 | 0 |

### neurofinder.00.08__0_600__f6

| stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | F0 | peak_height | neg_frac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| degraded_roi_traces_signed | border_p1 |  |  |  |  |  |  | 29.413 | 764.365 | 0 |
| degraded_roi_traces_signed | border_p1_nonneg |  |  |  |  |  |  | 29.413 | 764.365 | 0 |
| degraded_roi_traces_signed | border_median_nonneg |  |  |  |  |  |  | 29.413 | 764.365 | 0 |
| obs_norm_fit_metadata | border_p1 | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 0 | 3058.95 | 0 |
| obs_norm_fit_metadata | border_p1_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 0 | 3058.95 | 0 |
| obs_norm_fit_metadata | border_median_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 0 | 3058.95 | 0 |
| roi_summary_raw_roi0 | border_p1 | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_raw_roi0 | border_p1_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_raw_roi0 | border_median_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_signed | border_p1 | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_signed | border_p1_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_signed | border_median_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_raw_pix0 | border_p1 | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_raw_pix0 | border_p1_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |
| roi_summary_raw_pix0 | border_median_nonneg | 0 | 0 | 3058.95 | 0 | 0.302902 | 0 | 2.81153 | 450.745 | 0 |

## 3b. 11 real Neurofinder movies: border dark-pedestal estimators (1x / 6x)

Protocol: window `[0, min(1600, T))`, deterministic PSIS ky=4 observation mask, `black_border=16`,
6x simulated with each movie's own noise parameters and `seed=20261209`.
`border_P1` is the raw (possibly negative) P1 of observed border pixels; `border_median` is
`max(0, median)` (the value used by the diagnostic mode).

| movie | factor | border_P1 | border_median | dark_b0 (border_p1, legacy) | dark_b0 (border_p1_nonneg, R6) | dark_b0 (border_median_nonneg, diag) | dark_offset_norm (R6) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neurofinder.00.00 | 1× | 0 | 8 | 0 | 0 | 8 | 0.004954 |
| neurofinder.00.00 | 6× | -495.865 | 16.8093 | -495.865 | 0 | 16.8093 | -0.0736722 |
| neurofinder.00.01 | 1× | 0 | 9 | 0 | 0 | 9 | 0.00688468 |
| neurofinder.00.01 | 6× | -441.209 | 13.681 | -441.209 | 0 | 13.681 | -0.0680082 |
| neurofinder.00.04 | 1× | 0 | 9 | 0 | 0 | 9 | 0.0079096 |
| neurofinder.00.04 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.00.05 | 1× | 0 | 9 | 0 | 0 | 9 | 0.00657895 |
| neurofinder.00.05 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.00.08 | 1× | 0 | 9 | 0 | 0 | 9 | 0.00898204 |
| neurofinder.00.08 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.01.00 | 1× | 0 | 341 | 0 | 0 | 341 | 0.00269311 |
| neurofinder.01.00 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.01.01 | 1× | 11 | 187 | 11 | 11 | 187 | 0.00133156 |
| neurofinder.01.01 | 6× | 4 | 4 | 4 | 4 | 4 | 0 |
| neurofinder.02.00 | 1× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.02.00 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.02.01 | 1× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.02.01 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |
| neurofinder.03.00 | 1× | 0 | 2375 | 0 | 0 | 2375 | 0.0643191 |
| neurofinder.03.00 | 6× | -8098.03 | 1730.1 | -8098.03 | 0 | 1730.1 | -0.113942 |
| neurofinder.04.00 | 1× | 0 | 3 | 0 | 0 | 3 | 0.0304507 |
| neurofinder.04.00 | 6× | 0 | 0 | 0 | 0 | 0 | 0 |

**Reading of the 11-movie table**
- `border_p1_nonneg` (R6 locked) returns an exact `0.0` dark floor on the dark/clean borders and on the
  strong-read-noise 6x frames, while keeping the legacy `border_p1` value wherever the border P1 is positive.
- `border_median_nonneg` over-subtracts on movies whose outer border contains bright tissue
  (e.g. `03.00` 1x ~2375 ADU, `01.00` 1x ~341 ADU) and on strong-noise frames where the median of a
  zero-mean read-noise border is positive (e.g. `03.00` 6x ~1730 ADU).
- Legacy `border_p1` collapses negative under strong read noise (`03.00` 6x `-8098 ADU`), which was the root
  cause of the corrupted `dark_offset_norm` / blind `read_var=0` in the R5 6x cache; `border_p1_nonneg` fixes it.

## 4. Frozen raw-ADU reference catalog manifest

| movie | role | frames | ROIs | z | min_dist (frames / s) | tol (frames / s) | f0_floor | n_events | catalog_sha256 (12) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| neurofinder.02.01 | test | [0,1600) | 178 | 3 | 3 / 0.375 s | 2 / 0.250 s | 3.974 | 3424 | `ab5fdfe5d32c` |
| neurofinder.01.00 | test | [0,1600) | 345 | 3 | 3 / 0.400 s | 2 / 0.267 s | 67.59 | 4563 | `73c07eb66b0d` |
| neurofinder.01.01 | test | [0,1600) | 350 | 3 | 3 / 0.400 s | 2 / 0.267 s | 22.01 | 7639 | `ef4ad8252734` |
| neurofinder.03.00 | test | [0,1600) | 621 | 3 | 3 / 0.400 s | 2 / 0.267 s | 91.5 | 8340 | `79a2368d0c34` |
| neurofinder.04.00 | test | [0,1600) | 235 | 3 | 2 / 0.296 s | 2 / 0.296 s | 9.242 | 3434 | `f11d4001256d` |
| neurofinder.00.08 | dev | [0,1600) | 460 | 3 | 2 / 0.286 s | 2 / 0.286 s | 3.112 | 5151 | `18f679cecca8` |

## 5. R5 prediction cache re-scoring bridge (`r5_to_r6_rescore.csv`)

The SAME cached R5 prediction arrays (`r5_pred_cache_20261225/ky4/`) were re-scored under:
1. `r5_stored_b0` + legacy `raw_pix0` physical transform (R5 convention, subtracts the cached `norm_dark_b0`,
   per-pixel clamp) -> legacy reference;
2. `r6_identity_adu` + `raw_roi0` (R6 primary: `scale*mu+offset`, no `dark_b0`, ROI-mean-then-clamp);
3. the same identity-ADU cache under sensitivity modes `signed` and `raw_pix0`.

**Bridge classes**:
- `r5_stored_vs_r6_identity_same_mu_clean_read_var_0`: 4 movies (`02.01`, `01.00`, `01.01`, `04.00`) whose R5
  cache is not contaminated (`norm_dark_b0` is 0 or small), so re-scoring recovers the R6 domain without re-inference;
- `03.00_6x_contaminated_b0_minus8098_reinfer_required`: `03.00` 6x cache was produced with
  `dark_b0 = -8098.03 ADU` corrupting `dark_offset_norm` and blind `read_var=0`, so R6 must RE-INFER after the
  `dark_b0_mode='border_p1_nonneg'` (R6 locked) fix.

### 5.1 6x summary per movie and arm (R5 stored raw_pix0 vs R6 raw_roi0 on the same cached `mu`)

| movie | f | arm | R5 F1 (stored raw_pix0) | R6 F1 (raw_roi0) | R5 all-ref ADU med | R6 all-ref ADU med | R6 ADU rel med % | R6 ΔF/F rel med % | R6 null F1 p95 | class |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| neurofinder.02.01 | 6× | r5_t0_corrected | 0.343865 | 0.343918 | -52.9815 | -52.9815 | -86.1273 | -84.3195 | 0.0931124 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.02.01 | 6× | r5_t1_control | 0.333625 | 0.328502 | -52.7186 | -52.9969 | -88.5931 | -83.141 | 0.106617 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.02.01 | 6× | r5_t2_full | 0.318706 | 0.316688 | -53.0511 | -53.0642 | -79.6102 | -57.4436 | 0.124968 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.02.01 | 6× | I0_linear_psis | 0.199053 | 0.199053 | -40.7012 | -40.7012 | -49.9574 | 211.656 | 0.11958 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.02.01 | 6× | I0_psis_st | 0.26503 | 0.26503 | -39.3725 | -39.3725 | -49.6742 | -0.616403 | 0.117606 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.02.01 | 6× | I0_gauss_psis | 0.30591 | 0.30591 | -40.1195 | -40.1195 | -51.1558 | -15.6465 | 0.107476 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.02.01 | 1× | r5_t0_corrected | 0.502777 | 0.501533 | -37.1852 | -37.1422 | -56.6941 | -42.997 | 0.105532 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.02.01 | 1× | r5_t1_control | 0.444862 | 0.443568 | -43.7445 | -43.7682 | -69.7453 | -66.6704 | 0.0950257 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.02.01 | 1× | r5_t2_full | 0.498761 | 0.496475 | -37.8425 | -37.8242 | -56.7487 | -47.5577 | 0.0939913 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.02.01 | 1× | I0_linear_psis | 0.518045 | 0.518045 | -10.5469 | -10.5469 | -14.895 | -6.19564 | 0.121524 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.02.01 | 1× | I0_psis_st | 0.535569 | 0.535569 | -25.6136 | -25.6136 | -36.4858 | -35.5783 | 0.105453 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.02.01 | 1× | I0_gauss_psis | 0.493455 | 0.493455 | -33.7962 | -33.7962 | -47.1966 | -47.2815 | 0.0894746 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.00 | 6× | r5_t0_corrected | 0.347781 | 0.347781 | -371.154 | -371.154 | -74.397 | -69.7074 | 0.122324 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.00 | 6× | r5_t1_control | 0.377355 | 0.376666 | -392.628 | -393.126 | -79.15 | -76.766 | 0.14521 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.00 | 6× | r5_t2_full | 0.371612 | 0.371543 | -365.465 | -365.042 | -69.2954 | -60.9771 | 0.135462 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.00 | 6× | I0_linear_psis | 0.280744 | 0.280744 | -60.5404 | -60.5404 | -11.6569 | 27.0332 | 0.108291 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.00 | 6× | I0_psis_st | 0.320795 | 0.320795 | -188.06 | -188.06 | -33.5723 | -22.2637 | 0.116803 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.00 | 6× | I0_gauss_psis | 0.326236 | 0.326236 | -225.622 | -225.622 | -41.6234 | -34.2802 | 0.111887 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.00 | 1× | r5_t0_corrected | 0.498214 | 0.498214 | -274.891 | -274.891 | -51.9528 | -46.7868 | 0.132055 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.00 | 1× | r5_t1_control | 0.462292 | 0.462292 | -340.353 | -340.353 | -69.0041 | -69.5691 | 0.137977 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.00 | 1× | r5_t2_full | 0.500104 | 0.500104 | -298.312 | -298.312 | -58.4375 | -56.2328 | 0.145138 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.00 | 1× | I0_linear_psis | 0.505583 | 0.505583 | -31.8522 | -31.8522 | -5.99065 | 1.00308 | 0.140258 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.00 | 1× | I0_psis_st | 0.515526 | 0.515526 | -175.23 | -175.23 | -31.4122 | -30.7244 | 0.135519 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.00 | 1× | I0_gauss_psis | 0.467471 | 0.467471 | -228.062 | -228.062 | -42.8024 | -42.5162 | 0.120445 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.01 | 6× | r5_t0_corrected | 0.441351 | 0.440644 | -64.6534 | -64.6233 | -64.4184 | -54.6902 | 0.186115 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.01 | 6× | r5_t1_control | 0.406715 | 0.405698 | -77.2052 | -77.2391 | -79.5368 | -76.4909 | 0.178321 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.01 | 6× | r5_t2_full | 0.438113 | 0.432817 | -65.7239 | -65.7919 | -64.464 | -52.1046 | 0.188204 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.01 | 6× | I0_linear_psis | 0.406188 | 0.406188 | -14.512 | -14.512 | -13.5874 | 4.79003 | 0.17646 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.01 | 6× | I0_psis_st | 0.428861 | 0.428861 | -44.5208 | -44.5208 | -39.1637 | -33.1957 | 0.176836 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.01 | 6× | I0_gauss_psis | 0.41176 | 0.41176 | -55.584 | -55.584 | -49.4917 | -45.8713 | 0.163988 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.01.01 | 1× | r5_t0_corrected | 0.511839 | 0.511801 | -55.8382 | -55.8382 | -53.4981 | -51.7128 | 0.169608 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.01 | 1× | r5_t1_control | 0.431991 | 0.430236 | -72.0591 | -72.2099 | -73.0917 | -71.8741 | 0.15152 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.01 | 1× | r5_t2_full | 0.506992 | 0.503559 | -58.8419 | -58.8166 | -56.2604 | -49.1021 | 0.175638 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.01 | 1× | I0_linear_psis | 0.558487 | 0.558299 | -10.1122 | -10.1122 | -9.02308 | -4.341 | 0.207059 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.01 | 1× | I0_psis_st | 0.541057 | 0.540886 | -39.7277 | -39.7249 | -37.0172 | -36.3654 | 0.177759 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.01.01 | 1× | I0_gauss_psis | 0.488857 | 0.488857 | -50.9145 | -50.9145 | -47.1423 | -46.9013 | 0.155281 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.03.00 | 6× | r5_t0_corrected | 0.242804 | 0.242824 | -616.214 | -616.214 | -83.3532 | -86.8809 | 0.042856 | 03.00_6x_contaminated_b0_minus8098_reinfer_required |
| neurofinder.03.00 | 6× | r5_t1_control | 0.197904 | 0.197888 | -566.678 | -566.678 | -73.3887 | -73.9623 | 0.0371779 | 03.00_6x_contaminated_b0_minus8098_reinfer_required |
| neurofinder.03.00 | 6× | r5_t2_full | 0.210153 | 0.210074 | -447.345 | -447.349 | -55.8788 | -28.6752 | 0.0516653 | 03.00_6x_contaminated_b0_minus8098_reinfer_required |
| neurofinder.03.00 | 6× | I0_linear_psis | 0.188475 | 0.189077 | -76.6081 | -78.5754 | -9.0547 | 23.4097 | 0.0458593 | 03.00_6x_contaminated_b0_minus8098_reinfer_required |
| neurofinder.03.00 | 6× | I0_psis_st | 0.210706 | 0.209847 | -301.274 | -302.391 | -35.7031 | -25.1537 | 0.0434783 | 03.00_6x_contaminated_b0_minus8098_reinfer_required |
| neurofinder.03.00 | 6× | I0_gauss_psis | 0.20582 | 0.20582 | -356.442 | -356.442 | -43.7569 | -38.4112 | 0.0399593 | 03.00_6x_contaminated_b0_minus8098_reinfer_required |
| neurofinder.03.00 | 1× | r5_t0_corrected | 0.444413 | 0.444413 | -478.07 | -478.07 | -63.6025 | -64.1005 | 0.0545391 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.03.00 | 1× | r5_t1_control | 0.458734 | 0.458625 | -403.435 | -403.435 | -52.2294 | -54.8818 | 0.0595718 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.03.00 | 1× | r5_t2_full | 0.452355 | 0.452355 | -486.705 | -486.705 | -65.1862 | -66.8629 | 0.05924 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.03.00 | 1× | I0_linear_psis | 0.461103 | 0.461103 | -51.4294 | -51.429 | -5.74809 | -4.28176 | 0.0639072 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.03.00 | 1× | I0_psis_st | 0.465387 | 0.465387 | -281.65 | -281.649 | -35.1073 | -35.8664 | 0.059307 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.03.00 | 1× | I0_gauss_psis | 0.45073 | 0.45073 | -338.294 | -338.294 | -43.6037 | -46.6303 | 0.0561884 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.04.00 | 6× | r5_t0_corrected | 0.462042 | 0.461473 | -27.5321 | -27.4292 | -46.0989 | -37.5801 | 0.0530822 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.04.00 | 6× | r5_t1_control | 0.421798 | 0.421867 | -35.8038 | -35.8513 | -61.9871 | -58.535 | 0.0465997 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.04.00 | 6× | r5_t2_full | 0.416828 | 0.416885 | -31.2772 | -31.2772 | -53.0515 | -47.6569 | 0.0521451 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.04.00 | 6× | I0_linear_psis | 0.383679 | 0.383679 | -5.41929 | -5.41929 | -8.32264 | 2.00717 | 0.0532503 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.04.00 | 6× | I0_psis_st | 0.433665 | 0.433665 | -14.858 | -14.858 | -22.8721 | -19.0004 | 0.0489671 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.04.00 | 6× | I0_gauss_psis | 0.450923 | 0.450923 | -17.2131 | -17.2131 | -26.1398 | -23.6052 | 0.0445058 | r5_stored_vs_r6_identity_same_mu_clean_read_var_0 |
| neurofinder.04.00 | 1× | r5_t0_corrected | 0.636321 | 0.636321 | -23.7114 | -23.7114 | -41.8759 | -42.2266 | 0.0518192 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.04.00 | 1× | r5_t1_control | 0.55344 | 0.553191 | -30.5337 | -30.5337 | -53.8115 | -51.8954 | 0.0434111 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.04.00 | 1× | r5_t2_full | 0.598736 | 0.598736 | -28.8148 | -28.8148 | -50.2852 | -46.6921 | 0.0473934 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.04.00 | 1× | I0_linear_psis | 0.566285 | 0.566285 | -5.36722 | -5.36722 | -8.66055 | -7.19278 | 0.0561913 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.04.00 | 1× | I0_psis_st | 0.626358 | 0.626358 | -14.472 | -14.472 | -23.6284 | -23.6569 | 0.0523496 | r5_stored_vs_r6_identity_same_mu_1x |
| neurofinder.04.00 | 1× | I0_gauss_psis | 0.644493 | 0.644493 | -17.1578 | -17.1578 | -27.9936 | -28.6028 | 0.0498078 | r5_stored_vs_r6_identity_same_mu_1x |

