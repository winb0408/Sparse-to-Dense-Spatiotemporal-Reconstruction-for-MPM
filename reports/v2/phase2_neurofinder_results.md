# Phase 2 Neurofinder Wave 1

> **历史 / 已被 R4-02 取代（HISTORICAL, superseded by R4）**：本文件为 2026-12-17/18 Phase 2 Wave 1 口径（含 R4-01 审计确认的 P0-1/P0-2/P0-3/P0-4 与 P1-1/P1-2/P1-3 缺陷（观测-参考输入耦合、归一化域校准口径、低光方差头 NLL 异常等））。仅作历史探索记录，**不得作为 R4 论文证据引用**；严格输入口径结论见 `reports/v2/r4_20261223/r4_02_reeval.md` 与 `r4_final_report.md`。


Complete Wave 1 evaluation (16/16 runs, full-length movies).
Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.
Dense Ref is the exact clean reference, not an implemented SPARC reconstruction.
ROI PICP and selective MSE/AURC use the same normalized-trace ΔF/F and validation-fitted interval convention as the preview.
Test frame counts: {'neurofinder.02.01': 8000, 'neurofinder.01.00': 2250, 'neurofinder.01.01': 1825, 'neurofinder.03.00': 2250, 'neurofinder.04.00': 3000}. Non-finite prediction rows: 0 (see JSON).
6× No-DC: validation loss/PSNR/NLL were non-finite at update 4000; best checkpoint selected at update 400.
6× PG-DC: final validation NLL ≈25,695; best checkpoint selected by functional score at update 800, not by NLL.

| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `I0_static` | done | 5 | 0.7802 | 0.5408 | 0.1100 | 0.827 | 5.978 | NA |
| `I0_psis_st` | done | 5 | 0.8301 | 0.5423 | 0.0357 | 0.792 | 9.007 | NA |
| `I0_gauss_static` | done | 5 | 0.8155 | 0.5097 | 0.0388 | 1.179 | 8.819 | NA |
| `I0_gauss_psis` | done | 5 | 0.8183 | 0.5129 | 0.0372 | 1.245 | 9.022 | NA |
| `Dense Ref` | done | 5 | 1.0000 | 1.0000 | 0.0000 | 0.717 | 146612659.970 | NA |
| `iris_static_ky4` | done | 5 | 0.7995 | 0.5150 | 0.0795 | 0.901 | 5.602 | 0.8264 |
| `unet3d_l1_static_ky4` | done | 5 | 0.8459 | 0.5073 | 0.0712 | 0.781 | 7.546 | 0.8508 |
| `unet3d_l1_psis_ky4` | done | 5 | 0.8431 | 0.4885 | 0.0733 | 0.818 | 7.296 | 0.8455 |
| `ad_recon_func_static_ky4` | done | 5 | 0.8396 | 0.5445 | 0.0860 | 0.803 | 8.297 | 0.8596 |
| `ad_recon_func_psis_ky4` | done | 5 | 0.8436 | 0.5414 | 0.0798 | 0.738 | 8.476 | 0.8710 |
| `no_funcloss` | done | 5 | 0.8469 | 0.4882 | 0.0826 | 0.739 | 8.215 | 0.8352 |
| `no_anat_gate` | done | 5 | 0.8437 | 0.5416 | 0.0886 | 0.753 | 8.215 | 0.8520 |
| `no_anchor` | done | 5 | 0.8387 | 0.5461 | 0.0960 | 0.763 | 7.849 | 0.8807 |
| `hard_dc` | done | 5 | 0.8427 | 0.5377 | 0.0915 | 0.714 | 8.235 | 0.8717 |
| `no_dc` | done | 5 | 0.8433 | 0.5364 | 0.0893 | 0.713 | 8.492 | 0.8818 |
| `lp6x_unet3d_l1_psis` | done | 5 | 0.6991 | 0.3374 | 0.1879 | 1.039 | 6.786 | 0.8797 |
| `lp6x_ad_recon_pg_dc` | done | 5 | 0.8044 | 0.4681 | 0.2267 | 0.643 | 6.415 | 0.8730 |
| `lp6x_ad_recon_hard_dc` | done | 5 | 0.8066 | 0.4438 | 0.1991 | 0.498 | 7.594 | 0.9083 |
| `lp6x_ad_recon_no_dc` | done | 5 | 0.7814 | 0.3821 | 0.2983 | 1.003 | 6.652 | 0.8665 |
