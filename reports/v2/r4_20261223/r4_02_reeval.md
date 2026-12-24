# R4-02 固定权重严格输入最小复评（ky=4, 1×/6×）

- 新行数：105；来源：/ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223/r4_02_eval_A.json, /ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223/r4_02_eval_B.json, /ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223/r4_02_eval_C.json, /ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223/r4_02_eval_D.json, /ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223/r4_02_eval_no_funcloss.json
- 输入管线：R4-01 严格 obs-only norm/noise 估计（盲估路径，每 arm 独立归一化参考）；旧结果为含 P0/P1 缺陷的历史口径。
- 评分目标域：物理正荧光 ΔF/F（物理逆变换 + 非负截断 + P20 F0 + F0 下限）。

## 1× 主表（5 部测试录像等权平均）

| Arm | n | r ↑ | Event F1 ↑ | nRMSE ↓ | Δr_near ↓ | Peak err ↓ | PICP@90 | halfW med | FP/min/cell ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_self_check` | 5 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | nan | nan | 0.0000 |
| `I0_gauss_psis` | 5 | 0.8198 | 0.5090 | 0.5614 | 0.0388 | 0.2713 | nan | nan | 0.9926 |
| `I0_psis_st` | 5 | 0.8324 | 0.5366 | 0.5657 | 0.0374 | 0.2597 | nan | nan | 1.5382 |
| `I0_static` | 5 | 0.7860 | 0.5303 | 0.8439 | 0.1139 | 0.6452 | nan | nan | 2.6545 |
| `ad_recon_func_psis_ky4_s0` | 5 | 0.8442 | 0.5280 | 0.6042 | 0.0850 | 0.4075 | 0.8596 | 0.2428 | 1.5079 |
| `ad_recon_func_psis_ky4_s0_last` | 5 | 0.8463 | 0.5364 | 0.6295 | 0.0828 | 0.3944 | 0.8284 | 0.2396 | 1.5553 |
| `lp6x_ad_recon_hard_dc` | 5 | 0.8085 | 0.4251 | 0.6194 | 0.1923 | 0.4538 | 0.9136 | 0.2908 | 1.0492 |
| `lp6x_ad_recon_pg_dc` | 5 | 0.8180 | 0.4742 | 0.7015 | 0.1967 | 0.5582 | 0.8796 | 0.3037 | 1.1794 |
| `lp6x_unet3d_l1_psis` | 5 | 0.6964 | 0.3254 | 0.7037 | 0.1829 | 0.6090 | 0.8776 | 0.3363 | 0.8870 |
| `no_funcloss` | 5 | 0.8462 | 0.4796 | 0.6479 | 0.0835 | 0.4107 | 0.8230 | 0.2372 | 0.9589 |
| `unet3d_l1_psis_ky4` | 5 | 0.8428 | 0.4788 | 0.8629 | 0.0731 | 0.5277 | 0.8260 | 0.3254 | 1.1169 |

## 6× 主表（同权重复用于 6× 退化观测）

| Arm | n | r ↑ | Event F1 ↑ | nRMSE ↓ | Δr_near ↓ | Peak err ↓ | PICP@90 | halfW med | FP/min/cell ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_self_check` | 5 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | nan | nan | 0.0000 |
| `I0_gauss_psis` | 5 | 0.5539 | 0.3400 | 1.7683 | 0.1967 | 2.0969 | nan | nan | 2.6257 |
| `I0_psis_st` | 5 | 0.5333 | 0.3310 | 2.1976 | 0.2342 | 3.3906 | nan | nan | 4.8925 |
| `I0_static` | 5 | 0.4308 | 0.2938 | 324456.7741 | 0.3087 | 458436.7243 | nan | nan | 7.3847 |
| `ad_recon_func_psis_ky4_s0` | 5 | 0.5568 | 0.3288 | 11.3084 | 0.1772 | 45.7339 | 0.9060 | 8.0158 | 9.4827 |
| `ad_recon_func_psis_ky4_s0_last` | 5 | 0.5310 | 0.3204 | 5.9407 | 0.2119 | 13.8358 | 0.8869 | 3.8013 | 10.4814 |
| `lp6x_ad_recon_hard_dc` | 5 | 0.6419 | 0.3433 | 1.1501 | 0.1424 | 0.9617 | 0.8768 | 0.4587 | 4.3641 |
| `lp6x_ad_recon_pg_dc` | 5 | 0.5981 | 0.3556 | 1.2483 | 0.1547 | 1.6754 | 0.8680 | 0.6242 | 3.6241 |
| `lp6x_unet3d_l1_psis` | 5 | 0.6098 | 0.3020 | 0.9678 | 0.1859 | 0.5388 | 0.6811 | 0.2593 | 3.3581 |
| `unet3d_l1_psis_ky4` | 5 | 0.5114 | 0.3009 | 24.7151 | 0.2367 | 41.9766 | 0.8216 | 21.3932 | 10.2863 |

## 同精确率下召回（验证集冻结阈值）

| Factor | Arm | z_thresh(val) | val_prec | test_prec | test_recall | test_F1 | z3_F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1× | `unet3d_l1_psis_ky4` | 1.50 | 0.503 | 0.616 | 0.474 | 0.536 | 0.458 |
| 1× | `lp6x_unet3d_l1_psis` | 1.50 | 0.487 | 0.682 | 0.172 | 0.275 | 0.300 |
| 1× | `unet3d_l1_psis_ky4` | 1.50 | 0.503 | 0.641 | 0.386 | 0.482 | 0.422 |
| 1× | `lp6x_unet3d_l1_psis` | 1.50 | 0.487 | 0.674 | 0.161 | 0.260 | 0.310 |
| 1× | `unet3d_l1_psis_ky4` | 1.50 | 0.503 | 0.655 | 0.415 | 0.508 | 0.425 |
| 1× | `lp6x_unet3d_l1_psis` | 1.50 | 0.487 | 0.572 | 0.292 | 0.386 | 0.351 |
| 1× | `unet3d_l1_psis_ky4` | 1.50 | 0.503 | 0.559 | 0.415 | 0.476 | 0.443 |
| 1× | `lp6x_unet3d_l1_psis` | 1.50 | 0.487 | 0.452 | 0.280 | 0.346 | 0.258 |
| 1× | `unet3d_l1_psis_ky4` | 1.50 | 0.503 | 0.739 | 0.452 | 0.561 | 0.626 |
| 1× | `lp6x_unet3d_l1_psis` | 1.50 | 0.487 | 0.636 | 0.280 | 0.389 | 0.413 |
| 6× | `unet3d_l1_psis_ky4` | 1.50 | 0.306 | 0.262 | 0.592 | 0.364 | 0.157 |
| 6× | `lp6x_unet3d_l1_psis` | 1.50 | 0.303 | 0.411 | 0.528 | 0.462 | 0.280 |
| 6× | `unet3d_l1_psis_ky4` | 1.50 | 0.306 | 0.295 | 0.522 | 0.377 | 0.229 |
| 6× | `lp6x_unet3d_l1_psis` | 1.50 | 0.303 | 0.430 | 0.354 | 0.388 | 0.300 |
| 6× | `unet3d_l1_psis_ky4` | 1.50 | 0.306 | 0.382 | 0.538 | 0.447 | 0.384 |
| 6× | `lp6x_unet3d_l1_psis` | 1.50 | 0.303 | 0.515 | 0.301 | 0.380 | 0.332 |
| 6× | `unet3d_l1_psis_ky4` | 1.50 | 0.306 | 0.376 | 0.283 | 0.323 | 0.198 |
| 6× | `lp6x_unet3d_l1_psis` | 1.50 | 0.303 | 0.371 | 0.229 | 0.283 | 0.153 |
| 6× | `unet3d_l1_psis_ky4` | 1.50 | 0.306 | 0.478 | 0.450 | 0.464 | 0.450 |
| 6× | `lp6x_unet3d_l1_psis` | 1.50 | 0.303 | 0.575 | 0.269 | 0.366 | 0.362 |
| 1× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.494 | 0.629 | 0.541 | 0.582 | 0.501 |
| 1× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.477 | 0.657 | 0.387 | 0.487 | 0.415 |
| 1× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.494 | 0.583 | 0.501 | 0.539 | 0.481 |
| 1× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.477 | 0.600 | 0.458 | 0.519 | 0.457 |
| 1× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.494 | 0.617 | 0.534 | 0.573 | 0.502 |
| 1× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.477 | 0.611 | 0.480 | 0.538 | 0.463 |
| 1× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.494 | 0.554 | 0.440 | 0.490 | 0.455 |
| 1× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.477 | 0.585 | 0.328 | 0.421 | 0.416 |
| 1× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.494 | 0.702 | 0.539 | 0.610 | 0.638 |
| 1× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.477 | 0.698 | 0.493 | 0.578 | 0.603 |
| 6× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.312 | 0.272 | 0.601 | 0.374 | 0.169 |
| 6× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.318 | 0.364 | 0.562 | 0.442 | 0.273 |
| 6× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.312 | 0.331 | 0.524 | 0.406 | 0.276 |
| 6× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.318 | 0.364 | 0.466 | 0.409 | 0.322 |
| 6× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.312 | 0.423 | 0.548 | 0.477 | 0.418 |
| 6× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.318 | 0.451 | 0.476 | 0.463 | 0.406 |
| 6× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.312 | 0.361 | 0.359 | 0.360 | 0.224 |
| 6× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.318 | 0.357 | 0.311 | 0.332 | 0.211 |
| 6× | `ad_recon_func_psis_ky4_s0` | 1.50 | 0.312 | 0.452 | 0.523 | 0.485 | 0.461 |
| 6× | `lp6x_ad_recon_pg_dc` | 1.50 | 0.318 | 0.495 | 0.484 | 0.489 | 0.462 |
| 1× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.494 | 0.633 | 0.514 | 0.567 | 0.492 |
| 1× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.490 | 0.650 | 0.379 | 0.479 | 0.412 |
| 1× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.494 | 0.585 | 0.511 | 0.545 | 0.488 |
| 1× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.490 | 0.662 | 0.303 | 0.416 | 0.366 |
| 1× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.494 | 0.620 | 0.543 | 0.579 | 0.512 |
| 1× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.490 | 0.604 | 0.436 | 0.507 | 0.413 |
| 1× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.494 | 0.554 | 0.434 | 0.486 | 0.459 |
| 1× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.490 | 0.574 | 0.286 | 0.382 | 0.379 |
| 1× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.494 | 0.707 | 0.555 | 0.622 | 0.662 |
| 1× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.490 | 0.694 | 0.424 | 0.526 | 0.545 |
| 6× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.309 | 0.265 | 0.575 | 0.363 | 0.156 |
| 6× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.318 | 0.349 | 0.553 | 0.428 | 0.234 |
| 6× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.309 | 0.299 | 0.524 | 0.381 | 0.229 |
| 6× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.318 | 0.399 | 0.460 | 0.427 | 0.319 |
| 6× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.309 | 0.412 | 0.552 | 0.471 | 0.415 |
| 6× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.318 | 0.462 | 0.489 | 0.475 | 0.405 |
| 6× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.309 | 0.364 | 0.354 | 0.359 | 0.226 |
| 6× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.318 | 0.386 | 0.272 | 0.320 | 0.221 |
| 6× | `ad_recon_func_psis_ky4_s0_last` | 1.50 | 0.309 | 0.459 | 0.525 | 0.490 | 0.487 |
| 6× | `lp6x_ad_recon_hard_dc` | 1.50 | 0.318 | 0.503 | 0.462 | 0.482 | 0.439 |
| 1× | `no_funcloss` | 1.50 | 0.507 | 0.652 | 0.432 | 0.520 | 0.461 |
| 1× | `no_funcloss` | 1.50 | 0.507 | 0.632 | 0.418 | 0.503 | 0.437 |
| 1× | `no_funcloss` | 1.50 | 0.507 | 0.658 | 0.447 | 0.532 | 0.448 |
| 1× | `no_funcloss` | 1.50 | 0.507 | 0.568 | 0.405 | 0.473 | 0.436 |
| 1× | `no_funcloss` | 1.50 | 0.507 | 0.749 | 0.464 | 0.573 | 0.610 |

## 新旧同臂差值（旧=全片、含 P0/P1 缺陷口径；新=[0,1600) 严格输入盲估口径；协议不同，仅作方向参考）

| Factor | Arm | Metric | Old | New | New−Old |
|---|---|---|---:|---:|---:|
| 1x | `Dense_self_check` | r | 1.0000 | 1.0000 | +0.0000 |
| 1x | `Dense_self_check` | event_f1 | 1.0000 | 1.0000 | +0.0000 |
| 1x | `Dense_self_check` | nrmse | 0.0000 | 0.0000 | +0.0000 |
| 1x | `Dense_self_check` | near_abs | 0.0000 | 0.0000 | +0.0000 |
| 1x | `Dense_self_check` | peak_rel_error | 0.0066 | 0.0000 | -0.0066 |
| 1x | `Dense_self_check` | peak_attenuation | -0.0066 | 0.0000 | +0.0066 |
| 1x | `Dense_self_check` | onset_abs_ms | 0.0000 | 0.0000 | +0.0000 |
| 1x | `Dense_self_check` | cnr_error | 146612659.9703 | 146647285.4714 | +34625.5010 |
| 1x | `Dense_self_check` | cnr_spatial_pool | 0.7174 | 0.6248 | -0.0926 |
| 1x | `I0_gauss_psis` | r | 0.8183 | 0.8198 | +0.0015 |
| 1x | `I0_gauss_psis` | event_f1 | 0.5129 | 0.5090 | -0.0039 |
| 1x | `I0_gauss_psis` | nrmse | 0.5644 | 0.5614 | -0.0031 |
| 1x | `I0_gauss_psis` | near_abs | 0.0372 | 0.0388 | +0.0016 |
| 1x | `I0_gauss_psis` | peak_rel_error | 0.3654 | 0.2713 | -0.0941 |
| 1x | `I0_gauss_psis` | peak_attenuation | 0.2936 | 0.1268 | -0.1668 |
| 1x | `I0_gauss_psis` | onset_abs_ms | 154.4353 | 153.9186 | -0.5167 |
| 1x | `I0_gauss_psis` | cnr_error | 9.0215 | 8.5238 | -0.4978 |
| 1x | `I0_gauss_psis` | cnr_spatial_pool | 1.2449 | 1.0764 | -0.1685 |
| 1x | `I0_psis_st` | r | 0.8301 | 0.8324 | +0.0023 |
| 1x | `I0_psis_st` | event_f1 | 0.5423 | 0.5366 | -0.0056 |
| 1x | `I0_psis_st` | nrmse | 0.5707 | 0.5657 | -0.0050 |
| 1x | `I0_psis_st` | near_abs | 0.0357 | 0.0374 | +0.0017 |
| 1x | `I0_psis_st` | peak_rel_error | 0.2949 | 0.2597 | -0.0353 |
| 1x | `I0_psis_st` | peak_attenuation | 0.1203 | -0.0137 | -0.1340 |
| 1x | `I0_psis_st` | onset_abs_ms | 159.0142 | 157.8616 | -1.1526 |
| 1x | `I0_psis_st` | cnr_error | 9.0075 | 8.5199 | -0.4876 |
| 1x | `I0_psis_st` | cnr_spatial_pool | 0.7924 | 0.6794 | -0.1130 |
| 1x | `I0_static` | r | 0.7802 | 0.7860 | +0.0059 |
| 1x | `I0_static` | event_f1 | 0.5408 | 0.5303 | -0.0105 |
| 1x | `I0_static` | nrmse | 0.8617 | 0.8439 | -0.0179 |
| 1x | `I0_static` | near_abs | 0.1100 | 0.1139 | +0.0039 |
| 1x | `I0_static` | peak_rel_error | 0.5580 | 0.6452 | +0.0873 |
| 1x | `I0_static` | peak_attenuation | -0.4794 | -0.6108 | -0.1314 |
| 1x | `I0_static` | onset_abs_ms | 153.4510 | 152.0910 | -1.3600 |
| 1x | `I0_static` | cnr_error | 5.9780 | 5.7422 | -0.2358 |
| 1x | `I0_static` | cnr_spatial_pool | 0.8269 | 0.6964 | -0.1306 |
| 1x | `lp6x_ad_recon_hard_dc` | r | 0.8066 | 0.8085 | +0.0019 |
| 1x | `lp6x_ad_recon_hard_dc` | event_f1 | 0.4438 | 0.4251 | -0.0187 |
| 1x | `lp6x_ad_recon_hard_dc` | nrmse | 0.6262 | 0.6194 | -0.0069 |
| 1x | `lp6x_ad_recon_hard_dc` | near_abs | 0.1991 | 0.1923 | -0.0069 |
| 1x | `lp6x_ad_recon_hard_dc` | peak_rel_error | 0.5714 | 0.4538 | -0.1177 |
| 1x | `lp6x_ad_recon_hard_dc` | peak_attenuation | 0.5491 | 0.3990 | -0.1501 |
| 1x | `lp6x_ad_recon_hard_dc` | onset_abs_ms | 181.8111 | 182.9211 | +1.1100 |
| 1x | `lp6x_ad_recon_hard_dc` | picp90 | 0.9083 | 0.9136 | +0.0052 |
| 1x | `lp6x_ad_recon_hard_dc` | cnr_error | 7.5939 | 7.3218 | -0.2721 |
| 1x | `lp6x_ad_recon_hard_dc` | cnr_spatial_pool | 0.4980 | 0.3616 | -0.1364 |
| 1x | `lp6x_ad_recon_pg_dc` | r | 0.8044 | 0.8180 | +0.0136 |
| 1x | `lp6x_ad_recon_pg_dc` | event_f1 | 0.4681 | 0.4742 | +0.0061 |
| 1x | `lp6x_ad_recon_pg_dc` | nrmse | 0.7334 | 0.7015 | -0.0319 |
| 1x | `lp6x_ad_recon_pg_dc` | near_abs | 0.2267 | 0.1967 | -0.0300 |
| 1x | `lp6x_ad_recon_pg_dc` | peak_rel_error | 0.6709 | 0.5582 | -0.1127 |
| 1x | `lp6x_ad_recon_pg_dc` | peak_attenuation | 0.6664 | 0.5404 | -0.1260 |
| 1x | `lp6x_ad_recon_pg_dc` | onset_abs_ms | 171.9278 | 166.0758 | -5.8520 |
| 1x | `lp6x_ad_recon_pg_dc` | picp90 | 0.8730 | 0.8796 | +0.0066 |
| 1x | `lp6x_ad_recon_pg_dc` | cnr_error | 6.4152 | 6.4072 | -0.0080 |
| 1x | `lp6x_ad_recon_pg_dc` | cnr_spatial_pool | 0.6425 | 0.5292 | -0.1134 |
| 1x | `lp6x_unet3d_l1_psis` | r | 0.6991 | 0.6964 | -0.0027 |
| 1x | `lp6x_unet3d_l1_psis` | event_f1 | 0.3374 | 0.3254 | -0.0120 |
| 1x | `lp6x_unet3d_l1_psis` | nrmse | 0.7053 | 0.7037 | -0.0016 |
| 1x | `lp6x_unet3d_l1_psis` | near_abs | 0.1879 | 0.1829 | -0.0050 |
| 1x | `lp6x_unet3d_l1_psis` | peak_rel_error | 0.6833 | 0.6090 | -0.0742 |
| 1x | `lp6x_unet3d_l1_psis` | peak_attenuation | 0.6761 | 0.5763 | -0.0998 |
| 1x | `lp6x_unet3d_l1_psis` | onset_abs_ms | 262.5257 | 260.9240 | -1.6017 |
| 1x | `lp6x_unet3d_l1_psis` | picp90 | 0.8797 | 0.8776 | -0.0021 |
| 1x | `lp6x_unet3d_l1_psis` | cnr_error | 6.7863 | 6.5257 | -0.2606 |
| 1x | `lp6x_unet3d_l1_psis` | cnr_spatial_pool | 1.0391 | 0.8352 | -0.2040 |
| 1x | `no_funcloss` | r | 0.8469 | 0.8462 | -0.0007 |
| 1x | `no_funcloss` | event_f1 | 0.4882 | 0.4796 | -0.0086 |
| 1x | `no_funcloss` | nrmse | 0.6316 | 0.6479 | +0.0162 |
| 1x | `no_funcloss` | near_abs | 0.0826 | 0.0835 | +0.0009 |
| 1x | `no_funcloss` | peak_rel_error | 0.4675 | 0.4107 | -0.0568 |
| 1x | `no_funcloss` | peak_attenuation | 0.3463 | 0.1795 | -0.1668 |
| 1x | `no_funcloss` | onset_abs_ms | 163.5401 | 164.8217 | +1.2816 |
| 1x | `no_funcloss` | picp90 | 0.8352 | 0.8230 | -0.0123 |
| 1x | `no_funcloss` | cnr_error | 8.2147 | 7.8045 | -0.4102 |
| 1x | `no_funcloss` | cnr_spatial_pool | 0.7391 | 0.6234 | -0.1157 |
| 1x | `unet3d_l1_psis_ky4` | r | 0.8431 | 0.8428 | -0.0002 |
| 1x | `unet3d_l1_psis_ky4` | event_f1 | 0.4885 | 0.4788 | -0.0098 |
| 1x | `unet3d_l1_psis_ky4` | nrmse | 0.8490 | 0.8629 | +0.0138 |
| 1x | `unet3d_l1_psis_ky4` | near_abs | 0.0733 | 0.0731 | -0.0003 |
| 1x | `unet3d_l1_psis_ky4` | peak_rel_error | 0.5130 | 0.5277 | +0.0148 |
| 1x | `unet3d_l1_psis_ky4` | peak_attenuation | 0.1059 | -0.1231 | -0.2289 |
| 1x | `unet3d_l1_psis_ky4` | onset_abs_ms | 170.0689 | 170.9706 | +0.9016 |
| 1x | `unet3d_l1_psis_ky4` | picp90 | 0.8455 | 0.8260 | -0.0195 |
| 1x | `unet3d_l1_psis_ky4` | cnr_error | 7.2957 | 6.9338 | -0.3619 |
| 1x | `unet3d_l1_psis_ky4` | cnr_spatial_pool | 0.8183 | 0.6976 | -0.1207 |
| 6x | `Dense_self_check` | r | 1.0000 | 1.0000 | +0.0000 |
| 6x | `Dense_self_check` | event_f1 | 1.0000 | 1.0000 | +0.0000 |
| 6x | `Dense_self_check` | nrmse | 0.0000 | 0.0000 | +0.0000 |
| 6x | `Dense_self_check` | near_abs | 0.0000 | 0.0000 | +0.0000 |
| 6x | `Dense_self_check` | peak_rel_error | 0.0066 | 0.0000 | -0.0066 |
| 6x | `Dense_self_check` | peak_attenuation | -0.0066 | 0.0000 | +0.0066 |
| 6x | `Dense_self_check` | onset_abs_ms | 0.0000 | 0.0000 | +0.0000 |
| 6x | `Dense_self_check` | cnr_error | 146612659.9703 | 129739433.2473 | -16873226.7230 |
| 6x | `Dense_self_check` | cnr_spatial_pool | 0.7174 | 0.6248 | -0.0926 |
| 6x | `I0_gauss_psis` | r | 0.5436 | 0.5539 | +0.0103 |
| 6x | `I0_gauss_psis` | event_f1 | 0.3465 | 0.3400 | -0.0064 |
| 6x | `I0_gauss_psis` | nrmse | 1.6115 | 1.7683 | +0.1569 |
| 6x | `I0_gauss_psis` | near_abs | 0.1859 | 0.1967 | +0.0108 |
| 6x | `I0_gauss_psis` | peak_rel_error | 1.3996 | 2.0969 | +0.6974 |
| 6x | `I0_gauss_psis` | peak_attenuation | -1.1528 | -2.0347 | -0.8819 |
| 6x | `I0_gauss_psis` | onset_abs_ms | 202.1121 | 207.1690 | +5.0569 |
| 6x | `I0_gauss_psis` | cnr_error | 3.4647 | 3.1154 | -0.3493 |
| 6x | `I0_gauss_psis` | cnr_spatial_pool | 0.6629 | 0.5593 | -0.1036 |
| 6x | `I0_psis_st` | r | 0.5261 | 0.5333 | +0.0071 |
| 6x | `I0_psis_st` | event_f1 | 0.3413 | 0.3310 | -0.0104 |
| 6x | `I0_psis_st` | nrmse | 2.0738 | 2.1976 | +0.1238 |
| 6x | `I0_psis_st` | near_abs | 0.2209 | 0.2342 | +0.0133 |
| 6x | `I0_psis_st` | peak_rel_error | 2.3297 | 3.3906 | +1.0609 |
| 6x | `I0_psis_st` | peak_attenuation | -2.1966 | -3.3619 | -1.1652 |
| 6x | `I0_psis_st` | onset_abs_ms | 212.7852 | 214.4185 | +1.6333 |
| 6x | `I0_psis_st` | cnr_error | 2.8878 | 2.6186 | -0.2692 |
| 6x | `I0_psis_st` | cnr_spatial_pool | 0.3357 | 0.2893 | -0.0464 |
| 6x | `I0_static` | r | 0.4279 | 0.4308 | +0.0029 |
| 6x | `I0_static` | event_f1 | 0.3023 | 0.2938 | -0.0085 |
| 6x | `I0_static` | nrmse | 321785.7358 | 324456.7741 | +2671.0383 |
| 6x | `I0_static` | near_abs | 0.2892 | 0.3087 | +0.0195 |
| 6x | `I0_static` | peak_rel_error | 463959.7892 | 458436.7243 | -5523.0649 |
| 6x | `I0_static` | peak_attenuation | -463959.7614 | -458436.7210 | +5523.0404 |
| 6x | `I0_static` | onset_abs_ms | 217.7438 | 222.1888 | +4.4450 |
| 6x | `I0_static` | cnr_error | 1.5057 | 1.3786 | -0.1272 |
| 6x | `I0_static` | cnr_spatial_pool | 0.3280 | 0.2971 | -0.0309 |
| 6x | `lp6x_ad_recon_hard_dc` | r | 0.6591 | 0.6419 | -0.0172 |
| 6x | `lp6x_ad_recon_hard_dc` | event_f1 | 0.3584 | 0.3433 | -0.0151 |
| 6x | `lp6x_ad_recon_hard_dc` | nrmse | 0.9788 | 1.1501 | +0.1713 |
| 6x | `lp6x_ad_recon_hard_dc` | near_abs | 0.1213 | 0.1424 | +0.0211 |
| 6x | `lp6x_ad_recon_hard_dc` | peak_rel_error | 1.0887 | 0.9617 | -0.1270 |
| 6x | `lp6x_ad_recon_hard_dc` | peak_attenuation | -0.4553 | -0.6817 | -0.2264 |
| 6x | `lp6x_ad_recon_hard_dc` | onset_abs_ms | 216.3946 | 220.0732 | +3.6786 |
| 6x | `lp6x_ad_recon_hard_dc` | picp90 | 0.9745 | 0.8768 | -0.0977 |
| 6x | `lp6x_ad_recon_hard_dc` | cnr_error | 5.3137 | 4.4433 | -0.8704 |
| 6x | `lp6x_ad_recon_hard_dc` | cnr_spatial_pool | 0.1973 | 0.1223 | -0.0749 |
| 6x | `lp6x_ad_recon_pg_dc` | r | 0.6386 | 0.5981 | -0.0406 |
| 6x | `lp6x_ad_recon_pg_dc` | event_f1 | 0.3720 | 0.3556 | -0.0164 |
| 6x | `lp6x_ad_recon_pg_dc` | nrmse | 0.8023 | 1.2483 | +0.4460 |
| 6x | `lp6x_ad_recon_pg_dc` | near_abs | 0.1126 | 0.1547 | +0.0421 |
| 6x | `lp6x_ad_recon_pg_dc` | peak_rel_error | 0.5314 | 1.6754 | +1.1440 |
| 6x | `lp6x_ad_recon_pg_dc` | peak_attenuation | 0.3499 | -1.1746 | -1.5245 |
| 6x | `lp6x_ad_recon_pg_dc` | onset_abs_ms | 222.3069 | 220.1239 | -2.1830 |
| 6x | `lp6x_ad_recon_pg_dc` | picp90 | 0.9427 | 0.8680 | -0.0747 |
| 6x | `lp6x_ad_recon_pg_dc` | cnr_error | 5.9128 | 4.8230 | -1.0898 |
| 6x | `lp6x_ad_recon_pg_dc` | cnr_spatial_pool | 0.2385 | 0.1882 | -0.0503 |
| 6x | `lp6x_unet3d_l1_psis` | r | 0.6849 | 0.6098 | -0.0751 |
| 6x | `lp6x_unet3d_l1_psis` | event_f1 | 0.3133 | 0.3020 | -0.0113 |
| 6x | `lp6x_unet3d_l1_psis` | nrmse | 2.3047 | 0.9678 | -1.3369 |
| 6x | `lp6x_unet3d_l1_psis` | near_abs | 0.1254 | 0.1859 | +0.0605 |
| 6x | `lp6x_unet3d_l1_psis` | peak_rel_error | 1.6694 | 0.5388 | -1.1306 |
| 6x | `lp6x_unet3d_l1_psis` | peak_attenuation | -0.7881 | 0.3091 | +1.0971 |
| 6x | `lp6x_unet3d_l1_psis` | onset_abs_ms | 232.7391 | 248.9207 | +16.1816 |
| 6x | `lp6x_unet3d_l1_psis` | picp90 | 0.8536 | 0.6811 | -0.1726 |
| 6x | `lp6x_unet3d_l1_psis` | cnr_error | 5.0446 | 4.8818 | -0.1628 |
| 6x | `lp6x_unet3d_l1_psis` | cnr_spatial_pool | 0.7994 | 0.3834 | -0.4160 |

## 分层统计（新口径）

| Factor | Arm | bright F1 | dim F1 | low obs-row F1 | high obs-row F1 |
|---|---|---:|---:|---:|---:|
| 1x | `Dense_self_check` | 1.0000 | 1.0000 | 1.0000 | nan |
| 1x | `I0_gauss_psis` | 0.4804 | 0.4579 | 0.4692 | nan |
| 1x | `I0_psis_st` | 0.5027 | 0.4896 | 0.4962 | nan |
| 1x | `I0_static` | 0.4820 | 0.4596 | 0.4755 | 0.4662 |
| 1x | `ad_recon_func_psis_ky4_s0` | 0.4862 | 0.4728 | 0.4795 | nan |
| 1x | `ad_recon_func_psis_ky4_s0_last` | 0.5075 | 0.4737 | 0.4906 | nan |
| 1x | `lp6x_ad_recon_hard_dc` | 0.3985 | 0.3751 | 0.3869 | nan |
| 1x | `lp6x_ad_recon_pg_dc` | 0.4427 | 0.4048 | 0.4238 | nan |
| 1x | `lp6x_unet3d_l1_psis` | 0.3080 | 0.2895 | 0.2988 | nan |
| 1x | `no_funcloss` | 0.4452 | 0.4325 | 0.4389 | nan |
| 1x | `unet3d_l1_psis_ky4` | 0.4510 | 0.4215 | 0.4363 | nan |
| 6x | `Dense_self_check` | 1.0000 | 1.0000 | 1.0000 | nan |
| 6x | `I0_gauss_psis` | 0.3183 | 0.2790 | 0.2987 | nan |
| 6x | `I0_psis_st` | 0.3192 | 0.2756 | 0.2974 | nan |
| 6x | `I0_static` | 0.2843 | 0.2482 | 0.2640 | 0.2683 |
| 6x | `ad_recon_func_psis_ky4_s0` | 0.3334 | 0.2810 | 0.3072 | nan |
| 6x | `ad_recon_func_psis_ky4_s0_last` | 0.3226 | 0.2710 | 0.2968 | nan |
| 6x | `lp6x_ad_recon_hard_dc` | 0.3279 | 0.3075 | 0.3178 | nan |
| 6x | `lp6x_ad_recon_pg_dc` | 0.3391 | 0.2987 | 0.3190 | nan |
| 6x | `lp6x_unet3d_l1_psis` | 0.2622 | 0.2647 | 0.2635 | nan |
| 6x | `unet3d_l1_psis_ky4` | 0.3103 | 0.2483 | 0.2794 | nan |

## blind_obs vs calibrated_metadata（PG-DC 臂）

| Sample\|Arm\|Factor | blind F1 | cal F1 | blind r | cal r | blind α | cal α |
|---|---|---:|---:|---:|---:|---:|---:|
| neurofinder.01.00|ad_recon_func_psis_ky4_s0|1x | 0.4994 | 0.4985 | 0.8637 | 0.8631 | 0.0391 | 0.2996 |
| neurofinder.01.00|ad_recon_func_psis_ky4_s0|6x | 0.3165 | 0.3170 | 0.5794 | 0.5797 | 0.2773 | 0.5000 |
| neurofinder.01.00|lp6x_ad_recon_pg_dc|1x | 0.4660 | 0.4035 | 0.8603 | 0.8485 | 0.0391 | 0.2996 |
| neurofinder.01.00|lp6x_ad_recon_pg_dc|6x | 0.3603 | 0.3570 | 0.5972 | 0.5986 | 0.2773 | 0.5000 |
| neurofinder.01.01|ad_recon_func_psis_ky4_s0|1x | 0.5226 | 0.5266 | 0.9334 | 0.9325 | 0.0135 | 0.0806 |
| neurofinder.01.01|ad_recon_func_psis_ky4_s0|6x | 0.4529 | 0.4527 | 0.8069 | 0.8068 | 0.2190 | 0.2500 |
| neurofinder.01.01|lp6x_ad_recon_pg_dc|1x | 0.4728 | 0.4108 | 0.9145 | 0.9076 | 0.0135 | 0.0806 |
| neurofinder.01.01|lp6x_ad_recon_pg_dc|6x | 0.4277 | 0.4278 | 0.8205 | 0.8209 | 0.2190 | 0.2500 |
| neurofinder.02.01|ad_recon_func_psis_ky4_s0|1x | 0.5240 | 0.5234 | 0.9237 | 0.9234 | 0.2684 | 0.5577 |
| neurofinder.02.01|ad_recon_func_psis_ky4_s0|6x | 0.1781 | 0.1781 | 0.4412 | 0.4412 | 1.0262 | 1.0000 |
| neurofinder.02.01|lp6x_ad_recon_pg_dc|1x | 0.4249 | 0.4157 | 0.8972 | 0.8928 | 0.2684 | 0.5577 |
| neurofinder.02.01|lp6x_ad_recon_pg_dc|6x | 0.3107 | 0.3103 | 0.6312 | 0.6312 | 1.0262 | 1.0000 |
| neurofinder.03.00|ad_recon_func_psis_ky4_s0|1x | 0.4638 | 0.4620 | 0.6122 | 0.6119 | 0.0446 | 0.1651 |
| neurofinder.03.00|ad_recon_func_psis_ky4_s0|6x | 0.2406 | 0.2413 | 0.2635 | 0.2634 | 0.1044 | 0.1973 |
| neurofinder.03.00|lp6x_ad_recon_pg_dc|1x | 0.4152 | 0.3746 | 0.5545 | 0.5008 | 0.0446 | 0.1651 |
| neurofinder.03.00|lp6x_ad_recon_pg_dc|6x | 0.2240 | 0.2196 | 0.2193 | 0.1901 | 0.1044 | 0.1973 |
| neurofinder.04.00|ad_recon_func_psis_ky4_s0|1x | 0.6303 | 0.6294 | 0.8882 | 0.8876 | 0.0168 | 0.0290 |
| neurofinder.04.00|ad_recon_func_psis_ky4_s0|6x | 0.4561 | 0.4559 | 0.6929 | 0.6931 | 0.1469 | 0.1250 |
| neurofinder.04.00|lp6x_ad_recon_pg_dc|1x | 0.5922 | 0.5865 | 0.8635 | 0.8602 | 0.0168 | 0.0290 |
| neurofinder.04.00|lp6x_ad_recon_pg_dc|6x | 0.4553 | 0.4563 | 0.7221 | 0.7197 | 0.1469 | 0.1250 |

## 配对事件 F1 差值（严格 blind_obs，同窗口 [0,1600) 同权重）

| Factor | Comparison | n | mean ΔF1 | min | max | wins | Per-sample Δ |
|---|---|---:|---:|---:|---:|---:|---|
| 1x | PG_vs_I0_psis_st | 5 | -0.0624 | -0.1105 | -0.0339 | 0/5 | 02.01:-0.1105, 01.00:-0.0492, 01.01:-0.0682, 03.00:-0.0502, 04.00:-0.0339 |
| 1x | PG_vs_I0_gauss_psis | 5 | -0.0348 | -0.0687 | -0.0015 | 0/5 | 02.01:-0.0687, 01.00:-0.0015, 01.01:-0.0159, 03.00:-0.0357, 04.00:-0.0522 |
| 1x | PG_vs_lp6x_unet3d_l1_psis | 5 | +0.1489 | +0.1135 | +0.1874 | 5/5 | 02.01:+0.1304, 01.00:+0.1671, 01.01:+0.1135, 03.00:+0.1459, 04.00:+0.1874 |
| 1x | PG_vs_lp6x_ad_recon_hard_dc | 5 | +0.0492 | +0.0038 | +0.1014 | 5/5 | 02.01:+0.0038, 01.00:+0.1014, 01.01:+0.0469, 03.00:+0.0356, 04.00:+0.0582 |
| 1x | PG_vs_ad_recon_func_psis_ky4_s0 | 5 | -0.0538 | -0.0991 | -0.0334 | 0/5 | 02.01:-0.0991, 01.00:-0.0334, 01.01:-0.0498, 03.00:-0.0486, 04.00:-0.0381 |
| 1x | s0_last_vs_s0_best | 5 | +0.0084 | -0.0144 | +0.0243 | 4/5 | 02.01:-0.0144, 01.00:+0.0163, 01.01:+0.0062, 03.00:+0.0096, 04.00:+0.0243 |
| 1x | s0_best_vs_no_funcloss | 5 | +0.0484 | +0.0262 | +0.0748 | 5/5 | 02.01:+0.0471, 01.00:+0.0612, 01.01:+0.0748, 03.00:+0.0262, 04.00:+0.0328 |
| 1x | s0_last_vs_no_funcloss | 5 | +0.0568 | +0.0327 | +0.0810 | 5/5 | 02.01:+0.0327, 01.00:+0.0774, 01.01:+0.0810, 03.00:+0.0359, 04.00:+0.0571 |
| 6x | PG_vs_I0_psis_st | 5 | +0.0246 | -0.0010 | +0.0486 | 4/5 | 02.01:+0.0486, 01.00:+0.0407, 01.01:-0.0010, 03.00:+0.0133, 04.00:+0.0215 |
| 6x | PG_vs_I0_gauss_psis | 5 | +0.0156 | +0.0049 | +0.0340 | 5/5 | 02.01:+0.0052, 01.00:+0.0340, 01.01:+0.0159, 03.00:+0.0180, 04.00:+0.0049 |
| 6x | PG_vs_lp6x_unet3d_l1_psis | 5 | +0.0536 | +0.0081 | +0.0960 | 5/5 | 02.01:+0.0081, 01.00:+0.0326, 01.01:+0.0887, 03.00:+0.0425, 04.00:+0.0960 |
| 6x | PG_vs_lp6x_ad_recon_hard_dc | 5 | +0.0123 | -0.0165 | +0.0501 | 3/5 | 02.01:+0.0501, 01.00:+0.0123, 01.01:-0.0016, 03.00:-0.0165, 04.00:+0.0170 |
| 6x | PG_vs_ad_recon_func_psis_ky4_s0 | 5 | +0.0268 | -0.0251 | +0.1326 | 2/5 | 02.01:+0.1326, 01.00:+0.0437, 01.01:-0.0251, 03.00:-0.0166, 04.00:-0.0008 |
| 6x | s0_last_vs_s0_best | 5 | -0.0085 | -0.0510 | +0.0218 | 2/5 | 02.01:-0.0146, 01.00:-0.0510, 01.01:-0.0013, 03.00:+0.0027, 04.00:+0.0218 |

## R4-05 门控裁定

- 规则：6x LP6-PG-DC must beat I0_psis_st and I0_gauss_psis in paired mean event F1 (strict blind_obs, [0,1600)) AND retain a positive 6x-vs-1x rank under the same weights
- 裁定：**PASS**
- PG_vs_I0_psis_st: 6× mean ΔF1 = +0.0246, wins 4/5, pass=True
- PG_vs_I0_gauss_psis: 6× mean ΔF1 = +0.0156, wins 5/5, pass=True
- 1× PG-DC 相对 I0_psis_st: mean ΔF1 = -0.0624（6× 专用权重在 1× 的折衷，R4-05 动机）
- 早停诊断（s0_last u=4000 − s0_best u=400）：1× +0.0084，6× -0.0085
- 功能损失消融（s0_best − no_funcloss, 1×）：+0.0484，wins 5/5
