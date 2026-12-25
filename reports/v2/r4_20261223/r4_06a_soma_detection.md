# R4-06a 零训练自动胞体检测评估（审计修复版 v2）

- n_frames=1600; detector params (grid-frozen on 00.08 [0,1600) dense reference): `SomaDetectorParams(score_threshold=0.15, min_area=16, max_area=500, min_distance=8, neighborhood_radius=1, smoothing_sigma=0.3, background_sigma=1.0, corr_weight=0.25)`
- frozen match: {'iou_threshold': 0.2, 'centroid_dist_px': 6.0}
- 修复：(a) 未观测位置填 0.0 (`apply_mask`)；(b) 均值图局部高通背景扣除 `mu - gaussian_filter(mu, background_sigma)`（本协议冻结值 background_sigma=1.0，在 00.08 [0,1600) 稠密参照上网格选参后冻结）；(c) 端到端 Auto-ROI 事件 F1 以全部专家 ROI 的 GT 事件为分母（漏检细胞的事件计 FN，多余自动 ROI 的事件计 FP）。
- 局限：检测器仅在验证片 00.08 上选参冻结，跨片迁移弱（如 03.00 胞体相对神经毡偏暗、01.00/01.01 区域连片合并），且专家 ROI 只标活跃细胞，未标注的真实细胞可能被计为假阳性。
- 本版取代 `r4_06a_soma_detection_old_flawed.{json,md}`（旧版 3 项缺陷）。专家 ROI 为参照，非噪声真值。

## 验证片 00.08 [0,1600) Dense 参照（检测器基线）

| Method | Objects | Ref | Precision | Recall | F1 | Auto-ROI Event F1 (all GT) | Known expert-ROI Event F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dense_self_check` | 828.0 | 460.0 | 0.291 | 0.524 | 0.374 | 0.115 | 1.000 |

## 5 部测试录像等权平均

| Method | Objects | Precision | Recall | F1 | Splits | Merges | Small soma recall | Auto-ROI Event F1 (all GT events) | Auto-ROI Prec/Rec | Known expert-ROI Event F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_self_check` | 510.4 | 0.160 | 0.343 | 0.161 | 16.4 | 14.6 | 0.305 | 0.095 | 0.085/0.203 | 1.000 |
| `I0_static` | 161.6 | 0.221 | 0.097 | 0.049 | 3.0 | 2.0 | 0.104 | 0.016 | 0.060/0.049 | 0.530 |
| `I0_psis_st` | 57.0 | 0.115 | 0.022 | 0.024 | 0.4 | 0.6 | 0.031 | 0.007 | 0.459/0.007 | 0.537 |
| `I0_gauss_psis` | 13.6 | 0.306 | 0.008 | 0.014 | 0.2 | 0.0 | 0.014 | 0.005 | 0.333/0.003 | 0.509 |
| `unet3d_l1_psis_ky4` | 173.0 | 0.126 | 0.100 | 0.080 | 1.2 | 3.8 | 0.111 | 0.020 | 0.035/0.047 | 0.479 |
| `ad_recon_func_psis_ky4` | 200.6 | 0.089 | 0.087 | 0.062 | 1.0 | 5.2 | 0.074 | 0.022 | 0.035/0.040 | 0.528 |
| `lp6x_ad_recon_pg_dc` | 161.0 | 0.111 | 0.032 | 0.042 | 3.0 | 1.8 | 0.038 | 0.012 | 0.048/0.008 | 0.361 |

## 逐片：端到端 Auto-ROI 事件指标（全部专家 GT 事件在分母）

| Movie | Method | F1 | Precision | Recall | TP/FP/FN | GT events | Matched cells / Ref | Extra auto ROIs |
|---|---|---:|---:|---:|---|---:|---:|---:|
| neurofinder.02.01 | `Dense_self_check` | 0.173 | 0.107 | 0.462 | 1580/13222/1843 | 3423 | 139/178 | 598 |
| neurofinder.02.01 | `I0_static` | 0.044 | 0.024 | 0.226 | 773/30901/2650 | 3423 | 80/178 | 654 |
| neurofinder.02.01 | `I0_psis_st` | 0.009 | 0.006 | 0.024 | 81/13860/3342 | 3423 | 15/178 | 228 |
| neurofinder.02.01 | `I0_gauss_psis` | 0.002 | 0.004 | 0.001 | 5/1368/3418 | 3423 | 1/178 | 19 |
| neurofinder.02.01 | `unet3d_l1_psis_ky4` | 0.028 | 0.015 | 0.178 | 608/40140/2815 | 3423 | 59/178 | 439 |
| neurofinder.02.01 | `ad_recon_func_psis_ky4` | 0.015 | 0.008 | 0.077 | 263/32396/3160 | 3423 | 32/178 | 357 |
| neurofinder.02.01 | `lp6x_ad_recon_pg_dc` | 0.000 | 0.000 | 0.000 | 0/1247/3423 | 3423 | 0/178 | 279 |
| neurofinder.01.00 | `Dense_self_check` | 0.003 | 0.038 | 0.001 | 6/153/4557 | 4563 | 2/345 | 11 |
| neurofinder.01.00 | `I0_static` | 0.002 | 0.066 | 0.001 | 4/57/4559 | 4563 | 1/345 | 1 |
| neurofinder.01.00 | `I0_psis_st` | 0.000 | 1.000 | 0.000 | 0/0/4563 | 4563 | 0/345 | 0 |
| neurofinder.01.00 | `I0_gauss_psis` | 0.002 | 0.400 | 0.001 | 4/6/4559 | 4563 | 2/345 | 0 |
| neurofinder.01.00 | `unet3d_l1_psis_ky4` | 0.000 | 0.000 | 0.000 | 0/495/4563 | 4563 | 0/345 | 13 |
| neurofinder.01.00 | `ad_recon_func_psis_ky4` | 0.000 | 0.000 | 0.000 | 0/179/4563 | 4563 | 0/345 | 6 |
| neurofinder.01.00 | `lp6x_ad_recon_pg_dc` | 0.003 | 0.027 | 0.002 | 7/249/4556 | 4563 | 4/345 | 50 |
| neurofinder.01.01 | `Dense_self_check` | 0.140 | 0.097 | 0.252 | 1922/17982/5718 | 7640 | 150/350 | 717 |
| neurofinder.01.01 | `I0_static` | 0.028 | 0.109 | 0.016 | 124/1009/7516 | 7640 | 7/350 | 31 |
| neurofinder.01.01 | `I0_psis_st` | 0.022 | 0.251 | 0.012 | 88/263/7552 | 7640 | 7/350 | 11 |
| neurofinder.01.01 | `I0_gauss_psis` | 0.017 | 0.206 | 0.009 | 69/266/7571 | 7640 | 7/350 | 16 |
| neurofinder.01.01 | `unet3d_l1_psis_ky4` | 0.042 | 0.073 | 0.029 | 224/2851/7416 | 7640 | 36/350 | 110 |
| neurofinder.01.01 | `ad_recon_func_psis_ky4` | 0.018 | 0.034 | 0.012 | 95/2678/7545 | 7640 | 8/350 | 65 |
| neurofinder.01.01 | `lp6x_ad_recon_pg_dc` | 0.025 | 0.066 | 0.016 | 120/1709/7520 | 7640 | 28/350 | 269 |
| neurofinder.03.00 | `Dense_self_check` | 0.022 | 0.095 | 0.012 | 102/971/8238 | 8340 | 13/621 | 74 |
| neurofinder.03.00 | `I0_static` | 0.006 | 0.103 | 0.003 | 27/235/8313 | 8340 | 9/621 | 20 |
| neurofinder.03.00 | `I0_psis_st` | 0.002 | 0.038 | 0.001 | 9/229/8331 | 8340 | 3/621 | 21 |
| neurofinder.03.00 | `I0_gauss_psis` | 0.003 | 0.056 | 0.001 | 11/186/8329 | 8340 | 4/621 | 19 |
| neurofinder.03.00 | `unet3d_l1_psis_ky4` | 0.003 | 0.057 | 0.001 | 11/181/8329 | 8340 | 5/621 | 22 |
| neurofinder.03.00 | `ad_recon_func_psis_ky4` | 0.006 | 0.078 | 0.003 | 27/320/8313 | 8340 | 5/621 | 29 |
| neurofinder.03.00 | `lp6x_ad_recon_pg_dc` | 0.006 | 0.115 | 0.003 | 26/201/8314 | 8340 | 20/621 | 44 |
| neurofinder.04.00 | `Dense_self_check` | 0.136 | 0.089 | 0.290 | 995/10155/2437 | 3432 | 113/235 | 735 |
| neurofinder.04.00 | `I0_static` | 0.000 | 0.000 | 0.000 | 0/62/3432 | 3432 | 0/235 | 5 |
| neurofinder.04.00 | `I0_psis_st` | 0.000 | 1.000 | 0.000 | 0/0/3432 | 3432 | 0/235 | 0 |
| neurofinder.04.00 | `I0_gauss_psis` | 0.000 | 1.000 | 0.000 | 0/0/3432 | 3432 | 0/235 | 0 |
| neurofinder.04.00 | `unet3d_l1_psis_ky4` | 0.029 | 0.029 | 0.028 | 95/3136/3337 | 3432 | 14/235 | 167 |
| neurofinder.04.00 | `ad_recon_func_psis_ky4` | 0.071 | 0.053 | 0.108 | 370/6573/3062 | 3432 | 53/235 | 448 |
| neurofinder.04.00 | `lp6x_ad_recon_pg_dc` | 0.024 | 0.035 | 0.019 | 64/1775/3368 | 3432 | 8/235 | 103 |
