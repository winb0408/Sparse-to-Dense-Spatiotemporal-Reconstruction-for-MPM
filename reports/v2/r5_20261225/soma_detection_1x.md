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
| `Dense_self_check` | 510.0 | 0.160 | 0.343 | 0.162 | 16.4 | 14.6 | 0.305 | 0.095 | 0.085/0.203 | 1.000 |
| `I0_linear_psis` | 133.0 | 0.208 | 0.091 | 0.076 | 1.8 | 3.0 | 0.117 | 0.026 | 0.055/0.048 | 0.522 |
| `I0_psis_st` | 56.8 | 0.115 | 0.022 | 0.024 | 0.4 | 0.6 | 0.031 | 0.007 | 0.459/0.007 | 0.537 |
| `I0_gauss_psis` | 13.6 | 0.306 | 0.008 | 0.014 | 0.2 | 0.0 | 0.014 | 0.005 | 0.333/0.003 | 0.509 |
| `r5_t0_corrected` | 175.4 | 0.121 | 0.094 | 0.073 | 1.0 | 3.4 | 0.079 | 0.035 | 0.071/0.054 | 0.519 |
| `r5_t1_control` | 129.8 | 0.066 | 0.041 | 0.037 | 2.0 | 2.2 | 0.029 | 0.011 | 0.025/0.011 | 0.470 |
| `r5_t2_full` | 150.4 | 0.070 | 0.039 | 0.038 | 3.0 | 1.6 | 0.029 | 0.011 | 0.014/0.016 | 0.511 |

## 逐片：端到端 Auto-ROI 事件指标（全部专家 GT 事件在分母）

| Movie | Method | F1 | Precision | Recall | TP/FP/FN | GT events | Matched cells / Ref | Extra auto ROIs |
|---|---|---:|---:|---:|---|---:|---:|---:|
| neurofinder.02.01 | `Dense_self_check` | 0.174 | 0.107 | 0.462 | 1580/13162/1843 | 3423 | 139/178 | 596 |
| neurofinder.02.01 | `I0_linear_psis` | 0.046 | 0.026 | 0.179 | 612/22848/2811 | 3423 | 57/178 | 381 |
| neurofinder.02.01 | `I0_psis_st` | 0.009 | 0.006 | 0.024 | 81/13747/3342 | 3423 | 15/178 | 227 |
| neurofinder.02.01 | `I0_gauss_psis` | 0.002 | 0.004 | 0.001 | 5/1368/3418 | 3423 | 1/178 | 19 |
| neurofinder.02.01 | `r5_t0_corrected` | 0.051 | 0.030 | 0.168 | 576/18399/2847 | 3423 | 48/178 | 411 |
| neurofinder.02.01 | `r5_t1_control` | 0.019 | 0.013 | 0.033 | 112/8422/3311 | 3423 | 22/178 | 359 |
| neurofinder.02.01 | `r5_t2_full` | 0.005 | 0.003 | 0.016 | 54/19020/3369 | 3423 | 7/178 | 283 |
| neurofinder.01.00 | `Dense_self_check` | 0.003 | 0.038 | 0.001 | 6/153/4557 | 4563 | 2/345 | 11 |
| neurofinder.01.00 | `I0_linear_psis` | 0.000 | 0.000 | 0.000 | 0/123/4563 | 4563 | 1/345 | 3 |
| neurofinder.01.00 | `I0_psis_st` | 0.000 | 1.000 | 0.000 | 0/0/4563 | 4563 | 0/345 | 0 |
| neurofinder.01.00 | `I0_gauss_psis` | 0.002 | 0.400 | 0.001 | 4/6/4559 | 4563 | 2/345 | 0 |
| neurofinder.01.00 | `r5_t0_corrected` | 0.000 | 0.000 | 0.000 | 0/20/4563 | 4563 | 0/345 | 1 |
| neurofinder.01.00 | `r5_t1_control` | 0.000 | 0.000 | 0.000 | 0/107/4563 | 4563 | 1/345 | 12 |
| neurofinder.01.00 | `r5_t2_full` | 0.002 | 0.007 | 0.001 | 4/533/4559 | 4563 | 3/345 | 34 |
| neurofinder.01.01 | `Dense_self_check` | 0.140 | 0.097 | 0.252 | 1922/17981/5718 | 7640 | 150/350 | 717 |
| neurofinder.01.01 | `I0_linear_psis` | 0.037 | 0.177 | 0.021 | 157/731/7482 | 7639 | 11/350 | 22 |
| neurofinder.01.01 | `I0_psis_st` | 0.022 | 0.251 | 0.012 | 88/263/7551 | 7639 | 7/350 | 11 |
| neurofinder.01.01 | `I0_gauss_psis` | 0.017 | 0.206 | 0.009 | 69/266/7570 | 7639 | 7/350 | 16 |
| neurofinder.01.01 | `r5_t0_corrected` | 0.030 | 0.117 | 0.017 | 132/999/7507 | 7639 | 15/350 | 43 |
| neurofinder.01.01 | `r5_t1_control` | 0.029 | 0.049 | 0.021 | 159/3115/7480 | 7639 | 25/350 | 174 |
| neurofinder.01.01 | `r5_t2_full` | 0.048 | 0.039 | 0.062 | 472/11679/7167 | 7639 | 50/350 | 325 |
| neurofinder.03.00 | `Dense_self_check` | 0.022 | 0.095 | 0.012 | 102/971/8238 | 8340 | 13/621 | 74 |
| neurofinder.03.00 | `I0_linear_psis` | 0.001 | 0.017 | 0.001 | 6/352/8334 | 8340 | 7/621 | 30 |
| neurofinder.03.00 | `I0_psis_st` | 0.002 | 0.038 | 0.001 | 9/229/8331 | 8340 | 3/621 | 21 |
| neurofinder.03.00 | `I0_gauss_psis` | 0.003 | 0.056 | 0.001 | 11/185/8329 | 8340 | 4/621 | 19 |
| neurofinder.03.00 | `r5_t0_corrected` | 0.008 | 0.113 | 0.004 | 34/267/8306 | 8340 | 4/621 | 26 |
| neurofinder.03.00 | `r5_t1_control` | 0.000 | 0.004 | 0.000 | 1/237/8339 | 8340 | 1/621 | 25 |
| neurofinder.03.00 | `r5_t2_full` | 0.001 | 0.020 | 0.000 | 4/196/8336 | 8340 | 2/621 | 16 |
| neurofinder.04.00 | `Dense_self_check` | 0.137 | 0.089 | 0.290 | 996/10164/2436 | 3432 | 113/235 | 735 |
| neurofinder.04.00 | `I0_linear_psis` | 0.047 | 0.055 | 0.041 | 141/2431/3291 | 3432 | 21/235 | 132 |
| neurofinder.04.00 | `I0_psis_st` | 0.000 | 1.000 | 0.000 | 0/0/3432 | 3432 | 0/235 | 0 |
| neurofinder.04.00 | `I0_gauss_psis` | 0.000 | 1.000 | 0.000 | 0/0/3432 | 3432 | 0/235 | 0 |
| neurofinder.04.00 | `r5_t0_corrected` | 0.087 | 0.094 | 0.081 | 278/2672/3154 | 3432 | 36/235 | 293 |
| neurofinder.04.00 | `r5_t1_control` | 0.007 | 0.058 | 0.004 | 13/212/3419 | 3432 | 1/235 | 29 |
| neurofinder.04.00 | `r5_t2_full` | 0.000 | 0.000 | 0.000 | 0/292/3432 | 3432 | 0/235 | 32 |
