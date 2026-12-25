# 历史/已撤回（RETRACTED）：R4-06a 旧版结果（3 项审计缺陷）

> **本文件为历史记录，结果已撤回，不得引用。** 旧版存在 3 项缺陷：(a) 未观测位置被填为 -0.2 而非 0.0；(b) `score_threshold=1.2` 硬编码、未在 00.08 网格选参，且均值图无局部低频背景扣除，导致暗胞体几乎全漏；(c) 端到端 Auto-ROI 事件 F1 把漏检细胞从分母静默移除（旧表 Dense_self_check 漏检 92% 细胞却报 F1=1.000）。请使用 `r4_06a_soma_detection.{json,md}`（审计修复版 v2，schema `spur_mpm_v2_r4_06a_soma_eval_v2_audit_fixed`）。

---

# R4-06a 零训练自动胞体检测评估

- n_frames=1600; detector=SomaDetectorParams(score_threshold=1.2, min_area=12, max_area=400, min_distance=5, neighborhood_radius=1, smoothing_sigma=1.0); match={'iou_threshold': 0.2, 'centroid_dist_px': 6.0}
- 漏检计入分母；专家 ROI 为参照，非噪声真值。

| Method | Objects (mean) | Precision | Recall | F1 | Splits | Merges | Small soma recall | Auto-ROI Event F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_self_check` | 43.8 | 0.544 | 0.082 | 0.139 | 2.2 | 1.2 | 0.063 | 1.000 |
| `I0_static` | 63.6 | 0.509 | 0.098 | 0.159 | 2.2 | 1.2 | 0.075 | 0.494 |
| `I0_psis_st` | 55.4 | 0.545 | 0.097 | 0.159 | 1.0 | 1.2 | 0.075 | 0.500 |
| `I0_gauss_psis` | 73.2 | 0.513 | 0.108 | 0.170 | 1.6 | 2.0 | 0.087 | 0.496 |
| `unet3d_l1_psis_ky4` | 58.0 | 0.537 | 0.094 | 0.156 | 0.6 | 1.2 | 0.078 | 0.461 |
| `ad_recon_func_psis_ky4` | 54.2 | 0.545 | 0.096 | 0.158 | 1.0 | 1.2 | 0.075 | 0.519 |
| `lp6x_ad_recon_pg_dc` | 37.4 | 0.568 | 0.072 | 0.125 | 0.6 | 1.2 | 0.059 | 0.374 |
