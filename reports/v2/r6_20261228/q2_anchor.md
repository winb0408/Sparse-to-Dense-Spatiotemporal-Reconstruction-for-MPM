# R6 Q2 稳健时间留一基线 `v2_r6_temporal_loo` 双门控回归报告

- 生成时间: 2026-12-30 00:17:20 | 耗时: 11.6s | CPU-only (`CUDA_VISIBLE_DEVICES=""`)

- 文件: `anchor_regression.csv` (93 行)

- 硬门控结果: **71/71 PASS**; 额外稳健性检查: **19/19 PASS**; 旧公式诊断 `G1_constant_lowlight_diagnostic`: **3 行**（预期 FAIL，不计入硬门控）

- 实现: `spur_mpm/v2/models/blocks.py::MaskNormalizedBaselineAnchor(anchor_version='v2_r6_temporal_loo')` 复用为 `spur_mpm/v2/models/r5_func_pretrained.py::StrictLOOAnchor`；`R6PretrainedControlNet` / `R6PretrainedFullNet` 自动绑定该版本。

- 默认参数: `k_sigma=2.0`, `k_quantum=1.1`, `tau_floor=0.05`, `anchor_passes=1`, `window_radius=18`; 全程 `torch.no_grad()`，按 dt 偏移累加，不构造 T×T×H×W 张量。


## Gate 1 — 恒定 6× 低光信号零偏置 (|bias| < 5%)

| gate | case | stat | value | threshold | result | detail |
|---|---|---|---|---|---|---|
| G1_constant_lowlight | 02.01_6x_80ADU_sparse_poisson_pass1 | mean_bias_pct | 0.480 | 5.000 | **PASS** | B=80.38ADU B0=80.83ADU truth=80ADU alpha=1.0262 rv=0 passes=1 (64x128x128, t16..48 mean) |
| G1_constant_lowlight | 02.01_6x_80ADU_sparse_poisson_pass2 | mean_bias_pct | 0.371 | 5.000 | **PASS** | B=80.30ADU B0=80.83ADU truth=80ADU alpha=1.0262 rv=0 passes=2 (64x128x128, t16..48 mean) |
| G1_constant_lowlight | 03.00_6x_2000ADU_readnoise_pass1 | mean_bias_pct | -0.927 | 5.000 | **PASS** | B=1981.5ADU B0=2008.5ADU truth=2000ADU alpha_n=0.1973 rv_n=0.00913 doff=-0.2091 passes=1 (64x128x128, t16..48 mean) |
| G1_constant_lowlight | 03.00_6x_2000ADU_readnoise_pass2 | mean_bias_pct | -1.203 | 5.000 | **PASS** | B=1975.9ADU B0=2008.5ADU truth=2000ADU alpha_n=0.1973 rv_n=0.00913 doff=-0.2091 passes=2 (64x128x128, t16..48 mean) |
| G1_constant_lowlight | gauss_0.40_truth0.30_pass1 | mean_bias_pct | -0.916 | 5.000 | **PASS** | B=0.2973 B0=0.2995 truth=0.30 passes=1 (64x128x128, t16..48 mean) |
| G1_constant_lowlight | gauss_0.40_truth0.30_pass2 | mean_bias_pct | -1.058 | 5.000 | **PASS** | B=0.2968 B0=0.2995 truth=0.30 passes=2 (64x128x128, t16..48 mean) |

说明: 上一版 R6 草案固定单侧 `tau=0.25`、无死区公式 `w_ts = K_dt M_s / (1 + [max(Y_s - B0(t), 0)/tau]^2)` 在同样 3 个恒定信号输入上实测偏差见下表；本版通过噪声尺度 `sigma_t` 与单光子步长 `1.1*alpha` 死区根治。


### Gate 1 诊断 — 旧公式 `OLD_draft_no_deadzone_*`（同输入、预期 FAIL）

| diagnostic case | old draft bias | v2_r6 same-condition bias | diagnostic result |
|---|---|---|---|
| OLD_draft_no_deadzone_02.01_80ADU_pass1 | -90.13% | +0.48% | expected FAIL (old formula) |
| OLD_draft_no_deadzone_gauss_0.40_truth0.30_pass1 | -45.69% | -0.92% | expected FAIL (old formula) |
| OLD_draft_no_deadzone_03.00_2000ADU_pass1 | -31.47% | -0.93% | expected FAIL (old formula) |

旧公式行已写入 `anchor_regression.csv` 的 `G1_constant_lowlight_diagnostic` 组（`passed=False`，仅作对照，不参与硬门控判定）。


### Gate 1 诊断行明细

| gate | case | stat | value | threshold | result | detail |
|---|---|---|---|---|---|---|
| G1_constant_lowlight_diagnostic | OLD_draft_no_deadzone_02.01_80ADU_pass1 | mean_bias_pct | -90.133 |  | **FAIL** | diagnostic only: old draft fixed single-sided tau=0.25, no dead zone, same 02.01 6x sparse-Poisson input (seed=12345) B=7.89ADU B0=80.83ADU truth=80ADU alpha=1.0262 rv=0 (64x128x128, t16..48 mean) |
| G1_constant_lowlight_diagnostic | OLD_draft_no_deadzone_gauss_0.40_truth0.30_pass1 | mean_bias_pct | -45.691 |  | **FAIL** | diagnostic only: old draft fixed single-sided tau=0.25, no dead zone, truth=0.30 sigma=0.40 alpha=0 rv=0.16 (seed=12345) B=0.1629 B0=0.2995 |
| G1_constant_lowlight_diagnostic | OLD_draft_no_deadzone_03.00_2000ADU_pass1 | mean_bias_pct | -31.468 |  | **FAIL** | diagnostic only: old draft fixed single-sided tau=0.25, no dead zone, truth=2000ADU (seed=12345) B=1370.6ADU B0=2008.5ADU |

## Gate 2 — 严格留一不变性 (中心帧 +10.0 → max|ΔB(t)| == 0.0)

| gate | case | stat | value | threshold | result | detail |
|---|---|---|---|---|---|---|
| G2_strict_loo | ky2_psis_t0 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_psis_t5 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_psis_t32 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_psis_t63 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_static_t0 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_static_t5 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_static_t32 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky2_static_t63 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_psis_t0 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_psis_t5 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_psis_t32 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_psis_t63 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_static_t0 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_static_t5 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_static_t32 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky4_static_t63 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_psis_t0 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_psis_t5 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_psis_t32 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_psis_t63 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_static_t0 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_static_t5 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_static_t32 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | ky8_static_t63 | max_abs_delta_B | 0.000 | 0.000 | **PASS** | center frame +10.0 -> max|dB(t)| over all (y,x) (obs + fallback rows) |
| G2_strict_loo | static_partial_center_t32_all_rows | max_abs_delta_B_obs_rows | 0.000 | 0.000 | **PASS** | interp_rows_max_dB=0.0e+00 all_rows_max_dB=0.0e+00 |
| G2_strict_loo | static_partial_center_t32_interp_rows | max_abs_delta_B_interp_rows | 0.000 | 0.000 | **PASS** | static spatially-interpolated rows unaffected by center frame +10.0 |
| G2_strict_loo | static_i0_fallback_ignored | max_abs_delta_B_i0_1e6_vs_-1e6 | 0.000 | 0.000 | **PASS** | i0_fallback contains the centre frame; v2_r6_temporal_loo must never read it |

说明: 观测行 AND `static` 空间插值行均逐元素零变化；`i0_fallback` 传入 ±1e6 时 B 完全不变（彻底移除中心帧泄露路径）。


## Gate 3 — 有效抑峰与动态残差保留

| gate | case | stat | value | threshold | result | detail |
|---|---|---|---|---|---|---|
| G3_peak_suppression | spike_ky2_psis | residual_peak_retained_dy | 1.500 | 1.000 | **PASS** | B(32) rise=0.0000 (B0 rise=0.0000); at next target t=34: B0 rise=0.1479 B rise=0.0004 suppress=99.7% w_ratio(t=32)=1.000 |
| G3_peak_suppression | spike_ky2_psis_later_frame | B_absorption_suppressed_frac | 0.997 | 0.900 | **PASS** | B0 leakage into next observed frame t=34: 0.1479->0.0004 |
| G3_peak_suppression | sync9_ky2_psis | B_absorption_suppressed_frac | 0.958 | 0.500 | **PASS** | B0 rise=0.3804 B rise=0.0160; w_ratio=0.630 vs w_normal=1.000 |
| G3_peak_suppression | sync9_ky2_psis_w_spike_lt_normal | w_ratio_transient | 0.630 | 1.000 | **PASS** | w_spike=0.6296 vs w_normal=1.0000 |
| G3_peak_suppression | sync9_ky2_psis_dy | residual_peak_dy | 0.984 | 0.500 | **PASS** | center residual M*(Y-B) at t=32 |
| G3_peak_suppression | slow_gcamp_ky2_psis | B_absorption_suppressed_frac | 0.213 | 0.100 | **PASS** | B0 rise=0.6930 B rise=0.5452 at t=32 (decay tau=16 frames) |
| G3_peak_suppression | slow_gcamp_ky2_psis_dy | residual_peak_dy | 0.163 | 0.000 | **PASS** | M*(Y-B) at observed center t=32 |
| G3_peak_suppression | spike_ky2_static | residual_peak_retained_dy | 1.500 | 1.000 | **PASS** | B(32) rise=0.0000 (B0 rise=0.0000); at next target t=34: B0 rise=0.0708 B rise=0.0001 suppress=99.8% w_ratio(t=32)=1.000 |
| G3_peak_suppression | spike_ky2_static_later_frame | B_absorption_suppressed_frac | 0.998 | 0.900 | **PASS** | B0 leakage into next observed frame t=34: 0.0708->0.0001 |
| G3_peak_suppression | sync9_ky2_static | B_absorption_suppressed_frac | 0.961 | 0.500 | **PASS** | B0 rise=0.3699 B rise=0.0143; w_ratio=0.639 vs w_normal=1.000 |
| G3_peak_suppression | sync9_ky2_static_w_spike_lt_normal | w_ratio_transient | 0.639 | 1.000 | **PASS** | w_spike=0.6393 vs w_normal=1.0000 |
| G3_peak_suppression | slow_gcamp_ky2_static | B_absorption_suppressed_frac | 0.200 | 0.100 | **PASS** | B0 rise=0.6829 B rise=0.5462 at t=32 (decay tau=16 frames) |
| G3_peak_suppression | slow_gcamp_ky2_static_dy | residual_peak_dy | 0.162 | 0.000 | **PASS** | M*(Y-B) at observed center t=32 |
| G3_peak_suppression | spike_ky4_psis | residual_peak_retained_dy | 1.500 | 1.000 | **PASS** | B(32) rise=0.0000 (B0 rise=0.0000); at next target t=36: B0 rise=0.3093 B rise=0.0018 suppress=99.4% w_ratio(t=32)=1.000 |
| G3_peak_suppression | spike_ky4_psis_later_frame | B_absorption_suppressed_frac | 0.994 | 0.900 | **PASS** | B0 leakage into next observed frame t=36: 0.3093->0.0018 |
| G3_peak_suppression | sync9_ky4_psis | B_absorption_suppressed_frac | 0.946 | 0.500 | **PASS** | B0 rise=0.4124 B rise=0.0224; w_ratio=0.601 vs w_normal=1.000 |
| G3_peak_suppression | sync9_ky4_psis_w_spike_lt_normal | w_ratio_transient | 0.601 | 1.000 | **PASS** | w_spike=0.6010 vs w_normal=1.0000 |
| G3_peak_suppression | sync9_ky4_psis_dy | residual_peak_dy | 0.978 | 0.500 | **PASS** | center residual M*(Y-B) at t=32 |
| G3_peak_suppression | slow_gcamp_ky4_psis | B_absorption_suppressed_frac | 0.226 | 0.100 | **PASS** | B0 rise=0.7303 B rise=0.5655 at t=32 (decay tau=16 frames) |
| G3_peak_suppression | slow_gcamp_ky4_psis_dy | residual_peak_dy | 0.143 | 0.000 | **PASS** | M*(Y-B) at observed center t=32 |
| G3_peak_suppression | spike_ky4_static | residual_peak_retained_dy | 1.500 | 1.000 | **PASS** | B(32) rise=0.0000 (B0 rise=0.0000); at next target t=36: B0 rise=0.0658 B rise=0.0001 suppress=99.8% w_ratio(t=32)=1.000 |
| G3_peak_suppression | spike_ky4_static_later_frame | B_absorption_suppressed_frac | 0.998 | 0.900 | **PASS** | B0 leakage into next observed frame t=36: 0.0658->0.0001 |
| G3_peak_suppression | sync9_ky4_static | B_absorption_suppressed_frac | 0.961 | 0.500 | **PASS** | B0 rise=0.3699 B rise=0.0143; w_ratio=0.639 vs w_normal=1.000 |
| G3_peak_suppression | sync9_ky4_static_w_spike_lt_normal | w_ratio_transient | 0.639 | 1.000 | **PASS** | w_spike=0.6393 vs w_normal=1.0000 |
| G3_peak_suppression | slow_gcamp_ky4_static | B_absorption_suppressed_frac | 0.200 | 0.100 | **PASS** | B0 rise=0.6829 B rise=0.5462 at t=32 (decay tau=16 frames) |
| G3_peak_suppression | slow_gcamp_ky4_static_dy | residual_peak_dy | 0.162 | 0.000 | **PASS** | M*(Y-B) at observed center t=32 |
| G3_peak_suppression | spike_ky8_psis | residual_peak_retained_dy | 1.500 | 1.000 | **PASS** | B(32) rise=0.0000 (B0 rise=0.0000); at next target t=40: B0 rise=0.5744 B rise=0.0127 suppress=97.8% w_ratio(t=32)=1.000 |
| G3_peak_suppression | spike_ky8_psis_later_frame | B_absorption_suppressed_frac | 0.978 | 0.000 | **PASS** | B0 leakage into next observed frame t=40: 0.5744->0.0127 |
| G3_peak_suppression | sync9_ky8_psis | B_absorption_suppressed_frac | 1.000 | 0.500 | **PASS** | B0 rise=0.0000 B rise=0.0000; w_ratio=1.000 vs w_normal=1.000 |
| G3_peak_suppression | sync9_ky8_psis_w_spike_lt_normal | w_ratio_transient | 1.000 | 1.000 | **PASS** | w_spike=1.0000 vs w_normal=1.0000 (ky8: 9-frame burst does not intersect ±8 supported frames; weight check N/A) |
| G3_peak_suppression | slow_gcamp_ky8_psis | B_absorption_suppressed_frac | 0.454 | 0.100 | **PASS** | B0 rise=0.6424 B rise=0.3508 at t=32 (decay tau=16 frames) |
| G3_peak_suppression | slow_gcamp_ky8_psis_dy | residual_peak_dy | 0.358 | 0.000 | **PASS** | M*(Y-B) at observed center t=32 |
| G3_peak_suppression | spike_ky8_static | residual_peak_retained_dy | 1.500 | 1.000 | **PASS** | B(32) rise=0.0000 (B0 rise=0.0000); at next target t=40: B0 rise=0.0489 B rise=0.0001 suppress=99.9% w_ratio(t=32)=1.000 |
| G3_peak_suppression | spike_ky8_static_later_frame | B_absorption_suppressed_frac | 0.999 | 0.000 | **PASS** | B0 leakage into next observed frame t=40: 0.0489->0.0001 |
| G3_peak_suppression | sync9_ky8_static | B_absorption_suppressed_frac | 0.961 | 0.500 | **PASS** | B0 rise=0.3699 B rise=0.0143; w_ratio=0.639 vs w_normal=1.000 |
| G3_peak_suppression | sync9_ky8_static_w_spike_lt_normal | w_ratio_transient | 0.639 | 1.000 | **PASS** | w_spike=0.6393 vs w_normal=1.0000 (ky8: 9-frame burst does not intersect ±8 supported frames; weight check N/A) |
| G3_peak_suppression | slow_gcamp_ky8_static | B_absorption_suppressed_frac | 0.200 | 0.100 | **PASS** | B0 rise=0.6829 B rise=0.5462 at t=32 (decay tau=16 frames) |
| G3_peak_suppression | slow_gcamp_ky8_static_dy | residual_peak_dy | 0.162 | 0.000 | **PASS** | M*(Y-B) at observed center t=32 |

说明: `w_ratio` 为目标帧稳健权重与原始掩码权重比值（`w_spike < w_normal`）；`M*(Y-B)` 在瞬态观测帧保留完整峰。


## 额外覆盖 — 边界/裁剪/翻转/无支持列/速度/梯度

| gate | case | stat | value | threshold | result | detail |
|---|---|---|---|---|---|---|
| G4_extra | boundary_ky2_psis | max_abs_delta_B_boundary | 0.000 | 0.000 | **PASS** | finite=True dB(t=0)=0.0e+00 dB(t=T-1)=0.0e+00 |
| G4_extra | boundary_ky2_static | max_abs_delta_B_boundary | 0.000 | 0.000 | **PASS** | finite=True dB(t=0)=0.0e+00 dB(t=T-1)=0.0e+00 |
| G4_extra | boundary_ky4_psis | max_abs_delta_B_boundary | 0.000 | 0.000 | **PASS** | finite=True dB(t=0)=0.0e+00 dB(t=T-1)=0.0e+00 |
| G4_extra | boundary_ky4_static | max_abs_delta_B_boundary | 0.000 | 0.000 | **PASS** | finite=True dB(t=0)=0.0e+00 dB(t=T-1)=0.0e+00 |
| G4_extra | boundary_ky8_psis | max_abs_delta_B_boundary | 0.000 | 0.000 | **PASS** | finite=True dB(t=0)=0.0e+00 dB(t=T-1)=0.0e+00 |
| G4_extra | boundary_ky8_static | max_abs_delta_B_boundary | 0.000 | 0.000 | **PASS** | finite=True dB(t=0)=0.0e+00 dB(t=T-1)=0.0e+00 |
| G4_extra | crop_time_slice_interior | max_abs_delta_B_center_frame | 0.000 | 0.000 | **PASS** | t=12..52 crop vs full, center t=30 compared (halo r=18 identical) |
| G4_extra | odd_spatial_shape_33x35 | finite_and_shape | 0.000 | 0.000 | **PASS** | shape=(1, 1, 64, 33, 35) |
| G4_extra | flip_Y_equivariance | max_abs_delta_B_flip | 0.000 | 0.000 | **PASS** | B(flip(y,m)) == flip(B(y,m)); max diff 0.00e+00 |
| G4_extra | flip_X_equivariance | max_abs_delta_B_flip | 0.000 | 0.000 | **PASS** | B(flip(y,m)) == flip(B(y,m)); max diff 0.00e+00 |
| G4_extra | unsupported_columns_zero_and_flagged | max_abs_B_unsupported | 0.000 | 0.000 | **PASS** | entire-column unsupported x<4: all fallback_mask=True=True max|B|=0.0e+00 |
| G4_extra | never_observed_pixel_spatial_interp | finite_flag | 0.000 | 0.000 | **PASS** | rows 0..3 (never observed across t) spatially interpolated from supported rows; finite=True |
| G4_extra | StrictLOOAnchor_v2_matches_generic_v2 | max_abs_delta_parity | 0.000 | 0.000 | **PASS** | StrictLOOAnchor(anchor_version='v2_r6_temporal_loo') delegates bit-for-bit |
| G4_extra | nonfinite_unobserved_inputs_sanitized | finite_output_flag | 0.000 | 0.000 | **PASS** | unobserved NaN/Inf sanitized by mask multiplication |
| G4_extra | cpu_speed_64x128x128 | median_ms | 311.733 |  | **PASS** | v1=166.4ms v2_p1=311.7ms v2_p2=469.5ms (CPU, OMP=8, 64x128x128, 3 repeats mean) |
| G4_extra | T1R_forward_backward_grads | grad_finite_flag | 0.000 | 0.000 | **PASS** | grad_finite=True dino_no_grad=True anchor_no_grad=True baseline_requires_grad=False anchor_keys=True trainable_params=1816755 |
| G4_extra | T2R_forward_backward_grads | grad_finite_flag | 0.000 | 0.000 | **PASS** | grad_finite=True dino_no_grad=True anchor_no_grad=True baseline_requires_grad=False anchor_keys=True trainable_params=1817701 |
| G4_extra | T1R_T2R_param_budget | rel_param_diff_pct | 0.052 | 5.000 | **PASS** | T1R=1816755 T2R=1817701 (+0.05%) |
| G4_extra | static_y_linear_interp_exact | abs_interp_err | 0.000 | 0.000 | **PASS** | row2 got=0.225000 exp=0.225000; row3 got=0.237500 exp=0.237500 |
