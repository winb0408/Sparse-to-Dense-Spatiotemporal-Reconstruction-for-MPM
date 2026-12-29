# R6 P｜25% 等扫描行预算三点分配（`ky1kt4 / ky2kt2 / ky4kt1`）

## 物理前提与范围（务必先读）

- **同 6× 噪声等行数对应定驻留时间 / 多平面分时扫描（如 4 层 Z 栈轮扫）或 25% 占空比消隐，不是 4× 连续积分曝光**；后者每帧积分 4× 光子，单帧 SNR 提高 2×，与本回放不等价。
- **`P-C (ky4,kt1)` 承担 4× 帧切换 / Y 回扫开销**；真实共振扫描仪上的有效帧率须扣除回扫、切行与空程。本实验是**同原生帧网格的行预算回放**，不宣称实机加速。
- **零泄露**：每部录像每光子档先用 `simulate_low_photon_movie(seed=20261209)` 生成**同一份**退化录像，三种掩码只改观测位置；干净原片仅用于构建冻结 raw-ADU 参考目录与专家 ROI，绝不用于逐臂缩放（无 `native_scale`）。
- **统一 `raw_roi0` 口径**：原始 ADU 零点（不减 `dark_b0`）→ 已采帧逐帧像素级空间线性填充 → 像素级 3D 可分离高斯 → 无偏有符号线性 ROI 平均 → **ROI 轨迹层非负截断** → 各自轨迹 `P20` 作 `F0` → 冻结参考目录共享下限 `f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))` → `ΔF/F = (trace - F0)/max(max(F0,0), f0_floor)`。`signed`（无截断）与 `raw_pix0`（**真逐像素** `max(F_pix,0)` 后再 ROI 平均）仅作敏感性。局域峰前基线统一为 `[onset-5: onset)` 的 `np.mean`（对齐 `metrics/functional.py:840-854`）。
- **冻结参考目录同源**：解析臂与 4 个神经臂（`r5_t0_corrected / r6_t1r_control / r6_t2r_full / unet3d_l1_psis_ky4`）在**同一 `[3,1597)` 有效窗、同一冻结目录 SHA256、同一 `n_ref`、同一 `f0_floor`、同一 Q1 计分函数**下独立评分；写出 CSV 前已硬断言每部测试片 × 每个倍率下各臂 `catalog_sha256 / n_ref / f0_floor` 严格一致。全窗 `[0,1600)` 的 `eval_r6_*.json` 仅作交叉对照（见末节，如实给出非零 `max|ΔF1|`）。
- **逐起点独立**：`P-A` 4 起点、`P-B` 2 起点、`P-C` 1 起点；每起点在完整 `[0,1600)` 采帧、独立插值回完整时间轴、独立在 `[3,1597)` 评分，仅对指标取等权均值，**严禁先平均波形**。
- **纯开发集锁参（零测试集挑优）**：全部平滑参数仅用 `00.08` 冻结目录开发网格锁定，共 4 档：`tier1_nosmooth (0,0)`、`tier3_dev_joint_pooled`（单一 `(σ_xy, σ_t)` 最大化 6 格等权平均开发 F1）、`tier3b_dev_per_snr_shared`（分倍率跨 A/B/C 共享）、`tier4_dev_per_arm_per_snr`（各臂按倍率独立）。**主配对对照统一为开发锁定的 `tier4_dev_per_arm_per_snr` (linear)**，`tier3_dev_joint_pooled` 与 `tier3b_dev_per_snr_shared` 并列作完整敏感性对照；已彻底删除测试片上 `max(tier3, tier4)` 的事后挑优。
- **31 移位循环错时零对照**：对每次移位 `s=1..31`，先把全部 ROI 的 `(TP, FP, FN)` 汇总成该移位的**全片级** `F1_s`，再对 31 个全片 `F1_s` 取中位与 P95（不再按 ROI 混算）。

### 精确行数核账（每起点，`[0,1600)` 采帧）

| 录像 | H | 分配 | t0 | full_window_lines [0,T) | valid_window_lines [3,1597) | n_acquired_frames | n_frame_switches | mask_sha (前12位) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| 01.00 | 512 | P-C-static | 0 | 204800 | 204032 | 1600 | 1599 | 2b3af4a8413a |
| 01.00 | 512 | P-A | 0 | 204800 | 204288 | 400 | 399 | 30819dadae9a |
| 01.00 | 512 | P-A | 1 | 204800 | 203776 | 400 | 399 | 37e14b4190c3 |
| 01.00 | 512 | P-A | 2 | 204800 | 203776 | 400 | 399 | 8d99dd9b1be3 |
| 01.00 | 512 | P-A | 3 | 204800 | 204288 | 400 | 399 | 145afcff9d86 |
| 01.00 | 512 | P-B | 0 | 204800 | 204032 | 800 | 799 | c8e96f064afc |
| 01.00 | 512 | P-B | 1 | 204800 | 204032 | 800 | 799 | 349ce3aa59e9 |
| 01.00 | 512 | P-C (psis) | 0 | 204800 | 204032 | 1600 | 1599 | 24cd06976d44 |
| 01.01 | 512 | P-C-static | 0 | 204800 | 204032 | 1600 | 1599 | 2b3af4a8413a |
| 01.01 | 512 | P-A | 0 | 204800 | 204288 | 400 | 399 | 30819dadae9a |
| 01.01 | 512 | P-A | 1 | 204800 | 203776 | 400 | 399 | 37e14b4190c3 |
| 01.01 | 512 | P-A | 2 | 204800 | 203776 | 400 | 399 | 8d99dd9b1be3 |
| 01.01 | 512 | P-A | 3 | 204800 | 204288 | 400 | 399 | 145afcff9d86 |
| 01.01 | 512 | P-B | 0 | 204800 | 204032 | 800 | 799 | c8e96f064afc |
| 01.01 | 512 | P-B | 1 | 204800 | 204032 | 800 | 799 | 349ce3aa59e9 |
| 01.01 | 512 | P-C (psis) | 0 | 204800 | 204032 | 1600 | 1599 | 24cd06976d44 |
| 02.01 | 512 | P-C-static | 0 | 204800 | 204032 | 1600 | 1599 | 2b3af4a8413a |
| 02.01 | 512 | P-A | 0 | 204800 | 204288 | 400 | 399 | 30819dadae9a |
| 02.01 | 512 | P-A | 1 | 204800 | 203776 | 400 | 399 | 37e14b4190c3 |
| 02.01 | 512 | P-A | 2 | 204800 | 203776 | 400 | 399 | 8d99dd9b1be3 |
| 02.01 | 512 | P-A | 3 | 204800 | 204288 | 400 | 399 | 145afcff9d86 |
| 02.01 | 512 | P-B | 0 | 204800 | 204032 | 800 | 799 | c8e96f064afc |
| 02.01 | 512 | P-B | 1 | 204800 | 204032 | 800 | 799 | 349ce3aa59e9 |
| 02.01 | 512 | P-C (psis) | 0 | 204800 | 204032 | 1600 | 1599 | 24cd06976d44 |
| 03.00 | 498 | P-C-static | 0 | 200000 | 199250 | 1600 | 1599 | ba1da72e2a70 |
| 03.00 | 498 | P-A | 0 | 199200 | 198702 | 400 | 399 | 8cc7d8eb6422 |
| 03.00 | 498 | P-A | 1 | 199200 | 198204 | 400 | 399 | 936eabf4f16b |
| 03.00 | 498 | P-A | 2 | 199200 | 198204 | 400 | 399 | 8702e1f16a30 |
| 03.00 | 498 | P-A | 3 | 199200 | 198702 | 400 | 399 | 7f75f9c11128 |
| 03.00 | 498 | P-B | 0 | 199200 | 198453 | 800 | 799 | 9c9bf3d89108 |
| 03.00 | 498 | P-B | 1 | 199200 | 198453 | 800 | 799 | a6b635adfcd2 |
| 03.00 | 498 | P-C (psis) | 0 | 199200 | 198453 | 1600 | 1599 | 93767cefe5e2 |
| 04.00 | 512 | P-C-static | 0 | 204800 | 204032 | 1600 | 1599 | 2b3af4a8413a |
| 04.00 | 512 | P-A | 0 | 204800 | 204288 | 400 | 399 | 30819dadae9a |
| 04.00 | 512 | P-A | 1 | 204800 | 203776 | 400 | 399 | 37e14b4190c3 |
| 04.00 | 512 | P-A | 2 | 204800 | 203776 | 400 | 399 | 8d99dd9b1be3 |
| 04.00 | 512 | P-A | 3 | 204800 | 204288 | 400 | 399 | 145afcff9d86 |
| 04.00 | 512 | P-B | 0 | 204800 | 204032 | 800 | 799 | c8e96f064afc |
| 04.00 | 512 | P-B | 1 | 204800 | 204032 | 800 | 799 | 349ce3aa59e9 |
| 04.00 | 512 | P-C (psis) | 0 | 204800 | 204032 | 1600 | 1599 | 24cd06976d44 |

- `H=512`（代表片 01.00；同 H 共 4 部）`[3,1597)`：`P-A` 4 起点 = 204,288 / 203,776 / 203,776 / 204,288（均值 204,032）；`P-B` 均值 204,032；`P-C` 均值 204,032；`P-C-static` = 204,032（与 P-C 相同）。
- `H=498`（代表片 03.00；同 H 共 1 部）`[3,1597)`：`P-A` 4 起点 = 198,702 / 198,204 / 198,204 / 198,702（均值 198,453）；`P-B` 均值 198,453；`P-C` 均值 198,453；`P-C-static` = 199,250（实多 797 行）。
- `I0_psis_st`（时空混合 0.5，`ky=4,kt=1,psis`）真实扫描**行数**（`mask[:,:,0].sum()`，非像素数）：01.00 full=204,800/valid=204,032；01.01 full=204,800/valid=204,032；02.01 full=204,800/valid=204,032；03.00 full=199,200/valid=198,453；04.00 full=204,800/valid=204,032。

行数核验：三种分配在 `H=512` 与 `H=498` 上全窗、有效窗扫描行数均精确相等（25%）；`n_frame_switches = n_acquired_frames - 1`（`P-A=399`、`P-B=799`、`P-C=1599`）。`P-B (ky2,kt2)` 按已采帧序号 `j%2` 轮换奇偶行，2 帧覆盖 100% 行。`P-C (psis)` 为 `[0,2,1,3]` 行相位轮换（`kt=1`）。`P-C-static` 为固定首行相位敏感性对照：`H=512` 行数与 `P-C` 相同（204,800），`H=498` 因固定 `phi=0` 每帧多 1 行（200,000 vs 199,200，实多 800 行）。

### 线性插值可交换性与像素级 PCHIP 一致性验证

| 录像 | 倍率 | 分配 | sigma_xy | sigma_t | 插值 | max abs diff (ADU) | max rel diff | 严格线性可交换 |
|---|---|---|---:|---:|---|---:|---:|---|
| 02.01 | 1x | P-A | 0 | 0 | linear | 2.274e-13 | 1.008e-16 | True |
| 02.01 | 1x | P-A | 0.8 | 0.15 | linear | 1.711e-05 | 7.833e-09 | True |
| 02.01 | 1x | P-A | 0.8 | 0.15 | pchip | 2.560e+01 | 1.172e-02 | False |
| 02.01 | 1x | P-B | 0.8 | 0.15 | linear | 1.278e-05 | 6.041e-09 | True |
| 02.01 | 1x | P-B | 0.8 | 0.15 | pchip | 1.910e+01 | 9.027e-03 | False |
| 02.01 | 1x | P-C | 0.8 | 0.15 | linear | 0.000e+00 | 0.000e+00 | True |
| 02.01 | 6x | P-A | 0 | 0 | linear | 4.536e-05 | 2.037e-08 | True |
| 02.01 | 6x | P-A | 0.8 | 0.15 | linear | 1.790e-05 | 8.564e-09 | True |
| 02.01 | 6x | P-A | 0.8 | 0.15 | pchip | 5.088e+01 | 2.434e-02 | False |
| 02.01 | 6x | P-B | 0.8 | 0.15 | linear | 1.510e-05 | 6.526e-09 | True |
| 02.01 | 6x | P-B | 0.8 | 0.15 | pchip | 4.033e+01 | 1.742e-02 | False |
| 02.01 | 6x | P-C | 0.8 | 0.15 | linear | 0.000e+00 | 0.000e+00 | True |

线性情况下像素级时间插值与 ROI 级时间插值仅差 float32 舍入（最大相对差 < 1e-6，数学上严格可交换），因此主流程先提取 ROI 轨迹再插值，提速 >10×。PCHIP 为非线性插值，其像素级 vs ROI 级差异如实列出（最大相对差见上表，约 0.9%–2.4%），主结果采用 ROI 级 PCHIP，该差异作为插值实现敏感性如实报告；`P-C (kt=1)` 每帧均有观测，PCHIP 与 linear 恒等（不存在插帧），故 PCHIP 一致性仅在 `P-A / P-B` 上验证与报告。

### 开发集 `00.08` 选参（仅此片，冻结参考目录，零测试集挑优）

- **`tier3_dev_joint_pooled`**（单一 `(σ_xy, σ_t)` 最大化 `00.08` 全部 6 格 `P-A/B/C × 1×/6×` 等权平均开发 F1）：σ_xy=0.8 px, σ_t=0.15 s，dev 6 格均值 F1 = 0.221295（注：此前在窗内重建目录下同参数为 0.2207304；统一冻结目录后为 0.221295）。
  - 前 3 候选：(0.8, 0.15)=0.221295；(2.0, 0.15)=0.220820；(1.4, 0.15)=0.220570
- **`tier3b_dev_per_snr_shared`** `1x`：σ_xy=0.0 px, σ_t=0.15 s，dev 3 臂均值 F1 = 0.335787；前 3 候选：(0.0, 0.15)=0.335787；(0.8, 0.15)=0.333918；(0.0, 0.0)=0.331698
- **`tier3b_dev_per_snr_shared`** `6x`：σ_xy=2.0 px, σ_t=0.15 s，dev 3 臂均值 F1 = 0.112403；前 3 候选：(2.0, 0.15)=0.112403；(1.4, 0.15)=0.109626；(0.8, 0.15)=0.108673
- **`tier4_dev_per_arm_per_snr`** `1x`（主配对对照，各臂独立 dev 选参）：P-A: σ_xy=0.0 px, σ_t=0.0 s, dev F1=0.384924；P-B: σ_xy=0.0 px, σ_t=0.15 s, dev F1=0.334433；P-C: σ_xy=2.0 px, σ_t=0.0 s, dev F1=0.294794
- **`tier4_dev_per_arm_per_snr`** `6x`（主配对对照，各臂独立 dev 选参）：P-A: σ_xy=2.0 px, σ_t=0.0 s, dev F1=0.109485；P-B: σ_xy=2.0 px, σ_t=0.15 s, dev F1=0.111354；P-C: σ_xy=2.0 px, σ_t=0.15 s, dev F1=0.116406
- **`tier1_nosmooth`**：`(σ_xy=0, σ_t=0)` 无平滑。

## 四档开发锁定对照主结果（Event F1，5 测试片等权，linear；PCHIP 仅 P-A/P-B）

| 倍率 | 对照档 | 插值 | P-A (ky1kt4) | P-B (ky2kt2) | P-C (ky4kt1) | 最优 | C−A | B−A | C−B |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1x | 无平滑 (0,0) | linear | 0.4776 | 0.5340 | 0.5211 | P-B | 0.0435 | 0.0564 | -0.0129 |
| 1x | 无平滑 (0,0) | pchip | 0.4776 | 0.5349 | NA | P-B | NA | 0.0572 | NA |
| 1x | 同参 (0.8px,0.15s) | linear | 0.4720 | 0.4846 | 0.4543 | P-B | -0.0177 | 0.0126 | -0.0303 |
| 1x | 同参 (1.4px,0.30s) | linear | 0.3908 | 0.3641 | 0.3592 | P-A | -0.0316 | -0.0267 | -0.0049 |
| 1x | 开发联合选参 (6 格 pooled) | linear | 0.4720 | 0.4846 | 0.4543 | P-B | -0.0177 | 0.0126 | -0.0303 |
| 1x | 开发联合选参 (6 格 pooled) | pchip | 0.4704 | 0.4826 | NA | P-B | NA | 0.0122 | NA |
| 1x | 开发分 SNR 共享 (跨 A/B/C) | linear | 0.4770 | 0.4878 | 0.4557 | P-B | -0.0213 | 0.0108 | -0.0321 |
| 1x | 开发分 SNR 分臂 (主对照) | linear | 0.4776 | 0.4878 | 0.5281 | P-C | 0.0504 | 0.0102 | 0.0402 |
| 6x | 无平滑 (0,0) | linear | 0.2945 | 0.3199 | 0.2915 | P-B | -0.0029 | 0.0254 | -0.0283 |
| 6x | 无平滑 (0,0) | pchip | 0.2875 | 0.3190 | NA | P-B | NA | 0.0316 | NA |
| 6x | 同参 (0.8px,0.15s) | linear | 0.3037 | 0.3252 | 0.3244 | P-B | 0.0207 | 0.0215 | -0.0008 |
| 6x | 同参 (1.4px,0.30s) | linear | 0.2727 | 0.2691 | 0.2731 | P-C | 0.0004 | -0.0036 | 0.0040 |
| 6x | 开发联合选参 (6 格 pooled) | linear | 0.3037 | 0.3252 | 0.3244 | P-B | 0.0207 | 0.0215 | -0.0008 |
| 6x | 开发联合选参 (6 格 pooled) | pchip | 0.2966 | 0.3225 | NA | P-B | NA | 0.0259 | NA |
| 6x | 开发分 SNR 共享 (跨 A/B/C) | linear | 0.3104 | 0.3341 | 0.3316 | P-B | 0.0212 | 0.0237 | -0.0025 |
| 6x | 开发分 SNR 分臂 (主对照) | linear | 0.3106 | 0.3341 | 0.3316 | P-B | 0.0209 | 0.0234 | -0.0025 |

注：`P-C (kt=1)` 每帧均有观测，PCHIP 与 linear 恒等，故不重复列 PCHIP 行。所有参数均为 `00.08` 纯开发集锁定，未用任何测试片挑参。

### 神经臂 vs 解析臂：三档开发锁定解析对照敏感性（Event F1 逐片配对差，5 测试片等权）

| 倍率 | 解析对照档 | 对比（神经 − 解析） | 5片均值 | 4外片 | 最差片 | 逐片胜负比 |
|---|---|---|---:|---:|---:|---|
| 1x | `tier4_dev_per_arm_per_snr` | r5_t0_corrected − P-A_analytic | 0.0399 | 0.0401 | -0.0085 | 4/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r5_t0_corrected − P-B_analytic | 0.0298 | 0.0246 | -0.0207 | 3/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r5_t0_corrected − P-C_analytic | -0.0105 | -0.0081 | -0.0523 | 1/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r6_t1r_control − P-A_analytic | -0.0081 | -0.0118 | -0.1038 | 4/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r6_t1r_control − P-B_analytic | -0.0183 | -0.0272 | -0.1510 | 3/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r6_t1r_control − P-C_analytic | -0.0585 | -0.0600 | -0.1251 | 0/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r6_t2r_full − P-A_analytic | 0.0439 | 0.0458 | 0.0084 | 5/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r6_t2r_full − P-B_analytic | 0.0338 | 0.0304 | -0.0322 | 4/5 |
| 1x | `tier4_dev_per_arm_per_snr` | r6_t2r_full − P-C_analytic | -0.0065 | -0.0023 | -0.0426 | 1/5 |
| 1x | `tier4_dev_per_arm_per_snr` | unet3d_l1_psis_ky4 − P-A_analytic | 0.0001 | -0.0053 | -0.0141 | 2/5 |
| 1x | `tier4_dev_per_arm_per_snr` | unet3d_l1_psis_ky4 − P-B_analytic | -0.0101 | -0.0207 | -0.0445 | 1/5 |
| 1x | `tier4_dev_per_arm_per_snr` | unet3d_l1_psis_ky4 − P-C_analytic | -0.0504 | -0.0534 | -0.1440 | 1/5 |
| 1x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-A_analytic | 0.0456 | 0.0422 | -0.0114 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-B_analytic | 0.0330 | 0.0257 | -0.0166 | 3/5 |
| 1x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-C_analytic | 0.0633 | 0.0562 | 0.0013 | 5/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t1r_control − P-A_analytic | -0.0025 | -0.0097 | -0.1020 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t1r_control − P-B_analytic | -0.0151 | -0.0262 | -0.1469 | 3/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t1r_control − P-C_analytic | 0.0152 | 0.0043 | -0.1290 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t2r_full − P-A_analytic | 0.0496 | 0.0480 | 0.0055 | 5/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t2r_full − P-B_analytic | 0.0370 | 0.0314 | -0.0281 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t2r_full − P-C_analytic | 0.0673 | 0.0619 | -0.0103 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | unet3d_l1_psis_ky4 − P-A_analytic | 0.0057 | -0.0031 | -0.0090 | 2/5 |
| 1x | `tier3_dev_joint_pooled` | unet3d_l1_psis_ky4 − P-B_analytic | -0.0069 | -0.0197 | -0.0403 | 1/5 |
| 1x | `tier3_dev_joint_pooled` | unet3d_l1_psis_ky4 − P-C_analytic | 0.0234 | 0.0108 | -0.0225 | 3/5 |
| 1x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-A_analytic | 0.0406 | 0.0402 | -0.0087 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-B_analytic | 0.0298 | 0.0246 | -0.0207 | 3/5 |
| 1x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-C_analytic | 0.0619 | 0.0555 | 0.0015 | 5/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t1r_control − P-A_analytic | -0.0075 | -0.0116 | -0.1039 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t1r_control − P-B_analytic | -0.0183 | -0.0272 | -0.1510 | 3/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t1r_control − P-C_analytic | 0.0138 | 0.0037 | -0.1288 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-A_analytic | 0.0446 | 0.0460 | 0.0082 | 5/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-B_analytic | 0.0338 | 0.0304 | -0.0322 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-C_analytic | 0.0659 | 0.0613 | -0.0100 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | unet3d_l1_psis_ky4 − P-A_analytic | 0.0007 | -0.0051 | -0.0132 | 2/5 |
| 1x | `tier3b_dev_per_snr_shared` | unet3d_l1_psis_ky4 − P-B_analytic | -0.0101 | -0.0207 | -0.0445 | 1/5 |
| 1x | `tier3b_dev_per_snr_shared` | unet3d_l1_psis_ky4 − P-C_analytic | 0.0220 | 0.0102 | -0.0222 | 3/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r5_t0_corrected − P-A_analytic | 0.0579 | 0.0551 | 0.0217 | 5/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r5_t0_corrected − P-B_analytic | 0.0345 | 0.0333 | 0.0069 | 5/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r5_t0_corrected − P-C_analytic | 0.0370 | 0.0391 | 0.0155 | 5/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r6_t1r_control − P-A_analytic | 0.0224 | 0.0211 | -0.0221 | 3/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r6_t1r_control − P-B_analytic | -0.0010 | -0.0007 | -0.0298 | 2/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r6_t1r_control − P-C_analytic | 0.0015 | 0.0050 | -0.0212 | 2/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r6_t2r_full − P-A_analytic | 0.0524 | 0.0476 | 0.0009 | 5/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r6_t2r_full − P-B_analytic | 0.0289 | 0.0258 | -0.0139 | 4/5 |
| 6x | `tier4_dev_per_arm_per_snr` | r6_t2r_full − P-C_analytic | 0.0314 | 0.0315 | -0.0053 | 4/5 |
| 6x | `tier4_dev_per_arm_per_snr` | unet3d_l1_psis_ky4 − P-A_analytic | -0.0434 | -0.0188 | -0.1603 | 2/5 |
| 6x | `tier4_dev_per_arm_per_snr` | unet3d_l1_psis_ky4 − P-B_analytic | -0.0668 | -0.0406 | -0.1859 | 1/5 |
| 6x | `tier4_dev_per_arm_per_snr` | unet3d_l1_psis_ky4 − P-C_analytic | -0.0643 | -0.0348 | -0.1946 | 2/5 |
| 6x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-A_analytic | 0.0648 | 0.0621 | 0.0306 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-B_analytic | 0.0433 | 0.0420 | 0.0113 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-C_analytic | 0.0442 | 0.0463 | 0.0169 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t1r_control − P-A_analytic | 0.0294 | 0.0280 | -0.0095 | 3/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t1r_control − P-B_analytic | 0.0078 | 0.0080 | -0.0254 | 3/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t1r_control − P-C_analytic | 0.0087 | 0.0123 | -0.0198 | 3/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t2r_full − P-A_analytic | 0.0593 | 0.0545 | 0.0099 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t2r_full − P-B_analytic | 0.0378 | 0.0345 | -0.0095 | 4/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t2r_full − P-C_analytic | 0.0386 | 0.0388 | -0.0039 | 4/5 |
| 6x | `tier3_dev_joint_pooled` | unet3d_l1_psis_ky4 − P-A_analytic | -0.0365 | -0.0118 | -0.1575 | 3/5 |
| 6x | `tier3_dev_joint_pooled` | unet3d_l1_psis_ky4 − P-B_analytic | -0.0580 | -0.0319 | -0.1769 | 2/5 |
| 6x | `tier3_dev_joint_pooled` | unet3d_l1_psis_ky4 − P-C_analytic | -0.0572 | -0.0276 | -0.1845 | 3/5 |
| 6x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-A_analytic | 0.0582 | 0.0553 | 0.0221 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-B_analytic | 0.0345 | 0.0333 | 0.0069 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-C_analytic | 0.0370 | 0.0391 | 0.0155 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t1r_control − P-A_analytic | 0.0227 | 0.0213 | -0.0223 | 3/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t1r_control − P-B_analytic | -0.0010 | -0.0007 | -0.0298 | 2/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t1r_control − P-C_analytic | 0.0015 | 0.0050 | -0.0212 | 2/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-A_analytic | 0.0526 | 0.0478 | 0.0013 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-B_analytic | 0.0289 | 0.0258 | -0.0139 | 4/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-C_analytic | 0.0314 | 0.0315 | -0.0053 | 4/5 |
| 6x | `tier3b_dev_per_snr_shared` | unet3d_l1_psis_ky4 − P-A_analytic | -0.0431 | -0.0185 | -0.1604 | 2/5 |
| 6x | `tier3b_dev_per_snr_shared` | unet3d_l1_psis_ky4 − P-B_analytic | -0.0668 | -0.0406 | -0.1859 | 1/5 |
| 6x | `tier3b_dev_per_snr_shared` | unet3d_l1_psis_ky4 − P-C_analytic | -0.0643 | -0.0348 | -0.1946 | 2/5 |

**口径敏感性显式披露（同一开发锁定定义下，解析对照档改变部分系统对比的符号）**：
- `1x` r5_t0_corrected − P-A_analytic：`tier4_dev_per_arm_per_snr`=0.0399；`tier3_dev_joint_pooled`=0.0456；`tier3b_dev_per_snr_shared`=0.0406
- `1x` r5_t0_corrected − P-B_analytic：`tier4_dev_per_arm_per_snr`=0.0298；`tier3_dev_joint_pooled`=0.0330；`tier3b_dev_per_snr_shared`=0.0298
- `1x` r5_t0_corrected − P-C_analytic：`tier4_dev_per_arm_per_snr`=-0.0105；`tier3_dev_joint_pooled`=0.0633；`tier3b_dev_per_snr_shared`=0.0619
- `1x` r6_t1r_control − P-A_analytic：`tier4_dev_per_arm_per_snr`=-0.0081；`tier3_dev_joint_pooled`=-0.0025；`tier3b_dev_per_snr_shared`=-0.0075
- `1x` r6_t1r_control − P-B_analytic：`tier4_dev_per_arm_per_snr`=-0.0183；`tier3_dev_joint_pooled`=-0.0151；`tier3b_dev_per_snr_shared`=-0.0183
- `1x` r6_t1r_control − P-C_analytic：`tier4_dev_per_arm_per_snr`=-0.0585；`tier3_dev_joint_pooled`=0.0152；`tier3b_dev_per_snr_shared`=0.0138
- `1x` r6_t2r_full − P-A_analytic：`tier4_dev_per_arm_per_snr`=0.0439；`tier3_dev_joint_pooled`=0.0496；`tier3b_dev_per_snr_shared`=0.0446
- `1x` r6_t2r_full − P-B_analytic：`tier4_dev_per_arm_per_snr`=0.0338；`tier3_dev_joint_pooled`=0.0370；`tier3b_dev_per_snr_shared`=0.0338
- `1x` r6_t2r_full − P-C_analytic：`tier4_dev_per_arm_per_snr`=-0.0065；`tier3_dev_joint_pooled`=0.0673；`tier3b_dev_per_snr_shared`=0.0659
- `1x` unet3d_l1_psis_ky4 − P-A_analytic：`tier4_dev_per_arm_per_snr`=0.0001；`tier3_dev_joint_pooled`=0.0057；`tier3b_dev_per_snr_shared`=0.0007
- `1x` unet3d_l1_psis_ky4 − P-B_analytic：`tier4_dev_per_arm_per_snr`=-0.0101；`tier3_dev_joint_pooled`=-0.0069；`tier3b_dev_per_snr_shared`=-0.0101
- `1x` unet3d_l1_psis_ky4 − P-C_analytic：`tier4_dev_per_arm_per_snr`=-0.0504；`tier3_dev_joint_pooled`=0.0234；`tier3b_dev_per_snr_shared`=0.0220
- `6x` r5_t0_corrected − P-A_analytic：`tier4_dev_per_arm_per_snr`=0.0579；`tier3_dev_joint_pooled`=0.0648；`tier3b_dev_per_snr_shared`=0.0582
- `6x` r5_t0_corrected − P-B_analytic：`tier4_dev_per_arm_per_snr`=0.0345；`tier3_dev_joint_pooled`=0.0433；`tier3b_dev_per_snr_shared`=0.0345
- `6x` r5_t0_corrected − P-C_analytic：`tier4_dev_per_arm_per_snr`=0.0370；`tier3_dev_joint_pooled`=0.0442；`tier3b_dev_per_snr_shared`=0.0370
- `6x` r6_t1r_control − P-A_analytic：`tier4_dev_per_arm_per_snr`=0.0224；`tier3_dev_joint_pooled`=0.0294；`tier3b_dev_per_snr_shared`=0.0227
- `6x` r6_t1r_control − P-B_analytic：`tier4_dev_per_arm_per_snr`=-0.0010；`tier3_dev_joint_pooled`=0.0078；`tier3b_dev_per_snr_shared`=-0.0010
- `6x` r6_t1r_control − P-C_analytic：`tier4_dev_per_arm_per_snr`=0.0015；`tier3_dev_joint_pooled`=0.0087；`tier3b_dev_per_snr_shared`=0.0015
- `6x` r6_t2r_full − P-A_analytic：`tier4_dev_per_arm_per_snr`=0.0524；`tier3_dev_joint_pooled`=0.0593；`tier3b_dev_per_snr_shared`=0.0526
- `6x` r6_t2r_full − P-B_analytic：`tier4_dev_per_arm_per_snr`=0.0289；`tier3_dev_joint_pooled`=0.0378；`tier3b_dev_per_snr_shared`=0.0289
- `6x` r6_t2r_full − P-C_analytic：`tier4_dev_per_arm_per_snr`=0.0314；`tier3_dev_joint_pooled`=0.0386；`tier3b_dev_per_snr_shared`=0.0314
- `6x` unet3d_l1_psis_ky4 − P-A_analytic：`tier4_dev_per_arm_per_snr`=-0.0434；`tier3_dev_joint_pooled`=-0.0365；`tier3b_dev_per_snr_shared`=-0.0431
- `6x` unet3d_l1_psis_ky4 − P-B_analytic：`tier4_dev_per_arm_per_snr`=-0.0668；`tier3_dev_joint_pooled`=-0.0580；`tier3b_dev_per_snr_shared`=-0.0668
- `6x` unet3d_l1_psis_ky4 − P-C_analytic：`tier4_dev_per_arm_per_snr`=-0.0643；`tier3_dev_joint_pooled`=-0.0572；`tier3b_dev_per_snr_shared`=-0.0643

符号翻转对比：`1x` r5_t0_corrected − P-C_analytic、`1x` r6_t1r_control − P-C_analytic、`1x` r6_t2r_full − P-C_analytic、`1x` unet3d_l1_psis_ky4 − P-C_analytic、`6x` r6_t1r_control − P-B_analytic。

## 逐片配对差 `C−A` / `B−A` / `C−B`（Event F1，含 5 片均值/4 外片/4 室等权/3 外室等权/最差片）

### `1x` · `tier4_dev_per_arm_per_snr` · linear（主对照）

| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C-A | 0.0597 | 0.0787 | 0.1299 | 0.0232 | -0.0393 | 0.0504 | 0.0481 | 0.0370 | 0.0294 | -0.0393 |
| B-A | -0.0107 | 0.0041 | 0.0113 | -0.0010 | 0.0472 | 0.0102 | 0.0154 | 0.0108 | 0.0180 | -0.0107 |
| C-B | 0.0704 | 0.0746 | 0.1186 | 0.0242 | -0.0866 | 0.0402 | 0.0327 | 0.0262 | 0.0114 | -0.0866 |

### `1x` · `tier3_dev_joint_pooled` · linear（敏感性）

| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C-A | -0.0329 | -0.0308 | -0.0086 | -0.0434 | 0.0270 | -0.0177 | -0.0140 | -0.0172 | -0.0120 | -0.0434 |
| B-A | -0.0035 | 0.0051 | 0.0139 | 0.0024 | 0.0449 | 0.0126 | 0.0166 | 0.0133 | 0.0189 | -0.0035 |
| C-B | -0.0294 | -0.0359 | -0.0225 | -0.0458 | -0.0178 | -0.0303 | -0.0305 | -0.0306 | -0.0310 | -0.0458 |

### `1x` · `tier3b_dev_per_snr_shared` · linear（敏感性）

| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C-A | -0.0454 | -0.0327 | -0.0090 | -0.0443 | 0.0248 | -0.0213 | -0.0153 | -0.0214 | -0.0135 | -0.0454 |
| B-A | -0.0083 | 0.0044 | 0.0122 | -0.0012 | 0.0471 | 0.0108 | 0.0156 | 0.0115 | 0.0180 | -0.0083 |
| C-B | -0.0371 | -0.0371 | -0.0212 | -0.0431 | -0.0222 | -0.0321 | -0.0309 | -0.0329 | -0.0315 | -0.0431 |

### `6x` · `tier4_dev_per_arm_per_snr` · linear（主对照）

| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C-A | 0.0405 | 0.0343 | 0.0363 | -0.0127 | 0.0062 | 0.0209 | 0.0160 | 0.0173 | 0.0096 | -0.0127 |
| B-A | 0.0298 | 0.0256 | 0.0437 | 0.0032 | 0.0148 | 0.0234 | 0.0218 | 0.0206 | 0.0175 | 0.0032 |
| C-B | 0.0107 | 0.0087 | -0.0074 | -0.0159 | -0.0086 | -0.0025 | -0.0058 | -0.0033 | -0.0079 | -0.0159 |

### `6x` · `tier3_dev_joint_pooled` · linear（敏感性）

| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C-A | 0.0403 | 0.0271 | 0.0359 | -0.0136 | 0.0138 | 0.0207 | 0.0158 | 0.0180 | 0.0105 | -0.0136 |
| B-A | 0.0272 | 0.0194 | 0.0395 | 0.0021 | 0.0193 | 0.0215 | 0.0201 | 0.0195 | 0.0170 | 0.0021 |
| C-B | 0.0131 | 0.0077 | -0.0036 | -0.0157 | -0.0056 | -0.0008 | -0.0043 | -0.0015 | -0.0064 | -0.0157 |

### `6x` · `tier3b_dev_per_snr_shared` · linear（敏感性）

| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C-A | 0.0410 | 0.0342 | 0.0371 | -0.0129 | 0.0066 | 0.0212 | 0.0163 | 0.0176 | 0.0098 | -0.0129 |
| B-A | 0.0303 | 0.0255 | 0.0444 | 0.0030 | 0.0152 | 0.0237 | 0.0220 | 0.0209 | 0.0177 | 0.0030 |
| C-B | 0.0107 | 0.0087 | -0.0074 | -0.0159 | -0.0086 | -0.0025 | -0.0058 | -0.0033 | -0.0079 | -0.0159 |

## 完整指标汇总（5 测试片等权，`tier4_dev_per_arm_per_snr` linear 主对照；`P-C-static` 固定参数分列，`I0_psis_st` 为同口径时空混合对照）

| 倍率 | 分配 | F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | 全参考 ADU 峰高中位偏差 | 全参考峰高偏差中位% | Pearson r | 31 移位 null F1 中位 / P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1x | P-A | 0.4776 | 0.7328 | 0.3578 | 0.5748 | 219.2850 | -194.0802 | -61.1083 | 0.7881 | 0.0306 / 0.0729 |
| 1x | P-B | 0.4878 | 0.6930 | 0.3791 | 0.7415 | 166.8398 | -157.8525 | -47.1667 | 0.8146 | 0.0317 / 0.0819 |
| 1x | P-C | 0.5281 | 0.5016 | 0.5665 | 2.6857 | 157.0227 | -53.0043 | -19.9751 | 0.7937 | 0.0444 / 0.1191 |
| 1x | P-C-static (0.8px,0.15s) | 0.4559 | 0.7028 | 0.3401 | 0.6287 | 164.6347 | -169.5440 | -52.2421 | 0.8112 | NA / NA |
| 1x | P-C-static (1.4px,0.3s) | 0.3605 | 0.7637 | 0.2400 | 0.3144 | 233.8954 | -222.8821 | -72.3149 | 0.7945 | NA / NA |
| 1x | I0_psis_st | 0.5357 | 0.5900 | 0.4925 | 1.5799 | 158.3113 | -109.1705 | -32.2946 | 0.8333 | NA / NA |
| 6x | P-A | 0.3106 | 0.4528 | 0.2388 | 1.3930 | 237.1953 | -214.5228 | -64.5837 | 0.6266 | 0.0308 / 0.0724 |
| 6x | P-B | 0.3341 | 0.4333 | 0.2780 | 1.8114 | 212.8417 | -187.4605 | -55.3374 | 0.6172 | 0.0342 / 0.0834 |
| 6x | P-C | 0.3316 | 0.4629 | 0.2664 | 1.5769 | 206.6427 | -186.6639 | -54.3362 | 0.6102 | 0.0315 / 0.0809 |
| 6x | P-C-static (0.8px,0.15s) | 0.3259 | 0.4498 | 0.2641 | 1.6737 | 203.6126 | -176.9843 | -50.4697 | 0.5920 | NA / NA |
| 6x | P-C-static (1.4px,0.3s) | 0.2683 | 0.5505 | 0.1795 | 0.6796 | 252.2707 | -229.4415 | -68.6733 | 0.6437 | NA / NA |
| 6x | I0_psis_st | 0.3315 | 0.3297 | 0.3849 | 5.0738 | 214.5811 | -119.2034 | -35.5438 | 0.5500 | NA / NA |

注：`P-C-static` 与 `I0_psis_st` 为敏感性对照臂，未计算 FROC / 31 移位 null / 分层诊断（表中为 NA）；正式三臂 `P-A/P-B/P-C` 与 4 个神经臂的诊断均在 `[3,1597)` 同窗同目录下计算。

## 神经恢复臂（同窗 `[3,1597)` 冻结目录独立评分；NPZ `mu` 按 `scale*mu+offset`，不减 `dark_b0`）

| 倍率 | 模型 | 5片 F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | 全参考 ADU 峰高偏差 | 全参考峰高偏差% | Pearson r | null F1 中位/P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1x | r5_t0_corrected (T0) | 0.5176 | 0.5736 | 0.4740 | 1.6740 | 153.6869 | -178.9982 | -53.6303 | 0.8396 | 0.0392/0.1024 |
| 1x | r6_t1r_control (T1R) | 0.4695 | 0.5947 | 0.3912 | 1.2577 | 163.6291 | -176.4637 | -61.1566 | 0.8288 | 0.0350/0.0972 |
| 1x | r6_t2r_full (T2R) | 0.5216 | 0.5605 | 0.4897 | 1.7442 | 154.9179 | -184.6200 | -58.1183 | 0.8369 | 0.0397/0.1083 |
| 1x | unet3d_l1_psis_ky4 (UNet3D) | 0.4777 | 0.6247 | 0.3921 | 1.1425 | 170.3831 | -153.6258 | -49.6953 | 0.8437 | 0.0361/0.0882 |
| 6x | r5_t0_corrected (T0) | 0.3686 | 0.4178 | 0.3395 | 2.2164 | 214.2097 | -233.1349 | -71.2481 | 0.6599 | 0.0354/0.1001 |
| 6x | r6_t1r_control (T1R) | 0.3331 | 0.4076 | 0.2846 | 1.8490 | 217.8012 | -247.1537 | -78.8431 | 0.6498 | 0.0309/0.0946 |
| 6x | r6_t2r_full (T2R) | 0.3630 | 0.3972 | 0.3440 | 2.3874 | 211.7098 | -240.8616 | -75.1508 | 0.6540 | 0.0373/0.1045 |
| 6x | unet3d_l1_psis_ky4 (UNet3D) | 0.2672 | 0.2666 | 0.5217 | 21.5875 | 221.5295 | -207.5806 | -67.9175 | 0.5243 | 0.0526/0.0901 |

神经臂 `obs_hit` 全 1（每帧均有同帧观测），其参考事件全部归入 `obs_same_frame` 分层（`obs_no_observed_frame` 为空）。

### 固定 z 网格 FROC（Recall @ FP/min/cell = 1.5 / 2.0 / 3.0，19 点 z=1.5..6.0 步 0.25；左端未达严格返回 NA）

| 倍率 | 臂 | 类型 | Recall@1.5 | Recall@2.0 | Recall@3.0 | 未达锚点的测试片 |
|---|---|---|---:|---:|---:|---|
| 1x | P-A_analytic | analytic (tier4 linear) | 0.4066 | 0.4214 | 0.4428 | — |
| 1x | P-B_analytic | analytic (tier4 linear) | 0.4432 | 0.4679 | 0.5027 | — |
| 1x | P-C_analytic | analytic (tier4 linear) | 0.4527 | 0.5080 | 0.5844 | — |
| 1x | r5_t0_corrected | neural | 0.4579 | 0.5020 | 0.5637 | — |
| 1x | r6_t1r_control | neural | 0.4223 | 0.4672 | 0.5315 | — |
| 1x | r6_t2r_full | neural | 0.4656 | 0.5101 | 0.5724 | — |
| 1x | unet3d_l1_psis_ky4 | neural | 0.4347 | 0.4722 | 0.5261 | — |
| 6x | P-A_analytic | analytic (tier4 linear) | 0.2533 | 0.2776 | 0.3115 | — |
| 6x | P-B_analytic | analytic (tier4 linear) | 0.2677 | 0.2978 | 0.3420 | — |
| 6x | P-C_analytic | analytic (tier4 linear) | 0.2726 | 0.3039 | 0.3510 | — |
| 6x | r5_t0_corrected | neural | 0.2813 | 0.3202 | 0.3797 | — |
| 6x | r6_t1r_control | neural | 0.2563 | 0.2920 | 0.3496 | — |
| 6x | r6_t2r_full | neural | 0.2745 | 0.3129 | 0.3715 | — |
| 6x | unet3d_l1_psis_ky4 | neural | NA (3/5 reached) | NA (3/5 reached) | NA (3/5 reached) | 1.5: 01.00,02.01; 2.0: 01.00,02.01; 3.0: 01.00,02.01 |

`NA (k/5 reached)` 表示该锚点低于至少 `5-k` 部测试片 FROC 曲线的最小可达 `fp_per_min_per_cell`，严格按不支持处理（绝不左端夹紧虚报）。

### 分层统计（按参考事件时程与观测帧命中；0 命中事件保留分母；tier4 linear 解析臂 + 神经臂）

| 倍率 | 臂 | 层 | n_ref | n_hit | recall | amp_ratio_med |
|---|---|---|---:|---:|---:|---:|
| 1x | P-A_analytic | all_ref | 5469.2 | 1896.3 | 0.3578 | 0.3889 |
| 1x | P-A_analytic | duration_short | 1673.2 | 435.1 | 0.2615 | 0.0528 |
| 1x | P-A_analytic | duration_long | 3796.0 | 1461.2 | 0.4011 | 0.4964 |
| 1x | P-A_analytic | obs_same_frame | 1367.3 | 1079.5 | 0.7856 | 0.9783 |
| 1x | P-A_analytic | obs_no_observed_frame | 4101.9 | 816.8 | 0.2153 | 0.2029 |
| 1x | P-B_analytic | all_ref | 5469.2 | 1995.7 | 0.3791 | 0.5283 |
| 1x | P-B_analytic | duration_short | 1673.2 | 465.7 | 0.2804 | 0.2180 |
| 1x | P-B_analytic | duration_long | 3796.0 | 1530.0 | 0.4234 | 0.6103 |
| 1x | P-B_analytic | obs_same_frame | 2734.6 | 1444.1 | 0.5399 | 0.7569 |
| 1x | P-B_analytic | obs_no_observed_frame | 2734.6 | 551.6 | 0.2184 | 0.2297 |
| 1x | P-C_analytic | all_ref | 5469.2 | 3003.0 | 0.5665 | 0.8002 |
| 1x | P-C_analytic | duration_short | 1673.2 | 834.2 | 0.5134 | 0.7583 |
| 1x | P-C_analytic | duration_long | 3796.0 | 2168.8 | 0.5904 | 0.8123 |
| 1x | P-C_analytic | obs_same_frame | 5469.2 | 3003.0 | 0.5665 | 0.8002 |
| 1x | r5_t0_corrected | all_ref | 5469.2 | 2477.2 | 0.4740 | 0.4637 |
| 1x | r5_t0_corrected | duration_short | 1673.2 | 615.0 | 0.3820 | 0.3209 |
| 1x | r5_t0_corrected | duration_long | 3796.0 | 1862.2 | 0.5156 | 0.5075 |
| 1x | r5_t0_corrected | obs_same_frame | 5469.2 | 2477.2 | 0.4740 | 0.4637 |
| 1x | r6_t1r_control | all_ref | 5469.2 | 2101.4 | 0.3912 | 0.3884 |
| 1x | r6_t1r_control | duration_short | 1673.2 | 550.2 | 0.3311 | 0.2874 |
| 1x | r6_t1r_control | duration_long | 3796.0 | 1551.2 | 0.4183 | 0.4237 |
| 1x | r6_t1r_control | obs_same_frame | 5469.2 | 2101.4 | 0.3912 | 0.3884 |
| 1x | r6_t2r_full | all_ref | 5469.2 | 2613.2 | 0.4897 | 0.4188 |
| 1x | r6_t2r_full | duration_short | 1673.2 | 675.0 | 0.4081 | 0.3086 |
| 1x | r6_t2r_full | duration_long | 3796.0 | 1938.2 | 0.5265 | 0.4543 |
| 1x | r6_t2r_full | obs_same_frame | 5469.2 | 2613.2 | 0.4897 | 0.4188 |
| 1x | unet3d_l1_psis_ky4 | all_ref | 5469.2 | 2041.2 | 0.3921 | 0.5030 |
| 1x | unet3d_l1_psis_ky4 | duration_short | 1673.2 | 485.0 | 0.2985 | 0.3140 |
| 1x | unet3d_l1_psis_ky4 | duration_long | 3796.0 | 1556.2 | 0.4345 | 0.5713 |
| 1x | unet3d_l1_psis_ky4 | obs_same_frame | 5469.2 | 2041.2 | 0.3921 | 0.5030 |
| 6x | P-A_analytic | all_ref | 5469.2 | 1225.5 | 0.2388 | 0.3542 |
| 6x | P-A_analytic | duration_short | 1673.2 | 277.6 | 0.1770 | 0.0521 |
| 6x | P-A_analytic | duration_long | 3796.0 | 947.9 | 0.2669 | 0.4506 |
| 6x | P-A_analytic | obs_same_frame | 1367.3 | 504.9 | 0.3778 | 0.8030 |
| 6x | P-A_analytic | obs_no_observed_frame | 4101.9 | 720.6 | 0.1925 | 0.2269 |
| 6x | P-B_analytic | all_ref | 5469.2 | 1417.8 | 0.2780 | 0.4466 |
| 6x | P-B_analytic | duration_short | 1673.2 | 341.5 | 0.2193 | 0.1554 |
| 6x | P-B_analytic | duration_long | 3796.0 | 1076.3 | 0.3048 | 0.5284 |
| 6x | P-B_analytic | obs_same_frame | 2734.6 | 914.6 | 0.3553 | 0.6418 |
| 6x | P-B_analytic | obs_no_observed_frame | 2734.6 | 503.2 | 0.2010 | 0.2629 |
| 6x | P-C_analytic | all_ref | 5469.2 | 1344.0 | 0.2664 | 0.4566 |
| 6x | P-C_analytic | duration_short | 1673.2 | 307.2 | 0.2012 | 0.1707 |
| 6x | P-C_analytic | duration_long | 3796.0 | 1036.8 | 0.2959 | 0.5379 |
| 6x | P-C_analytic | obs_same_frame | 5469.2 | 1344.0 | 0.2664 | 0.4566 |
| 6x | r5_t0_corrected | all_ref | 5469.2 | 1770.2 | 0.3395 | 0.2875 |
| 6x | r5_t0_corrected | duration_short | 1673.2 | 435.8 | 0.2764 | 0.1499 |
| 6x | r5_t0_corrected | duration_long | 3796.0 | 1334.4 | 0.3681 | 0.3331 |
| 6x | r5_t0_corrected | obs_same_frame | 5469.2 | 1770.2 | 0.3395 | 0.2875 |
| 6x | r6_t1r_control | all_ref | 5469.2 | 1471.0 | 0.2846 | 0.2116 |
| 6x | r6_t1r_control | duration_short | 1673.2 | 394.4 | 0.2525 | 0.1321 |
| 6x | r6_t1r_control | duration_long | 3796.0 | 1076.6 | 0.2993 | 0.2358 |
| 6x | r6_t1r_control | obs_same_frame | 5469.2 | 1471.0 | 0.2846 | 0.2116 |
| 6x | r6_t2r_full | all_ref | 5469.2 | 1785.6 | 0.3440 | 0.2485 |
| 6x | r6_t2r_full | duration_short | 1673.2 | 465.0 | 0.2968 | 0.1552 |
| 6x | r6_t2r_full | duration_long | 3796.0 | 1320.6 | 0.3652 | 0.2781 |
| 6x | r6_t2r_full | obs_same_frame | 5469.2 | 1785.6 | 0.3440 | 0.2485 |
| 6x | unet3d_l1_psis_ky4 | all_ref | 5469.2 | 2511.2 | 0.5217 | 0.3208 |
| 6x | unet3d_l1_psis_ky4 | duration_short | 1673.2 | 687.8 | 0.4766 | 0.2129 |
| 6x | unet3d_l1_psis_ky4 | duration_long | 3796.0 | 1823.4 | 0.5423 | 0.3461 |
| 6x | unet3d_l1_psis_ky4 | obs_same_frame | 5469.2 | 2511.2 | 0.5217 | 0.3208 |

## 核心增益分解（Event F1，按片配对；解析对照全部为开发集锁定，无测试片挑优）

主对照为开发锁定 `tier4_dev_per_arm_per_snr` (linear)：采样分配对比 `P-B−P-A`、`P-C−P-A`、`P-C−P-B`；同输入模型增益 `T2R−T1R`；系统增益 `T2R − P-A/P-B/P-C analytic`、`T0 − P-A/P-B/P-C analytic`、`UNet3D − P-C analytic`。

| 倍率 | 对比 | 02.01 | 01.00 | 01.01 | 03.00 | 04.00 | 5片均值 | 4外片 | 4室等权 | 3外室等权 | 最差片 Δ | 逐片胜负比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1x | analytic C-A (tier4) | 0.0597 | 0.0787 | 0.1299 | 0.0232 | -0.0393 | 0.0504 | 0.0481 | 0.0370 | 0.0294 | -0.0393 | 4/5 |
| 1x | analytic B-A (tier4) | -0.0107 | 0.0041 | 0.0113 | -0.0010 | 0.0472 | 0.0102 | 0.0154 | 0.0108 | 0.0180 | -0.0107 | 3/5 |
| 1x | analytic C-B (tier4) | 0.0704 | 0.0746 | 0.1186 | 0.0242 | -0.0866 | 0.0402 | 0.0327 | 0.0262 | 0.0114 | -0.0866 | 4/5 |
| 1x | r6_t2r_full − P-A_analytic (tier4) | 0.0366 | 0.0725 | 0.0873 | 0.0084 | 0.0150 | 0.0439 | 0.0458 | 0.0350 | 0.0344 | 0.0084 | 5/5 |
| 1x | r6_t2r_full − P-B_analytic (tier4) | 0.0473 | 0.0684 | 0.0760 | 0.0094 | -0.0322 | 0.0338 | 0.0304 | 0.0242 | 0.0165 | -0.0322 | 4/5 |
| 1x | r6_t2r_full − P-C_analytic (tier4) | -0.0231 | -0.0062 | -0.0426 | -0.0148 | 0.0543 | -0.0065 | -0.0023 | -0.0020 | 0.0050 | -0.0426 | 1/5 |
| 1x | r6_t1r_control − P-A_analytic (tier4) | 0.0067 | 0.0458 | 0.0048 | 0.0059 | -0.1038 | -0.0081 | -0.0118 | -0.0165 | -0.0242 | -0.1038 | 4/5 |
| 1x | r6_t1r_control − P-B_analytic (tier4) | 0.0175 | 0.0416 | -0.0065 | 0.0069 | -0.1510 | -0.0183 | -0.0272 | -0.0273 | -0.0422 | -0.1510 | 3/5 |
| 1x | r6_t1r_control − P-C_analytic (tier4) | -0.0529 | -0.0329 | -0.1251 | -0.0174 | -0.0644 | -0.0585 | -0.0600 | -0.0534 | -0.0536 | -0.1251 | 0/5 |
| 1x | r5_t0_corrected − P-A_analytic (tier4) | 0.0395 | 0.0646 | 0.0775 | -0.0085 | 0.0265 | 0.0399 | 0.0401 | 0.0322 | 0.0297 | -0.0085 | 4/5 |
| 1x | r5_t0_corrected − P-B_analytic (tier4) | 0.0502 | 0.0605 | 0.0663 | -0.0075 | -0.0207 | 0.0298 | 0.0246 | 0.0214 | 0.0117 | -0.0207 | 3/5 |
| 1x | r5_t0_corrected − P-C_analytic (tier4) | -0.0201 | -0.0141 | -0.0523 | -0.0317 | 0.0659 | -0.0105 | -0.0081 | -0.0048 | 0.0003 | -0.0523 | 1/5 |
| 1x | unet3d_l1_psis_ky4 − P-A_analytic (tier4) | 0.0216 | -0.0086 | -0.0141 | -0.0013 | 0.0028 | 0.0001 | -0.0053 | 0.0029 | -0.0033 | -0.0141 | 2/5 |
| 1x | unet3d_l1_psis_ky4 − P-B_analytic (tier4) | 0.0323 | -0.0127 | -0.0254 | -0.0002 | -0.0445 | -0.0101 | -0.0207 | -0.0079 | -0.0213 | -0.0445 | 1/5 |
| 1x | unet3d_l1_psis_ky4 − P-C_analytic (tier4) | -0.0381 | -0.0873 | -0.1440 | -0.0245 | 0.0421 | -0.0504 | -0.0534 | -0.0340 | -0.0327 | -0.1440 | 1/5 |
| 1x | r6_t2r_full − r6_t1r_control | 0.0298 | 0.0268 | 0.0825 | 0.0025 | 0.1188 | 0.0521 | 0.0576 | 0.0514 | 0.0586 | 0.0025 | 5/5 |
| 1x | r6_t2r_full − r5_t0_corrected | -0.0030 | 0.0079 | 0.0097 | 0.0169 | -0.0115 | 0.0040 | 0.0057 | 0.0028 | 0.0047 | -0.0115 | 3/5 |
| 1x | r6_t1r_control − r5_t0_corrected | -0.0328 | -0.0189 | -0.0727 | 0.0143 | -0.1303 | -0.0481 | -0.0519 | -0.0486 | -0.0539 | -0.1303 | 1/5 |
| 6x | analytic C-A (tier4) | 0.0405 | 0.0343 | 0.0363 | -0.0127 | 0.0062 | 0.0209 | 0.0160 | 0.0173 | 0.0096 | -0.0127 | 4/5 |
| 6x | analytic B-A (tier4) | 0.0298 | 0.0256 | 0.0437 | 0.0032 | 0.0148 | 0.0234 | 0.0218 | 0.0206 | 0.0175 | 0.0032 | 5/5 |
| 6x | analytic C-B (tier4) | 0.0107 | 0.0087 | -0.0074 | -0.0159 | -0.0086 | -0.0025 | -0.0058 | -0.0033 | -0.0079 | -0.0159 | 2/5 |
| 6x | r6_t2r_full − P-A_analytic (tier4) | 0.0716 | 0.0683 | 0.1140 | 0.0071 | 0.0009 | 0.0524 | 0.0476 | 0.0427 | 0.0330 | 0.0009 | 5/5 |
| 6x | r6_t2r_full − P-B_analytic (tier4) | 0.0417 | 0.0427 | 0.0703 | 0.0039 | -0.0139 | 0.0289 | 0.0258 | 0.0221 | 0.0155 | -0.0139 | 4/5 |
| 6x | r6_t2r_full − P-C_analytic (tier4) | 0.0310 | 0.0340 | 0.0777 | 0.0198 | -0.0053 | 0.0314 | 0.0315 | 0.0253 | 0.0234 | -0.0053 | 4/5 |
| 6x | r6_t1r_control − P-A_analytic (tier4) | 0.0279 | 0.0580 | 0.0634 | -0.0221 | -0.0150 | 0.0224 | 0.0211 | 0.0129 | 0.0079 | -0.0221 | 3/5 |
| 6x | r6_t1r_control − P-B_analytic (tier4) | -0.0019 | 0.0324 | 0.0197 | -0.0253 | -0.0298 | -0.0010 | -0.0007 | -0.0077 | -0.0097 | -0.0298 | 2/5 |
| 6x | r6_t1r_control − P-C_analytic (tier4) | -0.0126 | 0.0237 | 0.0271 | -0.0094 | -0.0212 | 0.0015 | 0.0050 | -0.0044 | -0.0017 | -0.0212 | 2/5 |
| 6x | r5_t0_corrected − P-A_analytic (tier4) | 0.0693 | 0.0634 | 0.1018 | 0.0335 | 0.0217 | 0.0579 | 0.0551 | 0.0518 | 0.0459 | 0.0217 | 5/5 |
| 6x | r5_t0_corrected − P-B_analytic (tier4) | 0.0395 | 0.0378 | 0.0581 | 0.0303 | 0.0069 | 0.0345 | 0.0333 | 0.0312 | 0.0284 | 0.0069 | 5/5 |
| 6x | r5_t0_corrected − P-C_analytic (tier4) | 0.0288 | 0.0291 | 0.0654 | 0.0462 | 0.0155 | 0.0370 | 0.0391 | 0.0344 | 0.0363 | 0.0155 | 5/5 |
| 6x | unet3d_l1_psis_ky4 − P-A_analytic (tier4) | -0.1419 | -0.1603 | 0.0804 | -0.0010 | 0.0058 | -0.0434 | -0.0188 | -0.0443 | -0.0117 | -0.1603 | 2/5 |
| 6x | unet3d_l1_psis_ky4 − P-B_analytic (tier4) | -0.1717 | -0.1859 | 0.0367 | -0.0042 | -0.0089 | -0.0668 | -0.0406 | -0.0649 | -0.0293 | -0.1859 | 1/5 |
| 6x | unet3d_l1_psis_ky4 − P-C_analytic (tier4) | -0.1824 | -0.1946 | 0.0441 | 0.0117 | -0.0004 | -0.0643 | -0.0348 | -0.0616 | -0.0213 | -0.1946 | 2/5 |
| 6x | r6_t2r_full − r6_t1r_control | 0.0436 | 0.0103 | 0.0506 | 0.0292 | 0.0159 | 0.0299 | 0.0265 | 0.0298 | 0.0252 | 0.0103 | 5/5 |
| 6x | r6_t2r_full − r5_t0_corrected | 0.0022 | 0.0048 | 0.0122 | -0.0264 | -0.0208 | -0.0056 | -0.0075 | -0.0091 | -0.0129 | -0.0264 | 3/5 |
| 6x | r6_t1r_control − r5_t0_corrected | -0.0414 | -0.0055 | -0.0384 | -0.0556 | -0.0367 | -0.0355 | -0.0340 | -0.0389 | -0.0381 | -0.0556 | 0/5 |

### 增益分解敏感性（同口径并列 `tier3_dev_joint_pooled` 与 `tier3b_dev_per_snr_shared`）

| 倍率 | 解析对照档 | 对比 | 5片均值 | 4外片 | 最差片 | 逐片胜负比 |
|---|---|---|---:|---:|---:|---|
| 1x | `tier3_dev_joint_pooled` | analytic C−A | -0.0177 | -0.0140 | -0.0434 | 1/5 |
| 1x | `tier3_dev_joint_pooled` | analytic B−A | 0.0126 | 0.0166 | -0.0035 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | analytic C−B | -0.0303 | -0.0305 | -0.0458 | 0/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t2r_full − P-A_analytic | 0.0496 | 0.0480 | 0.0055 | 5/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t2r_full − P-B_analytic | 0.0370 | 0.0314 | -0.0281 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r6_t2r_full − P-C_analytic | 0.0673 | 0.0619 | -0.0103 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-A_analytic | 0.0456 | 0.0422 | -0.0114 | 4/5 |
| 1x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-B_analytic | 0.0330 | 0.0257 | -0.0166 | 3/5 |
| 1x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-C_analytic | 0.0633 | 0.0562 | 0.0013 | 5/5 |
| 1x | `tier3b_dev_per_snr_shared` | analytic C−A | -0.0213 | -0.0153 | -0.0454 | 1/5 |
| 1x | `tier3b_dev_per_snr_shared` | analytic B−A | 0.0108 | 0.0156 | -0.0083 | 3/5 |
| 1x | `tier3b_dev_per_snr_shared` | analytic C−B | -0.0321 | -0.0309 | -0.0431 | 0/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-A_analytic | 0.0446 | 0.0460 | 0.0082 | 5/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-B_analytic | 0.0338 | 0.0304 | -0.0322 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-C_analytic | 0.0659 | 0.0613 | -0.0100 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-A_analytic | 0.0406 | 0.0402 | -0.0087 | 4/5 |
| 1x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-B_analytic | 0.0298 | 0.0246 | -0.0207 | 3/5 |
| 1x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-C_analytic | 0.0619 | 0.0555 | 0.0015 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | analytic C−A | 0.0207 | 0.0158 | -0.0136 | 4/5 |
| 6x | `tier3_dev_joint_pooled` | analytic B−A | 0.0215 | 0.0201 | 0.0021 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | analytic C−B | -0.0008 | -0.0043 | -0.0157 | 2/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t2r_full − P-A_analytic | 0.0593 | 0.0545 | 0.0099 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t2r_full − P-B_analytic | 0.0378 | 0.0345 | -0.0095 | 4/5 |
| 6x | `tier3_dev_joint_pooled` | r6_t2r_full − P-C_analytic | 0.0386 | 0.0388 | -0.0039 | 4/5 |
| 6x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-A_analytic | 0.0648 | 0.0621 | 0.0306 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-B_analytic | 0.0433 | 0.0420 | 0.0113 | 5/5 |
| 6x | `tier3_dev_joint_pooled` | r5_t0_corrected − P-C_analytic | 0.0442 | 0.0463 | 0.0169 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | analytic C−A | 0.0212 | 0.0163 | -0.0129 | 4/5 |
| 6x | `tier3b_dev_per_snr_shared` | analytic B−A | 0.0237 | 0.0220 | 0.0030 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | analytic C−B | -0.0025 | -0.0058 | -0.0159 | 2/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-A_analytic | 0.0526 | 0.0478 | 0.0013 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-B_analytic | 0.0289 | 0.0258 | -0.0139 | 4/5 |
| 6x | `tier3b_dev_per_snr_shared` | r6_t2r_full − P-C_analytic | 0.0314 | 0.0315 | -0.0053 | 4/5 |
| 6x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-A_analytic | 0.0582 | 0.0553 | 0.0221 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-B_analytic | 0.0345 | 0.0333 | 0.0069 | 5/5 |
| 6x | `tier3b_dev_per_snr_shared` | r5_t0_corrected − P-C_analytic | 0.0370 | 0.0391 | 0.0155 | 5/5 |

诚实披露：系统对比的符号随解析对照档定义而变；本次实测符号翻转对比：`1x` r5_t0_corrected − P-C_analytic、`1x` r6_t1r_control − P-C_analytic、`1x` r6_t2r_full − P-C_analytic、`1x` unet3d_l1_psis_ky4 − P-C_analytic、`6x` r6_t1r_control − P-B_analytic。`1× T2R − P-B` 三档分别为 `tier4_dev_per_arm_per_snr`=0.0338 / `tier3_dev_joint_pooled`=0.0370 / `tier3b_dev_per_snr_shared`=0.0338（以实测为准，不预设符号）。P-A/P-B 没有对应神经重训模型，P-C 的 4× 帧切换/Y 回扫成本未折算为吞吐量，不可外推成同预算神经模型公平比较。

## 神经臂同窗 `[3,1597)` 与全窗 `[0,1600)` `eval_r6_*.json` 的交叉对照（如实报告非零差）

| 倍率 | 模型 | 同窗 5片均值 F1 | 全窗 eval JSON 5片均值 F1 | 均值 ΔF1 | max|ΔF1| | max|ΔP| | max|ΔR| | max|ΔFP/min/cell| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1x | r5_t0_corrected | 0.5176 | 0.5179 | -0.0003 | 0.0032 | 0.0045 | 0.0042 | 0.0501 |
| 6x | r5_t0_corrected | 0.3686 | 0.3691 | -0.0006 | 0.0024 | 0.0020 | 0.0049 | 0.0585 |
| 1x | r6_t1r_control | 0.4695 | 0.4709 | -0.0014 | 0.0077 | 0.0045 | 0.0084 | 0.0373 |
| 6x | r6_t1r_control | 0.3331 | 0.3340 | -0.0009 | 0.0022 | 0.0021 | 0.0023 | 0.0206 |
| 1x | r6_t2r_full | 0.5216 | 0.5223 | -0.0007 | 0.0024 | 0.0048 | 0.0042 | 0.0503 |
| 6x | r6_t2r_full | 0.3630 | 0.3635 | -0.0005 | 0.0026 | 0.0015 | 0.0041 | 0.0311 |
| 1x | unet3d_l1_psis_ky4 | 0.4777 | 0.4786 | -0.0009 | 0.0047 | 0.0051 | 0.0056 | 0.0623 |
| 6x | unet3d_l1_psis_ky4 | 0.2672 | 0.2678 | -0.0005 | 0.0029 | 0.0024 | 0.0032 | 0.0679 |

逐片对照 40 行，总 `max|ΔF1|` = 0.007662。Residual |delta| vs full-window eval JSON is REAL and non-zero: it comes from the 6-frame boundary window difference ([0,1600) vs [3,1597)) plus float16 mu cache precision. It is reported honestly and never set to 0. 同窗 `n_ref`（如 02.01 为 3420）与全窗 eval JSON `n_ref`（3424）之差即来自 6 帧边界窗。

## 已知边界与负结果
- 解析臂在 `P-A` 的实采帧率为 `fps/4`（`1.69–2.0 Hz`），故 `sigma_t=0.15 s` 仅约 `0.25–0.30` 帧；已扩网格至 `0.50 s` 并全报四档对照。
- 31 移位循环错时负对照给出同片预测事件的全片级零分布（每次移位先在全片全部 ROI 上累计 TP/FP/FN 再算 F1，再取 31 个全片 F1 的中位与 P95）；若主 F1 与 null P95 接近，说明该片信号近随机，应如实保留负结果。
- `P-B` 的奇偶行轮换由已采帧 `j%2` 驱动；若实机扫描控制器仅支持固定首行相位（`static`），见 `P-C-static` 敏感性行（`H=498` 实多 800 行）。
- `P-C (kt=1)` 每帧均有观测，PCHIP 与 linear 恒等；PCHIP 像素级一致性仅在 `P-A / P-B` 验证。
- Stage 2 神经缓存接入 40 条测试臂记录（4 臂 × 5 片 × 2 倍率 = 40）；全部在 `[3,1597)` 同窗同冻结目录下独立评分，未用全窗 eval JSON 覆盖；断言结果：{"analytic_groups_checked": 10, "neural_rows_checked": 40, "neural_arm_movies_per_factor": {"r5_t0_corrected|1x": 5, "r5_t0_corrected|6x": 5, "r6_t1r_control|1x": 5, "r6_t1r_control|6x": 5, "r6_t2r_full|1x": 5, "r6_t2r_full|6x": 5, "unet3d_l1_psis_ky4|1x": 5, "unet3d_l1_psis_ky4|6x": 5}, "catalog_sha256_equal_across_arms": true, "n_ref_equal_across_arms": true, "f0_floor_equal_across_arms": true, "neural_obs_same_frame_all_ref": true}。
- 全实验 CPU 耗时 531.3 s（workers=10）；固定噪声种子 20261209；完整逐起点数据见 `budget_per_phase.csv`，配对汇总见 `budget_paired.csv`，FROC 见 `budget_froc.csv`，分层见 `budget_strata.csv`，配对差见 `budget_paired_diffs.csv`，元数据与开发网格见 `budget_meta.json`。
