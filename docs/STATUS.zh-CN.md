# SPUR-MPM 项目进度与状态总览（中文）

> **更新时间**：2026-12-25（**R4 可靠性整改与分层升级全 7 项（R4-01…R4-07）已完成**：P0/P1 物理根因修复、固定权重严格输入复评、等预算采样条件因果对照、结构窗口注意力挑战（诚实负结果）、跨倍率单权重 PG-DC 训练与锁定评测、零训练自动胞体检测、计时基准；全量 149 项单测与 `run_phase0_check` 通过；**Wave 2 仍待复审批准**）  
> **当前活动分支**：`spur-mpm-v2`（旧版 v1 `PUR-MPM` 冻结在 `3d82545`，只读零改动隔离）  
> **全景审阅入口**：[交互网页版审阅手册](../reports/v2/review_dossier/index.html) ｜ [GitHub 阅读版](../reports/v2/review_dossier/README.zh-CN.md)

---

## 一、阶段状态总表

| 阶段 | 状态 | 核心结论与产物 |
|---|---|---|
| **v1 归档 (`PUR-MPM`, E000–E027)** | FROZEN (只读) | Wiener/DualPrior 证伪闭环完结；所有代码、权重与报告保持只读隔离（见 [LEGACY_ISOLATION_MANIFEST.md](v2_plan/LEGACY_ISOLATION_MANIFEST.md)） |
| **v2 Phase 0：代码底座与四层隔离** | **VERIFIED (Gate 0 通过)** | `spur_mpm/v2/` 独立命名空间、AST 零 v1 导入、`runs_v2`/`cache_v2`/`data_v2` 全软链至 `/data2`、GPU 2 硬禁用、**100/100 单元测试通过** |
| **v2 Phase 3 前置：物理散粒噪声标定** | **VERIFIED (R1-03 整改完结)** | 完成 `MPM-3P-SQH`（3 组多分辨率 3P 录像，补齐 `No-DC (9-Frame Prior)` 对照与 `SQH_M3_512` 非平稳漂移警示）、`FMD 2P`（4 子集）与 `Dryad 3P`（3 独立鼠分深度）标定，报告见 [phase3_shot_noise_calibration.md](../reports/v2/phase3_shot_noise_calibration.md)，2 张图见 `figures/v2/phase3_shot_noise/` |
| **v2 Phase 1（静态结构 + CNR 闭环）** | **VERIFIED（含 R2 闭环与图册）** | Dryad 3P 全 3-Fold（[报告](../reports/v2/phase1_dryad_3p_results.md)）+ MiniVess 70 例全 5-Fold 专家 GT（[报告](../reports/v2/phase1_minivess_results.md)）+ 血管 CNR & Mondrian U-Calib 零重训闭环（[报告](../reports/v2/phase1_cnr_r2_closure.md)）+ 8 页 PPT/PDF 图册（[索引](../reports/v2/phase1_figure_atlas/README.md)） |
| **v2 Phase 2 Wave 1（Neurofinder S1）** | **HISTORICAL（R4-01 审计发现 P0 缺陷，已被 R4-02 严格复评取代）** | 11 包只读数据 `data_v2/08_func_neurofinder/`；`cache_v2/neurofinder_npy` → `/ssd2/wjb/SPUR_MPM_v2_ssd2/neurofinder_npy`，`runs_v2/phase2_neurofinder` → `/ssd2/wjb/SPUR_MPM_v2_ssd2/phase2_runs`。16/16 runs 与 5 部测试片全片评估（17,325 帧 / 1,729 专家 ROI / 245 项评测，扫 1×/4×/6×/10×）**仅作历史参考**，因 P0-1 观测-参考耦合、P0-4 峰幅自比、P1-1 归一化域/物理域口径分裂等缺陷，不再作为 R4 证据；见 [Wave 1 原始汇总](../reports/v2/phase2_neurofinder_results.md) 与 [深度分析与压力图表](../reports/v2/phase2_wave1_analysis_20261217/README.zh-CN.md)（文件头已标注 HISTORICAL） |
| **v2 R4 可靠性整改与分层升级（R4-01…R4-07）** | **COMPLETE（2026-12-25 终审归档）** | 全部证据归档于 [`reports/v2/r4_20261223/`](../reports/v2/r4_20261223/)：最终归档报告 [r4_final_report.md](../reports/v2/r4_20261223/r4_final_report.md)（三面板主表 1 + 因果主表 2 + 计时表）、逐单位 CSV [r4_main_table1_per_unit.csv](../reports/v2/r4_20261223/r4_main_table1_per_unit.csv)、SHA-256 清单 [r4_final_manifest.json](../reports/v2/r4_20261223/r4_final_manifest.json)、跨光子专题 [r4_05_cross_photon.md](../reports/v2/r4_20261223/r4_05_cross_photon.md)、Gap 可行性 [DIADEM R4-06b](../reports/v2/r4_20261223/diadem_l1_axons_feasibility.md) / [DeepR-SXYZ R4-07](../reports/v2/r4_20261223/deepr_sxyz_feasibility.md)；4 张分层升级主图见 `reports/v2/r4_20261223/figures/`；审阅手册已增“R4 可靠性整改与分层升级专章” |
| **v2 Phase 2 Wave 2（$k_y\in\{2,8\}$ + LOLO）** | **NOT STARTED（门控等待）** | R4 已收口 ROI 物理域校准口径、低光方差头 NLL 异常、等预算对比与 `03.00` 域偏移诊断；Wave 2 启动仍须复审批准 |

---

## 二、已核实的关键实证结论（Issue #5 R1 全 12 项整改终版）

### 1. Phase 1 MiniVess 完整 5-Fold（70 例未见体积，Wave 1 + Wave 2 共 40/40 runs，R1-01/02/04/05/06/07）
- **独立零泄漏冻结分割评估器达标（R1-01）**：每折严格仅用 42 训练卷 + 专家手工 `_y.nii.gz` 训练 `EvalVesselSeg3D`（0 测试泄漏），在未见测试折无损原图 `Oracle_Dense_Ref` 上实测 5 折均值 **3D Dice = `0.8747`（≥ 0.85）、3D clDice = `0.8828`（≥ 0.85）、Δβ₀ = `307.0`**（较旧版标量阈值 `16万–26万` 碎片失真下降约 700×）。
- **正结果 1（Staggered-YZ 采样增益，全折全臂稳定成立）**：同 25% 预算下，`unet3d_l1_staggered` 相对 `unet3d_l1_static` 提升 Missing PSNR **+0.799 dB**（`27.978 → 28.777 dB`）、3D Dice **+0.0210**（`0.8264 → 0.8474`）、3D clDice **+0.0397**（`0.8286 → 0.8683`）、Skel Recall **+0.0586**（`0.6021 → 0.6607`）、Δβ₀ `221.4 → 199.0`，显著超越去噪零假设 `I0_gauss_staggered_yz`（PSNR **+0.943 dB**、clDice **+0.0456**、管径误差 `0.848 → 0.439 µm`）。
- **正结果 2（Wave 2 Arm A `R1-05` 彻底恢复 + Arm C `R1-07` `M=3` 集成全面领先）**：
  - **Arm A (`ad_recon_staggered_notopo`, `w_topo=0.0`, 参数量较 `UNet3D-L1` 少 13%)**：剥离 `w_topo=0.25` 后 Missing PSNR 全面回升至 **`28.860 dB`**（较 `w_topo=0.25` 回升 **+1.864 dB**，**5/5 折全胜** `unet3d_l1_staggered` **`+0.083 dB`**），3D Dice `0.8412`、3D clDice `0.8643`、Skel Recall **`0.6636`**（5/5 折全胜 UNet `+0.0029`）、管径误差 `0.480 µm`。
  - **Arm C (`ad_recon_staggered_notopo_ens3`, 胜者 `M=3` Deep Ensemble)**：Missing PSNR 进一步推高至 **`28.908 dB`**（**5/5 折全胜** `unet3d_l1_staggered` **`+0.130 dB`**，超越 `I0_gauss_staggered_yz` **`+1.074 dB`**），HF-GC 最高（`0.4456`），3D Dice `0.8411`、3D clDice `0.8659`、Skel Recall **`0.6642`**（`+0.0035`）；U-Calib 达成 Global/FG/BG PICP@90% **`0.896 / 0.843 / 0.903`**、**8×8 `Patch ρ = 0.783`（5/5 折均超 `0.70`）**、**FG-only AURC = `0.00426`**（全臂最低，胜水平随机 **`+63.0%`**，胜 $\sqrt{\max(\hat\mu, 0)}$ 强度平凡基线 **`+8.6%`**）。
- **诚实负结果（三路 `soft-clDice` 消融结论：`w_topo=0.25` 与 `R1-06` 冻结先验头 `w_topo=0.025`）**：
  - Wave 1 `w_topo=0.25` 原始强度代理致 Missing PSNR 暴跌 `-1.781 dB`、3D Dice 跌 `-0.1091`（`0.7383`）、管径误差翻倍（`0.990 µm`）；
  - Wave 2 Arm B（`ad_recon_staggered_frozen_seg_topo`, 独立架构 `TrainPriorSegHead3D` + `w_topo=0.025`）虽将 PSNR 损失收窄至 `-0.065 dB`（`28.712 dB`）并把 3D clDice 推至全场最高 **`0.8787`**（`+0.0104`），但 **5/5 折 Skeleton Recall 均下降（`0.6397`, `-0.0210`）、5/5 折 3D Dice 均下降（`0.8190`, `-0.0285`）、管径误差升至 `0.606 µm`**——严格按 `R1-06` 硬止损规则（须 clDice 与 Skel Recall 双升）淘汰，诚实记录为拓扑正则折中负结果。
- **R1-02 修订 Gate 3 常数方差对照**：`UNet3D-L1` 修复浮点抖动后严格退化为水平随机（`Pixel ρ = 0.000`, `8×8 Patch ρ = 0.000`, `FG 胜随机 = +0.0%`, `FG 胜强度平凡 = -166.9%`）。

### 2. Phase 1 Dryad 3P 完整 3-Fold（未见测试鼠 M1 / M2 / M3，全 24 run 3000/3000 updates）
- **正结果（Staggered-YZ 采样增益，6/6 神经折×臂全胜）**：同 25% 预算下，`UNet3D-L1` `26.660 → 26.874 dB`（**+0.214 dB**），`AD-Recon-Struct` `26.671 → 26.873 dB`（**+0.202 dB**），超越去噪零假设 `I0 + opt Gaussian`（**+0.533 dB**）。
- **诚实负结果（Dryad 3P 静态含噪参考上 PG-DC 与单分支骨干精度零净增益）**：`pg / hard / none` Missing PSNR 极差仅 `0.0155 dB`；`AD-Recon-Struct` vs `UNet3D-L1` Missing PSNR 差 `-0.001 dB`（`M=3` 集成 `+0.024 dB`）。
- **R1-02 修订 Gate 3 审计（`ad_recon_staggered_pg_ens3`）**：Global / FG / BG PICP@90% = **`0.887 / 0.878 / 0.897`**，**8×8 `Patch ρ = 0.813`（远超 `≥ 0.70` 门槛）**，**FG-only AURC = `0.00132` vs FG 随机 `0.00266`（`+48.5%`）与 FG $\sqrt{\max(\hat\mu, 0)}$ 强度平凡基线 `0.00140`（`+3.4%` 净胜）**；`UNet3D-L1` 严格水平随机（`Patch ρ = 0.000`, `FG 胜强度平凡 = -98.2%`）。

### 3. Phase 3 物理散粒噪声标定（`MPM-3P-SQH` + `FMD` + `Dryad 3P`）
- `MPM-3P-SQH`（3 组多分辨率超低光子 3P 录像，原文件不含动物编号元数据，已更正表述）暗基线扣除后 PTC $R^2 = 0.966\text{--}0.9996$；PSIS $k_y=4$ 下 **PG-DC 相对 Hard-DC 提升 `+2.92 / +2.38 / +1.41 dB`、条纹比下降 49–60%**。
- **诚实物理注记（R1-03）**：因静态靶标下 9 帧时间平均 `No-DC (Prior)` 含 ~9× 光子积累，所有 6 组 `k_y ∈ {2,4}` 均满足 `No-DC > PG-DC > Hard-DC`（`k_y=4` 时 `PG − No-DC = -1.26 / -1.18 / -0.28 dB`），PG-DC 兼胜 Hard-DC 与 No-DC 的动态保真验证留待 Phase 2 钙瞬变任务；同时显式标注 `SQH_M3_512` 存在慢漂移非平稳性（`1/N` 斜率 `-0.148`, `R² = -7.88`, `τ = 98.08`）。
- `FMD Two-Photon` 4 子集 $1/N$ 缩放律 $R^2 = 0.981\text{--}0.998$，25% 稀疏快轴无配对估计器增益反演误差最低 **0.27%**。

---

## 三、Phase 2 Wave 1 实证要点与下一步（R3 独立复审）

- **Phase 2 Wave 1（S1 跨实验室，$k_y=4$，16/16 runs，5 测试片 17,325 帧 / 1,729 专家 ROI / 245 项评测）**：
  - 原生 1× 五包均值：`AD-Recon-Func (PSIS ens3)` 事件 F1 `0.5414` 胜 `UNet3D (PSIS)` `0.4885`（`+0.0529`），消融功能损失后 F1 跌回 `0.4882`；但简单解析基线 `I0-PSIS` 事件 F1 `0.5423`、近邻相关偏移 `0.0357` 亦表现强劲，不可宣称神经网络全面击败解析基线。
  - 6× 合成低光压力测试：原生模型退化严重（nRMSE 飙升至 `2.93`，10× 达 `4.34`）；6× 专训后 `LP6 PG-DC` 在五包均值下取得最高事件 F1（`0.3720` vs `LP6 UNet 0.3133`）与最低近邻偏移（`0.1126` vs `No-DC 0.1834`），但波形 r 低于 `LP6 UNet`（`0.6386` vs `0.6849`），且仅看四包外室时 nRMSE 均值优势消失（`0.8019` vs `0.7708`）。
  - 明确负结果与风险告警：外室难域 `03.00`（海马 CA1 / GCaMP6f）显著退化（原生 r `0.6265`、6× PG r `0.2313` / F1 `0.2140`、归一化覆盖 `0.7375`）；`LP6 PG-DC` best 权重 NLL 异常约 `14,200`、`LP6 No-DC` 末步 NaN；ROI 校准与主功能指标存在归一化域/物理域口径分裂。
- **R4 复审已完成上述 4 项收口**（见下节）；Phase 2 的最新有效数字一律以 R4-02/R4-05 严格复评为准。

---

## 四、R4 可靠性整改与分层升级（R4-01…R4-07，2026-12-25 终审归档）

> 全部证据在 [`reports/v2/r4_20261223/`](../reports/v2/r4_20261223/)；旧 Wave 1 口径与 `r4_06a_soma_detection_old_flawed.{json,md}` 已标历史/撤回。评分口径：功能 = 物理正荧光 ΔF/F（P20 F0 floor，±250 ms 事件匹配）；结构 = 专家 3D GT clDice/SkelF1；严格输入 = obs-only 归一化 + 盲估噪声（`blind_obs`）。

### 1. R4-01 零训练根因修复与审计（[r4_01_audit.md](../reports/v2/r4_20261223/r4_01_audit.md)）
- **P0-1 输入独立性**：`fit_movie_obs_norm` / `estimate_obs_noise_blind` 仅用观测像素，未观测像素扰动下 `norm_stats`、噪声参数与固定权重输出严格不变；三条噪声路径（simulator / calibrated / blind）显式分离并计数回退（22/22 盲估成功，fallback=0）。
- **P0-2 分层 PICP 一致**：单一区间命中图精确加权还原全局；**P0-3 高斯选参**只在验证折；**P0-4 峰幅自比**恒等双峰 0.50 → 0.0 且 Event F1 不变。
- **P1-2 数值稳定性**：PG-DC 暗区解析期望方差（不再 `clamp(mu,0)` 归零）、注意力聚合 FP32、bf16 AMP + 有效更新计数 + NaN 早停。旧 `LP6 PG-DC` NLL 14,200 根因 = 9.55% 暗观测像素（`var_p50=1e-6`，`w_obs≈0.984`）贡献 651,746；`LP6 No-DC` NaN 根因 = FP16 溢出（FP32/bf16 全有限）。旧权重不“洗白”，由 R4-05 重训验证。

### 2. R4-02 固定权重严格输入复评（[r4_02_reeval.md](../reports/v2/r4_20261223/r4_02_reeval.md)）
- 5 部测试片 [0,1600)、盲估 `blind_obs`、物理域 ΔF/F，105 行；**R4-05 门控（6× LP6 PG-DC 配对胜插值）PASS**（vs `I0_psis_st` +0.0246、4/5；vs `I0_gauss_psis` +0.0156、5/5）。P0-2/P0-3 闭环重算（[phase1_cnr_r2_closure_r4.md](../reports/v2/r4_20261223/phase1_cnr_r2_closure_r4.md)）：MiniVess `AD-ens3` 全局 PICP 0.8975 / FG 0.8500 / BG 0.9009；Dryad 0.8777 / 0.8038 / 0.8924。
- **1× Event F1**：`I0_psis_st` 0.5366、`ad_recon_func s0` 0.5280、`I0_gauss_psis` 0.5090、`UNet3D-L1` 0.4788；**6×**：`lp6x_ad_recon_pg_dc` 0.3556 最高，`lp6x_unet` 0.3020，原生 AD 0.3288（nRMSE 11.31、Peak err 45.73 崩溃），`I0_psis_st` 0.3310 (nRMSE 2.20、Peak err 3.39)。诚实保留：1× 已知掩膜下普通插值仍最强。

### 3. R4-03 采样条件因果对照（MiniVess fold-0，n=14 卷；[r4_03_minivess_b_fold0.md](../reports/v2/r4_20261223/r4_03_minivess_b_fold0.md)）
- A `static ky=2,kz=2`（半 Z 层空）clDice 0.8299 / PSNR-miss 30.310；B `static ky=4,kz=1` 0.8660 / 30.948；C `staggered_yz ky=2,kz=2` 0.8681 / 31.020。
- **B−A**：+0.0361 clDice (11/14)、+0.638 dB → 同预算下“行/层分配”是主要收益来源；**C−B**：+0.0021 (7/14)、+0.072 dB → **逐层覆盖后相位轮换近相等，不主张显著**（推翻 Wave 1 把交错相位当唯一主因的叙事）。

### 4. R4-04 结构窗口注意力挑战（诚实负结果；[r4_04_minivess_fold0.md](../reports/v2/r4_20261223/r4_04_minivess_fold0.md)）
- `AD_winattn`（局部 (4,8,8) 窗口注意力，855,681 参数，较旧 AD 少 4.35%）vs `AD_old`：ΔclDice +0.0001、ΔSkelF1 +0.0002、ΔPSNR −0.051 dB；仍低于 `UNet3D_C`（0.8681 / 0.6820 / 31.020）。Gate 1/2 双 FAIL → **止损不补第二种子**，保留简单 `AD-Recon-Struct`。

### 5. R4-05 跨倍率单权重 PG-DC 训练与锁定评测（[r4_05_cross_photon.md](../reports/v2/r4_20261223/r4_05_cross_photon.md)）
- 单一无条件 `ad_recon_func` PG-DC（734,025 参数），噪声分层 1×/4×/6×/10×，4000 有效更新，bf16 `amp_skipped_steps=0`，13.0 h，峰值显存 9171 MB；冻结联合验证指标选 `best.pt`（u=800，val_joint 0.5186，6× NLL −1.609）；旧 NLL 崩塌消失（last NLL −1.100，6× −1.726，无 NaN）。
- **锁定评测 best.pt（blind_obs）**：1× Event F1 **0.5113** / r 0.8354 / nRMSE 0.5744 / Δr_near 0.0604 / Peak err 0.3884 / PICP 0.8818；6× **0.3640** / r 0.6096 / nRMSE 0.9229 / Δr_near 0.1221 / Peak err 0.5292 / PICP 0.8916 → **6× 为三组 R4-02 6× 基线中最高**（优于 `lp6x PG-DC` 0.3556、`I0_psis_st` 0.3310、`I0_gauss_psis` 0.3400，且 nRMSE/Peak err 大幅优于插值）。`last.pt`（u=4000）：1× 0.5215、6× 0.3596（r 0.6596 / nRMSE 0.8160 更优，F1 略低）。`calibrated_metadata` 对照：1× 0.4939（α 更高致轻度过平滑）、6× 0.3609。
- **诚实边界**：已知专家掩膜 1× Event F1 仍比 `I0_psis_st` 低 0.015–0.025（0/5 配对胜），Δr_near/Peak err 亦差于插值；不宣称击败插值。**停机理由**：单权重已实现 1×/6× 同权重目标、噪声崩塌根因已修、FiLM 条件化违反严格输入口径且预期收益 < 噪声；不进行第二轮 FiLM 训练。g-blend 仅验证片开发诊断（g=0 为回退插值不计胜场），不参与任何选择。

### 6. R4-06a 零训练自动胞体检测（[r4_06a_soma_detection.md](../reports/v2/r4_20261223/r4_06a_soma_detection.md)）+ R4-06b/R4-07 边界
- 冻结检测器（`score_threshold=0.15, min_area=16, max_area=500, min_distance=8, neighborhood_radius=1, smoothing_sigma=0.3, background_sigma=1.0, corr_weight=0.25`；匹配 IoU≥0.2 / 质心≤6 px），仅 00.08 [0,1600) 稠密参照选参后冻结。
- 5 部测试片等权均值：Dense 自比对象 F1 0.161 / 端到端 Auto-ROI Event F1 0.095（上限）| AD s0 0.062 / 0.022 | UNet 0.080 / 0.020 | `I0_static` 0.049 / 0.016 | `I0_psis_st` 0.024 / 0.007 | `I0_gauss_psis` 0.014 / 0.005 | LP6 PG-DC 0.042 / 0.012（已知专家 ROI 口径仍为 0.361–0.537）。
- **`04.00`**：AD s0 匹配 **53/235** 个专家胞体（检出 501）；`I0_psis_st` 0 检出、`I0_gauss_psis` 0 检出、`I0_static` 5 检出 0 匹配 → 插值“已知掩膜高分”依赖外部专家掩膜；Dense 上限 113/235。**跨片域漂移**：`01.00`（Dense 2/345）、`03.00`（13/621）全方法都极低。
- R4-06b DIADEM 轴突：官方包可达（HTTP 200，~72.4 MiB RAR）但下载限速阻塞且无坐标配准/轴突容差协议 → **未完成，声明显式收窄**（[diadem_l1_axons_feasibility.md](../reports/v2/r4_20261223/diadem_l1_axons_feasibility.md)）。R4-07 DeepR-SXYZ：第 4 档阻塞（仓库缺 XY 超分阶段、无权重/Release、`Model(-1)` 报错、Vimeo90K RGB 帧插值不可对齐物理协议）→ 仅相关工作与适用条件表（[deepr_sxyz_feasibility.md](../reports/v2/r4_20261223/deepr_sxyz_feasibility.md)）。

### 7. 推理计时基准（[r4_stage_timing.json](../reports/v2/r4_20261223/r4_stage_timing.json)）
- 同设备（共享 RTX A6000，GPU 1）、`--repeats 1` 单发、one-tile 预热、排除 IO/绘图/指标；结构体 = mv08；功能片段 = 02.01 前 512 帧。结构：`AD_old` 3.86 s / 5405 MB、`AD_winattn` 4.21 s / 5406 MB、`UNet3D_C` 2.99 s / 3750 MB；功能 CPU 解析：`I0_psis_st@1x` 6.96 s、`I0_gauss_psis@1x` 7.17 s（6× 6.60/6.87 s）；功能网络：`UNet3D` 45.1 s / 2117 MB / 11.4 fps；`AD-Recon s0` 92.7 s / 9761 MB / 5.5 fps；`R4-05 mixed PG-DC` 91.4 s / 9761 MB / 5.6 fps（网络+DC 与光子倍率无关，仅在 1× 计一次）。
- **三面板主表 1 摘要**：结构 `AD-Recon-Struct ens3` clDice 0.8659 / SkelF1 0.6496 / Missing PSNR 28.908 / 70 卷 5 折（`UNet3D staggered` 0.8683 / 28.777）；胞体/功能见上。完整数字、逐单位 CSV 与配对差以 [r4_final_report.md](../reports/v2/r4_20261223/r4_final_report.md) 为准。

### 8. 质量门与复现
- `pytest spur_mpm/v2/tests` **149 passed**（11.05 s，含 R4 新增 37 项）；`python3 -m spur_mpm.v2.scripts.run_phase0_check` EXIT=0（静态隔离 0 旧导入、三软链正常、参数预算达标、GPU 2 禁用在列）；旧 `PUR-MPM@3d82545` 只读零改动；R4 权重/缓存全部在 `/ssd2/wjb/SPUR_MPM_v2_ssd2/`，`/ssd1` 无大新增。
- 归档图：`reports/v2/r4_20261223/figures/r4_02_risk_coverage.png`、`r4_03_minivess_abc_topology.png`、`r4_05_cross_photon_overview.png`、`r4_06a_auto_vs_known_roi_event_f1.png`；绘图脚本 `plot_r4_02_figures.py`、`plot_r4_05_overview.py`、`plot_r4_06a_figures.py`、`dump_r4_06a_overlay_04_00.py`（纯 CPU 读已落盘 JSON/NPZ）。
- **下一步**：待独立复审审阅 R4 归档后，决定是否启动 Phase 2 Wave 2（$k_y\in\{2,8\}$ + LOLO）；R4-05 单权重之外暂不追加训练。
