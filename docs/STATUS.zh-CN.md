# SPUR-MPM 项目进度与状态总览（中文）

> **更新时间**：2026-12-29（**R6 物理域根治、稳健时间 LOO 锚定、25% 等扫描行预算与功能保真闭环全部完结**：Stage 1 Q1/Q2/P/A、Stage 2 T1R/T2R 配对重训与 **15/15 份 eval 零 pending** + `timing.json`、Stage 3 TYX-S/M/U、P 神经接入、主表（`metrics_per_movie.csv` 245 行、`sampling_pairs.csv` 40 行）与 **4 主图 + 2 补充图**全部落盘；终审 P0 整改已统一同窗 `[3,1597)` 同冻结目录 SHA 的 `tier4_dev_per_arm_per_snr` P 主对照与真 `raw_roi0` 重校准 U 覆盖；全量单测 **361 passed, 0 failed, 0 xfailed**、`run_phase0_check` **4/4 PASS**、`SHA256SUMS.txt` 90 项校验通过；R6 修补了 R5 的 `border_p1` 负暗底、`v1_r5` 退化锚定与 `T2_static` 中心帧泄露三项旧口径；R5/R4/Phase1-3 历史记录完整保留；**双独立盲审终签 PASS（Gemini 4 Neon XHigh + GPT 6.3 Astra XHigh，0 项 P0 阻断）**）
> **当前活动分支**：`spur-mpm-v2`（旧版 v1 `PUR-MPM` 冻结在 `3d82545`，只读零改动隔离）  
> **全景审阅入口**：[交互网页版审阅手册](../reports/v2/review_dossier/index.html) ｜ [GitHub 阅读版](../reports/v2/review_dossier/README.zh-CN.md) ｜ **R6 主表**：[summary.md](../reports/v2/r6_20261228/summary.md) ｜ **R6 复现命令**：[commands.sh](../reports/v2/r6_20261228/commands.sh)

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
| **v2 R5 神经元功能保真与预训练配对验证（2026-12-25）** | **COMPLETE（双独立终审必改项已回填）** | Q0 16 项修复与回归（239 passed, 0 failed, 0 xfailed）、P0 锁定 PSIS、T0/T1/T2 配对训练、6 条件主格 + P1/Legacy/全部 last 断点（11 份 eval 零 pending）、M1、U1、S2 1×/6×、P2、`timing.json`（10 项全完结）、主表汇总与 5 张论文主图；主终点统一冻结 `test_at_z3`（`n_ref=27,400`）；证据与复现命令见 [`reports/v2/r5_20261225/`](../reports/v2/r5_20261225/)、[summary.md](../reports/v2/r5_20261225/summary.md)、[commands.sh](../reports/v2/r5_20261225/commands.sh)、[figures/](../reports/v2/r5_20261225/figures/) |
| **v2 R6 物理域修复、稳健锚定、等行预算与功能保真闭环（2026-12-28–30）** | **COMPLETE（双独立盲审终签 PASS，0 项 P0 阻断）** | Q1 `border_p1_nonneg` + 统一 `raw_roi0` 物理域、Q2 `v2_r6_temporal_loo` 双门控 93 项（90 PASS + 3 旧公式预期 FAIL）、Q3 `train.py` 峰对齐选优、P 25% 等扫描行预算三点分配（同窗 `[3,1597)` `tier4_dev_per_arm_per_snr` 主对照）与神经恢复臂、A 三光子回放 CLI（无实测数据）、T1R/T2R 配对重训 + 15 份统一 eval、TYX-S/M/U 下游表（真 `raw_roi0` 重校准 U）、`timing.json`（7 个基础臂 / 10 条计时记录；神经臂为 1× 实测，无 6× 单独计时）、主表（245 行 / 40 配对行）与 4 主图 + 2 补充图；全量单测 **361 passed, 0 failed, 0 xfailed**、`run_phase0_check` **4/4 PASS**；见 [`reports/v2/r6_20261228/`](../reports/v2/r6_20261228/)、[summary.md](../reports/v2/r6_20261228/summary.md)、[commands.sh](../reports/v2/r6_20261228/commands.sh)、[figures/](../reports/v2/r6_20261228/figures/) |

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
- **下一步**：R5 已承接 R4 遗留的 $k_y\in\{2,8\}$ 扩展与功能保真配对验证；R4 归档仍为历史基线，R4-05 单权重之外不追加 R4 训练。

---

## 五、R5 (2026-12-25) 神经元功能保真与预训练配对验证

> 全部数值直接核对 [`reports/v2/r5_20261225/summary.md`](../reports/v2/r5_20261225/summary.md) 及其底层 `metrics_per_movie.csv` / 各阶段报告；复现命令见 [`commands.sh`](../reports/v2/r5_20261225/commands.sh)，双审阅方案见 [`review.md`](../reports/v2/r5_20261225/review.md)。汇总口径：5 部测试片各 `[0,1600)` 等权、严格 `blind_obs`、物理域 ΔF/F；另列 4 外片均值、4 室等权（`01.00` 与 `01.01` 先平均为 1 个 Hausser UCL 实验室）、3 外室等权与最差片。

### 1. 实际完成状态（核对至 `summary.md` 生成时间 `2026-12-28T03:38:34+00:00`，代码 `910f302`）

| 阶段 | 状态 | 真实落盘产物 | 行数 / 条数 |
| --- | --- | --- | ---: |
| `Q0` 16 项修复 + 回归 | **done** | `fixes.md`、`test_r5_q0_regressions.py`（72 项）、全量单测 `239 passed, 0 failed, 0 xfailed` 与 `run_phase0_check` 全绿 | 16 项 |
| `P0` 相位选择 | **done** | `phase_choice.csv`、`phase_choice.md` | 240 |
| `T0/T1/T2` 配对训练 + 预训练门控 | **done** | `pretrained_smoke.md`、`configs/v2/r5_{t0_corrected,t1_control,t2_full}.yaml` | 3 臂 |
| `F4_eval`（`ky=4` 1×/6× 主格 + P1 + Legacy + 全部 last） | **done (1600f planned window)** | 7 份 `eval_*.json`：`eval_analytic_ky4`、`eval_legacy_ky4`、`eval_t0_t1_ky4`、`eval_t2_ky4`、`eval_t2_static_ky4`、`eval_t2_last_ky4`、`eval_last_t0_t1_ky4` | 140 |
| `F2_eval`（`ky=2` 1×/6×） | **done (1600f planned window)** | `eval_analytic_t1_ky2.json`、`eval_t2_ky2.json` | 50 |
| `F8_eval`（`ky=8` 1×/6×） | **done (1600f planned window)** | `eval_analytic_t1_ky8.json`、`eval_t2_ky8.json` | 50 |
| `P1_sampling_pairs` | **done** | `sampling_pairs.csv`（含解析与 T2 的 PSIS vs Static 配对差） | 40 |
| `P2_temporal_budget` | **done** | `temporal_budget.csv`、`temporal_budget.md`（4 相位单次预算独立评分） | 84 |
| `M1_fusion_diag` | **done** | `fusion_diagnostic.csv`、`fusion_diagnostic.md` | 100 |
| `U1_event_confidence` | **done** | `u1_event_confidence.json/.csv/.md` | 10 / 38 |
| `S2_soma_detection` | **done** | `soma_detection_1x.json/.md`、`soma_detection_6x.json/.md` | 72 |
| `timing` 推理效率与显存 | **done** | `timing.json`（10 项全完结，device=`cuda`，512 帧 × 512²，`repeats=5`，`tile_xy=128`） | 10 |
| 主表汇总 | **done** | `metrics_per_movie.csv`、`event_counts.csv`、`sampling_pairs.csv`、`manifest.json`、`summary.md` | 240 / 240 / 40 |
| 论文主图与源数据 | **done** | `figures/fig1_..fig5_*.png`（5 张）、`source_data/*.csv` | 5 图 |

> 11 份 `eval_*.json` 零 pending、原始 `is_preliminary=True` 如实保留；`manifest.json` 中 `F4/F2/F8` 均记 `done (1600f planned window)`、`n_pending_stages=0`、`n_done_stages=7`。**主终点口径**：所有事件主指标（`event_f1 / precision / recall / tp / fp / fn / fp_per_min_per_cell`）100% 统一至冻结 raw-ADU 参考事件目录 `equal_precision_recall.test_at_z3`（5 片合计 `n_ref=27,400`，`all_match=True`），`fp_per_min_per_cell = fp / (duration_min * n_rois)`；`matched_peak_err / onset_lag_ms / pearson_r` 仍取评估 JSON 的 `metrics`（每臂独立 f0 floor），`02.01 6× I0_linear_psis` 旧 floor=`0.0001` 异常 `~2.3×10⁶` 经统一 floor 敏感性核验为 `~62.06`。

#### 1.0 推理协议差异披露（跨精度/跨分块仅作描述性观察，不作因果归因）

| 分组 | code_sha | amp_dtype | tile_xy / overlap_xy | 对应 eval 文件 |
| --- | --- | --- | --- | --- |
| `0f3614b` 前 FP16 | `55888e0b` | `fp16` | `192 / 32` | `eval_analytic_ky4`、`eval_analytic_t1_ky2`、`eval_analytic_t1_ky8` |
| `0f3614b` 前 FP16 | `55888e0b` | `fp16` | `128 / 16` | `eval_t0_t1_ky4`、`eval_t2_ky4` |
| `0f3614b` 后 BF16 | `d29825de` | `bf16` | `128 / 16` | `eval_t2_ky2`、`eval_t2_ky8`、`eval_t2_static_ky4`、`eval_t2_last_ky4`、`eval_legacy_ky4`、`eval_last_t0_t1_ky4` |

`ky=4` 主格 `T0 / T1 / T2` 三臂均在同一 `55888e0b (FP16) + 128/16` 协议下严格可比；跨精度/跨分块 `<0.01` 的小差值仅作描述性观察，不作因果归因。逐文件 SHA256 见 `summary.md §1.1`、`manifest.json.inference_protocol_audit`。

### 2. Q0 修复与 R4-05 受污染权重界定（[fixes.md](../reports/v2/r5_20261225/fixes.md)、[review.md](../reports/v2/r5_20261225/review.md)）

- **16 项修复**（原 EXECUTION 7 项 + 双独立审阅新增 9 项）：核心为 `FuncClipDataset.__getitem__` 的 Y 翻转双掩码清零（修复前修复后反例 `y_obs/i0` 全零 `40/80 → 0/24`、随机增广 `100/200 → 0/200`）；另含 `SamplingSpecV2` 多 `ky` 分层与物理 µm 距离图、严格 LOO `MaskNormalizedBaselineAnchor`、固定原始 ADU float64 参考事件目录与最优一对一匹配、Dev `[0,1600)` / Calib `[1700,3336)` 严格分离、融合前 `mu_raw/var_prior` 导出、统一胞体推理入口、直接加法测时与推理精度修复。`test_r5_q0_regressions.py` 72 项回归与 `run_phase0_check` 全绿。
- **受污染范围精确界定**：Y 翻转双掩码清零由 `b9535bb` 引入，**仅 `r4_05_mixed_ad_recon_pg_dc__s0` 受污染**（含 best/last 与衍生报告）；Wave 1 的 16 个功能权重（`7ce87b8 / 16ebe60 / 8f13da4`）均在稠密片段翻转后单次掩码，**未命中**该缺陷，仅因旧全局归一化/元数据 PG/裁剪原点口径归档为历史版本；ZYX 结构模型与解析插值不受影响。
- **重训 `T0` 修复实证**（`r5_t0_corrected` vs `r4_05_mixed_ad_recon_pg_dc`，同配置同评分器，5 片等权）：1× Event F1 **`+0.0088`**（`0.5186` vs `0.5098`），6× 波形 Pearson r **`+0.0450`**（`0.6587` vs `0.6137`）、精确率 **`0.368 → 0.413`**（`+0.0455`）；6× Event F1 `0.3676` vs `0.3666`（`+0.0010`）。
- **溢出方向更正（非“BF16 推理溢出”）**：`evaluate.py` 原默认 **`FP16` autocast** 导致 **BF16 训练的后期权重 `r5_t1_control_last` 在推理时溢出**；`0f3614b` 改为**优先 `BF16` autocast** 后恢复有限出分，这正是 `eval_last_t0_t1_ky4.json` 按 BF16 重跑的原因。

### 3. 配对预训练骨干对比（T1 vs T2，[pretrained_smoke.md](../reports/v2/r5_20261225/pretrained_smoke.md)）

- **严格公平配对**：`T1` `r5_pretrained_control` 与 `T2` `r5_pretrained_full` 共享完全相同的 10 通道输入契约、冻结 DINOv3 ViT-S/16（`21.59M`，SHA256 `2a1ec16a...`，每片段对 `B_ref` 仅跑 1 次）、105/105 strict 加载的 0.3 Hz SRDTrans（`1.80M`，SHA256 `6d0aea4e...`，CC-BY-4.0 权重 / GPL-3.0 代码，训练于 Zenodo 7812544 模拟钙成像，与 Neurofinder 零重叠，但存在 ~23× 帧率域差）、全时间分辨率旁路、采样清单（`ky` 3:1:1、1/4/6/10×、`physical_um`）与 4000 updates 预算；可训参数 `1,851,123` vs `1,853,733`（差 **+0.141%**）。差异仅为机制整套：`T2` = StrictLOO 基线锚定 + AnatomyDinoGatedMix + `pg_soft` + 功能损失；`T1` = `dc_mode=none`、无功能损失的强预训练对照。
- **6 条件主格核心结果（5 片均值 Event F1，见 [summary.md](../reports/v2/r5_20261225/summary.md)）**：

| 条件 | `I0_psis_st` | `I0_gauss_psis` | `r5_t0_corrected` | `r5_t1_control` | `r5_t2_full` | `T2 − T1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ky=2 · 1×` | 0.6586 | **0.6606** | — | 0.5879 | 0.6418 | **+0.0538** |
| `ky=2 · 6×` | 0.3885 | 0.3915 | — | 0.4008 | **0.4234** | **+0.0226** |
| `ky=4 · 1×` | **0.5367**（含静态 `0.5452`） | 0.5089 | 0.5186 | 0.4702 | 0.5113 | **+0.0411** |
| `ky=4 · 6×` | 0.3312 | 0.3401 | **0.3676** | 0.3474 | 0.3511 | +0.0037 |
| `ky=8 · 1×` | **0.4595** | 0.3819 | — | 0.4148 | 0.3878 | −0.0270 |
| `ky=8 · 6×` | 0.2825 | 0.2609 | — | **0.2978** | 0.2944 | −0.0034 |

- **`ky=2 · 6×` 是 `T2` 事件 F1 最高臂（不写“全面第一”）**：`0.4234`（4 室等权 `0.4124`、3 外室等权 `0.4200`、5 片 `r = 0.6946`），超最佳解析 `I0_gauss_psis 0.3915` **`+0.0319`**（5/5 胜）、超 `T1 0.4008` **`+0.0226`**（4/5 胜）；但 `T2` 误报 `3.533/min/cell` **高于 `T1 2.997`**，并非全指标占优。`1×` 下 `T2−T1` 在 `ky=2` 为 `+0.0538`、`ky=4` 为 `+0.0411`；`T1/T2` 仅支持整套机制差异，不支持单独预训练增益。
- **ROI 区间覆盖 `PICP@90%`（`ky=4 6×`，JSON `roi_picp90` 与 `metrics_per_movie.csv` 一致）**：`T1` 欠覆盖 `0.7396`，`T2` 为 **`0.9357`**（`T2_static 0.9227`），参考峰覆盖 `T2 0.8395 vs T1 0.3038`、最大峰覆盖 `0.7880 vs 0.1901`、片中位半宽均值 `0.5143 vs 0.2146`；跨 `ky` 6× `T1 0.7564 / 0.7396 / 0.7232` vs `T2 0.9176 / 0.9357 / 0.9348`（`T0 6× 0.8758`）。**严禁宣称跨域已校准**：`03.00 1× T2` 全时点 `0.7225`、参考峰仅 `0.0584`，覆盖靠区间展宽换得，跨室迁移极不均衡。
- **P1 `T2` PSIS vs Static 配对（[sampling_pairs.csv](../reports/v2/r5_20261225/sampling_pairs.csv)、[eval_t2_static_ky4.md](../reports/v2/r5_20261225/eval_t2_static_ky4.md)）**：这是 R5 最需要诚实解读的配对结果——
  - **1× 下 Static 反胜 PSIS**：`r5_t2_full_static` 5 片均值 Event F1 **`0.5452`** 以 **5/5 片**胜 PSIS `r5_t2_full` **`0.5113`**（Δ `−0.0339`，4 室等权 Δ `−0.0321`），且 `0.5452` 超过解析 `I0_psis_st 0.5367`。物理解释：Neurofinder 大胞体横跨多行，1× 高信噪比下固定行无需承受帧间相位抖动，ROI 内时间平均足以稳定恢复事件；但 PSIS 仍有更高的 5 片波形相关 `r`（`0.8310 vs 0.8248`，4/5 片更高）、更高精确率（`+0.0103`）与 **4/5 片更低误报**（ΔFP `−0.464 /min/cell`），故不能简单判定 PSIS 在 1× 全面占优。
  - **6× 下描述性接近、非等效证明**：`T2` PSIS `0.3511` vs Static `0.3503`（5 片 Δ `+0.0008`，4 室等权 `+0.0018`，但 3 外室等权 `−0.0071`）；PSIS 波形 `r` **`0.5997 vs 0.5703`**（`+0.0294`，其中 `02.01 +0.0895`），PICP@90% `0.9357 vs 0.9227`。**仅定位为描述性接近，不宣称等效或已证实帧间相位抖动假说。**
  - **解析插值与 P0 结构盲区给出另一面**：同一 `ky=4` 下解析 `I0_st` 的 PSIS−Static 为 `+0.0060 (1×) / +0.0372 (6×)`，6× 的 `0.3312 vs 0.2940`（`+0.0372`，**5/5 片胜**）且误报下降 `−2.791 /min/cell`；`P0`（[phase_choice.md](../reports/v2/r5_20261225/phase_choice.md)）给出全 5 训练片 `static_p0` 漏扫 `(ROI,y)` 行对 `12,980 / 17,341`、逐 ROI 像素 `93,655 / 124,913`、片内去重物理像素 `93,540 / 124,766` 与 `W=2 q05=0.00115 (1×) / 0.00019 (6×)` vs 任意 PSIS 循环排列 `0.2500`（旋转 `J=1/4` 为多起点平均构造恒等式，仅用于去重，非物理最优证明；`zero_hit` 为至少存在一个未命中窗口的 ROI 数）。结论：不能把 1× Static 优势外推为“静态采样更优”，也不能宣称普适 PSIS 最优。
- **全部 last 断点核查（[eval_t2_last_ky4.md](../reports/v2/r5_20261225/eval_t2_last_ky4.md)、[eval_last_t0_t1_ky4.md](../reports/v2/r5_20261225/eval_last_t0_t1_ky4.md)）**：`T2` last(u=4000) vs best(u=600) 1× `0.5174 vs 0.5113`；6× `0.3461 (P=0.404, R=0.312, r=0.642, PICP=0.894)` vs `0.3511 (P=0.324, R=0.414, r=0.600, PICP=0.936)`，无后期坍缩、仅精确率–召回率平滑迁移。`T0` last 稳健（1× `0.5230` / 6× `0.3671`，`r=0.6699`）；`T1` last 6× 显著退化至 `0.2924`（best `0.3474`，`−0.055`，`03.00` 掉至 `0.1234`），证实强预训练对照在 last 断点发生过拟合/域漂移。
- **推理效率实测（[timing.json](../reports/v2/r5_20261225/timing.json)，512 帧 × 512²，repeats=5，tile_xy=128，直接加法测时）**：CPU 解析臂（cold=hot，零显存）`I0_linear 5.178 s / 98.87 fps`（6× 4.651 s / 110.09 fps）、`I0_psis_st 7.643 s / 66.99 fps`（6× 7.154 s / 71.57 fps）、`I0_gauss 8.010 s / 63.92 fps`（6× 7.492 s / 68.34 fps）。GPU 网络臂（cold / hot 中位秒 · fps · peak reserved GiB，`timing.json` 原值保留 MiB）：`UNet3D 92.452 / 87.993 s · 5.54 fps · 1.22 GiB`、`T1 133.761 / 129.405 s · 3.83 fps · 1.07 GiB`、`T2 150.058 / 145.701 s · 3.41 fps · 4.04 GiB`、`T0 191.805 / 187.482 s · 2.67 fps · 4.56 GiB`。**诚实边界**：Neurofinder 真实帧率 **`6.75–8 Hz`**，所有神经模型均为离线重建基准，`2.67–5.54 fps` **未达实时**，不构成在线实时加速或实机三光子加速承诺。

### 4. 诚实负结果与适用边界（必须一并呈现）

1. **单倍率 `ky=4 · 6×` 下轻量专用 3D 模型 `T0` 仍居首**：`r5_t0_corrected` `0.3676`（5/5 胜解析最优 `I0_gauss_psis` `0.3401`，`r=0.6587`）领先预训练 `T2` `0.3511`（`−0.0165`，4 室等权 `−0.0232`）。自然图 / 0.3 Hz 预训练视觉骨干**并不自动优于无缺陷专用 3D 架构**；`ky=4 · 1×` 亦为 `T0 0.5186 > T2 0.5113`。
2. **原生 1× 高信噪比下解析插值具强竞争力**：`ky=2 · 1×` 最高为 `I0_gauss_psis 0.6606 > I0_psis_st 0.6586`（**不可写 `I0_psis_st` 三档皆最高**）；`ky=4 · 1×` PSIS 最高为 `I0_psis_st 0.5367`（纳入静态则 `r5_t2_full_static 0.5452` 更高）；`ky=8 · 1×` 为 `I0_psis_st 0.4595`。预训练相对 `T1` 有机制修复，但不构成对解析插值的全面优势。
3. **极端稀疏 `ky=8 · 1×` 是 `T2` 失效边界**：`T2 0.3878 < T1 0.4148 < I0_psis_st 0.4595`（4 室等权 `0.3886 / 0.4130 / 0.4552`），且 `ky=8 · 6×` `T2−T1 = −0.0034`。
4. **`M1` 跨光子融合（[fusion_diagnostic.md](../reports/v2/r5_20261225/fusion_diagnostic.md)）**：按重算实测，6× `T2 soft` 相对 `hard` 的 F1 `+0.0141` 主要价值在**压制硬替换误报爆炸**（`6.589 → 4.538 /min/cell`），且 `T1 const_blend / soft`（均 `0.3527`）同样具竞争力——**不宣称“soft 唯一稳健/已证明”**。`onset_lag_abs_ms` 100/100 ≥0；按臂拆分核验 `T1 none vs stored` MAE=0，`T2 soft vs stored` MAE `1.096e-4` / p99 `0.006724` / max `1.127`（成因为片内 tile 非线性融合先于余弦拼接、二者不可交换 + float16 缓存），`stored → offline soft` ΔF1 仅 `−0.0011 (1×) / −0.0013 (6×)`。离线诊断不能替代各融合模式独立重训的因果对照。
5. **`P2` 同总扫描行数时间预算回放（[temporal_budget.md](../reports/v2/r5_20261225/temporal_budget.md)）**：修正 4 相位预平均 bug 后按真正单次 25% 预算独立评分（4 起点各自独立插值与独立检测，再等权均值）：**1× 不可写“每帧稀疏全面胜出”**——`dense_every_fourth` linear `0.4785` / PCHIP `0.4788`，`I0_psis_st 0.5365 / T0 0.5179 / T2 0.5113` 领先，而 `T1 0.4694 / I0_gauss 0.4469` 低于 dense；**6× 则全部 5 个稀疏臂显著领先**：`T0 0.3672 / T2 0.3505 / T1 0.3471 / I0_psis_st 0.3332 / I0_gauss 0.3250` vs dense linear `0.2972` / PCHIP `0.2914`（`+0.028` 至 `+0.070`）。
6. **`U1` 事件可信度（[u1_event_confidence.md](../reports/v2/r5_20261225/u1_event_confidence.md)）**：6× 池化 Brier **`0.3508` 劣于常数基线 `0.2536`**，AUROC `0.5111`；20% 剔除时 `calibrated` TP 保留 `0.8629` 与 `brightness 0.8623` **几乎持平**（全参考召回 `0.3261`、剩余误报 `0.6594` vs `0.6597`）；1× FPR `0.4699` 劣于 `peak_height 0.4281`；跨室 ECE `0.2733 / 0.2916`（`03.00 6×` 达 `0.7557`）；`no_direct_hit_window2` 样本量为 0 不可推断。严格定位为**探索性风险排序提示**，不宣称已校准概率或可信事件概率。
7. **`S2` 冻结均值图检测器（[soma_detection_1x.md](../reports/v2/r5_20261225/soma_detection_1x.md)、[soma_detection_6x.md](../reports/v2/r5_20261225/soma_detection_6x.md)）**：6× 下 `T1 = 0.159` 接近稠密自比上限 `0.162`，而 `T2 = 0.021`、`I0_gauss_psis = 0.029` 严重退化；1× 全方法对象 F1 **`≤0.076`**（`I0_linear_psis 0.0756 > T0 0.0728`，Dense 参照 `0.162`）。`02.01 6× T2` 实测机理：`score P50=0.1563`、`>0.15` 占 `51.36%`、填洞 `93.34%`、最大连通域 `87.07%`、分水岭 800 区中 `704<16` 与 `12>500` 占 `95.50%` 面积、仅留 `84` 个碎点。S2 自动 ROI 事件使用每臂独立检测 + 贪心匹配（异于主表冻结 `test_at_z3` 协议）；检测器仅在 `00.08` 冻结，跨片域漂移明显；Suite2p 隔离安装经探测为 NO-GO（[suite2p_feasibility.md](../reports/v2/r5_20261225/suite2p_feasibility.md)）。**不宣称无人值守胞体恢复**。
8. **结构证据隔离（[s1_structure_audit.md](../reports/v2/r5_20261225/s1_structure_audit.md)）**：MiniVess 5-fold 与 Dryad 3P 均为历史 **ZYX 结构模型**（25% 名义预算），R5 的 TYX 功能方法未在该任务上评测，严禁把 ZYX clDice/PSNR 标成 `T2` 结果或宣称三维神经突起保真。
9. **论文科学主线与主张边界（[three_photon_protocol.md](../reports/v2/r5_20261225/three_photon_protocol.md)、[three_photon_fields.csv](../reports/v2/r5_20261225/three_photon_fields.csv)）**：严格限定在既往已查看的 **Neurofinder S1 5 片 4 室、已知专家 ROI、回顾性删行与模拟低光条件**下的工况分界与可信度审计：原生 1× 解析插值具强竞争力；低光 6× 下单倍率主格 `ky=4` 专用轻量 `T0` 领先、次要高覆盖格 `ky=2` 上 `T2` 领先。`T1/T2` 归因整套方法差异，**不支持**单独预训练增益、普适 PSIS 最优、无人值守胞体恢复、逐事件概率校准、真实动作电位恢复或实机三光子实时加速；`A1` 三光子字段与未来 Fig. 6 面板全部「待采集」。离线 `timing.json` 仅测 512 帧单倍率重建片段，神经模型 `2.67–5.54 fps` 未达 Neurofinder `6.75–8 Hz` 实时。

---

## 六、R6 (2026-12-28–29) 物理域根治、稳健时间 LOO 锚定与 25% 等扫描行预算闭环

> 全部数值直接核对 [`reports/v2/r6_20261228/summary.md`](../reports/v2/r6_20261228/summary.md) 及其底层 `metrics_per_movie.csv`（245 行）、`sampling_pairs.csv`（40 行）、`manifest.json`（15/15 done, 0 pending）与各阶段报告；复现命令见 [`commands.sh`](../reports/v2/r6_20261228/commands.sh)，双独立审阅方案见 [`review.md`](../reports/v2/r6_20261228/review.md)。R6 统一协议：`--dark-b0-mode border_p1_nonneg --tile-xy 128 --overlap-xy 16 --noise-estimation blind_obs --eval-native-at-all-factors --matcher optimal`；统一物理域 `raw_roi0`（`F_pix = scale*mu + offset`，不减 `dark_b0`；ROI 无偏有符号均值后轨迹非负截断；逐 ROI `P20` 作 `F0`；冻结参考目录共享 `f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))`）；主终点为冻结 raw-ADU 参考事件目录 `z=3` 等精度召回（1-to-1 optimal 匹配，±250 ms 容差），另列 4 外片、4 室等权、3 外室等权与最差片。**R6 修补了 R5 的 `border_p1` 负暗底、`v1_r5` 退化锚定与 `T2_static` 中心帧泄露三项旧口径，R5 及以下历史记录保持原样供追溯。**

### 1. 实际完成状态（核对至 `summary.md` 生成时间 `2026-12-29T20:02:39+00:00`，代码 `67df7e8` + 终审 P0 整改工作树）

| 阶段 | 状态 | 真实落盘产物 | 行数 / 条数 |
| --- | --- | --- | ---: |
| `Q1` 物理域 / dark_b0 / 冻结目录审计 | **done** | `domain_audit.csv`、`catalog_manifest.json`、`r5_to_r6_rescore.csv`、`q1_audit.md` | 792 / 360 |
| `Q2` `v2_r6_temporal_loo` 双门控回归 | **done** | `anchor_regression.csv`、`anchor_regression_summary.json`、`q2_anchor.md`（93 项：90 PASS + 3 旧公式预期 FAIL） | 93 |
| `P` 25% 等扫描行预算解析基线 | **done** | `budget_per_phase.csv`、`budget_paired.csv`、`budget_paired_diffs.csv`、`budget_froc.csv`、`budget_strata.csv`、`budget_meta.json`、`p_budget.md`（同窗 `[3,1597)` `tier4_dev_per_arm_per_snr` 主对照） | 570 / 290 / 4130 / 2470 / 580 |
| `A` 三光子应用接口 | **done** | `three_photon_readiness.md`、`three_photon_smoke/`（`PROXY_2P_SMOKE_NOT_3P_DATA`，无实测 3P；`NO_VALIDATED_3P`） | CLI 1 套 |
| `T1R/T2R` 配对重训 | **done** | `runs_v2/r6_20261228/r6_{t1r_control,t2r_full}__s0/`（各 4000 upd；`best@1200` / `best@1600`） | 2 臂 |
| 15 份统一评估 + `timing.json` | **done** | `eval_r6_{analytic_ky2,analytic_ky8,t0_analytic_ky4,t0_bridge_p1_6x_ky4,t0_ky2,t0_ky8,t1r_ky2,t1r_ky4,t1r_ky8,t1r_last_ky4,t2r_ky2,t2r_ky4,t2r_ky8,t2r_last_ky4,t2r_static_ky4}.json`（15/15 零 pending）、`timing.json`（7 个基础臂 / 10 条计时记录；神经臂为 1× 实测，无 6× 单独计时） | 15 / 8 |
| `TYX-S / M / U` 下游表 | **done** | `structure.csv`、`fusion.csv`、`uncertainty.csv`、`downstream_s_m_u.md`（U 为真 `raw_roi0` 重校准） | 80 / 80 / 748 |
| `P` 神经恢复臂接入 | **done** | `p_budget.md` 神经表（40 条同窗 `[3,1597)` 独立评分记录；与全窗 1600 帧 eval JSON 交叉对照 `max\|ΔF1\| = 0.0077`） | 40 |
| 主表汇总 | **done** | `metrics_per_movie.csv`、`event_counts.csv`、`froc.csv`、`sampling_pairs.csv`、`matched_operating_points.csv`、`manifest.json`、`summary.md` | 245 / 245 / 4655 / 40 / 33 |
| 终版图与源数据 | **done** | 4 主图 `fig1_problem_and_mechanism`、`fig2_equal_line_budget`、`fig3_calcium_fidelity_and_soma`、`fig4_operating_envelope_and_bounds` + 2 补充图 `supp_fig1_q1_q2_diagnostics`、`supp_fig2_fusion_uncertainty_timing`（PNG+PDF）；`source_data/*.csv` | 6 图 |
| 质量门与归档核验 | **done** | 全仓 `pytest spur_mpm/v2/tests` **361 passed, 0 failed, 0 xfailed**；`run_phase0_check` **4/4 PASS**；`sha256sum -c SHA256SUMS.txt` 90 项通过 | 361 / 4 |

> `manifest.json` 记录 `n_pending_stages=0`、`n_done_stages=20`、`eval_readiness = 15 done / 0 pending`。15 份 eval JSON 原始大文件归档于 `/ssd2/wjb/SPUR_MPM_v2_ssd2/r6_eval_jsons_20261228/` 并在 `reports/v2/r6_20261228/` 下以符号链接接入；`eval_jsons_ssd2` 为归档目录软链。

### 2. Q1 / Q2 / Q3 三大底层修复铁证

- **Q1 物理域根治（[q1_audit.md](../reports/v2/r6_20261228/q1_audit.md)）**：旧 `fit_movie_obs_norm` 取观测边框 P1 作 `dark_b0`，`03.00 6×`（读出 SD ~3695 ADU）估出 **`-8098.03 ADU`**，旧变换 `max(scale*mu + offset - dark_b0, 0)` 等效给全片每像素硬加 `+8098 ADU`，并令 `dark_offset_norm` 失真、盲估 `read_var` 塌缩为 `0`。R6 锁定 `dark_b0_mode='border_p1_nonneg'`（`max(0, P1)`）后 **`03.00 6×` `dark_b0` 由 `-8098.03 → 0.0`**，暗/干净边框保持精确 `0.0`；`border_median_nonneg` 仅保留为诊断对照（亮组织边框过度扣除）。统一主物理域改为 **`raw_roi0`**（不减 `dark_b0`，先 ROI 无偏有符号均值再轨迹非负截断，`signed` / `raw_pix0` 仅作敏感性）；单一事件表驱动全部事件指标，输出 19 点固定 `z` 网格 FROC、31 移位错时负对照、冻结 raw-ADU 参考目录（5 测试片 + `00.08` 开发片，`catalog_manifest.json`）。
- **Q2 稳健时间 LOO 锚定（[q2_anchor.md](../reports/v2/r6_20261228/q2_anchor.md)）**：`MaskNormalizedBaselineAnchor(anchor_version='v2_r6_temporal_loo')` 引入噪声尺度 `sigma_t` 与单光子步长 `1.1*alpha` 自适应死区、`torch.no_grad()` 偏移累加；`static` 未观测行改为对**已排除中心帧 `t`** 的观测行 `B(t)` 沿 Y 做 1D 线性插值，彻底移除 `i0_fallback` 中心帧泄露路径。回归实测 **93 项：90 PASS + 3 旧公式预期 FAIL**（硬门控 **71/71 PASS** + 额外稳健性 **19/19 PASS** + 3 行 `G1_constant_lowlight_diagnostic` 旧公式诊断预期失败 `-90.13% / -45.69% / -31.47%` vs `v2_r6 <1%`）并如实保留；恒定 6× 低光零偏置门控实测 `0.371%–1.203%`（阈值 5%），`max|ΔB(t)| == 0.0`。
- **Q3 `train.py` 峰时刻对齐选优（[review.md](../reports/v2/r6_20261228/review.md)）**：修复 `val_joint_func_score` 用 64 帧未对齐任意最大值读峰幅的倒挂 bug，改为真值峰时刻对齐 `p_amp = pt[t_gt] - p20(pt)`（`t_gt = argmax(gt)`）、修复验证首 batch `bi=0` 漏计、`update < 800` 禁刷 `best.pt` 并同时留存 `best/last`。实测扭转 **T2R `best@1600`（6× `ky=4` Event F1 `0.3635`）> `last@4000` `0.3447`（`+0.0188`，5/5 片）**；T1R `best@1200` 6× `0.3340` > `last@4000` `0.3275`（`+0.0065`，3/5 片）。

### 3. 首要结果 P：25% 等扫描行预算三层增益分解（[p_budget.md](../reports/v2/r6_20261228/p_budget.md)）

- **物理前提**：同 6× 噪声下等扫描行数对应「定像素驻留时间 + 多平面分时扫描（如 4 层 Z 栈轮扫）或 25% 占空比消隐」，**不是** 4× 连续积分曝光（后者每帧积分 4× 光子，单帧 SNR 提高 2×）；`P-C (ky4,kt1)` 承担 **4× 帧切换 / Y 回扫开销**；本实验是同一原生帧网格上的行预算回放，**不宣称实机加速**。每部录像每光子档先用 `seed=20261209` 生成同一份退化录像，三掩码只改观测位置；干净原片仅用于构建冻结参考目录与专家 ROI，无 `native_scale` 泄露。三种分配在全窗/有效窗扫描行数精确相等（`H=512` 全窗 204,800 / 有效窗 204,032 或 204,288；`H=498` 全窗 199,200 / 有效窗 198,453）。`P-B` 按已采帧 `j%2` 轮换奇偶行；`P-C-static` 为固定首行相位敏感性对照；`P-A` 4 起点 / `P-B` 2 起点 / `P-C` 1 起点各自独立插值与评分，仅对指标取等权均值，严禁先平均波形。
- **主对照（同窗 `[3,1597)`、同冻结目录 SHA256、`tier4_dev_per_arm_per_snr` linear，Event F1 5 测试片等权）**：解析 1× `P-A 0.4776 / P-B 0.4878 / P-C 0.5281`、6× `P-A 0.3106 / P-B 0.3341 / P-C 0.3316`；神经同窗 1× `T0 0.5176 / T1R 0.4695 / T2R 0.5216 / UNet3D 0.4777`、6× `T0 0.3686 / T1R 0.3331 / T2R 0.3630 / UNet3D 0.2672`（与全窗 1600 帧 `eval_r6_*.json` 交叉对照 `max|ΔF1| = 0.0077`，源于 6 帧边界窗差 + float16 mu 缓存精度，如实保留非零差）。开发集 `00.08` 选参严格隔离，5 测试片不参与选参；帧切换 `399 / 799 / 1599`，`UNet3D 6×` FROC 锚点为 `NA (3/5 reached)`。
- **三层配对差（vs `tier4`，5 片均值 / 逐片胜负比，1× / 6×）**：采样 `P-B−P-A +0.0102 (3/5) / +0.0234 (5/5)`、`P-C−P-A +0.0504 (4/5) / +0.0209 (4/5)`；同输入神经 `T2R−T1R +0.0521 (5/5) / +0.0299 (5/5)`、`T2R−P-C −0.0065 (1/5) / +0.0314 (4/5)`、`T0−P-C −0.0105 (1/5) / +0.0370 (5/5)`；系统 `T2R−P-A +0.0439 (5/5) / +0.0524 (5/5)`、`T2R−P-B +0.0338 (4/5) / +0.0289 (4/5)`。并列披露 `tier3_dev_joint_pooled (0.8, 0.15)` 敏感性：`1× T2R−P-C` 翻转为 `+0.0673`、`1× T2R−P-B` 保持 `+0.0370`；系统对比符号随解析对照档定义而变，不预设符号。

> **诚实边界**：同窗主对照下 `1× T2R−P-C = −0.0065`（1/5 胜）与 `T0−P-C = −0.0105`（1/5 胜）均为负，解析 `P-C 0.5281` 仍高于 `T2R 0.5216`；6× 系统增益全面翻正（`T2R−P-C +0.0314`、`T2R−P-B +0.0289`、`T2R−P-A +0.0524`）。**`P-A` / `P-B` 无对应神经重训模型**，不可外推为同预算神经公平比较；`P-C` 的 4× 帧切换/Y 回扫成本未折算为吞吐量，P 为行预算回放而非实机加速。Stage 2 神经缓存接入 40 条同窗测试臂记录，严格同目录 SHA256 / `n_ref` / `f0_floor` 独立评分，绝不以全窗 eval JSON 覆盖。

### 4. 六工况主表（`ky ∈ {2,4,8} × {1×,6×}`，5 测试片 / 4 室等权均值 Event F1，`psis` + `border_p1_nonneg`）

| 条件 | `I0_psis_st` | `I0_gauss_psis` | `r5_t0_corrected`（T0） | `r6_t1r_control`（T1R） | `r6_t2r_full`（T2R） | `T2R − T1R` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ky=2 · 1×` | 0.6585 | **0.6606** | 0.6174 | 0.6224 | 0.6512 | **+0.0288**（5/5） |
| `ky=2 · 6×` | 0.3885 | 0.3916 | 0.4006 | 0.3847 | **0.4251** | **+0.0404**（5/5） |
| `ky=4 · 1×` | **0.5367** | 0.5089 | 0.5179 | 0.4709 | 0.5223 | **+0.0514**（5/5） |
| `ky=4 · 6×` | 0.3309 | 0.3402 | **0.3691** | 0.3340 | 0.3635 | **+0.0295**（5/5） |
| `ky=8 · 1×` | **0.4595** | 0.3819 | 0.4173 | 0.3822 | 0.4064 | **+0.0242**（3/5） |
| `ky=8 · 6×` | 0.2824 | 0.2609 | **0.2911** | 0.2801 | 0.2874 | **+0.0073**（4/5） |

- **`T2R − T1R` 在 6/6 全工况为正**（逐片胜负 5/5、5/5、5/5、5/5、3/5、4/5），同源配对预训练增益方向在 R6 修复后保持一致。
- **`ky=2 · 6×` 下 `T2R 0.4251` 为全场第一**（超 `T0 0.4006`、最佳解析 `I0_gauss_psis 0.3916`、`T1R 0.3847`；误报 `2.343/min/cell` 低于解析 `I0_gauss_psis 4.185` / `I0_psis_st 4.449`）。
- **`ky=4 · 6×` 下 `T0 0.3691 ≈ T2R 0.3635`，且均胜 PSIS 解析最优 `0.3402`（含 Static 解析时为 `I0_gauss_static 0.3441`）**；T2R `best@1600`（0.3635）显著高于 `last@4000`（0.3447，`+0.0188`，5/5 片）。
- **`ky=8 · 6×` 下 `T0 0.2911 ≈ T2R 0.2874`**，两者误报 `2.185 / 2.376` 较解析 `I0_psis_st 7.308` / `I0_linear_psis 12.158` 降低 **3–5×**。
- **`ky=4 · 1×` 下解析 `I0_psis_st 0.5367` 仍最高**；`ky=8 · 1×` 下 `I0_psis_st 0.4595 > T0 0.4173 > T2R 0.4064`。R6 不再宣称神经网络在 1× 已知专家 ROI 下全面领先解析插值。

### 5. TYX-S / M / U 与计时（[downstream_s_m_u.md](../reports/v2/r6_20261228/downstream_s_m_u.md)、[timing.json](../reports/v2/r6_20261228/timing.json)）

- **TYX-S 胞体结构保真**（5 测试片 6× 均值，专家 ROI 掩码投影指标，非自动分割）：`T2R` 全面优于 `T0`——胞体均值投影对比保留 **`0.9922` vs `0.7281`**、活动投影保留 **`0.6818` vs `0.4971`**、边界 Sobel 梯度保留 **`0.4132` vs `0.3239`**、单向近邻串扰漏率 **`0.1196` vs `0.1393`**。
- **M 拼接前 4 路融合**（同一预测单次前向，`none / hard / fixed / soft`）：6× 下 `soft PG-DC` 相对 `hard` 压低误报 **56–59%**（`T0 5.475 → 2.231`、`T2R 5.507 → 2.397 /min/cell`）且同时提高 F1（`T0 0.3615 → 0.3690`、`T2R 0.3494 → 0.3635`）；`soft` 与默认存储 `mu` 完全一致（max diff 0.0），pre-stitch 消除跨模式拼接顺序误差（max|soft − stored_mu| = 0.0）；残余 tile 边界梯度比在 6× soft 上为 T2R 1.47–2.17（均值 1.805），T0 1.33–4.23（均值 2.349；02.01=4.231 vs clean_ref 1.142）。定位为单次前向融合诊断，非独立重训因果对照。
- **U 不确定性（真 `raw_roi0` 重校准，`00.08 calib [1700,3336)` 重拟合 `q90`，5 片均值 1× / 6×）**：`T0` **`0.8963 / 0.8707`**（1× 最贴名义 90%）、`T1R` **`0.8640 / 0.8163`**、`T2R` **`0.9159 / 0.8839`**（6× 最贴名义 90%）、`UNet3D` **`0.8273 / 0.6519`**（6× 较旧域 `legacy 0.8249` 骤降 `-0.1730`，彻底暴露低覆盖；旧域 `roi_picp90` 仅作敏感性，绝不与主表混用）。**诚实保留事件级负结果**：`T2R` 对 FP 的风险排序 AUROC 仅 `0.459–0.588`（`sigma_dff / rel_unc / calibrated_fp / calibrated_amp`，接近随机 0.5；`peak_height` 基线亦仅 `0.556–0.611`），事件级风险排序为弱结果，未做任何软化。
- **A 三光子接口（仍限定 `NO_VALIDATED_3P` 接口烟测）**：`observed_lines = 512 / 2048 (25%)`、`observed_pixels = 32,768 / 131,072`，归一化后 `i0` + `blind_obs` 预处理；冻结 `T0 mu_adu_max = 763.98` / R6 `T1R mu_adu_max = 492.81` 正常量级烟测通过（`PROXY_2P_SMOKE_NOT_3P_DATA`），无实测 3P 数据。
- **`timing.json`**（512 帧 × 512²，`repeats=5`，`tile_xy=128`，`border_p1_nonneg`）：CPU 解析 `I0_linear 93.5–102.2 fps`、`I0_psis_st 63.8–66.9 fps`、`I0_gauss 61.4–65.9 fps`（零显存）；GPU 神经臂 **`T0 3.21 fps`、`T1R 3.06 fps`、`T2R 2.60 fps`**（`UNet3D 6.78 fps`；peak reserved `T0 4668 MB`、`T1R 1168 MB`、`T2R 4188 MB`）。**神经臂 `2.60–3.21 fps` 未达 Neurofinder `6.75–8 Hz` 实时**，不构成实机在线加速证据。

### 6. 诚实边界与负结果汇总（必须与正结果并列）

1. **1× 已知专家 ROI 下解析插值仍强**：`ky=2 1×` 最高 `I0_gauss_psis 0.6606`；`ky=4 1×` `I0_psis_st 0.5367 > T2R 0.5223`；`ky=8 1×` `I0_psis_st 0.4595 > T0 0.4173 > T2R 0.4064`。同窗 `[3,1597)` `tier4` 主对照下 P 回放 1× `T2R−P-C = −0.0065`（1/5 胜）、`T2R−P-B = +0.0338`（4/5）、`T0−P-C = −0.0105`（1/5 胜），6× 系统增益全面翻正；`tier3_dev_joint_pooled (0.8, 0.15)` 敏感性下 `1× T2R−P-C` 翻转为 `+0.0673`。
2. **6× 全参考 ADU 峰幅收缩未消除**：5 片均值全参考峰高相对偏差 `T0 -70.8%`、`T2R -74.6%`（`ky=4 6×`），模型仍系统低估原始 ADU 峰幅，仅 ΔF/F 事件指标与波形保真改善。
3. **`static` 中心帧泄露修补后 `T2R PSIS vs Static` 几乎打平**：`ky=4` Event F1 差 `PSIS−Static = -0.0027 (1×) / -0.0036 (6×)`（逐片 1/5、2/5 胜）；R6 锚定与 `static` 插值已彻底排除中心帧泄露路径，但 6× 下 `static` 不再劣于 `PSIS`，不宣称 `PSIS` 普遍最优。
4. **`03.00` 最难外室仍退化**：`T2R` `ky=4 6×` 在 `neurofinder.03.00` 仅 **`0.2253`**（`T0 0.2502`），跨实验室域偏移仍是主要瓶颈。
5. **`T3` 按预注册门控维持 0 次不加训**：`T1R/T2R` 完成后未凭主观追加第三臂，未在测试集挑臂。
6. **无实测三光子数据**：A 栏仅交付元数据校验 + TIFF/NPY 读取 + 行预算掩码回放 + 冻结权重 CPU 推理 CLI，以 `PROXY_2P_SMOKE_NOT_3P_DATA` 2P 替代切片跑通端到端烟雾（`NO_VALIDATED_3P`：`observed_lines = 512 / 2048 (25%)`、`observed_pixels = 32,768 / 131,072`，归一化后 `i0` + `blind_obs`，`T0 mu_adu_max = 763.98` / `T1R mu_adu_max = 492.81`）；全部三光子实测字段「待采集」，**不画空白 Fig. 5/6 三光子主图**，不宣称高速活体三光子功能成像或真实放电恢复。
7. **其他既有边界**：5 部测试片 / 4 外片 / 4 室（`01.00` 与 `01.01` 同室先平均），样本量有限，不做显著性声明；`P` 为同帧网格行预算回放、不折算 `P-C` 4× 帧切换/Y 回扫开销、不宣称实机加速；`P-A/P-B` 无神经重训模型；`M` 为同预测单次前向融合诊断；`U` 事件级 FP AUROC 接近随机、`UNet3D 6×` 真 `raw_roi0` 覆盖仅 `0.6519`；Q2 仅 3 行旧公式诊断预期失败照旧保留；`static` 与 `psis` 配对差为描述性观察。
