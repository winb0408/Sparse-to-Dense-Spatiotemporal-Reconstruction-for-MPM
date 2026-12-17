# SPUR-MPM 项目进度与状态总览（中文）

> **更新时间**：2026-12-17（Phase 1 CNR/R2 闭环、Phase 1 八页图册、Phase 2 Wave 1 全量 16/16 runs 训评与压力深析、全项目审阅手册均已落盘；待独立 R3 复审后决定是否启动 Wave 2）  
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
| **v2 Phase 2 Wave 1（Neurofinder S1）** | **COMPLETE · 待 R3 独立复审** | 11 包只读数据 `data_v2/08_func_neurofinder/`；`cache_v2/neurofinder_npy` → `/ssd2/wjb/SPUR_MPM_v2_ssd2/neurofinder_npy`，`runs_v2/phase2_neurofinder` → `/ssd2/wjb/SPUR_MPM_v2_ssd2/phase2_runs`。全部 **16/16 runs** 与 5 部测试片全长评估（17,325 帧 / 1,729 专家 ROI / 245 项评测，扫 1×/4×/6×/10×）已完结，见 [Wave 1 原始汇总](../reports/v2/phase2_neurofinder_results.md) 与 [深度分析与压力图表](../reports/v2/phase2_wave1_analysis_20261217/README.zh-CN.md) |
| **v2 Phase 2 Wave 2（$k_y\in\{2,8\}$ + LOLO）** | **NOT STARTED（门控等待）** | 须待 R3 复审收口 ROI 物理域校准口径、低光方差头异常 NLL、等预算对比及 `03.00` 域偏移诊断后再决策启动 |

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
- **下一步优先级**：将全部阶段成果与 [全景审阅手册](../reports/v2/review_dossier/index.html) 同步至 GitHub，开展独立 **R3 复审**，优先修整物理域校准、低光方差头数值稳定性与等预算对照，经批准后再决策是否启动 Wave 2。
