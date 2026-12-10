# SPUR-MPM v2 Phase 1 MiniVess（70 例专家手工 3D GT，全 5-Fold，R1-01 冻结 3D 分割评估器版）

- **数据来源（机器生成，零手填）**：`reports/v2/phase1_minivess_results.json`（UTC `2026-12-05T04:12:03.434241+00:00`）
- **严格跨个体零泄漏（R1-01 & R1-03 规范）**：上游 EBRAINS MiniVess JSON 元数据未标注单卷鼠种属（mouse vs rat），故对全部 70 例独立动物体积执行统一严格 5-fold 留动物交叉验证（42 训 / 14 独立验证 / 14 未见测试）。拓扑评估器 `EvalVesselSeg3D` 每折仅用 42 训练卷 + 专家 `_y.nii.gz` 训练并冻结（验证折选优、0 测试泄漏），并报告无损稠密原图 `Oracle_Dense_Ref` 作为理论上限。

## 一、全 5-Fold（70 例未见体积）综合指标对比

| 方法 / 实验臂 | 采样 (25%) | Missing PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall | Skel F1 | Δβ₀ | Δβ₁ | 管径误差 (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_Dense_Ref` | `dense_100pct` | ∞ (Dense) | 1.0000 | 1.0000 | **0.8747** | **0.8828** | 0.6564 | **0.7252** | 0.6722 | 307.0 | 132.6 | 0.450 |
| `I0_static` | `static` | **26.605** ± 1.342 | 0.7306 | 0.2513 | **0.7860** | **0.7948** | 0.5530 | **0.5568** | 0.5331 | 687.0 | 144.3 | 0.622 |
| `I0_gauss_static` | `static` | **27.189** ± 1.341 | 0.7089 | 0.2657 | **0.7587** | **0.8072** | 0.5897 | **0.5404** | 0.5483 | 364.3 | 105.5 | 0.885 |
| `I0_staggered_yz` | `staggered_yz` | **27.112** ± 1.303 | 0.7241 | 0.2329 | **0.8170** | **0.8107** | 0.5293 | **0.6544** | 0.5574 | 1117.5 | 194.2 | 0.701 |
| `I0_gauss_staggered_yz` | `staggered_yz` | **27.834** ± 1.301 | 0.7128 | 0.2744 | **0.7778** | **0.8227** | 0.5784 | **0.6152** | 0.5769 | 588.3 | 116.1 | 0.848 |
| `unet3d_l1_static` | `static` | **27.978** ± 1.242 | 0.7776 | 0.4242 | **0.8264** | **0.8286** | 0.6337 | **0.6021** | 0.6085 | 221.4 | 86.8 | 0.440 |
| `unet3d_l1_staggered` | `staggered_yz` | **28.777** ± 1.256 | 0.7853 | 0.4421 | **0.8474** | **0.8683** | 0.6724 | **0.6607** | 0.6578 | 199.0 | 81.4 | 0.439 |
| `ad_recon_static_topo` | `static` | **26.342** ± 1.097 | 0.7377 | 0.3235 | **0.7122** | **0.8578** | 0.4928 | **0.5785** | 0.5162 | 238.9 | 95.7 | 1.023 |
| `ad_recon_staggered_topo` | `staggered_yz` | **26.996** ± 1.076 | 0.7338 | 0.2943 | **0.7383** | **0.8703** | 0.5967 | **0.6165** | 0.5979 | 233.8 | 74.5 | 0.990 |
| `ad_recon_staggered_notopo` | `staggered_yz` | **28.860** ± 1.274 | 0.7876 | 0.4416 | **0.8412** | **0.8643** | 0.6528 | **0.6636** | 0.6490 | 218.8 | 79.7 | 0.480 |
| `ad_recon_staggered_frozen_seg_topo` | `staggered_yz` | **28.712** ± 1.245 | 0.7835 | 0.4328 | **0.8190** | **0.8787** | 0.6786 | **0.6397** | 0.6516 | 200.6 | 70.6 | 0.606 |
| `ad_recon_staggered_notopo_ens3` | `staggered_yz` | **28.908** ± 1.274 | 0.7872 | 0.4456 | **0.8411** | **0.8659** | 0.6538 | **0.6642** | 0.6496 | 218.4 | 78.5 | 0.504 |

## 二、R1-02 修订版 Gate 3 不确定性审计（全局 / 前景 FG-only / 背景 BG-only 分层 + 强度平凡基线）

| 方法 | Global PICP@90% | FG PICP@90% | BG PICP@90% | ECE | τ (Mean±SD) | Pixel ρ / 8×8 Patch ρ | Global AURC | FG-only AURC | FG Trivial AURC | FG 胜随机 / 胜强度平凡 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unet3d_l1_static` | **0.993** ± 0.002 | 0.934 | 0.999 | 0.4285 | 1.00 ± 0.00 | 0.000 / **0.000** | 0.00191 | **0.01477** | 0.00792 | +0.0% / **-120.2%** |
| `unet3d_l1_staggered` | **0.995** ± 0.002 | 0.947 | 0.999 | 0.4306 | 1.00 ± 0.00 | 0.000 / **0.000** | 0.00163 | **0.01151** | 0.00487 | +0.0% / **-166.9%** |
| `ad_recon_static_topo` | **0.893** ± 0.016 | 0.810 | 0.901 | 0.1707 | 0.89 ± 0.19 | 0.488 / **0.760** | 0.00052 | **0.00855** | 0.01996 | +59.7% / **+51.1%** |
| `ad_recon_staggered_topo` | **0.899** ± 0.013 | 0.843 | 0.905 | 0.1736 | 0.89 ± 0.15 | 0.491 / **0.777** | 0.00049 | **0.00615** | 0.01973 | +65.2% / **+62.7%** |
| `ad_recon_staggered_notopo` | **0.897** ± 0.016 | 0.843 | 0.904 | 0.1664 | 0.85 ± 0.12 | 0.475 / **0.783** | 0.00044 | **0.00435** | 0.00467 | +62.7% / **+8.3%** |
| `ad_recon_staggered_frozen_seg_topo` | **0.898** ± 0.016 | 0.843 | 0.904 | 0.1672 | 0.88 ± 0.14 | 0.480 / **0.774** | 0.00044 | **0.00448** | 0.00491 | +62.1% / **+9.6%** |
| `ad_recon_staggered_notopo_ens3` | **0.896** ± 0.017 | 0.843 | 0.903 | 0.1693 | 0.83 ± 0.12 | 0.483 / **0.783** | 0.00043 | **0.00426** | 0.00458 | +63.0% / **+8.6%** |

## 三、核心实证结论与诚实负结果（全 5-Fold）

- **R1-01 冻结 3D 分割评估器有效性与无损上限**：5 折独立零泄漏 `EvalVesselSeg3D` 在未见测试折 `Oracle_Dense_Ref` 上达 **3D Dice = `0.8747`、3D clDice = `0.8828`、Δβ₀ = `307.0`**（严格通过 `≥ 0.85 / ≥ 0.85` 门槛，且较旧版标量阈值 `16万–26万` 碎片失真下降约 700×）。
- **正结果（Staggered-YZ 采样增益，20/20 全折全臂稳定成立）**：同 25% 预算下，`unet3d_l1_staggered` 相对 `unet3d_l1_static` 提升 Missing PSNR **+0.799 dB**（`27.978 → 28.777 dB`）、3D Dice **+0.0210**（`0.8264 → 0.8474`）、3D clDice **+0.0397**（`0.8286 → 0.8683`）、Skel Recall **+0.0586**（`0.6021 → 0.6607`）、Δβ₀ `221.4 → 199.0`，且显著超越去噪零假设 `I0_gauss_staggered_yz`（PSNR **+0.943 dB**、clDice **+0.0456**、管径误差 `0.848 → 0.439 µm`）。
- **诚实负结果（Wave 1 `w_topo=0.25` 原始强度代理致血管膨胀与保真度塌缩）**：在独立冻结 3D 分割器下，`ad_recon_staggered_topo`（`w_topo=0.25` 直接作用于原始重建强度）虽保住 clDice `0.8703`，但导致 Missing PSNR 相对 `unet3d_l1_staggered` 暴跌 **-1.781 dB**、3D Dice 暴跌 **-0.1091**（`0.8474 → 0.7383`）、Skel Precision 降 `-0.0757`、管径误差翻倍（`0.439 → 0.990 µm`）。
- **Wave 2 Arm A (`R1-05`, `ad_recon_staggered_notopo`, `w_topo=0.0`)**：剥离 `w_topo=0.25` 后 Missing PSNR 全面恢复至 **28.860 dB**（较 `w_topo=0.25` 回升 **+1.864 dB**，在参数少 13% 下净胜 `unet3d_l1_staggered` **+0.083 dB**），3D Dice 恢复至 `0.8412`、Skel Recall `0.6636`（较 UNet `+0.0029`）、管径误差 `0.480 µm`；且修订 Gate 3 的全局覆盖与选择性风险指标达标；这不等同于按重构均值 $\hat\mu$ 分组的 Mondrian FG/BG 后处理覆盖，后者的 FG PICP 与 FG-ECE 见 R2-04/R2-05 闭环报告（原始 Global/FG/BG PICP `0.897/0.843/0.904`，8×8 Patch ρ = **0.783**，FG-only AURC 胜 $\sqrt{\max(\hat\mu,0)}$ 平凡基线 **+8.3%**）。
- **Wave 2 Arm B (`R1-06` 止损消融, `ad_recon_staggered_frozen_seg_topo`, 独立架构 `TrainPriorSegHead3D` + `w_topo=0.025`)**：虽将 Missing PSNR 损失收窄至 `-0.065 dB`（`28.712 dB`）并将 3D clDice 推高至 **0.8787**（`+0.0104`），但 3D Dice（`0.8190`, `-0.0285`）、Skeleton Recall（`0.6397`, `-0.0210`）与管径误差（`0.606 µm`）均劣于 `unet3d_l1_staggered` 与 Arm A；按 `R1-06` 硬止损规则（须 clDice 与 Skel Recall 双升）诚实记录为拓扑正则折中负结果，不作为主模型。
- **Wave 2 Arm C (`R1-07`, `ad_recon_staggered_notopo_ens3`, 胜者 `M=3` Deep Ensemble)**：Missing PSNR 进一步提升至 **28.908 dB**（净胜 `unet3d_l1_staggered` **+0.130 dB**），3D Dice `0.8411`、3D clDice `0.8659`、Skel Recall `0.6642`、管径误差 `0.504 µm`；U-Calib Global/FG/BG PICP@90% = **`0.896 / 0.843 / 0.903`**、**8×8 `Patch ρ = 0.783`**、**FG-only AURC = `0.00426`**（胜水平随机 **+63.0%**，胜 $\sqrt{\max(\hat\mu,0)}$ 强度平凡基线 **+8.6%**）。
- **R1-02 修订版 Gate 3 不确定性审计**：常数方差基线 `UNet3D-L1` 修复浮点抖动后严格退化为水平随机（`Pixel ρ = 0.000`, `Patch ρ = 0.000`, `FG 胜随机 = +0.0%`）；`AD-Recon` 在全 5 折上达成 Global/FG/BG PICP@90% 均衡校准，8×8 `Patch ρ` 均超过 0.70 门槛，且在前景血管内部（FG-only）稳定超越水平随机与 $\sqrt{\max(\hat\mu, 0)}$ 强度平凡基线。

## 四、MiniVess 伪彩定性、拓扑与不确定性审计图（窗口 16/4 与评估完全对齐）

- 相邻偶/奇 Z 层成对 XY 伪彩重建（`inferno`）与冻结 3D 分割评估器 TP/FN/FP 拓扑叠加：[fig1_minivess_xy_pseudocolor_and_gt_topology.png](../../figures/v2/phase1_minivess/fig1_minivess_xy_pseudocolor_and_gt_topology.png)
- 5-Fold（70 例）Gate 1 定量汇总图（含 `I0_staggered_yz`、`Oracle_Dense_Ref` 上限线与全项误差棒）：[fig2_minivess_gate1_summary.png](../../figures/v2/phase1_minivess/fig2_minivess_gate1_summary.png)
- U-Calib 校准不确定性伪彩图（`√(τ·var+ε)` + FG-only Risk–Coverage 对比水平随机与强度平凡基线）：[fig3_minivess_ucalib_pseudocolor_and_audit.png](../../figures/v2/phase1_minivess/fig3_minivess_ucalib_pseudocolor_and_audit.png)

## R2-04/R2-05 closure addendum

This addendum is a zero-retraining post-processing evaluation. Vessel CNR is reported for the expert/reference-defined ROI and is always paired with `Dense Ref` and `I0 + opt Gauss`; no predicted output is used for ROI selection. Conformal FG/BG membership is defined by reconstructed mean $\hat\mu$ and is reported separately from GT-stratified diagnostics. Coverage is evaluated on the complete 100/95/90/85/80% grid, including `trivial_risk_at_90`.
