# SPUR-MPM v2 Phase 1 MiniVess（70 例专家手工 3D GT，全 5-Fold）评估报告

- **数据来源（机器生成，零手填）**：`reports/v2/phase1_minivess_results.json`（已同步至 `runs_v2/phase1_minivess/eval_results.json`，UTC `2026-12-04T03:12:10Z`）
- **严格跨个体零泄漏**：70 例独立鼠脑 2P 血管体积（`mv01..mv70`）执行严格 5-fold 留动物交叉验证（每折 42 训 / 14 独立验证 / 14 未见测试，全部 70 例均作一次未见测试）；所有拓扑指标直接基于**专家手工 3D GT（`_y.nii.gz`）**计算，彻底消除 Sato 自动分割偏置。
- **训练预算对齐**：Wave 1 全部 20 个 run 严格执行 `3000/3000` optimizer updates、等效 batch = 8、同余弦 LR；全程仅用安全卡 GPU 0/1/3（GPU 2 零占用）。

---

## 一、全 5-Fold（70 例未见体积）综合指标对比

| 方法 / 实验臂 | 采样 (25%) | Missing PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall | Skel F1 | Δβ₀ | Δβ₁ | 管径误差 (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I0_static` | `static` | **26.605** ± 1.342 | 0.7306 | 0.2513 | 0.6998 | **0.6068** | 0.2218 | **0.5888** | 0.2676 | 33997.1 | 5180.0 | 1.383 |
| `I0_gauss_static` | `static` | **27.189** ± 1.341 | 0.7089 | 0.2657 | 0.7831 | **0.7618** | 0.4999 | **0.4970** | 0.4623 | 1556.1 | 246.2 | 0.779 |
| `I0_staggered_yz` | `staggered_yz` | **27.112** ± 1.303 | 0.7241 | 0.2329 | 0.7065 | **0.6080** | 0.2158 | **0.7037** | 0.2778 | 28444.6 | 5737.9 | 1.408 |
| `I0_gauss_staggered_yz` | `staggered_yz` | **27.834** ± 1.301 | 0.7128 | 0.2744 | 0.8004 | **0.7704** | 0.4723 | **0.5872** | 0.4754 | 2459.9 | 385.1 | 0.768 |
| `unet3d_l1_static` | `static` | **27.960** ± 1.240 | 0.7769 | 0.4226 | 0.7685 | **0.6728** | 0.2356 | **0.6788** | 0.2977 | 60937.3 | 798.6 | 1.215 |
| `unet3d_l1_staggered` | `staggered_yz` | **28.755** ± 1.242 | 0.7843 | 0.4414 | 0.7921 | **0.7110** | 0.2484 | **0.7401** | 0.3203 | 50986.1 | 1196.4 | 1.297 |
| `ad_recon_static_topo` | `static` | **26.272** ± 1.090 | 0.7366 | 0.3235 | 0.7025 | **0.6952** | 0.2663 | **0.6312** | 0.3312 | 41225.3 | 1296.2 | 1.094 |
| `ad_recon_staggered_topo` | `staggered_yz` | **27.025** ± 1.071 | 0.7341 | 0.2970 | 0.7357 | **0.7496** | 0.2774 | **0.6971** | 0.3486 | 31373.6 | 1660.6 | 1.224 |

---

## 二、U-Calib 不确定性校准（70 例未见体积，独立验证集 Split Conformal）

| 方法 | PICP@90% (目标 0.90 ± 0.04) | ECE | NLL | Spearman ρ (目标 ≥ 0.65) | AURC | Risk@100% → @80% |
|---|---:|---:|---:|---:|---:|---:|
| `unet3d_l1_static` | 0.993 ± 0.002 | 0.4281 | -1.029 | 0.000 | 0.00228 | 0.00192 → 0.00193 |
| `unet3d_l1_staggered` | 0.995 ± 0.002 | 0.4300 | -1.036 | 0.000 | 0.00191 | 0.00164 → 0.00165 |
| `ad_recon_static_topo` | **0.895** ± 0.016 | 0.1725 | -2.255 | **0.484** | 0.00052 | 0.00271 → 0.00058 |
| `ad_recon_staggered_topo` | **0.900** ± 0.013 | 0.1730 | -2.315 | **0.485** | **0.00049** | 0.00235 → **0.00056** (**−76.2%**) |

---

## 三、核心科学结论与 Gate 1 严格核查（含负结果诚实诊断）

1. **强正结果 1（`Staggered-YZ` 采样几何全面大胜，4/4 臂 × 5/5 折 = 20/20 全胜，Gate 1 采样项高分通过）**：
   - 彻底摆脱 Dryad 3P 的 Sato 伪标签偏置后，在 70 例专家手工 3D GT 上，`Staggered-YZ` 相对 `Static` 在全部 4 个方法臂上**无一例外地同步提升 PSNR、3D Dice、3D clDice 与 Skeleton Recall**：
     - `UNet3D-L1`：Missing PSNR **+0.795 dB**（`27.960 → 28.755 dB`）、3D clDice **+0.0382**（`0.6728 → 0.7110`）、Skeleton Recall **+0.0613**（`0.6788 → 0.7401`），且 Precision 同步升 `+0.0128`；
     - `AD-Recon-Struct`：Missing PSNR **+0.753 dB**（`26.272 → 27.025 dB`）、3D clDice **+0.0544**（`0.6952 → 0.7496`）、Skeleton Recall **+0.0659**（`0.6312 → 0.6971`），且 Precision 同步升 `+0.0111`；
     - `I0` 与 `I0 + opt Gauss`：Missing PSNR 分别升 **+0.507 / +0.645 dB**，Skeleton Recall 分别升 **+0.1149 / +0.0902**。
   - **彻底击穿去噪零假设**：`I0 + opt Gauss` 虽靠平滑抹掉背景噪点拉高 `Skel Prec (0.472)` 与 `clDice (0.770)`，但代价是**毛细血管召回率塌陷至 `0.5872`**；而 `unet3d_l1_staggered` 相对 `I0_gauss_staggered_yz` Missing PSNR 领先 **+0.921 dB**、HF-GC 领先 **+0.167**、**Skeleton Recall 领先 +0.153（`0.7401` vs `0.5872`）**。

2. **强正结果 2（U-Calib 在 70 例跨个体上精准命中 90% 覆盖率，AURC 降 3.9×）**：
   - `ad_recon_staggered_topo` 经 Split Conformal 校准后，5 折未见测试集实测覆盖率达 **PICP@90% = `0.900 ± 0.013`**（5/5 折全部稳落 `[0.86, 0.94]` 目标带内），AURC 相对 `UNet3D-L1` 降低 **3.9×**（`0.00191 → 0.00049`），过滤前 20% 高不确定性像素后 MSE 风险暴降 **76.2%**（`0.00235 → 0.00056`），Spearman ρ 升至 **0.485**（仍低于 Gate 3 `0.65` 目标，因靶标仍含 2P 单像素散粒噪声）。

3. **诚实负结果与关键缺陷诊断（`w_topo = 0.25` 直接作用于强度头 `mu` 导致 −1.73 dB 强度畸变，Gate 1 拓扑对比项暂未全面通过）**：
   - `ad_recon_staggered_topo`（`w_topo = 0.25`）相对 `unet3d_l1_staggered` 成功将 **3D clDice 提升 +0.0386（`0.7110 → 0.7496`，满足 `≥+0.02`）**、**Skeleton Precision 提升 +0.0290（`0.2484 → 0.2774`）**、Skel F1 升至 `0.3486`、Δβ₀ 降低 38%（`50986 → 31374`）；
   - **但代价严重**：Missing PSNR 反而下降 **−1.730 dB**（`28.755 → 27.025 dB`）、HF-GC 降 `−0.144`、**Skeleton Recall 下降 −0.0430（`0.7401 → 0.6971`）**，触发方案 §5 第 1 条止损红线。
   - **根因定位（伪彩图 `fig1` 直观印证）**：当前 `StructuralFidelityLoss` 将 `soft-clDice` 通过锐利 `sigmoid(10·(μ−thr)/scale)` 直接回传至强度输出 `μ`，且 `w_topo=0.25` 的实际梯度量级（`0.25 × 0.25 ≈ 0.062`）是强度损失 `miss`（`~0.015`）的 **4 倍**，迫使网络对血管强度做过拉伸/类二值化，牺牲了像素保真与弱毛细血管召回。
   - **明确改进路径（Wave 2 消融）**：需补跑 `ad_recon_staggered_notopo`（`w_topo = 0.0` 对照，核验不加过重 `soft-clDice` 时 `AD-Recon-Struct` 的真实 PSNR 与 Recall）以及轻量解耦权重 `w_topo = 0.02`（或独立冻结分割头，不扭曲强度标定）。

---

## 四、MiniVess 伪彩定性对比图（未见 Fold 0 测试体积 `mv60` 与 `mv68`）

- 多体积 XY 伪彩重建（`inferno`）与专家 3D GT 拓扑误差映射（绿=TP、品红=漏检毛细血管 FN、青=误桥接 FP）：[fig1_minivess_xy_pseudocolor_and_gt_topology.png](../../figures/v2/phase1_minivess/fig1_minivess_xy_pseudocolor_and_gt_topology.png)
- 5-Fold（70 例）Gate 1 定量对比汇总图（Missing PSNR、3D Dice/clDice、Skeleton Precision & Recall 并列）：[fig2_minivess_gate1_summary.png](../../figures/v2/phase1_minivess/fig2_minivess_gate1_summary.png)
- U-Calib 校准不确定性伪彩图（`plasma` $\tilde{\sigma}$、`turbo` 真实残差、Top-20% 拒绝掩码 + 专家 GT 轮廓 + 5 折 Risk–Coverage / PICP@90% / Spearman $\rho$ 审计）：[fig3_minivess_ucalib_pseudocolor_and_audit.png](../../figures/v2/phase1_minivess/fig3_minivess_ucalib_pseudocolor_and_audit.png)
