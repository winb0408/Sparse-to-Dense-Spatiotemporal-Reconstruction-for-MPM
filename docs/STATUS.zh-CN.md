# SPUR-MPM 项目进度与状态总览（中文）

> **更新时间**：2026-12-04  
> **当前活动分支**：`spur-mpm-v2`（旧版 v1 `PUR-MPM` 冻结在 `3d82545`，只读零改动隔离）

---

## 一、阶段状态总表

| 阶段 | 状态 | 核心结论与产物 |
|---|---|---|
| **v1 归档 (`PUR-MPM`, E000–E027)** | FROZEN (只读) | Wiener/DualPrior 证伪闭环完结；所有代码、权重与报告保持只读隔离（见 [LEGACY_ISOLATION_MANIFEST.md](v2_plan/LEGACY_ISOLATION_MANIFEST.md)） |
| **v2 Phase 0：代码底座与四层隔离** | **VERIFIED (Gate 0 通过)** | `spur_mpm/v2/` 独立命名空间、AST 零 v1 导入、`runs_v2`/`cache_v2`/`data_v2` 全软链至 `/data2`、GPU 2 硬禁用、82/82 单元测试通过 |
| **v2 Phase 3 前置：物理散粒噪声标定** | **VERIFIED (标定 + 2 张图完结)** | 完成 `MPM-3P-SQH`（3 独立鼠）、`FMD 2P`（4 子集）与 `Dryad 3P`（3 鼠分深度）标定，报告见 [phase3_shot_noise_calibration.md](../reports/v2/phase3_shot_noise_calibration.md)，伪彩去条纹与 6 联物理标定图见 `figures/v2/phase3_shot_noise/` |
| **v2 Phase 1（本地）：Dryad 3P 全 3-Fold** | **VERIFIED (24/24 + 4 张伪彩图完结)** | 完整 3-fold 留一鼠定量评估见 [phase1_dryad_3p_results.md](../reports/v2/phase1_dryad_3p_results.md)，4 张伪彩定性/不确定性对比图已生成至 `figures/v2/phase1_dryad_3p/` |
| **v2 Phase 1（外部）：MiniVess 专家 3D GT** | **VERIFIED Wave 1 (20/20 + 3 张伪彩图完结)** | 70 例全 5-fold 专家 3D GT 评估见 [phase1_minivess_results.md](../reports/v2/phase1_minivess_results.md)，3 张伪彩与不确定性图见 `figures/v2/phase1_minivess/`：Staggered-YZ 20/20 全胜（+0.80 dB / clDice +0.038 / SkelRec +0.061），U-Calib PICP **0.900 ± 0.013**；同时定位 `w_topo=0.25` 过重致 PSNR 降 −1.73 dB 负结果，待 Wave 2 解耦消融 |
| **v2 Phase 2：Neurofinder 11 包功能钙成像** | **PENDING (用户上传整理中)** | 等待用户上传并整理完毕后再做核验与启动 |

---

## 二、已核实的关键实证结论（截至 2026-12-03）

### 1. Phase 1 Dryad 3P 完整 3-Fold（未见测试鼠 M1 / M2 / M3，全 24 run 均为 3000/3000 updates）
- **正结果（Staggered-YZ 采样增益，通过 Gate 1 采样项与去噪零假设对照）**：
  - 同 25% 预算下，`staggered_yz` 相对 `static` 在全部 2 种神经网络 × 3 折（**6/6 全胜**）稳定提升：`UNet3D-L1` `26.660 → 26.874 dB`（**+0.214 dB**，SSIM `+0.021`，HF-GC `+0.021`），`AD-Recon-Struct` `26.671 → 26.873 dB`（**+0.202 dB**，SSIM `+0.021`，HF-GC `+0.026`）；
  - 显著超越零假设基线 `I0 + opt Gaussian`（`26.340 → 26.873 dB`，**+0.533 dB**，HF-GC `+0.190`）。
- **负结果 1（PG-DC 软一致性投影在 Dryad 3P 静态任务上无可测增益）**：
  - `ad_recon_staggered_pg` (`26.873 dB`) / `hard` (`26.886 dB`) / `none` (`26.889 dB`) 缺失区 PSNR 极差仅 **0.0155 dB**（clDice 极差 `0.0042`），确认物理软一致性投影在以含噪观测域 $R$ 为参考的 Dryad 3P 任务上**无可测增益**（注：其在无噪高 SNR 参考 `MPM-3P-SQH` 上仍验证了 +1.41~+2.91 dB 与条纹减半）。
- **负结果 2（`AD-Recon-Struct` 相对 `UNet3D-L1` 在 Dryad 3P 像素/拓扑精度上零净增益）**：
  - `ad_recon_staggered_pg`（895K 单分支各向异性 FiLM 骨干）vs `unet3d_l1_staggered`（1.03M 3D 残差 U-Net）Missing PSNR 差 **`-0.001 dB`**（`26.873` vs `26.874 dB`），3D clDice `-0.0044`，Skel Recall `-0.0045`；$M=3$ 集成仅至 `26.897 dB`（`+0.024 dB`）。
- **U-Calib 不确定性进展与差距**：
  - `AD-Recon-Struct` + Split Conformal 相对 `UNet3D-L1` 将 ECE 由 `0.34 → 0.055–0.063`、AURC 降 **2.6×**（`0.00334 → 0.00127`）、PICP@90% 均值 **0.884–0.890**；但单像素 `Spearman ρ ≈ 0.247`（低于 Gate 3 `≥ 0.65` 目标），且折间 PICP 波动 `0.822 / 0.873 / 0.967`。

### 2. Phase 3 物理散粒噪声标定（`MPM-3P-SQH` + `FMD` + `Dryad 3P`）
- `MPM-3P-SQH` 三独立鼠暗基线扣除后 PTC $R^2 = 0.966\text{--}0.9996$，PSIS $k_y=4$ 实测帧上 PG-DC 胜 Hard-DC **+1.41 ~ +2.91 dB**、条纹比减半；
- `FMD Two-Photon` 4 子集 $1/N$ 缩放律 $R^2 = 0.981\text{--}0.998$，25% 稀疏快轴无配对估计器增益反演误差最低 **0.27%**。

---

## 三、BLOCKED 项与腾挪建议（待用户决策）

- **阻塞原因**：`/data2` 仅剩 **90 GiB（99% 满）**、`/ssd1` 仅剩 **12 GiB（100% 满）**；MiniVess（4–8 GiB）+ Neurofinder 11 包（压缩 + 解压 30–35 GiB）+ 训练缓存（8–15 GiB）合计建议先腾出 **≥ 60–80 GiB**（令 `/data2` 恢复 ≥ 150 GiB 空闲）。
- **可腾挪目录清单（已实测 `du -sh`，未执行任何删除）**：
  - `/data2/wjb/`：`threePM`（289 GiB）、`TIRADS_4A`（139 GiB）、`Denoising_PM`（92 GiB）、`anaconda3`（47 GiB，可先评估 `conda clean -a`）、`vlm_qwen`（21 GiB）、`CLIP-main`（11 GiB）；
  - `/ssd1/wjb/SPUR-MPM/runs/`（14 GiB，v1 历史只读归档，需用户显式批准方可迁移）。
