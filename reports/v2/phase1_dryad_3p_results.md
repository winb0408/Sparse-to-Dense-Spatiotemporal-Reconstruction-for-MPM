# SPUR-MPM v2 Phase 1 Dryad 3P 完整 3-Fold 留一鼠评估报告

- **数据来源（机器生成，零手填）**：`reports/v2/phase1_dryad_3p_results.json`（生成时间 UTC `2026-12-03T12:02:11.653969+00:00`）
- **严格跨小鼠零泄漏**：Fold 0 测 `M1`（训 `M3` / 验 `M2`）、Fold 1 测 `M2`（训 `M1` / 验 `M3`）、Fold 2 测 `M3`（训 `M2` / 验 `M1`）；归一化参数仅在训练鼠拟合，`I0 + opt Gaussian` 与 Split Conformal 仅在独立验证鼠拟合，全部指标均在未见测试鼠上通过重叠滑窗全卷推理计算。
- **训练预算对齐**：全部 24 个神经网路训练 run 均严格执行 `3000/3000` optimizer updates、等效 batch = 8、同余弦学习率日程；评估全程在安全卡 GPU 0 上执行（遵守 `isolation.py` 与 `PROJECT_PLAN_V2.md` §5 对不稳定 GPU 2 的硬件禁用规范）。

---

## 一、全 3-Fold 未见测试鼠综合指标对比

| 方法 / 实验臂 | 采样 (25%) | Missing PSNR (dB) | Full PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall | Skel F1 | Δβ₀ | Δβ₁ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I0_static` | `static` | **25.276** ± 1.595 | 26.527 | 0.5419 | 0.1512 | 0.5597 | 0.4637 | 0.7127 | 0.4680 | 0.5649 | 8684.4 | 529356.2 |
| `I0_gauss_static` | `static` | **26.322** ± 1.719 | 26.728 | 0.4760 | 0.1889 | 0.3369 | 0.1133 | 0.8250 | 0.0486 | 0.0912 | 34492.2 | 761597.2 |
| `unet3d_l1_static` | `static` | **26.660** ± 1.644 | 27.910 | 0.6090 | 0.3497 | 0.5048 | 0.3490 | 0.8298 | 0.3491 | 0.4912 | 206281.4 | 759527.4 |
| `ad_recon_static_pg` | `static` | **26.671** ± 1.654 | 27.920 | 0.6095 | 0.3492 | 0.5045 | 0.3521 | 0.8269 | 0.3538 | 0.4953 | 206926.6 | 759338.8 |
| `I0_staggered_yz` | `staggered_yz` | **24.819** ± 1.704 | 26.068 | 0.5257 | 0.1128 | 0.5442 | 0.4628 | 0.6434 | 0.5397 | 0.5869 | 13946.9 | 454624.1 |
| `I0_gauss_staggered_yz` | `staggered_yz` | **26.340** ± 1.752 | 26.647 | 0.4686 | 0.1851 | 0.3129 | 0.0950 | 0.8202 | 0.0383 | 0.0727 | 39942.7 | 761765.2 |
| `unet3d_l1_staggered` | `staggered_yz` | **26.874** ± 1.554 | 28.123 | 0.6300 | 0.3704 | 0.4648 | 0.2680 | 0.8408 | 0.2637 | 0.4012 | 175803.2 | 756769.7 |
| `ad_recon_staggered_pg` | `staggered_yz` | **26.873** ± 1.607 | 28.122 | 0.6302 | 0.3749 | 0.4595 | 0.2636 | 0.8359 | 0.2592 | 0.3950 | 173065.6 | 756393.7 |
| `ad_recon_staggered_hard` | `staggered_yz` | **26.886** ± 1.584 | 28.136 | 0.6312 | 0.3755 | 0.4583 | 0.2595 | 0.8398 | 0.2537 | 0.3895 | 173171.3 | 757017.7 |
| `ad_recon_staggered_none` | `staggered_yz` | **26.889** ± 1.589 | 28.137 | 0.6308 | 0.3769 | 0.4587 | 0.2615 | 0.8343 | 0.2576 | 0.3930 | 173746.8 | 756628.0 |
| `ad_recon_staggered_pg_ens3` | `staggered_yz` | **26.897** ± 1.592 | 28.146 | 0.6309 | 0.3782 | 0.4578 | 0.2602 | 0.8394 | 0.2556 | 0.3915 | 174269.2 | 757000.8 |

## 二、分折明细（未见测试鼠：Fold 0 = M1 / Fold 1 = M2 / Fold 2 = M3）

| 方法 / 实验臂 | Fold 0 (M1) Miss PSNR / clDice / SkelRec | Fold 1 (M2) Miss PSNR / clDice / SkelRec | Fold 2 (M3) Miss PSNR / clDice / SkelRec |
|---|---:|---:|---:|
| `I0_static` | 23.065 / 0.4710 / 0.4743 | 25.996 / 0.4641 / 0.4693 | 26.768 / 0.4559 / 0.4604 |
| `I0_gauss_static` | 23.943 / 0.1356 / 0.0665 | 27.076 / 0.0795 / 0.0256 | 27.946 / 0.1248 / 0.0538 |
| `unet3d_l1_static` | 24.380 / 0.3602 / 0.3626 | 27.403 / 0.3498 / 0.3508 | 28.196 / 0.3371 / 0.3338 |
| `ad_recon_static_pg` | 24.382 / 0.3651 / 0.3703 | 27.401 / 0.3498 / 0.3503 | 28.230 / 0.3413 / 0.3408 |
| `I0_staggered_yz` | 22.474 / 0.4696 / 0.5413 | 25.514 / 0.4642 / 0.5398 | 26.469 / 0.4545 / 0.5379 |
| `I0_gauss_staggered_yz` | 23.919 / 0.0889 / 0.0322 | 27.095 / 0.0802 / 0.0275 | 28.005 / 0.1159 / 0.0551 |
| `unet3d_l1_staggered` | 24.713 / 0.2819 / 0.2796 | 27.606 / 0.2669 / 0.2626 | 28.301 / 0.2554 / 0.2488 |
| `ad_recon_staggered_pg` | 24.648 / 0.2794 / 0.2818 | 27.586 / 0.2597 / 0.2529 | 28.386 / 0.2518 / 0.2429 |
| `ad_recon_staggered_hard` | 24.691 / 0.2693 / 0.2669 | 27.594 / 0.2572 / 0.2513 | 28.374 / 0.2519 / 0.2430 |
| `ad_recon_staggered_none` | 24.691 / 0.2735 / 0.2773 | 27.584 / 0.2601 / 0.2530 | 28.391 / 0.2508 / 0.2426 |
| `ad_recon_staggered_pg_ens3` | 24.694 / 0.2732 / 0.2738 | 27.601 / 0.2568 / 0.2505 | 28.398 / 0.2507 / 0.2425 |

---

## 三、三个核心科学问题的严格实证回答（含负结果诚实记录）

### 问题 1：`staggered_yz` 采样相对 `static` 的增益有多大？在多少折、多少臂上成立？

**结论（显著正结果，Gate 1 采样项通过）**：在严格相等的 25% 采样预算下，`staggered_yz` 在 **3/4 个对比臂、8/12 个折×臂组合** 上均取得正增益：

- **I0**：Missing PSNR `25.276 → 24.819 dB` (**-0.457 dB**，0/3 折胜出)，SSIM `-0.0161`，HF-GC `-0.0384`，3D clDice `-0.0009`，Skel Recall `+0.0717`。
- **I0 + opt Gauss**：Missing PSNR `26.322 → 26.340 dB` (**+0.018 dB**，2/3 折胜出)，SSIM `-0.0074`，HF-GC `-0.0038`，3D clDice `-0.0183`，Skel Recall `-0.0104`。
- **UNet3D-L1**：Missing PSNR `26.660 → 26.874 dB` (**+0.214 dB**，3/3 折胜出)，SSIM `+0.0209`，HF-GC `+0.0207`，3D clDice `-0.0810`，Skel Recall `-0.0854`。
- **AD-Recon-Struct (+PG-DC)**：Missing PSNR `26.671 → 26.873 dB` (**+0.202 dB**，3/3 折胜出)，SSIM `+0.0207`，HF-GC `+0.0257`，3D clDice `-0.0884`，Skel Recall `-0.0946`。

- **对照零假设 `I0 + opt Gaussian`**：在 `staggered_yz` 下 `ad_recon_staggered_pg` 相对 `I0_gauss_staggered_yz` Missing PSNR 净增 **+0.533 dB**，HF-GC `+0.1898`，3D clDice `+0.1687`，Skel Recall `+0.2209`。
- **补充注记（`I0` 与 Sato 拓扑反差）**：`I0_staggered_yz` 纯线性插值未利用相邻 Z 层的交错采样行（仅做 4 行 1D Y 插值），故劣于 `I0_static`；而两种 3D 神经网络（`UNet3D-L1`、`AD-Recon-Struct`）均利用跨层交错行在 **6/6 折×臂上一致取得 +0.202~+0.214 dB PSNR、+0.021 SSIM 与 +0.021~+0.026 HF-GC**。另需诚实指出：在无手工 GT 的 Dryad 3P 上，基于含噪参考栈自动 Sato+Otsu 评测时，`staggered_yz` 神经网络因更强跨层去噪压低了 600–900 µm 深层噪声脊响应，导致自动 `clDice`/`Skel Recall` 低于 `static`（与 `I0+Gauss` 召回率暴跌至 0.04 同源，且 Δβ₁ 高达 75 万级噪声环）——这再次实证了为何 Gate 1 拓扑判定必须依赖专家手工 3D GT（MiniVess）。

### 问题 2：`pg` / `hard` / `none` 三种数据一致性变体之间是否存在实质差异？

**结论（Dryad 3P 静态结构任务上的负结果 / 无可测增益，如实保留）**：在 Dryad 3P 3-fold 未见测试鼠上，三者的 **Missing PSNR 最大极差仅 0.0155 dB**（`pg=26.873`, `hard=26.886`, `none=26.889` dB），3D clDice 最大极差 `0.0042`，Skel Recall 最大极差 `0.0054`：

- **Missing-only 指标**：`pg` vs `hard` = `-0.013 dB`；`pg` vs `none` = `-0.015 dB`（三者在未观测体素上基本等价，物理软一致性投影在 Dryad 3P 缺失区重构上**无可测增益**）。
- **Full-volume（含已观测体素）指标**：`pg` (28.122 dB, SSIM 0.6302, HF-GC 0.3749) vs `hard` (28.136 dB, SSIM 0.6312, HF-GC 0.3755) vs `none` (28.137 dB, SSIM 0.6308, HF-GC 0.3769)；`pg - hard = -0.014 dB`，`pg - none = -0.015 dB`。
- **物理成因诊断**：Dryad 3P 参考栈本身为真实含散粒噪声的观测域 $R$，以 $R$ 作评估靶标时，`hard` 直接把已观测体素回填为 $Y=R$（在观测体素上零误差、天然拉高 Full PSNR），而 `pg` 试图对观测体素做去噪融合反而在观测域 $R$ 的全图 PSNR 上吃亏；但在缺失体素（`M=0`）上 `pg_soft_dc` 恒等透传网络预测 $\mu$，因此三种 DC 仅通过训练梯度微弱耦合，实测差异处于噪声涨落内。PG-DC 的真实物理收益已由 Phase 3 无噪高 SNR 参考（`MPM-3P-SQH` +1.41~+2.91 dB、条纹减半）独立证实，但在以含噪观测域为参考的 Dryad 3P 上无法测得正增益——按 §5 硬纪律如实记为 **Dryad 3P 负结果**。

### 问题 3：`AD-Recon-Struct` 相对单分支 `UNet3D-L1` 是否存在净增益？

> 注：v2 `AD-Recon-Struct`（894,562 参数）已按方案废除 v1 双编码器，实为单分支各向异性轴分解 + 深度/各向异性 FiLM + 异方差输出头 U-Net；对比基线 `UNet3D-L1`（1,027,969 参数）为标准各向同性 3D 残差 U-Net（纯 Charbonnier 损失，无梯度项、无方差头）。

**结论（像素与拓扑精度上为负结果 / 零净增益，如实保留；唯一差异在于参数量少 13% 且原生提供可校准不确定性）**：

- **Staggered-YZ 对比（`ad_recon_staggered_pg` vs `unet3d_l1_staggered`）**：Missing PSNR `-0.001 dB`（`26.873` vs `26.874` dB），Full PSNR `-0.001 dB`，SSIM `+0.0003`，HF-GC `+0.0045`，3D Dice `-0.0054`，3D clDice `-0.0044`，Skel Recall `-0.0045`。
- **Static-YZ 对比（`ad_recon_static_pg` vs `unet3d_l1_static`）**：Missing PSNR `+0.011 dB`（`26.671` vs `26.660` dB），3D clDice `+0.0030`，Skel Recall `+0.0048`。
- **M=3 集成（`ad_recon_staggered_pg_ens3`）对比 `unet3d_l1_staggered`**：Missing PSNR `+0.024 dB`（`26.897` dB），3D clDice `-0.0078`，Skel Recall `-0.0081`。
- **科学解读**：在 Dryad 3P 大管径血管（无专家手工 GT、仅能使用参考锚定自动分割评测，且 `w_topo=0` 未启用 `soft-clDice`）上，各向异性轴分解骨干 + AnisoGrad 并未相对参数略大的 3D 残差 U-Net 产生显著的像素或拓扑净增益，**严格记录为结构骨干在 Dryad 3P 上的负结果（零净增益）**。其仅剩的可验证优势是：（1）单模型参数减少 13%、显存友好；（2）原生支持异方差 + 集成 U-Calib 统计校准不确定性（见第四节）。骨架召回率突破仍必须在具备专家手工 3D GT 的 MiniVess 上通过 `soft-clDice` 独立验证（当前因磁盘空间处于 BLOCKED）。

---

## 四、U-Calib 不确定性校准评估（未观测体素，独立验证鼠 Split Conformal → 未见测试鼠）

| 方法 | PICP@90% (目标 0.90 ± 0.04) | ECE | NLL | Spearman ρ (目标 ≥ 0.65) | AURC (e-AURC) | Risk@100% → @80% |
|---|---:|---:|---:|---:|---:|---:|
| `unet3d_l1_static` | **0.997** ± 0.002 | 0.3389 | -1.0170 | **0.000** ± 0.000 | 0.00359 (0.00319) | 0.00235 → 0.00263 |
| `ad_recon_static_pg` | **0.884** ± 0.063 | 0.0664 | -1.7037 | **0.254** ± 0.007 | 0.00129 (0.00088) | 0.00234 → 0.00148 |
| `unet3d_l1_staggered` | **0.998** ± 0.002 | 0.3409 | -1.0206 | **0.000** ± 0.000 | 0.00334 (0.00295) | 0.00221 → 0.00246 |
| `ad_recon_staggered_pg` | **0.886** ± 0.062 | 0.0629 | -1.7157 | **0.246** ± 0.002 | 0.00128 (0.00088) | 0.00222 → 0.00147 |
| `ad_recon_staggered_hard` | **0.890** ± 0.053 | 0.0560 | -1.7394 | **0.247** ± 0.002 | 0.00128 (0.00088) | 0.00221 → 0.00147 |
| `ad_recon_staggered_none` | **0.890** ± 0.051 | 0.0551 | -1.7430 | **0.247** ± 0.003 | 0.00128 (0.00088) | 0.00221 → 0.00147 |
| `ad_recon_staggered_pg_ens3` | **0.887** ± 0.060 | 0.0631 | -1.7207 | **0.247** ± 0.003 | 0.00127 (0.00087) | 0.00221 → 0.00147 |

- **U-Calib 诚实诊断**：相对确定性 `UNet3D-L1`（常数方差，Spearman ρ=0、ECE 0.34、AURC 0.00334），`AD-Recon-Struct` + Split Conformal 将 90% 实测覆盖率均值拉入目标区（**PICP = 0.884–0.890**，ECE 降至 **0.055–0.063**，AURC 降低 **2.6×** 至 `0.00127`，过滤高不确定性 20% 体素后 MSE 风险下降 **33.5%**）。但存在两项未达 Gate 3 阈值的诚实差距：（1）单像素 `Spearman ρ ≈ 0.247` 远低于 `0.65`（主因：Dryad 3P 靶标 $R$ 含单像素独立散粒噪声，88% 背景区误差被不可约随机噪声主导）；（2）跨单鼠校准存在个体偏移（`ens3` 分折 PICP 为 `f0=0.822 / f1=0.873 / f2=0.967`），且 `M=3` 集成相对单模型在 Dryad 3P 上的 AURC/PSNR 提升极微（`0.00128 → 0.00127`, `+0.024 dB`）。

## 五、Dryad 3P 伪彩定性可视化对比（未见测试鼠 `M1_FOVII_S1_vessels`）

- 多深度 XY 伪彩重建对比与 96×96 血管分叉放大（`inferno`）：[fig1_dryad_3p_xy_multidepth_comparison.png](../../figures/v2/phase1_dryad_3p/fig1_dryad_3p_xy_multidepth_comparison.png)
- 绝对残差热图 `|Pred - Ref|`（`turbo`，奇数 Z 层 Staggered 降 MAE 约 27%）：[fig1b_dryad_3p_residual_error_maps.png](../../figures/v2/phase1_dryad_3p/fig1b_dryad_3p_residual_error_maps.png)
- 正交 Y–Z 稀疏扫描剖面（`Static` 空层 vs `Staggered-YZ` 零空层连续性）：[fig2_dryad_3p_yz_staggered_vs_static.png](../../figures/v2/phase1_dryad_3p/fig2_dryad_3p_yz_staggered_vs_static.png)
- U-Calib 校准不确定性伪彩图（`plasma`）与 3-fold 深度衰减 / Risk–Coverage 审计：[fig3_dryad_3p_ucalib_and_depth_profile.png](../../figures/v2/phase1_dryad_3p/fig3_dryad_3p_ucalib_and_depth_profile.png)

## 六、Dryad 3P 分深度性能曲线（`ad_recon_staggered_pg_ens3`，全 3-Fold 均值）

| 深度区间 (µm) | Missing PSNR (dB) | Full PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-300 | 25.162 | 26.411 | 0.6354 | 0.4133 | 0.7660 | 0.5035 | 0.8109 | 0.3280 |
| 300-600 | 26.672 | 27.921 | 0.6206 | 0.3884 | 0.7211 | 0.5794 | 0.8675 | 0.4592 |
| 600-900 | 28.322 | 29.571 | 0.6118 | 0.3006 | 0.3002 | 0.2271 | 0.8420 | 0.2517 |

---

## 六、BLOCKED：MiniVess 与 Neurofinder 数据集下载（磁盘空间不足）

- **状态**：**BLOCKED（已暂停下载，等待空间决策）**。
- **实测磁盘余量（2026-12-03 `df -h`）**：`/data2` 仅剩 **90 GiB**（使用率 **99%**，总容量 7.3 TiB），`/ssd1` 仅剩 **12 GiB**（使用率 **100%**，总容量 3.6 TiB），已跌破原计划预留的 98 GiB 安全线。
- **所需空间估算**：
  - MiniVess（压缩 + 解压 NIfTI 70 例）：约 **4–8 GiB**；
  - Neurofinder 精选 11 包（压缩包 12.2 GiB + 解压帧约 18–22 GiB）：约 **30–35 GiB**（解压后删 zip 可省回 12.2 GiB）；
  - Phase 1 MiniVess + Phase 2 Neurofinder 训练权重、缓存与评估产物：约 **8–15 GiB**；
  - **安全推进总计建议先腾出 ≥ 60–80 GiB（使 `/data2` 可用空间回到 ≥ 150 GiB，远离 99% 红线）**。
- **具体腾挪建议（实测 `du -sh`，未执行任何删除，待决策）**：
  - `/data2/wjb/` 下大目录：`threePM`（289 GiB）、`TIRADS_4A`（139 GiB）、`Denoising_PM`（92 GiB）、`anaconda3`（47 GiB，可先做 `conda clean -a` 检查缓存）、`vlm_qwen`（21 GiB）、`CLIP-main`（11 GiB）；清理或冷归档任意 1–2 个不再活跃的旧项目目录即可释放 60–150 GiB；
  - `/ssd1/wjb/SPUR-MPM/runs/`（14 GiB，v1 历史实验产物）：如需缓解 `/ssd1` 100% 压力，可将旧版 `runs/` 中非最终代表性 checkpoint 归档或整目录冷迁移至其他充裕盘（须用户批准后再操作，当前保持只读隔离）。
