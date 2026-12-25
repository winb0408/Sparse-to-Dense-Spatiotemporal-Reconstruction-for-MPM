# R5 S1｜已有结构证据复核与 Fig. 2 制图核对表

**核查对象（全部为仓库已有归档，未新增评测）**：
- [`reports/v2/phase1_minivess_results.md`](../phase1_minivess_results.md) / `.json`
- [`reports/v2/phase1_dryad_3p_results.md`](../phase1_dryad_3p_results.md) / `.json`
- [`reports/v2/r4_20261223/r4_03_minivess_b_fold0.json`](../r4_20261223/r4_03_minivess_b_fold0.json)
- [`reports/v2/r4_20261223/phase1_cnr_r2_closure_r4.json`](../r4_20261223/phase1_cnr_r2_closure_r4.json)
- [`reports/v2/r4_20261223/r4_final_report.md`](../r4_20261223/r4_final_report.md)

> **最重要边界**：本节全部数字来自 **ZYX 历史结构模型**（`25%` 名义预算，`staggered_yz` / `static` 的 Z–Y 分配）。R5 的 TYX 功能方法（`I0_psis_st`、`T0/T1/T2` 等）**尚未在 ZYX 血管任务上评测**。Fig. 2 必须把 ZYX 结构背景与 TYX 新方法分栏/分标签绘制，严禁把 ZYX 的 clDice/PSNR 标成 `T2` 的三维结构结果，也不得写三维神经元树突保真（无 ZYX 神经突起追踪实验）。

---

## 1　MiniVess 70 卷 5-fold OOF 核对表（专家手工 3D GT，`EvalVesselSeg3D` 冻结评估器，42 训 / 14 验 / 14 未见测试每折）

| 臂 | 采样 | Missing PSNR (dB) | 3D Dice | 3D clDice | Skel Prec | Skel Recall | Skel F1 | Δβ₀ | 管径误差 (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_Dense_Ref` | dense 100% | ∞ (Dense) | **0.8747** | **0.8828** | 0.6564 | **0.7252** | 0.6722 | 307.0 | 0.450 |
| `I0_static` | static | 26.605 ± 1.342 | 0.7860 | 0.7948 | 0.5530 | 0.5568 | 0.5331 | 687.0 | 0.622 |
| `I0_gauss_static` | static | 27.189 ± 1.341 | 0.7587 | 0.8072 | 0.5897 | 0.5404 | 0.5483 | 364.3 | 0.885 |
| `I0_staggered_yz` | staggered_yz | 27.112 ± 1.303 | 0.8170 | 0.8107 | 0.5293 | 0.6544 | 0.5574 | 1117.5 | 0.701 |
| `I0_gauss_staggered_yz` | staggered_yz | 27.834 ± 1.301 | 0.7778 | 0.8227 | 0.5784 | 0.6152 | 0.5769 | 588.3 | 0.848 |
| `unet3d_l1_static` | static | 27.978 ± 1.242 | 0.8264 | 0.8286 | 0.6337 | 0.6021 | 0.6085 | 221.4 | 0.440 |
| `unet3d_l1_staggered` | staggered_yz | 28.777 ± 1.256 | 0.8474 | **0.8683** | 0.6724 | 0.6607 | **0.6578** | 199.0 | **0.439** |
| `ad_recon_static_topo` | static | 26.342 ± 1.097 | 0.7122 | 0.8578 | 0.4928 | 0.5785 | 0.5162 | 238.9 | 1.023 |
| `ad_recon_staggered_topo` | staggered_yz | 26.996 ± 1.076 | 0.7383 | 0.8703 | 0.5967 | 0.6165 | 0.5979 | 233.8 | 0.990 |
| `ad_recon_staggered_notopo` | staggered_yz | 28.860 ± 1.274 | 0.8412 | 0.8643 | 0.6528 | **0.6636** | 0.6490 | 218.8 | 0.480 |
| `ad_recon_staggered_frozen_seg_topo` | staggered_yz | 28.712 ± 1.245 | 0.8190 | **0.8787** | **0.6786** | 0.6397 | 0.6516 | **200.6** | 0.606 |
| `ad_recon_staggered_notopo_ens3` | staggered_yz | **28.908** ± 1.274 | 0.8411 | 0.8659 | 0.6538 | **0.6642** | 0.6496 | 218.4 | 0.504 |

**已锁定结论**：同 25% 预算下 `unet3d_l1_staggered` 相对 `unet3d_l1_static` 提升 PSNR `+0.799 dB`、Dice `+0.0210`、clDice `+0.0397`、Skel Recall `+0.0586`（20/20 折×臂稳定）；`w_topo=0.25` 直接作用原始重建强度导致 PSNR `−1.781 dB` / Dice `−0.1091` 塌缩（诚实负结果）；`ens3` 最强 PSNR 28.908 dB。

### 1.1 Phase 1 不确定性覆盖率（MiniVess 5-fold，R1-02 修订版 Gate 3）

| 臂 | Global PICP@90 | FG PICP@90 | BG PICP@90 | ECE | 8×8 Patch ρ | FG-only AURC | FG 胜随机 / 胜强度平凡 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unet3d_l1_static` | 0.993 ± 0.002 | 0.934 | 0.999 | 0.4285 | 0.000 | 0.01477 | +0.0% / **−120.2%** |
| `unet3d_l1_staggered` | 0.995 ± 0.002 | 0.947 | 0.999 | 0.4306 | 0.000 | 0.01151 | +0.0% / **−166.9%** |
| `ad_recon_static_topo` | 0.893 ± 0.016 | 0.810 | 0.901 | 0.1707 | 0.760 | 0.00855 | +59.7% / +51.1% |
| `ad_recon_staggered_topo` | 0.899 ± 0.013 | 0.843 | 0.905 | 0.1736 | 0.777 | 0.00615 | +65.2% / +62.7% |
| `ad_recon_staggered_notopo` | 0.897 ± 0.016 | 0.843 | 0.904 | 0.1664 | 0.783 | 0.00435 | +62.7% / +8.3% |
| `ad_recon_staggered_frozen_seg_topo` | 0.898 ± 0.016 | 0.843 | 0.904 | 0.1672 | 0.774 | 0.00448 | +62.1% / +9.6% |
| `ad_recon_staggered_notopo_ens3` | **0.896** ± 0.017 | 0.843 | 0.903 | 0.1693 | **0.783** | **0.00426** | +63.0% / +8.6% |

---

## 2　MiniVess Fold-0 A/B/C 采样条件因果对照（14 卷，同 `UNet3D-L1` / 同 25% 预算）

来自 [`r4_03_minivess_b_fold0.json`](../r4_20261223/r4_03_minivess_b_fold0.json)（`fold=0`，`n_test_volumes=14`，其中 10 卷奇数 Z、4 卷偶数 Z）：

| 臂 | run 名 | spec | clDice | Skel F1 | Missing PSNR | Full PSNR | 奇数 Z 平面观测占比 |
|---|---|---|---:|---:|---:|---:|---:|
| A | `unet3d_l1_static__f0__s0` | static ky=2, kz=2 | 0.8299 | 0.6320 | 30.310 | 31.590 | 0.2574 |
| B | `unet3d_l1_static_ky4kz1__f0__s0` | static ky=4, kz=1 | 0.8660 | 0.6755 | 30.948 | 32.197 | 0.2500 |
| C | `unet3d_l1_staggered__f0__s0` | staggered_yz ky=2, kz=2 | 0.8681 | 0.6820 | 31.020 | 32.269 | 0.2500 |

| 配对差（14 卷） | ΔclDice（胜/14） | ΔSkel F1 | ΔMissing PSNR | ΔFull PSNR | ΔclDice 胜/14 解释 |
|---|---:|---:|---:|---:|---|
| **B−A**（行/层预算重分配） | **+0.0361 (11/14)** | +0.0435 | +0.638 | +0.607 | 主要收益来自 Z 层全覆盖，而不是相位轮换 |
| **C−B**（固定→相位轮换） | +0.0021 (7/14) | +0.0065 | +0.072 | +0.072 | 接近零，n=14 不主张显著 |
| **C−A**（合并效应） | +0.0382 (12/14) | +0.0500 | +0.711 | +0.680 | 14/14 卷 PSNR 与 Dice 胜出 |

**R4-04 结构架构挑战补充（同 fold-0 14 卷）**：`AD_old`（894,562 参数）clDice 0.8641 / Skel F1 0.6698 / PSNR 31.148；`AD_winattn`（855,681）0.8642 / 0.6700 / 31.096；`UNet3D_C`（1,027,969）0.8681 / 0.6820 / 31.020。双门槛 FAIL，局部窗口注意力在预算内被证伪，保留简单 AD-Recon-Struct。

---

## 3　Dryad 3P 完整 3-fold 逐鼠核对表（无专家手工 GT；参考锚定自动 Sato+Otsu 评测）

数据：[`phase1_dryad_3p_results.md`](../phase1_dryad_3p_results.md) / `.json`。严格留一鼠：Fold 0 测 M1（训 M3 / 验 M2），Fold 1 测 M2（训 M1 / 验 M3），Fold 2 测 M3（训 M2 / 验 M1），24 个训练 run 均 3000 updates / 等效 batch 8。

| 臂 | 采样 | Missing PSNR (dB) | Full PSNR | SSIM | HF-GC | 3D Dice | 3D clDice | Skel F1 | Δβ₀ | Δβ₁ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I0_static` | static | 25.276 ± 1.595 | 26.527 | 0.5419 | 0.1512 | 0.5597 | 0.4637 | 0.5649 | 8,684.4 | 529,356.2 |
| `I0_gauss_static` | static | 26.322 ± 1.719 | 26.728 | 0.4760 | 0.1889 | 0.3369 | 0.1133 | 0.0912 | 34,492.2 | 761,597.2 |
| `unet3d_l1_static` | static | 26.660 ± 1.644 | 27.910 | 0.6090 | 0.3497 | 0.5048 | 0.3490 | 0.4912 | 206,281.4 | 759,527.4 |
| `ad_recon_static_pg` | static | 26.671 ± 1.654 | 27.920 | 0.6095 | 0.3492 | 0.5045 | 0.3521 | 0.4953 | 206,926.6 | 759,338.8 |
| `I0_staggered_yz` | staggered_yz | 24.819 ± 1.704 | 26.068 | 0.5257 | 0.1128 | 0.5442 | 0.4628 | 0.5869 | 13,946.9 | 454,624.1 |
| `I0_gauss_staggered_yz` | staggered_yz | 26.340 ± 1.752 | 26.647 | 0.4686 | 0.1851 | 0.3129 | 0.0950 | 0.0727 | 39,942.7 | 761,765.2 |
| `unet3d_l1_staggered` | staggered_yz | 26.874 ± 1.554 | 28.123 | 0.6300 | 0.3704 | 0.4648 | 0.2680 | 0.4012 | 175,803.2 | 756,769.7 |
| `ad_recon_staggered_pg` | staggered_yz | 26.873 ± 1.607 | 28.122 | 0.6302 | 0.3749 | 0.4595 | 0.2636 | 0.3950 | 173,065.6 | 756,393.7 |
| `ad_recon_staggered_hard` | staggered_yz | 26.886 ± 1.584 | 28.136 | 0.6312 | 0.3755 | 0.4583 | 0.2595 | 0.3895 | 173,171.3 | 757,017.7 |
| `ad_recon_staggered_none` | staggered_yz | 26.889 ± 1.589 | 28.137 | 0.6308 | 0.3769 | 0.4587 | 0.2615 | 0.3930 | 173,746.8 | 756,628.0 |
| `ad_recon_staggered_pg_ens3` | staggered_yz | **26.897** ± 1.592 | 28.146 | 0.6309 | **0.3782** | 0.4578 | 0.2602 | 0.3915 | 174,269.2 | 757,000.8 |

**逐鼠（未见测试鼠）`Missing PSNR / clDice / SkelRecall`**：

| 臂 | Fold 0 (M1) | Fold 1 (M2) | Fold 2 (M3) |
|---|---:|---:|---:|
| `I0_static` | 23.065 / 0.4710 / 0.4743 | 25.996 / 0.4641 / 0.4693 | 26.768 / 0.4559 / 0.4604 |
| `unet3d_l1_static` | 24.380 / 0.3602 / 0.3626 | 27.403 / 0.3498 / 0.3508 | 28.196 / 0.3371 / 0.3338 |
| `unet3d_l1_staggered` | 24.713 / 0.2819 / 0.2796 | 27.606 / 0.2669 / 0.2626 | 28.301 / 0.2554 / 0.2488 |
| `ad_recon_staggered_pg` | 24.648 / 0.2794 / 0.2818 | 27.586 / 0.2597 / 0.2529 | 28.386 / 0.2518 / 0.2429 |
| `ad_recon_staggered_pg_ens3` | 24.694 / 0.2732 / 0.2738 | 27.601 / 0.2568 / 0.2505 | 28.398 / 0.2507 / 0.2425 |

**关键诚实负结果（不可省）**：
1. `staggered_yz` 对 UNet/AD 的 PSNR 增益只在 3/3 折成立（+0.214 / +0.202 dB），但自动参考下的 clDice 反降 `−0.0810 / −0.0884`、Skel Recall 反降 `−0.0854 / −0.0946`；根因是真实含噪参考栈的深层噪声脊被模型去噪压低（Δβ₁ 达 75 万级），因此**拓扑判定必须引用 MiniVess 专家 3D GT**，不得用 Dryad 自动代理宣称拓扑收益。
2. `pg / hard / none` 三变体 Missing PSNR 极差仅 **0.0155 dB**，3D clDice 极差 0.0042 → Dryad 3P 上物理软一致性无可测增益（负结果）；PG-DC 的正收益来自 Phase 3 无噪高 SNR 静态 `MPM-3P-SQH`（+1.41~+2.91 dB），不能直接外推动态钙成像。
3. `AD-Recon-Struct` 在 Dryad 3P 相对 `UNet3D-L1` 像素/拓扑净增益为零（staggered Missing PSNR −0.001 dB、clDice −0.0044）；唯一实证优势是参数少 13% 与原生异方差校准不确定性。
4. 深度分层（`ad_recon_staggered_pg_ens3`）：0–300 µm `25.162 dB / clDice 0.5035`；300–600 µm `26.672 / 0.5794`；600–900 µm `28.322 / 0.2271`（深层 PSNR 高但自动拓扑崩塌）。

---

## 4　Phase 1 不确定性覆盖率与 R2-04/R2-05 闭环核对表

来源：`phase1_minivess_results.md`、`phase1_dryad_3p_results.md`、`phase1_cnr_r2_closure.md`（旧）与 [`phase1_cnr_r2_closure_r4.json`](../r4_20261223/phase1_cnr_r2_closure_r4.json)（R4 修订版，零重训、float32、高斯 σ 选择仅在验证折、ROI 全部为参考/GT 定义、Mondrian FG/BG 由重建均值 $\hat\mu$ 单张区间图定义并与 GT 分层分列）。

| 数据集 | 臂 | n | PICP@90 | GT-FG PICP@90 | GT-BG PICP@90 | Mondrian FG / BG PICP@90 | 区间宽中位 | CNR 血管/背景：Dense → I0_staggered → I0_gauss → Model |
|---|---|---:|---:|---:|---:|---:|---:|---|
| MiniVess (5-fold) | `ad_recon_staggered_notopo_ens3` | 70 | 0.8975 | 0.8506 | 0.9009 | 0.9026 / 0.9120 | 0.0395 | 7.5763 → 7.3399 → 7.9030 → **9.4029** |
| MiniVess (5-fold) | `unet3d_l1_staggered` | 70 | 0.8985 | 0.6029 | 0.9198 | 0.8668 / 0.9144 | 0.0652 | 7.5763 → 7.3399 → 7.9030 → 9.3220 |
| Dryad 3P (3-fold) | `ad_recon_staggered_pg_ens3` | 10 | 0.8777 | 0.8038 | 0.8924 | 0.8980 / 0.9022 | 0.1027 | 2.6530 → 2.3867 → 2.6234 → **2.7576** |
| Dryad 3P (3-fold) | `unet3d_l1_staggered` | 10 | 0.8823 | 0.7835 | 0.9016 | 0.8758 / 0.9141 | 0.1188 | 2.6530 → 2.3867 → 2.6234 → 2.7726 |

- 覆盖率网格 `[1.0, 0.95, 0.9, 0.85, 0.8]`；`trivial_risk_at_90` 由 `evaluate_coverage_grid` 同步报出。
- **GT 分层与 Mondrian 分层必须分列**：MiniVess `unet3d_l1_staggered` 的 GT-FG PICP 仅 `0.6029`，而 Mondrian FG 为 `0.8668`；不能把 Mondrian 覆盖达标写成前景血管覆盖达标。
- Phase 1 原始 Gate 3（R1-02 修订版）亦给出 `AD-Recon` 的 8×8 Patch ρ：MiniVess 0.783 / Dryad 3P 0.812–0.813，前景 AURC 胜强度平凡基线 MiniVess +8.6%、Dryad 3P +3.1–3.4%；常数方差 `UNet3D-L1` 的 Patch ρ = 0.000、FG 胜强度平凡基线为负（−166.9% / −98.2%）。

---

## 5　Fig. 2 直接引用的边界与建议标注

- **分栏规则**：Fig. 2 左/上栏标“**ZYX 结构背景（历史结构模型，25% 采样预算）**”，数据取自本表第 1–4 节；右/下栏标“**TYX 功能重建（R5 新方法，每帧 1/4 行）**”，仅引用 Neurofinder 结果（自动胞体检测与已知 ROI 功能），不与 ZYX 数字同轴比较。
- **必备对照**：MiniVess 图保留 `Oracle_Dense_Ref` 上限（Dice 0.8747 / clDice 0.8828）；正交切面展示 `A static ky2kz2` 的空 Z 层 vs `B static ky4kz1` / `C staggered_yz` 逐层覆盖；放大图展示漏连/误桥与管径误差 `0.439 µm`（UNet staggered）。
- **诚实标注负结果**：Dryad 3P 自动 clDice 在 `staggered_yz` 下反降、PG/Hard/None 极差 0.0155 dB、AD-Recon 零净增益；R4-06a 原始稠密录像上旧检测器对象 F1 仅 **0.161**（Dense_self_check）、`I0_psis_st` 0.024、`I0_gauss_psis` 0.014、`unet3d_l1_psis_ky4` 0.080、`ad_recon_func_psis_ky4` 0.062、`lp6x_ad_recon_pg_dc` 0.042 —— 自动胞体结果必须附稠密检测参照，避免把检测器失败归给插值。
- **禁止外推**：以上 ZYX 结构数字不得标为 `T2` 的 ZYX 实验；无三维神经突起追踪，不写“三维神经元树突保真”；三光子血管仅作 Dryad 3P 历史结构证据，自采三光子仍为“待采集”。
