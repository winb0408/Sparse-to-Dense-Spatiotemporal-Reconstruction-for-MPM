# Nature Communications 论文撰写模板（SPUR-MPM v2 · R7 占位填充版）

> **使用说明**：本模板严格按照 *Nature Communications* 正文结构与体例编排。所有待 R7 实验完成后回填的数值与图表引用均以 `{{PLACEHOLDER}}` 标出，并绑定至 `reports/v2/r7_20261230/source_data/` 下的机器生成原始数据文件。**严禁手工填数或篡改负结果/边界声明。**

---

## Title（≤ 15 词，无缩写、无冒号噱头，突出物理机制与跨模态泛化）
**Physics-guided lightweight spatiotemporal reconstruction enables low-photodamage sparse multiphoton imaging**
*(中文参考：物理引导轻量级时空重建实现低光损伤稀疏多光子显微成像)*

---

## Abstract（~150 words，单段无引用，覆盖背景→瓶颈→方法→三层定量结果→意义）

Multiphoton microscopy (MPM) enables deep-tissue structural and functional imaging in vivo, yet high-speed, long-term recording—particularly in deep-brain three-photon microscopy (3PM)—is fundamentally constrained by scanning speed, tissue thermal load, and nonlinear photodamage. Sparse line scanning combined with low-power excitation directly reduces photon exposure, but conventional interpolation fails under severe shot noise while heavy deep neural networks suffer from over-smoothing at high signal-to-noise ratios, calcium peak attenuation, and high computational overhead. Here we introduce **SPUR-MPM** (`PhysLite-3D`, `{{PARAMS_M}}`M parameters), a unified noise-conditioned lightweight 3D reconstruction framework integrating a noise-adaptive leave-one-out baseline anchor, variance-decoupled $\beta$-NLL learning, two-stage unrolled Poisson–Gaussian data consistency, and biophysical geometric/kinetic priors. Across 3D vascular stacks (MiniVess and Dryad 3PM), multi-laboratory calcium recordings (Neurofinder), and prospective 3PM validation, SPUR-MPM achieves `{{THERMAL_REDUCTION_2P}}`–`{{THERMAL_REDUCTION_3P}}`-fold thermal load reduction and up to `{{ACQ_SPEEDUP_MAX}}`-fold acquisition speedup while preserving capillary topology (`clDice {{L1_CLDICE}}`), low-photon calcium transient fidelity (`Event F1 {{L2_6X_F1}}`, `{{L2_PEAK_IMPROVE}}` peak recovery gain), and calibrated uncertainty bounds with `{{PARAM_RATIO_VS_PRETRAIN}}`× fewer parameters than pretrained foundation backbones.

---

## 1. Introduction（3–4 段，约 600–800 词）

1. **段 1（活体多光子与三光子深脑成像的物理铁三角）**：介绍双光子（2PM）与三光子（3PM，1300/1700 nm）在深脑血管和神经集群钙成像中的独特优势，以及激光平均功率受限（组织水吸收热损伤红线）、非线性光漂白/光毒性与点扫描帧率之间的根本物理权衡。
2. **段 2（稀疏扫描 + 降功率的机遇与现有重建方法的三大失败机理）**：
   - 解析插值在高光大胞体有效，但在低光子散粒噪声和小胞体/细毛细血管下剧烈退化；
   - 现有深度学习去噪/重建模型（如 UNet3D、重型预训练骨干）存在三大未解瓶颈：① 异方差 NLL 的 $1/\sigma^2$ 梯度萎缩导致细血管断裂与钙峰衰减；② 噪声盲卷积在 1× 高光与 6× 低光间顾此失彼（1× 反而弱于无偏插值）；③ 忽视等扫描行预算下空间降采样与时间降帧的物理对称比较，以及缺乏硬件加速与光损伤定量模型。
3. **段 3（本文核心方案与三层验证贡献总结）**：提出统一轻量物理引导架构 `PhysLite-3D`（`<1M` 参数），简述四项创新（噪声感知门控残差、$\beta$-NLL + 两步展开 PG-DC、双层几何/AR(1) 动力学先验、采集加速与光热损伤量化模型），并概述三层递进验证结构（结构 → 功能 → 真实 3PM）与零泄漏统计审计标准。

---

## 2. Results

### 2.1 Unified physics-guided lightweight framework and acquisition–photodamage physics（对应 **Fig. 1** & **Table 1**）
- 阐明统一架构如何通过物理条件向量 $\mathbf{c}_{\text{phys}}$ 兼容 ZYX 血管结构与 TYX 钙功能，以及为何仅 `{{PARAMS_M}}`M 参数即可覆盖跨模态任务。
- 给出含振镜回扫死区时间的真实采集加速比 $S_{\text{acq}}(k_y)$（2PM Resonant-Galvo `{{SPEEDUP_2P_KY4}}`×；3PM Galvo-Galvo `{{SPEEDUP_3P_KY4}}`×）与组织热负荷/非线性光毒性削减模型（`ky=4 · 6×` 下 2PM 降热 `9.80×`、3PM 降热 `7.27×`、非线性光毒性降 `24.0×`）。
- **占位引用**：`Fig. 1a–f`（Source Data: `source_data_fig1_*.csv`）；`Table 1`。

### 2.2 Layer 1: High-fidelity 3D microvascular structural and topological reconstruction（对应 **Fig. 2**）
- **定性展示**：Dryad 3P 深脑血管（浅/中/深三层成对偶奇切片 + XZ/YZ 断面）与 MiniVess 专家 3D GT 血管树（细毛细血管 `<6 µm` 与分叉点局部放大 + 同色标误差图）。
- **定量结果**：
  - 全层/交错覆盖相对静态跳层带来显著增益（`+{{L1_STAGGER_PSNR}}` dB）；
  - 引入 $\beta$-NLL + 多尺度 3D Hessian 脊线损失后，在零泄漏独立冻结 3D 分割评估器下（Oracle Dense 上限 `Dice {{ORACLE_DICE}} / clDice {{ORACLE_CLDICE}}`），`PhysLite-3D` 实现 Missing PSNR `{{L1_PSNR}}` dB、3D Dice `{{L1_DICE}}`、3D clDice `{{L1_CLDICE}}`、管径误差 `{{L1_RADIUS_UM}}` µm，**同步超越 `I0+Gauss` 与 `UNet3D-L1`**；
  - 血管前景不确定度校准与风险排序：Mondrian `FG-PICP@90% = {{L1_FG_PICP}}`，8×8 `Patch ρ = {{L1_PATCH_RHO}}`，前景内 AURC 胜过 $\sqrt{\max(\hat\mu,0)}$ 平凡基线 `+{{L1_FG_AURC_GAIN}}%`。
- **占位引用**：`Fig. 2a–f`（Source Data: `source_data_fig2_*.csv`）。

### 2.3 Layer 2a: Equal scan-line budget allocation and photodamage–fidelity Pareto frontier（对应 **Fig. 3**）
- 在严格相同 25% 扫描行预算下，对称比较三种时空分配策略叠加各自神经重建的结果：
  - `P-A (ky=1, kt=4)` + 神经去噪：`1× F1 = {{PA_NN_1X}}`，`6× F1 = {{PA_NN_6X}}`；
  - `P-B (ky=2, kt=2)` + `PhysLite-3D`：`1× F1 = {{PB_NN_1X}}`，`6× F1 = {{PB_NN_6X}}`；
  - `P-C (ky=4, kt=1)` + `PhysLite-3D`：`1× F1 = {{PC_NN_1X}}`，`6× F1 = {{PC_NN_6X}}`。
- 严格分解「采样分配收益」「同输入神经收益」「系统总收益」，并展示 19 点固定 $z$ FROC 曲线与 31-shift 循环错时零分布，确立「热负荷削减倍数 vs 钙事件保真度」的帕累托最优工作区。
- **占位引用**：`Fig. 3a–e`（Source Data: `source_data_fig3_*.csv`）。

### 2.4 Layer 2b: Stratified calcium transient fidelity across photon regimes and soma scales（对应 **Fig. 4** & **Table 2**）
- **六工况总览（`ky ∈ {2,4,8} × {1×, 6×}`，3 seeds 跨 4 实验室 5 未见小鼠）**：
  - **1× 高亮大胞体（`1× Bright-Large`）**：噪声感知门控残差消除过平滑，`PhysLite-3D` 达 Event F1 `{{STRATA_1X_BL_F1}}`（对比 `I0_psis_st {{STRATA_1X_BL_I0}}`），在不损失事件保真前提下直接获得 **4× 光损伤削减与采集加速**；
  - **6× 低光暗部小胞体（`6× Dim-Small`）**：`PhysLite-3D` 达 Event F1 `{{STRATA_6X_DS_F1}}`（显著超越 `I0_gauss {{STRATA_6X_DS_GAUSS}}`、`UNet3D {{STRATA_6X_DS_UNET}}` 与重型预训练 `T2R {{STRATA_6X_DS_T2R}}`）；
  - **峰幅收缩拆解**：Matched-TP 原始 ADU 峰幅偏差改善至 `{{L2_TP_PEAK_ERR}}%`（旧 `T0` 为 `{{OLD_T0_TP_PEAK_ERR}}%`），All-Ref 峰幅偏差改善至 `{{L2_ALL_PEAK_ERR}}%`；
  - **跨实验室泛化**：展示 Svoboda / UCL / Columbia CA1 (GCaMP6f) / Harvard 逐录像散点与 LOLO-3（留 Svoboda）验证结果，诚实报告难域 `03.00` 的性能边界。
- **占位引用**：`Fig. 4a–f`（Source Data: `source_data_fig4_*.csv`）；`Table 2`。

### 2.5 Layer 2c: Neuronal soma integrity, mechanism ablation, uncertainty bounds, and model efficiency（对应 **Fig. 5**）
- **神经元结构完整性（TYX-S）**：展示紧邻低相关胞体对的线剖面谷深（valley depth）、胞体边界锐度与单向抗串扰指标（`{{L2_BLEED_VAL}}`），证明小胞体与拥挤区不粘连。
- **机制消融与物理一致性**：逐项展示去除 `AR(1)` 创新损失、退回单步 `PG-DC`、替换为 `Hard-DC`/`No-DC` 的配对差值；验证两步展开 `PG-DC` 将 6× 缝梯度比从 `{{OLD_SEAM_RATIO}}` 降至 `{{NEW_SEAM_RATIO}}`（真值 `1.142`），并压低误报 `{{FP_DROP_PCT}}%`。
- **模型参数量与效率优势**：直接对比 `PhysLite-3D`（`{{PARAMS_M}}`M, `{{FLOPS_G}}` GFLOPs, `{{FPS_HOT}}` fps, `{{VRAM_GB}}` GiB）vs `UNet3D`（1.03M）vs 预训练 `T2R`（23.4M, `2.66` fps, `4.04` GiB）——以 **约 30× 更少参数**实现更优低光保真与更快推理。
- **校准区间与失效边界**：展示物理 `raw_roi0` 域下 90% 轨迹置信带覆盖率（`{{U_PICP_1X}}` / `{{U_PICP_6X}}`）与 `ky=8` 失效边界，诚实标注事件级 FP 排序 AUROC 局限。
- **占位引用**：`Fig. 5a–f`（Source Data: `source_data_fig5_*.csv`）。

### 2.6 Layer 3: Prospective validation in real three-photon microscopy（对应 **Fig. 6** · *待实测数据采集后回填*）
- **状态标签**：`{{LAYER3_STATUS: PENDING_3P_ACQUISITION -> VALIDATED_3P}}`
- **前置物理标定基座**：承接真实 3PM（Dryad 3P 深脑血管 + SQH 3P 超低光子 PTC 与 $1/N$ 噪声标定）的实测噪声统计。
- **前瞻性 3PM 实机验证（实测数据就位后回填）**：
  - 展示实测 3PM 采集参数（波长 `{{3P_LAMBDA_NM}}` nm、深度 `{{3P_DEPTH_UM}}` µm、实测物镜下平均功率 `{{3P_POWER_DENSE_MW}} → {{3P_POWER_SPARSE_MW}}` mW、实测帧率/采集时间缩短 `{{3P_SPEEDUP_MEAS}}`×、热负荷实测削减 `{{3P_THERMAL_MEAS}}`×）；
  - 展示冻结权重 `PhysLite-3D` 在真实 3PM 稀疏扫描与低功率成对/重复刺激数据上的定性伪彩图、单胞体钙轨迹对比与定量保真度。
- **占位引用**：`Fig. 6a–e`（Source Data: `source_data_fig6_*.csv`）。

---

## 3. Discussion（4 段，突出科学洞察与诚实边界）
1. 为什么在稀疏低光多光子显微中，“物理条件化的轻量专用 3D 网络（`<1M`）”击败了“自然图/低帧率预训练大模型（`23.4M`）”——以及二者在胞体语义 vs 时序事件保真上的互补启示；
2. 异方差 NLL 的梯度摆烂机制与 $\beta$-NLL / AR(1) 生物物理先验对高动态稀疏显微信号的普适意义；
3. 等扫描预算下空间降采样与时间降帧的权衡规律对下一代低损伤 2PM/3PM 硬件扫描控制器的设计启示；
4. **诚实局限性清单**：① 离线推理吞吐（`{{FPS_HOT}}` fps）尚需 TensorRT/FP8 量化才能匹配 7–30 Hz 实时闭环；② 极端跨指示剂/高读噪域（如 CA1 GCaMP6f `03.00`）与 `ky=8` 仍存在物理信息上限；③ 无人值守自动胞体分割与事件级概率校准仍是开放问题；④ 回顾性删行与实机扫描振镜动力学的差异边界。

---

## 4. Methods（精简可复现，对应代码模块）
- **4.1 Datasets, ethical provenance, and zero-leakage splits**（MiniVess 5-fold, Dryad 3P 3-fold, SQH 3P, Neurofinder S1 + LOLO-3, 3PM 32-field metadata schema）
- **4.2 Forward degradation, acquisition timing, and thermal/photodamage modeling**（`func_dataset.py`, `photodamage.py`）
- **4.3 Unified `PhysLite-3D` architecture**（`v2_r6_temporal_loo`, blind noise estimation, FiLM gated residual, 2-stage unrolled PG-DC）
- **4.4 Physics-informed objective functions**（$\beta$-NLL, multiscale anisotropic 3D Hessian loss, AR(1) asymmetric calcium innovation loss）
- **4.5 Zero-leakage evaluation, ROI stratification, uncertainty calibration, and statistics**（`raw_roi0`, frozen reference catalog, 19-point FROC, 31-shift circular null, Mondrian Split Conformal, paired bootstrap/Wilcoxon, compute-only timing）
- **4.6 Data availability & Code availability**（GitHub release tag, SHA256SUMS, Source Data Excel/CSV）

---

## Tables（机器生成 CSV 占位）

### Table 1. Summary of datasets, imaging protocols, hardware speedup, and thermal/photodamage budgets
*(源数据：`reports/v2/r7_20261230/tables/table1_datasets_and_photodamage.csv`)*

| Layer | Dataset / Modality | Indicator / Target | Resolution & Rate | Split Protocol | Sparse & Photon Regime | Effective Acq. Speedup | Thermal Load Reduction | Nonlinear Photodose Reduction | Validation Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Layer 1 | Dryad 3PM (in vivo) | Brain vasculature | 0.98 µm XY / 5 µm Z | 3-fold LOMO | `ky=2,kz=2` (25%) | `{{T1_DRYAD_SPD}}` | `4.0×` | `4.0×` | `{{T1_DRYAD_ST}}` |
| Layer 1 | MiniVess 2PM (70 vols) | Brain vasculature + GT | Anisotropic ZYX | 5-fold CV | `ky=2,kz=2` / `ky=4,kz=1` | `{{T1_MV_SPD}}` | `4.0×` | `4.0×` | `{{T1_MV_ST}}` |
| Layer 2 | Neurofinder 2PM (4 labs) | GCaMP6s/6f soma | 0.59–1.25 µm / 6.75–8 Hz | S1 + LOLO-3 | `ky∈{2,4,8} × {1×,6×}` | `{{T1_NF_SPD}}` | `2.0×–19.6×` | `2.0×–48.0×` | `{{T1_NF_ST}}` |
| Layer 3 | SQH 3PM + Prospective 3PM | 3PM calibration & in vivo | `{{T1_3P_RES}}` | Frozen zero-shot | `ky∈{2,4}`, low power | `{{T1_3P_SPD}}` | `{{T1_3P_THERM}}` | `{{T1_3P_NL}}` | `PENDING_3P` |

### Table 2. Main quantitative benchmark and model efficiency comparison (Neurofinder S1, `ky=4`, 3-seed mean ± SD)
*(源数据：`reports/v2/r7_20261230/tables/table2_main_benchmark_and_efficiency.csv`)*

| Method | Params (M) | VRAM (GiB) | Speed (fps) | 1× F1 (All / Bright-Large) | 6× F1 (All / Dim-Small) | 6× FP/min/cell | 6× Matched-TP Peak Err (%) | 6× Seam Ratio | 6× PICP@90% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `I0_psis_st` (Analytic) | 0 | 0 | `{{FPS_ST}}` | `0.5367 / {{BL_ST}}` | `0.3309 / {{DS_ST}}` | `{{FP_ST}}` | `{{TP_ST}}` | `{{SM_ST}}` | — |
| `I0_gauss_psis` (Analytic) | 0 | 0 | `{{FPS_G}}` | `0.5089 / {{BL_G}}` | `0.3402 / {{DS_G}}` | `{{FP_G}}` | `{{TP_G}}` | `{{SM_G}}` | — |
| `UNet3D-L1` | 1.03 | `{{VR_U}}` | `{{FPS_U}}` | `{{F1_1X_U}}` | `{{F1_6X_U}}` | `{{FP_U}}` | `{{TP_U}}` | `{{SM_U}}` | `0.6519` |
| `T0` (R6 Lightweight) | 0.73 | `{{VR_T0}}` | `{{FPS_T0}}` | `0.5179 / {{BL_T0}}` | `0.3691 / {{DS_T0}}` | `{{FP_T0}}` | `{{TP_T0}}` | `2.349` | `0.8707` |
| `T2R` (DINOv3+SRDTrans) | 23.4 | `4.04` | `2.66` | `0.5223 / {{BL_T2R}}` | `0.3635 / {{DS_T2R}}` | `{{FP_T2R}}` | `{{TP_T2R}}` | `1.805` | `0.8839` |
| **`PhysLite-3D` (Ours)** | **`{{P_OUR}}`** | **`{{VR_OUR}}`** | **`{{FPS_OUR}}`** | **`{{F1_1X_OUR}}`** | **`{{F1_6X_OUR}}`** | **`{{FP_OUR}}`** | **`{{TP_OUR}}`** | **`{{SM_OUR}}`** | **`{{PICP_OUR}}`** |
