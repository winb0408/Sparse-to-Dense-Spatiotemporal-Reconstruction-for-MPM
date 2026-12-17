# SPUR-MPM v2 项目审阅全景手册（GitHub 阅读版）

> **更新时间**：2026-12-17 ｜ **分支**：`spur-mpm-v2` ｜ **交互网页版**（支持按阶段筛选与点击全屏放大）：[index.html](index.html)  
> **证据边界**：Phase 0 / Phase 1（含 CNR 与 R2 闭环）/ Phase 3 / Phase 2 Wave 1（16/16 runs、全长 245 项评测）已完整落地；**Wave 2（$k_y \in \{2, 8\}$ 与 3-Fold LOLO）尚未启动，须先通过独立 R3 复审**。

---

## 一页速览：30 秒看懂项目进展与真实边界

- **已完成规模**：旧版 `PUR-MPM` 保持 100% 只读隔离；`run_phase0_check` **100/100 通过**；Phase 3 完成 3 套真实多光子物理标定；Phase 1 完成 Dryad 3P（3 鼠 10 卷）+ MiniVess 专家 3D GT（70 卷 5 折）+ 血管 CNR 零重训补测；Phase 2 Wave 1 完成 Neurofinder 跨实验室 S1 全部 **16/16 runs**、5 部完整测试录像（**17,325 帧 / 1,729 专家 ROI / 245 项评测**）与 1×/4×/6×/10× 低光子压力分析。
- **稳健证实的收益**：
  1. **Staggered-YZ 交错采样**（等 25% 预算）在静态 3D 脑血管上稳定胜过传统静态跳行（MiniVess +0.80 dB、骨架召回 +5.9 pp；Dryad 3P +0.20 dB）；
  2. **泊松–高斯软一致性（PG-DC）**在真实超低光子 3P 上将 Hard-DC 造成的扫描横纹砍掉 49–60%（+1.41~+2.92 dB）；
  3. **功能保真损失**在 Neurofinder 钙成像上相对常规 UNet 明显护住钙瞬态事件检出（原生 1× Event F1 +0.053，6× 低光压力下 PG-DC 相对 UNet F1 +0.059）；
  4. **U-Calib 不确定性排序**在血管前景内显著优于随机与亮度平凡基线（8×8 块级相关 ρ = 0.78–0.81）。
- **必须诚实保留的负结果与待修项**：
  1. 静态血管上 `AD-Recon-Struct` 相对交错 `UNet3D-L1` 精度优势很小（Dryad 持平、MiniVess 集成 +0.13 dB），直接加 `soft-clDice` 拓扑损失损害保真并已止损淘汰；
  2. 原生 1× Neurofinder 上简单时空插值 `I0-PSIS` 事件 F1（0.5423）与主方法（0.5414）持平且近邻相关偏移更小，**不能宣称主方法击败所有解析基线**；
  3. 跨实验室难域 `03.00`（海马 CA1 / GCaMP6f）显著退化；6× 压力下 PG-DC 波形相关 r 低于 LP6 UNet，且仅看四包外室时 nRMSE 均值优势消失；
  4. `LP6 PG-DC` 方差头 NLL 异常偏高（~14,200）、`LP6 No-DC` 末步出现 NaN，且 Phase 1 前景覆盖与 Phase 2 ROI 校准口径（归一化域 vs 物理域）仍需在 **R3 复审**中优先修复。

---

## 一、研究背景、科学动机与竞争定位

点扫描双光子/三光子显微（2P/3P）受限于“**扫描速度 – 视场 – 光毒性/散粒噪声**”三重约束。通过将扫描行数缩减至 25%（$k_y = 4$）可直接换来 4× 提速或 1/4 剂量，但常规静态跳行与纯 L1 重建会导致细毛细血管断裂、神经元快钙瞬态被削平以及邻胞串扰。

- **旧版 v1（`PUR-MPM`, E000–E027）证伪起点**：v1 实证表明 Domain-A Wiener 反卷积无净增益（-0.053 dB）、3.88M 双编码器相对单分支冗余，且仅测静态血管无法检验神经元 $\Delta F/F$ 动力学保真——v2 据此彻底重构。
- **与前沿工作差异化**：相比只做稠密去噪的 DeepCAD-RT/SUPPORT、静态跳行无不确定性的 IRIS，以及强依赖额外预扫稠密结构参考栈的 SPARC，SPUR-MPM v2 聚焦**硬件零改造的交错稀疏采集 + 解耦轻量化重建（0.73–0.89M）+ 物理散粒噪声软一致性 + 风险可审计不确定性**。

---

## 二、方法架构与四大核心创新

```mermaid
flowchart LR
    A["创新 1：交错稀疏采集<br/>Staggered-YZ (3D) / PSIS (2D+T)<br/>25% 行观测 · 零硬件改造"] --> B["创新 2A：AD-Recon 解耦骨干<br/>局部基线锚定 + 轴分解残差块<br/>功能模式 0 时间下采样 · 0.73–0.89M"]
    B --> C["创新 2B：PG-DC 物理软融合<br/>σ²_shot = α·μ + σ²_r (FP32)<br/>高光保峰 · 暗区去条纹"]
    C --> D["创新 3：双域保真损失<br/>功能：L_hp + L_dt + L_corr + L_anti_bleed<br/>结构：Charb + AnisoGrad（拓扑正则已止损）"]
    C --> E["创新 4：U-Calib 不确定性审计<br/>异方差 + M=3 集成 + 共形校准<br/>结构风险图 / ROI 置信带 / AURC"]
```

1. **创新 1 · 交错稀疏采集协同（Staggered-YZ / PSIS）**：等 25% 预算下让相邻 Z 层或相邻时间帧轮换采样行相位，4 层/帧扫满 100% 空间网格，无需额外稠密预扫栈。*实证：结构 3D 稳定大胜；功能数据上因模型而异。*
2. **创新 2 · 解耦轻量化网络（AD-Recon）+ PG-DC 物理软一致性**：先用滑窗从稀疏观测聚合局部解剖基线 $\hat B$，再由轴分解网络专注预测纯动态残差 $\widehat{\Delta\mu}$（严禁时间下采样）；观测行按真实泊松–高斯噪声方差做 FP32 贝叶斯软融合。*实证：超低光子 3P 砍掉 49–60% 横纹；低光钙成像事件 F1 占优但存在 r 与外室权衡。*
3. **创新 3 · 双域保真目标函数**：功能四项损失在原生 1× 上显著守护事件 F1（+0.053）；结构 `soft-clDice` 经两次严格消融证伪并主动淘汰。
4. **创新 4 · U-Calib 统计不确定性与风险排序**：8×8 块级误差相关达 0.78–0.81、前景 AURC 显著优于随机与亮度平凡基线；但前景与跨域 90% 覆盖仍需 R3 修正。

---

## 三、神经功能信号验证流程（Phase 2）

验证对象是**相对 100% 稠密钙成像参考的功能保真**（专家标注为空间细胞 ROI，无同步电生理或真实 spike 标签）：

1. **按真实小鼠 ID 零泄漏切分**：Svoboda 3 鼠 5 包训 → `00.08` 前 1,600 帧验 / 后 1,636 帧校（留 100 帧安全带）→ 同室新鼠 `02.01` + 3 家外室 4 鼠（`01.00 / 01.01 / 03.00 / 04.00`，共 17,325 帧、1,729 专家 ROI）测试。
2. **25% 稀疏行模拟与低光压力**：原生 1× 直接采样；4×/6×/10× 先在原始 ADU 域注入标定后的 Poisson–Gaussian 退化，再沿用原录像观测域归一化与固定 best 权重全长分窗推理（时间窗 64/16，空间 192/32）。
3. **物理正荧光域提取 $\Delta F/F$**：统一做 $F_{\mathrm{phys}} = \max(x_{\mathrm{norm}} s + o - b_0, 0)$，对全部 1,729 个固定专家 ROI 逐帧求均值，再以各自时间序列第 20 百分位 $P_{20}$ 作 $F_0$ 计算 $\Delta F/F$（无 neuropil 扣除，预测与参考各自估计 $F_0$）。
4. **多维功能评测**：波形 Pearson r / nRMSE、钙瞬态峰检测（`median + 3σ`）与 ±250 ms（按整数帧量化约 ±250–296 ms）一对一匹配 **Event F1**、峰幅衰减与 20% 上升 onset 延迟、近邻（<30 µm）相关绝对偏移 $\Delta r_{\mathrm{near}}$，以及三口径 CNR。
5. **独立 ROI 覆盖审计（已知口径缺口）**：在归一化域计算 ROI×timepoint 经验 PICP@90% 与 AURC，尚未与物理域主功能口径统一（列为 R3 优先修整项）。

---

## 四、全项目 18 张核心图表通俗解析索引

> 完整图文混排、筛选与全屏缩放体验请直接打开本地交互网页：[index.html](index.html)

### A. Phase 1 · 静态三维血管结构（8 张）

| 编号 | 图表 | 一句话看懂 | 核心数字与避坑提示 |
| :--- | :--- | :--- | :--- |
| **P1-01** | [Dryad Fig 1 · 多深度 XY 重建](../../../figures/v2/phase1_dryad_3p/fig1_dryad_3p_xy_multidepth_comparison.png) | 浅/中/深三层成对偶奇层外观对比，看 3D 交错网络把模糊血管拉清晰 | 交错 UNet (26.87 dB) / AD-Ens3 (26.90 dB) 胜高斯 +0.53~0.56 dB；AD 与 UNet 几乎打平；不同深度独立色阶 |
| **P1-02** | [Dryad Fig 1b · 绝对残差热图](../../../figures/v2/phase1_dryad_3p/fig1b_dryad_3p_residual_error_maps.png) | 统一 0–0.22 彩虹色标定位残差与条纹 | 缺失 MAE 从 I0 0.0508 降至交错 0.0420；高斯列血管边缘泛红发糊；背景均匀底噪来自含噪参考 |
| **P1-03** | [Dryad Fig 2 · 正交 Y–Z 剖面](../../../figures/v2/phase1_dryad_3p/fig2_dryad_3p_yz_staggered_vs_static.png) | 从侧面一眼看懂交错棋盘如何消灭静态空层 | 3/3 折一致正增益：UNet +0.214 dB、AD +0.202 dB；单纯 I0 线性插值吃不到跨层红利 |
| **P1-04** | [Dryad Fig 3 · U-Calib 与深度衰减](../../../figures/v2/phase1_dryad_3p/fig3_dryad_3p_ucalib_and_depth_profile.png) | 不确定性热图紧贴血管壁，风险排序有效、深层 600–900 µm 衰减明显 | 8×8 Patch ρ = 0.813，FG-AURC 胜随机 48.5%、胜亮度平凡 +3.4%；R2 闭环前景 PICP 79.45% 低于 86% 下限 |
| **P1-05** | [MiniVess Fig 1 · 专家 GT 叠加](../../../figures/v2/phase1_minivess/fig1_minivess_xy_pseudocolor_and_gt_topology.png) | 绿 TP / 粉漏检 / 青误检直观照出主干与毛细血管拓扑还原 | 交错 UNet/AD 在 `mv60` 达 Dice 0.946–0.949 逼近稠密上限 0.941；单例仅展示，总体看 P1-06 |
| **P1-06** | [MiniVess Fig 2 · 70 例 5 折汇总](../../../figures/v2/phase1_minivess/fig2_minivess_gate1_summary.png) | 70 例专家 GT 总账：交错采样大胜，`soft-clDice` 证伪淘汰 | 交错 UNet 胜静态 +0.799 dB / 骨架召回 +5.9 pp；`AD-Ens3` 最高 28.91 dB；原始拓扑项致 PSNR 跌 1.78 dB |
| **P1-07** | [MiniVess Fig 3 · 毛细血管不确定性](../../../figures/v2/phase1_minivess/fig3_minivess_ucalib_pseudocolor_and_audit.png) | 放大 112×112 毛细血管网，σ̃ 精准锁定血管边缘误差 | 8×8 Patch ρ = 0.783，FG-AURC 胜随机 63.0%、胜亮度平凡 +8.6%；R2 前景 PICP 85.06%（UNet 仅 60.42%） |
| **P1-08** | [Phase 1 血管 CNR 汇总图](../../../figures/v2/phase1_cnr_r2/fig_phase1_vessel_cnr.png) | 双数据集 5 柱血管 CNR 对比，同时破除“高 CNR = 更好”迷思 | MiniVess 中位 AD 8.92 > UNet 8.71 > Gauss 7.40；Dryad 中位 Gauss 2.51 反而最高，证明模糊可刷高表观 CNR |

### B. Phase 3 · 多光子探测器物理标定（2 张）

| 编号 | 图表 | 一句话看懂 | 核心数字与避坑提示 |
| :--- | :--- | :--- | :--- |
| **P3-01** | [SQH 超低光子 3P 去条纹伪彩](../../../figures/v2/phase3_shot_noise/fig1_phase3_sqh_pgdc_destriping_pseudocolor.png) | 0.13–0.42 光子/像素真机 3P 上，PG-DC 彻底压制 Hard-DC 横纹 | 胜 Hard-DC +1.41~+2.92 dB、条纹比降 49–60%；静态平均靶标下 9 帧先验 No-DC 更高属物理必然；M3 有慢漂移 |
| **P3-02** | [6 面板多光子物理律标定](../../../figures/v2/phase3_shot_noise/fig2_phase3_ptc_and_scaling_laws.png) | 证明散粒噪声线性律、1/N 缩放与仅用 25% 稀疏行盲估 α | SQH PTC R² 达 0.966–0.9996；FMD 1/N 斜率 -0.84~-1.01；盲估 α 紧贴 y=x（误差低至 0.27%） |

### C. Phase 2 Wave 1 · Neurofinder 正式主图（4 张）

| 编号 | 图表 | 一句话看懂 | 核心数字与避坑提示 |
| :--- | :--- | :--- | :--- |
| **P2-01** | [Wave 1 Fig 1 · 空间激活帧与 CNR](../../../figures/v2/phase2_neurofinder/fig1_spatial_cnr.png) | 峰值帧重建视觉干净，同时证明空间 CNR 柱图奖励平滑基线 | `I0+G` 空间 CNR 最高（1.23–1.25），原图仅 0.73、AD 为 0.78——空间 CNR 必须配事件 F1 看 |
| **P2-02** | [Wave 1 Fig 2 · 单细胞轨迹与 Event F1](../../../figures/v2/phase2_neurofinder/fig2_functional_fidelity.png) | 8,000 帧曲线贴合，功能损失显著拉开相对 UNet 的事件检出优势 | AD-PSIS F1 0.5414 胜 UNet 0.4885（+0.053），去功能损失跌回 0.4882；但简单 `I0-PSIS` 亦达 0.5423 且近邻偏移更低 |
| **P2-03** | [Wave 1 Fig 3 · 低光子误差 CNR 总览](../../../figures/v2/phase2_neurofinder/fig3_low_photon_pgdc.png) | 1×→10× 误差 CNR 曲线与 6× 视觉对比：原生模型崩塌、LP6 稳住 | 原生 AD 从 8.48 暴跌至 1.77；6× 下 LP6 PG-DC 5.91 / No-DC 5.99；详细多指标权衡请看 P2-05~08 |
| **P2-04** | [Wave 1 Fig 4 · ROI 置信带覆盖](../../../figures/v2/phase2_neurofinder/fig4_ucalib_coverage.png) | 14 神经臂 ROI ΔF/F 90% 经验覆盖率汇总 | AD-PSIS 五包均值 0.871 进目标带，但难域 `03.00` 仅 0.7375；归一化域口径尚未与主功能物理域对齐 |

### D. Phase 2 Wave 1 · 压力测试与外室深析补图（4 张）

| 编号 | 图表 | 一句话看懂 | 核心数字与避坑提示 |
| :--- | :--- | :--- | :--- |
| **P2-05** | [补图 A · 训练条件 6 指标压力趋势](../phase2_wave1_analysis_20261217/charts_and_tables/pressure_training_regimes.png) | 6 指标全景对比原生训练 vs 6× 专训 vs 高斯平滑 | 原生 AD 10× 时 nRMSE 飙至 4.34、峰幅误差近 8×；LP6 PG-DC 稳在 nRMSE 0.76–0.88；1× 略逊反映单倍率权衡 |
| **P2-06** | [补图 B · 6× 专训四组 DC 权衡](../phase2_wave1_analysis_20261217/charts_and_tables/pressure_dc_tradeoffs.png) | 控制变量拆解 PG-DC vs Hard-DC vs No-DC vs UNet 的收益与代价 | 6× PG-DC F1 最高（0.3720）、近邻偏移最低（0.1126），但 r 低于 LP6 UNet（0.6386 vs 0.6849）；覆盖 94–97% 需防过宽 |
| **P2-07** | [补图 C · 跨实验室逐录像点图](../phase2_wave1_analysis_20261217/charts_and_tables/crosslab_per_movie.png) | 5 部测试片逐行摊开，不让均值遮盖难域 | 4 部 GCaMP6s 上 6× PG-DC 的 F1 均胜 UNet；但 `03.00`（海马 CA1 / GCaMP6f）r 暴跌至 0.2313、F1 0.2140 |
| **P2-08** | [补图 D · 五包 vs 外室敏感性](../phase2_wave1_analysis_20261217/aggregation_sensitivity/aggregation_sensitivity.png) | 哑铃图检验结论换口径后是否依然成立 | 6× 五包 nRMSE 巨大优势主要来自 `02.01` 上 UNet 异常值（8.44），仅四外室优势消失；但 PG 胜 UNet 的 F1 与反串扰保持稳健 |

---

## 五、下一步建议（R3 独立复审优先级）

在决定是否启动 Wave 2（$k_y \in \{2, 8\}$ 与 LOLO）之前，建议先通过独立 R3 复审收口 5 项关键问题：
1. **统一 Phase 2 物理正荧光域 ROI 校准口径**，并补报告置信带宽度；
2. **诊断低光方差头异常**（`LP6 PG-DC` NLL ~14,200 与 `LP6 No-DC` 末步 NaN）；
3. **补齐等预算对比**（`AD-PSIS` 三种子集成 vs 单种子消融）；
4. **针对 `03.00` 跨脑区/快指示剂域偏移**评估多倍率低光训练与基线窗长适配；
5. **收束顶刊叙事**：以克制、诚实、可复现的实证闭环为核心，不夸大负结果或边缘收益。
