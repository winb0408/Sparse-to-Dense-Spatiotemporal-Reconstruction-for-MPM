# Nature Communications 图表视觉规范与 6 张主图详细规格书

> **核心审美原则（Nature Communications / Nature Methods 标准）**：
> 1. **纯白底统计面板 + 深底均匀感知伪彩显微图**：所有统计/原理面板使用纯白背景（`#FFFFFF`）、无外框（去除 top/right spines，细黑轴线 `0.6 pt`）、极简网格（仅浅灰水平虚线或无网格）、**禁止 3D 阴影/霓虹渐变/彩虹色带（jet/rainbow）**。
> 2. **严格物理尺寸与排版印刷规范**：
>    - 双栏全宽图：**`180 mm`**（7.09 in），最大高度 ≤ `220 mm`（推荐 `110–165 mm`）；单栏图 **`88 mm`**（3.46 in）。
>    - 字体：**Arial / Helvetica** 无衬线字体；面板编号使用**小写加粗 `a`, `b`, `c`...（8 pt bold）**，坐标准则标签 `7 pt`，刻度与图例 `6–6.5 pt`，保证 100% 缩印至 A4 杂志双栏时绝对清晰。
>    - 导出格式：**矢量 `PDF`（可编辑字体 `pdf.fonttype = 42`）+ 高清 `300/600 dpi PNG`**。
> 3. **统一色盲友好科学调色板（全篇固定语义，禁止换色）**：
>    - **Our Method (`PhysLite-3D`)**：主深赤红 `#C25759`（或强调深红 `#B83B3E`）
>    - **Lightweight Baseline (`T0`)**：静谧蓝 `#599CB4`
>    - **Pretrained Backbone (`T2R` 23.4M)**：紫灰 `#7E6B9E`
>    - **`UNet3D-L1`**：灰橄榄 `#7A8B6E`
>    - **Analytic Baselines (`I0_psis_st` / `I0_gauss`)**：浅钢灰 `#8C96A0` / 暖沙色 `#D4A359`
>    - **Dense Reference / Oracle**：深炭黑 `#222222`
>    - **显微图像伪彩（固定 LUT，同 ROI 跨方法严禁独立拉伸）**：
>      - 血管强度：`magenta` / `inferno`（深底高对比）；
>      - 钙荧光强度：`viridis` / 定制绿色荧光 sequential map（深底）；
>      - 绝对误差热图：`magma`（统一误差上限）；
>      - 缺失行 Mask 叠加：半透明青色 `#00D1D1`（alpha 0.25）。
> 4. **强制数据溯源（Nature Communications Source Data 政策）**：
>    - 每张主图与补充图的每一个定量数据点必须由机器落盘至 `reports/v2/r7_20261230/source_data/source_data_fig{N}_{panel}.csv`（最终可合并为 `Source_Data.xlsx` 分 Sheet 提交），绘图脚本**只能读取 CSV/NPZ 源数据**，严禁在绘图脚本中手写硬编码数字。

---

## 六张主图精确布局规范（与 `generate_natcomm_placeholders.py` 1:1 绑定）

### Fig. 1 | Unified physics-guided lightweight framework and acquisition–photodamage scaling（180 × 125 mm）
- **a**：物理问题示意——传统密集多光子/三光子扫描受限于热损伤红线与帧率，稀疏行扫描 + 降功率协同破局示意（EOM 消隐跳行）。
- **b**：`PhysLite-3D`（~0.8M）统一架构流图：`Y_obs, M` → 盲估噪声 $(\hat\alpha, \hat\sigma_r^2)$ & `v2_r6_temporal_loo` → 噪声 FiLM 调制轻量 3D 骨干 + `I0_st` 零初始化门控残差 → 两步展开 `PG-DC`（`Stage 1 → SeamRefineHead3D → Stage 2`）→ 双层物理先验（ZYX Hessian / TYX AR(1) 创新 + $\beta$-NLL）。
- **c**：硬件有效采集加速比曲线（`ky = 1, 2, 4, 8`），并列 2PM Resonant-Galvo 与 3PM Galvo-Galvo 含回扫死区时间的真实加速区间带。
- **d**：热负荷削减倍数 $k_y D^{1/m}$（2PM vs 3PM）与非线性光毒性削减倍数 $k_y D$ 联合热力图/等高线图，标出 `ky=4 · 1×`（4×）与 `ky=4 · 6×`（2PM 9.8× / 3PM 7.3× 降热，24× 降光毒性）。
- **Source Data**：`source_data_fig1_c_speedup.csv`, `source_data_fig1_d_photodamage.csv`。

### Fig. 2 | Layer 1: High-fidelity 3D microvascular structural and topological reconstruction（180 × 155 mm）
- **a**：Dryad 3P 深脑血管实测伪彩对比（浅/中/深三层成对偶奇切片 + XZ 断面，5 列：Dense Ref / Sparse 25% / `I0+Gauss` / `UNet3D-L1` / `PhysLite-3D` + 误差热图，统一 LUT 与 µm 比例尺）。
- **b**：MiniVess 专家 3D GT 血管树与细毛细血管（`<6 µm`）分叉局部放大对比（含独立冻结 3D 分割器的 TP/FN/FP 骨架叠图）。
- **c**：MiniVess 5 折（n=70 卷）逐折配对点图：Missing PSNR、3D Dice、3D clDice、管径误差（含 `Oracle Dense` 虚线上限）。
- **d**：按血管管径分层（主干 `≥6 µm` vs 细毛细血管 `<6 µm`）与深度分层（0–300 / 300–600 / 600–900 µm）的保真度增益，直证 $\beta$-NLL + 3D Hessian 对细血管的修复。
- **e**：血管前景内（FG-only）Risk–Coverage 选择性风险曲线（完整 100/95/90/85/80% 网格，对比水平随机基线与 $\sqrt{\max(\hat\mu,0)}$ 平凡基线）及 8×8 `Patch ρ` 柱图。
- **Source Data**：`source_data_fig2_c_minivess_metrics.csv`, `source_data_fig2_d_diameter_depth.csv`, `source_data_fig2_e_fg_uncertainty.csv`。

### Fig. 3 | Layer 2a: Equal 25% scan-line budget allocation and photodamage–fidelity Pareto frontier（180 × 125 mm）
- **a**：25% 等扫描行预算三模式时空采样几何示意（`P-A: ky1, kt4` vs `P-B: ky2, kt2` vs `P-C: ky4, kt1`），标注各自帧切换次数与时间间隔。
- **b**：1× 与 6× 下三模式**对称解析 vs 对称神经** Event F1 柱状+逐片配对点图（5 测试片 / 4 实验室），严格分解采样增益、同输入神经增益与系统总增益。
- **c**：6× 低光 19 点固定 $z$ FROC 曲线（Recall vs FP/min/cell），叠绘 31-shift 循环错时零分布 P95 下界。
- **d**：短事件 vs 长事件召回分层与起始延迟（Onset lag, ms）分布，揭示高帧率行稀疏模式捕获瞬态起点的物理机理。
- **e**：核心帕累托前沿图——横轴为组织热负荷削减倍数（2PM/3PM 双上/下轴），纵轴为 6× 钙事件 F1 / 峰值保真度，标注不同 `ky × D` 与 `P-A/B/C` 的最优工作包络。
- **Source Data**：`source_data_fig3_b_symmetric_budget.csv`, `source_data_fig3_c_froc.csv`, `source_data_fig3_d_duration_lag.csv`, `source_data_fig3_e_pareto.csv`。

### Fig. 4 | Layer 2b: Stratified calcium transient fidelity across photon regimes, soma scales, and laboratories（180 × 160 mm）
- **a**：典型单胞体原始 ADU 与 $\Delta F/F$ 轨迹对比（上：`1× 高亮大胞体`，展示无过平滑零退化；下：`6× 低光暗部小胞体`，展示强去噪保峰与误报抑制），叠绘参考事件竖线与 90% 校准置信带。
- **b**：六工况主矩阵热图/折线图（`ky ∈ {2,4,8} × {1×, 6×}`，3 seeds mean ± SD），并列 `I0_psis_st`, `I0_gauss`, `UNet3D`, `T0`, `T2R`, `PhysLite-3D`。
- **c**：四象限零泄漏分层增益图（`1× Bright-Large`, `1× Dim-Small`, `6× Bright-Large`, `6× Dim-Small`），清晰呈现相对最优解析插值的 $\Delta\text{Event F1}$。
- **d**：峰幅收缩拆解箱线/小提琴图（Matched-TP 峰幅偏差% vs All-Ref 峰幅偏差%，原生 ADU 口径），直证 $\beta$-NLL + AR(1) 创新损失显著缓解 70% 削峰。
- **e**：跨实验室零样本泛化逐录像对比（Svoboda `02.01`, UCL `01.00/01.01`, Columbia CA1 GCaMP6f `03.00`, Harvard `04.00`）+ LOLO-3（留 Svoboda）复核。
- **Source Data**：`source_data_fig4_a_traces.csv`, `source_data_fig4_b_six_conditions.csv`, `source_data_fig4_c_roi_strata.csv`, `source_data_fig4_d_peak_decomp.csv`, `source_data_fig4_e_cross_lab.csv`。

### Fig. 5 | Layer 2c: Neuronal soma integrity, physical mechanism ablation, and model efficiency（180 × 135 mm）
- **a**：6× 紧邻低相关胞体对伪彩峰值帧 + 横截线剖面（line profile），量化胞体间谷深（valley depth）与单向抗串扰。
- **b**：机制消融森林图（配对 $\Delta\text{F1}$、$\Delta\text{FP/min/cell}$、$\Delta\text{Matched-TP Peak Err}$）：`Full PhysLite-3D` vs `-AR(1)` vs `-2StageDC` vs `Hard-DC` vs `No-DC` vs `-NoiseFiLM`。
- **c**：两步展开 `PG-DC` 消除观测/缺失行拼接缝证据（残差行剖面 + 6× 缝梯度比柱图对比 `clean_ref 1.142`、`T0 2.349`、`T2R 1.805` 与 `PhysLite-3D`）。
- **d**：模型参数量–推理速度–6× 性能气泡图（横轴：参数量 log 尺度 `0.73M / ~0.8M / 1.03M / 23.4M`，纵轴：6× Event F1，气泡面积：峰值显存 GiB，颜色：纯前向 fps）。
- **e**：物理 `raw_roi0` 域下 90% 置信带覆盖率（PICP@90%）与区间半宽对比（1× / 6×），并在图注诚实标注事件级风险排序边界。
- **Source Data**：`source_data_fig5_a_soma_profile.csv`, `source_data_fig5_b_ablation.csv`, `source_data_fig5_c_seam_ratio.csv`, `source_data_fig5_d_efficiency.csv`, `source_data_fig5_e_ucalib.csv`。

### Fig. 6 | Layer 3: Prospective validation on real three-photon microscopy（180 × 120 mm · *待实测数据采集后回填*）
- **a**：真实 3PM 采集系统与实验协议示意（1300/1700 nm 激发、EOM 稀疏行消隐与低功率配对/重复刺激设计、32 字段元数据与 H1–H7 质控流）。
- **b**：真实 3PM 超低光子物理噪声标定前置基座（SQH 3P PTC 线性度与盲估 $\hat\alpha$ 验证 + 实测新采 3PM 噪声验证）。
- **c**：真实 3PM 活体稀疏/低功率定性伪彩对比（Dense High-Power Ref / Real Sparse Low-Power Input / Analytic `I0` / Frozen `PhysLite-3D` + 局部放大与比例尺）。
- **d**：真实 3PM 单细胞钙瞬态或重复刺激响应轨迹恢复对比（标注实测平均功率 mW 与热负荷削减倍数）。
- **e**：真实 3PM 定量保真指标与实测采集时间/热负荷削减核账汇总。
- **Source Data**：`source_data_fig6_b_3p_noise.csv`, `source_data_fig6_d_3p_traces.csv`, `source_data_fig6_e_3p_metrics.csv`。

---

## 补充图清单（Supplementary Figures S1–S5）
- **Supp. Fig. 1**：R6→R7 物理域审计（`border_p1_nonneg` 修复 `03.00 6×` 暗底偏移、`v2_r6_temporal_loo` 93 项回归门控、`raw_roi0` vs `signed` / `raw_pix0` 敏感性）。
- **Supp. Fig. 2**：MiniVess 全部 5 折与 Dryad 3P 全部 3 折逐体伪彩 montage 及失败深层案例。
- **Supp. Fig. 3**：Neurofinder 全 5 测试片逐录像 FROC 曲线与 `03.00`（CA1 GCaMP6f）难域失败例深度剖析。
- **Supp. Fig. 4**：自动胞体检测（S2）局限性与事件级风险排序 AUROC 负结果诚实归档。
- **Supp. Fig. 5**：硬件扫描参数敏感性分析（不同驻留时间、谐振频率、帧回扫时间下的 $S_{\text{acq}}(k_y)$ 曲线）与离线 GPU 计时分解。
