# SPUR-MPM v2 R4-01 零训练可靠性修复与物理根因审计

> 生成于 2026-12-23 · 基线 `cda1da2` · 代码已修复但尚未提交时产出

## 1. 修复项与源码定位

- **P0-1 输入独立性**：`func_dataset.py` 增加 obs-only `fit_movie_obs_norm(obs_mask=...)`、仅观测盲估 `estimate_obs_noise_blind`、标定路径 `estimate_obs_noise_calibrated`（三路径显式分离：simulator / 独立仪器标定 / 盲估，失败回退常量并计数）；`eval_neurofinder_phase2.py` 先在退化观测上切片并生成 `(Y_obs, M)`，再严格仅用观测像素拟合 `norm_stats` 与 `(alpha, read_var)`，每个 arm 都用各自 obs-only `norm_stats` 归一化其评分参考，验证/测试共享同一路径。结构端核查：`load_struct_records` 的 `norm_stats` 仅在训练折 dense 卷上拟合，测试卷只应用训练折统计，无测试参考泄漏。
- **P0-2 分层 PICP 一致**：`uncertainty/calibration.py` 新增 `stratify_interval_coverage`，先由单一 Mondrian 区间图生成 `hits` 再按预测亮度与参考掩码分层，精确加权还原全局（断言 ≤1e-9）。`eval_phase1_cnr_and_r2_closure.py` 已改用它，并输出各组分子/分母、宽度（均值/中位/P90）及观测/缺失分层。
- **P0-3 高斯参数选参**：`eval_phase1_cnr_and_r2_closure.py` 删除接收测试参考的 `_choose_gauss_sigma`，改为 `select_gauss_sigma_on_val`，每折仅在验证折拟合并记录所选 sigma，测试高斯输出与测试参考无关。
- **P0-4 峰幅自比**：`metrics/functional.py` 先做 1-to-1 事件匹配，再对匹配对双方使用同一局部基线与峰顶规则；新增 `peak_rel_error_fixed_ref_time_mean`、`peak_rel_error_all_gt_mean`、`n_peak_matched/missed/extra/skipped_small`。恒等双峰（原 0.50）→ 0.0，`event_f1` 未改动且不变。
- **P1-1/P1-3 物理域 ROI 评估与校准**：评分与 ROI 校准共用 `_extract_physical_roi_traces`（物理逆变换、非负截断、P20 F0、F0 下限）；逐片输出逐 ROI 物理荧光、基线、触底率、精确率/召回/事件 F1、每分钟每细胞误报、统一参考分母诊断、PICP@90、半宽中位/P90、活动峰覆盖与风险曲线；按 `(arm, factor)` 在独立验证段拟合，原生迁移与分倍率重校分表。
- **P1-2 数值稳定性**：`physics/pg_dc.py` 加回 `(offset-b0)/scale` 并用高斯先验解析 `E[max(X,0)] = mu*Phi(z)+sigma*phi(z)` 得散粒方差（暗区不再依 `clamp(mu,0)` 归零）；`blocks.py` 的 `AnatomyGatedSpatialAttention` 聚合与梯度特征改 FP32；`train.py` 增加 `effective_updates`/`amp_skipped_steps`、仅有效步推进调度器、NaN/scale=0 早停、前 800 步加密验证、未裁剪评估 NLL 的亮/暗×观测/缺失分解，`amp_dtype` 默认 bf16（配置文件同步注释）；`baselines.py` 的 UNet3D/IRIS 接受并忽略 `dark_offset_norm` 以保持统一推理签名。

## 2. 关键复现证据

### 2.1 旧 lp6x_ad_recon_pg_dc__s0：NLL = 14,200.74 拆解（修复前）

- 权重 update=800，全窗均值 NLL **14,200.7437**；缺失区 NLL ≈ -0.0593；观测非暗区（`mu_raw > 0`，90.45% 观测像素）NLL = **-0.1779**，全体观测区因 9.55% 暗区（均 NLL 651,746）被拉高至加权均值 **~62,226.6**。
- 观测像素中 `mu_raw <= 0` 的暗区占 9.55%（571,183 / 5,982,417），其均 NLL = **651746.0**，`var_p50 = 1.0e-06`，`w_obs_mean = 0.9840` — 暗区后验方差触底、观测权重反向暴涨导致全部 NLL 贡献。
- 修复后同一旧权重（6× 观测）NLL 降至 ~690–732（但与旧 14200 不同窗口/时长，非直接可比）；仍余 ~1.8% 暗观测像素因旧权重毒化使 `mu_raw ~ -3` 而 `var_post` 触底 1e-6，须待 R4-05 重训修复。
- 修复公式在物理合理暗均（如 mu_phys=-0.5, σ=0.14）下给出 `shot_var>0`、`w_obs ∈ (0,1)`、`var_post>eps`，单元测试验证。

### 2.2 lp6x_ad_recon_no_dc__s0：NaN 根因（修复前复现）

- 历史日志首次 NaN 在 update 560（第 560 步起全 NaN，随后空跑 3440 步）。
- 复核脚本按更新顺序复现：update 559 起 GradScaler 连续退避 512→256→128→64→…→8，首次非有限 loss 出现在 **update 572**（复放与历史步号受 dataloader RNG 顺序影响略有差异）。
- 溢出时 `val_absmax=63584`（fp16 上限 65504），“anat→val→agg” 幅度沿 decoder 残差无归一化路径递增（1.6 → 14.5 → 108 → 1559 → 5616 → 16384 → 63520），在 `gate_out.out_proj` 首次 NaN。
- 用同一批数据复放对比：**FP32 全有限（0 非有限梯度）**、**bf16 全有限（0 非有限梯度）**、**fp16 batch2 即 NaN（74 个参数非有限梯度）**。确认是 FP16 动态范围溢出而非结构性 NaN。
- 修复：`AnatomyGatedSpatialAttention._aggregate_3x3` 与 `_anatomy_grad_features` 在 FP32 计算；训练 `amp_dtype` 默认 bf16（frame 上下文可配为 fp16 复现）。

### 2.3 P0-1 盲估 vs 独立标定（11 影片 × 1×/6×）

- 全部 22 个条件盲估均成功（fallback=0/22），无静默回退。
- 盲估/标定 α 比值：min=0.128, median=0.641, max=1.317。盲估总体低估标定值，报告分表列出两者，不用已知参数冒充盲估。
- 例 00.08 6×：盲估 α=0.297 vs 标定 α=0.500（scale=3058.95）；1×：0.249 vs 0.372。

## 3. 单元测试与验收

- 新增 5 个测试文件，**37 项全部通过**：`test_r4_01_input_independence.py`（P0-1 未观测扰动不变性 static/psis × 1×/6×、三路径分离与回退计数、P1-2 PG-DC 暗区正方差、trainer 计数与 NaN 早停、bf16 amp_dtype）、`test_r4_01_blocks_amp.py`（FP32 聚合等价与 FP16 安全、解析期望蒙卡核对、暗区后验与梯度）、`test_r4_01_peak_amplitude.py`（P0-4 7 项）、`test_r4_01_structural_picp_gauss.py`（P0-2/P0-3 13 项）、`test_r4_01_roi_physical.py`（P1-1/P1-3 3 项）。
- 全套共收集 137 项（既有 100 项 + 新增 R4-01 37 项），全部通过（`test_trainer_sync.py` 3/3 单独验证通过）。
- 验收断言：未观测像素扰动（static/psis、1×/6×）下 `norm_stats`、噪声参数与固定权重 FP32 输出严格不变；PICP 分层精确加权还原；高斯输出与测试参考无关；峰幅恒等双峰=0 且 F1 不变；PG-DC 暗区不再方差清零；trainer 有效更新计数与早停生效。

## 4. 保留的诚实负结果与边界

- 旧 PG-DC / No-DC 权重是在 bug 下训练的产物，修复代码不“洗白”旧权重（旧 PG 暗区仍有 1.8% 毒化尾部），须在 R4-05 重训后验证；旧结果继续保留并标注历史探索。
- 盲估 α 系统低于已知仪器标定值（中位比 ~0.64），1×/6× 误差会引入 PG-DC 融合权重偏差，R4-02 必须分表报告盲估与标定两路径。
- 原 best.pt 早选（update 400/800）的历史偏差仍存在，R4-02 将以固定权重复评并单列诊断。
