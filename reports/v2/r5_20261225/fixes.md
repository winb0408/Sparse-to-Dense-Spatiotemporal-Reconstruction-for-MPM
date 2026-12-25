# R5/Q0 · 实现错误修复、回归证据与受影响权重界定

**日期**：2026-12-26  
**分支 / 基线**：`spur-mpm-v2` @ `1e8567c`（R4 终审 `a4fcc89`）  
**执行员**：执行-Q0修复（DeepSeek WorkBuddy2API）  
**权威依据**：[review.md](review.md)、[EXECUTION.md](../../docs/v2_plan/R5_20261225/EXECUTION.md)  
**范围**：全部 16 项（原 EXECUTION 7 项 + 双审阅新增 9 项）代码修复、回归单测与 `run_phase0_check` 全绿。未触碰 GPU 2；所有测试/重计算均在 CPU 上以 `taskset -c 0-15,32-47`、`OMP_NUM_THREADS=8` 完成。

---

## 1　修复前反例证据（Y 翻转双掩码清零）

修复前复现脚本为 `/tmp/r5_recon/repro_yflip.py`（结果 `/tmp/r5_recon/repro_yflip_results.json`，80 个确定性反例 + 200 随机增广样本）：

| 指标 | 修复前 | 修复后（本次回归脚本） |
|---|---:|---:|
| 确定性反例总数 | 80 | 24（覆盖 ky∈{2,4,8} × static/psis/custom × 4 翻转） |
| `y_obs` 全零（双掩码清零） | **40 / 80**（全部 `flip_y=True` 的反例） | **0 / 24** |
| `i0` 全零 | **40 / 80** | **0 / 24** |
| `y_obs` 与翻转后预期一致 | **0 / 80** | 24 / 24（逐点 `y_obs` 等于翻转后源值经同 clip obs-only 归一化的值） |
| 随机增广 200 样本 `y_obs` 全零 | **100 / 200（50%）** | 0 / 200（未命中同一清零路径） |
| 未观测像素归一化后非零残留 | 曾存在（夹紧到 `-0.2`） | **0**（`y_obs * (1 - mask) == 0` 逐点成立） |

**根因**：`FuncClipDataset.__getitem__` 先在原始裁剪上生成 `spec` 掩码并清零，再做 Y/X 翻转，最后 `_build_tyx_item` 又按原始 `(t0, y0)` 相位重新生成掩码并清零——翻转后的数据与未翻转的新掩码完全错位；`flip_y=True` 时两组行相位错开，导致 100% 观测像素被第二次清零（`y_obs`/`i0` 全零，`target` 正常），比例恰为 200 样本中 100 个（50%）。

**修复**（`spur_mpm/v2/data/func_dataset.py`）：
1. 同一 `__getitem__` 内先按全局 `(t0, y0)`（`axis0_offset=t0`, `axis1_offset=y0`）生成**唯一一份** `mask_pre`；
2. 将 `mask_pre` 同步翻转（Y/X 与退化稠密片段及 clean target 同变换）；
3. 该单一掩码 `mask` 贯穿退化注入前的像素洁净、obs-only 归一化（`fit_movie_obs_norm(obs_mask=mask)`）、盲估噪声（`estimate_obs_noise_blind(..., mask, st)`）与 `_build_tyx_item` 组装；
4. 归一化后 `np.where(mask, n_clip, 0.0)` 再次清零未观测像素（new Bug G）；
5. 真实稀疏输入 `(y_obs, mask)` 走 `_build_sparse_item`：观测值、掩码、clean 三者同步翻转后再归一化；
6. `_extract_degraded_raw_clip_sanitized` 在 Poisson-Gaussian 采样**前**把未观测像素置为暗底 `b0`，使噪声 RNG 流不随未观测像素改变（保证 R4-01 P0-1 扰动不变性在注入路径也严格成立）；
7. `_build_tyx_item` **始终**输出 `dark_offset_norm` 键（含 0.0），避免 `B>1` 批拼接异常。

---

## 2　真实 Neurofinder batch 抽检表（修复后，CPU）

抽检 4 部真实录像（`cache_v2/neurofinder_npy`，各取前 800 帧、`crop_tyx=(32,128,128)`、`clips_per_epoch=12`、`low_photon_reductions=[1,4,6,10]`、`augment=True`、`black_border=16`）：

| 录像 | 抽检切片形状 | 抽检 clip 数 | 全零异常样本 | 观测像素方差（中位 / 最小） | 掩码覆盖率均值 |
|---|---|---:|---:|---:|---:|
| `neurofinder.02.01` | (800, 512, 512) | 12 | **0** | 0.02915 / 0.02132 | 0.25 |
| `neurofinder.01.00` | (800, 512, 512) | 12 | **0** | 0.03705 / 0.03104 | 0.25 |
| `neurofinder.03.00` | (800, 498, 490) | 12 | **0** | 0.08046 / 0.05129 | 0.25 |
| `neurofinder.00.08` | (800, 512, 512) | 12 | **0** | 0.03093 / 0.02334 | 0.25 |

- 观测方差均为有限正值，`target` 方差正常（目标从未被清零）；
- `03.00` 原高 498 行的裁剪行相位偏移（new Bug D）已通过 `axis1_offset=y0` 传递，裁块掩码与全图掩码切片逐点一致（见 §4 单测）。

---

## 3　16 项修复定位总表

| # | 修复项 | 代码位置 | 要点 |
|---|---|---|---|
| 1 | Y 翻转双掩码清零（P0） | `func_dataset.py` `_build_tyx_item` / `FuncClipDataset.__getitem__` / `_build_sparse_item` / `_extract_degraded_raw_clip_sanitized` | 单次掩码 + 同步翻转 + 归一化后重清零 + 恒出 `dark_offset_norm` |
| 2 | `SamplingSpecV2` 扩展 + 物理距离 | `sampling.py` `SamplingSpecV2` / `generate_mask` / `distance_to_observed` / `_build_dist_map` | 新增 `phase_order` / `cycle_start` / `axis1_offset`；`tag` 纳入 `phase_order` / `phase_y` / `cycle_start`；`axis1_offset` 支持裁块=全图切片；`normalize_by_stride=False` + `fixed_scale_um=10.0` 输出物理 µm 缩放距离 |
| 3 | 多 `ky` 独立分层采样 | `func_dataset.py` `_stratified_schedule` / `FuncClipDataset(ky_choices, pattern_by_ky, dist_map_mode)` / `get_sampling_manifest_summary` | `ky` 与 `pattern` 独立于 `low_photon_reductions` 的每 epoch 排列表；`ky` 比例 3:1:1 与 `ky=4` 内 3:1 `psis:static` 精确复现；未用 `idx % k` 绑定 |
| 4 | `MaskNormalizedBaselineAnchor` 严格 LOO | `models/blocks.py` `MaskNormalizedBaselineAnchor(exclude_center=...)` | `exclude_center=True` 时中心帧两遍均置零、边界改零填充、第二遍用同帧空间邻域参照（权重 1 无邻域）保证严格单遍；单测扰动目标帧 `B_t` 最大误差 `<1e-6`；默认 `False` 忠实 T0/R4-05 |
| 5 | `train.py` 续训与配置 | `train.py` `resume` / `run_v2_training` / `main`；`configs/v2/r5_t0_corrected.yaml` | `resume.pt` 保存/恢复 `micro_steps_executed`/`epoch`/`rng(torch_generator)`；透传 `ky_choices`/`pattern_by_ky`/`dist_map_mode`（**`sampling:` 优先，回退 `data:`**）；`build_v2_loss` 支持 `loss.func_loss_weight` 乘子（T1=0.0 关功能损失、T2=1.0 与 R4-05 权重一致）；`summary.json` 落盘 `sampling_manifest`；`r5_t0_corrected.yaml` 仅改 `experiment`/输出指向 `runs_v2/r5_20261225`，其余与 `r4_05_mixed.yaml` 1:1 |
| 6 | 固定原始 ADU 参考目录 + 最优匹配器 | `metrics/functional.py` `build_raw_adu_reference_catalog` / `match_events_optimal` / `match_events_greedy` / `detect_catalog_events` / `compute_dff_with_floor` / `f0_floor_for` / `evaluate_functional_movie` | raw ADU float64、升序像素求和、不减盲估 `b0`、统一 `min_distance_frames=max(2,round(0.35*fps))` & `tol_frames=max(1,round(0.25*fps))`、`catalog_sha256`；最大基数后最小总时差匹配（`matcher="greedy"` 仅敏感性）；零匹配/空集 precision/recall 为 `None`、F1 `NaN`；每行返回 `tp/fp/fn/n_ref_events/n_pred_events/matched_ref_ids/...`；`compute_dff` 暴露 `floor_override` 与实测 `f0_floor` |
| 7 | `evaluate.py` 融合前输出 | `evaluate.py` `infer_tiled_axis0(return_pre_dc=...)` | 同步平滑拼接 `mu_raw` 与 `var_prior`（可从已导出预测切换 `M1` 的 `none/hard/soft`） |
| 8 | 评估器全面修补 | `eval_neurofinder_phase2.py` | Fix 3：FP 从匹配器精确汇总（`total_extra_events` = 各 ROI `fp` 之和，含 `sum_roi_fp_equals_total` 校验）；Fix 4/8：同精确率只扫预测侧阈值且以冻结 raw-ADU 目录为参考，`target_precision_reached` 记录；**新 Bug A**：Dev `[0,1600)` 与 Calib `[1700,3336)` 严格分离（Dev 用 00.08 自身 `7.0 Hz`，Calib 用于 Split-Conformal 与 ROI 校准）；**新 Bug B**：每臂按自身真实 `spec` 独立建掩码/归一化/噪声/距离图，消除 `ky=4` 硬编码与静态臂混用 PSIS 统计；**新 Bug F**：事件 ±2 帧短窗直接命中支持分层（`by_event_window_support`）；**新 Bug G**：归一化后重清零 + 扩展缓存键（含 `sample_id/frame_start/frame_end/spec_tag/mask_sha/photon_factor/noise_seed/model_ver/norm_ver/code_sha`）+ `--dump-pred-dir` 物理预测导出；**新 Bug 6**：全片仅生成一次 raw-ADU 目录，所有臂与倍率锁定复用，`f0_floor` 与主评分/区间共享，覆盖面输出 all-time/all-ref-peak/max-peak |
| 9 | 统一自动胞体推理入口 | `run_r4_06a_soma_eval.py` | 支持 `--pred-cache-dir` / `--photon-factor` 直接读 `eval_neurofinder_phase2.py --dump-pred-dir` 缓存，或调用同一推理助手；每臂按真实 `spec` 构建输入与 `alpha/read_var/dark_offset`；`soma_match_sensitivity` 新增微米质心距与纯 IoU 敏感性 |
| 10 | `bench_r4_stage_timing.py` 重写 | `bench_r4_stage_timing.py` | 删去相减负 DC 分项；直接测 `total_cold = input_construction + tiled forward` 与 `total_hot = tiled forward`（区分冷/热结构缓存）；`repeats=5` 全部原始值 + 中位/最小/最大/范围/P95；峰值 `allocated` 与 `reserved` 显存；每臂从 checkpoint 读真实 `sampling` 几何（修复硬编码 `staggered` 标签） |
| 11 | 回归单测 | `tests/test_r5_q0_regressions.py`（72 项） | 见 §4、§5 |
| 12 | 全量回归 | `pytest spur_mpm/v2/tests` + `run_phase0_check` | 见 §5 |
| 13 | 交付文档 | 本文件 | 见 §1–§6 |

---

## 4　新增回归单测覆盖（`test_r5_q0_regressions.py`）

- **Y 翻转单掩码逐点正确性**：`pattern ∈ {static, psis, custom}` × `ky ∈ {2,4,8}` × 4 种翻转（36 例）——完整掩码等于预期翻转掩码、观测值逐点等于翻转源经同统计归一化、未观测严格为零、`i0` 与同掩码插值一致、`target` 无零方差；
- **裁块掩码 = 全图切片**：`(t0, y0) ∈ {(0,0),(3,5),(5,7)}` × static/psis × ky∈{2,4,8}，以及 `FuncWindowDataset` 中心裁剪路径；
- **扰动不变性**：`low_photon_reduction=6×` 下扰动未观测像素后 `y_obs/i0/alpha_override` 严格不变（验证 RNG 洁净前置）；
- **`dark_offset_norm` 键恒存在**（含 0.0）；
- **多 `ky` 分层频数与解耦**：`ky_choices=[4,4,4,2,8]`，`pattern_by_ky[4]=[psis,psis,psis,static]`，`low_photon_reductions=[1,4,6,10]` → 精确 `ky` 计数 `{4:12, 2:4, 8:4}`、`ky=4` 内 `psis:static=9:3`、四倍率各 5、联合组合 > 8（证明未绑定）；`physical_um` 距离图在 `ky=8` 的孔宽显著大于 `ky=2`；
- **LOO 扰动不变性**：`MaskNormalizedBaselineAnchor(exclude_center=True)` 对 `t∈{0,3,7,15}` 扰动目标帧观测值后 `B_t` 最大变化 `<1e-6`；默认 `exclude_center=False` 仍保留中心读入（对照）；
- **匹配器**：零匹配但有误报（`tp=0, fp=3, fn=2`）、无真峰（precision/recall `None`、F1 `NaN`）、多峰最优争抢、贪心对比、各计数守恒、多 ROI 各细胞计数之和等于全片；
- **固定参考目录 SHA256 稳定性**；共享 `f0_floor` 一致性；
- **Dev/Calib 分离与真实 Neurofinder 抽检**：`[0,1600)` vs `[1700,3336)` 不重叠；真实 00.08 批 12 样本 0 异常全零、观测方差 > 1e-4；
- **`fit_movie_obs_norm` 步长互质**：1600 帧 `max_frames=128` 采到全部 4 种相位（旧步长 12 只采相位 0）；
- **`infer_tiled_axis0(return_pre_dc=True)`** 输出 `mu_raw/var_prior` 且有限；
- **trainer 采样清单**：`ky_choices/pattern_by_ky/dist_map_mode` 透传与 manifest 摘要。

---

## 5　回归命令与通过计数

```bash
# 指令一：全部 v2 单测（含新增 72 项回归）
taskset -c 0-15,32-47 env OMP_NUM_THREADS=8 python3 -m pytest spur_mpm/v2/tests -q
# → 213 passed（原 v2 单测 141 项 + 本执行员新增 72 项回归，全部通过）

# 指令二：Gate 0 全量检查（含 legacy archive safety）
python3 -m spur_mpm.v2.scripts.run_phase0_check
# → 230 passed（212 v2 + 18 archive）；import isolation PASS；storage/symlink PASS；GPU 安全清单 PASS
```

> 说明：`pytest spur_mpm/v2/tests` 收集并全部通过 213 项（原 v2 单测 141 项 + 本次新增 `test_r5_q0_regressions.py` 72 项）；`run_phase0_check` 额外跑 `spur_mpm/tests/test_archive_safety.py` 18 项，合计 231 passed（并行执行员补入测试后终跑 234 passed，均全绿）。并行执行员在共享工作树中添加了 `test_r5_pretrained_models.py` 与 `models/pretrained_backbones.py`、`r5_func_pretrained.py`（非本执行员所有文件，本执行员未修改）。
