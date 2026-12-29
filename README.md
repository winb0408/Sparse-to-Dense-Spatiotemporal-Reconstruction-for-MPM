# SPUR-MPM

**S**elf-supervised **P**hysics-guided **U**ncertainty-aware **R**econstruction for **M**ulti**P**hoton **M**icroscopy.

从稀疏采集的 3P 血管体数据重建稠密体数据，并把「采样几何」「物理可恢复性」「不确定性」
三件事分清楚：哪些是测量、哪些是插值、哪些只是先验。

> **当前状态（2026-12-29）**：v2 位于 `spur_mpm/v2/`（分支 `spur-mpm-v2`），旧版 v1 `PUR-MPM` 冻结在 `3d82545` 只读零改动。
> Phase 0/1/3 与 Phase 2 Wave 1 已完结；**R4 可靠性整改与分层升级（R4-01…R4-07）全部完成并归档**于
> [`reports/v2/r4_20261223/`](reports/v2/r4_20261223/)（最终报告 [r4_final_report.md](reports/v2/r4_20261223/r4_final_report.md)、逐单位表 [r4_main_table1_per_unit.csv](reports/v2/r4_20261223/r4_main_table1_per_unit.csv)、SHA-256 清单 [r4_final_manifest.json](reports/v2/r4_20261223/r4_final_manifest.json)、跨光子专题 [r4_05_cross_photon.md](reports/v2/r4_20261223/r4_05_cross_photon.md)）。
>
> **R5 神经元功能保真与预训练配对验证（2026-12-25 立项，全部完成，双独立终审必改项已回填）**：Q0 16 项修复、P0 相位门控、T0/T1/T2 配对训练、六条件主格 + P1/Legacy/全部 last 断点（11 份 eval 零 pending）、M1、U1、S2 1×/6×、P2、`timing.json`（10 项全完结）、主表汇总与 5 张论文主图全部落盘；主终点统一冻结 `test_at_z3`（`n_ref=27,400`）。核心入口：
> - **R5 主表与 5 张主图**：[summary.md](reports/v2/r5_20261225/summary.md)（6 条件 Event F1、逐片配对差、5 片/4 外片/4 室等权/3 外室等权/最差片；§0 主终点口径、§1.1 逐文件 SHA256、§1.2 FP16/BF16 + tile 协议披露）｜ [figures/](reports/v2/r5_20261225/figures/)
> - **状态总览（R1–R5 完整历史）**：[docs/STATUS.zh-CN.md](docs/STATUS.zh-CN.md)
> - **全景审阅手册（含 R5 专章与 5 张主图）**：[reports/v2/review_dossier/index.html](reports/v2/review_dossier/index.html) ｜ [GitHub 阅读版](reports/v2/review_dossier/README.zh-CN.md)
> - **完整复现命令**：[reports/v2/r5_20261225/commands.sh](reports/v2/r5_20261225/commands.sh) ｜ 设计：[docs/v2_plan/R5_20261225/README.md](docs/v2_plan/R5_20261225/README.md)、[EXECUTION.md](docs/v2_plan/R5_20261225/EXECUTION.md)
>
> **R5 核心结论与诚实边界**：`ky=2 · 6×` 事件 F1 最高臂为配对 `T2` **0.4234**（超最佳解析 `I0_gauss_psis 0.3915` **`+0.0319`**、超 `T1 +0.0226`，但 `T2` 误报 `3.533 > T1 2.997`，不写“全面第一”），并把 `T1` 6× 欠覆盖的 `PICP@90%`（`0.723–0.756`）救回 `0.918–0.936`（`ky=4` 同为 `0.9357`，但靠区间展宽换得，`03.00 1×` 参考峰覆盖仅 `0.0584`，不宣称跨域已校准）；`ky=4 · 6×` 下修补后的轻量专用 3D 模型 `T0`（`0.3676`）仍领先 `T2`（`0.3511`）；原生 1× 下 `ky=2` 最高为 `I0_gauss_psis 0.6606 > I0_psis_st 0.6586`，`ky=4` PSIS 最高 `I0_psis_st 0.5367`（含静态 `T2_static 0.5452` 更高），`ky=8` 为 `I0_psis_st 0.4595`；`ky=8 · 1×` 是 `T2` 失效边界（`0.3878 < T1 0.4148 < I0_psis_st 0.4595`）。`P1` 显示 1× 大胞体下 `T2` Static（`0.5452`）5/5 胜 PSIS（`0.5113`）但 PSIS 波形 `r` 更高且 4/5 片误报更低；6× 两者 F1 描述性接近（`0.3511 vs 0.3503`）而 PSIS `r` 更高（`+0.0294`），不宣称等效或已证实抖动假说。离线 `timing.json`（512 帧 × 512²，`repeats=5`，`tile_xy=128`）神经模型仅 `2.67–5.54 fps`（`T0 4.56 / T2 4.04 / UNet3D 1.22 / T1 1.07 GiB`），**未达 Neurofinder 6.75–8 Hz 实时**。结论严格限定为既往已查看的 Neurofinder S1 5 片 4 室、已知专家 ROI、回顾性删行与模拟低光条件下的工况分界与可信度审计；`T1/T2` 归因整套方法差异，不支持单独预训练增益、普适 PSIS 最优、无人值守胞体恢复、逐事件概率校准、真实动作电位恢复或实机三光子实时加速。
>
> **R6 物理域根治、稳健时间 LOO 锚定、25% 等扫描行预算与功能保真闭环（2026-12-28–30，双独立盲审终签 PASS，0 项 P0 阻断）**：Stage 1 Q1/Q2/P/A、Stage 2 T1R/T2R 配对重训与 **15/15 份 eval 零 pending** + `timing.json`、Stage 3 TYX-S/M/U、P 神经接入、主表（`metrics_per_movie.csv` 245 行、`sampling_pairs.csv` 40 行）与 **4 主图 + 2 补充图**全部落盘；全量单测 **361 passed, 0 failed, 0 xfailed**、`run_phase0_check` **4/4 PASS**、`SHA256SUMS.txt` 90 项通过。R6 修补了 R5 的 `border_p1` 负暗底（`03.00 6×` `-8098.03 → 0.0`）、`v1_r5` 退化锚定（`v2_r6_temporal_loo` 93 项门控：90 PASS + 3 旧公式预期 FAIL）与 `T2_static` 中心帧泄露，并统一 `raw_roi0` 物理域。核心入口：
> - **R6 主表与 4 主图 + 2 补充图**：[summary.md](reports/v2/r6_20261228/summary.md)（245 行指标、6 条件 Event F1、配对差、FROC/分层/桥接对照）｜ [figures/](reports/v2/r6_20261228/figures/)（`fig1_problem_and_mechanism`、`fig2_equal_line_budget`、`fig3_calcium_fidelity_and_soma`、`fig4_operating_envelope_and_bounds`、`supp_fig1_q1_q2_diagnostics`、`supp_fig2_fusion_uncertainty_timing`）
> - **R6 阶段报告**：[q1_audit.md](reports/v2/r6_20261228/q1_audit.md)、[q2_anchor.md](reports/v2/r6_20261228/q2_anchor.md)、[p_budget.md](reports/v2/r6_20261228/p_budget.md)、[downstream_s_m_u.md](reports/v2/r6_20261228/downstream_s_m_u.md)、[three_photon_readiness.md](reports/v2/r6_20261228/three_photon_readiness.md)、[review.md](reports/v2/r6_20261228/review.md)、[timing.json](reports/v2/r6_20261228/timing.json)
> - **R6 复现命令**：[reports/v2/r6_20261228/commands.sh](reports/v2/r6_20261228/commands.sh)
>
> **R6 核心指标速览与诚实边界**：六工况（`ky ∈ {2,4,8} × {1×,6×}`，5 片/4 室等权 Event F1）中 **`T2R − T1R` 6/6 全工况为正**；`ky=2 · 6×` `T2R 0.4251` 全场第一（`T0 0.4006`、最佳解析 `I0_gauss_psis 0.3916`）；`ky=4 · 6×` `T0 0.3691 ≈ T2R 0.3635` 且均胜 PSIS 解析最优 `0.3402`（含 Static 解析时为 `I0_gauss_static 0.3441`）（`T2R best@1600 0.3635 > last@4000 0.3447`，`+0.0188`）；`ky=8 · 6×` `T0 0.2911 ≈ T2R 0.2874`，误报较解析 `I0_psis_st/I0_linear` 降低 3–5×。P 25% 等行预算同窗 `[3,1597)` 同冻结目录 SHA 主对照 `tier4_dev_per_arm_per_snr` (linear)：解析 1× `P-A 0.4776 / P-B 0.4878 / P-C 0.5281`、6× `0.3106 / 0.3341 / 0.3316`；神经同窗 1× `T0 0.5176 / T1R 0.4695 / T2R 0.5216 / UNet3D 0.4777`、6× `0.3686 / 0.3331 / 0.3630 / 0.2672`（与全窗 1600 帧 JSON 交叉对照 `max|ΔF1| = 0.0077`）。三层配对差（vs `tier4`，1× / 6×）：采样 `P-B−P-A +0.0102 / +0.0234`、`P-C−P-A +0.0504 / +0.0209`；同输入神经 `T2R−T1R +0.0521 (5/5) / +0.0299`、`T2R−P-C −0.0065 / +0.0314`、`T0−P-C −0.0105 / +0.0370`；系统 `T2R−P-A +0.0439 / +0.0524`、`T2R−P-B +0.0338 / +0.0289`；并列披露 `tier3_dev_joint_pooled (0.8, 0.15)` 敏感性（`1× T2R−P-C` 翻转为 `+0.0673`、`1× T2R−P-B` 保持 `+0.0370`）、`UNet3D 6×` FROC 锚点 `NA (3/5 reached)`、帧切换 `399 / 799 / 1599`。TYX-S（5 测试片 6×均值）`T2R = 0.9922 / 0.6818 / 0.4132 / 0.1196`，`T0 = 0.7281 / 0.4971 / 0.3239 / 0.1393`；4 外片 6×均值为 `T2R = 1.0680 / 0.6421 / 0.4324 / 0.1240`，`T0 = 0.8200 / 0.4461 / 0.3671 / 0.1389`；单向串扰最差片为 `T2R 6× 01.01 = 0.2387`、`T0 6× 01.01 = 0.2442`。M 拼接前 `soft PG-DC` 相对 `hard` 压低误报 56–59% 且提 F1；U 真 `raw_roi0`（`00.08 calib [1700,3336)` 重拟合 `q90`）5 片均值 90% 覆盖 1× / 6×：`T0 0.8963 / 0.8707`、`T1R 0.8640 / 0.8163`、`T2R 0.9159 / 0.8839`（6× 最贴名义 90%）、`UNet3D 0.8273 / 0.6519`（6× 较旧域 `legacy 0.8249` 骤降 `-0.1730`，彻底暴露低覆盖），但事件级 FP AUROC 仅 `0.459–0.588` 接近随机。A 三光子接口（仍限定 `NO_VALIDATED_3P` 烟测）：`observed_lines = 512 / 2048 (25%)`、`observed_pixels = 32,768 / 131,072`，归一化后 `i0` + `blind_obs` 预处理，`T0 mu_adu_max = 763.98` / `T1R mu_adu_max = 492.81` 正常量级烟测通过。**诚实边界**：1× 已知专家 ROI 下解析插值仍强（`ky=4 1× I0_psis_st 0.5367 > T2R 0.5223`）；6× 全参考 ADU 峰收缩 `-70.8% / -74.6%`；修补 `static` 中心帧泄露后 `T2R PSIS vs Static` 几乎打平（`-0.0027 / -0.0036`）；`03.00` 最难外室 `T2R` 仅 `0.2253`；`T3` 按预注册门控 0 次不加训；无实测 3P 数据，不画空白三光子主图（全部字段「待采集」）；`timing.json` 神经臂 `T0 3.21 / T1R 3.06 / T2R 2.60 fps`（`UNet3D 6.78 fps`），**未达 6.75–8 Hz 实时**；`P-C` 承担 4× 帧切换开销、`P-A/P-B` 无神经重训模型，P 为行预算回放而非实机加速。
>
> **R4 最终要点（正结果与诚实边界并列）**：
> 1. **结构采样因果（R4-03，MiniVess fold-0，n=14）**：同 25% 预算下行/层分配（`static ky=4,kz=1` − `static ky=2,kz=2`）带来 clDice **+0.0361**（11/14）、Missing PSNR **+0.638 dB**；逐层覆盖后相位轮换（`staggered_yz` − `static ky=4,kz=1`）仅 +0.0021（7/14），**不主张显著**。
> 2. **结构窗口注意力（R4-04）**：诚实负结果——`AD_winattn` 相对旧 AD 的 clDice +0.0001、PSNR −0.051 dB，双门槛 FAIL，止损不补第二种子。
> 3. **跨倍率单权重钙重建（R4-05，`r4_05_mixed_ad_recon_pg_dc`，best.pt u=800，blind_obs）**：6× Event F1 **0.3640**（高于 `lp6x PG-DC` 0.3556、`I0_psis_st` 0.3310、`I0_gauss_psis` 0.3400，配对 4/5 与 4/5 胜），nRMSE 0.9229 / Peak err 0.5292 远优于插值（1.77–2.20 / 2.10–3.39）；1× Event F1 **0.5113** 仍略低于 `I0_psis_st` 0.5366（−0.0253，0/5 胜），**不宣称击败插值**；`last.pt` 1× 0.5215 / 6× 0.3596，`calibrated_metadata` 1× 0.4939 / 6× 0.3609。
> 4. **零训练自动胞体检测（R4-06a）**：`04.00` 上 AD s0 匹配 **53/235** 专家胞体（检出 501），三种插值 0 检出/0 匹配（`I0_static` 5 检出 0 匹配）；但 5 片均值端到端 Auto-ROI Event F1 最高仅 0.022（Dense 上限 0.095），`01.00`/`03.00` 全方法域漂移严重。
> 5. **R4-06b DIADEM 未完成（下载限速阻塞 + 无配准协议，声明显式收窄）；R4-07 DeepR-SXYZ 第 4 档阻塞（仅相关工作与适用表，不填数值）**。
> 6. **Phase 2 Wave 2（$k_y\in\{2,8\}$ + LOLO）仍待复审批准，尚未启动**（R5 已承接 $k_y\in\{2,8\}$ 扩展与功能保真配对验证；R4 归档保留为历史基线）。
>
> 全量单测：R4 阶段 **149 passed**；R5 Q0 后 **239 passed, 0 failed, 0 xfailed**；R6 终版最新实测 **361 passed, 0 failed, 0 xfailed**，`python3 -m spur_mpm.v2.scripts.run_phase0_check` **4/4 PASS**（全绿）。
>
> 以下为 v1 代码底座（`spur_mpm/`）的原始说明，保留作历史参考；v2 用法见 `spur_mpm/v2/` 与 `docs/STATUS.zh-CN.md`。

---

## 三条不可协商的纪律

1. **轴纪律**：体数据一律 `ZYX`，`Z` 永远是物理深度，**不是时间**。
   任何 `TYX`（钙成像时间序列）不得进入 3-D 加载路径 —— `VolumeGeometry.validate()` 见到 `T` 轴直接抛
   `GeometryError`。钙成像只在 Phase 6 出现。
2. **泄漏纪律**：自监督的 holdout 必须**先拆分、后建先验**。
   网络输入全部由 `build_model_inputs(y_in, M_in, …)` 生成，函数内部强制 `y_in = y * M_in`；
   holdout 目标是**真实含噪测量**，不是稠密参考，也不是零。`tests/test_ssl_leakage.py` 用
   「扰动 `y_hold` → 五个输入字段逐位不变」来钉死这一点。
3. **划分纪律**：按动物/独立组划分（leave-one-mouse-out 或 holdout），少于 3 组直接拒绝；
   patch 级随机划分不是替代方案。标定常数只在**训练组**上拟合。

## 目录结构

```
spur_mpm/
  physics/      正演与采样：psf（默认恒等）、sampling（y/z/yz/xy 晶格）、acquisition、wiener
  data/         geometry（轴/体素/审计字段）、manifest、normalize（标定）、split（分组划分）、
                observation（唯一输入构造入口）、datasets（patch / 逐平面窗口）
  models/       swin_unet_2d + attention、prior_fusion（先验注入）、uncertainty（C_s/U_geo/U_phys）、registry（实验臂）
  losses/       重建损失、数据一致性
  ssl/          holdout（M_in / M_hold 拆分）、mms（掩码测量自监督）、leakage（断言）
  metrics/      image_metrics、vessel（Dice / clDice）、statistics（分组 bootstrap）
  common/       config（严格点号覆盖）、provenance、runlog（运行目录契约）、seeding、tensors
  scripts/      make_synthetic、audit_data、make_split、prepare_data
  configs/      base.yaml、data/（数据集 spec）、experiments/（E001–E003 实验臂）
  tests/        68 项单元测试，含泄漏决定性测试与端到端竖切
  train.py      训练入口        evaluate.py  评估入口        inference.py  整卷推理
```

## 快速开始（无需真实数据）

```bash
pip install -r requirements.txt

# 1) 合成一个可审计的小数据集（全程标注 synthetic，不作证据）
python -m spur_mpm.scripts.make_synthetic --out data_local/synthetic \
    --spec spur_mpm/configs/data/synthetic_smoke.yaml --mice 3 --fovs 2 --depth 12 --height 96 --width 96

# 2) 审计 → 分组划分 → 缓存与标定
python -m spur_mpm.scripts.audit_data --spec spur_mpm/configs/data/synthetic_smoke.yaml --out runs/smoke/audit
python -m spur_mpm.scripts.make_split --manifest runs/smoke/audit/manifest.json --out runs/smoke/audit/split.json
python -m spur_mpm.scripts.prepare_data --manifest runs/smoke/audit/manifest.json \
    --split runs/smoke/audit/split.json --cache data_local/cache --index data_local/cache/index.json

# 3) 训练一个臂（SS1 = 自监督，只看 holdout loss 选模）
python -m spur_mpm.train --config spur_mpm/configs/experiments/E003_selfsup_y_k2.yaml --arm SS1 --fold 2 \
    --set data.index=data_local/cache/index.json --set data.split=runs/smoke/audit/split.json \
    --set data.patch_hw='[64,64]' --set train.steps=20 --set train.num_workers=0

# 4) 评估 / 整卷推理
python -m spur_mpm.evaluate --arm A1 --fold 2 --split val \
    --set data.index=data_local/cache/index.json --set data.split=runs/smoke/audit/split.json
python -m spur_mpm.inference --arm SS1 --ckpt runs/smoke/<run>/best.pt --sample SYN_M2_FOV1 --out runs/smoke/infer \
    --set data.index=data_local/cache/index.json --set data.split=runs/smoke/audit/split.json
```

`--set a.b=c` 是严格点号覆盖：键不存在会报错，不会静默新建配置项。
每个 run 目录必须能通过 `RunDir.validate()`（`config.yaml` / `provenance.json` / `log.csv` / `metrics.jsonl` / `best.pt`）。

## 真实数据（Dryad 3PM，已接入）

数据：`/ssd1/wjb/Data/Dryad_3PM`（DOI 10.5061/dryad.wh70rxx2j），规格文件
`spur_mpm/configs/data/dryad_3p_vessels.yaml`（glob / regex / 逐文件元数据 / z-step 决策均已与真实目录对齐）。
29 个 TIFF → 10 个可用血管卷（3 只鼠、2 个 session、最多 2 个 FOV），19 个显式排除，3 组像素级重复。

```bash
# 1) 审计（必须 0 unresolved issue 才能继续）
python -m spur_mpm.scripts.audit_data \
    --spec spur_mpm/configs/data/dryad_3p_vessels.yaml \
    --out spur_mpm/experiments/E000_data_audit

# 2) 留一鼠三折划分（验证集 = 剩余动物中一个完整 FOV，含两个 session）
python -m spur_mpm.scripts.make_split \
    --manifest spur_mpm/experiments/E000_data_audit/manifest.json \
    --group mouse_id --inner fov_id --mode lomo \
    --out spur_mpm/experiments/E000_data_audit/split.json

# 3) 载入缓存 + 逐折标定（标定只在训练动物上拟合）
python -m spur_mpm.scripts.prepare_data \
    --manifest spur_mpm/experiments/E000_data_audit/manifest.json \
    --cache data_local/dryad_cache --index data_local/dryad_cache/index.json \
    --split spur_mpm/experiments/E000_data_audit/split.json

# 4) 训练 / 评估（一折一 GPU）
python -m spur_mpm.train --config spur_mpm/configs/experiments/E002_supervised_y_k2.yaml \
    --arm S1 --fold 0 --set data.index=data_local/dryad_cache/index.json \
    --set data.split=spur_mpm/experiments/E000_data_audit/split.json \
    --set data.patch_hw='[256,256]'

# 5) 汇总（论文里的数字只能来自这里）
python -m spur_mpm.scripts.collect_results --pattern 'runs/E00*_*' \
    --index data_local/dryad_cache/index.json --out spur_mpm/experiments/summary.md
```

### 六条泄漏轴（不是口头约定，是代码断言）

| 轴 | 断言位置 |
|---|---|
| 动物 | `split.py::assert_no_leakage`（留一鼠，测试动物不得出现在 train/val） |
| session | `inner_key=(mouse, fov)`，同一 FOV 的两个 session 永远同侧 |
| FOV | `(mouse, fov)` 无条件不跨 train∩val |
| 通道 | 斑块通道全排除（与血管同一次扫描，跨通道泄漏组织身份） |
| 重复文件 | `manifest.py::content_fingerprint`（像素级，不用文件哈希） |
| 时间轴 | `geometry.py::VolumeGeometry.validate` 见 T 轴即 `GeometryError` |

**标定必须逐折**：`VolumeCache.load(fold=f)` 选该 fold 的 `calibration_fold{f}.json`；
单折标定会让别的折的测试动物用自己的统计量归一化。

## 实验臂

| 臂 | 含义 | 选模指标 |
|---|---|---|
| A0 / A1 | 双线性插值 / FillFirst-Wiener 基线（不训练） | — |
| S0 / S1 / S2 | 有监督（可用稠密参考），定义天花板 | 稠密参考验证集 PSNR |
| SS0 / SS1 / SS2 | MMS 自监督 | **仅 holdout 测量损失** |
| SS2g / S1g | 门控融合变体 | 同上，与 S2/SS2 同预算 |

自监督臂在**冻结权重之后**才允许看稠密参考；评估脚本与训练脚本的选模口径不同，这一点写在
`train.py::validate` 里并由 run 目录的 `select_metric` 字段留痕。SS 臂训练期间连稠密 PSNR 都不计算，
只写 `holdout_loss`——数字一旦出现在日志里，总有一天会被人拿来挑 checkpoint。

### 评估口径（`eval.input_support`）

| 取值 | 含义 | 落盘位置 |
|---|---|---|
| `full`（默认） | 所有臂都拿到完整的 `M_acq`（测量比例 0.5）。SS 臂训练时只见到一半，评估时给全部：这是部署口径，也是与有监督臂**同输入预算**的唯一公平比较 | `runs/` |
| `holdout` | 保留训练时的扣留（SS 臂输入 0.25），是唯一存在 `E_hold` 的口径 | `runs_holdout/` |

两个口径**绝不混在同一张表**里，每个 `summary.json` 都记录了自己用的是哪一个。

## 记录约定

每次实验在 `Project log/Project_log.md` 追加一条（日期 / 目的 / 改动 / 配置 / 结果 / 结论 / 后续动作），
编号沿用 `SPUR-E###`。「结论」只写数据支持得住的话；失败与不符预期的结果同样要写。
