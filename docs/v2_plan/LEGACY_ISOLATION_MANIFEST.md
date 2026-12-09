# SPUR-MPM 旧版（v1）产物隔离与清理清单

> **生成日期**：2026-12-01  
> **隔离原则**：旧版 v1（`PUR-MPM` 主线，`E000–E027`）全部结论性结果、有效负结果、可复现权重（`best.pt`）、汇总表与论文主图均**完整只读保留**；新版 v2 的代码、配置、数据、训练输出、报告与图表全部进入独立 `v2` 命名空间，物理上零混用。

---

## 一、v1（旧版只读）与 v2（新版工作区）目录边界

| 类别 | v1 旧版只读目录（禁止 v2 写入） | v2 新版独立工作区 |
|---|---|---|
| Git 分支 | `PUR-MPM`（冻结在 `3d82545`，只读保留） | `spur-mpm-v2`（独立分支推进） |
| 项目方案与文档 | `Project log/plan.md`、`docs/PHASE1_*`、`docs/STRUCTURE_PAPER_V1_*`、`docs/RESULTS.md` | `docs/v2_plan/` |
| 核心代码 | `spur_mpm/{physics,models,data,metrics,scripts}/`（保留可复现，零改动） | `spur_mpm/v2/`（AST 验证零引用 v1 模块） |
| 实验配置 | `spur_mpm/configs/experiments/` | `spur_mpm/configs/v2/` |
| 训练与测试产物 | `runs/`、`archive/selfsup_v1/` | `runs_v2/` → `/ssd2/wjb/SPUR_MPM_v2_ssd2/phase2_runs`（Phase 2 NVMe 训练权重与日志；已加入 `.gitignore`） |
| 预处理缓存与划分 | `data_local/`（v1 Dryad 3PM 稀疏缓存与掩膜） | `cache_v2/` → `/data2/wjb/SPUR_MPM_v2_workspace/cache_v2/`；`cache_v2/neurofinder_npy` → `/ssd2/wjb/SPUR_MPM_v2_ssd2/neurofinder_npy`（11 包 uint16 缓存、噪声统计与盲选 ROI；已加入 `.gitignore`） |
| 报告与缓存 | `reports/paper_structure_v1/`、`tables/paper_structure_v1/` | `reports/v2/` |
| 论文图表 | `figures/paper_structure_v1/`、`spur_mpm/figures/` | `figures/v2/` |
| 数据目录 | `data_local/` | `data_v2/` → `/data2/wjb/SPUR_MPM_v2_data/`（97 GB 空闲盘，已加入 `.gitignore`） |
| 运行期隔离守卫 | — | `spur_mpm/v2/isolation.py`（拒绝向 v1 路径写入、禁用 GPU 2、拒绝静默 CPU 回退、检查磁盘余量） |

---

## 二、保留的 v1 结论性与支撑性产物（100% 未改动）

以下目录及全部 git 跟踪文件均完整保留，用于历史对照、负结果引用与可复现审计：

- `runs/E021_ladder/`（4.3 GB）：Phase 1 主监督消融阶梯与负结果证据；
- `runs/E023_phase1/`（34 MB）：数据审计、掩膜核验与结构重打分；
- `runs/E024_dual_prior/`（1.2 GB）：PR #2 双先验对照实验（恒等 PSF 无收益证据）；
- `runs/E025_adaptive_dual_prior/`（2.3 GB）：PR #3 Y-only 负对照；
- `runs/E026_psras_condition/`（5.3 GB）：PR #3 历史条件复核（real + matched_synthetic）；
- `runs/E027_literature_psf/`（301 MB）：实测微球 PSF 4 臂完整终审记录（`wiener_phys/ctrl`、`iterdc_phys/ctrl` 及预检 JSON）；
- `runs/E001_*`、`runs/E002_*`、`runs/E009_*`、`runs/smoke/audit/`：历史基线、B4 复核权重与 E000 数据审计；
- `runs/PR3_queue_20261116_1356.log`、`runs/VESSEL_AB_queue_20261119_2029.log`、`runs/E027_QUEUE_20261201_1724.log`：成功完成队列日志；
- `archive/selfsup_v1/`（除 6 个临时绘图 `.npz` 外全部保留）：v1 自监督证伪完整记录与权重；
- `figures/paper_structure_v1/*.{png,pdf}`、`tables/paper_structure_v1/`、`data_local/`：全部保留。

---

## 三、本次已清理的无效/垃圾过程文件（共 31 项，释放 3.601 GB）

所有删除项均经程序验证为 **100% 未被 git 跟踪（untracked）**，不涉及任何结论性报告、指标 JSON、有效模型权重或原始数据：

| 类别 | 已清理路径 | 释放空间 | 清理依据 |
|---|---|---|---|
| 临时冒烟运行 | `runs/_smoke_pr3/` | 31.49 MB | PR #3 随机权重冒烟测试残留，无任何结论引用 |
| 随机试训权重 | `runs/pilot_S1_fold0/{best,last}.pt`、`runs/smoke/smoke_SS1/{best,last}.pt` | 41.48 MB | 随机初始化试训/冒烟权重（同目录 git 跟踪日志及 `runs/smoke/audit/` 均完整保留） |
| 无效崩溃运行 | `runs/_invalid/`（`20261114_cpu_fallback`、`20261119_vessel_gate_noop`） | 0.50 MB | 0 字节崩溃记录与无效门控 bug 产物（问题已在 `Project_log.md` 记录） |
| 失败/空跑队列日志 | `runs/PR3_queue_20261113_{2259,2311,2312}.log`、`PR3_queue_20261114_0023.log`、`VESSEL_AB_queue_20261118_2312.log`、`E027_QUEUE_20261125_{2101,2102}.log`、`E027_QUEUE_20261201_1719.log` | < 0.01 MB | 1–2 行中止日志或 rc=1 失败日志（已保留 3 份成功完结日志） |
| 可再生 ROI 缓存 | `reports/paper_structure_v1/rois/` | 2184.07 MB | v1 Fig. 2 绘图前导 `.npy/.npz` 临时缓存（最终 PNG/PDF 图与原始模型权重完好，随时可重建） |
| 未跟踪 SVG 副本 | `figures/paper_structure_v1/*.svg`（4 个） | 8.49 MB | 未跟踪重复矢量副本（同目录 PNG/PDF 均已 git 跟踪保留） |
| 历史绘图 `.npz` 中间包 | `spur_mpm/figures/qualitative/*.npz`（6 个）、`archive/selfsup_v1/figures/*.npz`（6 个） | 1334.62 MB | E002/E012 绘图过程转储数组（对应 `.png`、`.json` 与模型权重均完好保留） |

> **未自动清理但未来可选瘦身项（需你后续确认）**：`runs/E021_ladder` 至 `E026` 目录下还存在 20 个绘图 `.npz`（~2.42 GB）及 88 份重复复制的 `*_ref_mask.tif`（~4.37 GB）。为保持 v1 主实验目录与历史归档哈希 100% 原样，本次未动；如未来 `/ssd1` 紧张可随时按需清理。
