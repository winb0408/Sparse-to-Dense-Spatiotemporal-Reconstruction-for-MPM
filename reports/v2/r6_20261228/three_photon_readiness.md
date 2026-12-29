# R6 A｜真实三光子应用接口（精简交付，实测待采集）

**状态声明**：本轮**未采集任何三光子数据**。全部三光子实测字段标「待采集」，**不预留空白 Fig. 6**，不宣称高速活体三光子功能成像或真实放电恢复。已交付可运行的元数据校验 + TIFF/NPY 读取 + 行预算掩码回放 + 冻结权重 CPU 推理 CLI，并以明确标注的 2P 替代小切片跑通端到端烟雾测试（标签 `PROXY_2P_SMOKE_NOT_3P_DATA` / `PROXY_SMOKE`）。

参考协议：[`three_photon_protocol.md`](../r5_20261225/three_photon_protocol.md) · 32 字段表：[`three_photon_fields.csv`](../r5_20261225/three_photon_fields.csv) · CLI：[`run_r6_three_photon_replay.py`](../../../spur_mpm/v2/scripts/run_r6_three_photon_replay.py)

---

## 1　CLI 与复现命令（CPU-only）

```bash
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
python -m spur_mpm.v2.scripts.run_r6_three_photon_replay \
  --validate-metadata reports/v2/r5_20261225/three_photon_fields.csv \
  --proxy-smoke \
  --ky 4 --pattern psis \
  --checkpoint runs_v2/r5_20261225/r5_t0_corrected_ad_recon_pg_dc__s0/best.pt \
  --out-dir reports/v2/r6_20261228/three_photon_smoke
```

参数契约：
- `--validate-metadata <csv|json>`：逐列核对 32 字段（`n_expected_fields=32`），检查占位符 `待采集/NA/空`、数值字段可解析性、采集状态与备注中的示例标记，并输出 H1–H7 硬件核查逐项状态；只有 `采集状态` 非占位且全部必填字段已填时才判 `VALIDATED_3P`。
- `--input <tif|npy>`：读取 `(T,H,W)` 录像；`--ky {2,4}`、`--pattern {psis,static}` 生成真实观测掩码与距离图；obs-only 鲁棒归一化（只用观测像素与边框）；冻结权重 CPU 推理（无微调、无梯度）。
- `--checkpoint <pt>`：默认真实冻结 `r5_t0_corrected_ad_recon_pg_dc__s0/best.pt`（SHA256 `ef6a8bcf…7b3e`）。
- `--data-provenance {PROXY_SMOKE,VALIDATED_3P}`：默认强制 `PROXY_SMOKE`；若未经 32 字段校验就显式传 `VALIDATED_3P`，CLI 直接拒绝执行。
- `--out-dir <dir>`：输出 `pred_mu_adu.npy`、`pred_std_adu.npy`、`obs_mask.npy`、`replay_summary.json`；配合 `--validate-metadata` 另输出 `metadata_validation.json`。

---

## 2　端到端替代烟雾实测（非真实三光子）

| 项目 | 实测值 |
|---|---|
| 数据标签 | `PROXY_2P_SMOKE_NOT_3P_DATA`；`data_provenance=PROXY_SMOKE` |
| 替代来源 | `neurofinder.00.08` 的 `[0:32, 0:64, 0:64]` 2P 切片；切片 SHA256 `37f9aa8c…0f4c` |
| 临时文件 | 写入 `TemporaryDirectory` 的 `proxy_2p_slice.npy`，退出上下文即清理（`proxy_temp_cleaned=true`） |
| 元数据校验 | 32/32 列匹配，1 行示例记录被拒，`n_accepted_real_3p=0`，`verdict=NO_VALIDATED_3P` |
| 掩码与回放 | `ky=4, pattern=psis`，`observed_lines=512 / 2048 (25%)`，`observed_pixels=32768 / 131072` |
| 预处理 | 观测像素拟合 `fit_movie_obs_norm(dark_b0_mode=border_p1_nonneg)`，`blind_obs` 估计噪声；归一化域 `n_clip` 后再 `interpolate_sparse` 生成 `i0` |
| 冻结权重 | `best.pt` SHA256 `ef6a8bcf…7b3e`，`frozen_weights_only=true`，`device=cpu` |
| 物理 ADU 输出 | `mu_adu_min=-14.2512`、`mu_adu_max=763.9755`、`mu_adu_mean=14.8046`、`std_adu_mean=32.6588` |
| CPU 推理耗时 | `0.6727 s`（32×64×64，`window_d=32`, `tile_xy=64`） |
| 产物 | `three_photon_smoke/{pred_mu_adu.npy,pred_std_adu.npy,obs_mask.npy,replay_summary.json,metadata_validation.json}` |

**边界**：该烟雾测试仅证明接口端到端可执行，输出来自 2P 替代切片，**不构成任何三光子迁移性能证据**；未在真实三光子数据上校验零样本迁移的任何指标（全部「待采集」）。

**R6 真实权重回归复测（CPU，同一 32×64×64 2P 替代切片）**：除冻结 `T0`（`mu_adu_max=763.98`）外，另用 R6 训练权重 `/ssd2/wjb/SPUR_MPM_v2_ssd2/r6_runs_20261228/r6_t1r_control__s0/best.pt` 经同一 `replay_frozen_checkpoint` 回放，实测 `observed_lines=512 / 2048 (25%)`、`observed_pixels=32768 / 131072`、`mu_adu_min=-18.71`、`mu_adu_max=492.81`（原始切片最大值 2274，物理量级正常、未爆炸），已纳入 `spur_mpm/v2/tests/test_r6_p_and_3p.py` 回归单测。

---

## 3　一页硬件上机核查清单（H1–H7，全部待采集）

| 编号 | 上机核查项 | 必须记录的实机值 | 若不支持的处置 | 当前状态 |
|---|---|---|---|---|
| H1 | 逐帧首行相位可变性 | 相位步长、抖动、稳定时间 | 固定首行相位 → 仅 `static` 真实轨迹回放，不得标轮换 | 待采集 |
| H2 | 跳行 / 随机行子集 | 最小连续行块、真实行索引序列 | 仅连续行块 → 按真实 `M_t(p)` 离线回放，禁止假设理想 `y mod ky` | 待采集 |
| H3 | 逐行 / 逐帧硬件时间戳 | TTL / PXI / ScanImage line-clock 来源与抖动 | 无逐行时间戳 → 至少记帧钟与行序、双向方向 | 待采集 |
| H4 | Z 切层开销 | 压电稳定时间、层数、层距 | 开销大 → 固定单层，体积速率另列 | 待采集 |
| H5 | 回扫与像素驻留 | 行回扫 µs、像素驻留 µs、奇偶行扫描方向 | 记名义值并标「名义/实测」 | 待采集 |
| H6 | 刺激与成像同步 | 同源触发与刺激 onset TTL | 无同源 → 仅自发活动回顾稀疏 | 待采集 |
| H7 | 动物状态与伦理 | 麻醉/清醒、体温、审批号、终末流程 | 缺伦理号不得开采 | 待采集 |

三项独立指标必须分列，禁止合并成单一「提速倍数」：① **光子减少**（每像素平均光子数 / 功率 / 波长 / 增益 / 暗底）；② **样本曝光**（功率 × 占空比 × 时长，含漂白率）；③ **速度**（实测帧率与有效体积速率，扣除回扫/切行/切层）。

---

## 4　三种实测模式隔离说明（采集前锁定）

| 模式 | 目的 | 可配对性 | 状态 |
|---|---|---|---|
| **模式 1**：同次稠密片段内回顾稀疏 | 冻结 2P 模型零样本迁移的恢复误差（同一神经活动、同一稠密参考） | 事件级逐峰配对 | 待采集 |
| **模式 2**：同视野实机交替（1×/2×/4×，可选 8×） | 实测帧率、逐行时间戳、可用细胞数与读出稳定性；平衡顺序 | 不同时间的自发活动**不逐峰配对**，不报事件 F1 恢复增益 | 待采集 |
| **模式 3**：重复刺激多试次平衡顺序 | 潜伏期、诱发幅度、试次间一致性、漏检率；与自发活动分开统计 | 刺激锁定对齐，非自发逐峰配对 | 待采集 |

采集前先锁定 2P 模型零样本迁移；任何针对三光子的适配/重训单列为后续实验，不混入本轮比较。无实测数据时 `three_photon_fields.csv` 所有实测字段保持「待采集」，仅在真实数据到位后按模式分别成表、按需扩展 Fig. 5/6。
