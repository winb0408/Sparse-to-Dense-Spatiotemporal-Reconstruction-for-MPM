# SPUR-MPM v2 · R5 阶段 1 · 预训练骨干归档、配对对照原型（T1/T2）与 GPU 1 冒烟验证

**日期**：2026-12-26  
**分支**：`spur-mpm-v2`（基线 `1e8567c`）  
**执行**：执行-预训练原型（DeepSeek WorkBuddy2API）  
**设备**：GPU 1（physical index 1；`CUDA_VISIBLE_DEVICES=1`），测试前空闲约 18.3–19.0 GiB（总 49,140 MiB）；GPU 2 全程未触碰。

---

## 1. 权重归档、来源核实、许可与零重叠证据

### 1.1 SRDTrans 两光子去噪权重

| 项 | 核实结果 |
|---|---|
| 上游仓库 | `https://github.com/Huxiaowan/SRDTrans_Official`，commit `e88de278ac1d09ad2b9678a21d565a2258afcd36` |
| 代码许可 | **GPL-3.0**（GitHub API `license.spdx_id == "gpl-3.0"`；本仓库 `pretrained_backbones.py` 洁净重实现仅保留网络定义并对上游署名） |
| 权重许可 | **CC-BY-4.0**（模型库指向 Zenodo DOI `10.5281/zenodo.7818030` → 记录 `10596057`，记录许可 CC BY 4.0） |
| 归档路径 | `/ssd2/wjb/SPUR_MPM_v2_ssd2/pretrained/srdtrans_03hz.pth`（由 `/tmp/r5_recon/srdtrans_03hz.pth` `cp -p` 复制） |
| 文件大小 | **7,289,504 B**（核实一致） |
| MD5 | `5caa30ee7bbb1b859eeed02f9279a443`（与官方模型库记录一致；与 `/tmp/r5_recon/` 副本逐字节一致） |
| SHA256 | **`6d0aea4ed78922d2077ed99db7f041cc3a11fa3d4b54175b897a9b3fbc86f52e`**（核实一致，加载器强制校验） |
| State-dict 键数 | **105**（`weights_only=True` CPU 读取；无多余非权重键；全部为 float32 张量 / 1 个 `int64` `relative_position_index` buffer） |
| 参数规模 | 1,800,549 参数（按模型定义重建后含 105 键全部参数） |
| 官方配置 | `f_maps=[8,16,32,64]`、`embedding_dim=128`、`num_heads=8`、`hidden_dim=512`、`window_size=7`、`num_transBlock=1`、单通道、原生 `T=128`（位置表 `[1, 8, 128]`，`8 = 128/16`） |
| 训练数据 | Zenodo `7812544`（"SRDTrans dataset: simulated calcium imaging data at different imaging speeds"）中的 **0.3 Hz / 50 mW / 1000 帧模拟钙成像**（`noise_0.3Hz_50mWpower_1000frames_-0.83dBSNR_1000x490x490.tif`，1.02 µm，模拟数据） |
| 与 Neurofinder 重叠 | **零重叠**：权重训练数据为模拟钙成像；Neurofinder 11 部为真实小鼠双光子录像（vS1 / V1 / CA1 / hindlimb S1，6.75–8 Hz，0.588–1.25 µm/px），无任何数据/个体/视野交集 |
| 域差（如实声明） | 训练帧率 0.3 Hz vs Neurofinder 6.75–8 Hz（差约 23×）；模拟 vs 实测；空间像素 1.02 µm 接近；单通道去噪预训练。因此 R5 报告不得把 SRDTrans 称为与 Neurofinder 同域权重，且其 4 次时间 stride-2 下采样需与全时间分辨率旁路配合 |

**加载核查**：`load_srdtrans_pretrained()` 将原生 `position_embeddings` `[1, 8, 128]` 通过 `F.interpolate(..., mode="linear", align_corners=False)` 线性插值至 `[1, 4, 128]`（`T=64`，`seq_length = T // 16`），随后 **`load_state_dict(strict=True)`**；同时强制校验 checkpoint 105 键全部被模型消费且模型 105 键全部由 checkpoint 填充（`missing_in_ckpt=[]`、`unexpected_in_ckpt=[]`、`n_loaded=105/105`）。`T=128` 时无需插值。对 `T % 16 != 0` 的输入（如 `T=48`/`T=7`）在 wrapper 内以末帧 replicate padding 至 16 倍数并裁剪回原 T，保证推理/评估任意窗口长度可用；序列位置编码在运行期按需插值。

### 1.2 本地离线冻结 DINOv3 ViT-S/16

| 项 | 核实结果 |
|---|---|
| 模型 | `timm` `vit_small_patch16_dinov3.lvd1689m`（`HF_HUB_OFFLINE=1`，本地 HF cache `models--timm--vit_small_patch16_dinov3.lvd1689m`） |
| 权重文件 SHA256 | `2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040`（`model.safetensors`，snapshot `3bf4720a...`） |
| 参数量 | 21,586,944（backbone） |
| 冻结策略 | `requires_grad=False`，`eval()` 恒开（重写 `train()` 强制 backbone 保持 eval）；仅 1×1 投影卷积（`384 → dino_dim`，默认 32 维，12,320 参数）可训练 |
| 调用频率 | **每片段 1 次**：输入为 clip-level 2D 稳健参考 `B_ref = mean_t(B_t)` `(B,1,H,W)`；绝不逐帧重复执行 |
| 预处理 | 对 `B_ref` 做 1%/99% 分位稳健归一 → 灰度复制 3 通道 → ImageNet 均值/方差归一 → replicate padding 到 16 倍数 → 冻结 patch tokens（跳过 CLS + 4 reg tokens）→ 双线性上采样回 `(H,W)` → 可训练 1×1 投影 → 与 SRDTrans+旁路拼接进入共享头；同时保留原分辨率 `B_t` 作为旁路输入 |
| 多分辨率/奇数尺寸 | 任意 `H,W`（如 `33×35`、`26×30`）经 padding + 上采样后输出与输入同尺寸等价特征 |
| 许可/重叠 | 本地已有 `timm` 缓存权重（license 字段 `dinov3-license`）；训练语料为 ImageNet/LVD 自然图像，与 Neurofinder 无关；如实注明 2D 自然图像域与钙成像域差，仅作慢变结构特征提取（由 R5 审阅要求记录） |

---

## 2. T1 / T2 对称公平的配对设计

### 2.1 共同组件（逐参数完全一致）

两臂共享**完全相同**的输入契约（`y_obs, mask, i0, dist_map, alpha_override, read_var_override, dark_offset_norm`）、**完全相同的冻结 DINOv3 编码器及投影宽度**（`dino_dim=32`）、**完全相同状态的 SRDTrans 预训练权重（105/105 strict，4 层 f_maps=[8,16,32,64]，`grad_checkpoint=True`，位置表同样线插 8→4）**、**相同的 10 通道共享基础堆叠槽位布局**（`dyn, mask, prior_anchor, baseline, coverage, hit_cov, dist_map, 3×noise_scalars` + 32 维 DINO 特征）、**相同恒等初始化的 1×1×1 输入适配卷积**（仅 slot 2 权重为 1.0：T1 对应 `I0`，T2 对应 `B_t`）以及**相同的全时间分辨率轻量卷积动态旁路**（`(1,3,3)` 空间 + `(3,1,1)` 时间、stride 全为 1，防止 SRDTrans 的 `T/16` 下采样抹平单帧短峰）与相同共享头 `head 1×1 (33→32) + GN + SiLU`、相同 `delta_head`/`logvar_head`（delta 零初始化、logvar bias = −4.0）。两者输出统一字典：

`mu, mu_raw, log_var, log_var_prior, var, pred_var, var_prior, w_obs, dc_weight, baseline, coverage, delta_mu, B_ref`

（均为 5D `(B,1,T,H,W)`，`B_ref` 为 `(B,1,1,H,W)` 片段级），兼容现有 `train.py` / `evaluate.py(return_pre_dc=True)`。

### 2.2 参数表

| 组件 | T1 (`r5_pretrained_control`) trainable | T2 (`r5_pretrained_full`) trainable |
|---|---:|---:|
| DINOv3 ViT-S/16 冻结 backbone | 0 | 0 |
| DINOv3 1×1 投影卷积 (384→32) | 12,320 | 12,320 |
| StrictLOOBaselineAnchor | 1 | 1 |
| SRDTrans 预训练骨干 (105 键) | 1,800,549 | 1,800,549 |
| SRDTrans 恒等 1×1×1 适配卷积 | 43 | 43 |
| 全时间分辨率卷积旁路 | 36,992 | 36,992 |
| 共享 1×1 头 | 1,152 | 1,152 |
| delta / logvar 输出头 | 66 | 66 |
| Anatomy+DINO 3×3 空间门控混合（T2 专有） | — | 2,610 |
| **可训练合计** | **1,851,123** | **1,853,733** |
| **总参数（含冻结 21.59M DINO 骨干）** | **23,438,067** | **23,440,677** |
| T2 相对 T1 可训练参数差 | — | **+0.141%**（要求 ±5% 内 ✓） |

### 2.3 两臂差异（仅机制，不改变输入信息量/容量/预算）

- **T1 `R5PretrainedControlNet`**（注册名 `r5_pretrained_control`）：常规通道拼接融合全部共享信息（`y_obs, mask, i0, dist_map, B_t, hit_cov, noise_scalars, dino_feat`），经 SRDTrans + 全时间分辨率旁路预测相对 `I0` 的强度残差 `delta_mu`，`mu_raw = I0 + delta_mu`；训练期 `dc_mode="none"`（无硬回填，避免 6× 强散粒噪声下硬回填切断观测梯度与固化噪声，符合 R5 审阅 §3.1）；推理期支持 `set_dc_mode("none"|"hard"|"pg_soft"|"soft")` 切换，输出字典始终含 `mu_raw`/`log_var_prior`/`var_prior` 供 `M1` 诊断。损失只含标准重建 + 异方差 NLL（`w_hp=w_dt=w_corr=w_anti_bleed=0`, `func_loss_weight=0.0`）。
- **T2 `R5PretrainedFullNet`**（注册名 `r5_pretrained_full`）：共享相同骨干与输入，加入 (1) 自包含 **`StrictLOOBaselineAnchor`**（中心帧权重严格为 0、零填充不复制边界、第二遍稳健权重仅用同帧空间邻域参考，保证扰动目标帧观测时 `B_t` 严格不变，实测误差 `0.0 < 1e-6`），向动态路径输入 `M * (Y - B_t)`，预测动态残差 `Δ`，`mu_raw = B_t + Δ`；(2) **AnatomyDinoGatedMix** 3×3 解剖门控空间混合（FP32 计算、由 `[B_t, |∂y B_t|, |∂x B_t|]` + clip 级 DINO 特征引导，防跨胞体混合）；(3) 复用已审计的 `pg_soft_dc`（`dc_mode="pg_soft"`，含 `dark_offset_norm` 与正部期望），同时保留 `mu_raw`/`log_var_prior`/`var_prior`；(4) 启用与 `r4_05_mixed.yaml` 相同的功能保真损失组合（`w_hp=0.50, w_dt=0.30, w_corr=0.25, w_anti_bleed=0.25, func_loss_weight=1.0`）。

### 2.4 配置文件

- `spur_mpm/configs/v2/r5_t1_control.yaml` → `data.run_name: r5_t1_control__s0`，`data.out_root: runs_v2/r5_20261225`
- `spur_mpm/configs/v2/r5_t2_full.yaml` → `data.run_name: r5_t2_full__s0`，`data.out_root: runs_v2/r5_20261225`
- 两配置共享：`sampling.ky_choices: [4,4,4,2,8]`（3:1:1）、`sampling.pattern_by_ky: {4: [psis,psis,psis,static], 2: [psis], 8: [psis]}`、`data.dist_map_mode: physical_um`、`data.low_photon_reductions: [1.0,4.0,6.0,10.0]`、`data.val_photon_factors: [1.0,6.0]`、`data.noise_estimation: blind_obs`、`train.amp_dtype: bf16`、`seed: 0`、`optimizer_updates/max_updates: 4000`、`grad_accum: 8`、`crop_tyx: [64,128,128]`。
- 注：`ky_choices`/`pattern_by_ky` 同时镜像写在 `sampling:`（主契约）与 `data:`（兼容 `train.py` 当前 `data` 读取路径），Q0 修复员亦已对齐 `train.py` 读取 `sampling` 优先。

---

## 3. GPU 1 冒烟验证（真实 Neurofinder 00.00 片段）

测试脚本（临时，位于 `/tmp/r5_pretrain_smoke/`）：
- `make_batch.py`：从真实 `neurofinder.00.00`（3024 帧、7 Hz、0.8696 µm/px）用修复后的 `FuncClipDataset`（multi-ky `3:1:1`、`1/4/6/10×` 光子倍率、blind_obs、`dist_map_mode=physical_um`）生成 8 个 `(1,1,64,128,128)` batch（`y_obs* (1-mask) == 0`、观测占比：ky4 为 25%、ky8 为 12.5%，`alpha_override` 0.09–0.19，`read_var_override` 0.0，`dark_offset_norm` 0–0.055）；
- `smoke_1step.py`：1-step 前向/反向/梯度有限性/LOO 不变性/105 键 strict 加载；
- `smoke_20step.py`：20 个有效更新（每更新 `grad_accum=8` 微步，bf16 autocast，`_forward_batch` + `build_v2_loss` 与 `train.py` 完全相同路径），实测稳态耗时、峰值显存、梯度范数与 4000 updates 外推。

### 3.1 1-step 冒烟结果（GPU 1，batch `(1,1,64,128,128)`，bf16）

| 指标 | T1 `r5_pretrained_control` | T2 `r5_pretrained_full` |
|---|---|---|
| SRDTrans strict 加载 | **105/105**（`strict=True`，pos `[1,8,128]→[1,4,128]`） | **105/105**（同） |
| 冻结 DINO 可训练参数 | 0（backbone）；proj 12,320 | 0（backbone）；proj 12,320 |
| LOO 扰动目标帧 t=17 `+0.25` 后 `max|ΔB_t|` | `0.000e+00` | `0.000e+00`（< 1e-6 ✓） |
| 训练 loss（1-step） | `0.0282`（base=-0.0745, miss=0.1027；hp/dt/corr/ab=0） | `0.2594`（base=-0.1140, miss=0.0702, hp=0.0138, dt=0.0237, corr=0.7000, ab=0.4571） |
| 前向 / 反向耗时 | 1.04 s / 1.71 s | 0.68 s / 1.48 s |
| grad norm / 梯度有限 | 0.4581 / **True** | 1.9040 / **True** |
| 参数有限 | True | True |
| 峰值 `max_memory_allocated` | 2.96 GiB | 7.07 GiB |
| 峰值 `max_memory_reserved` | **3.64 GiB** | **8.14 GiB** |
| 输出键 | 13 键齐全（含 `mu_raw, log_var_prior, var_prior, B_ref`） | 13 键齐全 |
| 训练期 `dc_mode` | `none` | `pg_soft` |

### 3.2 20 有效更新稳态结果（每更新 `grad_accum=8`，bf16，GPU 1）

每更新含 8 个 `grad_accum` 微步（batch `(1,1,64,128,128)`，bf16 autocast，使用与 `train.py` 相同的 `_forward_batch`、`build_v2_loss`、`clip_grad_norm_`、AdamW）。计时采用 20 个有效更新、剔除前 2 个预热更新后的稳态统计：

| 指标 | T1 `r5_pretrained_control` | T2 `r5_pretrained_full` |
|---|---:|---:|
| 有效更新数 × 累积 | 20 × 8 微步 | 20 × 8 微步 |
| 单微步均时 | 1.27 s | 1.63 s |
| 单有效更新中位 / 均值 | **10.20 s / 10.20 s** | **13.28 s / 13.05 s** |
| 20 次更新单次范围 | 10.05–10.46 s | 12.38–13.43 s |
| 峰值 `max_memory_allocated` | **3.07 GiB** | **7.15 GiB** |
| 峰值 `max_memory_reserved` | **3.77 GiB** | **9.25 GiB** |
| 梯度/参数全有限 | True（20/20） | True（20/20） |
| 首/末 grad norm | 0.485 / 1.860 | 1.040 / 0.225 |
| 首/末 loss | -0.0023 / -0.0075 | 0.0274 / 0.0231 |
| 训练期 `dc_mode` | `none` | `pg_soft` |
| **4000 updates 耗时外推（中位）** | **11.34 h** | **14.75 h** |
| **4000 updates 耗时外推（均值）** | **11.33 h** | **14.50 h** |

注：外推只含训练计算（不含每 400 update 验证与 checkpoint 写入；R4-05 同口径 elapsed 46,966 s ≈ 13.05 h 中验证仅占小部分）。若加上 ~10 次验证（每次约 1–2 分钟量级），两臂仍在 20 h 预算内。


### 3.3 门控判据评估

| 门控判据 | T1 | T2 | 结论 |
|---|---|---|---|
| SRDTrans 峰值 reserved ≤ 15 GiB | 3.77 GiB | 9.25 GiB | **PASS** |
| 梯度/参数全部有限 | True | True | **PASS** |
| 105/105 权重 strict 加载 | 105/105 | 105/105 | **PASS** |
| 4000 updates 预估 ≤ 20 h | 11.34 h | 14.75 h | **PASS** |
| T1/T2 可训练参数差 ≤ ±5% | — | +0.141% | **PASS** |

**结论：首选方案（SRDTrans + 冻结 DINOv3 ViT-S/16 + 全时间分辨率旁路）全程通过门控，无需降级到 `convnext_tiny.dinov3_lvd1689m` 备选。** 两臂均可在 GPU 1（测试前空闲 ~18.3 GiB）上以 ≤ 9.3 GiB reserved 训练，留有余量。若在正式 4000 步训练中观察到同卡争用导致显存/时间超预期，可进一步开启 `srdtrans_grad_checkpoint: true`（当前已开启，故 reserved 已较未开时显著降低）。

### 3.4 备注（公平性/可比性）

- T1/T2 的 1-step 与 20-step 测试使用完全相同的 8 个真实 Neurofinder 00.00 batch、同一 seed、同一 `_forward_batch`、同一 `build_v2_loss` 和同一 AdamW 超参；T1 loss 量级更低是因为其关闭功能损失且训练期 `dc_mode=none`（`mu=mu_raw`）；T2 loss 包含功能损失项且经 PG 软融合。
- T2 首几步 grad norm 偏高（16.8 于 update 4）随后回落至 0.1–3.6，全部有限，无 NaN/Inf；正式训练采用 `grad_clip=1.0` 与 200 update 线性 warmup。
- 测试中 `dark_offset_norm` 在真实 batch 有非零值（0–0.055），T1 侧 `pg_dc` 在 `none` 模式下不读取；T2 侧 PG 软融合正确接收。


---

## 4. 单元测试与代码改动清单

- 新增文件：
  - `spur_mpm/v2/models/pretrained_backbones.py`（SRDTrans 洁净实现 + 105 键 strict 加载器 + 位置编码线性插值 + `FrozenDINOv3Encoder`）
  - `spur_mpm/v2/models/r5_func_pretrained.py`（`StrictLOOBaselineAnchor`, `AnatomyDinoGatedMix`, `R5PretrainedControlNet`, `R5PretrainedFullNet`）
  - `spur_mpm/configs/v2/r5_t1_control.yaml`, `spur_mpm/configs/v2/r5_t2_full.yaml`
  - `spur_mpm/v2/tests/test_r5_pretrained_models.py`
  - `reports/v2/r5_20261225/pretrained_smoke.md`（本文件）
- 修改文件：`spur_mpm/v2/models/registry.py`（新增 `r5_pretrained_control`、`r5_pretrained_full`，强制 TYX-only 校验）
- 测试命令与结果：
  - `python -m pytest spur_mpm/v2/tests/test_r5_pretrained_models.py -q` → **13 passed**（覆盖 105/105 权重加载与 SHA256/大小、位置编码插值、任意 T/奇数尺寸、LOO 严格不变性、T1/T2 参数量 ±5% 对齐、共享 DINO/SRDTrans 状态一致性、`mu_raw/var_prior` 输出完整性、DC 模式切换、registry 注册与 TYX-only 校验）
  - 既有 `test_models.py` + `test_pg_dc.py` → **7 passed**（无回归）
  - `evaluate.infer_tiled_axis0(..., return_pre_dc=True)` 冒烟输出含 `mu, var, mu_raw, var_prior, i0, mask, y_obs` 且全有限
