# SPUR-MPM v2 · R4 最终归档报告（2026-12-23 计划，证据归档 2026-12-25）

> 本报告仅汇总 `reports/v2/r4_20261223/` 已归档 JSON/CSV/图；不新增评测。旧 P0 缺陷口径报告已标历史/撤回。
> 评分口径：功能 = 物理正荧光 ΔF/F（P20 F0 floor，±250 ms 事件匹配）；结构 = 专家 3D GT clDice/SkelF1；严格输入 = obs-only 归一化 + 盲估噪声（`blind_obs`）。

## 主表 1（三面板：血管 / 胞体 / 钙功能）

### 面板 A · 血管结构（MiniVess 专家 3D GT）

| 方法 | 角色 | clDice ↑ | Skel F1 ↑ | Missing PSNR ↑ | 单位数 | 相对强基线配对差（clDice / 胜场） |
|---|---|---:|---:|---:|---:|---|
| `I0_static` | 普通插值（static） | 0.7948 | 0.5331 | 26.605 | 70 卷（5 折 OOF） | — |
| `I0_staggered_yz` | 普通插值（交错 PSIS 等价） | 0.8107 | 0.5574 | 27.112 | 70 卷（5 折 OOF） | — |
| `I0_gauss_staggered_yz` | 固定强插值（高斯平滑） | 0.8227 | 0.5769 | 27.834 | 70 卷（5 折 OOF） | — |
| `UNet3D-L1 static` | 同几何 UNet（static） | 0.8286 | 0.6085 | 27.978 | 70 卷（5 折 OOF） | — |
| `UNet3D-L1 staggered` | 同几何 UNet（staggered） | 0.8683 | 0.6578 | 28.777 | 70 卷（5 折 OOF） | vs G: +0.0456 (5/5) |
| `AD-Recon-Struct staggered s0` | 最终锁定模型（AD-Recon-Struct s0） | 0.8643 | 0.6490 | 28.860 | 70 卷（5 折 OOF） | vs G: +0.0416 (5/5) |
| `AD-Recon-Struct staggered ens3` | 最终锁定集成（M=3 补充） | 0.8659 | 0.6496 | 28.908 | 70 卷（5 折 OOF） | vs G: +0.0432 (5/5) |

**R4-03 采样条件因果对照（MiniVess fold-0，n=14 卷，同 UNet3D-L1/同预算）**

| 臂 | clDice | Skel F1 | Missing PSNR | 说明 |
|---|---:|---:|---:|---|
| A static ky=2,kz=2 | 0.8299 | 0.6320 | 30.310 | 固定相位 + 层分配 |
| B static ky=4,kz=1 | 0.8660 | 0.6755 | 30.948 | 固定相位，逐层覆盖 |
| C staggered_yz ky=2,kz=2 | 0.8681 | 0.6820 | 31.020 | 相位轮换 |

| 配对差 | ΔclDice（胜/14） | ΔSkel F1 | ΔPSNR missing | 结论 |
|---|---:|---:|---:|---|
| B−A | +0.0361 (11/14) | +0.0435 | +0.638 | 同预算下行/层分配显著改变结构 |
| C−B | +0.0021 (7/14) | +0.0065 | +0.072 | 固定相位→交错相位在 B 几乎持平（近相等，n=14 不主张显著） |
| C−A | +0.0382 (12/14) | +0.0500 | +0.711 | 相位轮换+全覆盖合并效应 |

**R4-04 结构架构挑战（MiniVess fold-0，n=14 卷）**

| 臂 | clDice | Skel F1 | Missing PSNR | 参数量 | 结论 |
|---|---:|---:|---:|---:|---|
| `AD_old` | 0.8641 | 0.6698 | 31.148 | 894562 | 旧 bot2 控制 |
| `AD_winattn` | 0.8642 | 0.6700 | 31.096 | 855681 | 局部 (4,8,8) 窗口注意力+卷积 bot2 |
| `UNet3D_C` | 0.8681 | 0.6820 | 31.020 | 1027969 | 同几何 UNet3D-L1 |

- R4-04 双门槛：gate1_pass=False, gate2_pass=False，stop_loss_negative_result; no second seed; retain simple ADReconStruct. Window-attention bot2 produced no clDice/SkelF1/PSNR gain over old AD and remains below UNet3D on topology, so the hypothesis (local 3D window context helps thin branches in bot2) is falsified at this budget.

### 面板 B · 神经元胞体（R4-06a 零训练自动检测，测试 5 部录像，全量专家 GT 在分母）

| 方法 | 对象 F1 ↑ | 对象 Recall | Split / Merge | 小胞体 Recall | 端到端 Auto-ROI Event F1（全 GT 事件） | 已知专家 ROI Event F1 |
|---|---:|---:|---:|---:|---:|---:|
| `Dense_self_check` | 0.161 | 0.343 | 16.4/14.6 | 0.305 | 0.095 | 1.000 |
| `I0_static` | 0.049 | 0.097 | 3.0/2.0 | 0.104 | 0.016 | 0.530 |
| `I0_psis_st` | 0.024 | 0.022 | 0.4/0.6 | 0.031 | 0.007 | 0.537 |
| `I0_gauss_psis` | 0.014 | 0.008 | 0.2/0.0 | 0.014 | 0.005 | 0.509 |
| `unet3d_l1_psis_ky4` | 0.080 | 0.100 | 1.2/3.8 | 0.111 | 0.020 | 0.479 |
| `ad_recon_func_psis_ky4` | 0.062 | 0.087 | 1.0/5.2 | 0.074 | 0.022 | 0.528 |
| `lp6x_ad_recon_pg_dc` | 0.042 | 0.032 | 3.0/1.8 | 0.038 | 0.012 | 0.361 |

- 冻结参数（仅在 00.08 [0,1600) 稠密参照上网格选参）：`{'score_threshold': 0.15, 'min_area': 16, 'max_area': 500, 'min_distance': 8, 'neighborhood_radius': 1, 'smoothing_sigma': 0.3, 'background_sigma': 1.0, 'corr_weight': 0.25}`；匹配规则 `{'iou_threshold': 0.2, 'centroid_dist_px': 6.0}`。
- 验证片 00.08 基线：Dense 对象 F1 0.374 / Recall 0.524（见 md）；测试片跨片迁移弱（03.00 暗胞体几乎全漏、01.00/01.01 连片合并），且专家 ROI 只标活跃细胞，未标注真实细胞可能计入假阳性。这是负结果/局限，保留如实报告。
- 备注：旧版 `r4_06a_soma_detection_old_flawed.{json,md}` 因 3 项审计缺陷已撤回（见文件头标识）。

### 面板 C · 钙功能（Neurofinder S1 跨实验室，5 部测试录像等权平均，严格 blind_obs，[0,1600)）

| 方法 | 1× Event F1 ↑ | 1× r ↑ | 1× Δr_near ↓ | 6× Event F1 ↑ | 6× r ↑ | 6× Δr_near ↓ | 角色 |
|---|---:|---:|---:|---:|---:|---:|---|
| `I0_static` | 0.5303 | 0.7860 | 0.1139 | 0.2938 | 0.4308 | 0.3087 | 普通插值（逐帧静态） |
| `I0_gauss_psis` | 0.5090 | 0.8198 | 0.0388 | 0.3400 | 0.5539 | 0.1967 | 固定强插值（高斯平滑） |
| `I0_psis_st` | 0.5366 | 0.8324 | 0.0374 | 0.3310 | 0.5333 | 0.2342 | 普通插值（PSIS 时空） |
| `unet3d_l1_psis_ky4` | 0.4788 | 0.8428 | 0.0731 | 0.3009 | 0.5114 | 0.2367 | 同几何 UNet3D-L1（原生 1×） |
| `ad_recon_func_psis_ky4_s0` | 0.5280 | 0.8442 | 0.0850 | 0.3288 | 0.5568 | 0.1772 | 最终锁定原生模型（AD-Recon-Func s0） |
| `lp6x_ad_recon_pg_dc` | 0.4742 | 0.8180 | 0.1967 | 0.3556 | 0.5981 | 0.1547 | 6× 专训 PG-DC（LP6） |
| `lp6x_ad_recon_hard_dc` | 0.4251 | 0.8085 | 0.1923 | 0.3433 | 0.6419 | 0.1424 | 6× 专训 Hard-DC（LP6） |
| `lp6x_unet3d_l1_psis` | 0.3254 | 0.6964 | 0.1829 | 0.3020 | 0.6098 | 0.1859 | 6× 专训 UNet（LP6） |
| `r4_05_mixed_ad_recon_pg_dc [best u=800]` | 0.5113 | 0.8354 | 0.0604 | 0.3640 | 0.6096 | 0.1221 | 最终锁定跨倍率单权重（PG-DC，混合 1×/4×/6×/10× 训练） |
| `r4_05_mixed_ad_recon_pg_dc [last u=4000]` | 0.5215 | 0.8398 | 0.0785 | 0.3596 | 0.6596 | 0.1586 | 收敛对照（末次检查点） |

**R4-05 跨噪声单权重（锁定后）与强基线配对差（blind_obs）**

| 因子 | 配对比较 | ΔEvent F1（胜/5） | Δr | ΔΔr_near |
|---|---|---:|---:|---:|
| 1× | R4-05 mixed − I0_psis_st | -0.0253 (0/5) | +0.0030 | +0.0230 |
| 1× | R4-05 mixed − I0_gauss_psis | +0.0023 (3/5) | +0.0156 | +0.0216 |
| 1× | R4-05 mixed − I0_static | -0.0189 (1/5) | +0.0493 | -0.0536 |
| 1× | R4-05 mixed − unet3d_l1_psis_ky4 | +0.0326 (3/5) | -0.0074 | -0.0127 |
| 1× | R4-05 mixed − ad_recon_func_psis_ky4_s0 | -0.0167 (1/5) | -0.0089 | -0.0246 |
| 6× | R4-05 mixed − I0_psis_st | +0.0330 (4/5) | +0.0763 | -0.1121 |
| 6× | R4-05 mixed − I0_gauss_psis | +0.0239 (4/5) | +0.0557 | -0.0746 |
| 6× | R4-05 mixed − I0_static | +0.0701 (5/5) | +0.1788 | -0.1866 |
| 6× | R4-05 mixed − unet3d_l1_psis_ky4 | +0.0631 (4/5) | +0.0982 | -0.1147 |
| 6× | R4-05 mixed − ad_recon_func_psis_ky4_s0 | +0.0351 (3/5) | +0.0528 | -0.0551 |

（注：ΔΔr_near 为正表示 R4-05 近邻相关偏移更大；`I0_gauss_psis` 为 R4-02 预选强基线，n=5 部测试录像等权。）

**R4-05 收敛对照 `last.pt`（u=4000）与 `calibrated_metadata` 模式（交叉核对，非主协议）**

| 检查点 / 噪声模式 | 因子 | Event F1 | r | Δr_near | nRMSE | Peak rel err | PICP@90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| best (u=800), blind_obs | 1× | 0.5113 | 0.8354 | 0.0604 | 0.5744 | 0.3884 | 0.8818 |
| last (u=4000), blind_obs | 1× | 0.5215 | 0.8398 | 0.0785 | 0.5539 | 0.3624 | 0.8831 |
| best (u=800), calibrated_metadata | 1× | 0.4939 | 0.8339 | 0.0727 | 0.5887 | 0.4260 | 0.8827 |
| last (u=4000), calibrated_metadata | 1× | 0.5129 | 0.8384 | 0.0906 | 0.5631 | 0.3836 | 0.8869 |
| best (u=800), blind_obs | 6× | 0.3640 | 0.6096 | 0.1221 | 0.9229 | 0.5292 | 0.8916 |
| last (u=4000), blind_obs | 6× | 0.3596 | 0.6596 | 0.1586 | 0.8160 | 0.4798 | 0.8677 |
| best (u=800), calibrated_metadata | 6× | 0.3609 | 0.6098 | 0.1270 | 0.9143 | 0.5164 | 0.8868 |
| last (u=4000), calibrated_metadata | 6× | 0.3538 | 0.6593 | 0.1637 | 0.8153 | 0.4846 | 0.8631 |

- 解读：`best` 由验证集冻结的跨倍率联合功能分选择（u=800）；相对 `best`，`last`（u=4000）在 1× Event F1 上略高（+0.0102），且在 1×/6× 的 nRMSE、Peak rel err 与 6× 波形 r（0.6596 vs 0.6096）上亦明显更优，但在 6× Event F1（−0.0044）、近邻相关偏移 Δr_near（1× 0.0785 vs 0.0604；6× 0.1586 vs 0.1221）与 6× PICP@90（0.8677 vs 0.8916）上略弱，体现清晰的事件/防串扰 vs 波形幅值权衡。`blind_obs` 与训练噪声设置一致，在 1× 明显优于 `calibrated_metadata`（该模式 α 更高导致轻度过平滑；见 `r4_05_cross_photon.md`）。`calibrated_metadata` 交叉核对不替代主协议。

**R4-05 g-blend 开发诊断（仅在验证片 00.08 [0,1600) 稠密参照，460 ROIs；不全量评测）**

| 检查点 | 因子 | g=0 Event F1 (插值) | g=0.5 | g=1.0 (纯网络) | corr(P,A) | mean\|P−A\| |
|---|---:|---:|---:|---:|---:|---:|
| best | 1× | 0.3022 | 0.3207 | 0.3139 | 0.5045 | 0.0326 |
| best | 6× | 0.1115 | 0.1187 | 0.1367 | 0.1793 | 0.0200 |
| last | 1× | 0.3022 | 0.3231 | 0.3209 | 0.4162 | 0.0350 |
| last | 6× | 0.1115 | 0.1202 | 0.1430 | 0.0878 | 0.0174 |

- 解读：g=0 是显式回退到插值，不计为网络胜场；6× 上 g=1.0 高于 g=0（best 0.1367 vs 0.1115；last 0.1430 vs 0.1115），1× 上 g=0.5 略高于 g=1.0（插值/网络互补性弱），仅作开发期诊断，未进入正式锁定表。


## 主表 2（三个因果问题，每行只变一个因素）

| 因果问题 | 数据 / 单位 | 对照 A | 对照 B | 主指标差（A−B） | 胜场 | 结论 |
|---|---|---|---|---|---:|---|
| Q1 固定相位 vs 交错相位 | MiniVess fold-0, 14 卷 | C staggered_yz (32.269 dB) | B static ky=4,kz=1 (32.197 dB) | ΔclDice +0.0021; ΔPSNR +0.072 dB | 7/14 | 逐层覆盖后相位轮换增益近零；主要收益来自层分配（B−A +0.0361 clDice 11/14 胜、+0.638 dB 13/14 胜） |
| Q2 完整功能损失 vs 去功能损失 | Neurofinder 1×, 5 片 | ad_recon_func_psis_ky4_s0 (0.5280) | no_funcloss (0.4796) | ΔEvent F1 +0.0484 | 5/5 | 功能损失项在 1× 护住事件 F1（配对 5/5 胜，+0.048）；原生 1× 仍低于 I0_psis_st (0.5366)，不宣称击败插值 |
| Q3 同噪声 Hard-DC vs PG-DC | Neurofinder 6× LP6（同一训练噪声条件）, 5 片 | lp6x_ad_recon_pg_dc (0.3556) | lp6x_ad_recon_hard_dc (0.3433) | ΔEvent F1 +0.0123 | 3/5 | 6× 均值 PG 略高但仅 3/5 胜（含负差），属噪声范围内的折中；同对比 1× 为 +0.0492（5/5） |

补充（非主表因果，但如实记录）：
- R4-04 局部窗口注意力 bot2 vs 旧 bot2：两门槛 FAIL（ΔclDice ≈ 0、ΔPSNR −0.05 dB、参数量 −4.35%），保留简单网络；不补第二种子。
- SQH 真实静态低光 3P（R4-02 重算）：`No-DC(9帧平均先验) > PG-DC > Hard-DC` 在原 6 组均成立（静态先验存在 ~9× 光子积累），PG-DC 胜 Hard-DC 但无法胜 No-DC；动态保真主战场仍由 Neurofinder 钙瞬变给出。
- R4-02 早停诊断：原生 AD `s0_last(u=4000)` − `s0_best(u=400)` 1× +0.0084 / 6× −0.0085；R4-05 因此采用冻结跨倍率联合验证指标。

## 三组规范图（归档清单）

1. **结构采样与正交/放大伪彩**：`figures/r4_03_minivess_abc_topology.png`（mv08 z=25/z=24 四联：Dense/A/B/C，共享 inferno 色标，红=FP 青=FN，50 µm 标尺，四面板同位置 zoom inset；本轮修复了仅 Dense 有 inset 的问题）。
2. **同一胞体视野/时间窗/轨迹/配对点与失败例**：`figures/r4_02_frames_neurofinder_02_01.png`、`figures/r4_02_frames_neurofinder_03_00.png`（6× 失败例）、`figures/r4_02_traces_neurofinder_{02_01,03_00}_{bright,dim}.png`（物理荧光 + ΔF/F 轨迹与峰匹配）。
3. **风险热图 / 宽度与风险曲线 / 自动 ROI 对比**：`figures/r4_02_risk_coverage.png`、`figures/phase1_cnr_r2/`（P0-2/P0-3 闭环图）、`figures/r4_06a_auto_vs_known_roi_event_f1.png`（5 部测试录像的均值/逐片检测 + 04.00 叠加示意）。
4. **跨光子总览**：`figures/r4_05_cross_photon_overview.png`（上：1×/6× 六指标对比 R4-05 best/last 与 R4-02 基线；下：02.01/03.00 6× 伪彩帧 + 单细胞物理 ΔF/F）。

## 推理计时表（同设备同步，预热后；中位/P95；排除 IO/绘图/指标）

| Arm | Task | Input construction med/P95 (s) | Network med/P95 (s) | DC med/P95 (s) | Total med/P95 (s) | Peak VRAM (MB) | Params | Ensemble |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `AD_old` | structural | 0.107/0.107 | 3.545/3.545 | 0.2065/0.2065 | 3.858/3.858 | 5405.3 | 894562 | 1 |
| `AD_winattn` | structural | 0.107/0.107 | 4.190/4.190 | -0.0915/-0.0915 | 4.206/4.206 | 5405.6 | 855681 | 1 |
| `UNet3D_C` | structural | 0.107/0.107 | 2.989/2.989 | -0.1039/-0.1039 | 2.993/2.993 | 3750.1 | 1027969 | 1 |
| `UNet3D_A_static_ky2kz2` | structural | 0.107/0.107 | 2.944/2.944 | 0.0067/0.0067 | 3.058/3.058 | 3750.1 | 1027969 | 1 |
| `UNet3D_B_static_ky4kz1` | structural | 0.107/0.107 | 2.923/2.923 | -0.1649/-0.1649 | 2.866/2.866 | 3750.1 | 1027969 | 1 |
| `I0_psis_st@1x` | functional | 3.633/3.633 | 0.000/0.000 | 0.0000/0.0000 | 6.958/6.958 | 0.0 | 0 | 0 |
| `I0_gauss_psis@1x` | functional | 3.633/3.633 | 0.000/0.000 | 0.0000/0.0000 | 7.169/7.169 | 0.0 | 0 | 0 |
| `I0_psis_st@6x` | functional | 3.294/3.294 | 0.000/0.000 | 0.0000/0.0000 | 6.604/6.604 | 0.0 | 0 | 0 |
| `I0_gauss_psis@6x` | functional | 3.294/3.294 | 0.000/0.000 | 0.0000/0.0000 | 6.867/6.867 | 0.0 | 0 | 0 |
| `unet3d_l1_psis_ky4@1x` | functional | 3.633/3.633 | 40.964/40.964 | 0.5073/0.5073 | 45.104/45.104 | 2117.1 | 1027969 | 1 |
| `ad_recon_func_psis_ky4_s0@1x` | functional | 3.633/3.633 | 86.339/86.339 | 2.7075/2.7075 | 92.679/92.679 | 9760.5 | 734025 | 1 |
| `lp6x_ad_recon_pg_dc@1x` | functional | 3.633/3.633 | 87.530/87.530 | 1.0427/1.0427 | 92.206/92.206 | 9761.2 | 734025 | 1 |
| `lp6x_ad_recon_hard_dc@1x` | functional | 3.633/3.633 | 87.995/87.995 | 0.0335/0.0335 | 91.662/91.662 | 9751.5 | 734025 | 1 |
| `lp6x_unet3d_l1_psis@1x` | functional | 3.633/3.633 | 41.364/41.364 | -0.0647/-0.0647 | 44.932/44.932 | 2117.1 | 1027969 | 1 |
| `r4_05_mixed_ad_recon_pg_dc@1x` | functional | 3.633/3.633 | 86.814/86.814 | 0.9465/0.9465 | 91.393/91.393 | 9761.2 | 734025 | 1 |

- 说明：`network` 为禁用 DC 的 tiled 前向（`pg_dc.mode='none'` 后恢复）；`dc = full − network`；`total = input_construction + full`。结构臂 1 次推理一个 3D 体（mv08）；功能臂单次计时片段为 neurofinder.02.01 前 512 帧（1600 帧评测成本可按帧数线性外推：R4-05 日志中 1600 帧每片含预测+验证约 280–600 s，取决于 GPU 共享负载）；`--repeats 1`（共享 GPU 上单发，已做 one-tile 预热；设备与共享情况见 JSON 元数据）。Hard-DC 同样实现于 `model.pg_dc`，故与 PG-DC 共用同一拆分；网络/DC 成本与光子倍率无关，故只在 1× 计时一次，输入构建在 1×/6× 各计时。`I0_psis_st`/`I0_gauss_psis` 为 CPU 解析参考（network=dc=0，total=输入构建+后处理）。

## 逐单位数据、命令与环境

- 逐单位 CSV：`r4_main_table1_per_unit.csv`（含 role/label/unit/n_units/主次指标/source）。
- 训练：`runs_v2/r4_20261223/r4_05_launch.sh`（R4-05）；配置 `spur_mpm/configs/v2/r4_05_mixed.yaml`；结构 A/B 见 `runs_v2/r4_20261223/unet3d_l1_static_ky4kz1__f0__s0/`。
- 评测：R4-02 = `eval_neurofinder_phase2.py --arms ... --photon-factors 1,6 --max-frames 1600 [--eval-native-at-all-factors] [--noise-estimation calibrated_metadata]`；R4-03 = `eval_r4_03_minivess_b.py`；R4-04 = `eval_r4_04_minivess_winattn.py`；R4-06a = `run_r4_06a_soma_eval.py --params-json reports/v2/r4_20261223/r4_06a_detector_grid_final_refine2.json`；R4-05 = `runs_v2/r4_20261223/queue_r4_05_eval.sh`；计时 = `bench_r4_stage_timing.py`；g-blend 开发诊断 = `diag_r4_05_g_blend.py`。
- 环境：Python 3.10.19, torch 2.6.0+cu124, RTX A6000；GPU 2 硬禁用；旧 `PUR-MPM@3d82545` 只读未动；R4 权重与缓存均在 `/ssd2/wjb/SPUR_MPM_v2_ssd2/`。

## 结论边界与历史隔离

- 保留的负结果：R4-04 窗口注意力双门槛 FAIL；R4-03 C−B 近相等（不主张显著）；R4-06a 自动胞体检测跨片迁移弱（端到端 Auto-ROI 事件 F1 低）；SQH 上 No-DC > PG-DC；R4-02 1× 上 LP6 PG-DC 低于 `I0_psis_st`（6× 专训权重折衷）。
- 历史/撤回：`r4_06a_soma_detection_old_flawed.{json,md}` 已标 RETRACTED（3 项审计缺陷）；旧 Phase 2 Wave 1 全片含 P0/P1 缺陷口径结果（`reports/v2/phase2_wave1_analysis_20261217/` 等）仅作历史参考，不作为 R4 证据；`runs_v2/phase2_smoke` 与 `runs_v2/phase2_smoke_leak` 经确认零引用后已删除。
- Dense 自比已改名 `Dense_self_check`；IRIS-style 对照标注为自建（无官方代码/权重）。
- R4-06b（DIADEM 皮层第 1 层轴突）：官方链接可达（HTTP 200，约 72.4 MiB RAR，unrar 可用），但本次下载受站点限速阻塞（60 s 超时未完成）；坐标配准与轴突物理容差协议尚未冻结 → **未完成，声明显式收窄**，3D 轴突形态/分叉/断裂评价不宣称完成。
- R4-07（DeepR-SXYZ）：决策表第 4 档——**阻塞，不具备完整系统对比条件**（公开仓库缺 XY 稀疏超分阶段、无 Release/权重、接口不可运行、数据为 Vimeo90K RGB 帧插值，物理协议不可对齐）；仅保留相关工作与适用条件表，不填任何数值。
- 单元测试：`pytest spur_mpm/v2/tests` 全量通过（见 `docs/STATUS.zh-CN.md` 与本次 stage 5 报告），`python3 -m spur_mpm.v2.scripts.run_phase0_check` 通过；旧 `PUR-MPM` 隔离测试 `test_isolation.py` 通过。
- 独立单位：结构 = MiniVess 体积（fold-0 14 卷；5 折 70 卷 OOF）；功能 = Neurofinder 测试录像（5 部，含同室 1 + 外室 4；实验室聚类注释：02.01 同室、01.00/01.01/03.00/04.00 外室）；SQH = 3 个静态 3P 录像；胞体 = 5 部测试录像。

