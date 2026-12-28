# R5 M1 — 物理融合离线诊断（同一融合前预测）

**诊断类型**：推理时离线融合诊断（同一批融合前 `mu_raw/var_prior` 上切换 `none / hard / soft`；T1 另加开发段锁定的常数凸混合 `const_blend`）。

**重要边界**：本诊断**不能替代**各融合模式独立重训的因果对照（网络是按其自身训练融合模式优化的 `mu_raw`，只回答“固定预测下哪种推理融合规则更好”）。

- 几何：`ky=4`、PSIS；光子倍率：1×, 6×；测试片：5 部（4 外部实验室 + 1 同实验室未见）。
- 统一参照：冻结 raw-ADU 参考事件目录（与主指标同一 SHA 断言一致）+ 最优一对一匹配 + 共享 `f0_floor`。

## 1. 每片等权均值（5 片与 4 外部实验室片）

| Arm | 融合变体 | 倍率 | 5片均值 F1 | 5片均值 P | 5片均值 R | 4外片均值 F1 | 最差片 F1（片名, 倍率） | 5片 FP/min/cell |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `r5_t1_control` | const_blend(g=0.20) | f=1 | 0.4779 | 0.5721 | 0.4129 | 0.4829 | 0.4386 (neurofinder.01.01, 1×) | 1.428 |
| `r5_t1_control` | const_blend(g=0.20) | f=6 | 0.3527 | 0.3713 | 0.3727 | 0.3574 | 0.2058 (neurofinder.03.00, 6×) | 3.520 |
| `r5_t1_control` | hard | f=1 | 0.5066 | 0.5578 | 0.4688 | 0.5068 | 0.4677 (neurofinder.03.00, 1×) | 1.735 |
| `r5_t1_control` | hard | f=6 | 0.3441 | 0.3254 | 0.4339 | 0.3640 | 0.2124 (neurofinder.03.00, 6×) | 6.003 |
| `r5_t1_control` | none | f=1 | 0.4696 | 0.5798 | 0.3967 | 0.4761 | 0.4302 (neurofinder.01.01, 1×) | 1.322 |
| `r5_t1_control` | none | f=6 | 0.3461 | 0.3868 | 0.3365 | 0.3505 | 0.1979 (neurofinder.03.00, 6×) | 2.828 |
| `r5_t1_control` | soft | f=1 | 0.4906 | 0.5681 | 0.4342 | 0.4984 | 0.4593 (neurofinder.02.01, 1×) | 1.520 |
| `r5_t1_control` | soft | f=6 | 0.3527 | 0.3750 | 0.3602 | 0.3579 | 0.2044 (neurofinder.03.00, 6×) | 3.178 |
| `r5_t1_control` | stored | f=1 | 0.4702 | 0.5796 | 0.3976 | 0.4766 | 0.4321 (neurofinder.01.01, 1×) | 1.329 |
| `r5_t1_control` | stored | f=6 | 0.3474 | 0.3865 | 0.3408 | 0.3509 | 0.1977 (neurofinder.03.00, 6×) | 2.892 |
| `r5_t2_full` | const_blend(g=0.20) | f=1 | 0.4761 | 0.5854 | 0.4045 | 0.4764 | 0.4286 (neurofinder.01.01, 1×) | 1.312 |
| `r5_t2_full` | const_blend(g=0.20) | f=6 | 0.3468 | 0.3286 | 0.3990 | 0.3553 | 0.2070 (neurofinder.03.00, 6×) | 4.446 |
| `r5_t2_full` | hard | f=1 | 0.5195 | 0.5583 | 0.4887 | 0.5212 | 0.4647 (neurofinder.03.00, 1×) | 1.779 |
| `r5_t2_full` | hard | f=6 | 0.3357 | 0.3034 | 0.4397 | 0.3573 | 0.2120 (neurofinder.03.00, 6×) | 6.589 |
| `r5_t2_full` | none | f=1 | 0.4591 | 0.5918 | 0.3779 | 0.4595 | 0.4016 (neurofinder.01.01, 1×) | 1.191 |
| `r5_t2_full` | none | f=6 | 0.3453 | 0.3374 | 0.3770 | 0.3500 | 0.2065 (neurofinder.03.00, 6×) | 3.881 |
| `r5_t2_full` | soft | f=1 | 0.5102 | 0.5566 | 0.4752 | 0.5136 | 0.4526 (neurofinder.03.00, 1×) | 1.731 |
| `r5_t2_full` | soft | f=6 | 0.3498 | 0.3226 | 0.4107 | 0.3581 | 0.2104 (neurofinder.03.00, 6×) | 4.538 |
| `r5_t2_full` | stored | f=1 | 0.5113 | 0.5552 | 0.4778 | 0.5145 | 0.4525 (neurofinder.03.00, 1×) | 1.754 |
| `r5_t2_full` | stored | f=6 | 0.3511 | 0.3240 | 0.4142 | 0.3592 | 0.2105 (neurofinder.03.00, 6×) | 4.591 |

## 2. 变体差值（同 arm、同倍率、逐片配对）

| Arm | 倍率 | 对比 | 5片均值 ΔF1 | 4外片均值 ΔF1 | 逐片 ΔF1 |
| --- | ---: | --- | ---: | ---: | --- |
| `r5_t2_full` | 1× | soft - none | 0.0511 | 0.0541 | neurofinder.01.00: +0.0614, neurofinder.01.01: +0.1027, neurofinder.02.01: +0.0391, neurofinder.03.00: +0.0269, neurofinder.04.00: +0.0254 |
| `r5_t2_full` | 1× | soft - hard | -0.0093 | -0.0076 | neurofinder.01.00: -0.0087, neurofinder.01.01: -0.0059, neurofinder.02.01: -0.0162, neurofinder.03.00: -0.0120, neurofinder.04.00: -0.0038 |
| `r5_t2_full` | 1× | soft - const_blend | 0.0341 | 0.0371 | neurofinder.01.00: +0.0427, neurofinder.01.01: +0.0756, neurofinder.02.01: +0.0220, neurofinder.03.00: +0.0133, neurofinder.04.00: +0.0168 |
| `r5_t2_full` | 1× | hard - none | 0.0604 | 0.0617 | neurofinder.01.00: +0.0701, neurofinder.01.01: +0.1085, neurofinder.02.01: +0.0553, neurofinder.03.00: +0.0389, neurofinder.04.00: +0.0292 |
| `r5_t2_full` | 6× | soft - none | 0.0045 | 0.0081 | neurofinder.01.00: +0.0090, neurofinder.01.01: +0.0265, neurofinder.02.01: -0.0100, neurofinder.03.00: +0.0039, neurofinder.04.00: -0.0069 |
| `r5_t2_full` | 6× | soft - hard | 0.0141 | 0.0008 | neurofinder.01.00: +0.0147, neurofinder.01.01: -0.0104, neurofinder.02.01: +0.0673, neurofinder.03.00: -0.0017, neurofinder.04.00: +0.0006 |
| `r5_t2_full` | 6× | soft - const_blend | 0.0030 | 0.0029 | neurofinder.01.00: +0.0023, neurofinder.01.01: +0.0144, neurofinder.02.01: +0.0036, neurofinder.03.00: +0.0034, neurofinder.04.00: -0.0087 |
| `r5_t2_full` | 6× | hard - none | -0.0096 | 0.0073 | neurofinder.01.00: -0.0057, neurofinder.01.01: +0.0369, neurofinder.02.01: -0.0773, neurofinder.03.00: +0.0056, neurofinder.04.00: -0.0075 |
| `r5_t1_control` | 1× | soft - none | 0.0210 | 0.0223 | neurofinder.01.00: +0.0330, neurofinder.01.01: +0.0354, neurofinder.02.01: +0.0157, neurofinder.03.00: +0.0032, neurofinder.04.00: +0.0178 |
| `r5_t1_control` | 1× | soft - hard | -0.0160 | -0.0084 | neurofinder.01.00: -0.0124, neurofinder.01.01: -0.0104, neurofinder.02.01: -0.0463, neurofinder.03.00: -0.0059, neurofinder.04.00: -0.0050 |
| `r5_t1_control` | 1× | soft - const_blend | 0.0127 | 0.0155 | neurofinder.01.00: +0.0227, neurofinder.01.01: +0.0270, neurofinder.02.01: +0.0017, neurofinder.03.00: +0.0006, neurofinder.04.00: +0.0117 |
| `r5_t1_control` | 1× | hard - none | 0.0370 | 0.0308 | neurofinder.01.00: +0.0455, neurofinder.01.01: +0.0458, neurofinder.02.01: +0.0621, neurofinder.03.00: +0.0091, neurofinder.04.00: +0.0227 |
| `r5_t1_control` | 6× | soft - none | 0.0066 | 0.0074 | neurofinder.01.00: +0.0054, neurofinder.01.01: +0.0188, neurofinder.02.01: +0.0035, neurofinder.03.00: +0.0065, neurofinder.04.00: -0.0013 |
| `r5_t1_control` | 6× | soft - hard | 0.0086 | -0.0061 | neurofinder.01.00: +0.0211, neurofinder.01.01: -0.0348, neurofinder.02.01: +0.0676, neurofinder.03.00: -0.0079, neurofinder.04.00: -0.0029 |
| `r5_t1_control` | 6× | soft - const_blend | -0.0000 | 0.0005 | neurofinder.01.00: +0.0014, neurofinder.01.01: +0.0021, neurofinder.02.01: -0.0022, neurofinder.03.00: -0.0013, neurofinder.04.00: -0.0001 |
| `r5_t1_control` | 6× | hard - none | -0.0020 | 0.0135 | neurofinder.01.00: -0.0157, neurofinder.01.01: +0.0536, neurofinder.02.01: -0.0640, neurofinder.03.00: +0.0145, neurofinder.04.00: +0.0016 |

## 3. T1 常数凸混合（开发段锁定）

- 开发片：`neurofinder.00.08` 帧窗 `[0, 1600]`；规则：max mean dev event_f1 over factors (tie: smaller g)。
- **锁定权重** `g = 0.200`（`const_blend = (1-g)·mu_raw + g·hard`）。
- 开发段各 g 的均值 dev event F1：g=0: 0.2048、g=0.05: 0.2058、g=0.1: 0.2052、g=0.15: 0.2068、g=0.2: 0.2076、g=0.25: 0.2076、g=0.3: 0.2072、g=0.35: 0.2068、g=0.4: 0.2063、g=0.45: 0.2073、g=0.5: 0.2059、g=0.55: 0.2053、g=0.6: 0.2043、g=0.65: 0.2043、g=0.7: 0.2031、g=0.75: 0.2018、g=0.8: 0.2011、g=0.85: 0.2006、g=0.9: 0.1992、g=0.95: 0.1984、g=1: 0.1971


## 4. 按臂拆分 stored 一致性检查（修复原混入 T1 的 bug）

| Arm | 检查项 | 文件数 | MAE | p99 | max | 通过 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `r5_t1_control` | none_vs_stored | 10 | 0 | 0 | 0 | **True** |
| `r5_t2_full` | soft_vs_stored | 10 | 0.0001096 | 0.006724 | 1.127 | **False** |

- 说明：Per-arm: T1 (dc_mode=none) checks offline none vs stored mu (~0 error); T2 (pg_soft) checks offline soft vs stored mu. Small residual differences arise because the in-tile nonlinear PG soft fusion is applied BEFORE cosine tile blending in inference, whereas the offline check fuses AFTER blending and the float16 cache is not order-preserving (non-commutative nonlinear fusion vs linear blend).

### 4.1 stored → offline 的 F1 差值（按臂、按倍率）

| Arm | 倍率 | 目标离线变体 | 5片均值 ΔF1 | 最大 |ΔF1| | 逐片 ΔF1 |
| --- | ---: | --- | ---: | ---: | --- |
| `r5_t1_control` | f=1 | none | -0.0006 | 0.0019 | 00: -0.0001, 01: -0.0019, 01: -0.0010, 00: +0.0000, 00: -0.0002 |
| `r5_t1_control` | f=6 | none | -0.0013 | 0.0051 | 00: -0.0007, 01: -0.0009, 01: -0.0051, 00: +0.0002, 00: +0.0001 |
| `r5_t2_full` | f=1 | soft | -0.0011 | 0.0029 | 00: -0.0010, 01: -0.0029, 01: -0.0020, 00: +0.0001, 00: +0.0000 |
| `r5_t2_full` | f=6 | soft | -0.0013 | 0.0050 | 00: +0.0002, 01: -0.0050, 01: -0.0022, 00: -0.0001, 00: +0.0006 |

## 5. 结论（按重算后的真实数字诚实报告）

- **6× 下 `T2 soft` 相对 `hard`**：5 片均值 F1 `0.3498` vs `0.3357`（Δ = +0.0141）；主要优势在于压制硬替换引发的误报爆炸（FP/min/cell `6.589 → 4.538`）及 `02.01` 单片的提升，而 4 外片均值差仅 `+0.0008`。
- **6× 下 `T1 const_blend`（`0.3527`）与 `T1 soft`（`0.3527`）同样具竞争力**；本诊断只说明固定融合前预测下的推理融合规则差异，不能替代各融合模式独立重训的因果对照。
- 删除原报告中“唯一稳健/证明”等过度断言；所有结论以上表重算数字为准。

## 6. 复现

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 spur_mpm/v2/scripts/run_r5_m1_fusion_diag.py --pred-cache-dir /ssd2/wjb/SPUR_MPM_v2_ssd2/r5_pred_cache_20261225/ky4 --ky 4 --max-frames 1600 --arms r5_t2_full,r5_t1_control --write-final
```
