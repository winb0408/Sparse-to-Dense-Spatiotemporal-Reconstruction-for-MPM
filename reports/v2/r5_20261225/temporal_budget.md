# R5 P2｜时间预算回放（ky=4，1× / 6×，统一 `[0, 1600)` 主评估窗）

同总扫描行数、同真实时长：`sparse_every_frame`（每帧 1/4 行，PSIS）vs `dense_every_fourth`（每 4 帧 1 全帧，4 起点等权，线性 / PCHIP 时间插值）。
统一有效边界 `[3, 1597)` 与 Q0 锁定的 `build_raw_adu_reference_catalog` 原始 ADU 参考事件目录（`catalog_sha256` 逐行记录）；所有臂统一在物理荧光 ΔF/F 域计算峰幅误差，`match_events_optimal` 一对一匹配，Onset lag 已按 `1000/fps` 换算为真实毫秒。

| split | 录像 | 倍率 | 方法族 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err (ΔF/F) | All-ref peak err (ΔF/F) | Pearson r |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 00.08 | 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.3059 | 0.2822 | 0.3340 | 2.4917 | 185.3801 | 0.2644 | 0.4034 | 0.5574 |
| dev | 00.08 | 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.2863 | 0.3772 | 0.2307 | 1.1170 | 197.2904 | 0.3400 | 0.6099 | 0.4916 |
| dev | 00.08 | 1x | dense_every_fourth | dense_every_fourth | linear | 0.4477 | 0.6962 | 0.3299 | 0.4222 | 198.3422 | 0.5754 | 0.7155 | 0.6838 |
| dev | 00.08 | 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4527 | 0.6960 | 0.3354 | 0.4296 | 193.7765 | 0.5410 | 0.7014 | 0.6622 |
| dev | 00.08 | 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.0956 | 0.0572 | 0.2899 | 14.0038 | 243.8390 | 2.2198 | 0.8993 | 0.1814 |
| dev | 00.08 | 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.1093 | 0.0967 | 0.1258 | 3.4465 | 239.1304 | 1.2470 | 0.6573 | 0.1747 |
| dev | 00.08 | 6x | dense_every_fourth | dense_every_fourth | linear | 0.1580 | 0.2423 | 0.1172 | 1.0746 | 242.1429 | 0.3455 | 0.6218 | 0.2909 |
| dev | 00.08 | 6x | dense_every_fourth | dense_every_fourth | pchip | 0.1547 | 0.2576 | 0.1106 | 0.9342 | 227.4104 | 0.3682 | 0.6117 | 0.2793 |
| test | 02.01 | 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.5351 | 0.5780 | 0.4981 | 2.0808 | 158.0861 | 0.2678 | 0.4028 | 0.8945 |
| test | 02.01 | 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.4174 | 0.7013 | 0.2971 | 0.7241 | 167.5373 | 0.3487 | 0.6068 | 0.8990 |
| test | 02.01 | 1x | dense_every_fourth | dense_every_fourth | linear | 0.4145 | 0.8933 | 0.2699 | 0.1844 | 160.7338 | 0.4970 | 0.7112 | 0.9364 |
| test | 02.01 | 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4378 | 0.9071 | 0.2885 | 0.1692 | 161.2449 | 0.4677 | 0.6984 | 0.9343 |
| test | 02.01 | 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.2652 | 0.1738 | 0.5590 | 15.2070 | 226.4014 | 2.3163 | 1.1049 | 0.5275 |
| test | 02.01 | 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.3069 | 0.2878 | 0.3287 | 4.6557 | 219.9865 | 1.2221 | 0.7422 | 0.6127 |
| test | 02.01 | 6x | dense_every_fourth | dense_every_fourth | linear | 0.3469 | 0.5242 | 0.2592 | 1.3466 | 217.3603 | 0.3837 | 0.6069 | 0.7935 |
| test | 02.01 | 6x | dense_every_fourth | dense_every_fourth | pchip | 0.3550 | 0.5287 | 0.2672 | 1.3635 | 216.6759 | 0.4084 | 0.6048 | 0.7819 |
| test | 01.00 | 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.5154 | 0.5438 | 0.4899 | 1.5286 | 176.7999 | 0.2788 | 0.3761 | 0.8371 |
| test | 01.00 | 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.3860 | 0.6300 | 0.2783 | 0.6080 | 201.1067 | 0.3435 | 0.5835 | 0.8319 |
| test | 01.00 | 1x | dense_every_fourth | dense_every_fourth | linear | 0.3829 | 0.8672 | 0.2457 | 0.1399 | 192.3008 | 0.5824 | 0.7228 | 0.8907 |
| test | 01.00 | 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4007 | 0.8961 | 0.2580 | 0.1113 | 186.4166 | 0.5603 | 0.7162 | 0.8846 |
| test | 01.00 | 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.3217 | 0.2774 | 0.3828 | 3.7093 | 229.5785 | 1.3203 | 0.7013 | 0.5550 |
| test | 01.00 | 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.3083 | 0.3805 | 0.2591 | 1.5695 | 230.1075 | 0.5892 | 0.5644 | 0.6164 |
| test | 01.00 | 6x | dense_every_fourth | dense_every_fourth | linear | 0.3407 | 0.6214 | 0.2347 | 0.5319 | 225.6795 | 0.3692 | 0.6534 | 0.7949 |
| test | 01.00 | 6x | dense_every_fourth | dense_every_fourth | pchip | 0.3531 | 0.6372 | 0.2442 | 0.5172 | 228.1081 | 0.3552 | 0.6445 | 0.7820 |
| test | 01.01 | 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.5414 | 0.5987 | 0.4942 | 2.0399 | 188.0378 | 0.2823 | 0.3922 | 0.9026 |
| test | 01.01 | 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.4053 | 0.6806 | 0.2885 | 0.8340 | 201.7854 | 0.3344 | 0.5971 | 0.9079 |
| test | 01.01 | 1x | dense_every_fourth | dense_every_fourth | linear | 0.4007 | 0.8763 | 0.2597 | 0.2258 | 199.2940 | 0.5859 | 0.7447 | 0.9419 |
| test | 01.01 | 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4163 | 0.8905 | 0.2716 | 0.2057 | 198.4571 | 0.5561 | 0.7350 | 0.9399 |
| test | 01.01 | 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.4288 | 0.4435 | 0.4151 | 3.2070 | 229.6834 | 1.0997 | 0.6482 | 0.7259 |
| test | 01.01 | 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.3697 | 0.5484 | 0.2788 | 1.4140 | 229.7792 | 0.4759 | 0.5670 | 0.7862 |
| test | 01.01 | 6x | dense_every_fourth | dense_every_fourth | linear | 0.3629 | 0.7281 | 0.2417 | 0.5557 | 222.8004 | 0.4096 | 0.6785 | 0.8977 |
| test | 01.01 | 6x | dense_every_fourth | dense_every_fourth | pchip | 0.3772 | 0.7358 | 0.2536 | 0.5606 | 220.6612 | 0.3817 | 0.6660 | 0.8915 |
| test | 03.00 | 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.4656 | 0.5694 | 0.3938 | 1.1261 | 137.0370 | 0.2397 | 0.3525 | 0.6460 |
| test | 03.00 | 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.4053 | 0.6543 | 0.2935 | 0.5864 | 160.0328 | 0.4142 | 0.5912 | 0.5916 |
| test | 03.00 | 1x | dense_every_fourth | dense_every_fourth | linear | 0.4778 | 0.8393 | 0.3339 | 0.2418 | 179.9376 | 0.5836 | 0.7148 | 0.7261 |
| test | 03.00 | 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4873 | 0.8386 | 0.3434 | 0.2500 | 174.3087 | 0.5459 | 0.6982 | 0.7102 |
| test | 03.00 | 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.2160 | 0.2370 | 0.1983 | 2.4144 | 187.0707 | 0.7802 | 0.5191 | 0.3102 |
| test | 03.00 | 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.1970 | 0.3414 | 0.1385 | 1.0101 | 189.9306 | 0.4553 | 0.5354 | 0.3027 |
| test | 03.00 | 6x | dense_every_fourth | dense_every_fourth | linear | 0.2824 | 0.6102 | 0.1837 | 0.4437 | 199.3019 | 0.4761 | 0.6969 | 0.4579 |
| test | 03.00 | 6x | dense_every_fourth | dense_every_fourth | pchip | 0.2902 | 0.6248 | 0.1890 | 0.4291 | 190.8397 | 0.4128 | 0.6797 | 0.4435 |
| test | 04.00 | 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.6249 | 0.6569 | 0.5958 | 1.1396 | 129.1341 | 0.2081 | 0.3097 | 0.8863 |
| test | 04.00 | 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.6208 | 0.8173 | 0.5004 | 0.4098 | 135.3873 | 0.3256 | 0.4805 | 0.8761 |
| test | 04.00 | 1x | dense_every_fourth | dense_every_fourth | linear | 0.6678 | 0.9257 | 0.5223 | 0.1535 | 142.2859 | 0.4001 | 0.5387 | 0.9035 |
| test | 04.00 | 1x | dense_every_fourth | dense_every_fourth | pchip | 0.6886 | 0.9270 | 0.5477 | 0.1579 | 140.7208 | 0.3595 | 0.5109 | 0.9010 |
| test | 04.00 | 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.4342 | 0.4563 | 0.4142 | 1.8077 | 199.0444 | 0.5471 | 0.4350 | 0.6461 |
| test | 04.00 | 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.4432 | 0.6370 | 0.3398 | 0.7093 | 179.2966 | 0.3022 | 0.4473 | 0.7039 |
| test | 04.00 | 6x | dense_every_fourth | dense_every_fourth | linear | 0.5604 | 0.8228 | 0.4249 | 0.3352 | 154.0164 | 0.3334 | 0.5193 | 0.8300 |
| test | 04.00 | 6x | dense_every_fourth | dense_every_fourth | pchip | 0.5772 | 0.8403 | 0.4396 | 0.3060 | 152.8244 | 0.2902 | 0.4927 | 0.8224 |

## 汇总表（5 测试片等权 / 4 外室 / 实验室等权）

汇总口径：先按片计算指标，再对录像等权平均；实验室等权先对 `01.00/01.01`（同属 Hausser UCL）取片均值，再对 4 个实验室（Svoboda / Hausser(UCL) / Losonczy(Columbia) / Harvey(Harvard)）等权。`Matched peak err` 与 `All-ref peak err` 为无量纲 ΔF/F 相对误差，`Onset lag` 为真实毫秒。

### 5 测试片等权

| 倍率 | 方法族 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err | All-ref peak err | Pearson r |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.4469 | 0.6967 | 0.3316 | 0.6325 | 173.1699 | 0.3533 | 0.5718 | 0.8213 |
| 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.5365 | 0.5894 | 0.4943 | 1.5830 | 157.8190 | 0.2553 | 0.3667 | 0.8333 |
| 1x | dense_every_fourth | dense_every_fourth | linear | 0.4687 | 0.8804 | 0.3263 | 0.1891 | 174.9104 | 0.5298 | 0.6865 | 0.8797 |
| 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4861 | 0.8919 | 0.3419 | 0.1788 | 172.2296 | 0.4979 | 0.6717 | 0.8740 |
| 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.3250 | 0.4390 | 0.2690 | 1.8717 | 209.8201 | 0.6090 | 0.5713 | 0.6044 |
| 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.3332 | 0.3176 | 0.3939 | 5.2691 | 214.3557 | 1.2127 | 0.6817 | 0.5529 |
| 6x | dense_every_fourth | dense_every_fourth | linear | 0.3786 | 0.6613 | 0.2688 | 0.6426 | 203.8317 | 0.3944 | 0.6310 | 0.7548 |
| 6x | dense_every_fourth | dense_every_fourth | pchip | 0.3905 | 0.6734 | 0.2787 | 0.6353 | 201.8219 | 0.3697 | 0.6175 | 0.7442 |

### 4 外室均值

| 倍率 | 方法族 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err | All-ref peak err | Pearson r |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.4543 | 0.6955 | 0.3402 | 0.6096 | 174.5781 | 0.3544 | 0.5631 | 0.8019 |
| 1x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.5368 | 0.5922 | 0.4934 | 1.4585 | 157.7522 | 0.2522 | 0.3576 | 0.8180 |
| 1x | dense_every_fourth | dense_every_fourth | linear | 0.4823 | 0.8771 | 0.3404 | 0.1903 | 178.4546 | 0.5380 | 0.6803 | 0.8656 |
| 1x | dense_every_fourth | dense_every_fourth | pchip | 0.4982 | 0.8881 | 0.3552 | 0.1812 | 174.9758 | 0.5054 | 0.6651 | 0.8589 |
| 6x | sparse_every_frame | I0_gauss_psis | gauss_sigma0.8 | 0.3296 | 0.4768 | 0.2541 | 1.1757 | 207.2785 | 0.4557 | 0.5285 | 0.6023 |
| 6x | sparse_every_frame | I0_psis_st | temporal_blend0.5 | 0.3502 | 0.3536 | 0.3526 | 2.7846 | 211.3443 | 0.9368 | 0.5759 | 0.5593 |
| 6x | dense_every_fourth | dense_every_fourth | linear | 0.3866 | 0.6956 | 0.2712 | 0.4666 | 200.4495 | 0.3971 | 0.6370 | 0.7451 |
| 6x | dense_every_fourth | dense_every_fourth | pchip | 0.3994 | 0.7095 | 0.2816 | 0.4532 | 198.1083 | 0.3600 | 0.6207 | 0.7348 |

### 实验室等权均值（4 实验室等权）

| 倍率 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err | All-ref peak err | Pearson r |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | I0_gauss_psis | gauss_sigma0.8 | 0.4598 | 0.7071 | 0.3436 | 0.6103 | 166.1009 | 0.3568 | 0.5672 | 0.8091 |
| 1x | I0_psis_st | temporal_blend0.5 | 0.5385 | 0.5939 | 0.4949 | 1.5327 | 151.6690 | 0.2490 | 0.3623 | 0.8242 |
| 1x | dense_every_fourth | linear | 0.4880 | 0.8825 | 0.3447 | 0.1907 | 169.6887 | 0.5162 | 0.6746 | 0.8706 |
| 1x | dense_every_fourth | pchip | 0.5055 | 0.8915 | 0.3611 | 0.1839 | 167.1778 | 0.4828 | 0.6583 | 0.8644 |
| 6x | I0_gauss_psis | gauss_sigma0.8 | 0.3215 | 0.4327 | 0.2690 | 1.9667 | 204.7893 | 0.6281 | 0.5727 | 0.5802 |
| 6x | I0_psis_st | temporal_blend0.5 | 0.3227 | 0.3069 | 0.3926 | 5.7218 | 210.5369 | 1.2134 | 0.6834 | 0.5311 |
| 6x | dense_every_fourth | linear | 0.3854 | 0.6580 | 0.2765 | 0.6673 | 198.7296 | 0.3957 | 0.6223 | 0.7319 |
| 6x | dense_every_fourth | pchip | 0.3969 | 0.6701 | 0.2862 | 0.6594 | 196.1812 | 0.3700 | 0.6081 | 0.7211 |

## 每片实测扫描行数核账（统一主评估窗）

同一有效窗内单次 `sparse_every_frame`（按真实 PSIS 掩码逐帧计数）与单次 `dense_every_fourth`（4 起点全帧扫描行数的等权均值）总扫描行数严格匹配（约 25%）；`03.00` 的 `H=498` 按实测掩码行数核账。

| split | 录像 | H×W | 有效帧数 | sparse 总行数 | dense 单次均行数 | 每行比例 | 4 起点等权 |
|---|---|---|---:|---:|---:|---:|---|
| dev | 00.08 | 512×512 | 1594 | 204032 | 204032 | 0.2500 | 是 |
| test | 02.01 | 512×512 | 1594 | 204032 | 204032 | 0.2500 | 是 |
| test | 01.00 | 512×512 | 1594 | 204032 | 204032 | 0.2500 | 是 |
| test | 01.01 | 512×512 | 1594 | 204032 | 204032 | 0.2500 | 是 |
| test | 03.00 | 498×490 | 1594 | 198453 | 198453 | 0.2500 | 是 |
| test | 04.00 | 512×512 | 1594 | 204032 | 204032 | 0.2500 | 是 |

说明：`03.00` 实测 `H=498, W=490`，`498/4=124.5` 行/帧；本窗口内实测 PSIS `sparse_every_frame` 扫描 198453 行，`dense_every_fourth` 单次均值 198453 行（二者差 0 行，源自帧数/行高模 4 余数）。
