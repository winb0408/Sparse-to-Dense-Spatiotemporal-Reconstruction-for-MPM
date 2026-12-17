# Phase 1 图册与原图索引

整理日期：2026-12-13。仅整理既有 Phase 1 图，不重绘图、不重跑评估；排除 Phase 2 与 Phase 3。

## 成品

- [可编辑 PPT：8 页，每页 1 张完整原图](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_figure_atlas/Phase1_Figure_Atlas_ZH.pptx)
- [PDF：同版式，便于浏览和分享](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_figure_atlas/Phase1_Figure_Atlas_ZH.pdf)
- [图源、图注、文件哈希及版本清单](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_figure_atlas/figure_manifest.json)

PPT 保留原图像素，标题和说明可编辑；原图内部英文标签未改写。没有新增封面或无图页，页码与下方清单一一对应。复杂多面板图可放大查看。

## 原图在哪里

- [Dryad 3P：4 张主图](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_dryad_3p)
- [MiniVess：3 张主图](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_minivess)
- [CNR / R2 闭环：规范汇总图与诊断图](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2)

## 按页查看

### 01 · 多深度重建：外观恢复，但 AD 与 UNet 接近

**一句话：** 25% 采样下，3D 网络可恢复浅、中、深层血管外观；现有结果不支持 AD 全面优于 UNet。

**解读限制：** 这是选定未见样本的定性展示；不同深度使用各自色阶，不能按亮度直接比较跨深度信号。

原图：[figures/v2/phase1_dryad_3p/fig1_dryad_3p_xy_multidepth_comparison.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_dryad_3p/fig1_dryad_3p_xy_multidepth_comparison.png)

结果依据：[reports/v2/phase1_dryad_3p_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_dryad_3p_results.md)

### 02 · 残差图：定位条纹与局部重建误差

**一句话：** 统一色标的绝对残差揭示条纹与局部偏差；AD、UNet 及不同 DC 版本间的差别较小。

**解读限制：** 稠密参考本身含观测噪声，|预测−参考| 不等于无噪声真值误差；需与结构指标共同解读。

原图：[figures/v2/phase1_dryad_3p/fig1b_dryad_3p_residual_error_maps.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_dryad_3p/fig1b_dryad_3p_residual_error_maps.png)

结果依据：[reports/v2/phase1_dryad_3p_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_dryad_3p_results.md)

### 03 · 交错 Y–Z 采样：减少整层空缺，增益仍有限

**一句话：** 相同 25% 预算下，交错采样改善网络的跨层恢复；UNet 与 AD 的 Missing PSNR 增益均约 0.2 dB。

**解读限制：** 增益并非对所有方法或指标都成立：插值基线和自动拓扑代理未同步改善；本图为单例正交视图。

原图：[figures/v2/phase1_dryad_3p/fig2_dryad_3p_yz_staggered_vs_static.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_dryad_3p/fig2_dryad_3p_yz_staggered_vs_static.png)

结果依据：[reports/v2/phase1_dryad_3p_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_dryad_3p_results.md)

### 04 · 风险排序有用，前景覆盖仍然不足

**一句话：** 不确定性可用于选择性风险排序，深层重建仍退化；R2 闭环的前景 PICP@90% 为 79.45%。

**解读限制：** 版本提示：原图保留主评估旧口径，不能照搬图内 Gate 3 结论；最终分层数值以 R2 闭环报告为准，前景覆盖低于 86% 下限。

原图：[figures/v2/phase1_dryad_3p/fig3_dryad_3p_ucalib_and_depth_profile.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_dryad_3p/fig3_dryad_3p_ucalib_and_depth_profile.png)

结果依据：[reports/v2/phase1_dryad_3p_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_dryad_3p_results.md)

最终分层数值：[reports/v2/phase1_cnr_r2_closure.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_cnr_r2_closure.md)

### 05 · 专家 GT 对照：保留血管，也暴露漏检与误检

**一句话：** 重建图与专家 3D 血管标注的叠加，能直观看到结构恢复以及残留的漏检、误检和管径偏差。

**解读限制：** 本图只展示两个测试体积及局部 ROI；总体结论应结合下一页的 70 例、五折统计，而非凭展示样本下结论。

原图：[figures/v2/phase1_minivess/fig1_minivess_xy_pseudocolor_and_gt_topology.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_minivess/fig1_minivess_xy_pseudocolor_and_gt_topology.png)

结果依据：[reports/v2/phase1_minivess_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_minivess_results.md)

### 06 · 交错采样收益更明确，AD 未在拓扑上全面领先

**一句话：** 交错 UNet 相对静态方案同时改善像素与拓扑指标；AD 集成的 PSNR 略高，但 Dice / clDice 并非全面最优。

**解读限制：** 原始拓扑损失曾损害保真；FrozenSeg 方案也存在指标间权衡。图中均值与标准差不能解释为统计显著性检验。

原图：[figures/v2/phase1_minivess/fig2_minivess_gate1_summary.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_minivess/fig2_minivess_gate1_summary.png)

结果依据：[reports/v2/phase1_minivess_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_minivess_results.md)

### 07 · 不确定性有排序价值，但不等于校准已通过

**一句话：** 局部不确定性与误差具有排序关系；R2 闭环前景 PICP@90% 为 85.06%，仍低于 86% 下限。

**解读限制：** 版本提示：图内分层数值来自较早主评估；R2 闭环给出更新值。总体覆盖接近 90% 不能掩盖前景覆盖不足。

原图：[figures/v2/phase1_minivess/fig3_minivess_ucalib_pseudocolor_and_audit.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_minivess/fig3_minivess_ucalib_pseudocolor_and_audit.png)

结果依据：[reports/v2/phase1_minivess_results.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_minivess_results.md)

最终分层数值：[reports/v2/phase1_cnr_r2_closure.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_cnr_r2_closure.md)

### 08 · CNR 存在权衡：对比度提高不等于保真更好

**一句话：** 图中背景 σ CNR 中位数：MiniVess 的 AD 略高于 UNet，Dryad 两者均未超过 Gaussian；不能概括为全面领先。

**解读限制：** 此图画样本中位数，报告另给均值 ± SD；MiniVess pooled CNR 均值为 Gaussian 1.9441 > AD 1.8133。CNR 必须与残差、拓扑及锐度共同解释。

原图：[figures/v2/phase1_cnr_r2/fig_phase1_vessel_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/fig_phase1_vessel_cnr.png)

结果依据：[reports/v2/phase1_cnr_r2_closure.md](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_cnr_r2_closure.md)

## 统计与版本：阅读时必须区分

- 本册是既有结果的整理，不是重新评估或新一轮科学复审；不改原图、不改训练、评估或作图代码。
- Dryad 的参考为稠密 3P 观测栈，不是无噪声真值；MiniVess 的拓扑对照采用专家血管标注和冻结分割评估。
- 两张不确定性主图来自较早主评估版本，图内旧数值与 R2 闭环不完全一致。页内中文补注明确以闭环报告为准，不把原图内的 Gate 字样作为最终通过声明。
- R2 闭环 AD 集成 PICP@90%：Dryad 全体 0.8774、前景 0.7945、背景 0.8912；MiniVess 全体 0.8975、前景 0.8506、背景 0.8538。前景均未达到原计划的 0.86 下限。分层定义与校准分组仍应在正式复审中核查。
- CNR 汇总图先在体积内对有效切片取中位数，再对测试体积取中位数；闭环 Markdown 则报告逐体积均值 ± SD。两者不能混用。
- CNR 提升可能来自平滑或背景方差下降，不能独立证明结构、生物保真或拓扑改善。MiniVess pooled CNR 均值：Gaussian 1.9441，高于 AD 1.8133；Dryad background-σ CNR 均值：UNet 2.7705，略高于 AD 2.7559。负结果保留。
- 图内均值 ± SD 不代表做过统计显著性检验；未在本次整理中新增任何显著性声明。

## 未收进正文的图

为避免同一信息重复、或把单例诊断误当总体结果，以下图仅在索引中登记。原文件均保留，没有删除。

### 8 张末折 / 单样本诊断图

单臂 CNR 文件在每折以同名覆盖，另一个模型栏位为空；coverage 图还只取该折首个测试样本。它们不是跨折总体统计，正文使用完整合并 CNR 图替代。

- [dryad_3p_ad_recon_staggered_pg_ens3_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad_3p_ad_recon_staggered_pg_ens3_cnr.png)
- [dryad_3p_ad_recon_staggered_pg_ens3_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad_3p_ad_recon_staggered_pg_ens3_coverage.png)
- [dryad_3p_unet3d_l1_staggered_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad_3p_unet3d_l1_staggered_cnr.png)
- [dryad_3p_unet3d_l1_staggered_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad_3p_unet3d_l1_staggered_coverage.png)
- [minivess_ad_recon_staggered_notopo_ens3_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess_ad_recon_staggered_notopo_ens3_cnr.png)
- [minivess_ad_recon_staggered_notopo_ens3_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess_ad_recon_staggered_notopo_ens3_coverage.png)
- [minivess_unet3d_l1_staggered_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess_unet3d_l1_staggered_cnr.png)
- [minivess_unet3d_l1_staggered_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess_unet3d_l1_staggered_coverage.png)

### 10 张历史版本 / 旧命名空间图

以下子目录内版本早于根目录规范输出，部分 coverage 文件与根目录字节相同；不重复收录。

- [dryad/dryad_3p_ad_recon_staggered_pg_ens3_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad/dryad_3p_ad_recon_staggered_pg_ens3_cnr.png)
- [dryad/dryad_3p_ad_recon_staggered_pg_ens3_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad/dryad_3p_ad_recon_staggered_pg_ens3_coverage.png)
- [dryad/dryad_3p_unet3d_l1_staggered_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad/dryad_3p_unet3d_l1_staggered_cnr.png)
- [dryad/dryad_3p_unet3d_l1_staggered_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad/dryad_3p_unet3d_l1_staggered_coverage.png)
- [dryad/fig_phase1_vessel_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/dryad/fig_phase1_vessel_cnr.png)
- [minivess/fig_phase1_vessel_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess/fig_phase1_vessel_cnr.png)
- [minivess/minivess_ad_recon_staggered_notopo_ens3_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess/minivess_ad_recon_staggered_notopo_ens3_cnr.png)
- [minivess/minivess_ad_recon_staggered_notopo_ens3_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess/minivess_ad_recon_staggered_notopo_ens3_coverage.png)
- [minivess/minivess_unet3d_l1_staggered_cnr.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess/minivess_unet3d_l1_staggered_cnr.png)
- [minivess/minivess_unet3d_l1_staggered_coverage.png](/ssd1/wjb/SPUR-MPM/figures/v2/phase1_cnr_r2/minivess/minivess_unet3d_l1_staggered_coverage.png)

## 主要结果报告

- [Dryad 3P 主结果](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_dryad_3p_results.md)
- [MiniVess 主结果](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_minivess_results.md)
- [CNR / R2 最终闭环](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_cnr_r2_closure.md)

## 可复现性

清单登记每张源 PNG 的大小、尺寸、修改时间和 SHA-256。PPT 内嵌全部图像，可脱离原始目录打开。PDF 用 LibreOffice 从同一 PPT 导出。

生成脚本：[build_phase1_figure_atlas.py](/ssd1/wjb/SPUR-MPM/reports/v2/phase1_figure_atlas/build_phase1_figure_atlas.py)。依赖：python-pptx、Pillow；PDF 导出依赖 LibreOffice。
