# Phase 2 Neurofinder：Wave 1 汇总、功能验证流程与压力测试

> **历史 / 已被 R4-02 取代（HISTORICAL, superseded by R4）**：本文件为 2026-12-17/18 Phase 2 Wave 1 口径（含 R4-01 审计确认的 P0-1/P0-2/P0-3/P0-4 与 P1-1/P1-2/P1-3 缺陷（观测-参考输入耦合、归一化域校准口径、低光方差头 NLL 异常等））。仅作历史探索记录，**不得作为 R4 论文证据引用**；严格输入口径结论见 `reports/v2/r4_20261223/r4_02_reeval.md` 与 `r4_final_report.md`。


**核查日期：2026-12-17。范围：S1 跨实验室协议、ky=4、Wave 1；不是整个 Phase 2 全部完成。**

## 1. 结论先行

本轮支持的结论是：**相对常规 UNet，功能导向训练有助于保留钙瞬态事件；6× 合成低光专训改善了模型在压力条件下的部分功能指标，但不存在所有指标、所有实验室都领先的方法。**

不能把结果写成“已恢复真实神经放电”“CNR 更高证明功能更真实”“PG-DC 跨实验室全面获胜”或“90% 不确定性校准已通过”。简单插值仍是很强的对照；训练稳定性、归一化域区间与物理域指标不一致、困难外室数据的性能下降，均需保留。

### 完成了什么

- 16/16 个训练 run 结束，对应 14 个神经网络条件；原生 AD-PSIS 主组是三种子集成，其余神经条件一般为单种子。
- 5 部完整测试录像，共 **17,325 帧、1,729 个专家 ROI**；1 部同室新鼠，4 部外室录像来自 3 家外室。不是 5 家独立外室，也不是 1,729 个独立动物重复。
- 1× 有 19 个条件；4×、6×、10× 各有 10 个条件。总计 **245 个唯一“录像×方法×倍率”结果**，无重复 key、无缺失组合、无非有限预测记录。
- 每个模型在各测试倍率下使用同一既定 best 权重，没有因本次分析重训或按测试包挑权重。LP6 模型本来就在 Wave 1 中做过 6× 专训，不应把它们称为“从未低光训练的零样本模型”。
- 尚未完成／本轮不覆盖：Wave 2、LOLO、完整 ky=2/8 扫描、真正 SPARC 实现、独立 R3 复审通过。本次没有启动它们。

依据：[全量结果 JSON](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_neurofinder_results.json)、[原始汇总](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_neurofinder_results.md)、[本次来源清单](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/source_manifest.json)。

## 2. 原生 1×：事件收益存在，但不是全面领先

本节为**五部录像等权算术平均**。r、nRMSE 是先取包内全部 ROI 的中位数，再对五包求平均；F1 为每包全部 ROI 事件 TP/FP/FN 池化得到的 micro-F1，再对五包平均；近邻误差为包内近邻对的平均绝对相关偏移，再对五包平均。不是把所有 ROI、帧或实验室池化成一个统计量。下列数字未做显著性检验。

| 1× 方法 | 波形 r ↑ | 事件 F1 ↑ | nRMSE ↓ | 近邻绝对相关偏移 ↓ |
| --- | ---: | ---: | ---: | ---: |
| I0 PSIS 时空插值 | 0.8301 | **0.5423** | 0.5707 | **0.0357** |
| I0 + Gaussian PSIS | 0.8183 | 0.5129 | **0.5644** | 0.0372 |
| UNet PSIS | 0.8431 | 0.4885 | 0.8490 | 0.0733 |
| AD static | 0.8396 | 0.5445 | 0.5923 | 0.0860 |
| AD PSIS，ens3 | 0.8436 | 0.5414 | 0.5750 | 0.0798 |
| AD 去功能损失，单种子 | 0.8469 | 0.4882 | 0.6316 | 0.0826 |

- AD-PSIS 相对 UNet-PSIS 的 r 仅高约 **0.0005**，但事件 F1 高 **0.0529**；“r 差不多”并不等于事件保持也一样。
- 去功能损失后 F1 为 0.4882，低于完整主组 0.5414，而 r 反而略高。这与功能目标更偏向事件保持相符，但完整主组 ens3 对消融单种子并非严格等预算比较，不能单凭该差异作强因果或显著性结论。
- I0-PSIS 的 F1 与主方法相当，近邻偏移更小；Gaussian 的部分 CNR 和 nRMSE 也更好。因此不能说主方法超过所有解析基线。
- 当前功能数据中 PSIS 并未对所有模型、所有指标都优于 static；不应把 Phase 1 结构图像上的交错采样收益直接外推为功能结论。
- AD 主组平均匹配事件 onset 绝对误差约 **154.7 ms**，参考峰窗相对幅度误差均值 **0.4058**，有符号平均衰减 **0.2177**。onset 只统计匹配成功的事件，不能用低延迟掩盖漏检。

完整原生表：[18 个非参考条件](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/native_1x_table.md)。原始 Dense Ref 是直接返回稠密参考的上界，不是真正的 SPARC 重建；它的零误差 CNR 分母保护会产生巨大值，本次压力曲线将其排除。

## 3. 神经功能信号究竟如何验证

### 验证对象与参照物

验证的是：**从模拟稀疏行观测重建的钙成像电影，是否保留了原始稠密电影中的 ROI 荧光变化、钙瞬态和群体相关结构。**

专家标注提供的是细胞空间 ROI，不是事件／spike 真值。功能参照来自同一部自然含噪的稠密钙成像录像，经既定归一化与裁剪后用于比较；代码中的 clean/GT 命名不代表无噪真值。没有同步电生理、真实 spike 标注或独立的无噪电影。

```mermaid
flowchart LR
    A["按动物划分训练 / 验证 / 测试"] --> B["稠密电影 + 固定专家 ROI"]
    B --> C["25% 行观测：static 或 PSIS"]
    C --> D["固定 best 权重，全长分窗重建"]
    D --> E["反归一化、减暗底、正值化"]
    B --> E
    E --> F["逐 ROI 平均荧光 → P20 基线 → ΔF/F"]
    F --> G["波形 / 瞬态事件 / 幅值 / onset / 群体相关"]
    D --> H["另一路：归一化域 ROI 区间与经验覆盖"]
    B --> H
```

### 步骤 1：按鼠隔离，防止训练／测试泄漏

训练录像为 00.00、00.01、00.04、00.05、02.00，来自 3 只鼠。00.08 的前 1,600 帧用于验证／选参；同一录像第 1,700–3,335 帧用于校准，中间留 100 帧间隔。校准与验证**是同一只鼠、同一部录像的两个时间段**，不是独立动物校准集。

测试 02.01、01.00、01.01、03.00、04.00 来自另外 5 只鼠，训练／测试动物不重叠。00 与 02 属于训练来源实验室，因此 02.01 是同室新鼠；01、03、04 是外室。划分依据是实际 group/mouse ID，不能把元数据中统一的 animal="Mouse" 当作唯一动物 ID。

来源：[S1 划分清单](/ssd1/wjb/SPUR-MPM/cache_v2/splits/neurofinder_s1_crosslab.json)。当前训练／评估代码有对应的 1,600 / 1,700 帧硬编码；本次与清单一致，但将来改协议不能只改 manifest 而不检查实现。

### 步骤 2：固定 ROI，模拟稀疏行，再重建

static 固定保留每 4 行中的 1 行；PSIS 在时间上交错观测相位，行比例同为 25%。按录像使用观测域统计进行稳健归一化，区分组织 offset 与探测器暗底，归一化值裁剪到 [-0.2, 4]。

重建不做时间下采样。全长推理使用时间窗 64 帧、重叠 16 帧，空间 tile 192、重叠 32；最终在完整录像上计算功能指标。所有方法使用同一组专家 ROI；CNR 示例中的精选 ROI 也只能按参考片预选，不能看模型输出挑“好例子”。主功能统计使用全部 1,729 个 ROI，而非只用展示的 top-5。

### 步骤 3：在物理正荧光域提取迹线，计算 ΔF/F

主功能指标先做：

$$F_{\mathrm{phys}}(t,y,x)=\max\{x_{\mathrm{norm}}(t,y,x)\,s+o-b_0,\;0\},$$

再在每个专家 ROI 内逐帧取像素均值。这里 s 是录像归一化 scale，o 是组织 offset，b₀ 是探测器暗底；三者不能混淆。

每条迹线的基线是其自身全时间 P20：

$$F_{0,i}=P_{20}(F_i(t)),\qquad
\Delta F/F_i(t)=\frac{F_i(t)-F_{0,i}}{\max(|F_{0,i}|,\epsilon_{\mathrm{ROI}})},$$

$$\epsilon_{\mathrm{ROI}}=\max\{10^{-4},\;0.05\,\operatorname{median}_i |F_{0,i}|\}.$$

**参考和预测分别估计自己的 F₀**，不共用参考 F₀。这是当前实现的比较口径；并非在已知同一生物基线下直接比较绝对强度。没有进行 neuropil subtraction、动态背景回归或漂白建模。CNR 使用的背景环仅用于空间对比，不是已扣除神经纤维背景的功能迹线。

来源：[物理域迹线与 ΔF/F 实现](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/metrics/functional.py#L52-L139)、[正式评估调用](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L637-L658)。

### 步骤 4：波形、事件、幅度和时间分别验证

- **波形**：逐 ROI 的 Pearson r、cosine 和 nRMSE；nRMSE = RMSE(预测 ΔF/F, 参考 ΔF/F) / std(参考 ΔF/F)。r 对幅值尺度不敏感，因此 r 高并不保证幅值正确。
- **钙瞬态检测**：每条迹线各自估计 median 与下半分布 MAD；σ = max(1.4826×MAD, 10⁻⁶)，峰高阈值为 median+3σ，prominence 为 1.5σ，最小峰距约 0.35 s。预测／参考分别使用自身噪声阈值，因此检测本身也受平滑和噪声估计影响。
- **事件匹配**：按参考峰顺序找容差内最近的、尚未使用的预测峰，做一对一 greedy 匹配；每包全部 ROI 的 TP/FP/FN 池化为 precision、recall、F1。这是钙瞬态峰 F1，不是 spike F1，也不是神经元分割 F1。
- **容差量化**：名义容差 ±250 ms，实际采用 max(1, round(0.25×fps)) 帧。本次 8 Hz 为 ±250 ms，7.5 Hz 约 ±267 ms，6.75 Hz 约 ±296 ms；不是所有包都严格物理 ±250 ms。
- **峰幅误差**：在每个参考瞬态峰的容差窗口内找预测峰值，比较相对局部基线的幅度；包括绝对相对误差和有符号衰减。它不只对检测成功的峰计算，因此能补充 F1。
- **onset lag**：峰前局部 20% 上升幅度回溯得到 onset；仅对成功匹配的事件求 lag。它不是动作电位潜伏期，也不能代表所有漏检事件的时间误差。

来源：[瞬态检测与功能比较](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/metrics/functional.py#L142-L309)。

### 步骤 5：群体相关结构

对全部 ROI ΔF/F 计算两两 Pearson 相关矩阵。近邻按 ROI 质心距离 <30 μm 定义，比较预测与参考相关的差值；主表报告近邻平均绝对偏移，同时原 JSON 保留 signed 偏移、远邻偏移和矩阵误差。

绝对偏移同时惩罚“额外同步”和“丢失同步”，不能区分两者；它只是相关结构保真的代理，**不能直接证明光学串扰消除、真实功能连接或因果神经网络恢复**。本轮未在重建电影重新运行 Suite2p/CaImAn 做细胞发现／分割，也未用 CASCADE 或电生理验证放电。

### 步骤 6：区间覆盖与风险是独立审计，当前仍有口径缺口

校准段拟合 split-conformal 分位数，再在测试电影报告 ROI×timepoint 点级经验覆盖和按区间半宽排序的 risk–coverage / AURC。ROI 校准函数对**归一化电影**直接提取迹线、计算 ΔF/F，没有使用上面的物理逆变换；这与主功能指标不同。

ROI σ 还采用 sqrt(mean(pixel variance)) / |F₀| 一类启发式聚合，不是已建模像素协方差的严格 ROI 平均方差传播。原 JSON 行内 calibration 字段记录的是像素级校准对象，不能将其中 tau/q 不加区分地解释为 ROI 校准参数。

- 原生 AD 的经验 PICP 五包均值为 0.8710，但 03.00 仅 **0.7375**；平均值不能替代逐域审核。
- 6× LP6 PG 的 PICP 均值为 0.9427，Hard 为 0.9745。比 0.90 更高可能意味着过宽区间，不意味着一定更好。
- 校准来自单鼠单录像且存在时空相关和跨域分布变化，不能承诺每只鼠、每个 ROI、每条轨迹都覆盖 90%，也不能声称已具备严格跨实验室 conformal 保证。
- 当前只能称“**归一化域、ROI×时间点的经验覆盖**”。需要统一物理域、补区间宽度与校准诊断后，才能对生理 ΔF/F 区间作更强结论；本次仅指出缺口，没有悄悄修改口径或重跑。

来源：[ROI 校准／覆盖实现](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L228-L259)、[像素与 ROI 校准缓存分离](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L580-L609)。

## 4. 压力测试：如何构造、结果说明什么

### 模拟流程

1× 是原始电影，不重新生成噪声。4× / 6× / 10× 先在原始 ADU 域，对自然含噪电影做 Poisson–Gaussian 二次退化，然后沿用原录像的 normalization，最后做 25% 行采样、重建和同一套功能评估。参考始终是原来的稠密电影。

设 s=max(x−b₀,0)，f 为压力倍率，实际生成式为：

$$N\sim\operatorname{Poisson}\!\left(\frac{s}{\alpha f}\right),\qquad
x_f=b_0+\alpha fN+\epsilon,\qquad
\epsilon\sim\mathcal N(0,\sigma_r^2 f^2).$$

输出重新映射回原 ADU 强度尺度；这不是简单把图像除以 f。PG-DC 使用相应倍率及归一化尺度转换后的噪声参数。同包同倍率的所有方法共享同一退化输入，seed 固定为 20261209。跨倍率复用 seed 不等于同一批光子的严格嵌套抽稀。

**这是受控合成鲁棒性实验，不是独立真实低光采集；底图本身已有噪声，不是从无噪潜在光子率生成的完整采集模型。** Gaussian 只在验证片前 1,600 帧选 σ，不看测试片、不逐压力倍率重新寻优。

来源：[低光子生成器](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/data/func_dataset.py#L138-L179)、[正式压力输入与参数](/ssd1/wjb/SPUR-MPM/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L512-L530)。

### 全部五包的 6× 对比

| 方法 | r ↑ | 事件 F1 ↑ | nRMSE ↓ | 近邻绝对偏移 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Gaussian PSIS | 0.5436 | 0.3465 | 1.6115 | 0.1859 |
| 原生训练 AD，ens3 | 0.5329 | 0.3271 | 2.9289 | 0.1972 |
| LP6 UNet | **0.6849** | 0.3133 | 2.3047 | 0.1254 |
| LP6 PG-DC | 0.6386 | **0.3720** | **0.8023** | **0.1126** |
| LP6 Hard-DC | 0.6591 | 0.3584 | 0.9788 | 0.1213 |
| LP6 No-DC | 0.6543 | 0.3354 | 0.8044 | 0.1834 |

- 原生模型直接遇到强压力会明显退化，不能把原生高 r 当成低光泛化已解决。
- 6× PG 相对 LP6 UNet 的五包均值 F1 高 0.0586；PG 在 4/5 包的 F1 更高，但在 0/5 包的 r 更高。说明事件检出与波形相关排名不同。
- 五包平均 nRMSE 从 UNet 的 2.3047 降至 PG 的 0.8023，约低 65.2%；**这一幅度主要受 02.01 的 UNet nRMSE=8.4403 影响**。PG 的 nRMSE 实际只在 2/5 包更低，不能写成普遍幅值优势。
- 6× 四包外室均值：PG nRMSE=0.8019，UNet=0.7708，PG 略差；事件 F1 仍为 PG 0.3630 对 UNet 0.3094。PG 对 Hard 的 F1 则是 0.3630 对 0.3654，并不领先。
- 10× 五包均值仍有相同权衡：PG F1=0.3372，高于 UNet 的 0.2875；UNet r=0.6247，高于 PG 的 0.5780；No-DC nRMSE=0.8655，略低于 PG 的 0.8833。只列四包外室时 Hard 的 F1 0.3330 又略高于 PG 的 0.3264。
- CNR_error 也不是 PG 全胜：6× / 10× No-DC 分别 5.9861 / 5.5211，高于 PG 的 5.9128 / 5.2620。CNR 使用归一化域迹线及独立 ΔF/F 分母保护，不可与主功能 nRMSE 当成同一个指标的倒数。

本次新增了四张解释性图，均附 CSV / 数值表，包含浅色与深色版本；不覆盖原正式四图。

### 图 A：训练条件与压力倍率

![训练条件与六个压力指标](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/pressure_training_regimes.png)

### 图 B：6× 专训中的 DC 权衡

![四种低光专训条件](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/pressure_dc_tradeoffs.png)

### 图 C：每部录像，不隐藏困难域

![跨实验室逐录像表现](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/crosslab_per_movie.png)

### 图 D：五包总体与仅外室四包的敏感性

![聚合敏感性](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/aggregation_sensitivity/aggregation_sensitivity.png)

## 5. 跨实验室差异：03.00 是不能略去的负结果

| 录像 | 实验室 / 指示剂 | 帧数 | ROI | 原生 AD r | 原生 AD F1 | 归一化域经验 PICP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 02.01 | Svoboda / GCaMP6s，同室新鼠 | 8000 | 178 | 0.9061 | 0.5845 | 0.8563 |
| 01.00 | Hausser / GCaMP6s | 2250 | 345 | 0.8482 | 0.4856 | 0.8823 |
| 01.01 | Hausser / GCaMP6s | 1825 | 350 | 0.9351 | 0.5223 | 0.9542 |
| 03.00 | Losonczy / CA1 / GCaMP6f | 2250 | 621 | **0.6265** | 0.4727 | **0.7375** |
| 04.00 | Harvey / GCaMP6s | 3000 | 235 | 0.9019 | 0.6420 | 0.9247 |

03.00 在 6× PG 下 r=0.2313、F1=0.2140；10× 时 r=0.1708、F1=0.1654，均低于同包 LP6 UNet 的对应结果。它同时涉及脑区、指示剂、成像参数和实验室变化，当前设计无法将退化原因归于其中某一个因素。

另外，1,729 个 ROI 中 03.00 占 621 个；本报告采用录像等权，若改成 ROI 池化或实验室等权，数字可能改变。Hausser 有两包，其他实验室各一包，录像等权也不等于实验室等权。补充外室均值和跨包中位数只作敏感性检查，不取代原口径，也不删除表现较差的包。

## 6. 训练与不确定性的警告

- LP6 No-DC 末次 update=4000 的验证 loss / PSNR / NLL 非有限；实际使用按既定验证规则选出的 update=400 best。不能称 16 个 run 全部训练健康。
- LP6 PG-DC 末次验证 NLL 约 25,695；选中的 update=800 best 本身 NLL 仍约 **14,200.7**。finite 权重和 finite 预测只表明推理能完成，不表明方差学习或概率模型正常。
- 原生 AD 三种子 best 均为 update=400；训练跑到 4000 不等于最终用 4000 步权重，也不能仅据此判断过拟合机制。
- 当前仅主组有三种子集成，消融和多数对照没有重复种子；5 个测试动物也不足以支持强显著性或广泛人群外推。

**建议的下一科研动作是独立 R3 复审和方法口径修整，不是未经批准直接放大训练矩阵。**优先核查物理域／归一化域的一致性、低光 PG 方差头的异常 NLL、逐域区间宽度与覆盖，以及等预算的主组／消融比较；需要补实验的部分另行决策。本次未执行任何新训练、评估推理或对外发布。

## 7. 交付物与复现

- [压力测试三页 PDF：图 A–C](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/pressure_comparison.pdf)
- [聚合敏感性 PDF：图 D](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/aggregation_sensitivity/aggregation_sensitivity.pdf)
- [1/4/6/10× 数值表与逐录像压力表](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/pressure_tables.md)
- [24 条六方法压力汇总 CSV](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/pressure_summary.csv)
- [245 条逐录像指标 CSV](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/per_movie_metrics.csv)
- [49 条方法×倍率汇总 CSV](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/summary_by_arm_factor.csv)
- [外室均值／跨包中位数敏感性表](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/aggregation_sensitivity/aggregation_sensitivity.md)
- [72 条敏感性汇总 CSV](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/aggregation_sensitivity/aggregation_sensitivity.csv)
- [CPU 静态分析生成脚本](/ssd1/wjb/SPUR-MPM/reports/v2/phase2_wave1_analysis_20261217/build_analysis.py)

源结果 SHA-256：`f69efa5cbac5c51f3fbbce45fb89cf145b2c6c2cfb1fc65d40037fb52ef8e418`。脚本只读取 JSON，不加载权重、不导入训练代码、不用 GPU；输出目录存在则拒绝覆盖。复现时指定两个尚不存在的新输出目录即可，第二次增加 `--sensitivity-only`。浅色／深色图均由相同数据生成，色板已运行验证，线型与标记提供非颜色编码。

原正式图仍保留：[空间 / CNR](/ssd1/wjb/SPUR-MPM/figures/v2/phase2_neurofinder/fig1_spatial_cnr.png)、[功能保真](/ssd1/wjb/SPUR-MPM/figures/v2/phase2_neurofinder/fig2_functional_fidelity.png)、[原压力图](/ssd1/wjb/SPUR-MPM/figures/v2/phase2_neurofinder/fig3_low_photon_pgdc.png)、[原覆盖图](/ssd1/wjb/SPUR-MPM/figures/v2/phase2_neurofinder/fig4_ucalib_coverage.png)。本次独立补图用于把多指标权衡和负结果讲清楚，不替换原始评估记录。
