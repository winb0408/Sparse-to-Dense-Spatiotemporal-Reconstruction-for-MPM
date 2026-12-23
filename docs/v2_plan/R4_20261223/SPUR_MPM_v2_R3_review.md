# SPUR-MPM v2 独立科学与代码审查

**2026-12-23　｜　R3　｜　建议保留 Wave 1 作为探索性结果，暂缓按原矩阵启动 Wave 2**

审查版本为 [spur-mpm-v2 @ bf19a7a](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/tree/bf19a7ab90b2608c1528b9361d1514d496488cd1)。对照 [v2 原计划](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/docs/v2_plan/PROJECT_PLAN_V2.md#L123-L224)、[R1 与 R2](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/issues/5)、[Issue 6 结项及 R3 请求](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/issues/6#issuecomment-7807753189) 和 [审阅手册](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/reports/v2/review_dossier/README.zh-CN.md)。GitHub 默认分支及本分支根 README 均不足以代表本轮实际进度。

## 1　先回答项目负责人最关心的三个问题

**现在到哪一步？** 静态结构主实验已完成，真实低光子记录的物理特性已做初验，神经元功能验证已完成第一轮。进入了“哪些结论能经受独立验证”的阶段。v2 从 Wiener 初始化与双分支特征融合，转向让稀疏扫描、信号重建和下游测量共同服务于结构与动态保真。当前训练依赖稠密参考，原始自监督目标仍在后续计划中。

**最有价值的发现是什么？** 结构上，相同名义行预算下，把扫描分配到所有深度层，比隔层跳扫更能保留 MiniVess 的细血管。功能上，两个方法即使有几乎相同的波形相关性，也会找回不同数量的钙瞬态。低光条件下，哪种方法好还取决于研究者更关心事件、幅度还是细胞间相关性。

**能开始写论文吗？** 可以写方法、结构对照和功能探索三部分。适合的工作题目为《稀疏多光子成像中采样几何与重建目标对血管拓扑及钙瞬态保真的影响》。若要主张实机加速、跨域置信保证或神经元活动恢复，当前证据不足。最值得补的是同层数采样对照、严格稀疏输入下的功能复核、一次真实稀疏采集或独立功能验证。

### 审查范围和可复核程度

- 从 GitHub 分段取得并重组 [Wave 1 原始 JSON](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/reports/v2/phase2_neurofinder_results.json)，共 28,706,645 字节，SHA-256 与结项记录一致。核对 [逐录像 CSV](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/per_movie_metrics.csv) 的 245 个唯一组合 × 11 列，含空值共 2,695 项均一致。1× 有 95 行，其余三个倍率各 50 行，其中共 20 行为参考自身对照。不能把 245 行当成独立实验样本。
- 复算两套结构数据分折结果、功能逐片配对差值及 160 条结构覆盖率记录。查看 10 张代表性图，检查训练、采样、物理参数、推理、校准和制图代码。运行仓库的采样与功能指标函数，并提取不依赖 PyTorch 的标定函数完成合成压力测试。复核脚本随报告提供。
- 仓库快照未提供完整原始影像、模型权重、逐次验证日志及所有 ROI 轨迹。当前环境未安装 PyTorch。未重训或重新推理，未独立重跑仓库声称的 100 项测试。结论针对已发布代码路径和结果表。合成反例证明某种错误可以发生，无法给出它在真实数据上的效应量。

## 2　对照原计划逐项裁定

| 项目 | 目前证据 | 裁定 |
|---|---|---|
| Phase 0 工程底座 | 代码分离 ZYX 与 TYX，训练、评测、图表均已落地 | 仓库报告通过，需增加本文的反例测试 |
| Gate 1 结构采样 | UNet 上 MiniVess 5/5 折、Dryad 3/3 折的缺失区和全体积 PSNR 均提高 | 支持现有两种采样方案的比较。单独归因于相位轮换仍不足 |
| Gate 1 结构网络 | 同一交错模式下，AD 单模型相对 UNet 的骨架召回仅 +0.0029，clDice −0.0040 | 未达到原计划 +0.05 与 +0.02，跨物种独立验证也未建立 |
| Gate 2 神经功能 | 同室 02.01 的 r=0.9061；四部外室 r=0.8279，UNet-PSIS 为 0.8262，静态 UNet 为 0.8297，IRIS-style 为 0.7858 | 同室单例达线，外室对两类基线均未达到 +0.05。抗串扰与峰幅目标未证明，自动 ROI 和真实 SPARC 对照缺失 |
| Gate 3 物理与风险 | 真实 3P 记录支持软融合相对强制回填降低纵向梯度。结构块级风险排序有信号 | 原像素级标准与修订后的局部排序分别汇报。跨域覆盖率暂不验收 |
| Phase 4 自监督及应用 | 监督式稀疏模拟和已知 ROI 评价 | 暂不进入自监督主张。跨帧互补不保证相邻时刻真实活动相同 |

## 3　结构结果如何拆解

数据见 [MiniVess 最终冻结分割器版](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/reports/v2/phase1_minivess_results.md) 和 [Dryad 3P 三折表](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/reports/v2/phase1_dryad_3p_results.md)。下表按折等权，不混用早期分割器版本。

| MiniVess 方法 | 缺失区 PSNR ↑ | 全卷 PSNR ↑ | clDice ↑ | 骨架召回 ↑ | 骨架 F1 ↑ |
|---|---:|---:|---:|---:|---:|
| 静态 UNet | 27.978 | 29.264 | 0.8286 | 0.6021 | 0.6085 |
| 交错 UNet | 28.777 | 30.027 | 0.8683 | 0.6607 | 0.6578 |
| 交错 AD 单模型，无拓扑损失 | 28.860 | 30.107 | 0.8643 | 0.6636 | 0.6490 |
| 交错 AD 三模型集成 | 28.908 | 30.154 | 0.8659 | 0.6642 | 0.6496 |

**最稳健的比较。** 保持 UNet 不变，MiniVess 缺失区 PSNR 五折增益为 0.711、0.816、0.527、1.007 和 0.939 dB。全卷也提升约 0.763 dB，可部分排除缺失像素集合不同导致的指标偏移。换用 AD 单模型只再增加约 0.083 dB，骨架 F1 回落。直接加入强拓扑损失后 PSNR 仅 26.996 dB。冻结分割头版本 clDice 0.8787 有局部收益，骨架召回降至 0.6397。停止把拓扑损失当默认配置合理，不能由此否定所有拓扑约束。

**跨数据集结论要分开写。** Dryad 三只鼠上，UNet 的缺失区增益为 0.333、0.203、0.106 dB，AD 和 UNet 在交错条件下分别为 26.873 与 26.874 dB。Dryad 的 Sato 自动分割骨架召回由 0.3491 降至 0.2637，三折方向相同。它可能反映阈值、噪声和去噪强度变化。不能凭这一项断言血管受损，也不能宣称三光子血管拓扑已验证改善。建议从深浅层各预选少量小血管，盲法检查断裂、伪桥与真实漏检。

**采样对照缺了一组关键条件。** [生成掩码](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/sampling.py#L139-L175) 和 [实际评估配置](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_minivess_phase1.py#L295) 显示，现有静态设置为 Y 隔行、Z 隔层，交错设置在每层取四分之一行，行偏移顺序为 0、2、1、3。用原函数在 24 层仿真体上得到 12 层对 24 层，点数均为 25%。新增固定相位 ky=4、kz=1 的全层对照，即可分辨收益主要来自避免空层还是相位轮换。实际体积有奇数层和边缘取整，应按卷记录行数、切层次数和时间。对照训练时统一物理距离图归一尺度并给出全卷与共同缺失区指标。

**独立样本与标注。** [数据审计代码](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/data/audit.py#L252-L255) 从 mv01 等文件名生成分组。[MiniVess 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10023658/) 的 Data Records 确认各卷为不同视野，标注经网络分割和人工修订。当前无法从编号证明每卷对应不同个体，也未证明实际出现同鼠跨折。先写“70 卷五折”，拿到动物映射后再判断是否需重分。Δβ₀ 是连通分量数量差的绝对值，漏连与误连可以相抵，不能换算成“断裂数减少数倍”。冻结分割器在稠密图上的得分是对照值，并非数学上限。

## 4　神经功能验证真正说明了什么

[功能评估](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/metrics/functional.py#L368-L394) 在五部测试录像的已知细胞区域中提取荧光，逐个细胞估计第 20 百分位基线，检测相对阈值钙瞬态。共 17,325 帧、1,729 个 ROI，外室四部来自三家实验室。波形相关和 nRMSE 先取片内 ROI 中位数，事件指标先在片内合并计数，最后逐片等权平均。以下均是描述性结果。事件参照来自稠密视频自动检峰，不能等同于同步电生理放电。

| 条件及方法 | 波形 r ↑ | 事件精确率 ↑ | 事件召回 ↑ | 事件 F1 ↑ | nRMSE ↓ | 近邻相关绝对偏移 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1× 交错时空插值 | 0.8301 | 0.5967 | 0.4992 | 0.5423 | 0.5707 | 0.0357 |
| 1× 交错 UNet | 0.8431 | 0.6282 | 0.4067 | 0.4885 | 0.8490 | 0.0733 |
| 1× AD 去功能损失 | 0.8469 | 0.6367 | 0.3980 | 0.4882 | 0.6316 | 0.0826 |
| 1× AD-PSIS 集成 | 0.8436 | 0.5766 | 0.5119 | 0.5414 | 0.5750 | 0.0798 |
| 6× 专训 UNet | 0.6849 | 0.4376 | 0.2863 | 0.3133 | 2.3047 | 0.1254 |
| 6× 专训 Hard-DC | 0.6591 | 0.3921 | 0.3482 | 0.3584 | 0.9788 | 0.1213 |
| 6× 专训 PG-DC | 0.6386 | 0.4373 | 0.3512 | 0.3720 | 0.8023 | 0.1126 |

1. **原生信号的增益主要体现在减少漏报。** AD 相对交错 UNet 五部 F1 全部提高，平均 +0.0529，召回 +10.52 个百分点，精确率 −5.16 个百分点。模型间 r 几乎一样。与去功能损失模型相比五部也全部提高，平均 +0.0532。当前主组是三模型集成，对照多为单模型，需用已有 s0 权重复查归因。给出同等精确率下的召回和每分钟误报数。
2. **最强解析对照必须放入正文。** 原生交错时空插值 F1 和主方法接近，近邻偏移更小。AD 静态 F1 0.5445，去基线锚定后 0.5461，去门控后 0.5416。原生 AD 的 HF-GC 为 0.4940，插值为 0.3762。高频图像保真与事件保真各有适用的读出。I0-static 与 I0-PSIS-ST 还改变了插值算法，不能把全部差值归于采样。
3. **6× 专训值得保留。** PG-DC 对高斯交错插值在 6× 和 10× 均为 5/5 部 F1 更高，平均各 +0.0255、+0.0357。但原生训练 AD 直接用于 6× 时 F1 只有 0.3271，低于高斯交错插值 0.3465。6× 专训回到 1× 时只有 0.4681。支持噪声适配价值，尚无统一多倍率模型证据。这里的 6× 是合成光子减少因子，各组仍为四分之一行采样。
4. **不要把整网的优势归给 PG-DC。** 6× 对专训 UNet，PG-DC 的 F1 胜 4/5，波形 r 负 5/5。仅四部外室 nRMSE 为 0.8019 对 0.7708，五片均值受 02.01 的 UNet 极端值 8.44 影响。对相同架构 Hard-DC，PG-DC 在 4×、6×、10× 各只赢 2/5 部 F1。6× 五片平均差 +0.0135，配对差中位数 −0.0062，外室平均差 −0.0024。三个倍率复用同一组录像。
5. **保留难例。** 03.00 上 6× PG-DC 的 r=0.2313，F1=0.2140，低于专训 UNet 的 0.2466 和 Hard-DC 的 0.2552。脑区、指示剂、仪器、空间尺度和噪声一起变化，不能定位唯一原因。后续若针对该片调参，该片应转为开发用例，并留新域作最终检验。

## 5　代码审查发现与整改验收

### P0-1　功能测试的噪声参数依赖稠密测试数据

[缓存生成](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/prepare_neurofinder_cache.py#L118-L131) 对每部原生录像间隔取帧，用所有行估计探测器参数。[评估入口](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L515-L529) 用它们模拟退化，又把相应的 [参数传给重建器](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L611-L623)。已发布 JSON 留有逐测试录像的非空参数。模拟器可以使用稠密参考生成观测，若重建算法也能读取同一套参数，科学问题就变成了已知噪声模型下的恢复。

另一个路径独立存在。[归一化函数调用](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L189-L209) 固定按原生 PSIS 掩码求统计，切片之前就已拟合，静态对照用到了本来不会采的行，低光条件沿用退化前统计。验证与校准分段也须先切片再估计。动物划分正确并不能排除这些输入侧信息。

**最小测试。** 合成 32×72×72 视频，仅将 PSIS 未观测像素乘 2，观测值完全一致，无掩码估计 α 从 1.023 变为 18.982，带真实掩码时两次均为 0.961。保持静态观测不变，仅将另一相位乘 3，复用 PSIS 的归一尺度从 95 变为 340。这证明了参数依赖，不能由此推算真实结果高估多少。

**验收。** 把仿真用参数、独立仪器标定和观测估计分开命名。先固定退化后观测，再各自估计尺度与噪声，重建端只读可用信息。扰动缺失像素后，输入、参数和固定权重输出应在预设容差内保持一致。先对关键方法重推理，保留原结果作为已知参数上限对照。逐方法检查排名变化再决定重训。

### P0-2　结构覆盖率的全局与前景使用了不同区间

[结构补测](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_phase1_cnr_and_r2_closure.py#L411-L423) 用预测亮度选择校准器算全局覆盖，随后在真实血管区对全部像素强用亮区校准器，背景强用暗区校准器。[实际分组规则](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/uncertainty/calibration.py#L135-L187) 按预测亮度中位数切分，亮区与血管并非同一集合。

复算 [逐卷 JSON](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/reports/v2/phase1_cnr_r2_closure.json) 得到 MiniVess 116/140、Dryad 10/20 条总体覆盖率落在两组覆盖率范围外。同一次区间预测的全体覆盖率应为前、背景按体素数加权的平均。该问题针对本轮补测的分层 PICP，不推翻早期独立计算的风险排序或 PSNR。

**验收。** 从同一组上下界得到一次命中图，再用参考掩码分层，保存每组分母与命中数，每卷通过加权恒等式。报告覆盖率和宽度，另外展示缺失区与观测区。用验证阶段已选模型估计的覆盖率按经验量报告，若要作严格校准保证，另留未参与模型选择的独立校准组。

### P0-3　结构 CNR 补测用测试参考挑选高斯参数

[高斯参数搜索](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_phase1_cnr_and_r2_closure.py#L165-L192) 最小化缺失区 MSE，[调用点](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_phase1_cnr_and_r2_closure.py#L387-L403) 直接传入每一份测试卷的参考图。该做法使高斯对照依赖测试答案。影响补测中的高斯 CNR，无法预判 CNR 偏差方向。原结构主表另有验证折选参逻辑，不能把这项错误扩大到全部对照。

**验收。** 固定主实验逐折验证参数，仅重算高斯列和相关图注。若保留逐卷最优平滑，另列为已知参考的诊断对照。

### P0-4　峰幅误差对完全相同轨迹也可能非零

[参考峰](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/metrics/functional.py#L159-L185) 取本地检出的峰顶，[预测峰](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/metrics/functional.py#L249-L263) 取参考时刻附近窗口最高点。相邻上升沿可能覆盖第一个峰。五部 Dense Ref 自比的平均峰幅相对误差为约 0.00665，逐片范围约 0.0030 至 0.0102。随附双峰反例预测等于参考，仍得到 0.50 的平均峰幅误差。此错误直接影响峰幅相关指标，事件 F1 按另一条路径计算。

**验收。** 匹配成功的事件双方采用同样的局部基线和各自峰顶。另报漏检和固定参考时刻幅度，防止只在成功匹配事件上统计造成偏差。恒等、时间平移、双峰、漏峰与纯噪声测试均需通过。缺少逐细胞轨迹时，从固定权重重新导出。

### P1-1　基线偏低可解释幅度爆炸，尚不能解释事件 F1 下降

[ΔF/F 与阈值](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/metrics/functional.py#L115-L170) 使用带下限的基线分母，随后按每条曲线自身的中位数、MAD 和显著度检峰。只要不触发阈值下限或额外截断，正线性缩放连同阈值一起变化，峰的位置保持不变。实测合成曲线基线 19.29 降至 1.29 后，nRMSE 从 0 升到 15.04，r 和 F1 均为 1。这不是对真实影片的因果估计。

**下一步。** 对每个 ROI 记录预测与参考的基线、触底比例、裁剪前后荧光、峰幅、漏报和误报。分别使用自身与统一参考分母诊断幅度误差，再分析时间平滑、噪声、基线漂移及波形变形对事件的影响。统一参考分母只用于诊断。02.01 中的典型亮暗细胞可展示，机制结论需要按参考亮度分层的全体细胞证据。

### P1-2　低光方差异常有可检验的数值路径

[PG-DC](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/physics/pg_dc.py#L191-L222) 用非负归一化均值估计散粒方差。五部原生测试片中四部的读噪方差拟合为零。若预测均值也非正，观测权重接近 1，后验方差降到底部，哪怕观测有误也会非常自信。若归一化为 x=(F−offset)/scale，应核对真实散粒项所需的 x+(offset−b₀)/scale，并先统一噪声拟合与注入的暗底。这是待验证解释，不能由测试片参数直接推断验证片的数值病因。

[训练损失](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/losses/heteroscedastic.py#L37-L50) 使用带权且裁剪的对数方差，[验证 NLL](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/train.py#L240-L252) 直接使用输出方差。LP6 PG 最佳权重在第 800 步，验证 NLL 为 14,200.74。No-DC 末次验证报告 NaN，实际评测用第 400 步。原生 AD 三种子均选首次验证的第 400 步。另见 [训练计数器](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/train.py#L423-L444)，AMP 溢出跳步时调度器有条件前进，优化更新计数仍无条件增加。4,000 个训练循环不足以证明有 4,000 次有效参数更新。

**验收。** 首先以固定权重对验证片按观测、缺失、亮、暗分解 NLL，记录残差、后验方差分位数、触底比例、权重和 FP32 对照。训练日志列出实际更新和跳步，前 800 步加密验证。定位后只重训受影响的低光臂。先验网络也读取当前观测，物理融合按近似加权解释，不承诺严格独立贝叶斯后验。

### P1-3　ROI 覆盖率与功能得分没有衡量同一个对象

[主评分](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L637-L646) 先还原物理荧光并截去负值，[区间计算](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L251-L259) 直接用归一化轨迹。后者的尺度采用像素方差均值的平方根除以基线，未处理像素相关与基线估计误差，分母下限也与 ΔF/F 不一致。[校准缓存](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L581-L610) 仅按方法保存并固定 1× 校准，低光结果描述的是原生校准向低光转移。

原生主组平均 0.8710，看似达标，实际仅 2/5 部落入 [0.86, 0.94]。从 01.00、01.01、02.01、03.00 到 04.00 分别为 0.8823、0.9542、0.8563、0.7375、0.9247。报告逐片经验覆盖、区间宽度、活动峰覆盖和风险排序。若做分倍率校准，应与原生校准迁移分表。相邻时间点和同鼠 ROI 不能作为独立动物重复。

## 6　物理证据、相关工作和图表

[真实 SQH 实验](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/run_phase3_noise_calib.py#L61-L111) 在三组不同分辨率记录上使用最多九帧插值平均先验，未使用训练后的 AD 网络。[参数来自配对估计](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/run_phase3_noise_calib.py#L184-L194)。相对 Hard-DC 提高约 1.41–2.92 dB，相对不回填的平均先验反而低约 0.28–1.26 dB。所谓条纹下降 49%–60% 对应整幅图 Y 方向平均绝对梯度比的变化，平滑也会使它减小。增加采样周期频谱峰或按行相位分层的残差，同时报告边缘保真。三种分辨率不能当三只独立动物。不能把真实低光 3P 静态证据与合成低光 2P 动态证据合写成真实 3P 神经功能验证。

**相关工作对创新性的约束。** [Sogabe 等，2020](https://doi.org/10.1002/jbio.201960204) 已展示双光子活体交错扫描与基于稀疏性和图拉普拉斯的重建，并报告特定设置下四倍扫描速度。其轨迹是否等同本项目的位反转序列，仍需按几何逐项比较。[IRIS](https://doi.org/10.21203/rs.3.rs-9267461/v1) 和 [SPARC](https://doi.org/10.64898/2026.04.20.719672) 涉及稀疏采样与功能成像，[DeepR-SXYZ](https://pubmed.ncbi.nlm.nih.gov/41546413/) 对应三光子稀疏体重建。应避免“首次交错”或“优于上述全部方法”。[本地 IRIS-style](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/models/baselines.py#L127-L182) 属自建近似，[SPARC_oracle_anchor 实际返回参考录像](https://github.com/winb0408/Sparse-to-Dense-Spatiotemporal-Reconstruction-for-MPM/blob/bf19a7ab90b2608c1528b9361d1514d496488cd1/spur_mpm/v2/scripts/eval_neurofinder_phase2.py#L546-L549)，后者须改名 Dense self-check。若无法等条件复现，正文做适用条件表即可。

**图表修改。** 保留伪彩与统一色标。结构主图只留固定相位、交错 UNet、交错 AD、稠密参考与专家拓扑局部叠图，增加标尺、细血管及误桥放大。功能主图改成同室亮暗细胞轨迹、03.00 失败例和五片配对点图，旁列 precision、recall、F1。19 柱总览移入补充。图中 Dense Ref (clean) 改为 native dense recording。图 1 和图 3 的 CNR 使用录像间中位数，汇总表使用均值，应明确标注或统一。代表性波形需留存原始 ROI ID、时间窗和物理域轨迹。根 README 仍写“真实数据未到”，计划中的旧分割器数字也需标为历史版本。

## 7　建议给执行方的最小工作顺序

| 次序 | 工作 | 通过后能回答什么 |
|---|---|---|
| A　无训练 | 改峰值定义、结构分层区间、高斯验证选参，加入缺失值扰动测试。冻结原始 JSON，输出新旧差值表 | 分清哪些结论受实现影响 |
| B　固定权重复评 | 对五片先做 1×、6×，分离仿真参数与观测估计，统一 ROI 物理域。补 AD 的 s0 对比、相同精确率下召回、误报、区间宽度及 NLL 诊断 | 严格稀疏条件下，模型是否仍值得用 |
| C　一个新增结构对照 | 用相同 UNet 训练每层固定取四分之一行，先在开发折验证，若用于主结论再补相同全部折 | 结构增益主要来自多扫层还是相位交错 |
| D　有条件扩展 | 若修正后低光优势跨片保留，优先训练一个噪声条件模型并做独立实验室验证。若优势消失，保留采样几何和任务边界，暂停复杂网络扩展 | 是否值得增加 8× 稀疏、跨实验室轮换与实机验证 |

对 Issue 6 的 R3-01 至 R3-05，依次建议统一物理域并报告宽度、先定位 NLL 再决定重训、先补 s0、暂缓全矩阵、收窄主张。若目标为 Light 或 Nature Methods，最能改变审稿判断的新增证据是实机采集开销与独立下游读出。优先记录真实扫描时间、切层开销、激光设置及盲法细胞或血管验证。没有实机数据时，全文用“回顾性 25% 行预算”限定结论。
