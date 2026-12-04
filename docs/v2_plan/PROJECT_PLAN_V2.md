# SPUR-MPM v2 新版科研项目方案：面向结构与功能协同保真的稀疏多光子显微重建与不确定性校准

> **版本与隔离说明**：本文档为 **SPUR-MPM v2（新版主线）** 的总体科研方案、创新方法设计与分阶段执行计划。旧版 v1（`PUR-MPM` 主线，`E000–E027`，基于恒等/实测 Wiener 双分支先验）的所有代码、配置、日志及结论性证据（含有效负结果）均按 [`LEGACY_ISOLATION_MANIFEST.md`](LEGACY_ISOLATION_MANIFEST.md) 保持只读隔离，不与 v2 新实验混用。
>
> **制定日期**：2026-12-01（2026-12-02 按“精简跨个体数据路线”修订）  
> **目标期刊定位**：*Light: Science & Applications* / *Nature Methods* / *Optica* / *Nature Communications*

---

## 一、从 v1 教训到 v2 战略重构：为什么必须重新定义科学问题？

### 1.1 v1 阶段的最终证伪闭环（作为 v2 的起点与动机）

截至 2026-12-01，v1 阶段（包括刚完成全部 4 臂的 E027 实测 PSF 验证）已形成无懈可击的实证闭环：

1. **Domain-A Wiener 反卷积物理不适配且无独立收益**：在 Dryad 3P 血管数据（0.98 µm XY / 5.0 µm Z）上，即便换用原论文 Stas et al. (JBO 2026) 0.20 µm 微球实测 FWHM（0.87 / 4.59 µm，对应 $\sigma = 0.377\text{ px}, 0.390\text{ z-step}$），E027 全部 4 臂最终测试结果显示：
   - 同预算对比：`iterdc_phys`（PSNR 28.0833 dB, Missing 26.5767 dB, Dice 0.8252）显著**劣于** `iterdc_ctrl`（28.1359 dB, 26.6281 dB, Dice 0.8274，净降 $-0.053\text{ dB}$）；
   - `wiener_phys`（Missing 26.6559 dB，3000 updates）相对 E026 单纯插值引导 `P3_interp`（26.646 dB）仅 $+0.010\text{ dB}$，完全处于噪声涨落内。
2. **双编码器架构（3.88M 参数）相对单分支残差网（1.71M 参数）零净增益**，且原有 `u_sampling` / `u_physics` 并非经过统计校准的预测不确定性。
3. **单一血管结构验证存在本质盲区**：
   - 大管径脑血管（4–25 µm）在空间上连续、低频主导，Y/Z 稀疏降采样后插值基线（`I0`）即可获得可观的像素指标；
   - 而深度神经网络在 L1+MS-SSIM 监督下产生**后验均值过度平滑**，虽然通过“去噪”提高了 3D 骨架精度（0.55 → 0.785），却导致**细小毛细血管骨架召回率塌陷（0.690 → 0.576）**、分支合并与管径虚增；
   - 更致命的是：**仅验证静态血管结构，完全无法回答多光子成像中最核心的神经科学诉求——神经元动态钙信号（$\Delta F/F$）在稀疏扫描重建后，其时间波动、瞬态峰值、上升延迟与神经元间群体相关性是否发生畸变！**

### 1.2 2025–2026 前沿竞争格局与我们的精准差异化

| 代表工作 | 核心机制 | 主要局限（v2 的科学突破口） |
|---|---|---|
| **DeepCAD-RT** (*Nat. Biotech.* 2022) / **SUPPORT** (*Nat. Methods* 2023) / **SRDTrans** (*Nat. Comput. Sci.* 2023) | 面向**稠密采样**低信噪比钙/电压成像的自监督去噪 | 不处理空间跳行/跳层稀疏欠采样，无法通过减少扫描行数直接突破点扫描速度–视场–光毒性瓶颈 |
| **IRIS** (2026) | 沿慢扫描轴（Y）做静态各向异性稀疏采样 + 1D 深度重建网络，提升 2P 钙成像帧率 | 静态跳行导致小胞体/树突棘永久漏采；输出确定性点估计，缺乏对 $\Delta F/F$ 瞬态与结构重建的**统计校准不确定性**；未显式抑制跨神经元串扰/伪同步 |
| **SPARC** (Liu et al., bioRxiv Apr 2026) | 结合“同视场预先采集的稠密结构参考图”+ 物理感知网络重建稀疏 2P/3P 钙与电压成像 | **强依赖额外预先采集且精准配准的稠密结构参考栈**（在活体脑轴向漂移、呼吸运动或深层 3P 强光漂白下脆弱）；同样缺乏功能信号与拓扑结构的校准置信边界 |
| **SPUR-MPM v2（本方案）** | **相位交错稀疏采集协同设计（PSIS）+ 解剖–动力学解耦网络（AD-Recon）+ 泊松–高斯软数据一致性（PG-DC）+ 功能波动/结构拓扑双域保真 + 可校准结构/功能不确定性包络（U-Calib）** | **无需额外稠密预扫参考栈**即可从实时稀疏流中自洽锚定解剖基线；显式保护 $\Delta F/F$ 波形、峰值、脉冲推断与群体相关性；同时给出像素级结构可靠性图与每个神经元的 **$\Delta F/F(t) \pm \sigma(t)$ 置信带**，定量刻画稀疏多光子重建的物理可恢复边界 |

---

## 二、核心科学问题与统一科学故事

### 2.1 统一科学问题

> **在点扫描多光子显微（2P/3P）的扫描速度–视场–光毒性物理约束下，如何通过“采集几何 × 物理观测模型 × 解剖–动力学解耦重建 × 统计校准不确定性”的协同框架，在 $2\times\text{--}8\times$ 稀疏扫描加速下同时保证细微生物结构（毛细血管、树突与树突棘）的拓扑完整性和神经元钙活动（$\Delta F/F$ 波动、峰值、脉冲与群体同步性）的功能保真度，并严格标定何时可信、何时不可恢复？**

### 2.2 为什么“第一阶段（多尺度结构）→ 第二阶段（神经元功能）”必须形成统一逻辑？

不能把第一阶段（血管）和第二阶段（神经元）做成两套割裂的网络。二者在物理上是同一类**各向异性点扫描稀疏逆问题**的两个互补极端，统一于同一数学框架：

1. **尺度与维度连续谱（聚焦精简、严格跨个体验证）**：
   - **静态微结构（3D $Z \times Y \times X$）**：使用 **MiniVess**（2P 鼠脑血管 + 专家手工 3D GT，70 个独立个体：63 只小鼠 + 7 只跨物种大鼠）与 **本地 Dryad 3P 血管**（3 只独立小鼠 M1/M2/M3）——检验算法是否真正突破“插值基线 + L1 模糊”的天花板，恢复细小毛细血管拓扑并实现严格跨个体/跨物种泛化；
   - **动态功能成像（2D+T $T \times Y \times X$）**：使用 **Neurofinder 带标注训练集精选 11 包**（覆盖 4 个独立实验室、9 只独立小鼠，附专家标注神经元 ROI 掩膜 `regions.json`），按 `info.json` 真实动物 ID 做严格“留小鼠 + 跨实验室/跨脑区/跨指示剂（GCaMP6s → GCaMP6f）”划分——检验稀疏空间采集下**快速时间波动 $\Delta F(t)/F_0$ 是否不衰减、不滞后、不串扰**。其余数据集（DeepD3、DeepCAD-RT、Fuhrmann 2025 3P、CaImAn、CASCADE）保留为后期按需补充扩展项，不作为主线前置依赖。
2. **结构–功能内在耦合的物理本质**：
   - 在功能钙视频中，每一帧信号可分解为 $I(t, y, x) = B(y, x) + D(t, y, x)$：其中慢变空间解剖结构 $B(y, x)$（胞体轮廓、树突形态、神经毡基线 $F_0$）在短时间窗口内高度静止，而快速功能涨落 $D(t, y, x)$（动作电位驱动的 $\Delta F(t)$）具有**空间局部化、细胞自治、时间非对称（快上升 50–200 ms / 慢衰减 0.5–2 s）**的动力学特征。
   - **静态跳行的致命缺陷**：若每帧总跳过相同的 $Y$ 行，小胞体（直径 8–12 µm）或单个树突棘（1–2 µm）可能大部分落在永久未采样行上，任何空间 CNN 只能从邻近像素外推，必然引发**峰值衰减（amplitudes damped）**和**空间串扰（相邻神经元信号互相渗透，制造虚假的群体同步性 $r_{ij}$）**。

---

## 三、新版核心创新方法设计（SPUR-MPM v2）

为彻底避免 v1 的“模块堆砌但无独立贡献”，v2 仅保留 **4 个物理清晰、可独立消融、且直指核心瓶颈的创新设计**。

### 创新 1：硬件零改造的相位交错稀疏采集协同设计（PSIS：Phase-Staggered Interleaved Sparse Scanning）

- **功能成像交错协议（$T \times Y \times X$）**：保持每次扫描的行数严格缩减为 $1/k_y$（扫描帧率提升 $k_y\times$、单帧激光剂量降为 $1/k_y$，在 ScanImage/ScanBox 中仅需每帧偏移 Y 振镜起始相位，无需改动光路硬件），让采样行集合随帧号按周期或位反转序列交错移动：
  $$\Omega_t = \left\{ (y, x) \;\middle|\; y \equiv \phi(t) \pmod{k_y} \right\}, \quad \phi(t) = \text{bitrev}_{k_y}(t \bmod k_y)$$
  - **物理收益 1（自洽解剖锚定，摆脱 SPARC 额外预扫依赖）**：在任意连续 $k_y$ 帧窗口内（例如 30 Hz、$k_y=4$ 仅需 133 ms，远短于活体组织慢漂移尺度），**100% 空间网格均获得直接光子观测**；即使存在活体缓慢漂移，局部解剖基线也可实时自洽更新。
  - **物理收益 2（胞体零盲区与时间波动保真）**：直径 $\ge k_y \cdot \Delta y$ 的每个神经元胞体在**每一帧 $t$ 均有直接观测行穿过**，快速钙瞬态 $\Delta F(t)$ 在时间轴上无采样空洞，彻底避免“静态盲行”导致的时间波形失真。
- **静态结构交错协议（$Z \times Y \times X$）**：对应将传统网格跳采 `yz_k2x2`（在 $Y$ 和 $Z$ 同相位跳行导致局部空洞半径加倍）升级为 **Z-交错棋盘式行采样（Staggered-YZ）**，在严格相同的 $25\%$ 采样预算下将最大未观测欧氏距离降低近一半。
- **公平对比规范**：所有实验均同时报告 **Static Grid（兼容 v1 与 IRIS）** 与 **Staggered PSIS（v2 协同协议）** 在等扫描时间/等光子预算下的对比，把采集几何本身作为可验证的光学增益来源。

### 创新 2：解剖–动力学解耦轻量化网络（AD-Recon）与泊松–高斯软数据一致性（PG-DC）

彻底弃用 v1 的 Domain-A Wiener 反卷积与双编码器 `DualPrior`（3.88M 参数），采用单一、高效、轴向显式解耦的轻量化骨干（~1.2–1.5M 参数，显存较 v1 减半）：

1. **功能模式（`AD-Recon-Func`, $T \times Y \times X$）**：
   - **模块 A：掩膜归一化局部解剖基线聚合器（Mask-Normalized Baseline Anchor）**
     - 利用时间窗口 $[t-W, t+W]$ 内所有已观测行，通过掩膜加权鲁棒中位数/分位数聚合直接构建当前帧的局部静态基线参考 $\hat{B}_t(y, x)$ 与局部观测覆盖度图 $C_t(y, x)$（参数极少、无额外稠密预扫）。
   - **模块 B：残差动力学重建主干（Spatiotemporal Factorized Dynamics Net）**
     - 将稀疏观测先减去局部解剖基线，得到**纯动态涨落观测** $\Delta Y_t = M_t \odot (Y_t - \hat{B}_t)$；
     - 网络以 $[\Delta Y_t, M_t, \hat{B}_t, \Delta y_{\text{dist}}]$ 为输入，采用**空间–时间显式分解卷积**（空间 $(1, 3, 3)$ + 窄时域因果/对称 $(3, 1, 1)$，**严禁在时间维做大步长池化/下采样**，从结构上杜绝快瞬态时间模糊！）；
     - 引入**解剖边界门控注意力（Anatomy-Gated Spatial Attention）**：利用 $\hat{B}_t$ 的空间梯度抑制跨胞体边界的特征混合，防止邻近强发放神经元的信号向未采样行“串扰”，从机制上压制伪群体同步性。
   - **输出**：预测残差动态均值 $\widehat{\Delta\mu}_t$ 与异方差对数方差 $\log \hat\sigma_{\text{alea}, t}^2$，合成 $\hat\mu_t = \hat{B}_t + \widehat{\Delta\mu}_t$。

2. **结构模式（`AD-Recon-Struct`, $Z \times Y \times X$）**：
   - 共享同一套**各向异性轴分解残差 U-Net**（XY 平面 $(1, 3, 3)$ 与轴向 Z $(3, 1, 1)$ 分离），显式注入**物理体素间距比 $(\Delta z / \Delta y)$ 与成像深度 $z$** 作为 FiLM 调制条件，使单一架构能无缝适配 5:1 的 Dryad 3P 血管与 MiniVess 2P 多尺度脑血管。

3. **正确的多光子物理先验：泊松–高斯软数据一致性投影（PG-DC）**：
   - 针对点扫描 MPM 的探测器散粒噪声特性 $\text{Var}(Y \mid \mu) = \alpha \max(\mu, 0) + \sigma_r^2$（增益 $\alpha$ 与读出噪声 $\sigma_r^2$ 可从原始数据背景/低光区自动估计，或在 SQH/FMD 上实测标定），在已观测像素 $p \in \Omega_{\text{obs}}$ 施加**贝叶斯最小均方软数据一致性**：
     $$\hat\mu_{\text{DC}}(p) = \frac{\hat\sigma_{\text{prior}}^2(p)\, Y(p) + \sigma_{\text{shot}}^2(p)\, \hat\mu(p)}{\hat\sigma_{\text{prior}}^2(p) + \sigma_{\text{shot}}^2(p)}, \quad \sigma_{\text{shot}}^2(p) = \alpha \max(\hat\mu(p), 0) + \sigma_r^2$$
   - **为何优于硬投影（Hard DC）与旧 Wiener？**
     - 当信噪比高（强钙瞬态峰值处，$\sigma_{\text{shot}}^2 \ll \hat\sigma_{\text{prior}}^2$）时，权重自动趋近 1，**严格忠实原始观测，不削峰**；
     - 当处于深层 3P 低光子散粒噪声区（$\sigma_{\text{shot}}^2 \gg \hat\sigma_{\text{prior}}^2$）时，自动平滑观测像素噪声，**彻底消除 Hard DC 造成的扫描行条纹伪影**，同时零反卷积伪影！

### 创新 3：面向“结构不断裂、波动不畸变”的双域保真目标函数

1. **功能钙成像保真损失（直击 $\Delta F/F$ 波形与群体相关性）**：
   $$\mathcal{L}_{\text{func}} = \mathcal{L}_{\text{het-NLL}}(\hat\mu, \hat\sigma_{\text{alea}}^2; R) + \lambda_{\text{hp}}\|\mathcal{H}_t(\hat\mu) - \mathcal{H}_t(R)\|_1 + \lambda_{\text{dt}}\|\partial_t \hat\mu - \partial_t R\|_1 + \lambda_{\text{corr}}\mathcal{L}_{\text{temp-corr}}(\hat\mu, R) + \lambda_{\text{iso}}\mathcal{L}_{\text{anti-bleed}}(\hat\mu, R)$$
   - **时间高通涨落损失 $\mathcal{L}_{\text{hp}}$**：$\mathcal{H}_t(X) = X_t - \text{MovingMin/EMA}_t(X)$，直接对动态涨落 $\Delta F(t)$ 计算误差，避免占像素能量 85% 的静态基线 $F_0$ 掩盖钙瞬态拟合误差；
   - **一阶时间导数损失 $\mathcal{L}_{\text{dt}}$**：直接惩罚上升沿斜率与衰减动力学畸变，防止峰值削平与事件延迟；
   - **局部活跃块时间相关性损失 $\mathcal{L}_{\text{temp-corr}}$**：在时间方差高于噪声阈值的活跃空间块上，最大化预测与真值时间序列的 Pearson 相关系数 $1 - r(\hat\mu_{\text{patch}}(t), R_{\text{patch}}(t))$；
   - **反空间串扰正则 $\mathcal{L}_{\text{anti-bleed}}$**：在训练窗口内随机采样非重叠空间块对 $(i, j)$，惩罚预测块间时间相关性矩阵与真值相关性矩阵的偏差 $\| \text{Corr}(\hat\mu_i, \hat\mu_j) - \text{Corr}(R_i, R_j) \|_1$，直接遏制神经网络制造虚假的神经元同步性！

2. **精细生物结构保真损失（直击毛细血管召回率塌陷）**：
   $$\mathcal{L}_{\text{struct}} = \mathcal{L}_{\text{het-NLL}}(\hat\mu, \hat\sigma_{\text{alea}}^2; R) + \lambda_{\text{miss}}\mathcal{L}_{\text{Charb}}^{\text{miss}}(\hat\mu, R) + \lambda_{\text{grad}}\mathcal{L}_{\text{aniso-grad}}(\hat\mu, R) + \lambda_{\text{topo}}\mathcal{L}_{\text{soft-clDice}}(\hat\mu, R)$$
   - 在具有专家人工真值标注的 **MiniVess** 上，结合冻结的轻量级结构分割头计算可微 **soft-clDice** 拓扑连通性损失；在无人工分割真值的 **Dryad 3P** 上，使用各向异性高频梯度保真 + 缺失区 Charbonnier 损失，避免被有缺陷的自动 Sato 阈值误导训练。

### 创新 4：可校准的结构与功能预测不确定性（U-Calib）及物理可恢复边界

彻底取代 v1 伪不确定性，构建真正有统计覆盖保证的双模态不确定性体系：

1. **分解式不确定性估计**：
   - **偶然不确定性（Aleatoric）**：网络异方差输出头直接预测 $\hat\sigma_{\text{alea}}^2$（反映散粒噪声、成像深度与局部低信噪比）；
   - **认知不确定性（Epistemic）**：轻量级 $M=3$ 深度集成（Deep Ensemble，因单模型仅 ~1.3M 参数，3 模型总显存仍低于 v1 单模型 DualPrior！）输出 $\hat\sigma_{\text{epi}}^2 = \frac{1}{M}\sum_m (\hat\mu^{(m)} - \bar\mu)^2$（直接捕获稀疏缺行处跨模型分歧与幻觉风险）；
   - **后验共形/温度校准（Split Conformal / Variance Scaling）**：在独立验证动物/会话上标定校准系数 $\tau$ 与共形分位数 $q_{1-\alpha}$，输出具有有限样本分布无关覆盖保证的区间。
2. **两大生物医学下游交付物**：
   - **结构可靠性审计图（Structural Uncertainty Map）**：对重建出的毛细血管桥接、树突分叉与树突棘给出置信度评分；通过 Risk–Coverage（AURC）曲线定量证明：剔除高不确定性区域可大幅降低拓扑假阳性/假断裂率；
   - **功能钙迹线置信包络（$\widehat{\Delta F/F}(t) \pm q_{1-\alpha}\tilde\sigma_{\Delta F/F}(t)$）**：通过 ROI 像素级方差与局域空间相关性传播，为每个神经元的每一帧钙信号给出校准误差带，并在极高稀疏率（$k_y=4, 8$）下自动标记“可能漏峰/失真”的不可靠时间窗！
   - **物理真值校准锚点**：直接利用本地已有的超低光子 3P 实测视频 `MPM-3P-SQH`（`128×128×5000`，0.56 photons/px/frame，已知精确泊松噪声方差与 5000 帧高信噪比参考）和本地已有的 FMD 2P 实测多帧平均序列（`raw/avg2/4/8/16/gt`）做物理散粒噪声不确定性校准验证！

### 创新扩展（Phase 4 门控后触发）：面向交错稀疏流的自监督学习

当有监督 Phase 1–3 全部通过硬门控后，利用 **PSIS 相位交错采集的天然物理优势**，落地真正数学自洽的自监督版本：相邻帧 $t$ 与 $t \pm 1$ 采样的是**互补的 $Y$ 行集合且散粒噪声统计独立**，因此可以直接用 $(t-1, t+1)$ 的稀疏观测交叉预测帧 $t$ 的已观测行（**Cross-Frame Complementary-Line Noise2Noise**），从根本上克服 v1 单帧留行自监督（MMS）在静态空间中丢失连续性且受相邻行噪声相关污染的致命缺陷！

---

## 四、分阶段执行计划与硬门控标准（Roadmap & Gates）

### Phase 0：工程底座修复与隔离（预计 2–3 天，零新数据依赖即可启动）

1. **旧版隔离与卫生清理**（本次已完成基础隔离与垃圾清理，详见 [`LEGACY_ISOLATION_MANIFEST.md`](LEGACY_ISOLATION_MANIFEST.md)）。
2. **修复 v1 审查暴露的 P0 代码缺陷（仅在 v2 新模块/配置中生效，不改写 v1 历史结果）**：
   - 新建独立代码入口 `spur_mpm/v2/`、配置目录 `spur_mpm/configs/v2/`、运行输出目录 `runs_v2/`、图表与报告目录 `reports/v2/` 与 `figures/v2/`；
   - 彻底修复梯度累积步数与余弦学习率同步 bug（`step` 严格按 optimizer update 计数）；
   - 严格区分 3D 空间轴 `ZYX` 与功能时间轴 `TYX`，禁止共用硬编码窗口语义；
   - 取消无效的 Domain-A Wiener 与 `mode="wiener"` 语义分裂路径；
   - 将“纯高斯平滑零假设（`I0 + opt Gaussian blur`）”内置为所有结构实验的强制基线，彻底区分“去噪收益”与“空间重建收益”。
3. **数据集接入与标准化 Loader**：待用户手动下载补充数据集上传至预留目录后，运行自动化数据校验脚本（检查尺寸、体素间距、位深、GT 掩膜对齐、训练/测试按动物或会话严格隔离划分）。

**Gate 0（进入 Phase 1 的必要条件）**：
- `pytest` 全量单元测试通过（覆盖 `PSIS` 掩膜生成器、梯度累积同步、PG-DC 数值稳定性、异方差 NLL、$\Delta F/F$ 指标计算与按动物/会话无泄漏划分）。

---

### Phase 1：多尺度生物结构稀疏重建验证（MiniVess + Dryad 3P，预计 1.5–2 周）

**使用数据集（精简核心，100% 严格按独立个体切分）**：
- **已有本地**：**Dryad 3P 血管**（3 只独立小鼠 `M1/M2/M3`，共 10 个血管栈，执行完整 **3-fold 留一鼠交叉验证**，不再只跑单折）；
- **新增 P0**：**MiniVess**（2P 鼠脑血管 + 专家手工 3D GT，共 **70 个独立个体**：63 只小鼠做 **5-fold 留动物交叉验证**，7 只 Wistar 大鼠作为完全独立的**跨物种零样本外部测试集**，彻底摆脱佐藤自动分割偏置）；
- **可选扩展（按需）**：DeepD3（2P 树突/树突棘）、Fuhrmann 2025 3P mPFC 静态栈。

**严格基线矩阵（公平、极简、无冗余）**：
1. `I0`（各向异性插值基线）；
2. `I0 + Gauss`（零参数最优高斯平滑——去噪零假设对照）；
3. `UNet-L1`（标准单分支 L1+SSIM 3D/2.5D U-Net，等价于 v1 最佳单分支 `ResidualI`）；
4. `AD-Recon-Struct`（Static Grid vs. Staggered PSIS；逐项消融：+PG-DC、+AnisoGrad/soft-clDice、+U-Calib Ensemble）。

**核心评价指标**：
- Missing-only PSNR / SSIM / 高频梯度相关性（HF-GC）；
- **专家 GT 拓扑指标（MiniVess 小鼠 5-fold + 大鼠跨物种外部测试）**：3D Dice、3D clDice、**Skeleton Precision & Recall 并列报告**、Betti 拓扑误差（$\Delta\beta_0, \Delta\beta_1$）、管径误差；
- **Dryad 3P 3-fold 分深度曲线**（0–300 / 300–600 / 600–900 µm）。

**Gate 1（硬通过标准）**：
- 在 MiniVess 独立小鼠折与跨物种大鼠测试集上，`AD-Recon-Struct` 相比 `UNet-L1` 的 **Skeleton Recall 显著提升（$\ge +0.05$）且不以 Precision 崩塌为代价（clDice 净提升 $\ge +0.02$）**；
- Staggered-YZ 在相同 25% 采样率下稳定优于 Static-YZ Grid；
- 在 Dryad 3P 完整 3-fold 上显著超过 `I0 + Gauss` 零假设（证明超越纯去噪）。

---

### Phase 2：神经元功能钙成像稀疏重建与波动保真验证（Neurofinder 跨鼠/跨实验室，预计 2–3 周）

**使用数据集（精简核心：仅用 Neurofinder 官方带标注训练集，按 `info.json` 真实小鼠 ID 零泄漏划分）**：
- **核心依据**：Neurofinder 官方测试集不公开神经元 ROI 标签，而其 19 个官方带标注训练集实测涵盖 **4 个独立实验室、10 只独立小鼠**（`00.00–00.03` 同属鼠 1 `an229716`，`00.04–00.07` 同属鼠 2 `an229717`，`00.08–00.11` 同属鼠 3 `an229719`，严禁同鼠不同深度跨集合拆分）。
- **精选 11 包（~12.2 GB，覆盖 9 只独立小鼠、4 个独立实验室）严格切分方案**：
  - **训练集（3 只独立小鼠，Svoboda 实验室，共 5 包）**：`00.00` + `00.01`（鼠 1 `an229716`, vS1, GCaMP6s）、`00.04` + `00.05`（鼠 2 `an229717`, vS1, GCaMP6s）、`02.00`（鼠 6 `anm_0216166`, vS1, GCaMP6s）；（如需扩容，可仅从鼠 1/2 增补 `00.02/00.03/00.06/00.07`）
  - **同实验室独立小鼠验证集（2 只未见小鼠，Svoboda 实验室，共 2 包）**：`00.08`（鼠 3 `an229719`，绝不让 `00.08–00.11` 进入训练集）与 `02.01`（鼠 7 `anm_0217488`）；
  - **跨实验室/跨脑区/跨指示剂独立小鼠外部测试集（4 只完全外部小鼠，3 个独立实验室，共 4 包）**：`01.00`（鼠 4 `L83`, UCL V1, GCaMP6s）、`01.01`（鼠 5 `L46`, UCL V1, GCaMP6s）、`03.00`（鼠 8 `jd098`, Columbia 海马 dHPC CA1, **GCaMP6f**）、`04.00`（鼠 9 `MM088`, Harvard 后肢 S1, GCaMP6s）。
- **物理观测域口径**：Neurofinder 原始像素属于真实双光子观测域 $R$（含自然散粒噪声），与 Dryad 3PM 同源，可直接复用 `PG-DC` 软数据一致性；配套 `regions/regions.json` 为专家手工标注的神经元 ROI 掩膜，用于直接提取所有真实神经元的精确 $\Delta F/F(t)$ 曲线与群体相关性。
- **可选扩展（后期按需/论文返修增强）**：DeepCAD-RT（#1 Synthetic 无噪 GT 仿真、#11 Mouse Pop、#2 Spines、#10 Neurites）、CaImAn Benchmark、Fuhrmann 2025 3P mPFC 钙成像、CASCADE（冻结脉冲推断评测器）。

**稀疏采样测试协议**：
- 慢轴行稀疏 $k_y \in \{2, 4, 8\}$（50%、25%、12.5% 扫描行数，即 $2\times, 4\times, 8\times$ 扫描提速）；
- 每个稀疏率下严格对比 **Static Line-Skipping（IRIS 类静态跳行）** vs. **PSIS Phase-Staggered Interleaved（v2 交错跳行）**，并可在 Neurofinder 原始高/中 SNR 上叠加可控泊松–高斯噪声做“稀疏 + 低光子”联合压力测试。

**公平对比基线**：
1. `Temporal/Spatial Interp`（单帧 Y-线性插值 + 局部时间插值）；
2. `I0 + Gauss / Temporal-Smooth`（时空平滑零假设对照）；
3. `IRIS-style 1D/2D Static Recon`（静态逐帧各向异性稀疏重建，无解耦与功能损失）；
4. `3D-UNet-L1`（常规 3D 时空 U-Net，L1 损失，用于展示传统 L1 造成的峰值衰减与伪同步）；
5. `SPARC-oracle`（仅作上限参考：假设额外拥有完美配准的稠密时间平均结构参考图）；
6. **`SPUR-v2 (PSIS + AD-Recon-Func + PG-DC + FuncLoss)`**（完整方法及逐项消融）。

**核心功能保真指标（基于 Neurofinder 专家标注 ROI 掩膜，缺一不可）**：
1. **单神经元 $\Delta F/F(t)$ 波形保真**：Pearson 相关系数 $r$、归一化 RMSE（nRMSE）、余弦相似度；
2. **钙瞬态动力学保真**：事件峰值相对误差 $|\hat A_{\text{peak}} - A_{\text{peak}}| / A_{\text{peak}}$（严格监控是否“削峰”！）、上升时间/触发延迟 $\Delta t_{\text{onset}}$（帧/ms）、瞬态检测 F1；
3. **神经环路群体完整性（反幻觉核心指标！）**：
   - 全视场成对神经元相关矩阵误差 $\|\mathbf{C}_{\text{pred}} - \mathbf{C}_{\text{GT}}\|_F / \|\mathbf{C}_{\text{GT}}\|_F$；
   - **近邻神经元（距离 $< 30\,\mu\text{m}$）伪相关偏移 $\Delta r_{\text{near}}$**（直接检测是否存在跨胞体空间串扰！）；
4. **下游神经元分割保真**：用标准 Suite2p / CaImAn（或统一分割管线）在重建视频上提取 ROI，与 Neurofinder 专家 `regions.json` 计算 Recall / Precision / F1；
5. **（可选）下游脉冲推断保真**：后续若引入冻结的 CASCADE 预训练模型，可补充比较重建 vs 原始 $\Delta F/F$ 的脉冲相关系数 $r_{\text{spike}}$。

**Gate 2（硬通过标准）**：
- 在 $k_y = 4$（4× 加速）下，在**同实验室独立小鼠验证集（`00.08`, `02.01`）与跨实验室外部测试集（`01.00`, `01.01`, `03.00`, `04.00`）**上，**PSIS + AD-Recon-Func** 相对静态跳行 `IRIS-style` 与 `3D-UNet-L1`：
  - 专家 ROI $\Delta F/F$ 中位 Pearson $r$ 显著提升（同实验室独立鼠 $r \ge 0.90$，跨实验室/跨指示剂零样本鼠较 `IRIS-style` 与 `3D-UNet-L1` 稳定提升 $\ge +0.05$）；
  - 峰值衰减相对误差降低 $\ge 30\%$（不明显削峰）；
  - 近邻神经元伪相关偏移 $|\Delta r_{\text{near}}|$ 显著低于 `3D-UNet-L1`（压制空间串扰）；
  - 无需额外稠密预扫参考栈即可逼近甚至在模拟漂移场景下超过 `SPARC-oracle`。

---

### Phase 3：不确定性物理校准与可恢复边界刻画（预计 1.5 周）

1. **物理散粒噪声校准验证（零新下载即可启动）**：
   - 在本地 **`MPM-3P-SQH`**（128×128×5000，0.56 photons/px/frame）与本地 **`FMD Two-Photon`**（`/data2/wjb/denoising-fluorescence-master/denoising/dataset/TwoPhoton_*`）上，检验 PG-DC 的噪声方差模型与异方差不确定性预测是否严格对齐真实物理误差分布。
2. **结构 + 功能联合校准评估（全部在未见独立个体上进行）**：
   - 在 MiniVess 独立鼠/大鼠、Dryad 3P 留一鼠及 Neurofinder 跨实验室独立小鼠上，评估像素级与 ROI 迹线级 90% 预测区间实测覆盖率（PICP 目标 $0.90 \pm 0.03$）、ECE、NLL；
   - Risk–Coverage（AURC）选择性审计：展示“按校准不确定性过滤前 10%–20% 高风险像素/时间点”后，拓扑假桥接率与 $\Delta F/F$ 峰值大误差率大幅下降；
   - 绘制**稀疏多光子重建物理可恢复相图（Recoverability Phase Diagram）**：横轴为采样稀疏度 $k_y$（2×/4×/8×），纵轴为光子信噪比/深度或目标尺寸（血管管径 / 胞体尺寸），清晰标出“可信恢复区 / 需谨慎置信带区 / 物理不可恢复区”。

**Gate 3（硬通过标准）**：
- 校准后在独立测试动物上，像素与 $\Delta F/F(t)$ 迹线的 90% 置信带实测覆盖率落在 $[0.86, 0.94]$；
- 不确定性与真实重建误差的 Spearman 相关 $\rho \ge 0.65$，且 AURC 显著优于单确定性模型基线与未校准方差。

---

### Phase 4（门控扩展与论文成稿，预计 2–3 周）

1. **条件触发的自监督验证**：直接在 Neurofinder 跨实验室独立小鼠钙视频上，测试基于 PSIS 的**跨帧互补行自监督学习（Cross-Frame Complementary-Line Self-Supervision）**，验证其在完全没有高 SNR 稠密真值时可达到有监督性能的 85%–95%。
2. **高水平期刊主图规划（6 张主图，完全对齐精简跨个体数据路线）**：
   - **Fig. 1**：科学问题与 SPUR-v2 全流程框架（对比静态跳行盲区 vs. PSIS 相位交错采集、AD-Recon 解剖–动力学解耦、PG-DC 软一致性与 U-Calib 置信带）；
   - **Fig. 2**：3D 血管结构跨个体/跨物种保真验证（MiniVess 63 小鼠 5-fold + 7 大鼠跨物种外部测试 + Dryad 3P 3-fold：专家 GT 拓扑 clDice/骨架召回、去噪零假设对照与深层 3P 深度衰减曲线）；
   - **Fig. 3**：神经元功能钙成像跨小鼠/跨实验室波形与动力学保真（Neurofinder 9 只独立小鼠 / 4 实验室：单细胞 $\Delta F/F$ 轨迹叠加、峰值衰减、上升延迟与跨实验室/跨 GCaMP6f 泛化）；
   - **Fig. 4**：神经环路群体完整性与下游细胞提取验证（近邻神经元成对相关性矩阵反串扰分析 + 重建后下游 ROI 分割 F1 与专家标注对比 + 模拟轴向漂移下对比 `SPARC-oracle`）；
   - **Fig. 5**：统计校准的结构可靠性图、$\Delta F/F(t) \pm \sigma(t)$ 置信包络与物理可恢复相图（含 `MPM-3P-SQH` 真实极低光子 3P 与 `FMD` 2P 散粒噪声校准）；
   - **Fig. 6**：严格消融实验、计算/显存效率对比及 Phase 4 跨帧互补行自监督泛化展示。

---

## 五、止损与风险控制规则（硬纪律）

1. **禁止“只追 PSNR、牺牲生物保真”**：任何变体若在提高 PSNR 的同时导致骨架召回率下降 $> 0.02$ 或钙峰值衰减加重 $> 5\%$，直接判负淘汰，不得美化解释。
2. **所有比较必须同训练步数、同有效 batch、同优化器更新次数**：永久杜绝 v1 `accum=2` 预算不等价 bug。
3. **跨动物/跨会话严格零泄漏划分**：任何折/测试集不得与训练集共享同一小鼠、同一视场或同一录像时段。
4. **GPU 安全规范**：严禁使用硬件不稳定的 **GPU 2**，仅使用 GPU 0 / 1 / 3 且监控显存与磁盘空间。
5. **诚实保留负结果**：所有执行正确但未达预期的消融或高稀疏失效区（如 $k_y=8$ 下极小树突棘不可恢复）均作为**物理可恢复边界**的正面科学发现如实报告。

---

## 六、最新阶段实证进展与门控记录（截至 2026-12-03）

### 6.1 Phase 0（VERIFIED / Gate 0 通过）
- 已在独立分支 `spur-mpm-v2` 完成四层物理与运行期隔离（`runs_v2/`、`cache_v2/`、`data_v2/` 均软链至 `/data2`，`isolation.py` 强制禁用 GPU 2 与拒绝跨界写 v1，AST 静态审计确认 `spur_mpm/v2` 对旧版导入数为 0），全量 82/82 单元测试（含 21 项 v1 归档安全测试）通过。

### 6.2 Phase 3 前置物理散粒噪声标定（VERIFIED，见 `reports/v2/phase3_shot_noise_calibration.md`）
- **`MPM-3P-SQH`（三只独立小鼠 3P 神经元）**：扣除 PMT 暗基线后三鼠 PTC 线性度 $R^2 = 0.966\text{--}0.9996$；PSIS $k_y=4$ 真实超低光子帧上 PG-DC 相对 Hard-DC 提升 **+1.41 ~ +2.91 dB** 且条纹比减半（`5.29× → 2.57×`, `8.54× → 4.34×`, `5.33× → 2.13×`），前两鼠 PICP@90% 达 **0.909 / 0.894**。
- **`FMD Two-Photon`**：4 组子集 $1/N$ 缩放律 $R^2 = 0.981\text{--}0.998$，25% 稀疏无配对快轴 X 估计器反演真实增益 $\alpha$ 误差最低 **0.27%**。
- **`Dryad 3P`**：三鼠分深度 SNR（0–300 / 300–600 / 600–900 µm）显著衰减（`21.3→5.5`, `20.1→6.0`, `20.6→3.4`），25% 稀疏快轴估计与全卷估计吻合至 4 位小数。

### 6.3 Phase 1 Dryad 3P 完整 3-Fold 留一鼠实证结果（VERIFIED，24/24 run，见 `reports/v2/phase1_dryad_3p_results.md`）
- **正结果 1（采样几何，Gate 1 采样项通过）**：同 25% 预算下，`staggered_yz` 在全部 2 种 3D 神经网络 × 3 折（**6/6 全胜**）稳定优于 `static`：`UNet3D-L1` `26.660 → 26.874 dB`（**+0.214 dB**，SSIM `+0.021`，HF-GC `+0.021`），`AD-Recon-Struct` `26.671 → 26.873 dB`（**+0.202 dB**，SSIM `+0.021`，HF-GC `+0.026`）；且显著超越去噪零假设 `I0 + opt Gaussian`（`26.340 → 26.873 dB`，**+0.533 dB**，HF-GC `+0.190`）。
- **负结果 1（PG-DC 在 Dryad 3P 上无可测增益，如实保留）**：`ad_recon_staggered_pg` (`26.873 dB`)、`hard` (`26.886 dB`)、`none` (`26.889 dB`) 缺失区 PSNR 极差仅 **0.0155 dB**（clDice 极差 `0.0042`），以含噪观测域 $R$ 作靶标时物理软一致性投影在 Dryad 3P 上无可测增益（与 `MPM-3P-SQH` 高 SNR 参考上的正收益形成对照）。
- **负结果 2（`AD-Recon-Struct` 相对 `UNet3D-L1` 在 Dryad 3P 像素/拓扑上零净增益，如实保留）**：`ad_recon_staggered_pg`（895K 参数）vs `unet3d_l1_staggered`（1.03M 参数）Missing PSNR 差 **`-0.001 dB`**（`26.873` vs `26.874 dB`），3D clDice `-0.0044`，Skel Recall `-0.0045`；$M=3$ 集成仅微增至 `26.897 dB`（`+0.024 dB`）。
- **U-Calib 进展与诚实差距**：`AD-Recon-Struct` + Split Conformal 相对常数方差 `UNet3D-L1` 将 ECE 由 `0.34 → 0.055–0.063`、AURC 降 **2.6×**（`0.00334 → 0.00127`），PICP@90% 均值 **0.884–0.890**；但受 Dryad 3P 单像素散粒噪声主导影响，缺失区单像素 `Spearman ρ = 0.246–0.254`（**未达 Gate 3 `≥ 0.65`**），且单鼠折间 PICP 波动较大（`0.822 / 0.873 / 0.967`）。
- **Sato 自动分割局限再证伪**：Dryad 3P 无手工 GT，参考锚定 Sato 在 600–900 µm 深层受噪声干扰严重（`I0+Gauss` 召回率暴跌至 `0.04`，且去噪更强的 `staggered_yz` 神经网络反获更低 Sato clDice），Gate 1 拓扑门控必须在 MiniVess 专家手工 3D GT 上裁定。

### 6.4 Phase 1 MiniVess 完整 5-Fold（70 例专家手工 3D GT，VERIFIED Wave 1，见 `reports/v2/phase1_minivess_results.md`）
- **正结果 1（`Staggered-YZ` 全面大胜，4/4 臂 × 5/5 折 = 20/20 全胜，Gate 1 采样项通过）**：在 70 例无 Sato 偏置的专家手工 3D GT 上，`Staggered-YZ` 相对 `Static` 同步大幅提升 PSNR 与拓扑指标：`UNet3D-L1` Missing PSNR **+0.795 dB**（`27.960 → 28.755 dB`）、3D clDice **+0.0382**（`0.6728 → 0.7110`）、**Skeleton Recall +0.0613（`0.6788 → 0.7401`）**且 Precision 同步升 `+0.0128`；`AD-Recon-Struct` Missing PSNR **+0.753 dB**、3D clDice **+0.0544**、Skeleton Recall **+0.0659**；同时 `unet3d_l1_staggered` 在 Missing PSNR（+0.921 dB）、HF-GC（+0.167）与 Skeleton Recall（`0.7401` vs `0.5872`, **+0.153**）上彻底击穿 `I0 + opt Gauss` 去噪零假设。
- **正结果 2（U-Calib 覆盖率精准命中 0.900）**：`ad_recon_staggered_topo` 5 折未见测试集 **PICP@90% = `0.900 ± 0.013`**（5/5 折全落 `[0.86, 0.94]`）、AURC 降 **3.9×**（`0.00191 → 0.00049`）、拒识前 20% 高不确定性体素后 MSE 风险降 **76.2%**、Spearman ρ 升至 **0.485**（仍低于 Gate 3 `0.65` 目标）。
- **负结果与止损诊断（`w_topo=0.25` 过重拉偏强度头，如实保留）**：`ad_recon_staggered_topo` 虽使 3D clDice 相对 `unet3d_l1_staggered` 升 **+0.0386**（`0.7110 → 0.7496`）、Skel Precision 升 `+0.0290`，但因 `w_topo=0.25` 梯度量级达强度损失 4 倍、直接通过锐利 sigmoid 扭曲了强度输出 `μ`，导致 Missing PSNR 降 **−1.730 dB**、Skeleton Recall 降 **−0.0430**（触发 §5 第 1 条止损线）。下一步 Wave 2 须做 `w_topo=0.0`（纯 `AD-Recon`）与 `w_topo=0.02` / 冻结分割头解耦消融，消除强度畸变后再判定 Gate 1 拓扑项。

### 6.5 当前外部数据进展（截至 2026-12-04）
- **MiniVess**：70/70 已上传核验并完成 Wave 1 全 5-fold 训评与伪彩可视化；注：EBRAINS 官方 `mv01..mv70.json` 未标注单卷物种归属，故统一按 70 独立个体严格 5-fold 零泄漏评测。
- **Neurofinder 11 包**：用户正在上传整理中，待整理完毕并确认 `/data2` 空间余量后启动 Phase 2 核验与训练。
