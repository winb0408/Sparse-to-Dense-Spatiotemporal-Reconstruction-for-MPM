# SPUR-MPM v2 · R7 创新升级实验计划与执行方案

> **适用分支**：`spur-mpm-v2`（基于 R6 归档提交 `5105190`；严禁改动 `PUR-MPM` 与历史 R1–R6 归档）  
> **目标期刊审美与证据标准**：*Nature Communications*（三层递进叙事：微血管 3D 结构 → 神经元结构与钙功能 → 真实三光子应用；完整 Source Data、严格零泄漏、诚实边界）  
> **硬件约束**：保留 GPU 安全门禁与 `/ssd2` 大产物落盘规范；**严禁在未通过前级单折/单种子止损门控前盲目铺开全量训练**。

---

## 一、总体战略：从“重型拼凑”收敛为「统一物理引导轻量框架（SPUR-MPM / PhysLite-3D, ~0.8M）」

放弃继续堆叠与显微钙成像帧率/域严重失配的重型预训练骨干（21.6M DINOv3 + 1.8M 0.3 Hz SRDTrans），将 R5/R6 的 `T1R / T2R` 重新定位为**“高参数量预训练迁移对照（23.4M）”**，以展示小模型在效率与低光保真上的双优特性；主力方法升级为**一套跨结构（ZYX）/功能（TYX）/三光子（3PM）完全统一、参数量不足 1.0M 的物理引导轻量 3D 重建框架**。

---

## 二、四大核心技术创新与精确源码定位

### 创新 1：噪声感知门控残差架构（`Noise-Conditioned Gated Residual`）——根治 1× 输给插值并打通三层统一

- **目标源码**：`spur_mpm/v2/models/blocks.py`、`spur_mpm/v2/models/ad_recon_struct.py`、`spur_mpm/v2/models/ad_recon_func.py`、`spur_mpm/v2/models/registry.py`
- **数学设计**：
  1. **以强解析插值 $I_{\text{st}}$ 为显式基准的门控残差**：
     $$\hat{\mu}^{(1)} = I_{\text{st}} + g(\mathbf{c}_{\text{phys}}) \odot \Delta\mu_\theta\!\left(Y_{\text{obs}},\, B_{\text{LOO}},\, I_{\text{st}},\, M,\, d_{\text{phys}};\, \mathbf{c}_{\text{phys}}\right)$$
     - 其中 $B_{\text{LOO}}$ 为 R6 已通过 71/71 门控的确定性留一基线 `v2_r6_temporal_loo`（结构 ZYX 端退化为各向异性空间平滑锚点）；
     - 门控系数 $g(\mathbf{c}_{\text{phys}}) = \sigma(\text{MLP}(\mathbf{c}_{\text{phys}}))$ 在空间/通道维度动态调制残差幅度，**初始偏置设为零初始化（使网络第 0 步精确等价于无偏强插值 $I_{\text{st}}$）**。
  2. **盲估物理条件向量 $\mathbf{c}_{\text{phys}}$（零测试集泄漏）**：
     $$\mathbf{c}_{\text{phys}} = \left[\log(\hat\alpha_{\text{obs}} + 10^{-4}),\; \log(\hat\sigma_{r,\text{obs}}^2 + 10^{-6}),\; \log k_y,\; \log r_{\text{aniso}}\right]$$
     - 全部来自仅观测像素（$M=1$）的盲估噪声与采样几何元数据（结构端 $r_{\text{aniso}} = \Delta z/\Delta y$；功能端 $r_{\text{aniso}} = 1/(f_s \cdot \Delta y)$）；
     - 通过轻量零初始化 FiLM 调制层 $\mathbf{h}' = (1 + \gamma(\mathbf{c}_{\text{phys}}))\odot \mathbf{h} + \beta(\mathbf{c}_{\text{phys}})$ 注入编码器与解码器各尺度，参数增量 `< 0.04M`。
- **预期效果**：
  - 1× 高光工况：FiLM 感知低 $\hat\alpha, \hat\sigma_r^2$，自动保护无偏大胞体信号不被过平滑，**确保 `ky=4 · 1×` 追平并反超 `I0_psis_st`**，并在小/暗/近邻胞体上凭跨帧与局部空间建模净胜插值；
  - 6× 低光工况：FiLM 感知高噪声水平，自动放开去噪与跨帧信息聚合，彻底解开 1×/6× 折衷枷锁。

---

### 创新 2：方差解耦 $\beta$-NLL + 轻量化两步展开 PG-DC（`2-Stage Unrolled PG-DC`）——同步解决细血管拓扑损失、6× 峰幅萎缩与行拼接缝

- **目标源码**：`spur_mpm/v2/losses/heteroscedastic.py`、`spur_mpm/v2/physics/pg_dc.py`、`spur_mpm/v2/models/ad_recon_func.py`、`spur_mpm/v2/models/ad_recon_struct.py`
- **子模块 2A：$\beta$-NLL 损失（消除 $1/\sigma^2$ 梯度摆烂）**
  $$\mathcal{L}_{\beta\text{-NLL}}(\hat{\mu}, \sigma^2, y) = \operatorname{stopgrad}\!\left((\sigma^2)^{\beta}\right) \cdot \left[\frac{(\hat{\mu} - y)^2}{2\sigma^2} + \frac{1}{2}\log\sigma^2\right], \qquad \beta = 0.5$$
  - 当 $\beta=0.5$ 时，均值头 $\hat\mu$ 的有效梯度权重从 $1/\sigma^2$ 提升为 $1/\sigma$（对细血管和稀疏钙峰不再放弃拟合），同时方差头 $\sigma^2$ 的驻点仍严格满足 $\sigma^2 = \mathbb{E}[(\hat\mu - y)^2]$，**完整保留 R6 的 90% 校准覆盖率与血管 Patch $\rho$ 排序优势**。
  - 在 `heteroscedastic.py` 中新增可配置参数 `beta_nll: float = 0.5`（默认 `0.0` 保持历史脚本 100% 向后兼容）。
- **子模块 2B：轻量化两步展开 PG-DC（根治观测/缺失行交界缝）**
  1. **Stage 1**：轻量 3D 骨干预测初场 $(\hat\mu^{(1)}, \sigma^{2(1)})$，经 FP32 `pg_soft_dc` 与观测行融合得到物理锚定场 $(\tilde\mu^{(1)}, \tilde\sigma^{2(1)}, w_{\text{obs}}^{(1)})$；
  2. **Stage 2**：接入极轻量 3 层 3D 残差精修头 `SeamRefineHead3D`（通道 `C=24`，参数量 `~0.04M`），输入 `concat([tilde_mu1, tilde_mu1 - I_st, w_obs1, M])`（并受 $\mathbf{c}_{\text{phys}}$ FiLM 调制），专门消除 `PG-DC` 引入的观测/缺失行边界跳变，输出精修场 $(\hat\mu^{(2)}, \sigma^{2(2)})$ 后再执行最终自适应软融合（训练期对 Stage 1 施加 `0.3×` 辅助监督，Stage 2 施加 `1.0×` 主监督）。
  - **预期验证指标**：6× 缝梯度比从 R6 的 `1.805 (T2R) / 2.349 (T0)` 显著压低至接近真值 `1.142`（目标 `< 1.35`）。

---

### 创新 3：双层物理几何与生物动力学先验损失（仅训练期生效，推理 0 额外开销）

#### 3A. 第一层（血管结构）：可微多尺度各向异性 3D Hessian / 结构张量脊线损失
- **目标源码**：`spur_mpm/v2/losses/structural.py`
- **动机**：R1 已证伪二值硬阈值 `soft-clDice`（拉爆亮度标定、管径误差翻倍）；改用完全平滑连续的物理微分几何先验，绝不破坏强度标定。
- **数学定义**：
  - 按每卷真实体素间距 $(\Delta z, \Delta y, \Delta x)$ 构造多尺度各向异性高斯平滑核 $\sigma_s \in \{1.0\,\mu\text{m},\; 2.0\,\mu\text{m}\}$（截断为合理体素核半径）；
  - 在多尺度平滑场 $U_s$ 上计算二阶导数构成的 3D Hessian 矩阵 $\mathbf{H}_s(U)$（6 个对称独立分量 $H_{zz}, H_{yy}, H_{xx}, H_{zy}, H_{zx}, H_{yx}$）及归一化 3D 梯度方向余弦；
  - 损失函数：
    $$\mathcal{L}_{\text{hessian}} = \sum_{s} \left(\left\|\mathbf{H}_s(\hat\mu) - \mathbf{H}_s(y)\right\|_1 + \lambda_{\text{dir}}\left(1 - \frac{\nabla U_s(\hat\mu)\cdot \nabla U_s(y)}{\|\nabla U_s(\hat\mu)\|\|\nabla U_s(y)\|+\epsilon}\right)\right)$$
  - 仅施加轻权重 `w_hessian = 0.05`（配合 $\beta$-NLL），在连续灰度空间中直接保住细毛细血管脊线连通性与管径轮廓，不引入任何二值化或分割头。

#### 3B. 第二层（钙功能）：非对称钙动力学 AR(1) 创新损失（`Asymmetric Calcium Innovation Loss`）
- **目标源码**：`spur_mpm/v2/losses/functional.py`
- **动机**：利用 GCaMP 钙瞬态“瞬时上升 + 指数衰减”的生物物理非对称性，在**零 ROI 标注依赖**的前提下同时打击 6× 误报与 70% 峰幅收缩。
- **数学定义**：
  - 根据录像 `info.json` 真实帧率 $f_s$ 与物理衰减时间常数 $\tau_{\text{decay}}$（默认 `0.8 s`，覆盖 GCaMP6s/6f 过渡带），计算一步指数衰减因子 $\gamma = \exp(-1/(f_s \tau_{\text{decay}}))$；
  - 在 $4\times 4$ 空间块池化去噪后的去基线信号 $\Delta F(t) = F(t) - B_{\text{LOO}}(t)$ 上定义生物物理一阶创新量（AR(1) 去卷积残差）：
    $$s(t) = \Delta F(t) - \gamma \Delta F(t-1)$$
  - 设计两项无泄漏物理约束：
    1. **非对称正向保峰项（对抗 70% 峰幅收缩）**：令真值创新正向门限 $\tau_+ = \text{MAD}(s_{\text{gt}})/0.6745 \cdot 2.0$，在 $s_{\text{gt}}(t) > \tau_+$ 处对欠预测施加 $w_{\text{under}} = 2.5$ 倍惩罚（过预测维持 $1.0$）：
       $$\mathcal{L}_{\text{innov+}} = \mathbb{E}\!\left[\mathbb{I}(s_{\text{gt}} > \tau_+)\cdot \left(w_{\text{under}}\operatorname{ReLU}(s_{\text{gt}} - s_{\text{pred}}) + \operatorname{ReLU}(s_{\text{pred}} - s_{\text{gt}})\right)\right]$$
    2. **负向动力学违背惩罚（压制 6× 对称散粒假阳性）**：在真值无明显负向跳变处（$s_{\text{gt}}(t) \ge -\tau_+$），惩罚预测信号违背指数衰减律的骤降伪影：
       $$\mathcal{L}_{\text{innov-}} = \mathbb{E}\!\left[\mathbb{I}(s_{\text{gt}} \ge -\tau_+)\cdot \operatorname{ReLU}\!\left(-s_{\text{pred}}(t) - 0.5\tau_+\right)\right]$$
  - 权重建议：`w_innov_pos = 0.25`, `w_innov_neg = 0.10`（消融门控可独立开关）。

---

### 创新 4：MPM/3PM 采集加速、组织热负荷与非线性光毒性定量物理模型 + 对称等预算帕累托分析

- **目标源码**：新增 `spur_mpm/v2/physics/photodamage.py` 与 `spur_mpm/v2/scripts/run_r7_photodamage_and_budget.py`（复用 `run_r6_p_budget.py` 接口）

#### 4A. 硬件采集加速比公式（诚实计入振镜回扫死区时间）
对于 $H \times W$ 帧尺寸、像素驻留时间 $t_{\text{dwell}}$、单行回扫死区占空比 $\rho_{\text{fly}} = t_{\text{flyback}} / (W t_{\text{dwell}} + t_{\text{flyback}})$、帧级 Y 回扫时间 $t_{\text{frame\_ret}}$：
$$T_{\text{frame}}(k_y) = \frac{H}{k_y} \cdot T_{\text{line}} + t_{\text{frame\_ret}}, \qquad S_{\text{acq}}(k_y) = \frac{T_{\text{frame}}(1)}{T_{\text{frame}}(k_y)} = \frac{H T_{\text{line}} + t_{\text{frame\_ret}}}{(H/k_y) T_{\text{line}} + t_{\text{frame\_ret}}}$$
- **典型参数敏感性表**（正文必须给出区间而非单一理想数字）：
  - **双向谐振扫描（Resonant-Galvo, 8 kHz, $H=512$, $t_{\text{frame\_ret}} \approx 1.0\text{–}2.0\,\text{ms}$, $T_{\text{line}}=62.5\,\mu\text{s}$）**：$k_y=2 \Rightarrow 1.88\text{–}1.94\times$，$k_y=4 \Rightarrow 3.37\text{–}3.66\times$，$k_y=8 \Rightarrow 5.56\text{–}6.46\times$；
  - **慢速高功率三光子振镜扫描（Galvo-Galvo 3PM, $T_{\text{line}}=0.5\text{–}2.0\,\text{ms}$, $t_{\text{frame\_ret}} \approx 2\,\text{ms}$）**：$k_y=2 \Rightarrow 1.98\text{–}1.99\times$，$k_y=4 \Rightarrow 3.88\text{–}3.97\times$，$k_y=8 \Rightarrow 7.53\text{–}7.88\times$（越慢的 3PM 扫描，帧回扫占比越小，稀疏扫描带来的实际硬件加速越接近理论 $k_y\times$！）。
  - **等预算三模式帧切换开销显式并列**：`P-A (ky1, kt4)` 最小帧切换、`P-B (ky2, kt2)` 2× 帧切换、`P-C (ky4, kt1)` 4× 帧切换。

#### 4B. 组织平均热负荷与 $m$ 阶非线性光毒性/光漂白定量换算
设多光子激发阶数为 $m$（2PM: $m=2$；3PM: $m=3$），单脉冲荧光产额 $S \propto P^m$。在跳过未采行（Pockels 盒/EOM 消隐，扫描占空比 $\eta_{\text{scan}} = 1/k_y$）并把采集光子数再降低 $D\times$（模拟低光倍率 $D \in \{1, 4, 6, 10\}$，对应瞬时峰值功率降至 $P' = P \cdot D^{-1/m}$）时：
1. **组织平均热负荷削减倍数（深脑 1300/1700 nm 3PM 水吸收核心红线）**：
   $$R_{\text{thermal}}(k_y, D, m) = \frac{Q_{\text{dense}}}{Q_{\text{sparse}}} = k_y \cdot D^{1/m}$$
2. **累积 $m$ 阶非线性光毒性 / 光漂白剂量削减倍数（$\int P(t)^m dt$，亦对应总收集荧光光子削减倍数）**：
   $$R_{\text{nonlinear}}(k_y, D) = k_y \cdot D$$

| 采样与光子工况 | 硬件有效扫描行数 | 2PM ($m=2$) 热负荷削减 | **3PM ($m=3$) 热负荷削减** | 非线性光毒性/总光子削减 | 典型适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Dense 1×（基准） | 100% | $1.0\times$ | $1.0\times$ | $1.0\times$ | 传统全扫基准 |
| `ky=2 · 1×` | 50% | $2.0\times$ | $2.0\times$ | $2.0\times$ | 轻度加速 / 极高保真 |
| `ky=4 · 1×` | 25% | $4.0\times$ | $4.0\times$ | $4.0\times$ | **高速高光活体记录** |
| `ky=2 · 6×` | 50% | $4.90\times$ | $3.63\times$ | $12.0\times$ | 温和稀疏 + 低功率 |
| **`ky=4 · 6×`（核心工况）** | **25%** | **$9.80\times$** | **$7.27\times$** | **$24.0\times$** | **突破深脑 3PM 热损伤极限** |
| `ky=4 · 10×` | 25% | $12.65\times$ | $8.62\times$ | $40.0\times$ | 极端深层/长时程压测 |
| `ky=8 · 6×` | 12.5% | $19.60\times$ | $14.54\times$ | $48.0\times$ | 失效边界探索 |

> **严谨边界声明**：上表成立的物理前提为“固定像素驻留时间 + EOM/Pockels 盒对跳过行实施光束消隐（blanking）”，且不宣称现有离线 GPU 推理速度（~3–7 fps）已达成实时在线闭环重建；热负荷换算在恒定重复频率与脉宽下给出，后续真实 3PM 上机实验将直接记录实测物镜下平均功率（mW）与曝光占空比进行实证核对。

#### 4C. 对称 25% 等扫描行预算神经对比（堵死 R6 最大逻辑漏洞）
在完全相同的 `25%` 扫描行预算与相同退化影片（`seed=20261209`, `[3, 1597)`）上，构建**三臂对称神经对比**：
- **`P-A (ky=1, kt=4) + 神经去噪`**：对每 4 帧采到的全帧序列，用轻量 3D 去噪器（同架构 `PhysLite-3D` `ky=1` 去噪模式）+ 冻结现成 `SRDTrans` 权重双对照去噪后，再做 PCHIP/线性时间插值；
- **`P-B (ky=2, kt=2) + 轻量主模型`**：同架构 `PhysLite-3D` 在 `ky=2, kt=2`（奇偶行交错隔帧）训练与推理，补齐缺失帧；
- **`P-C (ky=4, kt=1) + 轻量主模型`**：同架构 `PhysLite-3D` 在每帧 1/4 行训练与推理。
- **科学产出**：严格分解「采样分配增益」「同输入神经增益」「系统总增益」，并绘制 **热负荷削减倍数 × 采集加速比 vs Event F1 / 峰值保真度** 帕累托前沿。

---

## 三、第二层零泄漏精细分层协议与峰幅拆解规范

为精确回应论文第二层核心叙事（**1× 高亮大胞体** vs **6× 低光暗部小胞体**），在 `spur_mpm/v2/metrics/functional.py` 与评估脚本中新增**纯参考/专家标注驱动、零模型预测泄漏的 ROI 分层评估**：

1. **ROI 分层定义（仅使用专家掩膜与原始稠密参考 `clean_ref`，全测试片冻结于 `r7_roi_strata_manifest.json`）**：
   - **尺寸分层（按物理等效直径 $d_{\text{eq}} = 2\sqrt{A \cdot \Delta x \Delta y / \pi}$）**：
     - 小胞体（Small）：$d_{\text{eq}} < 10\,\mu\text{m}$（`ky=4` 下单帧命中行数仅 1–2 行，解析插值易漏采）；
     - 大胞体（Large）：$d_{\text{eq}} \ge 10\,\mu\text{m}$。
   - **信噪比/亮度分层（按各片参考基线 SNR / 中位荧光三分位）**：
     - 暗部胞体（Dim，片内下三分位） vs 高亮胞体（Bright，片内上三分位）。
   - **近邻拥挤度分层**：紧邻对（中心距 $10\text{–}22\,\mu\text{m}$ 且参考相关 $|r_{\text{GT}}| < 0.25$）vs 孤立胞体（最近邻 $> 25\,\mu\text{m}$）。
   - **四象限核心汇报表**：`1× Bright-Large`｜`1× Dim-Small`｜`6× Bright-Large`｜`6× Dim-Small`，强制并列 `I0_psis_st / I0_gauss / UNet3D / T0 / T2R (23.4M) / PhysLite-3D (0.8M)`。
2. **峰幅收缩拆解（彻底澄清 70% 萎缩成因）**：
   - 必须同时汇报两项指标（均采用 `[onset-5, onset-1]` 局域基线、原始 ADU 与 $\Delta F/F$ 双单位、中位数 [IQR]）：
     1. **Matched-TP 峰幅偏差%**：仅在成功检出的 1-to-1 匹配事件上计算，直接反映**模型本身的过平滑削峰程度**；
     2. **All-Ref（含 FN）峰幅偏差%**：在全部冻结参考事件上计算，反映**检出率 + 峰保真的综合系统表现**。

---

## 四、分阶段执行路线与硬止损门控（低算力优先）

| 阶段 | 任务内容 | 算力预算 | 硬过关 / 止损门控 |
| :--- | :--- | :---: | :--- |
| **Stage 0** | **独立复审与冻结**（本计划 + 额外独立审阅方盲审回帖；固化 `r7_roi_strata_manifest.json`、单测与 `photodamage.py`） | 0 GPU h | 双方无 P0 异议；全仓 CPU 单测 PASS；`PUR-MPM` 0 改动 |
| **Stage 1** | **第一层快速验证（MiniVess Fold 0 单折）**：在 `ADReconStruct` 上验证 **$\beta$-NLL ($\beta=0.5$) + 多尺度 3D Hessian 损失 + 噪声 FiLM** | 1–2 runs (~3–5 h) | **过关**：Missing PSNR 保持胜 `UNet3D-L1`（`>31.02 dB`），且 3D Dice / clDice **追平并反超 `UNet3D-L1`（`clDice > 0.8681`）**，Mondrian FG-PICP 保持 `[0.87, 0.93]`。过关则扩全 5 折并补 Dryad 3P；未过则止损分析 |
| **Stage 2** | **第二层核心突破（Neurofinder S1 `s0` 单种子）**：训练统一轻量 **`PhysLite-3D (~0.8M)`**（`I0_st` 门控残差 + 盲估 FiLM + `v2_r6_temporal_loo` + $\beta$-NLL + 2-Stage Unrolled PG-DC + AR(1) 创新损失），含最小消融（关 AR(1) / 关 2-Stage） | 1 主 run + 2 小消融 (~24–30 h) | **三大必达门控**：① `ky=4 · 1×` Event F1 **$\ge 0.537$**（终结 1× 输插值）；② `ky=4 · 6×` Event F1 **$\ge 0.385$**（显著拉开 `I0_gauss 0.340` 与旧 `T0 0.369`），Matched-TP 峰幅收缩较旧 `T0` 改善 **$\ge 15$ pp**，6× 缝梯度比 **`< 1.40`**；③ `Dim-Small` 分层相对插值净胜幅显著大于全集均值 |
| **Stage 3** | **对称预算、统计厚度与效率模型**：① `P-A / P-B / P-C` 三臂对称神经训练与评估；② 主模型补 `s1, s2` 构成 **3 seeds** + **LOLO-3（留 Svoboda）**；③ 模型参数量 / FLOPs / GPU 吞吐与硬件采集加速/光毒性帕累托表 | 5–6 runs (~40–50 h，分卡并行) | 产出完整 `metrics_per_movie.csv`、`roi_strata.csv`、`p_budget_symmetric.csv`、`photodamage_pareto.csv`、`model_efficiency.csv` 与 `SHA256SUMS.txt` |
| **Stage 4** | **第三层真实三光子实机验证（异步挂载）**：真实 3PM 数据采集到位后，直接调用冻结 `PhysLite-3D` 与 `run_r6_three_photon_replay.py`（升级版）执行实测功率/曝光核账与高保真重建验证 | < 1 h 推理 | 实测元数据 32 字段 + H1–H7 全绿；由 `PENDING_3P_ACQUISITION` 切换为 `VALIDATED_3P`，直接回填 Fig. 6 与 Table 1 |
| **Stage 5** | **Nature Communications 终稿图表与双盲终审**：将全量源数据填入 `MANUSCRIPT_TEMPLATE_NAT_COMM.md` 与 Fig. 1–6，保存逐点 Source Data CSV/XLSX，执行终审 | CPU-only | 0 断链、0 数值不一致、全量 Source Data SHA-256 锁定 |

---

## 五、本轮交付目录规范（`reports/v2/r7_20261230/`）

```text
reports/v2/r7_20261230/
├── review_r7_stage0.md              # 双独立审阅意见与修订记录
├── summary.md                       # R7 全量结论与诚实边界汇总
├── commands.sh                      # 一键复现命令清单
├── SHA256SUMS.txt                   # 全量表格/图表/源数据校验清单
├── tables/                          # 机器生成 CSV + Markdown/LaTeX 论文主表
│   ├── table1_datasets_and_photodamage.csv
│   └── table2_main_benchmark_and_efficiency.csv
├── source_data/                     # Nature Communications 强制要求的逐点源数据
│   ├── source_data_fig1_*.csv
│   ├── source_data_fig2_*.csv
│   ├── source_data_fig3_*.csv
│   ├── source_data_fig4_*.csv
│   ├── source_data_fig5_*.csv
│   └── source_data_fig6_*.csv
└── figures/                         # 终版矢量 PDF + 300/600 dpi PNG
    ├── fig1_framework_and_photodamage.{pdf,png}
    ├── fig2_layer1_vessel_structure.{pdf,png}
    ├── fig3_layer2_equal_budget_and_pareto.{pdf,png}
    ├── fig4_layer2_calcium_fidelity_strata.{pdf,png}
    ├── fig5_layer2_soma_mechanism_and_efficiency.{pdf,png}
    ├── fig6_layer3_real_3pm_application.{pdf,png}
    └── supp_fig1..5.{pdf,png}
```
