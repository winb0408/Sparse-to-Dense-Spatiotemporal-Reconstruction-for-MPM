# SPUR-MPM v2 精简跨个体数据集下载清单与上传目录说明

> **版本说明（2026-12-02 精简修订）**：本清单采用**“极简核心 + 严格跨个体零泄漏”**路线——只需手动下载 **MiniVess（2–5 GB）** 与 **Neurofinder 精选 11 包（12.2 GB）**，总下载量仅 **~15–18 GB**，即可完整支撑 Phase 1（3D 结构跨小鼠/跨物种）与 Phase 2（2D+T 钙功能跨小鼠/跨实验室/跨指示剂）的高标准有监督验证。其余数据集统一降级为后期按需扩展项，现阶段**无需下载**。
>
> **存储空间提示**：当前 `/ssd1` 分区剩余空间紧张，而 `/data2/wjb/` 剩余约 **98 GB**。v2 补充数据集的**物理预留上传目录**位于 `/data2/wjb/SPUR_MPM_v2_data/`，并已在 `/ssd1/wjb/Data/SPUR_MPM_v2` 和 `/ssd1/wjb/SPUR-MPM/data_v2` 建立软链接——**上传至上述任一路径都会自动写入 `/data2`，不会占用 `/ssd1` 空间。**

---

## 一、本地已有可直接使用的数据集（无需下载）

以下 3 组数据集已核实存在于服务器本地，已在 `data_v2/00_existing_local/` 下建立只读软链接：

| 序号 | 数据集 | 本地真实路径 | 个体规模与模态参数 | v2 中的用途 |
|---|---|---|---|---|
| L1 | **Dryad 3P 脑血管（Stas et al., JBO 2026）** | `/ssd1/wjb/Data/Dryad_3PM` | **3 只独立小鼠（`M1`, `M2`, `M3`）**，10 个 3P 1340 nm 活体血管栈；0.98 µm XY / 5.0 µm Z，0–900 µm | **Phase 1 核心**：完整 3-fold 留一鼠深层 3P 血管验证 & 与 v1 历史基线衔接 |
| L2 | **MPM-3P-SQH 超低光子 3P 细胞视频** | `/ssd1/wjb/Data/MPM-3P-SQH` | 3P 实测极低光子 TYX 视频（128×128×5000 @ 0.56 photons/px/frame，含高 SNR 平均参考） | **Phase 3 核心**：真实 3P 散粒噪声物理标定与异方差不确定性校准 |
| L3 | **FMD Two-Photon（Zhang et al., CVPR 2019）** | `/data2/wjb/denoising-fluorescence-master/denoising/dataset` | 真实 2P 鼠脑与 BPAE 细胞（`TwoPhoton_MICE`, `TwoPhoton_BPAE_G/R/B`，含 `raw/avg2/4/8/16/gt`） | **Phase 3 核心**：真实 2P 泊松–高斯噪声多 SNR 校准验证 |

---

## 二、核心必下数据集（P0，总计约 15–18 GB）

### 2.1 第一阶段结构重建（P0）：MiniVess

| 字段 | 说明 |
|---|---|
| **数据集名称** | **MiniVess** (Poon et al., *Scientific Data* 2023) |
| **个体规模与切分** | **70 个独立个体**（63 只成年小鼠 C57BL/6 & CD1 + 7 只 EGFP Wistar 大鼠，共 70 个 3D 栈），附**专家手工 3D 血管分割真值**。切分方式：63 只小鼠做 **5-fold 留动物交叉验证**，7 只大鼠作**跨物种零样本外部测试** |
| **核心价值** | 彻底摆脱自动 Sato 阈值的循环偏置，严格评测 3D Dice、3D clDice、Skeleton Precision/Recall、Betti 拓扑误差与管径误差 |
| **官方下载链接 / DOI** | EBRAINS 仓库（DOI `10.25493/HPBE-YHK`）：https://search.kg.ebrains.eu/instances/bf268b89-1420-476b-b428-b85a913eb523 <br>配套代码：https://github.com/ctpn/minivess |
| **下载内容与大小** | 全部 3D 原始栈 + 专家手工分割掩膜（NIfTI/raw，约 **2–5 GB**；EBRAINS 需免费注册后点击 Download） |
| **上传目标目录** | `/data2/wjb/SPUR_MPM_v2_data/01_struct_minivess/`（软链：`/ssd1/wjb/Data/SPUR_MPM_v2/01_struct_minivess/`） |

---

### 2.2 第二阶段功能钙成像（P0）：Neurofinder 官方带标注训练集精选 11 包

> **为什么只用训练集并按小鼠切分？** Neurofinder 官方测试集不公开专家神经元 ROI 标签（`regions.json`），而我们直接从 S3 远程读取全部 19 个官方训练压缩包内的 `info.json` 后确认：这 19 个训练集涵盖 **4 个独立实验室、10 只独立小鼠**。其中 `00.00–00.03`、`00.04–00.07`、`00.08–00.11` 分别为同一只小鼠的不同成像深度，**严禁将同一只小鼠的不同深度拆入训练集与验证/测试集**。

#### A. 精选 11 包官方 S3 直链与严格跨个体划分（合计 ~12.2 GB，覆盖 9 只独立小鼠、4 个实验室）

全部上传至：`/data2/wjb/SPUR_MPM_v2_data/08_func_neurofinder/`（软链：`/ssd1/wjb/Data/SPUR_MPM_v2/08_func_neurofinder/`）

| 划分角色 | 压缩包与官方 S3 直链（均已验证 HTTP 200） | 独立小鼠 ID（实测自 `info.json`） | 实验室 / 脑区 / 指示剂 | 深度 / 帧率 / 分辨率 | 维度 $(H, W, T)$ | 大小 |
|---|---|---|---|---|---|---|
| **训练集** | [neurofinder.00.00.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.00.zip) | 鼠 1 (`an229716`) | Svoboda (Janelia) / vS1 / GCaMP6s | 196 µm / 7 Hz / 1.15 px/µm | $512 \times 512 \times 3024$ | 1.04 GB |
| **训练集** | [neurofinder.00.01.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.01.zip) | 鼠 1 (`an229716`) | Svoboda (Janelia) / vS1 / GCaMP6s | 242 µm / 7 Hz / 1.15 px/µm | $512 \times 512 \times 3024$ | 1.05 GB |
| **训练集** | [neurofinder.00.04.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.04.zip) | 鼠 2 (`an229717`) | Svoboda (Janelia) / vS1 / GCaMP6s | 186 µm / 7 Hz / 1.15 px/µm | $512 \times 512 \times 3107$ | 937 MB |
| **训练集** | [neurofinder.00.05.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.05.zip) | 鼠 2 (`an229717`) | Svoboda (Janelia) / vS1 / GCaMP6s | 222 µm / 7 Hz / 1.15 px/µm | $512 \times 512 \times 3755$ | 1.11 GB |
| **训练集** | [neurofinder.02.00.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.02.00.zip) | 鼠 6 (`anm_0216166`) | Svoboda (Janelia) / vS1 / GCaMP6s | 200 µm / 8 Hz / 1.15 px/µm | $512 \times 512 \times 8000$ | 1.81 GB |
| **同域独立验证** | [neurofinder.00.08.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.08.zip) | 鼠 3 (`an229719`) | Svoboda (Janelia) / vS1 / GCaMP6s | 199 µm / 7 Hz / 1.15 px/µm | $512 \times 512 \times 2908$ | 947 MB |
| **同域独立验证** | [neurofinder.02.01.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.02.01.zip) | 鼠 7 (`anm_0217488`) | Svoboda (Janelia) / vS1 / GCaMP6s | 200 µm / 8 Hz / 1.15 px/µm | $512 \times 512 \times 8000$ | 1.68 GB |
| **跨实验室测试** | [neurofinder.01.00.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.01.00.zip) | 鼠 4 (`L83`) | Häusser (UCL) / V1 / GCaMP6s | 185 µm / 7.5 Hz / 0.80 px/µm | $512 \times 512 \times 2250$ | 989 MB |
| **跨实验室测试** | [neurofinder.01.01.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.01.01.zip) | 鼠 5 (`L46`) | Häusser (UCL) / V1 / GCaMP6s | 150 µm / 7.5 Hz / 0.80 px/µm | $512 \times 512 \times 1825$ | 727 MB |
| **跨实验室测试** | [neurofinder.03.00.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.03.00.zip) | 鼠 8 (`jd098`) | Losonczy (Columbia) / **dHPC CA1** / **GCaMP6f** | SP 层 / 7.5 Hz / 1.70 px/µm | $498 \times 490 \times 2250$ | 974 MB |
| **跨实验室测试** | [neurofinder.04.00.zip](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.04.00.zip) | 鼠 9 (`MM088`) | Harvey (Harvard) / 后肢 S1 / GCaMP6s | 195 µm / 6.75 Hz / 0.80 px/µm | $512 \times 512 \times 3000$ | 980 MB |

#### B. Neurofinder 其余 8 个官方训练子集归属备忘（暂无需下载）

- **鼠 1 (`an229716`) 其余深度**：`00.02`（285 µm）、`00.03`（328 µm）——后期若需扩充训练集样本量可补下；
- **鼠 2 (`an229717`) 其余深度**：`00.06`（254 µm）、`00.07`（292 µm）——后期若需扩充训练集样本量可补下；
- **鼠 3 (`an229719`) 其余深度**：`00.09`（227 µm）、`00.10`（270 µm）、`00.11`（306 µm）——严禁进训练集，仅可扩充验证集；
- **鼠 10 (`SCc41`, Harvey PPC)**：`04.01`（120 µm，仅 **3 Hz** 帧率过慢）——暂不下载，后期仅按需作低帧率压力测试。

---

## 三、后期按需可选扩展（Optional — 现阶段无需下载）

以下数据集预留目录仍保留在 `/data2/wjb/SPUR_MPM_v2_data/`，仅在主线跑通后用于论文返修或进一步增强实验（如无噪合成仿真消融、树突棘亚细胞结构、真实深脑 3P 钙活动或电生理脉冲反演）：

| 类别 | 数据集名称 | 适用场景 | 官方链接 / DOI | 预留目录 |
|---|---|---|---|---|
| 可选结构 | **DeepD3** (Fernholz et al., *PLOS Comput. Biol.* 2024) | 2P 树突与树突棘 3D 专家标注（需同下 Training + Validation + Benchmark） | https://zenodo.org/records/7590772 （DOI `10.5281/zenodo.7590772`） | `02_struct_deepd3/` |
| 可选功能 | **CaImAn Benchmark** (Giovannucci et al., *eLife* 2019) | 6 实验室、9 组独立小鼠长时程 2P 钙视频（含额外独立鼠 `J115/J123/K53/YST`） | https://zenodo.org/records/1659149 （DOI `10.5281/zenodo.1659149`） | `08_func_neurofinder/`（或单独建子目录） |
| 可选功能 | **DeepCAD-RT #1 Synthetic** (*Nat. Biotech.* 2022) | NAOMi 无噪 GT 仿生钙成像，用于可控低光子 + 稀疏联合仿真消融 | https://zenodo.org/records/6254739 （DOI `10.5281/zenodo.6254739`） | `03_func_deepcad_synthetic/` |
| 可选功能 | **DeepCAD-RT #11 / #2 / #10** (*Nat. Biotech.* 2022) | 实测鼠脑皮层/树突棘/神经突高/低 SNR 配对（注意：未标动物 ID，严禁集内声称跨鼠泛化） | `#11`: https://zenodo.org/records/6299096 <br>`#2`: https://zenodo.org/records/6275571 <br>`#10`: https://zenodo.org/records/6299076 | `04_func_deepcad_mouse_pop/` <br>`05_func_deepcad_mouse_spines/` <br>`07_func_deepcad_mouse_neurites/` |
| 可选 3P | **Fuhrmann et al. 2025 3P mPFC** (*Commun. Biol.* 2025) | 真实活体深脑 3P 树突棘与钙活动（仅作零样本外部测试） | https://doi.org/10.5061/dryad.tqjq2bw90 | `06_3p_fuhrmann_mpfc/` |
| 可选评测 | **CASCADE** (Rupprecht et al., *Nat. Neurosci.* 2021) | 冻结预训练脉冲推断模型，补充下游 spike 相关性评测 | https://github.com/HelmchenLabSoftware/Cascade | `09_eval_cascade/` |
| 可选泛化 | **SUPPORT** (Eom et al., *Nat. Methods* 2023) | 高速电压/斑马鱼钙成像跨指标泛化 | https://zenodo.org/records/8176722 | `10_opt_support/` |

---

## 四、上传后自检与空间预算

1. **无需提前解压或改名**：直接把 MiniVess 原始文件上传至 `01_struct_minivess/`、将 11 个 `neurofinder.XX.XX.zip` 上传至 `08_func_neurofinder/` 即可。上传完成后告知我，我会运行统一的元数据与动物 ID 校验脚本并生成只读 `manifest_v2.json`。
2. **总空间预算**：
   - **核心必下（P0）**：MiniVess（2–5 GB）+ Neurofinder 精选 11 包（12.2 GB，解压后约 18–22 GB）= 压缩包约 **15–18 GB**（含解压约 25–30 GB），远低于 `/data2` 剩余 **98 GB** 的安全红线。
