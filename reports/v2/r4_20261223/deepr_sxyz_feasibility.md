# R4-07 DeepR-SXYZ 源码可行性核查与协议适用条件（阻塞：无完整系统对比条件）

**核查日期**：2026-12-23
**外部仓库**：[Norland2/DeepR-SXYZ](https://github.com/Norland2/DeepR-SXYZ) @ `2986d083b2de03e32d049056217944dab776920f`
**论文**：*Small Methods* 10.1002/smtd.202501513（三光子稀疏体重建框架）
**结论级别**：落入 R4-07 决策表第 4 档——**阻塞/不具备完整系统对比条件**。交付差距清单、可复核源码取证日志与适用条件表；不魔改外部半成品代码、不填虚构分数、不做跨论文胜负排序。正文保留为相关工作，不阻塞主线。

---

## 1. 仓库元数据核查（GitHub API，2026-12-23 复查）

| 项目 | 核实结果 |
| --- | --- |
| `full_name` | `Norland2/DeepR-SXYZ` |
| 创建 / 最后推送 | `2025-06-10T07:15:32Z` / `2025-06-10T07:18:20Z`（单次初始提交，其后无更新） |
| 默认分支 | `main` |
| 许可证 | `Apache-2.0` |
| Releases / 预训练权重 | `[]`（0 Releases）；仓库树内无 `ckpt/*.pkl` 或任何权重文件 |
| 源码文件清单（关键） | `README.md`, `Trainer.py`, `dataset.py`, `train.py`, `config.py`, `benchmark/Predict_two2five.py`, `benchmark/utils/pytorch_msssim.py`, `model/flow_estimation.py`（EMA-VFI 改写） |

**源码获取命令（可复核）**：
```bash
curl -s https://raw.githubusercontent.com/Norland2/DeepR-SXYZ/2986d083b2de03e32d049056217944dab776920f/README.md
curl -s https://raw.githubusercontent.com/Norland2/DeepR-SXYZ/2986d083b2de03e32d049056217944dab776920f/Trainer.py
curl -s https://raw.githubusercontent.com/Norland2/DeepR-SXYZ/2986d083b2de03e32d049056217944dab776920f/benchmark/Predict_two2five.py
curl -s https://raw.githubusercontent.com/Norland2/DeepR-SXYZ/2986d083b2de03e32d049056217944dab776920f/dataset.py
curl -s https://raw.githubusercontent.com/Norland2/DeepR-SXYZ/2986d083b2de03e32d049056217944dab776920f/train.py
```
上述文件均已在 `/tmp/deepr_audit/` 下载核对（2026-12-23，见本次会话日志）。

## 2. 核心发现：缺少论文流程中的关键阶段

论文 *Small Methods* 2026 的 DeepR-SXYZ 描述为“XY 稀疏超分 CNN + Z 层间 SDA Transformer”的两阶段三光子体数据恢复框架。但该仓库实际内容：

1. **完全缺失 XY 稀疏超分（in-plane）阶段**：仓库无任何 XY 稀疏输入→稠密重建的模型或入口；全部代码直接对 RGB 图像做**帧插值**（Z 轴层间预测），训练数据为 Vimeo90K 视频帧列表（`VimeoDataset`，`tri_trainlist.txt`/`tri_testlist.txt`）。
2. **模型骨干为 EMA-VFI 视频插帧改写**：`train.py` 写 `SummaryWriter('log/train_EMAVFI')`，训练日志命名为 `train_EMAVFI`，`MODEL_CONFIG` 采用 RIFE/EMA-VFI 系列 `F=32, depth=[2,2,2,4,4]` 配置；与论文命名/两阶段流程不一致，为早期实验性半成品。
3. **无可用预训练权重**：`Trainer.py#L36-L42` 从 `ckpt/{name}.pkl` 加载且 `strict=False` 忽略不匹配键——仓库无该权重文件；即便存在，也需核验其与 `MODEL_CONFIG` 的层匹配率（`strict=False` 允许静默缺失核心层）。
4. **物理协议不对等**：
   - 论文设置：稀疏 256²、1.2 µs/像素、Z 步长 16 µm → 稠密 512²、3.2 µs/像素、2 µm（XY 与 Z 联合 8× 往返）。
   - 本项目：回顾性 25% 扫描行预算（ky=4, kz=1, TYX），或 ZYX 25%（ky/kz=2）— 采样轴语义、驻留时间、Z 步长、光子预算与论文不可直接换算。
   - 仓库代码只处理 2D RGB 插帧（Vimeo90K 数据，`cv2.imread` BGR→RGB、9 帧堆叠 `(9,3,H,W)`），并非三光子 ZYX 原生栈格式（uint16 强度、各向异性体素、无 RGB 通道）。

## 3. 接口缺陷表（逐文件核实，行号为 @2986d08）

| 位置 | 实际代码/行为 | 缺陷与后果 | 复核方式 |
| --- | --- | --- | --- |
| `Trainer.py#L12` | `class Model: def __init__(self):` 无参数 | `benchmark/Predict_two2five.py` 调用 `Model(-1)` → `TypeError: __init__() takes 1 positional argument but 2 were given` | 静态检查签名；直接导入调用即崩 |
| `Trainer.py#L36-L42` | `torch.load(f'ckpt/{name}.pkl')` + `load_state_dict(..., strict=False)` | 仓库无 `ckpt/*.pkl`、0 Releases；`strict=False` 静默允许大量缺失/多余键，参数覆盖率不可证实 | 检查仓库树与 Releases API |
| `benchmark/Predict_two2five.py#L37` | `model = Model(-1)` | 与上述 `__init__` 无参冲突，入口不可运行 | 签名比对 |
| `benchmark/Predict_two2five.py` | `imgs = [cv2.imread(... img{i}.png) for i in range(5)]`，只读取 `imgs[0]` 和 `imgs[4]` 预测 `imgs[2]`/`imgs[1]`/`imgs[3]` | 仅做 Z 层间（0,4 端点）插帧演示；**与 XY 稀疏超分无关**；若要用作“DeepR-SXYZ 完整方法”对比则名不副实 | 阅读主循环 L80-L115 |
| `dataset.py#L68-L86` | `for i in range(9): ...` 直接堆叠 9 张 RGB 图 → 返回 `(9,3,H,W)`（`torch.stack(imgs_tensor)`） | 与 `train.py` 的 `imgs[:, 0:6]` 切输入一致性需核实；9 帧序列是任意“假设 9 层输入”，非论文三光子层结构；RGB 处理不适用于单通道荧光 | 阅读 `getimg`/`__getitem__` |
| `dataset.py#L7` | 全局 `device = torch.device("cuda" if ...)` | 默认绑定 CUDA，无 CPU 回退处理；多卡/DDP 残留 | 源码检查 |
| `train.py` | `from torch.utils.data import DataLoader` + `DistributedSampler` 未使用；`SummaryWriter('log/train_EMAVFI')`；全局 `device = torch.device("cuda")` | 代码为修修补补的 EMA-VFI 训练脚本，非完整可复现两阶段系统 | 源码检查 |
| `README.md` | 仅 9 行，依赖 `torch 1.8.0` / `python 3.8` / `cv2` + `python benchmark/**dataset**.py --model **model[ours]**` | 无安装/数据/权重/复现说明；`**` 为 markdown 粗体误写进命令；无法按其文档运行 | 阅读 README |

## 4. 物理与采样适用条件表（DeepR-SXYZ 论文 vs 本项目）

| 维度 | DeepR-SXYZ 论文设置 | 本项目 SPUR-MPM v2 设置 | 可否直接对齐 |
| --- | --- | --- | --- |
| 采样几何 | XY 稀疏 256² → 稠密 512²；Z 16 µm → 2 µm（8×） | 行级稀疏：ky=4/1×/6×/10× TYX；结构 ZYX 25% 行（ky=2,kz=2 或 ky=4,kz=1） | **否**：缺 XY 超分阶段与原生 Z 栈几何 |
| 扫描时间 / 驻留 | 1.2 µs/px（稀疏） vs 3.2 µs/px（稠密） | 回顾性 25% 行预算（无驻留/激光功率实测） | 仅在有实机参数时可比，当前不可 |
| 模态/通道 | 多光子 RGB 伪彩?（仓库代码用 BGR/RGB PNG） | 单通道 uint16 强度（TYX / ZYX） | **否**：通道语义与数值尺度不同 |
| Z 轴物理间距 | 16 µm → 2 µm | MiniVess/Dryad 原始 dz∈[2,10] µm 不等 | 需重采样，破坏原始物理尺度 |
| 训练数据 | Vimeo90K（自然视频 RGB） | 回顾性稀疏模拟（同一测试录像/模拟退化） | **不可**直接比 |
| 评估工具 | 仅在 `Predict_two2five.py` 内置 PSNR/SSIM | 统一物理域 ΔF/F、clDice、事件 F1、U-Calib 等 | 不能跨论文评分排序 |
| 预训练权重 | 未发布（0 Releases，无 pkl） | 自有轻量 <1.5M 模型 | **阻塞**：无对方权重，复训需完整代码 |

**结论**：当前只能对“论文声称的 DeepR-SXYZ 完整系统”给出**适用条件表**作为相关工作；代码仓库仅是缺 XY 阶段、缺权重、接口不匹配的 EMA-VFI 层间插帧试验版，无法构成合格的系统级对照。若未来作者发布完整实现与权重，可按 R4-07 决策表在共同协议（Dryad 3P 全卷 PSNR 为主、共同缺失区 PSNR/SSIM/细血管盲评/计算代价）进行**一次**合格对照；在此之前不强行改写外部代码凑分，不填任何 DeepR-SXYZ 数值。

## 5. 对本次归档的影响

- 在最终报告的主表 1 中，DeepR-SXYZ 仅列入相关工作总结与适用条件表，不进入定量对照面板。
- 保留更正后的措辞：不再称 DeepR-SXYZ 为“纯静态、仅 PSNR”的方法；其论文报告了三光子稀疏超分与层间 Transformer；但公开仓库当前不具备复现条件。
- 不阻塞 R4-02/R4-03/R4-04/R4-05/R4-06 主线。
