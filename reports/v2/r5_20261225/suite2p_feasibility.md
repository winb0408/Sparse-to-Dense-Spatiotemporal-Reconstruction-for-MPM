# R5 S2｜Suite2p 隔离安装可行性快速探测（≤5 分钟，只读）

**探测纪律**：未对 `threePM / photon / pumc / tirads_ai / base` 任何现有环境执行安装、升级、卸载或写入；未运行 `conda install/create`，未下载 wheel 到仓库。仅执行只读命令（`conda env list`、`pip index versions`、`pip install --dry-run --ignore-installed`、`curl` 拉 PyPI JSON、PyPI latency、磁盘余量）。  
**探测时间**：2026-12-26 00:54–00:58 CST（约 4 分钟）。

---

## 1　结论：Go（有条件，建议不装 / 降级采用现有固定检测器）

| 维度 | 结论 |
|---|---|
| **网络 / PyPI 可达性** | **可达**：`https://pypi.org/pypi/suite2p/1.2/json` HTTP 200（0.70 s）；`pip index versions suite2p` 返回 `suite2p (1.2)` 及 1.1.0→0.1.1 全历史版本；`files.pythonhosted.org` 0.38 s |
| **隔离 env 安装可行性** | **技术上可行**：`/ssd2` 空闲 2.0 TiB，在 `/ssd2/wjb/env_suite2p_r5` 新建独立 Python 3.10/3.11 env 不会触碰现有四个环境 |
| **依赖体积 / 复杂度** | **偏重**：`suite2p==1.2` 本体 0.69 MB，但强制依赖 `torch>=1.13.1`（cp311 Linux wheel ~547 MB；可 `--no-deps` 复用现有 torch 但需 ABI 对齐）、`numba>=0.57.0`、`scikit-learn>=1.1`、`cellpose>=4.0.1`（进而 `torchvision` / `segment_anything` / `fastremap` / `imagecodecs` / `roifile` / `fill-voids` / `opencv-python-headless` ~58 MB）、`scanimage-tiff-reader`、`scipy>=1.9.0`、`matplotlib` |
| **PyQt / numba 冲突风险** | **可规避**：PyQt6 / qtpy / pyqtgraph / rastermap 仅在 `[gui]` / `[all]` extra 中，核心 `pip install suite2p==1.2`（无 extra）**不引入 PyQt**。numba 是新引入依赖，与现有 `threePM` 的 numpy 2.2.6 有版本兼容风险，但独立 env 内可固定 `numpy<2.2` + `numba>=0.61` 解决 |
| **依赖求解实测** | `pip install --dry-run --ignore-installed --no-cache-dir suite2p==1.2` 在 90 s 超时未返回（PyPI JSON 可达但全量 backtracking 求解 >90 s）；`conda search -c conda-forge suite2p` 在 60 s 超时未返回（conda-forge repodata 索引慢） |
| **预计耗时** | 新建独立 env + 完整依赖下载 + 编译/安装约 **15–40 min**（受大 wheel 下载与求解制约），明显超过本探测 5 min 上限 |
| **R5 推荐** | **NO-GO for R5 主流程**：沿用统一预测缓存上的现有固定检测器做 `S2` 胞体可定位性压力测试，补微米距离与纯 IoU 匹配敏感性，明确标注稠密参照天花板 `0.161`。若指挥官决定仍需 Suite2p，再单开隔离 env 安装窗口并作为独立附加对照，不阻塞 `T0/T1/T2` 与 Fig. 2–5 |

---

## 2　实测证据明细

### 2.1 现有环境零改动核验

`conda env list`：`base`，`photon`，`pumc`，`threePM`（active），`tirads_ai`，另有 `/data2/wjb/vlm_qwen`。活动 `threePM`（Python 3.10.19）现状：

| 包 | 版本 | 备注 |
|---|---|---|
| numpy | 2.2.6 | 已有 |
| scipy | 1.15.3 | 已有 |
| torch | 2.6.0+cu124 | 已有 |
| cv2 | 5.0.0 | 已有 |
| skimage | 0.25.2 | 已有 |
| matplotlib | 3.10.8 | 已有 |
| tifffile | 2025.5.10 | 已有 |
| numba / sklearn / scanimage_tiff_reader / qtpy / PyQt6 | **未安装** | suite2p 核心依赖缺口 |

与探勘员 #9 一致：`suite2p` 在四个主要 conda 环境中均未安装；`scanpy` 亦未装。

### 2.2 PyPI 元数据（`suite2p==1.2`）

核心强制依赖（`extra ==` 以外）：
`importlib-metadata`, `natsort`, `tifffile`, `torch>=1.13.1`, `numpy>=1.24.3`, `numba>=0.57.0`, `matplotlib`, `scipy>=1.9.0`, `scikit-learn`, `cellpose>=4.0.1`, `scanimage-tiff-reader>=1.4.1`。

`cellpose==4.3` 强制依赖：`numpy>=1.20.0`, `scipy`, `natsort`, `tifffile`, `tqdm`, `torch>=1.6`, `torchvision`, `opencv-python-headless`, `fastremap`, `imagecodecs`, `roifile`, `fill-voids`, `segment_anything`。

GUI 可选依赖（**本次不装**）：`qtpy`, `superqt`, `pyqt6`, `pyqt6.sip`, `pyqtgraph`, `rastermap>=0.9.0`。因此**核心安装不会引入 PyQt/numba GUI 冲突**；仅需处理 numba 与 numpy 的 ABI 配对（在独立 env 固定 `numpy==1.26.4` + `numba==0.61.2` 或 `numpy==2.2.x` + `numba>=0.61`）。

### 2.3 体积与网络

- `suite2p-1.2-py3-none-any.whl` 0.69 MB，`cellpose-4.3-py3-none-any.whl` 0.20 MB（本体极小，负担在科学栈）。
- 大件示例：`numba` cp311 Linux wheel 3.8 MB，`scikit-learn` ~9.6 MB，`matplotlib` ~9.9 MB，`opencv-python-headless` ~57.7 MB，`torch` cp311 Linux wheel ~547 MB（若复用已有 `torch 2.6.0+cu124` 可省去）。
- PyPI 首页 0.70 s，files.pythonhosted 0.38 s → 网络本身不是瓶颈；瓶颈是全量依赖 backtracking（dry-run 90 s 未完）与 `conda-forge` repodata（60 s 未完）。
- `/ssd2` 空闲 2.0 TiB；隔离 env 预计占 2–4 GiB（复用 torch 则 <1 GiB）。

---

## 3　若决定安装的隔离方案（不在本轮执行）

```bash
# 仅作备选命令，本轮未执行；严格落在 /ssd2，不触碰现有环境
/data2/wjb/anaconda3/bin/conda create -p /ssd2/wjb/env_suite2p_r5 -y python=3.11 \
  -c conda-forge numpy=1.26.4 scipy numba tifffile scikit-learn matplotlib
/ssd2/wjb/env_suite2p_r5/bin/pip install --no-cache-dir "suite2p==1.2" \
  "torch==2.6.0" torchvision --extra-index-url https://download.pytorch.org/whl/cpu
# 注意：使用 CPU-only torch 可避免额外 ~1.5 GiB CUDA wheel；若需 GPU 加速（S2 不强制）则配 cu124。
```

**风险与边界**：Suite2p 的 ROI 勾选为算法代理而非专家 GT；`Dense_self_check` 对象 F1 仅 `0.161`（见 [`s1_structure_audit.md`](s1_structure_audit.md)），说明检测器本身在原始稠密录像上已大量漏检。即使装好 Suite2p，也必须在相同原始稠密录像上先跑同一检测器得到稠密参照，才能区分“检测器失败”与“稀疏重建失败”。R5 时间预算内优先推进强配对基线，Suite2p 仅列为可选附加。
