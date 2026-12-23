# R4-06 第二步：DIADEM Neocortical Layer 1 Axons 获取可行性核查（2026-12-24）

- 官方网站可达：`https://diadem.janelia.org/`（HTTP 200）→ `data_sets.html` / `neocortical_layer_1_axons_readme.html` / `data_set_downloads.html` 均可访问。
- 数据内容（页面核实）：Subset 1（6 image stacks，Training/Qualifier 的 SWCs 15–34）与 Subset 2（10 image stacks，Final Round），小鼠 C57/B6 Thy1 neocortical layer 1 axons；TIFF 图像栈 + SWC 金标准重建；页面注明 TIFF 无内嵌物理尺寸，须按数据集 README 配准（XS/Z 物理间距）。
- 下载链接：`https://diadem.janelia.org/datasets/Neocortical Layer 1 Axons.rar`（HTTP 200, `application/x-rar-compressed`, Content-Length **75,937,158 B ≈ 72.4 MiB**），无需登录。
- 环境：本机有 `/usr/bin/unrar` 可解压；但实际下载 72.4 MiB 在 60 s 超时内未完成（站点限速/网络慢），本次会话未完成获取与解压。
- 结论：链接与压缩包公开可得（HTTP 200，unrar 可用），但本次下载受传输速度阻塞未完成（60 s 超时）；将其用于 R4-06 三维轴突中心线精确率/召回/分叉/断裂评估仍需 (a) 下载并解压 TIFF 栈与 SWC，(b) 核对 X/Z 物理间距并完成坐标配准（页面未内嵌物理尺寸），(c) 冻结轴突物理容差评价协议；本轮 R4-06a 先完成“胞体可检出性”零训练自动检测评估，3D 轴突形态评估不宣称完成，声明显式收窄。
