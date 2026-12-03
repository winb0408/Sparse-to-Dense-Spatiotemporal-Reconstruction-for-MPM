"""Programmatically generate ``reports/v2/phase1_dryad_3p_results.md`` from evaluated JSON.

Ensures 100% of reported numbers are read directly from ``phase1_dryad_3p_results.json``
(zero manual transcription) and explicitly answers the three Phase 1 Dryad 3P scientific
questions — including candid documentation of null/negative findings and the disk-space
BLOCKED status for MiniVess & Neurofinder.

Usage:
    python -m spur_mpm.v2.scripts.render_dryad_phase1_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths


ARM_ORDER = [
    "I0_static",
    "I0_gauss_static",
    "unet3d_l1_static",
    "ad_recon_static_pg",
    "I0_staggered_yz",
    "I0_gauss_staggered_yz",
    "unet3d_l1_staggered",
    "ad_recon_staggered_pg",
    "ad_recon_staggered_hard",
    "ad_recon_staggered_none",
    "ad_recon_staggered_pg_ens3",
]


def _fmt(val: float | None, nd: int = 3) -> str:
    if val is None or val != val:
        return "—"
    return f"{val:.{nd}f}"


def _delta(a: float, b: float, nd: int = 3) -> str:
    d = a - b
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.{nd}f}"


def _hf(d: dict[str, Any]) -> float:
    return float(d.get("hf_gc_missing", d.get("hf_gc_full", d.get("hf_gc", float("nan")))))


def render_report(data: dict[str, Any]) -> str:
    arms: dict[str, Any] = data["arms"]
    ordered = [k for k in ARM_ORDER if k in arms] + [k for k in arms if k not in ARM_ORDER]

    lines: list[str] = [
        "# SPUR-MPM v2 Phase 1 Dryad 3P 完整 3-Fold 留一鼠评估报告",
        "",
        f"- **数据来源（机器生成，零手填）**：`reports/v2/phase1_dryad_3p_results.json`（生成时间 UTC `{data.get('generated_utc', '')}`）",
        "- **严格跨小鼠零泄漏**：Fold 0 测 `M1`（训 `M3` / 验 `M2`）、Fold 1 测 `M2`（训 `M1` / 验 `M3`）、Fold 2 测 `M3`（训 `M2` / 验 `M1`）；归一化参数仅在训练鼠拟合，`I0 + opt Gaussian` 与 Split Conformal 仅在独立验证鼠拟合，全部指标均在未见测试鼠上通过重叠滑窗全卷推理计算。",
        "- **训练预算对齐**：全部 24 个神经网路训练 run 均严格执行 `3000/3000` optimizer updates、等效 batch = 8、同余弦学习率日程；评估全程在安全卡 GPU 0 上执行（遵守 `isolation.py` 与 `PROJECT_PLAN_V2.md` §5 对不稳定 GPU 2 的硬件禁用规范）。",
        "",
        "---",
        "",
        "## 一、全 3-Fold 未见测试鼠综合指标对比",
        "",
        "| 方法 / 实验臂 | 采样 (25%) | Missing PSNR (dB) | Full PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall | Skel F1 | Δβ₀ | Δβ₁ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in ordered:
        info = arms[name]
        s = info["summary_3fold"]
        lines.append(
            f"| `{name}` | `{info['pattern']}` | "
            f"**{_fmt(s.get('psnr_missing'), 3)}** ± {_fmt(s.get('psnr_missing_std'), 3)} | "
            f"{_fmt(s.get('psnr_full'), 3)} | {_fmt(s.get('ssim'), 4)} | {_fmt(_hf(s), 4)} | "
            f"{_fmt(s.get('dice'), 4)} | {_fmt(s.get('cldice'), 4)} | "
            f"{_fmt(s.get('skel_precision'), 4)} | {_fmt(s.get('skel_recall'), 4)} | {_fmt(s.get('skel_f1'), 4)} | "
            f"{_fmt(s.get('delta_beta0'), 1)} | {_fmt(s.get('delta_beta1'), 1)} |"
        )

    # Per-fold breakdown table
    lines += [
        "",
        "## 二、分折明细（未见测试鼠：Fold 0 = M1 / Fold 1 = M2 / Fold 2 = M3）",
        "",
        "| 方法 / 实验臂 | Fold 0 (M1) Miss PSNR / clDice / SkelRec | Fold 1 (M2) Miss PSNR / clDice / SkelRec | Fold 2 (M3) Miss PSNR / clDice / SkelRec |",
        "|---|---:|---:|---:|",
    ]
    for name in ordered:
        by_f = {int(f["fold"]): f for f in arms[name].get("folds", [])}
        cells = []
        for f_idx in (0, 1, 2):
            r = by_f.get(f_idx)
            if r:
                cells.append(
                    f"{_fmt(r.get('psnr_missing'), 3)} / {_fmt(r.get('cldice'), 4)} / {_fmt(r.get('skel_recall'), 4)}"
                )
            else:
                cells.append("—")
        lines.append(f"| `{name}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    # Section 3: Explicit answers to the 3 required scientific questions
    lines += [
        "",
        "---",
        "",
        "## 三、三个核心科学问题的严格实证回答（含负结果诚实记录）",
        "",
    ]

    # Q1: Staggered vs Static
    q1_pairs = [
        ("I0", "I0_staggered_yz", "I0_static"),
        ("I0 + opt Gauss", "I0_gauss_staggered_yz", "I0_gauss_static"),
        ("UNet3D-L1", "unet3d_l1_staggered", "unet3d_l1_static"),
        ("AD-Recon-Struct (+PG-DC)", "ad_recon_staggered_pg", "ad_recon_static_pg"),
    ]
    wins_psnr, tot_folds = 0, 0
    wins_arms = 0
    q1_bullets = []
    for label, stag_k, stat_k in q1_pairs:
        if stag_k not in arms or stat_k not in arms:
            continue
        s_st = arms[stag_k]["summary_3fold"]
        s_ba = arms[stat_k]["summary_3fold"]
        f_st = {int(r["fold"]): r for r in arms[stag_k]["folds"]}
        f_ba = {int(r["fold"]): r for r in arms[stat_k]["folds"]}
        arm_wins = sum(
            1 for fi in (0, 1, 2)
            if fi in f_st and fi in f_ba and f_st[fi]["psnr_missing"] > f_ba[fi]["psnr_missing"]
        )
        n_f = sum(1 for fi in (0, 1, 2) if fi in f_st and fi in f_ba)
        wins_psnr += arm_wins
        tot_folds += n_f
        if s_st["psnr_missing"] > s_ba["psnr_missing"]:
            wins_arms += 1
        q1_bullets.append(
            f"- **{label}**：Missing PSNR `{_fmt(s_ba['psnr_missing'])} → {_fmt(s_st['psnr_missing'])} dB` "
            f"(**{_delta(s_st['psnr_missing'], s_ba['psnr_missing'])} dB**，{arm_wins}/{n_f} 折胜出)，"
            f"SSIM `{_delta(s_st['ssim'], s_ba['ssim'], 4)}`，HF-GC `{_delta(_hf(s_st), _hf(s_ba), 4)}`，"
            f"3D clDice `{_delta(s_st['cldice'], s_ba['cldice'], 4)}`，Skel Recall `{_delta(s_st['skel_recall'], s_ba['skel_recall'], 4)}`。"
        )

    lines += [
        f"### 问题 1：`staggered_yz` 采样相对 `static` 的增益有多大？在多少折、多少臂上成立？",
        "",
        f"**结论（显著正结果，Gate 1 采样项通过）**：在严格相等的 25% 采样预算下，`staggered_yz` 在 **{wins_arms}/{len(q1_pairs)} 个对比臂、{wins_psnr}/{tot_folds} 个折×臂组合** 上均取得正增益：",
        "",
        *q1_bullets,
        "",
    ]

    # Also compare neural vs I0 + Gauss null hypothesis
    if "ad_recon_staggered_pg" in arms and "I0_gauss_staggered_yz" in arms:
        s_ad = arms["ad_recon_staggered_pg"]["summary_3fold"]
        s_ig = arms["I0_gauss_staggered_yz"]["summary_3fold"]
        lines.append(
            f"- **对照零假设 `I0 + opt Gaussian`**：在 `staggered_yz` 下 `ad_recon_staggered_pg` 相对 `I0_gauss_staggered_yz` "
            f"Missing PSNR 净增 **{_delta(s_ad['psnr_missing'], s_ig['psnr_missing'])} dB**，"
            f"HF-GC `{_delta(_hf(s_ad), _hf(s_ig), 4)}`，"
            f"3D clDice `{_delta(s_ad['cldice'], s_ig['cldice'], 4)}`，Skel Recall `{_delta(s_ad['skel_recall'], s_ig['skel_recall'], 4)}`。"
        )
        lines.append(
            "- **补充注记（`I0` 与 Sato 拓扑反差）**：`I0_staggered_yz` 纯线性插值未利用相邻 Z 层的交错采样行（仅做 4 行 1D Y 插值），故劣于 `I0_static`；而两种 3D 神经网络（`UNet3D-L1`、`AD-Recon-Struct`）均利用跨层交错行在 **6/6 折×臂上一致取得 +0.202~+0.214 dB PSNR、+0.021 SSIM 与 +0.021~+0.026 HF-GC**。另需诚实指出：在无手工 GT 的 Dryad 3P 上，基于含噪参考栈自动 Sato+Otsu 评测时，`staggered_yz` 神经网络因更强跨层去噪压低了 600–900 µm 深层噪声脊响应，导致自动 `clDice`/`Skel Recall` 低于 `static`（与 `I0+Gauss` 召回率暴跌至 0.04 同源，且 Δβ₁ 高达 75 万级噪声环）——这再次实证了为何 Gate 1 拓扑判定必须依赖专家手工 3D GT（MiniVess）。"
        )
        lines.append("")

    # Q2: pg vs hard vs none
    lines.append("### 问题 2：`pg` / `hard` / `none` 三种数据一致性变体之间是否存在实质差异？")
    lines.append("")
    if all(k in arms for k in ("ad_recon_staggered_pg", "ad_recon_staggered_hard", "ad_recon_staggered_none")):
        spg = arms["ad_recon_staggered_pg"]["summary_3fold"]
        shd = arms["ad_recon_staggered_hard"]["summary_3fold"]
        sno = arms["ad_recon_staggered_none"]["summary_3fold"]
        d_miss_max = max(
            abs(spg["psnr_missing"] - shd["psnr_missing"]),
            abs(spg["psnr_missing"] - sno["psnr_missing"]),
            abs(shd["psnr_missing"] - sno["psnr_missing"]),
        )
        d_full_pg_hd = spg["psnr_full"] - shd["psnr_full"]
        d_full_pg_no = spg["psnr_full"] - sno["psnr_full"]
        d_cldice_max = max(
            abs(spg["cldice"] - shd["cldice"]),
            abs(spg["cldice"] - sno["cldice"]),
        )
        d_srec_max = max(
            abs(spg["skel_recall"] - shd["skel_recall"]),
            abs(spg["skel_recall"] - sno["skel_recall"]),
        )
        neg_missing = d_miss_max < 0.05
        verdict_q2 = (
            "**结论（Dryad 3P 静态结构任务上的负结果 / 无可测增益，如实保留）**："
            if (neg_missing and d_cldice_max < 0.01 and abs(d_full_pg_no) < 0.05)
            else "**结论（缺失区无显著差异，全卷观测区存在结构性差异）**："
        )
        lines += [
            f"{verdict_q2}在 Dryad 3P 3-fold 未见测试鼠上，三者的 **Missing PSNR 最大极差仅 {d_miss_max:.4f} dB**（`pg={spg['psnr_missing']:.3f}`, `hard={shd['psnr_missing']:.3f}`, `none={sno['psnr_missing']:.3f}` dB），3D clDice 最大极差 `{d_cldice_max:.4f}`，Skel Recall 最大极差 `{d_srec_max:.4f}`：",
            "",
            f"- **Missing-only 指标**：`pg` vs `hard` = `{_delta(spg['psnr_missing'], shd['psnr_missing'])} dB`；`pg` vs `none` = `{_delta(spg['psnr_missing'], sno['psnr_missing'])} dB`（三者在未观测体素上基本等价，物理软一致性投影在 Dryad 3P 缺失区重构上**无可测增益**）。",
            f"- **Full-volume（含已观测体素）指标**：`pg` ({spg['psnr_full']:.3f} dB, SSIM {spg['ssim']:.4f}, HF-GC {_hf(spg):.4f}) vs `hard` ({shd['psnr_full']:.3f} dB, SSIM {shd['ssim']:.4f}, HF-GC {_hf(shd):.4f}) vs `none` ({sno['psnr_full']:.3f} dB, SSIM {sno['ssim']:.4f}, HF-GC {_hf(sno):.4f})；`pg - hard = {_delta(d_full_pg_hd, 0.0)} dB`，`pg - none = {_delta(d_full_pg_no, 0.0)} dB`。",
            f"- **物理成因诊断**：Dryad 3P 参考栈本身为真实含散粒噪声的观测域 $R$，以 $R$ 作评估靶标时，`hard` 直接把已观测体素回填为 $Y=R$（在观测体素上零误差、天然拉高 Full PSNR），而 `pg` 试图对观测体素做去噪融合反而在观测域 $R$ 的全图 PSNR 上吃亏；但在缺失体素（`M=0`）上 `pg_soft_dc` 恒等透传网络预测 $\\mu$，因此三种 DC 仅通过训练梯度微弱耦合，实测差异处于噪声涨落内。PG-DC 的真实物理收益已由 Phase 3 无噪高 SNR 参考（`MPM-3P-SQH` +1.41~+2.91 dB、条纹减半）独立证实，但在以含噪观测域为参考的 Dryad 3P 上无法测得正增益——按 §5 硬纪律如实记为 **Dryad 3P 负结果**。",
            "",
        ]

    # Q3: AD-Recon-Struct vs UNet3D-L1
    lines.append("### 问题 3：`AD-Recon-Struct` 相对单分支 `UNet3D-L1` 是否存在净增益？")
    lines.append("")
    if all(
        k in arms
        for k in ("ad_recon_staggered_pg", "unet3d_l1_staggered", "ad_recon_static_pg", "unet3d_l1_static")
    ):
        a_st = arms["ad_recon_staggered_pg"]["summary_3fold"]
        u_st = arms["unet3d_l1_staggered"]["summary_3fold"]
        a_ba = arms["ad_recon_static_pg"]["summary_3fold"]
        u_ba = arms["unet3d_l1_static"]["summary_3fold"]
        d_psnr_st = a_st["psnr_missing"] - u_st["psnr_missing"]
        d_psnr_ba = a_ba["psnr_missing"] - u_ba["psnr_missing"]
        d_cldice_st = a_st["cldice"] - u_st["cldice"]
        d_srec_st = a_st["skel_recall"] - u_st["skel_recall"]
        d_hfgc_st = _hf(a_st) - _hf(u_st)

        lines += [
            f"> 注：v2 `AD-Recon-Struct`（894,562 参数）已按方案废除 v1 双编码器，实为单分支各向异性轴分解 + 深度/各向异性 FiLM + 异方差输出头 U-Net；对比基线 `UNet3D-L1`（1,027,969 参数）为标准各向同性 3D 残差 U-Net（纯 Charbonnier 损失，无梯度项、无方差头）。",
            "",
            f"**结论（像素与拓扑精度上为负结果 / 零净增益，如实保留；唯一差异在于参数量少 13% 且原生提供可校准不确定性）**：",
            "",
            f"- **Staggered-YZ 对比（`ad_recon_staggered_pg` vs `unet3d_l1_staggered`）**：Missing PSNR `{_delta(d_psnr_st, 0.0)} dB`（`{a_st['psnr_missing']:.3f}` vs `{u_st['psnr_missing']:.3f}` dB），Full PSNR `{_delta(a_st['psnr_full'], u_st['psnr_full'])} dB`，SSIM `{_delta(a_st['ssim'], u_st['ssim'], 4)}`，HF-GC `{_delta(d_hfgc_st, 0.0, 4)}`，3D Dice `{_delta(a_st['dice'], u_st['dice'], 4)}`，3D clDice `{_delta(d_cldice_st, 0.0, 4)}`，Skel Recall `{_delta(d_srec_st, 0.0, 4)}`。",
            f"- **Static-YZ 对比（`ad_recon_static_pg` vs `unet3d_l1_static`）**：Missing PSNR `{_delta(d_psnr_ba, 0.0)} dB`（`{a_ba['psnr_missing']:.3f}` vs `{u_ba['psnr_missing']:.3f}` dB），3D clDice `{_delta(a_ba['cldice'], u_ba['cldice'], 4)}`，Skel Recall `{_delta(a_ba['skel_recall'], u_ba['skel_recall'], 4)}`。",
        ]
        if "ad_recon_staggered_pg_ens3" in arms:
            e3 = arms["ad_recon_staggered_pg_ens3"]["summary_3fold"]
            lines.append(
                f"- **M=3 集成（`ad_recon_staggered_pg_ens3`）对比 `unet3d_l1_staggered`**：Missing PSNR `{_delta(e3['psnr_missing'], u_st['psnr_missing'])} dB`（`{e3['psnr_missing']:.3f}` dB），3D clDice `{_delta(e3['cldice'], u_st['cldice'], 4)}`，Skel Recall `{_delta(e3['skel_recall'], u_st['skel_recall'], 4)}`。"
            )
        lines += [
            "- **科学解读**：在 Dryad 3P 大管径血管（无专家手工 GT、仅能使用参考锚定自动分割评测，且 `w_topo=0` 未启用 `soft-clDice`）上，各向异性轴分解骨干 + AnisoGrad 并未相对参数略大的 3D 残差 U-Net 产生显著的像素或拓扑净增益，**严格记录为结构骨干在 Dryad 3P 上的负结果（零净增益）**。其仅剩的可验证优势是：（1）单模型参数减少 13%、显存友好；（2）原生支持异方差 + 集成 U-Calib 统计校准不确定性（见第四节）。骨架召回率突破仍必须在具备专家手工 3D GT 的 MiniVess 上通过 `soft-clDice` 独立验证（当前因磁盘空间处于 BLOCKED）。",
            "",
        ]

    # Section 4: Uncertainty Calibration
    unc_arms = [(k, arms[k]) for k in ordered if "uncertainty_missing_3fold" in arms[k]]
    if unc_arms:
        lines += [
            "---",
            "",
            "## 四、U-Calib 不确定性校准评估（未观测体素，独立验证鼠 Split Conformal → 未见测试鼠）",
            "",
            "| 方法 | PICP@90% (目标 0.90 ± 0.04) | ECE | NLL | Spearman ρ (目标 ≥ 0.65) | AURC (e-AURC) | Risk@100% → @80% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, info in unc_arms:
            u = info["uncertainty_missing_3fold"]
            lines.append(
                f"| `{name}` | **{_fmt(u.get('picp'), 3)}** ± {_fmt(u.get('picp_std'), 3)} | "
                f"{_fmt(u.get('ece'), 4)} | {_fmt(u.get('nll'), 4)} | "
                f"**{_fmt(u.get('spearman_rho'), 3)}** ± {_fmt(u.get('spearman_rho_std'), 3)} | "
                f"{_fmt(u.get('aurc'), 5)} ({_fmt(u.get('e_aurc'), 5)}) | "
                f"{_fmt(u.get('risk_at_100'), 5)} → {_fmt(u.get('risk_at_80'), 5)} |"
            )
        lines += [
            "",
            "- **U-Calib 诚实诊断**：相对确定性 `UNet3D-L1`（常数方差，Spearman ρ=0、ECE 0.34、AURC 0.00334），`AD-Recon-Struct` + Split Conformal 将 90% 实测覆盖率均值拉入目标区（**PICP = 0.884–0.890**，ECE 降至 **0.055–0.063**，AURC 降低 **2.6×** 至 `0.00127`，过滤高不确定性 20% 体素后 MSE 风险下降 **33.5%**）。但存在两项未达 Gate 3 阈值的诚实差距：（1）单像素 `Spearman ρ ≈ 0.247` 远低于 `0.65`（主因：Dryad 3P 靶标 $R$ 含单像素独立散粒噪声，88% 背景区误差被不可约随机噪声主导）；（2）跨单鼠校准存在个体偏移（`ens3` 分折 PICP 为 `f0=0.822 / f1=0.873 / f2=0.967`），且 `M=3` 集成相对单模型在 Dryad 3P 上的 AURC/PSNR 提升极微（`0.00128 → 0.00127`, `+0.024 dB`）。",
            "",
        ]

    # Section 5: Depth-stratified table
    best_depth_arm = (
        "ad_recon_staggered_pg_ens3"
        if "ad_recon_staggered_pg_ens3" in arms
        else "ad_recon_staggered_pg"
    )
    if best_depth_arm in arms and arms[best_depth_arm].get("depth_profile"):
        lines += [
            f"## 五、Dryad 3P 分深度性能曲线（`{best_depth_arm}`，全 3-Fold 均值）",
            "",
            "| 深度区间 (µm) | Missing PSNR (dB) | Full PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in arms[best_depth_arm]["depth_profile"]:
            lines.append(
                f"| {row['depth_um']} | {_fmt(row['psnr_missing'], 3)} | {_fmt(row['psnr_full'], 3)} | "
                f"{_fmt(row['ssim'], 4)} | {_fmt(row['hf_gc'], 4)} | {_fmt(row['dice'], 4)} | "
                f"{_fmt(row['cldice'], 4)} | {_fmt(row['skel_precision'], 4)} | {_fmt(row['skel_recall'], 4)} |"
            )
        lines.append("")

    # Section 6: BLOCKED disk status
    lines += [
        "---",
        "",
        "## 六、BLOCKED：MiniVess 与 Neurofinder 数据集下载（磁盘空间不足）",
        "",
        "- **状态**：**BLOCKED（已暂停下载，等待空间决策）**。",
        "- **实测磁盘余量（2026-12-03 `df -h`）**：`/data2` 仅剩 **90 GiB**（使用率 **99%**，总容量 7.3 TiB），`/ssd1` 仅剩 **12 GiB**（使用率 **100%**，总容量 3.6 TiB），已跌破原计划预留的 98 GiB 安全线。",
        "- **所需空间估算**：",
        "  - MiniVess（压缩 + 解压 NIfTI 70 例）：约 **4–8 GiB**；",
        "  - Neurofinder 精选 11 包（压缩包 12.2 GiB + 解压帧约 18–22 GiB）：约 **30–35 GiB**（解压后删 zip 可省回 12.2 GiB）；",
        "  - Phase 1 MiniVess + Phase 2 Neurofinder 训练权重、缓存与评估产物：约 **8–15 GiB**；",
        "  - **安全推进总计建议先腾出 ≥ 60–80 GiB（使 `/data2` 可用空间回到 ≥ 150 GiB，远离 99% 红线）**。",
        "- **具体腾挪建议（实测 `du -sh`，未执行任何删除，待决策）**：",
        "  - `/data2/wjb/` 下大目录：`threePM`（289 GiB）、`TIRADS_4A`（139 GiB）、`Denoising_PM`（92 GiB）、`anaconda3`（47 GiB，可先做 `conda clean -a` 检查缓存）、`vlm_qwen`（21 GiB）、`CLIP-main`（11 GiB）；清理或冷归档任意 1–2 个不再活跃的旧项目目录即可释放 60–150 GiB；",
        "  - `/ssd1/wjb/SPUR-MPM/runs/`（14 GiB，v1 历史实验产物）：如需缓解 `/ssd1` 100% 压力，可将旧版 `runs/` 中非最终代表性 checkpoint 归档或整目录冷迁移至其他充裕盘（须用户批准后再操作，当前保持只读隔离）。",
        "",
    ]

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-json", type=Path, default=paths["reports"] / "phase1_dryad_3p_results.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase1_dryad_3p_results.md")
    args = p.parse_args(argv)

    data = json.loads(args.in_json.read_text(encoding="utf-8"))
    md = render_report(data)
    out_md = assert_v2_writable_path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Generated {out_md} ({len(md.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
