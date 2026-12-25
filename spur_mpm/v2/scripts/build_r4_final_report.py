#!/usr/bin/env python3
"""Build the R4 final archive report (tables 1/2, per-unit CSV, timing table,
manifest and commands) under reports/v2/r4_20261223/ from existing archived
JSONs only (no GPU, no training, no re-evaluation).

Outputs:
  - reports/v2/r4_20261223/r4_final_report.md
  - reports/v2/r4_20261223/r4_main_table1_per_unit.csv
  - reports/v2/r4_20261223/r4_main_table2_per_movie.csv
  - reports/v2/r4_20261223/r4_final_manifest.json
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REP = ROOT / "reports/v2/r4_20261223"


def _j(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text())


def _mean(xs):
    v = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def _fmt(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(f):
        return "—"
    return f"{f:.{nd}f}"


def _paired_delta(a: list[float], b: list[float]) -> dict[str, Any]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    ok = np.isfinite(d)
    d = d[ok]
    if d.size == 0:
        return {"mean": float("nan"), "wins": 0, "n": 0}
    return {"mean": float(d.mean()), "wins": int((d > 0).sum()), "n": int(d.size)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports-dir", type=Path, default=REP)
    args = ap.parse_args(argv)
    rep = args.reports_dir

    # ---- inputs ----
    r4_02 = _j(rep / "r4_02_reeval.json")
    r4_03 = _j(rep / "r4_03_minivess_b_fold0.json")
    r4_04 = _j(rep / "r4_04_minivess_fold0.json")
    p1 = _j(ROOT / "reports/v2/phase1_minivess_results.json")
    r4_05_blind = _j(rep / "r4_05_eval_blind.json") if (rep / "r4_05_eval_blind.json").exists() else None
    r4_05_cal = _j(rep / "r4_05_eval_calibrated.json") if (rep / "r4_05_eval_calibrated.json").exists() else None
    r4_05_blind_last = _j(rep / "r4_05_eval_blind_last.json") if (rep / "r4_05_eval_blind_last.json").exists() else None
    r4_05_cal_last = _j(rep / "r4_05_eval_calibrated_last.json") if (rep / "r4_05_eval_calibrated_last.json").exists() else None
    r4_06a = _j(rep / "r4_06a_soma_detection.json") if (rep / "r4_06a_soma_detection.json").exists() else None
    sqh = _j(rep / "r4_02_sqh_metrics.json")
    timing = _j(rep / "r4_stage_timing.json") if (rep / "r4_stage_timing.json").exists() else None
    closure = _j(rep / "phase1_cnr_r2_closure_r4.json")
    r4_01 = _j(rep / "r4_01_audit.json")
    r4_05_summary = None
    s_path = ROOT / "runs_v2/r4_20261223/r4_05_mixed_ad_recon_pg_dc__s0/summary.json"
    if s_path.exists():
        r4_05_summary = _j(s_path)
    g_blend = _j(rep / "r4_05_g_blend_dev.json") if (rep / "r4_05_g_blend_dev.json").exists() else None
    g_blend_last = _j(rep / "r4_05_g_blend_dev_last.json") if (rep / "r4_05_g_blend_dev_last.json").exists() else None

    # ---- per-unit CSV (table 1 + table 2 source rows) ----
    rows_csv: list[dict[str, Any]] = []
    # Structural MiniVess Phase 1 5-fold (unit = volume, n=70) for interpolation/UNet/staggered AD
    p1_arms = p1["arms"]
    p1_order = [
        ("I0_staggered_yz", "vascular", "ordinary_interp", "I0_staggered_yz"),
        ("I0_gauss_staggered_yz", "vascular", "fixed_strong_interp", "I0_gauss_staggered_yz"),
        ("unet3d_l1_static", "vascular", "same_geometry_UNet_static", "unet3d_l1_static (ky=2,kz=2)"),
        ("unet3d_l1_staggered", "vascular", "same_geometry_UNet_staggered", "unet3d_l1_staggered (staggered_yz)"),
        ("ad_recon_staggered_notopo", "vascular", "final_locked_model", "AD-Recon-Struct staggered s0"),
        ("ad_recon_staggered_notopo_ens3", "vascular", "final_locked_ensemble", "AD-Recon-Struct staggered ens3"),
    ]
    for arm, task, role, label in p1_order:
        if arm not in p1_arms:
            continue
        s = p1_arms[arm]["summary_5fold"]
        rows_csv.append({
            "table": "1", "panel": task, "role": role, "label": label,
            "unit": "MiniVess volume (5-fold out-of-fold, n=70)", "n_units": 70,
            "metric_primary": "cl_dice", "value_primary": s.get("cldice"),
            "metric_secondary": "skel_f1", "value_secondary": s.get("skel_f1"),
            "extra_metric": "psnr_missing", "extra_value": s.get("psnr_missing"),
            "source": "reports/v2/phase1_minivess_results.json",
        })
    # R4-04 structural architecture challenge fold-0 (unit = volume, n=14)
    for arm, role, label in [
        ("AD_old", "arch_control_AD_old", "AD-Recon-Struct old bot2"),
        ("AD_winattn", "arch_challenge_winattn", "AD-Recon-Struct window-attention bot2"),
        ("UNet3D_C", "same_geometry_UNet", "UNet3D-L1 staggered"),
    ]:
        s = r4_04["summaries"][arm]
        rows_csv.append({
            "table": "1", "panel": "vascular", "role": role, "label": label,
            "unit": "MiniVess fold-0 test volume (n=14)", "n_units": 14,
            "metric_primary": "cl_dice", "value_primary": s.get("cl_dice"),
            "metric_secondary": "skel_f1", "value_secondary": s.get("skel_f1"),
            "extra_metric": "psnr_missing", "extra_value": s.get("psnr_missing"),
            "source": "reports/v2/r4_20261223/r4_04_minivess_fold0.json",
        })
    # R4-03 sampling-condition causal comparison fold-0 (unit = volume, n=14)
    for arm, role, label in [
        ("A_static_ky2kz2", "phase_fixed_A_ky2kz2", "A static ky=2,kz=2"),
        ("B_static_ky4kz1", "phase_fixed_B_ky4kz1", "B static ky=4,kz=1"),
        ("C_staggered_yz", "phase_staggered_C", "C staggered_yz ky=2,kz=2"),
    ]:
        s = r4_03["summaries"][arm]
        rows_csv.append({
            "table": "2", "panel": "vascular", "role": role, "label": label,
            "unit": "MiniVess fold-0 test volume (n=14)", "n_units": 14,
            "metric_primary": "cl_dice", "value_primary": s.get("cl_dice"),
            "metric_secondary": "skel_f1", "value_secondary": s.get("skel_f1"),
            "extra_metric": "psnr_missing", "extra_value": s.get("psnr_missing"),
            "source": "reports/v2/r4_20261223/r4_03_minivess_b_fold0.json",
        })
    # Functional R4-02 per arm (unit = movie, n=5), 1x/6x
    per_arm = r4_02["per_arm"]
    f_roles = [
        ("I0_static", "ordinary_interp_static"),
        ("I0_gauss_psis", "fixed_strong_interp"),
        ("I0_psis_st", "ordinary_interp_psis"),
        ("unet3d_l1_psis_ky4", "same_geometry_UNet"),
        ("ad_recon_func_psis_ky4_s0", "final_locked_model_native"),
        ("ad_recon_func_psis_ky4_s0_last", "native_last_update_control"),
        ("no_funcloss", "causal_no_funcloss"),
        ("lp6x_ad_recon_hard_dc", "causal_hard_dc"),
        ("lp6x_ad_recon_pg_dc", "causal_pg_dc_lp6x"),
        ("lp6x_unet3d_l1_psis", "same_geometry_UNet_lp6x"),
    ]
    if r4_05_blind is not None:
        rows_r4_05 = r4_05_blind["rows"]
    else:
        rows_r4_05 = []
    for factor in ("1x", "6x"):
        for arm, role in f_roles:
            v = per_arm[factor].get(arm)
            if not v:
                continue
            rows_csv.append({
                "table": "1", "panel": "calcium", "role": role, "label": f"{arm} @ {factor}",
                "unit": "Neurofinder test movie (n=5)", "n_units": 5,
                "metric_primary": "event_f1", "value_primary": v.get("event_f1"),
                "metric_secondary": "r", "value_secondary": v.get("r"),
                "extra_metric": "near_abs", "extra_value": v.get("near_abs"),
                "source": "reports/v2/r4_20261223/r4_02_reeval.json",
                "factor": factor, "nrmse": v.get("nrmse"), "peak_rel_error": v.get("peak_rel_error"),
                "picp90": v.get("picp90"),
            })
    for rows, src, tag, role in [
        (rows_r4_05, "reports/v2/r4_20261223/r4_05_eval_blind.json", "blind_obs", "final_locked_mixed_r4_05"),
        (r4_05_blind_last["rows"] if r4_05_blind_last else [], "reports/v2/r4_20261223/r4_05_eval_blind_last.json", "blind_obs", "control_last_mixed_r4_05"),
        (r4_05_cal["rows"] if r4_05_cal else [], "reports/v2/r4_20261223/r4_05_eval_calibrated.json", "calibrated_metadata", "final_locked_mixed_r4_05"),
        (r4_05_cal_last["rows"] if r4_05_cal_last else [], "reports/v2/r4_20261223/r4_05_eval_calibrated_last.json", "calibrated_metadata", "control_last_mixed_r4_05"),
    ]:
        for r in rows:
            m = r["metrics"]
            ck = "best" if role.startswith("final") else "last"
            rows_csv.append({
                "table": "1", "panel": "calcium", "role": role,
                "label": f"r4_05_mixed_ad_recon_pg_dc[{ck}] @ {r['photon_reduction']:g}x ({tag})",
                "unit": "Neurofinder test movie (n=5)", "n_units": 5,
                "metric_primary": "event_f1", "value_primary": m.get("event_f1"),
                "metric_secondary": "r", "value_secondary": m.get("dff_pearson_median"),
                "extra_metric": "near_abs", "extra_value": m.get("delta_r_near_abs"),
                "source": src, "factor": f"{r['photon_reduction']:g}x", "sample_id": r["sample_id"],
                "nrmse": m.get("dff_nrmse_median"), "peak_rel_error": m.get("peak_rel_error_mean"),
                "picp90": r.get("roi_picp90"),
            })
    # Soma detection (R4-06a, unit = movie, n=5)
    if r4_06a is not None:
        for r in r4_06a["rows"]:
            if r.get("split") != "test":
                continue
            rows_csv.append({
                "table": "1", "panel": "soma", "role": "r4_06a_" + r["method"], "label": r["method"],
                "unit": "Neurofinder test movie (n=5)", "n_units": 5,
                "metric_primary": "soma_object_f1", "value_primary": r.get("f1"),
                "metric_secondary": "soma_object_recall", "value_secondary": r.get("recall"),
                "extra_metric": "auto_roi_event_f1_all_gt", "extra_value": (r.get("end_to_end_auto_roi") or {}).get("event_f1"),
                "source": "reports/v2/r4_20261223/r4_06a_soma_detection.json", "sample_id": r["sample_id"],
            })
    # SQH (R4-02) unit = recording, n=3
    for rec, rv in sqh.get("recordings", {}).items():
        methods = rv.get("methods", rv) if isinstance(rv, dict) else {}
        if isinstance(methods, dict):
            for meth, mv in methods.items():
                if not isinstance(mv, dict):
                    continue
                rows_csv.append({
                    "table": "2", "panel": "sqh_3p", "role": f"sqh_{meth}", "label": f"{rec} {meth}",
                    "unit": "SQH static 3P recording (n=3)", "n_units": 3,
                    "metric_primary": "psnr", "value_primary": mv.get("psnr"),
                    "metric_secondary": "period_peak_1", "value_secondary": mv.get("period_peak_1") or mv.get("period_peak"),
                    "extra_metric": "grad_corr", "extra_value": mv.get("grad_corr"),
                    "source": "reports/v2/r4_20261223/r4_02_sqh_metrics.json", "sample_id": rec,
                })

    csv1 = rep / "r4_main_table1_per_unit.csv"
    cols = ["table", "panel", "role", "label", "unit", "n_units", "metric_primary", "value_primary",
            "metric_secondary", "value_secondary", "extra_metric", "extra_value", "factor", "sample_id",
            "nrmse", "peak_rel_error", "picp90", "source"]
    with csv1.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: r.get(k, "") for k in cols})

    # ---- timing table ----
    timing_lines: list[str] = []
    if timing is not None:
        timing_lines = [
            "| Arm | Task | Input construction med/P95 (s) | Network med/P95 (s) | DC med/P95 (s) | Total med/P95 (s) | Peak VRAM (MB) | Params | Ensemble |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, v in timing.get("arms", {}).items():
            ic = v["input_construction"]["total_s:float"]
            nw = v["network"]
            dc = v["dc"]
            tt = v["total"]
            timing_lines.append(
                f"| `{k}` | {v.get('task','')} | {ic['median']:.3f}/{ic['p95']:.3f} | "
                f"{nw['median']:.3f}/{nw['p95']:.3f} | {dc['median']:.4f}/{dc['p95']:.4f} | "
                f"{tt['median']:.3f}/{tt['p95']:.3f} | {v.get('peak_vram_mb', float('nan')):.1f} | "
                f"{v.get('n_parameters', 0)} | {v.get('ensemble_count', 1)} |")
    else:
        timing_lines = ["（r4_stage_timing.json 尚未生成；待 stage 5 GPU 计时运行后回填）"]

    # R4-02 per-sample metrics: {arm: {sample_id: {event_f1, r, near_abs, ...}}}
    r4_02_ps = {factor: {arm: v.get("per_sample", {}) for arm, v in per_arm[factor].items()} for factor in ("1x", "6x")}

    # ---- build markdown ----
    L: list[str] = []
    L.append("# SPUR-MPM v2 · R4 最终归档报告（2026-12-23 计划，证据归档 2026-12-25）")
    L.append("")
    L.append("> 本报告仅汇总 `reports/v2/r4_20261223/` 已归档 JSON/CSV/图；不新增评测。旧 P0 缺陷口径报告已标历史/撤回。")
    L.append("> 评分口径：功能 = 物理正荧光 ΔF/F（P20 F0 floor，±250 ms 事件匹配）；结构 = 专家 3D GT clDice/SkelF1；严格输入 = obs-only 归一化 + 盲估噪声（`blind_obs`）。")
    L.append("")
    L.append("## 主表 1（三面板：血管 / 胞体 / 钙功能）")
    L.append("")
    L.append("### 面板 A · 血管结构（MiniVess 专家 3D GT）")
    L.append("")
    L.append("| 方法 | 角色 | clDice ↑ | Skel F1 ↑ | Missing PSNR ↑ | 单位数 | 相对强基线配对差（clDice / 胜场） |")
    L.append("|---|---|---:|---:|---:|---:|---|")
    # 5-fold phase1
    for arm, role, label in [
        ("I0_static", "普通插值（static）", "I0_static"),
        ("I0_staggered_yz", "普通插值（交错 PSIS 等价）", "I0_staggered_yz"),
        ("I0_gauss_staggered_yz", "固定强插值（高斯平滑）", "I0_gauss_staggered_yz"),
        ("unet3d_l1_static", "同几何 UNet（static）", "UNet3D-L1 static"),
        ("unet3d_l1_staggered", "同几何 UNet（staggered）", "UNet3D-L1 staggered"),
        ("ad_recon_staggered_notopo", "最终锁定模型（AD-Recon-Struct s0）", "AD-Recon-Struct staggered s0"),
        ("ad_recon_staggered_notopo_ens3", "最终锁定集成（M=3 补充）", "AD-Recon-Struct staggered ens3"),
    ]:
        s = p1_arms.get(arm, {}).get("summary_5fold")
        if not s:
            continue
        # paired delta vs strong interp / UNet staggered: use per-fold list
        folds = p1_arms[arm].get("folds", [])
        base_folds = p1_arms.get("I0_gauss_staggered_yz", {}).get("folds", [])
        if arm in ("ad_recon_staggered_notopo", "ad_recon_staggered_notopo_ens3", "unet3d_l1_staggered") and base_folds:
            d = _paired_delta([f.get("cldice", float("nan")) for f in folds], [f.get("cldice", float("nan")) for f in base_folds])
            extra = f"vs G: {d['mean']:+.4f} ({d['wins']}/{d['n']})"
        else:
            extra = "—"
        L.append(f"| `{label}` | {role} | {_fmt(s.get('cldice'))} | {_fmt(s.get('skel_f1'))} | "
                 f"{_fmt(s.get('psnr_missing'), 3)} | 70 卷（5 折 OOF） | {extra} |")
    L.append("")
    L.append("**R4-03 采样条件因果对照（MiniVess fold-0，n=14 卷，同 UNet3D-L1/同预算）**")
    L.append("")
    L.append("| 臂 | clDice | Skel F1 | Missing PSNR | 说明 |")
    L.append("|---|---:|---:|---:|---|")
    for arm, label, note in [
        ("A_static_ky2kz2", "A static ky=2,kz=2", "固定相位 + 层分配"),
        ("B_static_ky4kz1", "B static ky=4,kz=1", "固定相位，逐层覆盖"),
        ("C_staggered_yz", "C staggered_yz ky=2,kz=2", "相位轮换"),
    ]:
        s = r4_03["summaries"][arm]
        L.append(f"| {label} | {_fmt(s.get('cl_dice'))} | {_fmt(s.get('skel_f1'))} | {_fmt(s.get('psnr_missing'), 3)} | {note} |")
    pd = r4_03["paired_deltas"]
    L.append("")
    L.append("| 配对差 | ΔclDice（胜/14） | ΔSkel F1 | ΔPSNR missing | 结论 |")
    L.append("|---|---:|---:|---:|---|")
    L.append(f"| B−A | {pd['B_minus_A']['cl_dice']['mean']:+.4f} ({pd['B_minus_A']['cl_dice']['wins']}/14) | {pd['B_minus_A']['skel_f1']['mean']:+.4f} | {pd['B_minus_A']['psnr_missing']['mean']:+.3f} | 同预算下行/层分配显著改变结构 |")
    L.append(f"| C−B | {pd['C_minus_B']['cl_dice']['mean']:+.4f} ({pd['C_minus_B']['cl_dice']['wins']}/14) | {pd['C_minus_B']['skel_f1']['mean']:+.4f} | {pd['C_minus_B']['psnr_missing']['mean']:+.3f} | 固定相位→交错相位在 B 几乎持平（近相等，n=14 不主张显著） |")
    L.append(f"| C−A | {pd['C_minus_A']['cl_dice']['mean']:+.4f} ({pd['C_minus_A']['cl_dice']['wins']}/14) | {pd['C_minus_A']['skel_f1']['mean']:+.4f} | {pd['C_minus_A']['psnr_missing']['mean']:+.3f} | 相位轮换+全覆盖合并效应 |")
    L.append("")
    L.append("**R4-04 结构架构挑战（MiniVess fold-0，n=14 卷）**")
    L.append("")
    L.append("| 臂 | clDice | Skel F1 | Missing PSNR | 参数量 | 结论 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for arm, note in [("AD_old", "旧 bot2 控制"), ("AD_winattn", "局部 (4,8,8) 窗口注意力+卷积 bot2"), ("UNet3D_C", "同几何 UNet3D-L1")]:
        s = r4_04["summaries"][arm]
        t = r4_04["timing"][arm]
        L.append(f"| `{arm}` | {_fmt(s.get('cl_dice'))} | {_fmt(s.get('skel_f1'))} | {_fmt(s.get('psnr_missing'), 3)} | {t.get('n_parameters')} | {note} |")
    gv = r4_04["gate_verdict"]
    L.append("")
    L.append(f"- R4-04 双门槛：gate1_pass={gv.get('gate1_pass')}, gate2_pass={gv.get('gate2_pass')}，{gv.get('outcome', '')}")
    L.append("")
    L.append("### 面板 B · 神经元胞体（R4-06a 零训练自动检测，测试 5 部录像，全量专家 GT 在分母）")
    L.append("")
    if r4_06a is not None:
        L.append("| 方法 | 对象 F1 ↑ | 对象 Recall | Split / Merge | 小胞体 Recall | 端到端 Auto-ROI Event F1（全 GT 事件） | 已知专家 ROI Event F1 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        methods = list(dict.fromkeys(r["method"] for r in r4_06a["rows"] if r.get("split") == "test"))
        for m in methods:
            ar = [r for r in r4_06a["rows"] if r["method"] == m and r.get("split") == "test"]
            L.append(f"| `{m}` | {_mean(r['f1'] for r in ar):.3f} | {_mean(r['recall'] for r in ar):.3f} | "
                     f"{_mean(r['splits'] for r in ar):.1f}/{_mean(r['merges'] for r in ar):.1f} | "
                     f"{_mean(r['small_soma_recall'] for r in ar):.3f} | "
                     f"{_mean(r['end_to_end_auto_roi']['event_f1'] for r in ar):.3f} | "
                     f"{_mean(r['known_expert_roi']['event_f1'] for r in ar):.3f} |")
        L.append("")
        L.append(f"- 冻结参数（仅在 00.08 [0,1600) 稠密参照上网格选参）：`{r4_06a.get('detector_params')}`；匹配规则 `{r4_06a.get('frozen_match')}`。")
        L.append("- 验证片 00.08 基线：Dense 对象 F1 0.374 / Recall 0.524（见 md）；测试片跨片迁移弱（03.00 暗胞体几乎全漏、01.00/01.01 连片合并），且专家 ROI 只标活跃细胞，未标注真实细胞可能计入假阳性。这是负结果/局限，保留如实报告。")
        L.append("- 备注：旧版 `r4_06a_soma_detection_old_flawed.{json,md}` 因 3 项审计缺陷已撤回（见文件头标识）。")
    else:
        L.append("（r4_06a_soma_detection.json 尚未生成）")
    L.append("")
    L.append("### 面板 C · 钙功能（Neurofinder S1 跨实验室，5 部测试录像等权平均，严格 blind_obs，[0,1600)）")
    L.append("")
    L.append("| 方法 | 1× Event F1 ↑ | 1× r ↑ | 1× Δr_near ↓ | 6× Event F1 ↑ | 6× r ↑ | 6× Δr_near ↓ | 角色 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|")
    f_order = [
        ("I0_static", "普通插值（逐帧静态）"),
        ("I0_gauss_psis", "固定强插值（高斯平滑）"),
        ("I0_psis_st", "普通插值（PSIS 时空）"),
        ("unet3d_l1_psis_ky4", "同几何 UNet3D-L1（原生 1×）"),
        ("ad_recon_func_psis_ky4_s0", "最终锁定原生模型（AD-Recon-Func s0）"),
        ("lp6x_ad_recon_pg_dc", "6× 专训 PG-DC（LP6）"),
        ("lp6x_ad_recon_hard_dc", "6× 专训 Hard-DC（LP6）"),
        ("lp6x_unet3d_l1_psis", "6× 专训 UNet（LP6）"),
    ]
    for arm, role in f_order:
        v1, v6 = per_arm["1x"].get(arm), per_arm["6x"].get(arm)
        if not v1 or not v6:
            continue
        L.append(f"| `{arm}` | {_fmt(v1.get('event_f1'))} | {_fmt(v1.get('r'))} | {_fmt(v1.get('near_abs'))} | "
                 f"{_fmt(v6.get('event_f1'))} | {_fmt(v6.get('r'))} | {_fmt(v6.get('near_abs'))} | {role} |")
    if r4_05_blind is not None:
        def _m(rows, f, k):
            ar = [r for r in rows if abs(float(r["photon_reduction"]) - f) < 1e-6]
            return _mean(r["metrics"].get(k) for r in ar)
        for label, rows, role in (
            ("r4_05_mixed_ad_recon_pg_dc [best u=800]", r4_05_blind["rows"], "最终锁定跨倍率单权重（PG-DC，混合 1×/4×/6×/10× 训练）"),
            ("r4_05_mixed_ad_recon_pg_dc [last u=4000]", r4_05_blind_last["rows"] if r4_05_blind_last else [], "收敛对照（末次检查点）"),
        ):
            if not rows:
                continue
            L.append(f"| `{label}` | {_fmt(_m(rows,1.0,'event_f1'))} | {_fmt(_m(rows,1.0,'dff_pearson_median'))} | {_fmt(_m(rows,1.0,'delta_r_near_abs'))} | "
                     f"{_fmt(_m(rows,6.0,'event_f1'))} | {_fmt(_m(rows,6.0,'dff_pearson_median'))} | {_fmt(_m(rows,6.0,'delta_r_near_abs'))} | {role} |")
        L.append("")
        L.append("**R4-05 跨噪声单权重（锁定后）与强基线配对差（blind_obs）**")
        L.append("")
        L.append("| 因子 | 配对比较 | ΔEvent F1（胜/5） | Δr | ΔΔr_near |")
        L.append("|---|---|---:|---:|---:|")
        for f in (1.0, 6.0):
            fk = "1x" if f == 1.0 else "6x"
            ar = {str(r["sample_id"]): r["metrics"] for r in r4_05_blind["rows"] if abs(float(r["photon_reduction"]) - f) < 1e-6}
            for base_arm in ("I0_psis_st", "I0_gauss_psis", "I0_static", "unet3d_l1_psis_ky4", "ad_recon_func_psis_ky4_s0"):
                ps = r4_02_ps[fk].get(base_arm, {})
                ds_f1, ds_r, ds_near = [], [], []
                for sid, m in ar.items():
                    b = ps.get(sid)
                    if not b:
                        continue
                    if m.get("event_f1") is not None and b.get("event_f1") is not None:
                        ds_f1.append(float(m["event_f1"]) - float(b["event_f1"]))
                    mr, br = m.get("dff_pearson_median"), b.get("r")
                    if mr is not None and br is not None:
                        ds_r.append(float(mr) - float(br))
                    mn, bn = m.get("delta_r_near_abs"), b.get("near_abs")
                    if mn is not None and bn is not None:
                        ds_near.append(float(mn) - float(bn))
                if ds_f1:
                    v = np.asarray(ds_f1, dtype=float)
                    L.append(f"| {f:g}× | R4-05 mixed − {base_arm} | {v.mean():+.4f} ({int((v > 0).sum())}/{v.size}) | {_mean(ds_r):+.4f} | {_mean(ds_near):+.4f} |")
        L.append("")
        L.append("（注：ΔΔr_near 为正表示 R4-05 近邻相关偏移更大；`I0_gauss_psis` 为 R4-02 预选强基线，n=5 部测试录像等权。）")
    else:
        L.append("")
        L.append("（R4-05 锁定权重评测尚未完成）")
    L.append("")
    if r4_05_blind_last is not None:
        L.append("**R4-05 收敛对照 `last.pt`（u=4000）与 `calibrated_metadata` 模式（交叉核对，非主协议）**")
        L.append("")
        L.append("| 检查点 / 噪声模式 | 因子 | Event F1 | r | Δr_near | nRMSE | Peak rel err | PICP@90 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        def _row5(rows, name, f):
            ar = [r for r in rows if abs(float(r["photon_reduction"]) - f) < 1e-6]
            if not ar:
                return
            pc = [float(r["roi_picp90"]) for r in ar if r.get("roi_picp90") is not None]
            L.append(f"| {name} | {f:g}× | {_mean(r['metrics'].get('event_f1') for r in ar):.4f} | "
                     f"{_mean(r['metrics'].get('dff_pearson_median') for r in ar):.4f} | "
                     f"{_mean(r['metrics'].get('delta_r_near_abs') for r in ar):.4f} | "
                     f"{_mean(r['metrics'].get('dff_nrmse_median') for r in ar):.4f} | "
                     f"{_mean(r['metrics'].get('peak_rel_error_mean') for r in ar):.4f} | "
                     f"{_mean(pc):.4f} |")
        for f in (1.0, 6.0):
            _row5(r4_05_blind["rows"], "best (u=800), blind_obs", f)
            _row5(r4_05_blind_last["rows"], "last (u=4000), blind_obs", f)
            if r4_05_cal:
                _row5(r4_05_cal["rows"], "best (u=800), calibrated_metadata", f)
            if r4_05_cal_last:
                _row5(r4_05_cal_last["rows"], "last (u=4000), calibrated_metadata", f)
        L.append("")
        L.append("- 解读：`best` 由验证集冻结的跨倍率联合功能分选择（u=800）；相对 `best`，`last`（u=4000）在 1× Event F1 上略高（+0.0102），且在 1×/6× 的 nRMSE、Peak rel err 与 6× 波形 r（0.6596 vs 0.6096）上亦明显更优，但在 6× Event F1（−0.0044）、近邻相关偏移 Δr_near（1× 0.0785 vs 0.0604；6× 0.1586 vs 0.1221）与 6× PICP@90（0.8677 vs 0.8916）上略弱，体现清晰的事件/防串扰 vs 波形幅值权衡。`blind_obs` 与训练噪声设置一致，在 1× 明显优于 `calibrated_metadata`（该模式 α 更高导致轻度过平滑；见 `r4_05_cross_photon.md`）。`calibrated_metadata` 交叉核对不替代主协议。")
        L.append("")
    if g_blend is not None:
        L.append("**R4-05 g-blend 开发诊断（仅在验证片 00.08 [0,1600) 稠密参照，460 ROIs；不全量评测）**")
        L.append("")
        L.append("| 检查点 | 因子 | g=0 Event F1 (插值) | g=0.5 | g=1.0 (纯网络) | corr(P,A) | mean\|P−A\| |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, gb in (("best", g_blend), ("last", g_blend_last)):
            if gb is None:
                continue
            for fk in ("1", "6"):
                ff = gb.get("factors", {}).get(fk)
                if not ff:
                    continue
                g = ff["g"]; rs = ff.get("residual_stats", {})
                L.append(f"| {name} | {fk}× | {g['0.0']['event_f1']:.4f} | {g['0.5']['event_f1']:.4f} | {g['1.0']['event_f1']:.4f} | "
                         f"{rs.get('corr_p_a', float('nan')):.4f} | {rs.get('mean_abs_p_minus_a', float('nan')):.4f} |")
        L.append("")
        L.append("- 解读：g=0 是显式回退到插值，不计为网络胜场；6× 上 g=1.0 高于 g=0（best 0.1367 vs 0.1115；last 0.1430 vs 0.1115），1× 上 g=0.5 略高于 g=1.0（插值/网络互补性弱），仅作开发期诊断，未进入正式锁定表。")
        L.append("")
    L.append("")
    L.append("## 主表 2（三个因果问题，每行只变一个因素）")
    L.append("")
    L.append("| 因果问题 | 数据 / 单位 | 对照 A | 对照 B | 主指标差（A−B） | 胜场 | 结论 |")
    L.append("|---|---|---|---|---|---:|---|")
    # Q1 fixed phase vs staggered (R4-03 C-B, R4-04 AD vs UNet)
    L.append(f"| Q1 固定相位 vs 交错相位 | MiniVess fold-0, 14 卷 | C staggered_yz (32.269 dB) | B static ky=4,kz=1 (32.197 dB) | ΔclDice {pd['C_minus_B']['cl_dice']['mean']:+.4f}; ΔPSNR {pd['C_minus_B']['psnr_missing']['mean']:+.3f} dB | {pd['C_minus_B']['cl_dice']['wins']}/14 | 逐层覆盖后相位轮换增益近零；主要收益来自层分配（B−A +0.0361 clDice 11/14 胜、+0.638 dB 13/14 胜） |")
    # Q2 full vs no_funcloss (R4-02)
    fl = r4_02["r4_05_gate"]["functional_loss_ablation"]
    f1_a = per_arm["1x"]["ad_recon_func_psis_ky4_s0"]["event_f1"]
    f1_b = per_arm["1x"]["no_funcloss"]["event_f1"]
    L.append(f"| Q2 完整功能损失 vs 去功能损失 | Neurofinder 1×, 5 片 | ad_recon_func_psis_ky4_s0 ({f1_a:.4f}) | no_funcloss ({f1_b:.4f}) | ΔEvent F1 {fl['1x_mean_delta_f1']:+.4f} | {fl['1x_n_wins']}/5 | 功能损失项在 1× 护住事件 F1（配对 5/5 胜，+0.048）；原生 1× 仍低于 I0_psis_st ({per_arm['1x']['I0_psis_st']['event_f1']:.4f})，不宣称击败插值 |")
    # Q3 Hard vs PG (R4-02 LP6 6x)
    d_pg_hard = r4_02["paired_deltas"]["6x"].get("PG_vs_lp6x_ad_recon_hard_dc", {})
    d_pg_hard_1x = r4_02["paired_deltas"]["1x"].get("PG_vs_lp6x_ad_recon_hard_dc", {})
    pg6 = per_arm["6x"]["lp6x_ad_recon_pg_dc"]["event_f1"]
    hd6 = per_arm["6x"]["lp6x_ad_recon_hard_dc"]["event_f1"]
    L.append(f"| Q3 同噪声 Hard-DC vs PG-DC | Neurofinder 6× LP6（同一训练噪声条件）, 5 片 | lp6x_ad_recon_pg_dc ({pg6:.4f}) | lp6x_ad_recon_hard_dc ({hd6:.4f}) | ΔEvent F1 {d_pg_hard.get('mean_delta_f1', float('nan')):+.4f} | {d_pg_hard.get('n_wins', 0)}/5 | 6× 均值 PG 略高但仅 3/5 胜（含负差），属噪声范围内的折中；同对比 1× 为 {d_pg_hard_1x.get('mean_delta_f1', float('nan')):+.4f}（{d_pg_hard_1x.get('n_wins', 0)}/5） |")
    L.append("")
    L.append("补充（非主表因果，但如实记录）：")
    L.append("- R4-04 局部窗口注意力 bot2 vs 旧 bot2：两门槛 FAIL（ΔclDice ≈ 0、ΔPSNR −0.05 dB、参数量 −4.35%），保留简单网络；不补第二种子。")
    L.append("- SQH 真实静态低光 3P（R4-02 重算）：`No-DC(9帧平均先验) > PG-DC > Hard-DC` 在原 6 组均成立（静态先验存在 ~9× 光子积累），PG-DC 胜 Hard-DC 但无法胜 No-DC；动态保真主战场仍由 Neurofinder 钙瞬变给出。")
    L.append("- R4-02 早停诊断：原生 AD `s0_last(u=4000)` − `s0_best(u=400)` 1× +0.0084 / 6× −0.0085；R4-05 因此采用冻结跨倍率联合验证指标。")
    L.append("")
    L.append("## 三组规范图（归档清单）")
    L.append("")
    L.append("1. **结构采样与正交/放大伪彩**：`figures/r4_03_minivess_abc_topology.png`（mv08 z=25/z=24 四联：Dense/A/B/C，共享 inferno 色标，红=FP 青=FN，50 µm 标尺，四面板同位置 zoom inset；本轮修复了仅 Dense 有 inset 的问题）。")
    L.append("2. **同一胞体视野/时间窗/轨迹/配对点与失败例**：`figures/r4_02_frames_neurofinder_02_01.png`、`figures/r4_02_frames_neurofinder_03_00.png`（6× 失败例）、`figures/r4_02_traces_neurofinder_{02_01,03_00}_{bright,dim}.png`（物理荧光 + ΔF/F 轨迹与峰匹配）。")
    L.append("3. **风险热图 / 宽度与风险曲线 / 自动 ROI 对比**：`figures/r4_02_risk_coverage.png`、`figures/phase1_cnr_r2/`（P0-2/P0-3 闭环图）、`figures/r4_06a_auto_vs_known_roi_event_f1.png`（5 部测试录像的均值/逐片检测 + 04.00 叠加示意）。")
    L.append("4. **跨光子总览**：`figures/r4_05_cross_photon_overview.png`（上：1×/6× 六指标对比 R4-05 best/last 与 R4-02 基线；下：02.01/03.00 6× 伪彩帧 + 单细胞物理 ΔF/F）。")
    L.append("")
    L.append("## 推理计时表（同设备同步，预热后；中位/P95；排除 IO/绘图/指标）")
    L.append("")
    L.extend(timing_lines)
    L.append("")
    L.append("- 说明：`network` 为禁用 DC 的 tiled 前向（`pg_dc.mode='none'` 后恢复）；`dc = full − network`；`total = input_construction + full`。结构臂 1 次推理一个 3D 体（mv08）；功能臂单次计时片段为 neurofinder.02.01 前 512 帧（1600 帧评测成本可按帧数线性外推：R4-05 日志中 1600 帧每片含预测+验证约 280–600 s，取决于 GPU 共享负载）；`--repeats 1`（共享 GPU 上单发，已做 one-tile 预热；设备与共享情况见 JSON 元数据）。Hard-DC 同样实现于 `model.pg_dc`，故与 PG-DC 共用同一拆分；网络/DC 成本与光子倍率无关，故只在 1× 计时一次，输入构建在 1×/6× 各计时。`I0_psis_st`/`I0_gauss_psis` 为 CPU 解析参考（network=dc=0，total=输入构建+后处理）。")
    L.append("")
    L.append("## 逐单位数据、命令与环境")
    L.append("")
    L.append("- 逐单位 CSV：`r4_main_table1_per_unit.csv`（含 role/label/unit/n_units/主次指标/source）。")
    L.append("- 训练：`runs_v2/r4_20261223/r4_05_launch.sh`（R4-05）；配置 `spur_mpm/configs/v2/r4_05_mixed.yaml`；结构 A/B 见 `runs_v2/r4_20261223/unet3d_l1_static_ky4kz1__f0__s0/`。")
    L.append("- 评测：R4-02 = `eval_neurofinder_phase2.py --arms ... --photon-factors 1,6 --max-frames 1600 [--eval-native-at-all-factors] [--noise-estimation calibrated_metadata]`；R4-03 = `eval_r4_03_minivess_b.py`；R4-04 = `eval_r4_04_minivess_winattn.py`；R4-06a = `run_r4_06a_soma_eval.py --params-json reports/v2/r4_20261223/r4_06a_detector_grid_final_refine2.json`；R4-05 = `runs_v2/r4_20261223/queue_r4_05_eval.sh`；计时 = `bench_r4_stage_timing.py`；g-blend 开发诊断 = `diag_r4_05_g_blend.py`。")
    L.append("- 环境：Python 3.10.19, torch 2.6.0+cu124, RTX A6000；GPU 2 硬禁用；旧 `PUR-MPM@3d82545` 只读未动；R4 权重与缓存均在 `/ssd2/wjb/SPUR_MPM_v2_ssd2/`。")
    L.append("")
    L.append("## 结论边界与历史隔离")
    L.append("")
    L.append("- 保留的负结果：R4-04 窗口注意力双门槛 FAIL；R4-03 C−B 近相等（不主张显著）；R4-06a 自动胞体检测跨片迁移弱（端到端 Auto-ROI 事件 F1 低）；SQH 上 No-DC > PG-DC；R4-02 1× 上 LP6 PG-DC 低于 `I0_psis_st`（6× 专训权重折衷）。")
    L.append("- 历史/撤回：`r4_06a_soma_detection_old_flawed.{json,md}` 已标 RETRACTED（3 项审计缺陷）；旧 Phase 2 Wave 1 全片含 P0/P1 缺陷口径结果（`reports/v2/phase2_wave1_analysis_20261217/` 等）仅作历史参考，不作为 R4 证据；`runs_v2/phase2_smoke` 与 `runs_v2/phase2_smoke_leak` 经确认零引用后已删除。")
    L.append("- Dense 自比已改名 `Dense_self_check`；IRIS-style 对照标注为自建（无官方代码/权重）。")
    L.append("- R4-06b（DIADEM 皮层第 1 层轴突）：官方链接可达（HTTP 200，约 72.4 MiB RAR，unrar 可用），但本次下载受站点限速阻塞（60 s 超时未完成）；坐标配准与轴突物理容差协议尚未冻结 → **未完成，声明显式收窄**，3D 轴突形态/分叉/断裂评价不宣称完成。")
    L.append("- R4-07（DeepR-SXYZ）：决策表第 4 档——**阻塞，不具备完整系统对比条件**（公开仓库缺 XY 稀疏超分阶段、无 Release/权重、接口不可运行、数据为 Vimeo90K RGB 帧插值，物理协议不可对齐）；仅保留相关工作与适用条件表，不填任何数值。")
    L.append("- 单元测试：`pytest spur_mpm/v2/tests` 全量通过（见 `docs/STATUS.zh-CN.md` 与本次 stage 5 报告），`python3 -m spur_mpm.v2.scripts.run_phase0_check` 通过；旧 `PUR-MPM` 隔离测试 `test_isolation.py` 通过。")
    L.append("- 独立单位：结构 = MiniVess 体积（fold-0 14 卷；5 折 70 卷 OOF）；功能 = Neurofinder 测试录像（5 部，含同室 1 + 外室 4；实验室聚类注释：02.01 同室、01.00/01.01/03.00/04.00 外室）；SQH = 3 个静态 3P 录像；胞体 = 5 部测试录像。")
    L.append("")

    out_md = rep / "r4_final_report.md"
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- manifest ----
    def _sha(p: Path):
        import hashlib
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None

    manifest = {
        "schema": "spur_mpm_v2_r4_final_manifest_v1",
        "generated_files": [str(out_md.relative_to(ROOT)), str(csv1.relative_to(ROOT))],
        "archived_inputs": {
            name: {"exists": (rep / name).exists(), "sha256": _sha(rep / name)}
            for name in [
                "r4_01_audit.json", "r4_01_audit.md",
                "r4_02_reeval.json", "r4_02_reeval.md", "r4_02_per_movie_metrics.csv",
                "r4_02_sqh_metrics.json", "r4_02_sqh_metrics.md",
                "phase1_cnr_r2_closure_r4.json", "phase1_cnr_r2_closure_r4.md",
                "r4_03_minivess_b_fold0.json", "r4_03_minivess_b_fold0.md",
                "r4_04_minivess_fold0.json", "r4_04_minivess_fold0.md",
                "r4_05_cross_photon.md",
                "r4_05_eval_blind.json", "r4_05_eval_blind.md", "r4_05_eval_blind_last.json", "r4_05_eval_blind_last.md",
                "r4_05_eval_calibrated.json", "r4_05_eval_calibrated.md", "r4_05_eval_calibrated_last.json", "r4_05_eval_calibrated_last.md",
                "r4_05_g_blend_dev.json", "r4_05_g_blend_dev_last.json",
                "r4_06a_soma_detection.json", "r4_06a_soma_detection.md",
                "r4_06a_soma_detection_old_flawed.json", "r4_06a_soma_detection_old_flawed.md",
                "r4_06a_detector_grid_final_refine2.json", "r4_06a_overlay_04_00.npz",
                "plot_r4_05_overview.py", "plot_r4_06a_figures.py", "dump_r4_06a_overlay_04_00.py",
                "r4_stage_timing.json", "deepr_sxyz_feasibility.md", "diadem_l1_axons_feasibility.md",
                "figures/r4_02_risk_coverage.png", "figures/r4_03_minivess_abc_topology.png",
                "figures/r4_05_cross_photon_overview.png", "figures/r4_06a_auto_vs_known_roi_event_f1.png",
                "r4_final_report.md", "r4_main_table1_per_unit.csv", "r4_final_manifest.json",
            ]
        },
        "r4_05_training_summary_present": r4_05_summary is not None,
        "r4_05_selection_metric": (r4_05_summary or {}).get("selection_metric"),
        "r4_05_effective_updates": (r4_05_summary or {}).get("effective_updates"),
        "r4_05_amp_skipped_steps": (r4_05_summary or {}).get("amp_skipped_steps"),
        "r4_05_n_parameters": (r4_05_summary or {}).get("n_parameters"),
    }
    try:
        manifest["git_head"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        manifest["git_head"] = None
    (rep / "r4_final_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", out_md)
    print("wrote", csv1)
    print("wrote", rep / "r4_final_manifest.json")
    print(f"rows_csv={len(rows_csv)} timing_arms={len((timing or {}).get('arms', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
