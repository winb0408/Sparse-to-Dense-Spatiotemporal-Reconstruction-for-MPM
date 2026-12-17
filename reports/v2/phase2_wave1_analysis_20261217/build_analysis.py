#!/usr/bin/env python3
"""Read-only, CPU-only summary of the completed Phase 2 Wave 1 JSON.

Writes only to a NEW output directory. Does not import project training code,
load checkpoints, modify input files, or run inference. No test-based selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

FACTORS = [1.0, 4.0, 6.0, 10.0]
SAMPLES = ["neurofinder.02.01", "neurofinder.01.00", "neurofinder.01.01",
           "neurofinder.03.00", "neurofinder.04.00"]
GAUSS = "I0_gauss_psis"
NATIVE = "ad_recon_func_psis_ky4"
UNET = "lp6x_unet3d_l1_psis"
PG = "lp6x_ad_recon_pg_dc"
HARD = "lp6x_ad_recon_hard_dc"
NO = "lp6x_ad_recon_no_dc"
PRESSURE = [GAUSS, NATIVE, UNET, PG, HARD, NO]
LABELS = {GAUSS: "Gaussian PSIS", NATIVE: "Native AD (ens3)", UNET: "LP6 UNet",
          PG: "LP6 PG-DC", HARD: "LP6 Hard-DC", NO: "LP6 No-DC"}
# Metrics remain in their evaluated domains; no re-computation or conversion.
METRICS = {
    "r": ("metrics", "dff_pearson_median"),
    "event_f1": ("metrics", "event_f1"),
    "nrmse": ("metrics", "dff_nrmse_median"),
    "near_abs": ("metrics", "delta_r_near_abs"),
    "peak_rel_error": ("metrics", "peak_rel_error_mean"),
    "peak_attenuation": ("metrics", "peak_attenuation_mean"),
    "onset_abs_ms": ("metrics", "onset_lag_abs_ms"),
    "picp90": ("roi_picp90",),
    "aurc": ("roi_risk_coverage", "aurc"),
    "cnr_error": ("cnr", "all", "cnr_gt_err", "median"),
    "cnr_spatial_pool": ("cnr", "all", "cnr_spat_pool", "median"),
}
TITLES = {
    "r": "波形 Pearson r ↑",
    "event_f1": "钙瞬态事件 F1 ↑",
    "nrmse": "ΔF/F nRMSE ↓",
    "near_abs": "近邻相关绝对偏移 ↓",
    "cnr_error": "参考误差 CNR ↑（归一化域）",
    "peak_rel_error": "峰值相对幅度误差 ↓",
    "picp90": "经验 ROI 点覆盖率（目标 0.90）",
}
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", secondary="#52514e",
                  grid="#e1e0d9", axis="#c3c2b7",
                  colors=["#2a78d6", "#eb6834", "#1baf7a"],
                  grays=["#52514e", "#898781", "#383835"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", secondary="#c3c2b7",
                 grid="#2c2c2a", axis="#383835",
                 colors=["#3987e5", "#d95926", "#199e70"],
                 grays=["#c3c2b7", "#898781", "#f0efec"]),
}
AGG_NOTE = ("5 部录像等权平均；r / nRMSE / CNR 先取包内 ROI 中位数；F1 为包内 ROI 事件 micro-F1。"
            "\n1× 为原片；4/6/10× 为合成压力，不是实采低光。无置信区间或显著性声明；全部数值见配套表格。")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(row: dict, key: str) -> float | None:
    obj = row
    for field in METRICS[key]:
        if obj is None:
            return None
        obj = obj[field]
    if obj is None:
        return None
    value = float(obj)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite scalar {row['sample_id']} {row['arm']} {key}")
    return value


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def md_table(records: list[dict], fields: list[tuple[str, str]], digits=4) -> str:
    result = ["| " + " | ".join(label for key, label in fields) + " |",
              "| " + " | ".join("---" for _ in fields) + " |"]
    for row in records:
        vals = []
        for key, _ in fields:
            val = row[key]
            if val is None:
                vals.append("—")
            elif isinstance(val, (float, np.floating)):
                vals.append(f"{val:.{digits}f}")
            else:
                vals.append(str(val))
        result.append("| " + " | ".join(vals) + " |")
    return "\n".join(result)


def set_style(theme):
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.labelsize": 11, "figure.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"], "savefig.facecolor": theme["surface"],
        "text.color": theme["ink"], "axes.labelcolor": theme["secondary"],
        "xtick.color": theme["secondary"], "ytick.color": theme["secondary"],
        "axes.edgecolor": theme["axis"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def endpoint_labels(ax, ends, theme):
    """Space direct labels in axis coordinates and connect them to true endpoints."""
    lo, hi = ax.get_ylim()
    ys = [(y - lo) / (hi - lo) for y, name in ends]
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [max(0.07, min(0.93, ys[i])) for i in order]
    sep = 0.095
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + sep)
    if placed[-1] > 0.94:
        placed = [v - (placed[-1] - 0.94) for v in placed]
    for i in range(len(placed) - 2, -1, -1):
        placed[i] = min(placed[i], placed[i + 1] - sep)
    for pos, original in zip(placed, order):
        y, name = ends[original]
        ax.annotate(name, xy=(10, y), xycoords="data", xytext=(0.73, pos),
                    textcoords="axes fraction", fontsize=10, ha="left", va="center",
                    color=theme["ink"], annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=theme["axis"]))


def style_axis(ax, title, key, all_values, theme):
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlim(0.7, 14.0)
    ax.set_xticks(FACTORS, ["1×", "4×", "6×", "10×"])
    ax.set_xlabel("合成光子减少倍率（行观测率始终 25%）")
    ax.grid(axis="y", color=theme["grid"], linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if key in ("r", "event_f1"):
        ax.set_ylim(0.0, 1.0)
    elif key == "picp90":
        ax.set_ylim(0.65, 1.02)
        ax.axhline(0.9, color=theme["secondary"], lw=0.8, ls=":")
    else:
        ax.set_ylim(0, max(all_values) * 1.15)


def line_figure(summary, arms, styles, keys, title, subtitle, theme):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.12,
                        wspace=0.22, hspace=0.55)
    fig.suptitle(title, x=0.055, y=0.974, ha="left", fontsize=22, fontweight="bold")
    fig.text(0.055, 0.925, subtitle, fontsize=12, color=theme["secondary"])
    handles = []
    for arm in arms:
        st = styles[arm]
        handles.append(Line2D([0], [0], color=st["color"], marker=st["marker"],
                              ls=st["ls"], lw=1.8, markersize=8,
                              markeredgecolor=theme["surface"], markeredgewidth=1.2,
                              label=LABELS[arm]))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.048, 0.89),
               ncol=len(arms), frameon=False, fontsize=12, handlelength=2.8,
               labelcolor=theme["ink"])
    for ax, key in zip(axes.ravel(), keys):
        vals, ends = [], []
        for arm in arms:
            values = [summary[(arm, f)][key] for f in FACTORS]
            if any(v is None for v in values):
                raise ValueError((arm, key, values))
            vals.extend(values)
            st = styles[arm]
            ax.plot(FACTORS, values, color=st["color"], marker=st["marker"],
                    linestyle=st["ls"], linewidth=1.7, markersize=8,
                    markeredgecolor=theme["surface"], markeredgewidth=1.2,
                    zorder=4 if arm == PG else 3)
            ends.append((values[-1], LABELS[arm]))
        style_axis(ax, TITLES[key], key, vals, theme)
        endpoint_labels(ax, ends, theme)
    fig.text(0.055, 0.035, AGG_NOTE, fontsize=10.5, linespacing=1.6,
             color=theme["secondary"])
    return fig


def domain_figure(index, theme):
    arms = [PG, UNET, NATIVE]
    styles = {PG: dict(color=theme["colors"][2], marker="o"),
              UNET: dict(color=theme["grays"][0], marker="s"),
              NATIVE: dict(color=theme["colors"][1], marker="^")}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.80, bottom=0.12,
                        wspace=0.40, hspace=0.40)
    fig.suptitle("跨实验室异质性：逐录像展示，不以总体均值替代难域", x=0.055,
                 y=0.97, ha="left", fontsize=21, fontweight="bold")
    fig.text(0.055, 0.92, "五部录像全部保留；03.00（Losonczy / CA1 / GCaMP6f）是显著难域。所有方法固定于对应训练条件。",
             fontsize=12, color=theme["secondary"])
    handles = [Line2D([0], [0], linestyle="", markersize=9, marker=styles[a]["marker"],
                      color=styles[a]["color"], markeredgecolor=theme["surface"],
                      markeredgewidth=1.2, label=LABELS[a]) for a in arms]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.048, 0.885),
               ncol=3, frameon=False, labelcolor=theme["ink"], fontsize=12)
    ybase = np.arange(len(SAMPLES))
    names = ["02.01 · 同室新鼠", "01.00 · Hausser", "01.01 · Hausser",
             "03.00 · Losonczy", "04.00 · Harvey"]
    for ri, key in enumerate(["r", "event_f1"]):
        for ci, factor in enumerate([1.0, 6.0, 10.0]):
            ax = axes[ri, ci]
            ax.set_title(f"{factor:g}× | {TITLES[key]}", loc="left", pad=12)
            ax.axhspan(2.55, 3.45, color=theme["grid"], alpha=0.60, zorder=0)
            for j, arm in enumerate(arms):
                v = [get(index[(s, arm, factor)], key) for s in SAMPLES]
                ax.plot(v, ybase + (j - 1) * 0.18, linestyle="", marker=styles[arm]["marker"],
                        markersize=8, color=styles[arm]["color"],
                        markeredgecolor=theme["surface"], markeredgewidth=1.2)
            ax.set_yticks(ybase, names)
            ax.set_ylim(4.5, -0.5)
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.grid(axis="x", color=theme["grid"], linewidth=0.65)
            ax.set_axisbelow(True)
    fig.text(0.055, 0.035,
             "每个点是一部完整录像的包内统计，不是种子重复、置信区间或独立神经元重复。\n"
             "r 为 ROI Pearson 中位数；F1 为包内全部 ROI 钙瞬态事件 micro-F1；具体值见 per_movie_metrics.csv / pressure_tables.md。",
             color=theme["secondary"], fontsize=10.5, linespacing=1.6)
    return fig


def build_sensitivity(data, out, source, source_hash):
    """Supplement: external-only mean and across-movie median, without rerunning eval."""
    records = []
    stats = {}
    for factor in FACTORS:
        for arm in PRESSURE:
            rs = [r for r in data["rows"] if r["arm"] == arm and r["photon_reduction"] == factor]
            for subset, select, reduction in [
                ("all5_mean", rs, np.mean),
                ("external4_mean", [r for r in rs if r["tier"] == "external_lab"], np.mean),
                ("all5_median", rs, np.median),
            ]:
                item = dict(model=LABELS[arm], arm=arm, photon_reduction=factor,
                            aggregation=subset, n_movies=len(select))
                for key in METRICS:
                    values = [get(r, key) for r in select]
                    item[key] = None if all(v is None for v in values) else float(reduction(values))
                records.append(item)
                stats[(arm, factor, subset)] = item
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "aggregation_sensitivity.csv", records)
    text = ("# 压力测试：聚合口径敏感性\n\n"
            "all5_mean = 五包等权均值（含一包同室新鼠）；external4_mean = 四包外室等权均值（来自三家外室）；"
            "all5_median = 五包包级统计的跨包中位数。三种口径均完整保留既有行，不重新推理、不挑 ROI、不做显著性检验。\n\n"
            "重点：6× 时 LP6 UNet 的 02.01 nRMSE 为 8.4403，显著影响五包均值；PG-DC 对 UNet 的 nRMSE 只在 2/5 包更低。"
            "10× 时该包 UNet nRMSE 达 22.4574。外室口径及跨包中位数是预先报告的补充，不替换原五包主口径。\n\n")
    fields = [("model", "方法"), ("aggregation", "聚合"), ("r", "r ↑"),
              ("event_f1", "事件 F1 ↑"), ("nrmse", "nRMSE ↓"),
              ("near_abs", "近邻绝对偏移 ↓"), ("peak_rel_error", "峰值相对幅度误差 ↓")]
    for factor in (6.0, 10.0):
        text += f"## {factor:g}×\n\n" + md_table(
            [r for r in records if r["photon_reduction"] == factor], fields) + "\n\n"
    (out / "aggregation_sensitivity.md").write_text(text, encoding="utf-8")
    for mode, theme in THEMES.items():
        set_style(theme)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.subplots_adjust(left=0.12, right=0.985, top=0.80, bottom=0.12,
                            wspace=0.45, hspace=0.40)
        fig.suptitle("聚合敏感性：五包总体均值 ≠ 四包外室均值", x=0.055, y=0.97,
                     ha="left", fontsize=22, fontweight="bold")
        fig.text(0.055, 0.92, "原五包主口径完整保留，另列外室四包（3 家实验室）；两组有重叠，不是独立重复。所有点均为描述性均值。",
                 color=theme["secondary"], fontsize=12)
        handles = [Line2D([0], [0], color=theme["colors"][i], marker=m, linestyle="",
                          markersize=9, markeredgecolor=theme["surface"], markeredgewidth=1.2,
                          label=label) for i, m, label in [(0, "o", "五包均值（含同室新鼠）"), (1, "s", "仅四包外室均值")]]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.048, 0.885),
                   ncol=2, frameon=False, labelcolor=theme["ink"], fontsize=12)
        arms = [UNET, PG, HARD, NO]
        y = np.arange(len(arms))
        for ri, factor in enumerate([6.0, 10.0]):
            for ci, key in enumerate(["event_f1", "nrmse", "near_abs"]):
                ax = axes[ri, ci]
                ax.set_title(f"{factor:g}× | {TITLES[key]}", loc="left", pad=12)
                vals = []
                for i, subset in enumerate(["all5_mean", "external4_mean"]):
                    v = [stats[(arm, factor, subset)][key] for arm in arms]
                    vals.append(v)
                    ax.plot(v, y, linestyle="", marker=["o", "s"][i], markersize=8,
                            color=theme["colors"][i], markeredgecolor=theme["surface"], markeredgewidth=1.2, zorder=3)
                for j in range(len(arms)):
                    ax.plot([vals[0][j], vals[1][j]], [j, j], color=theme["axis"], lw=1, zorder=2)
                ax.set_yticks(y, [LABELS[arm] for arm in arms])
                ax.set_ylim(3.5, -0.5)
                ax.set_xlim(0, max(vals[0] + vals[1]) * 1.18)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.grid(axis="x", color=theme["grid"], linewidth=0.65)
                ax.set_axisbelow(True)
        fig.text(0.055, 0.035,
                 "6×：PG-DC 对 LP6 UNet 的 nRMSE 优势只出现在 2/5 包；外室均值 0.8019 vs 0.7708（更低更好）。\n"
                 "事件 F1：PG-DC 的外室均值略低于 Hard-DC；不可将五包平均领先写成外室一致领先。全部数值另附 CSV / Markdown。",
                 color=theme["secondary"], fontsize=10.5, linespacing=1.6)
        suffix = "_dark" if mode == "dark" else ""
        fig.savefig(out / f"aggregation_sensitivity{suffix}.png", dpi=180)
        fig.savefig(out / f"aggregation_sensitivity{suffix}.pdf")
        plt.close(fig)
    assert sha256(source) == source_hash
    (out / "source_manifest.json").write_text(json.dumps({
        "source_json": str(source), "source_sha256": source_hash,
        "script_sha256": sha256(Path(__file__)),
        "n_records": len(records), "no_inference": True,
        "outputs": {p.name: sha256(p) for p in out.iterdir() if p.is_file()},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Sensitivity output:", out, "records=", len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sensitivity-only", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    before = sha256(source)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data["rows"]
    assert data["protocol"] == "S1_crosslab" and data["ky"] == 4
    assert data["completed_runs_count"] == 16 and not data["is_preliminary"]
    assert not data["invalid_predictions"] and not data["pending_neural_arms"]
    assert data["max_frames"] == 0 and data["val_frames"] == 0
    assert len(rows) == 245 and sum(data["package_frames"].values()) == 17325
    index = {(r["sample_id"], r["arm"], float(r["photon_reduction"])): r for r in rows}
    assert len(index) == len(rows), "Duplicate result key"
    assert {r["sample_id"] for r in rows} == set(SAMPLES)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["arm"], float(r["photon_reduction"]))].append(r)
    assert len(groups) == 49
    assert all(len(rs) == 5 and {r["sample_id"] for r in rs} == set(SAMPLES)
               for rs in groups.values())
    assert Counter(float(r["photon_reduction"]) for r in rows) == {1.0: 95, 4.0: 50, 6.0: 50, 10.0: 50}
    for arm in PRESSURE:
        for f in FACTORS:
            assert (arm, f) in groups
    n_rois = sum(int(index[(s, NATIVE, 1.0)]["metrics"]["n_rois"]) for s in SAMPLES)
    assert n_rois == 1729
    if args.sensitivity_only:
        build_sensitivity(data, args.out.resolve(), source, before)
        return
    # Refuse overwrite: evaluation artifacts and previous summaries stay untouched.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    per_movie = []
    for row in rows:
        item = {"sample_id": row["sample_id"], "arm": row["arm"],
                "photon_reduction": float(row["photon_reduction"]), "tier": row["tier"],
                "frames": data["package_frames"][row["sample_id"]],
                "n_rois": int(row["metrics"]["n_rois"])}
        item.update({key: get(row, key) for key in METRICS})
        per_movie.append(item)
    per_movie.sort(key=lambda r: (r["photon_reduction"], r["arm"], SAMPLES.index(r["sample_id"])))
    write_csv(out / "per_movie_metrics.csv", per_movie)
    summary = {}
    for (arm, factor), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        item = {"arm": arm, "photon_reduction": factor, "n_movies": len(rs)}
        for key in METRICS:
            v = [get(r, key) for r in rs]
            assert all(x is None for x in v) or all(x is not None for x in v)
            item[key] = None if all(x is None for x in v) else float(np.mean(v))
        summary[(arm, factor)] = item
    write_csv(out / "summary_by_arm_factor.csv", list(summary.values()))
    pressure_records = [dict(model=LABELS[a], **summary[(a, f)]) for f in FACTORS for a in PRESSURE]
    write_csv(out / "pressure_summary.csv", pressure_records)
    # Independent scalar spot-check against the known native result.
    assert abs(summary[(NATIVE, 1.0)]["r"] - 0.84358) < 1e-5
    assert abs(summary[(PG, 6.0)]["event_f1"] - 0.37196) < 1e-5
    assert abs(summary[(UNET, 10.0)]["nrmse"] - 5.27610) < 1e-5
    table_fields = [("model", "方法"), ("r", "r ↑"), ("event_f1", "事件 F1 ↑"),
                    ("nrmse", "nRMSE ↓"), ("near_abs", "近邻绝对偏移 ↓"),
                    ("cnr_error", "CNR_error ↑"), ("picp90", "经验 PICP")]
    table_text = "# 压力测试数值表\n\n" + AGG_NOTE.replace("\n", "\n\n") + "\n\n"
    table_text += ("Native AD 为原生数据训练的三种子集成；LP6 四组为 6× 合成低光专训的单种子。"
                   "每个模型在 1/4/6/10× 测试时固定原有权重。两者不是等预算比较。\n\n"
                   "主功能 r/F1/nRMSE/近邻指标采用物理正荧光域；CNR_error 和 PICP 采用现有实现的归一化域。"
                   "PICP 不是物理域 ΔF/F 已验证的覆盖率，更高也不必然更好。\n\n")
    for factor in FACTORS:
        table_text += f"## {factor:g}×\n\n"
        table_text += md_table([r for r in pressure_records if r["photon_reduction"] == factor], table_fields) + "\n\n"
    table_text += "## 各录像：6× / 10×，PG-DC 对比 LP6 UNet\n\n"
    movie_table = []
    for factor in (6.0, 10.0):
        for s in SAMPLES:
            for arm in (PG, UNET):
                r = index[(s, arm, factor)]
                movie_table.append(dict(sample=s.removeprefix("neurofinder."), factor=factor,
                                        model=LABELS[arm], **{k: get(r, k) for k in ("r", "event_f1", "nrmse", "picp90")}))
    table_text += md_table(movie_table, [("sample", "录像"), ("factor", "倍率"), ("model", "方法"),
                                        ("r", "r ↑"), ("event_f1", "事件 F1 ↑"),
                                        ("nrmse", "nRMSE ↓"), ("picp90", "经验 PICP")])
    (out / "pressure_tables.md").write_text(table_text + "\n", encoding="utf-8")
    native_records = [dict(model=a, **summary[(a, 1.0)]) for a in data["canonical_arms"]
                      if a != "SPARC_oracle_anchor"]
    (out / "native_1x_table.md").write_text(
        "# 原生 1×：五包等权平均\n\n" + AGG_NOTE.replace("\n", "\n\n") + "\n\n"
        + md_table(native_records, table_fields) + "\n", encoding="utf-8")
    image_files = []
    for mode, theme in THEMES.items():
        set_style(theme)
        training_arms = [GAUSS, NATIVE, PG]
        training_styles = {a: dict(color=theme["colors"][i], marker=["s", "^", "o"][i],
                                   ls=["--", "-.", "-"][i]) for i, a in enumerate(training_arms)}
        dc_arms = [UNET, PG, HARD, NO]
        dc_styles = {
            UNET: dict(color=theme["grays"][0], marker="s", ls="--"),
            PG: dict(color=theme["colors"][2], marker="o", ls="-"),
            HARD: dict(color=theme["grays"][1], marker="^", ls="-."),
            NO: dict(color=theme["grays"][2], marker="D", ls=":"),
        }
        figures = [
            ("pressure_training_regimes", line_figure(
                summary, training_arms, training_styles,
                ["r", "event_f1", "nrmse", "cnr_error", "near_abs", "peak_rel_error"],
                "压力测试：原生训练并不自动获得低光鲁棒性",
                "Gaussian 为无训练基线；Native AD 为原生训练 ens3；LP6 PG-DC 为 6× 专训单模型。每个模型跨倍率固定权重。", theme)),
            ("pressure_dc_tradeoffs", line_figure(
                summary, dc_arms, dc_styles,
                ["r", "event_f1", "nrmse", "cnr_error", "near_abs", "picp90"],
                "6× 专训四组：PG-DC 的事件收益伴随指标权衡",
                "全部为单种子固定权重；PG-DC 用强调色，其余用线型和标记区分。覆盖率过高不等于校准更准确。", theme)),
            ("crosslab_per_movie", domain_figure(index, theme)),
        ]
        pdf_path = out / ("pressure_comparison.pdf" if mode == "light" else "pressure_comparison_dark.pdf")
        with PdfPages(pdf_path, metadata={"Title": "Phase 2 Wave 1 — pressure test and cross-lab analysis"}) as pdf:
            for stem, fig in figures:
                png_path = out / f"{stem}{'_dark' if mode == 'dark' else ''}.png"
                fig.savefig(png_path, dpi=180)
                pdf.savefig(fig)
                image_files.append(png_path)
                plt.close(fig)
    assert sha256(source) == before, "Source result changed during analysis"
    manifest = {
        "date": "2026-12-17", "source_json": str(source), "source_sha256": before,
        "analysis_script": str(Path(__file__).resolve()), "script_sha256": sha256(Path(__file__)),
        "protocol": data["protocol"], "ky": 4, "n_unique_rows": len(index),
        "n_movies": 5, "n_frames": 17325, "n_expert_rois": n_rois,
        "per_factor_rows": {str(k): v for k, v in Counter(r["photon_reduction"] for r in rows).items()},
        "aggregation": "equal-weight arithmetic mean over five movies; source per-movie scalars unchanged",
        "functional_domain": "physical positive fluorescence -> per-ROI P20 delta-F/F",
        "cnr_domain": "normalized traces; existing independent CNR delta-F/F implementation",
        "coverage_domain": "normalized traces; empirical ROI-by-timepoint coverage",
        "no_retraining": True, "no_inference": True, "no_gpu": True,
        "scope": "Wave 1 S1 ky4 only; not Wave 2 / LOLO / ky2 or ky8",
        "best_checkpoints": data["best_checkpoints"],
        "outputs": {p.name: sha256(p) for p in out.iterdir() if p.is_file()},
    }
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["source_sha256", "n_unique_rows", "n_movies", "n_frames", "n_expert_rois"]}, ensure_ascii=False))
    print("Output:", out)
    print("Files:", [p.name for p in out.iterdir()])


if __name__ == "__main__":
    main()
