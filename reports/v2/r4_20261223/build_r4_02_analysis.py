#!/usr/bin/env python3
"""R4-02 analysis builder: read fixed-pipeline reeval JSONs, compare against old results.

Reads:
  - reports/v2/r4_20261223/r4_02_eval_A.json / _B.json  (new strict-input exact evaluation)
  - optional r4_02_eval_calibrated.json (calibrated-metadata path for PG-DC arms)
  - reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/per_movie_metrics.csv (old)
Writes r4_02_reeval.{json,md} and per-unit CSV.  Never mutates inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

FACTORS = (1.0, 6.0)
SAMPLES = ["neurofinder.02.01", "neurofinder.01.00", "neurofinder.01.01",
           "neurofinder.03.00", "neurofinder.04.00"]

# Old -> new arm name aliases
OLD_TO_NEW = {
    "SPARC_oracle_anchor": "Dense_self_check",
}
# New arm mapping to old arm for old-vs-new diff (None if no old equivalent)
NEW_TO_OLD = {
    "Dense_self_check": "SPARC_oracle_anchor",
    "I0_static": "I0_static",
    "I0_psis_st": "I0_psis_st",
    "I0_gauss_static": "I0_gauss_static",
    "I0_gauss_psis": "I0_gauss_psis",
    "unet3d_l1_static_ky4": "unet3d_l1_static_ky4",
    "unet3d_l1_psis_ky4": "unet3d_l1_psis_ky4",
    "ad_recon_func_static_ky4": "ad_recon_func_static_ky4",
    "ad_recon_func_psis_ky4": "ad_recon_func_psis_ky4",
    "no_funcloss": "no_funcloss",
    "no_anat_gate": "no_anat_gate",
    "no_anchor": "no_anchor",
    "hard_dc": "hard_dc",
    "no_dc": "no_dc",
    "lp6x_unet3d_l1_psis": "lp6x_unet3d_l1_psis",
    "lp6x_ad_recon_pg_dc": "lp6x_ad_recon_pg_dc",
    "lp6x_ad_recon_hard_dc": "lp6x_ad_recon_hard_dc",
    "lp6x_ad_recon_no_dc": "lp6x_ad_recon_no_dc",
}

METRICS = {
    "r": ("metrics", "dff_pearson_median"),
    "event_f1": ("metrics", "event_f1"),
    "event_precision": ("metrics", "event_precision"),
    "event_recall": ("metrics", "event_recall"),
    "nrmse": ("metrics", "dff_nrmse_median"),
    "near_abs": ("metrics", "delta_r_near_abs"),
    "peak_rel_error": ("metrics", "peak_rel_error_mean"),
    "peak_attenuation": ("metrics", "peak_attenuation_mean"),
    "onset_abs_ms": ("metrics", "onset_lag_abs_ms"),
    "picp90": ("roi_picp90",),
    "half_width_median": ("roi_half_width_median",),
    "half_width_p90": ("roi_half_width_p90",),
    "active_peak_coverage": ("roi_active_peak_coverage",),
    "fp_per_min_per_cell": ("roi_diagnostics", "fp_per_min_per_cell"),
    "cnr_error": ("cnr", "all", "cnr_gt_err", "median"),
    "cnr_spatial_pool": ("cnr", "all", "cnr_spat_pool", "median"),
    "matched_precision": ("equal_precision_recall", "test_at_frozen_threshold", "precision"),
    "matched_recall": ("equal_precision_recall", "test_at_frozen_threshold", "recall"),
    "matched_f1": ("equal_precision_recall", "test_at_frozen_threshold", "f1"),
}


def get(row, path):
    x = row
    for p in path:
        if x is None or not isinstance(x, dict):
            return None
        x = x.get(p)
    return x


def load_rows(paths):
    rows = []
    for p in paths:
        if p and Path(p).exists():
            d = json.loads(Path(p).read_text())
            rows.extend(d.get("rows", []))
    return rows


def agg_by_arm(rows, factor):
    by_arm = defaultdict(list)
    for r in rows:
        if float(r["photon_reduction"]) != float(factor):
            continue
        by_arm[r["arm"]].append(r)
    out = {}
    for arm, ar in sorted(by_arm.items()):
        entry = {"n": len(ar), "samples": sorted(str(x["sample_id"]) for x in ar)}
        entry["per_sample"] = {}
        for s in ar:
            entry["per_sample"][str(s["sample_id"])] = {
                k: get(s, p) for k, p in METRICS.items()
            }
        for k, p in METRICS.items():
            vals = [float(get(s, p)) for s in ar if get(s, p) is not None and np.isfinite(float(get(s, p)))]
            entry[k] = float(np.mean(vals)) if vals else float("nan")
        # mean per-sample per-ROI FP / etc already stored
        out[arm] = entry
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-jsons", nargs="*", default=[
        "reports/v2/r4_20261223/r4_02_eval_A.json",
        "reports/v2/r4_20261223/r4_02_eval_B.json",
        "reports/v2/r4_20261223/r4_02_eval_C.json",
        "reports/v2/r4_20261223/r4_02_eval_D.json",
    ])
    ap.add_argument("--calibrated-json", default=None)
    ap.add_argument("--old-csv", default="reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/per_movie_metrics.csv")
    ap.add_argument("--out-json", default="reports/v2/r4_20261223/r4_02_reeval.json")
    ap.add_argument("--out-md", default="reports/v2/r4_20261223/r4_02_reeval.md")
    ap.add_argument("--out-csv", default="reports/v2/r4_20261223/r4_02_per_movie_metrics.csv")
    args = ap.parse_args(argv)

    rows = load_rows(args.eval_jsons)
    old_rows = []
    if Path(args.old_csv).exists():
        with Path(args.old_csv).open(encoding="utf-8-sig") as fh:
            old_rows = list(csv.DictReader(fh))

    agg = {f: agg_by_arm(rows, f) for f in FACTORS}
    old_agg = {}
    for r in old_rows:
        try:
            f = float(r["photon_reduction"])
        except Exception:
            continue
        old_agg.setdefault(f, {}).setdefault(r["arm"], []).append(r)
    old_mean = {}
    for f, arms in old_agg.items():
        old_mean[f] = {}
        for arm, ar in arms.items():
            old_mean[f][arm] = {}
            for k in ("r", "event_f1", "nrmse", "near_abs", "peak_rel_error", "peak_attenuation",
                      "onset_abs_ms", "picp90", "aurc", "cnr_error", "cnr_spatial_pool"):
                vals = []
                for r in ar:
                    v = r.get(k, "")
                    if v not in ("", None):
                        try:
                            fv = float(v)
                            if np.isfinite(fv):
                                vals.append(fv)
                        except ValueError:
                            pass
                old_mean[f][arm][k] = float(np.mean(vals)) if vals else float("nan")

    # old-vs-new delta table for shared arms/factors/metrics
    deltas = {}
    for f in FACTORS:
        for arm, a in agg[f].items():
            old_name = NEW_TO_OLD.get(arm)
            if not old_name or f not in old_mean or old_name not in old_mean[f]:
                continue
            o = old_mean[f][old_name]
            for k, p in METRICS.items():
                if k in o and np.isfinite(o[k]) and np.isfinite(a[k]):
                    deltas.setdefault(f"{f:g}x", {}).setdefault(arm, {})[k] = {
                        "old": float(o[k]), "new": float(a[k]), "delta": float(a[k] - o[k]),
                    }

    # rankings per factor/metric (higher is better except near_abs/peak/onset/fp -> lower better)
    lower_better = {"near_abs", "peak_rel_error", "onset_abs_ms", "nrmse", "fp_per_min_per_cell"}
    rankings = {}
    for f in FACTORS:
        rankings[f"{f:g}x"] = {}
        for k in ("r", "event_f1", "near_abs", "peak_rel_error", "picp90"):
            vals = [(arm, a[k]) for arm, a in agg[f].items() if np.isfinite(a[k])]
            vals.sort(key=lambda x: -x[1] if k not in lower_better else x[1])
            rankings[f"{f:g}x"][k] = [{"rank": i + 1, "arm": arm, "value": v} for i, (arm, v) in enumerate(vals)]

    # per-movie CSV
    with Path(args.out_csv).open("w", newline="", encoding="utf-8") as fh:
        strata_keys = ["strata_bright_f1", "strata_dim_f1", "strata_low_obs_row_f1", "strata_high_obs_row_f1"]
        keys = ["sample_id", "arm", "photon_reduction", *METRICS.keys(), *strata_keys]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (float(x["photon_reduction"]), str(x["arm"]), str(x["sample_id"]))):
            rec = {"sample_id": r["sample_id"], "arm": r["arm"], "photon_reduction": r["photon_reduction"]}
            for k, p in METRICS.items():
                rec[k] = get(r, p)
            st = r.get("strata") or {}
            rec["strata_bright_f1"] = get(st, ("by_ref_brightness", "bright", "event_f1"))
            rec["strata_dim_f1"] = get(st, ("by_ref_brightness", "dim", "event_f1"))
            rec["strata_low_obs_row_f1"] = get(st, ("by_observed_row_fraction", "low_le_0.25", "event_f1"))
            rec["strata_high_obs_row_f1"] = get(st, ("by_observed_row_fraction", "high_gt_0.25", "event_f1"))
            w.writerow(rec)

    # calibrated path diff summary
    cal_diff = {}
    if args.calibrated_json and Path(args.calibrated_json).exists():
        cal_rows = json.loads(Path(args.calibrated_json).read_text()).get("rows", [])
        for cr in cal_rows:
            for r in rows:
                if r["arm"] == cr["arm"] and r["sample_id"] == cr["sample_id"] and float(r["photon_reduction"]) == float(cr["photon_reduction"]):
                    key = f"{r['sample_id']}|{r['arm']}|{float(r['photon_reduction']):g}x"
                    cal_diff[key] = {
                        "blind": {"event_f1": get(r, ("metrics", "event_f1")), "r": get(r, ("metrics", "dff_pearson_median")),
                                   "picp90": r.get("roi_picp90"), "alpha": r.get("pg_alpha_override"),
                                   "read_var": r.get("pg_read_var_override")},
                        "calibrated": {"event_f1": get(cr, ("metrics", "event_f1")), "r": get(cr, ("metrics", "dff_pearson_median")),
                                        "picp90": cr.get("roi_picp90"), "alpha": cr.get("pg_alpha_override"),
                                        "read_var": cr.get("pg_read_var_override")},
                    }
                    break

    # strata summaries
    strata_out = {}
    for f in FACTORS:
        for arm in agg[f]:
            ar = [r for r in rows if r["arm"] == arm and float(r["photon_reduction"]) == f and r.get("strata")]
            if not ar:
                continue
            def avg(path):
                vals = []
                for r in ar:
                    v = get(r, ("strata",) + path)
                    if v is not None and np.isfinite(float(v)):
                        vals.append(float(v))
                return float(np.mean(vals)) if vals else float("nan")
            strata_out.setdefault(f"{f:g}x", {})[arm] = {
                "bright_f1": avg(("by_ref_brightness", "bright", "event_f1")),
                "dim_f1": avg(("by_ref_brightness", "dim", "event_f1")),
                "low_obs_row_f1": avg(("by_observed_row_fraction", "low_le_0.25", "event_f1")),
                "high_obs_row_f1": avg(("by_observed_row_fraction", "high_gt_0.25", "event_f1")),
            }

    out = {
        "schema": "spur_mpm_v2_r4_02_reeval_v1",
        "n_rows": len(rows),
        "expected_samples": SAMPLES,
        "per_arm": {f"{f:g}x": agg[f] for f in FACTORS},
        "old_vs_new_deltas": deltas,
        "rankings": rankings,
        "strata": strata_out,
        "calibrated_vs_blind": cal_diff,
        "old_provenance": {
            "csv": args.old_csv,
            "note": "old per_movie_metrics.csv was produced by pre-R4-01 pipeline (known P0/P1 defects)",
        },
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2, default=str))

    lines = [
        "# R4-02 固定权重严格输入最小复评（ky=4, 1×/6×）",
        "",
        f"- 新行数：{len(rows)}；来源：{', '.join(str(p) for p in args.eval_jsons)}",
        "- 输入管线：R4-01 严格 obs-only norm/noise 估计（盲估路径，每 arm 独立归一化参考）；旧结果为含 P0/P1 缺陷的历史口径。",
        "- 评分目标域：物理正荧光 ΔF/F（物理逆变换 + 非负截断 + P20 F0 + F0 下限）。",
        "",
        "## 1× 主表（5 部测试录像等权平均）",
        "",
        "| Arm | n | r ↑ | Event F1 ↑ | nRMSE ↓ | Δr_near ↓ | Peak err ↓ | PICP@90 | halfW med | FP/min/cell ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, a in agg[1.0].items():
        lines.append(
            f"| `{arm}` | {a['n']} | {a['r']:.4f} | {a['event_f1']:.4f} | {a['nrmse']:.4f} | {a['near_abs']:.4f} | "
            f"{a['peak_rel_error']:.4f} | {a['picp90']:.4f} | {a['half_width_median']:.4f} | {a['fp_per_min_per_cell']:.4f} |"
        )
    lines += [
        "",
        "## 6× 主表（同权重复用于 6× 退化观测）",
        "",
        "| Arm | n | r ↑ | Event F1 ↑ | nRMSE ↓ | Δr_near ↓ | Peak err ↓ | PICP@90 | halfW med | FP/min/cell ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, a in agg[6.0].items():
        lines.append(
            f"| `{arm}` | {a['n']} | {a['r']:.4f} | {a['event_f1']:.4f} | {a['nrmse']:.4f} | {a['near_abs']:.4f} | "
            f"{a['peak_rel_error']:.4f} | {a['picp90']:.4f} | {a['half_width_median']:.4f} | {a['fp_per_min_per_cell']:.4f} |"
        )
    lines += [
        "",
        "## 同精确率下召回（验证集冻结阈值）",
        "",
        "| Factor | Arm | z_thresh(val) | val_prec | test_prec | test_recall | test_F1 | z3_F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        epr = r.get("equal_precision_recall", {})
        if "selected_z_thresh" in epr:
            tf = epr.get("test_at_frozen_threshold", {})
            z3 = epr.get("test_at_z3", {})
            lines.append(
                f"| {float(r['photon_reduction']):g}× | `{r['arm']}` | {epr['selected_z_thresh']:.2f} | "
                f"{epr.get('val_precision', float('nan')):.3f} | {tf.get('precision', float('nan')):.3f} | "
                f"{tf.get('recall', float('nan')):.3f} | {tf.get('f1', float('nan')):.3f} | {z3.get('f1', float('nan')):.3f} |"
            )
    lines += [
        "",
        "## 新旧同臂差值（旧=全片、含 P0/P1 缺陷口径；新=[0,1600) 严格输入盲估口径；协议不同，仅作方向参考）",
        "",
        "| Factor | Arm | Metric | Old | New | New−Old |",
        "|---|---|---|---:|---:|---:|",
    ]
    for fac, arms_d in deltas.items():
        for arm, mets in arms_d.items():
            for k, v in mets.items():
                lines.append(f"| {fac} | `{arm}` | {k} | {v['old']:.4f} | {v['new']:.4f} | {v['delta']:+.4f} |")
    lines += ["", "## 分层统计（新口径）", "",
              "| Factor | Arm | bright F1 | dim F1 | low obs-row F1 | high obs-row F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for fac, arms_d in strata_out.items():
        for arm, v in arms_d.items():
            lines.append(f"| {fac} | `{arm}` | {v['bright_f1']:.4f} | {v['dim_f1']:.4f} | "
                         f"{v['low_obs_row_f1']:.4f} | {v['high_obs_row_f1']:.4f} |")
    if cal_diff:
        lines += ["", "## blind_obs vs calibrated_metadata（PG-DC 臂）", "",
                  "| Sample\|Arm\|Factor | blind F1 | cal F1 | blind r | cal r | blind α | cal α |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key, v in sorted(cal_diff.items()):
            b, c = v["blind"], v["calibrated"]
            lines.append(f"| {key} | {b['event_f1']:.4f} | {c['event_f1']:.4f} | {b['r']:.4f} | {c['r']:.4f} | "
                         f"{b['alpha']:.4f} | {c['alpha']:.4f} |")
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out_json} {args.out_md} {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    raise SystemExit(main())
