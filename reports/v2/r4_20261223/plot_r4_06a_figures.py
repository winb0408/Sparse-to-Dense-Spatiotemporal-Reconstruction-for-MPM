#!/usr/bin/env python3
"""R4-06a figure: auto-soma detection vs known-expert-ROI event scoring.

Panels:
  A  5-test mean: Auto-ROI (all expert GT events) vs known expert-ROI Event F1
  B  detection quality (object F1 / recall / precision) + Auto-ROI event P/R
  C  per-movie matched expert cells / total expert cells (%)   -> 01.00/03.00 drift
  D  per-movie Auto-ROI Event F1 (%)                           -> gap to Dense upper bound
  E  neurofinder.04.00 peak-frame overlay: Dense / AD s0 / I0_psis_st / I0_static
     (expert somata = cyan crosses, auto detections = green matched / red unmatched)
  F  interpretation + 04.00 matched counts

Pure CPU read of reports/v2/r4_20261223/r4_06a_soma_detection.json and the
small detection-overlay artifact r4_06a_overlay_04_00.npz (produced once by
the same frozen detector on 04.00 frames [0,1600)), no model inference here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHOD_LABELS = {
    "Dense_self_check": "Dense self-check",
    "I0_static": "ST (I0_static)",
    "I0_psis_st": "ST (I0_psis_st)",
    "I0_gauss_psis": "G (I0_gauss_psis)",
    "unet3d_l1_psis_ky4": "UNet3D-L1",
    "ad_recon_func_psis_ky4": "AD s0 (native)",
    "lp6x_ad_recon_pg_dc": "LP6 PG-DC",
}
METHOD_COLORS = {
    "Dense_self_check": "#444444",
    "I0_static": "#9e9e9e",
    "I0_psis_st": "#7b3294",
    "I0_gauss_psis": "#c2a5cf",
    "unet3d_l1_psis_ky4": "#2ca02c",
    "ad_recon_func_psis_ky4": "#1f77b4",
    "lp6x_ad_recon_pg_dc": "#d62728",
}
SUB_METHODS = [
    "Dense_self_check", "I0_static", "I0_psis_st", "I0_gauss_psis",
    "unet3d_l1_psis_ky4", "ad_recon_func_psis_ky4", "lp6x_ad_recon_pg_dc",
]
OVERLAY_ARMS = [
    ("Dense_self_check", "Dense self-check (upper bound)"),
    ("ad_recon_func_psis_ky4", "AD s0 native"),
    ("I0_psis_st", "I0_psis_st (interpolation)"),
    ("I0_static", "I0_static (interpolation)"),
]


def _mean(xs):
    v = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def _overlay_panel(ax, z, arm, title, first=False):
    frame = z[f"{arm}__frame"]
    lo, hi = np.percentile(frame, 1.0), np.percentile(frame, 99.5)
    ax.imshow(frame, cmap="inferno", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
    ax.scatter(z["expert_x"], z["expert_y"], s=16, marker="+", c="#7fe7ff",
               linewidths=0.8, label="expert soma centroid")
    dy, dx = z[f"{arm}__det_y"], z[f"{arm}__det_x"]
    dm = z[f"{arm}__det_matched"].astype(bool)
    if (~dm).any():
        ax.scatter(dx[~dm], dy[~dm], s=26, marker="o", facecolors="none",
                   edgecolors="#ff4d4d", linewidths=0.9, label="auto ROI unmatched (FP)")
    if dm.any():
        ax.scatter(dx[dm], dy[dm], s=30, marker="o", facecolors="none",
                   edgecolors="#3cff5a", linewidths=1.2, label="auto ROI matched (TP)")
    n_det, n_tp = int(z[f"{arm}__n_det"]), int(z[f"{arm}__n_tp"])
    ax.set_title(f"{title}\ndetections={n_det}, matched experts={n_tp}/235", fontsize=8.6, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    if first:
        ax.legend(fontsize=6.0, frameon=True, framealpha=0.78, loc="lower left",
                  borderpad=0.35, handletextpad=0.4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path,
                    default=Path("reports/v2/r4_20261223/r4_06a_soma_detection.json"))
    ap.add_argument("--overlay", type=Path,
                    default=Path("reports/v2/r4_20261223/r4_06a_overlay_04_00.npz"))
    ap.add_argument("--out", type=Path,
                    default=Path("reports/v2/r4_20261223/figures/r4_06a_auto_vs_known_roi_event_f1.png"))
    args = ap.parse_args(argv)

    d = json.loads(args.json.read_text())
    rows = d["rows"]
    tests = [r for r in rows if r.get("split") == "test"]
    movies = list(dict.fromkeys(r["sample_id"] for r in tests))
    methods = list(dict.fromkeys(r["method"] for r in tests))
    sub_methods = [m for m in SUB_METHODS if m in methods]
    x = np.arange(len(methods))
    w = 0.38

    fig = plt.figure(figsize=(18.5, 15.2))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.0, 1.08, 1.22, 0.95],
                          left=0.045, right=0.985, top=0.905, bottom=0.06,
                          hspace=0.72, wspace=0.27)

    # ---- A: 5-test mean Auto-ROI vs known expert-ROI Event F1 ----
    ax = fig.add_subplot(gs[0, 0:2])
    mean_e2e = [_mean(r["end_to_end_auto_roi"]["event_f1"] for r in tests if r["method"] == m) for m in methods]
    mean_known = [_mean(r["known_expert_roi"]["event_f1"] for r in tests if r["method"] == m) for m in methods]
    ax.bar(x - w / 2, mean_e2e, w, color="#4C78A8", label="Auto-ROI Event F1 (all expert GT events in denominator)")
    ax.bar(x + w / 2, mean_known, w, color="#F58518", label="Known expert-ROI Event F1 (same weights)")
    for i in range(len(methods)):
        ax.text(x[i] - w / 2, mean_e2e[i] + 0.008, f"{mean_e2e[i]:.3f}", ha="center", fontsize=6.4)
        ax.text(x[i] + w / 2, mean_known[i] + 0.008, f"{mean_known[i]:.3f}", ha="center", fontsize=6.4)
    ax.set_xticks(x, [METHOD_LABELS.get(m, m) for m in methods], rotation=25, ha="right", fontsize=7.4)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Event F1 (5 test movies, equal-weight mean)", fontsize=8)
    ax.set_title("A. End-to-end Auto-ROI vs known expert-ROI event F1 (5 test movies)")
    ax.legend(fontsize=6.8, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # ---- B: object detection quality + Auto-ROI event precision/recall ----
    ax = fig.add_subplot(gs[0, 2:4])
    mean_f1 = [_mean(r["f1"] for r in tests if r["method"] == m) for m in methods]
    mean_rec = [_mean(r["recall"] for r in tests if r["method"] == m) for m in methods]
    mean_prec = [_mean(r["precision"] for r in tests if r["method"] == m) for m in methods]
    mean_e2e_p = [_mean(r["end_to_end_auto_roi"]["event_precision"] for r in tests if r["method"] == m) for m in methods]
    mean_e2e_r = [_mean(r["end_to_end_auto_roi"]["event_recall"] for r in tests if r["method"] == m) for m in methods]
    ax.bar(x - w / 2, mean_f1, w, color="#54A24B", label="Object F1 (IoU/centroid matching)")
    ax.bar(x + w / 2, mean_rec, w, color="#E45756", label="Object recall")
    ax.plot(x, mean_prec, "s--", color="#72B7B2", ms=4, lw=1.1, label="Object precision")
    ax.plot(x, mean_e2e_p, "o:", color="#4C78A8", ms=4, lw=1.1, label="Auto-ROI Event precision")
    ax.plot(x, mean_e2e_r, "^:", color="#B279A2", ms=4, lw=1.1, label="Auto-ROI Event recall")
    ax.set_xticks(x, [METHOD_LABELS.get(m, m) for m in methods], rotation=25, ha="right", fontsize=7.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Object / event score (mean)", fontsize=8)
    ax.set_title("B. Soma detection quality (object F1 / recall / precision) and Auto-ROI P/R")
    ax.legend(fontsize=6.4, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # ---- C: per-movie matched expert cells / total ----
    ax = fig.add_subplot(gs[1, 0:2])
    xm = np.arange(len(movies)); bw = 0.12
    for j, m in enumerate(sub_methods):
        vals = [100.0 * r["tp"] / max(r["n_ref"], 1) for r in tests if r["method"] == m]
        ax.bar(xm + (j - (len(sub_methods) - 1) / 2) * bw, vals, bw,
               color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    for i, mv in enumerate(movies):
        nref = next(r["n_ref"] for r in tests if r["sample_id"] == mv)
        ax.text(xm[i], 59.0, f"n_ref={nref}", ha="center", fontsize=6.6, color="#333")
        if mv in ("neurofinder.01.00", "neurofinder.03.00"):
            ax.text(xm[i], 46.0, "domain drift:\nall methods ≤ ~5%", ha="center", va="top",
                    fontsize=6.2, color="#8b0000", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#fff5f5", ec="#d4a0a0", lw=0.6))
    ax.set_xticks(xm, [m.replace("neurofinder.", "") for m in movies], fontsize=8)
    ax.set_ylim(0, 66)
    ax.set_ylabel("matched expert cells / total (%)", fontsize=8)
    ax.set_title("C. Per-movie auto-detection: matched expert cells / total (Dense = upper bound)")
    ax.legend(fontsize=5.9, frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.08), columnspacing=0.8, handlelength=1.2)
    ax.grid(axis="y", alpha=0.25)

    # ---- D: per-movie Auto-ROI Event F1 ----
    ax = fig.add_subplot(gs[1, 2:4])
    for j, m in enumerate(sub_methods):
        vals = [100.0 * r["end_to_end_auto_roi"]["event_f1"] for r in tests if r["method"] == m]
        ax.bar(xm + (j - (len(sub_methods) - 1) / 2) * bw, vals, bw,
               color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    for i, mv in enumerate(movies):
        r = next(r for r in tests if r["method"] == "ad_recon_func_psis_ky4" and r["sample_id"] == mv)
        ax.text(xm[i], 18.3, f"AD {100 * r['end_to_end_auto_roi']['event_f1']:.1f}%", ha="center",
                fontsize=6.3, color="#1f77b4")
    ax.set_xticks(xm, [m.replace("neurofinder.", "") for m in movies], fontsize=8)
    ax.set_ylim(0, 20)
    ax.set_ylabel("Auto-ROI Event F1 (%)", fontsize=8)
    ax.set_title("D. Per-movie end-to-end Auto-ROI Event F1 (all expert GT events in denominator)")
    ax.legend(fontsize=5.9, frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.08), columnspacing=0.8, handlelength=1.2)
    ax.grid(axis="y", alpha=0.25)

    # ---- E: 04.00 overlay on the peak frame ----
    have_ov = args.overlay.exists()
    ov_ax = [fig.add_subplot(gs[2, j]) for j in range(4)]
    if have_ov:
        z = np.load(args.overlay, allow_pickle=False)
        peak = int(z["peak_frame"])
        for k, (ax, (arm, lab)) in enumerate(zip(ov_ax, OVERLAY_ARMS)):
            if f"{arm}__frame" in z.files:
                _overlay_panel(ax, z, arm, f"E{k + 1}. 04.00  {lab}", first=(k == 0))
            else:
                ax.text(0.5, 0.5, f"{lab}\n(no overlay data)", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"E{k + 1}")
        fig.text(0.5, 0.474,
                 f"E. neurofinder.04.00 (hindlimb S1, 235 expert somata) peak-activity frame t={peak} (dense-ref argmax of frame mean) — frozen detector, zero training.  "
                 "Cyan + = expert soma centroid; green circle = matched auto ROI (TP); red circle = unmatched auto ROI (FP).  AD-Recon detects 53/235 vs interpolation 0/235.",
                 ha="center", fontsize=8.4)
    else:
        ov_ax[0].text(0.5, 0.5, "overlay artifact not found", ha="center", va="center",
                      transform=ov_ax[0].transAxes)
        ov_ax[0].set_xticks([]); ov_ax[0].set_yticks([])

    # ---- F: 04.00 matched count bar + honest interpretation ----
    ax = fig.add_subplot(gs[3, 0:2])
    mv = "neurofinder.04.00"
    vals = []
    for m in methods:
        r = next(r for r in tests if r["sample_id"] == mv and r["method"] == m)
        vals.append((METHOD_LABELS[m], r["tp"], r["n_ref"], r["n_detected"], r["end_to_end_auto_roi"]["event_f1"]))
    xr = np.arange(len(vals))
    tp = [v[1] for v in vals]
    ax.bar(xr, tp, 0.62, color=[METHOD_COLORS[m] for m in methods])
    for i, (lab, t, nr, nd, ef) in enumerate(vals):
        ax.text(i, t + 2, f"{t}/{nr}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax.text(i, t + (24 if t >= 100 else 12), f"det={nd}  e2eF1={ef:.3f}", ha="center", va="bottom", fontsize=5.9)
    ax.set_xticks(xr, [v[0] for v in vals], rotation=22, ha="right", fontsize=6.8)
    ax.set_ylim(0, max(tp) * 1.30)
    ax.set_ylabel("Matched expert cells (TP)", fontsize=8)
    ax.set_title("F. neurofinder.04.00 matched expert cells: AD 53/235 vs interpolation 0/235")
    ax.grid(axis="y", alpha=0.25)

    ax = fig.add_subplot(gs[3, 2:4])
    ax.axis("off")
    txt = (
        "Reading (honest boundaries)\n"
        "• End-to-end Auto-ROI Event F1 collapses from the known-ROI level\n"
        "  (R4-02: ~0.51-0.54 at 1x) to <=0.033 for every learned arm (best\n"
        "  AD s0 0.022; Dense self-check upper bound only 0.095).\n"
        "• 04.00 (hindlimb S1) is the one movie where learned AD-Recon s0\n"
        "  beats interpolation: 53/235 matched expert cells (det 501) vs\n"
        "  0/235 for I0_psis_st (det 0), I0_gauss_psis (det 0), I0_static\n"
        "  (det 5); still half of the Dense upper bound (113/235).\n"
        "• Domain drift: 01.00 (2/345 Dense), 01.01 (150/350 Dense),\n"
        "  03.00 (13/621 Dense) stay low across ALL methods - detector frozen\n"
        "  on 00.08 only; cross-movie soma detection is a real limit.\n"
        "• Expert ROIs annotate active cells only; unlabeled real somata\n"
        "  count as false positives (Dense precision 0.291), so object F1\n"
        "  understates quality; treat as directionally consistent only.\n"
        "• Many AD s0 04.00 detections sit near the frame border (39% within\n"
        "  60 px) and stay unmatched (only 6/53 TP are near-border); the\n"
        "  borders carry no expert ROIs, so they are counted as FP.\n"
        "• R4-05 best.pt is not part of the R4-06a run set."
    )
    ax.text(0.0, 1.0, txt, va="top", ha="left", fontsize=7.3)
    ax.set_title("Interpretation", fontsize=9)

    fig.suptitle(
        "R4-06a (audit-fixed v2): zero-training soma detection and end-to-end physical ΔF/F event scoring\n"
        "Detector frozen on 00.08 [0,1600) dense reference; 1600 frames per test movie; all expert GT events in the auto-ROI denominator",
        fontsize=11.4, y=0.975)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
