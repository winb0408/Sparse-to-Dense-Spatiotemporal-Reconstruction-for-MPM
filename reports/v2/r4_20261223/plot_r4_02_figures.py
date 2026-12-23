#!/usr/bin/env python3
"""R4-02 stage figures: fixed-window pseudocolor, physical ΔF/F traces (02.01 bright/dim,
03.00 failure example), and ROI risk-coverage / PICP summary. Pure CPU read of preview NPZ
and evaluation JSON; no model inference or GPU."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ["Dense_self_check", "I0_psis_st", "I0_gauss_psis", "unet3d_l1_psis_ky4",
        "ad_recon_func_psis_ky4_s0", "lp6x_ad_recon_pg_dc", "lp6x_ad_recon_hard_dc"]
LABELS = {"Dense_self_check": "Dense self-check", "I0_psis_st": "ST (I0_psis_st)",
          "I0_gauss_psis": "G (I0_gauss_psis)", "unet3d_l1_psis_ky4": "UNet3D-L1",
          "ad_recon_func_psis_ky4_s0": "AD s0 (native)", "lp6x_ad_recon_pg_dc": "LP6 PG-DC",
          "lp6x_ad_recon_hard_dc": "LP6 Hard-DC"}


def _find(preview_dir: Path, sample: str, arm: str, factor: str) -> Path | None:
    p = preview_dir / f"{sample.replace('.', '_')}__{arm}__{factor}.npz"
    return p if p.exists() else None


def _load(p: Path):
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def plot_traces(preview_dir: Path, sample: str, out_png: Path, factor: str = "f1"):
    avail = {a: (_find(preview_dir, sample, a, factor)) for a in ARMS}
    avail = {a: p for a, p in avail.items() if p is not None}
    if not avail:
        print("no previews for", sample)
        return
    ref_npz = _load(next(iter(avail.values())))
    # choose bright and dim ROIs by reference physical trace amplitude
    tref = ref_npz["trace_phys_ref"]  # (K, T)
    f0 = np.percentile(tref, 20.0, axis=1)
    amp = np.percentile(tref, 99.5, axis=1) - f0
    order = np.argsort(amp)
    dim_k, bright_k = int(order[0]), int(order[min(len(order) - 1, max(1, len(order) - 2))])
    for k in (bright_k, dim_k):
        fig, axes = plt.subplots(len(avail), 2, figsize=(12, 2.1 * len(avail)), sharex=True,
                                 constrained_layout=True, squeeze=False)
        for row, (arm, p) in enumerate(avail.items()):
            d = _load(p)
            tp = d["trace_phys_pred"][k]
            tr = d["trace_phys_ref"][k]
            fp0 = float(np.percentile(tp, 20.0)) if tp.size else 0.0
            dff_p = (tp - fp0) / max(abs(fp0), 1e-4)
            fr0 = float(np.percentile(tr, 20.0)) if tr.size else 0.0
            dff_r = (tr - fr0) / max(abs(fr0), 1e-4)
            tt = np.arange(tp.size)
            axes[row, 0].plot(tt, tr, color="#222", lw=1.0, label="reference")
            axes[row, 0].plot(tt, tp, color="#d95f02", lw=1.0, label="pred")
            axes[row, 0].set_ylabel(LABELS.get(arm, arm), fontsize=7)
            axes[row, 0].tick_params(labelsize=6)
            axes[row, 1].plot(tt, dff_r, color="#222", lw=1.0)
            axes[row, 1].plot(tt, dff_p, color="#d95f02", lw=1.0)
            axes[row, 1].tick_params(labelsize=6)
            if row == 0:
                axes[row, 0].set_title("Physical fluorescence trace")
                axes[row, 1].set_title("Physical ΔF/F trace")
                axes[row, 0].legend(fontsize=6, frameon=False, loc="upper right")
        which = "bright" if k == bright_k else "dim"
        fig.suptitle(f"{sample} 1× {which} cell (ROI idx {k}); fixed window [0,1600)")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png.with_name(out_png.stem + f"_{sample.replace('.', '_')}_{which}.png"), dpi=180)
        plt.close(fig)
    print("wrote trace figures for", sample)


def plot_frames(preview_dir: Path, sample: str, out_png: Path, factor: str = "f6"):
    avail = {a: _find(preview_dir, sample, a, factor) for a in ARMS}
    avail = {a: p for a, p in avail.items() if p is not None}
    if not avail:
        return
    # shared color scale from reference frame percentiles
    ref0 = _load(next(iter(avail.values())))["ref_frame"]
    vmin, vmax = float(np.percentile(ref0, 1)), float(np.percentile(ref0, 99.5))
    n = len(avail)
    fig, axes = plt.subplots(1, n + 1, figsize=(3.0 * (n + 1), 3.2), constrained_layout=True)
    axes[0].imshow(ref0, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0].set_title("Dense self-check (ref frame)", fontsize=8)
    for i, (arm, p) in enumerate(avail.items(), start=1):
        d = _load(p)
        axes[i].imshow(d["pred_frame"], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[i].set_title(LABELS.get(arm, arm), fontsize=8)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png.with_name(out_png.stem + f"_{sample.replace('.', '_')}.png"), dpi=180)
    plt.close(fig)
    print("wrote frame panel for", sample)


def plot_risk(rows: list[dict], out_png: Path):
    """Risk-coverage curves and PICP@90 / half-width summary for neural arms."""
    from collections import defaultdict
    curves = defaultdict(list)
    picp = defaultdict(list)
    hw = defaultdict(list)
    for r in rows:
        rid = r.get("roi_risk_coverage")
        if not rid:
            continue
        key = r["arm"]
        if r.get("roi_picp90") is not None:
            picp[key].append(float(r["roi_picp90"]))
        if r.get("roi_half_width_median") is not None:
            hw[key].append(float(r["roi_half_width_median"]))
        cov = np.asarray(rid.get("coverages", []), dtype=float)
        risk = np.asarray(rid.get("risks", []), dtype=float)
        if cov.size and risk.size and np.isfinite(risk).any():
            curves[key].append((cov, risk))
    if not curves:
        print("no risk curves in eval rows")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for arm, lst in curves.items():
        # interpolate onto common coverage grid
        grid = np.linspace(0.1, 1.0, 50)
        vals = []
        for cov, risk in lst:
            ok = np.isfinite(risk)
            if ok.sum() >= 2:
                vals.append(np.interp(grid, cov[ok], risk[ok]))
        if not vals:
            continue
        axes[0].plot(grid, np.mean(vals, axis=0), label=arm)
    axes[0].set_xlabel("Coverage")
    axes[0].set_ylabel("Selective risk (MSE)")
    axes[0].set_title("ROI risk-coverage (mean over packages)")
    axes[0].legend(fontsize=6, frameon=False)
    arms = sorted(picp.keys())
    axes[1].bar(np.arange(len(arms)), [np.mean(picp[a]) for a in arms], color="#4C78A8")
    axes[1].axhline(0.9, color="#667085", ls="--")
    axes[1].set_xticks(np.arange(len(arms)), arms, rotation=30, ha="right", fontsize=7)
    axes[1].set_ylabel("ROI PICP@90%")
    axes[1].set_title("Physical-domain ROI PICP@90%")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print("wrote risk figure", out_png)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview-dir", type=Path, default=Path("runs_v2/r4_20261223/r4_02_eval_previews"))
    ap.add_argument("--eval-jsons", nargs="*", default=[str(p) for p in sorted(glob.glob("reports/v2/r4_20261223/r4_02_eval_*.json"))])
    ap.add_argument("--out-dir", type=Path, default=Path("reports/v2/r4_20261223/figures"))
    args = ap.parse_args(argv)
    plot_traces(args.preview_dir, "neurofinder.02.01", args.out_dir / "r4_02_traces.png", "f1")
    plot_traces(args.preview_dir, "neurofinder.03.00", args.out_dir / "r4_02_traces.png", "f1")
    plot_frames(args.preview_dir, "neurofinder.02.01", args.out_dir / "r4_02_frames.png", "f1")
    plot_frames(args.preview_dir, "neurofinder.03.00", args.out_dir / "r4_02_frames.png", "f6")
    rows = []
    for p in args.eval_jsons:
        if Path(p).exists():
            rows.extend(json.loads(Path(p).read_text()).get("rows", []))
    if rows:
        plot_risk(rows, args.out_dir / "r4_02_risk_coverage.png")


if __name__ == "__main__":
    raise SystemExit(main())
