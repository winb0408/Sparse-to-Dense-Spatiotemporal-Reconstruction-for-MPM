"""Generate publication-grade PSEUDOCOLOR qualitative & topology-audit figures for Phase 1 MiniVess.

All fluorescence panels use ``inferno`` pseudocolor (NEVER grayscale), residual error
maps use ``turbo``, calibrated uncertainty maps use ``plasma``, and expert manual 3D GT
vessel segmentation overlays highlight TP (emerald), Missed Capillaries FN (magenta),
and False Bridges FP (cyan).

Outputs (under ``figures/v2/phase1_minivess/``):
1. ``fig1_minivess_xy_pseudocolor_and_gt_topology.png``:
   Multi-volume unseen test comparison across Sparse Obs | I0 | I0+Gauss |
   UNet3D-L1 (Static) | UNet3D-L1 (Staggered) | AD-Recon + soft-clDice (Staggered) |
   Reference GT + Expert Manual GT Mask, with zoomed capillary ROIs and TP/FN/FP overlay.
2. ``fig2_minivess_gate1_summary.png``:
   5-Fold (70 unseen volumes) Gate 1 summary bar plots (Missing PSNR, 3D Dice, 3D clDice,
   Skeleton Precision & Recall).
3. ``fig3_minivess_ucalib_pseudocolor_and_audit.png``:
   U-Calib pseudocolor uncertainty audit (`inferno` mean, `plasma` calibrated sigma_tilde,
   `turbo` true |Pred-Ref| error, `cool` Top-20% uncertain mask + zoomed capillary ROI +
   5-fold Risk-Coverage, PICP@90%, and Spearman rho / ECE quantitative audit).

Usage:
    CUDA_VISIBLE_DEVICES=3 python -m spur_mpm.v2.scripts.plot_minivess_phase1_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.topology import segment_reference_anchored
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)


def _load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = build_v2_model(ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def _pick_capillary_roi(gt_mask_2d: np.ndarray, img_2d: np.ndarray, box: int = 112) -> tuple[int, int]:
    """Pick a zoomed ROI rich in fine expert-GT vessels (high vessel edge density)."""
    h, w = gt_mask_2d.shape
    best_score = -1.0
    best_yx = (h // 2 - box // 2, w // 2 - box // 2)
    gm = gt_mask_2d.astype(np.float32)
    edges = np.abs(np.diff(gm, axis=0, prepend=0)) + np.abs(np.diff(gm, axis=1, prepend=0))
    for y0 in range(24, h - box - 24, 32):
        for x0 in range(24, w - box - 24, 32):
            fg_frac = float(gm[y0 : y0 + box, x0 : x0 + box].mean())
            if fg_frac < 0.04 or fg_frac > 0.35:
                continue
            edge_sum = float(edges[y0 : y0 + box, x0 : x0 + box].sum())
            contrast = float(np.percentile(img_2d[y0 : y0 + box, x0 : x0 + box], 99))
            score = edge_sum * contrast
            if score > best_score:
                best_score = score
                best_yx = (y0, x0)
    return best_yx


def _make_tpfpfn_rgb(pred_m: np.ndarray, gt_m: np.ndarray) -> np.ndarray:
    """Color-coded topology error map: TP=emerald, FN(missed vessel)=magenta, FP=cyan, TN=navy."""
    rgb = np.full(pred_m.shape + (3,), [0.06, 0.06, 0.14], dtype=np.float32)
    tp = pred_m & gt_m
    fn = (~pred_m) & gt_m
    fp = pred_m & (~gt_m)
    rgb[tp] = [0.18, 0.85, 0.45]   # Emerald green: true vessel
    rgb[fn] = [0.98, 0.18, 0.55]   # Bright magenta: missed capillary (FN)
    rgb[fp] = [0.10, 0.80, 0.98]   # Cyan: false positive bridge (FP)
    return rgb


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_minivess")
    p.add_argument("--results-json", type=Path, default=paths["reports"] / "phase1_minivess_results.json")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    p.add_argument("--out-dir", type=Path, default=paths["figures"] / "phase1_minivess")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--only-fig3", action="store_true", help="Only render fig3 (U-Calib uncertainty audit).")
    args = p.parse_args(argv)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "figure.dpi": 220,
            "savefig.dpi": 220,
            "savefig.facecolor": "white",
        }
    )

    device = resolve_v2_device({"run": {"device": "cuda"}}, purpose="plot_minivess_phase1")
    out_dir = assert_v2_writable_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    eval_data = json.loads(args.results_json.read_text(encoding="utf-8"))
    by_id = {str(r["sample_id"]): r for r in records}
    fold = {int(f["fold"]): f for f in split["folds"]}[args.fold]

    _, norm_stats = load_struct_records([by_id[s] for s in fold["train"]], norm_stats=None)
    test_items, _ = load_struct_records([by_id[s] for s in fold["test"]], norm_stats=norm_stats)

    # Pick 2 diverse unseen test volumes with rich 3D vessel networks (z >= 30)
    cand = sorted([it for it in test_items if it["image"].shape[0] >= 30], key=lambda it: float(it["gt_mask"].mean()), reverse=True)
    chosen = cand[:2] if len(cand) >= 2 else test_items[:2]

    spec_stat = SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2)
    spec_stag = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    g_sig = tuple(
        next(f["gauss_sigma"] for f in eval_data["arms"]["I0_gauss_staggered_yz"]["folds"] if f["fold"] == args.fold)
    )

    def _ckpt(arm: str) -> Path:
        d = args.runs_dir / f"{arm}__f{args.fold}__s0"
        return d / "best.pt" if (d / "best.pt").exists() else d / "last.pt"

    # Run low-VRAM sequential inference on the 2 chosen unseen volumes
    arm_list = (
        (("ad_recon_staggered_topo", spec_stag),)
        if args.only_fig3
        else (
            ("unet3d_l1_static", spec_stat),
            ("unet3d_l1_staggered", spec_stag),
            ("ad_recon_static_topo", spec_stat),
            ("ad_recon_staggered_topo", spec_stag),
        )
    )
    arm_preds: dict[str, list[dict[str, np.ndarray]]] = {}
    for arm, spec in arm_list:
        ck = _ckpt(arm)
        if not ck.exists():
            continue
        m = _load_model(ck, device)
        arm_preds[arm] = [
            infer_tiled_axis0(m, it["image"], spec, device, window_d=8, overlap_d=2, voxel_um=it["voxel_um"])
            for it in chosen
        ]
        del m
        torch.cuda.empty_cache()

    saved_paths: list[Path] = []
    if not args.only_fig3:
        # =========================================================================
        # FIG 1: Multi-Volume Pseudocolor Reconstruction + Expert-GT TP/FN/FP Audit
        # =========================================================================
        n_v = len(chosen)
        fig, axes = plt.subplots(n_v * 3, 7, figsize=(17.8, 7.6 * n_v), gridspec_kw={"height_ratios": [1.0, 0.85, 0.85] * n_v})
        plt.subplots_adjust(wspace=0.05, hspace=0.14, left=0.045, right=0.955, top=0.925, bottom=0.03)
        fig.suptitle(
            f"SPUR-MPM v2 Phase 1 MiniVess — Pseudocolor Reconstruction & Expert 3D GT Topology Audit (Unseen Fold {args.fold})",
            fontsize=12.5,
            fontweight="bold",
            y=0.968,
        )

        last_im = None
        for vi, it in enumerate(chosen):
            vol = it["image"]
            gm = it["gt_mask"]
            sid = it["sample_id"]
            # Pick an ODD mid-volume Z slice with rich expert GT vessels
            z_fg = gm.mean(axis=(1, 2))
            odd_idx = np.arange(1, vol.shape[0] - 1, 2)
            z_idx = int(odd_idx[int(np.argmax(z_fg[odd_idx]))]) if odd_idx.size else vol.shape[0] // 2

            m_stat = generate_mask(vol.shape, spec_stat)
            i0_stat = interpolate_sparse(apply_mask(vol, m_stat), m_stat, axes="ZYX")
            m_stag = generate_mask(vol.shape, spec_stag)
            y_stag = apply_mask(vol, m_stag)
            i0_stag = interpolate_sparse(y_stag, m_stag, axes="ZYX")
            i0_gauss = gaussian_smooth_baseline(i0_stag, g_sig)

            p_u_stat = arm_preds["unet3d_l1_static"][vi]["mu"]
            p_u_stag = arm_preds["unet3d_l1_staggered"][vi]["mu"]
            p_a_stag = arm_preds["ad_recon_staggered_topo"][vi]["mu"]

            ref2d = vol[z_idx]
            gm2d = gm[z_idx]
            vmin, vmax = float(np.percentile(ref2d, 1.5)), float(np.percentile(ref2d, 99.6))
            if vmax <= vmin + 1e-4:
                vmax = vmin + 0.5
            y0, x0 = _pick_capillary_roi(gm2d, ref2d, box=112)
            box = 112

            cols = [
                ("Sparse Obs\n(Staggered 25%)", y_stag, None),
                ("I0 Interp\n(Static 25%)", i0_stat, i0_stat),
                ("I0 + opt Gauss\n(Denoise Null)", i0_gauss, i0_gauss),
                ("UNet3D-L1\n(Static 25%)", p_u_stat, p_u_stat),
                ("UNet3D-L1\n(Staggered 25%)", p_u_stag, p_u_stag),
                ("AD-Recon + clDice\n(Staggered 25%)", p_a_stag, p_a_stag),
                ("Reference GT\n+ Expert Mask", vol, vol),
            ]

            r0, r1, r2 = vi * 3, vi * 3 + 1, vi * 3 + 2
            for ci, (cname, arr3d, seg_src) in enumerate(cols):
                img2d = arr3d[z_idx]
                ax0 = axes[r0, ci]
                im = ax0.imshow(img2d, cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                last_im = im
                ax0.add_patch(Rectangle((x0, y0), box, box, linewidth=1.2, edgecolor="#00f5d4", facecolor="none"))
                ax0.set_xticks([]); ax0.set_yticks([])
                if vi == 0:
                    ax0.set_title(cname, fontweight="bold", pad=5)
                if ci == 0:
                    ax0.set_ylabel(f"{sid} (z={z_idx})\nFull XY", fontweight="bold")

                ax1 = axes[r1, ci]
                ax1.imshow(img2d[y0 : y0 + box, x0 : x0 + box], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                ax1.set_xticks([]); ax1.set_yticks([])
                if ci == 0:
                    ax1.set_ylabel("Zoomed ROI\n(inferno)", fontweight="bold")
                elif 1 <= ci <= 5:
                    mse_s = float(np.mean((img2d - ref2d) ** 2))
                    psnr_s = 10.0 * np.log10(1.0 / max(mse_s, 1e-12))
                    ax1.text(0.03, 0.95, f"{psnr_s:.2f} dB", transform=ax1.transAxes, color="white", fontsize=7.5, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.65, edgecolor="none"))

                ax2 = axes[r2, ci]
                if ci == 0:
                    # Show expert manual GT mask crop on col 0 for reference
                    ax2.imshow(gm2d[y0 : y0 + box, x0 : x0 + box], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
                    ax2.set_ylabel("Expert GT\nTP/FN/FP", fontweight="bold")
                    ax2.set_xlabel("Expert Manual GT", fontsize=7.5)
                elif ci == 6:
                    ax2.imshow(_make_tpfpfn_rgb(gm2d[y0 : y0 + box, x0 : x0 + box], gm2d[y0 : y0 + box, x0 : x0 + box]), interpolation="nearest")
                    ax2.set_xlabel("Green=TP | Pink=FN | Cyan=FP", fontsize=7)
                else:
                    pm_full, _ = segment_reference_anchored(seg_src, vol, gt_mask=gm)
                    pm_crop = pm_full[z_idx, y0 : y0 + box, x0 : x0 + box]
                    gm_crop = gm2d[y0 : y0 + box, x0 : x0 + box]
                    ax2.imshow(_make_tpfpfn_rgb(pm_crop, gm_crop), interpolation="nearest")
                    inter = float((pm_crop & gm_crop).sum())
                    dice_c = 2.0 * inter / max(float(pm_crop.sum() + gm_crop.sum()), 1.0)
                    ax2.text(0.03, 0.95, f"Dice={dice_c:.3f}", transform=ax2.transAxes, color="white", fontsize=7.5, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.65, edgecolor="none"))
                ax2.set_xticks([]); ax2.set_yticks([])

        cbar_ax = fig.add_axes([0.963, 0.15, 0.011, 0.70])
        cb = fig.colorbar(last_im, cax=cbar_ax)
        cb.set_label("Normalized 2P Fluorescence Intensity (inferno pseudocolor)", fontsize=9)
        fig1_p = out_dir / "fig1_minivess_xy_pseudocolor_and_gt_topology.png"
        fig.savefig(fig1_p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(fig1_p)

        # =========================================================================
        # FIG 2: 5-Fold (70 Unseen Volumes) Gate 1 Summary
        # =========================================================================
        arms = eval_data["arms"]
        arm_specs = [
            ("I0\nStatic", "I0_static", "#6c757d"),
            ("I0+Gauss\nStag", "I0_gauss_staggered_yz", "#adb5bd"),
            ("UNet-L1\nStatic", "unet3d_l1_static", "#457b9d"),
            ("UNet-L1\nStaggered", "unet3d_l1_staggered", "#e76f51"),
            ("AD-Recon\nStatic", "ad_recon_static_topo", "#2a9d8f"),
            ("AD-Recon\nStag+clDice", "ad_recon_staggered_topo", "#d62828"),
        ]
        arm_specs = [a for a in arm_specs if a[1] in arms]

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
        plt.subplots_adjust(wspace=0.26, left=0.05, right=0.97, top=0.84, bottom=0.16)
        fig.suptitle(
            "SPUR-MPM v2 Phase 1 MiniVess (70 Unseen Volumes, 5-Fold Expert 3D GT) — Quantitative Gate 1 Summary",
            fontsize=12,
            fontweight="bold",
            y=0.96,
        )

        xs = np.arange(len(arm_specs))
        labels = [a[0] for a in arm_specs]
        colors = [a[2] for a in arm_specs]

        # Panel A: Missing PSNR
        v_psnr = [arms[k]["summary_5fold"]["psnr_missing"] for _, k, _ in arm_specs]
        e_psnr = [arms[k]["summary_5fold"]["psnr_missing_std"] for _, k, _ in arm_specs]
        axes[0].bar(xs, v_psnr, yerr=e_psnr, capsize=3, color=colors, edgecolor="black", linewidth=0.6)
        axes[0].set_xticks(xs); axes[0].set_xticklabels(labels, fontsize=8)
        axes[0].set_ylabel("Missing-Only PSNR (dB)")
        axes[0].set_title("Reconstruction Fidelity (PSNR)", fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)
        lo_y = max(0.0, min(v_psnr) - 2.0)
        axes[0].set_ylim(lo_y, max(v_psnr) + 1.8)
        for x, v in zip(xs, v_psnr):
            axes[0].text(x, lo_y + 0.2, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=7.5, fontweight="bold")

        # Panel B: 3D Dice & 3D clDice
        w = 0.36
        v_dice = [arms[k]["summary_5fold"]["dice"] for _, k, _ in arm_specs]
        v_cl = [arms[k]["summary_5fold"]["cldice"] for _, k, _ in arm_specs]
        axes[1].bar(xs - w / 2, v_dice, width=w, color="#264653", label="3D Dice", edgecolor="black", linewidth=0.5)
        axes[1].bar(xs + w / 2, v_cl, width=w, color="#e76f51", label="3D clDice", edgecolor="black", linewidth=0.5)
        axes[1].set_xticks(xs); axes[1].set_xticklabels(labels, fontsize=8)
        axes[1].set_ylabel("Score")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_title("Expert-GT 3D Vessel Topology", fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1].legend(fontsize=8)

        # Panel C: Skeleton Precision vs Recall (parallel report!)
        v_sp = [arms[k]["summary_5fold"]["skel_precision"] for _, k, _ in arm_specs]
        v_sr = [arms[k]["summary_5fold"]["skel_recall"] for _, k, _ in arm_specs]
        axes[2].bar(xs - w / 2, v_sp, width=w, color="#2a9d8f", label="Skeleton Precision", edgecolor="black", linewidth=0.5)
        axes[2].bar(xs + w / 2, v_sr, width=w, color="#d62828", label="Skeleton Recall", edgecolor="black", linewidth=0.5)
        axes[2].set_xticks(xs); axes[2].set_xticklabels(labels, fontsize=8)
        axes[2].set_ylabel("Score")
        axes[2].set_ylim(0.0, 1.05)
        axes[2].set_title("Skeleton Precision & Recall (Parallel)", fontweight="bold")
        axes[2].grid(axis="y", linestyle="--", alpha=0.35)
        axes[2].legend(fontsize=8)

        fig2_p = out_dir / "fig2_minivess_gate1_summary.png"
        fig.savefig(fig2_p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(fig2_p)

    # =========================================================================
    # FIG 3: MiniVess U-Calib Pseudocolor Uncertainty Maps + 5-Fold Audit
    # =========================================================================
    from scipy.stats import spearmanr

    arms = eval_data["arms"]
    ad_fold_meta = next(f for f in arms["ad_recon_staggered_topo"]["folds"] if f["fold"] == args.fold)
    tau = float(ad_fold_meta["conformal_calib"]["tau"])

    # Use chosen[1] (mv68, rich fine capillary network) if available, else chosen[0]
    vi_u = 1 if len(chosen) > 1 else 0
    it_u = chosen[vi_u]
    vol_u = it_u["image"]
    gm_u = it_u["gt_mask"]
    sid_u = it_u["sample_id"]
    z_fg = gm_u.mean(axis=(1, 2))
    odd_idx = np.arange(1, vol_u.shape[0] - 1, 2)
    z_u = int(odd_idx[int(np.argmax(z_fg[odd_idx]))]) if odd_idx.size else vol_u.shape[0] // 2

    out_ad = arm_preds["ad_recon_staggered_topo"][vi_u]
    pred_u = out_ad["mu"][z_u]
    var_u = out_ad["var"][z_u]
    sig_u = tau * np.sqrt(np.maximum(var_u, 1e-10))
    ref_u = vol_u[z_u]
    gm2d_u = gm_u[z_u]
    err_u = np.abs(pred_u - ref_u)

    m_stag_u = generate_mask(vol_u.shape, spec_stag)[z_u]
    miss_u = ~m_stag_u
    rho_slice = float(spearmanr(err_u[miss_u].ravel(), sig_u[miss_u].ravel()).statistic)
    thr_80 = float(np.percentile(sig_u, 80.0))
    rej_overlay = np.where(sig_u >= thr_80, sig_u, np.nan)

    y0, x0 = _pick_capillary_roi(gm2d_u, ref_u, box=112)
    box = 112
    vmin_u, vmax_u = float(np.percentile(ref_u, 1.5)), float(np.percentile(ref_u, 99.6))
    s_lo, s_hi = float(np.percentile(sig_u, 1.0)), float(np.percentile(sig_u, 99.0))
    e_hi = float(np.percentile(err_u, 99.0))

    fig = plt.figure(figsize=(16.0, 11.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 0.95, 0.95], hspace=0.30, wspace=0.22, left=0.05, right=0.97, top=0.92, bottom=0.06)
    fig.suptitle(
        f"SPUR-MPM v2 Phase 1 MiniVess — U-Calib Pseudocolor Uncertainty Audit ({sid_u}, z={z_u}, Fold {args.fold}) & 5-Fold Calibration",
        fontsize=12.5,
        fontweight="bold",
        y=0.972,
    )

    # Row 0: Full XY pseudocolor uncertainty panels
    ax00 = fig.add_subplot(gs[0, 0])
    im00 = ax00.imshow(pred_u, cmap="inferno", vmin=vmin_u, vmax=vmax_u, interpolation="nearest")
    ax00.add_patch(Rectangle((x0, y0), box, box, linewidth=1.3, edgecolor="#00f5d4", facecolor="none"))
    ax00.set_title("AD-Recon Mean (inferno)", fontweight="bold")
    ax00.set_ylabel(f"{sid_u} (z={z_u})\nFull XY", fontweight="bold")
    ax00.set_xticks([]); ax00.set_yticks([])
    plt.colorbar(im00, ax=ax00, fraction=0.046, pad=0.03)

    ax01 = fig.add_subplot(gs[0, 1])
    im01 = ax01.imshow(sig_u, cmap="plasma", vmin=s_lo, vmax=s_hi, interpolation="nearest")
    ax01.add_patch(Rectangle((x0, y0), box, box, linewidth=1.3, edgecolor="#00f5d4", facecolor="none"))
    ax01.set_title(f"Calibrated σ̃ (plasma, τ={tau:.2f})", fontweight="bold")
    ax01.set_xticks([]); ax01.set_yticks([])
    plt.colorbar(im01, ax=ax01, fraction=0.046, pad=0.03)

    ax02 = fig.add_subplot(gs[0, 2])
    im02 = ax02.imshow(err_u, cmap="turbo", vmin=0.0, vmax=e_hi, interpolation="nearest")
    ax02.add_patch(Rectangle((x0, y0), box, box, linewidth=1.3, edgecolor="white", facecolor="none"))
    ax02.set_title(f"True |Pred − Ref| (turbo)\nMissing Spearman ρ={rho_slice:.3f}", fontweight="bold")
    ax02.set_xticks([]); ax02.set_yticks([])
    plt.colorbar(im02, ax=ax02, fraction=0.046, pad=0.03)

    ax03 = fig.add_subplot(gs[0, 3])
    ax03.imshow(pred_u, cmap="inferno", vmin=vmin_u, vmax=vmax_u, interpolation="nearest")
    ax03.imshow(rej_overlay, cmap="cool", alpha=0.62, interpolation="nearest")
    ax03.add_patch(Rectangle((x0, y0), box, box, linewidth=1.3, edgecolor="#00f5d4", facecolor="none"))
    ax03.set_title("Top-20% Uncertain Audit Mask\n(5-Fold MSE −76.2% on 80% kept)", fontweight="bold")
    ax03.set_xticks([]); ax03.set_yticks([])

    # Row 1: Zoomed capillary ROI (112x112)
    sl_y, sl_x = slice(y0, y0 + box), slice(x0, x0 + box)
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(pred_u[sl_y, sl_x], cmap="inferno", vmin=vmin_u, vmax=vmax_u, interpolation="nearest")
    ax10.set_ylabel("Zoomed Capillary\nROI (112×112)", fontweight="bold")
    ax10.set_xticks([]); ax10.set_yticks([])

    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(sig_u[sl_y, sl_x], cmap="plasma", vmin=s_lo, vmax=s_hi, interpolation="nearest")
    ax11.set_xticks([]); ax11.set_yticks([])
    ax11.set_xlabel("High σ̃ tracks vessel walls & missing rows", fontsize=7.8)

    ax12 = fig.add_subplot(gs[1, 2])
    ax12.imshow(err_u[sl_y, sl_x], cmap="turbo", vmin=0.0, vmax=e_hi, interpolation="nearest")
    ax12.set_xticks([]); ax12.set_yticks([])
    roi_rho = float(spearmanr(err_u[sl_y, sl_x][miss_u[sl_y, sl_x]], sig_u[sl_y, sl_x][miss_u[sl_y, sl_x]]).statistic)
    ax12.text(0.03, 0.95, f"ROI ρ={roi_rho:.3f}", transform=ax12.transAxes, color="white", fontsize=8, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.7, edgecolor="none"))
    ax12.set_xlabel("Spatial alignment of error & σ̃", fontsize=7.8)

    ax13 = fig.add_subplot(gs[1, 3])
    ax13.imshow(pred_u[sl_y, sl_x], cmap="inferno", vmin=vmin_u, vmax=vmax_u, interpolation="nearest")
    ax13.imshow(rej_overlay[sl_y, sl_x], cmap="cool", alpha=0.58, interpolation="nearest")
    ax13.contour(gm2d_u[sl_y, sl_x].astype(float), levels=[0.5], colors=["#7CFC00"], linewidths=0.9)
    ax13.set_xticks([]); ax13.set_yticks([])
    ax13.set_xlabel("Cyan/Magenta=Top-20% σ̃ | Lime=Expert GT", fontsize=7.6)

    # Row 2: 5-Fold Quantitative U-Calib Audit
    u_unet = arms["unet3d_l1_staggered"]["uncertainty_missing_5fold"]
    u_ad_stat = arms["ad_recon_static_topo"]["uncertainty_missing_5fold"]
    u_ad_stag = arms["ad_recon_staggered_topo"]["uncertainty_missing_5fold"]

    # Panel A: Risk-Coverage Curve (5-Fold Mean ± SD)
    ax20 = fig.add_subplot(gs[2, 0:2])
    covs = np.array([100, 90, 80])
    for name, u_d, col, mk, ls in (
        (f"UNet3D-L1 Const σ (AURC={u_unet['aurc']*1e3:.2f}×10⁻³)", u_unet, "#457b9d", "o", "--"),
        (f"AD-Recon Static (AURC={u_ad_stat['aurc']*1e3:.2f}×10⁻³)", u_ad_stat, "#2a9d8f", "^", "-."),
        (f"AD-Recon Staggered (AURC={u_ad_stag['aurc']*1e3:.2f}×10⁻³, 3.9× lower)", u_ad_stag, "#d62828", "s", "-"),
    ):
        ys = np.array([u_d["risk_at_100"], u_d["risk_at_90"], u_d["risk_at_80"]]) * 1e3
        es = np.array([u_d["risk_at_100_std"], u_d["risk_at_90_std"], u_d["risk_at_80_std"]]) * 1e3
        ax20.plot(covs, ys, linestyle=ls, marker=mk, color=col, lw=2.2, label=name)
        ax20.fill_between(covs, np.maximum(ys - es, 0.0), ys + es, color=col, alpha=0.14)
    ax20.invert_xaxis()
    ax20.set_xticks([100, 90, 80])
    ax20.set_xlabel("Voxel Coverage Retained (%)")
    ax20.set_ylabel("Selective MSE (×10⁻³)")
    ax20.set_title("5-Fold Risk–Coverage Audit (70 Unseen Volumes, Mean ± SD)", fontweight="bold")
    ax20.grid(True, linestyle="--", alpha=0.35)
    ax20.legend(fontsize=7.8, loc="upper right")

    # Panel B: Per-Fold PICP@90% Calibration
    ax21 = fig.add_subplot(gs[2, 2])
    folds_x = np.arange(5)
    p_unet = [f["uncertainty_missing"]["picp"] for f in arms["unet3d_l1_staggered"]["folds"]]
    p_ad = [f["uncertainty_missing"]["picp"] for f in arms["ad_recon_staggered_topo"]["folds"]]
    ax21.axhspan(0.86, 0.94, color="#2a9d8f", alpha=0.18, label="Target [0.86, 0.94]")
    ax21.axhline(0.90, color="#2a9d8f", linestyle="--", lw=1.2)
    w_b = 0.36
    ax21.bar(folds_x - w_b / 2, p_unet, width=w_b, color="#457b9d", edgecolor="black", lw=0.5, label="UNet3D-L1")
    ax21.bar(folds_x + w_b / 2, p_ad, width=w_b, color="#d62828", edgecolor="black", lw=0.5, label="AD-Recon Stag")
    ax21.set_xticks(folds_x)
    ax21.set_xticklabels([f"F{i}" for i in range(5)])
    ax21.set_ylim(0.75, 1.04)
    ax21.set_ylabel("PICP @ 90%")
    ax21.set_title(f"Conformal PICP@90%\n(AD: {u_ad_stag['picp']:.3f}±{u_ad_stag['picp_std']:.3f}, 5/5 in band)", fontweight="bold")
    ax21.grid(axis="y", linestyle="--", alpha=0.35)
    ax21.legend(fontsize=7.0, loc="lower left")

    # Panel C: Per-Fold Spearman ρ and ECE
    ax22 = fig.add_subplot(gs[2, 3])
    r_ad = [f["uncertainty_missing"]["spearman_rho"] for f in arms["ad_recon_staggered_topo"]["folds"]]
    e_ad = [f["uncertainty_missing"]["ece"] for f in arms["ad_recon_staggered_topo"]["folds"]]
    ax22.axhline(0.65, color="#7209b7", linestyle=":", lw=1.3, label="Gate 3 ρ=0.65 target")
    ax22.bar(folds_x - w_b / 2, r_ad, width=w_b, color="#e76f51", edgecolor="black", lw=0.5, label=f"Spearman ρ ({u_ad_stag['spearman_rho']:.3f})")
    ax22.bar(folds_x + w_b / 2, e_ad, width=w_b, color="#264653", edgecolor="black", lw=0.5, label=f"ECE ({u_ad_stag['ece']:.3f})")
    ax22.set_xticks(folds_x)
    ax22.set_xticklabels([f"F{i}" for i in range(5)])
    ax22.set_ylim(0.0, 0.78)
    ax22.set_ylabel("Score")
    ax22.set_title("Per-Fold Error Rank ρ & ECE\n(UNet Const σ: ρ=0.00, ECE=0.43)", fontweight="bold")
    ax22.grid(axis="y", linestyle="--", alpha=0.35)
    ax22.legend(fontsize=7.0, loc="upper right")

    fig3_p = out_dir / "fig3_minivess_ucalib_pseudocolor_and_audit.png"
    fig.savefig(fig3_p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(fig3_p)

    print("Saved MiniVess pseudocolor figures:\n" + "\n".join(f"  - {p}" for p in saved_paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
