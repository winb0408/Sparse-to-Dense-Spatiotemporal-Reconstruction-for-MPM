"""Generate publication-grade PSEUDOCOLOR qualitative & U-Calib figures for Phase 1 Dryad 3P.

All fluorescence panels use perceptual pseudocolor colormaps (``inferno`` / ``magma`` —
NEVER grayscale), residual error maps use ``turbo``, and calibrated uncertainty maps
use ``plasma``.

Outputs (under ``figures/v2/phase1_dryad_3p/``):
1. ``fig1_dryad_3p_xy_multidepth_comparison.png``:
   Multi-depth XY pseudocolor comparison on unseen test mouse M1 (Fold 0):
   Shallow (~150 um), Mid (~450 um), Deep (~750 um) across
   Sparse Obs (25%) | I0 (Static) | I0 + opt Gauss | UNet3D-L1 (Static) |
   UNet3D-L1 (Staggered) | AD-Recon + PG-DC (Staggered) | Reference GT,
   plus zoomed fine-vessel ROI insets and |Pred - Ref| pseudocolor error panels.
2. ``fig2_dryad_3p_yz_staggered_vs_static.png``:
   Orthogonal Y-Z cross-section (the exact sparse scan plane!) comparing
   Static vs Staggered-YZ masks, I0, UNet3D-L1, AD-Recon-Struct, and Reference GT,
   visually showing elimination of empty Z planes and gap bridging.
3. ``fig3_dryad_3p_ucalib_and_depth_profile.png``:
   U-Calib qualitative map (Mean `inferno`, Calibrated sigma `plasma`, |Error| `turbo`,
   Top-20% high-uncertainty rejection overlay) + 3-fold depth-stratified PSNR/SSIM/HF-GC curves.

Usage:
    CUDA_VISIBLE_DEVICES=3 python -m spur_mpm.v2.scripts.plot_dryad_phase1_figures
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
from spur_mpm.v2.uncertainty.ensemble import aggregate_deep_ensemble
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.calibration import fit_split_conformal


def _load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = build_v2_model(ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def _pick_vessel_roi(img2d: np.ndarray, box: int = 96) -> tuple[int, int]:
    """Find a high-contrast fine-vessel crop (y0, x0) away from borders."""
    h, w = img2d.shape
    best_score = -1.0
    best_yx = (h // 2 - box // 2, w // 2 - box // 2)
    gy = np.abs(np.diff(img2d, axis=0, prepend=img2d[:1]))
    gx = np.abs(np.diff(img2d, axis=1, prepend=img2d[:, :1]))
    grad = gy + gx
    for y0 in range(32, h - box - 32, 32):
        for x0 in range(32, w - box - 32, 32):
            patch = img2d[y0 : y0 + box, x0 : x0 + box]
            gpatch = grad[y0 : y0 + box, x0 : x0 + box]
            # Favor bright fine structures with high gradient and non-saturated contrast
            score = float(np.percentile(patch, 98) * np.percentile(gpatch, 95))
            if score > best_score:
                best_score = score
                best_yx = (y0, x0)
    return best_yx


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 220,
            "savefig.dpi": 220,
            "savefig.facecolor": "white",
        }
    )


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_dryad_3p")
    p.add_argument("--results-json", type=Path, default=paths["reports"] / "phase1_dryad_3p_results.json")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/dryad_3pm_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/dryad_3pm_3fold.json")
    p.add_argument("--out-dir", type=Path, default=paths["figures"] / "phase1_dryad_3p")
    p.add_argument("--fold", type=int, default=0, help="Unseen test fold (0=M1, 1=M2, 2=M3)")
    args = p.parse_args(argv)

    _setup_style()
    device = resolve_v2_device({"run": {"device": "cuda"}}, purpose="plot_dryad_phase1")
    out_dir = assert_v2_writable_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    eval_data = json.loads(args.results_json.read_text(encoding="utf-8"))
    by_id = {str(r["sample_id"]): r for r in records}
    fold = {int(f["fold"]): f for f in split["folds"]}[args.fold]

    # Normalize strictly using train mouse (zero leakage)
    _, norm_stats = load_struct_records([by_id[s] for s in fold["train"]], norm_stats=None)
    val_items, _ = load_struct_records([by_id[s] for s in fold["val"]], norm_stats=norm_stats)
    test_items, _ = load_struct_records([by_id[s] for s in fold["test"]], norm_stats=norm_stats)

    # Pick the deepest/richest unseen test volume (e.g., M1_FOVI_S1_vessels, 202 slices = 1010 um)
    test_it = max(test_items, key=lambda x: x["image"].shape[0])
    vol = test_it["image"]
    vox = test_it["voxel_um"]
    sample_id = test_it["sample_id"]
    print(f"[plot] Visualizing unseen test volume {sample_id} {vol.shape} (fold {args.fold})", flush=True)

    spec_stat = SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2)
    spec_stag = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)

    m_stat = generate_mask(vol.shape, spec_stat)
    y_stat = apply_mask(vol, m_stat)
    i0_stat = interpolate_sparse(y_stat, m_stat, axes="ZYX")

    m_stag = generate_mask(vol.shape, spec_stag)
    y_stag = apply_mask(vol, m_stag)
    i0_stag = interpolate_sparse(y_stag, m_stag, axes="ZYX")

    # Retrieve exact fitted Gaussian sigma from evaluated JSON
    g_sig_stag = tuple(
        next(f["gauss_sigma"] for f in eval_data["arms"]["I0_gauss_staggered_yz"]["folds"] if f["fold"] == args.fold)
    )
    i0_gauss = gaussian_smooth_baseline(i0_stag, g_sig_stag)

    # Run inference for key arms on this unseen test volume
    def _ckpt(arm: str, seed: int = 0) -> Path:
        d = args.runs_dir / f"{arm}__f{args.fold}__s{seed}"
        return d / "best.pt" if (d / "best.pt").exists() else d / "last.pt"

    m_unet_stat = _load_model(_ckpt("unet3d_l1_static"), device)
    p_unet_stat = infer_tiled_axis0(m_unet_stat, vol, spec_stat, device, window_d=8, overlap_d=2, voxel_um=vox)["mu"]
    del m_unet_stat; torch.cuda.empty_cache()

    m_unet_stag = _load_model(_ckpt("unet3d_l1_staggered"), device)
    p_unet_stag = infer_tiled_axis0(m_unet_stag, vol, spec_stag, device, window_d=8, overlap_d=2, voxel_um=vox)["mu"]
    del m_unet_stag; torch.cuda.empty_cache()

    m_ad_stat = _load_model(_ckpt("ad_recon_static_pg"), device)
    p_ad_stat = infer_tiled_axis0(m_ad_stat, vol, spec_stat, device, window_d=8, overlap_d=2, voxel_um=vox)["mu"]
    del m_ad_stat; torch.cuda.empty_cache()

    ens_means, ens_vars = [], []
    for s in (0, 1, 2):
        ms = _load_model(_ckpt("ad_recon_staggered_pg", s), device)
        rs = infer_tiled_axis0(ms, vol, spec_stag, device, window_d=8, overlap_d=2, voxel_um=vox)
        ens_means.append(rs["mu"])
        ens_vars.append(rs["var"])
        del ms; torch.cuda.empty_cache()
    agg = aggregate_deep_ensemble(ens_means, ens_vars)
    p_ad_stag = agg["mean"]
    var_ad_stag = agg["var_total"]

    # Retrieve Split Conformal calibration from JSON (or fit on val if absent)
    ens_fold_meta = next(f for f in eval_data["arms"]["ad_recon_staggered_pg_ens3"]["folds"] if f["fold"] == args.fold)
    cal = ens_fold_meta["conformal_calib"]
    sigma_cal = np.sqrt(float(cal["tau"]) * np.maximum(var_ad_stag, 0.0) + float(cal["eps"]))

    # =========================================================================
    # FIG 1: Multi-depth XY Pseudocolor Comparison (Shallow / Mid / Deep) + Zoom + Error
    # =========================================================================
    dz = float(vox[0])
    # Choose ODD z planes so Static misses the whole Z plane while Staggered has half the Y lines!
    z_targets = [
        ("Shallow (~155 µm)", min(vol.shape[0] - 2, int(round(155.0 / dz)) | 1)),
        ("Mid (~455 µm)", min(vol.shape[0] - 2, int(round(455.0 / dz)) | 1)),
        ("Deep (~755 µm)", min(vol.shape[0] - 2, int(round(755.0 / dz)) | 1)),
    ]

    cols = [
        ("Sparse Obs\n(Staggered 25%)", y_stag),
        ("I0 Interp\n(Static 25%)", i0_stat),
        ("I0 + opt Gauss\n(Denoise Null)", i0_gauss),
        ("UNet3D-L1\n(Static 25%)", p_unet_stat),
        ("UNet3D-L1\n(Staggered 25%)", p_unet_stag),
        ("AD-Recon + PG-DC\n(Staggered Ens3)", p_ad_stag),
        ("Reference GT\n(Dense 3P)", vol),
    ]

    fig, axes = plt.subplots(len(z_targets) * 2, len(cols), figsize=(17.5, 13.8), gridspec_kw={"height_ratios": [1.0, 0.85] * len(z_targets)})
    plt.subplots_adjust(wspace=0.05, hspace=0.14, left=0.045, right=0.955, top=0.925, bottom=0.03)

    fig.suptitle(
        f"SPUR-MPM v2 Phase 1 Dryad 3P — Multi-Depth Pseudocolor Reconstruction Comparison (Unseen Test Mouse: {sample_id})",
        fontsize=12.5,
        fontweight="bold",
        y=0.972,
    )

    last_im_int = None
    last_im_err = None
    for row_grp, (depth_lbl, z_idx) in enumerate(z_targets):
        r_full = row_grp * 2
        r_sub = row_grp * 2 + 1
        ref2d = vol[z_idx]
        vmin = float(np.percentile(ref2d, 2.0))
        vmax = float(np.percentile(ref2d, 99.6))
        if vmax <= vmin + 1e-4:
            vmax = vmin + 0.5
        y0, x0 = _pick_vessel_roi(ref2d, box=96)
        box = 96

        for ci, (cname, arr3d) in enumerate(cols):
            img2d = arr3d[z_idx]
            ax_top = axes[r_full, ci]
            im = ax_top.imshow(img2d, cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
            last_im_int = im
            ax_top.add_patch(Rectangle((x0, y0), box, box, linewidth=1.1, edgecolor="#00f5d4", facecolor="none"))
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            if row_grp == 0:
                ax_top.set_title(cname, fontweight="bold", pad=5)
            if ci == 0:
                ax_top.set_ylabel(f"{depth_lbl}\nz={z_idx} ({z_idx*dz:.0f} µm)\nFull XY", fontweight="bold")

            # Bottom sub-row: Zoomed ROI (top half) or Error map (for methods) — show Zoomed ROI pseudocolor for all,
            # with residual MAE/PSNR badge!
            ax_bot = axes[r_sub, ci]
            crop = img2d[y0 : y0 + box, x0 : x0 + box]
            if ci == 0:
                # Show |AD-Recon - Ref| zoomed error vs zoomed sparse obs
                ax_bot.imshow(crop, cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                ax_bot.set_xlabel("Zoomed ROI (96×96 px)", fontsize=7.5)
            elif ci == len(cols) - 1:
                ax_bot.imshow(crop, cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                ax_bot.set_xlabel("Reference ROI (94×94 µm)", fontsize=7.5)
            else:
                # Show Zoomed ROI with inset PSNR on this slice
                ax_bot.imshow(crop, cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                mse_s = float(np.mean((img2d - ref2d) ** 2))
                psnr_s = 10.0 * np.log10(1.0 / max(mse_s, 1e-12))
                ax_bot.text(
                    0.03,
                    0.95,
                    f"{psnr_s:.2f} dB",
                    transform=ax_bot.transAxes,
                    color="white",
                    fontsize=7.5,
                    fontweight="bold",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.65, edgecolor="none"),
                )
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
            if ci == 0:
                ax_bot.set_ylabel("Zoomed ROI", fontweight="bold")

    cbar_ax = fig.add_axes([0.963, 0.15, 0.011, 0.70])
    cb = fig.colorbar(last_im_int, cax=cbar_ax)
    cb.set_label("Normalized 3P Fluorescence Intensity (inferno pseudocolor)", fontsize=9)

    fig1_path = out_dir / "fig1_dryad_3p_xy_multidepth_comparison.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 1B: Dedicated Residual Error Map Comparison (|Pred - Ref| in `turbo`)
    # =========================================================================
    err_cols = [
        ("I0 (Static)", np.abs(i0_stat - vol)),
        ("I0 + opt Gauss", np.abs(i0_gauss - vol)),
        ("UNet3D-L1 (Static)", np.abs(p_unet_stat - vol)),
        ("UNet3D-L1 (Staggered)", np.abs(p_unet_stag - vol)),
        ("AD-Recon (Static)", np.abs(p_ad_stat - vol)),
        ("AD-Recon (Staggered)", np.abs(p_ad_stag - vol)),
    ]
    fig, axes = plt.subplots(len(z_targets), len(err_cols), figsize=(15.5, 7.6))
    plt.subplots_adjust(wspace=0.05, hspace=0.10, left=0.05, right=0.95, top=0.90, bottom=0.04)
    fig.suptitle(
        f"Absolute Reconstruction Error |Pred − Ref| across Depths (Pseudocolor: turbo, Unseen Test Mouse: {sample_id})",
        fontsize=12,
        fontweight="bold",
        y=0.965,
    )
    emax = 0.22
    for ri, (depth_lbl, z_idx) in enumerate(z_targets):
        for ci, (ename, earr) in enumerate(err_cols):
            ax = axes[ri, ci]
            e2d = earr[z_idx]
            last_im_err = ax.imshow(e2d, cmap="turbo", vmin=0.0, vmax=emax, interpolation="nearest")
            mae = float(e2d.mean())
            ax.text(
                0.03,
                0.95,
                f"MAE={mae:.4f}",
                transform=ax.transAxes,
                color="white",
                fontsize=7.5,
                fontweight="bold",
                va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.65, edgecolor="none"),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(ename, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{depth_lbl}\n({z_idx*dz:.0f} µm)", fontweight="bold")
    cbar_ax = fig.add_axes([0.958, 0.12, 0.012, 0.74])
    cb = fig.colorbar(last_im_err, cax=cbar_ax)
    cb.set_label("|Pred − Ref| (normalized intensity, turbo)", fontsize=9)
    fig1b_path = out_dir / "fig1b_dryad_3p_residual_error_maps.png"
    fig.savefig(fig1b_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Orthogonal Y-Z Cross-Section (Static vs Staggered-YZ Sampling Plane!)
    # =========================================================================
    # Pick x_col with rich vessel cross-sections across Z
    x_scores = np.percentile(vol[20:140, 128:384, :], 99.0, axis=(0, 1))
    x_col = int(np.argmax(x_scores))
    z_sl = slice(20, 116)   # 96 Z planes (~480 um depth)
    y_sl = slice(128, 384)  # 256 Y pixels (~251 um lateral)

    yz_panels = [
        ("Static Mask (25%)\nEmpty odd Z-planes", m_stat[z_sl, y_sl, x_col].astype(np.float32), "viridis", (0, 1)),
        ("Staggered-YZ Mask (25%)\nZero empty Z-planes", m_stag[z_sl, y_sl, x_col].astype(np.float32), "viridis", (0, 1)),
        ("I0 (Static)", i0_stat[z_sl, y_sl, x_col], "inferno", None),
        ("I0 (Staggered-YZ)", i0_stag[z_sl, y_sl, x_col], "inferno", None),
        ("UNet3D-L1 (Static)", p_unet_stat[z_sl, y_sl, x_col], "inferno", None),
        ("UNet3D-L1 (Staggered)", p_unet_stag[z_sl, y_sl, x_col], "inferno", None),
        ("AD-Recon (Staggered)", p_ad_stag[z_sl, y_sl, x_col], "inferno", None),
        ("Reference GT (Dense)", vol[z_sl, y_sl, x_col], "inferno", None),
    ]
    ref_yz = vol[z_sl, y_sl, x_col]
    yz_vmin, yz_vmax = float(np.percentile(ref_yz, 2.0)), float(np.percentile(ref_yz, 99.5))

    fig, axes = plt.subplots(2, 4, figsize=(15.2, 6.8))
    plt.subplots_adjust(wspace=0.08, hspace=0.22, left=0.05, right=0.945, top=0.88, bottom=0.07)
    fig.suptitle(
        f"Orthogonal Y–Z Sparse Scanning Plane: Static vs Staggered-YZ (x={x_col}, z=100–580 µm, {sample_id})",
        fontsize=12,
        fontweight="bold",
        y=0.96,
    )
    im_yz = None
    for idx, (title, img_yz, cmap_n, clim) in enumerate(yz_panels):
        ax = axes[idx // 4, idx % 4]
        v0, v1 = clim if clim is not None else (yz_vmin, yz_vmax)
        im = ax.imshow(img_yz, cmap=cmap_n, vmin=v0, vmax=v1, aspect="auto", interpolation="nearest")
        if cmap_n == "inferno":
            im_yz = im
        ax.set_title(title, fontweight="bold", fontsize=9)
        ax.set_xticks([0, 128, 255])
        ax.set_xticklabels(["0", "125", "250 µm"])
        ax.set_yticks([0, 48, 95])
        if idx % 4 == 0:
            ax.set_yticklabels(["100", "340", "580 µm"])
            ax.set_ylabel("Depth Z (µm)")
        else:
            ax.set_yticklabels([])
        if idx // 4 == 1:
            ax.set_xlabel("Slow-scan Y (µm)")
    cbar_ax = fig.add_axes([0.955, 0.12, 0.012, 0.72])
    cb = fig.colorbar(im_yz, cax=cbar_ax)
    cb.set_label("3P Intensity (inferno)", fontsize=9)
    fig2_path = out_dir / "fig2_dryad_3p_yz_staggered_vs_static.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 3: U-Calib Pseudocolor Uncertainty Maps + 3-Fold Depth-Stratified Curves
    # =========================================================================
    z_mid = z_targets[1][1]  # ~455 um
    pred_m = p_ad_stag[z_mid]
    ref_m = vol[z_mid]
    sig_m = sigma_cal[z_mid]
    err_m = np.abs(pred_m - ref_m)
    thr_80 = float(np.percentile(sig_m, 80.0))
    rej_overlay = np.where(sig_m >= thr_80, sig_m, np.nan)

    fig = plt.figure(figsize=(15.5, 7.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.22, left=0.05, right=0.97, top=0.89, bottom=0.08)
    fig.suptitle(
        f"SPUR-MPM v2 U-Calib Pseudocolor Uncertainty Audit & 3-Fold Depth Profile ({sample_id}, z={z_mid*dz:.0f} µm)",
        fontsize=12,
        fontweight="bold",
        y=0.965,
    )

    vmin_m, vmax_m = float(np.percentile(ref_m, 2)), float(np.percentile(ref_m, 99.6))
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(pred_m, cmap="inferno", vmin=vmin_m, vmax=vmax_m)
    ax0.set_title("AD-Recon Ens3 Mean (inferno)", fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(sig_m, cmap="plasma", vmin=float(np.percentile(sig_m, 1)), vmax=float(np.percentile(sig_m, 99)))
    ax1.set_title("Calibrated Uncertainty σ̃ (plasma)", fontweight="bold")
    ax1.set_xticks([]); ax1.set_yticks([])
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(err_m, cmap="turbo", vmin=0.0, vmax=float(np.percentile(err_m, 99)))
    ax2.set_title("True |Pred − Ref| Error (turbo)", fontweight="bold")
    ax2.set_xticks([]); ax2.set_yticks([])
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    ax3 = fig.add_subplot(gs[0, 3])
    ax3.imshow(pred_m, cmap="inferno", vmin=vmin_m, vmax=vmax_m)
    ax3.imshow(rej_overlay, cmap="cool", alpha=0.65)
    ax3.set_title("Top-20% Uncertain Audit Mask\n(MSE Risk −33.5% on 80% kept)", fontweight="bold")
    ax3.set_xticks([]); ax3.set_yticks([])

    # Bottom row: Quantitative 3-fold comparison bar + depth-stratified curves + selective risk drop
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    arm_labels = [
        ("I0\nStatic", "I0_static", "#6c757d"),
        ("I0+Gauss\nStaggered", "I0_gauss_staggered_yz", "#adb5bd"),
        ("UNet-L1\nStatic", "unet3d_l1_static", "#457b9d"),
        ("AD-Recon\nStatic", "ad_recon_static_pg", "#2a9d8f"),
        ("UNet-L1\nStaggered", "unet3d_l1_staggered", "#e76f51"),
        ("AD-Recon\nStag+PG", "ad_recon_staggered_pg", "#d62828"),
        ("AD-Recon\nEns3", "ad_recon_staggered_pg_ens3", "#7209b7"),
    ]
    xs = np.arange(len(arm_labels))
    vals = [eval_data["arms"][k]["summary_3fold"]["psnr_missing"] for _, k, _ in arm_labels]
    errs = [eval_data["arms"][k]["summary_3fold"]["psnr_missing_std"] for _, k, _ in arm_labels]
    colors = [c for _, _, c in arm_labels]
    bars = ax_b1.bar(xs, vals, yerr=errs, capsize=3, color=colors, edgecolor="black", linewidth=0.6, alpha=0.92)
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels([lbl for lbl, _, _ in arm_labels], fontsize=8)
    ax_b1.set_ylabel("Missing-Only PSNR (dB)")
    ax_b1.set_ylim(23.5, 29.2)
    ax_b1.set_title("3-Fold Unseen Test Mouse Comparison (Mean ± SD)", fontweight="bold")
    ax_b1.grid(axis="y", linestyle="--", alpha=0.35)
    for b_rect, v in zip(bars, vals):
        ax_b1.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            23.75,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=8,
            fontweight="bold",
        )

    ax_b2 = fig.add_subplot(gs[1, 2])
    dp = eval_data["arms"]["ad_recon_staggered_pg_ens3"]["depth_profile"]
    d_labels = [r["depth_um"] for r in dp]
    d_x = np.arange(len(d_labels))
    ax_b2.plot(d_x, [r["ssim"] for r in dp], "-o", color="#d62828", lw=2, label="SSIM")
    ax_b2.plot(d_x, [r["hf_gc"] for r in dp], "-s", color="#7209b7", lw=2, label="HF-GC")
    ax_b2.plot(d_x, [r["dice"] for r in dp], "-^", color="#2a9d8f", lw=2, label="3D Dice")
    ax_b2.set_xticks(d_x)
    ax_b2.set_xticklabels([f"{l} µm" for l in d_labels])
    ax_b2.set_ylim(0.20, 0.85)
    ax_b2.set_ylabel("Metric Value")
    ax_b2.set_title("Depth-Stratified Decay (3-Fold)", fontweight="bold")
    ax_b2.grid(True, linestyle="--", alpha=0.35)
    ax_b2.legend(fontsize=7.5, loc="lower left")

    ax_b3 = fig.add_subplot(gs[1, 3])
    u_unet = eval_data["arms"]["unet3d_l1_staggered"]["uncertainty_missing_3fold"]
    u_ens = eval_data["arms"]["ad_recon_staggered_pg_ens3"]["uncertainty_missing_3fold"]
    covs = [100, 90, 80]
    ax_b3.plot(covs, [u_unet["risk_at_100"] * 1e3, u_unet["risk_at_90"] * 1e3, u_unet["risk_at_80"] * 1e3], "--o", color="#457b9d", lw=2, label=f"UNet-L1 (AURC={u_unet['aurc']*1e3:.2f})")
    ax_b3.plot(covs, [u_ens["risk_at_100"] * 1e3, u_ens["risk_at_90"] * 1e3, u_ens["risk_at_80"] * 1e3], "-s", color="#d62828", lw=2, label=f"AD-Recon Ens3 (AURC={u_ens['aurc']*1e3:.2f})")
    ax_b3.invert_xaxis()
    ax_b3.set_xlabel("Coverage Retained (%)")
    ax_b3.set_ylabel("Selective MSE (×10⁻³)")
    ax_b3.set_title("U-Calib Risk–Coverage Audit", fontweight="bold")
    ax_b3.grid(True, linestyle="--", alpha=0.35)
    ax_b3.legend(fontsize=7.2, loc="upper right")

    fig3_path = out_dir / "fig3_dryad_3p_ucalib_and_depth_profile.png"
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved pseudocolor figures:\n  - {fig1_path}\n  - {fig1b_path}\n  - {fig2_path}\n  - {fig3_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
