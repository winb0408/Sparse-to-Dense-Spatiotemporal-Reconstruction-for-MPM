"""Generate publication-grade PSEUDOCOLOR qualitative & U-Calib figures for Phase 1 Dryad 3P (R1-04).

All fluorescence panels use ``inferno`` pseudocolor (NEVER grayscale), residual error maps
use ``turbo``, and calibrated uncertainty maps use ``plasma``.

R1-04 compliance:
- Inference window strictly aligned with evaluation (`window_d=32, overlap_d=8`).
- Eliminates odd-Z-only visual bias by showing paired adjacent EVEN + ODD Z slices at
  Shallow / Mid / Deep depths and reporting full-volume Missing PSNR/MAE in column headers.
- Uses Sato vessel-ridge + SNR scoring for ROI selection so Deep (`~750 um`) always targets
  real deep vasculature instead of empty noise background.
- Uses per-depth relative colorbars (`Low (p2) / Mid / High (p99.6)`) so different depth
  intensities never misalign with a single bottom-row colorbar.
- Fig 3 displays fixed flat random `UNet3D-L1` Risk-Coverage and FG-only Risk-Coverage vs
  intensity-trivial baseline `sqrt(max(mu, 0))`.

Usage:
    CUDA_VISIBLE_DEVICES=3 python3 -m spur_mpm.v2.scripts.plot_dryad_phase1_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import sato
import torch

from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.ensemble import aggregate_deep_ensemble


def _load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = build_v2_model(ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    # Keep weights in FP32; infer_tiled_axis0 controls autocast around model calls.
    m.float().eval()
    return m


def _pick_vessel_roi(img2d: np.ndarray, box: int = 96) -> tuple[int, int]:
    """Find a true vessel-rich crop using smoothed Sato tubular response + foreground contrast."""
    h, w = img2d.shape
    smooth = gaussian_filter(img2d.astype(np.float32), sigma=1.2)
    ridge = sato(smooth, sigmas=(1.5, 3.0, 5.0), black_ridges=False).astype(np.float32)
    bg = float(np.median(smooth))
    above_bg = np.maximum(smooth - bg, 0.0)

    best_score = -1.0
    best_yx = (h // 2 - box // 2, w // 2 - box // 2)
    for y0 in range(24, h - box - 24, 24):
        for x0 in range(24, w - box - 24, 24):
            r_patch = ridge[y0 : y0 + box, x0 : x0 + box]
            i_patch = above_bg[y0 : y0 + box, x0 : x0 + box]
            # Require coherent bright tubular structure (not single-pixel shot spikes!)
            score = float(np.percentile(r_patch, 97) * np.percentile(i_patch, 98))
            if score > best_score:
                best_score = score
                best_yx = (y0, x0)
    return best_yx


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 220,
            "savefig.dpi": 220,
            "savefig.facecolor": "white",
        }
    )


def _psnr_missing_slice(pred2d: np.ndarray, ref2d: np.ndarray, obs_mask2d: np.ndarray) -> float:
    miss = ~obs_mask2d
    if not miss.any():
        return float("nan")
    mse = float(np.mean((pred2d[miss] - ref2d[miss]) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def _psnr_missing_vol(pred3d: np.ndarray, ref3d: np.ndarray, obs_mask3d: np.ndarray) -> float:
    miss = ~obs_mask3d
    mse = float(np.mean((pred3d[miss] - ref3d[miss]) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_dryad_3p")
    p.add_argument("--results-json", type=Path, default=paths["reports"] / "phase1_dryad_3p_results.json")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/dryad_3pm_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/dryad_3pm_3fold.json")
    p.add_argument("--out-dir", type=Path, default=paths["figures"] / "phase1_dryad_3p")
    p.add_argument("--fold", type=int, default=0, help="Unseen test fold (0=M1, 1=M2, 2=M3)")
    p.add_argument("--window-z", type=int, default=32)
    p.add_argument("--overlap-z", type=int, default=8)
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

    _, norm_stats = load_struct_records([by_id[s] for s in fold["train"]], norm_stats=None)
    test_items, _ = load_struct_records([by_id[s] for s in fold["test"]], norm_stats=norm_stats)

    test_it = max(test_items, key=lambda x: x["image"].shape[0])
    vol = test_it["image"]
    vox = test_it["voxel_um"]
    sample_id = test_it["sample_id"]
    print(f"[plot-dryad] Visualizing {sample_id} {vol.shape} (window={args.window_z}/{args.overlap_z}, fold={args.fold})", flush=True)

    spec_stat = SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2)
    spec_stag = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)

    m_stat = generate_mask(vol.shape, spec_stat)
    y_stat = apply_mask(vol, m_stat)
    i0_stat = interpolate_sparse(y_stat, m_stat, axes="ZYX")

    m_stag = generate_mask(vol.shape, spec_stag)
    y_stag = apply_mask(vol, m_stag)
    i0_stag = interpolate_sparse(y_stag, m_stag, axes="ZYX")

    g_sig_stag = tuple(
        next(f["gauss_sigma"] for f in eval_data["arms"]["I0_gauss_staggered_yz"]["folds"] if f["fold"] == args.fold)
    )
    i0_gauss = gaussian_smooth_baseline(i0_stag, g_sig_stag)

    def _ckpt(arm: str, seed: int = 0) -> Path:
        d = args.runs_dir / f"{arm}__f{args.fold}__s{seed}"
        return d / "best.pt" if (d / "best.pt").exists() else d / "last.pt"

    m_unet_stat = _load_model(_ckpt("unet3d_l1_static"), device)
    p_unet_stat = infer_tiled_axis0(m_unet_stat, vol, spec_stat, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=vox)["mu"]
    del m_unet_stat; torch.cuda.empty_cache()

    m_unet_stag = _load_model(_ckpt("unet3d_l1_staggered"), device)
    p_unet_stag = infer_tiled_axis0(m_unet_stag, vol, spec_stag, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=vox)["mu"]
    del m_unet_stag; torch.cuda.empty_cache()

    m_ad_stat = _load_model(_ckpt("ad_recon_static_pg"), device)
    p_ad_stat = infer_tiled_axis0(m_ad_stat, vol, spec_stat, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=vox)["mu"]
    del m_ad_stat; torch.cuda.empty_cache()

    ens_means, ens_vars = [], []
    for s in (0, 1, 2):
        ms = _load_model(_ckpt("ad_recon_staggered_pg", s), device)
        rs = infer_tiled_axis0(ms, vol, spec_stag, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=vox)
        ens_means.append(rs["mu"])
        ens_vars.append(rs["var"])
        del ms; torch.cuda.empty_cache()
    agg = aggregate_deep_ensemble(ens_means, ens_vars)
    p_ad_stag = agg["mean"]
    var_ad_stag = agg["var_total"]

    ens_fold_meta = next(f for f in eval_data["arms"]["ad_recon_staggered_pg_ens3"]["folds"] if f["fold"] == args.fold)
    cal = ens_fold_meta["conformal_calib"]
    sigma_cal = np.sqrt(float(cal["tau"]) * np.maximum(var_ad_stag, 0.0) + float(cal["eps"]))

    # =========================================================================
    # FIG 1: Multi-Depth Paired Even+Odd XY Pseudocolor Comparison (R1-04)
    # =========================================================================
    dz = float(vox[0])
    # Pair adjacent EVEN (z_even) + ODD (z_even+1) slices at Shallow / Mid / Deep
    # so Static's 50%-obs even plane AND 0%-obs odd plane are BOTH shown transparently!
    def _best_deep_even(z_lo: int, z_hi: int) -> int:
        # Pick a deep even slice in [650, 780] um that actually contains deep vessels
        best_z, best_c = z_lo & ~1, -1.0
        for z in range(z_lo & ~1, min(z_hi, vol.shape[0] - 2), 2):
            sm = gaussian_filter(vol[z], sigma=1.5)
            c = float(np.percentile(sm, 99.5) - np.median(sm))
            if c > best_c:
                best_c, best_z = c, z
        return best_z

    z_pairs = [
        ("Shallow (~150 µm)", min(vol.shape[0] - 3, int(round(150.0 / dz)) & ~1)),
        ("Mid (~450 µm)", min(vol.shape[0] - 3, int(round(450.0 / dz)) & ~1)),
        ("Deep (~700 µm)", _best_deep_even(int(round(650.0 / dz)), int(round(770.0 / dz)))),
    ]

    cols = [
        ("Sparse Obs\n(Staggered 25%)", y_stag, m_stag, None),
        ("I0 Interp\n(Static 25%)", i0_stat, m_stat, _psnr_missing_vol(i0_stat, vol, m_stat)),
        ("I0 + opt Gauss\n(Denoise Null)", i0_gauss, m_stag, _psnr_missing_vol(i0_gauss, vol, m_stag)),
        ("UNet3D-L1\n(Static 25%)", p_unet_stat, m_stat, _psnr_missing_vol(p_unet_stat, vol, m_stat)),
        ("UNet3D-L1\n(Staggered 25%)", p_unet_stag, m_stag, _psnr_missing_vol(p_unet_stag, vol, m_stag)),
        ("AD-Recon + PG-DC\n(Staggered Ens3)", p_ad_stag, m_stag, _psnr_missing_vol(p_ad_stag, vol, m_stag)),
        ("Reference GT\n(Dense 3P)", vol, None, None),
    ]

    fig, axes = plt.subplots(
        len(z_pairs) * 3,
        len(cols),
        figsize=(17.8, 18.8),
        gridspec_kw={"height_ratios": [1.0, 0.78, 0.78] * len(z_pairs)},
    )
    plt.subplots_adjust(wspace=0.05, hspace=0.13, left=0.055, right=0.945, top=0.935, bottom=0.025)
    fig.suptitle(
        f"SPUR-MPM v2 Dryad 3P — Paired Adjacent Even/Odd Z-Slice Pseudocolor Comparison (Window 32/8, Unseen {sample_id})",
        fontsize=12.2,
        fontweight="bold",
        y=0.972,
    )

    for grp, (depth_lbl, z_even) in enumerate(z_pairs):
        z_odd = z_even + 1
        r_full, r_ev, r_od = grp * 3, grp * 3 + 1, grp * 3 + 2
        ref_ev = vol[z_even]
        ref_od = vol[z_odd]
        vmin = float(np.percentile(ref_ev, 2.0))
        vmax = float(np.percentile(ref_ev, 99.6))
        if vmax <= vmin + 1e-4:
            vmax = vmin + 0.5
        # Pick vessel-rich ROI using average of the adjacent pair
        y0, x0 = _pick_vessel_roi(0.5 * (ref_ev + ref_od), box=96)
        box = 96

        for ci, (cname, arr3d, mask3d, vol_psnr) in enumerate(cols):
            # Top row: Full XY (odd slice) with ROI box
            ax0 = axes[r_full, ci]
            ax0.imshow(arr3d[z_odd], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax0.add_patch(Rectangle((x0, y0), box, box, linewidth=1.2, edgecolor="#00f5d4", facecolor="none"))
            ax0.set_xticks([]); ax0.set_yticks([])
            if grp == 0:
                hdr = f"{cname}\n[Vol Miss: {vol_psnr:.2f} dB]" if vol_psnr is not None else cname
                ax0.set_title(hdr, fontweight="bold", pad=5, fontsize=8.6)
            if ci == 0:
                ax0.set_ylabel(f"{depth_lbl}\nFull XY (z={z_odd})", fontweight="bold")

            # Mid row: Zoomed EVEN Z-plane (Static 50% obs vs Staggered 25% obs)
            ax1 = axes[r_ev, ci]
            ax1.imshow(arr3d[z_even, y0 : y0 + box, x0 : x0 + box], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax1.set_xticks([]); ax1.set_yticks([])
            if ci == 0:
                ax1.set_ylabel(f"Even z={z_even}\n({z_even*dz:.0f} µm)", fontweight="bold")
            elif 1 <= ci <= 5 and mask3d is not None:
                ps_ev = _psnr_missing_slice(arr3d[z_even], ref_ev, mask3d[z_even])
                ax1.text(0.03, 0.95, f"Miss {ps_ev:.2f} dB", transform=ax1.transAxes, color="white", fontsize=7.3, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.16", facecolor="#1d3557", alpha=0.72, edgecolor="none"))

            # Bot row: Zoomed ODD Z-plane (Static 0% obs vs Staggered 25% obs)
            ax2 = axes[r_od, ci]
            ax2.imshow(arr3d[z_odd, y0 : y0 + box, x0 : x0 + box], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax2.set_xticks([]); ax2.set_yticks([])
            if ci == 0:
                ax2.set_ylabel(f"Odd z={z_odd}\n({z_odd*dz:.0f} µm)", fontweight="bold")
            elif 1 <= ci <= 5 and mask3d is not None:
                ps_od = _psnr_missing_slice(arr3d[z_odd], ref_od, mask3d[z_odd])
                ax2.text(0.03, 0.95, f"Miss {ps_od:.2f} dB", transform=ax2.transAxes, color="white", fontsize=7.3, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.16", facecolor="black", alpha=0.72, edgecolor="none"))

    # Per-depth normalized colorbar (fixes multi-row vmin/vmax mismatch per R1-04)
    sm_int = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="inferno")
    cbar_ax = fig.add_axes([0.954, 0.18, 0.011, 0.64])
    cb = fig.colorbar(sm_int, cax=cbar_ax, ticks=[0.0, 0.5, 1.0])
    cb.ax.set_yticklabels(["Low\n(p2)", "Mid", "High\n(p99.6)"], fontsize=8)
    cb.set_label("Per-Depth Normalized 3P Intensity (inferno)", fontsize=9)

    fig1_path = out_dir / "fig1_dryad_3p_xy_multidepth_comparison.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 1B: Paired Even + Odd Residual Error Maps (|Pred - Ref| in `turbo`)
    # =========================================================================
    err_cols = [
        ("I0 (Static)", np.abs(i0_stat - vol), m_stat),
        ("I0 + opt Gauss", np.abs(i0_gauss - vol), m_stag),
        ("UNet3D-L1 (Static)", np.abs(p_unet_stat - vol), m_stat),
        ("UNet3D-L1 (Staggered)", np.abs(p_unet_stag - vol), m_stag),
        ("AD-Recon (Static)", np.abs(p_ad_stat - vol), m_stat),
        ("AD-Recon (Staggered)", np.abs(p_ad_stag - vol), m_stag),
    ]
    z_err_rows = []
    for depth_lbl, z_ev in z_pairs:
        z_err_rows.append((f"{depth_lbl}\nEven z={z_ev}", z_ev))
        z_err_rows.append((f"{depth_lbl}\nOdd z={z_ev+1}", z_ev + 1))

    fig, axes = plt.subplots(len(z_err_rows), len(err_cols), figsize=(15.8, 14.2))
    plt.subplots_adjust(wspace=0.05, hspace=0.10, left=0.07, right=0.94, top=0.92, bottom=0.03)
    fig.suptitle(
        f"Paired Even & Odd Z-Slice Residual Error |Pred − Ref| (turbo, Window 32/8, Unseen {sample_id})",
        fontsize=12,
        fontweight="bold",
        y=0.968,
    )
    emax = 0.22
    last_im_err = None
    for ri, (rlbl, z_idx) in enumerate(z_err_rows):
        for ci, (ename, earr, mask3d) in enumerate(err_cols):
            ax = axes[ri, ci]
            e2d = earr[z_idx]
            last_im_err = ax.imshow(e2d, cmap="turbo", vmin=0.0, vmax=emax, interpolation="nearest")
            miss2d = ~mask3d[z_idx]
            mae_miss = float(e2d[miss2d].mean()) if miss2d.any() else float(e2d.mean())
            ax.text(
                0.03,
                0.95,
                f"Miss MAE={mae_miss:.4f}",
                transform=ax.transAxes,
                color="white",
                fontsize=7.2,
                fontweight="bold",
                va="top",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="black", alpha=0.70, edgecolor="none"),
            )
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                vol_mae = float(earr[~mask3d].mean())
                ax.set_title(f"{ename}\n[Vol Miss MAE={vol_mae:.4f}]", fontweight="bold", fontsize=8.4)
            if ci == 0:
                ax.set_ylabel(rlbl, fontweight="bold", fontsize=8.2)
    cbar_ax = fig.add_axes([0.950, 0.15, 0.012, 0.70])
    cb = fig.colorbar(last_im_err, cax=cbar_ax)
    cb.set_label("|Pred − Ref| (normalized intensity, turbo, fixed 0–0.22)", fontsize=9)
    fig1b_path = out_dir / "fig1b_dryad_3p_residual_error_maps.png"
    fig.savefig(fig1b_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Orthogonal Y-Z Cross-Section (Static vs Staggered-YZ Sampling Plane!)
    # =========================================================================
    x_scores = np.percentile(vol[20:140, 128:384, :], 99.0, axis=(0, 1))
    x_col = int(np.argmax(x_scores))
    z_sl = slice(20, 116)
    y_sl = slice(128, 384)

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
        f"Orthogonal Y–Z Sparse Scanning Plane: Static vs Staggered-YZ (x={x_col}, z=100–580 µm, Window 32/8, {sample_id})",
        fontsize=11.8,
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
    fig.legend(
        handles=[Patch(facecolor="#440154", label="0 = unobserved"), Patch(facecolor="#FDE725", label="1 = observed")],
        loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.50, 0.005), fontsize=8.5,
    )
    cbar_ax = fig.add_axes([0.955, 0.12, 0.012, 0.72])
    cb = fig.colorbar(im_yz, cax=cbar_ax)
    cb.set_label("3P Intensity (inferno)", fontsize=9)
    fig2_path = out_dir / "fig2_dryad_3p_yz_staggered_vs_static.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 3: U-Calib Pseudocolor Uncertainty Maps + Revised R1-02 Audit
    # =========================================================================
    z_mid = z_pairs[1][1] + 1
    pred_m = p_ad_stag[z_mid]
    ref_m = vol[z_mid]
    sig_m = sigma_cal[z_mid]
    err_m = np.abs(pred_m - ref_m)
    thr_80 = float(np.percentile(sig_m, 80.0))
    rej_overlay = np.where(sig_m >= thr_80, sig_m, np.nan)

    fig = plt.figure(figsize=(16.0, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1.0], hspace=0.36, wspace=0.24, left=0.05, right=0.97, top=0.89, bottom=0.08)
    fig.suptitle(
        f"SPUR-MPM v2 Dryad 3P — U-Calib Pseudocolor Audit (√(τ·var+ε), Window 32/8) & Revised R1-02 Gate 3 ({sample_id}, z={z_mid*dz:.0f} µm)",
        fontsize=11.6,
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
    ax1.set_title(f"Calibrated σ̃ (plasma, τ={float(cal['tau']):.2f})", fontweight="bold")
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
    ax3.set_title("Top-20% Uncertain Audit Mask\n(Global + FG-only audited below)", fontweight="bold")
    ax3.set_xticks([]); ax3.set_yticks([])

    # Bottom row
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    arm_labels = [
        ("I0\nStatic", "I0_static", "#6c757d"),
        ("I0\nStaggered", "I0_staggered_yz", "#8d99ae"),
        ("I0+Gauss\nStag", "I0_gauss_staggered_yz", "#adb5bd"),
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
    ax_b1.set_xticklabels([lbl for lbl, _, _ in arm_labels], fontsize=7.6)
    ax_b1.set_ylabel("Missing-Only PSNR (dB)")
    ax_b1.set_ylim(22.5, 29.2)
    ax_b1.set_title("3-Fold Unseen Test Mouse Comparison (Mean ± SD)", fontweight="bold")
    ax_b1.grid(axis="y", linestyle="--", alpha=0.35)
    for b_rect, v in zip(bars, vals):
        ax_b1.text(b_rect.get_x() + b_rect.get_width() / 2.0, 22.75, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=7.5, fontweight="bold")

    ax_b2 = fig.add_subplot(gs[1, 2])
    dp = eval_data["arms"]["ad_recon_staggered_pg_ens3"]["depth_profile"]
    d_labels = [r["depth_um"] for r in dp]
    d_x = np.arange(len(d_labels))
    ax_b2.plot(d_x, [r["ssim"] for r in dp], "-o", color="#d62828", lw=2, label="SSIM")
    ax_b2.plot(d_x, [r["hf_gc"] for r in dp], "-s", color="#7209b7", lw=2, label="HF-GC")
    ax_b2.plot(d_x, [r["dice"] for r in dp], "-^", color="#2a9d8f", lw=2, label="3D Dice")
    ax_b2.set_xticks(d_x); ax_b2.set_xticklabels([f"{l} µm" for l in d_labels], fontsize=7.8)
    ax_b2.set_ylim(0.20, 0.85)
    ax_b2.set_ylabel("Metric Value")
    ax_b2.set_title("Depth-Stratified Decay (3-Fold)", fontweight="bold")
    ax_b2.grid(True, linestyle="--", alpha=0.35)
    ax_b2.legend(fontsize=7.5, loc="lower left")

    ax_b3 = fig.add_subplot(gs[1, 3])
    u_unet = eval_data["arms"]["unet3d_l1_staggered"]["uncertainty_missing_3fold"]
    u_ens = eval_data["arms"]["ad_recon_staggered_pg_ens3"]["uncertainty_missing_3fold"]
    covs = [100, 95, 90, 85, 80]
    if "fg_risk_at_100" in u_ens:
        # Revised R1-02 FG-only Risk-Coverage vs flat random & intensity-trivial baseline
        fg_risks = [u_ens.get(f"fg_risk_at_{int(c)}", float("nan")) * 1e3 for c in covs]
        ax_b3.plot(covs, [u_ens["fg_risk_at_100"] * 1e3] * len(covs), "--o", color="#457b9d", lw=1.8, label=f"FG Random (AURC={u_ens['fg_risk_at_100']*1e3:.2f})")
        ax_b3.plot(covs, fg_risks, "-s", color="#d62828", lw=2.2, label=f"FG AD-Ens3 (AURC={u_ens['fg_aurc']*1e3:.2f})")
        ax_b3.plot([100, 80], [u_ens["fg_risk_at_100"] * 1e3, u_ens["fg_trivial_risk_at_80"] * 1e3], ":^", color="#2a9d8f", lw=1.8, label=f"FG √μ Trivial (AURC={u_ens['fg_trivial_aurc']*1e3:.2f})")
        ax_b3.set_title(f"FG-only Risk–Coverage (Patch ρ={u_ens['patch_spearman_rho']:.2f})", fontweight="bold")
    else:
        ax_b3.plot(covs, [u_unet["risk_at_100"] * 1e3] * len(covs), "--o", color="#457b9d", lw=2, label=f"UNet-L1 Flat (AURC={u_unet['aurc']*1e3:.2f})")
        ax_b3.plot(covs, [u_ens.get(f"risk_at_{int(c)}", float("nan")) * 1e3 for c in covs], "-s", color="#d62828", lw=2, label=f"AD-Recon Ens3 (AURC={u_ens['aurc']*1e3:.2f})")
        ax_b3.set_title("U-Calib Risk–Coverage Audit", fontweight="bold")
    ax_b3.invert_xaxis()
    ax_b3.set_xlabel("Coverage Retained (%)")
    ax_b3.set_ylabel("Selective MSE (×10⁻³)")
    ax_b3.grid(True, linestyle="--", alpha=0.35)
    ax_b3.legend(fontsize=6.8, loc="upper right")

    fig3_path = out_dir / "fig3_dryad_3p_ucalib_and_depth_profile.png"
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved Dryad 3P R1-04 pseudocolor figures:\n  - {fig1_path}\n  - {fig1b_path}\n  - {fig2_path}\n  - {fig3_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
