"""Generate publication-grade PSEUDOCOLOR qualitative, topology & U-Calib figures for MiniVess (R1-01/03/04).

All fluorescence panels use ``inferno`` pseudocolor (NEVER grayscale), residual error maps
use ``turbo``, calibrated uncertainty maps use ``plasma``, and frozen 3D segmentation
overlays highlight TP (emerald), Missed Capillaries FN (magenta), and False Bridges FP (cyan).

R1-01 / R1-03 / R1-04 compliance:
- Inference window strictly aligned with evaluation (`window_d=16, overlap_d=4`).
- Uses per-fold frozen `EvalVesselSeg3D` (zero test leakage) instead of `segment_reference_anchored`.
- Fig 1 shows paired adjacent EVEN + ODD Z slices + full-volume Missing PSNR in column headers +
  per-volume normalized colorbar (`Low (p1.5) / Mid / High (p99.6)`).
- Fig 2 includes `I0_staggered_yz`, `Oracle_Dense_Ref` upper-bound line, and ±SD error bars on all 3 panels.
- Fig 3 fixes `sqrt(tau * var + eps)`, and audits FG-only Risk-Coverage vs Flat Random &
  Intensity-Trivial baseline `sqrt(max(mu, 0))`, Global/FG/BG PICP@90%, and 8x8 Patch Spearman rho.

Usage:
    CUDA_VISIBLE_DEVICES=3 python3 -m spur_mpm.v2.scripts.plot_minivess_phase1_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import spearmanr
import torch

from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.models.vessel_seg3d import build_vessel_seg_model, infer_seg_tiled_axis0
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


def _load_frozen_eval_seg(seg_ckpt: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(seg_ckpt, map_location=device, weights_only=False)
    m = build_vessel_seg_model(str(ck["arch"]), base_ch=int(ck.get("base_ch", 24)), return_prob=False).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _pick_capillary_roi(gt_mask_2d: np.ndarray, img_2d: np.ndarray, box: int = 112) -> tuple[int, int]:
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
    rgb = np.full(pred_m.shape + (3,), [0.06, 0.06, 0.14], dtype=np.float32)
    tp = pred_m & gt_m
    fn = (~pred_m) & gt_m
    fp = pred_m & (~gt_m)
    rgb[tp] = [0.18, 0.85, 0.45]   # Emerald: true vessel (TP)
    rgb[fn] = [0.98, 0.18, 0.55]   # Magenta: missed capillary (FN)
    rgb[fp] = [0.10, 0.80, 0.98]   # Cyan: false bridge (FP)
    return rgb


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
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_minivess")
    p.add_argument("--seg-eval-dir", type=Path, default=paths["runs"] / "phase1_minivess/frozen_eval_seg")
    p.add_argument("--results-json", type=Path, default=paths["reports"] / "phase1_minivess_results.json")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    p.add_argument("--out-dir", type=Path, default=paths["figures"] / "phase1_minivess")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--window-z", type=int, default=16)
    p.add_argument("--overlap-z", type=int, default=4)
    p.add_argument("--ad-arm", type=str, default=None, help="Primary AD-Recon arm for fig1 & fig3.")
    p.add_argument("--only-fig3", action="store_true")
    args = p.parse_args(argv)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.2,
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
    arms_all = eval_data["arms"]
    arms = {k: v for k, v in arms_all.items() if len(v.get("folds", [])) == 5}
    by_id = {str(r["sample_id"]): r for r in records}
    fold = {int(f["fold"]): f for f in split["folds"]}[args.fold]

    # Pick primary AD-Recon arm automatically from COMPLETE 5-fold arms if not explicitly provided
    if args.ad_arm is not None:
        primary_ad = args.ad_arm
    else:
        for cand_arm in (
            "ad_recon_staggered_frozen_seg_topo_ens3",
            "ad_recon_staggered_notopo_ens3",
            "ad_recon_staggered_frozen_seg_topo",
            "ad_recon_staggered_notopo",
            "ad_recon_staggered_topo",
        ):
            if cand_arm in arms:
                primary_ad = cand_arm
                break
        else:
            primary_ad = "ad_recon_staggered_topo"

    _, norm_stats = load_struct_records([by_id[s] for s in fold["train"]], norm_stats=None)
    test_items, _ = load_struct_records([by_id[s] for s in fold["test"]], norm_stats=norm_stats)

    cand = sorted([it for it in test_items if it["image"].shape[0] >= 30], key=lambda it: float(it["gt_mask"].mean()), reverse=True)
    chosen = cand[:2] if len(cand) >= 2 else test_items[:2]

    spec_stat = SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2)
    spec_stag = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    g_sig = tuple(
        next(f["gauss_sigma"] for f in arms["I0_gauss_staggered_yz"]["folds"] if f["fold"] == args.fold)
    )

    def _ckpt(arm: str, seed: int = 0) -> Path:
        d = args.runs_dir / f"{arm}__f{args.fold}__s{seed}"
        return d / "best.pt" if (d / "best.pt").exists() else d / "last.pt"

    def _infer_arm_on_chosen(arm_key: str, spec: SamplingSpecV2) -> list[dict[str, np.ndarray]]:
        if arm_key.endswith("_ens3"):
            base = arm_key[: -len("_ens3")]
            ckpts = [_ckpt(base, s) for s in (0, 1, 2) if _ckpt(base, s).exists()]
            per_m = [[] for _ in chosen]
            per_v = [[] for _ in chosen]
            masks = [None] * len(chosen)
            for ck in ckpts:
                m = _load_model(ck, device)
                for idx_i, it in enumerate(chosen):
                    r = infer_tiled_axis0(m, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
                    per_m[idx_i].append(r["mu"])
                    per_v[idx_i].append(r["var"])
                    masks[idx_i] = r["mask"]
                del m; torch.cuda.empty_cache()
            out = []
            for idx_i in range(len(chosen)):
                agg = aggregate_deep_ensemble(per_m[idx_i], per_v[idx_i])
                out.append({"mu": agg["mean"], "var": agg["var_total"], "mask": masks[idx_i]})
            return out
        m = _load_model(_ckpt(arm_key, 0), device)
        res = [
            infer_tiled_axis0(m, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
            for it in chosen
        ]
        del m; torch.cuda.empty_cache()
        return res

    arm_preds: dict[str, list[dict[str, np.ndarray]]] = {}
    arm_preds[primary_ad] = _infer_arm_on_chosen(primary_ad, spec_stag)
    if not args.only_fig3:
        arm_preds["unet3d_l1_static"] = _infer_arm_on_chosen("unet3d_l1_static", spec_stat)
        arm_preds["unet3d_l1_staggered"] = _infer_arm_on_chosen("unet3d_l1_staggered", spec_stag)

    saved_paths: list[Path] = []
    if not args.only_fig3:
        seg_m = _load_frozen_eval_seg(args.seg_eval_dir / f"fold_{args.fold}/best.pt", device)

        # =========================================================================
        # FIG 1: Paired Adjacent Even+Odd XY Pseudocolor + Frozen EvalSeg TP/FN/FP
        # =========================================================================
        # Visualize mv68 (fine capillary network, chosen[1]) + mv60 (chosen[0]):
        # For each volume: Row 0 = Full XY (odd), Row 1 = Zoomed EVEN z-1,
        # Row 2 = Zoomed ODD z, Row 3 = Frozen 3D Seg TP/FN/FP on zoomed ODD z!
        n_v = len(chosen)
        fig, axes = plt.subplots(
            n_v * 4,
            7,
            figsize=(18.2, 9.6 * n_v),
            gridspec_kw={"height_ratios": [1.0, 0.78, 0.78, 0.80] * n_v},
        )
        plt.subplots_adjust(wspace=0.05, hspace=0.14, left=0.055, right=0.945, top=0.935, bottom=0.025)
        fig.suptitle(
            f"SPUR-MPM v2 MiniVess — Paired Even/Odd Pseudocolor & Frozen 3D Seg Audit (Window 16/4, Fold {args.fold}, AD={primary_ad})",
            fontsize=12.0,
            fontweight="bold",
            y=0.968,
        )

        ad_short = primary_ad.replace("ad_recon_staggered_", "AD-Recon\n(") + ")"
        for vi, it in enumerate(chosen):
            vol = it["image"]
            gm = it["gt_mask"]
            sid = it["sample_id"]
            z_fg = gm.mean(axis=(1, 2))
            even_idx = np.arange(2, vol.shape[0] - 2, 2)
            z_even = int(even_idx[int(np.argmax(z_fg[even_idx]))]) if even_idx.size else max(0, (vol.shape[0] // 2) & ~1)
            z_odd = min(vol.shape[0] - 1, z_even + 1)

            m_stat = generate_mask(vol.shape, spec_stat)
            i0_stat = interpolate_sparse(apply_mask(vol, m_stat), m_stat, axes="ZYX")
            m_stag = generate_mask(vol.shape, spec_stag)
            y_stag = apply_mask(vol, m_stag)
            i0_stag = interpolate_sparse(y_stag, m_stag, axes="ZYX")
            i0_gauss = gaussian_smooth_baseline(i0_stag, g_sig)

            p_u_stat = arm_preds["unet3d_l1_static"][vi]["mu"]
            p_u_stag = arm_preds["unet3d_l1_staggered"][vi]["mu"]
            p_a_stag = arm_preds[primary_ad][vi]["mu"]

            ref_ev, ref_od = vol[z_even], vol[z_odd]
            gm_od = gm[z_odd]
            vmin, vmax = float(np.percentile(ref_od, 1.5)), float(np.percentile(ref_od, 99.6))
            if vmax <= vmin + 1e-4:
                vmax = vmin + 0.5
            y0, x0 = _pick_capillary_roi(gm_od, ref_od, box=112)
            box = 112

            cols = [
                ("Sparse Obs\n(Staggered 25%)", y_stag, None, None),
                ("I0 Interp\n(Static 25%)", i0_stat, m_stat, _psnr_missing_vol(i0_stat, vol, m_stat)),
                ("I0 + opt Gauss\n(Denoise Null)", i0_gauss, m_stag, _psnr_missing_vol(i0_gauss, vol, m_stag)),
                ("UNet3D-L1\n(Static 25%)", p_u_stat, m_stat, _psnr_missing_vol(p_u_stat, vol, m_stat)),
                ("UNet3D-L1\n(Staggered 25%)", p_u_stag, m_stag, _psnr_missing_vol(p_u_stag, vol, m_stag)),
                (ad_short, p_a_stag, m_stag, _psnr_missing_vol(p_a_stag, vol, m_stag)),
                ("Oracle Dense Ref\n(100% + Frozen Seg)", vol, None, None),
            ]

            # Precompute frozen 3D seg masks for cols 1..6
            seg_masks = {}
            for ci in range(1, 7):
                pm3d, _ = infer_seg_tiled_axis0(seg_m, cols[ci][1], device, window_d=8, overlap_d=2)
                seg_masks[ci] = pm3d

            r0, r1, r2, r3 = vi * 4, vi * 4 + 1, vi * 4 + 2, vi * 4 + 3
            for ci, (cname, arr3d, mask3d, vol_psnr) in enumerate(cols):
                ax0 = axes[r0, ci]
                ax0.imshow(arr3d[z_odd], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                ax0.add_patch(Rectangle((x0, y0), box, box, linewidth=1.2, edgecolor="#00f5d4", facecolor="none"))
                ax0.set_xticks([]); ax0.set_yticks([])
                if vi == 0:
                    hdr = f"{cname}\n[{sid} Vol: {vol_psnr:.2f} dB]" if vol_psnr is not None else cname
                    ax0.set_title(hdr, fontweight="bold", pad=5, fontsize=8.4)
                if ci == 0:
                    ax0.set_ylabel(f"{sid}\nFull XY (z={z_odd})", fontweight="bold")

                ax1 = axes[r1, ci]
                ax1.imshow(arr3d[z_even, y0 : y0 + box, x0 : x0 + box], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                ax1.set_xticks([]); ax1.set_yticks([])
                if ci == 0:
                    ax1.set_ylabel(f"Even ROI\n(z={z_even})", fontweight="bold")
                elif 1 <= ci <= 5 and mask3d is not None:
                    ps_ev = _psnr_missing_slice(arr3d[z_even], ref_ev, mask3d[z_even])
                    ax1.text(0.03, 0.95, f"Miss {ps_ev:.2f} dB", transform=ax1.transAxes, color="white", fontsize=7.2, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.16", facecolor="#1d3557", alpha=0.72, edgecolor="none"))

                ax2 = axes[r2, ci]
                ax2.imshow(arr3d[z_odd, y0 : y0 + box, x0 : x0 + box], cmap="inferno", vmin=vmin, vmax=vmax, interpolation="nearest")
                ax2.set_xticks([]); ax2.set_yticks([])
                if ci == 0:
                    ax2.set_ylabel(f"Odd ROI\n(z={z_odd})", fontweight="bold")
                elif 1 <= ci <= 5 and mask3d is not None:
                    ps_od = _psnr_missing_slice(arr3d[z_odd], ref_od, mask3d[z_odd])
                    ax2.text(0.03, 0.95, f"Miss {ps_od:.2f} dB", transform=ax2.transAxes, color="white", fontsize=7.2, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.16", facecolor="black", alpha=0.72, edgecolor="none"))

                ax3 = axes[r3, ci]
                if ci == 0:
                    ax3.imshow(gm_od[y0 : y0 + box, x0 : x0 + box], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
                    ax3.set_ylabel("Frozen 3D Seg\nTP/FN/FP", fontweight="bold")
                    ax3.set_xlabel("Expert Manual GT", fontsize=7.4)
                else:
                    pm_crop = seg_masks[ci][z_odd, y0 : y0 + box, x0 : x0 + box]
                    gm_crop = gm_od[y0 : y0 + box, x0 : x0 + box]
                    ax3.imshow(_make_tpfpfn_rgb(pm_crop, gm_crop), interpolation="nearest")
                    inter = float((pm_crop & gm_crop).sum())
                    dice_c = 2.0 * inter / max(float(pm_crop.sum() + gm_crop.sum()), 1.0)
                    ax3.text(0.03, 0.95, f"Dice={dice_c:.3f}", transform=ax3.transAxes, color="white", fontsize=7.3, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.16", facecolor="black", alpha=0.72, edgecolor="none"))
                    if ci == 6:
                        ax3.set_xlabel("Green=TP | Pink=FN | Cyan=FP", fontsize=7.0)
                ax3.set_xticks([]); ax3.set_yticks([])

        del seg_m; torch.cuda.empty_cache()

        sm_int = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="inferno")
        cbar_ax = fig.add_axes([0.954, 0.16, 0.011, 0.68])
        cb = fig.colorbar(sm_int, cax=cbar_ax, ticks=[0.0, 0.5, 1.0])
        cb.ax.set_yticklabels(["Low\n(p1.5)", "Mid", "High\n(p99.6)"], fontsize=8)
        cb.set_label("Per-Volume Normalized 2P Intensity (inferno)", fontsize=9)
        fig1_p = out_dir / "fig1_minivess_xy_pseudocolor_and_gt_topology.png"
        fig.savefig(fig1_p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(fig1_p)

        # =========================================================================
        # FIG 2: 5-Fold (70 Unseen Volumes) Gate 1 Summary (with I0_staggered_yz, Oracle line & SD bars!)
        # =========================================================================
        arm_specs = [
            ("I0\nStatic", "I0_static", "#6c757d"),
            ("I0\nStaggered", "I0_staggered_yz", "#8d99ae"),
            ("I0+Gauss\nStag", "I0_gauss_staggered_yz", "#adb5bd"),
            ("UNet-L1\nStatic", "unet3d_l1_static", "#457b9d"),
            ("UNet-L1\nStaggered", "unet3d_l1_staggered", "#e76f51"),
            ("AD-Recon\nStatic", "ad_recon_static_topo", "#2a9d8f"),
            ("AD-Recon\nStag(0.25)", "ad_recon_staggered_topo", "#bc4749"),
            ("AD-Recon\nNoTopo", "ad_recon_staggered_notopo", "#3a86ff"),
            ("AD-Recon\nFrozenSeg", "ad_recon_staggered_frozen_seg_topo", "#d62828"),
            ("AD-Recon\nEns3", primary_ad if primary_ad.endswith("_ens3") else "__skip__", "#7209b7"),
        ]
        arm_specs = [a for a in arm_specs if a[1] in arms]

        fig, axes = plt.subplots(1, 3, figsize=(19.2 if len(arm_specs) > 7 else 17.2, 5.4))
        plt.subplots_adjust(wspace=0.22, left=0.045, right=0.98, top=0.83, bottom=0.21)
        fig.suptitle(
            "SPUR-MPM v2 Phase 1 MiniVess (70 Unseen Volumes, 5-Fold Frozen EvalVesselSeg3D) — Gate 1 Summary (Mean ± SD)",
            fontsize=11.8,
            fontweight="bold",
            y=0.96,
        )

        xs = np.arange(len(arm_specs))
        labels = [a[0] for a in arm_specs]
        colors = [a[2] for a in arm_specs]
        xt_fs = 6.7 if len(arm_specs) > 7 else 7.4
        xt_rot = 18 if len(arm_specs) > 7 else 0
        xt_ha = "right" if xt_rot else "center"

        # Panel A: Missing PSNR
        v_psnr = [arms[k]["summary_5fold"]["psnr_missing"] for _, k, _ in arm_specs]
        e_psnr = [arms[k]["summary_5fold"]["psnr_missing_std"] for _, k, _ in arm_specs]
        axes[0].bar(xs, v_psnr, yerr=e_psnr, capsize=2.6, color=colors, edgecolor="black", linewidth=0.6)
        axes[0].set_xticks(xs); axes[0].set_xticklabels(labels, fontsize=xt_fs, rotation=xt_rot, ha=xt_ha)
        axes[0].set_ylabel("Missing-Only PSNR (dB)")
        axes[0].set_title("A. Reconstruction Fidelity (PSNR)", fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)
        lo_y = max(0.0, min(v_psnr) - 2.0)
        axes[0].set_ylim(lo_y, max(v_psnr) + 2.0)
        for x, v in zip(xs, v_psnr):
            axes[0].text(x, lo_y + 0.18, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=6.5, fontweight="bold")

        oracle_s = arms.get("Oracle_Dense_Ref", {}).get("summary_5fold")

        # Panel B: 3D Dice & 3D clDice with ±SD error bars + Oracle Dense upper bound
        w = 0.36
        v_dice = [arms[k]["summary_5fold"]["dice"] for _, k, _ in arm_specs]
        e_dice = [arms[k]["summary_5fold"]["dice_std"] for _, k, _ in arm_specs]
        v_cl = [arms[k]["summary_5fold"]["cldice"] for _, k, _ in arm_specs]
        e_cl = [arms[k]["summary_5fold"]["cldice_std"] for _, k, _ in arm_specs]
        axes[1].bar(xs - w / 2, v_dice, yerr=e_dice, capsize=2.0, width=w, color="#264653", label="3D Dice", edgecolor="black", linewidth=0.5)
        axes[1].bar(xs + w / 2, v_cl, yerr=e_cl, capsize=2.0, width=w, color="#e76f51", label="3D clDice", edgecolor="black", linewidth=0.5)
        if oracle_s:
            axes[1].axhline(oracle_s["dice"], color="#264653", linestyle="--", lw=1.2, label=f"Oracle Dice ({oracle_s['dice']:.3f})")
            axes[1].axhline(oracle_s["cldice"], color="#e76f51", linestyle=":", lw=1.4, label=f"Oracle clDice ({oracle_s['cldice']:.3f})")
        axes[1].set_xticks(xs); axes[1].set_xticklabels(labels, fontsize=xt_fs, rotation=xt_rot, ha=xt_ha)
        axes[1].set_ylabel("Score")
        axes[1].set_ylim(0.0, 1.08)
        axes[1].set_title("B. Frozen-Seg 3D Vessel Topology", fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1].legend(fontsize=7.0, loc="lower right")

        # Panel C: Skeleton Precision vs Recall with ±SD error bars + Oracle upper bound
        v_sp = [arms[k]["summary_5fold"]["skel_precision"] for _, k, _ in arm_specs]
        e_sp = [arms[k]["summary_5fold"]["skel_precision_std"] for _, k, _ in arm_specs]
        v_sr = [arms[k]["summary_5fold"]["skel_recall"] for _, k, _ in arm_specs]
        e_sr = [arms[k]["summary_5fold"]["skel_recall_std"] for _, k, _ in arm_specs]
        axes[2].bar(xs - w / 2, v_sp, yerr=e_sp, capsize=2.0, width=w, color="#2a9d8f", label="Skeleton Precision", edgecolor="black", linewidth=0.5)
        axes[2].bar(xs + w / 2, v_sr, yerr=e_sr, capsize=2.0, width=w, color="#d62828", label="Skeleton Recall", edgecolor="black", linewidth=0.5)
        if oracle_s:
            axes[2].axhline(oracle_s["skel_precision"], color="#2a9d8f", linestyle="--", lw=1.2, label=f"Oracle Prec ({oracle_s['skel_precision']:.3f})")
            axes[2].axhline(oracle_s["skel_recall"], color="#d62828", linestyle=":", lw=1.4, label=f"Oracle Rec ({oracle_s['skel_recall']:.3f})")
        axes[2].set_xticks(xs); axes[2].set_xticklabels(labels, fontsize=xt_fs, rotation=xt_rot, ha=xt_ha)
        axes[2].set_ylabel("Score")
        axes[2].set_ylim(0.0, 1.08)
        axes[2].set_title("C. Skeleton Precision & Recall (Parallel)", fontweight="bold")
        axes[2].grid(axis="y", linestyle="--", alpha=0.35)
        axes[2].legend(fontsize=7.0, loc="lower right")

        fig2_p = out_dir / "fig2_minivess_gate1_summary.png"
        fig.savefig(fig2_p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(fig2_p)

    # =========================================================================
    # FIG 3: MiniVess U-Calib Pseudocolor Audit (R1-02 + R1-03 sqrt(tau*var+eps))
    # =========================================================================
    ad_fold_meta = next(f for f in arms[primary_ad]["folds"] if f["fold"] == args.fold)
    cal = ad_fold_meta["conformal_calib"]
    tau = float(cal["tau"])
    eps = float(cal.get("eps", 1e-6))

    vi_u = 1 if len(chosen) > 1 else 0
    it_u = chosen[vi_u]
    vol_u = it_u["image"]
    gm_u = it_u["gt_mask"]
    sid_u = it_u["sample_id"]
    z_fg = gm_u.mean(axis=(1, 2))
    odd_idx = np.arange(1, vol_u.shape[0] - 1, 2)
    z_u = int(odd_idx[int(np.argmax(z_fg[odd_idx]))]) if odd_idx.size else vol_u.shape[0] // 2

    out_ad = arm_preds[primary_ad][vi_u]
    pred_u = out_ad["mu"][z_u]
    var_u = out_ad["var"][z_u]
    # R1-03 fix: sqrt(tau * var + eps), NOT tau * sqrt(var)!
    sig_u = np.sqrt(tau * np.maximum(var_u, 0.0) + eps)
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

    fig = plt.figure(figsize=(16.2, 11.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 0.95, 0.98], hspace=0.31, wspace=0.24, left=0.05, right=0.97, top=0.92, bottom=0.06)
    fig.suptitle(
        f"SPUR-MPM v2 MiniVess — U-Calib Audit ({primary_ad}, √(τ·var+ε), Window 16/4, {sid_u} z={z_u}) & R1-02 Revised Gate 3",
        fontsize=12.0,
        fontweight="bold",
        y=0.972,
    )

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
    ax01.set_title(f"Calibrated σ̃=√(τ·var+ε) (τ={tau:.2f})", fontweight="bold")
    ax01.set_xticks([]); ax01.set_yticks([])
    plt.colorbar(im01, ax=ax01, fraction=0.046, pad=0.03)

    ax02 = fig.add_subplot(gs[0, 2])
    im02 = ax02.imshow(err_u, cmap="turbo", vmin=0.0, vmax=e_hi, interpolation="nearest")
    ax02.add_patch(Rectangle((x0, y0), box, box, linewidth=1.3, edgecolor="white", facecolor="none"))
    ax02.set_title(f"True |Pred − Ref| (turbo)\nMissing Pixel ρ={rho_slice:.3f}", fontweight="bold")
    ax02.set_xticks([]); ax02.set_yticks([])
    plt.colorbar(im02, ax=ax02, fraction=0.046, pad=0.03)

    ax03 = fig.add_subplot(gs[0, 3])
    ax03.imshow(pred_u, cmap="inferno", vmin=vmin_u, vmax=vmax_u, interpolation="nearest")
    ax03.imshow(rej_overlay, cmap="cool", alpha=0.62, interpolation="nearest")
    ax03.add_patch(Rectangle((x0, y0), box, box, linewidth=1.3, edgecolor="#00f5d4", facecolor="none"))
    ax03.set_title("Top-20% Uncertain Audit Mask\n(FG-only audited separately below)", fontweight="bold")
    ax03.set_xticks([]); ax03.set_yticks([])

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

    # Row 2: Revised R1-02 Gate 3 Quantitative Audit (FG-only vs Random & Trivial √μ, Stratified PICP, Patch ρ)
    u_ad = arms[primary_ad]["uncertainty_missing_5fold"]
    u_unet = arms["unet3d_l1_staggered"]["uncertainty_missing_5fold"]

    # Panel A: FG-only Risk-Coverage (defeats foreground-discard illusion!)
    ax20 = fig.add_subplot(gs[2, 0:2])
    covs = np.array([100, 95, 90, 85, 80])
    fg_ad = np.array([u_ad.get(f"fg_risk_at_{int(c)}", np.nan) for c in covs]) * 1e3
    fg_ad_sd = np.array([u_ad.get(f"fg_risk_at_{int(c)}_std", np.nan) for c in covs]) * 1e3
    fg_rand = np.array([u_ad["fg_risk_at_100"]] * len(covs)) * 1e3
    fg_unet = np.array([u_unet["fg_risk_at_100"]] * len(covs)) * 1e3

    ax20.plot(covs, fg_unet, "--o", color="#457b9d", lw=1.9, label=f"UNet3D-L1 FG Flat (AURC={u_unet['fg_aurc']*1e3:.2f}×10⁻³)")
    ax20.plot(covs, fg_rand, ":^", color="#6c757d", lw=1.8, label=f"AD-Recon FG Random (AURC={u_ad['fg_risk_at_100']*1e3:.2f}×10⁻³)")
    ax20.plot([100, 80], [u_ad["fg_risk_at_100"] * 1e3, u_ad["fg_trivial_risk_at_80"] * 1e3], "-.D", color="#2a9d8f", lw=1.9, label=f"FG Trivial √max(μ̂,0) (AURC={u_ad['fg_trivial_aurc']*1e3:.2f}×10⁻³)")
    ax20.plot(covs, fg_ad, "-s", color="#d62828", lw=2.3, label=f"FG {primary_ad} (AURC={u_ad['fg_aurc']*1e3:.2f}×10⁻³, vs √μ: {u_ad['fg_aurc_vs_trivial_pct']:+.1f}%)")
    ax20.fill_between(covs, np.maximum(fg_ad - fg_ad_sd, 0.0), fg_ad + fg_ad_sd, color="#d62828", alpha=0.14)
    ax20.invert_xaxis()
    ax20.set_xticks(covs)
    ax20.set_xlabel("Foreground Vessel Voxel Coverage Retained (%)")
    ax20.set_ylabel("FG-only Selective MSE (×10⁻³)")
    ax20.set_title("5-Fold FG-Only Vessel Risk–Coverage (R1-02 Audit, Mean ± SD)", fontweight="bold")
    ax20.grid(True, linestyle="--", alpha=0.35)
    ax20.legend(fontsize=7.1, loc="upper right")

    # Panel B: Global / FG-only / BG-only Stratified PICP@90%
    ax21 = fig.add_subplot(gs[2, 2])
    fold_list = sorted(arms[primary_ad]["folds"], key=lambda x: int(x["fold"]))
    if len(fold_list) != 5:
        raise ValueError(f"Primary arm {primary_ad} must have 5 completed folds for fig3, got {len(fold_list)}")
    folds_x = np.arange(len(fold_list))
    p_glob = [f["uncertainty_missing"]["picp"] for f in fold_list]
    p_fg = [f["uncertainty_missing"]["fg_picp"] for f in fold_list]
    p_bg = [f["uncertainty_missing"]["bg_picp"] for f in fold_list]
    ax21.axhspan(0.87, 0.93, color="#2a9d8f", alpha=0.18, label="Target [0.87, 0.93]")
    ax21.axhline(0.90, color="#2a9d8f", linestyle="--", lw=1.1)
    w_b = 0.26
    ax21.bar(folds_x - w_b, p_glob, width=w_b, color="#d62828", edgecolor="black", lw=0.45, label=f"Global ({u_ad['picp']:.3f})")
    ax21.bar(folds_x, p_fg, width=w_b, color="#e76f51", edgecolor="black", lw=0.45, label=f"FG-only ({u_ad['fg_picp']:.3f})")
    ax21.bar(folds_x + w_b, p_bg, width=w_b, color="#264653", edgecolor="black", lw=0.45, label=f"BG-only ({u_ad['bg_picp']:.3f})")
    ax21.set_xticks(folds_x); ax21.set_xticklabels([f"F{i}" for i in range(5)])
    ax21.set_ylim(0.50, 1.05)
    ax21.set_ylabel("PICP @ 90%")
    ax21.set_title("Stratified PICP@90% (Global / FG / BG)", fontweight="bold")
    ax21.grid(axis="y", linestyle="--", alpha=0.35)
    ax21.legend(fontsize=6.8, loc="lower left")

    # Panel C: Per-Fold Pixel ρ, 8x8 Patch ρ_patch, and ECE
    ax22 = fig.add_subplot(gs[2, 3])
    r_px = [f["uncertainty_missing"]["spearman_rho"] for f in fold_list]
    r_pt = [f["uncertainty_missing"]["patch_spearman_rho"] for f in fold_list]
    e_ad = [f["uncertainty_missing"]["ece"] for f in fold_list]
    ax22.axhline(0.70, color="#7209b7", linestyle=":", lw=1.3, label="R1-02 ρ_patch=0.70 target")
    ax22.bar(folds_x - w_b, r_px, width=w_b, color="#f4a261", edgecolor="black", lw=0.45, label=f"Pixel ρ ({u_ad['spearman_rho']:.3f})")
    ax22.bar(folds_x, r_pt, width=w_b, color="#d62828", edgecolor="black", lw=0.45, label=f"8×8 Patch ρ ({u_ad['patch_spearman_rho']:.3f})")
    ax22.bar(folds_x + w_b, e_ad, width=w_b, color="#264653", edgecolor="black", lw=0.45, label=f"ECE ({u_ad['ece']:.3f})")
    ax22.set_xticks(folds_x); ax22.set_xticklabels([f"F{i}" for i in range(5)])
    ax22.set_ylim(0.0, 0.95)
    ax22.set_ylabel("Score")
    ax22.set_title(f"Pixel vs 8×8 Patch ρ & ECE\n(τ={u_ad['tau']:.2f}±{u_ad['tau_std']:.2f})", fontweight="bold")
    ax22.grid(axis="y", linestyle="--", alpha=0.35)
    ax22.legend(fontsize=6.7, loc="upper right")

    fig3_p = out_dir / "fig3_minivess_ucalib_pseudocolor_and_audit.png"
    fig.savefig(fig3_p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(fig3_p)

    print("Saved MiniVess R1-04 pseudocolor figures:\n" + "\n".join(f"  - {p}" for p in saved_paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
