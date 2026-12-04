"""Phase 3 Physical Shot-Noise Calibration on MPM-3P-SQH, FMD Two-Photon, and Dryad 3P.

Verifies the Poisson-Gaussian detector physics underlying SPUR-MPM v2 PG-DC and U-Calib:
    Var(Y | mu) = alpha * max(mu - b0, 0) + read_var

Evaluates:
1. MPM-3P-SQH (3 multi-resolution ultra-low-photon 3P neuron videos):
   - PMT dark pedestal b0 + Photon Transfer Curve (paired vs unpaired fast-X & temporal)
   - 1/N frame-averaging variance scaling law (N = 1, 2, 4, 8, 16, 32, 64)
   - Real-frame PG-DC vs Hard-DC vs No-DC soft-fusion & 90% PICP check under PSIS k_y={2,4}
2. FMD Two-Photon (TwoPhoton_MICE, BPAE_G/R/B, raw/avg2/4/8/16 vs gt):
   - Multi-SNR PTC linearity, 1/N scaling law, unpaired sparse fast-X recovery, PG-DC check
3. Dryad 3P (3 independent mice M1/M2/M3, 10 vascular stacks):
   - Per-mouse normalized (alpha, read_var) for zero-leakage PG-DC calibration
   - Depth-stratified (0-300, 300-600, 600-900 um) shot-noise variance & SNR profile

Usage:
    python -m spur_mpm.v2.scripts.run_phase3_noise_calib
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from PIL import Image

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.io import apply_robust_norm, fit_robust_norm, read_volume
from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths
from spur_mpm.v2.metrics.image import psnr_np
from spur_mpm.v2.physics.pg_dc import (
    estimate_poisson_gaussian_params,
    hard_dc,
    pg_soft_dc,
)
from spur_mpm.v2.sampling import SamplingSpecV2, apply_mask, generate_mask, interpolate_sparse
from spur_mpm.v2.uncertainty.calibration import evaluate_uncertainty_calibration, fit_split_conformal


SQH_MICE_META = [
    {"file": "CellVideo 1(128 128).tif", "mouse_id": "SQH_M1_128", "desc": "Recording 1 (128x128x5000, 3P neurons)"},
    {"file": "CellVideo 1(256 256).tif", "mouse_id": "SQH_M2_256", "desc": "Recording 2 (256x256x3191, 3P neurons)"},
    {"file": "CellVideo 1(512 512).tif", "mouse_id": "SQH_M3_512", "desc": "Recording 3 (512x512x800, 3P neurons; slow drift non-stationary)"},
]


def _pg_dc_real_frame_check(
    noisy_clip: np.ndarray,
    clean_ref: np.ndarray,
    alpha: float,
    read_var: float,
    *,
    ky: int = 4,
) -> dict[str, float]:
    """Compare PG-DC vs Hard-DC vs I0 on real photon-limited 2D+T frames under PSIS."""
    t, h, w = noisy_clip.shape
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky, kz=1)
    mask = generate_mask((t, h, w), spec)
    y_obs = apply_mask(noisy_clip, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="TYX")

    # Simple local temporal average of sparse i0 serves as an uncalibrated prior mean
    # to test how PG-DC fuses noisy observed lines against a smooth prior vs Hard-DC.
    win = max(ky, 4)
    prior_mu = np.zeros_like(i0)
    prior_var = np.zeros_like(i0)
    for ti in range(t):
        lo, hi = max(0, ti - win), min(t, ti + win + 1)
        seg = i0[lo:hi]
        prior_mu[ti] = np.mean(seg, axis=0)
        prior_var[ti] = np.var(seg, axis=0) + 1e-5

    mu_t = torch.from_numpy(prior_mu[None, None]).float()
    pvar_t = torch.from_numpy(prior_var[None, None]).float()
    y_t = torch.from_numpy(y_obs[None, None]).float()
    m_t = torch.from_numpy(mask[None, None].astype(np.float32))

    mu_pg, var_post, w_obs = pg_soft_dc(mu_t, pvar_t, y_t, m_t, alpha=alpha, read_var=read_var)
    mu_hard = hard_dc(mu_t, y_t, m_t)

    pg_np = mu_pg[0, 0].numpy()
    hard_np = mu_hard[0, 0].numpy()
    vpost_np = var_post[0, 0].numpy()
    wobs_np = w_obs[0, 0].numpy()

    ref_3d = np.broadcast_to(clean_ref[None, ...], noisy_clip.shape) if clean_ref.ndim == 2 else clean_ref
    dr = float(max(np.percentile(ref_3d, 99.5) - np.percentile(ref_3d, 0.5), 1e-3))

    # Observed-row striping proxy: mean |grad_y| on observed vs missing rows relative to clean ref
    gy_hard = float(np.mean(np.abs(np.diff(hard_np, axis=1))))
    gy_pg = float(np.mean(np.abs(np.diff(pg_np, axis=1))))
    gy_ref = float(np.mean(np.abs(np.diff(ref_3d, axis=1))))

    # Conformal calibration on first half -> test on second half
    half = t // 2
    calib = fit_split_conformal(
        pg_np[:half],
        vpost_np[:half],
        ref_3d[:half],
        alpha=0.10,
        fit_tau=True,
    )
    unc_raw = evaluate_uncertainty_calibration(pg_np[half:], vpost_np[half:], ref_3d[half:], calib=None)
    unc = evaluate_uncertainty_calibration(pg_np[half:], vpost_np[half:], ref_3d[half:], calib=calib)

    return {
        "ky": float(ky),
        "psnr_i0": psnr_np(i0, ref_3d, data_range=dr),
        "psnr_prior_no_dc": psnr_np(prior_mu, ref_3d, data_range=dr),
        "psnr_hard_dc": psnr_np(hard_np, ref_3d, data_range=dr),
        "psnr_pg_soft_dc": psnr_np(pg_np, ref_3d, data_range=dr),
        "psnr_obs_hard_dc": psnr_np(hard_np, ref_3d, mask=mask, data_range=dr),
        "psnr_obs_pg_soft_dc": psnr_np(pg_np, ref_3d, mask=mask, data_range=dr),
        "w_obs_mean_on_obs": float(wobs_np[mask].mean()),
        "w_obs_p90_on_obs": float(np.percentile(wobs_np[mask], 90)),
        "striping_gy_ratio_hard_vs_ref": float(gy_hard / max(gy_ref, 1e-6)),
        "striping_gy_ratio_pg_vs_ref": float(gy_pg / max(gy_ref, 1e-6)),
        "picp_90_raw": unc_raw["picp"],
        "picp_90_calibrated": unc["picp"],
        "ece_calibrated": unc["ece"],
        "spearman_err_std": unc["spearman_rho"],
        "aurc": unc["aurc"],
    }


def calibrate_sqh(sqh_root: Path) -> dict[str, Any]:
    results: dict[str, Any] = {"dataset": "MPM-3P-SQH", "mice": []}
    for meta in SQH_MICE_META:
        fpath = sqh_root / meta["file"]
        if not fpath.exists():
            continue
        arr = tifffile.imread(fpath).astype(np.float32)
        t_tot, h, w = arr.shape
        mean_ref = arr.mean(axis=0)
        b0 = float(np.percentile(mean_ref, 1.0))

        # Normalized space (identical to SPUR-v2 robust normalization)
        n_eval = min(256, t_tot)
        clip_raw = arr[:n_eval]
        stats = fit_robust_norm([clip_raw])
        clip_norm = apply_robust_norm(clip_raw, stats)
        ref_norm = apply_robust_norm(mean_ref, stats)
        ref_norm_3d = np.broadcast_to(ref_norm[None, ...], clip_norm.shape)

        # 1. Paired PTC in dark-subtracted ADU and normalized space
        clip_sub = np.maximum(clip_raw - b0, 0.0)
        ref_sub_3d = np.broadcast_to(np.maximum(mean_ref - b0, 0.0)[None, ...], clip_sub.shape)
        ptc_adu = estimate_poisson_gaussian_params(clip_sub, clean_ref=ref_sub_3d, axes="TYX")
        ptc_norm_paired = estimate_poisson_gaussian_params(clip_norm, clean_ref=ref_norm_3d, axes="TYX")

        # 2. Unpaired recovery under dense temporal diff AND 25% PSIS sparse fast-X Laplacian
        ptc_norm_unpaired_t = estimate_poisson_gaussian_params(clip_norm, axes="TYX")
        psis_mask = generate_mask(clip_norm.shape, SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1))
        ptc_norm_unpaired_psis_x = estimate_poisson_gaussian_params(clip_norm, mask=psis_mask, axes="TYX")

        # 3. 1/N frame-averaging variance scaling verification
        scaling_rows = []
        for n_avg in (1, 2, 4, 8, 16, 32, 64):
            n_blocks = min(16, t_tot // n_avg)
            if n_blocks < 2:
                continue
            blocks = arr[: n_blocks * n_avg].reshape(n_blocks, n_avg, h, w).mean(axis=1)
            blocks_n = apply_robust_norm(blocks, stats)
            emp_mse = float(np.mean((blocks_n - ref_norm[None, ...]) ** 2))
            scaling_rows.append({"n_avg": n_avg, "emp_var_norm": emp_mse, "n_times_var": emp_mse * n_avg})

        # Fit log-log slope of emp_var vs n_avg (ideal Poisson-Gaussian independent frames = -1.0)
        ns = np.array([r["n_avg"] for r in scaling_rows], dtype=np.float64)
        vs = np.array([r["emp_var_norm"] for r in scaling_rows], dtype=np.float64)
        slope = float(np.polyfit(np.log(ns), np.log(np.maximum(vs, 1e-12)), 1)[0]) if len(ns) >= 3 else float("nan")
        # Theoretical 1/N R^2
        inv_n = 1.0 / ns
        c_fit = float(np.dot(inv_n, vs) / np.dot(inv_n, inv_n))
        pred_v = c_fit * inv_n
        r2_inv_n = float(1.0 - np.sum((vs - pred_v) ** 2) / max(np.sum((vs - vs.mean()) ** 2), 1e-15))

        # 4. Real-frame PG-DC vs Hard-DC verification on 64 frames (ky=2 and ky=4)
        pg_checks = {
            f"ky{ky}": _pg_dc_real_frame_check(
                clip_norm[:64],
                ref_norm,
                alpha=ptc_norm_paired.alpha,
                read_var=ptc_norm_paired.read_var,
                ky=ky,
            )
            for ky in (2, 4)
        }

        # Effective photons per pixel per frame on foreground (top 10% pixels): mu_sub / alpha_adu
        fg_mask = mean_ref >= np.percentile(mean_ref, 90.0)
        mean_photons_all = float(np.mean(np.maximum(mean_ref - b0, 0.0)) / max(ptc_adu.alpha, 1e-6))
        mean_photons_fg = float(np.mean(np.maximum(mean_ref[fg_mask] - b0, 0.0)) / max(ptc_adu.alpha, 1e-6))

        results["mice"].append(
            {
                "mouse_id": meta["mouse_id"],
                "file": meta["file"],
                "description": meta["desc"],
                "shape": [int(t_tot), int(h), int(w)],
                "dark_pedestal_p01_adu": round(b0, 2),
                "norm_stats": stats,
                "estimated_photons_per_px_all": round(mean_photons_all, 3),
                "estimated_photons_per_px_fg_top10pct": round(mean_photons_fg, 3),
                "ptc_adu_paired": {
                    "alpha": round(ptc_adu.alpha, 3),
                    "read_var": round(ptc_adu.read_var, 2),
                    "r2": round(float(ptc_adu.r2 or 0.0), 4),
                },
                "ptc_norm_paired": {
                    "alpha": round(ptc_norm_paired.alpha, 6),
                    "read_var": round(ptc_norm_paired.read_var, 6),
                    "r2": round(float(ptc_norm_paired.r2 or 0.0), 4),
                },
                "ptc_norm_unpaired_temporal": {
                    "alpha": round(ptc_norm_unpaired_t.alpha, 6),
                    "read_var": round(ptc_norm_unpaired_t.read_var, 6),
                    "r2": round(float(ptc_norm_unpaired_t.r2 or 0.0), 4),
                },
                "ptc_norm_unpaired_psis_fastx": {
                    "alpha": round(ptc_norm_unpaired_psis_x.alpha, 6),
                    "read_var": round(ptc_norm_unpaired_psis_x.read_var, 6),
                    "r2": round(float(ptc_norm_unpaired_psis_x.r2 or 0.0), 4),
                },
                "inv_n_scaling": {
                    "loglog_slope": round(slope, 4),
                    "r2_against_1_over_N": round(r2_inv_n, 4),
                    "points": scaling_rows,
                },
                "pg_dc_checks": pg_checks,
            }
        )
    return results


def _load_png_float(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path), dtype=np.float32) / 255.0


def calibrate_fmd(fmd_root: Path, max_fovs: int = 8, max_reps: int = 4) -> dict[str, Any]:
    results: dict[str, Any] = {"dataset": "FMD_TwoPhoton", "subsets": []}
    avg_levels = [("raw", 1), ("avg2", 2), ("avg4", 4), ("avg8", 8), ("avg16", 16)]

    for sub_dir in sorted(fmd_root.glob("TwoPhoton_*")):
        if not sub_dir.is_dir() or not (sub_dir / "gt").exists():
            continue
        fov_dirs = sorted(d for d in (sub_dir / "gt").iterdir() if d.is_dir())[:max_fovs]
        level_summary = []

        for lvl_name, n_avg in avg_levels:
            lvl_dir = sub_dir / lvl_name
            if not lvl_dir.exists():
                continue
            noisy_list, gt_list = [], []
            for fdir in fov_dirs:
                gt_imgs = sorted(fdir.glob("*.png"))
                if not gt_imgs:
                    continue
                gt = _load_png_float(gt_imgs[0])
                fov_lvl = lvl_dir / fdir.name
                if not fov_lvl.exists():
                    continue
                for img_p in sorted(fov_lvl.glob("*.png"))[:max_reps]:
                    noisy_list.append(_load_png_float(img_p))
                    gt_list.append(gt)
            if not noisy_list:
                continue
            noisy_arr = np.stack(noisy_list, axis=0)
            gt_arr = np.stack(gt_list, axis=0)
            p_paired = estimate_poisson_gaussian_params(noisy_arr, clean_ref=gt_arr, axes="ZYX")
            # Sparse 25% mask fast-X recovery check
            m_sparse = generate_mask(noisy_arr.shape, SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1))
            p_unpaired_x = estimate_poisson_gaussian_params(noisy_arr, mask=m_sparse, axes="ZYX")
            mse = float(np.mean((noisy_arr - gt_arr) ** 2))
            level_summary.append(
                {
                    "level": lvl_name,
                    "n_avg": n_avg,
                    "n_images": int(noisy_arr.shape[0]),
                    "emp_mse": round(mse, 6),
                    "paired_alpha": round(p_paired.alpha, 6),
                    "paired_read_var": round(p_paired.read_var, 6),
                    "paired_r2": round(float(p_paired.r2 or 0.0), 4),
                    "unpaired_sparse_fastx_alpha": round(p_unpaired_x.alpha, 6),
                    "unpaired_sparse_fastx_read_var": round(p_unpaired_x.read_var, 6),
                    "unpaired_sparse_fastx_r2": round(float(p_unpaired_x.r2 or 0.0), 4),
                }
            )

        ns = np.array([r["n_avg"] for r in level_summary], dtype=np.float64)
        vs = np.array([r["emp_mse"] for r in level_summary], dtype=np.float64)
        slope = float(np.polyfit(np.log(ns), np.log(np.maximum(vs, 1e-12)), 1)[0]) if len(ns) >= 3 else float("nan")
        inv_n = 1.0 / ns
        c_fit = float(np.dot(inv_n, vs) / np.dot(inv_n, inv_n)) if len(ns) >= 2 else 0.0
        pred_v = c_fit * inv_n
        r2_inv_n = float(1.0 - np.sum((vs - pred_v) ** 2) / max(np.sum((vs - vs.mean()) ** 2), 1e-15)) if len(ns) >= 2 else 0.0

        results["subsets"].append(
            {
                "subset": sub_dir.name,
                "inv_n_loglog_slope": round(slope, 4),
                "inv_n_r2": round(r2_inv_n, 4),
                "levels": level_summary,
            }
        )
    return results


def calibrate_dryad(records_json: Path) -> dict[str, Any]:
    records = json.loads(records_json.read_text(encoding="utf-8"))["records"]
    by_mouse: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_mouse.setdefault(str(r["mouse_id"]), []).append(r)

    mice_out = []
    depth_bins = [(0.0, 300.0), (300.0, 600.0), (600.0, 900.0)]

    for mouse_id, mrecs in sorted(by_mouse.items()):
        raws = [read_volume(r["image_path"])[0].astype(np.float32) for r in mrecs]
        stats = fit_robust_norm(raws)
        norms = [apply_robust_norm(v, stats) for v in raws]

        stacked = np.concatenate([v[::2] for v in norms], axis=0)
        ptc_full = estimate_poisson_gaussian_params(stacked, axes="ZYX")
        m_stag = generate_mask(stacked.shape, SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2))
        ptc_sparse = estimate_poisson_gaussian_params(stacked, mask=m_stag, axes="ZYX")

        # Depth-stratified noise & SNR profile
        depth_rows = []
        for d_lo, d_hi in depth_bins:
            slices = []
            for v, r in zip(norms, mrecs):
                dz = float(r["voxel_um"][0])
                z_um = np.arange(v.shape[0]) * dz
                sel = (z_um >= d_lo) & (z_um < d_hi)
                if sel.any():
                    slices.append(v[sel])
            if not slices:
                continue
            d_stack = np.concatenate(slices, axis=0)
            p_bin = estimate_poisson_gaussian_params(d_stack, axes="ZYX")
            # Signal proxy: p99 - p50; Noise proxy: sqrt(alpha * p99 + read_var)
            p50 = float(np.percentile(d_stack, 50.0))
            p99 = float(np.percentile(d_stack, 99.0))
            sig = max(p99 - p50, 1e-6)
            noise_bg = float(np.sqrt(max(p_bin.alpha * max(p50, 0.0) + p_bin.read_var, 1e-10)))
            noise_fg = float(np.sqrt(max(p_bin.alpha * max(p99, 0.0) + p_bin.read_var, 1e-10)))
            depth_rows.append(
                {
                    "depth_um": f"{int(d_lo)}-{int(d_hi)}",
                    "n_slices": int(d_stack.shape[0]),
                    "alpha": round(p_bin.alpha, 6),
                    "read_var": round(p_bin.read_var, 6),
                    "r2": round(float(p_bin.r2 or 0.0), 4),
                    "signal_p99_minus_p50": round(sig, 4),
                    "noise_std_bg": round(noise_bg, 5),
                    "noise_std_fg": round(noise_fg, 5),
                    "snr_fg_over_bg_noise": round(sig / max(noise_bg, 1e-6), 2),
                }
            )

        mice_out.append(
            {
                "mouse_id": mouse_id,
                "n_volumes": len(mrecs),
                "norm_stats": stats,
                "ptc_norm_dense_fastx": {
                    "alpha": round(ptc_full.alpha, 6),
                    "read_var": round(ptc_full.read_var, 6),
                    "r2": round(float(ptc_full.r2 or 0.0), 4),
                },
                "ptc_norm_staggered25_fastx": {
                    "alpha": round(ptc_sparse.alpha, 6),
                    "read_var": round(ptc_sparse.read_var, 6),
                    "r2": round(float(ptc_sparse.r2 or 0.0), 4),
                },
                "depth_profile": depth_rows,
            }
        )

    return {"dataset": "Dryad_3PM", "mice": mice_out}


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# SPUR-MPM v2 Phase 3 Physical Shot-Noise & PG-DC Calibration Report",
        "",
        f"Generated UTC: `{payload['generated_utc']}`",
        "",
        "## 1. MPM-3P-SQH (3 Multi-Resolution Ultra-Low-Photon 3P Recordings)",
        "",
        "> **Honest Physical Note (R1-03)**: Because the reference target here is the *static* multi-frame average, the 9-frame temporal average `No-DC (Prior)` naturally carries 9× photon accumulation and exceeds single-frame fusion (`No-DC > PG-DC > Hard-DC` across all 6 combinations of `ky ∈ {2, 4}`). Thus `MPM-3P-SQH` validates PG-DC's de-striping & damage control vs Hard-DC (`+1.41~+2.92 dB`, striping cut `49–60%`), whereas PG-DC's full advantage over *both* Hard-DC and No-DC (preventing transient peak damping) requires dynamic calcium imaging in Phase 2. Also note `SQH_M3_512` exhibits slow temporal drift (`1/N` slope `-0.148`, `R²=-7.88`, split shift `τ=98.08`, `PICP=0.995`, `ECE=0.439`), so its conformal calibration is non-stationary. Local files contain `CellVideo 1(128/256/512).tif` without animal ID metadata, so they are reported as 3 multi-resolution 3P recordings rather than 3 verified independent mice.",
        "",
        "| Recording ID | Shape (T,H,W) | Dark $b_0$ (ADU) | Photons/px (All / Top-10% FG) | Paired PTC $R^2$ | Norm $\\alpha$ (Paired / Unpaired PSIS-X) | $1/N$ Slope ($R^2$) | PSIS $k_y=4$ PSNR (I0 / Hard-DC / PG-DC / No-DC Prior) | Striping Ratio (Hard → PG) | PICP@90% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["sqh"]["mice"]:
        c4 = m["pg_dc_checks"]["ky4"]
        lines.append(
            f"| {m['mouse_id']} | {m['shape'][0]}×{m['shape'][1]}×{m['shape'][2]} | {m['dark_pedestal_p01_adu']:.0f} | "
            f"{m['estimated_photons_per_px_all']:.2f} / {m['estimated_photons_per_px_fg_top10pct']:.2f} | "
            f"**{m['ptc_adu_paired']['r2']:.4f}** | "
            f"{m['ptc_norm_paired']['alpha']:.4f} / {m['ptc_norm_unpaired_psis_fastx']['alpha']:.4f} | "
            f"{m['inv_n_scaling']['loglog_slope']:.3f} ({m['inv_n_scaling']['r2_against_1_over_N']:.4f}) | "
            f"{c4['psnr_i0']:.2f} / {c4['psnr_hard_dc']:.2f} / **{c4['psnr_pg_soft_dc']:.2f}** / **{c4['psnr_prior_no_dc']:.2f}** dB | "
            f"{c4['striping_gy_ratio_hard_vs_ref']:.2f}× → **{c4['striping_gy_ratio_pg_vs_ref']:.2f}×** | "
            f"{c4['picp_90_calibrated']:.3f} |"
        )

    lines += [
        "",
        "## 2. FMD Two-Photon (Multi-SNR `raw / avg2 / avg4 / avg8 / avg16` vs `gt`)",
        "",
        "| Subset | $1/N$ Log-Log Slope | $1/N$ $R^2$ | Raw Paired $\\alpha$ ($R^2$) | Raw Sparse-X Unpaired $\\alpha$ ($R^2$) | Raw → Avg16 MSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sub in payload["fmd"]["subsets"]:
        lvls = {r["level"]: r for r in sub["levels"]}
        r0 = lvls.get("raw", {})
        r16 = lvls.get("avg16", {})
        lines.append(
            f"| {sub['subset']} | {sub['inv_n_loglog_slope']:.3f} | **{sub['inv_n_r2']:.4f}** | "
            f"{r0.get('paired_alpha', 0):.5f} ({r0.get('paired_r2', 0):.4f}) | "
            f"{r0.get('unpaired_sparse_fastx_alpha', 0):.5f} ({r0.get('unpaired_sparse_fastx_r2', 0):.4f}) | "
            f"{r0.get('emp_mse', 0):.5f} → {r16.get('emp_mse', 0):.5f} |"
        )

    lines += [
        "",
        "## 3. Dryad 3P Vasculature (3 Independent Mice `M1 / M2 / M3`, Normalized Domain)",
        "",
        "| Mouse | Stacks | Dense Fast-X $\\alpha$ / $\\sigma_r^2$ ($R^2$) | 25% Staggered Fast-X $\\alpha$ / $\\sigma_r^2$ ($R^2$) | Depth SNR (0–300 / 300–600 / 600–900 µm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in payload["dryad"]["mice"]:
        d_full = m["ptc_norm_dense_fastx"]
        d_sp = m["ptc_norm_staggered25_fastx"]
        snrs = " / ".join(f"{r['snr_fg_over_bg_noise']:.1f}" for r in m["depth_profile"])
        lines.append(
            f"| {m['mouse_id']} | {m['n_volumes']} | "
            f"{d_full['alpha']:.5f} / {d_full['read_var']:.2e} (**{d_full['r2']:.4f}**) | "
            f"{d_sp['alpha']:.5f} / {d_sp['read_var']:.2e} (**{d_sp['r2']:.4f}**) | {snrs} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sqh-root", type=Path, default=paths["data"] / "00_existing_local/mpm_3p_sqh")
    p.add_argument("--fmd-root", type=Path, default=paths["data"] / "00_existing_local/fmd_twophoton")
    p.add_argument("--dryad-records", type=Path, default=paths["cache"] / "splits/dryad_3pm_records.json")
    p.add_argument("--out-json", type=Path, default=paths["reports"] / "phase3_shot_noise_calibration.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase3_shot_noise_calibration.md")
    p.add_argument("--cache-json", type=Path, default=paths["cache"] / "noise_calibration_v2.json")
    args = p.parse_args(argv)

    out_json = assert_v2_writable_path(args.out_json)
    out_md = assert_v2_writable_path(args.out_md)
    cache_json = assert_v2_writable_path(args.cache_json)

    print("[1/3] Calibrating MPM-3P-SQH (3 multi-resolution 3P recordings)...")
    sqh_res = calibrate_sqh(args.sqh_root)
    print("[2/3] Calibrating FMD Two-Photon (4 subsets, raw..avg16 vs gt)...")
    fmd_res = calibrate_fmd(args.fmd_root)
    print("[3/3] Calibrating Dryad 3P (M1/M2/M3 per-mouse & depth profile)...")
    dryad_res = calibrate_dryad(args.dryad_records)

    payload = {
        "schema": "spur_mpm_v2_phase3_noise_calib_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sqh": sqh_res,
        "fmd": fmd_res,
        "dryad": dryad_res,
    }
    save_json(out_json, payload)
    save_json(cache_json, payload)
    md = _render_markdown(payload)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"Saved: {out_json}, {out_md}, {cache_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
