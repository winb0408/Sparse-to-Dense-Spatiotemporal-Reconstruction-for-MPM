"""Generate publication-grade PSEUDOCOLOR figures for Phase 3 Physical Shot-Noise Calibration.

All fluorescence panels use ``inferno`` pseudocolor (NEVER grayscale) and posterior
uncertainty maps use ``plasma``.

Outputs (under ``figures/v2/phase3_shot_noise/``):
1. ``fig1_phase3_sqh_pgdc_destriping_pseudocolor.png``:
   Real ultra-low-photon 3P ``MPM-3P-SQH`` (3 multi-resolution 3P recordings: 128²/256²/512²)
   under PSIS ``k_y=4`` showing Noisy Single Frame | I0 Interp | Hard-DC Injection |
   PG-DC Soft Fusion | No-DC (9-Frame Prior, honest upper baseline on static mean GT) |
   PG-DC Calibrated Posterior σ̃ (``plasma``) | Clean Multi-Frame Mean Reference.
2. ``fig2_phase3_ptc_and_scaling_laws.png``:
   6-panel detector-physics verification across MPM-3P-SQH, FMD Two-Photon, and Dryad 3P:
   (A) Dark-subtracted Photon Transfer Curves, (B) FMD 1/N frame-averaging scaling law,
   (C) Paired/Dense vs Unpaired 25%-Sparse Fast-X alpha recovery parity plot,
   (D) SQH PSIS k_y=4 PSNR comparison (I0 / Hard-DC / PG-DC / No-DC Prior),
   (E) SQH scan-line striping ratio suppression, and
   (F) Dryad 3P depth-stratified shot-noise SNR decay.

Usage:
    python3 -m spur_mpm.v2.scripts.plot_phase3_noise_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

from spur_mpm.v2.data.io import apply_robust_norm, fit_robust_norm
from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths
from spur_mpm.v2.physics.pg_dc import hard_dc, pg_soft_dc
from spur_mpm.v2.sampling import SamplingSpecV2, apply_mask, generate_mask, interpolate_sparse
from spur_mpm.v2.scripts.run_phase3_noise_calib import SQH_MICE_META
from spur_mpm.v2.uncertainty.calibration import fit_split_conformal


def _compute_ptc_bins(noisy: np.ndarray, clean_ref: np.ndarray, n_bins: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Empirical quantile-binned (mean, variance) pairs for plotting the PTC."""
    x_vals = np.maximum(clean_ref.astype(np.float64).ravel(), 0.0)
    sq_res = (noisy.astype(np.float64).ravel() - clean_ref.astype(np.float64).ravel()) ** 2
    edges = np.unique(np.quantile(x_vals, np.linspace(0.02, 0.98, n_bins + 1)))
    means, vars_ = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x_vals >= lo) & (x_vals < hi)
        if int(sel.sum()) < 32:
            continue
        means.append(float(np.mean(x_vals[sel])))
        vars_.append(float(np.mean(sq_res[sel])))
    return np.asarray(means, dtype=np.float64), np.asarray(vars_, dtype=np.float64)


def _pick_neuron_crop(ref2d: np.ndarray, box: int = 128) -> tuple[int, int, int]:
    """Pick a neuron-rich square crop of size ``min(box, H, W)``."""
    h, w = ref2d.shape
    sz = min(box, h, w)
    if sz == h and sz == w:
        return 0, 0, sz
    best_score = -1.0
    best_yx = ((h - sz) // 2, (w - sz) // 2)
    step = max(16, sz // 4)
    for y0 in range(0, h - sz + 1, step):
        for x0 in range(0, w - sz + 1, step):
            patch = ref2d[y0 : y0 + sz, x0 : x0 + sz]
            # Reward crisp bright neuronal somata above local median background
            score = float(np.percentile(patch, 99.8) - np.percentile(patch, 50.0))
            if score > best_score:
                best_score = score
                best_yx = (y0, x0)
    return best_yx[0], best_yx[1], sz


def _run_sqh_pgdc_visuals(
    arr: np.ndarray,
    alpha_norm: float,
    read_var_norm: float,
    *,
    ky: int = 4,
) -> dict[str, Any]:
    """Reproduce the exact Phase 3 PSIS k_y=4 PG-DC vs Hard-DC check and return 2D frame maps."""
    mean_ref = arr.mean(axis=0)
    n_eval = min(256, arr.shape[0])
    clip_raw = arr[:n_eval]
    stats = fit_robust_norm([clip_raw])
    clip_norm = apply_robust_norm(clip_raw[:64], stats)
    ref_norm = apply_robust_norm(mean_ref, stats)

    t, h, w = clip_norm.shape
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky, kz=1)
    mask = generate_mask((t, h, w), spec)
    y_obs = apply_mask(clip_norm, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="TYX")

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

    mu_pg, var_post, _ = pg_soft_dc(mu_t, pvar_t, y_t, m_t, alpha=alpha_norm, read_var=read_var_norm)
    mu_hard = hard_dc(mu_t, y_t, m_t)

    pg_np = mu_pg[0, 0].numpy()
    hard_np = mu_hard[0, 0].numpy()
    vpost_np = var_post[0, 0].numpy()

    ref_3d = np.broadcast_to(ref_norm[None, ...], clip_norm.shape)
    half = t // 2
    calib = fit_split_conformal(pg_np[:half], vpost_np[:half], ref_3d[:half], alpha=0.10, fit_tau=True)
    # Correct variance-temperature scaling: sqrt(tau * var + eps) (R1-03 fix)
    sig_cal = np.sqrt(calib.tau * np.maximum(vpost_np, 0.0) + calib.eps)

    # Pick a frame in the held-out second half (t=40)
    tf = min(40, t - 1)
    b0 = float(np.percentile(mean_ref, 1.0))
    clip_sub = np.maximum(clip_raw - b0, 0.0)
    ref_sub_3d = np.broadcast_to(np.maximum(mean_ref - b0, 0.0)[None, ...], clip_sub.shape)
    ptc_x, ptc_y = _compute_ptc_bins(clip_sub, ref_sub_3d, n_bins=16)

    return {
        "noisy": clip_norm[tf],
        "i0": i0[tf],
        "hard": hard_np[tf],
        "pg": pg_np[tf],
        "prior": prior_mu[tf],
        "sigma": sig_cal[tf],
        "ref": ref_norm,
        "tau": float(calib.tau),
        "ptc_adu_x": ptc_x,
        "ptc_adu_y": ptc_y,
    }


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sqh-root", type=Path, default=paths["data"] / "00_existing_local/mpm_3p_sqh")
    p.add_argument("--calib-json", type=Path, default=paths["reports"] / "phase3_shot_noise_calibration.json")
    p.add_argument("--out-dir", type=Path, default=paths["figures"] / "phase3_shot_noise")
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

    out_dir = assert_v2_writable_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(args.calib_json.read_text(encoding="utf-8"))
    sqh_by_id = {m["mouse_id"]: m for m in calib["sqh"]["mice"]}

    sqh_vis: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for meta in SQH_MICE_META:
        fpath = args.sqh_root / meta["file"]
        if not fpath.exists() or meta["mouse_id"] not in sqh_by_id:
            continue
        m_json = sqh_by_id[meta["mouse_id"]]
        arr = tifffile.imread(fpath).astype(np.float32)
        vis = _run_sqh_pgdc_visuals(
            arr,
            alpha_norm=float(m_json["ptc_norm_paired"]["alpha"]),
            read_var_norm=float(m_json["ptc_norm_paired"]["read_var"]),
            ky=4,
        )
        sqh_vis.append((m_json, vis))

    # =========================================================================
    # FIG 1: Real Ultra-Low-Photon 3P (MPM-3P-SQH) PG-DC vs Hard-DC vs No-DC
    # =========================================================================
    n_m = len(sqh_vis)
    fig, axes = plt.subplots(n_m, 7, figsize=(19.2, 3.1 * n_m))
    if n_m == 1:
        axes = axes[None, :]
    plt.subplots_adjust(wspace=0.055, hspace=0.14, left=0.055, right=0.938, top=0.865, bottom=0.05)
    fig.suptitle(
        "SPUR-MPM v2 Phase 3 — MPM-3P-SQH (3 Multi-Resolution 3P Recordings, PSIS k_y=4): Hard-DC vs PG-DC vs No-DC (Prior) & σ̃",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )

    col_titles = [
        "Noisy Single Frame\n(Ultra-Low-Photon 3P)",
        "PSIS k_y=4 I0 Interp\n(25% Scan Lines)",
        "Hard-DC Injection\n(Severe Striping)",
        "PG-DC Soft Fusion\n(De-Striping)",
        "No-DC (9-Frame Prior)\n(Static-GT Upper Ref)",
        "PG-DC Posterior σ̃\n(√(τ·var+ε), plasma)",
        "Clean Multi-Frame Mean\n(Static Reference)",
    ]

    for ri, (m_json, vis) in enumerate(sqh_vis):
        c4 = m_json["pg_dc_checks"]["ky4"]
        y0, x0, sz = _pick_neuron_crop(vis["ref"], box=128)
        sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))

        ref_c = vis["ref"][sl]
        vmin, vmax = float(np.percentile(ref_c, 1.5)), float(np.percentile(ref_c, 99.7))
        if vmax <= vmin + 1e-3:
            vmax = vmin + 0.5
        sig_c = vis["sigma"][sl]
        s_lo, s_hi = float(np.percentile(sig_c, 1.0)), float(np.percentile(sig_c, 99.0))

        gain_vs_hd = c4["psnr_pg_soft_dc"] - c4["psnr_hard_dc"]
        diff_vs_nodc = c4["psnr_pg_soft_dc"] - c4["psnr_prior_no_dc"]
        drift_note = "\n[non-stat. drift]" if m_json["mouse_id"] == "SQH_M3_512" else ""
        panels = [
            (vis["noisy"][sl], "inferno", vmin, vmax, f"{m_json['estimated_photons_per_px_all']:.2f} phot/px\n(FG: {m_json['estimated_photons_per_px_fg_top10pct']:.2f})"),
            (vis["i0"][sl], "inferno", vmin, vmax, f"PSNR {c4['psnr_i0']:.2f} dB"),
            (vis["hard"][sl], "inferno", vmin, vmax, f"PSNR {c4['psnr_hard_dc']:.2f} dB\nStripe {c4['striping_gy_ratio_hard_vs_ref']:.2f}×"),
            (vis["pg"][sl], "inferno", vmin, vmax, f"PSNR {c4['psnr_pg_soft_dc']:.2f} dB (+{gain_vs_hd:.2f})\nStripe {c4['striping_gy_ratio_pg_vs_ref']:.2f}×"),
            (vis["prior"][sl], "inferno", vmin, vmax, f"PSNR {c4['psnr_prior_no_dc']:.2f} dB\n(PG−NoDC {diff_vs_nodc:+.2f})"),
            (sig_c, "plasma", s_lo, s_hi, f"PICP@90%={c4['picp_90_calibrated']:.3f}\nτ={vis['tau']:.2f}{drift_note}"),
            (ref_c, "inferno", vmin, vmax, f"{m_json['shape'][0]}-frame mean"),
        ]

        crop_tag = f"{sz}×{sz} full" if sz == m_json["shape"][1] else f"{sz}×{sz} ROI\n(of {m_json['shape'][1]}²)"
        for ci, (img, cmap, lo, hi, badge) in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(col_titles[ci], fontweight="bold", pad=6, fontsize=8.8)
            if ci == 0:
                ax.set_ylabel(f"{m_json['mouse_id']}\n{crop_tag}", fontweight="bold", fontsize=8.8)
            badge_bg = "#1b4332" if ci == 3 else ("#590d22" if ci == 2 else ("#1d3557" if ci == 4 else "black"))
            ax.text(
                0.03,
                0.96,
                badge,
                transform=ax.transAxes,
                color="white",
                fontsize=7.0,
                fontweight="bold",
                va="top",
                bbox=dict(boxstyle="round,pad=0.19", facecolor=badge_bg, alpha=0.78, edgecolor="none"),
            )

    sm_int = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="inferno")
    cb1_ax = fig.add_axes([0.947, 0.52, 0.010, 0.34])
    cb1 = fig.colorbar(sm_int, cax=cb1_ax, ticks=[0.0, 0.5, 1.0])
    cb1.ax.set_yticklabels(["Low\n(p1.5)", "Mid", "High\n(p99.7)"], fontsize=7.5)
    cb1.set_label("Per-Recording Intensity\n(inferno)", fontsize=8.3)

    sm_sig = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, 1.0), cmap="plasma")
    cb2_ax = fig.add_axes([0.947, 0.08, 0.010, 0.34])
    cb2 = fig.colorbar(sm_sig, cax=cb2_ax, ticks=[0.0, 0.5, 1.0])
    cb2.ax.set_yticklabels(["Low\n(p1)", "Mid", "High\n(p99)"], fontsize=7.5)
    cb2.set_label("Per-Recording σ̃\n(plasma)", fontsize=8.3)

    fig1_p = out_dir / "fig1_phase3_sqh_pgdc_destriping_pseudocolor.png"
    fig.savefig(fig1_p, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: 6-Panel Detector Physics Verification (SQH + FMD + Dryad 3P)
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.34, left=0.06, right=0.97, top=0.90, bottom=0.08)
    fig.suptitle(
        "SPUR-MPM v2 Phase 3 — Physical Shot-Noise Calibration & PG-DC Verification (MPM-3P-SQH, FMD 2P, Dryad 3P)",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )

    sqh_colors = {"SQH_M1_128": "#e76f51", "SQH_M2_256": "#2a9d8f", "SQH_M3_512": "#7209b7"}

    # Panel A: MPM-3P-SQH Photon Transfer Curves (dark-subtracted ADU)
    ax = axes[0, 0]
    for m_json, vis in sqh_vis:
        mid = m_json["mouse_id"]
        col = sqh_colors[mid]
        px = vis["ptc_adu_x"] / 1e3
        py = vis["ptc_adu_y"] / 1e6
        ptc = m_json["ptc_adu_paired"]
        ax.scatter(px, py, s=26, color=col, alpha=0.85, edgecolors="black", linewidths=0.4)
        x_line = np.linspace(0.0, max(px) * 1.05, 50)
        y_line = (ptc["alpha"] * (x_line * 1e3) + ptc["read_var"]) / 1e6
        ax.plot(x_line, y_line, "-", color=col, lw=2.0, label=f"{mid}: R²={ptc['r2']:.4f}")
    ax.set_xlabel("Dark-Subtracted Mean μ − b₀ (×10³ ADU)")
    ax.set_ylabel("Temporal Noise Variance (×10⁶ ADU²)")
    ax.set_title("A. MPM-3P-SQH Photon Transfer Curves", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: FMD Two-Photon 1/N Variance Scaling Law
    ax = axes[0, 1]
    fmd_colors = ["#264653", "#2a9d8f", "#e76f51", "#d62828"]
    fmd_markers = ["o", "s", "^", "D"]
    for idx, sub in enumerate(calib["fmd"]["subsets"]):
        ns = np.array([r["n_avg"] for r in sub["levels"]], dtype=float)
        mses = np.array([r["emp_mse"] for r in sub["levels"]], dtype=float)
        short = sub["subset"].replace("TwoPhoton_", "")
        ax.loglog(
            ns,
            mses,
            marker=fmd_markers[idx % len(fmd_markers)],
            color=fmd_colors[idx % len(fmd_colors)],
            lw=2.0,
            markersize=5.5,
            label=f"{short} (slope={sub['inv_n_loglog_slope']:.2f}, R²={sub['inv_n_r2']:.3f})",
        )
    n_ref = np.array([1.0, 16.0])
    ax.loglog(n_ref, 0.0045 / n_ref, "k--", lw=1.3, alpha=0.7, label="Ideal 1/N (slope = −1.0)")
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Averaged Frames N")
    ax.set_ylabel("Empirical Noise Variance (MSE vs GT)")
    ax.set_title("B. FMD Two-Photon 1/N Scaling Law", fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel C: Paired/Dense vs Unpaired 25%-Sparse Fast-X Alpha Parity Plot
    ax = axes[0, 2]
    all_x, all_y = [], []
    # SQH
    sx = [m["ptc_norm_paired"]["alpha"] for m in calib["sqh"]["mice"]]
    sy = [m["ptc_norm_unpaired_psis_fastx"]["alpha"] for m in calib["sqh"]["mice"]]
    ax.loglog(sx, sy, "o", color="#d62828", markersize=7.5, markeredgecolor="black", markeredgewidth=0.6, label="MPM-3P-SQH (3 recordings, PSIS 25%)")
    all_x.extend(sx); all_y.extend(sy)
    # FMD (all 4 subsets x 5 levels)
    fx, fy = [], []
    for sub in calib["fmd"]["subsets"]:
        for r in sub["levels"]:
            fx.append(r["paired_alpha"]); fy.append(r["unpaired_sparse_fastx_alpha"])
    ax.loglog(fx, fy, "s", color="#2a9d8f", markersize=5.5, alpha=0.85, markeredgecolor="black", markeredgewidth=0.4, label="FMD 2P (4 subsets × 5 SNR, 25%)")
    all_x.extend(fx); all_y.extend(fy)
    # Dryad 3P
    dx = [m["ptc_norm_dense_fastx"]["alpha"] for m in calib["dryad"]["mice"]]
    dy = [m["ptc_norm_staggered25_fastx"]["alpha"] for m in calib["dryad"]["mice"]]
    ax.loglog(dx, dy, "^", color="#7209b7", markersize=8.0, markeredgecolor="black", markeredgewidth=0.6, label="Dryad 3P (3 mice, Staggered 25%)")
    all_x.extend(dx); all_y.extend(dy)

    lo_p = min(min(all_x), min(all_y)) * 0.65
    hi_p = max(max(all_x), max(all_y)) * 1.45
    ax.loglog([lo_p, hi_p], [lo_p, hi_p], "k--", lw=1.3, label="y = x (exact recovery)")
    ax.set_xlim(lo_p, hi_p); ax.set_ylim(lo_p, hi_p)
    ax.set_xlabel("Reference α (Paired GT or Dense Fast-X)")
    ax.set_ylabel("Blind Unpaired 25%-Sparse Fast-X α")
    ax.set_title("C. Blind Sparse-Line α Recovery Parity", fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel D: SQH PSIS k_y=4 Real-Frame PSNR Comparison (incl. honest No-DC Prior upper ref!)
    ax = axes[1, 0]
    m_names = [m["mouse_id"] for m in calib["sqh"]["mice"]]
    xs = np.arange(len(m_names))
    w_b = 0.20
    v_i0 = [m["pg_dc_checks"]["ky4"]["psnr_i0"] for m in calib["sqh"]["mice"]]
    v_hd = [m["pg_dc_checks"]["ky4"]["psnr_hard_dc"] for m in calib["sqh"]["mice"]]
    v_pg = [m["pg_dc_checks"]["ky4"]["psnr_pg_soft_dc"] for m in calib["sqh"]["mice"]]
    v_no = [m["pg_dc_checks"]["ky4"]["psnr_prior_no_dc"] for m in calib["sqh"]["mice"]]
    ax.bar(xs - 1.5 * w_b, v_i0, width=w_b, color="#adb5bd", edgecolor="black", lw=0.6, label="I0 Interp")
    ax.bar(xs - 0.5 * w_b, v_hd, width=w_b, color="#457b9d", edgecolor="black", lw=0.6, label="Hard-DC")
    bars_pg = ax.bar(xs + 0.5 * w_b, v_pg, width=w_b, color="#d62828", edgecolor="black", lw=0.6, label="PG-DC (Ours)")
    ax.bar(xs + 1.5 * w_b, v_no, width=w_b, color="#264653", edgecolor="black", lw=0.6, label="No-DC (9-fr Prior)")
    for b, h_v, p_v, n_v in zip(bars_pg, v_hd, v_pg, v_no):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            max(p_v, n_v) + 0.4,
            f"PG−HD: +{p_v - h_v:.2f}\nPG−NoDC: {p_v - n_v:+.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#222222",
        )
    ax.set_xticks(xs); ax.set_xticklabels(m_names)
    ax.set_ylim(0.0, max(v_no) + 4.4)
    ax.set_ylabel("PSNR vs Static Mean Ref (dB)")
    ax.set_title("D. SQH PSIS k_y=4 PSNR (Static Mean GT)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel E: SQH Scan-Line Striping Suppression
    ax = axes[1, 1]
    s_hd = [m["pg_dc_checks"]["ky4"]["striping_gy_ratio_hard_vs_ref"] for m in calib["sqh"]["mice"]]
    s_pg = [m["pg_dc_checks"]["ky4"]["striping_gy_ratio_pg_vs_ref"] for m in calib["sqh"]["mice"]]
    w2 = 0.34
    ax.bar(xs - w2 / 2, s_hd, width=w2, color="#457b9d", edgecolor="black", lw=0.6, label="Hard-DC")
    bars_spg = ax.bar(xs + w2 / 2, s_pg, width=w2, color="#2a9d8f", edgecolor="black", lw=0.6, label="PG-DC (Ours)")
    ax.axhline(1.0, color="black", linestyle="--", lw=1.2, label="Clean Reference (1.0×)")
    for b, sh, sp in zip(bars_spg, s_hd, s_pg):
        pct = 100.0 * (1.0 - sp / sh)
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            sp + 0.2,
            f"−{pct:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1b4332",
        )
    ax.set_xticks(xs); ax.set_xticklabels(m_names)
    ax.set_ylim(0.0, max(s_hd) + 1.4)
    ax.set_ylabel("Vertical Gradient |∇_y| Ratio vs Ref")
    ax.set_title("E. Scan-Line Striping Reduction (Lower=Cleaner)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel F: Dryad 3P Depth-Stratified Shot-Noise SNR Decay
    ax = axes[1, 2]
    d_colors = {"M1": "#e76f51", "M2": "#2a9d8f", "M3": "#7209b7"}
    d_markers = {"M1": "o", "M2": "s", "M3": "^"}
    d_x = np.arange(3)
    d_labels = ["0–300 µm", "300–600 µm", "600–900 µm"]
    for m in calib["dryad"]["mice"]:
        mid = m["mouse_id"]
        snrs = [r["snr_fg_over_bg_noise"] for r in m["depth_profile"]]
        ax.plot(
            d_x,
            snrs,
            marker=d_markers[mid],
            color=d_colors[mid],
            lw=2.2,
            markersize=6.5,
            label=f"Dryad {mid} ({snrs[0]:.1f} → {snrs[-1]:.1f})",
        )
    ax.set_xticks(d_x); ax.set_xticklabels(d_labels)
    ax.set_ylim(0.0, 25.0)
    ax.set_ylabel("Foreground-to-Background Shot SNR")
    ax.set_title("F. Dryad 3P Depth-Stratified SNR Attenuation", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")

    fig2_p = out_dir / "fig2_phase3_ptc_and_scaling_laws.png"
    fig.savefig(fig2_p, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved Phase 3 noise calibration figures:\n  - {fig1_p}\n  - {fig2_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
