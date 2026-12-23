"""R4-02: Recomputed structural metrics on MPM-3P-SQH real static low-photon 3P recordings.

Honest scope note: SQH is *static* low-photon 3P and their No-fill prior averages up to
9 frames (temporal averaging); it does NOT replace dynamic low-photon functional tests.
Metrics for ky=4 PSIS I0 / Hard-DC / PG-DC (fixed physical pg_soft_dc) / No-fill prior:
  - PSNR vs static multi-frame reference
  - Sampling-period spectral peak: FFT along slow-scan Y of the mean image; energy at
    the scan-line period (period = ky rows) relative to local spectral background.
  - Edge preservation: high-frequency spatial gradient correlation (HF-GC) vs reference,
    and gradient magnitude ratio.
Writes only to reports/v2/r4_20261223/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.io import apply_robust_norm, fit_robust_norm
from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths
from spur_mpm.v2.metrics.image import psnr_np
from spur_mpm.v2.physics.pg_dc import pg_soft_dc, hard_dc
from spur_mpm.v2.sampling import SamplingSpecV2, apply_mask, generate_mask, interpolate_sparse

SQH_FILES = [
    ("SQH_M1_128", "CellVideo 1(128 128).tif"),
    ("SQH_M2_256", "CellVideo 1(256 256).tif"),
    ("SQH_M3_512", "CellVideo 1(512 512).tif"),
]


def sampling_period_peak_frame(frame: np.ndarray, period: int) -> dict[str, float]:
    """Per-frame Y-axis spectral energy at spatial period ``period`` and ``period/2``."""
    img = np.asarray(frame, dtype=np.float64)
    h = img.shape[0]
    prof = img.mean(axis=1)
    prof = prof - prof.mean()
    spec = np.abs(np.fft.rfft(prof)) ** 2
    freqs = np.fft.rfftfreq(h)
    out: dict[str, float] = {}
    for label, per in (("primary", float(period)), ("harmonic2", float(period) / 2.0)):
        if per < 2.0:
            continue
        target = 1.0 / per
        band = np.abs(freqs - target) <= 0.5 / float(h)
        if not band.any():
            out[f"peak_ratio_{label}"] = float("nan")
            continue
        peak = float(spec[band].sum())
        bg = float(np.median(spec[1:])) + 1e-12
        out[f"peak_ratio_{label}"] = float(peak / bg)
    return out


def sampling_period_peak_frames(movie: np.ndarray, period: int) -> dict[str, float]:
    """Average per-frame Y-axis period harmonic ratios across frames (NOT the temporal mean)."""
    arr = np.asarray(movie, dtype=np.float64)
    prim, harm = [], []
    for ti in range(arr.shape[0]):
        r = sampling_period_peak_frame(arr[ti], period)
        if np.isfinite(r.get("peak_ratio_primary", float("nan"))):
            prim.append(r["peak_ratio_primary"])
        if np.isfinite(r.get("peak_ratio_harmonic2", float("nan"))):
            harm.append(r["peak_ratio_harmonic2"])
    return {
        "period_peak_ratio_primary": float(np.mean(prim)) if prim else float("nan"),
        "period_peak_ratio_harmonic2": float(np.mean(harm)) if harm else float("nan"),
        "n_frames_spectral": len(prim),
    }


def edge_preservation(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    gy_p = p[1:, :] - p[:-1, :]
    gx_p = p[:, 1:] - p[:, :-1]
    gy_r = r[1:, :] - r[:-1, :]
    gx_r = r[:, 1:] - r[:, :-1]
    gp = np.concatenate([gy_p.ravel(), gx_p.ravel()]).astype(np.float64)
    gr = np.concatenate([gy_r.ravel(), gx_r.ravel()]).astype(np.float64)
    gp0, gr0 = gp - gp.mean(), gr - gr.mean()
    den = float(np.linalg.norm(gp0) * np.linalg.norm(gr0))
    gc = float(np.dot(gp0, gr0) / den) if den > 1e-12 else 0.0
    mag_ratio = float(np.sqrt(np.mean(gp ** 2)) / max(np.sqrt(np.mean(gr ** 2)), 1e-8))
    return {"gradient_corr": gc, "gradient_mag_ratio": mag_ratio}


def edge_preservation_frames(cand: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Average per-frame edge-preservation metrics (vs broadcast static reference)."""
    arr = np.asarray(cand, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    gcs, mgs = [], []
    for ti in range(arr.shape[0]):
        e = edge_preservation(arr[ti], r)
        gcs.append(e["gradient_corr"]); mgs.append(e["gradient_mag_ratio"])
    return {"gradient_corr_frame_mean": float(np.mean(gcs)) if gcs else float("nan"),
            "gradient_mag_ratio_frame_mean": float(np.mean(mgs)) if mgs else float("nan")}


def analyse_recording(arr: np.ndarray, ky: int = 4, n_frames: int = 64) -> dict[str, Any]:
    t_tot, h, w = arr.shape
    n = min(int(n_frames), t_tot)
    clip = arr[:n].astype(np.float32)
    ref = arr[: min(t_tot, max(n, 256))].astype(np.float32).mean(axis=0)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky, kz=1)
    mask = generate_mask((n, h, w), spec)
    # R4-02 fix: normalize strictly from OBSERVED pixels (PSIS mask) of this clip,
    # and take the true dark pedestal from the observed outer border (or 0.1 pct).
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    stats = fit_movie_obs_norm(clip, obs_mask=mask, black_border=16)
    scale = max(float(stats["scale"]), 1e-6)
    dark_b0 = float(stats["dark_b0"])
    dark_offset_norm = (float(stats["offset"]) - dark_b0) / scale
    clip_n = apply_robust_norm(clip, stats)
    ref_n = apply_robust_norm(ref, stats)
    y_obs = apply_mask(clip_n, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="TYX")

    # Honest No-fill temporal-average prior over <=9 frames (symmetric window)
    win = min(4, max(1, n - 1))
    prior = np.zeros_like(i0)
    pvar = np.zeros_like(i0)
    for ti in range(n):
        lo, hi = max(0, ti - win), min(n, ti + win + 1)
        seg = i0[lo:hi]
        prior[ti] = seg.mean(axis=0)
        pvar[ti] = seg.var(axis=0) + 1e-5

    mu_t = torch.from_numpy(prior[None, None]).float()
    pv_t = torch.from_numpy(pvar[None, None]).float()
    y_t = torch.from_numpy(y_obs[None, None]).float()
    m_t = torch.from_numpy(mask[None, None].astype(np.float32))
    from spur_mpm.v2.physics.pg_dc import estimate_poisson_gaussian_params
    est = estimate_poisson_gaussian_params(clip_n, mask=mask, axes="TYX")
    alpha = float(max(est.alpha, 1e-6))
    rvar = float(max(est.read_var, 0.0))
    mu_pg, var_pg, w_pg = pg_soft_dc(mu_t, pv_t, y_t, m_t, alpha=alpha, read_var=rvar,
                                     dark_offset_norm=dark_offset_norm)
    mu_hard = hard_dc(mu_t, y_t, m_t)
    pg_np = mu_pg[0, 0].numpy()
    hard_np = mu_hard[0, 0].numpy()

    ref_sp_frames = sampling_period_peak_frames(clip_n, ky)
    ref_edge_frames = edge_preservation_frames(clip_n, ref_n) if False else None

    def metrics(cand: np.ndarray) -> dict[str, Any]:
        # Primary spectral/edge metrics: per-frame, averaged across frames.
        sp = sampling_period_peak_frames(cand, ky)
        ed = edge_preservation_frames(cand, ref_n)
        # PSNR vs static reference
        psnr = psnr_np(cand, np.broadcast_to(ref_n[None], cand.shape), data_range=1.0)
        psnr_miss = psnr_np(cand, np.broadcast_to(ref_n[None], cand.shape),
                            mask=~mask[:cand.shape[0]], data_range=1.0)
        # Secondary (explicitly labelled): metrics on the temporal mean image
        img_mean = cand.mean(axis=0)
        sp_mean = sampling_period_peak_frame(img_mean, ky)
        ed_mean = edge_preservation(img_mean, ref_n)
        return {
            "psnr": float(psnr), "psnr_missing": float(psnr_miss),
            "period_peak_ratio_primary_frame_mean": sp["period_peak_ratio_primary"],
            "period_peak_ratio_harmonic2_frame_mean": sp["period_peak_ratio_harmonic2"],
            "gradient_corr_frame_mean": ed["gradient_corr_frame_mean"],
            "gradient_mag_ratio_frame_mean": ed["gradient_mag_ratio_frame_mean"],
            "temporal_mean_image": {
                "period_peak_ratio_primary": sp_mean.get("peak_ratio_primary"),
                "period_peak_ratio_harmonic2": sp_mean.get("peak_ratio_harmonic2"),
                "gradient_corr": ed_mean["gradient_corr"],
                "gradient_mag_ratio": ed_mean["gradient_mag_ratio"],
            },
        }

    out = {
        "no_fill_prior_up_to_9_frames": {
            "note": "temporal mean prior over up to 9 frames; static low-photon reference only"
        },
        "alpha": alpha, "read_var": rvar, "dark_offset_norm": dark_offset_norm,
        "norm_stats": stats,
        "reference": {
            "period_peak_ratio_primary_frame_mean": ref_sp_frames["period_peak_ratio_primary"],
            "period_peak_ratio_harmonic2_frame_mean": ref_sp_frames["period_peak_ratio_harmonic2"],
        },
        "methods": {
            "I0_interp": metrics(i0),
            "No_fill_prior": metrics(prior),
            "Hard_DC": metrics(hard_np),
            "PG_DC_fixed": metrics(pg_np),
        },
    }
    return out


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sqh-root", type=Path, default=paths["data"] / "00_existing_local/mpm_3p_sqh")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_02_sqh_metrics.json")
    ap.add_argument("--out-md", type=Path, default=paths["reports"] / "r4_20261223/r4_02_sqh_metrics.md")
    ap.add_argument("--n-frames", type=int, default=64)
    ap.add_argument("--ky", type=int, default=4)
    args = ap.parse_args(argv)
    payload = {"schema": "spur_mpm_v2_r4_02_sqh_v1", "ky": args.ky, "n_frames": args.n_frames, "recordings": {}}
    lines = ["# R4-02 SQH 结构指标重算（ky=4, 真实静态低光 3P）", "",
             "- 诚实边界：SQH 为静态低光 3P 神经元/细胞录像（`CellVideo 1`）；No-fill 先验使用最多 9 帧时间平均；不代表动态低光功能实验。",
             f"- 逐帧 Y 轴 FFT 采样周期谐波峰（主峰 1/ky 与二次谐波 2/ky）跨帧平均；逐帧边缘保持跨帧平均；另单列时间平均图指标（PSIS 时间平均会抵消周期条纹，不可用于周期峰）。",
             f"- ky={args.ky}, n_frames={args.n_frames}", "",
             "| Recording | Method | PSNR | Missing PSNR | Period-peak(1/ky) | Period-peak(2/ky) | Grad corr (frame mean) | Grad mag ratio (frame mean) | Mean-img period-peak(1/ky) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, fname in SQH_FILES:
        p = args.sqh_root / fname
        if not p.exists():
            continue
        arr = tifffile.imread(p)
        if arr.ndim == 2:
            continue
        res = analyse_recording(arr, ky=int(args.ky), n_frames=int(args.n_frames))
        payload["recordings"][name] = res
        for method, m in res["methods"].items():
            lines.append(
                f"| {name} | {method} | {m['psnr']:.3f} | {m['psnr_missing']:.3f} | "
                f"{m['period_peak_ratio_primary_frame_mean']:.2f} | {m['period_peak_ratio_harmonic2_frame_mean']:.2f} | "
                f"{m['gradient_corr_frame_mean']:.4f} | {m['gradient_mag_ratio_frame_mean']:.4f} | "
                f"{(m['temporal_mean_image']['period_peak_ratio_primary'] or float('nan')):.2f} |"
            )
    assert_v2_writable_path(args.out_json.parent).mkdir(parents=True, exist_ok=True)
    save_json(assert_v2_writable_path(args.out_json), payload)
    args.out_md.write_text("\n".join(lines) + "\n")
    print("wrote", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
