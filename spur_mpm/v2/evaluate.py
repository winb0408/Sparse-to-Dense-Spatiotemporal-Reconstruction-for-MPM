"""Unified SPUR-MPM v2 evaluator: tiled full-volume/movie inference, baselines, and calibration.

Supports:
- Overlap-tile inference along axis 0 (Z or T) with smooth cosine blending and
  preserved global ``axis0_offset`` (exact PSIS / Staggered-YZ phase alignment!)
- Single-model and Deep Ensemble (M >= 1) inference with aleatoric/epistemic split
- Built-in mandatory ``I0`` and ``I0 + opt Gaussian`` null-hypothesis baselines
- Full structural (Phase 1) and functional calcium (Phase 2) + U-Calib (Phase 3) evaluation
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.metrics.functional import evaluate_functional_movie
from spur_mpm.v2.metrics.image import evaluate_image_metrics
from spur_mpm.v2.metrics.topology import (
    depth_stratified_metrics,
    evaluate_mask_topology,
    segment_reference_anchored,
    spine_detection_f1,
)
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    fit_gaussian_null_sigma,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.calibration import (
    ConformalCalibration,
    evaluate_uncertainty_calibration,
    fit_split_conformal,
)
from spur_mpm.v2.uncertainty.ensemble import aggregate_deep_ensemble

__all__ = [
    "infer_tiled_axis0",
    "infer_ensemble_axis0",
    "evaluate_structural_pair",
    "evaluate_functional_pair",
]


def _blend_weights_1d(length: int) -> np.ndarray:
    if length <= 2:
        return np.ones(length, dtype=np.float32)
    t = np.linspace(0.0, np.pi, length, dtype=np.float32)
    # Raised cosine with floor 0.1 so edge tiles never produce division by zero
    return (0.1 + 0.9 * np.sin(t)).astype(np.float32)


@torch.no_grad()
def infer_tiled_axis0(
    model: torch.nn.Module,
    volume: np.ndarray,
    spec: SamplingSpecV2,
    device: torch.device,
    *,
    window_d: int = 32,
    overlap_d: int = 8,
    tile_xy: int | None = None,
    overlap_xy: int = 32,
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    amp: bool = True,
    alpha_override: float | torch.Tensor | None = None,
    read_var_override: float | torch.Tensor | None = None,
    precomputed_inputs: dict[str, np.ndarray] | None = None,
    dark_offset_norm: float | torch.Tensor = 0.0,
    return_pre_dc: bool = False,
) -> dict[str, np.ndarray]:
    """Run overlap-tiled inference along Z (structural) or T (functional) on a full 3D array.

    When ``tile_xy`` is set, also tiles along Y and X with smooth raised-cosine
    blending so large 512x512 functional clips keep full ``window_d=64`` temporal
    context within bounded GPU VRAM.

    R5/Q0 (Fix I / M1 support): when ``return_pre_dc=True`` the output also
    contains the identically tiled/blended **pre-fusion** ``mu_raw`` and
    ``var_prior`` (model prior before PG-DC fusion), so ``M1`` can switch
    ``none / hard / soft`` fusion on the SAME predictions under one definition.
    """
    model.eval()
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D (Z/T, Y, X) volume, got {vol.shape}")
    d_tot, h, w = vol.shape
    dz, dy, _ = voxel_um

    if precomputed_inputs is not None:
        full_mask = precomputed_inputs["mask"]
        full_y_obs = precomputed_inputs["y_obs"]
        full_i0 = precomputed_inputs["i0"]
        full_dist = precomputed_inputs.get("dist", precomputed_inputs.get("dist_map"))
        if full_dist is None:
            raise KeyError("precomputed_inputs must provide 'dist' or 'dist_map'")
        if "dark_offset_norm" in precomputed_inputs:
            dark_offset_norm = precomputed_inputs["dark_offset_norm"]
    else:
        full_mask = generate_mask((d_tot, h, w), spec, axis0_offset=0)
        full_y_obs = apply_mask(vol, full_mask)
        full_i0 = interpolate_sparse(full_y_obs, full_mask, axes=spec.axes)
        if spec.axes == "ZYX":
            # R4-03 frozen protocol scale: same value for A (static ky=2,kz=2),
            # B (static ky=4,kz=1) and C (staggered_yz ky=2,kz=2) at 25% budget.
            norm_scale = max(2.0 * float(dy), 2.0 * float(dz), 1e-3)
            full_dist = distance_to_observed(full_mask, axes="ZYX", sampling_dy_dz=(dz, dy), normalize_by=norm_scale)
        else:
            full_dist = distance_to_observed(
                full_mask,
                axes="TYX",
                sampling_dy_dz=(1.0, dy),
                normalize_by=max(float(spec.ky) * dy, 1e-3),
            )

    model_has_pre_dc = hasattr(model, "pg_dc")
    want_pre = bool(return_pre_dc or model_has_pre_dc)

    def _tile_starts(total: int, tile: int, overlap: int) -> tuple[int, list[int]]:
        t = min(int(tile), total)
        if t >= total:
            return total, [0]
        stride = max(1, t - int(overlap))
        st = list(range(0, max(1, total - t + 1), stride))
        if st[-1] + t < total:
            st.append(total - t)
        return t, st

    win, d_starts = _tile_starts(d_tot, window_d, overlap_d)
    if tile_xy is not None and (tile_xy < h or tile_xy < w):
        ty, y_starts = _tile_starts(h, tile_xy, overlap_xy)
        tx, x_starts = _tile_starts(w, tile_xy, overlap_xy)
        spatial_tiled = True
    else:
        ty, y_starts = h, [0]
        tx, x_starts = w, [0]
        spatial_tiled = False

    acc_dtype = np.float32 if vol.size > 100_000_000 else np.float64
    mu_acc = np.zeros((d_tot, h, w), dtype=acc_dtype)
    var_acc = np.zeros((d_tot, h, w), dtype=acc_dtype)
    w_acc = np.zeros((d_tot, h, w) if spatial_tiled else (d_tot, 1, 1), dtype=acc_dtype)
    mu_raw_acc = np.zeros((d_tot, h, w), dtype=acc_dtype)
    var_prior_acc = np.zeros((d_tot, h, w), dtype=acc_dtype)
    log_aniso = float(np.log(max(dz, 1e-4) / max(dy, 1e-4)))

    bw_d = _blend_weights_1d(win)[:, None, None]
    bw_y = _blend_weights_1d(ty)[None, :, None] if spatial_tiled else None
    bw_x = _blend_weights_1d(tx)[None, None, :] if spatial_tiled else None
    bw_3d = (bw_d * bw_y * bw_x).astype(acc_dtype) if spatial_tiled else bw_d.astype(acc_dtype)

    p_dtype = next(model.parameters()).dtype
    for d0 in d_starts:
        d1 = d0 + win
        sl_d = slice(d0, d1)
        cond_t = None
        if spec.axes == "ZYX":
            z_coords = (np.arange(d0, d1, dtype=np.float32)) / float(max(1, d_tot - 1))
            cond_np = np.stack([np.full(win, log_aniso, dtype=np.float32), z_coords], axis=0)
            cond_t = torch.from_numpy(cond_np[None]).to(device=device, dtype=p_dtype)

        use_autocast = amp and device.type == "cuda" and p_dtype == torch.float32
        ac_dtype = (
            torch.bfloat16
            if (use_autocast and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        for y0 in y_starts:
            y1 = y0 + ty
            sl_y = slice(y0, y1)
            for x0 in x_starts:
                x1 = x0 + tx
                sl_x = slice(x0, x1)
                sl = (sl_d, sl_y, sl_x)
                y_t = torch.from_numpy(np.ascontiguousarray(full_y_obs[sl])[None, None]).to(device=device, dtype=p_dtype)
                m_t = torch.from_numpy(np.ascontiguousarray(full_mask[sl], dtype=np.float32)[None, None]).to(device=device, dtype=p_dtype)
                i0_t = torch.from_numpy(np.ascontiguousarray(full_i0[sl])[None, None]).to(device=device, dtype=p_dtype)
                dist_t = torch.from_numpy(np.ascontiguousarray(full_dist[sl])[None, None]).to(device=device, dtype=p_dtype)

                with torch.autocast(device_type=device.type, dtype=ac_dtype, enabled=use_autocast):
                    out = model(
                        y_t, m_t, i0_t, dist_t, cond=cond_t,
                        alpha_override=alpha_override,
                        read_var_override=read_var_override,
                        dark_offset_norm=dark_offset_norm,
                    )

                mu_tile = out["mu"].float().squeeze(0).squeeze(0).cpu().numpy()
                var_tile = out["var"].float().squeeze(0).squeeze(0).cpu().numpy()

                mu_acc[sl] += mu_tile * bw_3d
                var_acc[sl] += var_tile * bw_3d
                if want_pre:
                    if "mu_raw" in out:
                        mu_raw_acc[sl] += out["mu_raw"].float().squeeze(0).squeeze(0).cpu().numpy() * bw_3d
                        if "var_prior" in out:
                            vp = out["var_prior"].float().squeeze(0).squeeze(0).cpu().numpy()
                        elif "log_var_prior" in out:
                            vp = torch.exp(out["log_var_prior"].float().clamp(-12.0, 6.0)).squeeze(0).squeeze(0).cpu().numpy()
                        else:
                            vp = np.exp(np.clip(out.get("log_var", torch.zeros_like(out["mu"])).float().squeeze(0).squeeze(0).cpu().numpy(), -12.0, 6.0))
                        var_prior_acc[sl] += vp * bw_3d
                    else:
                        mu_raw_acc[sl] += mu_tile * bw_3d
                        var_prior_acc[sl] += var_tile * bw_3d
                if spatial_tiled:
                    w_acc[sl] += bw_3d
        if not spatial_tiled:
            w_acc[sl_d] += bw_3d

    mu_full = (mu_acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
    var_full = (var_acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
    result = {
        "mu": mu_full,
        "var": var_full,
        "i0": full_i0,
        "mask": full_mask,
        "y_obs": full_y_obs,
    }
    if want_pre:
        result["mu_raw"] = (mu_raw_acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
        result["var_prior"] = (var_prior_acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
    return result


def infer_ensemble_axis0(
    models: list[torch.nn.Module],
    volume: np.ndarray,
    spec: SamplingSpecV2,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, np.ndarray]:
    """Run tiled inference across M >= 1 ensemble members and decompose uncertainty."""
    if not models:
        raise ValueError("models list must be non-empty")
    means, aleas = [], []
    meta_out: dict[str, np.ndarray] = {}
    for m in models:
        res = infer_tiled_axis0(m, volume, spec, device, **kwargs)
        means.append(res["mu"])
        aleas.append(res["var"])
        meta_out = res
    agg = aggregate_deep_ensemble(means, aleas)
    return {
        "mu": agg["mean"],
        "var_alea": agg["var_alea"],
        "var_epi": agg["var_epi"],
        "var": agg["var_total"],
        "std": agg["std_total"],
        "member_means": np.stack(means, axis=0),
        "member_vars": np.stack(aleas, axis=0),
        "i0": meta_out["i0"],
        "mask": meta_out["mask"],
    }


def evaluate_structural_pair(
    pred_mu: np.ndarray,
    pred_var: np.ndarray | None,
    ref_vol: np.ndarray,
    obs_mask: np.ndarray,
    i0_vol: np.ndarray,
    *,
    gt_mask: np.ndarray | None = None,
    gt_spine_mask: np.ndarray | None = None,
    pred_spine_mask: np.ndarray | None = None,
    gauss_sigma: tuple[float, float, float] | None = None,
    voxel_um: tuple[float, float, float] = (5.0, 0.98, 0.98),
    calib: ConformalCalibration | None = None,
    data_range: float = 1.0,
    include_i0: bool = True,
    include_depth_profile: bool = True,
) -> dict[str, Any]:
    """Complete Phase 1 structural evaluation comparing model vs I0 vs I0+Gauss."""
    results: dict[str, Any] = {}

    candidates: dict[str, np.ndarray] = {}
    if include_i0:
        candidates["i0"] = i0_vol
    candidates["model"] = pred_mu
    if gauss_sigma is not None:
        candidates["i0_gauss"] = gaussian_smooth_baseline(i0_vol, gauss_sigma)

    pm_mod = gm_mod = None
    for label_name, arr in candidates.items():
        m_dict = evaluate_image_metrics(arr, ref_vol, obs_mask=obs_mask, data_range=data_range)
        pm, gm = segment_reference_anchored(arr, ref_vol, gt_mask=gt_mask)
        m_dict.update(evaluate_mask_topology(pm, gm, voxel_um=voxel_um))
        if label_name == "model":
            pm_mod, gm_mod = pm, gm
            if gt_spine_mask is not None and pred_spine_mask is not None:
                m_dict.update(spine_detection_f1(pred_spine_mask, gt_spine_mask))
        results[label_name] = m_dict

    # Depth-stratified curve for model (reusing already-computed masks!)
    if include_depth_profile and pm_mod is not None and gm_mod is not None:
        results["model_depth_profile"] = depth_stratified_metrics(
            pred_mu,
            ref_vol,
            obs_mask=obs_mask,
            pred_mask=pm_mod,
            gt_mask=gm_mod,
            z_step_um=voxel_um[0],
            voxel_um=voxel_um,
            data_range=data_range,
        )

    if pred_var is not None:
        miss = ~np.asarray(obs_mask, dtype=bool)
        results["uncertainty_full"] = evaluate_uncertainty_calibration(
            pred_mu, pred_var, ref_vol, calib=calib
        )
        if miss.any():
            results["uncertainty_missing"] = evaluate_uncertainty_calibration(
                pred_mu, pred_var, ref_vol, calib=calib, mask=miss
            )

    return results


def evaluate_functional_pair(
    pred_mu: np.ndarray,
    pred_var: np.ndarray | None,
    gt_movie: np.ndarray,
    obs_mask: np.ndarray,
    i0_movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    pixel_um: float = 1.0,
    fps_hz: float = 30.0,
    near_radius_um: float = 30.0,
    calib: ConformalCalibration | None = None,
    data_range: float = 1.0,
) -> dict[str, Any]:
    """Complete Phase 2 functional calcium evaluation comparing model vs I0."""
    out: dict[str, Any] = {
        "i0": evaluate_functional_movie(
            i0_movie,
            gt_movie,
            roi_masks,
            obs_mask=obs_mask,
            pixel_um=pixel_um,
            fps_hz=fps_hz,
            near_radius_um=near_radius_um,
            data_range=data_range,
        ),
        "model": evaluate_functional_movie(
            pred_mu,
            gt_movie,
            roi_masks,
            obs_mask=obs_mask,
            pixel_um=pixel_um,
            fps_hz=fps_hz,
            near_radius_um=near_radius_um,
            data_range=data_range,
        ),
    }
    if pred_var is not None:
        out["uncertainty_full"] = evaluate_uncertainty_calibration(
            pred_mu, pred_var, gt_movie, calib=calib
        )
    return out
