"""Evaluate Issue #6 Neurofinder Wave 1 on Protocol S1.

The evaluator reports waveform/ΔF/F fidelity, peak attenuation, delay, event
F1, near-neighbor correlation shift, three CNR families, and ROI confidence
coverage.  CNR ROI subsets are loaded from the reference-only cache manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.func_dataset import (
    estimate_obs_noise_blind,
    estimate_obs_noise_calibrated,
    fit_movie_obs_norm,
    load_func_records,
    simulate_low_photon_movie,
)
from spur_mpm.v2.data.io import apply_robust_norm, read_neurofinder_rois
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.cnr import (
    compute_neurofinder_cnr,
    precompute_neurofinder_cnr_geometry,
    reference_peak_frames,
)
from spur_mpm.v2.metrics.functional import (
    _extract_physical_roi_traces,
    build_raw_adu_reference_catalog,
    compute_dff,
    compute_dff_with_floor,
    detect_calcium_transients,
    detect_catalog_events,
    evaluate_functional_movie,
    evaluate_single_neuron_traces,
    evaluate_traces_against_frozen_catalog,
    extract_roi_traces,
    f0_floor_for,
    match_events,
    match_events_optimal,
    to_physical_positive_fluorescence,
)
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.calibration import fit_split_conformal, risk_coverage_curve

ALL_ARMS: tuple[str, ...] = (
    "I0_static",
    "I0_linear_psis",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "Dense_self_check",
    "iris_static_ky4",
    "unet3d_l1_static_ky4",
    "unet3d_l1_psis_ky4",
    "ad_recon_func_static_ky4",
    "ad_recon_func_psis_ky4",
    "ad_recon_func_psis_ky4_s0",
    "ad_recon_func_psis_ky4_s0_last",
    "no_funcloss",
    "no_anat_gate",
    "no_anchor",
    "hard_dc",
    "no_dc",
    "lp6x_unet3d_l1_psis",
    "lp6x_ad_recon_pg_dc",
    "lp6x_ad_recon_hard_dc",
    "lp6x_ad_recon_no_dc",
    "r4_05_mixed_ad_recon_pg_dc",
    "r4_05_mixed_ad_recon_pg_dc_last",
    # R5_20261225 three-training programme (T0 corrected / T1 control / T2 full).
    "r5_t0_corrected",
    "r5_t0_corrected_last",
    "r5_t1_control",
    "r5_t1_control_last",
    "r5_t2_full",
    "r5_t2_full_last",
    "r5_t2_full_static",
    # R6_20261228 paired re-training programme (T1R control / T2R full).
    "r6_t1r_control",
    "r6_t1r_control_last",
    "r6_t2r_full",
    "r6_t2r_full_last",
    "r6_t2r_full_static",
)

ANALYTIC_ARMS: frozenset[str] = frozenset({
    "I0_static",
    "I0_linear_psis",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "Dense_self_check",
})

# Analytic arms whose own real spec is the PSIS mask (as opposed to ``static``).
PSIS_ANALYTIC_ARMS: frozenset[str] = frozenset({
    "I0_linear_psis",
    "I0_psis_st",
    "I0_gauss_psis",
    "Dense_self_check",
})

# R5 neural arms evaluated at BOTH 1x and 6x (never filtered by ``TRACK_A_ARMS``).
R5_NEURAL_ARMS: frozenset[str] = frozenset({
    "r5_t0_corrected",
    "r5_t0_corrected_last",
    "r5_t1_control",
    "r5_t1_control_last",
    "r5_t2_full",
    "r5_t2_full_last",
    "r5_t2_full_static",
    "r6_t1r_control",
    "r6_t1r_control_last",
    "r6_t2r_full",
    "r6_t2r_full_last",
    "r6_t2r_full_static",
})

# Arms that MUST use the ``static`` sampling spec (mask + norm + noise + dist)
# even when their checkpoint was trained with PSIS.  ``P1`` sampling control.
STATIC_SPEC_ARMS: frozenset[str] = frozenset({
    "I0_static",
    "I0_gauss_static",
    "r5_t2_full_static",
    "r6_t2r_full_static",
})

# R5 run registry: arm -> (run directory name, checkpoint file, forced static spec).
_R5_ARM_REGISTRY: dict[str, tuple[str, str, bool]] = {
    "r5_t0_corrected": ("r5_t0_corrected_ad_recon_pg_dc__s0", "best.pt", False),
    "r5_t0_corrected_last": ("r5_t0_corrected_ad_recon_pg_dc__s0", "last.pt", False),
    "r5_t1_control": ("r5_t1_control__s0", "best.pt", False),
    "r5_t1_control_last": ("r5_t1_control__s0", "last.pt", False),
    "r5_t2_full": ("r5_t2_full__s0", "best.pt", False),
    "r5_t2_full_last": ("r5_t2_full__s0", "last.pt", False),
    # Same T2 best.pt weights, but evaluated on the static mask with static-only
    # normalization / blind noise / distance statistics (P1 sampling control).
    "r5_t2_full_static": ("r5_t2_full__s0", "best.pt", True),
}

# R6 run registry: arm -> (run directory name, checkpoint file, forced static spec).
_R6_ARM_REGISTRY: dict[str, tuple[str, str, bool]] = {
    "r6_t1r_control": ("r6_t1r_control__s0", "best.pt", False),
    "r6_t1r_control_last": ("r6_t1r_control__s0", "last.pt", False),
    "r6_t2r_full": ("r6_t2r_full__s0", "best.pt", False),
    "r6_t2r_full_last": ("r6_t2r_full__s0", "last.pt", False),
    "r6_t2r_full_static": ("r6_t2r_full__s0", "best.pt", True),
}

TRACK_A_ARMS: frozenset[str] = frozenset({
    "iris_static_ky4",
    "unet3d_l1_static_ky4",
    "unet3d_l1_psis_ky4",
    "ad_recon_func_static_ky4",
    "no_funcloss",
    "no_anat_gate",
    "no_anchor",
    "hard_dc",
    "no_dc",
})


def _checkpoint_dist_map_mode(cfg: dict[str, Any]) -> str | None:
    """Read the checkpoint's declared training distance-map convention.

    T0 (R4-05 corrected rerun) trains with ``normalized``; T1/T2 train with
    ``physical_um``.  ``sampling:`` takes priority over ``data:`` (train.py
    contract).  Returns ``None`` when the checkpoint does not declare it (all
    pre-R5 R4 weights), so the caller keeps the CLI default for those.
    """
    if not isinstance(cfg, dict):
        return None
    for section in ("sampling", "data"):
        sec = cfg.get(section)
        if isinstance(sec, dict) and sec.get("dist_map_mode") is not None:
            mode = str(sec.get("dist_map_mode"))
            return mode if mode in ("normalized", "physical_um") else None
    return None


def _checkpoint_ky_choices(cfg: dict[str, Any]) -> list[int]:
    """Read multi-ky training choices (``sampling:`` priority, ``data:`` fallback)."""
    if not isinstance(cfg, dict):
        return []
    for section in ("sampling", "data"):
        sec = cfg.get(section)
        if isinstance(sec, dict) and sec.get("ky_choices"):
            return [int(v) for v in sec["ky_choices"]]
    return []


def _load_model(path: Path) -> torch.nn.Module:
    # Keep all checkpoint weights on host RAM; only one model is resident on
    # the selected GPU during a tiled inference pass.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    model = build_v2_model(cfg).to("cpu").float().eval()
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    # Deterministic derived buffer added in R5-Q0 (identical to temporal_kernel when exclude_center=False).
    bad_missing = [k for k in missing if k != "anchor.loo_kernel"]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Error(s) in loading state_dict for {model.__class__.__name__} ({path}): "
            f"missing={bad_missing}, unexpected={unexpected}"
        )
    model._spur_sampling_cfg = dict(cfg.get("sampling", {}))  # type: ignore[attr-defined]
    # R5: per-checkpoint inference contract (dist_map_mode + multi-ky support).
    model._spur_dist_map_mode = _checkpoint_dist_map_mode(cfg)  # type: ignore[attr-defined]
    model._spur_multi_ky = bool(_checkpoint_ky_choices(cfg))  # type: ignore[attr-defined]
    model._spur_ky_choices = _checkpoint_ky_choices(cfg)  # type: ignore[attr-defined]
    model._spur_anchor_version = str(((cfg.get("model") or {}).get("anchor_version")) or "")  # type: ignore[attr-defined]
    return model


def _model_dist_map_mode(model: torch.nn.Module, default: str = "normalized") -> str:
    mode = getattr(model, "_spur_dist_map_mode", None)
    return str(mode) if mode in ("normalized", "physical_um") else str(default)


def _model_is_multi_ky(model: torch.nn.Module) -> bool:
    return bool(getattr(model, "_spur_multi_ky", False))


def _arm_dist_map_mode(models: list[torch.nn.Module], default: str = "normalized") -> str:
    """Effective distance-map mode for an arm (first model's checkpoint contract)."""
    if not models:
        return str(default)
    return _model_dist_map_mode(models[0], default)


def _model_anchor_version(model: torch.nn.Module, default: str = "") -> str:
    """Declared R6 anchor version ('' for R5/legacy checkpoints to keep old cache keys)."""
    av = getattr(model, "_spur_anchor_version", None)
    return str(av) if av is not None else str(default)


def _arm_anchor_version(models: list[torch.nn.Module], default: str = "") -> str:
    if not models:
        return str(default)
    return _model_anchor_version(models[0], default=default)


def _model_spec(model: torch.nn.Module) -> SamplingSpecV2:
    cfg = getattr(model, "_spur_sampling_cfg", {})
    return SamplingSpecV2.from_dict({
        "axes": str(cfg.get("axes", "TYX")),
        "pattern": str(cfg.get("pattern", "psis")),
        "ky": int(cfg.get("ky", 4)),
        "kz": int(cfg.get("kz", 1)),
        "phase_y": int(cfg.get("phase_y", 0)),
        "phase_order": cfg.get("phase_order"),
        "cycle_start": int(cfg.get("cycle_start", 0)),
    })


def _spec_for_spec(cfg: dict[str, Any]) -> SamplingSpecV2:
    """Build a SamplingSpecV2 from a cfg['sampling'] dict (all R5 fields)."""
    return SamplingSpecV2.from_dict(cfg)


def _dist_map_for_mask(
    mask: np.ndarray,
    spec: SamplingSpecV2,
    pixel_um: float,
    *,
    dist_map_mode: str = "normalized",
) -> np.ndarray:
    """Shared TYX distance-to-observed map builder (R5 physical vs normalized)."""
    if dist_map_mode == "physical_um":
        return distance_to_observed(
            mask,
            axes="TYX",
            sampling_dy_dz=(1.0, float(pixel_um)),
            normalize_by_stride=False,
            fixed_scale_um=10.0,
        )
    return distance_to_observed(
        mask,
        axes="TYX",
        sampling_dy_dz=(1.0, float(pixel_um)),
        normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3),
    )


def _norm_clip_and_zero(
    degraded_raw: np.ndarray,
    mask: np.ndarray,
    st: dict[str, float],
) -> np.ndarray:
    """Normalize degraded raw ADU to normalized units, then RE-ZERO unobserved pixels.

    Fix G: clipping to [-0.2, 4.0] can lift an unobserved 0.0 to -0.2; observed
    pixels only are kept in the normalized input stream.
    """
    y_obs_raw = np.where(mask, degraded_raw, np.float32(0.0))
    n_clip = apply_robust_norm(y_obs_raw, st, clip_min=-0.2, clip_max=4.0)
    return np.where(mask, n_clip, np.float32(0.0)).astype(np.float32, copy=False)


def _prepare_sparse_inputs(
    movie: np.ndarray,
    spec: SamplingSpecV2,
    pixel_um: float,
    *,
    dist_map_mode: str = "normalized",
) -> dict[str, np.ndarray]:
    vol = np.asarray(movie, dtype=np.float32)
    mask = generate_mask(vol.shape, spec, axis0_offset=0)
    y_obs = apply_mask(vol, mask)
    i0 = interpolate_sparse(y_obs, mask, axes=spec.axes)
    dist = _dist_map_for_mask(mask, spec, pixel_um, dist_map_mode=dist_map_mode)
    return {"mask": mask, "y_obs": y_obs, "i0": i0, "dist": dist}


def _infer_models(
    models: list[torch.nn.Module],
    movie: np.ndarray,
    device: torch.device,
    *,
    window_d: int = 64,
    overlap_d: int = 16,
    tile_xy: int | None = 192,
    overlap_xy: int = 32,
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    alpha_override: float | None = None,
    read_var_override: float | None = None,
    precomputed_inputs: dict[str, np.ndarray] | None = None,
    return_pre_dc: bool = False,
    extra_fusion_modes: tuple[str, ...] | list[str] | None = None,
    fixed_blend_weight: float = 0.5,
) -> dict[str, np.ndarray]:
    outputs = []
    for model in models:
        spec = _model_spec(model)
        model.to(device)
        try:
            outputs.append(
                infer_tiled_axis0(
                    model,
                    movie,
                    spec,
                    device,
                    window_d=window_d,
                    overlap_d=overlap_d,
                    tile_xy=tile_xy,
                    overlap_xy=overlap_xy,
                    voxel_um=voxel_um,
                    amp=True,
                    alpha_override=alpha_override,
                    read_var_override=read_var_override,
                    precomputed_inputs=precomputed_inputs,
                    return_pre_dc=return_pre_dc,
                    extra_fusion_modes=extra_fusion_modes,
                    fixed_blend_weight=fixed_blend_weight,
                )
            )
        finally:
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len(outputs) == 1:
        res = {
            "mu": outputs[0]["mu"].astype(np.float32, copy=False),
            "var": np.maximum(outputs[0]["var"], 1e-8).astype(np.float32, copy=False),
            "i0": outputs[0]["i0"],
            "mask": outputs[0]["mask"],
        }
        if "mu_raw" in outputs[0]:
            res["mu_raw"] = outputs[0]["mu_raw"].astype(np.float32, copy=False)
            res["var_prior"] = np.maximum(outputs[0]["var_prior"], 1e-8).astype(np.float32, copy=False)
        if "fusion_volumes" in outputs[0]:
            res["fusion_volumes"] = outputs[0]["fusion_volumes"]
        return res
    mus = np.stack([o["mu"] for o in outputs], axis=0)
    vars_ = np.stack([o["var"] for o in outputs], axis=0)
    mu = np.mean(mus, axis=0)
    var = np.mean(vars_ + mus * mus, axis=0) - mu * mu
    res = {
        "mu": mu.astype(np.float32),
        "var": np.maximum(var, 1e-8).astype(np.float32),
        "i0": outputs[0]["i0"],
        "mask": outputs[0]["mask"],
    }
    if "mu_raw" in outputs[0]:
        rawm = np.stack([o["mu_raw"] for o in outputs], axis=0)
        res["mu_raw"] = rawm.mean(axis=0).astype(np.float32)
        if "var_prior" in outputs[0]:
            res["var_prior"] = np.stack([o["var_prior"] for o in outputs], axis=0).mean(axis=0).astype(np.float32)
    return res


def _load_raw_source(
    rec: dict[str, Any],
    noise_stats: dict[str, dict[str, float]],
    *,
    max_frames: int = 0,
    frame_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return (raw_native_movie, reference_movie, detector_noise_metadata) slice.

    ``reference_movie`` is the clean dense ground truth used ONLY for scoring
    and for the simulator path.  It is never passed to observation-only
    fitting functions (R4-01 P0-1).
    """
    rec_copy = dict(rec)
    rec_copy.setdefault("noise_params", dict(noise_stats.get(str(rec["sample_id"]), {})))
    raw_path = rec_copy.get("raw_noisy")
    if raw_path is None:
        raw_path = rec_copy.get("noisy_path", rec_copy.get("noisy_array"))
    if isinstance(raw_path, np.ndarray):
        raw = raw_path
    else:
        raw = np.load(raw_path, mmap_mode="r") if str(raw_path).endswith(".npy") else None
        if raw is None:
            from spur_mpm.v2.data.io import read_volume
            raw = read_volume(str(raw_path))[0]
    sl = slice(frame_start, frame_start + max_frames) if max_frames > 0 else slice(frame_start, None)
    raw_arr = np.asarray(raw[sl], dtype=np.float32)
    clean_path = rec_copy.get("clean_path")
    same = (clean_path is None) or (str(clean_path) == str(raw_path)) or ("clean_array" in rec_copy and rec_copy.get("clean_array") is not None and np.shares_memory(np.asarray(rec_copy.get("clean_array")), np.asarray(rec_copy.get("noisy_array"))))
    if same:
        ref_arr = raw_arr
    else:
        if isinstance(rec_copy.get("clean_array"), np.ndarray):
            ref_arr = np.asarray(rec_copy["clean_array"][sl], dtype=np.float32)
        else:
            cref = np.load(clean_path, mmap_mode="r") if str(clean_path).endswith(".npy") else None
            if cref is None:
                from spur_mpm.v2.data.io import read_volume
                cref = read_volume(str(clean_path))[0]
            ref_arr = np.asarray(cref[sl], dtype=np.float32)
    return raw_arr, ref_arr, dict(rec_copy.get("noise_params", {}))


def _degrade_raw(
    raw_native: np.ndarray,
    params: dict[str, float],
    factor: float,
    *,
    seed: int = 20261209,
) -> np.ndarray:
    """Simulator path: produce degraded raw ADU using known detector parameters."""
    if float(factor) == 1.0:
        return raw_native.astype(np.float32, copy=True)
    out, _ = simulate_low_photon_movie(
        raw_native,
        photon_reduction=float(factor),
        alpha_adu=float(params.get("alpha_adu", 1.0)),
        read_var_adu=float(params.get("read_var_adu", 1.0)),
        dark_pedestal_b0=float(params.get("dark_pedestal_b0", 0.0)),
        seed=int(seed),
    )
    return out.astype(np.float32, copy=False)


def _prepare_obs_only_degraded_inputs(
    rec: dict[str, Any],
    degraded_raw: np.ndarray,
    spec: SamplingSpecV2,
    pixel_um: float,
    *,
    factor: float,
    noise_estimation: str = "blind_obs",
    black_border: int = 16,
    noise_seed: int = 20261209,
    dist_map_mode: str = "normalized",
    dark_b0_mode: str = "border_p1",
) -> dict[str, Any]:
    """R4-01 P0-1 unified obs-only pipeline.

    Order is strict: (1) deterministic sparse mask on the degraded observation,
    (2) ``norm_stats`` fitted ONLY from pixels with ``mask=1`` of this degraded
    segment, (3) ``(alpha, read_var)`` estimated either blind from the degraded
    observed pixels (default) or from independent instrument calibration
    metadata propagated with the same obs-only normalisation.  No dense
    reference pixel is read anywhere here.

    R5/Q0: unobserved pixels are re-zeroed AFTER normalization (Fix G) and the
    distance map honours ``dist_map_mode`` (normalized vs physical_um).
    """
    mask = generate_mask(degraded_raw.shape, spec, axis0_offset=0)
    st = fit_movie_obs_norm(
        degraded_raw, obs_mask=mask, black_border=black_border, dark_b0_mode=dark_b0_mode,
    )
    y_obs_raw = np.where(mask, degraded_raw, np.float32(0.0))
    rec_for_noise = dict(rec)
    rec_for_noise["norm_stats"] = st
    if noise_estimation == "calibrated_metadata":
        est = estimate_obs_noise_calibrated(rec_for_noise, photon_reduction=float(factor))
    else:
        est = estimate_obs_noise_blind(y_obs_raw, mask, st)
    norm_f = _norm_clip_and_zero(degraded_raw, mask, st)
    i0 = interpolate_sparse(norm_f, mask, axes=spec.axes)
    dist = _dist_map_for_mask(mask, spec, pixel_um, dist_map_mode=dist_map_mode)
    dark_offset = float((float(st["offset"]) - float(st["dark_b0"])) / max(float(st["scale"]), 1e-6))
    return {
        "mask": mask,
        "y_obs": norm_f,
        "i0": i0,
        "dist": dist,
        "norm_stats": st,
        "alpha_override": float(est["alpha"]),
        "read_var_override": float(est["read_var"]),
        "dark_offset_norm": dark_offset,
        "noise_source": str(est.get("source", "blind_obs")),
        "noise_fallback": float(est.get("fallback", 0.0)),
        "noise_fallback_reason": str(est.get("fallback_reason", "")),
        "source": str(est.get("source", "blind_obs")),
        "fallback": float(est.get("fallback", 0.0)),
        "spec_tag": spec.tag,
        "ky": int(spec.ky),
        "pattern": str(spec.pattern),
    }


def _raw_norm_movie(
    rec: dict[str, Any],
    noise_stats: dict[str, dict[str, float]],
    *,
    max_frames: int = 0,
    frame_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    """Legacy dense-reference view kept only for scoring/compatibility diagnostics.

    R4-01 P0-1: this function MUST NOT be used to derive observation-side
    normalization/noise parameters for any evaluation arm.  It returns the
    dense reference normalized for error scoring (metrics only).
    """
    raw, ref, params = _load_raw_source(rec, noise_stats, max_frames=max_frames, frame_start=frame_start)
    st = fit_movie_obs_norm(raw, obs_mask=None, black_border=16)
    normalized = apply_robust_norm(raw, st, clip_min=-0.2, clip_max=4.0)
    return raw, normalized, st, params


def _norm_movie(rec: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    _, normalized, stats, _ = _raw_norm_movie(rec, {})
    return normalized, stats


def _pg_overrides(params: dict[str, float], stats: dict[str, float], factor: float) -> tuple[float | None, float | None]:
    if not params:
        return None, None
    scale = max(float(stats.get("scale", 1.0)), 1e-6)
    f = float(factor)
    return (
        float(params.get("alpha_adu", 1.0)) * f / scale,
        float(params.get("read_var_adu", 1.0)) * (f ** 2) / (scale ** 2),
    )


def _fit_roi_calibration(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray, norm_stats: dict[str, float],
                          *, f0_floor: float | None = None):
    """R4-01 P1-1/P1-3: fit ROI ΔF/F conformal residual quantile in PHYSICAL domain.

    Scores and calibration share ``_extract_physical_roi_traces`` (physical
    inverse transform, non-negative clamp, P20 F0, same F0 floor).  Returns the
    calibration object plus target metadata, including the exact ``f0_floor``
    used (Fix 6: one shared denominator across primary metrics and intervals).
    """
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    if f0_floor is None:
        dff_ref, f0_ref = compute_dff(ref_tr)
        f0_floor = f0_floor_for(f0_ref)
    dff_pred, f0_pred = compute_dff(pred_tr, floor_override=float(f0_floor))
    dff_ref, _ = compute_dff(ref_tr, floor_override=float(f0_floor))
    # ROI-level predictive sigma in physical ΔF/F units: propagate pixel physical
    # variance through the same scale/shift and the SAME F0 floor.
    scale = float(norm_stats.get("scale", 1.0)) if norm_stats else 1.0
    var_tr = extract_roi_traces(var, masks) * (scale ** 2)
    sigma = np.sqrt(np.maximum(var_tr, 1e-12)) / np.maximum(np.abs(f0_pred), float(f0_floor))[:, None]
    residual = np.abs(dff_pred - dff_ref) / np.maximum(sigma, 1e-6)
    cal = fit_split_conformal(np.zeros_like(residual), np.ones_like(residual), residual, alpha=0.10, fit_tau=False)
    return {"calib": cal, "target_domain": "physical_dFF_ROI", "f0_percentile": 20.0,
            "f0_floor": float(f0_floor), "f0_floor_rule": "max(eps=1e-4, 0.05*median(|f0|))",
            "nonneg_clamp": True, "sigma_physical_scale": scale}


def _roi_coverage_and_risk(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray, calib_bundle: dict[str, Any],
                           *, ref_catalog: dict[str, Any] | None = None):
    """Evaluate ROI-ΔF/F PICP@90 and risk curve using the SAME physical-domain transform as scoring.

    R4-01 P1-1/P1-3: returns a dict with per-ROI/summary diagnostics (PICP@90,
    half-width median/P90, active-peak coverage, risk curve) instead of only the
    scalar coverage.  Callers unpack the dict.

    R5/Q0 Fix 6: the exact ``f0_floor`` used by the calibration bundle is reused
    for the interval sigma denominator, and coverage is reported over all time
    points, all reference catalog peaks, and each ROI's max-peak frame.
    """
    norm_stats = calib_bundle.get("norm_stats") if isinstance(calib_bundle, dict) else None
    cal = calib_bundle["calib"] if isinstance(calib_bundle, dict) else calib_bundle
    scale = float(norm_stats.get("scale", 1.0)) if norm_stats else float(calib_bundle.get("sigma_physical_scale", 1.0)) if isinstance(calib_bundle, dict) else 1.0
    f0_floor = None
    # Fix 6: the interval sigma denominator uses the SAME frozen f0_floor as the
    # primary scoring on this split (catalog floor when provided, else the
    # calibration bundle's recorded floor).
    if isinstance(ref_catalog, dict) and ref_catalog.get("f0_floor") is not None:
        f0_floor = float(ref_catalog["f0_floor"])
    elif isinstance(calib_bundle, dict) and calib_bundle.get("f0_floor") is not None:
        f0_floor = float(calib_bundle["f0_floor"])
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    if f0_floor is None:
        _, f0_tmp = compute_dff(ref_tr)
        f0_floor = f0_floor_for(f0_tmp)
    dff_pred, f0_pred = compute_dff(pred_tr, floor_override=f0_floor)
    dff_ref, f0_ref = compute_dff(ref_tr, floor_override=f0_floor)
    var_tr = extract_roi_traces(var, masks) * (scale ** 2)
    sigma = np.sqrt(np.maximum(var_tr, 1e-12)) / np.maximum(np.abs(f0_pred), float(f0_floor))[:, None]
    half = float(cal.q_conformal) * sigma
    err = np.abs(dff_ref - dff_pred)
    hits = err <= half
    # Coverage with catalog-derived reference peaks (all reference events and max peak).
    events = None
    if isinstance(ref_catalog, dict) and ref_catalog.get("events"):
        events = ref_catalog["events"]
    ref_peak_hits: list[bool] = []
    max_peak_hits: list[bool] = []
    for k in range(dff_ref.shape[0]):
        if events is not None and k < len(events) and events[k].get("peaks"):
            for pk in events[k]["peaks"]:
                pk_i = int(pk)
                if 0 <= pk_i < dff_ref.shape[1]:
                    ref_peak_hits.append(bool(hits[k, pk_i]))
        pk = int(np.argmax(dff_ref[k])) if dff_ref[k].size else 0
        max_peak_hits.append(bool(hits[k, pk]))
    all_peak_cov = float(np.mean(ref_peak_hits)) if ref_peak_hits else float(np.mean(max_peak_hits))
    return {
        "picp90": float(np.mean(hits)),
        "half_width_median": float(np.median(half)),
        "half_width_p90": float(np.percentile(half, 90)),
        "active_peak_coverage": float(np.mean(max_peak_hits)),
        "all_ref_peak_coverage": all_peak_cov,
        "max_peak_coverage": float(np.mean(max_peak_hits)),
        "f0_floor_used": float(f0_floor),
        "n_roi": int(dff_ref.shape[0]),
        "n_obs": int(hits.size),
        "risk_coverage": risk_coverage_curve(err, half),
    }


def _fit_gauss_sigma(movie: np.ndarray, pattern: str, *, ky: int | None = None,
                     phase_order: tuple[int, ...] | None = None,
                     target: np.ndarray | None = None,
                     mask: np.ndarray | None = None) -> float:
    """Select Gaussian null sigma on validation dense clip (never test) and return sigma.

    R5/Q0 Fix B: builds its own input from the REAL spec (pattern, ky, phase_order)
    instead of hard-coding ``ky=4``.

    R6/Q1 fix: ``movie`` MUST be the REAL degraded observation (normalized
    observed stream from the actual degraded recording), NOT the clean
    reference.  ``target`` is the dense reference the smoothed reconstruction
    is compared against (defaults to ``movie`` for legacy callers).  When
    ``mask`` is supplied it is used verbatim (already aligned to ``movie``).
    """
    ky_eff = int(ky) if ky is not None else 4
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=ky_eff, kz=1, phase_order=phase_order)
    obs = np.asarray(movie, dtype=np.float32)
    tgt = obs if target is None else np.asarray(target, dtype=np.float32)
    m = generate_mask(obs.shape, spec) if mask is None else np.asarray(mask, dtype=bool)
    i0 = interpolate_sparse(apply_mask(obs, m), m, axes="TYX")
    best_sigma, best_mse = 0.8, float("inf")
    for sigma in (0.3, 0.5, 0.8, 1.0, 1.4):
        candidate = gaussian_smooth_baseline(i0, (sigma, sigma, sigma))
        mse = float(np.mean((candidate - tgt) ** 2))
        if mse < best_mse:
            best_sigma, best_mse = sigma, mse
    return best_sigma


def _roi_trace_diagnostics(
    pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray,
    norm_stats: dict[str, float], *, pixel_um: float, fps_hz: float,
    ref_catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """R4-01 P1-1/P1-3 per-ROI physical-domain diagnostics.

    R5/Q0 Fix 3: FP is taken DIRECTLY from the matcher's exact ``fp`` (never
    from round(tp/precision - tp), which dropped false positives when tp==0),
    so the per-cell sum equals the movie totals exactly.  When ``ref_catalog``
    is supplied it is used as the frozen reference trace/floor.
    """
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    if ref_catalog is not None and ref_catalog.get("f0_floor") is not None:
        f0_floor = float(ref_catalog["f0_floor"])
        dff_p, f0_p = compute_dff(pred_tr, floor_override=f0_floor)
        dff_g, f0_g = compute_dff(ref_tr, floor_override=f0_floor)
    else:
        dff_p, f0_p = compute_dff(pred_tr)
        dff_g, f0_g = compute_dff(ref_tr)
        f0_floor = f0_floor_for(f0_g)
    per_roi = []
    total_extra = 0
    total_matched = 0
    total_gt = 0
    total_pred = 0
    for k in range(dff_p.shape[0]):
        base = {
            "roi_index": k,
            "f_physical_pred_mean": float(np.mean(pred_tr[k])),
            "f_physical_ref_mean": float(np.mean(ref_tr[k])),
            "baseline_pred": float(f0_p[k]),
            "baseline_ref": float(f0_g[k]),
            "clamp_bottom_rate_pred": float(np.mean(np.asarray(pred_tr[k]) <= 1e-6)) if pred_tr[k].size else 0.0,
            "clamp_bottom_rate_ref": float(np.mean(np.asarray(ref_tr[k]) <= 1e-6)) if ref_tr[k].size else 0.0,
            "peak_pred": float(np.max(dff_p[k])) if dff_p[k].size else float("nan"),
            "peak_ref": float(np.max(dff_g[k])) if dff_g[k].size else float("nan"),
        }
        ev = evaluate_single_neuron_traces(dff_p[k][None], dff_g[k][None], fps_hz=fps_hz, match_tol_ms=250.0)
        for key in ("event_precision", "event_recall", "event_f1", "dff_pearson_median"):
            val = ev.get(key, float("nan"))
            base[key] = None if val is None else float(val)
        base["tp"] = int(ev.get("tp", 0))
        base["fp"] = int(ev.get("fp", 0))
        base["fn"] = int(ev.get("fn", 0))
        base["n_ref_events"] = int(ev.get("n_ref_events", 0))
        base["n_pred_events"] = int(ev.get("n_pred_events", 0))
        per_roi.append(base)
        total_extra += int(ev.get("fp", 0))
        total_matched += int(ev.get("tp", 0))
        total_gt += int(ev.get("n_ref_events", 0))
        total_pred += int(ev.get("n_pred_events", 0))
    n_rois = dff_p.shape[0]
    t_len = dff_p.shape[1] if dff_p.ndim > 1 else 0
    fps = max(float(fps_hz), 1e-6)
    dur_min = (t_len / fps) / 60.0 if t_len else 1.0
    fp_per_min_cell = float(total_extra / max(dur_min * max(n_rois, 1), 1e-9))
    # unified reference denominator diagnostic (ΔF/F re-normalized to reference F0)
    dff_p_unified = (pred_tr - f0_g[:, None]) / np.maximum(np.abs(f0_g[:, None]), float(f0_floor))
    ev_unified = evaluate_single_neuron_traces(dff_p_unified, dff_g, fps_hz=fps_hz, match_tol_ms=250.0)
    return {
        "per_roi": per_roi,
        "fp_per_min_per_cell": fp_per_min_cell,
        "f0_floor": float(f0_floor),
        "unified_ref_denominator_diagnostic": {
            "event_f1": float(ev_unified.get("event_f1", float("nan"))) if ev_unified.get("event_f1") is not None else float("nan"),
            "event_precision": float(ev_unified.get("event_precision", float("nan"))) if ev_unified.get("event_precision") is not None else None,
            "event_recall": float(ev_unified.get("event_recall", float("nan"))) if ev_unified.get("event_recall") is not None else None,
            "dff_pearson_median": float(ev_unified.get("dff_pearson_median", float("nan"))),
        },
        "total_extra_events": int(total_extra),
        "total_matched_events": int(total_matched),
        "total_gt_events": int(total_gt),
        "total_pred_events": int(total_pred),
        "sum_roi_fp_equals_total": bool(total_extra == sum(r["fp"] for r in per_roi)),
        "sum_roi_tp_equals_total": bool(total_matched == sum(r["tp"] for r in per_roi)),
    }


def _extract_dff_arrays(pred: np.ndarray, ref: np.ndarray, masks: np.ndarray, norm_stats: dict[str, float],
                        *, f0_floor: float | None = None):
    """Extract physical ΔF/F arrays; when ``f0_floor`` is given both sides use it."""
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    dff_p, f0_p = compute_dff(pred_tr, floor_override=f0_floor)
    dff_g, f0_g = compute_dff(ref_tr, floor_override=f0_floor)
    return dff_p, dff_g, f0_p, f0_g, pred_tr, ref_tr


def _matched_precision_at_threshold(dff_p: np.ndarray, dff_g: np.ndarray, *, fps_hz: float, z_thresh: float,
                                     match_tol_ms: float = 250.0, matcher: str = "optimal",
                                     catalog: dict[str, Any] | None = None,
                                     z_thresh_pred: float | None = None) -> dict[str, Any]:
    """Pooled event precision/recall/F1 at a fixed prediction side threshold.

    R5/Q0 Fix 8: reference events are FROZEN by ``catalog`` (or, when absent,
    detected with the SAME ``z_thresh`` and unified ``min_distance_frames``).
    Matching is 1-to-1 maximum-cardinality + minimum total |Δt| (``matcher``).
    Counts ``tp/fp/fn/n_ref_events/n_pred_events`` are exact and sum across ROIs.
    Precision/recall are ``None`` when their denominator is 0; F1 is NaN then.
    """
    z_pred = float(z_thresh if z_thresh_pred is None else z_thresh_pred)
    if catalog is not None:
        m = detect_catalog_events(dff_p, catalog, z_thresh_pred=z_pred)
        return {
            "precision": m["precision"], "recall": m["recall"], "f1": m["event_f1"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "n_ref_events": m["n_ref_events"], "n_pred_events": m["n_pred_events"],
            "matched_ref_ids": m["matched_ref_ids"], "matched_pred_ids": m["matched_pred_ids"],
            "extra_pred_ids": m["extra_pred_ids"],
            "catalog_sha256": m.get("catalog_sha256", ""),
            "z_thresh_pred": z_pred,
        }
    min_dist = max(2, int(round(0.35 * float(fps_hz))))
    tol = max(1, int(round(float(match_tol_ms) * float(fps_hz) / 1000.0)))
    tp = fp = fn = 0
    n_ref = n_pred = 0
    for k in range(dff_p.shape[0]):
        ev_g = detect_calcium_transients(dff_g[k], z_thresh=z_thresh, min_distance_frames=min_dist)
        ev_p = detect_calcium_transients(dff_p[k], z_thresh=z_pred, min_distance_frames=min_dist)
        m = match_events_optimal(ev_g["peaks"], ev_p["peaks"], tol_frames=tol, matcher=matcher)
        tp += int(m["tp"])
        fp += int(m["fp"])
        fn += int(m["fn"])
        n_ref += int(ev_g["peaks"].size)
        n_pred += int(ev_p["peaks"].size)
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = float(2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else float("nan")
    return {
        "precision": prec, "recall": rec, "f1": f1,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_ref_events": int(n_ref), "n_pred_events": int(n_pred),
    }


def _select_threshold_on_val(
    dff_p: np.ndarray, dff_g: np.ndarray, *, fps_hz: float, target_precision: float = 0.50,
    cand: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """R4-02 / R5-Q0 Fix 8: scan ONLY the prediction-side ``z_thresh`` against the
    frozen raw-ADU reference catalog so the reference events never move."""
    rows = []
    for z in cand:
        m = _matched_precision_at_threshold(dff_p, dff_g, fps_hz=fps_hz, z_thresh=float(z), catalog=catalog)
        rows.append({"z_thresh": float(z), **m})
    ok = [r for r in rows if r["precision"] is not None and float(r["precision"]) >= float(target_precision)]
    chosen = min(ok, key=lambda r: r["z_thresh"]) if ok else max(
        rows, key=lambda r: (float(r["precision"]) if r["precision"] is not None else -1.0)
    )
    return {"selected_z_thresh": chosen["z_thresh"], "val_precision": chosen["precision"],
            "val_recall": chosen["recall"], "val_f1": chosen["f1"], "target_precision": float(target_precision),
            "target_precision_reached": bool(ok), "grid": rows}


def _df_f_stats_by_strata(
    dff_p: np.ndarray, dff_g: np.ndarray, f0_g: np.ndarray, obs_mask: np.ndarray, masks: np.ndarray,
    *, fps_hz: float, ref_catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """R4-02 / R5-Q0 Fix F: event-short-window direct-hit support stratified diagnostics.

    The old per-ROI ``observed_row_fraction`` was 0.25 for every ROI under
    round-robin PSIS, so the hit stratification collapsed.  Here we classify each
    reference event by whether the ROI's observed rows hit the peak directly in
    a short window ``[pk-2, pk+2]`` (any observed pixel inside the ROI mask),
    which produces real high/low support strata.
    """
    n = dff_p.shape[0]
    if n == 0:
        return {}
    row_obs = np.asarray(obs_mask, dtype=bool).any(axis=-1)  # (T, H) row-observed-map
    obs_bool = np.asarray(obs_mask, dtype=bool)
    per_roi = []
    event_support: list[dict[str, Any]] = []
    events = ref_catalog["events"] if (isinstance(ref_catalog, dict) and ref_catalog.get("events")) else None
    t_len = dff_p.shape[1] if dff_p.ndim > 1 else 0
    win = 2
    for k in range(n):
        rm = masks[k]
        if rm.any():
            ys, xs = np.nonzero(rm)
            y0b, y1b = int(ys.min()), int(ys.max()) + 1
            x0b, x1b = int(xs.min()), int(xs.max()) + 1
            obs_frac = float(np.mean(obs_bool[:, y0b:y1b, x0b:x1b][:, rm[y0b:y1b, x0b:x1b]]))
        else:
            obs_frac = 0.0
        ev = evaluate_single_neuron_traces(dff_p[k][None], dff_g[k][None], fps_hz=fps_hz, match_tol_ms=250.0)
        ev_f1 = float(ev.get("event_f1", float("nan"))) if ev.get("event_f1") is not None else float("nan")
        ev_prec = float(ev["event_precision"]) if ev.get("event_precision") is not None else float("nan")
        ev_rec = float(ev["event_recall"]) if ev.get("event_recall") is not None else float("nan")
        per_roi.append({
            "roi": k,
            "ref_brightness": float(f0_g[k]),
            "observed_row_fraction": obs_frac,
            "event_f1": ev_f1,
            "event_precision": ev_prec,
            "event_recall": ev_rec,
            "dff_pearson": float(ev.get("dff_pearson_median", float("nan"))),
            "peak_rel_error": float(ev.get("peak_rel_error_mean", float("nan"))),
        })
        # Event-level short-window support strata (direct observed hit check)
        peaks_k = None
        if events is not None and k < len(events) and events[k].get("peaks") is not None:
            peaks_k = [int(v) for v in events[k]["peaks"]]
        elif t_len:
            ev_g = detect_calcium_transients(dff_g[k], z_thresh=3.0,
                                             min_distance_frames=max(2, int(round(0.35 * float(fps_hz)))))
            peaks_k = [int(v) for v in ev_g["peaks"].tolist()]
        matched_ref = set()
        if peaks_k is not None:
            ev_g2 = detect_calcium_transients(dff_g[k], z_thresh=3.0,
                                              min_distance_frames=max(2, int(round(0.35 * float(fps_hz)))))
            ev_p2 = detect_calcium_transients(dff_p[k], z_thresh=3.0,
                                              min_distance_frames=max(2, int(round(0.35 * float(fps_hz)))))
            mm = match_events_optimal(ev_g2["peaks"], ev_p2["peaks"],
                                      tol_frames=max(1, int(round(0.25 * float(fps_hz)))))
            matched_ref = set(np.asarray(mm["matched_ref_ids"]).tolist())
            for gi, pk in enumerate(peaks_k):
                lo = max(0, pk - win)
                hi = min(t_len, pk + win + 1) if t_len else pk + win + 1
                # direct hit: ANY observed pixel inside the ROI mask in the short window
                hit = bool(row_obs[lo:hi][:, :].any()) and bool(rm.any())
                if rm.any():
                    ys2, xs2 = np.nonzero(rm)
                    y0b2, y1b2 = int(ys2.min()), int(ys2.max()) + 1
                    x0b2, x1b2 = int(xs2.min()), int(xs2.max()) + 1
                    direct_obs = bool(np.any(obs_bool[lo:hi, y0b2:y1b2, x0b2:x1b2] & rm[None, y0b2:y1b2, x0b2:x1b2])) if t_len else False
                else:
                    direct_obs = False
                event_support.append({
                    "roi": k, "peak": int(pk), "direct_hit_window2": bool(direct_obs),
                    "matched": bool(gi in matched_ref), "hit": hit,
                })

    def _summary(rows):
        if not rows:
            return {}
        def mean(k):
            v = [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]
            return float(np.mean(v)) if v else float("nan")
        return {"n": len(rows), "event_f1": mean("event_f1"), "event_precision": mean("event_precision"),
                "event_recall": mean("event_recall"), "dff_pearson": mean("dff_pearson"),
                "peak_rel_error": mean("peak_rel_error")}

    def _support_summary(rows):
        if not rows:
            return {}
        hit_rows = [r for r in rows if r["direct_hit_window2"]]
        miss_rows = [r for r in rows if not r["direct_hit_window2"]]

        def _rate(rs):
            if not rs:
                return {"n": 0, "matched_rate": float("nan"), "event_precision": float("nan"),
                        "event_recall": float("nan"), "event_f1": float("nan")}
            mat = float(np.mean([r["matched"] for r in rs]))
            return {"n": len(rs), "matched_rate": mat, "event_precision": float("nan"),
                    "event_recall": mat, "event_f1": float("nan")}
        return {"direct_hit_window2": _rate(hit_rows), "no_direct_hit_window2": _rate(miss_rows)}

    bright_vals = np.asarray([r["ref_brightness"] for r in per_roi], dtype=float)
    med_b = float(np.median(bright_vals)) if bright_vals.size else 0.0
    bright_rows = [r for r in per_roi if r["ref_brightness"] >= med_b]
    dim_rows = [r for r in per_roi if r["ref_brightness"] < med_b]
    low_obs = [r for r in per_roi if r["observed_row_fraction"] <= 0.25]
    high_obs = [r for r in per_roi if r["observed_row_fraction"] > 0.25]
    return {
        "by_ref_brightness": {"bright": _summary(bright_rows), "dim": _summary(dim_rows), "median_f0_ref": med_b},
        "by_observed_row_fraction": {"low_le_0.25": _summary(low_obs), "high_gt_0.25": _summary(high_obs)},
        "by_event_window_support": _support_summary(event_support),
        "per_roi": per_roi,
        "per_event": event_support,
    }


def _roi_sigma_per_roi_trace(
    var: np.ndarray,
    dff_pred_traces: np.ndarray,
    f0_pred: np.ndarray,
    masks: np.ndarray,
    norm_stats: dict[str, float] | None,
    *,
    f0_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """ROI-level predicted waveform sigma in physical domain.

    Returns ``(sigma_phys_adu, sigma_dff)`` arrays of shape ``(K, T)``:
    ``sigma_phys_adu = sqrt(mean_ROI(var) * scale^2)`` and
    ``sigma_dff = sigma_phys_adu / max(|f0_pred|, f0_floor)`` — the exact
    convention of ``_roi_coverage_and_risk`` (R4-01 P1-1/P1-3).
    """
    scale = float(norm_stats.get("scale", 1.0)) if norm_stats else 1.0
    var_tr = extract_roi_traces(var, masks) * (scale ** 2)
    sigma_phys = np.sqrt(np.maximum(var_tr, 1e-12))
    denom = np.maximum(np.abs(np.asarray(f0_pred, dtype=np.float64)), float(f0_floor))[:, None]
    sigma_dff = sigma_phys / denom
    return sigma_phys.astype(np.float32), sigma_dff.astype(np.float32)


def _event_feature_arrays(
    dff_pred: np.ndarray,
    f0_pred: np.ndarray,
    sigma_phys_adu: np.ndarray,
    sigma_dff: np.ndarray,
    obs_mask: np.ndarray,
    masks: np.ndarray,
    catalog: dict[str, Any],
    *,
    alpha: float,
    read_var: float,
    z_thresh_pred: float = 3.0,
    half_width_multiplier: float | None = None,
) -> dict[str, np.ndarray]:
    """R5 / U1: pure DEPLOYMENT-SIDE per-event feature table.

    Features for every *predicted* event use ONLY what is available at
    deployment time: the predicted ΔF/F trace, the predicted ROI waveform sigma
    (from the model's own variance head), the observed-row mask, the predicted
    baseline ``f0`` and the blind noise estimate ``alpha`` — never the dense
    reference, the photon factor label or the reference catalog.

    Labels (``ev_matched``, ``ref_matched``) are attached ONLY for scoring;
    U1's calibrator is fitted on 00.08 calib rows without touching them.

    Columns
    -------
    ev_*   : one row per predicted event
      ``ev_peak_z`` (local amplitude / robust noise sigma), ``ev_peak_height_z``
      ((peak - median) / sigma), ``ev_peak_amp`` (ΔF/F local amplitude),
      ``ev_f0_brightness`` (predicted ROI physical baseline ADU),
      ``ev_blind_alpha``, ``ev_win_hit_support`` (fraction of ROI pixels
      observed in ``[pk-2, pk+2]``), ``ev_direct_hit_window2`` (bool),
      ``ev_roi_sigma_adu`` / ``ev_roi_sigma_dff`` (mean predicted waveform
      sigma in the ±2 window), ``ev_half_width_dff`` (q*sigma),
      ``ev_roi``, ``ev_frame``, ``ev_matched`` (label).
    ref_*  : one row per frozen reference catalog event
      ``ref_roi``, ``ref_frame``, ``ref_direct_hit_window2``,
      ``ref_win_hit_support``, ``ref_matched`` (label), ``ref_f0_brightness``.
    """
    from spur_mpm.v2.metrics.functional import _local_peak_amplitude, match_events_optimal

    dp = np.asarray(dff_pred, dtype=np.float64)
    k_rois, t_len = dp.shape
    obs_bool = np.asarray(obs_mask, dtype=bool)
    roi_bool = np.asarray(masks, dtype=bool)
    if roi_bool.ndim == 2:
        roi_bool = roi_bool[None, ...]
    min_dist = int(catalog["min_distance_frames"])
    tol = int(catalog["tol_frames"])
    win = 2

    bbox_cache: dict[int, tuple[int, int, int, int, np.ndarray, int]] = {}

    def _win_support(k: int, pk: int) -> tuple[float, bool]:
        lo, hi = max(0, pk - win), min(t_len, pk + win + 1)
        if k not in bbox_cache:
            rm = roi_bool[k]
            area = int(rm.sum())
            if area == 0:
                bbox_cache[k] = (0, 0, 0, 0, rm, 0)
            else:
                ys, xs = np.nonzero(rm)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                bbox_cache[k] = (y0, y1, x0, x1, rm[y0:y1, x0:x1], area)
        y0, y1, x0, x1, rm_c, area = bbox_cache[k]
        if area == 0 or hi <= lo:
            return 0.0, False
        obs_win = obs_bool[lo:hi, y0:y1, x0:x1]
        hits = obs_win[:, rm_c]
        frac = float(np.sum(hits) / max((hi - lo) * area, 1))
        direct = bool(np.any(hits))
        return frac, direct

    ev = {k: [] for k in (
        "ev_roi", "ev_frame", "ev_peak_z", "ev_peak_height_z", "ev_peak_amp",
        "ev_f0_brightness", "ev_blind_alpha", "ev_read_var", "ev_win_hit_support",
        "ev_direct_hit_window2", "ev_roi_sigma_adu", "ev_roi_sigma_dff",
        "ev_half_width_dff", "ev_matched",
    )}
    ref = {k: [] for k in (
        "ref_roi", "ref_frame", "ref_direct_hit_window2", "ref_win_hit_support",
        "ref_matched", "ref_f0_brightness",
    )}
    events = catalog["events"]
    for k in range(k_rois):
        x = dp[k]
        med = float(np.median(x))
        ev_p = detect_calcium_transients(x, z_thresh=float(z_thresh_pred), min_distance_frames=min_dist)
        sigma_rob = float(ev_p["noise_sigma"])
        p_peaks = np.asarray(ev_p["peaks"], dtype=np.int64)
        p_amps = np.asarray(ev_p["amplitudes"], dtype=np.float64)
        ref_peaks = np.asarray(events[k]["peaks"], dtype=np.int64) if k < len(events) else np.zeros(0, dtype=np.int64)
        m = match_events_optimal(ref_peaks, p_peaks, tol_frames=tol, matcher="optimal")
        matched_pred = set(np.asarray(m["matched_pred_ids"]).tolist())
        matched_ref = set(np.asarray(m["matched_ref_ids"]).tolist())
        for j, pk in enumerate(p_peaks.tolist()):
            sup, direct = _win_support(k, int(pk))
            lo, hi = max(0, int(pk) - win), min(t_len, int(pk) + win + 1)
            sig_adu = float(np.mean(sigma_phys_adu[k, lo:hi])) if hi > lo else float("nan")
            sig_dff = float(np.mean(sigma_dff[k, lo:hi])) if hi > lo else float("nan")
            amp = float(p_amps[j]) if j < p_amps.size else _local_peak_amplitude(x, int(pk), min_dist)[0]
            ev["ev_roi"].append(int(k))
            ev["ev_frame"].append(int(pk))
            ev["ev_peak_z"].append(float(amp / max(sigma_rob, 1e-6)))
            ev["ev_peak_height_z"].append(float((x[int(pk)] - med) / max(sigma_rob, 1e-6)))
            ev["ev_peak_amp"].append(float(amp))
            ev["ev_f0_brightness"].append(float(f0_pred[k]))
            ev["ev_blind_alpha"].append(float(alpha))
            ev["ev_read_var"].append(float(read_var))
            ev["ev_win_hit_support"].append(float(sup))
            ev["ev_direct_hit_window2"].append(bool(direct))
            ev["ev_roi_sigma_adu"].append(float(sig_adu))
            ev["ev_roi_sigma_dff"].append(float(sig_dff))
            ev["ev_half_width_dff"].append(
                float(half_width_multiplier * sig_dff) if half_width_multiplier is not None else float("nan")
            )
            ev["ev_matched"].append(bool(j in matched_pred))
        for gi, pk in enumerate(ref_peaks.tolist()):
            sup, direct = _win_support(k, int(pk))
            ref["ref_roi"].append(int(k))
            ref["ref_frame"].append(int(pk))
            ref["ref_direct_hit_window2"].append(bool(direct))
            ref["ref_win_hit_support"].append(float(sup))
            ref["ref_matched"].append(bool(gi in matched_ref))
            ref["ref_f0_brightness"].append(float(f0_pred[k]))

    def _pack(d: dict[str, list[Any]]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for key, vals in d.items():
            if key.endswith("_matched") or key.endswith("_direct_hit_window2"):
                out[key] = np.asarray(vals, dtype=bool)
            elif key in ("ev_roi", "ev_frame", "ref_roi", "ref_frame"):
                out[key] = np.asarray(vals, dtype=np.int64)
            else:
                out[key] = np.asarray(vals, dtype=np.float64)
        return out

    return {**_pack(ev), **_pack(ref)}


def _segment_traces_payload(
    pred: np.ndarray,
    var: np.ndarray,
    ref_movie: np.ndarray,
    masks: np.ndarray,
    norm_stats: dict[str, float] | None,
    ref_cat: dict[str, Any],
    *,
    f0_floor: float,
    alpha: float,
    read_var: float,
    obs_mask: np.ndarray,
    frame_offset: int = 0,
) -> dict[str, np.ndarray]:
    """ROI traces + per-event feature/label cache for ONE segment (test or 00.08 calib/dev).

    Shared by the per-movie dump (test segment) and ``--dump-calib-events``
    (00.08 calibration/dev segments) so U1/M1 consume identical arrays.  All
    scoring-domain quantities (``traces_pred_ref_*``, ``dff_pred``, event
    labels) use the SAME physical transform + shared raw-ADU ``f0_floor`` as
    the primary metrics.  Per-event *features* are deployment-only (predicted
    trace, predicted variance, observed mask, predicted f0, blind alpha).
    """
    z = np.asarray(pred, dtype=np.float32)
    vz = np.asarray(var, dtype=np.float32)
    rf = np.asarray(ref_movie, dtype=np.float32)
    tr_pred = _extract_physical_roi_traces(z, masks, norm_stats=norm_stats).astype(np.float32)
    tr_ref = _extract_physical_roi_traces(rf, masks, norm_stats=norm_stats).astype(np.float32)
    var_tr_phys = extract_roi_traces(vz, masks) * (float(norm_stats.get("scale", 1.0)) ** 2 if norm_stats else 1.0)
    sigma_phys = np.sqrt(np.maximum(var_tr_phys, 1e-12)).astype(np.float32)
    dff_pred, f0_pred = compute_dff(tr_pred.astype(np.float64), floor_override=float(f0_floor))
    dff_ref, f0_ref = compute_dff(tr_ref.astype(np.float64), floor_override=float(f0_floor))
    denom = np.maximum(np.abs(np.asarray(f0_pred, dtype=np.float64)), float(f0_floor))[:, None]
    sigma_dff = (sigma_phys / denom).astype(np.float32)
    n_frames = int(z.shape[0])
    feat = _event_feature_arrays(
        dff_pred, f0_pred, sigma_phys, sigma_dff, np.asarray(obs_mask, dtype=bool),
        masks, ref_cat, alpha=float(alpha), read_var=float(read_var),
        z_thresh_pred=float(ref_cat.get("z_thresh", 3.0)),
    )
    feat["ev_frame"] = feat["ev_frame"] + int(frame_offset)
    feat["ref_frame"] = feat["ref_frame"] + int(frame_offset)
    out = {
        "traces_pred": tr_pred,
        "traces_ref": tr_ref,
        "traces_var": sigma_phys,
        "f0_ref": np.asarray(ref_cat["f0_ref"], dtype=np.float32),
        "dff_pred": dff_pred.astype(np.float32),
        "f0_pred": f0_pred.astype(np.float32),
        "segment_frame_offset": np.int64(frame_offset),
        "segment_n_frames": np.int64(n_frames),
    }
    out.update(feat)
    return out


def _resolve_arm_checkpoints(runs_dir: Path, arm: str, *, completed_only: bool = True) -> list[Path]:
    # R6 paired retraining registry (T1R control / T2R full + last/static).
    if arm in _R6_ARM_REGISTRY:
        run_name, ckpt_name, _force_static = _R6_ARM_REGISTRY[arm]
        cands = [
            runs_dir / "r6_20261228" / run_name,
            runs_dir / run_name,
            runs_dir.parent / "r6_20261228" / run_name,
        ]
        ckpt = next((c / ckpt_name for c in cands if (c / ckpt_name).exists()), cands[0] / ckpt_name)
        if not ckpt.exists():
            return []
        return [ckpt]
    # R5 unified registry (T0 corrected / T1 control / T2 full + static control).
    if arm in _R5_ARM_REGISTRY:
        run_name, ckpt_name, _force_static = _R5_ARM_REGISTRY[arm]
        cands = [
            runs_dir / "r5_20261225" / run_name,
            runs_dir / run_name,
            runs_dir.parent / "r5_20261225" / run_name,
        ]
        ckpt = next((c / ckpt_name for c in cands if (c / ckpt_name).exists()), cands[0] / ckpt_name)
        if not ckpt.exists():
            return []
        # R5 arms are evaluated on best.pt / last.pt as soon as they exist; a
        # missing summary.json only means training is still running (last.pt is
        # written every checkpoint), so ``completed_only`` does not gate them.
        return [ckpt]
    if arm == "ad_recon_func_psis_ky4_s0":
        rdir = runs_dir / "ad_recon_func_psis_ky4__s0"
        ckpt = rdir / "best.pt"
        if not ckpt.exists() or (completed_only and not (rdir / "summary.json").exists()):
            return []
        return [ckpt]
    if arm in {"r4_05_mixed_ad_recon_pg_dc", "r4_05_mixed_ad_recon_pg_dc_last"}:
        # R4-05 cross-photon mixed training lives under the R4 runs root (symlinked to /ssd2).
        # Accept either ``--runs-dir runs_v2`` or ``--runs-dir runs_v2/phase2_neurofinder``
        # (the R4 root is a sibling of ``phase2_neurofinder`` under ``runs_v2``).
        ckpt_name = "last.pt" if arm.endswith("_last") else "best.pt"
        cands = [
            runs_dir / "r4_20261223" / "r4_05_mixed_ad_recon_pg_dc__s0",
            runs_dir.parent / "r4_20261223" / "r4_05_mixed_ad_recon_pg_dc__s0",
        ]
        rdir = next((c for c in cands if (c / ckpt_name).exists()), cands[0])
        ckpt = rdir / ckpt_name
        if not ckpt.exists() or (completed_only and not (rdir / "summary.json").exists()):
            return []
        return [ckpt]
    if arm == "ad_recon_func_psis_ky4_s0_last":
        rdir = runs_dir / "ad_recon_func_psis_ky4__s0"
        ckpt = rdir / "last.pt"
        if not ckpt.exists() or (completed_only and not (rdir / "summary.json").exists()):
            return []
        return [ckpt]
    seeds = (0, 1, 2) if arm == "ad_recon_func_psis_ky4" else (0,)
    found: list[Path] = []
    for s in seeds:
        rdir = runs_dir / f"{arm}__s{s}"
        ckpt = rdir / "best.pt"
        if not ckpt.exists():
            continue
        if completed_only and not (rdir / "summary.json").exists():
            continue
        found.append(ckpt)
    if arm == "ad_recon_func_psis_ky4" and completed_only and len(found) == 0:
        return []
    return found


def evaluate_one(
    model: torch.nn.Module | None,
    movie: np.ndarray,
    ref: np.ndarray,
    masks: np.ndarray,
    spec: SamplingSpecV2,
    device: torch.device,
    fps: float,
    pixel_um: float,
    curated: list[int],
) -> dict[str, Any]:
    if model is None:
        pred = {"mu": movie, "var": np.full(movie.shape, 1e-6, dtype=np.float32), "i0": movie, "mask": np.ones(movie.shape, dtype=bool)}
    else:
        pred = infer_tiled_axis0(model, movie, spec, device, window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32, amp=True)
    metrics = evaluate_functional_movie(pred["mu"], ref, masks, obs_mask=pred.get("mask"), pixel_um=pixel_um, fps_hz=fps, norm_stats=None, match_tol_ms=250.0)
    cnr = compute_neurofinder_cnr(pred["mu"], ref, masks, pixel_um=pixel_um, curated_indices=curated)
    return {"metrics": metrics, "cnr": cnr, "prediction": pred}


_CODE_FILES = (
    "evaluate.py", "metrics/functional.py", "sampling.py",
    "data/func_dataset.py", "uncertainty/calibration.py",
)


def _compute_code_sha() -> str:
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for name in _CODE_FILES:
        fp = root / name
        if fp.exists():
            h.update(name.encode("utf-8"))
            h.update(fp.read_bytes())
    return h.hexdigest()[:16]


_CODE_SHA = _compute_code_sha()


def _resolve_inference_amp_dtype(device: Any) -> str:
    """Record the REAL CUDA autocast dtype used by ``infer_tiled_axis0(amp=True)``.

    Mirrors ``spur_mpm.v2.evaluate.infer_tiled_axis0``: bf16 when supported by
    the selected CUDA device, otherwise fp16; CPU inference runs in fp32.
    """
    try:
        dev_type = getattr(device, "type", "cpu")
        if dev_type != "cuda":
            return "fp32"
        if torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp16"
    except Exception:
        return "fp16"


def _checkpoint_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cache_key_matches(entry: dict[str, Any], expected_key: dict[str, Any]) -> bool:
    """Strict resume-cache validation: an old cached row may only be reused when
    its recorded cache key equals the current one on EVERY field (code SHA,
    inference amp dtype, spatial tiles, checkpoint SHAs, mask, spec, ...)."""
    if not isinstance(entry, dict) or entry.get("cache_key_ok") is not True:
        return False
    old = entry.get("cache_key")
    if not isinstance(old, dict):
        return False
    return old == expected_key


def _build_cache_key(
    *,
    sample_id: str,
    frame_end: int,
    arm: str,
    spec_tag: str,
    mask_sha: str,
    factor: float,
    noise_estimation: str,
    dist_map_mode: str,
    code_sha: str,
    inference_protocol: dict[str, Any],
    checkpoint_sha256: dict[str, str],
    norm_ver: str = "r5_q0_obs_only_v2",
    dark_b0_mode: str = "border_p1",
    anchor_version: str = "",
) -> dict[str, Any]:
    """Per-row resume cache key; includes precision, spatial tiling, code SHA
    and the exact checkpoint SHAs so stale tiles/precisions can never be reused.

    R6: also keys on ``dark_b0_mode`` and the checkpoint's declared
    ``anchor_version`` so a fixed-dark_b0 or v2-anchor row can never resume a
    legacy ``border_p1``/v1 cache entry.
    """
    return {
        "sample_id": str(sample_id),
        "frame_start": 0,
        "frame_end": int(frame_end),
        "spec_tag": str(spec_tag),
        "mask_sha": str(mask_sha),
        "photon_factor": float(factor),
        "noise_seed": 20261209,
        "noise_estimation": str(noise_estimation),
        "dist_map_mode": str(dist_map_mode),
        "model_ver": str(arm),
        "norm_ver": str(norm_ver),
        "code_sha": str(code_sha),
        "amp_dtype": str(inference_protocol.get("amp_dtype", "")),
        "tile_xy": inference_protocol.get("tile_xy"),
        "overlap_xy": inference_protocol.get("overlap_xy"),
        "window_d": inference_protocol.get("window_d"),
        "overlap_d": inference_protocol.get("overlap_d"),
        "checkpoint_sha256": dict(checkpoint_sha256),
        "dark_b0_mode": str(dark_b0_mode),
        "anchor_version": str(anchor_version),
    }


def run_shared_inference(
    models: list[torch.nn.Module],
    movie: np.ndarray,
    spec: SamplingSpecV2,
    device: torch.device,
    *,
    inputs: dict[str, Any] | None = None,
    window_d: int = 64,
    overlap_d: int = 16,
    tile_xy: int | None = 192,
    overlap_xy: int = 32,
    pixel_um: float = 1.0,
    alpha_override: float | None = None,
    read_var_override: float | None = None,
    dark_offset_norm: float | None = None,
    return_pre_dc: bool = True,
) -> dict[str, np.ndarray]:
    """Unified shared inference entry (Fix 5 / 9) used by eval, soma eval and pred cache.

    Takes ALREADY obs-only normalized ``inputs`` (mask, y_obs, i0, dist) built from
    the SAME ``spec`` and applies the SAME ``alpha/read_var/dark_offset_norm``.
    Returns ``mu, var, i0, mask, y_obs, mu_raw, var_prior`` (pre-DC arrays when
    the model exposes them).
    """
    if inputs is None:
        inputs = _prepare_sparse_inputs(movie, spec, pixel_um)
    if dark_offset_norm is None:
        dark_offset_norm = float(inputs.get("dark_offset_norm", 0.0))
    outs = []
    for model in models:
        model.to(device)
        try:
            o = infer_tiled_axis0(
                model, np.asarray(movie, dtype=np.float32) if not isinstance(movie, dict) else movie,
                spec, device,
                window_d=window_d, overlap_d=overlap_d, tile_xy=tile_xy, overlap_xy=overlap_xy,
                voxel_um=(1.0, pixel_um, pixel_um), amp=True,
                alpha_override=alpha_override,
                read_var_override=read_var_override,
                precomputed_inputs=inputs,
                dark_offset_norm=float(dark_offset_norm),
                return_pre_dc=return_pre_dc,
            )
            outs.append(o)
        finally:
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len(outs) == 1:
        res = dict(outs[0])
    else:
        mus = np.stack([o["mu"] for o in outs], axis=0)
        vars_ = np.stack([o["var"] for o in outs], axis=0)
        mu = mus.mean(axis=0)
        var = np.mean(vars_ + mus * mus, axis=0) - mu * mu
        res = {
            "mu": mu.astype(np.float32),
            "var": np.maximum(var, 1e-8).astype(np.float32),
            "i0": outs[0]["i0"], "mask": outs[0]["mask"], "y_obs": outs[0]["y_obs"],
        }
        if "mu_raw" in outs[0]:
            res["mu_raw"] = np.stack([o["mu_raw"] for o in outs], axis=0).mean(axis=0).astype(np.float32)
        if "var_prior" in outs[0]:
            res["var_prior"] = np.stack([o["var_prior"] for o in outs], axis=0).mean(axis=0).astype(np.float32)
    res["var"] = np.maximum(res.get("var", np.zeros((1,), dtype=np.float32)), 1e-8).astype(np.float32, copy=False)
    res["mu"] = res["mu"].astype(np.float32, copy=False)
    return res


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/neurofinder_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/neurofinder_s1_crosslab.json")
    p.add_argument("--curated", type=Path, default=paths["cache"] / "curated_cnr_rois.json")
    p.add_argument("--noise-stats", type=Path, default=paths["cache"] / "noise_stats.json")
    p.add_argument("--noise-estimation", choices=("blind_obs", "calibrated_metadata"), default="blind_obs",
                   help="R4-01 P0-1: blind observation-only noise estimate (default) vs independent calibration metadata path")
    p.add_argument("--out-json", type=Path, default=None,
                   help="Output JSON (default: <reports>/phase2_neurofinder_results_ky{ky}.json)")
    p.add_argument("--out-md", type=Path, default=None,
                   help="Output markdown (default: <reports>/phase2_neurofinder_results_ky{ky}.md)")
    p.add_argument("--preview-dir", type=Path, default=paths["reports"] / "phase2_neurofinder_previews")
    p.add_argument("--photon-factors", default="1,4,6,10")
    p.add_argument("--ky", type=int, default=4, choices=(2, 4, 8),
                   help="R5: Y subsampling stride of the PSIS/static analytic geometry (2 / 4 / 8); "
                        "also selects the ky used for multi-ky models (T1/T2) at inference")
    p.add_argument("--max-packages", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=0, help="If >0, deterministically evaluate the first N frames per test package (preview mode)")
    p.add_argument("--val-frames", type=int, default=0, help="If >0, cap validation calibration frames (from frame 1700) to N frames")
    p.add_argument("--window-d", type=int, default=64)
    p.add_argument("--overlap-d", type=int, default=16)
    p.add_argument("--tile-xy", type=int, default=192, help="Spatial XY tile size for bounded VRAM (0 disables XY tiling)")
    p.add_argument("--overlap-xy", type=int, default=32)
    p.add_argument("--allow-incomplete", action="store_true", help="Include runs that have best.pt without summary.json")
    p.add_argument("--resume-dir", type=Path, help="Persist each package/factor/arm outcome and resume matching evaluations")
    p.add_argument("--factor-order-first", action="store_true", help="Complete each requested photon factor across all test packages before the next factor")
    p.add_argument("--arms", default=None,
                   help="Comma-separated subset of ALL_ARMS to evaluate (default: all arms)")
    p.add_argument("--eval-native-at-all-factors", action="store_true",
                   help="R4-02: evaluate native-trained arms at all requested factors (e.g. 1x and 6x)")
    p.add_argument("--matched-precision-target", type=float, default=0.50,
                   help="R4-02 equal-precision recall: validation-frozen z_thresh target precision")
    p.add_argument("--dist-map-mode", choices=("normalized", "physical_um"), default="normalized",
                   help="R5/Q0: TYX distance-to-observed map scale for analytic arms / legacy neural arms "
                        "(normalized=ky*pixel_um legacy, physical_um=µm/10). R5 neural arms (T0/T1/T2) "
                        "automatically use their OWN checkpoint dist_map_mode instead of this default.")
    p.add_argument("--matcher", choices=("optimal", "greedy"), default="optimal",
                   help="R5/Q0: 1-to-1 event matcher (optimal=min total |dt|; greedy=legacy sensitivity only)")
    p.add_argument("--dump-pred-dir", type=Path, default=None,
                   help="R5/Q0: optional directory to export per-package physical/raw predictions cache for S2/M1/U1 reuse")
    p.add_argument("--dump-pred-dtype", default="float16", choices=("float16", "float32"),
                   help="Storage dtype for --dump-pred-dir arrays")
    p.add_argument("--dump-full-video", action=argparse.BooleanOptionalAction, default=True,
                   help="R5: with --dump-pred-dir, store full per-voxel arrays (mu/var/mu_raw_norm/var_prior_norm/"
                        "y_obs_norm/mask). Pass --no-dump-full-video on auxiliary ky=2/8 runs to store ONLY ROI "
                        "traces, scalar stats and the per-event feature/label cache (small files).")
    p.add_argument("--dump-calib-events", action="store_true",
                   help="R5: with --dump-pred-dir, also export the 00.08 calibration segment [calib_start, end) "
                        "predicted-event features/labels for U1 independent calibration fitting")
    p.add_argument("--dev-frames", type=int, default=1600,
                   help="Dev split [0,dev_frames) used ONLY for Gaussian sigma / threshold / working points")
    p.add_argument("--calib-start", type=int, default=1700,
                   help="Calibration split [calib_start, end) used ONLY for Split-Conformal & risk calibration")
    p.add_argument("--dev-fit-frames", type=int, default=600,
                   help="Prefix of the dev [0,dev_frames) split used to select threshold/sigma (0=full dev)")
    p.add_argument("--dark-b0-mode", choices=("border_p1", "border_p1_nonneg", "border_median_nonneg"), default="border_p1",
                   help="R6/Q1: dark pedestal estimator in fit_movie_obs_norm "
                        "(border_p1=legacy default; border_p1_nonneg=R6 locked non-negative P1; border_median_nonneg=diagnostic)")
    p.add_argument("--save-fusion-modes", action="store_true",
                   help="R6/M: with --dump-pred-dir, compute none/hard/fixed/soft fusion BEFORE tile "
                        "concatenation from ONE single forward pass and store them in the prediction cache")
    p.add_argument("--fixed-blend-weight", type=float, default=0.5,
                   help="R6/M: blend weight w in fixed fusion M*(w*Y+(1-w)*mu_raw)+(1-M)*mu_raw (default 0.5)")
    p.add_argument("--no-r6-unified", action="store_true",
                   help="R6/Q1: disable the unified physical-domain/frozen-catalog evaluation block "
                        "(enabled by default; written to each row as 'r6_unified')")
    args = p.parse_args(argv)
    dump_pred_dir: Path | None = None
    if args.dump_pred_dir is not None:
        dump_pred_dir = assert_v2_writable_path(args.dump_pred_dir)
        dump_pred_dir.mkdir(parents=True, exist_ok=True)
    dump_pred_dtype = np.float16 if args.dump_pred_dtype == "float16" else np.float32
    dump_full_video = bool(args.dump_full_video) or dump_pred_dir is None
    dump_calib_events = bool(args.dump_calib_events) and dump_pred_dir is not None

    completed_only = not bool(args.allow_incomplete)
    tile_xy = int(args.tile_xy) if int(args.tile_xy) > 0 else None
    overlap_xy = int(args.overlap_xy)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="phase2_neurofinder_eval")
    # Final-review fix: record the REAL inference precision (bf16 after 0f3614b
    # on bf16-capable GPUs, fp16 before) so cached rows / manifests can never be
    # silently mixed across precisions or spatial tile settings.
    amp_dtype = _resolve_inference_amp_dtype(device)
    inference_protocol = {
        "amp_dtype": str(amp_dtype),
        "tile_xy": tile_xy,
        "overlap_xy": overlap_xy,
        "window_d": int(args.window_d),
        "overlap_d": int(args.overlap_d),
        "code_sha": _CODE_SHA,
        "device_type": str(getattr(device, "type", "cpu")),
        "dark_b0_mode": str(args.dark_b0_mode),
    }
    preview_dir = assert_v2_writable_path(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))["folds"][0]
    by_id = {str(r["sample_id"]): r for r in records}
    curated = json.loads(args.curated.read_text(encoding="utf-8"))["datasets"]
    noise_stats = json.loads(args.noise_stats.read_text(encoding="utf-8")) if args.noise_stats.exists() else {}
    ky_cli = int(args.ky)
    # R5: keep the historical ky=4 default filenames (downstream plotting scripts
    # read them) and disambiguate ky=2/8 with a suffix.
    ky_suffix = "" if ky_cli == 4 else f"_ky{ky_cli}"
    if args.out_json is None:
        args.out_json = paths["reports"] / f"phase2_neurofinder_results{ky_suffix}.json"
    if args.out_md is None:
        args.out_md = paths["reports"] / f"phase2_neurofinder_results{ky_suffix}.md"
    psis_spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky_cli, kz=1)
    static_spec = SamplingSpecV2(axes="TYX", pattern="static", ky=ky_cli, kz=1)
    test_ids = split["test"] if args.max_packages is None else split["test"][: args.max_packages]
    factors = [float(x) for x in args.photon_factors.split(",") if x.strip()]

    selected_arms = list(ALL_ARMS)
    if args.arms:
        req = [a.strip() for a in str(args.arms).split(",") if a.strip()]
        unknown = [a for a in req if a not in ALL_ARMS]
        if unknown:
            raise ValueError(f"Unknown arms requested: {unknown}; available: {list(ALL_ARMS)}")
        selected_arms = req
    arms_to_eval = selected_arms
    neural_arms = [a for a in arms_to_eval if a not in ANALYTIC_ARMS]
    checkpoints_by_arm = {
        arm: _resolve_arm_checkpoints(args.runs_dir, arm, completed_only=completed_only)
        for arm in neural_arms
    }
    completed_neural_arms = [arm for arm, ckpts in checkpoints_by_arm.items() if ckpts]
    pending_neural_arms = [arm for arm, ckpts in checkpoints_by_arm.items() if not ckpts]
    completed_runs_count = sum(len(ckpts) for ckpts in checkpoints_by_arm.values())
    # R5: "preliminary" means *the requested* matrix is not fully evaluated — the
    # legacy 16-run Wave-1 counter no longer describes the R5 arm registry.
    is_preliminary = bool(pending_neural_arms) or int(args.max_frames) > 0 or args.max_packages is not None
    print(
        f"Phase 2 eval: completed_neural_arms={len(completed_neural_arms)}/{len(neural_arms)} "
        f"(runs={completed_runs_count}/16), pending={pending_neural_arms}, "
        f"test_pkgs={len(test_ids)}, max_frames={args.max_frames or 'full'}, "
        f"window_d={args.window_d}, tile_xy={tile_xy}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    invalid_predictions: list[dict[str, Any]] = []
    package_frames: dict[str, int] = {}
    checkpoint_audit = {}
    for arm, paths in checkpoints_by_arm.items():
        checkpoint_audit[arm] = []
        for path in paths:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if not all(torch.isfinite(t).all() for t in ck["model"].values()):
                raise ValueError(f"Non-finite best checkpoint: {path}")
            ck_val = ck.get("val") or {}
            checkpoint_audit[arm].append({
                "run": path.parent.name, "update": int(ck["update"]),
                "val_func_score": ck_val.get("val_func_score"),
                "val_nll": ck_val.get("val_nll"),
            })
    resume_dir = assert_v2_writable_path(args.resume_dir) if args.resume_dir else None
    checkpoint_sha_by_arm: dict[str, dict[str, str]] = {
        str(arm): {str(p): _checkpoint_sha256(p) for p in paths}
        for arm, paths in checkpoints_by_arm.items() if paths
    }
    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)
        identity = {
            "options": {k: str(v) for k, v in vars(args).items() if k not in {"out_json", "out_md", "resume_dir"}},
            "inference_protocol": dict(inference_protocol),
            "checkpoint_sha256": checkpoint_sha_by_arm,
            "inputs_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [args.records, args.split, args.curated, args.noise_stats, *(p for paths in checkpoints_by_arm.values() for p in paths)]
                if path.exists()
            },
            "source_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path(__file__), *(Path(__file__).parents[1] / name for name in (
                    "evaluate.py", "metrics/image.py", "metrics/functional.py", "metrics/cnr.py",
                    "sampling.py", "data/func_dataset.py", "data/io.py", "uncertainty/calibration.py",
                ))]
            },
        }
        manifest = resume_dir / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError(f"Evaluation settings or inputs differ from {manifest}; choose a new resume directory")
        else:
            _atomic_json(manifest, identity)

    model_cache: dict[str, list[torch.nn.Module]] = {}
    matched_precision_cache: dict[tuple[str, float], dict[str, Any]] = {}
    calibration_cache: dict[tuple[str, float], Any] = {}
    roi_calibration_cache: dict[tuple[str, float], Any] = {}
    gauss_sigma_cache: dict[str, float] = {}
    spec_cache: dict[tuple[int, str, tuple[int, ...] | None], SamplingSpecV2] = {}

    dist_map_mode = str(args.dist_map_mode)

    def _get_spec(ky: int, pattern: str, phase_order: tuple[int, ...] | None) -> SamplingSpecV2:
        key = (int(ky), str(pattern), None if phase_order is None else tuple(phase_order))
        if key not in spec_cache:
            spec_cache[key] = SamplingSpecV2(
                axes="TYX", pattern=str(pattern), ky=int(ky), kz=1, phase_order=phase_order,
            )
        return spec_cache[key]

    val_id = str(split["val"][0]) if split.get("val") else None
    dev_frames = int(args.dev_frames)
    calib_start = int(args.calib_start)
    val_dev_cache: dict[tuple, dict[str, Any]] = {}
    val_calib_cache: dict[tuple, dict[str, Any]] = {}
    val_meta_cache: dict[str, Any] = {}
    ref_catalog_cache: dict[str, dict[str, Any]] = {}

    def _ensure_val_meta() -> dict[str, Any] | None:
        if val_id is None:
            return None
        if val_id in val_meta_cache:
            return val_meta_cache[val_id]
        vrec = by_id[val_id]
        raw_all, ref_all, params_all = _load_raw_source(vrec, noise_stats, max_frames=0, frame_start=0)
        masks_v = read_neurofinder_rois(vrec["regions_path"], tuple(ref_all.shape[1:]))
        val_meta_cache[val_id] = {
            "raw": raw_all, "ref": ref_all, "params": dict(params_all), "masks": masks_v,
            "pixel_um": float(vrec.get("pixel_um", 1.0)),
            "fps_hz": float(vrec.get("fps_hz", 7.0)),
        }
        return val_meta_cache[val_id]

    def _ensure_val_split(split_name: str, factor: float, arm_spec: SamplingSpecV2,
                          arm_dist_map_mode: str | None = None) -> dict[str, Any]:
        """Prepare validation segment inputs per (split, factor, real arm spec).

        Fix A: dev ``[0, dev_frames)`` and calibration ``[calib_start, end)`` are
        strictly separated.  Fix B: the arm's real spec (pattern, ky, phase_order)
        is used to build mask, normalization, noise estimate and distance map.
        R5: ``arm_dist_map_mode`` lets each neural arm use its OWN checkpoint
        distance convention (T0 ``normalized`` / T1,T2 ``physical_um``).
        """
        meta = _ensure_val_meta()
        assert meta is not None
        ky = int(arm_spec.ky)
        pattern = str(arm_spec.pattern)
        po = arm_spec.phase_order
        dmm = str(arm_dist_map_mode) if arm_dist_map_mode in ("normalized", "physical_um") else dist_map_mode
        key = (float(factor), ky, pattern, po, dmm, str(args.dark_b0_mode))
        store = val_dev_cache if split_name == "dev" else val_calib_cache
        if key in store:
            return store[key]
        if split_name == "dev":
            f_start, f_stop = 0, dev_frames
        else:
            f_start, f_stop = calib_start, int(meta["ref"].shape[0])
        raw_meta = meta["raw"]
        ref_meta = meta["ref"]
        f_stop = min(f_stop, int(ref_meta.shape[0]))
        raw_slice = np.asarray(raw_meta[f_start:f_stop], dtype=np.float32)
        ref_slice = np.asarray(ref_meta[f_start:f_stop], dtype=np.float32)
        deg = _degrade_raw(raw_slice, meta["params"], float(factor), seed=20261209)
        vrec = dict(by_id[val_id])
        vrec["noise_params"] = dict(meta["params"])
        prep = _prepare_obs_only_degraded_inputs(
            rec=vrec, degraded_raw=deg, spec=arm_spec, pixel_um=float(meta["pixel_um"]),
            factor=float(factor), noise_estimation=args.noise_estimation, black_border=16,
            noise_seed=20261209, dist_map_mode=dmm, dark_b0_mode=str(args.dark_b0_mode),
        )
        prep["ref_norm"] = apply_robust_norm(np.asarray(ref_slice, dtype=np.float32), prep["norm_stats"], clip_min=-0.2, clip_max=4.0)
        prep["ref_phys"] = ref_slice
        prep["frame_start"] = int(f_start)
        prep["frame_end"] = int(f_stop)
        prep["masks"] = meta["masks"]
        prep["pixel_um"] = float(meta["pixel_um"])
        prep["fps_hz"] = float(meta["fps_hz"])
        store[key] = prep
        return prep

    def _slice_val_split(prep: dict[str, Any], n_frames: int) -> dict[str, Any]:
        """Return a prefix slice of a prepared validation split (frame 0..n)."""
        n = int(n_frames)
        if n >= int(prep["y_obs"].shape[0]):
            return prep
        out = dict(prep)
        out["mask"] = prep["mask"][:n]
        out["y_obs"] = prep["y_obs"][:n]
        out["i0"] = prep["i0"][:n]
        out["dist"] = prep["dist"][:n]
        out["ref_norm"] = prep["ref_norm"][:n]
        out["ref_phys"] = prep["ref_phys"][:n]
        out["frame_end"] = int(prep["frame_start"]) + n
        return out

    def _dev_roi_subset(masks: np.ndarray, n_max: int = 40) -> np.ndarray:
        """Deterministic compact ROI subset (<=n_max) for the dev-only threshold sweep."""
        k = int(masks.shape[0])
        if k <= int(n_max):
            return masks
        idx = np.linspace(0, k - 1, int(n_max)).round().astype(int)
        idx = np.unique(idx)
        return masks[idx]

    def _ensure_ref_catalog(sample_id: str, raw_movie: np.ndarray, masks: np.ndarray, fps_hz: float) -> dict[str, Any]:
        if sample_id in ref_catalog_cache:
            return ref_catalog_cache[sample_id]
        cat = build_raw_adu_reference_catalog(raw_movie, masks, fps_hz, z_thresh=3.0, baseline_percentile=20.0)
        ref_catalog_cache[sample_id] = cat
        return cat

    # R5 U1/M1: frozen raw-ADU reference catalogs for the 00.08 dev [0, dev_frames)
    # and calib [calib_start, end) segments, built ONCE per split on that segment
    # slice (the same rule as test movies, applied to the segment's own raw frames).
    val_cat_cache: dict[str, dict[str, Any]] = {}

    def _ensure_val_catalog(split_name: str) -> dict[str, Any] | None:
        if val_id is None:
            return None
        if split_name in val_cat_cache:
            return val_cat_cache[split_name]
        meta = _ensure_val_meta()
        if meta is None:
            return None
        f_start, f_stop = (0, int(dev_frames)) if split_name == "dev" else (int(calib_start), int(meta["ref"].shape[0]))
        f_stop = min(f_stop, int(meta["ref"].shape[0]))
        raw_slice = np.asarray(meta["raw"][f_start:f_stop], dtype=np.float32)
        cat = build_raw_adu_reference_catalog(raw_slice, meta["masks"], float(meta["fps_hz"]), z_thresh=3.0, baseline_percentile=20.0)
        cat["segment_frame_start"] = int(f_start)
        cat["segment_frame_end"] = int(f_stop)
        val_cat_cache[split_name] = cat
        return cat

    val_export_dir = (dump_pred_dir / "val_events") if (dump_calib_events and dump_pred_dir is not None) else None
    val_export_done: set[tuple[str, str, float]] = set()

    def _export_val_segment(
        split_name: str,
        arm_name: str,
        factor_v: float,
        pred_mu: np.ndarray,
        pred_var: np.ndarray,
        prep: dict[str, Any],
        arm_spec_v: SamplingSpecV2,
        arm_dist_mode_v: str,
        *,
        mu_raw: np.ndarray | None = None,
        var_prior: np.ndarray | None = None,
        save_full_dev_video: bool = False,
    ) -> str | None:
        if val_export_dir is None or val_id is None:
            return None
        cat = _ensure_val_catalog(split_name)
        if cat is None:
            return None
        val_export_dir.mkdir(parents=True, exist_ok=True)
        path = val_export_dir / f"{val_id}__{split_name}__{factor_v:g}__ky{ky_cli}__{arm_name}.npz"
        # Do not leave a stale file behind if an older run had a different arm set.
        if path.exists():
            path.unlink()
        payload: dict[str, Any] = _segment_traces_payload(
            pred_mu, pred_var, prep["ref_norm"], prep["masks"], prep["norm_stats"], cat,
            f0_floor=float(cat["f0_floor"]), alpha=float(prep["alpha_override"]),
            read_var=float(prep["read_var_override"]), obs_mask=prep["mask"],
            frame_offset=int(prep.get("frame_start", 0)),
        )
        ns = prep["norm_stats"]
        ev_blob = json.dumps({
            "min_distance_frames": int(cat["min_distance_frames"]),
            "tol_frames": int(cat["tol_frames"]),
            "z_thresh": float(cat["z_thresh"]),
            "baseline_percentile": float(cat["baseline_percentile"]),
            "events": cat["events"],
            "catalog_sha256": str(cat["catalog_sha256"]),
            "segment_frame_start": int(cat.get("segment_frame_start", 0)),
            "segment_frame_end": int(cat.get("segment_frame_end", 0)),
        }, sort_keys=True).encode("utf-8")
        payload["ref_events_json"] = np.frombuffer(ev_blob, dtype=np.uint8)
        payload["catalog_dff"] = np.asarray(cat["dff"], dtype=np.float32)
        payload.update({
            "norm_offset": np.float64(ns.get("offset", 0.0)),
            "norm_scale": np.float64(ns.get("scale", 1.0)),
            "norm_dark_b0": np.float64(ns.get("dark_b0", 0.0)),
            "alpha_override": np.float64(float(prep["alpha_override"])),
            "read_var_override": np.float64(float(prep["read_var_override"])),
            "dark_offset_norm": np.float64(float(prep.get("dark_offset_norm", 0.0))),
            "photon_reduction": np.float64(float(factor_v)),
            "ky": np.int64(int(arm_spec_v.ky)),
            "pattern": np.array(str(arm_spec_v.pattern)),
            "spec_tag": np.array(arm_spec_v.tag),
            "static_arm": np.uint8(arm_name in STATIC_SPEC_ARMS),
            "arm": np.array(str(arm_name)),
            "sample_id": np.array(str(val_id)),
            "split": np.array(str(split_name)),
            "arm_dist_map_mode": np.array(str(arm_dist_mode_v)),
            "fps_hz": np.float64(float(prep["fps_hz"])),
            "pixel_um": np.float64(float(prep["pixel_um"])),
            "f0_floor": np.float64(float(cat["f0_floor"])),
            "catalog_sha256": np.array(str(cat["catalog_sha256"])),
            "mask_sha256": np.array(hashlib.sha256(np.ascontiguousarray(prep["mask"]).tobytes()).hexdigest()),
            "segment_frame_start": np.int64(int(prep.get("frame_start", 0))),
            "segment_frame_end": np.int64(int(prep.get("frame_end", int(pred_mu.shape[0])))),
            "dump_full_video": np.uint8(bool(save_full_dev_video)),
            "catalog_f0_ref": np.asarray(cat["f0_ref"], dtype=np.float32),
        })
        if save_full_dev_video:
            payload["mu"] = np.asarray(pred_mu, dtype=dump_pred_dtype)
            payload["var"] = np.asarray(pred_var, dtype=dump_pred_dtype)
            payload["y_obs_norm"] = np.asarray(prep["y_obs"], dtype=dump_pred_dtype)
            payload["mask"] = np.asarray(prep["mask"], dtype=np.uint8)
            if mu_raw is not None:
                payload["mu_raw_norm"] = np.asarray(mu_raw, dtype=dump_pred_dtype)
            if var_prior is not None:
                payload["var_prior_norm"] = np.asarray(var_prior, dtype=dump_pred_dtype)
        np.savez(path, **payload)
        return str(path)

    t_start = time.perf_counter()
    package_order = (
        [(sample_id, factor) for factor in factors for sample_id in test_ids]
        if args.factor_order_first else
        [(sample_id, factor) for sample_id in test_ids for factor in factors]
    )
    current_pkg: str | None = None
    current_pkg_data: tuple[Any, ...] | None = None
    seen_pkgs = 0
    for sample_id, factor in package_order:
        if sample_id != current_pkg:
            if current_pkg is not None:
                sparse_inputs = None
                i0 = None
                current_pkg_data = None
            t_pkg = time.perf_counter()
            rec = by_id[sample_id]
            # Raw native + dense reference (reference used ONLY for scoring / simulation
            # and the ONE-TIME frozen raw-ADU reference event catalog — Fix 6).
            raw_movie, ref, movie_params = _load_raw_source(
                rec, noise_stats, max_frames=int(args.max_frames), frame_start=0,
            )
            raw_reference = ref
            package_frames[sample_id] = int(ref.shape[0])
            h, w = ref.shape[1:]
            pixel_um = float(rec.get("pixel_um", 1.0))
            fps_hz = float(rec.get("fps_hz", 7.5))
            masks = read_neurofinder_rois(rec["regions_path"], (h, w))
            curated_ids = curated.get(sample_id, {}).get("top5_isolated_active_roi_indices", [])
            # Fix 6: build the frozen raw-ADU reference catalog ONCE per test movie
            # (float64 raw ADU, no blind b0 subtraction, fixed min-distance & tolerance).
            ref_catalog = _ensure_ref_catalog(sample_id, raw_movie, masks, fps_hz)
            peak_frames_ref = reference_peak_frames(raw_reference, masks)
            seen_pkgs += 1
            current_pkg = sample_id
            current_pkg_data = ("loaded",)
            print(
                f"[{seen_pkgs}/{len(test_ids)}] {sample_id}: shape={ref.shape}, rois={masks.shape[0]}, "
                f"ref_events={ref_catalog['catalog_payload']['n_events']}, cat_sha={ref_catalog['catalog_sha256'][:12]}, "
                f"min_dist={ref_catalog['min_distance_frames']}, tol={ref_catalog['tol_frames']}, "
                f"f0_floor={ref_catalog['f0_floor']:.4g}, prep={time.perf_counter() - t_pkg:.1f}s",
                flush=True,
            )
        else:
            rec = by_id[sample_id]
            pixel_um = float(rec.get("pixel_um", 1.0))
            fps_hz = float(rec.get("fps_hz", 7.5))

        t_fac = time.perf_counter()
        cached = {}
        if resume_dir is not None:
            for arm in arms_to_eval:
                path = resume_dir / f"{sample_id}__{factor:g}__ky{ky_cli}__{arm}.json"
                if path.is_file():
                    entry = json.loads(path.read_text())
                    preview = entry.get("preview_path")
                    if not preview or Path(preview).is_file():
                        cached[arm] = entry
            expected = [arm for arm in arms_to_eval
                        if (args.eval_native_at_all_factors or factor == 1.0 or arm not in TRACK_A_ARMS)
                        and (arm in ANALYTIC_ARMS or checkpoints_by_arm[arm])]
            if all(arm in cached for arm in expected):
                _valid = {}
                for arm in expected:
                    entry = cached[arm]
                    _old_ck = entry.get("cache_key") if isinstance(entry.get("cache_key"), dict) else {}
                    _expected_ck = _build_cache_key(
                        sample_id=sample_id, frame_end=int(ref.shape[0]), arm=arm,
                        spec_tag=str(entry.get("spec_tag") or _old_ck.get("spec_tag") or ""),
                        mask_sha=str(entry.get("mask_sha256") or _old_ck.get("mask_sha") or ""),
                        factor=float(factor), noise_estimation=str(args.noise_estimation),
                        dist_map_mode=str(entry.get("arm_dist_map_mode") or _old_ck.get("dist_map_mode") or dist_map_mode),
                        code_sha=_CODE_SHA, inference_protocol=inference_protocol,
                        checkpoint_sha256=checkpoint_sha_by_arm.get(arm, {}),
                        dark_b0_mode=str(args.dark_b0_mode),
                        anchor_version=str(entry.get("anchor_version") or _old_ck.get("anchor_version") or ""),
                    )
                    if _cache_key_matches(entry, _expected_ck):
                        _valid[arm] = entry
                if all(arm in _valid for arm in expected):
                    for arm in expected:
                        entry = _valid[arm]
                        (invalid_predictions if entry.get("invalid") else rows).append(entry)
                    print(f"  {sample_id} f={factor:g}x: resumed all {len(expected)} outcomes", flush=True)
                    continue

        # R4-01 P0-1: simulator degrades the raw observation (known params) FIRST; then
        # every arm builds its OWN observation-only (Y_obs, M, i0, dist, alpha, read_var)
        # from its REAL spec (Fix B: no shared ky=4 / PSIS stats).
        # Lazily built per arm (arm_prep below); we only need a few helpers here.
        sparse_inputs: dict[str, dict[str, Any]] = {}

        def _get_arm_prep(spec_obj: SamplingSpecV2, key_suffix: str = "",
                          arm_dist_mode: str | None = None) -> dict[str, Any]:
            """Build/cache obs-only degraded inputs for THIS sample/factor/spec.

            R5: ``arm_dist_mode`` selects the arm's OWN distance-map convention
            (checkpoint ``normalized`` for T0 / ``physical_um`` for T1,T2).
            """
            dmm = str(arm_dist_mode) if arm_dist_mode in ("normalized", "physical_um") else dist_map_mode
            if "degraded_raw" not in sparse_inputs:
                sparse_inputs["degraded_raw"] = {}
            if not sparse_inputs["degraded_raw"]:
                sparse_inputs["degraded_raw"][0] = _degrade_raw(raw_movie, movie_params, factor, seed=20261209)
            degraded_raw = sparse_inputs["degraded_raw"][0]
            k = (spec_obj.tag, key_suffix, dmm, str(args.dark_b0_mode))
            if k not in sparse_inputs:
                rec_with_noise = dict(by_id[sample_id])
                rec_with_noise["noise_params"] = dict(movie_params)
                sparse_inputs[k] = _prepare_obs_only_degraded_inputs(
                    rec=rec_with_noise, degraded_raw=degraded_raw, spec=spec_obj,
                    pixel_um=pixel_um, factor=float(factor), noise_estimation=args.noise_estimation,
                    black_border=16, noise_seed=20261209, dist_map_mode=dmm,
                    dark_b0_mode=str(args.dark_b0_mode),
                )
            return sparse_inputs[k]

        for arm in arms_to_eval:
            if (not args.eval_native_at_all_factors) and arm in TRACK_A_ARMS and factor != 1.0:
                continue
            if arm not in ANALYTIC_ARMS and not checkpoints_by_arm[arm]:
                continue
            if arm in cached:
                entry = cached[arm]
                if entry.get("cache_key_ok") is False:
                    pass  # old-format cache without a matching cache key -> re-evaluate
                else:
                    _old_ck = entry.get("cache_key") if isinstance(entry.get("cache_key"), dict) else {}
                    _expected_ck = _build_cache_key(
                        sample_id=sample_id, frame_end=int(ref.shape[0]), arm=arm,
                        spec_tag=str(entry.get("spec_tag") or ""),
                        mask_sha=str(entry.get("mask_sha256") or ""),
                        factor=float(factor), noise_estimation=str(args.noise_estimation),
                        dist_map_mode=str(entry.get("arm_dist_map_mode") or dist_map_mode),
                        code_sha=_CODE_SHA, inference_protocol=inference_protocol,
                        checkpoint_sha256=checkpoint_sha_by_arm.get(arm, {}),
                        dark_b0_mode=str(args.dark_b0_mode),
                        anchor_version=str(entry.get("anchor_version") or ""),
                    )
                    if not _cache_key_matches(entry, _expected_ck):
                        print(f"  {sample_id} f={factor:g}x {arm}: stale resume cache "
                              f"(code_sha/amp_dtype/tiles/checkpoint changed) -> re-evaluate", flush=True)
                    else:
                        (invalid_predictions if entry.get("invalid") else rows).append(entry)
                        print(f"  {sample_id} f={factor:g}x {arm}: resumed", flush=True)
                        continue
            row_path = resume_dir / f"{sample_id}__{factor:g}__ky{ky_cli}__{arm}.json" if resume_dir else None
            t_arm = time.perf_counter()
            print(f"  {sample_id} f={factor:g}x {arm}: started", flush=True)
            # R5: R5 neural arms are evaluated as best/last diagnostics even at
            # 6x; first drop any stale prediction cache entry for this arm so a
            # ``--dump-pred-dir`` re-run can never leave an old npz behind.
            if dump_pred_dir is not None:
                _stale = dump_pred_dir / f"{sample_id}__{factor:g}__ky{ky_cli}__{arm}.npz"
                if _stale.exists():
                    _stale.unlink()
            # Determine the arm's REAL spec first (Fix B): static arms use static,
            # neural arms use the CURRENT --ky geometry. R5: R5 neural arms use
            # their OWN checkpoint dist_map_mode (T0 normalized / T1,T2 physical_um);
            # ``r5_t2_full_static`` is forced onto the static spec (P1 control).
            models: list[torch.nn.Module] = []
            arm_dist_mode = dist_map_mode
            arm_anchor_version = ""
            if arm in ANALYTIC_ARMS:
                arm_spec = static_spec if arm in STATIC_SPEC_ARMS else psis_spec
            else:
                ckpts = checkpoints_by_arm[arm]
                if not ckpts:
                    continue
                if arm not in model_cache:
                    model_cache[arm] = [_load_model(path) for path in ckpts]
                models = model_cache[arm]
                arm_spec = _model_spec(models[0])
                arm_anchor_version = _arm_anchor_version(models, default="")
                # R5 checkpoints declare their own distance convention; R4 legacy
                # checkpoints declare none and inherit the CLI default.
                arm_dist_mode = _arm_dist_map_mode(models, default=dist_map_mode)
                if arm in R5_NEURAL_ARMS:
                    # Always evaluate the CURRENT --ky geometry (2/4/8), never the
                    # learned/primary ky of the checkpoint.
                    arm_spec = SamplingSpecV2(
                        axes="TYX", pattern=arm_spec.pattern, ky=ky_cli, kz=1,
                        phase_order=arm_spec.phase_order,
                    )
                if arm in STATIC_SPEC_ARMS or bool(_R5_ARM_REGISTRY.get(arm, ("", "", False))[2]):
                    arm_spec = static_spec
            arm_inputs = _get_arm_prep(arm_spec, arm_dist_mode=arm_dist_mode)
            alpha_override = float(arm_inputs["alpha_override"])
            read_var_override = float(arm_inputs["read_var_override"])
            dark_offset_norm = float(arm_inputs["dark_offset_norm"])
            opt_ref = apply_robust_norm(
                np.asarray(raw_reference, dtype=np.float32), arm_inputs["norm_stats"],
                clip_min=-0.2, clip_max=4.0,
            )
            opt_norm = arm_inputs["norm_stats"]
            opt_cnr_geom = precompute_neurofinder_cnr_geometry(opt_ref, masks, pixel_um=pixel_um)
            opt_peak_ref = reference_peak_frames(opt_ref, masks)
            # Cache key per sample/arm/factor/spec/mask/photon/noise (Fix 8 extended key)
            # + final-review fields: amp_dtype / tile_xy / overlap_xy / code_sha /
            # exact checkpoint SHA256 (so stale precision/tile caches are never reused).
            cache_key = _build_cache_key(
                sample_id=sample_id, frame_end=int(ref.shape[0]), arm=arm,
                spec_tag=arm_spec.tag,
                mask_sha=hashlib.sha256(np.ascontiguousarray(arm_inputs["mask"]).tobytes()).hexdigest(),
                factor=float(factor), noise_estimation=str(args.noise_estimation),
                dist_map_mode=str(arm_dist_mode), code_sha=_CODE_SHA,
                inference_protocol=inference_protocol,
                checkpoint_sha256=checkpoint_sha_by_arm.get(arm, {}),
                dark_b0_mode=str(args.dark_b0_mode),
                anchor_version=str(arm_anchor_version),
            )
            out: dict[str, np.ndarray] = {}
            if arm == "Dense_self_check":
                pred = opt_ref
                var = np.full(opt_ref.shape, 1e-8, dtype=np.float32)
                name = arm
            elif arm in {"I0_static", "I0_gauss_static"}:
                i0 = arm_inputs["i0"]
                if arm == "I0_gauss_static":
                    gkey = f"static_ky{arm_spec.ky}"
                    if gkey not in gauss_sigma_cache and val_id is not None:
                        dev_v = _ensure_val_split("dev", float(factor), arm_spec, arm_dist_map_mode=arm_dist_mode)
                        # R6/Q1 fix: select sigma on the REAL degraded observation stream
                        # (dev_v["y_obs"] / dev_v["mask"]) scored against the dense reference,
                        # never on the clean reference (dev_v["ref_norm"]).
                        gauss_sigma_cache[gkey] = _fit_gauss_sigma(
                            dev_v["y_obs"], "static", ky=arm_spec.ky,
                            target=dev_v["ref_norm"], mask=dev_v["mask"],
                        )
                    pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get(gkey, 0.8),) * 3)
                else:
                    pred = i0
                var = np.full(arm_inputs["i0"].shape, 1e-4 if arm == "I0_gauss_static" else 1e-6, dtype=np.float32)
                name = arm
            elif arm in {"I0_linear_psis", "I0_psis_st", "I0_gauss_psis"}:
                mask = arm_inputs["mask"]
                if arm == "I0_linear_psis":
                    # R5 ``linear`` column: pure per-frame SPATIAL 1-D linear
                    # interpolation on the PSIS mask (temporal_blend=0.0, never
                    # borrowing a neighbouring frame), i.e. exactly the ``I0``.
                    pred = interpolate_sparse(arm_inputs["y_obs"], mask, axes="TYX", temporal_blend=0.0)
                elif arm == "I0_psis_st":
                    pred = interpolate_sparse(arm_inputs["y_obs"], mask, axes="TYX", temporal_blend=0.5)
                else:
                    i0 = arm_inputs["i0"]
                    gkey = f"psis_ky{arm_spec.ky}"
                    if gkey not in gauss_sigma_cache and val_id is not None:
                        dev_v = _ensure_val_split("dev", float(factor), arm_spec, arm_dist_map_mode=arm_dist_mode)
                        # R6/Q1 fix: select sigma on the REAL degraded observation stream.
                        gauss_sigma_cache[gkey] = _fit_gauss_sigma(
                            dev_v["y_obs"], "psis", ky=arm_spec.ky,
                            target=dev_v["ref_norm"], mask=dev_v["mask"],
                        )
                    pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get(gkey, 0.8),) * 3)
                var = np.full(arm_inputs["i0"].shape, 1e-4 if arm == "I0_gauss_psis" else 1e-6, dtype=np.float32)
                name = arm
            else:
                models = model_cache[arm]
                pat = arm_spec.pattern
                arm_prep = arm_inputs
                cal_key = (arm, float(factor))
                if cal_key not in calibration_cache and val_id is not None:
                    # Fix A: calibration uses ONLY 00.08 [calib_start, end) at its OWN FPS.
                    # Fix B: built with THIS arm's real spec (R5: + its own dist_map_mode).
                    val_cal = _ensure_val_split("calib", float(factor), arm_spec, arm_dist_map_mode=arm_dist_mode)
                    cal_out = _infer_models(
                        models,
                        val_cal["ref_phys"],
                        device,
                        window_d=args.window_d,
                        overlap_d=args.overlap_d,
                        tile_xy=tile_xy,
                        overlap_xy=overlap_xy,
                        voxel_um=(1.0, val_cal["pixel_um"], val_cal["pixel_um"]),
                        alpha_override=float(val_cal["alpha_override"]),
                        read_var_override=float(val_cal["read_var_override"]),
                        precomputed_inputs=val_cal,
                        return_pre_dc=bool(dump_calib_events),
                    )
                    if not all(np.isfinite(cal_out[k]).all() for k in ("mu", "var")):
                        raise ValueError(f"Non-finite validation prediction from {arm}; cannot fit calibration")
                    if dump_calib_events and ("calib", arm, float(factor)) not in val_export_done:
                        p_cal = _export_val_segment(
                            "calib", arm, float(factor), cal_out["mu"], cal_out["var"], val_cal,
                            arm_spec, arm_dist_mode,
                            mu_raw=cal_out.get("mu_raw"), var_prior=cal_out.get("var_prior"),
                            save_full_dev_video=True,
                        )
                        if p_cal:
                            val_export_done.add(("calib", arm, float(factor)))
                    stride = max(1, int(np.prod(cal_out["mu"].shape) // 200_000))
                    val_target_full = np.asarray(val_cal["ref_norm"], dtype=np.float32)
                    calibration_cache[cal_key] = fit_split_conformal(
                        cal_out["mu"].ravel()[::stride],
                        cal_out["var"].ravel()[::stride],
                        val_target_full.ravel()[::stride],
                        alpha=0.10,
                    )
                    # Fix 6: the calibration f0_floor is computed from the raw-ADU
                    # calibration reference traces (now b0-subtracted => physical).
                    roi_calibration_cache[cal_key] = _fit_roi_calibration(
                        cal_out["mu"], cal_out["var"], val_target_full, val_cal["masks"],  # type: ignore[arg-type]
                        val_cal["norm_stats"],
                    )
                    # Fix A/B: choose detection threshold strictly on DEV (a
                    # reduced prefix [0, dev_fit_frames) of [0, dev_frames)) at the
                    # dev movie's OWN FPS, fixing reference events to the dev catalog.
                    try:
                        dev_v_full = _ensure_val_split("dev", float(factor), arm_spec, arm_dist_map_mode=arm_dist_mode)
                        dev_fit_n = min(int(args.dev_fit_frames) if int(args.dev_fit_frames) > 0 else int(dev_v_full["y_obs"].shape[0]),
                                        int(dev_v_full["y_obs"].shape[0]))
                        dev_v = _slice_val_split(dev_v_full, dev_fit_n)
                        dev_out = _infer_models(
                            models,
                            dev_v["ref_phys"],
                            device,
                            window_d=args.window_d,
                            overlap_d=args.overlap_d,
                            tile_xy=tile_xy,
                            overlap_xy=overlap_xy,
                            voxel_um=(1.0, dev_v["pixel_um"], dev_v["pixel_um"]),
                            alpha_override=float(dev_v["alpha_override"]),
                            read_var_override=float(dev_v["read_var_override"]),
                            precomputed_inputs=dev_v,
                            return_pre_dc=bool(dump_calib_events and dev_fit_n == int(dev_v_full["y_obs"].shape[0])),
                        )
                        if dump_calib_events and dev_fit_n == int(dev_v_full["y_obs"].shape[0]) and ("dev", arm, float(factor)) not in val_export_done:
                            p_dev = _export_val_segment(
                                "dev", arm, float(factor), dev_out["mu"], dev_out["var"], dev_v,
                                arm_spec, arm_dist_mode,
                                mu_raw=dev_out.get("mu_raw"), var_prior=dev_out.get("var_prior"),
                                save_full_dev_video=True,
                            )
                            if p_dev:
                                val_export_done.add(("dev", arm, float(factor)))
                        # R5/Q0 performance: the dev threshold sweep only needs a
                        # compact ROI subset (capacity ~ up to 40 ROIs, deterministic
                        # first-active) so dev inference/calibration stays fast while
                        # still being strictly on the dev split with its own FPS.
                        dev_masks_sub = _dev_roi_subset(dev_v["masks"], n_max=40)
                        dev_cat = build_raw_adu_reference_catalog(
                            dev_v["ref_phys"], dev_masks_sub, dev_v["fps_hz"],
                        )
                        dev_v_masks = dev_masks_sub
                        dev_out_masks = dev_masks_sub
                        dff_p_dev, _ = compute_dff(
                            _extract_physical_roi_traces(dev_out["mu"], dev_v_masks, norm_stats=dev_v["norm_stats"]),
                            floor_override=float(dev_cat["f0_floor"]),
                        )
                        matched_precision_cache[cal_key] = _select_threshold_on_val(
                            dff_p_dev, None, fps_hz=float(dev_v["fps_hz"]),
                            target_precision=float(args.matched_precision_target),
                            catalog=dev_cat,
                        )
                        dev_out = None
                    except Exception as exc:  # pragma: no cover - defensive
                        matched_precision_cache[cal_key] = {"error": str(exc)}
                    del cal_out
                out = _infer_models(
                    models,
                    opt_ref,
                    device,
                    window_d=args.window_d,
                    overlap_d=args.overlap_d,
                    tile_xy=tile_xy,
                    overlap_xy=overlap_xy,
                    voxel_um=(1.0, pixel_um, pixel_um),
                    alpha_override=alpha_override,
                    read_var_override=read_var_override,
                    precomputed_inputs=arm_prep,
                    return_pre_dc=True,
                    extra_fusion_modes=(
                        ("none", "hard", "fixed", "soft")
                        if bool(args.save_fusion_modes) and dump_pred_dir is not None
                        else None
                    ),
                    fixed_blend_weight=float(args.fixed_blend_weight),
                )
                pred, var = out["mu"], out["var"]
                name = arm

            if not (np.isfinite(pred).all() and np.isfinite(var).all()):
                invalid = {"sample_id": sample_id, "arm": name, "photon_reduction": factor}
                invalid["invalid"] = True
                if row_path:
                    _atomic_json(row_path, invalid)
                invalid_predictions.append(invalid)
                print(f"INVALID non-finite full-movie prediction: {invalid}", flush=True)
                continue
            cal_key = (name, float(factor))
            t_metrics = time.perf_counter()
            print(f"    prediction + validation: {t_metrics - t_arm:.1f}s; image/functional metrics starting", flush=True)
            # R4-01 P1-1/P1-3 / R5 Fix 6: scoring in physical domain with ONE shared
            # f0_floor (from the raw-ADU reference catalog) for primary metrics & intervals.
            ref_cat = ref_catalog_cache[sample_id]
            f0_floor_shared = float(arm_inputs.get("f0_floor", ref_cat["f0_floor"]))
            functional = evaluate_functional_movie(
                pred,
                opt_ref,
                masks,
                pixel_um=pixel_um,
                fps_hz=fps_hz,
                norm_stats=opt_norm,
                match_tol_ms=250.0,
                # R5 final-review fix: always score against the FROZEN raw-ADU
                # reference catalog (fixed reference events + shared f0_floor);
                # never let evaluate_functional_movie re-detect reference peaks
                # from opt_ref or derive an arm-specific floor.
                f0_floor=f0_floor_shared,
                ref_catalog=ref_cat,
            )
            roi_diag = _roi_trace_diagnostics(
                pred, var, opt_ref, masks, opt_norm, pixel_um=pixel_um, fps_hz=fps_hz,
                ref_catalog=ref_cat,
            )
            dff_p_t, dff_g_t, f0_p_t, f0_g_t, pred_phys_t, ref_phys_t = _extract_dff_arrays(
                pred, opt_ref, masks, opt_norm, f0_floor=f0_floor_shared,
            )
            flat_metrics = _matched_precision_at_threshold(
                dff_p_t, dff_g_t, fps_hz=fps_hz, z_thresh=3.0,
                catalog=ref_cat, matcher=args.matcher,
            )
            mp_cache = matched_precision_cache.get(cal_key)
            if mp_cache and "selected_z_thresh" in mp_cache:
                test_mp = _matched_precision_at_threshold(
                    dff_p_t, dff_g_t, fps_hz=fps_hz, z_thresh=float(mp_cache["selected_z_thresh"]),
                    catalog=ref_cat, matcher=args.matcher,
                )
                equal_precision_recall = {
                    "selected_z_thresh": mp_cache["selected_z_thresh"],
                    "val_precision": mp_cache.get("val_precision"),
                    "val_recall": mp_cache.get("val_recall"),
                    "target_precision_reached": mp_cache.get("target_precision_reached"),
                    "dev_fps_hz": float(mp_cache.get("dev_fps_hz", fps_hz)),
                    "test_at_frozen_threshold": test_mp,
                    "test_at_z3": flat_metrics,
                }
            else:
                equal_precision_recall = {"test_at_z3": flat_metrics}
            strata = _df_f_stats_by_strata(
                dff_p_t, dff_g_t, f0_g_t, arm_inputs["mask"], masks, fps_hz=fps_hz,
                ref_catalog=ref_cat,
            )
            t_cnr = time.perf_counter()
            cnr = compute_neurofinder_cnr(
                pred,
                opt_ref,
                masks,
                pixel_um=pixel_um,
                curated_indices=curated_ids,
                precomputed=opt_cnr_geom,
            )
            t_roi = time.perf_counter()
            roi_picp90 = roi_risk = None
            roi_extra: dict[str, Any] = {}
            roi_calib_meta = None
            if cal_key in roi_calibration_cache and masks.shape[0]:
                roi_bundle = dict(roi_calibration_cache[cal_key])
                roi_bundle["norm_stats"] = opt_norm
                cov = _roi_coverage_and_risk(pred, var, opt_ref, masks, roi_bundle, ref_catalog=ref_cat)
                roi_picp90 = float(cov["picp90"])
                roi_risk = cov["risk_coverage"]
                roi_extra = {
                    "half_width_median": cov["half_width_median"],
                    "half_width_p90": cov["half_width_p90"],
                    "active_peak_coverage": cov["active_peak_coverage"],
                    "all_ref_peak_coverage": cov.get("all_ref_peak_coverage"),
                    "f0_floor_used": cov.get("f0_floor_used"),
                    "n_roi": cov["n_roi"],
                    "n_obs": cov["n_obs"],
                }
                roi_calib_meta = {k: v for k, v in roi_bundle.items() if k != "calib"}
                roi_calib_meta["calib"] = roi_bundle["calib"].to_dict()

            preview_path = None
            preview_arms = {
                "Dense_self_check", "I0_static", "I0_psis_st", "I0_gauss_psis",
                "unet3d_l1_psis_ky4", "ad_recon_func_psis_ky4_s0",
                "lp6x_ad_recon_pg_dc", "lp6x_ad_recon_hard_dc", "lp6x_unet3d_l1_psis",
                "r4_05_mixed_ad_recon_pg_dc",
            }
            preview_pkgs = set(test_ids[:1]) | {"neurofinder.03.00"}
            if factor in {1.0, 6.0} and sample_id in preview_pkgs and name in preview_arms:
                peak = int(opt_peak_ref[curated_ids[0]]) if curated_ids else int(np.argmax(opt_ref.mean(axis=(1, 2))))
                roi_subset = masks[curated_ids] if curated_ids else masks[: min(5, masks.shape[0])]
                tr_pred = extract_roi_traces(pred, roi_subset)
                tr_ref = extract_roi_traces(opt_ref, roi_subset)
                factor_tag = f"f{factor:g}"
                preview_file = preview_dir / f"{sample_id.replace('.', '_')}__{name}__{factor_tag}.npz"
                np.savez_compressed(
                    preview_file,
                    pred_frame=pred[peak].astype(np.float32),
                    ref_frame=opt_ref[peak].astype(np.float32),
                    roi_masks=roi_subset.astype(np.uint8),
                    traces_pred=tr_pred.astype(np.float32),
                    traces_ref=tr_ref.astype(np.float32),
                    trace_phys_pred=_extract_physical_roi_traces(pred, roi_subset, norm_stats=opt_norm).astype(np.float32),
                    trace_phys_ref=_extract_physical_roi_traces(opt_ref, roi_subset, norm_stats=opt_norm).astype(np.float32),
                    peak_frame=peak,
                    photon_reduction=np.float32(factor),
                    norm_offset=np.float32(opt_norm.get("offset", 0.0)),
                    norm_scale=np.float32(opt_norm.get("scale", 1.0)),
                    norm_dark_b0=np.float32(opt_norm.get("dark_b0", 0.0)),
                )
                preview_path = str(preview_file)

            # Fix 9 / S2 / M1 / U1: optionally export per-movie physical prediction cache.
            # R5: one dump file per ``(sample_id, arm, ky, pattern, factor)`` under
            # the caller-provided ky-specific directory.  Uncompressed ``np.savez``
            # is used deliberately: ``savez_compressed`` costs ~90 s / 0.84 GB file
            # while plain ``savez`` costs ~2.7 s (the cache lives on /ssd2).
            pred_dump_path = None
            if dump_pred_dir is not None:
                pred_dump_path = str(dump_pred_dir / f"{sample_id}__{factor:g}__ky{ky_cli}__{name}.npz")
                dump_payload: dict[str, Any] = {
                    "mu": np.asarray(pred, dtype=dump_pred_dtype),
                    "var": np.asarray(var, dtype=dump_pred_dtype),
                    "mask": np.asarray(arm_inputs["mask"], dtype=np.uint8),
                    "y_obs_norm": np.asarray(arm_inputs["y_obs"], dtype=dump_pred_dtype),
                    "norm_offset": np.float64(opt_norm.get("offset", 0.0)),
                    "norm_scale": np.float64(opt_norm.get("scale", 1.0)),
                    "norm_dark_b0": np.float64(opt_norm.get("dark_b0", 0.0)),
                    "alpha_override": np.float64(alpha_override),
                    "read_var_override": np.float64(read_var_override),
                    "dark_offset_norm": np.float64(dark_offset_norm),
                    "photon_reduction": np.float64(factor),
                    "static_arm": np.uint8(arm in STATIC_SPEC_ARMS),
                    "spec_tag": np.array(arm_spec.tag),
                    "ky": np.int64(ky_cli),
                    "pattern": np.array(str(arm_spec.pattern)),
                    "arm": np.array(str(name)),
                    "sample_id": np.array(str(sample_id)),
                    "arm_dist_map_mode": np.array(str(arm_dist_mode)),
                    "fps_hz": np.float64(fps_hz),
                    "pixel_um": np.float64(pixel_um),
                    "f0_floor": np.float64(f0_floor_shared),
                    "catalog_sha256": np.array(str(ref_cat["catalog_sha256"])),
                    "mask_sha256": np.array(cache_key["mask_sha"]),
                    "dump_full_video": np.uint8(dump_full_video),
                }
                # R5 M1: pre-fusion model prior (BEFORE PG-DC) in normalized units.
                # T2/T1 emit both from the same forward pass, so M1 can recompute
                # none/hard/soft offline without any new inference.
                if "mu_raw" in out:
                    dump_payload["mu_raw_norm"] = np.asarray(out["mu_raw"], dtype=dump_pred_dtype)
                if "var_prior" in out:
                    dump_payload["var_prior_norm"] = np.asarray(out["var_prior"], dtype=dump_pred_dtype)
                # R6/M: pre-concatenation single-forward 4-way fusion volumes.
                if "fusion_volumes" in out and isinstance(out.get("fusion_volumes"), dict):
                    for _fm, _fv in out["fusion_volumes"].items():
                        dump_payload[f"fusion_{_fm}_norm"] = np.asarray(_fv, dtype=dump_pred_dtype)
                    dump_payload["fixed_blend_weight"] = np.float64(float(args.fixed_blend_weight))
                if not dump_full_video:
                    for key in ("mu", "var", "mask", "y_obs_norm", "mu_raw_norm", "var_prior_norm"):
                        dump_payload.pop(key, None)
                # U1 / M1 ROI traces in PHYSICAL domain (same transform as scoring).
                # ``mu`` is kept above because S2's prediction-cache reader requires it.
                dump_payload.update(_segment_traces_payload(
                    pred, var, opt_ref, masks, opt_norm, ref_cat,
                    f0_floor=f0_floor_shared, alpha=alpha_override,
                    read_var=read_var_override, obs_mask=arm_inputs["mask"],
                    frame_offset=0,
                ))
                np.savez(pred_dump_path, **dump_payload)

            dump_val_exports: list[str] = []
            if dump_calib_events and (arm not in ANALYTIC_ARMS) and models:
                # R5 U1 / M1: export the 00.08 calibration segment [calib_start, end)
                # (predicted-event features + labels for U1's independent calibrator)
                # and the dev segment [0, dev_frames) (for M1's dev-locked T1 convex
                # blend) from the SAME inference pass — no extra GPU run needed.
                for split_name in ("calib", "dev"):
                    exp_key = (split_name, name, float(factor))
                    if exp_key in val_export_done:
                        continue
                    try:
                        prep_v = _ensure_val_split(split_name, float(factor), arm_spec, arm_dist_map_mode=arm_dist_mode)
                        out_v = _infer_models(
                            models, prep_v["ref_norm"], device,
                            window_d=args.window_d, overlap_d=args.overlap_d,
                            tile_xy=tile_xy, overlap_xy=overlap_xy,
                            voxel_um=(1.0, prep_v["pixel_um"], prep_v["pixel_um"]),
                            alpha_override=float(prep_v["alpha_override"]),
                            read_var_override=float(prep_v["read_var_override"]),
                            precomputed_inputs=prep_v, return_pre_dc=True,
                        )
                        if not (np.isfinite(out_v["mu"]).all() and np.isfinite(out_v["var"]).all()):
                            raise ValueError(f"non-finite validation prediction ({split_name}) from {arm}")
                        p = _export_val_segment(
                            split_name, name, float(factor), out_v["mu"], out_v["var"], prep_v,
                            arm_spec, arm_dist_mode,
                            mu_raw=out_v.get("mu_raw"), var_prior=out_v.get("var_prior"),
                            save_full_dev_video=True,
                        )
                        if p:
                            dump_val_exports.append(p)
                            val_export_done.add(exp_key)
                        out_v = None
                    except Exception as exc:  # pragma: no cover - defensive
                        print(f"    WARN val-segment export failed ({split_name}, {arm}): {exc}", flush=True)

            # R6/Q1: unified physical-domain (raw_roi0 primary + signed/raw_pix0
            # sensitivity), single-event-table scoring against the frozen raw-ADU
            # catalog, full-reference peak amplitudes, silent-ROI FP, unilateral
            # near-neighbor crosstalk, 19-point fixed-z FROC and 31-shift null.
            r6_unified: dict[str, Any] | None = None
            if not bool(args.no_r6_unified):
                try:
                    r6_unified = evaluate_traces_against_frozen_catalog(
                        pred, masks, ref_cat, norm_stats=opt_norm,
                        z_thresh_pred=float(ref_cat.get("z_thresh", 3.0)),
                        primary_mode="raw_roi0", local_baseline_window=5,
                        pixel_um=pixel_um,
                        return_event_table=False,
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    r6_unified = {"error": str(exc)}

            row = {
                "sample_id": sample_id,
                "arm": name,
                "photon_reduction": factor,
                "dark_b0_mode": str(args.dark_b0_mode),
                "anchor_version": str(arm_anchor_version),
                "r6_unified": r6_unified,
                "tier": "same_lab_unseen" if sample_id == "neurofinder.02.01" else "external_lab",
                "spec_tag": arm_spec.tag,
                "ky": int(arm_spec.ky),
                "pattern": str(arm_spec.pattern),
                "arm_dist_map_mode": str(arm_dist_mode),
                "mask_sha256": cache_key["mask_sha"],
                "cache_key": cache_key,
                "cache_key_ok": True,
                "metrics": functional,
                "cnr": cnr,
                "roi_picp90": roi_picp90,
                "roi_half_width_median": roi_extra.get("half_width_median"),
                "roi_half_width_p90": roi_extra.get("half_width_p90"),
                "roi_active_peak_coverage": roi_extra.get("active_peak_coverage"),
                "roi_all_ref_peak_coverage": roi_extra.get("all_ref_peak_coverage"),
                "roi_n": roi_extra.get("n_roi"),
                "roi_n_obs": roi_extra.get("n_obs"),
                "roi_risk_coverage": roi_risk,
                "equal_precision_recall": equal_precision_recall,
                "strata": strata,
                "roi_diagnostics": {
                    "fp_per_min_per_cell": roi_diag["fp_per_min_per_cell"],
                    "unified_ref_denominator_diagnostic": roi_diag["unified_ref_denominator_diagnostic"],
                    "total_extra_events": roi_diag["total_extra_events"],
                    "total_matched_events": roi_diag["total_matched_events"],
                    "total_gt_events": roi_diag["total_gt_events"],
                    "total_pred_events": roi_diag.get("total_pred_events"),
                    "sum_roi_fp_equals_total": roi_diag.get("sum_roi_fp_equals_total"),
                    "sum_roi_tp_equals_total": roi_diag.get("sum_roi_tp_equals_total"),
                    "f0_floor": f0_floor_shared,
                    "per_roi_csv": None,
                },
                "roi_calibration": roi_calib_meta,
                "preview_path": preview_path,
                "pred_dump_path": pred_dump_path,
                "val_event_exports": dump_val_exports,
                "pg_alpha_override": alpha_override,
                "pg_read_var_override": read_var_override,
                "dark_offset_norm": dark_offset_norm,
                "noise_source": arm_inputs["noise_source"],
                "noise_fallback": arm_inputs["noise_fallback"],
                "noise_fallback_reason": arm_inputs["noise_fallback_reason"],
                "norm_stats": {k: float(v) for k, v in opt_norm.items() if isinstance(v, (int, float))},
                "calibration": calibration_cache[cal_key].to_dict() if cal_key in calibration_cache else None,
                "zero_retraining_eval": True,
                "dev_split": {"frame_start": 0, "frame_end": dev_frames,
                              "fps_hz": float(by_id[val_id].get("fps_hz", 7.0)) if val_id else float(fps_hz)},
                "calib_split": {"frame_start": calib_start, "frame_end": int(ref.shape[0])},
                "ref_catalog_sha256": ref_cat["catalog_sha256"],
                "ref_catalog_min_distance_frames": int(ref_cat["min_distance_frames"]),
                "ref_catalog_tol_frames": int(ref_cat["tol_frames"]),
                "ref_catalog_f0_floor": float(ref_cat["f0_floor"]),
            }
            if row_path:
                _atomic_json(row_path, row)
            rows.append(row)
            print(f"    image/functional={t_cnr - t_metrics:.1f}s CNR={t_roi - t_cnr:.1f}s ROI+write={time.perf_counter() - t_roi:.1f}s", flush=True)
            pred = var = out = None
            print(
                f"  {sample_id} f={factor:g}x {name:26s}: F1={functional.get('event_f1', float('nan')):.3f}, "
                f"r={functional.get('dff_pearson_median', float('nan')):.3f}, "
                f"CNR_err={cnr['all']['cnr_gt_err']['median']:.2f}, "
                f"PICP90={f'{roi_picp90:.3f}' if roi_picp90 is not None else 'NA'} ({time.perf_counter() - t_arm:.1f}s)",
                flush=True,
            )
        sparse_inputs = None
        i0 = mask = None
        print(f"  [{sample_id} f={factor:g}x done in {time.perf_counter() - t_fac:.1f}s]", flush=True)

    if current_pkg_data is not None:
        current_pkg_data = None
    ref_catalog_summary = {
        sid: {
            "catalog_sha256": cat["catalog_sha256"],
            "n_events": int(cat["catalog_payload"]["n_events"]),
            "f0_floor": float(cat["f0_floor"]),
            "min_distance_frames": int(cat["min_distance_frames"]),
            "tol_frames": int(cat["tol_frames"]),
            "z_thresh": float(cat["z_thresh"]),
            "baseline_percentile": float(cat["baseline_percentile"]),
        }
        for sid, cat in ref_catalog_cache.items()
    }
    result = {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v2_q0",
        "protocol": "S1_crosslab",
        "ky": int(ky_cli),
        "ky_choices": (2, 4, 8),
        "dump_pred_dir": None if dump_pred_dir is None else str(dump_pred_dir),
        "dump_full_video": bool(dump_full_video),
        "dump_calib_events": bool(dump_calib_events),
        "zero_retraining_eval": True,
        "weights_dtype": "float32",
        "is_preliminary": is_preliminary,
        "completed_runs_count": completed_runs_count,
        "total_planned_runs": 16,
        "completed_neural_arm_count": int(len(completed_neural_arms)),
        "total_neural_arms_requested": int(len(neural_arms)),
        "completed_neural_arms": completed_neural_arms,
        "pending_neural_arms": pending_neural_arms,
        "canonical_arms": list(ALL_ARMS),
        "arms_evaluated": list(arms_to_eval),
        "eval_native_at_all_factors": bool(args.eval_native_at_all_factors),
        "max_frames": int(args.max_frames),
        "val_frames": int(args.val_frames),
        "rows": rows,
        "invalid_predictions": invalid_predictions,
        "package_frames": package_frames,
        "best_checkpoints": checkpoint_audit,
        "inference_tiles": {"window_d": args.window_d, "overlap_d": args.overlap_d, "tile_xy": tile_xy, "overlap_xy": overlap_xy},
        "inference_protocol": dict(inference_protocol),
        "checkpoint_sha256": checkpoint_sha_by_arm,
        "f0_floor_scoring_contract": "frozen_raw_adu_catalog_shared_floor_and_frozen_reference_events",
        "reference_upper_bound": {"arm_id": "Dense_self_check", "label": "Dense self-check", "implemented_sparc": False},
        "n_rows": len(rows),
        "photon_factors": factors,
        "evaluation_order": "factor_first" if args.factor_order_first else "package_first",
        "evaluated_factors": sorted({float(row["photon_reduction"]) for row in rows}),
        "curated_roi_policy": "reference_only_deterministic",
        "r6_q1": {
            "dark_b0_mode": str(args.dark_b0_mode),
            "primary_physical_mode": "raw_roi0",
            "sensitivity_modes": ["signed", "raw_pix0"],
            "unified_evaluator": "evaluate_traces_against_frozen_catalog",
            "froc_z_grid": [round(1.5 + 0.25 * i, 2) for i in range(19)],
            "time_shift_null_n": 31,
            "save_fusion_modes": bool(args.save_fusion_modes),
            "fixed_blend_weight": float(args.fixed_blend_weight),
            "gauss_sigma_fix": "selected_on_real_degraded_observation_y_obs",
        },
        "r5_q0": {
            "ref_catalog_source": "raw_ADU_float64_no_b0_subtraction",
            "ref_catalogs": ref_catalog_summary,
            "matcher": str(args.matcher),
            "dist_map_mode": dist_map_mode,
            "dev_calib_separation": {
                "dev_frames": [0, dev_frames],
                "calib_start": calib_start,
                "dev_usage": "gaussian_sigma + threshold + working point (dev movie own FPS)",
                "calib_usage": "split-conformal + event risk calibration",
            },
            "fixes": [
                "fix1_yflip_single_mask", "fix2_sampling_spec_ext", "fix3_fp_exact_matcher",
                "fix4_ref_catalog_frozen", "fix5_shared_inference", "fix6_raw_adu_catalog_and_f0_floor",
                "fix7_timing_bench", "newA_dev_calib_split", "newB_per_arm_spec_inputs",
                "newF_event_window_support", "newG_rezero_and_cache_key", "newH_float64_canonical_sha",
                "newI_pre_dc_outputs",
            ],
            "code_sha": _CODE_SHA,
        },
        "r4_01_input_independence": {
            "pipeline": "mask_first_then_obs_only_norm_and_noise_estimate",
            "noise_estimation": str(args.noise_estimation),
            "simulator_uses_known_noise_stats_for_observation_generation_only": True,
            "reconstruction_inputs": "strictly (Y_obs, M, i0, dist) from degraded sparse stream only",
            "roi_target_domain": "physical_positive_fluorescence_DeltaF/F",
            "calibration_scope": "per-(arm,factor,spec) validation segment with same obs-only pipeline",
        },
    }
    save_json(assert_v2_writable_path(args.out_json), result)

    evaluated_factors = result["evaluated_factors"]
    if is_preliminary:
        if arms_to_eval != list(ALL_ARMS):
            # Targeted subset evaluation (e.g. R4-05 single-weight eval): the 16-run
            # Wave 1 completeness counter is meaningless here, say what actually ran.
            status_note = (
                f"**Targeted subset evaluation**: arm(s) {', '.join(f'`{a}`' for a in arms_to_eval)}; "
                f"{len(rows)} rows; max_frames={args.max_frames or 'full'}; "
                f"photon factors: {', '.join(f'{f:g}' for f in factors)}."
            )
        else:
            status_note = (
                f"**Preliminary preview**: {completed_runs_count}/16 completed runs evaluated "
                f"(pending: {', '.join(pending_neural_arms) or 'none'}; "
                f"max_frames={args.max_frames or 'full'}; photon factors requested: {', '.join(f'{f:g}' for f in factors)})."
            )
    else:
        status_note = "Complete Wave 1 evaluation (16/16 runs, full-length movies)."
    if not is_preliminary and len(evaluated_factors) < 4:
        status_note = (
            f"**Partial subset**: 16/16 runs evaluated at full length for photon factor(s) "
            f"{', '.join(f'{f:g}×' for f in evaluated_factors)}. "
            f"Factors not yet evaluated: {', '.join(f'{f:g}×' for f in factors if f not in evaluated_factors)}."
        )
    md = [
        "# Phase 2 Neurofinder Wave 1",
        "",
        status_note,
        "Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.",
        "Dense self-check is the exact clean reference (not an implemented SPARC reconstruction); IRIS-style is a self-built approximate baseline.",
        "ROI PICP and selective MSE/AURC use the same physical-domain ΔF/F transform, non-negative clamp, P20 F0 and F0 floor.",
        "Equal-precision recall and brightness/observed-row strata are validation-frozen diagnostics (see JSON per row).",
        f"Test frame counts: {package_frames}. Non-finite prediction rows: {len(invalid_predictions)} (see JSON).",
    ]
    # Historical Wave 1 notes: only print them when the corresponding legacy arms
    # were actually evaluated, so they never leak into R4 reports.
    if "lp6x_ad_recon_no_dc" in arms_to_eval:
        md.append("6× No-DC: validation loss/PSNR/NLL were non-finite at update 4000; best checkpoint selected at update 400.")
    if "lp6x_ad_recon_pg_dc" in arms_to_eval:
        md.append("6× PG-DC: final validation NLL ≈25,695; best checkpoint selected by functional score at update 800, not by NLL.")
    md += [
        "",
        "| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_arm_f1: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if float(row["photon_reduction"]) == 1.0:
            by_arm_f1.setdefault(row["arm"], []).append(row)
    for arm in arms_to_eval:
        ar = by_arm_f1.get(arm, [])
        if not ar:
            md.append(f"| `{arm}` | pending | 0 | — | — | — | — | — | — |")
            continue
        r_med = float(np.nanmean([x["metrics"].get("dff_pearson_median", np.nan) for x in ar]))
        f1 = float(np.nanmean([x["metrics"].get("event_f1", np.nan) for x in ar]))
        dr = float(np.nanmean([x["metrics"].get("delta_r_near_abs", np.nan) for x in ar]))
        c_pool = float(np.nanmean([x["cnr"]["all"]["cnr_spat_pool"]["median"] for x in ar]))
        c_err = float(np.nanmean([x["cnr"]["all"]["cnr_gt_err"]["median"] for x in ar]))
        picp = [float(x["roi_picp90"]) for x in ar if x.get("roi_picp90") is not None]
        picp_s = f"{float(np.nanmean(picp)):.4f}" if picp else "NA"
        label = "Dense self-check" if arm == "Dense_self_check" else ("IRIS-style (self-built)" if arm == "iris_static_ky4" else arm)
        status = "partial" if len(ar) != len(test_ids) else "done"
        md.append(f"| `{label}` | {status} | {len(ar)} | {r_med:.4f} | {f1:.4f} | {dr:.4f} | {c_pool:.3f} | {c_err:.3f} | {picp_s} |")

    assert_v2_writable_path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} ({len(rows)} rows) and {args.out_md} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
