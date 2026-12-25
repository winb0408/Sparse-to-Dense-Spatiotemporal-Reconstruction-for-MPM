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
    compute_dff,
    detect_calcium_transients,
    evaluate_functional_movie,
    evaluate_single_neuron_traces,
    extract_roi_traces,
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
)

ANALYTIC_ARMS: frozenset[str] = frozenset({
    "I0_static",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "Dense_self_check",
})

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


def _load_model(path: Path) -> torch.nn.Module:
    # Keep all checkpoint weights on host RAM; only one model is resident on
    # the selected GPU during a tiled inference pass.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_v2_model(ck["config"]).to("cpu").float().eval()
    model.load_state_dict(ck["model"])
    model._spur_sampling_cfg = dict(ck["config"].get("sampling", {}))  # type: ignore[attr-defined]
    return model


def _model_spec(model: torch.nn.Module) -> SamplingSpecV2:
    cfg = getattr(model, "_spur_sampling_cfg", {})
    return SamplingSpecV2(
        axes=str(cfg.get("axes", "TYX")),
        pattern=str(cfg.get("pattern", "psis")),
        ky=int(cfg.get("ky", 4)),
        kz=int(cfg.get("kz", 1)),
        phase_y=int(cfg.get("phase_y", 0)),
    )


def _prepare_sparse_inputs(
    movie: np.ndarray,
    spec: SamplingSpecV2,
    pixel_um: float,
) -> dict[str, np.ndarray]:
    vol = np.asarray(movie, dtype=np.float32)
    mask = generate_mask(vol.shape, spec, axis0_offset=0)
    y_obs = apply_mask(vol, mask)
    i0 = interpolate_sparse(y_obs, mask, axes=spec.axes)
    dist = distance_to_observed(
        mask,
        axes="TYX",
        sampling_dy_dz=(1.0, float(pixel_um)),
        normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3),
    )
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
                )
            )
        finally:
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len(outputs) == 1:
        return {
            "mu": outputs[0]["mu"].astype(np.float32, copy=False),
            "var": np.maximum(outputs[0]["var"], 1e-8).astype(np.float32, copy=False),
            "i0": outputs[0]["i0"],
            "mask": outputs[0]["mask"],
        }
    mus = np.stack([o["mu"] for o in outputs], axis=0)
    vars_ = np.stack([o["var"] for o in outputs], axis=0)
    mu = np.mean(mus, axis=0)
    var = np.mean(vars_ + mus * mus, axis=0) - mu * mu
    return {
        "mu": mu.astype(np.float32),
        "var": np.maximum(var, 1e-8).astype(np.float32),
        "i0": outputs[0]["i0"],
        "mask": outputs[0]["mask"],
    }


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
) -> dict[str, Any]:
    """R4-01 P0-1 unified obs-only pipeline.

    Order is strict: (1) deterministic sparse mask on the degraded observation,
    (2) ``norm_stats`` fitted ONLY from pixels with ``mask=1`` of this degraded
    segment, (3) ``(alpha, read_var)`` estimated either blind from the degraded
    observed pixels (default) or from independent instrument calibration
    metadata propagated with the same obs-only normalisation.  No dense
    reference pixel is read anywhere here.
    """
    mask = generate_mask(degraded_raw.shape, spec, axis0_offset=0)
    st = fit_movie_obs_norm(degraded_raw, obs_mask=mask, black_border=black_border)
    y_obs_raw = np.where(mask, degraded_raw, np.float32(0.0))
    rec_for_noise = dict(rec)
    rec_for_noise["norm_stats"] = st
    if noise_estimation == "calibrated_metadata":
        est = estimate_obs_noise_calibrated(rec_for_noise, photon_reduction=float(factor))
    else:
        est = estimate_obs_noise_blind(y_obs_raw, mask, st)
    norm_f = (y_obs_raw - float(st["offset"])) / max(float(st["scale"]), 1e-6)
    norm_f = np.clip(norm_f, -0.2, 4.0).astype(np.float32, copy=False)
    i0 = interpolate_sparse(norm_f, mask, axes=spec.axes)
    dist = distance_to_observed(
        mask,
        axes="TYX",
        sampling_dy_dz=(1.0, float(pixel_um)),
        normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3),
    )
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


def _fit_roi_calibration(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray, norm_stats: dict[str, float]):
    """R4-01 P1-1/P1-3: fit ROI ΔF/F conformal residual quantile in PHYSICAL domain.

    Scores and calibration share ``_extract_physical_roi_traces`` (physical
    inverse transform, non-negative clamp, P20 F0, same F0 floor).  Returns the
    calibration object plus target metadata.
    """
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    dff_pred, f0_pred = compute_dff(pred_tr)
    dff_ref, _ = compute_dff(ref_tr)
    # ROI-level predictive sigma in physical ΔF/F units: propagate pixel physical
    # variance through the same scale/shift and F0 floor.
    scale = float(norm_stats.get("scale", 1.0)) if norm_stats else 1.0
    var_tr = extract_roi_traces(var, masks) * (scale ** 2)
    sigma = np.sqrt(np.maximum(var_tr, 1e-12)) / np.maximum(np.abs(f0_pred), 1e-4)[:, None]
    residual = np.abs(dff_pred - dff_ref) / np.maximum(sigma, 1e-6)
    cal = fit_split_conformal(np.zeros_like(residual), np.ones_like(residual), residual, alpha=0.10, fit_tau=False)
    return {"calib": cal, "target_domain": "physical_dFF_ROI", "f0_percentile": 20.0,
            "f0_floor": "max(eps=1e-4, 0.05*median(|f0|))", "nonneg_clamp": True,
            "sigma_physical_scale": scale}


def _roi_coverage_and_risk(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray, calib_bundle: dict[str, Any]):
    """Evaluate ROI-ΔF/F PICP@90 and risk curve using the SAME physical-domain transform as scoring.

    R4-01 P1-1/P1-3: returns a dict with per-ROI/summary diagnostics (PICP@90,
    half-width median/P90, active-peak coverage, risk curve) instead of only the
    scalar coverage.  Callers unpack the dict.
    """
    norm_stats = calib_bundle.get("norm_stats") if isinstance(calib_bundle, dict) else None
    cal = calib_bundle["calib"] if isinstance(calib_bundle, dict) else calib_bundle
    scale = float(norm_stats.get("scale", 1.0)) if norm_stats else float(calib_bundle.get("sigma_physical_scale", 1.0)) if isinstance(calib_bundle, dict) else 1.0
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    dff_pred, f0_pred = compute_dff(pred_tr)
    dff_ref, f0_ref = compute_dff(ref_tr)
    var_tr = extract_roi_traces(var, masks) * (scale ** 2)
    sigma = np.sqrt(np.maximum(var_tr, 1e-12)) / np.maximum(np.abs(f0_pred), 1e-4)[:, None]
    half = float(cal.q_conformal) * sigma
    err = np.abs(dff_ref - dff_pred)
    hits = err <= half
    # Active-peak coverage: at each ROI's reference transient peak frame (p99.5 ref dff),
    # check if the error lies within the half-width at that frame.
    active_peak_hits = []
    for k in range(dff_ref.shape[0]):
        pk = int(np.argmax(dff_ref[k])) if dff_ref[k].size else 0
        active_peak_hits.append(bool(hits[k, pk]))
    return {
        "picp90": float(np.mean(hits)),
        "half_width_median": float(np.median(half)),
        "half_width_p90": float(np.percentile(half, 90)),
        "active_peak_coverage": float(np.mean(active_peak_hits)),
        "n_roi": int(dff_ref.shape[0]),
        "n_obs": int(hits.size),
        "risk_coverage": risk_coverage_curve(err, half),
    }


def _fit_gauss_sigma(movie: np.ndarray, pattern: str) -> float:
    """Select Gaussian null sigma on validation dense clip (never test) and return sigma."""
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=4, kz=1)
    mask = generate_mask(movie.shape, spec)
    i0 = interpolate_sparse(apply_mask(movie, mask), mask, axes="TYX")
    best_sigma, best_mse = 0.8, float("inf")
    for sigma in (0.3, 0.5, 0.8, 1.0, 1.4):
        candidate = gaussian_smooth_baseline(i0, (sigma, sigma, sigma))
        mse = float(np.mean((candidate - movie) ** 2))
        if mse < best_mse:
            best_sigma, best_mse = sigma, mse
    return best_sigma


def _roi_trace_diagnostics(
    pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray,
    norm_stats: dict[str, float], *, pixel_um: float, fps_hz: float,
) -> dict[str, Any]:
    """R4-01 P1-1/P1-3 per-ROI physical-domain diagnostics."""
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    dff_p, f0_p = compute_dff(pred_tr)
    dff_g, f0_g = compute_dff(ref_tr)
    # Per-ROI event F1 with the unified physical ΔF/F domain; call per ROI to retain
    # precision/recall per ROI as requested (R4-01 P1-1/P1-3).
    per_roi = []
    total_extra = 0
    total_matched = 0
    total_gt = 0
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
            base[key] = float(ev.get(key, float("nan")))
        per_roi.append(base)
        n_gt = float(ev.get("n_gt_events", 0.0))
        tp = round(n_gt * float(ev.get("event_recall", 0.0)))
        prec = float(ev.get("event_precision", 1.0))
        fp = round(tp / max(prec, 1e-9) - tp) if tp > 0 else round(float(ev.get("n_pred_events", 0.0)))
        total_extra += max(int(fp), 0)
        total_matched += int(tp)
        total_gt += int(round(n_gt))
    n_rois = dff_p.shape[0]
    t_len = dff_p.shape[1] if dff_p.ndim > 1 else 0
    fps = max(float(fps_hz), 1e-6)
    dur_min = (t_len / fps) / 60.0 if t_len else 1.0
    fp_per_min_cell = float(total_extra / max(dur_min * max(n_rois, 1), 1e-9))
    # unified reference denominator diagnostic (ΔF/F re-normalized to reference F0)
    dff_p_unified = (pred_tr - f0_g[:, None]) / np.maximum(np.abs(f0_g[:, None]), np.maximum(1e-4, 0.05 * np.median(np.abs(f0_g)) if f0_g.size else 1e-4))
    ev_unified = evaluate_single_neuron_traces(dff_p_unified, dff_g, fps_hz=fps_hz, match_tol_ms=250.0)
    return {
        "per_roi": per_roi,
        "fp_per_min_per_cell": fp_per_min_cell,
        "unified_ref_denominator_diagnostic": {
            "event_f1": float(ev_unified.get("event_f1", float("nan"))),
            "event_precision": float(ev_unified.get("event_precision", float("nan"))),
            "event_recall": float(ev_unified.get("event_recall", float("nan"))),
            "dff_pearson_median": float(ev_unified.get("dff_pearson_median", float("nan"))),
        },
        "total_extra_events": int(total_extra),
        "total_matched_events": int(total_matched),
        "total_gt_events": int(total_gt),
    }


def _extract_dff_arrays(pred: np.ndarray, ref: np.ndarray, masks: np.ndarray, norm_stats: dict[str, float]):
    pred_tr = _extract_physical_roi_traces(pred, masks, norm_stats=norm_stats)
    ref_tr = _extract_physical_roi_traces(ref, masks, norm_stats=norm_stats)
    dff_p, f0_p = compute_dff(pred_tr)
    dff_g, f0_g = compute_dff(ref_tr)
    return dff_p, dff_g, f0_p, f0_g, pred_tr, ref_tr


def _matched_precision_at_threshold(dff_p: np.ndarray, dff_g: np.ndarray, *, fps_hz: float, z_thresh: float,
                                     match_tol_ms: float = 250.0) -> dict[str, float]:
    """Pooled event precision/recall/F1 when detection threshold z_thresh is fixed."""
    tp = fp = fn = 0
    for k in range(dff_p.shape[0]):
        ev_g = detect_calcium_transients(dff_g[k], z_thresh=z_thresh)
        ev_p = detect_calcium_transients(dff_p[k], z_thresh=z_thresh)
        tol = max(1, int(round(float(match_tol_ms) * float(fps_hz) / 1000.0)))
        used: set[int] = set()
        for g_pk in ev_g["peaks"]:
            best_pi, best_d = -1, tol + 1
            for pi, p_pk in enumerate(ev_p["peaks"]):
                if pi in used:
                    continue
                d = abs(int(p_pk) - int(g_pk))
                if d <= tol and d < best_d:
                    best_d, best_pi = d, pi
            if best_pi >= 0:
                used.add(best_pi)
                tp += 1
            else:
                fn += 1
        fp += int(ev_p["peaks"].size) - len(used)
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def _select_threshold_on_val(
    dff_p: np.ndarray, dff_g: np.ndarray, *, fps_hz: float, target_precision: float = 0.50,
    cand: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
) -> dict[str, float]:
    """R4-02: choose detection z_thresh on validation only so precision >= target."""
    rows = []
    for z in cand:
        m = _matched_precision_at_threshold(dff_p, dff_g, fps_hz=fps_hz, z_thresh=float(z))
        rows.append({"z_thresh": float(z), **m})
    ok = [r for r in rows if r["precision"] >= float(target_precision)]
    chosen = min(ok, key=lambda r: r["z_thresh"]) if ok else max(rows, key=lambda r: r["precision"])
    return {"selected_z_thresh": chosen["z_thresh"], "val_precision": chosen["precision"],
            "val_recall": chosen["recall"], "val_f1": chosen["f1"], "target_precision": float(target_precision),
            "grid": rows}


def _df_f_stats_by_strata(
    dff_p: np.ndarray, dff_g: np.ndarray, f0_g: np.ndarray, obs_mask: np.ndarray, masks: np.ndarray,
    *, fps_hz: float,
) -> dict[str, Any]:
    """R4-02: stratified diagnostics by reference brightness and observed-row count per ROI."""
    n = dff_p.shape[0]
    if n == 0:
        return {}
    row_obs = obs_mask.mean(axis=0)  # (H, W)
    per_roi = []
    for k in range(n):
        rm = masks[k]
        obs_rows = float(row_obs[rm].mean()) if rm.any() else 0.0
        mean_row = float(row_obs[rm].mean()) if rm.any() else 0.0
        ev = evaluate_single_neuron_traces(dff_p[k][None], dff_g[k][None], fps_hz=fps_hz, match_tol_ms=250.0)
        per_roi.append({
            "roi": k,
            "ref_brightness": float(f0_g[k]),
            "observed_row_fraction": mean_row,
            "event_f1": float(ev.get("event_f1", float("nan"))),
            "event_precision": float(ev.get("event_precision", float("nan"))),
            "event_recall": float(ev.get("event_recall", float("nan"))),
            "dff_pearson": float(ev.get("dff_pearson_median", float("nan"))),
            "peak_rel_error": float(ev.get("peak_rel_error_mean", float("nan"))),
        })

    def _summary(rows):
        if not rows:
            return {}
        def mean(k):
            v = [r[k] for r in rows if np.isfinite(r[k])]
            return float(np.mean(v)) if v else float("nan")
        return {"n": len(rows), "event_f1": mean("event_f1"), "event_precision": mean("event_precision"),
                "event_recall": mean("event_recall"), "dff_pearson": mean("dff_pearson"),
                "peak_rel_error": mean("peak_rel_error")}

    bright_vals = np.asarray([r["ref_brightness"] for r in per_roi], dtype=float)
    med_b = float(np.median(bright_vals)) if bright_vals.size else 0.0
    bright_rows = [r for r in per_roi if r["ref_brightness"] >= med_b]
    dim_rows = [r for r in per_roi if r["ref_brightness"] < med_b]
    # obs row fraction strata (<=0.25 vs >0.25 typical PSIS coverage)
    low_obs = [r for r in per_roi if r["observed_row_fraction"] <= 0.25]
    high_obs = [r for r in per_roi if r["observed_row_fraction"] > 0.25]
    return {
        "by_ref_brightness": {"bright": _summary(bright_rows), "dim": _summary(dim_rows), "median_f0_ref": med_b},
        "by_observed_row_fraction": {"low_le_0.25": _summary(low_obs), "high_gt_0.25": _summary(high_obs)},
        "per_roi": per_roi,
    }


def _resolve_arm_checkpoints(runs_dir: Path, arm: str, *, completed_only: bool = True) -> list[Path]:
    if arm == "ad_recon_func_psis_ky4_s0":
        rdir = runs_dir / "ad_recon_func_psis_ky4__s0"
        ckpt = rdir / "best.pt"
        if not ckpt.exists() or (completed_only and not (rdir / "summary.json").exists()):
            return []
        return [ckpt]
    if arm == "r4_05_mixed_ad_recon_pg_dc":
        # R4-05 cross-photon mixed training lives under the R4 runs root (symlinked to /ssd2).
        # Accept either ``--runs-dir runs_v2`` or ``--runs-dir runs_v2/phase2_neurofinder``
        # (the R4 root is a sibling of ``phase2_neurofinder`` under ``runs_v2``).
        cands = [
            runs_dir / "r4_20261223" / "r4_05_mixed_ad_recon_pg_dc__s0",
            runs_dir.parent / "r4_20261223" / "r4_05_mixed_ad_recon_pg_dc__s0",
        ]
        rdir = next((c for c in cands if (c / "best.pt").exists()), cands[0])
        ckpt = rdir / "best.pt"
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
    p.add_argument("--out-json", type=Path, default=paths["reports"] / "phase2_neurofinder_results.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase2_neurofinder_results.md")
    p.add_argument("--preview-dir", type=Path, default=paths["reports"] / "phase2_neurofinder_previews")
    p.add_argument("--photon-factors", default="1,4,6,10")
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
    args = p.parse_args(argv)

    completed_only = not bool(args.allow_incomplete)
    tile_xy = int(args.tile_xy) if int(args.tile_xy) > 0 else None
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="phase2_neurofinder_eval")
    preview_dir = assert_v2_writable_path(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))["folds"][0]
    by_id = {str(r["sample_id"]): r for r in records}
    curated = json.loads(args.curated.read_text(encoding="utf-8"))["datasets"]
    noise_stats = json.loads(args.noise_stats.read_text(encoding="utf-8")) if args.noise_stats.exists() else {}
    psis_spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    static_spec = SamplingSpecV2(axes="TYX", pattern="static", ky=4, kz=1)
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
    is_preliminary = completed_runs_count < 16 or int(args.max_frames) > 0 or args.max_packages is not None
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
    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)
        identity = {
            "options": {k: str(v) for k, v in vars(args).items() if k not in {"out_json", "out_md", "resume_dir"}},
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
    matched_precision_cache: dict[tuple[str, float], dict[str, float]] = {}
    calibration_cache: dict[str, Any] = {}
    roi_calibration_cache: dict[str, Any] = {}
    gauss_sigma_cache: dict[str, float] = {}
    # Validation degraded segment cache per (factor, pattern)
    val_prep_by_factor: dict[tuple[float, str], dict[str, Any]] = {}

    val_id = str(split["val"][0]) if split.get("val") else None
    val_clip_cache: np.ndarray | None = None
    val_ref_norm_cache: np.ndarray | None = None
    val_gauss_clip_cache: np.ndarray | None = None
    val_norm_cache: dict[str, float] | None = None
    val_params_cache: dict[str, float] = {}
    val_masks_cache: np.ndarray | None = None
    val_px: float = 1.0
    val_sparse_cache: dict[str, dict[str, Any]] = {}

    def _ensure_val_loaded() -> None:
        nonlocal val_clip_cache, val_ref_norm_cache, val_gauss_clip_cache, val_norm_cache, val_params_cache, val_masks_cache, val_px
        if val_clip_cache is not None or val_id is None:
            return
        t0 = time.perf_counter()
        val_rec = by_id[val_id]
        # Validation calibration segment: degrade val raw with the simulator (known
        # params, 1x here for native calibration transfer), then run the STRICT
        # observation-only pipeline so calibration and test share identical input
        # semantics (R4-01 P0-1 / P1-1).
        val_raw, val_ref, val_noise_params = _load_raw_source(
            val_rec, noise_stats,
            max_frames=int(args.val_frames),
            frame_start=1700,
        )
        val_params_cache = dict(val_noise_params)
        val_rec = dict(val_rec); val_rec["noise_params"] = dict(val_params_cache)
        val_prep = _prepare_obs_only_degraded_inputs(
            rec=val_rec, degraded_raw=val_raw, spec=psis_spec, pixel_um=float(val_rec.get("pixel_um", 1.0)),
            factor=1.0, noise_estimation=args.noise_estimation, black_border=16, noise_seed=20261209,
        )
        val_clip_cache = val_prep["y_obs"]  # observed-only normalized degraded validation segment
        val_ref_norm_cache = apply_robust_norm(np.asarray(val_ref, dtype=np.float32), val_prep["norm_stats"], clip_min=-0.2, clip_max=4.0)
        val_norm_cache = val_prep["norm_stats"]
        val_px = float(val_rec.get("pixel_um", 1.0))
        # Keep full validation observed stream (not zeroed) for calibration: predict on obs_mask too
        val_prep["y_obs"] = val_clip_cache
        val_sparse_cache["psis"] = val_prep
        val_sparse_cache["static"] = _prepare_obs_only_degraded_inputs(
            rec=val_rec, degraded_raw=val_raw, spec=static_spec, pixel_um=val_px,
            factor=1.0, noise_estimation=args.noise_estimation, black_border=16, noise_seed=20261209,
        )
        val_masks_cache = read_neurofinder_rois(val_rec["regions_path"], val_clip_cache.shape[1:])
        val_gauss_clip_cache = np.asarray(val_ref_norm_cache, dtype=np.float32)
        print(f"Loaded val package {val_id}: cal_clip={val_clip_cache.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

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
                if "sparse_inputs" in locals():
                    del sparse_inputs
                if "stressed" in locals():
                    del stressed
                i0 = None
                current_pkg_data = None
            t_pkg = time.perf_counter()
            rec = by_id[sample_id]
            # Raw native + dense reference (reference used ONLY for scoring / simulation).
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
            cnr_geom = precompute_neurofinder_cnr_geometry(ref, masks, pixel_um=pixel_um)
            peak_frames_ref = reference_peak_frames(ref, masks)
            seen_pkgs += 1
            current_pkg = sample_id
            current_pkg_data = ("loaded",)
            print(
                f"[{seen_pkgs}/{len(test_ids)}] {sample_id}: shape={ref.shape}, rois={masks.shape[0]}, "
                f"prep={time.perf_counter() - t_pkg:.1f}s",
                flush=True,
            )
        else:
            pixel_um = float(by_id[sample_id].get("pixel_um", 1.0))
            fps_hz = float(by_id[sample_id].get("fps_hz", 7.5))

        t_fac = time.perf_counter()
        cached = {}
        if resume_dir is not None:
            for arm in arms_to_eval:
                path = resume_dir / f"{sample_id}__{factor:g}__{arm}.json"
                if path.is_file():
                    entry = json.loads(path.read_text())
                    preview = entry.get("preview_path")
                    if not preview or Path(preview).is_file():
                        cached[arm] = entry
            expected = [arm for arm in arms_to_eval
                        if (args.eval_native_at_all_factors or factor == 1.0 or arm not in TRACK_A_ARMS)
                        and (arm in ANALYTIC_ARMS or checkpoints_by_arm[arm])]
            if all(arm in cached for arm in expected):
                for arm in expected:
                    entry = cached[arm]
                    (invalid_predictions if entry.get("invalid") else rows).append(entry)
                print(f"  {sample_id} f={factor:g}x: resumed all {len(expected)} outcomes", flush=True)
                continue

        # R4-01 P0-1: simulator degrades the raw observation (known params) FIRST; then
        # all observation-side quantities (norm_stats, i0, dist, alpha, read_var) are
        # derived strictly from the degraded sparse (Y_obs, M) with zero reference access.
        degraded_raw = _degrade_raw(raw_movie, movie_params, factor, seed=20261209)
        rec_with_noise = dict(by_id[sample_id])
        rec_with_noise["noise_params"] = dict(movie_params)
        prep_psis = _prepare_obs_only_degraded_inputs(
            rec=rec_with_noise, degraded_raw=degraded_raw, spec=psis_spec,
            pixel_um=pixel_um, factor=factor, noise_estimation=args.noise_estimation,
            black_border=16, noise_seed=20261209,
        )
        prep_static = _prepare_obs_only_degraded_inputs(
            rec=rec_with_noise, degraded_raw=degraded_raw, spec=static_spec,
            pixel_um=pixel_um, factor=factor, noise_estimation=args.noise_estimation,
            black_border=16, noise_seed=20261209,
        )
        # NOTE (R4-01 P0-1): each arm has its own obs-only norm_stats (psis vs static
        # mask partitions give different observed pixel sets!).  The scoring reference
        # MUST be normalized with the SAME arm norm_stats so predictions and target
        # share one normalized domain.  Built lazily inside the arm loop below.
        sparse_inputs = {"psis": prep_psis, "static": prep_static}
        print(
            f"  {sample_id} f={factor:g}x prep in {time.perf_counter() - t_fac:.1f}s "
            f"(noise={prep_psis['noise_source']}, fallback={prep_psis['noise_fallback']})",
            flush=True,
        )

        for arm in arms_to_eval:
            if (not args.eval_native_at_all_factors) and arm in TRACK_A_ARMS and factor != 1.0:
                continue
            if arm not in ANALYTIC_ARMS and not checkpoints_by_arm[arm]:
                continue
            if arm in cached:
                entry = cached[arm]
                (invalid_predictions if entry.get("invalid") else rows).append(entry)
                print(f"  {sample_id} f={factor:g}x {arm}: resumed", flush=True)
                continue
            row_path = resume_dir / f"{sample_id}__{factor:g}__{arm}.json" if resume_dir else None
            t_arm = time.perf_counter()
            print(f"  {sample_id} f={factor:g}x {arm}: started", flush=True)
            arm_inputs = sparse_inputs["static"] if arm in {"I0_static", "I0_gauss_static"} else sparse_inputs["psis"]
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
            if arm == "Dense_self_check":
                pred = opt_ref
                var = np.full(opt_ref.shape, 1e-8, dtype=np.float32)
                name = arm
            elif arm in {"I0_static", "I0_gauss_static"}:
                i0 = arm_inputs["i0"]
                if arm == "I0_gauss_static":
                    if "static" not in gauss_sigma_cache and val_id is not None:
                        _ensure_val_loaded()
                        gauss_sigma_cache["static"] = _fit_gauss_sigma(val_gauss_clip_cache, "static")  # type: ignore[arg-type]
                    pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get("static", 0.8),) * 3)
                else:
                    pred = i0
                var = np.full(arm_inputs["i0"].shape, 1e-4 if arm == "I0_gauss_static" else 1e-6, dtype=np.float32)
                name = arm
            elif arm in {"I0_psis_st", "I0_gauss_psis"}:
                mask = arm_inputs["mask"]
                if arm == "I0_psis_st":
                    pred = interpolate_sparse(arm_inputs["y_obs"], mask, axes="TYX", temporal_blend=0.5)
                else:
                    i0 = arm_inputs["i0"]
                    if "psis" not in gauss_sigma_cache and val_id is not None:
                        _ensure_val_loaded()
                        gauss_sigma_cache["psis"] = _fit_gauss_sigma(val_gauss_clip_cache, "psis")  # type: ignore[arg-type]
                    pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get("psis", 0.8),) * 3)
                var = np.full(arm_inputs["i0"].shape, 1e-4 if arm == "I0_gauss_psis" else 1e-6, dtype=np.float32)
                name = arm
            else:
                ckpts = checkpoints_by_arm[arm]
                if not ckpts:
                    continue
                if arm not in model_cache:
                    model_cache[arm] = [_load_model(path) for path in ckpts]
                models = model_cache[arm]
                pat = _model_spec(models[0]).pattern
                arm_prep = sparse_inputs.get(pat, sparse_inputs["psis"])
                cal_key = (arm, float(factor))
                if cal_key not in calibration_cache and val_id is not None:
                    _ensure_val_loaded()
                    # Validation calibration uses the SAME observation-only pipeline on the
                    # validation segment degraded with the SAME photon factor (no dense leak).
                    vfpp = (float(factor), pat)
                    if vfpp not in val_prep_by_factor:
                        val_rec2 = dict(by_id[val_id])
                        val_raw2, val_ref2, val_params2 = _load_raw_source(
                            val_rec2, noise_stats, max_frames=int(args.val_frames), frame_start=1700,
                        )
                        val_rec2["noise_params"] = dict(val_params2)
                        val_deg = _degrade_raw(val_raw2, val_params2, factor, seed=20261209)
                        val_prep_f = _prepare_obs_only_degraded_inputs(
                            rec=val_rec2, degraded_raw=val_deg, spec=psis_spec if pat == "psis" else static_spec,
                            pixel_um=float(val_rec2.get("pixel_um", 1.0)), factor=float(factor),
                            noise_estimation=args.noise_estimation, black_border=16, noise_seed=20261209,
                        )
                        val_prep_f["ref_norm"] = apply_robust_norm(
                            np.asarray(val_ref2, dtype=np.float32), val_prep_f["norm_stats"],
                            clip_min=-0.2, clip_max=4.0,
                        )
                        val_prep_by_factor[vfpp] = val_prep_f
                    val_prep = val_prep_by_factor[vfpp]
                    cal_out = _infer_models(
                        models,
                        val_clip_cache,  # type: ignore[arg-type]
                        device,
                        window_d=args.window_d,
                        overlap_d=args.overlap_d,
                        tile_xy=tile_xy,
                        overlap_xy=args.overlap_xy,
                        voxel_um=(1.0, val_px, val_px),
                        alpha_override=float(val_prep["alpha_override"]),
                        read_var_override=float(val_prep["read_var_override"]),
                        precomputed_inputs=val_prep,
                    )
                    if not all(np.isfinite(cal_out[k]).all() for k in ("mu", "var")):
                        raise ValueError(f"Non-finite validation prediction from {arm}; cannot fit calibration")
                    stride = max(1, int(np.prod(cal_out["mu"].shape) // 200_000))
                    val_target_full = np.asarray(val_prep["ref_norm"], dtype=np.float32)
                    calibration_cache[cal_key] = fit_split_conformal(
                        cal_out["mu"].ravel()[::stride],
                        cal_out["var"].ravel()[::stride],
                        val_target_full.ravel()[::stride],
                        alpha=0.10,
                    )
                    roi_calibration_cache[cal_key] = _fit_roi_calibration(
                        cal_out["mu"], cal_out["var"], val_target_full, val_masks_cache,  # type: ignore[arg-type]
                        val_prep["norm_stats"],
                    )
                    # R4-02: validation-frozen detection threshold for equal-precision recall.
                    try:
                        vd_p, vd_g, _, _, _, _ = _extract_dff_arrays(
                            cal_out["mu"], val_target_full, val_masks_cache, val_prep["norm_stats"]
                        )
                        matched_precision_cache[cal_key] = _select_threshold_on_val(
                            vd_p, vd_g, fps_hz=fps_hz, target_precision=float(args.matched_precision_target)
                        )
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
                    overlap_xy=args.overlap_xy,
                    voxel_um=(1.0, pixel_um, pixel_um),
                    alpha_override=alpha_override,
                    read_var_override=read_var_override,
                    precomputed_inputs=arm_prep,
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
            # R4-01 P1-1/P1-3: evaluation in physical fluorescence domain with the SAME
            # inverse transform / non-negative clamp / P20 F0 / F0 floor as ROI calibration.
            functional = evaluate_functional_movie(
                pred,
                opt_ref,
                masks,
                pixel_um=pixel_um,
                fps_hz=fps_hz,
                norm_stats=opt_norm,
                match_tol_ms=250.0,
            )
            roi_diag = _roi_trace_diagnostics(pred, var, opt_ref, masks, opt_norm, pixel_um=pixel_um, fps_hz=fps_hz)
            dff_p_t, dff_g_t, f0_p_t, f0_g_t, pred_phys_t, ref_phys_t = _extract_dff_arrays(pred, opt_ref, masks, opt_norm)
            flat_metrics = _matched_precision_at_threshold(dff_p_t, dff_g_t, fps_hz=fps_hz, z_thresh=3.0)
            mp_cache = matched_precision_cache.get(cal_key)
            if mp_cache and "selected_z_thresh" in mp_cache:
                test_mp = _matched_precision_at_threshold(
                    dff_p_t, dff_g_t, fps_hz=fps_hz, z_thresh=float(mp_cache["selected_z_thresh"]),
                )
                equal_precision_recall = {
                    "selected_z_thresh": mp_cache["selected_z_thresh"],
                    "val_precision": mp_cache.get("val_precision"),
                    "val_recall": mp_cache.get("val_recall"),
                    "test_at_frozen_threshold": test_mp,
                    "test_at_z3": flat_metrics,
                }
            else:
                equal_precision_recall = {"test_at_z3": flat_metrics}
            strata = _df_f_stats_by_strata(dff_p_t, dff_g_t, f0_g_t, arm_inputs["mask"], masks, fps_hz=fps_hz)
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
                cov = _roi_coverage_and_risk(pred, var, opt_ref, masks, roi_bundle)
                roi_picp90 = float(cov["picp90"])
                roi_risk = cov["risk_coverage"]
                roi_extra = {
                    "half_width_median": cov["half_width_median"],
                    "half_width_p90": cov["half_width_p90"],
                    "active_peak_coverage": cov["active_peak_coverage"],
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

            row = {
                "sample_id": sample_id,
                "arm": name,
                "photon_reduction": factor,
                "tier": "same_lab_unseen" if sample_id == "neurofinder.02.01" else "external_lab",
                "metrics": functional,
                "cnr": cnr,
                "roi_picp90": roi_picp90,
                "roi_half_width_median": roi_extra.get("half_width_median"),
                "roi_half_width_p90": roi_extra.get("half_width_p90"),
                "roi_active_peak_coverage": roi_extra.get("active_peak_coverage"),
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
                    "per_roi_csv": None,
                },
                "roi_calibration": roi_calib_meta,
                "preview_path": preview_path,
                "pg_alpha_override": alpha_override,
                "pg_read_var_override": read_var_override,
                "dark_offset_norm": dark_offset_norm,
                "noise_source": arm_inputs["noise_source"],
                "noise_fallback": arm_inputs["noise_fallback"],
                "noise_fallback_reason": arm_inputs["noise_fallback_reason"],
                "norm_stats": {k: float(v) for k, v in opt_norm.items() if isinstance(v, (int, float))},
                "calibration": calibration_cache[cal_key].to_dict() if cal_key in calibration_cache else None,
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
        del degraded_raw, prep_psis, prep_static, sparse_inputs
        i0 = mask = None
        print(f"  [{sample_id} f={factor:g}x done in {time.perf_counter() - t_fac:.1f}s]", flush=True)

    if current_pkg_data is not None:
        current_pkg_data = None
    result = {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v1",
        "protocol": "S1_crosslab",
        "ky": 4,
        "zero_retraining_eval": True,
        "weights_dtype": "float32",
        "is_preliminary": is_preliminary,
        "completed_runs_count": completed_runs_count,
        "total_planned_runs": 16,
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
        "inference_tiles": {"window_d": args.window_d, "overlap_d": args.overlap_d, "tile_xy": tile_xy, "overlap_xy": args.overlap_xy},
        "reference_upper_bound": {"arm_id": "Dense_self_check", "label": "Dense self-check", "implemented_sparc": False},
        "n_rows": len(rows),
        "photon_factors": factors,
        "evaluation_order": "factor_first" if args.factor_order_first else "package_first",
        "evaluated_factors": sorted({float(row["photon_reduction"]) for row in rows}),
        "curated_roi_policy": "reference_only_deterministic",
        "r4_01_input_independence": {
            "pipeline": "mask_first_then_obs_only_norm_and_noise_estimate",
            "noise_estimation": str(args.noise_estimation),
            "simulator_uses_known_noise_stats_for_observation_generation_only": True,
            "reconstruction_inputs": "strictly (Y_obs, M, i0, dist) from degraded sparse stream only",
            "roi_target_domain": "physical_positive_fluorescence_DeltaF/F",
            "calibration_scope": "per-(arm,factor) validation segment with same obs-only pipeline",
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
