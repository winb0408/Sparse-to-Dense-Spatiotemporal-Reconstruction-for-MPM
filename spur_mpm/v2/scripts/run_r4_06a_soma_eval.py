"""R4-06a: Zero-training automatic soma detection evaluation (audit-fixed v2).

Three reviewer-found defects in the previous run are fixed here:
  a. Observed-only normalization: unobserved positions are filled with 0.0 via
     ``apply_mask(norm, mask)`` (never -0.2), matching func_dataset.py.
  b. Detector gets local high-pass background removal on the mean projection
     (``mu - gaussian_filter(mu, sigma_bg)``); score threshold, background
     sigma, smoothing sigma and min/max area are grid-selected and FROZEN
     strictly on validation movie ``00.08`` frames [0, 1600) (dense reference),
     then applied unchanged to the 5 test movies.
  c. End-to-end Auto-ROI Event F1 uses ALL expert ROI ground-truth events in the
     denominator: missed expert cells contribute FN, false-positive auto ROIs
     contribute FP.  Reported side by side with the known-expert-ROI functional
     metrics (which use the same physical-domain ΔF/F event detector).

Usage:
  python3 -m spur_mpm.v2.scripts.run_r4_06a_soma_eval --device cuda --n-frames 1600
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.io import read_neurofinder_rois, apply_robust_norm
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.functional import (
    _extract_physical_roi_traces,
    build_raw_adu_reference_catalog,
    compute_dff,
    compute_dff_with_floor,
    detect_calcium_transients,
)
from spur_mpm.v2.metrics.soma_detection import (
    SomaDetectorParams,
    detect_from_score,
    detect_regions,
    evaluate_detection,
    score_map,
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

# R4-06a v2: frozen detector parameters, grid-selected on 00.08 [0,1600) dense
# reference (see r4_06a_detector_grid_final_refine2.json).  ``background_sigma`` performs the
# local high-pass background removal on the mean projection.
FROZEN_PARAMS = SomaDetectorParams(
    score_threshold=0.15, min_area=16, max_area=500, min_distance=8,
    neighborhood_radius=1, smoothing_sigma=0.3, background_sigma=1.0, corr_weight=0.25,
)
FROZEN_MATCH = {"iou_threshold": 0.2, "centroid_dist_px": 6.0}


def _load_checkpoint(path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_v2_model(ck["config"]).to(device).eval()
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    bad_missing = [k for k in missing if k != "anchor.loo_kernel"]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Error(s) in loading state_dict for {m.__class__.__name__} ({path}): "
            f"missing={bad_missing}, unexpected={unexpected}"
        )
    m._spur_sampling_cfg = dict(ck["config"].get("sampling", {}))  # type: ignore[attr-defined]
    return m


def _ckpt_spec(path: Path, device: torch.device) -> SamplingSpecV2:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return SamplingSpecV2.from_dict(ck["config"].get("sampling", {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1}))


def _arm_prep(movie_raw: np.ndarray, spec: SamplingSpecV2, pixel_um: float, *, dist_map_mode: str = "normalized") -> dict[str, Any]:
    """Per-arm obs-only normalized degraded inputs from the arm's REAL spec (Fix B)."""
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    mask = generate_mask(movie_raw.shape, spec, axis0_offset=0)
    st = fit_movie_obs_norm(movie_raw, obs_mask=mask, black_border=16)
    norm = apply_robust_norm(np.asarray(movie_raw, dtype=np.float32), st, clip_min=-0.2, clip_max=4.0)
    norm = apply_mask(norm, mask)  # Fix G: re-zero unobserved pixels
    i0 = interpolate_sparse(norm, mask, axes="TYX")
    if dist_map_mode == "physical_um":
        dist = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, pixel_um),
                                    normalize_by_stride=False, fixed_scale_um=10.0)
    else:
        dist = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, pixel_um),
                                    normalize_by=max(float(spec.ky) * pixel_um, 1e-3))
    return {"mask": mask, "y_obs": norm, "i0": i0, "dist": dist, "norm_stats": st}


def _prepare(movie: np.ndarray, spec: SamplingSpecV2, pixel_um: float) -> dict[str, Any]:
    """Obs-only normalization (defect a fix): unobserved pixels are zeroed, never -0.2."""
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    mask = generate_mask(movie.shape, spec, axis0_offset=0)
    st = fit_movie_obs_norm(movie, obs_mask=mask, black_border=16)
    norm = apply_robust_norm(np.asarray(movie, dtype=np.float32), st, clip_min=-0.2, clip_max=4.0)
    norm = apply_mask(norm, mask)
    i0 = interpolate_sparse(norm, mask, axes="TYX")
    dist = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, pixel_um),
                                normalize_by=max(float(spec.ky) * pixel_um, 1e-3))
    return {"mask": mask, "y_obs": norm, "i0": i0, "dist": dist, "norm_stats": st}


def _detect_masks(movie: np.ndarray, params: SomaDetectorParams = FROZEN_PARAMS):
    """Detect somata from a reconstructed movie; return (detection list, ROI mask stack)."""
    arr = np.asarray(movie, dtype=np.float32)
    sc = score_map(arr, params)
    mu = arr.mean(axis=0).astype(np.float32)
    dets = detect_from_score(sc, mu, params)
    if not dets:
        return dets, np.zeros((0, arr.shape[1], arr.shape[2]), dtype=bool)
    h, w = arr.shape[1:]
    out_masks = []
    for d in dets:
        y0, x0, y1, x1 = d["bbox"]
        m = np.zeros((h, w), dtype=bool)
        local = np.asarray(d["mask"], dtype=bool)
        m[y0:y1, x0:x1] = local[: y1 - y0, : x1 - x0]
        out_masks.append(m)
    return dets, np.stack(out_masks, axis=0)


def _ref_list_from_masks(masks: np.ndarray) -> list[dict[str, Any]]:
    refs = []
    for i in range(masks.shape[0]):
        m = masks[i]
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            continue
        y0, x0 = int(ys.min()), int(xs.min())
        refs.append({
            "label": i + 1, "area": int(m.sum()),
            "centroid_yx": [float(ys.mean()), float(xs.mean())],
            "bbox": [y0, x0, int(ys.max()) + 1, int(xs.max()) + 1],
            "mask": m[y0:ys.max() + 1, x0:xs.max() + 1],
        })
    return refs


def end_to_end_auto_roi_event_metrics(
    movie: np.ndarray,
    ref_movie: np.ndarray,
    expert_masks: np.ndarray,
    auto_masks: np.ndarray,
    dets: list[dict[str, Any]],
    match: dict[str, Any],
    *,
    norm_stats: dict[str, float],
    fps_hz: float,
    match_tol_ms: float = 250.0,
    z_thresh: float = 3.0,
) -> dict[str, Any]:
    """Defect c fix: auto-ROI event scoring with ALL expert GT events in the denominator.

    Expert ROI GT traces are extracted from the dense reference (physical-domain
    ΔF/F, P20 F0 floor) for every expert ROI (cell) in the movie, including cells
    that the detector missed.  Each expert cell's events are the GT events.
    Predicted events come from:
      - the matched auto-ROI trace (physical-domain ΔF/F of ``movie``) when the
        expert cell was detected, or
      - zero events when the expert cell was NOT detected -> its GT events are FN.
    Extra auto ROIs that match no expert cell contribute ALL their predicted
    events as FP.
    This mirrors the object-level matching (frozen IoU/centroid rule) so a missed
    cell can never be silently dropped from the denominator.
    """
    refs = _ref_list_from_masks(expert_masks)
    from spur_mpm.v2.metrics.soma_detection import match_somas
    m = match_somas(dets, refs, iou_threshold=float(match["iou_threshold"]),
                    centroid_dist_px=float(match["centroid_dist_px"]))
    ref_matched: dict[int, int] = m["ref_matched"]
    pred_matched: dict[int, int] = m["pred_matched"]

    tol = max(1, int(round(float(match_tol_ms) * float(fps_hz) / 1000.0)))
    min_dist = max(2, int(round(0.35 * float(fps_hz))))
    if expert_masks.shape[0]:
        tr_g = _extract_physical_roi_traces(ref_movie, expert_masks, norm_stats=norm_stats)
        dff_g, _ = compute_dff(tr_g)
    else:
        dff_g = np.zeros((0, movie.shape[0]))
    if auto_masks.shape[0]:
        tr_p = _extract_physical_roi_traces(movie, auto_masks, norm_stats=norm_stats)
        dff_p, _ = compute_dff(tr_p)
    else:
        dff_p = np.zeros((0, movie.shape[0]))

    tp = fn = fp = 0
    n_gt_events = 0
    n_matched_cells = len(ref_matched)
    n_missed_cells = 0
    n_extra_rois = len(dets) - len(pred_matched)
    for k in range(dff_g.shape[0]):
        ev_g = detect_calcium_transients(dff_g[k], z_thresh=z_thresh, min_distance_frames=min_dist)
        n_gt_events += int(ev_g["peaks"].size)
        pi = ref_matched.get(k)
        if pi is None:
            n_missed_cells += 1
            fn += int(ev_g["peaks"].size)  # missed cell: all its GT events are FN
            continue
        if pi >= dff_p.shape[0]:
            fn += int(ev_g["peaks"].size)
            continue
        ev_p = detect_calcium_transients(dff_p[pi], z_thresh=z_thresh, min_distance_frames=min_dist)
        used: set[int] = set()
        for g_pk in ev_g["peaks"]:
            best_pi, best_d = -1, tol + 1
            for j, p_pk in enumerate(ev_p["peaks"]):
                if j in used:
                    continue
                d = abs(int(p_pk) - int(g_pk))
                if d <= tol and d < best_d:
                    best_d, best_pi = d, j
            if best_pi >= 0:
                used.add(best_pi)
                tp += 1
            else:
                fn += 1
        fp += int(ev_p["peaks"].size) - len(used)
    matched_preds = set(pred_matched.keys())
    for pi in range(len(dets)):
        if pi in matched_preds or pi >= dff_p.shape[0]:
            continue
        ev_p = detect_calcium_transients(dff_p[pi], z_thresh=z_thresh, min_distance_frames=min_dist)
        fp += int(ev_p["peaks"].size)  # false-positive auto ROI: all its events are FP
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "event_f1": f1, "event_precision": prec, "event_recall": rec,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_gt_events_all_expert_cells": int(n_gt_events),
        "n_matched_cells": int(n_matched_cells),
        "n_missed_cells": int(n_missed_cells),
        "n_extra_auto_rois": int(n_extra_rois),
    }


def known_expert_roi_event_metrics(
    movie: np.ndarray, ref_movie: np.ndarray, expert_masks: np.ndarray,
    *, norm_stats: dict[str, float], fps_hz: float, match_tol_ms: float = 250.0,
    z_thresh: float = 3.0,
) -> dict[str, Any]:
    """Known expert-ROI function: same physical ΔF/F pooled event scoring on all expert ROIs."""
    tol = max(1, int(round(float(match_tol_ms) * float(fps_hz) / 1000.0)))
    min_dist = max(2, int(round(0.35 * float(fps_hz))))
    tr_g = _extract_physical_roi_traces(ref_movie, expert_masks, norm_stats=norm_stats)
    tr_p = _extract_physical_roi_traces(movie, expert_masks, norm_stats=norm_stats)
    dff_g, _ = compute_dff(tr_g)
    dff_p, _ = compute_dff(tr_p)
    tp = fp = fn = 0
    rs = []
    for k in range(dff_g.shape[0]):
        g, p = dff_g[k], dff_p[k]
        if np.std(g) > 1e-12 and np.std(p) > 1e-12:
            rs.append(float(np.corrcoef(g, p)[0, 1]))
        ev_g = detect_calcium_transients(g, z_thresh=z_thresh, min_distance_frames=min_dist)
        ev_p = detect_calcium_transients(p, z_thresh=z_thresh, min_distance_frames=min_dist)
        used: set[int] = set()
        for g_pk in ev_g["peaks"]:
            best_pi, best_d = -1, tol + 1
            for j, p_pk in enumerate(ev_p["peaks"]):
                if j in used:
                    continue
                d = abs(int(p_pk) - int(g_pk))
                if d <= tol and d < best_d:
                    best_d, best_pi = d, j
            if best_pi >= 0:
                used.add(best_pi); tp += 1
            else:
                fn += 1
        fp += int(ev_p["peaks"].size) - len(used)
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"event_f1": f1, "event_precision": prec, "event_recall": rec,
            "dff_pearson_median": float(np.median(rs)) if rs else float("nan"),
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def grid_select_detector_on_val(
    val_movie: np.ndarray, val_regions_path: str,
    *, grid: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Grid-select detector params STRICTLY on 00.08 [0,1600) dense reference.

    The high-pass mean projection and the local correlation map are computed once
    per ``background_sigma``; the threshold/watershed stage (``detect_regions``)
    is cached per (background_sigma, corr_weight, smoothing_sigma, score_threshold,
    min_distance) and only the cheap area filter is swept over min_area/max_area.
    Selection key is object F1, tie-broken by recall then fewer objects.
    """
    from scipy import ndimage as ndi
    from spur_mpm.v2.metrics.soma_detection import _corr_map
    h, w = val_movie.shape[1:]
    masks = read_neurofinder_rois(val_regions_path, (h, w))
    refs = _ref_list_from_masks(masks)
    grid = grid or {
        "background_sigma": [1.5, 2.5, 3.5],
        "score_threshold": [0.2, 0.25, 0.3],
        "min_area": [6, 8, 10, 12],
        "max_area": [400],
        "min_distance": [5, 6, 7, 8],
        "neighborhood_radius": [1],
        "smoothing_sigma": [0.25, 0.3, 0.35, 0.4],
        "corr_weight": [0.25, 0.5, 0.75],
    }
    mu_raw = val_movie.mean(axis=0).astype(np.float32)
    corr = _corr_map(val_movie, radius=1)
    rows = []
    best = None
    for bg in grid["background_sigma"]:
        if bg > 0:
            mu = mu_raw - ndi.gaussian_filter(mu_raw, sigma=float(bg), mode="nearest")
        else:
            mu = mu_raw
        span = float(np.percentile(mu, 99) - np.median(mu))
        mu_z = (mu - np.median(mu)) / max(span, 1e-6)
        for cw in grid["corr_weight"]:
            base_score = mu_z + float(cw) * corr
            for sigma in grid["smoothing_sigma"]:
                sc = ndi.gaussian_filter(base_score, sigma=float(sigma), mode="nearest")
                for th in grid["score_threshold"]:
                    for dist in grid["min_distance"]:
                        p0 = SomaDetectorParams(
                            score_threshold=float(th), min_area=0, max_area=10**9,
                            min_distance=int(dist), neighborhood_radius=1,
                            smoothing_sigma=float(sigma), background_sigma=float(bg),
                            corr_weight=float(cw),
                        )
                        regs = detect_regions(sc, mu, p0)
                        for area_min in grid["min_area"]:
                            for area_max in grid["max_area"]:
                                p = SomaDetectorParams(
                                    score_threshold=float(th), min_area=int(area_min),
                                    max_area=int(area_max), min_distance=int(dist),
                                    neighborhood_radius=1, smoothing_sigma=float(sigma),
                                    background_sigma=float(bg), corr_weight=float(cw),
                                )
                                dets = [r for r in regs if int(area_min) <= int(r["area"]) <= int(area_max)]
                                ev = evaluate_detection(dets, refs, iou_threshold=FROZEN_MATCH["iou_threshold"],
                                                        centroid_dist_px=FROZEN_MATCH["centroid_dist_px"])
                                row = {"params": p.__dict__, "n_detected": len(dets), **{k: ev[k] for k in (
                                    "precision", "recall", "f1", "splits", "merges", "small_soma_recall")}}
                                rows.append(row)
                                key = (ev["f1"], ev["recall"], -len(dets))
                                if best is None or key > best[0]:
                                    best = (key, p.__dict__, row)
        print(f"[grid] bg={bg} best so far f1={best[0][0]:.4f} rec={best[0][1]:.4f} "
              f"n={best[2]['n_detected']} params={best[1]}", flush=True)
    return {"n_grid": len(rows), "n_ref": len(refs), "best": best[2], "rows_top20": sorted(
        rows, key=lambda r: (-r["f1"], -r["recall"]))[:20]}


def _load_pred_cache(pred_cache_dir: Path, sample_id: str, factor: float, arm: str, ky: int = 4) -> dict[str, Any] | None:
    """Read a prediction exported by ``eval_neurofinder_phase2.py --dump-pred-dir``.

    R5/Q0 Fix 9: known-ROI and automatic-soma evaluation share the EXACT same
    per-movie physical prediction cache (one inference entry point).
    """
    for name in (
        f"{sample_id}__{factor:g}__ky{int(ky)}__{arm}.npz",
        f"{sample_id}__{factor:g}__{arm}.npz",
    ):
        p = Path(pred_cache_dir) / name
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                out: dict[str, Any] = {"mu": np.asarray(z["mu"], dtype=np.float32)}
                for k in ("norm_offset", "norm_scale", "norm_dark_b0"):
                    if k in z.files:
                        out[k] = float(z[k])
                return out
    return None


def _pred_cache_to_method(entry: dict[str, Any], *, shape: tuple[int, int, int]) -> np.ndarray:
    mu = np.asarray(entry["mu"], dtype=np.float32)
    if mu.ndim == 4:
        mu = mu[0]
    if mu.shape != shape:
        raise ValueError(f"Prediction cache shape {mu.shape} != expected {shape}")
    return mu


def _soma_micron_and_iou_sensitivity(
    dets: list[dict[str, Any]], refs: list[dict[str, Any]], pixel_um: float,
    *, iou_threshold: float = 0.2,
) -> dict[str, Any]:
    """R5/Q0 Fix 9: soma detection sensitivity with micrometre distances and pure IoU.

    Adds (a) the frozen match criterion (IoU or centroid <= 6 px) plus the
    centroid distance expressed in µm, and (b) a pure-IoU-only match (ignoring
    the centroid-distance fallback) so a giant-neighbourhood merge cannot be
    silently credited as a match.
    """
    from spur_mpm.v2.metrics.soma_detection import match_somas
    m = match_somas(dets, refs, iou_threshold=float(iou_threshold), centroid_dist_px=6.0)
    ious = [float(x.get("iou", float("nan"))) for x in m["matched"]]
    dists_px = [float(x.get("centroid_dist", float("nan"))) for x in m["matched"]]
    pure = match_somas(dets, refs, iou_threshold=float(iou_threshold), centroid_dist_px=None)
    n_ref = max(len(refs), 1)
    n_pred = max(len(dets), 1)
    return {
        "matched": len(m["matched"]),
        "centroid_dist_px_median": float(np.nanmedian(dists_px)) if dists_px else float("nan"),
        "centroid_dist_um_median": float(np.nanmedian(dists_px) * float(pixel_um)) if dists_px else float("nan"),
        "iou_median": float(np.nanmedian(ious)) if ious else float("nan"),
        "pure_iou_matched": len(pure["matched"]),
        "pure_iou_precision": float(len(pure["matched"]) / n_pred) if dets else 0.0,
        "pure_iou_recall": float(len(pure["matched"]) / n_ref) if refs else 0.0,
    }


def _methods_for_movie(movie_raw, prep_s, prep_p, psis, models, device, pixel_um, st_raw,
                       *, pred_cache_dir: Path | None = None, sample_id: str | None = None,
                       factor: float = 1.0, model_specs: dict[str, SamplingSpecV2] | None = None,
                       model_preps: dict[str, dict[str, Any]] | None = None):
    """Shared inference entry point for known-ROI and automatic-soma evaluation.

    R5/Q0 Fix 5/9: each neural arm uses its REAL sampling spec + its OWN obs-only
    normalized inputs (not a shared PSIS prep), and can read the per-movie
    prediction exported once by ``eval_neurofinder_phase2.py``.
    """
    ref_norm = apply_robust_norm(movie_raw, st_raw, clip_min=-0.2, clip_max=4.0)
    methods: dict[str, np.ndarray] = {
        "Dense_self_check": ref_norm,
        "I0_static": prep_s["i0"],
        "I0_psis_st": interpolate_sparse(prep_p["y_obs"], prep_p["mask"], axes="TYX", temporal_blend=0.5),
        "I0_gauss_psis": gaussian_smooth_baseline(prep_p["i0"], (0.8, 0.8, 0.8)),
    }
    for arm, model in models.items():
        if pred_cache_dir is not None and sample_id is not None:
            entry = _load_pred_cache(pred_cache_dir, sample_id, factor, arm)
            if entry is not None:
                methods[arm] = _pred_cache_to_method(entry, shape=ref_norm.shape)
                continue
        spec_arm = (model_specs or {}).get(arm, psis)
        prep_arm = (model_preps or {}).get(arm, prep_p)
        inp = {"mask": prep_arm["mask"], "y_obs": prep_arm["y_obs"], "i0": prep_arm["i0"], "dist": prep_arm["dist"]}
        out = infer_tiled_axis0(model, prep_arm["y_obs"], spec_arm, device,
                                window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32,
                                voxel_um=(1.0, pixel_um, pixel_um), amp=True,
                                precomputed_inputs=inp,
                                alpha_override=float(prep_arm.get("alpha_override", 0.0)) or None,
                                read_var_override=float(prep_arm.get("read_var_override", 0.0)) or None,
                                dark_offset_norm=float(prep_arm.get("dark_offset_norm", 0.0)))
        methods[arm] = out["mu"].astype(np.float32)
    return methods, ref_norm


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--records", type=Path, default=paths["cache"] / "splits/neurofinder_records.json")
    ap.add_argument("--split", type=Path, default=paths["cache"] / "splits/neurofinder_s1_crosslab.json")
    ap.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    ap.add_argument("--n-frames", type=int, default=1600)
    ap.add_argument("--max-packages", type=int, default=None)
    ap.add_argument("--grid-only", action="store_true", help="Run validation grid selection only and exit")
    ap.add_argument("--params-json", type=Path, default=None, help="Optional frozen params JSON from grid step")
    ap.add_argument("--out-grid", type=Path, default=paths["reports"] / "r4_20261223/r4_06a_detector_grid_final_refine2.json")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_06a_soma_detection.json")
    ap.add_argument("--out-md", type=Path, default=paths["reports"] / "r4_20261223/r4_06a_soma_detection.md")
    ap.add_argument("--pred-cache-dir", type=Path, default=None,
                    help="R5/Q0 Fix 9: read per-movie physical predictions exported by eval_neurofinder_phase2.py --dump-pred-dir")
    ap.add_argument("--photon-factor", type=float, default=1.0,
                    help="Photon factor whose prediction cache should be read (default 1x)")
    ap.add_argument("--arms", default="",
                    help="Optional comma-separated arms to evaluate directly from --pred-cache-dir (CPU-only, streaming one arm at a time)")
    ap.add_argument("--dist-map-mode", choices=("normalized", "physical_um"), default="normalized")
    args = ap.parse_args(argv)
    cache_only_arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]

    records = json.loads(args.records.read_text())["records"]
    split = json.loads(args.split.read_text())["folds"][0]
    by_id = {r["sample_id"]: r for r in records}
    val_id = split["val"][0]
    psis = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    static = SamplingSpecV2(axes="TYX", pattern="static", ky=4, kz=1)

    params = FROZEN_PARAMS
    if args.params_json is not None and args.params_json.exists():
        pj = json.loads(args.params_json.read_text())
        params = SomaDetectorParams(**{k: pj["best"]["params"][k] for k in pj["best"]["params"]})
    elif args.grid_only:
        val_rec = by_id[val_id]
        val_raw = np.load(val_rec["noisy_path"], mmap_mode="r")
        val_movie = np.asarray(val_raw[: args.n_frames], dtype=np.float32)
        st = _prepare(val_movie, psis, float(val_rec.get("pixel_um", 1.0)))["norm_stats"]
        val_norm = apply_robust_norm(val_movie, st, clip_min=-0.2, clip_max=4.0)
        grid_res = grid_select_detector_on_val(val_norm, val_rec["regions_path"])
        payload = {
            "schema": "spur_mpm_v2_r4_06a_detector_grid_v1",
            "frozen_on": f"{val_id} [0,{args.n_frames}) dense reference",
            "match": FROZEN_MATCH,
            "n_grid": grid_res["n_grid"], "n_ref": grid_res["n_ref"],
            "best": grid_res["best"], "rows_top20": grid_res["rows_top20"],
        }
        assert_v2_writable_path(args.out_grid.parent).mkdir(parents=True, exist_ok=True)
        save_json(assert_v2_writable_path(args.out_grid), payload)
        print("wrote", args.out_grid, "best:", grid_res["best"])
        return 0

    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_06a_soma")
    test_ids = split["test"][: args.max_packages] if args.max_packages else split["test"]
    model_ckpts = {
        "unet3d_l1_psis_ky4": args.runs_dir / "unet3d_l1_psis_ky4__s0/best.pt",
        "ad_recon_func_psis_ky4": args.runs_dir / "ad_recon_func_psis_ky4__s0/best.pt",
        "lp6x_ad_recon_pg_dc": args.runs_dir / "lp6x_ad_recon_pg_dc__s0/best.pt",
    }
    models: dict[str, torch.nn.Module] = {}
    model_specs: dict[str, SamplingSpecV2] = {}
    if not cache_only_arms:
        for arm, ckpt in model_ckpts.items():
            if args.pred_cache_dir is not None and not ckpt.exists():
                continue  # prediction-cache-only mode does not need local checkpoints
            if not ckpt.exists():
                continue
            models[arm] = _load_checkpoint(ckpt, device)
            model_specs[arm] = _ckpt_spec(ckpt, device)
        if args.pred_cache_dir is None and not models:
            raise FileNotFoundError(f"No checkpoints found under {args.runs_dir}")
    elif args.pred_cache_dir is None:
        raise ValueError("--arms requires --pred-cache-dir")
    rows = []
    # Validation dense self-check row (frozen reference for the detector)
    val_rec = by_id[val_id]
    val_raw = np.asarray(np.load(val_rec["noisy_path"], mmap_mode="r")[: args.n_frames], dtype=np.float32)
    val_masks = read_neurofinder_rois(val_rec["regions_path"], val_raw.shape[1:])
    val_refs = _ref_list_from_masks(val_masks)
    st_val = _prepare(val_raw, psis, float(val_rec.get("pixel_um", 1.0)))["norm_stats"]
    val_norm = apply_robust_norm(val_raw, st_val, clip_min=-0.2, clip_max=4.0)
    dets, dmask = _detect_masks(val_norm, params)
    ev = evaluate_detection(dets, val_refs, **FROZEN_MATCH)
    rows.append({
        "sample_id": val_id, "split": "val", "method": "Dense_self_check", "n_frames": int(val_raw.shape[0]),
        "n_detected": len(dets), "n_ref": len(val_refs),
        **{k: ev[k] for k in ("tp", "precision", "recall", "f1", "splits", "merges", "small_soma_recall",
                               "small_area_threshold", "n_ref", "n_pred")},
        "end_to_end_auto_roi": end_to_end_auto_roi_event_metrics(
            val_norm, val_norm, val_masks, dmask, dets, FROZEN_MATCH, norm_stats=st_val,
            fps_hz=float(val_rec.get("fps_hz", 7.0))),
        "known_expert_roi": known_expert_roi_event_metrics(
            val_norm, val_norm, val_masks, norm_stats=st_val, fps_hz=float(val_rec.get("fps_hz", 7.0))),
    })
    print(f"[R4-06a][val] {val_id} Dense_self_check: det={len(dets)} ref={len(val_refs)} "
          f"F1={ev['f1']:.3f} rec={ev['recall']:.3f} prec={ev['precision']:.3f}", flush=True)
    del val_raw, val_norm, st_val

    for sid in test_ids:
        rec = by_id[sid]
        raw = np.load(rec["noisy_path"], mmap_mode="r")
        movie_raw = np.asarray(raw[: args.n_frames], dtype=np.float32)
        h, w = movie_raw.shape[1:]
        masks = read_neurofinder_rois(rec["regions_path"], (h, w))
        refs = _ref_list_from_masks(masks)
        pixel_um = float(rec.get("pixel_um", 1.0))
        fps_hz = float(rec.get("fps_hz", 7.5))
        if cache_only_arms:
            prep_p = _prepare(movie_raw, psis, pixel_um)
            st_raw = prep_p["norm_stats"]
            ref_norm_dense = apply_robust_norm(movie_raw, st_raw, clip_min=-0.2, clip_max=4.0)

            def _iter_methods():
                for arm_name in cache_only_arms:
                    if arm_name == "Dense_self_check":
                        yield arm_name, ref_norm_dense, st_raw
                        continue
                    entry = _load_pred_cache(args.pred_cache_dir, sid, float(args.photon_factor), arm_name)
                    if entry is None:
                        raise FileNotFoundError(
                            f"Missing cached prediction for {sid} f={args.photon_factor:g}x arm={arm_name} in {args.pred_cache_dir}"
                        )
                    mov = _pred_cache_to_method(entry, shape=movie_raw.shape)
                    arm_norm = {
                        "offset": float(entry.get("norm_offset", st_raw["offset"])),
                        "scale": float(entry.get("norm_scale", st_raw["scale"])),
                    }
                    yield arm_name, mov, arm_norm
        else:
            prep_s = _prepare(movie_raw, static, pixel_um)
            prep_p = _prepare(movie_raw, psis, pixel_um)
            st_raw = prep_p["norm_stats"]
            model_preps = {
                arm: _arm_prep(movie_raw, model_specs.get(arm, psis), pixel_um, dist_map_mode=args.dist_map_mode)
                for arm in models
            }
            methods, _ref_norm = _methods_for_movie(
                movie_raw, prep_s, prep_p, psis, models, device, pixel_um, st_raw,
                pred_cache_dir=args.pred_cache_dir, sample_id=sid, factor=float(args.photon_factor),
                model_specs=model_specs, model_preps=model_preps,
            )
            arm_norm_by_method: dict[str, dict[str, float]] = {"Dense_self_check": st_raw}
            for mname in methods:
                if mname in model_preps:
                    arm_norm_by_method[mname] = model_preps[mname]["norm_stats"]
                elif mname in ("I0_static", "I0_gauss_static"):
                    arm_norm_by_method[mname] = prep_s["norm_stats"]

            def _iter_methods():
                for mname, mov in methods.items():
                    yield mname, mov, arm_norm_by_method.get(mname, st_raw)

        for name, mov, arm_norm in _iter_methods():
            dets, dmask = _detect_masks(mov, params)
            ev = evaluate_detection(dets, refs, **FROZEN_MATCH)
            ref_norm_arm = apply_robust_norm(movie_raw, arm_norm, clip_min=-0.2, clip_max=4.0)
            e2e = end_to_end_auto_roi_event_metrics(
                mov, ref_norm_arm, masks, dmask, dets, FROZEN_MATCH, norm_stats=arm_norm, fps_hz=fps_hz)
            known = known_expert_roi_event_metrics(mov, ref_norm_arm, masks, norm_stats=arm_norm, fps_hz=fps_hz)
            rows.append({
                "sample_id": sid, "split": "test", "method": name, "n_frames": int(mov.shape[0]),
                "photon_factor": float(args.photon_factor),
                "n_detected": len(dets), "n_ref": len(refs),
                **{k: ev[k] for k in ("tp", "precision", "recall", "f1", "splits", "merges", "small_soma_recall",
                                       "small_area_threshold", "n_ref", "n_pred")},
                "end_to_end_auto_roi": e2e,
                "known_expert_roi": known,
                "soma_match_sensitivity": _soma_micron_and_iou_sensitivity(dets, refs, pixel_um,
                                                                           iou_threshold=float(FROZEN_MATCH["iou_threshold"])),
            })
            print(f"[R4-06a] {sid} f={args.photon_factor:g}x {name}: det={len(dets)} ref={len(refs)} F1={ev['f1']:.3f} "
                  f"rec={ev['recall']:.3f} prec={ev['precision']:.3f} "
                  f"e2eF1={e2e['event_f1']:.3f} (missed_cells={e2e['n_missed_cells']}) "
                  f"knownF1={known['event_f1']:.3f}", flush=True)
            del mov, ref_norm_arm
    payload = {"schema": "spur_mpm_v2_r4_06a_soma_eval_v2_audit_fixed", "n_frames": int(args.n_frames),
               "photon_factor": float(args.photon_factor),
               "detector_params": params.__dict__, "frozen_match": FROZEN_MATCH,
               "detector_frozen_on": f"{val_id} [0,{args.n_frames}) dense reference (grid-selected)",
               "supersedes": "r4_06a_soma_detection_old_flawed.{json,md} (3 reviewer defects fixed)",
               "rows": rows}
    assert_v2_writable_path(args.out_json.parent).mkdir(parents=True, exist_ok=True)
    save_json(assert_v2_writable_path(args.out_json), payload)
    write_md(rows, params, args.out_md)
    print("wrote", args.out_json)
    return 0


def _mean(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def write_md(rows: list[dict[str, Any]], params: SomaDetectorParams, out_md: Path) -> None:
    methods_order = list(dict.fromkeys(r["method"] for r in rows))
    md = ["# R4-06a 零训练自动胞体检测评估（审计修复版 v2）", "",
          f"- n_frames=1600; detector params (grid-frozen on 00.08 [0,1600) dense reference): `{params}`",
          f"- frozen match: {FROZEN_MATCH}",
          f"- 修复：(a) 未观测位置填 0.0 (`apply_mask`)；(b) 均值图局部高通背景扣除 `mu - gaussian_filter(mu, background_sigma)`（本协议冻结值 background_sigma={params.background_sigma}，在 00.08 [0,1600) 稠密参照上网格选参后冻结）；(c) 端到端 Auto-ROI 事件 F1 以全部专家 ROI 的 GT 事件为分母（漏检细胞的事件计 FN，多余自动 ROI 的事件计 FP）。",
          "- 局限：检测器仅在验证片 00.08 上选参冻结，跨片迁移弱（如 03.00 胞体相对神经毡偏暗、01.00/01.01 区域连片合并），且专家 ROI 只标活跃细胞，未标注的真实细胞可能被计为假阳性。",
          "- 本版取代 `r4_06a_soma_detection_old_flawed.{json,md}`（旧版 3 项缺陷）。专家 ROI 为参照，非噪声真值。", "",
          "## 验证片 00.08 [0,1600) Dense 参照（检测器基线）", "",
          "| Method | Objects | Ref | Precision | Recall | F1 | Auto-ROI Event F1 (all GT) | Known expert-ROI Event F1 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in [x for x in methods_order if x == "Dense_self_check"]:
        ar = [r for r in rows if r["method"] == m and r.get("split") == "val"]
        if ar:
            md.append(f"| `{m}` | {_mean(r['n_detected'] for r in ar):.1f} | {_mean(r['n_ref'] for r in ar):.1f} | "
                      f"{_mean(r['precision'] for r in ar):.3f} | {_mean(r['recall'] for r in ar):.3f} | "
                      f"{_mean(r['f1'] for r in ar):.3f} | "
                      f"{_mean(r['end_to_end_auto_roi']['event_f1'] for r in ar):.3f} | "
                      f"{_mean(r['known_expert_roi']['event_f1'] for r in ar):.3f} |")
    md += ["", "## 5 部测试录像等权平均", "",
           "| Method | Objects | Precision | Recall | F1 | Splits | Merges | Small soma recall | Auto-ROI Event F1 (all GT events) | Auto-ROI Prec/Rec | Known expert-ROI Event F1 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in methods_order:
        ar = [r for r in rows if r["method"] == m and r.get("split") == "test"]
        if not ar:
            continue
        md.append(
            f"| `{m}` | {_mean(r['n_detected'] for r in ar):.1f} | {_mean(r['precision'] for r in ar):.3f} | "
            f"{_mean(r['recall'] for r in ar):.3f} | {_mean(r['f1'] for r in ar):.3f} | "
            f"{_mean(r['splits'] for r in ar):.1f} | {_mean(r['merges'] for r in ar):.1f} | "
            f"{_mean(r['small_soma_recall'] for r in ar):.3f} | "
            f"{_mean(r['end_to_end_auto_roi']['event_f1'] for r in ar):.3f} | "
            f"{_mean(r['end_to_end_auto_roi']['event_precision'] for r in ar):.3f}/{_mean(r['end_to_end_auto_roi']['event_recall'] for r in ar):.3f} | "
            f"{_mean(r['known_expert_roi']['event_f1'] for r in ar):.3f} |")
    md += ["", "## 逐片：端到端 Auto-ROI 事件指标（全部专家 GT 事件在分母）", "",
           "| Movie | Method | F1 | Precision | Recall | TP/FP/FN | GT events | Matched cells / Ref | Extra auto ROIs |",
           "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        if r.get("split") != "test":
            continue
        e = r["end_to_end_auto_roi"]
        md.append(f"| {r['sample_id']} | `{r['method']}` | {e['event_f1']:.3f} | {e['event_precision']:.3f} | "
                  f"{e['event_recall']:.3f} | {e['tp']}/{e['fp']}/{e['fn']} | {e['n_gt_events_all_expert_cells']} | "
                  f"{e['n_matched_cells']}/{r['n_ref']} | {e['n_extra_auto_rois']} |")
    out_md.write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
