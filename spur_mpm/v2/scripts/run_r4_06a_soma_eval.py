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
    compute_dff,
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
    m.load_state_dict(ck["model"])
    return m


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


def _methods_for_movie(movie_raw, prep_s, prep_p, psis, models, device, pixel_um, st_raw):
    ref_norm = apply_robust_norm(movie_raw, st_raw, clip_min=-0.2, clip_max=4.0)
    methods: dict[str, np.ndarray] = {
        "Dense_self_check": ref_norm,
        "I0_static": prep_s["i0"],
        "I0_psis_st": interpolate_sparse(prep_p["y_obs"], prep_p["mask"], axes="TYX", temporal_blend=0.5),
        "I0_gauss_psis": gaussian_smooth_baseline(prep_p["i0"], (0.8, 0.8, 0.8)),
    }
    for arm, model in models.items():
        inp = {"mask": prep_p["mask"], "y_obs": prep_p["y_obs"], "i0": prep_p["i0"], "dist": prep_p["dist"]}
        out = infer_tiled_axis0(model, prep_p["y_obs"], psis, device,
                                window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32,
                                voxel_um=(1.0, pixel_um, pixel_um), amp=True,
                                precomputed_inputs=inp)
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
    args = ap.parse_args(argv)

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
    models = {
        "unet3d_l1_psis_ky4": _load_checkpoint(args.runs_dir / "unet3d_l1_psis_ky4__s0/best.pt", device),
        "ad_recon_func_psis_ky4": _load_checkpoint(args.runs_dir / "ad_recon_func_psis_ky4__s0/best.pt", device),
        "lp6x_ad_recon_pg_dc": _load_checkpoint(args.runs_dir / "lp6x_ad_recon_pg_dc__s0/best.pt", device),
    }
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
        prep_s = _prepare(movie_raw, static, pixel_um)
        prep_p = _prepare(movie_raw, psis, pixel_um)
        st_raw = prep_p["norm_stats"]
        methods, ref_norm = _methods_for_movie(movie_raw, prep_s, prep_p, psis, models, device, pixel_um, st_raw)
        for name, mov in methods.items():
            dets, dmask = _detect_masks(mov, params)
            ev = evaluate_detection(dets, refs, **FROZEN_MATCH)
            e2e = end_to_end_auto_roi_event_metrics(
                mov, ref_norm, masks, dmask, dets, FROZEN_MATCH, norm_stats=st_raw, fps_hz=fps_hz)
            known = known_expert_roi_event_metrics(mov, ref_norm, masks, norm_stats=st_raw, fps_hz=fps_hz)
            rows.append({
                "sample_id": sid, "split": "test", "method": name, "n_frames": int(mov.shape[0]),
                "n_detected": len(dets), "n_ref": len(refs),
                **{k: ev[k] for k in ("tp", "precision", "recall", "f1", "splits", "merges", "small_soma_recall",
                                       "small_area_threshold", "n_ref", "n_pred")},
                "end_to_end_auto_roi": e2e,
                "known_expert_roi": known,
            })
            print(f"[R4-06a] {sid} {name}: det={len(dets)} ref={len(refs)} F1={ev['f1']:.3f} "
                  f"rec={ev['recall']:.3f} prec={ev['precision']:.3f} "
                  f"e2eF1={e2e['event_f1']:.3f} (missed_cells={e2e['n_missed_cells']}) "
                  f"knownF1={known['event_f1']:.3f}", flush=True)
        del methods
    payload = {"schema": "spur_mpm_v2_r4_06a_soma_eval_v2_audit_fixed", "n_frames": int(args.n_frames),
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
