"""R4-06a: Zero-training automatic soma detection evaluation on 5 Neurofinder test movies.

For each movie (deterministic window [0, n_frames)):
  - Dense reference (native dense movie)
  - I0_static (per-frame linear interpolation)
  - I0_psis_st (PSIS spatio-temporal linear interpolation)
  - I0_gauss_psis (PSIS + Gaussian null baseline)
  - UNet3D-L1 (unet3d_l1_psis_ky4 s0)
  - AD-Recon-Func (ad_recon_func_psis_ky4 s0)
  - LP6 AD-Recon-Func PG-DC (lp6x_ad_recon_pg_dc s0)

Each reconstructed movie is passed through the frozen deterministic detector
(SomaDetectorParams frozen on validation movie 00.08 [0,1600)); detections are
matched against expert ROI masks with the frozen matching rule.  Missing cells
are counted in denominators.  Also reports end-to-end automatic-ROI functional
metrics (using detected ROI masks converted to masks) and expert-ROI functional
metrics for comparison.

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
from spur_mpm.v2.data.io import apply_robust_norm
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.functional import evaluate_functional_movie
from spur_mpm.v2.metrics.soma_detection import (
    SomaDetectorParams,
    detect_somas,
    evaluate_detection,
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

# Frozen detector parameters (validated on 00.08 [0,1600) dense reference)
FROZEN_PARAMS = SomaDetectorParams(score_threshold=1.2, min_area=12, max_area=400, min_distance=5,
                                   neighborhood_radius=1, smoothing_sigma=1.0)
FROZEN_MATCH = {"iou_threshold": 0.2, "centroid_dist_px": 6.0}


def _load_checkpoint(path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_v2_model(ck["config"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m


def _prepare(movie: np.ndarray, spec: SamplingSpecV2, pixel_um: float) -> dict[str, Any]:
    mask = generate_mask(movie.shape, spec, axis0_offset=0)
    st_w = float(movie.shape[2])
    st_h = float(movie.shape[1])
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    st = fit_movie_obs_norm(movie, obs_mask=mask, black_border=16)
    norm = np.clip((np.where(mask, movie, 0.0) - st["offset"]) / max(st["scale"], 1e-6), -0.2, 4.0).astype(np.float32)
    i0 = interpolate_sparse(norm, mask, axes="TYX")
    dist = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, pixel_um),
                                normalize_by=max(float(spec.ky) * pixel_um, 1e-3))
    return {"mask": mask, "y_obs": norm, "i0": i0, "dist": dist, "norm_stats": st}


def _detect_masks(movie: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect somata from a reconstructed movie and return detection list + ROI mask stack."""
    # The detector expects the movie brightness; use the normalized movie directly.
    dets = detect_somas(movie, FROZEN_PARAMS)
    if not dets:
        return dets, np.zeros((0, movie.shape[1], movie.shape[2]), dtype=bool)
    # render each detection mask into a full-size ROI mask stack
    from skimage.measure import regionprops, label as cc_label
    mu = movie.mean(axis=0)
    score = (mu - np.median(mu)) / max(float(np.percentile(mu, 99) - np.median(mu)), 1e-6)
    from spur_mpm.v2.metrics.soma_detection import _corr_map
    from scipy import ndimage as ndi
    corr = _corr_map(movie, radius=FROZEN_PARAMS.neighborhood_radius)
    sc = ndi.gaussian_filter(score + 0.5 * corr, sigma=FROZEN_PARAMS.smoothing_sigma, mode="nearest")
    mask = ndi.binary_fill_holes(sc > FROZEN_PARAMS.score_threshold)
    lab = cc_label(mask)
    if lab.max() == 0:
        return dets, np.zeros((0, movie.shape[1], movie.shape[2]), dtype=bool)
    from skimage.feature import peak_local_max
    dist = ndi.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=int(FROZEN_PARAMS.min_distance), labels=lab, exclude_border=False)
    markers = np.zeros(lab.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    from skimage.segmentation import watershed
    ws = watershed(-dist, markers, mask=mask) if markers.max() > 0 else lab
    out_masks = []
    for reg in regionprops(ws):
        area = int(reg.area)
        if FROZEN_PARAMS.min_area <= area <= FROZEN_PARAMS.max_area:
            m = np.zeros(lab.shape, dtype=bool)
            m[reg.slice][ws[reg.slice] == reg.label] = True
            out_masks.append(m)
    return dets, np.stack(out_masks, axis=0) if out_masks else np.zeros((0, movie.shape[1], movie.shape[2]), dtype=bool)


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--records", type=Path, default=paths["cache"] / "splits/neurofinder_records.json")
    ap.add_argument("--split", type=Path, default=paths["cache"] / "splits/neurofinder_s1_crosslab.json")
    ap.add_argument("--noise-stats", type=Path, default=paths["cache"] / "noise_stats.json")
    ap.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    ap.add_argument("--n-frames", type=int, default=1600)
    ap.add_argument("--max-packages", type=int, default=None)
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_06a_soma_detection.json")
    ap.add_argument("--out-md", type=Path, default=paths["reports"] / "r4_20261223/r4_06a_soma_detection.md")
    args = ap.parse_args(argv)

    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_06a_soma")
    records = json.loads(args.records.read_text())["records"]
    split = json.loads(args.split.read_text())["folds"][0]
    by_id = {r["sample_id"]: r for r in records}
    test_ids = split["test"][: args.max_packages] if args.max_packages else split["test"]
    psis = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    static = SamplingSpecV2(axes="TYX", pattern="static", ky=4, kz=1)
    models = {
        "unet3d_l1_psis_ky4": _load_checkpoint(args.runs_dir / "unet3d_l1_psis_ky4__s0/best.pt", device),
        "ad_recon_func_psis_ky4": _load_checkpoint(args.runs_dir / "ad_recon_func_psis_ky4__s0/best.pt", device),
        "lp6x_ad_recon_pg_dc": _load_checkpoint(args.runs_dir / "lp6x_ad_recon_pg_dc__s0/best.pt", device),
    }
    from spur_mpm.v2.data.io import read_neurofinder_rois
    rows = []
    for sid in test_ids:
        rec = by_id[sid]
        raw_path = rec.get("noisy_path")
        raw = np.load(raw_path, mmap_mode="r") if str(raw_path).endswith(".npy") else None
        movie_raw = np.asarray(raw[: args.n_frames], dtype=np.float32)
        h, w = movie_raw.shape[1:]
        masks = read_neurofinder_rois(rec["regions_path"], (h, w))
        refs = []
        for i in range(masks.shape[0]):
            m = masks[i]
            ys, xs = np.nonzero(m)
            if ys.size == 0:
                continue
            refs.append({
                "label": i + 1, "area": int(m.sum()),
                "centroid_yx": [float(ys.mean()), float(xs.mean())],
                "bbox": [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
                "mask": m[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
            })
        pixel_um = float(rec.get("pixel_um", 1.0))
        fps_hz = float(rec.get("fps_hz", 7.5))
        prep_s = _prepare(movie_raw, static, pixel_um)
        prep_p = _prepare(movie_raw, psis, pixel_um)
        st_raw = prep_p["norm_stats"]
        ref_norm = np.clip((movie_raw - st_raw["offset"]) / max(st_raw["scale"], 1e-6), -0.2, 4.0).astype(np.float32)
        methods: dict[str, np.ndarray] = {
            "Dense_self_check": ref_norm,
            "I0_static": prep_s["i0"],
            "I0_psis_st": interpolate_sparse(prep_p["y_obs"], prep_p["mask"], axes="TYX", temporal_blend=0.5),
            # gaussian sigma fixed 0.8 here (R4-06a detector protocol disclosure)
            "I0_gauss_psis": gaussian_smooth_baseline(prep_p["i0"], (0.8, 0.8, 0.8)),
        }
        for arm, model in models.items():
            prep = prep_p
            inp = {"mask": prep["mask"], "y_obs": prep["y_obs"], "i0": prep["i0"], "dist": prep["dist"]}
            out = infer_tiled_axis0(model, prep["y_obs"], psis, device,
                                    window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32,
                                    voxel_um=(1.0, pixel_um, pixel_um), amp=True,
                                    precomputed_inputs=inp)
            methods[arm] = out["mu"].astype(np.float32)
        # evaluate detections & functional metrics
        for name, mov in methods.items():
            dets, dmask = _detect_masks(mov)
            ev = evaluate_detection(dets, refs, iou_threshold=FROZEN_MATCH["iou_threshold"],
                                    centroid_dist_px=FROZEN_MATCH["centroid_dist_px"])
            # end-to-end automatic ROI function (only if detections exist)
            func = {}
            if dmask.shape[0] > 0:
                try:
                    func = evaluate_functional_movie(mov, ref_norm, dmask, pixel_um=pixel_um, fps_hz=fps_hz,
                                                     norm_stats=st_raw, match_tol_ms=250.0)
                    func = {k: float(func.get(k, float("nan"))) for k in
                            ("event_f1", "event_precision", "event_recall", "dff_pearson_median", "delta_r_near_abs")}
                except Exception as exc:
                    func = {"error": str(exc)}
            exp_func = evaluate_functional_movie(mov, ref_norm, masks, pixel_um=pixel_um, fps_hz=fps_hz,
                                                 norm_stats=st_raw, match_tol_ms=250.0)
            rows.append({
                "sample_id": sid, "method": name, "n_frames": int(mov.shape[0]),
                "n_detected": len(dets), "n_ref": len(refs),
                **{k: ev[k] for k in ("tp", "precision", "recall", "f1", "splits", "merges", "small_soma_recall",
                                       "small_area_threshold", "n_ref", "n_pred")},
                "end_to_end_auto_roi": func,
                "expert_roi_func": {k: float(exp_func.get(k, float("nan"))) for k in
                                    ("event_f1", "event_precision", "event_recall", "dff_pearson_median")},
            })
            print(f"[R4-06a] {sid} {name}: det={len(dets)} ref={len(refs)} F1={ev['f1']:.3f} rec={ev['recall']:.3f} "
                  f"prec={ev['precision']:.3f}", flush=True)
        del methods
    payload = {"schema": "spur_mpm_v2_r4_06a_soma_eval_v1", "n_frames": int(args.n_frames),
               "detector_params": FROZEN_PARAMS.__dict__, "frozen_match": FROZEN_MATCH,
               "detector_frozen_on": "neurofinder.00.08 [0,1600) dense reference",
               "rows": rows}
    assert_v2_writable_path(args.out_json.parent).mkdir(parents=True, exist_ok=True)
    save_json(assert_v2_writable_path(args.out_json), payload)
    # aggregated per method
    md = ["# R4-06a 零训练自动胞体检测评估", "",
          f"- n_frames={args.n_frames}; detector={FROZEN_PARAMS}; match={FROZEN_MATCH}",
          "- 漏检计入分母；专家 ROI 为参照，非噪声真值。", "",
          "| Method | Objects (mean) | Precision | Recall | F1 | Splits | Merges | Small soma recall | Auto-ROI Event F1 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    methods_order = list(dict.fromkeys(r["method"] for r in rows))
    for m in methods_order:
        ar = [r for r in rows if r["method"] == m]
        def mm(k):
            v = [float(r[k]) for r in ar if r.get(k) is not None and np.isfinite(float(r[k]))]
            return float(np.mean(v)) if v else float("nan")
        md.append(f"| `{m}` | {mm('n_detected'):.1f} | {mm('precision'):.3f} | {mm('recall'):.3f} | {mm('f1'):.3f} | "
                  f"{mm('splits'):.1f} | {mm('merges'):.1f} | {mm('small_soma_recall'):.3f} | "
                  f"{mm_auto(ar):.3f} |")
    args.out_md.write_text("\n".join(md) + "\n")
    print("wrote", args.out_json)
    return 0


def prepare_from(prep: dict[str, Any]) -> np.ndarray:
    return prep["i0"]


def fit_movie_obs_norm_local(movie: np.ndarray, masks: np.ndarray) -> dict[str, float]:
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    mask = generate_mask(movie.shape, SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1), axis0_offset=0)
    return fit_movie_obs_norm(movie, obs_mask=mask, black_border=16)


def mm_auto(ar: list[dict[str, Any]]) -> float:
    vals = []
    for r in ar:
        v = r.get("end_to_end_auto_roi", {}).get("event_f1")
        if v is not None and np.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
