"""R4-06a: deterministic lightweight automatic soma detector (zero training).

Input: reconstructed functional movie ``(T, H, W)`` (normalized or physical;
brightness-only) + fixed threshold parameters frozen on the validation movie
(Neurofinder 00.08, frames [0, 1600)).

The detector deliberately uses only reference-free signals:
  1. mean projection ``mu_img = mean_t(movie)`` (soma brightness);
  2. local temporal correlation map ``corr_map``: Pearson correlation between
     each pixel's temporal trace and its 3x3 spatial neighbourhood mean trace,
     which suppresses shot-noise pixels and preserves coherent soma transients.
Score = z(mu_img) + z(corr_map) (positive).  Threshold + connected components +
watershed-like splitting via distance transform local maxima (deterministic),
min/max area filters.  No expert masks enter detection; expert masks are used
ONLY for scoring (IoU / centroid matching).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

__all__ = ["SomaDetectorParams", "score_map", "detect_regions", "detect_from_score", "detect_somas", "match_somas", "evaluate_detection"]


@dataclass(frozen=True)
class SomaDetectorParams:
    score_threshold: float = 1.5
    min_area: int = 12
    max_area: int = 400
    min_distance: int = 5
    neighborhood_radius: int = 1
    smoothing_sigma: float = 1.0
    # R4-06a fix: local low-frequency background removal on the mean image.
    # ``background_sigma <= 0`` disables it (legacy behaviour); the frozen R4-06a
    # protocol grid-selects this value on the validation movie.
    background_sigma: float = 0.0
    # Weight of the local temporal-correlation map relative to the z-scored
    # high-passed mean projection (grid-selectable on validation only).
    corr_weight: float = 0.5


def _corr_map(movie: np.ndarray, radius: int = 1) -> np.ndarray:
    t, h, w = movie.shape
    m = np.asarray(movie, dtype=np.float32)
    # local spatial mean trace
    k = 2 * radius + 1
    local = ndi.uniform_filter(m, size=(1, k, k), mode="nearest")
    mc = m - m.mean(axis=0, keepdims=True)
    lc = local - local.mean(axis=0, keepdims=True)
    num = (mc * lc).mean(axis=0)
    den = np.sqrt((mc * mc).mean(axis=0) * (lc * lc).mean(axis=0)) + 1e-8
    return (num / den).astype(np.float32)


def score_map(movie: np.ndarray, params: SomaDetectorParams = SomaDetectorParams()) -> np.ndarray:
    """Reference-free detection score map ``z(highpass mean) + 0.5 * local corr``.

    The mean projection is high-pass filtered with a Gaussian of
    ``params.background_sigma`` pixels (when > 0) so a slowly varying neuropil
    background is removed before z-scoring; without it, dim somata on bright
    background regions never reach the threshold (R4-06a reviewer defect b).
    """
    arr = np.asarray(movie, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T,H,W) movie, got {arr.shape}")
    mu = arr.mean(axis=0).astype(np.float32)
    if params.background_sigma and params.background_sigma > 0:
        mu = mu - ndi.gaussian_filter(mu, sigma=float(params.background_sigma), mode="nearest")
    span = float(np.percentile(mu, 99) - np.median(mu))
    mu_z = (mu - np.median(mu)) / max(span, 1e-6)
    corr = _corr_map(arr, radius=params.neighborhood_radius)
    score = mu_z + float(params.corr_weight) * corr
    return ndi.gaussian_filter(score, sigma=params.smoothing_sigma, mode="nearest")


def detect_regions(score: np.ndarray, mu: np.ndarray, params: SomaDetectorParams) -> list[dict[str, Any]]:
    """Threshold + watershed on an already-computed score map; NO area filtering.

    Split out so the validation grid can reuse one watershed pass across all
    ``min_area``/``max_area`` values (only the region list is filtered cheaply).
    """
    mask = np.asarray(score, dtype=np.float32) > params.score_threshold
    mask = ndi.binary_fill_holes(mask)
    lab = label(mask)
    if lab.max() == 0:
        return []
    dist = ndi.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=int(params.min_distance), labels=lab, exclude_border=False)
    markers = np.zeros(lab.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    if markers.max() > 0:
        ws = watershed(-dist, markers, mask=mask)
    else:
        ws = lab
    out: list[dict[str, Any]] = []
    for reg in regionprops(ws, intensity_image=mu):
        cy, cx = reg.centroid
        out.append({
            "label": int(reg.label),
            "area": int(reg.area),
            "centroid_yx": [float(cy), float(cx)],
            "bbox": [int(x) for x in reg.bbox],
            "mask": (ws[reg.slice] == reg.label),
        })
    out.sort(key=lambda r: (r["centroid_yx"][0], r["centroid_yx"][1]))
    return out


def detect_from_score(score: np.ndarray, mu: np.ndarray, params: SomaDetectorParams) -> list[dict[str, Any]]:
    """Threshold + watershed + area filter on an already-computed score map."""
    regs = detect_regions(score, mu, params)
    return [r for r in regs if int(params.min_area) <= int(r["area"]) <= int(params.max_area)]


def detect_somas(movie: np.ndarray, params: SomaDetectorParams = SomaDetectorParams()) -> list[dict[str, Any]]:
    """Return deterministic soma detections as list of dicts with bbox/area/centroid/mask."""
    arr = np.asarray(movie, dtype=np.float32)
    score = score_map(arr, params)
    mu = arr.mean(axis=0).astype(np.float32)
    return detect_from_score(score, mu, params)


def match_somas(pred: list[dict[str, Any]], ref: list[dict[str, Any]], *, iou_threshold: float = 0.3,
                centroid_dist_px: float | None = None) -> dict[str, Any]:
    """Greedy 1-to-1 matching by IoU >= threshold or centroid distance criterion."""
    # reconstruct full masks for IoU
    def full(m, shape):
        return m

    matched_pairs = []
    used_ref: set[int] = set()
    pred_matched: dict[int, int] = {}
    ref_matched: dict[int, int] = {}
    if ref:
        ref_cy = np.asarray([r["centroid_yx"][0] for r in ref], dtype=np.float64)
        ref_cx = np.asarray([r["centroid_yx"][1] for r in ref], dtype=np.float64)
        ref_y0 = np.asarray([r["bbox"][0] for r in ref], dtype=np.float64)
        ref_x0 = np.asarray([r["bbox"][1] for r in ref], dtype=np.float64)
        ref_y1 = np.asarray([r["bbox"][2] for r in ref], dtype=np.float64)
        ref_x1 = np.asarray([r["bbox"][3] for r in ref], dtype=np.float64)
    else:
        ref_cy = ref_cx = ref_y0 = ref_x0 = ref_y1 = ref_x1 = np.zeros(0)
    for pi, p in enumerate(pred):
        pc = p["centroid_yx"]
        pr = max(1, (p["area"] / np.pi) ** 0.5)
        py0, px0, py1, px1 = p["bbox"]
        # vectorized prefilter: bbox overlap OR centroid within distance criterion
        cand = (px1 > ref_x0) & (px0 < ref_x1) & (py1 > ref_y0) & (py0 < ref_y1)
        if centroid_dist_px is not None:
            d_to_ref = np.hypot(pc[0] - ref_cy, pc[1] - ref_cx)
            cand = cand | (d_to_ref <= float(centroid_dist_px))
        best = None
        for ri in np.flatnonzero(cand):
            ri = int(ri)
            if ri in used_ref:
                continue
            r = ref[ri]
            rc = r["centroid_yx"]
            d = float(np.hypot(pc[0] - rc[0], pc[1] - rc[1]))
            # approximate IoU via bbox overlap of masks placed in common local window
            # (masks stored relative to their bbox)
            def to_full(obj, shape):
                return obj
            # compute IoU on cropped intersection if bboxes overlap
            py0, px0, py1, px1 = p["bbox"]
            ry0, rx0, ry1, rx1 = r["bbox"]
            iy0, ix0 = max(py0, ry0), max(px0, rx0)
            iy1, ix1 = min(py1, ry1), min(px1, rx1)
            inter = 0
            if iy1 > iy0 and ix1 > ix0:
                pm = p["mask"][iy0 - py0:iy1 - py0, ix0 - px0:ix1 - px0]
                rm = r["mask"][iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
                if pm.shape == rm.shape:
                    inter = int(np.logical_and(pm, rm).sum())
            union = p["area"] + r["area"] - inter
            iou = float(inter / max(union, 1))
            ok = iou >= float(iou_threshold)
            if centroid_dist_px is not None and d <= float(centroid_dist_px):
                ok = True
            if ok:
                key = (tuple(pc), tuple(rc), iou, d)
                if best is None or (iou, -d) > (best[2], -best[3]):
                    best = (pi, ri, iou, d)
        if best is not None:
            pi_, ri_, iou, d = best
            matched_pairs.append({"pred": pi_, "ref": ri_, "iou": iou, "centroid_dist": d})
            used_ref.add(ri_)
            pred_matched[pi_] = ri_
            ref_matched[ri_] = pi_
    return {
        "matched": matched_pairs,
        "pred_matched": pred_matched,
        "ref_matched": ref_matched,
        "n_pred": len(pred), "n_ref": len(ref),
    }


def evaluate_detection(pred: list[dict[str, Any]], ref: list[dict[str, Any]], *, iou_threshold: float = 0.3,
                       centroid_dist_px: float | None = None, small_area_threshold: float | None = None) -> dict[str, Any]:
    m = match_somas(pred, ref, iou_threshold=iou_threshold, centroid_dist_px=centroid_dist_px)
    tp = len(m["matched"])
    prec = tp / max(len(pred), 1) if pred else (0.0 if ref else 1.0)
    rec = tp / max(len(ref), 1) if ref else (0.0 if pred else 1.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    # splits: reference matched by >1 predicted (within proximity) — approximated by
    # counting predicted whose centroid lies inside/near a matched reference bbox
    splits = 0
    merges = 0
    if small_area_threshold is None:
        areas = [r["area"] for r in ref]
        small_area_threshold = float(np.percentile(areas, 25)) if areas else 0.0
    small_ref = [r for r in ref if r["area"] <= small_area_threshold]
    small_matched = sum(1 for ri, r in enumerate(ref) if r["area"] <= small_area_threshold and ri in m["ref_matched"])
    # split detection: reference object whose bbox is covered by >=2 predicted objects
    for ri, r in enumerate(ref):
        ry0, rx0, ry1, rx1 = r["bbox"]
        cover = 0
        for p in pred:
            pc = p["centroid_yx"]
            if ry0 <= pc[0] < ry1 and rx0 <= pc[1] < rx1:
                cover += 1
        if cover >= 2:
            splits += 1
    # merge detection: predicted object whose bbox contains >=2 reference centroids
    for p in pred:
        py0, px0, py1, px1 = p["bbox"]
        cnt = 0
        for r in ref:
            rc = r["centroid_yx"]
            if py0 <= rc[0] <= py1 and px0 <= rc[1] <= px1:
                cnt += 1
        if cnt >= 2:
            merges += 1
    return {
        "n_pred": len(pred), "n_ref": len(ref), "tp": tp,
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "splits": int(splits), "merges": int(merges),
        "small_soma_recall": float(small_matched / max(len(small_ref), 1)) if small_ref else float("nan"),
        "small_area_threshold": float(small_area_threshold),
    }
