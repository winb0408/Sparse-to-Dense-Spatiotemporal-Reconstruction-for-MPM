"""Reference-anchored CNR metrics for functional and structural v2 evaluation.

All ROI selection inputs are reference/GT-only.  No function in this module
accepts model scores for selecting ROIs, which prevents smoothing-based CNR
inflation from becoming a hidden selection criterion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

__all__ = [
    "annulus_excluding_rois",
    "precompute_vessel_annulus",
    "precompute_neurofinder_cnr_geometry",
    "cnr_spat_bg",
    "cnr_spat_pool",
    "cnr_temp",
    "cnr_gt_err",
    "cnr_vessel_bg",
    "cnr_vessel_pool",
    "reference_peak_frames",
    "compute_neurofinder_cnr",
    "compute_vessel_cnr",
    "load_curated_cnr_rois",
]


def _safe_ratio(num: float, den: float) -> float:
    return float(num / max(float(den), 1e-8)) if np.isfinite(num) and np.isfinite(den) and den >= 0.0 else float("nan")


def _disk_annulus(mask: np.ndarray, inner_px: float, outer_px: float) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    dil_outer = ndimage.binary_dilation(m, iterations=max(1, int(np.ceil(outer_px))))
    dil_inner = ndimage.binary_dilation(m, iterations=max(0, int(np.floor(inner_px))))
    return dil_outer & ~dil_inner


def annulus_excluding_rois(
    roi_mask: np.ndarray,
    all_roi_masks: np.ndarray | None = None,
    *,
    pixel_um: float = 1.0,
    inner_um: float = 2.0,
    outer_um: float = 8.0,
) -> np.ndarray:
    """Build a local neuropil/vessel annulus while excluding every ROI."""
    px = max(float(pixel_um), 1e-6)
    ring = _disk_annulus(roi_mask, inner_um / px, outer_um / px)
    if all_roi_masks is not None:
        others = np.asarray(all_roi_masks, dtype=bool)
        if others.ndim == 3:
            ring &= ~np.any(others, axis=0)
        else:
            ring &= ~others
    return ring


def cnr_spat_bg(frame: np.ndarray, roi_mask: np.ndarray, all_roi_masks: np.ndarray | None = None, *, pixel_um: float = 1.0) -> float:
    """Soma/vessel-vs-local-background CNR using background standard deviation."""
    x = np.asarray(frame, dtype=np.float64)
    fg = x[np.asarray(roi_mask, dtype=bool)]
    bg = x[annulus_excluding_rois(roi_mask, all_roi_masks, pixel_um=pixel_um)]
    if fg.size == 0 or bg.size < 2:
        return float("nan")
    return _safe_ratio(float(np.mean(fg) - np.mean(bg)), float(np.std(bg, ddof=1)))


def cnr_spat_pool(frame: np.ndarray, roi_mask: np.ndarray, all_roi_masks: np.ndarray | None = None, *, pixel_um: float = 1.0) -> float:
    """Pooled spatial CNR that penalizes internal foreground striping."""
    x = np.asarray(frame, dtype=np.float64)
    fg = x[np.asarray(roi_mask, dtype=bool)]
    bg = x[annulus_excluding_rois(roi_mask, all_roi_masks, pixel_um=pixel_um)]
    if fg.size < 2 or bg.size < 2:
        return float("nan")
    pooled = np.sqrt(0.5 * (np.var(fg, ddof=1) + np.var(bg, ddof=1)))
    return _safe_ratio(float(np.mean(fg) - np.mean(bg)), float(pooled))


def cnr_temp(trace: np.ndarray) -> float:
    """Temporal transient CNR from p99.5-p20 over robust frame-difference noise."""
    y = np.asarray(trace, dtype=np.float64).ravel()
    if y.size < 4:
        return float("nan")
    dy = np.diff(y)
    mad = float(np.median(np.abs(dy - np.median(dy))))
    denom = mad / (0.6745 * np.sqrt(2.0))
    return _safe_ratio(float(np.percentile(y, 99.5) - np.percentile(y, 20.0)), denom)


def _dff(trace: np.ndarray) -> np.ndarray:
    y = np.asarray(trace, dtype=np.float64)
    f0 = float(np.percentile(y, 20.0))
    return (y - f0) / max(abs(f0), 1e-8)


def cnr_gt_err(pred_trace: np.ndarray, clean_trace: np.ndarray) -> float:
    """True-reference error CNR; smoothing cannot improve the error denominator."""
    p = _dff(pred_trace)
    g = _dff(clean_trace)
    if p.shape != g.shape or p.size < 2:
        return float("nan")
    err = float(np.sqrt(np.mean((p - g) ** 2)))
    return _safe_ratio(float(np.percentile(g, 99.5) - np.percentile(g, 20.0)), err)


def precompute_vessel_annulus(
    vessel_mask: np.ndarray,
    *,
    inner_px: float = 2.0,
    outer_px: float = 8.0,
    all_vessel_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Precompute the perivascular annulus mask once so multiple arms reuse it."""
    ring = _disk_annulus(vessel_mask, inner_px, outer_px)
    if all_vessel_mask is not None:
        ring &= ~np.asarray(all_vessel_mask, dtype=bool)
    return ring


def cnr_vessel_bg(
    frame: np.ndarray,
    vessel_mask: np.ndarray,
    *,
    inner_px: float = 2.0,
    outer_px: float = 8.0,
    all_vessel_mask: np.ndarray | None = None,
    ring_mask: np.ndarray | None = None,
) -> float:
    """Structural vessel-vs-local-background CNR."""
    ring = (
        np.asarray(ring_mask, dtype=bool)
        if ring_mask is not None
        else precompute_vessel_annulus(
            vessel_mask, inner_px=inner_px, outer_px=outer_px, all_vessel_mask=all_vessel_mask
        )
    )
    x = np.asarray(frame, dtype=np.float64)
    fg, bg = x[np.asarray(vessel_mask, dtype=bool)], x[ring]
    if fg.size == 0 or bg.size < 2:
        return float("nan")
    return _safe_ratio(float(np.mean(fg) - np.mean(bg)), float(np.std(bg, ddof=1)))


def cnr_vessel_pool(
    frame: np.ndarray,
    vessel_mask: np.ndarray,
    *,
    inner_px: float = 2.0,
    outer_px: float = 8.0,
    all_vessel_mask: np.ndarray | None = None,
    ring_mask: np.ndarray | None = None,
) -> float:
    """Structural pooled vessel CNR, including foreground variance penalty."""
    ring = (
        np.asarray(ring_mask, dtype=bool)
        if ring_mask is not None
        else precompute_vessel_annulus(
            vessel_mask, inner_px=inner_px, outer_px=outer_px, all_vessel_mask=all_vessel_mask
        )
    )
    x = np.asarray(frame, dtype=np.float64)
    fg, bg = x[np.asarray(vessel_mask, dtype=bool)], x[ring]
    if fg.size < 2 or bg.size < 2:
        return float("nan")
    den = np.sqrt(0.5 * (np.var(fg, ddof=1) + np.var(bg, ddof=1)))
    return _safe_ratio(float(np.mean(fg) - np.mean(bg)), float(den))


def reference_peak_frames(reference_movie: np.ndarray, roi_masks: np.ndarray) -> np.ndarray:
    """Return one activation frame per ROI using the reference movie only."""
    movie = np.asarray(reference_movie, dtype=np.float32)
    masks = np.asarray(roi_masks, dtype=bool)
    flat = movie.reshape(movie.shape[0], -1)
    peaks = np.zeros(masks.shape[0], dtype=np.int64)
    for i in range(masks.shape[0]):
        idx = np.flatnonzero(masks[i].ravel())
        if idx.size:
            peaks[i] = int(np.argmax(flat[:, idx].mean(axis=1)))
    return peaks


def precompute_neurofinder_cnr_geometry(
    reference_movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    pixel_um: float = 1.0,
    inner_um: float = 2.0,
    outer_um: float = 8.0,
) -> dict[str, Any]:
    """Precompute per-ROI bounding-box annuli, flat pixel indices, and ref traces once per movie."""
    ref = np.asarray(reference_movie, dtype=np.float32)
    masks = np.asarray(roi_masks, dtype=bool)
    t_len, h, w = ref.shape
    flat_ref = ref.reshape(t_len, -1)
    px = max(float(pixel_um), 1e-6)
    inner_px = inner_um / px
    outer_px = outer_um / px
    pad = max(1, int(np.ceil(outer_px))) + 1
    union_all = np.any(masks, axis=0) if masks.shape[0] else np.zeros((h, w), dtype=bool)

    entries: list[dict[str, Any]] = []
    for i in range(masks.shape[0]):
        m = masks[i]
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            entries.append({
                "roi_index": i,
                "peak_frame_ref": 0,
                "roi_flat": np.zeros(0, dtype=np.int64),
                "ring_flat": np.zeros(0, dtype=np.int64),
                "gt_trace": np.zeros(t_len, dtype=np.float64),
                "ref_cnr_temp": float("nan"),
            })
            continue
        roi_flat = (ys * w + xs).astype(np.int64)
        gt_trace = flat_ref[:, roi_flat].mean(axis=1, dtype=np.float64)
        peak_t = int(np.argmax(gt_trace))

        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        sub_m = m[y0:y1, x0:x1]
        sub_ring = _disk_annulus(sub_m, inner_px, outer_px) & ~union_all[y0:y1, x0:x1]
        ry, rx = np.nonzero(sub_ring)
        ring_flat = ((ry + y0) * w + (rx + x0)).astype(np.int64)
        entries.append({
            "roi_index": i,
            "peak_frame_ref": peak_t,
            "roi_flat": roi_flat,
            "ring_flat": ring_flat,
            "gt_trace": gt_trace,
            "ref_cnr_temp": cnr_temp(gt_trace),
        })
    return {"entries": entries, "shape": ref.shape, "pixel_um": float(pixel_um)}


def compute_neurofinder_cnr(
    pred_movie: np.ndarray,
    reference_movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    pixel_um: float = 1.0,
    curated_indices: list[int] | None = None,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all functional CNR families for all and reference-curated ROIs."""
    pred = np.asarray(pred_movie, dtype=np.float32)
    ref = np.asarray(reference_movie, dtype=np.float32)
    masks = np.asarray(roi_masks, dtype=bool)
    if pred.shape != ref.shape or pred.ndim != 3 or masks.shape[1:] != pred.shape[1:]:
        raise ValueError("pred/reference movies and ROI masks have incompatible shapes")
    geom = (
        precomputed
        if precomputed is not None and precomputed.get("shape") == pred.shape
        else precompute_neurofinder_cnr_geometry(ref, masks, pixel_um=pixel_um)
    )
    flat_pred = pred.reshape(pred.shape[0], -1)
    rows: list[dict[str, float | int]] = []
    for entry in geom["entries"]:
        i = int(entry["roi_index"])
        t = int(entry["peak_frame_ref"])
        roi_flat = entry["roi_flat"]
        ring_flat = entry["ring_flat"]
        gt = entry["gt_trace"]
        if roi_flat.size == 0:
            rows.append({
                "roi_index": i, "peak_frame_ref": t,
                "cnr_spat_bg": float("nan"), "cnr_spat_pool": float("nan"),
                "cnr_temp": float("nan"), "cnr_gt_err": float("nan"),
                "ref_cnr_temp": float(entry["ref_cnr_temp"]),
            })
            continue
        pt = flat_pred[:, roi_flat].mean(axis=1, dtype=np.float64)
        fg_vals = flat_pred[t, roi_flat].astype(np.float64)
        bg_vals = flat_pred[t, ring_flat].astype(np.float64) if ring_flat.size else np.empty(0, dtype=np.float64)
        if fg_vals.size > 0 and bg_vals.size >= 2:
            diff_m = float(np.mean(fg_vals) - np.mean(bg_vals))
            c_bg = _safe_ratio(diff_m, float(np.std(bg_vals, ddof=1)))
            c_pool = (
                _safe_ratio(diff_m, float(np.sqrt(0.5 * (np.var(fg_vals, ddof=1) + np.var(bg_vals, ddof=1)))))
                if fg_vals.size >= 2 else float("nan")
            )
        else:
            c_bg = float("nan")
            c_pool = float("nan")
        rows.append({
            "roi_index": i, "peak_frame_ref": t,
            "cnr_spat_bg": c_bg,
            "cnr_spat_pool": c_pool,
            "cnr_temp": cnr_temp(pt), "cnr_gt_err": cnr_gt_err(pt, gt),
            "ref_cnr_temp": float(entry["ref_cnr_temp"]),
        })
    selected = set(int(i) for i in (curated_indices or []))
    def summarize(items: list[dict[str, float | int]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(items)}
        for key in ("cnr_spat_bg", "cnr_spat_pool", "cnr_temp", "cnr_gt_err", "ref_cnr_temp"):
            vals = np.asarray([float(r[key]) for r in items if np.isfinite(float(r[key]))], dtype=np.float64)
            out[key] = {"median": float(np.median(vals)) if vals.size else float("nan"), "iqr": [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))] if vals.size else [float("nan"), float("nan")], "n": int(vals.size)}
        return out
    return {"all": summarize(rows), "curated": summarize([r for r in rows if int(r["roi_index"]) in selected]), "roi_rows": rows, "curated_indices": sorted(selected)}


def compute_vessel_cnr(
    frame: np.ndarray,
    vessel_mask: np.ndarray,
    *,
    inner_px: float = 2.0,
    outer_px: float = 8.0,
    ring_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Return both structural CNR variants for one GT-defined ROI."""
    vm = np.asarray(vessel_mask, dtype=bool)
    ring = (
        np.asarray(ring_mask, dtype=bool)
        if ring_mask is not None
        else precompute_vessel_annulus(vm, inner_px=inner_px, outer_px=outer_px, all_vessel_mask=vm)
    )
    return {
        "cnr_vessel_bg": cnr_vessel_bg(frame, vm, ring_mask=ring),
        "cnr_vessel_pool": cnr_vessel_pool(frame, vm, ring_mask=ring),
    }


def load_curated_cnr_rois(path: str | Path) -> dict[str, Any]:
    """Load a cache manifest and reject prediction-dependent selection metadata."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("selection") != "reference_only_deterministic":
        raise ValueError("CNR ROI manifest is not marked reference-only")
    return payload
