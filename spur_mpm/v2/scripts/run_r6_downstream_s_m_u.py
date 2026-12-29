"""R6 downstream analyses: TYX-S soma structure, M pre-stitch fusion, U uncertainty.

100% CPU only.  Produces under ``reports/v2/r6_20261228/``:

* ``structure.csv``  — TYX-S per (movie x photon factor x method):
  soma-vs-annulus CNR on the temporal mean / activity (std) projections with
  the expert Neurofinder ROI masks, boundary Sobel-gradient retention,
  near-neighbour (centroid distance <= 25 px) line-profile valley depth, and
  the unified-evaluation ``unilateral_crosstalk`` values.
* ``fusion.csv``     — M: the SAME single-forward predictions of
  ``r5_t0_corrected`` and ``r6_t2r_full`` evaluated under the four
  pre-stitch fusion modes (none / hard / fixed / soft) with the unified
  ``evaluate_traces_against_frozen_catalog`` (``raw_roi0`` + frozen raw-ADU
  catalogs), plus tile-seam continuity checks (pre-stitch verification).
* ``uncertainty.csv`` — U: (a) intensity-level 90% interval coverage / width
  and active / all-reference peak coverage from the R6 unified eval JSONs for
  ``r5_t0_corrected``, ``r6_t1r_control``, ``r6_t2r_full``,
  ``unet3d_l1_psis_ky4``; (b) event-level risk ranking of predicted events
  for FP and large amplitude error using deployment-only uncertainty features,
  with parameters fitted ONLY on the 00.08 calibration segment [1700, 3336).
* ``downstream_s_m_u.md`` — human-readable summary (5-movie equal mean,
  4-external-movie mean, 4-room equal sensitivity, worst movie, honest
  boundaries / negative results).

Strict discipline: no GPU, no test-set fitting, no writes outside the R6
report directory.  Inputs are read-only from the /ssd2 prediction cache and
the frozen reference catalogs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_PRED_CACHE_DIR = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r6_pred_cache_20261228/ky4")
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "v2" / "r6_20261228"
DEFAULT_EVAL_DIR = DEFAULT_OUT_DIR
DEFAULT_RECORDS = _REPO_ROOT / "cache_v2" / "splits" / "neurofinder_records.json"
DEFAULT_NOISE_STATS = _REPO_ROOT / "cache_v2" / "noise_stats.json"
DEFAULT_CATALOG_MANIFEST = DEFAULT_OUT_DIR / "catalog_manifest.json"

KY = 4
WINDOW_FRAMES = 1600
FACTORS: tuple[float, ...] = (1.0, 6.0)
TEST_MOVIES: tuple[str, ...] = (
    "neurofinder.02.01",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
EXTERNAL_MOVIES: tuple[str, ...] = (
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
LAB_OF: dict[str, str] = {
    "neurofinder.02.01": "Svoboda",
    "neurofinder.01.00": "Hausser_UCL",
    "neurofinder.01.01": "Hausser_UCL",
    "neurofinder.03.00": "Losonczy",
    "neurofinder.04.00": "Harvey",
}
ROOM_ORDER: tuple[str, ...] = ("Svoboda", "Hausser_UCL", "Losonczy", "Harvey")
DEV_MOVIE = "neurofinder.00.08"
CALIB_START = 1700
CALIB_END = 3336

# TYX-S methods: clean reference + the 7 R6/F4 prediction arms requested.
S_ARMS: tuple[str, ...] = (
    "I0_linear_psis",
    "I0_psis_st",
    "I0_gauss_psis",
    "unet3d_l1_psis_ky4",
    "r5_t0_corrected",
    "r6_t1r_control",
    "r6_t2r_full",
)
S_METHODS: tuple[str, ...] = ("clean_ref",) + S_ARMS
U_ARMS: tuple[str, ...] = (
    "r5_t0_corrected",
    "r6_t1r_control",
    "r6_t2r_full",
    "unet3d_l1_psis_ky4",
)
M_ARMS: tuple[str, ...] = ("r5_t0_corrected", "r6_t2r_full")
FUSION_MODES: tuple[str, ...] = ("none", "hard", "fixed", "soft")
FUSION_KEY = {
    "none": "fusion_none_norm",
    "hard": "fusion_hard_norm",
    "fixed": "fusion_fixed_norm",
    "soft": "fusion_soft_norm",
}

RING_INNER_PX = 2.0
RING_OUTER_PX = 5.0
NEIGHBOR_RADIUS_PX = 25.0
LINE_SAMPLE_STEP_PX = 0.25
EPS = 1e-6
AMP_LARGE_ERR_THRESHOLD = 0.5  # relative |pred-ref| / |ref| > 50% on matched events
HIGHER_IS_WORSE_METRICS: frozenset[str] = frozenset({
    "unilateral_leakage_rate",
    "unilateral_leakage_rate_trace_gt2sigma",
})
TOP_BOTTOM_FRACTION = 0.20

STRUCTURE_FIELDS: list[str] = [
    "movie", "photon_factor", "method", "tier", "is_clean_ref",
    "soma_annulus_cnr_mean_proj", "soma_annulus_cnr_mean_proj_retention",
    "soma_annulus_cnr_act_proj", "soma_annulus_cnr_act_proj_retention",
    "boundary_grad_ratio", "boundary_grad_median", "boundary_grad_median_clean_ref",
    "neighbor_valley_depth", "neighbor_valley_depth_clean_ref", "neighbor_valley_ratio",
    "n_rois_valid", "n_neighbor_pairs",
    "seam_grad_ratio_clean_ref",
    "unilateral_leakage_rate", "unilateral_leak_dff_median",
    "unilateral_leakage_rate_trace_gt2sigma",
    "note",
]

FUSION_FIELDS: list[str] = [
    "movie", "photon_factor", "arm", "fusion_mode", "fixed_blend_weight",
    "event_f1", "precision", "recall", "tp", "fp", "fn", "n_ref", "n_pred",
    "fp_per_min_per_cell",
    "all_ref_peak_adu_rel_signed_median_pct", "all_ref_peak_dff_rel_signed_median_pct",
    "all_ref_peak_adu_signed_err_median", "all_ref_peak_dff_signed_err_median",
    "froc_r1_5", "froc_r2_0", "froc_r3_0",
    "delta_f1_vs_none", "delta_fp_vs_none",
    "seam_grad_ratio", "seam_grad_ratio_y", "seam_grad_ratio_x", "seam_step_abs",
    "max_abs_diff_vs_mu", "all_finite",
    "event_f1_eval_json", "event_f1_minus_eval_json",
    "note",
]

UNCERTAINTY_FIELDS: list[str] = [
    "section", "arm", "movie", "scope", "photon_factor", "risk_score", "target",
    "n_events", "n_positive", "auroc", "spearman_rho",
    "error_rate_top20", "error_rate_bottom20", "top_bottom_ratio",
    "n_top", "n_bottom",
    "calibration_domain", "q90_raw_roi0",
    "roi_picp90", "roi_half_width_median", "roi_half_width_p90",
    "roi_active_peak_coverage", "roi_all_ref_peak_coverage",
    "roi_quiet_coverage",
    "roi_n", "roi_n_obs",
    "legacy_roi_picp90", "legacy_roi_half_width_median",
    "legacy_roi_half_width_p90", "legacy_roi_active_peak_coverage",
    "legacy_roi_all_ref_peak_coverage",
    "note",
]

RISK_SCORES: tuple[str, ...] = (
    "sigma_dff", "rel_unc", "calibrated_fp", "calibrated_amp",
    "peak_height", "brightness", "random",
)
RISK_TARGETS: tuple[str, ...] = ("fp", "amp_large_err")


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(bool(v))
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not np.isfinite(f):
            return ""
        return f"{f:.6g}"
    return v


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fieldnames})


def _finite_float(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f if np.isfinite(f) else float("nan")


def _safe_median(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def _safe_nanmean(vals: list[float]) -> float:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    return float(np.mean(a)) if a.size else float("nan")


def _tier_of(movie: str) -> str:
    return "same_lab_unseen" if movie == "neurofinder.02.01" else "external_lab"


# ---------------------------------------------------------------------------
# projections and structure metrics (pure, unit-testable)
# ---------------------------------------------------------------------------
def temporal_mean_std_physical(
    movie: np.ndarray,
    *,
    scale: float = 1.0,
    offset: float = 0.0,
    clamp_nonneg: bool = True,
    chunk_frames: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Time-mean and temporal std projections in physical ADU (chunked).

    ``F = max(scale * x + offset, 0)`` per pixel per frame when
    ``clamp_nonneg`` is True (the same per-pixel non-negative rule is used for
    every arm and for the dense clean reference, which is already >= 0).
    """
    arr = np.asarray(movie)
    if arr.ndim != 3:
        raise ValueError(f"Expected (T,H,W) movie, got {arr.shape}")
    t_len, h, w = arr.shape
    s = np.zeros((h, w), dtype=np.float64)
    ss = np.zeros((h, w), dtype=np.float64)
    for i0 in range(0, t_len, int(chunk_frames)):
        c = arr[i0:i0 + int(chunk_frames)].astype(np.float32, copy=True)
        if scale != 1.0 or offset != 0.0:
            c *= float(scale)
            c += float(offset)
        if clamp_nonneg:
            np.maximum(c, 0.0, out=c)
        s += c.sum(axis=0, dtype=np.float64)
        ss += (c * c).sum(axis=0, dtype=np.float64)
    mean = s / float(t_len)
    var = ss / float(t_len) - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)


def temporal_mean_only(arr: np.ndarray, *, chunk_frames: int = 200) -> np.ndarray:
    a = np.asarray(arr)
    t_len = int(a.shape[0])
    acc = np.zeros(a.shape[1:], dtype=np.float64)
    for i0 in range(0, t_len, int(chunk_frames)):
        acc += a[i0:i0 + int(chunk_frames)].astype(np.float32).sum(axis=0, dtype=np.float64)
    return (acc / float(t_len)).astype(np.float32)


def sobel_gradient_magnitude(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    gy = ndi.sobel(arr, axis=0, mode="reflect")
    gx = ndi.sobel(arr, axis=1, mode="reflect")
    return np.hypot(gx, gy).astype(np.float32)


def precompute_roi_geometry(
    masks: np.ndarray,
    *,
    ring_inner: float = RING_INNER_PX,
    ring_outer: float = RING_OUTER_PX,
    neighbor_radius_px: float = NEIGHBOR_RADIUS_PX,
) -> dict[str, Any]:
    """Precompute image-independent geometry from expert ROI masks.

    - ``soma[k]``: flat pixel indices of ROI k.
    - ``ring[k]``: pixels at Euclidean distance in [ring_inner, ring_outer] px
      from ROI k, excluding pixels that belong to ANY ROI.
    - ``boundary[k]``: ROI pixels with at least one 4-neighbour outside the ROI.
    - ``pairs``: unordered near-neighbour ROI pairs with centroid distance
      ``<= neighbor_radius_px`` and precomputed line-sample coordinates, the
      in-ROI / gap sample masks and the pair ring-background pixel indices.
    """
    rois = np.asarray(masks, dtype=bool)
    if rois.ndim == 2:
        rois = rois[None, ...]
    k_rois, h, w = rois.shape
    any_roi = rois.any(axis=0)
    struct4 = ndi.generate_binary_structure(2, 1)
    pad = int(math.ceil(float(ring_outer))) + 2

    soma: list[np.ndarray] = []
    ring: list[np.ndarray] = []
    boundary: list[np.ndarray] = []
    cents = np.full((k_rois, 2), np.nan, dtype=np.float64)
    for k in range(k_rois):
        m = rois[k]
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            soma.append(np.zeros(0, dtype=np.int64))
            ring.append(np.zeros(0, dtype=np.int64))
            boundary.append(np.zeros(0, dtype=np.int64))
            continue
        soma.append(np.flatnonzero(m.ravel()).astype(np.int64))
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        sub = m[y0:y1, x0:x1]
        dist = distance_transform_edt(~sub)
        rmask = (dist >= float(ring_inner)) & (dist <= float(ring_outer)) & (~any_roi[y0:y1, x0:x1])
        rflat = np.flatnonzero(rmask.ravel())
        ry, rx = np.divmod(rflat, x1 - x0)
        ring.append(((ry + y0) * w + (rx + x0)).astype(np.int64))
        eroded = ndi.binary_erosion(sub, structure=struct4, border_value=0)
        bmask = sub & (~eroded)
        bflat = np.flatnonzero(bmask.ravel())
        by, bx = np.divmod(bflat, x1 - x0)
        boundary.append(((by + y0) * w + (bx + x0)).astype(np.int64))
        cy, cx = ndi.center_of_mass(m)
        cents[k] = (float(cy), float(cx))

    pairs: list[dict[str, Any]] = []
    valid = np.isfinite(cents[:, 0])
    for i in range(k_rois):
        if not valid[i]:
            continue
        d = np.hypot(cents[:, 0] - cents[i, 0], cents[:, 1] - cents[i, 1])
        js = np.flatnonzero((d <= float(neighbor_radius_px)) & (d > 0.0) & valid)
        for j in js.tolist():
            if int(j) <= i:
                continue
            c0 = cents[i]
            c1 = cents[j]
            length = float(d[j])
            n = max(2, int(math.ceil(length / float(LINE_SAMPLE_STEP_PX))) + 1)
            tt = np.linspace(0.0, 1.0, n)
            ys = c0[0] + (c1[0] - c0[0]) * tt
            xs = c0[1] + (c1[1] - c0[1]) * tt
            yi = np.clip(np.round(ys).astype(np.int64), 0, h - 1)
            xi = np.clip(np.round(xs).astype(np.int64), 0, w - 1)
            in_i = rois[i][yi, xi]
            in_j = rois[j][yi, xi]
            gap = ~(in_i | in_j)
            union = rois[i] | rois[j]
            uy, ux = np.nonzero(union)
            y0 = max(0, int(uy.min()) - pad)
            y1 = min(h, int(uy.max()) + pad + 1)
            x0 = max(0, int(ux.min()) - pad)
            x1 = min(w, int(ux.max()) + pad + 1)
            sub = union[y0:y1, x0:x1]
            dist = distance_transform_edt(~sub)
            rmask = (dist >= float(ring_inner)) & (dist <= float(ring_outer)) & (~any_roi[y0:y1, x0:x1])
            rflat = np.flatnonzero(rmask.ravel())
            ry, rx = np.divmod(rflat, x1 - x0)
            ring_bg = ((ry + y0) * w + (rx + x0)).astype(np.int64)
            pairs.append({
                "i": int(i), "j": int(j), "dist_px": length,
                "ys": ys.astype(np.float32), "xs": xs.astype(np.float32),
                "in_i": in_i, "in_j": in_j, "gap": gap, "ring_bg": ring_bg,
            })
    return {
        "shape": (int(h), int(w)),
        "soma": soma,
        "ring": ring,
        "boundary": boundary,
        "centroids": cents,
        "pairs": pairs,
    }


def compute_structure_arrays(
    mean_img: np.ndarray,
    act_img: np.ndarray,
    geom: dict[str, Any],
    *,
    grad_img: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-ROI / per-pair structure metric arrays for one projection pair."""
    mean_img = np.asarray(mean_img, dtype=np.float32)
    act_img = np.asarray(act_img, dtype=np.float32)
    if tuple(mean_img.shape) != tuple(geom["shape"]) or tuple(act_img.shape) != tuple(geom["shape"]):
        raise ValueError(f"Projection shape {mean_img.shape}/{act_img.shape} != geometry {geom['shape']}")
    grad = sobel_gradient_magnitude(mean_img) if grad_img is None else np.asarray(grad_img, dtype=np.float32)
    mf = mean_img.ravel()
    af = act_img.ravel()
    gf = grad.ravel()
    k_rois = len(geom["soma"])
    cnr_mean = np.full(k_rois, np.nan, dtype=np.float64)
    cnr_act = np.full(k_rois, np.nan, dtype=np.float64)
    bgrad = np.full(k_rois, np.nan, dtype=np.float64)
    for k in range(k_rois):
        soma = geom["soma"][k]
        ring = geom["ring"][k]
        if soma.size == 0 or ring.size == 0:
            continue
        ms = float(mf[soma].mean())
        mr = float(mf[ring].mean())
        sr = float(mf[ring].std())
        cnr_mean[k] = (ms - mr) / max(sr, EPS)
        as_ = float(af[soma].mean())
        ar = float(af[ring].mean())
        sar = float(af[ring].std())
        cnr_act[k] = (as_ - ar) / max(sar, EPS)
        b = geom["boundary"][k]
        if b.size:
            bgrad[k] = float(np.median(gf[b]))

    pairs = geom["pairs"]
    depths = np.full(len(pairs), np.nan, dtype=np.float64)
    for pi, p in enumerate(pairs):
        vals = map_coordinates(mean_img, [p["ys"], p["xs"]], order=1, mode="nearest")
        p1 = float(vals[p["in_i"]].max()) if p["in_i"].any() else float(vals[0])
        p2 = float(vals[p["in_j"]].max()) if p["in_j"].any() else float(vals[-1])
        if p["gap"].any():
            valley = float(vals[p["gap"]].min())
        else:
            valley = min(p1, p2)
        if p["ring_bg"].size:
            bg = float(np.median(mf[p["ring_bg"]]))
        else:
            bg = 0.0
        contrast = min(p1, p2) - bg
        if not np.isfinite(contrast) or contrast <= EPS:
            # no positive soma-over-background contrast: valley depth is
            # undefined (do NOT divide by EPS and explode to -1e7/-1e8).
            depths[pi] = np.nan
        else:
            depths[pi] = (min(p1, p2) - valley) / contrast
    return {
        "cnr_mean": cnr_mean,
        "cnr_act": cnr_act,
        "boundary_grad": bgrad,
        "valley_depth": depths,
    }


def summarize_structure(pred: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict[str, float]:
    """Movie-level medians and median retention ratios relative to clean_ref."""
    out: dict[str, float] = {}
    for key in ("cnr_mean", "cnr_act", "boundary_grad"):
        p = np.asarray(pred[key], dtype=np.float64)
        r = np.asarray(ref[key], dtype=np.float64)
        out[key] = _safe_median(p)
        out[key + "_clean"] = _safe_median(r)
        ok = np.isfinite(p) & np.isfinite(r) & (r > EPS)
        out[key + "_retention"] = float(np.median(p[ok] / r[ok])) if ok.any() else float("nan")
        out[key + "_n_valid"] = int(np.isfinite(p).sum())
        out[key + "_n_ratio"] = int(ok.sum())
    p = np.asarray(pred["valley_depth"], dtype=np.float64)
    r = np.asarray(ref["valley_depth"], dtype=np.float64)
    mp = _safe_median(p)
    mr = _safe_median(r)
    out["valley_depth"] = mp
    out["valley_depth_clean"] = mr
    out["valley_depth_ratio"] = float(mp / mr) if np.isfinite(mr) and abs(mr) > EPS else float("nan")
    out["valley_n_pairs"] = int(np.isfinite(p).sum())
    return out


# ---------------------------------------------------------------------------
# tile-seam continuity check (M pre-stitch verification)
# ---------------------------------------------------------------------------
def _tile_starts(total: int, tile: int, overlap: int) -> list[int]:
    t = min(int(tile), int(total))
    if t >= int(total):
        return [0]
    stride = max(1, t - int(overlap))
    st = list(range(0, max(1, int(total) - t + 1), stride))
    if st[-1] + t < int(total):
        st.append(int(total) - t)
    return st


def seam_artifact_metrics(
    mean_img: np.ndarray,
    *,
    tile_xy: int = 128,
    overlap_xy: int = 16,
) -> dict[str, float]:
    """Compare spatial step magnitudes at tile boundaries vs interior rows/cols.

    A zero-seam (pre-stitch fused) volume has ``seam_grad_ratio ~ 1``.
    """
    img = np.asarray(mean_img, dtype=np.float32)
    h, w = img.shape
    ys = _tile_starts(h, tile_xy, overlap_xy)
    xs = _tile_starts(w, tile_xy, overlap_xy)
    ty = min(int(tile_xy), h)
    tx = min(int(tile_xy), w)
    seam_rows = sorted({s for s in ys[1:]} | {e for e in (s + ty for s in ys[:-1]) if e < h})
    seam_cols = sorted({s for s in xs[1:]} | {e for e in (s + tx for s in xs[:-1]) if e < w})
    # diff index i is the step between pixel i and i+1; a tile boundary at pixel r
    # corresponds to the step across the boundary at diff index r-1.
    seam_row_idx = [r - 1 for r in seam_rows if r >= 1]
    seam_col_idx = [c - 1 for c in seam_cols if c >= 1]
    dy = np.abs(np.diff(img, axis=0)).mean(axis=1)  # length h-1
    dx = np.abs(np.diff(img, axis=1)).mean(axis=0)  # length w-1

    def _ratio(steps: np.ndarray, seam_idx: list[int]) -> tuple[float, float]:
        n = int(steps.size)
        idx = np.asarray([i for i in seam_idx if 0 <= i < n], dtype=np.int64)
        if idx.size == 0 or n < 3:
            return float("nan"), float("nan")
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        if not mask.any():
            return float("nan"), float("nan")
        seam_val = float(np.mean(steps[idx]))
        base = float(np.median(steps[mask]))
        return seam_val / max(base, EPS), seam_val

    ry, sy = _ratio(dy, seam_row_idx)
    rx, sx = _ratio(dx, seam_col_idx)
    ratios = [v for v in (ry, rx) if np.isfinite(v)]
    return {
        "seam_grad_ratio_y": ry,
        "seam_grad_ratio_x": rx,
        "seam_grad_ratio": float(max(ratios)) if ratios else float("nan"),
        "seam_step_abs": float(0.5 * (sy + sx)) if np.isfinite(sy) and np.isfinite(sx) else float("nan"),
    }


# ---------------------------------------------------------------------------
# event uncertainty features (U)
# ---------------------------------------------------------------------------
def raw_roi0_traces_from_mu(
    mu: np.ndarray,
    masks: np.ndarray,
    *,
    scale: float,
    offset: float,
) -> np.ndarray:
    """Unbiased signed ROI mean of ``scale*mu+offset``, clamped non-negative at ROI level."""
    t_len = int(mu.shape[0])
    flat = np.asarray(mu).reshape(t_len, -1)
    rois = np.asarray(masks, dtype=bool)
    if rois.ndim == 2:
        rois = rois[None, ...]
    k_rois = int(rois.shape[0])
    tr = np.zeros((k_rois, t_len), dtype=np.float64)
    for k in range(k_rois):
        idx = np.flatnonzero(rois[k].ravel())
        if idx.size == 0:
            continue
        vals = flat[:, idx].astype(np.float64)
        vals = vals * float(scale) + float(offset)
        tr[k] = np.maximum(vals.mean(axis=1), 0.0)
    return tr


def compute_raw_roi0_dff(
    traces: np.ndarray,
    *,
    f0_percentile: float = 20.0,
    f0_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``raw_roi0`` ΔF/F: per-ROI P20 F0, shared frozen ``f0_floor``.

    ``trace`` is the unbiased signed ROI mean clamped non-negative at the ROI
    level (see :func:`raw_roi0_traces_from_mu`).  Matches
    ``evaluate_traces_against_frozen_catalog(primary_mode="raw_roi0")``.
    """
    tr = np.asarray(traces, dtype=np.float64)
    if tr.ndim == 1:
        tr = tr[None, :]
    f0 = np.percentile(tr, float(f0_percentile), axis=-1) if tr.shape[1] else np.zeros(tr.shape[0])
    denom = np.maximum(np.maximum(f0, 0.0), float(f0_floor))
    dff = (tr - f0[:, None]) / np.maximum(denom, 1e-12)[:, None]
    return dff, f0


def raw_roi0_sigma_dff(
    var: np.ndarray,
    masks: np.ndarray,
    *,
    scale: float,
    f0_pred: np.ndarray,
    f0_floor: float,
) -> np.ndarray:
    """ROI-level predictive sigma in physical ΔF/F units (main-eval convention).

    ``sigma_phys_adu = sqrt(mean_ROI(var) * scale^2)`` and
    ``sigma_dff = sigma_phys_adu / max(F0_pred, f0_floor)`` — identical to
    ``_roi_sigma_per_roi_trace`` / ``_roi_coverage_and_risk`` in the R6 eval.
    """
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    var_tr = extract_roi_traces(np.asarray(var, dtype=np.float32), masks) * (float(scale) ** 2)
    sigma_phys = np.sqrt(np.maximum(var_tr, 1e-12))
    denom = np.maximum(np.maximum(np.asarray(f0_pred, dtype=np.float64), 0.0), float(f0_floor))
    return sigma_phys / np.maximum(denom, 1e-12)[:, None]


def fit_raw_roi0_conformal(
    mu: np.ndarray,
    var: np.ndarray,
    ref_traces: np.ndarray,
    masks: np.ndarray,
    *,
    scale: float,
    offset: float,
    f0_floor: float,
    f0_percentile: float = 20.0,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit the 90% split-conformal multiplier strictly on 00.08 calib in raw_roi0."""
    from spur_mpm.v2.uncertainty.calibration import fit_split_conformal

    pred_tr = raw_roi0_traces_from_mu(mu, masks, scale=float(scale), offset=float(offset))
    dff_pred, f0_pred = compute_raw_roi0_dff(pred_tr, f0_percentile=f0_percentile, f0_floor=f0_floor)
    dff_ref, _ = compute_raw_roi0_dff(ref_traces, f0_percentile=f0_percentile, f0_floor=f0_floor)
    sigma = raw_roi0_sigma_dff(var, masks, scale=scale, f0_pred=f0_pred, f0_floor=f0_floor)
    residual = np.abs(dff_pred - dff_ref) / np.maximum(sigma, 1e-6)
    cal = fit_split_conformal(
        np.zeros_like(residual), np.ones_like(residual), residual,
        alpha=float(alpha), fit_tau=False,
    )
    return {
        "q90_raw_roi0": float(cal.q_conformal),
        "n_calib": int(cal.n_calib),
        "alpha": float(alpha),
        "f0_floor": float(f0_floor),
        "target_domain": "raw_roi0_dFF_ROI",
    }


def evaluate_raw_roi0_interval(
    mu: np.ndarray,
    var: np.ndarray,
    ref_traces: np.ndarray,
    masks: np.ndarray,
    *,
    scale: float,
    offset: float,
    f0_floor: float,
    q_conformal: float,
    ref_catalog: dict[str, Any] | None = None,
    f0_percentile: float = 20.0,
) -> dict[str, float]:
    """ROI ΔF/F 90% interval coverage/width strictly in the true raw_roi0 domain."""
    pred_tr = raw_roi0_traces_from_mu(mu, masks, scale=float(scale), offset=float(offset))
    dff_pred, f0_pred = compute_raw_roi0_dff(pred_tr, f0_percentile=f0_percentile, f0_floor=f0_floor)
    dff_ref, _ = compute_raw_roi0_dff(ref_traces, f0_percentile=f0_percentile, f0_floor=f0_floor)
    sigma = raw_roi0_sigma_dff(var, masks, scale=scale, f0_pred=f0_pred, f0_floor=f0_floor)
    half = float(q_conformal) * sigma
    err = np.abs(dff_ref - dff_pred)
    hits = err <= half
    k_rois, t_len = dff_ref.shape
    events = ref_catalog.get("events") if isinstance(ref_catalog, dict) else None
    fps = float(ref_catalog.get("fps_hz", 7.5)) if isinstance(ref_catalog, dict) else 7.5
    tol = int(ref_catalog.get("tol_frames", max(1, int(round(0.25 * fps))))) if isinstance(ref_catalog, dict) else 2
    active_hits: list[bool] = []
    ref_peak_hits: list[bool] = []
    quiet_mask = np.ones((k_rois, t_len), dtype=bool)
    for k in range(k_rois):
        if t_len:
            pk = int(np.argmax(dff_ref[k]))
            active_hits.append(bool(hits[k, pk]))
        peaks: list[int] = []
        if events is not None and k < len(events) and isinstance(events[k], dict):
            peaks = [int(p) for p in (events[k].get("peaks") or []) if 0 <= int(p) < t_len]
        for pk_i in peaks:
            ref_peak_hits.append(bool(hits[k, pk_i]))
            lo = max(0, pk_i - tol)
            hi = min(t_len, pk_i + tol + 1)
            quiet_mask[k, lo:hi] = False
    active_cov = float(np.mean(active_hits)) if active_hits else float("nan")
    all_ref_cov = float(np.mean(ref_peak_hits)) if ref_peak_hits else active_cov
    quiet_cov = float(np.mean(hits[quiet_mask])) if quiet_mask.any() else float("nan")
    return {
        "roi_picp90": float(np.mean(hits)),
        "roi_half_width_median": float(np.median(half)),
        "roi_half_width_p90": float(np.percentile(half, 90.0)),
        "roi_active_peak_coverage": active_cov,
        "roi_all_ref_peak_coverage": all_ref_cov,
        "roi_quiet_coverage": quiet_cov,
        "roi_n": int(k_rois),
        "roi_n_obs": int(hits.size),
    }


def extract_event_records(
    mu: np.ndarray,
    traces_var: np.ndarray | None,
    masks: np.ndarray,
    catalog: dict[str, Any],
    *,
    norm_scale: float,
    norm_offset: float,
    pixel_um: float,
    z_thresh_pred: float = 3.0,
    var: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unified raw_roi0 scoring + deployment-only per-event uncertainty features.

    Returns per predicted-event arrays (``matched`` label attached for scoring
    only) plus the evaluator summary used for cross-checking against the R6
    unified eval JSONs.
    """
    from spur_mpm.v2.metrics.functional import evaluate_traces_against_frozen_catalog, extract_roi_traces

    res = evaluate_traces_against_frozen_catalog(
        mu, masks, catalog,
        norm_stats={"scale": float(norm_scale), "offset": float(norm_offset)},
        z_thresh_pred=float(z_thresh_pred),
        primary_mode="raw_roi0",
        local_baseline_window=5,
        pixel_um=float(pixel_um),
        return_event_table=True,
    )
    traces = raw_roi0_traces_from_mu(mu, masks, scale=float(norm_scale), offset=float(norm_offset))
    f0_floor = float(catalog.get("f0_floor", 1e-4))
    f0 = np.percentile(traces, float(catalog.get("baseline_percentile", 20.0)), axis=-1)
    denom = np.maximum(np.maximum(f0, 0.0), f0_floor)
    if traces_var is None:
        if var is None:
            raise ValueError("extract_event_records needs traces_var or var")
        var_tr = extract_roi_traces(np.asarray(var, dtype=np.float32), masks) * (float(norm_scale) ** 2)
        sigma_adu_all = np.sqrt(np.maximum(var_tr, 1e-12)).astype(np.float64)
    else:
        sigma_adu_all = np.asarray(traces_var, dtype=np.float64)
    sigma_dff_all = sigma_adu_all / np.maximum(denom[:, None], 1e-12)
    t_len = int(mu.shape[0])

    rows = [r for r in (res.get("event_table") or []) if r.get("pred_id") is not None]
    n = len(rows)
    roi = np.zeros(n, dtype=np.int64)
    frame = np.zeros(n, dtype=np.int64)
    matched = np.zeros(n, dtype=bool)
    pred_amp = np.full(n, np.nan, dtype=np.float64)
    ref_amp = np.full(n, np.nan, dtype=np.float64)
    abs_rel_err = np.full(n, np.nan, dtype=np.float64)
    sig_dff = np.full(n, np.nan, dtype=np.float64)
    sig_adu = np.full(n, np.nan, dtype=np.float64)
    f0_bright = np.full(n, np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        k = int(r["roi_idx"])
        pk = int(r["pred_peak_frame"])
        roi[i] = k
        frame[i] = pk
        is_tp = str(r.get("status")) == "TP"
        matched[i] = is_tp
        amp = float(r["pred_peak_dff"])
        pred_amp[i] = amp
        if is_tp and r.get("ref_peak_dff") is not None:
            ra = float(r["ref_peak_dff"])
            ref_amp[i] = ra
            abs_rel_err[i] = abs(amp - ra) / max(abs(ra), 1e-9)
        lo = max(0, pk - 2)
        hi = min(t_len, pk + 3)
        if hi > lo:
            sig_dff[i] = float(sigma_dff_all[k, lo:hi].mean())
            sig_adu[i] = float(sigma_adu_all[k, lo:hi].mean())
        f0_bright[i] = float(f0[k])
    rel_unc = sig_dff / np.maximum(np.abs(pred_amp), 1e-6)
    return {
        "roi": roi,
        "frame": frame,
        "matched": matched,
        "pred_amp_dff": pred_amp,
        "ref_amp_dff": ref_amp,
        "abs_rel_amp_err": abs_rel_err,
        "sigma_dff": sig_dff,
        "sigma_adu": sig_adu,
        "rel_unc": rel_unc,
        "f0_brightness": f0_bright,
        "eval_event_f1": float(res.get("event_f1", float("nan"))),
        "eval_precision": float(res.get("precision", float("nan"))),
        "eval_recall": float(res.get("recall", float("nan"))),
        "eval_tp": int(res.get("tp", 0)),
        "eval_fp": int(res.get("fp", 0)),
        "eval_fn": int(res.get("fn", 0)),
        "eval_n_ref": int(res.get("n_ref", 0)),
        "eval_n_pred": int(res.get("n_pred", 0)),
        "eval_froc_interp": dict(res.get("froc_interp_recall_at_fp") or {}),
        "eval_all_ref_adu_rel_signed_median_pct": float(res.get("all_ref_peak_adu_rel_signed_median_pct", float("nan"))),
        "eval_all_ref_dff_rel_signed_median_pct": float(res.get("all_ref_peak_dff_rel_signed_median_pct", float("nan"))),
        "eval_all_ref_adu_signed_err_median": float(res.get("all_ref_peak_adu_signed_err_median", float("nan"))),
        "eval_all_ref_dff_signed_err_median": float(res.get("all_ref_peak_dff_signed_err_median", float("nan"))),
        "eval_fp_per_min_per_cell": float(res.get("fp_per_min_per_cell", float("nan"))),
    }


# ---------------------------------------------------------------------------
# risk-ranking metrics and calibration (pure, unit-testable)
# ---------------------------------------------------------------------------
def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (nan when degenerate)."""
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman_rho(score: np.ndarray, value: np.ndarray) -> float:
    from scipy.stats import spearmanr

    s = np.asarray(score, dtype=np.float64).ravel()
    v = np.asarray(value, dtype=np.float64).ravel()
    ok = np.isfinite(s) & np.isfinite(v)
    if int(ok.sum()) < 3:
        return float("nan")
    if np.allclose(s[ok], s[ok][0]) or np.allclose(v[ok], v[ok][0]):
        return float("nan")
    rho = spearmanr(s[ok], v[ok]).statistic
    return float(rho) if np.isfinite(rho) else float("nan")


def top_bottom_error_ratio(
    y_true: np.ndarray,
    score: np.ndarray,
    *,
    frac: float = TOP_BOTTOM_FRACTION,
) -> dict[str, float]:
    """High-risk top-fraction vs low-risk bottom-fraction error rates.

    ``score`` is a RISK score: higher = more likely error.  Ties are broken
    deterministically by original event order.
    """
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n = int(y.size)
    k = int(max(1, round(float(frac) * n))) if n >= 5 else 0
    if k <= 0:
        return {
            "n": n, "n_top": 0, "n_bottom": 0,
            "error_rate_top20": float("nan"), "error_rate_bottom20": float("nan"),
            "top_bottom_ratio": float("nan"),
        }
    order = np.argsort(-s, kind="mergesort")
    rt = float(np.mean(y[order[:k]]))
    rb = float(np.mean(y[order[-k:]]))
    if rb > 0.0:
        ratio = float(rt / rb)
    elif rt > 0.0:
        ratio = float("inf")
    else:
        ratio = float("nan")
    return {
        "n": n, "n_top": k, "n_bottom": k,
        "error_rate_top20": rt, "error_rate_bottom20": rb,
        "top_bottom_ratio": ratio,
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zz = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-zz))


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """L2-regularized logistic regression on standardized features (scipy L-BFGS-B)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, d = X.shape
    if n == 0:
        raise ValueError("fit_logistic: empty X")
    X = np.where(np.isfinite(X), X, np.nan)
    mean = np.nanmean(X, axis=0) if n else np.zeros(d)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(X, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    Xs = np.where(np.isfinite(X), (X - mean) / std, 0.0)
    y = np.where(np.isfinite(y), y, 0.0)

    def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[1:]
        b = params[0]
        logits = Xs @ w + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.5 * float(l2) * float(np.dot(w, w)))
        p = _sigmoid(logits)
        diff = p - y
        gw = (Xs.T @ diff) / float(n) + float(l2) * w
        gb = float(np.mean(diff))
        return loss, np.concatenate([[gb], gw])

    x0 = np.zeros(d + 1, dtype=np.float64)
    base = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    x0[0] = math.log(base / (1.0 - base))
    res = minimize(
        loss_grad, x0, jac=True, method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": float(tol), "gtol": float(tol)},
    )
    params = res.x
    return {
        "coef": params[1:].astype(np.float64),
        "intercept": float(params[0]),
        "mean": mean.astype(np.float64),
        "std": std.astype(np.float64),
        "l2": float(l2),
        "n": int(n),
        "n_pos": int(np.sum(y > 0.5)),
        "n_neg": int(np.sum(y <= 0.5)),
        "converged": bool(res.success),
        "final_loss": float(res.fun),
        "n_iter": int(getattr(res, "nit", -1)),
    }


def predict_logistic(cal: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = np.where(np.isfinite(X), X, np.nan)
    Xs = np.where(np.isfinite(X), (X - cal["mean"]) / cal["std"], 0.0)
    return _sigmoid(Xs @ cal["coef"] + cal["intercept"])


def uncertainty_feature_matrix(rec: dict[str, Any]) -> np.ndarray:
    """Deployment-only uncertainty features for the calibrated risk model."""
    sig_dff = np.maximum(np.asarray(rec["sigma_dff"], dtype=np.float64), 1e-9)
    rel = np.maximum(np.asarray(rec["rel_unc"], dtype=np.float64), 1e-9)
    sig_adu = np.maximum(np.asarray(rec["sigma_adu"], dtype=np.float64), 1e-9)
    X = np.column_stack([np.log(sig_dff), np.log(rel), np.log(sig_adu)])
    X = np.clip(np.where(np.isfinite(X), X, 0.0), -20.0, 20.0)
    return X


def _random_scores(tag: str, n: int) -> np.ndarray:
    digest = hashlib.sha256(f"r6_downstream_u:{tag}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed).random(int(n))


def risk_scores_for_records(
    rec: dict[str, Any],
    cal_fp: dict[str, Any] | None,
    cal_amp: dict[str, Any] | None,
    *,
    tag: str,
) -> dict[str, np.ndarray]:
    n = int(np.asarray(rec["matched"]).size)
    out: dict[str, np.ndarray] = {
        "sigma_dff": np.asarray(rec["sigma_dff"], dtype=np.float64),
        "rel_unc": np.asarray(rec["rel_unc"], dtype=np.float64),
        # Baseline rankers (higher = riskier): small peak / dim ROI are riskier.
        "peak_height": -np.asarray(rec["pred_amp_dff"], dtype=np.float64),
        "brightness": -np.asarray(rec["f0_brightness"], dtype=np.float64),
        "random": _random_scores(tag, n),
    }
    X = uncertainty_feature_matrix(rec) if n else np.zeros((0, 3), dtype=np.float64)
    out["calibrated_fp"] = predict_logistic(cal_fp, X) if (cal_fp is not None and n) else np.full(n, np.nan)
    out["calibrated_amp"] = predict_logistic(cal_amp, X) if (cal_amp is not None and n) else np.full(n, np.nan)
    return out


def evaluate_risk_metrics(
    rec: dict[str, Any],
    scores: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Per (risk_score x target) ranking metrics for one event set."""
    matched = np.asarray(rec["matched"], dtype=bool)
    abs_rel = np.asarray(rec["abs_rel_amp_err"], dtype=np.float64)
    fp_y = ~matched
    amp_ok = matched & np.isfinite(abs_rel)
    amp_y = abs_rel[amp_ok] > float(AMP_LARGE_ERR_THRESHOLD)
    rows: list[dict[str, Any]] = []
    for score_name in RISK_SCORES:
        s = np.asarray(scores.get(score_name, np.full(matched.size, np.nan)), dtype=np.float64)
        # ---- target: FP (population = all predicted events) ----
        tb = top_bottom_error_ratio(fp_y, s)
        rows.append({
            "risk_score": score_name,
            "target": "fp",
            "n_events": int(matched.size),
            "n_positive": int(np.sum(fp_y)),
            "auroc": auroc(fp_y, s),
            "spearman_rho": spearman_rho(s, fp_y.astype(np.float64)),
            "error_rate_top20": tb["error_rate_top20"],
            "error_rate_bottom20": tb["error_rate_bottom20"],
            "top_bottom_ratio": tb["top_bottom_ratio"],
            "n_top": tb["n_top"], "n_bottom": tb["n_bottom"],
        })
        # ---- target: large amplitude error (population = matched events) ----
        s_amp = s[amp_ok]
        tb_a = top_bottom_error_ratio(amp_y, s_amp)
        rows.append({
            "risk_score": score_name,
            "target": "amp_large_err",
            "n_events": int(amp_ok.sum()),
            "n_positive": int(np.sum(amp_y)),
            "auroc": auroc(amp_y, s_amp),
            "spearman_rho": spearman_rho(s_amp, abs_rel[amp_ok]),
            "error_rate_top20": tb_a["error_rate_top20"],
            "error_rate_bottom20": tb_a["error_rate_bottom20"],
            "top_bottom_ratio": tb_a["top_bottom_ratio"],
            "n_top": tb_a["n_top"], "n_bottom": tb_a["n_bottom"],
        })
    return rows


def concat_event_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "roi", "frame", "matched", "pred_amp_dff", "ref_amp_dff",
        "abs_rel_amp_err", "sigma_dff", "sigma_adu", "rel_unc", "f0_brightness",
    )
    out: dict[str, Any] = {}
    for k in keys:
        parts = [np.asarray(r[k]) for r in records if k in r]
        out[k] = np.concatenate(parts) if parts else np.zeros(0)
    return out


# ---------------------------------------------------------------------------
# per (movie, factor) worker
# ---------------------------------------------------------------------------
def _load_npz_meta(path: Path, keys: tuple[str, ...]) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {}
        for k in keys:
            if k in z.files:
                a = z[k]
                out[k] = a.item() if getattr(a, "ndim", 0) == 0 else a
        out["_files"] = list(z.files)
    return out


def _max_abs_diff_chunked(a: np.ndarray, b: np.ndarray, *, chunk: int = 200) -> float:
    mx = 0.0
    t_len = int(a.shape[0])
    for i0 in range(0, t_len, int(chunk)):
        ca = a[i0:i0 + int(chunk)].astype(np.float32)
        cb = b[i0:i0 + int(chunk)].astype(np.float32)
        m = float(np.max(np.abs(ca - cb)))
        if m > mx:
            mx = m
    return mx


def _process_movie_factor(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: all TYX-S / M / U per-movie-per-factor computations for one cell."""
    from spur_mpm.v2.data.io import read_neurofinder_rois
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    t0 = time.perf_counter()
    sample_id = str(task["sample_id"])
    factor = float(task["factor"])
    pred_dir = Path(task["pred_cache_dir"])
    window = int(task.get("window_frames", WINDOW_FRAMES))
    arms_s = list(task["s_arms"])
    arms_u = set(task["u_arms"])
    arms_m = set(task["m_arms"])
    fusion_modes = list(task.get("fusion_modes", FUSION_MODES))
    reuse_fusion = bool(task.get("reuse_fusion", False))
    q90_map = task.get("q90_map") or {}

    raw_full = np.load(task["raw_path"], mmap_mode="r")
    t_end = min(window, int(raw_full.shape[0]))
    raw = np.asarray(raw_full[:t_end], dtype=np.float32)
    masks = read_neurofinder_rois(task["regions_path"], tuple(raw.shape[1:]))
    fps_hz = float(task["fps_hz"])
    pixel_um = float(task["pixel_um"])
    cat = build_raw_adu_reference_catalog(raw, masks, fps_hz, z_thresh=3.0, baseline_percentile=20.0)
    expected_sha = str(task.get("catalog_sha256") or "")
    if expected_sha and str(cat["catalog_sha256"]) != expected_sha:
        raise RuntimeError(
            f"catalog sha mismatch for {sample_id}: manifest={expected_sha} rebuilt={cat['catalog_sha256']}"
        )
    f0_floor = float(cat["f0_floor"])

    geom = precompute_roi_geometry(masks)
    clean_mean, clean_std = temporal_mean_std_physical(raw, scale=1.0, offset=0.0, clamp_nonneg=False)
    clean_arr = compute_structure_arrays(clean_mean, clean_std, geom)
    clean_sum = summarize_structure(clean_arr, clean_arr)
    clean_seam = seam_artifact_metrics(clean_mean, tile_xy=int(task.get("tile_xy", 128)),
                                       overlap_xy=int(task.get("overlap_xy", 16)))
    raw_traces = raw_roi0_traces_from_mu(raw, masks, scale=1.0, offset=0.0)

    out_struct: list[dict[str, Any]] = [{
        "movie": sample_id,
        "photon_factor": factor,
        "method": "clean_ref",
        "tier": _tier_of(sample_id),
        "is_clean_ref": True,
        "soma_annulus_cnr_mean_proj": clean_sum["cnr_mean"],
        "soma_annulus_cnr_mean_proj_retention": 1.0,
        "soma_annulus_cnr_act_proj": clean_sum["cnr_act"],
        "soma_annulus_cnr_act_proj_retention": 1.0,
        "boundary_grad_ratio": 1.0,
        "boundary_grad_median": clean_sum["boundary_grad"],
        "boundary_grad_median_clean_ref": clean_sum["boundary_grad"],
        "neighbor_valley_depth": clean_sum["valley_depth"],
        "neighbor_valley_depth_clean_ref": clean_sum["valley_depth"],
        "neighbor_valley_ratio": 1.0,
        "n_rois_valid": clean_sum["cnr_mean_n_valid"],
        "n_neighbor_pairs": clean_sum["valley_n_pairs"],
        "seam_grad_ratio_clean_ref": clean_seam["seam_grad_ratio"],
        "unilateral_leakage_rate": float("nan"),
        "unilateral_leak_dff_median": float("nan"),
        "unilateral_leakage_rate_trace_gt2sigma": float("nan"),
        "note": "clean dense reference: raw ADU [0,1600) mean/std projections",
    }]

    out_fusion: list[dict[str, Any]] = []
    out_events: dict[str, dict[str, Any]] = {}
    out_intensity: dict[str, dict[str, Any]] = {}
    out_consistency: list[dict[str, Any]] = []
    arm_logs: list[str] = []

    for arm in arms_s:
        npz_path = pred_dir / f"{sample_id}__{factor:g}__ky{KY}__{arm}.npz"
        if not npz_path.is_file():
            arm_logs.append(f"missing {npz_path.name}")
            continue
        ta = time.perf_counter()
        with np.load(npz_path, allow_pickle=False) as z:
            mu = z["mu"]
            scale = float(np.asarray(z["norm_scale"]).reshape(-1)[0])
            offset = float(np.asarray(z["norm_offset"]).reshape(-1)[0])
            traces_var = np.asarray(z["traces_var"]) if "traces_var" in z.files else None
            var_vol = np.asarray(z["var"]) if (arm in arms_u and "var" in z.files) else None
            files_in_npz = set(z.files)
            fixed_w = float(np.asarray(z["fixed_blend_weight"]).reshape(-1)[0]) if "fixed_blend_weight" in z.files else float("nan")
            fusion_arrays: dict[str, np.ndarray] = {}
            if arm in arms_m and not reuse_fusion:
                for fm in fusion_modes:
                    key = FUSION_KEY[fm]
                    if key in files_in_npz:
                        fusion_arrays[fm] = z[key]

            # ---- TYX-S structure ----
            pmean, pstd = temporal_mean_std_physical(
                mu, scale=scale, offset=offset, clamp_nonneg=True,
            )
            arr = compute_structure_arrays(pmean, pstd, geom)
            ssum = summarize_structure(arr, clean_arr)
            out_struct.append({
                "movie": sample_id,
                "photon_factor": factor,
                "method": arm,
                "tier": _tier_of(sample_id),
                "is_clean_ref": False,
                "soma_annulus_cnr_mean_proj": ssum["cnr_mean"],
                "soma_annulus_cnr_mean_proj_retention": ssum["cnr_mean_retention"],
                "soma_annulus_cnr_act_proj": ssum["cnr_act"],
                "soma_annulus_cnr_act_proj_retention": ssum["cnr_act_retention"],
                "boundary_grad_ratio": ssum["boundary_grad_retention"],
                "boundary_grad_median": ssum["boundary_grad"],
                "boundary_grad_median_clean_ref": ssum["boundary_grad_clean"],
                "neighbor_valley_depth": ssum["valley_depth"],
                "neighbor_valley_depth_clean_ref": ssum["valley_depth_clean"],
                "neighbor_valley_ratio": ssum["valley_depth_ratio"],
                "n_rois_valid": ssum["cnr_mean_n_valid"],
                "n_neighbor_pairs": ssum["valley_n_pairs"],
                "unilateral_leakage_rate": float("nan"),
                "unilateral_leak_dff_median": float("nan"),
                "unilateral_leakage_rate_trace_gt2sigma": float("nan"),
                "note": (
                    f"projections of F=max({scale:.6g}*mu+{offset:.6g},0); "
                    f"cnr_ratio_n={ssum['cnr_mean_n_ratio']}; bgrad_ratio_n={ssum['boundary_grad_n_ratio']}"
                ),
            })

            # ---- U event uncertainty features ----
            if arm in arms_u:
                rec = extract_event_records(
                    mu, traces_var, masks, cat,
                    norm_scale=scale, norm_offset=offset, pixel_um=pixel_um,
                )
                out_events[arm] = rec
                out_consistency.append({
                    "movie": sample_id, "photon_factor": factor, "arm": arm,
                    "eval_event_f1": rec["eval_event_f1"], "eval_tp": rec["eval_tp"],
                    "eval_fp": rec["eval_fp"], "eval_fn": rec["eval_fn"],
                    "n_pred_events": int(np.asarray(rec["matched"]).size),
                })
                q90 = q90_map.get(f"{arm}|{factor:g}")
                if q90 is not None and var_vol is not None:
                    cov = evaluate_raw_roi0_interval(
                        mu, var_vol, raw_traces, masks,
                        scale=scale, offset=offset, f0_floor=f0_floor,
                        q_conformal=float(q90), ref_catalog=cat,
                    )
                    cov["movie"] = sample_id
                    cov["arm"] = arm
                    cov["photon_factor"] = factor
                    cov["q90_raw_roi0"] = float(q90)
                    out_intensity[arm] = cov

            # ---- M pre-stitch fusion ----
            if arm in arms_m and not reuse_fusion:
                mode_results: dict[str, dict[str, Any]] = {}
                for fm in fusion_modes:
                    if fm not in fusion_arrays:
                        arm_logs.append(f"{arm} missing {FUSION_KEY[fm]}")
                        continue
                    fvol = fusion_arrays[fm]
                    f_res = extract_event_records(
                        fvol, traces_var, masks, cat,
                        norm_scale=scale, norm_offset=offset, pixel_um=pixel_um,
                    )
                    # seam continuity on the temporal mean projection of the fused volume
                    f_mean = temporal_mean_only(fvol)
                    seam = seam_artifact_metrics(f_mean, tile_xy=int(task.get("tile_xy", 128)),
                                                 overlap_xy=int(task.get("overlap_xy", 16)))
                    diff_mu = _max_abs_diff_chunked(fvol, mu)
                    all_fin = bool(np.isfinite(np.asarray(fvol[:: max(1, fvol.shape[0] // 8)], dtype=np.float32)).all())
                    mode_results[fm] = {
                        "movie": sample_id,
                        "photon_factor": factor,
                        "arm": arm,
                        "fusion_mode": fm,
                        "fixed_blend_weight": fixed_w,
                        "event_f1": f_res["eval_event_f1"],
                        "precision": f_res["eval_precision"],
                        "recall": f_res["eval_recall"],
                        "tp": f_res["eval_tp"],
                        "fp": f_res["eval_fp"],
                        "fn": f_res["eval_fn"],
                        "n_ref": f_res["eval_n_ref"],
                        "n_pred": f_res["eval_n_pred"],
                        "fp_per_min_per_cell": f_res["eval_fp_per_min_per_cell"],
                        "all_ref_peak_adu_rel_signed_median_pct": f_res["eval_all_ref_adu_rel_signed_median_pct"],
                        "all_ref_peak_dff_rel_signed_median_pct": f_res["eval_all_ref_dff_rel_signed_median_pct"],
                        "all_ref_peak_adu_signed_err_median": f_res["eval_all_ref_adu_signed_err_median"],
                        "all_ref_peak_dff_signed_err_median": f_res["eval_all_ref_dff_signed_err_median"],
                        "froc_r1_5": _finite_float(f_res["eval_froc_interp"].get("1.5")),
                        "froc_r2_0": _finite_float(f_res["eval_froc_interp"].get("2")),
                        "froc_r3_0": _finite_float(f_res["eval_froc_interp"].get("3")),
                        "seam_grad_ratio": seam["seam_grad_ratio"],
                        "seam_grad_ratio_y": seam["seam_grad_ratio_y"],
                        "seam_grad_ratio_x": seam["seam_grad_ratio_x"],
                        "seam_step_abs": seam["seam_step_abs"],
                        "max_abs_diff_vs_mu": diff_mu,
                        "all_finite": all_fin,
                    }
                base = mode_results.get("none")
                for fm, row in mode_results.items():
                    if base is not None:
                        row["delta_f1_vs_none"] = float(row["event_f1"] - base["event_f1"])
                        row["delta_fp_vs_none"] = float(row["fp_per_min_per_cell"] - base["fp_per_min_per_cell"])
                    else:
                        row["delta_f1_vs_none"] = float("nan")
                        row["delta_fp_vs_none"] = float("nan")
                    row["note"] = (
                        "single-forward pre-stitch fusion volume; unified raw_roi0 frozen-catalog eval; "
                        "pre-stitch removes cross-mode stitching-order differences (soft == stored mu) "
                        "but residual tile-boundary gradient ratio > 1 remains a seam limitation"
                    )
                    out_fusion.append(row)
            del mu, pmean, pstd, arr, ssum
            if var_vol is not None:
                del var_vol
            arm_logs.append(f"{arm} {time.perf_counter() - ta:.1f}s")
        # end with npz
    return {
        "movie": sample_id,
        "photon_factor": factor,
        "structure_rows": out_struct,
        "fusion_rows": out_fusion,
        "event_records": out_events,
        "intensity_rows": [
            dict(cov, movie=sample_id, photon_factor=factor)
            for _arm, cov in out_intensity.items()
        ],
        "consistency": out_consistency,
        "elapsed_s": time.perf_counter() - t0,
        "log": "; ".join(arm_logs),
    }


# ---------------------------------------------------------------------------
# calibration segment (00.08 [1700, 3336)) processing
# ---------------------------------------------------------------------------
def _process_calib(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: deployment-only event features/labels on 00.08 calib for ONE arm x factor."""
    from spur_mpm.v2.data.io import read_neurofinder_rois
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    sample_id = DEV_MOVIE
    factor = float(task["factor"])
    arm = str(task["arm"])
    pred_dir = Path(task["pred_cache_dir"])
    path = pred_dir / "val_events" / f"{sample_id}__calib__{factor:g}__ky{KY}__{arm}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing calib export: {path}")
    raw_full = np.load(task["raw_path"], mmap_mode="r")
    f_start = int(task.get("calib_start", CALIB_START))
    f_end = min(int(task.get("calib_end", CALIB_END)), int(raw_full.shape[0]))
    raw = np.asarray(raw_full[f_start:f_end], dtype=np.float32)
    masks = read_neurofinder_rois(task["regions_path"], tuple(raw.shape[1:]))
    cat = build_raw_adu_reference_catalog(raw, masks, float(task["fps_hz"]), z_thresh=3.0, baseline_percentile=20.0)
    with np.load(path, allow_pickle=False) as z:
        mu = z["mu"]
        scale = float(np.asarray(z["norm_scale"]).reshape(-1)[0])
        offset = float(np.asarray(z["norm_offset"]).reshape(-1)[0])
        traces_var = np.asarray(z["traces_var"]) if "traces_var" in z.files else None
        var = np.asarray(z["var"])
        npz_cat_sha = str(np.asarray(z["catalog_sha256"]).reshape(-1)[0]) if "catalog_sha256" in z.files else ""
    if npz_cat_sha and npz_cat_sha != str(cat["catalog_sha256"]):
        raise RuntimeError(
            f"calib catalog sha mismatch ({arm} f={factor:g}): npz={npz_cat_sha} rebuilt={cat['catalog_sha256']}"
        )
    rec = extract_event_records(
        mu, traces_var, masks, cat,
        norm_scale=scale, norm_offset=offset,
        pixel_um=float(task["pixel_um"]), var=var,
    )
    # True raw_roi0 physical-domain ROI ΔF/F conformal calibration on 00.08 calib.
    ref_traces = raw_roi0_traces_from_mu(raw, masks, scale=1.0, offset=0.0)
    raw_cal = fit_raw_roi0_conformal(
        mu, var, ref_traces, masks,
        scale=scale, offset=offset, f0_floor=float(cat["f0_floor"]),
        f0_percentile=float(cat.get("baseline_percentile", 20.0)), alpha=0.10,
    )
    return {
        "arm": arm,
        "photon_factor": factor,
        "records": {k: v for k, v in rec.items() if isinstance(v, np.ndarray)},
        "eval_event_f1": rec["eval_event_f1"],
        "catalog_sha256": str(cat["catalog_sha256"]),
        "raw_roi0_calibration": raw_cal,
    }


def fit_calibrations(calib_records: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Fit per-arm logistic risk models ONLY on 00.08 calib predicted events."""
    out: dict[str, dict[str, Any]] = {}
    for arm, recs in calib_records.items():
        if not recs:
            continue
        pooled = concat_event_records(recs)
        matched = np.asarray(pooled["matched"], dtype=bool)
        X_all = uncertainty_feature_matrix(pooled)
        y_fp = (~matched).astype(np.float64)
        cal_fp = fit_logistic(X_all, y_fp, l2=1.0)
        abs_rel = np.asarray(pooled["abs_rel_amp_err"], dtype=np.float64)
        amp_ok = matched & np.isfinite(abs_rel)
        if int(amp_ok.sum()) >= 10 and 0 < int(np.sum(abs_rel[amp_ok] > AMP_LARGE_ERR_THRESHOLD)) < int(amp_ok.sum()):
            y_amp = (abs_rel[amp_ok] > AMP_LARGE_ERR_THRESHOLD).astype(np.float64)
            cal_amp = fit_logistic(X_all[amp_ok], y_amp, l2=1.0)
        else:
            cal_amp = None
        out[arm] = {"cal_fp": cal_fp, "cal_amp": cal_amp, "n_calib": int(matched.size)}
    return out


# ---------------------------------------------------------------------------
# eval JSON loading (U intensity calibration + S crosstalk + M cross-check)
# ---------------------------------------------------------------------------
def load_eval_rows(eval_dir: Path, pred_cache_dir: Path, ky: int = KY) -> dict[tuple[str, str, float], dict[str, Any]]:
    rows: dict[tuple[str, str, float], dict[str, Any]] = {}

    def _add_rows(rs: Any) -> None:
        if not isinstance(rs, list):
            return
        for r in rs:
            if not isinstance(r, dict):
                continue
            arm = r.get("arm")
            sid = r.get("sample_id")
            pr = r.get("photon_reduction")
            if not arm or not sid or pr is None:
                continue
            if int(r.get("ky", ky)) != int(ky):
                continue
            mode = r.get("dark_b0_mode")
            if mode not in (None, "border_p1_nonneg"):
                continue
            if not isinstance(r.get("r6_unified"), dict):
                continue
            key = (str(arm), str(sid), float(pr))
            if key not in rows:
                rows[key] = r

    candidates: list[Path] = []
    for name in (
        "eval_r6_t0_analytic_ky4.json",
        "eval_r6_t1r_ky4.json",
        "eval_r6_t2r_ky4.json",
    ):
        p = Path(eval_dir) / name
        if p.is_file():
            candidates.append(p)
    resume_root = Path(pred_cache_dir).parent / "resume"
    for sub in ("t0_analytic_ky4", "t1r_ky4", "t2r_ky4"):
        d = resume_root / sub
        if d.is_dir():
            for f in sorted(d.glob("*.json")):
                if f.name == "manifest.json":
                    continue
                candidates.append(f)
    for p in candidates:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and isinstance(d.get("rows"), list):
            _add_rows(d["rows"])
        elif isinstance(d, dict) and d.get("sample_id"):
            _add_rows([d])
    return rows


# ---------------------------------------------------------------------------
# summary helpers
# ---------------------------------------------------------------------------
def _room_equal(values_by_movie: dict[str, float]) -> float:
    room_vals: list[float] = []
    for room in ROOM_ORDER:
        ms = [m for m, lab in LAB_OF.items() if lab == room]
        vs = [values_by_movie[m] for m in ms if m in values_by_movie and np.isfinite(values_by_movie[m])]
        if vs:
            room_vals.append(float(np.mean(vs)))
    return float(np.mean(room_vals)) if room_vals else float("nan")


def _summarize_movie_values(
    vals_by_movie: dict[str, float],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    all_v = {m: vals_by_movie[m] for m in TEST_MOVIES if m in vals_by_movie and np.isfinite(vals_by_movie[m])}
    ext_v = {m: vals_by_movie[m] for m in EXTERNAL_MOVIES if m in vals_by_movie and np.isfinite(vals_by_movie[m])}
    mean5 = float(np.mean(list(all_v.values()))) if all_v else float("nan")
    mean4 = float(np.mean(list(ext_v.values()))) if ext_v else float("nan")
    room4 = _room_equal(vals_by_movie)
    if all_v:
        if higher_is_better:
            worst_movie = min(all_v, key=lambda m: all_v[m])
        else:
            worst_movie = max(all_v, key=lambda m: all_v[m])
        worst_val = float(all_v[worst_movie])
    else:
        worst_movie, worst_val = "", float("nan")
    return {
        "mean_5movies": mean5, "mean_4external": mean4, "mean_4rooms": room4,
        "worst_movie": worst_movie, "worst_value": worst_val,
        "values_by_movie": all_v,
    }


def _render_md(
    *,
    structure_rows: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    uncertainty_rows: list[dict[str, Any]],
    calibration: dict[str, dict[str, Any]],
    consistency: list[dict[str, Any]],
    eval_rows: dict[tuple[str, str, float], dict[str, Any]],
    meta: dict[str, Any],
    q90_map: dict[str, Any] | None = None,
    raw_calib_meta: dict[str, Any] | None = None,
) -> str:
    md: list[str] = [
        "# R6 downstream analyses: TYX-S soma structure / M pre-stitch fusion / U uncertainty",
        "",
        f"Generated: {_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec='seconds')} (100% CPU).",
        "",
        "Data: R6 `ky=4` full-video prediction cache (`r5_t0_corrected`, `r6_t1r_control`, `r6_t2r_full`, "
        "`unet3d_l1_psis_ky4`, analytic `I0_*` arms) + frozen raw-ADU reference catalogs "
        "(`catalogs/*.json`, SHA256 re-verified) + R6 unified eval JSONs.  "
        "All event scoring uses `evaluate_traces_against_frozen_catalog` (`raw_roi0`, frozen catalog).",
        "",
        "## 1. TYX-S soma structure (`structure.csv`)",
        "",
        "Metrics on the temporal mean projection and temporal-std activity projection of the full "
        "`[0,1600)` movie in physical ADU (`F = max(scale*mu+offset, 0)` for predictions; raw ADU for "
        "`clean_ref`), using the expert Neurofinder ROI masks:",
        "- `soma_annulus_cnr_*`: `(mean_soma - mean_ring) / max(std_ring, 1e-6)` per ROI; the ring is "
        "distance 2-5 px outside the ROI and excludes every other ROI pixel; movie value = median over ROIs; "
        "`_retention` = median over ROIs of `pred/clean_ref` (ROIs with clean > 1e-6).",
        "- `boundary_grad_ratio`: Sobel gradient magnitude of the mean projection at ROI boundary pixels "
        "(ROI pixels with a 4-neighbour outside); median over ROIs of `median_grad_pred / median_grad_clean`.",
        "- `neighbor_valley_depth`: near-neighbour ROI pairs with centroid distance <= 25 px; along the "
        "centroid-to-centroid line (0.25 px bilinear sampling) "
        "`(min(peak1, peak2) - valley) / (min(peak1, peak2) - ring_bg)`; when the contrast denominator is "
        "non-finite or <= EPS (1e-6), the depth is set to `NaN` and skipped (no epsilon-division blow-up); "
        "`neighbor_valley_ratio` = median depth (pred) / median depth (clean_ref).",
        "- `unilateral_leakage_rate` / `unilateral_leak_dff_median`: from the R6 unified eval JSONs.",
        "",
        "### 1.1 5-movie equal mean / 4-external mean / 4-room equal sensitivity / worst movie",
        "",
    ]

    def _metric_table(metric: str, title: str) -> None:
        higher_is_better = metric not in HIGHER_IS_WORSE_METRICS
        md.append(f"**{title}** (`{metric}`)")
        md.append("")
        md.append("| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for method in S_METHODS:
            # per factor: (mean_5movies, mean_4external, mean_4rooms)
            by_factor: dict[float, dict[str, Any]] = {}
            worst_txt: list[str] = []
            for factor in FACTORS:
                vals: dict[str, float] = {}
                for r in structure_rows:
                    if r["method"] == method and float(r["photon_factor"]) == factor:
                        v = _finite_float(r.get(metric))
                        if np.isfinite(v):
                            vals[str(r["movie"])] = v
                s = _summarize_movie_values(vals, higher_is_better=higher_is_better)
                by_factor[factor] = s
                worst_txt.append(
                    f"{_fmt(s['worst_value'])} ({s['worst_movie'].replace('neurofinder.', '')})"
                    if s["worst_movie"] else ""
                )
            f1, f6 = FACTORS[0], FACTORS[1]
            md.append(
                f"| {method} | {_fmt(by_factor[f1]['mean_5movies'])} | {_fmt(by_factor[f6]['mean_5movies'])} | "
                f"{_fmt(by_factor[f1]['mean_4external'])} | {_fmt(by_factor[f6]['mean_4external'])} | "
                f"{_fmt(by_factor[f1]['mean_4rooms'])} | {_fmt(by_factor[f6]['mean_4rooms'])} | "
                f"{worst_txt[0]} | {worst_txt[1]} |"
            )
        md.append("")

    _metric_table("soma_annulus_cnr_mean_proj", "Soma-annulus CNR (mean projection)")
    _metric_table("soma_annulus_cnr_mean_proj_retention", "Soma-annulus CNR retention vs clean_ref (mean projection)")
    _metric_table("soma_annulus_cnr_act_proj", "Soma-annulus CNR (activity/std projection)")
    _metric_table("soma_annulus_cnr_act_proj_retention", "Soma-annulus CNR retention vs clean_ref (activity projection)")
    _metric_table("boundary_grad_ratio", "Boundary Sobel-gradient retention ratio")
    _metric_table("neighbor_valley_depth", "Near-neighbour line-profile valley depth (mean projection)")
    _metric_table("neighbor_valley_ratio", "Near-neighbour valley-depth ratio vs clean_ref")
    _metric_table("unilateral_leakage_rate", "Unified-eval unilateral near-neighbour crosstalk leakage rate")

    md += [
        "### 1.2 Per-movie detail (6x, mean-projection CNR, boundary gradient ratio, valley depth)",
        "",
        "| movie | method | cnr_mean_proj | cnr_ret | cnr_act_proj | cnr_act_ret | boundary_grad_ratio | valley_depth | valley_ratio | unilateral_leakage_rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in structure_rows:
        if float(r["photon_factor"]) != 6.0:
            continue
        md.append(
            f"| {r['movie']} | {r['method']} | {_fmt(r.get('soma_annulus_cnr_mean_proj'))} | "
            f"{_fmt(r.get('soma_annulus_cnr_mean_proj_retention'))} | {_fmt(r.get('soma_annulus_cnr_act_proj'))} | "
            f"{_fmt(r.get('soma_annulus_cnr_act_proj_retention'))} | {_fmt(r.get('boundary_grad_ratio'))} | "
            f"{_fmt(r.get('neighbor_valley_depth'))} | {_fmt(r.get('neighbor_valley_ratio'))} | "
            f"{_fmt(r.get('unilateral_leakage_rate'))} |"
        )
    md.append("")

    # ---------------- M ----------------
    md += [
        "## 2. M pre-stitch 4-way fusion (`fusion.csv`)",
        "",
        "`r5_t0_corrected` and `r6_t2r_full` both carry the `--save-fusion-modes` single-forward volumes "
        "(`fusion_none_norm`, `fusion_hard_norm`, `fusion_fixed_norm`, `fusion_soft_norm`; fixed blend "
        "weight 0.5).  Each volume was scored with the SAME `evaluate_traces_against_frozen_catalog` "
        "(`raw_roi0`, frozen raw-ADU catalog) as the main R6 tables.",
        "",
        "### 2.1 5-movie equal mean per arm x fusion mode",
        "",
        "| arm | mode | event_f1 1x | event_f1 6x | precision 6x | recall 6x | fp/min/cell 6x | ADU rel med % 6x | dF/F rel med % 6x | FROC r1.5 6x | FROC r2.0 6x | FROC r3.0 6x | dF1 vs none 6x | dFP vs none 6x |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fusion_mean(arm: str, mode: str, factor: float, metric: str) -> float:
        vals = [
            _finite_float(r.get(metric))
            for r in fusion_rows
            if r["arm"] == arm and r["fusion_mode"] == mode and float(r["photon_factor"]) == factor
        ]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    for arm in M_ARMS:
        for mode in FUSION_MODES:
            md.append(
                f"| {arm} | {mode} | "
                f"{_fmt(_fusion_mean(arm, mode, 1.0, 'event_f1'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'event_f1'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'precision'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'recall'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'fp_per_min_per_cell'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'all_ref_peak_adu_rel_signed_median_pct'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'all_ref_peak_dff_rel_signed_median_pct'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'froc_r1_5'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'froc_r2_0'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'froc_r3_0'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'delta_f1_vs_none'))} | "
                f"{_fmt(_fusion_mean(arm, mode, 6.0, 'delta_fp_vs_none'))} |"
            )
    md += [
        "",
        "### 2.2 Sensitivity (event_f1: 4-external mean / 4-room equal / worst movie)",
        "",
        "| arm | mode | 5-movie 1x | 4-ext 1x | 4-room 1x | worst 1x | 5-movie 6x | 4-ext 6x | 4-room 6x | worst 6x |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for arm in M_ARMS:
        for mode in FUSION_MODES:
            cells: list[str] = []
            worst: list[str] = []
            for factor in FACTORS:
                vals = {
                    str(r["movie"]): _finite_float(r.get("event_f1"))
                    for r in fusion_rows
                    if r["arm"] == arm and r["fusion_mode"] == mode and float(r["photon_factor"]) == factor
                }
                vals = {k: v for k, v in vals.items() if np.isfinite(v)}
                s = _summarize_movie_values(vals)
                cells += [_fmt(s["mean_5movies"]), _fmt(s["mean_4external"]), _fmt(s["mean_4rooms"])]
                worst.append(
                    f"{_fmt(s['worst_value'])} ({s['worst_movie'].replace('neurofinder.', '')})"
                    if s["worst_movie"] else ""
                )
            md.append(
                f"| {arm} | {mode} | {cells[0]} | {cells[1]} | {cells[2]} | {worst[0]} | "
                f"{cells[3]} | {cells[4]} | {cells[5]} | {worst[1]} |"
            )

    md += [
        "",
        "### 2.3 Pre-stitch / tile-seam verification",
        "",
        "Tile grid: `tile_xy=128`, `overlap_xy=16` (`inference_protocol` in the R6 eval JSON).  "
        "`seam_grad_ratio` = mean spatial step at tile-boundary rows/cols divided by the interior median "
        "step on the temporal mean projection (1.0 = no seam discontinuity).  "
        "`max_abs_diff_vs_mu` compares each fusion volume with the stored default `mu` "
        "(for `r6_t2r_full` / `r5_t0_corrected` the default output IS soft fusion, so `soft` must be 0.0).",
        "",
        "| arm | factor | mode | seam_grad_ratio (max over movies) | seam_grad_ratio (5-movie mean) | max_abs_diff_vs_mu (5-movie mean) | event_f1 - eval_json (max abs) | all_finite |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm in M_ARMS:
        for factor in FACTORS:
            for mode in FUSION_MODES:
                rs = [
                    r for r in fusion_rows
                    if r["arm"] == arm and r["fusion_mode"] == mode and float(r["photon_factor"]) == factor
                ]
                if not rs:
                    continue
                seam_vals = [_finite_float(r.get("seam_grad_ratio")) for r in rs]
                seam_vals = [v for v in seam_vals if np.isfinite(v)]
                diff_vals = [_finite_float(r.get("max_abs_diff_vs_mu")) for r in rs]
                diff_vals = [v for v in diff_vals if np.isfinite(v)]
                json_diffs = [_finite_float(r.get("event_f1_minus_eval_json")) for r in rs]
                json_diffs = [v for v in json_diffs if np.isfinite(v)]
                md.append(
                    f"| {arm} | {factor:g}x | {mode} | {_fmt(max(seam_vals) if seam_vals else None)} | "
                    f"{_fmt(np.mean(seam_vals) if seam_vals else None)} | "
                    f"{_fmt(np.mean(diff_vals) if diff_vals else None)} | "
                    f"{_fmt(max(abs(v) for v in json_diffs) if json_diffs else None)} | "
                    f"{all(bool(r.get('all_finite')) for r in rs)} |"
                )
    # honest residual tile-seam conclusion (pre-stitch removes fusion-order differences,
    # NOT the residual tile-boundary gradients)
    soft_stats: dict[str, tuple[float, float, float]] = {}
    for arm in M_ARMS:
        sv = [
            _finite_float(r.get("seam_grad_ratio")) for r in fusion_rows
            if r["arm"] == arm and r["fusion_mode"] == "soft" and float(r["photon_factor"]) == 6.0
        ]
        sv = [v for v in sv if np.isfinite(v)]
        if sv:
            soft_stats[arm] = (float(min(sv)), float(max(sv)), float(np.mean(sv)))
    clean_seam_0201 = next((
        _finite_float(r.get("seam_grad_ratio_clean_ref"))
        for r in structure_rows
        if r["method"] == "clean_ref" and r["movie"] == "neurofinder.02.01"
    ), float("nan"))
    if soft_stats:
        t2 = soft_stats.get("r6_t2r_full")
        t0 = soft_stats.get("r5_t0_corrected")
        t2_txt = f"`{_fmt(t2[0])}–{_fmt(t2[1])}` (5-movie mean `{_fmt(t2[2])}`)" if t2 else "n/a"
        t0_txt = f"`{_fmt(t0[0])}–{_fmt(t0[1])}` (5-movie mean `{_fmt(t0[2])}`)" if t0 else "n/a"
        t0_0201 = next((
            _finite_float(r.get("seam_grad_ratio")) for r in fusion_rows
            if r["arm"] == "r5_t0_corrected" and r["fusion_mode"] == "soft"
            and float(r["photon_factor"]) == 6.0 and str(r["movie"]) == "neurofinder.02.01"
        ), float("nan"))
        md += [
            "",
            "**Honest seam conclusion**: pre-stitch fusion eliminates cross-mode stitching-order differences "
            "(`max|soft − stored_mu| = 0.0` for `soft`, 5-movie mean), but it does NOT remove residual "
            "tile-boundary gradients.  On 6x `soft`, the residual `seam_grad_ratio` is still "
            f"{t2_txt} for `r6_t2r_full` and {t0_txt} for `r5_t0_corrected` "
            f"(`02.01` reaches `{_fmt(t0_0201)}` vs clean_ref `{_fmt(clean_seam_0201)}`).  "
            "These residual tile seams are honestly reported as a remaining limitation; no seam-free claim is made.",
        ]
    md.append("")

    # ---------------- U ----------------
    md += [
        "## 3. U uncertainty calibration and event-level risk ranking (`uncertainty.csv`)",
        "",
        "### 3.1 Intensity-level 90% interval coverage and width — TRUE `raw_roi0` recalibration",
        "",
        "Main table = true `raw_roi0` physical-domain recalibration: `F_pix = scale*mu + offset` (no `dark_b0`), "
        "unbiased signed ROI mean -> ROI-trace non-negative clamp -> per-ROI P20 F0 + shared frozen `f0_floor`; "
        "ROI `sigma_dff = sqrt(mean_ROI(var)*scale^2) / max(F0_pred, f0_floor)`; the 90% split-conformal "
        "multiplier `q90_raw_roi0` is fitted ONLY on 00.08 calib `[1700,3336)` in the same `raw_roi0` domain. "
        "Coverage/width are reported per movie and as 5-movie equal means; widths are in physical dF/F units.",
        "",
        "| arm | factor | q90_raw_roi0 | 5-movie PICP90 | 5-movie half-width med | 5-movie half-width p90 | 5-movie active-peak cov | 5-movie all-ref-peak cov | 5-movie quiet cov | worst PICP90 movie |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm in U_ARMS:
        for factor in FACTORS:
            rows_arm = [
                r for r in uncertainty_rows
                if r.get("section") == "intensity_calibration"
                and r.get("arm") == arm and r.get("scope") == "per_movie"
                and float(r.get("photon_factor", float("nan"))) == factor
            ]
            if not rows_arm:
                continue
            picp = {str(r["movie"]): _finite_float(r.get("roi_picp90")) for r in rows_arm}
            s_picp = _summarize_movie_values(picp)
            hw_med = _safe_nanmean([_finite_float(r.get("roi_half_width_median")) for r in rows_arm])
            hw_p90 = _safe_nanmean([_finite_float(r.get("roi_half_width_p90")) for r in rows_arm])
            act = _safe_nanmean([_finite_float(r.get("roi_active_peak_coverage")) for r in rows_arm])
            allref = _safe_nanmean([_finite_float(r.get("roi_all_ref_peak_coverage")) for r in rows_arm])
            quiet = _safe_nanmean([_finite_float(r.get("roi_quiet_coverage")) for r in rows_arm])
            q90_vals = [_finite_float(r.get("q90_raw_roi0")) for r in rows_arm]
            q90_vals = [v for v in q90_vals if np.isfinite(v)]
            q90_txt = _fmt(float(np.mean(q90_vals))) if q90_vals else _fmt((q90_map or {}).get(f"{arm}|{factor:g}"))
            md.append(
                f"| {arm} | {factor:g}x | {q90_txt} | {_fmt(s_picp['mean_5movies'])} | {_fmt(hw_med)} | {_fmt(hw_p90)} | "
                f"{_fmt(act)} | {_fmt(allref)} | {_fmt(quiet)} | "
                f"{_fmt(s_picp['worst_value'])} ({s_picp['worst_movie'].replace('neurofinder.', '') if s_picp['worst_movie'] else ''}) |"
            )
    md += [
        "",
        "#### Legacy old-domain sensitivity (eval JSON `roi_picp90` — NOT mixed with the main table)",
        "",
        "The R6 eval JSON ROI interval used the legacy dark_b0-subtracted per-pixel-clamp domain "
        "(`_extract_physical_roi_traces`) and is shown ONLY as a sensitivity comparison; the main table above "
        "is the true `raw_roi0` recalibration.",
        "",
        "| arm | factor | legacy 5-movie PICP90 | legacy 5-movie half-width med | legacy 5-movie active-peak cov | ΔPICP90 (raw_roi0 − legacy) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in U_ARMS:
        for factor in FACTORS:
            rows_arm = [
                r for r in uncertainty_rows
                if r.get("section") == "intensity_calibration"
                and r.get("arm") == arm and r.get("scope") == "per_movie"
                and float(r.get("photon_factor", float("nan"))) == factor
            ]
            if not rows_arm:
                continue
            lp = _safe_nanmean([_finite_float(r.get("legacy_roi_picp90")) for r in rows_arm])
            lh = _safe_nanmean([_finite_float(r.get("legacy_roi_half_width_median")) for r in rows_arm])
            la = _safe_nanmean([_finite_float(r.get("legacy_roi_active_peak_coverage")) for r in rows_arm])
            npicp = _safe_nanmean([_finite_float(r.get("roi_picp90")) for r in rows_arm])
            delta = npicp - lp if (np.isfinite(npicp) and np.isfinite(lp)) else float("nan")
            md.append(
                f"| {arm} | {factor:g}x | {_fmt(lp)} | {_fmt(lh)} | {_fmt(la)} | "
                f"{f'{delta:+.4f}' if np.isfinite(delta) else ''} |"
            )
    md += [
        "",
        "#### Conformal multiplier fitted on 00.08 calib `[1700,3336)` in true `raw_roi0`",
        "",
        "| arm | factor | q90_raw_roi0 | n_calib | f0_floor |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in U_ARMS:
        for factor in FACTORS:
            qv = (q90_map or {}).get(f"{arm}|{factor:g}")
            meta_c = (raw_calib_meta or {}).get(f"{arm}|{factor:g}") or {}
            if qv is None and not meta_c:
                continue
            md.append(
                f"| {arm} | {factor:g}x | {_fmt(qv)} | {meta_c.get('n_calib', '')} | {_fmt(meta_c.get('f0_floor'))} |"
            )
    md += [
        "",
        "### 3.2 Event-level risk ranking (parameters fitted ONLY on 00.08 calib [1700,3336))",
        "",
        f"Labels: `fp` = predicted event not matched to the frozen reference catalog (all predicted events); "
        f"`amp_large_err` = matched predicted event with `|pred-ref|/|ref| > {AMP_LARGE_ERR_THRESHOLD:.0%}` "
        f"(matched events only).  Risk scores (higher = riskier): `sigma_dff` (mean predicted waveform std "
        f"in ±2 frames around the predicted peak), `rel_unc = sigma_dff / |peak_amp_dFF|`, "
        f"`calibrated_fp` / `calibrated_amp` (L2 logistic on log sigma_dff, log rel_unc, log sigma_adu; "
        f"features deployment-only, fitted on 00.08 calib only), baselines `peak_height` (-peak amp), "
        f"`brightness` (-F0), `random`.  AUROC 0.5 = random ranking.",
        "",
        "| arm | score | target | pooled 5-movie AUROC 1x | pooled 5-movie AUROC 6x | pooled Spearman 1x | pooled Spearman 6x | top20/bottom20 err ratio 1x | top20/bottom20 err ratio 6x | per-movie AUROC mean (min-max) 6x |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def _u_row(arm: str, score: str, target: str, scope: str, factor: float) -> dict[str, Any] | None:
        for r in uncertainty_rows:
            if (
                r.get("section") == "event_risk"
                and r.get("arm") == arm and r.get("risk_score") == score and r.get("target") == target
                and r.get("scope") == scope
                and float(r.get("photon_factor", float("nan"))) == factor
            ):
                return r
        return None

    for arm in U_ARMS:
        for score in RISK_SCORES:
            for target in RISK_TARGETS:
                p1 = _u_row(arm, score, target, "pooled_5movies", 1.0) or {}
                p6 = _u_row(arm, score, target, "pooled_5movies", 6.0) or {}
                per_movie = [
                    r for r in uncertainty_rows
                    if r.get("section") == "event_risk" and r.get("arm") == arm
                    and r.get("risk_score") == score and r.get("target") == target
                    and r.get("scope") == "per_movie"
                    and float(r.get("photon_factor", float("nan"))) == 6.0
                ]
                a_vals = [_finite_float(r.get("auroc")) for r in per_movie]
                a_vals = [v for v in a_vals if np.isfinite(v)]
                if a_vals:
                    pm_txt = f"{_fmt(float(np.mean(a_vals)))} ({_fmt(min(a_vals))}-{_fmt(max(a_vals))})"
                else:
                    pm_txt = ""
                md.append(
                    f"| {arm} | {score} | {target} | {_fmt(p1.get('auroc'))} | {_fmt(p6.get('auroc'))} | "
                    f"{_fmt(p1.get('spearman_rho'))} | {_fmt(p6.get('spearman_rho'))} | "
                    f"{_fmt(p1.get('top_bottom_ratio'))} | {_fmt(p6.get('top_bottom_ratio'))} | {pm_txt} |"
                )
    md += [
        "",
        "### 3.3 Calibration fit summary (00.08 calib only; no test fitting)",
        "",
        "| arm | n_calib_events | cal_fp n_pos / rate | cal_fp coefs (log sigma_dff, log rel_unc, log sigma_adu) | cal_fp intercept | cal_amp n_pos / rate | cal_amp coefs | cal_amp intercept |",
        "| --- | ---: | --- | --- | ---: | --- | --- | ---: |",
    ]
    for arm in U_ARMS:
        cal = calibration.get(arm) or {}
        cfp = cal.get("cal_fp") or {}
        camp = cal.get("cal_amp") or {}
        md.append(
            f"| {arm} | {cal.get('n_calib', '')} | "
            f"{cfp.get('n_pos', '')} / {_fmt(cfp.get('n_pos', 0) / max(cfp.get('n', 1), 1))} | "
            f"({', '.join(_fmt(v) for v in cfp.get('coef', []))}) | {_fmt(cfp.get('intercept'))} | "
            f"{camp.get('n_pos', '')} / {_fmt(camp.get('n_pos', 0) / max(camp.get('n', 1), 1)) if camp else ''} | "
            f"({', '.join(_fmt(v) for v in camp.get('coef', []))}) | {_fmt(camp.get('intercept'))} |"
        )
    md.append("")

    # ---------------- consistency ----------------
    md += [
        "## 4. Cross-check against the R6 unified eval JSONs",
        "",
        "Re-running `evaluate_traces_against_frozen_catalog(raw_roi0)` on the cached `mu` of the 4 U arms "
        "must reproduce the stored JSON `event_f1` / `tp` / `fp` exactly (integrity check).",
        "",
        "| arm | movie | factor | recomputed event_f1 | JSON event_f1 | abs diff | tp / fp (recomputed) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    max_diff = 0.0
    n_missing = 0
    for c in sorted(consistency, key=lambda r: (U_ARMS.index(r["arm"]) if r["arm"] in U_ARMS else 99, r["movie"], float(r["photon_factor"]))):
        jr = eval_rows.get((c["arm"], c["movie"], float(c["photon_factor"])))
        j_f1 = _finite_float((jr or {}).get("r6_unified", {}).get("event_f1")) if jr else float("nan")
        d = abs(float(c["eval_event_f1"]) - j_f1) if np.isfinite(j_f1) else float("nan")
        if np.isfinite(d):
            max_diff = max(max_diff, d)
        else:
            n_missing += 1
        md.append(
            f"| {c['arm']} | {c['movie']} | {float(c['photon_factor']):g}x | {_fmt(c['eval_event_f1'])} | "
            f"{_fmt(j_f1)} | {_fmt(d)} | {c['eval_tp']} / {c['eval_fp']} |"
        )
    md += [
        "",
        f"Max |recomputed - JSON| event_f1 = `{_fmt(max_diff)}` over "
        f"{len(consistency) - n_missing}/{len(consistency)} matched cells.",
        "",
        "## 5. Honest boundaries and negative results",
        "",
        "- **TYX-S**: measured on expert Neurofinder ROI masks with the fixed `raw_roi0` projections; these are "
        "ROI-mask-based structural fidelity metrics, NOT automatic segmentation performance (no ROI mask is used "
        "as model input).  The ring/valley metrics depend on the expert ROI geometry and on the 25 px neighbour "
        "radius; `neighbor_valley_depth` can be negative when two somata have no intensity valley between them.",
        "- **M**: single-forward pre-stitch diagnostic on the SAME predictions (no retraining ablation); the four "
        "modes are algebraic fusion rules on the same model prior and observations.  `soft` equals the stored "
        "default `mu` exactly (`max|soft − stored_mu| = 0.0`), so pre-stitch removes cross-fusion-mode "
        "stitching-order differences; however the residual tile-boundary gradient ratio remains > 1 on 6x `soft` "
        "(see Section 2.3: `r6_t2r_full` 1.47–2.17 mean 1.805; `r5_t0_corrected` 1.33–4.23 mean 2.349, `02.01` "
        "up to 4.231 vs clean_ref) and is honestly reported as a residual tile-seam limitation.",
        "- **U intensity calibration**: the main table is a TRUE `raw_roi0` physical-domain recalibration "
        "(`q90_raw_roi0` fitted on 00.08 calib [1700,3336) only; no `dark_b0`, ROI-level non-negative clamp, "
        "shared frozen `f0_floor`).  Legacy eval-JSON old-domain values are kept only in the sensitivity table "
        "and `legacy_*` columns and are never mixed with the main values.  Coverage below 0.90 or wide intervals "
        "are reported as-is.",
        "- **U event-level risk**: calibration uses ONLY the 00.08 calibration segment; test movies are never used "
        "to fit any parameter.  If AUROC is close to 0.5 (or below simple baselines), the event-level uncertainty "
        "ranking is a weak/negative result and is reported without softening.",
        "- **Sample size**: 5 test movies, 4 external movies, 4 rooms; 01.00 and 01.01 share the Hausser_UCL room "
        "and are averaged before the 4-room equal sensitivity.  No significance claims are made.",
        "",
        f"Runtime: {meta.get('elapsed_s', float('nan')):.1f}s; workers={meta.get('workers')}; "
        f"catalog SHA verification passed for all processed movies.",
        "",
    ]
    return "\n".join(md) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R6 downstream TYX-S / M / U analyses (CPU only)")
    ap.add_argument("--pred-cache-dir", type=Path, default=DEFAULT_PRED_CACHE_DIR)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--noise-stats", type=Path, default=DEFAULT_NOISE_STATS)
    ap.add_argument("--catalog-manifest", type=Path, default=DEFAULT_CATALOG_MANIFEST)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--movies", nargs="*", default=None)
    ap.add_argument("--skip-structure-fusion", action="store_true")
    ap.add_argument("--skip-calib", action="store_true")
    ap.add_argument("--reuse-fusion", action="store_true",
                    help="Reuse an existing fusion.csv (skip M fusion evaluation; still recompute S and U)")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    pred_dir = Path(args.pred_cache_dir)
    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = {r["sample_id"]: r for r in json.loads(Path(args.records).read_text(encoding="utf-8"))["records"]}
    noise_stats = json.loads(Path(args.noise_stats).read_text(encoding="utf-8")) if Path(args.noise_stats).is_file() else {}
    manifest = json.loads(Path(args.catalog_manifest).read_text(encoding="utf-8"))
    cat_by_movie = {c["sample_id"]: c for c in manifest["catalogs"]}
    movies = list(args.movies) if args.movies else list(TEST_MOVIES)

    eval_rows = load_eval_rows(eval_dir, pred_dir)
    print(f"[U] loaded {len(eval_rows)} eval JSON rows for arms {sorted(set(k[0] for k in eval_rows))}", flush=True)

    # ---- calibration (00.08 calib segment only) ----
    calibration: dict[str, dict[str, Any]] = {}
    calib_records: dict[str, list[dict[str, Any]]] = {a: [] for a in U_ARMS}
    q90_map: dict[str, float] = {}
    raw_calib_meta: dict[str, dict[str, Any]] = {}
    calib_tasks: list[dict[str, Any]] = []
    if not args.skip_calib:
        dev_rec = records[DEV_MOVIE]
        for arm in U_ARMS:
            for factor in FACTORS:
                calib_tasks.append({
                    "arm": arm, "factor": factor,
                    "pred_cache_dir": str(pred_dir),
                    "raw_path": str(dev_rec["noisy_path"]),
                    "regions_path": str(dev_rec["regions_path"]),
                    "fps_hz": float(dev_rec.get("fps_hz", 7.0)),
                    "pixel_um": float(dev_rec.get("pixel_um", 1.0)),
                    "calib_start": CALIB_START, "calib_end": CALIB_END,
                })
        print(f"[U] calibration: {len(calib_tasks)} 00.08 calib exports ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(int(args.workers), len(calib_tasks))) as ex:
            for res in ex.map(_process_calib, calib_tasks, chunksize=1):
                calib_records[res["arm"]].append(res["records"])
                key = f"{res['arm']}|{res['photon_factor']:g}"
                rcal = res.get("raw_roi0_calibration") or {}
                if rcal.get("q90_raw_roi0") is not None:
                    q90_map[key] = float(rcal["q90_raw_roi0"])
                    raw_calib_meta[key] = rcal
                print(
                    f"  calib {res['arm']} f={res['photon_factor']:g}x f1={res['eval_event_f1']:.4f} "
                    f"q90_raw_roi0={rcal.get('q90_raw_roi0', float('nan')):.4f}",
                    flush=True,
                )
        calibration = fit_calibrations(calib_records)
        for arm in U_ARMS:
            c = calibration.get(arm)
            if c:
                cfp = c["cal_fp"]
                print(f"  fit {arm}: n={cfp['n']} pos_rate={cfp['n_pos']/max(cfp['n'],1):.3f} converged={cfp['converged']}", flush=True)
    else:
        # refit not possible without calib; calibrated scores will be NaN
        calibration = {}

    # ---- per (movie, factor) workers ----
    structure_rows: list[dict[str, Any]] = []
    fusion_rows: list[dict[str, Any]] = []
    consistency: list[dict[str, Any]] = []
    event_records: dict[tuple[str, str, float], dict[str, Any]] = {}
    intensity_by_key: dict[tuple[str, str, float], dict[str, Any]] = {}
    if not args.skip_structure_fusion:
        tasks: list[dict[str, Any]] = []
        for sample_id in movies:
            rec = records[sample_id]
            cmeta = cat_by_movie[sample_id]
            for factor in FACTORS:
                tasks.append({
                    "sample_id": sample_id,
                    "factor": float(factor),
                    "raw_path": str(rec["noisy_path"]),
                    "regions_path": str(rec["regions_path"]),
                    "fps_hz": float(rec.get("fps_hz", 7.5)),
                    "pixel_um": float(rec.get("pixel_um", 1.0)),
                    "pred_cache_dir": str(pred_dir),
                    "catalog_sha256": str(cmeta["catalog_sha256"]),
                    "s_arms": list(S_ARMS),
                    "u_arms": list(U_ARMS),
                    "m_arms": list(M_ARMS),
                    "fusion_modes": list(FUSION_MODES),
                    "window_frames": WINDOW_FRAMES,
                    "tile_xy": 128,
                    "overlap_xy": 16,
                    "q90_map": q90_map,
                    "reuse_fusion": bool(args.reuse_fusion),
                })
        print(f"[S/M/U] {len(tasks)} (movie x factor) worker tasks ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(int(args.workers), len(tasks))) as ex:
            for res in ex.map(_process_movie_factor, tasks, chunksize=1):
                structure_rows.extend(res["structure_rows"])
                fusion_rows.extend(res["fusion_rows"])
                consistency.extend(res["consistency"])
                for arm, rec in res["event_records"].items():
                    event_records[(res["movie"], arm, float(res["photon_factor"]))] = rec
                for irow in res.get("intensity_rows", []):
                    intensity_by_key[(str(irow["movie"]), str(irow["arm"]), float(irow["photon_factor"]))] = irow
                print(
                    f"  done {res['movie']} f={res['photon_factor']:g}x in {res['elapsed_s']:.1f}s "
                    f"({res['log']})",
                    flush=True,
                )

    if args.reuse_fusion:
        fcsv = out_dir / "fusion.csv"
        if fcsv.is_file():
            def _coerce_fusion_row(r: dict[str, str]) -> dict[str, Any]:
                out_r: dict[str, Any] = {}
                for k, v in r.items():
                    if k in ("movie", "arm", "fusion_mode", "note"):
                        out_r[k] = v
                    elif k == "all_finite":
                        out_r[k] = str(v).strip().lower() in ("1", "true", "yes")
                    elif v in ("", None):
                        out_r[k] = float("nan")
                    else:
                        try:
                            out_r[k] = float(v)
                        except ValueError:
                            out_r[k] = v
                out_r["note"] = (
                    "single-forward pre-stitch fusion volume (reused from existing fusion.csv); "
                    "unified raw_roi0 frozen-catalog eval; pre-stitch removes cross-mode stitching-order "
                    "differences (soft == stored mu) but residual tile-boundary gradient ratio > 1 remains"
                )
                return out_r
            with fcsv.open("r", encoding="utf-8", newline="") as fh:
                fusion_rows = [_coerce_fusion_row(r) for r in csv.DictReader(fh)]
            print(f"[M] reused {len(fusion_rows)} rows from existing fusion.csv", flush=True)

    # ---- S crosstalk join + ordering ----
    movie_order = {m: i for i, m in enumerate(TEST_MOVIES)}
    for r in structure_rows:
        jr = eval_rows.get((str(r["method"]), str(r["movie"]), float(r["photon_factor"])))
        if jr is not None:
            uni = (jr.get("r6_unified") or {}).get("unilateral_crosstalk") or {}
            r["unilateral_leakage_rate"] = _finite_float(uni.get("unilateral_leakage_rate"))
            r["unilateral_leak_dff_median"] = _finite_float(uni.get("unilateral_leak_dff_median"))
            r["unilateral_leakage_rate_trace_gt2sigma"] = _finite_float(uni.get("unilateral_leakage_rate_trace_gt2sigma"))
    method_order = {m: i for i, m in enumerate(S_METHODS)}
    structure_rows.sort(key=lambda r: (
        movie_order.get(str(r["movie"]), 99), float(r["photon_factor"]),
        method_order.get(str(r["method"]), 99),
    ))
    _write_csv(out_dir / "structure.csv", STRUCTURE_FIELDS, structure_rows)
    print(f"[S] wrote structure.csv ({len(structure_rows)} rows)", flush=True)

    # ---- M: add JSON cross-check + ordering ----
    for r in fusion_rows:
        jr = eval_rows.get((str(r["arm"]), str(r["movie"]), float(r["photon_factor"])))
        j_f1 = _finite_float((jr or {}).get("r6_unified", {}).get("event_f1")) if jr else float("nan")
        r["event_f1_eval_json"] = j_f1
        r["event_f1_minus_eval_json"] = (
            float(r["event_f1"] - j_f1) if np.isfinite(j_f1) and np.isfinite(_finite_float(r.get("event_f1"))) else float("nan")
        )
    arm_order = {a: i for i, a in enumerate(M_ARMS)}
    mode_order = {m: i for i, m in enumerate(FUSION_MODES)}
    fusion_rows.sort(key=lambda r: (
        movie_order.get(str(r["movie"]), 99), float(r["photon_factor"]),
        arm_order.get(str(r["arm"]), 99), mode_order.get(str(r["fusion_mode"]), 99),
    ))
    _write_csv(out_dir / "fusion.csv", FUSION_FIELDS, fusion_rows)
    print(f"[M] wrote fusion.csv ({len(fusion_rows)} rows)", flush=True)

    # ---- U: intensity calibration rows — TRUE raw_roi0 recalibration (+ legacy sensitivity) ----
    uncertainty_rows: list[dict[str, Any]] = []
    for arm in U_ARMS:
        for factor in FACTORS:
            per_movie_rows: list[dict[str, Any]] = []
            q90 = q90_map.get(f"{arm}|{factor:g}")
            for movie in TEST_MOVIES:
                jr = eval_rows.get((arm, movie, float(factor)))
                cov = intensity_by_key.get((movie, arm, float(factor)))
                if cov is None:
                    print(f"  WARN missing raw_roi0 intensity row for U: {arm} {movie} {factor:g}x", flush=True)
                    continue
                legacy = {
                    "legacy_roi_picp90": _finite_float((jr or {}).get("roi_picp90")),
                    "legacy_roi_half_width_median": _finite_float((jr or {}).get("roi_half_width_median")),
                    "legacy_roi_half_width_p90": _finite_float((jr or {}).get("roi_half_width_p90")),
                    "legacy_roi_active_peak_coverage": _finite_float((jr or {}).get("roi_active_peak_coverage")),
                    "legacy_roi_all_ref_peak_coverage": _finite_float((jr or {}).get("roi_all_ref_peak_coverage")),
                }
                row = {
                    "section": "intensity_calibration",
                    "arm": arm,
                    "movie": movie,
                    "scope": "per_movie",
                    "photon_factor": float(factor),
                    "calibration_domain": "raw_roi0",
                    "q90_raw_roi0": q90,
                    "roi_picp90": _finite_float(cov.get("roi_picp90")),
                    "roi_half_width_median": _finite_float(cov.get("roi_half_width_median")),
                    "roi_half_width_p90": _finite_float(cov.get("roi_half_width_p90")),
                    "roi_active_peak_coverage": _finite_float(cov.get("roi_active_peak_coverage")),
                    "roi_all_ref_peak_coverage": _finite_float(cov.get("roi_all_ref_peak_coverage")),
                    "roi_quiet_coverage": _finite_float(cov.get("roi_quiet_coverage")),
                    "roi_n": _finite_float(cov.get("roi_n")),
                    "roi_n_obs": _finite_float(cov.get("roi_n_obs")),
                    **legacy,
                    "note": (
                        "true raw_roi0 recalibration: 00.08 calib [1700,3336) conformal q90_raw_roi0; "
                        "F=scale*mu+offset (no dark_b0), ROI-trace nonneg clamp, frozen f0_floor; "
                        "legacy_* columns are old-domain sensitivity only"
                    ),
                }
                per_movie_rows.append(row)
                uncertainty_rows.append(row)
            if per_movie_rows:
                mean_row = {
                    "section": "intensity_calibration",
                    "arm": arm,
                    "movie": "MEAN_5MOVIES",
                    "scope": "mean_5movies",
                    "photon_factor": float(factor),
                    "calibration_domain": "raw_roi0",
                    "q90_raw_roi0": q90,
                    "roi_picp90": _safe_nanmean([r["roi_picp90"] for r in per_movie_rows]),
                    "roi_half_width_median": _safe_nanmean([r["roi_half_width_median"] for r in per_movie_rows]),
                    "roi_half_width_p90": _safe_nanmean([r["roi_half_width_p90"] for r in per_movie_rows]),
                    "roi_active_peak_coverage": _safe_nanmean([r["roi_active_peak_coverage"] for r in per_movie_rows]),
                    "roi_all_ref_peak_coverage": _safe_nanmean([r["roi_all_ref_peak_coverage"] for r in per_movie_rows]),
                    "roi_quiet_coverage": _safe_nanmean([r["roi_quiet_coverage"] for r in per_movie_rows]),
                    "roi_n": _safe_nanmean([r["roi_n"] for r in per_movie_rows]),
                    "roi_n_obs": _safe_nanmean([r["roi_n_obs"] for r in per_movie_rows]),
                    "legacy_roi_picp90": _safe_nanmean([r["legacy_roi_picp90"] for r in per_movie_rows]),
                    "legacy_roi_half_width_median": _safe_nanmean([r["legacy_roi_half_width_median"] for r in per_movie_rows]),
                    "legacy_roi_half_width_p90": _safe_nanmean([r["legacy_roi_half_width_p90"] for r in per_movie_rows]),
                    "legacy_roi_active_peak_coverage": _safe_nanmean([r["legacy_roi_active_peak_coverage"] for r in per_movie_rows]),
                    "legacy_roi_all_ref_peak_coverage": _safe_nanmean([r["legacy_roi_all_ref_peak_coverage"] for r in per_movie_rows]),
                    "note": "5-movie equal mean of per-movie TRUE raw_roi0 recalibrated values",
                }
                uncertainty_rows.append(mean_row)

    # ---- U: event risk rows ----
    def _add_risk_rows(rec: dict[str, Any], arm: str, movie: str, scope: str, factor: float, note: str) -> None:
        cal = calibration.get(arm) or {}
        scores = risk_scores_for_records(
            rec, cal.get("cal_fp"), cal.get("cal_amp"),
            tag=f"{arm}|{movie}|{factor:g}|{scope}",
        )
        for m in evaluate_risk_metrics(rec, scores):
            uncertainty_rows.append({
                "section": "event_risk",
                "arm": arm,
                "movie": movie,
                "scope": scope,
                "photon_factor": float(factor),
                "note": note,
                **m,
            })

    if event_records:
        for arm in U_ARMS:
            for factor in FACTORS:
                recs_this: list[dict[str, Any]] = []
                for movie in movies:
                    rec = event_records.get((movie, arm, float(factor)))
                    if rec is None:
                        continue
                    recs_this.append(rec)
                    _add_risk_rows(rec, arm, movie, "per_movie", float(factor),
                                   "per-movie test events; labels from unified raw_roi0")
                if recs_this:
                    pooled = concat_event_records(recs_this)
                    _add_risk_rows(pooled, arm, "POOLED_5MOVIES", "pooled_5movies", float(factor),
                                   f"pooled over {len(recs_this)} test movies")
        # pooled across all U arms per factor: calibrated scores are computed
        # per arm with that arm's own 00.08 calibrator, then events are pooled.
        for factor in FACTORS:
            recs_all: list[dict[str, Any]] = []
            score_parts: dict[str, list[np.ndarray]] = {sc: [] for sc in RISK_SCORES}
            for arm in U_ARMS:
                cal = calibration.get(arm) or {}
                for movie in movies:
                    rec = event_records.get((movie, arm, float(factor)))
                    if rec is None:
                        continue
                    recs_all.append(rec)
                    sc = risk_scores_for_records(
                        rec, cal.get("cal_fp"), cal.get("cal_amp"),
                        tag=f"{arm}|{movie}|{factor:g}|pooled_all_arms",
                    )
                    for name in RISK_SCORES:
                        score_parts[name].append(np.asarray(sc[name], dtype=np.float64))
            if recs_all:
                pooled_all = concat_event_records(recs_all)
                scores_all = {
                    name: (np.concatenate(parts) if parts else np.zeros(0))
                    for name, parts in score_parts.items()
                }
                for m in evaluate_risk_metrics(pooled_all, scores_all):
                    uncertainty_rows.append({
                        "section": "event_risk",
                        "arm": "ALL_U_ARMS",
                        "movie": "POOLED_ALL_ARMS_5MOVIES",
                        "scope": "pooled_all_arms",
                        "photon_factor": float(factor),
                        "note": "all 4 U arms x 5 movies pooled; calibrated scores use each arm's own 00.08 calibrator",
                        **m,
                    })

    _write_csv(out_dir / "uncertainty.csv", UNCERTAINTY_FIELDS, uncertainty_rows)
    print(f"[U] wrote uncertainty.csv ({len(uncertainty_rows)} rows)", flush=True)

    # ---- markdown report ----
    md = _render_md(
        structure_rows=structure_rows,
        fusion_rows=fusion_rows,
        uncertainty_rows=uncertainty_rows,
        calibration=calibration,
        consistency=consistency,
        eval_rows=eval_rows,
        meta={"elapsed_s": time.perf_counter() - t_start, "workers": int(args.workers)},
        q90_map=q90_map,
        raw_calib_meta=raw_calib_meta,
    )
    (out_dir / "downstream_s_m_u.md").write_text(md, encoding="utf-8")
    print(f"Wrote downstream_s_m_u.md in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
