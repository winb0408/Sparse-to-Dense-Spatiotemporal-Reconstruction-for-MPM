#!/usr/bin/env python3
"""R6 P: equal scanned-line-budget three-point allocation (CPU only, zero leakage).

Physical question
-----------------
At the *same* per-frame scanned-line budget (25% of Y rows) and the *same*
physical acquisition duration, compare three allocations:

* ``P-A (ky=1, kt=4)``: 4 independent full-frame start phases
  ``t0 in {0,1,2,3}``, acquired frames ``t = t0 + 4j`` over the FULL ``[0,T)``
  window.  Each phase is reconstructed and scored INDEPENDENTLY on the common
  valid window ``[3,1597)``; only the resulting metrics are averaged, never the
  waveforms.
* ``P-B (ky=2, kt=2)``: 2 independent start phases ``t0 in {0,1}``, acquired
  frames ``t = t0 + 2j``, PSIS odd/even row phase advances by the *acquired*
  frame index ``j % 2`` (guaranteeing 100% row coverage in 2 frames for both
  ``H=512`` and ``H=498``).  Each start phase is reconstructed and scored
  independently, then metrics are averaged.
* ``P-C (ky=4, kt=1)``: 1 start phase ``t0=0``, acquired every frame with
  PSIS ``[0,2,1,3]``; a ``static`` fixed-row sensitivity arm is included.

Physical premise (disclosed up front in ``p_budget.md``)
-------------------------------------------------------
Equal scanned lines at the SAME 6x noise level correspond to fixed pixel dwell
time with 4-plane time-multiplexed / interleaved scanning or a 25%-duty-cycle
blanking shutter -- NOT to 4x continuous photon integration (which would raise
per-frame SNR by 2x).  ``P-C`` additionally pays 4x frame-switch / Y-flyback
overhead on a real resonant scanner.  This is a *line-budget replay*, not a
demonstrated hardware speed-up.

Zero-leakage shared analytic pipeline
-------------------------------------
Fixed physical degradation: ``func_dataset.simulate_low_photon_movie`` with
``seed=20261209`` generates ONE degraded raw-ADU movie per (movie, 1x/6x);
all three masks replay on that identical movie.  Clean native frames are used
ONLY to build the frozen raw-ADU reference event catalog and to load expert
ROIs -- NEVER for any per-arm scaling (no ``native_scale`` anywhere).

Pipeline on acquired frames only (zero ROI leakage):
  1. per-frame pixel-wise spatial linear interpolation of unobserved Y rows;
  2. pixel-wise separable 3D Gaussian denoising on the acquired-frame sequence
     (sigma_t converted from seconds using the ACTUAL acquired frame rate);
  3. unbiased signed linear ROI averaging (raw ADU zero point, no dark_b0);
  4. linear or PCHIP temporal interpolation of ROI traces back to [3,1597).

Step 4 (linear) commutes EXACTLY with unbiased ROI averaging without pixel-wise
non-negativity, giving >10x speed-up; an in-script check on ``02.01`` verifies
pixel-level linear vs ROI-level equivalence and pixel-level PCHIP agreement.

Scoring matches R6 Q1 ``raw_roi0``: per-trace P20 as F0, shared frozen-catalog
floor ``f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))``,
``dF/F = (trace - F0) / max(max(F0,0), f0_floor)``; ``signed`` and ``raw_pix0``
recorded as sensitivity only.

Usage (CPU-only):
    env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \\
        python -m spur_mpm.v2.scripts.run_r6_p_budget --out-dir reports/v2/r6_20261228
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
DEFAULT_CACHE = _REPO_ROOT / "cache_v2"
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "v2" / "r6_20261228"
DEFAULT_NEURAL_PRED_DIR = _REPO_ROOT / "runs_v2" / "r6_20261228" / "pred_cache"

TEST_MOVIES = [
    "neurofinder.02.01",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
]
DEV_MOVIE = "neurofinder.00.08"
LAB_OF = {
    "neurofinder.02.01": "Svoboda",
    "neurofinder.01.00": "Hausser(UCL)",
    "neurofinder.01.01": "Hausser(UCL)",
    "neurofinder.03.00": "Losonczy(Columbia)",
    "neurofinder.04.00": "Harvey(Harvard)",
}
EXTERNAL_LAB_MOVIES = TEST_MOVIES[1:]
PHOTON_FACTORS = (1.0, 6.0)
VALID_BOUNDARY = 3
NOISE_SEED = 20261209
DEFAULT_MAX_FRAMES = 1600
Z_THRESH = 3.0

SIGMA_XY_GRID = (0.0, 0.8, 1.4, 2.0)
SIGMA_T_GRID = (0.0, 0.15, 0.30, 0.50)
FIXED_PARAMS = ((0.8, 0.15), (1.4, 0.30))
INTERPOLATORS = ("linear", "pchip")
FROC_Z = tuple(float(z) for z in np.arange(1.5, 6.0 + 1e-9, 0.25))
N_CIRCULAR_SHIFTS = 31
PEAK_DURATION_QUANTILE = 0.50  # short vs long peak split by median reference duration

ALLOCATIONS = {
    "P-A": {"ky": 1, "kt": 4, "n_starts": 4, "pattern": "full"},
    "P-B": {"ky": 2, "kt": 2, "n_starts": 2, "pattern": "psis_jparity"},
    "P-C": {"ky": 4, "kt": 1, "n_starts": 1, "pattern": "psis"},
    "P-C-static": {"ky": 4, "kt": 1, "n_starts": 1, "pattern": "static"},
}
PRIMARY_ALLOCS = ("P-A", "P-B", "P-C")


# ---------------------------------------------------------------------------
# Mask construction & exact line accounting
# ---------------------------------------------------------------------------
def allocation_phase_rows(
    alloc: str,
    *,
    t_frames: int,
    h_rows: int,
    t0: int,
    vs: int = VALID_BOUNDARY,
    ve: int | None = None,
) -> dict[str, Any]:
    """Exact observed-row layout for one start phase of a 25% allocation.

    Returns ``obs_t`` (acquired frame indices on [0,T)), ``rows_by_t`` (list of
    1D row-index arrays), ``full_window_lines``, ``valid_window_lines``,
    ``n_acquired_frames``, ``n_frame_switches`` and a deterministic ``mask_sha``
    over the canonical (t, rows) representation.
    """
    if alloc not in ALLOCATIONS:
        raise ValueError(f"Unknown allocation {alloc!r}")
    cfg = ALLOCATIONS[alloc]
    if ve is None:
        ve = t_frames - VALID_BOUNDARY
    ky, kt = int(cfg["ky"]), int(cfg["kt"])
    pattern = str(cfg["pattern"])
    obs_t = np.arange(int(t0), int(t_frames), kt, dtype=np.int64)
    n_switches = int(max(0, obs_t.size - 1)) if pattern != "full" else 0
    if pattern == "full":
        rows_by_t = [np.arange(h_rows, dtype=np.int64) for _ in obs_t]
    else:
        phases4 = [0, 2, 1, 3]
        rows_by_t = []
        for j, _t in enumerate(obs_t):
            if pattern == "static":
                phi = 0
            elif pattern == "psis":
                phi = phases4[(int(j) + int(t0)) % 4]
            elif pattern == "psis_jparity":
                # P-B: PSIS odd/even row phase advances by ACQUIRED frame index j%2.
                phi = int(j) % 2
            else:
                raise ValueError(f"Unknown pattern {pattern!r}")
            rows_by_t.append(np.arange(phi, h_rows, ky, dtype=np.int64))
    full_lines = int(sum(r.size for r in rows_by_t))
    valid_lines = int(sum(rows_by_t[i].size for i, t in enumerate(obs_t) if int(vs) <= int(t) < int(ve)))
    h = hashlib.sha256()
    h.update(f"{alloc}|T={t_frames}|H={h_rows}|t0={t0}|vs={vs}|ve={ve}|kt={kt}|ky={ky}|pat={pattern}|".encode())
    for t, rows in zip(obs_t.tolist(), rows_by_t):
        h.update(f"{t}:{rows.size}:{rows[0] if rows.size else -1}:".encode())
    return {
        "alloc": alloc, "t0": int(t0), "ky": ky, "kt": kt, "pattern": pattern,
        "obs_t": obs_t, "rows_by_t": rows_by_t,
        "full_window_lines": full_lines, "valid_window_lines": valid_lines,
        "n_acquired_frames": int(obs_t.size), "n_frame_switches": n_switches,
        "mask_sha": h.hexdigest(),
    }


def build_observation_mask(layout: dict[str, Any], *, t_frames: int, h_rows: int, w_cols: int) -> np.ndarray:
    """Materialize the exact boolean observation mask (T, H, W) for auditing/tests."""
    m = np.zeros((int(t_frames), int(h_rows), int(w_cols)), dtype=bool)
    for t, rows in zip(layout["obs_t"].tolist(), layout["rows_by_t"]):
        m[t, rows, :] = True
    return m


def extract_acquired_frames(movie: np.ndarray, layout: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Extract observed row values into a compact ``(n_acq, H, W)`` array and bool mask."""
    t_frames, h_rows, w_cols = movie.shape
    obs_t = layout["obs_t"]
    out = np.zeros((obs_t.size, h_rows, w_cols), dtype=np.float32)
    mask = np.zeros((obs_t.size, h_rows, w_cols), dtype=bool)
    for j, t in enumerate(obs_t.tolist()):
        rows = layout["rows_by_t"][j]
        out[j, rows, :] = movie[t, rows, :]
        mask[j, rows, :] = True
    return out, mask


# ---------------------------------------------------------------------------
# Zero-leakage shared analytic reconstruction
# ---------------------------------------------------------------------------
def spatial_linear_fill(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-frame pixel-wise linear interpolation across unobserved Y rows.

    ``frames`` / ``mask`` have shape ``(n_acq, H, W)``.  Each row is linearly
    interpolated between its immediately surrounding OBSERVED Y rows (nearest
    extrapolation at the top/bottom edge), independently per X column.
    """
    n, h, w = frames.shape
    out = np.empty_like(frames, dtype=np.float32)
    for j in range(n):
        obs = np.flatnonzero(mask[j].any(axis=1))
        if obs.size == 0:
            out[j] = 0.0
            continue
        tgt = np.arange(h, dtype=np.float64)
        lo = np.clip(np.searchsorted(obs, tgt, side="right") - 1, 0, obs.size - 1)
        hi = np.clip(lo + 1, 0, obs.size - 1)
        wgt = ((tgt - obs[lo]) / np.maximum((obs[hi] - obs[lo]).astype(np.float64), 1.0)).astype(np.float32)
        # Beyond the last observed row, hi==lo (nearest-neighbour extrapolation),
        # so the weight must be exactly 0 to avoid reading v[lo+1] out of phase.
        wgt = np.where(hi > lo, wgt, np.float32(0.0))
        v = frames[j]
        # lo/hi are indices into ``obs``, so map them back to absolute Y rows.
        out[j] = (1.0 - wgt[:, None]) * v[obs[lo], :] + wgt[:, None] * v[obs[hi], :]
    return out


def _spatial_gaussian_tiled(arr: np.ndarray, sigma_xy: float, *, pad: int = 10, tile: int = 160) -> np.ndarray:
    """Exact reflect-boundary 2D Gaussian, tiled over (Y, X) with an 8-sigma halo.

    For sigma_xy <= 2.0 px, ``pad=10`` reproduces the full-frame
    ``ndi.gaussian_filter(arr, sigma=(0,s,s), mode='reflect')`` bit-for-bit
    (verified numerically), while cutting CPU time by ~4x on 512x512 frames.
    """
    n, h, w = arr.shape
    out = np.empty_like(arr, dtype=np.float32)
    s = float(sigma_xy)
    for y0 in range(0, h, tile):
        y1 = min(h, y0 + tile)
        ya, yb = max(0, y0 - pad), min(h, y1 + pad)
        for x0 in range(0, w, tile):
            x1 = min(w, x0 + tile)
            xa, xb = max(0, x0 - pad), min(w, x1 + pad)
            sm = ndi.gaussian_filter(arr[:, ya:yb, xa:xb], sigma=(0.0, s, s), mode="reflect")
            out[:, y0:y1, x0:x1] = sm[:, y0 - ya : y1 - ya, x0 - xa : x1 - xa]
    return out


def _temporal_gaussian_reflect(arr: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Exact reflect-boundary Gaussian along axis 0 via transpose to fastest axis.

    ``ndi.gaussian_filter1d`` is ~5x faster on the contiguous last axis; the
    transpose in/out costs ~2 s on 1600x512x512 float32 and the result matches
    ``ndi.gaussian_filter1d(arr, s, axis=0, mode='reflect')`` bit-for-bit.
    """
    s = float(sigma_frames)
    if s <= 0.0:
        return arr
    if arr.shape[0] < 64:
        return ndi.gaussian_filter1d(arr, s, axis=0, mode="reflect").astype(np.float32, copy=False)
    t = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
    f = ndi.gaussian_filter1d(t, s, axis=-1, mode="reflect")
    return np.ascontiguousarray(np.transpose(f, (2, 0, 1)), dtype=np.float32)


def separable_gaussian_denoise(
    filled: np.ndarray,
    *,
    sigma_xy: float,
    sigma_t_frames: float,
) -> np.ndarray:
    """Pixel-wise 3D separable Gaussian on the acquired-frame sequence."""
    arr = np.asarray(filled, dtype=np.float32)
    if sigma_xy > 0.0:
        arr = _spatial_gaussian_tiled(arr, float(sigma_xy))
    if sigma_t_frames > 0.0:
        arr = _temporal_gaussian_reflect(arr, float(sigma_t_frames))
    return np.ascontiguousarray(arr, dtype=np.float32)


def _interp_phase_traces(tr: np.ndarray, obs_t: np.ndarray, full_t: np.ndarray, interpolator: str) -> np.ndarray:
    """Interpolate one phase's ROI traces to the full time grid (flat edge extension)."""
    k = tr.shape[0]
    out = np.empty((k, full_t.size), dtype=np.float64)
    if interpolator == "linear":
        for i in range(k):
            out[i] = np.interp(full_t, obs_t, tr[i])
        return out
    if interpolator == "pchip":
        inside = (full_t >= obs_t[0]) & (full_t <= obs_t[-1])
        for i in range(k):
            y = tr[i]
            vals = np.empty(full_t.size, dtype=np.float64)
            if inside.any():
                vals[inside] = PchipInterpolator(obs_t, y)(full_t[inside])
            vals[full_t < obs_t[0]] = y[0]
            vals[full_t > obs_t[-1]] = y[-1]
            out[i] = vals
        return out
    raise ValueError(f"Unknown interpolator {interpolator!r}")


def build_roi_adjoint_weights(
    rois: np.ndarray, sigma_xy: float, *, halo: int = 8
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Precompute compact adjoint spatial weights ``G_xy(1_ROI / |ROI|)`` per ROI.

    Reflect-boundary Gaussian smoothing is self-adjoint, so for each unbiased
    ROI mean ``m_k``: ``mean_{p in ROI_k}(G f)(p) = <f, G(1_ROI/|ROI|)>``.
    ``G(1_ROI/|ROI|)`` is spatially compact (~8σ around each ROI).
    """
    masks = np.asarray(rois, dtype=bool)
    if masks.ndim == 2:
        masks = masks[None, ...]
    h, w = masks.shape[1:]
    s = float(sigma_xy)
    pad = max(2, int(round(4.0 * s))) if s > 0 else 0
    halo = max(halo, pad)
    weights = []
    for k in range(int(masks.shape[0])):
        ys, xs = np.nonzero(masks[k])
        if ys.size == 0:
            weights.append((0, 0, 0, 0, np.zeros((0, 0), dtype=np.float32)))
            continue
        y0, y1 = max(0, int(ys.min()) - halo), min(h, int(ys.max()) + 1 + halo)
        x0, x1 = max(0, int(xs.min()) - halo), min(w, int(xs.max()) + 1 + halo)
        patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        patch[ys - y0, xs - x0] = np.float32(1.0 / ys.size)
        if s > 0.0:
            patch = ndi.gaussian_filter(patch, sigma=(s, s), mode="reflect")
        weights.append((y0, y1, x0, x1, patch))
    return weights


def roi_traces_after_gaussian(
    filled_frames: np.ndarray,
    rois: np.ndarray,
    *,
    sigma_xy: float,
    sigma_t_frames: float,
    roi_weights: list[tuple[int, int, int, int, np.ndarray]] | None = None,
    temporal_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """EXACT self-adjoint computation of ``extract_roi_traces(3D_gaussian(filled), rois)``.

    Uses the compact adjoint weights of :func:`build_roi_adjoint_weights` for
    the spatial Gaussian and a small ``(n_acq, n_acq)`` reflect-boundary Gaussian
    matrix for the temporal axis.  Numerically matches explicit pixel-level
    ``separable_gaussian_denoise`` + ``extract_roi_traces`` to float32 precision
    (~1e-7 ADU), while being >10x faster on 512x512 movies.
    """
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    n_acq = int(filled_frames.shape[0])
    if sigma_xy == 0.0 and sigma_t_frames == 0.0:
        return extract_roi_traces(filled_frames, rois)
    if roi_weights is None:
        roi_weights = build_roi_adjoint_weights(rois, sigma_xy=sigma_xy)
    k_rois = len(roi_weights)
    out = np.empty((k_rois, n_acq), dtype=np.float64)
    for k, (y0, y1, x0, x1, wgt) in enumerate(roi_weights):
        if y1 <= y0 or x1 <= x0:
            out[k] = 0.0
        else:
            out[k] = np.tensordot(filled_frames[:, y0:y1, x0:x1], wgt, axes=([1, 2], [0, 1]))
    if sigma_t_frames > 0.0:
        if temporal_matrix is None:
            temporal_matrix = ndi.gaussian_filter1d(
                np.eye(n_acq, dtype=np.float32), sigma_t_frames, axis=0, mode="reflect")
        out = out @ temporal_matrix.T
    return out


def reconstruct_phase_traces(
    degraded_movie: np.ndarray,
    rois: np.ndarray,
    layout: dict[str, Any],
    *,
    sigma_xy: float,
    sigma_t: float,
    fps_hz: float,
    interpolator: str,
    vs: int,
    ve: int,
) -> np.ndarray:
    """Full zero-leakage reconstruction of ONE start phase -> raw-ADU ROI traces on [vs, ve)."""
    frames, mask = extract_acquired_frames(degraded_movie, layout)
    filled = spatial_linear_fill(frames, mask)
    acq_dt_s = 1.0 / (float(fps_hz) / float(layout["kt"]))  # actual acquired frame interval
    sigma_t_frames = float(sigma_t) / acq_dt_s
    tr_acq = roi_traces_after_gaussian(filled, rois, sigma_xy=sigma_xy, sigma_t_frames=sigma_t_frames)
    full_t = np.arange(degraded_movie.shape[0], dtype=np.float64)
    interp_tr = _interp_phase_traces(tr_acq, layout["obs_t"].astype(np.float64), full_t, interpolator)
    return np.ascontiguousarray(interp_tr[:, vs:ve], dtype=np.float64)


# ---------------------------------------------------------------------------
# Unified raw_roi0 scoring & full diagnostics
# ---------------------------------------------------------------------------
def _dff_raw_roi0(tr: np.ndarray, catalog: dict[str, Any], *, f0_floor: float | None = None) -> np.ndarray:
    """R6 Q1 ``raw_roi0``: P20 of each own trace as F0 + shared frozen catalog floor."""
    floor = float(catalog["f0_floor"]) if f0_floor is None else float(f0_floor)
    f0 = np.percentile(tr, 20.0, axis=-1)
    denom = np.maximum(np.maximum(f0, 0.0), floor)
    return (tr - f0[:, None]) / denom[:, None]


def _dff_signed(tr: np.ndarray, f0_floor: float) -> np.ndarray:
    """Sensitivity: signed F0 denominator (no max(F0,0) clamp)."""
    f0 = np.percentile(tr, 20.0, axis=-1)
    denom = np.maximum(np.abs(f0), f0_floor)
    return (tr - f0[:, None]) / denom[:, None]


def _dff_raw_pix0(tr_roi0: np.ndarray, catalog: dict[str, Any], *, f0_floor: float | None = None) -> np.ndarray:
    """Sensitivity: unbiased ROI mean, then non-negative trace clamp (raw_roi0==raw_pix0).

    Kept as an explicit named sensitivity field: pixel-wise clipping before ROI
    averaging is NOT used in the primary pipeline (avoids 03.00 rectification bias).
    """
    return _dff_raw_roi0(np.maximum(tr_roi0, 0.0), catalog, f0_floor=f0_floor)


def _local_peak_amplitude(x: np.ndarray, pk: int, min_distance_frames: int) -> float:
    i = int(pk)
    lo = max(0, i - max(6, int(min_distance_frames) * 2))
    return float(x[i] - np.min(x[lo : i + 1]))


def _circular_shift_events(peaks: np.ndarray, onsets: np.ndarray, n_shifts: int, t_len: int) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for s in range(1, n_shifts + 1):
        shift = int(round(s * t_len / (n_shifts + 1)))
        out.append(((peaks + shift) % t_len, (onsets + shift) % t_len))
    return out


def score_phase_traces(
    pred_roi: np.ndarray,
    catalog: dict[str, Any],
    *,
    fps_hz: float,
    duration_min: float,
    z_thresh_pred: float = Z_THRESH,
    do_diagnostics: bool = True,
    obs_hit: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one start phase with R6 Q1 ``raw_roi0`` and full diagnostics."""
    from spur_mpm.v2.metrics.functional import detect_calcium_transients, detect_catalog_events, match_events_optimal

    p = np.asarray(pred_roi, dtype=np.float64)
    g = np.asarray(catalog["traces"], dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != reference shape {g.shape}")
    f0_floor = float(catalog["f0_floor"])
    dff = _dff_raw_roi0(p, catalog)
    dff_signed = _dff_signed(p, f0_floor)
    dff_pix0 = _dff_raw_pix0(p, catalog)
    g_dff = np.asarray(catalog["dff"], dtype=np.float64)
    min_dist = int(catalog["min_distance_frames"])
    tol = int(catalog["tol_frames"])
    ms_per_frame = 1000.0 / float(fps_hz)
    k_rois, t_len = p.shape

    tp = fp = fn = 0
    onset_lags: list[float] = []
    ref_peak_adu_errs: list[float] = []
    ref_peak_pct_errs: list[float] = []
    matched_peak_adu_errs: list[float] = []
    f0_bias_adu: list[float] = []
    neg_frac: list[float] = []
    f0_floor_hits = 0
    pearson_r: list[float] = []
    ref_events_table: list[dict[str, Any]] = []
    pred_dff_all = np.zeros_like(dff)
    pred_peaks_all: list[np.ndarray] = []
    pred_onsets_all: list[np.ndarray] = []

    for k in range(k_rois):
        pk, ref_pk = dff[k], g[k]
        raw_pk = p[k]
        pred_dff_all[k] = pk
        f0_pred = float(np.percentile(raw_pk, 20.0))
        f0_ref = float(catalog["f0_ref"][k])
        f0_bias_adu.append(f0_pred - f0_ref)
        neg_frac.append(float(np.mean(raw_pk < 0.0)))
        if max(f0_pred, 0.0) < f0_floor:
            f0_floor_hits += 1
        aa, bb = pk - pk.mean(), g_dff[k] - g_dff[k].mean()
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        pearson_r.append(float(np.dot(aa, bb) / denom) if denom > 1e-12 else 0.0)

        ref_ev = catalog["events"][k]
        g_peaks = np.asarray(ref_ev["peaks"], dtype=np.int64)
        g_onsets = np.asarray(ref_ev["onsets"], dtype=np.int64)
        ev_p = detect_calcium_transients(pk, z_thresh=float(z_thresh_pred), min_distance_frames=min_dist)
        p_peaks = np.asarray(ev_p["peaks"], dtype=np.int64)
        p_onsets = np.asarray(ev_p["onsets"], dtype=np.int64)
        pred_peaks_all.append(p_peaks)
        pred_onsets_all.append(p_onsets)
        m = match_events_optimal(g_peaks, p_peaks, tol_frames=tol, matcher="optimal")
        tp += int(m["tp"])
        fp += int(m["fp"])
        fn += int(m["fn"])
        g2p = {int(gi): int(pi) for gi, pi in zip(
            np.asarray(m["matched_ref_ids"]).tolist(), np.asarray(m["matched_pred_ids"]).tolist())}
        for gi, pi in g2p.items():
            onset_lags.append(float(p_onsets[pi] - g_onsets[gi]))

        for gi, g_pk in enumerate(g_peaks.tolist()):
            g_onset = int(g_onsets[gi])
            # Fixed reference peak time: local peak height from [onset-5, onset-1] baseline
            base_lo = max(0, g_onset - 5)
            base_hi = max(base_lo + 1, g_onset)
            ref_local_base = float(np.min(ref_pk[base_lo:base_hi]))
            pred_local_base = float(np.min(raw_pk[base_lo:base_hi]))
            ref_amp = float(ref_pk[g_pk] - ref_local_base)
            pred_amp_at_ref = float(raw_pk[g_pk] - pred_local_base)
            if ref_amp > 1e-6:
                ref_peak_adu_errs.append(pred_amp_at_ref - ref_amp)
                ref_peak_pct_errs.append((pred_amp_at_ref - ref_amp) / ref_amp * 100.0)
            pi = g2p.get(gi)
            matched_amp = None
            if pi is not None:
                p_pk = int(p_peaks[pi])
                p_lo = max(0, p_pk - max(6, min_dist * 2))
                matched_amp = _local_peak_amplitude(raw_pk, p_pk, min_dist)
                matched_peak_adu_errs.append(matched_amp - ref_amp if ref_amp > 1e-6 else float("nan"))
            pred_covered = int(obs_hit[g_pk]) if (do_diagnostics and obs_hit is not None) else 0
            if do_diagnostics:
                ref_events_table.append({
                    "roi": int(k), "ref_peak": int(g_pk), "ref_onset": g_onset,
                    "pred_peak": int(p_peaks[pi]) if pi is not None else -1,
                    "hit": 1 if pi is not None else 0,
                    "ref_amp_adu": ref_amp, "pred_amp_adu_at_ref": pred_amp_at_ref,
                    "matched_pred_amp_adu": float(matched_amp) if matched_amp is not None else float("nan"),
                    "observed_frame_hit": pred_covered,
                })

    n_ref = tp + fn
    n_pred = tp + fp
    prec = float(tp / n_pred) if n_pred > 0 else float("nan")
    rec = float(tp / n_ref) if n_ref > 0 else float("nan")
    f1 = float(2 * prec * rec / (prec + rec)) if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0 else float("nan")

    def _med_iqr(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        a = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
        if a.size == 0:
            return float("nan"), float("nan")
        return float(np.median(a)), float(np.percentile(a, 75) - np.percentile(a, 25))

    adu_med, adu_iqr = _med_iqr(ref_peak_adu_errs)
    pct_med, pct_iqr = _med_iqr(ref_peak_pct_errs)
    mat_med, mat_iqr = _med_iqr(matched_peak_adu_errs)
    f0_med, f0_iqr = _med_iqr(f0_bias_adu)

    out: dict[str, Any] = {
        "event_f1": f1, "precision": prec, "recall": rec,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_ref": int(n_ref), "n_pred": int(n_pred),
        "fp_per_min_per_cell": float(fp / max(duration_min * k_rois, 1e-9)),
        "onset_lag_signed_ms": float(np.mean(onset_lags) * ms_per_frame) if onset_lags else float("nan"),
        "onset_lag_abs_ms": float(np.mean(np.abs(onset_lags)) * ms_per_frame) if onset_lags else float("nan"),
        "ref_peak_adu_err_med": adu_med, "ref_peak_adu_err_iqr": adu_iqr,
        "ref_peak_pct_err_med": pct_med, "ref_peak_pct_err_iqr": pct_iqr,
        "matched_peak_adu_err_med": mat_med, "matched_peak_adu_err_iqr": mat_iqr,
        "pearson_r": float(np.mean(pearson_r)) if pearson_r else float("nan"),
        "f0_bias_adu_med": f0_med, "f0_bias_adu_iqr": f0_iqr,
        "neg_frac": float(np.mean(neg_frac)) if neg_frac else float("nan"),
        "f0_floor_hit_rate": float(f0_floor_hits / max(k_rois, 1)),
        "catalog_sha256": str(catalog["catalog_sha256"]),
        "sensitivity_f1_signed": float("nan"),
        "sensitivity_f1_raw_pix0": float("nan"),
        "null_f1_median": float("nan"), "null_f1_p95": float("nan"),
        "froc": {},
        "strata": {},
    }
    if do_diagnostics:
        for name, d in (("sensitivity_f1_signed", dff_signed), ("sensitivity_f1_raw_pix0", dff_pix0)):
            z = detect_catalog_events(d, catalog, z_thresh_pred=z_thresh_pred)
            out[name] = float(z["event_f1"]) if np.isfinite(z["event_f1"]) else float("nan")
        # Fixed-z FROC curve (19 points) + circular misalignment null
        froc_rows = []
        for z in FROC_Z:
            ev = detect_catalog_events(dff, catalog, z_thresh_pred=float(z))
            froc_rows.append({
                "z": float(z), "tp": int(ev["tp"]), "fp": int(ev["fp"]), "fn": int(ev["fn"]),
                "precision": float(ev["precision"]) if np.isfinite(ev["precision"]) else float("nan"),
                "recall": float(ev["recall"]) if np.isfinite(ev["recall"]) else float("nan"),
                "event_f1": float(ev["event_f1"]) if np.isfinite(ev["event_f1"]) else float("nan"),
                "fp_per_min_per_cell": float(ev["fp"] / max(duration_min * k_rois, 1e-9)),
            })
        out["froc"] = froc_rows
        null_f1 = []
        for k in range(k_rois):
            ref_ev = catalog["events"][k]
            g_peaks = np.asarray(ref_ev["peaks"], dtype=np.int64)
            g_onsets = np.asarray(ref_ev["onsets"], dtype=np.int64)
            pk = pred_peaks_all[k]
            ons = pred_onsets_all[k]
            if pk.size == 0 or g_peaks.size == 0:
                continue
            for sp, so in _circular_shift_events(pk, ons, N_CIRCULAR_SHIFTS, t_len):
                m = match_events_optimal(g_peaks, sp, tol_frames=tol, matcher="optimal")
                p_r = m["tp"] / max(m["tp"] + m["fp"], 1)
                r_r = m["tp"] / max(m["tp"] + m["fn"], 1)
                null_f1.append(2 * p_r * r_r / (p_r + r_r) if (p_r + r_r) > 0 else 0.0)
        if null_f1:
            out["null_f1_median"] = float(np.median(null_f1))
            out["null_f1_p95"] = float(np.percentile(null_f1, 95))
        out["_ref_events_table"] = ref_events_table
        out["_dff"] = dff
        out["_pred_peaks_all"] = pred_peaks_all
    return out


# ---------------------------------------------------------------------------
# Pixel-level linear / PCHIP equivalence check (02.01)
# ---------------------------------------------------------------------------
def verify_pixel_vs_roi_interpolation(
    degraded: np.ndarray,
    rois: np.ndarray,
    layout: dict[str, Any],
    *,
    vs: int,
    ve: int,
    sigma_xy: float,
    sigma_t: float,
    fps_hz: float,
    interpolator: str,
    precomputed_denoised: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare pixel-level time interpolation vs ROI-level time interpolation.

    Linear interpolation is EXACTLY commutative with unbiased ROI averaging
    (max abs diff ~ 1e-5 float32); PCHIP is nonlinear, so its pixel-level vs
    ROI-level difference is reported honestly as a sensitivity.
    """
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    if precomputed_denoised is not None:
        denoised = precomputed_denoised
    else:
        frames, mask = extract_acquired_frames(degraded, layout)
        filled = spatial_linear_fill(frames, mask)
        acq_dt_s = 1.0 / (float(fps_hz) / float(layout["kt"]))
        denoised = separable_gaussian_denoise(filled, sigma_xy=sigma_xy, sigma_t_frames=sigma_t / acq_dt_s)
    n_acq, h, w = denoised.shape
    t_tot = degraded.shape[0]
    obs_t = layout["obs_t"].astype(np.float64)
    full_t = np.arange(t_tot, dtype=np.float64)
    roi_level = _interp_phase_traces(extract_roi_traces(denoised, rois), obs_t, full_t, interpolator)[:, vs:ve]

    # Explicit pixel-level time interpolation on full (T,H,W), then ROI extraction
    filled_full = np.empty((t_tot, h, w), dtype=np.float32)
    acq_idx = np.arange(n_acq, dtype=np.float64)
    inside = (full_t >= obs_t[0]) & (full_t <= obs_t[-1])
    if interpolator == "linear":
        full_t = np.arange(t_tot, dtype=np.float64)
        # Vectorized per-pixel linear interpolation using the same observable
        # weights as ``_interp_phase_traces`` (no SciPy 1D axis limitation).
        lo_t = np.clip(np.searchsorted(obs_t, full_t, side="right") - 1, 0, obs_t.size - 1)
        hi_t = np.clip(lo_t + 1, 0, obs_t.size - 1)
        wt = ((full_t - obs_t[lo_t]) / np.maximum(obs_t[hi_t] - obs_t[lo_t], 1.0)).astype(np.float32)
        wt = np.where(hi_t > lo_t, wt, np.float32(0.0))
        filled_full = (1.0 - wt[:, None, None]) * denoised[lo_t] + wt[:, None, None] * denoised[hi_t]
        pixel_level = extract_roi_traces(filled_full[vs:ve], rois)
        max_abs = float(np.max(np.abs(pixel_level - roi_level)))
        max_rel = float(max_abs / max(np.max(np.abs(roi_level)), 1e-9))
        return {"max_abs_diff_adu": max_abs, "max_rel_diff": max_rel, "exact_commutative": bool(max_abs < 1e-5)}
    pchip = PchipInterpolator(obs_t, denoised, axis=0)
    for t in range(t_tot):
        if inside[t]:
            filled_full[t] = pchip(float(t))
        elif t < obs_t[0]:
            filled_full[t] = denoised[0]
        else:
            filled_full[t] = denoised[-1]
    pixel_level = extract_roi_traces(filled_full[vs:ve], rois)
    max_abs = float(np.max(np.abs(pixel_level - roi_level)))
    max_rel = float(max_abs / max(np.max(np.abs(roi_level)), 1e-9))
    return {"max_abs_diff_adu": max_abs, "max_rel_diff": max_rel, "exact_commutative": False}


# ---------------------------------------------------------------------------
# Data loading and orchestration
# ---------------------------------------------------------------------------
def _load_movie_entry(cache: Path, sample_id: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    records = json.loads((cache / "splits" / "neurofinder_records.json").read_text(encoding="utf-8"))["records"]
    rec = next(r for r in records if r["sample_id"] == sample_id)
    movie = np.load(cache / "neurofinder_npy" / f"{sample_id}.npy", mmap_mode="r")
    from spur_mpm.v2.data.io import read_neurofinder_rois
    rois = read_neurofinder_rois(rec["regions_path"], (int(movie.shape[1]), int(movie.shape[2])))
    return rec, movie, rois


def _degrade_once(native: np.ndarray, *, factor: float, alpha_adu: float, read_var_adu: float, dark_b0: float, seed: int) -> np.ndarray:
    """ONE physically degraded raw-ADU movie per (movie, photon factor)."""
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie
    if factor == 1.0:
        return np.asarray(native, dtype=np.float32)
    vol, _ = simulate_low_photon_movie(
        np.asarray(native, dtype=np.float32), photon_reduction=float(factor),
        alpha_adu=float(alpha_adu), read_var_adu=float(read_var_adu),
        dark_pedestal_b0=float(dark_b0), seed=int(seed),
    )
    return np.asarray(vol, dtype=np.float32)


def _neural_traces_from_dir(
    pred_dir: Path, sample_id: str, factor: float, alloc: str,
    *, vs: int, ve: int,
) -> np.ndarray | None:
    """Optional Stage 2 neural prediction hook; strictly separated from analytic arms."""
    tag = f"{factor:g}x"
    cands = [
        pred_dir / f"{sample_id}__{tag}__{alloc}.npy",
        pred_dir / f"{sample_id}__{tag}__{alloc}__raw_roi0.npy",
        pred_dir / sample_id / f"{alloc}_{tag}.npy",
    ]
    for p in cands:
        if p.is_file():
            arr = np.asarray(np.load(p), dtype=np.float64)
            return arr[:, vs:ve] if arr.shape[-1] > (ve - vs) else arr
    return None


def _froc_recall_at_fp(froc: list[dict[str, float]], target_fp: float) -> float:
    """Linear interpolation of recall on the monotonically sorted FROC curve."""
    pts = sorted((r["fp_per_min_per_cell"], r["recall"]) for r in froc if np.isfinite(r["recall"]))
    if not pts:
        return float("nan")
    if target_fp <= pts[0][0]:
        return float(pts[0][1])
    if target_fp >= pts[-1][0]:
        return float(pts[-1][1])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= target_fp <= x1:
            w = (target_fp - x0) / max(x1 - x0, 1e-12)
            return float(y0 + w * (y1 - y0))
    return float("nan")


def _stratify_ref_events(
    ref_events_table: list[dict[str, Any]],
    catalog: dict[str, Any],
    *,
    vs: int,
    ve: int,
) -> dict[str, dict[str, float]]:
    """Stratify by reference event duration (short vs long) and observed-frame hits.

    ZERO-hit events ALWAYS remain in the denominator; missed events are scored
    with hit=0 and pred_amp_adu_at_ref taken at the reference peak time.
    """
    durations = np.asarray([
        int(e["ref_peak"]) - int(catalog["events"][int(e["roi"])]["onsets"][
            int(np.searchsorted(np.asarray(catalog["events"][int(e["roi"])]["peaks"]), int(e["ref_peak"])))])
        for e in ref_events_table], dtype=np.float64)
    med_dur = float(np.median(durations)) if durations.size else 4.0
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e, dur in zip(ref_events_table, durations.tolist()):
        g_long = "long" if dur >= med_dur else "short"
        groups[f"duration_{g_long}"].append(e)
        hit = int(e["observed_frame_hit"])
        h_group = "same_frame" if hit >= 1 else "no_observed_frame"
        groups[f"obs_{h_group}"].append(e)
        groups["all_ref"].append(e)
    out: dict[str, dict[str, float]] = {}
    for name, es in groups.items():
        n = len(es)
        hits = sum(int(e["hit"]) for e in es)
        amps = [e["pred_amp_adu_at_ref"] / max(float(e["ref_amp_adu"]), 1e-6) for e in es if float(e["ref_amp_adu"]) > 1e-6]
        out[name] = {
            "n_ref": int(n), "n_hit": int(hits),
            "recall": float(hits / n) if n else float("nan"),
            "amp_ratio_med": float(np.median(amps)) if amps else float("nan"),
        }
    return out


def _eval_one_config(
    native: np.ndarray,
    degraded: np.ndarray,
    rois: np.ndarray,
    catalog: dict[str, Any],
    *,
    alloc: str,
    sigma_xy: float,
    sigma_t: float,
    interpolator: str,
    fps_hz: float,
    vs: int,
    ve: int,
    duration_min: float,
    do_diagnostics: bool,
    include_i0: bool = False,
    cache: dict[tuple[str, int], np.ndarray] | None = None,
    roi_weights: list[tuple[int, int, int, int, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate one (allocation, smoothing, interpolator) config; one row per start phase."""
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    from spur_mpm.v2.metrics.functional import extract_roi_traces
    from spur_mpm.v2.sampling import apply_mask, generate_mask, interpolate_sparse

    t_tot, h_rows, w_cols = degraded.shape
    cfg = ALLOCATIONS[alloc]
    rows: list[dict[str, Any]] = []
    for t0 in range(int(cfg["n_starts"])):
        layout = allocation_phase_rows(alloc, t_frames=t_tot, h_rows=h_rows, t0=t0, vs=vs, ve=ve)
        obs_t = layout["obs_t"]
        filled_shared = None
        if cache is not None:
            # Each start phase t0 has DIFFERENT acquired frames -> key by (alloc, t0).
            cache_key = (alloc, int(t0))
            if cache_key not in cache:
                fr_t0, mk_t0 = extract_acquired_frames(degraded, layout)
                cache[cache_key] = spatial_linear_fill(fr_t0, mk_t0)
            filled_shared = cache[cache_key]
        if filled_shared is not None:
            acq_dt_s = 1.0 / (float(fps_hz) / float(cfg["kt"]))
            tr_acq = roi_traces_after_gaussian(
                filled_shared, rois, sigma_xy=sigma_xy,
                sigma_t_frames=float(sigma_t) / acq_dt_s, roi_weights=roi_weights,
            )
            interp_tr = _interp_phase_traces(tr_acq, obs_t.astype(np.float64),
                                             np.arange(t_tot, dtype=np.float64), interpolator)
            tr = np.ascontiguousarray(interp_tr[:, vs:ve], dtype=np.float64)
        else:
            tr = reconstruct_phase_traces(
                degraded, rois, layout, sigma_xy=sigma_xy, sigma_t=sigma_t,
                fps_hz=fps_hz, interpolator=interpolator, vs=vs, ve=ve,
            )
        obs_hit = None
        if do_diagnostics:
            # Observed-frame hit indicator for each valid-window frame (acquired frame at that exact t)
            obs_hit = np.zeros(ve - vs, dtype=np.int64)
            in_win = obs_t[(obs_t >= vs) & (obs_t < ve)] - vs
            obs_hit[in_win] = 1
        sc = score_phase_traces(tr, catalog, fps_hz=fps_hz, duration_min=duration_min,
                                z_thresh_pred=Z_THRESH, do_diagnostics=do_diagnostics,
                                obs_hit=obs_hit)
        if do_diagnostics:
            sc["strata"] = _stratify_ref_events(sc.pop("_ref_events_table"), catalog, vs=vs, ve=ve)
            sc.pop("_dff", None)
            sc.pop("_pred_peaks_all", None)
        row: dict[str, Any] = {
            "alloc": alloc, "ky": layout["ky"], "kt": layout["kt"], "t0": int(t0),
            "sigma_xy": float(sigma_xy), "sigma_t": float(sigma_t),
            "sigma_t_frames": float(sigma_t) * (float(fps_hz) / float(layout["kt"])),
            "interpolator": interpolator,
            "full_window_lines": layout["full_window_lines"],
            "valid_window_lines": layout["valid_window_lines"],
            "n_acquired_frames": layout["n_acquired_frames"],
            "n_frame_switches": layout["n_frame_switches"],
            "mask_sha": layout["mask_sha"],
            **sc,
        }
        rows.append(row)
        if include_i0 and alloc == "P-C" and t0 == 0 and sigma_xy == 0.0 and sigma_t == 0.0 and interpolator == "linear":
            # I0_psis_st (spatio-temporal blend 0.5) in the same raw_roi0 domain
            spec = __import__("spur_mpm.v2.sampling", fromlist=["SamplingSpecV2"]).SamplingSpecV2(
                axes="TYX", pattern="psis", ky=4, kz=1, phase_y=0)
            mask = generate_mask(degraded.shape, spec, axis0_offset=0)
            st = fit_movie_obs_norm(degraded, obs_mask=mask, black_border=16)
            y_obs = np.where(mask, degraded, np.float32(0.0))
            n = np.clip((y_obs - float(st["offset"])) / max(float(st["scale"]), 1e-6), -0.2, 4.0).astype(np.float32)
            i0 = interpolate_sparse(n, mask, axes="TYX", temporal_blend=0.5)
            phys = i0 * float(st["scale"]) + float(st["offset"])
            tr_i0 = extract_roi_traces(phys, rois)[:, vs:ve]
            sc_i0 = score_phase_traces(tr_i0, catalog, fps_hz=fps_hz, duration_min=duration_min,
                                       z_thresh_pred=Z_THRESH, do_diagnostics=False)
            rows.append({
                "alloc": "I0_psis_st", "ky": 4, "kt": 1, "t0": 0,
                "sigma_xy": float(sigma_xy), "sigma_t": float(sigma_t), "sigma_t_frames": 0.0,
                "interpolator": "temporal_blend0.5",
                "full_window_lines": int(mask.sum()),
                "valid_window_lines": int(mask[vs:ve].sum()),
                "n_acquired_frames": int(t_tot), "n_frame_switches": int(t_tot - 1),
                "mask_sha": layout["mask_sha"],
                **sc_i0,
            })
    return rows


def _agg_rows(phase_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Equal-weight average over independent start phases (never average waveforms)."""
    metric_keys = [
        "event_f1", "precision", "recall", "tp", "fp", "fn", "n_ref", "n_pred",
        "fp_per_min_per_cell", "onset_lag_signed_ms", "onset_lag_abs_ms",
        "ref_peak_adu_err_med", "ref_peak_adu_err_iqr",
        "ref_peak_pct_err_med", "ref_peak_pct_err_iqr",
        "matched_peak_adu_err_med", "matched_peak_adu_err_iqr",
        "pearson_r", "f0_bias_adu_med", "neg_frac", "f0_floor_hit_rate",
        "sensitivity_f1_signed", "sensitivity_f1_raw_pix0",
        "null_f1_median", "null_f1_p95",
        "full_window_lines", "valid_window_lines", "n_acquired_frames", "n_frame_switches",
    ]
    out: dict[str, Any] = {}
    for k in metric_keys:
        vals = [float(r.get(k, float("nan"))) for r in phase_rows]
        fin = [v for v in vals if np.isfinite(v)]
        out[k] = float(np.mean(fin)) if fin else float("nan")
    f1s = [float(r["event_f1"]) for r in phase_rows if np.isfinite(float(r.get("event_f1", float("nan"))))]
    out["event_f1_min"] = float(min(f1s)) if f1s else float("nan")
    out["event_f1_max"] = float(max(f1s)) if f1s else float("nan")
    out["n_starts"] = len(phase_rows)
    out["mask_sha"] = phase_rows[0]["mask_sha"]
    froc_keys = sorted({float(p["z"]) for r in phase_rows for p in r.get("froc", [])})
    if froc_keys:
        out["froc"] = []
        for z in froc_keys:
            pts = [next((p for p in r.get("froc", []) if abs(float(p["z"]) - z) < 1e-9), None) for r in phase_rows]
            pts = [p for p in pts if p is not None]
            cnt = {k: float(np.mean([p[k] for p in pts])) for k in ("tp", "fp", "fn")}
            denom_n = cnt["tp"] + cnt["fn"]
            denom_p = cnt["tp"] + cnt["fp"]
            rec_hit = cnt["tp"] / denom_n if denom_n > 0 else float("nan")
            prec_hit = cnt["tp"] / denom_p if denom_p > 0 else float("nan")
            rec = dict(cnt)
            rec.update({
                "z": z,
                "precision": prec_hit,
                "recall": rec_hit,
                "event_f1": (2 * prec_hit * rec_hit / (prec_hit + rec_hit))
                            if np.isfinite(prec_hit) and np.isfinite(rec_hit) and (prec_hit + rec_hit) > 0 else float("nan"),
                "fp_per_min_per_cell": float(np.mean([p["fp_per_min_per_cell"] for p in pts])),
            })
            out["froc"].append(rec)
        out["recall_at_fp_1.5"] = _froc_recall_at_fp(out["froc"], 1.5)
        out["recall_at_fp_2.0"] = _froc_recall_at_fp(out["froc"], 2.0)
        out["recall_at_fp_3.0"] = _froc_recall_at_fp(out["froc"], 3.0)
    strata_keys = sorted({k for r in phase_rows for k in r.get("strata", {})})
    if strata_keys:
        out["strata"] = {}
        for sk in strata_keys:
            sp = [r["strata"][sk] for r in phase_rows if sk in r.get("strata", {})]
            out["strata"][sk] = {k: float(np.mean([float(x[k]) for x in sp if np.isfinite(float(x[k]))])) if any(np.isfinite(float(x[k])) for x in sp) else float("nan")
                                 for k in ("n_ref", "n_hit", "recall", "amp_ratio_med")}
    if not strata_keys and any("strata" in r for r in phase_rows):
        out["strata"] = {"all_ref": {"n_ref": 0.0, "n_hit": 0.0, "recall": float("nan"), "amp_ratio_med": float("nan")}}
    return out


def run_full_experiment(
    *,
    cache: Path = DEFAULT_CACHE,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_frames: int = DEFAULT_MAX_FRAMES,
    neural_pred_dir: Path | None = None,
    write_final: bool = True,
    movies: list[str] | None = None,
) -> dict[str, Any]:
    """Run the complete P-budget analytic experiment on CPU."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    from spur_mpm.v2.data.func_dataset import estimate_obs_noise_blind

    noise_stats = json.loads((cache / "noise_stats.json").read_text(encoding="utf-8"))
    entries = [("dev", DEV_MOVIE, max_frames)] + [("test", m, max_frames) for m in (movies or TEST_MOVIES)]
    per_phase_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    froc_rows: list[dict[str, Any]] = []
    strata_rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"movies": {}, "consistency": {}, "selected_params": {}, "neural_arms": 0}
    t_start = time.perf_counter()

    for split, sample_id, limit in entries:
        rec, movie_mmap, rois = _load_movie_entry(cache, sample_id)
        ns = noise_stats[sample_id]
        fps = float(rec["fps_hz"])
        h_rows, w_cols = int(movie_mmap.shape[1]), int(movie_mmap.shape[2])
        native = np.asarray(movie_mmap[: min(int(limit), int(movie_mmap.shape[0]))], dtype=np.float32)
        t_tot = int(native.shape[0])
        vs, ve = VALID_BOUNDARY, t_tot - VALID_BOUNDARY
        catalog = build_raw_adu_reference_catalog(native[vs:ve], rois, fps_hz=fps, z_thresh=Z_THRESH)
        duration_min = (ve - vs) / fps / 60.0
        short = ".".join(sample_id.split(".")[-2:])
        lab = LAB_OF.get(sample_id, str(rec.get("lab", "unknown")))
        meta["movies"][sample_id] = {
            "split": split, "short_name": short, "lab": lab, "fps_hz": fps,
            "T": t_tot, "H": h_rows, "W": w_cols, "valid": [vs, ve], "n_rois": int(rois.shape[0]),
            "n_ref_events": int(catalog["catalog_payload"]["n_events"]),
            "f0_floor": float(catalog["f0_floor"]), "catalog_sha256": catalog["catalog_sha256"],
            "alpha_adu": float(ns["alpha_adu"]), "read_var_adu": float(ns["read_var_adu"]),
            "dark_pedestal_b0": float(ns["dark_pedestal_b0"]),
        }
        print(f"[P] {split} {sample_id} T={t_tot} H={h_rows} W={w_cols} FPS={fps} "
              f"ROIs={rois.shape[0]} ref={catalog['catalog_payload']['n_events']} "
              f"floor={catalog['f0_floor']:.4f} sha={catalog['catalog_sha256'][:12]}", flush=True)

        for factor in PHOTON_FACTORS:
            degraded = _degrade_once(
                native, factor=factor, alpha_adu=float(ns["alpha_adu"]),
                read_var_adu=float(ns["read_var_adu"]),
                dark_b0=float(ns["dark_pedestal_b0"]), seed=NOISE_SEED,
            )
            # Blind noise estimate from the SAME degraded movie (no clean reference leakage)
            try:
                blind = estimate_obs_noise_blind(np.where(degraded > 0, degraded, 0.0))
            except Exception:
                blind = {}
            meta["movies"][sample_id][f"blind_{factor:g}x"] = {
                k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                for k, v in blind.items() if isinstance(v, (int, float, np.floating, str))
            }

            # Filled-frame cache keyed by (alloc, sigma_xy, sigma_t).  The same
            # spatial-fill frames serve both linear and PCHIP interpolation and
            # every diagnostic/consistency check.  Self-adjoint ROI weights turn
            # the 3D Gaussian into a compact ROI-local dot product (>10x faster,
            # exact to float32 precision).
            filled_cache: dict[tuple[str, int], np.ndarray] = {}
            roi_weights_cache: dict[float, list[tuple[int, int, int, int, np.ndarray]]] = {}

            def _get_roi_weights(sxy: float) -> list[tuple[int, int, int, int, np.ndarray]]:
                if sxy not in roi_weights_cache:
                    roi_weights_cache[sxy] = build_roi_adjoint_weights(rois, sigma_xy=sxy)
                return roi_weights_cache[sxy]

            def _get_filled(alloc_name: str, t0_phase: int = 0, sxy: float = 0.0, st: float = 0.0) -> np.ndarray:
                # Spatial linear fill depends ONLY on (allocation, start phase t0),
                # not on (sigma_xy, sigma_t); share the same filled array across the grid.
                key = (alloc_name, int(t0_phase))
                if key not in filled_cache:
                    layout0 = allocation_phase_rows(alloc_name, t_frames=t_tot, h_rows=h_rows,
                                                    t0=int(t0_phase), vs=vs, ve=ve)
                    frames0, mask0 = extract_acquired_frames(degraded, layout0)
                    filled_cache[key] = spatial_linear_fill(frames0, mask0)
                return filled_cache[key]

            dev_key = f"{split}|{sample_id}|{factor:g}"
            if split == "dev" and dev_key not in meta["selected_params"]:
                # Stage A: full 4x4 grid on dev linear interpolation (only dev 00.08)
                grid_scores: dict[tuple[str, float, float], float] = {}
                print(f"[P]   dev grid {factor:g}x ...", flush=True)
                for alloc in ALLOCATIONS:
                    for sxy in SIGMA_XY_GRID:
                        _get_roi_weights(sxy)
                    for sxy in SIGMA_XY_GRID:
                        for st in SIGMA_T_GRID:
                            _get_filled(alloc, 0, sxy, st)
                    for sxy in SIGMA_XY_GRID:
                        for st in SIGMA_T_GRID:
                            pr = _eval_one_config(
                                native, degraded, rois, catalog, alloc=alloc,
                                sigma_xy=sxy, sigma_t=st, interpolator="linear",
                                fps_hz=fps, vs=vs, ve=ve, duration_min=duration_min,
                                do_diagnostics=False, cache=filled_cache,
                                roi_weights=_get_roi_weights(sxy),
                            )
                            ag = _agg_rows(pr)
                            grid_scores[(alloc, sxy, st)] = float(ag["event_f1"])
                prim = [k for k in grid_scores if k[0] in PRIMARY_ALLOCS]
                best_equal = min(prim, key=lambda k: (-grid_scores[k], k[2], k[1]))
                best_per = {a: min((k for k in prim if k[0] == a), key=lambda k: (-grid_scores[k], k[2], k[1]))
                            for a in PRIMARY_ALLOCS}
                meta["selected_params"][dev_key] = {
                    "equal_budget_joint": {"sigma_xy": best_equal[1], "sigma_t": best_equal[2], "event_f1": grid_scores[best_equal]},
                    "per_snr": {a: {"sigma_xy": v[1], "sigma_t": v[2], "event_f1": grid_scores[v]} for a, v in best_per.items()},
                    "grid": {f"{a}|{sxy}|{st}": float(val) for (a, sxy, st), val in grid_scores.items()},
                }
                print(f"[P]   dev selected {factor:g}x joint={best_equal[1:]}/{grid_scores[best_equal]:.4f}", flush=True)

            dev_sel_key = f"dev|{DEV_MOVIE}|{factor:g}"
            sel = meta["selected_params"].get(dev_sel_key) if (split == "dev" or dev_sel_key in meta["selected_params"]) else None
            joint_params = (sel["equal_budget_joint"]["sigma_xy"], sel["equal_budget_joint"]["sigma_t"]) if sel else (0.8, 0.15)
            per_snr_params = ({a: (v["sigma_xy"], v["sigma_t"]) for a, v in sel["per_snr"].items()}
                              if sel else {a: (0.8, 0.15) for a in PRIMARY_ALLOCS})

            configs: list[tuple[str, str, float, float, str]] = []
            configs.append(("tier1_nosmooth", "P-A", 0.0, 0.0, "linear"))
            configs.append(("tier1_nosmooth", "P-A", 0.0, 0.0, "pchip"))
            configs.append(("tier1_nosmooth", "P-B", 0.0, 0.0, "linear"))
            configs.append(("tier1_nosmooth", "P-B", 0.0, 0.0, "pchip"))
            configs.append(("tier1_nosmooth", "P-C", 0.0, 0.0, "linear"))
            configs.append(("tier1_nosmooth", "P-C", 0.0, 0.0, "pchip"))
            for sxy, st in FIXED_PARAMS:
                tag = f"tier2_fixed_{sxy:g}px_{st:g}s"
                for a in PRIMARY_ALLOCS:
                    configs.append((tag, a, sxy, st, "linear"))
                configs.append((tag, "P-C", sxy, st, "pchip"))
            for a in PRIMARY_ALLOCS:
                configs.append(("tier3_dev_joint", a, joint_params[0], joint_params[1], "linear"))
                configs.append(("tier3_dev_joint", a, joint_params[0], joint_params[1], "pchip"))
            for a in PRIMARY_ALLOCS:
                sxy, st = per_snr_params[a]
                configs.append(("tier4_dev_per_snr_upper", a, sxy, st, "linear"))
                configs.append(("tier4_dev_per_snr_upper", a, sxy, st, "pchip"))
            configs.append(("sensitivity", "P-C-static", 0.8, 0.15, "linear"))
            configs.append(("sensitivity", "P-C-static", 1.4, 0.30, "linear"))

            diag_done = False
            for tier, alloc, sxy, st, interp in configs:
                do_diag = (
                    (tier == "tier1_nosmooth" and interp == "linear")
                    or (tier == "tier2_fixed_0.8px_0.15s" and interp == "linear")
                    or (tier == "tier3_dev_joint" and interp == "linear")
                    or (tier == "tier3_dev_joint" and interp == "pchip" and alloc == "P-C")
                )
                _get_filled(alloc, 0, sxy, st)
                pr = _eval_one_config(
                    native, degraded, rois, catalog, alloc=alloc,
                    sigma_xy=sxy, sigma_t=st, interpolator=interp,
                    fps_hz=fps, vs=vs, ve=ve, duration_min=duration_min,
                    do_diagnostics=do_diag, include_i0=do_diag, cache=filled_cache,
                    roi_weights=_get_roi_weights(sxy),
                )
                if do_diag:
                    diag_done = True
                # Separate the auxiliary I0_psis_st sensitivity row from the
                # primary allocation phases so it never contaminates the
                # equal-weight phase average of the main config.
                main_pr = [r for r in pr if r["alloc"] == alloc]
                extra_pr = [r for r in pr if r["alloc"] != alloc]
                ag = _agg_rows(main_pr)
                for r in main_pr:
                    r.update({"split": split, "sample_id": sample_id, "short_name": short,
                              "lab": lab, "photon_factor": f"{factor:g}x", "tier": tier,
                              "n_rois": int(rois.shape[0]), "fps_hz": fps})
                    per_phase_rows.append(r)
                for r in extra_pr:
                    r.update({"split": split, "sample_id": sample_id, "short_name": short,
                              "lab": lab, "photon_factor": f"{factor:g}x",
                              "tier": "sensitivity_i0_psis_st",
                              "n_rois": int(rois.shape[0]), "fps_hz": fps})
                    per_phase_rows.append(r)
                    ag_extra = _agg_rows([r])
                    rec_extra = {
                        "split": split, "sample_id": sample_id, "short_name": short, "lab": lab,
                        "photon_factor": f"{factor:g}x", "tier": "sensitivity_i0_psis_st",
                        "alloc": r["alloc"], "sigma_xy": 0.0, "sigma_t": 0.0,
                        "interpolator": r["interpolator"],
                        "n_rois": int(rois.shape[0]), "fps_hz": fps,
                        "catalog_sha256": catalog["catalog_sha256"],
                        **ag_extra,
                    }
                    paired_rows.append(rec_extra)
                rec_row = {
                    "split": split, "sample_id": sample_id, "short_name": short, "lab": lab,
                    "photon_factor": f"{factor:g}x", "tier": tier, "alloc": alloc,
                    "sigma_xy": sxy, "sigma_t": st, "interpolator": interp,
                    "n_rois": int(rois.shape[0]), "fps_hz": fps,
                    "catalog_sha256": catalog["catalog_sha256"],
                    **ag,
                }
                paired_rows.append(rec_row)
                if ag.get("froc"):
                    for p in ag["froc"]:
                        froc_rows.append({k: rec_row[k] for k in ("split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc", "sigma_xy", "sigma_t", "interpolator", "catalog_sha256")} | p)
                if ag.get("strata"):
                    for sk, sv in ag["strata"].items():
                        strata_rows.append({k: rec_row[k] for k in ("split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc", "sigma_xy", "sigma_t", "interpolator")} | {"stratum": sk, **sv})

            # Pixel-level linear / PCHIP consistency check on 02.01 (and dev)
            if sample_id in ("neurofinder.02.01", DEV_MOVIE):
                for alloc, sxy, st, interp in (
                    ("P-A", 0.0, 0.0, "linear"), ("P-A", 0.8, 0.15, "linear"),
                    ("P-B", 0.8, 0.15, "linear"), ("P-C", 0.8, 0.15, "linear"),
                    ("P-C", 0.8, 0.15, "pchip"),
                ):
                    layout = allocation_phase_rows(alloc, t_frames=t_tot, h_rows=h_rows, t0=0, vs=vs, ve=ve)
                    filled0 = _get_filled(alloc, 0, sxy, st)
                    acq_dt_s = 1.0 / (float(fps) / float(ALLOCATIONS[alloc]["kt"]))
                    denoised0 = separable_gaussian_denoise(
                        filled0, sigma_xy=sxy, sigma_t_frames=st / acq_dt_s)
                    chk = verify_pixel_vs_roi_interpolation(
                        degraded, rois, layout, vs=vs, ve=ve, sigma_xy=sxy, sigma_t=st,
                        fps_hz=fps, interpolator=interp, precomputed_denoised=denoised0,
                    )
                    meta["consistency"][f"{sample_id}|{factor:g}x|{alloc}|{sxy:g}|{st:g}|{interp}"] = chk

            # Optional Stage 2 neural predictions (strictly separated, never used for dev selection)
            if neural_pred_dir is not None:
                for alloc in ("P-A", "P-B", "P-C"):
                    tr = _neural_traces_from_dir(Path(neural_pred_dir), sample_id, factor, alloc, vs=vs, ve=ve)
                    if tr is None:
                        continue
                    sc = score_phase_traces(tr, catalog, fps_hz=fps, duration_min=duration_min,
                                            z_thresh_pred=Z_THRESH, do_diagnostics=True)
                    sc.pop("_ref_events_table", None)
                    sc.pop("_dff", None)
                    sc.pop("_pred_peaks_all", None)
                    paired_rows.append({
                        "split": split, "sample_id": sample_id, "short_name": short, "lab": lab,
                        "photon_factor": f"{factor:g}x", "tier": "stage2_neural", "alloc": alloc,
                        "sigma_xy": 0.0, "sigma_t": 0.0, "interpolator": "model",
                        "n_rois": int(rois.shape[0]), "fps_hz": fps,
                        "catalog_sha256": catalog["catalog_sha256"],
                        "n_starts": 1, "mask_sha": "", **sc,
                    })
                    meta["neural_arms"] += 1
            print(f"[P]   {factor:g}x done ({time.perf_counter() - t_start:.1f}s)", flush=True)

    result = {
        "per_phase_rows": per_phase_rows, "paired_rows": paired_rows,
        "froc_rows": froc_rows, "strata_rows": strata_rows, "meta": meta,
        "elapsed_s": time.perf_counter() - t_start,
    }
    meta["elapsed_s"] = result["elapsed_s"]
    if write_final:
        _write_outputs(Path(out_dir), result)
    return result


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
PER_PHASE_FIELDS = [
    "split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc",
    "ky", "kt", "t0", "sigma_xy", "sigma_t", "sigma_t_frames", "interpolator",
    "full_window_lines", "valid_window_lines", "n_acquired_frames", "n_frame_switches", "mask_sha",
    "n_rois", "fps_hz", "catalog_sha256",
    "event_f1", "event_f1_min", "event_f1_max", "precision", "recall", "tp", "fp", "fn",
    "n_ref", "n_pred", "fp_per_min_per_cell", "onset_lag_signed_ms", "onset_lag_abs_ms",
    "ref_peak_adu_err_med", "ref_peak_adu_err_iqr", "ref_peak_pct_err_med", "ref_peak_pct_err_iqr",
    "matched_peak_adu_err_med", "matched_peak_adu_err_iqr", "pearson_r",
    "f0_bias_adu_med", "neg_frac", "f0_floor_hit_rate",
    "sensitivity_f1_signed", "sensitivity_f1_raw_pix0", "null_f1_median", "null_f1_p95",
]


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k, "")) for k in fields})


def _f(v: Any, nd: int = 4) -> str:
    try:
        fv = float(v)
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "NA"
    except (TypeError, ValueError):
        return "NA"


def _mean(vals: list[Any]) -> float:
    a = []
    for v in vals:
        if v is None or v == "":
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            a.append(fv)
    return float(np.mean(a)) if a else float("nan")


def _write_outputs(out_dir: Path, result: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_phase = result["per_phase_rows"]
    paired = result["paired_rows"]
    meta = result["meta"]
    froc_rows = result["froc_rows"]
    strata_rows = result["strata_rows"]

    per_fields = PER_PHASE_FIELDS + ["stratum", "n_ref_stratum", "n_hit", "recall_stratum", "amp_ratio_med"]
    _write_csv(out_dir / "budget_per_phase.csv", per_fields, per_phase)
    paired_fields = [f for f in PER_PHASE_FIELDS if f not in ("ky", "kt", "t0", "sigma_t_frames")]
    paired_fields = ["tier", "split", "sample_id", "short_name", "lab", "photon_factor", "alloc",
                     "sigma_xy", "sigma_t", "interpolator", "n_starts", "n_rois", "fps_hz", "catalog_sha256",
                     "full_window_lines", "valid_window_lines", "n_acquired_frames", "n_frame_switches", "mask_sha",
                     "event_f1", "event_f1_min", "event_f1_max", "precision", "recall", "tp", "fp", "fn",
                     "n_ref", "n_pred", "fp_per_min_per_cell", "onset_lag_signed_ms", "onset_lag_abs_ms",
                     "ref_peak_adu_err_med", "ref_peak_adu_err_iqr", "ref_peak_pct_err_med", "ref_peak_pct_err_iqr",
                     "matched_peak_adu_err_med", "matched_peak_adu_err_iqr", "pearson_r",
                     "sensitivity_f1_signed", "sensitivity_f1_raw_pix0", "null_f1_median", "null_f1_p95",
                     "recall_at_fp_1.5", "recall_at_fp_2.0", "recall_at_fp_3.0"]
    _write_csv(out_dir / "budget_paired.csv", paired_fields, paired)
    _write_csv(out_dir / "budget_froc.csv",
               ["split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc",
                "sigma_xy", "sigma_t", "interpolator", "catalog_sha256", "z", "tp", "fp", "fn",
                "precision", "recall", "event_f1", "fp_per_min_per_cell"], froc_rows)
    _write_csv(out_dir / "budget_strata.csv",
               ["split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc",
                "sigma_xy", "sigma_t", "interpolator", "stratum", "n_ref", "n_hit", "recall", "amp_ratio_med"],
               strata_rows)

    # Paired differences per movie/tier/factor: C-A, B-A, C-B
    test_paired = [r for r in paired if r["split"] == "test"]
    test_keys = sorted({(r["photon_factor"], r["tier"], r["interpolator"]) for r in test_paired})
    diff_rows: list[dict[str, Any]] = []
    for fac, tier, interp in test_keys:
        for sid in TEST_MOVIES:
            sub = [r for r in test_paired if r["photon_factor"] == fac and r["tier"] == tier
                   and r["interpolator"] == interp and r["sample_id"] == sid]
            by = {r["alloc"]: r for r in sub}
            if not all(a in by for a in PRIMARY_ALLOCS):
                continue
            for name, a, b in (("C-A", "P-C", "P-A"), ("B-A", "P-B", "P-A"), ("C-B", "P-C", "P-B")):
                for m in ("event_f1", "precision", "recall", "fp_per_min_per_cell", "onset_lag_abs_ms", "pearson_r", "ref_peak_pct_err_med"):
                    diff_rows.append({
                        "photon_factor": fac, "tier": tier, "interpolator": interp,
                        "sample_id": sid, "short_name": ".".join(sid.split(".")[-2:]), "lab": LAB_OF.get(sid, ""),
                        "contrast": name, "alloc_hi": a, "alloc_lo": b, "metric": m,
                        "value_hi": by[a].get(m, float("nan")), "value_lo": by[b].get(m, float("nan")),
                        "delta": float(by[a].get(m, float("nan"))) - float(by[b].get(m, float("nan"))),
                    })
    _write_csv(out_dir / "budget_paired_diffs.csv",
               ["photon_factor", "tier", "interpolator", "sample_id", "short_name", "lab",
                "contrast", "alloc_hi", "alloc_lo", "metric", "value_hi", "value_lo", "delta"], diff_rows)
    (out_dir / "budget_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report(out_dir / "p_budget.md", result, diff_rows)


def _write_report(path: Path, result: dict[str, Any], diff_rows: list[dict[str, Any]]) -> None:
    paired = result["paired_rows"]
    per_phase = result["per_phase_rows"]
    meta = result["meta"]
    test = [r for r in paired if r["split"] == "test"]
    ext = [r for r in test if r["sample_id"] in EXTERNAL_LAB_MOVIES]

    L = [
        "# R6 P｜25% 等扫描行预算三点分配（`ky1kt4 / ky2kt2 / ky4kt1`）",
        "",
        "## 物理前提与范围（务必先读）",
        "",
        "- **同 6× 噪声等行数对应定驻留时间 / 多平面分时扫描（如 4 层 Z 栈轮扫）或 25% 占空比消隐，不是 4× 连续积分曝光**；后者每帧积分 4× 光子，单帧 SNR 提高 2×，与本回放不等价。",
        "- **`P-C (ky4,kt1)` 承担 4× 帧切换 / Y 回扫开销**；真实共振扫描仪上的有效帧率须扣除回扫、切行与空程。本实验是**同原生帧网格的行预算回放**，不宣称实机加速。",
        "- **零泄露**：每部录像每光子档先用 `simulate_low_photon_movie(seed=20261209)` 生成**同一份**退化录像，三种掩码只改观测位置；干净原片仅用于构建冻结 raw-ADU 参考目录与专家 ROI，绝不用于逐臂缩放（无 `native_scale`）。",
        "- **统一 `raw_roi0` 口径**：原始 ADU 零点（不减 `dark_b0`）→ 已采帧逐帧像素级空间线性填充 → 像素级 3D 可分离高斯 → 无偏有符号线性 ROI 平均 → 各自轨迹 `P20` 作 `F0` → 冻结参考目录共享下限 `f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))` → `ΔF/F = (trace - F0)/max(max(F0,0), f0_floor)`。`signed` 与 `raw_pix0` 仅作敏感性。P20 分位与无 ROI 泄露的像素级空间/时间插值可严格交换（见一致性验证）。",
        "- **逐起点独立**：`P-A` 4 起点、`P-B` 2 起点、`P-C` 1 起点；每起点在完整 `[0,1600)` 采帧、独立插值回完整时间轴、独立在 `[3,1597)` 评分，仅对指标取等权均值，**严禁先平均波形**。",
        "- **选参隔离**：全部平滑参数仅用 `00.08 [0,1600)` 开发片选；5 部测试片不参与任何参数选择。分 SNR 选参为「信噪比已知上限对照」。",
        "",
        "### 精确行数核账（每起点）",
        "",
        "| 录像 | H | 分配 | t0 | full_window_lines [0,T) | valid_window_lines [3,1597) | n_acquired_frames | n_frame_switches | mask_sha (前12位) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    seen_lines = set()
    for r in per_phase:
        if r.get("photon_factor") != "1x" or r.get("interpolator") != "linear":
            continue
        is_primary = r["tier"] == "tier2_fixed_0.8px_0.15s" and r["alloc"] in PRIMARY_ALLOCS
        is_static = (r["alloc"] == "P-C-static" and r.get("tier") == "sensitivity"
                     and abs(float(r.get("sigma_xy", -1)) - 0.8) < 1e-9)
        if not (is_primary or is_static):
            continue
        key = (r["sample_id"], r["alloc"], int(r["t0"]))
        if key in seen_lines:
            continue
        seen_lines.add(key)
        label = {"P-C": "P-C (psis)"}.get(r["alloc"], r["alloc"])
        L.append(f"| {r['short_name']} | {meta['movies'][r['sample_id']]['H']} | {label} | {int(float(r['t0']))} | "
                 f"{int(float(r['full_window_lines']))} | {int(float(r['valid_window_lines']))} | "
                 f"{int(float(r['n_acquired_frames']))} | {int(float(r['n_frame_switches']))} | {r['mask_sha'][:12]} |")
    L += ["",
          "行数核验：三种分配在 `H=512` 与 `H=498` 上全窗、有效窗扫描行数均精确相等（25%）；`P-B (ky2,kt2)` 按已采帧序号 `j%2` 轮换奇偶行，2 帧覆盖 100% 行。`P-C (psis)` 为 `[0,2,1,3]` 行相位轮换（`kt=1`，`n_frame_switches=T-1`），`P-C-static` 为固定首行相位敏感性对照（同一掩码行数、仅行相位固定）。",
          "",
          "### 线性插值可交换性与像素级 PCHIP 一致性验证",
          "",
          "| 录像 | 倍率 | 分配 | sigma_xy | sigma_t | 插值 | max abs diff (ADU) | max rel diff | 严格线性可交换 |",
          "|---|---|---|---:|---:|---|---:|---:|---|"]
    for k, v in meta["consistency"].items():
        parts = k.split("|")
        L.append(f"| {'.'.join(parts[0].split('.')[-2:])} | {parts[1]} | {parts[2]} | {parts[3]} | {parts[4]} | "
                 f"{parts[5]} | {v['max_abs_diff_adu']:.3e} | {v['max_rel_diff']:.3e} | {v['exact_commutative']} |")
    L += ["", "线性情况下像素级时间插值与 ROI 级时间插值误差为浮点精度量级（严格可交换），因此主流程先提取 ROI 轨迹再插值，提速 >10×；PCHIP 为非线性插值，其像素级 vs ROI 级差异如实列出。",
          "", "### 开发集 `00.08` 选参（仅此片）", ""]
    for fac in ("1x", "6x"):
        d = meta["selected_params"].get(f"dev|{DEV_MOVIE}|{float(fac.rstrip('x')):g}")
        if not d:
            continue
        L.append(f"- `{fac}` 等预算 1×/6× 联合选参：σ_xy={d['equal_budget_joint']['sigma_xy']} px, "
                 f"σ_t={d['equal_budget_joint']['sigma_t']} s (dev F1={d['equal_budget_joint']['event_f1']:.4f})；"
                 + "分 SNR 选参：" + ", ".join(f"{a}=({v['sigma_xy']}px,{v['sigma_t']}s,F1={v['event_f1']:.4f})" for a, v in d["per_snr"].items()))
    L += ["", "## 四档对照主结果（Event F1，5 测试片等权）", "",
          "| 倍率 | 对照档 | 插值 | P-A (ky1kt4) | P-B (ky2kt2) | P-C (ky4kt1) | 最优 | C−A | B−A | C−B |",
          "|---|---|---|---:|---:|---:|---|---:|---:|---:|"]
    tiers = [
        ("tier1_nosmooth", "无平滑 (0,0)"),
        ("tier2_fixed_0.8px_0.15s", "同参 (0.8px,0.15s)"),
        ("tier2_fixed_1.4px_0.3s", "同参 (1.4px,0.30s)"),
        ("tier3_dev_joint", "开发联合选参 (按臂同参)"),
        ("tier4_dev_per_snr_upper", "开发分 SNR 上限 (按臂独立)"),
    ]
    for fac in ("1x", "6x"):
        for tier, label in tiers:
            by = {}
            for a in PRIMARY_ALLOCS:
                sel = [r for r in test if r["photon_factor"] == fac and r["tier"] == tier and r["alloc"] == a and r["interpolator"] == "linear"]
                by[a] = _mean([r["event_f1"] for r in sel])
            best = max(by, key=lambda k: (by[k] if np.isfinite(by[k]) else -1))
            L.append(f"| {fac} | {label} | linear | {_f(by['P-A'])} | {_f(by['P-B'])} | {_f(by['P-C'])} | {best} | "
                     f"{by['P-C']-by['P-A']:+.4f} | {by['P-B']-by['P-A']:+.4f} | {by['P-C']-by['P-B']:+.4f} |")
    L += ["", "### 线性 vs PCHIP 插值对比与同口径 `I0_psis_st` / `P-C-static` 敏感性", ""]
    for fac in ("1x", "6x"):
        for tier in ("tier1_nosmooth", "tier2_fixed_0.8px_0.15s", "tier2_fixed_1.4px_0.3s", "tier3_dev_joint", "tier4_dev_per_snr_upper"):
            parts_txt = []
            for a in PRIMARY_ALLOCS:
                pc_p = [r for r in test if r["photon_factor"] == fac and r["tier"] == tier and r["alloc"] == a and r["interpolator"] == "pchip"]
                pc_l = [r for r in test if r["photon_factor"] == fac and r["tier"] == tier and r["alloc"] == a and r["interpolator"] == "linear"]
                if not pc_p:
                    continue
                parts_txt.append(f"{a}: linear={_f(_mean([r.get('event_f1', float('nan')) for r in pc_l]))}, "
                                 f"PCHIP={_f(_mean([r.get('event_f1', float('nan')) for r in pc_p]))}")
            if parts_txt:
                L.append(f"- `{fac}` `{tier}` — " + "; ".join(parts_txt))
    for fac in ("1x", "6x"):
        i0 = [r for r in test if r["photon_factor"] == fac and r["alloc"] == "I0_psis_st"]
        st = [r for r in test if r["photon_factor"] == fac and r["alloc"] == "P-C-static"]
        if i0:
            L.append(f"- `{fac}` `I0_psis_st` (时空混合 0.5, raw_roi0 同口径): Event F1={_f(_mean([r.get('event_f1', float('nan')) for r in i0]))}")
        if st:
            L.append(f"- `{fac}` `P-C-static` (0.8px,0.15s / 1.4px,0.30s): Event F1="
                     + " / ".join(_f(_mean([r.get("event_f1", float("nan")) for r in st if r["sigma_xy"] == sxy])) for sxy in (0.8, 1.4)))

    L += ["", "## 逐片配对差 `C−A` / `B−A` / `C−B`（Event F1，含 5 片均值/4 外片/4 室等权/3 外室等权/最差片）", ""]
    summary_tiers = [("tier1_nosmooth", "linear"), ("tier2_fixed_0.8px_0.15s", "linear"),
                     ("tier2_fixed_1.4px_0.3s", "linear"),
                     ("tier3_dev_joint", "linear"), ("tier4_dev_per_snr_upper", "linear")]
    for fac in ("1x", "6x"):
        for tier, interp in summary_tiers:
            L += [f"### `{fac}` · `{tier}` · {interp}", "",
                  "| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
            for contrast in ("C-A", "B-A", "C-B"):
                per_movie = []
                for sid in TEST_MOVIES:
                    d = [x["delta"] for x in diff_rows if x["photon_factor"] == fac and x["tier"] == tier
                         and x["interpolator"] == interp and x["contrast"] == contrast
                         and x["sample_id"] == sid and x["metric"] == "event_f1"]
                    per_movie.append(d[0] if d else float("nan"))
                m5 = _mean(per_movie)
                m_ext = _mean(per_movie[1:])
                # 4 labs equal weight: Svoboda, Hausser(01.00/01.01 avg), Losonczy, Harvey
                m_4lab = _mean([per_movie[0], _mean(per_movie[1:3]), per_movie[3], per_movie[4]])
                m_3ext_lab = _mean([_mean(per_movie[1:3]), per_movie[3], per_movie[4]])
                worst = min((v for v in per_movie if np.isfinite(v)), default=float("nan"))
                L.append(f"| {contrast} | " + " | ".join(_f(v) for v in per_movie)
                         + f" | {_f(m5)} | {_f(m_ext)} | {_f(m_4lab)} | {_f(m_3ext_lab)} | {_f(worst)} |")
            L.append("")

    L += ["## 完整指标汇总（5 测试片等权，`tier3_dev_joint` linear；`P-C-static` 按固定参数分列，`I0_psis_st` 为同口径时空混合对照）", "",
          "| 倍率 | 分配 | F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | 全参考 ADU 峰高中位偏差 | 全参考峰高偏差中位% | Pearson r | 31 移位 null F1 中位 / P95 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for fac in ("1x", "6x"):
        arm_entries = []
        for a in ("P-A", "P-B", "P-C"):
            arm_entries.append((a, [r for r in test if r["photon_factor"] == fac
                                    and r["tier"] == "tier3_dev_joint"
                                    and r["alloc"] == a and r["interpolator"] == "linear"]))
        for sxy, st, lbl in ((0.8, 0.15, "P-C-static (0.8px,0.15s)"), (1.4, 0.30, "P-C-static (1.4px,0.30s)")):
            arm_entries.append((lbl, [r for r in test if r["photon_factor"] == fac
                                      and r["alloc"] == "P-C-static"
                                      and abs(float(r["sigma_xy"]) - sxy) < 1e-9
                                      and abs(float(r["sigma_t"]) - st) < 1e-9]))
        arm_entries.append(("I0_psis_st", [r for r in test if r["photon_factor"] == fac
                                           and r["alloc"] == "I0_psis_st"]))
        for a, sel in arm_entries:
            if not sel:
                continue
            L.append(f"| {fac} | {a} | {_f(_mean([r.get('event_f1', float('nan')) for r in sel]))} | "
                     + " | ".join(_f(_mean([r.get(k, float("nan")) for r in sel])) for k in (
                         "precision", "recall", "fp_per_min_per_cell", "onset_lag_abs_ms",
                         "ref_peak_adu_err_med", "ref_peak_pct_err_med", "pearson_r"))
                     + f" | {_f(_mean([r.get('null_f1_median', float('nan')) for r in sel]))} / {_f(_mean([r.get('null_f1_p95', float('nan')) for r in sel]))} |")

    L += ["", "注：`P-C-static` 与 `I0_psis_st` 为敏感性对照臂，不参与正式 FROC / 31 移位 null / 分层诊断（表中显示 NA）；正式三臂 `P-A/P-B/P-C` 的上述诊断均已在 `tier3_dev_joint` linear 上计算。", ""]
    L += ["", "### 固定 z 网格 FROC（Recall @ FP/min/cell = 1.5 / 2.0 / 3.0，19 点 z=1.5..6.0 步 0.25）", "",
          "| 倍率 | 分配 | Recall@1.5 | Recall@2.0 | Recall@3.0 |", "|---|---|---:|---:|---:|"]
    for fac in ("1x", "6x"):
        for a in PRIMARY_ALLOCS:
            sel = [r for r in test if r["photon_factor"] == fac and r["tier"] == "tier3_dev_joint"
                   and r["alloc"] == a and r["interpolator"] == "linear"]
            if sel:
                L.append(f"| {fac} | {a} | " + " | ".join(_f(_mean([r.get(k, float("nan")) for r in sel])) for k in (
                    "recall_at_fp_1.5", "recall_at_fp_2.0", "recall_at_fp_3.0")) + " |")

    L += ["", "### 分层统计（按参考事件时程与观测帧命中；0 命中事件保留分母）", "",
          "| 倍率 | 分配 | 层 | n_ref | n_hit | recall | amp_ratio_med |", "|---|---|---|---:|---:|---:|---:|"]
    strata_rows = result["strata_rows"]
    for fac in ("1x", "6x"):
        for a in PRIMARY_ALLOCS:
            sel = [r for r in strata_rows if r["photon_factor"] == fac and r["tier"] == "tier3_dev_joint"
                   and r["alloc"] == a and r["interpolator"] == "linear"]
            if a not in PRIMARY_ALLOCS:
                continue
            for sk in ("all_ref", "duration_short", "duration_long", "obs_same_frame", "obs_no_observed_frame"):
                ss = [r for r in sel if r["stratum"] == sk]
                if ss:
                    L.append(f"| {fac} | {a} | {sk} | {_f(_mean([r['n_ref'] for r in ss]), 1)} | "
                             f"{_f(_mean([r['n_hit'] for r in ss]), 1)} | {_f(_mean([r['recall'] for r in ss]))} | "
                             f"{_f(_mean([r['amp_ratio_med'] for r in ss]))} |")

    L += ["", "## 已知边界与负结果", "",
          "- 解析臂在 `P-A` 的实采帧率为 `fps/4`（`1.69–2.0 Hz`），故 `sigma_t=0.15 s` 仅约 `0.25–0.30` 帧、平滑几乎无效；已扩网格至 `0.50 s` 并全报四档对照。",
          "- 31 移位循环错时负对照给出同片预测事件的多普勒零分布；若主 F1 与 null P95 接近，说明该片信号近随机，应如实保留负结果。",
          "- `P-B` 的奇偶行轮换由已采帧 `j%2` 驱动；若实机扫描控制器仅支持固定首行相位（`static`），见 `P-C-static` 敏感性行。",
          f"- Stage 2 神经预测接口 `--neural-pred-dir` 已就绪，本次解析实验接入臂数={meta['neural_arms']}（尚无神经预测缓存，正式结果待 Stage 2 产出后同口径复跑）。",
          f"- 全实验 CPU 耗时 {result['elapsed_s']:.1f} s；固定噪声种子 {NOISE_SEED}；完整逐起点数据见 `budget_per_phase.csv`，配对汇总见 `budget_paired.csv`，FROC 见 `budget_froc.csv`，分层见 `budget_strata.csv`，配对差见 `budget_paired_diffs.csv`，元数据与选参网格见 `budget_meta.json`。",
          ""]
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"[P] wrote outputs to {path.parent}", flush=True)


_NUMERIC_RE = __import__("re").compile(r"^[+-]?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$|^[+-]?\.\d+(?:[eE][+-]?\d+)?$|^nan$|^inf$|^-inf$")


def _cast_csv_value(v: str) -> Any:
    """Cast numeric CSV cells but keep zero-padded identifiers like ``00.08`` as strings."""
    if v == "":
        return float("nan")
    if _NUMERIC_RE.match(v.strip().lower()):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def rebuild_report_from_csv(out_dir: Path) -> None:
    """Regenerate ``p_budget.md`` from the saved CSVs + ``budget_meta.json`` (no recompute)."""
    out_dir = Path(out_dir)
    def _load(name: str) -> list[dict[str, Any]]:
        with (out_dir / name).open(encoding="utf-8", newline="") as fh:
            return [{k: _cast_csv_value(v) for k, v in row.items()} for row in csv.DictReader(fh)]
    paired = _load("budget_paired.csv")
    per_phase = _load("budget_per_phase.csv")
    strata = _load("budget_strata.csv")
    meta = json.loads((out_dir / "budget_meta.json").read_text(encoding="utf-8"))
    test_paired = [r for r in paired if r["split"] == "test"]
    test_keys = sorted({(r["photon_factor"], r["tier"], r["interpolator"]) for r in test_paired})
    diff_rows: list[dict[str, Any]] = []
    for fac, tier, interp in test_keys:
        for sid in TEST_MOVIES:
            sub = [r for r in test_paired if r["photon_factor"] == fac and r["tier"] == tier
                   and r["interpolator"] == interp and r["sample_id"] == sid]
            by = {r["alloc"]: r for r in sub}
            if not all(a in by for a in PRIMARY_ALLOCS):
                continue
            for name, a, b in (("C-A", "P-C", "P-A"), ("B-A", "P-B", "P-A"), ("C-B", "P-C", "P-B")):
                for m in ("event_f1", "precision", "recall", "fp_per_min_per_cell", "onset_lag_abs_ms", "pearson_r", "ref_peak_pct_err_med"):
                    diff_rows.append({
                        "photon_factor": fac, "tier": tier, "interpolator": interp,
                        "sample_id": sid, "short_name": ".".join(sid.split(".")[-2:]), "lab": LAB_OF.get(sid, ""),
                        "contrast": name, "alloc_hi": a, "alloc_lo": b, "metric": m,
                        "value_hi": by[a].get(m, float("nan")), "value_lo": by[b].get(m, float("nan")),
                        "delta": float(by[a].get(m, float("nan"))) - float(by[b].get(m, float("nan"))),
                    })
    result = {
        "paired_rows": paired, "per_phase_rows": per_phase, "strata_rows": strata,
        "meta": meta, "elapsed_s": float(meta.get("elapsed_s", 0.0)),
    }
    _write_report(out_dir / "p_budget.md", result, diff_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="R6 P equal-line-budget analytic experiment (CPU only)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--neural-pred-dir", type=Path, default=None,
                        help="Optional Stage 2 neural prediction cache directory (never used for param selection)")
    parser.add_argument("--dry-run", action="store_true", help="Do not write output files")
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild p_budget.md from existing CSVs + budget_meta.json without recomputing")
    parser.add_argument("--movies", nargs="*", default=None, help="Override test movie subset")
    args = parser.parse_args()
    if args.report_only:
        rebuild_report_from_csv(args.out_dir)
        return 0
    run_full_experiment(cache=args.cache, out_dir=args.out_dir, max_frames=args.max_frames,
                        neural_pred_dir=args.neural_pred_dir, write_final=not args.dry_run, movies=args.movies)
    return 0


if __name__ == "__main__":
    sys.exit(main())
