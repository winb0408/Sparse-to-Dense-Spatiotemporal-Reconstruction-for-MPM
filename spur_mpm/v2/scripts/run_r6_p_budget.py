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

The analytic arms and the Stage-2 neural arms are scored against the SAME
frozen raw-ADU reference catalog (``catalogs/<sample>__frames_0_1600__z3.json``)
on the SAME ``[3, 1597)`` valid window with the SAME Q1 ``raw_roi0`` scoring
function; catalog SHA256, ``n_ref`` and ``f0_floor`` are asserted identical
across analytic and neural rows before any CSV is written.

Pipeline on acquired frames only (zero ROI leakage):
  1. per-frame pixel-wise spatial linear interpolation of unobserved Y rows;
  2. pixel-wise separable 3D Gaussian denoising on the acquired-frame sequence
     (sigma_t converted from seconds using the ACTUAL acquired frame rate);
  3. unbiased signed linear ROI averaging (raw ADU zero point, no dark_b0);
  4. linear or PCHIP temporal interpolation of ROI traces back to [3,1597).

Step 4 (linear) commutes EXACTLY with unbiased ROI averaging without pixel-wise
non-negativity, giving >10x speed-up; an in-script check on ``02.01`` / ``00.08``
verifies pixel-level linear vs ROI-level equivalence and pixel-level PCHIP
agreement on ``P-A`` / ``P-B`` (``P-C`` observes every frame, kt=1, so PCHIP is
the identity there and is not exercised).

Scoring matches R6 Q1 ``raw_roi0``: per-trace P20 as F0, shared frozen-catalog
floor ``f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))``,
``dF/F = (trace - F0) / max(max(F0,0), f0_floor)``; ``signed`` and ``raw_pix0``
recorded as sensitivity only.  The 31-shift circular null control pools
(TP, FP, FN) over ALL ROIs per shift before computing each shift's movie-level
F1, then reports the median / P95 over the 31 shifts.

Usage (CPU-only):
    env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 taskset -c 0-15 \\
        python -m spur_mpm.v2.scripts.run_r6_p_budget --workers 10 \\
            --out-dir reports/v2/r6_20261228 \\
            --neural-pred-dir /ssd2/wjb/SPUR_MPM_v2_ssd2/r6_pred_cache_20261228/ky4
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
from concurrent.futures import ProcessPoolExecutor, as_completed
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

PRIMARY_TIER = "tier4_dev_per_arm_per_snr"
TIER1 = "tier1_nosmooth"
TIER2_PARAMS = ((0.8, 0.15, "tier2_fixed_0.8px_0.15s"), (1.4, 0.30, "tier2_fixed_1.4px_0.3s"))
TIER3 = "tier3_dev_joint_pooled"
TIER3B = "tier3b_dev_per_snr_shared"
DIAG_TIERS = (TIER1, TIER3, PRIMARY_TIER)
NEURAL_TIER = "stage2_neural"
DIFF_METRICS = ("event_f1", "precision", "recall", "fp_per_min_per_cell",
                "onset_lag_abs_ms", "pearson_r", "ref_peak_pct_err_med")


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
    # Every acquired frame transition is a frame switch (including P-A, ky=1:
    # 400 acquired frames -> 399 switches; P-B 800 -> 799; P-C 1600 -> 1599).
    n_switches = int(max(0, obs_t.size - 1))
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
    full_rows = layout.get("pattern") == "full"
    if full_rows:
        out[:] = movie[obs_t]
        mask[:] = True
        return out, mask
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
        wgt = np.where(hi > lo, wgt, np.float32(0.0))
        v = frames[j]
        out[j] = (1.0 - wgt[:, None]) * v[obs[lo], :] + wgt[:, None] * v[obs[hi], :]
    return out


def _spatial_gaussian_tiled(arr: np.ndarray, sigma_xy: float, *, pad: int = 10, tile: int = 160) -> np.ndarray:
    """Exact reflect-boundary 2D Gaussian, tiled over (Y, X) with an 8-sigma halo."""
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
    """Exact reflect-boundary Gaussian along axis 0 via transpose to fastest axis."""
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
    """Precompute compact adjoint spatial weights ``G_xy(1_ROI / |ROI|)`` per ROI."""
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
    """EXACT self-adjoint computation of ``extract_roi_traces(3D_gaussian(filled), rois)``."""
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
    acq_dt_s = 1.0 / (float(fps_hz) / float(layout["kt"]))
    sigma_t_frames = float(sigma_t) / acq_dt_s
    tr_acq = roi_traces_after_gaussian(filled, rois, sigma_xy=sigma_xy, sigma_t_frames=sigma_t_frames)
    full_t = np.arange(degraded_movie.shape[0], dtype=np.float64)
    interp_tr = _interp_phase_traces(tr_acq, layout["obs_t"].astype(np.float64), full_t, interpolator)
    return np.ascontiguousarray(interp_tr[:, vs:ve], dtype=np.float64)


# ---------------------------------------------------------------------------
# Unified raw_roi0 scoring & full diagnostics
# ---------------------------------------------------------------------------
def _dff_raw_roi0(tr: np.ndarray, catalog: dict[str, Any], *, f0_floor: float | None = None) -> np.ndarray:
    """R6 Q1 ``raw_roi0``: ROI-level non-negative clamp, P20 F0, shared frozen floor."""
    floor = float(catalog["f0_floor"]) if f0_floor is None else float(f0_floor)
    tr = np.maximum(np.asarray(tr, dtype=np.float64), 0.0)
    f0 = np.percentile(tr, 20.0, axis=-1)
    denom = np.maximum(np.maximum(f0, 0.0), floor)
    return (tr - f0[:, None]) / denom[:, None]


def _dff_signed(tr: np.ndarray, f0_floor: float) -> np.ndarray:
    """Sensitivity: fully signed trace (no clamp), same F0/floor rule as Q1 ``signed``."""
    tr = np.asarray(tr, dtype=np.float64)
    f0 = np.percentile(tr, 20.0, axis=-1)
    denom = np.maximum(np.maximum(f0, 0.0), float(f0_floor))
    return (tr - f0[:, None]) / denom[:, None]


def _dff_raw_pix0(pix0_tr: np.ndarray, catalog: dict[str, Any], *, f0_floor: float | None = None) -> np.ndarray:
    """Sensitivity: TRUE per-pixel non-negative clamp, then unbiased ROI mean.

    ``pix0_tr`` must be ``mean_{p in ROI}(max(F_pix, 0))`` (per-pixel clamp at
    the physical ADU pixel level), NOT the ROI-level clamp of ``raw_roi0``.
    """
    floor = float(catalog["f0_floor"]) if f0_floor is None else float(f0_floor)
    tr = np.maximum(np.asarray(pix0_tr, dtype=np.float64), 0.0)
    f0 = np.percentile(tr, 20.0, axis=-1)
    denom = np.maximum(np.maximum(f0, 0.0), floor)
    return (tr - f0[:, None]) / denom[:, None]


def _circular_shift_events(peaks: np.ndarray, onsets: np.ndarray, n_shifts: int, t_len: int) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for s in range(1, n_shifts + 1):
        shift = int(round(s * t_len / (n_shifts + 1)))
        out.append(((peaks + shift) % t_len, (onsets + shift) % t_len))
    return out


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    if prec is not None and rec is not None:
        return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    if prec is not None or rec is not None:
        return 0.0
    return float("nan")


def _pooled_null_shift_f1(
    pred_peaks_all: list[np.ndarray],
    catalog: dict[str, Any],
    *,
    t_len: int,
    tol: int,
    n_shifts: int = N_CIRCULAR_SHIFTS,
) -> dict[str, float]:
    """31-shift circular null: pool (TP, FP, FN) over ALL ROIs per shift.

    For each shift ``s in 1..n_shifts`` every ROI's predicted peaks are shifted
    circularly by ``round(s*T/(n_shifts+1))``; matching counts are accumulated
    across ALL ROIs FIRST, giving ONE movie-level F1 per shift.  The reported
    null median / P95 are taken over those ``n_shifts`` movie-level F1 values
    (never mixing per-ROI F1s).
    """
    from spur_mpm.v2.metrics.functional import match_events_optimal

    events = catalog["events"]
    k_rois = len(events)
    n_ref_total = int(sum(len(ev.get("peaks", [])) for ev in events))
    if n_ref_total == 0 or t_len <= 1 or n_shifts <= 0:
        return {"null_f1_median": float("nan"), "null_f1_p95": float("nan"),
                "null_f1_mean": float("nan"), "null_f1_n_shifts": 0}
    f1s: list[float] = []
    for s in range(1, int(n_shifts) + 1):
        shift = int(round(float(s) * float(t_len) / float(n_shifts + 1))) % t_len
        if shift == 0:
            continue
        tp_s = fp_s = fn_s = 0
        for k in range(k_rois):
            g_peaks = np.asarray(events[k].get("peaks", []), dtype=np.int64)
            pk = np.asarray(pred_peaks_all[k] if k < len(pred_peaks_all) else [], dtype=np.int64)
            if pk.size:
                pk = np.sort((pk + shift) % t_len)
            m = match_events_optimal(g_peaks, pk, tol_frames=int(tol), matcher="optimal")
            tp_s += int(m["tp"]); fp_s += int(m["fp"]); fn_s += int(m["fn"])
        f1s.append(_f1_from_counts(tp_s, fp_s, fn_s))
    arr = np.asarray([v for v in f1s if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"null_f1_median": float("nan"), "null_f1_p95": float("nan"),
                "null_f1_mean": float("nan"), "null_f1_n_shifts": 0}
    return {
        "null_f1_median": float(np.median(arr)),
        "null_f1_p95": float(np.percentile(arr, 95.0)),
        "null_f1_mean": float(np.mean(arr)),
        "null_f1_n_shifts": int(arr.size),
    }


def score_phase_traces(
    pred_roi: np.ndarray,
    catalog: dict[str, Any],
    *,
    fps_hz: float,
    duration_min: float,
    z_thresh_pred: float = Z_THRESH,
    do_diagnostics: bool = True,
    obs_hit: np.ndarray | None = None,
    pix0_roi: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one start phase with R6 Q1 ``raw_roi0`` and full diagnostics.

    ``pred_roi`` is the UNCLAMPED unbiased signed ROI mean in raw ADU.  The
    primary ``raw_roi0`` score clamps at the ROI-trace level.  ``pix0_roi`` (if
    given) is the true per-pixel-clamped ROI mean used only for the
    ``raw_pix0`` sensitivity.
    """
    from spur_mpm.v2.metrics.functional import (
        _r6_peak_amp_at,
        detect_calcium_transients,
        detect_catalog_events,
        match_events_optimal,
    )

    p = np.asarray(pred_roi, dtype=np.float64)
    g = np.asarray(catalog["traces"], dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != reference shape {g.shape}")
    f0_floor = float(catalog["f0_floor"])
    tr_clamped = np.maximum(p, 0.0)            # ROI-level non-negative clamp (raw_roi0)
    dff = _dff_raw_roi0(p, catalog)
    dff_signed = _dff_signed(p, f0_floor)
    if pix0_roi is not None:
        dff_pix0 = _dff_raw_pix0(np.asarray(pix0_roi, dtype=np.float64), catalog)
        raw_pix0_pixel_level = True
    else:
        # No pixel-level movie supplied (unit tests / non-diagnostic calls).
        dff_pix0 = _dff_raw_pix0(tr_clamped, catalog)
        raw_pix0_pixel_level = False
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
    pred_peaks_all: list[np.ndarray] = []
    pred_onsets_all: list[np.ndarray] = []

    for k in range(k_rois):
        pk = dff[k]
        g_pk_dff = g[k]
        raw_pk = tr_clamped[k]
        f0_pred = float(np.percentile(raw_pk, 20.0))
        f0_ref = float(catalog["f0_ref"][k])
        f0_bias_adu.append(f0_pred - f0_ref)
        neg_frac.append(float(np.mean(p[k] < 0.0)))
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
            # Local peak height with the SAME pre-onset baseline window
            # [onset-5, onset) and mean rule as metrics/functional.py:840-854.
            ref_amp, _, _ = _r6_peak_amp_at(g_pk_dff, f0_ref, int(g_pk), g_onset, 5)
            pred_amp_at_ref, _, _ = _r6_peak_amp_at(raw_pk, f0_pred, int(g_pk), g_onset, 5)
            if ref_amp > 1e-6:
                ref_peak_adu_errs.append(pred_amp_at_ref - ref_amp)
                ref_peak_pct_errs.append((pred_amp_at_ref - ref_amp) / ref_amp * 100.0)
            pi = g2p.get(gi)
            matched_amp = None
            if pi is not None:
                p_pk = int(p_peaks[pi])
                p_on = int(p_onsets[pi])
                matched_amp, _, _ = _r6_peak_amp_at(raw_pk, f0_pred, p_pk, p_on, 5)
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
        "f0_floor": float(f0_floor),
        "raw_pix0_pixel_level": bool(raw_pix0_pixel_level),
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
        # Fixed-z FROC curve (19 points)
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
        out.update(_pooled_null_shift_f1(pred_peaks_all, catalog, t_len=t_len, tol=tol))
        out["_ref_events_table"] = ref_events_table
        out["_dff"] = dff
        out["_pred_peaks_all"] = pred_peaks_all
    return out


# ---------------------------------------------------------------------------
# Pixel-level linear / PCHIP equivalence check (ROI pixel union only)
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

    The pixel-level check is evaluated on the UNION OF ALL ROI PIXELS only
    (exact, since ROI means only read those pixels), keeping PCHIP tractable.
    Linear interpolation commutes EXACTLY with unbiased ROI averaging.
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

    masks = np.asarray(rois, dtype=bool)
    if masks.ndim == 2:
        masks = masks[None, ...]
    pix = np.zeros((h, w), dtype=bool)
    for m in masks:
        pix |= m
    ys, xs = np.nonzero(pix)
    sub = np.ascontiguousarray(denoised[:, ys, xs])  # (n_acq, n_pix)
    pix_index = -np.ones(h * w, dtype=np.int64)
    pix_index[ys * w + xs] = np.arange(ys.size, dtype=np.int64)
    if interpolator == "linear":
        lo_t = np.clip(np.searchsorted(obs_t, full_t, side="right") - 1, 0, obs_t.size - 1)
        hi_t = np.clip(lo_t + 1, 0, obs_t.size - 1)
        wt = ((full_t - obs_t[lo_t]) / np.maximum(obs_t[hi_t] - obs_t[lo_t], 1.0)).astype(np.float32)
        wt = np.where(hi_t > lo_t, wt, np.float32(0.0))
        filled_sub = (1.0 - wt[:, None]) * sub[lo_t] + wt[:, None] * sub[hi_t]
    elif interpolator == "pchip":
        inside = (full_t >= obs_t[0]) & (full_t <= obs_t[-1])
        filled_sub = np.empty((t_tot, ys.size), dtype=np.float64)
        pchip = PchipInterpolator(obs_t, sub.astype(np.float64), axis=0)
        if inside.any():
            filled_sub[inside] = pchip(full_t[inside])
        filled_sub[full_t < obs_t[0]] = sub[0]
        filled_sub[full_t > obs_t[-1]] = sub[-1]
    else:
        raise ValueError(f"Unknown interpolator {interpolator!r}")
    pixel_level = np.zeros_like(roi_level)
    for k, m in enumerate(masks):
        flat = np.flatnonzero(m.ravel())
        loc = pix_index[flat]
        loc = loc[loc >= 0]
        if loc.size:
            pixel_level[k] = filled_sub[vs:ve][:, loc].astype(np.float64).mean(axis=-1)
    max_abs = float(np.max(np.abs(pixel_level - roi_level)))
    max_rel = float(max_abs / max(np.max(np.abs(roi_level)), 1e-9))
    return {"max_abs_diff_adu": max_abs, "max_rel_diff": max_rel,
            "exact_commutative": bool(interpolator == "linear" and max_rel < 1e-6)}


# ---------------------------------------------------------------------------
# Data loading and orchestration
# ---------------------------------------------------------------------------
def _load_frozen_catalog(native_window: np.ndarray, rois: np.ndarray, *, fps_hz: float,
                         sample_id: str, catalog_dir: Path) -> dict[str, Any]:
    """Build raw traces but use the EXACT frozen R6 catalog identity & events.

    Events are translated from full-video frame coordinates into the
    ``[VALID_BOUNDARY, T-VALID_BOUNDARY)`` scoring window.  ``f0_ref``, ``dff``,
    ``f0_floor``, ``min_distance_frames``, ``tol_frames`` and ``catalog_sha256``
    come from the frozen catalog file so analytic and neural arms share one
    identical reference.
    """
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    candidates = sorted(Path(catalog_dir).glob(f"{sample_id}__frames_*__z3.json"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected one frozen catalog for {sample_id} in {catalog_dir}; found {len(candidates)}")
    frozen = json.loads(candidates[0].read_text(encoding="utf-8"))
    payload = frozen["catalog_payload"]
    if int(payload["n_rois"]) != int(rois.shape[0]) or abs(float(payload["fps_hz"]) - float(fps_hz)) > 1e-9:
        raise ValueError(f"frozen catalog metadata mismatch for {sample_id}")
    cat = build_raw_adu_reference_catalog(native_window, rois, fps_hz=fps_hz, z_thresh=Z_THRESH)
    n_win = int(native_window.shape[0])
    events = []
    for idx, e in enumerate(payload["events"]):
        peaks = np.asarray(e.get("peaks", []), dtype=np.int64)
        onsets = np.asarray(e.get("onsets", e.get("peaks", [])), dtype=np.int64)
        amps = np.asarray(e.get("amplitudes", e.get("peaks", [])), dtype=np.float64)
        keep = (peaks >= VALID_BOUNDARY) & (peaks < n_win + VALID_BOUNDARY)
        events.append({
            "roi": int(e.get("roi", idx)),
            "peaks": [int(p) - VALID_BOUNDARY for p in peaks[keep].tolist()],
            "onsets": [int(o) - VALID_BOUNDARY for o in onsets[keep].tolist()],
            "amplitudes": [float(a) for a in amps[keep].tolist()],
        })
    cat["events"] = events
    cat["f0_floor"] = float(frozen["f0_floor"])
    cat["catalog_sha256"] = str(frozen["catalog_sha256"])
    cat["min_distance_frames"] = int(payload["min_distance_frames"])
    cat["tol_frames"] = int(payload["tol_frames"])
    cat["catalog_payload"] = payload
    cat["fps_hz"] = float(payload.get("fps_hz", fps_hz))
    if "f0_ref" in frozen:
        f0_ref = np.asarray(frozen["f0_ref"], dtype=np.float64).reshape(-1)
        if f0_ref.size == int(rois.shape[0]):
            cat["f0_ref"] = f0_ref
            denom = np.maximum(np.maximum(f0_ref, 0.0), cat["f0_floor"])
            cat["dff"] = (np.asarray(cat["traces"], dtype=np.float64) - f0_ref[:, None]) / np.maximum(denom, 1e-12)[:, None]
    cat["catalog_file"] = str(candidates[0])
    return cat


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


NEURAL_CACHE_ARMS = {
    "T0": "r5_t0_corrected",
    "T1R": "r6_t1r_control",
    "T2R": "r6_t2r_full",
    "UNet3D": "unet3d_l1_psis_ky4",
}


def _neural_traces_from_dir(
    pred_dir: Path, sample_id: str, factor: float, alloc: str,
    *, vs: int, ve: int, rois: np.ndarray | None = None,
    return_pix0: bool = False,
):
    """Load raw-ADU ROI traces from NPZ ``mu`` with ONLY scale + offset.

    ``F_pix = scale * mu + offset`` (never dark subtraction).  Returns the
    UNCLAMPED unbiased signed ROI mean; ``raw_roi0`` clamping is applied by the
    scorer.  With ``return_pix0=True`` also returns the TRUE per-pixel-clamped
    ROI mean ``mean(max(F_pix, 0))`` for the ``raw_pix0`` sensitivity.
    """
    tag = f"{factor:g}x"
    cache_tag = NEURAL_CACHE_ARMS.get(alloc, alloc)
    npz = pred_dir / f"{sample_id}__{factor:g}__ky4__{cache_tag}.npz"
    if npz.is_file():
        with np.load(npz, allow_pickle=False) as z:
            if "mu" not in z.files or rois is None:
                raise ValueError(f"{npz} requires mu and ROI masks for exact raw_roi0 extraction")
            mu = z["mu"]  # cache is float16; keep compact and convert chunkwise
            frame_offset = int(np.asarray(z.get("segment_frame_offset", 0)).item())
            end = frame_offset + int(mu.shape[0])
            if frame_offset > vs or end < ve:
                raise ValueError(f"{npz} mu segment [{frame_offset},{end}) does not cover [{vs},{ve})")
            scale = float(np.asarray(z.get("norm_scale", 1.0)).item())
            offset = float(np.asarray(z.get("norm_offset", 0.0)).item())
            masks = np.asarray(rois, dtype=bool)
            idx = [np.flatnonzero(m.ravel()) for m in masks]
            out = np.empty((len(idx), ve - vs), dtype=np.float64)
            out_pix0 = np.empty((len(idx), ve - vs), dtype=np.float64) if return_pix0 else None
            stop = ve - frame_offset
            base = vs - frame_offset
            for local0 in range(base, stop, 64):
                local1 = min(stop, local0 + 64)
                phys = np.asarray(mu[local0:local1], dtype=np.float32).reshape(local1 - local0, -1)
                phys = phys.astype(np.float64) * scale + offset
                for k, pixels in enumerate(idx):
                    if pixels.size:
                        vals = phys[:, pixels]
                        out[k, local0 - base:local1 - base] = np.mean(vals, axis=1)
                        if out_pix0 is not None:
                            out_pix0[k, local0 - base:local1 - base] = np.mean(np.maximum(vals, 0.0), axis=1)
                    else:
                        out[k, local0 - base:local1 - base] = 0.0
                        if out_pix0 is not None:
                            out_pix0[k, local0 - base:local1 - base] = 0.0
            return (out, out_pix0) if return_pix0 else out
    cands = [
        pred_dir / f"{sample_id}__{tag}__{alloc}.npy",
        pred_dir / f"{sample_id}__{tag}__{alloc}__raw_roi0.npy",
        pred_dir / sample_id / f"{alloc}_{tag}.npy",
    ]
    for p in cands:
        if p.is_file():
            arr = np.asarray(np.load(p), dtype=np.float64)
            arr = arr[:, vs:ve] if arr.shape[-1] > (ve - vs) else arr
            return (arr, None) if return_pix0 else arr
    return None


def _froc_recall_at_fp(froc: list[dict[str, float]], target_fp: float) -> float:
    """Recall at an FP anchor; anchors BELOW the attained range return NaN.

    The left endpoint is never clamped: an unattained FP budget is unsupported
    and must not fabricate recall.
    """
    pts = sorted((float(r["fp_per_min_per_cell"]), float(r["recall"]))
                 for r in froc if np.isfinite(r.get("recall", float("nan")))
                 and np.isfinite(r.get("fp_per_min_per_cell", float("nan"))))
    if not pts:
        return float("nan")
    if target_fp < pts[0][0]:
        return float("nan")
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
    durations = []
    for e in ref_events_table:
        ev = catalog["events"][int(e["roi"])]
        peaks = np.asarray(ev["peaks"], dtype=np.int64)
        onsets = np.asarray(ev["onsets"], dtype=np.int64)
        pos = int(np.searchsorted(peaks, int(e["ref_peak"])))
        pos = min(pos, max(0, onsets.size - 1))
        onset = int(onsets[pos]) if onsets.size else int(e["ref_peak"])
        durations.append(float(int(e["ref_peak"]) - onset))
    durations_a = np.asarray(durations, dtype=np.float64)
    med_dur = float(np.median(durations_a)) if durations_a.size else 4.0
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e, dur in zip(ref_events_table, durations_a.tolist()):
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


def _compute_i0_psis_st(
    degraded: np.ndarray,
    rois: np.ndarray,
    catalog: dict[str, Any],
    *,
    fps_hz: float,
    vs: int,
    ve: int,
    duration_min: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """I0_psis_st (spatio-temporal blend 0.5) sensitivity arm in the raw_roi0 domain."""
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm, estimate_obs_noise_blind
    from spur_mpm.v2.metrics.functional import extract_roi_traces
    from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask, interpolate_sparse

    t_tot, h_rows, w_cols = degraded.shape
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1, phase_y=0)
    mask = generate_mask(degraded.shape, spec, axis0_offset=0)
    st = fit_movie_obs_norm(degraded, obs_mask=mask, black_border=16, dark_b0_mode="border_p1_nonneg")
    y_obs = np.where(mask, degraded, np.float32(0.0))
    try:
        blind = estimate_obs_noise_blind(y_obs, mask, st)
    except Exception:
        blind = {}
    n = np.clip((y_obs - float(st["offset"])) / max(float(st["scale"]), 1e-6), -0.2, 4.0).astype(np.float32)
    i0 = interpolate_sparse(n, mask, axes="TYX", temporal_blend=0.5)
    phys = i0 * float(st["scale"]) + float(st["offset"])
    tr_i0 = extract_roi_traces(phys, rois)[:, vs:ve]
    sc_i0 = score_phase_traces(tr_i0, catalog, fps_hz=fps_hz, duration_min=duration_min,
                               z_thresh_pred=Z_THRESH, do_diagnostics=False)
    layout = allocation_phase_rows("P-C", t_frames=t_tot, h_rows=h_rows, t0=0, vs=vs, ve=ve)
    # Real scanned LINES (not pixels): mask[:, :, 0] selects the first X column.
    full_lines = int(mask[:, :, 0].sum())
    valid_lines = int(mask[vs:ve, :, 0].sum())
    row = {
        "alloc": "I0_psis_st", "ky": 4, "kt": 1, "t0": 0,
        "sigma_xy": 0.0, "sigma_t": 0.0, "sigma_t_frames": 0.0,
        "interpolator": "temporal_blend0.5",
        "full_window_lines": full_lines,
        "valid_window_lines": valid_lines,
        "n_acquired_frames": int(t_tot), "n_frame_switches": int(t_tot - 1),
        "mask_sha": layout["mask_sha"],
        **sc_i0,
    }
    blind_stats = {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                   for k, v in (blind or {}).items()
                   if isinstance(v, (int, float, np.floating, str))}
    extra = {
        "norm_stats": {k: float(v) for k, v in st.items() if isinstance(v, (int, float, np.floating))},
        "blind_obs": blind_stats,
    }
    return row, extra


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
    cache: dict[tuple[str, int], np.ndarray] | None = None,
    roi_weights: list[tuple[int, int, int, int, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate one (allocation, smoothing, interpolator) config; one row per start phase."""
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    t_tot, h_rows, w_cols = degraded.shape
    cfg = ALLOCATIONS[alloc]
    rows: list[dict[str, Any]] = []
    for t0 in range(int(cfg["n_starts"])):
        layout = allocation_phase_rows(alloc, t_frames=t_tot, h_rows=h_rows, t0=t0, vs=vs, ve=ve)
        obs_t = layout["obs_t"]
        filled_shared = None
        if cache is not None:
            cache_key = (alloc, int(t0))
            if cache_key not in cache:
                fr_t0, mk_t0 = extract_acquired_frames(degraded, layout)
                cache[cache_key] = spatial_linear_fill(fr_t0, mk_t0)
            filled_shared = cache[cache_key]
        acq_dt_s = 1.0 / (float(fps_hz) / float(cfg["kt"]))
        sigma_t_frames = float(sigma_t) / acq_dt_s
        if filled_shared is not None:
            tr_acq = roi_traces_after_gaussian(
                filled_shared, rois, sigma_xy=sigma_xy,
                sigma_t_frames=sigma_t_frames, roi_weights=roi_weights,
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
        pix0_roi = None
        if do_diagnostics:
            obs_hit = np.zeros(ve - vs, dtype=np.int64)
            in_win = obs_t[(obs_t >= vs) & (obs_t < ve)] - vs
            obs_hit[in_win] = 1
            # TRUE per-pixel non-negative clamp for the raw_pix0 sensitivity:
            # denoise the full acquired-frame sequence, clamp every pixel at 0,
            # then average over each ROI and interpolate in time.
            if filled_shared is not None:
                den = separable_gaussian_denoise(filled_shared, sigma_xy=sigma_xy, sigma_t_frames=sigma_t_frames)
            else:
                fr_d, mk_d = extract_acquired_frames(degraded, layout)
                den = separable_gaussian_denoise(spatial_linear_fill(fr_d, mk_d), sigma_xy=sigma_xy, sigma_t_frames=sigma_t_frames)
            pix0_acq = extract_roi_traces(np.maximum(den, 0.0), rois)
            del den
            pix0_roi = np.ascontiguousarray(
                _interp_phase_traces(pix0_acq, obs_t.astype(np.float64),
                                     np.arange(t_tot, dtype=np.float64), interpolator)[:, vs:ve],
                dtype=np.float64,
            )
        sc = score_phase_traces(tr, catalog, fps_hz=fps_hz, duration_min=duration_min,
                                z_thresh_pred=Z_THRESH, do_diagnostics=do_diagnostics,
                                obs_hit=obs_hit, pix0_roi=pix0_roi)
        if do_diagnostics:
            sc["strata"] = _stratify_ref_events(sc.pop("_ref_events_table"), catalog, vs=vs, ve=ve)
            sc.pop("_dff", None)
            sc.pop("_pred_peaks_all", None)
        row: dict[str, Any] = {
            "alloc": alloc, "ky": layout["ky"], "kt": layout["kt"], "t0": int(t0),
            "sigma_xy": float(sigma_xy), "sigma_t": float(sigma_t),
            "sigma_t_frames": float(sigma_t_frames),
            "interpolator": interpolator,
            "full_window_lines": layout["full_window_lines"],
            "valid_window_lines": layout["valid_window_lines"],
            "n_acquired_frames": layout["n_acquired_frames"],
            "n_frame_switches": layout["n_frame_switches"],
            "mask_sha": layout["mask_sha"],
            **sc,
        }
        rows.append(row)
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
    out["raw_pix0_pixel_level"] = all(bool(r.get("raw_pix0_pixel_level", False)) for r in phase_rows)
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
            out["strata"][sk] = {
                k: float(np.mean([float(x[k]) for x in sp if np.isfinite(float(x[k]))]))
                if any(np.isfinite(float(x[k])) for x in sp) else float("nan")
                for k in ("n_ref", "n_hit", "recall", "amp_ratio_med")
            }
    if not strata_keys and any("strata" in r for r in phase_rows):
        out["strata"] = {"all_ref": {"n_ref": 0.0, "n_hit": 0.0, "recall": float("nan"), "amp_ratio_med": float("nan")}}
    return out


def _prepare_movie(cache: Path, sample_id: str, catalog_dir: Path, max_frames: int):
    rec, movie_mmap, rois = _load_movie_entry(Path(cache), sample_id)
    fps = float(rec["fps_hz"])
    h_rows, w_cols = int(movie_mmap.shape[1]), int(movie_mmap.shape[2])
    native = np.asarray(movie_mmap[: min(int(max_frames), int(movie_mmap.shape[0]))], dtype=np.float32)
    t_tot = int(native.shape[0])
    vs, ve = VALID_BOUNDARY, t_tot - VALID_BOUNDARY
    catalog = _load_frozen_catalog(native[vs:ve], rois, fps_hz=fps, sample_id=sample_id,
                                   catalog_dir=Path(catalog_dir))
    return rec, native, rois, fps, vs, ve, catalog


def _dev_grid_task(task: dict[str, Any]) -> dict[str, Any]:
    """Dev-set (00.08) 4x4 smoothing grid for ONE (factor, allocation) pair."""
    cache = Path(task["cache"])
    catalog_dir = Path(task["catalog_dir"])
    sample_id = str(task["sample_id"])
    factor = float(task["factor"])
    alloc = str(task["alloc"])
    max_frames = int(task["max_frames"])
    noise_stats = json.loads((cache / "noise_stats.json").read_text(encoding="utf-8"))
    ns = noise_stats[sample_id]
    rec, native, rois, fps, vs, ve, catalog = _prepare_movie(cache, sample_id, catalog_dir, max_frames)
    degraded = _degrade_once(native, factor=factor, alpha_adu=float(ns["alpha_adu"]),
                             read_var_adu=float(ns["read_var_adu"]),
                             dark_b0=float(ns["dark_pedestal_b0"]), seed=NOISE_SEED)
    duration_min = (ve - vs) / fps / 60.0
    filled_cache: dict[tuple[str, int], np.ndarray] = {}
    roi_weights_cache: dict[float, list[tuple[int, int, int, int, np.ndarray]]] = {}
    scores: dict[tuple[float, str, float, float], float] = {}
    for sxy in SIGMA_XY_GRID:
        if sxy not in roi_weights_cache:
            roi_weights_cache[sxy] = build_roi_adjoint_weights(rois, sigma_xy=sxy)
        for st in SIGMA_T_GRID:
            pr = _eval_one_config(
                native, degraded, rois, catalog, alloc=alloc,
                sigma_xy=float(sxy), sigma_t=float(st), interpolator="linear",
                fps_hz=fps, vs=vs, ve=ve, duration_min=duration_min,
                do_diagnostics=False, cache=filled_cache, roi_weights=roi_weights_cache[sxy],
            )
            scores[(float(factor), alloc, float(sxy), float(st))] = float(_agg_rows(pr)["event_f1"])
    return {"scores": scores}


def _dev_select_params(grid: dict[tuple[float, str, float, float], float]) -> dict[str, Any]:
    """Pure dev-set (00.08) parameter locking.  NO test movie enters selection."""
    prim = PRIMARY_ALLOCS

    def cell(factor: float, alloc: str, sxy: float, st: float) -> float:
        return float(grid[(float(factor), alloc, float(sxy), float(st))])

    # tier3_dev_joint_pooled: ONE (sigma_xy, sigma_t) maximizing the equal-weight
    # mean over all 6 dev cells (P-A/B/C x 1x/6x).
    cands = []
    for sxy in SIGMA_XY_GRID:
        for st in SIGMA_T_GRID:
            vals = [cell(f, a, sxy, st) for f in PHOTON_FACTORS for a in prim]
            cands.append((float(np.mean(vals)), float(sxy), float(st)))
    cands.sort(key=lambda t: (-t[0], t[2], t[1]))
    tier3 = {"sigma_xy": cands[0][1], "sigma_t": cands[0][2],
             "dev_mean_f1_6cell": cands[0][0],
             "top3": [{"sigma_xy": c[1], "sigma_t": c[2], "dev_mean_f1_6cell": c[0]} for c in cands[:3]]}
    tier3b: dict[str, Any] = {}
    tier4: dict[str, Any] = {}
    for f in PHOTON_FACTORS:
        tag = f"{f:g}x"
        c3b = []
        for sxy in SIGMA_XY_GRID:
            for st in SIGMA_T_GRID:
                c3b.append((float(np.mean([cell(f, a, sxy, st) for a in prim])), float(sxy), float(st)))
        c3b.sort(key=lambda t: (-t[0], t[2], t[1]))
        tier3b[tag] = {"sigma_xy": c3b[0][1], "sigma_t": c3b[0][2], "dev_mean_f1_3arm": c3b[0][0],
                       "top3": [{"sigma_xy": c[1], "sigma_t": c[2], "dev_mean_f1_3arm": c[0]} for c in c3b[:3]]}
        tier4[tag] = {}
        for a in prim:
            c4 = [(cell(f, a, sxy, st), float(sxy), float(st))
                  for sxy in SIGMA_XY_GRID for st in SIGMA_T_GRID]
            c4.sort(key=lambda t: (-t[0], t[2], t[1]))
            tier4[tag][a] = {"sigma_xy": c4[0][1], "sigma_t": c4[0][2], "dev_f1": c4[0][0],
                             "top3": [{"sigma_xy": c[1], "sigma_t": c[2], "dev_f1": c[0]} for c in c4[:3]]}
    return {
        TIER3: tier3,
        TIER3B: tier3b,
        PRIMARY_TIER: tier4,
    }


def _configs_for_alloc(alloc: str, params: dict[str, Any], fac_tag: str) -> list[tuple[str, str, float, float, str]]:
    """Dev-locked config list for one analytic allocation (linear; PCHIP only where kt>1)."""
    if alloc == "P-C-static":
        return [("sensitivity", "P-C-static", 0.8, 0.15, "linear"),
                ("sensitivity", "P-C-static", 1.4, 0.30, "linear")]
    t3 = params[TIER3]
    t3b = params[TIER3B][fac_tag]
    t4 = params[PRIMARY_TIER][fac_tag][alloc]
    cfg: list[tuple[str, str, float, float, str]] = [(TIER1, alloc, 0.0, 0.0, "linear")]
    if alloc in ("P-A", "P-B"):
        cfg.append((TIER1, alloc, 0.0, 0.0, "pchip"))
    for sxy, st, tag in TIER2_PARAMS:
        cfg.append((tag, alloc, float(sxy), float(st), "linear"))
    cfg.append((TIER3, alloc, float(t3["sigma_xy"]), float(t3["sigma_t"]), "linear"))
    if alloc in ("P-A", "P-B"):
        cfg.append((TIER3, alloc, float(t3["sigma_xy"]), float(t3["sigma_t"]), "pchip"))
    cfg.append((TIER3B, alloc, float(t3b["sigma_xy"]), float(t3b["sigma_t"]), "linear"))
    cfg.append((PRIMARY_TIER, alloc, float(t4["sigma_xy"]), float(t4["sigma_t"]), "linear"))
    return cfg


def _test_group_task(task: dict[str, Any]) -> dict[str, Any]:
    """All work for one (test movie, factor, allocation-group or neural) slice."""
    cache = Path(task["cache"])
    out_dir = Path(task["out_dir"])
    catalog_dir = Path(task["catalog_dir"])
    sample_id = str(task["sample_id"])
    factor = float(task["factor"])
    group = str(task["group"])
    max_frames = int(task["max_frames"])
    params = task["params"]
    rec, native, rois, fps, vs, ve, catalog = _prepare_movie(cache, sample_id, catalog_dir, max_frames)
    t_tot, h_rows, w_cols = native.shape
    short = ".".join(sample_id.split(".")[-2:])
    lab = LAB_OF.get(sample_id, str(rec.get("lab", "unknown")))
    fac_tag = f"{factor:g}x"
    duration_min = (ve - vs) / fps / 60.0
    base = {
        "split": "test", "sample_id": sample_id, "short_name": short, "lab": lab,
        "photon_factor": fac_tag, "n_rois": int(rois.shape[0]), "fps_hz": fps,
        "catalog_sha256": str(catalog["catalog_sha256"]), "f0_floor": float(catalog["f0_floor"]),
    }
    per_phase: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    froc: list[dict[str, Any]] = []
    strata: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}
    keys = ("split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc", "arm",
            "neural_arm", "sigma_xy", "sigma_t", "interpolator", "catalog_sha256")

    if group == "neural":
        pred_dir = task.get("neural_pred_dir")
        if pred_dir is None:
            raise ValueError("neural group requires neural_pred_dir")
        layout_pc = allocation_phase_rows("P-C", t_frames=t_tot, h_rows=h_rows, t0=0, vs=vs, ve=ve)
        for neural_arm, cache_arm in NEURAL_CACHE_ARMS.items():
            loaded = _neural_traces_from_dir(Path(pred_dir), sample_id, factor, cache_arm,
                                             vs=vs, ve=ve, rois=rois, return_pix0=True)
            if loaded is None:
                raise FileNotFoundError(f"missing neural prediction cache for {sample_id} {factor:g}x {cache_arm}")
            signed_tr, pix0_tr = loaded
            if signed_tr.shape != catalog["traces"].shape:
                raise ValueError(f"{sample_id} {factor:g}x {cache_arm} traces {signed_tr.shape} != "
                                 f"reference {catalog['traces'].shape}")
            sc = score_phase_traces(
                signed_tr, catalog, fps_hz=fps, duration_min=duration_min,
                z_thresh_pred=Z_THRESH, do_diagnostics=True,
                obs_hit=np.ones(ve - vs, dtype=np.int8), pix0_roi=pix0_tr,
            )
            for target_fp in (1.5, 2.0, 3.0):
                sc[f"recall_at_fp_{target_fp:.1f}"] = _froc_recall_at_fp(sc["froc"], target_fp)
            sc["strata"] = _stratify_ref_events(sc.pop("_ref_events_table"), catalog, vs=vs, ve=ve)
            sc.pop("_dff", None)
            sc.pop("_pred_peaks_all", None)
            rec_neural = {
                **base, "tier": NEURAL_TIER, "alloc": "P-C", "arm": cache_arm, "neural_arm": neural_arm,
                "sigma_xy": 0.0, "sigma_t": 0.0, "interpolator": "model", "n_starts": 1,
                "mask_sha": layout_pc["mask_sha"],
                "full_window_lines": layout_pc["full_window_lines"],
                "valid_window_lines": layout_pc["valid_window_lines"],
                "n_acquired_frames": layout_pc["n_acquired_frames"],
                "n_frame_switches": layout_pc["n_frame_switches"],
                "event_f1_min": sc["event_f1"], "event_f1_max": sc["event_f1"],
                **sc,
            }
            paired.append(rec_neural)
            froc.extend([{k: rec_neural[k] for k in keys} | {"is_primary": True} | p for p in sc["froc"]])
            strata.extend([{k: rec_neural[k] for k in keys} | {"is_primary": True, "stratum": sk, **sv}
                           for sk, sv in sc["strata"].items()])
        return {"per_phase": per_phase, "paired": paired, "froc": froc, "strata": strata, "extra": extra}

    ns = task["noise_stats"]
    degraded = _degrade_once(native, factor=factor, alpha_adu=float(ns["alpha_adu"]),
                             read_var_adu=float(ns["read_var_adu"]),
                             dark_b0=float(ns["dark_pedestal_b0"]), seed=NOISE_SEED)
    filled_cache: dict[tuple[str, int], np.ndarray] = {}
    roi_weights_cache: dict[float, list[tuple[int, int, int, int, np.ndarray]]] = {}

    def _rw(sxy: float):
        if sxy not in roi_weights_cache:
            roi_weights_cache[sxy] = build_roi_adjoint_weights(rois, sigma_xy=sxy)
        return roi_weights_cache[sxy]

    if group == "P-C-static":
        configs = _configs_for_alloc("P-C-static", params, fac_tag)
    else:
        configs = _configs_for_alloc(group, params, fac_tag)

    for tier, alloc, sxy, st, interp in configs:
        do_diag = bool(tier in DIAG_TIERS and interp == "linear")
        pr = _eval_one_config(
            native, degraded, rois, catalog, alloc=alloc,
            sigma_xy=sxy, sigma_t=st, interpolator=interp,
            fps_hz=fps, vs=vs, ve=ve, duration_min=duration_min,
            do_diagnostics=do_diag, cache=filled_cache, roi_weights=_rw(sxy),
        )
        ag = _agg_rows(pr)
        is_primary = bool(tier == PRIMARY_TIER and interp == "linear")
        for r in pr:
            r.update({**base, "tier": tier, "arm": f"{alloc}_analytic", "neural_arm": None,
                      "sigma_xy": sxy, "sigma_t": st, "interpolator": interp})
            per_phase.append(r)
        rec_row = {**base, "tier": tier, "alloc": alloc, "arm": f"{alloc}_analytic",
                   "neural_arm": None, "sigma_xy": sxy, "sigma_t": st, "interpolator": interp, **ag}
        paired.append(rec_row)
        if do_diag:
            froc.extend([{k: rec_row[k] for k in keys} | {"is_primary": is_primary} | p
                         for p in ag.get("froc", [])])
            strata.extend([{k: rec_row[k] for k in keys} | {"is_primary": is_primary, "stratum": sk, **sv}
                           for sk, sv in ag.get("strata", {}).items()])

    if group == "P-C":
        i0_row, i0_extra = _compute_i0_psis_st(
            degraded, rois, catalog, fps_hz=fps, vs=vs, ve=ve, duration_min=duration_min)
        i0_row.update({**base, "tier": "sensitivity_i0_psis_st", "arm": "I0_psis_st_analytic"})
        per_phase.append(dict(i0_row))
        i0_paired = {
            **base, "tier": "sensitivity_i0_psis_st", "alloc": "I0_psis_st",
            "arm": "I0_psis_st_analytic", "neural_arm": None,
            "sigma_xy": 0.0, "sigma_t": 0.0, "interpolator": i0_row["interpolator"],
            "n_starts": 1, "mask_sha": i0_row["mask_sha"],
            **{k: v for k, v in i0_row.items() if k not in (
                "alloc", "ky", "kt", "t0", "sigma_xy", "sigma_t", "sigma_t_frames",
                "interpolator", "mask_sha")},
        }
        paired.append(i0_paired)
        extra["blind"] = i0_extra

    # Pixel-level linear / PCHIP consistency check on 02.01 and dev 00.08.
    # P-C (kt=1) observes EVERY frame -> PCHIP is the identity (no gap), so the
    # PCHIP check is exercised on P-A / P-B only.
    if group == "P-A" and sample_id in ("neurofinder.02.01", DEV_MOVIE):
        checks = (
            ("P-A", 0.0, 0.0, "linear"),
            ("P-A", 0.8, 0.15, "linear"),
            ("P-A", 0.8, 0.15, "pchip"),
            ("P-B", 0.8, 0.15, "linear"),
            ("P-B", 0.8, 0.15, "pchip"),
            ("P-C", 0.8, 0.15, "linear"),
        )
        cons: dict[str, Any] = {}
        for alloc, sxy, st, interp in checks:
            layout = allocation_phase_rows(alloc, t_frames=t_tot, h_rows=h_rows, t0=0, vs=vs, ve=ve)
            key = (alloc, 0)
            if key not in filled_cache:
                fr, mk = extract_acquired_frames(degraded, layout)
                filled_cache[key] = spatial_linear_fill(fr, mk)
            acq_dt_s = 1.0 / (fps / ALLOCATIONS[alloc]["kt"])
            den0 = separable_gaussian_denoise(filled_cache[key], sigma_xy=sxy, sigma_t_frames=st / acq_dt_s)
            chk = verify_pixel_vs_roi_interpolation(
                degraded, rois, layout, vs=vs, ve=ve, sigma_xy=sxy, sigma_t=st,
                fps_hz=fps, interpolator=interp, precomputed_denoised=den0,
            )
            del den0
            cons[f"{sample_id}|{fac_tag}|{alloc}|{sxy:g}|{st:g}|{interp}"] = chk
        extra["consistency"] = cons
    return {"per_phase": per_phase, "paired": paired, "froc": froc, "strata": strata, "extra": extra}


# ---------------------------------------------------------------------------
# Consistency assertions, cross-checks, outputs
# ---------------------------------------------------------------------------
def _num(v: Any) -> float:
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _assert_same_window_consistency(paired: list[dict[str, Any]], strata_rows: list[dict[str, Any]],
                                    movies: list[str] | None = None) -> dict[str, Any]:
    """Hard assertions: same frozen catalog SHA / n_ref / f0_floor across arms.

    Runs before any CSV is written.  Analytic and neural arms must share the
    identical frozen catalog identity and reference event count for every test
    movie x factor; every neural arm must have exactly 5 test movies per factor
    and all its reference events must fall in ``obs_same_frame``.
    """
    movies_checked = list(movies) if movies else list(TEST_MOVIES)
    test = [r for r in paired if r.get("split") == "test"]
    analytic = [r for r in test if r.get("tier") not in (NEURAL_TIER, "sensitivity_i0_psis_st")]
    neural = [r for r in test if r.get("tier") == NEURAL_TIER]
    n_groups = 0
    for sid in movies_checked:
        for fac in ("1x", "6x"):
            grp = [r for r in analytic if r.get("sample_id") == sid and r.get("photon_factor") == fac]
            if not grp:
                continue
            n_groups += 1
            shas = {str(r["catalog_sha256"]) for r in grp}
            nrefs = {int(round(float(r["n_ref"]))) for r in grp}
            floors = {float(r["f0_floor"]) for r in grp}
            assert len(shas) == 1, f"analytic catalog_sha256 mismatch for {sid} {fac}: {shas}"
            assert len(nrefs) == 1, f"analytic n_ref mismatch for {sid} {fac}: {nrefs}"
            assert len(floors) == 1, f"analytic f0_floor mismatch for {sid} {fac}: {floors}"
    arm_counts: dict[str, int] = {}
    if neural:
        for sid in movies_checked:
            for fac in ("1x", "6x"):
                grp = [r for r in test if r.get("sample_id") == sid and r.get("photon_factor") == fac
                       and r.get("tier") != "sensitivity_i0_psis_st"]
                an = [r for r in grp if r.get("tier") != NEURAL_TIER]
                ne = [r for r in grp if r.get("tier") == NEURAL_TIER]
                assert an and ne, f"missing analytic/neural rows for {sid} {fac}"
                shas = {str(r["catalog_sha256"]) for r in grp}
                nrefs = {int(round(float(r["n_ref"]))) for r in grp}
                floors = {float(r["f0_floor"]) for r in grp}
                assert len(shas) == 1, f"catalog_sha256 mismatch (analytic vs neural) for {sid} {fac}: {shas}"
                assert len(nrefs) == 1, f"n_ref mismatch (analytic vs neural) for {sid} {fac}: {nrefs}"
                assert len(floors) == 1, f"f0_floor mismatch (analytic vs neural) for {sid} {fac}: {floors}"
                assert {str(r.get("arm")) for r in ne} == set(NEURAL_CACHE_ARMS.values()), \
                    f"neural arm set mismatch for {sid} {fac}: {sorted({str(r.get('arm')) for r in ne})}"
        for arm in NEURAL_CACHE_ARMS.values():
            for fac in ("1x", "6x"):
                sub = [r for r in neural if str(r.get("arm")) == arm and r.get("photon_factor") == fac]
                assert len(sub) == len(movies_checked) and {r["sample_id"] for r in sub} == set(movies_checked), \
                    f"neural arm {arm} {fac} must have exactly {len(movies_checked)} test movies; got {len(sub)}"
                arm_counts[f"{arm}|{fac}"] = len(sub)
        for r in neural:
            st_rows = [s for s in strata_rows
                       if s.get("tier") == NEURAL_TIER and str(s.get("arm")) == str(r.get("arm"))
                       and s.get("sample_id") == r.get("sample_id")
                       and s.get("photon_factor") == r.get("photon_factor")]
            by = {str(s["stratum"]): s for s in st_rows}
            assert "obs_same_frame" in by, f"neural {r.get('arm')} {r.get('sample_id')} missing obs_same_frame stratum"
            assert int(round(float(by["obs_same_frame"]["n_ref"]))) == int(round(float(r["n_ref"]))), \
                "neural obs_same_frame n_ref != total n_ref"
            if "obs_no_observed_frame" in by:
                assert int(round(float(by["obs_no_observed_frame"]["n_ref"]))) == 0, \
                    "neural obs_no_observed_frame must be empty"
    return {
        "analytic_groups_checked": int(n_groups),
        "neural_rows_checked": int(len(neural)),
        "neural_arm_movies_per_factor": arm_counts,
        "catalog_sha256_equal_across_arms": True,
        "n_ref_equal_across_arms": True,
        "f0_floor_equal_across_arms": True,
        "neural_obs_same_frame_all_ref": True,
    }


def _neural_eval_json_crosscheck(paired: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Honest comparison of same-window [3,1597) neural scores vs full [0,1600) eval JSONs."""
    out_dir = Path(out_dir)
    eval_dir = out_dir / "eval_jsons_ssd2"
    if not eval_dir.is_dir():
        eval_dir = out_dir
    files = {
        "r5_t0_corrected": "eval_r6_t0_analytic_ky4.json",
        "unet3d_l1_psis_ky4": "eval_r6_t0_analytic_ky4.json",
        "r6_t1r_control": "eval_r6_t1r_ky4.json",
        "r6_t2r_full": "eval_r6_t2r_ky4.json",
    }
    cache: dict[tuple[str, str], dict[tuple[str, float], dict[str, Any]] | None] = {}
    rows_out: list[dict[str, Any]] = []
    neural = [r for r in paired if r.get("split") == "test" and r.get("tier") == NEURAL_TIER]
    for r in neural:
        arm = str(r.get("arm") or r.get("neural_arm"))
        fn = files.get(arm)
        if fn is None:
            continue
        ckey = (fn, arm)
        if ckey not in cache:
            p = eval_dir / fn
            if not p.is_file():
                cache[ckey] = None
            else:
                payload = json.loads(p.read_text(encoding="utf-8"))
                mp: dict[tuple[str, float], dict[str, Any]] = {}
                for er in payload.get("rows", []):
                    u = er.get("r6_unified")
                    if isinstance(u, dict) and str(er.get("arm")) == arm:
                        mp[(str(er["sample_id"]), float(er["photon_reduction"]))] = u
                cache[ckey] = mp
        mp = cache[ckey]
        if not mp:
            continue
        try:
            fac_val = float(str(r.get("photon_factor")).rstrip("x"))
        except ValueError:
            continue
        u = mp.get((str(r.get("sample_id")), fac_val))
        if u is None:
            continue
        m = (u.get("modes") or {}).get("raw_roi0", u)
        ev = {k: _num(m.get(k)) for k in ("event_f1", "precision", "recall", "fp_per_min_per_cell")}
        ours = {k: _num(r.get(k)) for k in ("event_f1", "precision", "recall", "fp_per_min_per_cell")}
        rows_out.append({
            "arm": arm, "sample_id": str(r.get("sample_id")), "photon_factor": str(r.get("photon_factor")),
            "same_window_f1": ours["event_f1"], "eval_json_f1": ev["event_f1"],
            "delta_f1": ours["event_f1"] - ev["event_f1"],
            "delta_precision": ours["precision"] - ev["precision"],
            "delta_recall": ours["recall"] - ev["recall"],
            "delta_fp_per_min_per_cell": ours["fp_per_min_per_cell"] - ev["fp_per_min_per_cell"],
            "same_window_n_ref": int(round(float(r.get("n_ref", float("nan"))))),
            "eval_json_n_ref": int(u.get("n_ref", u.get("n_ref_events", -1))),
            "eval_json_n_frames": int(u.get("n_frames", -1)),
        })
    agg: list[dict[str, Any]] = []
    for arm in NEURAL_CACHE_ARMS.values():
        for fac in ("1x", "6x"):
            sub = [x for x in rows_out if x["arm"] == arm and x["photon_factor"] == fac]
            if not sub:
                continue
            agg.append({
                "arm": arm, "photon_factor": fac, "n_movies": len(sub),
                "same_window_mean_f1": float(np.mean([x["same_window_f1"] for x in sub])),
                "eval_json_mean_f1": float(np.mean([x["eval_json_f1"] for x in sub])),
                "mean_delta_f1": float(np.mean([x["delta_f1"] for x in sub])),
                "max_abs_delta_f1": float(np.max([abs(x["delta_f1"]) for x in sub])),
                "max_abs_delta_precision": float(np.max([abs(x["delta_precision"]) for x in sub])),
                "max_abs_delta_recall": float(np.max([abs(x["delta_recall"]) for x in sub])),
                "max_abs_delta_fp_per_min_per_cell": float(np.max([abs(x["delta_fp_per_min_per_cell"]) for x in sub])),
            })
    max_abs = float(max((abs(x["delta_f1"]) for x in rows_out), default=float("nan"))) if rows_out else float("nan")
    return {
        "source": "independent same-window [3,1597) scoring from NPZ mu*norm_scale+norm_offset (no dark_b0); "
                  "full-window [0,1600) eval_r6_*.json retained for comparison ONLY (never overwrites same-window scores)",
        "explanation": "Residual |delta| vs full-window eval JSON is REAL and non-zero: it comes from the 6-frame "
                       "boundary window difference ([0,1600) vs [3,1597)) plus float16 mu cache precision. "
                       "It is reported honestly and never set to 0.",
        "n_rows_compared": int(len(rows_out)),
        "max_abs_delta_f1_overall": max_abs,
        "rows": rows_out,
        "by_arm_factor": agg,
    }


def _build_diff_rows(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Paired per-movie differences: analytic contrasts + neural-vs-analytic + neural-vs-neural."""
    test = [r for r in paired if r.get("split") == "test"]
    neural = [r for r in test if r.get("tier") == NEURAL_TIER]
    diff_rows: list[dict[str, Any]] = []

    def _row(fac: str, tier: str, interp: str, sid: str, contrast: str, hi: str, lo: str,
             metric: str, vh: float, vl: float, is_primary: bool) -> dict[str, Any]:
        return {
            "photon_factor": fac, "tier": tier, "interpolator": interp, "sample_id": sid,
            "short_name": ".".join(sid.split(".")[-2:]), "lab": LAB_OF.get(sid, ""),
            "contrast": contrast, "alloc_hi": hi, "alloc_lo": lo, "metric": metric,
            "value_hi": vh, "value_lo": vl, "delta": vh - vl, "is_primary": bool(is_primary),
        }

    # (1) Analytic allocation contrasts C-A / B-A / C-B
    keys = sorted({(str(r["photon_factor"]), str(r["tier"]), str(r["interpolator"]))
                   for r in test
                   if r.get("tier") != NEURAL_TIER and r.get("alloc") in PRIMARY_ALLOCS})
    for fac, tier, interp in keys:
        for sid in TEST_MOVIES:
            sub = [r for r in test if str(r.get("photon_factor")) == fac and str(r.get("tier")) == tier
                   and str(r.get("interpolator")) == interp and str(r.get("sample_id")) == sid
                   and r.get("alloc") in PRIMARY_ALLOCS]
            by = {str(r["alloc"]): r for r in sub}
            if not all(a in by for a in PRIMARY_ALLOCS):
                continue
            is_primary = bool(tier == PRIMARY_TIER and interp == "linear")
            for name, a, b in (("C-A", "P-C", "P-A"), ("B-A", "P-B", "P-A"), ("C-B", "P-C", "P-B")):
                for m in DIFF_METRICS:
                    vh, vl = _num(by[a].get(m)), _num(by[b].get(m))
                    diff_rows.append(_row(fac, tier, interp, sid, name, a, b, m, vh, vl, is_primary))

    # (2) Neural arms vs dev-locked analytic arms (tier4 primary + tier3 / tier3b sensitivity)
    for tier in (PRIMARY_TIER, TIER3, TIER3B):
        for fac in ("1x", "6x"):
            for sid in TEST_MOVIES:
                an = {str(r["alloc"]): r for r in test
                      if str(r.get("sample_id")) == sid and str(r.get("photon_factor")) == fac
                      and str(r.get("tier")) == tier and str(r.get("interpolator")) == "linear"
                      and r.get("alloc") in PRIMARY_ALLOCS}
                for nr in [r for r in neural if str(r.get("sample_id")) == sid and str(r.get("photon_factor")) == fac]:
                    arm = str(nr.get("arm") or nr.get("neural_arm"))
                    for alloc in PRIMARY_ALLOCS:
                        if alloc not in an:
                            continue
                        for m in DIFF_METRICS:
                            vh, vl = _num(nr.get(m)), _num(an[alloc].get(m))
                            diff_rows.append(_row(fac, tier, "linear", sid,
                                                  f"{arm} - {alloc}_analytic", arm, f"{alloc}_analytic",
                                                  m, vh, vl, bool(tier == PRIMARY_TIER)))

    # (3) Neural vs neural (same-window)
    nn_pairs = (("r6_t2r_full", "r6_t1r_control"), ("r6_t2r_full", "r5_t0_corrected"),
                ("r6_t1r_control", "r5_t0_corrected"), ("r6_t2r_full", "unet3d_l1_psis_ky4"),
                ("r5_t0_corrected", "unet3d_l1_psis_ky4"))
    for fac in ("1x", "6x"):
        for sid in TEST_MOVIES:
            by = {str(r.get("arm") or r.get("neural_arm")): r for r in neural
                  if str(r.get("sample_id")) == sid and str(r.get("photon_factor")) == fac}
            for a, b in nn_pairs:
                if a in by and b in by:
                    for m in DIFF_METRICS:
                        vh, vl = _num(by[a].get(m)), _num(by[b].get(m))
                        diff_rows.append(_row(fac, NEURAL_TIER, "model", sid, f"{a} - {b}", a, b, m, vh, vl, False))
    return diff_rows


PER_PHASE_FIELDS = [
    "split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc", "arm",
    "ky", "kt", "t0", "sigma_xy", "sigma_t", "sigma_t_frames", "interpolator",
    "full_window_lines", "valid_window_lines", "n_acquired_frames", "n_frame_switches", "mask_sha",
    "n_rois", "fps_hz", "catalog_sha256", "f0_floor",
    "event_f1", "event_f1_min", "event_f1_max", "precision", "recall", "tp", "fp", "fn",
    "n_ref", "n_pred", "fp_per_min_per_cell", "onset_lag_signed_ms", "onset_lag_abs_ms",
    "ref_peak_adu_err_med", "ref_peak_adu_err_iqr", "ref_peak_pct_err_med", "ref_peak_pct_err_iqr",
    "matched_peak_adu_err_med", "matched_peak_adu_err_iqr", "pearson_r",
    "f0_bias_adu_med", "neg_frac", "f0_floor_hit_rate",
    "sensitivity_f1_signed", "sensitivity_f1_raw_pix0", "raw_pix0_pixel_level",
    "null_f1_median", "null_f1_p95",
]

PAIRED_FIELDS = [
    "tier", "split", "sample_id", "short_name", "lab", "photon_factor", "alloc", "arm", "neural_arm",
    "sigma_xy", "sigma_t", "interpolator", "n_starts", "n_rois", "fps_hz",
    "catalog_sha256", "f0_floor",
    "full_window_lines", "valid_window_lines", "n_acquired_frames", "n_frame_switches", "mask_sha",
    "event_f1", "event_f1_min", "event_f1_max", "precision", "recall", "tp", "fp", "fn",
    "n_ref", "n_pred", "fp_per_min_per_cell", "onset_lag_signed_ms", "onset_lag_abs_ms",
    "ref_peak_adu_err_med", "ref_peak_adu_err_iqr", "ref_peak_pct_err_med", "ref_peak_pct_err_iqr",
    "matched_peak_adu_err_med", "matched_peak_adu_err_iqr", "pearson_r",
    "f0_bias_adu_med", "neg_frac", "f0_floor_hit_rate",
    "sensitivity_f1_signed", "sensitivity_f1_raw_pix0", "raw_pix0_pixel_level",
    "null_f1_median", "null_f1_p95",
    "recall_at_fp_1.5", "recall_at_fp_2.0", "recall_at_fp_3.0",
    "is_primary",
]

FROC_FIELDS = [
    "split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc", "arm", "neural_arm",
    "sigma_xy", "sigma_t", "interpolator", "catalog_sha256", "is_primary",
    "z", "tp", "fp", "fn", "precision", "recall", "event_f1", "fp_per_min_per_cell",
]

STRATA_FIELDS = [
    "split", "sample_id", "short_name", "lab", "photon_factor", "tier", "alloc", "arm", "neural_arm",
    "sigma_xy", "sigma_t", "interpolator", "is_primary",
    "stratum", "n_ref", "n_hit", "recall", "amp_ratio_med",
]

DIFF_FIELDS = [
    "photon_factor", "tier", "interpolator", "sample_id", "short_name", "lab",
    "contrast", "alloc_hi", "alloc_lo", "metric", "value_hi", "value_lo", "delta", "is_primary",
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


def _reach_txt(vals: list[Any], n_total: int = 5) -> str:
    """Mean of reached movies, or ``NA (k/5 reached)`` when any movie is unsupported."""
    fin = []
    for v in vals:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            fin.append(fv)
    if not fin:
        return f"NA (0/{n_total} reached)"
    if len(fin) < n_total:
        return f"NA ({len(fin)}/{n_total} reached)"
    return _f(float(np.mean(fin)))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _write_outputs(out_dir: Path, result: dict[str, Any]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_phase = result["per_phase_rows"]
    paired = result["paired_rows"]
    meta = result["meta"]
    froc_rows = result.get("froc_rows", [])
    strata_rows = result.get("strata_rows", [])

    # Hard consistency assertions BEFORE writing any CSV.
    meta["assertions"] = _assert_same_window_consistency(
        paired, strata_rows, meta.get("test_movies") or None)

    per_fields = PER_PHASE_FIELDS + ["stratum", "n_ref_stratum", "n_hit", "recall_stratum", "amp_ratio_med"]
    # Same is_primary rule as budget_froc.csv / budget_strata.csv: the main
    # tier4_dev_per_arm_per_snr linear contrast and the neural stage2_neural arms.
    for r in paired:
        r["is_primary"] = bool(
            (r.get("tier") == PRIMARY_TIER and r.get("interpolator") == "linear")
            or r.get("tier") == NEURAL_TIER
        )
    _write_csv(out_dir / "budget_per_phase.csv", per_fields, per_phase)
    _write_csv(out_dir / "budget_paired.csv", PAIRED_FIELDS, paired)
    _write_csv(out_dir / "budget_froc.csv", FROC_FIELDS, froc_rows)
    _write_csv(out_dir / "budget_strata.csv", STRATA_FIELDS, strata_rows)
    diff_rows = _build_diff_rows(paired)
    _write_csv(out_dir / "budget_paired_diffs.csv", DIFF_FIELDS, diff_rows)
    (out_dir / "budget_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    _write_report(out_dir / "p_budget.md", result, diff_rows)
    print(f"[P] wrote outputs to {out_dir}", flush=True)


def _sel_rows(rows: list[dict[str, Any]], *, split: str | None = "test", fac: str | None = None,
              tier: str | None = None, alloc: str | None = None, interp: str | None = None,
              arm: str | None = None) -> list[dict[str, Any]]:
    out = rows
    if split is not None:
        out = [r for r in out if str(r.get("split")) == split]
    if fac is not None:
        out = [r for r in out if str(r.get("photon_factor")) == fac]
    if tier is not None:
        out = [r for r in out if str(r.get("tier")) == tier]
    if alloc is not None:
        out = [r for r in out if str(r.get("alloc")) == alloc]
    if interp is not None:
        out = [r for r in out if str(r.get("interpolator")) == interp]
    if arm is not None:
        out = [r for r in out if str(r.get("arm") or r.get("neural_arm")) == arm]
    return out


def _diff_vals(diff_rows: list[dict[str, Any]], fac: str, tier: str, interp: str,
               contrast: str, metric: str = "event_f1") -> list[float]:
    vals = []
    for sid in TEST_MOVIES:
        hit = [x["delta"] for x in diff_rows
               if str(x.get("photon_factor")) == fac and str(x.get("tier")) == tier
               and str(x.get("interpolator")) == interp and str(x.get("contrast")) == contrast
               and str(x.get("sample_id")) == sid and str(x.get("metric")) == metric]
        vals.append(_num(hit[0]) if hit else float("nan"))
    return vals


def _gain_summary(fac: str, contrast: str, diffs: list[float]) -> str:
    finite = [float(x) for x in diffs if np.isfinite(float(x))]
    m5, ext = _mean(diffs), _mean(diffs[1:])
    lab4 = _mean([diffs[0], _mean(diffs[1:3]), diffs[3], diffs[4]])
    ext3 = _mean([_mean(diffs[1:3]), diffs[3], diffs[4]])
    wins = sum(float(x) > 0 for x in finite)
    return (f"| {fac} | {contrast} | " + " | ".join(_f(float(x)) for x in diffs)
            + f" | {_f(m5)} | {_f(ext)} | {_f(lab4)} | {_f(ext3)} | "
            + f"{_f(min(finite) if finite else float('nan'))} | {wins}/{len(finite)} |")


def _write_report(path: Path, result: dict[str, Any], diff_rows: list[dict[str, Any]]) -> None:
    paired = result["paired_rows"]
    per_phase = result.get("per_phase_rows", [])
    meta = result["meta"]
    strata_rows = result.get("strata_rows", [])
    test = [r for r in paired if str(r.get("split")) == "test"]
    neural = [r for r in test if str(r.get("tier")) == NEURAL_TIER]
    sel = meta.get("selected_params", {})
    movies_meta = meta.get("movies", {})

    L: list[str] = [
        "# R6 P｜25% 等扫描行预算三点分配（`ky1kt4 / ky2kt2 / ky4kt1`）",
        "",
        "## 物理前提与范围（务必先读）",
        "",
        "- **同 6× 噪声等行数对应定驻留时间 / 多平面分时扫描（如 4 层 Z 栈轮扫）或 25% 占空比消隐，不是 4× 连续积分曝光**；后者每帧积分 4× 光子，单帧 SNR 提高 2×，与本回放不等价。",
        "- **`P-C (ky4,kt1)` 承担 4× 帧切换 / Y 回扫开销**；真实共振扫描仪上的有效帧率须扣除回扫、切行与空程。本实验是**同原生帧网格的行预算回放**，不宣称实机加速。",
        "- **零泄露**：每部录像每光子档先用 `simulate_low_photon_movie(seed=20261209)` 生成**同一份**退化录像，三种掩码只改观测位置；干净原片仅用于构建冻结 raw-ADU 参考目录与专家 ROI，绝不用于逐臂缩放（无 `native_scale`）。",
        "- **统一 `raw_roi0` 口径**：原始 ADU 零点（不减 `dark_b0`）→ 已采帧逐帧像素级空间线性填充 → 像素级 3D 可分离高斯 → 无偏有符号线性 ROI 平均 → **ROI 轨迹层非负截断** → 各自轨迹 `P20` 作 `F0` → 冻结参考目录共享下限 `f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))` → `ΔF/F = (trace - F0)/max(max(F0,0), f0_floor)`。`signed`（无截断）与 `raw_pix0`（**真逐像素** `max(F_pix,0)` 后再 ROI 平均）仅作敏感性。局域峰前基线统一为 `[onset-5: onset)` 的 `np.mean`（对齐 `metrics/functional.py:840-854`）。",
        "- **冻结参考目录同源**：解析臂与 4 个神经臂（`r5_t0_corrected / r6_t1r_control / r6_t2r_full / unet3d_l1_psis_ky4`）在**同一 `[3,1597)` 有效窗、同一冻结目录 SHA256、同一 `n_ref`、同一 `f0_floor`、同一 Q1 计分函数**下独立评分；写出 CSV 前已硬断言每部测试片 × 每个倍率下各臂 `catalog_sha256 / n_ref / f0_floor` 严格一致。全窗 `[0,1600)` 的 `eval_r6_*.json` 仅作交叉对照（见末节，如实给出非零 `max|ΔF1|`）。",
        "- **逐起点独立**：`P-A` 4 起点、`P-B` 2 起点、`P-C` 1 起点；每起点在完整 `[0,1600)` 采帧、独立插值回完整时间轴、独立在 `[3,1597)` 评分，仅对指标取等权均值，**严禁先平均波形**。",
        "- **纯开发集锁参（零测试集挑优）**：全部平滑参数仅用 `00.08` 冻结目录开发网格锁定，共 4 档：`tier1_nosmooth (0,0)`、`tier3_dev_joint_pooled`（单一 `(σ_xy, σ_t)` 最大化 6 格等权平均开发 F1）、`tier3b_dev_per_snr_shared`（分倍率跨 A/B/C 共享）、`tier4_dev_per_arm_per_snr`（各臂按倍率独立）。**主配对对照统一为开发锁定的 `tier4_dev_per_arm_per_snr` (linear)**，`tier3_dev_joint_pooled` 与 `tier3b_dev_per_snr_shared` 并列作完整敏感性对照；已彻底删除测试片上 `max(tier3, tier4)` 的事后挑优。",
        "- **31 移位循环错时零对照**：对每次移位 `s=1..31`，先把全部 ROI 的 `(TP, FP, FN)` 汇总成该移位的**全片级** `F1_s`，再对 31 个全片 `F1_s` 取中位与 P95（不再按 ROI 混算）。",
        "",
        "### 精确行数核账（每起点，`[0,1600)` 采帧）",
        "",
        "| 录像 | H | 分配 | t0 | full_window_lines [0,T) | valid_window_lines [3,1597) | n_acquired_frames | n_frame_switches | mask_sha (前12位) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    seen_lines: set[tuple[str, str, int]] = set()
    for r in per_phase:
        if str(r.get("photon_factor")) != "1x" or str(r.get("interpolator")) != "linear":
            continue
        alloc = str(r.get("alloc"))
        tier = str(r.get("tier"))
        is_primary = tier == PRIMARY_TIER and alloc in PRIMARY_ALLOCS
        is_static = alloc == "P-C-static" and tier == "sensitivity"
        if not (is_primary or is_static):
            continue
        key = (str(r["sample_id"]), alloc, int(float(r["t0"])))
        if key in seen_lines:
            continue
        seen_lines.add(key)
        sid = str(r["sample_id"])
        label = {"P-C": "P-C (psis)"}.get(alloc, alloc)
        h_val = movies_meta.get(sid, {}).get("H", "")
        L.append(f"| {r['short_name']} | {h_val} | {label} | {int(float(r['t0']))} | "
                 f"{int(float(r['full_window_lines']))} | {int(float(r['valid_window_lines']))} | "
                 f"{int(float(r['n_acquired_frames']))} | {int(float(r['n_frame_switches']))} | {str(r['mask_sha'])[:12]} |")

    # Exact per-H valid-window line summary computed from the saved rows.
    rep_sid_by_h: dict[int, str] = {}
    for r in per_phase:
        if str(r.get("split")) != "test":
            continue
        sid = str(r["sample_id"])
        h_val = int(movies_meta.get(sid, {}).get("H", 0))
        if h_val and h_val not in rep_sid_by_h:
            rep_sid_by_h[h_val] = sid
    by_h: dict[int, dict[str, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    for r in per_phase:
        if str(r.get("photon_factor")) != "1x" or str(r.get("interpolator")) != "linear":
            continue
        if str(r.get("tier")) != PRIMARY_TIER:
            continue
        alloc = str(r.get("alloc"))
        if alloc not in PRIMARY_ALLOCS:
            continue
        sid = str(r["sample_id"])
        h_val = int(movies_meta.get(sid, {}).get("H", 0))
        if h_val and rep_sid_by_h.get(h_val) == sid:
            by_h[h_val][alloc].append((int(float(r.get("t0", 0))), int(float(r["valid_window_lines"]))))
    static_by_h: dict[int, list[int]] = defaultdict(list)
    for r in per_phase:
        if str(r.get("photon_factor")) == "1x" and str(r.get("interpolator")) == "linear" \
                and str(r.get("alloc")) == "P-C-static" and str(r.get("tier")) == "sensitivity":
            sid = str(r["sample_id"])
            h_val = int(movies_meta.get(sid, {}).get("H", 0))
            if h_val and rep_sid_by_h.get(h_val) == sid:
                static_by_h[h_val].append(int(float(r["valid_window_lines"])))
    L += [""]
    for h_val in sorted(by_h.keys(), reverse=True):
        pa = [v for _, v in sorted(by_h[h_val].get("P-A", []))]
        pb = [v for _, v in sorted(by_h[h_val].get("P-B", []))]
        pc = [v for _, v in sorted(by_h[h_val].get("P-C", []))]
        st = static_by_h.get(h_val, [])
        sid_names = sorted({str(r["short_name"]) for r in per_phase
                            if int(movies_meta.get(str(r["sample_id"]), {}).get("H", 0)) == h_val
                            and str(r.get("split")) == "test"})
        rep_short = ".".join(rep_sid_by_h.get(h_val, "").split(".")[-2:])
        seg = f"- `H={h_val}`（代表片 {rep_short}；同 H 共 {len(sid_names)} 部）`[3,1597)`："
        if pa:
            seg += "`P-A` 4 起点 = " + " / ".join(f"{v:,}" for v in pa) + f"（均值 {round(_mean(pa)):,}）"
        if pb:
            seg += f"；`P-B` 均值 {round(_mean(pb)):,}"
        if pc:
            seg += f"；`P-C` 均值 {round(_mean(pc)):,}"
        if st:
            extra = int(round(_mean(st)) - _mean(pc)) if pc else 0
            seg += f"；`P-C-static` = {round(_mean(st)):,}" + (f"（实多 {extra:,} 行）" if extra else "（与 P-C 相同）")
        seg += "。"
        L.append(seg)
    i0_ph = [r for r in per_phase if str(r.get("alloc")) == "I0_psis_st"]
    if i0_ph:
        i0_parts = []
        for sid in sorted({str(r["sample_id"]) for r in i0_ph}):
            rr = next(r for r in i0_ph if str(r["sample_id"]) == sid)
            i0_parts.append(f"{rr['short_name']} full={int(float(rr['full_window_lines'])):,}/valid={int(float(rr['valid_window_lines'])):,}")
        L.append("- `I0_psis_st`（时空混合 0.5，`ky=4,kt=1,psis`）真实扫描**行数**（`mask[:,:,0].sum()`，非像素数）：" + "；".join(i0_parts) + "。")
    L += [
        "",
        "行数核验：三种分配在 `H=512` 与 `H=498` 上全窗、有效窗扫描行数均精确相等（25%）；`n_frame_switches = n_acquired_frames - 1`（`P-A=399`、`P-B=799`、`P-C=1599`）。`P-B (ky2,kt2)` 按已采帧序号 `j%2` 轮换奇偶行，2 帧覆盖 100% 行。`P-C (psis)` 为 `[0,2,1,3]` 行相位轮换（`kt=1`）。`P-C-static` 为固定首行相位敏感性对照：`H=512` 行数与 `P-C` 相同（204,800），`H=498` 因固定 `phi=0` 每帧多 1 行（200,000 vs 199,200，实多 800 行）。",
        "",
        "### 线性插值可交换性与像素级 PCHIP 一致性验证",
        "",
        "| 录像 | 倍率 | 分配 | sigma_xy | sigma_t | 插值 | max abs diff (ADU) | max rel diff | 严格线性可交换 |",
        "|---|---|---|---:|---:|---|---:|---:|---|",
    ]
    for k, v in (meta.get("consistency") or {}).items():
        parts = str(k).split("|")
        if len(parts) < 6:
            continue
        L.append(f"| {'.'.join(parts[0].split('.')[-2:])} | {parts[1]} | {parts[2]} | {parts[3]} | {parts[4]} | "
                 f"{parts[5]} | {_num(v.get('max_abs_diff_adu')):.3e} | {_num(v.get('max_rel_diff')):.3e} | {v.get('exact_commutative')} |")
    L += ["",
          "线性情况下像素级时间插值与 ROI 级时间插值仅差 float32 舍入（最大相对差 < 1e-6，数学上严格可交换），因此主流程先提取 ROI 轨迹再插值，提速 >10×。PCHIP 为非线性插值，其像素级 vs ROI 级差异如实列出（最大相对差见上表，约 0.9%–2.4%），主结果采用 ROI 级 PCHIP，该差异作为插值实现敏感性如实报告；`P-C (kt=1)` 每帧均有观测，PCHIP 与 linear 恒等（不存在插帧），故 PCHIP 一致性仅在 `P-A / P-B` 上验证与报告。",
          "", "### 开发集 `00.08` 选参（仅此片，冻结参考目录，零测试集挑优）", ""]
    t3 = sel.get(TIER3, {})
    if t3:
        L.append(f"- **`{TIER3}`**（单一 `(σ_xy, σ_t)` 最大化 `00.08` 全部 6 格 `P-A/B/C × 1×/6×` 等权平均开发 F1）："
                 f"σ_xy={t3.get('sigma_xy')} px, σ_t={t3.get('sigma_t')} s，dev 6 格均值 F1 = {_f(t3.get('dev_mean_f1_6cell'), 6)}"
                 f"（注：此前在窗内重建目录下同参数为 0.2207304；统一冻结目录后为 {_f(t3.get('dev_mean_f1_6cell'), 6)}）。")
        if t3.get("top3"):
            L.append("  - 前 3 候选：" + "；".join(
                f"({c['sigma_xy']}, {c['sigma_t']})={_f(c['dev_mean_f1_6cell'], 6)}" for c in t3["top3"]))
    for tag in ("1x", "6x"):
        b = (sel.get(TIER3B) or {}).get(tag)
        if b:
            L.append(f"- **`{TIER3B}`** `{tag}`：σ_xy={b.get('sigma_xy')} px, σ_t={b.get('sigma_t')} s，dev 3 臂均值 F1 = {_f(b.get('dev_mean_f1_3arm'), 6)}"
                     + ("；前 3 候选：" + "；".join(f"({c['sigma_xy']}, {c['sigma_t']})={_f(c['dev_mean_f1_3arm'], 6)}" for c in (b.get("top3") or [])) if b.get("top3") else ""))
    for tag in ("1x", "6x"):
        t4 = (sel.get(PRIMARY_TIER) or {}).get(tag)
        if t4:
            L.append(f"- **`{PRIMARY_TIER}`** `{tag}`（主配对对照，各臂独立 dev 选参）：" + "；".join(
                f"{a}: σ_xy={v.get('sigma_xy')} px, σ_t={v.get('sigma_t')} s, dev F1={_f(v.get('dev_f1'), 6)}"
                for a, v in t4.items()))
    L.append(f"- **`{TIER1}`**：`(σ_xy=0, σ_t=0)` 无平滑。")
    L.append("")

    # ---- Main 4-tier comparison table ----
    L += ["## 四档开发锁定对照主结果（Event F1，5 测试片等权，linear；PCHIP 仅 P-A/P-B）", "",
          "| 倍率 | 对照档 | 插值 | P-A (ky1kt4) | P-B (ky2kt2) | P-C (ky4kt1) | 最优 | C−A | B−A | C−B |",
          "|---|---|---|---:|---:|---:|---|---:|---:|---:|"]
    tier_labels = [
        (TIER1, "无平滑 (0,0)"),
        ("tier2_fixed_0.8px_0.15s", "同参 (0.8px,0.15s)"),
        ("tier2_fixed_1.4px_0.3s", "同参 (1.4px,0.30s)"),
        (TIER3, "开发联合选参 (6 格 pooled)"),
        (TIER3B, "开发分 SNR 共享 (跨 A/B/C)"),
        (PRIMARY_TIER, "开发分 SNR 分臂 (主对照)"),
    ]
    for fac in ("1x", "6x"):
        for tier, label in tier_labels:
            for interp in ("linear", "pchip"):
                if interp == "pchip" and tier not in (TIER1, TIER3):
                    continue
                by = {}
                for a in PRIMARY_ALLOCS:
                    rows_a = _sel_rows(test, fac=fac, tier=tier, alloc=a, interp=interp)
                    by[a] = _mean([r["event_f1"] for r in rows_a])
                if interp == "pchip":
                    by["P-C"] = float("nan")
                    if not (np.isfinite(by["P-A"]) or np.isfinite(by["P-B"])):
                        continue
                best = max(by, key=lambda k: (by[k] if np.isfinite(by[k]) else -1.0))
                L.append(f"| {fac} | {label} | {interp} | {_f(by['P-A'])} | {_f(by['P-B'])} | {_f(by['P-C'])} | {best} | "
                         f"{_f(by['P-C'] - by['P-A'])} | {_f(by['P-B'] - by['P-A'])} | {_f(by['P-C'] - by['P-B'])} |")
    L += ["", "注：`P-C (kt=1)` 每帧均有观测，PCHIP 与 linear 恒等，故不重复列 PCHIP 行。所有参数均为 `00.08` 纯开发集锁定，未用任何测试片挑参。",
          ""]

    # ---- Neural vs analytic sensitivity table across the 3 dev-locked tiers ----
    if neural:
        L += ["### 神经臂 vs 解析臂：三档开发锁定解析对照敏感性（Event F1 逐片配对差，5 测试片等权）", "",
              "| 倍率 | 解析对照档 | 对比（神经 − 解析） | 5片均值 | 4外片 | 最差片 | 逐片胜负比 |",
              "|---|---|---|---:|---:|---:|---|"]
        for fac in ("1x", "6x"):
            for tier in (PRIMARY_TIER, TIER3, TIER3B):
                for arm in NEURAL_CACHE_ARMS.values():
                    for alloc in PRIMARY_ALLOCS:
                        contrast = f"{arm} - {alloc}_analytic"
                        vals = _diff_vals(diff_rows, fac, tier, "linear", contrast, "event_f1")
                        fin = [v for v in vals if np.isfinite(v)]
                        if not fin:
                            continue
                        wins = sum(v > 0 for v in fin)
                        L.append(f"| {fac} | `{tier}` | {arm} − {alloc}_analytic | {_f(_mean(vals))} | "
                                 f"{_f(_mean(vals[1:]))} | {_f(min(fin))} | {wins}/{len(fin)} |")
        # Explicit sign-flip disclosure computed from data (no hard-coded claim).
        L += ["", "**口径敏感性显式披露（同一开发锁定定义下，解析对照档改变部分系统对比的符号）**："]
        flip_names: list[str] = []
        for fac in ("1x", "6x"):
            for arm in NEURAL_CACHE_ARMS.values():
                for alloc in PRIMARY_ALLOCS:
                    means = []
                    vals_txt = []
                    for tier in (PRIMARY_TIER, TIER3, TIER3B):
                        vals = _diff_vals(diff_rows, fac, tier, "linear", f"{arm} - {alloc}_analytic", "event_f1")
                        mv = _mean(vals)
                        means.append(mv)
                        vals_txt.append(f"`{tier}`={_f(mv)}")
                    if any(np.isfinite(x) for x in means):
                        fin = [x for x in means if np.isfinite(x)]
                        if min(fin) < 0 < max(fin):
                            flip_names.append(f"`{fac}` {arm} − {alloc}_analytic")
                        L.append(f"- `{fac}` {arm} − {alloc}_analytic：" + "；".join(vals_txt))
        L.append("")
        if flip_names:
            L.append("符号翻转对比：" + "、".join(flip_names) + "。")
        else:
            L.append("本次无符号翻转对比。")
        L.append("")

    # ---- Per-movie paired diff tables ----
    L += ["## 逐片配对差 `C−A` / `B−A` / `C−B`（Event F1，含 5 片均值/4 外片/4 室等权/3 外室等权/最差片）", ""]
    for fac in ("1x", "6x"):
        for tier in (PRIMARY_TIER, TIER3, TIER3B):
            L += [f"### `{fac}` · `{tier}` · linear" + ("（主对照）" if tier == PRIMARY_TIER else "（敏感性）"), "",
                  "| 对比 | 02.01 (Svoboda) | 01.00 (Hausser) | 01.01 (Hausser) | 03.00 (Losonczy) | 04.00 (Harvey) | 5 片均值 | 4 外片 | 4 室等权 | 3 外室等权 | 最差片 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
            for contrast in ("C-A", "B-A", "C-B"):
                per_movie = _diff_vals(diff_rows, fac, tier, "linear", contrast, "event_f1")
                m5 = _mean(per_movie)
                m_ext = _mean(per_movie[1:])
                m_4lab = _mean([per_movie[0], _mean(per_movie[1:3]), per_movie[3], per_movie[4]])
                m_3ext_lab = _mean([_mean(per_movie[1:3]), per_movie[3], per_movie[4]])
                worst = min((v for v in per_movie if np.isfinite(v)), default=float("nan"))
                L.append(f"| {contrast} | " + " | ".join(_f(v) for v in per_movie)
                         + f" | {_f(m5)} | {_f(m_ext)} | {_f(m_4lab)} | {_f(m_3ext_lab)} | {_f(worst)} |")
            L.append("")

    # ---- Full metric summary (primary tier) ----
    L += [f"## 完整指标汇总（5 测试片等权，`{PRIMARY_TIER}` linear 主对照；`P-C-static` 固定参数分列，`I0_psis_st` 为同口径时空混合对照）", "",
          "| 倍率 | 分配 | F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | 全参考 ADU 峰高中位偏差 | 全参考峰高偏差中位% | Pearson r | 31 移位 null F1 中位 / P95 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for fac in ("1x", "6x"):
        entries: list[tuple[str, list[dict[str, Any]]]] = []
        for a in PRIMARY_ALLOCS:
            entries.append((a, _sel_rows(test, fac=fac, tier=PRIMARY_TIER, alloc=a, interp="linear")))
        for sxy, st in ((0.8, 0.15), (1.4, 0.30)):
            entries.append((f"P-C-static ({sxy}px,{st}s)",
                            [r for r in test if str(r.get("photon_factor")) == fac
                             and str(r.get("alloc")) == "P-C-static"
                             and abs(_num(r.get("sigma_xy")) - sxy) < 1e-9
                             and abs(_num(r.get("sigma_t")) - st) < 1e-9]))
        entries.append(("I0_psis_st", _sel_rows(test, fac=fac, alloc="I0_psis_st")))
        for label, sel_rows in entries:
            if not sel_rows:
                continue
            L.append(f"| {fac} | {label} | {_f(_mean([r.get('event_f1') for r in sel_rows]))} | "
                     + " | ".join(_f(_mean([r.get(k) for r in sel_rows])) for k in (
                         "precision", "recall", "fp_per_min_per_cell", "onset_lag_abs_ms",
                         "ref_peak_adu_err_med", "ref_peak_pct_err_med", "pearson_r"))
                     + f" | {_f(_mean([r.get('null_f1_median') for r in sel_rows]))} / {_f(_mean([r.get('null_f1_p95') for r in sel_rows]))} |")
    L += ["", "注：`P-C-static` 与 `I0_psis_st` 为敏感性对照臂，未计算 FROC / 31 移位 null / 分层诊断（表中为 NA）；正式三臂 `P-A/P-B/P-C` 与 4 个神经臂的诊断均在 `[3,1597)` 同窗同目录下计算。", ""]

    # ---- Neural arms table ----
    if neural:
        L += [f"## 神经恢复臂（同窗 `[3,1597)` 冻结目录独立评分；NPZ `mu` 按 `scale*mu+offset`，不减 `dark_b0`）", "",
              "| 倍率 | 模型 | 5片 F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | 全参考 ADU 峰高偏差 | 全参考峰高偏差% | Pearson r | null F1 中位/P95 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for fac in ("1x", "6x"):
            for neural_arm, cache_arm in NEURAL_CACHE_ARMS.items():
                sel_rows = _sel_rows(neural, fac=fac, arm=cache_arm)
                if not sel_rows:
                    continue
                L.append(f"| {fac} | {cache_arm} ({neural_arm}) | "
                         + " | ".join(_f(_mean([r.get(k) for r in sel_rows])) for k in
                                      ("event_f1", "precision", "recall", "fp_per_min_per_cell",
                                       "onset_lag_abs_ms", "ref_peak_adu_err_med",
                                       "ref_peak_pct_err_med", "pearson_r"))
                         + f" | {_f(_mean([r.get('null_f1_median') for r in sel_rows]))}/{_f(_mean([r.get('null_f1_p95') for r in sel_rows]))} |")
        L += ["", "神经臂 `obs_hit` 全 1（每帧均有同帧观测），其参考事件全部归入 `obs_same_frame` 分层（`obs_no_observed_frame` 为空）。", ""]

    # ---- FROC anchor table ----
    L += ["### 固定 z 网格 FROC（Recall @ FP/min/cell = 1.5 / 2.0 / 3.0，19 点 z=1.5..6.0 步 0.25；左端未达严格返回 NA）", "",
          "| 倍率 | 臂 | 类型 | Recall@1.5 | Recall@2.0 | Recall@3.0 | 未达锚点的测试片 |",
          "|---|---|---|---:|---:|---:|---|"]
    for fac in ("1x", "6x"):
        for a in PRIMARY_ALLOCS:
            sel_rows = _sel_rows(test, fac=fac, tier=PRIMARY_TIER, alloc=a, interp="linear")
            if not sel_rows:
                continue
            cells = []
            missing_txt = []
            for key in ("recall_at_fp_1.5", "recall_at_fp_2.0", "recall_at_fp_3.0"):
                vals = [r.get(key) for r in sel_rows]
                cells.append(_reach_txt(vals, 5))
                miss = [str(r.get("short_name")) for r, v in zip(sel_rows, vals)
                        if not np.isfinite(_num(v))]
                if miss:
                    missing_txt.append(f"{key.replace('recall_at_fp_', '')}: {','.join(miss)}")
            L.append(f"| {fac} | {a}_analytic | analytic (tier4 linear) | " + " | ".join(cells)
                     + " | " + ("; ".join(missing_txt) if missing_txt else "—") + " |")
        for neural_arm, cache_arm in NEURAL_CACHE_ARMS.items():
            sel_rows = _sel_rows(neural, fac=fac, arm=cache_arm)
            if not sel_rows:
                continue
            cells = []
            missing_txt = []
            for key in ("recall_at_fp_1.5", "recall_at_fp_2.0", "recall_at_fp_3.0"):
                vals = [r.get(key) for r in sel_rows]
                cells.append(_reach_txt(vals, 5))
                miss = [str(r.get("short_name")) for r, v in zip(sel_rows, vals)
                        if not np.isfinite(_num(v))]
                if miss:
                    missing_txt.append(f"{key.replace('recall_at_fp_', '')}: {','.join(miss)}")
            L.append(f"| {fac} | {cache_arm} | neural | " + " | ".join(cells)
                     + " | " + ("; ".join(missing_txt) if missing_txt else "—") + " |")
    L += ["", "`NA (k/5 reached)` 表示该锚点低于至少 `5-k` 部测试片 FROC 曲线的最小可达 `fp_per_min_per_cell`，严格按不支持处理（绝不左端夹紧虚报）。", ""]

    # ---- Strata table ----
    L += ["### 分层统计（按参考事件时程与观测帧命中；0 命中事件保留分母；tier4 linear 解析臂 + 神经臂）", "",
          "| 倍率 | 臂 | 层 | n_ref | n_hit | recall | amp_ratio_med |",
          "|---|---|---|---:|---:|---:|---:|"]
    stratum_names = ("all_ref", "duration_short", "duration_long", "obs_same_frame", "obs_no_observed_frame")
    for fac in ("1x", "6x"):
        arm_specs = [(f"{a}_analytic", PRIMARY_TIER, a) for a in PRIMARY_ALLOCS]
        arm_specs += [(cache_arm, NEURAL_TIER, "P-C") for cache_arm in NEURAL_CACHE_ARMS.values()]
        for arm_name, tier, alloc in arm_specs:
            sel_rows = [r for r in strata_rows
                        if str(r.get("photon_factor")) == fac and str(r.get("tier")) == tier
                        and str(r.get("arm") or r.get("neural_arm")) == arm_name
                        and (str(r.get("interpolator")) == ("model" if tier == NEURAL_TIER else "linear"))]
            if not sel_rows:
                continue
            for sk in stratum_names:
                ss = [r for r in sel_rows if str(r.get("stratum")) == sk]
                if ss:
                    L.append(f"| {fac} | {arm_name} | {sk} | {_f(_mean([r['n_ref'] for r in ss]), 1)} | "
                             f"{_f(_mean([r['n_hit'] for r in ss]), 1)} | {_f(_mean([r['recall'] for r in ss]))} | "
                             f"{_f(_mean([r['amp_ratio_med'] for r in ss]))} |")
    L.append("")

    # ---- Gain decomposition (dev-locked comparators; NO per-movie max tier selection) ----
    if neural:
        L += ["## 核心增益分解（Event F1，按片配对；解析对照全部为开发集锁定，无测试片挑优）", "",
              "主对照为开发锁定 `tier4_dev_per_arm_per_snr` (linear)：采样分配对比 `P-B−P-A`、`P-C−P-A`、`P-C−P-B`；同输入模型增益 `T2R−T1R`；系统增益 `T2R − P-A/P-B/P-C analytic`、`T0 − P-A/P-B/P-C analytic`、`UNet3D − P-C analytic`。",
              "",
              "| 倍率 | 对比 | 02.01 | 01.00 | 01.01 | 03.00 | 04.00 | 5片均值 | 4外片 | 4室等权 | 3外室等权 | 最差片 Δ | 逐片胜负比 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for fac in ("1x", "6x"):
            for contrast in ("C-A", "B-A", "C-B"):
                vals = _diff_vals(diff_rows, fac, PRIMARY_TIER, "linear", contrast, "event_f1")
                L.append(_gain_summary(fac, f"analytic {contrast} (tier4)", vals))
            for arm in ("r6_t2r_full", "r6_t1r_control", "r5_t0_corrected", "unet3d_l1_psis_ky4"):
                for alloc in PRIMARY_ALLOCS:
                    vals = _diff_vals(diff_rows, fac, PRIMARY_TIER, "linear",
                                      f"{arm} - {alloc}_analytic", "event_f1")
                    L.append(_gain_summary(fac, f"{arm} − {alloc}_analytic (tier4)", vals))
            for a, b in (("r6_t2r_full", "r6_t1r_control"), ("r6_t2r_full", "r5_t0_corrected"),
                         ("r6_t1r_control", "r5_t0_corrected")):
                vals = _diff_vals(diff_rows, fac, NEURAL_TIER, "model", f"{a} - {b}", "event_f1")
                L.append(_gain_summary(fac, f"{a} − {b}", vals))
        L += ["", "### 增益分解敏感性（同口径并列 `tier3_dev_joint_pooled` 与 `tier3b_dev_per_snr_shared`）", "",
              "| 倍率 | 解析对照档 | 对比 | 5片均值 | 4外片 | 最差片 | 逐片胜负比 |",
              "|---|---|---|---:|---:|---:|---|"]
        for fac in ("1x", "6x"):
            for tier in (TIER3, TIER3B):
                for contrast, label in (("C-A", "analytic C−A"), ("B-A", "analytic B−A"), ("C-B", "analytic C−B")):
                    vals = _diff_vals(diff_rows, fac, tier, "linear", contrast, "event_f1")
                    fin = [v for v in vals if np.isfinite(v)]
                    L.append(f"| {fac} | `{tier}` | {label} | {_f(_mean(vals))} | {_f(_mean(vals[1:]))} | "
                             f"{_f(min(fin) if fin else float('nan'))} | {sum(v > 0 for v in fin)}/{len(fin)} |")
                for arm in ("r6_t2r_full", "r5_t0_corrected"):
                    for alloc in PRIMARY_ALLOCS:
                        vals = _diff_vals(diff_rows, fac, tier, "linear", f"{arm} - {alloc}_analytic", "event_f1")
                        fin = [v for v in vals if np.isfinite(v)]
                        L.append(f"| {fac} | `{tier}` | {arm} − {alloc}_analytic | {_f(_mean(vals))} | {_f(_mean(vals[1:]))} | "
                                 f"{_f(min(fin) if fin else float('nan'))} | {sum(v > 0 for v in fin)}/{len(fin)} |")
        _flip: list[str] = []
        for fac in ("1x", "6x"):
            for arm in NEURAL_CACHE_ARMS.values():
                for alloc in PRIMARY_ALLOCS:
                    ms = [_mean(_diff_vals(diff_rows, fac, t, "linear", f"{arm} - {alloc}_analytic", "event_f1"))
                          for t in (PRIMARY_TIER, TIER3, TIER3B)]
                    fin = [x for x in ms if np.isfinite(x)]
                    if fin and min(fin) < 0 < max(fin):
                        _flip.append(f"`{fac}` {arm} − {alloc}_analytic")
        _t2pb = []
        for t in (PRIMARY_TIER, TIER3, TIER3B):
            _t2pb.append(f"`{t}`={_f(_mean(_diff_vals(diff_rows, '1x', t, 'linear', 'r6_t2r_full - P-B_analytic', 'event_f1')))}")
        L += ["", "诚实披露：系统对比的符号随解析对照档定义而变；本次实测符号翻转对比：" + ("、".join(_flip) if _flip else "无")
              + "。`1× T2R − P-B` 三档分别为 " + " / ".join(_t2pb) + "（以实测为准，不预设符号）。P-A/P-B 没有对应神经重训模型，P-C 的 4× 帧切换/Y 回扫成本未折算为吞吐量，不可外推成同预算神经模型公平比较。", ""]

    # ---- Cross-check vs full-window eval JSON ----
    cc = meta.get("neural_eval_json_crosscheck") or {}
    if cc and cc.get("by_arm_factor"):
        L += ["## 神经臂同窗 `[3,1597)` 与全窗 `[0,1600)` `eval_r6_*.json` 的交叉对照（如实报告非零差）", "",
              "| 倍率 | 模型 | 同窗 5片均值 F1 | 全窗 eval JSON 5片均值 F1 | 均值 ΔF1 | max|ΔF1| | max|ΔP| | max|ΔR| | max|ΔFP/min/cell| |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in cc["by_arm_factor"]:
            L.append(f"| {row['photon_factor']} | {row['arm']} | {_f(row['same_window_mean_f1'])} | "
                     f"{_f(row['eval_json_mean_f1'])} | {_f(row['mean_delta_f1'])} | {_f(row['max_abs_delta_f1'])} | "
                     f"{_f(row['max_abs_delta_precision'])} | {_f(row['max_abs_delta_recall'])} | "
                     f"{_f(row['max_abs_delta_fp_per_min_per_cell'])} |")
        L += ["", f"逐片对照 {cc.get('n_rows_compared')} 行，总 `max|ΔF1|` = {_f(cc.get('max_abs_delta_f1_overall'), 6)}。"
                  + str(cc.get("explanation", "")) + " 同窗 `n_ref`（如 02.01 为 3420）与全窗 eval JSON `n_ref`（3424）之差即来自 6 帧边界窗。", ""]

    # ---- Known boundaries ----
    L += ["## 已知边界与负结果",
          "- 解析臂在 `P-A` 的实采帧率为 `fps/4`（`1.69–2.0 Hz`），故 `sigma_t=0.15 s` 仅约 `0.25–0.30` 帧；已扩网格至 `0.50 s` 并全报四档对照。",
          "- 31 移位循环错时负对照给出同片预测事件的全片级零分布（每次移位先在全片全部 ROI 上累计 TP/FP/FN 再算 F1，再取 31 个全片 F1 的中位与 P95）；若主 F1 与 null P95 接近，说明该片信号近随机，应如实保留负结果。",
          "- `P-B` 的奇偶行轮换由已采帧 `j%2` 驱动；若实机扫描控制器仅支持固定首行相位（`static`），见 `P-C-static` 敏感性行（`H=498` 实多 800 行）。",
          "- `P-C (kt=1)` 每帧均有观测，PCHIP 与 linear 恒等；PCHIP 像素级一致性仅在 `P-A / P-B` 验证。",
          f"- Stage 2 神经缓存接入 {meta.get('neural_arms', 0)} 条测试臂记录（4 臂 × 5 片 × 2 倍率 = 40）；全部在 `[3,1597)` 同窗同冻结目录下独立评分，未用全窗 eval JSON 覆盖；断言结果：{json.dumps(meta.get('assertions', {}), ensure_ascii=False)}。",
          f"- 全实验 CPU 耗时 {float(meta.get('elapsed_s', result.get('elapsed_s', 0.0))):.1f} s（workers={meta.get('workers')}）；固定噪声种子 {NOISE_SEED}；完整逐起点数据见 `budget_per_phase.csv`，配对汇总见 `budget_paired.csv`，FROC 见 `budget_froc.csv`，分层见 `budget_strata.csv`，配对差见 `budget_paired_diffs.csv`，元数据与开发网格见 `budget_meta.json`。",
          ""]
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"[P] wrote report to {path}", flush=True)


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
    # Keep derived meta fields consistent with the saved CSVs (no recompute of scores).
    for k, v in (meta.get("consistency") or {}).items():
        if isinstance(v, dict) and "max_rel_diff" in v:
            v["exact_commutative"] = bool(str(k).endswith("|linear") and _num(v["max_rel_diff"]) < 1e-6)
    meta["neural_eval_json_crosscheck"] = _neural_eval_json_crosscheck(paired, out_dir)
    meta["assertions"] = _assert_same_window_consistency(
        paired, strata, meta.get("test_movies") or None)
    (out_dir / "budget_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    diff_rows = _build_diff_rows(paired)
    result = {
        "paired_rows": paired, "per_phase_rows": per_phase, "strata_rows": strata,
        "meta": meta, "elapsed_s": float(meta.get("elapsed_s", 0.0)),
    }
    _write_report(out_dir / "p_budget.md", result, diff_rows)


def run_full_experiment(
    *,
    cache: Path = DEFAULT_CACHE,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_frames: int = DEFAULT_MAX_FRAMES,
    neural_pred_dir: Path | None = None,
    write_final: bool = True,
    movies: list[str] | None = None,
    workers: int = 8,
    catalog_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the complete P-budget experiment on CPU (dev grid -> test arms + neural)."""
    cache = Path(cache)
    out_dir = Path(out_dir)
    if catalog_dir is None:
        catalog_dir = out_dir / "catalogs"
    catalog_dir = Path(catalog_dir)
    noise_stats = json.loads((cache / "noise_stats.json").read_text(encoding="utf-8"))
    test_movies = list(movies or TEST_MOVIES)
    workers = max(1, int(workers))
    t_start = time.perf_counter()
    meta: dict[str, Any] = {
        "movies": {}, "consistency": {}, "selected_params": {}, "neural_arms": 0,
        "workers": workers, "catalog_dir": str(catalog_dir),
        "valid_window": [VALID_BOUNDARY, int(max_frames) - VALID_BOUNDARY],
        "noise_seed": NOISE_SEED,
        "scoring_contract": "Q1 raw_roi0 on [3,1597); frozen catalog SHA shared by analytic and neural arms",
    }
    for sid in [DEV_MOVIE] + test_movies:
        rec, movie_mmap, rois = _load_movie_entry(cache, sid)
        native = np.asarray(movie_mmap[: min(int(max_frames), int(movie_mmap.shape[0]))], dtype=np.float32)
        vs, ve = VALID_BOUNDARY, int(native.shape[0]) - VALID_BOUNDARY
        cat = _load_frozen_catalog(native[vs:ve], rois, fps_hz=float(rec["fps_hz"]),
                                   sample_id=sid, catalog_dir=catalog_dir)
        ns = noise_stats[sid]
        meta["movies"][sid] = {
            "split": "dev" if sid == DEV_MOVIE else "test",
            "short_name": ".".join(sid.split(".")[-2:]),
            "lab": LAB_OF.get(sid, str(rec.get("lab", "unknown"))),
            "fps_hz": float(rec["fps_hz"]), "T": int(native.shape[0]),
            "H": int(native.shape[1]), "W": int(native.shape[2]),
            "valid": [vs, ve], "n_rois": int(rois.shape[0]),
            "n_ref_events": int(sum(len(e["peaks"]) for e in cat["events"])),
            "n_ref_events_full_video": int(cat["catalog_payload"]["n_events"]),
            "f0_floor": float(cat["f0_floor"]), "catalog_sha256": str(cat["catalog_sha256"]),
            "catalog_file": Path(cat["catalog_file"]).name,
            "alpha_adu": float(ns["alpha_adu"]), "read_var_adu": float(ns["read_var_adu"]),
            "dark_pedestal_b0": float(ns["dark_pedestal_b0"]),
        }
        print(f"[P] {meta['movies'][sid]['split']} {sid} T={native.shape[0]} H={native.shape[1]} W={native.shape[2]} "
              f"FPS={rec['fps_hz']} ROIs={rois.shape[0]} ref={meta['movies'][sid]['n_ref_events']} "
              f"floor={cat['f0_floor']:.4f} sha={cat['catalog_sha256'][:12]}", flush=True)
        del native

    # ---- Stage A: pure dev-set (00.08) 4x4 grid ----
    dev_tasks = []
    for factor in PHOTON_FACTORS:
        for alloc in ALLOCATIONS:
            dev_tasks.append({
                "cache": str(cache), "catalog_dir": str(catalog_dir), "sample_id": DEV_MOVIE,
                "factor": float(factor), "alloc": alloc, "max_frames": int(max_frames),
            })
    grid: dict[tuple[float, str, float, float], float] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_dev_grid_task, t) for t in dev_tasks]
            for fut in as_completed(futs):
                grid.update(fut.result()["scores"])
                print(f"[P] dev grid task done ({time.perf_counter() - t_start:.1f}s)", flush=True)
    else:
        for t in dev_tasks:
            grid.update(_dev_grid_task(t)["scores"])
    selected = _dev_select_params(grid)
    meta["selected_params"] = {
        "dev_movie": DEV_MOVIE,
        "definition": (
            "All smoothing parameters are locked on dev 00.08 only (frozen catalog). "
            "tier3_dev_joint_pooled: one (sigma_xy, sigma_t) maximizing the equal-weight mean over 6 dev cells "
            "(P-A/B/C x 1x/6x). tier3b_dev_per_snr_shared: per factor, one (sigma_xy, sigma_t) shared across A/B/C. "
            "tier4_dev_per_arm_per_snr: per factor per arm independent dev argmax (PRIMARY paired contrast). "
            "Zero test-set selection; the former per-movie max(tier3, tier4) comparator is deleted."
        ),
        "grid": {f"{f:g}x|{a}|{sxy:g}|{st:g}": float(v) for (f, a, sxy, st), v in sorted(grid.items())},
        **selected,
    }
    print("[P] dev selected:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "top3"}
                                           for k, v in selected.items()}, ensure_ascii=False), flush=True)

    # ---- Stage B: test movies x factors x allocation groups (+ neural arms) ----
    groups = ["P-A", "P-B", "P-C", "P-C-static"]
    if neural_pred_dir is not None:
        groups.append("neural")
    test_tasks = []
    for sid in test_movies:
        for factor in PHOTON_FACTORS:
            for g in groups:
                test_tasks.append({
                    "cache": str(cache), "out_dir": str(out_dir), "catalog_dir": str(catalog_dir),
                    "sample_id": sid, "factor": float(factor), "group": g,
                    "params": selected, "max_frames": int(max_frames),
                    "noise_stats": noise_stats[sid],
                    "neural_pred_dir": str(neural_pred_dir) if neural_pred_dir is not None else None,
                })
    per_phase_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    froc_rows: list[dict[str, Any]] = []
    strata_rows: list[dict[str, Any]] = []

    def _absorb(res: dict[str, Any]) -> None:
        per_phase_rows.extend(res.get("per_phase", []))
        paired_rows.extend(res.get("paired", []))
        froc_rows.extend(res.get("froc", []))
        strata_rows.extend(res.get("strata", []))
        extra = res.get("extra") or {}
        if extra.get("consistency"):
            meta["consistency"].update(extra["consistency"])
        if extra.get("blind") and res.get("paired"):
            first = res["paired"][0]
            sid = str(first["sample_id"])
            fac = str(first["photon_factor"])
            meta["movies"].setdefault(sid, {})[f"blind_{fac}"] = extra["blind"]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_test_group_task, t): (t["sample_id"], t["factor"], t["group"]) for t in test_tasks}
            for fut in as_completed(futs):
                _absorb(fut.result())
                print(f"[P] test task done {futs[fut]} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    else:
        for t in test_tasks:
            _absorb(_test_group_task(t))

    # Deterministic ordering of every output table.
    per_phase_rows.sort(key=lambda r: (str(r.get("split")), str(r.get("sample_id")), str(r.get("photon_factor")),
                                       str(r.get("tier")), str(r.get("alloc")), str(r.get("interpolator")),
                                       int(float(r.get("t0", 0)))))
    paired_rows.sort(key=lambda r: (str(r.get("split")), str(r.get("sample_id")), str(r.get("photon_factor")),
                                    str(r.get("tier")), str(r.get("alloc")), str(r.get("interpolator")),
                                    str(r.get("arm"))))
    froc_rows.sort(key=lambda r: (str(r.get("sample_id")), str(r.get("photon_factor")), str(r.get("tier")),
                                  str(r.get("alloc")), str(r.get("interpolator")), str(r.get("arm")),
                                  float(r.get("z", 0.0))))
    strata_rows.sort(key=lambda r: (str(r.get("sample_id")), str(r.get("photon_factor")), str(r.get("tier")),
                                    str(r.get("alloc")), str(r.get("interpolator")), str(r.get("arm")),
                                    str(r.get("stratum"))))

    meta["test_movies"] = test_movies
    meta["neural_arms"] = sum(1 for r in paired_rows if str(r.get("tier")) == NEURAL_TIER)
    meta["neural_eval_json_crosscheck"] = _neural_eval_json_crosscheck(paired_rows, out_dir)
    meta["assertions"] = _assert_same_window_consistency(paired_rows, strata_rows, test_movies)
    result = {
        "per_phase_rows": per_phase_rows, "paired_rows": paired_rows,
        "froc_rows": froc_rows, "strata_rows": strata_rows, "meta": meta,
        "elapsed_s": time.perf_counter() - t_start,
    }
    meta["elapsed_s"] = result["elapsed_s"]
    if write_final:
        _write_outputs(out_dir, result)
    return result


def merge_neural_cache(*, cache: Path, out_dir: Path, neural_pred_dir: Path,
                       max_frames: int = DEFAULT_MAX_FRAMES, workers: int = 1,
                       catalog_dir: Path | None = None) -> None:
    """Recompute Stage-2 neural rows (same-window [3,1597)) and merge into saved CSVs."""
    out_dir = Path(out_dir)
    if catalog_dir is None:
        catalog_dir = out_dir / "catalogs"

    def load_rows(name: str) -> list[dict[str, Any]]:
        with (out_dir / name).open(encoding="utf-8", newline="") as fh:
            return [{k: _cast_csv_value(v) for k, v in r.items()} for r in csv.DictReader(fh)]

    paired = load_rows("budget_paired.csv")
    per_phase = load_rows("budget_per_phase.csv")
    froc_rows = load_rows("budget_froc.csv")
    strata_rows = load_rows("budget_strata.csv")
    meta = json.loads((out_dir / "budget_meta.json").read_text(encoding="utf-8"))
    movies_meta = meta.get("movies", {})
    # Normalize legacy analytic rows (add explicit arm / f0_floor when absent).
    for r in paired + per_phase:
        if str(r.get("tier")) == NEURAL_TIER:
            continue
        alloc = str(r.get("alloc"))
        if not isinstance(r.get("arm"), str) or not r.get("arm"):
            r["arm"] = f"{alloc}_analytic"
        if not np.isfinite(_num(r.get("f0_floor"))):
            sid = str(r.get("sample_id"))
            r["f0_floor"] = float(movies_meta.get(sid, {}).get("f0_floor", float("nan")))
    paired = [r for r in paired if str(r.get("tier")) != NEURAL_TIER]
    froc_rows = [r for r in froc_rows if str(r.get("tier")) != NEURAL_TIER]
    strata_rows = [r for r in strata_rows if str(r.get("tier")) != NEURAL_TIER]
    noise_stats = json.loads((Path(cache) / "noise_stats.json").read_text(encoding="utf-8"))
    tasks = [{
        "cache": str(cache), "out_dir": str(out_dir), "catalog_dir": str(catalog_dir),
        "sample_id": sid, "factor": float(f), "group": "neural", "params": {},
        "max_frames": int(max_frames), "noise_stats": noise_stats[sid],
        "neural_pred_dir": str(neural_pred_dir),
    } for sid in TEST_MOVIES for f in PHOTON_FACTORS]
    if int(workers) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for res in ex.map(_test_group_task, tasks):
                paired.extend(res["paired"]); froc_rows.extend(res["froc"]); strata_rows.extend(res["strata"])
    else:
        for t in tasks:
            res = _test_group_task(t)
            paired.extend(res["paired"]); froc_rows.extend(res["froc"]); strata_rows.extend(res["strata"])
    meta.setdefault("test_movies", list(TEST_MOVIES))
    meta["neural_arms"] = sum(1 for r in paired if str(r.get("tier")) == NEURAL_TIER)
    meta["neural_eval_json_crosscheck"] = _neural_eval_json_crosscheck(paired, out_dir)
    result = {
        "per_phase_rows": per_phase, "paired_rows": paired, "froc_rows": froc_rows,
        "strata_rows": strata_rows, "meta": meta, "elapsed_s": float(meta.get("elapsed_s", 0.0)),
    }
    _write_outputs(out_dir, result)


def main() -> int:
    parser = argparse.ArgumentParser(description="R6 P equal-line-budget analytic experiment (CPU only)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--catalog-dir", type=Path, default=None,
                        help="Frozen raw-ADU catalog directory (default: <out-dir>/catalogs)")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--neural-pred-dir", type=Path, default=None,
                        help="Stage-2 neural prediction cache directory (never used for param selection)")
    parser.add_argument("--workers", type=int, default=8,
                        help="CPU worker processes (pure CPU; keep OMP_NUM_THREADS small)")
    parser.add_argument("--dry-run", action="store_true", help="Do not write output files")
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild p_budget.md from existing CSVs + budget_meta.json without recomputing")
    parser.add_argument("--neural-only", action="store_true",
                        help="Recompute neural NPZ traces (same-window) and merge into existing analytic CSVs")
    parser.add_argument("--movies", nargs="*", default=None, help="Override test movie subset")
    args = parser.parse_args()
    if args.report_only:
        rebuild_report_from_csv(args.out_dir)
        return 0
    if args.neural_only:
        if args.neural_pred_dir is None:
            parser.error("--neural-only requires --neural-pred-dir")
        merge_neural_cache(cache=args.cache, out_dir=args.out_dir,
                           neural_pred_dir=args.neural_pred_dir, max_frames=args.max_frames,
                           workers=args.workers, catalog_dir=args.catalog_dir)
        return 0
    run_full_experiment(cache=args.cache, out_dir=args.out_dir, max_frames=args.max_frames,
                        neural_pred_dir=args.neural_pred_dir, write_final=not args.dry_run,
                        movies=args.movies, workers=args.workers, catalog_dir=args.catalog_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
