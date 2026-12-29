"""Functional calcium imaging metrics for SPUR-MPM v2 (Phase 2 / Gate 2).

Evaluates every functional fidelity criterion defined in ``PROJECT_PLAN_V2.md`` §4:
1. Single-neuron ΔF/F(t) waveform fidelity: Pearson r, nRMSE, cosine similarity
2. Calcium transient dynamics: peak relative error, signed peak attenuation,
   onset timing lag (frames & ms), transient detection Precision/Recall/F1
3. Population circuit integrity (anti-bleed): pairwise correlation matrix
   relative Frobenius error & MAE, plus near-neighbor (< 30 um) spurious
   correlation shift Δr_near
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

__all__ = [
    "extract_roi_traces",
    "roi_centroids_um",
    "to_physical_positive_fluorescence",
    "compute_dff",
    "compute_dff_with_floor",
    "f0_floor_for",
    "detect_calcium_transients",
    "match_events_optimal",
    "match_events_greedy",
    "match_events",
    "match_catalog_to_prediction",
    "build_raw_adu_reference_catalog",
    "detect_catalog_events",
    "evaluate_single_neuron_traces",
    "evaluate_population_correlations",
    "evaluate_functional_movie",
    "evaluate_traces_against_frozen_catalog",
]


def extract_roi_traces(movie: np.ndarray, roi_masks: np.ndarray) -> np.ndarray:
    """Extract raw fluorescence traces ``(K, T)`` from movie ``(T, H, W)`` and masks ``(K, H, W)``."""
    mov = np.asarray(movie)
    rois = np.asarray(roi_masks, dtype=bool)
    if mov.ndim != 3:
        raise ValueError(f"Expected 3D movie (T, H, W), got {mov.shape}")
    if rois.ndim == 2:
        rois = rois[None, ...]
    if rois.shape[1:] != mov.shape[1:]:
        raise ValueError(f"ROI spatial shape {rois.shape[1:]} != movie spatial shape {mov.shape[1:]}")

    k_rois = rois.shape[0]
    t_len = mov.shape[0]
    flat_mov = mov.reshape(t_len, -1)
    traces = np.zeros((k_rois, t_len), dtype=np.float64)
    for k in range(k_rois):
        idx = np.flatnonzero(rois[k].ravel())
        if idx.size:
            traces[k] = flat_mov[:, idx].mean(axis=-1, dtype=np.float64)
    return traces


def _extract_physical_roi_traces(
    movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    norm_stats: dict[str, float] | None = None,
    dark_pedestal_b0: float | None = None,
) -> np.ndarray:
    """Exact equivalent of ``extract_roi_traces(to_physical_positive_fluorescence(...))`` without copying the full movie."""
    mov = np.asarray(movie)
    rois = np.asarray(roi_masks, dtype=bool)
    if rois.ndim == 2:
        rois = rois[None, ...]
    k_rois = rois.shape[0]
    t_len = mov.shape[0]
    flat_mov = mov.reshape(t_len, -1)
    scale = float(norm_stats["scale"]) if norm_stats is not None else 1.0
    offset = float(norm_stats["offset"]) if norm_stats is not None else 0.0
    b0 = dark_pedestal_b0
    if b0 is None and norm_stats is not None and "dark_b0" in norm_stats:
        b0 = float(norm_stats["dark_b0"])
    shift = offset - (float(b0) if b0 is not None else 0.0)
    traces = np.zeros((k_rois, t_len), dtype=np.float64)
    for k in range(k_rois):
        idx = np.flatnonzero(rois[k].ravel())
        if idx.size:
            pix = flat_mov[:, idx].astype(np.float64)
            if norm_stats is not None or b0 is not None:
                pix = pix * scale + shift
            np.maximum(pix, 0.0, out=pix)
            traces[k] = pix.mean(axis=-1)
    return traces


def roi_centroids_um(roi_masks: np.ndarray, *, pixel_um: float = 1.0) -> np.ndarray:
    """Compute ``(K, 2)`` ROI centroids in micrometres ``(y_um, x_um)``."""
    rois = np.asarray(roi_masks, dtype=bool)
    if rois.ndim == 2:
        rois = rois[None, ...]
    cents = np.zeros((rois.shape[0], 2), dtype=np.float64)
    for k in range(rois.shape[0]):
        if rois[k].any():
            cy, cx = ndi.center_of_mass(rois[k])
            cents[k] = (float(cy) * float(pixel_um), float(cx) * float(pixel_um))
    return cents


def to_physical_positive_fluorescence(
    movie: np.ndarray,
    *,
    norm_stats: dict[str, float] | None = None,
    dark_pedestal_b0: float | None = None,
) -> np.ndarray:
    """Invert normalization back to dark-pedestal-subtracted physical positive fluorescence (R1-09)."""
    arr = np.asarray(movie, dtype=np.float64)
    if norm_stats is not None:
        arr = arr * float(norm_stats["scale"]) + float(norm_stats["offset"])
        if dark_pedestal_b0 is None and "dark_b0" in norm_stats:
            dark_pedestal_b0 = float(norm_stats["dark_b0"])
    if dark_pedestal_b0 is not None:
        arr = arr - float(dark_pedestal_b0)
    return np.maximum(arr, 0.0)


def f0_floor_for(f0: np.ndarray, *, eps: float = 1e-4) -> float:
    """Deterministic shared F0 floor: ``max(eps, 0.05 * median(|f0|))``."""
    arr = np.asarray(f0, dtype=np.float64)
    med = float(np.median(np.abs(arr))) if arr.size else 0.0
    return float(max(float(eps), 0.05 * med))


def compute_dff_with_floor(
    traces: np.ndarray,
    *,
    f0_percentile: float = 20.0,
    f0_override: np.ndarray | None = None,
    eps: float = 1e-4,
    floor_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ΔF/F and expose the exact ``f0_floor`` used in the denominator.

    Returns ``(dff, f0, f0_floor)``.  When ``floor_override`` is given it is used
    verbatim so a caller can apply one frozen reference floor across arms.
    """
    tr = np.asarray(traces, dtype=np.float64)
    squeeze = tr.ndim == 1
    if squeeze:
        tr = tr[None, :]

    if f0_override is not None:
        f0 = np.asarray(f0_override, dtype=np.float64).reshape(-1)
    else:
        f0 = np.percentile(tr, f0_percentile, axis=-1)

    floor = float(floor_override) if floor_override is not None else f0_floor_for(f0, eps=eps)
    denom = np.maximum(np.abs(f0), floor)
    dff = (tr - f0[:, None]) / denom[:, None]
    if squeeze:
        return dff[0], f0, floor
    return dff, f0, floor


def compute_dff(
    traces: np.ndarray,
    *,
    f0_percentile: float = 20.0,
    f0_override: np.ndarray | None = None,
    eps: float = 1e-4,
    floor_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``ΔF/F = (F - F0) / max(|F0|, f0_floor)`` in physical positive domain.

    Returns ``(dff, f0)`` for backward compatibility; the exact floor used is
    ``f0_floor_for(f0, eps=eps)`` (or ``floor_override`` when supplied).
    """
    dff, f0, _ = compute_dff_with_floor(
        traces, f0_percentile=f0_percentile, f0_override=f0_override,
        eps=eps, floor_override=floor_override,
    )
    return dff, f0


def detect_calcium_transients(
    dff: np.ndarray,
    *,
    z_thresh: float = 3.0,
    min_distance_frames: int = 5,
    min_prominence: float | None = None,
) -> dict[str, np.ndarray]:
    """Detect calcium transient peaks and 20%-rise onset frames on a 1D ΔF/F trace."""
    x = np.asarray(dff, dtype=np.float64).ravel()
    if x.size < 5:
        return {
            "peaks": np.zeros(0, dtype=np.int64),
            "onsets": np.zeros(0, dtype=np.int64),
            "amplitudes": np.zeros(0, dtype=np.float64),
            "noise_sigma": np.array(0.0),
        }

    med = float(np.median(x))
    # Lower-tail robust MAD resists large positive calcium spikes
    lower = x[x <= med]
    if lower.size >= 4:
        mad = float(np.median(np.abs(lower - med)))
    else:
        mad = float(np.median(np.abs(x - med)))
    sigma = max(1.4826 * mad, 1e-6)
    height = med + float(z_thresh) * sigma
    prom = (0.5 * float(z_thresh) * sigma) if min_prominence is None else float(min_prominence)

    peaks, _ = find_peaks(x, height=height, distance=max(1, int(min_distance_frames)), prominence=prom)
    onsets = np.zeros_like(peaks)
    amps = np.zeros(peaks.size, dtype=np.float64)

    for idx, pk in enumerate(peaks):
        lo = max(0, int(pk) - max(6, int(min_distance_frames) * 2))
        local_base = float(np.min(x[lo : pk + 1]))
        amp = float(x[pk] - local_base)
        amps[idx] = amp
        target_lvl = local_base + 0.2 * amp
        onset = int(pk)
        for t in range(int(pk), lo - 1, -1):
            if x[t] <= target_lvl:
                onset = t
                break
        onsets[idx] = onset

    return {
        "peaks": peaks.astype(np.int64),
        "onsets": onsets.astype(np.int64),
        "amplitudes": amps,
        "noise_sigma": np.array(sigma, dtype=np.float64),
    }


def match_events_optimal(
    ref_peaks: np.ndarray,
    pred_peaks: np.ndarray,
    *,
    tol_frames: int,
    matcher: str = "optimal",
) -> dict[str, np.ndarray | int]:
    """1-to-1 event matching: maximum cardinality, then minimum total |Δt|.

    Returns TP/FP/FN plus the full matched index pairs and unmatched extras so
    every downstream counter sums exactly to the movie totals.
    """
    r = np.asarray(ref_peaks, dtype=np.int64).ravel()
    p = np.asarray(pred_peaks, dtype=np.int64).ravel()
    n_r, n_p = int(r.size), int(p.size)
    tol = int(tol_frames)
    if n_r == 0 or n_p == 0 or tol < 0:
        return {
            "tp": 0, "fp": n_p, "fn": n_r,
            "matched_ref_ids": np.zeros(0, dtype=np.int64),
            "matched_pred_ids": np.zeros(0, dtype=np.int64),
            "extra_pred_ids": np.arange(n_p, dtype=np.int64),
            "tol_frames": tol, "matcher": str(matcher),
        }
    if matcher == "greedy":
        return match_events_greedy(r, p, tol_frames=tol)
    if matcher != "optimal":
        raise ValueError(f"Unknown matcher {matcher!r}; expected 'optimal' or 'greedy'")

    dist = np.abs(r[:, None] - p[None, :])
    allowed = dist <= tol
    # Dense assignment on the allowed subgraph; scipy handles rectangular matrices
    # and forbids pairs beyond tol by a large constant.
    big = float(tol + 1) * 1.0e6 + 1.0e6
    cost = np.where(allowed, dist.astype(np.float64), big)
    # Minimum-cost assignment over all rows/cols (pad is implicit via linear_sum_assignment).
    row_ind, col_ind = linear_sum_assignment(cost)
    matched_r, matched_p = [], []
    for ri, pi in zip(row_ind.tolist(), col_ind.tolist()):
        if allowed[ri, pi]:
            matched_r.append(ri)
            matched_p.append(pi)
    # Determinism: sort pairs by reference index, then predicted index.
    pairs = sorted(zip(matched_r, matched_p))
    mr = np.asarray([a for a, _ in pairs], dtype=np.int64)
    mp = np.asarray([b for _, b in pairs], dtype=np.int64)
    used_p = set(mp.tolist())
    extra = np.asarray([j for j in range(n_p) if j not in used_p], dtype=np.int64)
    return {
        "tp": int(mr.size),
        "fp": int(n_p - mr.size),
        "fn": int(n_r - mr.size),
        "matched_ref_ids": mr,
        "matched_pred_ids": mp,
        "extra_pred_ids": extra,
        "tol_frames": tol,
        "matcher": "optimal",
    }


def match_events_greedy(
    ref_peaks: np.ndarray,
    pred_peaks: np.ndarray,
    *,
    tol_frames: int,
) -> dict[str, np.ndarray | int]:
    """Legacy greedy 1-to-1 matcher (retained only for sensitivity checks)."""
    r = np.asarray(ref_peaks, dtype=np.int64).ravel()
    p = np.asarray(pred_peaks, dtype=np.int64).ravel()
    n_r, n_p = int(r.size), int(p.size)
    tol = int(tol_frames)
    used: set[int] = set()
    matched_r, matched_p = [], []
    for ri, rv in enumerate(r.tolist()):
        best_pi, best_d = -1, tol + 1
        for pi, pv in enumerate(p.tolist()):
            if pi in used:
                continue
            d = abs(int(pv) - int(rv))
            if d <= tol and d < best_d:
                best_d, best_pi = d, pi
        if best_pi >= 0:
            used.add(best_pi)
            matched_r.append(ri)
            matched_p.append(best_pi)
    extra = np.asarray([j for j in range(n_p) if j not in used], dtype=np.int64)
    return {
        "tp": int(len(matched_r)),
        "fp": int(n_p - len(matched_r)),
        "fn": int(n_r - len(matched_r)),
        "matched_ref_ids": np.asarray(matched_r, dtype=np.int64),
        "matched_pred_ids": np.asarray(matched_p, dtype=np.int64),
        "extra_pred_ids": extra,
        "tol_frames": tol,
        "matcher": "greedy",
    }


def match_events(ref_peaks: np.ndarray, pred_peaks: np.ndarray, *, tol_frames: int, matcher: str = "optimal") -> dict:
    """Alias of :func:`match_events_optimal` (``matcher='greedy'`` for old behaviour)."""
    return match_events_optimal(ref_peaks, pred_peaks, tol_frames=tol_frames, matcher=matcher)


def build_raw_adu_reference_catalog(
    raw_movie: np.ndarray,
    rois: np.ndarray,
    fps_hz: float,
    z_thresh: float = 3.0,
    baseline_percentile: float = 20.0,
) -> dict:
    """Build the FIXED physical raw-ADU reference event catalog once per movie.

    Design (R5/Q0 Fix 6):
    - ``float64`` traces extracted from the raw ADU dense movie in ascending
      pixel-index sum order (``extract_roi_traces``), with **no** blind ``b0``
      subtraction, so the reference never depends on any arm's estimated dark
      pedestal (removing the dark-pedestal contamination bug).
    - ``f0`` = ``baseline_percentile`` percent of each ROI's raw trace; the
      shared denominator floor is ``f0_floor = max(1e-4, 0.05 * median(|f0|))``.
    - Unified global peak spacing ``min_distance_frames = max(2, round(0.35*fps))``
      and matching tolerance ``tol_frames = max(1, round(0.25*fps))``.
    - Returns per-ROI traces, ``f0_ref``, ``f0_floor``, the reference event list
      and a deterministic ``catalog_sha256`` over canonical JSON.
    """
    fps = float(fps_hz)
    min_distance_frames = max(2, int(round(0.35 * fps)))
    tol_frames = max(1, int(round(0.25 * fps)))
    raw = np.asarray(raw_movie, dtype=np.float64)
    masks = np.asarray(rois, dtype=bool)
    if masks.ndim == 2:
        masks = masks[None, ...]
    traces = extract_roi_traces(raw, masks)  # float64 ascending pixel sum, raw ADU
    k_rois = int(traces.shape[0])
    f0_ref = np.percentile(traces, baseline_percentile, axis=-1) if k_rois else np.zeros(0)
    f0_floor = f0_floor_for(f0_ref, eps=1e-4)
    denom = np.maximum(np.abs(f0_ref), f0_floor) if k_rois else np.zeros(0)
    dff_ref = (traces - f0_ref[:, None]) / denom[:, None] if k_rois else np.zeros_like(traces)
    events = []
    for k in range(k_rois):
        ev = detect_calcium_transients(
            dff_ref[k], z_thresh=float(z_thresh), min_distance_frames=min_distance_frames,
        )
        events.append({
            "roi": int(k),
            "peaks": [int(v) for v in ev["peaks"].tolist()],
            "onsets": [int(v) for v in ev["onsets"].tolist()],
            "amplitudes": [float(v) for v in ev["amplitudes"].tolist()],
        })
    payload = {
        "schema": "spur_mpm_v2_raw_adu_reference_catalog_v1",
        "fps_hz": fps,
        "z_thresh": float(z_thresh),
        "baseline_percentile": float(baseline_percentile),
        "min_distance_frames": int(min_distance_frames),
        "tol_frames": int(tol_frames),
        "f0_floor": float(f0_floor),
        "n_rois": k_rois,
        "n_events": int(sum(len(e["peaks"]) for e in events)),
        "events": events,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(canonical).hexdigest()
    return {
        "traces": traces,
        "dff": dff_ref,
        "f0_ref": f0_ref,
        "f0_floor": float(f0_floor),
        "fps_hz": fps,
        "z_thresh": float(z_thresh),
        "baseline_percentile": float(baseline_percentile),
        "min_distance_frames": int(min_distance_frames),
        "tol_frames": int(tol_frames),
        "events": events,
        "catalog_sha256": sha,
        "catalog_payload": payload,
    }


def detect_catalog_events(
    dff_pred: np.ndarray,
    catalog: dict,
    *,
    z_thresh_pred: float = 3.0,
) -> dict:
    """Sweep ONLY the prediction side against a frozen raw-ADU reference catalog.

    Reference peaks are never re-detected; predictions are detected with
    ``z_thresh_pred`` at the catalog's fixed ``min_distance_frames`` and matched
    with the catalog's fixed ``tol_frames``.  Returns exact pooled counts.
    """
    min_dist = int(catalog["min_distance_frames"])
    tol = int(catalog["tol_frames"])
    events = catalog["events"]
    k_rois = len(events)
    dp = np.asarray(dff_pred, dtype=np.float64)
    if dp.ndim == 1:
        dp = dp[None, :]
    tp = fp = fn = 0
    n_ref = n_pred = 0
    matched_ref: list[int] = []
    matched_pred: list[int] = []
    extra_pred: list[int] = []
    per_roi = []
    lag_frames: list[float] = []
    for k in range(k_rois):
        ref_ev = events[k]
        ref_peaks = np.asarray(ref_ev["peaks"], dtype=np.int64)
        ev_p = detect_calcium_transients(dp[k], z_thresh=float(z_thresh_pred), min_distance_frames=min_dist)
        m = match_events_optimal(ref_peaks, ev_p["peaks"], tol_frames=tol)
        tp += int(m["tp"])
        fp += int(m["fp"])
        fn += int(m["fn"])
        n_ref += int(ref_peaks.size)
        n_pred += int(ev_p["peaks"].size)
        for ri, pi in zip(np.asarray(m["matched_ref_ids"]).tolist(), np.asarray(m["matched_pred_ids"]).tolist()):
            matched_ref.append(k)
            matched_pred.append(k)
            if ri < len(ref_ev["onsets"]) and pi < len(ev_p["onsets"]):
                lag_frames.append(float(ev_p["onsets"][pi] - ref_ev["onsets"][ri]))
        for j in np.asarray(m["extra_pred_ids"]).tolist():
            extra_pred.append(k)
        per_roi.append({
            "roi": int(k), "tp": int(m["tp"]), "fp": int(m["fp"]), "fn": int(m["fn"]),
            "n_ref": int(ref_peaks.size), "n_pred": int(ev_p["peaks"].size),
        })
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    f1 = float(2 * prec * rec / (prec + rec)) if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0 else float("nan")
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_ref_events": int(n_ref), "n_pred_events": int(n_pred),
        "precision": prec, "recall": rec, "event_f1": f1,
        "matched_ref_ids": matched_ref,
        "matched_pred_ids": matched_pred,
        "extra_pred_ids": extra_pred,
        "per_roi": per_roi,
        "mean_onset_lag_frames": float(np.mean(lag_frames)) if lag_frames else float("nan"),
        "mean_abs_onset_lag_frames": float(np.mean(np.abs(lag_frames))) if lag_frames else float("nan"),
        "z_thresh_pred": float(z_thresh_pred),
        "min_distance_frames": int(min_dist),
        "tol_frames": int(tol),
        "catalog_sha256": str(catalog.get("catalog_sha256", "")),
    }


def _local_peak_amplitude(
    x: np.ndarray, pk: int, min_distance_frames: int
) -> tuple[float, float]:
    """Amplitude of a detected peak under the exact rule of ``detect_calcium_transients``.

    Returns ``(amplitude, local_baseline)`` where ``amplitude = x[pk] - local_baseline``
    and ``local_baseline = min(x[max(0, pk - max(6, min_distance_frames*2)) : pk + 1])``.
    Crucially the peak value is taken at ``pk`` itself, never as a window maximum
    (which could pick up a neighbouring rising transient).
    """
    i = int(pk)
    lo = max(0, i - max(6, int(min_distance_frames) * 2))
    local_base = float(np.min(x[lo : i + 1]))
    return float(x[i] - local_base), local_base


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - a.mean()
    bb = b - b.mean()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def evaluate_single_neuron_traces(
    pred_dff: np.ndarray,
    gt_dff: np.ndarray,
    *,
    fps_hz: float = 7.5,
    z_thresh: float = 3.0,
    match_tol_frames: int | None = None,
    match_tol_ms: float = 250.0,
    min_distance_frames: int | None = None,
    matcher: str = "optimal",
    min_distance: int | None = None,
    match_tol: float = 250.0,
) -> dict[str, float]:
    """Evaluate waveform fidelity, peak attenuation, onset lag, and transient F1.

    R5/Q0: 1-to-1 matching is **maximum-cardinality then minimum-total-|Δt|**
    (``matcher="optimal"``); ``matcher="greedy"`` keeps the legacy rule for
    sensitivity checks.  Empty-set / zero-match precision & recall are ``None``
    (not 1.0) and F1 is ``NaN``; every row also reports full counts
    ``tp/fp/fn/n_ref_events/n_pred_events`` and the matched/extra ID lists.
    """
    if match_tol_frames is None:
        match_tol_frames = max(1, int(round(float(match_tol_ms) * float(fps_hz) / 1000.0)))
    if min_distance_frames is None:
        min_distance_frames = max(2, int(round(0.35 * float(fps_hz))))
    p = np.asarray(pred_dff, dtype=np.float64)
    g = np.asarray(gt_dff, dtype=np.float64)
    if p.ndim == 1:
        p, g = p[None, :], g[None, :]
    if p.shape != g.shape:
        raise ValueError(f"pred_dff shape {p.shape} != gt_dff shape {g.shape}")

    k_rois = p.shape[0]
    rs, nrmses, cos_sims = [], [], []
    peak_rel_errs, peak_attens = [], []
    peak_fixed_ref_rel_errs, peak_all_gt_rel_errs = [], []
    n_peak_matched = n_peak_missed = n_peak_extra = n_peak_skipped_small = 0
    onset_abs_lags, onset_signed_lags = [], []
    tp_total, fp_total, fn_total = 0, 0, 0
    n_ref_total = n_pred_total = 0
    matched_ref_ids: list[int] = []
    matched_pred_ids: list[int] = []
    extra_pred_ids: list[int] = []

    for k in range(k_rois):
        pk = p[k]
        gk = g[k]
        rs.append(_pearson(pk, gk))
        cos_sims.append(_cosine(pk, gk))
        g_scale = float(np.std(gk))
        rmse = float(np.sqrt(np.mean((pk - gk) ** 2)))
        nrmses.append(rmse / max(g_scale, 1e-6))

        ev_g = detect_calcium_transients(gk, z_thresh=z_thresh, min_distance_frames=min_distance_frames)
        ev_p = detect_calcium_transients(pk, z_thresh=z_thresh, min_distance_frames=min_distance_frames)
        n_ref_total += int(ev_g["peaks"].size)
        n_pred_total += int(ev_p["peaks"].size)

        m = match_events_optimal(
            ev_g["peaks"], ev_p["peaks"], tol_frames=int(match_tol_frames), matcher=str(matcher),
        )
        tp_total += int(m["tp"])
        fp_total += int(m["fp"])
        fn_total += int(m["fn"])
        n_peak_extra += int(m["fp"])
        for ri in np.asarray(m["matched_ref_ids"]).tolist():
            matched_ref_ids.append(int(k))
        for pi in np.asarray(m["matched_pred_ids"]).tolist():
            matched_pred_ids.append(int(k))
        for pi in np.asarray(m["extra_pred_ids"]).tolist():
            extra_pred_ids.append(int(k))
        matched_pi_by_gi = {
            int(gi): int(pi)
            for gi, pi in zip(np.asarray(m["matched_ref_ids"]).tolist(), np.asarray(m["matched_pred_ids"]).tolist())
        }
        for gi, pi in matched_pi_by_gi.items():
            lag = float(ev_p["onsets"][pi] - ev_g["onsets"][gi])
            onset_signed_lags.append(lag)
            onset_abs_lags.append(abs(lag))

        # Peak amplitude & attenuation on 1-to-1 MATCHED pairs only.
        for gi, (g_pk, g_amp) in enumerate(zip(ev_g["peaks"], ev_g["amplitudes"])):
            g_amp = float(g_amp)
            if g_amp <= 1e-6:
                n_peak_skipped_small += 1
                continue
            g_pk = int(g_pk)
            p_amp_fixed, _ = _local_peak_amplitude(pk, g_pk, min_distance_frames)
            fixed_err = abs(p_amp_fixed - g_amp) / g_amp
            peak_fixed_ref_rel_errs.append(fixed_err)

            pi = matched_pi_by_gi.get(gi)
            if pi is not None:
                p_pk = int(ev_p["peaks"][pi])
                p_amp, _ = _local_peak_amplitude(pk, p_pk, min_distance_frames)
                err = abs(p_amp - g_amp) / g_amp
                peak_rel_errs.append(err)
                peak_attens.append((g_amp - p_amp) / g_amp)
                peak_all_gt_rel_errs.append(err)
                n_peak_matched += 1
            else:
                peak_all_gt_rel_errs.append(fixed_err)
                n_peak_missed += 1

    has_pred_denom = (tp_total + fp_total) > 0
    has_ref_denom = (tp_total + fn_total) > 0
    ev_prec = float(tp_total / (tp_total + fp_total)) if has_pred_denom else None
    ev_rec = float(tp_total / (tp_total + fn_total)) if has_ref_denom else None
    ev_f1 = (
        float(2.0 * ev_prec * ev_rec / (ev_prec + ev_rec))
        if (ev_prec is not None and ev_rec is not None and (ev_prec + ev_rec) > 0)
        else (0.0 if (ev_prec is not None or ev_rec is not None) else float("nan"))
    )

    ms_per_frame = 1000.0 / max(float(fps_hz), 1e-6)
    mean_abs_lag = float(np.mean(onset_abs_lags)) if onset_abs_lags else 0.0
    mean_signed_lag = float(np.mean(onset_signed_lags)) if onset_signed_lags else 0.0

    return {
        "n_rois": float(k_rois),
        "dff_pearson_median": float(np.median(rs)) if rs else float("nan"),
        "dff_pearson_mean": float(np.mean(rs)) if rs else float("nan"),
        "dff_nrmse_median": float(np.median(nrmses)) if nrmses else float("nan"),
        "dff_cosine_median": float(np.median(cos_sims)) if cos_sims else float("nan"),
        "peak_rel_error_mean": float(np.mean(peak_rel_errs)) if peak_rel_errs else float("nan"),
        "peak_attenuation_mean": float(np.mean(peak_attens)) if peak_attens else float("nan"),
        "peak_rel_error_fixed_ref_time_mean": (
            float(np.mean(peak_fixed_ref_rel_errs)) if peak_fixed_ref_rel_errs else float("nan")
        ),
        "peak_rel_error_all_gt_mean": (
            float(np.mean(peak_all_gt_rel_errs)) if peak_all_gt_rel_errs else float("nan")
        ),
        "n_peak_matched": float(n_peak_matched),
        "n_peak_missed": float(n_peak_missed),
        "n_peak_extra": float(n_peak_extra),
        "n_peak_skipped_small": float(n_peak_skipped_small),
        "onset_lag_abs_frames": mean_abs_lag,
        "onset_lag_abs_ms": mean_abs_lag * ms_per_frame,
        "onset_lag_signed_frames": mean_signed_lag,
        "onset_lag_signed_ms": mean_signed_lag * ms_per_frame,
        "event_precision": ev_prec,
        "event_recall": ev_rec,
        "event_f1": ev_f1,
        "n_gt_events": float(tp_total + fn_total),
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
        "n_ref_events": int(n_ref_total),
        "n_pred_events": int(n_pred_total),
        "matched_ref_ids": matched_ref_ids,
        "matched_pred_ids": matched_pred_ids,
        "extra_pred_ids": extra_pred_ids,
        "match_tol_frames": int(match_tol_frames),
        "min_distance_frames": int(min_distance_frames),
        "matcher": str(matcher),
    }


def _corr_matrix(traces: np.ndarray) -> np.ndarray:
    x = np.asarray(traces, dtype=np.float64)
    xc = x - x.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(xc, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, xc / np.maximum(norms, 1e-12), 0.0)
    c = safe @ safe.T
    return np.clip(c, -1.0, 1.0)


def evaluate_population_correlations(
    pred_dff: np.ndarray,
    gt_dff: np.ndarray,
    centroids_um: np.ndarray,
    *,
    near_radius_um: float = 30.0,
) -> dict[str, float]:
    """Quantify pairwise population correlation fidelity and near-neighbor (<30 um) bleed."""
    p = np.asarray(pred_dff, dtype=np.float64)
    g = np.asarray(gt_dff, dtype=np.float64)
    c_um = np.asarray(centroids_um, dtype=np.float64)
    k = p.shape[0]
    if k < 2:
        return {
            "corr_matrix_rel_frobenius": float("nan"),
            "corr_matrix_mae": float("nan"),
            "delta_r_near_signed": float("nan"),
            "delta_r_near_abs": float("nan"),
            "delta_r_far_abs": float("nan"),
            "n_near_pairs": 0.0,
        }

    cp = _corr_matrix(p)
    cg = _corr_matrix(g)
    triu = np.triu(np.ones((k, k), dtype=bool), k=1)

    diff = cp - cg
    fro_num = float(np.linalg.norm(diff[triu]))
    fro_den = float(np.linalg.norm(cg[triu]))
    rel_fro = fro_num / max(fro_den, 1e-8)
    mae = float(np.mean(np.abs(diff[triu])))

    dists = np.linalg.norm(c_um[:, None, :] - c_um[None, :, :], axis=-1)
    near_mask = triu & (dists < float(near_radius_um))
    far_mask = triu & (dists >= float(near_radius_um))

    return {
        "corr_matrix_rel_frobenius": rel_fro,
        "corr_matrix_mae": mae,
        "delta_r_near_signed": float(np.mean(diff[near_mask])) if near_mask.any() else float("nan"),
        "delta_r_near_abs": float(np.mean(np.abs(diff[near_mask]))) if near_mask.any() else float("nan"),
        "delta_r_far_abs": float(np.mean(np.abs(diff[far_mask]))) if far_mask.any() else float("nan"),
        "n_near_pairs": float(near_mask.sum()),
    }


def evaluate_functional_movie(
    pred_movie: np.ndarray,
    gt_movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    obs_mask: np.ndarray | None = None,
    pixel_um: float = 1.0,
    fps_hz: float = 7.5,
    near_radius_um: float = 30.0,
    f0_percentile: float = 20.0,
    data_range: float = 1.0,
    norm_stats: dict[str, float] | None = None,
    dark_pedestal_b0: float | None = None,
    match_tol_ms: float = 250.0,
    matcher: str = "optimal",
    f0_floor: float | None = None,
    ref_catalog: dict | None = None,
) -> dict[str, float]:
    """One-call functional calcium imaging evaluation suite (physical-domain ΔF/F + ±250 ms tol).

    R5/Q0: the shared ``f0_floor`` is exposed in the output and is used for both
    sides' ΔF/F denominators (Fix 6).  When ``ref_catalog`` is supplied, its
    frozen F0 floor is honoured for consistency with the catalog.
    """
    from spur_mpm.v2.metrics.image import evaluate_image_metrics

    out = evaluate_image_metrics(pred_movie, gt_movie, obs_mask=obs_mask, data_range=data_range)
    tr_p = _extract_physical_roi_traces(pred_movie, roi_masks, norm_stats=norm_stats, dark_pedestal_b0=dark_pedestal_b0)
    tr_g = _extract_physical_roi_traces(gt_movie, roi_masks, norm_stats=norm_stats, dark_pedestal_b0=dark_pedestal_b0)
    if f0_floor is None and isinstance(ref_catalog, dict) and ref_catalog.get("f0_floor") is not None:
        f0_floor = float(ref_catalog["f0_floor"])
    dff_p, f0_p, floor_used = compute_dff_with_floor(tr_p, f0_percentile=f0_percentile, floor_override=f0_floor)
    dff_g, f0_g, _ = compute_dff_with_floor(tr_g, f0_percentile=f0_percentile, floor_override=floor_used)

    ev = evaluate_single_neuron_traces(dff_p, dff_g, fps_hz=fps_hz, match_tol_ms=match_tol_ms, matcher=matcher)
    out.update(ev)
    if isinstance(ref_catalog, dict) and ref_catalog.get("events") is not None:
        cat_ev = detect_catalog_events(dff_p, ref_catalog, z_thresh_pred=3.0)
        out.update({
            "cat_tp": cat_ev["tp"], "cat_fp": cat_ev["fp"], "cat_fn": cat_ev["fn"],
            "cat_n_ref_events": cat_ev["n_ref_events"], "cat_n_pred_events": cat_ev["n_pred_events"],
            "cat_precision": cat_ev["precision"], "cat_recall": cat_ev["recall"],
            "cat_event_f1": cat_ev["event_f1"],
            "cat_catalog_sha256": cat_ev["catalog_sha256"],
        })
    cents = roi_centroids_um(roi_masks, pixel_um=pixel_um)
    out.update(evaluate_population_correlations(dff_p, dff_g, cents, near_radius_um=near_radius_um))
    out["f0_floor_used"] = float(floor_used)
    out["f0_ref_median"] = float(np.median(f0_g)) if f0_g.size else float("nan")
    return out



# ---------------------------------------------------------------------------
# R6 Q1 unified physical-domain scoring against a frozen raw-ADU catalog
# ---------------------------------------------------------------------------


def _r6_stats(values: list[float] | np.ndarray) -> dict[str, float]:
    """Robust summary (median / IQR / mean / min / max) ignoring non-finite values."""
    arr = np.asarray(
        [float(v) for v in np.asarray(values, dtype=np.float64).ravel() if np.isfinite(v)],
        dtype=np.float64,
    )
    if arr.size == 0:
        return {
            "n": 0.0, "median": float("nan"), "iqr": float("nan"), "mean": float("nan"),
            "p05": float("nan"), "p95": float("nan"), "min": float("nan"), "max": float("nan"),
        }
    q05, q25, q75, q95 = [float(v) for v in np.percentile(arr, [5.0, 25.0, 75.0, 95.0])]
    return {
        "n": float(arr.size),
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "p05": q05,
        "p95": q95,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _r6_event_counts(tp: int, fp: int, fn: int, *, n_pred: int, n_ref: int, duration_min: float, n_rois: int) -> dict:
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    if prec is not None and rec is not None and (prec + rec) > 0:
        f1 = float(2.0 * prec * rec / (prec + rec))
    elif prec is not None or rec is not None:
        f1 = 0.0
    else:
        f1 = float("nan")
    denom = max(float(duration_min) * float(max(n_rois, 1)), 1e-12)
    return {
        "event_f1": f1,
        "precision": prec,
        "recall": rec,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "n_ref": int(n_ref),
        "n_pred": int(n_pred),
        "fp_per_min_per_cell": float(fp / denom),
    }


def _r6_where_peaks_within(peaks: np.ndarray, t_ref: int, tol: int) -> bool:
    if peaks.size == 0:
        return False
    return bool(np.any(np.abs(np.asarray(peaks, dtype=np.int64) - int(t_ref)) <= int(tol)))


def _r6_peak_amp_at(trace: np.ndarray, f0: float, peak_frame: int, onset_frame: int, window: int) -> tuple[float, int, bool]:
    """Local peak amplitude = trace[peak] - mean(trace[onset-window : onset-1]).

    Returns ``(amplitude, n_window_frames, fallback_to_f0)``.  When the
    pre-onset baseline window contains no frame (e.g. onset == 0) the baseline
    falls back to ``f0`` and ``fallback_to_f0`` is True.
    """
    t_peak = int(max(0, min(trace.shape[0] - 1, int(peak_frame))))
    onset = int(max(0, min(trace.shape[0], int(onset_frame))))
    lo = max(0, onset - int(window))
    hi = max(0, onset)
    if hi > lo:
        base = float(np.mean(trace[lo:hi]))
        return float(trace[t_peak] - base), int(hi - lo), False
    return float(trace[t_peak] - float(f0)), 0, True


def _r6_score_mode(
    *,
    mode_name: str,
    trace: np.ndarray,
    f0: np.ndarray,
    denom: np.ndarray,
    dff: np.ndarray,
    ref_traces: np.ndarray,
    f0_ref: np.ndarray,
    denom_ref: np.ndarray,
    ref_events: list[dict],
    min_dist: int,
    tol: int,
    z_thresh_pred: float,
    local_window: int,
    fps_hz: float,
    duration_min: float,
    n_rois: int,
    neg_pixel_frac: float,
    neg_trace_frac: float,
    build_event_table: bool,
) -> dict:
    """Single-pass single-event-table scoring of one physical domain mode."""
    k_rois, t_len = trace.shape
    ms_per_frame = 1000.0 / max(float(fps_hz), 1e-6)
    ref_peaks_all: list[np.ndarray] = []
    ref_onsets_all: list[np.ndarray] = []
    pred_peaks_all: list[np.ndarray] = []
    pred_onsets_all: list[np.ndarray] = []
    pred_events: dict[int, dict[str, np.ndarray]] = {}

    # pool counters
    tp = fp = fn = n_ref = n_pred = 0
    lag_signed_frames: list[float] = []
    lag_signed_ms: list[float] = []
    lag_abs_ms: list[float] = []
    matched_adu_signed: list[float] = []
    matched_adu_abs: list[float] = []
    matched_adu_rel: list[float] = []
    matched_dff_signed: list[float] = []
    matched_dff_abs: list[float] = []
    matched_dff_rel: list[float] = []
    all_ref_adu_signed: list[float] = []
    all_ref_adu_abs: list[float] = []
    all_ref_adu_rel: list[float] = []
    all_ref_dff_signed: list[float] = []
    all_ref_dff_abs: list[float] = []
    all_ref_dff_rel: list[float] = []
    all_ref_ref_adu: list[float] = []
    all_ref_pred_adu: list[float] = []
    all_ref_ref_dff: list[float] = []
    all_ref_pred_dff: list[float] = []
    window_valid = 0
    window_fallback = 0
    window_samples: list[float] = []
    event_rows: list[dict] = [] if build_event_table else []

    for k in range(k_rois):
        ev = ref_events[k] if k < len(ref_events) else {"peaks": [], "onsets": []}
        ref_peaks = np.asarray(ev.get("peaks", []), dtype=np.int64)
        ref_onsets = np.asarray(ev.get("onsets", ev.get("peaks", [])), dtype=np.int64)
        if ref_onsets.size != ref_peaks.size:
            ref_onsets = ref_peaks.copy() if ref_peaks.size else np.zeros(0, dtype=np.int64)
        ev_p = detect_calcium_transients(dff[k], z_thresh=float(z_thresh_pred), min_distance_frames=int(min_dist))
        p_peaks = np.asarray(ev_p["peaks"], dtype=np.int64)
        p_onsets = np.asarray(ev_p["onsets"], dtype=np.int64)
        if p_onsets.size != p_peaks.size:
            p_onsets = p_peaks.copy() if p_peaks.size else np.zeros(0, dtype=np.int64)
        ref_peaks_all.append(ref_peaks)
        ref_onsets_all.append(ref_onsets)
        pred_peaks_all.append(p_peaks)
        pred_onsets_all.append(p_onsets)
        pred_events[k] = {"peaks": p_peaks, "onsets": p_onsets, "amplitudes": np.asarray(ev_p["amplitudes"], dtype=np.float64)}
        m = match_events_optimal(ref_peaks, p_peaks, tol_frames=int(tol))
        tp += int(m["tp"])
        fp += int(m["fp"])
        fn += int(m["fn"])
        n_ref += int(ref_peaks.size)
        n_pred += int(p_peaks.size)

        matched_map = {
            int(ri): int(pi)
            for ri, pi in zip(np.asarray(m["matched_ref_ids"]).tolist(), np.asarray(m["matched_pred_ids"]).tolist())
        }
        matched_pred_by_ref = matched_map

        if build_event_table:
            for ri in range(int(ref_peaks.size)):
                r_pk = int(ref_peaks[ri]) if ri < ref_peaks.size else None
                r_on = int(ref_onsets[ri]) if ri < ref_onsets.size else r_pk
                r_amp_adu, _n_win, _fb = _r6_peak_amp_at(ref_traces[k], float(f0_ref[k]), int(r_pk), int(r_on), local_window)
                r_amp_dff = float(r_amp_adu / max(float(denom_ref[k]), 1e-12))
                pi = matched_map.get(ri)
                if pi is not None and pi < int(p_peaks.size):
                    p_pk = int(p_peaks[pi])
                    p_on = int(p_onsets[pi])
                    p_amp_adu, _pn, _pfb = _r6_peak_amp_at(trace[k], float(f0[k]), p_pk, p_on, local_window)
                    p_amp_dff = float(p_amp_adu / max(float(denom[k]), 1e-12))
                    lag_f = float(p_on - r_on)
                    event_rows.append({
                        "roi_idx": int(k), "ref_id": int(ri), "pred_id": int(pi), "status": "TP",
                        "ref_peak_frame": int(r_pk), "pred_peak_frame": int(p_pk),
                        "ref_onset_frame": int(r_on), "pred_onset_frame": int(p_on),
                        "lag_frames": lag_f, "lag_ms": float(lag_f * ms_per_frame),
                        "ref_peak_adu": float(r_amp_adu), "pred_peak_adu": float(p_amp_adu),
                        "ref_peak_dff": float(r_amp_dff), "pred_peak_dff": float(p_amp_dff),
                    })
                else:
                    event_rows.append({
                        "roi_idx": int(k), "ref_id": int(ri), "pred_id": None, "status": "FN",
                        "ref_peak_frame": int(r_pk), "pred_peak_frame": None,
                        "ref_onset_frame": int(r_on), "pred_onset_frame": None,
                        "lag_frames": None, "lag_ms": None,
                        "ref_peak_adu": float(r_amp_adu), "pred_peak_adu": None,
                        "ref_peak_dff": float(r_amp_dff), "pred_peak_dff": None,
                    })
            for pi in np.asarray(m["extra_pred_ids"], dtype=np.int64).tolist():
                pi = int(pi)
                p_pk = int(p_peaks[pi]) if pi < int(p_peaks.size) else None
                p_on = int(p_onsets[pi]) if pi < int(p_onsets.size) else p_pk
                p_amp_adu, _pn, _pfb = _r6_peak_amp_at(trace[k], float(f0[k]), int(p_pk), int(p_on), local_window)
                p_amp_dff = float(p_amp_adu / max(float(denom[k]), 1e-12))
                event_rows.append({
                    "roi_idx": int(k), "ref_id": None, "pred_id": pi, "status": "FP",
                    "ref_peak_frame": None, "pred_peak_frame": int(p_pk),
                    "ref_onset_frame": None, "pred_onset_frame": int(p_on),
                    "lag_frames": None, "lag_ms": None,
                    "ref_peak_adu": None, "pred_peak_adu": float(p_amp_adu),
                    "ref_peak_dff": None, "pred_peak_dff": float(p_amp_dff),
                })

        for ri, pi in matched_pred_by_ref.items():
            r_pk = int(ref_peaks[ri])
            r_on = int(ref_onsets[ri])
            p_pk = int(p_peaks[pi])
            p_on = int(p_onsets[pi])
            lag_f = float(p_on - r_on)
            lag_signed_frames.append(lag_f)
            lag_signed_ms.append(lag_f * ms_per_frame)
            lag_abs_ms.append(abs(lag_f) * ms_per_frame)
            r_amp_adu, _, _ = _r6_peak_amp_at(ref_traces[k], float(f0_ref[k]), r_pk, r_on, local_window)
            p_amp_adu, _, _ = _r6_peak_amp_at(trace[k], float(f0[k]), p_pk, p_on, local_window)
            r_amp_dff = float(r_amp_adu / max(float(denom_ref[k]), 1e-12))
            p_amp_dff = float(p_amp_adu / max(float(denom[k]), 1e-12))
            d_adu = p_amp_adu - r_amp_adu
            d_dff = p_amp_dff - r_amp_dff
            matched_adu_signed.append(d_adu)
            matched_adu_abs.append(abs(d_adu))
            if abs(r_amp_adu) > 1e-9:
                matched_adu_rel.append(100.0 * d_adu / abs(r_amp_adu))
            matched_dff_signed.append(d_dff)
            matched_dff_abs.append(abs(d_dff))
            if abs(r_amp_dff) > 1e-9:
                matched_dff_rel.append(100.0 * d_dff / abs(r_amp_dff))

        # All-reference peak amplitude (includes FN): both tracks read at t_ref
        # with the SAME reference-onset local baseline window.
        for ri in range(int(ref_peaks.size)):
            r_pk = int(ref_peaks[ri])
            r_on = int(ref_onsets[ri])
            r_amp_adu, n_valid, fallback = _r6_peak_amp_at(ref_traces[k], float(f0_ref[k]), r_pk, r_on, local_window)
            p_amp_adu, _pn, _pfb = _r6_peak_amp_at(trace[k], float(f0[k]), r_pk, r_on, local_window)
            window_valid += int(not fallback)
            window_fallback += int(fallback)
            window_samples.append(float(n_valid))
            r_amp_dff = float(r_amp_adu / max(float(denom_ref[k]), 1e-12))
            p_amp_dff = float(p_amp_adu / max(float(denom[k]), 1e-12))
            d_adu = p_amp_adu - r_amp_adu
            d_dff = p_amp_dff - r_amp_dff
            all_ref_adu_signed.append(d_adu)
            all_ref_adu_abs.append(abs(d_adu))
            if abs(r_amp_adu) > 1e-9:
                all_ref_adu_rel.append(100.0 * d_adu / abs(r_amp_adu))
            all_ref_dff_signed.append(d_dff)
            all_ref_dff_abs.append(abs(d_dff))
            if abs(r_amp_dff) > 1e-9:
                all_ref_dff_rel.append(100.0 * d_dff / abs(r_amp_dff))
            all_ref_ref_adu.append(r_amp_adu)
            all_ref_pred_adu.append(p_amp_adu)
            all_ref_ref_dff.append(r_amp_dff)
            all_ref_pred_dff.append(p_amp_dff)

    counts = _r6_event_counts(tp, fp, fn, n_pred=n_pred, n_ref=n_ref, duration_min=duration_min, n_rois=n_rois)
    summary: dict = dict(counts)
    summary.update({
        "mode": str(mode_name),
        "z_thresh_pred": float(z_thresh_pred),
        "n_onset_pairs": int(len(lag_signed_ms)),
        "onset_lag_signed_frames_mean": float(np.mean(lag_signed_frames)) if lag_signed_frames else float("nan"),
        "onset_lag_signed_ms_mean": float(np.mean(lag_signed_ms)) if lag_signed_ms else float("nan"),
        "onset_lag_signed_ms_median": float(np.median(lag_signed_ms)) if lag_signed_ms else float("nan"),
        "onset_lag_signed_ms_iqr": (float(np.percentile(lag_signed_ms, 75) - np.percentile(lag_signed_ms, 25)) if lag_signed_ms else float("nan")),
        "onset_lag_abs_ms_mean": float(np.mean(lag_abs_ms)) if lag_abs_ms else float("nan"),
        "onset_lag_abs_ms_median": float(np.median(lag_abs_ms)) if lag_abs_ms else float("nan"),
        "onset_lag_abs_ms_iqr": (float(np.percentile(lag_abs_ms, 75) - np.percentile(lag_abs_ms, 25)) if lag_abs_ms else float("nan")),
        # compatibility aliases (mean convention)
        "onset_lag_signed_ms": float(np.mean(lag_signed_ms)) if lag_signed_ms else float("nan"),
        "onset_lag_abs_ms": float(np.mean(lag_abs_ms)) if lag_abs_ms else float("nan"),
    })
    summary.update({
        "neg_pixel_frac": float(neg_pixel_frac),
        "neg_trace_frac": float(neg_trace_frac),
        "trace_nonpos_frac": float(np.mean(trace <= 0.0)) if trace.size else 0.0,
        "n_matched_peak_pairs": int(len(matched_adu_signed)),
        "matched_peak_adu_signed_err_median": _r6_stats(matched_adu_signed)["median"],
        "matched_peak_adu_signed_err_iqr": _r6_stats(matched_adu_signed)["iqr"],
        "matched_peak_adu_signed_err_mean": _r6_stats(matched_adu_signed)["mean"],
        "matched_peak_adu_abs_err_median": _r6_stats(matched_adu_abs)["median"],
        "matched_peak_adu_abs_err_iqr": _r6_stats(matched_adu_abs)["iqr"],
        "matched_peak_adu_abs_err_mean": _r6_stats(matched_adu_abs)["mean"],
        "matched_peak_adu_rel_signed_median_pct": _r6_stats(matched_adu_rel)["median"],
        "matched_peak_adu_rel_signed_iqr_pct": _r6_stats(matched_adu_rel)["iqr"],
        "matched_peak_adu_rel_signed_mean_pct": _r6_stats(matched_adu_rel)["mean"],
        "matched_peak_adu_rel_abs_median_pct": float(np.median(np.abs(matched_adu_rel))) if matched_adu_rel else float("nan"),
        "matched_peak_dff_signed_err_median": _r6_stats(matched_dff_signed)["median"],
        "matched_peak_dff_signed_err_iqr": _r6_stats(matched_dff_signed)["iqr"],
        "matched_peak_dff_signed_err_mean": _r6_stats(matched_dff_signed)["mean"],
        "matched_peak_dff_abs_err_median": _r6_stats(matched_dff_abs)["median"],
        "matched_peak_dff_abs_err_iqr": _r6_stats(matched_dff_abs)["iqr"],
        "matched_peak_dff_abs_err_mean": _r6_stats(matched_dff_abs)["mean"],
        "matched_peak_dff_rel_signed_median_pct": _r6_stats(matched_dff_rel)["median"],
        "matched_peak_dff_rel_signed_iqr_pct": _r6_stats(matched_dff_rel)["iqr"],
        "matched_peak_dff_rel_signed_mean_pct": _r6_stats(matched_dff_rel)["mean"],
        "matched_peak_dff_rel_abs_median_pct": float(np.median(np.abs(matched_dff_rel))) if matched_dff_rel else float("nan"),
        "all_ref_n_events": int(len(all_ref_adu_signed)),
        "all_ref_window_valid_n": int(window_valid),
        "all_ref_window_fallback_n": int(window_fallback),
        "all_ref_window_valid_samples_median": float(np.median(window_samples)) if window_samples else float("nan"),
        "all_ref_peak_adu_signed_err_median": _r6_stats(all_ref_adu_signed)["median"],
        "all_ref_peak_adu_signed_err_iqr": _r6_stats(all_ref_adu_signed)["iqr"],
        "all_ref_peak_adu_signed_err_mean": _r6_stats(all_ref_adu_signed)["mean"],
        "all_ref_peak_adu_abs_err_median": _r6_stats(all_ref_adu_abs)["median"],
        "all_ref_peak_adu_abs_err_iqr": _r6_stats(all_ref_adu_abs)["iqr"],
        "all_ref_peak_adu_abs_err_mean": _r6_stats(all_ref_adu_abs)["mean"],
        "all_ref_peak_adu_rel_signed_median_pct": _r6_stats(all_ref_adu_rel)["median"],
        "all_ref_peak_adu_rel_signed_iqr_pct": _r6_stats(all_ref_adu_rel)["iqr"],
        "all_ref_peak_adu_rel_signed_mean_pct": _r6_stats(all_ref_adu_rel)["mean"],
        "all_ref_peak_adu_rel_abs_median_pct": float(np.median(np.abs(all_ref_adu_rel))) if all_ref_adu_rel else float("nan"),
        "all_ref_peak_dff_signed_err_median": _r6_stats(all_ref_dff_signed)["median"],
        "all_ref_peak_dff_signed_err_iqr": _r6_stats(all_ref_dff_signed)["iqr"],
        "all_ref_peak_dff_signed_err_mean": _r6_stats(all_ref_dff_signed)["mean"],
        "all_ref_peak_dff_abs_err_median": _r6_stats(all_ref_dff_abs)["median"],
        "all_ref_peak_dff_abs_err_iqr": _r6_stats(all_ref_dff_abs)["iqr"],
        "all_ref_peak_dff_abs_err_mean": _r6_stats(all_ref_dff_abs)["mean"],
        "all_ref_peak_dff_rel_signed_median_pct": _r6_stats(all_ref_dff_rel)["median"],
        "all_ref_peak_dff_rel_signed_iqr_pct": _r6_stats(all_ref_dff_rel)["iqr"],
        "all_ref_peak_dff_rel_signed_mean_pct": _r6_stats(all_ref_dff_rel)["mean"],
        "all_ref_peak_dff_rel_abs_median_pct": float(np.median(np.abs(all_ref_dff_rel))) if all_ref_dff_rel else float("nan"),
        "all_ref_peak_ref_adu_median": float(np.median(all_ref_ref_adu)) if all_ref_ref_adu else float("nan"),
        "all_ref_peak_pred_adu_median": float(np.median(all_ref_pred_adu)) if all_ref_pred_adu else float("nan"),
        "all_ref_peak_ref_dff_median": float(np.median(all_ref_ref_dff)) if all_ref_ref_dff else float("nan"),
        "all_ref_peak_pred_dff_median": float(np.median(all_ref_pred_dff)) if all_ref_pred_dff else float("nan"),
    })
    return {
        "summary": summary,
        "event_table": event_rows,
        "ref_peaks_all": ref_peaks_all,
        "pred_events": pred_events,
        "pred_peaks_all": pred_peaks_all,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_ref": int(n_ref), "n_pred": int(n_pred),
        "f1": counts["event_f1"], "precision": counts["precision"], "recall": counts["recall"],
    }


def _r6_froc_interp(rows: list[dict], anchor: float) -> float:
    pts: list[tuple[float, float]] = []
    for r in rows:
        fpv = r.get("fp_per_min_per_cell")
        rv = r.get("recall")
        if fpv is None or rv is None:
            continue
        if not (np.isfinite(float(fpv)) and np.isfinite(float(rv))):
            continue
        pts.append((float(fpv), float(rv)))
    if not pts:
        return float("nan")
    pts.sort(key=lambda p: (p[0], -p[1]))
    xs: list[float] = []
    ys: list[float] = []
    for x, y in pts:
        if xs and abs(x - xs[-1]) <= 1e-12:
            ys[-1] = max(ys[-1], y)
        else:
            xs.append(x)
            ys.append(y)
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    # An anchor below the observed operating range has no supported recall.
    # Never clamp the left endpoint: doing so fabricates performance at an
    # unattained false-positive budget.
    if float(anchor) < float(xa[0]):
        return float("nan")
    return float(np.interp(float(anchor), xa, ya, left=float(ya[0]), right=float(ya[-1])))


def evaluate_traces_against_frozen_catalog(
    pred_movie: np.ndarray,
    roi_masks: np.ndarray,
    catalog: dict,
    *,
    norm_stats: dict[str, float] | None = None,
    z_thresh_pred: float = 3.0,
    primary_mode: str = "raw_roi0",
    local_baseline_window: int = 5,
    pixel_um: float = 1.0,
    neighbor_radius_px: float | None = None,
    silent_roi_min_ref_events: int = 0,
    froc_z_grid: tuple[float, ...] | list[float] | None = None,
    froc_fp_anchors: tuple[float, ...] = (1.5, 2.0, 3.0),
    n_time_shift: int = 31,
    return_event_table: bool = True,
) -> dict:
    """R6 Q1 unified physical-domain scoring against a frozen raw-ADU catalog.

    Physical-domain rules (all modes compute ``F_pix = scale * mu + offset``
    without subtracting ``dark_b0``):

    - ``raw_roi0`` (primary): unbiased signed ROI mean first, then non-negative
      clamp at the ROI-trace level, per-ROI ``P20`` F0, and
      ``ΔF/F = (trace - F0) / max(max(F0, 0), f0_floor)`` with the frozen
      catalog floor ``f0_floor = max(1e-4, 0.05 * median_ROI(|F0_ref|))``.
    - ``signed``: fully signed ROI mean without any clamping (same F0/floor rule).
    - ``raw_pix0``: per-pixel ``max(F_pix, 0)`` before ROI averaging (same rule).

    All event metrics (TP/FP/FN, F1, onset lag, matched peak ADU/ΔF/F errors)
    come from ONE 1-to-1 optimal matching table per mode against the frozen
    catalog events (``z_thresh=3`` catalog, fixed ``min_distance_frames`` and
    ``tol_frames``).  Full-reference peak-amplitude errors include missed
    events: both tracks are read at the reference peak frame using the same
    pre-onset local baseline window ``[onset - local_baseline_window, onset - 1]``
    (falling back to F0 when the window is empty).

    Also returns the validation suite: silent-ROI false positives, unilateral
    near-neighbor crosstalk (neighbor has no detected peak in the primary
    prediction within ``+-tol_frames`` of a reference peak of ROI k; compared
    against co-active events where the neighbor does have a predicted peak),
    fixed-z-grid FROC curve (19 points on ``1.50..6.00`` step ``0.25`` by
    default) with linearly interpolated recall at fixed FP anchors, and the
    ``n_time_shift`` (default 31) circular time-shift null negative control.
    """
    masks = np.asarray(roi_masks, dtype=bool)
    if masks.ndim == 2:
        masks = masks[None, ...]
    k_rois = int(masks.shape[0])
    if not isinstance(catalog, dict) or "events" not in catalog:
        raise ValueError("catalog must be a dict built by build_raw_adu_reference_catalog (missing 'events')")
    if "traces" not in catalog:
        raise ValueError("catalog must carry raw-ADU 'traces'")
    ref_traces = np.asarray(catalog["traces"], dtype=np.float64)
    if ref_traces.ndim == 1:
        ref_traces = ref_traces[None, :]
    if ref_traces.shape[0] != k_rois:
        raise ValueError(f"catalog traces has {ref_traces.shape[0]} ROIs but masks has {k_rois}")
    t_len = int(ref_traces.shape[1])
    mov = np.asarray(pred_movie, dtype=np.float32)
    if mov.ndim != 3 or mov.shape[1:] != masks.shape[1:]:
        raise ValueError(f"pred_movie shape {mov.shape} incompatible with masks {masks.shape}")
    if int(mov.shape[0]) != t_len:
        raise ValueError(f"pred_movie frames {mov.shape[0]} != catalog frames {t_len}")

    mode_names = ("raw_roi0", "signed", "raw_pix0")
    if primary_mode not in mode_names:
        raise ValueError(f"Unsupported primary_mode={primary_mode!r}; expected one of {mode_names}")

    fps = float(catalog.get("fps_hz", 7.5))
    fps_eff = max(fps, 1e-6)
    duration_min = (float(t_len) / fps_eff) / 60.0
    min_dist = int(catalog.get("min_distance_frames", max(2, int(round(0.35 * fps_eff)))))
    tol = int(catalog.get("tol_frames", max(1, int(round(0.25 * fps_eff)))))
    f0_floor = float(catalog.get("f0_floor", 1e-4))
    baseline_pct = float(catalog.get("baseline_percentile", 20.0))
    ref_events = list(catalog.get("events") or [])
    f0_ref = np.asarray(
        catalog.get("f0_ref", np.percentile(ref_traces, baseline_pct, axis=-1) if t_len else np.zeros(k_rois)),
        dtype=np.float64,
    ).reshape(-1)
    if f0_ref.size != k_rois:
        raise ValueError(f"catalog f0_ref size {f0_ref.size} != n_rois {k_rois}")
    denom_ref = np.maximum(np.maximum(f0_ref, 0.0), f0_floor)
    dff_ref = (ref_traces - f0_ref[:, None]) / np.maximum(denom_ref, 1e-12)[:, None]

    scale = float(norm_stats["scale"]) if norm_stats is not None else 1.0
    offset = float(norm_stats["offset"]) if norm_stats is not None else 0.0
    flat_mov = mov.reshape(t_len, -1)
    signed_tr = np.zeros((k_rois, t_len), dtype=np.float64)
    pix0_tr = np.zeros((k_rois, t_len), dtype=np.float64)
    neg_pix_total = 0
    roi_pix_total = 0
    neg_frac_roi = np.zeros(k_rois, dtype=np.float64)
    for k in range(k_rois):
        idx = np.flatnonzero(masks[k].ravel())
        if idx.size == 0:
            continue
        vals = flat_mov[:, idx].astype(np.float64) * scale + offset
        signed_tr[k] = vals.mean(axis=-1)
        pix0_tr[k] = np.maximum(vals, 0.0).mean(axis=-1)
        nneg = int(np.sum(vals < 0.0))
        neg_frac_roi[k] = float(nneg) / float(vals.size)
        neg_pix_total += nneg
        roi_pix_total += int(vals.size)
    neg_pixel_frac = float(neg_pix_total) / float(roi_pix_total) if roi_pix_total > 0 else 0.0
    raw_roi0_tr = np.maximum(signed_tr, 0.0)
    neg_trace_frac = float(np.mean(signed_tr < 0.0)) if signed_tr.size else 0.0
    traces_by_mode = {"raw_roi0": raw_roi0_tr, "signed": signed_tr, "raw_pix0": pix0_tr}

    # F0 / dF/F arrays per mode (also reused by FROC/crosstalk below).
    f0_by_mode: dict[str, np.ndarray] = {}
    dff_by_mode: dict[str, np.ndarray] = {}
    for mode_name in mode_names:
        tr = traces_by_mode[mode_name]
        f0 = np.percentile(tr, baseline_pct, axis=-1) if k_rois and t_len else np.zeros(k_rois, dtype=np.float64)
        denom = np.maximum(np.maximum(f0, 0.0), f0_floor)
        f0_by_mode[mode_name] = f0
        dff_by_mode[mode_name] = (tr - f0[:, None]) / np.maximum(denom, 1e-12)[:, None]

    mode_outputs: dict[str, Any] = {}
    primary_pack = None
    for mode_name in mode_names:
        pack = _r6_score_mode(
            mode_name=mode_name, trace=traces_by_mode[mode_name],
            f0=f0_by_mode[mode_name],
            denom=np.maximum(np.maximum(f0_by_mode[mode_name], 0.0), f0_floor),
            dff=dff_by_mode[mode_name],
            ref_traces=ref_traces, f0_ref=f0_ref, denom_ref=denom_ref, ref_events=ref_events,
            min_dist=min_dist, tol=tol, z_thresh_pred=float(z_thresh_pred),
            local_window=int(local_baseline_window), fps_hz=fps_eff, duration_min=duration_min,
            n_rois=k_rois, neg_pixel_frac=neg_pixel_frac, neg_trace_frac=neg_trace_frac,
            build_event_table=(mode_name == primary_mode and bool(return_event_table)),
        )
        summ = pack["summary"]
        f0 = f0_by_mode[mode_name]
        hit_rate = float(np.mean(np.maximum(f0, 0.0) < f0_floor)) if k_rois else 0.0
        f0_bias = f0 - f0_ref
        summ["f0_floor_hit_rate"] = hit_rate
        summ["f0_bias_adu_median"] = float(np.median(f0_bias)) if f0_bias.size else float("nan")
        summ["f0_bias_adu_mean"] = float(np.mean(f0_bias)) if f0_bias.size else float("nan")
        summ["neg_pixel_frac_roi_mean"] = float(np.mean(neg_frac_roi)) if k_rois else 0.0
        mode_outputs[mode_name] = summ
        if mode_name == primary_mode:
            primary_pack = pack
    assert primary_pack is not None

    # ---- (a) silent-ROI false positives ----
    silent_mask = np.asarray(
        [len(ref_events[k].get("peaks", [])) <= int(silent_roi_min_ref_events) if k < len(ref_events) else True
         for k in range(k_rois)],
        dtype=bool,
    )
    n_silent = int(silent_mask.sum())
    silent_pred_counts = [int(primary_pack["pred_events"][k]["peaks"].size) for k in range(k_rois) if silent_mask[k]]
    n_silent_pred = int(sum(silent_pred_counts))
    silent_roi_fp = {
        "definition": "ROIs with zero frozen reference catalog events" if int(silent_roi_min_ref_events) == 0
        else f"ROIs with <= {int(silent_roi_min_ref_events)} frozen reference catalog events",
        "n_silent_rois": n_silent,
        "n_total_rois": k_rois,
        "silent_pred_events": n_silent_pred,
        "silent_roi_fp_per_min_per_cell": (
            float(n_silent_pred / max(duration_min * n_silent, 1e-12)) if n_silent > 0 else float("nan")
        ),
        "silent_frac_rois_with_fp": (
            float(np.mean([c > 0 for c in silent_pred_counts])) if silent_pred_counts else float("nan")
        ),
        "silent_mean_pred_per_roi": float(np.mean(silent_pred_counts)) if silent_pred_counts else float("nan"),
        "silent_max_pred_per_roi": float(np.max(silent_pred_counts)) if silent_pred_counts else float("nan"),
    }

    # ---- (b) unilateral near-neighbor crosstalk ----
    crosstalk: dict = {
        "definition": (
            "ordered (active ROI k, nearest/neighbor j): for every frozen reference peak "
            "of k at t_ref the pair is classified UNILATERAL when neighbor j has NO frozen "
            "reference peak within +-tol_frames of t_ref (neighbor is silent in the "
            "reference), and CO-ACTIVE when j also has a reference peak there.  "
            "unilateral_leakage_rate = fraction of unilateral events where j's PREDICTION "
            "has a detected peak within +-tol_frames of t_ref; "
            "unilateral_leakage_rate_trace_gt2sigma = fraction where j's predicted dF/F "
            "at t_ref exceeds +2 robust-sigma; leak_dff = neighbor predicted dF/F at t_ref."
        ),
        "neighbor_mode": "nearest_roi_centroid" if neighbor_radius_px is None else f"radius_{float(neighbor_radius_px):g}_px",
        "n_ordered_pairs": 0,
        "n_ref_events_unilateral": 0,
        "unilateral_neighbor_pred_peak_count": 0,
        "unilateral_leakage_rate": float("nan"),
        "unilateral_leak_dff_median": float("nan"),
        "unilateral_leak_dff_abs_median": float("nan"),
        "n_ref_events_coactive": 0,
        "coactive_neighbor_pred_peak_count": 0,
        "coactive_pred_peak_rate": float("nan"),
        "coactive_leak_dff_median": float("nan"),
        "mean_neighbor_distance_px": float("nan"),
    }
    if k_rois >= 2:
        cents = roi_centroids_um(masks, pixel_um=pixel_um)
        dist = np.linalg.norm(cents[:, None, :] - cents[None, :, :], axis=-1)
        dist_px = dist / max(float(pixel_um), 1e-12)
        neighbors: list[list[int]] = []
        for k in range(k_rois):
            row = dist_px[k].copy()
            row[k] = np.inf
            if neighbor_radius_px is not None:
                js = [int(j) for j in np.flatnonzero(row <= float(neighbor_radius_px))]
            else:
                js = [int(np.argmin(row))] if np.isfinite(row).any() else []
            neighbors.append(js)
        uni_n = uni_leak = uni_peak = co_n = co_leak = 0
        nbr_dists: list[float] = []
        n_pairs = 0
        ref_peaks_all = primary_pack["ref_peaks_all"]
        pred_peaks_all = primary_pack["pred_peaks_all"]
        dff_p = dff_by_mode[primary_mode]
        # Robust noise sigma of each neighbor's predicted dF/F trace (detector's own rule).
        sigma_pred = np.full(k_rois, 1e-6, dtype=np.float64)
        for j in range(k_rois):
            if t_len >= 5:
                evp = detect_calcium_transients(dff_p[j], z_thresh=3.0, min_distance_frames=min_dist)
                sigma_pred[j] = max(float(evp["noise_sigma"]), 1e-6)
        uni_vals: list[float] = []
        co_vals: list[float] = []
        for k in range(k_rois):
            pk_k = ref_peaks_all[k]
            if pk_k.size == 0:
                for j in neighbors[k]:
                    nbr_dists.append(float(dist_px[k, j]))
                    n_pairs += 1
                continue
            for j in neighbors[k]:
                n_pairs += 1
                nbr_dists.append(float(dist_px[k, j]))
                ref_j = ref_peaks_all[j]
                pred_j = pred_peaks_all[j]
                for t_r in np.asarray(pk_k, dtype=np.int64).tolist():
                    t_r = int(t_r)
                    is_uni = not _r6_where_peaks_within(ref_j, t_r, tol)
                    has_pred_peak = _r6_where_peaks_within(pred_j, t_r, tol)
                    if is_uni:
                        uni_n += 1
                        if has_pred_peak:
                            uni_leak += 1
                        if 0 <= t_r < t_len:
                            v = float(dff_p[j, t_r])
                            uni_vals.append(v)
                            if v > 2.0 * sigma_pred[j]:
                                uni_peak += 1
                    else:
                        co_n += 1
                        if has_pred_peak:
                            co_leak += 1
                        if 0 <= t_r < t_len:
                            co_vals.append(float(dff_p[j, t_r]))
        crosstalk.update({
            "n_ordered_pairs": int(n_pairs),
            "n_ref_events_unilateral": int(uni_n),
            "unilateral_neighbor_pred_peak_count": int(uni_leak),
            "unilateral_leakage_rate": float(uni_leak / uni_n) if uni_n > 0 else float("nan"),
            "unilateral_leakage_rate_trace_gt2sigma": float(uni_peak / uni_n) if uni_n > 0 else float("nan"),
            "unilateral_leak_dff_median": float(np.median(uni_vals)) if uni_vals else float("nan"),
            "unilateral_leak_dff_abs_median": float(np.median(np.abs(uni_vals))) if uni_vals else float("nan"),
            "n_ref_events_coactive": int(co_n),
            "coactive_neighbor_pred_peak_count": int(co_leak),
            "coactive_pred_peak_rate": float(co_leak / co_n) if co_n > 0 else float("nan"),
            "coactive_leak_dff_median": float(np.median(co_vals)) if co_vals else float("nan"),
            "mean_neighbor_distance_px": float(np.mean(nbr_dists)) if nbr_dists else float("nan"),
        })

    # ---- (c) fixed z-grid FROC ----
    if froc_z_grid is None:
        froc_z_grid = tuple(round(1.5 + 0.25 * i, 2) for i in range(19))
    froc_rows: list[dict] = []
    dff_primary = dff_by_mode[primary_mode]
    ref_peaks_cat = [np.asarray(ev.get("peaks", []), dtype=np.int64) for ev in ref_events]
    for z in [float(v) for v in froc_z_grid]:
        tp_z = fp_z = fn_z = n_ref_z = n_pred_z = 0
        for k in range(k_rois):
            ref_peaks = ref_peaks_cat[k] if k < len(ref_peaks_cat) else np.zeros(0, dtype=np.int64)
            ev_p = detect_calcium_transients(dff_primary[k], z_thresh=float(z), min_distance_frames=min_dist)
            pp = np.asarray(ev_p["peaks"], dtype=np.int64)
            mm = match_events_optimal(ref_peaks, pp, tol_frames=tol)
            tp_z += int(mm["tp"])
            fp_z += int(mm["fp"])
            fn_z += int(mm["fn"])
            n_ref_z += int(ref_peaks.size)
            n_pred_z += int(pp.size)
        row = {"z_thresh": float(z), **_r6_event_counts(tp_z, fp_z, fn_z, n_pred=n_pred_z, n_ref=n_ref_z, duration_min=duration_min, n_rois=k_rois)}
        froc_rows.append(row)
    froc_interp = {f"{float(a):g}": _r6_froc_interp(froc_rows, float(a)) for a in froc_fp_anchors}
    froc_interp_described = {
        "anchors_fp_per_min_per_cell": [float(a) for a in froc_fp_anchors],
        "recall_at_fp": dict(froc_interp),
    }

    # ---- (d) 31-shift circular time-shift null control ----
    n_shifts = int(n_time_shift)
    shift_frames: list[int] = []
    null_rows: list[dict] = []
    ref_peaks_all = primary_pack["ref_peaks_all"]
    pred_peaks_all = primary_pack["pred_peaks_all"]
    if n_shifts > 0 and t_len > 1:
        for i in range(1, n_shifts + 1):
            sh = int(round(float(i) * float(t_len) / float(n_shifts + 1))) % t_len
            if sh == 0:
                continue
            shift_frames.append(sh)
            tp_s = fp_s = fn_s = n_ref_s = n_pred_s = 0
            for k in range(k_rois):
                ref_p = ref_peaks_all[k]
                pp = np.asarray(pred_peaks_all[k], dtype=np.int64)
                if pp.size:
                    pp = np.sort((pp + sh) % t_len)
                mm = match_events_optimal(ref_p, pp, tol_frames=tol)
                tp_s += int(mm["tp"])
                fp_s += int(mm["fp"])
                fn_s += int(mm["fn"])
                n_ref_s += int(ref_p.size)
                n_pred_s += int(pp.size)
            null_rows.append(_r6_event_counts(tp_s, fp_s, fn_s, n_pred=n_pred_s, n_ref=n_ref_s, duration_min=duration_min, n_rois=k_rois))
    null_summary: dict = {
        "definition": (
            f"{n_shifts} equidistant circular time shifts of every ROI's predicted peak "
            "frames modulo T (shift_i = round(i*T/(n_shifts+1))), re-running the same 1-to-1 "
            "matching against the unchanged frozen reference events."
        ),
        "n_shifts": int(len(null_rows)),
        "shift_frames": shift_frames,
        "observed_tp": int(primary_pack["tp"]),
        "observed_f1": float(primary_pack["f1"]) if primary_pack["f1"] is not None else float("nan"),
        "observed_precision": float(primary_pack["precision"]) if primary_pack["precision"] is not None else float("nan"),
        "observed_recall": float(primary_pack["recall"]) if primary_pack["recall"] is not None else float("nan"),
    }
    if null_rows:
        def _col(key: str) -> np.ndarray:
            vals = []
            for r in null_rows:
                v = r.get(key)
                if v is None:
                    continue
                if np.isfinite(float(v)):
                    vals.append(float(v))
            return np.asarray(vals, dtype=np.float64)
        for key in ("tp", "fp", "fn", "precision", "recall", "event_f1"):
            arr = _col(key)
            label = "f1" if key == "event_f1" else key
            if arr.size:
                null_summary[f"null_{label}_median"] = float(np.median(arr))
                null_summary[f"null_{label}_p95"] = float(np.percentile(arr, 95.0))
                null_summary[f"null_{label}_mean"] = float(np.mean(arr))
            else:
                null_summary[f"null_{label}_median"] = float("nan")
                null_summary[f"null_{label}_p95"] = float("nan")
                null_summary[f"null_{label}_mean"] = float("nan")
    null_summary["observed_exceeds_null_f1_p95"] = bool(
        np.isfinite(null_summary.get("null_f1_p95", float("nan")))
        and np.isfinite(null_summary.get("observed_f1", float("nan")))
        and float(null_summary["observed_f1"]) > float(null_summary["null_f1_p95"])
    )
    null_summary["null_f1_p95"] = null_summary.get("null_f1_p95", float("nan"))
    null_summary["null_f1_median"] = null_summary.get("null_f1_median", float("nan"))
    null_summary["null_tp_median"] = null_summary.get("null_tp_median", float("nan"))
    null_summary["null_tp_p95"] = null_summary.get("null_tp_p95", float("nan"))

    primary_summary = dict(mode_outputs[primary_mode])
    result: dict = {
        "schema": "spur_mpm_v2_r6_unified_catalog_eval_v1",
        "primary_mode": primary_mode,
        "modes_order": list(mode_names),
        "f0_floor": float(f0_floor),
        "baseline_percentile": float(baseline_pct),
        "fps_hz": float(fps_eff),
        "n_frames": int(t_len),
        "n_rois": int(k_rois),
        "n_ref_events": int(primary_pack["n_ref"]),
        "catalog_sha256": str(catalog.get("catalog_sha256", "")),
        "min_distance_frames": int(min_dist),
        "tol_frames": int(tol),
        "local_baseline_window": int(local_baseline_window),
        "norm_stats_used": {"offset": float(offset), "scale": float(scale)},
        "modes": mode_outputs,
        "primary": primary_summary,
        "froc": froc_rows,
        "froc_interp_recall_at_fp": froc_interp,
        "froc_interp_recall_at_fp_described": froc_interp_described,
        "time_shift_null": null_summary,
        "silent_roi_fp": silent_roi_fp,
        "unilateral_crosstalk": crosstalk,
        "event_table_rows": int(len(primary_pack["event_table"])),
    }
    result.update(primary_summary)
    if return_event_table:
        result["event_table"] = primary_pack["event_table"]
    return result
