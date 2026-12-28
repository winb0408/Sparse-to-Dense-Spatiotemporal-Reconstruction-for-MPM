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
