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

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

__all__ = [
    "extract_roi_traces",
    "roi_centroids_um",
    "to_physical_positive_fluorescence",
    "compute_dff",
    "detect_calcium_transients",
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


def compute_dff(
    traces: np.ndarray,
    *,
    f0_percentile: float = 20.0,
    f0_override: np.ndarray | None = None,
    eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``ΔF/F = (F - F0) / max(F0, eps)`` in physical positive domain, returning ``(dff, f0)``."""
    tr = np.asarray(traces, dtype=np.float64)
    squeeze = tr.ndim == 1
    if squeeze:
        tr = tr[None, :]

    if f0_override is not None:
        f0 = np.asarray(f0_override, dtype=np.float64).reshape(-1)
    else:
        f0 = np.percentile(tr, f0_percentile, axis=-1)

    # Guard against near-zero F0 explosion in physical positive fluorescence domain
    floor = np.maximum(float(eps), 0.05 * np.median(np.abs(f0)) if f0.size else float(eps))
    denom = np.maximum(np.abs(f0), floor)
    dff = (tr - f0[:, None]) / denom[:, None]
    if squeeze:
        return dff[0], f0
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
) -> dict[str, float]:
    """Evaluate waveform fidelity, peak attenuation, onset lag, and transient F1 (R1-10 ±250 ms tol)."""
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

        # 1-to-1 event matching for detection F1 & onset lag (unchanged rule:
        # ±match_tol_frames, closest unused predicted peak, ties broken by order).
        used_p: set[int] = set()
        matched_pi_by_gi: dict[int, int] = {}
        for gi, g_pk in enumerate(ev_g["peaks"]):
            best_pi = -1
            best_dist = match_tol_frames + 1
            for pi, p_pk in enumerate(ev_p["peaks"]):
                if pi in used_p:
                    continue
                d = abs(int(p_pk) - int(g_pk))
                if d <= match_tol_frames and d < best_dist:
                    best_dist = d
                    best_pi = pi
            if best_pi >= 0:
                used_p.add(best_pi)
                matched_pi_by_gi[gi] = best_pi
                tp_total += 1
                lag = float(ev_p["onsets"][best_pi] - ev_g["onsets"][gi])
                onset_signed_lags.append(lag)
                onset_abs_lags.append(abs(lag))
            else:
                fn_total += 1
        fp_total += int(ev_p["peaks"].size) - len(used_p)
        n_peak_extra += int(ev_p["peaks"].size) - len(used_p)

        # Peak amplitude & attenuation on 1-to-1 MATCHED pairs only.
        # Both sides use the identical rule from detect_calcium_transients:
        # local baseline min over [max(0, pk - max(6, min_distance*2)), pk],
        # and amplitude is the trace value at that peak minus that baseline
        # (never a window maximum, which can steal a neighbouring rising peak).
        for gi, (g_pk, g_amp) in enumerate(zip(ev_g["peaks"], ev_g["amplitudes"])):
            g_amp = float(g_amp)
            if g_amp <= 1e-6:
                n_peak_skipped_small += 1
                continue
            g_pk = int(g_pk)
            # Fixed-reference-time diagnostic: predicted amplitude measured at
            # the GT peak time g_pk (no re-matching), using the same baseline rule.
            p_amp_fixed, _ = _local_peak_amplitude(pk, g_pk, min_distance_frames)
            fixed_err = abs(p_amp_fixed - g_amp) / g_amp
            peak_fixed_ref_rel_errs.append(fixed_err)

            pi = matched_pi_by_gi.get(gi)
            if pi is not None:
                p_pk = int(ev_p["peaks"][pi])
                p_amp, _ = _local_peak_amplitude(pk, p_pk, min_distance_frames)
                err = abs(p_amp - g_amp) / g_amp
                peak_rel_errs.append(err)
                # Positive attenuation = predicted peak is smaller than GT peak (damped/clipped)
                peak_attens.append((g_amp - p_amp) / g_amp)
                peak_all_gt_rel_errs.append(err)
                n_peak_matched += 1
            else:
                # Missed GT events are NOT silently dropped in the all-GT summary:
                # score them using the fixed-reference-time predicted amplitude.
                peak_all_gt_rel_errs.append(fixed_err)
                n_peak_missed += 1

    ev_prec = float(tp_total / (tp_total + fp_total)) if (tp_total + fp_total) > 0 else 1.0
    ev_rec = float(tp_total / (tp_total + fn_total)) if (tp_total + fn_total) > 0 else 1.0
    ev_f1 = float(2.0 * ev_prec * ev_rec / (ev_prec + ev_rec)) if (ev_prec + ev_rec) > 0 else 0.0

    ms_per_frame = 1000.0 / max(float(fps_hz), 1e-6)
    mean_abs_lag = float(np.mean(onset_abs_lags)) if onset_abs_lags else 0.0
    mean_signed_lag = float(np.mean(onset_signed_lags)) if onset_signed_lags else 0.0

    return {
        "n_rois": float(k_rois),
        "dff_pearson_median": float(np.median(rs)) if rs else float("nan"),
        "dff_pearson_mean": float(np.mean(rs)) if rs else float("nan"),
        "dff_nrmse_median": float(np.median(nrmses)) if nrmses else float("nan"),
        "dff_cosine_median": float(np.median(cos_sims)) if cos_sims else float("nan"),
        # Backwards-compatible keys: matched-only primary peak amplitude metrics.
        "peak_rel_error_mean": float(np.mean(peak_rel_errs)) if peak_rel_errs else float("nan"),
        "peak_attenuation_mean": float(np.mean(peak_attens)) if peak_attens else float("nan"),
        # 固定参考时刻误差 (diagnostic; no event re-matching) and matched-only bias diagnostics.
        "peak_rel_error_fixed_ref_time_mean": (
            float(np.mean(peak_fixed_ref_rel_errs)) if peak_fixed_ref_rel_errs else float("nan")
        ),
        # All non-negligible GT events: matched pairs use matched error, missed GT
        # events use the fixed-reference-time error, so missed peaks are not dropped.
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
) -> dict[str, float]:
    """One-call functional calcium imaging evaluation suite (physical-domain ΔF/F + ±250 ms tol)."""
    from spur_mpm.v2.metrics.image import evaluate_image_metrics

    out = evaluate_image_metrics(pred_movie, gt_movie, obs_mask=obs_mask, data_range=data_range)
    tr_p = _extract_physical_roi_traces(pred_movie, roi_masks, norm_stats=norm_stats, dark_pedestal_b0=dark_pedestal_b0)
    tr_g = _extract_physical_roi_traces(gt_movie, roi_masks, norm_stats=norm_stats, dark_pedestal_b0=dark_pedestal_b0)
    dff_p, _ = compute_dff(tr_p, f0_percentile=f0_percentile)
    dff_g, _ = compute_dff(tr_g, f0_percentile=f0_percentile)

    out.update(evaluate_single_neuron_traces(dff_p, dff_g, fps_hz=fps_hz, match_tol_ms=match_tol_ms))
    cents = roi_centroids_um(roi_masks, pixel_um=pixel_um)
    out.update(evaluate_population_correlations(dff_p, dff_g, cents, near_radius_um=near_radius_um))
    return out
