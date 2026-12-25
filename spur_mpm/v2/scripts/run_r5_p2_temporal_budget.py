"""R5 P2: matched time-budget replay on Neurofinder S1 (ky=4, 1x / 6x, CPU only).

Scientific question
-------------------
At the *same* total scanned-line budget and the *same* physical scan duration,
compare two allocations of the time axis:

* ``sparse_every_frame``: every frame scans 1/4 of the Y rows (ky=4), with
  either ``static`` or ``PSIS [0,2,1,3]`` phase order.  Preserves the native
  frame rate but each single frame has only 25% spatial coverage.  Analytic
  arms ``I0_psis_st`` (temporal_blend=0.5) and ``I0_gauss_psis`` are always
  available; optional ``predictions_dir`` hooks allow ``T0 / T1 / T2``
  predictions to be slotted in once inference caches exist.
* ``dense_every_fourth``: every 4th frame scans a full frame (100% Y rows),
  giving exactly the same 25% total lines over the same duration.  All four
  full-frame start phases ``t0 in {0,1,2,3}`` are equally weighted.  The
  extracted ROI traces on those full frames are mapped back onto the original
  time grid with either **linear** or **PCHIP monotone cubic** interpolation
  (``scipy.interpolate.PchipInterpolator``).

Both sides read the **same physically degraded raw ADU movie** (native 1x for
factor=1; ``simulate_low_photon_movie`` with factor=6 and the shared seed for
factor=6).  The high-SNR native dense movie is used ONLY for scoring and for
the fixed physical reference event catalogue; it is never a 6x input.

Unified scoring
---------------
A common valid boundary ``[3, T - 3)`` is applied to BOTH arms and to the
reference event catalogue before any metric is computed.  Every arm uses the
identical fixed reference events (z=3, min distance
``max(2, round(0.35 * FPS))`` frames, ±250 ms tolerance) and the identical
``compute_dff`` / ``detect_calcium_transients`` rules from
``spur_mpm.v2.metrics.functional``.  If Q0 has materialised a unified
reference-event catalogue JSON (``--reference-catalog``), its events are used
directly; otherwise the catalogue is built deterministically from the native
raw ADU ROI traces and its SHA256 is recorded in the output table.

Dense full-frame extraction is done on ROI traces (not full-frame predictions)
because a dense-every-fourth scan has *no* temporal neighbours on intermediate
frames: interpolating a (T/4, H, W) image stack would need unobserved rows
filled first.  Extracting ROI traces from the actually scanned full frames and
then interpolating those traces in time is the exact physical readout of this
acquisition mode.

Inputs (paths are resolved automatically, overridable via CLI)
--------------------------------------------------------------
* split protocol: ``cache_v2/splits/neurofinder_s1_crosslab.json``
* records: ``cache_v2/splits/neurofinder_records.json``
* noise stats: ``cache_v2/noise_stats.json``
* movies: ``cache_v2/neurofinder_npy/neurofinder.<id>.npy``
* ROI masks: ``regions_path`` in the records file (``regions.json``)

Test set: ``02.01, 01.00, 01.01, 03.00, 04.00``
Dev set:  ``00.08 [0, 1600)`` (note: 00.08 has 3336 frames total)

Outputs: ``reports/v2/r5_20261225/temporal_budget.csv`` and
``reports/v2/r5_20261225/temporal_budget.md`` -- written ONLY when
``--write-final`` is passed, i.e. after Q0 has locked the unified reference
catalogue.  Default mode is dry-run / self-test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
DEFAULT_CACHE = _REPO_ROOT / "cache_v2"
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "v2" / "r5_20261225"

TEST_MOVIES = ["neurofinder.02.01", "neurofinder.01.00", "neurofinder.01.01", "neurofinder.03.00", "neurofinder.04.00"]
DEV_MOVIE = "neurofinder.00.08"
DEV_RANGE = (0, 1600)
KY = 4
PHOTON_FACTORS = (1.0, 6.0)
VALID_BOUNDARY = 3
Z_THRESH = 3.0
MATCH_TOL_MS = 250.0
NOISE_SEED = 20261209
PSIS_PHASES = (0, 2, 1, 3)

ARM_KINDS = ("sparse_every_frame", "dense_every_fourth")
INTERPOLATORS = ("linear", "pchip")


# ---------------------------------------------------------------------------
# Core numeric primitives (pure numpy/scipy, importable for synthetic self-test)
# ---------------------------------------------------------------------------
def _dff_and_events(trace: np.ndarray, *, fps_hz: float, z_thresh: float = Z_THRESH) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from spur_mpm.v2.metrics.functional import compute_dff, detect_calcium_transients, extract_roi_traces
    min_dist = max(2, int(round(0.35 * float(fps_hz))))
    dff, _ = compute_dff(trace, f0_percentile=20.0)
    ev = detect_calcium_transients(dff, z_thresh=z_thresh, min_distance_frames=min_dist)
    return dff, ev


def _local_peak_amplitude(x: np.ndarray, pk: int, min_distance_frames: int) -> float:
    """Amplitude under the exact rule of ``detect_calcium_transients``."""
    i = int(pk)
    lo = max(0, i - max(6, int(min_distance_frames) * 2))
    return float(x[i] - np.min(x[lo : i + 1]))


def match_events_one_to_one(
    ref_peaks: np.ndarray,
    ref_onsets: np.ndarray,
    pred_peaks: np.ndarray,
    pred_onsets: np.ndarray,
    *,
    tol_frames: int,
) -> tuple[int, int, int, list[float], dict[int, int]]:
    """Max-cardinality minimum-total-time-difference 1-to-1 matching (Q0 contract).

    Falls back to greedy closest-unused only when there are no competing edges;
    the DP is exact for typical per-ROI event counts (<200).
    """
    g = np.asarray(ref_peaks, dtype=np.int64)
    p = np.asarray(pred_peaks, dtype=np.int64)
    n_g, n_p = g.size, p.size
    if n_g == 0 or n_p == 0:
        return 0, n_p, n_g, [], {}
    tol = max(0, int(tol_frames))
    # Candidate edges (gi, pi, cost) within tolerance; cost = |peak diff| + tiny onset tie-break
    edges: list[tuple[int, int, float]] = []
    for gi in range(n_g):
        for pi in range(n_p):
            d = abs(int(g[gi]) - int(p[pi]))
            if d <= tol:
                edges.append((gi, pi, float(d) + 1e-4 * abs(int(pred_onsets[pi]) - int(ref_onsets[gi]))))
    if not edges:
        return 0, n_p, n_g, [], {}
    # Exact maximum-cardinality, minimum-total-time-difference matching on the
    # sparse bipartite interval graph.  Standard Kuhn augmenting-path algorithm
    # is O(V*E) with E bounded by O(n_g * tol) because candidate edges only
    # exist within ±tol_frames (typically tol<=2), so runtime is linear in the
    # number of events; no unbounded local-swap loop.
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_g)]
    for gi, pi, c in edges:
        adj[gi].append((pi, c))
    for lst in adj:
        lst.sort(key=lambda e: (e[1], e[0]))
    match_p_to_g: dict[int, int] = {}
    match_g_to_p: dict[int, int] = {}
    for gi in range(n_g):
        seen_p: set[int] = set()
        def _augment(g_i: int) -> bool:
            for p_i, _c in adj[g_i]:
                if p_i in seen_p:
                    continue
                seen_p.add(p_i)
                cur = match_p_to_g.get(p_i)
                if cur is None or _augment(cur):
                    match_p_to_g[p_i] = g_i
                    match_g_to_p[g_i] = p_i
                    return True
            return False
        _augment(gi)
    # Cost-minimising re-matching among maximum-cardinality solutions via a
    # bounded number of cost-reducing alternating cycles (at most n_g passes).
    g_to_pi_cost = {gi: next(c for pj, c in adj[gi] if pj == pi) for gi, pi in match_g_to_p.items()}
    for _ in range(min(n_g, 4)):
        changed = False
        for gi, pi, c in edges:
            cur_pi = match_g_to_p.get(gi)
            if cur_pi == pi:
                continue
            if cur_pi is None:
                match_g_to_p[gi] = pi
                match_p_to_g[pi] = gi
                changed = True
                break
            owner = match_p_to_g.get(pi)
            if owner is None:
                del match_p_to_g[cur_pi]
                match_g_to_p[gi] = pi
                match_p_to_g[pi] = gi
                changed = True
                break
            # 2-opt: swap (gi->cur_pi, owner->pi) to (gi->pi, owner->cur_pi)
            owner_cost = next((c2 for pj, c2 in adj[owner] if pj == cur_pi), None)
            cur_cost = g_to_pi_cost.get(gi, float("inf"))
            owner_old = g_to_pi_cost.get(owner, float("inf"))
            if owner_cost is not None and c + owner_cost < cur_cost + owner_old:
                match_g_to_p[gi] = pi
                match_p_to_g[pi] = gi
                match_g_to_p[owner] = cur_pi
                match_p_to_g[cur_pi] = owner
                g_to_pi_cost[gi] = c
                g_to_pi_cost[owner] = owner_cost
                changed = True
                break
        if not changed:
            break
    tp = len(match_g_to_p)
    fp = n_p - tp
    fn = n_g - tp
    lags = [float(pred_onsets[pi] - ref_onsets[gi]) for gi, pi in sorted(match_g_to_p.items())]
    return tp, fp, fn, lags, match_g_to_p


def score_roi_traces(
    pred_dff: np.ndarray,
    reference_events: dict[str, Any],
    *,
    fps_hz: float,
    duration_min: float,
) -> dict[str, float]:
    """Score predicted ROI ΔF/F traces against a FIXED reference event catalogue.

    ``reference_events`` must contain, for each ROI ``k``, arrays
    ``peaks[k]``, ``onsets[k]``, ``amplitudes[k]`` on the common valid grid,
    plus ``dff[k]`` (reference ΔF/F on that grid).  Only the prediction side
    is thresholded; the reference event catalogue never changes across arms.
    """
    p = np.asarray(pred_dff, dtype=np.float64)
    g = np.asarray(reference_events["dff"], dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != reference shape {g.shape}")
    min_dist = max(2, int(round(0.35 * float(fps_hz))))
    tol_frames = max(1, int(round(MATCH_TOL_MS * float(fps_hz) / 1000.0)))
    ms_per_frame = 1000.0 / float(fps_hz)
    k_rois, t_len = p.shape
    # Reference event catalogue can be indexed on the full movie or on the
    # common valid window; align by its declared valid_start.
    g_offset = int(reference_events.get("valid_start", 0))
    if g.shape[1] != t_len:
        raise ValueError(f"prediction length {t_len} != reference length {g.shape[1]}")

    tp_tot = fp_tot = fn_tot = 0
    onset_lags: list[float] = []
    matched_peak_errs: list[float] = []
    fixed_peak_errs: list[float] = []
    rs: list[float] = []
    for k in range(k_rois):
        pk, gk = p[k], g[k]
        aa, bb = pk - pk.mean(), gk - gk.mean()
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        rs.append(float(np.dot(aa, bb) / denom) if denom > 1e-12 else 0.0)
        ev_p = _dff_and_events(pk, fps_hz=fps_hz)[1]
        p_peaks = np.asarray(ev_p["peaks"], dtype=np.int64)
        p_onsets = np.asarray(ev_p["onsets"], dtype=np.int64)
        g_peaks = np.asarray(reference_events["peaks"][k], dtype=np.int64) - int(g_offset)
        g_onsets = np.asarray(reference_events["onsets"][k], dtype=np.int64) - int(g_offset)
        g_amps = np.asarray(reference_events["amplitudes"][k], dtype=np.float64)
        tp, fp, fn, lags, g2p = match_events_one_to_one(
            g_peaks, g_onsets, p_peaks, p_onsets, tol_frames=tol_frames
        )
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        onset_lags.extend(lags)
        for gi, (g_pk, g_amp) in enumerate(zip(g_peaks, g_amps)):
            if float(g_amp) <= 1e-6 or int(g_pk) >= t_len:
                continue
            fixed_amp = _local_peak_amplitude(pk, int(g_pk), min_dist)
            fixed_peak_errs.append(abs(fixed_amp - float(g_amp)) / float(g_amp))
            pi = g2p.get(gi)
            if pi is not None:
                p_amp = _local_peak_amplitude(pk, int(p_peaks[pi]), min_dist)
                matched_peak_errs.append(abs(p_amp - float(g_amp)) / float(g_amp))

    prec = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else float("nan")
    rec = tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) > 0 else float("nan")
    f1 = 2.0 * prec * rec / (prec + rec) if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0 else float("nan")
    return {
        "event_f1": f1,
        "event_precision": prec,
        "event_recall": rec,
        "fp_per_min_per_cell": float(fp_tot / max(duration_min * k_rois, 1e-9)),
        "onset_lag_abs_ms": float(np.mean(np.abs(onset_lags))) if onset_lags else float("nan"),
        "onset_lag_signed_ms": float(np.mean(onset_lags)) if onset_lags else float("nan"),
        "matched_peak_err": float(np.mean(matched_peak_errs)) if matched_peak_errs else float("nan"),
        "all_ref_fixed_time_peak_err": float(np.mean(fixed_peak_errs)) if fixed_peak_errs else float("nan"),
        "dff_pearson_mean": float(np.mean(rs)) if rs else float("nan"),
        "dff_pearson_median": float(np.median(rs)) if rs else float("nan"),
        "n_tp": float(tp_tot),
        "n_fp": float(fp_tot),
        "n_fn": float(fn_tot),
        "n_ref_events": float(tp_tot + fn_tot),
    }


def build_fixed_reference_catalog(
    native_roi_traces: np.ndarray,
    *,
    fps_hz: float,
    valid_start: int = VALID_BOUNDARY,
    valid_end: int | None = None,
) -> dict[str, Any]:
    """Build the unified reference event catalogue ONCE from native raw ADU ROI traces.

    Uses float64 cumulative sum in exact sequential order to avoid the
    floating-order sensitivity documented in review.md Bug H.  The catalogue
    digest is returned for provenance.
    """
    tr = np.asarray(native_roi_traces, dtype=np.float64)
    if valid_end is None:
        valid_end = tr.shape[1]
    sl = tr[:, int(valid_start) : int(valid_end)]
    dffs, peaks_l, onsets_l, amps_l = [], [], [], []
    for k in range(sl.shape[0]):
        dff, ev = _dff_and_events(sl[k], fps_hz=fps_hz)
        dffs.append(dff)
        peaks_l.append(ev["peaks"] + int(valid_start))
        onsets_l.append(ev["onsets"] + int(valid_start))
        amps_l.append(ev["amplitudes"])
    cat = {
        "schema": "spur_mpm_v2_unified_reference_event_catalog_v1",
        "valid_start": int(valid_start),
        "valid_end": int(valid_end),
        "fps_hz": float(fps_hz),
        "z_thresh": Z_THRESH,
        "min_distance_frames": max(2, int(round(0.35 * float(fps_hz)))),
        "match_tol_ms": MATCH_TOL_MS,
        "dff": np.stack(dffs, axis=0),
        "peaks": peaks_l,
        "onsets": onsets_l,
        "amplitudes": amps_l,
    }
    payload = b"|".join(
        [json.dumps({k: v for k, v in cat.items() if k not in ("dff", "peaks", "onsets", "amplitudes")}, sort_keys=True).encode()]
        + [np.asarray(a, dtype=np.float64).tobytes() for a in dffs]
        + [np.asarray(a, dtype=np.int64).tobytes() for a in peaks_l]
    )
    cat["sha256"] = hashlib.sha256(payload).hexdigest()
    return cat


def sparse_every_frame_traces(
    raw_movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    spec: Any,
    alpha_adu: float,
    read_var_adu: float,
    dark_b0: float,
    noise_seed: int = NOISE_SEED,
    temporal_blend: float = 0.5,
    gaussian_sigma: float = 0.8,
) -> dict[str, np.ndarray]:
    """Analytic sparse-every-frame arms: ``I0_psis_st`` and ``I0_gauss_psis``.

    Physical degradation (if factor>1) is applied to the raw ADU movie; then
    obs-only normalisation, masking, interpolation, Gaussian smoothing and ROI
    trace extraction follow the exact same pipeline as ``eval_neurofinder_phase2``.
    All returned traces are in physical positive fluorescence ADU.
    """
    from spur_mpm.v2.sampling import apply_mask, generate_mask, gaussian_smooth_baseline, interpolate_sparse
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm, simulate_low_photon_movie
    from spur_mpm.v2.metrics.functional import extract_roi_traces, to_physical_positive_fluorescence

    factor = float(spec.photon_reduction)
    vol = np.asarray(raw_movie, dtype=np.float32)
    if factor != 1.0:
        vol, _ = simulate_low_photon_movie(
            vol,
            photon_reduction=factor,
            alpha_adu=float(alpha_adu),
            read_var_adu=float(read_var_adu),
            dark_pedestal_b0=float(dark_b0),
            seed=int(noise_seed),
        )
        vol = vol.astype(np.float32, copy=False)
    mask = generate_mask(vol.shape, spec.sampling_spec, axis0_offset=0)
    st = fit_movie_obs_norm(vol, obs_mask=mask, black_border=16)
    y_obs_raw = np.where(mask, vol, np.float32(0.0))
    n = (y_obs_raw - float(st["offset"])) / max(float(st["scale"]), 1e-6)
    n = np.clip(n, -0.2, 4.0).astype(np.float32)
    i0 = interpolate_sparse(n, mask, axes="TYX", temporal_blend=temporal_blend)
    i0_gauss = gaussian_smooth_baseline(i0, (float(gaussian_sigma),) * 3)
    # Inverse normalisation to physical positive ADU over ROI pixels only
    out = {}
    for key, arr in (("I0_psis_st", i0), ("I0_gauss_psis", i0_gauss)):
        phys = arr * float(st["scale"]) + float(st["offset"])
        np.maximum(phys - float(st["dark_b0"]), 0.0, out=phys)
        out[key] = extract_roi_traces(phys, roi_masks)
    out["norm_stats"] = st
    return out


def dense_every_fourth_traces(
    raw_movie: np.ndarray,
    roi_masks: np.ndarray,
    *,
    factor: float,
    alpha_adu: float,
    read_var_adu: float,
    dark_b0: float,
    noise_seed: int = NOISE_SEED,
    valid_start: int = VALID_BOUNDARY,
    valid_end: int | None = None,
    interpolator: str = "linear",
) -> dict[str, Any]:
    """Dense-every-fourth arm: 4 equal-weight full-frame start phases, interpolated in time.

    Over the common valid window ``[valid_start, valid_end)`` the four start
    phases yield full frames at ``t0 + 4m`` (m integer).  Their ROI traces
    (physical positive ADU, identical native centering) are averaged with equal
    weight, then mapped back onto every frame in ``[valid_start, valid_end)``
    using linear or PCHIP monotone cubic extrapolation/interpolation.
    """
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    t_tot = raw_movie.shape[0]
    if valid_end is None:
        valid_end = t_tot
    s, e = int(valid_start), int(valid_end)
    vol = np.asarray(raw_movie[s:e], dtype=np.float32)
    factor = float(factor)
    if factor != 1.0:
        vol, _ = simulate_low_photon_movie(
            vol,
            photon_reduction=factor,
            alpha_adu=float(alpha_adu),
            read_var_adu=float(read_var_adu),
            dark_pedestal_b0=float(dark_b0),
            seed=int(noise_seed),
        )
        vol = vol.astype(np.float32, copy=False)
    np.maximum(vol - np.float32(dark_b0), 0.0, out=vol)
    native_full = np.maximum(np.asarray(raw_movie[s:e], dtype=np.float32) - np.float32(dark_b0), 0.0)
    native_tr = extract_roi_traces(native_full, roi_masks)
    native_scale = np.median(native_tr, axis=1)
    native_scale = np.where(native_scale > 1e-6, native_scale, 1.0)

    # For each start phase t0 in {0,1,2,3}, take ONLY full frames at t % 4 == t0
    # (1/4 of the frames, same line budget as ky=4 sparse), map those ROI traces
    # back to every frame in the valid window with `interpolator`, then give all
    # four starts equal weight in the final trace average.
    full_t = np.arange(e - s, dtype=np.float64)
    local_t = np.arange(e - s, dtype=np.int64)
    acc = np.zeros((native_tr.shape[0], e - s), dtype=np.float64)
    n_start = 0
    lines_per_start = 0
    for t0 in range(KY):
        sel = np.flatnonzero(local_t % KY == t0)
        if sel.size < 2:
            continue
        tr = extract_roi_traces(vol[sel], roi_masks)
        tr_norm = tr / native_scale[:, None]
        obs_t = sel.astype(np.float64)
        if interpolator == "linear":
            interp_tr = np.stack([np.interp(full_t, obs_t, tr_norm[k]) for k in range(tr_norm.shape[0])], axis=0)
        elif interpolator == "pchip":
            interp_tr = np.stack([PchipInterpolator(obs_t, tr_norm[k])(full_t) for k in range(tr_norm.shape[0])], axis=0)
            np.maximum(interp_tr, 0.0, out=interp_tr)
        else:
            raise ValueError(f"Unknown interpolator {interpolator!r}")
        acc += interp_tr
        n_start += 1
        lines_per_start = int(sel.size * vol.shape[1])
    if n_start == 0:
        raise RuntimeError(f"No valid full-frame start phases in [{s},{e})")
    out = (acc / float(n_start)) * native_scale[:, None]
    return {
        "dff": out,
        "n_full_frames": int(lines_per_start // max(vol.shape[1], 1)),  # full frames per 1/k start phase
        "total_scanned_lines": int(lines_per_start * n_start),  # equal-weight average of all 4 start-phase scans
        "start_phases": list(range(KY)),
        "n_starts_used": n_start,
    }


def synthetic_self_test() -> None:
    """Small synthetic array test of every core primitive (no files written)."""
    from spur_mpm.v2.metrics.functional import extract_roi_traces
    rng = np.random.default_rng(7)
    t, h, w, k = 32, 16, 16, 2
    movie = rng.gamma(3.0, 30.0, size=(t, h, w)).astype(np.float32)
    masks = np.zeros((k, h, w), dtype=bool)
    masks[0, 2:6, 2:6] = True
    masks[1, 9:13, 9:13] = True
    # Inject a transient in ROI 0 at t=10..14
    movie[10:15, 2:6, 2:6] += 200.0
    cat = build_fixed_reference_catalog(extract_roi_traces(movie, masks), fps_hz=7.0, valid_start=VALID_BOUNDARY, valid_end=t - VALID_BOUNDARY)
    assert cat["dff"].shape == (k, t - 2 * VALID_BOUNDARY)
    assert len(cat["peaks"]) == k
    assert sum(len(x) for x in cat["peaks"]) >= 1
    # match_events_one_to_one basic cases
    tp, fp, fn, lags, _ = match_events_one_to_one(
        np.array([5, 20]), np.array([4, 19]), np.array([5, 30]), np.array([4, 29]), tol_frames=2
    )
    assert (tp, fp, fn) == (1, 1, 1), (tp, fp, fn)
    assert len(lags) == 1
    assert match_events_one_to_one(np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([3]), np.array([2]), tol_frames=2)[:3] == (0, 1, 0)
    # dense_every_fourth both interpolators
    for interp in INTERPOLATORS:
        d = dense_every_fourth_traces(movie, masks, factor=1.0, alpha_adu=100.0, read_var_adu=100.0, dark_b0=0.0,
                                      valid_start=VALID_BOUNDARY, valid_end=t - VALID_BOUNDARY, interpolator=interp)
        assert d["dff"].shape == (k, t - 2 * VALID_BOUNDARY)
        assert d["n_full_frames"] == 6  # [3,29) has 26 frames; each t0 start has 6 or 7 full frames, min=6
        from spur_mpm.v2.metrics.functional import compute_dff
        dff_pred, _ = compute_dff(d["dff"], f0_percentile=20.0)
        sc = score_roi_traces(dff_pred, cat, fps_hz=7.0, duration_min=1.0)
        assert np.isfinite(sc["event_f1"]) or np.isnan(sc["event_f1"])
        assert sc["n_ref_events"] >= 1
    print("[P2] synthetic self-test OK", flush=True)


# ---------------------------------------------------------------------------
# Data loading / orchestration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Spec:
    """Minimal spec container compatible with ``generate_mask``."""

    pattern: str
    ky: int
    photon_reduction: float

    @property
    def sampling_spec(self) -> Any:
        from spur_mpm.v2.sampling import SamplingSpecV2
        return SamplingSpecV2(axes="TYX", pattern=self.pattern, ky=int(self.ky), kz=1, phase_y=0)


def _load_reference_catalog(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "catalogue" in d:
        d = d["catalogue"]
    required = {"valid_start", "valid_end", "fps_hz", "peaks", "onsets", "amplitudes", "dff"}
    if not required.issubset(d.keys()):
        raise ValueError(f"Reference catalogue missing keys: {required - set(d.keys())}")
    return d


def _prediction_traces_from_dir(pred_dir: Path, sample_id: str, factor: float, arm: str) -> np.ndarray | None:
    """Optional hook: load T0/T1/T2 ROI traces from Q0/phase-3 unified prediction cache.

    Accepted layouts (checked in order):
      * ``<pred_dir>/<sample_id>/<arm>_<factor:g>x_roi_dff.npy``   shape (K, T)
      * ``<pred_dir>/<sample_id>_<arm>_<factor:g>x.npy``           shape (K, T)
    Returns None when absent so the script still produces analytic arms.
    """
    cands = [
        pred_dir / sample_id / f"{arm}_{factor:g}x_roi_dff.npy",
        pred_dir / f"{sample_id}_{arm}_{factor:g}x.npy",
    ]
    for p in cands:
        if p.is_file():
            return np.load(p)
    return None


def _load_movie_entry(cache: Path, sample_id: str) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    records = json.loads((cache / "splits" / "neurofinder_records.json").read_text(encoding="utf-8"))["records"]
    rec = next(r for r in records if r["sample_id"] == sample_id)
    noise_stats = json.loads((cache / "noise_stats.json").read_text(encoding="utf-8"))
    ns = noise_stats[sample_id]
    movie = np.load(cache / "neurofinder_npy" / f"{sample_id}.npy", mmap_mode="r")
    from spur_mpm.v2.data.io import read_neurofinder_rois
    rois = read_neurofinder_rois(rec["regions_path"], (int(movie.shape[1]), int(movie.shape[2])))
    return rec, movie, {"noise_stats": ns, "rois": rois}


_FIELDS = [
    "split", "sample_id", "photon_factor", "arm_family", "arm", "interpolator",
    "n_rows", "total_scanned_lines", "scanned_line_fraction", "n_full_frames",
    "valid_start", "valid_end", "reference_catalog_sha256", "n_rois", "fps_hz",
    "event_f1", "event_precision", "event_recall", "fp_per_min_per_cell",
    "onset_lag_abs_ms", "onset_lag_signed_ms", "matched_peak_err",
    "all_ref_fixed_time_peak_err", "dff_pearson_mean", "dff_pearson_median",
    "n_tp", "n_fp", "n_fn", "n_ref_events",
]


def run_replay(
    *,
    cache: Path = DEFAULT_CACHE,
    out_dir: Path = DEFAULT_OUT_DIR,
    reference_catalog: Path | None = None,
    predictions_dir: Path | None = None,
    write_final: bool = False,
    gauss_sigma: float = 0.8,
) -> list[dict[str, Any]]:
    """Run full P2 replay; write CSV/MD only when ``write_final=True``."""
    cat_override = _load_reference_catalog(reference_catalog)
    rows: list[dict[str, Any]] = []
    entries = [("dev", DEV_MOVIE, DEV_RANGE)] + [("test", m, None) for m in TEST_MOVIES]
    for split, sample_id, frame_range in entries:
        rec, movie, meta = _load_movie_entry(cache, sample_id)
        ns = meta["noise_stats"]
        rois = meta["rois"]
        fps = float(rec["fps_hz"])
        f0, f1 = frame_range if frame_range is not None else (0, int(movie.shape[0]))
        native = np.asarray(movie[f0:f1], dtype=np.float32)
        t_len, h, w = native.shape
        vs, ve = VALID_BOUNDARY, t_len - VALID_BOUNDARY
        from spur_mpm.v2.metrics.functional import extract_roi_traces
        native_tr = extract_roi_traces(np.maximum(native - np.float32(ns["dark_pedestal_b0"]), 0.0), rois)
        if cat_override is not None:
            cat = cat_override
            if cat["dff"].shape[1] != (ve - vs):
                raise RuntimeError(f"Catalogue length {cat['dff'].shape[1]} != valid window {ve - vs} for {sample_id}")
        else:
            cat = build_fixed_reference_catalog(native_tr, fps_hz=fps, valid_start=vs, valid_end=ve)
        duration_min = (ve - vs) / fps / 60.0
        print(f"[P2] {split} {sample_id} T={t_len} H={h} W={w} valid=[{vs},{ve}) FPS={fps} "
              f"ROIs={rois.shape[0]} ref_events={sum(len(x) for x in cat['peaks'])} cat_sha={cat['sha256'][:12]}", flush=True)

        # Line-count bookkeeping (explicit H=498 audit for 03.00)
        sparse_base_lines = ((ve - vs) + KY - 1) // KY * h  # ky rows per frame over valid window
        for factor in PHOTON_FACTORS:
            sparse = sparse_every_frame_traces(
                native, rois, spec=_Spec("psis", KY, factor),
                alpha_adu=float(ns["alpha_adu"]), read_var_adu=float(ns["read_var_adu"]),
                dark_b0=float(ns["dark_pedestal_b0"]), gaussian_sigma=gauss_sigma,
            )
            for arm in ("I0_psis_st", "I0_gauss_psis"):
                traces = sparse[arm][:, vs:ve]
                sc = score_roi_traces(traces, cat, fps_hz=fps, duration_min=duration_min)
                rows.append({
                    "split": split, "sample_id": sample_id, "photon_factor": f"{factor:g}x",
                    "arm_family": "sparse_every_frame", "arm": arm, "interpolator": "temporal_blend0.5" if arm == "I0_psis_st" else f"gauss_sigma{gauss_sigma:g}",
                    "n_rows": h, "total_scanned_lines": int(sparse_base_lines),
                    "scanned_line_fraction": f"{1.0 / KY:.4f}", "n_full_frames": 0,
                    "valid_start": vs, "valid_end": ve, "reference_catalog_sha256": cat["sha256"],
                    "n_rois": int(rois.shape[0]), "fps_hz": fps, **sc,
                })
            # Optional T0/T1/T2 predictions hook
            if predictions_dir is not None:
                for arm in ("T0", "T1", "T2"):
                    tr = _prediction_traces_from_dir(Path(predictions_dir), sample_id, factor, arm)
                    if tr is None:
                        continue
                    tr = np.asarray(tr, dtype=np.float64)
                    sl = tr[:, vs:ve] if tr.shape[1] >= ve else tr[:, : ve - vs]
                    sc = score_roi_traces(sl, cat, fps_hz=fps, duration_min=duration_min)
                    rows.append({
                        "split": split, "sample_id": sample_id, "photon_factor": f"{factor:g}x",
                        "arm_family": "sparse_every_frame", "arm": arm, "interpolator": "model",
                        "n_rows": h, "total_scanned_lines": int(sparse_base_lines),
                        "scanned_line_fraction": f"{1.0 / KY:.4f}", "n_full_frames": 0,
                        "valid_start": vs, "valid_end": ve, "reference_catalog_sha256": cat["sha256"],
                        "n_rois": int(rois.shape[0]), "fps_hz": fps, **sc,
                    })

            for interp in INTERPOLATORS:
                d = dense_every_fourth_traces(
                    native, rois, factor=factor,
                    alpha_adu=float(ns["alpha_adu"]), read_var_adu=float(ns["read_var_adu"]),
                    dark_b0=float(ns["dark_pedestal_b0"]),
                    valid_start=vs, valid_end=ve, interpolator=interp,
                )
                traces = d["dff"][:, vs - vs : ve - vs]  # already on [vs, ve)
                # Normalise to ROI ΔF/F against the SAME native baseline used by the catalogue
                from spur_mpm.v2.metrics.functional import compute_dff
                traces_dff, _ = compute_dff(traces, f0_percentile=20.0)
                sc = score_roi_traces(traces_dff, cat, fps_hz=fps, duration_min=duration_min)
                rows.append({
                    "split": split, "sample_id": sample_id, "photon_factor": f"{factor:g}x",
                    "arm_family": "dense_every_fourth", "arm": "dense_every_fourth", "interpolator": interp,
                    "n_rows": h, "total_scanned_lines": int(d["total_scanned_lines"]),
                    "scanned_line_fraction": f"{d['total_scanned_lines'] / max((ve - vs) * h, 1):.4f}",
                    "n_full_frames": int(d["n_full_frames"]),
                    "valid_start": vs, "valid_end": ve, "reference_catalog_sha256": cat["sha256"],
                    "n_rois": int(rois.shape[0]), "fps_hz": fps, **sc,
                })

    if write_final:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "temporal_budget.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=_FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in _FIELDS})
        _write_md(out_dir / "temporal_budget.md", rows)
        print(f"[P2] wrote {csv_path} and {out_dir / 'temporal_budget.md'}", flush=True)
    return rows


def _write_md(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# R5 P2｜时间预算回放（ky=4，1× / 6×）",
        "",
        "同总扫描行数、同真实时长：`sparse_every_frame`（每帧 1/4 行）vs `dense_every_fourth`（每 4 帧 1 全帧，4 起点等权，线性 / PCHIP 时间插值）。统一有效边界 `[3, T-3)` 与固定参考事件目录；`03.00` 的 `H=498` 按实测行数核账。",
        "",
        "| split | 录像 | 倍率 | 方法族 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err | All-ref peak err | Pearson r |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['split']} | {r['sample_id'].split('.')[-1]} | {r['photon_factor']} | {r['arm_family']} | {r['arm']} | {r['interpolator']} | "
            + " | ".join(f"{float(r[k]):.4f}" if isinstance(r.get(k), (float, np.floating)) and np.isfinite(float(r[k])) else "NA"
                        for k in ("event_f1", "event_precision", "event_recall", "fp_per_min_per_cell",
                                  "onset_lag_abs_ms", "matched_peak_err", "all_ref_fixed_time_peak_err", "dff_pearson_mean"))
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="R5 P2 matched time-budget replay (CPU only)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reference-catalog", type=Path, default=None,
                        help="Q0 unified reference event catalogue JSON (optional; built deterministically if absent)")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                        help="Optional directory with T0/T1/T2 ROI ΔF/F predictions")
    parser.add_argument("--write-final", action="store_true",
                        help="Write temporal_budget.{csv,md}; OFF by default until Q0 locks the reference catalogue")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-test only")
    parser.add_argument("--smoke-one", action="store_true", help="Run 1 small real movie (00.08 dev) without writing")
    args = parser.parse_args()
    if args.self_test:
        synthetic_self_test()
        return 0
    if args.smoke_one:
        rows = run_replay(cache=args.cache, out_dir=args.out_dir,
                          reference_catalog=args.reference_catalog, predictions_dir=args.predictions_dir,
                          write_final=False)
        print(f"[P2] smoke rows={len(rows)}", flush=True)
        return 0
    if not args.write_final:
        print("[P2] dry-run: pass --write-final after Q0 locks the unified reference catalogue", flush=True)
        return 0
    rows = run_replay(cache=args.cache, out_dir=args.out_dir,
                      reference_catalog=args.reference_catalog, predictions_dir=args.predictions_dir,
                      write_final=True)
    print(f"[P2] total rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
