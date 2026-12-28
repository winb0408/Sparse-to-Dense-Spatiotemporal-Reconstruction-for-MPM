"""R5 P2: matched time-budget replay on Neurofinder S1 (ky=4, 1x / 6x, CPU only).

Scientific question
-------------------
At the *same* total scanned-line budget and the *same* physical scan duration,
compare two allocations of the time axis:

* ``sparse_every_frame``: every frame scans 1/4 of the Y rows (ky=4), with
  ``PSIS [0,2,1,3]`` phase order.  Preserves the native frame rate but each
  single frame has only 25% spatial coverage.  Analytic arms ``I0_psis_st``
  (temporal_blend=0.5) and ``I0_gauss_psis`` are always available; optional
  ``predictions_dir`` hooks allow ``T0 / T1 / T2`` predictions once caches exist.
* ``dense_every_fourth``: every 4th frame scans a full frame (100% Y rows),
  giving exactly the same 25% total lines over the same duration.  All four
  full-frame start phases ``t0 in {0,1,2,3}`` are equally weighted: for each
  start phase its ROI traces are interpolated back to the original time grid
  (linear or PCHIP monotone cubic), then the four interpolated traces are
  averaged with equal weight.

Both sides read the **same physically degraded raw ADU movie** (native 1x for
factor=1; ``simulate_low_photon_movie`` with factor=6 and the shared seed for
factor=6).  The high-SNR native dense movie is used ONLY for scoring and for
the fixed physical reference event catalog; it is never a 6x input.

Unified physical ΔF/F scoring (Q0 contract)
-------------------------------------------
* The reference event catalog is built **once** per movie on the common valid
  window ``[3, max_frames - 3)`` by Q0's
  ``spur_mpm.v2.metrics.functional.build_raw_adu_reference_catalog`` on raw ADU
  (float64, no blind b0 subtraction, shared ``f0_floor``, unified peak distance
  and tolerance, deterministic ``catalog_sha256``).
* Every arm's ROI traces are converted to **physical positive fluorescence ΔF/F**
  using the catalog's ``f0_ref`` and ``f0_floor`` (identical domain as the
  reference; peak errors are dimensionless ΔF/F ratios, never ADU).
* Events are detected ONLY on the prediction side with
  ``detect_catalog_events`` / ``match_events_optimal`` (maximum cardinality,
  minimum total time difference), so the reference catalog never changes.
* ``onset_lag_abs_ms = mean(|pred_onset - ref_onset|) * 1000 / fps_hz`` (real ms).

Default main evaluation window is ``[0, 1600)`` (``--max-frames 1600``), strictly
aligned with ``F4_1 / F4_6``.  Outputs are ``temporal_budget.{csv,md}`` written
only with ``--write-final``.
"""

from __future__ import annotations

import argparse
import csv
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

TEST_MOVIES = [
    "neurofinder.02.01",  # Svoboda / anm_0217488 (same lab as train)
    "neurofinder.01.00",  # Hausser(UCL) / 20141213_L83
    "neurofinder.01.01",  # Hausser(UCL) / 20140727_L46
    "neurofinder.03.00",  # Losonczy(Columbia) / jd098, H=498
    "neurofinder.04.00",  # Harvey(Harvard) / MM088
]
EXTERNAL_LAB_MOVIES = TEST_MOVIES[1:]  # 4 external-lab movies
DEV_MOVIE = "neurofinder.00.08"
KY = 4
PHOTON_FACTORS = (1.0, 6.0)
VALID_BOUNDARY = 3
Z_THRESH = 3.0
NOISE_SEED = 20261209
DEFAULT_MAX_FRAMES = 1600
INTERPOLATORS = ("linear", "pchip")


# ---------------------------------------------------------------------------
# Core numeric primitives
# ---------------------------------------------------------------------------
def _local_peak_amplitude(x: np.ndarray, pk: int, min_distance_frames: int) -> float:
    """Amplitude under the exact rule of ``detect_calcium_transients``."""
    i = int(pk)
    lo = max(0, i - max(6, int(min_distance_frames) * 2))
    return float(x[i] - np.min(x[lo : i + 1]))


def to_catalog_dff(physical_traces: np.ndarray, catalog: dict[str, Any]) -> np.ndarray:
    """Convert physical positive-fluorescence ROI traces to the catalog's ΔF/F domain.

    Uses the *frozen* catalog ``f0_ref`` and ``f0_floor`` for every arm so that
    matched/all-ref peak amplitudes are dimensionless ΔF/F ratios (same domain
    as the reference events) and never raw ADU.
    """
    from spur_mpm.v2.metrics.functional import compute_dff_with_floor
    tr = np.asarray(physical_traces, dtype=np.float64)
    dff, _, _ = compute_dff_with_floor(
        tr,
        f0_override=np.asarray(catalog["f0_ref"], dtype=np.float64),
        floor_override=float(catalog["f0_floor"]),
    )
    return dff


def score_roi_traces(
    pred_dff: np.ndarray,
    catalog: dict[str, Any],
    *,
    fps_hz: float,
    duration_min: float,
    z_thresh_pred: float = Z_THRESH,
) -> dict[str, float]:
    """Score predicted ROI ΔF/F traces against Q0's fixed raw-ADU reference catalog.

    Peak errors are relative ΔF/F errors (dimensionless), onset lag is real ms.
    Uses Q0's ``match_events_optimal`` via ``detect_catalog_events``.
    """
    from spur_mpm.v2.metrics.functional import detect_catalog_events, detect_calcium_transients, match_events_optimal

    p = np.asarray(pred_dff, dtype=np.float64)
    g = np.asarray(catalog["dff"], dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != reference shape {g.shape}")
    ev_all = detect_catalog_events(p, catalog, z_thresh_pred=z_thresh_pred)
    min_dist = int(catalog["min_distance_frames"])
    tol = int(catalog["tol_frames"])
    ms_per_frame = 1000.0 / float(fps_hz)
    k_rois, t_len = p.shape

    onset_lags_frames: list[float] = []
    matched_peak_errs: list[float] = []
    fixed_peak_errs: list[float] = []
    rs: list[float] = []

    for k in range(k_rois):
        pk, gk = p[k], g[k]
        aa, bb = pk - pk.mean(), gk - gk.mean()
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        rs.append(float(np.dot(aa, bb) / denom) if denom > 1e-12 else 0.0)

        ref_ev = catalog["events"][k]
        g_peaks = np.asarray(ref_ev["peaks"], dtype=np.int64)
        g_onsets = np.asarray(ref_ev["onsets"], dtype=np.int64)
        g_amps = np.asarray(ref_ev["amplitudes"], dtype=np.float64)
        ev_p = detect_calcium_transients(pk, z_thresh=float(z_thresh_pred), min_distance_frames=min_dist)
        p_peaks = np.asarray(ev_p["peaks"], dtype=np.int64)
        p_onsets = np.asarray(ev_p["onsets"], dtype=np.int64)
        m = match_events_optimal(g_peaks, p_peaks, tol_frames=tol, matcher="optimal")
        g2p = {int(gi): int(pi) for gi, pi in zip(np.asarray(m["matched_ref_ids"]).tolist(), np.asarray(m["matched_pred_ids"]).tolist())}
        for gi, pi in g2p.items():
            onset_lags_frames.append(float(p_onsets[pi] - g_onsets[gi]))
        for gi, (g_pk, g_amp) in enumerate(zip(g_peaks, g_amps)):
            if float(g_amp) <= 1e-6 or int(g_pk) >= t_len:
                continue
            fixed_amp = _local_peak_amplitude(pk, int(g_pk), min_dist)
            fixed_peak_errs.append(abs(fixed_amp - float(g_amp)) / float(g_amp))
            pi = g2p.get(gi)
            if pi is not None:
                p_amp = _local_peak_amplitude(pk, int(p_peaks[pi]), min_dist)
                matched_peak_errs.append(abs(p_amp - float(g_amp)) / float(g_amp))

    tp, fp, fn = int(ev_all["tp"]), int(ev_all["fp"]), int(ev_all["fn"])
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    f1 = 2.0 * prec * rec / (prec + rec) if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0 else float("nan")
    return {
        "event_f1": f1,
        "event_precision": prec,
        "event_recall": rec,
        "fp_per_min_per_cell": float(fp / max(duration_min * k_rois, 1e-9)),
        "onset_lag_abs_ms": float(np.mean(np.abs(onset_lags_frames)) * ms_per_frame) if onset_lags_frames else float("nan"),
        "onset_lag_signed_ms": float(np.mean(onset_lags_frames) * ms_per_frame) if onset_lags_frames else float("nan"),
        "matched_peak_err": float(np.mean(matched_peak_errs)) if matched_peak_errs else float("nan"),
        "all_ref_fixed_time_peak_err": float(np.mean(fixed_peak_errs)) if fixed_peak_errs else float("nan"),
        "dff_pearson_mean": float(np.mean(rs)) if rs else float("nan"),
        "dff_pearson_median": float(np.median(rs)) if rs else float("nan"),
        "n_tp": float(tp),
        "n_fp": float(fp),
        "n_fn": float(fn),
        "n_ref_events": float(ev_all["n_ref_events"]),
        "catalog_sha256": str(catalog["catalog_sha256"]),
    }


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
    trace extraction follow ``eval_neurofinder_phase2``.  Returned traces are
    in physical positive fluorescence ADU (to be mapped to catalog ΔF/F).
    """
    from spur_mpm.v2.sampling import apply_mask, generate_mask, gaussian_smooth_baseline, interpolate_sparse
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm, simulate_low_photon_movie
    from spur_mpm.v2.metrics.functional import extract_roi_traces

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
    out = {}
    for key, arr in (("I0_psis_st", i0), ("I0_gauss_psis", i0_gauss)):
        phys = arr * float(st["scale"]) + float(st["offset"])
        # Keep in raw ADU zero point to match build_raw_adu_reference_catalog
        # (no blind b0 subtraction before converting to catalog ΔF/F).
        np.maximum(phys, 0.0, out=phys)
        out[key] = extract_roi_traces(phys, roi_masks)
    out["norm_stats"] = st
    out["mask"] = mask
    out["degraded_movie"] = vol
    return out


def _interp_phase_traces(
    tr: np.ndarray,
    obs_t: np.ndarray,
    full_t: np.ndarray,
    interpolator: str,
) -> np.ndarray:
    """Interpolate one start phase's observed ROI traces to the full time grid.

    PCHIP is evaluated ONLY inside the observed span ``[obs_t[0], obs_t[-1]]``
    (flat extension to the few edge frames), eliminating PCHIP extrapolation
    caused by cutting the window edges.
    """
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
            out[i] = np.maximum(vals, 0.0)
        return out
    raise ValueError(f"Unknown interpolator {interpolator!r}")


def dense_every_fourth_phase_traces(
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
    precomputed_degraded: np.ndarray | None = None,
    subtract_dark_b0: float | None = None,
) -> dict[str, Any]:
    """Dense-every-fourth arm: 4 INDEPENDENT start phases on the full [0, T) window.

    For each start phase ``t0 in {0,1,2,3}`` (on the FULL movie grid, not the
    trimmed valid window):
      * take only full frames ``t = t0, t0+4, ...`` over the complete [0, T)
        window (T/4 dense frames per phase);
      * interpolate that phase's ROI traces to every frame over [0, T)
        (linear or PCHIP, PCHIP flat-extended at the few edge frames);
      * return each phase's trace array separately (NOT pre-averaged), so every
        phase is scored independently on the common valid window [vs, ve).

    Single-run scanned lines: full window ``n_full_frames_full * H`` (T/4 * H);
    valid-window exact count is ``count(t in [vs,ve) : t % 4 == t0) * H``.
    """
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    t_tot = int(raw_movie.shape[0])
    if valid_end is None:
        valid_end = t_tot
    vs, ve = int(valid_start), int(valid_end)
    factor = float(factor)
    if precomputed_degraded is not None:
        vol_full = np.asarray(precomputed_degraded, dtype=np.float32)
    else:
        vol_full = np.asarray(raw_movie, dtype=np.float32)
        if factor != 1.0:
            vol_full, _ = simulate_low_photon_movie(
                vol_full,
                photon_reduction=factor,
                alpha_adu=float(alpha_adu),
                read_var_adu=float(read_var_adu),
                dark_pedestal_b0=float(dark_b0),
                seed=int(noise_seed),
            )
            vol_full = vol_full.astype(np.float32, copy=False)
    # Raw-ADU zero point (catalog domain); optional b0 subtraction to align the
    # physical domain with cached model traces (traces_pred = b0-subtracted).
    vol = np.maximum(vol_full, np.float32(0.0))
    b0_sub = float(subtract_dark_b0) if subtract_dark_b0 is not None else 0.0
    if b0_sub != 0.0:
        vol = np.maximum(vol - np.float32(b0_sub), np.float32(0.0))

    full_t = np.arange(t_tot, dtype=np.float64)
    local_t = np.arange(t_tot, dtype=np.int64)
    native_full = np.maximum(np.asarray(raw_movie, dtype=np.float32), np.float32(0.0))
    if b0_sub != 0.0:
        native_full = np.maximum(native_full - np.float32(b0_sub), np.float32(0.0))
    native_tr = extract_roi_traces(native_full, roi_masks)
    native_scale = np.median(native_tr, axis=1)
    native_scale = np.where(native_scale > 1e-6, native_scale, 1.0)

    h = int(vol.shape[1])
    phase_traces: list[np.ndarray] = []
    phase_valid_lines: list[int] = []
    phase_full_lines: list[int] = []
    n_full_frames_list: list[int] = []
    for t0 in range(KY):
        sel = np.flatnonzero(local_t % KY == t0)
        if sel.size < 2:
            continue
        tr = extract_roi_traces(vol[sel], roi_masks)
        tr_norm = tr / native_scale[:, None]
        obs_t = sel.astype(np.float64)
        interp_tr = _interp_phase_traces(tr_norm, obs_t, full_t, interpolator)
        interp_tr = interp_tr * native_scale[:, None]
        # valid window slice for independent scoring
        phase_traces.append(np.ascontiguousarray(interp_tr[:, vs:ve]))
        n_valid_frames = int(np.sum((local_t[vs:ve] % KY) == t0))
        phase_valid_lines.append(int(n_valid_frames * h))
        phase_full_lines.append(int(sel.size * h))
        n_full_frames_list.append(int(sel.size))
    if not phase_traces:
        raise RuntimeError(f"No valid full-frame start phases in [0,{t_tot})")
    n_full_frames_full = int(round(np.mean(n_full_frames_list)))
    total_lines_full = int(round(np.mean(phase_full_lines)))
    valid_lines_mean = int(round(np.mean(phase_valid_lines)))
    return {
        "phase_traces": phase_traces,             # 4 arrays, each (K, ve-vs), NOT averaged
        "phase_valid_lines": phase_valid_lines,   # exact valid-window lines per phase
        "phase_full_lines": phase_full_lines,     # full-window (T/4 * H) lines per phase
        "n_full_frames": n_full_frames_full,      # full-window dense frames per phase
        "total_scanned_lines": total_lines_full,  # single-run full-window lines (400*H)
        "valid_window_scanned_lines": valid_lines_mean,
        "valid_start": vs,
        "valid_end": ve,
        "start_phases": list(range(KY)),
        "n_starts_used": len(phase_traces),
    }


def synthetic_self_test() -> None:
    """Small synthetic array test of every core primitive (no files written)."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog, extract_roi_traces
    rng = np.random.default_rng(7)
    t, h, w, k = 32, 16, 16, 2
    movie = rng.gamma(3.0, 30.0, size=(t, h, w)).astype(np.float32)
    masks = np.zeros((k, h, w), dtype=bool)
    masks[0, 2:6, 2:6] = True
    masks[1, 9:13, 9:13] = True
    movie[10:15, 2:6, 2:6] += 200.0
    cat = build_raw_adu_reference_catalog(movie[VALID_BOUNDARY : t - VALID_BOUNDARY], masks, fps_hz=7.0)
    expected_t = t - 2 * VALID_BOUNDARY
    assert cat["dff"].shape == (k, expected_t)
    assert len(cat["events"]) == k
    assert sum(len(e["peaks"]) for e in cat["events"]) >= 1
    assert len(cat["catalog_sha256"]) == 64
    # Q0 matcher basic cases
    from spur_mpm.v2.metrics.functional import match_events_optimal
    m = match_events_optimal(np.array([5, 20]), np.array([5, 30]), tol_frames=2)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    m0 = match_events_optimal(np.array([], dtype=np.int64), np.array([3]), tol_frames=2)
    assert (m0["tp"], m0["fp"], m0["fn"]) == (0, 1, 0)
    # dense_every_fourth: 4 INDEPENDENT start phases on full [0,T), each scored
    # independently on the valid window (no pre-averaging of phase traces).
    for interp in INTERPOLATORS:
        d = dense_every_fourth_phase_traces(movie, masks, factor=1.0, alpha_adu=100.0, read_var_adu=100.0, dark_b0=0.0,
                                            valid_start=VALID_BOUNDARY, valid_end=t - VALID_BOUNDARY, interpolator=interp)
        assert len(d["phase_traces"]) == KY
        assert all(pt.shape == (k, expected_t) for pt in d["phase_traces"])
        assert d["n_full_frames"] == t // KY
        assert d["total_scanned_lines"] == (t // KY) * h
        assert d["n_starts_used"] == KY
        # each phase scored independently -> aggregate has min/max/n_phases
        phase_scores = []
        for pt in d["phase_traces"]:
            dff_pred = to_catalog_dff(pt, cat)
            sc = score_roi_traces(dff_pred, cat, fps_hz=7.0, duration_min=1.0)
            assert sc["catalog_sha256"] == cat["catalog_sha256"]
            assert np.isfinite(sc["event_f1"]) or np.isnan(sc["event_f1"])
            assert sc["n_ref_events"] == sum(len(e["peaks"]) for e in cat["events"])
            phase_scores.append(sc)
        agg = _aggregate_phase_scores(phase_scores, fps_hz=7.0)
        assert agg["n_phases"] == KY
        assert agg["event_f1_min"] <= agg["event_f1"] + 1e-12 <= agg["event_f1_max"] + 2e-12 or np.isnan(agg["event_f1"])
        # phase traces must NOT be identical across phases (no pre-averaging)
        assert not np.allclose(d["phase_traces"][0], d["phase_traces"][1])
    print("[P2] synthetic self-test OK", flush=True)


# ---------------------------------------------------------------------------
# Data loading / orchestration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Spec:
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


_R5_ARM_ALIAS = {
    "T0": "r5_t0_corrected",
    "T1": "r5_t1_control",
    "T2": "r5_t2_full",
}


def _prediction_traces_from_dir(pred_dir: Path, sample_id: str, factor: float, arm: str) -> np.ndarray | None:
    """Optional hook: load T0/T1/T2 physical ROI traces from Q0/phase-3 unified prediction cache."""
    full_arm = _R5_ARM_ALIAS.get(arm, arm)
    npz_cands = [
        pred_dir / f"{sample_id}__{factor:g}__ky4__{full_arm}.npz",
        pred_dir / "val_events" / f"{sample_id}__dev__{factor:g}__ky4__{full_arm}.npz",
        pred_dir / f"{sample_id}__{factor:g}__{full_arm}.npz",
    ]
    for p in npz_cands:
        if p.is_file():
            with np.load(p, allow_pickle=False) as z:
                if "traces_pred" in z.files:
                    return np.asarray(z["traces_pred"], dtype=np.float64)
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
    "split", "sample_id", "short_name", "lab", "photon_factor", "arm_family", "arm", "interpolator",
    "n_rows", "total_scanned_lines", "valid_window_scanned_lines", "scanned_line_fraction", "n_full_frames",
    "valid_start", "valid_end", "catalog_sha256", "n_rois", "fps_hz",
    "event_f1", "event_f1_min", "event_f1_max", "event_precision", "event_recall", "fp_per_min_per_cell",
    "onset_lag_abs_ms", "onset_lag_signed_ms", "matched_peak_err",
    "all_ref_fixed_time_peak_err", "dff_pearson_mean", "dff_pearson_median",
    "n_tp", "n_fp", "n_fn", "n_ref_events", "n_phases",
]


def _mean(vals: list[float]) -> float:
    v = [float(x) for x in vals if np.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def _aggregate_phase_scores(scores: list[dict[str, float]], *, fps_hz: float) -> dict[str, float]:
    """Equal-weight mean over independent start phases (min/max of event_f1 also reported)."""
    keys = [
        "event_f1", "event_precision", "event_recall", "fp_per_min_per_cell",
        "onset_lag_abs_ms", "onset_lag_signed_ms", "matched_peak_err",
        "all_ref_fixed_time_peak_err", "dff_pearson_mean", "dff_pearson_median",
        "n_tp", "n_fp", "n_fn", "n_ref_events",
    ]
    out: dict[str, float] = {}
    for k in keys:
        out[k] = _mean([s.get(k, float("nan")) for s in scores])
    f1s = [float(s["event_f1"]) for s in scores if np.isfinite(float(s.get("event_f1", float("nan"))))]
    out["event_f1_min"] = float(min(f1s)) if f1s else float("nan")
    out["event_f1_max"] = float(max(f1s)) if f1s else float("nan")
    out["n_phases"] = len(scores)
    return out


def run_replay(
    *,
    cache: Path = DEFAULT_CACHE,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_frames: int = DEFAULT_MAX_FRAMES,
    reference_catalog: Path | None = None,
    predictions_dir: Path | None = None,
    write_final: bool = False,
    gauss_sigma: float = 0.8,
) -> list[dict[str, Any]]:
    """Run full P2 replay; write CSV/MD only when ``write_final=True``."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    cat_override = _load_reference_catalog(reference_catalog)
    rows: list[dict[str, Any]] = []
    shape_hw: dict[str, tuple[int, int]] = {}
    entries = [("dev", DEV_MOVIE, max_frames)] + [("test", m, max_frames) for m in TEST_MOVIES]
    for split, sample_id, limit in entries:
        rec, movie, meta = _load_movie_entry(cache, sample_id)
        ns = meta["noise_stats"]
        rois = meta["rois"]
        fps = float(rec["fps_hz"])
        short_name = ".".join(sample_id.split(".")[-2:])
        lab = str(rec.get("lab", "unknown"))
        f0, f1 = 0, min(int(limit), int(movie.shape[0]))
        native = np.asarray(movie[f0:f1], dtype=np.float32)
        t_len, h, w = native.shape
        shape_hw[sample_id] = (h, w)
        vs, ve = VALID_BOUNDARY, t_len - VALID_BOUNDARY
        if cat_override is not None:
            cat = cat_override
            if cat["dff"].shape[1] != (ve - vs):
                raise RuntimeError(f"Catalogue length {cat['dff'].shape[1]} != valid window {ve - vs} for {sample_id}")
        else:
            cat = build_raw_adu_reference_catalog(native[vs:ve], rois, fps_hz=fps, z_thresh=Z_THRESH)
        duration_min = (ve - vs) / fps / 60.0
        print(f"[P2] {split} {sample_id} T={t_len} H={h} W={w} valid=[{vs},{ve}) FPS={fps} "
              f"ROIs={rois.shape[0]} ref_events={sum(len(e['peaks']) for e in cat['events'])} catalog_sha256={cat['catalog_sha256'][:16]}", flush=True)

        for factor in PHOTON_FACTORS:
            sparse = sparse_every_frame_traces(
                native, rois, spec=_Spec("psis", KY, factor),
                alpha_adu=float(ns["alpha_adu"]), read_var_adu=float(ns["read_var_adu"]),
                dark_b0=float(ns["dark_pedestal_b0"]), gaussian_sigma=gauss_sigma,
            )
            sparse_lines = int(sparse["mask"][vs:ve, :, 0].sum())
            sparse_fraction = float(sparse_lines) / float((ve - vs) * h)
            # Align b0 domain: analytic physical traces are in raw-ADU zero point;
            # cached model traces_pred were extracted with norm_stats dark_b0
            # subtracted (max(x*scale+offset-b0,0)).  Subtract the SAME dark_b0
            # from the analytic traces so both arms share one physical domain
            # before to_catalog_dff (no b0 bias difference).
            b0_an = float(sparse["norm_stats"].get("dark_b0", 0.0))
            for arm in ("I0_psis_st", "I0_gauss_psis"):
                tr_an = np.maximum(sparse[arm][:, vs:ve] - b0_an, 0.0) if b0_an != 0.0 else sparse[arm][:, vs:ve]
                traces_dff = to_catalog_dff(tr_an, cat)
                sc = score_roi_traces(traces_dff, cat, fps_hz=fps, duration_min=duration_min)
                rows.append({
                    "split": split, "sample_id": sample_id, "short_name": short_name, "lab": lab,
                    "photon_factor": f"{factor:g}x",
                    "arm_family": "sparse_every_frame", "arm": arm,
                    "interpolator": "temporal_blend0.5" if arm == "I0_psis_st" else f"gauss_sigma{gauss_sigma:g}",
                    "n_rows": h, "total_scanned_lines": int(sparse_lines),
                    "valid_window_scanned_lines": int(sparse_lines),
                    "scanned_line_fraction": f"{sparse_fraction:.4f}", "n_full_frames": 0,
                    "valid_start": vs, "valid_end": ve, "catalog_sha256": cat["catalog_sha256"],
                    "n_rois": int(rois.shape[0]), "fps_hz": fps,
                    "event_f1_min": sc["event_f1"], "event_f1_max": sc["event_f1"], "n_phases": 1, **sc,
                })
            # Optional T0/T1/T2 prediction hook (cached traces_pred already b0-subtracted)
            if predictions_dir is not None:
                for arm in ("T0", "T1", "T2"):
                    tr = _prediction_traces_from_dir(Path(predictions_dir), sample_id, factor, arm)
                    if tr is None:
                        continue
                    tr = np.asarray(tr, dtype=np.float64)
                    sl = tr[:, vs:ve] if tr.shape[1] >= ve else tr[:, : ve - vs]
                    traces_dff = to_catalog_dff(sl, cat)
                    sc = score_roi_traces(traces_dff, cat, fps_hz=fps, duration_min=duration_min)
                    rows.append({
                        "split": split, "sample_id": sample_id, "short_name": short_name, "lab": lab,
                        "photon_factor": f"{factor:g}x", "arm_family": "sparse_every_frame", "arm": arm,
                        "interpolator": "model",
                        "n_rows": h, "total_scanned_lines": int(sparse_lines),
                        "valid_window_scanned_lines": int(sparse_lines),
                        "scanned_line_fraction": f"{sparse_fraction:.4f}", "n_full_frames": 0,
                        "valid_start": vs, "valid_end": ve, "catalog_sha256": cat["catalog_sha256"],
                        "n_rois": int(rois.shape[0]), "fps_hz": fps,
                        "event_f1_min": sc["event_f1"], "event_f1_max": sc["event_f1"], "n_phases": 1, **sc,
                    })

            for interp in INTERPOLATORS:
                d = dense_every_fourth_phase_traces(
                    native, rois, factor=factor,
                    alpha_adu=float(ns["alpha_adu"]), read_var_adu=float(ns["read_var_adu"]),
                    dark_b0=float(ns["dark_pedestal_b0"]),
                    valid_start=vs, valid_end=ve, interpolator=interp,
                    precomputed_degraded=sparse["degraded_movie"],
                    subtract_dark_b0=b0_an,
                )
                phase_scores = []
                for pt in d["phase_traces"]:
                    traces_dff = to_catalog_dff(pt, cat)
                    phase_scores.append(score_roi_traces(traces_dff, cat, fps_hz=fps, duration_min=duration_min))
                agg = _aggregate_phase_scores(phase_scores, fps_hz=fps)
                rows.append({
                    "split": split, "sample_id": sample_id, "short_name": short_name, "lab": lab,
                    "photon_factor": f"{factor:g}x", "arm_family": "dense_every_fourth",
                    "arm": "dense_every_fourth", "interpolator": interp,
                    "n_rows": h, "total_scanned_lines": int(d["total_scanned_lines"]),
                    "valid_window_scanned_lines": int(d["valid_window_scanned_lines"]),
                    "scanned_line_fraction": f"{d['valid_window_scanned_lines'] / max((ve - vs) * h, 1):.4f}",
                    "n_full_frames": int(d["n_full_frames"]),
                    "valid_start": vs, "valid_end": ve, "catalog_sha256": cat["catalog_sha256"],
                    "n_rois": int(rois.shape[0]), "fps_hz": fps, **agg,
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
        _write_md(out_dir / "temporal_budget.md", rows, shape_hw=shape_hw)
        print(f"[P2] wrote {csv_path} and {out_dir / 'temporal_budget.md'}", flush=True)
    return rows


def _write_md(path: Path, rows: list[dict[str, Any]], *, shape_hw: dict[str, tuple[int, int]] | None = None) -> None:
    lines = [
        "# R5 P2｜时间预算回放（ky=4，1× / 6×，统一 `[0, 1600)` 主评估窗）",
        "",
        "同总扫描行数、同真实时长：`sparse_every_frame`（每帧 1/4 行，PSIS）vs `dense_every_fourth`（每 4 帧 1 全帧，**4 个起点相位各自独立插值并各自独立评分**，再取 4 相位等权均值；线性 / PCHIP 时间插值，PCHIP 仅在观测跨度内求值、边缘平延以避免外推）。",
        "统一有效边界 `[3, 1597)` 与 Q0 锁定的 `build_raw_adu_reference_catalog` 原始 ADU 参考事件目录（`catalog_sha256` 逐行记录）；所有臂统一在物理荧光 ΔF/F 域计算峰幅误差，`match_events_optimal` 一对一匹配，Onset lag 已按 `1000/fps` 换算为真实毫秒。",
        "- **单次等预算修正**：`dense_every_fourth` 不再把 4 个相位插值轨迹先平均后检测一次（那相当于使用 100% 稠密帧）；现在每个相位 `t0 ∈ {0,1,2,3}` 独立取完整 `[0, 1600)` 上的 400 个稠密全帧（`t = t0, t0+4, ...`），独立插值回完整 `[0, 1600)`，再在有效窗 `[3, 1597)` 上各自独立评分；表中各指标为 4 相位等权均值，`event_f1_min / event_f1_max` 给出 4 相位范围。",
        "- **b0 暗底统一**：解析臂与缓存 `traces_pred` 均先减去同一 `norm_stats.dark_b0`（缓存模型轨迹即 `max(mu*scale+offset-b0, 0)`）再调用 `to_catalog_dff`，两者无 `b0` 偏置差异。",
        "",
        "| split | 录像 | 倍率 | 方法族 | 臂 | 插值 | Event F1 | F1 min–max | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err (ΔF/F) | All-ref peak err (ΔF/F) | Pearson r |",
        "|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        fmt = lambda k: f"{float(r[k]):.4f}" if isinstance(r.get(k), (float, np.floating)) and np.isfinite(float(r[k])) else "NA"
        fmin = float(r.get("event_f1_min", float("nan")))
        fmax = float(r.get("event_f1_max", float("nan")))
        rng_s = f"{fmin:.4f}–{fmax:.4f}" if (np.isfinite(fmin) and np.isfinite(fmax)) else "NA"
        lines.append(
            f"| {r['split']} | {r['short_name']} | {r['photon_factor']} | {r['arm_family']} | {r['arm']} | {r['interpolator']} | "
            + fmt("event_f1") + " | " + rng_s + " | "
            + " | ".join(fmt(k) for k in ("event_precision", "event_recall", "fp_per_min_per_cell",
                                          "onset_lag_abs_ms", "matched_peak_err", "all_ref_fixed_time_peak_err", "dff_pearson_mean"))
            + " |"
        )

    # ---------------- Summary tables ----------------
    test_rows = [r for r in rows if r["split"] == "test"]
    ext_rows = [r for r in test_rows if r["sample_id"] in EXTERNAL_LAB_MOVIES]
    lab_of = {
        "neurofinder.02.01": "Svoboda", "neurofinder.01.00": "Hausser(UCL)",
        "neurofinder.01.01": "Hausser(UCL)", "neurofinder.03.00": "Losonczy(Columbia)",
        "neurofinder.04.00": "Harvey(Harvard)",
    }
    labs = sorted(set(lab_of.values()))
    metrics = ["event_f1", "event_precision", "event_recall", "fp_per_min_per_cell",
               "onset_lag_abs_ms", "matched_peak_err", "all_ref_fixed_time_peak_err", "dff_pearson_mean"]
    keys = sorted({(r["photon_factor"], r["arm"], r["interpolator"]) for r in test_rows})
    lines += ["", "## 汇总表（5 测试片等权 / 4 外室 / 实验室等权）", "",
              "汇总口径：先按片计算指标，再对录像等权平均；实验室等权先对 `01.00/01.01`（同属 Hausser UCL）取片均值，再对 4 个实验室（Svoboda / Hausser(UCL) / Losonczy(Columbia) / Harvey(Harvard)）等权。`Matched peak err` 与 `All-ref peak err` 为无量纲 ΔF/F 相对误差，`Onset lag` 为真实毫秒。", ""]
    for scope, subset in [("5 测试片等权", test_rows), ("4 外室均值", ext_rows)]:
        lines += [f"### {scope}", "",
                  "| 倍率 | 方法族 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err | All-ref peak err | Pearson r |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for fac, arm, interp in keys:
            sel = [r for r in subset if r["photon_factor"] == fac and r["arm"] == arm and r["interpolator"] == interp]
            if not sel:
                continue
            fam = sel[0]["arm_family"]
            lines.append(f"| {fac} | {fam} | {arm} | {interp} | "
                         + " | ".join(f"{_mean([r[k] for r in sel]):.4f}" for k in metrics) + " |")
        lines.append("")
    lines += ["### 实验室等权均值（4 实验室等权）", "",
              "| 倍率 | 臂 | 插值 | Event F1 | Precision | Recall | FP/min/cell | Onset lag (ms) | Matched peak err | All-ref peak err | Pearson r |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fac, arm, interp in keys:
        lab_means = []
        for lb in labs:
            sel = [r for r in test_rows if r["photon_factor"] == fac and r["arm"] == arm and r["interpolator"] == interp and lab_of.get(r["sample_id"]) == lb]
            if sel:
                lab_means.append([_mean([r[k] for r in sel]) for k in metrics])
        if not lab_means:
            continue
        lines.append(f"| {fac} | {arm} | {interp} | " + " | ".join(f"{_mean([lm[i] for lm in lab_means]):.4f}" for i in range(len(metrics))) + " |")
    lines.append("")

    # ---------------- Honest conclusion based on recomputed numbers ----------------
    def _mean_for(fac: str, arm: str, interp: str) -> float:
        sel = [r for r in test_rows if r["photon_factor"] == fac and r["arm"] == arm and r["interpolator"] == interp]
        return _mean([r["event_f1"] for r in sel])

    lines += ["## 结论（按重算后的真实数字诚实报告）", ""]
    for fac in ("1x", "6x"):
        dense_l = _mean_for(fac, "dense_every_fourth", "linear")
        dense_p = _mean_for(fac, "dense_every_fourth", "pchip")
        lines.append(f"### {fac}（5 测试片 Event F1 均值）")
        lines.append("")
        lines.append(f"- `dense_every_fourth`（4 相位等权独立评分）：linear `{dense_l:.4f}`，PCHIP `{dense_p:.4f}`。")
        for arm, interp in (("I0_psis_st", "temporal_blend0.5"), ("I0_gauss_psis", "gauss_sigma0.8"),
                            ("T0", "model"), ("T1", "model"), ("T2", "model")):
            v = _mean_for(fac, arm, interp)
            best_dense = max(dense_l, dense_p)
            verdict = "高于 dense 最优" if v > best_dense else "低于 dense 最优"
            lines.append(f"- `{arm}`：`{v:.4f}`（相对 dense 最优 {verdict}，Δ = {v - best_dense:+.4f}）。")
        lines.append("")
    lines += [
        "### 权衡说明",
        "",
        "- 上述比较严格在**同总扫描行数（单次 25% 预算）、同真实时长、同冻结 raw-ADU 参考目录**下进行；`dense_every_fourth` 4 个起点相位各自独立插值、独立评分后再取均值，未预平均轨迹。",
        "- 不再使用“1× 全面胜出”之类未经验证的措辞；每个臂与 `dense_every_fourth` 的胜负以重算后的 5 片均值 Event F1 为准（见上），6× 下精度-召回-误报权衡见完整汇总表。",
        "",
    ]

    # ---------------- Per-movie scanned-line audit ----------------
    lines += ["## 每片实测扫描行数核账（统一主评估窗）", "",
              "单次 `sparse_every_frame`（按真实 PSIS 掩码逐帧计数）与单次 `dense_every_fourth`（完整 `[0,1600)` 上 400 个稠密全帧 × H 行；有效窗内精确计数为各相位有效帧数 × H 的均值）总扫描行数匹配（约 25%）。", "",
              "| split | 录像 | H×W | 有效帧数 | sparse 总行数 | dense 单次全窗行数 | dense 有效窗行数 | 每行比例 | 4 起点独立评分 |",
              "|---|---|---|---:|---:|---:|---:|---:|---|"]
    seen = set()
    rec_hw: dict[tuple[str, str], tuple[int, int]] = {}
    for r in rows:
        key = (r["split"], r["sample_id"])
        if key in seen:
            continue
        seen.add(key)
        hw = (shape_hw or {}).get(r["sample_id"], (int(r["n_rows"]), 0))
        rec_hw[key] = hw
        s_line = [x["total_scanned_lines"] for x in rows if x["split"] == r["split"] and x["sample_id"] == r["sample_id"] and x["arm_family"] == "sparse_every_frame"]
        d_line = [x["total_scanned_lines"] for x in rows if x["split"] == r["split"] and x["sample_id"] == r["sample_id"] and x["arm_family"] == "dense_every_fourth"]
        dv_line = [x.get("valid_window_scanned_lines", x["total_scanned_lines"]) for x in rows if x["split"] == r["split"] and x["sample_id"] == r["sample_id"] and x["arm_family"] == "dense_every_fourth"]
        lines.append(f"| {r['split']} | {r['short_name']} | {r['n_rows']}×{rec_hw[(r['split'], r['sample_id'])][1]} | "
                     f"{r['valid_end'] - r['valid_start']} | {s_line[0] if s_line else 'NA'} | {d_line[0] if d_line else 'NA'} | "
                     f"{dv_line[0] if dv_line else 'NA'} | {r['scanned_line_fraction']} | 是 |")
    r03_s = [x["total_scanned_lines"] for x in rows if x["sample_id"] == "neurofinder.03.00" and x["arm_family"] == "sparse_every_frame"]
    r03_d = [x["total_scanned_lines"] for x in rows if x["sample_id"] == "neurofinder.03.00" and x["arm_family"] == "dense_every_fourth"]
    if r03_s and r03_d:
        lines += ["", f"说明：`03.00` 实测 `H=498, W=490`，`498/4=124.5` 行/帧；完整窗 `dense_every_fourth` 单次全窗行数 {r03_d[0]} 行（=400×498），本窗口内实测 PSIS `sparse_every_frame` 扫描 {r03_s[0]} 行（二者差 {r03_s[0] - r03_d[0]} 行，源自帧数/行高模 4 余数）。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="R5 P2 matched time-budget replay (CPU only)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES,
                        help="Common evaluation window [0, max_frames) aligned with F4_1/F4_6")
    parser.add_argument("--reference-catalog", type=Path, default=None,
                        help="Q0 unified reference event catalogue JSON (optional; built via build_raw_adu_reference_catalog if absent)")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                        help="Optional directory with T0/T1/T2 ROI ΔF/F predictions")
    parser.add_argument("--write-final", action="store_true",
                        help="Write temporal_budget.{csv,md}")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-test only")
    parser.add_argument("--smoke-one", action="store_true", help="Run 1 small real movie (00.08 dev) without writing")
    args = parser.parse_args()
    if args.self_test:
        synthetic_self_test()
        return 0
    if args.smoke_one:
        rows = run_replay(cache=args.cache, out_dir=args.out_dir, max_frames=args.max_frames,
                          reference_catalog=args.reference_catalog, predictions_dir=args.predictions_dir,
                          write_final=False)
        print(f"[P2] smoke rows={len(rows)}", flush=True)
        return 0
    if not args.write_final:
        print("[P2] dry-run: pass --write-final to write temporal_budget.{csv,md}", flush=True)
        return 0
    rows = run_replay(cache=args.cache, out_dir=args.out_dir, max_frames=args.max_frames,
                      reference_catalog=args.reference_catalog, predictions_dir=args.predictions_dir,
                      write_final=True)
    print(f"[P2] total rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
