"""R6 Q1 physical-domain audit: synthetic closed loop + real montage + R5 rescore bridge.

100% CPU only.  Produces under ``reports/v2/r6_20261228/``:

* ``domain_audit.csv``       — per-stage numbers (native ADU -> 6x noise ->
                               dark_b0/scale/offset -> blind alpha/read_var ->
                               inverse normalisation -> raw_roi0/signed/raw_pix0
                               -> F0 -> dF/F) for a synthetic closed-loop suite
                               and real slices (03.00 ROI 165 [340,415),
                               02.01 6x near-zero baseline, 00.08 normal case)
                               comparing legacy ``border_p1`` vs R6 locked
                               ``border_p1_nonneg`` vs diagnostic
                               ``border_median_nonneg``, plus an 11-movie
                               real-video dark_b0 comparison table.
* ``catalog_manifest.json``  — frozen raw-ADU reference catalog manifest for
                               all 5 test movies + 00.08 dev [0,1600) (paths,
                               SHA256, n_events, f0_floor, min_dist, tol,
                               per-ROI event counts) and the unified protocol
                               constants.
* ``r5_to_r6_rescore.csv``   — re-scoring of the SAME existing R5 prediction
                               cache (``r5_pred_cache_20261225/ky4``) under the
                               R5 vs R6 physical domains, explicitly separating
                               the 4 ``read_var=0`` movies from ``03.00`` whose
                               R5 6x cache was contaminated by ``dark_b0=-8098``.
* ``q1_audit.md``            — human-readable audit report.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4] if len(Path(__file__).resolve().parents) > 4 else Path.cwd()
_THIS = Path(__file__).resolve()
# spur_mpm/v2/scripts/run_r6_q1_domain_audit.py -> repo root is parents[3]
for _cand in (_THIS.parents[3], _THIS.parents[2], Path.cwd()):
    if (_cand / "spur_mpm").is_dir():
        _REPO_ROOT = _cand
        break

DEFAULT_REPORTS_DIR = _REPO_ROOT / "reports" / "v2" / "r6_20261228"
DEFAULT_R5_PRED_CACHE = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_pred_cache_20261225/ky4")
DEFAULT_RECORDS = _REPO_ROOT / "cache_v2" / "splits" / "neurofinder_records.json"
DEFAULT_NOISE_STATS = _REPO_ROOT / "cache_v2" / "noise_stats.json"

TEST_MOVIES: tuple[str, ...] = (
    "neurofinder.02.01",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
DEV_MOVIE = "neurofinder.00.08"
WINDOW_FRAMES = 1600
R5_RESCORE_ARMS: tuple[str, ...] = (
    "r5_t0_corrected",
    "r5_t1_control",
    "r5_t2_full",
    "I0_linear_psis",
    "I0_psis_st",
    "I0_gauss_psis",
)
CA_FPS_FALLBACK = 7.5
# R6 locked dark_b0 mode is ``border_p1_nonneg`` (max(0, P1(border)));
# ``border_p1`` is the legacy R1-R5 convention and ``border_median_nonneg`` is
# kept as a diagnostic comparator only.
DARK_B0_MODES: tuple[str, ...] = ("border_p1", "border_p1_nonneg", "border_median_nonneg")
R6_LOCKED_DARK_B0_MODE = "border_p1_nonneg"
DARK_B0_MODE_DOCS: dict[str, str] = {
    "border_p1": "legacy R1-R5: P1 percentile of observed border pixels (may be negative)",
    "border_p1_nonneg": "R6 locked: max(0, P1(observed border pixels)); exact 0.0 on dark/clean borders and fixes the 03.00 6x -8098 ADU collapse",
    "border_median_nonneg": "diagnostic comparator: max(0, median(observed border pixels)); over-subtracts bright tissue-filled borders (e.g. 03.00 1x ~2375 ADU, 01.00 1x ~341 ADU)",
}
ALL_MOVIES: tuple[str, ...] = (
    "neurofinder.00.00",
    "neurofinder.00.01",
    "neurofinder.00.04",
    "neurofinder.00.05",
    "neurofinder.00.08",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.02.00",
    "neurofinder.02.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)

DOMAIN_AUDIT_FIELDS: list[str] = [
    "case_id", "category", "stage", "dark_b0_mode",
    "mean", "p1", "p20", "p50", "p99", "neg_frac", "clamp_zero_frac", "zero_frac",
    "f0", "peak_height", "f0_floor", "f0_floor_hit_rate", "f0_bias_adu_med",
    "dark_b0", "offset", "scale", "dark_offset_norm", "alpha", "read_var", "noise_source",
    "note",
]

RESCORE_FIELDS: list[str] = [
    "movie", "photon_factor", "arm", "r5_mode", "r6_mode", "domain",
    "event_f1", "precision", "recall", "tp", "fp", "fn", "n_ref", "n_pred",
    "fp_per_min_per_cell",
    "onset_lag_signed_ms", "onset_lag_abs_ms",
    "all_ref_peak_adu_signed_med", "all_ref_peak_adu_signed_iqr",
    "all_ref_peak_adu_rel_signed_med_pct", "all_ref_peak_adu_rel_abs_med_pct",
    "all_ref_peak_dff_signed_med", "all_ref_peak_dff_rel_signed_med_pct",
    "matched_peak_adu_signed_med", "matched_peak_dff_signed_med",
    "f0_bias_adu_med", "f0_floor_hit_rate", "neg_pixel_frac", "neg_trace_frac",
    "froc_recall_at_fp_1.5", "froc_recall_at_fp_2", "froc_recall_at_fp_3",
    "null_f1_median", "null_f1_p95", "null_tp_median", "null_tp_p95",
    "silent_roi_fp_per_min_per_cell", "unilateral_leakage_rate",
    "unilateral_leakage_rate_trace_gt2sigma",
    "unilateral_leak_n_ref_events",
    "r5_norm_dark_b0", "r5_norm_offset", "r5_norm_scale", "r5_read_var_override",
    "r5_alpha_override", "r5_dark_offset_norm",
    "roi_contaminated_flag", "bridge_class",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stats_row(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": float("nan"), "p1": float("nan"), "p20": float("nan"),
            "p50": float("nan"), "p99": float("nan"), "neg_frac": float("nan"),
            "clamp_zero_frac": float("nan"), "zero_frac": float("nan"),
            "f0": float("nan"), "peak_height": float("nan"),
        }
    p20 = float(np.percentile(arr, 20.0))
    return {
        "mean": float(np.mean(arr)),
        "p1": float(np.percentile(arr, 1.0)),
        "p20": p20,
        "p50": float(np.percentile(arr, 50.0)),
        "p99": float(np.percentile(arr, 99.0)),
        "neg_frac": float(np.mean(arr < 0.0)),
        "clamp_zero_frac": float(np.mean(np.maximum(arr, 0.0) <= 0.0)),
        "zero_frac": float(np.mean(arr == 0.0)),
        "f0": p20,
        "peak_height": float(np.max(arr) - p20),
    }


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        if not np.isfinite(v):
            return ""
        return f"{v:.6g}"
    return v


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fieldnames})


# ---------------------------------------------------------------------------
# Synthetic closed-loop cases
# ---------------------------------------------------------------------------
def _make_synthetic_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    t, h, w = 96, 32, 32
    tt = np.arange(t, dtype=np.float64)

    def _bump(center: float, width: float = 1.5, amp: float = 1.0) -> np.ndarray:
        return amp * np.exp(-0.5 * ((tt - center) / width) ** 2)

    cases: list[dict[str, Any]] = []
    # 1. Constant: known dark floor 500 ADU, zero signal.
    const = np.full((t, h, w), 500.0, dtype=np.float32)
    cases.append({"case_id": "syn_const_500", "category": "synthetic_constant",
                  "movie": const, "rois": [(8, 16, 8, 16)], "band": (0, t),
                  "note": "constant 500 ADU no event; dark_b0 must stay ~500 and F0~500"})
    # 2. Known dark pedestal + one ROI event.
    dark = np.full((t, h, w), 300.0, dtype=np.float32)
    dark[:, 4:12, 4:12] += (400.0 * _bump(30.0) + 0.0)[:, None, None]
    cases.append({"case_id": "syn_dark_pedestal_300", "category": "synthetic_known_dark",
                  "movie": dark, "rois": [(4, 12, 4, 12)], "band": (0, t),
                  "note": "dark 300 ADU + 400 ADU single peak at t=30"})
    # 3. Single peak.
    single = np.full((t, h, w), 600.0, dtype=np.float32)
    single[:, 8:16, 8:16] += (300.0 * _bump(40.0, 2.0))[:, None, None]
    cases.append({"case_id": "syn_single_peak", "category": "synthetic_single_peak",
                  "movie": single, "rois": [(8, 16, 8, 16)], "band": (0, t),
                  "note": "600 ADU baseline + 300 ADU peak at t=40"})
    # 4. Adjacent double peaks in two neighboring ROIs.
    dbl = np.full((t, h, w), 600.0, dtype=np.float32)
    dbl[:, 4:10, 4:10] += (250.0 * _bump(24.0, 1.5) + 180.0 * _bump(52.0, 1.5))[:, None, None]
    dbl[:, 4:10, 12:18] += (200.0 * _bump(26.0, 1.5))[:, None, None]
    cases.append({"case_id": "syn_adjacent_double_peak", "category": "synthetic_adjacent_double_peak",
                  "movie": dbl, "rois": [(4, 10, 4, 10), (4, 10, 12, 18)], "band": (0, t),
                  "note": "two adjacent ROIs, one with two peaks and one unilateral neighbor event"})
    # 5. No events (pure noise around 400).
    noise_only = (400.0 + rng.normal(0.0, 15.0, size=(t, h, w))).astype(np.float32)
    cases.append({"case_id": "syn_no_event_noise", "category": "synthetic_no_event",
                  "movie": noise_only, "rois": [(6, 14, 6, 14), (18, 26, 18, 26)], "band": (0, t),
                  "note": "Gaussian noise around 400 ADU, zero reference events expected"})
    # 6. Near-zero baseline (0..2 ADU).
    nz = np.clip(rng.poisson(0.05, size=(t, h, w)).astype(np.float32), 0.0, 2.0)
    nz[:, 8:14, 8:14] += (120.0 * _bump(48.0, 1.5))[:, None, None]
    cases.append({"case_id": "syn_near_zero_baseline", "category": "synthetic_near_zero_baseline",
                  "movie": nz, "rois": [(8, 14, 8, 14), (20, 26, 20, 26)], "band": (0, t),
                  "note": "Poisson near-zero baseline + sparse 120 ADU event"})
    return cases


def _roi_masks_from_tuples(shape_hw: tuple[int, int], rois: list[tuple[int, int, int, int]]) -> np.ndarray:
    h, w = shape_hw
    m = np.zeros((len(rois), h, w), dtype=bool)
    for k, (y0, y1, x0, x1) in enumerate(rois):
        m[k, int(y0):int(y1), int(x0):int(x1)] = True
    return m


def _ledger_rows(
    case_id: str,
    category: str,
    raw_movie: np.ndarray,
    deg_movie: np.ndarray | None,
    rois: np.ndarray,
    *,
    fps_hz: float,
    factor: float,
    norm_kwargs: dict[str, Any],
    note: str,
) -> list[dict[str, Any]]:
    """Build the full per-stage domain audit ledger for one case x dark_b0_mode."""
    from spur_mpm.v2.data.func_dataset import estimate_obs_noise_blind, fit_movie_obs_norm
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask, interpolate_sparse, apply_mask

    rows: list[dict[str, Any]] = []
    mode = str(norm_kwargs.get("dark_b0_mode", "border_p1"))
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    ref_movie = np.asarray(raw_movie, dtype=np.float64)
    roi_traces_raw = np.stack(
        [ref_movie[:, r].mean(axis=-1) if r.any() else np.zeros(ref_movie.shape[0]) for r in rois],
        axis=0,
    )
    cat = build_raw_adu_reference_catalog(ref_movie, rois, fps_hz, z_thresh=3.0, baseline_percentile=20.0)
    f0_floor = float(cat["f0_floor"])

    def _add(stage: str, vals: np.ndarray, **extra: Any) -> None:
        st = _stats_row(vals)
        row = {
            "case_id": case_id, "category": category, "stage": stage, "dark_b0_mode": mode,
            "f0_floor": f0_floor, "note": note, **st, **extra,
        }
        rows.append(row)

    # Stage 0: native ADU (ROI pixel pool + ROI mean traces).
    roi_pix = np.concatenate([ref_movie[:, r].ravel() for r in rois if r.any()]) if rois.any() else ref_movie.ravel()
    _add("native_roi_pixels", roi_pix)
    _add("native_roi_traces", roi_traces_raw, f0_bias_adu_med=0.0, f0_floor_hit_rate=float(np.mean(np.maximum(np.percentile(roi_traces_raw, 20.0, axis=-1), 0.0) < f0_floor)) if roi_traces_raw.size else 0.0)

    deg = ref_movie if deg_movie is None else np.asarray(deg_movie, dtype=np.float64)
    if deg_movie is not None:
        deg_pix = np.concatenate([deg[:, r].ravel() for r in rois if r.any()]) if rois.any() else deg.ravel()
        _add("degraded_roi_pixels", deg_pix)
        deg_tr_signed = np.stack(
            [deg[:, r].mean(axis=-1) if r.any() else np.zeros(deg.shape[0]) for r in rois], axis=0
        )
        _add("degraded_roi_traces_signed", deg_tr_signed)

    mask = generate_mask(deg.shape, spec, axis0_offset=0)
    st = fit_movie_obs_norm(deg, obs_mask=mask, black_border=int(norm_kwargs.get("black_border", 16)),
                            dark_b0_mode=mode)
    y_obs_raw = np.where(mask, deg, np.float64(0.0))
    est = estimate_obs_noise_blind(y_obs_raw, mask, st)
    scale = max(float(st["scale"]), 1e-6)
    offset = float(st["offset"])
    dark_b0 = float(st["dark_b0"])
    doff = (offset - dark_b0) / scale
    fit_meta = {
        "dark_b0": dark_b0, "offset": offset, "scale": scale,
        "dark_offset_norm": doff, "alpha": float(est["alpha"]), "read_var": float(est["read_var"]),
        "noise_source": str(est.get("source", "")),
    }
    _add("obs_norm_fit_metadata", np.asarray([dark_b0, offset, scale]), **fit_meta)

    # Normalized observation stream on observed pixels.
    norm_obs = (y_obs_raw - offset) / scale
    norm_obs_clip = np.clip(norm_obs, -0.2, 4.0)
    _add("normalized_obs_pixels", norm_obs_clip[mask] if mask.any() else norm_obs_clip.ravel())
    i0 = interpolate_sparse(norm_obs_clip.astype(np.float32), mask, axes="TYX", temporal_blend=0.0)
    ident = build_raw_adu_reference_catalog(ref_movie, rois, fps_hz, z_thresh=3.0, baseline_percentile=20.0)
    _add_via = lambda stage, arr: _add(stage, arr)  # noqa: E731

    # Inverse normalisation: F_pix = scale * mu + offset (NO dark_b0 subtraction).
    f_pix_neg = i0.astype(np.float64) * scale + offset
    roi_f_signed = np.stack(
        [f_pix_neg[:, r].mean(axis=-1) if r.any() else np.zeros(f_pix_neg.shape[0]) for r in rois], axis=0
    )
    roi_f_pix0 = np.stack(
        [np.maximum(f_pix_neg[:, r], 0.0).mean(axis=-1) if r.any() else np.zeros(f_pix_neg.shape[0]) for r in rois],
        axis=0,
    )
    roi_f_roi0 = np.maximum(roi_f_signed, 0.0)
    for label, tr in (("raw_roi0", roi_f_roi0), ("signed", roi_f_signed), ("raw_pix0", roi_f_pix0)):
        _add(f"inv_norm_{label}_traces", tr.ravel(), **fit_meta)
        f0 = np.percentile(tr, 20.0, axis=-1)
        denom = np.maximum(np.maximum(f0, 0.0), f0_floor)
        dff = (tr - f0[:, None]) / np.maximum(denom, 1e-12)[:, None]
        _add_via(f"dff_{label}", dff.ravel())
        # also record per-ROI summary row with F0/peak
        rows.append({
            "case_id": case_id, "category": category, "stage": f"roi_summary_{label}",
            "dark_b0_mode": mode, "f0": float(np.median(f0)),
            "peak_height": float(np.median(np.max(tr, axis=-1) - f0)),
            "f0_floor": f0_floor,
            "f0_floor_hit_rate": float(np.mean(np.maximum(f0, 0.0) < f0_floor)),
            "f0_bias_adu_med": float(np.median(f0 - np.percentile(roi_traces_raw, 20.0, axis=-1))),
            "mean": float(np.mean(tr)), "p1": float(np.percentile(tr, 1.0)),
            "p20": float(np.percentile(tr, 20.0)), "p50": float(np.percentile(tr, 50.0)),
            "p99": float(np.percentile(tr, 99.0)),
            "neg_frac": float(np.mean(tr < 0.0)),
            "clamp_zero_frac": float(np.mean(np.maximum(tr, 0.0) <= 0.0)),
            "zero_frac": float(np.mean(tr == 0.0)),
            "note": note, **fit_meta,
        })
    rows.append({
        "case_id": case_id, "category": category, "stage": "catalog_identity",
        "dark_b0_mode": mode, "n_ref_events": float(cat["catalog_payload"]["n_events"]),
        "f0_floor": f0_floor, "note": f"catalog_sha256={cat['catalog_sha256']}",
    })
    return rows


def run_synthetic_closed_loop() -> list[dict[str, Any]]:
    rng = np.random.default_rng(20261228)
    rows: list[dict[str, Any]] = []
    for case in _make_synthetic_cases(rng):
        movie = np.asarray(case["movie"], dtype=np.float32)
        rois = _roi_masks_from_tuples(movie.shape[1:], case["rois"])
        for factor in (1.0, 6.0):
            if factor == 1.0:
                deg = None
            else:
                deg, _ = _simulate(movie, alpha_adu=100.0, read_var_adu=100.0, b0=0.0, factor=factor, seed=1234)
            for mode in DARK_B0_MODES:
                rows.extend(_ledger_rows(
                    f"{case['case_id']}__f{factor:g}", str(case["category"]),
                    movie, deg, rois, fps_hz=7.5, factor=factor,
                    norm_kwargs={"dark_b0_mode": mode, "black_border": 4},
                    note=str(case["note"]),
                ))
    return rows


def _simulate(movie: np.ndarray, *, alpha_adu: float, read_var_adu: float, b0: float,
              factor: float, seed: int) -> tuple[np.ndarray, dict[str, float]]:
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie

    return simulate_low_photon_movie(
        np.asarray(movie, dtype=np.float32), photon_reduction=float(factor),
        alpha_adu=float(alpha_adu), read_var_adu=float(read_var_adu),
        dark_pedestal_b0=float(b0), seed=int(seed),
    )


def run_real_slices(records: dict[str, dict[str, Any]], noise_stats: dict[str, Any], reports_dir: Path) -> list[dict[str, Any]]:
    from spur_mpm.v2.data.io import read_neurofinder_rois

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(777)
    # (movie, frame_range, roi_index or None for all, category, factor)
    specs = [
        ("neurofinder.03.00", (340, 415), 165, "real_03.00_roi165_340_415", 6.0),
        ("neurofinder.03.00", (340, 415), 165, "real_03.00_roi165_340_415", 1.0),
        ("neurofinder.02.01", (0, 400), None, "real_02.01_near_zero_baseline", 6.0),
        ("neurofinder.00.08", (0, 600), None, "real_00.08_dev_normal", 6.0),
    ]
    for sample_id, (f0, f1), roi_idx, category, factor in specs:
        rec = records[sample_id]
        raw_full = np.load(rec["noisy_path"], mmap_mode="r")
        raw_slice = np.asarray(raw_full[f0:f1], dtype=np.float32)
        masks_full = read_neurofinder_rois(rec["regions_path"], tuple(raw_full.shape[1:]))
        if roi_idx is not None:
            rois = masks_full[roi_idx][None, ...]
        else:
            # deterministic compact subset of <= 24 ROIs for speed
            k = int(masks_full.shape[0])
            idx = np.unique(np.linspace(0, k - 1, min(k, 24)).round().astype(int))
            rois = masks_full[idx]
        params = dict(noise_stats.get(sample_id, {}))
        if factor == 1.0:
            deg = None
        else:
            deg, _ = _simulate(
                raw_slice, alpha_adu=float(params.get("alpha_adu", 1.0)),
                read_var_adu=float(params.get("read_var_adu", 1.0)),
                b0=float(params.get("dark_pedestal_b0", 0.0)),
                factor=factor, seed=20261209,
            )
        for mode in DARK_B0_MODES:
            rows.extend(_ledger_rows(
                f"{sample_id}__{f0}_{f1}__f{factor:g}", category,
                raw_slice, deg, rois, fps_hz=float(rec.get("fps_hz", 7.5)),
                factor=factor, norm_kwargs={"dark_b0_mode": mode, "black_border": 16},
                note=f"real slice {sample_id}[{f0}:{f1}) rois={rois.shape[0]} params={params}",
            ))
    return rows


def _movie_border_one_arg(arg: tuple[str, str, float, dict[str, Any], int]) -> list[dict[str, Any]]:
    """Worker: 1x and 6x border dark-pedestal estimators for ONE real Neurofinder movie.

    Mirrors the R6 evaluation protocol exactly: window ``[0, min(1600, T))``,
    deterministic PSIS ky=4 observation mask, ``black_border=16`` and the
    simulator ``seed=20261209`` with that movie's own noise parameters.
    """
    sample_id, noisy_path, fps_hz, params, window_frames = arg
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm, simulate_low_photon_movie
    from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask

    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    raw_full = np.load(noisy_path, mmap_mode="r")
    t_end = min(int(window_frames), int(raw_full.shape[0]))
    raw = np.asarray(raw_full[:t_end], dtype=np.float32)
    rows: list[dict[str, Any]] = []
    for factor in (1.0, 6.0):
        if factor == 1.0:
            deg = raw
        else:
            deg, _ = simulate_low_photon_movie(
                raw, photon_reduction=float(factor),
                alpha_adu=float(params.get("alpha_adu", 1.0)),
                read_var_adu=float(params.get("read_var_adu", 1.0)),
                dark_pedestal_b0=float(params.get("dark_pedestal_b0", 0.0)),
                seed=20261209,
            )
            deg = np.asarray(deg, dtype=np.float32)
        mask = generate_mask(deg.shape, spec, axis0_offset=0)
        fits: dict[str, dict[str, float]] = {}
        for mode in DARK_B0_MODES:
            fits[mode] = fit_movie_obs_norm(
                deg, obs_mask=mask, black_border=16, dark_b0_mode=mode,
            )
        # Raw border P1 / median estimators (before the non-negative clamp):
        # border_p1 returns P1 verbatim; border_median_nonneg returns
        # max(0, median) so its reported p50 is the clamped median.
        border_p1_raw = float(fits["border_p1"]["dark_b0"])
        border_median_raw = float(fits["border_median_nonneg"]["dark_b0"])
        for mode in DARK_B0_MODES:
            st = fits[mode]
            scale = max(float(st["scale"]), 1e-6)
            rows.append({
                "case_id": f"{sample_id}__f{factor:g}",
                "category": "real_movie_border_summary",
                "stage": "border_dark_b0_summary",
                "dark_b0_mode": mode,
                "dark_b0": float(st["dark_b0"]),
                "p1": border_p1_raw,
                "p50": border_median_raw,
                "offset": float(st["offset"]),
                "scale": float(st["scale"]),
                "dark_offset_norm": float((float(st["offset"]) - float(st["dark_b0"])) / scale),
                "note": (
                    f"movie={sample_id} factor={factor:g} window=[0,{t_end}) fps={fps_hz:g} "
                    f"border_p1_raw={border_p1_raw:.4f} border_median_clamped={border_median_raw:.4f} "
                    f"mode={mode}"
                ),
            })
    return rows


def run_movie_border_dark_b0(
    records: dict[str, dict[str, Any]],
    noise_stats: dict[str, Any],
    *,
    window_frames: int = WINDOW_FRAMES,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """All 11 real Neurofinder movies x {1x, 6x}: border P1 / median / 3 dark_b0 modes."""
    tasks: list[tuple[str, str, float, dict[str, Any], int]] = []
    for sample_id in ALL_MOVIES:
        rec = records.get(sample_id)
        if rec is None:
            continue
        params = dict(noise_stats.get(sample_id, {}))
        tasks.append((
            sample_id, str(rec["noisy_path"]), float(rec.get("fps_hz", CA_FPS_FALLBACK)),
            params, int(window_frames),
        ))
    if not tasks:
        return []
    rows: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for part in ex.map(_movie_border_one_arg, tasks, chunksize=1):
                rows.extend(part)
                if part:
                    print(f"  movie border dark_b0: {part[0]['case_id']} done", flush=True)
    else:
        for t in tasks:
            part = _movie_border_one_arg(t)
            rows.extend(part)
            if part:
                print(f"  movie border dark_b0: {part[0]['case_id']} done", flush=True)
    order = {m: i for i, m in enumerate(ALL_MOVIES)}
    rows.sort(key=lambda r: (order.get(str(r["case_id"]).rsplit("__f", 1)[0], 99), str(r["case_id"]), str(r["dark_b0_mode"])))
    return rows


def build_catalog_manifest(
    records: dict[str, dict[str, Any]],
    reports_dir: Path,
    *,
    movie_window: int = WINDOW_FRAMES,
) -> dict[str, Any]:
    """Build and save the frozen raw-ADU reference catalog manifest (5 test + 00.08 dev)."""
    from spur_mpm.v2.data.io import read_neurofinder_rois
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    catalogs: list[dict[str, Any]] = []
    out_dir = reports_dir / "catalogs"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = list(TEST_MOVIES) + [DEV_MOVIE]
    for sample_id in targets:
        rec = records[sample_id]
        raw_full = np.load(rec["noisy_path"], mmap_mode="r")
        t_end = min(int(movie_window), int(raw_full.shape[0]))
        raw = np.asarray(raw_full[:t_end], dtype=np.float32)
        masks = read_neurofinder_rois(rec["regions_path"], tuple(raw.shape[1:]))
        fps = float(rec.get("fps_hz", CA_FPS_FALLBACK))
        cat = build_raw_adu_reference_catalog(raw, masks, fps, z_thresh=3.0, baseline_percentile=20.0)
        payload = cat["catalog_payload"]
        cat_path = out_dir / f"{sample_id}__frames_0_{t_end}__z3.json"
        if not cat_path.exists() or json.loads(cat_path.read_text(encoding="utf-8")).get("catalog_sha256") != cat["catalog_sha256"]:
            cat_path.write_text(json.dumps({
                "catalog_payload": payload,
                "catalog_sha256": cat["catalog_sha256"],
                "f0_ref": [float(v) for v in cat["f0_ref"].tolist()],
                "f0_floor": float(cat["f0_floor"]),
                "trace_sha256": hashlib.sha256(np.asarray(cat["traces"], dtype=np.float64).tobytes()).hexdigest(),
            }, indent=1), encoding="utf-8")
        per_roi_counts = [int(len(e.get("peaks", []))) for e in cat["events"]]
        existing_entry = None
        if cat_path.is_file():
            try:
                _old = json.loads(cat_path.read_text(encoding="utf-8"))
                if _old.get("catalog_sha256") == cat["catalog_sha256"]:
                    existing_entry = _old
            except Exception:
                existing_entry = None
        if existing_entry is None or not all(
            k in existing_entry for k in (
                "n_events", "per_roi_counts", "source_movie_sha256", "regions_sha256",
                "catalog_file_sha256",
            )
        ):
            cat_path.write_text(json.dumps({
                "catalog_payload": payload,
                "catalog_sha256": cat["catalog_sha256"],
                "f0_ref": [float(v) for v in cat["f0_ref"].tolist()],
                "f0_floor": float(cat["f0_floor"]),
                "n_events": int(payload["n_events"]),
                "per_roi_counts": per_roi_counts,
                "trace_sha256": hashlib.sha256(np.asarray(cat["traces"], dtype=np.float64).tobytes()).hexdigest(),
                "source_movie_path": str(rec["noisy_path"]),
                "regions_path": str(rec["regions_path"]),
                "frames_window": [0, int(t_end)],
                "fps_hz": float(fps),
                "pixel_um": float(rec.get("pixel_um", 1.0)),
            }, indent=1), encoding="utf-8")
            existing_entry = None
        _meta = json.loads(cat_path.read_text(encoding="utf-8"))
        catalogs.append({
            "sample_id": sample_id,
            "role": "test" if sample_id in TEST_MOVIES else "dev",
            "source_movie_path": str(rec["noisy_path"]),
            "source_movie_sha256": _meta.get("source_movie_sha256") or _sha256_file(Path(rec["noisy_path"])),
            "regions_path": str(rec["regions_path"]),
            "regions_sha256": _meta.get("regions_sha256") or _sha256_file(Path(rec["regions_path"])),
            "n_frames_start": 0, "n_frames_end": int(t_end),
            "native_movie_frames": int(raw_full.shape[0]),
            "fps_hz": fps,
            "pixel_um": float(rec.get("pixel_um", 1.0)),
            "n_rois": int(masks.shape[0]),
            "z_thresh": float(cat["z_thresh"]),
            "baseline_percentile": float(cat["baseline_percentile"]),
            "min_distance_frames": int(cat["min_distance_frames"]),
            "min_distance_s": float(cat["min_distance_frames"]) / max(fps, 1e-6),
            "tol_frames": int(cat["tol_frames"]),
            "tol_s": float(cat["tol_frames"]) / max(fps, 1e-6),
            "f0_floor": float(cat["f0_floor"]),
            "f0_floor_rule": "max(1e-4, 0.05 * median_ROI(|F0_ref|))",
            "n_events": int(payload["n_events"]),
            "catalog_sha256": str(cat["catalog_sha256"]),
            "trace_sha256": _meta.get("trace_sha256", hashlib.sha256(np.asarray(cat["traces"], dtype=np.float64).tobytes()).hexdigest()),
            "per_roi_event_count_median": float(np.median(per_roi_counts)) if per_roi_counts else 0.0,
            "per_roi_event_count_max": int(max(per_roi_counts)) if per_roi_counts else 0,
            "n_silent_rois": int(sum(1 for c in per_roi_counts if c == 0)),
            "catalog_file": str(cat_path.relative_to(reports_dir)),
            "catalog_file_sha256": _sha256_file(cat_path),
        })
    manifest = {
        "schema": "spur_mpm_v2_r6_catalog_manifest_v1",
        "generated_at_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "reference_source": "raw ADU float64 dense movie ROI mean (ascending pixel index), NO blind dark_b0 subtraction",
            "z_thresh": 3.0,
            "baseline_percentile": 20.0,
            "min_distance_rule": "max(2, round(0.35 * fps_hz)) frames",
            "tol_rule": "max(1, round(0.25 * fps_hz)) frames",
            "f0_floor_rule": "max(1e-4, 0.05 * median_ROI(|F0_ref|))",
            "matching": "1-to-1 optimal (max cardinality, min total |dt|) against frozen catalog events",
            "primary_physical_domain": "raw_roi0: F_pix = scale*mu + offset (no dark_b0), unbiased signed ROI mean, non-negative at ROI-trace level, per-ROI P20 F0, shared f0_floor",
            "sensitivity_domains": ["signed", "raw_pix0"],
            "froc_z_grid": [round(1.5 + 0.25 * i, 2) for i in range(19)],
            "froc_fp_anchors": [1.5, 2.0, 3.0],
            "time_shift_null": 31,
        },
        "dark_b0_modes": DARK_B0_MODE_DOCS,
        "dark_b0_mode_locked": R6_LOCKED_DARK_B0_MODE,
        "catalogs": catalogs,
        "n_catalogs": len(catalogs),
        "n_test_events_total": int(sum(c["n_events"] for c in catalogs if c["role"] == "test")),
    }
    (reports_dir / "catalog_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _load_r5_cache_entry(npz_path: Path) -> dict[str, Any]:
    d = np.load(npz_path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    d.close()
    return out


def _r5_rescore_mode_pred(entry: dict[str, Any], mode: str) -> tuple[np.ndarray, dict[str, float]]:
    """Reconstruct the physical-ADU prediction movie for an R5 cache entry.

    - ``r5_stored_b0``: legacy R5 physical transform using the cached
      ``norm_stats`` (subtracts the cached ``norm_dark_b0`` and clamps >= 0).
    - ``r6_identity_adu``: ``mu * scale + offset`` (no ``dark_b0``), i.e. the
      R6 unified ``raw_roi0`` domain on the SAME cached prediction ``mu``.
    """
    mu = np.asarray(entry["mu"], dtype=np.float32)
    scale = float(np.asarray(entry["norm_scale"]).reshape(-1)[0])
    offset = float(np.asarray(entry["norm_offset"]).reshape(-1)[0])
    dark_b0 = float(np.asarray(entry["norm_dark_b0"]).reshape(-1)[0])
    if mode == "r5_stored_b0":
        f_pix = mu.astype(np.float64) * scale + (offset - dark_b0)
        return np.maximum(f_pix, 0.0).astype(np.float32), {"scale": scale, "offset": offset, "dark_b0": dark_b0}
    if mode == "r6_identity_adu":
        f_pix = mu.astype(np.float64) * scale + offset
        return f_pix.astype(np.float32), {"scale": 1.0, "offset": 0.0, "dark_b0": 0.0}
    raise ValueError(f"Unknown R5 rescore mode {mode!r}")


def _rescore_one_arg(arg: tuple[str, float, str, str, str, str, str]) -> list[dict[str, Any]]:
    """Worker: re-score ONE (movie, factor, arm, r5_mode) cache entry under 3 modes."""
    (
        sample_id, factor, arm, r5_mode, noisy_path, regions_path, cache_path,
        rec_fps, rec_pixel_um,
    ) = arg
    from spur_mpm.v2.data.io import read_neurofinder_rois
    from spur_mpm.v2.metrics.functional import (
        build_raw_adu_reference_catalog,
        evaluate_traces_against_frozen_catalog,
    )
    rec_fps = float(rec_fps)
    rec_pixel_um = float(rec_pixel_um)
    raw_full = np.load(noisy_path, mmap_mode="r")
    t_end = min(int(WINDOW_FRAMES), int(raw_full.shape[0]))
    raw = np.asarray(raw_full[:t_end], dtype=np.float32)
    masks = read_neurofinder_rois(regions_path, tuple(raw.shape[1:]))
    cat = build_raw_adu_reference_catalog(raw, masks, rec_fps, z_thresh=3.0, baseline_percentile=20.0)

    entry = _load_r5_cache_entry(Path(cache_path))
    r5_b0 = float(np.asarray(entry["norm_dark_b0"]).reshape(-1)[0])
    r5_rv = float(np.asarray(entry["read_var_override"]).reshape(-1)[0])
    r5_alpha = float(np.asarray(entry["alpha_override"]).reshape(-1)[0])
    r5_doff = float(np.asarray(entry["dark_offset_norm"]).reshape(-1)[0])
    r5_off = float(np.asarray(entry["norm_offset"]).reshape(-1)[0])
    r5_scale = float(np.asarray(entry["norm_scale"]).reshape(-1)[0])
    contaminated = bool(sample_id == "neurofinder.03.00" and factor == 6.0)
    pred_adu, _ns_used = _r5_rescore_mode_pred(entry, r5_mode)
    # ONE unified call computes raw_roi0 (primary) + signed + raw_pix0 + FROC + null.
    res = evaluate_traces_against_frozen_catalog(
        pred_adu, masks, cat, norm_stats=None,
        z_thresh_pred=3.0, primary_mode="raw_roi0",
        local_baseline_window=5, pixel_um=rec_pixel_um,
        n_time_shift=31, return_event_table=False,
    )
    rows: list[dict[str, Any]] = []
    for r6_mode in ("raw_roi0", "signed", "raw_pix0"):
        m = res["modes"][r6_mode]
        row = {
            "movie": sample_id, "photon_factor": float(factor), "arm": arm,
            "r5_mode": r5_mode, "r6_mode": r6_mode, "domain": r6_mode,
            "event_f1": m.get("event_f1"), "precision": m.get("precision"),
            "recall": m.get("recall"), "tp": m.get("tp"), "fp": m.get("fp"),
            "fn": m.get("fn"), "n_ref": m.get("n_ref"), "n_pred": m.get("n_pred"),
            "fp_per_min_per_cell": m.get("fp_per_min_per_cell"),
            "onset_lag_signed_ms": m.get("onset_lag_signed_ms"),
            "onset_lag_abs_ms": m.get("onset_lag_abs_ms"),
            "all_ref_peak_adu_signed_med": m.get("all_ref_peak_adu_signed_err_median"),
            "all_ref_peak_adu_signed_iqr": m.get("all_ref_peak_adu_signed_err_iqr"),
            "all_ref_peak_adu_rel_signed_med_pct": m.get("all_ref_peak_adu_rel_signed_median_pct"),
            "all_ref_peak_adu_rel_abs_med_pct": m.get("all_ref_peak_adu_rel_abs_median_pct"),
            "all_ref_peak_dff_signed_med": m.get("all_ref_peak_dff_signed_err_median"),
            "all_ref_peak_dff_rel_signed_med_pct": m.get("all_ref_peak_dff_rel_signed_median_pct"),
            "matched_peak_adu_signed_med": m.get("matched_peak_adu_signed_err_median"),
            "matched_peak_dff_signed_med": m.get("matched_peak_dff_signed_err_median"),
            "f0_bias_adu_med": m.get("f0_bias_adu_median"),
            "f0_floor_hit_rate": m.get("f0_floor_hit_rate"),
            "neg_pixel_frac": m.get("neg_pixel_frac"),
            "neg_trace_frac": m.get("neg_trace_frac"),
            "froc_recall_at_fp_1.5": res["froc_interp_recall_at_fp"].get("1.5"),
            "froc_recall_at_fp_2": res["froc_interp_recall_at_fp"].get("2"),
            "froc_recall_at_fp_3": res["froc_interp_recall_at_fp"].get("3"),
            "null_f1_median": res["time_shift_null"].get("null_f1_median"),
            "null_f1_p95": res["time_shift_null"].get("null_f1_p95"),
            "null_tp_median": res["time_shift_null"].get("null_tp_median"),
            "null_tp_p95": res["time_shift_null"].get("null_tp_p95"),
            "silent_roi_fp_per_min_per_cell": res["silent_roi_fp"].get("silent_roi_fp_per_min_per_cell"),
            "unilateral_leakage_rate": res["unilateral_crosstalk"].get("unilateral_leakage_rate"),
            "unilateral_leakage_rate_trace_gt2sigma": res["unilateral_crosstalk"].get("unilateral_leakage_rate_trace_gt2sigma"),
            "unilateral_leak_n_ref_events": res["unilateral_crosstalk"].get("n_ref_events_unilateral"),
            "r5_norm_dark_b0": r5_b0, "r5_norm_offset": r5_off, "r5_norm_scale": r5_scale,
            "r5_read_var_override": r5_rv, "r5_alpha_override": r5_alpha,
            "r5_dark_offset_norm": r5_doff,
            "roi_contaminated_flag": int(contaminated),
            "bridge_class": (
                "03.00_6x_contaminated_b0_minus8098_reinfer_required"
                if contaminated else
                ("r5_stored_vs_r6_identity_same_mu_clean_read_var_0" if factor == 6.0
                 else "r5_stored_vs_r6_identity_same_mu_1x")
            ),
        }
        rows.append(row)
    return rows


def run_r5_rescore_bridge(
    records: dict[str, dict[str, Any]],
    catalog_manifest: dict[str, Any],
    r5_cache_dir: Path,
    *,
    window_frames: int = WINDOW_FRAMES,
    arms: tuple[str, ...] = R5_RESCORE_ARMS,
    modes: tuple[str, ...] = ("r5_stored_b0", "r6_identity_adu"),
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Re-score the SAME existing R5 predictions under R5 vs R6 physical domains."""
    cat_by_movie = {c["sample_id"]: c for c in catalog_manifest["catalogs"]}
    tasks: list[tuple] = []
    for sample_id in TEST_MOVIES:
        rec = records[sample_id]
        noisy_path = str(rec["noisy_path"])
        regions_path = str(rec["regions_path"])
        fps = float(rec.get("fps_hz", CA_FPS_FALLBACK))
        pixel_um = float(rec.get("pixel_um", 1.0))
        # Verify catalog sha before spawning workers.
        from spur_mpm.v2.data.io import read_neurofinder_rois
        from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
        raw_full = np.load(noisy_path, mmap_mode="r")
        t_end = min(int(window_frames), int(raw_full.shape[0]))
        raw = np.asarray(raw_full[:t_end], dtype=np.float32)
        masks = read_neurofinder_rois(regions_path, tuple(raw.shape[1:]))
        cat = build_raw_adu_reference_catalog(raw, masks, fps, z_thresh=3.0, baseline_percentile=20.0)
        expected_sha = str(cat_by_movie[sample_id]["catalog_sha256"])
        if expected_sha != str(cat["catalog_sha256"]):
            raise RuntimeError(
                f"catalog sha mismatch for {sample_id}: manifest={expected_sha} rebuilt={cat['catalog_sha256']}"
            )
        for factor in (1.0, 6.0):
            f_tag = "1" if factor == 1.0 else "6"
            for arm in arms:
                cache_path = r5_cache_dir / f"{sample_id}__{f_tag}__ky4__{arm}.npz"
                if not cache_path.is_file():
                    continue
                for r5_mode in modes:
                    tasks.append((sample_id, factor, arm, r5_mode, noisy_path, regions_path,
                                  str(cache_path), fps, pixel_um))
    if not tasks:
        return []
    rows: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for part in ex.map(_rescore_one_arg, tasks, chunksize=1):
                rows.extend(part)
                if part:
                    r0 = part[0]
                    print(f"  rescore {r0['movie']} f={r0['photon_factor']:g}x {r0['arm']} [{r0['r5_mode']}] done", flush=True)
    else:
        for t in tasks:
            part = _rescore_one_arg(t)
            rows.extend(part)
            if part:
                r0 = part[0]
                print(f"  rescore {r0['movie']} f={r0['photon_factor']:g}x {r0['arm']} [{r0['r5_mode']}] done", flush=True)
    order = {m: i for i, m in enumerate(TEST_MOVIES)}
    rows.sort(key=lambda r: (order.get(r["movie"], 99), float(r["photon_factor"]), str(r["arm"]), str(r["r5_mode"]), str(r["r6_mode"])))
    return rows


def _render_q1_audit_md(
    *,
    synth_rows: list[dict[str, Any]],
    real_rows: list[dict[str, Any]],
    movie_border_rows: list[dict[str, Any]],
    catalog_manifest: dict[str, Any],
    rescore_rows: list[dict[str, Any]],
) -> str:
    def _pick(rows: list[dict[str, Any]], case_id: str, stage: str, mode: str) -> dict[str, Any]:
        for r in rows:
            if r["case_id"] == case_id and r["stage"] == stage and r["dark_b0_mode"] == mode:
                return r
        return {}

    md: list[str] = [
        "# R6 Q1 · Physical-domain / dark-pedestal / frozen-catalog audit",
        "",
        f"Generated: {_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec='seconds')} (100% CPU).",
        "",
        "## 1. Root cause & fix summary",
        "",
        "- **Dark-pedestal bug**: `fit_movie_obs_norm` took the P1 percentile of observed border pixels as `dark_b0`.",
        "  On `neurofinder.03.00` 6x (read SD ~3695 ADU) this yielded `dark_b0 ≈ -8098 ADU`; the legacy R5 transform",
        "  `max(scale*mu + offset - dark_b0, 0)` then added `+8098 ADU` to every pixel, and the corrupted",
        "  `dark_offset_norm` collapsed blind `read_var` estimation to `0.0`.",
        "- **Fix (R6 locked)**: `dark_b0_mode='border_p1_nonneg'` (default remains `'border_p1'` for 100% backward compatibility)",
        "  using `max(0.0, P1(observed border pixels))`.  It keeps an exact `0.0` dark floor on dark/clean borders",
        "  (e.g. `03.00` 1x, `02.01`, `00.08`) and eliminates the negative read-noise collapse",
        "  (`03.00` 6x `-8098 ADU` -> `0.0`), while **not** mistaking bright tissue-filled borders for a dark pedestal.",
        "  The earlier `border_median_nonneg` estimator (`max(0.0, median(observed border pixels))`) is retained only as a",
        "  diagnostic comparator: it over-subtracts on bright tissue borders (`03.00` 1x ~2375 ADU, `01.00` 1x ~341 ADU)",
        "  and on strong-noise frames (border median of zero-mean read noise is positive).",
        "  Threaded through `load_func_records`, `FuncClipDataset`, `FuncWindowDataset`, `_prepare_tyx_clip_obs_only`,",
        "  `train.py` (`data.dark_b0_mode`), and `eval_neurofinder_phase2.py` (`--dark-b0-mode`).",
        "- **Unified physical domain (`spur_mpm/v2/metrics/functional.py::evaluate_traces_against_frozen_catalog`)**",
        "  - primary `raw_roi0`: `F_pix = scale*mu + offset` (no dark_b0 subtraction), unbiased signed ROI mean first,",
        "    non-negative clamp on the ROI trace, per-ROI P20 as `F0`, shared frozen-catalog floor",
        "    `f0_floor = max(1e-4, 0.05 * median_ROI(|F0_ref|))`, `ΔF/F = (trace - F0) / max(max(F0,0), f0_floor)`.",
        "  - sensitivity modes `signed` (no clamp at all) and `raw_pix0` (per-pixel clamp before ROI mean).",
        "  - ONE 1-to-1 optimal matching table per mode drives all event metrics; full-reference (incl. FN) peak",
        "    amplitudes use the same pre-onset local baseline window `[onset-5, onset-1]`; full validation suite",
        "    (silent-ROI FP, unilateral near-neighbor crosstalk, 19-point fixed-z FROC, 31 circular time shifts).",
        "",
        "## 2. Synthetic closed-loop ledger (border_p1 vs border_p1_nonneg [R6 locked] vs border_median_nonneg [diagnostic])",
        "",
        "| case | factor | stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | neg_frac | F0 |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    seen = set()
    for r in synth_rows:
        if r["stage"] in ("obs_norm_fit_metadata", "roi_summary_raw_roi0"):
            key = (r["case_id"], r["stage"], r["dark_b0_mode"])
            if key in seen:
                continue
            seen.add(key)
            md.append(
                f"| {r['case_id']} | {r['case_id'].split('__f')[-1]} | {r['stage']} | {r['dark_b0_mode']} | "
                f"{_fmt(r.get('dark_b0'))} | {_fmt(r.get('offset'))} | {_fmt(r.get('scale'))} | "
                f"{_fmt(r.get('dark_offset_norm'))} | {_fmt(r.get('alpha'))} | {_fmt(r.get('read_var'))} | "
                f"{_fmt(r.get('neg_frac'))} | {_fmt(r.get('f0'))} |"
            )
    md += [
        "",
        "## 3. Real slices: `03.00 ROI 165 [340,415)` + `02.01` + `00.08`",
        "",
    ]
    for cid in (
        "neurofinder.03.00__340_415__f6",
        "neurofinder.03.00__340_415__f1",
        "neurofinder.02.01__0_400__f6",
        "neurofinder.00.08__0_600__f6",
    ):
        md.append(f"### {cid}")
        md.append("")
        md.append("| stage | mode | dark_b0 | offset | scale | dark_offset_norm | alpha | read_var | F0 | peak_height | neg_frac |")
        md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        stages = [
            "degraded_roi_traces_signed", "obs_norm_fit_metadata",
            "roi_summary_raw_roi0", "roi_summary_signed", "roi_summary_raw_pix0",
        ]
        for stage in stages:
            for mode in DARK_B0_MODES:
                r = _pick(real_rows, cid, stage, mode)
                if not r:
                    continue
                md.append(
                    f"| {stage} | {mode} | {_fmt(r.get('dark_b0'))} | {_fmt(r.get('offset'))} | "
                    f"{_fmt(r.get('scale'))} | {_fmt(r.get('dark_offset_norm'))} | {_fmt(r.get('alpha'))} | "
                    f"{_fmt(r.get('read_var'))} | {_fmt(r.get('f0'))} | {_fmt(r.get('peak_height'))} | "
                    f"{_fmt(r.get('neg_frac'))} |"
                )
        md.append("")

    # ---- 3b. 11 real Neurofinder movies: border dark-pedestal estimators ----
    md += [
        "## 3b. 11 real Neurofinder movies: border dark-pedestal estimators (1x / 6x)",
        "",
        "Protocol: window `[0, min(1600, T))`, deterministic PSIS ky=4 observation mask, `black_border=16`,",
        "6x simulated with each movie's own noise parameters and `seed=20261209`.",
        "`border_P1` is the raw (possibly negative) P1 of observed border pixels; `border_median` is",
        "`max(0, median)` (the value used by the diagnostic mode).",
        "",
        "| movie | factor | border_P1 | border_median | dark_b0 (border_p1, legacy) | dark_b0 (border_p1_nonneg, R6) | dark_b0 (border_median_nonneg, diag) | dark_offset_norm (R6) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_case_mode: dict[tuple[str, str], dict[str, Any]] = {}
    for r in movie_border_rows:
        by_case_mode[(str(r["case_id"]), str(r["dark_b0_mode"]))] = r
    case_ids: list[str] = []
    for r in movie_border_rows:
        cid = str(r["case_id"])
        if cid not in case_ids:
            case_ids.append(cid)
    for cid in case_ids:
        r_p1 = by_case_mode.get((cid, "border_p1"), {})
        r_pn = by_case_mode.get((cid, "border_p1_nonneg"), {})
        r_md = by_case_mode.get((cid, "border_median_nonneg"), {})
        if not r_pn:
            continue
        movie, factor_tag = cid.rsplit("__f", 1)
        md.append(
            f"| {movie} | {factor_tag}× | {_fmt(r_p1.get('p1'))} | {_fmt(r_p1.get('p50'))} | "
            f"{_fmt(r_p1.get('dark_b0'))} | {_fmt(r_pn.get('dark_b0'))} | {_fmt(r_md.get('dark_b0'))} | "
            f"{_fmt(r_pn.get('dark_offset_norm'))} |"
        )
    md += [
        "",
        "**Reading of the 11-movie table**",
        "- `border_p1_nonneg` (R6 locked) returns an exact `0.0` dark floor on the dark/clean borders and on the",
        "  strong-read-noise 6x frames, while keeping the legacy `border_p1` value wherever the border P1 is positive.",
        "- `border_median_nonneg` over-subtracts on movies whose outer border contains bright tissue",
        "  (e.g. `03.00` 1x ~2375 ADU, `01.00` 1x ~341 ADU) and on strong-noise frames where the median of a",
        "  zero-mean read-noise border is positive (e.g. `03.00` 6x ~1730 ADU).",
        "- Legacy `border_p1` collapses negative under strong read noise (`03.00` 6x `-8098 ADU`), which was the root",
        "  cause of the corrupted `dark_offset_norm` / blind `read_var=0` in the R5 6x cache; `border_p1_nonneg` fixes it.",
        "",
    ]

    md += [
        "## 4. Frozen raw-ADU reference catalog manifest",
        "",
        "| movie | role | frames | ROIs | z | min_dist (frames / s) | tol (frames / s) | f0_floor | n_events | catalog_sha256 (12) |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |",
    ]
    for c in catalog_manifest["catalogs"]:
        md.append(
            f"| {c['sample_id']} | {c['role']} | [0,{c['n_frames_end']}) | {c['n_rois']} | {c['z_thresh']:g} | "
            f"{c['min_distance_frames']} / {c['min_distance_s']:.3f} s | {c['tol_frames']} / {c['tol_s']:.3f} s | "
            f"{c['f0_floor']:.4g} | {c['n_events']} | `{c['catalog_sha256'][:12]}` |"
        )

    md += [
        "",
        "## 5. R5 prediction cache re-scoring bridge (`r5_to_r6_rescore.csv`)",
        "",
        "The SAME cached R5 prediction arrays (`r5_pred_cache_20261225/ky4/`) were re-scored under:",
        "1. `r5_stored_b0` + legacy `raw_pix0` physical transform (R5 convention, subtracts the cached `norm_dark_b0`,",
        "   per-pixel clamp) -> legacy reference;",
        "2. `r6_identity_adu` + `raw_roi0` (R6 primary: `scale*mu+offset`, no `dark_b0`, ROI-mean-then-clamp);",
        "3. the same identity-ADU cache under sensitivity modes `signed` and `raw_pix0`.",
        "",
        "**Bridge classes**:",
        "- `r5_stored_vs_r6_identity_same_mu_clean_read_var_0`: 4 movies (`02.01`, `01.00`, `01.01`, `04.00`) whose R5",
        "  cache is not contaminated (`norm_dark_b0` is 0 or small), so re-scoring recovers the R6 domain without re-inference;",
        "- `03.00_6x_contaminated_b0_minus8098_reinfer_required`: `03.00` 6x cache was produced with",
        "  `dark_b0 = -8098.03 ADU` corrupting `dark_offset_norm` and blind `read_var=0`, so R6 must RE-INFER after the",
        "  `dark_b0_mode='border_p1_nonneg'` (R6 locked) fix.",
        "",
    ]
    if rescore_rows:
        md += [
            "### 5.1 6x summary per movie and arm (R5 stored raw_pix0 vs R6 raw_roi0 on the same cached `mu`)",
            "",
            "| movie | f | arm | R5 F1 (stored raw_pix0) | R6 F1 (raw_roi0) | R5 all-ref ADU med | R6 all-ref ADU med | R6 ADU rel med % | R6 ΔF/F rel med % | R6 null F1 p95 | class |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        idx = {(r["movie"], float(r["photon_factor"]), r["arm"], r["r5_mode"], r["r6_mode"]): r for r in rescore_rows}
        for movie in TEST_MOVIES:
            for factor in (6.0, 1.0):
                for arm in R5_RESCORE_ARMS:
                    r5 = idx.get((movie, factor, arm, "r5_stored_b0", "raw_pix0"))
                    r6 = idx.get((movie, factor, arm, "r6_identity_adu", "raw_roi0"))
                    if not r6:
                        continue
                    md.append(
                        f"| {movie} | {factor:g}× | {arm} | "
                        f"{_fmt(r5.get('event_f1') if r5 else None)} | {_fmt(r6.get('event_f1'))} | "
                        f"{_fmt(r5.get('all_ref_peak_adu_signed_med') if r5 else None)} | "
                        f"{_fmt(r6.get('all_ref_peak_adu_signed_med'))} | "
                        f"{_fmt(r6.get('all_ref_peak_adu_rel_signed_med_pct'))} | "
                        f"{_fmt(r6.get('all_ref_peak_dff_rel_signed_med_pct'))} | "
                        f"{_fmt(r6.get('null_f1_p95'))} | {r6.get('bridge_class')} |"
                    )
    md.append("")
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R6 Q1 physical-domain audit (CPU only)")
    ap.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    ap.add_argument("--r5-pred-cache", type=Path, default=DEFAULT_R5_PRED_CACHE)
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--noise-stats", type=Path, default=DEFAULT_NOISE_STATS)
    ap.add_argument("--skip-rescore", action="store_true")
    ap.add_argument("--skip-movie-border", action="store_true")
    ap.add_argument("--rebuild-manifest", action="store_true")
    ap.add_argument("--window-frames", type=int, default=WINDOW_FRAMES)
    ap.add_argument("--rescore-workers", type=int, default=8)
    ap.add_argument("--movie-border-workers", type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    records = {r["sample_id"]: r for r in json.loads(Path(args.records).read_text(encoding="utf-8"))["records"]}
    noise_stats = json.loads(Path(args.noise_stats).read_text(encoding="utf-8")) if Path(args.noise_stats).is_file() else {}

    print("[1/5] synthetic closed-loop ledger ...", flush=True)
    synth_rows = run_synthetic_closed_loop()
    print("[2/5] real slices (03.00 ROI 165, 02.01, 00.08) ...", flush=True)
    real_rows = run_real_slices(records, noise_stats, reports_dir)
    print("[3/5] 11-movie border dark_b0 summary ...", flush=True)
    movie_border_rows: list[dict[str, Any]] = []
    if not args.skip_movie_border:
        movie_border_rows = run_movie_border_dark_b0(
            records, noise_stats, window_frames=int(args.window_frames),
            workers=int(args.movie_border_workers),
        )
    all_ledger = synth_rows + real_rows + movie_border_rows
    # build field list including extra metadata keys
    fields = list(DOMAIN_AUDIT_FIELDS) + ["n_ref_events", "n_events"]
    _write_csv(reports_dir / "domain_audit.csv", fields, all_ledger)
    print(f"  wrote domain_audit.csv ({len(all_ledger)} rows)", flush=True)

    print("[4/5] frozen catalog manifest ...", flush=True)
    manifest_path = reports_dir / "catalog_manifest.json"
    if manifest_path.is_file() and not bool(args.rebuild_manifest):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"  reused existing catalog_manifest.json ({manifest.get('n_catalogs')} catalogs)", flush=True)
    else:
        manifest = build_catalog_manifest(records, reports_dir, movie_window=int(args.window_frames))
        print(f"  wrote catalog_manifest.json ({manifest['n_catalogs']} catalogs, test events={manifest['n_test_events_total']})", flush=True)

    rescore_path = reports_dir / "r5_to_r6_rescore.csv"
    rescore_rows: list[dict[str, Any]] = []
    if not args.skip_rescore and Path(args.r5_pred_cache).is_dir():
        print("[5/5] R5 cache rescore bridge ...", flush=True)
        rescore_rows = run_r5_rescore_bridge(
            records, manifest, Path(args.r5_pred_cache), window_frames=int(args.window_frames),
            workers=int(args.rescore_workers),
        )
        _write_csv(rescore_path, RESCORE_FIELDS, rescore_rows)
        print(f"  wrote r5_to_r6_rescore.csv ({len(rescore_rows)} rows)", flush=True)
    elif rescore_path.is_file():
        print("[5/5] reusing existing r5_to_r6_rescore.csv", flush=True)
        with rescore_path.open("r", newline="", encoding="utf-8") as fh:
            rescore_rows = list(csv.DictReader(fh))
        print(f"  loaded {len(rescore_rows)} existing rescore rows", flush=True)
    else:
        print("[5/5] skipped R5 cache rescore bridge (no existing csv)", flush=True)

    md = _render_q1_audit_md(
        synth_rows=synth_rows, real_rows=real_rows,
        movie_border_rows=movie_border_rows,
        catalog_manifest=manifest, rescore_rows=rescore_rows,
    )
    (reports_dir / "q1_audit.md").write_text(md, encoding="utf-8")
    print(f"Wrote q1_audit.md in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
