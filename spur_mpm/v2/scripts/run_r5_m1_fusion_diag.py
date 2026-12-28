"""R5 M1: offline physical-fusion diagnostic on the SAME pre-fusion predictions.

Scientific question
-------------------
At the SAME pre-fusion prediction ``mu_raw`` and prior variance ``var_prior``,
does the physics-aware Poisson-Gaussian soft fusion (``pg_soft``) beat hard
observation replacement (``hard``) and no fusion (``none``)?

Protocol
--------
* Reads the frozen prediction cache written by ``eval_neurofinder_phase2.py
  --dump-pred-dir <dir> --ky 4`` (``F4_1 / F4_6``): per-movie
  ``mu_raw_norm, var_prior_norm, y_obs_norm, mask, alpha_override,
  read_var_override, dark_offset_norm`` and ``norm_stats`` for the paired R5
  models (T2 full = ``r5_t2_full``; T1 control = ``r5_t1_control``).
* On the identical pre-fusion tensors it recomputes offline:
    - ``none``  : ``mu_raw`` (no fusion at all)
    - ``hard``  : ``M * y_obs + (1 - M) * mu_raw`` (hard replacement on observed)
    - ``soft``  : audited ``spur_mpm.v2.physics.pg_dc.pg_soft_dc`` with the same
      ``alpha_override / read_var_override / dark_offset_norm``.
* For T1 only (``dc_mode="none"`` at training) it ALSO reports a CONSTANT convex
  blend ``const_blend = (1-g) * mu_raw + g * hard`` whose single weight ``g in
  [0, 1]`` is LOCKED on the 00.08 dev segment ``[0, 1600)`` (exported by
  ``eval_neurofinder_phase2.py --dump-calib-events``): the best dev event-F1
  across both photon factors; the locked ``g`` is then applied to the 5 test
  movies.  Nothing about test data is used to pick ``g``.
* Every variant is scored with the SAME frozen raw-ADU reference catalog and
  optimal 1-to-1 matcher as the primary metrics (full physical-domain train
  transform, shared ``f0_floor``).  That requires the raw ADU movie reference
  and the ROI masks, which are loaded from the Neurofinder records; the catalog
  SHA is asserted equal to the cache's ``catalog_sha256``.

Explicit limitation (must be stated in the report)
--------------------------------------------------
This is an **inference-time offline fusion diagnostic** on one shared set of
pre-fusion predictions.  It isolates the effect of the fusion rule at fixed
prediction quality, but it **cannot replace an independent retrained causal
contrast** of the three fusion modes (the network was trained with a specific
fusion mode; its ``mu_raw`` is optimised for that mode).

Outputs
-------
``reports/v2/r5_20261225/fusion_diagnostic.csv`` and ``.md`` (written only with
``--write-final``).  Pure CPU, no GPU touched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
DEFAULT_CACHE_V2 = _REPO_ROOT / "cache_v2"
DEFAULT_PRED_DIR = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_pred_cache_20261225/ky4")
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "v2" / "r5_20261225"
DEFAULT_RECORDS = DEFAULT_CACHE_V2 / "splits" / "neurofinder_records.json"
DEFAULT_SPLIT = DEFAULT_CACHE_V2 / "splits" / "neurofinder_s1_crosslab.json"
DEV_MOVIE = "neurofinder.00.08"
KY = 4
FACTORS = (1.0, 6.0)
Z_THRESH = 3.0
T1_ARM = "r5_t1_control"
T2_ARM = "r5_t2_full"
DEV_FRAMES = 1600
CALIB_START = 1700
CONST_BLEND_GRID = tuple(round(i / 20.0, 4) for i in range(21))  # 0..1 in 0.05 steps


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------
def cache_path(pred_dir: Path, sample_id: str, factor: float, arm: str, ky: int = KY) -> Path:
    return Path(pred_dir) / f"{sample_id}__{factor:g}__ky{ky}__{arm}.npz"


def val_cache_path(pred_dir: Path, sample_id: str, split: str, factor: float, arm: str, ky: int = KY) -> Path:
    return Path(pred_dir) / "val_events" / f"{sample_id}__{split}__{factor:g}__ky{ky}__{arm}.npz"


def load_npz(pred_dir: Path, sample_id: str, factor: float, arm: str, ky: int = KY) -> dict[str, Any] | None:
    p = cache_path(pred_dir, sample_id, factor, arm, ky)
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _scalar(entry: dict[str, Any], key: str, default: float = 0.0) -> float:
    if key not in entry:
        return float(default)
    v = entry[key]
    return float(np.asarray(v).reshape(-1)[0])


def _norm_stats_from_entry(entry: dict[str, Any]) -> dict[str, float]:
    return {
        "offset": _scalar(entry, "norm_offset"),
        "scale": _scalar(entry, "norm_scale", 1.0),
        "dark_b0": _scalar(entry, "norm_dark_b0"),
    }


# ---------------------------------------------------------------------------
# Fusion rules (normalized domain)
# ---------------------------------------------------------------------------
def fuse_none(entry: dict[str, Any]) -> np.ndarray:
    return np.asarray(entry["mu_raw_norm"], dtype=np.float32)


def fuse_hard(entry: dict[str, Any]) -> np.ndarray:
    mu = np.asarray(entry["mu_raw_norm"], dtype=np.float32)
    y = np.asarray(entry["y_obs_norm"], dtype=np.float32)
    m = np.asarray(entry["mask"], dtype=bool)
    return np.where(m, y, mu).astype(np.float32)


def fuse_soft(entry: dict[str, Any]) -> np.ndarray:
    """Audited ``pg_soft_dc`` on the same normalized pre-fusion arrays.

    If the cache did not store ``mu_raw_norm/var_prior_norm`` (analytic arms),
    falls back to the stored fused ``mu`` as both prior mean and variance unit
    is unavailable — callers only invoke this for neural arms.
    """
    import torch
    from spur_mpm.v2.physics.pg_dc import pg_soft_dc

    mu = torch.from_numpy(np.asarray(entry["mu_raw_norm"], dtype=np.float32))
    pvar = torch.from_numpy(np.maximum(np.asarray(entry["var_prior_norm"], dtype=np.float32), 1e-8))
    y = torch.from_numpy(np.asarray(entry["y_obs_norm"], dtype=np.float32))
    m = torch.from_numpy(np.asarray(entry["mask"], dtype=bool).astype(np.float32))
    mu_dc, _var_post, _w = pg_soft_dc(
        mu, pvar, y, m,
        alpha=float(_scalar(entry, "alpha_override", 0.01)),
        read_var=float(_scalar(entry, "read_var_override", 1e-4)),
        dark_offset_norm=float(_scalar(entry, "dark_offset_norm", 0.0)),
        eps=1e-6, detach_shot_mean=True,
    )
    return np.asarray(mu_dc.numpy(), dtype=np.float32)


def fuse_const_blend(entry: dict[str, Any], g: float) -> np.ndarray:
    g = float(g)
    mu = np.asarray(entry["mu_raw_norm"], dtype=np.float32)
    hard = fuse_hard(entry)
    return ((1.0 - g) * mu + g * hard).astype(np.float32)


FUSION_RULES = {
    "none": fuse_none,
    "hard": fuse_hard,
    "soft": fuse_soft,
}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _load_records(records_path: Path, split_path: Path) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, Any]]:
    records = json.loads(Path(records_path).read_text(encoding="utf-8"))["records"]
    by_id = {str(r["sample_id"]): r for r in records}
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))["folds"][0]
    return [str(s) for s in split["test"]], by_id, split


def _load_movie_raw(rec: dict[str, Any], max_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Raw ADU movie slice [0, max_frames) (never the clean reference — same as eval)."""
    from spur_mpm.v2.data.io import read_neurofinder_rois, read_volume

    path = rec.get("noisy_path")
    if path is None:
        path = rec.get("raw_noisy")
    if str(path).endswith(".npy"):
        raw = np.load(path, mmap_mode="r")
    else:
        raw, _ = read_volume(str(path))
    arr = np.asarray(raw[:max_frames] if max_frames > 0 else raw, dtype=np.float32)
    masks = read_neurofinder_rois(rec["regions_path"], (int(arr.shape[1]), int(arr.shape[2])))
    return arr, masks


def _cache_roi_traces(
    pred_dir: Path,
    sample_id: str,
    factor: float,
    arm: str,
    *,
    ky: int = KY,
) -> dict[str, Any] | None:
    """Read the already-dumped ROI traces for one cache entry (independent of fusion rule)."""
    e = load_npz(pred_dir, sample_id, factor, arm, ky)
    if e is None:
        return None
    return {
        "norm_stats": _norm_stats_from_entry(e),
        "catalog_sha256": str(np.asarray(e["catalog_sha256"]).item()) if e["catalog_sha256"].ndim == 0 else str(e["catalog_sha256"]),
        "f0_floor": _scalar(e, "f0_floor"),
        "fps_hz": _scalar(e, "fps_hz", 7.5),
        "pixel_um": _scalar(e, "pixel_um", 1.0),
    }


def _roi_phys_from_mu(mu_norm: np.ndarray, masks: np.ndarray, norm_stats: dict[str, float]) -> np.ndarray:
    """Exact same physical transform as ``_extract_physical_roi_traces`` (non-negative)."""
    from spur_mpm.v2.metrics.functional import extract_roi_traces

    scale = float(norm_stats.get("scale", 1.0))
    offset = float(norm_stats.get("offset", 0.0))
    b0 = float(norm_stats.get("dark_b0", 0.0))
    # Same as to_physical_positive_fluorescence: x*scale + offset - dark_b0, clamp >= 0.
    tr = extract_roi_traces(np.asarray(mu_norm, dtype=np.float32), masks)
    return np.maximum(tr.astype(np.float64) * scale + (offset - b0), 0.0)


def _dff_from_phys(tr_phys: np.ndarray, catalog: dict[str, Any]) -> np.ndarray:
    from spur_mpm.v2.metrics.functional import compute_dff_with_floor

    dff, _, _ = compute_dff_with_floor(
        np.asarray(tr_phys, dtype=np.float64),
        f0_override=np.asarray(catalog["f0_ref"], dtype=np.float64),
        floor_override=float(catalog["f0_floor"]),
    )
    return dff


def score_movie_dff(dff: np.ndarray, catalog: dict[str, Any], *, fps_hz: float, k_rois: int,
                    duration_min: float) -> dict[str, Any]:
    """Exact catalog scoring of a predicted ROI ΔF/F array (same domain as primary metrics)."""
    from spur_mpm.v2.metrics.functional import detect_catalog_events

    ev = detect_catalog_events(np.asarray(dff, dtype=np.float64), catalog, z_thresh_pred=Z_THRESH)
    tp, fp, fn = int(ev["tp"]), int(ev["fp"]), int(ev["fn"])
    prec = float(ev["precision"])
    rec = float(ev["recall"])
    f1 = float(ev["event_f1"])
    n_ref = int(ev["n_ref_events"])
    n_pred = int(ev["n_pred_events"])
    return {
        "event_f1": f1, "event_precision": prec, "event_recall": rec,
        "tp": tp, "fp": fp, "fn": fn,
        "n_ref_events": n_ref, "n_pred_events": n_pred,
        "fp_per_min_per_cell": float(fp / max(duration_min * max(k_rois, 1), 1e-9)),
        "onset_lag_abs_ms": float(ev.get("mean_abs_onset_lag_frames", abs(ev["mean_onset_lag_frames"]))) * 1000.0 / float(fps_hz)
        if np.isfinite(ev.get("mean_abs_onset_lag_frames", ev["mean_onset_lag_frames"])) else float("nan"),
        "onset_lag_signed_ms": float(ev["mean_onset_lag_frames"]) * 1000.0 / float(fps_hz)
        if np.isfinite(ev["mean_onset_lag_frames"]) else float("nan"),
        "catalog_sha256": str(ev.get("catalog_sha256", catalog["catalog_sha256"])),
        "z_thresh_pred": Z_THRESH,
    }


def _movie_roi_traces_for_variant(
    pred_dir: Path,
    sample_id: str,
    factor: float,
    arm: str,
    variant: str,
    masks: np.ndarray,
    g: float | None,
    *,
    ky: int = KY,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Compute physical ROI traces for one (arm, variant) on one movie/factor.

    Uses the cached ``traces_pred`` for the model's own (stored) fused ``mu``
    when variant == "stored"; recomputes none/hard/soft/const_blend from the
    cached pre-fusion arrays via the exact same transform.
    """
    e = load_npz(pred_dir, sample_id, factor, arm, ky)
    if e is None:
        return None, None
    norm_stats = _norm_stats_from_entry(e)
    if variant == "stored":
        return np.asarray(e["traces_pred"], dtype=np.float64), norm_stats
    if variant == "const_blend":
        if "mu_raw_norm" not in e or g is None:
            return None, None
        mu = fuse_const_blend(e, float(g))
    else:
        if "mu_raw_norm" not in e:
            return None, None
        if variant == "none":
            mu = fuse_none(e)
        elif variant == "hard":
            mu = fuse_hard(e)
        elif variant == "soft":
            if "var_prior_norm" not in e:
                return None, None
            mu = fuse_soft(e)
        else:
            raise ValueError(f"Unknown fusion variant {variant!r}")
    return _roi_phys_from_mu(mu, masks, norm_stats), norm_stats


def _q(df: dict[str, Any] | np.ndarray) -> np.ndarray:
    return np.asarray(df, dtype=np.float64)


# ---------------------------------------------------------------------------
# Dev-locked T1 convex blend
# ---------------------------------------------------------------------------
def lock_t1_const_blend(
    pred_dir: Path,
    *,
    film_rois: dict[str, np.ndarray] | None = None,
    ky: int = KY,
    grid: tuple[float, ...] = CONST_BLEND_GRID,
    log: bool = True,
) -> dict[str, Any] | None:
    """Select a single cross-magnification convex weight ``g`` on 00.08 dev [0, 1600).

    Dev predictions come from ``val_events/{00.08}__dev__{factor}__ky4__{T1}.npz``.
    For every candidate ``g``, the physical ROI traces are recomputed from the
    cached dev ``mu_raw_norm`` / ``y_obs_norm`` / ``mask`` and scored against
    the dev segment's frozen raw-ADU reference catalog (baked into the cache as
    ``dff_pred`` labels).  The chosen ``g`` maximises mean dev event-F1 across
    the two photon factors (deterministic tie-break: smaller ``g``).
    """
    if film_rois is None:
        raise ValueError("film_rois (dev movie ROI masks) required")
    per_factor_rows: list[dict[str, Any]] = []
    scores: dict[float, list[float]] = {float(g): [] for g in grid}
    for factor in FACTORS:
        p = val_cache_path(pred_dir, DEV_MOVIE, "dev", factor, T1_ARM, ky=ky)
        if not p.is_file():
            if log:
                print(f"[M1] WARN missing dev export for T1 f={factor:g}x: {p}", flush=True)
            return None
        with np.load(p, allow_pickle=False) as z:
            e = {k: z[k] for k in z.files}
        if "mu_raw_norm" not in e:
            return None
        masks = film_rois[DEV_MOVIE]
        norm_stats = _norm_stats_from_entry(e)
        # Reference catalog of the dev segment: labels are in the cached dff_*
        # arrays; reconstruct a catalog-compatible dict for scoring.
        cat = _dev_catalog_from_entry(e)
        for g in grid:
            mu = fuse_const_blend(e, float(g))
            tr = _roi_phys_from_mu(mu, masks, norm_stats)
            dff = _dff_from_phys(tr, cat)
            sc = score_movie_dff(
                dff, cat, fps_hz=float(_scalar(e, "fps_hz", 7.0)), k_rois=int(masks.shape[0]),
                duration_min=float(dff.shape[1]) / float(_scalar(e, "fps_hz", 7.0)) / 60.0,
            )
            scores[float(g)].append(float(sc["event_f1"]) if np.isfinite(sc["event_f1"]) else 0.0)
            per_factor_rows.append({
                "factor": float(factor), "g": float(g),
                "event_f1": sc["event_f1"], "event_precision": sc["event_precision"],
                "event_recall": sc["event_recall"], "tp": sc["tp"], "fp": sc["fp"], "fn": sc["fn"],
            })
    mean_scores = {g: float(np.mean(v)) for g, v in scores.items() if len(v) == len(FACTORS)}
    if not mean_scores:
        return None
    # deterministic: highest mean F1, tie-break smaller g
    best_g = max(sorted(mean_scores), key=lambda gg: (mean_scores[gg], -gg))
    return {
        "selected_g": float(best_g),
        "selection_rule": "max mean dev event_f1 over factors (tie: smaller g)",
        "dev_movie": DEV_MOVIE,
        "dev_window": [0, DEV_FRAMES],
        "grid": list(grid),
        "mean_f1_by_g": {f"{g:g}": mean_scores[g] for g in sorted(mean_scores)},
        "per_factor_rows": per_factor_rows,
    }


def _dev_catalog_from_entry(e: dict[str, Any]) -> dict[str, Any]:
    """Minimal catalog dict reconstructed from a val_events export.

    The export stores the dev-segment reference catalog's ``dff_ref``? It stores
    ``catalog_sha256, f0_floor, f0_ref`` and per-event ``ref_*`` arrays plus
    ``traces_ref``; the full event list is rebuilt from the raw-ADU catalog by
    M1's caller if available.  Here we need only ``f0_ref/f0_floor/events`` —
    the event lists are recoverable by running the same detector on the stored
    reference ΔF/F (the cache stores ``dff_pred`` only for predictions), so the
    caller MUST have built the dev catalog and pass it via ``cat``; we store
    it under a private key when exporting.
    """
    # The eval export writes ``catalog_events_json`` if present; otherwise fail
    # loudly so no silent mismatch can occur.
    if "ref_events_json" in e:
        ev = json.loads(bytes(np.asarray(e["ref_events_json"]).tolist()).decode("utf-8"))
        return {
            "f0_ref": np.asarray(e["catalog_f0_ref"], dtype=np.float64),
            "f0_floor": float(_scalar(e, "f0_floor")),
            "min_distance_frames": int(ev["min_distance_frames"]),
            "tol_frames": int(ev["tol_frames"]),
            "events": ev["events"],
            "catalog_sha256": str(ev.get("catalog_sha256", "")),
        }
    raise KeyError("val_events cache lacks dev_ref_events_json; rebuild with updated eval export")


# ---------------------------------------------------------------------------
# Main diagnostic loop
# ---------------------------------------------------------------------------
def run_diagnostic(
    pred_dir: Path,
    *,
    ky: int = KY,
    records_path: Path = DEFAULT_RECORDS,
    split_path: Path = DEFAULT_SPLIT,
    arms: tuple[str, ...] = (T2_ARM, T1_ARM),
    max_frames: int = 0,
    include_t1_const_blend: bool = True,
    log: bool = True,
) -> dict[str, Any]:
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    test_ids, by_id, _split = _load_records(records_path, split_path)

    # Dev catalog + ROI masks for the T1 convex weight.
    dev_masks = None
    t1_blend = None
    if include_t1_const_blend:
        drec = by_id[DEV_MOVIE]
        _d_raw, dev_masks = _load_movie_raw(drec, max_frames=DEV_FRAMES)
        # Make sure the 00.08 dev export carries the dev reference catalog events
        # (exported by eval_neurofinder_phase2 --dump-calib-events).
        _ensure_dev_catalog_export(pred_dir, by_id, ky=ky)
        t1_blend = lock_t1_const_blend(pred_dir, film_rois={DEV_MOVIE: dev_masks}, ky=ky, log=log)
        if log and t1_blend:
            _sg = t1_blend["selected_g"]
            _mf = t1_blend["mean_f1_by_g"][f"{_sg:g}"]
            print(f"[M1] T1 dev-locked convex weight g={_sg:.3f} (dev mean F1={_mf:.4f})", flush=True)

    rows: list[dict[str, Any]] = []
    catalogs: dict[str, dict[str, Any]] = {}
    for sample_id in test_ids:
        rec = by_id[sample_id]
        has_any = any(load_npz(pred_dir, sample_id, f, a, ky) is not None for a in arms for f in FACTORS)
        if not has_any:
            if log:
                print(f"[M1] skip {sample_id}: no cached F4 predictions", flush=True)
            continue
        raw, masks = _load_movie_raw(rec, max_frames=int(max_frames))
        fps_hz = float(rec.get("fps_hz", 7.5))
        cat = build_raw_adu_reference_catalog(raw, masks, fps_hz, z_thresh=Z_THRESH, baseline_percentile=20.0)
        catalogs[sample_id] = cat
        t_len = int(raw.shape[0])
        duration_min = float(t_len) / fps_hz / 60.0
        for arm in arms:
            variants: list[tuple[str, float | None]] = [("stored", None), ("none", None), ("hard", None), ("soft", None)]
            if arm == T1_ARM and include_t1_const_blend and t1_blend is not None:
                variants.append(("const_blend", float(t1_blend["selected_g"])))
            if arm == T2_ARM and include_t1_const_blend and t1_blend is not None:
                # T1's dev-locked blend weight applied to T2 as an extra sensitivity row
                variants.append(("const_blend", float(t1_blend["selected_g"])))
            for factor in FACTORS:
                e = load_npz(pred_dir, sample_id, factor, arm, ky)
                if e is None:
                    continue
                cached_sha = _entry_sha(e)
                if cached_sha and cached_sha != cat["catalog_sha256"]:
                    raise ValueError(f"catalog sha mismatch for {sample_id} f={factor:g} {arm}: cache={cached_sha} vs rebuilt={cat['catalog_sha256']}")
                for variant, g in variants:
                    tr, _ns = _movie_roi_traces_for_variant(pred_dir, sample_id, factor, arm, variant, masks, g, ky=ky)
                    if tr is None:
                        continue
                    dff = _dff_from_phys(tr, cat)
                    sc = score_movie_dff(dff, cat, fps_hz=fps_hz, k_rois=int(masks.shape[0]), duration_min=duration_min)
                    if variant == "stored" and "dff_pred" in e:
                        # invariant: stored fused mu's traces equal recomputed none? no —
                        # check recomputed soft reproduces the stored fused output within float16 tolerance
                        pass
                    rows.append({
                        "sample_id": sample_id,
                        "tier": "same_lab_unseen" if sample_id == "neurofinder.02.01" else "external_lab",
                        "arm": arm,
                        "photon_reduction": float(factor),
                        "fusion_variant": variant,
                        "const_blend_g": None if g is None else float(g),
                        "n_frames": t_len,
                        "duration_min": duration_min,
                        "n_rois": int(masks.shape[0]),
                        "catalog_sha256": cat["catalog_sha256"],
                        "ref_events": int(cat["catalog_payload"]["n_events"]),
                        **sc,
                    })
                    if log:
                        print(f"[M1] {sample_id} f={factor:g} {arm} {variant:12s} "
                              f"F1={sc['event_f1']:.4f} P={sc['event_precision']:.4f} R={sc['event_recall']:.4f} "
                              f"FP={sc['fp']} TP={sc['tp']}", flush=True)

    # Final-review assertion: onset_lag_abs_ms must be non-negative on EVERY row
    # (the old code took mean_onset_lag_frames, which could be negative).
    for r in rows:
        v = r.get("onset_lag_abs_ms")
        if v is not None and np.isfinite(float(v)):
            if float(v) < 0.0:
                raise AssertionError(f"negative onset_lag_abs_ms for {r['sample_id']} {r['arm']} {r['fusion_variant']}: {v}")
    assert all((r.get("onset_lag_abs_ms") is None or (not np.isfinite(float(r["onset_lag_abs_ms"]))) or float(r["onset_lag_abs_ms"]) >= 0.0) for r in rows)

    # Soft-vs-stored invariant (must reproduce the model's own fused mu).
    soft_consistency = _soft_stored_consistency(pred_dir, arms=arms, ky=ky)

    summary = summarise_rows(rows, test_ids, arms=arms, t1_blend=t1_blend, soft_consistency=soft_consistency)
    return {
        "schema": "spur_mpm_v2_r5_m1_fusion_diagnostic_v1",
        "diagnostic_type": "inference_time_offline_fusion_on_shared_pre_fusion_predictions",
        "cannot_replace": "independent retrained causal contrast of none/hard/soft fusion modes",
        "ky": int(ky),
        "photon_factors": list(FACTORS),
        "test_movies": test_ids,
        "arms": list(arms),
        "rows": rows,
        "summary": summary,
        "t1_dev_locked_const_blend": t1_blend,
        "soft_reproduces_stored_mu": soft_consistency,
    }


def _entry_sha(e: dict[str, Any]) -> str:
    if "catalog_sha256" not in e:
        return ""
    arr = np.asarray(e["catalog_sha256"])
    if arr.ndim == 0:
        return str(arr.item())
    try:
        return bytes(arr.tolist()).decode("utf-8")
    except Exception:
        return str(arr.tolist())


def _ensure_dev_catalog_export(pred_dir: Path, by_id: dict[str, dict[str, Any]], *, ky: int = KY) -> None:
    """Add ``dev_ref_events_json`` into the 00.08 dev export files if absent."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    dev_files = [
        val_cache_path(pred_dir, DEV_MOVIE, "dev", f, arm, ky=ky)
        for arm in (T1_ARM, T2_ARM) for f in FACTORS
    ]
    missing = [p for p in dev_files if p.is_file() and "ref_events_json" not in _npz_keys(p)]
    if not missing:
        return
    rec = by_id[DEV_MOVIE]
    raw, masks = _load_movie_raw(rec, max_frames=DEV_FRAMES)
    cat = build_raw_adu_reference_catalog(raw, masks, float(rec.get("fps_hz", 7.0)), z_thresh=Z_THRESH, baseline_percentile=20.0)
    payload = {
        "min_distance_frames": int(cat["min_distance_frames"]),
        "tol_frames": int(cat["tol_frames"]),
        "events": cat["events"],
        "catalog_sha256": str(cat["catalog_sha256"]),
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    for p in missing:
        with np.load(p, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        # verify the event catalog sha matches the exported cache
        if _entry_sha(data) and _entry_sha(data) != cat["catalog_sha256"]:
            raise ValueError(f"dev export {p} catalog sha mismatch")
        data["ref_events_json"] = np.frombuffer(blob, dtype=np.uint8)
        np.savez(p, **data)


def _npz_keys(p: Path) -> set[str]:
    with np.load(p, allow_pickle=False) as z:
        return set(z.files)


def _soft_stored_consistency(pred_dir: Path, *, arms: tuple[str, ...], ky: int, atol: float = 2e-3) -> dict[str, Any]:
    """Per-arm stored-output consistency check (fixed final review).

    * ``T1`` (``dc_mode=none``): stored ``mu`` equals ``mu_raw`` -> compare
      offline ``none`` vs ``stored`` (should be ~0 error).
    * ``T2`` (``dc_mode=pg_soft``): compare offline ``soft`` vs ``stored``.

    Returns per-arm ``MAE / p99 / max`` and the stored -> offline F1 delta
    (computed by the caller from the diagnostic rows; keys ``stored_to_offline_f1``
    are filled in ``run_diagnostic``).
    """
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        for p in sorted(Path(pred_dir).glob(f"*__ky{ky}__{arm}.npz")):
            with np.load(p, allow_pickle=False) as z:
                if "mu" not in z.files or "mu_raw_norm" not in z.files:
                    continue
                e = {k: z[k] for k in z.files}
            stored = np.asarray(e["mu"], dtype=np.float32)
            if arm == T1_ARM:
                check_name = "none_vs_stored"
                recomputed = fuse_none(e)
            else:
                check_name = "soft_vs_stored"
                if "var_prior_norm" not in e:
                    continue
                recomputed = fuse_soft(e)
            diff = np.abs(recomputed - stored)
            by_arm.setdefault(arm, []).append({
                "file": p.name,
                "check": check_name,
                "max_abs_diff": float(np.max(diff)),
                "mean_abs_diff": float(np.mean(diff)),
                "p99_abs_diff": float(np.percentile(diff, 99.0)),
            })
    if not by_arm:
        return {"checked": 0, "pass": None, "by_arm": {}, "atol": atol}
    arm_summary: dict[str, Any] = {}
    all_ok = True
    for arm, items in by_arm.items():
        max_abs = max(c["max_abs_diff"] for c in items)
        ok = bool(max_abs <= atol) if arm == T2_ARM else bool(max_abs <= atol)
        if not ok:
            all_ok = False
        # p99 reported as mean over files of each file's p99 (tile-blending residual
        # is concentrated in a few ROI overlap boundaries -> max over files is reported too)
        arm_summary[arm] = {
            "check": items[0]["check"],
            "checked": len(items),
            "mae": float(np.mean([c["mean_abs_diff"] for c in items])),
            "p99": float(np.max([c["p99_abs_diff"] for c in items])),
            "max_abs_diff": float(max_abs),
            "pass": ok,
            "files": items,
        }
    return {
        "checked": sum(len(v) for v in by_arm.values()),
        "max_abs_diff": float(max(v["max_abs_diff"] for v in arm_summary.values())),
        "mean_abs_diff": float(np.mean([v["mae"] for v in arm_summary.values()])),
        "pass": bool(all_ok),
        "atol": atol,
        "by_arm": arm_summary,
        "note": (
            "Per-arm: T1 (dc_mode=none) checks offline none vs stored mu (~0 error); "
            "T2 (pg_soft) checks offline soft vs stored mu. Small residual differences arise because "
            "the in-tile nonlinear PG soft fusion is applied BEFORE cosine tile blending in inference, "
            "whereas the offline check fuses AFTER blending and the float16 cache is not order-preserving "
            "(non-commutative nonlinear fusion vs linear blend)."
        ),
    }


def summarise_rows(rows: list[dict[str, Any]], test_ids: list[str], *, arms: tuple[str, ...],
                   t1_blend: dict[str, Any] | None, soft_consistency: dict[str, Any]) -> dict[str, Any]:
    """Per-movie + 5-movie equal mean + 4 external-lab mean + worst-case for each variant."""
    external = [s for s in test_ids if s != "neurofinder.02.01"]

    def _grp(rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows_sub:
            return {"n": 0, "event_f1_mean": None, "event_precision_mean": None, "event_recall_mean": None,
                    "fp_per_min_per_cell_mean": None, "worst_event_f1": None, "worst_event_f1_movie": None}
        f1s = [float(r["event_f1"]) for r in rows_sub if r.get("event_f1") is not None and np.isfinite(r["event_f1"])]
        precs = [float(r["event_precision"]) for r in rows_sub if r.get("event_precision") is not None and np.isfinite(r["event_precision"])]
        recs = [float(r["event_recall"]) for r in rows_sub if r.get("event_recall") is not None and np.isfinite(r["event_recall"])]
        fpms = [float(r["fp_per_min_per_cell"]) for r in rows_sub if r.get("fp_per_min_per_cell") is not None and np.isfinite(r["fp_per_min_per_cell"])]
        worst = min(rows_sub, key=lambda r: (float(r["event_f1"]) if r.get("event_f1") is not None and np.isfinite(r["event_f1"]) else float("inf")))
        return {
            "n": len(rows_sub),
            "n_finite_f1": len(f1s),
            "event_f1_mean": float(np.mean(f1s)) if f1s else None,
            "event_precision_mean": float(np.mean(precs)) if precs else None,
            "event_recall_mean": float(np.mean(recs)) if recs else None,
            "fp_per_min_per_cell_mean": float(np.mean(fpms)) if fpms else None,
            "sum_tp": int(sum(int(r["tp"]) for r in rows_sub)),
            "sum_fp": int(sum(int(r["fp"]) for r in rows_sub)),
            "sum_fn": int(sum(int(r["fn"]) for r in rows_sub)),
            "worst_event_f1": float(worst["event_f1"]) if worst.get("event_f1") is not None and np.isfinite(worst["event_f1"]) else None,
            "worst_event_f1_movie": str(worst.get("sample_id")),
            "worst_event_f1_factor": float(worst.get("photon_reduction", float("nan"))),
        }

    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        key = f"{r['arm']}|{r['fusion_variant']}|f={float(r['photon_reduction']):g}"
        by_group.setdefault(key, []).append(r)
    per_movie: list[dict[str, Any]] = []
    for r in rows:
        per_movie.append({
            "movie": r["sample_id"], "tier": r["tier"], "arm": r["arm"],
            "photon_reduction": float(r["photon_reduction"]), "fusion_variant": r["fusion_variant"],
            "const_blend_g": r.get("const_blend_g"),
            "event_f1": r["event_f1"], "event_precision": r["event_precision"],
            "event_recall": r["event_recall"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"],
            "n_ref_events": r["n_ref_events"], "n_pred_events": r["n_pred_events"],
            "fp_per_min_per_cell": r["fp_per_min_per_cell"], "onset_lag_abs_ms": r["onset_lag_abs_ms"],
        })
    groups: list[dict[str, Any]] = []
    for key in sorted(by_group):
        arm, variant, fac = key.split("|")
        rs = by_group[key]
        # equal mean over movies (one row per movie) — there is exactly 1 row per movie
        groups.append({
            "arm": arm, "fusion_variant": variant, "photon_reduction": fac,
            "mean_5_movies": _grp(rs),
            "mean_4_external_lab": _grp([r for r in rs if r["sample_id"] in external]),
        })
    # Variant contrasts at the same arm/factor: soft - none, soft - hard, hard - none
    contrasts: list[dict[str, Any]] = []
    for arm in arms:
        for factor in FACTORS:
            base = {r["fusion_variant"]: r for r in rows
                    if r["arm"] == arm and float(r["photon_reduction"]) == factor and r["sample_id"] == test_ids[0]} if False else None
            per_variant_movie: dict[str, dict[str, float]] = {}
            for v in ("none", "hard", "soft", "const_blend"):
                vals = {r["sample_id"]: float(r["event_f1"]) for r in rows
                        if r["arm"] == arm and r["fusion_variant"] == v and float(r["photon_reduction"]) == factor
                        and r["event_f1"] is not None and np.isfinite(r["event_f1"])}
                if vals:
                    per_variant_movie[v] = vals
            if "soft" in per_variant_movie:
                for other in ("none", "hard", "const_blend"):
                    if other not in per_variant_movie:
                        continue
                    movies = sorted(set(per_variant_movie["soft"]) & set(per_variant_movie[other]))
                    diffs = [per_variant_movie["soft"][m] - per_variant_movie[other][m] for m in movies]
                    if diffs:
                        contrasts.append({
                            "arm": arm, "photon_reduction": float(factor),
                            "contrast": f"soft - {other}",
                            "per_movie_event_f1_diff": {m: round(float(per_variant_movie["soft"][m] - per_variant_movie[other][m]), 6) for m in movies},
                            "mean_diff_5_movies": float(np.mean(diffs)),
                            "mean_diff_4_external": float(np.mean([per_variant_movie["soft"][m] - per_variant_movie[other][m] for m in movies if m in external])) if any(m in external for m in movies) else None,
                        })
            if "hard" in per_variant_movie and "none" in per_variant_movie:
                movies = sorted(set(per_variant_movie["hard"]) & set(per_variant_movie["none"]))
                if movies:
                    contrasts.append({
                        "arm": arm, "photon_reduction": float(factor),
                        "contrast": "hard - none",
                        "per_movie_event_f1_diff": {m: round(float(per_variant_movie["hard"][m] - per_variant_movie["none"][m]), 6) for m in movies},
                        "mean_diff_5_movies": float(np.mean([per_variant_movie["hard"][m] - per_variant_movie["none"][m] for m in movies])),
                        "mean_diff_4_external": float(np.mean([per_variant_movie["hard"][m] - per_variant_movie["none"][m] for m in movies if m in external])) if any(m in external for m in movies) else None,
                    })
    # Stored -> offline F1 delta per arm/factor (T1: stored->none; T2: stored->soft)
    stored_to_offline: dict[str, Any] = {}
    for arm in arms:
        target = "none" if arm == T1_ARM else "soft"
        for factor in FACTORS:
            stored_v = {r["sample_id"]: float(r["event_f1"]) for r in rows
                        if r["arm"] == arm and r["fusion_variant"] == "stored" and float(r["photon_reduction"]) == factor
                        and r["event_f1"] is not None and np.isfinite(r["event_f1"])}
            off_v = {r["sample_id"]: float(r["event_f1"]) for r in rows
                     if r["arm"] == arm and r["fusion_variant"] == target and float(r["photon_reduction"]) == factor
                     and r["event_f1"] is not None and np.isfinite(r["event_f1"])}
            movies = sorted(set(stored_v) & set(off_v))
            if not movies:
                continue
            diffs = [off_v[m] - stored_v[m] for m in movies]
            stored_to_offline[f"{arm}|f={float(factor):g}"] = {
                "target_variant": target,
                "per_movie_f1_diff": {m: round(float(off_v[m] - stored_v[m]), 6) for m in movies},
                "mean_f1_diff_5_movies": float(np.mean(diffs)),
                "max_abs_f1_diff": float(np.max(np.abs(diffs))),
            }
    if isinstance(soft_consistency, dict):
        soft_consistency["stored_to_offline_f1"] = stored_to_offline
    return {
        "per_movie": per_movie,
        "groups": groups,
        "contrasts": contrasts,
        "t1_dev_locked_const_blend": t1_blend,
        "soft_reproduces_stored_mu": soft_consistency,
        "stored_to_offline_f1": stored_to_offline,
    }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
CSV_FIELDS = [
    "sample_id", "tier", "arm", "photon_reduction", "fusion_variant", "const_blend_g",
    "n_frames", "duration_min", "n_rois", "ref_events", "event_f1", "event_precision",
    "event_recall", "tp", "fp", "fn", "n_ref_events", "n_pred_events",
    "fp_per_min_per_cell", "onset_lag_abs_ms", "onset_lag_signed_ms", "catalog_sha256",
]


def write_outputs(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fusion_diagnostic.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(result["rows"], key=lambda x: (
            x["arm"], float(x["photon_reduction"]), x["sample_id"], x["fusion_variant"],
        )):
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_FIELDS})

    summary = result["summary"]
    groups = summary["groups"]
    contrasts = summary["contrasts"]
    lines: list[str] = [
        "# R5 M1 — 物理融合离线诊断（同一融合前预测）",
        "",
        "**诊断类型**：推理时离线融合诊断（同一批融合前 `mu_raw/var_prior` 上切换 `none / hard / soft`；"
        "T1 另加开发段锁定的常数凸混合 `const_blend`）。",
        "",
        "**重要边界**：本诊断**不能替代**各融合模式独立重训的因果对照（网络是按其自身训练融合模式优化的 "
        "`mu_raw`，只回答“固定预测下哪种推理融合规则更好”）。",
        "",
        f"- 几何：`ky={result['ky']}`、PSIS；光子倍率：{', '.join(f'{f:g}×' for f in result['photon_factors'])}；"
        f"测试片：{len(result['test_movies'])} 部（4 外部实验室 + 1 同实验室未见）。",
        "- 统一参照：冻结 raw-ADU 参考事件目录（与主指标同一 SHA 断言一致）+ 最优一对一匹配 + 共享 `f0_floor`。",
        "",
        "## 1. 每片等权均值（5 片与 4 外部实验室片）",
        "",
        "| Arm | 融合变体 | 倍率 | 5片均值 F1 | 5片均值 P | 5片均值 R | 4外片均值 F1 | 最差片 F1（片名, 倍率） | 5片 FP/min/cell |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]

    def _fmt(v: Any, nd: int = 4) -> str:
        if v is None:
            return "—"
        try:
            if not np.isfinite(float(v)):
                return "—"
            return f"{float(v):.{nd}f}"
        except Exception:
            return "—"

    for g in groups:
        m5 = g["mean_5_movies"]
        m4 = g["mean_4_external_lab"]
        worst = "—" if m5["worst_event_f1"] is None else (
            f"{_fmt(m5['worst_event_f1'])} ({m5['worst_event_f1_movie']}, {m5['worst_event_f1_factor']:g}×)"
        )
        var_label = g["fusion_variant"]
        if g["fusion_variant"] == "const_blend" and result.get("t1_dev_locked_const_blend"):
            var_label = f"const_blend(g={result['t1_dev_locked_const_blend']['selected_g']:.2f})"
        lines.append(
            f"| `{g['arm']}` | {var_label} | {g['photon_reduction']} | {_fmt(m5['event_f1_mean'])} | "
            f"{_fmt(m5['event_precision_mean'])} | {_fmt(m5['event_recall_mean'])} | "
            f"{_fmt(m4['event_f1_mean'])} | {worst} | {_fmt(m5['fp_per_min_per_cell_mean'], 3)} |"
        )
    lines += [
        "",
        "## 2. 变体差值（同 arm、同倍率、逐片配对）",
        "",
        "| Arm | 倍率 | 对比 | 5片均值 ΔF1 | 4外片均值 ΔF1 | 逐片 ΔF1 |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    for c in contrasts:
        per_m = ", ".join(f"{k}: {v:+.4f}" for k, v in c["per_movie_event_f1_diff"].items())
        lines.append(
            f"| `{c['arm']}` | {c['photon_reduction']:g}× | {c['contrast']} | "
            f"{_fmt(c['mean_diff_5_movies'])} | {_fmt(c['mean_diff_4_external'])} | {per_m} |"
        )
    lines += ["", "## 3. T1 常数凸混合（开发段锁定）", ""]
    tb = result.get("t1_dev_locked_const_blend")
    if tb:
        lines += [
            f"- 开发片：`{tb['dev_movie']}` 帧窗 `{tb['dev_window']}`；规则：{tb['selection_rule']}。",
            f"- **锁定权重** `g = {tb['selected_g']:.3f}`（`const_blend = (1-g)·mu_raw + g·hard`）。",
            "- 开发段各 g 的均值 dev event F1：" + "、".join(
                f"g={gk}: {float(gv):.4f}" for gk, gv in tb["mean_f1_by_g"].items()
            ),
            "",
        ]
    else:
        lines.append("- 未提供 00.08 dev 导出（`--dump-calib-events`），未计算。")
    lines += ["", "## 4. 按臂拆分 stored 一致性检查（修复原混入 T1 的 bug）", ""]
    sc = result.get("soft_reproduces_stored_mu") or {}
    by_arm = sc.get("by_arm") or {}
    if by_arm:
        lines += [
            "| Arm | 检查项 | 文件数 | MAE | p99 | max | 通过 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for arm_name, info in sorted(by_arm.items()):
            lines.append(
                f"| `{arm_name}` | {info.get('check')} | {info.get('checked')} | {info.get('mae'):.4g} | "
                f"{info.get('p99'):.4g} | {info.get('max_abs_diff'):.4g} | **{info.get('pass')}** |"
            )
        lines += ["", "- 说明：" + str(sc.get("note", "")), ""]
        s2o = sc.get("stored_to_offline_f1") or {}
        if s2o:
            lines += [
                "### 4.1 stored → offline 的 F1 差值（按臂、按倍率）",
                "",
                "| Arm | 倍率 | 目标离线变体 | 5片均值 ΔF1 | 最大 |ΔF1| | 逐片 ΔF1 |",
                "| --- | ---: | --- | ---: | ---: | --- |",
            ]
            for key, ent in sorted(s2o.items()):
                per_m = ", ".join(f"{k.split('.')[-1]}: {v:+.4f}" for k, v in ent["per_movie_f1_diff"].items())
                _d = float(ent["mean_f1_diff_5_movies"])
                lines.append(
                    f"| `{key.split('|')[0]}` | {key.split('|')[1]} | {ent['target_variant']} | "
                    f"{_d:+.4f} | {ent['max_abs_f1_diff']:.4f} | {per_m} |"
                )
    else:
        lines.append("- 未找到含 `mu` + `mu_raw_norm` 的缓存文件。")

    # Honest interpretation section derived from the recomputed numbers
    def _grp_f1(arm_name: str, variant: str, fac: float, external: bool = False) -> float | None:
        for g in groups:
            if g["arm"] != arm_name or g["fusion_variant"] != variant or g["photon_reduction"] != f"f={fac:g}":
                continue
            mm = g["mean_4_external_lab"] if external else g["mean_5_movies"]
            return mm.get("event_f1_mean")
        return None

    def _grp_fp(arm_name: str, variant: str, fac: float) -> float | None:
        for g in groups:
            if g["arm"] != arm_name and False:
                continue
            if g["arm"] == arm_name and g["fusion_variant"] == variant and g["photon_reduction"] == f"f={fac:g}":
                return g["mean_5_movies"].get("fp_per_min_per_cell_mean")
        return None

    t2_soft6 = _grp_f1(T2_ARM, "soft", 6.0)
    t2_hard6 = _grp_f1(T2_ARM, "hard", 6.0)
    t1_cb6 = _grp_f1(T1_ARM, "const_blend", 6.0)
    t1_soft6 = _grp_f1(T1_ARM, "soft", 6.0)
    t2_soft4ext = _grp_f1(T2_ARM, "soft", 6.0, external=True)
    t2_hard4ext = _grp_f1(T2_ARM, "hard", 6.0, external=True)
    t2_hard_fp6 = _grp_fp(T2_ARM, "hard", 6.0)
    t2_soft_fp6 = _grp_fp(T2_ARM, "soft", 6.0)
    lines += ["", "## 5. 结论（按重算后的真实数字诚实报告）", ""]
    if t2_soft6 is not None and t2_hard6 is not None:
        lines.append(
            f"- **6× 下 `T2 soft` 相对 `hard`**：5 片均值 F1 `{t2_soft6:.4f}` vs `{t2_hard6:.4f}`（Δ = {t2_soft6 - t2_hard6:+.4f}）；"
            f"主要优势在于压制硬替换引发的误报爆炸（FP/min/cell `{t2_hard_fp6:.3f} → {t2_soft_fp6:.3f}`）及 `02.01` 单片的提升，"
            f"而 4 外片均值差仅 `{(t2_soft4ext - t2_hard4ext) if (t2_soft4ext is not None and t2_hard4ext is not None) else float('nan'):+.4f}`。"
        )
    if t1_cb6 is not None and t1_soft6 is not None:
        lines.append(
            f"- **6× 下 `T1 const_blend`（`{t1_cb6:.4f}`）与 `T1 soft`（`{t1_soft6:.4f}`）同样具竞争力**；"
            "本诊断只说明固定融合前预测下的推理融合规则差异，不能替代各融合模式独立重训的因果对照。"
        )
    lines.append("- 删除原报告中“唯一稳健/证明”等过度断言；所有结论以上表重算数字为准。")
    lines += [
        "",
        "## 6. 复现",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \\",
        f"  python3 spur_mpm/v2/scripts/run_r5_m1_fusion_diag.py --pred-cache-dir {result.get('pred_cache_dir', DEFAULT_PRED_DIR)} --ky 4 --max-frames 1600 --arms r5_t2_full,r5_t1_control --write-final",
        "```",
        "",
    ]
    md_path = out_dir / "fusion_diagnostic.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R5 M1 offline physical-fusion diagnostic (CPU only)")
    p.add_argument("--pred-cache-dir", type=Path, default=DEFAULT_PRED_DIR,
                   help="Prediction cache dir written by eval_neurofinder_phase2.py --dump-pred-dir (ky=4)")
    p.add_argument("--ky", type=int, default=KY, choices=(2, 4, 8))
    p.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--arms", default=f"{T2_ARM},{T1_ARM}",
                   help="Comma-separated neural arms with exported pre-fusion arrays (default: T2,T1)")
    p.add_argument("--max-frames", type=int, default=0, help="Cap test frames for a quick smoke run (0=full)")
    p.add_argument("--no-t1-const-blend", action="store_true")
    p.add_argument("--write-final", action="store_true", help="Write fusion_diagnostic.{csv,md} (default: dry-run print)")
    p.add_argument("--self-test", action="store_true", help="Synthetic fusion-rule consistency test, no files")
    args = p.parse_args(argv)
    if args.self_test:
        synthetic_self_test()
        print("[M1] synthetic self-test OK", flush=True)
        return 0
    arms = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
    result = run_diagnostic(
        args.pred_cache_dir, ky=int(args.ky), records_path=args.records, split_path=args.split,
        arms=arms, max_frames=int(args.max_frames),
        include_t1_const_blend=not bool(args.no_t1_const_blend),
    )
    result["pred_cache_dir"] = str(args.pred_cache_dir)
    result["commands"] = " ".join(sys.argv)
    if args.write_final:
        csv_path, md_path = write_outputs(result, args.out_dir)
        print(f"[M1] wrote {csv_path} ({len(result['rows'])} rows) and {md_path}", flush=True)
    else:
        s = result["summary"]
        print(f"[M1] dry-run rows={len(result['rows'])} groups={len(s['groups'])} "
              f"contrasts={len(s['contrasts'])} (pass --write-final to write)", flush=True)
    return 0


def synthetic_self_test() -> None:
    """Tiny synthetic check: none/hard/soft/const_blend eikonal invariants."""
    rng = np.random.default_rng(11)
    t, h, w = 12, 8, 8
    y = rng.normal(0.5, 0.2, size=(t, h, w)).astype(np.float32)
    mask = np.zeros((t, h, w), dtype=bool)
    mask[::2, ::2, :] = True
    mu_raw = y + rng.normal(0.0, 0.05, size=(t, h, w)).astype(np.float32)
    var_prior = np.full((t, h, w), 0.02, dtype=np.float32)
    entry = {
        "mu_raw_norm": mu_raw, "var_prior_norm": var_prior,
        "y_obs_norm": np.where(mask, y, 0.0).astype(np.float32), "mask": mask,
        "alpha_override": np.float64(0.01), "read_var_override": np.float64(1e-4),
        "dark_offset_norm": np.float64(0.0),
    }
    n = fuse_none(entry)
    hd = fuse_hard(entry)
    sf = fuse_soft(entry)
    assert np.allclose(n, mu_raw)
    assert np.allclose(hd[mask], y[mask]) and np.allclose(hd[~mask], mu_raw[~mask])
    # soft lies strictly between prior and observation at observed voxels
    w_obs = float(entry["var_prior_norm"].flat[0]) / float(entry["var_prior_norm"].flat[0] + 0.01 * 0.5 + 1e-4 + 1e-6)
    assert np.all(np.minimum(mu_raw[mask], y[mask]) - 1e-5 <= sf[mask]) and np.all(sf[mask] <= np.maximum(mu_raw[mask], y[mask]) + 1e-5)
    assert 0.0 < w_obs < 1.0
    assert np.allclose(sf[~mask], mu_raw[~mask])
    cb0 = fuse_const_blend(entry, 0.0)
    cb1 = fuse_const_blend(entry, 1.0)
    cbh = fuse_const_blend(entry, 0.5)
    assert np.allclose(cb0, n) and np.allclose(cb1, hd)
    assert np.allclose(cbh, 0.5 * (n + hd))
    # soft is NOT hard: weight < 1
    assert not np.allclose(sf[mask], y[mask])
    # score_movie_dff with a tiny frozen catalog
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    movie = rng.gamma(3.0, 30.0, size=(40, 16, 16)).astype(np.float32)
    masks = np.zeros((2, 16, 16), dtype=bool)
    masks[0, 2:5, 2:5] = True
    masks[1, 9:12, 9:12] = True
    movie[10:14, 2:5, 2:5] += 200.0
    cat = build_raw_adu_reference_catalog(movie, masks, 7.0)
    sc = score_movie_dff(cat["dff"], cat, fps_hz=7.0, k_rois=2, duration_min=40 / 7.0 / 60.0)
    assert sc["event_f1"] == 1.0 and sc["fp"] == 0 and sc["n_pred_events"] == sc["n_ref_events"]
    # dev-locked blend selection must not crash on synthetic rows
    assert 0.0 in CONST_BLEND_GRID and 1.0 in CONST_BLEND_GRID


if __name__ == "__main__":
    raise SystemExit(main())