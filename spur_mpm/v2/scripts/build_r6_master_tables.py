"""R6 master table & manifest builder (100% CPU, zero manual transcription).

Scans ``reports/v2/r6_20261228/`` (or a caller-supplied ``--reports-dir``) for
every produced R6 artifact and writes:

* ``metrics_per_movie.csv``        — unified-protocol per-movie table built from
  ``eval_*.json`` rows (R6 ``r6_unified`` block: primary ``raw_roi0`` domain,
  ``signed``/``raw_pix0`` sensitivity, full-reference ADU/ΔF/F peak amplitudes,
  onset lag, FROC anchor recall, 31-shift null, silent-ROI FP, unilateral
  crosstalk, F0 floor hit rate, F0 bias, negative fraction).
* ``event_counts.csv``             — exact event count numerators/denominators
  from the same single event table (n_ref, n_pred, tp, fp, fn).
* ``froc.csv``                     — full 19-point fixed-z FROC grid per
  (movie, arm, photon_factor) plus linearly interpolated recall at the fixed
  FP anchors 1.5 / 2.0 / 3.0.
* ``matched_operating_points.csv`` — dev-selected working points (from each
  eval JSON's dev threshold sweep) and their test-side metrics.
* ``manifest.json``                — git SHA, per-file SHA256 of every R6
  artifact, protocol audit, stage status, outputs.
* ``summary.md``                   — completion status first, then per-movie
  deltas, 5-movie equal mean, 4 external movies, 4-lab equal weight,
  3 external labs, worst movie, FROC/operating-point tables.

``--archive-dir`` must be passed EXPLICITLY to fall back to archived
``eval_*.json`` files; no global archive path is ever leaked into an isolated
directory or test.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
DEFAULT_REPORTS_DIR = _REPO_ROOT / "reports" / "v2" / "r6_20261228"

CANONICAL_TEST_MOVIES: tuple[str, ...] = (
    "neurofinder.02.01",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
EXTERNAL_TEST_MOVIES: tuple[str, ...] = (
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
MOVIE_TO_LAB: dict[str, str] = {
    "neurofinder.02.01": "Svoboda",
    "neurofinder.01.00": "Hausser_UCL",
    "neurofinder.01.01": "Hausser_UCL",
    "neurofinder.03.00": "Losonczy",
    "neurofinder.04.00": "Harvey",
}
ALL_LABS: tuple[str, ...] = ("Svoboda", "Hausser_UCL", "Losonczy", "Harvey")
EXTERNAL_LABS: tuple[str, ...] = ("Hausser_UCL", "Losonczy", "Harvey")

METRICS_FIELDS: list[str] = [
    "movie", "arm", "ckpt", "photon_factor", "ky", "geometry", "spec_tag",
    "dark_b0_mode", "anchor_version", "amp_dtype", "tile_xy", "overlap_xy",
    "primary_mode", "f0_floor", "catalog_sha", "mask_sha",
    # primary raw_roi0 event metrics
    "event_f1", "precision", "recall", "tp", "fp", "fn", "n_ref", "n_pred",
    "fp_per_min_per_cell", "z_thresh_pred",
    # onset lag
    "onset_lag_signed_ms", "onset_lag_abs_ms",
    # matched peak errors
    "matched_peak_adu_signed_med", "matched_peak_adu_signed_iqr",
    "matched_peak_adu_rel_signed_med_pct",
    "matched_peak_dff_signed_med", "matched_peak_dff_signed_iqr",
    # all-reference peak errors (incl. FN)
    "all_ref_peak_adu_signed_med", "all_ref_peak_adu_signed_iqr",
    "all_ref_peak_adu_rel_signed_med_pct", "all_ref_peak_adu_rel_abs_med_pct",
    "all_ref_peak_dff_signed_med", "all_ref_peak_dff_signed_iqr",
    "all_ref_peak_dff_rel_signed_med_pct",
    # physics diagnostics
    "neg_pixel_frac", "neg_trace_frac", "f0_floor_hit_rate", "f0_bias_adu_med",
    # sensitivity modes
    "signed_event_f1", "signed_all_ref_peak_adu_signed_med",
    "raw_pix0_event_f1", "raw_pix0_all_ref_peak_adu_signed_med",
    # FROC interpolated anchors
    "froc_recall_at_fp_1.5", "froc_recall_at_fp_2", "froc_recall_at_fp_3",
    # validation suite
    "null_f1_median", "null_f1_p95", "null_tp_median", "null_tp_p95",
    "silent_roi_fp_per_min_per_cell", "silent_n_rois",
    "unilateral_leakage_rate", "unilateral_leakage_rate_trace_gt2sigma",
    "unilateral_leak_n_ref_events", "coactive_pred_peak_rate",
    # provenance
    "tier", "lab", "source_file", "primary_source",
]

EVENT_COUNT_FIELDS: list[str] = [
    "movie", "arm", "photon_factor", "ky", "geometry", "n_ref", "n_pred",
    "tp", "fp", "fn", "fp_per_min_per_cell", "z_thresh_pred", "dark_b0_mode",
    "anchor_version", "tier", "lab", "catalog_sha", "mask_sha", "source_file",
    "primary_source",
]

FROC_FIELDS: list[str] = [
    "movie", "arm", "photon_factor", "ky", "geometry", "z_thresh",
    "tp", "fp", "fn", "n_ref", "n_pred", "precision", "recall", "event_f1",
    "fp_per_min_per_cell", "dark_b0_mode", "anchor_version", "source_file",
]

OPERATING_POINT_FIELDS: list[str] = [
    "arm", "photon_factor", "ky", "geometry", "dev_selected_z_thresh",
    "dev_fp_per_min_per_cell", "dev_precision", "dev_recall",
    "n_test_movies_with_point",
    "test_mean_precision", "test_mean_recall", "test_mean_event_f1",
    "test_mean_fp_per_min_per_cell", "test_mean_froc_recall_at_dev_z",
    "dark_b0_mode", "anchor_version",
]


def _to_finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _to_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _fmt(val: Any, nd: int = 4, signed: bool = False) -> str:
    if val is None:
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return "true" if bool(val) else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(v):
        return "—"
    if signed:
        return f"{v:+.{nd}f}"
    return f"{v:.{nd}f}"


def _csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return int(bool(val))
    if isinstance(val, (float, np.floating)):
        if not math.isfinite(float(val)):
            return ""
        return f"{float(val):.6g}"
    if isinstance(val, (np.integer,)):
        return int(val)
    return val


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(r.get(k)) for k in fieldnames})
    return path


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(repo_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"git_sha": None, "branch": None, "dirty": None}
    try:
        r = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["git_sha"] = r.stdout.strip()
        r = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["branch"] = r.stdout.strip()
        r = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["dirty"] = bool(r.stdout.strip())
    except Exception:
        pass
    return out


def _describe_artifact(path: Path, category: str, relroot: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    p = Path(path)
    exists = p.is_file()
    try:
        rel = str(p.resolve().relative_to(Path(relroot).resolve()))
    except Exception:
        rel = str(p)
    info: dict[str, Any] = {
        "category": category,
        "relpath": rel,
        "path": str(p),
        "exists": exists,
        "size_bytes": int(p.stat().st_size) if exists else None,
        "sha256": file_sha256(p) if exists else None,
    }
    if extra:
        info.update(extra)
    return info


def tier_of_movie(movie: str) -> str:
    return "same_lab_unseen" if movie == "neurofinder.02.01" else "external_lab"


def lab_of_movie(movie: str) -> str:
    return MOVIE_TO_LAB.get(movie, "unknown")


def _resolve_eval_files(reports_dir: Path, archive_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Return ``[(path, origin)]`` for all eval_*.json files.

    Files in ``reports_dir`` take priority; an archive is consulted ONLY when
    explicitly passed by the caller (no implicit global archive path).
    """
    out: list[tuple[Path, str]] = []
    seen: set[str] = set()
    if reports_dir.is_dir():
        for fp in sorted(reports_dir.glob("eval_*.json")):
            out.append((fp, "reports"))
            seen.add(fp.name)
    if archive_dir is not None and Path(archive_dir).is_dir():
        for fp in sorted(Path(archive_dir).glob("eval_*.json")):
            if fp.name not in seen:
                out.append((fp, "archive"))
                seen.add(fp.name)
    return out


def _extract_r6_unified(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Extract the R6 unified block from an eval row.

    Accepts either ``row["r6_unified"]`` (full evaluator dict) or a flat
    pre-summarized dict, or falls back to the legacy metrics fields (source
    tag ``metrics_fallback``).
    """
    ru = row.get("r6_unified")
    if isinstance(ru, dict) and ru.get("error") is None:
        primary = ru.get("primary") if isinstance(ru.get("primary"), dict) else ru
        if isinstance(primary, dict) and primary.get("event_f1") is not None:
            return {"unified": ru, "primary": primary}, "r6_unified"
    metrics = row.get("metrics") or {}
    diag = row.get("roi_diagnostics") or {}
    t3 = ((row.get("equal_precision_recall") or {}).get("test_at_z3") or {}) if isinstance(row.get("equal_precision_recall"), dict) else {}
    fallback = {
        "event_f1": _to_finite_float(t3.get("f1") if "f1" in t3 else metrics.get("event_f1")),
        "precision": _to_finite_float(t3.get("precision") if "precision" in t3 else metrics.get("event_precision")),
        "recall": _to_finite_float(t3.get("recall") if "recall" in t3 else metrics.get("event_recall")),
        "tp": _to_int(t3.get("tp") if "tp" in t3 else metrics.get("tp")),
        "fp": _to_int(t3.get("fp") if "fp" in t3 else metrics.get("fp")),
        "fn": _to_int(t3.get("fn") if "fn" in t3 else metrics.get("fn")),
        "n_ref": _to_int(t3.get("n_ref_events") if "n_ref_events" in t3 else metrics.get("n_ref_events")),
        "n_pred": _to_int(t3.get("n_pred_events") if "n_pred_events" in t3 else metrics.get("n_pred_events")),
        "fp_per_min_per_cell": _to_finite_float(diag.get("fp_per_min_per_cell") or metrics.get("fp_per_min_per_cell")),
        "onset_lag_signed_ms": _to_finite_float(metrics.get("onset_lag_signed_ms")),
        "onset_lag_abs_ms": _to_finite_float(metrics.get("onset_lag_abs_ms")),
    }
    return {"unified": {}, "primary": fallback}, "metrics_fallback"


def load_eval_jsons(
    reports_dir: Path,
    archive_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, float, str, float, dict[str, Any]]], list[dict[str, Any]]]:
    """Load & deduplicate eval_*.json rows into metrics, counts, froc, dev points, artifacts."""
    reports_dir = Path(reports_dir)
    files = _resolve_eval_files(reports_dir, archive_dir)
    metric_entries: dict[tuple, tuple[tuple, dict[str, Any]]] = {}
    count_entries: dict[tuple, tuple[tuple, dict[str, Any]]] = {}
    froc_entries: dict[tuple, tuple[tuple, dict[str, Any]]] = {}
    dev_points: dict[tuple, tuple[tuple, dict[str, Any]]] = {}
    artifacts: list[dict[str, Any]] = []

    for fp, origin in files:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            artifacts.append(_describe_artifact(fp, "eval_json", reports_dir, extra={"error": str(exc), "status": "error", "origin": origin}))
            continue
        rows = payload.get("rows") or []
        is_prelim = bool(payload.get("is_preliminary", False))
        rank = (0 if is_prelim else 1, float(fp.stat().st_mtime), fp.name)
        n_invalid = len(payload.get("invalid_predictions") or [])
        row_protocols: set[tuple] = set()
        ky_header = payload.get("ky")
        tiles = payload.get("inference_tiles") or {}
        infer_proto = payload.get("inference_protocol") or {}
        for row in rows:
            if not isinstance(row, dict) or row.get("invalid"):
                continue
            movie = str(row.get("sample_id") or "")
            arm = str(row.get("arm") or "")
            if not movie or not arm:
                continue
            factor = float(row.get("photon_reduction", 1.0))
            ky = _to_int(row.get("ky")) or _to_int(ky_header) or 4
            geometry = str(row.get("pattern") or ("static" if "static" in arm else "psis"))
            spec_tag = str(row.get("spec_tag") or f"tyx_{geometry}_ky{ky}")
            cache_key = row.get("cache_key") or {}
            dark_b0_mode = str(row.get("dark_b0_mode") or cache_key.get("dark_b0_mode") or infer_proto.get("dark_b0_mode") or "border_p1")
            anchor_version = str(row.get("anchor_version") or cache_key.get("anchor_version") or "")
            amp_dtype = str(infer_proto.get("amp_dtype") or cache_key.get("amp_dtype") or "")
            tile_xy = tiles.get("tile_xy", cache_key.get("tile_xy"))
            overlap_xy = tiles.get("overlap_xy", cache_key.get("overlap_xy"))
            row_protocols.add((amp_dtype, tile_xy, overlap_xy, dark_b0_mode))

            packed, source = _extract_r6_unified(row)
            uni = packed["unified"]
            prim = packed["primary"]
            modes = uni.get("modes") if isinstance(uni.get("modes"), dict) else {}
            signed_m = modes.get("signed") if isinstance(modes.get("signed"), dict) else {}
            pix0_m = modes.get("raw_pix0") if isinstance(modes.get("raw_pix0"), dict) else {}
            froc_interp = uni.get("froc_interp_recall_at_fp") if isinstance(uni.get("froc_interp_recall_at_fp"), dict) else {}
            null = uni.get("time_shift_null") if isinstance(uni.get("time_shift_null"), dict) else {}
            silent = uni.get("silent_roi_fp") if isinstance(uni.get("silent_roi_fp"), dict) else {}
            crosstalk = uni.get("unilateral_crosstalk") if isinstance(uni.get("unilateral_crosstalk"), dict) else {}

            def _pick(key: str, src: dict[str, Any] = prim, *alts: Any) -> Any:
                if key in src and src.get(key) is not None:
                    return src.get(key)
                for alt in alts:
                    if alt is not None:
                        return alt
                return None

            cat_sha = str(row.get("ref_catalog_sha256") or uni.get("catalog_sha256") or "")
            mask_sha = str(row.get("mask_sha256") or cache_key.get("mask_sha") or "")
            f0_floor = _to_finite_float(row.get("ref_catalog_f0_floor"))
            if f0_floor is None:
                f0_floor = _to_finite_float(uni.get("f0_floor"))
            m_row = {
                "movie": movie, "arm": arm, "ckpt": str(cache_key.get("model_ver") or ""),
                "photon_factor": factor, "ky": ky, "geometry": geometry, "spec_tag": spec_tag,
                "dark_b0_mode": dark_b0_mode, "anchor_version": anchor_version,
                "amp_dtype": amp_dtype, "tile_xy": tile_xy, "overlap_xy": overlap_xy,
                "primary_mode": str(uni.get("primary_mode") or ("raw_roi0" if source == "r6_unified" else "legacy")),
                "f0_floor": f0_floor, "catalog_sha": cat_sha, "mask_sha": mask_sha,
                "event_f1": _to_finite_float(prim.get("event_f1")),
                "precision": _to_finite_float(prim.get("precision")),
                "recall": _to_finite_float(prim.get("recall")),
                "tp": _to_int(prim.get("tp")), "fp": _to_int(prim.get("fp")), "fn": _to_int(prim.get("fn")),
                "n_ref": _to_int(prim.get("n_ref")), "n_pred": _to_int(prim.get("n_pred")),
                "fp_per_min_per_cell": _to_finite_float(prim.get("fp_per_min_per_cell")),
                "z_thresh_pred": _to_finite_float(prim.get("z_thresh_pred")),
                "onset_lag_signed_ms": _to_finite_float(prim.get("onset_lag_signed_ms")),
                "onset_lag_abs_ms": _to_finite_float(prim.get("onset_lag_abs_ms")),
                "matched_peak_adu_signed_med": _to_finite_float(prim.get("matched_peak_adu_signed_err_median")),
                "matched_peak_adu_signed_iqr": _to_finite_float(prim.get("matched_peak_adu_signed_err_iqr")),
                "matched_peak_adu_rel_signed_med_pct": _to_finite_float(prim.get("matched_peak_adu_rel_signed_median_pct")),
                "matched_peak_dff_signed_med": _to_finite_float(prim.get("matched_peak_dff_signed_err_median")),
                "matched_peak_dff_signed_iqr": _to_finite_float(prim.get("matched_peak_dff_signed_err_iqr")),
                "all_ref_peak_adu_signed_med": _to_finite_float(prim.get("all_ref_peak_adu_signed_err_median")),
                "all_ref_peak_adu_signed_iqr": _to_finite_float(prim.get("all_ref_peak_adu_signed_err_iqr")),
                "all_ref_peak_adu_rel_signed_med_pct": _to_finite_float(prim.get("all_ref_peak_adu_rel_signed_median_pct")),
                "all_ref_peak_adu_rel_abs_med_pct": _to_finite_float(prim.get("all_ref_peak_adu_rel_abs_median_pct")),
                "all_ref_peak_dff_signed_med": _to_finite_float(prim.get("all_ref_peak_dff_signed_err_median")),
                "all_ref_peak_dff_signed_iqr": _to_finite_float(prim.get("all_ref_peak_dff_signed_err_iqr")),
                "all_ref_peak_dff_rel_signed_med_pct": _to_finite_float(prim.get("all_ref_peak_dff_rel_signed_median_pct")),
                "neg_pixel_frac": _to_finite_float(prim.get("neg_pixel_frac")),
                "neg_trace_frac": _to_finite_float(prim.get("neg_trace_frac")),
                "f0_floor_hit_rate": _to_finite_float(prim.get("f0_floor_hit_rate")),
                "f0_bias_adu_med": _to_finite_float(prim.get("f0_bias_adu_median")),
                "signed_event_f1": _to_finite_float(signed_m.get("event_f1")),
                "signed_all_ref_peak_adu_signed_med": _to_finite_float(signed_m.get("all_ref_peak_adu_signed_err_median")),
                "raw_pix0_event_f1": _to_finite_float(pix0_m.get("event_f1")),
                "raw_pix0_all_ref_peak_adu_signed_med": _to_finite_float(pix0_m.get("all_ref_peak_adu_signed_err_median")),
                "froc_recall_at_fp_1.5": _to_finite_float(froc_interp.get("1.5")),
                "froc_recall_at_fp_2": _to_finite_float(froc_interp.get("2")),
                "froc_recall_at_fp_3": _to_finite_float(froc_interp.get("3")),
                "null_f1_median": _to_finite_float(null.get("null_f1_median")),
                "null_f1_p95": _to_finite_float(null.get("null_f1_p95")),
                "null_tp_median": _to_finite_float(null.get("null_tp_median")),
                "null_tp_p95": _to_finite_float(null.get("null_tp_p95")),
                "silent_roi_fp_per_min_per_cell": _to_finite_float(silent.get("silent_roi_fp_per_min_per_cell")),
                "silent_n_rois": _to_int(silent.get("n_silent_rois")),
                "unilateral_leakage_rate": _to_finite_float(crosstalk.get("unilateral_leakage_rate")),
                "unilateral_leakage_rate_trace_gt2sigma": _to_finite_float(crosstalk.get("unilateral_leakage_rate_trace_gt2sigma")),
                "unilateral_leak_n_ref_events": _to_int(crosstalk.get("n_ref_events_unilateral")),
                "coactive_pred_peak_rate": _to_finite_float(crosstalk.get("coactive_pred_peak_rate")),
                "tier": str(row.get("tier") or tier_of_movie(movie)),
                "lab": lab_of_movie(movie),
                "source_file": fp.name,
                "primary_source": source,
            }
            dedup_key = (movie, arm, factor, ky, geometry, dark_b0_mode)
            if dedup_key not in metric_entries or rank >= metric_entries[dedup_key][0]:
                metric_entries[dedup_key] = (rank, m_row)
                count_entries[dedup_key] = (rank, {
                    "movie": movie, "arm": arm, "photon_factor": factor, "ky": ky, "geometry": geometry,
                    "n_ref": m_row["n_ref"], "n_pred": m_row["n_pred"], "tp": m_row["tp"], "fp": m_row["fp"],
                    "fn": m_row["fn"], "fp_per_min_per_cell": m_row["fp_per_min_per_cell"],
                    "z_thresh_pred": m_row["z_thresh_pred"], "dark_b0_mode": dark_b0_mode,
                    "anchor_version": anchor_version, "tier": m_row["tier"], "lab": m_row["lab"],
                    "catalog_sha": cat_sha, "mask_sha": mask_sha, "source_file": fp.name,
                    "primary_source": source,
                })
            froc_rows = uni.get("froc") if isinstance(uni.get("froc"), list) else []
            for fr in froc_rows:
                if not isinstance(fr, dict):
                    continue
                zt = _to_finite_float(fr.get("z_thresh"))
                if zt is None:
                    continue
                fkey = (movie, arm, factor, ky, geometry, zt, dark_b0_mode)
                f_row = {
                    "movie": movie, "arm": arm, "photon_factor": factor, "ky": ky, "geometry": geometry,
                    "z_thresh": zt, "tp": _to_int(fr.get("tp")), "fp": _to_int(fr.get("fp")),
                    "fn": _to_int(fr.get("fn")), "n_ref": _to_int(fr.get("n_ref")),
                    "n_pred": _to_int(fr.get("n_pred")), "precision": _to_finite_float(fr.get("precision")),
                    "recall": _to_finite_float(fr.get("recall")), "event_f1": _to_finite_float(fr.get("event_f1")),
                    "fp_per_min_per_cell": _to_finite_float(fr.get("fp_per_min_per_cell")),
                    "dark_b0_mode": dark_b0_mode, "anchor_version": anchor_version, "source_file": fp.name,
                }
                if fkey not in froc_entries or rank >= froc_entries[fkey][0]:
                    froc_entries[fkey] = (rank, f_row)
            # Dev-selected working point carried on the row (dev sweep is ran once per arm/factor in eval)
            epr = row.get("equal_precision_recall") if isinstance(row.get("equal_precision_recall"), dict) else {}
            sel_z = _to_finite_float(epr.get("selected_z_thresh"))
            if sel_z is not None:
                pkey = (arm, factor, ky, geometry, dark_b0_mode)
                d_row = {
                    "arm": arm, "photon_factor": factor, "ky": ky, "geometry": geometry,
                    "dev_selected_z_thresh": sel_z,
                    "dev_fp_per_min_per_cell": _to_finite_float(epr.get("dev_fp_per_min_per_cell")),
                    "dev_precision": _to_finite_float(epr.get("val_precision")),
                    "dev_recall": _to_finite_float(epr.get("val_recall")),
                    "test_mean_precision": _to_finite_float(epr.get("test_mean_precision")),
                    "test_mean_recall": _to_finite_float(epr.get("test_mean_recall")),
                    "test_mean_event_f1": _to_finite_float(epr.get("test_mean_event_f1")),
                    "test_mean_fp_per_min_per_cell": _to_finite_float(epr.get("test_mean_fp_per_min_per_cell")),
                    "dark_b0_mode": dark_b0_mode, "anchor_version": anchor_version,
                    "_test_z_rows": epr.get("test_at_selected_z"),
                }
                if pkey not in dev_points or rank >= dev_points[pkey][0]:
                    dev_points[pkey] = (rank, d_row)

        artifacts.append(_describe_artifact(fp, "eval_json", reports_dir, extra={
            "origin": origin,
            "schema": payload.get("schema"),
            "ky": ky_header,
            "n_rows": len(rows),
            "n_invalid": n_invalid,
            "is_preliminary": is_prelim,
            "max_frames": payload.get("max_frames"),
            "photon_factors": payload.get("photon_factors"),
            "protocol_rows": [
                {"amp_dtype": a, "tile_xy": t, "overlap_xy": o, "dark_b0_mode": d}
                for (a, t, o, d) in sorted(row_protocols, key=lambda x: tuple(str(v) for v in x))
            ],
        }))

    sort_key = lambda r: (str(r["movie"]), float(r["photon_factor"]), str(r["arm"]), int(r["ky"]), str(r["geometry"]))
    metric_rows = sorted((v[1] for v in metric_entries.values()), key=sort_key)
    count_rows = sorted((v[1] for v in count_entries.values()), key=sort_key)
    froc_rows = sorted((v[1] for v in froc_entries.values()), key=lambda r: (str(r["movie"]), float(r["photon_factor"]), str(r["arm"]), float(r["z_thresh"])))
    op_rows = _finalize_operating_points(dev_points, metric_rows, froc_rows) if dev_points else []
    return metric_rows, count_rows, froc_rows, op_rows, artifacts


def _finalize_operating_points(
    dev_points: dict[tuple, tuple[tuple, dict[str, Any]]],
    metric_rows: list[dict[str, Any]],
    froc_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve operating points; if eval did not pre-aggregate test means, derive from FROC rows."""
    out: list[dict[str, Any]] = []
    for _k, (_rank, d) in sorted(dev_points.items()):
        row = {kk: v for kk, v in d.items() if not kk.startswith("_")}
        test_at_sel = d.get("_test_z_rows")
        if isinstance(test_at_sel, dict):
            row["test_mean_precision"] = _to_finite_float(test_at_sel.get("precision"))
            row["test_mean_recall"] = _to_finite_float(test_at_sel.get("recall"))
            row["test_mean_event_f1"] = _to_finite_float(test_at_sel.get("f1"))
            row["test_mean_fp_per_min_per_cell"] = _to_finite_float(test_at_sel.get("fp_per_min_per_cell"))
        # Derive test-side FROC recall at the dev z from per-movie froc rows (if present)
        sel_z = float(row["dev_selected_z_thresh"])
        arm = row["arm"]
        factor = float(row["photon_factor"])
        candidates = [
            fr for fr in froc_rows
            if fr["arm"] == arm and float(fr["photon_factor"]) == factor
            and fr.get("dark_b0_mode") == row.get("dark_b0_mode")
        ]
        recall_at_z: list[float] = []
        for movie in sorted({fr["movie"] for fr in candidates}):
            pts = sorted(
                [(float(fr["fp_per_min_per_cell"]), float(fr["recall"]), float(fr["z_thresh"]))
                 for fr in candidates if fr["movie"] == movie
                 and fr.get("fp_per_min_per_cell") is not None and fr.get("recall") is not None],
                key=lambda p: p[2],
            )
            if not pts:
                continue
            zs = [p[2] for p in pts]
            rs = [p[1] for p in pts]
            # recall is monotone non-increasing in z; linear interpolation in z
            recall_at_z.append(float(np.interp(sel_z, zs, rs)))
        row["n_test_movies_with_point"] = len(recall_at_z)
        row["test_mean_froc_recall_at_dev_z"] = float(np.mean(recall_at_z)) if recall_at_z else _to_finite_float(row.get("test_mean_recall"))
        # derive test means from matching test rows at z_thresh closest to sel_z if not pre-aggregated
        if row.get("test_mean_recall") is None:
            matched = [
                m for m in metric_rows
                if m["arm"] == arm and float(m["photon_factor"]) == factor
                and m.get("dark_b0_mode") == row.get("dark_b0_mode")
                and abs((_to_finite_float(m.get("z_thresh_pred")) or 3.0) - sel_z) < 1e-6
            ]
            if matched:
                row["test_mean_precision"] = float(np.mean([m["precision"] for m in matched if m.get("precision") is not None]))
                row["test_mean_recall"] = float(np.mean([m["recall"] for m in matched if m.get("recall") is not None]))
                row["test_mean_event_f1"] = float(np.mean([m["event_f1"] for m in matched if m.get("event_f1") is not None]))
                row["test_mean_fp_per_min_per_cell"] = float(np.mean([m["fp_per_min_per_cell"] for m in matched if m.get("fp_per_min_per_cell") is not None]))
        out.append(row)
    out.sort(key=lambda r: (float(r["photon_factor"]), str(r["arm"])))
    return out


def compute_group_aggregates(
    rows: list[dict[str, Any]],
    metric: str,
    *,
    arm: str,
    factor: float,
    ky: int | None = None,
) -> dict[str, Any]:
    """5-movie equal mean, 4 external movies, 4 labs equal, 3 external labs, worst movie."""
    sel = [
        r for r in rows
        if r["arm"] == arm and float(r["photon_factor"]) == float(factor)
        and (ky is None or int(r.get("ky", 4)) == int(ky))
        and r.get(metric) is not None
    ]
    by_movie: dict[str, list[float]] = {}
    for r in sel:
        by_movie.setdefault(r["movie"], []).append(float(r[metric]))

    def _mmean(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    def _movie_mean(movie: str) -> float | None:
        vals = by_movie.get(movie)
        return float(np.mean(vals)) if vals else None

    per_movie = {m: _movie_mean(m) for m in by_movie}
    five = [v for v in per_movie.values() if v is not None]
    ext = [_movie_mean(m) for m in EXTERNAL_TEST_MOVIES]
    ext = [v for v in ext if v is not None]
    lab_vals: dict[str, list[float]] = {}
    for m, v in per_movie.items():
        if v is None:
            continue
        if m in EXTERNAL_TEST_MOVIES:  # only test movies have labs; dev excluded
            lab_vals.setdefault(lab_of_movie(m), []).append(v)
    ext_labs = [float(np.mean(lab_vals[l])) for l in EXTERNAL_LABS if lab_vals.get(l)]
    all_labs = [float(np.mean(lab_vals[l])) for l in ALL_LABS if lab_vals.get(l)]
    worst = min(per_movie.items(), key=lambda kv: kv[1]) if per_movie else (None, None)
    return {
        "arm": arm, "photon_factor": float(factor), "metric": metric,
        "n_movies": len(per_movie),
        "per_movie": per_movie,
        "five_movie_equal_mean": _mmean(five),
        "four_external_movies_mean": _mmean(ext),
        "four_lab_equal_mean": _mmean(all_labs) if len(all_labs) == len(ALL_LABS) else None,
        "three_external_labs_mean": _mmean(ext_labs) if len(ext_labs) == len(EXTERNAL_LABS) else None,
        "worst_movie": worst[0],
        "worst_movie_value": worst[1],
    }


def _render_summary_md(
    *,
    reports_dir: Path,
    inputs: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    count_rows: list[dict[str, Any]],
    froc_rows: list[dict[str, Any]],
    op_rows: list[dict[str, Any]],
    stage_status: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> str:
    md: list[str] = [
        "# R6 master tables summary",
        "",
        f"Generated: {_dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec='seconds')} (CPU only).",
        "",
        "## Stage status",
        "",
        "| stage | status | count | artifacts |",
        "| --- | --- | ---: | --- |",
    ]
    for name, st in stage_status.items():
        md.append(f"| `{name}` | {st.get('status')} | {st.get('count', 0)} | {st.get('artifacts', '')} |")
    md += ["", f"**Inputs scanned**: {len(inputs)} artifacts; **metric rows**: {len(metric_rows)}; "
           f"**event count rows**: {len(count_rows)}; **FROC rows**: {len(froc_rows)}; "
           f"**operating points**: {len(op_rows)}.", ""]

    if not metric_rows:
        md += [
            "## Pending",
            "",
            "No `eval_*.json` rows with R6 unified metrics are present yet under the reports directory "
            "(or an explicitly supplied `--archive-dir`). This summary reports the pending state only; "
            "re-run with `--archive-dir <dir>` once Stage 2 evaluation JSONs exist.",
            "",
        ]
    else:
        arms = sorted({r["arm"] for r in metric_rows})
        factors = sorted({float(r["photon_factor"]) for r in metric_rows})
        md += [
            "## Per-movie primary metrics (`raw_roi0`, z=3 frozen catalog)",
            "",
            "| movie | arm | f | F1 | prec | rec | FP/min/cell | all-ref ADU med | ADU rel % | ΔF/F med | onset lag ms | null F1 p95 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in metric_rows:
            md.append(
                f"| {r['movie']} | `{r['arm']}` | {float(r['photon_factor']):g}× | "
                f"{_fmt(r.get('event_f1'))} | {_fmt(r.get('precision'))} | {_fmt(r.get('recall'))} | "
                f"{_fmt(r.get('fp_per_min_per_cell'), 3)} | {_fmt(r.get('all_ref_peak_adu_signed_med'), 2, True)} | "
                f"{_fmt(r.get('all_ref_peak_adu_rel_signed_med_pct'), 2, True)} | "
                f"{_fmt(r.get('all_ref_peak_dff_signed_med'), 4, True)} | "
                f"{_fmt(r.get('onset_lag_signed_ms'), 2, True)} | {_fmt(r.get('null_f1_p95'))} |"
            )
        md += ["", "## Group aggregates (5 movies / 4 external / 4 labs / 3 external labs / worst movie)", ""]
        md += [
            "| arm | f | metric | 5-movie mean | 4-movie mean | 4-lab mean | 3-ext-lab mean | worst movie |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for arm in arms:
            for factor in factors:
                for metric, nd, sgn in (
                    ("event_f1", 4, False),
                    ("all_ref_peak_adu_signed_med", 2, True),
                    ("all_ref_peak_adu_rel_signed_med_pct", 2, True),
                    ("fp_per_min_per_cell", 3, False),
                ):
                    agg = compute_group_aggregates(metric_rows, metric, arm=arm, factor=factor)
                    if agg["n_movies"] == 0:
                        continue
                    md.append(
                        f"| `{arm}` | {factor:g}× | {metric} | "
                        f"{_fmt(agg['five_movie_equal_mean'], nd, sgn)} | "
                        f"{_fmt(agg['four_external_movies_mean'], nd, sgn)} | "
                        f"{_fmt(agg['four_lab_equal_mean'], nd, sgn)} | "
                        f"{_fmt(agg['three_external_labs_mean'], nd, sgn)} | "
                        f"{agg['worst_movie']} ({_fmt(agg['worst_movie_value'], nd, sgn)}) |"
                    )
        if froc_rows:
            md += ["", "## FROC interpolated recall at fixed FP anchors", "",
                   "| movie | arm | f | recall@1.5 | recall@2.0 | recall@3.0 |",
                   "| --- | --- | ---: | ---: | ---: | ---: |"]
            seen: set[tuple] = set()
            for r in metric_rows:
                key = (r["movie"], r["arm"], float(r["photon_factor"]))
                if key in seen:
                    continue
                seen.add(key)
                md.append(
                    f"| {r['movie']} | `{r['arm']}` | {float(r['photon_factor']):g}× | "
                    f"{_fmt(r.get('froc_recall_at_fp_1.5'))} | {_fmt(r.get('froc_recall_at_fp_2'))} | "
                    f"{_fmt(r.get('froc_recall_at_fp_3'))} |"
                )
        if op_rows:
            md += ["", "## Dev-selected matched operating points (reference only)", "",
                   "| arm | f | z_dev | dev FP | test mean recall | test mean F1 | test mean FP |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for r in op_rows:
                md.append(
                    f"| `{r['arm']}` | {float(r['photon_factor']):g}× | {_fmt(r.get('dev_selected_z_thresh'), 2)} | "
                    f"{_fmt(r.get('dev_fp_per_min_per_cell'), 3)} | {_fmt(r.get('test_mean_recall'))} | "
                    f"{_fmt(r.get('test_mean_event_f1'))} | {_fmt(r.get('test_mean_fp_per_min_per_cell'), 3)} |"
                )

    # Extra R6 artifacts present (audit / anchor / budget / rescore)
    md += ["", "## Companion R6 artifacts", "",
           "| artifact | exists | sha256 (12) |", "| --- | --- | --- |"]
    for info in inputs:
        if info["category"] == "eval_json":
            continue
        md.append(f"| `{info['relpath']}` | {'yes' if info['exists'] else 'no'} | "
                  f"{(info['sha256'] or '')[:12] or '—'} |")
    md.append("")
    return "\n".join(md) + "\n"


def build_master_tables(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    *,
    out_dir: Path | None = None,
    repo_root: Path = _REPO_ROOT,
    archive_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan ``reports_dir`` (+ explicit optional archive), write master outputs, return manifest."""
    reports_dir = Path(reports_dir)
    out_dir = Path(out_dir) if out_dir is not None else reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows, count_rows, froc_rows, op_rows, eval_artifacts = load_eval_jsons(reports_dir, archive_dir=archive_dir)

    # Companion R6 artifacts (recorded regardless of existence for provenance)
    companion_specs = [
        ("domain_audit.csv", "q1_domain_audit"),
        ("catalog_manifest.json", "q1_catalog_manifest"),
        ("r5_to_r6_rescore.csv", "q1_r5_to_r6_rescore"),
        ("q1_audit.md", "q1_audit_report"),
        ("anchor_regression.csv", "q2_anchor_regression"),
        ("q2_anchor.md", "q2_anchor_report"),
        ("budget_per_phase.csv", "p_per_phase"),
        ("budget_paired.csv", "p_paired"),
        ("p_budget.md", "p_budget_report"),
        ("three_photon_readiness.md", "a_three_photon_readiness"),
    ]
    companion: list[dict[str, Any]] = []
    for fname, cat in companion_specs:
        fp = reports_dir / fname
        n_rows = None
        if fp.is_file() and fp.suffix == ".csv":
            try:
                with fp.open("r", encoding="utf-8") as fh:
                    n_rows = max(0, sum(1 for _ in fh) - 1)
            except Exception:
                n_rows = None
        companion.append(_describe_artifact(fp, cat, reports_dir, extra={"n_rows": n_rows} if n_rows is not None else None))

    metrics_path = _write_csv(out_dir / "metrics_per_movie.csv", METRICS_FIELDS, metric_rows)
    counts_path = _write_csv(out_dir / "event_counts.csv", EVENT_COUNT_FIELDS, count_rows)
    froc_path = _write_csv(out_dir / "froc.csv", FROC_FIELDS, froc_rows)
    op_path = _write_csv(out_dir / "matched_operating_points.csv", OPERATING_POINT_FIELDS, op_rows)

    # Stage status
    eval_present = bool(eval_artifacts)
    n_eval_rows = sum(int(a.get("n_rows") or 0) for a in eval_artifacts)
    n_invalid = sum(int(a.get("n_invalid") or 0) for a in eval_artifacts)
    movies_present = sorted({str(r["movie"]) for r in metric_rows})
    arms_present = sorted({str(r["arm"]) for r in metric_rows})
    covers_5 = set(CANONICAL_TEST_MOVIES).issubset(set(movies_present))
    stage_status: dict[str, Any] = {
        "R6_unified_eval": {
            "status": ("done" if (eval_present and covers_5 and n_invalid == 0) else ("partial" if eval_present else "pending")),
            "count": len(metric_rows),
            "artifacts": ", ".join(f"`{a['relpath']}`" for a in eval_artifacts) or "`eval_*.json` (pending)",
            "n_eval_files": len(eval_artifacts),
            "n_raw_rows": n_eval_rows,
            "n_invalid_rows": n_invalid,
            "n_movies_present": len(movies_present),
            "n_arms_present": len(arms_present),
            "covers_5_test_movies": bool(covers_5),
        },
    }
    for info in companion:
        stage_status[info["category"]] = {
            "status": "done" if info["exists"] else "pending",
            "count": int(info.get("n_rows") or 0),
            "artifacts": f"`{info['relpath']}`",
            "sha256": info["sha256"],
        }

    git_meta = _git_info(repo_root)
    manifest: dict[str, Any] = {
        "schema": "spur_mpm_v2_r6_master_manifest_v1",
        "generated_at_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_meta,
        "reports_dir": str(reports_dir),
        "out_dir": str(out_dir),
        "archive_dir": None if archive_dir is None else str(archive_dir),
        "lab_mapping": dict(MOVIE_TO_LAB),
        "protocol_audit": {
            "primary_physical_domain": "raw_roi0: F_pix = scale*mu + offset (no dark_b0), unbiased signed ROI mean, ROI-trace non-negative clamp, per-ROI P20 F0, shared frozen f0_floor",
            "sensitivity_domains": ["signed", "raw_pix0"],
            "f0_floor_rule": "max(1e-4, 0.05 * median_ROI(|F0_ref|))",
            "reference_catalog": "frozen raw-ADU float64 catalog (z=3, min_dist=round(0.35*fps), tol=round(0.25*fps))",
            "matching": "1-to-1 optimal (max cardinality, min total |dt|)",
            "froc_z_grid": [round(1.5 + 0.25 * i, 2) for i in range(19)],
            "froc_fp_anchors": [1.5, 2.0, 3.0],
            "time_shift_null": 31,
            "full_reference_peak_window": "[onset-5, onset-1] fallback F0 when empty",
            "dark_b0_modes": ["border_p1 (legacy default)", "border_median_nonneg (R6)"],
            "eval_sources": sorted({str(r.get("primary_source")) for r in metric_rows}),
        },
        "stage_status": stage_status,
        "inputs": eval_artifacts + companion,
        "counts": {
            "n_eval_files": len(eval_artifacts),
            "n_metric_rows": len(metric_rows),
            "n_event_count_rows": len(count_rows),
            "n_froc_rows": len(froc_rows),
            "n_operating_point_rows": len(op_rows),
            "n_movies_present": len(movies_present),
            "n_arms_present": len(arms_present),
            "n_pending_stages": sum(1 for st in stage_status.values() if st["status"] == "pending"),
            "n_done_stages": sum(1 for st in stage_status.values() if st["status"] == "done"),
        },
        "outputs": {},
    }

    summary_md = _render_summary_md(
        reports_dir=reports_dir, inputs=eval_artifacts + companion,
        metric_rows=metric_rows, count_rows=count_rows, froc_rows=froc_rows,
        op_rows=op_rows, stage_status=stage_status, manifest=manifest,
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    manifest_path = out_dir / "manifest.json"
    for name, path in (
        ("metrics_per_movie.csv", metrics_path),
        ("event_counts.csv", counts_path),
        ("froc.csv", froc_path),
        ("matched_operating_points.csv", op_path),
        ("summary.md", summary_path),
    ):
        manifest["outputs"][name] = {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": file_sha256(path),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build R6 master CSV tables, manifest.json and summary.md (CPU only)")
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p.add_argument("--out-dir", type=Path, default=None, help="Output dir (default: --reports-dir)")
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--archive-dir", type=Path, default=None,
                   help="Explicit fallback archive directory for eval_*.json (never auto-selected)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    manifest = build_master_tables(
        args.reports_dir, out_dir=args.out_dir, repo_root=args.repo_root,
        archive_dir=args.archive_dir,
    )
    if not args.quiet:
        c = manifest["counts"]
        print(
            f"R6 master tables: eval_files={c['n_eval_files']} metrics_rows={c['n_metric_rows']} "
            f"event_rows={c['n_event_count_rows']} froc_rows={c['n_froc_rows']} "
            f"op_rows={c['n_operating_point_rows']} pending_stages={c['n_pending_stages']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
