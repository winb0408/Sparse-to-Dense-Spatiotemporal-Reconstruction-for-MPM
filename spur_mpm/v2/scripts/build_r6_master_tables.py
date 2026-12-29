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
* ``matched_operating_points.csv`` — F4 primary `raw_roi0` 19-point dev FP-burden
  matched working points (`00.08 dev`, 460 ROIs, target = T0 `z=3`) plus an
  explicitly isolated `legacy_old_domain_extension_ref_only` appendix.
* ``sampling_pairs.csv``           — per-movie PSIS vs Static paired deltas
  strictly within ``border_p1_nonneg``.
* ``manifest.json``                — git SHA, per-file SHA256 of every R6
  artifact, protocol audit, stage status, eval completeness, outputs.
* ``summary.md``                   — completion status first, then per-movie
  deltas, 5-movie equal mean, 4 external movies, 4-lab equal weight,
  3 external labs, worst movie, FROC/operating-point tables, key paired deltas.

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

PRIMARY_DARK_B0_MODE = "border_p1_nonneg"
BRIDGE_DARK_B0_MODE = "border_p1"

# Expected 15 R6 eval JSONs (6 Stage 1/analytic + 9 Stage 2B). Status is derived
# from actual file presence + real row count, never hardcoded as "done".
EXPECTED_EVAL_FILES: tuple[str, ...] = (
    "eval_r6_analytic_ky2.json",
    "eval_r6_analytic_ky8.json",
    "eval_r6_t0_analytic_ky4.json",
    "eval_r6_t0_bridge_p1_6x_ky4.json",
    "eval_r6_t1r_ky4.json",
    "eval_r6_t2r_ky4.json",
    "eval_r6_t2r_last_ky4.json",
    "eval_r6_t2r_ky8.json",
    "eval_r6_t1r_last_ky4.json",
    "eval_r6_t2r_static_ky4.json",
    "eval_r6_t2r_ky2.json",
    "eval_r6_t1r_ky2.json",
    "eval_r6_t1r_ky8.json",
    "eval_r6_t0_ky2.json",
    "eval_r6_t0_ky8.json",
)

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

SAMPLING_PAIR_FIELDS: list[str] = [
    "pair", "movie", "photon_factor", "ky", "dark_b0_mode",
    "psis_arm", "static_arm",
    "psis_event_f1", "static_event_f1", "event_f1_diff",
    "psis_fp_per_min_per_cell", "static_fp_per_min_per_cell", "fp_diff",
]

OPERATING_POINT_FIELDS: list[str] = [
    "table_section", "arm", "photon_factor", "ky", "geometry",
    "dev_selected_z_thresh", "dev_fp_per_min_per_cell", "dev_precision", "dev_recall",
    "dev_target_fp_per_min_per_cell", "dev_support_status", "dev_matched_ok",
    "dev_domain", "legacy_prec_ge_050_met",
    "n_test_movies_with_point",
    "test_mean_precision", "test_mean_recall", "test_mean_event_f1",
    "test_mean_fp_per_min_per_cell", "test_mean_froc_recall_at_dev_z",
    "dark_b0_mode", "anchor_version",
]

# F4 primary operating-point protocol (EXECUTION.md line 40 / matrix.csv F4).
PRIMARY_OP_SECTION = "primary_raw_roi0_dev_fp_matched"
LEGACY_OP_SECTION = "legacy_old_domain_extension_ref_only"
DEV_OP_DOMAIN = "raw_roi0_00.08_dev_460rois_19pt_froc"
LEGACY_OP_DOMAIN = "legacy_old_domain_40rois_prec050"
DEV_OP_TARGET_Z = 3.0
DEV_OP_Z_GRID: tuple[float, ...] = tuple(round(1.5 + 0.25 * i, 2) for i in range(19))
F4_PRIMARY_ARMS: frozenset[str] = frozenset({
    "r5_t0_corrected", "r6_t1r_control", "r6_t2r_full", "unet3d_l1_psis_ky4",
    "I0_linear_psis", "I0_psis_st", "I0_gauss_psis",
})
DEFAULT_DEV_FROC_CACHE = _REPO_ROOT / "reports" / "v2" / "r6_20261228" / "dev_froc_raw_roi0.json"

# Companion R6 artifact specs: (filename, category). All recorded for provenance
# regardless of existence (done / pending).
COMPANION_SPECS: tuple[tuple[str, str], ...] = (
    ("domain_audit.csv", "q1_domain_audit"),
    ("catalog_manifest.json", "q1_catalog_manifest"),
    ("r5_to_r6_rescore.csv", "q1_r5_to_r6_rescore"),
    ("q1_audit.md", "q1_audit_report"),
    ("anchor_regression.csv", "q2_anchor_regression"),
    ("q2_anchor.md", "q2_anchor_report"),
    ("budget_per_phase.csv", "p_per_phase"),
    ("budget_paired.csv", "p_paired"),
    ("budget_paired_diffs.csv", "p_paired_diffs"),
    ("budget_froc.csv", "p_budget_froc"),
    ("budget_strata.csv", "p_budget_strata"),
    ("budget_meta.json", "p_budget_meta"),
    ("p_budget.md", "p_budget_report"),
    ("three_photon_readiness.md", "a_three_photon_readiness"),
    ("structure.csv", "s_structure"),
    ("fusion.csv", "s_fusion"),
    ("uncertainty.csv", "u_uncertainty"),
    ("downstream_s_m_u.md", "s_m_u_report"),
    ("dev_froc_raw_roi0.json", "dev_froc_raw_roi0"),
    ("timing.json", "stage_timing"),
)

HIGHER_IS_WORSE_METRICS: frozenset[str] = frozenset({
    "fp_per_min_per_cell", "onset_lag_abs_ms", "all_ref_peak_adu_rel_abs_med_pct",
    "neg_pixel_frac", "neg_trace_frac", "f0_floor_hit_rate",
    "silent_roi_fp_per_min_per_cell", "unilateral_leakage_rate",
    "null_f1_p95", "null_tp_p95",
})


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


def interp_froc_recall(froc_rows: list[dict[str, Any]], anchor: float) -> float | None:
    """Linear interpolation of recall at a fixed FP anchor on one FROC curve.

    Points are sorted by ``fp_per_min_per_cell`` ascending (duplicate FP budgets
    keep the maximum recall).  An anchor below the minimum attained FP budget is
    strictly unsupported and returns ``None`` -- the left endpoint is NEVER
    clamped, so an arm cannot fabricate recall at an unattained budget.
    """
    pts: list[tuple[float, float]] = []
    for fr in froc_rows or []:
        if not isinstance(fr, dict):
            continue
        fp = _to_finite_float(fr.get("fp_per_min_per_cell"))
        rc = _to_finite_float(fr.get("recall"))
        if fp is None or rc is None:
            continue
        pts.append((fp, rc))
    if not pts:
        return None
    pts.sort(key=lambda p: (p[0], -p[1]))
    xs: list[float] = []
    ys: list[float] = []
    for x, y in pts:
        if xs and abs(x - xs[-1]) <= 1e-12:
            ys[-1] = max(ys[-1], y)
        else:
            xs.append(x)
            ys.append(y)
    if float(anchor) < float(xs[0]):
        return None
    val = float(np.interp(float(anchor), np.asarray(xs, dtype=np.float64),
                          np.asarray(ys, dtype=np.float64), left=float(ys[0]), right=float(ys[-1])))
    return val if math.isfinite(val) else None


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
    *,
    dev_froc_cache: Path | None = DEFAULT_DEV_FROC_CACHE,
    allow_missing_dev_froc: bool = False,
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
            row_froc = uni.get("froc") if isinstance(uni.get("froc"), list) else []
            froc_anchors = {a: interp_froc_recall(row_froc, float(a)) for a in (1.5, 2.0, 3.0)}
            null = uni.get("time_shift_null") if isinstance(uni.get("time_shift_null"), dict) else {}
            silent = uni.get("silent_roi_fp") if isinstance(uni.get("silent_roi_fp"), dict) else {}
            crosstalk = uni.get("unilateral_crosstalk") if isinstance(uni.get("unilateral_crosstalk"), dict) else {}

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
                "froc_recall_at_fp_1.5": froc_anchors[1.5],
                "froc_recall_at_fp_2": froc_anchors[2.0],
                "froc_recall_at_fp_3": froc_anchors[3.0],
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
            # Legacy 40-ROI precision>=0.50 dev working point, isolated as an
            # extension-arm historical reference (never used for F4 primary points).
            epr = row.get("equal_precision_recall") if isinstance(row.get("equal_precision_recall"), dict) else {}
            sel_z = _to_finite_float(epr.get("selected_z_thresh"))
            if sel_z is not None:
                pkey = (arm, factor, ky, geometry, dark_b0_mode)
                d_row = {
                    "table_section": LEGACY_OP_SECTION,
                    "arm": arm, "photon_factor": factor, "ky": ky, "geometry": geometry,
                    "dev_selected_z_thresh": sel_z,
                    "dev_fp_per_min_per_cell": None,
                    "dev_precision": _to_finite_float(epr.get("val_precision")),
                    "dev_recall": _to_finite_float(epr.get("val_recall")),
                    "dev_target_fp_per_min_per_cell": None,
                    "dev_support_status": "legacy_unmatched_old_domain",
                    "dev_matched_ok": False,
                    "dev_domain": LEGACY_OP_DOMAIN,
                    "legacy_prec_ge_050_met": bool(epr.get("target_precision_reached", False)),
                    "test_mean_precision": _to_finite_float(epr.get("test_mean_precision")),
                    "test_mean_recall": _to_finite_float(epr.get("test_mean_recall")),
                    "test_mean_event_f1": _to_finite_float(epr.get("test_mean_event_f1")),
                    "test_mean_fp_per_min_per_cell": _to_finite_float(epr.get("test_mean_fp_per_min_per_cell")),
                    "dark_b0_mode": dark_b0_mode, "anchor_version": anchor_version,
                    "_test_z_rows": epr.get("test_at_selected_z") or epr.get("test_at_frozen_threshold"),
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

    sort_key = lambda r: (str(r["movie"]), float(r["photon_factor"]), str(r["arm"]), int(r["ky"]), str(r["geometry"]), str(r["dark_b0_mode"]))
    metric_rows = sorted((v[1] for v in metric_entries.values()), key=sort_key)
    count_rows = sorted((v[1] for v in count_entries.values()), key=sort_key)
    froc_rows = sorted((v[1] for v in froc_entries.values()), key=lambda r: (str(r["movie"]), float(r["photon_factor"]), str(r["arm"]), int(r["ky"]), str(r["geometry"]), float(r["z_thresh"]), str(r["dark_b0_mode"])))
    op_rows = _finalize_operating_points(dev_points, metric_rows, froc_rows,
                                         dev_froc_cache=dev_froc_cache,
                                         allow_missing_dev_froc=allow_missing_dev_froc) if dev_points else []
    return metric_rows, count_rows, froc_rows, op_rows, artifacts


def _interp_metric_at_z(
    candidates: list[dict[str, Any]], sel_z: float, metric: str,
) -> float | None:
    """Linearly interpolate one metric at ``sel_z`` on a movie's 19-point FROC."""
    pts = sorted(candidates, key=lambda fr: float(fr["z_thresh"]))
    if not pts:
        return None
    zs = np.asarray([float(fr["z_thresh"]) for fr in pts], dtype=np.float64)
    vals = [_to_finite_float(fr.get(metric)) for fr in pts]
    if not any(v is not None for v in vals):
        return None
    arr = np.asarray([v if v is not None else np.nan for v in vals], dtype=np.float64)
    good = np.isfinite(arr)
    if not good.any():
        return None
    interp_vals = np.interp(zs, zs[good], arr[good])
    v = float(np.interp(sel_z, zs, interp_vals))
    return v if math.isfinite(v) else None


def _five_movie_test_point(
    froc_rows: list[dict[str, Any]], *, arm: str, factor: float, ky: int,
    geometry: str | None, mode: str | None, sel_z: float,
) -> dict[str, Any]:
    """Average the FROC-interpolated test metrics over the 5 canonical movies."""
    candidates = [
        fr for fr in froc_rows
        if fr["arm"] == arm and float(fr["photon_factor"]) == factor
        and int(fr.get("ky", 4)) == ky
        and fr.get("geometry") == geometry
        and fr.get("dark_b0_mode") == mode
        and str(fr.get("movie")) in CANONICAL_TEST_MOVIES
    ]
    per_metric: dict[str, list[float]] = {
        "precision": [], "recall": [], "event_f1": [], "fp_per_min_per_cell": [],
    }
    n_movies = 0
    for movie in CANONICAL_TEST_MOVIES:
        pts = [fr for fr in candidates if str(fr["movie"]) == movie]
        got_any = False
        for metric in per_metric:
            v = _interp_metric_at_z(pts, sel_z, metric)
            if v is not None:
                per_metric[metric].append(v)
                got_any = True
        if got_any:
            n_movies += 1
    if n_movies > 0:
        return {
            "n_test_movies_with_point": n_movies,
            "test_mean_precision": float(np.mean(per_metric["precision"])) if per_metric["precision"] else None,
            "test_mean_recall": float(np.mean(per_metric["recall"])) if per_metric["recall"] else None,
            "test_mean_event_f1": float(np.mean(per_metric["event_f1"])) if per_metric["event_f1"] else None,
            "test_mean_fp_per_min_per_cell": (
                float(np.mean(per_metric["fp_per_min_per_cell"])) if per_metric["fp_per_min_per_cell"] else None
            ),
            "test_mean_froc_recall_at_dev_z": (
                float(np.mean(per_metric["recall"])) if per_metric["recall"] else None
            ),
        }
    return {"n_test_movies_with_point": 0, "test_mean_froc_recall_at_dev_z": None}


EXPECTED_DEV_CATALOG_SHA256 = "18f679cecca81084957616faca1347862dee2b72e8ebe69380f7aef3c1b27282"
EXPECTED_DEV_N_ROIS = 460
EXPECTED_DEV_N_REF = 5151
EXPECTED_DEV_F0_FLOOR = 3.1122948717948717
EXPECTED_DEV_DURATION_MIN = (1600.0 / 7.0) / 60.0
EXPECTED_DEV_GAUSS_SIGMA = 0.8


def validate_dev_froc_payload(payload: Any, *, source: str = "<dev_froc>") -> dict[str, list[dict[str, Any]]]:
    """Strictly validate the 14×19=266-point ``00.08 dev`` ``raw_roi0`` FROC cache."""
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid dev FROC JSON (object required): {source}")
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError(f"dev FROC JSON missing protocol object: {source}")
    cat_sha = protocol.get("catalog_sha256")
    if cat_sha != EXPECTED_DEV_CATALOG_SHA256:
        raise ValueError(
            f"dev FROC catalog_sha256 mismatch in {source}: got {cat_sha!r}, expected {EXPECTED_DEV_CATALOG_SHA256!r}"
        )
    if protocol.get("n_rois") != EXPECTED_DEV_N_ROIS or protocol.get("n_ref_events") != EXPECTED_DEV_N_REF:
        raise ValueError(
            f"dev FROC JSON must declare n_rois={EXPECTED_DEV_N_ROIS} and n_ref_events={EXPECTED_DEV_N_REF}: {source}"
        )
    sigma_sel = (payload.get("provenance") or {}).get("gauss_sigma_selected") or {}
    for fk in ("1x", "6x"):
        sval = sigma_sel.get(fk)
        if sval is None or abs(float(sval) - EXPECTED_DEV_GAUSS_SIGMA) > 1e-12:
            raise ValueError(
                f"I0_gauss_psis {fk} gauss_sigma must equal frozen test sigma {EXPECTED_DEV_GAUSS_SIGMA}: "
                f"got {sval!r} in {source}"
            )
    curves = payload.get("curves")
    if not isinstance(curves, dict) or len(curves) != 14:
        raise ValueError(
            f"dev FROC JSON must contain exactly 14 curves (got {len(curves) if isinstance(curves, dict) else 'non-dict'}): {source}"
        )
    total_pts = 0
    for key, curve in curves.items():
        if not isinstance(curve, list) or len(curve) != 19:
            raise ValueError(f"dev FROC curve {key} must contain 19 points: {source}")
        for pt in curve:
            if not isinstance(pt, dict):
                raise ValueError(f"dev FROC curve {key} has non-object point: {source}")
            tp = int(pt["tp"])
            fp = int(pt["fp"])
            fn = int(pt["fn"])
            n_pred = int(pt["n_pred"])
            n_ref = int(pt["n_ref"])
            if n_ref != EXPECTED_DEV_N_REF:
                raise ValueError(f"{key} z={pt.get('z_thresh')}: n_ref={n_ref} != {EXPECTED_DEV_N_REF} in {source}")
            if tp + fn != n_ref:
                raise ValueError(f"{key} z={pt.get('z_thresh')}: tp+fn={tp+fn} != n_ref={n_ref} in {source}")
            if tp + fp != n_pred:
                raise ValueError(f"{key} z={pt.get('z_thresh')}: tp+fp={tp+fp} != n_pred={n_pred} in {source}")
            exp_p = (tp / n_pred) if n_pred > 0 else 0.0
            exp_r = tp / float(n_ref)
            exp_f1 = (2.0 * exp_p * exp_r / (exp_p + exp_r)) if (exp_p + exp_r) > 0 else 0.0
            exp_fpr = fp / (float(EXPECTED_DEV_N_ROIS) * EXPECTED_DEV_DURATION_MIN)
            if abs(float(pt["precision"]) - exp_p) > 1e-6:
                raise ValueError(f"{key} z={pt.get('z_thresh')}: precision {pt['precision']} != {exp_p} in {source}")
            if abs(float(pt["recall"]) - exp_r) > 1e-6:
                raise ValueError(f"{key} z={pt.get('z_thresh')}: recall {pt['recall']} != {exp_r} in {source}")
            if abs(float(pt["event_f1"]) - exp_f1) > 1e-6:
                raise ValueError(f"{key} z={pt.get('z_thresh')}: event_f1 {pt['event_f1']} != {exp_f1} in {source}")
            if abs(float(pt["fp_per_min_per_cell"]) - exp_fpr) > 1e-6:
                raise ValueError(
                    f"{key} z={pt.get('z_thresh')}: fp_per_min_per_cell {pt['fp_per_min_per_cell']} != {exp_fpr} in {source}"
                )
            total_pts += 1
    if total_pts != 266:
        raise ValueError(f"dev FROC JSON expected 266 points, got {total_pts}: {source}")
    return curves


def load_dev_froc_cache(
    dev_froc_cache: Path | None = DEFAULT_DEV_FROC_CACHE,
    *,
    allow_missing: bool = False,
) -> dict[str, Any] | None:
    """Load and strictly validate the 14×19=266-point ``00.08 dev`` ``raw_roi0`` FROC cache."""
    if dev_froc_cache is None:
        return None
    fp = Path(dev_froc_cache)
    if not fp.is_file():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Required dev FROC cache not found: {fp}")
    try:
        payload = json.loads(fp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid dev FROC JSON: {fp}: {exc}") from exc
    return validate_dev_froc_payload(payload, source=str(fp))


def recompute_i0_gauss_dev_froc(
    dev_froc_path: Path = DEFAULT_DEV_FROC_CACHE,
    *,
    sigma: float = EXPECTED_DEV_GAUSS_SIGMA,
    raw_movie_path: Path = _REPO_ROOT / "cache_v2" / "neurofinder_npy" / "neurofinder.00.08.npy",
    regions_path: Path = Path("/data2/wjb/SPUR_MPM_v2_data/08_func_neurofinder/neurofinder.00.08/regions/regions.json"),
    noise_stats_path: Path = _REPO_ROOT / "cache_v2" / "noise_stats.json",
    sync_ssd2_path: Path | None = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r6_pred_cache_20261228/ky4/dev_froc_raw_roi0.json"),
) -> dict[str, Any]:
    """Recompute ``I0_gauss_psis`` (1x & 6x) on ``00.08 dev`` at frozen ``sigma`` (100% CPU)."""
    from spur_mpm.v2.data.io import read_neurofinder_rois
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog, detect_catalog_events
    from spur_mpm.v2.sampling import SamplingSpecV2, gaussian_smooth_baseline
    from spur_mpm.v2.scripts.eval_neurofinder_phase2 import _degrade_raw, _prepare_obs_only_degraded_inputs

    fp = Path(dev_froc_path)
    doc = json.loads(fp.read_text(encoding="utf-8"))
    noise_stats = json.loads(Path(noise_stats_path).read_text(encoding="utf-8"))
    params = dict(noise_stats["neurofinder.00.08"])
    raw = np.load(raw_movie_path)[:1600].astype(np.float32, copy=False)
    masks = read_neurofinder_rois(regions_path, raw.shape[1:])
    fps_hz = 7.0
    pixel_um = 0.8695652173913044
    cat = build_raw_adu_reference_catalog(raw, masks, fps_hz=fps_hz, z_thresh=3.0)
    if cat["catalog_sha256"] != EXPECTED_DEV_CATALOG_SHA256:
        raise ValueError(f"Unexpected catalog_sha256: {cat['catalog_sha256']}")
    if int(cat["catalog_payload"]["n_events"]) != EXPECTED_DEV_N_REF:
        raise ValueError(f"Unexpected n_events: {cat['catalog_payload']['n_events']}")
    if abs(float(cat["f0_floor"]) - EXPECTED_DEV_F0_FLOOR) > 1e-12:
        raise ValueError(f"Unexpected f0_floor: {cat['f0_floor']}")
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    rec = {"sample_id": "neurofinder.00.08", "noise_params": params}
    t_len = int(raw.shape[0])
    n_rois = int(masks.shape[0])
    duration_min = (float(t_len) / fps_hz) / 60.0
    roi_idx = [np.flatnonzero(masks[k].ravel()) for k in range(n_rois)]
    f0_floor = float(cat["f0_floor"])
    for factor, key in ((1.0, "I0_gauss_psis@1x"), (6.0, "I0_gauss_psis@6x")):
        deg = _degrade_raw(raw, params, factor, seed=20261209)
        prep = _prepare_obs_only_degraded_inputs(
            rec, deg, spec, pixel_um, factor=factor,
            noise_estimation="blind_obs", black_border=16, noise_seed=20261209,
            dist_map_mode="normalized", dark_b0_mode="border_p1_nonneg",
        )
        pred = gaussian_smooth_baseline(prep["i0"], (sigma, sigma, sigma)).astype(np.float32, copy=False)
        scale, offset = float(prep["norm_stats"]["scale"]), float(prep["norm_stats"]["offset"])
        flat_mov = pred.reshape(t_len, -1)
        signed_tr = np.zeros((n_rois, t_len), dtype=np.float64)
        for k, idx in enumerate(roi_idx):
            if idx.size:
                signed_tr[k] = (flat_mov[:, idx].astype(np.float64) * scale + offset).mean(axis=-1)
        raw_roi0_tr = np.maximum(signed_tr, 0.0)
        f0 = np.percentile(raw_roi0_tr, 20.0, axis=-1)
        denom = np.maximum(np.maximum(f0, 0.0), f0_floor)
        dff = (raw_roi0_tr - f0[:, None]) / np.maximum(denom, 1e-12)[:, None]
        curve = []
        for z in DEV_OP_Z_GRID:
            m = detect_catalog_events(dff, cat, z_thresh_pred=float(z))
            tp, fp_c, fn = int(m["tp"]), int(m["fp"]), int(m["fn"])
            n_pred = int(m.get("n_pred", m.get("n_pred_events", tp + fp_c)))
            n_ref = int(m.get("n_ref", m.get("n_ref_events", tp + fn)))
            prec = tp / n_pred if n_pred > 0 else 0.0
            rec_v = tp / n_ref if n_ref > 0 else 0.0
            f1 = (2.0 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
            curve.append({
                "event_f1": f1, "fn": fn, "fp": fp_c,
                "fp_per_min_per_cell": fp_c / (n_rois * duration_min),
                "n_pred": n_pred, "n_ref": n_ref,
                "precision": prec, "recall": rec_v, "tp": tp, "z_thresh": float(z),
            })
        doc["curves"][key] = curve
    doc.setdefault("provenance", {})["gauss_sigma_selected"] = {"1x": float(sigma), "6x": float(sigma)}
    doc["provenance"]["analytic_arms"] = (
        "exact eval_neurofinder_phase2.py _degrade_raw(seed=20261209)+"
        "_prepare_obs_only_degraded_inputs(border_p1_nonneg,blind_obs)+"
        f"interpolate_sparse/I0/gaussian_smooth_baseline(sigma={sigma:g} locked to frozen test "
        "psis_ky4 parameter from eval_r6_t0_analytic_ky4.json for both 1x and 6x); "
        "same raw_roi0 460-ROI 19-point FROC"
    )
    doc["provenance"]["gauss_sigma_note"] = (
        f"Both 1x and 6x locked to frozen test sigma={sigma:g} via shared psis_ky4 cache "
        "from eval_r6_t0_analytic_ky4.json."
    )
    validate_dev_froc_payload(doc, source=str(fp))
    out_text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    fp.write_text(out_text, encoding="utf-8")
    if sync_ssd2_path is not None and Path(sync_ssd2_path).parent.is_dir():
        Path(sync_ssd2_path).write_text(out_text, encoding="utf-8")
    return doc


def _select_dev_fp_matched_z(
    curve: list[dict[str, Any]], target_fp: float,
) -> tuple[float | None, float | None, str, bool]:
    """Pick the z minimizing |dev_fp - target| (tie -> lower dev_fp), classify support."""
    pts = [(float(r["z_thresh"]), _to_finite_float(r.get("fp_per_min_per_cell")))
           for r in (curve or []) if _to_finite_float(r.get("fp_per_min_per_cell")) is not None]
    if not pts:
        return None, None, "unsupported_no_dev_curve", False
    z, fp = min(pts, key=lambda item: (abs(item[1] - target_fp), item[1]))
    fps = [v for _, v in pts]
    if abs(fp - target_fp) <= 1e-9:
        status = "exact_target"
    elif min(fps) > target_fp:
        status = "unreached_above_target"
    elif max(fps) < target_fp:
        status = "unreached_below_target"
    else:
        status = "in_support_matched"
    return z, fp, status, (status in ("exact_target", "in_support_matched"))


def _finalize_operating_points(
    dev_points: dict[tuple, tuple[tuple, dict[str, Any]]],
    metric_rows: list[dict[str, Any]],
    froc_rows: list[dict[str, Any]],
    *,
    dev_froc_cache: Path | None = DEFAULT_DEV_FROC_CACHE,
    allow_missing_dev_froc: bool = False,
) -> list[dict[str, Any]]:
    """Resolve dev-selected working points to 5-movie equal-mean test metrics.

    F4 primary points are selected on the 19-point `raw_roi0` FROC of `00.08 dev`
    (460 ROIs, 5151 reference events, `border_p1_nonneg`) by matching the dev FP
    burden of `r5_t0_corrected` at `z=3` separately for `1x` and `6x`.  Every
    other bucket remains in the explicitly isolated legacy appendix.  The
    test-side metrics are ALWAYS the 5-movie equal mean of FROC interpolation at
    the dev-locked z (never overwritten by a single movie's `test_at_*` block).
    """
    curves = load_dev_froc_cache(dev_froc_cache, allow_missing=allow_missing_dev_froc)
    targets: dict[float, float] = {}
    if curves:
        for fac in (1.0, 6.0):
            t0_curve = curves.get(f"r5_t0_corrected@{fac:g}x")
            if t0_curve:
                z3 = [r for r in t0_curve if abs(float(r["z_thresh"]) - DEV_OP_TARGET_Z) < 1e-9]
                if z3:
                    targets[fac] = float(z3[0]["fp_per_min_per_cell"])

    out: list[dict[str, Any]] = []
    seen_primary: set[tuple[str, float]] = set()
    for _k, (_rank, d) in sorted(dev_points.items()):
        row = {kk: v for kk, v in d.items() if not kk.startswith("_")}
        sel_z = float(row["dev_selected_z_thresh"])
        arm = row["arm"]
        factor = float(row["photon_factor"])
        ky = int(row.get("ky", 4))
        geometry = row.get("geometry")
        mode = row.get("dark_b0_mode")
        curve = (curves or {}).get(f"{arm}@{factor:g}x") if curves else None
        if (curve is not None and targets
                and arm in F4_PRIMARY_ARMS and int(ky) == 4
                and geometry == "psis" and mode == PRIMARY_DARK_B0_MODE
                and factor in targets):
            target_fp = targets[factor]
            dev_z, dev_fp, status, matched_ok = _select_dev_fp_matched_z(curve, target_fp)
            if dev_z is None:
                continue
            sel_z = dev_z
            row = {
                "table_section": PRIMARY_OP_SECTION,
                "arm": arm, "photon_factor": factor, "ky": ky, "geometry": geometry,
                "dev_selected_z_thresh": dev_z,
                "dev_fp_per_min_per_cell": dev_fp,
                "dev_precision": _to_finite_float(
                    next((r.get("precision") for r in curve if abs(float(r["z_thresh"]) - dev_z) < 1e-9), None)
                ),
                "dev_recall": _to_finite_float(
                    next((r.get("recall") for r in curve if abs(float(r["z_thresh"]) - dev_z) < 1e-9), None)
                ),
                "dev_target_fp_per_min_per_cell": target_fp,
                "dev_support_status": status,
                "dev_matched_ok": matched_ok,
                "dev_domain": DEV_OP_DOMAIN,
                "legacy_prec_ge_050_met": None,
                "dark_b0_mode": mode, "anchor_version": row.get("anchor_version", ""),
            }
        else:
            row["table_section"] = LEGACY_OP_SECTION
            row["dev_target_fp_per_min_per_cell"] = None
            row["dev_support_status"] = "legacy_unmatched_old_domain"
            row["dev_matched_ok"] = False
            row["dev_domain"] = LEGACY_OP_DOMAIN
            row.setdefault("legacy_prec_ge_050_met", False)
        row.update(_five_movie_test_point(
            froc_rows, arm=arm, factor=factor, ky=ky,
            geometry=geometry, mode=mode, sel_z=sel_z,
        ))
        out.append(row)
        if row.get("table_section") == PRIMARY_OP_SECTION:
            seen_primary.add((arm, factor))
    # Analytic F4 arms do not carry legacy dev precision>=0.50 selectors in the
    # eval JSONs, but their 19-point raw_roi0 dev FROC IS cached: materialize
    # their dev-FP-matched points directly from that deterministic cache.
    if curves and targets:
        for arm in sorted(F4_PRIMARY_ARMS):
            for factor in sorted(targets):
                if (arm, factor) in seen_primary:
                    continue
                if f"{arm}@{factor:g}x" not in curves:
                    continue
                fake_key = (arm, factor, 4, "psis", PRIMARY_DARK_B0_MODE)
                d = {
                    "table_section": PRIMARY_OP_SECTION, "arm": arm,
                    "photon_factor": factor, "ky": 4, "geometry": "psis",
                    "dark_b0_mode": PRIMARY_DARK_B0_MODE, "anchor_version": "",
                }
                # Reuse the exact same primary-point construction path below.
                target_fp = targets[factor]
                dev_z, dev_fp, status, matched_ok = _select_dev_fp_matched_z(
                    curves[f"{arm}@{factor:g}x"], target_fp)
                if dev_z is None:
                    continue
                row = {
                    "table_section": PRIMARY_OP_SECTION,
                    "arm": arm, "photon_factor": factor, "ky": 4, "geometry": "psis",
                    "dev_selected_z_thresh": dev_z,
                    "dev_fp_per_min_per_cell": dev_fp,
                    "dev_precision": _to_finite_float(next(
                        (r.get("precision") for r in curves[f"{arm}@{factor:g}x"]
                         if abs(float(r["z_thresh"]) - dev_z) < 1e-9), None)),
                    "dev_recall": _to_finite_float(next(
                        (r.get("recall") for r in curves[f"{arm}@{factor:g}x"]
                         if abs(float(r["z_thresh"]) - dev_z) < 1e-9), None)),
                    "dev_target_fp_per_min_per_cell": target_fp,
                    "dev_support_status": status,
                    "dev_matched_ok": matched_ok,
                    "dev_domain": DEV_OP_DOMAIN,
                    "legacy_prec_ge_050_met": None,
                    "dark_b0_mode": PRIMARY_DARK_B0_MODE, "anchor_version": "",
                }
                row.update(_five_movie_test_point(
                    froc_rows, arm=arm, factor=factor, ky=4,
                    geometry="psis", mode=PRIMARY_DARK_B0_MODE, sel_z=dev_z,
                ))
                out.append(row)
    out.sort(key=lambda r: (
        0 if r.get("table_section") == PRIMARY_OP_SECTION else 1,
        float(r["photon_factor"]), str(r["arm"]), int(r.get("ky", 4)),
        str(r.get("geometry")), str(r.get("dark_b0_mode")),
    ))
    return out


def compute_group_aggregates(
    rows: list[dict[str, Any]], metric: str, *, arm: str, factor: float,
    ky: int | None = None, geometry: str | None = None,
    dark_b0_mode: str | None = None,
    higher_is_better: bool | None = None,
) -> dict[str, Any]:
    """Equal-movie/lab aggregates within an explicitly selectable protocol bucket.

    Only ``CANONICAL_TEST_MOVIES`` enter the 5-movie / 4-lab / worst-movie
    statistics; ``EXTERNAL_TEST_MOVIES`` enter the 4-external-movies /
    3-external-labs statistics. Dev movies (e.g. ``00.08``) are always excluded.
    """
    sel = [r for r in rows if r["arm"] == arm and float(r["photon_factor"]) == float(factor)
           and (ky is None or int(r.get("ky", 4)) == int(ky))
           and (geometry is None or r.get("geometry") == geometry)
           and (dark_b0_mode is None or r.get("dark_b0_mode") == dark_b0_mode)
           and r.get(metric) is not None]
    by_movie: dict[str, list[float]] = {}
    for r in sel:
        by_movie.setdefault(r["movie"], []).append(float(r[metric]))
    per_movie = {m: float(np.mean(v)) for m, v in by_movie.items()}
    canonical = {m: per_movie[m] for m in CANONICAL_TEST_MOVIES if m in per_movie}
    external = {m: per_movie[m] for m in EXTERNAL_TEST_MOVIES if m in per_movie}
    lab_vals: dict[str, list[float]] = {}
    ext_lab_vals: dict[str, list[float]] = {}
    for m, v in canonical.items():
        lab_vals.setdefault(lab_of_movie(m), []).append(v)
    for m, v in external.items():
        ext_lab_vals.setdefault(lab_of_movie(m), []).append(v)
    lab_means = [float(np.mean(lab_vals[l])) for l in ALL_LABS if lab_vals.get(l)]
    ext_lab_means = [float(np.mean(ext_lab_vals[l])) for l in EXTERNAL_LABS if ext_lab_vals.get(l)]
    if higher_is_better is None:
        signed = metric.endswith("signed_med") or "signed_med_pct" in metric
        higher_is_better = (metric not in HIGHER_IS_WORSE_METRICS) and not signed
        def worst_key(item: tuple[str, float]) -> float:
            return abs(item[1]) if signed else (item[1] if not higher_is_better else -item[1])
    else:
        def worst_key(item: tuple[str, float]) -> float:
            # max() must select the worst movie: for higher-is-better metrics
            # that is the minimum value; for higher-is-worse it is the maximum.
            return -item[1] if higher_is_better else item[1]
    worst = max(canonical.items(), key=worst_key) if canonical else (None, None)
    return {
        "arm": arm, "photon_factor": float(factor), "metric": metric,
        "ky": ky, "geometry": geometry, "dark_b0_mode": dark_b0_mode,
        "n_movies": len(canonical), "per_movie": canonical,
        "five_movie_equal_mean": float(np.mean(list(canonical.values()))) if canonical else None,
        "four_external_movies_mean": float(np.mean(list(external.values()))) if external else None,
        "four_lab_equal_mean": float(np.mean(lab_means)) if len(lab_means) == len(ALL_LABS) else None,
        "three_external_labs_mean": float(np.mean(ext_lab_means)) if len(ext_lab_means) == len(EXTERNAL_LABS) else None,
        "worst_movie": worst[0], "worst_movie_value": worst[1],
    }


def _bucket_key(r: dict[str, Any]) -> tuple[int, str, str]:
    return (int(r.get("ky", 4)), str(r.get("geometry", "psis")), str(r.get("dark_b0_mode", "")))


def _row_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str, float, int, str, str], dict[str, Any]]:
    return {(r["movie"], r["arm"], float(r["photon_factor"]), int(r.get("ky", 4)),
             str(r.get("geometry", "psis")), str(r.get("dark_b0_mode", ""))): r for r in rows}


def build_sampling_pairs(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct per-movie PSIS vs Static paired deltas (border_p1_nonneg only)."""
    idx = _row_index(metric_rows)
    specs = (
        ("analytic_t0", "I0_linear_psis", "I0_static"),
        ("analytic_psis_st", "I0_psis_st", "I0_static"),
        ("analytic_gauss", "I0_gauss_psis", "I0_gauss_static"),
        ("r6_t2r_full", "r6_t2r_full", "r6_t2r_full_static"),
    )
    out: list[dict[str, Any]] = []
    for pair, psis_arm, static_arm in specs:
        for key, pr in sorted(idx.items()):
            movie, arm, factor, ky, geo, mode = key
            if arm != psis_arm or geo != "psis" or mode != PRIMARY_DARK_B0_MODE:
                continue
            sr = idx.get((movie, static_arm, factor, ky, "static", mode)) or idx.get((movie, static_arm, factor, ky, geo, mode))
            if sr is None:
                continue
            pf1 = _to_finite_float(pr.get("event_f1"))
            sf1 = _to_finite_float(sr.get("event_f1"))
            pfp = _to_finite_float(pr.get("fp_per_min_per_cell"))
            sfp = _to_finite_float(sr.get("fp_per_min_per_cell"))
            out.append({
                "pair": pair, "movie": movie, "photon_factor": factor, "ky": ky,
                "dark_b0_mode": mode, "psis_arm": psis_arm, "static_arm": static_arm,
                "psis_event_f1": pf1, "static_event_f1": sf1,
                "event_f1_diff": (pf1 - sf1) if (pf1 is not None and sf1 is not None) else None,
                "psis_fp_per_min_per_cell": pfp, "static_fp_per_min_per_cell": sfp,
                "fp_diff": (pfp - sfp) if (pfp is not None and sfp is not None) else None,
            })
    return out


def _paired_delta_block(
    metric_rows: list[dict[str, Any]],
    base_arm: str, ref_arm: str, *,
    ky: int | None = None, geometry: str | None = None,
    dark_b0_mode: str = PRIMARY_DARK_B0_MODE, metric: str = "event_f1",
) -> list[tuple[float, float, float, int, int]]:
    """Return [(factor, ky, mean_delta, n_pairs, n_wins)] over canonical movies."""
    idx = _row_index(metric_rows)
    groups: dict[tuple[float, int, str, str], list[tuple[str, float]]] = {}
    for key, br in idx.items():
        movie, arm, factor, rky, geo, mode = key
        if arm != base_arm or mode != dark_b0_mode:
            continue
        if ky is not None and rky != ky:
            continue
        if geometry is not None and geo != geometry:
            continue
        rr = (idx.get((movie, ref_arm, factor, rky, geo, mode))
              or idx.get((movie, ref_arm, factor, rky, "static", mode)))
        if rr is None:
            continue
        bv, rv = _to_finite_float(br.get(metric)), _to_finite_float(rr.get(metric))
        if bv is None or rv is None:
            continue
        groups.setdefault((factor, rky, geo, mode), []).append((movie, bv - rv))
    out: list[tuple[float, float, float, int, int]] = []
    for (factor, rky, _geo, _mode), vals in sorted(groups.items()):
        canonical = [d for m, d in vals if m in CANONICAL_TEST_MOVIES]
        if not canonical:
            continue
        wins = sum(1 for d in canonical if d > 0)
        out.append((factor, rky, float(np.mean(canonical)), len(canonical), wins))
    return out


def _append_paired_section(md: list[str], metric_rows: list[dict[str, Any]]) -> None:
    """Render zero-manual-transcription paired deltas (5-movie equal mean + wins)."""
    pairs = (
        ("`r6_t2r_full − r6_t1r_control`", "r6_t2r_full", "r6_t1r_control", None, "psis"),
        ("`r6_t2r_full − r5_t0_corrected`", "r6_t2r_full", "r5_t0_corrected", None, "psis"),
        ("`r6_t2r_full − I0_psis_st`", "r6_t2r_full", "I0_psis_st", None, "psis"),
        ("`r6_t2r_full − I0_gauss_psis`", "r6_t2r_full", "I0_gauss_psis", None, "psis"),
        ("`r5_t0_corrected − I0_gauss_psis`", "r5_t0_corrected", "I0_gauss_psis", None, "psis"),
        ("`best − last` (T2R)", "r6_t2r_full", "r6_t2r_full_last", None, "psis"),
        ("`best − last` (T1R)", "r6_t1r_control", "r6_t1r_control_last", None, "psis"),
        ("`PSIS − Static` (T2R)", "r6_t2r_full", "r6_t2r_full_static", None, None),
        ("`PSIS − Static` (`I0_linear_psis − I0_static`)", "I0_linear_psis", "I0_static", 4, None),
        ("`PSIS − Static` (`I0_psis_st − I0_static`)", "I0_psis_st", "I0_static", 4, None),
        ("`PSIS − Static` (`I0_gauss_psis − I0_gauss_static`)", "I0_gauss_psis", "I0_gauss_static", 4, None),
    )
    md += ["", "## Core paired deltas (5 canonical movies equal mean, Δevent_f1, wins/5)", "",
           "| contrast | f | ky | mean ΔF1 | wins / n | status |",
           "| --- | ---: | ---: | ---: | ---: | --- |"]
    any_row = False
    for label, base, ref, ky, geo in pairs:
        values = _paired_delta_block(metric_rows, base, ref, ky=ky, geometry=geo)
        if values:
            any_row = True
            for factor, rky, mean_d, n, wins in values:
                md.append(f"| {label} | {factor:g}× | {rky} | {_fmt(mean_d, 4, True)} | {wins}/{n} | done |")
        else:
            md.append(f"| {label} | — | {'ky%d' % ky if ky else 'any'} | — | — | pending |")
    if not any_row:
        md.append("| *(no paired arms landed yet)* | — | — | — | — | pending |")
    md.append("")


def _append_timing_section(md: list[str], reports_dir: Path) -> bool:
    fp = reports_dir / "timing.json"
    if not fp.is_file():
        md += ["", "## Inference timing / memory", "",
               "`timing.json` pending — no timing or VRAM measurements recorded yet.", ""]
        return False
    try:
        payload = json.loads(fp.read_text(encoding="utf-8"))
    except Exception as exc:
        md += ["", "## Inference timing / memory", "", f"`timing.json` unreadable: {exc}", ""]
        return False
    md += ["", "## Inference timing / memory", ""]
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else None
    if rows is None and isinstance(payload.get("arms"), dict):
        rows = [dict(v, arm=k) for k, v in payload["arms"].items() if isinstance(v, dict)]
    if rows is None and isinstance(payload, dict):
        rows = [dict(v, arm=k) for k, v in payload.items() if isinstance(v, dict)]
    if rows:
        md += ["| arm | cold median (s) | hot median (s) | ms/frame | fps | peak allocated (GiB) | peak reserved (GiB) |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            if not isinstance(r, dict):
                continue
            cold = (r.get("total_cold_s") or {}).get("median")
            hot = (r.get("total_hot_s") or {}).get("median")
            shape = r.get("shape")
            try:
                frames = float(shape[0]) if isinstance(shape, list) and shape and float(shape[0]) > 0 else 512.0
            except (TypeError, ValueError):
                frames = 512.0
            per_frame = r.get("ms_per_frame", r.get("time_ms_per_frame"))
            if per_frame is None and hot not in (None, 0):
                per_frame = 1000.0 * float(hot) / frames
            fps = r.get("throughput_fps_median")
            if fps is None and per_frame not in (None, 0):
                fps = 1000.0 / float(per_frame)
            alloc = r.get("peak_allocated_mb", r.get("peak_gpu_alloc_mb"))
            reserved = r.get("peak_reserved_mb", r.get("peak_gpu_reserved_mb"))
            md.append(f"| `{r.get('arm', '—')}` | {_fmt(cold)} | {_fmt(hot)} | "
                      f"{_fmt(per_frame)} | "
                      f"{_fmt(fps, 3)} | {_fmt(None if alloc is None else float(alloc) / 1024.0, 3)} | "
                      f"{_fmt(None if reserved is None else float(reserved) / 1024.0, 3)} |")
    else:
        md += ["`timing.json` present; no per-arm timing rows found.", ""]
    return True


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

    if manifest and manifest.get("eval_readiness"):
        rd = manifest["eval_readiness"]
        md += ["## R6 eval JSON readiness (15 expected)", "",
               "| eval JSON | status | rows | dark_b0_mode | ky |",
               "| --- | --- | ---: | --- | ---: |"]
        for item in rd["expected_files"]:
            md.append(f"| `{item['file']}` | {item['status']} | {item['n_rows']} | "
                      f"{item.get('dark_b0_modes') or '—'} | {item.get('ky') if item.get('ky') is not None else '—'} |")
        md += ["", f"**{rd['n_done']} done / {rd['n_pending']} pending** out of {rd['n_expected']} expected eval JSONs.", ""]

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
        buckets = sorted({_bucket_key(r) for r in metric_rows})
        main_buckets = [b for b in buckets if b[2] == PRIMARY_DARK_B0_MODE]
        bridge_buckets = [b for b in buckets if b[2] == BRIDGE_DARK_B0_MODE]
        other_buckets = [b for b in buckets if b[2] not in (PRIMARY_DARK_B0_MODE, BRIDGE_DARK_B0_MODE)]

        def _agg_table(title: str, bucket_list: list[tuple[int, str, str]]) -> None:
            if not bucket_list:
                return
            md.extend(["", title, "",
                       "| bucket | arm | f | metric | 5-movie mean | 4-movie mean | 4-lab mean | 3-ext-lab mean | worst movie |",
                       "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |"])
            for ky, geometry, mode in bucket_list:
                for arm in arms:
                    for factor in factors:
                        for metric, nd, sgn in (
                            ("event_f1", 4, False),
                            ("all_ref_peak_adu_signed_med", 2, True),
                            ("all_ref_peak_adu_rel_signed_med_pct", 2, True),
                            ("fp_per_min_per_cell", 3, False),
                        ):
                            agg = compute_group_aggregates(metric_rows, metric, arm=arm, factor=factor,
                                                           ky=ky, geometry=geometry, dark_b0_mode=mode)
                            if agg["n_movies"] == 0:
                                continue
                            md.append(
                                f"| `ky{ky}/{geometry}/{mode}` | `{arm}` | {factor:g}× | {metric} | "
                                f"{_fmt(agg['five_movie_equal_mean'], nd, sgn)} | "
                                f"{_fmt(agg['four_external_movies_mean'], nd, sgn)} | "
                                f"{_fmt(agg['four_lab_equal_mean'], nd, sgn)} | "
                                f"{_fmt(agg['three_external_labs_mean'], nd, sgn)} | "
                                f"{agg['worst_movie']} ({_fmt(agg['worst_movie_value'], nd, sgn)}) |"
                            )

        md += ["## Main protocol aggregates (`border_p1_nonneg`, strictly by ky/geometry)"]
        if main_buckets:
            # Show canonical ky=4 PSIS first, then ky=4 Static/last, then ky=2 / ky=8 envelope.
            ordered = sorted(main_buckets, key=lambda b: (0 if b[0] == 4 and b[1] == "psis" else 1, b[0], b[1]))
            _agg_table("### Group aggregates (5 movies / 4 external / 4 labs / 3 external labs / worst movie)", ordered)
        else:
            md += ["", "Pending: no `border_p1_nonneg` metric rows landed yet.", ""]
        if bridge_buckets:
            _agg_table("## `border_p1` → `border_p1_nonneg` bridge comparison (T0 6×, isolated — never pooled with main protocol)", bridge_buckets)
        if other_buckets:
            _agg_table("## Other dark_b0 modes (diagnostic, isolated)", other_buckets)

        md += ["", "## Per-movie primary metrics (`raw_roi0`, z=3 frozen catalog, all modes)", "",
               "| movie | arm | f | ky | geom | dark_b0 | F1 | prec | rec | FP/min/cell | all-ref ADU med | ADU rel % | ΔF/F med | onset lag ms | null F1 p95 |",
               "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in metric_rows:
            md.append(
                f"| {r['movie']} | `{r['arm']}` | {float(r['photon_factor']):g}× | {int(r['ky'])} | {r['geometry']} | {r['dark_b0_mode']} | "
                f"{_fmt(r.get('event_f1'))} | {_fmt(r.get('precision'))} | {_fmt(r.get('recall'))} | "
                f"{_fmt(r.get('fp_per_min_per_cell'), 3)} | {_fmt(r.get('all_ref_peak_adu_signed_med'), 2, True)} | "
                f"{_fmt(r.get('all_ref_peak_adu_rel_signed_med_pct'), 2, True)} | "
                f"{_fmt(r.get('all_ref_peak_dff_signed_med'), 4, True)} | "
                f"{_fmt(r.get('onset_lag_signed_ms'), 2, True)} | {_fmt(r.get('null_f1_p95'))} |"
            )

        if froc_rows:
            md += ["", "## FROC interpolated recall at fixed FP anchors (strictly bucketed, left end NEVER clamped)", "",
                   "`—` means the anchor lies below the minimum attained `fp_per_min_per_cell` of that movie's FROC curve (unsupported budget, not 0).", "",
                   "### FROC anchor common-support summary (canonical 5 movies)",
                   "",
                   "| arm | f | ky | geom | dark_b0 | recall@1.5 mean (k/5 reached) | recall@2.0 mean (k/5 reached) | recall@3.0 mean (k/5 reached) |",
                   "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |"]
            summary_seen: set[tuple] = set()
            for r in metric_rows:
                if r["movie"] not in CANONICAL_TEST_MOVIES:
                    continue
                bkey = (r["arm"], float(r["photon_factor"]), *_bucket_key(r))
                if bkey in summary_seen:
                    continue
                summary_seen.add(bkey)
                cell_txt: list[str] = []
                for anchor_col in ("froc_recall_at_fp_1.5", "froc_recall_at_fp_2", "froc_recall_at_fp_3"):
                    vals = [
                        float(mr[anchor_col]) for mr in metric_rows
                        if mr["movie"] in CANONICAL_TEST_MOVIES
                        and (mr["arm"], float(mr["photon_factor"]), *_bucket_key(mr)) == bkey
                        and mr.get(anchor_col) is not None
                    ]
                    k = len(vals)
                    if k:
                        cell_txt.append(f"{_fmt(float(np.mean(vals)))} ({k}/5)")
                    else:
                        cell_txt.append("— (0/5)")
                md.append(
                    f"| `{r['arm']}` | {float(r['photon_factor']):g}× | {int(r['ky'])} | {r['geometry']} | {r['dark_b0_mode']} | "
                    f"{cell_txt[0]} | {cell_txt[1]} | {cell_txt[2]} |"
                )
            md += ["", "### Per-movie FROC anchor recall (strictly bucketed)", "",
                   "| movie | arm | f | ky | geom | dark_b0 | recall@1.5 | recall@2.0 | recall@3.0 |",
                   "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |"]
            seen: set[tuple] = set()
            for r in metric_rows:
                key = (r["movie"], r["arm"], float(r["photon_factor"]), *_bucket_key(r))
                if key in seen:
                    continue
                seen.add(key)
                md.append(
                    f"| {r['movie']} | `{r['arm']}` | {float(r['photon_factor']):g}× | {int(r['ky'])} | {r['geometry']} | {r['dark_b0_mode']} | "
                    f"{_fmt(r.get('froc_recall_at_fp_1.5'))} | {_fmt(r.get('froc_recall_at_fp_2'))} | "
                    f"{_fmt(r.get('froc_recall_at_fp_3'))} |"
                )
        if op_rows:
            primary = [r for r in op_rows if r.get("table_section") == PRIMARY_OP_SECTION]
            legacy = [r for r in op_rows if r.get("table_section") == LEGACY_OP_SECTION]
            if primary:
                md += [
                    "", "## F4 main-grid `ky=4 PSIS` dev-matched operating points (`raw_roi0` 19-pt FP burden)", "",
                    "Dev split: `neurofinder.00.08 [0,1600)` at 7 Hz, 460 ROIs, 5151 frozen reference events, "
                    "`border_p1_nonneg`. Per photon factor, each arm selects the `z` in `1.50..6.00` (step 0.25) "
                    "minimizing `|dev_fp(z) - dev_target_fp|` (tie -> lower dev_fp), where the target is "
                    "`r5_t0_corrected` at `z=3` (`1×: 2.99364`, `6×: 6.91060` FP/min/cell). The dev-locked `z` is "
                    "then evaluated on the 5-movie unified test FROC (equal mean); this is a **dev-matched operating "
                    "point** and does NOT claim identical test FP. `unreached_above_target` arms never attained the "
                    "target FP budget on dev and are reported only at their dev boundary (`z=6.0`).", "",
                    "| arm | f | dev target FP | dev matched FP | dev z | dev support status | dev P | dev R | test mean P | test mean R | test mean F1 | test mean FP |",
                    "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
                for r in primary:
                    md.append(
                        f"| `{r['arm']}` | {float(r['photon_factor']):g}× | "
                        f"{_fmt(r.get('dev_target_fp_per_min_per_cell'), 5)} | "
                        f"{_fmt(r.get('dev_fp_per_min_per_cell'), 5)} | "
                        f"{_fmt(r.get('dev_selected_z_thresh'), 2)} | `{r.get('dev_support_status')}` | "
                        f"{_fmt(r.get('dev_precision'))} | {_fmt(r.get('dev_recall'))} | "
                        f"{_fmt(r.get('test_mean_precision'))} | {_fmt(r.get('test_mean_recall'))} | "
                        f"{_fmt(r.get('test_mean_event_f1'))} | "
                        f"{_fmt(r.get('test_mean_fp_per_min_per_cell'), 3)} |"
                    )
            if legacy:
                md += [
                    "", "### Legacy extension arms — old-domain historical working points (`legacy_old_domain_extension_ref_only`)", "",
                    "Not `raw_roi0` FP-matched (old 40-ROI `precision>=0.50` selector, dev FP unavailable); "
                    "strictly reference-only and separated from the F4 main grid.", "",
                    "| arm | f | ky | geom | dark_b0 | legacy z | legacy dev P | legacy dev R | prec≥0.50 met | legacy status | test mean P | test mean R | test mean F1 | test mean FP |",
                    "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |",
                ]
                for r in legacy:
                    md.append(
                        f"| `{r['arm']}` | {float(r['photon_factor']):g}× | {int(r.get('ky', 4))} | {r.get('geometry')} | {r.get('dark_b0_mode')} | "
                        f"{_fmt(r.get('dev_selected_z_thresh'), 2)} | {_fmt(r.get('dev_precision'))} | {_fmt(r.get('dev_recall'))} | "
                        f"{'yes' if r.get('legacy_prec_ge_050_met') else 'no'} | `{r.get('dev_support_status')}` | "
                        f"{_fmt(r.get('test_mean_precision'))} | {_fmt(r.get('test_mean_recall'))} | "
                        f"{_fmt(r.get('test_mean_event_f1'))} | {_fmt(r.get('test_mean_fp_per_min_per_cell'), 3)} |"
                    )

        _append_paired_section(md, metric_rows)

    _append_timing_section(md, reports_dir)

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


def _eval_readiness(reports_dir: Path, eval_artifacts: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-file done/pending status over the 15 expected R6 eval JSONs."""
    by_name = {str(a["relpath"]).split("/")[-1]: a for a in eval_artifacts}
    expected: list[dict[str, Any]] = []
    n_done = 0
    for fname in EXPECTED_EVAL_FILES:
        info = by_name.get(fname)
        n_rows = int(info.get("n_rows") or 0) if info else 0
        status = "done" if (info and info.get("exists") and n_rows > 0 and not info.get("error")) else "pending"
        if status == "done":
            n_done += 1
        protos = (info or {}).get("protocol_rows") or []
        expected.append({
            "file": fname, "status": status, "n_rows": n_rows,
            "ky": (info or {}).get("ky"),
            "dark_b0_modes": sorted({p.get("dark_b0_mode") for p in protos if p.get("dark_b0_mode")}),
            "sha256": (info or {}).get("sha256"),
        })
    extra = sorted(set(by_name) - set(EXPECTED_EVAL_FILES))
    return {
        "n_expected": len(EXPECTED_EVAL_FILES), "n_done": n_done,
        "n_pending": len(EXPECTED_EVAL_FILES) - n_done,
        "expected_files": expected, "extra_files": extra,
    }


def build_master_tables(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    *,
    out_dir: Path | None = None,
    repo_root: Path = _REPO_ROOT,
    archive_dir: Path | None = None,
    dev_froc_cache: Path | None = DEFAULT_DEV_FROC_CACHE,
    allow_missing_dev_froc: bool = False,
) -> dict[str, Any]:
    """Scan ``reports_dir`` (+ explicit optional archive), write master outputs, return manifest."""
    reports_dir = Path(reports_dir)
    out_dir = Path(out_dir) if out_dir is not None else reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows, count_rows, froc_rows, op_rows, eval_artifacts = load_eval_jsons(
        reports_dir, archive_dir=archive_dir, dev_froc_cache=dev_froc_cache,
        allow_missing_dev_froc=allow_missing_dev_froc,
    )
    pair_rows = build_sampling_pairs(metric_rows)
    eval_readiness = _eval_readiness(reports_dir, eval_artifacts)
    dark_modes_observed = sorted({str(r.get("dark_b0_mode", "")) for r in metric_rows if r.get("dark_b0_mode")})

    companion: list[dict[str, Any]] = []
    for fname, cat in COMPANION_SPECS:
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
    pairs_path = _write_csv(out_dir / "sampling_pairs.csv", SAMPLING_PAIR_FIELDS, pair_rows)

    # Stage status
    eval_present = bool(eval_artifacts)
    n_eval_rows = sum(int(a.get("n_rows") or 0) for a in eval_artifacts)
    n_invalid = sum(int(a.get("n_invalid") or 0) for a in eval_artifacts)
    movies_present = sorted({str(r["movie"]) for r in metric_rows})
    arms_present = sorted({str(r["arm"]) for r in metric_rows})
    covers_5 = set(CANONICAL_TEST_MOVIES).issubset(set(movies_present))
    stage_status: dict[str, Any] = {
        "R6_unified_eval": {
            "status": ("done" if (eval_present and covers_5 and n_invalid == 0 and eval_readiness["n_pending"] == 0)
                       else ("partial" if eval_present else "pending")),
            "count": len(metric_rows),
            "artifacts": ", ".join(f"`{a['relpath']}`" for a in eval_artifacts) or "`eval_*.json` (pending)",
            "n_eval_files": len(eval_artifacts),
            "n_eval_files_done": eval_readiness["n_done"],
            "n_eval_files_pending": eval_readiness["n_pending"],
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
        "schema": "spur_mpm_v2_r6_master_manifest_v2",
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
            "dark_b0_mode_primary": PRIMARY_DARK_B0_MODE,
            "dark_b0_modes": [PRIMARY_DARK_B0_MODE, "border_p1 (legacy bridge only)", "border_median_nonneg (diagnostic control)"],
            "dark_b0_modes_observed": dark_modes_observed,
            "aggregation_buckets": ["arm", "photon_factor", "ky", "geometry", "dark_b0_mode"],
            "eval_sources": sorted({str(r.get("primary_source")) for r in metric_rows}),
            "serialization_metadata_note": (
                "Legacy per-row metadata strings calib_split=\"[1700,1600)\" and dev_fps_hz "
                "in eval_r6_*.json are serialization display typos only; the actual validation/"
                "calibration NPZ evidence is 00.08 dev [0,1600) and calib [1700,3336) at 7.0 Hz "
                "(no actual data cross-over / leakage)."
            ),
            "froc_anchor_rule": (
                "anchors 1.5/2.0/3.0 recomputed from each row's unified 19-point froc curve "
                "(sorted by fp_per_min_per_cell); anchor < min(fp) returns empty/None, never left-clamped"
            ),
            "operating_point_rule": (
                "F4 primary: 19-point raw_roi0 FROC on 00.08 dev [0,1600) (460 ROIs, 5151 ref "
                "events, border_p1_nonneg); per photon factor select z minimizing |dev_fp - "
                "dev_fp(r5_t0_corrected, z=3)| (tie -> lower dev_fp), mark exact_target / "
                "in_support_matched / unreached_above_target / unreached_below_target; "
                "then linearly interpolate that z on each canonical test movie's unified FROC "
                "and average 5 movies equally. Extension arms are strictly isolated in "
                "legacy_old_domain_extension_ref_only using the old 40-ROI precision>=0.50 selector."
            ),
        },
        "eval_readiness": eval_readiness,
        "stage_status": stage_status,
        "inputs": eval_artifacts + companion,
        "counts": {
            "n_eval_files": len(eval_artifacts),
            "n_metric_rows": len(metric_rows),
            "n_event_count_rows": len(count_rows),
            "n_froc_rows": len(froc_rows),
            "n_operating_point_rows": len(op_rows),
            "n_sampling_pair_rows": len(pair_rows),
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
        ("sampling_pairs.csv", pairs_path),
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
    p.add_argument("--dev-froc-cache", type=Path, default=DEFAULT_DEV_FROC_CACHE,
                   help="19-point 00.08 dev raw_roi0 FROC cache for F4 matched operating points")
    p.add_argument("--build-dev-froc", action="store_true",
                   help="Recompute I0_gauss_psis (1x & 6x) at frozen sigma=0.8 into --dev-froc-cache before building tables")
    p.add_argument("--allow-missing-dev-froc", action="store_true",
                   help="Allow missing --dev-froc-cache (synthetic tests only)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    if args.build_dev_froc:
        recompute_i0_gauss_dev_froc(args.dev_froc_cache, sigma=EXPECTED_DEV_GAUSS_SIGMA)
    manifest = build_master_tables(
        args.reports_dir, out_dir=args.out_dir, repo_root=args.repo_root,
        archive_dir=args.archive_dir, dev_froc_cache=args.dev_froc_cache,
        allow_missing_dev_froc=args.allow_missing_dev_froc,
    )
    if not args.quiet:
        c = manifest["counts"]
        print(
            f"R6 master tables: eval_files={c['n_eval_files']} metrics_rows={c['n_metric_rows']} "
            f"event_rows={c['n_event_count_rows']} froc_rows={c['n_froc_rows']} "
            f"op_rows={c['n_operating_point_rows']} pair_rows={c['n_sampling_pair_rows']} "
            f"pending_stages={c['n_pending_stages']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
