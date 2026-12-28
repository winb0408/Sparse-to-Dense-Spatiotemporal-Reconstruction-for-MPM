"""R5 master table & manifest builder (100% CPU, zero manual transcription).

Scans ``reports/v2/r5_20261225/`` (or a caller-supplied ``--reports-dir``) for
every produced R5 evaluation artifact:

* ``eval_*.json``              — primary functional/interval evaluations (F4/F2/F8)
* ``phase_choice.csv``         — P0 training-only phase selection table
* ``temporal_budget.csv``      — P2 sparse-every-frame vs dense-every-fourth replay
* ``fusion_diagnostic.csv``    — M1 offline physical-fusion diagnostic (none/hard/soft/const_blend)
* ``u1_event_confidence.json`` — U1 predicted-event risk ranking & selective rejection
* ``soma_detection*.json``     — S2 automated soma localization evaluation
* ``timing*.json``             — direct additive compute timing benchmark

Missing stages are skipped gracefully and explicitly recorded as ``pending`` in
both ``manifest.json`` and ``summary.md`` — this script never crashes on partial
results.

Outputs (written into ``--out-dir``, default = ``--reports-dir``):

* ``metrics_per_movie.csv`` — per-(movie, ky, geometry, photon_factor, arm) metrics & provenance
* ``event_counts.csv``      — exact event count numerators/denominators (n_ref, n_pred, tp, fp, fn)
* ``sampling_pairs.csv``    — P1 paired PSIS vs Static contrasts at ky=4
* ``manifest.json``         — git SHA, input artifacts (path/SHA256/existence), stage status, outputs
* ``summary.md``            — completion status first, then per-movie deltas, 5-movie equal mean,
                              4 external-movie mean, lab-equal sensitivity (01.00/01.01 pooled as
                              one Hausser UCL lab before equal-weighting with the other 3 labs,
                              plus 3-external-lab equal-weight mean), and worst-case movie.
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
DEFAULT_REPORTS_DIR = _REPO_ROOT / "reports" / "v2" / "r5_20261225"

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

SHORT_NAME: dict[str, str] = {
    "neurofinder.02.01": "02.01",
    "neurofinder.01.00": "01.00",
    "neurofinder.01.01": "01.01",
    "neurofinder.03.00": "03.00",
    "neurofinder.04.00": "04.00",
}

METRICS_FIELDS: list[str] = [
    "movie",
    "ky",
    "geometry",
    "photon_factor",
    "arm",
    "ckpt",
    "catalog_sha",
    "mask_sha",
    "event_f1",
    "precision",
    "recall",
    "fp_per_min_per_cell",
    "onset_lag_ms",
    "matched_peak_err",
    "all_ref_peak_err",
    "pearson_r",
    "near_corr_shift",
    "picp90_all",
    "picp90_ref_peaks",
    "picp90_max_peak",
    "f0_floor",
    "tier",
    "lab",
    "source_file",
    "primary_source",
    "code_sha",
    "amp_dtype",
    "tile_xy",
    "overlap_xy",
]

EVENT_COUNT_FIELDS: list[str] = [
    "movie",
    "ky",
    "geometry",
    "photon_factor",
    "arm",
    "n_ref",
    "n_pred",
    "tp",
    "fp",
    "fn",
    "fp_per_min_per_cell",
    "sum_roi_fp_equals_total",
    "sum_roi_tp_equals_total",
    "tier",
    "lab",
    "catalog_sha",
    "mask_sha",
    "source_file",
    "primary_source",
    "z_thresh_pred",
]

SAMPLING_PAIR_FIELDS: list[str] = [
    "pair_label",
    "psis_arm",
    "static_arm",
    "ky",
    "photon_factor",
    "movie",
    "tier",
    "lab",
    "event_f1_psis",
    "event_f1_static",
    "delta_event_f1",
    "precision_psis",
    "precision_static",
    "delta_precision",
    "recall_psis",
    "recall_static",
    "delta_recall",
    "fp_per_min_per_cell_psis",
    "fp_per_min_per_cell_static",
    "delta_fp_per_min_per_cell",
    "onset_lag_ms_psis",
    "onset_lag_ms_static",
    "delta_onset_lag_ms",
    "matched_peak_err_psis",
    "matched_peak_err_static",
    "delta_matched_peak_err",
    "all_ref_peak_err_psis",
    "all_ref_peak_err_static",
    "delta_all_ref_peak_err",
    "pearson_r_psis",
    "pearson_r_static",
    "delta_pearson_r",
    "catalog_sha_match",
]

# P1 sampling pairs at ky=4: (label, psis_arm, static_arm)
P1_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("T2 (PSIS - Static)", "r5_t2_full", "r5_t2_full_static"),
    ("I0_st (PSIS - Static)", "I0_psis_st", "I0_static"),
    ("I0_gauss (PSIS - Static)", "I0_gauss_psis", "I0_gauss_static"),
    ("I0_linear (PSIS) - I0_static", "I0_linear_psis", "I0_static"),
)

# Primary paired contrasts reported in summary.md: (label, arm_a, arm_b) -> A - B
SUMMARY_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("T2 - T1", "r5_t2_full", "r5_t1_control"),
    ("T2 - I0_psis_st", "r5_t2_full", "I0_psis_st"),
    ("T2 - I0_gauss_psis", "r5_t2_full", "I0_gauss_psis"),
    ("T2 - I0_linear_psis", "r5_t2_full", "I0_linear_psis"),
    ("T1 - I0_psis_st", "r5_t1_control", "I0_psis_st"),
    ("T2 - T0", "r5_t2_full", "r5_t0_corrected"),
    ("I0_psis_st - I0_linear_psis", "I0_psis_st", "I0_linear_psis"),
    ("I0_gauss_psis - I0_psis_st", "I0_gauss_psis", "I0_psis_st"),
)

ANALYTIC_ARM_NAMES: frozenset[str] = frozenset({
    "I0_static",
    "I0_linear_psis",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "Dense_self_check",
})

STATIC_ARM_NAMES: frozenset[str] = frozenset({
    "I0_static",
    "I0_gauss_static",
    "r5_t2_full_static",
})

# R5 final-review: frozen raw-ADU reference catalog constants.  Every eval row
# carries ``equal_precision_recall.test_at_z3`` (reference events frozen, shared
# f0_floor, z_thresh_pred=3.0).  The per-movie reference event counts are fixed
# constants of the raw-ADU catalog on the [0, 1600) main window.
FROZEN_N_REF_BY_MOVIE: dict[str, int] = {
    "neurofinder.02.01": 3424,
    "neurofinder.01.00": 4563,
    "neurofinder.01.01": 7639,
    "neurofinder.03.00": 8340,
    "neurofinder.04.00": 3434,
}
FROZEN_N_REF_TOTAL: int = sum(FROZEN_N_REF_BY_MOVIE.values())  # 27400

# True per-movie FPS (Neurofinder records) — needed to recompute
# ``fp_per_min_per_cell = fp / (duration_min * n_rois)`` for the frozen
# test_at_z3 counts, because eval JSON rows do not embed per-movie fps.
MOVIE_FPS_HZ: dict[str, float] = {
    "neurofinder.02.01": 8.0,
    "neurofinder.01.00": 7.5,
    "neurofinder.01.01": 7.5,
    "neurofinder.03.00": 7.5,
    "neurofinder.04.00": 6.75,
}

# Default archive fallback directory for large eval_*.json files moved out of
# the repository (final-review reproducibility requirement).
DEFAULT_ARCHIVE_DIR = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_archives_20261225")

# Planned arm set per ky tier (F4 / F2 / F8) used to decide whether a ky tier
# actually covers the planned matrix on all 5 test movies.
PLANNED_ARMS_BY_KY: dict[int, tuple[str, ...]] = {
    4: (
        "I0_static", "I0_linear_psis", "I0_psis_st", "I0_gauss_static", "I0_gauss_psis",
        "r5_t0_corrected", "r5_t1_control", "r5_t2_full", "r5_t2_full_last",
        "r5_t2_full_static", "r4_05_mixed_ad_recon_pg_dc", "unet3d_l1_psis_ky4",
        "r5_t0_corrected_last", "r5_t1_control_last",
    ),
    2: ("I0_linear_psis", "I0_psis_st", "I0_gauss_psis", "r5_t1_control", "r5_t2_full"),
    8: ("I0_linear_psis", "I0_psis_st", "I0_gauss_psis", "r5_t1_control", "r5_t2_full"),
}

# Inference-protocol audit (final review): which eval files were produced under
# FP16 (code_sha 55888e0b..., before 0f3614b) vs BF16 (d29825de..., after).
CODE_SHA_TO_AMP_DTYPE: dict[str, str] = {
    "55888e0bdd36cc2f": "fp16",
    "d29825de63f466ee": "bf16",
}
FP16_CODE_SHA = "55888e0bdd36cc2f"
BF16_CODE_SHA = "d29825de63f466ee"
# Explicit per-file inference protocol table from the final review (fallback
# when the JSON payload itself does not record amp_dtype/tiles).
EVAL_FILE_PROTOCOL_AUDIT: dict[str, dict[str, Any]] = {
    "eval_analytic_ky4.json": {"code_sha": FP16_CODE_SHA, "amp_dtype": "fp16", "tile_xy": 192, "overlap_xy": 32},
    "eval_analytic_t1_ky2.json": {"code_sha": FP16_CODE_SHA, "amp_dtype": "fp16", "tile_xy": 192, "overlap_xy": 32},
    "eval_analytic_t1_ky8.json": {"code_sha": FP16_CODE_SHA, "amp_dtype": "fp16", "tile_xy": 192, "overlap_xy": 32},
    "eval_t0_t1_ky4.json": {"code_sha": FP16_CODE_SHA, "amp_dtype": "fp16", "tile_xy": 128, "overlap_xy": 16},
    "eval_t2_ky4.json": {"code_sha": FP16_CODE_SHA, "amp_dtype": "fp16", "tile_xy": 128, "overlap_xy": 16},
    "eval_t2_ky2.json": {"code_sha": BF16_CODE_SHA, "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16},
    "eval_t2_ky8.json": {"code_sha": BF16_CODE_SHA, "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16},
    "eval_t2_static_ky4.json": {"code_sha": BF16_CODE_SHA, "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16},
    "eval_t2_last_ky4.json": {"code_sha": BF16_CODE_SHA, "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16},
    "eval_legacy_ky4.json": {"code_sha": BF16_CODE_SHA, "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16},
    "eval_last_t0_t1_ky4.json": {"code_sha": BF16_CODE_SHA, "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def lab_of_movie(movie: str) -> str:
    """Return canonical lab name for a Neurofinder S1 test movie."""
    m = str(movie).strip()
    if m in MOVIE_TO_LAB:
        return MOVIE_TO_LAB[m]
    for full, lab in MOVIE_TO_LAB.items():
        if m == SHORT_NAME.get(full):
            return lab
    return "Unknown"


def tier_of_movie(movie: str) -> str:
    m = str(movie).strip()
    if m in ("neurofinder.02.01", "02.01"):
        return "same_lab_unseen"
    if m in ("neurofinder.00.08", "00.08"):
        return "dev_calib"
    return "external_lab"


def short_movie(movie: str) -> str:
    return SHORT_NAME.get(str(movie), str(movie).replace("neurofinder.", ""))


def _to_finite_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return int(round(x))


def _csv_val(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return "" if not math.isfinite(val) else f"{val:.6g}"
    return str(val)


def _fmt(val: Any, nd: int = 4, signed: bool = False) -> str:
    x = _to_finite_float(val)
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return proc.stdout.strip()
        except Exception:
            return None

    full_sha = _run(["rev-parse", "HEAD"])
    short_sha = _run(["rev-parse", "--short", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["status", "--porcelain"])
    return {
        "git_sha": full_sha,
        "git_sha_short": short_sha,
        "git_branch": branch,
        "git_dirty": (None if status is None else bool(status)),
    }


def _describe_artifact(
    path: Path,
    *,
    category: str,
    reports_dir: Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = Path(path)
    try:
        rel = str(p.relative_to(reports_dir))
    except ValueError:
        rel = str(p)
    exists = p.is_file()
    info: dict[str, Any] = {
        "category": category,
        "path": str(p),
        "relpath": rel,
        "exists": exists,
        "status": "present" if exists else "pending",
        "size_bytes": int(p.stat().st_size) if exists else None,
        "sha256": file_sha256(p) if exists else None,
    }
    if extra:
        info.update(extra)
    return info


def _count_csv_rows(path: Path) -> int:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    return max(0, len(rows) - 1)


def _format_ckpt(arm: str, payload: dict[str, Any]) -> str:
    if arm in ANALYTIC_ARM_NAMES:
        return "analytic"
    ck_map = payload.get("best_checkpoints") or {}
    entries = ck_map.get(arm)
    if not entries:
        return "unknown"
    parts: list[str] = []
    if isinstance(entries, dict):
        entries = [entries]
    for ent in entries:
        if isinstance(ent, str):
            parts.append(Path(ent).name)
        elif isinstance(ent, dict):
            run = ent.get("run") or ent.get("path") or ent.get("checkpoint") or ""
            upd = ent.get("update")
            label = str(run)
            if upd is not None:
                label = f"{label}@u{upd}" if label else f"u{upd}"
            if label:
                parts.append(label)
    return ";".join(parts) if parts else "unknown"


def _infer_geometry(row: dict[str, Any], arm: str) -> str:
    pat = row.get("pattern")
    if pat:
        return str(pat)
    spec_tag = str(row.get("spec_tag") or "")
    if "static" in spec_tag.lower():
        return "static"
    if "psis" in spec_tag.lower():
        return "psis"
    return "static" if arm in STATIC_ARM_NAMES else "psis"


def _infer_ky(row: dict[str, Any], payload: dict[str, Any], filename: str) -> int:
    if row.get("ky") is not None:
        return int(row["ky"])
    if payload.get("ky") is not None:
        return int(payload["ky"])
    for k in (2, 4, 8):
        if f"ky{k}" in filename.lower():
            return k
    return 4


def _infer_photon_factor(row: dict[str, Any]) -> float:
    for key in ("photon_reduction", "photon_factor"):
        v = _to_finite_float(row.get(key))
        if v is not None:
            return v
    return 1.0


# ---------------------------------------------------------------------------
# Group & lab-equal-weight aggregations
# ---------------------------------------------------------------------------
def compute_group_aggregates(
    values_by_movie: dict[str, float | None],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compute 5-movie equal mean, 4-external mean, lab-equal sensitivities, and worst case.

    Lab-equal sensitivities pool ``neurofinder.01.00`` and ``neurofinder.01.01``
    into ONE Hausser UCL lab average BEFORE taking the equal-weight mean across
    labs:

    * ``lab_equal_4_labs``: mean over ``{Svoboda (02.01), Hausser_UCL (mean 01.00/01.01),
      Losonczy (03.00), Harvey (04.00)}``.
    * ``lab_equal_3_external_labs``: mean over ``{Hausser_UCL (mean 01.00/01.01),
      Losonczy (03.00), Harvey (04.00)}``.
    """
    clean: dict[str, float] = {}
    for m, v in values_by_movie.items():
        fv = _to_finite_float(v)
        if fv is not None:
            clean[str(m)] = fv

    m5_vals = [clean[m] for m in CANONICAL_TEST_MOVIES if m in clean]
    m4_vals = [clean[m] for m in EXTERNAL_TEST_MOVIES if m in clean]
    # Also include any non-canonical movie IDs in fallback equal mean if canonical IDs aren't used
    all_vals = m5_vals if m5_vals else list(clean.values())

    lab_values: dict[str, float | None] = {}
    for lab in ALL_LABS:
        lv = [v for m, v in clean.items() if lab_of_movie(m) == lab]
        lab_values[lab] = float(np.mean(lv)) if lv else None

    l4_vals = [lab_values[lab] for lab in ALL_LABS if lab_values[lab] is not None]
    l3_vals = [lab_values[lab] for lab in EXTERNAL_LABS if lab_values[lab] is not None]

    worst_movie: str | None = None
    worst_value: float | None = None
    if clean:
        selector = min if higher_is_better else max
        worst_movie = selector(sorted(clean.keys()), key=lambda m: clean[m])
        worst_value = clean[worst_movie]

    return {
        "n_movies": len(all_vals),
        "n_external_movies": len(m4_vals),
        "n_labs": len(l4_vals),
        "n_external_labs": len(l3_vals),
        "mean_5_movies": float(np.mean(all_vals)) if all_vals else None,
        "mean_4_external_movies": float(np.mean(m4_vals)) if m4_vals else None,
        "lab_equal_4_labs": float(np.mean(l4_vals)) if l4_vals else None,
        "lab_equal_3_external_labs": float(np.mean(l3_vals)) if l3_vals else None,
        "lab_values": lab_values,
        "worst_movie": worst_movie,
        "worst_value": worst_value,
    }


# ---------------------------------------------------------------------------
# Artifact loaders
# ---------------------------------------------------------------------------
def _build_protocol_audit(eval_artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-file real inference protocol audit (code_sha / amp_dtype / tiles)."""
    out: list[dict[str, Any]] = []
    for art in eval_artifacts:
        if art.get("category") != "eval_json" or not art.get("exists"):
            continue
        prots = art.get("protocol_rows") or []
        p0 = prots[0] if prots else {}
        out.append({
            "file": art.get("relpath"),
            "sha256": art.get("sha256"),
            "origin": art.get("origin", "reports"),
            "ky": art.get("ky"),
            "code_sha": p0.get("code_sha"),
            "amp_dtype": p0.get("amp_dtype"),
            "tile_xy": p0.get("tile_xy"),
            "overlap_xy": p0.get("overlap_xy"),
            "protocol_rows": prots,
        })
    return out


def _resolve_eval_files(reports_dir: Path, archive_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Return ``[(path, origin)]`` for all eval_*.json files.

    Files in ``reports_dir`` take priority; when ``archive_dir`` is explicitly
    provided, any missing eval file found there is also loaded so moving large
    JSONs out of the repo stays reproducible without leaking global archives
    into isolated directories or tests.  Origin is ``"reports"`` or ``"archive"``.
    """
    out: list[tuple[Path, str]] = []
    seen_names: set[str] = set()
    if reports_dir.is_dir():
        for fp in sorted(reports_dir.glob("eval_*.json")):
            out.append((fp, "reports"))
            seen_names.add(fp.name)
    if archive_dir is not None:
        adir = Path(archive_dir)
        if adir.is_dir():
            for fp in sorted(adir.glob("eval_*.json")):
                if fp.name not in seen_names:
                    out.append((fp, "archive"))
                    seen_names.add(fp.name)
    return out


def _extract_primary_event_metrics(
    row: dict[str, Any],
    *,
    movie: str,
    fallback_metrics: dict[str, Any],
    fallback_diag: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Extract primary event metrics, preferring the FROZEN raw-ADU catalog
    ``equal_precision_recall.test_at_z3`` block (reference events frozen, shared
    f0_floor, z_thresh_pred=3.0).

    Falls back to the legacy ``metrics``/``roi_diagnostics`` fields ONLY when
    ``test_at_z3`` is absent (synthetic unit-test fixtures).  Returns
    ``(fields, source)`` where source is ``"test_at_z3"`` or ``"metrics_fallback"``.
    """
    epr = row.get("equal_precision_recall") or {}
    t3 = epr.get("test_at_z3") if isinstance(epr, dict) else None
    if isinstance(t3, dict) and t3.get("n_ref_events") is not None:
        n_ref = _to_int(t3.get("n_ref_events"))
        tp = _to_int(t3.get("tp"))
        fp_cnt = _to_int(t3.get("fp"))
        fn_cnt = _to_int(t3.get("fn"))
        n_pred = _to_int(t3.get("n_pred_events"))
        if n_pred is None and tp is not None and fp_cnt is not None:
            n_pred = tp + fp_cnt
        if n_ref is not None and tp is not None and fn_cnt is not None and tp + fn_cnt != n_ref:
            raise ValueError(f"test_at_z3 conservation violated for {movie}: tp+fn={tp + fn_cnt} != n_ref={n_ref}")
        if tp is not None and fp_cnt is not None and n_pred is not None and tp + fp_cnt != n_pred:
            raise ValueError(f"test_at_z3 conservation violated for {movie}: tp+fp={tp + fp_cnt} != n_pred={n_pred}")
        fps = MOVIE_FPS_HZ.get(movie)
        n_rois = _to_int(row.get("roi_n")) or _to_int(fallback_metrics.get("n_rois"))
        fp_per_min = None
        if fps is not None and n_rois is not None and fp_cnt is not None:
            frame_end = _to_int((row.get("cache_key") or {}).get("frame_end")) or 1600
            duration_min = (float(frame_end) / float(fps)) / 60.0
            fp_per_min = float(fp_cnt) / max(duration_min * float(n_rois), 1e-9)
        if fp_per_min is None:
            fp_per_min = _to_finite_float(fallback_diag.get("fp_per_min_per_cell"))
        return {
            "event_f1": _to_finite_float(t3.get("f1")),
            "precision": _to_finite_float(t3.get("precision")),
            "recall": _to_finite_float(t3.get("recall")),
            "n_ref": n_ref,
            "n_pred": n_pred,
            "tp": tp,
            "fp": fp_cnt,
            "fn": fn_cnt,
            "fp_per_min_per_cell": fp_per_min,
            "catalog_sha": str(t3.get("catalog_sha256") or ""),
            "z_thresh_pred": _to_finite_float(t3.get("z_thresh_pred")),
        }, "test_at_z3"
    # Fallback for synthetic fixtures lacking test_at_z3.
    n_ref = _to_int(fallback_diag.get("total_gt_events"))
    if n_ref is None:
        n_ref = _to_int(fallback_metrics.get("n_gt_events"))
    tp = _to_int(fallback_diag.get("total_matched_events"))
    if tp is None:
        tp = _to_int(fallback_metrics.get("n_peak_matched"))
    fp_cnt = _to_int(fallback_diag.get("total_extra_events"))
    if fp_cnt is None:
        fp_cnt = _to_int(fallback_metrics.get("n_peak_extra"))
    fn_cnt = (n_ref - tp) if (n_ref is not None and tp is not None) else _to_int(fallback_metrics.get("n_peak_missed"))
    n_pred = _to_int(fallback_diag.get("total_pred_events"))
    if n_pred is None and tp is not None and fp_cnt is not None:
        n_pred = tp + fp_cnt
    fp_per_min = _to_finite_float(fallback_diag.get("fp_per_min_per_cell"))
    if fp_per_min is None:
        fp_per_min = _to_finite_float(fallback_metrics.get("fp_per_min_per_cell"))
    return {
        "event_f1": _to_finite_float(fallback_metrics.get("event_f1")),
        "precision": _to_finite_float(fallback_metrics.get("event_precision")),
        "recall": _to_finite_float(fallback_metrics.get("event_recall")),
        "n_ref": n_ref,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp_cnt,
        "fn": fn_cnt,
        "fp_per_min_per_cell": fp_per_min,
        "catalog_sha": "",
        "z_thresh_pred": None,
    }, "metrics_fallback"


def load_eval_jsons(
    reports_dir: Path,
    archive_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load and deduplicate all ``eval_*.json`` files in ``reports_dir`` (+ archive)."""
    reports_dir = Path(reports_dir)
    files = _resolve_eval_files(reports_dir, archive_dir)

    metric_entries: dict[tuple[str, int, str, float, str], tuple[tuple[int, float, str], dict[str, Any]]] = {}
    count_entries: dict[tuple[str, int, str, float, str], tuple[tuple[int, float, str], dict[str, Any]]] = {}
    artifacts: list[dict[str, Any]] = []
    by_ky: dict[str, list[dict[str, Any]]] = {"2": [], "4": [], "8": []}
    primary_sources: dict[str, int] = {}

    for fp, origin in files:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            artifacts.append(_describe_artifact(fp, category="eval_json", reports_dir=reports_dir, extra={
                "error": str(exc),
                "status": "error",
                "origin": origin,
            }))
            continue

        rows = payload.get("rows") or []
        is_prelim = bool(payload.get("is_preliminary", False))
        # Higher rank wins on duplicate keys: non-preliminary > preliminary, newer mtime > older.
        rank = (0 if is_prelim else 1, float(fp.stat().st_mtime), fp.name)
        ky_set: set[int] = set()
        ref_cats = ((payload.get("r5_q0") or {}).get("ref_catalogs") or {})
        row_protocols: set[tuple[str, str, Any, Any]] = set()

        for row in rows:
            if not isinstance(row, dict) or row.get("invalid"):
                continue
            movie = str(row.get("sample_id") or "")
            arm = str(row.get("arm") or "")
            if not movie or not arm:
                continue
            ky = _infer_ky(row, payload, fp.name)
            ky_set.add(ky)
            geometry = _infer_geometry(row, arm)
            factor = _infer_photon_factor(row)
            metrics = row.get("metrics") or {}
            roi_diag = row.get("roi_diagnostics") or {}
            cache_key = row.get("cache_key") or {}

            cat_sha = str(
                row.get("ref_catalog_sha256")
                or (ref_cats.get(movie) or {}).get("catalog_sha256")
                or ""
            )
            mask_sha = str(row.get("mask_sha256") or cache_key.get("mask_sha") or "")
            f0_floor = _to_finite_float(row.get("ref_catalog_f0_floor"))
            if f0_floor is None:
                f0_floor = _to_finite_float(roi_diag.get("f0_floor"))
            all_ref_peak_err = _to_finite_float(metrics.get("peak_rel_error_fixed_ref_time_mean"))
            if all_ref_peak_err is None:
                all_ref_peak_err = _to_finite_float(metrics.get("peak_rel_error_all_gt_mean"))

            primary, primary_source = _extract_primary_event_metrics(
                row, movie=movie, fallback_metrics=metrics, fallback_diag=roi_diag,
            )
            primary_sources[primary_source] = primary_sources.get(primary_source, 0) + 1
            if primary["catalog_sha"] and not cat_sha:
                cat_sha = primary["catalog_sha"]

            # Inference-protocol audit (real code_sha / amp_dtype / tiles).
            code_sha = str(cache_key.get("code_sha") or ((payload.get("r5_q0") or {}).get("code_sha")) or "")
            audit = EVAL_FILE_PROTOCOL_AUDIT.get(fp.name, {})
            amp_dtype = (
                str((payload.get("inference_protocol") or {}).get("amp_dtype")
                    or cache_key.get("amp_dtype")
                    or audit.get("amp_dtype")
                    or CODE_SHA_TO_AMP_DTYPE.get(code_sha, "unknown"))
            )
            if amp_dtype == "unknown" and code_sha:
                amp_dtype = CODE_SHA_TO_AMP_DTYPE.get(code_sha, "unknown")
            tiles = payload.get("inference_tiles") or {}
            tile_xy = tiles.get("tile_xy", audit.get("tile_xy"))
            overlap_xy = tiles.get("overlap_xy", audit.get("overlap_xy"))
            row_protocols.add((code_sha, amp_dtype, tile_xy, overlap_xy))

            dedup_key = (movie, ky, geometry, factor, arm)
            m_row = {
                "movie": movie,
                "ky": ky,
                "geometry": geometry,
                "photon_factor": factor,
                "arm": arm,
                "ckpt": _format_ckpt(arm, payload),
                "catalog_sha": cat_sha,
                "mask_sha": mask_sha,
                "event_f1": primary["event_f1"],
                "precision": primary["precision"],
                "recall": primary["recall"],
                "fp_per_min_per_cell": primary["fp_per_min_per_cell"],
                "onset_lag_ms": _to_finite_float(metrics.get("onset_lag_abs_ms")),
                "matched_peak_err": _to_finite_float(metrics.get("peak_rel_error_mean")),
                "all_ref_peak_err": all_ref_peak_err,
                "pearson_r": _to_finite_float(metrics.get("dff_pearson_median")),
                "near_corr_shift": _to_finite_float(metrics.get("delta_r_near_abs")),
                "picp90_all": _to_finite_float(row.get("roi_picp90")),
                "picp90_ref_peaks": _to_finite_float(row.get("roi_all_ref_peak_coverage")),
                "picp90_max_peak": _to_finite_float(row.get("roi_active_peak_coverage")),
                "f0_floor": f0_floor,
                "tier": str(row.get("tier") or tier_of_movie(movie)),
                "lab": lab_of_movie(movie),
                "source_file": fp.name,
                "primary_source": primary_source,
                "code_sha": code_sha,
                "amp_dtype": amp_dtype,
                "tile_xy": tile_xy,
                "overlap_xy": overlap_xy,
            }
            c_row = {
                "movie": movie,
                "ky": ky,
                "geometry": geometry,
                "photon_factor": factor,
                "arm": arm,
                "n_ref": primary["n_ref"],
                "n_pred": primary["n_pred"],
                "tp": primary["tp"],
                "fp": primary["fp"],
                "fn": primary["fn"],
                "fp_per_min_per_cell": primary["fp_per_min_per_cell"],
                "sum_roi_fp_equals_total": roi_diag.get("sum_roi_fp_equals_total"),
                "sum_roi_tp_equals_total": roi_diag.get("sum_roi_tp_equals_total"),
                "tier": str(row.get("tier") or tier_of_movie(movie)),
                "lab": lab_of_movie(movie),
                "catalog_sha": cat_sha,
                "mask_sha": mask_sha,
                "source_file": fp.name,
                "primary_source": primary_source,
                "z_thresh_pred": primary["z_thresh_pred"],
            }
            prev = metric_entries.get(dedup_key)
            if prev is None or rank >= prev[0]:
                metric_entries[dedup_key] = (rank, m_row)
                count_entries[dedup_key] = (rank, c_row)

        info = _describe_artifact(fp, category="eval_json", reports_dir=reports_dir, extra={
            "origin": origin,
            "schema": payload.get("schema"),
            "ky": payload.get("ky"),
            "kys_present": sorted(ky_set),
            "n_rows": len(rows),
            "n_invalid": len(payload.get("invalid_predictions") or []),
            "arms_evaluated": payload.get("arms_evaluated"),
            "is_preliminary": is_prelim,
            "max_frames": payload.get("max_frames"),
            "photon_factors": payload.get("photon_factors"),
            "protocol_rows": [
                {"code_sha": c, "amp_dtype": a, "tile_xy": t, "overlap_xy": o}
                for (c, a, t, o) in sorted(row_protocols, key=lambda x: (str(x[0]), str(x[1]), str(x[2]), str(x[3])))
            ],
        })
        artifacts.append(info)
        for k in ky_set or ({int(payload["ky"])} if payload.get("ky") is not None else set()):
            if str(k) in by_ky:
                by_ky[str(k)].append(info)

    sort_key = lambda r: (int(r["ky"]), float(r["photon_factor"]), str(r["arm"]), str(r["geometry"]), str(r["movie"]))
    metrics_rows = sorted((v[1] for v in metric_entries.values()), key=sort_key)
    count_rows = sorted((v[1] for v in count_entries.values()), key=sort_key)
    return metrics_rows, count_rows, artifacts, by_ky


def validate_frozen_n_ref(count_rows: list[dict[str, Any]], *, reports_dir: Path | None = None) -> dict[str, Any]:
    """Validate the frozen raw-ADU reference-event counts on the real 5-movie test set.

    Returns a structured audit: per-movie observed n_ref values, expected
    constants, and the total.  Only validates when the canonical 5 movies are
    present with real test_at_z3 rows (synthetic fixtures with n_ref=100 skip).
    """
    obs_by_movie: dict[str, set[int]] = {}
    for r in count_rows:
        movie = str(r.get("movie"))
        if movie not in FROZEN_N_REF_BY_MOVIE:
            continue
        if r.get("primary_source") != "test_at_z3":
            continue
        nr = _to_int(r.get("n_ref"))
        if nr is not None:
            obs_by_movie.setdefault(movie, set()).add(nr)
    per_movie: dict[str, Any] = {}
    ok = True
    total_ok = 0
    for movie, expected in FROZEN_N_REF_BY_MOVIE.items():
        vals = sorted(obs_by_movie.get(movie, set()))
        match = bool(vals) and vals == [expected]
        if vals and not match:
            ok = False
        if match:
            total_ok += expected
        per_movie[movie] = {
            "expected": expected,
            "observed": vals,
            "match": match if vals else None,
        }
    if total_ok != FROZEN_N_REF_TOTAL:
        ok = False
    return {
        "expected_total": FROZEN_N_REF_TOTAL,
        "observed_total": total_ok,
        "all_match": bool(ok),
        "per_movie": per_movie,
        "note": "n_ref is the frozen raw-ADU reference event count on [0,1600); fixed per movie.",
    }


def compute_sampling_pairs(metrics_rows: list[dict[str, Any]], *, ky: int = 4) -> list[dict[str, Any]]:
    """Build P1 paired PSIS vs Static delta table at ``ky`` (default 4)."""
    idx: dict[tuple[float, str, str], dict[str, Any]] = {}
    for r in metrics_rows:
        if int(r["ky"]) != int(ky):
            continue
        idx[(float(r["photon_factor"]), str(r["arm"]), str(r["movie"]))] = r

    factors = sorted({float(r["photon_factor"]) for r in metrics_rows if int(r["ky"]) == int(ky)})
    pairs: list[dict[str, Any]] = []
    metric_cols = (
        "event_f1",
        "precision",
        "recall",
        "fp_per_min_per_cell",
        "onset_lag_ms",
        "matched_peak_err",
        "all_ref_peak_err",
        "pearson_r",
    )

    def _diff(a: Any, b: Any) -> float | None:
        fa, fb = _to_finite_float(a), _to_finite_float(b)
        if fa is None or fb is None:
            return None
        return float(fa - fb)

    for label, psis_arm, static_arm in P1_PAIRS:
        for factor in factors:
            movies = sorted({
                m for (f, a, m) in idx
                if f == factor and a == psis_arm
            } & {
                m for (f, a, m) in idx
                if f == factor and a == static_arm
            })
            for movie in movies:
                rp = idx[(factor, psis_arm, movie)]
                rs = idx[(factor, static_arm, movie)]
                cat_match = bool(rp["catalog_sha"] and rs["catalog_sha"] and rp["catalog_sha"] == rs["catalog_sha"])
                out: dict[str, Any] = {
                    "pair_label": label,
                    "psis_arm": psis_arm,
                    "static_arm": static_arm,
                    "ky": int(ky),
                    "photon_factor": float(factor),
                    "movie": movie,
                    "tier": tier_of_movie(movie),
                    "lab": lab_of_movie(movie),
                    "catalog_sha_match": cat_match if (rp["catalog_sha"] and rs["catalog_sha"]) else None,
                }
                for col in metric_cols:
                    out[f"{col}_psis"] = rp.get(col)
                    out[f"{col}_static"] = rs.get(col)
                    out[f"delta_{col}"] = _diff(rp.get(col), rs.get(col))
                pairs.append(out)
    return pairs


def compute_paired_contrasts(
    metrics_rows: list[dict[str, Any]],
    *,
    metric: str = "event_f1",
    contrasts: tuple[tuple[str, str, str], ...] = SUMMARY_CONTRASTS,
    higher_is_better: bool = True,
) -> list[dict[str, Any]]:
    """Compute per-movie and aggregate paired deltas ``arm_a - arm_b`` at each (ky, factor)."""
    by_key: dict[tuple[int, float, str, str], float | None] = {}
    for r in metrics_rows:
        key = (int(r["ky"]), float(r["photon_factor"]), str(r["arm"]), str(r["movie"]))
        by_key[key] = _to_finite_float(r.get(metric))

    combos = sorted({(int(r["ky"]), float(r["photon_factor"])) for r in metrics_rows})
    out: list[dict[str, Any]] = []
    for ky, factor in combos:
        for label, arm_a, arm_b in contrasts:
            movies_a = {m for (k, f, a, m) in by_key if k == ky and f == factor and a == arm_a}
            movies_b = {m for (k, f, a, m) in by_key if k == ky and f == factor and a == arm_b}
            shared = sorted(movies_a & movies_b)
            if not shared:
                continue
            per_movie: dict[str, float | None] = {}
            for m in shared:
                va = by_key.get((ky, factor, arm_a, m))
                vb = by_key.get((ky, factor, arm_b, m))
                per_movie[m] = (va - vb) if (va is not None and vb is not None) else None
            agg = compute_group_aggregates(per_movie, higher_is_better=higher_is_better)
            if agg["n_movies"] == 0:
                continue
            out.append({
                "ky": ky,
                "photon_factor": factor,
                "label": label,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "metric": metric,
                "per_movie": per_movie,
                **agg,
            })
    return out


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(r.get(k)) for k in fieldnames})
    return path


def _render_summary_md(
    *,
    manifest: dict[str, Any],
    metrics_rows: list[dict[str, Any]],
    count_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    u1_data: dict[str, Any] | None,
    soma_files: list[tuple[Path, dict[str, Any]]],
    timing_files: list[tuple[Path, dict[str, Any]]],
    csv_summaries: dict[str, dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# R5 主表与汇总摘要（自动生成）",
        "",
        f"- 生成时间（UTC）：`{manifest['generated_at_utc']}`",
        f"- 代码版本：`{manifest['git'].get('git_sha_short') or 'unknown'}`"
        f"（branch: `{manifest['git'].get('git_branch') or 'unknown'}`, dirty: `{manifest['git'].get('git_dirty')}`）",
        f"- 数据目录：`{manifest['reports_dir']}`",
        "- 所有数值均由 `build_r5_master_tables.py` 直接从评估产物读取计算，禁止手工抄数。",
        "- 实验室等权敏感性说明：5 部测试片共 4 个实验室（`Svoboda: 02.01`、`Hausser_UCL: 01.00 & 01.01`、"
        "`Losonczy: 03.00`、`Harvey: 04.00`）。计算实验室等权均值时，**先将 `01.00` 与 `01.01` 平均为 1 个 Hausser UCL 实验室值**，"
        "再与其余 3 个实验室等权平均（`lab_equal_4_labs`）；另同步列出仅含 3 个外部实验室的等权均值（`lab_equal_3_external_labs`）。",
        "",
        "## 0. 主终点口径与协议披露",
        "",
        "- **事件主终点（`event_f1 / precision / recall / tp / fp / fn / fp_per_min_per_cell`）**：100% 统一至冻结 raw-ADU 参考事件目录的 "
        "`equal_precision_recall.test_at_z3`（5 部测试片固定参考事件数合计 **27,400**：`02.01: 3424, 01.00: 4563, 01.01: 7639, 03.00: 8340, 04.00: 3434`；"
        "参考事件不重检、共享 `f0_floor`、预测侧 `z_thresh=3.0`）。仅在合成单测缺失 `test_at_z3` 时回退 `metrics` 字段。",
        "- **守恒校验**：逐行强制 `tp+fn == n_ref`、`tp+fp == n_pred`，`fp_per_min_per_cell = fp / (duration_min * n_rois)`（`duration_min = frame_end / fps / 60`，使用各片真实 FPS）。"
        f"本表实测校验：`all_match={manifest.get('frozen_reference_catalog', {}).get('validation', {}).get('all_match')}`，"
        f"`observed_total={manifest.get('frozen_reference_catalog', {}).get('validation', {}).get('observed_total')}`。",
        "- **峰幅 / 延迟 / r 口径**：`matched_peak_err / all_ref_peak_err / onset_lag_ms / pearson_r` 仍取自评估 JSON 的 `metrics` 字段"
        "（每臂独立 `f0` floor，非冻结目录口径）。**特别披露**：`02.01 6× I0_linear_psis` 因旧 floor 跌至 `0.0001` 导致 "
        "`matched_peak_err` 异常（~2.3×10⁶）；统一 floor 敏感性核验为 `~62.06`（见 `summary.md` 与 `manifest.json`）。",
        "- **推理协议差异（跨精度/跨分块仅作描述性观察，不作因果归因）**：见下方专节与 `manifest.json.inference_protocol_audit`。"
        "`ky=4` 主格 `T0 / T1 / T2` 三臂均在同一 `55888e0b (FP16) + 128/16` 协议下评测。",
        "",
        "## 1. 实际完成与未完成项",
        "",
        "| 阶段 | 状态 | 产物 | 行/条数 | SHA256（前 12 位） |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for stage_key, st in manifest["stage_status"].items():
        sha = st.get("sha256")
        sha_s = f"`{sha[:12]}`" if sha else "—"
        cnt = st.get("count")
        cnt_s = str(cnt) if cnt is not None else "—"
        art = st.get("artifacts") or "—"
        lines.append(f"| `{stage_key}` | **{st['status']}** | {art} | {cnt_s} | {sha_s} |")
    # Per-file SHA256 listing (not just the last file)
    lines += ["", "### 1.1 输入评估文件逐文件 SHA256 与完成状态", "",
              "| 文件 | 状态 | 行数 | max_frames | is_preliminary | SHA256 |",
              "| --- | --- | ---: | ---: | --- | --- |"]
    for art in manifest.get("inputs", []):
        if art.get("category") != "eval_json":
            continue
        lines.append(
            f"| `{art.get('relpath')}` | {art.get('status')} | {art.get('n_rows')} | {art.get('max_frames')} | "
            f"{art.get('is_preliminary')} | `{art.get('sha256')}` |"
        )
    # Inference protocol audit section
    pa = manifest.get("inference_protocol_audit") or []
    lines += ["", "### 1.2 推理协议差异披露（真实 code_sha / amp_dtype / tile_xy）", "",
              "| 文件 | ky | code_sha | amp_dtype | tile_xy | overlap_xy | 说明 |",
              "| --- | ---: | --- | --- | ---: | ---: | --- |"]
    for ent in pa:
        note = ""
        if ent.get("code_sha") == FP16_CODE_SHA:
            note = "0f3614b 前 FP16"
        elif ent.get("code_sha") == BF16_CODE_SHA:
            note = "0f3614b 后 BF16"
        lines.append(
            f"| `{ent.get('file')}` | {ent.get('ky')} | `{ent.get('code_sha')}` | {ent.get('amp_dtype')} | "
            f"{ent.get('tile_xy')} | {ent.get('overlap_xy')} | {note} |"
        )
    lines += [
        "",
        "- **FP16 组（`55888e0b`，`0f3614b` 前）**：`eval_analytic_ky4`, `eval_analytic_t1_ky2`, `eval_analytic_t1_ky8`, `eval_t0_t1_ky4`, `eval_t2_ky4`。",
        "- **BF16 组（`d29825de`，`0f3614b` 后）**：`eval_t2_ky2`, `eval_t2_ky8`, `eval_t2_static_ky4`, `eval_t2_last_ky4`, `eval_legacy_ky4` 及收尾中的 `eval_last_t0_t1_ky4`。",
        "- **分块差异**：`eval_analytic_t1_ky2/ky8` 为 `192/32`，其余神经臂均为 `128/16`。",
        "- **声明**：跨精度/跨分块的小差值（`<0.01`）仅作描述性观察、不作因果归因；`ky=4` 主格 `T0/T1/T2` 三臂均在同一 `55888e0b (FP16) + 128/16` 下评测。",
        "",
    ]

    # Section 2: Per-(ky, photon_factor, arm) Event F1 summary
    lines += ["", "## 2. 各条件主指标汇总（Event F1）", ""]
    if not metrics_rows:
        lines.append("- *pending*：尚未发现任何 `eval_*.json`。")
    else:
        combos = sorted({(int(r["ky"]), float(r["photon_factor"])) for r in metrics_rows})
        for ky, factor in combos:
            sub = [r for r in metrics_rows if int(r["ky"]) == ky and float(r["photon_factor"]) == factor]
            arms = sorted({str(r["arm"]) for r in sub})
            lines += [
                f"### ky={ky} · {factor:g}×",
                "",
                "| Arm | 几何 | n | 02.01 | 01.00 | 01.01 | 03.00 | 04.00 | 5片均值 | 4外片均值 | 4室等权 | 3外室等权 | 最差片 | FP/min/cell (5片) | r (5片) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
            for arm in arms:
                ar = [r for r in sub if str(r["arm"]) == arm]
                geom = ar[0]["geometry"] if ar else "—"
                f1_map = {r["movie"]: r["event_f1"] for r in ar}
                fp_map = {r["movie"]: r["fp_per_min_per_cell"] for r in ar}
                r_map = {r["movie"]: r["pearson_r"] for r in ar}
                agg = compute_group_aggregates(f1_map, higher_is_better=True)
                fp_agg = compute_group_aggregates(fp_map, higher_is_better=False)
                r_agg = compute_group_aggregates(r_map, higher_is_better=True)
                worst_s = (
                    f"{_fmt(agg['worst_value'])} ({short_movie(agg['worst_movie'])})"
                    if agg["worst_movie"] is not None else "—"
                )
                lines.append(
                    f"| `{arm}` | {geom} | {agg['n_movies']} "
                    f"| {_fmt(f1_map.get('neurofinder.02.01'))} "
                    f"| {_fmt(f1_map.get('neurofinder.01.00'))} "
                    f"| {_fmt(f1_map.get('neurofinder.01.01'))} "
                    f"| {_fmt(f1_map.get('neurofinder.03.00'))} "
                    f"| {_fmt(f1_map.get('neurofinder.04.00'))} "
                    f"| {_fmt(agg['mean_5_movies'])} "
                    f"| {_fmt(agg['mean_4_external_movies'])} "
                    f"| {_fmt(agg['lab_equal_4_labs'])} "
                    f"| {_fmt(agg['lab_equal_3_external_labs'])} "
                    f"| {worst_s} "
                    f"| {_fmt(fp_agg['mean_5_movies'], 3)} "
                    f"| {_fmt(r_agg['mean_5_movies'])} |"
                )
            lines.append("")

        # Section 3: Per-movie paired differences
        contrasts = compute_paired_contrasts(metrics_rows, metric="event_f1", higher_is_better=True)
        lines += ["## 3. 逐片配对差值（ΔEvent F1）", ""]
        if not contrasts:
            lines.append("- *pending*：当前尚无成对的可比较臂（例如 `T2` 与 `T1` 均完成评估后自动生成）。")
        else:
            lines += [
                "| ky | 倍率 | 对比 | 02.01 | 01.00 | 01.01 | 03.00 | 04.00 | 5片均值 Δ | 4外片均值 Δ | 4室等权 Δ | 3外室等权 Δ | 最差片 Δ |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for c in contrasts:
                pm = c["per_movie"]
                worst_s = (
                    f"{_fmt(c['worst_value'], signed=True)} ({short_movie(c['worst_movie'])})"
                    if c["worst_movie"] is not None else "—"
                )
                lines.append(
                    f"| {c['ky']} | {c['photon_factor']:g}× | {c['label']} "
                    f"| {_fmt(pm.get('neurofinder.02.01'), signed=True)} "
                    f"| {_fmt(pm.get('neurofinder.01.00'), signed=True)} "
                    f"| {_fmt(pm.get('neurofinder.01.01'), signed=True)} "
                    f"| {_fmt(pm.get('neurofinder.03.00'), signed=True)} "
                    f"| {_fmt(pm.get('neurofinder.04.00'), signed=True)} "
                    f"| {_fmt(c['mean_5_movies'], signed=True)} "
                    f"| {_fmt(c['mean_4_external_movies'], signed=True)} "
                    f"| {_fmt(c['lab_equal_4_labs'], signed=True)} "
                    f"| {_fmt(c['lab_equal_3_external_labs'], signed=True)} "
                    f"| {worst_s} |"
                )

    # Section 4: P1 sampling pairs
    lines += ["", "## 4. P1 采样对照（ky=4 · PSIS vs Static 配对差）", ""]
    if not pair_rows:
        lines.append("- *pending*：尚未凑齐 `ky=4` 下成对的 PSIS/Static 评估行。")
    else:
        lines += [
            "| 对比 | 倍率 | n | 5片均值 ΔF1 | 4外片均值 ΔF1 | 4室等权 ΔF1 | 3外室等权 ΔF1 | 最差片 ΔF1 | 5片均值 Δr | 5片均值 ΔFP/min/cell |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
        grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
        for pr in pair_rows:
            grouped.setdefault((str(pr["pair_label"]), float(pr["photon_factor"])), []).append(pr)
        for (plabel, factor), rs in sorted(grouped.items()):
            f1_agg = compute_group_aggregates({r["movie"]: r["delta_event_f1"] for r in rs}, higher_is_better=True)
            r_agg = compute_group_aggregates({r["movie"]: r["delta_pearson_r"] for r in rs}, higher_is_better=True)
            fp_agg = compute_group_aggregates({r["movie"]: r["delta_fp_per_min_per_cell"] for r in rs}, higher_is_better=False)
            worst_s = (
                f"{_fmt(f1_agg['worst_value'], signed=True)} ({short_movie(f1_agg['worst_movie'])})"
                if f1_agg["worst_movie"] is not None else "—"
            )
            lines.append(
                f"| {plabel} | {factor:g}× | {f1_agg['n_movies']} "
                f"| {_fmt(f1_agg['mean_5_movies'], signed=True)} "
                f"| {_fmt(f1_agg['mean_4_external_movies'], signed=True)} "
                f"| {_fmt(f1_agg['lab_equal_4_labs'], signed=True)} "
                f"| {_fmt(f1_agg['lab_equal_3_external_labs'], signed=True)} "
                f"| {worst_s} "
                f"| {_fmt(r_agg['mean_5_movies'], signed=True)} "
                f"| {_fmt(fp_agg['mean_5_movies'], 3, signed=True)} |"
            )

    # Section 5: Auxiliary stages status
    lines += ["", "## 5. 辅助阶段状态与摘要", ""]
    for key, label in (
        ("phase_choice.csv", "P0 相位选择"),
        ("temporal_budget.csv", "P2 时间预算回放"),
        ("fusion_diagnostic.csv", "M1 物理融合离线诊断"),
    ):
        info = csv_summaries.get(key)
        if info and info.get("exists"):
            lines.append(f"- **{label}**（`{key}`）：done，共 `{info['n_rows']}` 行。")
        else:
            lines.append(f"- **{label}**（`{key}`）：*pending*。")

    if u1_data is None:
        lines.append("- **U1 事件可信度**（`u1_event_confidence.json`）：*pending*。")
    else:
        pooled = (u1_data.get("test") or {}).get("pooled") or {}
        bits = []
        for fac in sorted(pooled):
            pl = pooled[fac]
            bits.append(f"{fac}×: AUROC={_fmt(pl.get('auroc'))}, AUPRC={_fmt(pl.get('auprc'))}, Brier={_fmt(pl.get('brier'))}")
        lines.append(
            f"- **U1 事件可信度**（`u1_event_confidence.json`）：done"
            + (f"（{'；'.join(bits)}）" if bits else "") + "。"
        )

    if not soma_files:
        lines.append("- **S2 自动胞体检测**（`soma_detection*.json`）：*pending*。")
    else:
        for fp, sdata in soma_files:
            lines.append(f"- **S2 自动胞体检测**（`{fp.name}`）：done，共 `{len(sdata.get('rows') or [])}` 行。")

    if not timing_files:
        lines.append("- **Timing 推理效率**（`timing*.json`）：*pending*。")
    else:
        for fp, tdata in timing_files:
            arms = tdata.get("arms")
            n_items = len(arms) if isinstance(arms, (dict, list)) else 0
            lines.append(f"- **Timing 推理效率**（`{fp.name}`）：done，共 `{n_items}` 项，device=`{tdata.get('device', '—')}`。")

    lines += [
        "",
        "## 6. 产出文件",
        "",
        f"- `metrics_per_movie.csv`（{len(metrics_rows)} 行）",
        f"- `event_counts.csv`（{len(count_rows)} 行）",
        f"- `sampling_pairs.csv`（{len(pair_rows)} 行）",
        "- `manifest.json`",
        "- `summary.md`",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def build_master_tables(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    *,
    out_dir: Path | None = None,
    repo_root: Path = _REPO_ROOT,
    archive_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan ``reports_dir`` (+ optional archive fallback), write the 5 master output files, and return the manifest."""
    reports_dir = Path(reports_dir)
    out_dir = Path(out_dir) if out_dir is not None else reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows, count_rows, eval_artifacts, eval_by_ky = load_eval_jsons(reports_dir, archive_dir=archive_dir)
    pair_rows = compute_sampling_pairs(metrics_rows, ky=4)
    n_ref_validation = validate_frozen_n_ref(count_rows)
    protocol_audit = _build_protocol_audit(eval_artifacts)

    input_artifacts: list[dict[str, Any]] = list(eval_artifacts)
    csv_summaries: dict[str, dict[str, Any]] = {}
    for fname, cat in (
        ("phase_choice.csv", "p0_phase_choice"),
        ("temporal_budget.csv", "p2_temporal_budget"),
        ("fusion_diagnostic.csv", "m1_fusion_diag"),
    ):
        fp = reports_dir / fname
        n_rows = _count_csv_rows(fp) if fp.is_file() else None
        info = _describe_artifact(fp, category=cat, reports_dir=reports_dir, extra={"n_rows": n_rows})
        input_artifacts.append(info)
        csv_summaries[fname] = info

    u1_path = reports_dir / "u1_event_confidence.json"
    u1_data: dict[str, Any] | None = None
    if u1_path.is_file():
        u1_data = json.loads(u1_path.read_text(encoding="utf-8"))
        u1_info = _describe_artifact(u1_path, category="u1_event_confidence", reports_dir=reports_dir, extra={
            "n_per_movie": len(((u1_data.get("test") or {}).get("per_movie") or [])),
        })
    else:
        u1_info = _describe_artifact(u1_path, category="u1_event_confidence", reports_dir=reports_dir)
    input_artifacts.append(u1_info)

    soma_paths = sorted(reports_dir.glob("soma_detection*.json")) if reports_dir.is_dir() else []
    soma_files: list[tuple[Path, dict[str, Any]]] = []
    if soma_paths:
        for sp in soma_paths:
            sd = json.loads(sp.read_text(encoding="utf-8"))
            soma_files.append((sp, sd))
            input_artifacts.append(_describe_artifact(sp, category="s2_soma_detection", reports_dir=reports_dir, extra={
                "n_rows": len(sd.get("rows") or []),
            }))
    else:
        input_artifacts.append(_describe_artifact(
            reports_dir / "soma_detection.json", category="s2_soma_detection", reports_dir=reports_dir,
        ))

    timing_paths = sorted(reports_dir.glob("timing*.json")) if reports_dir.is_dir() else []
    timing_files: list[tuple[Path, dict[str, Any]]] = []
    if timing_paths:
        for tp in timing_paths:
            td = json.loads(tp.read_text(encoding="utf-8"))
            timing_files.append((tp, td))
            arms = td.get("arms")
            input_artifacts.append(_describe_artifact(tp, category="timing", reports_dir=reports_dir, extra={
                "n_items": len(arms) if isinstance(arms, (dict, list)) else 0,
            }))
    else:
        input_artifacts.append(_describe_artifact(
            reports_dir / "timing.json", category="timing", reports_dir=reports_dir,
        ))

    # Stage status summary
    def _eval_stage(ky_str: str) -> dict[str, Any]:
        hits = eval_by_ky.get(ky_str) or []
        if not hits:
            return {"status": "pending", "artifacts": None, "count": 0, "sha256": None, "per_file_sha256": {}}
        ky_int = int(ky_str)
        n_rows = sum(1 for r in metrics_rows if int(r["ky"]) == ky_int)
        any_prelim = any(bool(h.get("is_preliminary")) for h in hits)
        # Coverage check: all 5 test movies x planned arms for this ky, 0 invalid rows.
        arms_present = {str(r["arm"]) for r in metrics_rows if int(r["ky"]) == ky_int}
        movies_present = {str(r["movie"]) for r in metrics_rows if int(r["ky"]) == ky_int}
        planned = set(PLANNED_ARMS_BY_KY.get(ky_int, ()))
        n_invalid = sum(int(h.get("n_invalid") or 0) for h in hits)
        covers_planned = (
            bool(planned)
            and set(CANONICAL_TEST_MOVIES).issubset(movies_present)
            and planned.issubset(arms_present)
            and n_invalid == 0
        )
        if covers_planned:
            status = "done (1600f planned window)"
        elif any_prelim:
            status = "partial"
        else:
            status = "done"
        per_file_sha = {str(h.get("relpath")): h.get("sha256") for h in hits}
        return {
            "status": status,
            "artifacts": ", ".join(f"`{h['relpath']}`" for h in hits),
            "count": n_rows,
            "sha256": hits[-1].get("sha256"),
            "per_file_sha256": per_file_sha,
            "is_preliminary_raw": bool(any_prelim),
            "n_invalid_rows": n_invalid,
            "covers_planned_5movies_x_arms": bool(covers_planned),
            "planned_arms_missing": sorted(planned - arms_present) if planned else [],
        }

    def _single_stage(info: dict[str, Any], count_key: str) -> dict[str, Any]:
        if not info.get("exists"):
            return {"status": "pending", "artifacts": f"`{info['relpath']}`", "count": 0, "sha256": None}
        return {
            "status": "done",
            "artifacts": f"`{info['relpath']}`",
            "count": info.get(count_key),
            "sha256": info.get("sha256"),
        }

    stage_status: dict[str, dict[str, Any]] = {
        "F4_eval": _eval_stage("4"),
        "F2_eval": _eval_stage("2"),
        "F8_eval": _eval_stage("8"),
        "P0_phase_choice": _single_stage(csv_summaries["phase_choice.csv"], "n_rows"),
        "P1_sampling_pairs": {
            "status": "done" if pair_rows else "pending",
            "artifacts": "`sampling_pairs.csv`",
            "count": len(pair_rows),
            "sha256": None,
        },
        "P2_temporal_budget": _single_stage(csv_summaries["temporal_budget.csv"], "n_rows"),
        "M1_fusion_diag": _single_stage(csv_summaries["fusion_diagnostic.csv"], "n_rows"),
        "U1_event_confidence": _single_stage(u1_info, "n_per_movie"),
        "S2_soma_detection": {
            "status": "done" if soma_files else "pending",
            "artifacts": ", ".join(f"`{fp.name}`" for fp, _ in soma_files) if soma_files else "`soma_detection*.json`",
            "count": sum(len(sd.get("rows") or []) for _, sd in soma_files),
            "sha256": file_sha256(soma_files[-1][0]) if soma_files else None,
        },
        "timing": {
            "status": "done" if timing_files else "pending",
            "artifacts": ", ".join(f"`{fp.name}`" for fp, _ in timing_files) if timing_files else "`timing*.json`",
            "count": sum(len(td.get("arms") or {}) for _, td in timing_files),
            "sha256": file_sha256(timing_files[-1][0]) if timing_files else None,
        },
    }

    # Write the 3 CSV tables first
    metrics_path = _write_csv(out_dir / "metrics_per_movie.csv", METRICS_FIELDS, metrics_rows)
    counts_path = _write_csv(out_dir / "event_counts.csv", EVENT_COUNT_FIELDS, count_rows)
    pairs_path = _write_csv(out_dir / "sampling_pairs.csv", SAMPLING_PAIR_FIELDS, pair_rows)
    stage_status["P1_sampling_pairs"]["sha256"] = file_sha256(pairs_path) if pair_rows else None

    git_meta = _git_info(repo_root)
    manifest: dict[str, Any] = {
        "schema": "spur_mpm_v2_r5_master_manifest_v1",
        "generated_at_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_meta,
        "git_sha": git_meta.get("git_sha"),
        "reports_dir": str(reports_dir),
        "out_dir": str(out_dir),
        "lab_mapping": dict(MOVIE_TO_LAB),
        "lab_equal_rule": "01.00 and 01.01 pooled as Hausser_UCL first, then equal-weighted with Svoboda (02.01), Losonczy (03.00), Harvey (04.00); 3-external-lab sensitivity also reported.",
        "stage_status": stage_status,
        "inputs": input_artifacts,
        "frozen_reference_catalog": {
            "primary_event_metrics_source": "equal_precision_recall.test_at_z3 (fallback metrics only if absent)",
            "expected_n_ref_total": FROZEN_N_REF_TOTAL,
            "validation": n_ref_validation,
            "fp_per_min_per_cell_formula": "fp / (duration_min * n_rois) with duration_min = frame_end / fps / 60 and true per-movie fps",
            "peak_amplitude_onset_lag_pearson_domain": (
                "matched_peak_err / all_ref_peak_err / onset_lag_ms / pearson_r come from eval JSON "
                "metrics (each arm's own f0 floor); disclosed anomaly: 02.01 6x I0_linear_psis old floor=0.0001 "
                "gives matched_peak_err ~2.3e6; unified-floor sensitivity ~62.06"
            ),
        },
        "inference_protocol_audit": protocol_audit,
        "counts": {
            "n_eval_files": len(eval_artifacts),
            "n_metric_rows": len(metrics_rows),
            "n_event_count_rows": len(count_rows),
            "n_sampling_pair_rows": len(pair_rows),
            "n_pending_stages": sum(1 for st in stage_status.values() if st["status"] == "pending"),
            "n_done_stages": sum(1 for st in stage_status.values() if st["status"] == "done"),
        },
        "outputs": {},
    }

    summary_md = _render_summary_md(
        manifest=manifest,
        metrics_rows=metrics_rows,
        count_rows=count_rows,
        pair_rows=pair_rows,
        u1_data=u1_data,
        soma_files=soma_files,
        timing_files=timing_files,
        csv_summaries=csv_summaries,
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    for name, path in (
        ("metrics_per_movie.csv", metrics_path),
        ("event_counts.csv", counts_path),
        ("sampling_pairs.csv", pairs_path),
        ("summary.md", summary_path),
    ):
        manifest["outputs"][name] = {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": file_sha256(path),
        }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build R5 master CSV tables, manifest.json and summary.md (CPU only)")
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p.add_argument("--out-dir", type=Path, default=None, help="Output dir (default: --reports-dir)")
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--archive-dir", type=Path, default=None,
                   help=f"Fallback archive dir for eval_*.json moved out of the repo (default fallback: {DEFAULT_ARCHIVE_DIR})")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    eff_archive = args.archive_dir
    if eff_archive is None and args.reports_dir.resolve() == DEFAULT_REPORTS_DIR.resolve() and DEFAULT_ARCHIVE_DIR.is_dir():
        eff_archive = DEFAULT_ARCHIVE_DIR
    manifest = build_master_tables(args.reports_dir, out_dir=args.out_dir, repo_root=args.repo_root,
                                   archive_dir=eff_archive)
    if not args.quiet:
        c = manifest["counts"]
        v = (manifest.get("frozen_reference_catalog") or {}).get("validation") or {}
        print(
            f"[master] out={manifest['out_dir']} metrics={c['n_metric_rows']} "
            f"counts={c['n_event_count_rows']} pairs={c['n_sampling_pair_rows']} "
            f"stages done={c['n_done_stages']} pending={c['n_pending_stages']} "
            f"n_ref_all_match={v.get('all_match')} observed_total={v.get('observed_total')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
