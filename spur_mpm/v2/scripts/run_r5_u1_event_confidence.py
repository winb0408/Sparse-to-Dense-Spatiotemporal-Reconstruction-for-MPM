"""R5 U1: predicted-event trust / selective-filtering on the frozen F4 prediction cache.

Scientific question
-------------------
Can a predicted calcium event be assigned a trustworthy risk score from
DEPLOYMENT-ONLY quantities (no photon-factor label, no dense reference, no
test truth), so that removing the highest-risk 10/20/30 % of predicted events
improves the remaining event precision without destroying recall?

Protocol
--------
* **Calibration (fit) data**: Neurofinder ``00.08`` calibration segment
  ``[1700, 3336)`` ONLY, exported by ``eval_neurofinder_phase2.py
  --dump-calib-events`` (predicted-event features + reference-catalog match
  labels on that segment).  One single cross-magnification regularized
  logistic regression is fitted on the pooled calibration segment; the photon
  factor label is never a feature and test truth is never touched.
* **Features** (all deployment-only): ``peak_z`` (detected peak amplitude /
  robust noise σ of the predicted ΔF/F trace), ``f0_brightness`` (predicted
  ROI baseline physical brightness), ``blind_alpha`` (blind observation noise
  estimate), ``win_hit_support`` (fraction of ROI pixels observed in the ±2
  frame event window), ``roi_sigma_width`` (ROI waveform predictive σ in ΔF/F
  units from the model variance head).
* **Test**: the 5 S1 test movies at 1× and 6× separately.  Per movie and
  pooled: AUROC / AUPRC of the calibrated probability, Brier score vs a
  constant base-rate predictor (calibration prevalence, no test truth), binned
  reliability.  Removing the highest-risk 0/10/20/30 % predicted events:
  remaining false-positive rate, retained true-positive fraction, and recall
  against ALL frozen reference events.  Same selective curves for trust
  rankings using only ``peak_height``, ``brightness`` or ``random``.
* Missed reference peaks are stratified by direct observation support
  (whether any ROI pixel is observed in ±2 frames of the reference peak).

The output is a risk-ordering diagnostic: if only the ranking improves, the
report says "risk-ranking hint", not "calibrated event probability".

Outputs: ``reports/v2/r5_20261225/u1_event_confidence.{json,csv,md}`` (written
with ``--write-final``).  Pure CPU, no GPU touched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
DEFAULT_PRED_DIR = Path("/ssd2/wjb/SSD2_PLACEHOLDER")  # replaced below
DEFAULT_PRED_DIR = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_pred_cache_20261225/ky4")
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "v2" / "r5_20261225"
DEFAULT_RECORDS = DEFAULT_CACHE_V2 / "splits" / "neurofinder_records.json"
DEFAULT_SPLIT = DEFAULT_CACHE_V2 / "splits" / "neurofinder_s1_crosslab.json"
DEV_MOVIE = "neurofinder.00.08"
KY = 4
FACTORS = (1.0, 6.0)
CALIB_START = 1700
CALIB_END = 3336
DEFAULT_TEST_ARM = "r5_t2_full"
DEFAULT_CALIB_ARM = "r5_t2_full"

# Canonical feature names (deployment-only) -> key in the eval export.
FEATURE_KEYS = {
    "peak_z": "ev_peak_z",
    "f0_brightness": "ev_f0_brightness",
    "blind_alpha": "ev_blind_alpha",
    "win_hit_support": "ev_win_hit_support",
    "roi_sigma_width": "ev_roi_sigma_dff",
}
FEATURE_NAMES = tuple(FEATURE_KEYS.keys())
REMOVAL_FRACTIONS = (0.0, 0.10, 0.20, 0.30)
RANDOM_SEED = 20261225
BRIER_MODES = ("calibrated", "constant_base_rate")
COMPARE_RANKERS = ("calibrated", "peak_height", "brightness", "random")


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------
def test_cache_path(pred_dir: Path, sample_id: str, factor: float, arm: str, ky: int = KY) -> Path:
    return Path(pred_dir) / f"{sample_id}__{factor:g}__ky{ky}__{arm}.npz"


def calib_cache_path(pred_dir: Path, sample_id: str, factor: float, arm: str,
                     split: str = "calib", ky: int = KY) -> Path:
    return Path(pred_dir) / "val_events" / f"{sample_id}__{split}__{factor:g}__ky{ky}__{arm}.npz"


def _load_entry(path: Path) -> dict[str, Any] | None:
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _extract_events(entry: dict[str, Any]) -> dict[str, Any]:
    """Extract predicted-event features/labels + reference-event support arrays."""
    n = int(np.asarray(entry["ev_roi"]).size) if "ev_roi" in entry else 0
    feats: dict[str, np.ndarray] = {}
    for name, key in FEATURE_KEYS.items():
        if key not in entry:
            raise KeyError(f"event export missing feature array {key!r}")
        feats[name] = np.asarray(entry[key], dtype=np.float64).reshape(-1)
    y = np.asarray(entry["ev_matched"], dtype=bool).reshape(-1) if "ev_matched" in entry else np.zeros(n, dtype=bool)
    ev_peak_amp = np.asarray(entry.get("ev_peak_amp", np.full(n, np.nan)), dtype=np.float64).reshape(-1)
    ev_peak_height_z = np.asarray(entry.get("ev_peak_height_z", np.full(n, np.nan)), dtype=np.float64).reshape(-1)
    ev_roi = np.asarray(entry.get("ev_roi", np.zeros(n, dtype=np.int64)), dtype=np.int64).reshape(-1)
    ev_frame = np.asarray(entry.get("ev_frame", np.zeros(n, dtype=np.int64)), dtype=np.int64).reshape(-1)
    for k in list(feats):
        if feats[k].size != n:
            raise ValueError(f"feature {k} length {feats[k].size} != n_events {n}")
    out = {
        "n_events": n,
        "features": feats,
        "y": y,
        "peak_height": ev_peak_amp,
        "peak_height_z": ev_peak_height_z,
        "ev_roi": ev_roi,
        "ev_frame": ev_frame,
    }
    if "ref_roi" in entry:
        out["ref_roi"] = np.asarray(entry["ref_roi"], dtype=np.int64).reshape(-1)
        out["ref_frame"] = np.asarray(entry["ref_frame"], dtype=np.int64).reshape(-1)
        out["ref_matched"] = np.asarray(entry["ref_matched"], dtype=bool).reshape(-1)
        out["ref_direct_hit_window2"] = np.asarray(entry["ref_direct_hit_window2"], dtype=bool).reshape(-1)
        out["ref_win_hit_support"] = np.asarray(entry["ref_win_hit_support"], dtype=np.float64).reshape(-1)
    return out


# ---------------------------------------------------------------------------
# Regularized logistic regression (scipy L-BFGS-B, no sklearn dependency)
# ---------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """L2-regularized logistic regression on standardized features.

    Minimises ``mean(logloss) + 0.5*l2*||w||^2`` (intercept unpenalized).
    Returns ``{"coef", "intercept", "mean", "std", "l2", "converged", ...}``.
    ``coef`` and ``intercept`` act on STANDARDIZED features; ``predict`` does the
    standardization internally from ``mean/std``.
    """
    from scipy.optimize import minimize

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, d = X.shape
    if n == 0:
        raise ValueError("fit_logistic: empty X")
    mean = np.nanmean(X, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(X, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    Xs = np.where(np.isfinite(X), (X - mean) / std, 0.0)
    y = np.where(np.isfinite(y), y, 0.0)

    def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[1:]
        b = params[0]
        logits = Xs @ w + b
        # stable logistic loss: log(1+exp(z)) - y*z
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.5 * float(l2) * float(np.dot(w, w))
        p = _sigmoid(logits)
        diff = p - y
        gw = (Xs.T @ diff) / n + float(l2) * w
        gb = float(np.mean(diff))
        grad = np.concatenate([[gb], gw])
        return float(loss), grad

    x0 = np.zeros(d + 1, dtype=np.float64)
    base = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    x0[0] = math.log(base / (1.0 - base))
    res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": int(max_iter), "ftol": float(tol), "gtol": float(tol)})
    params = res.x
    return {
        "coef": params[1:].astype(np.float64),
        "intercept": float(params[0]),
        "mean": mean.astype(np.float64),
        "std": std.astype(np.float64),
        "l2": float(l2),
        "n": int(n),
        "n_pos": int(np.sum(y > 0.5)),
        "n_neg": int(np.sum(y <= 0.5)),
        "converged": bool(res.success),
        "final_loss": float(res.fun),
        "n_iter": int(getattr(res, "nit", -1)),
        "objective": "mean(logloss) + 0.5*l2*||w||^2, intercept unpenalized",
    }


def predict_logistic(cal: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Xs = np.where(np.isfinite(X), (X - cal["mean"]) / cal["std"], 0.0)
    return _sigmoid(Xs @ cal["coef"] + cal["intercept"])


def calibrator_to_dict(cal: dict[str, Any]) -> dict[str, Any]:
    return {
        "feature_names": list(FEATURE_NAMES),
        "coef": [float(v) for v in cal["coef"]],
        "intercept": float(cal["intercept"]),
        "mean": [float(v) for v in cal["mean"]],
        "std": [float(v) for v in cal["std"]],
        "l2": float(cal["l2"]),
        "n": int(cal["n"]), "n_pos": int(cal["n_pos"]), "n_neg": int(cal["n_neg"]),
        "converged": bool(cal["converged"]),
        "final_loss": float(cal["final_loss"]),
        "n_iter": int(cal["n_iter"]),
        "objective": cal["objective"],
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def auroc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Mann-Whitney AUROC with average ranks for ties."""
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    # average ranks for ties
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Step-wise average precision (non-interpolated AUPRC, ties handled conservatively)."""
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos = int(np.sum(y))
    if n_pos == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    tp_cum = np.cumsum(y_sorted)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    precision = tp_cum / ranks
    return float(np.sum(precision * y_sorted) / n_pos)


def brier_score(y_true: np.ndarray, prob: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(prob, dtype=np.float64).ravel()
    if y.size == 0:
        return None
    return float(np.mean((p - y) ** 2))


def reliability_bins(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    """Equal-frequency reliability diagram (deterministic)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(prob, dtype=np.float64).ravel()
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    if y.size == 0:
        return []
    order = np.argsort(p, kind="mergesort")
    y, p = y[order], p[order]
    edges = np.linspace(0, y.size, int(n_bins) + 1).round().astype(int)
    rows = []
    for b in range(int(n_bins)):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        yb, pb = y[lo:hi], p[lo:hi]
        rows.append({
            "bin": b,
            "count": int(hi - lo),
            "mean_predicted": float(np.mean(pb)),
            "empirical_positive_rate": float(np.mean(yb)),
            "gap": float(np.mean(pb) - np.mean(yb)),
        })
    return rows


def expected_calibration_error(bins: list[dict[str, Any]]) -> float | None:
    total = sum(int(b["count"]) for b in bins)
    if total <= 0:
        return None
    return float(sum(int(b["count"]) * abs(float(b["gap"])) for b in bins) / total)


# ---------------------------------------------------------------------------
# Selective rejection curves
# ---------------------------------------------------------------------------
def selective_curve(
    y_true: np.ndarray,
    trust_score: np.ndarray,
    n_ref_total: int,
    *,
    fractions: tuple[float, ...] = REMOVAL_FRACTIONS,
) -> list[dict[str, Any]]:
    """Remove the highest-risk (lowest-trust) predicted events at each fraction.

    ``trust_score`` higher = more trustworthy (kept first).  Ties are broken
    deterministically by original order.  Returns per-fraction:
    remaining false-positive rate, retained TP fraction (of total TP) and
    recall against all frozen reference events ``n_ref_total``.
    """
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(trust_score, dtype=np.float64).ravel()
    n = y.size
    n_tp_total = int(np.sum(y))
    n_fp_total = int(n - n_tp_total)
    # stable ordering: trust descending, original index ascending on ties
    order = np.lexsort((np.arange(n), -s))
    rows: list[dict[str, Any]] = []
    for frac in fractions:
        frac = float(frac)
        k_remove = int(round(frac * n)) if frac > 0 else 0
        k_keep = n - k_remove
        kept = order[:k_keep]
        yk = y[kept]
        tp = int(np.sum(yk))
        fp = int(yk.size - tp)
        rows.append({
            "removed_fraction": frac,
            "n_removed": int(k_remove),
            "n_remaining": int(k_keep),
            "remaining_fp_rate": float(fp / k_keep) if k_keep > 0 else None,
            "tp_retained_fraction": float(tp / n_tp_total) if n_tp_total > 0 else None,
            "recall_vs_all_ref": float(tp / int(n_ref_total)) if int(n_ref_total) > 0 else None,
            "remaining_tp": tp,
            "remaining_fp": fp,
            "total_tp": n_tp_total,
            "total_fp": n_fp_total,
        })
    return rows


def _random_scores(seed_tag: str) -> np.random.Generator:
    """Deterministic RNG keyed by a string digest (movie/factor)."""
    digest = hashlib.sha256(f"{RANDOM_SEED}:{seed_tag}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed)


def ranker_scores(ev: dict[str, Any], *, calibrated_prob: np.ndarray | None = None,
                  seed_tag: str) -> dict[str, np.ndarray]:
    """Trust scores (higher = kept) for every compared ranker."""
    n = int(ev["n_events"])
    out: dict[str, np.ndarray] = {}
    if calibrated_prob is not None:
        out["calibrated"] = np.asarray(calibrated_prob, dtype=np.float64)
    out["peak_height"] = np.asarray(ev["peak_height"], dtype=np.float64)
    out["brightness"] = np.asarray(ev["features"]["f0_brightness"], dtype=np.float64)
    out["random"] = _random_scores(seed_tag).random(n)
    return out


# ---------------------------------------------------------------------------
# Calibration fitting & stability
# ---------------------------------------------------------------------------
def load_calibration_events(
    pred_dir: Path,
    *,
    arm: str,
    ky: int = KY,
    factors: tuple[float, ...] = FACTORS,
    calib_start: int = CALIB_START,
    calib_end: int = CALIB_END,
    log: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the 00.08 calibration-segment predicted events for the given arm."""
    pieces: list[dict[str, Any]] = []
    per_factor: dict[str, dict[str, Any]] = {}
    for factor in factors:
        p = calib_cache_path(pred_dir, DEV_MOVIE, factor, arm, split="calib", ky=ky)
        entry = _load_entry(p)
        if entry is None:
            raise FileNotFoundError(
                f"missing 00.08 calib export for {arm} f={factor:g}x: {p}. "
                "Re-run eval_neurofinder_phase2.py with --dump-pred-dir ... --dump-calib-events."
            )
        f_start = int(np.asarray(entry.get("segment_frame_start", calib_start)).reshape(-1)[0])
        f_end = int(np.asarray(entry.get("segment_frame_end", calib_end)).reshape(-1)[0])
        if f_start < cur_start if (cur_start := int(calib_start)) else False:
            raise ValueError(f"calib export {p} starts at {f_start} < {calib_start}")
        ev = _extract_events(entry)
        ev["sample_id"] = DEV_MOVIE
        ev["photon_reduction"] = float(factor)
        ev["frame_start"] = f_start
        ev["frame_end"] = f_end
        ev["catalog_sha256"] = str(np.asarray(entry.get("catalog_sha256", "")).item())
        pieces.append(ev)
        per_factor[f"{factor:g}"] = {
            "n_events": int(ev["n_events"]),
            "n_pos": int(np.sum(ev["y"])),
            "n_neg": int(ev["n_events"] - np.sum(ev["y"])),
            "frame_start": f_start, "frame_end": f_end,
            "catalog_sha256": ev["catalog_sha256"],
        }
        if log:
            print(f"[U1] calib {DEV_MOVIE} {arm} f={factor:g}x [{f_start},{f_end}): "
                  f"n_events={ev['n_events']} pos={int(np.sum(ev['y']))} neg={int(ev['n_events'] - np.sum(ev['y']))}", flush=True)
    if not pieces:
        raise RuntimeError("no calibration events loaded")
    pooled = _concat_event_dicts(pieces)
    return pooled, {"per_factor": per_factor, "row_counts": {
        "n_events": int(pooled["n_events"]), "n_pos": int(np.sum(pooled["y"])),
        "n_neg": int(pooled["n_events"] - np.sum(pooled["y"])),
    }}


def _concat_event_dicts(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    n = int(sum(int(p["n_events"]) for p in pieces))
    features = {}
    for name in FEATURE_NAMES:
        features[name] = np.concatenate([p["features"][name] for p in pieces]) if n else np.zeros(0)
    out: dict[str, Any] = {
        "n_events": n,
        "features": features,
        "y": np.concatenate([p["y"] for p in pieces]).astype(bool) if n else np.zeros(0, dtype=bool),
        "peak_height": np.concatenate([p["peak_height"] for p in pieces]) if n else np.zeros(0),
        "peak_height_z": np.concatenate([p["peak_height_z"] for p in pieces]) if n else np.zeros(0),
        "ev_roi": np.concatenate([p["ev_roi"] for p in pieces]).astype(np.int64) if n else np.zeros(0, dtype=np.int64),
        "ev_frame": np.concatenate([p["ev_frame"] for p in pieces]).astype(np.int64) if n else np.zeros(0, dtype=np.int64),
        "sample_ids": [p.get("sample_id", "") for p in pieces],
    }
    if all("ref_matched" in p for p in pieces):
        out["ref_roi"] = np.concatenate([p["ref_roi"] for p in pieces]).astype(np.int64)
        out["ref_frame"] = np.concatenate([p["ref_frame"] for p in pieces]).astype(np.int64)
        out["ref_matched"] = np.concatenate([p["ref_matched"] for p in pieces]).astype(bool)
        out["ref_direct_hit_window2"] = np.concatenate([p["ref_direct_hit_window2"] for p in pieces]).astype(bool)
        out["ref_win_hit_support"] = np.concatenate([p["ref_win_hit_support"] for p in pieces]).astype(np.float64)
    return out


def _feature_matrix(ev: dict[str, Any]) -> np.ndarray:
    return np.stack([np.asarray(ev["features"][name], dtype=np.float64) for name in FEATURE_NAMES], axis=1)


def fit_calibrator(
    calib_ev: dict[str, Any],
    *,
    l2: float = 1.0,
    n_roi_blocks: int = 5,
) -> dict[str, Any]:
    """Fit the single pooled regularized logistic calibrator + ROI-block stability."""
    X = _feature_matrix(calib_ev)
    y = np.asarray(calib_ev["y"], dtype=bool)
    cal = fit_logistic(X, y, l2=float(l2))
    prob = predict_logistic(cal, X)
    cal_metrics = {
        "auroc": auroc(y, prob),
        "auprc": auprc(y, prob),
        "brier": brier_score(y.astype(float), prob),
        "brier_constant_base_rate": brier_score(y.astype(float), np.full_like(prob, float(np.mean(y)))) if y.size else None,
        "n_events": int(y.size),
        "n_pos": int(np.sum(y)),
        "n_neg": int(y.size - np.sum(y)),
        "prevalence": float(np.mean(y)) if y.size else None,
    }
    # ROI-block stability: split ROIs into contiguous blocks sorted by ROI id.
    roi = np.asarray(calib_ev["ev_roi"], dtype=np.int64)
    roi_blocks: list[dict[str, Any]] = []
    if roi.size and np.unique(roi).size >= 2:
        uniq = np.unique(roi)
        n_blocks = int(min(max(2, n_roi_blocks), uniq.size))
        blocks = np.array_split(uniq, n_blocks)
        coef_rows = []
        for bi, rois_b in enumerate(blocks):
            sel = np.isin(roi, rois_b)
            Xb, yb = X[sel], y[sel]
            pb = prob[sel]
            rec: dict[str, Any] = {
                "block": int(bi),
                "n_rois": int(rois_b.size),
                "roi_min": int(rois_b.min()), "roi_max": int(rois_b.max()),
                "n_events": int(yb.size),
                "n_pos": int(np.sum(yb)),
                "n_neg": int(yb.size - np.sum(yb)),
                "auroc": auroc(yb, pb),
            }
            if np.sum(yb) > 0 and np.sum(~yb) > 0:
                try:
                    cal_b = fit_logistic(Xb, yb, l2=float(l2))
                    rec["refit_coef"] = [float(v) for v in cal_b["coef"]]
                    rec["refit_intercept"] = float(cal_b["intercept"])
                    # leave-one-block-out evaluation on the HELD-OUT block
                    sel_out = ~sel
                    p_out = predict_logistic(cal_b, X[sel_out])
                    rec["heldout_auroc"] = auroc(y[sel_out], p_out)
                    coef_rows.append(cal_b["coef"])
                except Exception as exc:  # pragma: no cover - defensive
                    rec["refit_error"] = str(exc)
            roi_blocks.append(rec)
        if coef_rows:
            C = np.stack(coef_rows, axis=0)
            stability = {
                "n_blocks_refit": int(C.shape[0]),
                "coef_min": [float(v) for v in C.min(axis=0)],
                "coef_max": [float(v) for v in C.max(axis=0)],
                "coef_std": [float(v) for v in C.std(axis=0)],
                "max_abs_coef_std": float(np.max(C.std(axis=0))),
                "sign_consistent": [bool(np.all(C[:, j] >= 0) or np.all(C[:, j] <= 0)) for j in range(C.shape[1])],
            }
    else:
        stability = {"n_blocks_refit": 0, "note": "too few distinct ROIs for block stability"}
    return {
        "calibrator": cal,
        "calibrator_dict": calibrator_to_dict(cal),
        "calibration_metrics": cal_metrics,
        "roi_block_stability": {"blocks": roi_blocks, **stability},
    }


# ---------------------------------------------------------------------------
# Missed reference peak stratification
# ---------------------------------------------------------------------------
def stratify_missed_ref(ev: dict[str, Any]) -> dict[str, Any] | None:
    if "ref_matched" not in ev:
        return None
    matched = np.asarray(ev["ref_matched"], dtype=bool)
    direct = np.asarray(ev["ref_direct_hit_window2"], dtype=bool)
    support = np.asarray(ev["ref_win_hit_support"], dtype=np.float64)
    missed = ~matched
    n_ref = int(matched.size)
    n_missed = int(np.sum(missed))
    out: dict[str, Any] = {
        "n_ref_events": n_ref,
        "n_missed": n_missed,
        "missed_fraction": float(n_missed / n_ref) if n_ref else None,
        "strata": {
            "direct_hit_window2": {
                "n_ref": int(np.sum(direct)),
                "n_missed": int(np.sum(missed & direct)),
                "missed_fraction": float(np.sum(missed & direct) / max(int(np.sum(direct)), 1)),
                "share_of_missed": float(np.sum(missed & direct) / max(n_missed, 1)),
            },
            "no_direct_hit_window2": {
                "n_ref": int(np.sum(~direct)),
                "n_missed": int(np.sum(missed & ~direct)),
                "missed_fraction": float(np.sum(missed & ~direct) / max(int(np.sum(~direct)), 1)),
                "share_of_missed": float(np.sum(missed & ~direct) / max(n_missed, 1)),
            },
        },
    }
    # quartile bins of the ±2-frame observed-pixel fraction
    if n_ref:
        qs = np.unique(np.quantile(support, [0.0, 0.25, 0.5, 0.75, 1.0]))
        bins = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            if hi <= lo:
                continue
            sel = (support >= lo) & (support <= hi) if hi == qs[-1] else (support >= lo) & (support < hi)
            nb = int(np.sum(sel))
            if nb == 0:
                continue
            bins.append({
                "support_lo": float(lo), "support_hi": float(hi),
                "n_ref": nb, "n_missed": int(np.sum(missed & sel)),
                "missed_fraction": float(np.sum(missed & sel) / nb),
            })
        out["support_bins"] = bins
    return out


# ---------------------------------------------------------------------------
# Test evaluation
# ---------------------------------------------------------------------------
def evaluate_test(
    pred_dir: Path,
    calibrator: dict[str, Any],
    *,
    test_ids: list[str],
    arm: str,
    ky: int = KY,
    factors: tuple[float, ...] = FACTORS,
    base_rate: float,
    log: bool = True,
) -> dict[str, Any]:
    """Per-movie, per-factor and pooled test metrics for all compared rankers."""
    per_movie_rows: list[dict[str, Any]] = []
    pooled: dict[str, dict[str, Any]] = {}
    for factor in factors:
        pooled_parts: list[dict[str, Any]] = []
        for sample_id in test_ids:
            p = test_cache_path(pred_dir, sample_id, factor, arm, ky=ky)
            entry = _load_entry(p)
            if entry is None:
                if log:
                    print(f"[U1] skip {sample_id} f={factor:g}x: missing {p.name}", flush=True)
                continue
            ev = _extract_events(entry)
            X = _feature_matrix(ev)
            y = np.asarray(ev["y"], dtype=bool)
            prob = predict_logistic(calibrator, X)
            n_ref = int(np.asarray(ev.get("ref_matched", [])).size) if "ref_matched" in ev else int(np.sum(y))
            scores = ranker_scores(ev, calibrated_prob=prob, seed_tag=f"{sample_id}|{factor:g}|{arm}")
            metrics: dict[str, Any] = {
                "sample_id": sample_id,
                "tier": "same_lab_unseen" if sample_id == "neurofinder.02.01" else "external_lab",
                "arm": arm,
                "photon_reduction": float(factor),
                "n_events": int(ev["n_events"]),
                "n_pos": int(np.sum(y)),
                "n_neg": int(ev["n_events"] - np.sum(y)),
                "n_ref_events": n_ref,
                "test_prevalence": float(np.mean(y)) if y.size else None,
                "calibration_prevalence": float(base_rate),
                "auroc": auroc(y, prob),
                "auprc": auprc(y, prob),
                "brier": brier_score(y.astype(float), prob),
                "brier_constant_base_rate": brier_score(y.astype(float), np.full(y.size, float(base_rate))) if y.size else None,
                "reliability_bins": reliability_bins(y.astype(float), prob, n_bins=10),
                "ece": expected_calibration_error(reliability_bins(y.astype(float), prob, n_bins=10)),
                "selective": {},
                "missed_ref": stratify_missed_ref(ev),
            }
            metrics["auroc_constant"] = None
            metrics["selective"] = {name: selective_curve(y, sc, n_ref) for name, sc in scores.items()}
            per_movie_rows.append(metrics)
            pooled_parts.append({
                "y": y, "prob": prob, "n_ref": n_ref,
                "scores": scores, "sample_id": sample_id,
            })
            if log:
                sel = metrics["selective"]["calibrated"]
                r20 = sel[2]
                print(f"[U1] {sample_id} f={factor:g}x {arm}: n={ev['n_events']} pos={int(np.sum(y))} "
                      f"AUROC={metrics['auroc']:.3f} AUPRC={metrics['auprc']:.3f} "
                      f"Brier={metrics['brier']:.4f} (const={metrics['brier_constant_base_rate']:.4f}) "
                      f"FPR@20%={r20['remaining_fp_rate']:.3f} TPRet@20%={r20['tp_retained_fraction']:.3f}",
                      flush=True)
        if pooled_parts:
            y_all = np.concatenate([x["y"] for x in pooled_parts])
            p_all = np.concatenate([x["prob"] for x in pooled_parts])
            n_ref_all = int(sum(int(x["n_ref"]) for x in pooled_parts))
            sc_all = {name: np.concatenate([x["scores"][name] for x in pooled_parts])
                      for name in pooled_parts[0]["scores"]}
            pooled[f"{factor:g}"] = {
                "n_movies": len(pooled_parts),
                "n_events": int(y_all.size),
                "n_pos": int(np.sum(y_all)),
                "n_neg": int(y_all.size - np.sum(y_all)),
                "n_ref_events": n_ref_all,
                "test_prevalence": float(np.mean(y_all)) if y_all.size else None,
                "auroc": auroc(y_all, p_all),
                "auprc": auprc(y_all, p_all),
                "brier": brier_score(y_all.astype(float), p_all),
                "brier_constant_base_rate": brier_score(y_all.astype(float), np.full(y_all.size, float(base_rate))) if y_all.size else None,
                "reliability_bins": reliability_bins(y_all.astype(float), p_all, n_bins=10),
                "ece": expected_calibration_error(reliability_bins(y_all.astype(float), p_all, n_bins=10)),
                "selective": {name: selective_curve(y_all, sc, n_ref_all) for name, sc in sc_all.items()},
            }
    return {"per_movie": per_movie_rows, "pooled": pooled}


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
CSV_FIELDS = [
    "sample_id", "tier", "arm", "photon_reduction", "n_events", "n_pos", "n_neg", "n_ref_events",
    "auroc", "auprc", "brier", "brier_constant_base_rate", "ece",
    "ranker", "removed_fraction", "n_remaining", "remaining_fp_rate",
    "tp_retained_fraction", "recall_vs_all_ref",
]


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    try:
        if not np.isfinite(float(v)):
            return "—"
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def write_outputs(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "u1_event_confidence.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / "u1_event_confidence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in result["test"]["per_movie"]:
            for ranker, curve in row["selective"].items():
                for pt in curve:
                    w.writerow({
                        "sample_id": row["sample_id"], "tier": row["tier"], "arm": row["arm"],
                        "photon_reduction": row["photon_reduction"], "n_events": row["n_events"],
                        "n_pos": row["n_pos"], "n_neg": row["n_neg"], "n_ref_events": row["n_ref_events"],
                        "auroc": row["auroc"], "auprc": row["auprc"], "brier": row["brier"],
                        "brier_constant_base_rate": row["brier_constant_base_rate"], "ece": row["ece"],
                        "ranker": ranker, "removed_fraction": pt["removed_fraction"],
                        "n_remaining": pt["n_remaining"], "remaining_fp_rate": pt["remaining_fp_rate"],
                        "tp_retained_fraction": pt["tp_retained_fraction"],
                        "recall_vs_all_ref": pt["recall_vs_all_ref"],
                    })

    md: list[str] = [
        "# R5 U1 — 预测事件可信度与选择性剔除",
        "",
        "**定位**：风险排序提示（`event risk-ranking`），不把排序增益表述为“已校准事件概率”。"
        "校准器仅使用 5 个部署期可得特征，于 `00.08` 独立校准段 `[1700, 3336)` 拟合一次（跨倍率统一、"
        "不使用倍率标签、不使用测试真值）。",
        "",
        f"- 测试臂：`{result['test_arm']}`；校准臂：`{result['calib_arm']}`；几何：`ky={result['ky']}` PSIS。",
        f"- 校准段：`{result['calibration']['val_split']}`，总事件 {result['calibration']['row_counts']['n_events']}，"
        f"正例 {result['calibration']['row_counts']['n_pos']}，负例 {result['calibration']['row_counts']['n_neg']}。",
        "- 特征：" + "、".join(f"`{k}`" for k in FEATURE_NAMES) + "。",
        "",
        "## 1. 校准器（00.08 [1700, 3336) 拟合）",
        "",
        "| 特征 | 系数(标准化) | 均值 | 标准差 |",
        "| --- | ---: | ---: | ---: |",
    ]
    cd = result["calibration"]["calibrator"]
    for i, name in enumerate(FEATURE_NAMES):
        md.append(f"| `{name}` | {cd['coef'][i]:+.4f} | {cd['mean'][i]:.4g} | {cd['std'][i]:.4g} |")
    md.append(f"| intercept | {cd['intercept']:+.4f} | — | — |")
    cm = result["calibration"]["calibration_metrics"]
    md += [
        "",
        f"- L2={cd['l2']}，收敛={cd['converged']}；校准段 AUROC={_fmt(cm['auroc'])}，AUPRC={_fmt(cm['auprc'])}，"
        f"Brier={_fmt(cm['brier'])}（常数基线 {_fmt(cm['brier_constant_base_rate'])}），阳性率={_fmt(cm['prevalence'])}。",
        f"- ROI 分块稳定性：{result['calibration']['roi_block_stability'].get('n_blocks_refit', 0)} 块重拟合；"
        f"系数标准差最大值={_fmt(result['calibration']['roi_block_stability'].get('max_abs_coef_std'))}；"
        f"符号一致={result['calibration']['roi_block_stability'].get('sign_consistent')}。",
        "",
        "## 2. 测试片（1× 与 6× 分开）",
        "",
        "| 倍率 | 录像 | n事件 | n_ref | AUROC | AUPRC | Brier | 常数基线Brier | ECE |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(result["test"]["per_movie"], key=lambda r: (r["photon_reduction"], r["sample_id"])):
        md.append(
            f"| {row['photon_reduction']:g}× | {row['sample_id']} | {row['n_events']} | {row['n_ref_events']} | "
            f"{_fmt(row['auroc'])} | {_fmt(row['auprc'])} | {_fmt(row['brier'])} | "
            f"{_fmt(row['brier_constant_base_rate'])} | {_fmt(row['ece'])} |"
        )
    for fac, pl in sorted(result["test"]["pooled"].items()):
        md.append(
            f"| {fac}× 汇总 | 5片合并 | {pl['n_events']} | {pl['n_ref_events']} | {_fmt(pl['auroc'])} | "
            f"{_fmt(pl['auprc'])} | {_fmt(pl['brier'])} | {_fmt(pl['brier_constant_base_rate'])} | {_fmt(pl['ece'])} |"
        )
    md += [
        "",
        "## 3. 选择性剔除（5 片合并；移除最高风险 0/10/20/30%）",
        "",
        "| 倍率 | 排序器 | 移除比例 | 剩余误报率 | TP 保留比例 | 对全参考事件召回 |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for fac in sorted(result["test"]["pooled"]):
        pl = result["test"]["pooled"][fac]
        for ranker in COMPARE_RANKERS:
            for pt in pl["selective"].get(ranker, []):
                md.append(
                    f"| {fac}× | {ranker} | {int(round(pt['removed_fraction'] * 100))}% | "
                    f"{_fmt(pt['remaining_fp_rate'])} | {_fmt(pt['tp_retained_fraction'])} | "
                    f"{_fmt(pt['recall_vs_all_ref'])} |"
                )
    md += [
        "",
        "## 4. 遗漏参考峰按直接观测支持分层（5 片合并）",
        "",
        "| 倍率 | 分层 | n_ref | n_missed | 漏检率 | 占全部漏检比例 |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for fac, ms in sorted(result.get("missed_ref_pooled", result.get("test", {}).get("missed_ref_pooled", {})).items()):
        for sname in ("direct_hit_window2", "no_direct_hit_window2"):
            st = ms["strata"][sname]
            md.append(
                f"| {fac}× | {sname} | {st['n_ref']} | {st['n_missed']} | "
                f"{_fmt(st['missed_fraction'])} | {_fmt(st['share_of_missed'])} |"
            )
    md += [
        "",
        "## 5. 复现",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \\",
        f"  python3 spur_mpm/v2/scripts/run_r5_u1_event_confidence.py --pred-cache-dir {result['pred_cache_dir']} --write-final",
        "```",
        "",
    ]
    md_path = out_dir / "u1_event_confidence.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    return json_path, csv_path, md_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_u1(
    pred_dir: Path,
    *,
    test_arm: str = DEFAULT_TEST_ARM,
    calib_arm: str = DEFAULT_CALIB_ARM,
    ky: int = KY,
    records_path: Path = DEFAULT_RECORDS,
    split_path: Path = DEFAULT_SPLIT,
    l2: float = 1.0,
    log: bool = True,
) -> dict[str, Any]:
    records = json.loads(Path(records_path).read_text(encoding="utf-8"))["records"]
    _by_id = {str(r["sample_id"]): r for r in records}
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))["folds"][0]
    test_ids = [str(s) for s in split["test"]]

    calib_ev, calib_meta = load_calibration_events(pred_dir, arm=calib_arm, ky=ky, log=log)
    fit = fit_calibrator(calib_ev, l2=float(l2))
    baserate = float(np.mean(calib_ev["y"])) if calib_ev["n_events"] else 0.5
    test = evaluate_test(
        pred_dir, fit["calibrator"], test_ids=test_ids, arm=test_arm, ky=ky,
        base_rate=baserate, log=log,
    )
    # Pool missed-reference stratification across the 5 test movies per factor.
    missed_pooled: dict[str, Any] = {}
    for factor in FACTORS:
        rows = [r for r in test["per_movie"] if float(r["photon_reduction"]) == factor and r["missed_ref"] is not None]
        if not rows:
            continue
        n_ref = sum(int(r["missed_ref"]["n_ref_events"]) for r in rows)
        n_missed = sum(int(r["missed_ref"]["n_missed"]) for r in rows)
        strata = {}
        for sname in ("direct_hit_window2", "no_direct_hit_window2"):
            a = sum(int(r["missed_ref"]["strata"][sname]["n_ref"]) for r in rows)
            b = sum(int(r["missed_ref"]["strata"][sname]["n_missed"]) for r in rows)
            strata[sname] = {
                "n_ref": a, "n_missed": b,
                "missed_fraction": float(b / a) if a else None,
                "share_of_missed": float(b / n_missed) if n_missed else None,
            }
        missed_pooled[f"{factor:g}"] = {
            "n_ref_events": n_ref, "n_missed": n_missed,
            "missed_fraction": float(n_missed / n_ref) if n_ref else None,
            "strata": strata,
        }
    return {
        "schema": "spur_mpm_v2_r5_u1_event_confidence_v1",
        "positioning": "event risk-ranking hint; not a calibrated event probability unless reliability holds",
        "no_photon_factor_label_used_for_fit": True,
        "features_deployment_only": list(FEATURE_NAMES),
        "ky": int(ky),
        "test_arm": test_arm,
        "calib_arm": calib_arm,
        "pred_cache_dir": str(pred_dir),
        "photon_factors": list(FACTORS),
        "test_movies": test_ids,
        "calibration": {
            "val_split": f"{DEV_MOVIE} [{CALIB_START}, {CALIB_END})",
            "fit_pooled_across_factors": True,
            "photon_factor_is_feature": False,
            "test_truth_used_for_fit": False,
            **calib_meta,
            **{k: v for k, v in fit.items() if k != "calibrator"},
            "calibrator": fit["calibrator_dict"],
        },
        "test": test,
        "missed_ref_pooled": missed_pooled,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def synthetic_self_test() -> None:
    rng = np.random.default_rng(5)
    n = 400
    X = np.column_stack([
        rng.normal(0.0, 1.0, n),   # peak_z
        rng.normal(0.0, 1.0, n),   # f0_brightness
        rng.normal(0.0, 1.0, n),   # blind_alpha
        rng.random(n),            # win_hit_support
        rng.normal(0.0, 1.0, n),   # roi_sigma_width
    ])
    logits = 1.2 * X[:, 0] - 0.8 * X[:, 4] + 0.5 * X[:, 3]
    y = rng.random(n) < _sigmoid(logits)
    cal = fit_logistic(X, y, l2=1.0)
    prob = predict_logistic(cal, X)
    assert 0.5 < auroc(y, prob) < 1.0
    assert 0.0 < auprc(y, prob) <= 1.0
    assert 0.0 <= brier_score(y.astype(float), prob) <= 1.0
    # perfect scorer
    assert auroc(np.array([False, False, True, True]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc(np.array([True, True]), np.array([0.1, 0.9])) is None
    assert auprc(np.array([False, False, True, True]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    # selective rejection conservation: perfect ranking removes only negatives
    y_sel = np.array([True, True, False, False, False])
    trust = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    curve = selective_curve(y_sel, trust, n_ref_total=4)
    at0 = curve[0]
    assert at0["remaining_fp_rate"] == 0.6 and at0["tp_retained_fraction"] == 1.0
    assert abs(at0["recall_vs_all_ref"] - 0.5) < 1e-12
    at20 = [c for c in curve if abs(c["removed_fraction"] - 0.2) < 1e-9][0]
    # remove 1 of 5 (round(0.2*5)=1) -> removes a FP
    assert at20["n_remaining"] == 4 and at20["remaining_tp"] == 2 and at20["remaining_fp"] == 2
    assert at20["remaining_fp_rate"] == 0.5 and at20["tp_retained_fraction"] == 1.0
    # all removed keeps conservation
    at_all = selective_curve(y_sel, trust, n_ref_total=4, fractions=(1.0,))[0]
    assert at_all["n_remaining"] == 0 and at_all["remaining_fp_rate"] is None and at_all["remaining_tp"] == 0
    # reliability bins
    bins = reliability_bins(y_sel.astype(float), np.array([0.9, 0.8, 0.3, 0.2, 0.1]), n_bins=2)
    assert len(bins) >= 1 and sum(b["count"] for b in bins) == 5
    # missed-ref stratification
    ev = {
        "ref_matched": np.array([True, False, False, True]),
        "ref_direct_hit_window2": np.array([True, True, False, False]),
        "ref_win_hit_support": np.array([0.5, 0.6, 0.0, 0.1]),
    }
    ms = stratify_missed_ref(ev)
    assert ms["n_ref_events"] == 4 and ms["n_missed"] == 2
    assert ms["strata"]["direct_hit_window2"]["n_missed"] == 1
    assert ms["strata"]["no_direct_hit_window2"]["n_missed"] == 1
    # random determinism
    assert np.array_equal(_random_scores("a").random(5), _random_scores("a").random(5))
    print("[U1] synthetic self-test OK", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R5 U1 event trust / selective filtering (CPU only)")
    p.add_argument("--pred-cache-dir", type=Path, default=DEFAULT_PRED_DIR)
    p.add_argument("--ky", type=int, default=KY, choices=(2, 4, 8))
    p.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--test-arm", default=DEFAULT_TEST_ARM)
    p.add_argument("--calib-arm", default=DEFAULT_CALIB_ARM)
    p.add_argument("--l2", type=float, default=1.0, help="L2 regularisation strength of the logistic calibrator")
    p.add_argument("--write-final", action="store_true", help="Write u1_event_confidence.{json,csv,md}")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        synthetic_self_test()
        return 0
    result = run_u1(
        args.pred_cache_dir, test_arm=args.test_arm, calib_arm=args.calib_arm, ky=int(args.ky),
        records_path=args.records, split_path=args.split, l2=float(args.l2),
    )
    result["commands"] = " ".join(sys.argv)
    if args.write_final:
        jp, cp, mp = write_outputs(result, args.out_dir)
        print(f"[U1] wrote {jp}, {cp}, {mp}", flush=True)
    else:
        print(f"[U1] dry-run: calib n={result['calibration']['row_counts']['n_events']} "
              f"test rows={len(result['test']['per_movie'])} (pass --write-final to write)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
