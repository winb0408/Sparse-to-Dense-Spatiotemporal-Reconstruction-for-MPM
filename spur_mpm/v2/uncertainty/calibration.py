"""Statistical uncertainty calibration, selective risk-coverage, and ROI ΔF/F envelopes.

Implements Innovation 4 (U-Calib) of SPUR-MPM v2:
- Variance scaling (NLL-optimal temperature ``tau`` on independent validation animals)
- Split Conformal Prediction (finite-sample distribution-free ``q_{1-alpha}``)
- Calibration diagnostics: empirical PICP, ECE, Gaussian NLL, Spearman rho, and
  Risk-Coverage curve / AURC (Area Under Risk-Coverage)
- Spatially-correlated ROI ΔF/F(t) ± q * sigma_DFF(t) envelope propagation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage, stats

__all__ = [
    "ConformalCalibration",
    "MondrianConformalCalibration",
    "fit_variance_scale",
    "fit_split_conformal",
    "fit_mondrian_split_conformal",
    "predict_interval",
    "predict_mondrian_interval",
    "stratify_interval_coverage",
    "evaluate_coverage_grid",
    "risk_coverage_curve",
    "evaluate_uncertainty_calibration",
    "propagate_roi_dff_uncertainty",
]


@dataclass(frozen=True)
class MondrianConformalCalibration:
    """Two conformal calibrators partitioned by reconstructed mean ``mu_hat``."""

    fg: "ConformalCalibration"
    bg: "ConformalCalibration"
    fg_threshold: float

    def to_dict(self) -> dict:
        return {
            "fg_threshold": float(self.fg_threshold),
            "fg": self.fg.to_dict(),
            "bg": self.bg.to_dict(),
            "partition": "mu_hat >= fg_threshold",
        }


@dataclass(frozen=True)
class ConformalCalibration:
    """Fitted post-hoc calibration parameters from independent validation data."""

    alpha: float
    tau: float
    q_conformal: float
    n_calib: int
    eps: float = 1e-6

    @property
    def target_coverage(self) -> float:
        return 1.0 - self.alpha

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "target_coverage": self.target_coverage,
            "tau": self.tau,
            "q_conformal": self.q_conformal,
            "n_calib": self.n_calib,
            "eps": self.eps,
        }


def fit_variance_scale(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> float:
    """Closed-form Gaussian NLL MLE for variance temperature scaling ``tau``."""
    mu = np.asarray(pred_mean, dtype=np.float64)
    var = np.maximum(np.asarray(pred_var, dtype=np.float64), eps)
    y = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        mu, var, y = mu[m], var[m], y[m]
    if mu.size == 0:
        return 1.0
    tau = float(np.mean(((mu - y) ** 2) / var))
    return max(tau, 1e-6)


def fit_split_conformal(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    *,
    alpha: float = 0.10,
    mask: np.ndarray | None = None,
    fit_tau: bool = True,
    eps: float = 1e-6,
) -> ConformalCalibration:
    """Fit Split Conformal quantile ``q_{1-alpha}`` on standardized absolute residuals.

    Guaranteed finite-sample marginal coverage >= ``1 - alpha`` under exchangeability:
        q = Quantile_{ceil((n + 1)(1 - alpha)) / n}(|mu_i - y_i| / sqrt(tau * var_i + eps))
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    mu = np.asarray(pred_mean, dtype=np.float64)
    var = np.maximum(np.asarray(pred_var, dtype=np.float64), 0.0)
    y = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        mu, var, y = mu[m], var[m], y[m]
    else:
        mu, var, y = mu.ravel(), var.ravel(), y.ravel()

    n = int(mu.size)
    if n < 2:
        raise ValueError(f"Need at least 2 calibration samples, got {n}")

    tau = fit_variance_scale(mu, var, y, eps=eps) if fit_tau else 1.0
    sigma = np.sqrt(tau * var + eps)
    scores = np.abs(mu - y) / sigma
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q = float(np.quantile(scores, level, method="higher"))
    return ConformalCalibration(alpha=float(alpha), tau=tau, q_conformal=q, n_calib=n, eps=eps)


def fit_mondrian_split_conformal(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    *,
    alpha: float = 0.10,
    fg_threshold: float | None = None,
    fit_tau: bool = True,
    eps: float = 1e-6,
) -> MondrianConformalCalibration:
    """Fit separate Split-Conformal scales for BG/FG defined by ``mu_hat``.

    The partition is computed from reconstructed means only; target/GT masks
    never influence membership.  With no explicit threshold, the calibration
    median gives a deterministic non-empty two-group partition.
    """
    mu = np.asarray(pred_mean, dtype=np.float64)
    var = np.asarray(pred_var, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if mu.shape != var.shape or mu.shape != y.shape:
        raise ValueError("pred_mean, pred_var, and target must have equal shapes")
    flat_mu, flat_var, flat_y = mu.ravel(), var.ravel(), y.ravel()
    threshold = float(np.median(flat_mu)) if fg_threshold is None else float(fg_threshold)
    fg = flat_mu >= threshold
    bg = ~fg
    if int(fg.sum()) < 2 or int(bg.sum()) < 2:
        # A degenerate validation volume cannot support two empirical
        # quantiles; retain a valid global conformal fallback for both groups.
        global_cal = fit_split_conformal(flat_mu, flat_var, flat_y, alpha=alpha, fit_tau=fit_tau, eps=eps)
        return MondrianConformalCalibration(global_cal, global_cal, threshold)
    return MondrianConformalCalibration(
        fit_split_conformal(flat_mu[fg], flat_var[fg], flat_y[fg], alpha=alpha, fit_tau=fit_tau, eps=eps),
        fit_split_conformal(flat_mu[bg], flat_var[bg], flat_y[bg], alpha=alpha, fit_tau=fit_tau, eps=eps),
        threshold,
    )


def predict_mondrian_interval(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    calib: MondrianConformalCalibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the FG/BG conformal calibrator selected by reconstructed mean."""
    mu = np.asarray(pred_mean)
    var = np.asarray(pred_var)
    fg = mu >= float(calib.fg_threshold)
    lo = np.empty(mu.shape, dtype=np.float32)
    hi = np.empty(mu.shape, dtype=np.float32)
    hw = np.empty(mu.shape, dtype=np.float32)
    if np.any(fg):
        lo[fg], hi[fg], hw[fg] = predict_interval(mu[fg], var[fg], calib.fg)
    if np.any(~fg):
        lo[~fg], hi[~fg], hw[~fg] = predict_interval(mu[~fg], var[~fg], calib.bg)
    return lo, hi, hw


def stratify_interval_coverage(
    pred_mu: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    ref_mask: np.ndarray,
    calib: MondrianConformalCalibration,
    *,
    obs_mask: np.ndarray | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute ONE Mondrian interval map and stratify its hit map consistently.

    The interval bounds ``(lo, hi)`` are derived from ``(pred_mu, pred_var, calib)``
    only: ``predict_mondrian_interval`` applies ``calib.fg`` where
    ``pred_mu >= calib.fg_threshold`` and ``calib.bg`` elsewhere.  A single hit
    map ``(target >= lo) & (target <= hi)`` is then partitioned by:

    * ``mondrian``: predicted brightness (``pred_mu >= calib.fg_threshold`` vs below),
    * ``ref``: reference foreground/background (``ref_mask`` vs ``~ref_mask``),
    * ``obs`` (optional, when ``obs_mask`` is supplied): observed vs missing voxels.

    For every stratification the global PICP is the denominator-weighted mean of
    its subgroup PICPs, because all groups share the very same hit map.  Exact
    weighted reconstruction is asserted to within ``tol`` (default 1e-12).
    """
    mu = np.asarray(pred_mu)
    var = np.asarray(pred_var)
    y = np.asarray(target)
    ref = np.asarray(ref_mask, dtype=bool)
    if mu.shape != var.shape or mu.shape != y.shape or mu.shape != ref.shape:
        raise ValueError("pred_mu, pred_var, target, and ref_mask must have equal shapes")
    if obs_mask is not None and np.asarray(obs_mask).shape != mu.shape:
        raise ValueError("obs_mask must have the same shape as pred_mu")

    lo, hi, _ = predict_mondrian_interval(mu, var, calib)
    hits = np.asarray((y >= lo) & (y <= hi), dtype=bool)
    width = np.maximum(hi - lo, 0.0).astype(np.float64, copy=False)
    pred_fg = mu >= float(calib.fg_threshold)

    def _stats(group_mask: np.ndarray) -> dict[str, Any]:
        if not np.any(group_mask):
            return {
                "n_hit": 0,
                "n_total": 0,
                "picp": float("nan"),
                "mean_width": float("nan"),
                "median_width": float("nan"),
                "p90_width": float("nan"),
                "mean_interval_width": float("nan"),
                "target_coverage": float(calib.fg.target_coverage),
            }
        n_total = int(np.count_nonzero(group_mask))
        n_hit = int(np.count_nonzero(hits[group_mask]))
        w = width[group_mask]
        mean_w = float(np.mean(w, dtype=np.float64))
        return {
            "n_hit": n_hit,
            "n_total": n_total,
            "picp": float(n_hit / n_total),
            "mean_width": mean_w,
            "median_width": float(np.median(w)),
            "p90_width": float(np.percentile(w, 90)),
            "mean_interval_width": mean_w,
            "target_coverage": float(calib.fg.target_coverage),
        }

    n_total = int(hits.size)
    n_hit = int(np.count_nonzero(hits))
    global_picp = float(n_hit / n_total) if n_total > 0 else float("nan")
    global_stats = {
        "n_hit": n_hit,
        "n_total": n_total,
        "picp": global_picp,
        "mean_width": float(np.mean(width, dtype=np.float64)) if n_total > 0 else float("nan"),
        "median_width": float(np.median(width)) if n_total > 0 else float("nan"),
        "p90_width": float(np.percentile(width, 90)) if n_total > 0 else float("nan"),
        "mean_interval_width": float(np.mean(width, dtype=np.float64)) if n_total > 0 else float("nan"),
        "target_coverage": float(calib.fg.target_coverage),
    }

    stratifications: dict[str, dict[str, dict[str, Any]]] = {
        "mondrian": {"fg": _stats(pred_fg), "bg": _stats(~pred_fg)},
        "ref": {"fg": _stats(ref), "bg": _stats(~ref)},
    }
    if obs_mask is not None:
        obs = np.asarray(obs_mask, dtype=bool)
        stratifications["obs"] = {"observed": _stats(obs), "missing": _stats(~obs)}

    # Exact weighted reconstruction: global picp == sum(n_hit_g) / sum(n_total_g)
    # == sum(n_total_g * picp_g) / sum(n_total_g) for every partition.
    weighted_identity: dict[str, float] = {}
    if n_total > 0:
        for name, groups in stratifications.items():
            denom = sum(g["n_total"] for g in groups.values())
            numer = sum(g["n_hit"] for g in groups.values())
            assert denom == n_total, f"{name} partition does not cover all voxels"
            assert numer == n_hit, f"{name} partition hits do not sum to global hits"
            weighted = sum(g["n_total"] * g["picp"] for g in groups.values() if g["n_total"] > 0) / denom
            err = abs(global_picp - weighted)
            weighted_identity[name] = err
            assert err <= tol, f"{name} stratified PICP weighted identity violated by {err:.3e}"

    return {
        "lo": lo,
        "hi": hi,
        "hits": hits,
        "global": global_stats,
        "stratifications": stratifications,
        "weighted_identity_max_err": max(weighted_identity.values()) if weighted_identity else 0.0,
        # evaluate_uncertainty_calibration-compatible keys
        "picp": global_picp,
        "target_coverage": float(calib.fg.target_coverage),
        "mean_interval_width": global_stats["mean_interval_width"],
        "fg_picp": stratifications["ref"]["fg"]["picp"],
        "bg_picp": stratifications["ref"]["bg"]["picp"],
        "mondrian_fg_picp": stratifications["mondrian"]["fg"]["picp"],
        "mondrian_bg_picp": stratifications["mondrian"]["bg"]["picp"],
    }


def evaluate_coverage_grid(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    *,
    coverages: tuple[float, ...] = (1.00, 0.95, 0.90, 0.85, 0.80),
    mask: np.ndarray | None = None,
    calibration_pred_mean: np.ndarray | None = None,
    calibration_pred_var: np.ndarray | None = None,
    calibration_target: np.ndarray | None = None,
    max_rank_samples: int = 200_000,
) -> dict[str, object]:
    """Evaluate conformal PICP over the complete requested coverage grid."""
    mu_raw = np.asarray(pred_mean, dtype=np.float32)
    var_raw = np.maximum(np.asarray(pred_var, dtype=np.float32), np.float32(0.0))
    y_raw = np.asarray(target, dtype=np.float32)

    if mask is None:
        mu_s = mu_raw.ravel()
        var_s = var_raw.ravel()
        y_s = y_raw.ravel()
    else:
        sel = np.asarray(mask, dtype=bool)
        mu_s = mu_raw[sel]
        var_s = var_raw[sel]
        y_s = y_raw[sel]

    cal_mu = np.asarray(pred_mean if calibration_pred_mean is None else calibration_pred_mean, dtype=np.float64).ravel()
    cal_var = np.maximum(
        np.asarray(pred_var if calibration_pred_var is None else calibration_pred_var, dtype=np.float64).ravel(),
        0.0,
    )
    cal_y = np.asarray(target if calibration_target is None else calibration_target, dtype=np.float64).ravel()
    n_cal = int(cal_mu.size)
    if n_cal < 2:
        raise ValueError(f"Need at least 2 calibration samples, got {n_cal}")

    eps = 1e-6
    tau = fit_variance_scale(cal_mu, cal_var, cal_y, eps=eps)
    cal_scores = np.abs(cal_mu - cal_y) / np.sqrt(tau * cal_var + eps)

    cov_list = [float(c) for c in coverages]
    q_list: list[float] = []
    for cov in cov_list:
        alpha = min(0.999999, 1.0 / max(n_cal, 1)) if cov >= 1.0 else (1.0 - cov)
        level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
        q_list.append(float(np.quantile(cal_scores, level, method="higher")))

    n_eval = int(mu_s.size)
    if n_eval == 0:
        rows = [
            {"target_coverage": cov, "picp": float("nan"), "q_conformal": q, "tau": float(tau), "mean_width": float("nan")}
            for cov, q in zip(cov_list, q_list)
        ]
        return {"grid": rows, "trivial_risk_at_90": float("nan"), "trivial_aurc": float("nan")}

    sigma_cal = np.sqrt(np.float32(tau) * var_s + np.float32(eps)).astype(np.float32)
    mean_sigma = float(np.mean(sigma_cal, dtype=np.float64))
    abs_err = np.abs(y_s - mu_s)
    ratio = abs_err / np.maximum(sigma_cal, np.float32(1e-30))

    # Single-pass exact empirical CDF for all conformal thresholds simultaneously.
    order = np.argsort(q_list)
    qs_sorted = np.asarray([q_list[i] for i in order], dtype=np.float32)
    counts = np.bincount(np.searchsorted(qs_sorted, ratio, side="left"), minlength=len(qs_sorted) + 1)
    cum = np.cumsum(counts[:-1], dtype=np.float64) / float(n_eval)
    picps = [0.0] * len(q_list)
    for sorted_pos, orig_idx in enumerate(order):
        picps[int(orig_idx)] = float(cum[sorted_pos])

    rows = [
        {
            "target_coverage": cov,
            "picp": picp,
            "q_conformal": q,
            "tau": float(tau),
            "mean_width": float(2.0 * q * mean_sigma),
        }
        for cov, q, picp in zip(cov_list, q_list, picps)
    ]

    # The requested trivial-risk anchor is the selective squared error of the
    # intensity uncertainty proxy at the 90% coverage operating point.
    if n_eval > max_rank_samples:
        step = max(1, n_eval // max_rank_samples)
        ae_r = abs_err[::step].astype(np.float64)
        mu_r = mu_s[::step].astype(np.float64)
    else:
        ae_r = abs_err.astype(np.float64)
        mu_r = mu_s.astype(np.float64)
    trivial_r = np.sqrt(np.maximum(mu_r, 0.0) + 1e-8)
    rc = risk_coverage_curve(ae_r, trivial_r, compute_oracle=False)
    return {"grid": rows, "trivial_risk_at_90": float(rc["risk_at_90"]), "trivial_aurc": float(rc["aurc"])}


def predict_interval(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    calib: ConformalCalibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(lower, upper, half_width)`` calibrated prediction intervals."""
    mu = np.asarray(pred_mean, dtype=np.float32)
    var = np.maximum(np.asarray(pred_var, dtype=np.float32), 0.0)
    sigma_cal = np.sqrt(calib.tau * var + calib.eps).astype(np.float32)
    half_width = (calib.q_conformal * sigma_cal).astype(np.float32)
    return mu - half_width, mu + half_width, half_width


def _is_near_constant(arr: np.ndarray, rel_tol: float = 1e-5) -> bool:
    """Return True when array variation is within floating-point blending noise."""
    if arr.size <= 1:
        return True
    scale = max(1.0, float(np.mean(np.abs(arr))))
    return float(np.ptp(arr)) <= rel_tol * scale


def risk_coverage_curve(
    abs_errors: np.ndarray,
    uncertainties: np.ndarray,
    *,
    n_points: int = 50,
    compute_oracle: bool = True,
) -> dict[str, object]:
    """Compute Risk-Coverage curve and Area Under Risk-Coverage (AURC).

    Sorts pixels/timepoints by ascending predicted uncertainty (most confident first)
    and evaluates selective MSE / MAE risk as coverage sweeps from ``1/n`` to ``1.0``.
    """
    err = np.asarray(abs_errors, dtype=np.float64).ravel()
    unc = np.asarray(uncertainties, dtype=np.float64).ravel()
    n = err.size
    if n == 0 or err.shape != unc.shape:
        raise ValueError("abs_errors and uncertainties must be non-empty with equal size")

    # Oracle AURC (if uncertainty sorted errors perfectly)
    if compute_oracle:
        oracle_sq = np.sort(err ** 2)
        oracle_aurc = float(np.mean(np.cumsum(oracle_sq) / np.arange(1, n + 1, dtype=np.float64)))
    else:
        oracle_aurc = float("nan")

    # Constant (or FP32 tile-blended constant) uncertainty: exact random-order expectation is flat
    # at mean squared error across all coverages (never truncate by array/Z-slice order or 1e-7 jitter!).
    if _is_near_constant(unc):
        mean_sq = float(np.mean(err ** 2))
        cov_grid = np.linspace(max(1.0 / float(n), 0.05), 1.0, num=min(n_points, n)).tolist()
        risk_grid = [mean_sq] * len(cov_grid)
        return {
            "aurc": mean_sq,
            "oracle_aurc": oracle_aurc,
            "e_aurc": (mean_sq - oracle_aurc) if compute_oracle else float("nan"),
            "risk_at_100": mean_sq,
            "risk_at_95": mean_sq,
            "risk_at_90": mean_sq,
            "risk_at_85": mean_sq,
            "risk_at_80": mean_sq,
            "coverages": cov_grid,
            "risks": risk_grid,
        }

    order = np.argsort(unc, kind="mergesort")
    sorted_sq = (err[order] ** 2)
    cum_risk = np.cumsum(sorted_sq) / np.arange(1, n + 1, dtype=np.float64)

    # Full-resolution AURC (exact mean of selective risk across coverages)
    aurc = float(np.mean(cum_risk))

    # Subsampled curve for JSON / plotting
    idx = np.unique(np.linspace(max(0, int(0.05 * n) - 1), n - 1, num=min(n_points, n), dtype=int))
    cov_grid = ((idx + 1) / float(n)).tolist()
    risk_grid = cum_risk[idx].tolist()

    def _risk_at(cov: float) -> float:
        k = max(1, min(n, int(round(cov * n))))
        return float(cum_risk[k - 1])

    return {
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": (aurc - oracle_aurc) if compute_oracle else float("nan"),
        "risk_at_100": _risk_at(1.0),
        "risk_at_95": _risk_at(0.95),
        "risk_at_90": _risk_at(0.9),
        "risk_at_85": _risk_at(0.85),
        "risk_at_80": _risk_at(0.8),
        "coverages": cov_grid,
        "risks": risk_grid,
    }


def _patch_spearman_rho(
    sq_err: np.ndarray,
    cal_var: np.ndarray,
    valid_mask: np.ndarray,
    patch_size: int = 8,
    min_valid: int = 4,
) -> float:
    """Compute Spearman rank correlation between local patch RMSE and patch RMS(sigma)."""
    if sq_err.ndim < 2 or patch_size < 2:
        return 0.0
    h, w = sq_err.shape[-2], sq_err.shape[-1]
    nh, nw = h // patch_size, w // patch_size
    if nh < 2 or nw < 2:
        return 0.0
    lead = sq_err.shape[:-2]
    se = sq_err[..., : nh * patch_size, : nw * patch_size].reshape(*lead, nh, patch_size, nw, patch_size)
    cv = cal_var[..., : nh * patch_size, : nw * patch_size].reshape(*lead, nh, patch_size, nw, patch_size)
    vm = valid_mask[..., : nh * patch_size, : nw * patch_size].astype(np.float64).reshape(*lead, nh, patch_size, nw, patch_size)

    cnt = vm.sum(axis=(-3, -1))
    keep = cnt >= float(min_valid)
    if int(keep.sum()) < 8:
        return 0.0
    p_rmse = np.sqrt(np.maximum((se * vm).sum(axis=(-3, -1))[keep] / cnt[keep], 0.0))
    p_sig = np.sqrt(np.maximum((cv * vm).sum(axis=(-3, -1))[keep] / cnt[keep], 0.0))
    if _is_near_constant(p_sig) or _is_near_constant(p_rmse):
        return 0.0
    rho = float(stats.spearmanr(p_sig, p_rmse).statistic)
    return 0.0 if np.isnan(rho) else rho


def _dilate_fg_inplane(fg_mask: np.ndarray, radius_px: int = 2) -> np.ndarray:
    """Dilate a 2D or 3D foreground mask in-plane (Y, X) by ``radius_px`` pixels."""
    fg = np.asarray(fg_mask, dtype=bool)
    if radius_px <= 0:
        return fg
    yy, xx = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    disk = (yy * yy + xx * xx) <= (radius_px * radius_px)
    if fg.ndim == 2:
        return ndimage.binary_dilation(fg, structure=disk)
    if fg.ndim == 3:
        return ndimage.binary_dilation(fg, structure=disk[None, :, :])
    return fg


_ECE_LEVELS = np.linspace(0.1, 0.9, 9)
_ECE_Z_THRESHOLDS = np.asarray([float(stats.norm.ppf(0.5 + 0.5 * p)) for p in _ECE_LEVELS], dtype=np.float64)


def evaluate_uncertainty_calibration(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    *,
    calib: ConformalCalibration | None = None,
    mask: np.ndarray | None = None,
    fg_mask: np.ndarray | None = None,
    fg_dilate_px: int = 2,
    patch_size: int = 8,
    alpha: float = 0.10,
    max_rank_samples: int = 200_000,
) -> dict[str, float]:
    """Evaluate PICP, ECE, NLL, pixel/patch Spearman rho, Risk-Coverage/AURC, and FG/BG stratification."""
    mu_arr = np.asarray(pred_mean)
    var_arr = np.asarray(pred_var)
    y_arr = np.asarray(target)
    m_full = np.ones(mu_arr.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    if calib is not None:
        tau_val = float(calib.tau)
        eps_val = float(calib.eps)
        q_mult = float(calib.q_conformal)
        target_cov = float(calib.target_coverage)
    else:
        tau_val = 1.0
        eps_val = 0.0
        q_mult = float(stats.norm.ppf(1.0 - alpha / 2.0))
        target_cov = 1.0 - alpha

    def _subset_stats(sel: np.ndarray | None) -> dict[str, float]:
        if sel is None:
            mu_s = mu_arr.astype(np.float64, copy=False).ravel()
            var_s = np.maximum(var_arr.astype(np.float64, copy=False).ravel(), 1e-12)
            y_s = y_arr.astype(np.float64, copy=False).ravel()
        else:
            mu_s = mu_arr[sel].astype(np.float64, copy=False)
            var_s = np.maximum(var_arr[sel].astype(np.float64, copy=False), 1e-12)
            y_s = y_arr[sel].astype(np.float64, copy=False)
        if mu_s.size == 0:
            return {
                "picp": float("nan"),
                "ece": float("nan"),
                "nll": float("nan"),
                "mean_width": float("nan"),
                "spearman_rho": float("nan"),
                "aurc": float("nan"),
                "e_aurc": float("nan"),
                "risk_at_100": float("nan"),
                "risk_at_95": float("nan"),
                "risk_at_90": float("nan"),
                "risk_at_85": float("nan"),
                "risk_at_80": float("nan"),
                "trivial_aurc": float("nan"),
                "trivial_risk_at_80": float("nan"),
                "aurc_vs_random_pct": float("nan"),
                "aurc_vs_trivial_pct": float("nan"),
            }
        cv = tau_val * var_s + eps_val
        sig = np.sqrt(cv)
        ae = np.abs(mu_s - y_s)
        hw = q_mult * sig

        picp_s = float(np.mean(ae <= hw))
        mw_s = float(2.0 * np.mean(hw))
        nll_s = float(np.mean(0.5 * ((ae * ae) / cv + np.log(2.0 * np.pi * cv))))

        # Single-pass exact ECE across all 9 nominal Gaussian probability levels.
        z_abs = ae / sig
        counts = np.bincount(np.searchsorted(_ECE_Z_THRESHOLDS, z_abs, side="left"), minlength=len(_ECE_LEVELS) + 1)
        emp_cov = np.cumsum(counts[:-1], dtype=np.float64) / float(ae.size)
        ece_s = float(np.mean(np.abs(emp_cov - _ECE_LEVELS)))

        if ae.size > max_rank_samples:
            step = max(1, ae.size // max_rank_samples)
            ae_r, sig_r = ae[::step], sig[::step]
            triv_r = np.sqrt(np.maximum(mu_s[::step], 0.0) + 1e-8)
        else:
            ae_r, sig_r = ae, sig
            triv_r = np.sqrt(np.maximum(mu_s, 0.0) + 1e-8)

        if _is_near_constant(sig_r) or _is_near_constant(ae_r):
            rho_s = 0.0
        else:
            rho_s = float(stats.spearmanr(sig_r, ae_r).statistic)
            if np.isnan(rho_s):
                rho_s = 0.0

        rc_s = risk_coverage_curve(ae_r, sig_r)
        rc_triv = risk_coverage_curve(ae_r, triv_r, compute_oracle=False)
        r100 = float(rc_s["risk_at_100"])
        aurc_v = float(rc_s["aurc"])
        triv_aurc_v = float(rc_triv["aurc"])
        return {
            "picp": picp_s,
            "ece": ece_s,
            "nll": nll_s,
            "mean_width": mw_s,
            "spearman_rho": rho_s,
            "aurc": aurc_v,
            "e_aurc": float(rc_s["e_aurc"]),
            "risk_at_100": r100,
            "risk_at_95": float(rc_s["risk_at_95"]),
            "risk_at_90": float(rc_s["risk_at_90"]),
            "risk_at_85": float(rc_s["risk_at_85"]),
            "risk_at_80": float(rc_s["risk_at_80"]),
            "trivial_aurc": triv_aurc_v,
            "trivial_risk_at_80": float(rc_triv["risk_at_80"]),
            "aurc_vs_random_pct": float(100.0 * (r100 - aurc_v) / max(r100, 1e-12)),
            "aurc_vs_trivial_pct": float(100.0 * (triv_aurc_v - aurc_v) / max(triv_aurc_v, 1e-12)),
        }

    g = _subset_stats(None if mask is None else m_full)
    # Compute patch Spearman in float32 (double accumulation inside _patch_spearman_rho)
    # to avoid multi-GB float64 copies on full 3D stacks.
    diff_f32 = mu_arr.astype(np.float32, copy=False) - y_arr.astype(np.float32, copy=False)
    sq_err_f32 = diff_f32 * diff_f32
    cal_var_f32 = np.float32(tau_val) * np.maximum(var_arr.astype(np.float32, copy=False), np.float32(1e-12)) + np.float32(eps_val)
    patch_rho = _patch_spearman_rho(sq_err_f32, cal_var_f32, m_full, patch_size=patch_size)

    out: dict[str, float] = {
        "target_coverage": float(target_cov),
        "tau": tau_val,
        "picp": g["picp"],
        "coverage_error": float(abs(g["picp"] - target_cov)),
        "mean_interval_width": g["mean_width"],
        "nll": g["nll"],
        "ece": g["ece"],
        "spearman_rho": g["spearman_rho"],
        "patch_spearman_rho": float(patch_rho),
        "aurc": g["aurc"],
        "e_aurc": g["e_aurc"],
        "risk_at_100": g["risk_at_100"],
        "risk_at_95": g["risk_at_95"],
        "risk_at_90": g["risk_at_90"],
        "risk_at_85": g["risk_at_85"],
        "risk_at_80": g["risk_at_80"],
        "trivial_aurc": g["trivial_aurc"],
        "trivial_risk_at_80": g["trivial_risk_at_80"],
        "aurc_vs_random_pct": g["aurc_vs_random_pct"],
        "aurc_vs_trivial_pct": g["aurc_vs_trivial_pct"],
    }

    if fg_mask is not None:
        fg_dil = _dilate_fg_inplane(fg_mask, radius_px=fg_dilate_px)
        fg_sel = fg_dil & m_full
        bg_sel = (~fg_dil) & m_full
        fgs = _subset_stats(fg_sel)
        bgs = _subset_stats(bg_sel)
        fg_patch_rho = _patch_spearman_rho(sq_err_f32, cal_var_f32, fg_sel, patch_size=patch_size, min_valid=2)
        out.update(
            {
                "fg_picp": fgs["picp"],
                "fg_ece": fgs["ece"],
                "fg_spearman_rho": fgs["spearman_rho"],
                "fg_patch_spearman_rho": float(fg_patch_rho),
                "fg_aurc": fgs["aurc"],
                "fg_e_aurc": fgs["e_aurc"],
                "fg_risk_at_100": fgs["risk_at_100"],
                "fg_risk_at_90": fgs["risk_at_90"],
                "fg_risk_at_80": fgs["risk_at_80"],
                "fg_trivial_aurc": fgs["trivial_aurc"],
                "fg_trivial_risk_at_80": fgs["trivial_risk_at_80"],
                "fg_aurc_vs_random_pct": fgs["aurc_vs_random_pct"],
                "fg_aurc_vs_trivial_pct": fgs["aurc_vs_trivial_pct"],
                "bg_picp": bgs["picp"],
                "bg_ece": bgs["ece"],
                "bg_aurc": bgs["aurc"],
            }
        )
    return out


def propagate_roi_dff_uncertainty(
    member_movies: np.ndarray,
    aleatoric_var_movies: np.ndarray | None,
    roi_masks: np.ndarray,
    *,
    f0_percentile: float = 20.0,
    spatial_corr_rho: float = 0.25,
    calib: ConformalCalibration | None = None,
    eps: float = 1e-4,
) -> dict[str, np.ndarray]:
    """Propagate pixel-level ensemble + aleatoric uncertainty to ROI ΔF/F(t) envelopes.

    Parameters
    ----------
    member_movies:
        Shape ``(M, T, H, W)`` (or ``(T, H, W)`` for M=1).
    aleatoric_var_movies:
        Shape ``(M, T, H, W)`` or ``(T, H, W)`` or ``None``.
    roi_masks:
        Boolean array ``(K, H, W)`` for ``K`` neuron ROIs.
    spatial_corr_rho:
        Effective within-ROI spatial correlation for aleatoric pixel noise
        (prevents naive ``1/N`` variance collapse across correlated scan lines).

    Returns
    -------
    dict with arrays of shape ``(K, T)``:
        ``dff_mean``, ``dff_var_epi``, ``dff_var_alea``, ``dff_var_total``,
        ``dff_std``, ``dff_lower``, ``dff_upper``.
    """
    movies = np.asarray(member_movies, dtype=np.float64)
    if movies.ndim == 3:
        movies = movies[None, ...]
    m_cnt, t_len, h, w = movies.shape

    rois = np.asarray(roi_masks, dtype=bool)
    if rois.ndim == 2:
        rois = rois[None, ...]
    k_rois = rois.shape[0]

    if aleatoric_var_movies is None:
        alea_mean = np.zeros((t_len, h, w), dtype=np.float64)
    else:
        av = np.asarray(aleatoric_var_movies, dtype=np.float64)
        alea_mean = np.mean(np.maximum(av, 0.0), axis=0) if av.ndim == 4 else np.maximum(av, 0.0)

    dff_mean = np.zeros((k_rois, t_len), dtype=np.float64)
    dff_var_epi = np.zeros((k_rois, t_len), dtype=np.float64)
    dff_var_alea = np.zeros((k_rois, t_len), dtype=np.float64)
    rho = float(np.clip(spatial_corr_rho, 0.0, 1.0))

    for k in range(k_rois):
        rm = rois[k]
        n_pix = int(rm.sum())
        if n_pix == 0:
            continue
        # Member ROI raw fluorescence traces: (M, T)
        f_members = movies[:, :, rm].mean(axis=-1)
        # Anchor shared F0 from ensemble mean trace for consistent ΔF/F scale
        f_mean_trace = f_members.mean(axis=0)
        f0 = float(np.percentile(f_mean_trace, f0_percentile))
        f0_safe = max(abs(f0), eps)

        dff_members = (f_members - f0) / f0_safe
        dff_mean[k] = dff_members.mean(axis=0)
        dff_var_epi[k] = np.mean((dff_members - dff_mean[k][None, :]) ** 2, axis=0)

        # Spatially correlated aleatoric variance of ROI spatial mean:
        # Var(mean_i e_i) = (1 / N) * mean(var_i) * (1 + (N - 1) * rho)
        mean_pix_var = alea_mean[:, rm].mean(axis=-1)  # (T,)
        corr_factor = (1.0 + (n_pix - 1) * rho) / float(n_pix)
        var_f_alea = mean_pix_var * corr_factor
        dff_var_alea[k] = var_f_alea / (f0_safe ** 2)

    dff_var_tot = dff_var_epi + dff_var_alea
    if calib is not None:
        lo, hi, hw = predict_interval(dff_mean, dff_var_tot, calib)
        std = np.sqrt(calib.tau * dff_var_tot + calib.eps)
    else:
        std = np.sqrt(np.maximum(dff_var_tot, 1e-12))
        hw = 1.6448536 * std  # nominal 90% two-sided
        lo, hi = dff_mean - hw, dff_mean + hw

    return {
        "dff_mean": dff_mean.astype(np.float32),
        "dff_var_epi": dff_var_epi.astype(np.float32),
        "dff_var_alea": dff_var_alea.astype(np.float32),
        "dff_var_total": dff_var_tot.astype(np.float32),
        "dff_std": std.astype(np.float32),
        "dff_lower": lo.astype(np.float32),
        "dff_upper": hi.astype(np.float32),
    }
