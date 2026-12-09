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
) -> dict[str, object]:
    """Evaluate conformal PICP over the complete requested coverage grid."""
    mu = np.asarray(pred_mean, dtype=np.float64)
    var = np.asarray(pred_var, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    sel = np.ones(mu.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    cal_mu = mu if calibration_pred_mean is None else np.asarray(calibration_pred_mean, dtype=np.float64).ravel()
    cal_var = var if calibration_pred_var is None else np.asarray(calibration_pred_var, dtype=np.float64).ravel()
    cal_y = y if calibration_target is None else np.asarray(calibration_target, dtype=np.float64).ravel()
    cal_sel = np.ones(cal_mu.shape, dtype=bool)
    rows: list[dict[str, float]] = []
    for coverage in coverages:
        cov = float(coverage)
        if cov >= 1.0:
            # The finite-sample 100% entry is a transparent max-residual bound.
            alpha = min(0.999999, 1.0 / max(int(cal_sel.sum()), 1))
        else:
            alpha = 1.0 - cov
        cal = fit_split_conformal(cal_mu[cal_sel], cal_var[cal_sel], cal_y[cal_sel], alpha=alpha)
        lo, hi, _ = predict_interval(mu, var, cal)
        inside = sel & (y >= lo) & (y <= hi)
        rows.append({"target_coverage": cov, "picp": float(np.mean(inside[sel])) if np.any(sel) else float("nan"), "q_conformal": float(cal.q_conformal), "tau": float(cal.tau), "mean_width": float(np.mean((hi - lo)[sel])) if np.any(sel) else float("nan")})
    # The requested trivial-risk anchor is the selective squared error of the
    # intensity uncertainty proxy at the 90% coverage operating point.
    err = np.abs(mu - y)
    trivial = np.sqrt(np.maximum(mu, 0.0) + 1e-8)
    rc = risk_coverage_curve(err[sel], trivial[sel]) if np.any(sel) else {"risk_at_90": float("nan"), "aurc": float("nan")}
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
    oracle_sq = np.sort(err ** 2)
    oracle_aurc = float(np.mean(np.cumsum(oracle_sq) / np.arange(1, n + 1, dtype=np.float64)))

    # Constant (or FP32 tile-blended constant) uncertainty: exact random-order expectation is flat
    # at mean squared error across all coverages (never truncate by array/Z-slice order or 1e-7 jitter!).
    if _is_near_constant(unc):
        mean_sq = float(np.mean(err ** 2))
        cov_grid = np.linspace(max(1.0 / float(n), 0.05), 1.0, num=min(n_points, n)).tolist()
        risk_grid = [mean_sq] * len(cov_grid)
        return {
            "aurc": mean_sq,
            "oracle_aurc": oracle_aurc,
            "e_aurc": mean_sq - oracle_aurc,
            "risk_at_100": mean_sq,
            "risk_at_90": mean_sq,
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
        "e_aurc": aurc - oracle_aurc,
        "risk_at_100": _risk_at(1.0),
        "risk_at_90": _risk_at(0.9),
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
    mu_full = np.asarray(pred_mean, dtype=np.float64)
    var_full = np.maximum(np.asarray(pred_var, dtype=np.float64), 1e-12)
    y_full = np.asarray(target, dtype=np.float64)
    m_full = np.ones(mu_full.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    if calib is not None:
        cal_var_full = calib.tau * var_full + calib.eps
        sigma_full = np.sqrt(cal_var_full)
        half_w_full = calib.q_conformal * sigma_full
        target_cov = calib.target_coverage
        tau_val = float(calib.tau)
    else:
        cal_var_full = var_full
        sigma_full = np.sqrt(cal_var_full)
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        half_w_full = z_crit * sigma_full
        target_cov = 1.0 - alpha
        tau_val = 1.0

    abs_err_full = np.abs(mu_full - y_full)
    trivial_sig_full = np.sqrt(np.maximum(mu_full, 0.0) + 1e-8)

    def _subset_stats(sel: np.ndarray) -> dict[str, float]:
        ae = abs_err_full[sel]
        sig = sigma_full[sel]
        cv = cal_var_full[sel]
        hw = half_w_full[sel]
        triv = trivial_sig_full[sel]
        if ae.size == 0:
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
        picp_s = float(np.mean(ae <= hw))
        mw_s = float(np.mean(2.0 * hw))
        nll_s = float(np.mean(0.5 * ((ae ** 2) / cv + np.log(2.0 * np.pi * cv))))
        levels = np.linspace(0.1, 0.9, 9)
        ece_s = float(np.mean([abs(float(np.mean(ae <= float(stats.norm.ppf(0.5 + 0.5 * p)) * sig)) - p) for p in levels]))

        if ae.size > max_rank_samples:
            step = max(1, ae.size // max_rank_samples)
            ae_r, sig_r, triv_r = ae[::step], sig[::step], triv[::step]
        else:
            ae_r, sig_r, triv_r = ae, sig, triv

        if _is_near_constant(sig_r) or _is_near_constant(ae_r):
            rho_s = 0.0
        else:
            rho_s = float(stats.spearmanr(sig_r, ae_r).statistic)
            if np.isnan(rho_s):
                rho_s = 0.0

        rc_s = risk_coverage_curve(ae_r, sig_r)
        rc_triv = risk_coverage_curve(ae_r, triv_r)
        r100 = float(rc_s["risk_at_100"])
        aurc_v = float(rc_s["aurc"])
        triv_aurc_v = float(rc_triv["aurc"])
        order = np.argsort(sig_r, kind="mergesort")
        selective_sq = np.cumsum(ae_r[order] ** 2) / np.arange(1, len(ae_r) + 1, dtype=np.float64)
        def _risk_at(cov: float) -> float:
            k = max(1, min(len(selective_sq), int(round(cov * len(selective_sq)))))
            return float(selective_sq[k - 1])
        return {
            "picp": picp_s,
            "ece": ece_s,
            "nll": nll_s,
            "mean_width": mw_s,
            "spearman_rho": rho_s,
            "aurc": aurc_v,
            "e_aurc": float(rc_s["e_aurc"]),
            "risk_at_100": r100,
            "risk_at_95": float(_risk_at(0.95)),
            "risk_at_90": float(rc_s["risk_at_90"]),
            "risk_at_85": float(_risk_at(0.85)),
            "risk_at_80": float(rc_s["risk_at_80"]),
            "trivial_aurc": triv_aurc_v,
            "trivial_risk_at_80": float(rc_triv["risk_at_80"]),
            "aurc_vs_random_pct": float(100.0 * (r100 - aurc_v) / max(r100, 1e-12)),
            "aurc_vs_trivial_pct": float(100.0 * (triv_aurc_v - aurc_v) / max(triv_aurc_v, 1e-12)),
        }

    g = _subset_stats(m_full)
    patch_rho = _patch_spearman_rho(abs_err_full ** 2, cal_var_full, m_full, patch_size=patch_size)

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
        fg_patch_rho = _patch_spearman_rho(abs_err_full ** 2, cal_var_full, fg_sel, patch_size=patch_size, min_valid=2)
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
