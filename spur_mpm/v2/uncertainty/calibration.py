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
from scipy import stats

__all__ = [
    "ConformalCalibration",
    "fit_variance_scale",
    "fit_split_conformal",
    "predict_interval",
    "risk_coverage_curve",
    "evaluate_uncertainty_calibration",
    "propagate_roi_dff_uncertainty",
]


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

    order = np.argsort(unc, kind="mergesort")
    sorted_sq = (err[order] ** 2)
    cum_risk = np.cumsum(sorted_sq) / np.arange(1, n + 1, dtype=np.float64)

    # Full-resolution AURC (trapezoidal / exact mean of selective risk across coverages)
    aurc = float(np.mean(cum_risk))
    # Oracle AURC (if uncertainty sorted errors perfectly)
    oracle_sq = np.sort(err ** 2)
    oracle_aurc = float(np.mean(np.cumsum(oracle_sq) / np.arange(1, n + 1, dtype=np.float64)))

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


def evaluate_uncertainty_calibration(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
    *,
    calib: ConformalCalibration | None = None,
    mask: np.ndarray | None = None,
    alpha: float = 0.10,
    max_rank_samples: int = 200_000,
) -> dict[str, float]:
    """Evaluate PICP, interval width, Gaussian NLL, ECE, Spearman rho, and AURC."""
    mu = np.asarray(pred_mean, dtype=np.float64)
    var = np.maximum(np.asarray(pred_var, dtype=np.float64), 1e-12)
    y = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        mu, var, y = mu[m], var[m], y[m]
    else:
        mu, var, y = mu.ravel(), var.ravel(), y.ravel()

    abs_err = np.abs(mu - y)
    if calib is not None:
        cal_var = calib.tau * var + calib.eps
        sigma = np.sqrt(cal_var)
        half_w = calib.q_conformal * sigma
        target_cov = calib.target_coverage
    else:
        cal_var = var
        sigma = np.sqrt(cal_var)
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        half_w = z_crit * sigma
        target_cov = 1.0 - alpha

    picp = float(np.mean(abs_err <= half_w))
    mean_width = float(np.mean(2.0 * half_w))
    nll = float(np.mean(0.5 * ((abs_err ** 2) / cal_var + np.log(2.0 * np.pi * cal_var))))

    # Expected Calibration Error across Gaussian quantile levels
    levels = np.linspace(0.1, 0.9, 9)
    ece_terms = []
    for p in levels:
        z_p = float(stats.norm.ppf(0.5 + 0.5 * p))
        emp = float(np.mean(abs_err <= z_p * sigma))
        ece_terms.append(abs(emp - p))
    ece = float(np.mean(ece_terms))

    # Subsample deterministically if huge volume for fast Spearman rank correlation
    if abs_err.size > max_rank_samples:
        step = max(1, abs_err.size // max_rank_samples)
        ae_s, sig_s = abs_err[::step], sigma[::step]
    else:
        ae_s, sig_s = abs_err, sigma

    if np.std(sig_s) < 1e-12 or np.std(ae_s) < 1e-12:
        rho = 0.0
    else:
        rho = float(stats.spearmanr(sig_s, ae_s).statistic)
        if np.isnan(rho):
            rho = 0.0

    rc = risk_coverage_curve(ae_s, sig_s)
    return {
        "target_coverage": float(target_cov),
        "picp": picp,
        "coverage_error": float(abs(picp - target_cov)),
        "mean_interval_width": mean_width,
        "nll": nll,
        "ece": ece,
        "spearman_rho": rho,
        "aurc": float(rc["aurc"]),
        "e_aurc": float(rc["e_aurc"]),
        "risk_at_100": float(rc["risk_at_100"]),
        "risk_at_90": float(rc["risk_at_90"]),
        "risk_at_80": float(rc["risk_at_80"]),
    }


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
