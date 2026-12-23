"""Poisson-Gaussian Soft Data Consistency (PG-DC) and physical noise calibration.

Implements Innovation 2c of SPUR-MPM v2:
    Var(Y | mu) = alpha * max(mu, 0) + sigma_r^2
At observed voxels (M = 1), Bayesian MMSE fusion combines the network prior
``(mu, sigma_prior^2)`` with the noisy photon measurement ``Y``:
    w_obs = sigma_prior^2 / (sigma_prior^2 + sigma_shot^2 + eps)
    mu_dc = M * (w_obs * Y + (1 - w_obs) * mu) + (1 - M) * mu
    var_post = M * (sigma_prior^2 * sigma_shot^2) / (sigma_prior^2 + sigma_shot^2 + eps)
               + (1 - M) * sigma_prior^2

Properties:
- High-SNR peaks (sigma_shot^2 << sigma_prior^2): w_obs -> 1, preserving true
  calcium transient amplitude with zero peak damping.
- Deep 3P / ultra-low-photon background (sigma_shot^2 >> sigma_prior^2):
  w_obs -> 0, suppressing scan-line striping caused by Hard DC.
- Zero Wiener deconvolution artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "NoiseModelParams",
    "estimate_poisson_gaussian_params",
    "expected_positive_part",
    "pg_soft_dc",
    "hard_dc",
    "PoissonGaussianDC",
]


@dataclass(frozen=True)
class NoiseModelParams:
    """Detector Poisson-Gaussian variance model ``Var(Y|mu) = alpha*max(mu,0) + read_var``."""

    alpha: float
    read_var: float
    source: str = "manual"
    r2: float | None = None

    def __post_init__(self) -> None:
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}")
        if self.read_var < 0.0:
            raise ValueError(f"read_var must be >= 0, got {self.read_var}")


def estimate_poisson_gaussian_params(
    noisy: np.ndarray,
    *,
    clean_ref: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    axes: Literal["ZYX", "TYX"] = "TYX",
    n_bins: int = 16,
    min_bin_count: int = 32,
) -> NoiseModelParams:
    """Estimate ``(alpha, read_var)`` in ``Var(Y | mu) = alpha * max(mu, 0) + read_var``.

    - **Paired mode** (``clean_ref`` provided, e.g. MPM-3P-SQH or FMD): bins
      ``clean_ref`` into quantiles and fits weighted non-negative OLS to
      ``E[(noisy - clean_ref)^2 | clean_ref]``.
    - **Unpaired mode** (single noisy stack/movie): uses temporal first-difference
      residuals ``(Y[t+1] - Y[t]) / sqrt(2)`` on observed pixels for ``TYX`` (when
      rows repeat across frames), or horizontal 1D high-pass difference along the
      fast-scan X axis ``(Y[..., x+1] - 2*Y[..., x] + Y[..., x-1]) / sqrt(6)`` on
      observed lines (which is valid even when Y is sparsely subsampled!).
    """
    y = np.asarray(noisy, dtype=np.float64)
    m = np.ones_like(y, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    if clean_ref is not None:
        ref = np.asarray(clean_ref, dtype=np.float64)
        if ref.shape != y.shape:
            raise ValueError(f"noisy shape {y.shape} != clean_ref shape {ref.shape}")
        x_vals = np.maximum(ref[m], 0.0)
        sq_res = (y[m] - ref[m]) ** 2
        source = "paired_regression"
    else:
        # Fast-scan X-axis 2nd finite difference is ALWAYS dense along X even under
        # Y/Z line skipping! For i.i.d. noise of variance v,
        # Var((Y_{x-1} - 2 Y_x + Y_{x+1}) / sqrt(6)) = (1 + 4 + 1)/6 * v = v.
        if y.shape[-1] < 4:
            raise ValueError("Need width >= 4 along fast-scan X axis for unpaired noise estimation")
        if axes == "TYX" and y.shape[0] >= 4 and np.all(m == m[:1]):
            # Static mask across T: temporal diff cancels static structure cleanly
            diff = (y[1:] - y[:-1]) / np.sqrt(2.0)
            mid = 0.5 * (y[1:] + y[:-1])
            valid = m[1:] & m[:-1]
            x_vals = np.maximum(mid[valid], 0.0)
            sq_res = diff[valid] ** 2
            source = "unpaired_temporal_diff"
        else:
            # Works for ANY Y/Z/PSIS sparse line pattern because fast-scan X is contiguous
            lap_x = (y[..., :-2] - 2.0 * y[..., 1:-1] + y[..., 2:]) / np.sqrt(6.0)
            mid_x = 0.5 * (y[..., :-2] + y[..., 2:])
            valid = m[..., :-2] & m[..., 1:-1] & m[..., 2:]
            x_vals = np.maximum(mid_x[valid], 0.0)
            sq_res = lap_x[valid] ** 2
            source = "unpaired_fast_x_laplacian"

    if x_vals.size < min_bin_count:
        var_est = float(np.median(sq_res)) if sq_res.size else 1e-6
        return NoiseModelParams(alpha=0.0, read_var=max(var_est, 0.0), source=source, r2=None)

    # Quantile binning + robust median-based variance estimation (resists bright edges / spikes)
    edges = np.unique(np.quantile(x_vals, np.linspace(0.02, 0.98, n_bins + 1)))
    means, vars_, weights = [], [], []
    # For zero-mean Gaussian error e, median(e^2) = 0.4549364 * sigma^2
    chi2_med_factor = 0.454936423119572
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x_vals >= lo) & (x_vals < hi)
        cnt = int(sel.sum())
        if cnt < min_bin_count:
            continue
        means.append(float(np.mean(x_vals[sel])))
        if clean_ref is not None:
            vars_.append(float(np.mean(sq_res[sel])))
        else:
            # Robust to structural edges along X
            vars_.append(float(np.median(sq_res[sel]) / chi2_med_factor))
        weights.append(float(cnt))

    if len(means) < 2:
        rv = max(float(np.median(sq_res) / chi2_med_factor), 0.0)
        return NoiseModelParams(alpha=0.0, read_var=rv, source=source, r2=None)

    xm = np.asarray(means, dtype=np.float64)
    yv = np.asarray(vars_, dtype=np.float64)
    wt = np.asarray(weights, dtype=np.float64)
    wt = wt / wt.sum()

    # Weighted non-negative linear fit yv ~ alpha * xm + read_var (alpha >= 0, read_var >= 0)
    x_bar = float(np.sum(wt * xm))
    y_bar = float(np.sum(wt * yv))
    denom = float(np.sum(wt * (xm - x_bar) ** 2))
    alpha = float(np.sum(wt * (xm - x_bar) * (yv - y_bar)) / denom) if denom > 1e-12 else 0.0
    read_var = y_bar - alpha * x_bar

    if alpha < 0.0:
        alpha = 0.0
        read_var = max(y_bar, 0.0)
    elif read_var < 0.0:
        read_var = 0.0
        denom0 = float(np.sum(wt * xm * xm))
        alpha = max(float(np.sum(wt * xm * yv) / denom0) if denom0 > 1e-12 else 0.0, 0.0)

    pred = alpha * xm + read_var
    ss_res = float(np.sum(wt * (yv - pred) ** 2))
    ss_tot = float(np.sum(wt * (yv - y_bar) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 1.0

    return NoiseModelParams(alpha=alpha, read_var=read_var, source=source, r2=r2)


def hard_dc(mu: torch.Tensor, y_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Hard observation replacement (ablation comparator): ``M * Y + (1 - M) * mu``."""
    m = mask.to(dtype=mu.dtype)
    return m * y_obs.to(dtype=mu.dtype) + (1.0 - m) * mu


def expected_positive_part(mu_phys: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Analytic ``E[max(X, 0)]`` for ``X ~ N(mu_phys, sigma^2)``.

    With standardized ``z = mu_phys / sigma``:
        ``E[max(X, 0)] = mu_phys * Phi(z) + sigma * phi(z)``
    which is strictly positive for any ``sigma > 0`` (even when ``mu_phys <= 0``),
    removing the zero-variance dark-region hole of ``clamp(mu, 0)``.
    """
    s = torch.clamp(sigma, min=1e-12)
    z = mu_phys / s
    cdf = torch.special.ndtr(z)
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return (mu_phys * cdf + s * pdf).clamp_min(0.0)


def pg_soft_dc(
    mu: torch.Tensor,
    prior_var: torch.Tensor,
    y_obs: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float | torch.Tensor,
    read_var: float | torch.Tensor,
    dark_offset_norm: float | torch.Tensor = 0.0,
    eps: float = 1e-6,
    detach_shot_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Poisson-Gaussian Bayesian MMSE Soft Data Consistency.

    Physical convention (R4-01 P1-2): the network outputs ``mu`` and ``y_obs``
    in normalized units ``x = (F - offset) / scale``.  The physical fluorescence
    above detector dark pedestal is ``F - b0 = scale * (x + (offset - b0)/scale)``,
    so the mean physical signal in normalized units is
    ``mu_phys = mu + dark_offset_norm`` with ``dark_offset_norm = (offset - b0) / scale``.

    The Poisson shot variance uses the analytic expectation over the Gaussian
    prior ``X ~ N(mu_phys, sigma_prior^2)``:
        ``E[max(X, 0)] = mu_phys * Phi(z) + sigma_prior * phi(z)``
    and ``shot_var = alpha * E[max(X, 0)] + read_var`` (clamped at ``eps`` so a
    fitted ``read_var = 0`` never collapses the observation variance to zero in
    dark regions).

    Returns
    -------
    mu_dc : torch.Tensor
        Fused posterior mean prediction.
    var_post : torch.Tensor
        Conjugate posterior variance (strictly reduced on observed voxels).
    w_obs : torch.Tensor
        Observation trust weight ``sigma_prior^2 / (sigma_prior^2 + sigma_shot^2)``
        masked to observed voxels (0 on missing voxels), useful for diagnostics.
    """
    # Always perform the variance/fusion arithmetic in FP32.  Autocast may
    # supply float16/bfloat16 tensors here; doing the division in those dtypes
    # can underflow the read variance and produce NaN weights in low-photon
    # backgrounds.  Restore the caller's dtype at the API boundary.
    out_dtype = mu.dtype
    calc_dtype = torch.float32
    mu32 = mu.to(dtype=calc_dtype)
    m = mask.to(device=mu.device, dtype=calc_dtype)
    y = y_obs.to(device=mu.device, dtype=calc_dtype)
    pvar = prior_var.to(device=mu.device, dtype=calc_dtype).clamp_min(float(eps))

    mu_for_shot = mu32.detach() if detach_shot_mean else mu32
    pvar_for_shot = pvar.detach() if detach_shot_mean else pvar
    dark_offset = torch.as_tensor(dark_offset_norm, device=mu.device, dtype=calc_dtype)
    alpha_t = torch.as_tensor(alpha, device=mu.device, dtype=calc_dtype).clamp_min(0.0)
    rvar_t = torch.as_tensor(read_var, device=mu.device, dtype=calc_dtype).clamp_min(0.0)
    # DataLoader collates per-record overrides as shape (B,); make them
    # broadcast across channel/time/space rather than aligning with X.
    if alpha_t.ndim == 1 and alpha_t.shape[0] == mu.shape[0]:
        alpha_t = alpha_t.view(-1, *([1] * (mu.ndim - 1)))
    if rvar_t.ndim == 1 and rvar_t.shape[0] == mu.shape[0]:
        rvar_t = rvar_t.view(-1, *([1] * (mu.ndim - 1)))
    if dark_offset.ndim == 1 and dark_offset.shape[0] == mu.shape[0]:
        dark_offset = dark_offset.view(-1, *([1] * (mu.ndim - 1)))

    mu_phys = mu_for_shot + dark_offset
    prior_sigma = torch.sqrt(pvar_for_shot)
    expected_pos = expected_positive_part(mu_phys, prior_sigma)
    shot_var = (alpha_t * expected_pos + rvar_t).clamp_min(float(eps))
    denom = pvar + shot_var + float(eps)
    w = pvar / denom  # in (0, 1)
    w_obs = m * w

    mu_dc = m * (w * y + (1.0 - w) * mu32) + (1.0 - m) * mu32
    var_post = m * ((pvar * shot_var) / denom).clamp_min(float(eps)) + (1.0 - m) * pvar
    return mu_dc.to(dtype=out_dtype), var_post.to(dtype=out_dtype), w_obs.to(dtype=out_dtype)


class PoissonGaussianDC(nn.Module):
    """Configurable data-consistency projection module for v2 networks.

    ``mode``:
      - ``"pg_soft"``: Poisson-Gaussian Bayesian soft fusion (SPUR-MPM v2 default)
      - ``"hard"``: hard replacement on observed voxels (ablation baseline)
      - ``"none"``: pass-through (ablation baseline)
    """

    def __init__(
        self,
        mode: Literal["pg_soft", "hard", "none"] = "pg_soft",
        alpha: float = 0.01,
        read_var: float = 1e-4,
        learnable: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in ("pg_soft", "hard", "none"):
            raise ValueError(f"Unsupported DC mode {mode!r}; choose 'pg_soft', 'hard', or 'none'")
        self.mode = mode
        self.learnable = bool(learnable)
        self.eps = float(eps)

        init_alpha = max(float(alpha), 1e-7)
        init_rvar = max(float(read_var), 1e-8)
        # Parameterize in inverse-softplus space so alpha, read_var stay strictly positive
        raw_alpha = torch.tensor(float(np.log(np.expm1(init_alpha))), dtype=torch.float32)
        raw_rvar = torch.tensor(float(np.log(np.expm1(init_rvar))), dtype=torch.float32)

        if self.learnable:
            self.raw_alpha = nn.Parameter(raw_alpha)
            self.raw_read_var = nn.Parameter(raw_rvar)
        else:
            self.register_buffer("fixed_alpha", torch.tensor(float(alpha), dtype=torch.float32))
            self.register_buffer("fixed_read_var", torch.tensor(float(read_var), dtype=torch.float32))

    @property
    def current_alpha(self) -> torch.Tensor:
        if self.learnable:
            return F.softplus(self.raw_alpha)
        return self.fixed_alpha

    @property
    def current_read_var(self) -> torch.Tensor:
        if self.learnable:
            return F.softplus(self.raw_read_var)
        return self.fixed_read_var

    def forward(
        self,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        *,
        alpha_override: float | torch.Tensor | None = None,
        read_var_override: float | torch.Tensor | None = None,
        dark_offset_norm: float | torch.Tensor = 0.0,
    ) -> dict[str, torch.Tensor]:
        prior_var = torch.exp(log_var.clamp(-12.0, 6.0))
        if self.mode == "none":
            return {
                "mu": mu,
                "log_var": log_var,
                "var": prior_var,
                "w_obs": torch.zeros_like(mu),
            }
        if self.mode == "hard":
            mu_h = hard_dc(mu, y_obs, mask)
            return {
                "mu": mu_h,
                "log_var": log_var,
                "var": prior_var,
                "w_obs": mask.to(dtype=mu.dtype),
            }

        alpha = self.current_alpha if alpha_override is None else alpha_override
        rvar = self.current_read_var if read_var_override is None else read_var_override
        mu_dc, var_post, w_obs = pg_soft_dc(
            mu,
            prior_var,
            y_obs,
            mask,
            alpha=alpha,
            read_var=rvar,
            dark_offset_norm=dark_offset_norm,
            eps=self.eps,
        )
        return {
            "mu": mu_dc,
            "log_var": torch.log(var_post.clamp_min(self.eps)),
            "var": var_post,
            "w_obs": w_obs,
        }
