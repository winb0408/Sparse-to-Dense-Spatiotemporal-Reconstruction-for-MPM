"""Tests for Poisson-Gaussian Soft Data Consistency (PG-DC) and noise estimation."""

from __future__ import annotations

import numpy as np
import torch

from spur_mpm.v2.physics.pg_dc import (
    PoissonGaussianDC,
    estimate_poisson_gaussian_params,
    pg_soft_dc,
)
from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask


def test_pg_soft_dc_high_snr_preserves_peaks_and_low_snr_denoises():
    # High SNR peak: prior_var=0.25, shot_var ~ 1e-4 -> w_obs close to 1 (no peak damping!)
    mu = torch.tensor([[[[[0.5]]]]], requires_grad=True)
    prior_var = torch.tensor([[[[[0.25]]]]])
    y_obs = torch.tensor([[[[[1.0]]]]])
    mask = torch.ones_like(mu)

    mu_hi, var_hi, w_hi = pg_soft_dc(mu, prior_var, y_obs, mask, alpha=1e-4, read_var=1e-5)
    assert float(w_hi.item()) > 0.99
    assert float(mu_hi.item()) > 0.99
    assert float(var_hi.item()) < float(prior_var.item())

    # Low SNR deep 3P background: prior_var=0.01, shot_var ~ 0.5 -> w_obs small (suppresses striping!)
    mu_lo, var_lo, w_lo = pg_soft_dc(mu, torch.tensor([[[[[0.01]]]]]), y_obs, mask, alpha=0.5, read_var=0.25)
    assert float(w_lo.item()) < 0.05
    assert abs(float(mu_lo.item()) - 0.5) < 0.05

    # Missing voxel: untouched
    mu_m, var_m, w_m = pg_soft_dc(mu, prior_var, y_obs, torch.zeros_like(mu), alpha=0.1, read_var=0.01)
    assert torch.allclose(mu_m, mu)
    assert torch.allclose(var_m, prior_var)
    assert float(w_m.item()) == 0.0

    # R2-01: compute in FP32, then restore the caller's low-precision dtype.
    mu16 = mu.detach().half().requires_grad_(True)
    out16 = pg_soft_dc(mu16, prior_var.half(), y_obs.half(), mask.half(), alpha=0.1, read_var=1e-4)
    assert all(x.dtype == torch.float16 for x in out16)
    assert all(torch.isfinite(x.float()).all() for x in out16)


def test_pg_dc_module_modes_and_gradients():
    for mode in ("pg_soft", "hard", "none"):
        dc = PoissonGaussianDC(mode=mode, alpha=0.02, read_var=1e-3, learnable=(mode == "pg_soft"))
        mu = torch.randn(2, 1, 4, 8, 8, requires_grad=True)
        log_var = torch.full((2, 1, 4, 8, 8), -3.0, requires_grad=True)
        y_obs = torch.randn(2, 1, 4, 8, 8)
        mask = (torch.rand(2, 1, 4, 8, 8) > 0.5).float()

        out = dc(mu, log_var, y_obs, mask)
        loss = out["mu"].pow(2).mean() + out["log_var"].pow(2).mean()
        loss.backward()
        assert torch.isfinite(mu.grad).all()
        assert torch.isfinite(log_var.grad).all()
        if mode == "pg_soft":
            assert dc.raw_alpha.grad is not None and torch.isfinite(dc.raw_alpha.grad)


def test_poisson_gaussian_noise_estimator_paired_and_unpaired_sparse():
    rng = np.random.default_rng(42)
    t, h, w = 24, 64, 64
    # Smooth spatial gradient so X-Laplacian sees pure noise even on sparse PSIS rows
    gx = np.linspace(0.05, 1.0, w, dtype=np.float64)[None, None, :]
    clean = np.broadcast_to(gx, (t, h, w)).copy()

    true_alpha = 0.04
    true_read_var = 0.005
    std = np.sqrt(true_alpha * clean + true_read_var)
    noisy = clean + rng.normal(0.0, std)

    # 1. Paired calibration (e.g. MPM-3P-SQH / FMD)
    p_est = estimate_poisson_gaussian_params(noisy, clean_ref=clean)
    assert abs(p_est.alpha - true_alpha) < 0.008
    assert abs(p_est.read_var - true_read_var) < 0.003
    assert p_est.r2 is not None and p_est.r2 > 0.95

    # 2. Unpaired under sparse PSIS mask (only 25% of Y lines observed!)
    mask = generate_mask((t, h, w), SamplingSpecV2(axes="TYX", pattern="psis", ky=4))
    u_est = estimate_poisson_gaussian_params(noisy, mask=mask, axes="TYX")
    assert abs(u_est.alpha - true_alpha) < 0.015
    assert abs(u_est.read_var - true_read_var) < 0.006
