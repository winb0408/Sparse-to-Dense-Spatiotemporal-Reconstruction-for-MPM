"""Physics operators for SPUR-MPM v2 (Poisson-Gaussian Soft Data Consistency)."""

from spur_mpm.v2.physics.pg_dc import (
    NoiseModelParams,
    PoissonGaussianDC,
    estimate_poisson_gaussian_params,
    hard_dc,
    pg_soft_dc,
)

__all__ = [
    "NoiseModelParams",
    "PoissonGaussianDC",
    "estimate_poisson_gaussian_params",
    "hard_dc",
    "pg_soft_dc",
]
