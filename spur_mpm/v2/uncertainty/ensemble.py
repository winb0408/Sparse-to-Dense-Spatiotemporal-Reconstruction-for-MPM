"""Deep Ensemble uncertainty decomposition (Aleatoric + Epistemic)."""

from __future__ import annotations

import numpy as np

__all__ = ["aggregate_deep_ensemble"]


def aggregate_deep_ensemble(
    means: list[np.ndarray] | np.ndarray,
    aleatoric_vars: list[np.ndarray] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Combine M ensemble member predictions into mean and decomposed variances.

    Follows the law of total variance:
        mean     = (1/M) * sum_m mu_m
        var_epi  = (1/M) * sum_m (mu_m - mean)^2
        var_alea = (1/M) * sum_m sigma_alea_m^2   (zeros if deterministic ensemble)
        var_tot  = var_alea + var_epi
    """
    mu_stack = np.asarray(means, dtype=np.float64)
    if mu_stack.ndim < 2:
        raise ValueError(f"Expected stacked member predictions (M, ...), got {mu_stack.shape}")
    mean = np.mean(mu_stack, axis=0)
    var_epi = np.mean((mu_stack - mean[None, ...]) ** 2, axis=0)

    if aleatoric_vars is None:
        var_alea = np.zeros_like(var_epi)
    else:
        alea_stack = np.asarray(aleatoric_vars, dtype=np.float64)
        if alea_stack.shape != mu_stack.shape:
            raise ValueError(
                f"aleatoric_vars shape {alea_stack.shape} != means shape {mu_stack.shape}"
            )
        var_alea = np.mean(np.maximum(alea_stack, 0.0), axis=0)

    var_tot = var_alea + var_epi
    return {
        "mean": mean.astype(np.float32),
        "var_alea": var_alea.astype(np.float32),
        "var_epi": var_epi.astype(np.float32),
        "var_total": var_tot.astype(np.float32),
        "std_total": np.sqrt(np.maximum(var_tot, 1e-12)).astype(np.float32),
    }
