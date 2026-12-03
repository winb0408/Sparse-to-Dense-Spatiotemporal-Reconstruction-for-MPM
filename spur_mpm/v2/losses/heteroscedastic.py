"""Numerically stable heteroscedastic Gaussian / beta-NLL loss."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

__all__ = ["HeteroscedasticNLLLoss"]


class HeteroscedasticNLLLoss(nn.Module):
    """Gaussian heteroscedastic negative log-likelihood with optional beta-NLL weighting.

    With ``beta = 0.0``, this is exact Gaussian NLL:
        0.5 * ((mu - target)^2 / var + log_var)
    With ``beta = 0.5`` (Seitzer et al., ICLR 2022), multiplying by ``detach(var^beta)``
    prevents noisy pixels from suppressing mean-head gradients while preserving the
    exact MSE-matching variance optimum ``var* = E[(mu - target)^2 | x]``.
    """

    def __init__(
        self,
        *,
        beta: float = 0.5,
        min_log_var: float = -10.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__()
        self.beta = float(beta)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)

    def forward(
        self,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
        weight_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lv = log_var.clamp(self.min_log_var, self.max_log_var)
        var = torch.exp(lv)
        sq_err = (mu - target) ** 2
        nll = 0.5 * (sq_err / var + lv + math.log(2.0 * math.pi))
        if self.beta > 0.0:
            nll = nll * (var.detach() ** self.beta)
        if weight_mask is not None:
            w = weight_mask.to(dtype=mu.dtype)
            return (nll * w).sum() / w.sum().clamp_min(1.0)
        return nll.mean()
