"""AD-Recon-Func: Anatomy-Dynamics Decoupled Functional Reconstruction Network (TYX).

Implements Innovation 2a of SPUR-MPM v2:
- Strictly functional 2D+T ``TYX`` mode (never shares semantics with structural ``ZYX``).
- Module A (``MaskNormalizedBaselineAnchor``): self-consistently builds spike-resistant
  local anatomy baseline ``B_t(y, x)`` and coverage ``C_t(y, x)`` from PSIS frames
  without requiring an external dense pre-scan reference stack.
- Module B (Factorized Spatiotemporal Dynamics Net): takes pure residual fluctuations
  ``ΔY_t = M_t ⊙ (Y_t - B_t)`` plus ``[M_t, B_t, C_t, Δy_dist]``, explicitly separates
  spatial ``(1, 3, 3)`` and narrow temporal ``(3, 1, 1)`` convolutions, and **strictly
  forbids temporal downsampling/pooling** at every stage to prevent transient blurring.
- Anatomy-Gated Spatial Attention suppresses cross-soma signal bleed into missing rows.
- Outputs ``mu = B_t + delta_mu`` and heteroscedastic ``log_var``, fused via PG-DC.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from spur_mpm.v2.models.blocks import (
    AnatomyGatedSpatialAttention,
    AnisoFactorizedResBlock,
    MaskNormalizedBaselineAnchor,
    pad_to_multiple_xy,
    pick_gn_groups,
    unpad_xy,
)
from spur_mpm.v2.physics.pg_dc import PoissonGaussianDC

__all__ = ["ADReconFunc"]


class ADReconFunc(nn.Module):
    """Anatomy-dynamics decoupled 2D+T calcium reconstruction network (~1.3M params)."""

    axes: str = "TYX"
    temporal_downsampling_factor: int = 1  # Hard architectural invariant

    def __init__(
        self,
        *,
        base_channels: int = 32,
        baseline_window_radius: int = 6,
        use_anatomy_gate: bool = True,
        use_baseline_anchor: bool = True,
        dc_mode: Literal["pg_soft", "hard", "none"] = "pg_soft",
        pg_alpha: float = 0.01,
        pg_read_var: float = 1e-4,
        pg_learnable: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_anatomy_gate = bool(use_anatomy_gate)
        self.use_baseline_anchor = bool(use_baseline_anchor)

        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4

        self.anchor = MaskNormalizedBaselineAnchor(window_radius=baseline_window_radius)

        # Input channels: [delta_y (or y_obs), mask, baseline, coverage, dist_y]
        self.stem = nn.Conv3d(5, c1, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)

        # Spatial-ONLY downsampling (1, 2, 2): NEVER downsamples temporal axis T!
        self.enc1 = AnisoFactorizedResBlock(c1, c1, cond_dim=0, temporal_kernel=3, dropout=dropout)
        self.gate1 = AnatomyGatedSpatialAttention(c1) if self.use_anatomy_gate else nn.Identity()

        self.down1 = nn.Conv3d(c1, c2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False)
        self.enc2 = AnisoFactorizedResBlock(c2, c2, cond_dim=0, temporal_kernel=3, dropout=dropout)
        self.gate2 = AnatomyGatedSpatialAttention(c2) if self.use_anatomy_gate else nn.Identity()

        self.down2 = nn.Conv3d(c2, c3, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False)
        self.bot1 = AnisoFactorizedResBlock(c3, c3, cond_dim=0, temporal_kernel=3, dropout=dropout)
        self.bot2 = AnisoFactorizedResBlock(c3, c3, cond_dim=0, temporal_kernel=3, dropout=dropout)

        self.dec2 = AnisoFactorizedResBlock(c3 + c2, c2, cond_dim=0, temporal_kernel=3, dropout=dropout)
        self.dec1 = AnisoFactorizedResBlock(c2 + c1, c1, cond_dim=0, temporal_kernel=3, dropout=dropout)
        self.gate_out = AnatomyGatedSpatialAttention(c1) if self.use_anatomy_gate else nn.Identity()

        self.head_norm = nn.GroupNorm(pick_gn_groups(c1), c1)
        self.head_act = nn.SiLU(inplace=True)
        self.delta_head = nn.Conv3d(c1, 1, kernel_size=1)
        self.logvar_head = nn.Conv3d(c1, 1, kernel_size=1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -4.0)

        self.pg_dc = PoissonGaussianDC(
            mode=dc_mode,
            alpha=pg_alpha,
            read_var=pg_read_var,
            learnable=pg_learnable,
        )

    @staticmethod
    def _upsample_xy(x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        up = F.interpolate(x2d, size=target_hw, mode="bilinear", align_corners=False)
        return up.reshape(b, t, c, target_hw[0], target_hw[1]).permute(0, 2, 1, 3, 4)

    def _apply_gate(self, gate: nn.Module, feat: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
        if isinstance(gate, AnatomyGatedSpatialAttention):
            return gate(feat, baseline)
        return feat

    def forward(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0: torch.Tensor,
        dist_map: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,  # unused in TYX, accepted for uniform signature
        alpha_override: float | torch.Tensor | None = None,
        read_var_override: float | torch.Tensor | None = None,
        dark_offset_norm: float | torch.Tensor = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on 5D functional movies ``(B, 1, T, Y, X)``."""
        del cond
        if y_obs.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, 1, T, Y, X), got {tuple(y_obs.shape)}")
        m = mask.to(dtype=y_obs.dtype)

        if self.use_baseline_anchor:
            baseline, coverage, delta_y = self.anchor(y_obs, m, i0)
        else:
            baseline = i0
            coverage = m
            delta_y = m * (y_obs - i0)

        x_in = torch.cat([delta_y, m, baseline, coverage, dist_map.to(dtype=y_obs.dtype)], dim=1)
        x_pad, pads = pad_to_multiple_xy(x_in, mult=4)
        b_pad, _ = pad_to_multiple_xy(baseline, mult=4)

        s0 = self.stem(x_pad)
        e1 = self._apply_gate(self.gate1, self.enc1(s0), b_pad)
        e2 = self._apply_gate(self.gate2, self.enc2(self.down1(e1)), b_pad)
        bn = self.bot2(self.bot1(self.down2(e2)))

        u2 = self._upsample_xy(bn, e2.shape[-2:])
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self._upsample_xy(d2, e1.shape[-2:])
        d1 = self._apply_gate(self.gate_out, self.dec1(torch.cat([u1, e1], dim=1)), b_pad)

        d1 = unpad_xy(d1, pads)
        feat = self.head_act(self.head_norm(d1))
        delta_mu = self.delta_head(feat)
        mu_raw = baseline + delta_mu
        log_var_prior = self.logvar_head(feat).clamp(-10.0, 4.0)

        dc_out = self.pg_dc(
            mu_raw,
            log_var_prior,
            y_obs,
            m,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
        return {
            "mu": dc_out["mu"],
            "mu_raw": mu_raw,
            "baseline": baseline,
            "delta_mu": delta_mu,
            "coverage": coverage,
            "log_var": dc_out["log_var"],
            "log_var_prior": log_var_prior,
            "var": dc_out["var"],
            "w_obs": dc_out["w_obs"],
        }
