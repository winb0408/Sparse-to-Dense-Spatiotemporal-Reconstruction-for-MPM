"""AD-Recon-Struct: Anisotropic Factorized Structural Reconstruction Network (ZYX).

Implements Innovation 2b of SPUR-MPM v2:
- Strictly structural 3D ``ZYX`` mode (never mixed with functional ``TYX``).
- Lightweight ~1.3M-parameter factorized residual U-Net (spatial (1,3,3) + axial (3,1,1)).
- Slice-wise FiLM conditioning on physical voxel anisotropy ratio ``log(dz/dy)`` and
  normalized imaging depth ``z / Z_max`` so a single architecture handles Dryad 3P
  (5:1), MiniVess (~2:1), and DeepD3 (~1–3:1).
- Dual output head: residual mean ``mu = I0 + delta_mu`` and heteroscedastic
  ``log_var_prior``, followed by differentiable Poisson-Gaussian Soft Data Consistency
  (PG-DC).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from spur_mpm.v2.models.blocks import (
    AnisoFactorizedResBlock,
    LocalWindowAttentionBlock3D,
    pad_to_multiple_xy,
    pick_gn_groups,
    unpad_xy,
)
from spur_mpm.v2.physics.pg_dc import PoissonGaussianDC

__all__ = ["ADReconStruct"]


class ADReconStruct(nn.Module):
    """Factorized anisotropic 3D U-Net with FiLM physics conditioning and PG-DC."""

    axes: str = "ZYX"

    def __init__(
        self,
        *,
        in_channels: int = 3,
        base_channels: int = 32,
        cond_dim: int = 2,
        dc_mode: Literal["pg_soft", "hard", "none"] = "pg_soft",
        pg_alpha: float = 0.01,
        pg_read_var: float = 1e-4,
        pg_learnable: bool = False,
        dropout: float = 0.0,
        bot2_type: Literal["resblock", "window_attn"] = "resblock",
    ) -> None:
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4

        self.stem = nn.Conv3d(in_channels, c1, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)

        # Encoder: XY-only downsampling to preserve axial Z sampling resolution
        self.enc1 = AnisoFactorizedResBlock(c1, c1, cond_dim=cond_dim, dropout=dropout)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False)
        self.enc2 = AnisoFactorizedResBlock(c2, c2, cond_dim=cond_dim, dropout=dropout)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False)

        # Bottleneck
        self.bot1 = AnisoFactorizedResBlock(c3, c3, cond_dim=cond_dim, dropout=dropout)
        self.bot2_type = str(bot2_type)
        if bot2_type == "window_attn":
            # R4-04: replace bot2 with local (4,8,8) 3D window attention + conv hybrid.
            # Input features already carry anatomy/distance/mask; GT is never used.
            self.bot2 = LocalWindowAttentionBlock3D(c3, window=(4, 8, 8), num_heads=4)
        elif bot2_type == "resblock":
            self.bot2 = AnisoFactorizedResBlock(c3, c3, cond_dim=cond_dim, dropout=dropout)
        else:
            raise ValueError(f"Unsupported bot2_type {bot2_type!r}; use 'resblock' or 'window_attn'")

        # Decoder
        self.dec2 = AnisoFactorizedResBlock(c3 + c2, c2, cond_dim=cond_dim, dropout=dropout)
        self.dec1 = AnisoFactorizedResBlock(c2 + c1, c1, cond_dim=cond_dim, dropout=dropout)

        self.head_norm = nn.GroupNorm(pick_gn_groups(c1), c1)
        self.head_act = nn.SiLU(inplace=True)
        self.mean_head = nn.Conv3d(c1, 1, kernel_size=1)
        self.logvar_head = nn.Conv3d(c1, 1, kernel_size=1)
        # Initialize residual mean near 0 (starts at I0 warm start) and log_var ~ -4 (sigma ~ 0.13)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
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
        b, c, d, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        up = F.interpolate(x2d, size=target_hw, mode="bilinear", align_corners=False)
        return up.reshape(b, d, c, target_hw[0], target_hw[1]).permute(0, 2, 1, 3, 4)

    def forward(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0: torch.Tensor,
        dist_map: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        alpha_override: float | torch.Tensor | None = None,
        read_var_override: float | torch.Tensor | None = None,
        dark_offset_norm: float | torch.Tensor = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on 5D structural volumes ``(B, 1, Z, Y, X)``."""
        if y_obs.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, 1, Z, Y, X), got {tuple(y_obs.shape)}")
        b, _, z, h, w = y_obs.shape
        if cond is None:
            # Default conditioning: log(1.0) = 0 anisotropy, linear depth [0, 1]
            depth = torch.linspace(0.0, 1.0, z, device=y_obs.device, dtype=y_obs.dtype)
            aniso = torch.zeros(z, device=y_obs.device, dtype=y_obs.dtype)
            cond = torch.stack([aniso, depth], dim=0).unsqueeze(0).expand(b, -1, -1)

        x_in = torch.cat([i0, mask.to(dtype=i0.dtype), dist_map.to(dtype=i0.dtype)], dim=1)
        x_pad, pads = pad_to_multiple_xy(x_in, mult=4)

        s0 = self.stem(x_pad)
        e1 = self.enc1(s0, cond)
        del s0
        e2 = self.enc2(self.down1(e1), cond)
        b1 = self.bot1(self.down2(e2), cond)
        if self.bot2_type == "window_attn":
            bn = self.bot2(b1)
        else:
            bn = self.bot2(b1, cond)

        u2 = self._upsample_xy(bn, e2.shape[-2:]).to(dtype=e2.dtype)
        del bn
        d2 = self.dec2(torch.cat([u2, e2], dim=1), cond)
        del u2, e2
        u1 = self._upsample_xy(d2, e1.shape[-2:]).to(dtype=e1.dtype)
        del d2
        d1 = self.dec1(torch.cat([u1, e1], dim=1), cond)
        del u1, e1

        d1 = unpad_xy(d1, pads)
        feat = self.head_act(self.head_norm(d1))
        delta_mu = self.mean_head(feat)
        mu_raw = i0 + delta_mu
        log_var_prior = self.logvar_head(feat).clamp(-10.0, 4.0)

        dc_out = self.pg_dc(
            mu_raw,
            log_var_prior,
            y_obs,
            mask,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
        return {
            "mu": dc_out["mu"],
            "mu_raw": mu_raw,
            "delta_mu": delta_mu,
            "log_var": dc_out["log_var"],
            "log_var_prior": log_var_prior,
            "var": dc_out["var"],
            "w_obs": dc_out["w_obs"],
        }
