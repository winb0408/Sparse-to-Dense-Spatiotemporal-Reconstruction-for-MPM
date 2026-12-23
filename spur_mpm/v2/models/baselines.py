"""Fair parameter-matched baselines for Phase 1 & Phase 2 comparisons.

- ``UNet3DBaseline``: Standard single-branch isotropic 3D residual U-Net (used for
  both Phase 1 ``UNet-L1`` and Phase 2 ``3D-UNet-L1`` comparators).
- ``IRISStaticBaseline``: Frame-independent 2D anisotropic sparse-line reconstructor
  (no temporal sharing, no anatomy-dynamics decoupling, no PG-DC) representing
  static per-frame reconstruction baselines (IRIS-style).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spur_mpm.v2.models.blocks import pad_to_multiple_xy, pick_gn_groups, unpad_xy

__all__ = ["UNet3DBaseline", "IRISStaticBaseline"]


class _ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(pick_gn_groups(in_ch), in_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(pick_gn_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        )
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class UNet3DBaseline(nn.Module):
    """Parameter-matched standard 3D residual U-Net baseline (ZYX or TYX)."""

    def __init__(self, *, axes: str = "ZYX", base_channels: int = 24) -> None:
        super().__init__()
        if axes not in ("ZYX", "TYX"):
            raise ValueError(f"axes must be 'ZYX' or 'TYX', got {axes!r}")
        self.axes = axes
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4

        self.stem = nn.Conv3d(3, c1, kernel_size=3, padding=1, bias=False)
        self.enc1 = _ConvBlock3D(c1, c1)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False)
        self.enc2 = _ConvBlock3D(c2, c2)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False)
        self.bot = _ConvBlock3D(c3, c3)
        self.dec2 = _ConvBlock3D(c3 + c2, c2)
        self.dec1 = _ConvBlock3D(c2 + c1, c1)
        self.head = nn.Sequential(
            nn.GroupNorm(pick_gn_groups(c1), c1),
            nn.SiLU(inplace=True),
            nn.Conv3d(c1, 1, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _up_xy(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        b, c, d, h, w = x.shape
        y = F.interpolate(x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w), size=hw, mode="bilinear", align_corners=False)
        return y.reshape(b, d, c, hw[0], hw[1]).permute(0, 2, 1, 3, 4).to(dtype=x.dtype)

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
        del y_obs, cond, alpha_override, read_var_override, dark_offset_norm
        x_in = torch.cat([i0, mask.to(dtype=i0.dtype), dist_map.to(dtype=i0.dtype)], dim=1)
        x_pad, pads = pad_to_multiple_xy(x_in, mult=4)
        e1 = self.enc1(self.stem(x_pad))
        e2 = self.enc2(self.down1(e1))
        bn = self.bot(self.down2(e2))
        d2 = self.dec2(torch.cat([self._up_xy(bn, e2.shape[-2:]), e2], dim=1))
        del bn, e2
        d1 = self.dec1(torch.cat([self._up_xy(d2, e1.shape[-2:]), e1], dim=1))
        del d2, e1
        d1 = unpad_xy(d1, pads)
        delta = self.head(d1)
        mu = i0 + delta
        log_var = torch.full_like(mu, -4.0)
        return {
            "mu": mu,
            "mu_raw": mu,
            "delta_mu": delta,
            "log_var": log_var,
            "log_var_prior": log_var,
            "var": torch.exp(log_var),
            "w_obs": torch.zeros_like(mu),
        }


class _Aniso2DBlock(nn.Module):
    """Per-frame anisotropic 2D residual block emphasizing slow-scan Y axis (5x3 + 3x3)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(pick_gn_groups(in_ch), in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=(5, 3), padding=(2, 1), bias=False),
            nn.GroupNorm(pick_gn_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=(3, 3), padding=(1, 1), bias=False),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class IRISStaticBaseline(nn.Module):
    """Frame-independent anisotropic 2D sparse reconstruction baseline (TYX)."""

    axes: str = "TYX"
    temporal_downsampling_factor: int = 1

    def __init__(self, *, base_channels: int = 32) -> None:
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4
        self.stem = nn.Conv2d(3, c1, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.enc1 = _Aniso2DBlock(c1, c1)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = _Aniso2DBlock(c2, c2)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.bot = _Aniso2DBlock(c3, c3)
        self.dec2 = _Aniso2DBlock(c3 + c2, c2)
        self.dec1 = _Aniso2DBlock(c2 + c1, c1)
        self.head = nn.Sequential(
            nn.GroupNorm(pick_gn_groups(c1), c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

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
        del y_obs, cond, alpha_override, read_var_override, dark_offset_norm
        b, _, t, h, w = i0.shape
        x_in = torch.cat([i0, mask.to(dtype=i0.dtype), dist_map.to(dtype=i0.dtype)], dim=1)
        x_pad, pads = pad_to_multiple_xy(x_in, mult=4)
        hp, wp = x_pad.shape[-2], x_pad.shape[-1]
        x2d = x_pad.permute(0, 2, 1, 3, 4).reshape(b * t, 3, hp, wp)

        e1 = self.enc1(self.stem(x2d))
        e2 = self.enc2(self.down1(e1))
        bn = self.bot(self.down2(e2))
        d2 = self.dec2(torch.cat([F.interpolate(bn, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        delta = self.head(d1).reshape(b, t, 1, hp, wp).permute(0, 2, 1, 3, 4)
        delta = unpad_xy(delta, pads)
        mu = i0 + delta
        log_var = torch.full_like(mu, -4.0)
        return {
            "mu": mu,
            "mu_raw": mu,
            "delta_mu": delta,
            "log_var": log_var,
            "log_var_prior": log_var,
            "var": torch.exp(log_var),
            "w_obs": torch.zeros_like(mu),
        }
