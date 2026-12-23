"""Shared lightweight factorized blocks for SPUR-MPM v2 networks.

Contains:
- ``AnisoFactorizedResBlock``: explicit (1, 3, 3) spatial + (3, 1, 1) axial/temporal
  residual block with GroupNorm, SiLU, and optional slice-wise FiLM conditioning.
- ``MaskNormalizedBaselineAnchor``: self-consistent spike-resistant local static
  baseline aggregator B_t(y, x) and coverage map C_t(y, x) from sparse PSIS streams
  (no external dense pre-scan required).
- ``AnatomyGatedSpatialAttention``: local 3x3 bilateral spatial attention gated by
  anatomy baseline features B_t to suppress cross-soma temporal signal bleeding.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

__all__ = [
    "pick_gn_groups",
    "pad_to_multiple_xy",
    "unpad_xy",
    "AnisoFactorizedResBlock",
    "MaskNormalizedBaselineAnchor",
    "AnatomyGatedSpatialAttention",
]


def pick_gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def pad_to_multiple_xy(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Reflect-pad the last two spatial dims (Y, X) to multiples of ``mult``."""
    h, w = x.shape[-2], x.shape[-1]
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, (0, 0)
    mode = "reflect" if (h > ph and w > pw) else "replicate"
    pad_tuple = (0, pw, 0, ph, 0, 0) if x.ndim == 5 else (0, pw, 0, ph)
    return F.pad(x, pad_tuple, mode=mode), (ph, pw)


def unpad_xy(x: torch.Tensor, pads: tuple[int, int]) -> torch.Tensor:
    ph, pw = pads
    h_end = x.shape[-2] - ph if ph > 0 else x.shape[-2]
    w_end = x.shape[-1] - pw if pw > 0 else x.shape[-1]
    return x[..., :h_end, :w_end]


class AnisoFactorizedResBlock(nn.Module):
    """Factorized 3D residual block: spatial (1, 3, 3) + axial/temporal (3, 1, 1).

    Supports optional per-slice FiLM conditioning ``cond`` of shape ``(B, C_cond, D)``
    or global ``(B, C_cond)`` (e.g., voxel anisotropy ratio + normalized Z depth).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        cond_dim: int = 0,
        temporal_kernel: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.cond_dim = int(cond_dim)
        tk = int(temporal_kernel)
        tp = tk // 2

        self.norm1 = nn.GroupNorm(pick_gn_groups(in_ch), in_ch)
        self.conv_xy = nn.Conv3d(in_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm2 = nn.GroupNorm(pick_gn_groups(out_ch), out_ch)
        self.conv_ax = nn.Conv3d(out_ch, out_ch, kernel_size=(tk, 1, 1), padding=(tp, 0, 0), bias=False)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

        if self.cond_dim > 0:
            self.film = nn.Sequential(
                nn.Linear(self.cond_dim, out_ch * 2),
                nn.SiLU(inplace=True),
                nn.Linear(out_ch * 2, out_ch * 2),
            )
            # Zero-init final FiLM layer so conditioning starts as identity
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        else:
            self.film = None

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv_xy(self.act(self.norm1(x)))
        h = self.norm2(h)
        if self.film is not None and cond is not None:
            if cond.ndim == 2:
                # (B, C_cond) -> (B, 2*out_ch, 1, 1, 1)
                gamma_beta = self.film(cond).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            elif cond.ndim == 3:
                # (B, C_cond, D) -> apply linear along last dim -> (B, 2*out_ch, D, 1, 1)
                gamma_beta = self.film(cond.transpose(1, 2)).transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
            else:
                raise ValueError(f"Expected 2D or 3D cond tensor, got shape {tuple(cond.shape)}")
            gamma, beta = gamma_beta.chunk(2, dim=1)
            h = h * (1.0 + gamma) + beta
        h = self.conv_ax(self.drop(self.act(h)))
        return h + self.skip(x)


class MaskNormalizedBaselineAnchor(nn.Module):
    """Module A of AD-Recon-Func: local anatomy baseline B_t(y, x) from sparse stream.

    Aggregates observed rows over a symmetric temporal window ``[t-W, t+W]`` with:
    1. Mask-normalized temporal Gaussian kernel (gives exact 100% spatial coverage
       under PSIS whenever ``2*W + 1 >= ky``).
    2. One spike-resistant asymmetric down-weighting pass: positive calcium transients
       ``ReLU(Y - B_init)`` are down-weighted so bright spikes do not inflate B_t.
    3. Graceful fallback to ``i0`` where local temporal coverage is near zero (e.g.,
       permanently skipped rows under static line-skipping baselines).
    """

    def __init__(self, window_radius: int = 6, spike_scale_init: float = 0.25) -> None:
        super().__init__()
        self.window_radius = max(1, int(window_radius))
        k = 2 * self.window_radius + 1
        t = torch.arange(-self.window_radius, self.window_radius + 1, dtype=torch.float32)
        sigma = max(1.0, self.window_radius / 2.0)
        weights = torch.exp(-0.5 * (t / sigma) ** 2)
        weights = weights / weights.sum()
        self.register_buffer("temporal_kernel", weights.view(1, 1, k, 1, 1))
        self.log_spike_scale = nn.Parameter(torch.tensor(math.log(max(spike_scale_init, 1e-3))))

    def _temporal_conv(self, x: torch.Tensor) -> torch.Tensor:
        r = self.window_radius
        t_len = x.shape[2]
        if t_len == 1:
            return x
        # Pad along temporal dimension only using replicate at boundaries
        pad_r = min(r, t_len - 1)
        if pad_r == r:
            x_pad = F.pad(x, (0, 0, 0, 0, r, r), mode="replicate")
            return F.conv3d(x_pad, self.temporal_kernel)
        # Short clip fallback: slice & renormalize kernel to available temporal window
        k = self.temporal_kernel[:, :, r - pad_r : r + pad_r + 1]
        k = k / k.sum().clamp_min(1e-6)
        x_pad = F.pad(x, (0, 0, 0, 0, pad_r, pad_r), mode="replicate")
        return F.conv3d(x_pad, k)

    def forward(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0_fallback: torch.Tensor,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(baseline B_t, coverage C_t, residual_obs ΔY_t)``."""
        m = mask.to(dtype=y_obs.dtype)
        # Pass 1: mask-normalized temporal mean
        coverage = self._temporal_conv(m).clamp(0.0, 1.0)
        num1 = self._temporal_conv(m * y_obs)
        b_init = num1 / (coverage + eps)
        # Blend fallback where coverage is near zero (static skipped rows)
        has_cov = (coverage > 1e-3).to(dtype=y_obs.dtype)
        b_init = has_cov * b_init + (1.0 - has_cov) * i0_fallback

        # Pass 2: asymmetric positive-transient downweighting (calcium spikes are > 0)
        tau = torch.exp(self.log_spike_scale).clamp(0.02, 5.0)
        pos_excess = F.relu(y_obs - b_init.detach())
        robust_w = m * torch.exp(-pos_excess / tau)
        denom2 = self._temporal_conv(robust_w)
        num2 = self._temporal_conv(robust_w * y_obs)
        b_robust = num2 / (denom2 + eps)

        valid2 = (denom2 > 1e-4).to(dtype=y_obs.dtype)
        baseline = valid2 * b_robust + (1.0 - valid2) * b_init
        delta_y = m * (y_obs - baseline)
        return baseline, coverage, delta_y


class AnatomyGatedSpatialAttention(nn.Module):
    """Anatomy-boundary-gated local 3x3 spatial attention to suppress cross-soma bleed.

    Computes 3x3 neighbor affinities strictly from the anatomy baseline ``B_t`` and
    its spatial gradients ``(|∂y B_t|, |∂x B_t|)``, then aggregates dynamics features
    within anatomically coherent compartments while blocking bleed across cell borders.
    """

    def __init__(self, channels: int, anat_dim: int = 16) -> None:
        super().__init__()
        self.channels = int(channels)
        self.anat_proj = nn.Sequential(
            nn.Conv3d(3, anat_dim, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.GroupNorm(pick_gn_groups(anat_dim), anat_dim),
            nn.SiLU(inplace=True),
            nn.Conv3d(anat_dim, anat_dim, kernel_size=1, bias=True),
        )
        self.val_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _anatomy_grad_features(baseline: torch.Tensor) -> torch.Tensor:
        """Build 3-channel ``[B, |∂y B|, |∂x B|]`` tensor.

        R4-01 P1-2: gradients computed in FP32 so a large baseline value (e.g.
        an exploding feature scale under AMP float16) cannot overflow the
        subtraction/abs before it reaches the attention block.
        """
        out_dtype = baseline.dtype
        b = baseline.float()
        dy = torch.zeros_like(b)
        dx = torch.zeros_like(b)
        if b.shape[-2] > 1:
            dy[..., 1:, :] = (b[..., 1:, :] - b[..., :-1, :]).abs()
        if b.shape[-1] > 1:
            dx[..., :, 1:] = (b[..., :, 1:] - b[..., :, :-1]).abs()
        return torch.cat([b, dy, dx], dim=1).to(dtype=out_dtype)

    def _aggregate_3x3(self, anat: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        # R4-01 P1-2: run the quadratic similarity and 9-neighbor weighted sum in
        # FP32.  Under AMP float16 autocast, squared anatomy distances and the
        # 9x attention-weighted feature sum overflow float16 (|val| grows past
        # ~7k -> 9*val > 65504 -> inf/nan at update ~560 of No-DC runs).  FP32
        # arithmetic is mathematically equivalent and removes that overflow path
        # without changing the operating point or clipping any output.
        out_dtype = val.dtype
        anat32 = anat.float()
        val32 = val.float()
        h, w = val32.shape[-2], val32.shape[-1]
        anat_pad = F.pad(anat32, (1, 1, 1, 1, 0, 0), mode="replicate")
        val_pad = F.pad(val32, (1, 1, 1, 1, 0, 0), mode="replicate")
        inv_temp = torch.exp(-self.log_temp.float()).clamp(0.1, 10.0) / math.sqrt(float(anat32.shape[1]))

        logits = []
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                a_nb = anat_pad[..., dy : dy + h, dx : dx + w]
                # Negative squared L2 distance in anatomy embedding space:
                # 0 when identical anatomy (same soma), strongly negative across boundary!
                sim = -((anat32 - a_nb) ** 2).sum(dim=1, keepdim=True) * inv_temp
                logits.append(sim)

        attn = torch.softmax(torch.cat(logits, dim=1), dim=1)  # (B, 9, T, H, W)
        agg = torch.zeros_like(val32)
        k = 0
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                agg = agg + attn[:, k : k + 1] * val_pad[..., dy : dy + h, dx : dx + w]
                k += 1
        return agg.to(dtype=out_dtype)

    def forward(self, feat: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
        """Apply anatomy-gated 3x3 neighborhood aggregation to ``feat (B, C, T, H, W)``."""
        b, c, t, h, w = feat.shape
        if baseline.shape[-2:] != (h, w):
            b_flat = baseline.permute(0, 2, 1, 3, 4).reshape(b * t, 1, baseline.shape[-2], baseline.shape[-1])
            b_res = F.interpolate(b_flat, size=(h, w), mode="bilinear", align_corners=False)
            baseline = b_res.reshape(b, t, 1, h, w).permute(0, 2, 1, 3, 4)

        anat = self.anat_proj(self._anatomy_grad_features(baseline))  # (B, A, T, H, W)
        val = self.val_proj(feat)  # (B, C, T, H, W)

        if self.training and (anat.requires_grad or val.requires_grad):
            agg = _grad_checkpoint(self._aggregate_3x3, anat, val, use_reentrant=False)
        else:
            agg = self._aggregate_3x3(anat, val)
        return feat + self.gamma * self.out_proj(agg)


class LocalWindowAttentionBlock3D(nn.Module):
    """R4-04 local 3D window-attention + conv hybrid bottleneck block.

    Window size ``(dz, dy, dx) = (4, 8, 8)`` matches one full staggered-Z
    phase cycle, letting thin vessel branches read complementary observations
    across adjacent Z planes.  Relative position bias is learned per head.
    Arbitrary / odd spatial shapes and shallow volumes (e.g. z=5) are supported
    by zero padding to a multiple of the window size with a strict attention
    mask so padded tokens never receive attention weight and positions outside
    the original volume are zero at the output (parameters padded equally).
    """

    def __init__(
        self,
        channels: int,
        *,
        window: tuple[int, int, int] = (4, 8, 8),
        num_heads: int = 4,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        c = int(channels)
        if c % num_heads != 0:
            raise ValueError(f"channels {c} must be divisible by num_heads {num_heads}")
        self.channels = c
        self.window = tuple(int(w) for w in window)
        self.num_heads = int(num_heads)
        self.dim_head = c // self.num_heads
        wz, wy, wx = self.window

        self.norm1 = nn.GroupNorm(pick_gn_groups(c), c)
        self.qkv = nn.Conv3d(c, c * 3, kernel_size=1, bias=True)
        self.proj = nn.Conv3d(c, c, kernel_size=1, bias=True)
        # learnable relative position bias per head over offsets in {-w+1..w-1}
        self.rel_pos_bias = nn.Parameter(
            torch.zeros(self.num_heads, 2 * wz - 1, 2 * wy - 1, 2 * wx - 1)
        )
        # conv hybrid: depthwise 3x3x3 + pointwise 1x1 with GroupNorm
        self.norm2 = nn.GroupNorm(pick_gn_groups(c), c)
        self.conv_dw = nn.Conv3d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
        self.conv_pw = nn.Conv3d(c, c, kernel_size=1, bias=True)
        # pointwise FFN
        hid = int(c * ffn_mult)
        self.norm3 = nn.GroupNorm(pick_gn_groups(c), c)
        self.ffn1 = nn.Conv3d(c, hid, kernel_size=1, bias=True)
        self.ffn2 = nn.Conv3d(hid, c, kernel_size=1, bias=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.gamma_attn = nn.Parameter(torch.zeros(1))
        self.gamma_conv = nn.Parameter(torch.zeros(1))
        self.gamma_ffn = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self._rel_index_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}

    def _rel_indices(self, wz: int, wy: int, wx: int, device: torch.device) -> torch.Tensor:
        """Flattened relative-position index table (L, L) for tokens in a window."""
        key = (wz, wy, wx, str(device))
        if key in self._rel_index_cache:
            return self._rel_index_cache[key]
        zs, ys, xs = torch.meshgrid(torch.arange(wz), torch.arange(wy), torch.arange(wx), indexing="ij")
        coords = torch.stack([zs, ys, xs], dim=-1).reshape(-1, 3)  # (L, 3)
        rel = coords[:, None, :] - coords[None, :, :]  # (L, L, 3): query - key
        rel_z = rel[..., 0].clamp(-(wz - 1), wz - 1) + (wz - 1)
        rel_y = rel[..., 1].clamp(-(wy - 1), wy - 1) + (wy - 1)
        rel_x = rel[..., 2].clamp(-(wx - 1), wx - 1) + (wx - 1)
        idx = (rel_z * (2 * wy - 1) + rel_y) * (2 * wx - 1) + rel_x
        self._rel_index_cache[key] = idx.to(device)
        return self._rel_index_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D (B,C,Z,Y,X), got {tuple(x.shape)}")
        b, c, d, h, w = x.shape
        wz, wy, wx = self.window
        pz = (wz - d % wz) % wz
        py = (wy - h % wy) % wy
        px = (wx - w % wx) % wx
        x_pad = F.pad(x, (0, px, 0, py, 0, pz), mode="constant", value=0.0)
        dp, hp, wp = x_pad.shape[2:]
        # valid mask on padded grid
        valid = torch.zeros((1, 1, dp, hp, wp), device=x.device, dtype=x.dtype)
        valid[:, :, :d, :h, :w] = 1.0

        n_z, n_y, n_x = dp // wz, hp // wy, wp // wx
        # qkv over padded grid
        qkv = self.qkv(self.norm1(x_pad))  # (B, 3C, dp, hp, wp)
        q, k, v = qkv.chunk(3, dim=1)
        # reshape each to (B*n_win, heads, L, dim_head)
        def _to_win(t: torch.Tensor) -> torch.Tensor:
            t = t.reshape(b, self.num_heads, self.dim_head, n_z, wz, n_y, wy, n_x, wx)
            # (B, heads, dim_head, nz, ny, nx, wz, wy, wx) -> (B*n, heads, L, dim_head)
            t = t.permute(0, 3, 5, 7, 1, 4, 6, 8, 2).reshape(b * n_z * n_y * n_x, self.num_heads, wz * wy * wx, self.dim_head)
            return t
        qw, kw, vw = _to_win(q), _to_win(k), _to_win(v)
        # valid tokens mask: (B*n_win, L)
        vw_valid = valid[:, 0, :, :, :].reshape(1, n_z, wz, n_y, wy, n_x, wx).permute(0, 1, 3, 5, 2, 4, 6).reshape(
            n_z * n_y * n_x, wz * wy * wx
        ).to(device=x.device).bool()
        vw_valid = vw_valid.repeat(b, 1)  # (B*n_win, L)
        L = wz * wy * wx
        scale = float(self.dim_head) ** -0.5
        logits = torch.matmul(qw, kw.transpose(-1, -2)) * scale  # (Bn, H, L, L)
        rel_idx = self._rel_indices(wz, wy, wx, x.device)  # (L,L)
        bias = self.rel_pos_bias.reshape(self.num_heads, -1)  # (H, table)
        rel_bias = bias[:, rel_idx]  # (H, L, L)
        logits = logits + rel_bias.unsqueeze(0)
        # strict mask: padded keys receive no attention weight
        neg = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~vw_valid[:, None, None, :], neg)
        attn = torch.softmax(logits, dim=-1) * vw_valid[:, None, None, :].to(logits.dtype)
        out = torch.matmul(attn, vw)  # (Bn, H, L, dim_head)
        out = out * vw_valid[:, None, :, None].to(out.dtype)
        out = out.reshape(b, n_z, n_y, n_x, self.num_heads, wz, wy, wx, self.dim_head)
        out = out.permute(0, 4, 8, 1, 5, 2, 6, 3, 7).reshape(b, c, dp, hp, wp)
        out = self.proj(out)[:, :, :d, :h, :w]

        h_out = x + self.gamma_attn.to(x.dtype) * out
        conv = self.conv_pw(self.conv_dw(self.norm2(h_out)))
        conv = F.silu(conv)
        h_out = h_out + self.gamma_conv.to(x.dtype) * conv
        ffn = self.ffn2(F.silu(self.ffn1(self.norm3(h_out))))
        h_out = h_out + self.gamma_ffn.to(x.dtype) * self.drop(ffn)
        return h_out
