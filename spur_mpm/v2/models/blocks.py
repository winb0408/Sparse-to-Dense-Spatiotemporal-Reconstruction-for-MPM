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
    "ANCHOR_VERSIONS",
    "AnatomyGatedSpatialAttention",
]

#: Supported ``anchor_version`` values for ``MaskNormalizedBaselineAnchor``.
#: ``v1_r5`` is the historical R5 estimator (default, bit-exact legacy);
#: ``v2_r6_temporal_loo`` is the deterministic R6 noise-adaptive temporal-LOO
#: estimator with a single-photon step dead zone and spatial Y fallback.
ANCHOR_VERSIONS = ("v1_r5", "v2_r6_temporal_loo")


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

    R5/Q0 ``exclude_center=True`` strict Leave-One-Out (LOO) option:
    - The centre frame ``t=0`` gets ZERO weight in every temporal convolution, in
      BOTH the initial pass and the robust pass (the robust weights are also
      multiplied by the centre-excluded kernel), so ``B_t`` can never read the
      target frame's own observation.  Perturbing the observed values of frame
      ``t`` therefore leaves ``B_t`` exactly unchanged.
    - Default ``exclude_center=False`` preserves the historical T0 behaviour.
    """

    def __init__(
        self,
        window_radius: int = 6,
        spike_scale_init: float = 0.25,
        exclude_center: bool = False,
        anchor_version: str = "v1_r5",
        k_sigma: float = 2.0,
        k_quantum: float = 1.1,
        tau_floor: float = 0.05,
        anchor_passes: int = 1,
        alpha_floor: float = 1e-3,
        read_var_floor: float = 1e-6,
    ) -> None:
        super().__init__()
        if anchor_version not in ANCHOR_VERSIONS:
            raise ValueError(
                f"Unsupported anchor_version {anchor_version!r}; expected one of {ANCHOR_VERSIONS}"
            )
        self.anchor_version = str(anchor_version)
        self.k_sigma = float(k_sigma)
        self.k_quantum = float(k_quantum)
        self.tau_floor = float(tau_floor)
        self.anchor_passes = int(max(1, anchor_passes))
        self.alpha_floor = float(alpha_floor)
        self.read_var_floor = float(read_var_floor)
        self.window_radius = max(1, int(window_radius))
        self.exclude_center = bool(exclude_center)
        k = 2 * self.window_radius + 1
        t = torch.arange(-self.window_radius, self.window_radius + 1, dtype=torch.float32)
        sigma = max(1.0, self.window_radius / 2.0)
        weights = torch.exp(-0.5 * (t / sigma) ** 2)
        weights = weights / weights.sum()
        self.register_buffer("temporal_kernel", weights.view(1, 1, k, 1, 1))
        if self.exclude_center:
            loo = weights.clone()
            c = self.window_radius
            loo[c] = 0.0
            if float(loo.sum()) <= 0.0:
                # Single-tap window cannot exclude centre; keep zero kernel (coverage 0).
                pass
            else:
                loo = loo / loo.sum()
            self.register_buffer("loo_kernel", loo.view(1, 1, k, 1, 1))
        else:
            self.register_buffer("loo_kernel", weights.view(1, 1, k, 1, 1))
        self.log_spike_scale = nn.Parameter(torch.tensor(math.log(max(spike_scale_init, 1e-3))))

    def _temporal_conv(self, x: torch.Tensor, *, loo: bool = False) -> torch.Tensor:
        r = self.window_radius
        t_len = x.shape[2]
        use_loo = bool(loo or self.exclude_center)
        kernel = self.loo_kernel if use_loo else self.temporal_kernel
        if t_len == 1:
            # Under LOO the centre-only frame has no support in the kernel.
            if use_loo:
                k_single = kernel[:, :, r : r + 1]
                return x * k_single
            return x
        # Under LOO, boundary padding MUST NOT replicate the edge frame: a
        # replicated copy of frame 0 would receive kernel weight (positions
        # left of centre) and leak y_obs[0] back into B_0.  Zero padding makes
        # the mask-normalized ratio exact (missing entries have mask 0).
        pad_mode = "constant" if use_loo else "replicate"
        pad_r = min(r, t_len - 1)
        if pad_r == r:
            x_pad = F.pad(x, (0, 0, 0, 0, r, r), mode=pad_mode)
            return F.conv3d(x_pad, kernel)
        # Short clip fallback: slice kernel to available temporal window
        k = kernel[:, :, r - pad_r : r + pad_r + 1]
        if not use_loo:
            k = k / k.sum().clamp_min(1e-6)
        x_pad = F.pad(x, (0, 0, 0, 0, pad_r, pad_r), mode=pad_mode)
        return F.conv3d(x_pad, k)

    def forward(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0_fallback: torch.Tensor | None,
        eps: float = 1e-5,
        *,
        alpha_map: torch.Tensor | float | None = None,
        read_var_map: torch.Tensor | float | None = None,
        dark_offset_map: torch.Tensor | float | None = None,
        return_metrics: bool = False,
    ):
        """Return ``(baseline B_t, coverage C_t, residual_obs ΔY_t)``.

        The returned ``delta_y = m * (y_obs - baseline)`` still uses the full
        observation at the centre frame (its residual is a target, not a
        baseline leak); only ``baseline`` is centre-excluded when
        ``exclude_center=True``.

        When ``anchor_version="v2_r6_temporal_loo"`` the estimator is the
        deterministic ``torch.no_grad`` R6 temporal-LOO estimator (see
        ``_forward_v2_temporal_loo``).  If ``return_metrics=True`` a 4-tuple
        ``(baseline, coverage, delta_y, metrics_dict)`` is returned; otherwise
        the historical 3-tuple is returned so existing callers stay unchanged.
        """
        if self.anchor_version == "v2_r6_temporal_loo":
            return self._forward_v2_temporal_loo(
                y_obs,
                mask,
                i0_fallback,
                eps=eps,
                alpha_map=alpha_map,
                read_var_map=read_var_map,
                dark_offset_map=dark_offset_map,
                return_metrics=return_metrics,
            )
        if return_metrics:
            raise ValueError("return_metrics is only supported for anchor_version='v2_r6_temporal_loo'")
        m = mask.to(dtype=y_obs.dtype)
        loo = self.exclude_center
        # Pass 1: mask-normalized temporal mean (centre excluded under LOO)
        coverage = self._temporal_conv(m, loo=loo).clamp(0.0, 1.0)
        num1 = self._temporal_conv(m * y_obs, loo=loo)
        b_init = num1 / (coverage + eps)
        # Blend fallback where coverage is near zero (static skipped rows)
        has_cov = (coverage > 1e-3).to(dtype=y_obs.dtype)
        b_init = has_cov * b_init + (1.0 - has_cov) * i0_fallback

        # Pass 2: asymmetric positive-transient downweighting (calcium spikes are > 0)
        tau = torch.exp(self.log_spike_scale).clamp(0.02, 5.0)
        if loo:
            # Strict LOO: the robust weight at frame s must NOT read the target
            # frame t (nor any other frame) through a baseline that mixes time,
            # otherwise B_t would still depend on y_obs[t].  Use a SAME-FRAME
            # spatial-only reference (mean of observed same-frame y-1 / y+1
            # neighbours) with weight 1 where no spatial neighbour exists.
            w_sp = torch.zeros_like(m)
            if m.shape[-2] > 1:
                w_sp[..., 1:, :] = m[..., :-1, :]
                w_sp[..., :-1, :] = w_sp[..., :-1, :] + m[..., 1:, :]
            num_sp = torch.zeros_like(y_obs)
            if m.shape[-2] > 1:
                num_sp[..., 1:, :] = num_sp[..., 1:, :] + (m * y_obs)[..., :-1, :]
                num_sp[..., :-1, :] = num_sp[..., :-1, :] + (m * y_obs)[..., 1:, :]
            ref_sp = torch.where(w_sp > 0, num_sp / w_sp.clamp_min(1.0), y_obs)
            pos_excess = F.relu(y_obs - ref_sp)
        else:
            pos_excess = F.relu(y_obs - b_init.detach())
        robust_w = m * torch.exp(-pos_excess / tau)
        # Under LOO the centre weight stays zero in the second pass too.
        denom2 = self._temporal_conv(robust_w, loo=loo)
        num2 = self._temporal_conv(robust_w * y_obs, loo=loo)
        b_robust = num2 / (denom2 + eps)

        valid2 = (denom2 > 1e-4).to(dtype=y_obs.dtype)
        baseline = valid2 * b_robust + (1.0 - valid2) * b_init
        delta_y = m * (y_obs - baseline)
        return baseline, coverage, delta_y

    # ------------------------------------------------------------------
    # R6 v2_r6_temporal_loo: deterministic noise-adaptive temporal LOO
    # ------------------------------------------------------------------
    @staticmethod
    def _as_map(
        val: torch.Tensor | float | None,
        like: torch.Tensor,
        default: float,
        *,
        min_val: float = 0.0,
    ) -> torch.Tensor:
        """Broadcast a scalar / (B,) / (B,1,T,H,W) override to ``like``'s shape."""
        if val is None:
            out = torch.full_like(like, float(default))
        elif torch.is_tensor(val):
            t = val.detach().to(device=like.device, dtype=like.dtype)
            if t.ndim == 0:
                out = t.expand_as(like).clone()
            elif t.ndim == 1:
                if t.shape[0] == like.shape[0]:
                    out = t.view(-1, 1, 1, 1, 1).expand_as(like).clone()
                else:
                    out = t.mean().expand_as(like).clone()
            elif t.shape == like.shape:
                out = t.clone()
            elif t.shape == (like.shape[0], 1, 1, 1, 1):
                out = t.expand_as(like).clone()
            elif t.shape == (like.shape[0], 1, 1, 1):
                out = t.unsqueeze(2).expand_as(like).clone()
            else:
                out = torch.broadcast_to(t, like.shape).clone()
        else:
            out = torch.full_like(like, float(val))
        return out.clamp_min(float(min_val))

    @staticmethod
    def _spatial_y_interp_fallback(
        b: torch.Tensor, support: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """1-D spatial linear interpolation along Y over rows with temporal support.

        ``b`` and ``support`` have shape ``(B, 1, T, H, W)``.  Rows where the
        temporal support count is zero (target frame NOT observed at this row,
        e.g. ``static`` skipped lines) are filled by linearly interpolating
        ``b`` along Y from rows with ``support > 0`` of the SAME frame ``t``.
        Boundary rows use nearest-neighbour extrapolation.  Columns with NO
        supported row at all fall back to the constant ``0.0`` and are flagged
        in ``fallback_mask`` (True where fallback happened).  The target frame
        ``t`` never enters the interpolation: only other frames' observations
        at spatially adjacent rows are read.
        """
        bsz, _, t_len, h, w = b.shape
        supported = support > 0.5  # (B,1,T,H,W) bool
        device = b.device
        b_out = b.clone()
        fallback_mask = torch.zeros_like(supported)

        # Flatten (B, T) and operate in float64 for exact zero-leak invariance.
        bb = b.permute(0, 2, 1, 3, 4).reshape(bsz * t_len, h, w).to(torch.float64)
        ss = supported.permute(0, 2, 1, 3, 4).reshape(bsz * t_len, h, w)

        y_idx = torch.arange(h, device=device, dtype=torch.float64).view(1, h, 1).expand(bsz * t_len, h, w)
        big = float(h + 1)
        neg = -1.0

        # Previous supported row index per (n, y, x) via top-to-bottom cummax.
        prev_idx = torch.where(ss, y_idx, torch.full_like(y_idx, neg)).cummax(dim=1).values
        has_prev = prev_idx >= 0
        pi = prev_idx.clamp_min(0).long()
        # Gather the supported value at prev_idx from bb; where no prev row exists
        # the gathered value is discarded by has_prev below.
        prev_b = torch.gather(bb, 1, pi)
        prev_b = torch.where(has_prev, prev_b, torch.zeros_like(prev_b))

        # Next supported row index per (n, y, x) via bottom-to-top cummin.
        next_idx = torch.where(ss, y_idx, torch.full_like(y_idx, big)).flip(1).cummin(dim=1).values.flip(1)
        has_next = next_idx <= (h - 1)
        ni = next_idx.clamp_max(h - 1).long()
        next_b = torch.gather(bb, 1, ni)
        next_b = torch.where(has_next, next_b, torch.zeros_like(next_b))

        both = has_prev & has_next
        denom = (next_idx - prev_idx).clamp_min(1.0)
        frac = (y_idx - prev_idx) / denom
        interp = prev_b * (1.0 - frac) + next_b * frac
        filled = torch.where(
            both,
            interp,
            torch.where(has_prev, prev_b, torch.where(has_next, next_b, torch.zeros_like(bb))),
        )
        no_support = (~has_prev) & (~has_next)
        b_out_flat = torch.where(ss, bb, filled).to(b.dtype)
        fb_flat = no_support & (~ss)

        b_out = b_out_flat.reshape(bsz, 1, t_len, h, w)
        fallback_mask = fb_flat.reshape(bsz, 1, t_len, h, w)
        return b_out, fallback_mask

    def _forward_v2_temporal_loo(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0_fallback: torch.Tensor | None = None,
        *,
        eps: float = 1e-5,
        alpha_map: torch.Tensor | float | None = None,
        read_var_map: torch.Tensor | float | None = None,
        dark_offset_map: torch.Tensor | float | None = None,
        return_metrics: bool = False,
    ):
        """Deterministic noise-adaptive temporal leave-one-out baseline (R6 Q2).

        Properties
        ----------
        * **Strictly ``torch.no_grad()``**: no autograd graph over the 36
          temporal offsets → zero gradient-tensor memory blow-up.
        * **Strict temporal LOO**: offset 0 (``s == t``) is never visited, so
          perturbing any observed value at target frame ``t`` leaves ``B(t)``
          exactly unchanged on observed rows AND on spatially interpolated rows.
        * **Offset accumulation**: loops over ``dt in [-r, +r] \\ {0}`` adding
          directly into ``(B, 1, T, H, W)`` accumulators — never builds a
          ``T x T x H x W`` tensor.
        * **Noise + single-photon dead zone**: ``sigma_t = sqrt(alpha * relu(B0
          + doff) + read_var)``; ``dead_zone = max(k_sigma*sigma_t, k_quantum*alpha)``;
          target-specific positive excess ``relu(Y_s - B0(t) - dead_zone)``;
          ``tau_t = max(tau_floor, sigma_t, alpha)``; weight
          ``w_ts = K_dt * M_s / (1 + (pos/tau_t)^2)``; normalized to ``B(t)``.
          This keeps sparse 1-photon-only movies (``02.01 6x``) unbiased while
          robustly rejecting bright spikes / synchronous bursts / slow GCaMP
          tails.
        * **Zero-leak ``static`` fallback**: rows with ``support_count == 0``
          are filled by 1-D spatial linear interpolation along Y of same-frame
          ``B(t)`` from rows with support > 0 (nearest extrapolation at edges;
          all-unsupported columns → ``0.0`` and ``fallback_mask=True``).  The
          deprecated ``i0_fallback`` (which contains the centre frame) is NEVER
          used in this version.

        Returns
        -------
        baseline : ``(B,1,T,H,W)`` float32
        coverage : ``(B,1,T,H,W)`` mask-normalized kernel coverage in ``[0,1]``
        delta_y  : ``(B,1,T,H,W)`` ``M * (Y - baseline)``
        metrics  : dict with ``support_count``, ``fallback_mask``,
                   ``fallback_fraction``, ``coverage_raw``,
                   ``dead_zone``, ``tau`` and ``weight_ratio`` (only when
                   ``return_metrics=True``).
        """
        del i0_fallback  # explicitly forbidden in v2 (contains centre frame)
        with torch.no_grad():
            out_dtype = y_obs.dtype
            m = mask.to(dtype=torch.float32)
            y_raw = torch.nan_to_num(y_obs.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            y = y_raw * m
            bsz, _, t_len, h, w = y.shape
            r = self.window_radius
            device = y.device
            r_eff = min(r, max(t_len - 1, 0))

            # Kernel (weights over offsets -r..r); centre tap zero for strict LOO.
            k_full = self.temporal_kernel.view(-1).to(device=device, dtype=torch.float32)  # (2r+1,)
            if r_eff == 0:
                # Degenerate single-frame clip: no temporal support, all fallback.
                b_zero = torch.zeros((bsz, 1, t_len, h, w), device=device, dtype=torch.float32)
                cov = torch.zeros_like(b_zero)
                sup = torch.zeros_like(b_zero)
                fb = torch.ones((bsz, 1, t_len, h, w), device=device, dtype=torch.bool)
                dy = m * (y - b_zero)
                if return_metrics:
                    return b_zero.to(out_dtype), cov.to(out_dtype), dy.to(out_dtype), {
                        "support_count": sup, "fallback_mask": fb,
                        "fallback_fraction": fb.to(torch.float32).mean(),
                        "coverage_raw": cov, "dead_zone": torch.zeros_like(cov),
                        "tau": torch.zeros_like(cov), "weight_ratio": torch.ones_like(cov),
                    }
                return b_zero.to(out_dtype), cov.to(out_dtype), dy.to(out_dtype)

            # Available kernel mass per target frame t (after clipping at edges).
            k_avail = torch.zeros(t_len, device=device, dtype=torch.float32)
            offsets: list[tuple[int, float]] = []
            for k_i in range(2 * r + 1):
                dt = k_i - r
                if dt == 0:
                    continue
                wk = float(k_full[k_i].item())
                if wk == 0.0 or abs(dt) > t_len - 1:
                    continue
                if dt > 0:
                    t_lo, t_hi, s_lo = 0, t_len - dt, dt
                else:
                    t_lo, t_hi, s_lo = -dt, t_len, 0
                if t_lo >= t_hi:
                    continue
                offsets.append((dt, wk))
                k_avail[t_lo:t_hi] += wk
            # If truncation happened because r > t_len-1, renormalize the
            # truncated kernel (exact LOO: centre tap already excluded).
            if r_eff < r:
                s = float(k_avail.max().item())
                if s > 0:
                    k_avail = k_avail / s
                    offsets = [(dt, wk / s) for dt, wk in offsets]

            # ---- Pass 1: centre-excluded mask-weighted temporal mean ----
            den1 = torch.zeros((bsz, 1, t_len, h, w), device=device, dtype=torch.float32)
            num1 = torch.zeros_like(den1)
            sup_count = torch.zeros_like(den1)
            for dt, wk in offsets:
                if dt > 0:
                    t_lo, t_hi, s_lo = 0, t_len - dt, dt
                else:
                    t_lo, t_hi, s_lo = -dt, t_len, 0
                s_hi = s_lo + (t_hi - t_lo)
                ms = m[:, :, s_lo:s_hi]
                den1[:, :, t_lo:t_hi] += wk * ms
                num1[:, :, t_lo:t_hi] += wk * (ms * y[:, :, s_lo:s_hi])
                sup_count[:, :, t_lo:t_hi] += (ms > 0.5).to(torch.float32)

            has1 = den1 > 1e-8
            b0 = torch.where(has1, num1 / den1.clamp_min(1e-8), torch.zeros_like(num1))
            k_a = k_avail.view(1, 1, t_len, 1, 1)
            coverage_raw = torch.where(k_a > 1e-8, den1 / k_a.clamp_min(1e-8), torch.zeros_like(den1)).clamp(0.0, 1.0)

            # ---- Noise maps (blind estimates, FP32, clamped to safe floors) ----
            like = b0
            alpha = self._as_map(alpha_map, like, max(self.alpha_floor, 1e-3), min_val=self.alpha_floor)
            read_var = self._as_map(read_var_map, like, max(self.read_var_floor, 1e-6), min_val=self.read_var_floor)
            doff = self._as_map(dark_offset_map, like, 0.0, min_val=-1e6)

            # ---- Pass 2 (1..anchor_passes IRWLS): noise + quantum dead zone ----
            cur = b0.clone()
            dead_zone = torch.zeros_like(b0)
            tau_t = torch.zeros_like(b0)
            weight_ratio_stat = torch.ones_like(b0)
            for _pass in range(self.anchor_passes):
                sigma_t = torch.sqrt(
                    torch.clamp(alpha * torch.relu(cur + doff) + read_var, min=1e-8)
                )
                dead_zone = torch.maximum(
                    torch.full_like(sigma_t, self.k_sigma) * sigma_t,
                    torch.full_like(sigma_t, self.k_quantum) * alpha,
                )
                tau_t = torch.maximum(
                    torch.full_like(sigma_t, self.tau_floor),
                    torch.maximum(sigma_t, alpha),
                )
                den2 = torch.zeros_like(den1)
                num2 = torch.zeros_like(num1)
                den_w = torch.zeros_like(den1)
                den_raw = torch.zeros_like(den1)
                for dt, wk in offsets:
                    if dt > 0:
                        t_lo, t_hi, s_lo = 0, t_len - dt, dt
                    else:
                        t_lo, t_hi, s_lo = -dt, t_len, 0
                    s_hi = s_lo + (t_hi - t_lo)
                    ms = m[:, :, s_lo:s_hi]
                    ys = y[:, :, s_lo:s_hi]
                    cur_t = cur[:, :, t_lo:t_hi]
                    dz_t = dead_zone[:, :, t_lo:t_hi]
                    tau_l = tau_t[:, :, t_lo:t_hi]
                    pos = torch.relu(ys - cur_t - dz_t)
                    ws = wk * ms / (1.0 + (pos / tau_l) ** 2)
                    den2[:, :, t_lo:t_hi] += ws
                    num2[:, :, t_lo:t_hi] += ws * ys
                    den_w[:, :, t_lo:t_hi] += ws
                    den_raw[:, :, t_lo:t_hi] += wk * ms
                has2 = den2 > 1e-8
                b_new = torch.where(has2, num2 / den2.clamp_min(1e-8), cur)
                # Diagnostic: mean robust weight / raw weight over supported entries.
                w_ratio = torch.where(den_raw > 1e-8, den_w / den_raw.clamp_min(1e-8), torch.ones_like(den_w))
                weight_ratio_stat = torch.where(has2, w_ratio, torch.ones_like(w_ratio))
                cur = b_new

            # ---- Strict zero-leak static fallback ----
            # Unsupported rows (support_count == 0, e.g. static skipped lines)
            # are filled by 1-D spatial linear interpolation along Y of the
            # same-frame B(t) from supported rows (nearest at edges; an
            # entirely unsupported (t, x) column with no supported Y row falls
            # back to 0.0 and fallback_mask=True).  The deprecated i0_fallback
            # (which contains the centre frame) is NEVER used here.
            observed_rows = sup_count > 0.5
            b_obs = torch.where(observed_rows, cur, torch.zeros_like(cur))
            b_interp, fallback_mask = self._spatial_y_interp_fallback(b_obs, sup_count)
            baseline = torch.where(observed_rows, cur, b_interp)
            baseline = torch.nan_to_num(baseline, nan=0.0, posinf=0.0, neginf=0.0)
            # Effective support count: temporal support plus spatial-fallback support.
            support_out = sup_count.clone()
            spatial_sup = ((~fallback_mask) & (~observed_rows)).to(torch.float32)
            support_out = support_out + spatial_sup
            # Pixel/column-level coverage reflects spatial fallback too (coverage=1 for
            # fully supported or spatially filled pixels); pure kernel coverage kept
            # in metrics["coverage_raw"].
            coverage = (support_out > 0.5).to(torch.float32)
            coverage_raw = torch.where(k_a > 1e-8, den1 / k_a.clamp_min(1e-8), torch.zeros_like(den1)).clamp(0.0, 1.0)
            delta_y = m * (y_raw - baseline)
            base_out = baseline.to(dtype=out_dtype)
            cov_out = coverage.to(dtype=out_dtype)
            dy_out = delta_y.to(dtype=out_dtype)
            if return_metrics:
                metrics = {
                    "support_count": support_out,
                    "temporal_support_count": sup_count,
                    "fallback_mask": fallback_mask,
                    "fallback_fraction": fallback_mask.to(torch.float32).mean(),
                    "coverage_raw": coverage_raw,
                    "dead_zone": dead_zone,
                    "tau": tau_t,
                    "weight_ratio": weight_ratio_stat,
                    "b0": b0,
                    "alpha_used": alpha,
                    "read_var_used": read_var,
                    "dark_offset_used": doff,
                }
                return base_out, cov_out, dy_out, metrics
            return base_out, cov_out, dy_out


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
        """R4-05: mathematically equivalent vectorized 3x3 anatomy-gated aggregation.

        Uses ``F.unfold`` over the (B*T, C, H, W) view with replicate padding,
        identical to the 9-neighbour loop (verified by ``torch.allclose`` tests).
        Arithmetic stays in FP32 to avoid float16 overflow of squared anatomy
        distances and the 9-way weighted feature sum under AMP autocast.
        """
        out_dtype = val.dtype
        anat32 = anat.float()
        val32 = val.float()
        b, a, t, h, w = anat32.shape
        c = val32.shape[1]
        bt = b * t
        x = anat32.permute(0, 2, 1, 3, 4).reshape(bt, a, h, w)
        v = val32.permute(0, 2, 1, 3, 4).reshape(bt, c, h, w)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
        v_pad = F.pad(v, (1, 1, 1, 1), mode="replicate")
        x_nb = F.unfold(x_pad, kernel_size=3).view(bt, a, 9, h * w)
        v_nb = F.unfold(v_pad, kernel_size=3).view(bt, c, 9, h * w)
        inv_temp = torch.exp(-self.log_temp.float()).clamp(0.1, 10.0) / math.sqrt(float(a))
        diff2 = ((x.view(bt, a, 1, h * w) - x_nb) ** 2).sum(dim=1)  # (bt, 9, hw)
        logits = -diff2 * inv_temp
        attn = torch.softmax(logits, dim=1)  # (bt, 9, hw)
        agg = (attn.unsqueeze(1) * v_nb).sum(dim=2)
        agg = agg.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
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
