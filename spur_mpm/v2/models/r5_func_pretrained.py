"""R5 paired pretrained functional reconstruction models (T1 control vs T2 full).

Both arms share **exactly** the same frozen DINOv3 anatomical encoder
(``timm`` ``vit_small_patch16_dinov3.lvd1689m``, 1x1 trainable projection),
the same SRDTrans pretrained spatio-temporal backbone (official 105/105-key
weights, identity-initialised 1x1x1 input adapter) and the same full temporal
resolution lightweight convolutional dynamic bypass.  Trainable parameter
counts are aligned within +/-5%.

- ``R5PretrainedControlNet`` (T1, registry name ``r5_pretrained_control``):
  conventional channel-wise concatenation of all shared inputs
  (``y_obs, mask, i0, dist_map, B_t, hit_cov, noise_scalars, dino_feat``) ->
  SRDTrans + full-res bypass -> residual delta relative to ``I0`` plus a
  same-capacity heteroscedastic ``log_var_prior`` head.  Default
  ``dc_mode="none"`` during training (no hard replacement; avoids cutting the
  gradient on observed voxels and freezing 6x shot noise, per R5 review §3.1);
  inference-time ``set_dc_mode("none"|"hard"|"pg_soft")`` is supported.

- ``R5PretrainedFullNet`` (T2, registry name ``r5_pretrained_full``):
  identical backbone/encoder/budget plus the full mechanism package:
  (1) explicit structure-dynamics decomposition with the self-contained
      ``StrictLOOBaselineAnchor`` (strict leave-one-out slow baseline ``B_t``
      with coverage ``C_t`` and fallback), feeding ``M * (Y - B_t)`` into the
      dynamic path and forming the prior ``mu_raw = B_t + delta``;
  (2) anatomy-guided 3x3 spatial gated mixing driven by frozen DINOv3 features
      and full-resolution ``B_t`` (FP32 safe, blocks cross-soma bleed);
  (3) PG-DC Poisson-Gaussian soft data consistency via
      ``spur_mpm.v2.physics.pg_dc.pg_soft_dc`` (with ``dark_offset_norm`` and
      positive-part expectation) plus the same heteroscedastic variance head.

Both models emit the standard output keys ``mu, mu_raw, log_var,
log_var_prior, var, pred_var, w_obs, dc_weight, baseline, coverage, delta_mu,
B_ref`` so that ``train.py`` and ``evaluate.py`` work unchanged.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from spur_mpm.v2.models.blocks import MaskNormalizedBaselineAnchor
from spur_mpm.v2.models.pretrained_backbones import (
    DEFAULT_DINO_MODEL,
    DEFAULT_SRDTRANS_CKPT,
    FrozenDINOv3Encoder,
    build_srdtrans,
    load_srdtrans_pretrained,
)
from spur_mpm.v2.physics.pg_dc import PoissonGaussianDC, pg_soft_dc

__all__ = [
    "StrictLOOBaselineAnchor",
    "StrictLOOAnchor",
    "AnatomyDinoGatedMix",
    "R5PretrainedControlNet",
    "R5PretrainedFullNet",
    "R6PretrainedControlNet",
    "R6PretrainedFullNet",
]

DCMode = Literal["none", "hard", "pg_soft", "soft"]


# ---------------------------------------------------------------------------
# Strict leave-one-out slow-variable baseline anchor (self-contained)
# ---------------------------------------------------------------------------


class StrictLOOAnchor(nn.Module):
    """Strict Leave-One-Out spike-resistant slow baseline ``B_t(y, x)``.

    Versioned via ``anchor_version``:

    * ``"v1_r5"`` (default, historical R5): every temporal aggregation uses a
      Gaussian kernel whose centre tap (offset 0) is strictly zero, with zero
      padding at clip boundaries.  The spike-robust second pass estimates
      per-frame transient excess from a same-frame spatial neighbour reference
      so perturbing the target frame leaves ``B_t`` unchanged.
    * ``"v2_r6_temporal_loo"`` (R6 Q2): deterministic ``torch.no_grad``
      noise-adaptive temporal-LOO estimator with single-photon dead zone,
      support count and zero-leak spatial Y interpolation fallback for
      ``static`` skipped rows (delegates to
      ``MaskNormalizedBaselineAnchor(anchor_version="v2_r6_temporal_loo")``).

    Returns
    -------
    baseline : ``(B, 1, T, H, W)`` leave-one-out slow baseline
    coverage : ``(B, 1, T, H, W)`` local LOO mask coverage in ``[0, 1]``
    delta_y  : ``(B, 1, T, H, W)`` ``M * (Y - baseline)``
    """

    def __init__(
        self,
        window_radius: int = 18,
        spike_scale_init: float = 0.25,
        eps: float = 1e-5,
        anchor_version: str = "v1_r5",
        k_sigma: float = 2.0,
        k_quantum: float = 1.1,
        tau_floor: float = 0.05,
        anchor_passes: int = 1,
    ) -> None:
        super().__init__()
        self.window_radius = max(1, int(window_radius))
        self.eps = float(eps)
        self.anchor_version = str(anchor_version)
        r = self.window_radius
        t = torch.arange(-r, r + 1, dtype=torch.float32)
        sigma = max(1.0, r / 2.0)
        w = torch.exp(-0.5 * (t / sigma) ** 2)
        w = w / w.sum()
        w[r] = 0.0  # strict LOO: centre frame weight is exactly zero
        w = w / w.sum()
        self.register_buffer("loo_kernel", w.view(1, 1, 2 * r + 1, 1, 1))
        self.log_spike_scale = nn.Parameter(torch.tensor(math.log(max(spike_scale_init, 1e-3))))
        # Reuse the shared versioned implementation for the deterministic v2
        # estimator so T1R/T2R and the generic anchor agree bit-for-bit.
        # Stored via object.__setattr__ so it is NOT registered as a submodule
        # (keeps the parameter/state_dict surface identical to v1_r5).
        v2_impl: MaskNormalizedBaselineAnchor | None = None
        if self.anchor_version == "v2_r6_temporal_loo":
            v2_impl = MaskNormalizedBaselineAnchor(
                window_radius=r,
                spike_scale_init=spike_scale_init,
                exclude_center=True,
                anchor_version="v2_r6_temporal_loo",
                k_sigma=k_sigma,
                k_quantum=k_quantum,
                tau_floor=tau_floor,
                anchor_passes=anchor_passes,
            )
        elif self.anchor_version != "v1_r5":
            raise ValueError(
                f"Unsupported anchor_version {anchor_version!r}; expected 'v1_r5' or 'v2_r6_temporal_loo'"
            )
        object.__setattr__(self, "_v2_impl", v2_impl)

    def _loo_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-padded temporal convolution with strictly centre-free kernel."""
        r = self.window_radius
        t_len = x.shape[2]
        if t_len == 1:
            return torch.zeros_like(x)
        # Use as many lags as the clip admits; zero-pad with no leakage.
        pad_r = min(r, t_len - 1)
        kernel = self.loo_kernel[:, :, r - pad_r : r + pad_r + 1]
        # Renormalise over the *available* lags.  The centre tap is zero and
        # unchanged, so LOO invariance is preserved.
        k_sum = kernel.sum().clamp_min(1e-12)
        kernel = kernel / k_sum
        x_pad = F.pad(x, (0, 0, 0, 0, pad_r, pad_r), mode="constant", value=0.0)
        return F.conv3d(x_pad, kernel)

    def forward(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0_fallback: torch.Tensor | None,
        *,
        alpha_map: torch.Tensor | float | None = None,
        read_var_map: torch.Tensor | float | None = None,
        dark_offset_map: torch.Tensor | float | None = None,
        return_metrics: bool = False,
    ):
        if self._v2_impl is not None:
            return self._v2_impl(
                y_obs,
                mask,
                i0_fallback,
                alpha_map=alpha_map,
                read_var_map=read_var_map,
                dark_offset_map=dark_offset_map,
                return_metrics=return_metrics,
            )
        if return_metrics:
            raise ValueError("return_metrics is only supported for anchor_version='v2_r6_temporal_loo'")
        m = mask.to(dtype=y_obs.dtype)
        y = y_obs * m  # defensive: unobserved values are strictly zero

        # Pass 1: mask-normalised LOO temporal mean
        coverage = self._loo_conv(m).clamp(0.0, 1.0)
        num1 = self._loo_conv(y)
        b_init = num1 / (coverage + self.eps)
        has_cov = (coverage > 1e-3).to(dtype=y_obs.dtype)
        b_fallback = i0_fallback.detach() if self.training else i0_fallback
        b_init = has_cov * b_init + (1.0 - has_cov) * b_fallback

        # Pass 2: spike-robust asymmetric down-weighting.  The excess reference
        # is a SAME-FRAME spatial neighbour mean, so robust weights never read
        # any other frame (exact LOO) and never read the centre observation at
        # target frame t through a temporal baseline.
        tau = torch.exp(self.log_spike_scale.float()).clamp(0.02, 5.0).to(dtype=y_obs.dtype)
        w_sp = torch.zeros_like(m)
        num_sp = torch.zeros_like(y)
        if y.shape[-2] > 1:
            w_sp[..., 1:, :] = w_sp[..., 1:, :] + m[..., :-1, :]
            w_sp[..., :-1, :] = w_sp[..., :-1, :] + m[..., 1:, :]
            num_sp[..., 1:, :] = num_sp[..., 1:, :] + y[..., :-1, :]
            num_sp[..., :-1, :] = num_sp[..., :-1, :] + y[..., 1:, :]
        ref_sp = torch.where(w_sp > 0, num_sp / w_sp.clamp_min(1.0), y)
        pos_excess = F.relu(y - ref_sp)
        robust_w = m * torch.exp(-pos_excess / tau)

        denom2 = self._loo_conv(robust_w)
        num2 = self._loo_conv(robust_w * y)
        b_robust = num2 / (denom2 + self.eps)
        valid2 = (denom2 > 1e-4).to(dtype=y_obs.dtype)
        baseline = valid2 * b_robust + (1.0 - valid2) * b_init
        delta_y = m * (y_obs - baseline)
        return baseline, coverage, delta_y


# Backwards-compatible historical name used by R5 code/tests/checkpoints.
StrictLOOBaselineAnchor = StrictLOOAnchor


# ---------------------------------------------------------------------------
# Anatomy + DINO guided 3x3 spatial gated mixing (T2 only)
# ---------------------------------------------------------------------------


class AnatomyDinoGatedMix(nn.Module):
    """Lightweight 3x3 anatomy-gated spatial mixing guided by DINOv3 + B_t.

    Neighbour affinities are computed in FP32 from per-frame anatomy descriptors
    ``[B_t, |d_y B_t|, |d_x B_t|]`` and the clip-level frozen DINOv3 projection,
    so spatially adjacent features can mix within anatomically coherent
    compartments while cross-soma boundaries remain separated.
    """

    def __init__(self, channels: int, dino_dim: int, anat_dim: int = 8) -> None:
        super().__init__()
        self.channels = int(channels)
        self.dino_dim = int(dino_dim)
        self.anat_dim = int(anat_dim)
        self.anat_proj = nn.Sequential(
            nn.Conv2d(3, self.anat_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_pick_groups(self.anat_dim, 4), self.anat_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.anat_dim, self.anat_dim, kernel_size=1, bias=True),
        )
        self.dino_proj = nn.Conv2d(self.dino_dim, self.anat_dim, kernel_size=1, bias=False)
        self.val_proj = nn.Conv3d(self.channels, self.channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv3d(self.channels, self.channels, kernel_size=1, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _anatomy_grad_features(baseline: torch.Tensor) -> torch.Tensor:
        out_dtype = baseline.dtype
        b = baseline.float()
        dy = torch.zeros_like(b)
        dx = torch.zeros_like(b)
        if b.shape[-2] > 1:
            dy[..., 1:, :] = (b[..., 1:, :] - b[..., :-1, :]).abs()
        if b.shape[-1] > 1:
            dx[..., :, 1:] = (b[..., :, 1:] - b[..., :, :-1]).abs()
        return torch.cat([b, dy, dx], dim=1).to(dtype=out_dtype)

    def _aggregate_3x3(self, anat: torch.Tensor, dino: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        out_dtype = val.dtype
        anat32 = anat.float()
        dino32 = dino.float()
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
        # DINO static prior bias: prefer neighbours with coherent DINO features.
        # ``dino32`` is clip-level (B, A, H, W); expand across the T frames.
        if dino32.shape[-2:] == (h, w):
            dinc = dino32.shape[1]
            d = dino32.unsqueeze(1).expand(b, t, dinc, h, w).reshape(bt, dinc, h, w)
            d_pad = F.pad(d, (1, 1, 1, 1), mode="replicate")
            d_nb = F.unfold(d_pad, kernel_size=3).view(bt, dinc, 9, h * w)
            d_diff2 = ((d.view(bt, dinc, 1, h * w) - d_nb) ** 2).sum(dim=1)
            diff2 = diff2 + 0.5 * d_diff2
        logits = -diff2 * inv_temp
        attn = torch.softmax(logits, dim=1)  # (bt, 9, hw)
        agg = (attn.unsqueeze(1) * v_nb).sum(dim=2)
        agg = agg.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return agg.to(dtype=out_dtype)

    def forward(
        self,
        feat: torch.Tensor,
        baseline: torch.Tensor,
        dino_feat: torch.Tensor,
    ) -> torch.Tensor:
        """``feat (B,C,T,H,W)``, ``baseline (B,1,T,H,W)``, ``dino_feat (B,D,H,W)``."""
        b, c, t, h, w = feat.shape
        base = baseline
        if base.shape[-2:] != (h, w):
            b_flat = base.permute(0, 2, 1, 3, 4).reshape(b * t, 1, base.shape[-2], base.shape[-1])
            b_res = F.interpolate(b_flat, size=(h, w), mode="bilinear", align_corners=False)
            base = b_res.reshape(b, t, 1, h, w).permute(0, 2, 1, 3, 4)
        anat_src = self._anatomy_grad_features(base)  # (B,3,T,H,W)
        anat2d = anat_src.permute(0, 2, 1, 3, 4).reshape(b * t, 3, h, w)
        anat = self.anat_proj(anat2d).view(b, t, self.anat_dim, h, w).permute(0, 2, 1, 3, 4)
        if dino_feat.shape[-2:] != (h, w):
            dino_feat = F.interpolate(dino_feat.float(), size=(h, w), mode="bilinear", align_corners=False)
        din = self.dino_proj(dino_feat.to(dtype=anat.dtype))
        anat = anat + din.unsqueeze(2)
        val = self.val_proj(feat)
        if self.training and (anat.requires_grad or val.requires_grad):
            agg = _grad_checkpoint(self._aggregate_3x3, anat, din, val, use_reentrant=False)
        else:
            agg = self._aggregate_3x3(anat, din, val)
        return feat + self.gamma.to(feat.dtype) * self.out_proj(agg)


def _pick_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


# ---------------------------------------------------------------------------
# Small full-temporal-resolution bypass block (self-contained)
# ---------------------------------------------------------------------------


class _FullResDynamicBlock(nn.Module):
    """Factorised (1,3,3) spatial + (3,1,1) temporal residual block, T stride 1."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_pick_groups(in_ch), in_ch)
        self.conv_xy = nn.Conv3d(in_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm2 = nn.GroupNorm(_pick_groups(out_ch), out_ch)
        self.conv_t = nn.Conv3d(out_ch, out_ch, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_xy(self.act(self.norm1(x)))
        h = self.conv_t(self.act(self.norm2(h)))
        return h + self.skip(x)


# ---------------------------------------------------------------------------
# Shared pretrained backbone builder
# ---------------------------------------------------------------------------


def _plane(val: Any, like: torch.Tensor, default: float) -> torch.Tensor:
    """Broadcast a scalar / (B,) override into ``(B, 1, 1, 1, 1)``."""
    b = like.shape[0]
    dev = like.device
    dt = torch.float32
    if val is None:
        return torch.full((b, 1, 1, 1, 1), float(default), device=dev, dtype=dt)
    if torch.is_tensor(val):
        t = val.to(device=dev, dtype=dt)
        if t.ndim == 0:
            return t.view(1, 1, 1, 1, 1).expand(b, 1, 1, 1, 1)
        if t.ndim == 1:
            if t.shape[0] == b:
                return t.view(b, 1, 1, 1, 1)
            return t.mean().view(1, 1, 1, 1, 1).expand(b, 1, 1, 1, 1)
        return t
    return torch.full((b, 1, 1, 1, 1), float(val), device=dev, dtype=dt)


class _R5PretrainedBase(nn.Module):
    """Shared backbone: frozen DINOv3 + SRDTrans + full-res bypass + heads."""

    axes: str = "TYX"

    def __init__(
        self,
        *,
        srdtrans_ckpt: str | None = None,
        srdtrans_img_time: int = 64,
        srdtrans_grad_checkpoint: bool = True,
        dino_model: str = DEFAULT_DINO_MODEL,
        dino_dim: int = 32,
        baseline_window_radius: int = 18,
        bypass_channels: int = 32,
        head_channels: int = 32,
        pg_alpha: float = 0.01,
        pg_read_var: float = 1e-4,
        pg_learnable: bool = False,
        dc_mode: DCMode = "pg_soft",
        dropout: float = 0.0,
        anchor_version: str = "v1_r5",
        anchor_k_sigma: float = 2.0,
        anchor_k_quantum: float = 1.1,
        anchor_tau_floor: float = 0.05,
        anchor_passes: int = 1,
    ) -> None:
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.bypass_channels = int(bypass_channels)
        self.head_channels = int(head_channels)
        self.baseline_window_radius = int(baseline_window_radius)
        self.anchor_version = str(anchor_version)
        self.base_channels = 10  # shared base stacks have identical channel layout
        self.in_stack_channels = self.base_channels + self.dino_dim

        # Frozen DINOv3 encoder (trainable 1x1 projection only)
        self.dino = FrozenDINOv3Encoder(model_name=dino_model, proj_dim=self.dino_dim, pretrained=True)
        # Self-contained strict-LOO baseline anchor (versioned; default v1_r5)
        self.anchor = StrictLOOAnchor(
            window_radius=self.baseline_window_radius,
            anchor_version=self.anchor_version,
            k_sigma=anchor_k_sigma,
            k_quantum=anchor_k_quantum,
            tau_floor=anchor_tau_floor,
            anchor_passes=anchor_passes,
        )

        # Pretrained SRDTrans spatio-temporal backbone
        self.srdtrans = build_srdtrans(img_time=int(srdtrans_img_time), grad_checkpoint=bool(srdtrans_grad_checkpoint))
        ckpt = str(srdtrans_ckpt) if srdtrans_ckpt else DEFAULT_SRDTRANS_CKPT
        self.srdtrans_load_report = dict(load_srdtrans_pretrained(self.srdtrans, ckpt))

        # Identity-initialised 1x1x1 input adapter: maps the input stack to the
        # single channel SRDTrans expects.  Weight is 1.0 on slot 2 (the prior
        # anchor channel: T1 -> i0, T2 -> B_t) and 0 elsewhere, bias 0.
        self.srd_trans_adapter = nn.Conv3d(self.in_stack_channels, 1, kernel_size=1, bias=True)
        with torch.no_grad():
            self.srd_trans_adapter.weight.zero_()
            self.srd_trans_adapter.weight[:, 2, 0, 0, 0] = 1.0
            self.srd_trans_adapter.bias.zero_()

        # Full temporal-resolution lightweight convolutional dynamic bypass
        self.bypass_stem = nn.Conv3d(self.in_stack_channels, self.bypass_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bypass_blocks = nn.Sequential(
            _FullResDynamicBlock(self.bypass_channels, self.bypass_channels),
            _FullResDynamicBlock(self.bypass_channels, self.bypass_channels),
        )
        self.bypass_norm = nn.GroupNorm(_pick_groups(self.bypass_channels), self.bypass_channels)
        self.bypass_act = nn.SiLU(inplace=True)

        # Shared-capacity output head: concat(SRDTrans(1), bypass(C)) -> head
        self.head = nn.Sequential(
            nn.Conv3d(1 + self.bypass_channels, self.head_channels, kernel_size=1, bias=True),
            nn.GroupNorm(_pick_groups(self.head_channels), self.head_channels),
            nn.SiLU(inplace=True),
        )
        self.delta_head = nn.Conv3d(self.head_channels, 1, kernel_size=1)
        self.logvar_head = nn.Conv3d(self.head_channels, 1, kernel_size=1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -4.0)

        self.pg_alpha = float(pg_alpha)
        self.pg_read_var = float(pg_read_var)
        self.pg_dc = PoissonGaussianDC(
            mode="none" if dc_mode == "soft" else dc_mode,
            alpha=pg_alpha,
            read_var=pg_read_var,
            learnable=pg_learnable,
        )

    # ----- DC mode switching (M1 diagnostics) -----
    @property
    def dc_mode(self) -> str:
        return str(self.pg_dc.mode)

    def set_dc_mode(self, mode: DCMode) -> None:
        m = "pg_soft" if mode == "soft" else mode
        if m not in ("none", "hard", "pg_soft"):
            raise ValueError(f"Unsupported dc_mode {mode!r}; choose none/hard/pg_soft/soft")
        self.pg_dc.mode = m

    # ----- shared feature assembly -----
    def _noise_planes(self, like: torch.Tensor, alpha_override: Any, read_var_override: Any, dark_offset_norm: Any) -> torch.Tensor:
        a = _plane(alpha_override, like, self.pg_alpha).clamp_min(0.0)
        r = _plane(read_var_override, like, self.pg_read_var).clamp_min(0.0)
        doff = _plane(dark_offset_norm, like, 0.0)
        return torch.cat(
            [torch.log1p(a), torch.log1p(r), doff],
            dim=1,
        ).to(dtype=torch.float32)

    def _build_base_stack(
        self,
        *,
        dyn: torch.Tensor,
        mask: torch.Tensor,
        prior_anchor: torch.Tensor,
        baseline: torch.Tensor,
        coverage: torch.Tensor,
        hit_cov: torch.Tensor,
        dist_map: torch.Tensor,
        noise_planes: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble the 10-channel shared base stack (float32) with fixed slot layout.

        Slots: 0 ``dyn`` (T1: ``y_obs*m``; T2: ``m*(y-B_t)``), 1 ``mask``,
        2 ``prior_anchor`` (T1: ``i0``; T2: ``B_t``), 3 ``baseline``,
        4 ``coverage``, 5 ``hit_cov``, 6 ``dist_map``, 7-9 ``noise scalars``.
        """
        t = mask.shape[2]
        hit = hit_cov
        if hit.ndim == 5 and hit.shape[2] == t:
            hit_t = hit
        else:
            hit_t = hit.expand(-1, -1, t, -1, -1)
        return torch.cat(
            [
                dyn,
                mask,
                prior_anchor,
                baseline,
                coverage,
                hit_t,
                dist_map,
                noise_planes.expand(-1, -1, t, mask.shape[-2], mask.shape[-1]),
            ],
            dim=1,
        )

    def _encode_dino_once(self, baseline: torch.Tensor, dims_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute clip-level DINO features ONCE from the robust 2D reference B."""
        b_ref = baseline.detach().float().mean(dim=2, keepdim=True)  # (B,1,1,H,W)
        b_ref = b_ref.squeeze(2)  # (B,1,H,W)
        feat2d = self.dino(b_ref.to(dtype=self.dino.proj.weight.dtype))  # (B,D,H,W)
        b_ref_out = b_ref.unsqueeze(2).detach()  # (B,1,1,H,W)
        return feat2d, b_ref_out

    def _run_anchor(
        self,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        i0: torch.Tensor,
        *,
        alpha_override: float | torch.Tensor | None,
        read_var_override: float | torch.Tensor | None,
        dark_offset_norm: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run the versioned baseline anchor and normalise diagnostic keys.

        For ``v2_r6_temporal_loo`` the blind-estimated noise maps already
        supplied to the model (``alpha_override``, ``read_var_override``,
        ``dark_offset_norm``) are forwarded to the noise-adaptive estimator;
        none of them reads the target frame beyond what the existing PG-DC path
        already uses.  Returns ``(b_t, c_t, delta_y, extra)`` where ``extra``
        always contains ``anchor_support_count`` and ``anchor_fallback_mask``.
        """
        if self.anchor_version == "v2_r6_temporal_loo":
            alpha_plane = _plane(alpha_override, y_obs, self.pg_alpha).clamp_min(1e-3)
            read_var_plane = _plane(read_var_override, y_obs, self.pg_read_var).clamp_min(1e-6)
            doff_plane = _plane(dark_offset_norm, y_obs, 0.0)
            b_t, c_t, delta_y, metrics = self.anchor(
                y_obs,
                mask,
                i0,
                alpha_map=alpha_plane,
                read_var_map=read_var_plane,
                dark_offset_map=doff_plane,
                return_metrics=True,
            )
            extra = {
                "anchor_support_count": metrics["support_count"].to(dtype=y_obs.dtype),
                "anchor_fallback_mask": metrics["fallback_mask"],
            }
            return b_t, c_t, delta_y, extra
        b_t, c_t, delta_y = self.anchor(y_obs, mask, i0)
        extra = {
            "anchor_support_count": torch.zeros_like(b_t),
            "anchor_fallback_mask": (c_t <= 1e-3),
        }
        return b_t, c_t, delta_y, extra

    def _run_backbone(
        self,
        base_stack: torch.Tensor,
        dino_feat_t: torch.Tensor,
        *,
        pads: tuple[int, int],
    ) -> torch.Tensor:
        """Run identity adapter -> SRDTrans and full-res bypass -> head features."""
        x_stack = torch.cat([base_stack.to(dtype=dino_feat_t.dtype), dino_feat_t], dim=1)
        # SRDTrans path: identity-init 1x1x1 adapter -> pretrained backbone
        s_in = self.srd_trans_adapter(x_stack)
        s_out = self.srdtrans(s_in)
        # Full temporal-resolution bypass
        byp = self.bypass_stem(x_stack)
        byp = self.bypass_blocks(byp)
        byp = self.bypass_act(self.bypass_norm(byp))
        h = self.head(torch.cat([s_out.to(dtype=byp.dtype), byp], dim=1))
        return h


# ---------------------------------------------------------------------------
# T1: R5PretrainedControlNet
# ---------------------------------------------------------------------------


class R5PretrainedControlNet(_R5PretrainedBase):
    """T1 strong pretrained control: conventional concatenation + residual on ``I0``."""

    def __init__(
        self,
        *,
        srdtrans_ckpt: str | None = None,
        srdtrans_img_time: int = 64,
        srdtrans_grad_checkpoint: bool = True,
        dino_model: str = DEFAULT_DINO_MODEL,
        dino_dim: int = 32,
        baseline_window_radius: int = 18,
        bypass_channels: int = 32,
        head_channels: int = 32,
        pg_alpha: float = 0.01,
        pg_read_var: float = 1e-4,
        pg_learnable: bool = False,
        dc_mode: DCMode = "none",
        dropout: float = 0.0,
        anchor_version: str = "v1_r5",
        anchor_k_sigma: float = 2.0,
        anchor_k_quantum: float = 1.1,
        anchor_tau_floor: float = 0.05,
        anchor_passes: int = 1,
    ) -> None:
        super().__init__(
            srdtrans_ckpt=srdtrans_ckpt,
            srdtrans_img_time=srdtrans_img_time,
            srdtrans_grad_checkpoint=srdtrans_grad_checkpoint,
            dino_model=dino_model,
            dino_dim=dino_dim,
            baseline_window_radius=baseline_window_radius,
            bypass_channels=bypass_channels,
            head_channels=head_channels,
            pg_alpha=pg_alpha,
            pg_read_var=pg_read_var,
            pg_learnable=pg_learnable,
            dc_mode=dc_mode,
            dropout=dropout,
            anchor_version=anchor_version,
            anchor_k_sigma=anchor_k_sigma,
            anchor_k_quantum=anchor_k_quantum,
            anchor_tau_floor=anchor_tau_floor,
            anchor_passes=anchor_passes,
        )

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
        del cond
        if y_obs.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B,1,T,Y,X), got {tuple(y_obs.shape)}")
        m = mask.to(dtype=y_obs.dtype)
        b_t, c_t, delta_y, anchor_extra = self._run_anchor(
            y_obs,
            m,
            i0,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
        hit_cov = m.mean(dim=2, keepdim=True)  # (B,1,1,H,W) clip-level hit density
        noise = self._noise_planes(y_obs, alpha_override, read_var_override, dark_offset_norm)
        base_stack = self._build_base_stack(
            dyn=y_obs * m,
            mask=m,
            prior_anchor=i0,
            baseline=b_t,
            coverage=c_t,
            hit_cov=hit_cov,
            dist_map=dist_map.to(dtype=y_obs.dtype),
            noise_planes=noise,
        )
        b_ref_4d = b_t.detach().float().mean(dim=2)  # (B,1,H,W)
        dino_feat, b_ref_out = self._encode_dino_once(b_t, tuple(b_t.shape[-2:]))
        dino_feat_t = dino_feat.to(dtype=base_stack.dtype).unsqueeze(2).expand(-1, -1, y_obs.shape[2], -1, -1)

        h = self._run_backbone(base_stack, dino_feat_t, pads=(0, 0))
        delta_mu = self.delta_head(h)
        mu_raw = i0 + delta_mu
        log_var_prior = self.logvar_head(h).clamp(-10.0, 4.0)

        dc_out = self.pg_dc(
            mu_raw,
            log_var_prior,
            y_obs,
            m,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
        w_obs = dc_out["w_obs"]
        return {
            "mu": dc_out["mu"],
            "mu_raw": mu_raw,
            "baseline": b_t,
            "delta_mu": delta_mu,
            "coverage": c_t,
            "log_var": dc_out["log_var"],
            "log_var_prior": log_var_prior,
            "var": dc_out["var"],
            "pred_var": dc_out["var"],
            "var_prior": torch.exp(log_var_prior),
            "w_obs": w_obs,
            "dc_weight": w_obs,
            "B_ref": b_ref_out,
            **anchor_extra,
        }


# ---------------------------------------------------------------------------
# T2: R5PretrainedFullNet
# ---------------------------------------------------------------------------


class R5PretrainedFullNet(_R5PretrainedBase):
    """T2 full method: strict-LOO decomposition + anatomy+DINO gated mix + PG soft DC."""

    def __init__(
        self,
        *,
        srdtrans_ckpt: str | None = None,
        srdtrans_img_time: int = 64,
        srdtrans_grad_checkpoint: bool = True,
        dino_model: str = DEFAULT_DINO_MODEL,
        dino_dim: int = 32,
        baseline_window_radius: int = 18,
        bypass_channels: int = 32,
        head_channels: int = 32,
        pg_alpha: float = 0.01,
        pg_read_var: float = 1e-4,
        pg_learnable: bool = False,
        dc_mode: DCMode = "pg_soft",
        dropout: float = 0.0,
        anatomy_gate: bool = True,
        anatomy_anat_dim: int = 8,
        anchor_version: str = "v1_r5",
        anchor_k_sigma: float = 2.0,
        anchor_k_quantum: float = 1.1,
        anchor_tau_floor: float = 0.05,
        anchor_passes: int = 1,
    ) -> None:
        super().__init__(
            srdtrans_ckpt=srdtrans_ckpt,
            srdtrans_img_time=srdtrans_img_time,
            srdtrans_grad_checkpoint=srdtrans_grad_checkpoint,
            dino_model=dino_model,
            dino_dim=dino_dim,
            baseline_window_radius=baseline_window_radius,
            bypass_channels=bypass_channels,
            head_channels=head_channels,
            pg_alpha=pg_alpha,
            pg_read_var=pg_read_var,
            pg_learnable=pg_learnable,
            dc_mode=dc_mode,
            dropout=dropout,
            anchor_version=anchor_version,
            anchor_k_sigma=anchor_k_sigma,
            anchor_k_quantum=anchor_k_quantum,
            anchor_tau_floor=anchor_tau_floor,
            anchor_passes=anchor_passes,
        )
        self.anatomy_gate = bool(anatomy_gate)
        self.mix = AnatomyDinoGatedMix(self.head_channels, self.dino_dim, anat_dim=int(anatomy_anat_dim)) if self.anatomy_gate else nn.Identity()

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
        del cond
        if y_obs.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B,1,T,Y,X), got {tuple(y_obs.shape)}")
        m = mask.to(dtype=y_obs.dtype)
        b_t, c_t, delta_y, anchor_extra = self._run_anchor(
            y_obs,
            m,
            i0,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
        hit_cov = m.mean(dim=2, keepdim=True)
        noise = self._noise_planes(y_obs, alpha_override, read_var_override, dark_offset_norm)
        base_stack = self._build_base_stack(
            dyn=delta_y,
            mask=m,
            prior_anchor=b_t,
            baseline=b_t,
            coverage=c_t,
            hit_cov=hit_cov,
            dist_map=dist_map.to(dtype=y_obs.dtype),
            noise_planes=noise,
        )
        dino_feat, b_ref_out = self._encode_dino_once(b_t, tuple(b_t.shape[-2:]))
        dino_feat_t = dino_feat.to(dtype=base_stack.dtype).unsqueeze(2).expand(-1, -1, y_obs.shape[2], -1, -1)

        h = self._run_backbone(base_stack, dino_feat_t, pads=(0, 0))
        if self.anatomy_gate:
            h = self.mix(h, b_t, dino_feat.to(dtype=h.dtype))
        delta_mu = self.delta_head(h)
        mu_raw = b_t + delta_mu
        log_var_prior = self.logvar_head(h).clamp(-10.0, 4.0)

        dc_out = self.pg_dc(
            mu_raw,
            log_var_prior,
            y_obs,
            m,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
        w_obs = dc_out["w_obs"]
        return {
            "mu": dc_out["mu"],
            "mu_raw": mu_raw,
            "baseline": b_t,
            "delta_mu": delta_mu,
            "coverage": c_t,
            "log_var": dc_out["log_var"],
            "log_var_prior": log_var_prior,
            "var": dc_out["var"],
            "pred_var": dc_out["var"],
            "var_prior": torch.exp(log_var_prior),
            "w_obs": w_obs,
            "dc_weight": w_obs,
            "B_ref": b_ref_out,
            **anchor_extra,
        }


# ---------------------------------------------------------------------------
# R6 paired arms: T1R / T2R with deterministic v2_r6_temporal_loo anchor
# ---------------------------------------------------------------------------


class R6PretrainedControlNet(R5PretrainedControlNet):
    """R6 T1R control: identical to R5 T1 but with the deterministic
    ``anchor_version="v2_r6_temporal_loo"`` slow-baseline estimator."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("anchor_version", "v2_r6_temporal_loo")
        super().__init__(**kwargs)


class R6PretrainedFullNet(R5PretrainedFullNet):
    """R6 T2R full method: identical to R5 T2 but with the deterministic
    ``anchor_version="v2_r6_temporal_loo"`` slow-baseline estimator."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("anchor_version", "v2_r6_temporal_loo")
        super().__init__(**kwargs)
