"""Functional calcium imaging fidelity losses for SPUR-MPM v2 (Innovation 3a).

Directly prevents ΔF/F waveform damping, onset lag, and cross-neuron spatial bleeding:
  L_func = L_het_NLL
         + lambda_hp   * ||H_t(mu) - H_t(R)||_1               (temporal high-pass ΔF)
         + lambda_dt   * ||∂_t mu - ∂_t R||_1                 (onset/decay derivative)
         + lambda_corr * L_temp_corr(mu, R)                   (active-patch temporal r)
         + lambda_iso  * L_anti_bleed(mu, R)                  (cross-patch corr matrix)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spur_mpm.v2.losses.heteroscedastic import HeteroscedasticNLLLoss

__all__ = [
    "temporal_highpass",
    "temporal_derivative_loss",
    "extract_patch_traces",
    "active_patch_correlation_loss",
    "anti_bleed_correlation_loss",
    "FunctionalFidelityLoss",
]


def temporal_highpass(x: torch.Tensor, window: int = 11) -> torch.Tensor:
    """Extract temporal high-pass fluctuation ``H_t(X) = X - local_slow_baseline(X)``.

    Uses symmetric replicate-padded moving average along axis ``T`` (dim=2) so
    static fluorescence ``F0`` (which carries ~85% of pixel energy) is removed
    and the loss focuses strictly on dynamic calcium transients ``ΔF(t)``.
    """
    t = x.shape[2]
    k = min(int(window), t)
    if k % 2 == 0:
        k = max(1, k - 1)
    if k <= 1:
        return x - x.mean(dim=2, keepdim=True)
    pad = k // 2
    x_pad = F.pad(x, (0, 0, 0, 0, pad, pad), mode="replicate")
    slow = F.avg_pool3d(x_pad, kernel_size=(k, 1, 1), stride=1)
    return x - slow


def temporal_derivative_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    rising_boost: float = 1.5,
) -> torch.Tensor:
    """First-order temporal derivative L1 loss with optional boost on rising spike edges."""
    if pred.shape[2] < 2:
        return pred.new_tensor(0.0)
    dp = pred[:, :, 1:] - pred[:, :, :-1]
    dt = target[:, :, 1:] - target[:, :, :-1]
    err = (dp - dt).abs()
    if rising_boost > 1.0:
        # Up-weight positive rising transient edges to discourage peak clipping / lag
        rising = (dt > 0).to(dtype=pred.dtype)
        w = 1.0 + (float(rising_boost) - 1.0) * rising
        return (err * w).mean()
    return err.mean()


def extract_patch_traces(
    x: torch.Tensor,
    patch_size: int = 8,
) -> tuple[torch.Tensor, int, int]:
    """Pool spatial ``(H, W)`` into non-overlapping patches -> ``(B, N_patches, T)``.

    Returns ``(traces, n_py, n_px)``.
    """
    b, c, t, h, w = x.shape
    p = max(1, min(int(patch_size), h, w))
    # Average pool spatially across (p, p) non-overlapping patches
    x_2d = x.mean(dim=1)  # (B, T, H, W)
    pooled = F.avg_pool2d(x_2d, kernel_size=p, stride=p)  # (B, T, n_py, n_px)
    n_py, n_px = pooled.shape[-2], pooled.shape[-1]
    traces = pooled.flatten(2).transpose(1, 2)  # (B, N, T)
    return traces, n_py, n_px


def _zscore_temporal(traces: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = traces.mean(dim=-1, keepdim=True)
    centered = traces - mean
    std = torch.sqrt((centered ** 2).mean(dim=-1, keepdim=True) + eps * eps)
    return centered / std


def active_patch_correlation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    patch_size: int = 8,
    top_fraction: float = 0.35,
    min_std: float = 1e-4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1 - Pearson r over active spatial patches whose GT temporal variance exceeds noise."""
    if pred.shape[2] < 3:
        return pred.new_tensor(0.0)
    p_tr, _, _ = extract_patch_traces(pred, patch_size=patch_size)
    t_tr, _, _ = extract_patch_traces(target, patch_size=patch_size)

    t_std = t_tr.std(dim=-1)  # (B, N)
    p_z = _zscore_temporal(p_tr, eps=eps)
    t_z = _zscore_temporal(t_tr, eps=eps)
    corr = (p_z * t_z).mean(dim=-1)  # (B, N) in [-1, 1]

    losses = []
    n_patches = t_tr.shape[1]
    k_active = max(1, int(round(n_patches * float(top_fraction))))
    for b in range(pred.shape[0]):
        stds = t_std[b]
        # Select patches above min_std, capped to top k_active most temporally dynamic patches
        valid = stds > min_std
        if not valid.any():
            continue
        k = min(k_active, int(valid.sum().item()))
        top_idx = torch.topk(stds, k=k, largest=True).indices
        losses.append((1.0 - corr[b, top_idx]).mean())

    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def anti_bleed_correlation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    patch_size: int = 8,
    max_patches: int = 64,
    neighbor_boost: float = 2.0,
    min_std: float = 1e-4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Penalize distortion of off-diagonal pairwise temporal correlation matrix across patches.

    Directly suppresses cross-soma spatial bleeding (artificial synchrony between
    nearby neurons) by weighting spatially adjacent patch pairs higher via
    ``neighbor_boost``.
    """
    if pred.shape[2] < 3:
        return pred.new_tensor(0.0)
    p_tr, n_py, n_px = extract_patch_traces(pred, patch_size=patch_size)
    t_tr, _, _ = extract_patch_traces(target, patch_size=patch_size)
    n_total = p_tr.shape[1]
    if n_total < 2:
        return pred.new_tensor(0.0)

    # Precompute 2D grid coordinates for spatial-proximity weighting
    ys = torch.arange(n_py, device=pred.device, dtype=pred.dtype)
    xs = torch.arange(n_px, device=pred.device, dtype=pred.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)  # (N, 2)

    losses = []
    t_std = t_tr.std(dim=-1)  # (B, N)
    for b in range(pred.shape[0]):
        stds = t_std[b]
        active = torch.nonzero(stds > min_std, as_tuple=False).squeeze(-1)
        if active.numel() < 2:
            continue
        if active.numel() > max_patches:
            # Keep the most active patches for O(K^2) efficiency
            top_rel = torch.topk(stds[active], k=max_patches, largest=True).indices
            idx = active[top_rel]
        else:
            idx = active

        pz = _zscore_temporal(p_tr[b, idx], eps=eps)  # (K, T)
        tz = _zscore_temporal(t_tr[b, idx], eps=eps)  # (K, T)
        c_pred = (pz @ pz.transpose(0, 1)) / float(pz.shape[-1])
        c_gt = (tz @ tz.transpose(0, 1)) / float(tz.shape[-1])

        k = idx.numel()
        eye = torch.eye(k, device=pred.device, dtype=torch.bool)
        off_mask = ~eye

        # Boost spatially adjacent patches (grid distance <= 2 patches)
        c_sel = coords[idx]
        dist_mat = torch.cdist(c_sel, c_sel, p=2.0)
        near = (dist_mat <= 2.1) & off_mask
        w = off_mask.to(dtype=pred.dtype)
        if neighbor_boost > 1.0:
            w = w + (float(neighbor_boost) - 1.0) * near.to(dtype=pred.dtype)

        diff = (c_pred - c_gt).abs()
        losses.append((diff * w).sum() / w.sum().clamp_min(1.0))

    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


class FunctionalFidelityLoss(nn.Module):
    """Composite functional calcium fidelity objective (Innovation 3a, R1-11 hardened).

    Applies missing-row weighting on ``(1 - mask)`` and computes temporal high-pass
    (``L_hp``) and rising-edge derivative (``L_dt``) losses on spatially block-pooled
    (``4x4`` or ``8x8``) denoised patches so single-pixel shot noise cannot induce a
    positive bias under ``rising_boost > 1``.
    """

    def __init__(
        self,
        *,
        use_nll: bool = True,
        beta_nll: float = 0.5,
        w_miss: float = 1.0,
        w_hp: float = 0.5,
        w_dt: float = 0.3,
        w_corr: float = 0.25,
        w_anti_bleed: float = 0.25,
        hp_window: int = 25,
        patch_size: int = 8,
        temporal_pool_size: int = 4,
        rising_boost: float = 1.5,
        neighbor_boost: float = 2.0,
    ) -> None:
        super().__init__()
        self.use_nll = bool(use_nll)
        self.nll = HeteroscedasticNLLLoss(beta=beta_nll)
        self.w_miss = float(w_miss)
        self.w_hp = float(w_hp)
        self.w_dt = float(w_dt)
        self.w_corr = float(w_corr)
        self.w_anti_bleed = float(w_anti_bleed)
        self.hp_window = int(hp_window)
        self.patch_size = int(patch_size)
        self.temporal_pool_size = max(1, int(temporal_pool_size))
        self.rising_boost = float(rising_boost)
        self.neighbor_boost = float(neighbor_boost)

    @staticmethod
    def _spatial_block_pool(x: torch.Tensor, pool: int) -> torch.Tensor:
        if pool <= 1 or x.shape[-2] < pool or x.shape[-1] < pool:
            return x
        return F.avg_pool3d(x, kernel_size=(1, pool, pool), stride=(1, pool, pool))

    def forward(
        self,
        out: dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        mu = out["mu"]
        log_var = out["log_var"]

        if self.use_nll:
            l_base = self.nll(mu, log_var, target)
        else:
            l_base = F.l1_loss(mu, target)

        if mask is not None and self.w_miss > 0:
            miss = 1.0 - mask.to(dtype=mu.dtype)
            miss_sum = miss.sum().clamp_min(1.0)
            l_miss = ((mu - target).abs() * miss).sum() / miss_sum
        else:
            l_miss = mu.new_tensor(0.0)

        # Spatially block-pool (4x4 / 8x8) before temporal high-pass & derivative losses (R1-11)
        mu_p = self._spatial_block_pool(mu, self.temporal_pool_size)
        tgt_p = self._spatial_block_pool(target, self.temporal_pool_size)

        if self.w_hp > 0:
            hp_p = temporal_highpass(mu_p, window=self.hp_window)
            hp_t = temporal_highpass(tgt_p, window=self.hp_window)
            l_hp = F.l1_loss(hp_p, hp_t)
        else:
            l_hp = mu.new_tensor(0.0)

        l_dt = (
            temporal_derivative_loss(mu_p, tgt_p, rising_boost=self.rising_boost)
            if self.w_dt > 0
            else mu.new_tensor(0.0)
        )
        l_corr = (
            active_patch_correlation_loss(mu, target, patch_size=self.patch_size)
            if self.w_corr > 0
            else mu.new_tensor(0.0)
        )
        l_iso = (
            anti_bleed_correlation_loss(
                mu,
                target,
                patch_size=self.patch_size,
                neighbor_boost=self.neighbor_boost,
            )
            if self.w_anti_bleed > 0
            else mu.new_tensor(0.0)
        )

        total = (
            l_base
            + self.w_miss * l_miss
            + self.w_hp * l_hp
            + self.w_dt * l_dt
            + self.w_corr * l_corr
            + self.w_anti_bleed * l_iso
        )
        return {
            "loss": total,
            "base": l_base.detach(),
            "miss": l_miss.detach(),
            "hp": l_hp.detach(),
            "dt": l_dt.detach(),
            "corr": l_corr.detach(),
            "anti_bleed": l_iso.detach(),
        }
