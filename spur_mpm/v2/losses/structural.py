"""Structural fidelity losses for SPUR-MPM v2 (Innovation 3b).

Targets the capillary / dendritic spine skeleton-recall collapse exposed in v1:
- Heteroscedastic NLL (or Charbonnier for deterministic baselines)
- Missing-only Charbonnier loss (prevents observed lines from masking gap error)
- Anisotropic high-frequency gradient loss (weighted by physical voxel anisotropy)
- Differentiable 3D/2D ``soft-clDice`` (Shit et al., CVPR 2021) for expert-GT
  structural datasets (MiniVess, DeepD3).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spur_mpm.v2.losses.heteroscedastic import HeteroscedasticNLLLoss

__all__ = [
    "charbonnier_loss",
    "anisotropic_gradient_loss",
    "soft_skeletonize",
    "SoftClDiceLoss",
    "StructuralFidelityLoss",
]


def charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-3,
) -> torch.Tensor:
    diff = torch.sqrt((pred - target) ** 2 + eps * eps)
    if mask is not None:
        w = mask.to(dtype=pred.dtype)
        return (diff * w).sum() / w.sum().clamp_min(1.0)
    return diff.mean()


def anisotropic_gradient_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    z_weight: float = 0.2,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Anisotropic first-order spatial gradient loss on ``(B, C, Z, Y, X)``."""
    loss = pred.new_tensor(0.0)
    denom = 0.0
    if pred.shape[-1] > 1:
        gx_p = pred[..., 1:] - pred[..., :-1]
        gx_t = target[..., 1:] - target[..., :-1]
        loss = loss + torch.sqrt((gx_p - gx_t) ** 2 + eps * eps).mean()
        denom += 1.0
    if pred.shape[-2] > 1:
        gy_p = pred[..., 1:, :] - pred[..., :-1, :]
        gy_t = target[..., 1:, :] - target[..., :-1, :]
        loss = loss + torch.sqrt((gy_p - gy_t) ** 2 + eps * eps).mean()
        denom += 1.0
    if pred.ndim == 5 and pred.shape[-3] > 1 and z_weight > 0:
        gz_p = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
        gz_t = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
        loss = loss + float(z_weight) * torch.sqrt((gz_p - gz_t) ** 2 + eps * eps).mean()
        denom += float(z_weight)
    return loss / max(denom, 1.0)


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    if img.ndim == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    if img.ndim == 5:
        p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
        p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
        p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)
    raise ValueError(f"Expected 4D or 5D tensor, got {img.ndim}D")


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    if img.ndim == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    if img.ndim == 5:
        return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))
    raise ValueError(f"Expected 4D or 5D tensor, got {img.ndim}D")


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(prob: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Differentiable morphological soft-skeletonization (Shit et al., CVPR 2021)."""
    img = prob.clamp(0.0, 1.0)
    opened = _soft_open(img)
    skel = F.relu(img - opened)
    for _ in range(max(1, int(iters))):
        img = _soft_erode(img)
        opened = _soft_open(img)
        delta = F.relu(img - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDiceLoss(nn.Module):
    """Differentiable centerline Dice loss ``1 - clDice(pred_prob, target_mask)``."""

    def __init__(self, *, iters: int = 5, smooth: float = 1.0) -> None:
        super().__init__()
        self.iters = int(iters)
        self.smooth = float(smooth)

    def forward(self, pred_prob: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        vp = pred_prob.clamp(0.0, 1.0)
        vt = target_mask.to(dtype=pred_prob.dtype).clamp(0.0, 1.0)
        sp = soft_skeletonize(vp, iters=self.iters)
        st = soft_skeletonize(vt, iters=self.iters)
        dims = tuple(range(1, vp.ndim))
        tprec = ((sp * vt).sum(dim=dims) + self.smooth) / (sp.sum(dim=dims) + self.smooth)
        tsens = ((st * vp).sum(dim=dims) + self.smooth) / (st.sum(dim=dims) + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
        return (1.0 - cl_dice).mean()


class StructuralFidelityLoss(nn.Module):
    """Composite structural loss: NLL/Charbonnier + Missing Charb + AnisoGrad + soft-clDice."""

    def __init__(
        self,
        *,
        use_nll: bool = True,
        beta_nll: float = 0.5,
        w_miss: float = 1.0,
        w_grad: float = 0.25,
        w_topo: float = 0.20,
        z_grad_weight: float = 0.2,
        cldice_iters: int = 5,
        soft_mask_sharpness: float = 10.0,
    ) -> None:
        super().__init__()
        self.use_nll = bool(use_nll)
        self.nll = HeteroscedasticNLLLoss(beta=beta_nll)
        self.w_miss = float(w_miss)
        self.w_grad = float(w_grad)
        self.w_topo = float(w_topo)
        self.z_grad_weight = float(z_grad_weight)
        self.cldice = SoftClDiceLoss(iters=cldice_iters)
        self.soft_mask_sharpness = float(soft_mask_sharpness)

    def _intensity_to_soft_fg(self, mu: torch.Tensor, ref: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
        """Convert predicted intensity to soft foreground probability anchored at GT mask boundary."""
        m = gt_mask > 0.5
        probs = []
        for b in range(mu.shape[0]):
            mb = m[b]
            rb = ref[b]
            if mb.any() and (~mb).any():
                fg_med = rb[mb].median().detach()
                bg_med = rb[~mb].median().detach()
                thr = 0.5 * (fg_med + bg_med)
                scale = (fg_med - bg_med).abs().clamp_min(1e-3)
                logit = self.soft_mask_sharpness * (mu[b] - thr) / scale
            else:
                logit = self.soft_mask_sharpness * (mu[b] - 0.5)
            probs.append(torch.sigmoid(logit))
        return torch.stack(probs, dim=0)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor,
        *,
        gt_seg_mask: torch.Tensor | None = None,
        seg_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        mu = out["mu"]
        log_var = out["log_var"]
        miss = 1.0 - mask.to(dtype=mu.dtype)

        if self.use_nll:
            l_base = self.nll(mu, log_var, target)
        else:
            l_base = charbonnier_loss(mu, target)

        l_miss = charbonnier_loss(mu, target, mask=miss) if self.w_miss > 0 else mu.new_tensor(0.0)
        l_grad = (
            anisotropic_gradient_loss(mu, target, z_weight=self.z_grad_weight)
            if self.w_grad > 0
            else mu.new_tensor(0.0)
        )

        if self.w_topo > 0 and gt_seg_mask is not None and gt_seg_mask.sum() > 0:
            if seg_head is not None:
                pred_prob = torch.sigmoid(seg_head(mu))
            else:
                pred_prob = self._intensity_to_soft_fg(mu, target, gt_seg_mask)
            l_topo = self.cldice(pred_prob, gt_seg_mask)
        else:
            l_topo = mu.new_tensor(0.0)

        total = l_base + self.w_miss * l_miss + self.w_grad * l_grad + self.w_topo * l_topo
        return {
            "loss": total,
            "base": l_base.detach(),
            "miss": l_miss.detach(),
            "grad": l_grad.detach(),
            "topo": l_topo.detach(),
        }
