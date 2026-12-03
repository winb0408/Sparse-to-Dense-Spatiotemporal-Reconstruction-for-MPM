"""Tests for heteroscedastic, structural (soft-clDice), and functional (anti-bleed) losses."""

from __future__ import annotations

import torch

from spur_mpm.v2.losses.functional import (
    FunctionalFidelityLoss,
    anti_bleed_correlation_loss,
    temporal_derivative_loss,
    temporal_highpass,
)
from spur_mpm.v2.losses.heteroscedastic import HeteroscedasticNLLLoss
from spur_mpm.v2.losses.structural import SoftClDiceLoss, StructuralFidelityLoss


def test_heteroscedastic_nll_optimum_matches_true_mse():
    crit = HeteroscedasticNLLLoss(beta=0.0)
    mu = torch.zeros(1000)
    target = torch.randn(1000) * 0.3  # variance ~ 0.09
    lv_good = torch.full((1000,), float(torch.log(torch.tensor(0.09))))
    lv_bad = torch.full((1000,), float(torch.log(torch.tensor(1.5))))
    assert float(crit(mu, lv_good, target)) < float(crit(mu, lv_bad, target))


def test_soft_cldice_detects_vessel_break_and_backprops():
    crit = SoftClDiceLoss(iters=4)
    gt = torch.zeros(1, 1, 8, 24, 24)
    gt[:, :, 4, 12, 2:22] = 1.0  # Intact thin 1-voxel vessel

    pred_intact = gt.clone().requires_grad_(True)
    pred_broken = gt.clone()
    pred_broken[:, :, 4, 12, 10:14] = 0.0  # 4-voxel break in middle
    pred_broken.requires_grad_(True)

    l_intact = crit(pred_intact, gt)
    l_broken = crit(pred_broken, gt)
    assert float(l_broken.item()) > float(l_intact.item()) + 0.05

    l_broken.backward()
    assert pred_broken.grad is not None and torch.isfinite(pred_broken.grad).all()


def test_structural_loss_with_and_without_gt_mask():
    crit = StructuralFidelityLoss(use_nll=True, w_miss=1.0, w_grad=0.25, w_topo=0.2)
    mu = torch.rand(2, 1, 6, 16, 16, requires_grad=True)
    lv = torch.full_like(mu, -3.0, requires_grad=True)
    tgt = torch.rand(2, 1, 6, 16, 16)
    msk = (torch.rand_like(tgt) > 0.75).float()
    gt_seg = (tgt > 0.7).float()

    r_no_seg = crit({"mu": mu, "log_var": lv}, tgt, msk, gt_seg_mask=None)
    assert float(r_no_seg["topo"].item()) == 0.0
    r_seg = crit({"mu": mu, "log_var": lv}, tgt, msk, gt_seg_mask=gt_seg)
    assert float(r_seg["topo"].item()) > 0.0
    r_seg["loss"].backward()
    assert torch.isfinite(mu.grad).all()


def test_functional_losses_cancel_f0_and_penalize_bleeding():
    t, h, w = 24, 32, 32
    # Constant static F0 disappears under temporal high-pass
    static_f0 = torch.full((1, 1, t, h, w), 5.0)
    assert float(temporal_highpass(static_f0, window=9).abs().max().item()) < 1e-5

    # Two neighboring 8x8 somata with uncorrelated firing patterns
    gt = torch.full((1, 1, t, h, w), 0.2)
    time_axis = torch.arange(t, dtype=torch.float32)
    s1 = torch.exp(-0.5 * ((time_axis - 6.0) / 1.5) ** 2)
    s2 = torch.exp(-0.5 * ((time_axis - 18.0) / 1.5) ** 2)
    gt[0, 0, :, 0:8, 0:8] += s1[:, None, None]
    gt[0, 0, :, 0:8, 8:16] += s2[:, None, None]

    # Spatially bled prediction mixes 50% of s1 into soma 2
    bled = gt.clone()
    bled[0, 0, :, 0:8, 8:16] += 0.5 * s1[:, None, None]
    bled.requires_grad_(True)

    l_clean = anti_bleed_correlation_loss(gt, gt, patch_size=8)
    l_bled = anti_bleed_correlation_loss(bled, gt, patch_size=8)
    assert float(l_clean.item()) < 1e-4
    assert float(l_bled.item()) > 0.15

    # Damped peaks penalized by temporal derivative loss
    damped = 0.2 + 0.5 * (gt - 0.2)
    assert float(temporal_derivative_loss(damped, gt)) > float(temporal_derivative_loss(gt, gt))

    # Full composite functional loss backprops cleanly
    crit = FunctionalFidelityLoss()
    lv = torch.full_like(bled, -3.0, requires_grad=True)
    res = crit({"mu": bled, "log_var": lv}, gt)
    res["loss"].backward()
    assert torch.isfinite(bled.grad).all() and torch.isfinite(lv.grad).all()
