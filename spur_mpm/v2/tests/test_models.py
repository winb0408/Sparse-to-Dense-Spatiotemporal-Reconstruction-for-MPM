"""Tests for AD-Recon-Struct, AD-Recon-Func, baselines, and registry invariants."""

from __future__ import annotations

import pytest
import torch

from spur_mpm.v2.models.ad_recon_func import ADReconFunc
from spur_mpm.v2.models.ad_recon_struct import ADReconStruct
from spur_mpm.v2.models.blocks import AnatomyGatedSpatialAttention, MaskNormalizedBaselineAnchor
from spur_mpm.v2.models.registry import build_v2_model, count_parameters


def test_ad_recon_models_parameter_budgets_and_shapes():
    struct = ADReconStruct(base_channels=32)
    func = ADReconFunc(base_channels=32)
    p_s = count_parameters(struct)
    p_f = count_parameters(func)
    # Lightweight (~0.8M - 1.8M, strictly less than half of v1 DualPrior's 3.88M!)
    assert 400_000 < p_s < 2_000_000, f"ADReconStruct params={p_s}"
    assert 400_000 < p_f < 2_000_000, f"ADReconFunc params={p_f}"

    # Odd spatial sizes should pass cleanly via reflect pad/unpad
    y = torch.randn(1, 1, 6, 30, 34)
    m = (torch.rand_like(y) > 0.75).float()
    i0 = torch.randn_like(y)
    dist = torch.rand_like(y)

    out_s = struct(y, m, i0, dist)
    assert out_s["mu"].shape == y.shape
    assert out_s["log_var"].shape == y.shape
    assert torch.isfinite(out_s["mu"]).all()

    out_f = func(y, m, i0, dist)
    assert out_f["mu"].shape == y.shape
    assert out_f["baseline"].shape == y.shape
    assert out_f["coverage"].shape == y.shape
    assert func.temporal_downsampling_factor == 1
    # Verify NO Conv3d layer inside ADReconFunc uses temporal stride > 1
    for mod in func.modules():
        if isinstance(mod, torch.nn.Conv3d):
            assert mod.stride[0] == 1, f"Forbidden temporal downsampling in {mod}"


def test_baseline_anchor_resists_positive_calcium_spikes():
    anchor = MaskNormalizedBaselineAnchor(window_radius=4, spike_scale_init=0.1)
    t, h, w = 16, 16, 16
    base_val = 0.2
    y = torch.full((1, 1, t, h, w), base_val)
    # Inject a huge +2.0 calcium spike at frame 8
    y[:, :, 8, :, :] = 2.2
    # PSIS ky=4 mask
    mask = torch.zeros_like(y)
    phases = [0, 2, 1, 3]
    for ti in range(t):
        mask[:, :, ti, phases[ti % 4] :: 4, :] = 1.0
    i0 = torch.full_like(y, base_val)

    baseline, cov, delta_y = anchor(y * mask, mask, i0)
    # Coverage is strictly > 0 everywhere under PSIS (even at frame 0 boundary)
    assert float(cov.min().item()) > 0.05
    assert float(cov[:, :, 4:-4].min().item()) > 0.15
    # Robust baseline at spike frame remains close to 0.2 (far below naive spike pull)
    assert abs(float(baseline[:, :, 8].mean().item()) - base_val) < 0.08
    # Residual captures the positive spike clearly on observed rows at frame 8
    obs8 = mask[:, :, 8] > 0.5
    assert float(delta_y[:, :, 8][obs8].mean().item()) > 1.8


def test_anatomy_gate_forward_and_gradients():
    gate = AnatomyGatedSpatialAttention(channels=16)
    feat = torch.randn(1, 16, 4, 16, 16, requires_grad=True)
    baseline = torch.zeros(1, 1, 4, 16, 16)
    baseline[..., :8] = 1.0  # Sharp vertical soma boundary
    out = gate(feat, baseline)
    assert out.shape == feat.shape
    out.sum().backward()
    assert torch.isfinite(feat.grad).all()


def test_registry_enforces_strict_zyx_vs_tyx_separation():
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "ad_recon_func"}, "sampling": {"axes": "ZYX"}})
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "ad_recon_struct"}, "sampling": {"axes": "TYX"}})
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "iris_static"}, "sampling": {"axes": "ZYX"}})

    for name, axes in (
        ("ad_recon_struct", "ZYX"),
        ("unet3d_l1", "ZYX"),
        ("ad_recon_func", "TYX"),
        ("unet3d_l1", "TYX"),
        ("iris_static", "TYX"),
    ):
        m = build_v2_model({"model": {"name": name, "base_channels": 16}, "sampling": {"axes": axes}})
        y = torch.randn(1, 1, 4, 16, 16)
        out = m(y, torch.ones_like(y), y, torch.zeros_like(y))
        assert out["mu"].shape == y.shape
