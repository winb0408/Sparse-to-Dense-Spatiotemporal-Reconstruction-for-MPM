"""R4-04 unit tests: local (4,8,8) 3D window attention block (odd shapes, z=5, seams, budgets)."""
from __future__ import annotations

import torch

from spur_mpm.v2.models.ad_recon_struct import ADReconStruct
from spur_mpm.v2.models.blocks import LocalWindowAttentionBlock3D
from spur_mpm.v2.models.registry import build_v2_model, count_parameters


def test_window_attention_block_odd_shapes_and_shallow_z():
    torch.manual_seed(0)
    blk = LocalWindowAttentionBlock3D(16, window=(4, 8, 8), num_heads=4).eval()
    with torch.no_grad():
        for g in (blk.gamma_attn, blk.gamma_conv, blk.gamma_ffn):
            g.fill_(0.5)
    for shape in [(1, 16, 5, 17, 19), (2, 16, 7, 25, 13), (1, 16, 16, 64, 64), (1, 16, 4, 8, 8)]:
        x = torch.randn(*shape, requires_grad=True)
        out = blk(x)
        assert out.shape == shape
        assert torch.isfinite(out).all()
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_window_attention_is_strictly_local_no_seam_leakage():
    torch.manual_seed(1)
    blk = LocalWindowAttentionBlock3D(16, window=(4, 8, 8), num_heads=4).eval()
    # GroupNorm couples spatially across the entire volume; replace norms with
    # Identity here so this test isolates the window-attention seam locality.
    blk.norm1 = torch.nn.Identity()
    blk.norm2 = torch.nn.Identity()
    blk.norm3 = torch.nn.Identity()
    with torch.no_grad():
        blk.gamma_attn.fill_(1.0)
        blk.gamma_conv.fill_(0.0)
        blk.gamma_ffn.fill_(0.0)
        # make proj non-zero so attention contributes
        torch.nn.init.normal_(blk.proj.weight, std=0.02)
    x = torch.randn(1, 16, 8, 16, 16)
    x2 = x.clone()
    # perturb one voxel inside window (0,0,0)
    x2[0, :, 0, 0, 0] += 5.0
    with torch.no_grad():
        y1 = blk(x)
        y2 = blk(x2)
    diff = (y1 - y2).abs()
    # outside window (z 0..3, y 0..7, x 0..7): zero leakage across window seam
    outside = diff.clone()
    outside[:, :, 0:4, 0:8, 0:8] = 0.0
    assert float(outside.max()) < 1e-6, f"cross-window leakage {outside.max()}"
    assert float(diff[:, :, 0:4, 0:8, 0:8].max()) > 1e-6


def test_window_attention_is_identity_at_initialization():
    torch.manual_seed(2)
    blk = LocalWindowAttentionBlock3D(16, window=(4, 8, 8), num_heads=4).eval()
    x = torch.randn(1, 16, 5, 9, 11)
    with torch.no_grad():
        assert torch.allclose(blk(x), x, atol=1e-6)


def test_r4_04_ad_recon_struct_window_attn_param_budget_and_registry():
    base = build_v2_model({"model": {"name": "ad_recon_struct", "base_channels": 32}, "sampling": {"axes": "ZYX"}})
    win = build_v2_model({"model": {"name": "ad_recon_struct", "base_channels": 32, "bot2_type": "window_attn"},
                          "sampling": {"axes": "ZYX"}})
    n0, n1 = count_parameters(base), count_parameters(win)
    rel = (n1 - n0) / n0
    assert abs(rel) <= 0.10, f"param delta {rel:+.3%} exceeds ±10%"
    assert n1 < 1_027_969, "must stay below UNet3D-L1 comparator"
    y = torch.randn(1, 1, 5, 24, 30)
    m = (torch.rand_like(y) > 0.75).float()
    out = win(y, m, torch.randn_like(y), torch.rand_like(y))
    assert out["mu"].shape == y.shape and torch.isfinite(out["mu"]).all()
