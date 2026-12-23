"""R4-01 P1-2: FP16-safe anatomy attention aggregation and PG-DC physical expectation tests."""

from __future__ import annotations

import torch

from spur_mpm.v2.models.blocks import AnatomyGatedSpatialAttention
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.physics.pg_dc import expected_positive_part, pg_soft_dc


def test_anatomy_aggregate_matches_fp32_reference_and_survives_large_values():
    torch.manual_seed(0)
    gate = AnatomyGatedSpatialAttention(channels=4, anat_dim=8).eval()
    anat = torch.randn(1, 8, 4, 16, 16) * 100.0  # large anatomy features in FP16 range
    val = torch.randn(1, 4, 4, 16, 16) * 1000.0
    with torch.no_grad():
        out = gate._aggregate_3x3(anat, val)
    assert torch.isfinite(out).all()
    assert out.dtype == val.dtype

    # Mathematical equivalence against an explicit FP64 reference implementation.
    anat64 = anat.double()
    val64 = val.double()
    h, w = val64.shape[-2:]
    ap = torch.nn.functional.pad(anat64, (1, 1, 1, 1, 0, 0), mode="replicate")
    vp = torch.nn.functional.pad(val64, (1, 1, 1, 1, 0, 0), mode="replicate")
    inv_temp = torch.exp(-gate.log_temp.double()).clamp(0.1, 10.0) / (anat64.shape[1] ** 0.5)
    sims = []
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            a_nb = ap[..., dy : dy + h, dx : dx + w]
            sims.append(-((anat64 - a_nb) ** 2).sum(dim=1, keepdim=True) * inv_temp)
    attn = torch.softmax(torch.cat(sims, dim=1), dim=1)
    ref = torch.zeros_like(val64)
    k = 0
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            ref = ref + attn[:, k : k + 1] * vp[..., dy : dy + h, dx : dx + w]
            k += 1
    assert torch.allclose(out.double(), ref, atol=1e-3, rtol=1e-6)


def test_anatomy_gate_does_not_overflow_fp16_autocast_with_large_features():
    gate = AnatomyGatedSpatialAttention(channels=8, anat_dim=8).train()
    # Values inside the FP16 representable range, but large enough that a
    # float16 squared-anatomy-distance accumulation would overflow (65504).
    feat = (torch.randn(1, 8, 4, 16, 16) * 1e3).half().requires_grad_(True)
    baseline = (torch.randn(1, 1, 4, 16, 16) * 200.0).half()
    with torch.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        out = gate(feat, baseline)
    assert torch.isfinite(out).all()


def test_expected_positive_part_is_positive_everywhere_and_matches_mc():
    torch.manual_seed(1)
    mu = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0])
    sigma = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    ep = expected_positive_part(mu, sigma)
    assert (ep > 0.0).all()
    assert (ep >= mu.clamp_min(0.0) - 1e-5).all()
    # brute-force Monte Carlo check
    x = mu[:, None] + sigma[:, None] * torch.randn(8, 200_000)
    mc = x.clamp_min(0.0).mean(dim=1)
    assert torch.allclose(ep, mc, atol=0.02, rtol=0.05)


def test_pg_dc_dark_zero_read_var_keeps_finite_posterior_and_gradients():
    mu = torch.full((1, 1, 4, 8, 8), -0.5, requires_grad=True)
    log_var = torch.full((1, 1, 4, 8, 8), -3.0, requires_grad=True)
    y = torch.zeros_like(mu)
    m = torch.ones_like(mu)
    dc = build_v2_model({"model": {"name": "ad_recon_func", "base_channels": 8}, "sampling": {"axes": "TYX"}})
    out = dc.pg_dc(mu, log_var, y, m, alpha_override=2.0, read_var_override=0.0, dark_offset_norm=0.5)
    assert torch.isfinite(out["mu"]).all() and torch.isfinite(out["var"]).all()
    assert float(out["var"].min()) > 1e-5
    assert float(out["w_obs"].max()) < 0.995
    out["mu"].sum().backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
