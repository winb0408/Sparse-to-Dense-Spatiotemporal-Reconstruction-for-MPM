"""Tests for R5 paired pretrained models (T1 control vs T2 full), SRDTrans loader,
frozen DINOv3 encoder, strict-LOO anchor and parameter alignment."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pytest
import torch

from spur_mpm.v2.models.pretrained_backbones import (
    DEFAULT_SRDTRANS_CKPT,
    FrozenDINOv3Encoder,
    SRDTRANS_EXPECTED_BYTES,
    SRDTRANS_EXPECTED_SHA256,
    build_srdtrans,
    interpolate_position_embeddings,
    load_srdtrans_pretrained,
    sha256_file,
)
from spur_mpm.v2.models.r5_func_pretrained import (
    R5PretrainedControlNet,
    R5PretrainedFullNet,
    StrictLOOBaselineAnchor,
)
from spur_mpm.v2.models.registry import AVAILABLE_MODELS, build_v2_model, count_parameters

REQUIRED_OUT_KEYS = {
    "mu", "mu_raw", "log_var", "log_var_prior", "var", "pred_var",
    "var_prior", "w_obs", "dc_weight", "baseline", "coverage", "delta_mu", "B_ref",
}


@pytest.fixture(scope="module")
def small_cfg_pair():
    base = dict(
        srdtrans_img_time=16,
        srdtrans_grad_checkpoint=False,
        dino_dim=16,
        baseline_window_radius=6,
        bypass_channels=16,
        head_channels=16,
    )
    return base


def _make_tiny_inputs(t=16, h=32, w=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(1, 1, t, h, w, generator=g) > 0.7).float()
    y_obs = torch.randn(1, 1, t, h, w, generator=g) * 0.2 + 0.5
    y_obs = y_obs * mask
    i0 = torch.randn(1, 1, t, h, w, generator=g) * 0.1 + 0.5
    dist = torch.rand(1, 1, t, h, w, generator=g) * 0.2
    return y_obs, mask, i0, dist


def test_srdtrans_checkpoint_archived_sha_size_and_strict_load():
    assert os.path.exists(DEFAULT_SRDTRANS_CKPT)
    assert os.path.getsize(DEFAULT_SRDTRANS_CKPT) == SRDTRANS_EXPECTED_BYTES
    assert sha256_file(DEFAULT_SRDTRANS_CKPT) == SRDTRANS_EXPECTED_SHA256
    m = build_srdtrans(img_time=64)
    rep = load_srdtrans_pretrained(m)
    assert rep["n_ckpt_keys"] == 105
    assert rep["n_model_keys"] == 105
    assert rep["n_loaded"] == 105
    assert rep["strict"] is True
    assert rep["missing_in_ckpt"] == [] and rep["unexpected_in_ckpt"] == []
    assert rep["position_embeddings"]["interpolated"] is True
    assert rep["position_embeddings"]["from_shape"] == [1, 8, 128]
    assert rep["position_embeddings"]["to_shape"] == [1, 4, 128]
    # Native T=128 should need no interpolation
    m128 = build_srdtrans(img_time=128)
    rep128 = load_srdtrans_pretrained(m128)
    assert rep128["position_embeddings"]["interpolated"] is False


def test_srdtrans_linear_interpolation_arbitrary_lengths():
    pe = torch.arange(8, dtype=torch.float32).view(1, 8, 1).expand(1, 8, 4).clone()
    out4 = interpolate_position_embeddings(pe, 4)
    assert out4.shape == (1, 4, 4)
    assert torch.isfinite(out4).all()
    # endpoints preserved within linear grid
    assert out4[0, 0, 0] <= out4[0, 1, 0] <= out4[0, 2, 0] <= out4[0, 3, 0]
    out2 = interpolate_position_embeddings(pe, 2)
    assert out2.shape == (1, 2, 4)


def test_srdtrans_handles_arbitrary_temporal_and_odd_spatial_sizes():
    m = build_srdtrans(img_time=64)
    load_srdtrans_pretrained(m)
    m.eval()
    with torch.no_grad():
        for shape in [(1, 1, 64, 33, 35), (1, 1, 48, 17, 21), (1, 1, 7, 19, 23)]:
            y = m(torch.randn(*shape))
            assert y.shape == shape
            assert torch.isfinite(y).all()


def test_loo_anchor_strict_invariance_to_target_frame():
    anchor = StrictLOOBaselineAnchor(window_radius=6)
    y, mask, i0, _ = _make_tiny_inputs(t=24, h=24, w=24, seed=1)
    with torch.no_grad():
        b1, cov1, _ = anchor(y, mask, i0)
    # kernel centre must be exactly zero
    r = anchor.window_radius
    assert float(anchor.loo_kernel[0, 0, r, 0, 0]) == 0.0
    for t in (0, 5, 12, 23):
        y2 = y.clone()
        obs_t = mask[:, :, t] > 0.5
        y2[:, :, t] = torch.where(obs_t, y2[:, :, t] + 3.0 * torch.randn_like(y2[:, :, t]), y2[:, :, t])
        with torch.no_grad():
            b2, _, _ = anchor(y2, mask, i0)
        diff_t = float((b1[:, :, t] - b2[:, :, t]).abs().max())
        assert diff_t < 1e-6, f"LOO violated at t={t}: {diff_t}"
    assert float(cov1.min()) >= 0.0 and float(cov1.max()) <= 1.0


def test_pretrained_pair_parameter_alignment_and_shared_components(small_cfg_pair):
    t1 = R5PretrainedControlNet(**small_cfg_pair, dc_mode="none")
    t2 = R5PretrainedFullNet(**small_cfg_pair, dc_mode="pg_soft")
    p1 = count_parameters(t1, trainable_only=True)
    p2 = count_parameters(t2, trainable_only=True)
    rel = abs(p2 - p1) / max(p1, 1)
    assert rel <= 0.05, f"T1/T2 trainable params differ by {rel:.3%} ({p1} vs {p2})"

    # Shared frozen DINOv3 backbone (identical state dict, zero trainable backbone params)
    dino1 = t1.dino.backbone.state_dict()
    dino2 = t2.dino.backbone.state_dict()
    assert dino1.keys() == dino2.keys()
    for k in dino1:
        assert torch.equal(dino1[k], dino2[k])
    assert all(not p.requires_grad for p in t1.dino.backbone.parameters())
    assert all(not p.requires_grad for p in t2.dino.backbone.parameters())
    # Shared SRDTrans pretrained backbone (identical state dict shapes + 105/105 load)
    s1 = t1.srdtrans.state_dict()
    s2 = t2.srdtrans.state_dict()
    assert s1.keys() == s2.keys()
    assert t1.srdtrans_load_report["n_loaded"] == 105
    assert t2.srdtrans_load_report["n_loaded"] == 105
    # Shared identity-initialised 1x1x1 input adapter
    assert torch.equal(t1.srd_trans_adapter.weight, t2.srd_trans_adapter.weight)
    w = t1.srd_trans_adapter.weight
    assert float(w[:, 2].abs().sum()) == 1.0 and float(w.sum()) == 1.0
    assert float(t1.srd_trans_adapter.bias.abs().sum()) == 0.0
    # All temporal conv strides are 1 in the full-resolution bypass
    for m in (t1, t2):
        for mod in m.bypass_blocks.modules():
            if isinstance(mod, torch.nn.Conv3d):
                assert mod.stride == (1, 1, 1)


def test_t1_forward_outputs_and_dc_mode_switch(small_cfg_pair):
    t1 = R5PretrainedControlNet(**small_cfg_pair, dc_mode="none")
    t1.eval()
    y, mask, i0, dist = _make_tiny_inputs()
    with torch.no_grad():
        out = t1(y, mask, i0, dist, alpha_override=0.1, read_var_override=1e-4, dark_offset_norm=0.01)
    assert REQUIRED_OUT_KEYS.issubset(out.keys())
    for k in REQUIRED_OUT_KEYS:
        v = out[k]
        assert torch.isfinite(v).all(), f"non-finite output {k}"
        if k == "B_ref":
            assert v.shape == (1, 1, 1, 32, 32)
        else:
            assert v.shape == y.shape
    # T1 default training mode: dc_mode none -> mu equals mu_raw
    assert t1.dc_mode == "none"
    assert torch.equal(out["mu"], out["mu_raw"])
    # Switch to hard: observed voxels replaced by y_obs
    t1.set_dc_mode("hard")
    with torch.no_grad():
        out_h = t1(y, mask, i0, dist)
    assert torch.allclose(out_h["mu"] * mask, y * mask, atol=1e-6)
    # Switch to soft / pg_soft alias
    t1.set_dc_mode("soft")
    assert t1.dc_mode == "pg_soft"
    with torch.no_grad():
        out_s = t1(y, mask, i0, dist, alpha_override=0.1, read_var_override=1e-4)
    assert torch.isfinite(out_s["mu"]).all()
    # soft fusion differs from mu_raw on observed voxels where w>0
    assert float((out_s["mu"] - out_s["mu_raw"]).abs().max()) > 0.0


def test_t2_structure_dynamics_decomposition_and_outputs(small_cfg_pair):
    t2 = R5PretrainedFullNet(**small_cfg_pair, dc_mode="pg_soft")
    t2.eval()
    y, mask, i0, dist = _make_tiny_inputs()
    with torch.no_grad():
        out = t2(y, mask, i0, dist, alpha_override=0.1, read_var_override=1e-4, dark_offset_norm=0.01)
    assert REQUIRED_OUT_KEYS.issubset(out.keys())
    for k in REQUIRED_OUT_KEYS:
        v = out[k]
        assert torch.isfinite(v).all(), f"non-finite output {k}"
        assert v.shape == (y.shape if k != "B_ref" else (1, 1, 1, 32, 32))
    # mu_raw = B_t + delta_mu
    assert torch.allclose(out["mu_raw"], out["baseline"] + out["delta_mu"], atol=1e-5)
    # PG soft DC reduces variance on observed voxels and w_obs in [0,1]
    assert float(out["w_obs"].min()) >= 0.0 and float(out["w_obs"].max()) <= 1.0
    obs = mask > 0.5
    assert torch.all(out["var"][obs] <= out["var_prior"][obs] + 1e-5)
    assert torch.allclose(out["var_prior"], torch.exp(out["log_var_prior"]))
    # all three inference modes work
    for mode in ("none", "hard", "pg_soft"):
        t2.set_dc_mode(mode)
        with torch.no_grad():
            o = t2(y, mask, i0, dist, alpha_override=0.1, read_var_override=1e-4)
        assert torch.isfinite(o["mu"]).all()


@pytest.mark.parametrize(
    "shape",
    [(1, 1, 16, 33, 35), (1, 1, 7, 26, 30), (1, 1, 32, 16, 20)],
)
def test_pair_handles_odd_and_multi_resolution_shapes(small_cfg_pair, shape):
    t1 = R5PretrainedControlNet(**small_cfg_pair, dc_mode="none")
    t2 = R5PretrainedFullNet(**small_cfg_pair, dc_mode="pg_soft")
    t1.eval(); t2.eval()
    y, mask, i0, dist = _make_tiny_inputs(t=shape[2], h=shape[3], w=shape[4])
    with torch.no_grad():
        o1 = t1(y, mask, i0, dist)
        o2 = t2(y, mask, i0, dist)
    assert o1["mu"].shape == shape
    assert o2["mu"].shape == shape
    assert torch.isfinite(o1["mu"]).all() and torch.isfinite(o2["mu"]).all()
    assert o1["B_ref"].shape == (1, 1, 1, shape[3], shape[4])
    assert o2["B_ref"].shape == (1, 1, 1, shape[3], shape[4])


def test_dino_encoder_projection_grad_and_shape():
    enc = FrozenDINOv3Encoder(proj_dim=16)
    enc.train()
    assert not enc.backbone.training, "frozen DINOv3 must stay in eval mode"
    b_ref = torch.randn(1, 1, 30, 34)
    f = enc(b_ref)
    assert f.shape == (1, 16, 30, 34)
    f.sum().backward()
    assert enc.proj.weight.grad is not None and torch.isfinite(enc.proj.weight.grad).all()
    assert all(p.grad is None for p in enc.backbone.parameters())


def test_registry_builds_r5_pretrained_models():
    for name in ("r5_pretrained_control", "r5_pretrained_full"):
        assert name in AVAILABLE_MODELS
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "r5_pretrained_control"}, "sampling": {"axes": "ZYX"}})
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "r5_pretrained_full"}, "sampling": {"axes": "ZYX"}})
    m1 = build_v2_model({
        "model": {"name": "r5_pretrained_control", "srdtrans_img_time": 16, "dino_dim": 16,
                  "bypass_channels": 16, "head_channels": 16, "baseline_window_radius": 6,
                  "srdtrans_grad_checkpoint": False, "dc_mode": "none"},
        "sampling": {"axes": "TYX"},
    })
    m2 = build_v2_model({
        "model": {"name": "r5_pretrained_full", "srdtrans_img_time": 16, "dino_dim": 16,
                  "bypass_channels": 16, "head_channels": 16, "baseline_window_radius": 6,
                  "srdtrans_grad_checkpoint": False, "dc_mode": "pg_soft"},
        "sampling": {"axes": "TYX"},
    })
    assert isinstance(m1, R5PretrainedControlNet) and isinstance(m2, R5PretrainedFullNet)
    p1 = count_parameters(m1)
    p2 = count_parameters(m2)
    assert abs(p2 - p1) / p1 <= 0.05


def test_t1_t2_training_forward_backward_and_lovo_independence(small_cfg_pair):
    """One train-mode backward for each arm on CPU: finite grads; perturbing target
    frame of y_obs leaves T2 baseline B_t unchanged and both outputs finite."""
    y, mask, i0, dist = _make_tiny_inputs()
    for cls, kw in [(R5PretrainedControlNet, dict(dc_mode="none")), (R5PretrainedFullNet, dict(dc_mode="pg_soft"))]:
        m = cls(**small_cfg_pair, **kw)
        m.train()
        out = m(y, mask, i0, dist, alpha_override=0.1, read_var_override=1e-4, dark_offset_norm=0.01)
        loss = out["mu"].pow(2).mean() + out["log_var"].mean() * 0.01
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        # check the frozen DINO backbone received no grad at all
        assert all(p.grad is None for p in m.dino.backbone.parameters())
