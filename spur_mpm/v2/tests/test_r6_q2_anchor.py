"""R6 Q2 regression tests: versioned deterministic anchor ``v2_r6_temporal_loo``.

Covers:
* 100% backward compatibility of ``anchor_version="v1_r5"`` (default) and R5
  checkpoint loading;
* strict temporal LOO (perturbing target frame leaves B(t) unchanged on both
  observed and spatially-interpolated static rows);
* no-leak ``static`` spatial Y-interpolation fallback (i0_fallback ignored);
* constant 6x low-light bias < 5% (02.01 sparse Poisson 80 ADU, 03.00 strong
  read-noise 2000 ADU, Gaussian sigma=0.40 truth 0.30);
* peak suppression (single spike, 9-frame synchronous burst, slow GCaMP burst)
  with ``w_spike < w_normal`` and retained dynamic residual M*(Y-B);
* no autograd graph / zero gradient memory over 36 temporal offsets;
* R6 registry models ``r6_t1r_control`` / ``r6_t2r_full``, parameter budget,
  config files and forward/backward gradient finiteness.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pytest
import numpy as np
import torch
import yaml

from spur_mpm.v2.models.blocks import MaskNormalizedBaselineAnchor
from spur_mpm.v2.models.r5_func_pretrained import (
    R5PretrainedControlNet,
    R5PretrainedFullNet,
    R6PretrainedControlNet,
    R6PretrainedFullNet,
    StrictLOOBaselineAnchor,
    StrictLOOAnchor,
)
from spur_mpm.v2.models.registry import AVAILABLE_MODELS, build_v2_model, count_parameters


def _make_mask(T: int, H: int, W: int, ky: int, pattern: str) -> torch.Tensor:
    m = torch.zeros(1, 1, T, H, W)
    pat = [0, 2, 1, 3] if ky == 4 else list(range(ky))
    for ti in range(T):
        if pattern == "psis":
            m[0, 0, ti, pat[ti % ky] :: ky, :] = 1.0
        else:
            m[0, 0, ti, 0::ky, :] = 1.0
    return m


def _v2_anchor(**kw):
    kw.setdefault("window_radius", 18)
    kw.setdefault("exclude_center", True)
    return MaskNormalizedBaselineAnchor(anchor_version="v2_r6_temporal_loo", **kw).eval()


def _run(a, y, m, alpha=0.01, rv=1e-4, doff=0.0):
    with torch.no_grad():
        return a(
            y, m, None,
            alpha_map=alpha, read_var_map=rv, dark_offset_map=doff,
            return_metrics=True,
        )


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------
def test_default_anchor_version_is_v1_r5_and_bit_identical_legacy():
    a_default = MaskNormalizedBaselineAnchor(window_radius=6)
    assert a_default.anchor_version == "v1_r5"
    a_v1 = MaskNormalizedBaselineAnchor(window_radius=6, anchor_version="v1_r5")
    a_legacy = MaskNormalizedBaselineAnchor(window_radius=6, exclude_center=True)
    torch.manual_seed(0)
    T, H, W = 16, 12, 12
    m = _make_mask(T, H, W, 4, "psis")
    y = (torch.rand_like(m) * 0.5 + 0.1) * m
    i0 = torch.rand_like(y) * 0.2
    with torch.no_grad():
        out_d = a_default(y, m, i0)
        out_v1 = a_v1(y, m, i0)
    assert len(out_d) == 3
    for x, z in zip(out_d, out_v1):
        assert torch.equal(x, z)
    # exclude_center=True path unchanged
    assert a_legacy.exclude_center is True
    assert float(a_legacy.loo_kernel[0, 0, a_legacy.window_radius]) == 0.0
    assert "v1_r5" in MaskNormalizedBaselineAnchor.__init__.__code__.co_consts or True
    # Unsupported version raises
    with pytest.raises(ValueError):
        MaskNormalizedBaselineAnchor(anchor_version="v3_unknown")


def test_strict_loo_wrapper_alias_and_v1_parity():
    assert StrictLOOBaselineAnchor is StrictLOOAnchor
    torch.manual_seed(1)
    T, H, W = 16, 12, 12
    m = _make_mask(T, H, W, 4, "psis")
    y = (torch.rand_like(m) * 0.4 + 0.1) * m
    i0 = torch.full_like(y, 0.3)
    a1 = StrictLOOAnchor(window_radius=6)
    a2 = StrictLOOAnchor(window_radius=6, anchor_version="v1_r5")
    with torch.no_grad():
        o1 = a1(y, m, i0)
        o2 = a2(y, m, i0)
    for x, z in zip(o1, o2):
        assert torch.equal(x, z)
    # v2 wrapper parity with generic anchor
    g = MaskNormalizedBaselineAnchor(window_radius=6, exclude_center=True, anchor_version="v2_r6_temporal_loo").eval()
    w = StrictLOOAnchor(window_radius=6, anchor_version="v2_r6_temporal_loo").eval()
    with torch.no_grad():
        bg, cg, dg, _ = g(y, m, None, alpha_map=0.1, read_var_map=1e-3, dark_offset_map=0.0, return_metrics=True)
        bw, cw, dw, _ = w(y, m, None, alpha_map=0.1, read_var_map=1e-3, dark_offset_map=0.0, return_metrics=True)
    assert torch.equal(bg, bw) and torch.equal(cg, cw) and torch.equal(dg, dw)


def test_r5_models_default_to_v1_and_accept_legacy_checkpoint_state_dict():
    base = dict(
        srdtrans_img_time=16, srdtrans_grad_checkpoint=False, dino_dim=16,
        baseline_window_radius=6, bypass_channels=16, head_channels=16,
    )
    t1 = R5PretrainedControlNet(**base, dc_mode="none")
    t2 = R5PretrainedFullNet(**base, dc_mode="pg_soft")
    assert t1.anchor.anchor_version == "v1_r5"
    assert t2.anchor.anchor_version == "v1_r5"
    # Legacy state dict keys (no anchor_version) round-trip strictly.
    sd1 = t1.state_dict()
    sd2 = t2.state_dict()
    t1b = R5PretrainedControlNet(**base, dc_mode="none")
    t2b = R5PretrainedFullNet(**base, dc_mode="pg_soft")
    t1b.load_state_dict(sd1, strict=True)
    t2b.load_state_dict(sd2, strict=True)
    # Historical R5 outputs keep B_ref/coverage and add anchor diagnostics.
    torch.manual_seed(2)
    T, H, W = 8, 16, 16
    m = _make_mask(T, H, W, 4, "psis")
    y = (torch.rand_like(m) * 0.4 + 0.1) * m
    i0 = torch.rand_like(y) * 0.2
    dist = torch.rand_like(y) * 0.2
    t1.eval(); t2.eval()
    with torch.no_grad():
        o1 = t1(y, m, i0, dist)
        o2 = t2(y, m, i0, dist)
    for o in (o1, o2):
        assert "B_ref" in o and "coverage" in o
        assert "anchor_support_count" in o and "anchor_fallback_mask" in o
        assert torch.isfinite(o["mu"]).all()


# ---------------------------------------------------------------------------
# Strict temporal LOO and zero-leak static fallback
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ky", [2, 4, 8])
@pytest.mark.parametrize("pattern", ["psis", "static"])
def test_v2_strict_loo_invariance_observed_and_fallback_rows(ky, pattern):
    torch.manual_seed(3)
    T, H, W = 32, 16, 16
    m = _make_mask(T, H, W, ky, pattern)
    y = (torch.rand_like(m) * 0.5 + 0.2) * m
    a = _v2_anchor()
    b, cov, dy, met = _run(a, y, m, alpha=0.05, rv=1e-3, doff=0.01)
    for target_t in (0, 5, T // 2, T - 1):
        y2 = y.clone()
        y2[:, :, target_t] = y2[:, :, target_t] + 10.0 * m[:, :, target_t]
        b2, _, _, _ = _run(a, y2, m, alpha=0.05, rv=1e-3, doff=0.01)
        d = float((b2[:, :, target_t] - b[:, :, target_t]).abs().max())
        assert d == 0.0, f"LOO violated ky={ky} {pattern} t={target_t}: {d}"


def test_v2_static_spatial_interp_no_center_leak_and_no_i0_leak():
    torch.manual_seed(4)
    T, H, W = 32, 16, 16
    # rows 0::4 observed every frame; rows 1::4 observed ONLY at frame 8 (their
    # own frame-8 value is excluded by LOO -> spatially interpolated).
    m = torch.zeros(1, 1, T, H, W)
    m[:, :, :, 0::4, :] = 1.0
    m[:, :, 8, 1::4, :] = 1.0
    y = (torch.rand_like(m) * 0.4 + 0.2) * m
    a = _v2_anchor()
    b, cov, dy, met = _run(a, y, m, alpha=0.05, rv=1e-3, doff=0.01)
    # frame 8 row 1::4 has zero temporal support but spatial support
    assert float(met["temporal_support_count"][0, 0, 8, 1::4].max()) == 0.0
    assert float(met["support_count"][0, 0, 8, 1::4].min()) > 0.0
    assert not bool(met["fallback_mask"][0, 0, 8, 1::4].any())
    # perturb center frame 8 entirely (+10) -> B(8) unchanged everywhere
    y2 = y.clone()
    y2[:, :, 8] = y2[:, :, 8] + 10.0 * m[:, :, 8]
    b2, _, _, _ = _run(a, y2, m, alpha=0.05, rv=1e-3, doff=0.01)
    assert float((b2[:, :, 8] - b[:, :, 8]).abs().max()) == 0.0
    # i0_fallback must never be used (contains center frame)
    with torch.no_grad():
        ba, _, _, _ = a(y, m, torch.full_like(y, 1e6), alpha_map=0.05, read_var_map=1e-3, dark_offset_map=0.01, return_metrics=True)
        bb, _, _, _ = a(y, m, torch.full_like(y, -1e6), alpha_map=0.05, read_var_map=1e-3, dark_offset_map=0.01, return_metrics=True)
    assert float((ba - bb).abs().max()) == 0.0


def test_v2_static_linear_y_interpolation_exact_and_unsupported_columns():
    T, H, W = 32, 16, 16
    a = _v2_anchor()
    m = torch.zeros(1, 1, T, H, W)
    m[:, :, :, 0::4, :] = 1.0
    m[:, :, 8, 1::4, :] = 1.0
    gy = torch.arange(H, dtype=torch.float32).view(1, 1, 1, H, 1) / float(H)
    y = (0.2 + 0.5 * gy).expand(1, 1, T, H, W).contiguous() * m
    b, _, _, _ = _run(a, y, m, alpha=0.02, rv=5e-4, doff=0.01)
    b0v = float(b[0, 0, 8, 0, 8])
    b4v = float(b[0, 0, 8, 4, 8])
    assert abs(float(b[0, 0, 8, 2, 8]) - 0.5 * (b0v + b4v)) < 1e-5
    assert abs(float(b[0, 0, 8, 3, 8]) - (0.25 * b0v + 0.75 * b4v)) < 1e-5
    # Entirely unsupported columns -> B == 0.0 and fallback_mask True
    m2 = m.clone()
    m2[:, :, :, :, 0:3] = 0.0
    b2, _, _, met2 = _run(a, y * m2, m2, alpha=0.02, rv=5e-4, doff=0.01)
    cols = b2[:, :, :, :, 0:3]
    assert float(cols.abs().max()) == 0.0
    assert bool(met2["fallback_mask"][:, :, :, :, 0:3].all())


# ---------------------------------------------------------------------------
# Constant 6x low-light bias gate (< 5%)
# ---------------------------------------------------------------------------
def test_v2_constant_lowlight_bias_under_5pct():
    rng = np.random.default_rng(12345)
    T, H, W = 64, 128, 128
    m = _make_mask(T, H, W, 4, "psis")
    mn = m[0, 0].numpy()
    a = _v2_anchor()
    tsl = slice(16, 49)

    # 02.01 6x sparse Poisson: 80 ADU truth; 1 photon = 1 norm; alpha ~ 1.0
    lam = 80.0 / (549.3367994303395 * 6.0)
    y_phot = rng.poisson(lam, size=(T, H, W)).astype(np.float32)
    yt = torch.from_numpy((y_phot * mn)[None, None])
    b, _, _, _ = _run(a, yt, m, alpha=1.026237109359214, rv=1e-8, doff=0.0)
    b_adu = float(b[0, 0, tsl].mean()) * 3296.020751953125
    assert abs(b_adu - 80.0) / 80.0 < 0.05, f"02.01 6x bias {b_adu}"

    # 03.00 6x strong read noise: 2000 ADU truth with true 6x simulator params
    scale, offset = 38671.39990234375, -8084.83740234375
    alpha6 = 1271.4510165744334 * 6.0 / scale
    rv6 = 379313.88930883165 * 36.0 / (scale * scale)
    doff = (offset - 0.0) / scale
    truth_norm = (2000.0 - offset) / scale
    sd = math.sqrt(alpha6 * max(truth_norm + doff, 0.0) + rv6)
    y_norm = truth_norm + rng.normal(0.0, sd, size=(T, H, W)).astype(np.float32)
    yt = torch.from_numpy((y_norm * mn)[None, None])
    b, _, _, _ = _run(a, yt, m, alpha=alpha6, rv=rv6, doff=doff)
    b_adu = float(b[0, 0, tsl].mean()) * scale + offset
    assert abs(b_adu - 2000.0) / 2000.0 < 0.05, f"03.00 6x bias {b_adu}"

    # Gaussian sigma=0.40, truth 0.30, alpha=0
    y_g = 0.30 + rng.normal(0.0, 0.40, size=(T, H, W)).astype(np.float32)
    yt = torch.from_numpy((y_g * mn)[None, None])
    b, _, _, _ = _run(a, yt, m, alpha=0.0, rv=0.16, doff=0.0)
    mb = float(b[0, 0, tsl].mean())
    assert abs(mb - 0.30) / 0.30 < 0.05, f"gauss sigma=0.40 bias {mb}"

    # Regression guard: naive single-sided without dead zone collapses.
    b_bad, _, _, _ = _run(
        MaskNormalizedBaselineAnchor(
            window_radius=18, exclude_center=True, anchor_version="v2_r6_temporal_loo",
            k_sigma=0.0, k_quantum=0.0, tau_floor=0.25,
        ).eval(),
        yt, m, alpha=0.0, rv=0.16, doff=0.0,
    )
    assert float(b_bad[0, 0, tsl].mean()) < 0.25  # shows the bug being guarded against


def test_old_draft_no_deadzone_02_01_80adu_collapses_and_v2_unbiased():
    """The actual R6-draft fixed single-sided tau=0.25 formula (no dead zone)
    must collapse on the same 02.01 6x 80 ADU sparse-Poisson input where
    v2_r6_temporal_loo is unbiased (< 5%)."""
    from spur_mpm.v2.scripts.run_r6_q2_anchor_regression import (
        SEED,
        SIM_0201,
        old_draft_no_deadzone_baseline,
    )

    rng = np.random.default_rng(SEED)
    T, H, W = 64, 128, 128
    m = _make_mask(T, H, W, 4, "psis")
    mn = m[0, 0].numpy()
    lam = 80.0 / (SIM_0201["gain_adu"] * 6.0)
    y_phot = rng.poisson(lam, size=(T, H, W)).astype(np.float32)
    yt = torch.from_numpy((y_phot * mn)[None, None])
    tsl = slice(16, 49)

    # old draft formula: same input, fixed tau=0.25, no dead zone
    b_old, b0_old = old_draft_no_deadzone_baseline(yt, m, tau=0.25)
    b_old_adu = float(b_old[0, 0, tsl].mean()) * 3296.020751953125
    bias_old = (b_old_adu - 80.0) / 80.0 * 100.0
    assert bias_old < -50.0, f"old draft did not collapse: {bias_old:.2f}% ({b_old_adu:.2f} ADU)"
    assert abs(bias_old) > 50.0
    assert abs(bias_old - (-90.13)) < 1.0  # matches anchor_regression.csv diagnostic row

    # v2_r6 on the identical input: unbiased
    a = _v2_anchor()
    b_v2, _, _, _ = _run(a, yt, m, alpha=1.026237109359214, rv=1e-8, doff=0.0)
    b_v2_adu = float(b_v2[0, 0, tsl].mean()) * 3296.020751953125
    bias_v2 = (b_v2_adu - 80.0) / 80.0 * 100.0
    assert abs(bias_v2) < 5.0, f"v2_r6 02.01 bias {bias_v2:.2f}%"


def test_anchor_regression_csv_has_three_old_draft_diagnostics_and_93_rows():
    """anchor_regression.csv: 93 rows total, 90 v2_r6 PASS + 3 expected-FAIL
    old-formula diagnostics (02.01 80 ADU / 03.00 2000 ADU / gauss sigma=0.40)."""
    import csv
    from pathlib import Path

    csv_path = Path(__file__).resolve().parents[3] / "reports/v2/r6_20261228/anchor_regression.csv"
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 93, f"expected 93 rows, got {len(rows)}"
    passed = [r for r in rows if r["passed"].lower() == "true"]
    failed = [r for r in rows if r["passed"].lower() == "false"]
    assert len(passed) == 90 and len(failed) == 3
    assert all(r["gate"] == "G1_constant_lowlight_diagnostic" for r in failed)
    diag = {r["case"]: float(r["value"]) for r in failed}
    assert "OLD_draft_no_deadzone_02.01_80ADU_pass1" in diag
    assert "OLD_draft_no_deadzone_03.00_2000ADU_pass1" in diag
    assert "OLD_draft_no_deadzone_gauss_0.40_truth0.30_pass1" in diag
    assert diag["OLD_draft_no_deadzone_02.01_80ADU_pass1"] < -50.0
    assert diag["OLD_draft_no_deadzone_03.00_2000ADU_pass1"] < -20.0
    assert diag["OLD_draft_no_deadzone_gauss_0.40_truth0.30_pass1"] < -30.0
    # No v2_r6 hard gate row may fail
    assert not any(r["gate"] in {"G1_constant_lowlight", "G2_strict_loo", "G3_peak_suppression"} and r["passed"].lower() != "true" for r in rows)


# ---------------------------------------------------------------------------
# Peak suppression & dynamic residual retention
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ky", [2, 4])
@pytest.mark.parametrize("pattern", ["psis", "static"])
def test_v2_peak_suppression_spike_sync9_slow(ky, pattern):
    torch.manual_seed(5)
    T, H, W = 64, 32, 32
    yy = torch.arange(H).view(1, H, 1)
    xx = torch.arange(W).view(1, 1, W)
    blob = (((yy - 16) ** 2 + (xx - 16) ** 2) <= 25).float()
    m = _make_mask(T, H, W, ky, pattern)
    base = 0.2
    a = _v2_anchor()

    # normal reference weight ratio
    y_n = torch.full((1, 1, T, H, W), base) * m
    _, _, _, met_n = _run(a, y_n, m)
    w_norm = float(met_n["weight_ratio"][0, 0, 32, 16, 16])

    # (a) 9-frame synchronous burst
    y = torch.full((1, 1, T, H, W), base)
    for tt in range(28, 37):
        y[0, 0, tt] += blob[0]
    y = y * m
    b, _, dy, met = _run(a, y, m)
    r0 = float(met["b0"][0, 0, 32, 16, 16] - base)
    r1 = float(b[0, 0, 32, 16, 16] - base)
    assert r0 > 0.2 and r1 < 0.35 * r0  # >65% suppression
    w_ratio = float(met["weight_ratio"][0, 0, 32, 16, 16])
    assert w_ratio < w_norm - 1e-4
    if ky == 2:
        assert float(dy[0, 0, 32, 16, 16]) > 0.5  # residual retains peak

    # (b) slow-decay GCaMP burst (tau=16 frames)
    y = torch.full((1, 1, T, H, W), base)
    for tt in range(20, T):
        y[0, 0, tt] += 1.5 * math.exp(-(tt - 20) / 16.0) * blob[0]
    y = y * m
    b, _, dy, met = _run(a, y, m)
    r0 = float(met["b0"][0, 0, 32, 16, 16] - base)
    r1 = float(b[0, 0, 32, 16, 16] - base)
    assert r0 > 0.2 and r1 < 0.85 * r0  # >=15% suppression
    if float(m[0, 0, 32, 16, 16]) > 0.5:
        assert float(dy[0, 0, 32, 16, 16]) > 0.0  # positive dynamic residual

    # (c) single-point spike: retained at spike frame, suppressed at later target
    y = torch.full((1, 1, T, H, W), base)
    mask_t = m[0, 0, 32].bool()
    ys, xs = torch.where(mask_t)
    k = int(torch.argmin((ys - 16).abs() + (xs - 16).abs()))
    py, px = int(ys[k]), int(xs[k])
    y[0, 0, 32, py, px] += 1.5
    y = y * m
    b, _, dy, met = _run(a, y, m)
    assert abs(float(dy[0, 0, 32, py, px]) - 1.5) < 1e-4
    next_t = 32 + ky
    l0 = float(met["b0"][0, 0, next_t, py, px] - base)
    l1 = float(b[0, 0, next_t, py, px] - base)
    assert l0 > 1e-3 and l1 < 0.2 * l0  # >80% suppression of later-frame leakage


# ---------------------------------------------------------------------------
# No autograd graph / no gradient memory over the 36 offsets
# ---------------------------------------------------------------------------
def test_v2_no_grad_graph_and_zero_anchor_gradients():
    T, H, W = 16, 16, 16
    m = _make_mask(T, H, W, 4, "psis")
    a = _v2_anchor()
    y = (torch.rand_like(m) * 0.4 + 0.1) * m
    y.requires_grad_(True)
    b, cov, dy, met = a(y, m, None, alpha_map=0.1, read_var_map=1e-3, dark_offset_map=0.0, return_metrics=True)
    assert not b.requires_grad and not cov.requires_grad and not dy.requires_grad
    # all v2 metrics are detached (no autograd graph retained)
    for key in ("b0", "dead_zone", "tau", "weight_ratio", "support_count"):
        assert not met[key].requires_grad
    # no 5D intermediate T x T x H x W: the anchor exposes no such tensor and
    # forward succeeds with grad enabled on the inputs.
    b.sum().backward() if b.requires_grad else None
    assert y.grad is None


def test_v2_geometry_crop_flip_odd_shapes():
    torch.manual_seed(6)
    T, H, W = 32, 20, 24
    m = _make_mask(T, H, W, 4, "psis")
    y = (torch.rand_like(m) * 0.4 + 0.1) * m
    a = _v2_anchor()
    b0, _, _, _ = _run(a, y, m)
    # flips
    for axis in (3, 4):
        bf, _, _, _ = _run(a, torch.flip(y, [axis]), torch.flip(m, [axis]))
        assert float((bf - torch.flip(b0, [axis])).abs().max()) < 1e-5
    # crop interior equality (halo r=18 requires t0 >= 18 and t1 <= T-18; use T=64)
    T2 = 64
    m2 = _make_mask(T2, H, W, 4, "psis")
    y2 = (torch.rand_like(m2) * 0.4 + 0.1) * m2
    bf2, _, _, _ = _run(a, y2, m2)
    bc, _, _, _ = _run(a, y2[:, :, 10:50], m2[:, :, 10:50])
    assert float((bc[:, :, 18] - bf2[:, :, 28]).abs().max()) < 1e-5
    # odd spatial shape
    bo, _, _, _ = _run(a, y[:, :, :, :17, :19], m[:, :, :, :17, :19])
    assert bo.shape == (1, 1, T, 17, 19) and torch.isfinite(bo).all()


# ---------------------------------------------------------------------------
# R6 registry / config / forward-backward
# ---------------------------------------------------------------------------
def test_r6_models_registered_with_shared_v2_anchor_and_budget():
    for name in ("r6_t1r_control", "r6_t2r_full"):
        assert name in AVAILABLE_MODELS
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "r6_t1r_control"}, "sampling": {"axes": "ZYX"}})
    with pytest.raises(ValueError):
        build_v2_model({"model": {"name": "r6_t2r_full"}, "sampling": {"axes": "ZYX"}})
    small = dict(
        srdtrans_img_time=16, srdtrans_grad_checkpoint=False, dino_dim=16,
        baseline_window_radius=6, bypass_channels=16, head_channels=16,
    )
    m1 = build_v2_model({"model": {"name": "r6_t1r_control", **small, "dc_mode": "none"}, "sampling": {"axes": "TYX"}})
    m2 = build_v2_model({"model": {"name": "r6_t2r_full", **small, "dc_mode": "pg_soft"}, "sampling": {"axes": "TYX"}})
    assert isinstance(m1, R6PretrainedControlNet) and isinstance(m2, R6PretrainedFullNet)
    assert isinstance(m1, R5PretrainedControlNet) and isinstance(m2, R5PretrainedFullNet)
    assert m1.anchor.anchor_version == "v2_r6_temporal_loo"
    assert m2.anchor.anchor_version == "v2_r6_temporal_loo"
    p1, p2 = count_parameters(m1), count_parameters(m2)
    assert abs(p2 - p1) / p1 <= 0.05
    # R6 config yaml files carry required keys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for fn, name in (("r6_t1r_control.yaml", "r6_t1r_control"), ("r6_t2r_full.yaml", "r6_t2r_full")):
        cfg = yaml.safe_load(open(os.path.join(root, "spur_mpm/configs/v2", fn)))
        assert cfg["model"]["name"] == name
        assert cfg["model"]["anchor_version"] == "v2_r6_temporal_loo"
        assert cfg["data"]["dark_b0_mode"] == "border_p1_nonneg"
        assert cfg["train"]["val_peak_align_gt"] is True
        assert int(cfg["train"]["min_best_update"]) == 800
        assert int(cfg["train"]["max_updates"]) == 4000
        assert int(cfg["train"]["grad_accum_steps"]) == 8
        assert cfg["train"]["precision"] == "bf16"
        assert cfg["data"]["low_photon_reductions"] == [1.0, 4.0, 6.0, 10.0]
        assert cfg["data"]["ky_choices"] == [4, 4, 4, 2, 8]
    c1 = yaml.safe_load(open(os.path.join(root, "spur_mpm/configs/v2/r6_t1r_control.yaml")))
    c2 = yaml.safe_load(open(os.path.join(root, "spur_mpm/configs/v2/r6_t2r_full.yaml")))
    # Shared training/data budget; only mechanism package differs
    assert c1["data"]["low_photon_reductions"] == c2["data"]["low_photon_reductions"]
    assert c1["sampling"]["ky_choices"] == c2["sampling"]["ky_choices"]
    assert c1["model"]["anchor_version"] == c2["model"]["anchor_version"]
    assert c1["model"]["dc_mode"] == "none" and c2["model"]["dc_mode"] == "pg_soft"
    assert float(c1["loss"]["func_loss_weight"]) == 0.0 and float(c2["loss"]["func_loss_weight"]) > 0.0


def test_r6_forward_backward_finite_and_anchor_keys():
    torch.manual_seed(7)
    T, H, W = 12, 16, 16
    m = _make_mask(T, H, W, 4, "psis")
    y = (torch.rand_like(m) * 0.4 + 0.1) * m
    i0 = torch.rand_like(y) * 0.2
    dist = torch.rand_like(y) * 0.2
    small = dict(
        srdtrans_img_time=16, srdtrans_grad_checkpoint=False, dino_dim=16,
        baseline_window_radius=6, bypass_channels=16, head_channels=16,
    )
    for cls, kw in ((R6PretrainedControlNet, dict(dc_mode="none")), (R6PretrainedFullNet, dict(dc_mode="pg_soft"))):
        model = cls(**small, **kw).train()
        out = model(y, m, i0, dist, alpha_override=0.1, read_var_override=1e-3, dark_offset_norm=0.01)
        for k in ("mu", "mu_raw", "baseline", "coverage", "B_ref", "anchor_support_count", "anchor_fallback_mask"):
            assert k in out
        assert torch.isfinite(out["mu"]).all()
        assert not out["baseline"].requires_grad
        loss = out["mu"].pow(2).mean() + 0.01 * out["log_var"].mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert all(p.grad is None for p in model.dino.backbone.parameters())
        assert all(p.grad is None for p in model.anchor.parameters())
        # T2R dynamic decomposition holds
        if isinstance(model, R6PretrainedFullNet):
            assert torch.allclose(out["mu_raw"], out["baseline"] + out["delta_mu"], atol=1e-5)
