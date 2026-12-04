"""Tests for Deep Ensemble decomposition, Split Conformal calibration, and ROI ΔF/F envelopes."""

from __future__ import annotations

import numpy as np

from spur_mpm.v2.uncertainty.calibration import (
    evaluate_uncertainty_calibration,
    fit_split_conformal,
    propagate_roi_dff_uncertainty,
    risk_coverage_curve,
)
from spur_mpm.v2.uncertainty.ensemble import aggregate_deep_ensemble


def test_deep_ensemble_law_of_total_variance():
    m1 = np.array([1.0, 2.0])
    m2 = np.array([3.0, 2.0])
    v1 = np.array([0.5, 0.2])
    v2 = np.array([0.5, 0.4])
    agg = aggregate_deep_ensemble([m1, m2], [v1, v2])
    assert np.allclose(agg["mean"], [2.0, 2.0])
    assert np.allclose(agg["var_epi"], [1.0, 0.0])
    assert np.allclose(agg["var_alea"], [0.5, 0.3])
    assert np.allclose(agg["var_total"], [1.5, 0.3])


def test_split_conformal_meets_gate3_coverage_and_risk_coverage():
    rng = np.random.default_rng(123)
    n = 10_000
    # True heteroscedastic std spans [0.02, 0.50]
    true_sigma = np.exp(rng.uniform(np.log(0.02), np.log(0.50), size=n))
    # Intentionally miscalibrated raw predicted variance (off by factor 4x!)
    raw_pred_var = (true_sigma ** 2) * 0.25
    target = rng.normal(0.0, true_sigma)
    pred_mean = np.zeros(n)

    # Split into independent calibration & test halves
    calib = fit_split_conformal(pred_mean[:5000], raw_pred_var[:5000], target[:5000], alpha=0.10)
    # Temperature tau should recover the ~4x under-estimation!
    assert 3.4 < calib.tau < 4.6

    eval_test = evaluate_uncertainty_calibration(
        pred_mean[5000:], raw_pred_var[5000:], target[5000:], calib=calib
    )
    # Gate 3 hard criteria: 90% PICP in [0.86, 0.94] and Spearman rho >= 0.65
    assert 0.86 <= eval_test["picp"] <= 0.94, f"PICP={eval_test['picp']}"
    assert eval_test["spearman_rho"] >= 0.65, f"rho={eval_test['spearman_rho']}"
    assert eval_test["risk_at_80"] < eval_test["risk_at_100"]
    assert eval_test["aurc"] < eval_test["risk_at_100"]


def test_roi_dff_uncertainty_propagation_respects_spatial_correlation():
    rng = np.random.default_rng(7)
    m, t, h, w = 3, 40, 16, 16
    base = np.full((m, t, h, w), 1.0, dtype=np.float32) + rng.normal(0, 0.02, size=(m, t, h, w)).astype(np.float32)
    alea = np.full((m, t, h, w), 0.04, dtype=np.float32)
    rois = np.zeros((2, h, w), dtype=bool)
    rois[0, 2:6, 2:6] = True
    rois[1, 10:14, 10:14] = True

    res_indep = propagate_roi_dff_uncertainty(base, alea, rois, spatial_corr_rho=0.0)
    res_corr = propagate_roi_dff_uncertainty(base, alea, rois, spatial_corr_rho=0.5)
    assert res_corr["dff_mean"].shape == (2, t)
    assert (res_corr["dff_lower"] <= res_corr["dff_mean"]).all()
    assert (res_corr["dff_upper"] >= res_corr["dff_mean"]).all()
    # Accounting for within-ROI spatial correlation strictly prevents 1/N variance collapse
    assert res_corr["dff_var_alea"].mean() > res_indep["dff_var_alea"].mean() * 4.0


def test_constant_uncertainty_risk_coverage_is_strictly_flat():
    # Errors decrease along array/Z order (as in deep 3P stacks where shallow has higher MSE).
    # Constant uncertainty MUST return flat random-order expectation, NOT Z-order truncation!
    errs = np.linspace(1.0, 0.05, 5000)
    const_unc = np.full(5000, 0.1, dtype=np.float64)
    rc = risk_coverage_curve(errs, const_unc)
    expected_mse = float(np.mean(errs ** 2))
    assert np.isclose(rc["risk_at_100"], expected_mse, rtol=1e-12)
    assert np.isclose(rc["risk_at_90"], expected_mse, rtol=1e-12)
    assert np.isclose(rc["risk_at_80"], expected_mse, rtol=1e-12)
    assert np.isclose(rc["aurc"], expected_mse, rtol=1e-12)


def test_stratified_fg_bg_and_patch_spearman_gate3():
    rng = np.random.default_rng(42)
    shape = (4, 64, 64)
    fg = np.zeros(shape, dtype=bool)
    fg[:, 16:48, 16:48] = True
    # Varying spatial uncertainty INSIDE foreground (independent of mean intensity!)
    true_sig = np.full(shape, 0.02, dtype=np.float64)
    true_sig[:, 16:32, 16:48] = 0.05
    true_sig[:, 32:48, 16:48] = 0.20
    mu = np.where(fg, 0.8, 0.05)  # constant intensity inside FG -> trivial baseline cannot rank FG!
    target = mu + rng.normal(0.0, true_sig)
    var = true_sig ** 2

    res = evaluate_uncertainty_calibration(mu, var, target, fg_mask=fg, fg_dilate_px=0, patch_size=8)
    assert 0.85 <= res["fg_picp"] <= 0.95
    assert 0.85 <= res["bg_picp"] <= 0.95
    assert res["patch_spearman_rho"] > 0.70
    assert res["fg_aurc"] < res["fg_risk_at_100"]
    assert res["fg_aurc"] < res["fg_trivial_aurc"]
    assert res["fg_aurc_vs_trivial_pct"] > 10.0


def test_near_constant_uncertainty_fp32_tile_jitter_is_flat_random():
    """FP32 tiled-window blending jitter (1.0 +/- 1e-7) must still be treated as constant."""
    rng = np.random.default_rng(77)
    shape = (8, 32, 32)
    fg = np.zeros(shape, dtype=bool)
    fg[:, 8:24, 8:24] = True
    mu = np.where(fg, 0.7, 0.05)
    target = mu + rng.normal(0.0, 0.1, size=shape)
    var = np.ones(shape, dtype=np.float64) + rng.uniform(-2e-7, 2e-7, size=shape)

    res = evaluate_uncertainty_calibration(mu, var, target, fg_mask=fg, fg_dilate_px=0, patch_size=8)
    assert res["spearman_rho"] == 0.0
    assert res["patch_spearman_rho"] == 0.0
    assert res["fg_spearman_rho"] == 0.0
    assert np.isclose(res["aurc"], res["risk_at_100"])
    assert np.isclose(res["fg_aurc"], res["fg_risk_at_100"])
    assert np.isclose(res["fg_aurc_vs_random_pct"], 0.0)
