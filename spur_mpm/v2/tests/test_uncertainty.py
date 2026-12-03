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
