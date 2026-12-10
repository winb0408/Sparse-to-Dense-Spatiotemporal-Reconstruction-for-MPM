"""Stage 0/1 guards for Neurofinder grouping, protocols, and reference CNR."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spur_mpm.v2.data.audit import parse_neurofinder_mouse_id
from spur_mpm.v2.scripts.launch_neurofinder_phase2 import build_wave1_jobs
from spur_mpm.v2.data.splits import DataLeakageError, verify_protocol_no_leakage
from spur_mpm.v2.metrics.cnr import (
    cnr_gt_err,
    cnr_spat_bg,
    cnr_spat_pool,
    cnr_temp,
    compute_vessel_cnr,
    precompute_vessel_annulus,
)
from spur_mpm.v2.uncertainty.calibration import (
    evaluate_coverage_grid,
    fit_mondrian_split_conformal,
    predict_mondrian_interval,
)


def test_neurofinder_mouse_parser_binds_same_mouse_fovs():
    assert parse_neurofinder_mouse_id({"animal": "Mouse", "id": "an229716_2013_12_01_fov_04002"}) == "an229716"
    assert parse_neurofinder_mouse_id({"animal": "Mouse", "id": "an229716_2013_12_01_fov_05002"}) == "an229716"
    assert parse_neurofinder_mouse_id({"animal": "Mouse", "id": "an229717_2013_12_02_fov_05002"}) == "an229717"
    assert parse_neurofinder_mouse_id({"animal": "Mouse", "id": "20141213_L83_007"}) == "20141213_L83"


def test_protocol_checker_rejects_group_leakage():
    records = [
        {"sample_id": "a", "group_id": "mouse_a"},
        {"sample_id": "b", "group_id": "mouse_a"},
        {"sample_id": "c", "group_id": "mouse_b"},
    ]
    with pytest.raises(DataLeakageError, match="GROUP LEAKAGE"):
        verify_protocol_no_leakage({"train": ["a"], "test": ["b"]}, records)


def test_cnr_metrics_are_finite_and_reference_error_penalizes_smoothing():
    rng = np.random.default_rng(0)
    frame = rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)
    roi = np.zeros((64, 64), dtype=bool)
    roi[28:36, 28:36] = True
    frame[roi] += 2.0
    masks = roi[None]
    assert cnr_spat_bg(frame, roi, masks) > 5.0
    assert cnr_spat_pool(frame, roi, masks) > 5.0
    clean = np.zeros(64, dtype=np.float32)
    clean[20:30] = 1.0
    pred = clean.copy()
    pred[20:30] *= 0.5
    assert cnr_temp(clean) > 0.0
    assert np.isfinite(cnr_gt_err(pred, clean)) and cnr_gt_err(pred, clean) > 0.0


def test_wave1_job_matrix_has_16_neural_runs_and_no_gpu2():
    jobs = build_wave1_jobs()
    assert len(jobs) == 16
    assert all("gpu" not in job.run_name.lower() for job in jobs)
    assert {job.arm for job in jobs} >= {"ad_recon_func_psis_ky4", "lp6x_ad_recon_pg_dc"}


def test_mondrian_conformal_and_coverage_grid():
    mu = np.r_[np.zeros(30), np.ones(30)]
    var = np.full_like(mu, 0.04)
    target = mu + np.linspace(-0.05, 0.05, mu.size)
    cal = fit_mondrian_split_conformal(mu, var, target, alpha=0.1)
    lo, hi, hw = predict_mondrian_interval(mu, var, cal)
    assert lo.shape == hi.shape == hw.shape == mu.shape
    assert np.all(hi >= lo)
    grid = evaluate_coverage_grid(mu, var, target)
    assert [r["target_coverage"] for r in grid["grid"]] == [1.0, 0.95, 0.9, 0.85, 0.8]
    assert "trivial_risk_at_90" in grid


def test_precomputed_vessel_annulus_matches_direct_cnr():
    rng = np.random.default_rng(11)
    frame = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:44, 28:34] = True
    frame[mask] += 1.5
    direct = compute_vessel_cnr(frame, mask, inner_px=2.0, outer_px=8.0)
    ring = precompute_vessel_annulus(mask, inner_px=2.0, outer_px=8.0, all_vessel_mask=mask)
    cached = compute_vessel_cnr(frame, mask, ring_mask=ring)
    assert np.isclose(direct["cnr_vessel_bg"], cached["cnr_vessel_bg"], rtol=1e-12, atol=1e-12)
    assert np.isclose(direct["cnr_vessel_pool"], cached["cnr_vessel_pool"], rtol=1e-12, atol=1e-12)
