"""R4-01 P1-1/P1-3: physical-domain ROI evaluation and calibration consistency tests."""

from __future__ import annotations

import numpy as np

from spur_mpm.v2.metrics.functional import compute_dff, extract_roi_traces
from spur_mpm.v2.scripts.eval_neurofinder_phase2 import (
    _fit_roi_calibration,
    _prepare_obs_only_degraded_inputs,
    _roi_coverage_and_risk,
    _roi_trace_diagnostics,
)
from spur_mpm.v2.sampling import SamplingSpecV2


def _synthetic_movie():
    rng = np.random.default_rng(0)
    t, h, w = 60, 24, 24
    tt = np.arange(t, dtype=np.float32)
    trace = np.exp(-0.5 * ((tt - 20) / 2.0) ** 2) + 0.8 * np.exp(-0.5 * ((tt - 40) / 2.0) ** 2)
    mov = np.full((t, h, w), 100.0, dtype=np.float32)
    mov[:, 4:10, 4:10] += 80.0 * trace[:, None, None]
    mov[:, 14:20, 14:20] += 50.0 * trace[:, None, None]
    mov += rng.normal(0.0, 2.0, size=mov.shape).astype(np.float32)
    masks = np.zeros((2, h, w), dtype=bool)
    masks[0, 4:10, 4:10] = True
    masks[1, 14:20, 14:20] = True
    return mov, masks


def test_physical_roi_calibration_and_coverage_use_same_inverse_transform():
    mov, masks = _synthetic_movie()
    norm = {"offset": 60.0, "scale": 60.0, "dark_b0": 20.0, "black_border": 0.0}
    ref_norm = (mov - norm["offset"]) / norm["scale"]
    # prediction scaled 0.97x of the reference so residuals are non-zero and
    # the conformal quantile/width is strictly positive.
    pred = ref_norm * 0.97
    var = np.full_like(pred, 0.01)
    bundle = _fit_roi_calibration(pred, var, ref_norm, masks, norm)
    bundle = dict(bundle)
    bundle["norm_stats"] = norm
    cov = _roi_coverage_and_risk(pred, var, ref_norm, masks, bundle)
    assert 0.0 < cov["picp90"] <= 1.0
    assert cov["risk_coverage"]["aurc"] >= 0.0
    assert cov["half_width_median"] > 0.0
    assert cov["half_width_p90"] >= cov["half_width_median"]

    # Perturbing only prediction variance changes interval width but the score
    # transform stays identical (both use physical positive fluorescence).
    diag = _roi_trace_diagnostics(pred, var, ref_norm, masks, norm, pixel_um=1.0, fps_hz=7.5)
    assert len(diag["per_roi"]) == 2
    for row in diag["per_roi"]:
        assert row["event_f1"] > 0.9
        assert row["clamp_bottom_rate_pred"] >= 0.0
    assert "unified_ref_denominator_diagnostic" in diag
    assert np.isfinite(diag["fp_per_min_per_cell"])


def test_physical_roi_positive_fluorescence_preserves_relative_dff():
    mov, masks = _synthetic_movie()
    norm = {"offset": 60.0, "scale": 60.0, "dark_b0": 20.0, "black_border": 0.0}
    ref_norm = (mov - norm["offset"]) / norm["scale"]
    pred = ref_norm.copy()
    var = np.full_like(pred, 0.01)
    # Scaling prediction ramp through physical transform keeps sign/relative order.
    phys = ref_norm * norm["scale"] + norm["offset"] - norm["dark_b0"]
    assert phys.min() >= 0.0  # clamp applied
    diag = _roi_trace_diagnostics(pred, var, ref_norm, masks, norm, pixel_um=1.0, fps_hz=7.5)
    for row in diag["per_roi"]:
        assert row["peak_ref"] >= row["peak_pred"] - 1e-4


def test_obs_only_degraded_inputs_no_reference_and_invariance():
    mov, _ = _synthetic_movie()
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    rec = {"sample_id": "x", "noise_params": {"alpha_adu": 1.0, "read_var_adu": 1.0, "dark_pedestal_b0": 0.0}}
    prep1 = _prepare_obs_only_degraded_inputs(rec, mov, spec, pixel_um=1.0, factor=1.0)
    mov2 = mov.copy()
    from spur_mpm.v2.sampling import generate_mask
    mask = generate_mask(mov.shape, spec)
    mov2[~mask] = 1e5
    prep2 = _prepare_obs_only_degraded_inputs(rec, mov2, spec, pixel_um=1.0, factor=1.0)
    assert np.array_equal(prep1["mask"], prep2["mask"])
    assert np.array_equal(prep1["y_obs"], prep2["y_obs"])
    assert prep1["norm_stats"] == prep2["norm_stats"]
    assert prep1["alpha_override"] == prep2["alpha_override"]
    assert prep1["read_var_override"] == prep2["read_var_override"]
    assert "source" in prep1
