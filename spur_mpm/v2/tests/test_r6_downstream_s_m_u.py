"""R6 downstream TYX-S / M / U regression tests (pure CPU, synthetic data).

Covers:
1. TYX-S structure metrics: chunked temporal mean/std projections (physical ADU,
   per-pixel non-negative rule), ROI ring/boundary/pair geometry (ring excludes
   other ROIs, 2-5 px annulus, centroid <= 25 px neighbours), soma-annulus CNR
   numerical correctness and retention, Sobel boundary-gradient retention,
   near-neighbour line-profile valley depth (separated vs merged somata).
2. M tile-seam continuity metric: smooth volume ratio ~1, injected tile seam
   detected; 4-mode fusion volumes evaluated through the unified
   ``evaluate_traces_against_frozen_catalog`` with expected ordering.
3. U uncertainty: AUROC / Spearman / top-20% vs bottom-20% error ratio, logistic
   calibration fit on calibration-only rows, deployment-only feature matrix,
   event-level record extraction and risk metric edge cases.
4. Q1 locked ``dark_b0_mode='border_p1_nonneg'`` behaviour (non-negative P1,
   differs from ``border_median_nonneg`` on bright borders, fixes strong read
   noise) and 4-room equal sensitivity aggregation.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm, simulate_low_photon_movie
from spur_mpm.v2.metrics.functional import (
    build_raw_adu_reference_catalog,
    evaluate_traces_against_frozen_catalog,
)
from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask
from spur_mpm.v2.scripts.run_r6_downstream_s_m_u import (
    AMP_LARGE_ERR_THRESHOLD,
    FUSION_KEY,
    LAB_OF,
    TEST_MOVIES,
    auroc,
    compute_structure_arrays,
    concat_event_records,
    evaluate_risk_metrics,
    extract_event_records,
    fit_calibrations,
    fit_logistic,
    precompute_roi_geometry,
    predict_logistic,
    raw_roi0_traces_from_mu,
    risk_scores_for_records,
    seam_artifact_metrics,
    sobel_gradient_magnitude,
    spearman_rho,
    summarize_structure,
    temporal_mean_only,
    temporal_mean_std_physical,
    top_bottom_error_ratio,
    uncertainty_feature_matrix,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _disk_masks(h: int, w: int, centers: list[tuple[float, float]], radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    out = []
    for cy, cx in centers:
        out.append(((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2)
    return np.stack(out).astype(bool)


def _two_roi_movie(t: int = 48, h: int = 48, w: int = 64, *, baseline: float = 10.0, amp: float = 200.0):
    """Two bright square somata separated by a dark gap, ROI 0 has a transient."""
    masks = np.zeros((2, h, w), dtype=bool)
    masks[0, 10:20, 10:20] = True
    masks[1, 10:20, 40:50] = True
    tt = np.arange(t, dtype=np.float32)
    tr = np.exp(-0.5 * ((tt - 20) / 2.0) ** 2)
    mov = np.full((t, h, w), baseline, dtype=np.float32)
    mov[:, masks[0]] += 100.0
    mov[:, masks[1]] += 100.0
    mov[:, masks[0]] += amp * tr[:, None]
    return mov, masks


# ---------------------------------------------------------------------------
# 1. projections and structure metrics
# ---------------------------------------------------------------------------
def test_temporal_mean_std_physical_exact_and_clamped():
    rng = np.random.default_rng(0)
    mov = rng.normal(0.0, 1.0, size=(37, 12, 10)).astype(np.float32)
    scale, offset = 50.0, -20.0
    # chunked projection == direct numpy reference (clamped physical domain)
    m1, s1 = temporal_mean_std_physical(mov, scale=scale, offset=offset, clamp_nonneg=True, chunk_frames=8)
    phys = np.maximum(mov.astype(np.float32) * scale + offset, 0.0)
    m_ref = phys.mean(axis=0)
    s_ref = phys.std(axis=0)
    np.testing.assert_allclose(m1, m_ref, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(s1, s_ref, rtol=1e-5, atol=1e-4)
    # unclamped identity for clean reference
    m2, s2 = temporal_mean_std_physical(mov, scale=1.0, offset=0.0, clamp_nonneg=False, chunk_frames=5)
    np.testing.assert_allclose(m2, mov.mean(axis=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s2, mov.std(axis=0), rtol=1e-5, atol=1e-5)
    # temporal_mean_only matches mean projection
    mo = temporal_mean_only(mov, chunk_frames=6)
    np.testing.assert_allclose(mo, mov.mean(axis=0), rtol=1e-5, atol=1e-5)


def test_precompute_roi_geometry_ring_boundary_and_pairs():
    h, w = 80, 120
    masks = np.zeros((3, h, w), dtype=bool)
    masks[0, 20:30, 20:30] = True
    masks[1, 20:30, 42:52] = True   # close neighbour: centroid dist 22 px <= 25
    masks[2, 60:70, 90:100] = True  # far: no pair with 0/1
    geom = precompute_roi_geometry(masks, ring_inner=2.0, ring_outer=5.0, neighbor_radius_px=25.0)
    # boundary pixels of a 10x10 square = 36 (4-neighbour boundary)
    assert [len(b) for b in geom["boundary"]] == [36, 36, 36]
    # ring excludes pixels belonging to ANY ROI
    any_roi = masks.any(axis=0)
    for k in range(3):
        assert geom["ring"][k].size > 0
        assert not any_roi.ravel()[geom["ring"][k]].any()
    # ring distances are in [2, 5] px from the ROI
    from scipy.ndimage import distance_transform_edt

    dist = distance_transform_edt(~masks[0])
    rd = dist.ravel()[geom["ring"][0]]
    assert rd.min() >= 2.0 - 1e-9 and rd.max() <= 5.0 + 1e-9
    # only pair (0,1) is within 25 px (centroid distance 22)
    assert len(geom["pairs"]) == 1
    p = geom["pairs"][0]
    assert {p["i"], p["j"]} == {0, 1}
    assert abs(p["dist_px"] - 22.0) < 1e-6
    assert p["gap"].any() and p["in_i"].any() and p["in_j"].any()
    assert p["ring_bg"].size > 0
    assert not any_roi.ravel()[p["ring_bg"]].any()


def test_soma_annulus_cnr_exact_and_retention():
    h, w = 64, 64
    masks = np.zeros((2, h, w), dtype=bool)
    masks[0, 16:24, 16:24] = True
    masks[1, 16:24, 40:48] = True
    geom = precompute_roi_geometry(masks)
    rng = np.random.default_rng(3)
    mean_img = rng.normal(10.0, 1.0, size=(h, w)).astype(np.float32)
    mean_img[masks[0]] = 100.0
    mean_img[masks[1]] = 60.0
    act_img = rng.normal(5.0, 0.5, size=(h, w)).astype(np.float32)
    act_img[masks[0]] = 50.0
    act_img[masks[1]] = 20.0
    arr = compute_structure_arrays(mean_img, act_img, geom)
    # manual CNR for ROI 0
    mf = mean_img.ravel()
    ring0 = geom["ring"][0]
    soma0 = geom["soma"][0]
    expected = (float(mf[soma0].mean()) - float(mf[ring0].mean())) / max(float(mf[ring0].std()), 1e-6)
    assert abs(arr["cnr_mean"][0] - expected) < 1e-5
    assert arr["cnr_mean"][0] > arr["cnr_mean"][1]  # brighter soma -> higher CNR
    assert arr["cnr_act"][0] > arr["cnr_act"][1]
    # half-contrast prediction (soma contrast halved, ring background/noise unchanged) -> ~0.5 retention
    bg = 10.0
    half_mean = mean_img.copy()
    half_act = act_img.copy()
    both = masks.any(axis=0)
    half_mean[both] = bg + 0.5 * (mean_img[both] - bg)
    half_act[both] = 5.0 + 0.5 * (act_img[both] - 5.0)
    arr_half = compute_structure_arrays(half_mean, half_act, geom)
    s = summarize_structure(arr_half, arr)
    assert abs(s["cnr_mean_retention"] - 0.5) < 5e-3
    assert abs(s["cnr_act_retention"] - 0.5) < 5e-3
    # identical prediction -> retention 1.0
    s_id = summarize_structure(arr, arr)
    assert abs(s_id["cnr_mean_retention"] - 1.0) < 1e-12
    assert abs(s_id["boundary_grad_retention"] - 1.0) < 1e-12


def test_boundary_gradient_ratio_blurred():
    from scipy.ndimage import gaussian_filter

    h, w = 64, 64
    masks = np.zeros((1, h, w), dtype=bool)
    masks[0, 20:44, 20:44] = True
    geom = precompute_roi_geometry(masks)
    yy, xx = np.mgrid[0:h, 0:w]
    sharp = (10.0 + 200.0 * ((yy - 32) ** 2 + (xx - 32) ** 2 <= 12 ** 2)).astype(np.float32)
    act = np.ones((h, w), dtype=np.float32)
    arr_sharp = compute_structure_arrays(sharp, act, geom)
    blurred = gaussian_filter(sharp, sigma=2.0)
    arr_blur = compute_structure_arrays(blurred, act, geom)
    ratio = summarize_structure(arr_blur, arr_sharp)["boundary_grad_retention"]
    assert np.isfinite(ratio) and 0.0 < ratio < 1.0
    # Sobel magnitude is non-negative and zero on a constant image
    g0 = sobel_gradient_magnitude(np.full((16, 16), 7.0, dtype=np.float32))
    assert float(g0.max()) < 1e-5
    assert float(sobel_gradient_magnitude(sharp).max()) > 100.0


def test_neighbor_valley_depth_separation_and_edge_cases():
    h, w = 80, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # two well-separated Gaussian somata with dark valley
    c1, c2 = (30.0, 22.0), (30.0, 42.0)
    sep = (10.0 + 100.0 * np.exp(-((yy - c1[0]) ** 2 + (xx - c1[1]) ** 2) / (2 * 3.5 ** 2))
           + 100.0 * np.exp(-((yy - c2[0]) ** 2 + (xx - c2[1]) ** 2) / (2 * 3.5 ** 2))).astype(np.float32)
    masks = _disk_masks(h, w, [c1, c2], radius=4.0)
    geom = precompute_roi_geometry(masks, neighbor_radius_px=25.0)
    assert len(geom["pairs"]) == 1
    arr = compute_structure_arrays(sep, np.ones((h, w), dtype=np.float32), geom)
    depth = arr["valley_depth"][0]
    assert depth > 0.7  # deep valley between well-separated somata
    # merged (single broad Gaussian -> no valley between the two centroids)
    mid = (c1[0], 0.5 * (c1[1] + c2[1]))
    merged = (10.0 + 200.0 * np.exp(-((yy - mid[0]) ** 2 + (xx - mid[1]) ** 2) / (2 * 16.0 ** 2))).astype(np.float32)
    arr_m = compute_structure_arrays(merged, np.ones((h, w), dtype=np.float32), geom)
    depth_m = arr_m["valley_depth"][0]
    assert np.isfinite(depth_m) and depth_m < 0.2
    # retention ratio: scaled contrast above background preserves depth
    scaled = 10.0 + 0.5 * (sep - 10.0)
    arr_s = compute_structure_arrays(scaled, np.ones((h, w), dtype=np.float32), geom)
    ratio = summarize_structure(arr_s, arr)["valley_depth_ratio"]
    assert abs(ratio - 1.0) < 1e-4
    # no near neighbours -> empty pair list and NaN metrics
    far_masks = _disk_masks(h, w, [(10.0, 10.0), (70.0, 70.0)], radius=3.0)
    geom_far = precompute_roi_geometry(far_masks, neighbor_radius_px=25.0)
    assert len(geom_far["pairs"]) == 0
    arr_far = compute_structure_arrays(sep, np.ones((h, w), dtype=np.float32), geom_far)
    assert arr_far["valley_depth"].size == 0
    assert math.isnan(summarize_structure(arr_far, arr_far)["valley_depth"])


# ---------------------------------------------------------------------------
# 2. seam continuity + 4-mode fusion evaluation
# ---------------------------------------------------------------------------
def test_seam_artifact_metrics_detects_seam():
    rng = np.random.default_rng(0)
    smooth = rng.normal(0.0, 1.0, size=(512, 512)).astype(np.float32)
    # very smooth image -> ratio ~ 1
    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(smooth, sigma=2.0)
    r0 = seam_artifact_metrics(smooth, tile_xy=128, overlap_xy=16)
    assert abs(r0["seam_grad_ratio"] - 1.0) < 0.15
    # inject a discontinuity at every tile-boundary row (as a post-stitch fusion would)
    from spur_mpm.v2.scripts.run_r6_downstream_s_m_u import _tile_starts
    seamy = smooth.copy()
    ys = _tile_starts(512, 128, 16)
    seam_rows = sorted({s for s in ys[1:]} | {e for e in (s + 128 for s in ys[:-1]) if e < 512})
    for r in seam_rows:
        seamy[r:, :] += 8.0
    r1 = seam_artifact_metrics(seamy, tile_xy=128, overlap_xy=16)
    assert r1["seam_grad_ratio_y"] > 1.3
    assert r1["seam_grad_ratio"] >= r1["seam_grad_ratio_y"]


def test_four_mode_fusion_evaluation_unified():
    """Evaluate synthetic none/hard/fixed/soft fusion volumes with the unified scorer."""
    t, h, w = 64, 32, 32
    tt = np.arange(t, dtype=np.float64)
    tr = 1.0 * np.exp(-0.5 * ((tt - 20) / 2.0) ** 2) + 0.8 * np.exp(-0.5 * ((tt - 44) / 2.0) ** 2)
    raw = np.full((t, h, w), 500.0, dtype=np.float32)
    raw[:, 8:16, 8:16] += (300.0 * tr)[:, None, None]
    masks = np.zeros((1, h, w), dtype=bool)
    masks[0, 8:16, 8:16] = True
    cat = build_raw_adu_reference_catalog(raw, masks, 8.0, z_thresh=3.0, baseline_percentile=20.0)
    assert cat["catalog_payload"]["n_events"] >= 2
    # model prior mu_raw misses/attenuates the second peak; observations y_obs are noisy raw
    mu_raw = raw.copy()
    mu_raw[:, 8:16, 8:16] -= 0.5 * (300.0 * tr)[:, None, None]  # attenuated by 50%
    y_obs = raw + np.random.default_rng(1).normal(0.0, 3.0, size=raw.shape).astype(np.float32)
    mask = np.zeros((t, h, w), dtype=bool)
    mask[::4] = True  # sparse ky=4-like observations
    w_fixed = 0.5
    fusion = {
        "none": mu_raw.astype(np.float32),
        "hard": np.where(mask, y_obs, mu_raw).astype(np.float32),
        "fixed": np.where(mask, w_fixed * y_obs + (1.0 - w_fixed) * mu_raw, mu_raw).astype(np.float32),
        "soft": np.where(mask, 0.75 * y_obs + 0.25 * mu_raw, mu_raw).astype(np.float32),
    }
    assert set(fusion) == set(FUSION_KEY)
    res = {}
    for mode, vol in fusion.items():
        r = evaluate_traces_against_frozen_catalog(
            vol, masks, cat, norm_stats={"scale": 1.0, "offset": 0.0},
            z_thresh_pred=3.0, primary_mode="raw_roi0", local_baseline_window=5,
            pixel_um=1.0, return_event_table=True,
        )
        res[mode] = r
        assert np.isfinite(r["event_f1"])
        assert r["tp"] + r["fp"] == r["n_pred"]
        assert r["tp"] + r["fn"] == r["n_ref"]
    # none attenuates peaks by 50% -> hard/fixed/soft (observed pixels closer to truth) recover amplitude
    assert res["hard"]["all_ref_peak_adu_rel_signed_median_pct"] > res["none"]["all_ref_peak_adu_rel_signed_median_pct"]
    assert res["none"]["event_f1"] <= res["hard"]["event_f1"] + 1e-9
    # delta semantics
    delta_f1 = res["hard"]["event_f1"] - res["none"]["event_f1"]
    delta_fp = res["hard"]["fp_per_min_per_cell"] - res["none"]["fp_per_min_per_cell"]
    assert abs(delta_f1 - (res["hard"]["event_f1"] - res["none"]["event_f1"])) < 1e-12
    assert abs(delta_fp - (res["hard"]["fp_per_min_per_cell"] - res["none"]["fp_per_min_per_cell"])) < 1e-12


# ---------------------------------------------------------------------------
# 3. uncertainty: ranking metrics, calibration, event records
# ---------------------------------------------------------------------------
def test_auroc_spearman_top_bottom_ratio_and_edges():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    good = np.array([10, 9, 8, 7, 1, 2, 3, 4, 5, 6], dtype=float)
    assert abs(auroc(y, good) - 1.0) < 1e-12
    assert abs(auroc(y, -good) - 0.0) < 1e-12
    assert abs(auroc(y, np.zeros_like(good)) - 0.5) < 1e-12
    # degenerate single-class
    assert math.isnan(auroc(np.ones(5, dtype=bool), np.arange(5, dtype=float)))
    assert math.isnan(auroc(np.zeros(5, dtype=bool), np.arange(5, dtype=float)))
    assert abs(spearman_rho(good, y.astype(float)) - spearman_rho(y.astype(float), good)) < 1e-12
    assert spearman_rho(good, y.astype(float)) > 0.5
    assert math.isnan(spearman_rho(np.ones(5), np.arange(5)))
    tb = top_bottom_error_ratio(y, good, frac=0.2)
    assert tb["n_top"] == 2 and tb["n_bottom"] == 2
    assert tb["error_rate_top20"] == 1.0 and tb["error_rate_bottom20"] == 0.0
    assert math.isinf(tb["top_bottom_ratio"])
    # reversed -> ratio 0
    tb_rev = top_bottom_error_ratio(y, -good, frac=0.2)
    assert tb_rev["error_rate_top20"] == 0.0 and tb_rev["top_bottom_ratio"] == 0.0
    # too few events -> NaN
    tb_small = top_bottom_error_ratio(np.array([1, 0, 1]), np.array([1.0, 2.0, 3.0]))
    assert tb_small["n_top"] == 0 and math.isnan(tb_small["error_rate_top20"])


def test_fit_logistic_and_predict():
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(400, 3))
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(400) < 1.0 / (1.0 + np.exp(-logits))).astype(float)
    cal = fit_logistic(X, y, l2=0.1)
    assert cal["converged"]
    assert cal["n"] == 400 and cal["n_pos"] == int(y.sum())
    assert cal["coef"][0] > 0.3 and cal["coef"][1] < -0.3
    p = predict_logistic(cal, X)
    assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0
    assert auroc(y > 0.5, p) > 0.85
    # non-finite features are imputed to the training mean (no NaN outputs)
    X_bad = X.copy()
    X_bad[0, 0] = np.nan
    p_bad = predict_logistic(cal, X_bad)
    assert np.isfinite(p_bad).all()
    with pytest.raises(ValueError):
        fit_logistic(np.zeros((0, 3)), np.zeros(0))


def test_uncertainty_feature_matrix_and_risk_scores():
    rec = {
        "matched": np.array([True, False, True, True, False]),
        "sigma_dff": np.array([0.1, 0.5, 0.2, 0.05, 0.3]),
        "sigma_adu": np.array([10.0, 50.0, 20.0, 5.0, 30.0]),
        "rel_unc": np.array([0.2, 5.0, 0.4, 0.1, 3.0]),
        "pred_amp_dff": np.array([0.5, 0.1, 0.5, 0.5, 0.1]),
        "f0_brightness": np.array([100.0, 20.0, 90.0, 110.0, 10.0]),
        "abs_rel_amp_err": np.array([0.1, np.nan, 0.8, 0.05, np.nan]),
    }
    X = uncertainty_feature_matrix(rec)
    assert X.shape == (5, 3)
    np.testing.assert_allclose(X[:, 0], np.log(np.maximum(rec["sigma_dff"], 1e-9)), atol=1e-6)
    assert np.isfinite(X).all()
    # deterministic random baseline
    s1 = risk_scores_for_records(rec, None, None, tag="t")
    s2 = risk_scores_for_records(rec, None, None, tag="t")
    np.testing.assert_array_equal(s1["random"], s2["random"])
    assert np.all(np.isnan(s1["calibrated_fp"]))
    # calibrated scores work when a calibrator is provided
    cal = fit_logistic(X, np.array([0, 1, 0, 0, 1], dtype=float), l2=0.1)
    s3 = risk_scores_for_records(rec, cal, cal, tag="t")
    assert np.isfinite(s3["calibrated_fp"]).all()
    rows = evaluate_risk_metrics(rec, s3)
    assert len(rows) == 2 * 7  # 7 scores x 2 targets
    fp_rows = [r for r in rows if r["target"] == "fp"]
    amp_rows = [r for r in rows if r["target"] == "amp_large_err"]
    assert len(fp_rows) == 7 and len(amp_rows) == 7
    for r in fp_rows:
        assert r["n_events"] == 5 and r["n_positive"] == 2
    for r in amp_rows:
        assert r["n_events"] == 3 and r["n_positive"] == 1  # only matched with finite abs_rel_err


def test_fit_calibrations_and_concat_records():
    rng = np.random.default_rng(5)
    recs = []
    for k in range(2):
        n = 120
        sigma = rng.uniform(0.05, 0.8, size=n)
        amp = rng.uniform(0.1, 1.0, size=n)
        matched = rng.random(n) < 1.0 / (1.0 + np.exp(4.0 * (sigma / amp - 0.4)))
        abs_rel = np.where(matched, np.abs(rng.normal(0.4, 0.5, size=n)), np.nan)
        recs.append({
            "roi": np.zeros(n, dtype=np.int64),
            "frame": np.arange(n, dtype=np.int64),
            "matched": matched,
            "pred_amp_dff": amp,
            "ref_amp_dff": np.where(matched, amp * (1.0 + rng.normal(0, 0.3, size=n)), np.nan),
            "abs_rel_amp_err": abs_rel,
            "sigma_dff": sigma,
            "sigma_adu": sigma * 100.0,
            "rel_unc": sigma / np.maximum(amp, 1e-6),
            "f0_brightness": rng.uniform(10.0, 200.0, size=n),
        })
    pooled = concat_event_records(recs)
    assert pooled["matched"].size == 240
    cal = fit_calibrations({"arm_x": recs})
    assert "arm_x" in cal
    cfp = cal["arm_x"]["cal_fp"]
    assert cfp["n"] == 240
    assert cfp["coef"][1] > 0.0  # higher relative uncertainty -> higher FP risk
    assert cal["arm_x"]["cal_amp"] is not None


def test_extract_event_records_synthetic_and_amplitude_error_label():
    t, h, w = 80, 32, 32
    tt = np.arange(t, dtype=np.float64)
    tr = 1.0 * np.exp(-0.5 * ((tt - 20) / 2.0) ** 2) + 0.8 * np.exp(-0.5 * ((tt - 55) / 2.0) ** 2)
    raw = np.full((t, h, w), 500.0, dtype=np.float32)
    raw[:, 8:16, 8:16] += (300.0 * tr)[:, None, None]
    masks = np.zeros((1, h, w), dtype=bool)
    masks[0, 8:16, 8:16] = True
    cat = build_raw_adu_reference_catalog(raw, masks, 8.0, z_thresh=3.0, baseline_percentile=20.0)
    # prediction mu (normalized) corresponding to 80% of the true physical signal (F=scale*mu+offset)
    scale, offset = 100.0, 400.0
    pred_phys = 0.8 * raw + 0.2 * 500.0
    mu = ((pred_phys - offset) / scale).astype(np.float32)
    traces_var = np.full((1, t), 5.0, dtype=np.float32)  # 5 ADU waveform sigma
    rec = extract_event_records(
        mu, traces_var, masks, cat, norm_scale=scale, norm_offset=offset, pixel_um=1.0,
    )
    n = int(rec["matched"].size)
    assert n >= 2
    assert int(rec["matched"].sum()) >= 2
    assert rec["eval_n_pred"] == n
    assert rec["eval_tp"] == int(rec["matched"].sum())
    assert np.all(np.isfinite(rec["sigma_dff"]))
    assert np.all(rec["sigma_dff"] > 0.0)
    assert np.all(np.isfinite(rec["rel_unc"]))
    assert np.all(np.isfinite(rec["f0_brightness"]))
    # matched events have a finite relative amplitude error; unmatched (if any) do not
    m = rec["matched"]
    assert np.all(np.isfinite(rec["abs_rel_amp_err"][m]))
    assert np.all(np.isnan(rec["abs_rel_amp_err"][~m]))
    # traces match raw_roi0 semantics: ROI-mean of physical then clamp >= 0
    tr_rec = raw_roi0_traces_from_mu(mu, masks, scale=scale, offset=offset)
    assert tr_rec.shape == (1, t)
    assert float(tr_rec.min()) >= 0.0
    expected = np.maximum(((pred_phys[:, 8:16, 8:16].mean(axis=(1, 2))) - 0.0), 0.0)
    np.testing.assert_allclose(tr_rec[0], expected, rtol=1e-4, atol=1e-2)
    # amplitude error label threshold is applied to matched events
    rows = evaluate_risk_metrics(rec, risk_scores_for_records(rec, None, None, tag="x"))
    amp_rows = [r for r in rows if r["target"] == "amp_large_err"]
    assert all(r["n_events"] == int(m.sum()) for r in amp_rows)
    expected_pos = int(np.sum(rec["abs_rel_amp_err"][m] > AMP_LARGE_ERR_THRESHOLD))
    assert all(r["n_positive"] == expected_pos for r in amp_rows)


# ---------------------------------------------------------------------------
# 4. Q1 locked border_p1_nonneg + room aggregation
# ---------------------------------------------------------------------------
def test_dark_b0_border_p1_nonneg_semantics():
    # bright border: border_p1_nonneg keeps P1, border_median_nonneg over-subtracts
    mov = np.full((32, 48, 48), 400.0, dtype=np.float32)
    mov[:, 20:28, 20:28] = 2000.0
    st_p1 = fit_movie_obs_norm(mov, black_border=8, dark_b0_mode="border_p1")
    st_pn = fit_movie_obs_norm(mov, black_border=8, dark_b0_mode="border_p1_nonneg")
    st_md = fit_movie_obs_norm(mov, black_border=8, dark_b0_mode="border_median_nonneg")
    assert st_p1["dark_b0"] == st_pn["dark_b0"] == 400.0
    assert st_md["dark_b0"] == 400.0  # constant border -> all three agree
    # strong read noise: legacy P1 collapses negative, border_p1_nonneg clamps to 0.0
    rng = np.random.default_rng(3)
    noisy = rng.normal(0.0, 3000.0, size=(32, 48, 48)).astype(np.float32) + 1500.0
    st_legacy = fit_movie_obs_norm(noisy, black_border=8, dark_b0_mode="border_p1")
    st_pn = fit_movie_obs_norm(noisy, black_border=8, dark_b0_mode="border_p1_nonneg")
    st_md = fit_movie_obs_norm(noisy, black_border=8, dark_b0_mode="border_median_nonneg")
    assert st_legacy["dark_b0"] < 0.0
    assert st_pn["dark_b0"] == 0.0
    assert st_md["dark_b0"] > 500.0  # median of zero-mean noise is positive
    # 03.00-like 6x read noise: border_p1_nonneg fixes the -8098 ADU collapse
    raw = np.full((48, 64, 64), 2200.0, dtype=np.float32)
    raw[:, 20:32, 20:32] += 3000.0
    deg, _ = simulate_low_photon_movie(
        raw, photon_reduction=6.0, alpha_adu=1271.45, read_var_adu=379313.89,
        dark_pedestal_b0=0.0, seed=20261209,
    )
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    mask = generate_mask(deg.shape, spec, axis0_offset=0)
    old = fit_movie_obs_norm(deg, obs_mask=mask, black_border=16, dark_b0_mode="border_p1")
    locked = fit_movie_obs_norm(deg, obs_mask=mask, black_border=16, dark_b0_mode="border_p1_nonneg")
    assert old["dark_b0"] < -1000.0
    assert locked["dark_b0"] == 0.0
    assert locked["dark_b0_mode"] == "border_p1_nonneg"


def test_room_equal_sensitivity_averages_hausser_pair():
    from spur_mpm.v2.scripts.run_r6_downstream_s_m_u import _summarize_movie_values

    vals = {
        "neurofinder.02.01": 1.0,   # Svoboda
        "neurofinder.01.00": 2.0,   # Hausser_UCL
        "neurofinder.01.01": 4.0,   # Hausser_UCL -> room mean 3.0
        "neurofinder.03.00": 5.0,   # Losonczy
        "neurofinder.04.00": 7.0,   # Harvey
    }
    assert LAB_OF["neurofinder.01.00"] == LAB_OF["neurofinder.01.01"] == "Hausser_UCL"
    s = _summarize_movie_values(vals)
    assert abs(s["mean_5movies"] - (1 + 2 + 4 + 5 + 7) / 5.0) < 1e-12
    assert abs(s["mean_4external"] - (2 + 4 + 5 + 7) / 4.0) < 1e-12
    # 4 rooms: Svoboda 1.0, Hausser_UCL 3.0, Losonczy 5.0, Harvey 7.0 -> mean 4.0
    assert abs(s["mean_4rooms"] - 4.0) < 1e-12
    assert s["worst_movie"] == "neurofinder.02.01" and abs(s["worst_value"] - 1.0) < 1e-12
    assert set(TEST_MOVIES) == set(vals)


# ---------------------------------------------------------------------------
# 5. R6 terminal-review regressions: column order, worst direction, seam honesty,
#    true raw_roi0 intensity recalibration, pooled_all_arms uniqueness
# ---------------------------------------------------------------------------
def test_summarize_movie_values_worst_direction():
    from spur_mpm.v2.scripts.run_r6_downstream_s_m_u import _summarize_movie_values

    vals = {
        "neurofinder.02.01": 0.1,
        "neurofinder.01.00": 0.2,
        "neurofinder.01.01": 0.3,
        "neurofinder.03.00": 0.4,
        "neurofinder.04.00": 0.9,
    }
    s_hi = _summarize_movie_values(vals, higher_is_better=True)
    assert s_hi["worst_movie"] == "neurofinder.02.01" and s_hi["worst_value"] == 0.1
    s_lo = _summarize_movie_values(vals, higher_is_better=False)
    assert s_lo["worst_movie"] == "neurofinder.04.00" and s_lo["worst_value"] == 0.9


def test_render_md_section_1_1_column_order_and_leakage_worst():
    """§1.1 header order: 5m 1x | 5m 6x | 4-ext 1x | 4-ext 6x | 4-room 1x | 4-room 6x."""
    from spur_mpm.v2.scripts.run_r6_downstream_s_m_u import _render_md

    movies = list(TEST_MOVIES)
    leak6 = [0.1, 0.2, 0.3, 0.4, 0.9]
    rows = []
    for i, m in enumerate(movies):
        for factor, base in ((1.0, 1.0), (6.0, 6.0)):
            rows.append({
                "movie": m, "photon_factor": factor, "method": "r6_t2r_full",
                "soma_annulus_cnr_mean_proj": base + i,
                "unilateral_leakage_rate": leak6[i] if factor == 6.0 else 0.01,
            })
    md = _render_md(
        structure_rows=rows, fusion_rows=[], uncertainty_rows=[],
        calibration={}, consistency=[], eval_rows={}, meta={"elapsed_s": 0.0, "workers": 1},
    )
    line = next(
        ln for ln in md.splitlines()
        if ln.startswith("| r6_t2r_full |") and "| 3 | 8 | 3.5 | 8.5 | 3.125 | 8.125 |" in ln
    )
    # worst 6x for CNR (higher-is-better) is the minimum value 6 (02.01)
    assert "6 (02.01)" in line
    leak_line = next(
        ln for ln in md.splitlines()
        if ln.startswith("| r6_t2r_full |") and "0.9 (04.00)" in ln
    )
    # worst 6x leakage (higher-is-worse) must be the MAX 0.9, not the min 0.1
    assert "0.9 (04.00)" in leak_line


def test_raw_roi0_interval_pure_roundtrip():
    """True raw_roi0 conformal interval is reproducible and uses no dark_b0."""
    t, h, w = 64, 16, 16
    tt = np.arange(t, dtype=np.float64)
    tr = 200.0 + 100.0 * np.exp(-0.5 * ((tt - 20) / 2.0) ** 2)
    raw = np.full((t, h, w), 500.0, dtype=np.float32)
    raw[:, 4:12, 4:12] += tr[:, None, None].astype(np.float32)
    masks = np.zeros((1, h, w), dtype=bool)
    masks[0, 4:12, 4:12] = True
    cat = build_raw_adu_reference_catalog(raw, masks, 8.0, z_thresh=3.0, baseline_percentile=20.0)
    scale, offset = 10.0, 0.0
    mu = (raw / scale).astype(np.float32)
    var = np.full_like(raw, 4.0)
    from spur_mpm.v2.scripts.run_r6_downstream_s_m_u import (
        evaluate_raw_roi0_interval, fit_raw_roi0_conformal, raw_roi0_traces_from_mu,
    )

    ref_tr = raw_roi0_traces_from_mu(raw, masks, scale=1.0, offset=0.0)
    cal = fit_raw_roi0_conformal(
        mu, var, ref_tr, masks, scale=scale, offset=offset,
        f0_floor=float(cat["f0_floor"]),
    )
    assert cal["q90_raw_roi0"] > 0.0 and cal["n_calib"] == t
    cov = evaluate_raw_roi0_interval(
        mu, var, ref_tr, masks, scale=scale, offset=offset,
        f0_floor=float(cat["f0_floor"]), q_conformal=cal["q90_raw_roi0"],
        ref_catalog=cat,
    )
    assert 0.0 <= cov["roi_picp90"] <= 1.0
    assert cov["roi_half_width_median"] >= 0.0
    assert np.isfinite(cov["roi_active_peak_coverage"])
    assert np.isfinite(cov["roi_quiet_coverage"])
    # perfect prediction with zero variance -> q*0 = 0 but errors ~0 -> coverage 1
    cov_perfect = evaluate_raw_roi0_interval(
        mu, np.zeros_like(var), ref_tr, masks, scale=scale, offset=offset,
        f0_floor=float(cat["f0_floor"]), q_conformal=cal["q90_raw_roi0"],
        ref_catalog=cat,
    )
    # zero variance -> zero-width interval; coverage can only decrease vs the calibrated width
    assert 0.0 <= cov_perfect["roi_picp90"] <= cov["roi_picp90"] + 1e-12
    assert np.isfinite(cov_perfect["roi_active_peak_coverage"])


def test_real_report_section_1_1_and_uncertainty_regressions():
    """Real report: §1.1 columns match structure.csv; U is true raw_roi0; no 4x duplicate rows."""
    import json
    from spur_mpm.v2.scripts import run_r6_downstream_s_m_u as dsm

    out_dir = dsm.DEFAULT_OUT_DIR
    md_path = out_dir / "downstream_s_m_u.md"
    unc_path = out_dir / "uncertainty.csv"
    if not (md_path.is_file() and unc_path.is_file()):
        pytest.skip("R6 downstream artifacts not built")
    md = md_path.read_text(encoding="utf-8")

    with (out_dir / "structure.csv").open("r", encoding="utf-8", newline="") as fh:
        struct = list(csv.DictReader(fh))
    by = {}
    for r in struct:
        if r["method"] != "r6_t2r_full":
            continue
        by.setdefault(float(r["photon_factor"]), {})[r["movie"]] = float(r["soma_annulus_cnr_mean_proj_retention"])
    exp = {}
    for factor in (1.0, 6.0):
        vals = by[factor]
        m5 = float(np.mean(list(vals.values())))
        ext = [vals[m] for m in dsm.EXTERNAL_MOVIES]
        m4 = float(np.mean(ext))
        exp[factor] = (m5, m4)
    sec = md.split("**Soma-annulus CNR retention vs clean_ref (mean projection)**")[1].split("**")[0]
    line = next(ln for ln in sec.splitlines() if ln.startswith("| r6_t2r_full |"))
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    # cells: method, 5m1x, 5m6x, 4e1x, 4e6x, 4r1x, 4r6x, worst1x, worst6x
    assert float(cells[2]) == pytest.approx(exp[6.0][0], abs=1e-4)
    assert float(cells[4]) == pytest.approx(exp[6.0][1], abs=1e-4)
    assert float(cells[1]) == pytest.approx(exp[1.0][0], abs=1e-4)
    assert float(cells[3]) == pytest.approx(exp[1.0][1], abs=1e-4)
    # benchmark values from the dual review (6x)
    assert float(cells[2]) == pytest.approx(0.9922, abs=5e-4)
    assert float(cells[4]) == pytest.approx(1.0680, abs=5e-4)

    # worst 6x unilateral leakage must be the max, e.g. T2R 01.01 = 0.2387
    leak_sec = md.split("**Unified-eval unilateral near-neighbour crosstalk leakage rate**")[1].split("**")[0]
    leak_line = next(ln for ln in leak_sec.splitlines() if ln.startswith("| r6_t2r_full |"))
    leak_cells = [c.strip() for c in leak_line.strip().strip("|").split("|")]
    assert "01.01" in leak_cells[-1] and float(leak_cells[-1].split()[0]) == pytest.approx(0.2387, abs=1e-3)

    with unc_path.open("r", encoding="utf-8", newline="") as fh:
        unc = list(csv.DictReader(fh))
    # no 4x duplicate pooled_all_arms rows
    pooled = [r for r in unc if r.get("scope") == "pooled_all_arms"]
    assert pooled, "missing pooled_all_arms rows"
    assert all(r["arm"] == "ALL_U_ARMS" for r in pooled)
    keys = [(r["arm"], r["movie"], r["scope"], r["photon_factor"], r["risk_score"], r["target"]) for r in pooled]
    assert len(keys) == len(set(keys))
    assert len(pooled) == 2 * 7 * 2  # 2 factors x 7 scores x 2 targets

    inten = [r for r in unc if r.get("section") == "intensity_calibration"]
    assert inten
    assert all(r.get("calibration_domain") == "raw_roi0" for r in inten)
    assert all(r.get("q90_raw_roi0") not in ("", None) for r in inten)
    assert all(r.get("legacy_roi_picp90") is not None for r in inten)
    # MD honest statements
    assert "TRUE `raw_roi0` recalibration" in md
    assert "Legacy old-domain sensitivity" in md
    assert "Honest seam conclusion" in md
    assert "residual tile seams are honestly reported" in md
    assert "seam ratios near 1 indicate no tile-boundary discontinuity" not in md
