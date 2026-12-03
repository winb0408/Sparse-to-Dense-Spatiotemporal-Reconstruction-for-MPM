"""Tests for Phase 1 topology metrics and Phase 2 functional calcium metrics."""

from __future__ import annotations

import numpy as np

from spur_mpm.v2.metrics.functional import (
    compute_dff,
    evaluate_functional_movie,
    evaluate_population_correlations,
    evaluate_single_neuron_traces,
)
from spur_mpm.v2.metrics.image import evaluate_image_metrics
from spur_mpm.v2.metrics.topology import (
    betti_numbers,
    cldice_score,
    evaluate_mask_topology,
    skeleton_precision_recall,
    spine_detection_f1,
)


def test_topology_detects_capillary_recall_collapse_and_exact_betti():
    # Two parallel 3D vessels: one thick trunk + one thin capillary
    gt = np.zeros((16, 32, 32), dtype=bool)
    gt[6:10, 6:10, 4:28] = True   # thick trunk
    gt[8, 22, 4:28] = True        # thin capillary

    # Prediction keeps thick trunk perfectly but completely drops thin capillary
    pred = np.zeros_like(gt)
    pred[6:10, 6:10, 4:28] = True

    spr = skeleton_precision_recall(pred, gt, tolerance_vox=1.0)
    # High precision (~1.0), collapsed recall (~0.5)!
    assert spr["skel_precision"] > 0.95
    assert spr["skel_recall"] < 0.65

    cld = cldice_score(pred, gt)
    assert cld["tprec"] > 0.95
    assert cld["tsens"] < 0.65

    # Exact Betti numbers on 3D loop (hollow square ring -> beta0=1, beta1=1)
    ring = np.zeros((9, 15, 15), dtype=bool)
    ring[4, 3:12, 3] = True
    ring[4, 3:12, 11] = True
    ring[4, 3, 3:12] = True
    ring[4, 11, 3:12] = True
    b_ring = betti_numbers(ring)
    assert b_ring["beta0"] == 1
    assert b_ring["beta1"] == 1

    # Broken ring -> beta0=1, beta1=0
    broken = ring.copy()
    broken[4, 3, 7] = False
    b_broken = betti_numbers(broken)
    assert b_broken["beta0"] == 1
    assert b_broken["beta1"] == 0

    topo = evaluate_mask_topology(broken, ring, voxel_um=(1.0, 1.0, 1.0))
    assert topo["delta_beta1"] == 1.0


def test_spine_detection_f1():
    gt = np.zeros((10, 32, 32), dtype=bool)
    gt[4:6, 5:8, 5:8] = True
    gt[4:6, 15:18, 15:18] = True
    gt[4:6, 25:28, 25:28] = True

    pred = np.zeros_like(gt)
    pred[4:6, 6:9, 5:8] = True     # TP 1 (shifted by 1 vox)
    pred[4:6, 15:18, 15:18] = True # TP 2
    # Missing spine 3 -> recall = 2/3, precision = 1.0
    res = spine_detection_f1(pred, gt, match_dist_vox=3.0)
    assert np.isclose(res["spine_precision"], 1.0)
    assert np.isclose(res["spine_recall"], 2.0 / 3.0)
    assert np.isclose(res["spine_f1"], 0.8)


def test_functional_metrics_detect_peak_damping_lag_and_near_bleeding():
    t, h, w = 120, 48, 48
    time_axis = np.arange(t, dtype=np.float64)

    def _spike_train(centers):
        tr = np.zeros(t, dtype=np.float64)
        for c in centers:
            dt = time_axis - c
            tr += np.where(dt >= 0, np.exp(-dt / 6.0) * (1.0 - np.exp(-dt / 1.0)), 0.0)
        return tr

    # 3 neurons: #0 and #1 are NEAR (< 30 um), #2 is FAR (> 30 um) at 1.0 um/px
    rois = np.zeros((3, h, w), dtype=bool)
    rois[0, 6:12, 6:12] = True     # centroid (8.5, 8.5)
    rois[1, 6:12, 16:22] = True    # centroid (8.5, 18.5) -> dist = 10 um (< 30 um!)
    rois[2, 38:44, 38:44] = True   # centroid (40.5, 40.5) -> dist > 40 um

    s0 = _spike_train([15, 55, 90])
    s1 = _spike_train([30, 75])
    s2 = _spike_train([40, 85])

    gt_mov = np.full((t, h, w), 0.2, dtype=np.float32)
    for k, s in enumerate((s0, s1, s2)):
        gt_mov[:, rois[k]] += (0.8 * s[:, None]).astype(np.float32)

    # Perfect prediction
    m_perf = evaluate_functional_movie(gt_mov, gt_mov, rois, pixel_um=1.0, fps_hz=30.0)
    assert m_perf["dff_pearson_median"] > 0.999
    assert abs(m_perf["peak_attenuation_mean"]) < 1e-4
    assert abs(m_perf["delta_r_near_signed"]) < 1e-4

    # Degraded prediction: 40% peak damping + 2-frame lag + cross-soma bleed (0 -> 1)
    bad_mov = np.full((t, h, w), 0.2, dtype=np.float32)
    s0_lag = np.roll(0.6 * s0, 2)
    s0_lag[:2] = 0.0
    s1_bled = 0.6 * s1 + 0.35 * s0
    s2_damp = 0.6 * s2
    for k, s in enumerate((s0_lag, s1_bled, s2_damp)):
        bad_mov[:, rois[k]] += (0.8 * s[:, None]).astype(np.float32)

    m_bad = evaluate_functional_movie(bad_mov, gt_mov, rois, pixel_um=1.0, fps_hz=30.0)
    assert m_bad["peak_attenuation_mean"] > 0.20, "Should detect damped calcium peaks"
    assert m_bad["delta_r_near_signed"] > 0.20, "Should detect spurious near-neighbor synchrony"
    assert m_bad["event_f1"] <= 1.0

    # Direct image metrics sanity
    im = evaluate_image_metrics(bad_mov, gt_mov, obs_mask=np.ones_like(gt_mov, dtype=bool))
    assert np.isfinite(im["psnr_full"]) and im["hf_gc_full"] > 0.0
