"""R4-02 unit tests: matched-precision recall, strata diagnostics, arm filters."""
from __future__ import annotations

import numpy as np
import pytest

from spur_mpm.v2.scripts.eval_neurofinder_phase2 import (
    ALL_ARMS,
    _df_f_stats_by_strata,
    _matched_precision_at_threshold,
    _select_threshold_on_val,
)


def _trace(t, centers, amp=1.0):
    x = np.zeros(t, dtype=np.float64)
    tt = np.arange(t, dtype=np.float64)
    for c in centers:
        d = tt - c
        x += np.where(d >= 0, np.exp(-d / 2.0) * (1 - np.exp(-d)), 0.0) * amp
    return x


def test_matched_precision_and_threshold_selection_are_consistent():
    fps = 7.5
    t = 120
    g = np.stack([_trace(t, [20, 60, 90]) for _ in range(3)])
    p = np.stack([_trace(t, [20, 60]) for _ in range(3)])  # one missed peak per ROI
    m = _matched_precision_at_threshold(p, g, fps_hz=fps, z_thresh=3.0)
    assert 0.0 < m["precision"] <= 1.0
    assert 0.0 < m["recall"] <= 1.0
    assert m["f1"] == pytest.approx(2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]))
    sel = _select_threshold_on_val(p, g, fps_hz=fps, target_precision=0.5)
    assert "selected_z_thresh" in sel and "grid" in sel
    assert sel["target_precision"] == 0.5
    for row in sel["grid"]:
        assert {"z_thresh", "precision", "recall", "f1"} <= set(row)


def test_strata_diagnostics_reports_brightness_and_obs_row_groups():
    t, h, w = 60, 16, 16
    masks = np.zeros((4, h, w), dtype=bool)
    for k in range(4):
        masks[k, 2 + k * 3 : 4 + k * 3, 2:6] = True
    dff_g = np.stack([_trace(t, [20, 40], amp=0.5 + 0.5 * k) for k in range(4)])
    dff_p = dff_g.copy()
    f0_g = np.array([1.0, 2.0, 4.0, 8.0])
    obs_mask = np.zeros((t, h, w), dtype=bool)
    obs_mask[:, ::4, :] = True
    out = _df_f_stats_by_strata(dff_p, dff_g, f0_g, obs_mask, masks, fps_hz=7.5)
    assert "by_ref_brightness" in out and "by_observed_row_fraction" in out
    assert out["by_ref_brightness"]["bright"]["n"] == 2
    assert out["by_ref_brightness"]["dim"]["n"] == 2
    assert len(out["per_roi"]) == 4
    for r in out["per_roi"]:
        assert r["event_f1"] > 0.9


def test_dense_self_check_renamed_in_arm_list_and_diag_arms_present():
    assert "Dense_self_check" in ALL_ARMS
    assert "SPARC_oracle_anchor" not in ALL_ARMS
    assert "ad_recon_func_psis_ky4_s0" in ALL_ARMS
    assert "ad_recon_func_psis_ky4_s0_last" in ALL_ARMS
