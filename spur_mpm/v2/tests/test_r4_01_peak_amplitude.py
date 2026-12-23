"""Unit tests for R4-01 (P0-4): peak amplitude error self-comparison bug.

The old metric compared the GT detector's amplitude at the GT peak against a
*window maximum* of the prediction around the GT peak time, so an identical
trace with adjacent rising peaks could still report a large peak error. The
fix matches predicted/GT events 1-to-1 first and measures both amplitudes with
the same detector rule (trace value at each matched peak minus its own local
baseline minimum), while reporting fixed-reference-time and missed/extra peak
diagnostics to expose matched-only bias.
"""

from __future__ import annotations

import numpy as np

from spur_mpm.v2.metrics.functional import (
    detect_calcium_transients,
    evaluate_single_neuron_traces,
)


def _r3_double_peak_trace() -> np.ndarray:
    """Exact two-rising-peak counterexample from R3_checks.py (line 92-94)."""
    x = np.zeros((1, 40), dtype=np.float64)
    x[0, [12, 14, 15, 16, 17, 18, 19]] = [3.0, 6.0, 8.0, 10.0, 11.0, 12.0, 13.0]
    return x


def _spike_train(centers: list[int], amps: list[float], t_len: int = 120) -> np.ndarray:
    tt = np.arange(t_len, dtype=np.float64)
    x = np.zeros(t_len, dtype=np.float64)
    for c, a in zip(centers, amps):
        dt = tt - c
        x += np.where(dt >= 0, a * np.exp(-dt / 6.0) * (1.0 - np.exp(-dt / 1.0)), 0.0)
    return x[None, :]


def test_1_identical_adjacent_double_peaks_zero_error_and_f1_one():
    """Self-comparison of the R3 double-peak counterexample must give exact zero error."""
    x = _r3_double_peak_trace()
    ev = detect_calcium_transients(x[0])
    assert list(ev["peaks"]) == [12, 19]  # two adjacent rising peaks

    m = evaluate_single_neuron_traces(x, x, match_tol_frames=5)
    assert abs(m["peak_rel_error_mean"]) < 1e-12
    assert abs(m["peak_attenuation_mean"]) < 1e-12
    assert abs(m["peak_rel_error_fixed_ref_time_mean"]) < 1e-12
    assert abs(m["peak_rel_error_all_gt_mean"]) < 1e-12
    assert m["n_peak_matched"] == 2.0
    assert m["n_peak_missed"] == 0.0
    assert m["n_peak_extra"] == 0.0
    assert m["n_peak_skipped_small"] == 0.0
    assert m["event_f1"] == 1.0


def test_2_time_shift_nonzero_error_lag_and_f1_degradation():
    """A shifted prediction increases lag, yields nonzero fixed-time/amplitude error."""
    g = _spike_train([20, 55, 90], [10.0, 12.0, 8.0])
    p = np.zeros_like(g)
    p[0, 3:] = 0.6 * g[0, :-3]  # 3-frame lag + 40% amplitude damping

    # Shift within tolerance: 1-to-1 matched, lag metric grows, matched amplitude
    # error reflects the 40% damping, fixed-reference-time error is much larger.
    m_match = evaluate_single_neuron_traces(p, g, match_tol_frames=3)
    assert m_match["n_peak_matched"] == 3.0
    assert m_match["n_peak_missed"] == 0.0
    assert m_match["n_peak_extra"] == 0.0
    assert np.isclose(m_match["peak_rel_error_mean"], 0.4, atol=1e-8)
    assert np.isclose(m_match["peak_attenuation_mean"], 0.4, atol=1e-8)
    assert np.isclose(m_match["peak_rel_error_fixed_ref_time_mean"], 1.0, atol=1e-8)
    assert m_match["onset_lag_abs_frames"] > 0.0
    assert np.isfinite(m_match["onset_lag_abs_ms"])
    assert np.isclose(m_match["onset_lag_abs_frames"], 3.0, atol=1e-8)

    m_late = evaluate_single_neuron_traces(p, g, match_tol_frames=2)
    assert m_late["onset_lag_abs_frames"] == 0.0  # no matched pairs -> no lag computed
    assert m_late["event_f1"] < m_match["event_f1"]
    assert np.isnan(m_late["peak_rel_error_mean"])  # matched-only primary metric
    assert np.isclose(m_late["peak_rel_error_all_gt_mean"], 1.0, atol=1e-8)

    # A pure time shift (no damping) still increases lag and fixed-time error.
    p_shift = np.zeros_like(g)
    p_shift[0, 2:] = g[0, :-2]
    m_shift = evaluate_single_neuron_traces(p_shift, g, match_tol_frames=3)
    assert np.isclose(m_shift["onset_lag_abs_frames"], 2.0, atol=1e-8)
    assert np.isclose(m_shift["peak_rel_error_fixed_ref_time_mean"], 1.0, atol=1e-8)
    assert np.isfinite(m_shift["onset_lag_abs_ms"])


def test_3_missed_peak_reported_in_all_gt_not_in_matched_primary():
    """Dropping one GT peak gives matched-only error 0, but all-GT error > 0."""
    g = np.zeros((1, 80), dtype=np.float64)
    g[0, [15, 40, 65]] = [10.0, 12.0, 8.0]
    p = g.copy()
    p[0, 40] = 0.0  # drop the middle peak entirely

    m = evaluate_single_neuron_traces(p, g, match_tol_frames=5)
    assert m["n_peak_matched"] == 2.0
    assert m["n_peak_missed"] == 1.0
    assert m["n_peak_extra"] == 0.0
    assert np.isclose(m["peak_rel_error_mean"], 0.0, atol=1e-12)  # matched pairs only
    assert np.isclose(m["peak_rel_error_fixed_ref_time_mean"], 1.0 / 3.0, atol=1e-12)
    assert np.isclose(m["peak_rel_error_all_gt_mean"], 1.0 / 3.0, atol=1e-12)
    assert m["peak_rel_error_all_gt_mean"] > m["peak_rel_error_mean"]
    assert m["event_f1"] < 1.0
    assert np.isclose(m["event_f1"], 0.8, atol=1e-12)


def test_4_extra_peak_lowers_precision_and_is_counted():
    """A spurious predicted peak gives n_peak_extra >= 1 and precision < 1."""
    g = np.zeros((1, 80), dtype=np.float64)
    g[0, 20] = 10.0
    g[0, 55] = 10.0
    p = g.copy()
    p[0, 38] = 10.0  # spurious peak between the two GT peaks

    m = evaluate_single_neuron_traces(p, g, match_tol_frames=5)
    assert m["n_peak_matched"] == 2.0
    assert m["n_peak_missed"] == 0.0
    assert m["n_peak_extra"] >= 1.0
    assert m["event_precision"] < 1.0
    assert np.isclose(m["event_precision"], 2.0 / 3.0, atol=1e-12)
    assert np.isclose(m["event_f1"], 0.8, atol=1e-12)
    assert np.isclose(m["peak_rel_error_mean"], 0.0, atol=1e-12)


def test_5_no_peaks_flat_or_pure_noise_nan_means_zero_counts():
    """Flat / pure-noise traces with no detected peaks return NaN means and zero counts."""
    flat = np.full((1, 60), 2.0, dtype=np.float64)
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=(1, 60))

    for pred, gt in ((flat, flat), (noise, noise), (flat, noise), (noise, flat)):
        assert detect_calcium_transients(gt[0])["peaks"].size == 0
        assert detect_calcium_transients(pred[0])["peaks"].size == 0
        m = evaluate_single_neuron_traces(pred, gt, match_tol_frames=5)
        for key in (
            "peak_rel_error_mean",
            "peak_attenuation_mean",
            "peak_rel_error_fixed_ref_time_mean",
            "peak_rel_error_all_gt_mean",
        ):
            assert np.isnan(m[key])
        for key in ("n_peak_matched", "n_peak_missed", "n_peak_extra", "n_peak_skipped_small"):
            assert m[key] == 0.0


def test_6_dc_offset_robustness_and_positive_attenuation_for_damped_peaks():
    """Damped peaks give positive attenuation, invariant to a common DC offset."""
    g = np.zeros((1, 60), dtype=np.float64)
    g[0, 20] = 10.0
    p = g.copy()
    p[0, 20] = 6.0  # 40% damped

    m0 = evaluate_single_neuron_traces(p, g, match_tol_frames=5)
    m_dc = evaluate_single_neuron_traces(p + 5.0, g + 5.0, match_tol_frames=5)
    assert m0["peak_attenuation_mean"] > 0.0
    assert np.isclose(m0["peak_attenuation_mean"], 0.4, atol=1e-12)
    assert np.isclose(m0["peak_rel_error_mean"], 0.4, atol=1e-12)
    assert np.isclose(m_dc["peak_attenuation_mean"], m0["peak_attenuation_mean"], atol=1e-12)
    assert np.isclose(m_dc["peak_rel_error_mean"], m0["peak_rel_error_mean"], atol=1e-12)
    assert np.isclose(m_dc["event_f1"], m0["event_f1"], atol=1e-12)
    # Perfect prediction self-comparison has zero attenuation.
    m_self = evaluate_single_neuron_traces(g, g, match_tol_frames=5)
    assert abs(m_self["peak_attenuation_mean"]) < 1e-12
    assert abs(m_self["peak_rel_error_mean"]) < 1e-12


def test_7_event_f1_unchanged_on_r3_synthetic_checks():
    """Replicate R3's separate 1-to-1 event matching and confirm event_f1 is unchanged."""
    def _r3_style_f1(p: np.ndarray, g: np.ndarray, tol: int) -> float:
        ev_g = detect_calcium_transients(g[0], z_thresh=3.0, min_distance_frames=5)
        ev_p = detect_calcium_transients(p[0], z_thresh=3.0, min_distance_frames=5)
        used: set[int] = set()
        tp = 0
        for g_pk in ev_g["peaks"]:
            best_pi, best_dist = -1, tol + 1
            for pi, p_pk in enumerate(ev_p["peaks"]):
                if pi in used:
                    continue
                d = abs(int(p_pk) - int(g_pk))
                if d <= tol and d < best_dist:
                    best_dist, best_pi = d, pi
            if best_pi >= 0:
                used.add(best_pi)
                tp += 1
        fn = len(ev_g["peaks"]) - tp
        fp = len(ev_p["peaks"]) - len(used)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Synthetic R3 baseline check: 20 + N(0, 1), +20 every 30 frames.
    y = 20.0 + np.random.default_rng(21).normal(size=1000)
    y[10::30] += 20.0
    cases = {"double": _r3_double_peak_trace()}
    for name, pred in (("identical", y), ("offset_minus18", y - 18), ("offset_minus19", y - 19)):
        from spur_mpm.v2.metrics.functional import compute_dff

        p_dff = compute_dff(pred)[0][None, :]
        g_dff = compute_dff(y)[0][None, :]
        cases[name] = (p_dff, g_dff)
    cases["double"] = (cases["double"], cases["double"])

    for name, (p, g) in cases.items():
        m = evaluate_single_neuron_traces(p, g, match_tol_frames=5)
        expected = _r3_style_f1(p, g, tol=5)
        assert m["event_f1"] > 0.0
        assert np.isclose(m["event_f1"], expected, atol=1e-12), name
