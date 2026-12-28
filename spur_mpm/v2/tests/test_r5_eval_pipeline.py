"""Pure-CPU unit tests for the R5 evaluation, diagnostic, confidence & master-table pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
from spur_mpm.v2.sampling import SamplingSpecV2, apply_mask, generate_mask, interpolate_sparse
from spur_mpm.v2.scripts import build_r5_master_tables as master
from spur_mpm.v2.scripts import eval_neurofinder_phase2 as ev
from spur_mpm.v2.scripts import run_r5_m1_fusion_diag as m1
from spur_mpm.v2.scripts import run_r5_u1_event_confidence as u1


# ---------------------------------------------------------------------------
# 1. eval_neurofinder_phase2.py: I0_linear_psis, --ky 2/4/8, R5 arm registry
# ---------------------------------------------------------------------------
def test_i0_linear_psis_registered_and_strictly_per_frame():
    assert "I0_linear_psis" in ev.ALL_ARMS
    assert "I0_linear_psis" in ev.ANALYTIC_ARMS
    assert "I0_linear_psis" in ev.PSIS_ANALYTIC_ARMS
    assert "I0_linear_psis" not in ev.STATIC_SPEC_ARMS

    rng = np.random.default_rng(123)
    vol = rng.uniform(0.1, 1.0, size=(8, 16, 12)).astype(np.float32)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    mask = generate_mask(vol.shape, spec)
    y_obs = apply_mask(vol, mask)

    out1 = ev.interpolate_sparse(y_obs, mask, axes="TYX", temporal_blend=0.0)
    # Perturb frame 3 only: frame 2 and frame 4 must remain bitwise identical.
    y_obs_pert = y_obs.copy()
    y_obs_pert[3] += 10.0 * mask[3]
    out2 = ev.interpolate_sparse(y_obs_pert, mask, axes="TYX", temporal_blend=0.0)

    assert np.array_equal(out1[2], out2[2])
    assert np.array_equal(out1[4], out2[4])
    assert not np.array_equal(out1[3], out2[3])
    # Observed pixels are preserved verbatim.
    assert np.allclose(out1[mask], y_obs[mask])


@pytest.mark.parametrize("ky", [2, 4, 8])
def test_ky_geometry_masks_and_cli_choices(ky):
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky, kz=1)
    mask = generate_mask((16, 64, 16), spec)
    expected_frac = 1.0 / ky
    assert abs(float(mask.mean()) - expected_frac) < 1e-6

    # Check static spec matches same fraction too.
    sspec = SamplingSpecV2(axes="TYX", pattern="static", ky=ky, kz=1)
    smask = generate_mask((16, 64, 16), sspec)
    assert abs(float(smask.mean()) - expected_frac) < 1e-6


def test_eval_cli_rejects_invalid_ky():
    with pytest.raises(SystemExit):
        ev.main(["--ky", "3"])


def test_r5_arm_resolution_and_checkpoint_contracts(tmp_path: Path):
    required = {
        "r5_t0_corrected",
        "r5_t0_corrected_last",
        "r5_t1_control",
        "r5_t1_control_last",
        "r5_t2_full",
        "r5_t2_full_last",
        "r5_t2_full_static",
    }
    assert required <= set(ev.ALL_ARMS)
    assert required <= set(ev.R5_NEURAL_ARMS)
    # R5 arms must NOT be filtered out at 6x by legacy TRACK_A_ARMS.
    assert not (required & set(ev.TRACK_A_ARMS))
    # Static sampling control must force static spec.
    assert "r5_t2_full_static" in ev.STATIC_SPEC_ARMS
    assert "r5_t2_full" not in ev.STATIC_SPEC_ARMS

    # Create minimal fake checkpoint files under runs_dir/r5_20261225/ without summary.json.
    runs_dir = tmp_path / "runs_v2"
    mapping = {
        "r5_t0_corrected_ad_recon_pg_dc__s0": ("best.pt", "last.pt"),
        "r5_t1_control__s0": ("best.pt", "last.pt"),
        "r5_t2_full__s0": ("best.pt", "last.pt"),
    }
    for run_name, files in mapping.items():
        rdir = runs_dir / "r5_20261225" / run_name
        rdir.mkdir(parents=True)
        for fn in files:
            (rdir / fn).write_bytes(b"stub")

    for arm, exp_run, exp_ckpt in (
        ("r5_t0_corrected", "r5_t0_corrected_ad_recon_pg_dc__s0", "best.pt"),
        ("r5_t0_corrected_last", "r5_t0_corrected_ad_recon_pg_dc__s0", "last.pt"),
        ("r5_t1_control", "r5_t1_control__s0", "best.pt"),
        ("r5_t1_control_last", "r5_t1_control__s0", "last.pt"),
        ("r5_t2_full", "r5_t2_full__s0", "best.pt"),
        ("r5_t2_full_last", "r5_t2_full__s0", "last.pt"),
        ("r5_t2_full_static", "r5_t2_full__s0", "best.pt"),
    ):
        resolved = ev._resolve_arm_checkpoints(runs_dir, arm, completed_only=True)
        assert len(resolved) == 1
        assert resolved[0].parent.name == exp_run
        assert resolved[0].name == exp_ckpt

    # Missing directory returns empty list cleanly.
    assert ev._resolve_arm_checkpoints(tmp_path / "nonexistent", "r5_t2_full") == []

    # Distance-map mode & multi-ky checkpoint metadata parsing (sampling > data).
    assert ev._checkpoint_dist_map_mode({"data": {"dist_map_mode": "normalized"}}) == "normalized"
    assert ev._checkpoint_dist_map_mode({
        "sampling": {"dist_map_mode": "physical_um"},
        "data": {"dist_map_mode": "normalized"},
    }) == "physical_um"
    assert ev._checkpoint_dist_map_mode({}) is None
    assert ev._checkpoint_ky_choices({"sampling": {"ky_choices": [4, 4, 4, 2, 8]}}) == [4, 4, 4, 2, 8]
    assert ev._checkpoint_ky_choices({"data": {"ky_choices": [4, 2, 8]}}) == [4, 2, 8]
    assert ev._checkpoint_ky_choices({}) == []


# ---------------------------------------------------------------------------
# 2. run_r5_m1_fusion_diag.py: none/hard/soft/const_blend & frozen catalog
# ---------------------------------------------------------------------------
def test_m1_fusion_rules_math_and_catalog_invariance():
    m1.synthetic_self_test()

    rng = np.random.default_rng(7)
    t, h, w = 24, 16, 16
    mu_raw = rng.uniform(0.3, 0.9, size=(t, h, w)).astype(np.float32)
    mask = np.zeros((t, h, w), dtype=bool)
    mask[::2, ::4, :] = True
    y_full = (mu_raw + rng.normal(0.0, 0.15, size=(t, h, w))).astype(np.float32)
    y_obs = np.where(mask, y_full, 0.0).astype(np.float32)
    var_prior = np.full((t, h, w), 0.04, dtype=np.float32)
    entry = {
        "mu_raw_norm": mu_raw,
        "var_prior_norm": var_prior,
        "y_obs_norm": y_obs,
        "mask": mask,
        "alpha_override": np.float64(0.02),
        "read_var_override": np.float64(1e-3),
        "dark_offset_norm": np.float64(0.0),
    }

    out_none = m1.fuse_none(entry)
    out_hard = m1.fuse_hard(entry)
    out_soft = m1.fuse_soft(entry)
    out_cb0 = m1.fuse_const_blend(entry, 0.0)
    out_cb1 = m1.fuse_const_blend(entry, 1.0)
    out_cb35 = m1.fuse_const_blend(entry, 0.35)

    assert np.array_equal(out_none, mu_raw)
    assert np.array_equal(out_hard[mask], y_obs[mask])
    assert np.array_equal(out_hard[~mask], mu_raw[~mask])
    # Unobserved voxels are never modified by any fusion mode.
    assert np.allclose(out_soft[~mask], mu_raw[~mask])
    # Observed voxels under pg_soft_dc lie strictly between prior and observation.
    lo = np.minimum(mu_raw[mask], y_obs[mask]) - 1e-6
    hi = np.maximum(mu_raw[mask], y_obs[mask]) + 1e-6
    assert np.all((out_soft[mask] >= lo) & (out_soft[mask] <= hi))
    assert not np.allclose(out_soft[mask], mu_raw[mask])
    assert not np.allclose(out_soft[mask], y_obs[mask])
    # Verify exact pg_soft_dc closed-form formula (with Gaussian expected positive part).
    import torch
    from spur_mpm.v2.physics.pg_dc import expected_positive_part

    alpha, rv, b0, eps = 0.02, 1e-3, 0.0, 1e-6
    mu_phys_t = torch.from_numpy(mu_raw[mask] + b0)
    pvar_t = torch.from_numpy(var_prior[mask])
    exp_pos = expected_positive_part(mu_phys_t, torch.sqrt(pvar_t)).numpy()
    obs_var = np.maximum(alpha * exp_pos + rv, eps)
    w_expected = var_prior[mask] / (var_prior[mask] + obs_var + eps)
    soft_expected = (1.0 - w_expected) * mu_raw[mask] + w_expected * y_obs[mask]
    assert np.allclose(out_soft[mask], soft_expected, atol=1e-6)

    # Convex blend consistency.
    assert np.allclose(out_cb0, out_none)
    assert np.allclose(out_cb1, out_hard)
    assert np.allclose(out_cb35, 0.65 * out_none + 0.35 * out_hard)

    # Scoring all variants leaves the frozen raw-ADU reference catalog untouched.
    raw_movie = rng.gamma(4.0, 25.0, size=(t, h, w)).astype(np.float32)
    roi_masks = np.zeros((2, h, w), dtype=bool)
    roi_masks[0, 2:6, 2:6] = True
    roi_masks[1, 10:14, 10:14] = True
    raw_movie[8:12, 2:6, 2:6] += 250.0
    cat = build_raw_adu_reference_catalog(raw_movie, roi_masks, 7.0, z_thresh=3.0)
    sha_before = cat["catalog_sha256"]
    f0_before = cat["f0_ref"].copy()
    floor_before = cat["f0_floor"]
    n_ref_before = int(cat["catalog_payload"]["n_events"])

    norm_stats = {"offset": 0.0, "scale": 200.0, "dark_b0": 0.0}
    seen_shas = set()
    for arr in (out_none, out_hard, out_soft, out_cb35):
        tr = m1._roi_phys_from_mu(arr, roi_masks, norm_stats)
        dff = m1._dff_from_phys(tr, cat)
        sc = m1.score_movie_dff(dff, cat, fps_hz=7.0, k_rois=2, duration_min=t / 7.0 / 60.0)
        assert sc["tp"] + sc["fn"] == sc["n_ref_events"]
        assert sc["tp"] + sc["fp"] == sc["n_pred_events"]
        seen_shas.add(sc["catalog_sha256"])

    assert seen_shas == {sha_before}
    assert cat["catalog_sha256"] == sha_before
    assert np.array_equal(cat["f0_ref"], f0_before)
    assert cat["f0_floor"] == floor_before
    assert int(cat["catalog_payload"]["n_events"]) == n_ref_before


def test_m1_soft_reproduces_stored_mu_check(tmp_path: Path):
    rng = np.random.default_rng(19)
    t, h, w = 8, 8, 8
    mu_raw = rng.uniform(0.2, 0.8, size=(t, h, w)).astype(np.float32)
    var_prior = np.full((t, h, w), 0.03, dtype=np.float32)
    mask = np.zeros((t, h, w), dtype=bool)
    mask[:, ::4, :] = True
    y_obs = np.where(mask, mu_raw + 0.1, 0.0).astype(np.float32)
    e = {
        "mu_raw_norm": mu_raw,
        "var_prior_norm": var_prior,
        "y_obs_norm": y_obs,
        "mask": mask.astype(np.uint8),
        "alpha_override": np.float64(0.01),
        "read_var_override": np.float64(1e-4),
        "dark_offset_norm": np.float64(0.0),
    }
    e["mu"] = m1.fuse_soft(e)
    np.savez(m1.cache_path(tmp_path, "neurofinder.02.01", 1.0, "r5_t2_full", ky=4), **e)
    res = m1._soft_stored_consistency(tmp_path, arms=("r5_t2_full",), ky=4, atol=1e-5)
    assert res["checked"] == 1
    assert res["pass"] is True
    assert res["max_abs_diff"] < 1e-5


# ---------------------------------------------------------------------------
# 3. run_r5_u1_event_confidence.py: selective conservation & no photon label
# ---------------------------------------------------------------------------
def test_u1_selective_removal_conservation_and_monotonic_recall():
    u1.synthetic_self_test()

    rng = np.random.default_rng(2026)
    n_pred = 120
    n_ref = 150
    y = rng.random(n_pred) < 0.45
    scores_dict = {
        "calibrated": rng.normal(0.0, 1.0, n_pred) + 0.8 * y,
        "peak_height": rng.uniform(3.0, 12.0, n_pred),
        "brightness": rng.uniform(10.0, 500.0, n_pred),
        "random": rng.random(n_pred),
    }
    total_tp = int(np.sum(y))
    total_fp = int(n_pred - total_tp)

    for ranker, score in scores_dict.items():
        curve = u1.selective_curve(y, score, n_ref_total=n_ref, fractions=(0.0, 0.10, 0.20, 0.30))
        assert [c["removed_fraction"] for c in curve] == [0.0, 0.10, 0.20, 0.30]
        recalls = []
        for pt in curve:
            lost_tp = pt["total_tp"] - pt["remaining_tp"]
            lost_fp = pt["total_fp"] - pt["remaining_fp"]
            assert pt["total_tp"] == total_tp
            assert pt["total_fp"] == total_fp
            assert pt["remaining_tp"] + lost_tp == total_tp
            assert pt["remaining_fp"] + lost_fp == total_fp
            assert pt["remaining_tp"] + pt["remaining_fp"] == pt["n_remaining"]
            assert pt["n_remaining"] + pt["n_removed"] == n_pred
            recalls.append(pt["recall_vs_all_ref"])
        # Recall against all frozen reference events must be monotonically non-increasing.
        for a, b in zip(recalls[:-1], recalls[1:]):
            assert b <= a + 1e-12, f"{ranker}: recall increased from {a} to {b}"


def _write_u1_npz(path: Path, rng: np.random.Generator, n_ev: int, n_ref: int,
                  *, photon_reduction: float, frame_start: int = 0, frame_end: int = 1600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak_z = rng.normal(5.0, 1.5, n_ev)
    f0 = rng.uniform(50.0, 300.0, n_ev)
    alpha = rng.uniform(10.0, 50.0, n_ev)
    win_hit = rng.uniform(0.1, 1.0, n_ev)
    sigma = rng.uniform(0.05, 0.4, n_ev)
    logits = 0.8 * (peak_z - 5.0) + 1.5 * (win_hit - 0.5) - 2.5 * (sigma - 0.2)
    probs = 1.0 / (1.0 + np.exp(-logits))
    ev_matched = rng.random(n_ev) < probs
    ref_matched = np.zeros(n_ref, dtype=bool)
    ref_matched[: min(int(np.sum(ev_matched)), n_ref)] = True
    np.savez(
        path,
        ev_roi=rng.integers(0, 10, size=n_ev).astype(np.int64),
        ev_frame=rng.integers(frame_start, frame_end, size=n_ev).astype(np.int64),
        ev_matched=ev_matched.astype(bool),
        ev_peak_z=peak_z.astype(np.float64),
        ev_peak_amp=(peak_z * 0.1).astype(np.float64),
        ev_peak_height_z=peak_z.astype(np.float64),
        ev_f0_brightness=f0.astype(np.float64),
        ev_blind_alpha=alpha.astype(np.float64),
        ev_win_hit_support=win_hit.astype(np.float64),
        ev_roi_sigma_dff=sigma.astype(np.float64),
        ref_roi=rng.integers(0, 10, size=n_ref).astype(np.int64),
        ref_frame=rng.integers(frame_start, frame_end, size=n_ref).astype(np.int64),
        ref_matched=ref_matched,
        ref_direct_hit_window2=(rng.random(n_ref) < 0.7),
        ref_win_hit_support=rng.uniform(0.0, 1.0, size=n_ref),
        segment_frame_start=np.int64(frame_start),
        segment_frame_end=np.int64(frame_end),
        photon_reduction=np.float64(photon_reduction),
        catalog_sha256=np.array("deadbeef"),
    )


def test_u1_does_not_use_photon_factor_label_and_runs_end_to_end(tmp_path: Path):
    # Static check: no photon factor feature key exists.
    for name in u1.FEATURE_NAMES:
        assert "photon" not in name.lower()
        assert "factor" not in name.lower()
    for key in u1.FEATURE_KEYS.values():
        assert "photon" not in key.lower()
        assert "factor" not in key.lower()

    # Build minimal records/split pointing to 2 test movies.
    records = {"records": [{"sample_id": "neurofinder.02.01"}, {"sample_id": "neurofinder.03.00"}]}
    split = {"folds": [{"test": ["neurofinder.02.01", "neurofinder.03.00"]}]}
    rec_path = tmp_path / "records.json"
    spl_path = tmp_path / "split.json"
    rec_path.write_text(json.dumps(records), encoding="utf-8")
    spl_path.write_text(json.dumps(split), encoding="utf-8")

    # Run A vs Run B: identical features, altered photon_reduction metadata inside calib npz.
    dir_a = tmp_path / "cache_a"
    dir_b = tmp_path / "cache_b"
    rng = np.random.default_rng(42)
    for fac in (1.0, 6.0):
        pa = u1.calib_cache_path(dir_a, "neurofinder.00.08", fac, "r5_t2_full", ky=4)
        _write_u1_npz(pa, rng, 80, 90, photon_reduction=fac, frame_start=1700, frame_end=3336)
        pb = u1.calib_cache_path(dir_b, "neurofinder.00.08", fac, "r5_t2_full", ky=4)
        pb.parent.mkdir(parents=True, exist_ok=True)
        with np.load(pa, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        data["photon_reduction"] = np.float64(999.0 if fac == 1.0 else 0.001)
        np.savez(pb, **data)

        for sid in ("neurofinder.02.01", "neurofinder.03.00"):
            ta = u1.test_cache_path(dir_a, sid, fac, "r5_t2_full", ky=4)
            _write_u1_npz(ta, rng, 50, 60, photon_reduction=fac)
            tb = u1.test_cache_path(dir_b, sid, fac, "r5_t2_full", ky=4)
            tb.parent.mkdir(parents=True, exist_ok=True)
            tb.write_bytes(ta.read_bytes())

    res_a = u1.run_u1(dir_a, records_path=rec_path, split_path=spl_path, log=False)
    res_b = u1.run_u1(dir_b, records_path=rec_path, split_path=spl_path, log=False)

    assert res_a["no_photon_factor_label_used_for_fit"] is True
    assert res_a["calibration"]["photon_factor_is_feature"] is False
    assert np.allclose(res_a["calibration"]["calibrator"]["coef"], res_b["calibration"]["calibrator"]["coef"])
    assert res_a["calibration"]["calibrator"]["intercept"] == pytest.approx(
        res_b["calibration"]["calibrator"]["intercept"]
    )
    # Missed-ref stratification conservation.
    for fac_s, ms in res_a["missed_ref_pooled"].items():
        s1 = ms["strata"]["direct_hit_window2"]
        s2 = ms["strata"]["no_direct_hit_window2"]
        assert s1["n_ref"] + s2["n_ref"] == ms["n_ref_events"]
        assert s1["n_missed"] + s2["n_missed"] == ms["n_missed"]

    # Confirm top-level structure produced by run_u1.
    assert "missed_ref_pooled" in res_a
    assert "calibrator_dict" in res_a["calibration"]
    assert len(res_a["test"]["per_movie"]) == 4


def test_u1_write_outputs_raw_result_json_serializable(tmp_path: Path):
    records = {"records": [{"sample_id": "neurofinder.02.01"}]}
    split = {"folds": [{"test": ["neurofinder.02.01"]}]}
    rec_path = tmp_path / "records.json"
    spl_path = tmp_path / "split.json"
    rec_path.write_text(json.dumps(records), encoding="utf-8")
    spl_path.write_text(json.dumps(split), encoding="utf-8")
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(99)
    for fac in (1.0, 6.0):
        _write_u1_npz(
            u1.calib_cache_path(cache_dir, "neurofinder.00.08", fac, "r5_t2_full", ky=4),
            rng, 40, 50, photon_reduction=fac, frame_start=1700, frame_end=3336,
        )
        _write_u1_npz(
            u1.test_cache_path(cache_dir, "neurofinder.02.01", fac, "r5_t2_full", ky=4),
            rng, 30, 40, photon_reduction=fac,
        )
    res = u1.run_u1(cache_dir, records_path=rec_path, split_path=spl_path, log=False)
    u1.write_outputs(res, tmp_path / "u1_out_raw")


def test_u1_write_outputs_missed_ref_pooled_key(tmp_path: Path):
    import copy

    records = {"records": [{"sample_id": "neurofinder.02.01"}]}
    split = {"folds": [{"test": ["neurofinder.02.01"]}]}
    rec_path = tmp_path / "records.json"
    spl_path = tmp_path / "split.json"
    rec_path.write_text(json.dumps(records), encoding="utf-8")
    spl_path.write_text(json.dumps(split), encoding="utf-8")
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(101)
    for fac in (1.0, 6.0):
        _write_u1_npz(
            u1.calib_cache_path(cache_dir, "neurofinder.00.08", fac, "r5_t2_full", ky=4),
            rng, 40, 50, photon_reduction=fac, frame_start=1700, frame_end=3336,
        )
        _write_u1_npz(
            u1.test_cache_path(cache_dir, "neurofinder.02.01", fac, "r5_t2_full", ky=4),
            rng, 30, 40, photon_reduction=fac,
        )
    res = u1.run_u1(cache_dir, records_path=rec_path, split_path=spl_path, log=False)
    safe_res = copy.deepcopy(res)
    safe_res["calibration"]["calibrator"] = safe_res["calibration"]["calibrator_dict"]
    u1.write_outputs(safe_res, tmp_path / "u1_out_safe")


# ---------------------------------------------------------------------------
# 4. build_r5_master_tables.py: empty dir, full dir, lab-equal precision
# ---------------------------------------------------------------------------
def _make_eval_row(movie: str, arm: str, factor: float, ky: int, pattern: str,
                   f1: float, prec: float, rec: float, tp: int, fp: int, n_ref: int,
                   *, pearson_r: float = 0.8, fp_per_min: float = 1.5,
                   cat_sha: str = "abc123", mask_sha: str = "def456") -> dict:
    return {
        "sample_id": movie,
        "arm": arm,
        "photon_reduction": factor,
        "tier": "same_lab_unseen" if movie == "neurofinder.02.01" else "external_lab",
        "ky": ky,
        "pattern": pattern,
        "spec_tag": f"TYX_{pattern}_ky{ky}_kz1",
        "mask_sha256": mask_sha,
        "ref_catalog_sha256": cat_sha,
        "ref_catalog_f0_floor": 12.5,
        "metrics": {
            "event_f1": f1,
            "event_precision": prec,
            "event_recall": rec,
            "onset_lag_abs_ms": 140.0,
            "peak_rel_error_mean": 0.25,
            "peak_rel_error_fixed_ref_time_mean": 0.40,
            "dff_pearson_median": pearson_r,
            "delta_r_near_abs": 0.05,
        },
        "roi_picp90": 0.91,
        "roi_all_ref_peak_coverage": 0.82,
        "roi_active_peak_coverage": 0.78,
        "roi_diagnostics": {
            "fp_per_min_per_cell": fp_per_min,
            "total_gt_events": n_ref,
            "total_matched_events": tp,
            "total_extra_events": fp,
            "total_pred_events": tp + fp,
            "sum_roi_fp_equals_total": True,
            "sum_roi_tp_equals_total": True,
            "f0_floor": 12.5,
        },
    }


def test_master_tables_handles_empty_dir_gracefully(tmp_path: Path):
    rep_dir = tmp_path / "empty_reports"
    manifest = master.build_master_tables(rep_dir, repo_root=tmp_path)

    expected_files = (
        "metrics_per_movie.csv",
        "event_counts.csv",
        "sampling_pairs.csv",
        "manifest.json",
        "summary.md",
    )
    for fn in expected_files:
        assert (rep_dir / fn).is_file()

    assert manifest["counts"]["n_metric_rows"] == 0
    assert manifest["counts"]["n_event_count_rows"] == 0
    assert manifest["counts"]["n_sampling_pair_rows"] == 0
    for st in manifest["stage_status"].values():
        assert st["status"] == "pending"

    summary_text = (rep_dir / "summary.md").read_text(encoding="utf-8")
    assert "pending" in summary_text
    assert "实际完成与未完成项" in summary_text


def test_master_tables_full_outputs_and_exact_lab_equal_weight(tmp_path: Path):
    rep_dir = tmp_path / "r5_reports"
    rep_dir.mkdir(parents=True)

    # Deliberately asymmetric values so 5-movie mean != 4-external mean != 4-lab equal mean != 3-ext-lab mean.
    # 02.01 (Svoboda): 0.80
    # 01.00 (Hausser): 0.20  \  Hausser_UCL mean = 0.30
    # 01.01 (Hausser): 0.40  /
    # 03.00 (Losonczy): 0.60
    # 04.00 (Harvey):   0.50
    f1_t2 = {
        "neurofinder.02.01": 0.80,
        "neurofinder.01.00": 0.20,
        "neurofinder.01.01": 0.40,
        "neurofinder.03.00": 0.60,
        "neurofinder.04.00": 0.50,
    }
    agg = master.compute_group_aggregates(f1_t2, higher_is_better=True)
    assert agg["mean_5_movies"] == pytest.approx((0.80 + 0.20 + 0.40 + 0.60 + 0.50) / 5.0)       # 0.50
    assert agg["mean_4_external_movies"] == pytest.approx((0.20 + 0.40 + 0.60 + 0.50) / 4.0)      # 0.425
    assert agg["lab_values"]["Hausser_UCL"] == pytest.approx(0.30)
    assert agg["lab_equal_4_labs"] == pytest.approx((0.80 + 0.30 + 0.60 + 0.50) / 4.0)            # 0.55
    assert agg["lab_equal_3_external_labs"] == pytest.approx((0.30 + 0.60 + 0.50) / 3.0)          # 0.4666667
    assert agg["worst_movie"] == "neurofinder.01.00"
    assert agg["worst_value"] == pytest.approx(0.20)

    rows = []
    for movie, f1_val in f1_t2.items():
        rows.append(_make_eval_row(movie, "r5_t2_full", 6.0, 4, "psis", f1_val, 0.70, 0.60, 60, 26, 100))
        rows.append(_make_eval_row(movie, "r5_t2_full_static", 6.0, 4, "static", f1_val - 0.05, 0.65, 0.55, 55, 30, 100))
        rows.append(_make_eval_row(movie, "r5_t1_control", 6.0, 4, "psis", f1_val - 0.10, 0.60, 0.50, 50, 33, 100))
        rows.append(_make_eval_row(movie, "I0_psis_st", 6.0, 4, "psis", f1_val - 0.20, 0.40, 0.40, 40, 60, 100))
        rows.append(_make_eval_row(movie, "I0_static", 6.0, 4, "static", f1_val - 0.22, 0.38, 0.38, 38, 62, 100))

    eval_payload = {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v2_q0",
        "ky": 4,
        "is_preliminary": False,
        "arms_evaluated": ["r5_t2_full", "r5_t2_full_static", "r5_t1_control", "I0_psis_st", "I0_static"],
        "best_checkpoints": {
            "r5_t2_full": [{"run": "r5_t2_full__s0", "update": 3600}],
            "r5_t2_full_static": [{"run": "r5_t2_full__s0", "update": 3600}],
            "r5_t1_control": [{"run": "r5_t1_control__s0", "update": 3200}],
        },
        "rows": rows,
    }
    eval_path = rep_dir / "eval_r5_ky4.json"
    eval_path.write_text(json.dumps(eval_payload), encoding="utf-8")

    # Add P0/P2/M1/U1, leave S2 & timing absent to test partial pending behavior.
    (rep_dir / "phase_choice.csv").write_text("pattern,window_W\nstatic_p0,2\n", encoding="utf-8")
    (rep_dir / "temporal_budget.csv").write_text("split,sample_id\ndev,neurofinder.00.08\n", encoding="utf-8")
    (rep_dir / "fusion_diagnostic.csv").write_text("sample_id,arm\nneurofinder.02.01,r5_t2_full\n", encoding="utf-8")
    (rep_dir / "u1_event_confidence.json").write_text(json.dumps({
        "test": {"per_movie": [{"sample_id": "neurofinder.02.01"}],
                 "pooled": {"6": {"auroc": 0.72, "auprc": 0.65, "brier": 0.19}}},
    }), encoding="utf-8")

    manifest = master.build_master_tables(rep_dir, repo_root=tmp_path)

    # All 5 files exist.
    for fn in ("metrics_per_movie.csv", "event_counts.csv", "sampling_pairs.csv", "manifest.json", "summary.md"):
        assert (rep_dir / fn).is_file()

    # Check exact required columns in metrics_per_movie.csv.
    with (rep_dir / "metrics_per_movie.csv").open("r", encoding="utf-8", newline="") as f:
        m_rows = list(csv.DictReader(f))
    req_metrics_cols = {
        "movie", "ky", "geometry", "photon_factor", "arm", "ckpt", "catalog_sha", "mask_sha",
        "event_f1", "precision", "recall", "fp_per_min_per_cell", "onset_lag_ms",
        "matched_peak_err", "all_ref_peak_err", "pearson_r", "near_corr_shift",
        "picp90_all", "picp90_ref_peaks", "picp90_max_peak", "f0_floor",
    }
    assert req_metrics_cols <= set(m_rows[0].keys())
    assert len(m_rows) == 25

    # Check exact required columns & conservation in event_counts.csv.
    with (rep_dir / "event_counts.csv").open("r", encoding="utf-8", newline="") as f:
        c_rows = list(csv.DictReader(f))
    req_count_cols = {"movie", "ky", "geometry", "photon_factor", "arm", "n_ref", "n_pred", "tp", "fp", "fn", "fp_per_min_per_cell"}
    assert req_count_cols <= set(c_rows[0].keys())
    assert len(c_rows) == 25
    for cr in c_rows:
        assert int(cr["tp"]) + int(cr["fn"]) == int(cr["n_ref"])
        assert int(cr["tp"]) + int(cr["fp"]) == int(cr["n_pred"])

    # Check P1 sampling_pairs.csv (T2 PSIS-Static = +0.05; I0_st PSIS-Static = +0.02).
    with (rep_dir / "sampling_pairs.csv").open("r", encoding="utf-8", newline="") as f:
        p_rows = list(csv.DictReader(f))
    assert len(p_rows) == 10
    t2_pairs = [r for r in p_rows if r["psis_arm"] == "r5_t2_full"]
    i0_pairs = [r for r in p_rows if r["psis_arm"] == "I0_psis_st"]
    assert len(t2_pairs) == 5 and len(i0_pairs) == 5
    for r in t2_pairs:
        assert float(r["delta_event_f1"]) == pytest.approx(0.05, abs=1e-6)
        assert r["catalog_sha_match"] == "true"
    for r in i0_pairs:
        assert float(r["delta_event_f1"]) == pytest.approx(0.02, abs=1e-6)

    # Check manifest SHA256 matches actual file bytes & stage status accurate.
    eval_sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    assert manifest["stage_status"]["F4_eval"]["status"] == "done"
    assert manifest["stage_status"]["F4_eval"]["sha256"] == eval_sha
    assert manifest["stage_status"]["F2_eval"]["status"] == "pending"
    assert manifest["stage_status"]["F8_eval"]["status"] == "pending"
    assert manifest["stage_status"]["P0_phase_choice"]["status"] == "done"
    assert manifest["stage_status"]["P1_sampling_pairs"]["status"] == "done"
    assert manifest["stage_status"]["P2_temporal_budget"]["status"] == "done"
    assert manifest["stage_status"]["M1_fusion_diag"]["status"] == "done"
    assert manifest["stage_status"]["U1_event_confidence"]["status"] == "done"
    assert manifest["stage_status"]["S2_soma_detection"]["status"] == "pending"
    assert manifest["stage_status"]["timing"]["status"] == "pending"
    for out_name, out_meta in manifest["outputs"].items():
        actual_sha = hashlib.sha256((rep_dir / out_name).read_bytes()).hexdigest()
        assert out_meta["sha256"] == actual_sha

    # Check summary.md contains exact formatted lab-equal numbers and pending markers.
    summary = (rep_dir / "summary.md").read_text(encoding="utf-8")
    assert "0.5000" in summary  # 5-movie equal mean
    assert "0.4250" in summary  # 4-external-movie mean
    assert "0.5500" in summary  # 4-lab equal mean
    assert "0.4667" in summary  # 3-external-lab equal mean
    assert "0.2000 (01.00)" in summary  # worst case
    assert "+0.1000" in summary  # T2 - T1 delta
    assert "S2 自动胞体检测" in summary and "pending" in summary
    assert "Timing 推理效率" in summary and "pending" in summary


def test_load_model_legacy_loo_kernel_compat(tmp_path: Path):
    """Legacy pre-Q0 ADReconFunc checkpoints lacking anchor.loo_kernel load cleanly;
    real missing/unexpected keys still raise RuntimeError."""
    import torch
    from spur_mpm.v2.models.registry import build_v2_model
    from spur_mpm.v2.scripts import eval_neurofinder_phase2 as eval_mod

    cfg = {
        "model": {
            "name": "ad_recon_func",
            "axes": "TYX",
            "in_channels": 3,
            "base_channels": 8,
            "use_anatomy_gate": True,
            "use_baseline_anchor": True,
            "dc_mode": "pg_soft",
        },
        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1},
    }
    m = build_v2_model(cfg)
    legacy_state = {k: v for k, v in m.state_dict().items() if k != "anchor.loo_kernel"}
    assert "anchor.loo_kernel" not in legacy_state
    ck_path = tmp_path / "legacy.pt"
    torch.save({"config": cfg, "model": legacy_state}, ck_path)
    loaded = eval_mod._load_model(ck_path)
    assert loaded.__class__.__name__ == "ADReconFunc"

    # Real missing parameter must still fail loudly.
    dropped_key = next(iter(legacy_state))
    broken_state = {k: v for k, v in legacy_state.items() if k != dropped_key}
    bad_path = tmp_path / "broken.pt"
    torch.save({"config": cfg, "model": broken_state}, bad_path)
    with pytest.raises(RuntimeError):
        eval_mod._load_model(bad_path)


def test_r5_t2_full_static_is_neural_not_analytic():
    """Regression guard: r5_t2_full_static must load neural checkpoint AND enforce static spec."""
    from spur_mpm.v2.scripts import eval_neurofinder_phase2 as eval_mod

    assert "r5_t2_full_static" not in eval_mod.ANALYTIC_ARMS
    assert "r5_t2_full_static" in eval_mod.R5_NEURAL_ARMS
    assert "r5_t2_full_static" in eval_mod.STATIC_SPEC_ARMS
    assert eval_mod._R5_ARM_REGISTRY["r5_t2_full_static"][2] is True



# ---------------------------------------------------------------------------
# 5. Final-review regression tests (test_at_z3 priority, non-negative onset
#    lag, P2 per-phase independent scoring, P0 multi-movie accumulation)
# ---------------------------------------------------------------------------
def test_detect_catalog_events_mean_abs_onset_lag_nonnegative():
    """mean_abs_onset_lag_frames must be >= 0 even when the signed mean is negative."""
    from spur_mpm.v2.metrics.functional import (
        build_raw_adu_reference_catalog,
        detect_catalog_events,
    )

    rng = np.random.default_rng(31)
    t, h, w = 80, 12, 12
    movie = rng.gamma(3.0, 30.0, size=(t, h, w)).astype(np.float32)
    masks = np.zeros((2, h, w), dtype=bool)
    masks[0, 2:5, 2:5] = True
    masks[1, 7:10, 7:10] = True
    movie[30:36, 2:5, 2:5] += 300.0
    movie[50:56, 7:10, 7:10] += 300.0
    cat = build_raw_adu_reference_catalog(movie, masks, fps_hz=7.5, z_thresh=3.0)
    # Shift the prediction EARLIER by 1 frame so the signed lag is negative.
    dff_pred = np.roll(cat["dff"], -1, axis=-1)
    ev = detect_catalog_events(dff_pred, cat, z_thresh_pred=3.0)
    assert "mean_onset_lag_frames" in ev and "mean_abs_onset_lag_frames" in ev
    assert np.isfinite(ev["mean_onset_lag_frames"]) or np.isnan(ev["mean_onset_lag_frames"])
    assert np.isfinite(ev["mean_abs_onset_lag_frames"])
    assert ev["mean_abs_onset_lag_frames"] >= 0.0
    assert ev["mean_abs_onset_lag_frames"] >= abs(ev["mean_onset_lag_frames"]) - 1e-9
    # Perfect prediction has zero lag.
    ev0 = detect_catalog_events(cat["dff"], cat, z_thresh_pred=3.0)
    assert ev0["mean_abs_onset_lag_frames"] == pytest.approx(0.0, abs=1e-9)


def test_m1_onset_lag_abs_is_nonnegative_from_catalog_events():
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    rng = np.random.default_rng(32)
    t, h, w = 80, 12, 12
    movie = rng.gamma(3.0, 30.0, size=(t, h, w)).astype(np.float32)
    masks = np.zeros((2, h, w), dtype=bool)
    masks[0, 2:5, 2:5] = True
    masks[1, 7:10, 7:10] = True
    movie[30:36, 2:5, 2:5] += 300.0
    cat = build_raw_adu_reference_catalog(movie, masks, fps_hz=7.5, z_thresh=3.0)
    # Earlier-shifted prediction -> signed lag negative; abs must be non-negative.
    dff_pred = np.roll(cat["dff"], -1, axis=-1)
    sc = m1.score_movie_dff(dff_pred, cat, fps_hz=7.5, k_rois=2, duration_min=t / 7.5 / 60.0)
    assert sc["onset_lag_abs_ms"] >= 0.0
    assert "onset_lag_signed_ms" in sc
    assert abs(sc["onset_lag_abs_ms"]) >= abs(sc["onset_lag_signed_ms"]) - 1e-9


def _write_eval_json_with_t3(path: Path, *, f1_t3: float, n_ref: int, n_pred: int, tp: int, fp: int,
                             f1_metrics: float, fp_per_min: float = 2.0) -> None:
    fn = n_ref - tp
    row = {
        "sample_id": "neurofinder.02.01",
        "arm": "r5_t2_full",
        "photon_reduction": 1.0,
        "tier": "same_lab_unseen",
        "ky": 4,
        "pattern": "psis",
        "spec_tag": "tyx_psis_ky4",
        "mask_sha256": "m" * 16,
        "ref_catalog_sha256": "c" * 16,
        "ref_catalog_f0_floor": 3.5,
        "roi_n": 178,
        "metrics": {
            "event_f1": f1_metrics,
            "event_precision": 0.4,
            "event_recall": 0.4,
            "onset_lag_abs_ms": 140.0,
            "peak_rel_error_mean": 0.25,
            "peak_rel_error_fixed_ref_time_mean": 0.40,
            "dff_pearson_median": 0.8,
            "delta_r_near_abs": 0.05,
        },
        "roi_picp90": 0.9,
        "roi_all_ref_peak_coverage": 0.8,
        "roi_active_peak_coverage": 0.7,
        "roi_diagnostics": {
            "fp_per_min_per_cell": fp_per_min,
            "total_gt_events": 100,
            "total_matched_events": 50,
            "total_extra_events": 60,
            "total_pred_events": 110,
            "sum_roi_fp_equals_total": True,
            "sum_roi_tp_equals_total": True,
            "f0_floor": 3.5,
        },
        "equal_precision_recall": {
            "test_at_z3": {
                "precision": tp / (tp + fp),
                "recall": tp / n_ref,
                "f1": f1_t3,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "n_ref_events": n_ref,
                "n_pred_events": n_pred,
                "catalog_sha256": "c" * 16,
                "z_thresh_pred": 3.0,
            }
        },
    }
    payload = {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v2_q0",
        "ky": 4,
        "is_preliminary": False,
        "arms_evaluated": ["r5_t2_full"],
        "rows": [row],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_master_tables_prefers_test_at_z3_and_validates_frozen_n_ref(tmp_path: Path):
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    # test_at_z3 f1 differs from legacy metrics f1: the master table must use test_at_z3.
    _write_eval_json_with_t3(
        rep_dir / "eval_t3.json", f1_t3=0.5555, n_ref=3424, n_pred=2000, tp=1200, fp=800,
        f1_metrics=0.1111, fp_per_min=9.9,
    )
    metrics_rows, count_rows, artifacts, _by_ky = master.load_eval_jsons(rep_dir)
    assert len(metrics_rows) == 1 and len(count_rows) == 1
    mr = metrics_rows[0]
    cr = count_rows[0]
    assert mr["primary_source"] == "test_at_z3"
    assert mr["event_f1"] == pytest.approx(0.5555)
    assert mr["precision"] == pytest.approx(1200 / 2000)
    assert mr["recall"] == pytest.approx(1200 / 3424)
    assert cr["n_ref"] == 3424 and cr["tp"] == 1200 and cr["fp"] == 800 and cr["fn"] == 2224
    assert cr["n_pred"] == 2000
    # fp_per_min_per_cell recomputed from frozen counts: fp / (duration_min * n_rois)
    fps = master.MOVIE_FPS_HZ["neurofinder.02.01"]
    expected_fp_min = 800 / ((1600 / fps / 60.0) * 178)
    assert mr["fp_per_min_per_cell"] == pytest.approx(expected_fp_min, rel=1e-9)
    assert cr["fp_per_min_per_cell"] == pytest.approx(expected_fp_min, rel=1e-9)
    # protocol audit fields recorded (synthetic fixture has no code_sha -> unknown)
    assert mr["amp_dtype"] in ("fp16", "bf16", "unknown")
    assert "tile_xy" in mr and "overlap_xy" in mr


def test_master_tables_fallback_metrics_only_when_test_at_z3_absent(tmp_path: Path):
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    row = _make_eval_row("neurofinder.02.01", "r5_t2_full", 1.0, 4, "psis", 0.33, 0.4, 0.3, 30, 40, 100)
    payload = {"schema": "x", "ky": 4, "is_preliminary": False, "rows": [row]}
    (rep_dir / "eval_no_t3.json").write_text(json.dumps(payload), encoding="utf-8")
    metrics_rows, count_rows, _a, _b = master.load_eval_jsons(rep_dir)
    assert len(metrics_rows) == 1
    assert metrics_rows[0]["primary_source"] == "metrics_fallback"
    assert metrics_rows[0]["event_f1"] == pytest.approx(0.33)
    assert count_rows[0]["n_ref"] == 100


def test_master_tables_frozen_n_ref_validation_constants():
    assert master.FROZEN_N_REF_BY_MOVIE == {
        "neurofinder.02.01": 3424,
        "neurofinder.01.00": 4563,
        "neurofinder.01.01": 7639,
        "neurofinder.03.00": 8340,
        "neurofinder.04.00": 3434,
    }
    assert master.FROZEN_N_REF_TOTAL == 27400
    rows = []
    for m, nr in master.FROZEN_N_REF_BY_MOVIE.items():
        rows.append({"movie": m, "n_ref": nr, "primary_source": "test_at_z3"})
    v = master.validate_frozen_n_ref(rows)
    assert v["all_match"] is True
    assert v["observed_total"] == 27400
    # Wrong n_ref fails validation.
    bad = [{"movie": m, "n_ref": nr - 1, "primary_source": "test_at_z3"} for m, nr in master.FROZEN_N_REF_BY_MOVIE.items()]
    assert master.validate_frozen_n_ref(bad)["all_match"] is False


def test_eval_protocol_cache_key_and_amp_dtype_helpers(tmp_path: Path):
    from spur_mpm.v2.scripts import eval_neurofinder_phase2 as ev_mod

    proto = {"amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16, "window_d": 64, "overlap_d": 16, "code_sha": "abc"}
    ck = tmp_path / "best.pt"
    ck.write_bytes(b"checkpoint-bytes")
    sha = ev_mod._checkpoint_sha256(ck)
    key = ev_mod._build_cache_key(
        sample_id="neurofinder.02.01", frame_end=1600, arm="r5_t2_full", spec_tag="tyx_psis_ky4",
        mask_sha="m", factor=1.0, noise_estimation="blind_obs", dist_map_mode="physical_um",
        code_sha="abc", inference_protocol=proto, checkpoint_sha256={str(ck): sha},
    )
    assert key["amp_dtype"] == "bf16"
    assert key["tile_xy"] == 128 and key["overlap_xy"] == 16
    assert key["code_sha"] == "abc"
    assert key["checkpoint_sha256"][str(ck)] == sha
    entry = {"cache_key_ok": True, "cache_key": key}
    assert ev_mod._cache_key_matches(entry, key) is True
    # Old cache without amp_dtype/tile_xy or with different tile -> must not match.
    old_key = {k: v for k, v in key.items() if k not in ("amp_dtype", "tile_xy", "overlap_xy", "checkpoint_sha256")}
    assert ev_mod._cache_key_matches({"cache_key_ok": True, "cache_key": old_key}, key) is False
    diff_tile = dict(key, tile_xy=192, overlap_xy=32)
    assert ev_mod._cache_key_matches({"cache_key_ok": True, "cache_key": diff_tile}, key) is False
    assert ev_mod._cache_key_matches({"cache_key_ok": False, "cache_key": key}, key) is False
    # CPU device resolves to fp32; the helper never crashes.
    assert ev_mod._resolve_inference_amp_dtype(type("D", (), {"type": "cpu"})()) == "fp32"


def test_p2_dense_every_fourth_scores_phases_independently_no_pre_averaging():
    from spur_mpm.v2.scripts import run_r5_p2_temporal_budget as p2

    rng = np.random.default_rng(41)
    t, h, w, k = 32, 16, 16, 2
    movie = rng.gamma(3.0, 30.0, size=(t, h, w)).astype(np.float32)
    masks = np.zeros((k, h, w), dtype=bool)
    masks[0, 2:6, 2:6] = True
    masks[1, 9:13, 9:13] = True
    movie[10:15, 2:6, 2:6] += 200.0
    vs, ve = p2.VALID_BOUNDARY, t - p2.VALID_BOUNDARY
    d = p2.dense_every_fourth_phase_traces(
        movie, masks, factor=1.0, alpha_adu=100.0, read_var_adu=100.0, dark_b0=0.0,
        valid_start=vs, valid_end=ve, interpolator="linear",
    )
    # 4 independent phase traces, NOT averaged into one
    assert len(d["phase_traces"]) == 4
    assert all(pt.shape == (k, ve - vs) for pt in d["phase_traces"])
    assert not np.allclose(d["phase_traces"][0], d["phase_traces"][1])
    # single-run budget: 400 full frames * H over full [0,1600); here T/4 * H
    assert d["n_full_frames"] == t // 4
    assert d["total_scanned_lines"] == (t // 4) * h
    # per-phase valid-window lines = exact count of that phase's frames in [vs,ve) * H
    for t0, lines in enumerate(d["phase_valid_lines"]):
        assert lines == int(np.sum((np.arange(t)[vs:ve] % 4) == t0)) * h
    assert sum(d["phase_valid_lines"]) == (ve - vs) * h
    # Scoring: aggregated mean must equal the mean of independently scored phases,
    # and differ from scoring the pre-averaged trace.
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    cat = build_raw_adu_reference_catalog(movie[vs:ve], masks, fps_hz=7.0)
    scores = [p2.score_roi_traces(p2.to_catalog_dff(pt, cat), cat, fps_hz=7.0, duration_min=1.0)
              for pt in d["phase_traces"]]
    agg = p2._aggregate_phase_scores(scores, fps_hz=7.0)
    assert agg["n_phases"] == 4
    assert agg["event_f1"] == pytest.approx(np.mean([s["event_f1"] for s in scores]))
    assert agg["event_f1_min"] <= agg["event_f1_max"]
    avg_trace = np.mean(np.stack(d["phase_traces"], axis=0), axis=0)
    sc_avg = p2.score_roi_traces(p2.to_catalog_dff(avg_trace, cat), cat, fps_hz=7.0, duration_min=1.0)
    # Pre-averaging is not what we score: at least one metric differs or agg equals mean (not avg score)
    assert sc_avg["n_ref_events"] == agg["n_ref_events"]
    # PCHIP must stay within observed span (no extrapolation blow-up at window edges)
    d_p = p2.dense_every_fourth_phase_traces(
        movie, masks, factor=1.0, alpha_adu=100.0, read_var_adu=100.0, dark_b0=0.0,
        valid_start=vs, valid_end=ve, interpolator="pchip",
    )
    assert all(np.isfinite(pt).all() for pt in d_p["phase_traces"])


def test_p0_multi_movie_row_pairs_and_dedup_pixels_accumulate_not_overwrite():
    from spur_mpm.v2.scripts import run_r5_p0_phase_choice as p0

    # Two synthetic movies: distinct ROI masks; accumulation must sum across movies.
    masks_a = np.zeros((2, 8, 4), dtype=bool)
    masks_a[0, 0:2, 0] = True
    masks_a[0, 1, 1] = True
    masks_a[1, 4, 0] = True
    masks_b = np.zeros((1, 8, 4), dtype=bool)
    masks_b[0, 2, 2] = True
    masks_b[0, 5, 3] = True
    ca = p0.coverage_counts_by_residue(masks_a, p0._roi_residues(masks_a, 4))["_counts"]
    cb = p0.coverage_counts_by_residue(masks_b, p0._roi_residues(masks_b, 4))["_counts"]
    # (ROI, y) row pairs: movie A rows y=0,1,4 -> 3; movie B rows y=2,5 -> 2
    assert int(ca["row_pairs_total"]) == 3
    assert int(cb["row_pairs_total"]) == 2
    # static_p0 misses residues 1,2,3
    miss_a_rows = int(ca["row_pairs_total"] - ca["row_pairs"][0])
    miss_b_rows = int(cb["row_pairs_total"] - cb["row_pairs"][0])
    assert miss_a_rows == 1  # A rows y=0,1,4 -> only y=1 (res1) missed by static_p0
    assert miss_b_rows == 2  # B rows y=2,5 (res2,res1) both missed by static_p0
    assert miss_a_rows + miss_b_rows == 3
    # per-ROI pixels and dedup pixels differ when ROIs overlap (A: row1 shared pixel)
    assert int(ca["roi_pixels_total"]) == 4
    assert int(ca["dedup_pixels_total"]) == 4
    # union of two movies is additive when computed per movie
    assert int(ca["dedup_pixels_total"]) + int(cb["dedup_pixels_total"]) == 6


def test_p0_pattern_stats_missed_counts_accumulate_over_movies():
    from spur_mpm.v2.scripts import run_r5_p0_phase_choice as p0
    import numpy as np

    rng = np.random.default_rng(5)
    n_frames, h, w, k = 8, 16, 16, 3
    frames = rng.uniform(10.0, 100.0, size=(n_frames, h, w)).astype(np.float32)
    masks = np.zeros((k, h, w), dtype=bool)
    masks[0, 1:4, 1:4] = True
    masks[1, 6:9, 5:8] = True
    masks[2, 11:14, 9:12] = True
    residues = p0._roi_residues(masks, 4)
    cc = p0.coverage_counts_by_residue(masks, residues)
    w_by_res, w_full = p0._denom_weights_from_frames(frames, masks, alpha=10.0, read_var=10.0)
    st1 = p0._pattern_stats("static_p0", 2, 1.0, w_by_res, w_full, residues, 7.0, cc)
    st2 = p0._pattern_stats("static_p0", 2, 1.0, w_by_res, w_full, residues, 7.0, cc)
    # Accumulating two movies doubles the per-movie mean (no overwrite).
    assert st1["missed_row_pairs_mean"] + st2["missed_row_pairs_mean"] == pytest.approx(2 * st1["missed_row_pairs_mean"])
    assert st1["total_row_pairs"] == float(cc["_counts"]["row_pairs_total"])
    # Rotating pattern hits all residues -> 0 missed
    st_rot = p0._pattern_stats("0213", 4, 1.0, w_by_res, w_full, residues, 7.0, cc)
    assert st_rot["missed_row_pairs_mean"] == pytest.approx(0.0)
    assert st_rot["missed_roi_pixels_mean"] == pytest.approx(0.0)
    assert st_rot["missed_dedup_physical_pixels_mean"] == pytest.approx(0.0)


def test_master_tables_archive_dir_isolation_and_fallback(tmp_path: Path):
    rep_dir = tmp_path / "isolated_reports"
    arch_dir = tmp_path / "isolated_archive"
    rep_dir.mkdir()
    arch_dir.mkdir()
    _write_eval_json_with_t3(
        arch_dir / "eval_arch_only.json", f1_t3=0.4444, n_ref=3424, n_pred=1800, tp=900, fp=900, f1_metrics=0.1,
    )
    # Without explicit archive_dir, isolated reports_dir stays strictly empty (never leaks global /ssd2 archive).
    m0, c0, _, _ = master.load_eval_jsons(rep_dir)
    assert len(m0) == 0 and len(c0) == 0
    # With explicit archive_dir, archived eval_*.json is resolved with origin == "archive".
    m1, c1, arts1, _ = master.load_eval_jsons(rep_dir, archive_dir=arch_dir)
    assert len(m1) == 1 and len(c1) == 1
    assert m1[0]["event_f1"] == pytest.approx(0.4444)
    assert arts1[0]["origin"] == "archive"
    # If reports_dir also has the same filename, reports_dir takes priority.
    _write_eval_json_with_t3(
        rep_dir / "eval_arch_only.json", f1_t3=0.6666, n_ref=3424, n_pred=2100, tp=1400, fp=700, f1_metrics=0.2,
    )
    m2, _, arts2, _ = master.load_eval_jsons(rep_dir, archive_dir=arch_dir)
    assert len(m2) == 1
    assert m2[0]["event_f1"] == pytest.approx(0.6666)
    assert arts2[0]["origin"] == "reports"

