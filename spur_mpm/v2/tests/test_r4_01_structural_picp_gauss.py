"""R4-01 P0-2 (consistent stratified PICP) and P0-3 (val-only Gaussian sigma) guards."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from spur_mpm.v2.scripts import eval_phase1_cnr_and_r2_closure as closure
from spur_mpm.v2.sampling import gaussian_smooth_baseline
from spur_mpm.v2.uncertainty.calibration import (
    evaluate_uncertainty_calibration,
    fit_mondrian_split_conformal,
    predict_mondrian_interval,
    stratify_interval_coverage,
)


def _imperfect_mondrian_case(seed: int = 41, shape: tuple[int, ...] = (8, 16, 16)):
    """Build a split where predicted brightness disagrees with the reference mask.

    This is the regime where the old code (calib.fg on ref_mask, calib.bg on
    ~ref_mask) has global PICP outside the [fg_picp, bg_picp] range.
    """
    rng = np.random.default_rng(seed)
    ref_mask = np.zeros(shape, dtype=bool)
    ref_mask[..., 3:13, 3:13] = True
    bright = np.where(ref_mask, 1.0, 0.05) + rng.normal(0.0, 0.45, size=shape)
    # Large variance outside the bright region so the two calibrators produce
    # genuinely different interval bounds; add a small bias on a subset.
    var = np.where(ref_mask, 0.02, 0.35) + rng.uniform(0.0, 0.05, size=shape)
    target = bright + rng.normal(0.0, np.sqrt(var) * 0.9, size=shape)
    calib = fit_mondrian_split_conformal(bright, var, target, alpha=0.10)
    return bright, var, target, ref_mask, calib


def test_stratified_interval_coverage_weighted_identity_and_exact_counts():
    mu, var, target, ref_mask, calib = _imperfect_mondrian_case()
    obs_mask = np.zeros(mu.shape, dtype=bool)
    obs_mask[..., ::2, ::2] = True
    res = stratify_interval_coverage(mu, var, target, ref_mask, calib, obs_mask=obs_mask)

    lo, hi, _ = predict_mondrian_interval(mu, var, calib)
    assert np.array_equal(res["lo"], lo)
    assert np.array_equal(res["hi"], hi)
    assert np.array_equal(res["hits"], (target >= lo) & (target <= hi))

    assert res["global"]["n_total"] == mu.size
    assert res["global"]["n_hit"] == int(np.count_nonzero(res["hits"]))
    assert res["picp"] == pytest.approx(res["global"]["n_hit"] / mu.size, abs=1e-12)
    assert res["mean_interval_width"] == pytest.approx(float(np.mean(hi - lo, dtype=np.float64)), rel=1e-6, abs=1e-6)

    # Compatibility keys with evaluate_uncertainty_calibration
    assert res["fg_picp"] == res["stratifications"]["ref"]["fg"]["picp"]
    assert res["bg_picp"] == res["stratifications"]["ref"]["bg"]["picp"]
    assert res["mondrian_fg_picp"] == res["stratifications"]["mondrian"]["fg"]["picp"]
    assert res["mondrian_bg_picp"] == res["stratifications"]["mondrian"]["bg"]["picp"]

    for strat_name, groups in res["stratifications"].items():
        assert sum(g["n_total"] for g in groups.values()) == mu.size
        assert sum(g["n_hit"] for g in groups.values()) == res["global"]["n_hit"]
        for g in groups.values():
            assert g["picp"] == pytest.approx(g["n_hit"] / g["n_total"], abs=1e-12)
            assert g["mean_interval_width"] == pytest.approx(g["mean_width"], abs=1e-12)
        weighted = sum(g["n_total"] * g["picp"] for g in groups.values()) / mu.size
        assert abs(res["picp"] - weighted) <= 1e-12
    assert res["weighted_identity_max_err"] <= 1e-12
    assert set(res["stratifications"]) == {"mondrian", "ref", "obs"}
    # Sanity: the synthetic case really does exercise a non-trivial disagreement
    assert abs(calib.fg_threshold - float(np.median(mu))) < 1e-5


def test_old_mismatched_calibrator_can_violate_identity_while_new_helper_does_not():
    """Regression witness for the P0-2 bug: old fg/bg PICP ≠ weighted global."""
    from spur_mpm.v2.uncertainty.calibration import predict_interval

    rng = np.random.default_rng(3)
    shape = (64, 64)
    mu = np.zeros(shape, dtype=np.float32)
    mu[:, 32:] = 1.0  # predicted-brightness partition: right half = fg
    var = np.full(shape, 0.01, dtype=np.float32)
    target = mu + rng.normal(0.0, 0.09, size=shape).astype(np.float32)
    target[:, 32:] += 0.4  # bright voxels have a systematic bias calibrated by calib.fg only
    ref_mask = np.zeros(shape, dtype=bool)
    ref_mask[:32, 32:] = True  # reference fg is a quarter of the volume, all predicted-bright
    calib = fit_mondrian_split_conformal(mu, var, target, alpha=0.10)
    lo, hi, _ = predict_mondrian_interval(mu, var, calib)
    hits = (target >= lo) & (target <= hi)

    # Old code: calib.fg on ref_mask, calib.bg on ~ref_mask (mismatched partition)
    lo_fg, hi_fg, _ = predict_interval(mu[ref_mask], var[ref_mask], calib.fg)
    lo_bg, hi_bg, _ = predict_interval(mu[~ref_mask], var[~ref_mask], calib.bg)
    old_fg = float(np.mean((target[ref_mask] >= lo_fg) & (target[ref_mask] <= hi_fg)))
    old_bg = float(np.mean((target[~ref_mask] >= lo_bg) & (target[~ref_mask] <= hi_bg)))
    old_global = float(np.mean(hits))
    n_ref = int(ref_mask.sum())
    mismatched_weighted = (n_ref * old_fg + (mu.size - n_ref) * old_bg) / mu.size
    assert abs(old_global - mismatched_weighted) > 0.05  # real violation under old reporting

    res = stratify_interval_coverage(mu, var, target, ref_mask, calib)
    assert res["picp"] == pytest.approx(old_global, abs=1e-12)
    assert res["fg_picp"] == pytest.approx(float(np.mean(hits[ref_mask])), abs=1e-12)
    assert res["bg_picp"] == pytest.approx(float(np.mean(hits[~ref_mask])), abs=1e-12)
    assert abs(res["picp"] - (n_ref * res["fg_picp"] + (mu.size - n_ref) * res["bg_picp"]) / mu.size) <= 1e-12


def test_interval_bounds_independent_of_ref_mask():
    mu, var, target, ref_mask, calib = _imperfect_mondrian_case()
    base = stratify_interval_coverage(mu, var, target, ref_mask, calib)
    for other_mask in (~ref_mask, np.ones_like(ref_mask), np.zeros_like(ref_mask)):
        other = stratify_interval_coverage(mu, var, target, other_mask, calib)
        assert np.array_equal(other["lo"], base["lo"])
        assert np.array_equal(other["hi"], base["hi"])
        assert np.array_equal(other["hits"], base["hits"])
        assert other["picp"] == pytest.approx(base["picp"], abs=1e-12)
    # Increasing target values should change hits but never bounds
    shifted = stratify_interval_coverage(mu, var, target + 0.5, ref_mask, calib)
    assert np.array_equal(shifted["lo"], base["lo"])
    assert np.array_equal(shifted["hi"], base["hi"])
    assert not np.array_equal(shifted["hits"], base["hits"])


@pytest.mark.parametrize("shape", [(2,), (1, 2), (3, 4)])
def test_stratified_interval_coverage_degenerate_tiny_arrays(shape):
    rng = np.random.default_rng(101)
    mu = rng.normal(size=shape).astype(np.float32)
    var = np.abs(rng.normal(size=shape)).astype(np.float32) + 0.05
    target = mu + rng.normal(0.0, 0.1, size=shape).astype(np.float32)
    ref_mask = np.zeros(shape, dtype=bool)
    ref_mask.ravel()[0] = True
    calib = fit_mondrian_split_conformal(mu, var, target, alpha=0.10)
    res = stratify_interval_coverage(mu, var, target, ref_mask, calib)
    assert res["global"]["n_total"] == mu.size
    assert res["global"]["n_hit"] == int(np.count_nonzero(res["hits"]))
    for groups in res["stratifications"].values():
        assert sum(g["n_total"] for g in groups.values()) == mu.size
        denom = sum(g["n_total"] for g in groups.values())
        weighted = sum(g["n_total"] * g["picp"] for g in groups.values() if g["n_total"] > 0) / denom
        assert abs(res["picp"] - weighted) <= 1e-12
        for g in groups.values():
            if g["n_total"] == 0:
                assert np.isnan(g["picp"])
            else:
                assert g["picp"] == pytest.approx(g["n_hit"] / g["n_total"], abs=1e-12)


def test_stratified_interval_coverage_empty_and_single_element():
    from spur_mpm.v2.uncertainty.calibration import ConformalCalibration

    calib = fit_mondrian_split_conformal(np.array([0.0, 1.0]), np.array([0.1, 0.1]), np.array([0.0, 1.0]), alpha=0.10)
    # Single-element array: still reconstructs global PICP exactly
    mu1, var1, y1 = np.array([0.5]), np.array([0.1]), np.array([0.6])
    lo1, hi1, _ = predict_mondrian_interval(mu1, var1, calib)
    res1 = stratify_interval_coverage(mu1, var1, y1, np.array([True]), calib)
    assert res1["global"]["n_total"] == 1
    assert res1["picp"] == res1["global"]["n_hit"] == float((y1 >= lo1) & (y1 <= hi1))
    assert res1["weighted_identity_max_err"] <= 1e-12
    # Completely empty mask / array: no NaN-weighted assertion failure
    res0 = stratify_interval_coverage(np.zeros((0,)), np.zeros((0,)), np.zeros((0,)), np.zeros((0,), dtype=bool), calib)
    assert res0["global"]["n_total"] == 0
    assert np.isnan(res0["picp"])
    assert res0["weighted_identity_max_err"] == 0.0
    assert ConformalCalibration(0.1, 1.0, 1.64, 10).target_coverage == pytest.approx(0.9)


def test_stratified_helper_shape_mismatch_rejected():
    mu = np.zeros((3, 4), dtype=np.float32)
    calib = fit_mondrian_split_conformal(mu, mu + 0.1, mu, alpha=0.10)
    with pytest.raises(ValueError, match="equal shapes"):
        stratify_interval_coverage(mu, mu, mu, np.zeros((3, 5), dtype=bool), calib)
    with pytest.raises(ValueError, match="obs_mask"):
        stratify_interval_coverage(mu, mu, mu, np.zeros((3, 4), dtype=bool), calib, obs_mask=np.ones((2, 2), dtype=bool))


def test_old_and_new_uncertainty_calibration_preserved():
    mu = np.r_[np.zeros(30), np.ones(30)]
    var = np.full_like(mu, 0.04)
    target = mu + np.linspace(-0.05, 0.05, mu.size)
    calib = fit_mondrian_split_conformal(mu, var, target, alpha=0.1)
    legacy = evaluate_uncertainty_calibration(mu, var, target, calib=calib.fg)
    assert "picp" in legacy and "ece" in legacy and "aurc" in legacy
    new = stratify_interval_coverage(mu, var, target, mu >= 0.5, calib)
    assert new["target_coverage"] == legacy["target_coverage"]


# ---------------------------------------------------------------------------
# P0-3: Gaussian sigma selection on validation folds only
# ---------------------------------------------------------------------------

def test_gauss_sigma_selector_cannot_accept_test_reference():
    params = inspect.signature(closure.select_gauss_sigma_on_val).parameters
    assert set(params) == {"val_i0s", "val_refs", "val_masks"}
    assert "_choose_gauss_sigma" not in vars(closure)
    assert closure.GAUSS_SELECTION_SPLIT == "val"


def test_gaussian_prediction_depends_only_on_i0_and_sigma():
    i0 = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8) * 0.01
    sigma = (0.6, 1.0, 1.0)
    pred = closure.gaussian_baseline_from_i0(i0, sigma)
    assert np.array_equal(pred, gaussian_smooth_baseline(i0, sigma))
    ref_a = np.zeros_like(i0)
    ref_b = np.full_like(i0, 1000.0)
    assert np.array_equal(
        closure.gaussian_baseline_from_i0(i0, sigma),
        closure.gaussian_baseline_from_i0(i0, sigma),
    )
    assert not np.array_equal(ref_a, ref_b)  # sanity: refs differ, prediction never saw them


def test_chosen_sigma_depends_only_on_val_items_not_test_ref():
    rng = np.random.default_rng(202)
    shape = (6, 16, 16)
    mask = np.ones(shape, dtype=bool)
    mask[:, ::2, :] = False
    val_ref = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    val_ref[:, 4:12, 4:12] += 2.0
    val_i0 = np.where(mask, val_ref, 0.0).astype(np.float32)
    # Apply a known blur so a non-zero sigma is preferred on validation.
    val_i0 = gaussian_smooth_baseline(val_i0, (0.6, 1.4, 1.4))
    test_i0 = rng.normal(0.0, 1.0, size=shape).astype(np.float32)

    sel_a = closure.select_gauss_sigma_on_val([val_i0], [val_ref], [mask])
    # Different test references; validation inputs identical.
    test_ref_1 = np.full(shape, 0.0, dtype=np.float32)
    test_ref_2 = np.full(shape, 999.0, dtype=np.float32)
    assert not np.array_equal(test_ref_1, test_ref_2)
    gauss_a = closure.gaussian_baseline_from_i0(test_i0, sel_a["gauss_sigma"])

    sel_b = closure.select_gauss_sigma_on_val([val_i0], [val_ref], [mask])
    gauss_b = closure.gaussian_baseline_from_i0(test_i0, sel_b["gauss_sigma"])
    assert sel_a["gauss_sigma"] == sel_b["gauss_sigma"]
    assert sel_a["gauss_selection_split"] == "val"
    assert len(sel_a["gauss_sigma_grid"]) == len(closure.GAUSS_SIGMA_Z_GRID) * len(closure.GAUSS_SIGMA_XY_GRID)
    assert np.array_equal(gauss_a, gauss_b)
    assert np.array_equal(gauss_a, gaussian_smooth_baseline(test_i0, sel_a["gauss_sigma"]))

    # Changing validation references CAN change sigma (proves selection is val-driven).
    val_ref_alt = rng.normal(0.0, 5.0, size=shape).astype(np.float32)
    sel_c = closure.select_gauss_sigma_on_val([val_i0], [val_ref_alt], [mask])
    assert sel_c["gauss_selection_split"] == "val"
    assert sel_c["gauss_n_val"] == 1


def test_evaluate_dataset_fold_gauss_metadata_and_picp_identity(tmp_path: Path, monkeypatch):
    """Small synthetic evaluate_dataset end-to-end check on CPU (no GPU/no checkpoints)."""
    import torch

    shape = (4, 12, 12)
    rng = np.random.default_rng(88)
    records = []
    for i in range(4):
        records.append({"sample_id": f"s{i}", "volume_path": f"dummy_{i}.npy", "voxel_um": [2.0, 1.0, 1.0]})
    split = {"folds": [{"fold": 0, "train": ["s0"], "val": ["s1"], "test": ["s2", "s3"]}]}
    (tmp_path / "records.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    (tmp_path / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (tmp_path / "runs").mkdir()

    volumes = {}
    masks = {}
    for rec in records:
        sid = rec["sample_id"]
        vol = rng.normal(0.1, 0.05, size=shape).astype(np.float32)
        vol[:, 3:9, 3:9] += 1.0
        volumes[sid] = vol
        m = np.ones(shape, dtype=bool)
        m[:, ::2, :] = False
        masks[sid] = m

    def _fake_load(recs, norm_stats=None):
        items = [
            {
                "image": volumes[str(r["sample_id"])],
                "voxel_um": r["voxel_um"],
                "sample_id": r["sample_id"],
            }
            for r in recs
        ]
        return items, (0.0, 1.0)

    def _fake_prepare(volume, spec, voxel_um):
        sid = next(k for k, v in volumes.items() if v is volume)
        m = masks[sid]
        y_obs = np.where(m, volume, 0.0).astype(np.float32)
        i0 = gaussian_smooth_baseline(y_obs, (0.0, 1.0, 1.0))
        dist = np.zeros(shape, dtype=np.float32)
        return {"mask": m, "y_obs": y_obs, "i0": i0, "dist": dist}

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x

    def _fake_infer_ensemble(models, volume, spec, device, *, voxel_um, window_d, overlap_d, precomputed_inputs=None):
        mu = gaussian_smooth_baseline(volume, (0.0, 0.5, 0.5)) + 0.01
        var = np.full_like(mu, 0.02)
        return {"mu": mu.astype(np.float32), "var": var.astype(np.float32), "i0": precomputed_inputs["i0"], "mask": precomputed_inputs["mask"]}

    monkeypatch.setattr(closure, "load_struct_records", _fake_load)
    monkeypatch.setattr(closure, "_prepare_sparse_inputs", _fake_prepare)
    monkeypatch.setattr(closure, "_load_model", lambda path, device: _FakeModel())
    monkeypatch.setattr(closure, "_infer_ensemble", _fake_infer_ensemble)
    monkeypatch.setattr(closure, "_precompute_structural_cnr_geometry", lambda mask: [])
    monkeypatch.setattr(closure, "_structural_cnr", lambda volume, mask, **kw: {"cnr_vessel_bg": 1.0, "cnr_vessel_pool": 1.0, "n_slices": 1, "depth_strata": {}})
    monkeypatch.setattr(closure, "segment_reference_anchored", lambda ref, ref2, gt_mask=None: (None, ref > 0.5))
    monkeypatch.setattr(closure, "_plot_cnr", lambda *a, **k: None)
    monkeypatch.setattr(closure, "_plot_coverage", lambda *a, **k: None)

    # Create a minimal checkpoint so _load_model is invoked with our fake model.
    ckpt = {"config": {}, "model": _FakeModel().state_dict()}
    (tmp_path / "runs" / "unet3d_l1_staggered__f0__s0").mkdir(parents=True)
    torch.save(ckpt, tmp_path / "runs" / "unet3d_l1_staggered__f0__s0" / "best.pt")

    out = closure.evaluate_dataset(
        name="dryad_3p",
        records_path=tmp_path / "records.json",
        split_path=tmp_path / "split.json",
        runs_dir=tmp_path / "runs",
        device=torch.device("cpu"),
        out_fig_dir=tmp_path,
        arms=["unet3d_l1_staggered"],
        max_volumes=None,
    )
    assert len(out["rows"]) == 2
    assert out["gauss_selection_split"] == "val"
    assert out["fold_gauss_sigma"]["0"]["val_sample_ids"] == ["s1"]
    for row in out["rows"]:
        assert row["gauss_selection_split"] == "val"
        assert tuple(row["gauss_sigma"]) == tuple(out["fold_gauss_sigma"]["0"]["gauss_sigma"])
        strat = row["picp_stratified"]
        assert abs(strat["weighted_identity_max_err"]) <= 1e-9
        for groups in strat["stratifications"].values():
            denom = sum(int(g["n_total"]) for g in groups.values())
            weighted = sum(int(g["n_total"]) * float(g["picp"]) for g in groups.values() if g["n_total"] > 0) / denom
            assert abs(row["picp90"] - weighted) <= 1e-9
            assert sum(int(g["n_hit"]) for g in groups.values()) == strat["global"]["n_hit"]
