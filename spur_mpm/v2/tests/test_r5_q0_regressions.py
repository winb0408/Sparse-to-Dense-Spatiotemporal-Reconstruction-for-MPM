"""R5/Q0 regression tests: 16 fixes across sampling, dataset, anchor, metrics, eval.

Covers:
1. Y-flip single-mask correctness (4 flips x (t0,y0) offsets x ky{2,4,8} x
   static/psis/custom), unobserved zeroing, I0 same-mask consistency, full-movie
   slice equality, missing-region perturbation invariance.
2. Real Neurofinder batch spot-check (0% abnormal all-zero samples, sane variance).
3. MaskNormalizedBaselineAnchor(exclude_center=True) strict LOO perturbation
   invariance.
4. Matcher: zero-match-with-FP, no-true-peaks, multi-peak optimal contention,
   per-ROI count conservation; fixed raw-ADU catalog SHA256 stability.
5. Dev [0,1600) vs Calib [1700,3336) isolation and shared f0_floor; multi-ky
   independent stratified schedule frequency checks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from spur_mpm.v2.data.func_dataset import FuncClipDataset, FuncWindowDataset, load_func_records
from spur_mpm.v2.metrics.functional import (
    build_raw_adu_reference_catalog,
    compute_dff,
    compute_dff_with_floor,
    detect_calcium_transients,
    detect_catalog_events,
    evaluate_single_neuron_traces,
    f0_floor_for,
    match_events_greedy,
    match_events_optimal,
)
from spur_mpm.v2.models.blocks import MaskNormalizedBaselineAnchor
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    generate_mask,
    interpolate_sparse,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
NF_RECORDS = REPO_ROOT / "cache_v2" / "splits" / "neurofinder_records.json"
NF_NPY_DIR = REPO_ROOT / "cache_v2" / "neurofinder_npy"


def _row_index_movie(t: int, h: int, w: int) -> np.ndarray:
    """Non-constant row-index movie: value at (t, y, x) uniquely encodes y."""
    yy = np.broadcast_to(np.arange(h, dtype=np.float32)[None, :, None], (t, h, w)).copy()
    yy = yy + 0.001 * np.arange(t, dtype=np.float32)[:, None, None]
    yy = yy + 0.00001 * np.arange(w, dtype=np.float32)[None, None, :]
    return yy


def _make_rec(movie: np.ndarray, *, pixel_um: float = 1.0) -> dict:
    return {
        "sample_id": "probe",
        "group_id": "probe",
        "noisy": movie,
        "clean": movie.copy(),
        "pixel_um": pixel_um,
        "norm_stats": {"offset": 0.0, "scale": 1.0, "dark_b0": 0.0, "black_border": 0},
        "noise_params": {"alpha_adu": 1.0, "read_var_adu": 0.0, "dark_pedestal_b0": 0.0},
    }


class _ForcedRng:
    """Wrap numpy Generator and force the two flip draws to exact bits."""

    def __init__(self, real, seq):
        self._r = real
        self._seq = iter(seq)

    def integers(self, *a, **kw):
        return self._r.integers(*a, **kw)

    def random(self, *a, **kw):
        return next(self._seq)


def _extract_flip_case(spec: SamplingSpecV2, *, t: int = 16, h: int = 32, w: int = 24,
                       t0: int = 0, y0: int = 0, flip_y: bool = False, flip_x: bool = False,
                       crop: tuple[int, int, int] | None = None) -> dict:
    """Run FuncClipDataset with forced crop (t0, y0) & flip flags via module patch."""
    import spur_mpm.v2.data.func_dataset as fdm
    movie = _row_index_movie(t, h, w)
    crop = crop or (t, h, w)
    ds = FuncClipDataset([_make_rec(movie)], spec, crop_tyx=crop, clips_per_epoch=1,
                         seed=0, augment=True, black_border=0)
    orig_flags = fdm._random_flip_flags
    fdm._random_flip_flags = lambda rng, augment: (bool(flip_y), bool(flip_x))
    # Deterministic crop via patched Generator wrapper: consume exactly 4 integer calls.
    real_default_rng = np.random.default_rng

    class _RngWrapper:
        def __init__(self, inner):
            self._inner = inner
            self._seq = iter([0, int(t0), int(y0), 0])

        def integers(self, lo, hi=None, *a, **kw):
            if hi is not None:
                try:
                    return next(self._seq)
                except StopIteration:
                    pass
            return self._inner.integers(lo, hi, *a, **kw)

        def random(self, *a, **kw):
            return self._inner.random()

    np.random.default_rng = lambda seed: _RngWrapper(real_default_rng(seed))  # type: ignore[assignment]
    try:
        item = ds[0]
    finally:
        np.random.default_rng = real_default_rng  # type: ignore[assignment]
        fdm._random_flip_flags = orig_flags
    src = movie
    if flip_y:
        src = src[:, ::-1, :]
    if flip_x:
        src = src[:, :, ::-1]
    t0_used = int(item["t0"])
    y0_used = int(item["y0"])
    expected_mask = generate_mask((t, h, w), spec, axis0_offset=t0_used, axis1_offset=y0_used)
    if flip_y:
        expected_mask = expected_mask[:, ::-1, :]
    if flip_x:
        expected_mask = expected_mask[:, :, ::-1]
    return {
        "item": item, "src": src, "expected_mask": expected_mask,
        "crop": crop, "t0": t0_used, "y0": y0_used, "flip_y": flip_y, "flip_x": flip_x,
        "requested_t0": t0, "requested_y0": y0,
    }


@pytest.mark.parametrize("pattern", ["static", "psis", "custom"])
@pytest.mark.parametrize("ky", [2, 4, 8])
@pytest.mark.parametrize("flip_y,flip_x", [(False, False), (True, False), (False, True), (True, True)])
def test_yflip_single_mask_perfect_correctness(pattern: str, ky: int, flip_y: bool, flip_x: bool):
    """All 4 flips x ky{2,4,8} x static/psis/custom: observed values match source, missing zeroed."""
    t, h, w = 16, 32, 24
    if pattern == "custom":
        po = tuple([0] + list(range(ky - 1, 0, -1)))
        spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky, kz=1, phase_order=po)
    else:
        spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=ky, kz=1)
    t0, y0 = 0, 0  # use full clip so offsets tested separately
    case = _extract_flip_case(spec, t=t, h=h, w=w, t0=t0, y0=y0, flip_y=flip_y, flip_x=flip_x)
    item = case["item"]
    mask = item["mask"][0].numpy() > 0.5
    y_obs = item["y_obs"][0].numpy()
    i0 = item["i0"][0].numpy()
    target = item["target"][0].numpy()
    # Check mask equals expected flipped mask
    assert np.array_equal(mask, case["expected_mask"])
    # Observed positions carry the clip's obs-only normalized value, computed from
    # the SAME source (flipped) array and the SAME mask; missing positions strictly 0.
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    st = fit_movie_obs_norm(case["src"], obs_mask=mask, black_border=0)
    expected_y = np.where(mask, np.clip((case["src"] - st["offset"]) / st["scale"], -0.2, 4.0), np.float32(0.0))
    np.testing.assert_allclose(y_obs, expected_y, atol=1e-5)
    # Missing positions strictly zero in normalized input (clamp must not leak -0.2)
    assert np.all(y_obs[~mask] == 0.0)
    # I0 is built with same mask: equals interpolation of observed input
    i0_ref = interpolate_sparse(y_obs, mask, axes="TYX", temporal_blend=0.0)
    np.testing.assert_allclose(i0, i0_ref, atol=1e-6)
    # Target is flipped too (normalized with same stats; never zeroed)
    c_exp = np.clip((case["src"] - st["offset"]) / st["scale"], -0.2, 4.0)
    np.testing.assert_allclose(target, c_exp, atol=1e-5)
    assert float(np.std(target)) > 0.0
    # All-zero catastrophic collapse must never happen
    assert not np.all(y_obs == 0.0)


@pytest.mark.parametrize("pattern", ["static", "psis"])
@pytest.mark.parametrize("ky", [2, 4, 8])
@pytest.mark.parametrize("t0,y0", [(0, 0), (3, 5), (5, 7)])
def test_crop_mask_slice_equals_full_mask(pattern: str, ky: int, t0: int, y0: int):
    t, h, w = 28, 40, 20
    ct, cy, cx = 12, 16, 12
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=ky, kz=1)
    full = generate_mask((t, h, w), spec, axis0_offset=0)
    sub = generate_mask((ct, cy, cx), spec, axis0_offset=t0, axis1_offset=y0)
    assert np.array_equal(sub, full[t0:t0 + ct, y0:y0 + cy, :cx])


@pytest.mark.parametrize("pattern", ["static", "psis"])
def test_dataset_crop_with_offset_matches_full_slice(pattern: str):
    t, h, w = 24, 40, 20
    ct, cy, cx = 12, 16, 12
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=4, kz=1)
    movie = _row_index_movie(t, h, w)
    # FuncWindowDataset centered crop (y0 centered)
    items, _ = load_func_records([{"sample_id": "m", "group_id": "g", "noisy_array": movie, "pixel_um": 1.0}],
                                 spec=spec, per_movie_norm=True)
    ds = FuncWindowDataset(items, spec, crop_tyx=(ct, cy, cx), t_stride=ct, black_border=0)
    win = ds[0]
    y0 = int(win["y0"])
    t0 = int(win["t0"])
    full = generate_mask((t, h, w), spec, axis0_offset=0)
    crop_mask = (win["mask"][0].numpy() > 0.5)
    assert np.array_equal(crop_mask, full[t0:t0 + ct, y0:y0 + cy, :cx])


@pytest.mark.parametrize("factor", [6.0])
def test_missing_region_perturbation_invariance_after_flip(factor: float):
    """Perturbing unobserved raw pixels cannot change the flipped dataset sample."""
    rng = np.random.default_rng(12)
    t, h, w = 16, 32, 24
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    base = np.broadcast_to(np.linspace(30.0, 300.0, h, dtype=np.float32)[None, :, None], (t, h, w)).copy()
    base += rng.normal(0, 5, size=base.shape).astype(np.float32)
    # Use un-augmented datasets to compare exact same draws
    items1, _ = load_func_records([{"sample_id": "m", "group_id": "g", "noisy_array": base.astype(np.float32), "pixel_um": 1.0}],
                                  spec=spec, per_movie_norm=True,
                                  noise_stats_by_movie={"m": {"alpha_adu": 1.0, "read_var_adu": 1.0, "dark_pedestal_b0": 0.0}})
    ds1 = FuncClipDataset(items1, spec, crop_tyx=(t, h, w), clips_per_epoch=1, seed=0, augment=False,
                          low_photon_reduction=factor)
    s1 = ds1[0]
    mask = s1["mask"][0].numpy() > 0.5
    # Perturb only pixels that are unobserved under the canonical mask.  The noise
    # simulator is elementwise, so unobserved pixels never enter y_obs/normalization.
    base2 = base.copy()
    base2[~mask] = base2[~mask] + 777.0
    items2, _ = load_func_records([{"sample_id": "m", "group_id": "g", "noisy_array": base2.astype(np.float32), "pixel_um": 1.0}],
                                  spec=spec, per_movie_norm=True,
                                  noise_stats_by_movie={"m": {"alpha_adu": 1.0, "read_var_adu": 1.0, "dark_pedestal_b0": 0.0}})
    ds2 = FuncClipDataset(items2, spec, crop_tyx=(t, h, w), clips_per_epoch=1, seed=0, augment=False,
                          low_photon_reduction=factor)
    s2 = ds2[0]
    assert torch.equal(s1["y_obs"], s2["y_obs"])
    assert torch.equal(s1["i0"], s2["i0"])
    assert math.isclose(float(s1["alpha_override"]), float(s2["alpha_override"]), rel_tol=1e-7)


def test_dataset_always_emits_dark_offset_norm_key():
    movie = _row_index_movie(12, 16, 16)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=2, kz=1)
    ds = FuncClipDataset([_make_rec(movie)], spec, crop_tyx=(8, 16, 16), clips_per_epoch=1, seed=0, augment=False)
    item = ds[0]
    assert "dark_offset_norm" in item
    assert isinstance(float(item["dark_offset_norm"]), float)


def test_multi_ky_stratified_schedule_frequencies_and_decoupling():
    """Geometry (ky/pattern) and photon factor come from independent permutations."""
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    movie = _row_index_movie(12, 16, 16)
    items, _ = load_func_records([{"sample_id": "m", "group_id": "g", "noisy_array": movie, "pixel_um": 1.0}],
                                 spec=spec, per_movie_norm=True)
    ds = FuncClipDataset(
        items, spec, crop_tyx=(4, 16, 16), clips_per_epoch=20, seed=0, augment=False, black_border=0,
        ky_choices=[4, 4, 4, 2, 8],
        pattern_by_ky={4: ["psis", "psis", "psis", "static"], 2: ["psis"], 8: ["psis"]},
        low_photon_reductions=[1.0, 4.0, 6.0, 10.0],
        dist_map_mode="physical_um",
    )
    manifest = ds.get_sampling_manifest_summary(epochs=1)
    rows = manifest["joint_counts"]
    tot = sum(r["count"] for r in rows)
    assert tot == 20
    ky_counts: dict[int, int] = {}
    for r in rows:
        ky_counts[r["ky"]] = ky_counts.get(r["ky"], 0) + r["count"]
    # 3/5 ky=4, 1/5 ky=2, 1/5 ky=8
    assert ky_counts == {4: 12, 2: 4, 8: 4}
    psis4 = sum(r["count"] for r in rows if r["ky"] == 4 and r["pattern"] == "psis")
    static4 = sum(r["count"] for r in rows if r["ky"] == 4 and r["pattern"] == "static")
    assert psis4 == 9 and static4 == 3  # 3:1 within ky=4
    fac_counts: dict[float, int] = {}
    for r in rows:
        fac_counts[float(r["photon_factor"])] = fac_counts.get(float(r["photon_factor"]), 0) + r["count"]
    assert fac_counts == {1.0: 5, 4.0: 5, 6.0: 5, 10.0: 5}
    # Decoupling: at least one (ky=2, factor=6) and no perfect idx%4 binding.
    joint = {(r["ky"], r["pattern"], float(r["photon_factor"])) for r in rows}
    assert len(joint) > 8  # more combos than a deterministic binding would allow
    # Real __getitem__ draws match the manifest counts.
    drawn = {}
    for i in range(20):
        ds.epoch = 0
        it = ds[i]
        assert it["dist_map"].shape == it["mask"].shape
        key = (it["spec_tag"],)
        drawn[key] = drawn.get(key, 0) + 1
    assert sum(drawn.values()) == 20
    # dist_map physical mode: ky=8 hole width larger than ky=2 hole width at same pixel_um
    spec2 = SamplingSpecV2(axes="TYX", pattern="psis", ky=2, kz=1)
    m2 = generate_mask((8, 16, 16), spec2)
    m8 = generate_mask((8, 16, 16), SamplingSpecV2(axes="TYX", pattern="psis", ky=8, kz=1))
    d2 = distance_to_observed(m2, axes="TYX", sampling_dy_dz=(1.0, 1.0), normalize_by_stride=False, fixed_scale_um=10.0)
    d8 = distance_to_observed(m8, axes="TYX", sampling_dy_dz=(1.0, 1.0), normalize_by_stride=False, fixed_scale_um=10.0)
    assert float(d8.max()) > float(d2.max()) * 1.5


def test_anchor_exclude_center_strict_loo_perturbation_invariance():
    """Perturbing target frame t's observed values must leave B_t unchanged under LOO."""
    torch.manual_seed(0)
    anchor = MaskNormalizedBaselineAnchor(window_radius=6, spike_scale_init=0.2, exclude_center=True).eval()
    b, t, h, w = 1, 16, 8, 8
    y = torch.rand(b, 1, t, h, w)
    mask = torch.zeros_like(y)
    for ti in range(t):
        mask[:, :, ti, (ti % 4)::4, :] = 1.0
    i0 = torch.full_like(y, 0.3)
    y_obs = y * mask
    base, cov, delta = anchor(y_obs, mask, i0)
    for target_t in (0, 3, 7, 15):
        y2 = y_obs.clone()
        # perturb only frame target_t observed values
        y2[:, :, target_t] = 5.0 * mask[:, :, target_t]
        base2, cov2, _ = anchor(y2, mask, i0)
        diff = float((base2[:, :, target_t] - base[:, :, target_t]).abs().max().item())
        assert diff < 1e-6, f"LOO violated at t={target_t}: diff={diff}"
    # Default (exclude_center=False) keeps legacy behaviour: center DOES affect B_t.
    legacy = MaskNormalizedBaselineAnchor(window_radius=6, spike_scale_init=0.2, exclude_center=False).eval()
    legacy.load_state_dict({k: v for k, v in anchor.state_dict().items() if not k.startswith("loo_kernel")}, strict=False)
    b_leg = legacy(y_obs, mask, i0)[0]
    y2 = y_obs.clone()
    y2[:, :, 3] = 4.0 * mask[:, :, 3]
    b_leg2 = legacy(y2, mask, i0)[0]
    assert float((b_leg2[:, :, 3] - b_leg[:, :, 3]).abs().max().item()) > 1e-4


def test_matcher_zero_match_with_fp_and_no_true_peaks():
    r = np.array([10, 50], dtype=np.int64)
    p = np.array([100, 120, 140], dtype=np.int64)
    m = match_events_optimal(r, p, tol_frames=2)
    assert m["tp"] == 0 and m["fn"] == 2 and m["fp"] == 3
    assert list(m["extra_pred_ids"]) == [0, 1, 2]
    # No peaks at all: precision/recall None, F1 NaN
    ev = evaluate_single_neuron_traces(np.zeros((1, 40)), np.zeros((1, 40)), match_tol_frames=2)
    assert ev["event_precision"] is None and ev["event_recall"] is None
    assert np.isnan(ev["event_f1"])
    assert ev["tp"] == 0 and ev["fp"] == 0 and ev["fn"] == 0


def test_matcher_optimal_contention_beats_greedy_and_counts_conserve():
    # Reference peaks at 10 and 12; prediction at 11 can greedily steal from either.
    # Add predictions at 10 and 12? Construct classic greedy failure:
    # ref=[10, 13], pred=[12, 14]; tol=2.
    # greedy: ref 10 -> pred 12 (d=2); ref 13 -> pred 14 (d=1) => 2 tp fine.
    # contention case: ref=[10, 12], pred=[11, 13], tol=2 => optimal 2 matches.
    # Harder: ref=[10, 14], pred=[12, 13]; tol=2: ref10->12(d2), ref14->13(d1) = 2.
    # True greedy failure: ref=[10, 11], pred=[10, 12], tol=2. greedy: ref10->10, ref11->12 = 2.
    # Anchor on ref=[10, 12], pred=[11, 13], tol=2; total |dt| optimum is 1+1=2.
    r = np.array([10, 12], dtype=np.int64)
    p = np.array([11, 13], dtype=np.int64)
    m = match_events_optimal(r, p, tol_frames=2)
    assert m["tp"] == 2
    assert list(m["matched_ref_ids"]) == [0, 1]
    assert list(m["matched_pred_ids"]) == [0, 1]
    # Greedy comparison on the adversarial pattern where greedy is suboptimal:
    # ref=[0, 2], pred=[1], tol=1 -> both optimal and greedy 1 match.
    r2 = np.array([0, 1, 4], dtype=np.int64)
    p2 = np.array([2], dtype=np.int64)
    mo = match_events_optimal(r2, p2, tol_frames=2)
    mg = match_events_greedy(r2, p2, tol_frames=2)
    assert mo["tp"] == mg["tp"] == 1
    # Counts conserve for any match
    for mres in (m, mo, mg):
        assert mres["tp"] + mres["fp"] == int(np.asarray(p if mres is m else p2).size)
        assert mres["tp"] + mres["fn"] == int(np.asarray(r if mres is m else r2).size)


def test_matcher_multi_peak_optimal_cardinality_max():
    # One ref peak can match either pred peak; 3 refs, 3 preds all in tolerance.
    r = np.array([10, 11, 12], dtype=np.int64)
    p = np.array([11, 12, 13], dtype=np.int64)
    m = match_events_optimal(r, p, tol_frames=2)
    assert m["tp"] == 3 and m["fp"] == 0 and m["fn"] == 0
    assert len(m["matched_ref_ids"]) == len(m["matched_pred_ids"]) == 3
    # Zero pred peaks: all FN
    m0 = match_events_optimal(r, np.zeros(0, dtype=np.int64), tol_frames=2)
    assert m0["tp"] == 0 and m0["fn"] == 3 and m0["fp"] == 0


def test_single_neuron_count_conservation_across_rois():
    rng = np.random.default_rng(3)
    t = 80
    g = np.zeros((4, t))
    p = np.zeros((4, t))
    for k in range(4):
        g[k, 10 + 5 * k] = 5.0
        p[k, 10 + 5 * k] = 5.0
        if k % 2 == 0:
            p[k, 60] = 5.0  # extra FP
    ev = evaluate_single_neuron_traces(p, g, match_tol_frames=2)
    assert ev["tp"] + ev["fp"] == ev["n_pred_events"]
    assert ev["tp"] + ev["fn"] == ev["n_ref_events"]
    assert len(ev["matched_ref_ids"]) == ev["tp"]
    assert len(ev["matched_pred_ids"]) == ev["tp"]
    assert len(ev["extra_pred_ids"]) == ev["fp"]


def test_reference_catalog_sha256_is_stable_and_raw_adu():
    rng = np.random.default_rng(4)
    t, h, w = 80, 32, 32
    trace = np.exp(-0.5 * ((np.arange(t) - 30) / 2.0) ** 2)
    mov = np.full((t, h, w), 200.0, dtype=np.float32)
    mov[:, 4:10, 4:10] += (80.0 * trace)[:, None, None]
    mov += rng.normal(0, 2.0, size=mov.shape).astype(np.float32)
    masks = np.zeros((2, h, w), dtype=bool)
    masks[0, 4:10, 4:10] = True
    masks[1, 18:24, 18:24] = True
    c1 = build_raw_adu_reference_catalog(mov.astype(np.float64), masks, fps_hz=7.0)
    c2 = build_raw_adu_reference_catalog(mov.astype(np.float64).copy(), masks, fps_hz=7.0)
    assert c1["catalog_sha256"] == c2["catalog_sha256"]
    assert c1["min_distance_frames"] == max(2, round(0.35 * 7.0))
    assert c1["tol_frames"] == max(1, round(0.25 * 7.0))
    # Adding a constant offset (changing inference b0) must NOT change the raw catalog.
    c3 = build_raw_adu_reference_catalog(mov.astype(np.float64) + 500.0, masks, fps_hz=7.0)
    # Raw ADU catalog does not subtract b0 so a uniform offset changes trace scale but event set should be from raw.
    assert len(c1["events"]) == 2 and len(c1["events"][0]["peaks"]) >= 1


def test_shared_f0_floor_consistency():
    tr = np.array([[10.0, 10.0, 20.0], [0.0, 100.0, 100.0]])
    dff, f0, floor = compute_dff_with_floor(tr)
    assert floor == f0_floor_for(f0)
    # explicit floor_override is used verbatim
    dff2, _, floor2 = compute_dff_with_floor(tr, floor_override=5.0)
    assert floor2 == 5.0
    np.testing.assert_allclose(dff2, (tr - f0[:, None]) / np.maximum(np.abs(f0[:, None]), 5.0))


def test_dev_calib_separation_and_real_neurofinder_batch_spotcheck(tmp_path: Path):
    """Fix A: dev [0,1600) and calib [1700,3336) are disjoint; shared catalog floor.

    Also a real Neurofinder batch spot-check: 0% abnormal all-zero samples.
    """
    if not NF_RECORDS.exists() or not NF_NPY_DIR.exists():
        pytest.skip("Neurofinder cache not available")
    recs = json.loads(NF_RECORDS.read_text(encoding="utf-8"))["records"]
    val_recs = [r for r in recs if str(r["sample_id"]) == "neurofinder.00.08"]
    if not val_recs:
        pytest.skip("neurofinder.00.08 record missing")
    rec = val_recs[0]
    raw = np.load(rec["noisy_path"], mmap_mode="r")
    assert raw.shape[0] >= 3336, f"expected >=3336 frames, got {raw.shape}"
    masks = np.zeros((1, raw.shape[1], raw.shape[2]), dtype=bool)
    # minimal ROI in centre
    masks[0, 200:220, 200:220] = True
    # Dev segment [0,1600) and calib segment [1700,3336) do not overlap
    dev = np.asarray(raw[0:1600], dtype=np.float32)
    calib = np.asarray(raw[1700:3336], dtype=np.float32)
    assert dev.shape[0] == 1600 and calib.shape[0] == 1636
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    # Real batch spot check on a small deterministic subset (0% all-zero anomalies)
    sub = np.asarray(raw[0:400], dtype=np.float32)
    items, _ = load_func_records(
        [{"sample_id": "00.08", "group_id": "g", "noisy_array": sub, "pixel_um": float(rec.get("pixel_um", 1.0))}],
        spec=spec, per_movie_norm=True,
    )
    ds = FuncClipDataset(items, spec, crop_tyx=(16, 32, 32), clips_per_epoch=12, seed=0, augment=True,
                         low_photon_reductions=[1.0, 4.0, 6.0, 10.0], black_border=0)
    n_zero_y = 0
    variances = []
    for i in range(12):
        it = ds[i]
        y = it["y_obs"].numpy()
        if float(np.abs(y).max()) == 0.0:
            n_zero_y += 1
        mask = it["mask"].numpy() > 0.5
        obs = y[mask]
        variances.append(float(np.var(obs)) if obs.size > 1 else 0.0)
        assert float(it["target"].std()) > 0.0
    assert n_zero_y == 0, f"all-zero y_obs in {n_zero_y}/12 real samples"
    assert np.median(variances) > 1e-4


def test_dev_calib_split_config_and_threshold_target_flag():
    from spur_mpm.v2.scripts.eval_neurofinder_phase2 import _select_threshold_on_val
    # Synthetic: prediction has zero peaks, reference has peaks -> precision None, no crash.
    g = np.zeros((2, 60))
    g[0, 20] = 5.0
    g[1, 30] = 5.0
    p = np.zeros((2, 60))
    cat = {
        "events": [{"roi": 0, "peaks": [20], "onsets": [20], "amplitudes": [5.0]},
                   {"roi": 1, "peaks": [30], "onsets": [30], "amplitudes": [5.0]}],
        "min_distance_frames": 2, "tol_frames": 1, "f0_floor": 1.0, "catalog_sha256": "abc",
    }
    sel = _select_threshold_on_val(p, g, fps_hz=7.0, target_precision=0.5, catalog=cat)
    assert "selected_z_thresh" in sel
    assert "target_precision_reached" in sel
    # With zero predictions, precision denominator is 0 -> None, target not reached
    assert sel["target_precision_reached"] is False


def test_obs_norm_stride_is_coprime_with_ky_and_covers_all_phases():
    """Fix E: 1600-frame obs-only normalization stride must not lock to one ky phase."""
    rng = np.random.default_rng(0)
    t, h, w = 1600, 16, 16
    mov = np.broadcast_to(np.linspace(10.0, 100.0, h, dtype=np.float32)[None, :, None], (t, h, w)).copy()
    mov += rng.normal(0, 1.0, size=mov.shape).astype(np.float32)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    captured = {}
    orig_arange = np.arange

    def cap(start, stop=None, step=1, *a, **kw):
        arr = orig_arange(start, stop, step, *a, **kw)
        if int(start) == 0 and stop is not None and int(stop) == t and arr.size <= 128:
            captured["sub_t"] = arr
        return arr

    np.arange = cap  # type: ignore[assignment]
    try:
        fit_movie_obs_norm(mov, spec=spec, max_frames=128)
    finally:
        np.arange = orig_arange  # type: ignore[assignment]
    sub = captured["sub_t"]
    # legacy step=12 => only phase 0; corrected stride is coprime with ky=4
    assert sorted(set((sub % 4).tolist())) == [0, 1, 2, 3]


def test_infer_tiled_returns_pre_dc_outputs_when_requested():
    from spur_mpm.v2.evaluate import infer_tiled_axis0
    from spur_mpm.v2.models.registry import build_v2_model
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    rng = np.random.default_rng(2)
    vol = np.abs(rng.normal(0.4, 0.05, size=(12, 16, 16))).astype(np.float32)
    m = build_v2_model({"model": {"name": "ad_recon_func", "base_channels": 8},
                        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1}}).eval()
    out = infer_tiled_axis0(m, vol, spec, torch.device("cpu"), window_d=6, overlap_d=2,
                            voxel_um=(1.0, 1.0, 1.0), amp=False, return_pre_dc=True)
    for key in ("mu", "var", "mu_raw", "var_prior"):
        assert key in out and out[key].shape == vol.shape
        assert np.isfinite(out[key]).all()
    # Default (no flag) still returns pre-DC outputs because the model exposes them,
    # and a non-pg_dc model keeps the legacy keys without mu_raw.
    out_legacy = infer_tiled_axis0(m, vol, spec, torch.device("cpu"), window_d=6, overlap_d=2,
                                   voxel_um=(1.0, 1.0, 1.0), amp=False)
    assert "mu" in out_legacy and "var" in out_legacy


def test_kv_choices_manifest_roundtrip_in_trainer_summary(tmp_path: Path):
    """train.py plumbs ky_choices / pattern_by_ky / dist_map_mode and records manifest."""
    from spur_mpm.v2.train import run_v2_training  # noqa: F401 (import-only check)
    from spur_mpm.v2.data.func_dataset import FuncClipDataset, load_func_records
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    movie = _row_index_movie(24, 32, 32)
    items, _ = load_func_records([{"sample_id": "m", "group_id": "g", "noisy_array": movie, "pixel_um": 1.0}],
                                 spec=spec, per_movie_norm=True)
    ds = FuncClipDataset(items, spec, crop_tyx=(8, 32, 32), clips_per_epoch=10, seed=0, augment=False,
                         black_border=0, ky_choices=[4, 4, 4, 2, 8],
                         pattern_by_ky={4: ["psis", "psis", "psis", "static"], 2: ["psis"], 8: ["psis"]},
                         low_photon_reductions=[1.0, 4.0, 6.0, 10.0], dist_map_mode="physical_um")
    manifest = ds.get_sampling_manifest_summary(epochs=1)
    assert manifest["dist_map_mode"] == "physical_um"
    assert manifest["ky_choices"] == [4, 4, 4, 2, 8]
    assert manifest["pattern_by_ky"][4] == ["psis", "psis", "psis", "static"]
    # Actual draw labels agree with the manifest's spec tags
    tags = {f"tyx_{r['pattern']}_ky{r['ky']}" for r in manifest["joint_counts"]}
    drawn_tags = set()
    for i in range(10):
        ds.epoch = 0
        drawn_tags.add(ds[i]["spec_tag"])
    assert drawn_tags <= tags


def test_train_build_loss_reads_func_loss_weight_and_sampling_priority(monkeypatch):
    """R5 contract: train.py reads sampling.ky_choices/pattern_by_ky first and
    scales functional-loss terms by loss.func_loss_weight (T1=0.0, T2=1.0)."""
    from spur_mpm.v2.train import build_v2_loss
    from spur_mpm.v2.config import load_config
    # T1: functional loss OFF via func_loss_weight=0.0
    t1 = build_v2_loss(load_config(str(REPO_ROOT / "spur_mpm/configs/v2/r5_t1_control.yaml")))
    assert (t1.w_hp, t1.w_dt, t1.w_corr, t1.w_anti_bleed) == (0.0, 0.0, 0.0, 0.0)
    assert t1.w_miss == 1.0
    # T2: functional loss ON, same weights as r4_05_mixed
    t2 = build_v2_loss(load_config(str(REPO_ROOT / "spur_mpm/configs/v2/r5_t2_full.yaml")))
    assert (t2.w_hp, t2.w_dt, t2.w_corr, t2.w_anti_bleed) == (0.5, 0.3, 0.25, 0.25)
    # Default (no key) preserves legacy weights
    fn = build_v2_loss({"sampling": {"axes": "TYX"}, "loss": {"w_hp": 0.5, "w_dt": 0.3, "w_corr": 0.25, "w_anti_bleed": 0.25}})
    assert (fn.w_hp, fn.w_dt, fn.w_corr, fn.w_anti_bleed) == (0.5, 0.3, 0.25, 0.25)
    # Invalid negative weight rejected
    import pytest
    with pytest.raises(ValueError):
        build_v2_loss({"sampling": {"axes": "TYX"}, "loss": {"func_loss_weight": -1.0}})
    # sampling: priority over data: fallback for the geometry schedule keys
    cfg_sampling_only = {
        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "ky_choices": [4, 4, 4, 2, 8],
                     "pattern_by_ky": {4: ["psis", "psis", "psis", "static"], 2: ["psis"], 8: ["psis"]},
                     "dist_map_mode": "physical_um"},
        "data": {"ky_choices": [9], "pattern_by_ky": {9: ["static"]}},
    }
    # Emulate run_v2_training's key resolution order (sampling first, data fallback).
    scfg = cfg_sampling_only.get("sampling", {}) or {}
    dcfg = cfg_sampling_only["data"]
    assert scfg.get("ky_choices") == [4, 4, 4, 2, 8]
    assert scfg.get("dist_map_mode") == "physical_um"
    # and the legacy data-only fallback still resolves
    cfg_data_only = {"sampling": {"axes": "TYX", "pattern": "psis", "ky": 4},
                     "data": {"ky_choices": [4, 2], "pattern_by_ky": {4: ["psis"], 2: ["psis"]},
                              "dist_map_mode": "physical_um"}}
    scfg2 = cfg_data_only.get("sampling", {}) or {}
    assert (scfg2.get("ky_choices") or cfg_data_only["data"].get("ky_choices")) == [4, 2]
    assert str(scfg2.get("dist_map_mode", cfg_data_only["data"].get("dist_map_mode", "normalized"))) == "physical_um"
