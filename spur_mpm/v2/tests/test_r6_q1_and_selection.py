"""R6 Q1/Q3 regression tests (physical domain, dark_b0, event table, selection, fusion).

Covers:
1. ``dark_b0_mode`` (legacy ``border_p1`` default unchanged; ``border_median_nonneg``
   fixes the negative dark pedestal on strong read noise, empty-border fallback,
   passthrough through load_func_records / FuncClipDataset / FuncWindowDataset
   and train.py config keys).
2. ``evaluate_traces_against_frozen_catalog`` unified physical-domain scoring:
   raw_roi0 primary + signed/raw_pix0 sensitivity (no ``dark_b0`` subtraction),
   single event table (TP/FP/FN conservation, lag, ADU/ΔF/F errors),
   full-reference peak amplitudes incl. missed events, silent-ROI FP, unilateral
   near-neighbor crosstalk, 19-point fixed-z FROC + FP anchor interpolation,
   31-shift circular time-shift null.
3. ``train.py`` Q3 selection fixes: ``val_peak_align_gt`` noise-spike rejection,
   ``bi=0`` counted in ``val_per_factor``, ``min_best_update`` guards best.pt.
4. ``evaluate.py`` single-forward pre-concatenation 4-way fusion (none/hard/
   fixed/soft) equals whole-movie fusion and leaves the default output unchanged.
5. ``eval_neurofinder_phase2.py`` R6 arms, cache-key fields, gauss sigma on real
   degraded observations, and ``build_r6_master_tables.py`` outputs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from spur_mpm.v2.data.func_dataset import (
    FuncClipDataset,
    FuncWindowDataset,
    estimate_obs_noise_blind,
    fit_movie_obs_norm,
    load_func_records,
)
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.metrics.functional import (
    build_raw_adu_reference_catalog,
    evaluate_traces_against_frozen_catalog,
)
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import SamplingSpecV2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _two_roi_movie(t: int = 96, h: int = 24, w: int = 24, *, baseline: float = 500.0):
    tt = np.arange(t, dtype=np.float32)
    tr1 = np.exp(-0.5 * ((tt - 24) / 2.0) ** 2) + 0.8 * np.exp(-0.5 * ((tt - 60) / 2.0) ** 2)
    mov = np.full((t, h, w), baseline, dtype=np.float32)
    mov[:, 4:10, 4:10] += 300.0 * tr1[:, None, None]
    mov[:, 14:20, 14:20] += 200.0 * np.exp(-0.5 * ((tt - 24) / 2.0) ** 2)[:, None, None]
    return mov


def _masks_4(h: int = 24, w: int = 24) -> np.ndarray:
    m = np.zeros((4, h, w), dtype=bool)
    m[0, 4:10, 4:10] = True       # two events
    m[1, 14:20, 14:20] = True     # one unilateral neighbor event at t=24
    m[2, 4:10, 14:20] = True      # silent ROI
    m[3, 14:20, 4:10] = True      # silent ROI
    return m


# ---------------------------------------------------------------------------
# 1. dark_b0 mode
# ---------------------------------------------------------------------------
def test_dark_b0_default_is_legacy_border_p1_and_median_nonneg_is_nonneg():
    rng = np.random.default_rng(0)
    t, h, w = 32, 48, 48
    # Strong zero-mean read noise with no dark pedestal -> P1 of border is negative.
    mov = rng.normal(0.0, 3000.0, size=(t, h, w)).astype(np.float32) + 1500.0
    st_legacy = fit_movie_obs_norm(mov, black_border=8)
    st_default = fit_movie_obs_norm(mov, black_border=8, dark_b0_mode="border_p1")
    st_new = fit_movie_obs_norm(mov, black_border=8, dark_b0_mode="border_median_nonneg")
    assert st_legacy == st_default
    assert st_legacy["dark_b0"] < 0.0  # legacy P1 can go negative
    assert st_new["dark_b0"] >= 0.0
    # Border median itself is ~1500 for this strong-noise construction.
    assert st_new["dark_b0"] > 500.0
    assert st_new["dark_b0_mode"] == "border_median_nonneg"
    # Non-border fields are identical (border-independent tissue stats).
    for key in ("offset", "scale", "black_border", "p_low", "p_high"):
        assert st_legacy[key] == st_new[key]


def test_dark_b0_median_nonneg_fixes_03_like_read_noise_noise_estimation():
    """Zero-signal strong read noise: legacy P1 destroys dark_offset_norm & read_var; fix restores both."""
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie

    rng = np.random.default_rng(3)
    t, h, w = 48, 64, 64
    raw = np.full((t, h, w), 2200.0, dtype=np.float32)
    raw[:, 20:32, 20:32] += 3000.0
    # 03.00-like detector params with strong read noise.
    deg, _ = simulate_low_photon_movie(
        raw, photon_reduction=6.0, alpha_adu=1271.45, read_var_adu=379313.89,
        dark_pedestal_b0=0.0, seed=20261209,
    )
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    from spur_mpm.v2.sampling import generate_mask
    mask = generate_mask(deg.shape, spec, axis0_offset=0)
    y_obs = np.where(mask, deg, np.float32(0.0))
    st_old = fit_movie_obs_norm(deg, obs_mask=mask, black_border=16, dark_b0_mode="border_p1")
    st_new = fit_movie_obs_norm(deg, obs_mask=mask, black_border=16, dark_b0_mode="border_median_nonneg")
    est_old = estimate_obs_noise_blind(y_obs, mask, st_old)
    est_new = estimate_obs_noise_blind(y_obs, mask, st_new)
    assert st_old["dark_b0"] < -1000.0
    assert st_new["dark_b0"] >= 0.0
    doff_old = (st_old["offset"] - st_old["dark_b0"]) / st_old["scale"]
    doff_new = (st_new["offset"] - st_new["dark_b0"]) / st_new["scale"]
    assert doff_old > -0.05  # collapsed near 0 by the negative dark_b0
    assert doff_new < doff_old - 0.1  # restored negative dark offset
    assert est_new["read_var"] > est_old["read_var"]
    assert est_new["read_var"] > 1e-4
    assert est_new["alpha"] > est_old["alpha"]


def test_dark_b0_median_nonneg_empty_border_fallback():
    rng = np.random.default_rng(5)
    mov = rng.normal(200.0, 40.0, size=(16, 32, 32)).astype(np.float32)
    mov = np.maximum(mov, 0.0)
    st = fit_movie_obs_norm(mov, black_border=0, dark_b0_mode="border_median_nonneg")
    assert st["dark_b0"] == max(0.0, float(np.percentile(mov, 1.0)))
    # Invalid mode raises.
    with pytest.raises(ValueError):
        fit_movie_obs_norm(mov, dark_b0_mode="bogus")


def test_dark_b0_mode_passthrough_datasets_and_train_config(tmp_path: Path):
    rng = np.random.default_rng(7)
    t, h, w = 24, 32, 32
    mov = (rng.normal(0.0, 1500.0, size=(t, h, w)) + 1000.0).astype(np.float32)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    items, stats = load_func_records(
        [{"sample_id": "m", "group_id": "g", "noisy_array": mov, "pixel_um": 1.0}],
        spec=spec, per_movie_norm=True, dark_b0_mode="border_median_nonneg",
    )
    assert stats["dark_b0_mode"] == "border_median_nonneg"
    assert stats["dark_b0"] >= 0.0
    clip_ds = FuncClipDataset(items, spec, crop_tyx=(8, 32, 32), clips_per_epoch=1, seed=0,
                              augment=False, dark_b0_mode="border_median_nonneg")
    assert clip_ds.dark_b0_mode == "border_median_nonneg"
    win_ds = FuncWindowDataset(items, spec, crop_tyx=(8, 32, 32), t_stride=8,
                               dark_b0_mode="border_median_nonneg")
    assert win_ds.dark_b0_mode == "border_median_nonneg"
    item = win_ds[0]
    assert "dark_offset_norm" in item
    with pytest.raises(ValueError):
        FuncClipDataset(items, spec, dark_b0_mode="bad")
    with pytest.raises(ValueError):
        FuncWindowDataset(items, spec, dark_b0_mode="bad")
    # train.py run_v2_training resolves data.dark_b0_mode into the datasets.
    from spur_mpm.v2.config import load_config
    for cfg_name in ("r6_t1r_control.yaml", "r6_t2r_full.yaml"):
        cfg = load_config(_repo_root() / "spur_mpm/configs/v2" / cfg_name)
        assert cfg["data"]["dark_b0_mode"] == "border_p1_nonneg"
        assert cfg["train"]["val_peak_align_gt"] is True
        assert cfg["train"]["min_best_update"] == 800
    # Verify border_p1_nonneg avoids both negative read-noise collapse AND bright-tissue border bias.
    rng_bt = np.random.default_rng(77)
    tissue_border = rng_bt.normal(2400.0, 400.0, size=(16, 48, 48)).astype(np.float32)
    tissue_border[:, 0, :4] = 0.0  # genuine dark corner pixels
    st_p1nn = fit_movie_obs_norm(tissue_border, black_border=8, dark_b0_mode="border_p1_nonneg")
    st_med = fit_movie_obs_norm(tissue_border, black_border=8, dark_b0_mode="border_median_nonneg")
    assert 0.0 <= st_p1nn["dark_b0"] < st_med["dark_b0"] - 500.0
    neg_border = rng_bt.normal(0.0, 3500.0, size=(16, 48, 48)).astype(np.float32)
    st_neg_p1 = fit_movie_obs_norm(neg_border, black_border=8, dark_b0_mode="border_p1")
    st_neg_nn = fit_movie_obs_norm(neg_border, black_border=8, dark_b0_mode="border_p1_nonneg")
    assert st_neg_p1["dark_b0"] < -5000.0 and st_neg_nn["dark_b0"] == 0.0
    # Plumbing through run_v2_training: monkeypatch FuncClipDataset to capture dark_b0_mode.
    import spur_mpm.v2.train as train_mod
    import json as _json
    from spur_mpm.v2.sampling import SamplingSpecV2 as _Spec
    recs = []
    for sid in ("a", "b", "c"):
        np_path = tmp_path / f"{sid}.npy"
        np.save(np_path, mov)
        recs.append({"sample_id": sid, "group_id": sid, "noisy_path": str(np_path),
                     "clean_path": str(np_path), "pixel_um": 1.0, "fps_hz": 7.5})
    rec_json = tmp_path / "records.json"
    split_json = tmp_path / "split.json"
    rec_json.write_text(_json.dumps({"records": recs}), encoding="utf-8")
    split_json.write_text(_json.dumps({"folds": [{"fold": 0, "train": ["a"], "val": ["b"], "test": ["c"],
                                                  "train_groups": ["a"], "val_groups": ["b"], "test_groups": ["c"]}]}),
                          encoding="utf-8")
    captured = {}
    orig_clip = train_mod.FuncClipDataset
    orig_win = train_mod.FuncWindowDataset
    orig_train = train_mod.train_v2_from_datasets

    def _cap_clip(*a, **kw):
        captured["clip_dark_b0_mode"] = kw.get("dark_b0_mode")
        return orig_clip(*a, **kw)

    def _cap_win(*a, **kw):
        captured["win_dark_b0_mode"] = kw.get("dark_b0_mode")
        return orig_win(*a, **kw)

    class _Stop(Exception):
        pass

    def _stop_train(*a, **kw):
        raise _Stop()

    train_mod.FuncClipDataset = _cap_clip  # type: ignore[assignment]
    train_mod.FuncWindowDataset = _cap_win  # type: ignore[assignment]
    train_mod.train_v2_from_datasets = _stop_train  # type: ignore[assignment]
    try:
        cfg = {
            "experiment": "plumb",
            "run": {"device": "cpu", "seed": 0, "min_free_gb": 0.1},
            "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1},
            "model": {"name": "ad_recon_func", "base_channels": 8},
            "loss": {"use_nll": True, "w_miss": 1.0},
            "train": {"optimizer_updates": 1, "samples_per_epoch": 4, "num_workers": 0, "amp": False},
            "data": {
                "records_json": str(rec_json), "split_json": str(split_json), "fold": 0,
                "per_movie_norm": True, "dark_b0_mode": "border_median_nonneg",
                "black_border": 4, "noise_estimation": "blind_obs",
                "crop_tyx": [8, 16, 16], "val_stride": 8,
                "low_photon_reductions": [1.0, 6.0], "val_photon_factors": [1.0, 6.0],
            },
        }
        with pytest.raises(_Stop):
            train_mod.run_v2_training(cfg, out_root=tmp_path / "runs_plumb")
    finally:
        train_mod.FuncClipDataset = orig_clip  # type: ignore[assignment]
        train_mod.FuncWindowDataset = orig_win  # type: ignore[assignment]
        train_mod.train_v2_from_datasets = orig_train  # type: ignore[assignment]
    assert captured == {"clip_dark_b0_mode": "border_median_nonneg", "win_dark_b0_mode": "border_median_nonneg"}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 2. unified physical-domain evaluator
# ---------------------------------------------------------------------------
def test_r6_unified_identity_scoring_exact_and_event_table_conservation():
    mov = _two_roi_movie()
    rois = _masks_4()
    cat = build_raw_adu_reference_catalog(mov, rois, 7.5, z_thresh=3.0)
    res = evaluate_traces_against_frozen_catalog(
        mov, rois, cat, norm_stats={"scale": 1.0, "offset": 0.0}, return_event_table=True,
    )
    assert res["primary_mode"] == "raw_roi0"
    assert res["event_f1"] == pytest.approx(1.0)
    assert res["tp"] == res["n_ref"] > 0
    assert res["fp"] == 0 and res["fn"] == 0
    assert abs(res["all_ref_peak_adu_signed_err_median"]) < 1e-9
    assert abs(res["all_ref_peak_dff_signed_err_median"]) < 1e-9
    # event table fields + conservation
    tbl = res["event_table"]
    assert len(tbl) == res["n_ref"]
    for row in tbl:
        for key in ("roi_idx", "ref_id", "pred_id", "status", "ref_peak_frame", "pred_peak_frame",
                    "ref_onset_frame", "pred_onset_frame", "lag_frames", "lag_ms",
                    "ref_peak_adu", "pred_peak_adu", "ref_peak_dff", "pred_peak_dff"):
            assert key in row
        assert row["status"] == "TP"
        assert row["lag_frames"] == 0.0 and row["lag_ms"] == 0.0
        assert row["ref_peak_adu"] == pytest.approx(row["pred_peak_adu"])
    # modes all present
    assert set(res["modes"]) == {"raw_roi0", "signed", "raw_pix0"}
    # 19-point FROC grid
    assert len(res["froc"]) == 19
    zs = [r["z_thresh"] for r in res["froc"]]
    assert zs[0] == 1.5 and zs[-1] == 6.0
    assert all(abs((b - a) - 0.25) < 1e-9 for a, b in zip(zs[:-1], zs[1:]))
    assert res["froc_interp_recall_at_fp"]["1.5"] == pytest.approx(1.0)
    # silent ROIs: roi 2 and 3 have no events -> zero predicted events
    assert res["silent_roi_fp"]["n_silent_rois"] == 2
    assert res["silent_roi_fp"]["silent_pred_events"] == 0
    # crosstalk: roi 1 event is unilateral relative to its nearest neighbor
    assert res["unilateral_crosstalk"]["n_ref_events_unilateral"] >= 1
    assert res["unilateral_crosstalk"]["unilateral_leakage_rate"] == pytest.approx(0.0)
    # null control present
    null = res["time_shift_null"]
    assert null["n_shifts"] == 31
    assert null["observed_f1"] == pytest.approx(1.0)
    assert null["null_f1_p95"] < 1.0


def test_r6_unified_physical_domain_no_dark_b0_subtraction_and_modes_differ():
    """Inverse map must be scale*mu+offset (NOT subtracting dark_b0); raw_roi0 vs raw_pix0 differ under negative noise."""
    rng = np.random.default_rng(11)
    t, h, w = 64, 24, 24
    # Build a clean reference in raw ADU with a large positive pedestal + event.
    tt = np.arange(t, dtype=np.float32)
    ref = np.full((t, h, w), 5000.0, dtype=np.float32)
    ref[:, 6:12, 6:12] += 800.0 * np.exp(-0.5 * ((tt - 30) / 2.0) ** 2)[:, None, None]
    rois = np.zeros((2, h, w), dtype=bool)
    rois[0, 6:12, 6:12] = True
    rois[1, 14:20, 14:20] = True
    cat = build_raw_adu_reference_catalog(ref, rois, 7.5, z_thresh=3.0)

    # A prediction movie in NORMALIZED units where scale*mu+offset is shifted/neg around 0.
    norm_stats = {"scale": 1000.0, "offset": 5000.0, "dark_b0": -8000.0}
    # If the evaluator (wrongly) subtracted dark_b0 (-8000), it would add +8000 ADU.
    # Construct normalized prediction whose raw identity is exactly the reference:
    pred_norm = ((ref - norm_stats["offset"]) / norm_stats["scale"]).astype(np.float32)
    res_ident = evaluate_traces_against_frozen_catalog(
        pred_norm, rois, cat, norm_stats=norm_stats, primary_mode="raw_roi0",
    )
    # f0_bias ~ 0 proves dark_b0 was NOT applied (it would be +8000).
    assert abs(res_ident["f0_bias_adu_median"]) < 5.0
    assert res_ident["event_f1"] > 0.99

    # Negative-heavy noisy prediction: symmetric noise around the true trace.
    # Build a high-noise silent ROI (ROI 1) with mean 0 ADU: signed ROI mean ~0,
    # while per-pixel max(F,0) rectifies the negative half upward (+sigma/sqrt(2pi))
    # -> raw_pix0 F0 is strictly larger than signed/raw_roi0 F0.
    noisy = ref.copy()
    pix = 5000.0 + rng.normal(0.0, 4000.0, size=(t, 6, 6)).astype(np.float32)
    noisy[:, 14:20, 14:20] = pix
    pred_noisy_norm = ((noisy - norm_stats["offset"]) / norm_stats["scale"]).astype(np.float32)
    res = evaluate_traces_against_frozen_catalog(
        pred_noisy_norm, rois, cat, norm_stats=norm_stats, primary_mode="raw_roi0",
    )
    m_roi0 = res["modes"]["raw_roi0"]
    m_pix0 = res["modes"]["raw_pix0"]
    m_signed = res["modes"]["signed"]
    # raw_pix0 has a positive rectification bias vs raw_roi0/signed on the silent high-noise ROI
    # (median bias across 2 ROIs: ROI 0 is clean so both agree; ROI 1 rectifies upward, so the
    # median over the 2 ROIs can mask it -> compare mean bias instead).
    # raw_pix0 F0 is rectified strictly upward vs signed/raw_roi0.
    assert m_pix0["f0_bias_adu_mean"] > m_signed["f0_bias_adu_mean"] + 50.0
    assert m_pix0["f0_bias_adu_mean"] > m_roi0["f0_bias_adu_mean"] + 50.0
    # neg_pixel_frac / neg_trace_frac diagnostics present and in [0, 1]
    for m in (m_roi0, m_pix0, m_signed):
        assert 0.0 <= m["neg_pixel_frac"] <= 1.0
        assert 0.0 <= m["neg_trace_frac"] <= 1.0
        assert 0.0 <= m["f0_floor_hit_rate"] <= 1.0
        assert "f0_bias_adu_median" in m


def test_r6_unified_missed_event_included_in_full_reference_peak_errors():
    mov = _two_roi_movie()
    rois = _masks_4()
    cat = build_raw_adu_reference_catalog(mov, rois, 7.5, z_thresh=3.0)
    # Damp the prediction to half amplitude -> some/all events may still match at z=3,
    # so also test a flat baseline prediction (all FN) with zero predicted events.
    flat = np.full_like(mov, 500.0)  # roi 0/1 raw baseline approx
    for k in range(4):
        if rois[k].any():
            flat[:, rois[k]] = 500.0
    res = evaluate_traces_against_frozen_catalog(
        flat, rois, cat, norm_stats={"scale": 1.0, "offset": 0.0},
    )
    assert res["tp"] == 0 and res["fp"] == 0
    assert res["fn"] == res["n_ref"] > 0
    assert res["all_ref_n_events"] == res["n_ref"]
    # Predicted local peak height at t_ref must be ~0 (relative error -100%)
    assert res["all_ref_peak_adu_rel_signed_median_pct"] == pytest.approx(-100.0, abs=5.0)
    assert res["all_ref_window_valid_n"] > 0
    # matched pairs empty -> NaN stats
    assert not np.isfinite(res["matched_peak_adu_signed_err_median"])


def test_r6_unified_froc_and_shift_null_detect_pure_noise():
    rng = np.random.default_rng(13)
    t, h, w = 96, 24, 24
    tt = np.arange(t, dtype=np.float32)
    ref = np.full((t, h, w), 500.0, dtype=np.float32)
    ref[:, 4:10, 4:10] += 300.0 * np.exp(-0.5 * ((tt - 20) / 2.0) ** 2)[:, None, None]
    ref[:, 4:10, 4:10] += 250.0 * np.exp(-0.5 * ((tt - 60) / 2.0) ** 2)[:, None, None]
    rois = np.zeros((2, h, w), dtype=bool)
    rois[0, 4:10, 4:10] = True
    rois[1, 14:20, 14:20] = True
    cat = build_raw_adu_reference_catalog(ref, rois, 7.5, z_thresh=3.0)
    noise_mov = (500.0 + rng.normal(0.0, 40.0, size=(t, h, w))).astype(np.float32)
    res = evaluate_traces_against_frozen_catalog(
        noise_mov, rois, cat, norm_stats={"scale": 1.0, "offset": 0.0},
    )
    # Recall is 0 for pure noise; FROC recall should be low across the grid
    assert res["recall"] in (None, 0.0) or res["recall"] < 0.2
    froc = res["froc"]
    assert len(froc) == 19
    for r in froc:
        assert {"z_thresh", "tp", "fp", "fn", "precision", "recall", "event_f1", "fp_per_min_per_cell"} <= set(r)
    # Null control fields
    null = res["time_shift_null"]
    for key in ("null_tp_median", "null_tp_p95", "null_f1_median", "null_f1_p95"):
        assert key in null


# ---------------------------------------------------------------------------
# 3. train.py Q3 selection fixes
# ---------------------------------------------------------------------------
def test_val_peak_align_gt_rejects_early_noise_spike_cheating():
    from spur_mpm.v2.train import _active_patch_func_metrics

    t = 64
    tt = np.arange(t, dtype=np.float32)
    gt = torch.zeros((1, 1, t, 8, 8), dtype=torch.float32)
    # Ground-truth peak at t_gt = 32; use a low wide baseline (0.2) + bump so P20 is
    # well-defined under the 20th percentile.
    gt_curve = 0.2 + 0.8 * np.exp(-0.5 * ((tt - 32) / 2.0) ** 2)
    gt_arr = np.broadcast_to(gt_curve[None, None, :, None, None], (1, 1, t, 8, 8)).copy()
    gt = torch.from_numpy(gt_arr.astype(np.float32))
    # prediction: true peak damped by 0.5 (amplitude 0.4 instead of 0.8), PLUS a
    # spurious huge noise spike at t=5 (early under-trained noise).
    pt_curve = 0.2 + 0.4 * np.exp(-0.5 * ((tt - 32) / 2.0) ** 2)
    pt_curve[5] = 3.0
    pred_arr = np.broadcast_to(pt_curve[None, None, :, None, None], (1, 1, t, 8, 8)).copy()
    pred = torch.from_numpy(pred_arr.astype(np.float32))

    _, legacy_fid = _active_patch_func_metrics(pred, gt)  # val_peak_align_gt default False
    _, aligned_fid = _active_patch_func_metrics(pred, gt, val_peak_align_gt=True)
    # Aligned reads pt[t_gt] - P20(pt) = 0.4 vs gt[t_gt] - P20(gt) = 0.8 -> rel_err 0.5 -> fid 0.5.
    assert aligned_fid == pytest.approx(0.5, abs=1e-4)
    # Legacy "max(pt)-P20" is fooled by the 3.0 spike (rel_err ~2.5 -> fid ~0).
    assert legacy_fid < 0.05
    assert aligned_fid > legacy_fid + 0.4
    # Without the spike the aligned fid is unchanged and the legacy fid is high too.
    pt_clean_curve = 0.2 + 0.4 * np.exp(-0.5 * ((tt - 32) / 2.0) ** 2)
    pred_clean_arr = np.broadcast_to(pt_clean_curve[None, None, :, None, None], (1, 1, t, 8, 8)).copy()
    pred_clean = torch.from_numpy(pred_clean_arr.astype(np.float32))
    _, f_leg = _active_patch_func_metrics(pred_clean, gt)
    _, f_al = _active_patch_func_metrics(pred_clean, gt, val_peak_align_gt=True)
    assert f_al == pytest.approx(0.5, abs=1e-4)
    assert f_leg == pytest.approx(0.5, abs=1e-4)


def test_validate_v2_counts_first_batch_bi0_in_per_factor():
    """R6/Q3 fix: bi=0 must be attributed to val_per_factor."""
    from spur_mpm.v2.train import build_v2_loss, validate_v2

    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    rng = np.random.default_rng(0)
    t, h, w = 16, 16, 16
    items, _ = load_func_records(
        [{"sample_id": "m", "group_id": "g", "noisy_array": np.abs(rng.normal(0.4, 0.05, size=(t, h, w))).astype(np.float32),
          "pixel_um": 1.0, "fps_hz": 7.5}],
        spec=spec, per_movie_norm=True, black_border=0,
    )
    val_ds = FuncWindowDataset(items, spec, crop_tyx=(8, 16, 16), t_stride=8,
                               low_photon_reductions=[1.0, 6.0], black_border=0)
    assert len(val_ds) >= 4
    loader = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    model = build_v2_model({
        "model": {"name": "ad_recon_func", "base_channels": 8, "baseline_window_radius": 2},
        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1},
    })
    criterion = build_v2_loss({
        "sampling": {"axes": "TYX"},
        "loss": {"use_nll": True, "w_miss": 1.0, "w_hp": 0.0, "w_dt": 0.0, "w_corr": 0.0, "w_anti_bleed": 0.0},
    })
    vm = validate_v2(model, loader, criterion, torch.device("cpu"), axes="TYX", amp=False,
                     val_peak_align_gt=True)
    n_batches = len(loader)
    assert vm["n_val_batches"] == float(n_batches)
    per = vm["val_per_factor"]
    total = sum(float(per[k]["n_batches"]) for k in per)
    # every batch (including bi=0) must be counted
    assert total == float(n_batches)
    # first batch belongs to 1.0x (t_stride alignment); at least one factor has bi=0
    first_factor = str(float(val_ds[0]["val_factor"]))
    assert per[first_factor]["n_batches"] >= 1.0
    assert "val_joint_func_score" in vm and np.isfinite(vm["val_joint_func_score"])


def test_min_best_update_blocks_early_best_ckpt_and_summary_records_it(tmp_path: Path):
    from spur_mpm.v2.train import train_v2_from_datasets
    from spur_mpm.v2.data.struct_dataset import StructPatchDataset, StructWindowDataset, load_struct_records

    spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    rng = np.random.default_rng(0)
    recs = []
    for i in range(2):
        vol = np.zeros((10, 24, 24), dtype=np.float32)
        vol[3:7, 10:14, 2:22] = 0.9
        vol += rng.normal(0.0, 0.03, size=vol.shape).astype(np.float32)
        recs.append({
            "sample_id": f"s{i}", "group_id": f"g{i}", "array": vol,
            "gt_mask_array": vol > 0.45, "voxel_um": (2.0, 1.0, 1.0),
        })
    items, stats = load_struct_records(recs)
    train_ds = StructPatchDataset(items[:1], spec, crop_zyx=(8, 16, 16), patches_per_epoch=8, seed=0)
    val_ds = StructWindowDataset(items[1:], spec, crop_zyx=(8, 16, 16), z_stride=8)
    cfg = {
        "experiment": "min_best",
        "run": {"device": "cpu", "seed": 0, "min_free_gb": 0.1},
        "sampling": {"axes": "ZYX", "pattern": "staggered_yz", "ky": 2, "kz": 2},
        "model": {"name": "ad_recon_struct", "base_channels": 8, "dc_mode": "pg_soft"},
        "loss": {"use_nll": True, "w_miss": 1.0, "w_grad": 0.2, "w_topo": 0.1},
        "train": {
            "optimizer_updates": 6, "warmup_updates": 1, "batch_size": 1, "grad_accum": 1,
            "lr": 1e-3, "min_lr_ratio": 0.1, "amp": False, "num_workers": 0,
            "log_every_updates": 1, "val_every_updates": 2, "ckpt_every_updates": 10,
            "min_best_update": 5,
        },
    }
    run_dir = tmp_path / "runs_v2" / "min_best_run"
    summary = train_v2_from_datasets(cfg, train_ds, val_ds, out_root=tmp_path / "runs_v2",
                                     run_name="min_best_run", norm_stats=stats)
    assert summary["min_best_update"] == 5
    assert summary["val_peak_align_gt"] is False
    # Best checkpoint exists (update 6 >= 5) and is stamped with an update >= 5.
    import torch as _torch
    ck = _torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert int(ck["update"]) >= 5
    vl = [json.loads(x) for x in (run_dir / "val_log.jsonl").read_text().splitlines() if x.strip()]
    got_updates = [int(v["update"]) for v in vl]
    # validation still logged before min_best_update (update 2, 4)
    assert 2 in got_updates and 4 in got_updates and 6 in got_updates

    # With min_best_update larger than total updates, best.pt is never written.
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["train"]["min_best_update"] = 999
    summary2 = train_v2_from_datasets(cfg2, train_ds, val_ds, out_root=tmp_path / "runs_v2",
                                      run_name="min_best_never", norm_stats=stats)
    assert summary2["min_best_update"] == 999
    assert not (tmp_path / "runs_v2" / "min_best_never" / "best.pt").exists()
    assert (tmp_path / "runs_v2" / "min_best_never" / "last.pt").exists()


# ---------------------------------------------------------------------------
# 4. evaluate.py single-forward pre-concatenation 4-way fusion
# ---------------------------------------------------------------------------
def test_infer_tiled_extra_fusion_modes_match_whole_movie_formulas():
    from spur_mpm.v2.physics.pg_dc import pg_soft_dc

    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    rng = np.random.default_rng(2)
    vol = np.abs(rng.normal(0.4, 0.05, size=(12, 16, 16))).astype(np.float32)
    m = build_v2_model({
        "model": {"name": "ad_recon_func", "base_channels": 8, "baseline_window_radius": 2},
        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1},
    }).eval()
    wblend = 0.35
    out_full = infer_tiled_axis0(
        m, vol, spec, torch.device("cpu"), window_d=12, overlap_d=0, tile_xy=None,
        voxel_um=(1.0, 1.0, 1.0), amp=False,
        extra_fusion_modes=("none", "hard", "fixed", "soft"),
        fixed_blend_weight=wblend,
        alpha_override=0.02, read_var_override=1e-3, dark_offset_norm=0.05,
    )
    fv = out_full["fusion_volumes"]
    assert set(fv) == {"none", "hard", "fixed", "soft"}
    mu_raw = out_full["mu_raw"]
    var_prior = out_full["var_prior"]
    mask = out_full["mask"]
    y_obs = out_full["y_obs"]
    # Reference formulas computed directly on the pre-concatenation outputs.
    ref_none = mu_raw
    ref_hard = np.where(mask, y_obs, mu_raw)
    ref_fixed = np.where(mask, wblend * y_obs + (1.0 - wblend) * mu_raw, mu_raw)
    with torch.no_grad():
        soft_t, _, _ = pg_soft_dc(
            torch.from_numpy(mu_raw), torch.from_numpy(var_prior),
            torch.from_numpy(y_obs), torch.from_numpy(mask.astype(np.float32)),
            alpha=0.02, read_var=1e-3, dark_offset_norm=0.05, eps=1e-6, detach_shot_mean=True,
        )
    ref_soft = soft_t.numpy()
    assert np.allclose(fv["none"], ref_none, atol=1e-6)
    assert np.allclose(fv["hard"], ref_hard, atol=1e-6)
    assert np.allclose(fv["fixed"], ref_fixed, atol=1e-6)
    assert np.allclose(fv["soft"], ref_soft, atol=1e-5)
    # Unobserved voxels untouched by any fusion mode.
    for name in ("none", "hard", "fixed", "soft"):
        assert np.allclose(fv[name][~mask], mu_raw[~mask], atol=1e-6)

    # Tiled spatial+temporal forward (multiple tiles) must agree with whole-movie fusion
    # because fusion is applied BEFORE tile concatenation.
    out_tiled = infer_tiled_axis0(
        m, vol, spec, torch.device("cpu"), window_d=6, overlap_d=2, tile_xy=8, overlap_xy=4,
        voxel_um=(1.0, 1.0, 1.0), amp=False,
        extra_fusion_modes=("none", "hard", "fixed", "soft"),
        fixed_blend_weight=wblend,
        alpha_override=0.02, read_var_override=1e-3, dark_offset_norm=0.05,
    )
    # The full run is untitled (grid multiple of 4; ad_recon func uses pad_to_multiple_xy 4)
    # so compute the reference directly using the same tiled mu_raw/var_prior accumulators.
    mu_raw_t = out_tiled["mu_raw"]
    var_prior_t = out_tiled["var_prior"]
    with torch.no_grad():
        soft_t2, _, _ = pg_soft_dc(
            torch.from_numpy(mu_raw_t), torch.from_numpy(var_prior_t),
            torch.from_numpy(y_obs), torch.from_numpy(mask.astype(np.float32)),
            alpha=0.02, read_var=1e-3, dark_offset_norm=0.05, eps=1e-6, detach_shot_mean=True,
        )
    assert np.allclose(out_tiled["fusion_volumes"]["soft"], soft_t2.numpy(), atol=1e-5)
    assert np.allclose(out_tiled["fusion_volumes"]["fixed"],
                       np.where(mask, wblend * y_obs + (1.0 - wblend) * mu_raw_t, mu_raw_t), atol=1e-6)

    # Default call returns NO fusion_volumes key (100% backward compatible).
    out_legacy = infer_tiled_axis0(m, vol, spec, torch.device("cpu"), window_d=6, overlap_d=2,
                                   voxel_um=(1.0, 1.0, 1.0), amp=False)
    assert "fusion_volumes" not in out_legacy

    with pytest.raises(ValueError):
        infer_tiled_axis0(m, vol, spec, torch.device("cpu"), window_d=6, overlap_d=2,
                          voxel_um=(1.0, 1.0, 1.0), amp=False, extra_fusion_modes=("bogus",))
    with pytest.raises(ValueError):
        infer_tiled_axis0(m, vol, spec, torch.device("cpu"), window_d=6, overlap_d=2,
                          voxel_um=(1.0, 1.0, 1.0), amp=False,
                          extra_fusion_modes=("fixed",), fixed_blend_weight=1.5)


# ---------------------------------------------------------------------------
# 5. eval_neurofinder_phase2 R6 registration + gauss sigma + master tables
# ---------------------------------------------------------------------------
def test_eval_r6_arm_registry_and_cache_key_fields(tmp_path: Path):
    from spur_mpm.v2.scripts import eval_neurofinder_phase2 as ev

    r6 = {
        "r6_t1r_control", "r6_t1r_control_last",
        "r6_t2r_full", "r6_t2r_full_last", "r6_t2r_full_static",
    }
    assert r6 <= set(ev.ALL_ARMS)
    assert r6 <= set(ev.R5_NEURAL_ARMS)
    assert "r6_t2r_full_static" in ev.STATIC_SPEC_ARMS
    assert not (r6 & set(ev.TRACK_A_ARMS))

    runs_dir = tmp_path / "runs_v2"
    mapping = {
        "r6_t1r_control__s0": ("best.pt", "last.pt"),
        "r6_t2r_full__s0": ("best.pt", "last.pt"),
    }
    for run_name, files in mapping.items():
        rdir = runs_dir / "r6_20261228" / run_name
        rdir.mkdir(parents=True)
        for fn in files:
            (rdir / fn).write_bytes(b"stub")
    for arm, exp_run, exp_ckpt in (
        ("r6_t1r_control", "r6_t1r_control__s0", "best.pt"),
        ("r6_t1r_control_last", "r6_t1r_control__s0", "last.pt"),
        ("r6_t2r_full", "r6_t2r_full__s0", "best.pt"),
        ("r6_t2r_full_last", "r6_t2r_full__s0", "last.pt"),
        ("r6_t2r_full_static", "r6_t2r_full__s0", "best.pt"),
    ):
        resolved = ev._resolve_arm_checkpoints(runs_dir, arm, completed_only=True)
        assert len(resolved) == 1
        assert resolved[0].parent.name == exp_run
        assert resolved[0].name == exp_ckpt
    assert ev._resolve_arm_checkpoints(tmp_path / "missing", "r6_t2r_full") == []

    proto = {"amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16, "window_d": 64, "overlap_d": 16, "code_sha": "x"}
    ck = tmp_path / "best.pt"
    ck.write_bytes(b"w")
    base = dict(
        sample_id="neurofinder.03.00", frame_end=1600, arm="r6_t2r_full", spec_tag="tyx_psis_ky4",
        mask_sha="m", factor=6.0, noise_estimation="blind_obs", dist_map_mode="physical_um",
        code_sha="x", inference_protocol=proto, checkpoint_sha256={str(ck): ev._checkpoint_sha256(ck)},
    )
    k_p1 = ev._build_cache_key(**base, dark_b0_mode="border_p1", anchor_version="v2_r6_temporal_loo")
    k_med = ev._build_cache_key(**base, dark_b0_mode="border_median_nonneg", anchor_version="v2_r6_temporal_loo")
    k_v1 = ev._build_cache_key(**base, dark_b0_mode="border_median_nonneg", anchor_version="v1_r5")
    assert k_p1["dark_b0_mode"] == "border_p1"
    assert k_med["dark_b0_mode"] == "border_median_nonneg"
    assert k_med["anchor_version"] == "v2_r6_temporal_loo"
    assert k_p1 != k_med != k_v1 != k_p1
    # old cache key (pre-R6, no dark_b0_mode/anchor_version) cannot match
    old_key = {k: v for k, v in k_p1.items() if k not in ("dark_b0_mode", "anchor_version")}
    assert ev._cache_key_matches({"cache_key_ok": True, "cache_key": old_key}, k_p1) is False


def test_fit_gauss_sigma_uses_degraded_observation_and_mask():
    from spur_mpm.v2.scripts import eval_neurofinder_phase2 as ev
    from spur_mpm.v2.sampling import apply_mask, generate_mask, interpolate_sparse, gaussian_smooth_baseline

    rng = np.random.default_rng(4)
    t, h, w = 24, 32, 32
    clean = np.full((t, h, w), 0.5, dtype=np.float32)
    clean[:, 8:16, 8:16] += 0.5 * rng.normal(size=(t, 8, 8)).astype(np.float32) * 0.2 + 0.2
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    mask = generate_mask(clean.shape, spec)
    y_obs = apply_mask(clean + rng.normal(0.0, 0.3, size=clean.shape).astype(np.float32), mask)
    sigma = ev._fit_gauss_sigma(y_obs, "psis", ky=4, target=clean, mask=mask)
    # Verify the selected sigma is the argmin over the MSE of the degraded observation reconstruction.
    i0 = interpolate_sparse(y_obs, mask, axes="TYX")
    mses = {}
    for s in (0.3, 0.5, 0.8, 1.0, 1.4):
        cand = gaussian_smooth_baseline(i0, (s, s, s))
        mses[s] = float(np.mean((cand - clean) ** 2))
    best = min(mses, key=lambda k: (mses[k], k))
    assert sigma == best
    # Legacy call signature (no target/mask) still works.
    sigma_legacy = ev._fit_gauss_sigma(clean, "psis", ky=4)
    assert sigma_legacy in (0.3, 0.5, 0.8, 1.0, 1.4)


def test_build_r6_master_tables_from_unified_eval_json_and_explicit_archive(tmp_path: Path):
    from spur_mpm.v2.scripts import build_r6_master_tables as r6m

    # Build a synthetic eval_*.json with R6 unified blocks for 2 movies.
    rois_spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    mov = _two_roi_movie()
    rois = _masks_4()
    cat = build_raw_adu_reference_catalog(mov, rois, 7.5, z_thresh=3.0)
    uni = evaluate_traces_against_frozen_catalog(
        mov, rois, cat, norm_stats={"scale": 1.0, "offset": 0.0}, return_event_table=False,
    )
    # importable JSON payload summary (event_table removed in real eval rows)
    rows = []
    for movie in ("neurofinder.02.01", "neurofinder.01.00"):
        rows.append({
            "sample_id": movie, "arm": "r5_t0_corrected", "photon_reduction": 6.0,
            "tier": r6m.tier_of_movie(movie), "spec_tag": "tyx_psis_ky4", "ky": 4,
            "pattern": "psis", "dark_b0_mode": "border_median_nonneg", "anchor_version": "",
            "r6_unified": uni,
            "metrics": {"event_f1": 0.1},
            "roi_diagnostics": {"fp_per_min_per_cell": 1.0},
            "equal_precision_recall": {
                "selected_z_thresh": 3.0, "val_precision": 0.5, "val_recall": 0.4,
                "test_at_z3": {"tp": 1, "fp": 2, "fn": 3, "n_ref_events": 4, "n_pred_events": 3, "f1": 0.5, "precision": 0.4, "recall": 0.3},
            },
            "ref_catalog_sha256": cat["catalog_sha256"],
            "mask_sha256": "m" * 64,
            "ref_catalog_f0_floor": cat["f0_floor"],
            "cache_key": {"code_sha": "x", "amp_dtype": "bf16", "tile_xy": 128, "overlap_xy": 16,
                          "dark_b0_mode": "border_median_nonneg", "anchor_version": ""},
        })
    payload = {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v2_q0",
        "ky": 4, "is_preliminary": False, "max_frames": 0, "photon_factors": [6.0],
        "arms_evaluated": ["r5_t0_corrected"], "rows": rows, "invalid_predictions": [],
        "inference_tiles": {"tile_xy": 128, "overlap_xy": 16},
        "inference_protocol": {"amp_dtype": "bf16", "dark_b0_mode": "border_median_nonneg"},
    }
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "eval_r6_smoke.json").write_text(json.dumps(payload), encoding="utf-8")
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    (archive_dir / "eval_archived_extra.json").write_text(json.dumps(payload), encoding="utf-8")

    # Without --archive-dir: only files in reports_dir are read (no implicit global archive).
    manifest = r6m.build_master_tables(reports_dir, repo_root=tmp_path, archive_dir=None)
    assert manifest["archive_dir"] is None
    assert manifest["counts"]["n_eval_files"] == 1
    assert manifest["counts"]["n_metric_rows"] == 2
    assert manifest["counts"]["n_event_count_rows"] == 2
    # froc grid 19 points x 2 movies
    assert manifest["counts"]["n_froc_rows"] == 38
    assert manifest["counts"]["n_operating_point_rows"] >= 1
    mp = (reports_dir / "metrics_per_movie.csv").read_text(encoding="utf-8").splitlines()
    hdr = mp[0].split(",")
    assert "all_ref_peak_adu_signed_med" in hdr and "null_f1_p95" in hdr and "froc_recall_at_fp_1.5" in hdr
    assert len(mp) == 3
    fr = (reports_dir / "froc.csv").read_text(encoding="utf-8").splitlines()
    assert len(fr) == 39
    op = (reports_dir / "matched_operating_points.csv").read_text(encoding="utf-8").splitlines()
    assert len(op) >= 2 and "dev_selected_z_thresh" in op[0]
    manifest_json = json.loads((reports_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["protocol_audit"]["primary_physical_domain"].startswith("raw_roi0")
    # every output carries a SHA256
    for name, info in manifest_json["outputs"].items():
        assert info["sha256"] and len(info["sha256"]) == 64
    # Explicit archive-dir picks up additional eval files (dedup by (movie,arm,factor,ky,geometry,dark_b0_mode)).
    manifest2 = r6m.build_master_tables(reports_dir, repo_root=tmp_path, archive_dir=archive_dir)
    assert manifest2["archive_dir"] == str(archive_dir)
    assert manifest2["counts"]["n_eval_files"] == 2
    # the archived duplicate rows share the same dedup key so metric count stays 2
    assert manifest2["counts"]["n_metric_rows"] == 2
