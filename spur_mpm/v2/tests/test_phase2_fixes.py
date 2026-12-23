"""Unit tests for Phase 2 (Neurofinder) Review R1 P2 fixes (R1-08 through R1-12)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from spur_mpm.v2.config import load_config
from spur_mpm.v2.data.func_dataset import (
    FuncClipDataset,
    FuncWindowDataset,
    load_func_records,
    parse_neurofinder_info,
    simulate_low_photon_movie,
)
from spur_mpm.v2.losses.functional import FunctionalFidelityLoss
from spur_mpm.v2.metrics.functional import (
    compute_dff,
    evaluate_functional_movie,
    evaluate_single_neuron_traces,
    to_physical_positive_fluorescence,
)
from spur_mpm.v2.models.vessel_seg3d import EvalVesselSeg3D, TrainPriorSegHead3D
from spur_mpm.v2.sampling import SamplingSpecV2
from spur_mpm.v2.scripts.launch_neurofinder_phase2 import (
    _release_claim,
    _select_fitting_dynamic_job,
    build_wave1_jobs,
)


def test_r1_08_memmap_lazy_loading_and_single_stream_alias(tmp_path: Path):
    arr = (1000.0 + np.random.default_rng(0).normal(0, 10, size=(80, 32, 32))).astype(np.float32)
    npy_path = tmp_path / "movie.npy"
    np.save(npy_path, arr)

    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    records = [{"sample_id": "nf_00", "group_id": "mouse_a", "noisy_path": str(npy_path)}]
    items, stats = load_func_records(records, spec=spec, per_movie_norm=True)

    assert len(items) == 1
    assert items[0]["lazy_norm"] is True
    assert isinstance(items[0]["noisy"], np.memmap)
    assert items[0]["clean"] is items[0]["noisy"]  # single-stream zero copy!
    assert "dark_b0" in items[0]["norm_stats"]
    assert items[0]["norm_stats"]["offset"] != items[0]["norm_stats"]["dark_b0"]

    ds = FuncClipDataset(items, spec, crop_tyx=(32, 16, 16), clips_per_epoch=4, seed=1)
    sample = ds[0]
    assert sample["target"].shape == (1, 32, 16, 16)
    assert float(sample["target"].min()) >= -0.21
    assert float(sample["target"].max()) <= 4.01


def test_track_b_injects_in_physical_domain_before_normalization(tmp_path: Path):
    raw = np.full((80, 32, 32), 1200.0, dtype=np.float32)
    raw[:, 12:20, 12:20] = 2400.0
    path = tmp_path / "raw.npy"
    np.save(path, raw.astype(np.uint16))
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    items, _ = load_func_records(
        [{"sample_id": "nf", "group_id": "mouse", "noisy_path": str(path)}],
        spec=spec, per_movie_norm=True,
        noise_stats_by_movie={"nf": {"alpha_adu": 2.0, "read_var_adu": 4.0, "dark_pedestal_b0": 1000.0}},
    )
    ds = FuncClipDataset(
        items, spec, crop_tyx=(16, 16, 16), clips_per_epoch=1, seed=3, low_photon_reduction=6.0,
        noise_estimation="calibrated_metadata",
    )
    sample = ds[0]
    assert torch.isfinite(sample["y_obs"]).all()
    assert float(sample["target"].mean()) > -0.21
    assert float(sample["y_obs"].std()) > 1e-4
    # With the explicit calibrated-metadata path the injected PG-DC parameters in
    # normalized units are alpha_adu * factor / scale and read_var_adu * factor^2 /
    # scale^2, where scale is the clip's obs-only normalisation scale (R4-01 P0-1).
    assert sample["noise_source"] == "calibrated_metadata"
    assert float(sample["alpha_override"]) > 0.0
    assert float(sample["read_var_override"]) > 0.0
    assert float(sample["dark_offset_norm"]) > 0.0
    assert float(np.asarray(items[0]["raw_noisy"])[0, 0, 0]) == 1200.0


def test_r1_09_per_movie_obs_only_norm_and_physical_positive_dff():
    rng = np.random.default_rng(1)
    # Lab A: offset ~500, scale ~200; Lab B: offset ~5000, scale ~2000 (10x gain shift!)
    t, h, w = 80, 16, 16
    base_a = np.full((t, h, w), 500.0, dtype=np.float32) + rng.normal(0, 5, (t, h, w)).astype(np.float32)
    base_b = np.full((t, h, w), 5000.0, dtype=np.float32) + rng.normal(0, 50, (t, h, w)).astype(np.float32)
    # Inject identical 100% ΔF/F spike into ROI in both labs
    base_a[30:36, 4:8, 4:8] += 500.0
    base_b[30:36, 4:8, 4:8] += 5000.0

    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    items, _ = load_func_records(
        [
            {"sample_id": "labA", "group_id": "A", "noisy_array": base_a},
            {"sample_id": "labB", "group_id": "B", "noisy_array": base_b},
        ],
        spec=spec,
        per_movie_norm=True,
    )
    # Per-movie normalization keeps both labs in O(1) range despite 10x raw ADU shift
    assert abs(float(items[0]["noisy"].mean()) - float(items[1]["noisy"].mean())) < 0.2

    # Un-normalizing back to physical positive domain prevents F0 ~ 0 blowup
    phys_b = to_physical_positive_fluorescence(items[1]["clean"], norm_stats=items[1]["norm_stats"])
    assert float(phys_b.min()) >= 0.0
    roi = np.zeros((1, h, w), dtype=bool)
    roi[0, 4:8, 4:8] = True
    ev = evaluate_functional_movie(
        items[1]["clean"],
        items[1]["clean"],
        roi,
        fps_hz=7.5,
        norm_stats=items[1]["norm_stats"],
    )
    assert np.isfinite(ev["dff_pearson_median"]) and ev["dff_pearson_median"] > 0.999


def test_r1_10_neurofinder_info_parser_and_7hz_config(tmp_path: Path):
    info_p = tmp_path / "info.json"
    info_p.write_text(json.dumps({"rate-hz": 7.0, "pixels-per-micron": 0.8}), encoding="utf-8")
    parsed = parse_neurofinder_info(info_p)
    assert np.isclose(parsed["fps_hz"], 7.0)
    assert np.isclose(parsed["pixel_um"], 1.25)

    # Verify base_func.yaml aligns with 7-8 Hz GCaMP6s requirements
    cfg = load_config("spur_mpm/configs/v2/base_func.yaml")
    assert cfg["data"]["crop_tyx"][0] >= 64
    assert 16 <= cfg["model"]["baseline_window_radius"] <= 20
    assert cfg["loss"]["hp_window"] >= 21
    assert cfg["loss"]["temporal_pool_size"] >= 4

    # Verify ±250 ms event tolerance at 7.5 Hz -> ±2 frames (lag=3 frames must NOT match)
    t = 120
    gt = np.zeros((1, t), dtype=np.float64)
    pr_ok = np.zeros((1, t), dtype=np.float64)
    pr_late = np.zeros((1, t), dtype=np.float64)
    for k in range(3):
        c = 25 + k * 30
        gt[0, c] = 5.0
        pr_ok[0, c + 1] = 5.0   # +1 frame (~133 ms <= 250 ms)
        pr_late[0, c + 4] = 5.0  # +4 frames (~533 ms > 250 ms)
    ev_ok = evaluate_single_neuron_traces(pr_ok, gt, fps_hz=7.5, match_tol_ms=250.0)
    ev_late = evaluate_single_neuron_traces(pr_late, gt, fps_hz=7.5, match_tol_ms=250.0)
    assert ev_ok["event_f1"] == 1.0
    assert ev_late["event_f1"] == 0.0


def test_r1_11_functional_loss_uses_missing_mask_and_block_pooling():
    loss_fn = FunctionalFidelityLoss(w_miss=1.0, w_hp=0.5, w_dt=0.3, temporal_pool_size=4)
    target = torch.zeros(1, 1, 32, 32, 32)
    mu = torch.zeros(1, 1, 32, 32, 32, requires_grad=True)
    log_var = torch.full((1, 1, 32, 32, 32), -4.0)
    mask = torch.zeros(1, 1, 32, 32, 32)
    mask[:, :, :, ::4, :] = 1.0  # 25% observed

    # Perturb only missing rows -> `miss` term must be strictly > 0!
    mu_miss = mu.clone().detach()
    mu_miss[:, :, :, 1::4, :] = 0.5
    mu_miss.requires_grad_(True)
    res = loss_fn({"mu": mu_miss, "log_var": log_var}, target, mask=mask)
    assert float(res["miss"].item()) > 0.1
    res["loss"].backward()
    assert mu_miss.grad is not None and torch.isfinite(mu_miss.grad).all()


def test_wave1_l1_baselines_disable_all_functional_losses_and_keep_effective_batch():
    jobs = {job.arm: job for job in build_wave1_jobs()}
    for arm in ("iris_static_ky4", "unet3d_l1_static_ky4", "unet3d_l1_psis_ky4", "lp6x_unet3d_l1_psis"):
        overrides = set(jobs[arm].overrides)
        assert {"loss.use_nll=false", "loss.w_hp=0.0", "loss.w_dt=0.0", "loss.w_corr=0.0", "loss.w_anti_bleed=0.0"} <= overrides
    assert all("train.batch_size=1" in job.overrides and "train.grad_accum=8" in job.overrides for job in jobs.values())


def test_wave1_dynamic_queue_flock_and_vram_fit_selection(tmp_path: Path):
    jobs = build_wave1_jobs()
    out_root = tmp_path / "runs"
    lock_dir = out_root / "_locks"
    out_root.mkdir(parents=True)
    lock_dir.mkdir(parents=True)
    # Mark early iris & unet3d jobs complete so only ad_recon_func (6800 MiB) and lp6x_unet3d_l1_psis (3800 MiB) remain.
    for done_name in ("iris_static_ky4__s0", "unet3d_l1_static_ky4__s0", "unet3d_l1_psis_ky4__s0"):
        d = out_root / done_name
        d.mkdir()
        (d / "summary.json").write_text("{}", encoding="utf-8")
    # At 4050 MiB free (like GPU 3), worker must skip 6800 MiB ad_recon jobs and claim lp6x_unet3d_l1_psis__s0!
    job1, claim1, gate1 = _select_fitting_dynamic_job(
        jobs, out_root=out_root, lock_dir=lock_dir, gpu=3, free_mb=4050, requested_min_free_mb=0, skip_names=set()
    )
    assert job1 is not None and job1.run_name == "lp6x_unet3d_l1_psis__s0" and gate1 == 3800
    # Second worker at 4050 MiB cannot claim the already-locked job and reports min_gate=6800 for remaining ad_recon jobs.
    job2, claim2, gate2 = _select_fitting_dynamic_job(
        jobs, out_root=out_root, lock_dir=lock_dir, gpu=3, free_mb=4050, requested_min_free_mb=0, skip_names=set()
    )
    assert job2 is None and claim2 is None and gate2 == 6800
    # A high-VRAM worker (17000 MiB free) claims an ad_recon_func job without colliding with claim1.
    job3, claim3, gate3 = _select_fitting_dynamic_job(
        jobs, out_root=out_root, lock_dir=lock_dir, gpu=0, free_mb=17000, requested_min_free_mb=0, skip_names=set()
    )
    assert job3 is not None and job3.run_name != job1.run_name and gate3 == 6800
    _release_claim(claim1)
    _release_claim(claim3)


def test_r1_12_low_photon_stress_simulator_variance_law():
    clean = np.full((64, 32, 32), 200.0, dtype=np.float32)
    clean[:, 8:24, 8:24] = 800.0
    noisy, meta = simulate_low_photon_movie(
        clean, photon_reduction=8.0, alpha_adu=2.0, read_var_adu=4.0, dark_pedestal_b0=100.0, seed=7
    )
    assert noisy.shape == clean.shape
    assert np.isfinite(noisy).all() and float(noisy.mean()) > 50.0
    assert np.isclose(meta["alpha_eff_adu"], 16.0)
    assert np.isclose(meta["read_var_eff_adu"], 256.0)
    # Bright ROI must have strictly larger noise variance than dim background (Poisson shot law!)
    var_bg = float(np.var(noisy[:, :6, :6] - clean[:, :6, :6]))
    var_fg = float(np.var(noisy[:, 10:22, 10:22] - clean[:, 10:22, 10:22]))
    assert var_fg > var_bg * 2.5


def test_r1_01_and_06_decoupled_seg_models_forward_shapes():
    x = torch.randn(1, 1, 5, 64, 64)  # handles thin Z=5 volumes (like mv39)!
    ev_net = EvalVesselSeg3D(base_ch=8)
    pr_net = TrainPriorSegHead3D(hidden_ch=8, return_prob=False)
    y_ev = ev_net(x)
    y_pr = pr_net(x)
    assert y_ev.shape == x.shape
    assert y_pr.shape == x.shape
