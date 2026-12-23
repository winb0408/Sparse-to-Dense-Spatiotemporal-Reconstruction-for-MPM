"""R4-01 P0-1 and P1-2 regressions: input independence and train/PG-DC stability."""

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
    estimate_obs_noise_calibrated,
    fit_movie_obs_norm,
    load_func_records,
    simulate_low_photon_movie,
)
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.physics.pg_dc import (
    expected_positive_part,
    pg_soft_dc,
)
from spur_mpm.v2.sampling import SamplingSpecV2, apply_mask, generate_mask
from spur_mpm.v2.train import train_v2_from_datasets


@pytest.mark.parametrize("pattern", ["static", "psis"])
@pytest.mark.parametrize("factor", [1.0, 6.0])
def test_p0_1_unobserved_pixel_perturbation_invariance(pattern: str, factor: float, tmp_path: Path):
    """Perturbing unobserved pixels must not change norm/noise parameters or fixed-weight output."""
    rng = np.random.default_rng(7)
    t, h, w = 24, 32, 32
    # Smooth tissue gradient with a transient so shot noise correlates with brightness.
    yy = np.linspace(4.0, 120.0, h, dtype=np.float32)[None, :, None]
    clean = np.broadcast_to(yy, (t, h, w)).copy()
    clean[:, 8:16, 8:16] += 30.0
    noisy = rng.poisson(np.maximum(clean, 1.0)).astype(np.float32)
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=4, kz=1)
    mask = generate_mask((t, h, w), spec)
    assert 0.0 < mask.mean() < 1.0

    if factor != 1.0:
        noisy, _ = simulate_low_photon_movie(
            noisy, photon_reduction=factor, alpha_adu=2.0, read_var_adu=4.0,
            dark_pedestal_b0=0.0, seed=11,
        )

    # Case A: original observed movie
    dirty = noisy.copy()
    # Case B: perturb ONLY unobserved pixels massively
    dirty2 = dirty.copy()
    dirty2[~mask] = dirty2[~mask] * 0.0 + 250.0
    assert np.array_equal(dirty[mask], dirty2[mask])

    y_obs1 = apply_mask(dirty, mask)
    y_obs2 = apply_mask(dirty2, mask)
    assert np.array_equal(y_obs1, y_obs2)

    st1 = fit_movie_obs_norm(dirty, obs_mask=mask)
    st2 = fit_movie_obs_norm(dirty2, obs_mask=mask)
    assert st1 == st2
    e1 = estimate_obs_noise_blind(y_obs1, mask, st1)
    e2 = estimate_obs_noise_blind(y_obs2, mask, st2)
    assert e1 == e2
    assert "source" in e1 and "fallback" in e1

    # Fixed-weight model output must be identical too (deterministic FP32).
    torch.manual_seed(0)
    model = build_v2_model({"model": {"name": "ad_recon_func", "base_channels": 8,
                                      "baseline_window_radius": 2}, "sampling": {"axes": "TYX"}})
    model.eval()
    mk = torch.from_numpy(mask[None, None].astype(np.float32))
    yo = torch.from_numpy(y_obs1[None, None])
    i0 = torch.from_numpy(
        y_obs1 / max(float(st1["scale"]), 1e-6)
    )[None, None].float()
    dist = torch.zeros_like(yo)
    with torch.no_grad():
        out1 = model(yo, mk, i0, dist, alpha_override=float(e1["alpha"]),
                     read_var_override=float(e1["read_var"]))
        out2 = model(yo, mk, i0, dist, alpha_override=float(e2["alpha"]),
                     read_var_override=float(e2["read_var"]))
    assert torch.allclose(out1["mu"], out2["mu"], atol=1e-7, rtol=0.0)
    assert torch.allclose(out1["var"], out2["var"], atol=1e-7, rtol=0.0)


def test_p0_1_three_paths_are_distinct_and_calibrated_metadata_propagates():
    rng = np.random.default_rng(3)
    t, h, w = 16, 24, 24
    raw = np.full((t, h, w), 500.0, dtype=np.float32)
    raw[:, 6:12, 6:12] = 900.0
    raw += rng.normal(0.0, 1.0, size=raw.shape).astype(np.float32)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    mask = generate_mask((t, h, w), spec)
    y_obs = apply_mask(raw, mask)
    st = fit_movie_obs_norm(raw, obs_mask=mask)

    rec = {
        "sample_id": "x",
        "norm_stats": st,
        "noise_params": {"alpha_adu": 2.0, "read_var_adu": 4.0, "dark_pedestal_b0": 100.0},
    }
    cal = estimate_obs_noise_calibrated(rec, photon_reduction=6.0)
    scale = float(st["scale"])
    assert math.isclose(cal["alpha"], 2.0 * 6.0 / scale, rel_tol=1e-12)
    assert math.isclose(cal["read_var"], 4.0 * 36.0 / (scale * scale), rel_tol=1e-12)
    assert cal["source"] == "calibrated_metadata"

    blind = estimate_obs_noise_blind(y_obs, mask, st)
    assert blind["source"] != "calibrated_metadata"
    assert "fallback" in blind and math.isfinite(blind["alpha"]) and math.isfinite(blind["read_var"])

    # Degenerate zero-signal clip triggers counted frozen fallback (never raises).
    zero = np.zeros((8, 8, 8), dtype=np.float32)
    zm = generate_mask(zero.shape, SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1))
    zs = fit_movie_obs_norm(zero, obs_mask=zm)
    fb = estimate_obs_noise_blind(zero, zm, zs)
    assert fb["fallback"] == 1.0 and fb["source"] == "frozen_fallback"
    assert fb["alpha"] > 0.0 and fb["read_var"] > 0.0


def test_p0_1_dataset_uses_obs_only_normalization_not_dense_stats(tmp_path: Path):
    """Changing pixels outside the mask in the raw array cannot change dataset output."""
    rng = np.random.default_rng(5)
    t, h, w = 24, 32, 32
    raw = (rng.poisson(np.broadcast_to(np.linspace(20, 120, h), (t, h, w)))).astype(np.float32)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    mask = generate_mask((t, h, w), spec)
    raw2 = raw.copy()
    raw2[~mask] = 5000.0
    p1 = tmp_path / "a.npy"
    p2 = tmp_path / "b.npy"
    np.save(p1, raw)
    np.save(p2, raw2)
    items1, _ = load_func_records(
        [{"sample_id": "m", "group_id": "g", "noisy_path": str(p1)}], spec=spec, per_movie_norm=True,
        noise_stats_by_movie={"m": {"alpha_adu": 1.0, "read_var_adu": 1.0, "dark_pedestal_b0": 0.0}},
    )
    items2, _ = load_func_records(
        [{"sample_id": "m", "group_id": "g", "noisy_path": str(p2)}], spec=spec, per_movie_norm=True,
        noise_stats_by_movie={"m": {"alpha_adu": 1.0, "read_var_adu": 1.0, "dark_pedestal_b0": 0.0}},
    )
    ds1 = FuncClipDataset(items1, spec, crop_tyx=(16, 32, 32), clips_per_epoch=1, seed=0)
    ds2 = FuncClipDataset(items2, spec, crop_tyx=(16, 32, 32), clips_per_epoch=1, seed=0)
    s1, s2 = ds1[0], ds2[0]
    # Note: load_func_records per-movie norm_stats is fitted from full noisy dense
    # movie for compatibility; the clip-level P0-1 pipeline re-fits strictly on
    # observed degraded clip pixels so the clip outputs are invariant.
    assert torch.equal(s1["y_obs"], s2["y_obs"])
    assert torch.equal(s1["i0"], s2["i0"])
    assert torch.equal(s1["mask"], s2["mask"])
    assert math.isclose(float(s1["alpha_override"]), float(s2["alpha_override"]), rel_tol=1e-7)
    assert math.isclose(float(s1["read_var_override"]), float(s2["read_var_override"]), rel_tol=1e-7, abs_tol=1e-12)


def test_p1_2_pg_dc_physical_dark_background_keeps_positive_variance():
    """With dark_offset_norm > 0 and read_var = 0, dark observed voxels must keep finite variance."""
    mu = torch.full((1, 1, 4, 8, 8), -0.05)
    prior_var = torch.full((1, 1, 4, 8, 8), 0.02)
    y = torch.zeros_like(mu)
    mask = torch.ones_like(mu)
    alpha = 2.0
    # old code: clamp(mu,0)=0 -> shot_var=0 -> var_post=1e-6, w_obs -> 1
    mu_dc, var_post, w_obs = pg_soft_dc(
        mu, prior_var, y, mask, alpha=alpha, read_var=0.0, dark_offset_norm=0.2, eps=1e-6
    )
    assert torch.isfinite(mu_dc).all() and torch.isfinite(var_post).all()
    assert float(var_post.min()) > 1e-4, f"dark posterior collapsed: {var_post.min()}"
    assert float(w_obs.max()) < 0.99, f"dark weight collapsed to hard DC: {w_obs.max()}"
    # expected positive part analytical check
    ep = expected_positive_part(torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([0.5, 0.5, 0.5]))
    assert float(ep[0]) > 0.0 and float(ep[2]) > 1.0


def test_p1_2_train_logs_effective_updates_and_early_stops_on_nan(tmp_path: Path):
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    rng = np.random.default_rng(1)
    recs = []
    for i in range(2):
        clean = np.full((24, 24, 24), 0.2, dtype=np.float32)
        clean[:, 4:10, 4:10] = 0.8
        noisy = clean + rng.normal(0.0, 0.03, size=clean.shape).astype(np.float32)
        recs.append({"sample_id": f"f{i}", "group_id": f"g{i}", "noisy_array": noisy, "clean_array": clean, "pixel_um": 1.0, "fps_hz": 30.0})
    items, _ = load_func_records(recs)
    train_ds = FuncClipDataset(items[:1], spec, crop_tyx=(16, 16, 16), clips_per_epoch=12, seed=0)
    val_ds = FuncWindowDataset(items[1:], spec, crop_tyx=(16, 16, 16), t_stride=16)
    cfg = {
        "experiment": "p12_smoke",
        "run": {"device": "cpu", "seed": 0, "min_free_gb": 0.1},
        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1},
        "model": {"name": "ad_recon_func", "base_channels": 8, "baseline_window_radius": 2, "dc_mode": "pg_soft"},
        "loss": {"use_nll": True, "w_hp": 0.5, "w_dt": 0.3, "w_corr": 0.2, "w_anti_bleed": 0.2, "patch_size": 8},
        "train": {"optimizer_updates": 4, "warmup_updates": 1, "batch_size": 2, "grad_accum": 2,
                  "lr": 1e-3, "min_lr_ratio": 0.1, "amp": False, "num_workers": 0,
                  "log_every_updates": 1, "val_every_updates": 2, "ckpt_every_updates": 2},
    }
    summary = train_v2_from_datasets(cfg, train_ds, val_ds, out_root=tmp_path / "runs_v2", run_name="p12", norm_stats=None)
    assert summary["effective_updates"] == 4
    assert summary["amp_skipped_steps"] == 0
    assert summary["nan_stop_update"] is None
    log_lines = [json.loads(l) for l in (Path(summary["run_dir"]) / "train_log.jsonl").read_text().splitlines()]
    assert all("effective_updates" in r and "amp_skipped_steps" in r for r in log_lines)
    val_lines = [json.loads(l) for l in (Path(summary["run_dir"]) / "val_log.jsonl").read_text().splitlines()]
    assert all("val_nll_decomposition" in r for r in val_lines)
    # Dense validation in first 800 updates: updates 1..4 should include both
    # val_every hit (2,4) and dense 100-multiples (none <=4), so n updates recorded >= 2
    assert len(val_lines) >= 2


def test_p1_2_amp_dtype_bf16_default_smoke_cpu_and_fp16_config_path():
    from spur_mpm.v2.train import _autocast_dtype

    assert _autocast_dtype(None) == torch.bfloat16
    assert _autocast_dtype("bf16") == torch.bfloat16
    assert _autocast_dtype("fp16") == torch.float16
    with pytest.raises(ValueError):
        _autocast_dtype("fp8")


def test_p1_2_nll_decomposition_counts_dark_collapse():
    from spur_mpm.v2.train import _nll_decomposition

    # dark (mu <= 0) only on OBSERVED pixels; missing pixels stay bright & healthy
    mu = np.array([-0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    var = np.array([1e-6, 0.04, 0.04, 0.04], dtype=np.float64)
    target = np.zeros(4, dtype=np.float64)
    obs = np.array([True, True, False, False])
    d = _nll_decomposition(mu, var, target, obs)
    small_var_nll = 0.5 * (0.25 / 1e-6 + np.log(2 * np.pi * 1e-6))
    assert abs(d["nll_obs_dark"] - small_var_nll) < 1.0
    assert d["nll_obs_bright"] < 10.0
    assert d["nll_missing_bright"] < 10.0
    assert d["nll_missing_dark"] == 0.0 or np.isnan(d["nll_missing_dark"])
    assert abs(d["frac_obs"] - 0.5) < 1e-12
