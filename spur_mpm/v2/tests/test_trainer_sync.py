"""Gate 0 P0 regression tests: optimizer-update / LR sync under grad_accum + ZYX/TYX smoke train & eval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spur_mpm.v2.data.func_dataset import FuncClipDataset, FuncWindowDataset, load_func_records
from spur_mpm.v2.data.struct_dataset import StructPatchDataset, StructWindowDataset, load_struct_records
from spur_mpm.v2.evaluate import (
    evaluate_functional_pair,
    evaluate_structural_pair,
    infer_tiled_axis0,
)
from spur_mpm.v2.isolation import IsolationViolationError
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import SamplingSpecV2
from spur_mpm.v2.train import train_v2_from_datasets


def _make_synth_struct_datasets(spec: SamplingSpecV2):
    rng = np.random.default_rng(0)
    recs = []
    for i in range(2):
        vol = np.zeros((10, 24, 24), dtype=np.float32)
        vol[3:7, 10:14, 2:22] = 0.9
        vol += rng.normal(0.0, 0.03, size=vol.shape).astype(np.float32)
        gt = vol > 0.45
        recs.append(
            {
                "sample_id": f"s{i}",
                "group_id": f"g{i}",
                "array": vol,
                "gt_mask_array": gt,
                "voxel_um": (2.0, 1.0, 1.0),
            }
        )
    items, stats = load_struct_records(recs)
    train_ds = StructPatchDataset(items[:1], spec, crop_zyx=(8, 16, 16), patches_per_epoch=24, seed=0)
    val_ds = StructWindowDataset(items[1:], spec, crop_zyx=(8, 16, 16), z_stride=8)
    return train_ds, val_ds, items[1], stats


def _make_synth_func_datasets(spec: SamplingSpecV2):
    rng = np.random.default_rng(1)
    recs = []
    t, h, w = 24, 24, 24
    tt = np.arange(t, dtype=np.float32)
    s1 = np.exp(-0.5 * ((tt - 8.0) / 1.5) ** 2)
    s2 = np.exp(-0.5 * ((tt - 16.0) / 1.5) ** 2)
    for i in range(2):
        clean = np.full((t, h, w), 0.2, dtype=np.float32)
        clean[:, 4:10, 4:10] += 0.8 * s1[:, None, None]
        clean[:, 14:20, 14:20] += 0.8 * s2[:, None, None]
        noisy = clean + rng.normal(0.0, 0.03, size=clean.shape).astype(np.float32)
        recs.append(
            {
                "sample_id": f"f{i}",
                "group_id": f"g{i}",
                "noisy_array": noisy,
                "clean_array": clean,
                "pixel_um": 1.0,
                "fps_hz": 30.0,
            }
        )
    items, stats = load_func_records(recs)
    train_ds = FuncClipDataset(items[:1], spec, crop_tyx=(16, 16, 16), clips_per_epoch=24, seed=0)
    val_ds = FuncWindowDataset(items[1:], spec, crop_tyx=(16, 16, 16), t_stride=16)
    return train_ds, val_ds, items[1], stats


def test_grad_accum_and_cosine_lr_are_strictly_synchronized(tmp_path: Path):
    """P0 regression test: accum=1, 2, 3 must execute exact same optimizer updates & final LR."""
    spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    train_ds, val_ds, _, stats = _make_synth_struct_datasets(spec)

    base_lr = 1e-3
    min_ratio = 0.05
    expected_final_lr = base_lr * min_ratio
    lr_finals = []

    for accum in (1, 2, 3):
        cfg = {
            "experiment": f"sync_a{accum}",
            "run": {"device": "cpu", "seed": 0, "min_free_gb": 0.1},
            "sampling": {"axes": "ZYX", "pattern": "staggered_yz", "ky": 2, "kz": 2},
            "model": {"name": "ad_recon_struct", "base_channels": 8, "dc_mode": "pg_soft"},
            "loss": {"use_nll": True, "w_miss": 1.0, "w_grad": 0.2, "w_topo": 0.1},
            "train": {
                "optimizer_updates": 6,
                "warmup_updates": 2,
                "batch_size": 2,
                "grad_accum": accum,
                "lr": base_lr,
                "min_lr_ratio": min_ratio,
                "amp": False,
                "num_workers": 0,
                "log_every_updates": 1,
                "val_every_updates": 3,
                "ckpt_every_updates": 3,
            },
        }
        summary = train_v2_from_datasets(
            cfg,
            train_ds,
            val_ds,
            out_root=tmp_path / "runs_v2",
            run_name=f"run_a{accum}",
            norm_stats=stats,
        )
        assert summary["optimizer_updates_executed"] == 6
        assert summary["micro_steps_executed"] == 6 * accum
        assert np.isclose(summary["lr_final"], expected_final_lr, rtol=1e-6, atol=1e-10)
        lr_finals.append(summary["lr_final"])

    assert np.allclose(lr_finals, expected_final_lr, atol=1e-10)


def test_trainer_resume_and_isolation_refusal(tmp_path: Path):
    spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    train_ds, val_ds, val_item, stats = _make_synth_struct_datasets(spec)

    cfg = {
        "experiment": "resume_test",
        "run": {"device": "cpu", "seed": 0, "min_free_gb": 0.1},
        "sampling": {"axes": "ZYX", "pattern": "staggered_yz", "ky": 2, "kz": 2},
        "model": {"name": "ad_recon_struct", "base_channels": 8, "dc_mode": "pg_soft"},
        "loss": {"use_nll": True, "w_miss": 1.0, "w_grad": 0.2, "w_topo": 0.1},
        "train": {
            "optimizer_updates": 4,
            "warmup_updates": 1,
            "batch_size": 2,
            "grad_accum": 2,
            "lr": 1e-3,
            "min_lr_ratio": 0.05,
            "amp": False,
            "num_workers": 0,
            "log_every_updates": 1,
            "val_every_updates": 2,
            "ckpt_every_updates": 2,
        },
    }

    # Refuses writing to frozen v1 runs/
    with pytest.raises(IsolationViolationError):
        train_v2_from_datasets(cfg, train_ds, val_ds, out_root="runs", run_name="forbidden")

    # Run 4 updates then resume to 6 updates
    s1 = train_v2_from_datasets(cfg, train_ds, val_ds, out_root=tmp_path / "runs_v2", run_name="res1", norm_stats=stats)
    assert s1["optimizer_updates_executed"] == 4
    cfg["train"]["optimizer_updates"] = 6
    s2 = train_v2_from_datasets(cfg, train_ds, val_ds, out_root=tmp_path / "runs_v2", run_name="res1", norm_stats=stats, resume=True)
    assert s2["optimizer_updates_executed"] == 6

    # Tiled inference + structural evaluation smoke test
    model = build_v2_model(cfg)
    ck = torch.load(Path(s2["run_dir"]) / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    inf = infer_tiled_axis0(model, val_item["image"], spec, torch.device("cpu"), window_d=6, overlap_d=2, amp=False)
    ev = evaluate_structural_pair(
        inf["mu"],
        inf["var"],
        val_item["image"],
        inf["mask"],
        inf["i0"],
        gt_mask=val_item["gt_mask"],
        gauss_sigma=(0.0, 0.7, 0.7),
        voxel_um=val_item["voxel_um"],
    )
    assert "i0" in ev and "i0_gauss" in ev and "model" in ev and "uncertainty_missing" in ev
    assert np.isfinite(ev["model"]["psnr_missing"]) and np.isfinite(ev["model"]["cl_dice"])


def test_functional_tyx_end_to_end_smoke_train_and_eval(tmp_path: Path):
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    train_ds, val_ds, val_item, stats = _make_synth_func_datasets(spec)

    cfg = {
        "experiment": "func_smoke",
        "run": {"device": "cpu", "seed": 0, "min_free_gb": 0.1},
        "sampling": {"axes": "TYX", "pattern": "psis", "ky": 4, "kz": 1},
        "model": {"name": "ad_recon_func", "base_channels": 8, "baseline_window_radius": 3, "dc_mode": "pg_soft"},
        "loss": {"use_nll": True, "w_hp": 0.5, "w_dt": 0.3, "w_corr": 0.2, "w_anti_bleed": 0.2, "patch_size": 8},
        "train": {
            "optimizer_updates": 4,
            "warmup_updates": 1,
            "batch_size": 2,
            "grad_accum": 2,
            "lr": 1e-3,
            "min_lr_ratio": 0.1,
            "amp": False,
            "num_workers": 0,
            "log_every_updates": 1,
            "val_every_updates": 2,
            "ckpt_every_updates": 2,
        },
    }
    summary = train_v2_from_datasets(cfg, train_ds, val_ds, out_root=tmp_path / "runs_v2", run_name="func1", norm_stats=stats)
    assert summary["optimizer_updates_executed"] == 4
    assert summary["micro_steps_executed"] == 8

    model = build_v2_model(cfg)
    ck = torch.load(Path(summary["run_dir"]) / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    inf = infer_tiled_axis0(model, val_item["noisy"], spec, torch.device("cpu"), window_d=12, overlap_d=4, amp=False)

    rois = np.zeros((2, 24, 24), dtype=bool)
    rois[0, 4:10, 4:10] = True
    rois[1, 14:20, 14:20] = True
    ev = evaluate_functional_pair(
        inf["mu"], inf["var"], val_item["clean"], inf["mask"], inf["i0"], rois, pixel_um=1.0, fps_hz=30.0
    )
    assert np.isfinite(ev["model"]["dff_pearson_median"])
    assert np.isfinite(ev["model"]["corr_matrix_mae"])
    assert np.isfinite(ev["uncertainty_full"]["picp"])
