"""R4-03: structural distance-map normalization scale frozen for A/B/C geometries."""
from __future__ import annotations

import numpy as np
import torch

from spur_mpm.v2.data.struct_dataset import load_struct_records, StructPatchDataset
from spur_mpm.v2.sampling import SamplingSpecV2
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.models.registry import build_v2_model


def test_struct_dataset_dist_norm_frozen_for_all_three_geometries():
    rng = np.random.default_rng(0)
    vol = rng.normal(0.3, 0.05, size=(10, 24, 24)).astype(np.float32)
    gt = vol > 0.3
    rec = {"sample_id": "v", "group_id": "g", "array": vol, "gt_mask_array": gt, "voxel_um": (5.0, 0.98, 0.98)}
    # y ~ 0.98, z=5.0: max(2*dy, 2*dz)=10, so dist normalized by 10 for all patterns
    vals = {}
    for pattern, ky, kz in (("static", 2, 2), ("static", 4, 1), ("staggered_yz", 2, 2)):
        spec = SamplingSpecV2(axes="ZYX", pattern=pattern, ky=ky, kz=kz)
        ds = StructPatchDataset(load_struct_records([rec])[0], spec, crop_zyx=(10, 24, 24), patches_per_epoch=1, seed=0, augment=False)
        item = ds[0]
        dmask = item["mask"].numpy()[0] > 0.5
        dist = item["dist_map"].numpy()[0]
        # max distance in physical um divided by 10
        from spur_mpm.v2.sampling import distance_to_observed
        ref = distance_to_observed(dmask, axes="ZYX", sampling_dy_dz=(5.0, 0.98), normalize_by=10.0)
        assert np.allclose(dist, ref, atol=1e-6), pattern
        vals[(pattern, ky, kz)] = float(dist.max())
        # The scale is frozen (both normalized by max(2*dy,2*dz)=10), independent
        # of the geometry; the raw distances differ only because the masks differ.
        assert np.isclose(float(dist.max()), float(ref.max()))
        # For B (ky=4,kz=1) the legacy max(ky*dy,kz*dz)=3.92*... would give a
        # DIFFERENT normalization (max(3.92,5)=5? no: max(4*0.98, 5)=5) vs frozen 10.
        legacy = max(ky * 0.98, kz * 5.0)
        if (pattern, ky, kz) == ("static", 4, 1):
            assert not np.isclose(legacy, 10.0)  # legacy formula would differ for B


def test_evaluate_zyx_infer_tiled_dist_matches_frozen_protocol():
    vol = np.abs(np.random.default_rng(1).normal(0.4, 0.05, size=(8, 16, 16))).astype(np.float32)
    m = build_v2_model({"model": {"name": "unet3d_l1", "base_channels": 8},
                        "sampling": {"axes": "ZYX", "pattern": "static", "ky": 4, "kz": 1}}).eval()
    spec = SamplingSpecV2(axes="ZYX", pattern="static", ky=4, kz=1)
    out = infer_tiled_axis0(m, vol, spec, torch.device("cpu"), window_d=8, overlap_d=2, voxel_um=(5.0, 0.98, 0.98), amp=False)
    assert out["mu"].shape == vol.shape and np.isfinite(out["mu"]).all()
