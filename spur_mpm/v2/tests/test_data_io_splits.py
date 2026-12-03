"""Tests for multi-format I/O (pure-Python NIfTI, DeepD3 d3set, Neurofinder), splits, and audit."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from spur_mpm.v2.data.audit import audit_deepd3, audit_minivess
from spur_mpm.v2.data.io import (
    inspect_deepd3_d3set,
    read_deepd3_d3set,
    read_neurofinder_rois,
    read_nifti_pure_python,
    write_nifti_pure_python,
)
from spur_mpm.v2.data.splits import (
    DataLeakageError,
    make_group_kfold_splits,
    verify_split_no_leakage,
)


def test_pure_python_nifti_gz_roundtrip_and_minivess_audit(tmp_path: Path):
    mv_dir = tmp_path / "01_struct_minivess"
    rng = np.random.default_rng(0)
    for i in range(3):
        vol = rng.integers(0, 4096, size=(8, 16, 20), dtype=np.uint16)
        seg = (vol > 2500).astype(np.uint8)
        write_nifti_pure_python(mv_dir / f"mouse{i}_img.nii.gz", vol, voxel_um=(2.5, 0.8, 0.8))
        write_nifti_pure_python(mv_dir / f"mouse{i}_seg.nii.gz", seg, voxel_um=(2.5, 0.8, 0.8))

    # Direct readback check
    arr, meta = read_nifti_pure_python(mv_dir / "mouse0_img.nii.gz", to_zyx=True)
    assert arr is not None and arr.shape == (8, 16, 20)
    assert np.allclose(meta["voxel_um"], (2.5, 0.8, 0.8), atol=1e-4)

    # Automated MiniVess audit discovers & aligns all 3 raw/seg pairs
    audit = audit_minivess(mv_dir)
    assert audit["status"] == "ready"
    assert audit["n_pairs"] == 3
    assert audit["n_aligned_gt"] == 3
    assert audit["warnings"] == []


def test_deepd3_d3set_hdf5_roundtrip_and_audit(tmp_path: Path):
    d3_dir = tmp_path / "02_struct_deepd3"
    d3_dir.mkdir(parents=True)
    p = d3_dir / "DeepD3_Train.d3set"
    with h5py.File(p, "w") as fh:
        fh.attrs["resolution_xy_um"] = 0.094
        fh.create_dataset("data/stacks/s0", data=np.zeros((6, 32, 32), dtype=np.uint16))
        fh.create_dataset("data/dendrites/s0", data=np.ones((6, 32, 32), dtype=np.uint8))
        fh.create_dataset("data/spines/s0", data=np.zeros((6, 32, 32), dtype=np.uint8))
    (d3_dir / "DeepD3_32F.h5").write_bytes(b"placeholder")

    info = inspect_deepd3_d3set(p)
    assert "data/stacks/s0" in info["datasets"]
    loaded = read_deepd3_d3set(p)
    assert len(loaded["stacks"]) == 1 and len(loaded["dendrites"]) == 1 and len(loaded["spines"]) == 1

    audit = audit_deepd3(d3_dir)
    assert audit["status"] == "ready"
    assert audit["n_d3set"] == 1
    assert len(audit["weights"]) == 1


def test_neurofinder_roi_json_loader(tmp_path: Path):
    reg_p = tmp_path / "regions.json"
    reg_p.write_text(
        json.dumps([{"id": 0, "coordinates": [[1, 2], [1, 3]]}, {"id": 1, "coordinates": [[5, 5]]}]),
        encoding="utf-8",
    )
    masks = read_neurofinder_rois(reg_p, (8, 8))
    assert masks.shape == (2, 8, 8)
    assert masks[0, 1, 2] and masks[0, 1, 3] and not masks[0, 5, 5]
    assert masks[1, 5, 5]


def test_group_kfold_zero_leakage_and_leak_detection():
    records = [
        {"sample_id": f"M{m}_S{s}", "group_id": f"M{m}"}
        for m in (1, 2, 3)
        for s in (1, 2, 3)
    ]
    split = make_group_kfold_splits(records, n_folds=3, seed=0)
    assert split["n_folds"] == 3
    verify_split_no_leakage(split, records)

    # Inject subtle group leakage: move M2_S1 into train while M2_S2 stays in test!
    bad = json.loads(json.dumps(split))
    f0 = bad["folds"][0]
    leaked_sample = f0["test"].pop(0)
    f0["train"].append(leaked_sample)
    with pytest.raises(DataLeakageError, match="GROUP LEAKAGE"):
        verify_split_no_leakage(bad, records)
