"""Unified data I/O, zero-leakage splits, dataset audit, and ZYX/TYX datasets."""

from spur_mpm.v2.data.audit import (
    DATASET_SLOTS,
    audit_deepd3,
    audit_dryad_3p,
    audit_fmd_2p,
    audit_generic_slot,
    audit_minivess,
    audit_sqh_3p,
    audit_v2_data_root,
)
from spur_mpm.v2.data.func_dataset import FuncClipDataset, FuncWindowDataset, load_func_records
from spur_mpm.v2.data.io import (
    VolumeData,
    apply_robust_norm,
    fit_robust_norm,
    inspect_deepd3_d3set,
    inspect_tiff_header,
    read_deepd3_d3set,
    read_neurofinder_rois,
    read_nifti_pure_python,
    read_tiff_volume,
    read_volume,
    write_nifti_pure_python,
)
from spur_mpm.v2.data.splits import DataLeakageError, make_group_kfold_splits, verify_split_no_leakage
from spur_mpm.v2.data.struct_dataset import StructPatchDataset, StructWindowDataset, load_struct_records

__all__ = [
    "VolumeData",
    "read_nifti_pure_python",
    "write_nifti_pure_python",
    "read_tiff_volume",
    "inspect_tiff_header",
    "read_deepd3_d3set",
    "inspect_deepd3_d3set",
    "read_neurofinder_rois",
    "read_volume",
    "fit_robust_norm",
    "apply_robust_norm",
    "DataLeakageError",
    "make_group_kfold_splits",
    "verify_split_no_leakage",
    "DATASET_SLOTS",
    "audit_dryad_3p",
    "audit_sqh_3p",
    "audit_fmd_2p",
    "audit_minivess",
    "audit_deepd3",
    "audit_generic_slot",
    "audit_v2_data_root",
    "load_struct_records",
    "StructPatchDataset",
    "StructWindowDataset",
    "load_func_records",
    "FuncClipDataset",
    "FuncWindowDataset",
]
