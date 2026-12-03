"""SPUR-MPM v2: Structure- and Function-Preserving Sparse Multiphoton Reconstruction.

Isolated v2 package namespace — never writes into or imports from legacy v1 (E000–E027).
"""

__version__ = "2.0.0-alpha0"

from spur_mpm.v2.isolation import (
    ALLOWED_GPU_INDICES,
    FORBIDDEN_GPU_INDICES,
    IsolationViolationError,
    assert_v2_writable_path,
    audit_v2_imports,
    check_disk_headroom,
    resolve_v2_device,
    v2_paths,
)
from spur_mpm.v2.sampling import SamplingSpecV2, bit_reversed_phases, generate_mask

__all__ = [
    "__version__",
    "ALLOWED_GPU_INDICES",
    "FORBIDDEN_GPU_INDICES",
    "IsolationViolationError",
    "assert_v2_writable_path",
    "audit_v2_imports",
    "check_disk_headroom",
    "resolve_v2_device",
    "v2_paths",
    "SamplingSpecV2",
    "bit_reversed_phases",
    "generate_mask",
]
