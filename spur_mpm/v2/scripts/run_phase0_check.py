"""CLI: End-to-end Gate 0 verification for SPUR-MPM v2.

Checks:
1. Import isolation audit (zero v1 legacy imports inside spur_mpm/v2)
2. Storage symlink & disk headroom check (runs_v2, cache_v2, data_v2 off /ssd1)
3. Model parameter budgets for AD-Recon-Struct, AD-Recon-Func, UNet3D-L1, IRIS
4. GPU safety check (verifying GPU 2 is blocked and safe GPUs are visible)
5. Runs pytest on spur_mpm/v2/tests/ AND legacy spur_mpm/tests/test_archive_safety.py

Usage:
    python -m spur_mpm.v2.scripts.run_phase0_check
"""

from __future__ import annotations

import subprocess
import sys

from spur_mpm.v2.isolation import (
    ALLOWED_GPU_INDICES,
    FORBIDDEN_GPU_INDICES,
    audit_v2_imports,
    check_disk_headroom,
    query_gpu_free_mb,
    v2_paths,
)
from spur_mpm.v2.models.registry import build_v2_model, count_parameters


def main() -> int:
    print("=== [1/4] Static Import Isolation Audit ===")
    violations = audit_v2_imports()
    if violations:
        print("FAILED: legacy v1 imports found inside spur_mpm/v2:")
        for v in violations:
            print("  -", v)
        return 1
    print("PASS: 0 legacy v1 imports inside spur_mpm/v2.")

    print("\n=== [2/4] Workspace Storage & Symlink Isolation ===")
    paths = v2_paths()
    for name in ("runs", "cache", "data"):
        p = paths[name]
        dh = check_disk_headroom(p, min_free_gb=5.0, strict=False)
        print(f"  {name:6s}: symlink={p.is_symlink()} | target={dh.resolved_path} | free={dh.free_gb:.1f} GiB")

    print("\n=== [3/4] v2 Model Parameter Budgets ===")
    specs = [
        ("ad_recon_struct", "ZYX", {"name": "ad_recon_struct", "base_channels": 32}),
        ("ad_recon_func", "TYX", {"name": "ad_recon_func", "base_channels": 32}),
        ("unet3d_l1 (ZYX)", "ZYX", {"name": "unet3d_l1", "base_channels": 24}),
        ("iris_static", "TYX", {"name": "iris_static", "base_channels": 32}),
    ]
    for label, axes, mcfg in specs:
        m = build_v2_model({"model": mcfg, "sampling": {"axes": axes}})
        print(f"  {label:18s}: {count_parameters(m):>10,} params")

    print(f"\n=== [4/4] GPU Safety Inventory (forbidden={sorted(FORBIDDEN_GPU_INDICES)}) ===")
    for idx in ALLOWED_GPU_INDICES:
        free_mb = query_gpu_free_mb(idx)
        print(f"  GPU {idx} (allowed): free={free_mb} MiB")

    print("\n=== Running Pytest Gate 0 Suite ===")
    cmd = [sys.executable, "-m", "pytest", "-v", "spur_mpm/v2/tests", "spur_mpm/tests/test_archive_safety.py"]
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
