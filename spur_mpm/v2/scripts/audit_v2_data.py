"""CLI: Scan ``data_v2/`` and generate ``cache_v2/manifest_v2.json`` + status summary.

Usage:
    python -m spur_mpm.v2.scripts.audit_v2_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from spur_mpm.v2.data.audit import audit_v2_data_root
from spur_mpm.v2.isolation import check_disk_headroom, v2_paths


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=paths["data"])
    p.add_argument("--out", type=Path, default=paths["cache"] / "manifest_v2.json")
    args = p.parse_args(argv)

    manifest = audit_v2_data_root(args.data_root, write_manifest_to=args.out)

    print("=== SPUR-MPM v2 Storage & Isolation Check ===")
    for key in ("runs", "cache", "data"):
        dh = check_disk_headroom(paths[key], min_free_gb=5.0, strict=False)
        print(f"  {key:6s}: {paths[key]} -> {dh.resolved_path} ({dh.free_gb:.1f} / {dh.total_gb:.1f} GiB free)")

    print("\n=== Existing Local Datasets (00_existing_local) ===")
    ex = manifest["existing_local"]
    d3 = ex["dryad_3pm"]
    print(f"  Dryad 3P       : {d3['status']} ({d3.get('n_volumes', 0)} stacks, groups={d3.get('groups', [])})")
    sqh = ex["mpm_3p_sqh"]
    print(f"  MPM-3P-SQH     : {sqh['status']} ({sqh.get('n_movies', 0)} videos)")
    fmd = ex["fmd_twophoton"]
    print(f"  FMD Two-Photon : {fmd['status']} (subsets={list(fmd.get('subsets', {}).keys())})")

    print("\n=== Uploaded / Reserved Dataset Slots (01..10) ===")
    for slot, info in manifest["uploaded_slots"].items():
        extra = ""
        if slot == "01_struct_minivess":
            extra = f"pairs={info.get('n_pairs', 0)}, aligned_gt={info.get('n_aligned_gt', 0)}"
        elif slot == "02_struct_deepd3":
            extra = f"d3set={info.get('n_d3set', 0)}, tiff={info.get('n_tiff', 0)}, weights={len(info.get('weights', []))}"
        else:
            extra = f"files={info.get('n_files', 0)}, tiff={info.get('n_tiff', 0)}"
        print(f"  [{info['priority']}] {slot:32s} | {info['status']:28s} | {extra}")
        for w in info.get("warnings", []):
            print(f"       WARNING: {w}")

    print(f"\nManifest saved to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
