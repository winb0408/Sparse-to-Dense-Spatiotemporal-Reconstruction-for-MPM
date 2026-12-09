"""CLI: Build verified zero-leakage animal/group k-fold split files in ``cache_v2/splits/``.

Usage:
    python -m spur_mpm.v2.scripts.prepare_v2_splits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.audit import audit_v2_data_root
from spur_mpm.v2.data.splits import make_group_kfold_splits, verify_protocol_no_leakage
from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths


def _neurofinder_records(manifest: dict, data_root: Path) -> list[dict]:
    """Return extracted Neurofinder records with stable paths and metadata."""
    slot = manifest.get("uploaded_slots", {}).get("08_func_neurofinder", {})
    out: list[dict] = []
    for raw in slot.get("records", []):
        if not raw.get("extracted"):
            continue
        rec = dict(raw)
        ds = data_root / "08_func_neurofinder" / str(rec["sample_id"])
        rec.setdefault("path", str(ds.resolve()))
        rec.setdefault("info_path", str((ds / "info.json").resolve()))
        rec.setdefault("image_dir", str((ds / "images").resolve()))
        rec.setdefault("regions_path", str((ds / "regions" / "regions.json").resolve()))
        rec["noisy_path"] = str((paths_cache := v2_paths()["cache"] / "neurofinder_npy" / f"{rec['sample_id']}.npy"))
        rec["clean_path"] = rec["noisy_path"]
        out.append(rec)
    return sorted(out, key=lambda r: str(r["sample_id"]))


def _write_neurofinder_protocols(out_dir: Path, manifest: dict, data_root: Path) -> None:
    records = _neurofinder_records(manifest, data_root)
    by_id = {str(r["sample_id"]): r for r in records}
    required = {
        "neurofinder.00.00", "neurofinder.00.01", "neurofinder.00.04", "neurofinder.00.05",
        "neurofinder.00.08", "neurofinder.02.00", "neurofinder.02.01",
        "neurofinder.01.00", "neurofinder.01.01", "neurofinder.03.00", "neurofinder.04.00",
    }
    missing = sorted(required - set(by_id))
    if missing:
        print(f"Neurofinder: skipped protocol generation; missing extracted packages: {missing}")
        return

    train = ["neurofinder.00.00", "neurofinder.00.01", "neurofinder.00.04", "neurofinder.00.05", "neurofinder.02.00"]
    early_val = ["neurofinder.00.08"]
    calib = ["neurofinder.00.08"]
    test = ["neurofinder.02.01", "neurofinder.01.00", "neurofinder.01.01", "neurofinder.03.00", "neurofinder.04.00"]
    s1 = {
        "schema": "spur_mpm_v2_neurofinder_protocol_v1",
        "protocol": "S1_crosslab",
        "description": "Svoboda train -> unseen Svoboda mouse + external-lab zero-shot test",
        "train": train,
        "val": early_val,
        "calib": calib,
        "test": test,
        "val_frame_ranges": {"neurofinder.00.08": [[0, 1600]]},
        "calib_frame_ranges": {"neurofinder.00.08": [[1700, 3336]]},
        "safety_gap": {"neurofinder.00.08": [1600, 1700]},
        "train_groups": sorted({by_id[x]["group_id"] for x in train}),
        "val_groups": sorted({by_id[x]["group_id"] for x in early_val}),
        "calib_groups": sorted({by_id[x]["group_id"] for x in calib}),
        "test_groups": sorted({by_id[x]["group_id"] for x in test}),
        "folds": [{"fold": 0, "train": train, "val": early_val, "test": test, "train_groups": sorted({by_id[x]["group_id"] for x in train}), "val_groups": sorted({by_id[x]["group_id"] for x in early_val}), "test_groups": sorted({by_id[x]["group_id"] for x in test})}],
    }
    # Calibration is deliberately a time-disjoint role within the same unseen
    # mouse, so group-level verification treats val/calib as an approved pair.
    verify_protocol_no_leakage({k: v for k, v in s1.items() if k != "calib"}, records)
    val_lo, val_hi = s1["val_frame_ranges"]["neurofinder.00.08"][0]
    cal_lo, cal_hi = s1["calib_frame_ranges"]["neurofinder.00.08"][0]
    if max(val_lo, cal_lo) < min(val_hi, cal_hi):
        raise RuntimeError("S1 validation/calibration frame ranges overlap")
    save_json(out_dir / "neurofinder_s1_crosslab.json", s1)

    s2_specs = {
        "lolo1_leave_ucl": {
            "train": train + ["neurofinder.03.00", "neurofinder.04.00"],
            "val": ["neurofinder.00.08"], "calib": [],
            "test": ["neurofinder.01.00", "neurofinder.01.01"],
        },
        "lolo2_leave_columbia_harvard": {
            "train": train + ["neurofinder.01.00", "neurofinder.01.01"],
            "val": ["neurofinder.00.08"], "calib": [],
            "test": ["neurofinder.03.00", "neurofinder.04.00"],
        },
        "lolo3_leave_svoboda": {
            "train": ["neurofinder.01.00", "neurofinder.03.00", "neurofinder.04.00"],
            "val": ["neurofinder.01.01"], "calib": [],
            "test": ["neurofinder.00.08", "neurofinder.02.01"],
        },
    }
    folds = []
    for name, spec in s2_specs.items():
        verify_protocol_no_leakage(spec, records)
        folds.append({"fold": name, **spec, "train_groups": sorted({by_id[x]["group_id"] for x in spec["train"]}), "val_groups": sorted({by_id[x]["group_id"] for x in spec["val"]}), "test_groups": sorted({by_id[x]["group_id"] for x in spec["test"]})})
    save_json(out_dir / "neurofinder_s2_lolo3.json", {"schema": "spur_mpm_v2_neurofinder_lolo_v1", "protocol": "S2_lolo3", "folds": folds})
    save_json(out_dir / "neurofinder_records.json", {"records": records})
    print(f"Prepared Neurofinder S1/S2 protocols ({len(records)} packages, {len({r['group_id'] for r in records})} mice) -> {out_dir}")


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=paths["cache"] / "manifest_v2.json")
    p.add_argument("--out-dir", type=Path, default=paths["cache"] / "splits")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    else:
        manifest = audit_v2_data_root(write_manifest_to=args.manifest)

    out_dir = assert_v2_writable_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Neurofinder cross-lab protocols (S1 primary + S2 LOLO robustness)
    _write_neurofinder_protocols(out_dir, manifest, paths["data"])

    # 1. Dryad 3P vessels (M1 / M2 / M3 exact 3-fold leave-one-mouse-out)
    dryad = manifest["existing_local"]["dryad_3pm"]
    if dryad.get("records"):
        recs = dryad["records"]
        save_json(out_dir / "dryad_3pm_records.json", {"records": recs})
        split = make_group_kfold_splits(recs, n_folds=3, seed=args.seed)
        save_json(out_dir / "dryad_3pm_3fold.json", split)
        print(f"Prepared Dryad 3P 3-fold split ({len(recs)} volumes, {split['n_groups']} mice) -> {out_dir}")

    # 2. MiniVess (once uploaded & aligned)
    mv = manifest["uploaded_slots"].get("01_struct_minivess", {})
    mv_recs = [r for r in mv.get("records", []) if r.get("mask_aligned") is True]
    if len({r["group_id"] for r in mv_recs}) >= 3:
        save_json(out_dir / "minivess_records.json", {"records": mv_recs})
        split = make_group_kfold_splits(mv_recs, n_folds=min(5, len({r["group_id"] for r in mv_recs})), seed=args.seed)
        save_json(out_dir / "minivess_kfold.json", split)
        print(f"Prepared MiniVess split ({len(mv_recs)} paired volumes) -> {out_dir}")
    else:
        print(f"MiniVess: skipped split generation (aligned paired volumes={len(mv_recs)}, waiting for upload)")

    # 3. DeepD3 (once uploaded)
    d3 = manifest["uploaded_slots"].get("02_struct_deepd3", {})
    d3_recs = d3.get("records", [])
    if len({r["group_id"] for r in d3_recs}) >= 3:
        save_json(out_dir / "deepd3_records.json", {"records": d3_recs})
        split = make_group_kfold_splits(d3_recs, n_folds=min(5, len({r["group_id"] for r in d3_recs})), seed=args.seed)
        save_json(out_dir / "deepd3_kfold.json", split)
        print(f"Prepared DeepD3 split ({len(d3_recs)} stacks) -> {out_dir}")
    else:
        print(f"DeepD3  : skipped split generation (records={len(d3_recs)}, waiting for upload)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
