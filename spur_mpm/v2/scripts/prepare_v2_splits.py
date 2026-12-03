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
from spur_mpm.v2.data.splits import make_group_kfold_splits
from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths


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
