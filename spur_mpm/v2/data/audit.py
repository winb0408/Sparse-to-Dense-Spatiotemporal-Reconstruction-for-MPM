"""Automated dataset discovery, metadata/GT alignment audit, and manifest_v2 builder.

Scans ``data_v2/`` (pointing to ``/data2/wjb/SPUR_MPM_v2_data/``) covering:
- Existing local datasets (Dryad 3P, MPM-3P-SQH, FMD Two-Photon)
- Phase 1 P0 uploads (01_struct_minivess, 02_struct_deepd3)
- Phase 2/3 P0-P2 uploads (03..10: DeepCAD-RT, Fuhrmann 3P mPFC, Neurofinder, CASCADE, SUPPORT)
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.io import (
    inspect_deepd3_d3set,
    inspect_tiff_header,
    read_nifti_pure_python,
)
from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths

__all__ = [
    "DATASET_SLOTS",
    "parse_neurofinder_mouse_id",
    "audit_dryad_3p",
    "audit_sqh_3p",
    "audit_fmd_2p",
    "audit_minivess",
    "audit_deepd3",
    "audit_neurofinder",
    "audit_generic_slot",
    "audit_v2_data_root",
]


def parse_neurofinder_mouse_id(info: dict[str, Any]) -> str:
    """Return the biological mouse identifier from Neurofinder ``info.json``.

    Neurofinder's ``animal`` field is the literal species name ``"Mouse"`` for
    every package.  The stable animal key is the leading identifier in
    ``info["id"]``: this deliberately keeps multiple FOVs/runs from one mouse
    together (for example ``00.00`` and ``00.01`` are both ``an229716``).
    """
    raw = str(info.get("id", "")).strip()
    if not raw:
        raise ValueError("Neurofinder info.json is missing a non-empty 'id'")
    match = re.match(r"([A-Za-z]+_?\d+)", raw)
    if match is None:
        # External packages such as UCL use IDs like 20141213_L83_007.  The
        # first date+animal token is still the recording-level animal key.
        tokens = [tok for tok in re.split(r"[_-]+", raw) if tok]
        if len(tokens) >= 2 and re.fullmatch(r"\d{8}", tokens[0]):
            return f"{tokens[0]}_{tokens[1]}"
        return raw
    return match.group(1)

DATASET_SLOTS: tuple[dict[str, str], ...] = (
    {"slot": "01_struct_minivess", "name": "MiniVess", "phase": "Phase 1", "priority": "P0", "axes": "ZYX"},
    {"slot": "08_func_neurofinder", "name": "Neurofinder (11-pack)", "phase": "Phase 2", "priority": "P0", "axes": "TYX"},
    {"slot": "02_struct_deepd3", "name": "DeepD3 (Optional)", "phase": "Phase 1-Ext", "priority": "P1", "axes": "ZYX"},
    {"slot": "03_func_deepcad_synthetic", "name": "DeepCAD-RT Synthetic (Optional)", "phase": "Phase 2-Ext", "priority": "P1", "axes": "TYX"},
    {"slot": "04_func_deepcad_mouse_pop", "name": "DeepCAD-RT Mouse Pop (Optional)", "phase": "Phase 2-Ext", "priority": "P1", "axes": "TYX"},
    {"slot": "05_func_deepcad_mouse_spines", "name": "DeepCAD-RT Mouse Spines (Optional)", "phase": "Phase 2-Ext", "priority": "P1", "axes": "TYX"},
    {"slot": "06_3p_fuhrmann_mpfc", "name": "Fuhrmann 2025 3P mPFC (Optional)", "phase": "Phase 1/2-Ext", "priority": "P1", "axes": "ZYX/TYX"},
    {"slot": "07_func_deepcad_mouse_neurites", "name": "DeepCAD-RT Mouse Neurites (Optional)", "phase": "Phase 2-Ext", "priority": "P1", "axes": "TYX"},
    {"slot": "09_eval_cascade", "name": "CASCADE (Optional)", "phase": "Phase 2-Ext", "priority": "P2", "axes": "EVAL"},
    {"slot": "10_opt_support", "name": "SUPPORT (Optional)", "phase": "Phase 2-Ext", "priority": "P2", "axes": "TYX"},
)

_DRYAD_VESSEL_RE = re.compile(
    r"Mouse\s+(\d+)\s+FOV\s+([IVX]+)\s+Vessels?\s+Session\s+(\d+)\.tif$",
    re.IGNORECASE,
)


def audit_dryad_3p(root: Path) -> dict[str, Any]:
    """Index existing local Dryad 3P vascular stacks (M1/M2/M3) strictly read-only."""
    if not root.exists():
        return {"status": "missing", "root": str(root), "records": []}
    records = []
    for tif in sorted(root.rglob("*.tif")):
        m = _DRYAD_VESSEL_RE.search(tif.name)
        if not m:
            continue
        mouse_num, fov_roman, sess_num = m.group(1), m.group(2).upper(), m.group(3)
        hdr = inspect_tiff_header(tif)
        sample_id = f"M{mouse_num}_FOV{fov_roman}_S{sess_num}_vessels"
        records.append(
            {
                "sample_id": sample_id,
                "group_id": f"M{mouse_num}",
                "mouse_id": f"M{mouse_num}",
                "fov_id": fov_roman,
                "session_id": f"S{sess_num}",
                "axes": "ZYX",
                "image_path": str(tif.resolve()),
                "gt_mask_path": None,
                "shape": list(hdr["shape"]),
                "dtype": hdr["dtype"],
                "voxel_um": [5.0, 0.98, 0.98],
            }
        )
    return {
        "name": "Dryad_3PM",
        "status": "ready" if len(records) >= 6 else "partial",
        "root": str(root.resolve()),
        "n_volumes": len(records),
        "groups": sorted({r["group_id"] for r in records}),
        "records": records,
    }


def audit_sqh_3p(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"status": "missing", "root": str(root), "records": []}
    records = []
    for tif in sorted(root.glob("*.tif")):
        hdr = inspect_tiff_header(tif)
        records.append(
            {
                "sample_id": re.sub(r"[^A-Za-z0-9_]+", "_", tif.stem).strip("_"),
                "group_id": tif.stem,
                "axes": "TYX",
                "image_path": str(tif.resolve()),
                "shape": list(hdr["shape"]),
                "dtype": hdr["dtype"],
            }
        )
    return {
        "name": "MPM-3P-SQH",
        "status": "ready" if records else "missing",
        "root": str(root.resolve()),
        "n_movies": len(records),
        "records": records,
    }


def audit_fmd_2p(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"status": "missing", "root": str(root), "subsets": {}}
    subsets = {}
    for sub in sorted(root.glob("TwoPhoton_*")):
        if not sub.is_dir():
            continue
        raws = list((sub / "raw").rglob("*.png")) if (sub / "raw").exists() else []
        gts = list((sub / "gt").rglob("*.png")) if (sub / "gt").exists() else []
        subsets[sub.name] = {"n_raw_png": len(raws), "n_gt_png": len(gts), "path": str(sub.resolve())}
    return {
        "name": "FMD_TwoPhoton",
        "status": "ready" if subsets else "missing",
        "root": str(root.resolve()),
        "subsets": subsets,
    }


def _strip_nifti_stem(path: Path) -> str:
    name = path.name
    for ext in (".nii.gz", ".nii", ".tiff", ".tif"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return path.stem


def _is_mask_file(path: Path) -> bool:
    s = path.as_posix().lower()
    stem = _strip_nifti_stem(path).lower()
    if stem.endswith(("_y", "-y")):
        return True
    return any(tok in s for tok in ("_seg", "-seg", "/seg/", "mask", "_gt", "-gt", "label", "annot"))


def _canonical_stem(stem: str) -> str:
    s = stem.lower()
    for suf in ("_y", "-y", "_seg", "-seg", "_mask", "-mask", "_gt", "-gt", "_label", "-label", "_img", "-img", "_raw", "-raw"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s


def audit_minivess(slot_dir: Path) -> dict[str, Any]:
    """Discover MiniVess NIfTI/TIFF raw + expert 3D GT pairs and verify shape alignment."""
    if not slot_dir.exists():
        return {"status": "pending_upload", "n_files": 0, "pairs": [], "warnings": []}

    # Prefer canonical MiniVess/ subdir when present (avoids duplicate example files in minivess-main/)
    search_root = (slot_dir / "MiniVess") if (slot_dir / "MiniVess").is_dir() else slot_dir

    vol_files = sorted(
        p for p in search_root.rglob("*")
        if p.is_file()
        and "minivess-main" not in p.parts
        and (
            p.name.lower().endswith(".nii.gz")
            or p.suffix.lower() in (".nii", ".tif", ".tiff")
        )
    )
    json_by_key: dict[str, Path] = {}
    for jp in sorted(search_root.rglob("*.json")):
        if "minivess-main" not in jp.parts:
            json_by_key[jp.stem.lower()] = jp
    archives = sorted(p.name for p in slot_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".zip", ".tar", ".gz") and not p.name.lower().endswith(".nii.gz"))

    if not vol_files:
        return {
            "status": "archive_present_needs_extract" if archives else "pending_upload",
            "n_files": len(archives),
            "archives": archives,
            "pairs": [],
            "warnings": [],
        }

    raw_by_key: dict[str, Path] = {}
    mask_by_key: dict[str, Path] = {}
    for f in vol_files:
        key = _canonical_stem(_strip_nifti_stem(f))
        if _is_mask_file(f):
            mask_by_key[key] = f
        else:
            raw_by_key[key] = f

    pairs = []
    warnings = []
    for key, img_p in sorted(raw_by_key.items()):
        msk_p = mask_by_key.get(key)
        try:
            if img_p.name.lower().endswith((".nii", ".nii.gz")):
                _, meta_i = read_nifti_pure_python(img_p, header_only=True, to_zyx=True)
            else:
                meta_i = inspect_tiff_header(img_p)
        except Exception as exc:
            warnings.append(f"Failed reading header of {img_p.name}: {exc}")
            continue

        aligned = None
        if msk_p is not None:
            try:
                if msk_p.name.lower().endswith((".nii", ".nii.gz")):
                    _, meta_m = read_nifti_pure_python(msk_p, header_only=True, to_zyx=True)
                else:
                    meta_m = inspect_tiff_header(msk_p)
                aligned = tuple(meta_i["shape"]) == tuple(meta_m["shape"])
                if not aligned:
                    warnings.append(f"Shape mismatch for {key}: img={meta_i['shape']} vs mask={meta_m['shape']}")
            except Exception as exc:
                warnings.append(f"Failed reading mask header of {msk_p.name}: {exc}")
                aligned = False

        # Derive group_id from mouse/animal prefix if present, else sample key
        gm = re.match(r"([a-zA-Z]+_?\d+)", key)
        group_id = gm.group(1) if gm else key

        # Extract physical voxel spacing from MiniVess JSON or NIfTI header, guarding dz <= 0
        vox = list(meta_i["voxel_um"]) if meta_i.get("voxel_um") else [1.0, 1.0, 1.0]
        jp = json_by_key.get(key)
        if jp is not None:
            try:
                jm = json.loads(jp.read_text(encoding="utf-8"))
                dz_j = float(jm.get("z step-size", 0.0))
                dy_j = float(jm.get("physical size y", 0.0))
                dx_j = float(jm.get("physical size x", 0.0))
                if dy_j > 0 and dx_j > 0:
                    vox = [dz_j if dz_j > 0 else (vox[0] if vox[0] > 0 else 2.0), dy_j, dx_j]
            except Exception as exc:
                warnings.append(f"Failed parsing JSON metadata for {key}: {exc}")
        if vox[0] <= 0:
            vox[0] = 2.0
        if vox[1] <= 0:
            vox[1] = 1.0
        if vox[2] <= 0:
            vox[2] = 1.0

        pairs.append(
            {
                "sample_id": key,
                "group_id": group_id,
                "axes": "ZYX",
                "image_path": str(img_p.resolve()),
                "gt_mask_path": str(msk_p.resolve()) if msk_p else None,
                "shape": list(meta_i["shape"]),
                "dtype": meta_i["dtype"],
                "voxel_um": vox,
                "mask_aligned": aligned,
            }
        )

    n_aligned = sum(1 for p in pairs if p["mask_aligned"] is True)
    status = "ready" if (pairs and n_aligned == len(pairs)) else ("partial" if pairs else "pending_upload")
    return {
        "status": status,
        "n_files": len(vol_files),
        "n_pairs": len(pairs),
        "n_aligned_gt": n_aligned,
        "archives": archives,
        "records": pairs,
        "warnings": warnings,
    }


def audit_deepd3(slot_dir: Path) -> dict[str, Any]:
    """Discover DeepD3 ``.d3set`` / TIFF stacks and official pretrained ``.h5`` weights."""
    if not slot_dir.exists():
        return {"status": "pending_upload", "n_files": 0, "records": [], "weights": [], "warnings": []}

    d3sets = sorted(slot_dir.rglob("*.d3set"))
    tiffs = sorted(p for p in slot_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".tif", ".tiff"))
    h5s = sorted(p for p in slot_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".h5", ".hdf5"))
    archives = sorted(p.name for p in slot_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".zip", ".tar"))

    records = []
    warnings = []
    for ds in d3sets:
        try:
            info = inspect_deepd3_d3set(ds)
            records.append(
                {
                    "sample_id": ds.stem,
                    "group_id": ds.stem,
                    "axes": "ZYX",
                    "image_path": str(ds.resolve()),
                    "format": "d3set",
                    "n_internal_datasets": len(info["datasets"]),
                    "datasets": info["datasets"],
                }
            )
        except Exception as exc:
            warnings.append(f"Failed inspecting {ds.name}: {exc}")

    for tif in tiffs:
        try:
            hdr = inspect_tiff_header(tif)
            records.append(
                {
                    "sample_id": tif.stem,
                    "group_id": tif.stem,
                    "axes": "ZYX",
                    "image_path": str(tif.resolve()),
                    "format": "tiff",
                    "shape": list(hdr["shape"]),
                    "dtype": hdr["dtype"],
                }
            )
        except Exception as exc:
            warnings.append(f"Failed inspecting {tif.name}: {exc}")

    total = len(d3sets) + len(tiffs) + len(h5s)
    if records:
        status = "ready"
    elif archives:
        status = "archive_present_needs_extract"
    elif h5s:
        status = "weights_only"
    else:
        status = "pending_upload"

    return {
        "status": status,
        "n_files": total + len(archives),
        "n_d3set": len(d3sets),
        "n_tiff": len(tiffs),
        "weights": [str(p.resolve()) for p in h5s],
        "archives": archives,
        "records": records,
        "warnings": warnings,
    }


def audit_neurofinder(slot_dir: Path) -> dict[str, Any]:
    """Audit Neurofinder 11-pack (extracted dirs or .zip archives) using official info.json & regions.json."""
    if not slot_dir.exists():
        return {"status": "pending_upload", "n_files": 0, "n_datasets": 0, "records": [], "warnings": []}

    records = []
    warnings = []
    seen_ids: set[str] = set()

    # 1. Extracted neurofinder directories containing info.json
    for info_p in sorted(slot_dir.rglob("info.json")):
        ds_dir = info_p.parent
        ds_id = ds_dir.name
        try:
            info = json.loads(info_p.read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.append(f"Failed parsing {info_p}: {exc}")
            continue
        reg_p = ds_dir / "regions" / "regions.json"
        img_dir = ds_dir / "images"
        n_frames = len(list(img_dir.glob("*.tif*"))) if img_dir.exists() else 0
        n_rois = len(json.loads(reg_p.read_text(encoding="utf-8"))) if reg_p.exists() else 0
        seen_ids.add(ds_id)
        try:
            mouse_id = parse_neurofinder_mouse_id(info)
        except ValueError as exc:
            warnings.append(f"{info_p}: {exc}")
            mouse_id = ds_id
        records.append(
            {
                "sample_id": ds_id,
                "group_id": mouse_id,
                "mouse_id": mouse_id,
                "animal_id": str(info.get("animal", "")),
                "lab": str(info.get("lab", "")),
                "region": str(info.get("region", "")),
                "indicator": str(info.get("indicator", "")),
                "rate_hz": info.get("rate-hz"),
                "fps_hz": info.get("rate-hz"),
                "pixel_um": (1.0 / float(info["pixels-per-micron"]) if float(info.get("pixels-per-micron", 0.0)) > 0 else None),
                "axes": "TYX",
                "extracted": True,
                "path": str(ds_dir.resolve()),
                "info_path": str(info_p.resolve()),
                "image_dir": str(img_dir.resolve()),
                "regions_path": str(reg_p.resolve()) if reg_p.exists() else None,
                "n_frames": n_frames,
                "n_rois": n_rois,
            }
        )

    # 2. Unextracted neurofinder.*.zip archives (peek info.json without decompressing images)
    archives = []
    for zp in sorted(slot_dir.rglob("*.zip")):
        archives.append(zp.name)
        ds_id = zp.stem
        if ds_id in seen_ids:
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                info_members = [n for n in names if n.endswith("info.json")]
                reg_members = [n for n in names if n.endswith("regions/regions.json")]
                info = json.loads(zf.read(info_members[0]).decode("utf-8")) if info_members else {}
                n_rois = len(json.loads(zf.read(reg_members[0]).decode("utf-8"))) if reg_members else 0
                n_tifs = sum(1 for n in names if "/images/" in n and n.lower().endswith((".tif", ".tiff")))
            mouse_id = parse_neurofinder_mouse_id(info)
            records.append(
                {
                    "sample_id": ds_id,
                    "group_id": mouse_id,
                    "mouse_id": mouse_id,
                    "animal_id": str(info.get("animal", "")),
                    "lab": str(info.get("lab", "")),
                    "region": str(info.get("region", "")),
                    "indicator": str(info.get("indicator", "")),
                    "rate_hz": info.get("rate-hz"),
                    "fps_hz": info.get("rate-hz"),
                    "axes": "TYX",
                    "extracted": False,
                    "archive_path": str(zp.resolve()),
                    "n_frames": n_tifs,
                    "n_rois": n_rois,
                }
            )
        except Exception as exc:
            warnings.append(f"Failed inspecting archive {zp.name}: {exc}")

    n_extracted = sum(1 for r in records if r.get("extracted"))
    if n_extracted > 0:
        status = "ready"
    elif archives:
        status = "archive_present_needs_extract"
    else:
        status = "pending_upload"

    return {
        "status": status,
        "n_files": len(records) + len(archives),
        "n_datasets": len(records),
        "n_extracted": n_extracted,
        "archives": archives,
        "animals": sorted({r["group_id"] for r in records if r.get("group_id")}),
        "records": records,
        "warnings": warnings,
    }


def audit_generic_slot(slot_dir: Path, *, axes: str) -> dict[str, Any]:
    """Inspect any uploaded dataset folder (DeepCAD-RT, Fuhrmann 3P, Neurofinder, CASCADE, SUPPORT)."""
    if not slot_dir.exists():
        return {"status": "pending_upload", "n_files": 0, "records": [], "warnings": []}

    files = sorted(p for p in slot_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    if not files:
        return {"status": "pending_upload", "n_files": 0, "records": [], "warnings": []}

    records = []
    warnings = []
    archives = []
    for f in files:
        ext = f.suffix.lower()
        if ext in (".tif", ".tiff"):
            try:
                hdr = inspect_tiff_header(f)
                records.append(
                    {
                        "sample_id": f.stem,
                        "group_id": f.parent.name if f.parent != slot_dir else f.stem,
                        "axes": axes,
                        "image_path": str(f.resolve()),
                        "shape": list(hdr["shape"]),
                        "dtype": hdr["dtype"],
                        "fps_hz": hdr.get("fps"),
                    }
                )
            except Exception as exc:
                warnings.append(f"Header read failed for {f.name}: {exc}")
        elif ext in (".zip", ".tar", ".gz"):
            archives.append(f.name)

    status = "ready" if records else ("archive_present_needs_extract" if archives else "files_present")
    return {
        "status": status,
        "n_files": len(files),
        "n_tiff": len(records),
        "archives": archives,
        "records": records,
        "warnings": warnings,
    }


def audit_v2_data_root(
    data_root: Path | None = None,
    *,
    write_manifest_to: Path | None = None,
) -> dict[str, Any]:
    """Run full read-only audit of ``data_v2/`` and optionally save ``manifest_v2.json``."""
    paths = v2_paths()
    root = Path(data_root) if data_root is not None else paths["data"]
    existing = root / "00_existing_local"

    manifest: dict[str, Any] = {
        "schema": "spur_mpm_v2_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(root.resolve()) if root.exists() else str(root),
        "existing_local": {
            "dryad_3pm": audit_dryad_3p(existing / "dryad_3pm"),
            "mpm_3p_sqh": audit_sqh_3p(existing / "mpm_3p_sqh"),
            "fmd_twophoton": audit_fmd_2p(existing / "fmd_twophoton"),
        },
        "uploaded_slots": {},
    }

    for spec in DATASET_SLOTS:
        slot = spec["slot"]
        sdir = root / slot
        if slot == "01_struct_minivess":
            res = audit_minivess(sdir)
        elif slot == "02_struct_deepd3":
            res = audit_deepd3(sdir)
        elif slot == "08_func_neurofinder":
            res = audit_neurofinder(sdir)
        else:
            res = audit_generic_slot(sdir, axes=spec["axes"])
        manifest["uploaded_slots"][slot] = {**spec, **res}

    if write_manifest_to is not None:
        safe_out = assert_v2_writable_path(write_manifest_to)
        save_json(safe_out, manifest)

    return manifest
