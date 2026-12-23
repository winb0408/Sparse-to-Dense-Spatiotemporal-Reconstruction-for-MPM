"""Structural 3D (ZYX) PyTorch datasets for SPUR-MPM v2 (Phase 1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spur_mpm.v2.data.io import apply_robust_norm, fit_robust_norm, read_volume
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    generate_mask,
    interpolate_sparse,
)

__all__ = ["StructPatchDataset", "StructWindowDataset", "load_struct_records"]


def load_struct_records(
    records: list[dict[str, Any]],
    *,
    norm_stats: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Load structural ZYX volumes + optional expert GT masks into memory and normalize."""
    raw_vols = []
    loaded = []
    for rec in records:
        if "array" in rec:
            img = np.asarray(rec["array"], dtype=np.float32)
        else:
            img, _ = read_volume(rec["image_path"])
            img = img.astype(np.float32)
        if img.ndim == 2:
            img = img[None, ...]
        raw_vols.append(img)

        gt_mask = None
        if rec.get("gt_mask_array") is not None:
            gt_mask = np.asarray(rec["gt_mask_array"], dtype=bool)
        elif rec.get("gt_mask_path"):
            gm, _ = read_volume(rec["gt_mask_path"])
            gt_mask = np.asarray(gm > 0, dtype=bool)
        if gt_mask is not None and gt_mask.ndim == 2:
            gt_mask = gt_mask[None, ...]

        voxel_um = tuple(float(v) for v in rec.get("voxel_um", (1.0, 1.0, 1.0)))
        loaded.append(
            {
                "sample_id": str(rec["sample_id"]),
                "group_id": str(rec["group_id"]),
                "raw": img,
                "gt_mask": gt_mask,
                "voxel_um": voxel_um,
            }
        )

    stats = fit_robust_norm(raw_vols) if norm_stats is None else dict(norm_stats)
    for item in loaded:
        item["image"] = apply_robust_norm(item.pop("raw"), stats)
    return loaded, stats


def _build_zyx_item(
    vol: np.ndarray,
    gt_mask: np.ndarray | None,
    voxel_um: tuple[float, float, float],
    spec: SamplingSpecV2,
    *,
    z0: int,
    z_total: int,
    sample_id: str,
) -> dict[str, Any]:
    d, h, w = vol.shape
    mask = generate_mask((d, h, w), spec, axis0_offset=z0)
    y_obs = apply_mask(vol, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="ZYX")

    dz, dy, _ = voxel_um
    # R4-03: frozen protocol-consistent normalization scale for all 25% budget
    # geometries A (ky=2,kz=2), B (ky=4,kz=1) and C (staggered_yz ky=2,kz=2).
    # Using max(2*dy, 2*dz) keeps A and C weights (trained under this value)
    # 100% consistent while removing the 2x scale confound that would arise
    # for B from max(ky*dy, kz*dz) = max(4*dy, dz).
    norm_scale = max(2.0 * float(dy), 2.0 * float(dz), 1e-3)
    dist = distance_to_observed(mask, axes="ZYX", sampling_dy_dz=(dz, dy), normalize_by=norm_scale)

    # Slice-wise physics conditioning: [log(dz / dy), depth_norm] of shape (2, Z)
    log_aniso = float(np.log(max(dz, 1e-4) / max(dy, 1e-4)))
    z_coords = (np.arange(d, dtype=np.float32) + float(z0)) / float(max(1, z_total - 1))
    cond = np.stack([np.full(d, log_aniso, dtype=np.float32), z_coords], axis=0)

    item: dict[str, Any] = {
        "sample_id": sample_id,
        "z0": int(z0),
        "target": torch.from_numpy(vol[None, ...].copy()),
        "y_obs": torch.from_numpy(y_obs[None, ...].copy()),
        "mask": torch.from_numpy(mask[None, ...].astype(np.float32)),
        "i0": torch.from_numpy(i0[None, ...].copy()),
        "dist_map": torch.from_numpy(dist[None, ...].copy()),
        "cond": torch.from_numpy(cond),
        "has_gt_mask": gt_mask is not None,
    }
    if gt_mask is not None:
        item["gt_mask"] = torch.from_numpy(gt_mask[None, ...].astype(np.float32))
    else:
        item["gt_mask"] = torch.zeros((1, d, h, w), dtype=torch.float32)
    return item


def _pad_to_crop_zyx(
    patch: np.ndarray,
    gm_patch: np.ndarray | None,
    crop_zyx: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reflect/edge pad a 3D crop if a volume is shallower than ``crop_zyx`` (e.g. MiniVess z<16)."""
    cz, cy, cx = crop_zyx
    d, h, w = patch.shape
    pz, py, px = max(0, cz - d), max(0, cy - h), max(0, cx - w)
    if pz == 0 and py == 0 and px == 0:
        return patch, gm_patch
    mode = "reflect" if (d > 1 and h > 1 and w > 1) else "edge"
    # Reflect requires pad < dim; fall back to edge when very shallow (e.g. z=5 padded to 16)
    if pz >= d or py >= h or px >= w:
        mode = "edge"
    pad_w = ((0, pz), (0, py), (0, px))
    p_out = np.pad(patch, pad_w, mode=mode)
    g_out = np.pad(gm_patch, pad_w, mode=mode) if gm_patch is not None else None
    return p_out, g_out


class StructPatchDataset(Dataset):
    """Random 3D ``(Z, Y, X)`` patch dataset for structural training."""

    axes: str = "ZYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_zyx: tuple[int, int, int] = (16, 128, 128),
        patches_per_epoch: int = 512,
        seed: int = 0,
        augment: bool = True,
    ) -> None:
        if spec.axes != "ZYX":
            raise ValueError(f"StructPatchDataset requires ZYX SamplingSpecV2, got {spec.axes!r}")
        if not items:
            raise ValueError("StructPatchDataset received empty items list")
        self.items = items
        self.spec = spec
        self.crop_zyx = tuple(int(c) for c in crop_zyx)
        self.patches_per_epoch = int(patches_per_epoch)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.patches_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 97)
        rec = self.items[int(rng.integers(0, len(self.items)))]
        vol = rec["image"]
        gm = rec["gt_mask"]
        z_tot, h_tot, w_tot = vol.shape
        cz, cy, cx = self.crop_zyx
        cz_eff, cy_eff, cx_eff = min(cz, z_tot), min(cy, h_tot), min(cx, w_tot)

        z0 = int(rng.integers(0, z_tot - cz_eff + 1))
        y0 = int(rng.integers(0, h_tot - cy_eff + 1))
        x0 = int(rng.integers(0, w_tot - cx_eff + 1))

        patch = vol[z0 : z0 + cz_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff]
        gm_patch = gm[z0 : z0 + cz_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff] if gm is not None else None
        patch, gm_patch = _pad_to_crop_zyx(patch, gm_patch, self.crop_zyx)

        if self.augment:
            if rng.random() < 0.5:
                patch = patch[:, :, ::-1]
                if gm_patch is not None:
                    gm_patch = gm_patch[:, :, ::-1]
            if rng.random() < 0.5:
                patch = patch[:, ::-1, :]
                if gm_patch is not None:
                    gm_patch = gm_patch[:, ::-1, :]

        return _build_zyx_item(
            patch.copy(),
            gm_patch.copy() if gm_patch is not None else None,
            rec["voxel_um"],
            self.spec,
            z0=z0,
            z_total=z_tot,
            sample_id=rec["sample_id"],
        )


class StructWindowDataset(Dataset):
    """Deterministic sliding-window 3D ZYX validation dataset."""

    axes: str = "ZYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_zyx: tuple[int, int, int] = (16, 128, 128),
        z_stride: int = 16,
    ) -> None:
        if spec.axes != "ZYX":
            raise ValueError(f"StructWindowDataset requires ZYX SamplingSpecV2, got {spec.axes!r}")
        self.items = items
        self.spec = spec
        self.crop_zyx = tuple(int(c) for c in crop_zyx)
        self.windows: list[tuple[int, int, int, int]] = []
        cz, cy, cx = self.crop_zyx
        for vi, rec in enumerate(items):
            z_tot, h_tot, w_tot = rec["image"].shape
            cz_eff = min(cz, z_tot)
            cy_eff = min(cy, h_tot)
            cx_eff = min(cx, w_tot)
            y0 = (h_tot - cy_eff) // 2
            x0 = (w_tot - cx_eff) // 2
            for z0 in range(0, max(1, z_tot - cz_eff + 1), max(1, int(z_stride))):
                self.windows.append((vi, z0, y0, x0))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        vi, z0, y0, x0 = self.windows[idx]
        rec = self.items[vi]
        vol = rec["image"]
        gm = rec["gt_mask"]
        z_tot, h_tot, w_tot = vol.shape
        cz_eff = min(self.crop_zyx[0], z_tot)
        cy_eff = min(self.crop_zyx[1], h_tot)
        cx_eff = min(self.crop_zyx[2], w_tot)

        patch = vol[z0 : z0 + cz_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff]
        gm_patch = gm[z0 : z0 + cz_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff] if gm is not None else None
        patch, gm_patch = _pad_to_crop_zyx(patch, gm_patch, self.crop_zyx)
        return _build_zyx_item(
            patch.copy(),
            gm_patch.copy() if gm_patch is not None else None,
            rec["voxel_um"],
            self.spec,
            z0=z0,
            z_total=z_tot,
            sample_id=rec["sample_id"],
        )
