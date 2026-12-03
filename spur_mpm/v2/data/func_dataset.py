"""Functional 2D+T (TYX) calcium imaging PyTorch datasets for SPUR-MPM v2 (Phase 2)."""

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

__all__ = ["FuncClipDataset", "FuncWindowDataset", "load_func_records"]


def load_func_records(
    records: list[dict[str, Any]],
    *,
    norm_stats: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Load functional TYX movies (noisy input + optional clean GT reference) and normalize."""
    raw_targets = []
    loaded = []
    for rec in records:
        if "noisy_array" in rec:
            noisy = np.asarray(rec["noisy_array"], dtype=np.float32)
        else:
            noisy, _ = read_volume(rec["noisy_path"])
            noisy = noisy.astype(np.float32)

        if "clean_array" in rec and rec["clean_array"] is not None:
            clean = np.asarray(rec["clean_array"], dtype=np.float32)
        elif rec.get("clean_path"):
            clean, _ = read_volume(rec["clean_path"])
            clean = clean.astype(np.float32)
        else:
            clean = noisy

        if noisy.shape != clean.shape or noisy.ndim != 3:
            raise ValueError(f"Expected matching 3D TYX movies, got noisy={noisy.shape}, clean={clean.shape}")

        raw_targets.append(clean)
        loaded.append(
            {
                "sample_id": str(rec["sample_id"]),
                "group_id": str(rec["group_id"]),
                "raw_noisy": noisy,
                "raw_clean": clean,
                "pixel_um": float(rec.get("pixel_um", 1.0)),
                "fps_hz": float(rec.get("fps_hz", 30.0)),
            }
        )

    stats = fit_robust_norm(raw_targets) if norm_stats is None else dict(norm_stats)
    for item in loaded:
        # Use higher upper clip (4.0) so bright calcium transients (ΔF/F > 100%) are NEVER clipped!
        item["noisy"] = apply_robust_norm(item.pop("raw_noisy"), stats, clip_min=-0.2, clip_max=4.0)
        item["clean"] = apply_robust_norm(item.pop("raw_clean"), stats, clip_min=-0.2, clip_max=4.0)
    return loaded, stats


def _build_tyx_item(
    noisy_clip: np.ndarray,
    clean_clip: np.ndarray,
    pixel_um: float,
    spec: SamplingSpecV2,
    *,
    t0: int,
    sample_id: str,
    temporal_blend_i0: float = 0.0,
) -> dict[str, Any]:
    t_len, h, w = noisy_clip.shape
    mask = generate_mask((t_len, h, w), spec, axis0_offset=t0)
    y_obs = apply_mask(noisy_clip, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="TYX", temporal_blend=temporal_blend_i0)
    dist_y = distance_to_observed(
        mask,
        axes="TYX",
        sampling_dy_dz=(1.0, pixel_um),
        normalize_by=max(float(spec.ky) * pixel_um, 1e-3),
    )

    return {
        "sample_id": sample_id,
        "t0": int(t0),
        "target": torch.from_numpy(clean_clip[None, ...].copy()),
        "y_obs": torch.from_numpy(y_obs[None, ...].copy()),
        "mask": torch.from_numpy(mask[None, ...].astype(np.float32)),
        "i0": torch.from_numpy(i0[None, ...].copy()),
        "dist_map": torch.from_numpy(dist_y[None, ...].copy()),
    }


class FuncClipDataset(Dataset):
    """Random ``(T, Y, X)`` clip dataset for functional calcium imaging training."""

    axes: str = "TYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_tyx: tuple[int, int, int] = (32, 128, 128),
        clips_per_epoch: int = 512,
        seed: int = 0,
        augment: bool = True,
        temporal_blend_i0: float = 0.0,
    ) -> None:
        if spec.axes != "TYX":
            raise ValueError(f"FuncClipDataset requires TYX SamplingSpecV2, got {spec.axes!r}")
        if not items:
            raise ValueError("FuncClipDataset received empty items list")
        self.items = items
        self.spec = spec
        self.crop_tyx = tuple(int(c) for c in crop_tyx)
        self.clips_per_epoch = int(clips_per_epoch)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.temporal_blend_i0 = float(temporal_blend_i0)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.clips_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 131)
        rec = self.items[int(rng.integers(0, len(self.items)))]
        noisy = rec["noisy"]
        clean = rec["clean"]
        t_tot, h_tot, w_tot = noisy.shape
        ct, cy, cx = self.crop_tyx
        ct_eff, cy_eff, cx_eff = min(ct, t_tot), min(cy, h_tot), min(cx, w_tot)

        t0 = int(rng.integers(0, t_tot - ct_eff + 1))
        y0 = int(rng.integers(0, h_tot - cy_eff + 1))
        x0 = int(rng.integers(0, w_tot - cx_eff + 1))

        n_clip = noisy[t0 : t0 + ct_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff]
        c_clip = clean[t0 : t0 + ct_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff]

        if self.augment:
            # Spatial flips only (NEVER reverse time: calcium kinetics are asymmetric!)
            if rng.random() < 0.5:
                n_clip = n_clip[:, :, ::-1]
                c_clip = c_clip[:, :, ::-1]
            if rng.random() < 0.5:
                n_clip = n_clip[:, ::-1, :]
                c_clip = c_clip[:, ::-1, :]

        return _build_tyx_item(
            n_clip.copy(),
            c_clip.copy(),
            rec["pixel_um"],
            self.spec,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
        )


class FuncWindowDataset(Dataset):
    """Deterministic temporal sliding-window TYX validation dataset."""

    axes: str = "TYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_tyx: tuple[int, int, int] = (32, 128, 128),
        t_stride: int = 32,
        temporal_blend_i0: float = 0.0,
    ) -> None:
        if spec.axes != "TYX":
            raise ValueError(f"FuncWindowDataset requires TYX SamplingSpecV2, got {spec.axes!r}")
        self.items = items
        self.spec = spec
        self.crop_tyx = tuple(int(c) for c in crop_tyx)
        self.temporal_blend_i0 = float(temporal_blend_i0)
        self.windows: list[tuple[int, int, int, int]] = []
        ct, cy, cx = self.crop_tyx
        for vi, rec in enumerate(items):
            t_tot, h_tot, w_tot = rec["noisy"].shape
            ct_eff = min(ct, t_tot)
            cy_eff = min(cy, h_tot)
            cx_eff = min(cx, w_tot)
            y0 = (h_tot - cy_eff) // 2
            x0 = (w_tot - cx_eff) // 2
            for t0 in range(0, max(1, t_tot - ct_eff + 1), max(1, int(t_stride))):
                self.windows.append((vi, t0, y0, x0))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        vi, t0, y0, x0 = self.windows[idx]
        rec = self.items[vi]
        noisy = rec["noisy"]
        clean = rec["clean"]
        t_tot, h_tot, w_tot = noisy.shape
        ct_eff = min(self.crop_tyx[0], t_tot)
        cy_eff = min(self.crop_tyx[1], h_tot)
        cx_eff = min(self.crop_tyx[2], w_tot)

        n_clip = noisy[t0 : t0 + ct_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff]
        c_clip = clean[t0 : t0 + ct_eff, y0 : y0 + cy_eff, x0 : x0 + cx_eff]
        return _build_tyx_item(
            n_clip.copy(),
            c_clip.copy(),
            rec["pixel_um"],
            self.spec,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
        )
