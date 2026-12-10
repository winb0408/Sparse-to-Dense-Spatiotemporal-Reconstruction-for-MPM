"""Functional 2D+T (TYX) calcium imaging PyTorch datasets for SPUR-MPM v2 (Phase 2, R1-08..R1-12).

Hardened against all Phase 2 failure modes:
- **R1-08 (Zero-RAM-OOM lazy loading)**: `.npy` movies are opened as read-only memmaps
  (`mmap_mode="r"`), single-stream movies alias `clean -> noisy` with zero copy, and
  normalization is applied lazily to each cropped `(T, Y, X)` slice in `__getitem__`.
- **R1-09 (Per-movie observed-pixel-only normalization)**: Never leaks training lab
  `(offset, scale)` onto external labs (UCL / Columbia / Harvard); fits `(offset, scale)`
  and dark pedestal `dark_b0` strictly on observed pixels (`M=1`) of each individual movie.
- **R1-10 (Neurofinder `info.json` parser)**: Reads exact `rate-hz` and `pixel_um`
  (properly converting `pixels-per-micron` reciprocals) per recording.
- **R1-12 (Dual-Track Low-Photon Stress Simulator)**: Provides `simulate_low_photon_movie`
  to synthesize 4x–10x photon-attenuated Poisson-Gaussian calcium movies for closed-loop
  PG-DC vs Hard-DC vs No-DC verification.
"""

from __future__ import annotations

import json
from pathlib import Path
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

__all__ = [
    "parse_neurofinder_info",
    "fit_movie_obs_norm",
    "simulate_low_photon_movie",
    "FuncClipDataset",
    "FuncWindowDataset",
    "load_func_records",
]


def parse_neurofinder_info(info_path: str | Path) -> dict[str, float]:
    """Parse Neurofinder ``info.json`` into physical ``fps_hz`` and ``pixel_um`` (R1-10)."""
    meta = json.loads(Path(info_path).read_text(encoding="utf-8"))
    fps = float(meta.get("rate-hz", meta.get("fps_hz", 7.5)))
    pixel_um = 1.0
    if "um-per-pixel" in meta:
        pixel_um = float(meta["um-per-pixel"])
    elif "pixel_um" in meta:
        pixel_um = float(meta["pixel_um"])
    elif "pixels-per-micron" in meta and float(meta["pixels-per-micron"]) > 0:
        pixel_um = 1.0 / float(meta["pixels-per-micron"])
    elif "fov-um" in meta and "dimensions" in meta:
        # e.g. fov-um / width_px
        dims = meta["dimensions"]
        fov = meta["fov-um"]
        if isinstance(dims, (list, tuple)) and len(dims) >= 2:
            w_px = float(dims[-1])
            fov_val = float(fov[0] if isinstance(fov, (list, tuple)) else fov)
            if w_px > 0 and fov_val > 0:
                pixel_um = fov_val / w_px
    return {"fps_hz": fps, "pixel_um": float(pixel_um)}


def _open_movie_lazy(path: str | Path) -> np.ndarray:
    """Open `.npy` as read-only memmap (zero RAM duplication); fallback to `read_volume`."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p, mmap_mode="r")
    arr, _ = read_volume(p)
    return arr


def fit_movie_obs_norm(
    movie: np.ndarray,
    spec: SamplingSpecV2 | None = None,
    *,
    max_frames: int = 128,
    p_low: float = 1.0,
    p_high: float = 99.8,
    black_border: int = 16,
) -> dict[str, float]:
    """Fit observation-only normalization with separate dark pedestal and tissue offset.

    The outer motion-correction border is excluded from the tissue percentile
    fit.  ``dark_b0`` is estimated from that border (when present), while
    ``offset`` is a percentile of the interior observed tissue.  Keeping these
    values distinct prevents the old ``offset == dark_b0`` cancellation from
    turning dark-border recordings into an all-zero normalized movie.
    """
    t_tot, h, w = movie.shape
    border = max(0, min(int(black_border), (h - 1) // 2, (w - 1) // 2))
    step_t = max(1, t_tot // max(1, int(max_frames)))
    sub_t = np.arange(0, t_tot, step_t)[:max_frames]
    sub = np.asarray(movie[sub_t], dtype=np.float32)
    interior = np.ones((h, w), dtype=bool)
    if border:
        interior[:border] = False
        interior[-border:] = False
        interior[:, :border] = False
        interior[:, -border:] = False
    border_mask = ~interior

    obs_vals = []
    dark_vals = []
    for idx_local, t_orig in enumerate(sub_t):
        m2d = np.ones((h, w), dtype=bool)
        if spec is not None:
            m2d = generate_mask((1, h, w), spec, axis0_offset=int(t_orig))[0]
        obs_vals.append(sub[idx_local][m2d & interior])
        if border:
            dark_vals.append(sub[idx_local][m2d & border_mask])
    vals = np.concatenate([v for v in obs_vals if v.size]) if any(v.size for v in obs_vals) else sub[:, interior].ravel()
    dark_pool = np.concatenate([v for v in dark_vals if v.size]) if any(v.size for v in dark_vals) else sub[:, border_mask].ravel()

    dark_b0 = float(np.percentile(dark_pool, 1.0)) if dark_pool.size else float(np.percentile(vals, 0.1))
    lo = float(np.percentile(vals, p_low))
    # Degenerate/very dark movies still need a nonzero tissue pedestal above
    # the detector pedestal; this is metadata, not an extra subtraction.
    if lo <= dark_b0 + 1e-6:
        lo = float(np.percentile(vals, 10.0))
    hi = float(np.percentile(vals, p_high))
    scale = max(hi - lo, 1e-6)
    return {
        "offset": lo,
        "scale": scale,
        "dark_b0": dark_b0,
        "black_border": float(border),
        "p_low": float(p_low),
        "p_high": float(p_high),
    }


def simulate_low_photon_movie(
    clean_movie: np.ndarray,
    *,
    photon_reduction: float = 6.0,
    alpha_adu: float = 1.0,
    read_var_adu: float = 1.0,
    dark_pedestal_b0: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Synthesize controlled 4x–10x low-photon Poisson-Gaussian calcium movie (R1-12 dual-track).

    Takes a clean/native fluorescence movie ``(T, H, W)``, subtracts dark pedestal ``b0``,
    scales expected photon count down by ``photon_reduction``, samples exact Poisson shot
    noise + Gaussian read noise, and rescales back to the clean physical scale so metrics
    and PG-DC parameters ``(alpha_eff, read_var_eff)`` are known analytically.
    """
    if photon_reduction <= 0.0:
        raise ValueError(f"photon_reduction must be > 0, got {photon_reduction}")
    rng = np.random.default_rng(int(seed))
    clean = np.asarray(clean_movie, dtype=np.float64)
    b0 = float(np.percentile(clean, 1.0)) if dark_pedestal_b0 is None else float(dark_pedestal_b0)
    phys = np.maximum(clean - b0, 0.0)

    # Expected photon count per pixel after attenuation factor `photon_reduction`
    gain = max(float(alpha_adu), 1e-6)
    lam = np.maximum(phys / (gain * float(photon_reduction)), 0.0)
    photons = rng.poisson(lam).astype(np.float64)
    # Rescale back to clean physical ADU scale and add rescaled read noise
    read_std = float(np.sqrt(max(float(read_var_adu), 0.0)))
    noisy_phys = photons * (gain * float(photon_reduction)) + rng.normal(0.0, read_std * float(photon_reduction), size=phys.shape)
    noisy = (noisy_phys + b0).astype(np.float32)

    # Analytical effective noise variance in physical scale:
    # Var(noisy | phys) = (gain * photon_reduction) * phys + (read_var_adu * photon_reduction^2)
    meta = {
        "photon_reduction": float(photon_reduction),
        "dark_pedestal_b0": b0,
        "alpha_eff_adu": float(gain * photon_reduction),
        "read_var_eff_adu": float(max(read_var_adu, 0.0) * (photon_reduction ** 2)),
        "mean_photons_per_px": float(np.mean(lam)),
    }
    return noisy, meta


def load_func_records(
    records: list[dict[str, Any]],
    *,
    norm_stats: dict[str, float] | None = None,
    spec: SamplingSpecV2 | None = None,
    per_movie_norm: bool = True,
    black_border: int = 16,
    frame_range: tuple[int, int] | None = None,
    noise_stats_by_movie: dict[str, dict[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Lazily open functional TYX movies (memmap for `.npy`) with per-movie obs-only norm (R1-08/09).

    When ``per_movie_norm=True`` (default, recommended for multi-lab Neurofinder), each movie
    stores its own observed-pixel-only ``norm_stats`` and normalizes lazily per crop in
    ``FuncClipDataset`` / ``FuncWindowDataset`` (zero RAM duplication). If ``norm_stats`` is
    explicitly passed with ``per_movie_norm=False``, applies shared stats as in legacy tests.
    """
    loaded: list[dict[str, Any]] = []
    raw_for_global: list[np.ndarray] = []

    for rec in records:
        if "noisy_array" in rec:
            noisy = np.asarray(rec["noisy_array"], dtype=np.float32)
            is_lazy = False
        else:
            noisy = _open_movie_lazy(rec["noisy_path"])
            is_lazy = isinstance(noisy, np.memmap) or Path(rec["noisy_path"]).suffix.lower() == ".npy"

        if frame_range is not None:
            start, stop = (max(0, int(frame_range[0])), int(frame_range[1]))
            noisy = noisy[start:stop]

        if "clean_array" in rec and rec["clean_array"] is not None:
            clean = np.asarray(rec["clean_array"], dtype=np.float32)
        elif rec.get("clean_path") and str(rec["clean_path"]) != str(rec.get("noisy_path", "")):
            clean = _open_movie_lazy(rec["clean_path"])
        else:
            # Single-stream zero-copy alias!
            clean = noisy
        if frame_range is not None and clean is not noisy:
            start, stop = (max(0, int(frame_range[0])), int(frame_range[1]))
            clean = clean[start:stop]

        if noisy.shape != clean.shape or noisy.ndim != 3:
            raise ValueError(f"Expected matching 3D TYX movies, got noisy={noisy.shape}, clean={clean.shape}")

        fps_hz = float(rec.get("fps_hz", 7.5))
        pixel_um = float(rec.get("pixel_um", 1.0))
        if rec.get("info_path") and Path(rec["info_path"]).exists():
            parsed = parse_neurofinder_info(rec["info_path"])
            fps_hz = float(rec.get("fps_hz", parsed["fps_hz"]))
            pixel_um = float(rec.get("pixel_um", parsed["pixel_um"]))

        item: dict[str, Any] = {
            "sample_id": str(rec["sample_id"]),
            "group_id": str(rec["group_id"]),
            "pixel_um": pixel_um,
            "fps_hz": fps_hz,
            "lazy_norm": bool(is_lazy),
            "noise_params": dict((noise_stats_by_movie or {}).get(str(rec["sample_id"]), {})),
        }

        if per_movie_norm and norm_stats is None:
            m_stats = fit_movie_obs_norm(noisy, spec=spec, black_border=black_border)
            item["norm_stats"] = m_stats
            if is_lazy:
                # Keep read-only memmap; normalize cropped slices lazily in __getitem__
                item["raw_noisy"] = noisy
                item["raw_clean"] = clean
                item["noisy"] = noisy
                item["clean"] = clean
            else:
                # Keep an explicit raw reference for Track-B physical-domain
                # noise injection.  `noisy` remains normalized for legacy users;
                # the raw arrays alias the same storage and do not duplicate RAM.
                item["raw_noisy"] = noisy
                item["raw_clean"] = clean
                item["noisy"] = apply_robust_norm(np.asarray(noisy, dtype=np.float32), m_stats, clip_min=-0.2, clip_max=4.0)
                item["clean"] = (
                    item["noisy"]
                    if clean is noisy
                    else apply_robust_norm(np.asarray(clean, dtype=np.float32), m_stats, clip_min=-0.2, clip_max=4.0)
                )
        else:
            item["raw_noisy"] = noisy
            item["raw_clean"] = clean
            if norm_stats is None:
                # Subsample for global stats without loading full memmap
                step_t = max(1, clean.shape[0] // 64)
                raw_for_global.append(np.asarray(clean[::step_t], dtype=np.float32))
        loaded.append(item)

    if per_movie_norm and norm_stats is None:
        summary_stats = dict(loaded[0]["norm_stats"]) if loaded else {"offset": 0.0, "scale": 1.0, "dark_b0": 0.0}
        summary_stats["per_movie_obs_norm"] = 1.0
        return loaded, summary_stats

    stats = fit_robust_norm(raw_for_global) if norm_stats is None else dict(norm_stats)
    for item in loaded:
        item["norm_stats"] = dict(stats)
        rn = item.pop("raw_noisy")
        rc = item.pop("raw_clean")
        item["raw_noisy"] = rn
        item["raw_clean"] = rc
        if item["lazy_norm"]:
            item["noisy"] = rn
            item["clean"] = rc
        else:
            item["noisy"] = apply_robust_norm(np.asarray(rn, dtype=np.float32), stats, clip_min=-0.2, clip_max=4.0)
            item["clean"] = (
                item["noisy"]
                if rc is rn
                else apply_robust_norm(np.asarray(rc, dtype=np.float32), stats, clip_min=-0.2, clip_max=4.0)
            )
    return loaded, stats


def _extract_normalized_clip(
    rec: dict[str, Any],
    sl: tuple[slice, slice, slice],
    *,
    low_photon_reduction: float | None = None,
    noise_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    noisy = rec.get("raw_noisy", rec["noisy"])
    clean = rec.get("raw_clean", rec["clean"])
    n_raw = np.asarray(noisy[sl], dtype=np.float32)
    same = clean is noisy
    c_raw = n_raw.copy() if same else np.asarray(clean[sl], dtype=np.float32)
    if low_photon_reduction is not None:
        # Inject in physical ADU before normalization.  The clean target is
        # never modified; calibrated detector parameters come from the native
        # movie's reference-only noise_stats entry.
        params = rec.get("noise_params", {})
        n_raw, _ = simulate_low_photon_movie(
            n_raw,
            photon_reduction=low_photon_reduction,
            alpha_adu=float(params.get("alpha_adu", 1.0)),
            read_var_adu=float(params.get("read_var_adu", 1.0)),
            dark_pedestal_b0=float(params.get("dark_pedestal_b0", rec.get("norm_stats", {}).get("dark_b0", 0.0))),
            seed=int(noise_seed),
        )
    st = rec.get("norm_stats", {})
    # Physical-domain injection always starts from raw ADU.  This matters for
    # in-memory arrays too: `load_func_records` keeps normalized compatibility
    # views, but Track B must never inject Poisson noise into [0, 1] data.
    if "raw_noisy" in rec or rec.get("lazy_norm", False) or low_photon_reduction is not None:
        n_clip = apply_robust_norm(n_raw, st, clip_min=-0.2, clip_max=4.0)
        c_clip = apply_robust_norm(c_raw, st, clip_min=-0.2, clip_max=4.0)
    else:
        n_clip, c_clip = n_raw, c_raw
    return n_clip, c_clip


def _normalized_pg_overrides(rec: dict[str, Any], *, photon_factor: float = 1.0) -> tuple[float | None, float | None]:
    """Return per-record PG-DC parameters in normalized movie units."""
    params = rec.get("noise_params", {})
    if not params:
        return None, None
    scale = max(float(rec.get("norm_stats", {}).get("scale", 1.0)), 1e-6)
    factor = float(photon_factor)
    alpha = float(params.get("alpha_adu", 1.0)) * factor / scale
    read_var = float(params.get("read_var_adu", 1.0)) * (factor ** 2) / (scale ** 2)
    return alpha, read_var


def _build_tyx_item(
    noisy_clip: np.ndarray,
    clean_clip: np.ndarray,
    pixel_um: float,
    spec: SamplingSpecV2,
    *,
    t0: int,
    sample_id: str,
    temporal_blend_i0: float = 0.0,
    alpha_override: float | None = None,
    read_var_override: float | None = None,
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

    item = {
        "sample_id": sample_id,
        "t0": int(t0),
        "target": torch.from_numpy(clean_clip[None, ...].copy()),
        "y_obs": torch.from_numpy(y_obs[None, ...].copy()),
        "mask": torch.from_numpy(mask[None, ...].astype(np.float32)),
        "i0": torch.from_numpy(i0[None, ...].copy()),
        "dist_map": torch.from_numpy(dist_y[None, ...].copy()),
    }
    if alpha_override is not None:
        item["alpha_override"] = float(alpha_override)
    if read_var_override is not None:
        item["read_var_override"] = float(read_var_override)
    return item


class FuncClipDataset(Dataset):
    """Random ``(T, Y, X)`` clip dataset for functional calcium imaging training."""

    axes: str = "TYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_tyx: tuple[int, int, int] = (64, 128, 128),
        clips_per_epoch: int = 512,
        seed: int = 0,
        augment: bool = True,
        temporal_blend_i0: float = 0.0,
        balance_by_group: bool = False,
        low_photon_reduction: float | None = None,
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
        self.balance_by_group = bool(balance_by_group)
        self.low_photon_reduction = None if low_photon_reduction is None else float(low_photon_reduction)
        if self.low_photon_reduction is not None and self.low_photon_reduction <= 0:
            raise ValueError("low_photon_reduction must be > 0 when provided")
        self._groups = sorted({str(item.get("group_id", item["sample_id"])) for item in items})
        self._items_by_group = {
            group: [item for item in items if str(item.get("group_id", item["sample_id"])) == group]
            for group in self._groups
        }
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.clips_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 131)
        if self.balance_by_group and self._groups:
            group = self._groups[int(rng.integers(0, len(self._groups)))]
            group_items = self._items_by_group[group]
            rec = group_items[int(rng.integers(0, len(group_items)))]
        else:
            rec = self.items[int(rng.integers(0, len(self.items)))]
        t_tot, h_tot, w_tot = rec["noisy"].shape
        ct, cy, cx = self.crop_tyx
        ct_eff, cy_eff, cx_eff = min(ct, t_tot), min(cy, h_tot), min(cx, w_tot)

        t0 = int(rng.integers(0, t_tot - ct_eff + 1))
        border = int(rec.get("norm_stats", {}).get("black_border", 16))
        y_min = min(border, max(0, h_tot - cy_eff))
        x_min = min(border, max(0, w_tot - cx_eff))
        y_max = max(y_min, h_tot - border - cy_eff)
        x_max = max(x_min, w_tot - border - cx_eff)
        y0 = int(rng.integers(y_min, y_max + 1))
        x0 = int(rng.integers(x_min, x_max + 1))

        sl = (slice(t0, t0 + ct_eff), slice(y0, y0 + cy_eff), slice(x0, x0 + cx_eff))
        n_clip, c_clip = _extract_normalized_clip(
            rec, sl, low_photon_reduction=self.low_photon_reduction,
            noise_seed=self.seed + self.epoch * 1_000_003 + int(idx) * 131,
        )

        if self.augment:
            # Spatial flips only (NEVER reverse time: calcium kinetics are asymmetric!)
            if rng.random() < 0.5:
                n_clip = n_clip[:, :, ::-1]
                c_clip = c_clip[:, :, ::-1]
            if rng.random() < 0.5:
                n_clip = n_clip[:, ::-1, :]
                c_clip = c_clip[:, ::-1, :]

        alpha_override, read_var_override = _normalized_pg_overrides(
            rec, photon_factor=self.low_photon_reduction or 1.0
        )
        return _build_tyx_item(
            n_clip.copy(),
            c_clip.copy(),
            rec["pixel_um"],
            self.spec,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
        )


class FuncWindowDataset(Dataset):
    """Deterministic temporal sliding-window TYX validation dataset."""

    axes: str = "TYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_tyx: tuple[int, int, int] = (64, 128, 128),
        t_stride: int = 64,
        temporal_blend_i0: float = 0.0,
        low_photon_reduction: float | None = None,
    ) -> None:
        if spec.axes != "TYX":
            raise ValueError(f"FuncWindowDataset requires TYX SamplingSpecV2, got {spec.axes!r}")
        self.items = items
        self.spec = spec
        self.crop_tyx = tuple(int(c) for c in crop_tyx)
        self.temporal_blend_i0 = float(temporal_blend_i0)
        self.low_photon_reduction = None if low_photon_reduction is None else float(low_photon_reduction)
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
        t_tot, h_tot, w_tot = rec["noisy"].shape
        ct_eff = min(self.crop_tyx[0], t_tot)
        cy_eff = min(self.crop_tyx[1], h_tot)
        cx_eff = min(self.crop_tyx[2], w_tot)

        sl = (slice(t0, t0 + ct_eff), slice(y0, y0 + cy_eff), slice(x0, x0 + cx_eff))
        n_clip, c_clip = _extract_normalized_clip(
            rec, sl, low_photon_reduction=self.low_photon_reduction,
            noise_seed=idx + 1_000_003,
        )
        alpha_override, read_var_override = _normalized_pg_overrides(
            rec, photon_factor=self.low_photon_reduction or 1.0
        )
        return _build_tyx_item(
            n_clip.copy(),
            c_clip.copy(),
            rec["pixel_um"],
            self.spec,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
        )
