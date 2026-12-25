"""Phase-Staggered Interleaved Sparse Scanning (PSIS), Static Grid, and interpolation baselines.

Implements Innovation 1 of SPUR-MPM v2 with strict separation between:
- Structural 3D volumes (``axes="ZYX"``): ``static`` grid vs ``staggered_yz``
  (Z-interleaved line lattice that guarantees grid distance <= 1 for 25% budget
  and eliminates empty Z planes) and ``staggered_z_planes`` (piezo-sparing
  staggered Y across sampled Z planes).
- Functional 2D+T calcium movies (``axes="TYX"``): ``static`` line skipping
  (IRIS-style baseline) vs ``psis`` (bit-reversed frame-staggered Y phases that
  achieve 100% spatial coverage every ``ky`` frames with zero extra pre-scan).

Also provides deterministic anisotropic interpolation (``I0``) and the mandatory
denoising null-hypothesis baseline (``I0 + opt Gaussian``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage as ndi

__all__ = [
    "AxesMode",
    "SamplingPattern",
    "SamplingSpecV2",
    "bit_reversed_phases",
    "generate_mask",
    "apply_mask",
    "distance_to_observed",
    "interpolate_sparse",
    "gaussian_smooth_baseline",
    "fit_gaussian_null_sigma",
]

AxesMode = Literal["ZYX", "TYX"]
SamplingPattern = Literal["static", "psis", "staggered_yz", "staggered_z_planes"]


def bit_reversed_phases(k: int) -> list[int]:
    """Return a bijection of ``0..k-1`` with maximal successive phase separation.

    For powers of two (2, 4, 8, ...), this is the exact bit-reversal sequence
    ``phi(t) = bitrev_k(t mod k)``:
      - k=2 -> [0, 1]
      - k=4 -> [0, 2, 1, 3]
      - k=8 -> [0, 4, 2, 6, 1, 5, 3, 7]
    For general integer ``k >= 1``, uses the Van der Corput radix-2 order
    filtered to ``[0, k)``, preserving bijection and maximal spacing.
    """
    k = int(k)
    if k < 1:
        raise ValueError(f"Stride k must be >= 1, got {k}")
    if k == 1:
        return [0]
    bits = (k - 1).bit_length()
    m = 1 << bits
    seq = [int(f"{i:0{bits}b}"[::-1], 2) for i in range(m)]
    return [v for v in seq if v < k]


@dataclass(frozen=True)
class SamplingSpecV2:
    """Explicit sparse-scanning specification with strict ZYX vs TYX semantics.

    R5/Q0 extensions (all optional with backward-compatible defaults):
    - ``phase_order``: explicit permutation of ``0..ky-1`` cycled frame by frame
      (first element is the starting phase, e.g. PSIS ``(0, 2, 1, 3)``).  When
      ``None`` the legacy rule applies: ``psis`` uses bit-reversed phases and
      all other patterns ignore ``phase_order``.
    - ``cycle_start``: global frame index at which the ``phase_order`` cycle
      starts, so a cropped clip can keep the exact global phase alignment.
    - ``axis1_offset``: global starting row along Y (``y0`` of a crop) so
      cropped masks equal the full-movie mask slice ``mask[:, y0:y0+h]``.
    """

    axes: AxesMode
    pattern: SamplingPattern
    ky: int = 4
    kz: int = 1
    phase_y: int = 0
    phase_z: int = 0
    phase_order: tuple[int, ...] | None = None
    cycle_start: int = 0
    axis1_offset: int = 0

    def __post_init__(self) -> None:
        if self.axes not in ("ZYX", "TYX"):
            raise ValueError(f"axes must be 'ZYX' or 'TYX', got {self.axes!r}")
        if self.ky < 1 or self.kz < 1:
            raise ValueError(f"ky and kz must be >= 1, got ky={self.ky}, kz={self.kz}")
        if self.phase_order is not None:
            po = tuple(int(v) for v in self.phase_order)
            if sorted(po) != list(range(int(self.ky))):
                raise ValueError(
                    f"phase_order must be a permutation of 0..{int(self.ky) - 1}, got {po!r}"
                )
            object.__setattr__(self, "phase_order", po)
        object.__setattr__(self, "cycle_start", int(self.cycle_start))
        object.__setattr__(self, "axis1_offset", int(self.axis1_offset))
        if self.axes == "TYX":
            if self.kz != 1:
                raise ValueError(
                    f"TYX functional mode forbids temporal subsampling (kz must be 1, got {self.kz})"
                )
            if self.pattern not in ("static", "psis"):
                raise ValueError(
                    f"TYX mode supports pattern in {{'static', 'psis'}}, got {self.pattern!r}"
                )
        else:
            if self.pattern not in ("static", "staggered_yz", "staggered_z_planes"):
                raise ValueError(
                    f"ZYX mode supports pattern in {{'static', 'staggered_yz', 'staggered_z_planes'}}, "
                    f"got {self.pattern!r}"
                )

    @property
    def nominal_fraction(self) -> float:
        return 1.0 / float(self.ky * self.kz)

    @property
    def tag(self) -> str:
        if self.axes == "TYX":
            base = f"tyx_{self.pattern}_ky{self.ky}"
        else:
            base = f"zyx_{self.pattern}_ky{self.ky}_kz{self.kz}"
        if self.phase_order is not None:
            po = "".join(str(v) for v in self.phase_order)
            base += f"_po{po}"
        if self.phase_y:
            base += f"_py{self.phase_y}"
        if self.cycle_start:
            base += f"_cs{self.cycle_start}"
        if self.axis1_offset:
            base += f"_y0{self.axis1_offset}"
        return base

    @classmethod
    def from_dict(cls, cfg: dict) -> "SamplingSpecV2":
        po = cfg.get("phase_order")
        return cls(
            axes=str(cfg["axes"]).upper(),  # type: ignore[arg-type]
            pattern=str(cfg["pattern"]).lower(),  # type: ignore[arg-type]
            ky=int(cfg.get("ky", 4)),
            kz=int(cfg.get("kz", 1)),
            phase_y=int(cfg.get("phase_y", 0)),
            phase_z=int(cfg.get("phase_z", 0)),
            phase_order=tuple(int(v) for v in po) if po is not None else None,
            cycle_start=int(cfg.get("cycle_start", 0)),
            axis1_offset=int(cfg.get("axis1_offset", 0)),
        )


def generate_mask(
    shape: tuple[int, int, int],
    spec: SamplingSpecV2,
    *,
    axis0_offset: int = 0,
    axis1_offset: int | None = None,
) -> np.ndarray:
    """Generate a boolean observation mask of shape ``(D, H, W)`` (Z/T, Y, X).

    Parameters
    ----------
    shape:
        ``(Z, Y, X)`` for structural mode or ``(T, Y, X)`` for functional mode.
    spec:
        :class:`SamplingSpecV2` declaring axes semantics, pattern, and strides.
    axis0_offset:
        Global starting index along axis 0 (Z or T) so cropped windows/clips
        preserve exact global phase alignment with the full stack/movie.
    axis1_offset:
        Optional global starting row along Y (crop origin ``y0``).  Defaults to
        ``spec.axis1_offset``.  Cropping the full mask as
        ``generate_mask(full_shape, spec, axis0_offset=0)[t0:t0+d, y0:y0+h]``
        is point-wise identical to
        ``generate_mask((d, h, w), spec, axis0_offset=t0, axis1_offset=y0)``.
    """
    if len(shape) != 3:
        raise ValueError(f"Expected 3D shape (Z/T, Y, X), got {shape}")
    d, h, w = (int(s) for s in shape)
    mask_dy = np.zeros((d, h), dtype=bool)
    y_off = int(spec.axis1_offset if axis1_offset is None else axis1_offset)
    y_idx = np.arange(h) + y_off

    if spec.axes == "TYX":
        if spec.pattern == "static":
            target_y = (y_idx % spec.ky) == (spec.phase_y % spec.ky)
            mask_dy[:, target_y] = True
        elif spec.pattern == "psis":
            phases = (
                list(spec.phase_order)
                if spec.phase_order is not None
                else bit_reversed_phases(spec.ky)
            )
            cs = int(spec.cycle_start)
            for t in range(d):
                phi = (spec.phase_y + phases[(cs + axis0_offset + t) % spec.ky]) % spec.ky
                mask_dy[t, (y_idx % spec.ky) == phi] = True
    else:  # ZYX
        if spec.pattern == "static":
            z_global = np.arange(d) + int(axis0_offset)
            z_sel = (z_global % spec.kz) == (spec.phase_z % spec.kz)
            y_sel = (y_idx % spec.ky) == (spec.phase_y % spec.ky)
            mask_dy[np.ix_(z_sel, y_sel)] = True
        elif spec.pattern == "staggered_yz":
            # Same total line budget 1/(ky * kz), distributed across EVERY Z plane
            # via bit-reversed phase staggering -> zero empty Z planes and grid dist <= 1
            # for ky=2, kz=2 (k_eff=4).
            k_eff = spec.ky * spec.kz
            phases = bit_reversed_phases(k_eff)
            for z in range(d):
                z_g = axis0_offset + z
                phi = (spec.phase_y + phases[z_g % k_eff]) % k_eff
                mask_dy[z, (y_idx % k_eff) == phi] = True
        elif spec.pattern == "staggered_z_planes":
            # Piezo-sparing mode: visits only z % kz == phase_z, staggering Y phase
            # across consecutive sampled Z planes so no Y row is permanently blind.
            phases = bit_reversed_phases(spec.ky)
            for z in range(d):
                z_g = axis0_offset + z
                if (z_g % spec.kz) == (spec.phase_z % spec.kz):
                    plane_ord = (z_g - (spec.phase_z % spec.kz)) // spec.kz
                    phi = (spec.phase_y + phases[plane_ord % spec.ky]) % spec.ky
                    mask_dy[z, (y_idx % spec.ky) == phi] = True

    return np.broadcast_to(mask_dy[:, :, None], (d, h, w)).copy()


def apply_mask(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero out unobserved voxels while preserving float32 dtype."""
    vol = np.asarray(volume, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if vol.shape != m.shape:
        raise ValueError(f"volume shape {vol.shape} != mask shape {m.shape}")
    return np.where(m, vol, np.float32(0.0))


def distance_to_observed(
    mask: np.ndarray,
    *,
    axes: AxesMode,
    sampling_dy_dz: tuple[float, float] = (1.0, 1.0),
    normalize_by: float | None = None,
    normalize_by_stride: bool = True,
    fixed_scale_um: float | None = None,
) -> np.ndarray:
    """Compute distance to nearest observed line in ``(Z/T, Y)`` broadcast to ``(D, H, W)``.

    For ``TYX``, distance is strictly **spatial (along Y within each frame)**
    so temporal distance is never conflated with spatial distance.
    For ``ZYX``, computes 2D Euclidean distance in ``(Z, Y)`` weighted by
    ``sampling_dy_dz = (dz, dy)`` so anisotropic voxel spacing is honoured.

    R5/Q0 multi-``ky`` support (backward compatible default):
    - ``normalize_by_stride=True`` (default): legacy behaviour, divide the
      physical distance by ``normalize_by`` when positive (e.g. ``ky*dy`` so
      the map ranges over ~[0, 1] hole widths).
    - ``normalize_by_stride=False``: emit **true physical distance** in µm
      (when ``sampling_dy_dz`` is in µm).  If ``fixed_scale_um`` is also
      given (> 0), divide by that single constant scale (e.g. 10.0 µm) so
      ``ky=2/4/8`` share one constant reference scale and the network can
      directly perceive the absolute hole width across geometries.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {m.shape}")
    d, h, w = m.shape
    m2d = m[:, :, 0]

    if axes == "TYX":
        dist_2d = np.empty((d, h), dtype=np.float32)
        dy = float(sampling_dy_dz[1])
        for t in range(d):
            row = m2d[t]
            if row.any():
                dist_2d[t] = ndi.distance_transform_edt(~row, sampling=(dy,)).astype(np.float32)
            else:
                dist_2d[t] = float(h) * dy
    else:
        dz, dy = float(sampling_dy_dz[0]), float(sampling_dy_dz[1])
        if m2d.any():
            dist_2d = ndi.distance_transform_edt(~m2d, sampling=(dz, dy)).astype(np.float32)
        else:
            dist_2d = np.full((d, h), float(np.hypot(d * dz, h * dy)), dtype=np.float32)

    if normalize_by_stride:
        if normalize_by is not None and normalize_by > 0:
            dist_2d = dist_2d / float(normalize_by)
    else:
        # Physical distance mode (µm or caller's unit): optional fixed constant scale
        if fixed_scale_um is not None and float(fixed_scale_um) > 0:
            dist_2d = dist_2d / float(fixed_scale_um)

    return np.broadcast_to(dist_2d[:, :, None], (d, h, w)).copy()


def _interp_1d_axis(values: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """Linear interpolation along a single axis where ``mask`` is True."""
    vals = np.moveaxis(values, axis, 0)
    msk = np.moveaxis(mask, axis, 0)
    n = vals.shape[0]
    coords = np.arange(n, dtype=np.float32)

    # Exploit row-uniform masks (common in line scanning) for speed
    if vals.ndim == 3 and np.all(msk == msk[:, :, :1]):
        out = vals.copy()
        # axis=1 moved to 0 -> shape (H, D, W); msk[:,:,0] has shape (H, D)
        for j in range(vals.shape[1]):
            obs_idx = np.flatnonzero(msk[:, j, 0])
            if obs_idx.size == 0 or obs_idx.size == n:
                continue
            obs_f = obs_idx.astype(np.float32)
            # Vectorized piecewise linear interpolation over W columns
            right = np.searchsorted(obs_idx, np.arange(n), side="left")
            right_c = np.clip(right, 0, obs_idx.size - 1)
            left_c = np.clip(right - 1, 0, obs_idx.size - 1)
            x0 = obs_f[left_c]
            x1 = obs_f[right_c]
            denom = np.where(x1 > x0, x1 - x0, 1.0)
            w1 = np.where(x1 > x0, (coords - x0) / denom, 0.0)[:, None]
            y0 = vals[obs_idx[left_c], j, :]
            y1 = vals[obs_idx[right_c], j, :]
            out[:, j, :] = (1.0 - w1) * y0 + w1 * y1
        return np.moveaxis(out, 0, axis)

    # General fallback for arbitrary masks
    flat_v = vals.reshape(n, -1)
    flat_m = msk.reshape(n, -1)
    out_flat = flat_v.copy()
    for col in range(flat_v.shape[1]):
        obs_idx = np.flatnonzero(flat_m[:, col])
        if 0 < obs_idx.size < n:
            out_flat[:, col] = np.interp(coords, obs_idx.astype(np.float32), flat_v[obs_idx, col])
    return np.moveaxis(out_flat.reshape(vals.shape), 0, axis)


def interpolate_sparse(
    y_obs: np.ndarray,
    mask: np.ndarray,
    *,
    axes: AxesMode,
    temporal_blend: float = 0.0,
) -> np.ndarray:
    """Anisotropic deterministic interpolation baseline ``I0``.

    - ``ZYX``: first interpolates along Y within every Z plane that has observed
      rows, then interpolates any completely empty Z planes along Z.
    - ``TYX``: interpolates along Y within each frame. If ``temporal_blend > 0``,
      blends missing rows with linear temporal interpolation across frames
      (for PSIS where neighboring frames observe the missing Y row!).
    """
    y = np.asarray(y_obs, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if y.shape != m.shape or y.ndim != 3:
        raise ValueError(f"Expected matching 3D arrays, got {y.shape} and {m.shape}")

    if not m.any():
        return np.zeros_like(y, dtype=np.float32)

    # Step 1: in-plane Y interpolation
    y_interp = _interp_1d_axis(y, m, axis=1)
    plane_has_obs = m.any(axis=(1, 2))

    if axes == "ZYX":
        if not plane_has_obs.all():
            plane_mask = np.broadcast_to(plane_has_obs[:, None, None], y.shape)
            y_interp = _interp_1d_axis(y_interp, plane_mask, axis=0)
        return y_interp.astype(np.float32, copy=False)

    # TYX mode
    if not plane_has_obs.all():
        plane_mask = np.broadcast_to(plane_has_obs[:, None, None], y.shape)
        y_interp = _interp_1d_axis(y_interp, plane_mask, axis=0)

    if temporal_blend > 0.0:
        alpha = float(np.clip(temporal_blend, 0.0, 1.0))
        t_interp = _interp_1d_axis(y, m, axis=0)
        # Only blend where row was ever observed along T; otherwise keep spatial interp
        row_ever_obs = np.broadcast_to(m.any(axis=0, keepdims=True), y.shape)
        blended = np.where(row_ever_obs, (1.0 - alpha) * y_interp + alpha * t_interp, y_interp)
        y_interp = np.where(m, y, blended)

    return y_interp.astype(np.float32, copy=False)


def gaussian_smooth_baseline(
    i0: np.ndarray,
    sigma: tuple[float, float, float],
) -> np.ndarray:
    """Zero-parameter Gaussian smoothing applied to ``I0`` (denoising null baseline)."""
    arr = np.asarray(i0, dtype=np.float32)
    sig = tuple(max(0.0, float(s)) for s in sigma)
    if all(s == 0.0 for s in sig):
        return arr.copy()
    return ndi.gaussian_filter(arr, sigma=sig, mode="reflect").astype(np.float32)


def fit_gaussian_null_sigma(
    i0_list: list[np.ndarray],
    ref_list: list[np.ndarray],
    *,
    mask_list: list[np.ndarray] | None = None,
    sigma_xy_grid: tuple[float, ...] = (0.0, 0.4, 0.7, 1.0, 1.4, 1.8, 2.4),
    sigma_z_grid: tuple[float, ...] = (0.0, 0.3, 0.6, 1.0),
    missing_only: bool = True,
) -> dict:
    """Grid-search optimal Gaussian blur ``(sigma_z, sigma_xy, sigma_xy)`` on validation stacks.

    This implements the mandatory ``I0 + opt Gaussian`` null-hypothesis baseline
    from ``PROJECT_PLAN_V2.md`` §4 to prove that learned models surpass pure
    denoising on sparse multi-photon volumes.
    """
    if len(i0_list) != len(ref_list) or not i0_list:
        raise ValueError("i0_list and ref_list must be non-empty and of equal length")

    grid = [(float(sz), float(sxy), float(sxy)) for sz in sigma_z_grid for sxy in sigma_xy_grid]
    refs_f32 = [np.asarray(r, dtype=np.float32) for r in ref_list]
    miss_masks = [~np.asarray(m, dtype=bool) for m in mask_list] if (missing_only and mask_list is not None) else None

    def _eval_sig(sig: tuple[float, float, float]) -> tuple[float, tuple[float, float, float]]:
        sq_err = 0.0
        count = 0
        for idx, (i0, ref) in enumerate(zip(i0_list, refs_f32)):
            sm = gaussian_smooth_baseline(i0, sig)
            diff2 = (sm - ref) ** 2
            if miss_masks is not None and miss_masks[idx].any():
                sq_err += float(diff2[miss_masks[idx]].sum())
                count += int(miss_masks[idx].sum())
                continue
            sq_err += float(diff2.sum())
            count += diff2.size
        return sq_err / max(1, count), sig

    if len(grid) > 4 and i0_list[0].size >= 100_000:
        with ThreadPoolExecutor(max_workers=min(14, len(grid))) as ex:
            results = list(ex.map(_eval_sig, grid))
    else:
        results = [_eval_sig(sig) for sig in grid]

    best_mse, best_sigma = min(results, key=lambda t: t[0])

    return {
        "sigma": best_sigma,
        "val_mse": best_mse,
        "val_psnr": float(-10.0 * np.log10(max(best_mse, 1e-12))),
    }
