"""Unified multi-format scientific I/O for SPUR-MPM v2.

Supports:
- TIFF / multipage TIFF (``.tif``, ``.tiff``) via ``tifffile``
- NIfTI-1 (``.nii``, ``.nii.gz``) via ``nibabel`` if available, OR a self-contained
  zero-dependency pure-Python NIfTI-1 reader/writer (for MiniVess)
- HDF5 / DeepD3 ``.d3set`` (``.h5``, ``.hdf5``, ``.d3set``) via ``h5py``
- NumPy ``.npy`` and Neurofinder ``regions.json`` ROI masks
- Leakage-free robust percentile normalization fitted strictly on training groups
"""

from __future__ import annotations

import gzip
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import tifffile

__all__ = [
    "VolumeData",
    "read_nifti_pure_python",
    "write_nifti_pure_python",
    "read_tiff_volume",
    "inspect_tiff_header",
    "read_deepd3_d3set",
    "inspect_deepd3_d3set",
    "read_neurofinder_rois",
    "read_volume",
    "fit_robust_norm",
    "apply_robust_norm",
]

# NIfTI-1 datatype code -> numpy dtype character (endianness added separately)
_NIFTI_DTYPES: dict[int, str] = {
    2: "u1",    # DT_UINT8
    4: "i2",    # DT_INT16
    8: "i4",    # DT_INT32
    16: "f4",   # DT_FLOAT32
    64: "f8",   # DT_FLOAT64
    256: "i1",  # DT_INT8
    512: "u2",  # DT_UINT16
    768: "u4",  # DT_UINT32
    1024: "i8", # DT_INT64
    1280: "u8", # DT_UINT64
}

_NP_TO_NIFTI_CODE: dict[str, tuple[int, int]] = {
    "uint8": (2, 8),
    "int16": (4, 16),
    "int32": (8, 32),
    "float32": (16, 32),
    "float64": (64, 64),
    "int8": (256, 8),
    "uint16": (512, 16),
    "uint32": (768, 32),
}


@dataclass
class VolumeData:
    """Loaded 3D volume/movie plus physical metadata."""

    array: np.ndarray
    axes: str
    voxel_um: tuple[float, float, float] | None = None
    fps_hz: float | None = None
    meta: dict[str, Any] | None = None


def _open_maybe_gz(path: Path):
    if path.suffix.lower() == ".gz" or path.name.lower().endswith(".nii.gz"):
        return gzip.open(path, "rb")
    return path.open("rb")


def read_nifti_pure_python(
    path: str | Path,
    *,
    header_only: bool = False,
    to_zyx: bool = True,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Read a NIfTI-1 ``.nii`` or ``.nii.gz`` file without requiring ``nibabel``.

    NIfTI stores voxels in Fortran order ``(X, Y, Z, ...)``. When ``to_zyx=True``
    (default for SPUR-MPM v2), 3D arrays are transposed to ``(Z, Y, X)`` and
    ``voxel_um`` is returned in ``(dz, dy, dx)`` order.
    """
    p = Path(path)
    with _open_maybe_gz(p) as fh:
        hdr = fh.read(348)
        if len(hdr) < 348:
            raise ValueError(f"Truncated NIfTI-1 header ({len(hdr)} bytes) in {p}")

        # Determine endianness from sizeof_hdr == 348
        if struct.unpack("<i", hdr[0:4])[0] == 348:
            endian = "<"
        elif struct.unpack(">i", hdr[0:4])[0] == 348:
            endian = ">"
        else:
            raise ValueError(f"Not a valid NIfTI-1 file (sizeof_hdr != 348): {p}")

        dims = struct.unpack(f"{endian}8h", hdr[40:56])
        ndim = int(dims[0])
        if ndim < 1 or ndim > 7:
            raise ValueError(f"Invalid NIfTI ndim={ndim} in {p}")
        shape_xyz = tuple(int(dims[i]) for i in range(1, ndim + 1))

        datatype = int(struct.unpack(f"{endian}h", hdr[70:72])[0])
        if datatype not in _NIFTI_DTYPES:
            raise ValueError(f"Unsupported NIfTI datatype code {datatype} in {p}")
        pixdim = struct.unpack(f"{endian}8f", hdr[76:108])
        vox_offset = int(max(348.0, float(struct.unpack(f"{endian}f", hdr[108:112])[0])))
        scl_slope, scl_inter = struct.unpack(f"{endian}2f", hdr[112:120])

        spacing_xyz = tuple(float(pixdim[i]) for i in range(1, ndim + 1))
        if to_zyx and ndim == 3:
            shape_out = (shape_xyz[2], shape_xyz[1], shape_xyz[0])
            spacing_out = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
        else:
            shape_out = shape_xyz
            spacing_out = spacing_xyz

        meta = {
            "format": "nifti1",
            "shape_xyz": shape_xyz,
            "shape": shape_out,
            "dtype": str(np.dtype(_NIFTI_DTYPES[datatype])),
            "pixdim_xyz": spacing_xyz,
            "voxel_um": spacing_out if len(spacing_out) == 3 else None,
            "scl_slope": float(scl_slope),
            "scl_inter": float(scl_inter),
        }
        if header_only:
            return None, meta

        # Skip any header extension bytes up to vox_offset
        if vox_offset > 348:
            fh.read(vox_offset - 348)
        dt = np.dtype(f"{endian}{_NIFTI_DTYPES[datatype]}")
        n_vox = int(np.prod(shape_xyz))
        raw = fh.read(n_vox * dt.itemsize)
        arr = np.frombuffer(raw, dtype=dt, count=n_vox).reshape(shape_xyz, order="F")
        arr = np.asarray(arr)  # native byte order copy if needed
        if to_zyx and ndim == 3:
            arr = np.transpose(arr, (2, 1, 0)).copy()

        # Apply NIfTI intensity scaling when scl_slope is finite and non-zero
        if np.isfinite(scl_slope) and scl_slope != 0.0 and (scl_slope != 1.0 or scl_inter != 0.0):
            arr = arr.astype(np.float32) * float(scl_slope) + float(scl_inter)

        return arr, meta


def write_nifti_pure_python(
    path: str | Path,
    array_zyx: np.ndarray,
    *,
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Path:
    """Write a 3D ``(Z, Y, X)`` array to a standard NIfTI-1 ``.nii`` or ``.nii.gz`` file."""
    arr = np.asarray(array_zyx)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (Z, Y, X) array, got {arr.shape}")
    dt_name = str(arr.dtype)
    if dt_name not in _NP_TO_NIFTI_CODE:
        arr = arr.astype(np.float32)
        dt_name = "float32"
    code, bitpix = _NP_TO_NIFTI_CODE[dt_name]

    # Convert (Z, Y, X) -> Fortran (X, Y, Z)
    arr_xyz = np.transpose(arr, (2, 1, 0))
    nx, ny, nz = arr_xyz.shape
    dz, dy, dx = (float(v) for v in voxel_um)

    hdr = bytearray(348)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, nx, ny, nz, 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, code)
    struct.pack_into("<h", hdr, 72, bitpix)
    struct.pack_into("<8f", hdr, 76, 1.0, dx, dy, dz, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", hdr, 108, 352.0)  # standard vox_offset
    struct.pack_into("<2f", hdr, 112, 1.0, 0.0)
    hdr[344:348] = b"n+1\x00"
    payload = bytes(hdr) + b"\x00\x00\x00\x00" + arr_xyz.tobytes(order="F")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.name.lower().endswith(".gz"):
        with gzip.open(p, "wb") as fh:
            fh.write(payload)
    else:
        p.write_bytes(payload)
    return p


def inspect_tiff_header(path: str | Path) -> dict[str, Any]:
    """Read TIFF shape, dtype, and ImageJ spacing metadata without loading pixels."""
    p = Path(path)
    with tifffile.TiffFile(p) as tf:
        series = tf.series[0]
        ij = tf.imagej_metadata or {}
        spacing_z = ij.get("spacing")
        fps = ij.get("fps")
        finterval = ij.get("finterval")
        if fps is None and finterval:
            try:
                fps = 1.0 / float(finterval)
            except Exception:
                fps = None
        return {
            "format": "tiff",
            "shape": tuple(int(s) for s in series.shape),
            "dtype": str(series.dtype),
            "axes": str(series.axes),
            "n_pages": len(tf.pages),
            "spacing_z": float(spacing_z) if spacing_z is not None else None,
            "fps": float(fps) if fps is not None else None,
        }


def read_tiff_volume(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    meta = inspect_tiff_header(path)
    arr = tifffile.imread(str(path))
    return np.asarray(arr), meta


def inspect_deepd3_d3set(path: str | Path) -> dict[str, Any]:
    """Inspect a DeepD3 ``.d3set`` / HDF5 file without loading full arrays."""
    p = Path(path)
    datasets: dict[str, dict[str, Any]] = {}
    attrs: dict[str, Any] = {}
    with h5py.File(p, "r") as fh:
        for k, v in fh.attrs.items():
            attrs[str(k)] = v.tolist() if hasattr(v, "tolist") else str(v)

        def _visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                datasets[name] = {
                    "shape": tuple(int(s) for s in obj.shape),
                    "dtype": str(obj.dtype),
                }

        fh.visititems(_visit)
    return {"format": "hdf5_d3set", "datasets": datasets, "attrs": attrs}


def read_deepd3_d3set(path: str | Path) -> dict[str, Any]:
    """Load DeepD3 ``.d3set`` HDF5 stacks, dendrite masks, spine masks, and metadata."""
    p = Path(path)
    out: dict[str, Any] = {"stacks": [], "dendrites": [], "spines": [], "meta": {}}
    with h5py.File(p, "r") as fh:
        out["meta"] = {str(k): (v.tolist() if hasattr(v, "tolist") else v) for k, v in fh.attrs.items()}
        all_keys: list[str] = []
        fh.visititems(lambda name, obj: all_keys.append(name) if isinstance(obj, h5py.Dataset) else None)

        # Support both hierarchical DeepD3 layouts (`data/stacks/...`) and flat arrays
        for key in sorted(all_keys):
            kl = key.lower()
            arr = fh[key][()]
            if any(tok in kl for tok in ("stack", "image", "raw", "x_")):
                out["stacks"].append((key, np.asarray(arr)))
            elif "dendrit" in kl:
                out["dendrites"].append((key, np.asarray(arr)))
            elif "spine" in kl:
                out["spines"].append((key, np.asarray(arr)))
            elif "meta" in kl or "res" in kl:
                out["meta"][key] = arr.tolist() if hasattr(arr, "tolist") else arr
    return out


def read_neurofinder_rois(regions_json: str | Path, shape_hw: tuple[int, int]) -> np.ndarray:
    """Convert Neurofinder ``regions.json`` into boolean mask stack ``(K, H, W)``."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    regions = json.loads(Path(regions_json).read_text(encoding="utf-8"))
    masks = np.zeros((len(regions), h, w), dtype=bool)
    for idx, reg in enumerate(regions):
        coords = reg.get("coordinates", [])
        for pt in coords:
            y, x = int(pt[0]), int(pt[1])
            if 0 <= y < h and 0 <= x < w:
                masks[idx, y, x] = True
    return masks


def read_volume(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a 2D/3D volume or movie from TIFF, NIfTI (.nii/.nii.gz), or NPY."""
    p = Path(path)
    name_l = p.name.lower()
    if name_l.endswith(".nii") or name_l.endswith(".nii.gz"):
        arr, meta = read_nifti_pure_python(p, header_only=False, to_zyx=True)
        assert arr is not None
        return arr, meta
    if name_l.endswith(".tif") or name_l.endswith(".tiff"):
        return read_tiff_volume(p)
    if name_l.endswith(".npy"):
        arr = np.load(p)
        return np.asarray(arr), {"format": "npy", "shape": tuple(arr.shape), "dtype": str(arr.dtype)}
    raise ValueError(f"Unsupported volume format: {p}")


def fit_robust_norm(
    arrays: list[np.ndarray],
    *,
    p_low: float = 1.0,
    p_high: float = 99.8,
    max_samples_per_vol: int = 200_000,
) -> dict[str, float]:
    """Fit linear percentile normalization strictly on training volumes (zero test leakage)."""
    samples = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        if flat.size > max_samples_per_vol:
            step = max(1, flat.size // max_samples_per_vol)
            flat = flat[::step]
        samples.append(flat)
    pooled = np.concatenate(samples)
    lo = float(np.percentile(pooled, p_low))
    hi = float(np.percentile(pooled, p_high))
    scale = max(hi - lo, 1e-6)
    return {"offset": lo, "scale": scale, "p_low": float(p_low), "p_high": float(p_high)}


def apply_robust_norm(
    arr: np.ndarray,
    stats: dict[str, float],
    *,
    clip_min: float = -0.1,
    clip_max: float = 2.0,
) -> np.ndarray:
    """Normalize volume into ``~[0, 1]`` while preserving bright calcium peaks up to ``clip_max``."""
    x = (np.asarray(arr, dtype=np.float32) - float(stats["offset"])) / float(stats["scale"])
    return np.clip(x, float(clip_min), float(clip_max)).astype(np.float32, copy=False)
