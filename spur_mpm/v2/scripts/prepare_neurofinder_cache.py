"""Build the persistent Neurofinder uint16 cache and blind ROI manifest.

The source TIFF packages are read-only.  Each movie is streamed frame by frame
into ``cache_v2/neurofinder_npy`` on the configured NVMe target; no full movie
is materialized in RAM.  ROI curation uses only source pixels and expert ROI
geometry/traces, never a model prediction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.io import read_neurofinder_rois
from spur_mpm.v2.isolation import assert_v2_writable_path, check_disk_headroom, v2_paths
from spur_mpm.v2.physics.pg_dc import estimate_poisson_gaussian_params


def _image_paths(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})


def _stream_movie(image_paths: list[Path], out_path: Path) -> tuple[tuple[int, ...], str]:
    if not image_paths:
        raise FileNotFoundError(f"No TIFF frames found in {image_paths!r}")
    first = np.asarray(tifffile.imread(image_paths[0]))
    if first.ndim != 2:
        raise ValueError(f"Expected 2D TIFF frames, got {image_paths[0]} shape={first.shape}")
    shape = (len(image_paths), *first.shape)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint16, shape=shape)
    for i, path in enumerate(image_paths):
        frame = np.asarray(tifffile.imread(path))
        if frame.shape != first.shape:
            raise ValueError(f"Frame shape mismatch in {path}: {frame.shape} != {first.shape}")
        if frame.dtype != np.uint16:
            frame = np.clip(frame, 0, np.iinfo(np.uint16).max).astype(np.uint16, copy=False)
        out[i] = frame
    out.flush()
    del out
    return shape, str(np.dtype(np.uint16))


def _trace_stats(movie: np.ndarray, masks: np.ndarray, pixel_um: float) -> tuple[list[dict[str, Any]], list[list[int]]]:
    # A fixed temporal stride keeps curation deterministic and bounded while
    # retaining enough samples to estimate event/traces for all 11 packages.
    stride = max(1, movie.shape[0] // 512)
    sampled = np.asarray(movie[::stride], dtype=np.float32)
    traces = np.stack([sampled[:, m].mean(axis=1) if m.any() else np.zeros(sampled.shape[0]) for m in masks], axis=0)
    diff = np.diff(traces, axis=1)
    rows: list[dict[str, Any]] = []
    centroids: list[tuple[float, float]] = []
    areas: list[int] = []
    for i, (mask, trace) in enumerate(zip(masks, traces)):
        yy, xx = np.nonzero(mask)
        cy = float(yy.mean()) if yy.size else -1.0
        cx = float(xx.mean()) if xx.size else -1.0
        centroids.append((cy, cx))
        areas.append(int(mask.sum()))
        baseline = float(np.percentile(trace, 20.0)) if trace.size else 0.0
        dff = (trace - baseline) / max(abs(baseline), 1.0)
        mad_diff = float(np.median(np.abs(diff[i] - np.median(diff[i])))) if diff.shape[1] else 0.0
        denom = max(mad_diff / (0.6745 * np.sqrt(2.0)), 1e-6)
        cnr_temp = float((np.percentile(trace, 99.5) - np.percentile(trace, 20.0)) / denom)
        peaks = int(np.sum(dff > max(0.05, np.percentile(dff, 90.0))))
        rows.append({"roi_index": i, "area_px": areas[-1], "centroid_yx": [cy, cx], "cnr_temp_ref": cnr_temp, "n_active_samples": peaks})

    nearest_um: list[float] = []
    for i, (cy, cx) in enumerate(centroids):
        ds = [float(np.hypot(cy - oy, cx - ox) * pixel_um) for j, (oy, ox) in enumerate(centroids) if j != i and oy >= 0]
        nearest_um.append(min(ds) if ds else float("inf"))
    for row, nearest in zip(rows, nearest_um):
        row["nearest_roi_um"] = nearest

    candidates = [r for r in rows if 40 <= r["area_px"] <= 250 and r["nearest_roi_um"] > 18.0 and r["n_active_samples"] >= 3 and r["cnr_temp_ref"] >= 6.0]
    candidates.sort(key=lambda r: (-r["cnr_temp_ref"], r["roi_index"]))
    top5 = [int(r["roi_index"]) for r in candidates[:5]]

    pairs: list[list[int]] = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            dist = float(np.hypot(centroids[i][0] - centroids[j][0], centroids[i][1] - centroids[j][1]) * pixel_um)
            if not 10.0 <= dist <= 22.0:
                continue
            a, b = traces[i], traces[j]
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-8 and np.std(b) > 1e-8 else 1.0
            if abs(corr) < 0.25:
                pairs.append([i, j])
    pairs = pairs[:2]
    return rows, [top5, *pairs]


def build_cache(data_root: Path, cache_root: Path) -> dict[str, Any]:
    slot = data_root / "08_func_neurofinder"
    out_dir = assert_v2_writable_path(cache_root / "neurofinder_npy")
    out_dir.mkdir(parents=True, exist_ok=True)
    disk = check_disk_headroom(out_dir, min_free_gb=20.0, strict=False)
    if disk.free_gb < 20.0:
        raise RuntimeError(f"Need at least 20 GiB free for Neurofinder cache, found {disk.free_gb:.1f} GiB")

    noise_stats: dict[str, Any] = {}
    curated: dict[str, Any] = {"schema": "spur_mpm_v2_curated_cnr_rois_v1", "selection": "reference_only_deterministic", "datasets": {}}
    for ds_dir in sorted(p for p in slot.glob("neurofinder.*") if p.is_dir()):
        images = _image_paths(ds_dir / "images")
        out_path = out_dir / f"{ds_dir.name}.npy"
        if out_path.exists():
            arr = np.load(out_path, mmap_mode="r")
            shape, dtype = tuple(arr.shape), str(arr.dtype)
        else:
            shape, dtype = _stream_movie(images, out_path)
        info = json.loads((ds_dir / "info.json").read_text(encoding="utf-8"))
        pixel_um = 1.0 / float(info.get("pixels-per-micron", 1.0))
        movie = np.load(out_path, mmap_mode="r")
        # Native noise estimate: robust temporal difference on a deterministic
        # 512-frame sample, with no prediction-dependent quantities.
        sample = np.asarray(movie[::max(1, movie.shape[0] // 512)], dtype=np.float32)
        td = np.diff(sample, axis=0) / np.sqrt(2.0)
        est = estimate_poisson_gaussian_params(sample, axes="TYX", n_bins=16, min_bin_count=32)
        dark_b0 = float(np.percentile(sample, 0.1))
        noise_stats[ds_dir.name] = {
            "shape": list(shape), "dtype": dtype, "fps_hz": float(info.get("rate-hz", 7.5)), "pixel_um": pixel_um,
            "p01": float(np.percentile(sample, 0.1)), "p50": float(np.percentile(sample, 50.0)),
            "p998": float(np.percentile(sample, 99.8)), "temporal_diff_mad": float(np.median(np.abs(td - np.median(td)))),
            "temporal_diff_std_sample": float(np.std(td)), "sample_stride": max(1, movie.shape[0] // 512),
            "dark_pedestal_b0": dark_b0, "alpha_adu": float(est.alpha), "read_var_adu": float(est.read_var), "noise_fit_r2": est.r2,
        }
        masks = read_neurofinder_rois(ds_dir / "regions" / "regions.json", tuple(shape[1:]))
        rows, selection = _trace_stats(movie, masks, pixel_um)
        curated["datasets"][ds_dir.name] = {"top5_isolated_active_roi_indices": selection[0], "low_corr_neighbor_pairs": selection[1:], "roi_reference_stats": rows, "selection_thresholds": {"active_cnr_temp": 6.0, "nearest_um": 18.0, "area_px": [40, 250], "pair_distance_um": [10, 22], "pair_abs_corr": 0.25}}
        print(f"cached {ds_dir.name}: {shape} {dtype}")

    save_json(cache_root / "noise_stats.json", noise_stats)
    save_json(cache_root / "curated_cnr_rois.json", curated)
    return {"datasets": len(noise_stats), "cache_dir": str(out_dir), "noise_stats": str(cache_root / "noise_stats.json"), "curated_rois": str(cache_root / "curated_cnr_rois.json")}


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=paths["data"])
    parser.add_argument("--cache-root", type=Path, default=paths["cache"])
    args = parser.parse_args(argv)
    result = build_cache(args.data_root, args.cache_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
