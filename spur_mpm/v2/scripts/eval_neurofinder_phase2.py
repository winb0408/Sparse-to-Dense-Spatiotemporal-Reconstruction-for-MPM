"""Evaluate Issue #6 Neurofinder Wave 1 on Protocol S1.

The evaluator reports waveform/ΔF/F fidelity, peak attenuation, delay, event
F1, near-neighbor correlation shift, three CNR families, and ROI confidence
coverage.  CNR ROI subsets are loaded from the reference-only cache manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.func_dataset import load_func_records, simulate_low_photon_movie
from spur_mpm.v2.data.io import apply_robust_norm, read_neurofinder_rois
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.cnr import (
    compute_neurofinder_cnr,
    precompute_neurofinder_cnr_geometry,
    reference_peak_frames,
)
from spur_mpm.v2.metrics.functional import (
    compute_dff,
    evaluate_functional_movie,
    extract_roi_traces,
)
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.calibration import fit_split_conformal, risk_coverage_curve

ALL_ARMS: tuple[str, ...] = (
    "I0_static",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "SPARC_oracle_anchor",
    "iris_static_ky4",
    "unet3d_l1_static_ky4",
    "unet3d_l1_psis_ky4",
    "ad_recon_func_static_ky4",
    "ad_recon_func_psis_ky4",
    "no_funcloss",
    "no_anat_gate",
    "no_anchor",
    "hard_dc",
    "no_dc",
    "lp6x_unet3d_l1_psis",
    "lp6x_ad_recon_pg_dc",
    "lp6x_ad_recon_hard_dc",
    "lp6x_ad_recon_no_dc",
)

ANALYTIC_ARMS: frozenset[str] = frozenset({
    "I0_static",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "SPARC_oracle_anchor",
})

TRACK_A_ARMS: frozenset[str] = frozenset({
    "iris_static_ky4",
    "unet3d_l1_static_ky4",
    "unet3d_l1_psis_ky4",
    "ad_recon_func_static_ky4",
    "no_funcloss",
    "no_anat_gate",
    "no_anchor",
    "hard_dc",
    "no_dc",
})


def _load_model(path: Path) -> torch.nn.Module:
    # Keep all checkpoint weights on host RAM; only one model is resident on
    # the selected GPU during a tiled inference pass.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_v2_model(ck["config"]).to("cpu").float().eval()
    model.load_state_dict(ck["model"])
    model._spur_sampling_cfg = dict(ck["config"].get("sampling", {}))  # type: ignore[attr-defined]
    return model


def _model_spec(model: torch.nn.Module) -> SamplingSpecV2:
    cfg = getattr(model, "_spur_sampling_cfg", {})
    return SamplingSpecV2(
        axes=str(cfg.get("axes", "TYX")),
        pattern=str(cfg.get("pattern", "psis")),
        ky=int(cfg.get("ky", 4)),
        kz=int(cfg.get("kz", 1)),
        phase_y=int(cfg.get("phase_y", 0)),
    )


def _prepare_sparse_inputs(
    movie: np.ndarray,
    spec: SamplingSpecV2,
    pixel_um: float,
) -> dict[str, np.ndarray]:
    vol = np.asarray(movie, dtype=np.float32)
    mask = generate_mask(vol.shape, spec, axis0_offset=0)
    y_obs = apply_mask(vol, mask)
    i0 = interpolate_sparse(y_obs, mask, axes=spec.axes)
    dist = distance_to_observed(
        mask,
        axes="TYX",
        sampling_dy_dz=(1.0, float(pixel_um)),
        normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3),
    )
    return {"mask": mask, "y_obs": y_obs, "i0": i0, "dist": dist}


def _infer_models(
    models: list[torch.nn.Module],
    movie: np.ndarray,
    device: torch.device,
    *,
    window_d: int = 64,
    overlap_d: int = 16,
    tile_xy: int | None = 192,
    overlap_xy: int = 32,
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    alpha_override: float | None = None,
    read_var_override: float | None = None,
    precomputed_inputs: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    outputs = []
    for model in models:
        spec = _model_spec(model)
        model.to(device)
        try:
            outputs.append(
                infer_tiled_axis0(
                    model,
                    movie,
                    spec,
                    device,
                    window_d=window_d,
                    overlap_d=overlap_d,
                    tile_xy=tile_xy,
                    overlap_xy=overlap_xy,
                    voxel_um=voxel_um,
                    amp=True,
                    alpha_override=alpha_override,
                    read_var_override=read_var_override,
                    precomputed_inputs=precomputed_inputs,
                )
            )
        finally:
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len(outputs) == 1:
        return {
            "mu": outputs[0]["mu"].astype(np.float32, copy=False),
            "var": np.maximum(outputs[0]["var"], 1e-8).astype(np.float32, copy=False),
            "i0": outputs[0]["i0"],
            "mask": outputs[0]["mask"],
        }
    mus = np.stack([o["mu"] for o in outputs], axis=0)
    vars_ = np.stack([o["var"] for o in outputs], axis=0)
    mu = np.mean(mus, axis=0)
    var = np.mean(vars_ + mus * mus, axis=0) - mu * mu
    return {
        "mu": mu.astype(np.float32),
        "var": np.maximum(var, 1e-8).astype(np.float32),
        "i0": outputs[0]["i0"],
        "mask": outputs[0]["mask"],
    }


def _raw_norm_movie(
    rec: dict[str, Any],
    noise_stats: dict[str, dict[str, float]],
    *,
    max_frames: int = 0,
    frame_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    items, _ = load_func_records(
        [rec],
        spec=SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1),
        per_movie_norm=True,
        black_border=16,
        noise_stats_by_movie={str(rec["sample_id"]): noise_stats.get(str(rec["sample_id"]), {})},
    )
    item = items[0]
    stats = dict(item["norm_stats"])
    raw_src = item.get("raw_noisy", item["noisy"])
    sl = slice(frame_start, frame_start + max_frames) if max_frames > 0 else slice(frame_start, None)
    raw = np.asarray(raw_src[sl], dtype=np.float32)
    normalized = apply_robust_norm(raw, stats, clip_min=-0.2, clip_max=4.0)
    return raw, normalized, stats, dict(item.get("noise_params", {}))


def _norm_movie(rec: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    _, normalized, stats, _ = _raw_norm_movie(rec, {})
    return normalized, stats


def _pg_overrides(params: dict[str, float], stats: dict[str, float], factor: float) -> tuple[float | None, float | None]:
    if not params:
        return None, None
    scale = max(float(stats.get("scale", 1.0)), 1e-6)
    f = float(factor)
    return (
        float(params.get("alpha_adu", 1.0)) * f / scale,
        float(params.get("read_var_adu", 1.0)) * (f ** 2) / (scale ** 2),
    )


def _fit_roi_calibration(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray):
    pred_tr = extract_roi_traces(pred, masks)
    ref_tr = extract_roi_traces(ref, masks)
    dff_pred, f0_pred = compute_dff(pred_tr)
    dff_ref, _ = compute_dff(ref_tr)
    sigma = np.sqrt(np.maximum(extract_roi_traces(var, masks), 1e-8)) / np.maximum(np.abs(f0_pred[:, None]), 1e-6)
    residual = np.abs(dff_pred - dff_ref) / np.maximum(sigma, 1e-6)
    return fit_split_conformal(np.zeros_like(residual), np.ones_like(residual), residual, alpha=0.10, fit_tau=False)


def _fit_gauss_sigma(movie: np.ndarray, pattern: str) -> float:
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=4, kz=1)
    mask = generate_mask(movie.shape, spec)
    i0 = interpolate_sparse(apply_mask(movie, mask), mask, axes="TYX")
    best_sigma, best_mse = 0.8, float("inf")
    for sigma in (0.3, 0.5, 0.8, 1.0, 1.4):
        candidate = gaussian_smooth_baseline(i0, (sigma, sigma, sigma))
        mse = float(np.mean((candidate - movie) ** 2))
        if mse < best_mse:
            best_sigma, best_mse = sigma, mse
    return best_sigma


def _roi_coverage_and_risk(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray, calib):
    pred_tr = extract_roi_traces(pred, masks)
    ref_tr = extract_roi_traces(ref, masks)
    dff_pred, f0_pred = compute_dff(pred_tr)
    dff_ref, _ = compute_dff(ref_tr)
    sigma = np.sqrt(np.maximum(extract_roi_traces(var, masks), 1e-8)) / np.maximum(np.abs(f0_pred[:, None]), 1e-6)
    half = float(calib.q_conformal) * sigma
    err = np.abs(dff_ref - dff_pred)
    return float(np.mean(err <= half)), risk_coverage_curve(err, half)


def _resolve_arm_checkpoints(runs_dir: Path, arm: str, *, completed_only: bool = True) -> list[Path]:
    seeds = (0, 1, 2) if arm == "ad_recon_func_psis_ky4" else (0,)
    found: list[Path] = []
    for s in seeds:
        rdir = runs_dir / f"{arm}__s{s}"
        ckpt = rdir / "best.pt"
        if not ckpt.exists():
            continue
        if completed_only and not (rdir / "summary.json").exists():
            continue
        found.append(ckpt)
    if arm == "ad_recon_func_psis_ky4" and completed_only and len(found) == 0:
        return []
    return found


def evaluate_one(
    model: torch.nn.Module | None,
    movie: np.ndarray,
    ref: np.ndarray,
    masks: np.ndarray,
    spec: SamplingSpecV2,
    device: torch.device,
    fps: float,
    pixel_um: float,
    curated: list[int],
) -> dict[str, Any]:
    if model is None:
        pred = {"mu": movie, "var": np.full(movie.shape, 1e-6, dtype=np.float32), "i0": movie, "mask": np.ones(movie.shape, dtype=bool)}
    else:
        pred = infer_tiled_axis0(model, movie, spec, device, window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32, amp=True)
    metrics = evaluate_functional_movie(pred["mu"], ref, masks, obs_mask=pred.get("mask"), pixel_um=pixel_um, fps_hz=fps, norm_stats=None, match_tol_ms=250.0)
    cnr = compute_neurofinder_cnr(pred["mu"], ref, masks, pixel_um=pixel_um, curated_indices=curated)
    return {"metrics": metrics, "cnr": cnr, "prediction": pred}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/neurofinder_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/neurofinder_s1_crosslab.json")
    p.add_argument("--curated", type=Path, default=paths["cache"] / "curated_cnr_rois.json")
    p.add_argument("--noise-stats", type=Path, default=paths["cache"] / "noise_stats.json")
    p.add_argument("--out-json", type=Path, default=paths["reports"] / "phase2_neurofinder_results.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase2_neurofinder_results.md")
    p.add_argument("--preview-dir", type=Path, default=paths["reports"] / "phase2_neurofinder_previews")
    p.add_argument("--photon-factors", default="1,4,6,10")
    p.add_argument("--max-packages", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=0, help="If >0, deterministically evaluate the first N frames per test package (preview mode)")
    p.add_argument("--val-frames", type=int, default=0, help="If >0, cap validation calibration frames (from frame 1700) to N frames")
    p.add_argument("--window-d", type=int, default=64)
    p.add_argument("--overlap-d", type=int, default=16)
    p.add_argument("--tile-xy", type=int, default=192, help="Spatial XY tile size for bounded VRAM (0 disables XY tiling)")
    p.add_argument("--overlap-xy", type=int, default=32)
    p.add_argument("--allow-incomplete", action="store_true", help="Include runs that have best.pt without summary.json")
    p.add_argument("--resume-dir", type=Path, help="Persist each package/factor/arm outcome and resume matching evaluations")
    p.add_argument("--factor-order-first", action="store_true", help="Complete each requested photon factor across all test packages before the next factor")
    args = p.parse_args(argv)

    completed_only = not bool(args.allow_incomplete)
    tile_xy = int(args.tile_xy) if int(args.tile_xy) > 0 else None
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="phase2_neurofinder_eval")
    preview_dir = assert_v2_writable_path(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))["folds"][0]
    by_id = {str(r["sample_id"]): r for r in records}
    curated = json.loads(args.curated.read_text(encoding="utf-8"))["datasets"]
    noise_stats = json.loads(args.noise_stats.read_text(encoding="utf-8")) if args.noise_stats.exists() else {}
    psis_spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    static_spec = SamplingSpecV2(axes="TYX", pattern="static", ky=4, kz=1)
    test_ids = split["test"] if args.max_packages is None else split["test"][: args.max_packages]
    factors = [float(x) for x in args.photon_factors.split(",") if x.strip()]

    neural_arms = [a for a in ALL_ARMS if a not in ANALYTIC_ARMS]
    checkpoints_by_arm = {
        arm: _resolve_arm_checkpoints(args.runs_dir, arm, completed_only=completed_only)
        for arm in neural_arms
    }
    completed_neural_arms = [arm for arm, ckpts in checkpoints_by_arm.items() if ckpts]
    pending_neural_arms = [arm for arm, ckpts in checkpoints_by_arm.items() if not ckpts]
    completed_runs_count = sum(len(ckpts) for ckpts in checkpoints_by_arm.values())
    is_preliminary = completed_runs_count < 16 or int(args.max_frames) > 0 or args.max_packages is not None
    print(
        f"Phase 2 eval: completed_neural_arms={len(completed_neural_arms)}/{len(neural_arms)} "
        f"(runs={completed_runs_count}/16), pending={pending_neural_arms}, "
        f"test_pkgs={len(test_ids)}, max_frames={args.max_frames or 'full'}, "
        f"window_d={args.window_d}, tile_xy={tile_xy}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    invalid_predictions: list[dict[str, Any]] = []
    package_frames: dict[str, int] = {}
    checkpoint_audit = {}
    for arm, paths in checkpoints_by_arm.items():
        checkpoint_audit[arm] = []
        for path in paths:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if not all(torch.isfinite(t).all() for t in ck["model"].values()):
                raise ValueError(f"Non-finite best checkpoint: {path}")
            checkpoint_audit[arm].append({
                "run": path.parent.name, "update": int(ck["update"]),
                "val_func_score": ck["val"].get("val_func_score"),
                "val_nll": ck["val"].get("val_nll"),
            })
    resume_dir = assert_v2_writable_path(args.resume_dir) if args.resume_dir else None
    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)
        identity = {
            "options": {k: str(v) for k, v in vars(args).items() if k not in {"out_json", "out_md", "resume_dir"}},
            "inputs_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [args.records, args.split, args.curated, args.noise_stats, *(p for paths in checkpoints_by_arm.values() for p in paths)]
                if path.exists()
            },
            "source_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path(__file__), *(Path(__file__).parents[1] / name for name in (
                    "evaluate.py", "metrics/image.py", "metrics/functional.py", "metrics/cnr.py",
                    "sampling.py", "data/func_dataset.py", "data/io.py", "uncertainty/calibration.py",
                ))]
            },
        }
        manifest = resume_dir / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError(f"Evaluation settings or inputs differ from {manifest}; choose a new resume directory")
        else:
            _atomic_json(manifest, identity)

    model_cache: dict[str, list[torch.nn.Module]] = {}
    calibration_cache: dict[str, Any] = {}
    roi_calibration_cache: dict[str, Any] = {}
    gauss_sigma_cache: dict[str, float] = {}

    val_id = str(split["val"][0]) if split.get("val") else None
    val_clip_cache: np.ndarray | None = None
    val_gauss_clip_cache: np.ndarray | None = None
    val_norm_cache: dict[str, float] | None = None
    val_params_cache: dict[str, float] = {}
    val_masks_cache: np.ndarray | None = None
    val_sparse_cache: dict[str, dict[str, np.ndarray]] = {}

    def _ensure_val_loaded() -> None:
        nonlocal val_clip_cache, val_gauss_clip_cache, val_norm_cache, val_params_cache, val_masks_cache
        if val_clip_cache is not None or val_id is None:
            return
        t0 = time.perf_counter()
        val_rec = by_id[val_id]
        _, val_clip_cache, val_norm_cache, val_params_cache = _raw_norm_movie(
            val_rec,
            noise_stats,
            max_frames=int(args.val_frames),
            frame_start=1700,
        )
        _, val_gauss_clip_cache, _, _ = _raw_norm_movie(
            val_rec,
            noise_stats,
            max_frames=(min(int(args.val_frames), 512) if int(args.val_frames) > 0 else 1600),
            frame_start=0,
        )
        val_masks_cache = read_neurofinder_rois(val_rec["regions_path"], val_clip_cache.shape[1:])
        val_px = float(val_rec.get("pixel_um", 1.0))
        val_sparse_cache["psis"] = _prepare_sparse_inputs(val_clip_cache, psis_spec, val_px)
        val_sparse_cache["static"] = _prepare_sparse_inputs(val_clip_cache, static_spec, val_px)
        print(f"Loaded val package {val_id}: cal_clip={val_clip_cache.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

    t_start = time.perf_counter()
    package_order = (
        [(sample_id, factor) for factor in factors for sample_id in test_ids]
        if args.factor_order_first else
        [(sample_id, factor) for sample_id in test_ids for factor in factors]
    )
    current_pkg: str | None = None
    current_pkg_data: tuple[Any, ...] | None = None
    seen_pkgs = 0
    for sample_id, factor in package_order:
        if sample_id != current_pkg:
            if current_pkg is not None:
                # Only a factor's scratch arrays stay alive; per-package refs can be freed.
                if "sparse_inputs" in locals():
                    del sparse_inputs
                if "stressed" in locals():
                    del stressed
                i0 = None
                current_pkg_data = None
            t_pkg = time.perf_counter()
            rec = by_id[sample_id]
            raw_movie, movie, norm, movie_params = _raw_norm_movie(
                rec,
                noise_stats,
                max_frames=int(args.max_frames),
                frame_start=0,
            )
            package_frames[sample_id] = int(movie.shape[0])
            h, w = movie.shape[1:]
            pixel_um = float(rec.get("pixel_um", 1.0))
            fps_hz = float(rec.get("fps_hz", 7.5))
            masks = read_neurofinder_rois(rec["regions_path"], (h, w))
            curated_ids = curated.get(sample_id, {}).get("top5_isolated_active_roi_indices", [])
            ref = movie
            cnr_geom = precompute_neurofinder_cnr_geometry(ref, masks, pixel_um=pixel_um)
            peak_frames_ref = reference_peak_frames(ref, masks)
            seen_pkgs += 1
            current_pkg = sample_id
            current_pkg_data = ("loaded",)
            print(
                f"[{seen_pkgs}/{len(test_ids)}] {sample_id}: shape={movie.shape}, rois={masks.shape[0]}, "
                f"prep={time.perf_counter() - t_pkg:.1f}s",
                flush=True,
            )
        else:
            pixel_um = float(by_id[sample_id].get("pixel_um", 1.0))
            fps_hz = float(by_id[sample_id].get("fps_hz", 7.5))

        if True:
            t_fac = time.perf_counter()
            cached = {}
            if resume_dir is not None:
                for arm in ALL_ARMS:
                    path = resume_dir / f"{sample_id}__{factor:g}__{arm}.json"
                    if path.is_file():
                        entry = json.loads(path.read_text())
                        preview = entry.get("preview_path")
                        if not preview or Path(preview).is_file():
                            cached[arm] = entry
                expected = [arm for arm in ALL_ARMS if (factor == 1.0 or arm not in TRACK_A_ARMS)
                            and (arm in ANALYTIC_ARMS or checkpoints_by_arm[arm])]
                if all(arm in cached for arm in expected):
                    for arm in expected:
                        entry = cached[arm]
                        (invalid_predictions if entry.get("invalid") else rows).append(entry)
                    print(f"  {sample_id} f={factor:g}x: resumed all {len(expected)} outcomes", flush=True)
                    continue
            if factor == 1.0:
                stressed = movie
            else:
                stressed_raw = simulate_low_photon_movie(
                    raw_movie,
                    photon_reduction=factor,
                    alpha_adu=float(movie_params.get("alpha_adu", 1.0)),
                    read_var_adu=float(movie_params.get("read_var_adu", 1.0)),
                    dark_pedestal_b0=float(movie_params.get("dark_pedestal_b0", norm.get("dark_b0", 0.0))),
                    seed=20261209,
                )[0]
                stressed = apply_robust_norm(stressed_raw, norm, clip_min=-0.2, clip_max=4.0)
                del stressed_raw
            t_sparse = time.perf_counter()
            alpha_override, read_var_override = _pg_overrides(movie_params, norm, factor)
            sparse_inputs = {
                "psis": _prepare_sparse_inputs(stressed, psis_spec, pixel_um),
                "static": _prepare_sparse_inputs(stressed, static_spec, pixel_um),
            }

            print(f"  {sample_id} f={factor:g}x prep: detector={t_sparse - t_fac:.1f}s sparse={time.perf_counter() - t_sparse:.1f}s", flush=True)
            for arm in ALL_ARMS:
                if arm in TRACK_A_ARMS and factor != 1.0:
                    continue
                if arm not in ANALYTIC_ARMS and not checkpoints_by_arm[arm]:
                    continue
                if arm in cached:
                    entry = cached[arm]
                    (invalid_predictions if entry.get("invalid") else rows).append(entry)
                    print(f"  {sample_id} f={factor:g}x {arm}: resumed", flush=True)
                    continue
                row_path = resume_dir / f"{sample_id}__{factor:g}__{arm}.json" if resume_dir else None
                t_arm = time.perf_counter()
                print(f"  {sample_id} f={factor:g}x {arm}: started", flush=True)
                if arm == "SPARC_oracle_anchor":
                    pred = ref
                    var = np.full(stressed.shape, 1e-8, dtype=np.float32)
                    name = arm
                elif arm in {"I0_static", "I0_gauss_static"}:
                    i0 = sparse_inputs["static"]["i0"]
                    if arm == "I0_gauss_static":
                        if "static" not in gauss_sigma_cache and val_id is not None:
                            _ensure_val_loaded()
                            gauss_sigma_cache["static"] = _fit_gauss_sigma(val_gauss_clip_cache, "static")  # type: ignore[arg-type]
                        pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get("static", 0.8),) * 3)
                    else:
                        pred = i0
                    var = np.full(stressed.shape, 1e-4 if arm == "I0_gauss_static" else 1e-6, dtype=np.float32)
                    name = arm
                elif arm in {"I0_psis_st", "I0_gauss_psis"}:
                    mask = sparse_inputs["psis"]["mask"]
                    if arm == "I0_psis_st":
                        pred = interpolate_sparse(sparse_inputs["psis"]["y_obs"], mask, axes="TYX", temporal_blend=0.5)
                    else:
                        i0 = sparse_inputs["psis"]["i0"]
                        if "psis" not in gauss_sigma_cache and val_id is not None:
                            _ensure_val_loaded()
                            gauss_sigma_cache["psis"] = _fit_gauss_sigma(val_gauss_clip_cache, "psis")  # type: ignore[arg-type]
                        pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get("psis", 0.8),) * 3)
                    var = np.full(stressed.shape, 1e-4 if arm == "I0_gauss_psis" else 1e-6, dtype=np.float32)
                    name = arm
                else:
                    ckpts = checkpoints_by_arm[arm]
                    if not ckpts:
                        continue
                    if arm not in model_cache:
                        model_cache[arm] = [_load_model(path) for path in ckpts]
                    models = model_cache[arm]
                    pat = _model_spec(models[0]).pattern
                    if arm not in calibration_cache and val_id is not None:
                        _ensure_val_loaded()
                        val_alpha, val_read_var = _pg_overrides(val_params_cache, val_norm_cache or {}, 1.0)
                        val_px = float(by_id[val_id].get("pixel_um", 1.0))
                        cal_out = _infer_models(
                            models,
                            val_clip_cache,  # type: ignore[arg-type]
                            device,
                            window_d=args.window_d,
                            overlap_d=args.overlap_d,
                            tile_xy=tile_xy,
                            overlap_xy=args.overlap_xy,
                            voxel_um=(1.0, val_px, val_px),
                            alpha_override=val_alpha,
                            read_var_override=val_read_var,
                            precomputed_inputs=val_sparse_cache.get(pat),
                        )
                        if not all(np.isfinite(cal_out[k]).all() for k in ("mu", "var")):
                            raise ValueError(f"Non-finite validation prediction from {arm}; cannot fit calibration")
                        stride = max(1, int(np.prod(cal_out["mu"].shape) // 200_000))
                        calibration_cache[arm] = fit_split_conformal(
                            cal_out["mu"].ravel()[::stride],
                            cal_out["var"].ravel()[::stride],
                            val_clip_cache.ravel()[::stride],  # type: ignore[union-attr]
                            alpha=0.10,
                        )
                        roi_calibration_cache[arm] = _fit_roi_calibration(
                            cal_out["mu"], cal_out["var"], val_clip_cache, val_masks_cache  # type: ignore[arg-type]
                        )
                        del cal_out
                    out = _infer_models(
                        models,
                        stressed,
                        device,
                        window_d=args.window_d,
                        overlap_d=args.overlap_d,
                        tile_xy=tile_xy,
                        overlap_xy=args.overlap_xy,
                        voxel_um=(1.0, pixel_um, pixel_um),
                        alpha_override=alpha_override,
                        read_var_override=read_var_override,
                        precomputed_inputs=sparse_inputs.get(pat),
                    )
                    pred, var = out["mu"], out["var"]
                    name = arm

                if not (np.isfinite(pred).all() and np.isfinite(var).all()):
                    invalid = {"sample_id": sample_id, "arm": name, "photon_reduction": factor}
                    invalid["invalid"] = True
                    if row_path:
                        _atomic_json(row_path, invalid)
                    invalid_predictions.append(invalid)
                    print(f"INVALID non-finite full-movie prediction: {invalid}", flush=True)
                    continue
                t_metrics = time.perf_counter()
                print(f"    prediction + validation: {t_metrics - t_arm:.1f}s; image/functional metrics starting", flush=True)
                functional = evaluate_functional_movie(
                    pred,
                    ref,
                    masks,
                    pixel_um=pixel_um,
                    fps_hz=fps_hz,
                    norm_stats=norm,
                    match_tol_ms=250.0,
                )
                t_cnr = time.perf_counter()
                cnr = compute_neurofinder_cnr(
                    pred,
                    ref,
                    masks,
                    pixel_um=pixel_um,
                    curated_indices=curated_ids,
                    precomputed=cnr_geom,
                )
                t_roi = time.perf_counter()
                roi_picp90 = roi_risk = None
                if name in roi_calibration_cache and masks.shape[0]:
                    roi_picp90, roi_risk = _roi_coverage_and_risk(pred, var, ref, masks, roi_calibration_cache[name])

                preview_path = None
                if factor in {1.0, 6.0} and sample_id == test_ids[0]:
                    peak = int(peak_frames_ref[curated_ids[0]]) if curated_ids else int(np.argmax(ref.mean(axis=(1, 2))))
                    roi_subset = masks[curated_ids] if curated_ids else masks[: min(5, masks.shape[0])]
                    tr_pred = extract_roi_traces(pred, roi_subset)
                    tr_ref = extract_roi_traces(ref, roi_subset)
                    factor_tag = f"f{factor:g}"
                    preview_file = preview_dir / f"{sample_id.replace('.', '_')}__{name}__{factor_tag}.npz"
                    np.savez_compressed(
                        preview_file,
                        pred_frame=pred[peak].astype(np.float32),
                        ref_frame=ref[peak].astype(np.float32),
                        roi_masks=roi_subset.astype(np.uint8),
                        traces_pred=tr_pred.astype(np.float32),
                        traces_ref=tr_ref.astype(np.float32),
                        peak_frame=peak,
                        photon_reduction=np.float32(factor),
                    )
                    preview_path = str(preview_file)

                row = {
                    "sample_id": sample_id,
                    "arm": name,
                    "photon_reduction": factor,
                    "tier": "same_lab_unseen" if sample_id == "neurofinder.02.01" else "external_lab",
                    "metrics": functional,
                    "cnr": cnr,
                    "roi_picp90": roi_picp90,
                    "roi_risk_coverage": roi_risk,
                    "preview_path": preview_path,
                    "pg_alpha_override": alpha_override,
                    "pg_read_var_override": read_var_override,
                    "calibration": calibration_cache[name].to_dict() if name in calibration_cache else None,
                }
                if row_path:
                    _atomic_json(row_path, row)
                rows.append(row)
                print(f"    image/functional={t_cnr - t_metrics:.1f}s CNR={t_roi - t_cnr:.1f}s ROI+write={time.perf_counter() - t_roi:.1f}s", flush=True)
                pred = var = out = None
                print(
                    f"  {sample_id} f={factor:g}x {name:26s}: F1={functional.get('event_f1', float('nan')):.3f}, "
                    f"r={functional.get('dff_pearson_median', float('nan')):.3f}, "
                    f"CNR_err={cnr['all']['cnr_gt_err']['median']:.2f}, "
                    f"PICP90={f'{roi_picp90:.3f}' if roi_picp90 is not None else 'NA'} ({time.perf_counter() - t_arm:.1f}s)",
                    flush=True,
                )
            del sparse_inputs
            if factor != 1.0:
                del stressed
            i0 = mask = None
            print(f"  [{sample_id} f={factor:g}x done in {time.perf_counter() - t_fac:.1f}s]", flush=True)

    if current_pkg_data is not None:
        current_pkg_data = None
    result = {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v1",
        "protocol": "S1_crosslab",
        "ky": 4,
        "zero_retraining_eval": True,
        "weights_dtype": "float32",
        "is_preliminary": is_preliminary,
        "completed_runs_count": completed_runs_count,
        "total_planned_runs": 16,
        "completed_neural_arms": completed_neural_arms,
        "pending_neural_arms": pending_neural_arms,
        "canonical_arms": list(ALL_ARMS),
        "max_frames": int(args.max_frames),
        "val_frames": int(args.val_frames),
        "rows": rows,
        "invalid_predictions": invalid_predictions,
        "package_frames": package_frames,
        "best_checkpoints": checkpoint_audit,
        "inference_tiles": {"window_d": args.window_d, "overlap_d": args.overlap_d, "tile_xy": tile_xy, "overlap_xy": args.overlap_xy},
        "reference_upper_bound": {"arm_id": "SPARC_oracle_anchor", "label": "Dense Ref", "implemented_sparc": False},
        "n_rows": len(rows),
        "photon_factors": factors,
        "evaluation_order": "factor_first" if args.factor_order_first else "package_first",
        "evaluated_factors": sorted({float(row["photon_reduction"]) for row in rows}),
        "curated_roi_policy": "reference_only_deterministic",
    }
    save_json(assert_v2_writable_path(args.out_json), result)

    evaluated_factors = result["evaluated_factors"]
    status_note = (
        f"**Preliminary preview**: {completed_runs_count}/16 completed runs evaluated "
        f"(pending: {', '.join(pending_neural_arms) or 'none'}; "
        f"max_frames={args.max_frames or 'full'}; photon factors requested: {', '.join(f'{f:g}' for f in factors)})."
        if is_preliminary
        else "Complete Wave 1 evaluation (16/16 runs, full-length movies)."
    )
    if not is_preliminary and len(evaluated_factors) < 4:
        status_note = (
            f"**Partial subset**: 16/16 runs evaluated at full length for photon factor(s) "
            f"{', '.join(f'{f:g}×' for f in evaluated_factors)}. "
            f"Factors not yet evaluated: {', '.join(f'{f:g}×' for f in factors if f not in evaluated_factors)}."
        )
    md = [
        "# Phase 2 Neurofinder Wave 1",
        "",
        status_note,
        "Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.",
        "Dense Ref is the exact clean reference, not an implemented SPARC reconstruction.",
        "ROI PICP and selective MSE/AURC use the same normalized-trace ΔF/F and validation-fitted interval convention as the preview.",
        f"Test frame counts: {package_frames}. Non-finite prediction rows: {len(invalid_predictions)} (see JSON).",
        "6× No-DC: validation loss/PSNR/NLL were non-finite at update 4000; best checkpoint selected at update 400.",
        "6× PG-DC: final validation NLL ≈25,695; best checkpoint selected by functional score at update 800, not by NLL.",
        "",
        "| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_arm_f1: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if float(row["photon_reduction"]) == 1.0:
            by_arm_f1.setdefault(row["arm"], []).append(row)
    for arm in ALL_ARMS:
        ar = by_arm_f1.get(arm, [])
        if not ar:
            md.append(f"| `{arm}` | pending | 0 | — | — | — | — | — | — |")
            continue
        r_med = float(np.nanmean([x["metrics"].get("dff_pearson_median", np.nan) for x in ar]))
        f1 = float(np.nanmean([x["metrics"].get("event_f1", np.nan) for x in ar]))
        dr = float(np.nanmean([x["metrics"].get("delta_r_near_abs", np.nan) for x in ar]))
        c_pool = float(np.nanmean([x["cnr"]["all"]["cnr_spat_pool"]["median"] for x in ar]))
        c_err = float(np.nanmean([x["cnr"]["all"]["cnr_gt_err"]["median"] for x in ar]))
        picp = [float(x["roi_picp90"]) for x in ar if x.get("roi_picp90") is not None]
        picp_s = f"{float(np.nanmean(picp)):.4f}" if picp else "NA"
        label = "Dense Ref" if arm == "SPARC_oracle_anchor" else arm
        status = "partial" if len(ar) != len(test_ids) else "done"
        md.append(f"| `{label}` | {status} | {len(ar)} | {r_med:.4f} | {f1:.4f} | {dr:.4f} | {c_pool:.3f} | {c_err:.3f} | {picp_s} |")

    assert_v2_writable_path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} ({len(rows)} rows) and {args.out_md} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
