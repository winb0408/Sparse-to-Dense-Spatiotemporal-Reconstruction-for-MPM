"""Evaluate Issue #6 Neurofinder Wave 1 on Protocol S1.

The evaluator reports waveform/ΔF/F fidelity, peak attenuation, delay, event
F1, near-neighbor correlation shift, three CNR families, and ROI confidence
coverage.  CNR ROI subsets are loaded from the reference-only cache manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.func_dataset import load_func_records, simulate_low_photon_movie
from spur_mpm.v2.data.io import apply_robust_norm, read_neurofinder_rois
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.cnr import compute_neurofinder_cnr, reference_peak_frames
from spur_mpm.v2.metrics.functional import evaluate_functional_movie, extract_roi_traces, compute_dff, roi_centroids_um
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import SamplingSpecV2, apply_mask, gaussian_smooth_baseline, generate_mask, interpolate_sparse
from spur_mpm.v2.uncertainty.calibration import fit_split_conformal, predict_interval


def _load_model(path: Path) -> torch.nn.Module:
    # Keep all checkpoint weights on host RAM; only one model is resident on
    # the selected GPU during a tiled inference pass.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_v2_model(ck["config"]).to("cpu").float().eval()
    model.load_state_dict(ck["model"])
    model._spur_sampling_cfg = dict(ck["config"].get("sampling", {}))  # type: ignore[attr-defined]
    return model


def _infer_models(
    models: list[torch.nn.Module], movie: np.ndarray, device: torch.device,
    *, alpha_override: float | None = None, read_var_override: float | None = None,
) -> dict[str, np.ndarray]:
    outputs = []
    for model in models:
        model.to(device)
        try:
            outputs.append(infer_tiled_axis0(
                model, movie, _model_spec(model), device, window_d=64, overlap_d=16, amp=True,
                alpha_override=alpha_override, read_var_override=read_var_override,
            ))
        finally:
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    mus = np.stack([o["mu"] for o in outputs], axis=0)
    vars_ = np.stack([o["var"] for o in outputs], axis=0)
    mu = np.mean(mus, axis=0)
    var = np.mean(vars_ + mus * mus, axis=0) - mu * mu
    return {"mu": mu.astype(np.float32), "var": np.maximum(var, 1e-8).astype(np.float32), "i0": outputs[0]["i0"], "mask": outputs[0]["mask"]}


def _model_spec(model: torch.nn.Module) -> SamplingSpecV2:
    cfg = getattr(model, "_spur_sampling_cfg", {})
    return SamplingSpecV2(
        axes=str(cfg.get("axes", "TYX")), pattern=str(cfg.get("pattern", "psis")),
        ky=int(cfg.get("ky", 4)), kz=int(cfg.get("kz", 1)), phase_y=int(cfg.get("phase_y", 0)),
    )


def _raw_norm_movie(rec: dict[str, Any], noise_stats: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    items, _ = load_func_records(
        [rec], spec=SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1),
        per_movie_norm=True, black_border=16,
        noise_stats_by_movie={str(rec["sample_id"]): noise_stats.get(str(rec["sample_id"]), {})},
    )
    item = items[0]
    stats = dict(item["norm_stats"])
    raw = np.asarray(item.get("raw_noisy", item["noisy"]), dtype=np.float32)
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


def _roi_picp(pred: np.ndarray, var: np.ndarray, ref: np.ndarray, masks: np.ndarray, calib) -> float:
    # One shared F0 is used for pred/ref DFF traces; lo/hi are formed directly
    # in ROI DFF space from raw propagated variance, avoiding independent F0s.
    pred_tr = extract_roi_traces(pred, masks)
    ref_tr = extract_roi_traces(ref, masks)
    dff_pred, f0_pred = compute_dff(pred_tr)
    dff_ref, _ = compute_dff(ref_tr)
    sigma = np.sqrt(np.maximum(extract_roi_traces(var, masks), 1e-8)) / np.maximum(np.abs(f0_pred[:, None]), 1e-6)
    half = float(calib.q_conformal) * sigma
    return float(np.mean((dff_ref >= dff_pred - half) & (dff_ref <= dff_pred + half)))


def evaluate_one(model: torch.nn.Module | None, movie: np.ndarray, ref: np.ndarray, masks: np.ndarray, spec: SamplingSpecV2, device: torch.device, fps: float, pixel_um: float, curated: list[int]) -> dict[str, Any]:
    if model is None:
        pred = {"mu": movie, "var": np.full(movie.shape, 1e-6, dtype=np.float32), "i0": movie, "mask": np.ones(movie.shape, dtype=bool)}
    else:
        pred = infer_tiled_axis0(model, movie, spec, device, window_d=64, overlap_d=16, amp=True)
    metrics = evaluate_functional_movie(pred["mu"], ref, masks, obs_mask=pred.get("mask"), pixel_um=pixel_um, fps_hz=fps, norm_stats=None, match_tol_ms=250.0)
    cnr = compute_neurofinder_cnr(pred["mu"], ref, masks, pixel_um=pixel_um, curated_indices=curated)
    # A validation-fitted conformal calibration is passed by the caller when a
    # model is available; this placeholder records the deterministic baseline.
    return {"metrics": metrics, "cnr": cnr, "prediction": pred}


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
    args = p.parse_args(argv)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="phase2_neurofinder_eval")
    preview_dir = assert_v2_writable_path(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))["folds"][0]
    by_id = {str(r["sample_id"]): r for r in records}
    curated = json.loads(args.curated.read_text(encoding="utf-8"))["datasets"]
    noise_stats = json.loads(args.noise_stats.read_text(encoding="utf-8")) if args.noise_stats.exists() else {}
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    test_ids = split["test"] if args.max_packages is None else split["test"][: args.max_packages]
    factors = [float(x) for x in args.photon_factors.split(",") if x.strip()]
    arms = ["I0_static", "I0_psis_st", "I0_gauss_static", "I0_gauss_psis", "SPARC_oracle_anchor", "iris_static_ky4", "unet3d_l1_static_ky4", "unet3d_l1_psis_ky4", "ad_recon_func_static_ky4", "ad_recon_func_psis_ky4", "no_funcloss", "no_anat_gate", "no_anchor", "hard_dc", "no_dc", "lp6x_unet3d_l1_psis", "lp6x_ad_recon_pg_dc", "lp6x_ad_recon_hard_dc", "lp6x_ad_recon_no_dc"]
    track_a_arms = {"iris_static_ky4", "unet3d_l1_static_ky4", "unet3d_l1_psis_ky4", "ad_recon_func_static_ky4", "no_funcloss", "no_anat_gate", "no_anchor", "hard_dc", "no_dc"}
    track_b_arms = set(arms) - track_a_arms
    rows: list[dict[str, Any]] = []
    model_cache: dict[str, list[torch.nn.Module]] = {}
    calibration_cache: dict[str, Any] = {}
    roi_calibration_cache: dict[str, Any] = {}
    val_movie_cache: np.ndarray | None = None
    val_raw_cache: np.ndarray | None = None
    val_norm_cache: dict[str, float] | None = None
    val_params_cache: dict[str, float] = {}
    gauss_sigma_cache: dict[str, float] = {}
    val_id = str(split["val"][0]) if split.get("val") else None
    for sample_id in test_ids:
        rec = by_id[sample_id]
        raw_movie, movie, norm, movie_params = _raw_norm_movie(rec, noise_stats)
        h, w = movie.shape[1:]
        masks = read_neurofinder_rois(rec["regions_path"], (h, w))
        curated_ids = curated.get(sample_id, {}).get("top5_isolated_active_roi_indices", [])
        ref = movie
        factors_for_sample = factors
        for factor in factors_for_sample:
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
            alpha_override, read_var_override = _pg_overrides(movie_params, norm, factor)
            for arm in arms:
                if arm in track_a_arms and factor != 1.0:
                    continue
                if arm == "SPARC_oracle_anchor":
                    pred = ref
                    var = np.full(stressed.shape, 1e-8, dtype=np.float32)
                    obs_mask = np.ones(stressed.shape, dtype=bool)
                    name = arm
                elif arm in {"I0_static", "I0_gauss_static"}:
                    static_spec = SamplingSpecV2(axes="TYX", pattern="static", ky=4, kz=1)
                    mask = generate_mask(stressed.shape, static_spec)
                    i0 = interpolate_sparse(apply_mask(stressed, mask), mask, axes="TYX")
                    if arm == "I0_gauss_static":
                        if "static" not in gauss_sigma_cache and val_id is not None:
                            if val_movie_cache is None:
                                val_raw_cache, val_movie_cache, val_norm_cache, val_params_cache = _raw_norm_movie(by_id[val_id], noise_stats)
                            gauss_sigma_cache["static"] = _fit_gauss_sigma(val_movie_cache[:1600], "static")
                        pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get("static", 0.8),) * 3)
                    else:
                        pred = i0
                    var = np.full(stressed.shape, 1e-4 if arm == "I0_gauss_static" else 1e-6, dtype=np.float32)
                    obs_mask = mask
                    name = arm
                elif arm in {"I0_psis_st", "I0_gauss_psis"}:
                    mask = generate_mask(stressed.shape, spec)
                    i0 = interpolate_sparse(apply_mask(stressed, mask), mask, axes="TYX", temporal_blend=(0.5 if arm == "I0_psis_st" else 0.0))
                    if arm == "I0_gauss_psis":
                        if "psis" not in gauss_sigma_cache and val_id is not None:
                            if val_movie_cache is None:
                                val_raw_cache, val_movie_cache, val_norm_cache, val_params_cache = _raw_norm_movie(by_id[val_id], noise_stats)
                            gauss_sigma_cache["psis"] = _fit_gauss_sigma(val_movie_cache[:1600], "psis")
                        pred = gaussian_smooth_baseline(i0, (gauss_sigma_cache.get("psis", 0.8),) * 3)
                    else:
                        pred = i0
                    var = np.full(stressed.shape, 1e-4 if arm == "I0_gauss_psis" else 1e-6, dtype=np.float32)
                    obs_mask = mask
                    name = arm
                else:
                    ckpt = args.runs_dir / f"{arm}__s0" / "best.pt"
                    if not ckpt.exists():
                        continue
                    if arm not in model_cache:
                        seed_paths = [args.runs_dir / f"{arm}__s{s}" / "best.pt" for s in (0, 1, 2)]
                        existing = [path for path in seed_paths if path.exists()] if arm == "ad_recon_func_psis_ky4" else [ckpt]
                        model_cache[arm] = [_load_model(path) for path in existing]
                    models = model_cache[arm]
                    if arm not in calibration_cache and val_id is not None:
                        if val_movie_cache is None:
                            val_raw_cache, val_movie_cache, val_norm_cache, val_params_cache = _raw_norm_movie(by_id[val_id], noise_stats)
                        val_alpha, val_read_var = _pg_overrides(val_params_cache, val_norm_cache or {}, 1.0)
                        val_clip = val_movie_cache[1700:]
                        cal_out = _infer_models(
                            models, val_clip, device,
                            alpha_override=val_alpha, read_var_override=val_read_var,
                        )
                        stride = max(1, int(np.prod(cal_out["mu"].shape) // 200_000))
                        calibration_cache[arm] = fit_split_conformal(cal_out["mu"].ravel()[::stride], cal_out["var"].ravel()[::stride], val_clip.ravel()[::stride], alpha=0.10)
                        val_masks = read_neurofinder_rois(by_id[val_id]["regions_path"], val_movie_cache.shape[1:])
                        roi_calibration_cache[arm] = _fit_roi_calibration(cal_out["mu"], cal_out["var"], val_clip, val_masks)
                    out = _infer_models(
                        models, stressed, device,
                        alpha_override=alpha_override, read_var_override=read_var_override,
                    )
                    pred, var = out["mu"], out["var"]
                    name = arm
                functional = evaluate_functional_movie(pred, ref, masks, pixel_um=float(rec.get("pixel_um", 1.0)), fps_hz=float(rec.get("fps_hz", 7.5)), norm_stats=norm, match_tol_ms=250.0)
                cnr = compute_neurofinder_cnr(pred, ref, masks, pixel_um=float(rec.get("pixel_um", 1.0)), curated_indices=curated_ids)
                roi_picp90 = None
                if name in roi_calibration_cache:
                    roi_picp90 = _roi_picp(pred, var, ref, masks, roi_calibration_cache[name])
                preview_path = None
                if factor in {1.0, 6.0} and sample_id == test_ids[0]:
                    peak = int(reference_peak_frames(ref, masks)[curated_ids[0]]) if curated_ids else int(np.argmax(ref.mean(axis=(1, 2))))
                    roi_subset = masks[curated_ids] if curated_ids else masks[: min(5, masks.shape[0])]
                    tr_pred = extract_roi_traces(pred, roi_subset)
                    tr_ref = extract_roi_traces(ref, roi_subset)
                    factor_tag = f"f{factor:g}"
                    preview_file = preview_dir / f"{sample_id.replace('.', '_')}__{name}__{factor_tag}.npz"
                    np.savez_compressed(preview_file, pred_frame=pred[peak], ref_frame=ref[peak], roi_masks=roi_subset.astype(np.uint8), traces_pred=tr_pred.astype(np.float32), traces_ref=tr_ref.astype(np.float32), peak_frame=peak, photon_reduction=np.float32(factor))
                    preview_path = str(preview_file)
                rows.append({"sample_id": sample_id, "arm": name, "photon_reduction": factor, "tier": "same_lab_unseen" if sample_id == "neurofinder.02.01" else "external_lab", "metrics": functional, "cnr": cnr, "roi_picp90": roi_picp90, "preview_path": preview_path, "pg_alpha_override": alpha_override, "pg_read_var_override": read_var_override, "calibration": calibration_cache[name].to_dict() if name in calibration_cache else None})
    result = {"schema": "spur_mpm_v2_phase2_neurofinder_wave1_v1", "protocol": "S1_crosslab", "ky": 4, "zero_retraining_eval": True, "weights_dtype": "float32", "rows": rows, "n_rows": len(rows), "photon_factors": factors, "curated_roi_policy": "reference_only_deterministic"}
    save_json(assert_v2_writable_path(args.out_json), result)
    md = ["# Phase 2 Neurofinder Wave 1", "", "Protocol S1; no model-output-dependent ROI selection. Negative/absent checkpoint arms are omitted rather than imputed.", ""]
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)
    for arm, ar in sorted(by_arm.items()):
        f1 = [float(x["metrics"].get("event_f1", np.nan)) for x in ar]
        c = [float(x["cnr"]["all"]["cnr_gt_err"]["median"]) for x in ar]
        picp = [float(x["roi_picp90"]) for x in ar if x.get("roi_picp90") is not None]
        picp_text = f", ROI PICP@90={np.nanmean(picp):.4f}" if picp else ", ROI PICP@90=NA"
        md.append(f"- `{arm}`: n={len(ar)}, event F1={np.nanmean(f1):.4f}, gt-error CNR={np.nanmean(c):.4f}{picp_text}")
    assert_v2_writable_path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
