"""Zero-retraining Phase 1 CNR and R2-04/R2-05 closure evaluator.

This script loads existing frozen Dryad/MiniVess checkpoints, keeps weights in
FP32, and delegates CUDA autocast to ``infer_tiled_axis0``.  ROI geometry is
always obtained from expert GT or deterministic reference vesselness; model
outputs are never used to choose ROIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.cnr import compute_vessel_cnr, precompute_vessel_annulus
from spur_mpm.v2.metrics.topology import segment_reference_anchored
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.calibration import (
    evaluate_coverage_grid,
    evaluate_uncertainty_calibration,
    fit_mondrian_split_conformal,
    predict_mondrian_interval,
)


def _load_model(path: Path, device: torch.device) -> torch.nn.Module:
    # Keep checkpoints on host RAM until a fold starts; only the active fold's
    # lightweight weights (~17 MB total) reside on GPU during inference.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_v2_model(ck["config"]).to("cpu").float().eval()
    model.load_state_dict(ck["model"])
    return model


def _precompute_structural_cnr_geometry(
    mask: np.ndarray,
    *,
    inner_px: float = 2.0,
    outer_px: float = 8.0,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Precompute per-slice vessel and perivascular annulus masks once per volume."""
    m = np.asarray(mask, dtype=bool)
    step = max(1, int(np.ceil(m.shape[0] / 128.0)))
    z_indices = [z for z in range(0, m.shape[0], step) if np.count_nonzero(m[z]) >= 4]
    if not z_indices:
        return []

    def _build_slice(z: int) -> tuple[int, np.ndarray, np.ndarray]:
        mz = m[z]
        ring = precompute_vessel_annulus(mz, inner_px=inner_px, outer_px=outer_px, all_vessel_mask=mz)
        return z, mz, ring

    if len(z_indices) >= 16:
        with ThreadPoolExecutor(max_workers=min(16, len(z_indices))) as ex:
            return list(ex.map(_build_slice, z_indices))
    return [_build_slice(z) for z in z_indices]


def _structural_cnr(
    volume: np.ndarray,
    mask: np.ndarray,
    *,
    voxel_um: tuple[float, float, float],
    precomputed: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    geom = _precompute_structural_cnr_geometry(mask) if precomputed is None else precomputed
    rows: list[tuple[int, dict[str, float]]] = [
        (z, compute_vessel_cnr(volume[z], mz, ring_mask=ring))
        for z, mz, ring in geom
    ]
    if not rows:
        return {"cnr_vessel_bg": float("nan"), "cnr_vessel_pool": float("nan"), "n_slices": 0, "depth_strata": {}}
    def summarize(items: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
        return {"cnr_vessel_bg": float(np.nanmedian([r["cnr_vessel_bg"] for _, r in items])), "cnr_vessel_pool": float(np.nanmedian([r["cnr_vessel_pool"] for _, r in items])), "n_slices": len(items)}
    strata: dict[str, dict[str, float]] = {}
    for lo, hi in ((0.0, 300.0), (300.0, 600.0), (600.0, 900.0)):
        part = [(z, r) for z, r in rows if lo <= z * float(voxel_um[0]) < hi]
        if part:
            strata[f"{int(lo)}-{int(hi)}um"] = summarize(part)
    return {**summarize(rows), "depth_strata": strata}


def _prepare_sparse_inputs(
    volume: np.ndarray,
    spec: SamplingSpecV2,
    voxel_um: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Compute deterministic sparse mask, I0, and distance map once per volume."""
    vol = np.asarray(volume, dtype=np.float32)
    mask = generate_mask(vol.shape, spec, axis0_offset=0)
    y_obs = apply_mask(vol, mask)
    i0 = interpolate_sparse(y_obs, mask, axes=spec.axes)
    dz, dy, _ = voxel_um
    if spec.axes == "ZYX":
        norm_scale = max(float(spec.ky) * dy, float(spec.kz) * dz, 1e-3)
        dist = distance_to_observed(mask, axes="ZYX", sampling_dy_dz=(dz, dy), normalize_by=norm_scale)
    else:
        dist = distance_to_observed(
            mask,
            axes="TYX",
            sampling_dy_dz=(1.0, dy),
            normalize_by=max(float(spec.ky) * dy, 1e-3),
        )
    return {"mask": mask, "y_obs": y_obs, "i0": i0, "dist": dist}


def _infer_ensemble(
    models: list[torch.nn.Module], volume: np.ndarray, spec: SamplingSpecV2, device: torch.device,
    *, voxel_um: tuple[float, float, float], window_d: int, overlap_d: int,
    precomputed_inputs: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    inputs = _prepare_sparse_inputs(volume, spec, voxel_um) if precomputed_inputs is None else precomputed_inputs
    outputs = [
        _infer_one(
            m, volume, spec, device,
            voxel_um=voxel_um, window_d=window_d, overlap_d=overlap_d,
            precomputed_inputs=inputs,
        )
        for m in models
    ]
    if len(outputs) == 1:
        return {
            "mu": outputs[0]["mu"].astype(np.float32, copy=False),
            "var": np.maximum(outputs[0]["var"], 1e-8).astype(np.float32, copy=False),
            "i0": inputs["i0"],
            "mask": inputs["mask"],
        }
    means = np.stack([o["mu"] for o in outputs], axis=0)
    vars_ = np.stack([o["var"] for o in outputs], axis=0)
    mu = np.mean(means, axis=0)
    var = np.mean(vars_ + means * means, axis=0) - mu * mu
    return {"mu": mu.astype(np.float32), "var": np.maximum(var, 1e-8).astype(np.float32), "i0": inputs["i0"], "mask": inputs["mask"]}


def _mean_dict(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in keys:
        vals = np.asarray([float(r[key]) for r in rows if np.isfinite(float(r.get(key, np.nan)))], dtype=np.float64)
        out[key] = float(np.mean(vals)) if vals.size else float("nan")
        out[f"{key}_std"] = float(np.std(vals)) if vals.size > 1 else 0.0
    return out


def _choose_gauss_sigma(
    i0: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
    *,
    return_smoothed: bool = False,
) -> tuple[float, float, float] | tuple[tuple[float, float, float], np.ndarray]:
    sigmas = (0.5, 0.8, 1.0, 1.4, 2.0)
    miss = ~np.asarray(mask, dtype=bool)
    has_miss = bool(miss.any())

    def _eval_one(sigma: float) -> tuple[float, tuple[float, float, float], np.ndarray]:
        sig_t = (sigma, sigma, sigma)
        pred = gaussian_smooth_baseline(i0, sig_t)
        if has_miss:
            diff = pred[miss] - ref[miss]
            mse = float(np.mean(diff * diff, dtype=np.float64))
        else:
            diff = pred - ref
            mse = float(np.mean(diff * diff, dtype=np.float64))
        return mse, sig_t, pred

    with ThreadPoolExecutor(max_workers=len(sigmas)) as ex:
        candidates = list(ex.map(_eval_one, sigmas))
    _, best_sigma, best_pred = min(candidates, key=lambda item: item[0])
    if return_smoothed:
        return best_sigma, best_pred
    return best_sigma


def _infer_one(
    model: torch.nn.Module,
    volume: np.ndarray,
    spec: SamplingSpecV2,
    device: torch.device,
    *,
    voxel_um: tuple[float, float, float],
    window_d: int,
    overlap_d: int,
    precomputed_inputs: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    param_dev = next(model.parameters()).device
    moved = param_dev != device
    if moved:
        model = model.to(device).eval()
    try:
        return infer_tiled_axis0(
            model, volume, spec, device, window_d=window_d, overlap_d=overlap_d,
            voxel_um=voxel_um, amp=True, precomputed_inputs=precomputed_inputs,
        )
    finally:
        if moved:
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()


def _plot_cnr(rows: list[dict[str, Any]], out_path: Path, title: str) -> None:
    """Plot reference-anchored CNR with one small multiple per dataset.

    Baseline rows are deduplicated by fold/sample because each sample has one
    copy per model arm.  Model bars retain their arm identity, so the canonical
    figure never combines Dryad and MiniVess or silently overwrites one arm.
    """
    labels = ["Dense Ref", "I0", "I0+Gauss", "UNet3D-L1", "AD-Recon-Ens3"]
    colors = ["#667085", "#A0AEC0", "#4C78A8", "#59A14F", "#D95F02"]
    dataset_order = ["dryad_3p", "minivess"]
    present = {str(r.get("dataset", "unknown")) for r in rows}
    datasets = [d for d in dataset_order if d in present] or sorted(present)
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.8), squeeze=False, constrained_layout=True)
    for col, dataset in enumerate(datasets):
        ax = axes[0, col]
        ds_rows = [r for r in rows if str(r.get("dataset", "unknown")) == dataset]
        unique = {(int(r.get("fold", -1)), str(r.get("sample_id"))): r for r in ds_rows}
        unique_rows = list(unique.values())
        vals = []
        for key in ("dense", "i0_staggered", "i0_gauss"):
            vals.append(float(np.nanmedian([r["cnr"][key]["cnr_vessel_bg"] for r in unique_rows])))
        model_arms = ["unet3d_l1_staggered", "ad_recon_staggered_pg_ens3" if dataset == "dryad_3p" else "ad_recon_staggered_notopo_ens3"]
        for arm_name in model_arms:
            arm_rows = [r for r in ds_rows if str(r.get("arm")) == arm_name]
            if arm_rows:
                vals.append(float(np.nanmedian([r["cnr"]["model"]["cnr_vessel_bg"] for r in arm_rows])))
            else:
                vals.append(float("nan"))
        x = np.arange(len(labels), dtype=float)
        valid = np.isfinite(vals)
        vals_arr = np.asarray(vals, dtype=float)
        bars = ax.bar(x[valid], vals_arr[valid], color=np.asarray(colors)[valid], width=0.66)
        ymax = float(np.nanmax(vals_arr)) if np.any(valid) else 1.0
        ax.set_ylim(0.0, ymax * 1.16)
        for bar, val in zip(bars, vals_arr[valid]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + ymax * 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1F2937",
            )
        ax.set_xticks(x, labels, rotation=24, ha="right")
        ax.set_ylabel("Vessel CNR (background σ)")
        ax.set_title("Dryad 3P" if dataset == "dryad_3p" else "MiniVess")
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_coverage(coverage: dict[str, Any], out_path: Path, title: str) -> None:
    grid = coverage["grid"]
    x = [float(r["target_coverage"]) * 100.0 for r in grid]
    y = [float(r["picp"]) * 100.0 for r in grid]
    fig, ax = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
    ax.plot(x, y, marker="o", color="#0072B2", linewidth=2, label="Mondrian PICP")
    ax.plot([80, 100], [80, 100], linestyle="--", color="#667085", label="nominal")
    ax.set(xlabel="Nominal coverage (%)", ylabel="Observed PICP (%)", title=title, xlim=(79, 101), ylim=(79, 101))
    ax.legend(frameon=False)
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def evaluate_dataset(
    *,
    name: str,
    records_path: Path,
    split_path: Path,
    runs_dir: Path,
    device: torch.device,
    out_fig_dir: Path,
    arms: list[str],
    max_volumes: int | None,
    window_d_override: int | None = None,
) -> dict[str, Any]:
    records = json.loads(records_path.read_text(encoding="utf-8"))["records"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    by_id = {str(r["sample_id"]): r for r in records}
    fold_rows: list[dict[str, Any]] = []
    pattern = "staggered_yz" if name == "dryad_3p" else "staggered_yz"
    spec = SamplingSpecV2(axes="ZYX", pattern=pattern, ky=2, kz=2)
    window_d, overlap_d = ((32, 8) if name == "dryad_3p" else (16, 4))
    if window_d_override is not None:
        window_d = min(window_d, int(window_d_override))
        overlap_d = min(overlap_d, max(0, window_d // 4))
    for fold in split["folds"]:
        t_fold = time.perf_counter()
        fold_id = int(fold["fold"])
        train_recs = [by_id[x] for x in fold["train"]]
        val_recs = [by_id[x] for x in fold["val"]]
        test_recs = [by_id[x] for x in fold["test"]]
        if max_volumes is not None:
            test_recs = test_recs[:max_volumes]
        print(
            f"[{name}] fold {fold_id}: loading {len(train_recs)} train / {len(val_recs)} val / {len(test_recs)} test volumes "
            f"(window_d={window_d}, overlap_d={overlap_d})",
            flush=True,
        )
        train_items, norm = load_struct_records(train_recs)
        del train_items
        val_items, _ = load_struct_records(val_recs, norm_stats=norm)
        test_items, _ = load_struct_records(test_recs, norm_stats=norm)
        arm_models: dict[str, list[torch.nn.Module]] = {}
        for requested_arm in arms:
            base_arm = requested_arm
            if name == "minivess" and requested_arm == "ad_recon_staggered_pg":
                base_arm = "ad_recon_staggered_notopo"
            seed_paths = [runs_dir / f"{base_arm}__f{fold_id}__s{s}" / "best.pt" for s in (0, 1, 2)]
            if requested_arm == "ad_recon_staggered_pg" and name in ("dryad_3p", "minivess"):
                existing = [p for p in seed_paths if p.exists()]
                if len(existing) == 3:
                    label = f"{base_arm}_ens3"
                    arm_models[label] = [_load_model(p, device) for p in existing]
                    continue
            ckpt = seed_paths[0]
            if ckpt.exists():
                arm_models[base_arm] = [_load_model(ckpt, device)]
        # Move the fold's lightweight weights (~17 MB total) onto GPU once for the
        # duration of this fold to eliminate hundreds of per-volume empty_cache stalls.
        for models in arm_models.values():
            for m in models:
                m.to(device).eval()
        try:
            val_inputs = [
                _prepare_sparse_inputs(
                    np.asarray(val_item["image"], dtype=np.float32),
                    spec,
                    tuple(val_item["voxel_um"]),
                )
                for val_item in val_items
            ]
            arm_calib: dict[str, Any] = {}
            arm_cal_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for arm, models in arm_models.items():
                t_cal = time.perf_counter()
                val_mu, val_var, val_target = [], [], []
                for val_item, v_inp in zip(val_items, val_inputs):
                    v_img = np.asarray(val_item["image"], dtype=np.float32)
                    val_out = _infer_ensemble(
                        models, v_img, spec, device,
                        voxel_um=tuple(val_item["voxel_um"]), window_d=window_d, overlap_d=overlap_d,
                        precomputed_inputs=v_inp,
                    )
                    stride = max(1, int(np.prod(val_out["mu"].shape) // 100_000))
                    val_mu.append(val_out["mu"].ravel()[::stride])
                    val_var.append(val_out["var"].ravel()[::stride])
                    val_target.append(v_img.ravel()[::stride])
                if val_mu:
                    cal_mu = np.concatenate(val_mu)
                    cal_var = np.concatenate(val_var)
                    cal_target = np.concatenate(val_target)
                    arm_cal_data[arm] = (cal_mu, cal_var, cal_target)
                    arm_calib[arm] = fit_mondrian_split_conformal(cal_mu, cal_var, cal_target, alpha=0.10)
                print(
                    f"[{name}] fold {fold_id} calib {arm}: {len(val_items)} val vols in {time.perf_counter() - t_cal:.1f}s",
                    flush=True,
                )
            del val_inputs
            rows: list[dict[str, Any]] = []
            for idx_item, item in enumerate(test_items, start=1):
                if not arm_models:
                    continue
                t_vol = time.perf_counter()
                ref = np.asarray(item["image"], dtype=np.float32)
                voxel_um = tuple(item["voxel_um"])
                # Reference-only vessel mask: expert GT when available; deterministic
                # reference vesselness/threshold otherwise.
                _, ref_mask = segment_reference_anchored(ref, ref, gt_mask=item.get("gt_mask"))
                test_inputs = _prepare_sparse_inputs(ref, spec, voxel_um)
                i0 = test_inputs["i0"]
                _, i0_gauss = _choose_gauss_sigma(i0, ref, test_inputs["mask"], return_smoothed=True)
                cnr_geom = _precompute_structural_cnr_geometry(ref_mask)
                cnr_base = {
                    "dense": _structural_cnr(ref, ref_mask, voxel_um=voxel_um, precomputed=cnr_geom),
                    "i0_staggered": _structural_cnr(i0, ref_mask, voxel_um=voxel_um, precomputed=cnr_geom),
                    "i0_gauss": _structural_cnr(i0_gauss, ref_mask, voxel_um=voxel_um, precomputed=cnr_geom),
                }
                for arm, models in arm_models.items():
                    pred = _infer_ensemble(
                        models, ref, spec, device,
                        voxel_um=voxel_um, window_d=window_d, overlap_d=overlap_d,
                        precomputed_inputs=test_inputs,
                    )
                    arm_cnr = {**cnr_base, "model": _structural_cnr(pred["mu"], ref_mask, voxel_um=voxel_um, precomputed=cnr_geom)}
                    calib = arm_calib.get(arm)
                    if calib is None:
                        continue
                    lo, hi, _ = predict_mondrian_interval(pred["mu"], pred["var"], calib)
                    picp90 = float(np.mean((ref >= lo) & (ref <= hi)))
                    del lo, hi
                    unc_fg = evaluate_uncertainty_calibration(pred["mu"], pred["var"], ref, calib=calib.fg, mask=ref_mask)
                    unc_bg = evaluate_uncertainty_calibration(pred["mu"], pred["var"], ref, calib=calib.bg, mask=~ref_mask)
                    unc = {"fg": unc_fg, "bg": unc_bg, "fg_picp": unc_fg["picp"], "bg_picp": unc_bg["picp"], "fg_ece": unc_fg["ece"], "bg_ece": unc_bg["ece"]}
                    cal_mu, cal_var, cal_target = arm_cal_data[arm]
                    coverage = evaluate_coverage_grid(pred["mu"], pred["var"], ref, calibration_pred_mean=cal_mu, calibration_pred_var=cal_var, calibration_target=cal_target)
                    rows.append({"dataset": name, "fold": fold_id, "sample_id": item["sample_id"], "arm": arm, "cnr": arm_cnr, "coverage": coverage, "picp90": picp90, "fg_ece": float(unc["fg_ece"]), "bg_ece": float(unc["bg_ece"]), "fg_picp90": float(unc["fg_picp"]), "bg_picp90": float(unc["bg_picp"]), "uncertainty": unc, "calibration": calib.to_dict()})
                print(
                    f"[{name}] fold {fold_id} test {idx_item}/{len(test_items)} ({item['sample_id']}, shape={tuple(ref.shape)}): {time.perf_counter() - t_vol:.1f}s",
                    flush=True,
                )
        finally:
            for models in arm_models.values():
                for m in models:
                    m.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        fold_rows.extend(rows)
        print(f"[{name}] fold {fold_id} complete in {time.perf_counter() - t_fold:.1f}s", flush=True)
        if rows:
            for arm in sorted({str(r["arm"]) for r in rows}):
                arm_rows = [r for r in rows if r["arm"] == arm]
                _plot_cnr(arm_rows, out_fig_dir / f"{name}_{arm}_cnr.png", f"{name}: vessel CNR, fold {fold['fold']}")
                _plot_coverage(arm_rows[0]["coverage"], out_fig_dir / f"{name}_{arm}_coverage.png", f"{name}: Mondrian coverage, fold {fold['fold']}")
    summaries: dict[str, Any] = {}
    for arm in sorted({str(r["arm"]) for r in fold_rows}):
        ar = [r for r in fold_rows if r["arm"] == arm]
        if ar:
            summaries[arm] = {"n": len(ar), "picp90": float(np.mean([r["picp90"] for r in ar])), "cnr": {k: _mean_dict([r["cnr"][k] for r in ar], ("cnr_vessel_bg", "cnr_vessel_pool")) for k in ("dense", "i0_staggered", "i0_gauss", "model")}}
    return {"dataset": name, "arms": summaries, "rows": fold_rows}


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dryad-runs", type=Path, default=paths["runs"] / "phase1_dryad_3p")
    p.add_argument("--minivess-runs", type=Path, default=paths["runs"] / "phase1_minivess")
    p.add_argument("--dryad-records", type=Path, default=paths["cache"] / "splits/dryad_3pm_records.json")
    p.add_argument("--dryad-split", type=Path, default=paths["cache"] / "splits/dryad_3pm_3fold.json")
    p.add_argument("--minivess-records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    p.add_argument("--minivess-split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    p.add_argument("--out-json", type=Path, default=paths["reports"] / "phase1_cnr_r2_closure.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase1_cnr_r2_closure.md")
    p.add_argument("--fig-dir", type=Path, default=paths["figures"] / "phase1_cnr_r2")
    p.add_argument("--arms", default="unet3d_l1_staggered,ad_recon_staggered_pg")
    p.add_argument("--max-volumes", type=int, default=None)
    p.add_argument("--window-d", type=int, default=None, help="Override inference tile depth to reduce peak memory")
    p.add_argument("--dataset", choices=("all", "dryad", "minivess"), default="all")
    args = p.parse_args(argv)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="phase1_cnr_r2_closure")
    out_json = assert_v2_writable_path(args.out_json)
    out_md = assert_v2_writable_path(args.out_md)
    fig_dir = assert_v2_writable_path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    datasets = []
    if args.dataset in ("all", "dryad") and args.dryad_records.exists() and args.dryad_split.exists():
        datasets.append(evaluate_dataset(name="dryad_3p", records_path=args.dryad_records, split_path=args.dryad_split, runs_dir=args.dryad_runs, device=device, out_fig_dir=fig_dir, arms=arms, max_volumes=args.max_volumes, window_d_override=args.window_d))
    if args.dataset in ("all", "minivess") and args.minivess_records.exists() and args.minivess_split.exists():
        datasets.append(evaluate_dataset(name="minivess", records_path=args.minivess_records, split_path=args.minivess_split, runs_dir=args.minivess_runs, device=device, out_fig_dir=fig_dir, arms=arms, max_volumes=args.max_volumes, window_d_override=args.window_d))
    # Keep CNR/coverage outputs in their own namespace.  The canonical fig3
    # files remain the multi-panel pseudocolor figures and are redrawn by the
    # dedicated Phase 1 plotting scripts after this evaluator completes.
    all_rows = [row for ds in datasets for row in ds.get("rows", [])]
    if all_rows:
        _plot_cnr(all_rows, fig_dir / "fig_phase1_vessel_cnr.png", "Phase 1 reference-anchored vessel CNR")
    result = {"schema": "spur_mpm_v2_phase1_cnr_r2_closure_v1", "zero_retraining": True, "weights_dtype": "float32", "datasets": datasets, "coverage_grid": [1.0, 0.95, 0.90, 0.85, 0.80], "trivial_risk_at_90": "reported by evaluate_coverage_grid"}
    save_json(out_json, result)
    lines = ["# Phase 1 CNR and R2-04/R2-05 closure", "", "Zero retraining; existing frozen checkpoints only. All ROI masks are reference/GT-defined.", ""]
    for ds in datasets:
        lines.append(f"## {ds['dataset']}")
        for arm, row in ds["arms"].items():
            arm_rows = [r for r in ds.get("rows", []) if r.get("arm") == arm]
            mean_metric = lambda key: float(np.nanmean([float(r.get(key, np.nan)) for r in arm_rows])) if arm_rows else float("nan")
            lines.append(
                f"- `{arm}`: n={row['n']}, PICP@90={row['picp90']:.4f}, "
                f"FG-PICP@90={mean_metric('fg_picp90'):.4f}, BG-PICP@90={mean_metric('bg_picp90'):.4f}, "
                f"FG-ECE={mean_metric('fg_ece'):.4f}, BG-ECE={mean_metric('bg_ece'):.4f}"
            )
            for k, vals in row["cnr"].items():
                lines.append(f"  - {k}: vessel-bg={vals['cnr_vessel_bg']:.4f}±{vals['cnr_vessel_bg_std']:.4f}; vessel-pool={vals['cnr_vessel_pool']:.4f}±{vals['cnr_vessel_pool_std']:.4f}")
            # Preserve the depth-stratified CNR already computed in JSON, rather
            # than replacing it with a pooled statistic in the human report.
            strata: dict[str, list[float]] = {}
            for sample in arm_rows:
                for stratum, value in sample["cnr"]["model"].get("depth_strata", {}).items():
                    v = float(value.get("cnr_vessel_bg", np.nan))
                    if np.isfinite(v):
                        strata.setdefault(stratum, []).append(v)
            if strata:
                lines.append("  - model depth-strata vessel-bg: " + "; ".join(
                    f"{s}={float(np.mean(vs)):.4f}±{float(np.std(vs)):.4f}" for s, vs in sorted(strata.items())
                ))
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Keep the two canonical Phase 1 reports explicit about the R2 closure
    # semantics instead of silently replacing their R1 metrics.
    for report_name in ("phase1_dryad_3p_results.md", "phase1_minivess_results.md"):
        report_path = assert_v2_writable_path(paths["reports"] / report_name)
        existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
        marker = "## R2-04/R2-05 closure addendum"
        if marker not in existing:
            report_path.write_text(
                existing.rstrip() + "\n\n" + marker + "\n\n"
                "This addendum is a zero-retraining post-processing evaluation. "
                "Vessel CNR is reported for the expert/reference-defined ROI and is always paired with `Dense Ref` and `I0 + opt Gauss`; no predicted output is used for ROI selection. "
                "Conformal FG/BG membership is defined by reconstructed mean $\\hat\\mu$ and is reported separately from GT-stratified diagnostics. "
                "Coverage is evaluated on the complete 100/95/90/85/80% grid, including `trivial_risk_at_90`.\n",
                encoding="utf-8",
            )
    print(f"Wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
