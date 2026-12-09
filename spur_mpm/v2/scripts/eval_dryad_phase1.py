"""Phase 1 Dryad 3P Full 3-Fold Evaluator (I0, I0+Gauss, UNet-L1, AD-Recon-Struct, Ablations, U-Calib Ensemble).

Strictly evaluates every model arm on each fold's COMPLETELY UNSEEN test mouse (M1, M2, M3):
- Normalization stats loaded from training checkpoint (fitted strictly on train mouse).
- Gaussian null baseline sigma fitted strictly on each fold's independent validation mouse.
- U-Calib Split Conformal + Variance Scaling fitted strictly on each fold's independent validation mouse.
- Full-volume overlap-tiled inference along Z with preserved global z0 phase alignment.
- Reports full-volume & missing-only PSNR/SSIM/HF-GC, reference-anchored 3D Dice/clDice/Skeleton P&R/Betti,
  depth-stratified curves (0-300 / 300-600 / 600-900 um), and U-Calib (PICP@90%, ECE, Spearman rho, AURC).

Usage:
    CUDA_VISIBLE_DEVICES=3 python -m spur_mpm.v2.scripts.eval_dryad_phase1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from skimage.filters import sato, threshold_otsu

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.splits import verify_split_no_leakage
from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_ensemble_axis0, infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.image import evaluate_image_metrics
from spur_mpm.v2.metrics.topology import (
    _skel,
    betti_numbers,
    depth_stratified_metrics,
    evaluate_mask_topology,
    mean_radius_um,
)
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    fit_gaussian_null_sigma,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.uncertainty.calibration import evaluate_uncertainty_calibration, fit_split_conformal


# Canonical Phase 1 Dryad 3P arms (naming matches launch_dryad_phase1.py)
SINGLE_ARMS = [
    ("unet3d_l1_static", "static", "unet3d_l1"),
    ("unet3d_l1_staggered", "staggered_yz", "unet3d_l1"),
    ("ad_recon_static_pg", "static", "ad_recon_struct"),
    ("ad_recon_staggered_pg", "staggered_yz", "ad_recon_struct"),
    ("ad_recon_staggered_hard", "staggered_yz", "ad_recon_struct"),
    ("ad_recon_staggered_none", "staggered_yz", "ad_recon_struct"),
]


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_v2_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    # Keep weights in FP32; infer_tiled_axis0 controls autocast around model calls.
    model.float().eval()
    return model, ck


def _mean_metrics(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(float(r[k]))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
        out[f"{k}_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
    return out


def _aggregate_depth(vol_evals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_bin: dict[str, list[dict[str, float]]] = {}
    for ev in vol_evals:
        for row in ev.get("model_depth_profile", []):
            lo = row.get("z_lo_um", row.get("depth_lo_um", 0))
            hi = row.get("z_hi_um", row.get("depth_hi_um", 0))
            key = f"{int(lo)}-{int(hi)}"
            by_bin.setdefault(key, []).append(row)
    out = []
    for k in sorted(by_bin.keys(), key=lambda s: int(s.split("-")[0])):
        rows = by_bin[k]
        out.append(
            {
                "depth_um": k,
                "n_vols": len(rows),
                "psnr_missing": float(np.mean([r["psnr_missing"] for r in rows])),
                "psnr_full": float(np.mean([r["psnr_full"] for r in rows])),
                "ssim": float(np.mean([r["ssim"] for r in rows])),
                "hf_gc": float(np.mean([r.get("hf_gc_missing", r.get("hf_gc_full", float("nan"))) for r in rows])),
                "dice": float(np.mean([r["dice"] for r in rows])),
                "cldice": float(np.mean([r.get("cldice", r.get("cl_dice", float("nan"))) for r in rows])),
                "skel_recall": float(np.mean([r["skel_recall"] for r in rows])),
                "skel_precision": float(np.mean([r["skel_precision"] for r in rows])),
            }
        )
    return out


def _sato_3d(vol: np.ndarray, sigmas: tuple[float, ...] = (1.0, 2.0, 3.0)) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=min(16, vol.shape[0])) as ex:
        slices = list(ex.map(lambda z: sato(vol[z], sigmas=sigmas, black_ridges=False).astype(np.float32), range(vol.shape[0])))
    return np.stack(slices, axis=0)


def _build_ref_cache(ref_vol: np.ndarray, voxel_um: tuple[float, float, float]) -> dict[str, Any]:
    rr = _sato_3d(ref_vol)
    thrs = np.full(ref_vol.shape[0], np.inf, dtype=np.float32)
    gm = np.zeros(ref_vol.shape, dtype=bool)
    for z in range(ref_vol.shape[0]):
        if np.ptp(rr[z]) > 1e-8:
            t = float(threshold_otsu(rr[z]))
            thrs[z] = t
            gm[z] = rr[z] > t
    sg = _skel(gm)
    bg = betti_numbers(gm)
    rg = mean_radius_um(gm, voxel_um=voxel_um, skel=sg)
    return {"thrs": thrs, "gm": gm, "skel": sg, "betti": bg, "radius_um": rg}


def _eval_pred_fast(
    pred_mu: np.ndarray,
    pred_var: np.ndarray | None,
    ref_vol: np.ndarray,
    obs_mask: np.ndarray,
    ref_cache: dict[str, Any],
    *,
    voxel_um: tuple[float, float, float],
    calib=None,
    include_depth_profile: bool = False,
) -> dict[str, Any]:
    m_dict = evaluate_image_metrics(pred_mu, ref_vol, obs_mask=obs_mask, data_range=1.0)
    pp = _sato_3d(pred_mu)
    pm = pp > ref_cache["thrs"][:, None, None]
    m_dict.update(
        evaluate_mask_topology(
            pm,
            ref_cache["gm"],
            voxel_um=voxel_um,
            gt_cache=ref_cache,
            compute_radius=True,
        )
    )
    out: dict[str, Any] = {"model": m_dict}
    if include_depth_profile:
        out["model_depth_profile"] = depth_stratified_metrics(
            pred_mu,
            ref_vol,
            obs_mask=obs_mask,
            pred_mask=pm,
            gt_mask=ref_cache["gm"],
            z_step_um=voxel_um[0],
            voxel_um=voxel_um,
            data_range=1.0,
        )
    if pred_var is not None:
        miss = ~np.asarray(obs_mask, dtype=bool)
        if miss.any():
            out["uncertainty_missing"] = evaluate_uncertainty_calibration(
                pred_mu,
                pred_var,
                ref_vol,
                calib=calib,
                mask=miss,
                fg_mask=ref_cache["gm"],
                fg_dilate_px=2,
                patch_size=8,
            )
    return out


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_dryad_3p")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/dryad_3pm_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/dryad_3pm_3fold.json")
    p.add_argument("--out-json", type=Path, default=paths["reports"] / "phase1_dryad_3p_results.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase1_dryad_3p_summary.md")
    p.add_argument("--window-z", type=int, default=32)
    p.add_argument("--overlap-z", type=int, default=8)
    p.add_argument(
        "--update-unc-only",
        action="store_true",
        help="Reuse existing pixel/Sato metrics in --out-json and recompute ONLY R1-02 Gate 3 uncertainty metrics.",
    )
    args = p.parse_args(argv)

    device = resolve_v2_device({"run": {"device": "cuda"}}, purpose="eval_dryad_phase1")
    out_json = assert_v2_writable_path(args.out_json)
    out_md = assert_v2_writable_path(args.out_md)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    verify_split_no_leakage(split, records)
    by_id = {str(r["sample_id"]): r for r in records}

    metric_keys = [
        "psnr_missing",
        "psnr_observed",
        "psnr_full",
        "ssim",
        "hf_gc_missing",
        "hf_gc_full",
        "dice",
        "cldice",
        "skel_precision",
        "skel_recall",
        "skel_f1",
        "delta_beta0",
        "delta_beta1",
        "radius_abs_err_um",
    ]
    unc_keys = [
        "tau",
        "picp",
        "fg_picp",
        "bg_picp",
        "ece",
        "fg_ece",
        "bg_ece",
        "nll",
        "spearman_rho",
        "patch_spearman_rho",
        "fg_spearman_rho",
        "fg_patch_spearman_rho",
        "aurc",
        "e_aurc",
        "risk_at_100",
        "risk_at_90",
        "risk_at_80",
        "trivial_aurc",
        "trivial_risk_at_80",
        "aurc_vs_random_pct",
        "aurc_vs_trivial_pct",
        "fg_aurc",
        "fg_e_aurc",
        "fg_risk_at_100",
        "fg_risk_at_90",
        "fg_risk_at_80",
        "fg_trivial_aurc",
        "fg_trivial_risk_at_80",
        "fg_aurc_vs_random_pct",
        "fg_aurc_vs_trivial_pct",
        "bg_aurc",
    ]

    # Cache normalized fold data & fitted Gaussian null sigmas per (fold, pattern)
    fold_cache: dict[tuple[int, str], dict[str, Any]] = {}
    ref_topo_cache: dict[tuple[int, str], dict[str, Any]] = {}

    def _get_ref_cache(fold_idx: int, it: dict[str, Any]) -> dict[str, Any]:
        rk = (fold_idx, str(it["sample_id"]))
        if rk not in ref_topo_cache:
            ref_topo_cache[rk] = _build_ref_cache(it["image"], it["voxel_um"])
        return ref_topo_cache[rk]

    def _get_fold_bundle(fold_idx: int, pattern: str) -> dict[str, Any]:
        key = (fold_idx, pattern)
        if key in fold_cache:
            return fold_cache[key]
        t_b = time.monotonic()
        fold = {int(f["fold"]): f for f in split["folds"]}[fold_idx]
        train_recs = [by_id[s] for s in fold["train"]]
        val_recs = [by_id[s] for s in fold["val"]]
        test_recs = [by_id[s] for s in fold["test"]]

        _, norm_stats = load_struct_records(train_recs, norm_stats=None)
        val_items, _ = load_struct_records(val_recs, norm_stats=norm_stats)
        test_items, _ = load_struct_records(test_recs, norm_stats=norm_stats)

        spec = SamplingSpecV2(axes="ZYX", pattern=pattern, ky=2, kz=2)
        val_i0s, val_refs, val_masks = [], [], []
        for it in val_items:
            v = it["image"]
            m = generate_mask(v.shape, spec)
            i0 = interpolate_sparse(apply_mask(v, m), m, axes="ZYX")
            val_i0s.append(i0)
            val_refs.append(v)
            val_masks.append(m)
        g_fit = fit_gaussian_null_sigma(val_i0s, val_refs, mask_list=val_masks)
        best_sigma = tuple(float(s) for s in g_fit["sigma"])
        best_val_psnr = float(g_fit["val_psnr"])
        # Warm reference topology cache for test items once per fold
        with ThreadPoolExecutor(max_workers=len(test_items)) as ex:
            list(ex.map(lambda it: _get_ref_cache(fold_idx, it), test_items))
        print(f"  [bundle f{fold_idx}/{pattern}] ready in {time.monotonic()-t_b:.1f}s (gauss_sigma={best_sigma})", flush=True)
        bundle = {
            "fold": fold,
            "norm_stats": norm_stats,
            "spec": spec,
            "val_items": val_items,
            "test_items": test_items,
            "gauss_sigma": best_sigma,
            "gauss_val_psnr_missing": best_val_psnr,
        }
        fold_cache[key] = bundle
        return bundle

    # Fast path: reuse existing pixel/Sato metrics in out_json and recompute ONLY R1-02 uncertainty metrics
    if args.update_unc_only and out_json.exists():
        print("[eval] --update-unc-only: reusing existing pixel/Sato metrics and recomputing R1-02 Gate 3 uncertainty...", flush=True)
        existing = json.loads(out_json.read_text(encoding="utf-8"))
        arms_ex = existing["arms"]

        # Load test items & ref_cache["gm"] per fold (fast Sato mask only, no Betti/skel)
        fg_cache: dict[tuple[int, str], np.ndarray] = {}
        fold_items: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        for f_idx in (0, 1, 2):
            fold = {int(f["fold"]): f for f in split["folds"]}[f_idx]
            _, norm_stats = load_struct_records([by_id[s] for s in fold["train"]], norm_stats=None)
            val_items, _ = load_struct_records([by_id[s] for s in fold["val"]], norm_stats=norm_stats)
            test_items, _ = load_struct_records([by_id[s] for s in fold["test"]], norm_stats=norm_stats)
            fold_items[f_idx] = (val_items, test_items)
            for it in test_items:
                rr = _sato_3d(it["image"])
                gm = np.zeros(it["image"].shape, dtype=bool)
                for z in range(it["image"].shape[0]):
                    if np.ptp(rr[z]) > 1e-8:
                        gm[z] = rr[z] > float(threshold_otsu(rr[z]))
                fg_cache[(f_idx, str(it["sample_id"]))] = gm

        for arm_name, pattern, _mname in SINGLE_ARMS:
            if arm_name not in arms_ex:
                continue
            spec = SamplingSpecV2(axes="ZYX", pattern=pattern, ky=2, kz=2)
            u_fold_rows = []
            for frow in arms_ex[arm_name]["folds"]:
                f_idx = int(frow["fold"])
                val_items, test_items = fold_items[f_idx]
                ckpt = Path(frow["ckpt"])
                model, ck = _load_model_from_ckpt(ckpt, device)
                calib = None
                if ck["config"]["model"]["name"] == "ad_recon_struct":
                    vm, vv, vr, vmiss = [], [], [], []
                    for it in val_items:
                        r = infer_tiled_axis0(model, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
                        vm.append(r["mu"].ravel()[::16]); vv.append(r["var"].ravel()[::16])
                        vr.append(it["image"].ravel()[::16]); vmiss.append((~r["mask"]).ravel()[::16])
                    calib = fit_split_conformal(np.concatenate(vm), np.concatenate(vv), np.concatenate(vr), alpha=0.10, mask=np.concatenate(vmiss), fit_tau=True)
                    frow["conformal_calib"] = calib.to_dict()
                v_uncs = []
                for it in test_items:
                    r = infer_tiled_axis0(model, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
                    v_uncs.append(
                        evaluate_uncertainty_calibration(
                            r["mu"], r["var"], it["image"], calib=calib, mask=(~r["mask"]),
                            fg_mask=fg_cache[(f_idx, str(it["sample_id"]))], fg_dilate_px=2, patch_size=8,
                        )
                    )
                del model; torch.cuda.empty_cache()
                frow["uncertainty_missing"] = _mean_metrics(v_uncs, unc_keys)
                u_fold_rows.append(frow["uncertainty_missing"])
            arms_ex[arm_name]["uncertainty_missing_3fold"] = _mean_metrics(u_fold_rows, unc_keys)
            u3 = arms_ex[arm_name]["uncertainty_missing_3fold"]
            print(f"  [unc {arm_name}] PICP={u3['picp']:.3f} (FG={u3['fg_picp']:.3f}, BG={u3['bg_picp']:.3f}) | Patchρ={u3['patch_spearman_rho']:.3f} | FG AURC vs triv={u3['fg_aurc_vs_trivial_pct']:+.1f}%", flush=True)

        # Ensemble arm
        if "ad_recon_staggered_pg_ens3" in arms_ex:
            spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
            u_ens = []
            for frow in arms_ex["ad_recon_staggered_pg_ens3"]["folds"]:
                f_idx = int(frow["fold"])
                val_items, test_items = fold_items[f_idx]
                ckpts = [
                    (args.runs_dir / f"ad_recon_staggered_pg__f{f_idx}__s{s}" / "best.pt")
                    for s in (0, 1, 2)
                ]
                def _infer_ens_seq(items):
                    pm = [[] for _ in items]; pv = [[] for _ in items]; msks = [None] * len(items)
                    for c in ckpts:
                        m, _ = _load_model_from_ckpt(c, device)
                        for ii, it in enumerate(items):
                            r = infer_tiled_axis0(m, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
                            pm[ii].append(r["mu"]); pv[ii].append(r["var"]); msks[ii] = r["mask"]
                        del m; torch.cuda.empty_cache()
                    from spur_mpm.v2.uncertainty.ensemble import aggregate_deep_ensemble
                    return [(it, {**aggregate_deep_ensemble(pm[ii], pv[ii]), "mask": msks[ii]}) for ii, it in enumerate(items)]
                vr_l = _infer_ens_seq(val_items)
                calib = fit_split_conformal(
                    np.concatenate([r["mean"].ravel()[::16] for _, r in vr_l]),
                    np.concatenate([r["var_total"].ravel()[::16] for _, r in vr_l]),
                    np.concatenate([it["image"].ravel()[::16] for it, _ in vr_l]),
                    alpha=0.10, mask=np.concatenate([(~r["mask"]).ravel()[::16] for _, r in vr_l]), fit_tau=True,
                )
                frow["conformal_calib"] = calib.to_dict()
                tr_l = _infer_ens_seq(test_items)
                v_uncs = [
                    evaluate_uncertainty_calibration(
                        r["mean"], r["var_total"], it["image"], calib=calib, mask=(~r["mask"]),
                        fg_mask=fg_cache[(f_idx, str(it["sample_id"]))], fg_dilate_px=2, patch_size=8,
                    )
                    for it, r in tr_l
                ]
                frow["uncertainty_missing"] = _mean_metrics(v_uncs, unc_keys)
                u_ens.append(frow["uncertainty_missing"])
            arms_ex["ad_recon_staggered_pg_ens3"]["uncertainty_missing_3fold"] = _mean_metrics(u_ens, unc_keys)
            u3 = arms_ex["ad_recon_staggered_pg_ens3"]["uncertainty_missing_3fold"]
            print(f"  [unc ens3] PICP={u3['picp']:.3f} (FG={u3['fg_picp']:.3f}, BG={u3['bg_picp']:.3f}) | Patchρ={u3['patch_spearman_rho']:.3f} | FG AURC vs triv={u3['fg_aurc_vs_trivial_pct']:+.1f}%", flush=True)

        existing["generated_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(out_json, existing)
        print(f"Updated R1-02 uncertainty metrics in {out_json}")
        return 0

    # 1. Analytic null baselines (I0 and I0 + opt Gaussian) for both static and staggered_yz across all 3 folds
    all_arms_results: dict[str, Any] = {}
    for pattern in ("static", "staggered_yz"):
        i0_fold_rows, gauss_fold_rows = [], []
        print(f"[eval] Evaluating analytic baselines ({pattern})...", flush=True)
        for f_idx in (0, 1, 2):
            b = _get_fold_bundle(f_idx, pattern)
            spec = b["spec"]
            t_f = time.monotonic()

            def _eval_base_vol(it: dict[str, Any]):
                v = it["image"]
                m = generate_mask(v.shape, spec)
                i0 = interpolate_sparse(apply_mask(v, m), m, axes="ZYX")
                g_vol = gaussian_smooth_baseline(i0, b["gauss_sigma"])
                rc = _get_ref_cache(f_idx, it)
                ev_i0 = _eval_pred_fast(i0, None, v, m, rc, voxel_um=it["voxel_um"])
                ev_g = _eval_pred_fast(g_vol, None, v, m, rc, voxel_um=it["voxel_um"])
                return ev_i0["model"], ev_g["model"]

            with ThreadPoolExecutor(max_workers=len(b["test_items"])) as ex:
                pairs = list(ex.map(_eval_base_vol, b["test_items"]))
            i0_vols = [p[0] for p in pairs]
            g_vols = [p[1] for p in pairs]
            i0_fold_rows.append({"fold": f_idx, "test_groups": b["fold"]["test_groups"], **_mean_metrics(i0_vols, metric_keys)})
            gauss_fold_rows.append(
                {
                    "fold": f_idx,
                    "test_groups": b["fold"]["test_groups"],
                    "gauss_sigma": list(b["gauss_sigma"]),
                    **_mean_metrics(g_vols, metric_keys),
                }
            )
            print(f"  [{pattern} baselines f{f_idx}] done in {time.monotonic()-t_f:.1f}s", flush=True)
        all_arms_results[f"I0_{pattern}"] = {
            "pattern": pattern,
            "folds": i0_fold_rows,
            "summary_3fold": _mean_metrics(i0_fold_rows, metric_keys),
        }
        all_arms_results[f"I0_gauss_{pattern}"] = {
            "pattern": pattern,
            "folds": gauss_fold_rows,
            "summary_3fold": _mean_metrics(gauss_fold_rows, metric_keys),
        }

    # 2. Evaluate all available trained single-seed arms (seed 0) across folds
    for arm_name, pattern, _model_name in SINGLE_ARMS:
        print(f"[eval] Evaluating arm: {arm_name} ({pattern})...", flush=True)
        fold_rows = []
        all_vol_evals = []
        for f_idx in (0, 1, 2):
            run_dir = args.runs_dir / f"{arm_name}__f{f_idx}__s0"
            ckpt = run_dir / "best.pt"
            if not ckpt.exists():
                ckpt = run_dir / "last.pt"
            if not ckpt.exists():
                continue

            t_f = time.monotonic()
            model, ck = _load_model_from_ckpt(ckpt, device)
            b = _get_fold_bundle(f_idx, pattern)
            spec = b["spec"]

            # Fit U-Calib Split Conformal strictly on independent validation mouse if probabilistic
            calib = None
            if ck["config"]["model"]["name"] == "ad_recon_struct":
                val_mus, val_vars, val_refs, val_miss = [], [], [], []
                for it in b["val_items"]:
                    res = infer_tiled_axis0(
                        model, it["image"], spec, device,
                        window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"],
                    )
                    val_mus.append(res["mu"])
                    val_vars.append(res["var"])
                    val_refs.append(it["image"])
                    val_miss.append(~res["mask"])
                calib = fit_split_conformal(
                    np.concatenate([x.ravel() for x in val_mus]),
                    np.concatenate([x.ravel() for x in val_vars]),
                    np.concatenate([x.ravel() for x in val_refs]),
                    alpha=0.10,
                    mask=np.concatenate([x.ravel() for x in val_miss]),
                    fit_tau=True,
                )

            # GPU inference sequentially, then CPU topology evaluation in parallel
            preds = []
            for it in b["test_items"]:
                res = infer_tiled_axis0(
                    model, it["image"], spec, device,
                    window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"],
                )
                preds.append((it, res))

            def _eval_arm_vol(pair):
                it, res = pair
                rc = _get_ref_cache(f_idx, it)
                return _eval_pred_fast(
                    res["mu"],
                    res["var"],
                    it["image"],
                    res["mask"],
                    rc,
                    voxel_um=it["voxel_um"],
                    calib=calib,
                    include_depth_profile=(arm_name == "ad_recon_staggered_pg"),
                )

            with ThreadPoolExecutor(max_workers=len(preds)) as ex:
                evs = list(ex.map(_eval_arm_vol, preds))

            vol_metrics = [ev["model"] for ev in evs]
            vol_unc = [ev["uncertainty_missing"] for ev in evs if "uncertainty_missing" in ev]
            all_vol_evals.extend(evs)

            row = {
                "fold": f_idx,
                "test_groups": b["fold"]["test_groups"],
                "ckpt": str(ckpt),
                "pg_calibration": ck["config"].get("resolved", {}).get("pg_auto_calibration"),
                **_mean_metrics(vol_metrics, metric_keys),
            }
            if vol_unc:
                row["uncertainty_missing"] = _mean_metrics(vol_unc, unc_keys)
            if calib is not None:
                row["conformal_calib"] = calib.to_dict()
            fold_rows.append(row)
            print(f"  [{arm_name} f{f_idx}] miss_psnr={row['psnr_missing']:.3f} dB, cldice={row['cldice']:.4f} ({time.monotonic()-t_f:.1f}s)", flush=True)

        if fold_rows:
            entry: dict[str, Any] = {
                "pattern": pattern,
                "n_folds_completed": len(fold_rows),
                "folds": fold_rows,
                "summary_3fold": _mean_metrics(fold_rows, metric_keys),
                "depth_profile": _aggregate_depth(all_vol_evals),
            }
            unc_rows = [r["uncertainty_missing"] for r in fold_rows if "uncertainty_missing" in r]
            if unc_rows:
                entry["uncertainty_missing_3fold"] = _mean_metrics(unc_rows, unc_keys)
            all_arms_results[arm_name] = entry

    # 3. Evaluate M=3 Deep Ensemble U-Calib for SPUR-v2 Full (ad_recon_staggered_pg, seeds 0,1,2)
    print("[eval] Evaluating M=3 Deep Ensemble (ad_recon_staggered_pg_ens3)...", flush=True)
    ens_fold_rows = []
    ens_vol_evals = []
    for f_idx in (0, 1, 2):
        ckpts = []
        for s in (0, 1, 2):
            d = args.runs_dir / f"ad_recon_staggered_pg__f{f_idx}__s{s}"
            c = d / "best.pt" if (d / "best.pt").exists() else (d / "last.pt")
            if c.exists():
                ckpts.append(c)
        if len(ckpts) < 2:
            continue
        t_f = time.monotonic()
        models = [_load_model_from_ckpt(c, device)[0] for c in ckpts]
        b = _get_fold_bundle(f_idx, "staggered_yz")
        spec = b["spec"]

        val_mus, val_vars, val_refs, val_miss = [], [], [], []
        for it in b["val_items"]:
            res = infer_ensemble_axis0(
                models, it["image"], spec, device,
                window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"],
            )
            val_mus.append(res["mu"])
            val_vars.append(res["var"])
            val_refs.append(it["image"])
            val_miss.append(~res["mask"])
        calib = fit_split_conformal(
            np.concatenate([x.ravel() for x in val_mus]),
            np.concatenate([x.ravel() for x in val_vars]),
            np.concatenate([x.ravel() for x in val_refs]),
            alpha=0.10,
            mask=np.concatenate([x.ravel() for x in val_miss]),
            fit_tau=True,
        )

        preds = []
        for it in b["test_items"]:
            res = infer_ensemble_axis0(
                models, it["image"], spec, device,
                window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"],
            )
            preds.append((it, res))

        def _eval_ens_vol(pair):
            it, res = pair
            rc = _get_ref_cache(f_idx, it)
            return _eval_pred_fast(
                res["mu"],
                res["var"],
                it["image"],
                res["mask"],
                rc,
                voxel_um=it["voxel_um"],
                calib=calib,
                include_depth_profile=True,
            )

        with ThreadPoolExecutor(max_workers=len(preds)) as ex:
            evs = list(ex.map(_eval_ens_vol, preds))

        vol_metrics = [ev["model"] for ev in evs]
        vol_unc = [ev["uncertainty_missing"] for ev in evs]
        ens_vol_evals.extend(evs)

        erow = {
            "fold": f_idx,
            "n_members": len(models),
            "test_groups": b["fold"]["test_groups"],
            **_mean_metrics(vol_metrics, metric_keys),
            "uncertainty_missing": _mean_metrics(vol_unc, unc_keys),
            "conformal_calib": calib.to_dict(),
        }
        ens_fold_rows.append(erow)
        print(f"  [ens3 f{f_idx}] miss_psnr={erow['psnr_missing']:.3f} dB, cldice={erow['cldice']:.4f}, picp={erow['uncertainty_missing']['picp']:.3f} ({time.monotonic()-t_f:.1f}s)", flush=True)

    if ens_fold_rows:
        all_arms_results["ad_recon_staggered_pg_ens3"] = {
            "pattern": "staggered_yz",
            "n_folds_completed": len(ens_fold_rows),
            "folds": ens_fold_rows,
            "summary_3fold": _mean_metrics(ens_fold_rows, metric_keys),
            "uncertainty_missing_3fold": _mean_metrics([r["uncertainty_missing"] for r in ens_fold_rows], unc_keys),
            "depth_profile": _aggregate_depth(ens_vol_evals),
        }

    payload = {
        "schema": "spur_mpm_v2_phase1_dryad_3p_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "arms": all_arms_results,
    }
    save_json(out_json, payload)

    # Render concise Markdown report
    md_lines = [
        "# SPUR-MPM v2 Phase 1 Dryad 3P (Full 3-Fold Leave-One-Mouse-Out) Results",
        "",
        f"Generated UTC: `{payload['generated_utc']}`",
        "",
        "## 1. Main 3-Fold Comparison (Unseen Test Mouse M1 / M2 / M3)",
        "",
        "| Method / Arm | Sampling (25%) | Missing PSNR (dB) | Full PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in all_arms_results.items():
        s = info["summary_3fold"]
        md_lines.append(
            f"| {name} | {info['pattern']} | "
            f"**{s['psnr_missing']:.3f}** ± {s['psnr_missing_std']:.3f} | "
            f"{s['psnr_full']:.3f} | {s['ssim']:.4f} | {s.get('hf_gc_missing', s.get('hf_gc_full', float('nan'))):.4f} | "
            f"{s['dice']:.4f} | {s['cldice']:.4f} | {s['skel_precision']:.4f} | {s['skel_recall']:.4f} |"
        )

    # Uncertainty table if present
    unc_arms = [(k, v) for k, v in all_arms_results.items() if "uncertainty_missing_3fold" in v]
    if unc_arms:
        md_lines += [
            "",
            "## 2. U-Calib Uncertainty Calibration (Missing Voxels, Split Conformal on Independent Val Mouse)",
            "",
            "| Method | PICP@90% (Calib) | ECE | NLL | Spearman $\\rho$ | AURC (e-AURC) | Risk@100% → @80% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, info in unc_arms:
            u = info["uncertainty_missing_3fold"]
            md_lines.append(
                f"| {name} | **{u['picp']:.3f}** | "
                f"{u['ece']:.4f} | {u['nll']:.4f} | "
                f"**{u['spearman_rho']:.3f}** | {u['aurc']:.5f} ({u['e_aurc']:.5f}) | "
                f"{u['risk_at_100']:.5f} → {u['risk_at_80']:.5f} |"
            )

    # Depth-stratified table for best full arm
    best_arm = "ad_recon_staggered_pg_ens3" if "ad_recon_staggered_pg_ens3" in all_arms_results else "ad_recon_staggered_pg"
    if best_arm in all_arms_results and all_arms_results[best_arm].get("depth_profile"):
        md_lines += [
            "",
            f"## 3. Depth-Stratified Performance (`{best_arm}`, 3-Fold Mean)",
            "",
            "| Depth (µm) | Missing PSNR (dB) | Full PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in all_arms_results[best_arm]["depth_profile"]:
            md_lines.append(
                f"| {row['depth_um']} | {row['psnr_missing']:.3f} | {row['psnr_full']:.3f} | "
                f"{row['ssim']:.4f} | {row['hf_gc']:.4f} | {row['dice']:.4f} | {row['cldice']:.4f} | {row['skel_recall']:.4f} |"
            )

    md_text = "\n".join(md_lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Saved: {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
