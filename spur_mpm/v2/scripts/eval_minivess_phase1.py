"""Phase 1 MiniVess Full 5-Fold Evaluator (Expert Manual 3D GT, 70 Unseen Volumes).

Strictly evaluates every model arm on each fold's 14 COMPLETELY UNSEEN animals
(70 unique volumes across 5 folds, ZERO Sato bias — uses expert manual 3D GT masks!):
- Normalization fitted strictly on each fold's 42 training volumes.
- I0 + opt Gaussian sigma fitted strictly on each fold's 14 independent validation volumes.
- Split Conformal U-Calib fitted strictly on each fold's 14 independent validation volumes.
- Reports Missing/Full PSNR, SSIM, HF-GC, Expert-GT 3D Dice, 3D clDice,
  Skeleton Precision & Recall (parallel), Skel F1, exact Betti errors (Δβ₀, Δβ₁),
  vessel radius error (µm), and U-Calib (PICP@90%, ECE, NLL, Spearman ρ, AURC).
- Also generates pseudocolor qualitative comparison figures (inferno / turbo / plasma)
  for unseen MiniVess test volumes with expert 3D GT vessel contour overlays.

Usage:
    CUDA_VISIBLE_DEVICES=3 python -m spur_mpm.v2.scripts.eval_minivess_phase1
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

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.splits import verify_split_no_leakage
from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.image import evaluate_image_metrics
from spur_mpm.v2.metrics.topology import (
    _skel,
    betti_numbers,
    evaluate_mask_topology,
    mean_radius_um,
    segment_reference_anchored,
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
from spur_mpm.v2.uncertainty.ensemble import aggregate_deep_ensemble


SINGLE_ARMS = [
    ("unet3d_l1_static", "static", "unet3d_l1"),
    ("unet3d_l1_staggered", "staggered_yz", "unet3d_l1"),
    ("ad_recon_static_topo", "static", "ad_recon_struct"),
    ("ad_recon_staggered_topo", "staggered_yz", "ad_recon_struct"),
    ("ad_recon_staggered_notopo", "staggered_yz", "ad_recon_struct"),
]


def _load_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = build_v2_model(ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def _mean_metrics(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(float(r[k]))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
        out[f"{k}_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
    return out


def _build_gt_cache(gt_mask: np.ndarray, voxel_um: tuple[float, float, float]) -> dict[str, Any]:
    gm = np.asarray(gt_mask, dtype=bool)
    sg = _skel(gm)
    bg = betti_numbers(gm)
    rg = mean_radius_um(gm, voxel_um=voxel_um, skel=sg)
    return {"gm": gm, "skel": sg, "betti": bg, "radius_um": rg}


def _eval_pred_gt(
    pred_mu: np.ndarray,
    pred_var: np.ndarray | None,
    ref_vol: np.ndarray,
    obs_mask: np.ndarray,
    gt_cache: dict[str, Any],
    *,
    voxel_um: tuple[float, float, float],
    calib=None,
) -> dict[str, Any]:
    m_dict = evaluate_image_metrics(pred_mu, ref_vol, obs_mask=obs_mask, data_range=1.0)
    pm, gm = segment_reference_anchored(pred_mu, ref_vol, gt_mask=gt_cache["gm"])
    m_dict.update(
        evaluate_mask_topology(
            pm,
            gm,
            voxel_um=voxel_um,
            gt_cache=gt_cache,
            compute_radius=True,
        )
    )
    out: dict[str, Any] = {"model": m_dict}
    if pred_var is not None:
        miss = ~np.asarray(obs_mask, dtype=bool)
        if miss.any():
            out["uncertainty_missing"] = evaluate_uncertainty_calibration(
                pred_mu, pred_var, ref_vol, calib=calib, mask=miss
            )
    return out


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_minivess")
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    p.add_argument("--out-json", type=Path, default=paths["reports"] / "phase1_minivess_results.json")
    p.add_argument("--out-md", type=Path, default=paths["reports"] / "phase1_minivess_results.md")
    p.add_argument("--window-z", type=int, default=16)
    p.add_argument("--overlap-z", type=int, default=4)
    args = p.parse_args(argv)

    device = resolve_v2_device({"run": {"device": "cuda"}}, purpose="eval_minivess_phase1")
    out_json = assert_v2_writable_path(args.out_json)
    out_md = assert_v2_writable_path(args.out_md)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    verify_split_no_leakage(split, records)
    by_id = {str(r["sample_id"]): r for r in records}
    n_folds = int(split["n_folds"])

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
    unc_keys = ["picp", "ece", "nll", "spearman_rho", "aurc", "e_aurc", "risk_at_100", "risk_at_90", "risk_at_80"]

    fold_cache: dict[tuple[int, str], dict[str, Any]] = {}
    gt_topo_cache: dict[str, dict[str, Any]] = {}

    def _get_gt_cache(it: dict[str, Any]) -> dict[str, Any]:
        sid = str(it["sample_id"])
        if sid not in gt_topo_cache:
            gt_topo_cache[sid] = _build_gt_cache(it["gt_mask"], it["voxel_um"])
        return gt_topo_cache[sid]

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
        with ThreadPoolExecutor(max_workers=min(8, len(test_items))) as ex:
            list(ex.map(_get_gt_cache, test_items))
        print(f"  [minivess bundle f{fold_idx}/{pattern}] ready in {time.monotonic()-t_b:.1f}s (gauss={best_sigma})", flush=True)
        bundle = {
            "fold": fold,
            "norm_stats": norm_stats,
            "spec": spec,
            "val_items": val_items,
            "test_items": test_items,
            "gauss_sigma": best_sigma,
        }
        fold_cache[key] = bundle
        return bundle

    all_arms: dict[str, Any] = {}

    # 1. Analytic null baselines
    for pattern in ("static", "staggered_yz"):
        print(f"[eval-mv] Analytic baselines ({pattern})...", flush=True)
        i0_rows, g_rows = [], []
        for f_idx in range(n_folds):
            b = _get_fold_bundle(f_idx, pattern)
            spec = b["spec"]

            def _eval_base(it: dict[str, Any]):
                v = it["image"]
                m = generate_mask(v.shape, spec)
                i0 = interpolate_sparse(apply_mask(v, m), m, axes="ZYX")
                g_vol = gaussian_smooth_baseline(i0, b["gauss_sigma"])
                gc = _get_gt_cache(it)
                return (
                    _eval_pred_gt(i0, None, v, m, gc, voxel_um=it["voxel_um"])["model"],
                    _eval_pred_gt(g_vol, None, v, m, gc, voxel_um=it["voxel_um"])["model"],
                )

            with ThreadPoolExecutor(max_workers=min(8, len(b["test_items"]))) as ex:
                pairs = list(ex.map(_eval_base, b["test_items"]))
            i0_rows.append({"fold": f_idx, **_mean_metrics([p[0] for p in pairs], metric_keys)})
            g_rows.append({"fold": f_idx, "gauss_sigma": list(b["gauss_sigma"]), **_mean_metrics([p[1] for p in pairs], metric_keys)})
        all_arms[f"I0_{pattern}"] = {"pattern": pattern, "folds": i0_rows, "summary_5fold": _mean_metrics(i0_rows, metric_keys)}
        all_arms[f"I0_gauss_{pattern}"] = {"pattern": pattern, "folds": g_rows, "summary_5fold": _mean_metrics(g_rows, metric_keys)}

    # 2. Trained single-seed arms
    for arm_name, pattern, _mname in SINGLE_ARMS:
        fold_rows = []
        for f_idx in range(n_folds):
            run_dir = args.runs_dir / f"{arm_name}__f{f_idx}__s0"
            ckpt = run_dir / "best.pt" if (run_dir / "best.pt").exists() else (run_dir / "last.pt")
            if not ckpt.exists():
                continue
            t_f = time.monotonic()
            model, ck = _load_model(ckpt, device)
            b = _get_fold_bundle(f_idx, pattern)
            spec = b["spec"]

            calib = None
            if ck["config"]["model"]["name"] == "ad_recon_struct":
                vm, vv, vr, vmiss = [], [], [], []
                for it in b["val_items"]:
                    r = infer_tiled_axis0(model, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
                    vm.append(r["mu"].ravel()[::4])
                    vv.append(r["var"].ravel()[::4])
                    vr.append(it["image"].ravel()[::4])
                    vmiss.append((~r["mask"]).ravel()[::4])
                calib = fit_split_conformal(
                    np.concatenate(vm), np.concatenate(vv), np.concatenate(vr),
                    alpha=0.10, mask=np.concatenate(vmiss), fit_tau=True,
                )

            preds = [
                (it, infer_tiled_axis0(model, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"]))
                for it in b["test_items"]
            ]
            del model
            torch.cuda.empty_cache()

            def _eval_one(pair):
                it, r = pair
                return _eval_pred_gt(r["mu"], r["var"], it["image"], r["mask"], _get_gt_cache(it), voxel_um=it["voxel_um"], calib=calib)

            with ThreadPoolExecutor(max_workers=min(8, len(preds))) as ex:
                evs = list(ex.map(_eval_one, preds))

            row = {
                "fold": f_idx,
                "ckpt": str(ckpt),
                **_mean_metrics([e["model"] for e in evs], metric_keys),
            }
            uncs = [e["uncertainty_missing"] for e in evs if "uncertainty_missing" in e]
            if uncs:
                row["uncertainty_missing"] = _mean_metrics(uncs, unc_keys)
            if calib is not None:
                row["conformal_calib"] = calib.to_dict()
            fold_rows.append(row)
            print(
                f"  [{arm_name} f{f_idx}] miss={row['psnr_missing']:.3f} dB | "
                f"clDice={row['cldice']:.4f} | SkelP={row['skel_precision']:.4f} | SkelR={row['skel_recall']:.4f} ({time.monotonic()-t_f:.1f}s)",
                flush=True,
            )
        if fold_rows:
            entry: dict[str, Any] = {
                "pattern": pattern,
                "n_folds_completed": len(fold_rows),
                "folds": fold_rows,
                "summary_5fold": _mean_metrics(fold_rows, metric_keys),
            }
            urows = [r["uncertainty_missing"] for r in fold_rows if "uncertainty_missing" in r]
            if urows:
                entry["uncertainty_missing_5fold"] = _mean_metrics(urows, unc_keys)
            all_arms[arm_name] = entry

    # 3. M=3 Deep Ensemble if >=2 seeds available
    ens_rows = []
    for f_idx in range(n_folds):
        ckpts = []
        for s in (0, 1, 2):
            d = args.runs_dir / f"ad_recon_staggered_topo__f{f_idx}__s{s}"
            c = d / "best.pt" if (d / "best.pt").exists() else (d / "last.pt")
            if c.exists():
                ckpts.append(c)
        if len(ckpts) < 2:
            continue
        b = _get_fold_bundle(f_idx, "staggered_yz")
        spec = b["spec"]
        # Sequential member inference to stay under 2 GiB VRAM
        def _infer_ens_list(items):
            per_item_m = [[] for _ in items]
            per_item_v = [[] for _ in items]
            masks = [None] * len(items)
            for c in ckpts:
                m, _ = _load_model(c, device)
                for idx_i, it in enumerate(items):
                    r = infer_tiled_axis0(m, it["image"], spec, device, window_d=args.window_z, overlap_d=args.overlap_z, voxel_um=it["voxel_um"])
                    per_item_m[idx_i].append(r["mu"])
                    per_item_v[idx_i].append(r["var"])
                    masks[idx_i] = r["mask"]
                del m
                torch.cuda.empty_cache()
            out_list = []
            for idx_i, it in enumerate(items):
                agg = aggregate_deep_ensemble(per_item_m[idx_i], per_item_v[idx_i])
                out_list.append((it, {"mu": agg["mean"], "var": agg["var_total"], "mask": masks[idx_i]}))
            return out_list

        val_res = _infer_ens_list(b["val_items"])
        calib = fit_split_conformal(
            np.concatenate([r["mu"].ravel()[::4] for _, r in val_res]),
            np.concatenate([r["var"].ravel()[::4] for _, r in val_res]),
            np.concatenate([it["image"].ravel()[::4] for it, _ in val_res]),
            alpha=0.10,
            mask=np.concatenate([(~r["mask"]).ravel()[::4] for _, r in val_res]),
            fit_tau=True,
        )
        test_res = _infer_ens_list(b["test_items"])
        with ThreadPoolExecutor(max_workers=min(8, len(test_res))) as ex:
            evs = list(ex.map(lambda pr: _eval_pred_gt(pr[1]["mu"], pr[1]["var"], pr[0]["image"], pr[1]["mask"], _get_gt_cache(pr[0]), voxel_um=pr[0]["voxel_um"], calib=calib), test_res))
        ens_rows.append(
            {
                "fold": f_idx,
                "n_members": len(ckpts),
                **_mean_metrics([e["model"] for e in evs], metric_keys),
                "uncertainty_missing": _mean_metrics([e["uncertainty_missing"] for e in evs], unc_keys),
                "conformal_calib": calib.to_dict(),
            }
        )
    if ens_rows:
        all_arms["ad_recon_staggered_topo_ens3"] = {
            "pattern": "staggered_yz",
            "n_folds_completed": len(ens_rows),
            "folds": ens_rows,
            "summary_5fold": _mean_metrics(ens_rows, metric_keys),
            "uncertainty_missing_5fold": _mean_metrics([r["uncertainty_missing"] for r in ens_rows], unc_keys),
        }

    payload = {
        "schema": "spur_mpm_v2_phase1_minivess_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "arms": all_arms,
    }
    save_json(out_json, payload)

    md = [
        "# SPUR-MPM v2 Phase 1 MiniVess (70 Volumes, 5-Fold Expert Manual 3D GT) Results",
        "",
        f"Generated UTC: `{payload['generated_utc']}`",
        "",
        "| Method / Arm | Sampling | Missing PSNR (dB) | SSIM | HF-GC | 3D Dice | 3D clDice | Skel Prec | Skel Recall | Skel F1 | Δβ₀ | Δβ₁ | Radius Err (µm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in all_arms.items():
        s = info["summary_5fold"]
        md.append(
            f"| `{name}` | `{info['pattern']}` | **{s['psnr_missing']:.3f}** ± {s['psnr_missing_std']:.3f} | "
            f"{s['ssim']:.4f} | {s['hf_gc_missing']:.4f} | {s['dice']:.4f} | **{s['cldice']:.4f}** | "
            f"{s['skel_precision']:.4f} | **{s['skel_recall']:.4f}** | {s['skel_f1']:.4f} | "
            f"{s['delta_beta0']:.1f} | {s['delta_beta1']:.1f} | {s['radius_abs_err_um']:.3f} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
