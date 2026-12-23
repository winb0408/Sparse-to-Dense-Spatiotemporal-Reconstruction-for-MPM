"""R4-04: MiniVess Fold 0 structural architecture challenge evaluation.

Compares (all staggered_yz C, Fold 0, seed 0, same frozen fold-0 3D seg evaluator):
  - old AD (ad_recon_staggered_notopo__f0__s0)
  - new AD (ad_recon_staggered_winattn__f0__s0, bot2 -> LocalWindowAttentionBlock3D)
  - UNet3D-L1 (unet3d_l1_staggered__f0__s0)

Reports full-volume PSNR/SSIM/HF-GC, clDice, skeleton precision/recall/F1, plus
clean inference timing & peak GPU memory measured with sync (warmup separate,
metrics excluded) on a fixed volume mv08.
"""
from __future__ import annotations

import argparse
import json
import time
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
from spur_mpm.v2.metrics.topology import evaluate_mask_topology
from spur_mpm.v2.models.registry import build_v2_model, count_parameters
from spur_mpm.v2.models.vessel_seg3d import build_vessel_seg_model, infer_seg_tiled_axis0
from spur_mpm.v2.sampling import SamplingSpecV2


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    ap.add_argument("--split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    ap.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase1_minivess")
    ap.add_argument("--new-runs-dir", type=Path, default=paths["runs"] / "r4_20261223")
    ap.add_argument("--seg-eval-dir", type=Path, default=paths["runs"] / "phase1_minivess/frozen_eval_seg")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_04_minivess_fold0.json")
    ap.add_argument("--out-md", type=Path, default=paths["reports"] / "r4_20261223/r4_04_minivess_fold0.md")
    ap.add_argument("--window-z", type=int, default=16)
    ap.add_argument("--overlap-z", type=int, default=4)
    args = ap.parse_args(argv)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_04_eval")
    records = json.loads(args.records.read_text())["records"]
    split = json.loads(args.split.read_text())
    verify_split_no_leakage(split, records)
    by_id = {r["sample_id"]: r for r in records}
    fold = {int(f["fold"]): f for f in split["folds"]}[args.fold]
    train_recs = [by_id[s] for s in fold["train"]]
    test_recs = [by_id[s] for s in fold["test"]]
    _, norm = load_struct_records(train_recs, norm_stats=None)
    test_items, _ = load_struct_records(test_recs, norm_stats=norm)
    spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    seg_ck = torch.load(args.seg_eval_dir / f"fold_{args.fold}/best.pt", map_location="cpu", weights_only=False)
    seg = build_vessel_seg_model(str(seg_ck["arch"]), base_ch=int(seg_ck.get("base_ch", 24)), return_prob=False).to(device).eval()
    seg.load_state_dict(seg_ck["model"])

    arms = {
        "AD_old": args.runs_dir / "ad_recon_staggered_notopo__f0__s0/best.pt",
        "AD_winattn": args.new_runs_dir / "ad_recon_staggered_winattn__f0__s0/best.pt",
        "UNet3D_C": args.runs_dir / "unet3d_l1_staggered__f0__s0/best.pt",
    }
    models, params = {}, {}
    for arm, ckpt in arms.items():
        if not ckpt.exists():
            raise FileNotFoundError(f"missing {arm} checkpoint: {ckpt}")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = build_v2_model(ck["config"]).to(device).eval()
        m.load_state_dict(ck["model"])
        models[arm] = m
        params[arm] = count_parameters(m)

    rows = []
    for vi, it in enumerate(test_items):
        ref = it["image"]
        gt = it["gt_mask"]
        voxel_um = tuple(it["voxel_um"])
        for arm, m in models.items():
            out = infer_tiled_axis0(m, ref, spec, device, window_d=args.window_z, overlap_d=args.overlap_z,
                                    voxel_um=voxel_um, amp=True)
            pred = out["mu"]
            im = evaluate_image_metrics(pred, ref, obs_mask=out["mask"], data_range=1.0)
            pm, _ = infer_seg_tiled_axis0(seg, pred, device, window_d=8, overlap_d=2)
            topo = evaluate_mask_topology(pm, gt, voxel_um=voxel_um, compute_radius=False)
            rows.append({
                "fold": args.fold, "sample_id": it["sample_id"], "arm": arm,
                "psnr_full": float(im["psnr_full"]), "psnr_missing": float(im["psnr_missing"]),
                "psnr_observed": float(im["psnr_observed"]), "ssim": float(im["ssim"]),
                "hf_gc_missing": float(im.get("hf_gc_missing", float("nan"))),
                **{k: float(v) for k, v in topo.items() if isinstance(v, (int, float, np.floating))},
            })
            print(f"[R4-04] {vi+1}/{len(test_items)} {it['sample_id']} {arm} done", flush=True)
            del out, pred
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # clean timing / peak memory on fixed volume mv08 with warmup
    timing = {}
    it = next(x for x in test_items if x["sample_id"] == "mv08")
    ref = it["image"]; voxel_um = tuple(it["voxel_um"])
    for arm, m in models.items():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        # warmup (excluded)
        _ = infer_tiled_axis0(m, ref, spec, device, window_d=args.window_z, overlap_d=args.overlap_z,
                              voxel_um=voxel_um, amp=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        _ = infer_tiled_axis0(m, ref, spec, device, window_d=args.window_z, overlap_d=args.overlap_z,
                              voxel_um=voxel_um, amp=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else float("nan")
        timing[arm] = {"volume": "mv08", "shape": list(ref.shape), "infer_s": float(dt),
                       "peak_allocated_mb": float(peak), "n_parameters": int(params[arm])}
        print(f"[R4-04 timing] {arm}: {dt:.2f}s peak={peak:.1f}MB params={params[arm]}", flush=True)

    keys = ["psnr_full", "psnr_missing", "psnr_observed", "ssim", "hf_gc_missing",
            "dice", "cl_dice", "skel_precision", "skel_recall", "skel_f1"]
    summaries, paired = {}, {}
    by_arm_sid = {a: {r["sample_id"]: r for r in rows if r["arm"] == a} for a in arms}
    for arm in arms:
        sub = by_arm_sid[arm]
        summaries[arm] = {k: float(np.mean([float(r[k]) for r in sub.values() if np.isfinite(float(r[k]))])) for k in keys}
    for name, a, b in (("winattn_minus_AD_old", "AD_winattn", "AD_old"),
                       ("winattn_minus_UNet", "AD_winattn", "UNet3D_C")):
        d = {}
        for k in keys:
            vals = [by_arm_sid[a][sid][k] - by_arm_sid[b][sid][k] for sid in by_arm_sid[a]]
            vals = [v for v in vals if np.isfinite(v)]
            d[k] = {"mean": float(np.mean(vals)) if vals else float("nan"),
                    "std": float(np.std(vals)) if vals else float("nan"),
                    "wins": int(sum(1 for v in vals if v > 0)), "n": len(vals)}
        paired[name] = d
    payload = {"schema": "spur_mpm_v2_r4_04_minivess_fold0_v1", "fold": args.fold,
               "arms": {a: str(p) for a, p in arms.items()},
               "n_test_volumes": len(test_items), "summaries": summaries,
               "paired_deltas": paired, "timing": timing, "rows": rows}
    assert_v2_writable_path(args.out_json.parent).mkdir(parents=True, exist_ok=True)
    save_json(assert_v2_writable_path(args.out_json), payload)
    lines = ["# R4-04 MiniVess Fold 0 瓶颈局部窗口注意力挑战", "",
             f"- fold={args.fold}; test volumes={len(test_items)}; spec=staggered_yz ky=2,kz=2; frozen fold-0 seg evaluator",
             "", "| Arm | PSNR full | PSNR miss | clDice | Skel F1 | Skel Rec | Skel Prec | params | clean infer s (mv08) | peak MB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        s = summaries[arm]; t = timing[arm]
        lines.append(f"| {arm} | {s['psnr_full']:.3f} | {s['psnr_missing']:.3f} | {s['cl_dice']:.4f} | {s['skel_f1']:.4f} | "
                     f"{s['skel_recall']:.4f} | {s['skel_precision']:.4f} | {t['n_parameters']} | {t['infer_s']:.2f} | {t['peak_allocated_mb']:.1f} |")
    lines += ["", "| Paired delta (14 vols) | d(clDice) | d(Skel F1) | d(PSNR full) | d(PSNR miss) |", "|---|---:|---:|---:|---:|"]
    for name, d in paired.items():
        lines.append(f"| {name} | {d['cl_dice']['mean']:+.4f} | {d['skel_f1']['mean']:+.4f} | {d['psnr_full']['mean']:+.3f} | {d['psnr_missing']['mean']:+.3f} |")
    # gate verdicts
    d_ad = paired["winattn_minus_AD_old"]; d_un = paired["winattn_minus_UNet"]
    g1 = (d_ad["cl_dice"]["mean"] >= 0.005 and d_ad["skel_f1"]["mean"] >= 0.005 and d_ad["psnr_full"]["mean"] >= -0.10)
    g2 = (d_un["cl_dice"]["mean"] >= 0.003 and d_un["skel_f1"]["mean"] >= 0.0 and d_un["psnr_full"]["mean"] >= 0.05)
    lines += ["", f"- Gate 1 (vs AD_old: clDice>=+0.005, SkelF1>=+0.005, PSNRfull>=-0.10): {'PASS' if g1 else 'FAIL'}",
              f"- Gate 2 (vs UNet: clDice>=+0.003, SkelF1>=0, PSNRfull>=+0.05): {'PASS' if g2 else 'FAIL'}"]
    args.out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    raise SystemExit(main())
