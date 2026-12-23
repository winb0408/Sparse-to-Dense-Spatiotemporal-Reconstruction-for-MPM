"""R4-03: MiniVess Fold 0 A/B/C structural sampling comparison (zero training).

A = static ky=2,kz=2 (existing unet3d_l1_static__f0__s0)
B = static ky=4,kz=1 (newly trained unet3d_l1_static_ky4kz1__f0__s0)
C = staggered_yz ky=2,kz=2 (existing unet3d_l1_staggered__f0__s0)

Reports full-volume, per-arm missing-only, three-mask common missing region, and
each arm's uniquely missing region PSNR, plus clDice / skeleton metrics from the
frozen fold-0 3D segmentation evaluator, and odd-Z actual sampling rates.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.splits import verify_split_no_leakage
from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.image import psnr_np
from spur_mpm.v2.metrics.topology import (
    _skel,
    cldice_score,
    evaluate_mask_topology,
    skeleton_precision_recall,
)
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.models.vessel_seg3d import build_vessel_seg_model, infer_seg_tiled_axis0
from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask

ARMS = {
    "A_static_ky2kz2": (SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2),
                        "unet3d_l1_static__f0__s0"),
    "B_static_ky4kz1": (SamplingSpecV2(axes="ZYX", pattern="static", ky=4, kz=1),
                        "unet3d_l1_static_ky4kz1__f0__s0"),
    "C_staggered_yz": (SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2),
                       "unet3d_l1_staggered__f0__s0"),
}


def _load_model(path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_v2_model(ck["config"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m


def _load_seg(seg_dir: Path, fold: int, device: torch.device) -> torch.nn.Module:
    ck = torch.load(seg_dir / f"fold_{fold}" / "best.pt", map_location="cpu", weights_only=False)
    m = build_vessel_seg_model(str(ck["arch"]), base_ch=int(ck.get("base_ch", 24)), return_prob=False).to(device).eval()
    m.load_state_dict(ck["model"])
    return m


def psnr_masked(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray, data_range: float = 1.0) -> float:
    if not np.any(mask):
        return float("nan")
    mse = float(np.mean((pred[mask].astype(np.float64) - ref[mask].astype(np.float64)) ** 2))
    if mse <= 1e-15:
        return 100.0
    return float(10.0 * np.log10(data_range ** 2 / mse))


def _eval_topology(vol: np.ndarray, gt: np.ndarray, seg_model: torch.nn.Module, device: torch.device,
                   voxel_um: tuple[float, float, float]) -> dict[str, Any]:
    pm, _ = infer_seg_tiled_axis0(seg_model, vol, device, window_d=8, overlap_d=2)
    m = evaluate_mask_topology(pm, gt, voxel_um=voxel_um, compute_radius=False)
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    ap.add_argument("--split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    ap.add_argument("--seg-eval-dir", type=Path, default=paths["runs"] / "phase1_minivess/frozen_eval_seg")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_03_minivess_b_fold0.json")
    ap.add_argument("--out-md", type=Path, default=paths["reports"] / "r4_20261223/r4_03_minivess_b_fold0.md")
    ap.add_argument("--window-z", type=int, default=16)
    ap.add_argument("--overlap-z", type=int, default=4)
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_03_eval")
    records = json.loads(args.records.read_text())["records"]
    split = json.loads(args.split.read_text())
    verify_split_no_leakage(split, records)
    by_id = {r["sample_id"]: r for r in records}
    fold = {int(f["fold"]): f for f in split["folds"]}[args.fold]
    train_recs = [by_id[s] for s in fold["train"]]
    test_recs = [by_id[s] for s in fold["test"]]
    _, norm = load_struct_records(train_recs, norm_stats=None)
    test_items, _ = load_struct_records(test_recs, norm_stats=norm)

    models = {}
    for arm, (spec, run_name) in ARMS.items():
        run_dir = paths["runs"] / "r4_20261223" / run_name if arm.startswith("B_") else paths["runs"] / "phase1_minivess" / run_name
        best = run_dir / "best.pt"
        if not best.exists():
            raise FileNotFoundError(f"missing checkpoint for {arm}: {best}")
        models[arm] = _load_model(best, device)

    seg_model = _load_seg(args.seg_eval_dir, args.fold, device)

    # per-volume masks and sampling stats
    vol_masks: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
    sampling_stats = []
    for it in test_items:
        z, h, w = it["image"].shape
        for arm, (spec, _) in ARMS.items():
            m = generate_mask((z, h, w), spec, axis0_offset=0)
            vol_masks[arm].append(m)
            sampling_stats.append({
                "sample_id": it["sample_id"], "arm": arm, "shape": [z, h, w],
                "is_odd_z": bool(z % 2 == 1),
                "plane_observed_fraction": float(m[:, :, 0].mean()),
                "row_obs_fraction": float(m[:, :, 0].mean(axis=1).mean()),
                "max_grid_dist_vox": None,
            })

    rows = []
    for vi, it in enumerate(test_items):
        ref = it["image"]
        voxel_um = tuple(it["voxel_um"])
        gt = it["gt_mask"]
        masks = {arm: vol_masks[arm][vi] for arm in ARMS}
        common_missing = ~(masks["A_static_ky2kz2"] | masks["B_static_ky4kz1"] | masks["C_staggered_yz"])
        # per-voxel set status
        for arm, (spec, _) in ARMS.items():
            m = masks[arm]
            x, _ = load_struct_records([], norm_stats=norm) if False else (None, None)  # no-op
            # build prediction with model using normalized volume and mask (via infer_tiled_axis0 with precomputed? it generates its own mask)
            out = infer_tiled_axis0(
                models[arm], ref, spec, device, window_d=args.window_z, overlap_d=args.overlap_z,
                voxel_um=voxel_um, amp=True,
            )
            pred = out["mu"]
            full_psnr = psnr_np(pred, ref, data_range=1.0)
            miss_psnr = psnr_masked(pred, ref, ~m)
            obs_psnr = psnr_masked(pred, ref, m)
            common_psnr = psnr_masked(pred, ref, common_missing & (~m) if False else common_missing)
            # uniquely missing for this arm: missing here and observed in at least one other arm
            uniquely_missing = (~m) & (masks["A_static_ky2kz2"] | masks["B_static_ky4kz1"] | masks["C_staggered_yz"])
            unique_psnr = psnr_masked(pred, ref, uniquely_missing)
            topo = _eval_topology(pred, gt, seg_model, device, voxel_um)
            rows.append({
                "fold": args.fold, "sample_id": it["sample_id"], "arm": arm,
                "shape": list(ref.shape), "is_odd_z": bool(ref.shape[0] % 2 == 1),
                "psnr_full": float(full_psnr), "psnr_missing": float(miss_psnr),
                "psnr_observed": float(obs_psnr), "psnr_common_missing": float(common_psnr),
                "psnr_unique_missing": float(unique_psnr),
                "n_common_missing": int(common_missing.sum()),
                "n_unique_missing": int(uniquely_missing.sum()),
                **topo,
            })
            del out, pred
        print(f"[R4-03] vol {vi+1}/{len(test_items)} {it['sample_id']} done", flush=True)

    def _mean(keys):
        out = {}
        for k in keys:
            vals = [float(r[k]) for r in rows if np.isfinite(float(r.get(k, float("nan"))))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
            out[k + "_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
        return out

    keys = ["psnr_full", "psnr_missing", "psnr_observed", "psnr_common_missing", "psnr_unique_missing",
            "dice", "cl_dice", "skel_precision", "skel_recall", "skel_f1", "radius_abs_err_um"]
    summaries = {arm: _mean(keys) for arm in ARMS}
    # paired deltas B-A, C-B, C-A
    by_arm_sample = {arm: {r["sample_id"]: r for r in rows if r["arm"] == arm} for arm in ARMS}
    pairs = {}
    for name, a, b in (("B_minus_A", "B_static_ky4kz1", "A_static_ky2kz2"),
                       ("C_minus_B", "C_staggered_yz", "B_static_ky4kz1"),
                       ("C_minus_A", "C_staggered_yz", "A_static_ky2kz2")):
        d = {}
        for k in keys:
            vals = []
            for sid, ra in by_arm_sample[a].items():
                rb = by_arm_sample[b].get(sid)
                if rb is None:
                    continue
                va, vb = float(ra.get(k, float("nan"))), float(rb.get(k, float("nan")))
                if np.isfinite(va) and np.isfinite(vb):
                    vals.append(va - vb)
            d[k] = {"mean": float(np.mean(vals)) if vals else float("nan"),
                    "n": len(vals), "wins": int(sum(1 for v in vals if v > 0))}
        pairs[name] = d

    odd_stats = {}
    for arm in ARMS:
        odd = [r for r in rows if r["arm"] == arm and r["is_odd_z"]]
        even = [r for r in rows if r["arm"] == arm and not r["is_odd_z"]]
        odd_stats[arm] = {"n_odd": len(odd), "n_even": len(even),
                          "odd_plane_obs_fraction_mean": float(np.mean([s["plane_observed_fraction"] for s in sampling_stats if s["arm"] == arm and s["is_odd_z"]])) if odd else None}

    payload = {
        "schema": "spur_mpm_v2_r4_03_minivess_b_fold0_v1",
        "fold": args.fold,
        "arms": {arm: {"run_name": ARMS[arm][1], "spec": {"pattern": ARMS[arm][0].pattern, "ky": ARMS[arm][0].ky, "kz": ARMS[arm][0].kz}} for arm in ARMS},
        "n_test_volumes": len(test_items),
        "summaries": summaries,
        "paired_deltas": pairs,
        "odd_z_stats": odd_stats,
        "sampling_stats": sampling_stats,
        "rows": rows,
    }
    assert_v2_writable_path(args.out_json.parent).mkdir(parents=True, exist_ok=True)
    save_json(assert_v2_writable_path(args.out_json), payload)

    lines = ["# R4-03 MiniVess Fold 0 A/B/C 采样条件配对比较", "",
             f"- fold={args.fold}, test volumes={len(test_items)}",
             "- A=static ky=2,kz=2; B=static ky=4,kz=1; C=staggered_yz ky=2,kz=2; dist_map norm scale frozen max(2*dy,2*dz)",
             "- common_missing = intersection of the three arms' unobserved masks; unique_missing = missing in this arm but observed by at least one other arm.",
             "", "| Arm | PSNR full | PSNR missing | PSNR common-miss | PSNR unique-miss | clDice | Skel F1 | Skel Rec | Skel Prec |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        s = summaries[arm]
        lines.append(f"| {arm} | {s['psnr_full']:.3f} | {s['psnr_missing']:.3f} | {s['psnr_common_missing']:.3f} | "
                     f"{s['psnr_unique_missing']:.3f} | {s['cl_dice']:.4f} | {s['skel_f1']:.4f} | {s['skel_recall']:.4f} | {s['skel_precision']:.4f} |")
    lines += ["", "| Paired delta | d(clDice) | d(Skel F1) | d(PSNR missing) | d(PSNR full) |", "|---|---:|---:|---:|---:|"]
    for name, d in pairs.items():
        lines.append(f"| {name} | {d['cl_dice']['mean']:+.4f} | {d['skel_f1']['mean']:+.4f} | {d['psnr_missing']['mean']:+.3f} | {d['psnr_full']['mean']:+.3f} |")
    args.out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    raise SystemExit(main())
