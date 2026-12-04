"""Train frozen per-fold 3D vessel segmentation models for MiniVess (R1-01 & R1-06).

Strictly zero test leakage:
- Each fold trains ONLY on that fold's 42 dense training volumes + expert manual 3D GT (`_y.nii.gz`).
- Model selection uses ONLY that fold's 14 independent validation volumes (best 3D Dice).
- Supports two architecturally decoupled backbones:
  - ``eval_unet3d`` (R1-01): Held-out test-time topology evaluator (verified on unseen Oracle Dense Ref).
  - ``train_prior_dilated3d`` (R1-06): Architecturally & seed-isolated training-time frozen seg head for
    Wave 2 Arm B soft-clDice loss.

Usage:
    CUDA_VISIBLE_DEVICES=3 python3 -m spur_mpm.v2.scripts.train_minivess_frozen_seg --arch eval_unet3d
    CUDA_VISIBLE_DEVICES=3 python3 -m spur_mpm.v2.scripts.train_minivess_frozen_seg --arch train_prior_dilated3d --seed 107
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spur_mpm.v2.config import save_json
from spur_mpm.v2.data.splits import verify_split_no_leakage
from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.topology import betti_numbers, evaluate_mask_topology
from spur_mpm.v2.models.vessel_seg3d import build_vessel_seg_model, infer_seg_tiled_axis0


def _dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))
    dice_loss = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice_loss


def _precompute_fg_coords(items: list[dict[str, Any]]) -> list[np.ndarray]:
    coords_list = []
    for it in items:
        gm = it["gt_mask"]
        c = np.argwhere(gm[::1, ::4, ::4])
        if c.size:
            c[:, 1] *= 4
            c[:, 2] *= 4
        coords_list.append(c)
    return coords_list


def _sample_patch_batch(
    items: list[dict[str, Any]],
    fg_coords_list: list[np.ndarray],
    rng: np.random.Generator,
    *,
    batch_size: int = 4,
    crop_d: int = 16,
    crop_hw: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _ in range(batch_size):
        idx_it = int(rng.integers(0, len(items)))
        it = items[idx_it]
        vol = it["image"]
        gm = it["gt_mask"].astype(np.float32)
        d, h, w = vol.shape

        # Pad Z if volume has D < crop_d (e.g. mv39 has D=5)
        if d < crop_d:
            pad_z = crop_d - d
            vol = np.pad(vol, ((0, pad_z), (0, 0), (0, 0)), mode="reflect")
            gm = np.pad(gm, ((0, pad_z), (0, 0), (0, 0)), mode="reflect")
            d = vol.shape[0]

        # 70% foreground-biased center sampling so thin capillaries are well represented
        fg_idx = fg_coords_list[idx_it]
        if rng.random() < 0.70 and len(fg_idx) > 0:
            cz, cy, cx = fg_idx[int(rng.integers(0, len(fg_idx)))]
            z0 = int(np.clip(cz - crop_d // 2 + rng.integers(-2, 3), 0, d - crop_d))
            y0 = int(np.clip(cy - crop_hw // 2 + rng.integers(-16, 17), 0, h - crop_hw))
            x0 = int(np.clip(cx - crop_hw // 2 + rng.integers(-16, 17), 0, w - crop_hw))
        else:
            z0 = int(rng.integers(0, d - crop_d + 1))
            y0 = int(rng.integers(0, h - crop_hw + 1))
            x0 = int(rng.integers(0, w - crop_hw + 1))

        pv = vol[z0 : z0 + crop_d, y0 : y0 + crop_hw, x0 : x0 + crop_hw].copy()
        pm = gm[z0 : z0 + crop_d, y0 : y0 + crop_hw, x0 : x0 + crop_hw].copy()

        # Random 3D flips & 90-deg XY rotation
        if rng.random() < 0.5:
            pv, pm = pv[::-1], pm[::-1]
        if rng.random() < 0.5:
            pv, pm = pv[:, ::-1], pm[:, ::-1]
        if rng.random() < 0.5:
            pv, pm = pv[:, :, ::-1], pm[:, :, ::-1]
        k = int(rng.integers(0, 4))
        if k:
            pv = np.rot90(pv, k=k, axes=(1, 2))
            pm = np.rot90(pm, k=k, axes=(1, 2))

        # Mild contrast/offset jitter to generalize smoothly across reconstruction brightness
        if rng.random() < 0.5:
            scale = float(rng.uniform(0.90, 1.10))
            shift = float(rng.uniform(-0.03, 0.03))
            pv = np.clip(pv * scale + shift, -0.5, 2.5)

        xs.append(np.ascontiguousarray(pv[None], dtype=np.float32))
        ys.append(np.ascontiguousarray(pm[None], dtype=np.float32))
    return torch.from_numpy(np.stack(xs, axis=0)), torch.from_numpy(np.stack(ys, axis=0))


def _eval_dice_on_items(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    device: torch.device,
    *,
    full_topo: bool = False,
    window_d: int = 8,
    overlap_d: int = 2,
) -> dict[str, float]:
    dices, cldices, precs, recs, db0s = [], [], [], [], []
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for it in items:
        pm, _ = infer_seg_tiled_axis0(model, it["image"], device, window_d=window_d, overlap_d=overlap_d, threshold=0.5)
        gm = it["gt_mask"].astype(bool)
        if full_topo:
            t = evaluate_mask_topology(pm, gm, voxel_um=it["voxel_um"], compute_radius=False)
            dices.append(t["dice"])
            cldices.append(t["cldice"])
            precs.append(t["skel_precision"])
            recs.append(t["skel_recall"])
            db0s.append(t["delta_beta0"])
        else:
            inter = float((pm & gm).sum())
            dices.append(2.0 * inter / max(float(pm.sum() + gm.sum()), 1.0))
    out = {"dice": float(np.mean(dices))}
    if full_topo:
        out.update(
            {
                "cldice": float(np.mean(cldices)),
                "skel_precision": float(np.mean(precs)),
                "skel_recall": float(np.mean(recs)),
                "delta_beta0": float(np.mean(db0s)),
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("eval_unet3d", "train_prior_dilated3d"), default="eval_unet3d")
    p.add_argument("--base-ch", type=int, default=24)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--records", type=Path, default=paths["cache"] / "splits/minivess_records.json")
    p.add_argument("--split", type=Path, default=paths["cache"] / "splits/minivess_kfold.json")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args(argv)

    device = resolve_v2_device({"run": {"device": "cuda"}}, purpose=f"train_frozen_seg_{args.arch}")
    default_sub = "frozen_eval_seg" if args.arch == "eval_unet3d" else "frozen_train_prior_seg"
    out_root = assert_v2_writable_path(args.out_dir or (paths["runs"] / "phase1_minivess" / default_sub))
    out_root.mkdir(parents=True, exist_ok=True)

    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    verify_split_no_leakage(split, records)
    by_id = {str(r["sample_id"]): r for r in records}
    folds_map = {int(f["fold"]): f for f in split["folds"]}

    summary_rows = []
    for f_idx in args.folds:
        t0 = time.monotonic()
        fold = folds_map[f_idx]
        train_items, norm_stats = load_struct_records([by_id[s] for s in fold["train"]], norm_stats=None)
        val_items, _ = load_struct_records([by_id[s] for s in fold["val"]], norm_stats=norm_stats)
        test_items, _ = load_struct_records([by_id[s] for s in fold["test"]], norm_stats=norm_stats)
        fg_coords_list = _precompute_fg_coords(train_items)

        seed_f = int(args.seed + f_idx * 17)
        torch.manual_seed(seed_f)
        np.random.seed(seed_f)
        rng = np.random.default_rng(seed_f)

        model = build_vessel_seg_model(args.arch, base_ch=args.base_ch, return_prob=False).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

        fold_dir = out_root / f"fold_{f_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        best_val_dice = -1.0
        best_step = 0

        for step in range(1, args.steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            ga = max(1, int(args.grad_accum))
            loss_val = 0.0
            for _ in range(ga):
                xb, yb = _sample_patch_batch(train_items, fg_coords_list, rng, batch_size=args.batch_size, crop_d=16, crop_hw=128)
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model.forward_logits(xb) if hasattr(model, "forward_logits") else model(xb)
                    loss = _dice_bce_loss(logits.float(), yb) / float(ga)
                loss.backward()
                loss_val += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if step % args.eval_every == 0 or step == args.steps:
                val_m = _eval_dice_on_items(model, val_items, device, full_topo=False)
                if val_m["dice"] > best_val_dice:
                    best_val_dice = val_m["dice"]
                    best_step = step
                    torch.save(
                        {
                            "arch": args.arch,
                            "base_ch": args.base_ch,
                            "fold": f_idx,
                            "seed": seed_f,
                            "step": step,
                            "val_dice": best_val_dice,
                            "norm_stats": norm_stats,
                            "model": model.state_dict(),
                        },
                        fold_dir / "best.pt",
                    )
                print(
                    f"  [{args.arch} f{f_idx} step {step:4d}/{args.steps}] loss={loss_val:.4f} "
                    f"val_dice={val_m['dice']:.4f} (best={best_val_dice:.4f}@{best_step})",
                    flush=True,
                )

        # Verify frozen best.pt on UNSEEN test fold Oracle Dense Ref (zero leakage!)
        ck = torch.load(fold_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        oracle = _eval_dice_on_items(model, test_items, device, full_topo=True)
        row = {
            "fold": f_idx,
            "arch": args.arch,
            "best_step": best_step,
            "val_dice": best_val_dice,
            "oracle_test_dense": oracle,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "ckpt": str(fold_dir / "best.pt"),
        }
        save_json(fold_dir / "summary.json", row)
        summary_rows.append(row)
        print(
            f"[DONE {args.arch} f{f_idx}] Oracle Dense Test: Dice={oracle['dice']:.4f}, "
            f"clDice={oracle['cldice']:.4f}, SkelP={oracle['skel_precision']:.4f}, "
            f"SkelR={oracle['skel_recall']:.4f}, Δβ₀={oracle['delta_beta0']:.1f} ({row['elapsed_s']}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    mean_oracle = {
        k: float(np.mean([r["oracle_test_dense"][k] for r in summary_rows]))
        for k in ("dice", "cldice", "skel_precision", "skel_recall", "delta_beta0")
    }
    save_json(out_root / "summary_all_folds.json", {"arch": args.arch, "folds": summary_rows, "oracle_mean": mean_oracle})
    print(f"\n=== {args.arch} 5-Fold Oracle Dense Ref Mean ===\n{json.dumps(mean_oracle, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
