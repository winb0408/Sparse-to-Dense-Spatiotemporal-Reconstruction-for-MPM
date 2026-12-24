"""R4-03 blind-review pseudocolor figures for MiniVess Fold 0 A/B/C sampling conditions.

Fixed view: fold-0 test volume `mv08`, mid-Z slice, full XY with inferno pseudocolor
(shared color scale across panels), overlay of frozen fold-0 seg evaluator output
(green = TP, red = FP, cyan = FN), scale bar in µm, plus zoomed panels highlighting
missed connections / false bridges.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch

from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.models.vessel_seg3d import build_vessel_seg_model, infer_seg_tiled_axis0
from spur_mpm.v2.sampling import SamplingSpecV2


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sample-id", default="mv08")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out-png", type=Path, default=paths["reports"] / "r4_20261223/figures/r4_03_minivess_abc_topology.png")
    args = ap.parse_args(argv)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_03_fig")
    records = json.loads((paths["cache"] / "splits/minivess_records.json").read_text())["records"]
    split = json.loads((paths["cache"] / "splits/minivess_kfold.json").read_text())
    by_id = {r["sample_id"]: r for r in records}
    fold = {int(f["fold"]): f for f in split["folds"]}[args.fold]
    train_recs = [by_id[s] for s in fold["train"]]
    test_recs = [by_id[s] for s in fold["test"]]
    _, norm = load_struct_records(train_recs, norm_stats=None)
    items, _ = load_struct_records(test_recs, norm_stats=norm)
    item = next(x for x in items if x["sample_id"] == args.sample_id)
    ref = item["image"]
    gt = item["gt_mask"]
    voxel_um = tuple(item["voxel_um"])
    # load seg evaluator
    seg_ck = torch.load(paths["runs"] / f"phase1_minivess/frozen_eval_seg/fold_{args.fold}/best.pt",
                        map_location="cpu", weights_only=False)
    seg = build_vessel_seg_model(str(seg_ck["arch"]), base_ch=int(seg_ck.get("base_ch", 24)), return_prob=False).to(device).eval()
    seg.load_state_dict(seg_ck["model"])

    arms = {
        "A static ky=2,kz=2": (SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2),
                               paths["runs"] / "phase1_minivess/unet3d_l1_static__f0__s0/best.pt"),
        "B static ky=4,kz=1": (SamplingSpecV2(axes="ZYX", pattern="static", ky=4, kz=1),
                               paths["runs"] / "r4_20261223/unet3d_l1_static_ky4kz1__f0__s0/best.pt"),
        "C staggered_yz": (SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2),
                           paths["runs"] / "phase1_minivess/unet3d_l1_staggered__f0__s0/best.pt"),
    }
    z_odd = ref.shape[0] // 2
    z_even = max(0, z_odd - 1)
    # compute predictions once and segment each volume once
    preds, pmasks = {}, {}
    for name, (spec, ckpt) in arms.items():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = build_v2_model(ck["config"]).to(device).eval()
        m.load_state_dict(ck["model"])
        out = infer_tiled_axis0(m, ref, spec, device, window_d=16, overlap_d=4, voxel_um=voxel_um, amp=True)
        preds[name] = out["mu"]
        pm, _ = infer_seg_tiled_axis0(seg, out["mu"], device, window_d=8, overlap_d=2)
        pmasks[name] = pm
        del m
        torch.cuda.empty_cache()
    pm_gt = infer_seg_tiled_axis0(seg, ref, device, window_d=8, overlap_d=2)[0]
    zmax = float(np.percentile(ref, 99.5))
    panels = [("Dense reference", ref, pm_gt)] + [(k, preds[k], pmasks[k]) for k in arms]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.8), constrained_layout=True)
    im = None
    for row, z in enumerate((z_odd, z_even)):
        for col, (title, img, pm) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(np.clip(img[z], 0, zmax), cmap="inferno", vmin=0, vmax=zmax)
            fp = pm[z] & ~gt[z]
            fn = ~pm[z] & gt[z]
            overlay = np.zeros((*gt[z].shape, 4))
            overlay[fp] = [1, 0, 0, 0.35]
            overlay[fn] = [0, 1, 1, 0.35]
            ax.imshow(overlay)
            ax.set_title(f"{title}  (z={z})" if row == 0 else f"{title}  (z={z})", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            px_um = float(voxel_um[1])
            bar_px = int(round(50.0 / max(px_um, 1e-6)))
            ax.plot([8, 8 + bar_px], [gt[z].shape[0] - 8, gt[z].shape[0] - 8], color="white", lw=2.5)
            ax.text(8, gt[z].shape[0] - 12, "50 µm", color="white", fontsize=7)
            # R4-03 reviewer fix: same thin-vessel zoom box at the SAME position
            # on every panel (dense + A/B/C) so local vessel continuity / bridges
            # can be compared directly across sampling conditions.
            h, w = gt[z].shape
            y0, x0 = int(0.26 * h), int(0.30 * w)
            box = 64
            axins = ax.inset_axes([0.62, 0.62, 0.36, 0.36])
            axins.imshow(np.clip(img[z][y0:y0 + box, x0:x0 + box], 0, zmax), cmap="inferno", vmin=0, vmax=zmax)
            ovz = overlay[y0:y0 + box, x0:x0 + box]
            axins.imshow(ovz)
            axins.set_xticks([]); axins.set_yticks([])
            if col == 0:
                ax.indicate_inset_zoom(axins, edgecolor="white", linewidth=0.8)
            ax.add_patch(Rectangle((x0, y0), box, box, fill=False, edgecolor="white", linewidth=0.8))
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, pad=0.01, label="normalized fluorescence (shared inferno scale)")
    out_png = assert_v2_writable_path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"MiniVess fold {args.fold} {args.sample_id}: odd z={z_odd} (top) & adjacent even z={z_even} (bottom); "
                 "shared inferno scale; overlay red=FP, cyan=FN; 50 µm scale; same-position zoom inset on all panels")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print("wrote", out_png)


if __name__ == "__main__":
    raise SystemExit(main())
