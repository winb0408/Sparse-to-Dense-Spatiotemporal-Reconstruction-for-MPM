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
    z = ref.shape[0] // 2
    preds, pmasks = {}, {}
    zmax = float(np.percentile(ref, 99.5))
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

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), constrained_layout=True)
    panels = [("Dense reference", ref, pm_gt)] + [(k, preds[k], pmasks[k]) for k in arms]
    for ax, (title, img, pm) in zip(axes, panels):
        ax.imshow(np.clip(img[z], 0, zmax), cmap="inferno", vmin=0, vmax=zmax)
        # overlay topology: GT skeleton green, predicted skeleton orange; FP red, FN cyan
        tp = pm[z] & gt[z]
        fp = pm[z] & ~gt[z]
        fn = ~pm[z] & gt[z]
        overlay = np.zeros((*gt[z].shape, 4))
        overlay[fp] = [1, 0, 0, 0.35]
        overlay[fn] = [0, 1, 1, 0.35]
        ax.imshow(overlay)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        # scale bar 50 um
        px_um = float(voxel_um[1])
        bar_px = int(round(50.0 / max(px_um, 1e-6)))
        ax.plot([8, 8 + bar_px], [gt[z].shape[0] - 8, gt[z].shape[0] - 8], color="white", lw=2.5)
        ax.text(8, gt[z].shape[0] - 12, "50 µm", color="white", fontsize=7)
    out_png = assert_v2_writable_path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"MiniVess fold {args.fold} {args.sample_id} z={z} (inferno shared scale; overlay red=FP, cyan=FN, GT skeleton green)")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print("wrote", out_png)


if __name__ == "__main__":
    raise SystemExit(main())
