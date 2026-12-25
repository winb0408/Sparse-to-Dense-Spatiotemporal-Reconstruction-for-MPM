#!/usr/bin/env python3
"""R4 stage timing benchmark: synchronized per-stage inference timing.

Measures, on a fixed test input, with warmup + torch.cuda.synchronize:
  - input construction (mask, y_obs, I0 interpolation, distance map; + obs-only
    norm/noise estimation for functional arms in blind_obs mode)
  - network forward (tiled inference WITHOUT DC: raw network + baseline anchor)
  - DC stage (PG-DC / Hard-DC physical fusion; ~0 for UNet3D-L1 which has no DC)
  - total = input + network + DC
Also records median / P95 over `--repeats`, peak CUDA allocated MB, parameter
count, ensemble count.  IO, plotting and metric computation are excluded.

Structural arms (MiniVess fold-0 mv08, ZYX staggered_yz ky=2 kz=2):
  AD_old, AD_winattn, UNet3D_C
Functional arms (Neurofinder neurofinder.02.01 first --functional-max-frames
frames, TYX PSIS ky=4; single-shot repeats after a one-tile warmup):
  unet3d_l1_psis_ky4, ad_recon_func_psis_ky4_s0, lp6x_ad_recon_pg_dc,
  lp6x_ad_recon_hard_dc, lp6x_unet3d_l1_psis,
  r4_05_mixed_ad_recon_pg_dc (if completed), plus the analytic
  interpolation references I0_psis_st and I0_gauss_psis (CPU only).

The functional network/DC cost does not depend on the photon factor (only the
scalar alpha/read_var overrides change), so the network is timed once per arm
(at factor 1x) and the input construction is timed at every factor in
``--functional-input-factors``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.data.func_dataset import (
    estimate_obs_noise_blind,
    fit_movie_obs_norm,
)
from spur_mpm.v2.data.struct_dataset import load_struct_records
from spur_mpm.v2.evaluate import infer_tiled_axis0
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.models.registry import build_v2_model
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    gaussian_smooth_baseline,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.scripts.eval_neurofinder_phase2 import (
    _degrade_raw,
    _load_model,
    _load_raw_source,
    _prepare_obs_only_degraded_inputs,
)


def _count_params(m: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def _stats(xs: list[float]) -> dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def _time_forward_no_dc(model: torch.nn.Module, pre: dict[str, np.ndarray], spec: SamplingSpecV2, device: torch.device, *,
                        window_d: int, overlap_d: int, tile_xy: int | None, overlap_xy: int,
                        voxel_um: tuple[float, float, float], repeats: int,
                        alpha_override: float | None, read_var_override: float | None, dark_offset_norm: float) -> dict[str, Any]:
    """Time network forward WITHOUT the DC stage.

    Temporarily bypasses ``model.pg_dc`` (if present) so the network stage is
    cleanly separated from the DC stage.  Returns per-stage stats and peak MB.
    """
    pg_dc = getattr(model, "pg_dc", None)
    old_mode = getattr(pg_dc, "mode", None) if pg_dc is not None else None
    bypass = pg_dc is not None and old_mode != "none"

    if bypass:
        pg_dc.mode = "none"  # bypass PG-DC; PoissonGaussianDC mode='none' returns mu_raw
    try:
        # cheap single-tile warmup (kernels only; never counted in timing)
        _warmup_model(model, pre, spec, device, voxel_um=voxel_um, alpha_override=alpha_override,
                      read_var_override=read_var_override, dark_offset_norm=dark_offset_norm)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = infer_tiled_axis0(model, pre["_placeholder_movie"], spec, device, window_d=window_d, overlap_d=overlap_d,
                                  tile_xy=tile_xy, overlap_xy=overlap_xy, voxel_um=voxel_um, amp=True,
                                  alpha_override=alpha_override, read_var_override=read_var_override,
                                  precomputed_inputs=pre, dark_offset_norm=dark_offset_norm)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts.append(time.perf_counter() - t0)
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else float("nan")
    finally:
        if bypass:
            pg_dc.mode = old_mode  # type: ignore[union-attr]
    return {"s:float": _stats(ts), "peak_mb_no_dc": peak_mb}


def _time_full(model: torch.nn.Module, pre: dict[str, np.ndarray], spec: SamplingSpecV2, device: torch.device, *,
               window_d: int, overlap_d: int, tile_xy: int | None, overlap_xy: int,
               voxel_um: tuple[float, float, float], repeats: int,
               alpha_override: float | None, read_var_override: float | None, dark_offset_norm: float) -> dict[str, Any]:
    _warmup_model(model, pre, spec, device, voxel_um=voxel_um, alpha_override=alpha_override,
                  read_var_override=read_var_override, dark_offset_norm=dark_offset_norm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = infer_tiled_axis0(model, pre["_placeholder_movie"], spec, device, window_d=window_d, overlap_d=overlap_d,
                              tile_xy=tile_xy, overlap_xy=overlap_xy, voxel_um=voxel_um, amp=True,
                              alpha_override=alpha_override, read_var_override=read_var_override,
                              precomputed_inputs=pre, dark_offset_norm=dark_offset_norm)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts.append(time.perf_counter() - t0)
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else float("nan")
    return {"s:float": _stats(ts), "peak_mb": peak_mb}


def _warmup_model(model: torch.nn.Module, pre: dict[str, np.ndarray], spec: SamplingSpecV2, device: torch.device, *,
                  voxel_um: tuple[float, float, float], alpha_override: float | None = None,
                  read_var_override: float | None = None, dark_offset_norm: float = 0.0) -> None:
    """Cheap single-tile warmup (central 192x192, first <=64 frames) so cuDNN/cuBLAS
    kernels are initialized without paying a full-clip forward twice."""
    t = int(pre["y_obs"].shape[0])
    h, w = int(pre["y_obs"].shape[1]), int(pre["y_obs"].shape[2])
    td = min(64, t)
    th = min(192, h)
    tw = min(192, w)
    y0 = max(0, (h - th) // 2)
    x0 = max(0, (w - tw) // 2)
    sl = (slice(0, td), slice(y0, y0 + th), slice(x0, x0 + tw))
    crop = {
        "mask": pre["mask"][sl], "y_obs": pre["y_obs"][sl],
        "i0": pre["i0"][sl], "dist": pre["dist"][sl],
    }
    with torch.no_grad():
        _ = infer_tiled_axis0(model, np.zeros_like(crop["y_obs"]), spec, device,
                              window_d=td, overlap_d=0, tile_xy=None, overlap_xy=0,
                              voxel_um=voxel_um, amp=True, precomputed_inputs=crop,
                              alpha_override=alpha_override, read_var_override=read_var_override,
                              dark_offset_norm=dark_offset_norm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_interp_post(arm: str, pre: dict[str, np.ndarray], *, repeats: int, gauss_sigma: float = 0.8) -> dict[str, Any]:
    """Timing of the analytic post-step only (I0_psis_st temporal blend / I0_gauss_psis Gaussian smoothing)."""
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        if arm == "I0_psis_st":
            _ = interpolate_sparse(pre["y_obs"], pre["mask"], axes="TYX", temporal_blend=0.5)
        elif arm == "I0_gauss_psis":
            _ = gaussian_smooth_baseline(pre["i0"], (gauss_sigma, gauss_sigma, gauss_sigma))
        else:
            raise ValueError(arm)
        ts.append(time.perf_counter() - t0)
    return _stats(ts)


def _time_input_construction(raw: np.ndarray, spec: SamplingSpecV2, pixel_um: float, *, repeats: int,
                             functional_obs_pipeline: bool = False) -> dict[str, Any]:
    ts_mask, ts_i0, ts_total = [], [], []
    for _ in range(repeats):
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        mask = generate_mask(raw.shape, spec, axis0_offset=0)
        ts_mask.append(time.perf_counter() - t0)
        if functional_obs_pipeline:
            t0 = time.perf_counter()
            st = fit_movie_obs_norm(raw, obs_mask=mask, black_border=16)
            y_obs_raw = np.where(mask, raw, np.float32(0.0))
            est = estimate_obs_noise_blind(y_obs_raw, mask, st)
            norm_f = np.clip((y_obs_raw - float(st["offset"])) / max(float(st["scale"]), 1e-6), -0.2, 4.0).astype(np.float32, copy=False)
            ts_mask[-1] += time.perf_counter() - t0
            t0 = time.perf_counter()
            i0 = interpolate_sparse(norm_f, mask, axes=spec.axes)
            ts_i0.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            _ = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, float(pixel_um)),
                                     normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3))
            ts_i0[-1] += time.perf_counter() - t0
            _ = est
        else:
            y_obs_raw = apply_mask(raw, mask)
            t0 = time.perf_counter()
            i0 = interpolate_sparse(y_obs_raw, mask, axes=spec.axes)
            ts_i0.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            _ = distance_to_observed(mask, axes="ZYX", sampling_dy_dz=(pixel_um, pixel_um),
                                     normalize_by=max(2.0 * float(pixel_um), 1e-3))
            ts_i0[-1] += time.perf_counter() - t0
        ts_total.append(time.perf_counter() - t_all)
    return {"mask_norm_noise_s:float": _stats(ts_mask), "i0_dist_s:float": _stats(ts_i0), "total_s:float": _stats(ts_total)}


def _functional_setup(paths, records, noise_stats, split, spec, factor, sample_id, max_frames):
    by_id = {str(r["sample_id"]): r for r in records}
    rec = by_id[sample_id]
    raw_movie, ref, params = _load_raw_source(rec, noise_stats, max_frames=max_frames, frame_start=0)
    deg = _degrade_raw(raw_movie, params, float(factor), seed=20261209)
    rec_n = dict(rec); rec_n["noise_params"] = dict(params)
    pre = _prepare_obs_only_degraded_inputs(rec=rec_n, degraded_raw=deg, spec=spec, pixel_um=float(rec.get("pixel_um", 1.0)),
                                            factor=float(factor), noise_estimation="blind_obs", black_border=16, noise_seed=20261209)
    placeholder = np.zeros_like(pre["y_obs"])
    pre_t = {
        "_placeholder_movie": placeholder,
        "mask": pre["mask"], "y_obs": pre["y_obs"], "i0": pre["i0"], "dist": pre["dist"],
    }
    return pre_t, pre, deg, rec


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--functional-max-frames", type=int, default=512,
                    help="Clip length for functional timing (the eval uses 1600; network cost is linear in frames)")
    ap.add_argument("--functional-input-factors", default="1,6",
                    help="Photon factors at which the functional input construction is timed and recorded")
    ap.add_argument("--functional-network-factors", default="1",
                    help="Photon factors for which the full network+DC timing is run (cost is factor-independent)")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_stage_timing.json")
    ap.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    ap.add_argument("--r4-runs-dir", type=Path, default=paths["runs"] / "r4_20261223")
    ap.add_argument("--skip-functional", action="store_true")
    ap.add_argument("--skip-structural", action="store_true")
    args = ap.parse_args(argv)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_stage_timing")

    out: dict[str, Any] = {"schema": "spur_mpm_v2_r4_stage_timing_v1", "device": str(device),
                           "repeats": int(args.repeats),
                           "functional_max_frames": int(args.functional_max_frames),
                           "functional_input_factors": [float(x) for x in str(args.functional_input_factors).split(",") if x.strip()],
                           "functional_network_factors": [float(x) for x in str(args.functional_network_factors).split(",") if x.strip()],
                           "notes": ("Synchronized CUDA timing with a cheap single-tile warmup; median/P95 over --repeats. "
                                     "Stages: input_construction (mask + obs-only norm/noise fit + I0 interpolation + distance map), "
                                     "network (tiled forward with DC bypassed), dc (full - network), total (input + full). "
                                     "IO, plotting and metrics are excluded. Functional arm input construction is per-arm "
                                     "(blind_obs pipeline on the degraded observation). Functional network/DC cost is "
                                     "factor-independent, so it is timed at --functional-network-factors only; input "
                                     "construction is timed at --functional-input-factors. I0_psis_st / I0_gauss_psis are "
                                     "CPU analytic references: network=dc=0, total = input_construction + post-step "
                                     "(temporal blend / Gaussian sigma=0.8)."),
                           "arms": {}}

    # ---------------- structural ----------------
    if not args.skip_structural:
        records = json.loads((paths["cache"] / "splits/minivess_records.json").read_text())["records"]
        split = json.loads((paths["cache"] / "splits/minivess_kfold.json").read_text())
        by_id = {r["sample_id"]: r for r in records}
        fold = {int(f["fold"]): f for f in split["folds"]}[0]
        train_recs = [by_id[s] for s in fold["train"]]
        test_recs = [by_id[s] for s in fold["test"]]
        _, norm = load_struct_records(train_recs, norm_stats=None)
        items, _ = load_struct_records(test_recs, norm_stats=norm)
        item = next(x for x in items if x["sample_id"] == "mv08")
        ref = item["image"]; voxel_um = tuple(item["voxel_um"])
        spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
        pixel_um = float(voxel_um[1])
        inp = _time_input_construction(ref, spec, pixel_um, repeats=args.repeats, functional_obs_pipeline=False)
        mask = generate_mask(ref.shape, spec, axis0_offset=0)
        y_obs = apply_mask(ref, mask)
        i0 = interpolate_sparse(y_obs, mask, axes="ZYX")
        dist = distance_to_observed(mask, axes="ZYX", sampling_dy_dz=(voxel_um[0], pixel_um),
                                    normalize_by=max(2.0 * pixel_um, 1e-3))
        pre = {"_placeholder_movie": ref, "mask": mask, "y_obs": y_obs, "i0": i0, "dist": dist}
        arms = {
            "AD_old": paths["runs"] / "phase1_minivess/ad_recon_staggered_notopo__f0__s0/best.pt",
            "AD_winattn": args.r4_runs_dir / "ad_recon_staggered_winattn__f0__s0/best.pt",
            "UNet3D_C": paths["runs"] / "phase1_minivess/unet3d_l1_staggered__f0__s0/best.pt",
            "UNet3D_A_static_ky2kz2": paths["runs"] / "phase1_minivess/unet3d_l1_static__f0__s0/best.pt",
            "UNet3D_B_static_ky4kz1": args.r4_runs_dir / "unet3d_l1_static_ky4kz1__f0__s0/best.pt",
        }
        for arm, ckpt in arms.items():
            if not ckpt.exists() or (arm in {"AD_winattn", "UNet3D_B_static_ky4kz1"} and not (ckpt.parent / "summary.json").exists()):
                print(f"[timing] skip incomplete/missing structural arm {arm}: {ckpt}", flush=True)
                continue
            # A/B arms use their own sampling spec; AD/UNet3D_C use staggered spec
            arm_spec = spec
            if arm == "UNet3D_A_static_ky2kz2":
                arm_spec = SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2)
            elif arm == "UNet3D_B_static_ky4kz1":
                arm_spec = SamplingSpecV2(axes="ZYX", pattern="static", ky=4, kz=1)
            arm_pre = pre
            if arm_spec is not spec:
                m_ = generate_mask(ref.shape, arm_spec, axis0_offset=0)
                y_ = apply_mask(ref, m_)
                i0_ = interpolate_sparse(y_, m_, axes="ZYX")
                d_ = distance_to_observed(m_, axes="ZYX", sampling_dy_dz=(voxel_um[0], pixel_um),
                                          normalize_by=max(2.0 * pixel_um, 1e-3))
                arm_pre = {"_placeholder_movie": ref, "mask": m_, "y_obs": y_, "i0": i0_, "dist": d_}
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            m = build_v2_model(ck["config"]).to(device).eval()
            m.load_state_dict(ck["model"])
            n = _time_forward_no_dc(m, arm_pre, arm_spec, device, window_d=16, overlap_d=4, tile_xy=None, overlap_xy=0,
                                    voxel_um=voxel_um, repeats=args.repeats, alpha_override=None,
                                    read_var_override=None, dark_offset_norm=0.0)
            full = _time_full(m, arm_pre, arm_spec, device, window_d=16, overlap_d=4, tile_xy=None, overlap_xy=0,
                              voxel_um=voxel_um, repeats=args.repeats, alpha_override=None,
                              read_var_override=None, dark_offset_norm=0.0)
            net = n["s:float"]
            dc = {k: float(full["s:float"][k] - net[k]) for k in ("median", "p95")}
            tot = {k: float(full["s:float"][k] + inp["total_s:float"][k]) for k in ("median", "p95")}
            out["arms"][arm] = {
                "task": "structural", "dataset": "MiniVess fold-0 mv08", "shape": list(ref.shape),
                "sampling": "ZYX staggered_yz ky=2 kz=2", "n_parameters": _count_params(m), "ensemble_count": 1,
                "has_pg_dc": getattr(m, "pg_dc", None) is not None,
                "input_construction": inp, "network": net, "dc": dc, "total": tot,
                "peak_vram_mb": full["peak_mb"], "repeats": args.repeats,
            }
            print(f"[timing] structural {arm}: total med={tot['median']:.3f}s p95={tot['p95']:.3f}s "
                  f"peak={full['peak_mb']:.1f}MB", flush=True)
            del m
            torch.cuda.empty_cache()

    # ---------------- functional ----------------
    if not args.skip_functional:
        records = json.loads((paths["cache"] / "splits/neurofinder_records.json").read_text())["records"]
        split = json.loads((paths["cache"] / "splits/neurofinder_s1_crosslab.json").read_text())["folds"][0]
        noise_stats = json.loads((paths["cache"] / "noise_stats.json").read_text()) if (paths["cache"] / "noise_stats.json").exists() else {}
        spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
        sample_id = "neurofinder.02.01"
        max_frames = int(args.functional_max_frames)
        in_factors = [float(x) for x in str(args.functional_input_factors).split(",") if x.strip()]
        net_factors = [float(x) for x in str(args.functional_network_factors).split(",") if x.strip()]
        if not in_factors:
            raise ValueError("--functional-input-factors must list at least one photon factor")
        if not net_factors:
            raise ValueError("--functional-network-factors must list at least one photon factor")
        arms = {
            "unet3d_l1_psis_ky4": args.runs_dir / "unet3d_l1_psis_ky4__s0/best.pt",
            "ad_recon_func_psis_ky4_s0": args.runs_dir / "ad_recon_func_psis_ky4__s0/best.pt",
            "lp6x_ad_recon_pg_dc": args.runs_dir / "lp6x_ad_recon_pg_dc__s0/best.pt",
            "lp6x_ad_recon_hard_dc": args.runs_dir / "lp6x_ad_recon_hard_dc__s0/best.pt",
            "lp6x_unet3d_l1_psis": args.runs_dir / "lp6x_unet3d_l1_psis__s0/best.pt",
            "r4_05_mixed_ad_recon_pg_dc": args.r4_runs_dir / "r4_05_mixed_ad_recon_pg_dc__s0/best.pt",
        }
        interp_arms = ("I0_psis_st", "I0_gauss_psis")
        gauss_sigma = 0.8  # R4-02 / eval_neurofinder_phase2 default

        # (1) input construction + analytic interpolation references, at every input factor (CPU)
        inp_by_factor: dict[float, dict[str, Any]] = {}
        pre_by_factor: dict[float, dict[str, Any]] = {}
        for factor in in_factors:
            pre_t, pre, deg, rec = _functional_setup(paths, records, noise_stats, split, spec, factor, sample_id, max_frames)
            pum = float(rec.get("pixel_um", 1.0))
            inp = _time_input_construction(deg, spec, pum, repeats=args.repeats, functional_obs_pipeline=True)
            inp_by_factor[factor] = inp
            pre_by_factor[factor] = pre_t
            print(f"[timing] functional input_construction@{factor:g}x: total med={inp['total_s:float']['median']:.3f}s "
                  f"p95={inp['total_s:float']['p95']:.3f}s shape={pre_t['y_obs'].shape}", flush=True)
            for arm in interp_arms:
                post = _time_interp_post(arm, pre_t, repeats=args.repeats, gauss_sigma=gauss_sigma)
                zero = {"median": 0.0, "p95": 0.0}
                tot = {"median": float(inp["total_s:float"]["median"] + post["median"]),
                       "p95": float(inp["total_s:float"]["p95"] + post["p95"])}
                key = f"{arm}@{factor:g}x"
                n_frames = int(pre_t["y_obs"].shape[0])
                out["arms"][key] = {
                    "task": "functional", "dataset": f"Neurofinder {sample_id} [0,{max_frames})",
                    "shape": list(pre_t["y_obs"].shape), "sampling": "TYX psis ky=4", "photon_factor": factor,
                    "n_parameters": 0, "ensemble_count": 0, "has_pg_dc": False,
                    "input_construction": inp, "post_step": post, "network": zero, "dc": zero, "total": tot,
                    "peak_vram_mb": 0.0, "repeats": args.repeats, "device_executed": "cpu",
                    "alpha_override": float(pre["alpha_override"]),
                    "read_var_override": float(pre["read_var_override"]),
                    "dark_offset_norm": float(pre["dark_offset_norm"]),
                    "note": ("Analytic CPU reference (no learned network, no CUDA context): network=dc=0; "
                             "total = input_construction + post_step. post_step = temporal blend (temporal_blend=0.5) "
                             "for I0_psis_st, or Gaussian smoothing sigma=0.8 on I0 for I0_gauss_psis."),
                    "throughput_fps_median": float(n_frames / max(tot["median"], 1e-9)),
                }
                print(f"[timing] functional {key}: total med={tot['median']:.3f}s p95={tot['p95']:.3f}s "
                      f"post={post['median']:.4f}s (CPU)", flush=True)

        # (2) network + DC, once per arm at each network factor (cost is factor-independent in this tiled forward)
        for factor in net_factors:
            pre_t, pre, deg, rec = _functional_setup(paths, records, noise_stats, split, spec, factor, sample_id, max_frames)
            pum = float(rec.get("pixel_um", 1.0))
            inp = inp_by_factor.get(factor) or _time_input_construction(
                deg, spec, pum, repeats=args.repeats, functional_obs_pipeline=True)
            n_frames = int(pre_t["y_obs"].shape[0])
            for arm, ckpt in arms.items():
                if not ckpt.exists() or (arm == "r4_05_mixed_ad_recon_pg_dc" and not (ckpt.parent / "summary.json").exists()):
                    print(f"[timing] skip incomplete/missing functional arm {arm}: {ckpt}", flush=True)
                    continue
                m = _load_model(ckpt).to(device)
                kw = dict(window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32, voxel_um=(1.0, pum, pum),
                          repeats=args.repeats, alpha_override=float(pre["alpha_override"]),
                          read_var_override=float(pre["read_var_override"]), dark_offset_norm=float(pre["dark_offset_norm"]))
                n = _time_forward_no_dc(m, pre_t, spec, device, **kw)
                full = _time_full(m, pre_t, spec, device, **kw)
                net = n["s:float"]
                dc = {"median": float(full["s:float"]["median"] - net["median"]),
                      "p95": float(full["s:float"]["p95"] - net["p95"])}
                tot = {"median": float(full["s:float"]["median"] + inp["total_s:float"]["median"]),
                       "p95": float(full["s:float"]["p95"] + inp["total_s:float"]["p95"])}
                key = f"{arm}@{factor:g}x"
                out["arms"][key] = {
                    "task": "functional", "dataset": f"Neurofinder {sample_id} [0,{max_frames})",
                    "shape": list(pre["y_obs"].shape), "sampling": "TYX psis ky=4", "photon_factor": factor,
                    "n_parameters": _count_params(m), "ensemble_count": 1,
                    "has_pg_dc": getattr(m, "pg_dc", None) is not None,
                    "input_construction": inp, "network": net, "dc": dc, "total": tot,
                    "peak_vram_mb": full["peak_mb"], "repeats": args.repeats, "device_executed": str(device),
                    "alpha_override": float(pre["alpha_override"]), "read_var_override": float(pre["read_var_override"]),
                    "dark_offset_norm": float(pre["dark_offset_norm"]),
                    "throughput_fps_median": float(n_frames / max(tot["median"], 1e-9)),
                    "note": ("Both PG-DC and Hard-DC are implemented in model.pg_dc (mode='pg_soft' / 'hard'); "
                             "the network stage bypasses them via mode='none' and dc = full - network. "
                             "Input construction is the blind_obs pipeline on the degraded observation at this factor; "
                             "the network/DC forward cost is factor-independent, so other factors reuse this "
                             "network/DC timing with their own input_construction."),
                }
                print(f"[timing] functional {key}: total med={tot['median']:.3f}s p95={tot['p95']:.3f}s "
                      f"net={net['median']:.3f}s dc={dc['median']:.4f}s peak={full['peak_mb']:.1f}MB "
                      f"fps={n_frames / max(tot['median'], 1e-9):.1f}", flush=True)
                m.to("cpu")
                del m
                torch.cuda.empty_cache()

    out_p = assert_v2_writable_path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print("wrote", out_p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
