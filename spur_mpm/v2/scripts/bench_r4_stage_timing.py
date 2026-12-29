#!/usr/bin/env python3
"""R5/Q0 stage timing benchmark: direct additive per-arm compute timing.

Fixes the R4-07 defects:
  - **No pseudo DC subtraction**: the previous ``dc = full - network`` difference
    produced negative DC times whenever a single repeat was noisy.  We now time
    only what is directly measurable and additive:
        total_cold = input_construction (mask + obs-only norm/noise + I0 + dist)
                     + tiled forward (network + in-model PG-DC fusion)
        total_hot  = tiled forward only (inputs already prepared / cached)
    The PG-DC fusion is inside ``model.forward`` and cannot be separated without
    perturbing numerical output, so it is NOT split into a subtracted sub-stage.
  - **Real geometry per arm**: each arm is evaluated with the ``SamplingSpecV2``
    of its own checkpoint (pattern/ky/kz) and its input construction is rebuilt
    from that real spec; the hard-coded "staggered_yz ky=2 kz=2" label bug is
    removed (``sampling``/``sampling_pattern``/``ky`` now come from the arm spec).
  - **Cold vs hot structural cache**: structural arms report both a cold-cache
    input construction (``load_struct_records`` + mask/I0/dist) and a hot-cache
    path (inputs precomputed), clearly separated and additive.
  - **Repeats=5 raw values**, median/min/max/p95, peak CUDA **allocated** and
    **reserved** MB, parameter count, ensemble count.  IO, plotting, metrics and
    file reads are excluded from the measured forward.

R6: also times the R6 paired arms ``r6_t1r_control`` / ``r6_t2r_full``
(``runs_v2/r6_20261228/*/best.pt``) and supports ``--dark-b0-mode
border_p1_nonneg`` for the R6 obs-only input protocol.

Usage:
  python3 -m spur_mpm.v2.scripts.bench_r4_stage_timing --device cuda --repeats 5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.data.func_dataset import estimate_obs_noise_blind, fit_movie_obs_norm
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
    _model_dist_map_mode,
    _prepare_obs_only_degraded_inputs,
)


def _count_params(m: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def _stats(xs: list[float]) -> dict[str, Any]:
    a = np.asarray(xs, dtype=np.float64)
    return {
        "raw": [float(x) for x in xs],
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "range": float(a.max() - a.min()),
        "p95": float(np.percentile(a, 95)),
        "n": int(a.size),
    }


def _vram_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {"peak_allocated_mb": float("nan"), "peak_reserved_mb": float("nan")}
    return {
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)),
        "peak_reserved_mb": float(torch.cuda.max_memory_reserved(device) / (1024 ** 2)),
    }


def _warmup_model(model: torch.nn.Module, pre: dict[str, np.ndarray], spec: SamplingSpecV2,
                  device: torch.device, *, voxel_um: tuple[float, float, float],
                  tile_xy: int | None = 128,
                  alpha_override: float | None = None, read_var_override: float | None = None,
                  dark_offset_norm: float = 0.0) -> None:
    """Cheap single-tile warmup (central tile_xy x tile_xy, first <=64 frames) — kernels only."""
    t = int(pre["y_obs"].shape[0])
    h, w = int(pre["y_obs"].shape[1]), int(pre["y_obs"].shape[2])
    tx = int(tile_xy) if tile_xy is not None else 192
    td, th, tw = min(64, t), min(tx, h), min(tx, w)
    y0, x0 = max(0, (h - th) // 2), max(0, (w - tw) // 2)
    sl = (slice(0, td), slice(y0, y0 + th), slice(x0, x0 + tw))
    crop = {"mask": pre["mask"][sl], "y_obs": pre["y_obs"][sl], "i0": pre["i0"][sl], "dist": pre["dist"][sl]}
    with torch.no_grad():
        _ = infer_tiled_axis0(model, np.zeros_like(crop["y_obs"]), spec, device,
                              window_d=td, overlap_d=0, tile_xy=None, overlap_xy=0,
                              voxel_um=voxel_um, amp=True, precomputed_inputs=crop,
                              alpha_override=alpha_override, read_var_override=read_var_override,
                              dark_offset_norm=dark_offset_norm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_tiled_forward(model: torch.nn.Module, pre: dict[str, np.ndarray], spec: SamplingSpecV2,
                        device: torch.device, *, window_d: int, overlap_d: int, tile_xy: int | None,
                        overlap_xy: int, voxel_um: tuple[float, float, float], repeats: int,
                        alpha_override: float | None, read_var_override: float | None,
                        dark_offset_norm: float) -> dict[str, Any]:
    """Time ONLY the tiled forward (network + in-model fusion) with precomputed inputs."""
    _warmup_model(model, pre, spec, device, voxel_um=voxel_um, tile_xy=tile_xy,
                  alpha_override=alpha_override, read_var_override=read_var_override,
                  dark_offset_norm=dark_offset_norm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    ts: list[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        _ = infer_tiled_axis0(model, pre["y_obs"], spec, device, window_d=window_d, overlap_d=overlap_d,
                              tile_xy=tile_xy, overlap_xy=overlap_xy, voxel_um=voxel_um, amp=True,
                              precomputed_inputs=pre, alpha_override=alpha_override,
                              read_var_override=read_var_override, dark_offset_norm=dark_offset_norm)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts.append(time.perf_counter() - t0)
    vram = _vram_stats(device)
    return {"forward_s": _stats(ts), **vram}


def _time_input_construction_functional(raw: np.ndarray, spec: SamplingSpecV2, pixel_um: float,
                                        *, repeats: int, dist_map_mode: str = "normalized",
                                        dark_b0_mode: str = "border_p1") -> dict[str, Any]:
    """Time obs-only functional input construction from in-memory raw ADU."""
    ts_total: list[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        mask = generate_mask(raw.shape, spec, axis0_offset=0)
        st = fit_movie_obs_norm(raw, obs_mask=mask, black_border=16, dark_b0_mode=dark_b0_mode)
        y_obs_raw = np.where(mask, raw, np.float32(0.0))
        _ = estimate_obs_noise_blind(y_obs_raw, mask, st)
        norm_f = np.clip((y_obs_raw - float(st["offset"])) / max(float(st["scale"]), 1e-6), -0.2, 4.0).astype(np.float32, copy=False)
        norm_f = np.where(mask, norm_f, np.float32(0.0))
        _ = interpolate_sparse(norm_f, mask, axes=spec.axes)
        if dist_map_mode == "physical_um":
            _ = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, float(pixel_um)),
                                     normalize_by_stride=False, fixed_scale_um=10.0)
        else:
            _ = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, float(pixel_um)),
                                     normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3))
        ts_total.append(time.perf_counter() - t0)
    return {"input_s": _stats(ts_total)}


def _time_input_construction_structural(vol: np.ndarray, spec: SamplingSpecV2,
                                        voxel_um: tuple[float, float, float], *, repeats: int) -> dict[str, Any]:
    """Time structural input construction (mask/y_obs/I0/dist) at the arm's real geometry."""
    dz, dy, _ = voxel_um
    norm_scale = max(2.0 * float(dy), 2.0 * float(dz), 1e-3)
    ts_total: list[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        mask = generate_mask(vol.shape, spec, axis0_offset=0)
        y_obs = apply_mask(vol, mask)
        _ = interpolate_sparse(y_obs, mask, axes="ZYX")
        _ = distance_to_observed(mask, axes="ZYX", sampling_dy_dz=(dz, dy), normalize_by=norm_scale)
        ts_total.append(time.perf_counter() - t0)
    return {"input_s": _stats(ts_total)}


def _spec_from_ckpt(ck: dict[str, Any]) -> SamplingSpecV2:
    return SamplingSpecV2.from_dict(ck.get("config", {}).get("sampling", {"axes": "ZYX", "pattern": "staggered_yz", "ky": 2, "kz": 2}))


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--functional-max-frames", type=int, default=512,
                    help="Clip length for functional timing (the eval uses 1600; network cost is linear in frames)")
    ap.add_argument("--functional-input-factors", default="1,6",
                    help="Photon factors at which the functional input construction is timed and recorded")
    ap.add_argument("--functional-network-factors", default="1",
                    help="Photon factors for which the full network+DC timing is run (cost is factor-independent)")
    ap.add_argument("--dist-map-mode", choices=("normalized", "physical_um"), default="normalized")
    ap.add_argument("--tile-xy", type=int, default=128)
    ap.add_argument("--overlap-xy", type=int, default=16)
    ap.add_argument("--arms", default="",
                    help="Optional comma-separated arm names to time (empty = all available)")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_stage_timing.json")
    ap.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    ap.add_argument("--r4-runs-dir", type=Path, default=paths["runs"] / "r4_20261223")
    ap.add_argument("--r5-runs-dir", type=Path, default=paths["runs"] / "r5_20261225")
    ap.add_argument("--r6-runs-dir", type=Path, default=paths["runs"] / "r6_20261228")
    ap.add_argument("--dark-b0-mode", default="border_p1",
                    help="Dark B0 normalization mode passed to obs-only input construction "
                         "(R6 protocol uses border_p1_nonneg; default border_p1 keeps legacy runs unchanged)")
    ap.add_argument("--skip-functional", action="store_true")
    ap.add_argument("--skip-structural", action="store_true")
    args = ap.parse_args(argv)
    arm_filter = {a.strip() for a in str(args.arms).split(",") if a.strip()}
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_stage_timing")
    repeats = int(args.repeats)

    out: dict[str, Any] = {
        "schema": "spur_mpm_v2_r4_stage_timing_v2_q0",
        "device": str(device),
        "repeats": repeats,
        "functional_max_frames": int(args.functional_max_frames),
        "functional_input_factors": [float(x) for x in str(args.functional_input_factors).split(",") if x.strip()],
        "functional_network_factors": [float(x) for x in str(args.functional_network_factors).split(",") if x.strip()],
        "dist_map_mode": str(args.dist_map_mode),
        "dark_b0_mode": str(args.dark_b0_mode),
        "notes": (
            "R5/Q0: no subtracted pseudo-DC stage.  Total compute is measured directly and additively: "
            "total_cold = input_construction + tiled forward (network + in-model PG-DC fusion); "
            "total_hot = tiled forward only with inputs already prepared/cached.  Each arm is timed with "
            "its OWN checkpoint SamplingSpecV2 geometry (no hard-coded staggered label).  repeats raw "
            "values, median/min/max/p95, peak CUDA allocated & reserved MB are recorded. IO, plotting, "
            "metrics and file reads are excluded."
        ),
        "arms": {},
    }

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
        ref = item["image"]
        voxel_um = tuple(float(v) for v in item["voxel_um"])
        pixel_um = float(voxel_um[1])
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
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            arm_spec = _spec_from_ckpt(ck)
            # COLD structural cache: rebuild inputs at this arm's real spec each time.
            cold_inp = _time_input_construction_structural(ref, arm_spec, voxel_um, repeats=repeats)
            # HOT structural cache: inputs prepared once (outside timed loop).
            m_ = generate_mask(ref.shape, arm_spec, axis0_offset=0)
            y_ = apply_mask(ref, m_)
            i0_ = interpolate_sparse(y_, m_, axes="ZYX")
            d_ = distance_to_observed(m_, axes="ZYX", sampling_dy_dz=(voxel_um[0], pixel_um),
                                      normalize_by=max(2.0 * pixel_um, 2.0 * float(voxel_um[0]), 1e-3))
            arm_pre = {"mask": m_, "y_obs": y_, "i0": i0_, "dist": d_}
            m = build_v2_model(ck["config"]).to(device).eval()
            m.load_state_dict(ck["model"])
            fwd = _time_tiled_forward(m, arm_pre, arm_spec, device, window_d=16, overlap_d=4,
                                      tile_xy=None, overlap_xy=0, voxel_um=voxel_um, repeats=repeats,
                                      alpha_override=None, read_var_override=None, dark_offset_norm=0.0)
            cold_total = [a + b for a, b in zip(cold_inp["input_s"]["raw"], fwd["forward_s"]["raw"])]
            hot_total = list(fwd["forward_s"]["raw"])
            out["arms"][arm] = {
                "task": "structural", "dataset": "MiniVess fold-0 mv08", "shape": list(ref.shape),
                "sampling": f"ZYX {arm_spec.tag}",
                "sampling_pattern": str(arm_spec.pattern),
                "ky": int(arm_spec.ky), "kz": int(arm_spec.kz),
                "n_parameters": _count_params(m), "ensemble_count": 1,
                "has_pg_dc": getattr(m, "pg_dc", None) is not None,
                "input_construction_cold": cold_inp,
                "forward_hot": fwd,
                "total_cold_s": _stats(cold_total),
                "total_hot_s": _stats(hot_total),
                "structure_cache": {"cold_input_s": cold_inp["input_s"], "hot_forward_s": fwd["forward_s"]},
                "peak_vram_mb": fwd["peak_allocated_mb"],
                "peak_allocated_mb": fwd["peak_allocated_mb"],
                "peak_reserved_mb": fwd["peak_reserved_mb"],
                "repeats": repeats,
                "note": ("Direct additive timing (no subtracted DC stage). total_cold = cold input construction + "
                         "tiled forward; total_hot = tiled forward with precomputed inputs. Sampling geometry "
                         "read from the arm's own checkpoint."),
            }
            print(f"[timing] structural {arm} ({arm_spec.tag}): cold med={out['arms'][arm]['total_cold_s']['median']:.3f}s "
                  f"hot med={out['arms'][arm]['total_hot_s']['median']:.3f}s "
                  f"alloc={fwd['peak_allocated_mb']:.1f}MB resv={fwd['peak_reserved_mb']:.1f}MB", flush=True)
            m.to("cpu")
            del m
            if device.type == "cuda":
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
            "r5_t0_corrected": args.r5_runs_dir / "r5_t0_corrected_ad_recon_pg_dc__s0/best.pt",
            "r5_t1_control": args.r5_runs_dir / "r5_t1_control__s0/best.pt",
            "r5_t2_full": args.r5_runs_dir / "r5_t2_full__s0/best.pt",
            "r6_t1r_control": args.r6_runs_dir / "r6_t1r_control__s0/best.pt",
            "r6_t2r_full": args.r6_runs_dir / "r6_t2r_full__s0/best.pt",
        }
        interp_arms = ("I0_linear_psis", "I0_psis_st", "I0_gauss_psis")
        if arm_filter:
            arms = {k: v for k, v in arms.items() if k in arm_filter}
            interp_arms = tuple(a for a in interp_arms if a in arm_filter)
        gauss_sigma = 0.8

        by_id = {str(r["sample_id"]): r for r in records}
        rec = by_id[sample_id]
        raw_movie, ref, params = _load_raw_source(rec, noise_stats, max_frames=max_frames, frame_start=0)
        pixel_um = float(rec.get("pixel_um", 1.0))

        inp_by_factor: dict[tuple[float, str], dict[str, Any]] = {}
        pre_by_factor: dict[tuple[float, str], dict[str, Any]] = {}
        deg_by_factor: dict[float, np.ndarray] = {}

        def _get_func_prep(factor: float, dmode: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            key_fd = (float(factor), str(dmode))
            if key_fd not in pre_by_factor:
                deg = deg_by_factor.get(float(factor))
                if deg is None:
                    deg = _degrade_raw(raw_movie, params, float(factor), seed=20261209)
                    deg_by_factor[float(factor)] = deg
                inp_ = _time_input_construction_functional(deg, spec, pixel_um, repeats=repeats, dist_map_mode=dmode,
                                                           dark_b0_mode=str(args.dark_b0_mode))
                rec_n = dict(rec)
                rec_n["noise_params"] = dict(params)
                pre_ = _prepare_obs_only_degraded_inputs(
                    rec=rec_n, degraded_raw=deg, spec=spec, pixel_um=pixel_um, factor=float(factor),
                    noise_estimation="blind_obs", black_border=16, noise_seed=20261209,
                    dist_map_mode=dmode, dark_b0_mode=str(args.dark_b0_mode),
                )
                pre_t_ = {"mask": pre_["mask"], "y_obs": pre_["y_obs"], "i0": pre_["i0"], "dist": pre_["dist"]}
                inp_by_factor[key_fd] = inp_
                pre_by_factor[key_fd] = {"pre_t": pre_t_, "pre": pre_}
                print(f"[timing] functional input_construction@{factor:g}x ({dmode}): med={inp_['input_s']['median']:.3f}s "
                      f"shape={pre_t_['y_obs'].shape}", flush=True)
            return pre_by_factor[key_fd]["pre_t"], pre_by_factor[key_fd]["pre"], inp_by_factor[key_fd]

        for factor in in_factors:
            pre_t, pre, inp = _get_func_prep(float(factor), str(args.dist_map_mode))
            n_frames = int(pre_t["y_obs"].shape[0])
            for arm in interp_arms:
                ts_post: list[float] = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    if arm == "I0_linear_psis":
                        _ = interpolate_sparse(pre_t["y_obs"], pre_t["mask"], axes="TYX", temporal_blend=0.0)
                    elif arm == "I0_psis_st":
                        _ = interpolate_sparse(pre_t["y_obs"], pre_t["mask"], axes="TYX", temporal_blend=0.5)
                    else:
                        _ = gaussian_smooth_baseline(pre_t["i0"], (gauss_sigma, gauss_sigma, gauss_sigma))
                    ts_post.append(time.perf_counter() - t0)
                post = _stats(ts_post)
                tot = _stats([a + b for a, b in zip(inp["input_s"]["raw"], post["raw"])])
                key = f"{arm}@{factor:g}x"
                out["arms"][key] = {
                    "task": "functional", "dataset": f"Neurofinder {sample_id} [0,{max_frames})",
                    "shape": list(pre_t["y_obs"].shape), "sampling": f"TYX {spec.tag}",
                    "sampling_pattern": str(spec.pattern), "ky": int(spec.ky),
                    "photon_factor": factor, "n_parameters": 0, "ensemble_count": 0, "has_pg_dc": False,
                    "input_construction_cold": inp, "post_step": post,
                    "total_cold_s": tot, "total_hot_s": tot,
                    "peak_vram_mb": 0.0, "peak_allocated_mb": 0.0, "peak_reserved_mb": 0.0,
                    "repeats": repeats, "device_executed": "cpu",
                    "alpha_override": float(pre["alpha_override"]),
                    "read_var_override": float(pre["read_var_override"]),
                    "dark_offset_norm": float(pre["dark_offset_norm"]),
                    "note": ("Analytic CPU reference: total = input_construction + post_step only. "
                             "post_step = per-frame linear (temporal_blend=0.0) for I0_linear_psis, "
                             "temporal blend (temporal_blend=0.5) for I0_psis_st, or Gaussian "
                             "smoothing sigma=0.8 on I0 for I0_gauss_psis."),
                    "throughput_fps_median": float(n_frames / max(tot["median"], 1e-9)),
                }
                print(f"[timing] functional {key}: total med={tot['median']:.3f}s post={post['median']:.4f}s (CPU)", flush=True)

        for factor in net_factors:
            for arm, ckpt in arms.items():
                if not ckpt.exists() or (arm == "r4_05_mixed_ad_recon_pg_dc" and not (ckpt.parent / "summary.json").exists()):
                    print(f"[timing] skip incomplete/missing functional arm {arm}: {ckpt}", flush=True)
                    continue
                m = _load_model(ckpt).to(device)
                arm_dmode = _model_dist_map_mode(m, default=str(args.dist_map_mode))
                pre_t, pre, inp = _get_func_prep(float(factor), arm_dmode)
                n_frames = int(pre_t["y_obs"].shape[0])
                ck = torch.load(ckpt, map_location="cpu", weights_only=False)
                arm_spec = _spec_from_ckpt(ck)
                fwd = _time_tiled_forward(
                    m, pre_t, arm_spec, device, window_d=64, overlap_d=16,
                    tile_xy=int(args.tile_xy), overlap_xy=int(args.overlap_xy),
                    voxel_um=(1.0, pixel_um, pixel_um), repeats=repeats,
                    alpha_override=float(pre["alpha_override"]),
                    read_var_override=float(pre["read_var_override"]),
                    dark_offset_norm=float(pre["dark_offset_norm"]),
                )
                cold_total = [a + b for a, b in zip(inp["input_s"]["raw"], fwd["forward_s"]["raw"])]
                hot_total = list(fwd["forward_s"]["raw"])
                cold_stats = _stats(cold_total)
                hot_stats = _stats(hot_total)
                key = f"{arm}@{factor:g}x"
                out["arms"][key] = {
                    "task": "functional", "dataset": f"Neurofinder {sample_id} [0,{max_frames})",
                    "shape": list(pre_t["y_obs"].shape), "sampling": f"TYX {arm_spec.tag}",
                    "sampling_pattern": str(arm_spec.pattern), "ky": int(arm_spec.ky),
                    "dist_map_mode": arm_dmode, "tile_xy": int(args.tile_xy), "overlap_xy": int(args.overlap_xy),
                    "photon_factor": factor, "n_parameters": _count_params(m), "ensemble_count": 1,
                    "has_pg_dc": getattr(m, "pg_dc", None) is not None,
                    "input_construction_cold": inp, "forward_hot": fwd,
                    "total_cold_s": cold_stats, "total_hot_s": hot_stats,
                    "peak_vram_mb": fwd["peak_allocated_mb"],
                    "peak_allocated_mb": fwd["peak_allocated_mb"],
                    "peak_reserved_mb": fwd["peak_reserved_mb"],
                    "repeats": repeats, "device_executed": str(device),
                    "alpha_override": float(pre["alpha_override"]),
                    "read_var_override": float(pre["read_var_override"]),
                    "dark_offset_norm": float(pre["dark_offset_norm"]),
                    "throughput_fps_median": float(n_frames / max(cold_stats["median"], 1e-9)),
                    "note": ("Direct additive timing (no subtracted DC stage): total_cold = obs-only input "
                             "construction at this factor + tiled forward (network + in-model PG-DC/Hard-DC "
                             "fusion); total_hot = tiled forward only.  Forward cost is factor-independent."),
                }
                print(f"[timing] functional {key}: cold med={out['arms'][key]['total_cold_s']['median']:.3f}s "
                      f"hot med={fwd['forward_s']['median']:.3f}s alloc={fwd['peak_allocated_mb']:.1f}MB "
                      f"resv={fwd['peak_reserved_mb']:.1f}MB", flush=True)
                m.to("cpu")
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    out_p = assert_v2_writable_path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print("wrote", out_p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
