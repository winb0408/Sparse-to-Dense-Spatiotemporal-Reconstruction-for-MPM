#!/usr/bin/env python3
"""R4-05 dev-only (validation movie 00.08) g-blend residual diagnostic.

Following docs/v2_plan/R4_20261223/README.md R4-05 item 3: in the same physical
domain let ``a`` be the validation-preselected strong interpolation
(``I0_gauss_psis``) and ``p`` the final model prediction; evaluate
``a + g (p - a)`` for ``g in {0, 0.5, 1}`` on the development (validation) movie
only, to judge whether the issue is residual amplitude or direction.
``g=0`` is explicitly a fallback to interpolation and is never counted as a
network win.  No test-movie data is read here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spur_mpm.v2.data.io import apply_robust_norm, read_neurofinder_rois
from spur_mpm.v2.isolation import assert_v2_writable_path, resolve_v2_device, v2_paths
from spur_mpm.v2.metrics.functional import evaluate_functional_movie
from spur_mpm.v2.sampling import SamplingSpecV2, gaussian_smooth_baseline
from spur_mpm.v2.scripts.eval_neurofinder_phase2 import (
    _degrade_raw,
    _fit_gauss_sigma,
    _infer_models,
    _load_model,
    _load_raw_source,
    _prepare_obs_only_degraded_inputs,
)


def _key_metrics(fm: dict[str, Any]) -> dict[str, float]:
    out = {}
    for k in ("event_f1", "event_precision", "event_recall", "r", "nrmse", "peak_rel_error",
              "near_abs", "n_rois"):
        if k in fm:
            v = fm[k]
            out[k] = float(v) if isinstance(v, (int, float, np.floating)) else v
    return out


def main(argv=None):
    paths = v2_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs-dir", type=Path, default=paths["runs"] / "phase2_neurofinder")
    ap.add_argument("--ckpt", type=Path, default=paths["runs"] / "r4_20261223/r4_05_mixed_ad_recon_pg_dc__s0/best.pt")
    ap.add_argument("--val-frames", type=int, default=1600)
    ap.add_argument("--frame-start", type=int, default=0, help="dev clip start; 0 = training-time val window [0,1600)")
    ap.add_argument("--factors", default="1,6")
    ap.add_argument("--g-values", default="0,0.5,1")
    ap.add_argument("--out-json", type=Path, default=paths["reports"] / "r4_20261223/r4_05_g_blend_dev.json")
    args = ap.parse_args(argv)
    device = resolve_v2_device({"run": {"device": args.device}}, purpose="r4_05_g_blend")
    records = json.loads((paths["cache"] / "splits/neurofinder_records.json").read_text())["records"]
    split = json.loads((paths["cache"] / "splits/neurofinder_s1_crosslab.json").read_text())["folds"][0]
    noise_stats = json.loads((paths["cache"] / "noise_stats.json").read_text()) if (paths["cache"] / "noise_stats.json").exists() else {}
    by_id = {str(r["sample_id"]): r for r in records}
    val_id = str(split["val"][0])
    rec = by_id[val_id]
    psis = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1)
    pixel_um = float(rec.get("pixel_um", 1.0))
    fps_hz = float(rec.get("fps_hz", 7.5))
    raw, ref, params = _load_raw_source(rec, noise_stats, max_frames=int(args.val_frames), frame_start=int(args.frame_start))
    masks = read_neurofinder_rois(rec["regions_path"], raw.shape[1:])
    model = _load_model(args.ckpt).to(device)
    gs = [float(x) for x in args.g_values.split(",")]
    fs = [float(x) for x in args.factors.split(",")]
    results: dict[str, Any] = {
        "schema": "spur_mpm_v2_r4_05_g_blend_dev_v1",
        "split": "dev/val only", "sample_id": val_id,
        "frame_slice": [int(args.frame_start), int(args.frame_start + raw.shape[0])],
        "a_definition": "I0_gauss_psis (Gaussian baseline sigma fit on validation clip)",
        "p_definition": str(args.ckpt),
        "g_values": gs,
        "note": "g=0 is an explicit fallback to interpolation and must never be counted as a network win.",
        "factors": {},
    }
    for factor in fs:
        deg = _degrade_raw(raw, params, factor, seed=20261209)
        rec_n = dict(rec); rec_n["noise_params"] = dict(params)
        prep = _prepare_obs_only_degraded_inputs(
            rec=rec_n, degraded_raw=deg, spec=psis, pixel_um=pixel_um,
            factor=float(factor), noise_estimation="blind_obs", black_border=16, noise_seed=20261209,
        )
        ref_norm = apply_robust_norm(np.asarray(raw, dtype=np.float32), prep["norm_stats"], clip_min=-0.2, clip_max=4.0)
        sigma = _fit_gauss_sigma(ref_norm, "psis")
        a = gaussian_smooth_baseline(prep["i0"], (sigma, sigma, sigma)).astype(np.float32)
        out = _infer_models(
            [model], ref_norm, device, window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32,
            voxel_um=(1.0, pixel_um, pixel_um),
            alpha_override=float(prep["alpha_override"]),
            read_var_override=float(prep["read_var_override"]),
            precomputed_inputs=prep,
        )
        p = out["mu"].astype(np.float32)
        entry: dict[str, Any] = {
            "sigma_gauss_psis": float(sigma),
            "alpha_override": float(prep["alpha_override"]),
            "read_var_override": float(prep["read_var_override"]),
            "dark_offset_norm": float(prep["dark_offset_norm"]),
            "g": {},
        }
        for g in gs:
            blend = a + g * (p - a)
            fm = evaluate_functional_movie(
                blend.astype(np.float32), ref_norm, masks, pixel_um=pixel_um, fps_hz=fps_hz,
                norm_stats=prep["norm_stats"], match_tol_ms=250.0,
            )
            entry["g"][str(g)] = _key_metrics(fm)
        # pure a and pure p identical to g=0/g=1 entries; also residual diagnostics p-a
        diff = p - a
        entry["residual_stats"] = {
            "mean_abs_p_minus_a": float(np.mean(np.abs(diff))),
            "rms_p_minus_a": float(np.sqrt(np.mean(diff ** 2))),
            "corr_p_a": float(np.corrcoef(p.ravel()[::1024], a.ravel()[::1024])[0, 1]),
            "mean_abs_a_minus_ref": float(np.mean(np.abs(a - ref_norm))),
            "mean_abs_p_minus_ref": float(np.mean(np.abs(p - ref_norm))),
        }
        results["factors"][f"{factor:g}"] = entry
        print(f"[g-blend] f={factor:g}x sigma={sigma:.3f} " + " ".join(
            f"g={g}: F1={entry['g'][str(g)].get('event_f1', float('nan')):.4f} r={entry['g'][str(g)].get('r', float('nan')):.4f} "
            f"nrmse={entry['g'][str(g)].get('nrmse', float('nan')):.4f} near={entry['g'][str(g)].get('near_abs', float('nan')):.4f}"
            for g in gs), flush=True)
    out_p = assert_v2_writable_path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print("wrote", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
