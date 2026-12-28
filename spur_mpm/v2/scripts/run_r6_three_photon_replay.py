#!/usr/bin/env python3
"""R6 A: lean three-photon metadata validation + frozen-checkpoint replay CLI (CPU only).

Scope (honest and deliberately minimal)
---------------------------------------
No real three-photon data has been acquired in R6.  This CLI provides:
  1. ``--validate-metadata <csv|json>``: check all 32 fields from
     ``reports/v2/r5_20261225/three_photon_fields.csv`` (H1-H5 hardware
     prerequisites, line/frame timestamps, flyback/dwell, true FPS, power,
     depth, FOV, repeats, motion, dark offset and QC).  A row is *accepted as
     real 3P* only if ``采集状态`` is not ``待采集`` and none of the mandatory
     fields is ``待采集``/empty/``NA``.
  2. ``--input <tif|npy>`` + ``--ky {2,4}`` + ``--pattern {psis,static}`` +
     ``--checkpoint <pt>`` + ``--out-dir <dir>``: apply the exact observation
     mask, build obs-only normalized inputs, run a FROZEN R5/R6 checkpoint on
     CPU, and emit physical ADU output + JSON summary.
  3. ``--data-provenance``: defaults to ``PROXY_SMOKE`` and will REFUSE to
     label output as real 3P unless validated 3P metadata is supplied AND
     provenance is explicitly ``VALIDATED_3P``.

Every proxy smoke run is tagged ``PROXY_2P_SMOKE_NOT_3P_DATA``.  No blank
Fig. 6 is produced; all 3P acquisition fields remain ``待采集``.

Usage (CPU-only):
    env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \\
        python -m spur_mpm.v2.scripts.run_r6_three_photon_replay \\
            --validate-metadata reports/v2/r5_20261225/three_photon_fields.csv \\
            --input <proxy_32x64x64.npy> --ky 4 --pattern psis \\
            --checkpoint runs_v2/r5_20261225/r5_t0_corrected_ad_recon_pg_dc__s0/best.pt \\
            --out-dir <out_dir>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from spur_mpm.v2.data.io import apply_robust_norm, read_volume  # noqa: E402
from spur_mpm.v2.sampling import (  # noqa: E402
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    generate_mask,
    interpolate_sparse,
)
from spur_mpm.v2.scripts.eval_neurofinder_phase2 import _load_model, _infer_models  # noqa: E402

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
DEFAULT_FIELDS_CSV = _REPO_ROOT / "reports" / "v2" / "r5_20261225" / "three_photon_fields.csv"
DEFAULT_CHECKPOINT = _REPO_ROOT / "runs_v2" / "r5_20261225" / "r5_t0_corrected_ad_recon_pg_dc__s0" / "best.pt"
PROXY_TAG = "PROXY_2P_SMOKE_NOT_3P_DATA"
PROVENANCE_PROXY = "PROXY_SMOKE"
PROVENANCE_3P = "VALIDATED_3P"

# Mandatory fields for an accepted real 3P acquisition (covering H1-H5 + QC).
MANDATORY_FIELDS = (
    "采集状态", "采集模式", "匿名动物ID", "视野ID", "脑区", "成像深度_um", "钙指示剂",
    "像素尺寸_um_per_px", "Z层距_um", "扫描模式与实际行轨迹", "像素驻留时间_us",
    "行回扫时间_us", "实测帧率_Hz", "激光波长_nm", "样本功率_mW", "PMT或探测器增益",
    "探测器暗底_ADU", "逐行时间戳来源", "逐帧时间戳来源", "刺激类型与编号",
    "运动伪影指标", "漂白率_pct_per_min", "总曝光剂量", "对照条件_行预算",
    "光子减少指标_相对1x", "样本曝光指标_相对1x", "速度指标_实测Hz与相对1x",
    "数据质控结论", "排除原因",
)
PLACEHOLDERS = {"", "待采集", "NA", "N/A", "na", "null", "None", "-"}
NUMERIC_FIELDS = (
    "成像深度_um", "像素尺寸_um_per_px", "Z层距_um", "像素驻留时间_us",
    "行回扫时间_us", "实测帧率_Hz", "激光波长_nm", "样本功率_mW",
    "PMT或探测器增益", "探测器暗底_ADU", "漂白率_pct_per_min",
)
HARDWARE_HINTS = {
    "H1_首行相位": "扫描模式与实际行轨迹",
    "H2_跳行或换相": "扫描模式与实际行轨迹",
    "H3_行帧时间戳": "逐行时间戳来源",
    "H4_切层开销": "Z层距_um",
    "H5_回扫与驻留": "行回扫时间_us",
    "H6_刺激同步": "刺激类型与编号",
    "H7_生理伦理": "备注",
}


def load_field_schema(path: Path = DEFAULT_FIELDS_CSV) -> tuple[list[str], list[dict[str, str]]]:
    """Load the canonical 32-field schema and any example rows."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if len(fields) != 32:
        raise ValueError(f"Expected 32 three-photon fields, got {len(fields)} in {path}")
    return fields, rows


def validate_metadata(
    source: Path,
    *,
    schema_path: Path = DEFAULT_FIELDS_CSV,
) -> dict[str, Any]:
    """Validate CSV/JSON metadata against the 32-field three-photon protocol.

    Returns a structured report with per-row missing fields, hardware checklist
    status and ``n_accepted_real_3p``.  Example/placeholder rows are explicitly
    rejected as real data.
    """
    expected, _ = load_field_schema(schema_path)
    src = Path(source)
    suffix = src.suffix.lower()
    if suffix == ".csv":
        with src.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            actual = list(reader.fieldnames or [])
            rows = list(reader)
    elif suffix == ".json":
        obj = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            obj = obj.get("records", obj.get("rows", [obj]))
        rows = [dict(r) for r in obj]
        actual = list(rows[0].keys()) if rows else []
    else:
        raise ValueError(f"Unsupported metadata extension {suffix!r}; expected .csv or .json")

    missing_cols = [f for f in expected if f not in actual]
    extra_cols = [f for f in actual if f not in expected]
    reports = []
    n_accepted = 0
    for idx, row in enumerate(rows):
        missing = [f for f in MANDATORY_FIELDS if str(row.get(f, "")).strip() in PLACEHOLDERS]
        status = str(row.get("采集状态", "")).strip()
        is_placeholder = status in PLACEHOLDERS or "示例" in str(row.get("备注", "")) or "非真实数据" in str(row.get("备注", ""))
        numeric_bad = []
        for f in NUMERIC_FIELDS:
            val = str(row.get(f, "")).strip()
            if val in PLACEHOLDERS:
                continue
            try:
                float(val)
            except ValueError:
                numeric_bad.append(f)
        accepted = (not missing) and (not numeric_bad) and (not is_placeholder)
        if accepted:
            n_accepted += 1
        hw = {k: ("待采集" if str(row.get(f, "")).strip() in PLACEHOLDERS else "已填")
              for k, f in HARDWARE_HINTS.items()}
        reports.append({
            "row_index": idx, "record_id": str(row.get("记录编号", "")),
            "status": status, "accepted_real_3p": accepted,
            "missing_fields": missing, "numeric_bad_fields": numeric_bad,
            "hardware_checklist": hw,
        })
    return {
        "schema": "spur_mpm_v2_three_photon_fields_32_v1",
        "source": str(src), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "n_expected_fields": len(expected), "n_actual_fields": len(actual),
        "missing_columns": missing_cols, "extra_columns": extra_cols,
        "n_rows": len(rows), "n_accepted_real_3p": n_accepted,
        "rows": reports,
        "verdict": ("VALIDATED_3P" if n_accepted > 0 and not missing_cols else "NO_VALIDATED_3P"),
    }


def load_proxy_slice(
    cache: Path = _REPO_ROOT / "cache_v2",
    sample_id: str = "neurofinder.00.08",
    t_len: int = 32,
    h: int = 64,
    w: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cut a small 2P Neurofinder proxy slice into a temporary directory.

    The caller must delete the temporary directory; the returned movie is
    explicitly labeled ``PROXY_2P_SMOKE_NOT_3P_DATA`` and is NEVER 3P data.
    """
    records = json.loads((cache / "splits" / "neurofinder_records.json").read_text(encoding="utf-8"))["records"]
    rec = next(r for r in records if r["sample_id"] == sample_id)
    movie = np.load(cache / "neurofinder_npy" / f"{sample_id}.npy", mmap_mode="r")
    vol = np.asarray(movie[:t_len, :h, :w], dtype=np.float32)
    return vol, {
        "source_sample_id": sample_id, "source_frame_range": [0, t_len],
        "source_yx_range": [0, h, 0, w], "provenance_tag": PROXY_TAG,
        "fps_hz": float(rec["fps_hz"]), "sha256": hashlib.sha256(vol.tobytes()).hexdigest(),
    }


def replay_frozen_checkpoint(
    movie: np.ndarray,
    *,
    checkpoint: Path,
    ky: int,
    pattern: str,
    out_dir: Path,
    data_provenance: str = PROVENANCE_PROXY,
    metadata_report: dict[str, Any] | None = None,
    norm_stats: dict[str, float] | None = None,
    amp_scale: float | None = None,
) -> dict[str, Any]:
    """Mask + frozen-checkpoint CPU inference -> physical ADU output + JSON summary.

    ``norm_stats`` / ``amp_scale`` are fitted ONLY on the observed pixels of the
    input movie (obs-only), never on any clean reference.  The checkpoint is
    strictly frozen (no gradient, no fine-tuning).
    """
    if int(ky) not in (2, 4):
        raise ValueError(f"--ky must be 2 or 4, got {ky}")
    if pattern not in ("psis", "static"):
        raise ValueError(f"--pattern must be psis or static, got {pattern}")
    if data_provenance == PROVENANCE_3P and not (metadata_report and metadata_report.get("n_accepted_real_3p", 0) > 0):
        raise ValueError("Refusing VALIDATED_3P provenance without validated 3P metadata")

    vol = np.asarray(movie, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D (T,H,W), got {vol.shape}")
    t_tot, h, w = vol.shape
    spec = SamplingSpecV2(axes="TYX", pattern=pattern, ky=int(ky), kz=1, phase_y=0)
    mask = generate_mask(vol.shape, spec, axis0_offset=0)
    y_obs = apply_mask(vol, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="TYX")
    dist = distance_to_observed(mask, axes="TYX", sampling_dy_dz=(1.0, 1.0), normalize_by=float(ky))

    if norm_stats is None:
        # obs-only robust normalization (borders excluded)
        border = max(0, min(8, (h - 1) // 2, (w - 1) // 2))
        interior = np.ones((h, w), dtype=bool)
        if border:
            interior[:border] = False
            interior[-border:] = False
            interior[:, :border] = False
            interior[:, -border:] = False
        sub = y_obs[:: max(1, t_tot // 32)]
        sm = mask[:: max(1, t_tot // 32)]
        samples = np.concatenate([sub[i][sm[i] & interior] for i in range(sub.shape[0]) if np.any(sm[i] & interior)])
        if samples.size == 0:
            samples = sub[sm].ravel()
        lo = float(np.percentile(samples, 1.0))
        hi = float(np.percentile(samples, 99.8))
        norm_stats = {"offset": lo, "scale": max(hi - lo, 1e-6), "dark_b0": 0.0}
    n_clip = np.where(mask, apply_robust_norm(y_obs, norm_stats, clip_min=-0.2, clip_max=4.0), np.float32(0.0)).astype(np.float32)
    precomputed = {"mask": mask, "y_obs": n_clip, "i0": i0, "dist": dist}

    model = _load_model(Path(checkpoint))
    t0 = time.perf_counter()
    with torch.no_grad():
        res = _infer_models([model], n_clip, torch.device("cpu"), window_d=min(32, t_tot),
                            overlap_d=min(8, max(1, t_tot // 8)), tile_xy=min(64, h, w),
                            overlap_xy=8, precomputed_inputs=precomputed)
    infer_s = time.perf_counter() - t0
    mu_norm = np.asarray(res["mu"], dtype=np.float32)
    var_norm = np.maximum(np.asarray(res["var"], dtype=np.float32), 0.0)
    scale = float(amp_scale) if amp_scale is not None else float(norm_stats["scale"])
    mu_adu = mu_norm * scale + float(norm_stats["offset"])
    var_adu = var_norm * (scale ** 2)
    std_adu = np.sqrt(np.maximum(var_adu, 0.0))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "pred_mu_adu.npy", mu_adu.astype(np.float32))
    np.save(out_dir / "pred_std_adu.npy", std_adu.astype(np.float32))
    np.save(out_dir / "obs_mask.npy", mask)
    summary = {
        "data_provenance": data_provenance,
        "proxy_tag": PROXY_TAG if data_provenance == PROVENANCE_PROXY else "",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "ky": int(ky), "pattern": pattern, "input_shape": [int(t_tot), int(h), int(w)],
        "observed_lines": int(mask.sum()), "total_lines": int(t_tot * h),
        "observed_fraction": float(mask[:, :, 0].sum() / max(t_tot * h, 1)),
        "norm_stats": norm_stats, "amp_scale_adu": scale,
        "mu_adu_min": float(np.min(mu_adu)), "mu_adu_max": float(np.max(mu_adu)),
        "mu_adu_mean": float(np.mean(mu_adu)), "mu_adu_std": float(np.std(mu_adu)),
        "std_adu_mean": float(np.mean(std_adu)),
        "cpu_infer_s": float(infer_s),
        "metadata_verdict": (metadata_report or {}).get("verdict", "NO_METADATA"),
        "n_accepted_real_3p": (metadata_report or {}).get("n_accepted_real_3p", 0),
        "frozen_weights_only": True, "device": "cpu",
    }
    (out_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_smoke_demo(*, out_dir: Path, checkpoint: Path, fields_csv: Path, ky: int = 4, pattern: str = "psis") -> dict[str, Any]:
    """End-to-end proxy smoke: metadata validation -> temp proxy -> mask replay -> frozen model."""
    meta = validate_metadata(fields_csv, schema_path=fields_csv)
    proxy, proxy_meta = load_proxy_slice()
    with tempfile.TemporaryDirectory(prefix="r6_3p_proxy_") as td:
        proxy_npy = Path(td) / "proxy_2p_slice.npy"
        np.save(proxy_npy, proxy)
        from spur_mpm.v2.scripts.eval_neurofinder_phase2 import _model_spec
        model = _load_model(Path(checkpoint))
        spec = _model_spec(model)
        del model
        summary = replay_frozen_checkpoint(
            proxy, checkpoint=checkpoint, ky=ky, pattern=pattern, out_dir=out_dir,
            data_provenance=PROVENANCE_PROXY, metadata_report=meta,
        )
        summary["proxy_metadata"] = proxy_meta
        summary["proxy_temp_file_used"] = str(proxy_npy.name)
        summary["proxy_temp_cleaned"] = True  # TemporaryDirectory context cleaned it on exit
        summary["checkpoint_sampling_spec"] = {
            "axes": spec.axes, "pattern": spec.pattern, "ky": spec.ky,
            "kz": spec.kz, "phase_y": spec.phase_y, "phase_order": spec.phase_order,
        }
        (out_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R6 A three-photon metadata + frozen replay CLI (CPU only)")
    p.add_argument("--validate-metadata", type=Path, default=None, help="CSV/JSON metadata to check against 32 fields")
    p.add_argument("--fields-schema", type=Path, default=DEFAULT_FIELDS_CSV)
    p.add_argument("--input", type=Path, default=None, help="Input TIFF or NPY movie (T,H,W)")
    p.add_argument("--ky", type=int, choices=(2, 4), default=4)
    p.add_argument("--pattern", choices=("psis", "static"), default="psis")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--data-provenance", choices=(PROVENANCE_PROXY, PROVENANCE_3P), default=PROVENANCE_PROXY)
    p.add_argument("--proxy-smoke", action="store_true", help="Run end-to-end PROXY_2P_SMOKE_NOT_3P_DATA demo")
    args = p.parse_args(argv)

    meta_report = None
    if args.validate_metadata is not None:
        meta_report = validate_metadata(args.validate_metadata, schema_path=args.fields_schema)
        print(json.dumps({k: v for k, v in meta_report.items() if k != "rows"}, indent=2, ensure_ascii=False))
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "metadata_validation.json").write_text(
                json.dumps(meta_report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.proxy_smoke:
        if args.out_dir is None:
            raise SystemExit("--proxy-smoke requires --out-dir")
        fields_csv = args.validate_metadata if args.validate_metadata is not None else args.fields_schema
        summary = run_smoke_demo(out_dir=args.out_dir, checkpoint=args.checkpoint,
                                 fields_csv=fields_csv, ky=args.ky, pattern=args.pattern)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.input is not None:
        if args.out_dir is None:
            raise SystemExit("--input requires --out-dir")
        movie, _ = read_volume(args.input)
        summary = replay_frozen_checkpoint(
            movie, checkpoint=args.checkpoint, ky=args.ky, pattern=args.pattern,
            out_dir=args.out_dir, data_provenance=args.data_provenance, metadata_report=meta_report,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
