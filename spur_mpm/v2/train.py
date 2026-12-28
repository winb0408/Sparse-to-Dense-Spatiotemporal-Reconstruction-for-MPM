"""Unified SPUR-MPM v2 trainer with strict optimizer-update / LR synchronization.

Fixes the P0 v1 engineering defects:
1. Training budget is counted strictly in ``optimizer_updates`` (never micro-batches).
   For any ``grad_accum >= 1``, each optimizer update accumulates exactly ``grad_accum``
   micro-batches, executes ONE optimizer step, and advances the cosine LR schedule
   ONCE — guaranteeing identical optimization budgets across all batch/accum settings.
2. Enforces strict runtime isolation via :func:`assert_v2_writable_path`,
   :func:`resolve_v2_device` (bans GPU 2, refuses silent CPU fallback), and
   :func:`check_disk_headroom`.
3. Keeps ``ZYX`` structural and ``TYX`` functional pipelines explicitly separated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from spur_mpm.v2.config import (
    apply_overrides,
    collect_provenance,
    config_hash,
    deep_merge,
    load_config,
    save_json,
)
from spur_mpm.v2.data.func_dataset import FuncClipDataset, FuncWindowDataset, load_func_records
from spur_mpm.v2.data.io import apply_robust_norm
from spur_mpm.v2.data.splits import verify_split_no_leakage
from spur_mpm.v2.data.struct_dataset import (
    StructPatchDataset,
    StructWindowDataset,
    load_struct_records,
)
from spur_mpm.v2.isolation import (
    assert_v2_writable_path,
    check_disk_headroom,
    resolve_v2_device,
)
from spur_mpm.v2.losses.functional import FunctionalFidelityLoss, extract_patch_traces
from spur_mpm.v2.losses.structural import StructuralFidelityLoss
from spur_mpm.v2.metrics.image import psnr_np
from spur_mpm.v2.models.registry import build_v2_model, count_parameters
from spur_mpm.v2.models.vessel_seg3d import build_vessel_seg_model
from spur_mpm.v2.physics.pg_dc import estimate_poisson_gaussian_params
from spur_mpm.v2.sampling import SamplingSpecV2
from spur_mpm.v2.seeding import seed_worker, set_seed

__all__ = [
    "build_v2_loss",
    "build_cosine_warmup_scheduler",
    "validate_v2",
    "train_v2_from_datasets",
    "run_v2_training",
    "main",
]


def build_v2_loss(cfg: dict[str, Any]) -> torch.nn.Module:
    axes = str(cfg["sampling"]["axes"]).upper()
    lcfg = cfg.get("loss", {})
    if axes == "ZYX":
        return StructuralFidelityLoss(
            use_nll=bool(lcfg.get("use_nll", True)),
            beta_nll=float(lcfg.get("beta_nll", 0.5)),
            w_miss=float(lcfg.get("w_miss", 1.0)),
            w_grad=float(lcfg.get("w_grad", 0.25)),
            w_topo=float(lcfg.get("w_topo", 0.20)),
            z_grad_weight=float(lcfg.get("z_grad_weight", 0.20)),
            cldice_iters=int(lcfg.get("cldice_iters", 5)),
        )
    if axes == "TYX":
        # R5/Q0: loss.func_loss_weight (default 1.0 = current behaviour) scales
        # only the functional-fidelity terms (w_hp / w_dt / w_corr / w_anti_bleed)
        # by pre-multiplying their weights here, so the loss module API stays
        # unchanged (T1 sets 0.0 = functional loss OFF; T2 sets 1.0).
        flw = float(lcfg.get("func_loss_weight", 1.0))
        if not math.isfinite(flw) or flw < 0.0:
            raise ValueError(f"loss.func_loss_weight must be finite and >= 0, got {flw}")
        return FunctionalFidelityLoss(
            use_nll=bool(lcfg.get("use_nll", True)),
            beta_nll=float(lcfg.get("beta_nll", 0.5)),
            w_miss=float(lcfg.get("w_miss", 1.0)),
            w_hp=float(lcfg.get("w_hp", 0.50)) * flw,
            w_dt=float(lcfg.get("w_dt", 0.30)) * flw,
            w_corr=float(lcfg.get("w_corr", 0.25)) * flw,
            w_anti_bleed=float(lcfg.get("w_anti_bleed", 0.25)) * flw,
            hp_window=int(lcfg.get("hp_window", 25)),
            patch_size=int(lcfg.get("patch_size", 8)),
            temporal_pool_size=int(lcfg.get("temporal_pool_size", 4)),
            rising_boost=float(lcfg.get("rising_boost", 1.5)),
            neighbor_boost=float(lcfg.get("neighbor_boost", 2.0)),
        )
    raise ValueError(f"Unsupported axes {axes!r}")


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_updates: int,
    warmup_updates: int = 0,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine decay with linear warmup strictly indexed by optimizer updates."""
    total = max(1, int(total_updates))
    warmup = max(0, min(int(warmup_updates), total - 1))
    min_r = float(np.clip(min_lr_ratio, 0.0, 1.0))

    def _lr_lambda(update_idx: int) -> float:
        # update_idx starts at 0 before first update, reaches total after last update
        if warmup > 0 and update_idx < warmup:
            return float(update_idx + 1) / float(warmup)
        denom = max(1, total - warmup)
        prog = min(1.0, max(0.0, float(update_idx - warmup) / float(denom)))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_r + (1.0 - min_r) * cos_val

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _autocast_dtype(amp_dtype: str | torch.dtype | None = None) -> torch.dtype:
    """Resolve AMP autocast dtype.  ``bf16`` (default for stability) or ``fp16``."""
    if amp_dtype is None:
        return torch.bfloat16
    if isinstance(amp_dtype, torch.dtype):
        return amp_dtype
    name = str(amp_dtype).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}; use 'bf16' or 'fp16'")


def _forward_batch(
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    *,
    amp: bool,
    amp_dtype: str | torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    y_obs = batch["y_obs"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    i0 = batch["i0"].to(device, non_blocking=True)
    dist_map = batch["dist_map"].to(device, non_blocking=True)
    target = batch["target"].to(device, non_blocking=True)
    cond = batch["cond"].to(device, non_blocking=True) if "cond" in batch else None
    alpha_override = batch.get("alpha_override")
    read_var_override = batch.get("read_var_override")
    dark_offset_norm = batch.get("dark_offset_norm", 0.0)
    if torch.is_tensor(alpha_override):
        alpha_override = alpha_override.to(device, non_blocking=True)
    if torch.is_tensor(read_var_override):
        read_var_override = read_var_override.to(device, non_blocking=True)
    if torch.is_tensor(dark_offset_norm):
        dark_offset_norm = dark_offset_norm.to(device, non_blocking=True)

    with torch.autocast(
        device_type=device.type,
        dtype=_autocast_dtype(amp_dtype),
        enabled=amp and device.type == "cuda",
    ):
        out = model(
            y_obs, mask, i0, dist_map, cond=cond,
            alpha_override=alpha_override,
            read_var_override=read_var_override,
            dark_offset_norm=dark_offset_norm,
        )
    # Cast outputs to float32 for numerically exact loss & variance evaluation
    out_f32 = {k: v.float() for k, v in out.items()}
    return out_f32, target.float(), mask.float()


def _load_optional_frozen_seg_head(cfg: dict[str, Any], device: torch.device) -> torch.nn.Module | None:
    ckpt_str = cfg.get("loss", {}).get("frozen_seg_head_ckpt")
    if not ckpt_str:
        return None
    ck_path = Path(str(ckpt_str))
    if not ck_path.exists():
        raise FileNotFoundError(f"Configured loss.frozen_seg_head_ckpt does not exist: {ck_path}")
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    # StructuralFidelityLoss applies torch.sigmoid(seg_head(mu)), so return_prob=False (raw logits)
    seg_head = build_vessel_seg_model(
        str(ck["arch"]),
        base_ch=int(ck.get("base_ch", 24)),
        return_prob=False,
    ).to(device)
    seg_head.load_state_dict(ck["model"])
    seg_head.eval()
    for p in seg_head.parameters():
        p.requires_grad_(False)
    return seg_head


def _active_patch_func_metrics(
    mu: torch.Tensor,
    target: torch.Tensor,
    patch_size: int = 8,
    *,
    val_peak_align_gt: bool = False,
) -> tuple[float, float]:
    """Compute active-patch ΔF/F Pearson r and peak-amplitude fidelity for TYX validation (R1-11).

    R6/Q3: when ``val_peak_align_gt=True`` the prediction peak amplitude is read
    at the GROUND-TRUTH peak frame ``t_gt = argmax(gt)``:
    ``p_amp = pt[t_gt] - P20(pt)`` and ``g_amp = gt[t_gt] - P20(gt)``.  This
    prevents early under-trained high-frequency noise spikes from winning a
    fake ``max(pt) - P20(pt)`` peak-fidelity score (R5 T1@u300 / T2@u600
    selection-inversion bug).  Default ``False`` keeps the legacy behaviour
    bit-identical for old tests and checkpoints.
    """
    if mu.shape[2] < 4:
        return 0.0, 0.0
    p_tr, _, _ = extract_patch_traces(mu, patch_size=patch_size)
    t_tr, _, _ = extract_patch_traces(target, patch_size=patch_size)
    p_np = p_tr.detach().cpu().numpy()  # (B, N, T)
    t_np = t_tr.detach().cpu().numpy()
    corrs, peak_fids = [], []
    for b in range(p_np.shape[0]):
        stds = np.std(t_np[b], axis=-1)
        k = max(1, int(round(0.25 * len(stds))))
        top = np.argsort(stds)[-k:]
        for idx in top:
            pt, gt = p_np[b, idx], t_np[b, idx]
            if np.std(gt) < 1e-5:
                continue
            pc, gc = pt - pt.mean(), gt - gt.mean()
            denom = float(np.linalg.norm(pc) * np.linalg.norm(gc))
            r = float(np.dot(pc, gc) / denom) if denom > 1e-12 else 0.0
            corrs.append(r)
            g_base = float(np.percentile(gt, 20.0))
            p_base = float(np.percentile(pt, 20.0))
            if val_peak_align_gt:
                t_gt = int(np.argmax(gt))
                g_amp = float(gt[t_gt] - g_base)
                p_amp = float(pt[t_gt] - p_base)
            else:
                g_amp = float(np.max(gt) - g_base)
                p_amp = float(np.max(pt) - p_base)
            if g_amp > 1e-5:
                rel_err = abs(p_amp - g_amp) / g_amp
                peak_fids.append(max(0.0, 1.0 - rel_err))
    return (
        float(np.mean(corrs)) if corrs else 0.0,
        float(np.mean(peak_fids)) if peak_fids else 0.0,
    )


def _nll_decomposition(mu: np.ndarray, var: np.ndarray, target: np.ndarray, obs_mask: np.ndarray) -> dict[str, float]:
    """R4-01 P1-2: decompose UNCLIPPED evaluation Gaussian NLL into bright/dark and obs/missing."""
    mu = np.asarray(mu, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 1e-8)
    target = np.asarray(target, dtype=np.float64)
    obs = np.asarray(obs_mask, dtype=bool)
    sq = (mu - target) ** 2
    nll = 0.5 * (sq / var + np.log(2.0 * np.pi * var))
    dark = mu <= 0.0
    out: dict[str, float] = {"nll_all": float(np.mean(nll)) if nll.size else float("nan")}
    groups = {
        "obs": obs,
        "missing": ~obs,
        "obs_bright": obs & ~dark,
        "obs_dark": obs & dark,
        "missing_bright": (~obs) & ~dark,
        "missing_dark": (~obs) & dark,
    }
    for name, sel in groups.items():
        if sel.any():
            out[f"nll_{name}"] = float(np.mean(nll[sel]))
            out[f"frac_{name}"] = float(np.mean(sel))
            out[f"var_p50_{name}"] = float(np.median(var[sel]))
            out[f"var_min_{name}"] = float(np.min(var[sel]))
            out[f"sq_mean_{name}"] = float(np.mean(sq[sel]))
        else:
            out[f"nll_{name}"] = float("nan")
            out[f"frac_{name}"] = 0.0
            out[f"var_p50_{name}"] = float("nan")
            out[f"var_min_{name}"] = float("nan")
            out[f"sq_mean_{name}"] = float("nan")
    return out


@torch.no_grad()
def validate_v2(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    *,
    axes: str,
    amp: bool = True,
    max_batches: int | None = None,
    seg_head: torch.nn.Module | None = None,
    amp_dtype: str | torch.dtype | None = None,
    val_peak_align_gt: bool = False,
) -> dict[str, float]:
    """Evaluate validation loss, full & missing-only PSNR, NLL, and TYX active-patch ΔF/F score.

    R4-01 P1-2: the training objective ``val_loss`` is reported separately from the
    unclipped evaluation Gaussian NLL ``val_nll`` (computed on the raw model output
    variance, never clipped), together with bright/dark and observed/missing
    decomposition so a dark-region variance collapse cannot hide inside a mean.

    R6/Q3: ``val_peak_align_gt=True`` reads the prediction peak amplitude at the
    ground-truth peak frame (noise-spike-proof peak fidelity).
    """
    model.eval()
    losses, psnr_full, psnr_miss, nll_vals = [], [], [], []
    func_corrs, func_pfids = [], []
    decomp: dict[str, list[float]] = {}
    # R4-05: per-photon-factor validation breakdown (keyed by str(factor), e.g. "1.0", "6.0").
    per_f: dict[str, dict[str, list[float]]] = {}

    def _vf_bucket(key: str) -> dict[str, list[float]]:
        return per_f.setdefault(
            key,
            {"loss": [], "psnr_full": [], "psnr_missing": [], "nll": [], "corr": [], "pfid": [], "decomp": {}},
        )

    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        out, target, mask = _forward_batch(model, batch, device, amp=amp, amp_dtype=amp_dtype)
        if axes == "ZYX":
            gt_mask = batch["gt_mask"].to(device) if batch.get("has_gt_mask", torch.tensor(False)).any() else None
            res = criterion(out, target, mask, gt_seg_mask=gt_mask, seg_head=seg_head)
        else:
            res = criterion(out, target, mask)
            fc, fp = _active_patch_func_metrics(
                out["mu"], target, val_peak_align_gt=bool(val_peak_align_gt),
            )
            func_corrs.append(fc)
            func_pfids.append(fp)
        losses.append(float(res["loss"].item()))
        vf_raw = batch.get("val_factor")
        if torch.is_tensor(vf_raw):
            vf_list = vf_raw.detach().cpu().numpy().tolist()
        elif isinstance(vf_raw, (list, tuple)):
            vf_list = list(vf_raw)
        elif vf_raw is None:
            vf_list = [None] * int(out["mu"].shape[0])
        else:
            vf_list = [vf_raw] * int(out["mu"].shape[0])
        # R6/Q3 fix: the previous ``if axes == "TYX" and per_f:`` guard skipped
        # the FIRST validation batch (bi=0), because ``per_f`` was still empty
        # before the loop body populated it — silently dropping bi=0 from
        # ``val_per_factor`` and ``val_joint_func_score``.
        vf = vf_list

        mu_np = out["mu"].detach().cpu().numpy()
        tgt_np = target.detach().cpu().numpy()
        msk_np = mask.detach().cpu().numpy() > 0.5
        var_np = np.maximum(out["var"].detach().cpu().numpy(), 1e-8)
        # Per-sample functional metrics so a mixed-factor batch attributes each
        # sample to its own factor bucket (identical to batch mean when B=1).
        per_sample_func: list[tuple[float, float]] | None = None
        if axes == "TYX" and any(v is not None for v in vf_list):
            per_sample_func = [
                _active_patch_func_metrics(
                    out["mu"][i:i + 1], target[i:i + 1], val_peak_align_gt=bool(val_peak_align_gt),
                )
                for i in range(mu_np.shape[0])
            ]

        for i in range(mu_np.shape[0]):
            pf = psnr_np(mu_np[i, 0], tgt_np[i, 0], data_range=1.0)
            psnr_full.append(pf)
            miss = ~msk_np[i, 0]
            pm = psnr_np(mu_np[i, 0], tgt_np[i, 0], mask=miss, data_range=1.0) if miss.any() else float("nan")
            if miss.any():
                psnr_miss.append(pm)
            sq = (mu_np[i, 0] - tgt_np[i, 0]) ** 2
            nll_i = float(np.mean(0.5 * (sq / var_np[i, 0] + np.log(2.0 * np.pi * var_np[i, 0]))))
            nll_vals.append(nll_i)
            d = _nll_decomposition(mu_np[i, 0], var_np[i, 0], tgt_np[i, 0], msk_np[i, 0])
            for k, v in d.items():
                decomp.setdefault(k, []).append(v)
            if vf is not None and i < len(vf) and vf[i] is not None:
                fb = _vf_bucket(str(vf[i]))
                fb["loss"].append(float(res["loss"].item()))
                fb["psnr_full"].append(float(pf))
                if np.isfinite(pm):
                    fb["psnr_missing"].append(float(pm))
                fb["nll"].append(nll_i)
                if axes == "TYX" and per_sample_func is not None:
                    fb["corr"].append(float(per_sample_func[i][0]))
                    fb["pfid"].append(float(per_sample_func[i][1]))
                for k, v in d.items():
                    fb["decomp"].setdefault(k, []).append(v)

    model.train()
    out_m = {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_psnr_full": float(np.mean(psnr_full)) if psnr_full else float("nan"),
        "val_psnr_missing": float(np.mean(psnr_miss)) if psnr_miss else float("nan"),
        "val_nll": float(np.mean(nll_vals)) if nll_vals else float("nan"),
        "val_nll_decomposition": {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in decomp.items()},
        "n_val_batches": float(len(losses)),
    }
    if axes == "TYX":
        mc = float(np.mean(func_corrs)) if func_corrs else 0.0
        mp = float(np.mean(func_pfids)) if func_pfids else 0.0
        out_m["val_active_patch_corr"] = mc
        out_m["val_peak_fidelity"] = mp
        out_m["val_func_score"] = 0.6 * mc + 0.4 * mp
    if per_f:
        per_out: dict[str, Any] = {}
        joint_scores: list[float] = []
        for key in sorted(per_f, key=lambda x: float(x)):
            fb = per_f[key]
            fdict: dict[str, Any] = {
                "n_batches": float(len(fb["loss"])),
                "val_loss": float(np.mean(fb["loss"])) if fb["loss"] else float("nan"),
                "val_psnr_full": float(np.mean(fb["psnr_full"])) if fb["psnr_full"] else float("nan"),
                "val_psnr_missing": float(np.mean(fb["psnr_missing"])) if fb["psnr_missing"] else float("nan"),
                "val_nll": float(np.mean(fb["nll"])) if fb["nll"] else float("nan"),
            }
            if axes == "TYX":
                f_c = float(np.mean(fb["corr"])) if fb["corr"] else 0.0
                f_p = float(np.mean(fb["pfid"])) if fb["pfid"] else 0.0
                fdict["val_active_patch_corr"] = f_c
                fdict["val_peak_fidelity"] = f_p
                fdict["val_func_score"] = 0.6 * f_c + 0.4 * f_p
                joint_scores.append(fdict["val_func_score"])
            fdict["val_nll_decomposition"] = {
                k: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"))
                for k, v in fb["decomp"].items()
            }
            per_out[key] = fdict
        out_m["val_per_factor"] = per_out
        if axes == "TYX" and joint_scores:
            # R4-05 frozen joint cross-photon selection score: equal-weight mean over
            # the fixed validation factors (1x and 6x): 0.5*(score_1x + score_6x).
            out_m["val_joint_func_score"] = float(np.mean(joint_scores))
    return out_m


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def train_v2_from_datasets(
    cfg: dict[str, Any],
    train_ds,
    val_ds,
    *,
    out_root: str | Path = "runs_v2",
    run_name: str | None = None,
    norm_stats: dict[str, float] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Core SPUR-MPM v2 training loop with exact optimizer-update counting."""
    safe_root = assert_v2_writable_path(out_root)
    safe_root.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(safe_root, min_free_gb=float(cfg.get("run", {}).get("min_free_gb", 2.0)), strict=True)

    device = resolve_v2_device(cfg, purpose="spur_v2_train")
    seed = int(cfg.get("run", {}).get("seed", 0))
    set_seed(seed)

    axes = str(cfg["sampling"]["axes"]).upper()
    spec = SamplingSpecV2.from_dict(cfg["sampling"])
    model = build_v2_model(cfg).to(device)
    criterion = build_v2_loss(cfg).to(device)
    seg_head = _load_optional_frozen_seg_head(cfg, device) if axes == "ZYX" else None
    n_params = count_parameters(model)

    tcfg = cfg["train"]
    total_updates = int(tcfg["optimizer_updates"])
    warmup_updates = int(tcfg.get("warmup_updates", 0))
    grad_accum = max(1, int(tcfg.get("grad_accum", 1)))
    batch_size = max(1, int(tcfg.get("batch_size", 4)))
    lr = float(tcfg.get("lr", 3e-4))
    min_lr_ratio = float(tcfg.get("min_lr_ratio", 0.01))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    amp = bool(tcfg.get("amp", True)) and (device.type == "cuda")
    amp_dtype_name = str(tcfg.get("amp_dtype", "bf16")).lower()
    amp_dtype = _autocast_dtype(amp_dtype_name)
    log_every = max(1, int(tcfg.get("log_every_updates", 20)))
    val_every = max(1, int(tcfg.get("val_every_updates", 100)))
    ckpt_every = max(1, int(tcfg.get("ckpt_every_updates", 250)))
    num_workers = int(tcfg.get("num_workers", 0))
    # R6/Q3: do not write ``best.pt`` before this many optimizer updates (the
    # early dense-validation window selects under-trained noise-spike models).
    min_best_update = max(0, int(tcfg.get("min_best_update", 0)))
    val_peak_align_gt = bool(tcfg.get("val_peak_align_gt", False))

    name = run_name or f"{cfg.get('experiment', 'v2')}__{cfg['model']['name']}__{spec.tag}__s{seed}"
    run_dir = assert_v2_writable_path(safe_root / name)
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = deep_merge(
        cfg,
        {
            "resolved": {
                "axes": axes,
                "sampling_tag": spec.tag,
                "n_parameters": n_params,
                "effective_batch_size": batch_size * grad_accum,
                "optimizer_updates": total_updates,
                "total_micro_steps": total_updates * grad_accum,
                "device": str(device),
                "amp_active": amp,
                "amp_dtype": amp_dtype_name,
                "min_best_update": int(min_best_update),
                "val_peak_align_gt": bool(val_peak_align_gt),
            }
        },
    )
    save_json(run_dir / "config_resolved.json", resolved_cfg)
    save_json(run_dir / "provenance.json", collect_provenance(config=resolved_cfg))
    if norm_stats is not None:
        save_json(run_dir / "norm_stats.json", norm_stats)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= batch_size,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, min(batch_size, len(val_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = build_cosine_warmup_scheduler(
        opt,
        total_updates=total_updates,
        warmup_updates=warmup_updates,
        min_lr_ratio=min_lr_ratio,
    )
    # GradScaler is only meaningful for float16 autocast; bfloat16 has FP32 exponent range.
    use_grad_scaler = bool(amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    start_update = 0
    best_psnr_miss = float("-inf")
    resume_path = run_dir / "resume.pt"
    resume_micro_offset = 0
    resume_epoch: int | None = None
    if resume and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_update = int(ck["update"])
        best_psnr_miss = float(ck["best_psnr_miss"])
        # R5/Q0 Fix G: restore the data cursor (halved-epoch micro-step offset)
        # and the generator RNG state saved alongside the optimizer state.
        resume_micro_offset = int(ck.get("micro_steps_executed", start_update * grad_accum))
        resume_epoch = ck.get("epoch")
        if resume_epoch is None:
            resume_epoch = (resume_micro_offset // max(1, batch_size)) // max(1, (512 if hasattr(train_ds, "clips_per_epoch") else len(train_ds)))
        if "rng" in ck and ck["rng"] is not None:
            try:
                rng_state = ck["rng"]
                if isinstance(rng_state, dict) and "torch_generator" in rng_state:
                    g.set_state(rng_state["torch_generator"])
            except Exception:
                pass

    micro_per_epoch = max(1, len(train_loader))
    total_micro_before = resume_micro_offset
    epoch = int(resume_epoch) if resume_epoch is not None else (total_micro_before // micro_per_epoch)
    micro_skip = int(total_micro_before % micro_per_epoch) if resume and resume_path.exists() else 0

    def _micro_iter():
        nonlocal epoch
        first = True
        while True:
            if hasattr(train_ds, "set_epoch"):
                train_ds.set_epoch(epoch)
            skip_n = micro_skip if first else 0
            first = False
            for bi, b in enumerate(train_loader):
                if bi < skip_n:
                    continue
                yield b
            epoch += 1

    stream = _micro_iter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    lr_history: list[float] = []
    effective_updates = start_update
    amp_skipped_steps = 0
    optimizer_steps_executed = start_update
    micro_steps_executed = start_update * grad_accum
    nan_stop_update: int | None = None
    nan_stop_reason: str | None = None
    model.train()

    for update in range(start_update + 1, total_updates + 1):
        opt.zero_grad(set_to_none=True)
        accum_scalars: dict[str, float] = {}

        for _ in range(grad_accum):
            batch = next(stream)
            out, target, mask = _forward_batch(model, batch, device, amp=amp, amp_dtype=amp_dtype)
            if axes == "ZYX":
                has_gt = batch.get("has_gt_mask", torch.tensor(False))
                gt_mask = batch["gt_mask"].to(device) if bool(torch.as_tensor(has_gt).any()) else None
                res = criterion(out, target, mask, gt_seg_mask=gt_mask, seg_head=seg_head)
            else:
                res = criterion(out, target, mask)

            loss = res["loss"] / float(grad_accum)
            scaler.scale(loss).backward()
            micro_steps_executed += 1

            for k, v in res.items():
                accum_scalars[k] = accum_scalars.get(k, 0.0) + float(v.detach().item()) / float(grad_accum)

        scaler.unscale_(opt)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scale_before = scaler.get_scale() if use_grad_scaler else 1.0
        scaler.step(opt)
        scaler.update()
        scale_after = scaler.get_scale() if use_grad_scaler else 1.0
        # R4-01 P1-2: a step counts as an EFFECTIVE optimizer update only when
        # AMP did not skip it (scale unchanged and positive).  A skipped step
        # (scale_after < scale_before, or scale collapsed to 0) must NOT advance
        # the cosine LR schedule and MUST be counted separately.  With
        # scale==0, GradScaler skips every future step; count those explicitly
        # and stop rather than burning GPU cycles on NaN weights.
        amp_skipped = bool(use_grad_scaler and ((scale_after < scale_before) or (scale_after <= 0.0)))
        step_finite = bool(np.isfinite(float(accum_scalars.get("loss", float("nan")))))
        if amp_skipped or not step_finite:
            amp_skipped_steps += 1
        else:
            effective_updates += 1
            optimizer_steps_executed = effective_updates
            if (not use_grad_scaler) or (scale_after >= scale_before and scale_after > 0.0):
                sched.step()
        # Release the final micro-batch graph before starting the next
        # optimizer update. Keeping these references alive across updates can
        # cause allocator growth with batch_size=1.
        del out, target, mask, res, loss, batch

        # Record LR used for this optimizer update
        lr_used = float(opt.param_groups[0]["lr"])
        lr_history.append(lr_used)

        if not step_finite or scale_after <= 0.0 or not all(
            torch.isfinite(p).all() for p in model.parameters()
        ):
            nan_stop_update = update
            nan_stop_reason = (
                "non_finite_loss" if not step_finite
                else ("amp_scale_zero" if amp and scale_after <= 0.0 else "non_finite_parameters")
            )
            _append_jsonl(run_dir / "train_log.jsonl", {
                "update": update,
                "micro_steps": micro_steps_executed,
                "lr": lr_used,
                "lr_next": float(opt.param_groups[0]["lr"]),
                "elapsed_s": round(time.monotonic() - t_start, 2),
                "effective_updates": effective_updates,
                "amp_skipped_steps": amp_skipped_steps,
                "nan_stop": nan_stop_reason,
                **{k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else v) for k, v in accum_scalars.items()},
            })
            print(f"EARLY STOP at update {update}: {nan_stop_reason}; effective_updates={effective_updates}, amp_skipped={amp_skipped_steps}", flush=True)
            break

        if update == 1 or update % log_every == 0 or update == total_updates:
            row = {
                "update": update,
                "micro_steps": micro_steps_executed,
                "lr": lr_used,
                "lr_next": float(opt.param_groups[0]["lr"]),
                "elapsed_s": round(time.monotonic() - t_start, 2),
                "effective_updates": effective_updates,
                "amp_skipped_steps": amp_skipped_steps,
                "scale": scale_after,
                **{k: round(v, 6) for k, v in accum_scalars.items()},
            }
            _append_jsonl(run_dir / "train_log.jsonl", row)

        # R4-01 P1-2: dense validation during the first 800 updates to catch
        # early divergence/NaN cascades that coarse 400-step logging misses.
        dense_val = update <= 800 and (update % 100 == 0)
        if update % val_every == 0 or dense_val or update == total_updates:
            vm = validate_v2(
                model, val_loader, criterion, device, axes=axes, amp=amp,
                seg_head=seg_head, amp_dtype=amp_dtype, val_peak_align_gt=val_peak_align_gt,
            )
            vm["update"] = float(update)
            _append_jsonl(run_dir / "val_log.jsonl", vm)
            if axes == "TYX" and "val_joint_func_score" in vm and np.isfinite(vm["val_joint_func_score"]):
                # R4-05: cross-photon joint selection (equal-weight mean over fixed 1x/6x val factors)
                score = float(vm["val_joint_func_score"])
            elif axes == "TYX" and "val_func_score" in vm and np.isfinite(vm["val_func_score"]):
                # R1-11: select best.pt in functional mode by active-patch ΔF/F correlation + peak fidelity
                score = float(vm["val_func_score"])
            else:
                score = vm["val_psnr_missing"] if np.isfinite(vm["val_psnr_missing"]) else vm["val_psnr_full"]
            # R6/Q3: still log every validation point, but forbid writing
            # ``best.pt`` while update < min_best_update (early noise-spike
            # models must never win selection).  ``best_psnr_miss`` is only
            # advanced once the guard is passed.
            if (update >= min_best_update) and (score > best_psnr_miss):
                best_psnr_miss = score
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": resolved_cfg,
                        "norm_stats": norm_stats,
                        "update": update,
                        "val": vm,
                    },
                    run_dir / "best.pt",
                )

        if update % ckpt_every == 0:
            snap = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "update": update,
                "best_psnr_miss": best_psnr_miss,
                "micro_steps_executed": int(micro_steps_executed),
                "epoch": int(epoch),
                "rng": {"torch_generator": g.get_state()},
            }
            tmp_ckpt = run_dir / "resume.pt.tmp"
            torch.save(snap, tmp_ckpt)
            os.replace(tmp_ckpt, resume_path)

    torch.save(
        {
            "model": model.state_dict(),
            "config": resolved_cfg,
            "norm_stats": norm_stats,
            "update": optimizer_steps_executed,
            "effective_updates": effective_updates,
            "amp_skipped_steps": amp_skipped_steps,
            "nan_stop_update": nan_stop_update,
            "nan_stop_reason": nan_stop_reason,
        },
        run_dir / "last.pt",
    )

    # Recompute final validation report; if training stopped early on NaN the
    # weights are invalid, so report NaN rather than pretending a finite score.
    if nan_stop_update is not None and nan_stop_reason in ("non_finite_parameters", "amp_scale_zero"):
        final_val = {"val_loss": float("nan"), "val_nll": float("nan"), "nan_stop": True}
    else:
        final_val = validate_v2(
            model, val_loader, criterion, device, axes=axes, amp=amp,
            seg_head=seg_head, amp_dtype=amp_dtype, val_peak_align_gt=val_peak_align_gt,
        )
    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_name": name,
        "axes": axes,
        "model": cfg["model"]["name"],
        "n_parameters": n_params,
        "sampling": spec.tag,
        "amp_dtype": amp_dtype_name if amp else "fp32",
        "config_hash": config_hash(resolved_cfg),
        "optimizer_updates_target": total_updates,
        "effective_updates": effective_updates,
        "amp_skipped_steps": amp_skipped_steps,
        "optimizer_updates_executed": optimizer_steps_executed,
        "micro_steps_executed": micro_steps_executed,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "min_best_update": int(min_best_update),
        "val_peak_align_gt": bool(val_peak_align_gt),
        "lr_initial": lr_history[0] if lr_history else lr,
        "lr_final": float(opt.param_groups[0]["lr"]),
        "best_val_psnr_missing": best_psnr_miss,
        "selection_metric": (
            "val_joint_func_score" if axes == "TYX" and "val_joint_func_score" in final_val
            else ("val_func_score" if axes == "TYX" else "val_psnr_missing")
        ),
        "nan_stop_update": nan_stop_update,
        "nan_stop_reason": nan_stop_reason,
        "final_val": final_val,
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    if hasattr(train_ds, "get_sampling_manifest_summary"):
        try:
            summary["sampling_manifest"] = train_ds.get_sampling_manifest_summary()  # type: ignore[attr-defined]
        except Exception as exc:  # pragma: no cover - defensive
            summary["sampling_manifest"] = {"error": str(exc)}
    if device.type == "cuda":
        summary["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        summary["gpu_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)

    save_json(run_dir / "summary.json", summary)
    return summary


def run_v2_training(
    cfg: dict[str, Any],
    *,
    out_root: str | Path = "runs_v2",
    run_name: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Load split + records from config, verify zero leakage, build datasets, and train."""
    dcfg = cfg["data"]
    manifest = json.loads(Path(dcfg["records_json"]).read_text(encoding="utf-8"))
    records = manifest["records"] if isinstance(manifest, dict) and "records" in manifest else manifest
    split = json.loads(Path(dcfg["split_json"]).read_text(encoding="utf-8"))
    verify_split_no_leakage(split, records)

    fold_idx = int(dcfg.get("fold", 0))
    fold = {int(f["fold"]): f for f in split["folds"]}[fold_idx]
    by_id = {str(r["sample_id"]): r for r in records}
    train_recs = [by_id[s] for s in fold["train"]]
    val_recs = [by_id[s] for s in fold["val"]]

    spec = SamplingSpecV2.from_dict(cfg["sampling"])
    seed = int(cfg.get("run", {}).get("seed", 0))
    cfg = deep_merge(cfg, {})

    if spec.axes == "ZYX":
        # Fit normalization strictly on train records (ZERO val/test leakage!)
        train_items, norm_stats = load_struct_records(train_recs, norm_stats=None)
        val_items, _ = load_struct_records(val_recs, norm_stats=norm_stats)
        if bool(cfg.get("model", {}).get("pg_auto_calibrate", False)) and str(
            cfg.get("model", {}).get("dc_mode", "pg_soft")
        ) == "pg_soft":
            # Cap calibration stack to <= 128 Z-planes (~33M voxels) so quantile binning runs in <1s
            per_vol = max(1, 128 // max(1, len(train_items)))
            sub_vols = []
            for it in train_items:
                img = it["image"]
                step = max(1, img.shape[0] // per_vol)
                sub_vols.append(img[::step][:per_vol])
            stacked = np.concatenate(sub_vols, axis=0)
            est = estimate_poisson_gaussian_params(stacked, axes="ZYX")
            cfg.setdefault("model", {})["pg_alpha"] = float(max(est.alpha, 1e-6))
            cfg["model"]["pg_read_var"] = float(max(est.read_var, 1e-7))
            cfg.setdefault("resolved", {})["pg_auto_calibration"] = {
                "alpha": float(est.alpha),
                "read_var": float(est.read_var),
                "r2": est.r2,
                "source": est.source,
                "train_groups": list(fold["train_groups"]),
            }
        crop = tuple(int(c) for c in dcfg.get("crop_zyx", [16, 128, 128]))
        train_ds = StructPatchDataset(
            train_items,
            spec,
            crop_zyx=crop,  # type: ignore[arg-type]
            patches_per_epoch=int(cfg["train"].get("samples_per_epoch", 512)),
            seed=seed,
        )
        val_ds = StructWindowDataset(
            val_items,
            spec,
            crop_zyx=crop,  # type: ignore[arg-type]
            z_stride=int(dcfg.get("val_stride", crop[0])),
        )
    else:
        per_movie = bool(dcfg.get("per_movie_norm", True))
        noise_stats_by_movie: dict[str, dict[str, float]] = {}
        noise_stats_path = dcfg.get("noise_stats_json")
        if noise_stats_path and Path(str(noise_stats_path)).exists():
            noise_stats_by_movie = json.loads(Path(str(noise_stats_path)).read_text(encoding="utf-8"))
        low_photon_reduction = dcfg.get("low_photon_reduction")
        raw_reductions = dcfg.get("low_photon_reductions")
        low_photon_reductions = (
            [float(f) for f in raw_reductions] if raw_reductions is not None else None
        )
        if low_photon_reductions is not None and low_photon_reduction is not None:
            raise ValueError("Set only one of data.low_photon_reduction / data.low_photon_reductions")
        # R4-05: per-sample blind obs-only noise estimation is default for functional training.
        data_noise_estimation = str(dcfg.get("noise_estimation", "blind_obs"))
        data_dark_b0_mode = str(dcfg.get("dark_b0_mode", "border_p1"))
        train_items, norm_stats = load_func_records(
            train_recs,
            norm_stats=None,
            spec=spec,
            per_movie_norm=per_movie,
            black_border=int(dcfg.get("black_border", 16)),
            noise_stats_by_movie=noise_stats_by_movie,
            dark_b0_mode=data_dark_b0_mode,
        )
        val_items, _ = load_func_records(
            val_recs,
            norm_stats=(None if per_movie else norm_stats),
            spec=spec,
            per_movie_norm=per_movie,
            black_border=int(dcfg.get("black_border", 16)),
            frame_range=(0, 1600),
            noise_stats_by_movie=noise_stats_by_movie,
            dark_b0_mode=data_dark_b0_mode,
        )
        if low_photon_reduction is not None and noise_stats_by_movie:
            vals = [noise_stats_by_movie[str(item["sample_id"])] for item in train_items if str(item["sample_id"]) in noise_stats_by_movie]
            if vals:
                factor = float(low_photon_reduction)
                scale = max(float(np.mean([item["norm_stats"]["scale"] for item in train_items])), 1e-6)
                cfg.setdefault("model", {})["pg_alpha"] = float(np.mean([float(v.get("alpha_adu", 0.0)) * factor for v in vals]) / scale)
                cfg["model"]["pg_read_var"] = float(np.mean([float(v.get("read_var_adu", 0.0)) * factor * factor for v in vals]) / (scale * scale))
                cfg.setdefault("resolved", {})["pg_low_photon_override"] = {"factor": factor, "alpha_normalized": cfg["model"]["pg_alpha"], "read_var_normalized": cfg["model"]["pg_read_var"]}
        if bool(cfg.get("model", {}).get("pg_auto_calibrate", False)) and str(
            cfg.get("model", {}).get("dc_mode", "pg_soft")
        ) == "pg_soft":
            # R1-08 fix: use `it["noisy"]` (not non-existent `it["image"]`) and cap frames for low RAM
            per_mov = max(8, 256 // max(1, len(train_items)))
            sub_clips = []
            for it in train_items:
                n_arr = it["noisy"]
                sl = np.asarray(n_arr[: min(per_mov, n_arr.shape[0])], dtype=np.float32)
                if it.get("lazy_norm", False):
                    sl = apply_robust_norm(sl, it["norm_stats"], clip_min=-0.2, clip_max=4.0)
                sub_clips.append(sl)
            stacked = np.concatenate(sub_clips, axis=0)
            est = estimate_poisson_gaussian_params(stacked, axes="TYX")
            cfg.setdefault("model", {})["pg_alpha"] = float(max(est.alpha, 1e-6))
            cfg["model"]["pg_read_var"] = float(max(est.read_var, 1e-7))
            cfg.setdefault("resolved", {})["pg_auto_calibration"] = {
                "alpha": float(est.alpha),
                "read_var": float(est.read_var),
                "r2": est.r2,
                "source": est.source,
                "train_groups": list(fold["train_groups"]),
            }
        crop = tuple(int(c) for c in dcfg.get("crop_tyx", [64, 128, 128]))
        # R5/Q0 multi-ky geometry schedule (optional, defaults keep T0 legacy).
        # Locked R5 contract: ky_choices / pattern_by_ky live under ``sampling:``
        # and take precedence; legacy configs that put them under ``data:`` or
        # ``dist_map_mode`` under ``data:`` still work via fallback.
        scfg = cfg.get("sampling", {}) or {}
        ky_choices_raw = scfg.get("ky_choices")
        if ky_choices_raw is None:
            ky_choices_raw = dcfg.get("ky_choices")
        ky_choices = [int(k) for k in ky_choices_raw] if ky_choices_raw is not None else None
        pattern_by_ky_raw = scfg.get("pattern_by_ky")
        if pattern_by_ky_raw is None:
            pattern_by_ky_raw = dcfg.get("pattern_by_ky")
        pattern_by_ky = (
            {int(k): [str(p) for p in v] for k, v in pattern_by_ky_raw.items()}
            if pattern_by_ky_raw is not None else None
        )
        dist_map_mode = str(scfg.get("dist_map_mode", dcfg.get("dist_map_mode", "normalized")))
        train_ds = FuncClipDataset(
            train_items,
            spec,
            crop_tyx=crop,  # type: ignore[arg-type]
            clips_per_epoch=int(cfg["train"].get("samples_per_epoch", 512)),
            seed=seed,
            balance_by_group=bool(dcfg.get("balance_by_group", True)),
            low_photon_reduction=(
                float(dcfg["low_photon_reduction"]) if dcfg.get("low_photon_reduction") is not None else None
            ),
            low_photon_reductions=low_photon_reductions,
            noise_estimation=data_noise_estimation,
            black_border=int(dcfg.get("black_border", 16)),
            ky_choices=ky_choices,
            pattern_by_ky=pattern_by_ky,
            dist_map_mode=dist_map_mode,
            dark_b0_mode=data_dark_b0_mode,
        )
        raw_val_factors = dcfg.get("val_photon_factors")
        val_factors = (
            [float(f) for f in raw_val_factors] if raw_val_factors is not None else None
        )
        if val_factors is not None:
            # R4-05 fixed cross-photon validation windows (e.g. 1x and 6x only).
            val_lp = None
            val_lpr = val_factors
        else:
            val_lp = float(low_photon_reduction) if low_photon_reduction is not None else None
            val_lpr = low_photon_reductions
        val_ds = FuncWindowDataset(
            val_items,
            spec,
            crop_tyx=crop,  # type: ignore[arg-type]
            t_stride=int(dcfg.get("val_stride", crop[0])),
            low_photon_reduction=val_lp,
            low_photon_reductions=val_lpr,
            noise_estimation=data_noise_estimation,
            black_border=int(dcfg.get("black_border", 16)),
            dist_map_mode=dist_map_mode,
            dark_b0_mode=data_dark_b0_mode,
        )

    return train_v2_from_datasets(
        cfg,
        train_ds,
        val_ds,
        out_root=out_root,
        run_name=run_name,
        norm_stats=norm_stats,
        resume=resume,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SPUR-MPM v2 unified trainer")
    p.add_argument("--config", type=Path, required=True, help="Experiment YAML under spur_mpm/configs/v2/")
    p.add_argument("--base", type=Path, default=None, help="Optional base YAML to merge beneath --config")
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", dest="overrides", action="append", default=[], help="dotted override key=val")
    p.add_argument("--out-root", type=Path, default=None, help="Output root (default: data.out_root or runs_v2)")
    p.add_argument("--name", default=None, help="Run name (default: data.run_name or auto)")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.base) if args.base else {}
    cfg = deep_merge(cfg, load_config(args.config))
    if args.overrides:
        cfg = apply_overrides(cfg, args.overrides)
    if args.fold is not None:
        cfg.setdefault("data", {})["fold"] = args.fold
    if args.seed is not None:
        cfg.setdefault("run", {})["seed"] = args.seed
    # R5/Q0: allow the config YAML to carry its own output location / run name
    # (e.g. r5_t0_corrected.yaml -> runs_v2/r5_20261225); CLI flags still win.
    out_root = args.out_root
    if out_root is None:
        out_root = Path(str(cfg.get("data", {}).get("out_root", cfg.get("run", {}).get("out_root", "runs_v2"))))
    run_name = args.name
    if run_name is None:
        run_name = cfg.get("data", {}).get("run_name", cfg.get("run", {}).get("run_name"))

    summary = run_v2_training(cfg, out_root=out_root, run_name=run_name, resume=args.resume)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
