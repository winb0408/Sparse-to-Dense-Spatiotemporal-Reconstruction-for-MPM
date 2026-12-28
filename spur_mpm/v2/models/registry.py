"""Model registry and strict ZYX-vs-TYX mode validation for SPUR-MPM v2."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from spur_mpm.v2.models.ad_recon_func import ADReconFunc
from spur_mpm.v2.models.ad_recon_struct import ADReconStruct
from spur_mpm.v2.models.baselines import IRISStaticBaseline, UNet3DBaseline
from spur_mpm.v2.models.pretrained_backbones import DEFAULT_DINO_MODEL, DEFAULT_SRDTRANS_CKPT
from spur_mpm.v2.models.r5_func_pretrained import (
    R5PretrainedControlNet,
    R5PretrainedFullNet,
    R6PretrainedControlNet,
    R6PretrainedFullNet,
)

__all__ = ["build_v2_model", "count_parameters", "AVAILABLE_MODELS"]

AVAILABLE_MODELS = (
    "ad_recon_struct",
    "ad_recon_func",
    "unet3d_l1",
    "iris_static",
    "r5_pretrained_control",
    "r5_pretrained_full",
    "r6_t1r_control",
    "r6_t2r_full",
)


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def build_v2_model(cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a v2 model and strictly verify axes compatibility."""
    mcfg = cfg.get("model", {})
    scfg = cfg.get("sampling", {})
    name = str(mcfg.get("name", "")).lower()
    axes = str(scfg.get("axes", mcfg.get("axes", ""))).upper()

    if name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown v2 model {name!r}; expected one of {AVAILABLE_MODELS}")
    if axes not in ("ZYX", "TYX"):
        raise ValueError(f"Config must specify sampling.axes in {{'ZYX', 'TYX'}}, got {axes!r}")

    if name == "ad_recon_struct":
        if axes != "ZYX":
            raise ValueError("ad_recon_struct is strictly ZYX-only; use ad_recon_func for TYX.")
        return ADReconStruct(
            base_channels=int(mcfg.get("base_channels", 32)),
            cond_dim=int(mcfg.get("cond_dim", 2)),
            dc_mode=str(mcfg.get("dc_mode", "pg_soft")),  # type: ignore[arg-type]
            pg_alpha=float(mcfg.get("pg_alpha", 0.01)),
            pg_read_var=float(mcfg.get("pg_read_var", 1e-4)),
            pg_learnable=bool(mcfg.get("pg_learnable", False)),
            dropout=float(mcfg.get("dropout", 0.0)),
            bot2_type=str(mcfg.get("bot2_type", "resblock")),
        )

    if name == "ad_recon_func":
        if axes != "TYX":
            raise ValueError("ad_recon_func is strictly TYX-only; use ad_recon_struct for ZYX.")
        return ADReconFunc(
            base_channels=int(mcfg.get("base_channels", 32)),
            baseline_window_radius=int(mcfg.get("baseline_window_radius", 6)),
            use_anatomy_gate=bool(mcfg.get("use_anatomy_gate", True)),
            use_baseline_anchor=bool(mcfg.get("use_baseline_anchor", True)),
            dc_mode=str(mcfg.get("dc_mode", "pg_soft")),  # type: ignore[arg-type]
            pg_alpha=float(mcfg.get("pg_alpha", 0.01)),
            pg_read_var=float(mcfg.get("pg_read_var", 1e-4)),
            pg_learnable=bool(mcfg.get("pg_learnable", False)),
            dropout=float(mcfg.get("dropout", 0.0)),
        )

    if name == "unet3d_l1":
        return UNet3DBaseline(
            axes=axes,
            base_channels=int(mcfg.get("base_channels", 24)),
        )

    if name == "iris_static":
        if axes != "TYX":
            raise ValueError("iris_static is a TYX functional baseline.")
        return IRISStaticBaseline(base_channels=int(mcfg.get("base_channels", 32)))

    if name in ("r5_pretrained_control", "r5_pretrained_full", "r6_t1r_control", "r6_t2r_full"):
        if axes != "TYX":
            raise ValueError(f"{name} is a TYX functional pretrained model (R5/R6 T1/T2).")
        default_anchor_version = (
            "v2_r6_temporal_loo" if name in ("r6_t1r_control", "r6_t2r_full") else "v1_r5"
        )
        shared_kwargs = dict(
            srdtrans_ckpt=mcfg.get("srdtrans_ckpt", DEFAULT_SRDTRANS_CKPT),
            srdtrans_img_time=int(mcfg.get("srdtrans_img_time", 64)),
            srdtrans_grad_checkpoint=bool(mcfg.get("srdtrans_grad_checkpoint", True)),
            dino_model=str(mcfg.get("dino_model", DEFAULT_DINO_MODEL)),
            dino_dim=int(mcfg.get("dino_dim", 32)),
            baseline_window_radius=int(mcfg.get("baseline_window_radius", 18)),
            bypass_channels=int(mcfg.get("bypass_channels", 32)),
            head_channels=int(mcfg.get("head_channels", 32)),
            pg_alpha=float(mcfg.get("pg_alpha", 0.01)),
            pg_read_var=float(mcfg.get("pg_read_var", 1e-4)),
            pg_learnable=bool(mcfg.get("pg_learnable", False)),
            dropout=float(mcfg.get("dropout", 0.0)),
            anchor_version=str(mcfg.get("anchor_version", default_anchor_version)),
            anchor_k_sigma=float(mcfg.get("anchor_k_sigma", 2.0)),
            anchor_k_quantum=float(mcfg.get("anchor_k_quantum", 1.1)),
            anchor_tau_floor=float(mcfg.get("anchor_tau_floor", 0.05)),
            anchor_passes=int(mcfg.get("anchor_passes", 1)),
        )
        if name in ("r5_pretrained_control", "r6_t1r_control"):
            cls = R5PretrainedControlNet if name == "r5_pretrained_control" else R6PretrainedControlNet
            return cls(
                **shared_kwargs,
                dc_mode=str(mcfg.get("dc_mode", "none")),  # type: ignore[arg-type]
            )
        cls = R5PretrainedFullNet if name == "r5_pretrained_full" else R6PretrainedFullNet
        return cls(
            **shared_kwargs,
            dc_mode=str(mcfg.get("dc_mode", "pg_soft")),  # type: ignore[arg-type]
            anatomy_gate=bool(mcfg.get("anatomy_gate", True)),
            anatomy_anat_dim=int(mcfg.get("anatomy_anat_dim", 8)),
        )

    raise AssertionError("unreachable")
