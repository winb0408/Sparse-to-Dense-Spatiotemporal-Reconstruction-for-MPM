"""Model registry and strict ZYX-vs-TYX mode validation for SPUR-MPM v2."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from spur_mpm.v2.models.ad_recon_func import ADReconFunc
from spur_mpm.v2.models.ad_recon_struct import ADReconStruct
from spur_mpm.v2.models.baselines import IRISStaticBaseline, UNet3DBaseline

__all__ = ["build_v2_model", "count_parameters", "AVAILABLE_MODELS"]

AVAILABLE_MODELS = (
    "ad_recon_struct",
    "ad_recon_func",
    "unet3d_l1",
    "iris_static",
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

    raise AssertionError("unreachable")
