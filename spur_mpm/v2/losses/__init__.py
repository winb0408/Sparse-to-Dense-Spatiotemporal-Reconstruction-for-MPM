"""Structural and functional fidelity losses for SPUR-MPM v2."""

from spur_mpm.v2.losses.functional import (
    FunctionalFidelityLoss,
    active_patch_correlation_loss,
    anti_bleed_correlation_loss,
    temporal_derivative_loss,
    temporal_highpass,
)
from spur_mpm.v2.losses.heteroscedastic import HeteroscedasticNLLLoss
from spur_mpm.v2.losses.structural import (
    SoftClDiceLoss,
    StructuralFidelityLoss,
    anisotropic_gradient_loss,
    charbonnier_loss,
    soft_skeletonize,
)

__all__ = [
    "HeteroscedasticNLLLoss",
    "charbonnier_loss",
    "anisotropic_gradient_loss",
    "soft_skeletonize",
    "SoftClDiceLoss",
    "StructuralFidelityLoss",
    "temporal_highpass",
    "temporal_derivative_loss",
    "active_patch_correlation_loss",
    "anti_bleed_correlation_loss",
    "FunctionalFidelityLoss",
]
