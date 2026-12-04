"""Frozen 3D vessel segmentation models for SPUR-MPM v2 (R1-01 evaluator & R1-06 training prior).

Two architecturally distinct lightweight 3D segmentation networks are provided so that
the training-time frozen topology prior head (``TrainPriorSegHead3D``) and the held-out
test-time topology evaluator (``EvalVesselSeg3D``) NEVER share architecture or weights,
preventing circular self-validation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "EvalVesselSeg3D",
    "TrainPriorSegHead3D",
    "build_vessel_seg_model",
    "infer_seg_tiled_axis0",
]


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class _ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _gn(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _gn(out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class EvalVesselSeg3D(nn.Module):
    """Standard 3-level anisotropic 3D Residual U-Net for held-out R1-01 topology evaluation.

    Uses in-plane ``(1, 2, 2)`` pooling at the first level (respecting thin-Z 2P stacks such as
    MiniVess volumes with ``Z >= 5``) and isotropic ``(2, 2, 2)`` pooling at deeper levels.
    Returns vessel foreground logits ``(B, 1, D, H, W)``.
    """

    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 4
        self.enc1 = _ResBlock3D(1, c1)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.enc2 = _ResBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.enc3 = _ResBlock3D(c2, c3)
        self.pool3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.bot = _ResBlock3D(c3, c4)

        self.dec3 = _ResBlock3D(c4 + c3, c3)
        self.dec2 = _ResBlock3D(c3 + c2, c2)
        self.dec1 = _ResBlock3D(c2 + c1, c1)
        self.head = nn.Conv3d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle arbitrary D >= 1 safely by padding D to multiple of 2
        d_in, h_in, w_in = x.shape[2], x.shape[3], x.shape[4]
        pad_d = (2 - d_in % 2) % 2
        pad_h = (8 - h_in % 8) % 8
        pad_w = (8 - w_in % 8) % 8
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bot(self.pool3(e3))

        u3 = F.interpolate(b, size=e3.shape[2:], mode="trilinear", align_corners=False).to(dtype=e3.dtype)
        del b
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        del u3, e3
        u2 = F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=False).to(dtype=e2.dtype)
        del d3
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        del u2, e2
        u1 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False).to(dtype=e1.dtype)
        del d2
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        del u1, e1
        logits = self.head(d1)
        return logits[:, :, :d_in, :h_in, :w_in]


class TrainPriorSegHead3D(nn.Module):
    """Architecturally distinct multi-scale dilated 3D ConvNet for R1-06 training-time soft-clDice.

    Uses full-resolution anisotropic dilated 3D convolutions (no encoder-decoder U-Net pooling)
    with InstanceNorm + GELU so its inductive bias is decoupled from ``EvalVesselSeg3D``.
    Forward returns differentiable foreground probability ``sigmoid(logits)`` in ``[0, 1]``
    when ``return_prob=True`` (matching ``StructuralFidelityLoss(seg_head=...)``) or raw logits.
    """

    def __init__(self, hidden_ch: int = 24, return_prob: bool = True) -> None:
        super().__init__()
        self.return_prob = return_prob
        c = hidden_ch
        self.stem = nn.Sequential(
            nn.Conv3d(1, c, kernel_size=(3, 5, 5), padding=(1, 2, 2)),
            nn.InstanceNorm3d(c, affine=True),
            nn.GELU(),
        )
        # Parallel multi-scale spatial-context branches (dilations 1, 2, 4 in XY)
        self.b1 = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=(3, 3, 3), padding=(1, 1, 1), dilation=(1, 1, 1)),
            nn.InstanceNorm3d(c, affine=True),
            nn.GELU(),
        )
        self.b2 = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=(3, 3, 3), padding=(1, 2, 2), dilation=(1, 2, 2)),
            nn.InstanceNorm3d(c, affine=True),
            nn.GELU(),
        )
        self.b4 = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=(1, 3, 3), padding=(0, 4, 4), dilation=(1, 4, 4)),
            nn.InstanceNorm3d(c, affine=True),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(c * 3, c, kernel_size=3, padding=1),
            nn.InstanceNorm3d(c, affine=True),
            nn.GELU(),
            nn.Conv3d(c, c, kernel_size=3, padding=1),
            nn.InstanceNorm3d(c, affine=True),
            nn.GELU(),
            nn.Conv3d(c, 1, kernel_size=1),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        cat = torch.cat([self.b1(h), self.b2(h), self.b4(h)], dim=1)
        return self.fuse(cat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(x)
        return torch.sigmoid(logits) if self.return_prob else logits


def build_vessel_seg_model(arch: str, *, base_ch: int = 24, return_prob: bool = False) -> nn.Module:
    if arch == "eval_unet3d":
        return EvalVesselSeg3D(base_ch=base_ch)
    if arch == "train_prior_dilated3d":
        return TrainPriorSegHead3D(hidden_ch=base_ch, return_prob=return_prob)
    raise ValueError(f"Unknown vessel seg arch: {arch!r}")


@torch.no_grad()
def infer_seg_tiled_axis0(
    model: nn.Module,
    vol: np.ndarray,
    device: torch.device,
    *,
    window_d: int = 8,
    overlap_d: int = 2,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run overlap-tiled 3D vessel segmentation along Z, returning ``(binary_mask, prob_map)``."""
    model.eval()
    v = np.asarray(vol, dtype=np.float32)
    d, h, w = v.shape
    prob_acc = np.zeros((d, h, w), dtype=np.float64)
    w_acc = np.zeros((d, 1, 1), dtype=np.float64)

    win = min(window_d, d)
    step = max(1, win - overlap_d)
    starts = list(range(0, max(1, d - win + 1), step))
    if starts[-1] + win < d:
        starts.append(d - win)

    for z0 in starts:
        z1 = min(d, z0 + win)
        sub = torch.from_numpy(v[z0:z1][None, None]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(sub)
        out = out.float()
        if getattr(model, "return_prob", False):
            pr = out[0, 0].detach().cpu().numpy()
        else:
            pr = torch.sigmoid(out)[0, 0].detach().cpu().numpy()
        len_z = z1 - z0
        if len(starts) == 1:
            wt = np.ones((len_z, 1, 1), dtype=np.float64)
        else:
            ramp = np.minimum(np.arange(len_z) + 1.0, np.arange(len_z, 0, -1).astype(np.float64))
            wt = np.clip(ramp / max(float(overlap_d), 1.0), 0.1, 1.0)[:, None, None]
        prob_acc[z0:z1] += pr.astype(np.float64) * wt
        w_acc[z0:z1] += wt

    prob = (prob_acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
    return (prob >= float(threshold)), prob
