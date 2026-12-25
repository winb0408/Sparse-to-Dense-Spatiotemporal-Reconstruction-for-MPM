"""Pretrained backbones for SPUR-MPM v2 R5 (T1/T2 paired pretrained models).

This module provides clean, self-contained wrappers around two off-the-shelf
pretrained backbones used *identically* by the R5 paired arms:

1. **SRDTrans** (spatio-temporal fluorescence denoising transformer)
   ------------------------------------------------------------------
   Source code adapted from ``Huxiaowan/SRDTrans_Official`` at commit
   ``e88de278ac1d09ad2b9678a21d565a2258afcd36`` (upstream license: **GPL-3.0**).
   Model definition re-implemented here in the same module/parameter naming
   scheme so that the official checkpoint loads with **strict 105/105 keys**.

   Official weights: ``Pretrained_0.3Hz_50mWpower_1000frames.pth`` obtained from
   the model zoo record (Zenodo DOI 10.5281/zenodo.7818030 -> record 10596057,
   weight license: **CC-BY-4.0**), archived locally at
   ``/ssd2/wjb/SPUR_MPM_v2_ssd2/pretrained/srdtrans_03hz.pth``
   (size 7,289,504 bytes, MD5 5caa30ee7bbb1b859eeed02f9279a443,
   SHA256 6d0aea4ed78922d2077ed99db7f041cc3a11fa3d4b54175b897a9b3fbc86f52e).

   Training data of the weights: Zenodo 7812544 ("SRDTrans dataset: simulated
   calcium imaging data at different imaging speeds"), specifically the
   0.3 Hz / 50 mW / 1000-frame *simulated* calcium movie
   (``noise_0.3Hz_50mWpower_1000frames_-0.83dBSNR_1000x490x490.tif``).
   This is simulated data; it has **zero overlap** with Neurofinder (real
   two-photon mouse cortical movies).  Domain gap must still be stated honestly:
   0.3 Hz vs Neurofinder 6.75-8 Hz (~23x) and simulated vs measured.

   Native temporal window is ``T=128``: four stride-2 temporal down-sampling
   layers produce a bottleneck sequence of length ``8`` and a learned position
   table of shape ``[1, 8, 128]``.  For ``T=64`` (and any ``T % 16 == 0``) this
   wrapper linearly interpolates the position table to length ``T/16`` before
   strict loading.  Because the encoder/decoder path compresses time by 16x,
   the R5 models pair this backbone with a full temporal-resolution lightweight
   convolutional dynamic bypass (implemented in ``r5_func_pretrained.py``).

2. **Frozen DINOv3 ViT-S/16** (2D anatomical feature extractor)
   -------------------------------------------------------------
   Locally cached ``timm`` model ``vit_small_patch16_dinov3.lvd1689m``
   (``HF_HUB_OFFLINE=1``, eval mode, ``requires_grad=False``).  Given a single
   robust 2D anatomical reference ``B_ref`` ``(B, 1, H, W)`` per clip, it
   replicates to 3 channels, applies ImageNet normalization, pads to a multiple
   of 16, extracts spatial patch tokens (dropping the CLS + 4 register tokens),
   bilinear-upsamples to ``(H, W)`` and projects to ``dino_dim`` channels with a
   trainable 1x1 convolution.  It is called **once per clip**, never per frame.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _grad_checkpoint

__all__ = [
    "SRDTrans",
    "SRDTransReport",
    "build_srdtrans",
    "load_srdtrans_pretrained",
    "interpolate_position_embeddings",
    "srdtrans_param_count",
    "FrozenDINOv3Encoder",
    "sha256_file",
    "DEFAULT_SRDTRANS_CKPT",
    "DEFAULT_DINO_MODEL",
]

DEFAULT_SRDTRANS_CKPT = "/ssd2/wjb/SPUR_MPM_v2_ssd2/pretrained/srdtrans_03hz.pth"
DEFAULT_DINO_MODEL = "vit_small_patch16_dinov3.lvd1689m"
SRDTRANS_EXPECTED_SHA256 = "6d0aea4ed78922d2077ed99db7f041cc3a11fa3d4b54175b897a9b3fbc86f52e"
SRDTRANS_EXPECTED_BYTES = 7_289_504
SRDTRANS_NATIVE_T = 128
SRDTRANS_NATIVE_SEQ_LEN = 8  # 128 // 16
SRDTRANS_NUM_ENCODER_LEVELS = 4  # four temporal stride-2 stages -> T/16


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# SRDTrans: clean re-implementation matching Huxiaowan/SRDTrans_Official
# (commit e88de278ac1d09ad2b9678a21d565a2258afcd36), GPL-3.0 upstream code.
# Parameter/buffer names follow upstream exactly so the official checkpoint
# loads with strict=True (105/105 keys).
# ---------------------------------------------------------------------------


class _SingleConv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.add_module("Conv3d", nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, stride=stride))
        self.add_module("LeakyReLU", nn.LeakyReLU(negative_slope=0.1, inplace=True))


class _DoubleConv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        if_encoder: bool,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if if_encoder:
            conv1_in = in_channels
            conv1_out = out_channels // 2
            if conv1_out < in_channels:
                conv1_out = in_channels
            conv2_in, conv2_out = conv1_out, out_channels
        else:
            conv1_in, conv1_out = in_channels, out_channels
            conv2_in, conv2_out = out_channels, out_channels
        self.add_module("SingleConv1", _SingleConv(conv1_in, conv1_out, kernel_size, padding=1))
        self.add_module("SingleConv2", _SingleConv(conv2_in, conv2_out, kernel_size, padding=1))


class _SqueezeLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv_net = _DoubleConv(in_channels, out_channels, if_encoder=True, kernel_size=kernel_size)
        self.down_sample = nn.Conv3d(
            out_channels, out_channels, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        before_down = self.conv_net(x)
        x = self.down_sample(before_down)
        return before_down, x


class _ExcitationLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, if_up_sample: bool = True, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv_net = _DoubleConv(in_channels, out_channels, if_encoder=False, kernel_size=kernel_size)
        self.if_up_sample = if_up_sample
        self.up_sample = nn.ConvTranspose3d(
            in_channels, in_channels, kernel_size=(4, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)
        )

    def forward(self, x: torch.Tensor, encoder_features: torch.Tensor) -> torch.Tensor:
        if self.if_up_sample:
            x = self.up_sample(x)
        x = x + encoder_features
        return self.conv_net(x)


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class _Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int | None = None, out_features: int | None = None,
                 act_layer=nn.GELU, drop: float = 0.0) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class _WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: tuple[int, int], num_heads: int, qkv_bias: bool = True,
                 qk_scale: float | None = None, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, Wh, Ww)
        coords_flatten = torch.flatten(coords, 1)  # (2, Wh*Ww)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class _SwinTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, shift_size: int = 0,
                 mlp_ratio: float = 4.0, qkv_bias: bool = True, qk_scale: float | None = None,
                 drop: float = 0.0, attn_drop: float = 0.0, drop_path: float = 0.0,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size
        self.norm1 = norm_layer(dim)
        self.attn = _WindowAttention(
            dim, window_size=(window_size, window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
        )
        if drop_path > 0.0:
            from timm.layers import DropPath

            self.drop_path = DropPath(drop_path)
        else:
            self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = _Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.H: int | None = None
        self.W: int | None = None

    def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor | None) -> torch.Tensor:
        b, l, c = x.shape
        h, w = self.H, self.W
        assert l == h * w  # type: ignore[operator]
        shortcut = x
        x = self.norm1(x)
        x = x.view(b, h, w, c)  # type: ignore[arg-type]

        pad_l = pad_t = 0
        pad_r = (self.window_size - w % self.window_size) % self.window_size  # type: ignore[operator]
        pad_b = (self.window_size - h % self.window_size) % self.window_size  # type: ignore[operator]
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, hp, wp, _ = x.shape

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        x_windows = _window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = _window_reverse(attn_windows, self.window_size, hp, wp)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :].contiguous()
        x = x.view(b, h * w, c)  # type: ignore[operator]
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class _SpatioTransLayer(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 7, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, qk_scale: float | None = None, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float | list[float] = 0.0,
                 norm_layer=nn.LayerNorm, downsample=None) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.blocks = nn.ModuleList([
            _SwinTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
            )
            for i in range(depth)
        ])
        self.downsample = downsample

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        hp = int(math.ceil(h / self.window_size)) * self.window_size
        wp = int(math.ceil(w / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, hp, wp, 1), device=x.device, dtype=x.dtype)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h_sl in h_slices:
            for w_sl in w_slices:
                img_mask[:, h_sl, w_sl, :] = cnt
                cnt += 1
        mask_windows = _window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        for blk in self.blocks:
            blk.H, blk.W = h, w
            x = blk(x, attn_mask)
        return x


# ---- Temporal transformer pieces (upstream TemporalTrans.py) ----


class _IntermediateSequential(nn.Sequential):
    def __init__(self, *args, return_intermediate: bool = True) -> None:
        super().__init__(*args)
        self.return_intermediate = return_intermediate

    def forward(self, inp: torch.Tensor):
        if not self.return_intermediate:
            return super().forward(inp)
        intermediate_outputs = {}
        output = inp
        for name, module in self.named_children():
            output = intermediate_outputs[name] = module(output)
        return output, intermediate_outputs


class _LearnedPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, seq_length: int) -> None:
        super().__init__()
        self.position_embeddings = nn.Parameter(torch.zeros(1, seq_length, embedding_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = self.position_embeddings
        if pe.shape[1] != x.shape[1]:
            # Dynamic linear interpolation for arbitrary runtime sequence length
            pe = interpolate_position_embeddings(pe, x.shape[1], dtype=x.dtype)
        return x + pe.to(dtype=x.dtype)


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, qkv_bias: bool = False,
                 qk_scale: float | None = None, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.num_heads = heads
        head_dim = dim // heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(dropout_rate)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class _Residual(nn.Module):
    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x) + x


class _PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(x))


class _PreNormDrop(nn.Module):
    def __init__(self, dim: int, dropout_rate: float, fn: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fn(self.norm(x)))


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout_rate: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TemporalTransLayer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, mlp_dim: int,
                 dropout_rate: float = 0.1, attn_dropout_rate: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers.extend([
                _Residual(_PreNormDrop(dim, dropout_rate, _SelfAttention(dim, heads=heads, dropout_rate=attn_dropout_rate))),
                _Residual(_PreNorm(dim, _FeedForward(dim, mlp_dim, dropout_rate))),
            ])
        self.net = _IntermediateSequential(*layers, return_intermediate=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TemporalTransformer(nn.Module):
    def __init__(self, seq_length: int, embedding_dim: int, num_layers: int, num_heads: int,
                 hidden_dim: int, input_dropout_rate: float, attn_dropout_rate: float) -> None:
        super().__init__()
        self.transformer = _TemporalTransLayer(
            dim=embedding_dim, depth=num_layers, heads=num_heads, mlp_dim=hidden_dim,
            dropout_rate=input_dropout_rate, attn_dropout_rate=attn_dropout_rate,
        )
        self.position_encoding = _LearnedPositionalEncoding(embedding_dim, seq_length)
        self.pre_dropout = nn.Dropout(p=input_dropout_rate)
        self.pre_head_ln = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, s, h, w = x.size()
        x = x.permute(0, 3, 4, 2, 1).reshape(b * h * w, s, c)  # 'b c s h w -> (b h w) s c'
        x = self.position_encoding(x)
        x = self.pre_dropout(x)
        x = self.transformer(x)
        x = self.pre_head_ln(x)
        x = x.reshape(b, h, w, s, c).permute(0, 4, 3, 1, 2).contiguous()  # -> b c s h w
        return x


class _SpatioTransformer(nn.Module):
    def __init__(self, embedding_dim: int, num_layers: int, num_heads: int, window_size: int,
                 hidden_dim: int, attn_drop: float = 0.0, input_drop: float = 0.0) -> None:
        super().__init__()
        self.transformer = _SpatioTransLayer(
            dim=embedding_dim, depth=num_layers, num_heads=num_heads, window_size=window_size,
            mlp_ratio=hidden_dim / embedding_dim, qkv_bias=True, qk_scale=None,
            drop=input_drop, attn_drop=attn_drop, drop_path=0.0, norm_layer=nn.LayerNorm,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.size()
        x = x.permute(0, 2, 3, 4, 1).reshape(b * d, h * w, c)  # 'b c s h w -> (b s) (h w) c'
        x = self.transformer(x, h, w)
        x = x.reshape(b, d, h, w, c).permute(0, 4, 1, 2, 3).contiguous()  # -> b c s h w
        return x


class _SpatioTemporalTrans(nn.Module):
    def __init__(self, seq_length: int, embedding_dim: int, num_heads: int, hidden_dim: int,
                 space_window_size: int, attn_dropout_rate: float, input_dropout_rate: float,
                 num_time_trans_layer: int = 2, num_space_trans_layer: int = 2) -> None:
        super().__init__()
        self.timeTrans = _TemporalTransformer(
            seq_length=seq_length, embedding_dim=embedding_dim, num_layers=num_time_trans_layer,
            num_heads=num_heads, hidden_dim=hidden_dim,
            input_dropout_rate=input_dropout_rate, attn_dropout_rate=attn_dropout_rate,
        )
        self.spaceTrans = _SpatioTransformer(
            embedding_dim=embedding_dim, num_layers=num_space_trans_layer, num_heads=num_heads,
            window_size=space_window_size, hidden_dim=hidden_dim,
            attn_drop=attn_dropout_rate, input_drop=input_dropout_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.timeTrans(x)
        return self.spaceTrans(x)


def interpolate_position_embeddings(
    pos_embed: torch.Tensor,
    target_len: int,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Linearly interpolate learned temporal position embeddings ``[1, S, D]`` -> ``[1, target_len, D]``."""
    if pos_embed.shape[1] == target_len:
        return pos_embed if dtype is None else pos_embed.to(dtype=dtype)
    pe = pos_embed.detach().float().transpose(1, 2)  # (1, D, S)
    pe = F.interpolate(pe, size=int(target_len), mode="linear", align_corners=False)
    out = pe.transpose(1, 2).contiguous()
    return out.to(dtype=pos_embed.dtype if dtype is None else dtype)


class SRDTrans(nn.Module):
    """SRDTrans network for 5D fluorescence movies ``(B, 1, T, Y, X)``.

    Parameters match the official model-zoo configuration (f_maps [8, 16, 32, 64],
    embedding_dim 128, 8 heads, window 7, one spatio-temporal block) so the
    official 105-key checkpoint loads strictly.  ``img_time`` may be any multiple
    of 16 (e.g. 64); the learned temporal position table is interpolated from
    the native length 8 (T=128) to ``img_time // 16`` at load time.
    """

    def __init__(
        self,
        *,
        img_time: int = 64,
        in_channel: int = 1,
        f_maps: list[int] | tuple[int, ...] = (8, 16, 32, 64),
        embedding_dim: int = 128,
        num_heads: int = 8,
        hidden_dim: int = 512,
        window_size: int = 7,
        num_transBlock: int = 1,
        attn_dropout_rate: float = 0.1,
        input_dropout_rate: float = 0.0,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if int(img_time) % 16 != 0 or int(img_time) < 16:
            raise ValueError(f"SRDTrans img_time must be a positive multiple of 16, got {img_time}")
        f_maps = list(f_maps)
        self.img_time = int(img_time)
        self.in_channel = int(in_channel)
        self.f_maps = f_maps
        self.embedding_dim = int(embedding_dim)
        self.grad_checkpoint = bool(grad_checkpoint)

        # Encoders / decoders exactly as upstream MainFrame
        self.encoders = nn.ModuleList([
            _SqueezeLayer(in_channels=chan_in, out_channels=chan_out)
            for chan_in, chan_out in zip([in_channel] + f_maps[:-1], f_maps)
        ])
        dec_maps = f_maps[::-1] + [in_channel]
        self.decoders = nn.ModuleList([
            _ExcitationLayer(in_channels=ci, out_channels=co, if_up_sample=True)
            for ci, co in zip(dec_maps[:-1], dec_maps[1:])
        ])

        self.conv_before_trans = _SingleConv(f_maps[-1], embedding_dim, kernel_size=3, stride=1, padding=1)
        self.conv_after_trans = _SingleConv(embedding_dim, f_maps[-1], kernel_size=3, stride=1, padding=1)

        seq_length = self.img_time // (2 ** len(f_maps))
        self.layers = nn.ModuleList([
            _SpatioTemporalTrans(
                seq_length=seq_length,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                space_window_size=window_size,
                attn_dropout_rate=attn_dropout_rate,
                input_dropout_rate=input_dropout_rate,
            )
            for _ in range(int(num_transBlock))
        ])
        self.seq_length = seq_length

    def process_by_trans(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_before_trans(x)
        for layer in self.layers:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = _grad_checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = self.conv_after_trans(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"SRDTrans expects 5D (B, C, T, H, W), got {tuple(x.shape)}")
        if x.shape[1] != self.in_channel:
            raise ValueError(f"SRDTrans expects {self.in_channel} input channel(s), got {x.shape[1]}")
        t = x.shape[2]
        t_pad = 0
        if t < 16 or (t % 16) != 0:
            target = max(16, int(math.ceil(t / 16.0) * 16))
            t_pad = target - t
            # Replicate edge frame to reach the next multiple of 16 (strictly deterministic)
            if t == 1:
                x = x.repeat(1, 1, target, 1, 1)
            else:
                x = torch.cat([x, x[:, :, -1:].expand(-1, -1, t_pad, -1, -1)], dim=2)
        enc_features: list[torch.Tensor] = []
        for encoder in self.encoders:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                before_down, x = _grad_checkpoint.checkpoint(encoder, x, use_reentrant=False)
            else:
                before_down, x = encoder(x)
            enc_features.insert(0, before_down)

        x = self.process_by_trans(x)

        for decoder, enc_feat in zip(self.decoders, enc_features):
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = _grad_checkpoint.checkpoint(decoder, x, enc_feat, use_reentrant=False)
            else:
                x = decoder(x, enc_feat)
        if t_pad > 0:
            x = x[:, :, :t]
        return x


class SRDTransReport(dict):
    """Plain dict subclass for load report (keys: n_ckpt_keys, n_loaded, ...)."""


def srdtrans_param_count() -> int:
    m = SRDTrans(img_time=64)
    return sum(p.numel() for p in m.parameters())


def build_srdtrans(
    *,
    img_time: int = 64,
    grad_checkpoint: bool = False,
    attn_dropout_rate: float = 0.1,
    input_dropout_rate: float = 0.0,
) -> SRDTrans:
    return SRDTrans(
        img_time=img_time,
        in_channel=1,
        f_maps=[8, 16, 32, 64],
        embedding_dim=128,
        num_heads=8,
        hidden_dim=512,
        window_size=7,
        num_transBlock=1,
        attn_dropout_rate=attn_dropout_rate,
        input_dropout_rate=input_dropout_rate,
        grad_checkpoint=grad_checkpoint,
    )


def load_srdtrans_pretrained(
    model: SRDTrans,
    ckpt_path: str | Path = DEFAULT_SRDTRANS_CKPT,
    *,
    verify_sha256: bool = True,
) -> SRDTransReport:
    """Strictly load the 105-key official SRDTrans checkpoint into ``model``.

    The temporal position embedding ``[1, S_native=8, 128]`` is linearly
    interpolated to ``model.seq_length = img_time // 16`` when they differ
    (e.g. 8 -> 4 for T=64).  All 105 source keys must be consumed and all model
    keys must be filled; otherwise ``RuntimeError`` is raised (no silent partial
    loading).
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"SRDTrans pretrained checkpoint not found: {path}")
    sha = sha256_file(path) if verify_sha256 else None
    if verify_sha256 and sha != SRDTRANS_EXPECTED_SHA256:
        raise RuntimeError(
            f"SRDTrans checkpoint SHA256 mismatch at {path}: got {sha}, expected {SRDTRANS_EXPECTED_SHA256}"
        )
    raw_sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw_sd, dict):
        raise RuntimeError(f"Unexpected SRDTrans checkpoint object type: {type(raw_sd)}")
    model_sd = model.state_dict()
    src_keys = list(raw_sd.keys())
    tgt_keys = list(model_sd.keys())
    missing_in_ckpt = sorted(set(tgt_keys) - set(src_keys))
    unexpected_in_ckpt = sorted(set(src_keys) - set(tgt_keys))
    n_ckpt_keys = len(src_keys)

    adapted: dict[str, torch.Tensor] = {}
    pos_report: dict[str, Any] = {"interpolated": False}
    for k in tgt_keys:
        if k in raw_sd:
            v = raw_sd[k]
            if tuple(v.shape) != tuple(model_sd[k].shape):
                if k == "layers.0.timeTrans.position_encoding.position_embeddings":
                    new_len = int(model_sd[k].shape[1])
                    v_adapt = interpolate_position_embeddings(v, new_len, dtype=model_sd[k].dtype)
                    pos_report = {
                        "interpolated": True,
                        "from_shape": list(v.shape),
                        "to_shape": list(v_adapt.shape),
                        "method": "linear_align_corners_false",
                        "native_T": SRDTRANS_NATIVE_T,
                        "target_T": new_len * 16,
                    }
                    v = v_adapt
                else:
                    raise RuntimeError(
                        f"Shape mismatch for key {k}: checkpoint {tuple(v.shape)} vs model {tuple(model_sd[k].shape)}"
                    )
            adapted[k] = v
    if missing_in_ckpt or unexpected_in_ckpt:
        raise RuntimeError(
            f"SRDTrans strict key mismatch: missing_in_ckpt={missing_in_ckpt}, unexpected={unexpected_in_ckpt}"
        )
    # strict=True on the fully adapted state dict
    incompatible = model.load_state_dict(adapted, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"SRDTrans strict load failed: {incompatible}")
    report = SRDTransReport(
        ckpt_path=str(path),
        sha256=sha,
        n_ckpt_keys=n_ckpt_keys,
        n_model_keys=len(tgt_keys),
        n_loaded=n_ckpt_keys,
        missing_in_ckpt=missing_in_ckpt,
        unexpected_in_ckpt=unexpected_in_ckpt,
        position_embeddings=pos_report,
        strict=True,
    )
    return report


# ---------------------------------------------------------------------------
# Frozen DINOv3 ViT-S/16 encoder
# ---------------------------------------------------------------------------


class FrozenDINOv3Encoder(nn.Module):
    """Frozen DINOv3 ViT-S/16 patch-token extractor + trainable 1x1 projection.

    Input: a single 2D robust anatomical reference ``B_ref`` ``(B, 1, H, W)``
    per clip.  Steps: robust grayscale normalization -> replicate to 3 channels
    -> ImageNet normalization -> pad to multiple of 16 -> frozen ViT patch
    tokens (skip CLS + 4 register tokens) -> bilinear upsample to ``(H, W)`` ->
    trainable 1x1 conv projection to ``proj_dim`` (default 32).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_DINO_MODEL,
        proj_dim: int = 32,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import timm

        self.model_name = str(model_name)
        self.proj_dim = int(proj_dim)
        backbone = timm.create_model(self.model_name, pretrained=bool(pretrained), num_classes=0)
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.patch_size = int(self.backbone.patch_embed.patch_size[0])
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 5))
        self.embed_dim = int(self.backbone.num_features)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.proj = nn.Conv2d(self.embed_dim, self.proj_dim, kernel_size=1, bias=True)
        nn.init.kaiming_normal_(self.proj.weight, nonlinearity="linear")
        nn.init.zeros_(self.proj.bias)

    def train(self, mode: bool = True):  # keep frozen DINOv3 strictly in eval mode
        super().train(mode)
        self.backbone.eval()
        return self

    @property
    def feature_dim(self) -> int:
        return self.embed_dim

    @staticmethod
    def _pad_replicate(x: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
        if ph > 0:
            x = torch.cat([x, x[:, :, -1:, :].expand(-1, -1, ph, -1)], dim=2)
        if pw > 0:
            x = torch.cat([x, x[:, :, :, -1:].expand(-1, -1, -1, pw)], dim=3)
        return x

    def encode_tokens_nograd(self, b_ref: torch.Tensor) -> torch.Tensor:
        """Return spatial patch tokens (B, N_valid, embed_dim) for ``b_ref (B,1,H,W)``."""
        with torch.no_grad():
            b = b_ref.detach().float()
            if b.ndim != 4 or b.shape[1] != 1:
                raise ValueError(f"Expected B_ref shape (B, 1, H, W), got {tuple(b.shape)}")
            _, _, h, w = b.shape
            flat = b.flatten(2)
            lo = torch.quantile(flat, 0.01, dim=2)[:, :, None, None]
            hi = torch.quantile(flat, 0.99, dim=2)[:, :, None, None]
            gray = ((b - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
            x = gray.repeat(1, 3, 1, 1)
            x = (x - self.imagenet_mean.to(dtype=x.dtype, device=x.device)) / self.imagenet_std.to(
                dtype=x.dtype, device=x.device
            )
            ps = self.patch_size
            ph = (ps - h % ps) % ps
            pw = (ps - w % ps) % ps
            x_pad = self._pad_replicate(x, ph, pw)
            hp, wp = x_pad.shape[-2], x_pad.shape[-1]
            dev_type = x_pad.device.type
            use_autocast = dev_type == "cuda"
            with torch.autocast(device_type=dev_type, enabled=False) if use_autocast else _null_ctx():
                feats = self.backbone.forward_features(x_pad)
            tokens = feats[:, self.num_prefix_tokens:]  # drop CLS + register tokens
            gh, gw = hp // ps, wp // ps
            tokens = tokens.reshape(tokens.shape[0], gh, gw, self.embed_dim)
            # Crop padded patch rows/cols back to the ceil(H/ps) x ceil(W/ps) tokens covering (H, W)
            ch = int(math.ceil(h / ps))
            cw = int(math.ceil(w / ps))
            tokens = tokens[:, :ch, :cw, :]
            return tokens.detach()

    def forward(self, b_ref: torch.Tensor, *, out_hw: tuple[int, int] | None = None) -> torch.Tensor:
        """Return projected 2D features ``(B, proj_dim, H, W)`` (trainable 1x1 proj)."""
        if b_ref.ndim != 4:
            raise ValueError(f"Expected B_ref shape (B, 1, H, W), got {tuple(b_ref.shape)}")
        _, _, h, w = b_ref.shape
        tokens = self.encode_tokens_nograd(b_ref)  # (B, ch, cw, D)
        grid = tokens.permute(0, 3, 1, 2).contiguous()  # (B, D, ch, cw)
        oh, ow = (h, w) if out_hw is None else (int(out_hw[0]), int(out_hw[1]))
        up = F.interpolate(grid.float(), size=(oh, ow), mode="bilinear", align_corners=False)
        proj_w = self.proj.weight
        up = up.to(dtype=proj_w.dtype)
        return self.proj(up)


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
