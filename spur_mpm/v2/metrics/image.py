"""Image-space reconstruction metrics: full & missing-only PSNR, SSIM, and HF-GC."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from skimage.metrics import structural_similarity as _sk_ssim

__all__ = [
    "psnr_np",
    "ssim_stack",
    "high_freq_gradient_corr",
    "evaluate_image_metrics",
]


def psnr_np(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> float:
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return float("nan")
        mse = float(np.mean((p[m] - r[m]) ** 2))
    else:
        mse = float(np.mean((p - r) ** 2))
    if mse <= 1e-15:
        return 100.0
    return float(10.0 * np.log10((float(data_range) ** 2) / mse))


def ssim_stack(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    data_range: float = 1.0,
) -> float:
    p = np.asarray(pred, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    if p.ndim == 2:
        win = min(7, min(p.shape))
        if win % 2 == 0:
            win = max(3, win - 1)
        return float(_sk_ssim(r, p, data_range=float(data_range), win_size=win))
    if p.ndim == 3:
        win = min(7, min(p.shape[1], p.shape[2]))
        if win % 2 == 0:
            win = max(3, win - 1)
        dr = float(data_range)
        if p.shape[0] >= 16:
            with ThreadPoolExecutor(max_workers=min(16, p.shape[0])) as ex:
                vals = list(ex.map(lambda i: float(_sk_ssim(r[i], p[i], data_range=dr, win_size=win)), range(p.shape[0])))
        else:
            vals = [float(_sk_ssim(r[idx], p[idx], data_range=dr, win_size=win)) for idx in range(p.shape[0])]
        return float(np.mean(vals)) if vals else float("nan")
    raise ValueError(f"Expected 2D or 3D array, got {p.ndim}D")


def high_freq_gradient_corr(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> float:
    """High-Frequency Gradient Correlation (HF-GC) along XY planes.

    Measures Pearson correlation of spatial gradient magnitude / directional
    gradients; sharply penalizes posterior-mean oversmoothing.
    """
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    gy_p = p[..., 1:, :-1] - p[..., :-1, :-1]
    gx_p = p[..., :-1, 1:] - p[..., :-1, :-1]
    gy_r = r[..., 1:, :-1] - r[..., :-1, :-1]
    gx_r = r[..., :-1, 1:] - r[..., :-1, :-1]

    if mask is not None:
        m = np.asarray(mask, dtype=bool)[..., :-1, :-1]
        if not m.any():
            return float("nan")
        vp = np.concatenate([gy_p[m], gx_p[m]])
        vr = np.concatenate([gy_r[m], gx_r[m]])
    else:
        vp = np.concatenate([gy_p.ravel(), gx_p.ravel()])
        vr = np.concatenate([gy_r.ravel(), gx_r.ravel()])

    vp = vp - vp.mean()
    vr = vr - vr.mean()
    denom = float(np.linalg.norm(vp) * np.linalg.norm(vr))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(vp, vr) / denom)


def evaluate_image_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    obs_mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> dict[str, float]:
    out = {
        "psnr_full": psnr_np(pred, ref, data_range=data_range),
        "ssim": ssim_stack(pred, ref, data_range=data_range),
        "hf_gc_full": high_freq_gradient_corr(pred, ref),
    }
    if obs_mask is not None:
        obs = np.asarray(obs_mask, dtype=bool)
        miss = ~obs
        out["psnr_missing"] = psnr_np(pred, ref, mask=miss, data_range=data_range)
        out["psnr_observed"] = psnr_np(pred, ref, mask=obs, data_range=data_range)
        out["hf_gc_missing"] = high_freq_gradient_corr(pred, ref, mask=miss)
        out["obs_fraction"] = float(obs.mean())
    return out
