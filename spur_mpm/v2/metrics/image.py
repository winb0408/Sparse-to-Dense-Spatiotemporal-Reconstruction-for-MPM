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


def _volume_psnr_hf_gc(pred: np.ndarray, ref: np.ndarray, data_range: float) -> tuple[float, float]:
    """Global PSNR and signed XY gradient correlation with bounded scratch space."""
    sqerr = 0.0
    n = 0
    mx = my = xx = yy = xy = 0.0
    for start in range(0, pred.shape[0], 16):
        p = np.asarray(pred[start:start + 16], dtype=np.float64)
        r = np.asarray(ref[start:start + 16], dtype=np.float64)
        err = p - r
        sqerr += float(np.sum(err * err))
        for axis in (0, 1):
            if axis == 0:
                x = p[..., 1:, :-1] - p[..., :-1, :-1]
                y = r[..., 1:, :-1] - r[..., :-1, :-1]
            else:
                x = p[..., :-1, 1:] - p[..., :-1, :-1]
                y = r[..., :-1, 1:] - r[..., :-1, :-1]
            k = x.size
            if not k:
                continue
            bx, by = float(x.mean()), float(y.mean())
            x -= bx
            y -= by
            dx, dy = bx - mx, by - my
            weight = n * k / (n + k)
            xx += float(np.vdot(x, x)) + weight * dx * dx
            yy += float(np.vdot(y, y)) + weight * dy * dy
            xy += float(np.vdot(x, y)) + weight * dx * dy
            mx += dx * k / (n + k)
            my += dy * k / (n + k)
            n += k
    mse = sqerr / pred.size
    psnr = 100.0 if mse <= 1e-15 else float(10.0 * np.log10(float(data_range) ** 2 / mse))
    denom = np.sqrt(xx) * np.sqrt(yy)
    return psnr, float(xy / denom) if denom >= 1e-12 else 0.0


def evaluate_image_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    obs_mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> dict[str, float]:
    if obs_mask is None and pred.ndim == 3 and pred.size >= 16 * 1024**2 and pred.shape == ref.shape:
        psnr, hf_gc = _volume_psnr_hf_gc(pred, ref, data_range)
    else:
        psnr = psnr_np(pred, ref, data_range=data_range)
        hf_gc = high_freq_gradient_corr(pred, ref)
    out = {"psnr_full": psnr, "ssim": ssim_stack(pred, ref, data_range=data_range), "hf_gc_full": hf_gc}
    if obs_mask is not None:
        obs = np.asarray(obs_mask, dtype=bool)
        miss = ~obs
        out["psnr_missing"] = psnr_np(pred, ref, mask=miss, data_range=data_range)
        out["psnr_observed"] = psnr_np(pred, ref, mask=obs, data_range=data_range)
        out["hf_gc_missing"] = high_freq_gradient_corr(pred, ref, mask=miss)
        out["obs_fraction"] = float(obs.mean())
    return out
