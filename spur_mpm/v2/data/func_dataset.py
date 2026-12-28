"""Functional 2D+T (TYX) calcium imaging PyTorch datasets for SPUR-MPM v2 (Phase 2, R1-08..R1-12).

Hardened against all Phase 2 failure modes:
- **R1-08 (Zero-RAM-OOM lazy loading)**: `.npy` movies are opened as read-only memmaps
  (`mmap_mode="r"`), single-stream movies alias `clean -> noisy` with zero copy, and
  normalization is applied lazily to each cropped `(T, Y, X)` slice in `__getitem__`.
- **R1-09 (Per-movie observed-pixel-only normalization)**: Never leaks training lab
  `(offset, scale)` onto external labs (UCL / Columbia / Harvard); fits `(offset, scale)`
  and dark pedestal `dark_b0` strictly on observed pixels (`M=1`) of each individual movie.
- **R1-10 (Neurofinder `info.json` parser)**: Reads exact `rate-hz` and `pixel_um`
  (properly converting `pixels-per-micron` reciprocals) per recording.
- **R1-12 (Dual-Track Low-Photon Stress Simulator)**: Provides `simulate_low_photon_movie`
  to synthesize 4x–10x photon-attenuated Poisson-Gaussian calcium movies for closed-loop
  PG-DC vs Hard-DC vs No-DC verification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spur_mpm.v2.data.io import apply_robust_norm, fit_robust_norm, read_volume
from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    distance_to_observed,
    generate_mask,
    interpolate_sparse,
)

__all__ = [
    "parse_neurofinder_info",
    "fit_movie_obs_norm",
    "simulate_low_photon_movie",
    "estimate_obs_noise_blind",
    "estimate_obs_noise_calibrated",
    "FuncClipDataset",
    "FuncWindowDataset",
    "load_func_records",
]


class NoiseEstimateError(RuntimeError):
    """Raised when a blind observation-only noise calibration cannot be estimated."""


# Training-time frozen fallback constants in normalized units for blind estimation
# failures.  Used only when the blind estimator returns no usable positive variance;
# every fallback is counted in dataset metadata / sample dicts (never silent).
BLIND_FALLBACK_ALPHA_NORM: float = 0.30
BLIND_FALLBACK_READ_VAR_NORM: float = 1.0e-4



def parse_neurofinder_info(info_path: str | Path) -> dict[str, float]:
    """Parse Neurofinder ``info.json`` into physical ``fps_hz`` and ``pixel_um`` (R1-10)."""
    meta = json.loads(Path(info_path).read_text(encoding="utf-8"))
    fps = float(meta.get("rate-hz", meta.get("fps_hz", 7.5)))
    pixel_um = 1.0
    if "um-per-pixel" in meta:
        pixel_um = float(meta["um-per-pixel"])
    elif "pixel_um" in meta:
        pixel_um = float(meta["pixel_um"])
    elif "pixels-per-micron" in meta and float(meta["pixels-per-micron"]) > 0:
        pixel_um = 1.0 / float(meta["pixels-per-micron"])
    elif "fov-um" in meta and "dimensions" in meta:
        # e.g. fov-um / width_px
        dims = meta["dimensions"]
        fov = meta["fov-um"]
        if isinstance(dims, (list, tuple)) and len(dims) >= 2:
            w_px = float(dims[-1])
            fov_val = float(fov[0] if isinstance(fov, (list, tuple)) else fov)
            if w_px > 0 and fov_val > 0:
                pixel_um = fov_val / w_px
    return {"fps_hz": fps, "pixel_um": float(pixel_um)}


def _open_movie_lazy(path: str | Path) -> np.ndarray:
    """Open `.npy` as read-only memmap (zero RAM duplication); fallback to `read_volume`."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p, mmap_mode="r")
    arr, _ = read_volume(p)
    return arr


def fit_movie_obs_norm(
    movie: np.ndarray,
    spec: SamplingSpecV2 | None = None,
    *,
    max_frames: int = 128,
    p_low: float = 1.0,
    p_high: float = 99.8,
    black_border: int = 16,
    obs_mask: np.ndarray | None = None,
    axis0_offset: int = 0,
    dark_b0_mode: str = "border_p1",
) -> dict[str, float]:
    """Fit observation-only normalization with separate dark pedestal and tissue offset.

    All statistics read ONLY observed pixels (``obs_mask`` if supplied, otherwise
    the deterministic mask generated for ``spec`` at ``axis0_offset``).  Changing
    any unobserved pixel therefore cannot change ``offset``, ``scale`` or
    ``dark_b0`` (R4-01 P0-1 input independence).

    The outer motion-correction border is excluded from the tissue percentile
    fit.  ``dark_b0`` is estimated from observed border pixels when present,
    while ``offset`` is a percentile of the interior observed tissue.

    ``dark_b0_mode``:
      - ``"border_p1"`` (default, legacy R1-R5): 1st percentile of observed
        border pixels.  Kept as the default for 100% backward compatibility.
      - ``"border_p1_nonneg"`` (R6 locked): 1st percentile of observed border
        pixels clipped at the non-negative instrument floor ``max(0.0, P1)``.
        Eliminates negative read-noise collapse (e.g. ``neurofinder.03.00`` 6x
        ``-8096 ADU``) without mistaking bright tissue-filled borders (e.g.
        ``03.00`` 1x median ``2475 ADU``) for a dark pedestal.
      - ``"border_median_nonneg"`` (diagnostic): median of observed border
        pixels clipped at ``max(0.0, median)``.
    """
    if dark_b0_mode not in ("border_p1", "border_p1_nonneg", "border_median_nonneg"):
        raise ValueError(
            f"Unsupported dark_b0_mode={dark_b0_mode!r}; expected 'border_p1', 'border_p1_nonneg', or 'border_median_nonneg'"
        )
    t_tot, h, w = movie.shape
    border = max(0, min(int(black_border), (h - 1) // 2, (w - 1) // 2))
    # R5/Q0 Fix E: choose a sampling stride COPRIME with ky so a 1600-frame movie
    # with max_frames=128 does not sample only ONE PSIS phase (legacy step=12 with
    # ky=4 gives plan 12%4==0 -> only phase 0).  We start from ceil(t/max_frames)
    # (evenly covers the movie) and increment until gcd(step, ky)==1.
    step_t = max(1, int(np.ceil(float(t_tot) / float(max(1, int(max_frames))))))
    if spec is not None and spec.axes == "TYX":
        ky_int = int(spec.ky)
        if ky_int > 1:
            while step_t < t_tot and np.gcd(step_t, ky_int) != 1:
                step_t += 1
    sub_t = np.arange(0, t_tot, step_t)[:max_frames]
    sub = np.asarray(movie[sub_t], dtype=np.float32)
    interior = np.ones((h, w), dtype=bool)
    if border:
        interior[:border] = False
        interior[-border:] = False
        interior[:, :border] = False
        interior[:, -border:] = False
    border_mask = ~interior

    if obs_mask is not None:
        m_full = np.asarray(obs_mask, dtype=bool)
        if m_full.shape != tuple(movie.shape):
            raise ValueError(f"obs_mask shape {m_full.shape} != movie shape {movie.shape}")
        sub_m = m_full[sub_t]
    elif spec is not None:
        sub_m = np.stack(
            [generate_mask((1, h, w), spec, axis0_offset=int(axis0_offset) + int(t_orig))[0] for t_orig in sub_t],
            axis=0,
        )
    else:
        sub_m = np.ones((sub_t.size, h, w), dtype=bool)

    obs_vals = [sub[i][sub_m[i] & interior] for i in range(sub.shape[0])]
    dark_vals = [sub[i][sub_m[i] & border_mask] for i in range(sub.shape[0])] if border else []
    vals = np.concatenate([v for v in obs_vals if v.size]) if any(v.size for v in obs_vals) else np.empty(0, dtype=np.float32)
    if vals.size == 0:
        vals = sub[sub_m].ravel()
    border_obs_pool = (
        np.concatenate([v for v in dark_vals if v.size])
        if any(v.size for v in dark_vals)
        else np.empty(0, dtype=np.float32)
    )
    has_border_obs = bool(border > 0 and border_obs_pool.size > 0)
    dark_pool = border_obs_pool if has_border_obs else vals

    if dark_b0_mode == "border_p1_nonneg":
        raw_b0 = float(np.percentile(dark_pool, 1.0)) if dark_pool.size else (float(np.percentile(vals, 0.1)) if vals.size else 0.0)
        dark_b0 = max(0.0, raw_b0)
    elif dark_b0_mode == "border_median_nonneg":
        if has_border_obs:
            dark_b0 = max(0.0, float(np.median(border_obs_pool)))
        elif vals.size:
            dark_b0 = max(0.0, float(np.percentile(vals, 1.0)))
        else:
            dark_b0 = 0.0
    else:
        dark_b0 = float(np.percentile(dark_pool, 1.0)) if dark_pool.size else float(np.percentile(vals, 0.1))
    lo = float(np.percentile(vals, p_low))
    # Degenerate/very dark movies still need a nonzero tissue pedestal above
    # the detector pedestal; this is metadata, not an extra subtraction.
    if lo <= dark_b0 + 1e-6:
        lo = float(np.percentile(vals, 10.0))
    hi = float(np.percentile(vals, p_high))
    scale = max(hi - lo, 1e-6)
    return {
        "offset": lo,
        "scale": scale,
        "dark_b0": dark_b0,
        "black_border": float(border),
        "p_low": float(p_low),
        "p_high": float(p_high),
        "dark_b0_mode": str(dark_b0_mode),
    }


def estimate_obs_noise_calibrated(
    rec: dict[str, Any],
    *,
    photon_reduction: float = 1.0,
) -> dict[str, float]:
    """Path 3: independent instrument calibration propagated into normalized units.

    Uses only stored detector calibration metadata (``noise_params``) and the
    degraded-segment ``norm_stats`` of this record; never reads dense reference.
    """
    params = rec.get("noise_params", {}) or {}
    st = rec.get("norm_stats", {}) or {}
    scale = max(float(st.get("scale", 1.0)), 1e-6)
    factor = float(photon_reduction)
    alpha = float(params.get("alpha_adu", 1.0)) * factor / scale
    read_var = float(params.get("read_var_adu", 1.0)) * (factor ** 2) / (scale ** 2)
    return {
        "alpha": float(alpha),
        "read_var": float(read_var),
        "source": "calibrated_metadata",
        "fallback": 0.0,
    }


def estimate_obs_noise_blind(
    y_obs_raw: np.ndarray,
    mask: np.ndarray,
    norm_stats: dict[str, float],
    *,
    fallback_alpha: float = BLIND_FALLBACK_ALPHA_NORM,
    fallback_read_var: float = BLIND_FALLBACK_READ_VAR_NORM,
) -> dict[str, float]:
    """Path 2: blind observation-only Poisson-Gaussian noise estimate (R4-01 P0-1).

    Strictly reads the degraded observed stream ``y_obs_raw``, the observation
    mask ``mask`` and the already-fitted obs-only ``norm_stats`` of this
    segment.  Uses rank-quantile bins over the fast-scan X second difference
    with a non-negative weighted least-squares fit of the physical variance law
    ``Var(Y|x) = alpha * max((x - offset)/scale + (offset - b0)/scale, 0) + rvar``.
    Returns a dict with ``alpha``, ``read_var`` in normalized units, ``source``,
    ``fallback`` (1.0 when a frozen fallback constant was used) and
    ``fallback_reason``.  Never raises on usable data; degenerate inputs use the
    explicitly counted training-time fallback.
    """
    st = dict(norm_stats)
    scale = max(float(st.get("scale", 1.0)), 1e-6)
    dark_offset = (float(st.get("offset", 0.0)) - float(st.get("dark_b0", 0.0))) / scale
    m = np.asarray(mask, dtype=bool)
    y_src = np.asarray(y_obs_raw)
    if y_src.ndim != 3 or m.shape != y_src.shape:
        raise ValueError(f"Expected 3D y_obs_raw/mask, got {y_src.shape} / {m.shape}")
    # R4-01 P0-1 performance: bound work with a deterministic temporal stride over
    # frames BEFORE casting to float64.  Only observed pixels of the sampled frames
    # are read; unobserved-pixel perturbation invariance is preserved exactly.
    t_total = int(y_src.shape[0])
    if t_total > 64:
        step_t = max(1, t_total // 64)
        idx_t = np.arange(0, t_total, step_t)[:64]
        y = np.asarray(y_src[idx_t], dtype=np.float64)
        m = m[idx_t]
    else:
        y = np.asarray(y_src, dtype=np.float64)
    if y.ndim != 3 or m.shape != y.shape:
        raise ValueError(f"Expected 3D y_obs_raw/mask, got {y.shape} / {m.shape}")

    yn = (y - float(st.get("offset", 0.0))) / scale
    if yn.shape[-1] < 4:
        return {
            "alpha": float(fallback_alpha), "read_var": float(fallback_read_var),
            "source": "frozen_fallback", "fallback": 1.0, "fallback_reason": "width_lt_4",
        }
    lap_x = (yn[..., :-2] - 2.0 * yn[..., 1:-1] + yn[..., 2:]) / np.sqrt(6.0)
    mid_x = 0.5 * (yn[..., :-2] + yn[..., 2:])
    valid = m[..., :-2] & m[..., 1:-1] & m[..., 2:]
    if not valid.any():
        return {
            "alpha": float(fallback_alpha), "read_var": float(fallback_read_var),
            "source": "frozen_fallback", "fallback": 1.0, "fallback_reason": "no_observed_triples",
        }
    x_vals = np.maximum(mid_x[valid] + dark_offset, 0.0)
    sq_res = lap_x[valid] ** 2
    # Deterministic strided subsample of observed pixels for bounded CPU/RAM.
    # The stride depends only on the observed-pixel count; unobserved pixels
    # never enter x_vals/sq_res, so P0-1 perturbation invariance is preserved.
    if x_vals.size > 4_000_000:
        stride = max(1, int(x_vals.size // 4_000_000))
        x_vals = x_vals[::stride]
        sq_res = sq_res[::stride]
    if x_vals.size < 64:
        return {
            "alpha": float(fallback_alpha), "read_var": float(fallback_read_var),
            "source": "frozen_fallback", "fallback": 1.0, "fallback_reason": "too_few_pixels",
        }

    chi2_med_factor = 0.454936423119572
    order = np.argsort(x_vals, kind="stable")
    x_s = x_vals[order]
    sq_s = sq_res[order]
    n = x_s.size
    # Use 16 equal-count rank bins so ties (e.g. clipped/non-negative zeros) never
    # collapse the quantile grid into a single edge.  Bins with identical x are
    # merged implicitly by the weighted fit on their mean x.
    n_bins = 16
    edges = np.linspace(0, n, n_bins + 1, dtype=np.int64)
    means, vars_, weights = [], [], []
    for lo_i, hi_i in zip(edges[:-1], edges[1:]):
        lo_i, hi_i = int(lo_i), int(hi_i)
        if hi_i - lo_i < 32:
            continue
        xx = x_s[lo_i:hi_i]
        ss = sq_s[lo_i:hi_i]
        means.append(float(xx.mean()))
        vars_.append(float(np.median(ss) / chi2_med_factor))
        weights.append(float(hi_i - lo_i))

    if max(vars_) <= 1e-12 if vars_ else True:
        return {
            "alpha": float(fallback_alpha), "read_var": float(fallback_read_var),
            "source": "frozen_fallback", "fallback": 1.0, "fallback_reason": "zero_variance_dark_clip",
        }
    if len(means) < 2 or not np.isfinite(means).all() or not np.isfinite(vars_).all():
        rv = max(float(np.median(sq_res) / chi2_med_factor), 0.0)
        return {
            "alpha": 0.0, "read_var": rv, "source": "blind_obs_x_laplacian_lowbin",
            "fallback": 0.0, "fallback_reason": "",
        }

    xm = np.asarray(means, dtype=np.float64)
    yv = np.asarray(vars_, dtype=np.float64)
    wt = np.asarray(weights, dtype=np.float64)
    wt = wt / wt.sum()
    x_bar = float(np.sum(wt * xm))
    y_bar = float(np.sum(wt * yv))
    denom = float(np.sum(wt * (xm - x_bar) ** 2))
    candidates: list[tuple[float, float]] = []
    if denom > 1e-12:
        a = float(np.sum(wt * (xm - x_bar) * (yv - y_bar)) / denom)
        r = y_bar - a * x_bar
        if a >= 0.0 and r >= 0.0:
            candidates.append((a, r))
    s2 = float(np.sum(wt * xm * xm))
    if s2 > 1e-12:
        candidates.append((max(float(np.sum(wt * xm * yv) / s2), 0.0), 0.0))
    candidates.append((0.0, max(y_bar, 0.0)))
    best_a, best_r = min(candidates, key=lambda ar: float(np.sum(wt * (yv - ar[0] * xm - ar[1]) ** 2)))
    if not (np.isfinite(best_a) and np.isfinite(best_r)) or (best_a <= 0.0 and best_r <= 1e-12):
        return {
            "alpha": float(fallback_alpha), "read_var": float(fallback_read_var),
            "source": "frozen_fallback", "fallback": 1.0, "fallback_reason": "degenerate_fit",
        }
    return {
        "alpha": float(best_a),
        "read_var": float(max(best_r, 0.0)),
        "source": "blind_obs_x_laplacian",
        "fallback": 0.0,
        "fallback_reason": "",
    }



def simulate_low_photon_movie(
    clean_movie: np.ndarray,
    *,
    photon_reduction: float = 6.0,
    alpha_adu: float = 1.0,
    read_var_adu: float = 1.0,
    dark_pedestal_b0: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Synthesize controlled 4x–10x low-photon Poisson-Gaussian calcium movie (R1-12 dual-track).

    Takes a clean/native fluorescence movie ``(T, H, W)``, subtracts dark pedestal ``b0``,
    scales expected photon count down by ``photon_reduction``, samples exact Poisson shot
    noise + Gaussian read noise, and rescales back to the clean physical scale so metrics
    and PG-DC parameters ``(alpha_eff, read_var_eff)`` are known analytically.
    """
    if photon_reduction <= 0.0:
        raise ValueError(f"photon_reduction must be > 0, got {photon_reduction}")
    rng = np.random.default_rng(int(seed))
    clean = np.asarray(clean_movie, dtype=np.float64)
    b0 = float(np.percentile(clean, 1.0)) if dark_pedestal_b0 is None else float(dark_pedestal_b0)
    phys = np.maximum(clean - b0, 0.0)

    # Expected photon count per pixel after attenuation factor `photon_reduction`
    gain = max(float(alpha_adu), 1e-6)
    lam = np.maximum(phys / (gain * float(photon_reduction)), 0.0)
    photons = rng.poisson(lam).astype(np.float64)
    # Rescale back to clean physical ADU scale and add rescaled read noise
    read_std = float(np.sqrt(max(float(read_var_adu), 0.0)))
    noisy_phys = photons * (gain * float(photon_reduction)) + rng.normal(0.0, read_std * float(photon_reduction), size=phys.shape)
    noisy = (noisy_phys + b0).astype(np.float32)

    # Analytical effective noise variance in physical scale:
    # Var(noisy | phys) = (gain * photon_reduction) * phys + (read_var_adu * photon_reduction^2)
    meta = {
        "photon_reduction": float(photon_reduction),
        "dark_pedestal_b0": b0,
        "alpha_eff_adu": float(gain * photon_reduction),
        "read_var_eff_adu": float(max(read_var_adu, 0.0) * (photon_reduction ** 2)),
        "mean_photons_per_px": float(np.mean(lam)),
    }
    return noisy, meta


def load_func_records(
    records: list[dict[str, Any]],
    *,
    norm_stats: dict[str, float] | None = None,
    spec: SamplingSpecV2 | None = None,
    per_movie_norm: bool = True,
    black_border: int = 16,
    frame_range: tuple[int, int] | None = None,
    noise_stats_by_movie: dict[str, dict[str, float]] | None = None,
    dark_b0_mode: str = "border_p1",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Lazily open functional TYX movies (memmap for `.npy`) with per-movie obs-only norm (R1-08/09).

    When ``per_movie_norm=True`` (default, recommended for multi-lab Neurofinder), each movie
    stores its own observed-pixel-only ``norm_stats`` and normalizes lazily per crop in
    ``FuncClipDataset`` / ``FuncWindowDataset`` (zero RAM duplication). If ``norm_stats`` is
    explicitly passed with ``per_movie_norm=False``, applies shared stats as in legacy tests.
    """
    loaded: list[dict[str, Any]] = []
    raw_for_global: list[np.ndarray] = []

    for rec in records:
        if "noisy_array" in rec:
            noisy = np.asarray(rec["noisy_array"], dtype=np.float32)
            is_lazy = False
        else:
            noisy = _open_movie_lazy(rec["noisy_path"])
            is_lazy = isinstance(noisy, np.memmap) or Path(rec["noisy_path"]).suffix.lower() == ".npy"

        if frame_range is not None:
            start, stop = (max(0, int(frame_range[0])), int(frame_range[1]))
            noisy = noisy[start:stop]

        if "clean_array" in rec and rec["clean_array"] is not None:
            clean = np.asarray(rec["clean_array"], dtype=np.float32)
        elif rec.get("clean_path") and str(rec["clean_path"]) != str(rec.get("noisy_path", "")):
            clean = _open_movie_lazy(rec["clean_path"])
        else:
            # Single-stream zero-copy alias!
            clean = noisy
        if frame_range is not None and clean is not noisy:
            start, stop = (max(0, int(frame_range[0])), int(frame_range[1]))
            clean = clean[start:stop]

        if noisy.shape != clean.shape or noisy.ndim != 3:
            raise ValueError(f"Expected matching 3D TYX movies, got noisy={noisy.shape}, clean={clean.shape}")

        fps_hz = float(rec.get("fps_hz", 7.5))
        pixel_um = float(rec.get("pixel_um", 1.0))
        if rec.get("info_path") and Path(rec["info_path"]).exists():
            parsed = parse_neurofinder_info(rec["info_path"])
            fps_hz = float(rec.get("fps_hz", parsed["fps_hz"]))
            pixel_um = float(rec.get("pixel_um", parsed["pixel_um"]))

        item: dict[str, Any] = {
            "sample_id": str(rec["sample_id"]),
            "group_id": str(rec["group_id"]),
            "pixel_um": pixel_um,
            "fps_hz": fps_hz,
            "lazy_norm": bool(is_lazy),
            "noise_params": dict((noise_stats_by_movie or {}).get(str(rec["sample_id"]), {})),
        }

        if per_movie_norm and norm_stats is None:
            m_stats = fit_movie_obs_norm(noisy, spec=spec, black_border=black_border, dark_b0_mode=dark_b0_mode)
            item["norm_stats"] = m_stats
            if is_lazy:
                # Keep read-only memmap; normalize cropped slices lazily in __getitem__
                item["raw_noisy"] = noisy
                item["raw_clean"] = clean
                item["noisy"] = noisy
                item["clean"] = clean
            else:
                # Keep an explicit raw reference for Track-B physical-domain
                # noise injection.  `noisy` remains normalized for legacy users;
                # the raw arrays alias the same storage and do not duplicate RAM.
                item["raw_noisy"] = noisy
                item["raw_clean"] = clean
                item["noisy"] = apply_robust_norm(np.asarray(noisy, dtype=np.float32), m_stats, clip_min=-0.2, clip_max=4.0)
                item["clean"] = (
                    item["noisy"]
                    if clean is noisy
                    else apply_robust_norm(np.asarray(clean, dtype=np.float32), m_stats, clip_min=-0.2, clip_max=4.0)
                )
        else:
            item["raw_noisy"] = noisy
            item["raw_clean"] = clean
            if norm_stats is None:
                # Subsample for global stats without loading full memmap
                step_t = max(1, clean.shape[0] // 64)
                raw_for_global.append(np.asarray(clean[::step_t], dtype=np.float32))
        loaded.append(item)

    if per_movie_norm and norm_stats is None:
        summary_stats = dict(loaded[0]["norm_stats"]) if loaded else {"offset": 0.0, "scale": 1.0, "dark_b0": 0.0}
        summary_stats["per_movie_obs_norm"] = 1.0
        return loaded, summary_stats

    stats = fit_robust_norm(raw_for_global) if norm_stats is None else dict(norm_stats)
    for item in loaded:
        item["norm_stats"] = dict(stats)
        rn = item.pop("raw_noisy")
        rc = item.pop("raw_clean")
        item["raw_noisy"] = rn
        item["raw_clean"] = rc
        if item["lazy_norm"]:
            item["noisy"] = rn
            item["clean"] = rc
        else:
            item["noisy"] = apply_robust_norm(np.asarray(rn, dtype=np.float32), stats, clip_min=-0.2, clip_max=4.0)
            item["clean"] = (
                item["noisy"]
                if rc is rn
                else apply_robust_norm(np.asarray(rc, dtype=np.float32), stats, clip_min=-0.2, clip_max=4.0)
            )
    return loaded, stats


def _extract_normalized_clip(
    rec: dict[str, Any],
    sl: tuple[slice, slice, slice],
    *,
    low_photon_reduction: float | None = None,
    noise_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    noisy = rec.get("raw_noisy", rec["noisy"])
    clean = rec.get("raw_clean", rec["clean"])
    n_raw = np.asarray(noisy[sl], dtype=np.float32)
    same = clean is noisy
    c_raw = n_raw.copy() if same else np.asarray(clean[sl], dtype=np.float32)
    if low_photon_reduction is not None:
        # Inject in physical ADU before normalization.  The clean target is
        # never modified; calibrated detector parameters come from the native
        # movie's reference-only noise_stats entry.
        params = rec.get("noise_params", {})
        n_raw, _ = simulate_low_photon_movie(
            n_raw,
            photon_reduction=low_photon_reduction,
            alpha_adu=float(params.get("alpha_adu", 1.0)),
            read_var_adu=float(params.get("read_var_adu", 1.0)),
            dark_pedestal_b0=float(params.get("dark_pedestal_b0", rec.get("norm_stats", {}).get("dark_b0", 0.0))),
            seed=int(noise_seed),
        )
    st = rec.get("norm_stats", {})
    # Physical-domain injection always starts from raw ADU.  This matters for
    # in-memory arrays too: `load_func_records` keeps normalized compatibility
    # views, but Track B must never inject Poisson noise into [0, 1] data.
    if "raw_noisy" in rec or rec.get("lazy_norm", False) or low_photon_reduction is not None:
        n_clip = apply_robust_norm(n_raw, st, clip_min=-0.2, clip_max=4.0)
        c_clip = apply_robust_norm(c_raw, st, clip_min=-0.2, clip_max=4.0)
    else:
        n_clip, c_clip = n_raw, c_raw
    return n_clip, c_clip


def _extract_degraded_raw_clip(
    rec: dict[str, Any],
    sl: tuple[slice, slice, slice],
    *,
    low_photon_reduction: float | None = None,
    noise_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice first, then inject physical low-photon degradation (R4-01 P0-1)."""
    noisy = rec.get("raw_noisy", rec["noisy"])
    clean = rec.get("raw_clean", rec["clean"])
    n_raw = np.asarray(noisy[sl], dtype=np.float32)
    same = clean is noisy
    c_raw = n_raw.copy() if same else np.asarray(clean[sl], dtype=np.float32)
    if low_photon_reduction is not None:
        params = rec.get("noise_params", {})
        b0 = float(params.get("dark_pedestal_b0", rec.get("norm_stats", {}).get("dark_b0", 0.0)))
        # R5/Q0 P0-1: callers must pass an already-sanitized clip (unobserved
        # pixels set to the dark pedestal b0) before this RNG-consuming Poisson
        # draw; see _extract_degraded_raw_clip_sanitized.  This legacy function
        # keeps the old behaviour for any untouched caller.
        n_raw, _ = simulate_low_photon_movie(
            n_raw,
            photon_reduction=low_photon_reduction,
            alpha_adu=float(params.get("alpha_adu", 1.0)),
            read_var_adu=float(params.get("read_var_adu", 1.0)),
            dark_pedestal_b0=b0,
            seed=int(noise_seed),
        )
    return np.asarray(n_raw, dtype=np.float32), c_raw


def _extract_degraded_raw_clip_sanitized(
    rec: dict[str, Any],
    sl: tuple[slice, slice, slice],
    mask_pre: np.ndarray,
    *,
    low_photon_reduction: float | None = None,
    noise_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice, zero/sanitize unobserved pixels to b0, THEN inject noise.

    R5/Q0 P0-1: the Poisson-Gaussian simulator draws one Poisson+normal sample
    per pixel in row-major order.  Sanitizing unobserved pixels to the dark
    pedestal before the draw makes them contribute zero expected photons and
    keeps them from altering the RNG sample received by observed pixels, so
    unobserved-pixel perturbation invariance holds exactly even under noise.
    """
    noisy = rec.get("raw_noisy", rec["noisy"])
    clean = rec.get("raw_clean", rec["clean"])
    n_raw = np.asarray(noisy[sl], dtype=np.float32)
    same = clean is noisy
    c_raw = n_raw.copy() if same else np.asarray(clean[sl], dtype=np.float32)
    m_pre = np.asarray(mask_pre, dtype=bool)
    if m_pre.shape != n_raw.shape:
        raise ValueError(f"mask_pre shape {m_pre.shape} != clip shape {n_raw.shape}")
    if low_photon_reduction is not None:
        params = rec.get("noise_params", {})
        b0 = float(params.get("dark_pedestal_b0", rec.get("norm_stats", {}).get("dark_b0", 0.0)))
        n_san = np.where(m_pre, n_raw, np.float32(b0)).astype(np.float32)
        n_raw, _ = simulate_low_photon_movie(
            n_san,
            photon_reduction=low_photon_reduction,
            alpha_adu=float(params.get("alpha_adu", 1.0)),
            read_var_adu=float(params.get("read_var_adu", 1.0)),
            dark_pedestal_b0=b0,
            seed=int(noise_seed),
        )
        n_raw = np.where(m_pre, n_raw, np.float32(b0)).astype(np.float32)
    return np.asarray(n_raw, dtype=np.float32), c_raw


def _prepare_tyx_clip_obs_only(
    rec: dict[str, Any],
    raw_degraded: np.ndarray,
    raw_clean: np.ndarray,
    spec: SamplingSpecV2,
    *,
    t0: int,
    black_border: int = 16,
    noise_estimation: str = "blind_obs",
    low_photon_reduction: float | None = None,
    mask: np.ndarray | None = None,
    y0: int = 0,
    dark_b0_mode: str = "border_p1",
) -> dict[str, Any]:
    """R4-01 P0-1: mask first, then fit normalization + noise from observed degraded clip only.

    R5/Q0 fixes:
    - ``mask`` may be precomputed (post-augmentation single mask) so normalization,
      blind noise estimation and assembly all share the exact same mask.
    - ``y0`` is passed into ``generate_mask`` as ``axis1_offset`` so cropped masks
      match the full-movie slice point-wise (Fix D).
    - ``cool``: clips are augmented (flipped) BEFORE this function is called by
      ``FuncClipDataset`` so normalization never sees a un-flipped raw clip.
    """
    t_len, h, w = raw_degraded.shape
    if mask is None:
        mask = generate_mask((t_len, h, w), spec, axis0_offset=int(t0), axis1_offset=int(y0))
    else:
        mask = np.asarray(mask, dtype=bool)
    st = fit_movie_obs_norm(
        raw_degraded, obs_mask=mask, black_border=black_border, dark_b0_mode=dark_b0_mode,
    )
    # R4-01 P0-1: only OBSERVED degraded pixels may enter the normalized stream;
    # unobserved pixels are zeroed BEFORE normalization so they cannot leak into
    # the input tensor (even via a clip clamp).
    y_obs_raw = np.where(mask, raw_degraded, np.float32(0.0))
    n_clip = apply_robust_norm(y_obs_raw, st, clip_min=-0.2, clip_max=4.0)
    # Fix G: re-zero unobserved pixels AFTER normalization (clamp can lift 0 to -0.2).
    n_clip = np.where(mask, n_clip, np.float32(0.0))
    c_clip = apply_robust_norm(raw_clean, st, clip_min=-0.2, clip_max=4.0)
    dark_offset = (float(st["offset"]) - float(st["dark_b0"])) / max(float(st["scale"]), 1e-6)
    factor = float(low_photon_reduction) if low_photon_reduction is not None else 1.0
    rec_for_noise = dict(rec)
    rec_for_noise["norm_stats"] = st
    if noise_estimation == "calibrated_metadata":
        est = estimate_obs_noise_calibrated(rec_for_noise, photon_reduction=factor)
    else:
        est = estimate_obs_noise_blind(y_obs_raw, mask, st)
    return {
        "mask": mask,
        "noisy_norm": n_clip,
        "clean_norm": c_clip,
        "norm_stats": st,
        "dark_offset_norm": float(dark_offset),
        "alpha_override": float(est["alpha"]),
        "read_var_override": float(est["read_var"]),
        "noise_source": str(est.get("source", "blind_obs")),
        "noise_fallback": float(est.get("fallback", 0.0)),
        "noise_fallback_reason": str(est.get("fallback_reason", "")),
    }


def _normalized_pg_overrides(rec: dict[str, Any], *, photon_factor: float = 1.0) -> tuple[float | None, float | None]:
    """Return per-record PG-DC parameters in normalized movie units (path 3 calibrated)."""
    params = rec.get("noise_params", {})
    if not params:
        return None, None
    est = estimate_obs_noise_calibrated(rec, photon_reduction=photon_factor)
    return est["alpha"], est["read_var"]


def _dark_offset_norm(rec: dict[str, Any]) -> float:
    st = rec.get("norm_stats", {}) or {}
    scale = max(float(st.get("scale", 1.0)), 1e-6)
    return float((float(st.get("offset", 0.0)) - float(st.get("dark_b0", 0.0))) / scale)


def _build_dist_map(
    mask: np.ndarray,
    spec: SamplingSpecV2,
    pixel_um: float,
    *,
    dist_map_mode: str = "normalized",
) -> np.ndarray:
    """Build the TYX distance-to-observed map.

    ``dist_map_mode="normalized"`` (default, T0-compatible): normalized by
    ``ky * pixel_um`` per geometry.
    ``dist_map_mode="physical_um"`` (T1/T2): true physical distance in µm divided
    by the fixed constant scale 10 µm, so ``ky=2/4/8`` share one reference scale.
    """
    if dist_map_mode == "physical_um":
        return distance_to_observed(
            mask,
            axes="TYX",
            sampling_dy_dz=(1.0, float(pixel_um)),
            normalize_by_stride=False,
            fixed_scale_um=10.0,
        )
    if dist_map_mode != "normalized":
        raise ValueError(f"Unsupported dist_map_mode={dist_map_mode!r}")
    return distance_to_observed(
        mask,
        axes="TYX",
        sampling_dy_dz=(1.0, float(pixel_um)),
        normalize_by=max(float(spec.ky) * float(pixel_um), 1e-3),
    )


def _build_tyx_item(
    noisy_clip: np.ndarray,
    clean_clip: np.ndarray,
    pixel_um: float,
    spec: SamplingSpecV2,
    *,
    t0: int,
    sample_id: str,
    temporal_blend_i0: float = 0.0,
    alpha_override: float | None = None,
    read_var_override: float | None = None,
    dark_offset_norm: float = 0.0,
    noise_fallback: float | None = None,
    noise_source: str | None = None,
    val_factor: float | None = None,
    mask: np.ndarray | None = None,
    y0: int = 0,
    dist_map_mode: str = "normalized",
) -> dict[str, Any]:
    t_len, h, w = noisy_clip.shape
    if mask is None:
        mask = generate_mask((t_len, h, w), spec, axis0_offset=t0, axis1_offset=int(y0))
    else:
        mask = np.asarray(mask, dtype=bool)
    y_obs = apply_mask(noisy_clip, mask)
    i0 = interpolate_sparse(y_obs, mask, axes="TYX", temporal_blend=temporal_blend_i0)
    dist_y = _build_dist_map(mask, spec, pixel_um, dist_map_mode=dist_map_mode)

    item = {
        "sample_id": sample_id,
        "t0": int(t0),
        "y0": int(y0),
        "spec_tag": spec.tag,
        "target": torch.from_numpy(clean_clip[None, ...].copy()),
        "y_obs": torch.from_numpy(y_obs[None, ...].copy()),
        "mask": torch.from_numpy(mask[None, ...].astype(np.float32)),
        "i0": torch.from_numpy(i0[None, ...].copy()),
        "dist_map": torch.from_numpy(dist_y[None, ...].copy()),
    }
    if alpha_override is not None:
        item["alpha_override"] = float(alpha_override)
    if read_var_override is not None:
        item["read_var_override"] = float(read_var_override)
    # Fix G: always emit the key (even 0.0) so B>1 DataLoader collation never fails.
    item["dark_offset_norm"] = float(dark_offset_norm)
    if noise_fallback is not None:
        item["noise_fallback"] = float(noise_fallback)
    if noise_source is not None:
        item["noise_source"] = str(noise_source)
    if val_factor is not None:
        item["val_factor"] = float(val_factor)
    return item


def _random_flip_flags(rng: np.random.Generator, augment: bool) -> tuple[bool, bool]:
    """Return ``(flip_y, flip_x)``; ordering matches the legacy RNG consumption.

    Legacy: first ``rng.random()`` decided X flip, second decided Y flip.  We
    keep that exact order so non-augmented and flipped draws are reproducible.
    """
    if not augment:
        return False, False
    fx = bool(rng.random() < 0.5)
    fy = bool(rng.random() < 0.5)
    return fy, fx


def _apply_flip_3d(arr: np.ndarray, *, flip_y: bool, flip_x: bool) -> np.ndarray:
    out = arr
    if flip_y:
        out = out[:, ::-1, :]
    if flip_x:
        out = out[:, :, ::-1]
    return np.ascontiguousarray(out)


def _stratified_schedule(
    n: int,
    choices: list[Any],
    *,
    seed: int,
    epoch: int,
    stream_tag: int,
) -> list[Any]:
    """Deterministic per-epoch stratified shuffled schedule (exact counts up to 1).

    Every epoch draws an independent permutation seeded only by
    ``(seed, epoch, stream_tag)``.  Geometry and photon-factor schedules use
    distinct ``stream_tag`` values so they are statistically independent and can
    never be bound by ``idx % k``.
    """
    n = int(n)
    if n <= 0 or not choices:
        return []
    base = [choices[i % len(choices)] for i in range(n)]
    rng = np.random.default_rng([int(seed), int(epoch), int(stream_tag)])
    order = rng.permutation(n)
    return [base[int(i)] for i in order]


def _is_sparse_record(rec: dict[str, Any]) -> bool:
    if rec.get("sparse_y_obs") is not None and rec.get("sparse_mask") is not None:
        return True
    return bool(rec.get("is_sparse")) and rec.get("y_obs") is not None and rec.get("mask") is not None


def _get_sparse_arrays(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if rec.get("sparse_y_obs") is not None and rec.get("sparse_mask") is not None:
        y = np.asarray(rec["sparse_y_obs"], dtype=np.float32)
        m = np.asarray(rec["sparse_mask"], dtype=bool)
        cl = rec.get("sparse_clean")
    else:
        y = np.asarray(rec["y_obs"], dtype=np.float32)
        m = np.asarray(rec["mask"], dtype=bool)
        cl = rec.get("clean_array")
    if y.shape != m.shape or y.ndim != 3:
        raise ValueError(f"Sparse y_obs/mask must be matching 3D TYX arrays, got {y.shape} vs {m.shape}")
    c = None if cl is None else np.asarray(cl, dtype=np.float32)
    if c is not None and c.shape != y.shape:
        raise ValueError(f"Sparse clean shape {c.shape} != {y.shape}")
    return y, m, c


def _degrade_sparse_observed(
    y_obs: np.ndarray,
    mask: np.ndarray,
    factor: float | None,
    params: dict[str, float],
    *,
    dark_b0: float,
    seed: int,
) -> np.ndarray:
    if factor is None or float(factor) == 1.0:
        return np.asarray(y_obs, dtype=np.float32)
    noisy, _ = simulate_low_photon_movie(
        np.where(mask, y_obs, np.float32(0.0)),
        photon_reduction=float(factor),
        alpha_adu=float(params.get("alpha_adu", 1.0)),
        read_var_adu=float(params.get("read_var_adu", 1.0)),
        dark_pedestal_b0=float(params.get("dark_pedestal_b0", dark_b0)),
        seed=int(seed),
    )
    return np.where(mask, noisy, np.float32(0.0)).astype(np.float32, copy=False)


class FuncClipDataset(Dataset):
    """Random ``(T, Y, X)`` clip dataset for functional calcium imaging training.

    R5/Q0 fixes:
    - Spatial flips are applied to the degraded dense clip and clean target
      BEFORE a single observation mask is generated for the global ``(t0, y0)``
      offset; obs-only normalization, blind noise estimation and assembly all
      reuse that exact mask (eliminating the Y-flip double-mask bug).
    - Real sparse input ``(y_obs, mask)`` records are supported with a
      synchronous flip path that flips observations and mask together.
    - Multi-``ky`` stratified geometry sampling (``ky_choices`` +
      ``pattern_by_ky``) decoupled from ``low_photon_reductions`` via
      independent per-epoch permutations.
    """

    axes: str = "TYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_tyx: tuple[int, int, int] = (64, 128, 128),
        clips_per_epoch: int = 512,
        seed: int = 0,
        augment: bool = True,
        temporal_blend_i0: float = 0.0,
        balance_by_group: bool = False,
        low_photon_reduction: float | None = None,
        low_photon_reductions: tuple[float, ...] | list[float] | None = None,
        noise_estimation: str = "blind_obs",
        black_border: int = 16,
        ky_choices: tuple[int, ...] | list[int] | None = None,
        pattern_by_ky: dict[int, tuple[str, ...] | list[str]] | None = None,
        dist_map_mode: str = "normalized",
        dark_b0_mode: str = "border_p1",
    ) -> None:
        if spec.axes != "TYX":
            raise ValueError(f"FuncClipDataset requires TYX SamplingSpecV2, got {spec.axes!r}")
        if dark_b0_mode not in ("border_p1", "border_p1_nonneg", "border_median_nonneg"):
            raise ValueError(
                f"Unsupported dark_b0_mode={dark_b0_mode!r}; expected 'border_p1', 'border_p1_nonneg', or 'border_median_nonneg'"
            )
        if not items:
            raise ValueError("FuncClipDataset received empty items list")
        if noise_estimation not in ("blind_obs", "calibrated_metadata"):
            raise ValueError(f"Unsupported noise_estimation={noise_estimation!r}")
        if dist_map_mode not in ("normalized", "physical_um"):
            raise ValueError(f"Unsupported dist_map_mode={dist_map_mode!r}")
        self.items = items
        self.spec = spec
        self.crop_tyx = tuple(int(c) for c in crop_tyx)
        self.clips_per_epoch = int(clips_per_epoch)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.temporal_blend_i0 = float(temporal_blend_i0)
        self.balance_by_group = bool(balance_by_group)
        self.low_photon_reduction = None if low_photon_reduction is None else float(low_photon_reduction)
        if low_photon_reductions is not None and low_photon_reduction is not None:
            raise ValueError("Specify either low_photon_reduction or low_photon_reductions, not both")
        if low_photon_reductions is not None:
            factors = tuple(float(f) for f in low_photon_reductions)
            if not factors or any(f <= 0 for f in factors):
                raise ValueError("low_photon_reductions must be a non-empty sequence of positive factors")
            self.low_photon_reductions: tuple[float, ...] | None = factors
        else:
            self.low_photon_reductions = None
        self.noise_estimation = str(noise_estimation)
        self.black_border = int(black_border)
        self.dist_map_mode = str(dist_map_mode)
        self.dark_b0_mode = str(dark_b0_mode)
        if self.low_photon_reduction is not None and self.low_photon_reduction <= 0:
            raise ValueError("low_photon_reduction must be > 0 when provided")

        # Geometry sampling schedule (multi-ky support).  Defaults to the single
        # spec geometry, so legacy behaviour is unchanged.
        if ky_choices is not None:
            kyc = tuple(int(k) for k in ky_choices)
            if not kyc or any(k < 1 for k in kyc):
                raise ValueError("ky_choices must be a non-empty sequence of positive integers")
            self.ky_choices: tuple[int, ...] | None = kyc
        else:
            self.ky_choices = None
        patterns_map: dict[int, tuple[str, ...]] | None = None
        if pattern_by_ky is not None:
            patterns_map = {}
            for k, pats in pattern_by_ky.items():
                pp = tuple(str(p).lower() for p in pats)
                if not pp or any(p not in ("static", "psis") for p in pp):
                    raise ValueError(f"pattern_by_ky[{k}] must contain only 'static'/'psis', got {pp!r}")
                patterns_map[int(k)] = pp
        self.pattern_by_ky = patterns_map
        self._geom_choices: list[tuple[int, str]] = self._build_geom_choices()
        self._drawn_joint_counts: dict[tuple[int, str, float], int] = {}
        self._geom_sched_cache: tuple[int, list[tuple[int, str]]] | None = None
        self._groups = sorted({str(item.get("group_id", item["sample_id"])) for item in items})
        self._items_by_group = {
            group: [item for item in items if str(item.get("group_id", item["sample_id"])) == group]
            for group in self._groups
        }
        self.epoch = 0

    def _build_geom_choices(self) -> list[tuple[int, str]]:
        if self.ky_choices is None:
            return [(int(self.spec.ky), str(self.spec.pattern))]
        return [(int(ky), "") for ky in self.ky_choices]

    def _geom_schedule(self, epoch: int) -> list[tuple[int, str]]:
        """Per-epoch deterministic (ky, pattern) schedule, independent for ky and pattern.

        ``ky_choices`` (e.g. ``[4, 4, 4, 2, 8]``) is stratified-shuffled; then for
        each ky the pattern list ``pattern_by_ky[ky]`` (e.g. 3:1 psis:static for
        ky=4) is stratified-shuffled across ONLY that ky's clip slots.  Exact
        counts are preserved up to 1; geometry never binds to ``idx % k``.
        """
        cache = getattr(self, "_geom_sched_cache", None)
        if cache is not None and cache[0] == int(epoch):
            return cache[1]
        n = int(self.clips_per_epoch)
        if self.ky_choices is None:
            sched = [(int(self.spec.ky), str(self.spec.pattern)) for _ in range(n)]
            self._geom_sched_cache = (int(epoch), sched)
            return sched
        ky_seq = _stratified_schedule(n, list(self.ky_choices), seed=self.seed, epoch=epoch, stream_tag=0x6E0)
        sched: list[tuple[int, str]] = [(int(ky), "") for ky in ky_seq]
        by_ky: dict[int, list[int]] = {}
        for i, (ky, _) in enumerate(sched):
            by_ky.setdefault(ky, []).append(i)
        for ky, idxs in by_ky.items():
            if self.pattern_by_ky is not None and ky in self.pattern_by_ky:
                pats = list(self.pattern_by_ky[ky])
            else:
                pats = [str(self.spec.pattern)]
            pat_seq = _stratified_schedule(len(idxs), pats, seed=self.seed, epoch=epoch,
                                           stream_tag=0x7A7 ^ (int(ky) & 0xFFF))
            for i, pat in zip(idxs, pat_seq):
                sched[i] = (int(ky), str(pat))
        self._geom_sched_cache = (int(epoch), sched)
        return sched

    def _geom_for_idx(self, idx: int, epoch: int) -> tuple[int, str]:
        sched = self._geom_schedule(epoch)
        return sched[int(idx) % max(1, len(sched))]

    def _factor_for_idx(self, idx: int, epoch: int) -> float | None:
        if self.low_photon_reductions is not None:
            if len(self.low_photon_reductions) > 1:
                sched = _stratified_schedule(
                    self.clips_per_epoch, list(self.low_photon_reductions),
                    seed=self.seed, epoch=epoch, stream_tag=0xF0C,
                )
                return float(sched[int(idx)])
            return float(self.low_photon_reductions[0])
        return self.low_photon_reduction

    def _spec_for_geometry(self, ky: int, pattern: str) -> SamplingSpecV2:
        if ky == int(self.spec.ky) and pattern == str(self.spec.pattern):
            return self.spec
        # phase_order is a permutation of 0..ky-1: only carry it when ky matches.
        po = self.spec.phase_order if ky == int(self.spec.ky) else None
        py = int(self.spec.phase_y) % int(ky)
        return SamplingSpecV2(
            axes="TYX", pattern=pattern, ky=int(ky), kz=1,
            phase_y=py, phase_order=po, cycle_start=int(self.spec.cycle_start),
        )

    def get_sampling_manifest_summary(self, epochs: int | None = None) -> dict[str, Any]:
        """Return deterministic joint frequency table of ``(ky, pattern, photon_factor)``.

        Counts are derived from the per-epoch stratified schedules (independent
        streams, never ``idx % k``) for the requested number of epochs (default:
        the current epoch), plus any in-process observed draws.
        """
        e_end = int(self.epoch) + 1 if epochs is None else max(0, int(epochs))
        e_start = 0 if epochs is not None else int(self.epoch)
        joint: dict[tuple[int, str, float | None], int] = {}
        for e in range(e_start, e_end):
            for idx in range(self.clips_per_epoch):
                ky, pat = self._geom_for_idx(idx, e)
                fac = self._factor_for_idx(idx, e)
                key = (int(ky), str(pat), None if fac is None else float(fac))
                joint[key] = joint.get(key, 0) + 1
        rows = [
            {"ky": k[0], "pattern": k[1], "photon_factor": k[2], "count": int(v)}
            for k, v in sorted(joint.items(), key=lambda kv: (kv[0][0], kv[0][1], -1.0 if kv[0][2] is None else kv[0][2]))
        ]
        return {
            "epochs": [e_start, e_end],
            "n_clips": int(sum(joint.values())),
            "joint_counts": rows,
            "ky_choices": None if self.ky_choices is None else list(self.ky_choices),
            "pattern_by_ky": None if self.pattern_by_ky is None else {int(k): list(v) for k, v in self.pattern_by_ky.items()},
            "photon_factors": None if self.low_photon_reductions is None else list(self.low_photon_reductions),
            "dist_map_mode": self.dist_map_mode,
            "observed_joint_counts": [
                {"ky": k[0], "pattern": k[1], "photon_factor": k[2], "count": int(v)}
                for k, v in sorted(self._drawn_joint_counts.items())
            ],
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.clips_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 131)
        if self.balance_by_group and self._groups:
            group = self._groups[int(rng.integers(0, len(self._groups)))]
            group_items = self._items_by_group[group]
            rec = group_items[int(rng.integers(0, len(group_items)))]
        else:
            rec = self.items[int(rng.integers(0, len(self.items)))]
        sparse_mode = _is_sparse_record(rec)
        if sparse_mode:
            sp_y_full, sp_m_full, _ = _get_sparse_arrays(rec)
            t_tot, h_tot, w_tot = sp_m_full.shape
        else:
            t_tot, h_tot, w_tot = rec["noisy"].shape
        ct, cy, cx = self.crop_tyx
        ct_eff, cy_eff, cx_eff = min(ct, t_tot), min(cy, h_tot), min(cx, w_tot)

        t0 = int(rng.integers(0, t_tot - ct_eff + 1))
        border = int(rec.get("norm_stats", {}).get("black_border", 16))
        y_min = min(border, max(0, h_tot - cy_eff))
        x_min = min(border, max(0, w_tot - cx_eff))
        y_max = max(y_min, h_tot - border - cy_eff)
        x_max = max(x_min, w_tot - border - cx_eff)
        y0 = int(rng.integers(y_min, y_max + 1))
        x0 = int(rng.integers(x_min, x_max + 1))

        sl = (slice(t0, t0 + ct_eff), slice(y0, y0 + cy_eff), slice(x0, x0 + cx_eff))

        # R5/Q0: geometry (ky/pattern) and photon factor come from independent
        # per-epoch stratified schedules (never bound via `idx % k`).
        ky_idx, pattern_idx = self._geom_for_idx(idx, self.epoch)
        spec_used = self._spec_for_geometry(ky_idx, pattern_idx)
        factor = self._factor_for_idx(idx, self.epoch)
        deg_factor = None if factor is None or float(factor) == 1.0 else float(factor)
        noise_seed = self.seed + self.epoch * 1_000_003 + int(idx) * 131 + (
            0 if factor is None else int(round(float(factor) * 1000))
        )

        # Spatial flips are drawn now (same two rng.random() calls as legacy).
        flip_y, flip_x = _random_flip_flags(rng, self.augment)

        if sparse_mode:
            item = self._build_sparse_item(
                rec, sl, spec_used, factor, deg_factor, noise_seed,
                t0=t0, y0=y0, flip_y=flip_y, flip_x=flip_x,
            )
            jkey = (int(spec_used.ky), str(spec_used.pattern), None if factor is None else float(factor))
            self._drawn_joint_counts[jkey] = self._drawn_joint_counts.get(jkey, 0) + 1
            return item

        # 1) Generate the ONE canonical mask for global (t0, y0) BEFORE any
        #    degradation; it defines which pixels are observed.
        mask_pre = generate_mask(
            (ct_eff, cy_eff, cx_eff), spec_used, axis0_offset=int(t0), axis1_offset=int(y0),
        )
        # 2) Dense degraded clip + clean target extracted SECOND (physical ADU):
        #    unobserved pixels are sanitized to the dark pedestal before the
        #    RNG-consuming Poisson-Gaussian draw, so unobserved perturbation is
        #    exactly invariant and the observed stream is deterministic.
        raw_n, raw_c = _extract_degraded_raw_clip_sanitized(
            rec, sl, mask_pre, low_photon_reduction=deg_factor, noise_seed=noise_seed,
        )
        # 3) Synchronous spatial flips on clip, clean target and mask itself.
        mask = mask_pre
        if flip_y or flip_x:
            raw_n = _apply_flip_3d(raw_n, flip_y=flip_y, flip_x=flip_x)
            raw_c = _apply_flip_3d(raw_c, flip_y=flip_y, flip_x=flip_x)
            mask = _apply_flip_3d(mask, flip_y=flip_y, flip_x=flip_x)
        # 3) obs-only normalization, blind noise estimation and clean
        #    normalization all operate on the SAME flipped dense arrays and the
        #    SAME flipped mask; the item assembly reuses that exact mask.
        # 4) obs-only normalization, blind noise estimation, clean normalization
        #    all operate on the SAME flipped dense arrays and the SAME mask.
        prep = _prepare_tyx_clip_obs_only(
            rec, raw_n, raw_c, spec_used, t0=t0, black_border=self.black_border,
            noise_estimation=self.noise_estimation, low_photon_reduction=factor,
            mask=mask, dark_b0_mode=self.dark_b0_mode,
        )
        item = _build_tyx_item(
            prep["noisy_norm"].copy(),
            prep["clean_norm"].copy(),
            rec["pixel_um"],
            spec_used,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
            alpha_override=prep["alpha_override"],
            read_var_override=prep["read_var_override"],
            dark_offset_norm=prep["dark_offset_norm"],
            noise_fallback=prep["noise_fallback"],
            noise_source=prep["noise_source"],
            mask=mask,
            y0=y0,
            dist_map_mode=self.dist_map_mode,
        )
        jkey = (int(spec_used.ky), str(spec_used.pattern), None if factor is None else float(factor))
        self._drawn_joint_counts[jkey] = self._drawn_joint_counts.get(jkey, 0) + 1
        return item

    def _build_sparse_item(
        self,
        rec: dict[str, Any],
        sl: tuple[slice, slice, slice],
        spec_used: SamplingSpecV2,
        factor: float | None,
        deg_factor: float | None,
        noise_seed: int,
        *,
        t0: int,
        y0: int,
        flip_y: bool,
        flip_x: bool,
    ) -> dict[str, Any]:
        """Real sparse-input path: flip observed values and mask synchronously."""
        sp_y_full, sp_m_full, sp_c_full = _get_sparse_arrays(rec)
        sp_y = np.asarray(sp_y_full[sl], dtype=np.float32)
        sp_m = np.asarray(sp_m_full[sl], dtype=bool)
        sp_c = (
            np.asarray(sp_c_full[sl], dtype=np.float32)
            if sp_c_full is not None
            else sp_y.copy()
        )
        if flip_y or flip_x:
            sp_y = _apply_flip_3d(sp_y, flip_y=flip_y, flip_x=flip_x)
            sp_m = _apply_flip_3d(sp_m, flip_y=flip_y, flip_x=flip_x)
            sp_c = _apply_flip_3d(sp_c, flip_y=flip_y, flip_x=flip_x)
        sp_y = np.where(sp_m, sp_y, np.float32(0.0))
        params = dict(rec.get("noise_params", {}) or {})
        b0 = float(params.get("dark_pedestal_b0", rec.get("norm_stats", {}).get("dark_b0", 0.0)))
        raw_n = _degrade_sparse_observed(sp_y, sp_m, deg_factor, params, dark_b0=b0, seed=noise_seed)
        raw_c = np.where(sp_m, sp_c, np.float32(0.0)) if sp_c is not None else raw_n
        prep = _prepare_tyx_clip_obs_only(
            rec, raw_n, raw_c, spec_used, t0=t0, black_border=self.black_border,
            noise_estimation=self.noise_estimation, low_photon_reduction=factor,
            mask=sp_m, dark_b0_mode=self.dark_b0_mode,
        )
        return _build_tyx_item(
            prep["noisy_norm"].copy(),
            prep["clean_norm"].copy(),
            float(rec.get("pixel_um", 1.0)),
            spec_used,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
            alpha_override=prep["alpha_override"],
            read_var_override=prep["read_var_override"],
            dark_offset_norm=prep["dark_offset_norm"],
            noise_fallback=prep["noise_fallback"],
            noise_source=prep["noise_source"],
            mask=sp_m,
            y0=y0,
            dist_map_mode=self.dist_map_mode,
        )


class FuncWindowDataset(Dataset):
    """Deterministic temporal sliding-window TYX validation dataset."""

    axes: str = "TYX"

    def __init__(
        self,
        items: list[dict[str, Any]],
        spec: SamplingSpecV2,
        *,
        crop_tyx: tuple[int, int, int] = (64, 128, 128),
        t_stride: int = 64,
        temporal_blend_i0: float = 0.0,
        low_photon_reduction: float | None = None,
        low_photon_reductions: tuple[float, ...] | list[float] | None = None,
        noise_estimation: str = "blind_obs",
        black_border: int = 16,
        dist_map_mode: str = "normalized",
        dark_b0_mode: str = "border_p1",
    ) -> None:
        if spec.axes != "TYX":
            raise ValueError(f"FuncWindowDataset requires TYX SamplingSpecV2, got {spec.axes!r}")
        if dark_b0_mode not in ("border_p1", "border_p1_nonneg", "border_median_nonneg"):
            raise ValueError(
                f"Unsupported dark_b0_mode={dark_b0_mode!r}; expected 'border_p1', 'border_p1_nonneg', or 'border_median_nonneg'"
            )
        if noise_estimation not in ("blind_obs", "calibrated_metadata"):
            raise ValueError(f"Unsupported noise_estimation={noise_estimation!r}")
        if dist_map_mode not in ("normalized", "physical_um"):
            raise ValueError(f"Unsupported dist_map_mode={dist_map_mode!r}")
        self.items = items
        self.spec = spec
        self.crop_tyx = tuple(int(c) for c in crop_tyx)
        self.temporal_blend_i0 = float(temporal_blend_i0)
        self.low_photon_reduction = None if low_photon_reduction is None else float(low_photon_reduction)
        if low_photon_reductions is not None and low_photon_reduction is not None:
            raise ValueError("Specify either low_photon_reduction or low_photon_reductions, not both")
        if low_photon_reductions is not None:
            factors = tuple(float(f) for f in low_photon_reductions)
            if not factors or any(f <= 0 for f in factors):
                raise ValueError("low_photon_reductions must be a non-empty sequence of positive factors")
            self.low_photon_reductions: tuple[float, ...] | None = factors
        else:
            self.low_photon_reductions = None
        self.noise_estimation = str(noise_estimation)
        self.black_border = int(black_border)
        self.dist_map_mode = str(dist_map_mode)
        self.dark_b0_mode = str(dark_b0_mode)
        self.windows: list[tuple[Any, ...]] = []
        ct, cy, cx = self.crop_tyx
        if self.low_photon_reductions is not None:
            factor_list: list[float | None] = list(self.low_photon_reductions)
        else:
            factor_list = [self.low_photon_reduction]
        for vi, rec in enumerate(items):
            t_tot, h_tot, w_tot = rec["noisy"].shape
            ct_eff = min(ct, t_tot)
            cy_eff = min(cy, h_tot)
            cx_eff = min(cx, w_tot)
            y0 = (h_tot - cy_eff) // 2
            x0 = (w_tot - cx_eff) // 2
            for factor in factor_list:
                for t0 in range(0, max(1, t_tot - ct_eff + 1), max(1, int(t_stride))):
                    if self.low_photon_reductions is not None:
                        self.windows.append((vi, t0, y0, x0, float(factor)))  # type: ignore[arg-type]
                    else:
                        self.windows.append((vi, t0, y0, x0))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        win = self.windows[idx]
        if len(win) == 5:
            vi, t0, y0, x0, factor = win
        else:
            vi, t0, y0, x0 = win
            factor = self.low_photon_reduction
        rec = self.items[vi]
        t_tot, h_tot, w_tot = rec["noisy"].shape
        ct_eff = min(self.crop_tyx[0], t_tot)
        cy_eff = min(self.crop_tyx[1], h_tot)
        cx_eff = min(self.crop_tyx[2], w_tot)

        sl = (slice(t0, t0 + ct_eff), slice(y0, y0 + cy_eff), slice(x0, x0 + cx_eff))
        deg_factor = None if (self.low_photon_reductions is not None and factor is not None and float(factor) == 1.0) else factor
        mask_pre = generate_mask((ct_eff, cy_eff, cx_eff), self.spec, axis0_offset=int(t0), axis1_offset=int(y0))
        raw_n, raw_c = _extract_degraded_raw_clip_sanitized(
            rec, sl, mask_pre, low_photon_reduction=deg_factor,
            noise_seed=idx + 1_000_003,
        )
        # Fix D: pass crop y-origin so the window mask matches the full-movie slice.
        prep = _prepare_tyx_clip_obs_only(
            rec, raw_n, raw_c, self.spec, t0=t0, black_border=self.black_border,
            noise_estimation=self.noise_estimation, low_photon_reduction=factor,
            y0=y0, mask=mask_pre, dark_b0_mode=self.dark_b0_mode,
        )
        return _build_tyx_item(
            prep["noisy_norm"].copy(),
            prep["clean_norm"].copy(),
            rec["pixel_um"],
            self.spec,
            t0=t0,
            sample_id=rec["sample_id"],
            temporal_blend_i0=self.temporal_blend_i0,
            alpha_override=prep["alpha_override"],
            read_var_override=prep["read_var_override"],
            dark_offset_norm=prep["dark_offset_norm"],
            noise_fallback=prep["noise_fallback"],
            noise_source=prep["noise_source"],
            val_factor=(float(factor) if self.low_photon_reductions is not None and factor is not None else None),
            mask=prep["mask"],
            y0=y0,
            dist_map_mode=self.dist_map_mode,
        )
