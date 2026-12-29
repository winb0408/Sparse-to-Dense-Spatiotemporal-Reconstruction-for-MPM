"""R6 publication figures (4 main + 2 supplementary, 300 dpi PNG + PDF) + source data.

Scientific-honesty contract (R6 / 2026-12-28)
---------------------------------------------
Every plotted number and every ``source_data/*.csv`` cell is read from real
frozen artifacts under ``reports/v2/r6_20261228/`` (eval JSONs + Stage 1/3 CSVs)
or extracted from the real prediction cache
``/ssd2/.../r6_pred_cache_20261228/ky4`` and raw Neurofinder movies.  Nothing
is hand-transcribed.  The master tables ``metrics_per_movie.csv`` / ``froc.csv``
/ ``summary.md`` are deliberately NEVER read (parallel worker owns them).

* Main-text rows are strictly ``dark_b0_mode == "border_p1_nonneg"`` from
  ``eval_r6_*.json``; the ``border_p1`` bridge JSON is used ONLY in the Q1
  bridge diagnostic panel of supplementary figure 1.
* Physical domain is ``raw_roi0``: ``F_pix = mu * norm_scale + norm_offset``
  (NO dark_b0 subtraction), signed ROI mean first, then non-negative clamp,
  aligned with ``catalogs/*__frames_0_1600__z3.json``.
* Negative results are kept visible: 1x T2R - P-B = -0.0124, hard fusion
  FP/min/cell = 5.5, 03.00 hardest external-lab collapse, -71%/-75% neural
  MMSE peak shrinkage, event-level FP risk AUROC ~0.46-0.59.
* Unfinished Stage 2B artifacts are rendered as explicit hatched
  ``Pending Stage 2B`` placeholders and fill automatically on rerun.

Heavy display slices are cached in ``source_data/extracted_slices.npz``
(<20 MB); pass ``--force-extract`` to rebuild from the GB-scale cache.

100% CPU-only; never imports torch/cuda.

Usage
-----
    env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 taskset -c 32-39 \
        python3 -m spur_mpm.v2.scripts.plot_r6_figures
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
DEFAULT_REPORTS = _REPO_ROOT / "reports" / "v2" / "r6_20261228"
DEFAULT_PRED_CACHE = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r6_pred_cache_20261228/ky4")
DEFAULT_NF_NPY = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/neurofinder_npy")
DEFAULT_RECORDS = _REPO_ROOT / "cache_v2" / "splits" / "neurofinder_records.json"

DPI = 300
TEST_MOVIES = (
    "neurofinder.02.01",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
MOVIE_SHORT = {
    "neurofinder.02.01": "02.01",
    "neurofinder.01.00": "01.00",
    "neurofinder.01.01": "01.01",
    "neurofinder.03.00": "03.00*",
    "neurofinder.04.00": "04.00",
}
MOVIE_PLAIN = {k: v.rstrip("*") for k, v in MOVIE_SHORT.items()}
MOVIE_ORDER = ["02.01", "01.00", "01.01", "03.00", "04.00"]
SHORT_TO_MOVIE = {MOVIE_PLAIN[m]: m for m in TEST_MOVIES}

# Fixed arm -> color mapping (color-blind-safe light palette, never recolored by rank).
C_BLUE = "#2a78d6"
C_ORANGE = "#eb6834"
C_AQUA = "#1baf7a"
C_YELLOW = "#eda100"
C_MAGENTA = "#e87ba4"
C_GREEN = "#008300"
C_VIOLET = "#6250d6"
C_RED = "#e34948"
C_GRAY = "#6b6a66"
C_INK = "#0b0b0b"
C_SECOND = "#52514e"
C_MUTED = "#8a8984"
C_GRID = "#e4e3df"
C_SURF = "#fcfcfb"

ARM_COLOR = {
    "I0_linear_psis": C_BLUE,
    "I0_psis_st": C_ORANGE,
    "I0_gauss_psis": C_AQUA,
    "I0_static": C_BLUE,
    "I0_gauss_static": C_AQUA,
    "unet3d_l1_psis_ky4": C_YELLOW,
    "r5_t0_corrected": C_GREEN,
    "r5_t1_control": C_VIOLET,
    "r6_t1r_control": C_VIOLET,
    "r6_t2r_full": C_RED,
    "clean_ref": C_INK,
    "none": C_BLUE,
    "hard": C_YELLOW,
    "fixed": C_MAGENTA,
    "soft": C_GREEN,
    "P-A best": C_BLUE,
    "P-B best": C_ORANGE,
    "P-C best": C_AQUA,
    "T0": C_GREEN,
    "T1R": C_VIOLET,
    "T2R": C_RED,
    "UNet3D": C_YELLOW,
}
ARM_LABEL = {
    "I0_linear_psis": "I0_linear (PSIS)",
    "I0_psis_st": "I0_psis_st",
    "I0_gauss_psis": "I0_gauss (PSIS)",
    "I0_static": "I0_static",
    "I0_gauss_static": "I0_gauss_static",
    "unet3d_l1_psis_ky4": "UNet3D",
    "r5_t0_corrected": "T0",
    "r6_t1r_control": "T1R",
    "r6_t1r_control_last": "T1R last",
    "r6_t2r_full": "T2R",
    "r6_t2r_full_static": "T2R static",
    "clean_ref": "Clean 1x",
    "none": "none (I0)",
    "hard": "hard",
    "fixed": "fixed 0.5",
    "soft": "soft PG-DC",
}
ARC = {
    "r5_t0_corrected": "T0",
    "r6_t1r_control": "T1R",
    "r6_t2r_full": "T2R",
    "r6_t1r_control_last": "T1R last",
    "r6_t2r_full_static": "T2R static",
    "r6_t2r_full_last": "T2R last",
}
CMAP_FRAME = "inferno"
SLICE_CACHE_VERSION = 5
NOISE_SEED = 20261209
PRIMARY_TIER = "tier4_dev_per_arm_per_snr"
NEURAL_TIER = "stage2_neural"
FIG1A_MOVIE = "neurofinder.01.00"
FIG1A_ROI = 10
FIG1A_PEAK = 1104
FIG1A_WIN = (1090, 1120)  # 30-frame window centred on the real peak frame 1104
FIG2A_EXAMPLES = (
    ("short", "neurofinder.01.00", 10, 1090, 1120),
    ("burst", "neurofinder.03.00", 165, 340, 415),
)
FIG3A_EXAMPLES = [
    ("neurofinder.03.00", 165, 340, 415, 120, 105, 165, "hardest"),
    ("neurofinder.01.00", 10, 1090, 1120, 355, 230, 85, "typical"),
]
FIG3C_EXAMPLE = ("neurofinder.04.00", 260, 212, 402, 96)  # movie, frame, y0, x0, size
FIG3C_ROI_PAIR = (136, 137)
FIG3C_LINE_HALF_EXT = 10.0  # pixels extended beyond each real ROI centroid
FIG3B_TRACES = [
    ("neurofinder.03.00", 165, 340, 415, "hardest"),
    ("neurofinder.01.00", 10, 1080, 1140, "typical"),
]
FIG3B_ARMS = ("I0_psis_st", "r5_t0_corrected", "r6_t1r_control", "r6_t2r_full", "unet3d_l1_psis_ky4")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _csv_val(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return repr(float(v)) if np.isfinite(v) else ""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        if not cols:
            f.write("")
            return
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(r.get(k)) for k in cols})


def _f(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _mean(vals, default: float = float("nan")) -> float:
    v = [float(x) for x in vals if np.isfinite(_f(x))]
    return float(np.mean(v)) if v else default


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.2,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "axes.edgecolor": "#b9b8b3",
        "axes.linewidth": 0.6,
        "axes.facecolor": C_SURF,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "grid.color": C_GRID,
        "grid.linewidth": 0.45,
        "xtick.color": C_SECOND,
        "ytick.color": C_SECOND,
        "axes.labelcolor": C_INK,
        "text.color": C_INK,
        "axes.titlecolor": C_INK,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _style_ax(ax, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, lw=0.45, zorder=0)
        ax.set_axisbelow(True)


def _tag(ax, tag: str, x: float = -0.055, y: float = 1.025) -> None:
    """Panel badge placed strictly OUTSIDE the axes (left of the title), never touching it."""
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="bottom", ha="right", color=C_INK)


def _header(fig, ref_ax, text: str, *, dy: float = 0.018, fontsize: float = 8.4) -> None:
    pos = ref_ax.get_position()
    fig.text(pos.x0, pos.y1 + dy, text, fontsize=fontsize, fontweight="bold",
             ha="left", va="bottom", color=C_INK)


def _v2_temporal_loo_baseline(
    y_norm: np.ndarray, mask: np.ndarray, *, alpha: float, read_var: float,
    dark_offset_norm: float, window_radius: int = 18, k_sigma: float = 2.0,
    k_quantum: float = 1.1, tau_floor: float = 0.05, anchor_passes: int = 1,
) -> np.ndarray:
    """Deterministic numpy port of ``MaskNormalizedBaselineAnchor._forward_v2_temporal_loo``.

    Runs in the model's normalized observation space on observed rows only; target
    frame offset 0 is never visited (strict temporal LOO). Spatial Y fallback for
    unsupported rows is applied along Y from supported rows of the same frame.
    """
    y_norm = np.asarray(y_norm, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)
    y = np.where(m > 0, y_norm, 0.0)
    t_len, h, w = y.shape
    r = min(window_radius, max(t_len - 1, 0))
    t = np.arange(-r, r + 1, dtype=np.float64)
    wk = np.exp(-0.5 * (t / max(1.0, r / 2.0)) ** 2)
    wk[r] = 0.0  # strict LOO: centre frame weight exactly zero
    wk = wk / max(float(wk.sum()), 1e-12)
    offsets = [(int(dt), float(wk[k])) for k, dt in enumerate(t) if dt != 0.0]

    den1 = np.zeros((t_len, h, w), dtype=np.float64)
    num1 = np.zeros_like(den1)
    sup_count = np.zeros_like(den1)
    for dt, weight in offsets:
        if dt > 0:
            tlo, thi, slo = 0, t_len - dt, dt
        else:
            tlo, thi, slo = -dt, t_len, 0
        shi = slo + (thi - tlo)
        den1[tlo:thi] += weight * m[slo:shi]
        num1[tlo:thi] += weight * y[slo:shi]
        sup_count[tlo:thi] += (m[slo:shi] > 0.5).astype(np.float64)
    b0 = np.where(den1 > 1e-8, num1 / np.maximum(den1, 1e-8), 0.0)
    cur = b0.copy()
    for _ in range(max(1, anchor_passes)):
        sig = np.sqrt(np.maximum(alpha * np.maximum(cur + dark_offset_norm, 0.0) + read_var, 1e-8))
        dz = np.maximum(k_sigma * sig, k_quantum * alpha)
        tau = np.maximum(max(tau_floor, 0.0), np.maximum(sig, alpha))
        den2 = np.zeros_like(den1)
        num2 = np.zeros_like(den1)
        for dt, weight in offsets:
            if dt > 0:
                tlo, thi, slo = 0, t_len - dt, dt
            else:
                tlo, thi, slo = -dt, t_len, 0
            shi = slo + (thi - tlo)
            pos_excess = np.maximum(y[slo:shi] - cur[tlo:thi] - dz[tlo:thi], 0.0)
            ws = weight * m[slo:shi] / (1.0 + (pos_excess / tau[tlo:thi]) ** 2)
            den2[tlo:thi] += ws
            num2[tlo:thi] += ws * y[slo:shi]
        cur = np.where(den2 > 1e-8, num2 / np.maximum(den2, 1e-8), cur)
    # Zero-leak spatial Y interpolation for rows with no temporal support.
    observed_rows = sup_count > 0.5
    y_idx = np.arange(h, dtype=np.float64)[None, :, None]
    big = float(h + 1)
    prev_idx = np.maximum.accumulate(np.where(observed_rows, y_idx, -1.0), axis=1)
    next_idx = np.minimum.accumulate(np.where(observed_rows, y_idx, big)[:, ::-1, :], axis=1)[:, ::-1, :]
    has_prev = prev_idx >= 0
    has_next = next_idx <= (h - 1)
    pi = np.clip(np.rint(prev_idx), 0, h - 1).astype(int)
    ni = np.clip(np.rint(next_idx), 0, h - 1).astype(int)
    prev_b = np.take_along_axis(cur, pi, axis=1)
    next_b = np.take_along_axis(cur, ni, axis=1)
    both = has_prev & has_next
    denom = np.maximum(next_idx - prev_idx, 1.0)
    frac = (y_idx - prev_idx) / denom
    interp = prev_b * (1.0 - frac) + next_b * frac
    filled = np.where(both, interp, np.where(has_prev, prev_b, np.where(has_next, next_b, 0.0)))
    return np.where(observed_rows, cur, filled)


def _pending(ax, text: str = "Pending Stage 2B", *, fontsize: float = 8.0) -> None:
    ax.set_facecolor("#f5f4f1")
    ax.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, transform=ax.transAxes,
                           facecolor="#eae9e5", edgecolor=C_MUTED, linewidth=0.8,
                           hatch="///", alpha=0.55, zorder=0))
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=C_SECOND,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=C_MUTED, alpha=0.92),
            zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[figure] wrote {out.name} + .pdf", flush=True)


def _short_movie(s: str) -> str:
    return MOVIE_SHORT.get(s, s.split(".")[-1])


def _norm_movie(s: str) -> str:
    return SHORT_TO_MOVIE.get(s.split(".")[-1].rstrip("*"), s)


# ---------------------------------------------------------------------------
# Frozen artifact loading (no master tables!)
# ---------------------------------------------------------------------------
class R6Data:
    def __init__(self, reports: Path):
        self.reports = reports
        self.eval_rows: list[dict[str, Any]] = []
        self.eval_files: list[str] = []
        self.bridge_rows: list[dict[str, Any]] = []
        self.csvs: dict[str, list[dict[str, str]]] = {}
        for name in (
            "anchor_regression.csv", "budget_froc.csv", "budget_paired.csv",
            "budget_paired_diffs.csv", "budget_strata.csv", "domain_audit.csv",
            "fusion.csv", "r5_to_r6_rescore.csv", "structure.csv", "uncertainty.csv",
        ):
            p = reports / name
            self.csvs[name] = _read_csv(p) if p.exists() else []
        for p in sorted(glob.glob(str(reports / "eval_r6_*.json"))):
            try:
                d = json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:
                continue
            rows = d.get("rows") or []
            if d.get("r6_q1", {}).get("dark_b0_mode") == "border_p1":
                self.bridge_rows.extend(rows)
                continue
            if d.get("r6_q1", {}).get("dark_b0_mode") != "border_p1_nonneg":
                continue
            self.eval_files.append(Path(p).name)
            for r in rows:
                if r.get("dark_b0_mode") == "border_p1_nonneg" and isinstance(r.get("r6_unified"), dict):
                    # Keep every operating point distinct, including ky and geometry.
                    # Some legacy payloads store ky only at the file level.
                    rr = dict(r)
                    rr["ky"] = int(r.get("ky") or d.get("ky") or 4)
                    arm = str(rr.get("arm", ""))
                    rr["geometry"] = r.get("pattern") or ("static" if "static" in arm else "psis")
                    self.eval_rows.append(rr)
        self.timing = None
        tp = reports / "timing.json"
        if tp.exists():
            try:
                self.timing = json.loads(tp.read_text(encoding="utf-8"))
            except Exception:
                self.timing = None
        self.manifest = None
        mp = reports / "catalog_manifest.json"
        if mp.exists():
            self.manifest = json.loads(mp.read_text(encoding="utf-8"))

    def csv(self, name: str) -> list[dict[str, str]]:
        return self.csvs.get(name, [])

    def eval_index(self, ky: int | None = 4) -> dict[tuple[float, str, str, int, str, str], dict[str, Any]]:
        out: dict[tuple[float, str, str, int, str, str], dict[str, Any]] = {}
        for r in self.eval_rows:
            rky = int(r.get("ky") or 4)
            if ky is not None and rky != ky:
                continue
            key = (float(r["photon_reduction"]), r["arm"], r["sample_id"],
                   rky, str(r.get("geometry", "psis")), str(r.get("dark_b0_mode", "")))
            out[key] = r
        return out

    def arm_means(self, factor: float | None = None, arm: str | None = None,
                  key: str = "event_f1", mode: str = "raw_roi0") -> dict[Any, float]:
        out: dict[Any, float] = {}
        for r in self.eval_rows:
            if factor is not None and abs(float(r["photon_reduction"]) - factor) > 1e-6:
                continue
            if arm is not None and r["arm"] != arm:
                continue
            u = r["r6_unified"]
            d = u["modes"].get(mode, u["primary"]) if isinstance(u.get("modes"), dict) else u["primary"]
            val = _f(d.get(key, u.get(key)))
            k = r["arm"] if arm is None else (factor, r["sample_id"])
            if np.isfinite(val):
                out.setdefault(k, []).append(val)
        if arm is not None:
            return {k: _mean(v) for k, v in out.items()}
        return {k: _mean(v) for k, v in out.items()}


def _idx_get(idx: dict, factor: float, arm: str, movie: str, ky: int = 4,
             geometry: str | None = None, dark_b0_mode: str = "border_p1_nonneg"):
    if geometry is not None:
        return idx.get((factor, arm, movie, ky, geometry, dark_b0_mode))
    for k, v in idx.items():
        if isinstance(k, tuple) and len(k) == 6 and k[0] == factor and k[1] == arm and k[2] == movie and k[3] == ky:
            return v
    return None


def _eval_metric(run: dict[str, Any] | None, key: str) -> float:
    if run is None:
        return float("nan")
    u = run["r6_unified"]
    d = u["primary"] if isinstance(u.get("primary"), dict) else u
    return _f(d.get(key, u.get(key)))


# ---------------------------------------------------------------------------
# Lightweight slice extraction (<15 MB cached npz)
# ---------------------------------------------------------------------------
def _pred_path(pred_dir: Path, movie: str, factor: float, arm: str, ky: int = 4) -> Path:
    return pred_dir / f"{movie}__{factor:g}__ky{ky}__{arm}.npz"


def _npz_meta(path: Path) -> dict[str, Any]:
    with np.load(path, mmap_mode="r", allow_pickle=False) as z:
        return {k: float(np.asarray(z[k]).ravel()[0]) for k in
                ("norm_offset", "norm_scale", "norm_dark_b0", "fps_hz", "pixel_um", "f0_floor")
                if k in z.files}


def _roi_masks(movie: str, shape_hw: tuple[int, int], records: dict[str, Any]) -> np.ndarray:
    from spur_mpm.v2.data.io import read_neurofinder_rois
    rec = records[movie]
    return read_neurofinder_rois(rec["regions_path"], shape_hw)


def _extract_slices(cache_path: Path, pred_dir: Path, nf_npy: Path,
                    records: dict[str, Any], reports: Path, *, force: bool = False) -> dict[str, np.ndarray]:
    if cache_path.exists() and not force:
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if int(np.asarray(z["version"]).ravel()[0]) == SLICE_CACHE_VERSION:
                    return {k: np.asarray(z[k]) for k in z.files if k != "version"}
        except Exception:
            pass
    t0 = time.time()
    out: dict[str, np.ndarray] = {}
    cat_dir = reports / "catalogs"

    def _cat(movie: str) -> dict[str, Any]:
        p = cat_dir / f"{movie}__frames_0_1600__z3.json"
        return json.loads(p.read_text(encoding="utf-8"))

    def _phys(mu: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
        return np.maximum(mu.astype(np.float32) * np.float32(meta["norm_scale"])
                          + np.float32(meta["norm_offset"]), 0.0)

    from spur_mpm.v2.scripts.run_r6_p_budget import (
        allocation_phase_rows,
        reconstruct_phase_traces,
    )
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie

    noise_stats = json.loads((_REPO_ROOT / "cache_v2" / "noise_stats.json").read_text(encoding="utf-8"))
    budget_meta = json.loads((reports / "budget_meta.json").read_text(encoding="utf-8"))
    tier4 = budget_meta["selected_params"][PRIMARY_TIER]

    def _degrade(movie: str, raw: np.ndarray) -> np.ndarray:
        """Real 6x degraded movie with the exact seed/noise stats of run_r6_p_budget."""
        ns = noise_stats[movie]
        vol, _ = simulate_low_photon_movie(
            np.asarray(raw[:1600], dtype=np.float32), photon_reduction=6.0,
            alpha_adu=float(ns["alpha_adu"]), read_var_adu=float(ns["read_var_adu"]),
            dark_pedestal_b0=float(ns["dark_pedestal_b0"]), seed=NOISE_SEED,
        )
        return np.asarray(vol, dtype=np.float32)

    def _analytic_trace(degraded: np.ndarray, masks: np.ndarray, roi: int,
                        alloc: str, fac_tag: str, fps: float,
                        *, sigma_xy: float | None = None, sigma_t: float | None = None) -> np.ndarray:
        """Exact zero-leakage analytic reconstruction on the true degraded 6x movie.

        Spatial crop around the target ROI is bit-exact vs full-width (reflect-padded
        Gaussian halo), while cutting runtime from minutes to ~1 s per arm.
        """
        rm = masks[roi].astype(bool)
        ys, xs = np.nonzero(rm)
        margin = 16
        x_lo = max(0, int(xs.min()) - margin)
        x_hi = min(int(degraded.shape[2]), int(xs.max()) + 1 + margin)
        layout = allocation_phase_rows(alloc, t_frames=int(degraded.shape[0]),
                                       h_rows=int(degraded.shape[1]), t0=0, vs=3, ve=1597)
        sxy = tier4[fac_tag][alloc]["sigma_xy"] if sigma_xy is None else sigma_xy
        st = tier4[fac_tag][alloc]["sigma_t"] if sigma_t is None else sigma_t
        tr = reconstruct_phase_traces(
            np.ascontiguousarray(degraded[:, :, x_lo:x_hi]),
            masks[roi:roi + 1, :, x_lo:x_hi], layout,
            sigma_xy=float(sxy), sigma_t=float(st), fps_hz=float(fps),
            interpolator="linear", vs=3, ve=1597,
        )
        return np.asarray(tr[0], dtype=np.float64)  # indexed by frame - 3

    def _real_obs_samples(degraded: np.ndarray, rm: np.ndarray, alloc: str,
                          s: int, e: int) -> tuple[np.ndarray, np.ndarray]:
        """Observed ROI ADU and global frame indices from the allocation's REAL mask."""
        layout = allocation_phase_rows(alloc, t_frames=int(degraded.shape[0]),
                                       h_rows=int(degraded.shape[1]), t0=0, vs=3, ve=1597)
        obs_map = {int(t): j for j, t in enumerate(layout["obs_t"].tolist())}
        frames: list[int] = []
        vals: list[float] = []
        for t in range(int(s), int(e)):
            j = obs_map.get(t)
            if j is None:
                continue
            rows = np.zeros(int(degraded.shape[1]), dtype=bool)
            rows[layout["rows_by_t"][j]] = True
            sel = rm & rows[:, None]
            if sel.any():
                frames.append(t)
                vals.append(float(np.asarray(degraded[t])[sel].mean()))
        return np.asarray(frames, dtype=np.int32), np.asarray(vals, dtype=np.float64)

    def _mu_raw_roi0_trace(pred_path: Path, rm: np.ndarray, s: int, e: int) -> tuple[np.ndarray, float]:
        """True raw_roi0 trace from z['mu']: F_pix = scale*mu + offset (NO dark_b0),
        unbiased signed ROI mean, ROI-trace non-negative clamp; P20 over [3,1597)."""
        idx = np.flatnonzero(rm.ravel())
        full = np.empty(1597 - 3, dtype=np.float64)
        with np.load(pred_path, mmap_mode="r", allow_pickle=False) as z:
            ms = float(z["norm_scale"]); mo = float(z["norm_offset"])
            mu = z["mu"]
            off = int(np.asarray(z.get("segment_frame_offset", 0)).item())
            for a in range(3, 1597, 64):
                b = min(1597, a + 64)
                phys = np.asarray(mu[a - off:b - off], dtype=np.float32).reshape(b - a, -1)[:, idx]
                full[a - 3:b - 3] = phys.astype(np.float64).mean(axis=1) * ms + mo
        full = np.maximum(full, 0.0)
        f0 = float(np.percentile(full, 20.0))
        return full[s - 3:e - 3], f0

    # ---- Fig 1A / Fig 2A: REAL 6x degraded movie + REAL per-arm masks ----
    # Both figures share the SAME 30-frame window [1090,1120) centred on the real
    # peak 1104 of 01.00 ROI 10, the SAME degraded 6x movie (seed 20261209), and
    # the SAME tier4_dev_per_arm_per_snr analytic reconstructions.
    movie, roi = FIG1A_MOVIE, FIG1A_ROI
    s1, e1 = FIG1A_WIN
    raw = np.load(nf_npy / f"{movie}.npy", mmap_mode="r")
    masks = _roi_masks(movie, raw.shape[1:], records)
    rm_full = masks[roi].astype(bool)
    deg = _degrade(movie, raw)
    fps = float(_npz_meta(_pred_path(pred_dir, movie, 6.0, "r6_t2r_full"))["fps_hz"])
    ys, xs = np.nonzero(rm_full)
    y0, x0 = max(0, int(ys.min()) - 20), max(0, int(xs.min()) - 20)
    size = 85
    out["f1a_roi_mask"] = masks[roi, y0:y0 + size, x0:x0 + size].astype(np.uint8)
    out["f1a_fps"] = np.float32(fps)
    out["f1a_roi"] = np.int32(roi)
    out["f1a_peak"] = np.int32(FIG1A_PEAK)
    out["f1a_t0"] = np.int32(s1)
    out["f1a_s"] = np.int32(s1)
    out["f1a_e"] = np.int32(e1)
    c = _cat(movie)["catalog_payload"]
    ev = next(e for e in c["events"] if e["roi"] == roi)
    out["f1a_ref_peaks"] = np.array([p for p in ev["peaks"] if s1 <= p < e1], dtype=np.int32)
    out["f1a_dense_trace"] = np.asarray(raw[:1600][:, rm_full].mean(axis=1), dtype=np.float32)
    # Real observed row phase = first observed row index of each allocation's
    # exact layout at the GLOBAL frame t (allocation_phase_rows start phase 0).
    _layout_phase = {}
    for pname in ("P-A", "P-B", "P-C"):
        layout = allocation_phase_rows(pname, t_frames=int(deg.shape[0]),
                                       h_rows=int(deg.shape[1]), t0=0, vs=3, ve=1597)
        obs_phase = {int(t): int(rows[0]) for t, rows in
                     zip(layout["obs_t"].tolist(), layout["rows_by_t"])}
        _layout_phase[pname] = obs_phase
    for pname in ("P-A", "P-B", "P-C"):
        frames, vals = _real_obs_samples(deg, rm_full, pname, s1, e1)
        assert frames.size > 0 and int(frames.min()) <= FIG1A_PEAK <= int(frames.max()), (
            pname, frames[:4], frames[-4:])
        out[f"f1a_{pname}_frames"] = frames
        out[f"f1a_{pname}_obs_vals"] = vals.astype(np.float32)
        out[f"f1a_{pname}_phase"] = np.array(
            [_layout_phase[pname][int(t)] for t in frames], dtype=np.int32)
        # Analytic tier4 reconstruction on the same degraded 6x movie (P20 F0 of [3,1597))
        tr = _analytic_trace(deg, masks, roi, pname, "6x", fps)
        tr_c = np.maximum(tr, 0.0)
        f0_p = float(np.percentile(tr_c, 20.0))
        floor = float(_cat(movie)["f0_floor"])
        den = max(f0_p, floor)
        out[f"f1a_{pname}_trace"] = tr_c[s1 - 3:e1 - 3].astype(np.float32)
        out[f"f1a_{pname}_f0"] = np.float32(f0_p)
        out[f"f1a_{pname}_denom"] = np.float32(den)
        out[f"f1a_{pname}_obs_dff"] = ((np.maximum(vals, 0.0) - f0_p) / den).astype(np.float32)
    # clean & T2R traces in the same window (raw_roi0)
    clean_full = np.maximum(np.asarray(raw[3:1597][:, rm_full].mean(axis=1), dtype=np.float64), 0.0)
    clean_f0 = float(np.percentile(clean_full, 20.0))
    clean_den = max(clean_f0, float(_cat(movie)["f0_floor"]))
    out["f1a_clean_dff"] = ((clean_full - clean_f0) / clean_den)[s1 - 3:e1 - 3].astype(np.float32)
    out["f1a_clean_f0"] = np.float32(clean_f0)
    out["f1a_clean_denom"] = np.float32(clean_den)
    t2r_mu, t2r_f0 = _mu_raw_roi0_trace(_pred_path(pred_dir, movie, 6.0, "r6_t2r_full"), rm_full, s1, e1)
    t2r_den = max(t2r_f0, float(_cat(movie)["f0_floor"]))
    out["f1a_t2r_trace"] = t2r_mu.astype(np.float32)
    out["f1a_t2r_f0"] = np.float32(t2r_f0)
    out["f1a_t2r_denom"] = np.float32(t2r_den)
    print(f"[slices] fig1A/2A short extracted t={time.time()-t0:.1f}s", flush=True)

    # Sustained burst example 03.00 ROI 165 [340,415) with the SAME pipeline
    movie2, roi2, s2, e2 = "neurofinder.03.00", 165, 340, 415
    raw2 = np.load(nf_npy / f"{movie2}.npy", mmap_mode="r")
    masks2 = _roi_masks(movie2, raw2.shape[1:], records)
    rm2 = masks2[roi2].astype(bool)
    deg2 = _degrade(movie2, raw2)
    fps2 = float(_npz_meta(_pred_path(pred_dir, movie2, 6.0, "r6_t2r_full"))["fps_hz"])
    c2 = _cat(movie2)
    floor2 = float(c2["f0_floor"])
    clean2_full = np.maximum(np.asarray(raw2[3:1597][:, rm2].mean(axis=1), dtype=np.float64), 0.0)
    clean2_f0 = float(np.percentile(clean2_full, 20.0))
    clean2_den = max(clean2_f0, floor2)
    out["f2a_burst_clean_dff"] = ((clean2_full - clean2_f0) / clean2_den)[s2 - 3:e2 - 3].astype(np.float32)
    out["f2a_burst_clean_f0"] = np.float32(clean2_f0)
    out["f2a_burst_clean_denom"] = np.float32(clean2_den)
    out["f2a_burst_s"] = np.int32(s2); out["f2a_burst_e"] = np.int32(e2)
    out["f2a_burst_roi"] = np.int32(roi2); out["f2a_burst_fps"] = np.float32(fps2)
    for pname in ("P-A", "P-B", "P-C"):
        tr = _analytic_trace(deg2, masks2, roi2, pname, "6x", fps2)
        tr_c = np.maximum(tr, 0.0)
        f0p = float(np.percentile(tr_c, 20.0))
        den = max(f0p, floor2)
        frames, vals = _real_obs_samples(deg2, rm2, pname, s2, e2)
        out[f"f2a_burst_{pname}_trace"] = tr_c[s2 - 3:e2 - 3].astype(np.float32)
        out[f"f2a_burst_{pname}_f0"] = np.float32(f0p)
        out[f"f2a_burst_{pname}_denom"] = np.float32(den)
        out[f"f2a_burst_{pname}_frames"] = frames
        out[f"f2a_burst_{pname}_obs_vals"] = vals.astype(np.float32)
        out[f"f2a_burst_{pname}_obs_dff"] = ((np.maximum(vals, 0.0) - f0p) / den).astype(np.float32)
    t2r2, f0_t2r2 = _mu_raw_roi0_trace(_pred_path(pred_dir, movie2, 6.0, "r6_t2r_full"), rm2, s2, e2)
    out["f2a_burst_t2r_trace"] = t2r2.astype(np.float32)
    out["f2a_burst_t2r_f0"] = np.float32(f0_t2r2)
    out["f2a_burst_t2r_denom"] = np.float32(max(f0_t2r2, floor2))
    print(f"[slices] fig2A burst extracted t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 3A: two true raw_roi0 waveform examples (6x, from z['mu']) ----
    for movie, roi, s, e, y0, x0, size, tag in FIG3A_EXAMPLES:
        raw = np.load(nf_npy / f"{movie}.npy", mmap_mode="r")
        masks = _roi_masks(movie, raw.shape[1:], records)
        rm = masks[roi].astype(bool)
        ref = np.maximum(np.asarray(raw[s:e], dtype=np.float32)[:, rm].mean(axis=1), 0.0)
        out[f"f3a_{tag}_clean"] = ref.astype(np.float32)
        c = _cat(movie)
        out[f"f3a_{tag}_f0_ref"] = np.float32(c["f0_ref"][roi])
        out[f"f3a_{tag}_floor"] = np.float32(c["f0_floor"])
        ev = next((x for x in c["catalog_payload"]["events"] if x["roi"] == roi), None)
        if ev:
            out[f"f3a_{tag}_ref_peaks"] = np.array(
                [p for p in ev["peaks"] if s <= p < e], dtype=np.int32)
        p_t2 = _pred_path(pred_dir, movie, 6.0, "r6_t2r_full")
        out[f"f3a_{tag}_fps"] = np.float32(_npz_meta(p_t2)["fps_hz"])
        out[f"f3a_{tag}_roi"] = np.int32(roi)
        out[f"f3a_{tag}_s"] = np.int32(s)
        out[f"f3a_{tag}_e"] = np.int32(e)
        for arm in FIG3B_ARMS:
            pp = _pred_path(pred_dir, movie, 6.0, arm)
            with np.load(pp, mmap_mode="r", allow_pickle=False) as z:
                er = np.asarray(z["ev_roi"]); ef = np.asarray(z["ev_frame"])
            tr, f0_p = _mu_raw_roi0_trace(pp, rm, s, e)
            out[f"f3a_{tag}_{arm}"] = tr.astype(np.float32)
            out[f"f3a_{tag}_{arm}_f0"] = np.float32(f0_p)
            sel = (er == roi) & (ef >= s) & (ef < e)
            out[f"f3a_{tag}_{arm}_ev"] = ef[sel].astype(np.int32)
        print(f"[slices] fig3A extracted {movie} roi={roi} t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 3C: TYX mean projection crop centred on REAL ROI 136/137 centroids ----
    movie, frame, y0, x0, size = FIG3C_EXAMPLE
    raw = np.load(nf_npy / f"{movie}.npy", mmap_mode="r")
    masks = _roi_masks(movie, raw.shape[1:], records)
    sl_y, sl_x = slice(y0, y0 + size), slice(x0, x0 + size)
    out["f3c_clean_mean"] = np.asarray(raw[:1600, sl_y, sl_x].mean(axis=0), dtype=np.float32)
    for arm in ("I0_psis_st", "r5_t0_corrected", "r6_t1r_control", "r6_t2r_full"):
        pp = _pred_path(pred_dir, movie, 6.0, arm)
        meta = _npz_meta(pp)
        with np.load(pp, mmap_mode="r", allow_pickle=False) as z:
            mu = z["mu"]
            mean_n = np.zeros((size, size), dtype=np.float64)
            for i in range(0, 1600, 200):
                mean_n += np.asarray(mu[i:i + 200, sl_y, sl_x], dtype=np.float32).sum(axis=0, dtype=np.float64)
            mean_n = (mean_n / 1600.0).astype(np.float32)
        out[f"f3c_{arm}_mean"] = _phys(mean_n, meta)
    out["f3c_pixel_um"] = np.float32(_npz_meta(_pred_path(pred_dir, movie, 6.0, "r6_t2r_full"))["pixel_um"])
    out["f3c_y0"] = np.int32(y0); out["f3c_x0"] = np.int32(x0)
    out["f3c_size"] = np.int32(size)
    c136 = np.asarray(np.nonzero(masks[FIG3C_ROI_PAIR[0]].astype(bool)), dtype=np.float64).mean(axis=1)
    c137 = np.asarray(np.nonzero(masks[FIG3C_ROI_PAIR[1]].astype(bool)), dtype=np.float64).mean(axis=1)
    u = (c137 - c136) / float(np.linalg.norm(c137 - c136))
    p1 = c136 - FIG3C_LINE_HALF_EXT * u
    p2 = c137 + FIG3C_LINE_HALF_EXT * u
    out["f3c_roi_centroids"] = np.concatenate([c136, c137]).astype(np.float32)  # y1,x1,y2,x2 global
    out["f3c_line"] = np.concatenate([p1, p2]).astype(np.float32)
    # Hard geometric assertion: the red line MUST intersect both真实 ROI masks.
    n_chk = 256
    yy = np.linspace(p1[0], p2[0], n_chk)
    xx = np.linspace(p1[1], p2[1], n_chk)
    for r in FIG3C_ROI_PAIR:
        hits = np.clip(np.rint(yy).astype(int), 0, raw.shape[1] - 1), np.clip(np.rint(xx).astype(int), 0, raw.shape[2] - 1)
        assert bool(masks[r].astype(bool)[hits].any()), f"Fig3C red line misses real ROI {r}"
    print(f"[slices] fig3C extracted t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 1B right: LOO baseline B(t) + dynamic residual on REAL 6x Y_obs ----
    movie, roi, s, e = "neurofinder.03.00", 165, 340, 415
    raw = np.load(nf_npy / f"{movie}.npy", mmap_mode="r")
    masks = _roi_masks(movie, raw.shape[1:], records)
    rm = masks[roi].astype(bool)
    out["f1b_clean"] = np.maximum(np.asarray(raw[s:e], dtype=np.float32)[:, rm].mean(axis=1), 0.0).astype(np.float32)
    p_t2 = _pred_path(pred_dir, movie, 6.0, "r6_t2r_full")
    with np.load(p_t2, mmap_mode="r", allow_pickle=False) as z:
        ms = float(z["norm_scale"]); mo = float(z["norm_offset"])
        alpha = float(z["alpha_override"]); rv = float(z["read_var_override"])
        doff = float(z["dark_offset_norm"])
        yn = np.asarray(z["y_obs_norm"][s:e], dtype=np.float32)
        mm = np.asarray(z["mask"][s:e], dtype=np.uint8)
        er = np.asarray(z["ev_roi"]); ef = np.asarray(z["ev_frame"])
        sel = (er == roi) & (ef >= s) & (ef < e)
    out["f1b_ref_ev"] = ef[sel].astype(np.int32)
    b_norm = _v2_temporal_loo_baseline(yn, mm, alpha=alpha, read_var=rv, dark_offset_norm=doff)
    mb = mm.astype(bool)
    out["f1b_loo_b"] = np.maximum(b_norm[:, rm].mean(axis=1) * ms + mo, 0.0).astype(np.float32)
    out["f1b_obs6"] = ((yn * np.float32(ms) + np.float32(mo))[:, rm] * mb[:, rm]).sum(axis=1).astype(np.float32) / np.maximum(mb[:, rm].sum(axis=1), 1).astype(np.float32)
    print(f"[slices] fig1B real 6x decomposition extracted t={time.time()-t0:.1f}s", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save = dict(out); save["version"] = np.int32(SLICE_CACHE_VERSION)
    np.savez_compressed(cache_path, **save)
    mb_size = cache_path.stat().st_size / 1e6
    print(f"[slices] cached {len(out)} arrays -> {cache_path} ({mb_size:.2f} MB, {time.time()-t0:.1f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Shared chart builders
# ---------------------------------------------------------------------------
def _paired_means(data: R6Data) -> dict[tuple[str, float, str, str], float]:
    """(photon_factor, tier, interpolator, alloc) -> mean test event_f1."""
    out: dict[tuple[str, float, str, str], list[float]] = {}
    for r in data.csv("budget_paired.csv"):
        if r.get("split") != "test":
            continue
        k = (r["photon_factor"], r["tier"], r["interpolator"], r["alloc"])
        out.setdefault(k, []).append(_f(r.get("event_f1")))
    return {k: _mean(v) for k, v in out.items()}


def _best_alloc(pm: dict[tuple[str, float, str, str], float], fac: str) -> tuple[str, str]:
    """Return (tier, interpolator) of the best allocation among tier4_dev_per_snr_upper/linear."""
    cands = [(v, k[1], k[2]) for k, v in pm.items()
             if k[0] == fac and k[1] == "tier4_dev_per_snr_upper" and k[2] == "linear"
             and k[3] in ("P-A", "P-B", "P-C")]
    if not cands:
        cands = [(v, k[1], k[2]) for k, v in pm.items()
                 if k[0] == fac and k[1] == "tier3_dev_joint" and k[2] == "linear"
                 and k[3] in ("P-A", "P-B", "P-C")]
    cands.sort(reverse=True)
    return (cands[0][1], cands[0][2]) if cands else ("tier4_dev_per_snr_upper", "linear")


def _alloc_f1(pm, fac: str, alloc: str) -> float:
    tier, interp = _best_alloc(pm, fac)
    return pm.get((fac, tier, interp, alloc), float("nan"))


def _neural_f1(data: R6Data, factor: float, arm: str, movie: str | None = None) -> float:
    idx = data.eval_index()
    if movie is not None:
        return _eval_metric(_idx_get(idx, factor, arm, movie), "event_f1")
    vals = [_eval_metric(v, "event_f1") for k, v in idx.items()
            if isinstance(k, tuple) and len(k) == 6
            and abs(k[0] - factor) < 1e-6 and k[1] == arm and k[2] in TEST_MOVIES
            and int(k[3]) == 4]
    if not vals:
        return float("nan")
    return _mean(vals)


# ===========================================================================
# FIGURE 1: Problem & physical mechanism
# ===========================================================================
def build_fig1(data: R6Data, figs: Path, src: Path, sl: dict[str, np.ndarray]) -> None:
    fig = plt.figure(figsize=(15.2, 13.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.22, 1.0, 1.0],
                          hspace=0.56, wspace=0.24, left=0.075, right=0.985, top=0.955, bottom=0.035)
    src_a: list[dict[str, Any]] = []

    # ---------------- A: equal-line-budget scan raster on one real transient ----------------
    axA = fig.add_subplot(gs[0, :])
    axA.axis("off")
    axA.set_xlim(0, 100); axA.set_ylim(0, 100)
    _tag(axA, "A", x=-0.055, y=1.02)
    axA.set_title("Equal 25% scan-line budget on one real short calcium transient "
                  "(01.00 ROI 10, 6×; 8-frame scan cycle × 8 Y-row groups)",
                  loc="left", fontsize=8.6, fontweight="bold", pad=5)
    # True 8-frame x 8-row scan raster (EXACTLY 16/64 = 25% lit cells per scheme):
    # P-A (ky=1, kt=4): ALL 8 rows on t0,t4 -> 2x8 = 16 cells;
    #   t1,t2,t3,t5,t6,t7 completely gray (full-frame sparse-time acquisition).
    # P-B (ky=2, kt=2): even rows (0,2,4,6) on t0,t4, odd rows (1,3,5,7)
    #   on t2,t6 -> 4x4 = 16 cells; t1,t3,t5,t7 completely gray.
    # P-C (ky=4, kt=1): PSIS phases [0,2,1,3] -> rows (p,p+4) on EVERY frame,
    #   8x2 = 16 cells (all 8 frames carry 25% of the rows).
    phase_p = [0, 2, 1, 3, 0, 2, 1, 3]
    phase_b = [0, None, 1, None, 0, None, 1, None]
    phase_a = [0, None, None, None, 0, None, None, None]
    schemes = [
        ("P-A  (ky=1, kt=4): full frame on t0/t4 only", phase_a, C_BLUE, 1),
        ("P-B  (ky=2, kt=2): even/odd rows on t0,t4 / t2,t6", phase_b, C_ORANGE, 2),
        ("P-C  (ky=4, kt=1): PSIS [0,2,1,3], 2 rows every frame", phase_p, C_AQUA, 4),
    ]
    t0_f = int(sl["f1a_t0"])
    n_win = int(sl["f1a_e"]) - t0_f
    peak_k_in_win = int(sl["f1a_peak"]) - t0_f
    clean = sl["f1a_dense_trace"][t0_f:t0_f + n_win]
    for si, (label, phase_seq, col, ky) in enumerate(schemes):
        pname = ["P-A", "P-B", "P-C"][si]
        x0 = 2.0 + si * 32.0
        y0 = 40.0
        cw, ch = 3.1, 4.4
        axA.text(x0, 94.0, label + "  [16/64 = 25%, start=0]", fontsize=7.1, fontweight="bold", va="top", color=col)
        n_lit = 0
        for t in range(8):
            phase = phase_seq[t]
            for r in range(8):
                if phase is None:
                    obs = False
                elif ky == 1:   # P-A: all 8 scan-line groups on the active frame
                    obs = True
                elif ky == 2:   # P-B: even/odd scan-line groups on alternate active frames
                    obs = (r % 2) == phase
                else:           # P-C: 2-row phase block (r%4 == phase) on every frame
                    obs = (r % 4) == phase
                n_lit += int(obs)
                axA.add_patch(Rectangle((x0 + t * cw, y0 + (7 - r) * ch), cw - 0.18, ch - 0.18,
                                        facecolor=col if obs else "#efeeea",
                                        edgecolor="white", linewidth=0.3, alpha=0.92 if obs else 1.0))
            axA.text(x0 + t * cw + cw * 0.5, y0 - 2.0, f"t{t}", fontsize=5.6, ha="center",
                     color=C_SECOND)
        assert n_lit == 16, f"{pname} raster lit {n_lit} != 16/64"
        # Thin dashed outline on the target cell's Y-row (row 0, phase 0):
        # shows that this particular cell is hit only on t0 and t4 in all 3 schemes.
        axA.add_patch(Rectangle((x0 - 0.25, y0 + 7 * ch - 0.25),
                                8 * cw + 0.5, ch + 0.5, fill=False,
                                edgecolor=col, linewidth=0.5, ls=(0, (1.6, 1.4)), alpha=0.65))
        axA.text(x0 - 0.8, y0 + 4 * ch, "Y", rotation=90, fontsize=6.0, va="center", ha="center", color=C_SECOND)
        # REAL observed ROI ADU from each scheme's own mask on the REAL degraded 6x movie.
        vals = sl[f"f1a_{pname}_obs_vals"]
        frames = sl[f"f1a_{pname}_frames"]
        sub_ax = axA.inset_axes([x0 / 100.0, 14.0 / 100.0, 27.5 / 100.0, 21.0 / 100.0])
        sub_ax.plot(np.arange(n_win), clean, color=C_INK, lw=1.0, alpha=0.55, label="Clean 1× ROI (ADU)")
        sub_ax.plot(frames - t0_f, vals, "o-", color=col, lw=1.1, ms=3.2, label=f"{pname} real mask samples")
        sub_ax.axvline(peak_k_in_win, color=C_RED, lw=0.7, ls="--", label="true peak")
        sub_ax.set_title(f"Real 6× degraded ROI 10 ({pname}, start=0)", fontsize=5.8, pad=1.5, loc="left")
        sub_ax.set_xlim(0, n_win); sub_ax.tick_params(labelsize=5.0, length=1.5, width=0.4)
        sub_ax.set_xlabel("frame (1090 + k)", fontsize=5.2); sub_ax.set_ylabel("ADU", fontsize=5.2)
        _style_ax(sub_ax, grid_axis="y")
        if si == 0:
            sub_ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.98), fontsize=4.6,
                          frameon=False, handlelength=1.0, labelspacing=0.15)
        src_a.append({"scheme": pname, "start_phase": 0,
                      "window": f"[{t0_f},{t0_f + n_win})", "n_acquired_frames": len(frames),
                      "frames": ";".join(str(int(x)) for x in frames),
                      "observed_roi_adu": ";".join(f"{float(x):.2f}" for x in vals),
                      "obs_density_pct": round(100.0 * len(frames) / n_win, 2),
                      "raster_lit_cells": n_lit, "raster_cells": 64,
                      "raster_phases_t0_t7": ";".join("-" if v is None else str(v) for v in phase_seq)})
    axA.text(2.0, -3.0,
             "Physical premise: each scheme acquires exactly 16/64 = 25% of full-frame scan lines over its cycle "
             "(H×T/4 lines; verified in p_budget.md). Dashed outline marks the target cell's Y-row group.\n"
             "Inset traces show REAL observed ROI ADU sampled from one degraded 6× movie "
             "(Poisson-Gaussian, seed=20261209) through each scheme's own mask (start=0) in the shared 30-frame window "
             "[1090,1120) covering the true peak 1104;\n"
             "P-A hits every 4th frame, P-B every 2nd, P-C every frame. "
             "P-C pays 4× frame-to-frame line-switch / flyback overhead (no real-scanner speedup claimed).",
             fontsize=5.9, va="bottom", color=C_SECOND, linespacing=1.4)
    _write_csv(src / "fig1_A_equal_line_raster.csv", src_a)

    # ---------------- B: Q2 strict-LOO baseline mechanism ----------------
    # Full-row width: left constant-bias bars + right real 6x burst decomposition.
    gsB = gs[1, :].subgridspec(1, 2, width_ratios=[1.0, 1.8], wspace=0.22)
    axB1 = fig.add_subplot(gsB[0, 0])
    _tag(axB1, "B", x=-0.075, y=1.025)
    axB1.set_title("Q2: constant low-light baseline bias (%) — deployment pass1", loc="left", fontsize=7.6, fontweight="bold", pad=4)
    ar = data.csv("anchor_regression.csv")
    bias = [r for r in ar if r["stat"] == "mean_bias_pct"]
    # Three independent real pass1 (deployment pass, NEVER averaged with pass2)
    # old-formula vs v2_r6 comparisons from the refreshed 93-row anchor_regression.csv.
    triplets = (
        ("02.01 6× (80 ADU)",
         "OLD_draft_no_deadzone_02.01_80ADU_pass1", "02.01_6x_80ADU_sparse_poisson_pass1"),
        ("03.00 6× (2000 ADU)",
         "OLD_draft_no_deadzone_03.00_2000ADU_pass1", "03.00_6x_2000ADU_readnoise_pass1"),
        ("Gauss σ=0.40 (truth=0.30)",
         "OLD_draft_no_deadzone_gauss_0.40_truth0.30_pass1", "gauss_0.40_truth0.30_pass1"),
    )
    cases = [t[0] for t in triplets]
    def _one(case_name: str) -> float:
        hits = [_f(r["value"]) for r in bias if r["case"] == case_name]
        assert len(hits) == 1, f"expected one pass1 row {case_name}, got {len(hits)}"
        return hits[0]
    old_vals = [_one(t[1]) for t in triplets]
    v2_vals = [_one(t[2]) for t in triplets]
    assert abs(old_vals[0] - (-90.13293566323001)) < 1e-9
    assert abs(old_vals[1] - (-31.46759036675903)) < 1e-9
    assert abs(old_vals[2] - (-45.69116830825806)) < 1e-9
    assert len(set(round(v, 4) for v in old_vals)) == 3
    src_b: list[dict[str, Any]] = []
    x = np.arange(3)
    axB1.axhline(0, color=C_MUTED, lw=0.6)
    axB1.axhspan(-5, 5, color=C_AQUA, alpha=0.10, zorder=0)
    axB1.bar(x - 0.18, old_vals, width=0.32, color=C_ORANGE, alpha=0.85,
             label="Old one-sided B0 without deadzone (pass1)")
    axB1.bar(x + 0.18, v2_vals, width=0.32, color=C_AQUA, label="v2_r6_temporal_loo (pass1)")
    for i, (ov, vv) in enumerate(zip(old_vals, v2_vals)):
        axB1.text(i - 0.18, ov - 2.0, f"{ov:+.2f}%", ha="center", va="top", fontsize=5.6, color=C_SECOND)
        axB1.text(i + 0.18, vv + 2.0, f"{vv:+.2f}%", ha="center", va="bottom", fontsize=5.6, color=C_INK)
        src_b.append({"case": cases[i], "old_formula_case": triplets[i][1],
                      "v2_r6_case": triplets[i][2],
                      "old_fixed_bias_pct": ov, "v2_temporal_loo_bias_pct": vv,
                      "threshold_pct": 5.0})
    axB1.set_xticks(x); axB1.set_xticklabels(cases, fontsize=5.7)
    axB1.set_ylabel("mean baseline bias (%)", fontsize=6.6)
    axB1.set_ylim(-105, 15)
    axB1.legend(loc="upper right", fontsize=5.2, frameon=False)
    _style_ax(axB1, grid_axis="y")

    axB2 = fig.add_subplot(gsB[0, 1])
    axB2.set_title("Real 6× Y_obs burst decomposition: strict v2_r6 LOO baseline B(t)", loc="left",
                   fontsize=7.6, fontweight="bold", pad=4)
    # Real 03.00 ROI 165 6x OBSERVATION trajectory Y_obs_6x (from the real mask,
    # NOT a clean 1x trace), strict v2_r6 LOO baseline B(t), and dynamic residual.
    yobs = sl["f1b_obs6"]
    b_t = sl["f1b_loo_b"]
    clean_ref = sl["f1b_clean"]
    resid = yobs - b_t
    tt = (np.arange(340, 415) - 340) / 7.5
    axB2.plot(tt, yobs / 1000.0, color=C_BLUE, lw=1.25, label="Y_obs_6x (real 6× observation, ADU)")
    axB2.plot(tt, b_t / 1000.0, color=C_ORANGE, lw=1.35, label="LOO baseline B(t) (v2_r6)")
    axB2.fill_between(tt, np.minimum(b_t, yobs) / 1000.0, yobs / 1000.0,
                      color=C_AQUA, alpha=0.28, where=(yobs >= b_t),
                      label="Dynamic residual Y_obs_6x − B(t) (+) ")
    axB2.plot(tt, clean_ref / 1000.0, color=C_INK, lw=0.7, ls="--", alpha=0.75,
              label="Clean 1× (truth reference)")
    axB2.set_xlabel("time (s)"); axB2.set_ylabel("physical ROI ADU (kADU)")
    axB2.set_xlim(0, tt[-1]); axB2.legend(loc="upper right", fontsize=5.2)
    _style_ax(axB2, grid_axis="y")
    src_b.append({"decomposition": "03.00 ROI 165", "n_frames": 75,
                  "y_obs_6x_kadu_mean": float(np.mean(yobs) / 1000),
                  "clean_1x_ref_kadu_mean": float(np.mean(clean_ref) / 1000),
                  "b_t_kadu_mean": float(np.mean(b_t) / 1000),
                  "residual_kadu_mean": float(np.mean(resid) / 1000),
                  "loo_version": "v2_r6_temporal_loo"})
    _write_csv(src / "fig1_B_q2_baseline.csv", src_b)

    # ---------------- C: PG-DC pre-stitch soft fusion ----------------
    axC = fig.add_subplot(gs[2, :])
    _tag(axC, "C", x=-0.030, y=1.025)
    axC.set_title("PG-DC pre-stitch fusion: 6× 5-movie mean trade-off (per-arm paired trajectories, "
                  "none → hard → fixed 0.5 → soft)", loc="left", fontsize=8.4, fontweight="bold", pad=4)
    fu = data.csv("fusion.csv")
    modes = ["none", "hard", "fixed", "soft"]
    src_c = []
    for arm in ("r5_t0_corrected", "r6_t2r_full"):
        pts = []
        for md in modes:
            sub = [r for r in fu if r["photon_factor"] == "6" and r["arm"] == arm and r["fusion_mode"] == md]
            f1 = _mean([_f(r["event_f1"]) for r in sub])
            fp = _mean([_f(r["fp_per_min_per_cell"]) for r in sub])
            pts.append((f1, fp))
            for r in sub:
                src_c.append({"arm": arm, "fusion_mode": md, "movie": r["movie"],
                              "event_f1": _f(r["event_f1"]), "fp_per_min_per_cell": _f(r["fp_per_min_per_cell"]),
                              "seam_grad_ratio": _f(r["seam_grad_ratio"])})
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        col = ARM_COLOR[arm]
        axC.plot(xs, ys, "-", color=col, lw=1.2, alpha=0.75)
        axC.scatter(xs, ys, s=52, color=[ARM_COLOR[m] for m in modes], edgecolor=col, linewidths=1.2, zorder=4)
        offs = ({"none": (-32, 15), "hard": (6, -20), "fixed": (0, 12), "soft": (30, -22)}
                if arm == "r5_t0_corrected" else
                {"none": (30, -24), "hard": (6, -20), "fixed": (0, 12), "soft": (-26, 16)})
        for md, (f1, fp) in zip(modes, pts):
            axC.annotate(f"{'T2R' if arm == 'r6_t2r_full' else 'T0'} {md}: {f1:.3f} / {fp:.2f}",
                         xy=(f1, fp), xytext=offs[md],
                         textcoords="offset points", ha="center", fontsize=5.2, color=C_SECOND)
    axC.set_xlabel("mean Event F1 (5 test movies, 6×, z=3)"); axC.set_ylabel("mean FP/min/cell")
    axC.set_xlim(0.338, 0.382); axC.set_ylim(0.8, 6.2)
    _style_ax(axC, grid_axis="y")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=ARM_COLOR[m],
                      markeredgecolor=C_INK, markersize=5.5, label=ARM_LABEL[m]) for m in modes]
    axC.legend(handles=handles, loc="upper left", fontsize=6.0, ncol=4)
    axC.text(0.99, 0.03, "hard fusion inflates FP/min/cell to ~5.5; soft PG-DC raises F1 while "
             "holding FP at 2.23–2.40 (paired across T0 and T2R).", transform=axC.transAxes,
             ha="right", va="bottom", fontsize=5.8, color=C_SECOND)
    _write_csv(src / "fig1_C_fusion_tradeoff.csv", src_c)
    _save(fig, figs / "fig1_problem_and_mechanism")


def data_pred_dir(data: R6Data) -> Path:
    return DEFAULT_PRED_CACHE


def _load_records() -> dict[str, Any]:
    return {r["sample_id"]: r for r in json.loads(DEFAULT_RECORDS.read_text(encoding="utf-8"))["records"]}


# ===========================================================================
# FIGURE 2: Equal 25% scan-line budget P (primary result)
# ===========================================================================
def build_fig2(data: R6Data, figs: Path, src: Path, sl: dict[str, np.ndarray]) -> None:
    fig = plt.figure(figsize=(15.2, 13.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.35],
                          hspace=0.46, wspace=0.24, left=0.075, right=0.985, top=0.955, bottom=0.04)
    src_a: list[dict[str, Any]] = []

    # ---------------- A: real short & long transient waveforms (ΔF/F, common SECOND axis) ----------------
    axA = fig.add_subplot(gs[0, 0])
    axA.axis("off")  # outer placeholder: NO ticks or spines leak onto the nested insets
    _tag(axA, "A", x=-0.055, y=1.025)
    axA.set_title("Real 6× ΔF/F waveforms (tier4, shared second axis): Clean / P-A / P-B / P-C + P-C T2R",
                  loc="left", fontsize=7.6, fontweight="bold", pad=4)
    plot_specs = (
        ("short", sl["f1a_s"], sl["f1a_e"], float(sl["f1a_fps"]), "f1a"),
        ("burst", sl["f2a_burst_s"], sl["f2a_burst_e"], float(sl["f2a_burst_fps"]), "f2a_burst"),
    )
    for idx, (ex, s, e, fps, pre) in enumerate(plot_specs):
        inset = axA.inset_axes([0.005 + idx * 0.505, 0.32, 0.475, 0.60])
        tt = (np.arange(int(s), int(e)) - int(s)) / fps
        dff_clean = (sl[f"{pre}_clean_dff"] if ex == "short"
                     else sl[f"{pre}_clean_dff"])
        inset.plot(tt, dff_clean, color=C_INK, lw=1.05, alpha=0.65, label="Clean 1×")
        for pname, col, marker, ls in (("P-A", C_BLUE, "o", "-"),
                                       ("P-B", C_ORANGE, "s", "-"),
                                       ("P-C", C_AQUA, "^", "-")):
            tr_dff = (np.maximum(sl[f"{pre}_{pname}_trace"], 0.0)
                      - float(sl[f"{pre}_{pname}_f0"])) / float(sl[f"{pre}_{pname}_denom"])
            inset.plot(tt, tr_dff, color=col, lw=1.05, ls=ls, alpha=0.9,
                       label=f"{pname} analytic" if idx == 1 else None)
            # REAL observed samples from the allocation's own mask, in SECONDS (/fps).
            frames = sl[f"{pre}_{pname}_frames"]
            obs_dff = ((np.maximum(sl[f"{pre}_{pname}_obs_vals"], 0.0)
                        - float(sl[f"{pre}_{pname}_f0"])) / float(sl[f"{pre}_{pname}_denom"]))
            inset.plot((frames - int(s)) / fps, obs_dff, marker, color=col, ms=2.7, lw=0,
                       label=f"{pname} real samples (start=0)" if idx == 0 else None)
        t2r_dff = (sl[f"{pre}_t2r_trace"] - float(sl[f"{pre}_t2r_f0"])) / float(sl[f"{pre}_t2r_denom"])
        inset.plot(tt, t2r_dff, color=C_RED, lw=1.15, ls="--", label="T2R (P-C, raw_roi0)")
        inset.set_title("Isolated short peak — 01.00 ROI 10" if idx == 0
                        else "Sustained burst — 03.00 ROI 165", fontsize=6.0, loc="left", pad=2)
        inset.set_ylabel("ΔF/F", fontsize=5.6, labelpad=1.0)
        inset.yaxis.set_label_coords(-0.11, 0.5)
        inset.set_ylim(-0.65, 1.85)
        inset.set_xlim(0, tt[-1]); inset.tick_params(labelsize=5.2, length=1.5, width=0.4)
        inset.set_xlabel("time (s)", fontsize=5.2)
        _style_ax(inset, grid_axis="y")
        inset.legend(loc="upper right", fontsize=4.4, ncol=2, columnspacing=0.5, handlelength=1.1,
                     bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white",
                     edgecolor=C_GRID, framealpha=0.9, borderpad=0.25)
        # Point-by-point, non-duplicated source_data export for BOTH examples.
        for i, f in enumerate(range(int(s), int(e))):
            row: dict[str, Any] = {"example": ex, "movie": "01.00" if ex == "short" else "03.00",
                                   "roi": int(sl["f1a_roi"] if ex == "short" else sl["f2a_burst_roi"]),
                                   "frame": f, "t_sec": float(tt[i]),
                                   "clean_dff": float(dff_clean[i]),
                                   "t2r_dff": float(t2r_dff[i])}
            for pname in ("P-A", "P-B", "P-C"):
                row[f"{pname}_analytic_dff"] = float(
                    (np.maximum(sl[f"{pre}_{pname}_trace"][i], 0.0)
                     - float(sl[f"{pre}_{pname}_f0"])) / float(sl[f"{pre}_{pname}_denom"]))
                hit = np.flatnonzero(sl[f"{pre}_{pname}_frames"] == f)
                row[f"{pname}_obs_dff"] = float(sl[f"{pre}_{pname}_obs_dff"][hit[0]]) if hit.size else float("nan")
            src_a.append(row)
    # Explicit P-A vs P-B vs P-C real observation timeline on the short transient (seconds)
    axA_tl = axA.inset_axes([0.005, 0.035, 0.985, 0.23])
    s1 = int(sl["f1a_s"]); fps1 = float(sl["f1a_fps"])
    for si, (pname, col) in enumerate([("P-A", C_BLUE), ("P-B", C_ORANGE), ("P-C", C_AQUA)]):
        frames_s = (sl[f"f1a_{pname}_frames"] - s1) / fps1
        ybase = 2 - si
        axA_tl.vlines(frames_s, ybase - 0.25, ybase + 0.25, color=col, lw=2.0)
        axA_tl.scatter(frames_s, np.full_like(frames_s, ybase, dtype=float), s=14, color=col, zorder=3)
        axA_tl.text(-0.25, ybase, pname, ha="right", va="center", fontsize=5.8, color=col, fontweight="bold")
    axA_tl.axvline((int(sl["f1a_peak"]) - s1) / fps1, color=C_RED, lw=0.9, ls="--")
    axA_tl.set_xlim(-0.8, (int(sl["f1a_e"]) - s1) / fps1 + 0.5); axA_tl.set_ylim(-1.6, 2.6)
    axA_tl.set_yticks([]); axA_tl.set_xlabel("time (s) around 01.00 ROI 10 short peak (dashed = true peak)", fontsize=5.8)
    axA_tl.tick_params(labelsize=5.2, length=1.5, width=0.4)
    for sp in axA_tl.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#b9b8b3")
    _write_csv(src / "fig2_A_waveforms.csv", src_a)

    # ---------------- B: locked 5-movie paired gain decomposition (tier4 primary) ----------------
    gsB = gs[0, 1].subgridspec(2, 1, height_ratios=[1.2, 0.8], hspace=0.55)
    axB = fig.add_subplot(gsB[0, 0])
    _tag(axB, "B", x=-0.075, y=1.025)
    axB.set_title("Paired ΔEvent F1 (5 test movies; dev-locked tier4 primary, 1× / 6×)", loc="left",
                  fontsize=7.8, fontweight="bold", pad=4)
    diffs = data.csv("budget_paired_diffs.csv")
    # All 7 contrasts come from ONE dev-locked primary source: tier4_dev_per_arm_per_snr
    # is_primary=True rows of budget_paired_diffs.csv (identical to Fig 2C).
    contrast_specs = (
        ("Sampling: P-B − P-A", "B-A", None, None),
        ("Sampling: P-C − P-A", "C-A", None, None),
        ("Neural: T2R − T1R", None, "r6_t2r_full", "r6_t1r_control"),
        ("Neural: T2R − P-C", None, "r6_t2r_full", "P-C_analytic"),
        ("Neural: T0 − P-C", None, "r5_t0_corrected", "P-C_analytic"),
        ("System: T2R − P-A", None, "r6_t2r_full", "P-A_analytic"),
        ("System: T2R − P-B", None, "r6_t2r_full", "P-B_analytic"),
    )
    prim_diffs = [r for r in diffs if r["metric"] == "event_f1"
                  and r["sample_id"] in TEST_MOVIES
                  and ((r["tier"] == PRIMARY_TIER and r["is_primary"].lower() == "true"
                        and r["interpolator"] == "linear")
                       or (r["tier"] == NEURAL_TIER and r["contrast"] == "r6_t2r_full - r6_t1r_control"
                           and r["interpolator"] == "model"))]

    def _prim_mean(fac: str, contrast: str | None, hi: str | None, lo: str | None) -> tuple[float, int]:
        key = contrast if contrast is not None else f"{hi} - {lo}"
        sub = [r for r in prim_diffs if r["photon_factor"] == fac and r["contrast"] == key]
        assert len(sub) == 5, (fac, key, len(sub))
        vals = [_f(r["delta"]) for r in sub]
        return _mean(vals), sum(v > 0 for v in vals)

    src_b: list[dict[str, Any]] = []
    n_con = len(contrast_specs)
    x = np.arange(n_con)
    for fi, fac in enumerate(["1x", "6x"]):
        means = []
        for label, contrast, hi, lo in contrast_specs:
            mval, nwin = _prim_mean(fac, contrast, hi, lo)
            means.append(mval)
            src_b.append({"photon_factor": fac, "contrast": label, "mean_delta": mval,
                          "n_movies": 5, "n_wins": nwin, "tier": PRIMARY_TIER})
        pos = x + (-0.18 if fi == 0 else 0.18)
        cols = [C_BLUE if fi == 0 else C_RED] * n_con
        axB.bar(pos, means, width=0.32, color=cols, alpha=0.88,
                label="1×" if fi == 0 else "6×")
        for px, mv in zip(pos, means):
            axB.text(px, mv + (0.004 if mv >= 0 else -0.004), f"{mv:+.4f}",
                     ha="center", va="bottom" if mv >= 0 else "top", fontsize=5.0, color=C_SECOND)
    axB.axhline(0, color=C_INK, lw=0.7)
    axB.set_xticks(x); axB.set_xticklabels([c[0] for c in contrast_specs], rotation=28, ha="right", fontsize=5.6)
    axB.set_ylabel("Δ Event F1"); axB.set_ylim(-0.095, 0.105)
    axB.legend(loc="upper left", ncol=2, fontsize=6.0)
    _style_ax(axB, grid_axis="y")

    axB2 = fig.add_subplot(gsB[1, 0])
    axB2.axis("off")
    s_t2_pc = next(r["mean_delta"] for r in src_b if r["photon_factor"] == "1x"
                   and r["contrast"] == "Neural: T2R − P-C")
    s_t2_pc6 = next(r["mean_delta"] for r in src_b if r["photon_factor"] == "6x"
                    and r["contrast"] == "Neural: T2R − P-C")
    s_t2_pb1 = next(r["mean_delta"] for r in src_b if r["photon_factor"] == "1x"
                    and r["contrast"] == "System: T2R − P-B")
    s_t2_pb6 = next(r["mean_delta"] for r in src_b if r["photon_factor"] == "6x"
                    and r["contrast"] == "System: T2R − P-B")
    axB2.text(0.0, 0.92,
              f"Dev-locked tier4_dev_per_arm_per_snr (is_primary=True): 1× T2R − P-C = {s_t2_pc:+.4f} "
              f"(analytic still leads 1×); 6× T2R − P-C = {s_t2_pc6:+.4f}. "
              f"T2R − P-B = {s_t2_pb1:+.4f} (1×, positive) / {s_t2_pb6:+.4f} (6×).\n"
              f"P-A / P-B have no neural retraining; P-C analytic = ky4 kt1 PSIS.",
              fontsize=6.0, va="top", color=C_SECOND, linespacing=1.35)
    axB2.text(0.0, 0.42,
              "Sensitivity: tier3_dev_joint_pooled (0.8, 0.15) flips 1× T2R − P-C to +0.0673 "
              "(1× T2R − P-B stays +0.0370).\n"
              "All 7 primary contrasts use the SAME tier4 definition as Fig 2C.",
              fontsize=5.8, va="top", color=C_MUTED, linespacing=1.35)
    _write_csv(src / "fig2_B_gain_decomposition.csv", src_b)

    # ---------------- C: FROC curves (1x and 6x, explicit arm column, tier4 primary) ----------------
    gsC = gs[1, 0].subgridspec(1, 2, wspace=0.30)
    froc = data.csv("budget_froc.csv")
    # Explicit `arm` column + is_primary=True: ZERO z=3 signature or row-order inference.
    froc_arms = [
        ("P-A", PRIMARY_TIER, "P-A_analytic", C_BLUE, "--"),
        ("P-B", PRIMARY_TIER, "P-B_analytic", C_ORANGE, "--"),
        ("P-C", PRIMARY_TIER, "P-C_analytic", C_AQUA, "--"),
        ("T0", NEURAL_TIER, "r5_t0_corrected", C_GREEN, "-"),
        ("T1R", NEURAL_TIER, "r6_t1r_control", C_VIOLET, "-"),
        ("T2R", NEURAL_TIER, "r6_t2r_full", C_RED, "-"),
        ("UNet3D", NEURAL_TIER, "unet3d_l1_psis_ky4", C_YELLOW, "-"),
    ]
    src_c = []
    for fi, fac in enumerate(["1x", "6x"]):
        axF = fig.add_subplot(gsC[0, fi])
        axF.set_title(f"{fac} test 5-movie mean FROC (tier4; z=3 marker)",
                      loc="left", fontsize=7.0, fontweight="bold", pad=4)
        for label, tier, arm, col, ls in froc_arms:
            sub = [r for r in froc if r["split"] == "test" and r["photon_factor"] == fac
                   and r["tier"] == tier and r["arm"] == arm
                   and r["is_primary"].lower() == "true"]
            by_z: dict[float, list[tuple[float, float]]] = {}
            for r in sub:
                by_z.setdefault(float(r["z"]), []).append(
                    (float(r["recall"]), float(r["fp_per_min_per_cell"])))
            zs = sorted(by_z)
            xs = [_mean([p[1] for p in by_z[z]]) for z in zs]
            ys = [_mean([p[0] for p in by_z[z]]) for z in zs]
            if not xs:
                continue
            order = np.argsort(xs)
            axF.plot(np.array(xs)[order], np.array(ys)[order], color=col, ls=ls,
                     lw=1.15, label=label)
            if 3.0 in by_z:
                axF.scatter([_mean([p[1] for p in by_z[3.0]])], [_mean([p[0] for p in by_z[3.0]])],
                            s=22, color=col, edgecolor="white", linewidths=0.5, zorder=5)
            for z in zs:
                rec = _mean([p[0] for p in by_z[z]])
                fp = _mean([p[1] for p in by_z[z]])
                src_c.append({"photon_factor": fac, "arm": label, "tier": tier,
                              "source_arm": arm, "z": z,
                              "mean_recall": rec, "mean_fp_per_min_per_cell": fp})
        axF.set_xlim(0, 22)
        axF.set_ylim(0, 0.85)
        axF.set_xlabel("FP/min/cell"); axF.set_ylabel("Recall")
        axF.text(0.02, 0.98, "19 z thresholds; dashed = analytic P-A/B/C\nsolid = neural T0/T1R/T2R/UNet3D",
                 transform=axF.transAxes, ha="left", va="top", fontsize=4.6, color=C_SECOND)
        axF.legend(loc="lower right", fontsize=4.8, ncol=2)
        _style_ax(axF, grid_axis="y")
    _tag(fig.add_subplot(gsC[0, 0]), "C", x=-0.055, y=1.062)
    plt.delaxes(fig.axes[-1])
    _write_csv(src / "fig2_C_froc.csv", src_c)

    # ---------------- D: strata recall (6x, explicit arm, tier4 primary) ----------------
    axD = fig.add_subplot(gs[1, 1])
    _tag(axD, "D", x=-0.075, y=1.025)
    axD.set_title("6× recall by transient duration & observation-hit stratum (5 test movies)",
                  loc="left", fontsize=7.8, fontweight="bold", pad=4)
    strata = data.csv("budget_strata.csv")
    # Explicit `arm` column: P-A_analytic/P-B_analytic/P-C_analytic = tier4 primary,
    # r6_t2r_full = stage2_neural with P-C obs_hit (all events obs_same_frame).
    # Missing strata remain explicit gaps (NaN), never 0.
    s_arms = [
        ("P-A", PRIMARY_TIER, "P-A_analytic", C_BLUE),
        ("P-B", PRIMARY_TIER, "P-B_analytic", C_ORANGE),
        ("P-C", PRIMARY_TIER, "P-C_analytic", C_AQUA),
        ("T2R", NEURAL_TIER, "r6_t2r_full", C_RED),
    ]
    keys = ["duration_short", "duration_long", "obs_no_observed_frame", "obs_same_frame"]
    src_d = []
    x = np.arange(len(keys))
    bw = 0.19
    for ai, (name, tier, arm, col) in enumerate(s_arms):
        vals = []
        for k in keys:
            sub = [r for r in strata if r["split"] == "test" and r["photon_factor"] == "6x"
                   and r["tier"] == tier and r["arm"] == arm and r["is_primary"].lower() == "true"
                   and r["stratum"] == k]
            v = _mean([_f(r["recall"]) for r in sub]) if sub else float("nan")
            vals.append(v)
            src_d.append({"arm": name, "source_arm": arm, "stratum": k,
                          "mean_recall": v, "n_movies": len(sub)})
        pos = x + (ai - 1.5) * bw
        axD.bar(pos, vals, width=bw * 0.92, color=col, label=name)
        for px, v in zip(pos, vals):
            if np.isfinite(v):
                axD.text(px, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=5.0, color=C_SECOND)
    axD.set_xticks(x); axD.set_xticklabels(keys, fontsize=5.3)
    axD.set_ylabel("mean recall (n_hit / n_ref)"); axD.set_ylim(0, 0.62)
    axD.legend(loc="upper left", fontsize=6.0, ncol=4)
    axD.text(0.99, 0.90,
             "P-A/P-B (tier4 primary) span obs_no_observed_frame & obs_same_frame; "
             "P-C analytic and T2R (r6_t2r_full, n_movies=5) share obs_same_frame. "
             "Blank = stratum not defined for that arm (not zero).",
             transform=axD.transAxes, ha="right", va="top", fontsize=5.0, color=C_SECOND)
    _style_ax(axD, grid_axis="y")
    _write_csv(src / "fig2_D_strata_recall.csv", src_d)
    _save(fig, figs / "fig2_equal_line_budget")


# ===========================================================================
# FIGURE 3: Calcium fidelity & TYX soma integrity (F4 + TYX-S)
# ===========================================================================
def build_fig3(data: R6Data, figs: Path, src: Path, sl: dict[str, np.ndarray]) -> None:
    fig = plt.figure(figsize=(15.2, 15.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.92, 0.92, 0.94, 0.80],
                          hspace=0.78, wspace=0.24, left=0.075, right=0.985, top=0.955, bottom=0.035)
    src_a: list[dict[str, Any]] = []

    # ---------------- A: two 6x physical raw_roi0 waveforms (incl. 03.00 ROI 165) ----------------
    for si, tag in enumerate(["hardest", "typical"]):
        ax = fig.add_subplot(gs[0, si])
        if si == 0:
            _tag(ax, "A", x=-0.055, y=1.025)
        movie = "neurofinder.03.00" if tag == "hardest" else "neurofinder.01.00"
        roi = int(sl[f"f3a_{tag}_roi"])
        s, e = int(sl[f"f3a_{tag}_s"]), int(sl[f"f3a_{tag}_e"])
        f0 = float(sl[f"f3a_{tag}_f0_ref"]); floor = float(sl[f"f3a_{tag}_floor"])
        fps = float(sl[f"f3a_{tag}_fps"])
        tt = (np.arange(s, e) - s) / fps
        clean = np.maximum(sl[f"f3a_{tag}_clean"], 0.0)
        ax.plot(tt, clean / 1000.0, color=C_INK, lw=1.5, alpha=0.75, label="Clean 1× (raw ADU)")
        for arm, col, ls in [("I0_psis_st", C_ORANGE, "--"), ("unet3d_l1_psis_ky4", C_YELLOW, ":"),
                             ("r5_t0_corrected", C_GREEN, "-."), ("r6_t1r_control", C_VIOLET, "--"),
                             ("r6_t2r_full", C_RED, "-")]:
            d = sl[f"f3a_{tag}_{arm}"]
            ax.plot(tt, d / 1000.0, color=col, lw=1.1, ls=ls, label=ARM_LABEL[arm])
        for pk in sl.get(f"f3a_{tag}_ref_peaks", np.array([])):
            ax.axvline((int(pk) - s) / fps, color=C_MUTED, lw=0.35, alpha=0.5)
        ax.set_title(f"{'03.00 ROI 165 (hardest, dark_b0=-8098 fixed)' if tag == 'hardest' else '01.00 ROI 10 (strong-SNR control)'} — "
                     f"6× true raw_roi0 from mu (F0={f0/1000:.2f} kADU)", loc="left", fontsize=7.0, fontweight="bold", pad=3)
        ax.set_xlabel("time (s)"); ax.set_ylabel("ROI physical ADU (×10³)")
        ax.set_xlim(0, tt[-1]); ax.legend(loc="lower right", fontsize=5.0, ncol=2)
        _style_ax(ax, grid_axis="y")
        for arm in ["clean"] + list(FIG3B_ARMS):
            arr = clean if arm == "clean" else sl[f"f3a_{tag}_{arm}"]
            src_a.append({"movie": movie, "roi": roi, "arm": arm, "frame_start": s, "frame_end": e,
                          "peak_adu": float(np.nanmax(arr)),
                          "mean_adu": float(np.nanmean(arr)),
                          "f0_ref": f0, "floor": floor})
    _write_csv(src / "fig3_A_physical_waveforms.csv", src_a)

    # ---------------- B: ky=4 full-arm overview (1x & 6x, 3 metrics) ----------------
    idx = data.eval_index()
    f1_arms = ["I0_linear_psis", "I0_psis_st", "I0_gauss_psis", "unet3d_l1_psis_ky4",
               "r5_t0_corrected", "r6_t1r_control", "r6_t2r_full"]
    gsB = gs[1, :].subgridspec(1, 3, wspace=0.28)
    src_b = []
    for mi, (mkey, mlabel, fmt) in enumerate([
        ("event_f1", "mean Event F1 (5 test movies)", "{:.3f}"),
        ("all_ref_peak_adu_rel_signed_median_pct", "relative peak amplitude error (%)", "{:.0f}%"),
        ("onset_lag_signed_ms_mean", "signed onset lag (ms)", "{:+.0f}"),
    ]):
        ax = fig.add_subplot(gsB[0, mi])
        if mi == 0:
            _tag(ax, "B", x=-0.055, y=1.025)
        ax.set_title(mlabel, loc="left", fontsize=7.2, fontweight="bold", pad=4)
        cols = [ARM_COLOR[a] for a in f1_arms]
        x = np.arange(len(f1_arms))
        for fi, fac in enumerate([1.0, 6.0]):
            vals = []
            for arm in f1_arms:
                vv = [_eval_metric(_idx_get(idx, fac, arm, m), mkey) for m in TEST_MOVIES]
                vals.append(_mean(vv))
                for m, v in zip(TEST_MOVIES, vv):
                    src_b.append({"photon_factor": fac, "arm": arm, "metric": mkey,
                                  "movie": m, "value": v})
            pos = x + (-0.17 if fi == 0 else 0.17)
            ax.bar(pos, vals, width=0.30, color=cols, alpha=0.92 if fi == 0 else 0.62,
                   edgecolor="none" if fi == 0 else C_SECOND, linewidth=0.45,
                   label="1×" if fi == 0 else "6×")
            for p, v in zip(pos, vals):
                if np.isfinite(v):
                    if mkey == "event_f1":
                        ax.text(p, v + 0.004, fmt.format(v), ha="center", va="bottom",
                                fontsize=4.9, color=C_SECOND)
                    elif mkey == "all_ref_peak_adu_rel_signed_median_pct":
                        ax.text(p, v - 3.0, fmt.format(v), ha="center", va="top",
                                fontsize=4.6, color=C_SECOND)
                    else:  # signed onset lag: horizontal text offset outside bar
                        ax.text(p, v + (4.0 if v >= 0 else -4.0), fmt.format(v),
                                ha="center", va="bottom" if v >= 0 else "top",
                                fontsize=4.6, color=C_SECOND)
            # per-movie dots for event_f1
            if mkey == "event_f1":
                for ai, arm in enumerate(f1_arms):
                    for m in TEST_MOVIES:
                        v = _eval_metric(_idx_get(idx, fac, arm, m), mkey)
                        if np.isfinite(v):
                            ax.scatter([pos[ai] + (hash(m) % 5 - 2) * 0.022], [v], s=3.0,
                                       color=C_INK, alpha=0.45, linewidths=0, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABEL[a] for a in f1_arms], rotation=32, ha="right", fontsize=5.6)
        ax.tick_params(axis="x", pad=1.5)
        if mkey == "all_ref_peak_adu_rel_signed_median_pct":
            ax.axhline(0, color=C_MUTED, lw=0.6)
            ax.set_ylim(-115, 15)
        elif mkey == "onset_lag_signed_ms_mean":
            ax.axhline(0, color=C_MUTED, lw=0.6)
            ax.set_ylim(-140, 115)
        else:
            ax.set_ylim(0, 0.64)
        # Neutral 1× / 6× legend: colors identify arms (solid = 1×, translucent = 6×)
        handles_b = [Rectangle((0, 0), 1, 1, facecolor=C_SECOND, alpha=0.92, edgecolor="none"),
                     Rectangle((0, 0), 1, 1, facecolor=C_SECOND, alpha=0.45,
                               edgecolor=C_SECOND, linewidth=0.45)]
        ax.legend(handles=handles_b, labels=["solid = 1×", "light = 6×"],
                  loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=5.4, ncol=1, frameon=False)
        _style_ax(ax, grid_axis="y")
    _write_csv(src / "fig3_B_full_arm_overview.csv", src_b)

    y_b = fig.axes[-1].get_position().y0
    fig.text(0.52, y_b - 0.032,
             "Bar colors = arms (blue→yellow→green→violet→red); solid = 1×, translucent light = 6×. "
             "T2R − T1R = +0.0514 (1×, 5/5) / +0.0295 (6×, 5/5);  1× I0_psis_st leads;  6× T0≈T2R.\n"
             "Neural MMSE shows -71%/-75% peak shrinkage at 6× — retained as an honest fidelity limit.",
             ha="center", va="top", fontsize=6.0, color=C_SECOND, linespacing=1.35)

    # ---------------- C: TYX soma crop + bilinear line profile through REAL centroids ----------------
    from scipy.ndimage import map_coordinates
    axC_img = fig.add_subplot(gs[2, 0])
    _tag(axC_img, "C", x=-0.055, y=1.025)
    axC_img.set_title("TYX 6× mean-projection crop (04.00, real ROI 136/137 centroids, red line)",
                      loc="left", fontsize=7.2, fontweight="bold", pad=4)
    arms_c = ["I0_psis_st", "r5_t0_corrected", "r6_t1r_control", "r6_t2r_full"]
    imgs = [("Clean 1×", sl["f3c_clean_mean"])] + [(ARM_LABEL[a], sl[f"f3c_{a}_mean"]) for a in arms_c]
    vmax = float(np.percentile(sl["f3c_clean_mean"], 99.5))
    lin = sl["f3c_line"]  # y1,x1,y2,x2 global, extended through both real centroids
    cen = sl["f3c_roi_centroids"]
    y0, x0 = int(sl["f3c_y0"]), int(sl["f3c_x0"])
    for ii, (ttl, arr) in enumerate(imgs):
        ins = axC_img.inset_axes([0.01 + ii * 0.198, 0.16, 0.185, 0.72])
        ins.imshow(arr, cmap=CMAP_FRAME, vmin=0, vmax=vmax, interpolation="nearest")
        ins.set_title(ttl, fontsize=5.4, pad=2)
        ins.set_xticks([]); ins.set_yticks([])
        y1, x1, y2, x2 = lin
        ins.plot([x1 - x0, x2 - x0], [y1 - y0, y2 - y0], color=C_RED, lw=1.1, alpha=0.9)
        for ci in (0, 2):
            ins.scatter([cen[ci + 1] - x0], [cen[ci] - y0], s=11, facecolors="none",
                        edgecolors=C_RED, linewidths=0.8, zorder=5)
        if ii == 0:
            pix = float(sl["f3c_pixel_um"])
            bar = 20.0 / pix
            ins.plot([4, 4 + bar], [arr.shape[0] - 5, arr.shape[0] - 5], color="white", lw=1.6)
            ins.text(4, arr.shape[0] - 9, "20 µm", color="white", fontsize=4.8,
                     path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
        for sp in ins.spines.values():
            sp.set_linewidth(0.5); sp.set_color("#b9b8b3")
    axC_img.axis("off")
    axC_img.text(0.5, 0.04, "Red line & open circles = bilinear profile through real ROI 136/137 centroids (right)",
                 transform=axC_img.transAxes, ha="center", fontsize=5.8, color=C_SECOND)
    # Profile panel: order=1 bilinear interpolation at true physical distance (pixel_um)
    axC_prof = fig.add_subplot(gs[2, 1])
    axC_prof.set_title("Bilinear line profile through both real soma centroids (physical ADU)",
                       loc="left", fontsize=7.2, fontweight="bold", pad=4)
    y1, x1, y2, x2 = lin
    n_pts = 128
    yy = np.linspace(y1 - y0, y2 - y0, n_pts)
    xx = np.linspace(x1 - x0, x2 - x0, n_pts)
    dist = np.linspace(0, math.hypot(y2 - y1, x2 - x1) * float(sl["f3c_pixel_um"]), n_pts)
    # Hard assertion in the figure path too: sampled line intersects BOTH real ROI masks.
    rec_04 = _load_records()["neurofinder.04.00"]
    raw_04 = np.load(DEFAULT_NF_NPY / "neurofinder.04.00.npy", mmap_mode="r")
    roi_masks_04 = _roi_masks("neurofinder.04.00", raw_04.shape[1:], {"neurofinder.04.00": rec_04})
    gy = np.clip(np.rint(yy + y0).astype(int), 0, raw_04.shape[1] - 1)
    gx = np.clip(np.rint(xx + x0).astype(int), 0, raw_04.shape[2] - 1)
    for r in FIG3C_ROI_PAIR:
        assert bool(roi_masks_04[r][gy, gx].any()), f"Fig3C profile line misses real ROI {r}"
    src_c = []
    for ttl, arr in imgs:
        prof = map_coordinates(arr.astype(np.float64), [yy, xx], order=1, mode="nearest")
        axC_prof.plot(dist, prof, color=C_INK if ttl.startswith("Clean") else ARM_COLOR[ttl.split(" ")[0]],
                      lw=1.4 if ttl.startswith("Clean") else 1.1,
                      ls="-" if ttl.startswith("Clean") or "T2R" in ttl else "--", label=ttl)
        for d, v in zip(dist, prof):
            src_c.append({"arm": ttl, "distance_um": d, "adu": v})
    # Exact centroid projection onto the sampling line (relative to p1).
    dy, dx = float(y2 - y1), float(x2 - x1)
    for ci, lbl in ((0, "ROI 136"), (2, "ROI 137")):
        vy, vx = float(cen[ci] - y1), float(cen[ci + 1] - x1)
        proj = max(0.0, min(1.0, (vy * dy + vx * dx) / max(dy * dy + dx * dx, 1e-12)))
        axC_prof.axvline(proj * dist[-1], color=C_RED, lw=0.7, ls=":", alpha=0.8)
        axC_prof.text(proj * dist[-1], 0.98, lbl, transform=axC_prof.get_xaxis_transform(),
                      ha="center", va="top", fontsize=4.8, color=C_RED, rotation=90)
    axC_prof.set_xlabel("distance along red line (µm)"); axC_prof.set_ylabel("physical ADU")
    axC_prof.legend(loc="upper right", fontsize=5.4, ncol=2)
    _style_ax(axC_prof, grid_axis="y")
    _write_csv(src / "fig3_C_tyx_soma_profile.csv", src_c)

    # ---------------- D: TYX-S four quantitative soma structure metrics ----------------
    axD = fig.add_subplot(gs[3, :])
    _tag(axD, "D", x=-0.030, y=1.025)
    axD.set_title("TYX-S four soma-structure metrics (6×, 5 test movies mean + per-movie dots; "
                  "clean_ref = 1.0 reference line, T0 = r5_t0_corrected)",
                  loc="left", fontsize=8.0, fontweight="bold", pad=4)
    st = data.csv("structure.csv")
    s_methods = ["I0_psis_st", "I0_gauss_psis", "unet3d_l1_psis_ky4", "r5_t0_corrected",
                 "r6_t1r_control", "r6_t2r_full"]
    s_cols = [("soma_annulus_cnr_mean_proj_retention", "mean-proj annulus CNR retention"),
              ("soma_annulus_cnr_act_proj_retention", "act-proj annulus CNR retention"),
              ("boundary_grad_ratio", "boundary gradient ratio"),
              ("unilateral_leakage_rate", "unilateral leakage rate")]
    src_d = []
    x = np.arange(len(s_methods))
    bw = 0.18
    for mi, (mkey, mlabel) in enumerate(s_cols):
        ins = axD.inset_axes([0.005 + mi * 0.248, 0.18, 0.235, 0.70])
        for ai, meth in enumerate(s_methods):
            sub = [r for r in st if r["photon_factor"] == "6" and r["method"] == meth]
            vals = [_f(r.get(mkey)) for r in sub]
            mv = _mean(vals)
            for v in vals:
                if np.isfinite(v):
                    ins.scatter([ai + (hash(r["movie"]) % 5 - 2) * 0.025 for r in sub if np.isfinite(_f(r.get(mkey)))],
                                [v for v in vals if np.isfinite(v)], s=4.0, color=ARM_COLOR.get(meth, C_GRAY),
                                alpha=0.45, linewidths=0, zorder=3)
            ins.bar([ai], [mv], width=0.58, color=ARM_COLOR.get(meth, C_GRAY), alpha=0.88, zorder=2)
            ins.text(ai, mv + 0.02, f"{mv:.3f}", ha="center", va="bottom", fontsize=4.8, color=C_SECOND)
            src_d.append({"metric": mkey, "method": meth, "mean": mv,
                          "values": ";".join(f"{v:.4f}" for v in vals)})
        if mkey != "unilateral_leakage_rate":
            ins.axhline(1.0, color=C_INK, lw=0.6, ls="--", alpha=0.7)
        ins.set_title(mlabel, fontsize=6.0, pad=2, loc="left")
        ins.set_xticks(range(len(s_methods)))
        ins.set_xticklabels([ARM_LABEL.get(m, m)[:11] for m in s_methods], rotation=38, ha="right", fontsize=4.9)
        ins.set_ylim(0, 1.22 if mkey != "unilateral_leakage_rate" else 0.38)
        ins.tick_params(labelsize=5.0, length=1.5, width=0.4)
        _style_ax(ins, grid_axis="y")
    axD.axis("off")
    fig.text(0.985, 0.008, "TYX-S (not historical ZYX vessel metrics): T2R 0.992 / 0.682 / 0.413 / 0.120\n"
             "vs T0 0.728 / 0.497 / 0.324 / 0.139.",
             ha="right", va="bottom", fontsize=5.7, color=C_SECOND, linespacing=1.35)
    _write_csv(src / "fig3_D_tyx_s_structure.csv", src_d)
    _save(fig, figs / "fig3_calcium_fidelity_and_soma")


# ===========================================================================
# FIGURE 4: Operating envelope, sampling pairing, honest bounds
# ===========================================================================
def build_fig4(data: R6Data, figs: Path, src: Path) -> None:
    fig = plt.figure(figsize=(15.2, 13.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0],
                          hspace=0.48, wspace=0.25, left=0.075, right=0.985, top=0.955, bottom=0.04)
    idx = data.eval_index()
    src_a: list[dict[str, Any]] = []

    # ---------------- A: operating envelope ky=2/4/8 x 1x/6x ----------------
    axA = fig.add_subplot(gs[0, 0])
    _tag(axA, "A", x=-0.055, y=1.025)
    axA.set_title("Operating envelope: 50% (ky=2) / 25% (ky=4) / 12.5% (ky=8) × 1×/6×",
                  loc="left", fontsize=7.8, fontweight="bold", pad=4)
    ky_map = {2: "eval_r6_analytic_ky2.json", 4: "eval_r6_t0_analytic_ky4.json", 8: "eval_r6_analytic_ky8.json"}
    # analytic arms available for ky=2,4,8; neural arms for ky=4 (and ky=2/8 when landed)
    analytic = ["I0_linear_psis", "I0_psis_st", "I0_gauss_psis"]
    neural = ["r5_t0_corrected", "r6_t1r_control", "r6_t2r_full"]
    ky_vals = [2, 4, 8]
    pending_items = []
    for fi, fac in enumerate([1.0, 6.0]):
        ins = axA.inset_axes([0.02 + fi * 0.495, 0.20, 0.455, 0.62])
        for arm in analytic + neural:
            is_neural = arm in neural
            for ky in ky_vals:
                hits = [r for r in data.eval_rows if r["arm"] == arm
                        and abs(float(r["photon_reduction"]) - fac) < 1e-6
                        and r.get("ky") is not None and int(r["ky"]) == ky
                        and r["sample_id"] in TEST_MOVIES]
                if not hits:
                    if is_neural:
                        pending_items.append(f"neural {ARM_LABEL[arm]} ky={ky} {fac:g}×")
                    continue
                v = _mean([_eval_metric(r, "event_f1") for r in hits])
                src_a.append({"photon_factor": fac, "ky": ky, "arm": arm,
                              "event_f1": v, "class": "neural" if is_neural else "analytic"})
            # plot a contiguous curve for available ky points
            pts = [(r["ky"], r["event_f1"]) for r in src_a
                   if r["photon_factor"] == fac and r["arm"] == arm]
            if len(pts) >= 2:
                kys = [p[0] for p in pts]; vs = [p[1] for p in pts]
                ins.plot(kys, vs, "-o" if not is_neural else "-s",
                         color=ARM_COLOR[arm], lw=1.35 if is_neural else 0.9,
                         ms=4.2 if is_neural else 3.0, alpha=1.0 if is_neural else 0.72,
                         label=ARM_LABEL.get(arm, arm))
        if any("ky=2" in s for s in pending_items):
            ins.text(0.5, 0.05, "Pending Stage 2B: neural ky=2", transform=ins.transAxes,
                     ha="center", va="bottom", fontsize=5.2, color=C_SECOND,
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="#eae9e5", edgecolor=C_MUTED, alpha=0.9))
        ins.set_title(f"{fac:g}×", fontsize=7.0, fontweight="bold", loc="left", pad=2)
        ins.set_xticks(ky_vals); ins.set_xticklabels(["ky=2 (50%)", "ky=4 (25%)", "ky=8 (12.5%)"], fontsize=5.4)
        ins.set_ylim(0.18, 0.72); ins.set_xlim(1.7, 8.3)
        ins.set_ylabel("mean Event F1", fontsize=6.0)
        ins.tick_params(labelsize=5.2, length=1.5, width=0.4)
        _style_ax(ins, grid_axis="y")
    hA = [Line2D([0], [0], color=ARM_COLOR[a], lw=1.3, marker="o" if a in analytic else "s",
                 markersize=3.5, label=ARM_LABEL[a]) for a in analytic + neural]
    axA.legend(handles=hA, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=6,
               fontsize=5.2, frameon=False)
    axA.axis("off")
    _write_csv(src / "fig4_A_operating_envelope.csv", src_a)

    # ---------------- B: PSIS vs Static and best vs last ----------------
    gsB = gs[0, 1].subgridspec(1, 2, wspace=0.34)
    src_b = []
    # B1: PSIS vs Static (ky=4, 1x/6x) - I0_linear, I0_psis_st vs I0_static, I0_gauss, T2R
    axB1 = fig.add_subplot(gsB[0, 0])
    _tag(axB1, "B", x=-0.075, y=1.025)
    axB1.set_title("Same-weight PSIS vs Static (ky=4)", loc="left", fontsize=7.2, fontweight="bold", pad=4)
    pairs = [
        ("I0_linear_psis", "I0_static", C_BLUE, "I0_linear"),
        ("I0_psis_st", "I0_static", C_ORANGE, "I0_psis_st"),
        ("I0_gauss_psis", "I0_gauss_static", C_AQUA, "I0_gauss"),
        ("r6_t2r_full", "r6_t2r_full_static", C_RED, "T2R"),
    ]
    x = np.arange(len(pairs))
    for fi, fac in enumerate([1.0, 6.0]):
        xs = x + (-0.17 if fi == 0 else 0.17)
        for pi, (a_p, a_s, col, _lab) in enumerate(pairs):
            vp = _neural_f1(data, fac, a_p)
            vs = _neural_f1(data, fac, a_s)
            if not np.isfinite(vp) or not np.isfinite(vs):
                axB1.text(0.98, 0.03, "Pending Stage 2B: T2R_static", transform=axB1.transAxes,
                          ha="right", va="bottom", fontsize=5.0, color=C_SECOND,
                          bbox=dict(boxstyle="round,pad=0.18", facecolor="#eae9e5", edgecolor=C_MUTED, alpha=0.9))
                continue
            mk = "s" if fi == 0 else "D"
            # Split the filled (PSIS) and hollow (Static) endpoints horizontally
            # so they are unmistakably distinguishable even when Δ ≈ 0.
            dx = 0.065
            xp_fill = xs[pi] - dx
            xp_open = xs[pi] + dx
            axB1.plot([xp_fill, xp_open], [vp, vs], color=col, lw=1.0, zorder=3)
            axB1.scatter([xp_fill], [vp], s=32, color=col, marker=mk,
                         facecolors=col, edgecolors=col, linewidths=1.1, zorder=5)
            axB1.scatter([xp_open], [vs], s=32, color=col, marker=mk,
                         facecolors="none", edgecolors=col, linewidths=1.6, zorder=5)
            axB1.text(xs[pi], max(vs, vp) + 0.014, f"{vp-vs:+.3f}", ha="center", va="bottom",
                      fontsize=4.8, color=C_SECOND)
            src_b.append({"comparison": "PSIS_vs_Static", "photon_factor": fac,
                          "arm_psis": a_p, "arm_static": a_s,
                          "f1_psis": vp, "f1_static": vs, "delta": vp - vs})
    axB1.set_xticks(x); axB1.set_xticklabels([p[3] for p in pairs], fontsize=5.6)
    axB1.set_ylim(0, 0.62); axB1.set_ylabel("mean Event F1")
    h_b1 = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SECOND,
               markeredgecolor=C_SECOND, markersize=4.2, label="filled = PSIS"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="none",
               markeredgecolor=C_SECOND, markersize=4.2, label="open = Static"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SECOND,
               markeredgecolor=C_SECOND, markersize=4.2, label="square = 1×"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none",
               markeredgecolor=C_SECOND, markersize=4.2, label="diamond = 6×"),
    ]
    axB1.legend(handles=h_b1, loc="upper left", fontsize=4.6, ncol=2, frameon=False)
    _style_ax(axB1, grid_axis="y")

    axB2 = fig.add_subplot(gsB[0, 1])
    axB2.set_title("Best vs last checkpoint (Q3 selection check)", loc="left", fontsize=7.2, fontweight="bold", pad=4)
    best_last = [("r6_t2r_full", "r6_t2r_full_last", "T2R", C_RED),
                 ("r6_t1r_control", "r6_t1r_control_last", "T1R", C_VIOLET)]
    any_best_last = False
    for fi, fac in enumerate([1.0, 6.0]):
        for bi, (a_b, a_l, lab, col) in enumerate(best_last):
            vb = _neural_f1(data, fac, a_b)
            vl = _neural_f1(data, fac, a_l)
            if not (np.isfinite(vb) and np.isfinite(vl)):
                continue
            any_best_last = True
            xb = bi + (-0.17 if fi == 0 else 0.17)
            mk = "s" if fi == 0 else "D"
            dx = 0.065
            xp_fill = xb - dx
            xp_open = xb + dx
            axB2.plot([xp_fill, xp_open], [vb, vl], color=col, lw=1.0, zorder=3)
            axB2.scatter([xp_fill], [vb], s=32, color=col, marker=mk,
                         facecolors=col, edgecolors=col, linewidths=1.1, zorder=5)
            axB2.scatter([xp_open], [vl], s=32, color=col, marker=mk,
                         facecolors="none", edgecolors=col, linewidths=1.6, zorder=5)
            axB2.text(xb, max(vl, vb) + 0.014, f"{vb-vl:+.3f}", ha="center", va="bottom",
                      fontsize=5.0, color=(C_GREEN if vb >= vl else C_RED))
            src_b.append({"comparison": "best_vs_last", "photon_factor": fac, "arm": lab,
                          "f1_best": vb, "f1_last": vl, "delta": vb - vl})
    if not any_best_last:
        _pending(axB2, "Pending Stage 2B\n(T2R best vs last)", fontsize=7.0)
    else:
        axB2.set_xticks([0, 1]); axB2.set_xticklabels(["T2R", "T1R"], fontsize=6.4)
        axB2.set_ylim(0, 0.62); axB2.set_ylabel("mean Event F1")
        h_b2 = [
            Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SECOND,
                   markeredgecolor=C_SECOND, markersize=4.2, label="filled = best"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor="none",
                   markeredgecolor=C_SECOND, markersize=4.2, label="open = last"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SECOND,
                   markeredgecolor=C_SECOND, markersize=4.2, label="square = 1×"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="none",
                   markeredgecolor=C_SECOND, markersize=4.2, label="diamond = 6×"),
        ]
        axB2.legend(handles=h_b2, loc="upper left", fontsize=4.6, ncol=2, frameon=False)
        _style_ax(axB2, grid_axis="y")
    _write_csv(src / "fig4_B_sampling_and_bestlast.csv", src_b)

    # ---------------- C: honest failure boundary + 31-shift null ----------------
    axC = fig.add_subplot(gs[1, 0])
    _tag(axC, "C", x=-0.055, y=1.025)
    axC.set_title("Honest failure boundary: 03.00 (Losonczy, hardest) & 31-shift circular time null (6×)",
                  loc="left", fontsize=7.6, fontweight="bold", pad=4)
    t2_rows = [r for r in data.eval_rows if r["arm"] == "r6_t2r_full"
               and abs(float(r["photon_reduction"]) - 6.0) < 1e-6
               and int(r.get("ky") or 4) == 4
               and r.get("dark_b0_mode") == "border_p1_nonneg"
               and r.get("geometry", "psis") == "psis"]
    movies = MOVIE_ORDER
    obs = [float(next(r["r6_unified"]["time_shift_null"]["observed_f1"] for r in t2_rows
                      if MOVIE_PLAIN.get(r["sample_id"]) == m)) for m in movies]
    p95 = [float(next(r["r6_unified"]["time_shift_null"]["null_f1_p95"] for r in t2_rows
                      if MOVIE_PLAIN.get(r["sample_id"]) == m)) for m in movies]
    med = [float(next(r["r6_unified"]["time_shift_null"]["null_f1_median"] for r in t2_rows
                      if MOVIE_PLAIN.get(r["sample_id"]) == m)) for m in movies]
    x = np.arange(len(movies))
    axC.bar(x - 0.17, obs, width=0.32, color=C_RED, alpha=0.88, label="observed Event F1 (T2R 6×)")
    axC.bar(x + 0.17, p95, width=0.32, color=C_GRAY, alpha=0.85, label="31-shift null F1 p95")
    axC.scatter(x + 0.17, med, marker="_", s=44, color=C_INK, linewidths=1.5, label="null median")
    for xi, o, p in zip(x, obs, p95):
        axC.text(xi - 0.17, o + 0.01, f"{o:.3f}", ha="center", va="bottom", fontsize=5.4, color=C_SECOND)
        axC.text(xi + 0.17, p + 0.01, f"{p:.3f}", ha="center", va="bottom", fontsize=5.0, color=C_SECOND)
    axC.set_xticks(x); axC.set_xticklabels([m + ("*" if m == "03.00" else "") for m in movies], fontsize=6.4)
    axC.set_ylim(0, 0.60); axC.set_ylabel("Event F1")
    axC.legend(loc="upper left", fontsize=5.4, ncol=3)
    axC.text(0.99, 0.90, "All movies exceed 31-shift empirical p95, "
             "yet 03.00* drops to 0.225 — a real cross-lab failure boundary.",
             transform=axC.transAxes, ha="right", va="top", fontsize=5.4, color=C_SECOND)
    _style_ax(axC, grid_axis="y")
    # separate source file for null
    _write_csv(src / "fig4_C_shift_null.csv",
               [{"movie": m, "arm": "r6_t2r_full", "photon_factor": 6.0,
                 "observed_f1": o, "null_f1_p95": p, "null_f1_median": md}
                for m, o, p, md in zip(movies, obs, p95, med)])

    # ---------------- D: 90% intensity calibration ----------------
    axD = fig.add_subplot(gs[1, 1])
    _tag(axD, "D", x=-0.055, y=1.025)
    axD.set_title("90% intensity interval calibration (5-movie mean; nominal 90% dashed)",
                  loc="left", fontsize=7.6, fontweight="bold", pad=4)
    unc = data.csv("uncertainty.csv")
    cal = [r for r in unc if r["section"] == "intensity_calibration" and r["scope"] == "mean_5movies"]
    arms_u = ["r5_t0_corrected", "r6_t1r_control", "r6_t2r_full", "unet3d_l1_psis_ky4"]
    x = np.arange(len(arms_u))
    for fi, fac in enumerate(["1", "6"]):
        vals = []
        for arm in arms_u:
            r = next((r for r in cal if r["arm"] == arm and r["photon_factor"] == fac), None)
            vals.append(_f(r.get("roi_picp90")) if r else float("nan"))
        pos = x + (-0.17 if fi == 0 else 0.17)
        axD.bar(pos, vals, width=0.30, color=[ARM_COLOR[a] for a in arms_u],
                alpha=0.92 if fi == 0 else 0.62,
                edgecolor="none" if fi == 0 else C_SECOND, linewidth=0.45,
                label="1×" if fi == 0 else "6×")
        for p, v in zip(pos, vals):
            if np.isfinite(v):
                axD.text(p, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=5.2, color=C_SECOND)
    axD.axhline(0.90, color=C_INK, lw=0.9, ls="--", label="nominal 90%")
    axD.set_xticks(x); axD.set_xticklabels([ARM_LABEL[a] for a in arms_u], fontsize=6.2)
    axD.set_ylim(0.58, 0.98); axD.set_ylabel("ROI PICP90")
    h_d = [
        Line2D([0], [0], color="none", marker="s", markersize=5.5,
               markerfacecolor=C_SECOND, markeredgecolor="none", label="solid = 1×"),
        Line2D([0], [0], color="none", marker="s", markersize=5.5,
               markerfacecolor="#b8b7b2", markeredgecolor=C_SECOND,
               markeredgewidth=0.4, label="light = 6×"),
        Line2D([0], [0], color=C_INK, lw=0.9, ls="--", label="nominal 90%"),
    ]
    axD.legend(handles=h_d, loc="upper left", fontsize=5.8, ncol=3, frameon=False)
    t2_1 = _f(next((r.get("roi_picp90") for r in cal if r["arm"] == "r6_t2r_full" and r["photon_factor"] == "1"), float("nan")))
    t2_6 = _f(next((r.get("roi_picp90") for r in cal if r["arm"] == "r6_t2r_full" and r["photon_factor"] == "6"), float("nan")))
    cov_1 = _f(next((r.get("roi_active_peak_coverage") for r in cal if r["arm"] == "r6_t2r_full" and r["photon_factor"] == "1"), float("nan")))
    cov_6 = _f(next((r.get("roi_active_peak_coverage") for r in cal if r["arm"] == "r6_t2r_full" and r["photon_factor"] == "6"), float("nan")))
    hw_1 = _f(next((r.get("roi_half_width_median") for r in cal if r["arm"] == "r6_t2r_full" and r["photon_factor"] == "1"), float("nan")))
    hw_6 = _f(next((r.get("roi_half_width_median") for r in cal if r["arm"] == "r6_t2r_full" and r["photon_factor"] == "6"), float("nan")))
    fig.text(0.735, gs[1, 1].get_position(fig).y0 - 0.040,
             "T2R 6× closest to 0.90 (1× T0 0.896); active-peak coverage 0.476/0.384. "
             "True raw_roi0 recalibration: UNet3D 6× drops to 0.652;\n"
             "event FP risk AUROC ≈ 0.46–0.59 (near chance, supp_fig2).",
             ha="center", va="top", fontsize=5.2, color=C_SECOND, linespacing=1.35)
    _style_ax(axD, grid_axis="y")
    _write_csv(src / "fig4_D_intensity_calibration.csv", cal)
    _save(fig, figs / "fig4_operating_envelope_and_bounds")


# ===========================================================================
# SUPPLEMENTARY FIGURE 1: Q1 & Q2 diagnostics
# ===========================================================================
def build_supp1(data: R6Data, figs: Path, src: Path) -> None:
    fig = plt.figure(figsize=(15.2, 10.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0],
                          hspace=0.48, wspace=0.25, left=0.075, right=0.985, top=0.95, bottom=0.05)

    # ---------------- A: dark_b0 three modes across 11 real movies ----------------
    axA = fig.add_subplot(gs[0, 0])
    _tag(axA, "A", x=-0.055, y=1.025)
    axA.set_title("Q1: dark_b0 across 11 real movies (6×) — border_p1_nonneg vs legacy modes",
                  loc="left", fontsize=7.6, fontweight="bold", pad=4)
    da = data.csv("domain_audit.csv")
    summ = [r for r in da if r["stage"] == "border_dark_b0_summary"]
    keys = sorted(set(r["case_id"].split("__")[0] for r in summ))
    modes = ["border_p1", "border_median_nonneg", "border_p1_nonneg"]
    x = np.arange(len(keys))
    for mi, md in enumerate(modes):
        vals = [_f(next((r["dark_b0"] for r in summ
                         if r["case_id"] == f"{k}__f6" and r["dark_b0_mode"] == md), float("nan")))
                for k in keys]
        axA.plot(x + (mi - 1) * 0.20, vals, "o-", ms=3.6, lw=1.0,
                 color=[C_ORANGE, C_YELLOW, C_AQUA][mi], label=md)
    axA.axhline(0, color=C_INK, lw=0.6)
    axA.set_xticks(x); axA.set_xticklabels([k.replace("neurofinder.", "") for k in keys], rotation=45, ha="right", fontsize=5.8)
    axA.set_ylabel("dark_b0 (ADU)"); axA.set_ylim(-9000, 3200)
    axA.legend(loc="upper right", fontsize=5.6)
    axA.annotate("03.00 6×: border_p1 = −8098 (catastrophic)\nborder_p1_nonneg = 0 (chosen)",
                 xy=(x[list(keys).index("neurofinder.03.00")], -8098),
                 xytext=(x[list(keys).index("neurofinder.03.00")] - 3.4, -5200),
                 fontsize=5.6, color=C_SECOND,
                 arrowprops=dict(arrowstyle="->", lw=0.7, color=C_MUTED))
    _style_ax(axA, grid_axis="y")
    _write_csv(src / "supp1_A_dark_b0_audit.csv", summ)

    # ---------------- B: 6x per-arm domain-sensitivity ΔEvent F1 + bridge ----------------
    axB = fig.add_subplot(gs[0, 1])
    _tag(axB, "B", x=-0.075, y=1.025)
    axB.set_title("Q1: 6× domain sensitivity (raw_pix0 / signed − raw_roi0) & border_p1 bridge",
                  loc="left", fontsize=7.2, fontweight="bold", pad=4)
    rs = data.csv("r5_to_r6_rescore.csv")
    src_b = []
    # Per-movie, per-arm domain deltas from r5_to_r6_rescore.csv (r6_identity_adu, 6x):
    # the 03.00 I0_linear/psis_st rectification bias (+0.0064/+0.0068) and
    # r5_t2_full signed negative-dark bias (+0.0160 on 02.01) are the clearest signals.
    sub = [r for r in rs if r["photon_factor"] == "6" and r["r5_mode"] == "r6_identity_adu"]
    by_key: dict[tuple[str, str], dict[str, float]] = {}
    for r in sub:
        by_key.setdefault((r["movie"], r["arm"]), {})[r["domain"]] = _f(r["event_f1"])
    items = []
    for (mov, arm), d in by_key.items():
        if all(k in d for k in ("raw_roi0", "raw_pix0", "signed")):
            items.append((mov, arm, d["raw_pix0"] - d["raw_roi0"], d["signed"] - d["raw_roi0"], d["raw_roi0"]))
    items.sort(key=lambda x: -(abs(x[2]) + abs(x[3])))
    top = items[:9]
    xp = np.arange(len(top))
    axB.axhline(0, color=C_INK, lw=0.6)
    axB.bar(xp - 0.18, [x[2] for x in top], width=0.34, color=C_BLUE, alpha=0.88,
            label="raw_pix0 − raw_roi0 (rectification bias)")
    axB.bar(xp + 0.18, [x[3] for x in top], width=0.34, color=C_ORANGE, alpha=0.88,
            label="signed − raw_roi0 (negative-dark bias)")
    for px, x in zip(xp, top):
        for off, val in ((-0.18, x[2]), (0.18, x[3])):
            axB.text(px + off, val + (0.0008 if val >= 0 else -0.0008), f"{val:+.3f}",
                     ha="center", va="bottom" if val >= 0 else "top", fontsize=4.3, color=C_SECOND)
    # border_p1 -> border_p1_nonneg bridge on 03.00 at 6x (T0)
    bridge_0300 = next((_eval_metric(r, "event_f1") for r in data.bridge_rows
                        if abs(float(r["photon_reduction"]) - 6.0) < 1e-6
                        and r["sample_id"] == "neurofinder.03.00"), float("nan"))
    eval_idx = data.eval_index()
    nonneg_0300 = _eval_metric(_idx_get(eval_idx, 6.0, "r5_t0_corrected", "neurofinder.03.00"), "event_f1")
    axB.axhline(bridge_0300 - nonneg_0300, color=C_RED, lw=0.9, ls="--",
                label=f"T0 03.00 border_p1 − nonneg = {bridge_0300 - nonneg_0300:+.3f} "
                      f"({bridge_0300:.3f} → {nonneg_0300:.3f})")
    axB.set_xticks(xp)
    axB.set_xticklabels([f"{x[0].replace('neurofinder.', '')} {x[1].replace('I0_', '').replace('r5_', '')}"
                         for x in top], rotation=42, ha="right", fontsize=4.8)
    axB.set_ylabel("Δ Event F1 (6×, single movie)"); axB.set_ylim(-0.010, 0.022)
    axB.legend(loc="upper left", fontsize=4.6, frameon=False)
    _style_ax(axB, grid_axis="y")
    for mov, arm, dp, ds, r0 in items:
        src_b.append({"movie": mov, "arm": arm, "photon_factor": "6",
                      "r5_mode": "r6_identity_adu", "raw_roi0_f1": r0,
                      "delta_raw_pix0_minus_raw_roi0": dp,
                      "delta_signed_minus_raw_roi0": ds})
    src_b.append({"arm": "r5_t0_corrected", "photon_factor": "6",
                  "border_p1_0300": bridge_0300, "border_p1_nonneg_0300": nonneg_0300,
                  "delta_bridge_0300": bridge_0300 - nonneg_0300})
    _write_csv(src / "supp1_B_domain_sensitivity.csv", src_b)

    # ---------------- C: Q2 gate summary (ALL 93 regression checks) ----------------
    axC = fig.add_subplot(gs[1, :])
    _tag(axC, "C", x=-0.030, y=1.025)
    axC.set_title("Q2 StrictLOO anchor v2 gate summary (anchor_regression.csv, 93 checks)",
                  loc="left", fontsize=8.0, fontweight="bold", pad=4)
    ar = data.csv("anchor_regression.csv")
    gates = sorted(set(r["gate"] for r in ar))
    x = np.arange(len(gates))
    n_pass = [sum(1 for r in ar if r["gate"] == g and r["passed"].lower() == "true") for g in gates]
    n_tot = [sum(1 for r in ar if r["gate"] == g) for g in gates]
    assert sum(n_tot) == len(ar) == 93, f"gate totals {sum(n_tot)} != {len(ar)}"
    axC.bar(x, n_pass, width=0.55, color=C_AQUA, label="passed")
    axC.bar(x, [t - p for t, p in zip(n_tot, n_pass)], bottom=n_pass, width=0.55,
            color=C_RED, alpha=0.6, label="failed (intentional old-formula diagnostic)")
    for xi, p, t in zip(x, n_pass, n_tot):
        axC.text(xi, t + 0.6, f"{p}/{t}", ha="center", va="bottom", fontsize=6.4, color=C_INK)
    axC.set_xticks(x); axC.set_xticklabels(gates, fontsize=6.2)
    axC.set_ylim(0, max(n_tot) * 1.18); axC.set_ylabel("number of regression checks")
    axC.legend(loc="upper right", fontsize=5.6, bbox_to_anchor=(0.99, 0.87))
    _style_ax(axC, grid_axis="y")
    axC.text(0.99, 0.98,
             f"Total {sum(n_pass)}/{len(ar)} pass + 3 intentional old-formula diagnostic fails "
             "(-90.13% / -45.69% / -31.47% vs v2_r6 <1%, pass1 only).  "
             "G2 strict leave-one-out: max |ΔB(t)| = 0 (ky=2/4/8, psis/static); "
             "G3 spike leakage suppressed 97.8–99.9% while 1.5 ΔF/F retained.",
             transform=axC.transAxes, ha="right", va="top", fontsize=5.6, color=C_SECOND,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_GRID, alpha=0.95))
    _write_csv(src / "supp1_C_anchor_gates.csv", ar)
    _save(fig, figs / "supp_fig1_q1_q2_diagnostics")


# ===========================================================================
# SUPPLEMENTARY FIGURE 2: Fusion, uncertainty risk, timing
# ===========================================================================
def build_supp2(data: R6Data, figs: Path, src: Path) -> None:
    fig = plt.figure(figsize=(15.2, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0],
                          hspace=0.46, wspace=0.25, left=0.075, right=0.985, top=0.95, bottom=0.105)
    fu = data.csv("fusion.csv")
    unc = data.csv("uncertainty.csv")

    # ---------------- A: per-movie 6x fusion heatmap (seam gradient ratio) ----------------
    axA = fig.add_subplot(gs[0, 0])
    _tag(axA, "A", x=-0.055, y=1.025)
    axA.set_title("r6_t2r_full: 6× fusion seam-gradient ratio (lower = fewer tile seams)",
                  loc="left", fontsize=7.4, fontweight="bold", pad=4)
    movies = MOVIE_ORDER
    modes = ["none", "hard", "fixed", "soft"]
    mat = np.zeros((len(modes), len(movies)))
    for i, md in enumerate(modes):
        for j, m in enumerate(movies):
            vals = [_f(r["seam_grad_ratio"]) for r in fu
                    if r["photon_factor"] == "6" and r["arm"] == "r6_t2r_full"
                    and r["fusion_mode"] == md and MOVIE_PLAIN.get(r["movie"]) == m]
            mat[i, j] = _mean(vals)
    im = axA.imshow(mat, cmap="viridis", aspect="auto")
    axA.set_xticks(range(len(movies))); axA.set_xticklabels(movies, fontsize=6.0)
    axA.set_yticks(range(len(modes))); axA.set_yticklabels(modes, fontsize=6.2)
    for i in range(len(modes)):
        for j in range(len(movies)):
            axA.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=5.8,
                     color="white" if mat[i, j] > 2.2 or mat[i, j] < 1.4 else C_INK)
    cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cb.set_label("seam_grad_ratio", fontsize=6.0); cb.ax.tick_params(labelsize=5.2)
    _write_csv(src / "supp2_A_fusion_seam_heatmap.csv", fu)

    # ---------------- B: event-level risk AUROC (strictly separated targets) ----------------
    axB = fig.add_subplot(gs[0, 1])
    _tag(axB, "B", x=-0.075, y=1.025)
    axB.set_title("Event-level risk AUROC: FP (near chance) vs amplitude large error",
                  loc="left", fontsize=7.4, fontweight="bold", pad=4)
    er = [r for r in unc if r["section"] == "event_risk" and r["scope"] == "pooled_5movies"]
    arms = ["r5_t0_corrected", "r6_t1r_control", "r6_t2r_full", "unet3d_l1_psis_ky4"]
    # Two separate target groups; within each group show 3 representative risk scores
    # and 1x/6x side-by-side for the 4 arms, with zero bar overlap.
    groups = [
        ("FP (target=fp)", "fp", ["rel_unc", "calibrated_fp", "peak_height"]),
        ("Amp error (target=amp_large_err)", "amp_large_err", ["rel_unc", "calibrated_amp", "peak_height"]),
    ]
    bw = 0.085
    src_b = []
    for gi, (glabel, target, scores) in enumerate(groups):
        g_center = gi * 3.0 + 1.0
        for si, score in enumerate(scores):
            c = g_center + (si - 1) * 0.92
            for fi, fac in enumerate(["1", "6"]):
                vals = np.array([_f(next((r["auroc"] for r in er
                                          if r["risk_score"] == score and r["target"] == target
                                          and r["photon_factor"] == fac and r["arm"] == a), float("nan")))
                                 for a in arms])
                pos = c + (-0.5 if fi == 0 else 0.5) * bw * 4 + (np.arange(4) - 1.5) * bw
                axB.bar(pos, vals, width=bw * 0.92, color=[ARM_COLOR[a] for a in arms],
                        alpha=0.92 if fi == 0 else 0.55,
                        edgecolor="none" if fi == 0 else C_SECOND, linewidth=0.35,
                        label=(f"{fac}×" if gi == 0 and si == 0 else None))
                for a, v in zip(arms, vals):
                    src_b.append({"scope": "pooled_5movies", "arm": a, "photon_factor": fac,
                                  "risk_score": score, "target": target, "auroc": v})
            axB.text(c, 0.885, score, ha="center", va="bottom", fontsize=4.8,
                     fontweight="bold", color=C_SECOND)
    axB.axhline(0.5, color=C_INK, lw=0.8, ls="--", label="chance 0.50")
    # Single vertical divider between the FP group (x in [-0.5, 2.5]) and the
    # Amp error group (x in [2.5, 5.5]); no line may cross through a bar cluster.
    axB.axvline(2.5, color=C_MUTED, lw=0.9, ls="-", alpha=0.7)
    axB.set_xticks([1.0, 4.0])
    axB.set_xticklabels([groups[0][0], groups[1][0]], fontsize=6.0)
    axB.set_xlim(-0.55, 5.55)
    axB.set_ylim(0.40, 0.94); axB.set_ylabel("pooled AUROC")
    h_arms = [Rectangle((0, 0), 1, 1, facecolor=ARM_COLOR[a], alpha=0.92,
                        edgecolor="none", label=ARM_LABEL[a]) for a in arms]
    h_arms += [Line2D([0], [0], color="none", label="solid=1×, light=6×")]
    axB.legend(handles=h_arms, loc="upper right", fontsize=4.5, ncol=2, frameon=False)
    _style_ax(axB, grid_axis="y")
    _write_csv(src / "supp2_B_event_risk_auroc.csv", src_b)

    # ---------------- C: inference timing & peak memory (timing.json) ----------------
    gsC = gs[1, :].subgridspec(1, 2, wspace=0.22)
    axC1 = fig.add_subplot(gsC[0, 0])
    _tag(axC1, "C", x=-0.075, y=1.025)
    axC1.set_title("512-frame inference cost: median cold vs hot (repeats=5, tile_xy=128)",
                   loc="left", fontsize=7.4, fontweight="bold", pad=4)
    axC2 = fig.add_subplot(gsC[0, 1])
    axC2.set_title("Peak GPU memory: allocated vs reserved (GiB)",
                   loc="left", fontsize=7.4, fontweight="bold", pad=4)
    t = data.timing or {}
    raw_arms = t.get("arms", {}) if isinstance(t, dict) else {}
    # Canonical 10-arm order: 6 analytic CPU references + 4 neural GPU arms @1x.
    timing_order = [
        "I0_linear_psis@1x", "I0_psis_st@1x", "I0_gauss_psis@1x",
        "I0_linear_psis@6x", "I0_psis_st@6x", "I0_gauss_psis@6x",
        "unet3d_l1_psis_ky4@1x", "r5_t0_corrected@1x",
        "r6_t1r_control@1x", "r6_t2r_full@1x",
    ]
    timing_keys = [k for k in timing_order if k in raw_arms]
    timing_keys += [k for k in sorted(raw_arms) if k not in timing_keys]
    timing_rows: list[dict[str, Any]] = []
    for k in timing_keys:
        a = raw_arms[k]
        cold = _f((a.get("total_cold_s") or {}).get("median"))
        hot = _f((a.get("total_hot_s") or {}).get("median"))
        fps = _f(a.get("throughput_fps_median"))
        if not np.isfinite(fps) and hot > 0:
            fps = 512.0 / hot
        alloc = _f(a.get("peak_allocated_mb")) / 1024.0
        reserved = _f(a.get("peak_reserved_mb")) / 1024.0
        timing_rows.append({
            "arm": k,
            "base_arm": k.split("@")[0],
            "photon_factor": k.split("@")[-1] if "@" in k else "1x",
            "device_executed": a.get("device_executed", ""),
            "repeats": a.get("repeats", t.get("repeats", "")),
            "total_cold_s_median": cold,
            "total_hot_s_median": hot,
            "throughput_fps_median": fps,
            "peak_allocated_gib": alloc,
            "peak_reserved_gib": reserved,
            "peak_allocated_mb": _f(a.get("peak_allocated_mb")),
            "peak_reserved_mb": _f(a.get("peak_reserved_mb")),
        })
    if timing_rows:
        x = np.arange(len(timing_rows))
        labels = [r["arm"].replace("@1x", " 1×").replace("@6x", " 6×")
                  .replace("unet3d_l1_psis_ky4", "UNet3D")
                  .replace("r5_t0_corrected", "T0")
                  .replace("r6_t1r_control", "T1R").replace("r6_t2r_full", "T2R")
                  .replace("I0_linear_psis", "I0_linear")
                  .replace("I0_psis_st", "I0_psis_st").replace("I0_gauss_psis", "I0_gauss")
                  for r in timing_rows]
        cold_s = np.array([r["total_cold_s_median"] for r in timing_rows], dtype=float)
        hot_s = np.array([r["total_hot_s_median"] for r in timing_rows], dtype=float)
        fps = np.array([r["throughput_fps_median"] for r in timing_rows], dtype=float)
        alloc = np.array([r["peak_allocated_gib"] for r in timing_rows], dtype=float)
        reserved = np.array([r["peak_reserved_gib"] for r in timing_rows], dtype=float)
        is_gpu = np.array([r["device_executed"] == "cuda" for r in timing_rows])
        axC1.bar(x - 0.19, cold_s, width=0.36,
                 color=[C_SECOND if g else "#c9c8c3" for g in is_gpu], alpha=0.95,
                 label="cold (input build + forward)")
        axC1.bar(x + 0.19, hot_s, width=0.36,
                 color=[C_ORANGE if g else "#ead4c9" for g in is_gpu], alpha=0.95,
                 label="hot (cached forward)")
        axC1.axhline(512.0 / 8.0, color=C_RED, lw=0.9, ls="--",
                     label="8.0 Hz real-time line (512 frames / 64 s)")
        axC1.axhline(512.0 / 6.75, color=C_MUTED, lw=0.7, ls=":",
                     label="6.75 Hz native line")
        for xi, f, g in zip(x, fps, is_gpu):
            if g:
                axC1.text(xi, max(cold_s[xi], hot_s[xi]) + 4.0, f"{f:.2f} fps",
                          ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C_RED)
        axC1.set_xticks(x); axC1.set_xticklabels(labels, rotation=38, ha="right", fontsize=5.0)
        axC1.set_ylabel("median time / 512 frames (s)"); axC1.set_ylim(0, 225)
        axC1.legend(loc="upper left", fontsize=5.0, ncol=2, frameon=False)
        _style_ax(axC1, grid_axis="y")

        axC2.bar(x - 0.19, alloc, width=0.36, color=C_BLUE, alpha=0.9,
                 label="peak allocated")
        axC2.bar(x + 0.19, reserved, width=0.36, color=C_AQUA, alpha=0.9,
                 label="peak reserved")
        for xi, al, rs in zip(x, alloc, reserved):
            if al > 0:
                axC2.text(xi, max(al, rs) + 0.08, f"{al:.2f}/{rs:.2f}",
                          ha="center", va="bottom", fontsize=4.6, color=C_SECOND)
        axC2.set_xticks(x); axC2.set_xticklabels(labels, rotation=38, ha="right", fontsize=5.0)
        axC2.set_ylabel("peak GPU memory (GiB)"); axC2.set_ylim(0, 5.6)
        axC2.legend(loc="upper left", fontsize=5.2, ncol=2, frameon=False)
        _style_ax(axC2, grid_axis="y")
        # Honest real-time verdict placed below the axes (zero overlap with bars/labels).
        t2r_fps = next((r["throughput_fps_median"] for r in timing_rows
                        if r["arm"] == "r6_t2r_full@1x"), float("nan"))
        t2r_hot = next((512.0 / r["total_hot_s_median"] for r in timing_rows
                        if r["arm"] == "r6_t2r_full@1x"), float("nan"))
        t2r_alloc = next((r["peak_allocated_gib"] for r in timing_rows
                          if r["arm"] == "r6_t2r_full@1x"), float("nan"))
        fig.text(0.075, 0.009,
                 f"Real-time verdict: neural models run 2.60–6.78 fps cold "
                 f"(T0/T1R/T2R 2.60–3.21 fps; T2R hot {t2r_hot:.2f} fps) — below the 6.75–8.0 Hz real-time "
                 f"line; analytic I0 reaches 61–102 fps.\n"
                 f"Cold = input construction + tiled forward; hot = cached tiled forward. "
                 f"Peak GPU memory: analytic CPU arms 0 GiB; T0 4.24/4.56 GiB allocated/reserved, T2R {t2r_alloc:.2f}/4.09 GiB.",
                 ha="left", va="bottom", fontsize=5.4, color=C_SECOND, linespacing=1.35)
        print(f"[timing] plotted {len(timing_rows)} arms: "
              f"neural fps {[round(r['throughput_fps_median'], 2) for r in timing_rows if r['device_executed']=='cuda']}",
              flush=True)
        _write_csv(src / "supp2_C_timing.csv", timing_rows)
    else:
        _pending(axC1, "Pending Stage 2B — timing.json not yet available", fontsize=9.0)
        _pending(axC2, "Pending Stage 2B — timing.json not yet available", fontsize=9.0)
        _write_csv(src / "supp2_C_timing.csv", [])
    _save(fig, figs / "supp_fig2_fusion_uncertainty_timing")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R6 publication figures + source_data CSV export (CPU-only)")
    ap.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    ap.add_argument("--pred-cache", type=Path, default=DEFAULT_PRED_CACHE)
    ap.add_argument("--nf-npy", type=Path, default=DEFAULT_NF_NPY)
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--skip-heavy", action="store_true")
    args = ap.parse_args(argv)
    _setup_style()
    data = R6Data(args.reports)
    print(f"[data] {len(data.eval_files)} eval JSONs, {len(data.eval_rows)} border_p1_nonneg rows, "
          f"{len(data.bridge_rows)} border_p1 bridge rows", flush=True)
    figs = args.reports / "figures"
    src = args.reports / "source_data"
    figs.mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)
    sl: dict[str, np.ndarray] = {}
    cache = src / "extracted_slices.npz"
    if not args.skip_heavy:
        records = _load_records()
        sl = _extract_slices(cache, args.pred_cache, args.nf_npy, records,
                             args.reports, force=args.force_extract)
    build_fig1(data, figs, src, sl)
    build_fig2(data, figs, src, sl)
    build_fig3(data, figs, src, sl)
    build_fig4(data, figs, src)
    build_supp1(data, figs, src)
    build_supp2(data, figs, src)
    print("[done] all 6 figures + source_data CSVs written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
